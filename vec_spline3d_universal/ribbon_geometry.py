"""Local Darboux ribbon geometry & stroke profile estimator from 3DGS surfels + multi-view contrast."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .canonical_contract import is_certified_structural_anchor
from .multimodal_data import MultiModalSceneBundle
from .schema import CurveNetwork3D, RibbonGeometry, resolve_safe_path
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


class SurfaceRibbonEstimator:
    """Extracts local oriented RaDe-GS analytical & surfel normals, dihedral angles, and stroke widths."""

    def __init__(
        self,
        bundle: MultiModalSceneBundle,
        evaluator: GPUViewFieldEvaluator,
        device: torch.device,
        surface_ply_path: str | Path | None = None,
    ) -> None:
        self.bundle = bundle
        self.evaluator = evaluator
        self.device = device
        self.p_med = bundle.median_pixel_scale

        self.surfel_pts: np.ndarray | None = None
        self.surfel_normals: np.ndarray | None = None
        self.surfel_tree: cKDTree | None = None
        self.cams_t = torch.tensor(
            np.stack([v.cam_center for v in bundle.train_views], axis=0), dtype=torch.float32, device=device
        )

        eff_ply = Path(surface_ply_path) if surface_ply_path is not None else bundle.surface_ply_path
        if eff_ply is not None and eff_ply.exists():
            ply_safe = resolve_safe_path(eff_ply)
            vdata = PlyData.read(ply_safe)["vertex"].data
            names_set = set(vdata.dtype.names or ())
            xyz = np.stack([vdata["x"], vdata["y"], vdata["z"]], axis=-1).astype(np.float64)
            raw_op = vdata["opacity"].astype(np.float64)
            op_sig = np.where(np.isposinf(raw_op), 1.0, np.where(np.isneginf(raw_op), 0.0, expit(np.clip(raw_op, -40.0, 40.0))))
            sc = np.exp(np.stack([vdata["scale_0"], vdata["scale_1"], vdata["scale_2"]], axis=-1).astype(np.float64))
            if "filter_3D" in names_set:
                f3d = vdata["filter_3D"].astype(np.float64)[:, None]
                sf_sq = sc * sc + f3d * f3d
                op_eff = op_sig * np.sqrt(np.prod((sc * sc) / np.maximum(sf_sq, 1e-12), axis=1))
            else:
                op_eff = op_sig

            keep = op_eff > 0.12
            xyz = xyz[keep]
            sc_k = sc[keep]
            quat = np.stack(
                [vdata["rot_0"][keep], vdata["rot_1"][keep], vdata["rot_2"][keep], vdata["rot_3"][keep]], axis=-1
            ).astype(np.float64)
            quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
            R_mat = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
            min_ax = np.argmin(sc_k, axis=1)
            normals = R_mat[np.arange(len(xyz)), :, min_ax]

            normals = self._orient_surfel_normals_outward(xyz, normals)
            self.surfel_pts = xyz
            self.surfel_normals = normals
            self.surfel_tree = cKDTree(xyz)

        rgb_list = []
        has_rgb = []
        for vw in bundle.train_views:
            if vw.rgb is not None:
                rgb_list.append(vw.rgb.transpose(2, 0, 1))
                has_rgb.append(True)
            else:
                rgb_list.append(np.zeros((3, evaluator.h, evaluator.w), dtype=np.float32))
                has_rgb.append(False)
        self.rgb_maps = torch.tensor(np.stack(rgb_list, axis=0), dtype=torch.float32, device=device)
        self.has_rgb = torch.tensor(has_rgb, dtype=torch.bool, device=device)

    @torch.no_grad()
    def _orient_surfel_normals_outward(self, xyz: np.ndarray, normals: np.ndarray) -> np.ndarray:
        out_n = normals.copy()
        ev = self.evaluator
        chunk = 24000
        for s in range(0, len(xyz), chunk):
            e = min(len(xyz), s + chunk)
            X_t = torch.tensor(xyz[s:e], dtype=torch.float32, device=self.device)
            Xc = torch.einsum("vij,nj->vni", ev.R, X_t) + ev.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = ev.fx[:, None] * (Xc[:, :, 0] / z) + ev.cx[:, None]
            v = ev.fy[:, None] * (Xc[:, :, 1] / z) + ev.cy[:, None]
            in_f = (Xc[:, :, 2] > 0.2) & (u >= 0.0) & (u <= ev.w - 1.0) & (v >= 0.0) & (v <= ev.h - 1.0)
            gx = 2.0 * (u / (ev.w - 1.0)) - 1.0
            gy = 2.0 * (v / (ev.h - 1.0)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
            smp_d = F.grid_sample(
                ev.maps[:, 4:5, :, :], grid, mode="nearest", padding_mode="border", align_corners=True
            ).squeeze(-1)
            vis = in_f & ((~ev.has_depth[:, None]) | (z <= smp_d[:, 0, :] + 5.0 * self.p_med))
            v_dirs = F.normalize(self.cams_t[:, None, :] - X_t[None, :, :], dim=-1, eps=1e-8)
            mean_v = (v_dirs * vis.unsqueeze(-1).float()).sum(dim=0).cpu().numpy()
            dots = np.sum(out_n[s:e] * mean_v, axis=1)
            out_n[s:e][dots < 0.0] *= -1.0
        return out_n

    @torch.no_grad()
    def _sample_multiview_rade_normals(self, pts_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Query multi-view rendered RaDe-GS analytical world-space surface normals at 3D points."""
        n_pts = len(pts_3d)
        ev = self.evaluator
        if n_pts == 0 or not bool(ev.has_normals.any().item()):
            return np.zeros((n_pts, 3), dtype=np.float64), np.zeros(n_pts, dtype=bool)

        out_nrm = np.zeros((n_pts, 3), dtype=np.float64)
        out_ok = np.zeros(n_pts, dtype=bool)
        chunk = 16000
        for s in range(0, n_pts, chunk):
            e = min(n_pts, s + chunk)
            X_t = torch.tensor(pts_3d[s:e], dtype=torch.float32, device=self.device)
            Xc = torch.einsum("vij,nj->vni", ev.R, X_t) + ev.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = ev.fx[:, None] * (Xc[:, :, 0] / z) + ev.cx[:, None]
            v = ev.fy[:, None] * (Xc[:, :, 1] / z) + ev.cy[:, None]
            in_f = (Xc[:, :, 2] > 0.2) & (u >= 2.0) & (u <= ev.w - 3.0) & (v >= 2.0) & (v <= ev.h - 3.0)
            gx = 2.0 * (u / (ev.w - 1.0)) - 1.0
            gy = 2.0 * (v / (ev.h - 1.0)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
            smp = F.grid_sample(
                ev.maps[:, [0, 4, 5], :, :], grid, mode="nearest", padding_mode="border", align_corners=True
            ).squeeze(-1)
            nrm_v = (
                F.grid_sample(ev.normals_world, grid, mode="bilinear", padding_mode="border", align_corners=True)
                .squeeze(-1)
                .transpose(1, 2)
            )
            vis_fg = (
                ev.has_normals[:, None]
                & in_f
                & (smp[:, 0, :] > 0.85)
                & ((~ev.has_depth[:, None]) | (z <= smp[:, 1, :] + 4.8 * self.p_med))
                & (smp[:, 2, :] < 0.012)
            )
            w = vis_fg.float().unsqueeze(-1)
            avg_n = (nrm_v * w).sum(dim=0).cpu().numpy().astype(np.float64)
            cnt = vis_fg.sum(dim=0).cpu().numpy()
            ln = np.linalg.norm(avg_n, axis=1)
            valid = (cnt >= 2) & (ln > 1e-6)
            out_nrm[s:e][valid] = avg_n[valid] / ln[valid, None]
            out_ok[s:e] = valid
        return out_nrm, out_ok

    def _estimate_control_normals_and_dihedral(
        self,
        ctrl_pts: np.ndarray,
        sample_pts: np.ndarray,
        sample_tangs: np.ndarray,
        rade_ctrl_nrms: np.ndarray | None = None,
        rade_ctrl_ok: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        m = len(ctrl_pts)
        if self.surfel_tree is None or self.surfel_normals is None or self.surfel_pts is None:
            if rade_ctrl_nrms is not None and rade_ctrl_ok is not None and np.any(rade_ctrl_ok):
                fallback = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (m, 1))
                fallback[rade_ctrl_ok] = rade_ctrl_nrms[rade_ctrl_ok]
                return fallback, 0.0
            return np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (m, 1)), 0.0

        dists_c, idxs_c = self.surfel_tree.query(ctrl_pts, k=12, distance_upper_bound=6.0 * self.p_med)
        ctrl_nrms = np.zeros((m, 3), dtype=np.float64)
        for i in range(m):
            ok = np.isfinite(dists_c[i]) & (idxs_c[i] < len(self.surfel_pts))
            surf_n = None
            if np.any(ok):
                nb_n = self.surfel_normals[idxs_c[i][ok]]
                w = np.exp(-0.5 * (dists_c[i][ok] / (2.2 * self.p_med)) ** 2)[:, None]
                ref = nb_n[0]
                aligned = np.where((nb_n @ ref)[:, None] >= 0.0, nb_n, -nb_n)
                avg = (w * aligned).sum(axis=0)
                if float(np.dot(avg, (w * nb_n).sum(axis=0))) < 0.0:
                    avg = -avg
                ln = float(np.linalg.norm(avg))
                if ln > 1e-8:
                    surf_n = avg / ln

            has_r = rade_ctrl_nrms is not None and rade_ctrl_ok is not None and bool(rade_ctrl_ok[i])
            if has_r and surf_n is not None:
                rn = rade_ctrl_nrms[i]
                if float(np.dot(surf_n, rn)) < 0.0:
                    surf_n = -surf_n
                fused = 0.65 * rn + 0.35 * surf_n
                fn = float(np.linalg.norm(fused))
                ctrl_nrms[i] = fused / fn if fn > 1e-8 else rn
            elif has_r:
                ctrl_nrms[i] = rade_ctrl_nrms[i]
            elif surf_n is not None:
                ctrl_nrms[i] = surf_n
            else:
                ctrl_nrms[i] = np.array([0.0, 0.0, 1.0])

        for i in range(1, m):
            if float(np.dot(ctrl_nrms[i], ctrl_nrms[i - 1])) < -0.2:
                ctrl_nrms[i] = -ctrl_nrms[i]

        dists_s, idxs_s = self.surfel_tree.query(sample_pts, k=16, distance_upper_bound=5.0 * self.p_med)
        dihedrals: list[float] = []
        mean_n = ctrl_nrms.mean(axis=0)
        mean_n /= max(float(np.linalg.norm(mean_n)), 1e-9)

        for s_i in range(len(sample_pts)):
            ok = np.isfinite(dists_s[s_i]) & (idxs_s[s_i] < len(self.surfel_pts))
            if int(ok.sum()) < 6:
                continue
            nb_pts = self.surfel_pts[idxs_s[s_i][ok]]
            nb_nrm = self.surfel_normals[idxs_s[s_i][ok]]
            b_dir = np.cross(mean_n, sample_tangs[s_i])
            bn = float(np.linalg.norm(b_dir))
            if bn < 1e-6:
                continue
            b_dir /= bn
            side = (nb_pts - sample_pts[s_i][None, :]) @ b_dir
            pos_m = side > 0.4 * self.p_med
            neg_m = side < -0.4 * self.p_med
            if int(pos_m.sum()) >= 2 and int(neg_m.sum()) >= 2:
                n_pos = nb_nrm[pos_m].mean(axis=0)
                n_neg = nb_nrm[neg_m].mean(axis=0)
                lp, ln = float(np.linalg.norm(n_pos)), float(np.linalg.norm(n_neg))
                if lp > 1e-6 and ln > 1e-6:
                    cos_d = float(np.clip(np.dot(n_pos / lp, n_neg / ln), -1.0, 1.0))
                    dihedrals.append(math.degrees(math.acos(cos_d)))

        dihedral_deg = float(np.percentile(dihedrals, 75.0)) if dihedrals else 0.0
        return ctrl_nrms, dihedral_deg

    @torch.no_grad()
    def annotate_network_ribbons(self, net: CurveNetwork3D) -> dict[str, Any]:
        if not net.curves:
            return {"annotated_curves": 0}

        cids = sorted(net.curves.keys())
        S = 9
        sample_pts_all, sample_tng_all = [], []
        ctrl_nrm_map: dict[int, np.ndarray] = {}
        dihedral_map: dict[int, float] = {}

        for cid in cids:
            c = net.curves[cid]
            _, pts, d1, _ = c.evaluate(num_samples=S)
            d1_n = np.linalg.norm(d1, axis=1, keepdims=True)
            tng = np.where(d1_n > 1e-12, d1 / np.maximum(d1_n, 1e-12), np.array([1.0, 0.0, 0.0]))
            sample_pts_all.append(pts)
            sample_tng_all.append(tng)
            # Use intrinsic 3D surfel minor-axis normals (avoids Sigma^-1 r camera-billboarding at grazing angles)
            cn, dih = self._estimate_control_normals_and_dihedral(c.control_points, pts, tng)
            ctrl_nrm_map[cid] = cn
            dihedral_map[cid] = dih

        pts_cat = np.concatenate(sample_pts_all, axis=0)
        tng_cat = np.concatenate(sample_tng_all, axis=0)

        ev = self.evaluator
        N_tot = len(pts_cat)
        sil_frac_arr = np.zeros(N_tot, dtype=np.float32)
        djump_arr = np.zeros(N_tot, dtype=np.float32)
        albedo_arr = np.zeros(N_tot, dtype=np.float32)
        width_arr = np.full(N_tot, 0.40, dtype=np.float32)

        chunk = 14000
        for s in range(0, N_tot, chunk):
            e = min(N_tot, s + chunk)
            X_t = torch.tensor(pts_cat[s:e], dtype=torch.float32, device=self.device)
            T_t = torch.tensor(tng_cat[s:e], dtype=torch.float32, device=self.device)

            Xc = torch.einsum("vij,nj->vni", ev.R, X_t) + ev.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = ev.fx[:, None] * (Xc[:, :, 0] / z) + ev.cx[:, None]
            v = ev.fy[:, None] * (Xc[:, :, 1] / z) + ev.cy[:, None]

            Tc = torch.einsum("vij,nj->vni", ev.R, T_t)
            du = ev.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
            dv = ev.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
            t2d = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
            n2d_u = -t2d[:, :, 1]
            n2d_v = t2d[:, :, 0]

            def to_grid(uu: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
                gx = 2.0 * (uu / (ev.w - 1.0)) - 1.0
                gy = 2.0 * (vv / (ev.h - 1.0)) - 1.0
                return torch.stack([gx, gy], dim=-1).unsqueeze(2)

            g0 = to_grid(u, v)
            gp = to_grid(u + 2.2 * n2d_u, v + 2.2 * n2d_v)
            gm = to_grid(u - 2.2 * n2d_u, v - 2.2 * n2d_v)
            gp1 = to_grid(u + 1.2 * n2d_u, v + 1.2 * n2d_v)
            gm1 = to_grid(u - 1.2 * n2d_u, v - 1.2 * n2d_v)

            s0 = F.grid_sample(ev.maps[:, [0, 3, 4], :, :], g0, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
            sp = F.grid_sample(ev.maps[:, [0, 3, 4], :, :], gp, mode="nearest", padding_mode="border", align_corners=True).squeeze(-1)
            sm = F.grid_sample(ev.maps[:, [0, 3, 4], :, :], gm, mode="nearest", padding_mode="border", align_corners=True).squeeze(-1)
            sp1 = F.grid_sample(ev.maps[:, 3:4, :, :], gp1, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
            sm1 = F.grid_sample(ev.maps[:, 3:4, :, :], gm1, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)

            in_f = (Xc[:, :, 2] > 0.2) & (u >= 3.0) & (u <= ev.w - 4.0) & (v >= 3.0) & (v <= ev.h - 4.0)
            vis = in_f & ((~ev.has_depth[:, None]) | (s0[:, 0, :] < 0.95) | (z <= s0[:, 2, :] + 5.5 * self.p_med))
            vis_f = vis.float()
            v_denom = vis_f.sum(dim=0).clamp(min=1.0)

            alpha_drop = torch.minimum(sp[:, 0, :], sm[:, 0, :]) < 0.28
            both_fg = ev.has_depth[:, None] & (sp[:, 0, :] > 0.75) & (sm[:, 0, :] > 0.75) & (sp[:, 2, :] > 0.2) & (sm[:, 2, :] > 0.2)
            rel_dz = torch.where(both_fg, torch.abs(sp[:, 2, :] - sm[:, 2, :]) / z, torch.zeros_like(z))
            is_sil = vis & (alpha_drop | (rel_dz > 0.018))
            sil_frac_arr[s:e] = (is_sil.float().sum(dim=0) / v_denom).cpu().numpy()
            djump_arr[s:e] = ((rel_dz * vis_f).sum(dim=0) / v_denom).cpu().numpy()

            rgb_p = F.grid_sample(self.rgb_maps, gp, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
            rgb_m = F.grid_sample(self.rgb_maps, gm, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
            c_diff = torch.linalg.norm(rgb_p - rgb_m, dim=1)
            rgb_vis = (vis & self.has_rgb[:, None] & (~alpha_drop)).float()
            albedo_arr[s:e] = ((c_diff * rgb_vis).sum(dim=0) / rgb_vis.sum(dim=0).clamp(min=1.0)).cpu().numpy()

            e_center = s0[:, 1, :].clamp(min=1e-3)
            e_side = 0.5 * (sp1[:, 0, :] + sm1[:, 0, :])
            ratio_w = (e_side / e_center).clamp(0.0, 1.2)
            est_w = 0.34 + 0.16 * ((ratio_w * vis_f).sum(dim=0) / v_denom)
            width_arr[s:e] = est_w.clamp(0.34, 0.50).cpu().numpy()

        cal = self.bundle.stroke_calibration
        is_k_cal = cal is not None and cal.is_3d_kernel_calibrated

        sil_cids, sil_plus_pts, sil_minus_pts = [], [], []
        for idx, cid in enumerate(cids):
            c = net.curves[cid]
            sl = slice(idx * S, (idx + 1) * S)
            sil_score = float(np.median(sil_frac_arr[sl]))
            dj_val = float(np.median(djump_arr[sl]))
            alb_val = float(np.median(albedo_arr[sl]))
            raw_hw = float(np.median(width_arr[sl]))
            dih_deg = dihedral_map[cid]

            if c.role == "BRIDGE":
                edge_cls = "TOPOLOGY_BRIDGE"
            elif sil_score >= 0.32 or dj_val >= 0.018 or c.role == "SILHOUETTE_DEPTH_JUMP":
                edge_cls = "SILHOUETTE_CONTOUR"
            elif dih_deg >= 26.0:
                edge_cls = "DIHEDRAL_CREASE"
            else:
                edge_cls = "SURFACE_STRIPE"

            if is_certified_structural_anchor(c) and c.canonical_fit_mode == "observation_fitted" and c.ribbon:
                c.ribbon.dihedral_deg = dih_deg
                c.ribbon.depth_jump_rel = dj_val
                c.ribbon.albedo_contrast = alb_val
                c.ribbon.edge_class = edge_cls
                continue
            if is_k_cal and cal is not None:
                # Preserve baseline's sub-pixel kernel stroke width & isotropic cross-section; zero 2D detector shift!
                rel_mod = np.clip((raw_hw - 0.40) / 0.10, -1.0, 1.0)
                hw_px = float(cal.sigma_perp_px * (1.0 + 0.08 * rel_mod))
                thick_px = round(0.92 * hw_px, 4)
                inward_px = 0.0
                c.opacity = float(cal.single_stroke_opacity)
            else:
                hw_px = raw_hw
                thick_px = round(0.65 * hw_px, 4)
                inward_px = 0.24 if edge_cls == "SILHOUETTE_CONTOUR" else 0.0

            c.ribbon = RibbonGeometry(
                edge_class=edge_cls,
                control_normals=ctrl_nrm_map[cid],
                half_width_px=hw_px,
                thickness_px=thick_px,
                inward_shift_px=inward_px,
                inward_sign=1.0,
                dihedral_deg=dih_deg,
                depth_jump_rel=dj_val,
                albedo_contrast=alb_val,
            )
            c.width_px = hw_px

            if edge_cls == "SILHOUETTE_CONTOUR" and inward_px > 0.0:
                _, pts_f, _, B_f, _ = c.evaluate_darboux_frame(num_samples=5)
                mid_p = pts_f[2]
                mid_b = B_f[2]
                step_in = 1.6 * c.pixel_scale
                sil_cids.append(cid)
                sil_plus_pts.append(mid_p + step_in * mid_b)
                sil_minus_pts.append(mid_p - step_in * mid_b)

        if sil_cids:
            q_plus = ev.query_points(np.stack(sil_plus_pts, axis=0), pixel_scale=self.p_med)
            q_minus = ev.query_points(np.stack(sil_minus_pts, axis=0), pixel_scale=self.p_med)
            for k_i, cid in enumerate(sil_cids):
                rib = net.curves[cid].ribbon
                assert rib is not None
                cost_p = float(q_plus["outside_dt_mean"][k_i]) + 20.0 * float(q_plus["hull_viol_rate"][k_i])
                cost_m = float(q_minus["outside_dt_mean"][k_i]) + 20.0 * float(q_minus["hull_viol_rate"][k_i])
                if abs(cost_p - cost_m) < 0.05:
                    rib.inward_shift_px = 0.0
                else:
                    rib.inward_sign = 1.0 if cost_p < cost_m else -1.0

        counts: dict[str, int] = {}
        for c in net.curves.values():
            if c.ribbon is not None:
                counts[c.ribbon.edge_class] = counts.get(c.ribbon.edge_class, 0) + 1
        return {"annotated_ribbon_curves": len(net.curves), "edge_class_breakdown": counts}
