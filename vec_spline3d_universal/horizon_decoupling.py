"""Method 2 + Native CUDA RaDe-GS: Static 3D feature curves vs. dynamic RaDe-GS smooth-surface horizon contours."""

from __future__ import annotations

import math
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, label, maximum_filter, median_filter, minimum_filter, percentile_filter
from scipy.spatial import ConvexHull, QhullError, cKDTree
from skimage.morphology import skeletonize

from .canonical_contract import is_certified_structural_anchor
from .cole_line_taxonomy import _validate_training_only_views
from .g1_boundary_optimizer import identify_foreground_object_core
from .multimodal_data import MultiModalSceneBundle, MultiModalView, trace_2d_skeleton_chains
from .progressive_level_consolidator import (
    LEVEL_SPECS,
    _bilateral_corner_preserving_fairing,
    _split_polyline_at_sharp_corners,
    fit_parsimonious_macro_primitive,
)
from .radegs_backend import IS_NATIVE_RADEGS, RaDeGeometryBuffer, RaDeGSSurfaceModel
from .schema import (
    COLE_CATEGORY_COLORS,
    CurveNetwork3D,
    ParametricCurvePrimitive,
    RibbonGeometry,
    StrokeCalibrationSpec,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator

DYNAMIC_HORIZON_COLOR = np.array([0.04, 0.74, 0.86], dtype=np.float64)


def dataclasses_replace_l1_macro(base_spec: Any) -> Any:
    """Configure minimal-stroke macro-fitting for smooth-surface horizon boundary spans."""
    return _dc_replace(
        base_spec,
        corner_split_deg=46.0,
        line_p90_tol_p=1.28,
        line_max_tol_p=2.25,
        arc_p90_tol_p=1.45,
        arc_max_tol_p=2.50,
        bezier4_p90_tol_p=1.35,
        spline_p90_tol_p=0.98,
        spline_ctrl_spacing_p=7.5,
        spline_max_ctrl=28,
        spline_reg_smooth=8.0e-3,
    )


@torch.no_grad()
def decouple_static_vs_horizon_curves(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
) -> dict[str, Any]:
    """Classify 3D curves into view-invariant STATIC_FEATURE vs. grazing-only HORIZON_CONTOUR using RaDe-GS train fields."""
    _validate_training_only_views(bundle, evaluator)
    if not net.curves:
        return {"total_curves": 0, "static_feature_curves": 0, "decoupled_horizon_curves": 0}

    p_med = bundle.median_pixel_scale
    cids = sorted(net.curves.keys())
    S = 9
    pts_list: list[np.ndarray] = []
    tng_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []

    for cid in cids:
        c = net.curves[cid]
        _, pts, T_u, _, N_u = c.evaluate_darboux_frame(num_samples=S)
        pts_list.append(pts)
        tng_list.append(T_u)
        nrm_list.append(N_u)

    pts_cat = np.concatenate(pts_list, axis=0)
    tng_cat = np.concatenate(tng_list, axis=0)
    nrm_cat = np.concatenate(nrm_list, axis=0)
    n_tot = len(pts_cat)

    tot_sup_arr = np.zeros(n_tot, dtype=np.int32)
    graze_sup_arr = np.zeros(n_tot, dtype=np.int32)
    front_cnt_arr = np.zeros(n_tot, dtype=np.int32)
    front_notang_arr = np.zeros(n_tot, dtype=np.int32)
    sup_ndotv_p75 = np.full(n_tot, 0.30, dtype=np.float32)

    cos_34 = math.cos(math.radians(34.0))
    cos_40 = math.cos(math.radians(40.0))
    chunk = 14000

    for s in range(0, n_tot, chunk):
        e = min(n_tot, s + chunk)
        Xb = torch.tensor(pts_cat[s:e], dtype=torch.float32, device=device)
        Tb = torch.tensor(tng_cat[s:e], dtype=torch.float32, device=device)
        Nb = torch.tensor(nrm_cat[s:e], dtype=torch.float32, device=device)

        Xc = torch.einsum("vij,nj->vni", evaluator.R, Xb) + evaluator.t[:, None, :]
        z = Xc[:, :, 2].clamp(min=1e-3)
        u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
        v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]

        Tc = torch.einsum("vij,nj->vni", evaluator.R, Tb)
        du = evaluator.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
        dv = evaluator.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
        t2d = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
        n2d_u = -t2d[:, :, 1]
        n2d_v = t2d[:, :, 0]

        def to_grid(uu: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
            gx = 2.0 * (uu / (evaluator.w - 1.0)) - 1.0
            gy = 2.0 * (vv / (evaluator.h - 1.0)) - 1.0
            return torch.stack([gx, gy], dim=-1).unsqueeze(2)

        g0 = to_grid(u, v)
        gp = to_grid(u + 2.6 * n2d_u, v + 2.6 * n2d_v)
        gm = to_grid(u - 2.6 * n2d_u, v - 2.6 * n2d_v)

        s0 = F.grid_sample(
            evaluator.maps[:, [0, 2, 4, 5], :, :], g0, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sp = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], gp, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sm = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], gm, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        tgt2 = F.normalize(
            F.grid_sample(evaluator.tang2d, g0, mode="bilinear", padding_mode="border", align_corners=True)
            .squeeze(-1)
            .transpose(1, 2),
            dim=-1,
            eps=1e-6,
        )
        agree = (t2d * tgt2).sum(dim=-1).abs()

        in_f = (Xc[:, :, 2] > 0.2) & (u >= 3.0) & (u <= evaluator.w - 4.0) & (v >= 3.0) & (v <= evaluator.h - 4.0)
        vis = in_f & ((~evaluator.has_depth[:, None]) | (s0[:, 0, :] < 0.94) | (z <= s0[:, 2, :] + 4.8 * p_med))

        v_dir = F.normalize(evaluator.cams[:, None, :] - Xb[None, :, :], dim=-1, eps=1e-8)
        # Use intrinsic 3D Darboux surface normal (unaffected by Sigma^-1 r grazing billboarding)
        ndotv = (v_dir * Nb[None, :, :]).sum(dim=-1).abs()

        alpha_drop = torch.minimum(sp[:, 0, :], sm[:, 0, :]) < 0.35
        both_fg = (sp[:, 0, :] > 0.88) & (sm[:, 0, :] > 0.88) & (sp[:, 1, :] > 0.2) & (sm[:, 1, :] > 0.2)
        rel_dz = torch.where(both_fg, torch.abs(sp[:, 1, :] - sm[:, 1, :]) / z, torch.zeros_like(z))

        tsup = vis & (s0[:, 1, :] <= 2.35) & (agree >= cos_34)
        is_graze = vis & (alpha_drop | (rel_dz > 0.015) | (ndotv <= 0.46))
        is_front_smooth = vis & both_fg & (rel_dz <= 0.009) & (s0[:, 3, :] <= 0.009) & (ndotv > 0.46)
        no_front_tang_edge = (s0[:, 1, :] > 2.55) | (agree < cos_40)

        tot_sup_arr[s:e] = tsup.sum(dim=0).cpu().numpy()
        graze_sup_arr[s:e] = (tsup & is_graze).sum(dim=0).cpu().numpy()
        front_cnt_arr[s:e] = is_front_smooth.sum(dim=0).cpu().numpy()
        front_notang_arr[s:e] = (is_front_smooth & no_front_tang_edge).sum(dim=0).cpu().numpy()

        tsup_np = tsup.cpu().numpy()
        ndotv_np = ndotv.cpu().numpy()
        for bi in range(e - s):
            vals = ndotv_np[tsup_np[:, bi], bi]
            if len(vals) > 0:
                sup_ndotv_p75[s + bi] = float(np.percentile(vals, 75.0))

    n_horizon = 0
    n_static = 0
    for idx, cid in enumerate(cids):
        c = net.curves[cid]
        if c.ribbon is None:
            n_static += 1
            continue
        sl = slice(idx * S, (idx + 1) * S)
        gr_ratio = float(np.median(graze_sup_arr[sl] / np.maximum(tot_sup_arr[sl], 1)))
        f_cnt = float(np.median(front_cnt_arr[sl]))
        fb_ratio = float(np.median(front_notang_arr[sl] / np.maximum(front_cnt_arr[sl], 1)))

        c.ribbon.horizon_grazing_support_ratio = round(gr_ratio, 4)
        c.ribbon.front_blank_contradiction_ratio = round(fb_ratio, 4)

        is_baked_horizon = (
            not is_certified_structural_anchor(c) and c.role not in ("BRIDGE", "CLOSED_CIRCLE_ARC")
            and c.ribbon.dihedral_deg < 25.0
            and gr_ratio >= 0.55
            and f_cnt >= 3.0
            and fb_ratio >= 0.72
        )
        if is_baked_horizon:
            c.ribbon.view_mode = "HORIZON_CONTOUR"
            c.ribbon.grazing_sigma = float(np.clip(np.median(sup_ndotv_p75[sl]), 0.24, 0.36))
            n_horizon += 1
        else:
            c.ribbon.view_mode = "STATIC_FEATURE"
            n_static += 1

    return {
        "total_curves": len(cids),
        "static_feature_curves": n_static,
        "decoupled_horizon_curves": n_horizon,
        "decoupled_horizon_pct": round(100.0 * n_horizon / max(1, len(cids)), 2),
        "is_native_cuda_radegs": bool(IS_NATIVE_RADEGS),
    }


class SurfaceCoupledHorizonRenderer:
    """Pure-geometry native CUDA RaDe-GS visibility filter & dynamic smooth-horizon curve generator.

    Uses ONLY the 3D surface PLY + 3D CurveNetwork3D + target camera intrinsics/extrinsics.
    NEVER reads target RGB images, SH colors, or 2D reference edge maps.
    """

    def __init__(
        self,
        surface_ply_path: str | Path,
        net: CurveNetwork3D,
        train_views_for_orientation: list[MultiModalView],
        device: torch.device,
        foreground_support_net: CurveNetwork3D | None = None,
    ) -> None:
        _validate_training_only_views(train_views_for_orientation)
        self.device = device
        cam_centers = (
            np.stack([v.cam_center for v in train_views_for_orientation], axis=0)
            if train_views_for_orientation
            else None
        )
        self.rade_model = RaDeGSSurfaceModel(
            ply_path=surface_ply_path,
            device=device,
            include_sh=False,
            build_surfel_tree=True,
            orientation_cam_centers=cam_centers,
        )
        assert self.rade_model.surfel_tree is not None and self.rade_model.surfel_normals is not None
        self.surfel_tree = self.rade_model.surfel_tree
        self.surfel_normals = self.rade_model.surfel_normals

        self.bind_network(net, foreground_support_net)

    def bind_network(self, net: CurveNetwork3D, foreground_support_net: CurveNetwork3D | None = None) -> None:
        """Recompute network-specific scale and foreground support for the loaded surface."""
        self.net = net
        self.p_med = max(
            float(np.median([c.pixel_scale for c in net.curves.values()])) if net.curves else 0.002,
            1e-5,
        )
        self.cal = net.stroke_calibration or StrokeCalibrationSpec()
        support = net if foreground_support_net is None else foreground_support_net
        _, core_pts, _ = identify_foreground_object_core(support, self.p_med)
        self.core_net_tree = cKDTree(core_pts) if len(core_pts) else None

        self.core_hull_eq: np.ndarray | None = None
        if len(core_pts) >= 8:
            try:
                self.core_hull_eq = ConvexHull(core_pts).equations
            except QhullError:
                pass  # Coplanar support still defines a valid nearest-curve core.

    def is_in_foreground_core(
        self, pts_3d: np.ndarray, *, max_dist_p: float = 38.0, hull_margin_p: float = 42.0
    ) -> np.ndarray:
        if self.core_net_tree is None:
            return np.zeros(len(pts_3d), dtype=bool)
        pts_3d = np.asarray(pts_3d, dtype=np.float64)
        inside = self.core_net_tree.query(pts_3d, workers=-1)[0] <= max_dist_p * self.p_med
        eq = self.core_hull_eq
        if len(self.net.curves) >= 16 and eq is not None:
            # Bound the point-by-facet temporary for full-resolution frames.
            remaining = np.flatnonzero(~inside)
            chunk = max(1, 524288 // len(eq))
            for start in range(0, len(remaining), chunk):
                idx = remaining[start:start + chunk]
                distances = np.einsum("ij,kj->ik", pts_3d[idx], eq[:, :3])
                distances += eq[:, 3]
                inside[idx] = distances.max(axis=1) <= hull_margin_p * self.p_med
        return inside

    @property
    def net_tree(self) -> cKDTree | None:
        return self.core_net_tree

    @net_tree.setter
    def net_tree(self, tree: cKDTree | None) -> None:
        self.core_net_tree = tree
        self.core_hull_eq = None

    @torch.no_grad()
    def render_geometry_buffer(self, view: MultiModalView) -> RaDeGeometryBuffer:
        """Render pure CUDA RaDe-GS geometry buffer (middepth, alpha, normal_world, distortion) without RGB/SH."""
        return self.rade_model.render_geometry(
            w2c=view.w2c,
            fx=float(view.fx),
            fy=float(view.fy),
            cx=float(view.cx),
            cy=float(view.cy),
            w=int(view.width),
            h=int(view.height),
        )

    def compute_point_occlusion_and_ndotv(
        self,
        means: np.ndarray,
        view: MultiModalView,
        geom: RaDeGeometryBuffer,
        normals: np.ndarray | None = None,
        *, depth_margin_p: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(is_occluded, ndotv)` for 3D points `means` using RaDe-GS median depth & two-tier culling."""
        n_pts = len(means)
        if n_pts == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)

        p = self.p_med
        depth_map = geom.depth
        alpha_map = geom.alpha
        # Flat rectangular extrema, with the same half-sample reflection as ndimage.
        kernel = np.ones((5, 5), np.uint8)
        max_d_5 = cv2.dilate(depth_map, kernel, borderType=cv2.BORDER_REFLECT)
        min_d_5 = cv2.erode(np.where(depth_map > 0.15, depth_map, 1e6), kernel, borderType=cv2.BORDER_REFLECT)
        min_a_5 = cv2.erode(alpha_map, kernel, borderType=cv2.BORDER_REFLECT)
        smooth_solid = (min_a_5 > 0.94) & (max_d_5 > 0.2) & ((max_d_5 - min_d_5) < 6.5 * p)

        R, t = view.w2c[:3, :3], view.w2c[:3, 3]
        xc = means @ R.T + t
        z = xc[:, 2]
        u = np.rint(view.fx * xc[:, 0] / np.maximum(z, 1e-4) + view.cx).astype(np.int32)
        v = np.rint(view.fy * xc[:, 1] / np.maximum(z, 1e-4) + view.cy).astype(np.int32)
        in_f = (z > 0.2) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)

        if normals is not None and len(normals) == n_pts:
            g_nrm = normals
        else:
            _, idx_s = self.surfel_tree.query(means, k=1)
            g_nrm = self.surfel_normals[idx_s]

        v_vec = view.cam_center[None, :] - means
        v_vec /= np.maximum(np.linalg.norm(v_vec, axis=1, keepdims=True), 1e-9)
        ndotv = np.sum(g_nrm * v_vec, axis=1)

        max_a_5 = cv2.dilate(alpha_map, kernel, borderType=cv2.BORDER_REFLECT)
        is_occ = np.zeros(n_pts, dtype=bool)
        idx_f = np.flatnonzero(in_f)
        if len(idx_f) > 0:
            uu, vv, zz = u[idx_f], v[idx_f], z[idx_f]
            dz_p = (zz - max_d_5[vv, uu]) / p
            dz_center_p = (zz - depth_map[vv, uu]) / p
            fg_here = (alpha_map[vv, uu] > 0.58) & (depth_map[vv, uu] > 0.18)
            nv_f = ndotv[idx_f]
            # Signed distance (in pixel scales) past the first applicable depth cutoff.
            smooth_limit = np.where(nv_f < -.14, 6.5, np.where(nv_f <= .06, 12.5, 22.))
            margin = np.where(smooth_solid[vv, uu], dz_p - smooth_limit, -np.inf)
            margin = np.maximum(margin, np.where(fg_here & (alpha_map[vv, uu] > .78),
                                                 dz_center_p - 24., -np.inf))
            margin = np.maximum(margin, np.where((nv_f < -.22) & fg_here, dz_p - 5.5, -np.inf))
            margin = np.where((nv_f < -.22) & (max_a_5[vv, uu] < .35), np.inf, margin)
            is_occ[idx_f] = margin > 0
            if depth_margin_p is not None:
                depth_margin_p[idx_f] = margin
        return is_occ, ndotv

    @staticmethod
    def compute_pure_geometry_boundary_dt(geom: RaDeGeometryBuffer, *, empty_distance: float = 0.0) -> np.ndarray:
        """Compute 2D pixel distance to any 3D silhouette, depth cliff, or normal crease in `geom` (zero RGB/SH)."""
        alpha_m = geom.alpha
        gx_a = cv2.Sobel(alpha_m, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy_a = cv2.Sobel(alpha_m, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        sil_b = (np.hypot(gx_a, gy_a) > 0.12) | ((alpha_m >= 0.32) & (alpha_m <= 0.72))
        dj_b = geom.depth_jump >= 0.020

        nc = geom.normal_cam
        gx_n = cv2.Sobel(nc, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy_n = cv2.Sobel(nc, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        n_grad = np.sqrt(np.sum(gx_n * gx_n + gy_n * gy_n, axis=2))
        nrm_b = (alpha_m > 0.65) & (n_grad >= 0.24)

        bmask = sil_b | dj_b | nrm_b
        if not bool(np.any(bmask)):
            return np.full(alpha_m.shape, empty_distance, dtype=np.float32)
        return distance_transform_edt(~bmask).astype(np.float32)

    def filter_static_bank_for_view(
        self,
        gs_bank: dict[str, np.ndarray],
        view: MultiModalView,
        geom: RaDeGeometryBuffer,
    ) -> dict[str, np.ndarray]:
        """Apply two-tier RaDe-GS solid-matter occlusion culling + grazing horizon gating for `view`."""
        means = gs_bank["means"]
        if len(means) == 0:
            return gs_bank

        g_nrm = gs_bank["normals"] if ("normals" in gs_bank and len(gs_bank["normals"]) == len(means)) else None
        is_occ, ndotv = self.compute_point_occlusion_and_ndotv(means, view, geom, normals=g_nrm)

        opac_eff = gs_bank["opacity"].copy()
        opac_eff[is_occ] = 0.0

        if "is_horizon" in gs_bank and np.any(gs_bank["is_horizon"]):
            hor_m = gs_bank["is_horizon"]
            sig_h = gs_bank["grazing_sigma"][hor_m] if "grazing_sigma" in gs_bank else np.full(int(hor_m.sum()), 0.30)
            abs_nv = np.abs(ndotv[hor_m])
            atten = np.exp(-0.5 * (abs_nv / np.maximum(sig_h, 0.15)) ** 2)
            opac_eff[hor_m] *= np.where(abs_nv <= 1.15 * sig_h, 1.0, atten)

        # Pure-3D `geom` smooth-dome interior ghost culling for azimuth-sampled G1 contours (zero RGB/SH)
        if "primitive_id" in gs_bank and len(gs_bank["primitive_id"]) == len(means) and self.net.curves:
            smooth_g1_ids = {
                cid
                for cid, c in self.net.curves.items()
                if c.ribbon is not None
                and c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR"
                and c.ribbon.cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR")
                and c.ribbon.planar_dihedral_deg < 24.0
                and c.ribbon.albedo_contrast < 0.12
            }
            if smooth_g1_ids:
                pids = gs_bank["primitive_id"]
                cand_m = (opac_eff > 0.025) & np.isin(pids, list(smooth_g1_ids)) & (np.abs(ndotv) > 0.22)
                if np.any(cand_m):
                    b_dt = self.compute_pure_geometry_boundary_dt(geom)
                    idx_c = np.flatnonzero(cand_m)
                    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
                    xc_c = means[idx_c] @ R.T + t
                    z_c = np.maximum(xc_c[:, 2], 1e-4)
                    u_c = np.clip(np.rint(view.fx * xc_c[:, 0] / z_c + view.cx).astype(np.int32), 0, view.width - 1)
                    v_c = np.clip(np.rint(view.fy * xc_c[:, 1] / z_c + view.cy).astype(np.int32), 0, view.height - 1)
                    ghost_m = b_dt[v_c, u_c] > 6.0
                    opac_eff[idx_c[ghost_m]] = 0.0

        keep = opac_eff > 0.025
        out_bank = {
            "means": means[keep],
            "covariance": gs_bank["covariance"][keep],
            "opacity": opac_eff[keep],
            "colors": gs_bank["colors"][keep],
        }
        if "primitive_id" in gs_bank and len(gs_bank["primitive_id"]) == len(means):
            out_bank["primitive_id"] = gs_bank["primitive_id"][keep]
        if "sample_index" in gs_bank:
            out_bank["sample_index"] = gs_bank["sample_index"][keep]
        return out_bank

    def extract_dynamic_suggestive_contours(
        self,
        view: MultiModalView,
        geom: RaDeGeometryBuffer,
        static_covered_mask: np.ndarray,
    ) -> list[ParametricCurvePrimitive]:
        """Trace positive directional minima of the view-normal field on the visible surface."""
        if self.core_net_tree is None:
            return []
        alpha, depth = geom.alpha, np.asarray(geom.depth, dtype=np.float32)
        fg = (alpha > .70) & np.isfinite(depth) & (depth > 0)
        weights = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), 3.2)
        normals = np.where(fg[..., None], geom.normal_world, 0.).astype(np.float32)
        normals = cv2.GaussianBlur(normals, (0, 0), 3.2) / np.maximum(weights[..., None], 1e-9)
        normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-9)

        v, u = np.indices(depth.shape, dtype=np.float32)
        x, y = (u - view.cx) / view.fx, (v - view.cy) / view.fy
        rays_cam = np.stack((x, y, np.ones_like(x)), axis=-1)
        # Back-projected point minus camera center. Use camera-relative coordinates
        # to keep precision when the scene origin is far from the object.
        offsets = (rays_cam @ view.c2w[:3, :3].astype(np.float32).T) * np.where(fg, depth, 0.)[..., None]
        ray = -offsets / np.maximum(np.linalg.norm(offsets, axis=2, keepdims=True), 1e-9)
        ndotv = np.sum(normals * ray, axis=2)
        tangent = (ray - ndotv[..., None] * normals) @ view.w2c[:3, :3].astype(np.float32).T
        wu = view.fx * (tangent[..., 0] - x * tangent[..., 2])
        wv = view.fy * (tangent[..., 1] - y * tangent[..., 2])
        norm = np.maximum(np.hypot(wu, wv), 1e-9)
        wu, wv = wu / norm, wv / norm

        def directional_derivative(field):
            du = cv2.Sobel(field, cv2.CV_32F, 1, 0, scale=.125)
            dv = cv2.Sobel(field, cv2.CV_32F, 0, 1, scale=.125)
            return wu * du + wv * dv

        dw1 = directional_derivative(ndotv)
        dw2 = directional_derivative(dw1)
        minus = cv2.remap(dw1, u-wu, v-wv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        plus = cv2.remap(dw1, u+wu, v+wv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cross = (minus <= 0) & (plus >= 0)
        near = (abs(dw1) <= .014) & (abs(dw1) <= np.minimum(abs(minus), abs(plus)))
        base_mask = (fg & (alpha > .85) & (minimum_filter(alpha, 5) > .75) & (geom.depth_jump < .025)
                     & (ndotv >= .14) & (ndotv <= .62) & (cross | near))
        base_mask &= self.compute_pure_geometry_boundary_dt(geom, empty_distance=np.inf) > 5.
        if np.any(static_covered_mask):
            base_mask &= distance_transform_edt(~np.asarray(static_covered_mask, dtype=bool)) > 4.5
        weak_dw2, strong_dw2 = .0026, .0052
        weak = base_mask & (dw2 >= weak_dw2)
        strong = base_mask & (dw2 >= strong_dw2)
        if not np.any(strong):
            return []
        components, count = label(weak, structure=np.ones((3, 3), dtype=int))
        strong_counts = np.bincount(components[strong], minlength=count + 1)
        mask = strong_counts[components] >= 2
        p = self.p_med
        curves = []
        for chain in trace_2d_skeleton_chains(skeletonize(mask), min_pixels=16):
            points = offsets[chain[:, 1], chain[:, 0]].astype(np.float64) + view.cam_center
            steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
            for indices in np.split(np.arange(len(points)), np.flatnonzero(steps > 10*p) + 1):
                pts = points[indices]
                if len(pts) < 16 or np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < 9.0*p:
                    continue
                if len(self.net.curves) < 16:
                    if np.median(self.core_net_tree.query(pts)[0]) > 95. * p:
                        continue
                elif self.is_in_foreground_core(pts, max_dist_p=22., hull_margin_p=26.).mean() < .65:
                    continue
                pixels = chain[indices]
                local_normals = normals[pixels[:, 1], pixels[:, 0]]
                ribbon = RibbonGeometry(
                    edge_class="SURFACE_STRIPE", control_normals=local_normals,
                    cole_grade="G3_SCULPTURAL_SUGGESTIVE", cole_category="RIDGE_VALLEY_SUGGESTIVE",
                    cole_salience=.64, view_mode="HORIZON_CONTOUR",
                )
                curve = fit_parsimonious_macro_primitive(
                    pts=_bilateral_corner_preserving_fairing(pts, p, 1.6),
                    curve_id=1900000 + len(curves), p_loc=p, width_px=self.cal.sigma_perp_px,
                    opacity=self.cal.single_stroke_opacity, role="DYNAMIC_SUGGESTIVE",
                    supporting_views=[view.view_name], template_ribbon=ribbon, spec=LEVEL_SPECS[2],
                    surfel_tree=cKDTree(pts), surfel_normals=local_normals, pin_start=True, pin_end=True,
                )
                response = np.percentile(dw2[pixels[:, 1], pixels[:, 0]], 75)
                curve.confidence = float(np.clip((response - weak_dw2) / (1.35 * strong_dw2 - weak_dw2), 0., 1.))
                curves.append(curve)
        return curves

    def extract_dynamic_horizon_gaussians(
        self,
        view: MultiModalView,
        geom: RaDeGeometryBuffer,
        static_covered_mask: np.ndarray,
        color_mode: str = "ink",
        allowed_cole_categories: set[str] | frozenset[str] | None = None,
    ) -> tuple[dict[str, np.ndarray], list[ParametricCurvePrimitive]]:
        """Extract uncovered 3D smooth-surface horizon contours using RaDe-GS middepth, tagged with Cole-2008 categories."""
        empty_gs = {
            "means": np.zeros((0, 3), dtype=np.float64),
            "covariance": np.zeros((0, 3, 3), dtype=np.float64),
            "opacity": np.zeros((0,), dtype=np.float64),
            "colors": np.zeros((0, 3), dtype=np.float64),
        }
        if self.core_net_tree is None:
            return empty_gs, []
        if allowed_cole_categories is not None and not (
            {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"} & set(allowed_cole_categories)
        ):
            return empty_gs, []

        depth_map = geom.depth
        alpha_map = geom.alpha
        has_stat = bool(np.any(static_covered_mask))
        if has_stat:
            stat_dt, stat_idx = distance_transform_edt(~static_covered_mask, return_indices=True)
            stat_blur = cv2.GaussianBlur(static_covered_mask.astype(np.float32), (5, 5), 1.0)
            gx_s = cv2.Sobel(stat_blur, cv2.CV_32F, 1, 0, ksize=3)
            gy_s = cv2.Sobel(stat_blur, cv2.CV_32F, 0, 1, ksize=3)
            # Structure tensor stays strictly non-zero directly on the ridge centerline `(sr, sc)`!
            j_xx = cv2.GaussianBlur(gx_s * gx_s, (5, 5), 1.3)
            j_yy = cv2.GaussianBlur(gy_s * gy_s, (5, 5), 1.3)
            j_xy = cv2.GaussianBlur(gx_s * gy_s, (5, 5), 1.3)
            ang_g = 0.5 * np.arctan2(2.0 * j_xy, j_xx - j_yy)
            stat_tx = -np.sin(ang_g)
            stat_ty = np.cos(ang_g)
            stat_valid_t = (j_xx + j_yy) > 1e-5
        else:
            stat_dt = np.full(alpha_map.shape, 1e4, dtype=np.float32)
            stat_idx = None
            stat_tx = stat_ty = stat_valid_t = None

        gx_a = cv2.Sobel(alpha_map, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy_a = cv2.Sobel(alpha_map, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        sil_band = (np.hypot(gx_a, gy_a) > 0.16) & (maximum_filter(alpha_map, size=3) > 0.65)
        sil_dil = maximum_filter(sil_band.astype(np.uint8), size=5) > 0
        void_bg = minimum_filter(alpha_map, size=7) < 0.10

        # 1) Topology-guaranteed branch-free Jordan outer & macro-hole contours (`alpha >= 0.50`)
        h_im, w_im = alpha_map.shape
        guard_border = has_stat and min(h_im, w_im) >= 64 and len(self.net.curves) >= 16
        fg_u8 = (alpha_map >= 0.50).astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(fg_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        min_hole_area = max(180.0, 0.00038 * float(h_im * w_im))
        min_hole_perim = max(48.0, 0.065 * float(min(h_im, w_im)))

        raw_candidate_chains: list[tuple[np.ndarray, bool]] = []  # (uv_int_Nx2, is_closed_loop)
        if contours and hierarchy is not None:
            hier = hierarchy[0]
            for idx_c, cnt in enumerate(contours):
                if len(cnt) < 12:
                    continue
                parent_idx = int(hier[idx_c, 3])
                area = abs(float(cv2.contourArea(cnt)))
                perim = float(cv2.arcLength(cnt, True))
                if parent_idx < 0:
                    if area < 64.0 and perim < 28.0:
                        continue
                else:
                    if area < min_hole_area or perim < min_hole_perim:
                        continue
                pts_loop = cnt[:, 0, :].astype(np.int32)
                if guard_border:
                    x, y = pts_loop.T
                    interior = (x >= 5) & (x < w_im - 5) & (y >= 5) & (y < h_im - 5)
                    if not interior.all():
                        # Cut the closed loop at a border pixel before bridging static crossings.
                        offset = -int(np.flatnonzero(~interior)[0])
                        loop = np.roll(pts_loop, offset, axis=0)
                        idx = np.flatnonzero(np.roll(interior, offset))
                        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                            if len(run) >= 20:
                                raw_candidate_chains.append((loop[run], False))
                        continue
                raw_candidate_chains.append((pts_loop, True))

        # 2) Crisp unblurred RaDe-GS median depth step discontinuities for smooth foreground-to-table / self-occlusion horizons
        jump_thresh = 0.036 if has_stat else 0.048
        jump_band = (alpha_map > 0.85) & (minimum_filter(alpha_map, size=3) > 0.80) & (geom.depth_jump > jump_thresh)
        if guard_border:
            jump_band[:5, :] = jump_band[-5:, :] = jump_band[:, :5] = jump_band[:, -5:] = False
        if np.any(jump_band):
            for j_ch in trace_2d_skeleton_chains(skeletonize(jump_band), min_pixels=7):
                if len(j_ch) >= (18 if has_stat else 14) or float(np.median(geom.depth_jump[j_ch[:, 1], j_ch[:, 0]])) >= 0.075:
                    raw_candidate_chains.append((j_ch.astype(np.int32), False))

        if not raw_candidate_chains:
            return empty_gs, []

        cos_halo = math.cos(math.radians(38.0 if has_stat else 26.0))
        halo_px = 14.0 if has_stat else 9.5
        uncov_px_thresh = 3.8 if has_stat else 2.35
        min_uncov_pts = 20 if has_stat else 6
        chains_2d: list[tuple[np.ndarray, bool]] = []
        for f_ch, is_loop_ch in raw_candidate_chains:
            xs_c = np.clip(f_ch[:, 0], 0, w_im - 1)
            ys_c = np.clip(f_ch[:, 1], 0, h_im - 1)
            d_px = stat_dt[ys_c, xs_c]
            uncov = d_px > uncov_px_thresh
            if guard_border:
                uncov &= (xs_c >= 5) & (xs_c < w_im - 5) & (ys_c >= 5) & (ys_c < h_im - 5)
            # Strong open depth cliffs localize the physical silhouette. A parallel
            # interior curve can cover it only within the direct coverage radius.
            strong_cliff = not is_loop_ch and np.median(geom.depth_jump[ys_c, xs_c]) >= .075
            if (
                has_stat
                and not strong_cliff
                and stat_idx is not None
                and stat_tx is not None
                and stat_ty is not None
                and stat_valid_t is not None
                and len(f_ch) >= 5
            ):
                ch_f = f_ch.astype(np.float32)
                tang_2d = np.zeros_like(ch_f)
                if is_loop_ch:
                    tang_2d = np.roll(ch_f, -2, axis=0) - np.roll(ch_f, 2, axis=0)
                else:
                    k_w = min(2, len(ch_f) // 2)
                    tang_2d[k_w:-k_w] = ch_f[2 * k_w :] - ch_f[: -2 * k_w]
                    tang_2d[:k_w] = ch_f[k_w] - ch_f[0]
                    tang_2d[-k_w:] = ch_f[-1] - ch_f[-1 - k_w]
                tn2 = np.linalg.norm(tang_2d, axis=1, keepdims=True)
                tang_2d = np.where(tn2 > 1e-6, tang_2d / np.maximum(tn2, 1e-6), np.array([[1.0, 0.0]], dtype=np.float32))

                sr = stat_idx[0, ys_c, xs_c]
                sc = stat_idx[1, ys_c, xs_c]
                has_st_t = stat_valid_t[sr, sc]
                dot_par = np.abs(tang_2d[:, 0] * stat_tx[sr, sc] + tang_2d[:, 1] * stat_ty[sr, sc])
                is_parallel_halo = (d_px <= halo_px) & has_st_t & (dot_par >= cos_halo)
                uncov = uncov & (~is_parallel_halo)

            n_uncov = int(uncov.sum())
            if n_uncov < min_uncov_pts:
                continue

            # Full closed loop if >= 78% of loop perimeter is uncovered by static G1 curves
            if is_loop_ch and float(n_uncov) / float(len(f_ch)) >= 0.78:
                chains_2d.append((np.vstack([f_ch, f_ch[0]]), True))
                continue

            # For closed loops, rotate array so index 0 sits inside a covered region (preventing artificial split across index 0!)
            work_ch = f_ch
            work_uncov = uncov
            if is_loop_ch and not bool(np.all(uncov)):
                cov_idxs = np.flatnonzero(~uncov)
                shift_k = int(cov_idxs[0])
                work_ch = np.roll(f_ch, -shift_k, axis=0)
                work_uncov = np.roll(uncov, -shift_k, axis=0)

            # Bridge short <= 18 px static crossings along a smooth boundary & extend +/-4 px onto static endpoints (zero gap!)
            dil = maximum_filter(work_uncov.astype(np.uint8), size=19) > 0
            idx_on = np.flatnonzero(dil)
            if len(idx_on) < min_uncov_pts:
                continue
            breaks = np.flatnonzero(np.diff(idx_on) > 1) + 1
            for grp in np.split(idx_on, breaks):
                if len(grp) >= min_uncov_pts and int(work_uncov[grp].sum()) >= max(5, min_uncov_pts - 3):
                    g0 = max(0, int(grp[0]) - 4)
                    g1 = min(len(work_ch), int(grp[-1]) + 5)
                    chains_2d.append((work_ch[g0:g1], False))
        if not chains_2d:
            return empty_gs, []

        fg_src = np.where((alpha_map > 0.58) & (depth_map > 0.15), depth_map, 1e6).astype(np.float32)
        fg_z = minimum_filter(fg_src, size=7)
        fringe = fg_z >= 9e5
        if fringe.any():
            fg_z[fringe] = minimum_filter(fg_src, size=9)[fringe]

        R_c2w = view.c2w[:3, :3]
        p = self.p_med
        cal = self.cal
        l1_macro_spec = dataclasses_replace_l1_macro(LEVEL_SPECS[0])

        dyn_curves: list[ParametricCurvePrimitive] = []
        next_dyn_id = 900000
        for ch_uv, is_closed_2d in chains_2d:
            uv_f = ch_uv.astype(np.float64)
            ci = np.clip(np.rint(uv_f[:, 0]).astype(int), 0, view.width - 1)
            ri = np.clip(np.rint(uv_f[:, 1]).astype(int), 0, view.height - 1)
            zs = fg_z[ri, ci].astype(np.float64)
            is_ext_px = sil_dil[ri, ci] | (geom.depth_jump[ri, ci] > 0.060)
            is_void_px = sil_dil[ri, ci] & void_bg[ri, ci]
            ok_z = (zs > 0.15) & (zs < 9e5)
            if int(ok_z.sum()) < 6:
                continue
            uv_f, zs, is_ext_px, is_void_px = uv_f[ok_z], zs[ok_z], is_ext_px[ok_z], is_void_px[ok_z]
            if len(zs) >= 9 and (not is_closed_2d or is_ext_px.mean() >= .40):
                zs = percentile_filter(zs, percentile=20, size=9)
            if len(zs) >= 5:
                zs = median_filter(zs, size=min(5, len(zs))).astype(np.float64)
                k_blur = min(15, len(zs) if len(zs) % 2 == 1 else len(zs) - 1)
                if k_blur >= 3:
                    zs = cv2.GaussianBlur(zs.reshape(-1, 1), (1, k_blur), 2.6).ravel()

            dirs_c = np.stack(
                [(uv_f[:, 0] - view.cx) / view.fx, (uv_f[:, 1] - view.cy) / view.fy, np.ones(len(uv_f))], axis=1
            )
            pts_w = view.cam_center[None, :] + zs[:, None] * (dirs_c @ R_c2w.T)

            # Grazing ray projection amplifies 1px depth variance; only split at genuine 3D depth jumps (> 14.0p)
            step_d = np.linalg.norm(np.diff(pts_w, axis=0), axis=1)
            splits = np.flatnonzero(step_d > 14.0 * p) + 1
            sub_runs = np.split(pts_w, splits) if len(splits) > 0 else [pts_w]
            ext_runs = np.split(is_ext_px, splits) if len(splits) > 0 else [is_ext_px]
            void_runs = np.split(is_void_px, splits) if len(splits) > 0 else [is_void_px]

            uv_runs = np.split(uv_f, splits)
            for sub_pts, sub_ext, sub_void, sub_uv in zip(sub_runs, ext_runs, void_runs, uv_runs):
                if len(sub_pts) < 5:
                    continue
                arc_l = float(np.linalg.norm(np.diff(sub_pts, axis=0), axis=1).sum())
                if arc_l < (8.5 * p if has_stat else 3.4 * p):
                    continue
                if len(self.net.curves) < 16:
                    if np.median(self.core_net_tree.query(sub_pts)[0]) > 95. * p:
                        continue
                elif self.is_in_foreground_core(sub_pts).mean() < .65:
                    continue
                d_sf, idx_sf = self.surfel_tree.query(sub_pts, k=1)
                void_frac = float(np.mean(sub_void))
                support_radius = (9.5 if void_frac >= .60 else 5.2) * p
                if np.median(d_sf) > support_radius:
                    if sub_ext.mean() < .40:
                        continue
                    # A minimum-filter depth belongs to a neighboring foreground ray.
                    # Check surfel support there while retaining the traced contour UV.
                    y0, x0 = np.rint(sub_uv[:, ::-1]).astype(int).T
                    oy, ox = np.indices((7, 7)).reshape(2, -1) - 3
                    x = np.clip(x0[:, None] + ox, 0, w_im - 1)
                    y = np.clip(y0[:, None] + oy, 0, h_im - 1)
                    window = fg_src[y, x]
                    src = np.argmin(window, axis=1)
                    row = np.arange(len(src))
                    z_src = window[row, src]
                    ray = np.column_stack(((x[row, src] - view.cx) / view.fx,
                                           (y[row, src] - view.cy) / view.fy, np.ones(len(src))))
                    src_pts = view.cam_center + z_src[:, None] * (ray @ R_c2w.T)
                    src_dist, src_idx = self.surfel_tree.query(src_pts)
                    z_chain = (sub_pts - view.cam_center) @ R_c2w[:, 2]
                    supported = (src_dist < d_sf) & (np.abs(z_src - z_chain) <= support_radius)
                    d_sf = np.where(supported, src_dist, d_sf)
                    idx_sf = np.where(supported, src_idx, idx_sf)
                    if np.median(d_sf) > support_radius:
                        continue
                n_sf = self.surfel_normals[idx_sf]
                v_ray = view.cam_center[None, :] - sub_pts
                v_ray /= np.maximum(np.linalg.norm(v_ray, axis=1, keepdims=True), 1e-9)
                sf_ndotv = float(np.median(np.abs(np.sum(n_sf * v_ray, axis=1))))
                ext_frac = float(np.mean(sub_ext))
                if void_frac < 0.60 and sf_ndotv > (0.54 if ext_frac >= 0.60 else 0.46):
                    continue

                dyn_cat = "EXTERIOR_SILHOUETTE" if ext_frac >= 0.42 else "OCCLUDING_CONTOUR"
                if allowed_cole_categories is not None and dyn_cat not in allowed_cole_categories:
                    continue

                p_loc = float(
                    np.median(np.linalg.norm(sub_pts - view.cam_center[None, :], axis=1)) / math.sqrt(view.fx * view.fy)
                )
                fade = np.clip((arc_l / p - 6.) / 14., .35, 1.) if has_stat else 1.
                rib_dyn = RibbonGeometry(
                    edge_class="SILHOUETTE_CONTOUR",
                    control_normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (2, 1)),
                    cole_category=dyn_cat,
                    cole_grade="G1_PRIMARY_CONTOUR",
                    cole_salience=fade * (.95 if dyn_cat == "EXTERIOR_SILHOUETTE" else .89),
                )
                faired = _bilateral_corner_preserving_fairing(sub_pts, p_scale=p_loc, sigma_p=2.0)
                if is_closed_2d and len(splits) == 0:
                    faired[-1] = faired[0].copy()
                sp_list, pin_list = _split_polyline_at_sharp_corners(
                    faired, p_scale=p_loc, corner_deg=l1_macro_spec.corner_split_deg
                )
                for sp_pts, (ps, pe) in zip(sp_list, pin_list):
                    if len(sp_pts) < 2 or float(np.linalg.norm(np.diff(sp_pts, axis=0), axis=1).sum()) < 3.0 * p_loc:
                        continue
                    prim_d = fit_parsimonious_macro_primitive(
                        pts=sp_pts,
                        curve_id=next_dyn_id,
                        p_loc=p_loc,
                        width_px=cal.sigma_perp_px,
                        opacity=cal.single_stroke_opacity,
                        role="DYNAMIC_HORIZON",
                        supporting_views=[view.view_name],
                        template_ribbon=rib_dyn,
                        spec=l1_macro_spec,
                        surfel_tree=self.surfel_tree,
                        surfel_normals=self.surfel_normals,
                        pin_start=ps or True,
                        pin_end=pe or True,
                    )
                    dyn_curves.append(prim_d)
                    next_dyn_id += 1

        if not dyn_curves:
            return empty_gs, []

        tmp_net = CurveNetwork3D(
            scene_name=f"{self.net.scene_name}_dyn_horizon",
            curves={c.curve_id: c for c in dyn_curves},
            stroke_calibration=cal,
        )
        eff_cm = "cole_category" if color_mode == "cole_category" else ("ink" if color_mode == "ink" else "primitive")
        dyn_gs = tmp_net.to_line_gaussians(color_mode=eff_cm, use_ribbon_surflets=False)
        if color_mode not in ("ink", "cole_category") and len(dyn_gs["colors"]) > 0:
            dyn_gs["colors"] = np.repeat(DYNAMIC_HORIZON_COLOR[None, :], len(dyn_gs["colors"]), axis=0)
        return dyn_gs, dyn_curves
