"""Stage 1: Multi-view tangent-aligned optical ray triangulation, blind-spot seeding, and ray-ellipsoidal consolidation."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .multimodal_data import (
    MultiModalSceneBundle,
    MultiModalView,
    ParentFragmentChain,
    PregroupedCarrier3D,
    trace_2d_skeleton_chains,
)


@dataclass
class CleanedChainSegment:
    """Multi-view optical-plane triangulated 3D sub-chain with ray provenance."""

    chain_id: int
    parent_id: int
    source_view: str
    cam_center: np.ndarray  # (3,)
    points_3d: np.ndarray  # (L, 3)
    tangents_3d: np.ndarray  # (L, 3)
    ray_dirs: np.ndarray  # (L, 3) unit ray directions from source camera
    node_pixel: np.ndarray  # (L,)
    mv_support_views: np.ndarray  # (L,) int count of corroborating views
    was_repaired: np.ndarray  # (L,) bool
    is_silhouette_jump: bool


@dataclass
class ConsolidatedRidgeChain:
    """Single 1D consolidated ridge polyline ready for universal carrier proposal."""

    ridge_id: int
    points_3d: np.ndarray  # (M, 3)
    pixel_scale: float
    supporting_views: list[str]
    source_parent_ids: list[int]
    is_silhouette_jump: bool
    confidence: float


class GPUViewFieldEvaluator:
    """Vectorized GPU evaluator for visual hull, 3DGS visibility/depth, and 2D tangent-aligned edge fields."""

    def __init__(self, views: list[MultiModalView], device: torch.device) -> None:
        self.views = views
        self.device = device
        self.num_views = len(views)
        h, w = views[0].height, views[0].width
        self.h = h
        self.w = w

        self.R = torch.tensor(np.stack([v.w2c[:3, :3] for v in views]), dtype=torch.float32, device=device)
        self.t = torch.tensor(np.stack([v.w2c[:3, 3] for v in views]), dtype=torch.float32, device=device)
        self.cams = torch.tensor(np.stack([v.cam_center for v in views]), dtype=torch.float32, device=device)
        self.fx = torch.tensor([v.fx for v in views], dtype=torch.float32, device=device)
        self.fy = torch.tensor([v.fy for v in views], dtype=torch.float32, device=device)
        self.cx = torch.tensor([v.cx for v in views], dtype=torch.float32, device=device)
        self.cy = torch.tensor([v.cy for v in views], dtype=torch.float32, device=device)

        has_depth = np.array([1.0 if v.depth is not None else 0.0 for v in views], dtype=np.float32)
        self.has_depth = torch.tensor(has_depth > 0.5, dtype=torch.bool, device=device)
        self.num_depth_views = int(self.has_depth.sum().item())

        has_nrm = np.array(
            [1.0 if (v.normal_map is not None and v.normal_map.shape == (h, w, 3)) else 0.0 for v in views],
            dtype=np.float32,
        )
        self.has_normals = torch.tensor(has_nrm > 0.5, dtype=torch.bool, device=device)

        ch_list = []
        nrm_list = []
        for v in views:
            d_arr = v.depth if v.depth is not None else np.zeros((h, w), dtype=np.float32)
            j_arr = v.depth_jump if v.depth_jump is not None else np.zeros((h, w), dtype=np.float32)
            ch = np.stack([v.alpha, v.outside_hull_dt, v.edge_dt, v.edge_strength, d_arr, j_arr], axis=0)
            ch_list.append(ch)
            if v.normal_map is not None and v.normal_map.shape == (h, w, 3):
                nrm_list.append(v.normal_map.transpose(2, 0, 1).astype(np.float32))
            else:
                nrm_list.append(np.zeros((3, h, w), dtype=np.float32))
        self.maps = torch.tensor(np.stack(ch_list, axis=0), dtype=torch.float32, device=device)
        self.normals_world = torch.tensor(np.stack(nrm_list, axis=0), dtype=torch.float32, device=device)
        self.tang2d = torch.tensor(
            np.stack([v.edge_tangent_2d.transpose(2, 0, 1) for v in views], axis=0),
            dtype=torch.float32,
            device=device,
        )

    @torch.no_grad()
    def query_points(
        self,
        pts_world: np.ndarray | torch.Tensor,
        pixel_scale: float,
        tangents_world: np.ndarray | torch.Tensor | None = None,
        chunk_size: int = 24000,
        *, return_tangent_mask: bool = False,
    ) -> dict[str, np.ndarray]:
        """Evaluate visual-hull, free-space, occlusion count, and isotropic + tangent-aligned 2D edge support."""
        pts_t = torch.as_tensor(pts_world, dtype=torch.float32, device=self.device)
        tng_t = (
            torch.as_tensor(tangents_world, dtype=torch.float32, device=self.device)
            if tangents_world is not None
            else None
        )
        n = len(pts_t)
        hull_viol_rate = np.zeros(n, dtype=np.float32)
        outside_dt_mean = np.zeros(n, dtype=np.float32)
        free_space_viol = np.zeros(n, dtype=np.int32)
        occluded_cnt = np.zeros(n, dtype=np.int32)
        visible_cnt = np.zeros(n, dtype=np.int32)
        edge_support_cnt = np.zeros(n, dtype=np.int32)
        tang_edge_support_cnt = np.zeros(n, dtype=np.int32)
        mask = np.zeros((self.num_views, n), bool) if return_tangent_mask else None
        edge_mask = np.zeros_like(mask) if mask is not None else None
        edge_cost_mean = np.zeros(n, dtype=np.float32)
        tang_edge_cost_mean = np.zeros(n, dtype=np.float32)
        depth_jump_mean = np.zeros(n, dtype=np.float32)

        cos_32 = math.cos(math.radians(32.0))

        for s in range(0, n, chunk_size):
            e = min(n, s + chunk_size)
            X = pts_t[s:e]
            Xc = torch.einsum("vij,bj->vbi", self.R, X) + self.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = self.fx[:, None] * (Xc[:, :, 0] / z) + self.cx[:, None]
            v = self.fy[:, None] * (Xc[:, :, 1] / z) + self.cy[:, None]
            in_frustum = (Xc[:, :, 2] > 0.2) & (u >= 0.0) & (u <= self.w - 1.0) & (v >= 0.0) & (v <= self.h - 1.0)

            gx = 2.0 * (u / (self.w - 1.0)) - 1.0
            gy = 2.0 * (v / (self.h - 1.0)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
            sampled = F.grid_sample(
                self.maps[:, :4, :, :], grid, mode="bilinear", padding_mode="border", align_corners=True
            ).squeeze(-1)
            sampled_d = F.grid_sample(
                self.maps[:, 4:6, :, :], grid, mode="nearest", padding_mode="border", align_corners=True
            ).squeeze(-1)

            alpha = sampled[:, 0, :]
            out_dt = sampled[:, 1, :]
            edt = sampled[:, 2, :]
            surf_d = sampled_d[:, 0, :]
            d_jump = sampled_d[:, 1, :]

            in_f_f = in_frustum.float()
            in_f_cnt = in_f_f.sum(dim=0)
            sky_viol = (in_frustum & (alpha < 0.03)).float().sum(dim=0) / in_f_cnt.clamp(min=1.0)
            hull_viol = torch.where(in_f_cnt >= 2.0, sky_viol, torch.ones_like(sky_viol))
            hull_viol_rate[s:e] = hull_viol.cpu().numpy()
            outside_dt_mean[s:e] = ((out_dt * in_f_f).sum(dim=0) / in_f_cnt.clamp(min=1.0)).cpu().numpy()

            smooth_opaque = self.has_depth[:, None] & in_frustum & (alpha > 0.95) & (surf_d > 0.2) & (d_jump < 0.004)
            fsv = smooth_opaque & (z < surf_d - 6.0 * pixel_scale)
            free_space_viol[s:e] = fsv.sum(dim=0).cpu().numpy()

            occluded_on_depth = smooth_opaque & (z > surf_d + 5.0 * pixel_scale)
            occluded_cnt[s:e] = occluded_on_depth.sum(dim=0).cpu().numpy()
            vis = in_frustum & (~occluded_on_depth)
            visible_cnt[s:e] = vis.sum(dim=0).cpu().numpy()

            sup = vis & (edt <= 2.4)
            edge_support_cnt[s:e] = sup.sum(dim=0).cpu().numpy()

            trunc_edt = torch.clamp(edt, max=8.0)
            vis_f = vis.float()
            denom = vis_f.sum(dim=0).clamp(min=1.0)
            edge_cost_mean[s:e] = ((trunc_edt * vis_f).sum(dim=0) / denom).cpu().numpy()

            if tng_t is not None:
                T_b = tng_t[s:e]
                Tc = torch.einsum("vij,bj->vbi", self.R, T_b)
                du = self.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
                dv = self.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
                proj_t = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
                tgt_t = F.normalize(
                    F.grid_sample(self.tang2d, grid, mode="bilinear", padding_mode="border", align_corners=True)
                    .squeeze(-1)
                    .transpose(1, 2),
                    dim=-1,
                    eps=1e-6,
                )
                agree = (proj_t * tgt_t).sum(dim=-1).abs()
                tsup = vis & (edt <= 2.35) & (agree >= cos_32)
                if mask is not None:
                    mask[:, s:e] = tsup.cpu().numpy()
                    edge_mask[:, s:e] = sup.cpu().numpy()
                tang_edge_support_cnt[s:e] = tsup.sum(dim=0).cpu().numpy()
                t_cost = trunc_edt + 1.15 * (1.0 - agree)
                tang_edge_cost_mean[s:e] = ((t_cost * vis_f).sum(dim=0) / denom).cpu().numpy()
            else:
                tang_edge_support_cnt[s:e] = edge_support_cnt[s:e]
                tang_edge_cost_mean[s:e] = edge_cost_mean[s:e]

            d_vis = (self.has_depth[:, None] & vis).float()
            d_denom = d_vis.sum(dim=0).clamp(min=1.0)
            depth_jump_mean[s:e] = ((d_jump * d_vis).sum(dim=0) / d_denom).cpu().numpy()

        return {
            **({"tangent_mask": mask, "edge_mask": edge_mask} if mask is not None else {}),
            "hull_viol_rate": hull_viol_rate,
            "outside_dt_mean": outside_dt_mean,
            "free_space_viol": free_space_viol,
            "occluded_cnt": occluded_cnt,
            "visible_cnt": visible_cnt,
            "edge_support_cnt": edge_support_cnt,
            "tang_edge_support_cnt": tang_edge_support_cnt,
            "edge_cost_mean": edge_cost_mean,
            "tang_edge_cost_mean": tang_edge_cost_mean,
            "depth_jump_mean": depth_jump_mean,
        }

    @torch.no_grad()
    def score_ray_candidates(
        self,
        cam_centers: np.ndarray,
        rays: np.ndarray,
        z_grid: np.ndarray,
        pixel_scale: float,
        tangents_3d: np.ndarray | None = None,
        fsv_margin_p: float = 5.0,
        node_chunk: int = 2048,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (total_cost (M,K), hull_viol_rate (M,K)) for M rays x K depth hypotheses."""
        m, k = z_grid.shape
        total_cost = np.zeros((m, k), dtype=np.float32)
        hull_viol_out = np.zeros((m, k), dtype=np.float32)
        cos_32 = math.cos(math.radians(32.0))

        for s in range(0, m, node_chunk):
            e = min(m, s + node_chunk)
            o_t = torch.as_tensor(cam_centers[s:e], dtype=torch.float32, device=self.device)[:, None, :]
            r_t = torch.as_tensor(rays[s:e], dtype=torch.float32, device=self.device)[:, None, :]
            zg_t = torch.as_tensor(z_grid[s:e], dtype=torch.float32, device=self.device)[:, :, None]
            pts = (o_t + zg_t * r_t).reshape(-1, 3)

            Xc = torch.einsum("vij,nj->vni", self.R, pts) + self.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = self.fx[:, None] * (Xc[:, :, 0] / z) + self.cx[:, None]
            v = self.fy[:, None] * (Xc[:, :, 1] / z) + self.cy[:, None]
            in_frustum = (Xc[:, :, 2] > 0.2) & (u >= 0.0) & (u <= self.w - 1.0) & (v >= 0.0) & (v <= self.h - 1.0)

            gx = 2.0 * (u / (self.w - 1.0)) - 1.0
            gy = 2.0 * (v / (self.h - 1.0)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
            sampled = F.grid_sample(
                self.maps[:, :4, :, :], grid, mode="bilinear", padding_mode="border", align_corners=True
            ).squeeze(-1)
            sampled_d = F.grid_sample(
                self.maps[:, 4:6, :, :], grid, mode="nearest", padding_mode="border", align_corners=True
            ).squeeze(-1)

            alpha = sampled[:, 0, :]
            out_dt = sampled[:, 1, :]
            edt = sampled[:, 2, :]
            surf_d = sampled_d[:, 0, :]
            d_jump = sampled_d[:, 1, :]

            in_f_f = in_frustum.float()
            in_f_cnt = in_f_f.sum(dim=0)
            sky_viol = (in_frustum & (alpha < 0.03)).float().sum(dim=0) / in_f_cnt.clamp(min=1.0)
            h_viol = torch.where(in_f_cnt >= 2.0, sky_viol, torch.ones_like(sky_viol))
            out_pen = (out_dt * in_f_f).sum(dim=0) / in_f_cnt.clamp(min=1.0)

            smooth_opaque = self.has_depth[:, None] & in_frustum & (alpha > 0.95) & (surf_d > 0.2) & (d_jump < 0.004)
            # Soft + hard foreground free-space penalty eliminates subtle 5p-6p ray-depth bias on all nodes
            pen_depth = torch.clamp((surf_d - fsv_margin_p * pixel_scale - z) / max(pixel_scale, 1e-6), min=0.0)
            fsv_pen = (torch.where(smooth_opaque, pen_depth, 0.0)).sum(dim=0) * 2.2 + (
                smooth_opaque & (z < surf_d - 5.8 * pixel_scale)
            ).float().sum(dim=0) * 6.5

            occluded = smooth_opaque & (z > surf_d + 4.8 * pixel_scale)
            vis = in_frustum & (~occluded)
            vis_f = vis.float()
            trunc_edt = torch.clamp(edt, max=7.0)

            if tangents_3d is not None:
                T_b = (
                    torch.as_tensor(tangents_3d[s:e], dtype=torch.float32, device=self.device)[:, None, :]
                    .expand(-1, k, -1)
                    .reshape(-1, 3)
                )
                Tc = torch.einsum("vij,nj->vni", self.R, T_b)
                du = self.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
                dv = self.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
                proj_t = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
                tgt_t = F.normalize(
                    F.grid_sample(self.tang2d, grid, mode="bilinear", padding_mode="border", align_corners=True)
                    .squeeze(-1)
                    .transpose(1, 2),
                    dim=-1,
                    eps=1e-6,
                )
                agree = (proj_t * tgt_t).sum(dim=-1).abs()
                edge_c = ((trunc_edt + 1.1 * (1.0 - agree)) * vis_f).sum(dim=0) / vis_f.sum(dim=0).clamp(min=1.0)
                sup_bonus = 0.28 * (vis & (edt <= 1.9) & (agree >= cos_32)).float().sum(dim=0)
            else:
                edge_c = (trunc_edt * vis_f).sum(dim=0) / vis_f.sum(dim=0).clamp(min=1.0)
                sup_bonus = 0.22 * (vis & (edt <= 1.8)).float().sum(dim=0)

            cost = edge_c + 35.0 * torch.clamp(h_viol - 0.04, min=0.0) + 1.5 * out_pen + fsv_pen - sup_bonus
            total_cost[s:e] = cost.reshape(e - s, k).cpu().numpy()
            hull_viol_out[s:e] = h_viol.reshape(e - s, k).cpu().numpy()

        return total_cost, hull_viol_out


def _compute_polyline_tangents(pts: np.ndarray) -> np.ndarray:
    n = len(pts)
    tang = np.zeros_like(pts)
    if n == 1:
        tang[0] = np.array([1.0, 0.0, 0.0])
        return tang
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    if n > 2:
        tang[1:-1] = pts[2:] - pts[:-2]
    nrm = np.linalg.norm(tang, axis=1, keepdims=True)
    return np.where(nrm > 1e-12, tang / np.maximum(nrm, 1e-12), np.array([1.0, 0.0, 0.0]))


def _ray_aabb_interval(
    cam_o: np.ndarray, rays: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray, z_fallback: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    inv_d = np.where(np.abs(rays) > 1e-9, 1.0 / np.where(np.abs(rays) > 1e-9, rays, 1.0), 1e9)
    t0 = (bbox_min[None, :] - cam_o) * inv_d
    t1 = (bbox_max[None, :] - cam_o) * inv_d
    tmin = np.max(np.minimum(t0, t1), axis=1)
    tmax = np.min(np.maximum(t0, t1), axis=1)
    z_cap = max(z_fallback * 2.5, 10.0)
    valid = (tmax > tmin) & (tmax > 0.15)
    z_lo = np.where(valid, np.maximum(tmin, 0.15), max(0.2, 0.5 * z_fallback))
    z_hi = np.where(valid, np.minimum(tmax, z_cap), 1.6 * z_fallback)
    bad = z_hi <= z_lo + 1e-3
    z_lo[bad] = max(0.2, 0.5 * z_fallback)
    z_hi[bad] = 1.6 * z_fallback
    return z_lo, z_hi


def _clean_parent_chains(
    parents: list[ParentFragmentChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
    num_ray_samples: int = 88,
) -> tuple[list[CleanedChainSegment], dict[str, Any]]:
    if not parents:
        return [], {"cleaned_segments": 0}

    offsets: list[tuple[int, int]] = []
    all_pts_list: list[np.ndarray] = []
    all_state_list: list[np.ndarray] = []
    cur = 0
    for ch in parents:
        m = len(ch.points_3d)
        offsets.append((cur, cur + m))
        all_pts_list.append(ch.points_3d)
        all_state_list.append(ch.state)
        cur += m

    all_pts = np.concatenate(all_pts_list, axis=0)
    all_state = np.concatenate(all_state_list, axis=0)
    max_fsv_allowed = max(1, int(0.12 * evaluator.num_depth_views))
    init_eval = evaluator.query_points(all_pts, pixel_scale=p_med)
    init_hull_bad = init_eval["hull_viol_rate"] > 0.055
    init_fsv_bad = init_eval["free_space_viol"] > max_fsv_allowed

    trusted_mask = (all_state == 1) & (~init_hull_bad) & (init_eval["free_space_viol"] <= max_fsv_allowed)
    if np.any(trusted_mask):
        t_pts = all_pts[trusted_mask]
        bbox_min = np.percentile(t_pts, 0.2, axis=0) - 0.08
        bbox_max = np.percentile(t_pts, 99.8, axis=0) + 0.08
    else:
        bbox_min = np.array([-1.5, -1.5, -1.5])
        bbox_max = np.array([1.5, 1.5, 1.5])

    needs_repair = init_hull_bad | init_fsv_bad | ((all_state == 2) & (init_eval["edge_support_cnt"] < 3))
    for pid, ch in enumerate(parents):
        lo, hi = offsets[pid]
        if hi - lo >= 2:
            dz = np.abs(np.diff(ch.fitted_z))
            jump = dz > 5.0 * ch.node_pixel[:-1]
            if np.any(jump):
                idx = np.where(jump)[0]
                needs_repair[lo + idx] = True
                needs_repair[lo + idx + 1] = True

    repaired_pts = all_pts.copy()
    was_repaired = np.zeros(len(all_pts), dtype=bool)
    flagged_indices = np.where(needs_repair)[0]

    if len(flagged_indices) > 0:
        node_cam_o = np.zeros((len(flagged_indices), 3), dtype=np.float64)
        node_rays = np.zeros((len(flagged_indices), 3), dtype=np.float64)
        node_z_orig = np.zeros(len(flagged_indices), dtype=np.float64)
        node_z_raw = np.zeros((len(flagged_indices),), dtype=np.float64)
        node_z_sec = np.zeros((len(flagged_indices),), dtype=np.float64)

        parent_of_node = np.empty(len(all_pts), dtype=np.int32)
        local_of_node = np.empty(len(all_pts), dtype=np.int32)
        for pid, (lo, hi) in enumerate(offsets):
            parent_of_node[lo:hi] = pid
            local_of_node[lo:hi] = np.arange(hi - lo, dtype=np.int32)

        for k_idx, g_idx in enumerate(flagged_indices):
            ch = parents[parent_of_node[g_idx]]
            li = local_of_node[g_idx]
            node_cam_o[k_idx] = ch.cam_center
            node_rays[k_idx] = ch.rays[li]
            node_z_orig[k_idx] = ch.fitted_z[li]
            node_z_raw[k_idx] = ch.raw_z[li]
            node_z_sec[k_idx] = ch.second_z[li]

        z_med_fb = float(np.median(node_z_orig)) if len(node_z_orig) > 0 else 3.0
        z_lo, z_hi = _ray_aabb_interval(node_cam_o, node_rays, bbox_min, bbox_max, z_fallback=z_med_fb)
        u_lin = np.linspace(0.0, 1.0, num_ray_samples, dtype=np.float64)[None, :]
        z_uniform = z_lo[:, None] + (z_hi - z_lo)[:, None] * u_lin
        extra_z = np.stack(
            [
                np.clip(node_z_orig, z_lo, z_hi),
                np.where(np.isfinite(node_z_raw), np.clip(node_z_raw, z_lo, z_hi), 0.5 * (z_lo + z_hi)),
                np.where(np.isfinite(node_z_sec), np.clip(node_z_sec, z_lo, z_hi), 0.5 * (z_lo + z_hi)),
            ],
            axis=1,
        )
        z_grid = np.concatenate([z_uniform, extra_z], axis=1)
        z_grid.sort(axis=1)

        unary_cost, _ = evaluator.score_ray_candidates(node_cam_o, node_rays, z_grid, pixel_scale=p_med)
        orig_dist_p = np.abs(z_grid - node_z_orig[:, None]) / max(p_med, 1e-4)
        unary_cost += 0.03 * np.minimum(orig_dist_p, 20.0).astype(np.float32)

        flag_pos = np.full(len(all_pts), -1, dtype=np.int32)
        flag_pos[flagged_indices] = np.arange(len(flagged_indices), dtype=np.int32)

        k_tot = z_grid.shape[1]
        for pid, ch in enumerate(parents):
            lo, hi = offsets[pid]
            f_slice = flag_pos[lo:hi]
            if not np.any(f_slice >= 0):
                continue
            m_len = hi - lo
            chain_z = ch.fitted_z.copy()
            c_z = np.repeat(chain_z[:, None], k_tot, axis=1)
            c_cost = np.zeros((m_len, k_tot), dtype=np.float32)
            for li in range(m_len):
                fp = f_slice[li]
                if fp >= 0:
                    c_z[li] = z_grid[fp]
                    c_cost[li] = unary_cost[fp]
                else:
                    c_cost[li, 1:] = 1e4

            dp = c_cost[0].copy()
            back = np.zeros((m_len, k_tot), dtype=np.int32)
            lam_step = 0.45
            max_jump_pen = 3.2
            for li in range(1, m_len):
                p_scale = max(float(ch.node_pixel[li]), 1e-4)
                dz_p = np.abs(c_z[li - 1, :, None] - c_z[li, None, :]) / p_scale
                trans = lam_step * np.minimum(dz_p, max_jump_pen / lam_step).astype(np.float32)
                scores = dp[:, None] + trans
                best_prev = np.argmin(scores, axis=0)
                back[li] = best_prev
                dp = c_cost[li] + scores[best_prev, np.arange(k_tot)]

            curr_k = int(np.argmin(dp))
            chosen_z = np.empty(m_len, dtype=np.float64)
            for li in range(m_len - 1, -1, -1):
                chosen_z[li] = c_z[li, curr_k]
                curr_k = int(back[li, curr_k])

            for li in range(m_len):
                if f_slice[li] >= 0 and abs(chosen_z[li] - ch.fitted_z[li]) > 0.20 * ch.node_pixel[li]:
                    g_i = lo + li
                    repaired_pts[g_i] = ch.cam_center + chosen_z[li] * ch.rays[li]
                    was_repaired[g_i] = True

    post_eval = evaluator.query_points(repaired_pts, pixel_scale=p_med)
    valid_node = (
        (post_eval["hull_viol_rate"] <= 0.065)
        & (post_eval["free_space_viol"] <= max_fsv_allowed)
        & (post_eval["edge_support_cnt"] >= 2)
        & np.all(repaired_pts >= bbox_min[None, :] - 0.05, axis=1)
        & np.all(repaired_pts <= bbox_max[None, :] + 0.05, axis=1)
    )

    cleaned_segments: list[CleanedChainSegment] = []
    next_cid = 0
    cos_turn_min = float(np.cos(np.deg2rad(62.0)))

    for pid, ch in enumerate(parents):
        lo, hi = offsets[pid]
        v_mask = valid_node[lo:hi]
        pts_c = repaired_pts[lo:hi]
        px_c = ch.node_pixel
        sup_c = post_eval["edge_support_cnt"][lo:hi]
        rep_c = was_repaired[lo:hi]
        djump_c = post_eval["depth_jump_mean"][lo:hi]

        idx = 0
        m_len = hi - lo
        while idx < m_len:
            if not v_mask[idx]:
                idx += 1
                continue
            run_start = idx
            idx += 1
            while idx < m_len and v_mask[idx]:
                step_3d = float(np.linalg.norm(pts_c[idx] - pts_c[idx - 1]))
                if step_3d > 5.0 * max(float(px_c[idx]), float(px_c[idx - 1])):
                    break
                if idx - run_start >= 2:
                    v1 = pts_c[idx - 1] - pts_c[idx - 2]
                    v2 = pts_c[idx] - pts_c[idx - 1]
                    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if n1 > 1e-8 and n2 > 1e-8 and float(np.dot(v1, v2) / (n1 * n2)) < cos_turn_min:
                        break
                idx += 1

            if idx - run_start >= 2:
                sl = slice(run_start, idx)
                sub_pts = pts_c[sl].copy()
                arc_l = float(np.linalg.norm(np.diff(sub_pts, axis=0), axis=1).sum())
                if arc_l >= 1.2 * float(np.median(px_c[sl])):
                    vecs = sub_pts - ch.cam_center[None, :]
                    vnrm = np.linalg.norm(vecs, axis=1, keepdims=True)
                    rdirs = vecs / np.maximum(vnrm, 1e-9)
                    cleaned_segments.append(
                        CleanedChainSegment(
                            chain_id=next_cid,
                            parent_id=ch.parent_id,
                            source_view=ch.source_view,
                            cam_center=ch.cam_center.copy(),
                            points_3d=sub_pts,
                            tangents_3d=_compute_polyline_tangents(sub_pts),
                            ray_dirs=rdirs,
                            node_pixel=px_c[sl].copy(),
                            mv_support_views=sup_c[sl].copy(),
                            was_repaired=rep_c[sl].copy(),
                            is_silhouette_jump=bool(np.median(djump_c[sl]) > 0.015),
                        )
                    )
                    next_cid += 1

    stats = {
        "input_nodes": len(all_pts),
        "coarse_repaired_nodes": int(was_repaired.sum()),
        "cleaned_segments": len(cleaned_segments),
    }
    return cleaned_segments, stats


def _extract_complementary_seeds(
    bundle: MultiModalSceneBundle,
    base_segments: list[CleanedChainSegment],
    evaluator: GPUViewFieldEvaluator,
) -> tuple[list[CleanedChainSegment], dict[str, Any]]:
    extra_views = [v for v in bundle.train_views if not v.is_original_c2l_build and v.depth is not None and v.skeleton is not None]
    if not extra_views:
        return [], {"extra_seed_views": 0, "accepted_seed_segments": 0}

    p_med = bundle.median_pixel_scale
    base_pts = (
        np.concatenate([s.points_3d for s in base_segments], axis=0)
        if base_segments
        else np.zeros((0, 3), dtype=np.float64)
    )
    base_tree = cKDTree(base_pts) if len(base_pts) > 0 else None

    seed_parents: list[ParentFragmentChain] = []
    next_pid = 100000
    for vw in extra_views:
        assert vw.skeleton is not None and vw.front_depth is not None and vw.depth is not None
        alpha_dil = cv2.dilate((vw.alpha > 0.25).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cand_skel = vw.skeleton & (vw.edge_strength > 0.24) & alpha_dil
        chains_2d = trace_2d_skeleton_chains(cand_skel, min_pixels=8)
        R_c2w = vw.c2w[:3, :3]
        fx, fy, cx, cy = vw.fx, vw.fy, vw.cx, vw.cy
        fg_mask = (vw.alpha > 0.55) & (vw.front_depth > 0.2)

        for uv_full in chains_2d:
            idx_sub = list(range(0, len(uv_full) - 1, 2)) + [len(uv_full) - 1]
            uv_sub = uv_full[idx_sub].astype(np.float64)
            z_init = np.zeros(len(uv_sub), dtype=np.float64)
            states = np.ones(len(uv_sub), dtype=np.uint8)
            valid_nodes = np.ones(len(uv_sub), dtype=bool)

            for k_i, (u_val, v_val) in enumerate(uv_sub):
                ci, ri = int(round(u_val)), int(round(v_val))
                patch_fg = fg_mask[max(0, ri - 2) : min(vw.height, ri + 3), max(0, ci - 2) : min(vw.width, ci + 3)]
                if int(patch_fg.sum()) < 2:
                    valid_nodes[k_i] = False
                    continue
                patch_z = vw.front_depth[max(0, ri - 2) : min(vw.height, ri + 3), max(0, ci - 2) : min(vw.width, ci + 3)][patch_fg]
                z0 = float(np.percentile(patch_z, 25.0))
                z_init[k_i] = z0
                p_loc = z0 / math.sqrt(fx * fy)
                if vw.alpha[ri, ci] < 0.80 or float(patch_z.max() - patch_z.min()) > 4.0 * p_loc:
                    states[k_i] = 2

            if int(valid_nodes.sum()) < 4:
                continue
            uv_sub, z_init, states = uv_sub[valid_nodes], z_init[valid_nodes], states[valid_nodes]
            cam_dirs = np.stack([(uv_sub[:, 0] - cx) / fx, (uv_sub[:, 1] - cy) / fy, np.ones(len(uv_sub))], axis=1)
            rays_w = cam_dirs @ R_c2w.T
            pts_3d = vw.cam_center[None, :] + z_init[:, None] * rays_w
            if base_tree is not None:
                d3_init, _ = base_tree.query(pts_3d, k=1)
                if float(np.mean(d3_init > 2.8 * p_med)) < 0.55:
                    continue

            node_px = z_init / float(np.sqrt(fx * fy))
            seed_parents.append(
                ParentFragmentChain(
                    parent_id=next_pid,
                    source_view=vw.view_name,
                    cam_center=vw.cam_center.copy(),
                    uv=uv_sub,
                    rays=rays_w,
                    fitted_z=z_init,
                    raw_z=z_init.copy(),
                    second_z=np.full(len(uv_sub), np.nan),
                    state=states,
                    node_pixel=node_px,
                    points_3d=pts_3d,
                    is_complementary_seed=True,
                )
            )
            next_pid += 1

    if not seed_parents:
        return [], {"extra_seed_views": len(extra_views), "accepted_seed_segments": 0}

    cleaned_seeds, _ = _clean_parent_chains(seed_parents, evaluator, p_med, num_ray_samples=72)
    eff_min_mv = 5 if len(bundle.train_views) >= 30 else 4
    strong_seeds: list[CleanedChainSegment] = []
    next_id = max((s.chain_id for s in base_segments), default=-1) + 1
    for seg in cleaned_seeds:
        if float(np.median(seg.mv_support_views)) < eff_min_mv:
            continue
        if base_tree is not None:
            d3_post, _ = base_tree.query(seg.points_3d, k=1)
            if float(np.mean(d3_post > 2.5 * p_med)) < 0.50:
                continue
        seg.chain_id = next_id
        next_id += 1
        strong_seeds.append(seg)

    return strong_seeds, {"extra_seed_views": len(extra_views), "accepted_seed_segments": len(strong_seeds)}


def _polish_consolidated_ridges_along_view_normal(
    ridges: list[ConsolidatedRidgeChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
    half_window_p: float = 4.0,
    num_fine_steps: int = 17,
) -> dict[str, Any]:
    """Polish consolidated 3D ridges along their mean camera-ray normal plane to eliminate free-space & depth bias."""
    if not ridges:
        return {"polished_ridge_nodes": 0}

    cams_np = evaluator.cams.cpu().numpy().astype(np.float64)
    offsets: list[tuple[int, int]] = []
    p0_list, n_ray_list, tang_list = [], [], []
    cur = 0

    for r in ridges:
        pts = r.points_3d
        m = len(pts)
        offsets.append((cur, cur + m))
        tng = _compute_polyline_tangents(pts)
        # Mean viewing direction from cameras to ridge midpoint
        mid = pts[m // 2]
        v_vecs = mid[None, :] - cams_np
        v_Mean = (v_vecs / np.maximum(np.linalg.norm(v_vecs, axis=1, keepdims=True), 1e-9)).mean(axis=0)
        v_nrm = float(np.linalg.norm(v_Mean))
        v_unit = v_Mean / v_nrm if v_nrm > 1e-8 else np.array([0.0, 0.0, 1.0])

        # Project v_unit perpendicular to local 3D curve tangent so shift never slides along the curve!
        n_perp = v_unit[None, :] - (tng @ v_unit)[:, None] * tng
        np_len = np.linalg.norm(n_perp, axis=1, keepdims=True)
        fallback = np.cross(tng, np.array([[1.0, 0.0, 0.0]]))
        fb_len = np.linalg.norm(fallback, axis=1, keepdims=True)
        n_dir = np.where(np_len > 1e-6, n_perp / np.maximum(np_len, 1e-9), fallback / np.maximum(fb_len, 1e-9))

        p0_list.append(pts)
        n_ray_list.append(n_dir)
        tang_list.append(tng)
        cur += m

    p0_all = np.concatenate(p0_list, axis=0)
    n_ray_all = np.concatenate(n_ray_list, axis=0)
    tang_all = np.concatenate(tang_list, axis=0)

    offsets_p = np.linspace(-half_window_p, half_window_p, num_fine_steps, dtype=np.float64)[None, :]
    # Parameterize X(k) = (p0_all - R_shift * n_ray) + (R_shift + offset_k * p_med) * n_ray with positive pseudo-z
    R_shift = 10.0 * p_med
    pseudo_cam = p0_all - R_shift * n_ray_all
    s_grid = np.repeat(R_shift + p_med * offsets_p, len(p0_all), axis=0)

    unary_cost, _ = evaluator.score_ray_candidates(
        pseudo_cam, n_ray_all, s_grid, pixel_scale=p_med, tangents_3d=tang_all, fsv_margin_p=5.4
    )
    unary_cost += 0.06 * np.abs(offsets_p).astype(np.float32)

    step_diff_p = np.abs(offsets_p.T - offsets_p).astype(np.float32)
    base_trans = 0.70 * np.minimum(step_diff_p, 3.5)
    mid_k = num_fine_steps // 2
    shifted_nodes = 0
    shifts_p: list[float] = []

    for r, (lo, hi) in zip(ridges, offsets):
        m_len = hi - lo
        c_cost = unary_cost[lo:hi]
        dp = c_cost[0].copy()
        back = np.zeros((m_len, num_fine_steps), dtype=np.int32)
        for li in range(1, m_len):
            scores = dp[:, None] + base_trans
            best_prev = np.argmin(scores, axis=0)
            back[li] = best_prev
            dp = c_cost[li] + scores[best_prev, np.arange(num_fine_steps)]

        curr_k = int(np.argmin(dp))
        chosen_off_p = np.empty(m_len, dtype=np.float64)
        for li in range(m_len - 1, -1, -1):
            chosen_off_p[li] = float(offsets_p[0, curr_k])
            if curr_k != mid_k:
                shifted_nodes += 1
            curr_k = int(back[li, curr_k])

        shifts_p.extend(np.abs(chosen_off_p).tolist())
        r.points_3d = p0_all[lo:hi] + (chosen_off_p[:, None] * p_med) * n_ray_all[lo:hi]

    return {
        "total_ridge_nodes": len(p0_all),
        "polished_shifted_nodes": shifted_nodes,
        "median_normal_polish_p": round(float(np.median(shifts_p)) if shifts_p else 0.0, 4),
        "p90_normal_polish_p": round(float(np.percentile(shifts_p, 90)) if shifts_p else 0.0, 4),
    }


def _order_and_resample_cluster_points(
    pts: np.ndarray, weights: np.ndarray, spacing: float
) -> np.ndarray:
    n = len(pts)
    if n <= 2:
        return pts.copy()

    k_nn = min(n, 16)
    tree = cKDTree(pts)
    dists, idxs = tree.query(pts, k=k_nn)
    if k_nn == 1:
        return pts.copy()

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    max_edge = max(spacing * 8.0, float(np.percentile(dists[:, min(2, k_nn - 1)], 98)) * 2.5)
    for i in range(n):
        for d_val, j_val in zip(dists[i, 1:], idxs[i, 1:]):
            j = int(j_val)
            w_d = float(d_val)
            if w_d <= max_edge:
                adj[i].append((j, w_d))
                adj[j].append((i, w_d))

    rows_g, cols_g = [], []
    for i in range(n):
        for j, _ in adj[i]:
            rows_g.append(i)
            cols_g.append(j)
    if rows_g:
        g_mat = csr_matrix((np.ones(len(rows_g)), (rows_g, cols_g)), shape=(n, n))
        n_comp, labels = connected_components(g_mat, directed=False)
    else:
        n_comp, labels = n, np.arange(n)

    if n_comp > 1:
        comp_pts = [np.where(labels == c)[0] for c in range(n_comp)]
        connected = {0}
        rem = set(range(1, n_comp))
        while rem:
            u_nodes = np.concatenate([comp_pts[c] for c in connected])
            u_tree = cKDTree(pts[u_nodes])
            best_d = 1e18
            best_pair = (0, 0, 0)
            for rc in rem:
                r_nodes = comp_pts[rc]
                d_q, idx_q = u_tree.query(pts[r_nodes], k=1)
                min_pos = int(np.argmin(d_q))
                if float(d_q[min_pos]) < best_d:
                    best_d = float(d_q[min_pos])
                    best_pair = (int(u_nodes[idx_q[min_pos]]), int(r_nodes[min_pos]), rc)
            a_i, b_i, chosen_c = best_pair
            adj[a_i].append((b_i, best_d))
            adj[b_i].append((a_i, best_d))
            connected.add(chosen_c)
            rem.remove(chosen_c)

    def dijkstra(src: int) -> np.ndarray:
        dist = np.full(n, np.inf, dtype=np.float64)
        dist[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist[u]:
                continue
            for v, w_uv in adj[u]:
                nd = d_u + w_uv
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist

    d0 = dijkstra(0)
    end_a = int(np.argmax(np.where(np.isfinite(d0), d0, -1.0)))
    d_from_a = dijkstra(end_a)
    end_b = int(np.argmax(np.where(np.isfinite(d_from_a), d_from_a, -1.0)))
    d_from_b = dijkstra(end_b)

    total_span = float(d_from_a[end_b])
    if not np.isfinite(total_span) or total_span < spacing * 0.8:
        return np.vstack([pts[end_a], pts[end_b]])

    s_coord = np.clip(0.5 * (d_from_a + (total_span - d_from_b)), 0.0, total_span)
    num_bins = max(3, int(np.ceil(total_span / spacing)) + 1)
    s_samples = np.linspace(0.0, total_span, num_bins, dtype=np.float64)
    bandwidth = max(spacing * 0.85, 1e-5)

    diff_s = (s_samples[:, None] - s_coord[None, :]) / bandwidth
    kern = np.exp(-0.5 * (diff_s**2)) * weights[None, :]
    k_sum = kern.sum(axis=1, keepdims=True)
    valid_bin = k_sum[:, 0] > 1e-10
    ridge_pts = np.zeros((num_bins, 3), dtype=np.float64)
    if np.any(valid_bin):
        ridge_pts[valid_bin] = (kern[valid_bin] @ pts) / k_sum[valid_bin]
    if not np.all(valid_bin):
        nearest = np.argmin(np.abs(s_samples[~valid_bin, None] - s_coord[None, :]), axis=1)
        ridge_pts[~valid_bin] = pts[nearest]

    keep = [0]
    for i in range(1, len(ridge_pts)):
        if float(np.linalg.norm(ridge_pts[i] - ridge_pts[keep[-1]])) >= spacing * 0.25 or i == len(ridge_pts) - 1:
            keep.append(i)
    if len(keep) < 2:
        return np.vstack([ridge_pts[0], ridge_pts[-1]])
    return ridge_pts[keep]


def _consolidate_ray_anisotropic_scms(
    segments: list[CleanedChainSegment],
    p_med: float,
    num_scms_iters: int = 6,
) -> tuple[list[ConsolidatedRidgeChain], dict[str, Any]]:
    if not segments:
        return [], {"output_consolidated_ridges": 0}

    p = p_med
    offsets: list[tuple[int, int]] = []
    pts_list, tang_list, ray_list, seg_id_list, wt_list = [], [], [], [], []
    cur = 0
    for idx, seg in enumerate(segments):
        m = len(seg.points_3d)
        offsets.append((cur, cur + m))
        pts_list.append(seg.points_3d)
        tang_list.append(seg.tangents_3d)
        ray_list.append(seg.ray_dirs)
        seg_id_list.append(np.full(m, idx, dtype=np.int32))
        w_node = np.clip(seg.mv_support_views.astype(np.float64), 1.0, 10.0) * np.where(seg.was_repaired, 0.85, 1.2)
        wt_list.append(w_node)
        cur += m

    X_orig = np.concatenate(pts_list, axis=0)
    X = X_orig.copy()
    T = np.concatenate(tang_list, axis=0)
    D_ray = np.concatenate(ray_list, axis=0)
    seg_of_pt = np.concatenate(seg_id_list, axis=0)
    W_pt = np.concatenate(wt_list, axis=0)

    search_r = 3.8 * p
    sigma_perp = 1.05 * p
    sigma_ray = 3.5 * p
    cos_tang_min = float(np.cos(np.deg2rad(28.0)))

    for _ in range(num_scms_iters):
        tree = cKDTree(X)
        dists, nbrs = tree.query(X, k=32, distance_upper_bound=search_r)
        valid = np.isfinite(dists) & (nbrs < len(X))
        safe_nbrs = np.where(valid, nbrs, 0)

        X_j = X[safe_nbrs]
        T_j = T[safe_nbrs]
        D_j = D_ray[safe_nbrs]
        W_j = W_pt[safe_nbrs]

        delta = X[:, None, :] - X_j
        d_along_ray = np.sum(delta * D_j, axis=-1)
        delta_perp_sq = np.maximum(np.sum(delta * delta, axis=-1) - d_along_ray**2, 0.0)
        mah_sq = (delta_perp_sq / (sigma_perp**2)) + ((d_along_ray**2) / (sigma_ray**2))

        t_align = np.abs(np.sum(T[:, None, :] * T_j, axis=-1))
        ang_ok = valid & (t_align >= cos_tang_min)
        omega = np.where(ang_ok, W_j * (t_align**4) * np.exp(-0.5 * mah_sq), 0.0)
        omega_sum = omega.sum(axis=1, keepdims=True)
        has_nbr = omega_sum[:, 0] > 1e-9

        X_bar = np.where(has_nbr[:, None], np.sum(omega[:, :, None] * X_j, axis=1) / np.maximum(omega_sum, 1e-9), X)
        sign_flip = np.where(np.sum(T[:, None, :] * T_j, axis=-1) >= 0.0, 1.0, -1.0)
        T_bar = np.sum((omega * sign_flip)[:, :, None] * T_j, axis=1)
        t_nrm = np.linalg.norm(T_bar, axis=1, keepdims=True)
        T_new = np.where(t_nrm > 1e-9, T_bar / np.maximum(t_nrm, 1e-9), T)

        raw_shift = X_bar - X
        normal_shift = raw_shift - np.sum(raw_shift * T_new, axis=1, keepdims=True) * T_new
        X_cand = X + 0.78 * normal_shift
        tot_disp = X_cand - X_orig
        disp_along_own_ray = np.sum(tot_disp * D_ray, axis=1, keepdims=True) * D_ray
        disp_perp_own_ray = tot_disp - disp_along_own_ray
        perp_norm = np.linalg.norm(disp_perp_own_ray, axis=1, keepdims=True)
        max_perp = 1.20 * p
        disp_perp_clamped = np.where(
            perp_norm > max_perp, disp_perp_own_ray * (max_perp / np.maximum(perp_norm, 1e-9)), disp_perp_own_ray
        )
        ray_mag = np.sum(tot_disp * D_ray, axis=1, keepdims=True)
        ray_clamped = np.clip(ray_mag, -5.5 * p, 5.5 * p) * D_ray
        X = X_orig + disp_perp_clamped + ray_clamped
        T = T_new

    # Cluster chains after ray-anisotropic SCMS contraction (using 1.25p 3D ball now that SCMS collapsed ray skew!)
    n_segs = len(segments)
    seg_pts = [X[lo:hi] for lo, hi in offsets]
    tree_final = cKDTree(X)
    query_r = 1.25 * p
    cos_merge = float(np.cos(np.deg2rad(24.0)))
    dists_m, nbrs_m = tree_final.query(X, k=20, distance_upper_bound=query_r)

    seg_starts = np.array([lo for lo, _ in offsets], dtype=np.int32)
    valid_m = np.isfinite(dists_m) & (nbrs_m < len(X))
    gi_arr, k_arr = np.nonzero(valid_m)
    gj_arr = nbrs_m[gi_arr, k_arr].astype(np.int32)
    sa_arr = seg_of_pt[gi_arr]
    sb_arr = seg_of_pt[gj_arr]
    diff_seg = sa_arr != sb_arr
    gi_arr, gj_arr, sa_arr, sb_arr = gi_arr[diff_seg], gj_arr[diff_seg], sa_arr[diff_seg], sb_arr[diff_seg]
    if len(gi_arr) > 0:
        dot_ok = np.abs(np.sum(T[gi_arr] * T[gj_arr], axis=1)) >= cos_merge
        gi_arr, gj_arr, sa_arr, sb_arr = gi_arr[dot_ok], gj_arr[dot_ok], sa_arr[dot_ok], sb_arr[dot_ok]
    lia_arr = gi_arr - seg_starts[sa_arr]
    lib_arr = gj_arr - seg_starts[sb_arr]

    pair_hits: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for sa_v, sb_v, lia_v, lib_v in zip(sa_arr.tolist(), sb_arr.tolist(), lia_arr.tolist(), lib_arr.tolist()):
        if sa_v < sb_v:
            pair_hits.setdefault((sa_v, sb_v), []).append((lia_v, lib_v))
        else:
            pair_hits.setdefault((sb_v, sa_v), []).append((lib_v, lia_v))

    parent_uf = np.arange(n_segs, dtype=np.int32)

    def find_uf(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = int(parent_uf[x])
        return x

    def union_uf(a: int, b: int) -> None:
        ra, rb = find_uf(a), find_uf(b)
        if ra != rb:
            parent_uf[rb] = ra

    merged_pair_count = 0
    for (s_a, s_b), hits in pair_hits.items():
        pts_a, pts_b = seg_pts[s_a], seg_pts[s_b]
        len_a, len_b = len(pts_a), len(pts_b)
        uniq_a = sorted({h[0] for h in hits})
        uniq_b = sorted({h[1] for h in hits})
        cov_a = len(uniq_a) / max(1, len_a)
        cov_b = len(uniq_b) / max(1, len_b)

        is_contained = max(cov_a, cov_b) >= 0.40 and min(len(uniq_a), len(uniq_b)) >= 3
        is_echelon = (
            min(len(uniq_a), len(uniq_b)) >= 3
            and (uniq_a[0] <= 1 or uniq_a[-1] >= len_a - 2)
            and (uniq_b[0] <= 1 or uniq_b[-1] >= len_b - 2)
        )
        if not (is_contained or is_echelon):
            continue

        corr = np.corrcoef([h[0] for h in hits], [h[1] for h in hits])[0, 1] if len(hits) >= 3 else 1.0
        b_oriented = pts_b if (not np.isfinite(corr) or corr >= 0) else pts_b[::-1]
        d_b_to_a, _ = cKDTree(pts_a).query(b_oriented, k=1)
        d_a_to_b, _ = cKDTree(b_oriented).query(pts_a, k=1)
        a_far_start = int(np.sum(d_a_to_b[: min(6, len_a)] > 2.3 * p))
        b_far_start = int(np.sum(d_b_to_a[: min(6, len_b)] > 2.3 * p))
        a_far_end = int(np.sum(d_a_to_b[max(0, len_a - 6) :] > 2.3 * p))
        b_far_end = int(np.sum(d_b_to_a[max(0, len_b - 6) :] > 2.3 * p))
        if (a_far_start >= 3 and b_far_start >= 3) or (a_far_end >= 3 and b_far_end >= 3):
            continue

        union_uf(s_a, s_b)
        merged_pair_count += 1

    clusters: dict[int, list[int]] = {}
    for s_idx in range(n_segs):
        clusters.setdefault(find_uf(s_idx), []).append(s_idx)

    ridges: list[ConsolidatedRidgeChain] = []
    next_rid = 0
    for _, member_ids in sorted(clusters.items()):
        if len(member_ids) == 1:
            seg = segments[member_ids[0]]
            lo, hi = offsets[member_ids[0]]
            r_pts = X[lo:hi].copy()
            views = [seg.source_view]
            pids = [seg.parent_id]
            is_sil = seg.is_silhouette_jump
            conf = float(np.mean(seg.mv_support_views))
            px_scale = float(np.median(seg.node_pixel))
        else:
            c_pts = np.concatenate([X[offsets[m][0] : offsets[m][1]] for m in member_ids], axis=0)
            c_wts = np.concatenate([W_pt[offsets[m][0] : offsets[m][1]] for m in member_ids], axis=0)
            px_scale = float(np.median(np.concatenate([segments[m].node_pixel for m in member_ids])))
            r_pts = _order_and_resample_cluster_points(c_pts, c_wts, spacing=max(0.65 * px_scale, 1e-4))
            views = sorted({segments[m].source_view for m in member_ids})
            pids = sorted({segments[m].parent_id for m in member_ids})
            is_sil = sum(1 for m in member_ids if segments[m].is_silhouette_jump) >= (len(member_ids) / 2.0)
            conf = float(np.mean(np.concatenate([segments[m].mv_support_views for m in member_ids])))

        if len(r_pts) < 2:
            continue
        arc_len_r = float(np.linalg.norm(np.diff(r_pts, axis=0), axis=1).sum())
        if arc_len_r < 1.6 * px_scale:
            continue
        # Drop weak single-view short noise streaks not corroborated strongly across views
        if len(member_ids) == 1 and conf < 2.3 and arc_len_r < 3.5 * px_scale:
            continue

        # Universal sharp corner split (> 50 deg turn) so L-corners split cleanly at apex
        sub_polylines = [r_pts]
        if len(r_pts) >= 5:
            step_med = float(np.median(np.linalg.norm(np.diff(r_pts, axis=0), axis=1)))
            k_arm = max(2, min((len(r_pts) - 1) // 2, int(round(2.4 * px_scale / max(step_med, 1e-6)))))
            cos_thr = float(np.cos(np.deg2rad(50.0)))
            turn_cos = np.ones(len(r_pts), dtype=np.float64)
            for vi in range(k_arm, len(r_pts) - k_arm):
                v_in = r_pts[vi] - r_pts[vi - k_arm]
                v_out = r_pts[vi + k_arm] - r_pts[vi]
                l_in, l_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
                if l_in >= 1.6 * px_scale and l_out >= 1.6 * px_scale:
                    turn_cos[vi] = float(np.dot(v_in, v_out) / (l_in * l_out))
            split_idxs: list[int] = []
            vi = k_arm
            while vi < len(r_pts) - k_arm:
                if turn_cos[vi] < cos_thr:
                    win_hi = min(len(r_pts) - k_arm, vi + k_arm + 1)
                    apex = vi + int(np.argmin(turn_cos[vi:win_hi]))
                    if not split_idxs or apex - split_idxs[-1] >= k_arm:
                        split_idxs.append(apex)
                    vi = apex + k_arm
                else:
                    vi += 1
            if split_idxs:
                sub_polylines = []
                prev_i = 0
                for sp_i in split_idxs + [len(r_pts) - 1]:
                    sub_p = r_pts[prev_i : sp_i + 1]
                    if len(sub_p) >= 2 and float(np.linalg.norm(np.diff(sub_p, axis=0), axis=1).sum()) >= 1.3 * px_scale:
                        sub_polylines.append(sub_p)
                    prev_i = sp_i
                if not sub_polylines:
                    sub_polylines = [r_pts]

        for sub_p in sub_polylines:
            ridges.append(
                ConsolidatedRidgeChain(
                    ridge_id=next_rid,
                    points_3d=sub_p,
                    pixel_scale=px_scale,
                    supporting_views=views,
                    source_parent_ids=pids,
                    is_silhouette_jump=is_sil,
                    confidence=conf,
                )
            )
            next_rid += 1

    stats = {
        "input_segments": n_segs,
        "merged_segment_pairs": merged_pair_count,
        "output_consolidated_ridges": len(ridges),
        "multiview_merged_ratio": round(sum(1 for r in ridges if len(r.supporting_views) >= 2) / max(1, len(ridges)), 4),
    }
    return ridges, stats


def _split_sharp_corners_in_polyline(pts: np.ndarray, px_scale: float, turn_deg: float = 48.0) -> list[np.ndarray]:
    if len(pts) < 5:
        return [pts]
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    step_med = float(np.median(diffs)) if len(diffs) else px_scale
    k_arm = max(2, min((len(pts) - 1) // 2, int(round(2.4 * px_scale / max(step_med, 1e-6)))))
    cos_thr = float(np.cos(np.deg2rad(turn_deg)))
    turn_cos = np.ones(len(pts), dtype=np.float64)
    for vi in range(k_arm, len(pts) - k_arm):
        v_in = pts[vi] - pts[vi - k_arm]
        v_out = pts[vi + k_arm] - pts[vi]
        l_in, l_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
        if l_in >= 1.5 * px_scale and l_out >= 1.5 * px_scale:
            turn_cos[vi] = float(np.dot(v_in, v_out) / (l_in * l_out))
    split_idxs: list[int] = []
    vi = k_arm
    while vi < len(pts) - k_arm:
        if turn_cos[vi] < cos_thr:
            win_hi = min(len(pts) - k_arm, vi + k_arm + 1)
            apex = vi + int(np.argmin(turn_cos[vi:win_hi]))
            if not split_idxs or apex - split_idxs[-1] >= k_arm:
                split_idxs.append(apex)
            vi = apex + k_arm
        else:
            vi += 1
    if not split_idxs:
        return [pts]
    out: list[np.ndarray] = []
    prev_i = 0
    for sp_i in split_idxs + [len(pts) - 1]:
        sub_p = pts[prev_i : sp_i + 1]
        if len(sub_p) >= 2 and float(np.linalg.norm(np.diff(sub_p, axis=0), axis=1).sum()) >= 1.25 * px_scale:
            out.append(sub_p)
        prev_i = sp_i
    return out if out else [pts]


def _clean_pregrouped_3d_carriers(
    carriers_in: list[PregroupedCarrier3D],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[list[ConsolidatedRidgeChain], dict[str, Any]]:
    """Universal multi-view outlier amputation + UNKNOWN detail rescue for pregrouped 3D line-kernel carriers."""
    if not carriers_in:
        return [], {"input_carriers": 0, "output_consolidated_ridges": 0}

    sample_chunks: list[np.ndarray] = []
    tangent_chunks: list[np.ndarray] = []
    carrier_slices: list[tuple[int, slice]] = []
    cur = 0

    for idx, car in enumerate(carriers_in):
        pts = car.points_3d
        if len(pts) < 2:
            continue
        seg_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        tot_l = float(seg_d.sum())
        if tot_l < 1.15 * p_med:
            continue
        if not car.is_active_group and (car.num_kernels < 3 or tot_l < 1.35 * p_med):
            continue
        n_s = max(3, min(256, int(math.ceil(tot_l / (0.70 * p_med))) + 1))
        cum = np.concatenate([[0.0], np.cumsum(seg_d)])
        s_grid = np.linspace(0.0, tot_l, n_s, dtype=np.float64)
        smp = np.column_stack([np.interp(s_grid, cum, pts[:, dim]) for dim in range(3)])
        tng = _compute_polyline_tangents(smp)
        sample_chunks.append(smp)
        tangent_chunks.append(tng)
        carrier_slices.append((idx, slice(cur, cur + n_s)))
        cur += n_s

    if not sample_chunks:
        return [], {"input_carriers": len(carriers_in), "output_consolidated_ridges": 0}

    all_smp = np.concatenate(sample_chunks, axis=0)
    all_tng = np.concatenate(tangent_chunks, axis=0)
    q = evaluator.query_points(all_smp, pixel_scale=p_med, tangents_world=all_tng)

    max_fsv = max(1, int(0.12 * evaluator.num_depth_views))
    view_names = [v.view_name for v in evaluator.views]

    # Node-level validity: eliminates sky spikes (hull_viol) & free-space spikes while preserving specular/grazing edges
    hull_ok = q["hull_viol_rate"] <= 0.065
    fsv_ok = q["free_space_viol"] <= max_fsv
    occluded_interior = (q["occluded_cnt"] >= 2) & (q["visible_cnt"] <= 2) & (q["free_space_viol"] == 0)
    vis_supported_active = q["edge_support_cnt"] >= 2
    vis_supported_unk = q["tang_edge_support_cnt"] >= 2
    raw_node_ok_active = hull_ok & fsv_ok & (vis_supported_active | occluded_interior)
    raw_node_ok_unk = hull_ok & fsv_ok & (vis_supported_unk | occluded_interior)

    surviving_polys: list[tuple[np.ndarray, bool, float, bool, list[int]]] = []
    active_kept = 0
    unknown_rescued = 0
    amputated_spikes = 0

    for chunk_pos, (c_idx, sl) in enumerate(carrier_slices):
        car = carriers_in[c_idx]
        smp = sample_chunks[chunk_pos]
        vmask = (raw_node_ok_active[sl] if car.is_active_group else raw_node_ok_unk[sl]).copy()
        # Bridge isolated 1-sample hiccups surrounded by valid samples on both sides
        if len(vmask) >= 3:
            for k_i in range(1, len(vmask) - 1):
                if (not vmask[k_i]) and vmask[k_i - 1] and vmask[k_i + 1] and hull_ok[sl][k_i] and fsv_ok[sl][k_i]:
                    vmask[k_i] = True

        if not np.all(vmask):
            amputated_spikes += 1
        if not np.any(vmask):
            continue

        idx_true = np.flatnonzero(vmask)
        runs = np.split(idx_true, np.flatnonzero(np.diff(idx_true) != 1) + 1)
        for run in runs:
            if len(run) < 2:
                continue
            sub_pts = smp[run]
            arc_l = float(np.linalg.norm(np.diff(sub_pts, axis=0), axis=1).sum())
            if arc_l < 1.25 * p_med:
                continue
            g_run = sl.start + run
            med_esup = float(np.median(q["edge_support_cnt"][g_run]))
            med_tsup = float(np.median(q["tang_edge_support_cnt"][g_run]))
            mean_tcost = float(np.mean(q["tang_edge_cost_mean"][g_run]))
            is_sil = bool(np.median(q["depth_jump_mean"][g_run]) > 0.015)

            if car.is_active_group:
                if med_esup < 2.0 and not bool(np.any(occluded_interior[g_run])):
                    continue
                conf = max(2.2, float(np.mean(q["edge_support_cnt"][g_run])))
                active_kept += 1
            else:
                # Rescue UNKNOWN junction fragments (reason_code == 2) & strongly corroborated fine details (reason_code == 1)
                is_junc_ambig = (
                    car.reason_code == 2
                    and arc_l >= 1.35 * p_med
                    and med_tsup >= 2.0
                    and mean_tcost <= 3.10
                )
                is_fine_detail = (
                    car.num_kernels >= 4
                    and arc_l >= 1.80 * p_med
                    and med_tsup >= 3.0
                    and mean_tcost <= 2.75
                )
                if not (is_junc_ambig or is_fine_detail):
                    continue
                conf = max(1.9, med_tsup)
                unknown_rescued += 1

            for piece in _split_sharp_corners_in_polyline(sub_pts, p_med, turn_deg=48.0):
                surviving_polys.append((piece, car.is_active_group, conf, is_sil, [car.carrier_id]))

    if not surviving_polys:
        return [], {"input_carriers": len(carriers_in), "output_consolidated_ridges": 0}

    # Near-exact duplicate suppression (<= 0.60p & <= 15 deg, preserving distinct parallel lines >= 0.8p apart!)
    lengths = [float(np.linalg.norm(np.diff(it[0], axis=0), axis=1).sum()) for it in surviving_polys]
    S_dup = 11
    dup_pts, dup_tng, dup_own = [], [], []
    for i_p, (pts_p, _, _, _, _) in enumerate(surviving_polys):
        seg_d = np.linalg.norm(np.diff(pts_p, axis=0), axis=1)
        tot_l = max(float(seg_d.sum()), 1e-8)
        cum = np.concatenate([[0.0], np.cumsum(seg_d)])
        u_s = np.linspace(0.0, tot_l, S_dup)
        sp = np.column_stack([np.interp(u_s, cum, pts_p[:, dim]) for dim in range(3)])
        dup_pts.append(sp)
        dup_tng.append(_compute_polyline_tangents(sp))
        dup_own.extend([i_p] * S_dup)

    pts_cat = np.concatenate(dup_pts, axis=0)
    tng_cat = np.concatenate(dup_tng, axis=0)
    own_arr = np.asarray(dup_own, dtype=np.int32)
    dtree = cKDTree(pts_cat)
    dists_d, nbrs_d = dtree.query(pts_cat, k=8, distance_upper_bound=0.62 * p_med)
    cos_15 = float(np.cos(np.deg2rad(15.0)))

    dropped_set: set[int] = set()
    order_short = sorted(range(len(surviving_polys)), key=lambda idx: (1 if surviving_polys[idx][1] else 0, lengths[idx]))
    for idx_s in order_short:
        row0 = idx_s * S_dup
        hits = 0
        for s_k in range(S_dup):
            gi = row0 + s_k
            ta = tng_cat[gi]
            for dv, gj in zip(dists_d[gi], nbrs_d[gi]):
                if not np.isfinite(dv) or gj >= len(pts_cat):
                    continue
                other = int(own_arr[gj])
                if other == idx_s or other in dropped_set:
                    continue
                if (surviving_polys[other][1] and not surviving_polys[idx_s][1]) or lengths[other] >= lengths[idx_s] * 1.01:
                    if abs(float(np.dot(ta, tng_cat[gj]))) >= cos_15:
                        hits += 1
                        break
        if hits >= int(0.80 * S_dup):
            dropped_set.add(idx_s)

    ridges: list[ConsolidatedRidgeChain] = []
    default_views = view_names[: min(3, len(view_names))]
    next_rid = 0
    for idx_p, (pts_p, _, conf_p, is_sil_p, pids_p) in enumerate(surviving_polys):
        if idx_p in dropped_set:
            continue
        ridges.append(
            ConsolidatedRidgeChain(
                ridge_id=next_rid,
                points_3d=pts_p.copy(),
                pixel_scale=p_med,
                supporting_views=list(default_views),
                source_parent_ids=pids_p,
                is_silhouette_jump=is_sil_p,
                confidence=conf_p,
            )
        )
        next_rid += 1

    return ridges, {
        "mode": "pregrouped_3d_kernel_carriers",
        "input_carriers": len(carriers_in),
        "evaluated_carriers": len(carrier_slices),
        "carriers_with_outlier_nodes_trimmed": amputated_spikes,
        "active_subchains_kept": active_kept,
        "unknown_subchains_rescued": unknown_rescued,
        "exact_duplicates_dropped": len(dropped_set),
        "output_consolidated_ridges": len(ridges),
    }


def run_stage1_epipolar_triangulate(
    bundle: MultiModalSceneBundle,
    device: torch.device,
) -> tuple[list[ConsolidatedRidgeChain], GPUViewFieldEvaluator, dict[str, Any]]:
    """Execute universal Stage 1: either clean pregrouped 3D line-kernel carriers or triangulate multi-view chains."""
    evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)
    p_med = bundle.median_pixel_scale

    if bundle.pregrouped_carriers is not None:
        ridges, pre_stats = _clean_pregrouped_3d_carriers(bundle.pregrouped_carriers, evaluator, p_med)
        return ridges, evaluator, pre_stats

    base_segs, s1a_stats = _clean_parent_chains(bundle.parents, evaluator, p_med)
    comp_segs, s1b_stats = _extract_complementary_seeds(bundle, base_segs, evaluator)
    all_segs = base_segs + comp_segs

    ridges, s1c_stats = _consolidate_ray_anisotropic_scms(all_segs, p_med)
    s1d_stats = _polish_consolidated_ridges_along_view_normal(ridges, evaluator, p_med)

    return ridges, evaluator, {
        "coarse_clean": s1a_stats,
        "complementary_seeding": s1b_stats,
        "ray_anisotropic_scms": s1c_stats,
        "fine_optical_polish": s1d_stats,
    }
