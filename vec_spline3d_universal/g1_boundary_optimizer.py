"""G1 Outermost Object Boundary & Minimal-Stroke Macro-Contour Optimizer.

Optimizes the `G1_PRIMARY_CONTOUR` tier (Cole et al., SIGGRAPH 2008 'Where Do People Draw Lines?')
around its two defining perceptual properties:
  1. Outermost / Major Part-Separating Boundary Purity:
     Bidirectionally qualifies curves lying on the macroscopic outer object silhouette envelope
     (including promoting `G2` sharp outer polyhedral edges that border background void, and
     retaining macroscopic through-holes such as tool finger-rings / inter-trunk openings and
     major foreground-to-background part cliffs), while demoting shallow interior recesses and
     redundant parallel double-contour crumbs to `G2_STRUCTURAL_CREASE` / `G3_SCULPTURAL_SUGGESTIVE`.
  2. Complete Boundary Closure with Minimal Strokes:
     Fuses parallel/shingled silhouette tracks, bridges missing silhouette gaps (`<= 32 p_med`)
     along the 3D surface certified by multi-view training silhouettes, absorbs parallel sub-stroke
     crumbs, splits only at localized curvature-prominence corners (preserving small circular rings
     as single closed loops while splitting rectangles into 4 exact `LINE_3D`s), and super-merges
     degree-2 smooth continuations so each complete boundary span is drawn in 1 stroke.

Strictly scene-agnostic (`p_med` dimensionless units) and zero test-view leakage
(`split == "train"` enforced on all evaluators).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, minimum_filter
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .cole_line_taxonomy import _build_planar_disk_surfel_field, _validate_training_only_views
from .multimodal_data import MultiModalSceneBundle, MultiModalView, trace_2d_skeleton_chains
from .progressive_level_consolidator import (
    _bilateral_corner_preserving_fairing,
    _hermite_bridge,
    _polyline_to_curve_errors,
    _resample_polyline_uniform,
    fit_orthogonal_circular_arc_3d,
    fit_tls_line_3d,
)
from .schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
    circular_arc_geometry_from_3pt,
    clamped_uniform_knots,
    fit_clamped_bspline_to_polyline,
    resolve_safe_path,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


@dataclass
class _BoundaryTrack:
    pts: np.ndarray
    tang: np.ndarray
    weights: np.ndarray
    arc_len: float
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    members: list[ParametricCurvePrimitive]
    tree: cKDTree
    is_closed: bool = False
    bridges: list[np.ndarray] = field(default_factory=list)


def identify_foreground_object_core(
    net: CurveNetwork3D, p_med: float,
) -> tuple[set[int], np.ndarray, np.ndarray]:
    """Return core curve IDs, core samples (N, 3), and detached table-edge curve IDs."""
    cids = []
    samples = []
    lengths = []
    for cid, curve in sorted(net.curves.items()):
        if curve.ribbon is None or not curve.ribbon.cole_grade.startswith(("G1_", "G2_", "G3_", "G4_")):
            continue
        length = curve.arc_length()
        if length < 3.5 * p_med:
            continue
        cids.append(cid)
        lengths.append(length)
        samples.append(curve.evaluate(num_samples=max(5, math.ceil(length / (3 * p_med)) + 1))[1])
    if not samples:
        return set(), np.empty((0, 3)), np.empty(0, dtype=int)

    # Bounding spheres prune curve pairs before exact nearest-sample tests.
    centers = np.array([pts.mean(axis=0) for pts in samples])
    radii = np.array([np.linalg.norm(pts - ctr, axis=1).max() for pts, ctr in zip(samples, centers)])
    center_tree = cKDTree(centers)
    trees = [cKDTree(pts) for pts in samples]
    parent = list(range(len(cids)))

    def root(i: int) -> int:
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    reach = 22.0 * p_med
    max_radius = radii.max()
    for i, center in enumerate(centers):
        for j in center_tree.query_ball_point(center, radii[i] + max_radius + reach):
            if j <= i or root(i) == root(j):
                continue
            if np.linalg.norm(center - centers[j]) <= radii[i] + radii[j] + reach:
                if trees[j].query(samples[i])[0].min() <= reach:
                    parent[root(j)] = root(i)

    groups: dict[int, list[int]] = {}
    for i in range(len(cids)):
        groups.setdefault(root(i), []).append(i)
    masses = {r: sum(lengths[i] for i in members) for r, members in groups.items()}
    dominant = max(masses, key=masses.get)
    clouds = {r: np.concatenate([samples[i] for i in members]) for r, members in groups.items()}
    dominant_tree = cKDTree(clouds[dominant])
    kept = {r for r in groups if masses[r] >= 0.12 * masses[dominant]
            or dominant_tree.query(clouds[r])[0].min() <= 28.0 * p_med}
    core_pts = np.concatenate([clouds[r] for r in groups if r in kept])
    core_tree = cKDTree(core_pts)
    retired = []
    for r, pts in clouds.items():
        if r in kept or core_tree.query(pts)[0].min() <= 26.0 * p_med:
            continue
        centered = pts - pts.mean(axis=0)
        axis = np.linalg.svd(centered, full_matrices=False)[2][0]
        residual = np.linalg.norm(np.cross(centered, axis), axis=1)
        # A gently bowed table rim can have appreciable offset from its best
        # line while its local directions stay nearly parallel throughout.
        segments = np.concatenate([np.diff(samples[i], axis=0) for i in groups[r]])
        lengths_seg = np.linalg.norm(segments, axis=1)
        usable = lengths_seg > 1e-9 * p_med
        alignment = np.abs(segments[usable] @ axis) / lengths_seg[usable]
        gently_bowed = len(alignment) > 0 and np.percentile(alignment, 10) >= math.cos(math.radians(12))
        if np.percentile(residual, 90) <= 2.0 * p_med or gently_bowed:
            retired.extend(cids[i] for i in groups[r])
    return {cids[i] for r in kept for i in groups[r]}, core_pts, np.array(retired, dtype=int)


def _path_exists_safe(p: Any) -> bool:
    try:
        return resolve_safe_path(Path(p)).is_file()
    except Exception:
        return False


def _stamp_network_outer_footprint_contour(
    net: CurveNetwork3D,
    vw: MultiModalView,
    p_med: float,
    d_map: np.ndarray | None,
    border_pad: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract non-border 2D outer envelope contour of visible structural 3D curves (`G1..G4`) in `vw`.

    Used on unmasked table/ground/roof scenes (`alpha == 1.0` across background) where foreground `alpha`
    alone cannot see the object-to-table outer perimeter (zero RGB / zero 2D edge access).
    """
    h, w = int(vw.height), int(vw.width)
    empty_m = np.zeros((h, w), dtype=bool)
    empty_f = np.zeros((h, w), dtype=np.float32)
    if len(net.curves) < 16:
        return empty_m, empty_f, empty_f, False

    R, t = vw.w2c[:3, :3], vw.w2c[:3, 3]
    canvas = np.zeros((h, w), dtype=np.uint8)
    drawn = 0

    for c in net.curves.values():
        rib = c.ribbon
        if rib is not None and rib.cole_grade == "G5_SHADING_MICRODETAIL":
            continue
        if (c.arc_length() / p_med) < 4.5:
            continue
        _, pts, _, _ = c.evaluate(num_samples=14)
        Xc = pts @ R.T + t[None, :]
        z = Xc[:, 2]
        in_z = z > 0.18
        if int(in_z.sum()) < 2:
            continue
        u = vw.fx * (Xc[:, 0] / np.maximum(z, 1e-4)) + vw.cx
        v = vw.fy * (Xc[:, 1] / np.maximum(z, 1e-4)) + vw.cy
        vis = in_z & (u >= -8.0) & (u <= w + 7.0) & (v >= -8.0) & (v <= h + 7.0)
        if d_map is not None:
            ui = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
            dz_bg = d_map[vi, ui]
            vis = vis & ((dz_bg <= 0.15) | (z <= dz_bg + 6.0 * p_med))
        if int(vis.sum()) < 2:
            continue
        uv = np.column_stack([u[vis], v[vis]])
        cv2.polylines(canvas, [np.round(uv).astype(np.int32).reshape((-1, 1, 2))], False, 255, 3)
        drawn += 1

    if drawn < 10:
        return empty_m, empty_f, empty_f, False

    r_env = max(14, int(round(0.036 * min(h, w))))
    k_env = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_env + 1, 2 * r_env + 1))
    closed = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, k_env)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return empty_m, empty_f, empty_f, False

    filled = np.zeros_like(closed)
    min_env_area = max(240.0, 0.014 * float(h * w))
    valid_cnts = [cnt for cnt in cnts if len(cnt) >= 16 and abs(float(cv2.contourArea(cnt))) >= min_env_area]
    if not valid_cnts:
        return empty_m, empty_f, empty_f, False
    cv2.drawContours(filled, valid_cnts, -1, 255, -1)
    area_frac = float(np.mean(filled > 0))
    if area_frac < 0.014 or area_frac > 0.92:
        return empty_m, empty_f, empty_f, False

    env_mask = np.zeros((h, w), dtype=bool)
    env_tx = np.zeros((h, w), dtype=np.float32)
    env_ty = np.zeros((h, w), dtype=np.float32)
    for cnt in valid_cnts:
        pts_2d = cnt[:, 0, :].astype(np.float32)
        t_vec = np.roll(pts_2d, -3, axis=0) - np.roll(pts_2d, 3, axis=0)
        t_nrm = np.linalg.norm(t_vec, axis=1, keepdims=True)
        t_u = np.where(t_nrm > 1e-6, t_vec / np.maximum(t_nrm, 1e-6), np.array([[1.0, 0.0]], dtype=np.float32))
        xs = np.clip(np.rint(pts_2d[:, 0]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.rint(pts_2d[:, 1]).astype(np.int32), 0, h - 1)
        ins = (xs >= border_pad) & (xs <= w - 1 - border_pad) & (ys >= border_pad) & (ys <= h - 1 - border_pad)
        if np.any(ins):
            env_mask[ys[ins], xs[ins]] = True
            env_tx[ys[ins], xs[ins]] = t_u[ins, 0]
            env_ty[ys[ins], xs[ins]] = t_u[ins, 1]

    return env_mask, env_tx, env_ty, bool(int(env_mask.sum()) >= 24)


def _build_training_macro_boundary_fields(
    bundle: MultiModalSceneBundle,
    device: torch.device,
    net: CurveNetwork3D | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build per-training-view 2D distance & tangent fields for macroscopic outer/hole
    silhouettes and major part-separating occlusion cliffs.

    Returns `(sil_maps, occ_maps, has_sil_view, median_void_frac)`.
    """
    views = bundle.train_views
    h, w = views[0].height, views[0].width
    void_fracs = [float(np.mean(np.asarray(vw.alpha, dtype=np.float32) < 0.45)) for vw in views]
    pos_void = [vf for vf in void_fracs if vf >= 0.012]
    median_void_frac = float(np.median(pos_void)) if pos_void else 0.0
    is_isolated_void_object = median_void_frac >= 0.45

    min_hole_area = max(
        640.0 if is_isolated_void_object else 320.0,
        (0.00160 if is_isolated_void_object else 0.00070) * float(h * w),
    )
    min_hole_perim = max(92.0 if is_isolated_void_object else 62.0, 0.088 * float(min(h, w)))
    min_occ_chain_px = max(12, int(round(0.016 * min(h, w))))
    r_close = max(
        18 if is_isolated_void_object else 9,
        int(round((0.036 if is_isolated_void_object else 0.020) * min(h, w))),
    )
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_close + 1, 2 * r_close + 1))

    sil_fields: list[np.ndarray] = []
    occ_fields: list[np.ndarray] = []
    has_sil_list: list[bool] = []
    border_pad = 3

    for vw, vf in zip(views, void_fracs):
        alpha = np.asarray(vw.alpha, dtype=np.float32)
        fg_u8 = (alpha >= 0.50).astype(np.uint8) * 255
        fg_closed_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, close_kernel)

        sil_mask = np.zeros((h, w), dtype=bool)
        sil_tx = np.zeros((h, w), dtype=np.float32)
        sil_ty = np.zeros((h, w), dtype=np.float32)

        def _stamp_contour(cnt: np.ndarray) -> None:
            pts_2d = cnt[:, 0, :].astype(np.float32)
            t_vec = np.roll(pts_2d, -3, axis=0) - np.roll(pts_2d, 3, axis=0)
            t_nrm = np.linalg.norm(t_vec, axis=1, keepdims=True)
            t_u = np.where(t_nrm > 1e-6, t_vec / np.maximum(t_nrm, 1e-6), np.array([[1.0, 0.0]], dtype=np.float32))
            xs = np.clip(np.rint(pts_2d[:, 0]).astype(np.int32), 0, w - 1)
            ys = np.clip(np.rint(pts_2d[:, 1]).astype(np.int32), 0, h - 1)
            # Never stamp image-frame border rectangle cuts (e.g. when alpha==1.0 fills the view)
            inside_frame = (
                (xs >= border_pad)
                & (xs <= w - 1 - border_pad)
                & (ys >= border_pad)
                & (ys <= h - 1 - border_pad)
            )
            if not np.any(inside_frame):
                return
            xs_in, ys_in, tu_in = xs[inside_frame], ys[inside_frame], t_u[inside_frame]
            sil_mask[ys_in, xs_in] = True
            sil_tx[ys_in, xs_in] = tu_in[:, 0]
            sil_ty[ys_in, xs_in] = tu_in[:, 1]

        if vf >= 0.012:
            ext_contours, _ = cv2.findContours(fg_closed_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in ext_contours or ():
                if len(cnt) >= 12 and (
                    abs(float(cv2.contourArea(cnt))) >= 64.0 or float(cv2.arcLength(cnt, True)) >= 28.0
                ):
                    _stamp_contour(cnt)

            raw_contours, hierarchy = cv2.findContours(fg_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if raw_contours and hierarchy is not None:
                hier = hierarchy[0]
                for idx_c, cnt in enumerate(raw_contours):
                    if len(cnt) < 16 or int(hier[idx_c, 3]) < 0:
                        continue
                    area = abs(float(cv2.contourArea(cnt)))
                    perim = float(cv2.arcLength(cnt, True))
                    if area >= min_hole_area and perim >= min_hole_perim:
                        _stamp_contour(cnt)

        if not is_isolated_void_object and net is not None:
            env_m, env_tx, env_ty, ok_env = _stamp_network_outer_footprint_contour(
                net, vw, max(float(bundle.median_pixel_scale), 1e-6), vw.depth, border_pad=border_pad + 1
            )
            if ok_env:
                new_px = env_m & (~sil_mask)
                sil_mask[new_px] = True
                sil_tx[new_px] = env_tx[new_px]
                sil_ty[new_px] = env_ty[new_px]

        view_has_sil = bool((vf >= 0.012 or (not is_isolated_void_object and net is not None)) and int(sil_mask.sum()) >= 16)
        has_sil_list.append(view_has_sil)
        if view_has_sil:
            dt_s, near_s = distance_transform_edt(~sil_mask, return_indices=True)
            tx_s = sil_tx[near_s[0], near_s[1]]
            ty_s = sil_ty[near_s[0], near_s[1]]
        else:
            dt_s = np.full((h, w), 1e4, dtype=np.float32)
            tx_s = np.ones((h, w), dtype=np.float32)
            ty_s = np.zeros((h, w), dtype=np.float32)
        sil_fields.append(np.stack([dt_s.astype(np.float32), tx_s, ty_s], axis=0))

        # Major foreground-to-foreground / foreground-to-table occlusion cliff field
        occ_mask = np.zeros((h, w), dtype=bool)
        occ_tx = np.zeros((h, w), dtype=np.float32)
        occ_ty = np.zeros((h, w), dtype=np.float32)

        if vw.depth is not None:
            d_map = np.asarray(vw.depth, dtype=np.float32)
            if vw.depth_jump is not None and float(np.max(vw.depth_jump)) > 1e-4:
                rel_j = np.asarray(vw.depth_jump, dtype=np.float32)
            else:
                gx_d = cv2.Sobel(d_map, cv2.CV_32F, 1, 0, ksize=3) / 8.0
                gy_d = cv2.Sobel(d_map, cv2.CV_32F, 0, 1, ksize=3) / 8.0
                rel_j = np.hypot(gx_d, gy_d) / np.maximum(d_map, 0.2)
            fg_interior = (alpha > 0.80) & (minimum_filter(alpha, size=5) > 0.72) & (d_map > 0.15)
            raw_cliff = fg_interior & (rel_j >= (0.042 if is_isolated_void_object else 0.018))
            if np.any(raw_cliff):
                skel_c = skeletonize(raw_cliff)
                chains_c = trace_2d_skeleton_chains(skel_c, min_pixels=min_occ_chain_px)
                for ch in chains_c:
                    ch_f = ch.astype(np.float32)
                    kw = min(3, max(1, len(ch_f) // 3))
                    tv = np.zeros_like(ch_f)
                    tv[kw:-kw] = ch_f[2 * kw :] - ch_f[: -2 * kw]
                    tv[:kw] = ch_f[kw] - ch_f[0]
                    tv[-kw:] = ch_f[-1] - ch_f[-1 - kw]
                    tn = np.linalg.norm(tv, axis=1, keepdims=True)
                    tu = np.where(tn > 1e-6, tv / np.maximum(tn, 1e-6), np.array([[1.0, 0.0]], dtype=np.float32))
                    xs = np.clip(ch[:, 0], 0, w - 1)
                    ys = np.clip(ch[:, 1], 0, h - 1)
                    occ_mask[ys, xs] = True
                    occ_tx[ys, xs] = tu[:, 0]
                    occ_ty[ys, xs] = tu[:, 1]

        if np.any(occ_mask):
            dt_o, near_o = distance_transform_edt(~occ_mask, return_indices=True)
            tx_o = occ_tx[near_o[0], near_o[1]]
            ty_o = occ_ty[near_o[0], near_o[1]]
        else:
            dt_o = np.full((h, w), 1e4, dtype=np.float32)
            tx_o = np.ones((h, w), dtype=np.float32)
            ty_o = np.zeros((h, w), dtype=np.float32)
        occ_fields.append(np.stack([dt_o.astype(np.float32), tx_o, ty_o], axis=0))

    sil_t = torch.tensor(np.stack(sil_fields, axis=0), dtype=torch.float32, device=device)
    occ_t = torch.tensor(np.stack(occ_fields, axis=0), dtype=torch.float32, device=device)
    has_sil_t = torch.tensor(has_sil_list, dtype=torch.bool, device=device)
    return sil_t, occ_t, has_sil_t, median_void_frac


@torch.no_grad()
def _query_macro_boundary_support(
    pts_3d: np.ndarray,
    tang_3d: np.ndarray,
    evaluator: GPUViewFieldEvaluator,
    sil_maps: torch.Tensor,
    occ_maps: torch.Tensor,
    p_med: float,
    has_sil_view: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Query multi-view macroscopic outer-silhouette & major-occlusion alignment for 3D points."""
    n_tot = len(pts_3d)
    sil_frac = np.zeros(n_tot, dtype=np.float32)
    occ_frac = np.zeros(n_tot, dtype=np.float32)
    hull_bad = np.zeros(n_tot, dtype=np.float32)
    vis_cnt = np.zeros(n_tot, dtype=np.int32)
    if n_tot == 0:
        return {"sil_frac": sil_frac, "occ_frac": occ_frac, "hull_bad": hull_bad, "vis_cnt": vis_cnt}

    cos_30 = math.cos(math.radians(30.0))
    chunk = 14000
    device = evaluator.device
    if has_sil_view is None:
        has_sil_view = (sil_maps[:, 0, :, :].amin(dim=(1, 2)) < 9e3)

    for s in range(0, n_tot, chunk):
        e = min(n_tot, s + chunk)
        X_t = torch.tensor(pts_3d[s:e], dtype=torch.float32, device=device)
        T_t = torch.tensor(tang_3d[s:e], dtype=torch.float32, device=device)
        Xc = torch.einsum("vij,nj->vni", evaluator.R, X_t) + evaluator.t[:, None, :]
        z = Xc[:, :, 2].clamp(min=1e-3)
        u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
        v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]

        Tc = torch.einsum("vij,nj->vni", evaluator.R, T_t)
        du = evaluator.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
        dv = evaluator.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
        t2d = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)

        gx = 2.0 * (u / (evaluator.w - 1.0)) - 1.0
        gy = 2.0 * (v / (evaluator.h - 1.0)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)

        base_s = F.grid_sample(
            evaluator.maps[:, [0, 1, 4], :, :], grid, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sil_s = F.grid_sample(sil_maps, grid, mode="nearest", padding_mode="border", align_corners=True).squeeze(-1)
        occ_s = F.grid_sample(occ_maps, grid, mode="nearest", padding_mode="border", align_corners=True).squeeze(-1)

        in_f = (Xc[:, :, 2] > 0.2) & (u >= 2.0) & (u <= evaluator.w - 3.0) & (v >= 2.0) & (v <= evaluator.h - 3.0)
        vis = in_f & ((~evaluator.has_depth[:, None]) | (base_s[:, 0, :] < 0.94) | (z <= base_s[:, 2, :] + 6.5 * p_med))
        v_denom = vis.float().sum(dim=0).clamp(min=1.0)
        vis_sil = vis & has_sil_view[:, None]
        v_denom_sil = vis_sil.float().sum(dim=0).clamp(min=1.0)
        has_any_sil = vis_sil.any(dim=0)
        vis_cnt[s:e] = vis.sum(dim=0).cpu().numpy()

        out_hull = in_f & has_sil_view[:, None] & (base_s[:, 1, :] > 3.2)
        in_f_sil = (in_f & has_sil_view[:, None]).float().sum(dim=0).clamp(min=1.0)
        hull_bad[s:e] = (out_hull.float().sum(dim=0) / in_f_sil).cpu().numpy()

        dot_sil = torch.abs(t2d[:, :, 0] * sil_s[:, 1, :] + t2d[:, :, 1] * sil_s[:, 2, :])
        hit_sil = vis_sil & (sil_s[:, 0, :] <= 3.60) & (dot_sil >= cos_30)
        sf = torch.where(has_any_sil, hit_sil.float().sum(dim=0) / v_denom_sil, torch.zeros_like(v_denom_sil))
        sil_frac[s:e] = sf.cpu().numpy()

        dot_occ = torch.abs(t2d[:, :, 0] * occ_s[:, 1, :] + t2d[:, :, 1] * occ_s[:, 2, :])
        hit_occ = vis & (occ_s[:, 0, :] <= 3.25) & (dot_occ >= cos_30)
        occ_frac[s:e] = (hit_occ.float().sum(dim=0) / v_denom).cpu().numpy()

    return {"sil_frac": sil_frac, "occ_frac": occ_frac, "hull_bad": hull_bad, "vis_cnt": vis_cnt}


def _demote_curve_from_g1(c: ParametricCurvePrimitive) -> None:
    """Reassign an interior non-outer-boundary curve from `G1` to its proper interior structural grade."""
    if c.ribbon is None:
        return
    dih = max(float(c.ribbon.planar_dihedral_deg), float(c.ribbon.dihedral_deg))
    if dih >= 28.0 or c.ribbon.depth_jump_rel >= 0.015 or c.role.startswith("CANONICAL_RECTANGLE"):
        c.ribbon.cole_category = "SHARP_CREASE"
        c.ribbon.cole_grade = "G2_STRUCTURAL_CREASE"
        c.ribbon.cole_salience = round(min(float(c.ribbon.cole_salience), 0.78), 4)
        c.ribbon.edge_class = "DIHEDRAL_CREASE"
    else:
        c.ribbon.cole_category = "RIDGE_VALLEY_SUGGESTIVE"
        c.ribbon.cole_grade = "G3_SCULPTURAL_SUGGESTIVE"
        c.ribbon.cole_salience = round(min(float(c.ribbon.cole_salience), 0.62), 4)
        c.ribbon.edge_class = "SURFACE_STRIPE"


def _bundle_g1_boundary_tracks(
    curves_g1: list[ParametricCurvePrimitive],
    p_med: float,
) -> tuple[list[_BoundaryTrack], int, int]:
    """Fuse parallel multi-track boundary double-lines and shingled partial overlaps into medial polylines."""
    r_tube = 2.5 * p_med
    cos_par = math.cos(math.radians(30.0))
    step_s = max(0.80 * p_med, 1e-5)

    ordered = sorted(
        curves_g1,
        key=lambda c: c.arc_length() * (1.25 if (c.ribbon and c.ribbon.cole_category == "EXTERIOR_SILHOUETTE") else 1.0),
        reverse=True,
    )

    tracks: list[_BoundaryTrack] = []
    absorbed = 0
    spliced = 0
    pad_box = r_tube + 2.5 * p_med

    for c in ordered:
        n_raw = max(8, min(140, int(math.ceil(c.arc_length() / step_s)) + 1))
        _, raw_pts, _, _ = c.evaluate(num_samples=n_raw)
        pts_b, tang_b, len_b = _resample_polyline_uniform(raw_pts, step=step_s, min_pts=6, max_pts=160)
        w_b = float(max(1, len(c.supporting_views)))
        b_min, b_max = pts_b.min(axis=0), pts_b.max(axis=0)

        merged = False
        if tracks and len_b > 1e-6:
            mid_b = pts_b[len(pts_b) // 2]
            for trk in tracks:
                if (
                    b_max[0] < trk.bbox_min[0]
                    or b_min[0] > trk.bbox_max[0]
                    or b_max[1] < trk.bbox_min[1]
                    or b_min[1] > trk.bbox_max[1]
                    or b_max[2] < trk.bbox_min[2]
                    or b_min[2] > trk.bbox_max[2]
                ):
                    continue
                d_probe, _ = trk.tree.query([pts_b[0], mid_b, pts_b[-1]], k=1)
                if float(np.min(d_probe)) > r_tube + 1.4 * p_med:
                    continue

                _, idx_a = trk.tree.query(pts_b, k=1)
                t_a = trk.tang[idx_a]
                dots = np.sum(tang_b * t_a, axis=1)
                diff_v = pts_b - trk.pts[idx_a]
                along_s = np.sum(diff_v * t_a, axis=1)
                along_v = along_s[:, None] * t_a
                lat_d = np.linalg.norm(diff_v - along_v, axis=1)

                co_mask = (
                    (np.abs(along_s) <= 1.35 * p_med)
                    & (lat_d <= r_tube)
                    & (np.abs(dots) >= cos_par)
                )
                co_frac = float(np.mean(co_mask))

                if co_frac >= 0.64:
                    for j in np.flatnonzero(co_mask):
                        ka = int(idx_a[j])
                        alpha = (0.26 * w_b) / (trk.weights[ka] + 0.26 * w_b)
                        shift = alpha * (pts_b[j] - trk.pts[ka])
                        sn = float(np.linalg.norm(shift))
                        if sn > 1.0 * p_med:
                            shift *= (1.0 * p_med) / sn
                        trk.pts[ka] += shift
                        trk.weights[ka] += 0.26 * w_b
                    trk.members.append(c)
                    trk.bbox_min = trk.pts.min(axis=0) - pad_box
                    trk.bbox_max = trk.pts.max(axis=0) + pad_box
                    trk.tree = cKDTree(trk.pts)
                    absorbed += 1
                    merged = True
                    break

                co_len = float(np.sum(co_mask)) * (len_b / max(1, len(pts_b) - 1))
                if co_len >= min(1.8 * p_med, 0.36 * len_b) and int(np.sum(co_mask)) >= 3:
                    med_dot = float(np.median(dots[co_mask]))
                    if med_dot < 0.0:
                        pts_bo = pts_b[::-1].copy()
                        co_m = co_mask[::-1]
                        idx_ao = idx_a[::-1]
                    else:
                        pts_bo, co_m, idx_ao = pts_b, co_mask, idx_a

                    na, nb = len(trk.pts), len(pts_bo)
                    co_js = np.flatnonzero(co_m)
                    jf, jl = int(co_js[0]), int(co_js[-1])
                    kaf, kal = int(idx_ao[jf]), int(idx_ao[jl])

                    if not co_m[jf:jl + 1].all():
                        continue
                    if (
                        jf <= 2
                        and jl < nb - 2
                        and kal >= na - 4
                        and kaf < kal
                        and float(np.dot(pts_bo[-1] - trk.pts[-1], trk.tang[-1])) > 1.1 * p_med
                    ):
                        ov_a, ov_b = trk.pts[kaf:], pts_bo[: jl + 1]
                        m_ov = max(len(ov_a), len(ov_b))
                        su = np.linspace(0.0, 1.0, m_ov)
                        qa = np.column_stack([np.interp(su, np.linspace(0.0, 1.0, len(ov_a)), ov_a[:, d]) for d in range(3)])
                        qb = np.column_stack([np.interp(su, np.linspace(0.0, 1.0, len(ov_b)), ov_b[:, d]) for d in range(3)])
                        if np.linalg.norm(qa - qb, axis=1).max() > r_tube:
                            continue
                        blended = (1.0 - su[:, None]) * qa + su[:, None] * qb
                        new_raw = np.vstack([trk.pts[:kaf], blended, pts_bo[jl + 1 :]])
                        trk.pts, trk.tang, trk.arc_len = _resample_polyline_uniform(new_raw, step=step_s, max_pts=240)
                        trk.weights = np.full(len(trk.pts), float(np.mean(trk.weights)) + 0.5 * w_b, dtype=np.float64)
                        trk.bbox_min, trk.bbox_max = trk.pts.min(axis=0) - pad_box, trk.pts.max(axis=0) + pad_box
                        trk.members.append(c)
                        trk.tree = cKDTree(trk.pts)
                        spliced += 1
                        merged = True
                        break

                    if (
                        jl >= nb - 3
                        and jf > 1
                        and kaf <= 3
                        and kaf < kal
                        and float(np.dot(trk.pts[0] - pts_bo[0], trk.tang[0])) > 1.1 * p_med
                    ):
                        ov_b, ov_a = pts_bo[jf:], trk.pts[: kal + 1]
                        m_ov = max(len(ov_a), len(ov_b))
                        su = np.linspace(0.0, 1.0, m_ov)
                        qb = np.column_stack([np.interp(su, np.linspace(0.0, 1.0, len(ov_b)), ov_b[:, d]) for d in range(3)])
                        qa = np.column_stack([np.interp(su, np.linspace(0.0, 1.0, len(ov_a)), ov_a[:, d]) for d in range(3)])
                        if np.linalg.norm(qa - qb, axis=1).max() > r_tube:
                            continue
                        blended = (1.0 - su[:, None]) * qb + su[:, None] * qa
                        new_raw = np.vstack([pts_bo[:jf], blended, trk.pts[kal + 1 :]])
                        trk.pts, trk.tang, trk.arc_len = _resample_polyline_uniform(new_raw, step=step_s, max_pts=240)
                        trk.weights = np.full(len(trk.pts), float(np.mean(trk.weights)) + 0.5 * w_b, dtype=np.float64)
                        trk.bbox_min, trk.bbox_max = trk.pts.min(axis=0) - pad_box, trk.pts.max(axis=0) + pad_box
                        trk.members.append(c)
                        trk.tree = cKDTree(trk.pts)
                        spliced += 1
                        merged = True
                        break

        if not merged:
            tracks.append(
                _BoundaryTrack(
                    pts=pts_b,
                    tang=tang_b,
                    weights=np.full(len(pts_b), w_b, dtype=np.float64),
                    arc_len=len_b,
                    bbox_min=b_min - pad_box,
                    bbox_max=b_max + pad_box,
                    members=[c],
                    tree=cKDTree(pts_b),
                )
            )

    return tracks, absorbed, spliced


def _surface_guided_hermite_bridge(
    pa: np.ndarray,
    ta_out: np.ndarray,
    pb: np.ndarray,
    tb_along: np.ndarray,
    n_pts: int,
    surfel_tree: cKDTree | None,
    surfel_pts: np.ndarray | None,
    p_med: float,
) -> np.ndarray:
    """Construct cubic Hermite bridge and gently pull interior stations toward nearby 3D surface surfels."""
    br = _hermite_bridge(pa, ta_out, pb, tb_along, n_pts=n_pts)
    if surfel_tree is not None and surfel_pts is not None and len(br) >= 4:
        dists, idxs = surfel_tree.query(br[1:-1], k=1, distance_upper_bound=5.5 * p_med)
        ok = np.isfinite(dists) & (idxs < len(surfel_pts))
        if np.any(ok):
            s_idx = np.flatnonzero(ok)
            br_mid = br[1:-1]
            br_mid[s_idx] = 0.45 * br_mid[s_idx] + 0.55 * surfel_pts[idxs[ok]]
            br[1:-1] = br_mid
    return br


def _chain_and_close_g1_boundaries(
    tracks: list[_BoundaryTrack],
    p_med: float,
    evaluator: GPUViewFieldEvaluator,
    sil_maps: torch.Tensor,
    occ_maps: torch.Tensor,
    has_sil_view: torch.Tensor,
    surfel_tree: cKDTree | None,
    surfel_pts: np.ndarray | None,
) -> tuple[list[_BoundaryTrack], int, int]:
    """Iteratively chain open G1 tracks across silhouette-certified gaps (`<= 34 p_med`) and close loops."""
    active = list(tracks)
    total_bridges = 0
    step_s = max(0.85 * p_med, 1e-5)

    for _round in range(5):
        n_w = len(active)
        if n_w <= 1:
            break

        ep_pos = np.zeros((2 * n_w, 3), dtype=np.float64)
        ep_out_t = np.zeros((2 * n_w, 3), dtype=np.float64)
        for i, trk in enumerate(active):
            pts = trk.pts
            ep_pos[2 * i] = pts[0]
            ep_pos[2 * i + 1] = pts[-1]
            seg_l = max(trk.arc_len, p_med)
            k_step = min(len(pts) - 1, max(1, int(round(3.0 * len(pts) * p_med / seg_l))))
            v0 = pts[0] - pts[k_step]
            v1 = pts[-1] - pts[-1 - k_step]
            l0, l1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
            ep_out_t[2 * i] = v0 / l0 if l0 > 1e-9 else np.array([-1.0, 0.0, 0.0])
            ep_out_t[2 * i + 1] = v1 / l1 if l1 > 1e-9 else np.array([1.0, 0.0, 0.0])

        ep_tree = cKDTree(ep_pos)
        pairs = ep_tree.query_pairs(r=34.0 * p_med)
        cos_turn_smooth = math.cos(math.radians(42.0))
        cos_chord_smooth = math.cos(math.radians(32.0))

        direct_links: list[tuple[float, int, int, np.ndarray]] = []
        cand_bridges = []
        S_gap = 9
        batch_pts: list[np.ndarray] = []
        batch_tng: list[np.ndarray] = []

        for ea, eb in pairs:
            ca, cb = ea // 2, eb // 2
            if ca == cb or active[ca].is_closed or active[cb].is_closed:
                continue
            pa, pb = ep_pos[ea], ep_pos[eb]
            ta_out, tb_out = ep_out_t[ea], ep_out_t[eb]
            d_vec = pb - pa
            gap = float(np.linalg.norm(d_vec))
            gap_p = gap / p_med
            u_chord = d_vec / max(gap, 1e-9)
            cos_turn = float(np.dot(ta_out, -tb_out))

            # Leave sharper contacts for corner snapping.
            if gap_p <= 2.6 and cos_turn >= math.cos(math.radians(48.0)):
                br = np.vstack([pa, pb])
                direct_links.append((gap_p + 1.5 * (1.0 - cos_turn), ea, eb, br))
                continue

            if cos_turn < cos_turn_smooth:
                continue
            cos_chord = min(np.dot(ta_out, u_chord), np.dot(tb_out, -u_chord))
            if cos_chord < cos_chord_smooth:
                continue

            br = _surface_guided_hermite_bridge(pa, ta_out, pb, -tb_out, S_gap, surfel_tree, surfel_pts, p_med)
            if np.linalg.norm(np.cross(br - pa, u_chord), axis=1).max() > min(.32 * gap, 5.5 * p_med):
                continue
            tv = np.zeros_like(br)
            tv[1:-1] = br[2:] - br[:-2]
            tv[0] = br[1] - br[0]
            tv[-1] = br[-1] - br[-2]
            tn = np.linalg.norm(tv, axis=1, keepdims=True)
            tu = np.where(tn > 1e-9, tv / np.maximum(tn, 1e-9), u_chord[None, :])

            batch_pts.append(br)
            batch_tng.append(tu)
            cand_bridges.append((gap_p + 4.0 * (1.0 - cos_turn), ea, eb, br, gap_p, cos_turn, cos_chord))

        if batch_pts:
            b_pts = np.concatenate(batch_pts, axis=0)
            b_tng = np.concatenate(batch_tng, axis=0)
            q_macro = _query_macro_boundary_support(b_pts, b_tng, evaluator, sil_maps, occ_maps, p_med, has_sil_view)
            q_edge = evaluator.query_points(b_pts, pixel_scale=p_med, tangents_world=b_tng)
            edge_ratio_all = q_edge["tang_edge_support_cnt"] / np.maximum(q_edge["visible_cnt"], 1)
            for idx_b, (sc_b, ea, eb, br, gap_p, cos_turn, cos_chord) in enumerate(cand_bridges):
                sl = slice(idx_b * S_gap, (idx_b + 1) * S_gap)
                if float(np.max(q_macro["hull_bad"][sl])) > 0.08:
                    continue
                macro_hit = float(np.median(np.maximum(q_macro["sil_frac"][sl], q_macro["occ_frac"][sl])))
                edge_sup = float(np.median(edge_ratio_all[sl]))
                if gap_p > 8:
                    supported = macro_hit >= .22 and edge_sup >= .20
                else:
                    supported = macro_hit >= .18 or (
                        cos_turn >= math.cos(math.radians(24)) and cos_chord >= math.cos(math.radians(18))
                        and edge_sup >= .42 and np.percentile(edge_ratio_all[sl], 25) >= .24)
                if supported:
                    direct_links.append((sc_b - 2.0 * macro_hit, ea, eb, br))

        if not direct_links:
            break

        direct_links.sort(key=lambda x: x[0])
        used_ep: set[int] = set()
        adj: dict[int, tuple[int, np.ndarray]] = {}
        links_this_round = 0
        for _, ea, eb, br in direct_links:
            if ea in used_ep or eb in used_ep:
                continue
            used_ep.add(ea)
            used_ep.add(eb)
            adj[ea] = (eb, br)
            adj[eb] = (ea, br[::-1])
            links_this_round += 1

        if links_this_round == 0:
            break
        total_bridges += links_this_round

        visited_c: set[int] = set()
        next_active: list[_BoundaryTrack] = []

        for start_c in range(n_w):
            if start_c in visited_c:
                continue
            cur_c = start_c
            cur_enter_side = 0
            seen_walk: set[int] = {cur_c}
            while (2 * cur_c + cur_enter_side) in adj:
                nxt_ep, _ = adj[2 * cur_c + cur_enter_side]
                nxt_c = nxt_ep // 2
                if nxt_c in seen_walk:
                    break
                seen_walk.add(nxt_c)
                cur_c = nxt_c
                cur_enter_side = 1 - (nxt_ep % 2)

            chain_pts_parts: list[np.ndarray] = []
            chain_bridges = []
            chain_members: list[ParametricCurvePrimitive] = []
            is_cycle = False
            walk_c = cur_c
            enter_side = cur_enter_side

            while True:
                visited_c.add(walk_c)
                trk_w = active[walk_c]
                pts_w = trk_w.pts if enter_side == 0 else trk_w.pts[::-1]
                chain_pts_parts.append(pts_w)
                chain_bridges.extend(trk_w.bridges)
                chain_members.extend(trk_w.members)
                exit_ep = 2 * walk_c + (1 - enter_side)
                if exit_ep not in adj:
                    break
                nxt_ep, br_seg = adj[exit_ep]
                nxt_c = nxt_ep // 2
                if len(br_seg) > 2:
                    chain_bridges.append(br_seg)
                    chain_pts_parts.append(br_seg[1:-1])
                if nxt_c == cur_c and (nxt_ep % 2) == cur_enter_side:
                    is_cycle = True
                    break
                if nxt_c in visited_c:
                    break
                walk_c = nxt_c
                enter_side = nxt_ep % 2

            merged_pts = np.concatenate(chain_pts_parts, axis=0)
            if is_cycle:
                merged_pts = np.vstack([merged_pts, merged_pts[0]])
            p_u, t_u, l_u = _resample_polyline_uniform(
                merged_pts, step=step_s, min_pts=8, max_pts=min(400, max(32, int(len(merged_pts) * 2)))
            )
            if is_cycle:
                p_u[-1] = p_u[0].copy()
            next_active.append(
                _BoundaryTrack(
                    pts=p_u,
                    tang=t_u,
                    weights=np.ones(len(p_u), dtype=np.float64),
                    arc_len=l_u,
                    bbox_min=p_u.min(axis=0) - 6.0 * p_med,
                    bbox_max=p_u.max(axis=0) + 6.0 * p_med,
                    members=chain_members,
                    bridges=chain_bridges,
                    tree=cKDTree(p_u),
                    is_closed=is_cycle or active[cur_c].is_closed,
                )
            )
        active = next_active

    # Self-loop closure pass for single chains whose head & tail nearly meet (`<= 26 p_med`)
    closed_loops = sum(1 for trk in active if trk.is_closed)
    for trk in active:
        if trk.is_closed or trk.arc_len < 13.0 * p_med:
            continue
        pa, pb = trk.pts[-1], trk.pts[0]
        gap = float(np.linalg.norm(pb - pa))
        gap_p = gap / p_med
        if gap_p > 26.0:
            continue
        if gap_p <= 2.6:
            closed_raw = np.vstack([trk.pts, trk.pts[0].copy()])
            trk.pts, trk.tang, trk.arc_len = _resample_polyline_uniform(
                closed_raw, step=step_s, min_pts=12, max_pts=340
            )
            trk.pts[-1] = trk.pts[0].copy()
            trk.weights = np.ones(len(trk.pts), dtype=np.float64)
            trk.tree = cKDTree(trk.pts)
            trk.is_closed = True
            closed_loops += 1
            continue

        k_st = min(len(trk.pts) - 1, max(1, int(round(3.0 * len(trk.pts) * p_med / max(trk.arc_len, p_med)))))
        ta_out = trk.pts[-1] - trk.pts[-1 - k_st]
        tb_in = trk.pts[k_st] - trk.pts[0]
        la, lb = float(np.linalg.norm(ta_out)), float(np.linalg.norm(tb_in))
        if la < 1e-9 or lb < 1e-9:
            continue
        ta_out /= la
        tb_in /= lb
        cos_turn = np.dot(ta_out, tb_in)
        u_ch = (pb - pa) / gap
        if cos_turn < math.cos(math.radians(42)) or min(ta_out @ u_ch, tb_in @ u_ch) < math.cos(math.radians(32)):
            continue

        br = _surface_guided_hermite_bridge(pa, ta_out, pb, tb_in, 9, surfel_tree, surfel_pts, p_med)
        if np.linalg.norm(np.cross(br - pa, u_ch), axis=1).max() > min(.32 * gap, 5.5 * p_med):
            continue
        tu = np.tile(u_ch[None, :], (len(br), 1))
        qm = _query_macro_boundary_support(br, tu, evaluator, sil_maps, occ_maps, p_med, has_sil_view)
        qe = evaluator.query_points(br, pixel_scale=p_med, tangents_world=tu)
        er = qe["tang_edge_support_cnt"] / np.maximum(qe["visible_cnt"], 1)
        macro_h = float(np.median(np.maximum(qm["sil_frac"], qm["occ_frac"])))
        if float(np.max(qm["hull_bad"])) <= 0.08 and (macro_h >= .20 or (
            gap_p <= 8 and cos_turn >= math.cos(math.radians(26)) and np.median(er) >= .42
        )):
            trk.bridges.append(br)
            closed_raw = np.vstack([trk.pts, br[1:-1], trk.pts[0].copy()])
            trk.pts, trk.tang, trk.arc_len = _resample_polyline_uniform(closed_raw, step=step_s, min_pts=12, max_pts=340)
            trk.pts[-1] = trk.pts[0].copy()
            trk.weights = np.ones(len(trk.pts), dtype=np.float64)
            trk.tree = cKDTree(trk.pts)
            trk.is_closed = True
            closed_loops += 1
            total_bridges += 1

    return active, total_bridges, closed_loops


def _absorb_parallel_sub_tracks(
    chained_tracks: list[_BoundaryTrack],
    p_med: float,
) -> tuple[list[_BoundaryTrack], int]:
    """Absorb shorter open G1 sub-strokes running parallel beside a dominant longer G1 macro-boundary."""
    ordered = sorted(
        chained_tracks,
        key=lambda t: t.arc_len * (1.65 if t.is_closed else 1.0),
        reverse=True,
    )
    kept: list[_BoundaryTrack] = []
    absorbed_sub = 0
    cos_30 = math.cos(math.radians(30.0))

    for trk in ordered:
        len_p = trk.arc_len / p_med
        if not trk.is_closed and kept and len_p < 46.0:
            dih_b = min(
                float(m.ribbon.planar_dihedral_deg) if m.ribbon is not None else 45.0 for m in trk.members
            )
            is_dup = False
            for dom in kept:
                if trk.arc_len > 0.62 * dom.arc_len and not dom.is_closed:
                    continue
                dih_a = min(
                    float(m.ribbon.planar_dihedral_deg) if m.ribbon is not None else 45.0 for m in dom.members
                )
                r_dup = (11.5 if (dih_a < 23.0 and dih_b < 23.0) else 7.4) * p_med
                dists, idx_a = dom.tree.query(trk.pts, k=1)
                if float(np.median(dists)) > r_dup:
                    continue
                t_dom = dom.tang[idx_a]
                diff_dom = trk.pts - dom.pts[idx_a]
                along_dom = np.abs(np.sum(diff_dom * t_dom, axis=1))
                lat_dom = np.linalg.norm(diff_dom - np.sum(diff_dom * t_dom, axis=1, keepdims=True) * t_dom, axis=1)
                dots = np.abs(np.sum(trk.tang * t_dom, axis=1))
                par_frac = float(np.mean((along_dom <= 1.50 * p_med) & (lat_dom <= r_dup) & (dots >= cos_30)))
                if par_frac >= 0.72:
                    dom.members.extend(trk.members)
                    absorbed_sub += 1
                    is_dup = True
                    break
            if is_dup:
                continue
        kept.append(trk)
    return kept, absorbed_sub


def _split_at_localized_sharp_corners(
    pts: np.ndarray,
    p_scale: float,
    *,
    is_closed: bool,
    corner_deg: float = 48.0,
    min_prominence_deg: float = 22.0,
) -> tuple[list[np.ndarray], list[tuple[bool, bool]]]:
    """Split polyline ONLY at localized sharp corners (`turn >= corner_deg` AND prominence `>= min_prominence_deg`).

    Prevents small circular rings (`radius ~ 6-9 p_med`, steady uniform curvature) from being chopped into
    pieces, while cleanly splitting 4-corner rectangles and stepped brick gables at every 90-deg vertex!
    """
    n = len(pts)
    if n < 7:
        return [pts], [(False, False)]

    work = pts[:-1] if is_closed and np.allclose(pts[0], pts[-1], rtol=0, atol=1e-9) else pts
    n = len(work)
    step = max(np.linalg.norm(np.diff(pts, axis=0), axis=1).mean(), 1e-9)
    peaks = np.zeros(n)
    for radius in (2., 3.):
        k = max(1, min(n // 6, round(radius * p_scale / step)))
        before = work - np.roll(work, k, axis=0)
        after = np.roll(work, -k, axis=0) - work
        angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(before, after), axis=1),
                                       (before * after).sum(axis=1)))
        valid = np.arange(n) if is_closed else np.arange(k, n - k)
        # Compare only angle peaks with their local curvature baseline.
        for i in valid[angles[valid] >= corner_deg]:
            idx = np.arange(i - 3 * k, i + 3 * k + 1)
            idx = idx % n if is_closed else idx[(idx >= k) & (idx < n - k)]
            if angles[i] - np.median(angles[idx]) >= min_prominence_deg:
                peaks[i] = max(peaks[i], angles[i])

    cuts = []
    separation = max(2, round(2 * p_scale / step))
    for i in np.argsort(-peaks):
        if peaks[i] == 0:
            break
        distances = np.abs(np.asarray(cuts, dtype=int) - i)
        if is_closed:
            distances = np.minimum(distances, n - distances)
        if np.all(distances >= separation):
            cuts.append(i)
    if not cuts:
        return [pts], [(is_closed, is_closed)]
    cuts.sort()
    if is_closed:
        work = np.concatenate([work, work[:cuts[0] + 1]])
        cuts.append(n + cuts[0])
    else:
        cuts = [0, *cuts, n - 1]
    return [work[a : b + 1] for a, b in zip(cuts, cuts[1:])], [
        (is_closed or a > 0, is_closed or b < n - 1) for a, b in zip(cuts, cuts[1:])]


def _curve_samples(curve: ParametricCurvePrimitive, p_med: float) -> np.ndarray:
    count = max(12, math.ceil(curve.arc_length() / (.5 * p_med)) + 1)
    return curve.evaluate(num_samples=count)[1]


def _faithful_spline(
    curve: ParametricCurvePrimitive, support: np.ndarray, p_med: float, closed: bool,
) -> bool:
    """Check fitted stations against original members and certified bridge paths."""
    if curve.primitive_type != "CUBIC_BSPLINE_3D":
        return True
    pts = _curve_samples(curve, p_med)
    distances = cKDTree(support).query(pts)[0]
    if distances.max() > 3.5 * p_med or np.percentile(distances, 90) > 2 * p_med:
        return False
    tangents = np.diff(pts, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    bends = np.cross(tangents[:-1], tangents[1:])
    angles = np.arctan2(np.linalg.norm(bends, axis=1), (tangents[:-1] * tangents[1:]).sum(axis=1))
    bends = bends[angles > 1e-5]
    flips = np.count_nonzero((bends[:-1] * bends[1:]).sum(axis=1) < 0)
    return closed or flips < 2 or np.degrees(angles.sum()) <= 160


def _fit_single_minimal_g1_span(
    pts: np.ndarray,
    curve_id: int,
    p_loc: float,
    width_px: float,
    opacity: float,
    role: str,
    supporting_views: list[str],
    template_ribbon: RibbonGeometry,
    surfel_tree: cKDTree | None,
    surfel_normals: np.ndarray | None,
    has_ply: bool,
    *,
    pin_start: bool,
    pin_end: bool,
    is_closed_loop: bool = False,
) -> ParametricCurvePrimitive:
    """Fit an entire smooth corner-to-corner boundary span (or closed loop) as ONE single primitive."""
    if len(pts) > 2:
        keep_m = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-7])
        if is_closed_loop:
            keep_m[-1] = True
        if int(keep_m.sum()) >= 2:
            pts = pts[keep_m]

    arc_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    ptype = "CUBIC_BSPLINE_3D"
    ctrl: np.ndarray
    knots: np.ndarray
    deg: int

    if not is_closed_loop:
        ctrl_l, p90_l, max_l = fit_tls_line_3d(pts, pin_start=pin_start, pin_end=pin_end)
        if len(pts) <= 2 or (p90_l <= 1.32 * p_loc and max_l <= 2.35 * p_loc):
            ptype, ctrl, knots, deg = "LINE_3D", ctrl_l, clamped_uniform_knots(2, 1), 1
        else:
            fitted_arc = False
            ctrl_a, p90_a, max_a, meta_a = fit_orthogonal_circular_arc_3d(pts, pin_start=pin_start, pin_end=pin_end)
            if meta_a.get("valid"):
                rad_a = float(meta_a["radius"])
                sw_a = float(meta_a["sweep_rad"])
                sag_a = rad_a * (1.0 - math.cos(0.5 * min(sw_a, math.pi)))
                if (
                    sag_a >= 1.1 * p_loc
                    and math.radians(12.0) <= sw_a <= math.radians(345.0)
                    and 2.5 * p_loc <= rad_a <= 380.0 * p_loc
                    and p90_a <= 1.48 * p_loc
                    and max_a <= 2.55 * p_loc
                ):
                    ptype, ctrl, knots, deg = "ARC_3D", ctrl_a, clamped_uniform_knots(3, 2), 2
                    fitted_arc = True

            if not fitted_arc:
                m_cap = max(4, min(len(pts), min(32, int(math.ceil(arc_len / max(7.5 * p_loc, 1e-6))) + 3)))
                best_sp = fit_clamped_bspline_to_polyline(pts, num_ctrl=min(4, len(pts)), reg_smooth=7e-3)[:3]
                for m_try in range(4, m_cap + 1):
                    c_sp, k_sp, d_sp, _ = fit_clamped_bspline_to_polyline(pts, num_ctrl=m_try, reg_smooth=7e-3)
                    if pin_start:
                        c_sp[0] = pts[0].copy()
                    if pin_end:
                        c_sp[-1] = pts[-1].copy()
                    cand = ParametricCurvePrimitive(
                        curve_id=curve_id,
                        primitive_type="CUBIC_BSPLINE_3D",
                        control_points=c_sp,
                        knots=k_sp,
                        degree=d_sp,
                        pixel_scale=p_loc,
                    )
                    p90_s, _, max_s = _polyline_to_curve_errors(pts, cand)
                    best_sp = (c_sp, k_sp, d_sp)
                    if p90_s <= 1.02 * p_loc and max_s <= 1.85 * p_loc:
                        break
                ctrl, knots, deg = best_sp
                ptype = "CUBIC_BSPLINE_3D" if deg >= 2 else "LINE_3D"
    else:
        m_loop = max(7, min(len(pts), min(32, int(math.ceil(arc_len / max(6.8 * p_loc, 1e-6))) + 4)))
        c_sp, k_sp, d_sp, _ = fit_clamped_bspline_to_polyline(pts, num_ctrl=m_loop, reg_smooth=5e-3)
        anchor = 0.5 * (c_sp[0] + c_sp[-1])
        c_sp[0] = anchor.copy()
        c_sp[-1] = anchor.copy()
        t_seam = c_sp[1] - c_sp[-2]
        tn = float(np.linalg.norm(t_seam))
        if tn > 1e-8:
            d_half = 0.5 * (float(np.linalg.norm(c_sp[1] - anchor)) + float(np.linalg.norm(anchor - c_sp[-2])))
            u_seam = t_seam / tn
            c_sp[1] = anchor + d_half * u_seam
            c_sp[-2] = anchor - d_half * u_seam
        ctrl, knots, deg, ptype = c_sp, k_sp, d_sp, "CUBIC_BSPLINE_3D"

    m_ctrl = len(ctrl)
    if surfel_tree is not None and surfel_normals is not None and len(surfel_normals) > 0:
        _, idx_n = surfel_tree.query(ctrl, k=1)
        c_nrms = surfel_normals[idx_n].copy()
        for k_i in range(1, m_ctrl):
            if float(np.dot(c_nrms[k_i], c_nrms[k_i - 1])) < -0.2:
                c_nrms[k_i] *= -1.0
    else:
        mean_n = template_ribbon.control_normals.mean(axis=0)
        ln = float(np.linalg.norm(mean_n))
        u_n = mean_n / ln if ln > 1e-8 else np.array([0.0, 0.0, 1.0])
        c_nrms = np.tile(u_n[None, :], (m_ctrl, 1))

    new_rib = copy.deepcopy(template_ribbon)
    new_rib.control_normals = c_nrms
    new_rib.cole_grade = "G1_PRIMARY_CONTOUR"
    if new_rib.cole_category not in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"):
        new_rib.cole_category = "EXTERIOR_SILHOUETTE"
    new_rib.cole_salience = round(max(float(new_rib.cole_salience), 0.90), 4)
    new_rib.edge_class = "SILHOUETTE_CONTOUR"
    if has_ply and not is_closed_loop and new_rib.planar_dihedral_deg < 24.0 and new_rib.albedo_contrast < 0.12:
        new_rib.view_mode = "HORIZON_CONTOUR"
        new_rib.grazing_sigma = 0.20
    else:
        new_rib.view_mode = template_ribbon.view_mode

    eff_role = role if role.startswith("CANONICAL_") else "G1_MACRO_BOUNDARY"
    return ParametricCurvePrimitive(
        curve_id=curve_id,
        primitive_type=ptype,
        control_points=ctrl,
        knots=knots,
        degree=deg,
        pixel_scale=p_loc,
        width_px=width_px,
        opacity=opacity,
        role=eff_role,
        supporting_views=supporting_views,
        confidence=3.0,
        ribbon=new_rib,
    )


def _super_merge_degree2_smooth_g1_primitives(
    prims: list[ParametricCurvePrimitive],
    p_med: float,
    surfel_tree: cKDTree | None,
    surfel_normals: np.ndarray | None,
    has_ply: bool,
    member_support: dict[int, np.ndarray] | None = None,
) -> tuple[list[ParametricCurvePrimitive], int]:
    """Fuse open G1 strokes meeting at a degree-2 vertex with turn `<= 24 deg` into 1 continuous macro-stroke."""
    if len(prims) <= 1:
        return prims, 0

    work = list(prims)
    merged_total = 0
    support = {} if member_support is None else member_support.copy()

    for _it in range(3):
        n_p = len(work)
        if n_p <= 1:
            break
        ep = np.zeros((2 * n_p, 3), dtype=np.float64)
        out_t = np.zeros((2 * n_p, 3), dtype=np.float64)
        is_loop = np.zeros(n_p, dtype=bool)
        pts_cache: list[np.ndarray] = []
        for idx, c in enumerate(work):
            n_s = max(10, min(140, int(math.ceil(c.arc_length() / max(0.85 * p_med, 1e-5))) + 1))
            _, pts_c, deriv, _ = c.evaluate(num_samples=n_s)
            pts_cache.append(pts_c)
            ep[2 * idx] = pts_c[0]
            ep[2 * idx + 1] = pts_c[-1]
            if float(np.linalg.norm(pts_c[-1] - pts_c[0])) < 1.0 * p_med and len(c.control_points) >= 4:
                is_loop[idx] = True
            # Use one-sided endpoint derivatives for the local turn. Whole-span
            # chords are checked separately below to limit recursive drift.
            for side, tangent in enumerate((-deriv[0], deriv[-1])):
                norm = np.linalg.norm(tangent)
                if norm > 1e-9:
                    out_t[2 * idx + side] = tangent / norm

        tr = cKDTree(ep)
        nbrs = tr.query_ball_tree(tr, r=1.85 * p_med)
        cands: list[tuple[float, int, int]] = []
        for ea in range(2 * n_p):
            ca = ea // 2
            if is_loop[ca]:
                continue
            others = [eb for eb in nbrs[ea] if (eb // 2) != ca and not is_loop[eb // 2]]
            # Strict degree-2 continuation (`len(others) == 1`)
            if len(others) != 1:
                continue
            eb = others[0]
            if eb < ea:
                continue
            others_b = [ex for ex in nbrs[eb] if (ex // 2) != (eb // 2) and not is_loop[ex // 2]]
            if len(others_b) != 1:
                continue
            cos_t = float(np.dot(out_t[ea], -out_t[eb]))
            chord_a = ep[ea] - ep[ea ^ 1]
            chord_b = ep[eb ^ 1] - ep[eb]
            chord_cos = chord_a @ chord_b / max(1e-15, np.linalg.norm(chord_a) * np.linalg.norm(chord_b))
            both_lines = work[ca].primitive_type == work[eb // 2].primitive_type == "LINE_3D"
            limit = math.cos(math.radians(16 if both_lines else 24))
            if min(cos_t, chord_cos) >= limit:
                cands.append((-cos_t, ea, eb))

        if not cands:
            break
        cands.sort(key=lambda x: x[0])
        used_c: set[int] = set()
        next_work: list[ParametricCurvePrimitive] = []
        merges_round = 0

        for _, ea, eb in cands:
            ca, cb = ea // 2, eb // 2
            if ca in used_c or cb in used_c:
                continue
            pa = pts_cache[ca][::-1] if (ea % 2 == 0) else pts_cache[ca]
            pb = pts_cache[cb] if (eb % 2 == 0) else pts_cache[cb][::-1]
            joint = 0.5 * (pa[-1] + pb[0])
            joined = np.vstack([pa[:-1], joint[None, :], pb[1:]])
            dom = work[ca] if work[ca].arc_length() >= work[cb].arc_length() else work[cb]
            assert dom.ribbon is not None
            sup_v = sorted(set(work[ca].supporting_views) | set(work[cb].supporting_views))
            fused = _fit_single_minimal_g1_span(
                joined,
                dom.curve_id,
                dom.pixel_scale,
                0.5 * (work[ca].width_px + work[cb].width_px),
                max(work[ca].opacity, work[cb].opacity),
                dom.role,
                sup_v,
                dom.ribbon,
                surfel_tree,
                surfel_normals,
                has_ply,
                pin_start=True,
                pin_end=True,
                is_closed_loop=False,
            )
            samples = np.vstack([support.get(work[ca].curve_id, pa), support.get(work[cb].curve_id, pb)])
            if not _faithful_spline(fused, samples, p_med, False):
                continue
            support[fused.curve_id] = samples
            used_c.update((ca, cb))
            next_work.append(fused)
            merges_round += 1

        for idx, c in enumerate(work):
            if idx not in used_c:
                next_work.append(c)
        work = next_work
        merged_total += merges_round
        if merges_round == 0:
            break

    return work, merged_total


@torch.no_grad()
def _query_polyhedral_rim_support(
    curves_cand: list[ParametricCurvePrimitive],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> np.ndarray:
    """Measure fraction of visible training views in which each 2-face sharp crease acts as an
    occluding polyhedral silhouette (`(N_1 . v)(N_2 . v) <= 0.04` backed by a wide-stride depth/alpha step).
    """
    n_c = len(curves_cand)
    out_frac = np.zeros(n_c, dtype=np.float32)
    if n_c == 0 or evaluator.num_views == 0:
        return out_frac

    S_p = 7
    active_idx: list[int] = []
    pts_l: list[np.ndarray] = []
    tng_l: list[np.ndarray] = []
    n1_l: list[np.ndarray] = []
    n2_l: list[np.ndarray] = []

    for idx, c in enumerate(curves_cand):
        rib = c.ribbon
        if rib is None or rib.face_normal_pos is None or rib.face_normal_neg is None:
            continue
        if max(float(rib.planar_dihedral_deg), float(rib.dihedral_deg)) < 30.0:
            continue
        _, pts_c, tng_c, _, _ = c.evaluate_darboux_frame(num_samples=S_p)
        active_idx.append(idx)
        pts_l.append(pts_c)
        tng_l.append(tng_c)
        n1_l.append(np.tile(np.asarray(rib.face_normal_pos, dtype=np.float32)[None, :], (S_p, 1)))
        n2_l.append(np.tile(np.asarray(rib.face_normal_neg, dtype=np.float32)[None, :], (S_p, 1)))

    if not active_idx:
        return out_frac

    pts_cat = np.concatenate(pts_l, axis=0)
    tng_cat = np.concatenate(tng_l, axis=0)
    n1_cat = np.concatenate(n1_l, axis=0)
    n2_cat = np.concatenate(n2_l, axis=0)
    dev = evaluator.device
    sample_rim_frac = np.zeros(len(pts_cat), dtype=np.float32)

    chunk = 12000
    for s in range(0, len(pts_cat), chunk):
        e = min(len(pts_cat), s + chunk)
        X_t = torch.tensor(pts_cat[s:e], dtype=torch.float32, device=dev)
        T_t = torch.tensor(tng_cat[s:e], dtype=torch.float32, device=dev)
        N1_t = torch.tensor(n1_cat[s:e], dtype=torch.float32, device=dev)
        N2_t = torch.tensor(n2_cat[s:e], dtype=torch.float32, device=dev)

        Xc = torch.einsum("vij,nj->vni", evaluator.R, X_t) + evaluator.t[:, None, :]
        z = Xc[:, :, 2].clamp(min=1e-3)
        u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
        v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]

        Tc = torch.einsum("vij,nj->vni", evaluator.R, T_t)
        du = evaluator.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
        dv = evaluator.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
        t2d = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
        nu, nv = -t2d[:, :, 1], t2d[:, :, 0]

        def to_g(uu: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
            gx = 2.0 * (uu / (evaluator.w - 1.0)) - 1.0
            gy = 2.0 * (vv / (evaluator.h - 1.0)) - 1.0
            return torch.stack([gx, gy], dim=-1).unsqueeze(2)

        s0 = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], to_g(u, v), mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        spw = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :],
            to_g(u + 5.2 * nu, v + 5.2 * nv),
            mode="nearest",
            padding_mode="border",
            align_corners=True,
        ).squeeze(-1)
        smw = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :],
            to_g(u - 5.2 * nu, v - 5.2 * nv),
            mode="nearest",
            padding_mode="border",
            align_corners=True,
        ).squeeze(-1)

        in_f = (Xc[:, :, 2] > 0.2) & (u >= 3.0) & (u <= evaluator.w - 4.0) & (v >= 3.0) & (v <= evaluator.h - 4.0)
        vis = in_f & ((~evaluator.has_depth[:, None]) | (s0[:, 0, :] < 0.94) | (z <= s0[:, 1, :] + 5.2 * p_med))
        v_denom = vis.float().sum(dim=0).clamp(min=1.0)

        v_ray = F.normalize(evaluator.cams[:, None, :] - X_t[None, :, :], dim=-1, eps=1e-8)
        d1 = (v_ray * N1_t[None, :, :]).sum(dim=-1)
        d2 = (v_ray * N2_t[None, :, :]).sum(dim=-1)
        one_face_turns = (torch.maximum(d1, d2) >= 0.14) & (torch.minimum(d1, d2) <= 0.06)

        alpha_step = torch.minimum(spw[:, 0, :], smw[:, 0, :]) < 0.30
        z_far = torch.maximum(spw[:, 1, :], smw[:, 1, :])
        z_near = torch.minimum(spw[:, 1, :], smw[:, 1, :])
        depth_step = (
            (~evaluator.has_depth[:, None])
            | (z_near <= 0.15)
            | ((z_near <= z + 4.0 * p_med) & ((z_far - z) / z >= 0.016))
        )
        hit_rim = vis & one_face_turns & (alpha_step | depth_step)
        sample_rim_frac[s:e] = (hit_rim.float().sum(dim=0) / v_denom).cpu().numpy()

    for k_i, c_idx in enumerate(active_idx):
        sl = slice(k_i * S_p, (k_i + 1) * S_p)
        out_frac[c_idx] = float(np.percentile(sample_rim_frac[sl], 65.0))
    return out_frac


@torch.no_grad()
def optimize_g1_outer_boundaries(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
) -> dict[str, Any]:
    """Optimize `G1_PRIMARY_CONTOUR` into a complete outer/major-occluding boundary with minimal strokes."""
    _validate_training_only_views(bundle, evaluator)
    if not net.curves:
        return {"before_g1_curves": 0, "after_g1_curves": 0, "reduction_pct": 0.0, "retired_bg_table_edges": 0}

    p_med = max(float(bundle.median_pixel_scale), 1e-6)
    _, _, background_ids = identify_foreground_object_core(net, p_med)
    retired_g1 = sum(net.curves[cid].ribbon.cole_grade == "G1_PRIMARY_CONTOUR" for cid in background_ids)
    if len(background_ids):
        for cid in background_ids:
            del net.curves[cid]
        net.rebuild_node_incidence()
    sil_maps, occ_maps, has_sil_view, median_void_frac = _build_training_macro_boundary_fields(
        bundle, device, net=net
    )
    n_sil_views = int(has_sil_view.sum().item())
    is_isolated_void_object = median_void_frac >= 0.45

    g1_cids = [
        cid
        for cid in sorted(net.curves.keys())
        if net.curves[cid].ribbon is not None and net.curves[cid].ribbon.cole_grade == "G1_PRIMARY_CONTOUR"
    ]
    excluded_roles = ("CANONICAL_WINDOW_MUNTIN", "CANONICAL_RECTANGLE_EDGE", "CANONICAL_COAXIAL_ARC")
    g2_cand_cids = [
        cid
        for cid in sorted(net.curves.keys())
        if net.curves[cid].ribbon is not None
        and net.curves[cid].role not in excluded_roles
        and (
            (
                net.curves[cid].ribbon.cole_grade == "G2_STRUCTURAL_CREASE"
                and (net.curves[cid].arc_length() / p_med) >= (6.0 if net.curves[cid].ribbon.is_support_contact else 6.5)
            )
            or (
                not is_isolated_void_object
                and net.curves[cid].ribbon.cole_grade == "G4_MATERIAL_ALBEDO"
                and net.curves[cid].ribbon.photometric_stationarity >= 0.34
                and (net.curves[cid].arc_length() / p_med) >= 8.0
            )
        )
    ]
    before_g1 = len(g1_cids)
    probe_cids = g1_cids + g2_cand_cids
    if not probe_cids:
        return {"before_g1_curves": retired_g1, "after_g1_curves": 0,
                "reduction_pct": 100.0 if retired_g1 else 0.0, "retired_bg_table_edges": len(background_ids)}

    # Step 1: Bidirectional Macroscopic Outer-Silhouette, Support-Contact & Polyhedral Rim Qualification
    S_q = 9
    pts_q_list: list[np.ndarray] = []
    tng_q_list: list[np.ndarray] = []
    for cid in probe_cids:
        _, pq, tq, _, _ = net.curves[cid].evaluate_darboux_frame(num_samples=S_q)
        pts_q_list.append(pq)
        tng_q_list.append(tq)

    q_res = _query_macro_boundary_support(
        np.concatenate(pts_q_list, axis=0),
        np.concatenate(tng_q_list, axis=0),
        evaluator,
        sil_maps,
        occ_maps,
        p_med,
        has_sil_view,
    )
    poly_rim_fracs = _query_polyhedral_rim_support([net.curves[cid] for cid in g2_cand_cids], evaluator, p_med)

    has_ply = bundle.surface_ply_path is not None and _path_exists_safe(bundle.surface_ply_path)
    qualified_g1: list[ParametricCurvePrimitive] = []
    demoted_interior = 0
    promoted_outer_g2 = 0
    retired_grazing_crumbs = 0

    for idx, cid in enumerate(probe_cids):
        c = net.curves[cid]
        rib = c.ribbon
        assert rib is not None
        was_g1 = idx < before_g1
        sl = slice(idx * S_q, (idx + 1) * S_q)
        sil_h = float(np.percentile(q_res["sil_frac"][sl], 65.0))
        occ_h = float(np.percentile(q_res["occ_frac"][sl], 65.0))
        hull_ok = float(np.max(q_res["hull_bad"][sl])) <= 0.08
        len_p = c.arc_length() / p_med
        dih = float(rib.planar_dihedral_deg) if has_ply else max(float(rib.planar_dihedral_deg), float(rib.dihedral_deg))

        if not was_g1:
            g2_sub_idx = idx - before_g1
            poly_rf = float(poly_rim_fracs[g2_sub_idx])
            is_g4_cand = rib.cole_grade == "G4_MATERIAL_ALBEDO"
            promote_sil = n_sil_views >= 3 and sil_h >= (0.48 if is_g4_cand else 0.30) and hull_ok
            promote_contact = (not is_g4_cand) and bool(rib.is_support_contact) and len_p >= 6.0 and hull_ok
            promote_poly_rim = (not is_g4_cand) and poly_rf >= 0.22 and len_p >= 7.5 and hull_ok
            if promote_sil or promote_contact or promote_poly_rim:
                cp_g1 = copy.deepcopy(c)
                assert cp_g1.ribbon is not None
                cp_g1.ribbon.cole_category = "EXTERIOR_SILHOUETTE" if promote_sil else "OCCLUDING_CONTOUR"
                cp_g1.ribbon.cole_grade = "G1_PRIMARY_CONTOUR"
                cp_g1.ribbon.cole_salience = round(max(float(cp_g1.ribbon.cole_salience), 0.90), 4)
                qualified_g1.append(cp_g1)
                del net.curves[cid]
                promoted_outer_g2 += 1
            continue

        # On isolated void-background objects (e.g. smooth rounded ceramic pot), retire smooth low-dihedral
        # grazing chords along the outer vessel wall so the exact alpha=0.50 contour draws 1 unbroken stroke!
        if not rib.is_support_contact and has_ply and dih < 21.0 and rib.albedo_contrast < 0.14 and sil_h >= 0.20:
            if is_isolated_void_object or len_p < 26.0 or rib.view_mode == "HORIZON_CONTOUR":
                del net.curves[cid]
                retired_grazing_crumbs += 1
                continue

        is_true_outer = sil_h >= (0.26 if is_isolated_void_object else 0.20)
        if is_isolated_void_object:
            is_major_occ = occ_h >= 0.28 and rib.depth_jump_rel >= 0.060
        else:
            is_major_occ = (
                (occ_h >= 0.16 and rib.depth_jump_rel >= 0.018)
                or (rib.depth_jump_rel >= 0.048 and occ_h >= 0.10)
            )
        is_macro_corner = rib.cole_category == "SHARP_CREASE" and (sil_h >= 0.18 or occ_h >= 0.24) and len_p >= 7.0

        if rib.is_support_contact or is_true_outer or is_major_occ or is_macro_corner:
            qualified_g1.append(copy.deepcopy(c))
            del net.curves[cid]
        else:
            _demote_curve_from_g1(c)
            demoted_interior += 1

    if not qualified_g1:
        net.rebuild_node_incidence()
        return {
            "before_g1_curves": before_g1 + retired_g1,
            "retired_bg_table_edges": len(background_ids),
            "after_g1_curves": 0,
            "reduction_pct": 100.0,
            "promoted_outer_g2_to_g1": promoted_outer_g2,
            "demoted_interior_to_g2_g3": demoted_interior,
            "retired_grazing_crumbs": retired_grazing_crumbs,
        }

    cam_centers = (
        np.stack([vw.cam_center for vw in bundle.train_views], axis=0)
        if bundle.train_views
        else np.zeros((0, 3), dtype=np.float64)
    )
    ply_str = str(bundle.surface_ply_path) if has_ply else None
    surfel_tree, surfel_pts, surfel_normals, _ = _build_planar_disk_surfel_field(ply_str, cam_centers)

    # Step 2: 3D Ribbon-Tube Parallel & Shingled Boundary Fusion
    tracks, absorbed_par, spliced_ov = _bundle_g1_boundary_tracks(qualified_g1, p_med)

    # Step 3: Surface-Guided Multi-View Gap Bridging, Loop Closure & Parallel Sub-Track Absorption
    chained_tracks, bridged_gaps, closed_loops = _chain_and_close_g1_boundaries(
        tracks, p_med, evaluator, sil_maps, occ_maps, has_sil_view, surfel_tree, surfel_pts
    )
    chained_tracks, absorbed_sub = _absorb_parallel_sub_tracks(chained_tracks, p_med)
    absorbed_par += absorbed_sub

    # Snap sharp corner vertices (`<= 4.5 p_med`) between open boundary tracks before fitting
    open_trks = [trk for trk in chained_tracks if not trk.is_closed]
    corner_snaps = 0
    if len(open_trks) >= 2:
        ep_coords = np.vstack([[t.pts[0], t.pts[-1]] for t in open_trks])
        ep_tr = cKDTree(ep_coords)
        snapped_ep: set[int] = set()
        for ea, eb in sorted(ep_tr.query_pairs(r=4.5 * p_med)):
            if ea // 2 == eb // 2 or ea in snapped_ep or eb in snapped_ep:
                continue
            mid_c = 0.5 * (ep_coords[ea] + ep_coords[eb])
            ta = open_trks[ea // 2]
            tb = open_trks[eb // 2]
            if ea % 2 == 0:
                ta.pts[0] = mid_c.copy()
            else:
                ta.pts[-1] = mid_c.copy()
            if eb % 2 == 0:
                tb.pts[0] = mid_c.copy()
            else:
                tb.pts[-1] = mid_c.copy()
            snapped_ep.add(ea)
            snapped_ep.add(eb)
            corner_snaps += 1

    # Connected-component arc-length map across open tracks sharing snapped corners (`<= 2.2 p_med`)
    n_trks = len(chained_tracks)
    comp_uf = list(range(n_trks))

    def find_comp(x: int) -> int:
        while comp_uf[x] != x:
            comp_uf[x] = comp_uf[comp_uf[x]]
            x = comp_uf[x]
        return x

    if n_trks >= 2:
        ep_all_c = np.vstack([[t.pts[0], t.pts[-1]] for t in chained_tracks])
        ep_global_tree = cKDTree(ep_all_c)
        for ea, eb in ep_global_tree.query_pairs(r=2.2 * p_med):
            ra, rb = find_comp(ea // 2), find_comp(eb // 2)
            if ra != rb:
                comp_uf[rb] = ra
    else:
        ep_global_tree = None

    comp_len_p: dict[int, float] = {}
    for idx_t, trk in enumerate(chained_tracks):
        rc = find_comp(idx_t)
        comp_len_p[rc] = comp_len_p.get(rc, 0.0) + (trk.arc_len / p_med)

    next_cid = (max(net.curves.keys()) + 1) if net.curves else 0
    next_nid = (max(net.nodes.keys()) + 1) if net.nodes else 0
    next_kid = (max(net.carriers.keys()) + 1) if net.carriers else 0

    trk_probe_pts: list[np.ndarray] = []
    trk_probe_tng: list[np.ndarray] = []
    trk_slices: list[tuple[int, int]] = []
    off_t = 0
    for trk in chained_tracks:
        step_k = max(1, len(trk.pts) // 16)
        p_s = trk.pts[::step_k]
        t_s = trk.tang[::step_k]
        trk_probe_pts.append(p_s)
        trk_probe_tng.append(t_s)
        trk_slices.append((off_t, off_t + len(p_s)))
        off_t += len(p_s)
    q_trks = _query_macro_boundary_support(
        np.concatenate(trk_probe_pts, axis=0),
        np.concatenate(trk_probe_tng, axis=0),
        evaluator,
        sil_maps,
        occ_maps,
        p_med,
        has_sil_view,
    )

    new_g1_prims: list[ParametricCurvePrimitive] = []
    demoted_isolated_short = 0

    member_support: dict[int, np.ndarray] = {}
    for idx_trk, trk in enumerate(chained_tracks):
        len_p_trk = trk.arc_len / p_med
        tot_comp_p = comp_len_p[find_comp(idx_trk)]
        ts0, ts1 = trk_slices[idx_trk]
        trk_sil_h = float(np.percentile(q_trks["sil_frac"][ts0:ts1], 65.0))
        is_on_outer_env = trk_sil_h >= 0.22
        has_strong_part_boundary = any(
            m.ribbon is not None and (m.ribbon.is_support_contact or m.ribbon.depth_jump_rel >= 0.028)
            for m in trk.members
        )

        has_corner_neighbor = False
        if not trk.is_closed and ep_global_tree is not None:
            n0 = len(ep_global_tree.query_ball_point(trk.pts[0], r=2.4 * p_med))
            n1 = len(ep_global_tree.query_ball_point(trk.pts[-1], r=2.4 * p_med))
            has_corner_neighbor = (n0 >= 2) or (n1 >= 2)

        if is_on_outer_env or (not is_isolated_void_object and has_strong_part_boundary):
            min_comp_p = 18.0 if is_isolated_void_object else 10.5
        else:
            min_comp_p = 48.0 if is_isolated_void_object else 26.0
        is_contact = any(m.ribbon is not None and m.ribbon.is_support_contact for m in trk.members)
        too_short = tot_comp_p < min_comp_p or (not has_corner_neighbor and len_p_trk < 7.0)
        if not is_contact and not trk.is_closed and too_short:
            for m_orig in trk.members:
                mc = copy.deepcopy(m_orig)
                _demote_curve_from_g1(mc)
                mc.curve_id = next_cid
                net.curves[next_cid] = mc
                next_cid += 1
                demoted_isolated_short += 1
            continue

        m_lens = np.array([max(m.arc_length(), 1e-6) for m in trk.members], dtype=np.float64)
        dom = trk.members[int(np.argmax(m_lens))]
        assert dom.ribbon is not None
        p_loc = float(np.average([m.pixel_scale for m in trk.members], weights=m_lens))
        w_px = float(np.average([m.width_px for m in trk.members], weights=m_lens))
        opac = float(np.average([m.opacity for m in trk.members], weights=m_lens))
        sup_views = sorted({vw for m in trk.members for vw in m.supporting_views})

        sub_polys, _ = _split_at_localized_sharp_corners(
            trk.pts, p_med, is_closed=trk.is_closed, corner_deg=46.)
        samples = [_curve_samples(m, p_med) for m in trk.members]
        # Only links that passed multi-view certification extend the reference cloud.
        for bridge in trk.bridges:
            for a, b in zip(bridge, bridge[1:]):
                stations = max(2, math.ceil(np.linalg.norm(b - a) / (0.5 * p_med)) + 1)
                samples.append(np.linspace(a, b, stations))
        support = np.vstack(samples)
        fitted = []
        for poly in sub_polys:
            if len(poly) < 2 or np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() < 1.8 * p_loc:
                continue
            closed = trk.is_closed and len(sub_polys) == 1
            faired = _bilateral_corner_preserving_fairing(poly, p_scale=p_loc, sigma_p=1.)
            prim = _fit_single_minimal_g1_span(
                faired, next_cid, p_loc, w_px, opac, dom.role, sup_views, dom.ribbon,
                surfel_tree, surfel_normals, has_ply, pin_start=True, pin_end=True, is_closed_loop=closed)
            if not _faithful_spline(prim, support, p_med, closed):
                # Roll back the entire track once, including earlier sub-spans.
                fitted = [copy.deepcopy(m) for m in trk.members]
                break
            fitted.append(prim)
        for prim in fitted:
            prim.curve_id = next_cid
            member_support[next_cid] = support
            new_g1_prims.append(prim)
            next_cid += 1

    # Step 4: Post-Fit Degree-2 Smooth Continuation Super-Merge
    new_g1_prims, super_merged = _super_merge_degree2_smooth_g1_primitives(
        new_g1_prims, p_med, surfel_tree, surfel_normals, has_ply, member_support
    )
    for idx_r, c_r in enumerate(new_g1_prims):
        c_r.curve_id = next_cid + idx_r

    # Step 5: Install shared `JunctionNode`s (`r = 1.25 p_med`) and `GeometricCarrierSpec`s
    if new_g1_prims:
        ep_g1 = np.vstack([[c.control_points[0], c.control_points[-1]] for c in new_g1_prims])
        tr_ep = cKDTree(ep_g1)
        n_ep = len(ep_g1)
        uf = list(range(n_ep))

        def find(x: int) -> int:
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        for a, b in tr_ep.query_pairs(r=1.25 * p_med):
            ra, rb = find(a), find(b)
            if ra != rb:
                uf[rb] = ra

        # Snapping both ends of a short line or arc to one node erases its geometry.
        collapsed = {i for i, c in enumerate(new_g1_prims)
                     if c.primitive_type in ("LINE_3D", "ARC_3D") and find(2 * i) == find(2 * i + 1)}
        clusters: dict[int, list[int]] = {}
        for ei in range(n_ep):
            if ei // 2 in collapsed:
                continue
            clusters.setdefault(find(ei), []).append(ei)

        ep_to_nid: dict[int, int] = {}
        for members_ei in clusters.values():
            nid = next_nid
            next_nid += 1
            pos = ep_g1[members_ei].mean(axis=0)
            kind = "OPEN" if len(members_ei) == 1 else ("CORNER" if len(members_ei) == 2 else "JUNCTION_T")
            net.nodes[nid] = JunctionNode(node_id=nid, position=pos, kind=kind)
            for ei in members_ei:
                ep_to_nid[ei] = nid

        for idx_p, c in enumerate(new_g1_prims):
            if idx_p in collapsed:
                continue
            nid0 = ep_to_nid[2 * idx_p]
            nid1 = ep_to_nid[2 * idx_p + 1]
            c.start_node_id = nid0
            c.end_node_id = nid1
            c.control_points[0] = net.nodes[nid0].position.copy()
            c.control_points[-1] = net.nodes[nid1].position.copy()
            is_loop_c = (nid0 == nid1) and len(c.control_points) >= 4

            kid = next_kid
            next_kid += 1
            c.carrier_id = kid
            if c.primitive_type == "ARC_3D" and len(c.control_points) == 3:
                ag = circular_arc_geometry_from_3pt(c.control_points[0], c.control_points[1], c.control_points[2])
                car = GeometricCarrierSpec(
                    carrier_id=kid,
                    carrier_type="ARC_3D",
                    origin=ag["center"].copy(),
                    axis_or_normal=ag["normal"].copy(),
                    radius=float(ag["radius"]),
                    is_closed_loop=is_loop_c,
                    member_curve_ids=[c.curve_id],
                )
            else:
                dv = c.control_points[-1] - c.control_points[0]
                ln = float(np.linalg.norm(dv))
                axis = dv / ln if ln > 1e-9 else np.array([1.0, 0.0, 0.0])
                car = GeometricCarrierSpec(
                    carrier_id=kid,
                    carrier_type=c.primitive_type,
                    origin=c.control_points[0].copy(),
                    axis_or_normal=axis,
                    is_closed_loop=is_loop_c,
                    member_curve_ids=[c.curve_id],
                )
            net.curves[c.curve_id] = c
            net.carriers[kid] = car
        new_g1_prims = [c for i, c in enumerate(new_g1_prims) if i not in collapsed]

    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()

    after_g1 = len(new_g1_prims)
    g1_lens_p = [c.arc_length() / p_med for c in new_g1_prims] if new_g1_prims else [0.0]
    closed_g1_prims = sum(1 for c in new_g1_prims if c.start_node_id >= 0 and c.start_node_id == c.end_node_id)

    return {
        "before_g1_curves": before_g1 + retired_g1,
        "retired_bg_table_edges": len(background_ids),
        "after_g1_curves": after_g1,
        "reduction_pct": round(100.0 * (1.0 - after_g1 / max(1, before_g1 + retired_g1)), 2),
        "promoted_outer_g2_to_g1": promoted_outer_g2,
        "demoted_interior_to_g2_g3": demoted_interior + demoted_isolated_short,
        "retired_grazing_crumbs": retired_grazing_crumbs,
        "absorbed_parallel_boundary_tracks": absorbed_par,
        "spliced_shingled_overlaps": spliced_ov,
        "bridged_silhouette_gaps": bridged_gaps + super_merged,
        "corner_vertex_snaps": corner_snaps,
        "closed_loop_boundaries": max(closed_loops, closed_g1_prims),
        "median_g1_stroke_len_p": round(float(np.median(g1_lens_p)), 2),
        "p90_g1_stroke_len_p": round(float(np.percentile(g1_lens_p, 90.0)), 2),
    }


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def compute_view_dependent_g1_weights(
    net: CurveNetwork3D,
    view: MultiModalView,
    geom_b: Any | None = None,
    hr: Any | None = None,
) -> dict[int, float]:
    """Weight visible creases and material boundaries using camera pose, projected geometry, depth and alpha."""
    if not net.curves:
        return {}

    p_med = max(float(np.median([c.pixel_scale for c in net.curves.values()])), 1e-6)
    excluded_roles = ("CANONICAL_WINDOW_MUNTIN", "CANONICAL_RECTANGLE_EDGE", "CANONICAL_COAXIAL_ARC")

    cand_curves: list[ParametricCurvePrimitive] = []
    pts_chunks: list[np.ndarray] = []
    tng_chunks: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    off = 0
    S_v = 11

    for cid in sorted(net.curves.keys()):
        c = net.curves[cid]
        rib = c.ribbon
        if rib is None or c.role in excluded_roles:
            continue
        len_p = c.arc_length() / p_med
        if rib.cole_grade == "G2_STRUCTURAL_CREASE" and len_p >= (6.0 if rib.is_support_contact else 6.5):
            pass
        elif rib.cole_grade == "G4_MATERIAL_ALBEDO" and rib.photometric_stationarity >= 0.34 and len_p >= 8.0:
            pass
        else:
            continue
        _, pts_c, tng_c, _, _ = c.evaluate_darboux_frame(num_samples=S_v)
        cand_curves.append(c)
        pts_chunks.append(pts_c)
        tng_chunks.append(tng_c)
        slices.append((off, off + len(pts_c)))
        off += len(pts_c)

    if not cand_curves:
        return {}

    pts_all = np.concatenate(pts_chunks, axis=0)
    h, w = int(view.height), int(view.width)
    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    depth_map = geom_b.depth if geom_b is not None else view.depth
    alpha_map = geom_b.alpha if geom_b is not None else view.alpha

    if hr is not None and geom_b is not None:
        is_occ_all, _ = hr.compute_point_occlusion_and_ndotv(pts_all, view, geom_b)
    else:
        Xc_all = pts_all @ R.T + t[None, :]
        z_all = Xc_all[:, 2]
        is_occ_all = z_all <= 0.18
        if depth_map is not None:
            u_a = np.clip(np.rint(view.fx * Xc_all[:, 0] / np.maximum(z_all, 1e-4) + view.cx).astype(np.int32), 0, w - 1)
            v_a = np.clip(np.rint(view.fy * Xc_all[:, 1] / np.maximum(z_all, 1e-4) + view.cy).astype(np.int32), 0, h - 1)
            d_at = np.asarray(depth_map, dtype=np.float32)[v_a, u_a]
            is_occ_all = is_occ_all | ((d_at > 0.15) & (z_all > d_at + 6.0 * p_med))

    env_m, env_tx, env_ty, has_env = _stamp_network_outer_footprint_contour(net, view, p_med, depth_map)
    if has_env:
        dt_env, near_env = distance_transform_edt(~env_m, return_indices=True)
        tx_env = env_tx[near_env[0], near_env[1]]
        ty_env = env_ty[near_env[0], near_env[1]]
    else:
        dt_env = tx_env = ty_env = None

    cos_32 = math.cos(math.radians(32.0))
    cos_18 = math.cos(math.radians(18.0))
    weights: dict[int, float] = {}
    d_arr = np.asarray(depth_map, dtype=np.float32) if depth_map is not None else None
    a_arr = np.asarray(alpha_map, dtype=np.float32) if alpha_map is not None else None

    for idx, c in enumerate(cand_curves):
        rib = c.ribbon
        assert rib is not None
        s0, s1 = slices[idx]
        pts_c = pts_chunks[idx]
        tng_c = tng_chunks[idx]
        Xc = pts_c @ R.T + t[None, :]
        z = Xc[:, 2]
        u = view.fx * (Xc[:, 0] / np.maximum(z, 1e-4)) + view.cx
        v = view.fy * (Xc[:, 1] / np.maximum(z, 1e-4)) + view.cy
        in_f = (~is_occ_all[s0:s1]) & (z > 0.18) & (u >= 2.0) & (u <= w - 3.0) & (v >= 2.0) & (v <= h - 3.0)
        if int(in_f.sum()) < 3:
            continue

        pts_v = pts_c[in_f]
        tng_v = tng_c[in_f]
        xv = Xc[in_f]
        zv = z[in_f]
        uv_x = u[in_f]
        uv_y = v[in_f]

        Tc = tng_v @ R.T
        du = view.fx * (Tc[:, 0] / zv - xv[:, 0] * Tc[:, 2] / (zv * zv))
        dv = view.fy * (Tc[:, 1] / zv - xv[:, 1] * Tc[:, 2] / (zv * zv))
        tn2 = np.hypot(du, dv)
        tu_x = np.where(tn2 > 1e-6, du / np.maximum(tn2, 1e-6), 1.0)
        tu_y = np.where(tn2 > 1e-6, dv / np.maximum(tn2, 1e-6), 0.0)

        # Criterion A: Lies directly on the 2D outer object footprint perimeter in `view`
        w_env = 0.0
        if dt_env is not None and tx_env is not None and ty_env is not None:
            ui = np.clip(np.rint(uv_x).astype(np.int32), 0, w - 1)
            vi = np.clip(np.rint(uv_y).astype(np.int32), 0, h - 1)
            d_e = cv2.remap(dt_env, uv_x.astype(np.float32)[:, None], uv_y.astype(np.float32)[:, None],
                             cv2.INTER_LINEAR).ravel()
            dot_e = np.abs(tu_x * tx_env[vi, ui] + tu_y * ty_env[vi, ui])
            tol_px = 3.8 if rib.cole_grade == "G4_MATERIAL_ALBEDO" else 4.8
            w_env = _smoothstep(tol_px + 2.2, max(0.5, tol_px - 1.2), float(np.percentile(d_e, 65)))
            w_env *= _smoothstep(cos_32, cos_18, float(np.median(dot_e)))

        is_g2 = rib.cole_grade == "G2_STRUCTURAL_CREASE"
        w_sup = float(is_g2 and rib.is_support_contact)
        w_poly = 0.0
        if is_g2 and (
            rib.face_normal_pos is not None
            and rib.face_normal_neg is not None
            and max(float(rib.planar_dihedral_deg), float(rib.dihedral_deg)) >= 30.0
        ):
            n1 = np.asarray(rib.face_normal_pos, dtype=np.float64)
            n2 = np.asarray(rib.face_normal_neg, dtype=np.float64)
            v_ray = view.cam_center[None, :] - pts_v
            v_ray /= np.maximum(np.linalg.norm(v_ray, axis=1, keepdims=True), 1e-9)
            d1 = float(np.median(v_ray @ n1))
            d2 = float(np.median(v_ray @ n2))
            w_norm = _smoothstep(0.06, 0.22, max(d1, d2)) * _smoothstep(0.16, -0.02, min(d1, d2))
            if w_norm > 0:
                # Bilinear probes avoid pixel-boundary jumps as the camera orbits.
                dx, dy = -5.2 * tu_y, 5.2 * tu_x

                def sides(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    xy = np.stack([uv_x + dx, uv_x - dx]).astype(np.float32)
                    yy = np.stack([uv_y + dy, uv_y - dy]).astype(np.float32)
                    values = cv2.remap(field, xy, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    return np.minimum(*values), np.maximum(*values)

                w_step = float(d_arr is None and a_arr is None)
                if a_arr is not None:
                    low, high = sides(a_arr)
                    w_step = _smoothstep(0.16, 0.65, float(np.median(high - low)))
                if d_arr is not None:
                    near, far = sides(d_arr)
                    near_fit = _smoothstep(7.0, 2.0, float(np.median((near - zv) / p_med)))
                    depth_step = _smoothstep(1.0, 4.0, float(np.median((far - zv) / p_med)))
                    # Zero-depth void may be the near sample. Confirm that its
                    # opposite side actually agrees with the curve's depth.
                    void = _smoothstep(2.0, 0.0, float(np.median(near / p_med)))
                    far_fit = _smoothstep(7.0, 2.0, float(np.median(np.abs(far - zv) / p_med)))
                    gap = _smoothstep(1.0, 4.0, float(np.median((far - near) / p_med)))
                    w_step = max(w_step, near_fit * depth_step * gap, void * far_fit)
                w_poly = w_norm * w_step
        weight = max(w_env, w_sup, w_poly)
        if weight > 0.01:
            weights[int(c.curve_id)] = round(weight, 4)
    return weights


def compute_view_dependent_g1_promotions(
    net: CurveNetwork3D,
    view: MultiModalView,
    geom_b: Any | None = None,
    hr: Any | None = None,
) -> set[int]:
    weights = compute_view_dependent_g1_weights(net, view, geom_b, hr)
    return {cid for cid, weight in weights.items() if weight >= 0.50}
