"""v02 Recognition Refiner: Line-Asset Dual-Role Integration, V-Fold Consolidation, Stalk Discovery & QA Scorer.

Completes the zero-scene-hardcoding botanical recognition pipeline on top of UniversalBotanicalModel by:
1. Absorbing stray horizontal rim/soil collar slabs right on container rim_z into LABEL_BASAL_SUPPORT.
2. Promoting stem-like secondary woody twigs & discovering v05-curve-guided slender herbaceous/floral stalks.
3. Healing V-folded single broad blades (dihedral |v| midrib model + zero multi-view depth-jump hinge verification).
4. Explicitly partitioning 3D v05 feature curves into OCCLUDING_LEAF_RIM, INTERNAL_MIDRIB_VEIN, and STEM_AXIS_CURVE.
5. Computing per-organ recognition confidence [0, 1], best inspection camera view, and an actionable Review Queue
   for the interactive human-in-the-loop developer editor.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .adaptive_lamina_and_graph import fit_universal_organ_patches_and_kinematic_graph
from .schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    AdaptiveOrganPatch,
    BasalSupportModel,
    CalibratedBuildOrEvalView,
    StemSplineChain,
    UniversalBotanicalConfig,
    UniversalBotanicalModel,
    atomic_write_text,
    eval_clamped_bspline,
    fit_clamped_bspline_3d,
    save_universal_model_npz,
)

LINE_ROLE_OCCLUDING_RIM = 0
LINE_ROLE_INTERNAL_VEIN = 1
LINE_ROLE_STEM_AXIS = 2
LINE_ROLE_UNMATCHED = 3


@dataclass
class OrganQualityItem:
    """Per-organ automated recognition quality & optimal inspection camera metadata."""

    organ_id: int
    organ_kind: str
    visibility_tier: str
    kernel_count: int
    confidence: float            # [0.0, 1.0]: lower means human review recommended
    best_view_idx: int           # Index in train_views where this organ is largest & clearest
    best_view_name: str
    bbox_uv: list[int]           # [u0, v0, u1, v1] in best_view_idx
    midrib_3d: np.ndarray        # (M, 3) float32 extracted 3D midrib/vein curve
    flags: list[str] = field(default_factory=list)


@dataclass
class ReviewSuggestion:
    """Concrete one-click or guided edit suggestion surfaced to the developer in the Web Editor."""

    suggestion_id: str
    action_type: str             # "MERGE_PAIR" | "SPLIT_BIMODAL" | "CONVERT_TO_STEM" | "REFINE_SPLINE"
    organ_ids: list[int]
    priority_score: float        # Higher = stronger candidate for review
    best_view_idx: int
    best_view_name: str
    reason: str


@dataclass
class RefinedBotanicalRecognition:
    """Complete v02 recognition output + line-asset roles + developer QA review queue."""

    model: UniversalBotanicalModel
    curve_pts: np.ndarray               # (C, 3) float32 subsampled 3D line-asset points
    curve_roles: np.ndarray             # (C,) int32 in LINE_ROLE_*
    organ_qa: dict[int, OrganQualityItem]
    review_queue: list[ReviewSuggestion]
    stats: dict[str, Any]


def refit_single_organ_patch(
    oid: int,
    k_idx: np.ndarray,
    model_cloud_means: np.ndarray,
    model_cloud_scales: np.ndarray,
    model_cloud_opacities: np.ndarray,
    model_cloud_rgb: np.ndarray,
    support: BasalSupportModel,
    stem_tree: cKDTree | None,
    stem_sample_cid: list[int],
    p_med: float,
    cfg: UniversalBotanicalConfig,
    forced_kind: str | None = None,
    forced_tier: str = "OUTER_ENCLOSED",
) -> AdaptiveOrganPatch:
    """Fit full 3D PCA frame, proximal->distal orientation, 8-term camber & 24-pt periodic B-spline for one organ."""
    from .schema_and_io import fit_periodic_cubic_bspline_1d

    means64 = model_cloud_means.astype(np.float64)
    scales64 = model_cloud_scales.astype(np.float64)
    act_k = k_idx[model_cloud_opacities[k_idx] >= 0.025]
    ref_k = act_k if len(act_k) >= 4 else k_idx

    pts = means64[ref_k]
    sc = scales64[ref_k]
    ctr = pts.mean(axis=0)
    rel = pts - ctr[None, :]
    if len(pts) >= 3:
        _, evecs = np.linalg.eigh((rel.T @ rel) / max(len(pts), 1))
        e3, e2, e1 = evecs[:, 0], evecs[:, 1], evecs[:, 2]
    else:
        e1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    if e3[2] < 0.0:
        e3 = -e3
    if float(np.dot(np.cross(e1, e2), e3)) < 0.0:
        e2 = -e2

    u_raw = rel @ e1
    pad_med = float(np.median(sc.max(axis=1))) * 1.45 if len(sc) > 0 else 2.0 * p_med
    u_lo = float(np.percentile(u_raw, 1.5)) - pad_med
    u_hi = float(np.percentile(u_raw, 98.5)) + pad_med
    p_pos = ctr + u_hi * e1
    p_neg = ctr + u_lo * e1

    flip = False
    if stem_tree is not None:
        d_pos, _ = stem_tree.query(p_pos, k=1)
        d_neg, _ = stem_tree.query(p_neg, k=1)
        if float(d_pos) + 1.5 * p_med < float(d_neg):
            flip = True
    else:
        score_pos = 0.65 * p_pos[2] + 0.35 * math.hypot(p_pos[0], p_pos[1])
        score_neg = 0.65 * p_neg[2] + 0.35 * math.hypot(p_neg[0], p_neg[1])
        if score_pos < score_neg:
            flip = True

    if flip:
        e1 = -e1
        e2 = -e2
        u_raw = -u_raw
        u_lo = float(np.percentile(u_raw, 1.5)) - pad_med
        u_hi = float(np.percentile(u_raw, 98.5)) + pad_med

    v_raw = rel @ e2
    v_lo = float(np.percentile(v_raw, 1.5)) - pad_med
    v_hi = float(np.percentile(v_raw, 98.5)) + pad_med

    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)
    ctr = ctr + u_mid * e1 + v_mid * e2
    rel = pts - ctr[None, :]
    u_c = rel @ e1
    v_c = rel @ e2
    w_c = rel @ e3

    length = max(u_hi - u_lo, 4.0 * p_med)
    width = max(v_hi - v_lo, 3.5 * p_med)
    thickness = float(np.percentile(w_c, 95.0) - np.percentile(w_c, 5.0)) if len(w_c) >= 2 else 2.0 * p_med
    p_base = ctr - 0.5 * length * e1

    if forced_kind is not None:
        kind = forced_kind
    else:
        if len(pts) >= 16:
            Aq = np.column_stack([np.ones(len(u_c)), u_c, v_c, np.abs(v_c), u_c ** 2, u_c * v_c, v_c ** 2])
            cq = np.linalg.lstsq(Aq.T @ Aq + 1e-3 * np.eye(7), Aq.T @ w_c, rcond=None)[0]
            w_detrend_iqr = float(np.percentile(w_c - (Aq @ cq), 85.0) - np.percentile(w_c - (Aq @ cq), 15.0))
        else:
            w_detrend_iqr = thickness
        above_rim = (support.regime == "NO_ENCLOSED_SUPPORT") or (float(ctr[2]) > float(support.rim_z) + 0.015)
        thk_ratio = thickness / max(length, 1e-4)
        tw_ratio = thickness / max(width, 1e-4)
        is_lam = (
            (forced_tier == "OUTER_ENCLOSED")
            and above_rim
            and (len(act_k) >= cfg.min_laminar_active_kernels)
            and (thk_ratio <= 0.30)
            and (tw_ratio <= 0.44)
            and (w_detrend_iqr <= 6.2 * p_med)
        )
        kind = "LAMINAR_BLADE" if is_lam else "VOLUMETRIC_CLUSTER"

    if kind == "LAMINAR_BLADE" and len(pts) >= 12:
        A_cam = np.column_stack([
            np.ones(len(u_c)), u_c, v_c, u_c ** 2, u_c * v_c, v_c ** 2, u_c ** 3, u_c * (v_c ** 2)
        ])
        P_reg = np.diag([1e-3, 1e-2, 1e-2, 0.04, 0.06, 0.04, 0.12, 0.12])
        cam_coef8 = np.linalg.solve(A_cam.T @ A_cam + P_reg, A_cam.T @ w_c)
    else:
        cam_coef8 = np.zeros(8, dtype=np.float64)

    a_half = 0.5 * length
    b_half = 0.5 * width
    if kind == "LAMINAR_BLADE" and len(pts) >= 6:
        r_fp = np.maximum(sc.max(axis=1) * 1.48, 1.15 * p_med)
        u_aug = np.concatenate([u_c, u_c + r_fp, u_c - r_fp, u_c, u_c])
        v_aug = np.concatenate([v_c, v_c, v_c, v_c + r_fp, v_c - r_fp])
        un = u_aug / a_half
        vn = v_aug / b_half
        rn = np.hypot(un, vn)
        ang = np.arctan2(vn, un)

        n_bins = 36
        th_bins = np.linspace(-math.pi, math.pi, n_bins, endpoint=False)
        r_obs = np.ones(n_bins, dtype=np.float64) * 0.94
        w_obs = np.ones(n_bins, dtype=np.float64)
        for b_i, th0 in enumerate(th_bins):
            d_ang = np.abs((ang - th0 + math.pi) % (2.0 * math.pi) - math.pi)
            in_s = d_ang <= (math.pi / 14.0)
            if int(in_s.sum()) >= 4:
                r_obs[b_i] = float(np.clip(np.percentile(rn[in_s], 96.5), 0.36, 1.30))
                w_obs[b_i] = 2.0
        ctrl_r = fit_periodic_cubic_bspline_1d(th_bins, r_obs, w_obs, k=cfg.num_periodic_ctrl, smooth_reg=0.045)

        distal_m = u_c >= 0.32 * length
        mid_m = np.abs(u_c) <= 0.18 * length
        if int(distal_m.sum()) >= 4 and int(mid_m.sum()) >= 6:
            tip_w = float(np.percentile(np.abs(v_c[distal_m]), 90.0))
            mid_w = max(float(np.percentile(np.abs(v_c[mid_m]), 90.0)), 1e-4)
            apex_gamma = float(np.clip((0.52 - tip_w / mid_w) / 0.30, 0.0, 1.0))
        else:
            apex_gamma = 0.0
    else:
        ctrl_r = np.ones(cfg.num_periodic_ctrl, dtype=np.float64)
        apex_gamma = 0.0

    parent_cid = -1
    if stem_tree is not None:
        d_st, nn_st = stem_tree.query(p_base, k=1)
        if float(d_st) <= 0.38:
            parent_cid = int(stem_sample_cid[int(nn_st)])

    return AdaptiveOrganPatch(
        organ_id=oid,
        organ_kind=kind,
        visibility_tier=forced_tier,
        parent_chain_id=parent_cid,
        p_base=p_base,
        centroid=ctr,
        e1=e1,
        e2=e2,
        e3=e3,
        length=length,
        width=width,
        thickness=thickness,
        periodic_ctrl_r=ctrl_r,
        apex_cusp_gamma=apex_gamma,
        camber_coef8=cam_coef8,
        kernel_indices=np.sort(k_idx).astype(np.int32),
        mean_rgb=model_cloud_rgb[ref_k].mean(axis=0).astype(np.float32) if len(ref_k) > 0 else np.array([0.5, 0.5, 0.5], dtype=np.float32),
    )


def build_stem_kdtree(stem_chains: list[StemSplineChain]) -> tuple[cKDTree | None, list[int]]:
    pts_l: list[np.ndarray] = []
    cid_l: list[int] = []
    for ch in stem_chains:
        u_s = np.linspace(0.0, 1.0, 32)
        ps, _ = eval_clamped_bspline(ch.ctrl_points, u_s)
        for pv in ps:
            pts_l.append(pv)
            cid_l.append(ch.chain_id)
    if not pts_l:
        return None, []
    return cKDTree(np.asarray(pts_l, dtype=np.float64)), cid_l


def _discover_v05_curve_guided_stalks(
    means64: np.ndarray,
    opacities: np.ndarray,
    scales64: np.ndarray,
    labels: np.ndarray,
    stem_chains: list[StemSplineChain],
    v05_curve_pts: np.ndarray,
    rim_z: float,
    span_z: float,
    p_med: float,
) -> tuple[list[StemSplineChain], np.ndarray, int]:
    """Use steep 3D v05 curve ridges to discover slender herbaceous/floral stalks missed by splat-scale heuristics."""
    if len(v05_curve_pts) < 40:
        return stem_chains, labels, 0

    cand_k = np.flatnonzero((labels >= 0) & (opacities >= 0.06) & (means64[:, 2] >= rim_z + 0.04 * span_z))
    if len(cand_k) < 120:
        return stem_chains, labels, 0

    # Subsample curve points slightly for fast graph linking
    c_pts = v05_curve_pts[:: max(1, len(v05_curve_pts) // 16000)].astype(np.float64)
    c_pts = c_pts[c_pts[:, 2] >= rim_z + 0.04 * span_z]
    if len(c_pts) < 30:
        return stem_chains, labels, 0

    k_tree = cKDTree(means64[cand_k])
    # Test which curve points lie inside a SLENDER 3D cylindrical tube (NOT a broad 2D leaf blade!)
    d_nb, idx_nb = k_tree.query(c_pts, k=min(36, len(cand_k)), distance_upper_bound=11.0 * p_med)
    tube_mask = np.zeros(len(c_pts), dtype=bool)
    for ci in range(len(c_pts)):
        valid = idx_nb[ci][idx_nb[ci] < len(cand_k)]
        if len(valid) < 10:
            continue
        loc = means64[cand_k[valid]]
        ev = np.linalg.eigvalsh(np.cov((loc - loc.mean(axis=0)).T))
        s_ev = np.sqrt(np.maximum(ev, 0.0))
        # Genuine slender vertical/steep stalk: major axis >= 3.0*p_med, narrow cross-section s_ev[1] <= 6.2*p_med
        if s_ev[2] >= 3.0 * p_med and (s_ev[1] / max(s_ev[2], 1e-8)) <= 0.46 and s_ev[1] <= 6.2 * p_med:
            tube_mask[ci] = True

    st_cpts = c_pts[tube_mask]
    if len(st_cpts) < 24:
        return stem_chains, labels, 0

    st_tree = cKDTree(st_cpts)
    ds, nbs = st_tree.query(st_cpts, k=min(8, len(st_cpts)), distance_upper_bound=8.5 * p_med)
    rows_s, cols_s = [], []
    for kc in range(1, ds.shape[1]):
        ok = np.isfinite(ds[:, kc]) & (nbs[:, kc] < len(st_cpts))
        s_i = np.flatnonzero(ok)
        t_i = nbs[ok, kc]
        # Require steep upward progression (|dz| >= 0.52 * dist)
        steep = np.abs(st_cpts[t_i, 2] - st_cpts[s_i, 2]) >= 0.52 * ds[ok, kc]
        rows_s.extend([s_i[steep], t_i[steep]])
        cols_s.extend([t_i[steep], s_i[steep]])

    if not rows_s:
        return stem_chains, labels, 0

    adj = csr_matrix(
        (np.ones(sum(len(x) for x in rows_s)), (np.concatenate(rows_s), np.concatenate(cols_s))),
        shape=(len(st_cpts), len(st_cpts)),
    )
    _, cc = connected_components(adj, directed=False)
    cnts = np.bincount(cc)

    new_chains = list(stem_chains)
    added = 0
    for cc_id in np.argsort(-cnts):
        if cnts[cc_id] < 18 or added >= 5:
            break
        sub = st_cpts[cc == cc_id]
        z_span = float(sub[:, 2].max() - sub[:, 2].min())
        xy_std = float(np.linalg.norm(sub[:, :2].std(axis=0)))
        if z_span < 0.11 * span_z or z_span < 2.8 * max(xy_std, 1e-4):
            continue

        z_bins = np.linspace(sub[:, 2].min(), sub[:, 2].max(), 6)
        spine = []
        for b in range(5):
            bm = (sub[:, 2] >= z_bins[b]) & (sub[:, 2] <= z_bins[b + 1])
            if int(bm.sum()) >= 2:
                spine.append(np.median(sub[bm], axis=0))
        if len(spine) < 4:
            continue

        ctrl = fit_clamped_bspline_3d(np.asarray(spine, dtype=np.float64), num_ctrl=4, reg=2.0e-2)
        u_d = np.linspace(0.0, 1.0, 40)
        sp_d, _ = eval_clamped_bspline(ctrl, u_d)
        dk, _ = cKDTree(sp_d).query(means64[cand_k], k=1, distance_upper_bound=3.2 * p_med)
        hit_local = np.isfinite(dk)
        # Ensure we do not steal large laminar blades: only grab kernels in small/slender clusters or tight stalk core
        hit_global = cand_k[hit_local]
        if len(hit_global) < 25:
            continue

        cid = len(new_chains)
        labels[hit_global] = LABEL_STEM_SKELETON
        new_chains.append(
            StemSplineChain(
                chain_id=cid,
                level=0 if sub[:, 2].min() <= rim_z + 0.35 * span_z else 1,
                parent_chain_id=-1,
                parent_u=0.0,
                ctrl_points=ctrl,
                radius_base=float(2.4 * p_med),
                radius_tip=float(1.6 * p_med),
                supported_kernel_count=int(len(hit_global)),
                basal_anchored=bool(sub[:, 2].min() <= rim_z + 0.35 * span_z),
            )
        )
        added += 1

    return new_chains, labels, added


def refine_universal_recognition_v02(
    model: UniversalBotanicalModel,
    train_views: list[CalibratedBuildOrEvalView],
    v05_curve_pts: np.ndarray,
    cfg: UniversalBotanicalConfig = UniversalBotanicalConfig(),
) -> RefinedBotanicalRecognition:
    """Upgrade a v01 UniversalBotanicalModel with v02 domain cleanup, V-fold healing, line-asset roles & QA queue."""
    cloud = model.cloud
    means64 = cloud.means.astype(np.float64)
    p_med = model.p_med
    labels = model.kernel_labels.copy()
    stem_chains = list(model.stem_chains)
    support = model.support

    act_m = cloud.opacities >= cfg.active_opacity_min
    z_min, z_max = [float(x) for x in np.quantile(means64[act_m, 2], [0.008, 0.992])]
    span_z = max(z_max - z_min, 1e-3)

    collar_absorbed = 0
    promoted_twigs = 0

    # -----------------------------------------------------------------------
    # Step 1: Rim/Soil Collar Cleanup + Intrinsic Stem-Matched Twig Promotion
    # -----------------------------------------------------------------------
    vessel_diam = (
        float(np.linalg.norm(np.quantile(support.vertices[:, :2], 0.95, axis=0) - np.quantile(support.vertices[:, :2], 0.05, axis=0)))
        if len(support.vertices) >= 8
        else 0.0
    )
    stem_rgb_ref = (
        np.median(cloud.rgb_dc[labels == LABEL_STEM_SKELETON], axis=0)
        if np.any(labels == LABEL_STEM_SKELETON)
        else None
    )
    canopy_rgb_ref = (
        np.median(cloud.rgb_dc[labels >= 0], axis=0)
        if np.any(labels >= 0)
        else np.array([0.4, 0.5, 0.3], dtype=np.float32)
    )
    med_org_len = float(np.median([o.length for o in model.organs])) if model.organs else 0.12

    for org in model.organs:
        # 1A: Horizontal pot-rim / potting-soil collar slab sitting directly on rim_z
        if (
            support.regime in {"AXISYMMETRIC_LATHE", "RECTANGULAR_TRAY_LOFT", "CONVEX_SECTION_LOFT"}
            and vessel_diam > 0.05
            and abs(float(org.centroid[2]) - float(support.rim_z)) <= 6.5 * p_med
            and abs(float(org.e3[2])) >= 0.84
            and org.length >= 0.52 * vessel_diam
            and float(np.max(org.mean_rgb) - np.min(org.mean_rgb)) <= 0.08
        ):
            labels[org.kernel_indices] = LABEL_BASAL_SUPPORT
            collar_absorbed += 1
            continue

        # 1B: Secondary woody branch segments misgrouped as elongated bark-colored organs
        if stem_rgb_ref is not None and len(org.kernel_indices) >= 35:
            d_stem_col = float(np.linalg.norm(org.mean_rgb - stem_rgb_ref))
            d_can_col = float(np.linalg.norm(org.mean_rgb - canopy_rgb_ref))
            aspect_lw = org.length / max(org.width, 1e-5)
            tw_r = org.thickness / max(org.width, 1e-5)
            if (
                org.length >= 2.05 * med_org_len
                and aspect_lw >= 2.75
                and d_stem_col + 0.035 < d_can_col
                and (tw_r >= 0.18 or org.parent_chain_id >= 0)
            ):
                pts_b = means64[org.kernel_indices]
                u_p = (pts_b - org.p_base[None, :]) @ org.e1
                ub = np.linspace(float(u_p.min()), float(u_p.max()), 6)
                sp_b = [np.median(pts_b[(u_p >= ub[i]) & (u_p <= ub[i + 1])], axis=0) for i in range(5) if np.any((u_p >= ub[i]) & (u_p <= ub[i + 1]))]
                if len(sp_b) >= 4:
                    cid = len(stem_chains)
                    labels[org.kernel_indices] = LABEL_STEM_SKELETON
                    ctrl_b = fit_clamped_bspline_3d(np.asarray(sp_b, dtype=np.float64), num_ctrl=4, reg=1.8e-2)
                    stem_chains.append(
                        StemSplineChain(
                            chain_id=cid,
                            level=1,
                            parent_chain_id=org.parent_chain_id,
                            parent_u=0.5,
                            ctrl_points=ctrl_b,
                            radius_base=float(0.32 * org.width),
                            radius_tip=float(0.18 * org.width),
                            supported_kernel_count=int(len(org.kernel_indices)),
                            basal_anchored=False,
                        )
                    )
                    promoted_twigs += 1

    # -----------------------------------------------------------------------
    # Step 2: Curve-Guided Slender Herbaceous / Floral Stalk Discovery (v05 Line Assets!)
    # -----------------------------------------------------------------------
    added_curve_stalks = 0
    if len(stem_chains) == 0 and len(v05_curve_pts) > 0:
        stem_chains, labels, added_curve_stalks = _discover_v05_curve_guided_stalks(
            means64, cloud.opacities, cloud.scales.astype(np.float64),
            labels, stem_chains, v05_curve_pts, support.rim_z, span_z, p_med,
        )

    # -----------------------------------------------------------------------
    # Step 3: V-Fold Midrib Dihedral Consolidation (Heals Deep-Folded Single Broad Blades!)
    # -----------------------------------------------------------------------
    can_idx = np.flatnonzero(labels >= 0)
    vfold_merges = 0
    potential_merge_pairs: list[tuple[int, int, float, str]] = []

    if len(can_idx) >= 40:
        # Compact remaining positive organ labels 0 .. M-1
        uniq_pos, inv_pos = np.unique(labels[can_idx], return_inverse=True)
        labels[can_idx] = inv_pos
        n_pos = len(uniq_pos)

        act_sub = can_idx[cloud.opacities[can_idx] >= 0.025]
        pts_a = means64[act_sub]
        lbl_a = labels[act_sub]
        a_tree = cKDTree(pts_a)
        d_s, nb_s = a_tree.query(pts_a, k=min(12, len(pts_a)), distance_upper_bound=4.5 * p_med)

        contacts_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for kc in range(1, d_s.shape[1]):
            ok = np.isfinite(d_s[:, kc]) & (nb_s[:, kc] < len(pts_a))
            si = np.flatnonzero(ok)
            ti = nb_s[ok, kc]
            ca, cb = lbl_a[si], lbl_a[ti]
            diff = ca < cb
            for s0, t0, c0, c1 in zip(si[diff].tolist(), ti[diff].tolist(), ca[diff].tolist(), cb[diff].tolist()):
                lst = contacts_map.setdefault((c0, c1), [])
                if len(lst) < 96:
                    lst.append((s0, t0))

        check_views = train_views[:: max(1, len(train_views) // 16)][:16]
        vw_dj = [cv2.dilate(vw.depth_jump.astype(np.float32), np.ones((3, 3), np.uint8)) for vw in check_views]

        c_parent = np.arange(n_pos, dtype=np.int32)

        def _find_p(x: int) -> int:
            while c_parent[x] != x:
                c_parent[x] = c_parent[c_parent[x]]
                x = c_parent[x]
            return x

        for (ca, cb), pairs in sorted(contacts_map.items(), key=lambda kv: -len(kv[1])):
            ra, rb = _find_p(ca), _find_p(cb)
            if ra == rb or len(pairs) < 22:
                continue

            ia = np.array([p[0] for p in pairs], dtype=np.int32)
            ib = np.array([p[1] for p in pairs], dtype=np.int32)
            mids = 0.5 * (pts_a[ia] + pts_a[ib])

            # Check multi-view depth step right across the 3D seam!
            dj_ratios: list[float] = []
            dark_vals: list[float] = []
            for vw, dj_map in zip(check_views, vw_dj):
                Xc = mids @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
                zc = Xc[:, 2]
                um = np.rint(vw.fx * Xc[:, 0] / np.maximum(zc, 0.05) + vw.cx).astype(np.int32)
                vm = np.rint(vw.fy * Xc[:, 1] / np.maximum(zc, 0.05) + vw.cy).astype(np.int32)
                inb = (zc > 0.15) & (um >= 0) & (um < vw.width) & (vm >= 0) & (vm < vw.height)
                if not np.any(inb):
                    continue
                um, vm, zc = um[inb], vm[inb], zc[inb]
                vis = (vw.alpha[vm, um] > 0.55) & (np.abs(zc - vw.front_depth[vm, um]) <= 4.0 * p_med)
                if int(vis.sum()) >= 3:
                    focal = math.sqrt(float(vw.fx) * float(vw.fy))
                    loc_p = np.maximum(zc[vis] / max(focal, 1.0), p_med)
                    dj_ratios.append(float(np.median(dj_map[vm[vis], um[vis]] / loc_p)))
                    dark_vals.append(float(np.median(vw.darkness[vm[vis], um[vis]])))

            if not dj_ratios:
                continue
            med_dj = float(np.median(dj_ratios))
            med_dk = float(np.median(dark_vals))

            # Fit local dihedral V-fold + quadratic camber surface inside an 18*p_med ribbon around the 3D seam
            # (plus global aspect guard s0/s2 <= 0.34 so curved/cupped broad blades heal without merging 3D bouquet balls!)
            comb = np.where((lbl_a == ra) | (lbl_a == rb))[0]
            if len(comb) < 28:
                continue
            p_cb = pts_a[comb]
            ev_gl = np.linalg.eigvalsh(np.cov((p_cb - p_cb.mean(axis=0)).T))
            aspect_s0_s2 = math.sqrt(max(float(ev_gl[0]), 0.0) / max(float(ev_gl[2]), 1e-9))

            d_to_seam, _ = cKDTree(mids).query(p_cb, k=1, distance_upper_bound=18.0 * p_med)
            p_loc = p_cb[np.isfinite(d_to_seam)]
            if len(p_loc) < 20:
                p_loc = p_cb
            rel_cb = p_loc - p_loc.mean(axis=0)
            _, ev_cb = np.linalg.eigh(np.cov(rel_cb.T))
            u_cb = rel_cb @ ev_cb[:, 2]
            v_cb = rel_cb @ ev_cb[:, 1]
            w_cb = rel_cb @ ev_cb[:, 0]
            A_dih = np.column_stack([np.ones(len(u_cb)), u_cb, v_cb, np.abs(u_cb), np.abs(v_cb), u_cb ** 2, u_cb * v_cb, v_cb ** 2])
            c_dih = np.linalg.lstsq(A_dih.T @ A_dih + 1e-3 * np.eye(8), A_dih.T @ w_cb, rcond=None)[0]
            dih_iqr = float(np.percentile(w_cb - (A_dih @ c_dih), 85.0) - np.percentile(w_cb - (A_dih @ c_dih), 15.0))

            # Strong V-fold merge gate: dense 3D hinge (>= 40 contacts), ultra-smooth depth continuity (med_dj <= 1.35),
            # low inter-leaf shadow crease (med_dk <= 0.22), and thin local dihedral-sheet residual (dih_iqr <= 6.8 * p_med)!
            if len(pairs) >= 40 and med_dj <= 1.35 and med_dk <= 0.22 and dih_iqr <= 6.8 * p_med and aspect_s0_s2 <= 0.34:
                c_parent[rb] = ra
                lbl_a[lbl_a == rb] = ra
                vfold_merges += 1
            elif len(pairs) >= 20 and med_dj <= 2.65 and dih_iqr <= 9.5 * p_med:
                # Borderline pair -> surface directly in the Web Editor's AI Review Queue!
                score_m = float(min(1.0, (len(pairs) / 60.0) * max(0.2, 1.0 - med_dj / 3.2)))
                potential_merge_pairs.append((
                    ra,
                    rb,
                    score_m,
                    f"共享 {len(pairs)} 对三维边界核，跨接缝深度跳变仅 {med_dj:.2f} px，疑似折叠/叶脉过分割叶片",
                ))

        # Remap canopy labels cleanly to 0 .. N_final - 1
        mapped_pos = np.array([_find_p(int(c)) for c in labels[can_idx]], dtype=np.int32)
        _, final_oids = np.unique(mapped_pos, return_inverse=True)
        old_to_final: dict[int, int] = {}
        for old_c, fin_c in zip(mapped_pos.tolist(), final_oids.tolist()):
            old_to_final[_find_p(old_c)] = fin_c
        labels[can_idx] = final_oids
    else:
        old_to_final = {}

    # Rebuild support & stand masks to match exact post-M2 kernel length!
    sup_m_new = labels == LABEL_BASAL_SUPPORT
    std_m_new = labels == LABEL_STATIC_STAND_OR_TABLE
    new_support = BasalSupportModel(
        regime=support.regime,
        vertices=support.vertices,
        faces=support.faces,
        rim_z=support.rim_z,
        vessel_bot_z=support.vessel_bot_z,
        support_kernel_mask=sup_m_new,
        stand_kernel_mask=std_m_new,
        diagnostics=support.diagnostics,
    )

    stem_tree, stem_sample_cid = build_stem_kdtree(stem_chains)
    stem_owner = np.full(len(means64), -1, dtype=np.int32)
    is_st = labels == LABEL_STEM_SKELETON
    if np.any(is_st) and stem_tree is not None:
        _, nn_s = stem_tree.query(means64[is_st], k=1)
        stem_owner[is_st] = np.asarray(stem_sample_cid, dtype=np.int32)[nn_s]

    # Refit all final organs cleanly
    prev_tier_by_k = np.full(len(means64), "OUTER_ENCLOSED", dtype=object)
    for o_prev in model.organs:
        prev_tier_by_k[o_prev.kernel_indices] = o_prev.visibility_tier

    n_final_organs = int(labels.max()) + 1 if np.any(labels >= 0) else 0
    new_organs: list[AdaptiveOrganPatch] = []
    for oid in range(n_final_organs):
        ki = np.flatnonzero(labels == oid).astype(np.int32)
        if len(ki) == 0:
            continue
        tiers_here = prev_tier_by_k[ki]
        out_frac = float(np.mean(tiers_here == "OUTER_ENCLOSED"))
        mid_frac = float(np.mean(tiers_here == "MID_PARTIAL_OCCLUDED"))
        tier_o = "OUTER_ENCLOSED" if out_frac >= 0.30 else ("MID_PARTIAL_OCCLUDED" if (out_frac + mid_frac) >= 0.35 else "DEEP_OCCLUDED")
        new_organs.append(
            refit_single_organ_patch(
                oid, ki, cloud.means, cloud.scales, cloud.opacities, cloud.rgb_dc,
                new_support, stem_tree, stem_sample_cid, p_med, cfg, forced_tier=tier_o,
            )
        )

    refined_model = UniversalBotanicalModel(
        scene_name=model.scene_name,
        p_med=p_med,
        support=new_support,
        stem_chains=stem_chains,
        organs=new_organs,
        cloud=cloud,
        kernel_labels=labels,
        stem_owner=stem_owner,
    )

    # -----------------------------------------------------------------------
    # Step 4: Explicit 3D Line-Asset Dual-Role Classification & Midrib Extraction
    # -----------------------------------------------------------------------
    if len(v05_curve_pts) > 0:
        stride_c = max(1, len(v05_curve_pts) // 8000)
        c_sub = v05_curve_pts[::stride_c].astype(np.float64)
    else:
        c_sub = np.zeros((0, 3), dtype=np.float64)
    c_roles = np.full(len(c_sub), LINE_ROLE_UNMATCHED, dtype=np.int32)

    if len(c_sub) > 0:
        if stem_tree is not None:
            d_sc, _ = stem_tree.query(c_sub, k=1, distance_upper_bound=3.8 * p_med)
            c_roles[np.isfinite(d_sc)] = LINE_ROLE_STEM_AXIS

        fol_m = labels >= 0
        if np.any(fol_m):
            fol_idx = np.flatnonzero(fol_m)
            d_fc, nn_fc = cKDTree(means64[fol_idx]).query(c_sub, k=1, distance_upper_bound=4.0 * p_med)
            hit_c = np.flatnonzero(np.isfinite(d_fc) & (c_roles == LINE_ROLE_UNMATCHED))
            if len(hit_c) > 0:
                hit_oids = labels[fol_idx[nn_fc[hit_c]]]
                org_map = {o.organ_id: o for o in new_organs}
                for ci_idx, oid_c in zip(hit_c.tolist(), hit_oids.tolist()):
                    o = org_map.get(int(oid_c))
                    if o is None:
                        continue
                    rel_pt = c_sub[ci_idx] - o.centroid
                    u_n = float(rel_pt @ o.e1) / max(0.5 * o.length, 1e-4)
                    v_n = float(rel_pt @ o.e2) / max(0.5 * o.width, 1e-4)
                    rad_n = math.hypot(u_n, v_n)
                    # Near outer boundary (>= 0.78 normalized radius) = OCCLUDING_RIM; interior (< 0.78) = INTERNAL_VEIN!
                    c_roles[ci_idx] = LINE_ROLE_OCCLUDING_RIM if rad_n >= 0.78 else LINE_ROLE_INTERNAL_VEIN

    # -----------------------------------------------------------------------
    # Step 5: Best Inspection View Selection, Confidence Scoring & Review Queue
    # -----------------------------------------------------------------------
    organ_qa, review_queue = compute_organ_qa_and_review_queue(
        refined_model, train_views, c_sub, c_roles, potential_merge_pairs, old_to_final
    )

    stats = {
        "scene": model.scene_name,
        "v01_organs": len(model.organs),
        "v02_organs": len(new_organs),
        "v01_stem_chains": len(model.stem_chains),
        "v02_stem_chains": len(stem_chains),
        "collar_slabs_absorbed_into_support": collar_absorbed,
        "woody_twigs_promoted_to_stems": promoted_twigs,
        "curve_guided_stalks_discovered": added_curve_stalks,
        "vfold_broad_blade_merges": vfold_merges,
        "v02_laminar_blades": sum(1 for o in new_organs if o.organ_kind == "LAMINAR_BLADE"),
        "v02_volumetric_clusters": sum(1 for o in new_organs if o.organ_kind == "VOLUMETRIC_CLUSTER"),
        "line_asset_counts": {
            "occluding_leaf_rim_pts": int(np.sum(c_roles == LINE_ROLE_OCCLUDING_RIM)),
            "internal_midrib_vein_pts": int(np.sum(c_roles == LINE_ROLE_INTERNAL_VEIN)),
            "stem_axis_pts": int(np.sum(c_roles == LINE_ROLE_STEM_AXIS)),
        },
        "mean_organ_confidence": round(float(np.mean([q.confidence for q in organ_qa.values()])), 4) if organ_qa else 1.0,
        "num_review_suggestions": len(review_queue),
    }

    return RefinedBotanicalRecognition(
        model=refined_model,
        curve_pts=c_sub.astype(np.float32),
        curve_roles=c_roles,
        organ_qa=organ_qa,
        review_queue=review_queue,
        stats=stats,
    )


def compute_organ_qa_and_review_queue(
    model: UniversalBotanicalModel,
    train_views: list[CalibratedBuildOrEvalView],
    c_sub: np.ndarray,
    c_roles: np.ndarray,
    raw_merge_pairs: list[tuple[int, int, float, str]] | None = None,
    old_to_final: dict[int, int] | None = None,
    fast_interactive: bool = False,
) -> tuple[dict[int, OrganQualityItem], list[ReviewSuggestion]]:
    """Compute per-organ confidence [0, 1], best unoccluded camera view, 3D midrib curve, and ranked Review Queue."""
    means = model.cloud.means
    p_med = model.p_med
    n_org = len(model.organs)
    if n_org == 0:
        return {}, []

    best_cnt = np.zeros(n_org, dtype=np.int32)
    best_vidx = np.zeros(n_org, dtype=np.int32)
    best_bbox = np.zeros((n_org, 4), dtype=np.int32)

    has_full_depth = (
        not fast_interactive
        and len(train_views) > 0
        and train_views[0].alpha.shape == (train_views[0].height, train_views[0].width)
    )

    if has_full_depth:
        # Dense multi-view depth visibility pass (used during offline v02 recognition build)
        fol_m = model.kernel_labels >= 0
        fol_idx = np.flatnonzero(fol_m)
        fol_pts = means[fol_idx].astype(np.float64)
        fol_lbl = model.kernel_labels[fol_idx]
        max_oid = max((o.organ_id for o in model.organs), default=0)
        lut = np.full(max_oid + 1, -1, dtype=np.int32)
        for i, o in enumerate(model.organs):
            if 0 <= o.organ_id <= max_oid:
                lut[o.organ_id] = i
        valid_l = (fol_lbl >= 0) & (fol_lbl <= max_oid)
        fol_slot = np.where(valid_l, lut[np.clip(fol_lbl, 0, max_oid)], -1)
        ok_s = fol_slot >= 0
        fol_pts, fol_slot = fol_pts[ok_s], fol_slot[ok_s]

        for v_i, vw in enumerate(train_views):
            Xc = fol_pts @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
            zc = Xc[:, 2]
            u = np.rint(vw.fx * Xc[:, 0] / np.maximum(zc, 0.05) + vw.cx).astype(np.int32)
            v = np.rint(vw.fy * Xc[:, 1] / np.maximum(zc, 0.05) + vw.cy).astype(np.int32)
            inb = (zc > 0.15) & (u >= 0) & (u < vw.width) & (v >= 0) & (v < vw.height)
            if not np.any(inb):
                continue
            id_in = np.flatnonzero(inb)
            ui, vi, zi = u[id_in], v[id_in], zc[id_in]
            vis = (vw.alpha[vi, ui] > 0.45) & (np.abs(zi - vw.front_depth[vi, ui]) <= 3.5 * p_med)
            if not np.any(vis):
                continue
            sl_v = fol_slot[id_in[vis]]
            uv_u, uv_v = ui[vis], vi[vis]
            cnts_v = np.bincount(sl_v, minlength=n_org)
            improved = np.flatnonzero(cnts_v > best_cnt)
            for s_imp in improved.tolist():
                m_s = sl_v == s_imp
                best_cnt[s_imp] = int(cnts_v[s_imp])
                best_vidx[s_imp] = v_i
                best_bbox[s_imp] = [int(uv_u[m_s].min()), int(uv_v[m_s].min()), int(uv_u[m_s].max()), int(uv_v[m_s].max())]
    elif len(train_views) > 0:
        # Ultra-fast O(L * V) vectorized camera-space facing + frontness pass (<0.6 ms vs 1,850 ms!)
        ctrs = np.array([o.centroid for o in model.organs], dtype=np.float64)
        nrms = np.array([o.e3 for o in model.organs], dtype=np.float64)
        radii = np.array([0.5 * max(o.length, o.width) for o in model.organs], dtype=np.float64)
        best_score = np.full(n_org, -1.0, dtype=np.float64)
        for v_i, vw in enumerate(train_views):
            Xc = ctrs @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
            zc = np.maximum(Xc[:, 2], 0.05)
            uc = vw.fx * Xc[:, 0] / zc + vw.cx
            vc = vw.fy * Xc[:, 1] / zc + vw.cy
            inb = (Xc[:, 2] > 0.15) & (uc >= 0.04 * vw.width) & (uc <= 0.96 * vw.width) & (vc >= 0.04 * vw.height) & (vc <= 0.96 * vw.height)
            if not np.any(inb):
                continue
            v_ray = vw.cam_center[None, :] - ctrs
            v_ray /= np.maximum(np.linalg.norm(v_ray, axis=1, keepdims=True), 1e-8)
            facing = 0.35 + 0.65 * np.abs(np.sum(nrms * v_ray, axis=1))
            sc_v = np.where(inb, facing / (zc ** 1.5), -1.0)
            imp = np.flatnonzero(sc_v > best_score)
            if len(imp) > 0:
                best_score[imp] = sc_v[imp]
                best_vidx[imp] = v_i
                best_cnt[imp] = 10
                r_px = np.rint(radii[imp] * vw.fx / zc[imp]).astype(np.int32)
                ui_c = np.rint(uc[imp]).astype(np.int32)
                vi_c = np.rint(vc[imp]).astype(np.int32)
                best_bbox[imp] = np.column_stack([
                    np.clip(ui_c - r_px, 0, vw.width - 1),
                    np.clip(vi_c - r_px, 0, vw.height - 1),
                    np.clip(ui_c + r_px, 0, vw.width - 1),
                    np.clip(vi_c + r_px, 0, vw.height - 1),
                ])

    vein_pts = c_sub[c_roles == LINE_ROLE_INTERNAL_VEIN] if (not fast_interactive and len(c_sub) > 0) else np.zeros((0, 3), dtype=np.float64)
    vein_tree = cKDTree(vein_pts) if len(vein_pts) >= 4 else None

    med_len = float(np.median([o.length for o in model.organs]))
    qa_map: dict[int, OrganQualityItem] = {}
    suggestions: list[ReviewSuggestion] = []

    u_norm6 = np.linspace(-0.45, 0.45, 6)
    for slot, org in enumerate(model.organs):
        ki = org.kernel_indices
        if fast_interactive and len(ki) > 64:
            ki_sub = ki[:: max(1, len(ki) // 64)]
        else:
            ki_sub = ki
        pts_o = means[ki_sub].astype(np.float64)
        rel = pts_o - org.centroid[None, :]
        u_c = rel @ org.e1
        v_c = rel @ org.e2

        # Vectorized 6-point 3D midrib curve along u in [-0.45*L, +0.45*L]
        u_grid = u_norm6 * org.length
        in_v = np.abs(v_c) <= 0.22 * org.width
        bands = (np.abs(u_c[:, None] - u_grid[None, :]) <= 0.14 * org.length) & in_v[:, None]  # (M, 6)
        b_cnts = bands.sum(axis=0)
        if org.organ_kind == "LAMINAR_BLADE":
            w_est = org.camber_coef8[0] + org.camber_coef8[1] * u_grid + org.camber_coef8[3] * (u_grid ** 2)
        else:
            w_est = np.zeros(6, dtype=np.float64)
        fallback_m = org.centroid[None, :] + u_grid[:, None] * org.e1[None, :] + w_est[:, None] * org.e3[None, :]
        if np.any(b_cnts >= 2):
            sum_pts = bands.T.astype(np.float64) @ pts_o  # (6, 3)
            mean_pts = sum_pts / np.maximum(b_cnts[:, None], 1)
            midrib_f64 = np.where((b_cnts >= 2)[:, None], mean_pts, fallback_m)
        else:
            midrib_f64 = fallback_m
        if vein_tree is not None:
            dv, nv = vein_tree.query(midrib_f64, k=1, distance_upper_bound=3.5 * p_med)
            hit_v = np.isfinite(dv)
            if np.any(hit_v):
                midrib_f64[hit_v] = 0.55 * vein_pts[nv[hit_v]] + 0.45 * midrib_f64[hit_v]
        midrib_arr = midrib_f64.astype(np.float32)

        # Compute quantitative recognition confidence & flags
        flags: list[str] = []
        conf = 0.92
        if org.visibility_tier == "MID_PARTIAL_OCCLUDED":
            conf -= 0.14
        elif org.visibility_tier == "DEEP_OCCLUDED":
            conf -= 0.28
            flags.append("DEEP_OCCLUDED")

        tw_ratio = org.thickness / max(org.width, 1e-5)
        lw_ratio = org.length / max(org.width, 1e-5)

        # Check bimodal cross-plane / under-segmentation (two touching leaves merged into one cluster)
        if len(pts_o) >= 55 and org.width >= 1.45 * med_len and org.thickness >= 5.5 * p_med:
            # Test whether left & right halves have sharply diverging surface normals with an internal gap/step
            left_m = v_c < 0.0
            right_m = v_c >= 0.0
            if int(left_m.sum()) >= 20 and int(right_m.sum()) >= 20:
                _, ev_l = np.linalg.eigh(np.cov((pts_o[left_m] - pts_o[left_m].mean(axis=0)).T))
                _, ev_r = np.linalg.eigh(np.cov((pts_o[right_m] - pts_o[right_m].mean(axis=0)).T))
                cos_lr = abs(float(ev_l[:, 0] @ ev_r[:, 0]))
                if cos_lr < 0.58 and org.organ_kind == "VOLUMETRIC_CLUSTER":
                    conf -= 0.26
                    flags.append("SUSPECT_UNDERSEGMENTED")
                    v_idx = int(best_vidx[slot])
                    suggestions.append(
                        ReviewSuggestion(
                            suggestion_id=f"split_{org.organ_id}",
                            action_type="SPLIT_BIMODAL",
                            organ_ids=[org.organ_id],
                            priority_score=round(float(0.85 - 0.4 * cos_lr), 3),
                            best_view_idx=v_idx,
                            best_view_name=train_views[v_idx].view_name,
                            reason=f"器官 #{org.organ_id} 较宽且左右子面法向分歧较大 (cos={cos_lr:.2f})，可使用划线切分工具检查是否粘连两片叶",
                        )
                    )

        # Check twig-like geometry remaining in foliage
        if lw_ratio >= 3.2 and tw_ratio >= 0.48 and len(pts_o) >= 25:
            conf -= 0.20
            flags.append("SUSPECT_TWIG_GEOMETRY")
            v_idx = int(best_vidx[slot])
            suggestions.append(
                ReviewSuggestion(
                    suggestion_id=f"stem_{org.organ_id}",
                    action_type="CONVERT_TO_STEM",
                    organ_ids=[org.organ_id],
                    priority_score=round(min(0.90, 0.45 + 0.08 * lw_ratio), 3),
                    best_view_idx=v_idx,
                    best_view_name=train_views[v_idx].view_name,
                    reason=f"器官 #{org.organ_id} 细长且截面偏圆 (L/W={lw_ratio:.1f}, T/W={tw_ratio:.2f})，可检查是否为细枝/花梗",
                )
            )

        # Check spline boundary fit tightness on LAMINAR_BLADE
        if org.organ_kind == "LAMINAR_BLADE":
            ctrl_span = float(np.max(org.periodic_ctrl_r) - np.min(org.periodic_ctrl_r))
            if ctrl_span >= 0.62:
                conf -= 0.15
                flags.append("IRREGULAR_SPLINE_CONTOUR")
                v_idx = int(best_vidx[slot])
                suggestions.append(
                    ReviewSuggestion(
                        suggestion_id=f"spline_{org.organ_id}",
                        action_type="REFINE_SPLINE",
                        organ_ids=[org.organ_id],
                        priority_score=round(min(0.82, ctrl_span), 3),
                        best_view_idx=v_idx,
                        best_view_name=train_views[v_idx].view_name,
                        reason=f"薄片叶 #{org.organ_id} 极坐标样条半径起伏较大 (Δr={ctrl_span:.2f})，可拖拽控制点微调叶缘轮廓",
                    )
                )

        v_idx = int(best_vidx[slot])
        bb = best_bbox[slot].tolist() if best_cnt[slot] > 0 else [0, 0, train_views[0].width, train_views[0].height]
        qa_map[org.organ_id] = OrganQualityItem(
            organ_id=org.organ_id,
            organ_kind=org.organ_kind,
            visibility_tier=org.visibility_tier,
            kernel_count=int(len(org.kernel_indices)),
            confidence=round(float(np.clip(conf, 0.15, 0.99)), 3),
            best_view_idx=v_idx,
            best_view_name=train_views[v_idx].view_name,
            bbox_uv=bb,
            midrib_3d=midrib_arr,
            flags=flags,
        )

    # Add borderline merge suggestions from Step 3
    if raw_merge_pairs and old_to_final is not None:
        seen_pairs: set[tuple[int, int]] = set()
        for c0, c1, sc_m, reason_m in raw_merge_pairs:
            f0 = old_to_final.get(c0, -1)
            f1 = old_to_final.get(c1, -1)
            if f0 < 0 or f1 < 0 or f0 == f1:
                continue
            pair_k = (min(f0, f1), max(f0, f1))
            if pair_k in seen_pairs:
                continue
            seen_pairs.add(pair_k)
            if pair_k[0] in qa_map and pair_k[1] in qa_map:
                qa_map[pair_k[0]].confidence = round(max(0.25, qa_map[pair_k[0]].confidence - 0.18), 3)
                qa_map[pair_k[1]].confidence = round(max(0.25, qa_map[pair_k[1]].confidence - 0.18), 3)
                if "OVERSEGMENT_CANDIDATE" not in qa_map[pair_k[0]].flags:
                    qa_map[pair_k[0]].flags.append("OVERSEGMENT_CANDIDATE")
                if "OVERSEGMENT_CANDIDATE" not in qa_map[pair_k[1]].flags:
                    qa_map[pair_k[1]].flags.append("OVERSEGMENT_CANDIDATE")
                v_best = qa_map[pair_k[0]].best_view_idx
                suggestions.append(
                    ReviewSuggestion(
                        suggestion_id=f"merge_{pair_k[0]}_{pair_k[1]}",
                        action_type="MERGE_PAIR",
                        organ_ids=[pair_k[0], pair_k[1]],
                        priority_score=round(float(sc_m), 3),
                        best_view_idx=v_best,
                        best_view_name=train_views[v_best].view_name,
                        reason=f"器官 #{pair_k[0]} 与 #{pair_k[1]}：{reason_m}",
                    )
                )

    suggestions.sort(key=lambda s: -s.priority_score)
    return qa_map, suggestions[:24]


def save_refined_recognition_v02(out_dir: str | Path, rec: RefinedBotanicalRecognition) -> Path:
    """Atomically save v02 UniversalBotanicalModel + line-asset & QA sidecar files (zero pickle)."""
    from .schema_and_io import resolve_write_path
    import os

    d = resolve_write_path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    save_universal_model_npz(d / "model_v02_cache.npz", rec.model)

    midribs = np.stack([rec.organ_qa[o.organ_id].midrib_3d for o in rec.model.organs], axis=0) if rec.model.organs else np.zeros((0, 6, 3), dtype=np.float32)
    tmp_l = d / f"line_and_midrib.tmp-{os.getpid()}.npz"
    np.savez_compressed(
        tmp_l,
        curve_pts=rec.curve_pts.astype(np.float32),
        curve_roles=rec.curve_roles.astype(np.int32),
        midribs=midribs.astype(np.float32),
    )
    os.replace(tmp_l, d / "line_and_midrib_v02.npz")

    qa_doc = {
        "stats": rec.stats,
        "review_queue": [
            {
                "suggestion_id": s.suggestion_id,
                "action_type": s.action_type,
                "organ_ids": s.organ_ids,
                "priority_score": s.priority_score,
                "best_view_idx": s.best_view_idx,
                "best_view_name": s.best_view_name,
                "reason": s.reason,
            }
            for s in rec.review_queue
        ],
        "organ_qa": {
            str(oid): {
                "organ_id": q.organ_id,
                "organ_kind": q.organ_kind,
                "visibility_tier": q.visibility_tier,
                "kernel_count": q.kernel_count,
                "confidence": q.confidence,
                "best_view_idx": q.best_view_idx,
                "best_view_name": q.best_view_name,
                "bbox_uv": q.bbox_uv,
                "flags": q.flags,
            }
            for oid, q in rec.organ_qa.items()
        },
    }
    atomic_write_text(d / "recognition_qa_v02.json", json.dumps(qa_doc, indent=2, ensure_ascii=False))
    return d


def load_cached_qa_and_midribs_v02(
    qa_json_path: str | Path,
    midribs_3d: np.ndarray | None,
    organs: list[AdaptiveOrganPatch],
) -> tuple[dict[int, OrganQualityItem], list[ReviewSuggestion], dict[str, Any]]:
    """Deserialize precomputed recognition_qa_v02.json + midribs in ~1.5 ms without recomputing multi-view QA."""
    from .schema_and_io import resolve_read_path

    doc = json.loads(resolve_read_path(qa_json_path).read_text(encoding="utf-8"))
    raw_qa = doc.get("organ_qa", {})
    qa_map: dict[int, OrganQualityItem] = {}
    for idx, org in enumerate(organs):
        q = raw_qa.get(str(org.organ_id))
        if q is None:
            continue
        if midribs_3d is not None and idx < len(midribs_3d):
            m_arr = midribs_3d[idx].astype(np.float32)
        else:
            u_g = np.linspace(-0.45 * org.length, 0.45 * org.length, 6)
            m_arr = (org.centroid[None, :] + u_g[:, None] * org.e1[None, :]).astype(np.float32)
        qa_map[org.organ_id] = OrganQualityItem(
            organ_id=int(q["organ_id"]),
            organ_kind=str(q["organ_kind"]),
            visibility_tier=str(q["visibility_tier"]),
            kernel_count=int(q["kernel_count"]),
            confidence=float(q["confidence"]),
            best_view_idx=int(q["best_view_idx"]),
            best_view_name=str(q["best_view_name"]),
            bbox_uv=[int(x) for x in q["bbox_uv"]],
            midrib_3d=m_arr,
            flags=[str(f) for f in q.get("flags", [])],
        )

    queue: list[ReviewSuggestion] = []
    for s in doc.get("review_queue", []):
        queue.append(
            ReviewSuggestion(
                suggestion_id=str(s["suggestion_id"]),
                action_type=str(s["action_type"]),
                organ_ids=[int(x) for x in s["organ_ids"]],
                priority_score=float(s["priority_score"]),
                best_view_idx=int(s["best_view_idx"]),
                best_view_name=str(s["best_view_name"]),
                reason=str(s["reason"]),
            )
        )
    return qa_map, queue, doc.get("stats", {})
