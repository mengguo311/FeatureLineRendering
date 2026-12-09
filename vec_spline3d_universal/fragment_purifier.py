"""Three-Pillar 3D Fragment & Clutter Purifier for Multi-View Parametric Curve Networks:

  1. Pillar 1 (Front-Normal Full-Visibility Contradiction & Wide-Baseline Veto):
     Eliminates synthetic splat-ringing phantoms and narrow-sector specular/glass-reflection
     fragments that lack wide-baseline consistency across unobstructed front-facing training views.
  2. Pillar 2 (Orientation-Binned +-2.0 px Perceptual Band Explaining-Away):
     Ranks curves by structural length, canonical role, and multi-view stationarity; higher-priority
     trunks claim their 3D neighborhood and 2D +-2.0 px tangent-aligned perceptual band across
     training views, retiring parallel shingled duplicates and trimming redundant overlap tails
     while strictly preserving perpendicular T/X junctions.
  3. Pillar 3 (Smooth Surface-Patch & Canonical Domain Purification + Post-Barb Collinear Fusion):
     Purges unanchored oblique/floating micro-spurs inside smooth planar apertures, revolution
     shells, and low-dihedral surface patches, preserves canonical semantic roles on observation-
     deformed balanced splines, and fuses collinear LINE_3D pairs exposed after barb removal.

Strict zero test-view leakage & zero scene-name hardcoding: operates exclusively on
calibrated training views (`split == "train"`) and dimensionless `p_med` units.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from itertools import count, islice
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .balanced_shape_fit import fit_balanced_shape
from .balanced_shape_refinement import _rgbd_lanes, _source_lanes
from .canonical_detail_evidence import CanonicalDetailEvidence
from .canonical_detail_preservation import _restrict_curve, _sample_curve
from .canonical_soft_refinement import _observed_runs, _reference_tangents, _unit
from .multimodal_data import MultiModalSceneBundle
from .observed_track_refinement import refine_observation_tracks
from .schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    bspline_basis_matrices,
    clamped_uniform_knots,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator

_NUM_ORIENT_BINS = 6  # 30-degree orientation buckets on [0, pi)


@dataclass
class _CurveEvidenceProfile:
    cid: int
    length_p: float
    deg_start: int
    deg_end: int
    cole_category: str
    view_mode: str
    role: str
    dihedral_deg: float
    depth_jump_rel: float
    albedo_contrast: float
    fb_contradiction: float
    u_samples: np.ndarray
    pts: np.ndarray
    tangents: np.ndarray
    normals: np.ndarray
    obs_views_med: float
    front_obs_med: float
    sup_views_med: float
    front_hit_ratio: float
    ind_views_max: int
    max_baseline_deg: float
    support_mask: np.ndarray  # (V, M) bool


def _orientation_bin_2d(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Map undirected 2D tangent `(dx, dy)` into `[0, _NUM_ORIENT_BINS - 1]` on `[0, pi)`."""
    ang = np.mod(np.arctan2(dy, dx), math.pi)
    b = np.floor(ang / math.pi * _NUM_ORIENT_BINS).astype(np.int32)
    return np.clip(b, 0, _NUM_ORIENT_BINS - 1)


def _profile_all_curves(
    net: CurveNetwork3D,
    evidence: CanonicalDetailEvidence,
    p_med: float,
) -> dict[int, _CurveEvidenceProfile]:
    if not net.curves:
        return {}

    net.rebuild_node_incidence()
    cids_sorted = sorted(net.curves.keys())
    u_list: list[np.ndarray] = []
    pts_list: list[np.ndarray] = []
    tng_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    lengths_p: list[float] = []

    off = 0
    for cid in cids_sorted:
        c = net.curves[cid]
        L_p = c.arc_length(num_samples=24) / max(p_med, 1e-6)
        n_s = max(5, min(72, int(math.ceil(L_p / 0.70)) + 1))
        u_c, pts_c, tng_c, _, nrm_c = c.evaluate_darboux_frame(num_samples=n_s)
        u_list.append(u_c)
        pts_list.append(pts_c)
        tng_list.append(tng_c)
        nrm_list.append(nrm_c)
        slices.append((off, off + len(pts_c)))
        lengths_p.append(L_p)
        off += len(pts_c)

    pts_all = np.concatenate(pts_list, axis=0)
    tng_all = np.concatenate(tng_list, axis=0)
    nrm_all = np.concatenate(nrm_list, axis=0)
    proof = evidence.query(pts_all, tng_all)

    train_views = evidence.evaluator.views
    cams = np.stack([v.cam_center for v in train_views], axis=0)  # (V, 3)

    profiles: dict[int, _CurveEvidenceProfile] = {}
    for idx_c, cid in enumerate(cids_sorted):
        c = net.curves[cid]
        s0, s1 = slices[idx_c]
        pts_c = pts_list[idx_c]
        nrm_c = nrm_list[idx_c]
        obs_mask = proof.observable_mask[:, s0:s1]  # (V, M)
        sup_mask = proof.support_mask[:, s0:s1]     # (V, M)

        # Front-facing camera check: N(s) . v_cam(s) >= 0.26
        sight = cams[:, None, :] - pts_c[None, :, :]
        sight /= np.maximum(np.linalg.norm(sight, axis=2, keepdims=True), 1e-9)
        ndotv = np.sum(sight * nrm_c[None, :, :], axis=2)  # (V, M)
        front_obs_mask = obs_mask & (ndotv >= 0.26)

        front_obs_cnt = front_obs_mask.sum(axis=0)
        front_sup_cnt = (sup_mask & front_obs_mask).sum(axis=0)
        obs_cnt = obs_mask.sum(axis=0)
        sup_cnt = sup_mask.sum(axis=0)

        if np.any(front_obs_cnt >= 3):
            valid_f = front_obs_cnt >= 3
            front_hit_ratio = float(np.median(front_sup_cnt[valid_f] / np.maximum(front_obs_cnt[valid_f], 1)))
        elif np.any(obs_cnt >= 2):
            valid_o = obs_cnt >= 2
            front_hit_ratio = float(np.median(sup_cnt[valid_o] / np.maximum(obs_cnt[valid_o], 1)))
        else:
            front_hit_ratio = 0.0

        # Max angular baseline among views witnessing >= 30% of stations (at least 2 stations)
        min_st = min(len(pts_c), max(2, int(math.ceil(0.30 * len(pts_c)))))
        view_hits = sup_mask.sum(axis=1) >= min_st
        if int(view_hits.sum()) >= 2:
            mid_pt = pts_c[len(pts_c) // 2]
            v_dirs = cams[view_hits] - mid_pt[None, :]
            v_dirs /= np.maximum(np.linalg.norm(v_dirs, axis=1, keepdims=True), 1e-9)
            min_dot = float(np.clip(np.min(v_dirs @ v_dirs.T), -1.0, 1.0))
            max_base_deg = float(math.degrees(math.acos(min_dot)))
        else:
            max_base_deg = 0.0

        d0 = net.nodes[c.start_node_id].degree if c.start_node_id in net.nodes else 1
        d1 = net.nodes[c.end_node_id].degree if c.end_node_id in net.nodes else 1
        rib = c.ribbon
        profiles[cid] = _CurveEvidenceProfile(
            cid=cid,
            length_p=lengths_p[idx_c],
            deg_start=d0,
            deg_end=d1,
            cole_category=rib.cole_category if rib is not None else "SHARP_CREASE",
            view_mode=rib.view_mode if rib is not None else "STATIC_FEATURE",
            role=c.role,
            dihedral_deg=max(float(rib.planar_dihedral_deg), float(rib.dihedral_deg)) if rib is not None else 0.0,
            depth_jump_rel=float(rib.depth_jump_rel) if rib is not None else 0.0,
            albedo_contrast=float(rib.albedo_contrast) if rib is not None else 0.0,
            fb_contradiction=float(rib.front_blank_contradiction_ratio) if rib is not None else 0.0,
            u_samples=u_list[idx_c],
            pts=pts_c,
            tangents=tng_list[idx_c],
            normals=nrm_c,
            obs_views_med=float(np.median(obs_cnt)),
            front_obs_med=float(np.median(front_obs_cnt)),
            sup_views_med=float(np.median(sup_cnt)),
            front_hit_ratio=front_hit_ratio,
            ind_views_max=int(round(float(np.percentile(proof.independent_views[s0:s1], 65.0)))),
            max_baseline_deg=max_base_deg,
            support_mask=sup_mask,
        )
    return profiles


def _extract_planar_apertures_from_guides(guides: CurveNetwork3D | None, p_med: float) -> list[dict[str, Any]]:
    """Extract 3D bounding rectangles of reconstructed planar window/panel frames from `guides`."""
    if guides is None or not guides.planar_patches:
        return []

    apertures: list[dict[str, Any]] = []
    frame_curves = [
        c for c in guides.curves.values() if c.role == "CANONICAL_RECTANGLE_EDGE" and len(c.control_points) >= 2
    ]
    if len(frame_curves) < 4:
        return []

    # Connected components of CANONICAL_RECTANGLE_EDGE curves sharing corner nodes form closed window frames
    adj: dict[int, list[int]] = {}
    by_node: dict[int, list[int]] = {}
    for c in frame_curves:
        for nid in (c.start_node_id, c.end_node_id):
            if nid >= 0:
                by_node.setdefault(nid, []).append(c.curve_id)
    for cids_n in by_node.values():
        for a in cids_n:
            for b in cids_n:
                if a != b:
                    adj.setdefault(a, []).append(b)

    visited: set[int] = set()
    patches = [
        (
            np.asarray(pl["normal"], dtype=np.float64),
            np.asarray(pl["axis_u"], dtype=np.float64),
            np.asarray(pl["axis_v"], dtype=np.float64),
        )
        for pl in guides.planar_patches
        if isinstance(pl, dict) and "normal" in pl and "axis_u" in pl and "axis_v" in pl
    ]
    if not patches:
        return []

    for c in frame_curves:
        if c.curve_id in visited:
            continue
        comp: list[int] = []
        stack = [c.curve_id]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    stack.append(nb)
        if len(comp) < 3:
            continue

        pts_comp = np.concatenate([guides.curves[k].control_points for k in comp], axis=0)
        # Match best planar patch
        best_pl = None
        best_w_std = 1e9
        for n_w, e_u, e_v in patches:
            w_vals = pts_comp @ n_w
            w_std = float(np.std(w_vals))
            if w_std < best_w_std:
                best_w_std = w_std
                best_pl = (n_w, e_u, e_v, float(np.median(w_vals)))
        if best_pl is None or best_w_std > 4.0 * p_med:
            continue

        n_w, e_u, e_v, w_med = best_pl
        us = pts_comp @ e_u
        vs = pts_comp @ e_v
        u0, u1 = float(np.min(us)), float(np.max(us))
        v0, v1 = float(np.min(vs)), float(np.max(vs))
        if (u1 - u0) >= 5.0 * p_med and (v1 - v0) >= 6.5 * p_med:
            apertures.append(
                {"n_w": n_w, "e_u": e_u, "e_v": e_v, "w": w_med, "u0": u0, "u1": u1, "v0": v0, "v1": v1}
            )
    return apertures


def _extract_revolution_shells_from_guides(guides: CurveNetwork3D | None, p_med: float) -> list[dict[str, Any]]:
    """Extract coaxial surface-of-revolution shell envelopes `(origin, axis, h_min, h_max, r_max)` from `guides`."""
    if guides is None:
        return []
    coax_curves = [c for c in guides.curves.values() if c.role == "CANONICAL_COAXIAL_ARC"]
    if len(coax_curves) < 2:
        return []

    shells: list[dict[str, Any]] = []
    if guides.coaxial_families:
        for fam in guides.coaxial_families:
            if isinstance(fam, dict):
                raw_o = fam.get("axis_origin", fam.get("origin"))
                raw_a = fam.get("axis_dir", fam.get("axis"))
                member_ids = [int(k) for k in fam.get("member_curve_ids", ()) if int(k) in guides.curves]
            else:
                raw_o = getattr(fam, "axis_origin", getattr(fam, "origin", None))
                raw_a = getattr(fam, "axis_dir", getattr(fam, "axis", None))
                member_ids = []
            if raw_o is None or raw_a is None:
                continue
            orig = np.asarray(raw_o, dtype=np.float64)
            axis = np.asarray(raw_a, dtype=np.float64)
            an = float(np.linalg.norm(axis))
            if an < 1e-6:
                continue
            axis = axis / an
            fam_curves = [guides.curves[k] for k in member_ids] if member_ids else coax_curves
            pts_f = np.concatenate([c.evaluate(12)[1] for c in fam_curves], axis=0)
            rel = pts_f - orig[None, :]
            hs = rel @ axis
            rs = np.linalg.norm(rel - hs[:, None] * axis[None, :], axis=1)
            shells.append(
                {
                    "origin": orig,
                    "axis": axis,
                    "h_min": float(np.min(hs)) - 3.5 * p_med,
                    "h_max": float(np.max(hs)) + 3.5 * p_med,
                    "r_min": max(0.0, float(np.percentile(rs, 5.0)) - 4.5 * p_med),
                    "r_max": float(np.max(rs)) + 4.5 * p_med,
                }
            )
    return shells


def _is_aperture_interior_clutter(
    prof: _CurveEvidenceProfile,
    apertures: list[dict[str, Any]],
    p_med: float,
) -> bool:
    """Detect floating oblique/unanchored reflection clutter strictly inside a certified window/panel pane."""
    if not apertures or prof.role.startswith("CANONICAL_"):
        return False
    if prof.cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"):
        return False

    cos_ortho = math.cos(math.radians(13.5))
    pts = prof.pts
    mean_t = _unit(pts[-1] - pts[0]) if np.linalg.norm(pts[-1] - pts[0]) > 1e-8 else prof.tangents[len(pts) // 2]

    for ap in apertures:
        ws = pts @ ap["n_w"]
        if float(np.median(np.abs(ws - ap["w"]))) > 6.5 * p_med:
            continue
        us = pts @ ap["e_u"]
        vs = pts @ ap["e_v"]
        pad = 1.6 * p_med
        inside = (us >= ap["u0"] + pad) & (us <= ap["u1"] - pad) & (vs >= ap["v0"] + pad) & (vs <= ap["v1"] - pad)
        inside_frac = float(np.mean(inside))
        if inside_frac < 0.55:
            continue

        is_ortho = (abs(float(mean_t @ ap["e_u"])) >= cos_ortho) or (abs(float(mean_t @ ap["e_v"])) >= cos_ortho)
        pane_w = ap["u1"] - ap["u0"]
        pane_h = ap["v1"] - ap["v0"]
        spans_pane = prof.length_p * p_med >= 0.72 * min(pane_w, pane_h)

        # Oblique scratch inside flat window pane -> reflection/curtain clutter
        if not is_ortho and prof.length_p < 24.0:
            return True
        # Short floating fragment inside pane that doesn't span pane & lacks high wide-baseline stationarity
        if not spans_pane and (prof.length_p < 14.0 or prof.front_hit_ratio < 0.48):
            return True
    return False


def _is_revolution_shell_glaze_clutter(
    prof: _CurveEvidenceProfile,
    shells: list[dict[str, Any]],
    p_med: float,
) -> bool:
    """Detect non-azimuthal / low-stationarity glaze scratches sitting on a smooth coaxial revolution shell."""
    if not shells or prof.role.startswith("CANONICAL_"):
        return False
    if prof.cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR") or prof.view_mode == "HORIZON_CONTOUR":
        return False

    pts = prof.pts
    tngs = prof.tangents
    for sh in shells:
        rel = pts - sh["origin"][None, :]
        hs = rel @ sh["axis"]
        rad_vec = rel - hs[:, None] * sh["axis"][None, :]
        rs = np.linalg.norm(rad_vec, axis=1)
        on_shell = (hs >= sh["h_min"]) & (hs <= sh["h_max"]) & (rs >= sh["r_min"]) & (rs <= sh["r_max"])
        if float(np.mean(on_shell)) < 0.60:
            continue

        # Azimuthal tangent direction a x r_hat
        r_hat = rad_vec / np.maximum(rs[:, None], 1e-8)
        az_hat = np.cross(sh["axis"][None, :], r_hat)
        az_hat /= np.maximum(np.linalg.norm(az_hat, axis=1, keepdims=True), 1e-8)
        az_align = float(np.median(np.abs(np.sum(tngs * az_hat, axis=1))))

        # Oblique / vertical scratch on smooth ceramic/drum revolution shell with weak RGB consistency
        if az_align < math.cos(math.radians(24.0)) and prof.length_p < 22.0 and prof.front_hit_ratio < 0.45:
            return True
        # Short broken azimuthal splinter on revolution shell already covered by canonical coaxial family
        if prof.length_p < 16.0 and (prof.ind_views_max < 3 or prof.front_hit_ratio < 0.35):
            return True
    return False


def _fuse_post_purification_collinear_lines(net: CurveNetwork3D, p_med: float) -> int:
    """Fuse collinear LINE_3D pairs across newly exposed degree-2 nodes after micro-barb removal."""
    net.rebuild_node_incidence()
    cos_tol = math.cos(math.radians(8.5))
    fused = 0
    changed = True
    while changed:
        changed = False
        net.rebuild_node_incidence()
        for nid, node in list(net.nodes.items()):
            if len(node.incident) != 2:
                continue
            (c1_id, e1), (c2_id, e2) = node.incident
            if c1_id == c2_id or c1_id not in net.curves or c2_id not in net.curves:
                continue
            c1, c2 = net.curves[c1_id], net.curves[c2_id]
            if c1.primitive_type != "LINE_3D" or c2.primitive_type != "LINE_3D":
                continue
            if c1.role != c2.role:
                continue
            cat1 = c1.ribbon.cole_category if c1.ribbon is not None else "SHARP_CREASE"
            cat2 = c2.ribbon.cole_category if c2.ribbon is not None else "SHARP_CREASE"
            if cat1 != cat2:
                continue
            t1 = c1.endpoint_tangent(e1)
            t2 = c2.endpoint_tangent(e2)
            if float(np.dot(t1, t2)) > -cos_tol:
                continue

            # New merged endpoints: the OTHER end of c1 and the OTHER end of c2
            p_start = c1.control_points[-1 if e1 == 0 else 0].copy()
            n_start = c1.end_node_id if e1 == 0 else c1.start_node_id
            p_end = c2.control_points[-1 if e2 == 0 else 0].copy()
            n_end = c2.end_node_id if e2 == 0 else c2.start_node_id
            if n_start == n_end:
                continue

            # Check midpoint deviation from straight chord <= 0.85 * p_med
            chord = p_end - p_start
            c_len = float(np.linalg.norm(chord))
            if c_len < 1e-6:
                continue
            perp_dev = float(np.linalg.norm(np.cross(node.position - p_start, chord)) / c_len)
            if perp_dev > 0.85 * p_med:
                continue

            c1.control_points = np.vstack([p_start, p_end])
            c1.knots = clamped_uniform_knots(2, 1)
            c1.degree = 1
            c1.start_node_id = n_start
            c1.end_node_id = n_end
            c1.supporting_views = sorted(set(c1.supporting_views) | set(c2.supporting_views))
            if c1.ribbon is not None and len(c1.ribbon.control_normals) >= 2:
                n_avg = _unit(c1.ribbon.control_normals.mean(axis=0))
                c1.ribbon.control_normals = np.vstack([n_avg, n_avg])

            del net.curves[c2_id]
            net.nodes.pop(nid, None)
            fused += 1
            changed = True
            break

    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()
    return fused


def purify_fragmented_curve_network(
    net_in: CurveNetwork3D,
    evidence: CanonicalDetailEvidence,
    p_med: float,
    *,
    guides: CurveNetwork3D | None = None,
    band_radius_px: float = 2.1,
    tube_radius_p: float = 2.25,
    min_unclaimed_p: float = 4.6,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Apply 3-Pillar Global Fragment & Redundancy Purification to `net_in`."""
    net = copy.deepcopy(net_in)
    before_count = len(net.curves)
    if before_count == 0:
        return net, {"before_curves": 0, "after_curves": 0}

    profiles = _profile_all_curves(net, evidence, p_med)
    apertures = _extract_planar_apertures_from_guides(guides, p_med)
    shells = _extract_revolution_shells_from_guides(guides, p_med)

    retired_contradiction: list[int] = []
    retired_patch_clutter: list[int] = []

    # =========================================================================
    # Pillar 1 & Pillar 3: Contradiction/Phantom Veto & Surface-Patch Filter
    # =========================================================================
    for cid, prof in list(profiles.items()):
        c = net.curves[cid]
        if c.role == "BRIDGE":
            # Keep topological bridges only if reasonably supported; drop tiny unsupported bridges
            if prof.length_p < 5.0 and prof.ind_views_max < 2:
                del net.curves[cid]
                retired_contradiction.append(cid)
            continue

        if prof.role.startswith("CANONICAL_"):
            continue
        is_sil = prof.cole_category == "EXTERIOR_SILHOUETTE"
        is_occ = prof.cole_category == "OCCLUDING_CONTOUR"
        max_deg = max(prof.deg_start, prof.deg_end)
        min_deg = min(prof.deg_start, prof.deg_end)

        # Pillar 3a: Certified planar window/panel aperture interior glass clutter
        if _is_aperture_interior_clutter(prof, apertures, p_med):
            del net.curves[cid]
            retired_patch_clutter.append(cid)
            continue

        # Pillar 3b: Certified coaxial revolution shell glaze scratches
        if _is_revolution_shell_glaze_clutter(prof, shells, p_med):
            del net.curves[cid]
            retired_patch_clutter.append(cid)
            continue

        if is_sil:
            # Only drop ultra-tiny (< 3.2p) completely isolated zero-RGB silhouette specks
            if prof.length_p < 3.2 and max_deg <= 1 and prof.ind_views_max < 2 and prof.obs_views_med >= 4:
                del net.curves[cid]
                retired_contradiction.append(cid)
            continue

        # Pillar 1a: Phantom Splat-Ringing Veto (observable in >= 5 views, yet < 2 angular RGB views!)
        if (
            not is_occ
            and prof.length_p < 18.0
            and min_deg <= 1
            and prof.obs_views_med >= 5.0
            and prof.ind_views_max < 2
            and prof.sup_views_med < 1.5
        ):
            del net.curves[cid]
            retired_contradiction.append(cid)
            continue

        # Pillar 1b: Narrow-Sector / High-Contradiction Static Interior Fragments
        is_smooth_surface = (
            prof.view_mode == "STATIC_FEATURE"
            and not is_occ
            and prof.dihedral_deg < 16.0
            and prof.depth_jump_rel < 0.018
        )
        if prof.view_mode == "STATIC_FEATURE" and not is_occ:
            # Isolated dangling short segment (< 11p, both ends deg <= 1) contradicted by > 74% of front cameras
            if max_deg <= 1 and prof.length_p < 11.0:
                if (
                    (prof.front_obs_med >= 6.0 and prof.front_hit_ratio < 0.25)
                    or (prof.front_obs_med >= 5.0 and prof.max_baseline_deg < 16.0)
                    or prof.length_p < 3.4
                ):
                    del net.curves[cid]
                    retired_contradiction.append(cid)
                    continue

            # Pillar 3c: Smooth low-dihedral surface patch micro-spurs (< 7.5p with dangling end)
            if is_smooth_surface and min_deg <= 1 and prof.length_p < 7.5:
                if prof.front_hit_ratio < 0.34 or (prof.fb_contradiction > 0.62 and prof.ind_views_max < 3):
                    del net.curves[cid]
                    retired_patch_clutter.append(cid)
                    continue

    # =========================================================================
    # Pillar 2: Orientation-Binned +-2.0 px 2D + 3D Perceptual Band Explaining-Away
    # =========================================================================
    surviving_cids = sorted(net.curves.keys())
    train_views = evidence.evaluator.views
    n_views = len(train_views)
    h_img = int(evidence.evaluator.h)
    w_img = int(evidence.evaluator.w)

    # Precompute 2D disk offsets (dx^2 + dy^2 <= band_radius_px^2) for O(1) vectorized numpy band stamping
    r_ceil = max(1, int(math.ceil(float(band_radius_px))))
    disk_offs = [
        (dy, dx)
        for dy in range(-r_ceil, r_ceil + 1)
        for dx in range(-r_ceil, r_ceil + 1)
        if (dx * dx + dy * dy) <= float(band_radius_px) * float(band_radius_px) + 1e-6
    ]
    disk_dy = np.array([d[0] for d in disk_offs], dtype=np.int32)
    disk_dx = np.array([d[1] for d in disk_offs], dtype=np.int32)

    # Bitmask per pixel across `_NUM_ORIENT_BINS` (`uint8` bitfield: bit `b` set when orientation bin `b` claimed!)
    claimed_2d = [np.zeros((h_img, w_img), dtype=np.uint8) for _ in range(n_views)]
    R_all = np.stack([v.w2c[:3, :3] for v in train_views], axis=0)  # (V, 3, 3)
    t_all = np.stack([v.w2c[:3, 3] for v in train_views], axis=0)   # (V, 3)
    fx_all = np.array([v.fx for v in train_views], dtype=np.float64)[:, None]
    fy_all = np.array([v.fy for v in train_views], dtype=np.float64)[:, None]
    cx_all = np.array([v.cx for v in train_views], dtype=np.float64)[:, None]
    cy_all = np.array([v.cy for v in train_views], dtype=np.float64)[:, None]

    def _priority_score(cid: int) -> float:
        pr = profiles[cid]
        canon_mult = 2.4 if pr.role.startswith("CANONICAL_") else 1.0
        cat_mult = 1.45 if pr.cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR") else 1.0
        hit_mult = 0.55 + 0.45 * min(1.0, pr.front_hit_ratio / 0.50)
        base_mult = 0.75 + 0.25 * min(1.0, pr.max_baseline_deg / 35.0)
        return pr.length_p * canon_mult * cat_mult * hit_mult * base_mult

    ordered_cids = sorted(surviving_cids, key=lambda k: -_priority_score(k))

    tree_pts_chunks: list[np.ndarray] = []
    tree_tng_chunks: list[np.ndarray] = []
    pending_pts_chunks: list[np.ndarray] = []
    pending_tng_chunks: list[np.ndarray] = []
    accepted_tree: cKDTree | None = None
    accepted_tngs_arr: np.ndarray | None = None

    retired_duplicates: list[int] = []
    trimmed_overlaps: int = 0
    cos_3d_dup = math.cos(math.radians(22.5))
    next_nid = max(net.nodes.keys(), default=-1) + 1

    def _project_all_views(pts: np.ndarray, tngs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized projection of `(M, 3)` points & tangents across all `V` views at once."""
        xc = np.einsum("vij,mj->vmi", R_all, pts) + t_all[:, None, :]
        zc = np.maximum(xc[:, :, 2], 1e-5)
        u = fx_all * (xc[:, :, 0] / zc) + cx_all
        v = fy_all * (xc[:, :, 1] / zc) + cy_all
        tc = np.einsum("vij,mj->vmi", R_all, tngs)
        du = fx_all * (tc[:, :, 0] - (xc[:, :, 0] / zc) * tc[:, :, 2])
        dv = fy_all * (tc[:, :, 1] - (xc[:, :, 1] / zc) * tc[:, :, 2])
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(v).astype(np.int32)
        ok = (xc[:, :, 2] > 0.15) & (ui >= 0) & (ui < w_img) & (vi >= 0) & (vi < h_img) & (du * du + dv * dv > 1e-8)
        bins = _orientation_bin_2d(du, dv)
        return ui, vi, bins, ok

    def _flush_pending_to_tree() -> None:
        nonlocal accepted_tree, accepted_tngs_arr
        if not pending_pts_chunks:
            return
        tree_pts_chunks.extend(pending_pts_chunks)
        tree_tng_chunks.extend(pending_tng_chunks)
        pending_pts_chunks.clear()
        pending_tng_chunks.clear()
        accepted_tree = cKDTree(np.concatenate(tree_pts_chunks, axis=0))
        accepted_tngs_arr = np.concatenate(tree_tng_chunks, axis=0)

    def _register_accepted(pts: np.ndarray, tngs: np.ndarray, proj_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None) -> None:
        pending_pts_chunks.append(pts)
        pending_tng_chunks.append(tngs)
        if len(pending_pts_chunks) >= 48:
            _flush_pending_to_tree()

        ui_v, vi_v, bins_v, ok_v = proj_cache if proj_cache is not None else _project_all_views(pts, tngs)
        for v_idx in range(n_views):
            ok_m = ok_v[v_idx]
            if not np.any(ok_m):
                continue
            u_ok = ui_v[v_idx, ok_m]
            v_ok = vi_v[v_idx, ok_m]
            b0 = bins_v[v_idx, ok_m]
            b_prev = (b0 - 1) % _NUM_ORIENT_BINS
            b_next = (b0 + 1) % _NUM_ORIENT_BINS
            bmask = ((1 << b0) | (1 << b_prev) | (1 << b_next)).astype(np.uint8)

            vy = (v_ok[:, None] + disk_dy[None, :]).reshape(-1)
            vx = (u_ok[:, None] + disk_dx[None, :]).reshape(-1)
            bm = np.repeat(bmask, len(disk_dy))
            in_b = (vx >= 0) & (vx < w_img) & (vy >= 0) & (vy < h_img)
            if np.any(in_b):
                np.bitwise_or.at(claimed_2d[v_idx], (vy[in_b], vx[in_b]), bm[in_b])

    for cid in ordered_cids:
        if cid not in net.curves:
            continue
        c = net.curves[cid]
        prof = profiles[cid]
        pts = prof.pts
        tngs = prof.tangents

        # Always keep canonical curves and exterior silhouettes, and register their explanatory band!
        if prof.role.startswith("CANONICAL_") or prof.cole_category == "EXTERIOR_SILHOUETTE" or c.role == "BRIDGE":
            _register_accepted(pts, tngs)
            continue

        m = len(pts)
        explained_3d = np.zeros(m, dtype=bool)
        r_tube = tube_radius_p * p_med
        if accepted_tree is not None and accepted_tngs_arr is not None:
            ds, idxs = accepted_tree.query(pts, k=min(6, len(accepted_tngs_arr)), distance_upper_bound=r_tube)
            if ds.ndim == 1:
                ds, idxs = ds[:, None], idxs[:, None]
            valid_n = np.isfinite(ds)
            safe_i = np.where(valid_n, idxs, 0)
            align = np.abs(np.sum(accepted_tngs_arr[safe_i] * tngs[:, None, :], axis=2))
            explained_3d |= np.any(valid_n & (align >= cos_3d_dup), axis=1)

        if pending_pts_chunks:
            pend_pts = np.concatenate(pending_pts_chunks, axis=0)
            pend_tngs = np.concatenate(pending_tng_chunks, axis=0)
            diff_p = pts[:, None, :] - pend_pts[None, :, :]
            dist_sq = np.sum(diff_p * diff_p, axis=2)
            near_p = dist_sq <= (r_tube * r_tube)
            if np.any(near_p):
                align_p = np.abs(tngs @ pend_tngs.T)
                explained_3d |= np.any(near_p & (align_p >= cos_3d_dup), axis=1)

        # 2D Perceptual Band check across training views where curve is supported
        proj_cache = _project_all_views(pts, tngs)
        ui_v, vi_v, bins_v, ok_v = proj_cache
        sup_views = np.flatnonzero(prof.support_mask.any(axis=1))
        explained_2d = np.zeros(m, dtype=bool)
        if len(sup_views) >= 1:
            claimed_votes = np.zeros(m, dtype=np.int32)
            active_votes = np.zeros(m, dtype=np.int32)
            for v_idx in sup_views:
                hit_s = ok_v[v_idx] & prof.support_mask[v_idx]
                if not np.any(hit_s):
                    continue
                idx_h = np.flatnonzero(hit_s)
                bits = (1 << bins_v[v_idx, idx_h]).astype(np.uint8)
                is_cl = (claimed_2d[v_idx][vi_v[v_idx, idx_h], ui_v[v_idx, idx_h]] & bits) != 0
                active_votes[idx_h] += 1
                claimed_votes[idx_h] += is_cl.astype(np.int32)
            explained_2d = (active_votes > 0) & (claimed_votes >= np.ceil(0.68 * active_votes))

        explained = explained_3d | explained_2d
        exp_frac = float(np.mean(explained))

        # Measure longest contiguous UNEXPLAINED span
        unexplained = ~explained
        best_unexp_len_p = 0.0
        best_run: tuple[int, int] | None = None
        unexp_runs = 0
        i = 0
        while i < m:
            if not unexplained[i]:
                i += 1
                continue
            j = i
            while j < m and unexplained[j]:
                j += 1
            unexp_runs += 1
            i0 = max(0, i - 1)
            j0 = min(m - 1, j)
            run_len_p = float(np.linalg.norm(np.diff(pts[i0 : j0 + 1], axis=0), axis=1).sum()) / max(p_med, 1e-6)
            if run_len_p > best_unexp_len_p:
                best_unexp_len_p = run_len_p
                best_run = (i0, j0)
            i = j

        if exp_frac >= 0.72 and best_unexp_len_p < min_unclaimed_p:
            del net.curves[cid]
            retired_duplicates.append(cid)
            continue

        # Partial shingle trimming: ONLY trim dangling free endpoints (deg <= 1) that shingle alongside
        # an accepted curve — NEVER sever an explicit topological junction shared with another surviving curve!
        if (
            0.30 <= exp_frac < 0.85
            and unexp_runs == 1
            and best_run is not None
            and best_unexp_len_p >= (min_unclaimed_p + 1.0)
            and c.start_node_id != c.end_node_id
        ):
            r0, r1 = best_run
            start_surv_deg = (
                sum(1 for cid_i, _ in net.nodes[c.start_node_id].incident if cid_i in net.curves)
                if c.start_node_id in net.nodes
                else 1
            )
            end_surv_deg = (
                sum(1 for cid_i, _ in net.nodes[c.end_node_id].incident if cid_i in net.curves)
                if c.end_node_id in net.nodes
                else 1
            )
            can_trim_start = (r0 > 0) and (r1 == m - 1) and (start_surv_deg <= 1)
            can_trim_end = (r0 == 0) and (r1 < m - 1) and (end_surv_deg <= 1)
            if can_trim_start or can_trim_end:
                u_lo = float(prof.u_samples[r0])
                u_hi = float(prof.u_samples[r1])
                if u_hi - u_lo >= 0.25:
                    trimmed = _restrict_curve(c, u_lo, u_hi)
                    if r0 > 0:
                        trimmed.start_node_id = next_nid
                        net.nodes[next_nid] = JunctionNode(next_nid, trimmed.control_points[0].copy(), kind="ENDPOINT")
                        next_nid += 1
                    if r1 < m - 1:
                        trimmed.end_node_id = next_nid
                        net.nodes[next_nid] = JunctionNode(next_nid, trimmed.control_points[-1].copy(), kind="ENDPOINT")
                        next_nid += 1
                    net.curves[cid] = trimmed
                    pts = pts[r0 : r1 + 1]
                    tngs = tngs[r0 : r1 + 1]
                    trimmed_overlaps += 1

        _register_accepted(pts, tngs)

    # =========================================================================
    # Step D: Fuse collinear LINE_3D pairs exposed after micro-barb removal
    # =========================================================================
    fused_pairs = _fuse_post_purification_collinear_lines(net, p_med)

    # Prune orphaned nodes with degree == 0
    net.rebuild_node_incidence()
    for nid in [k for k, nd in net.nodes.items() if len(nd.incident) == 0]:
        del net.nodes[nid]

    after_count = len(net.curves)
    stats = {
        "before_curves": int(before_count),
        "after_curves": int(after_count),
        "net_reduction_curves": int(before_count - after_count),
        "net_reduction_pct": round(100.0 * float(before_count - after_count) / max(before_count, 1), 2),
        "retired_contradiction_or_phantom": len(retired_contradiction),
        "retired_surface_patch_clutter": len(retired_patch_clutter),
        "retired_band_duplicates": len(retired_duplicates),
        "trimmed_partial_overlaps": int(trimmed_overlaps),
        "fused_collinear_pairs": int(fused_pairs),
        "planar_apertures_purified": len(apertures),
        "revolution_shells_purified": len(shells),
    }
    return net, stats


def _install_observation_fitted_guides(
    context_net: CurveNetwork3D,
    guides: CurveNetwork3D,
    evidence: CanonicalDetailEvidence,
    p_med: float,
    *,
    source_net_for_lanes: CurveNetwork3D | None = None,
) -> dict[str, int]:
    """Install canonical guides onto `context_net`, softly deforming each guide via
    `fit_balanced_shape` wherever continuous RGB-D observation tracks exist while
    retaining exact canonical semantic roles (`CANONICAL_*`) and topological junctions!
    """
    canon_guides = [
        (cid, c) for cid, c in sorted(guides.curves.items()) if c.role.startswith("CANONICAL_")
    ]
    if not canon_guides:
        return {"installed_guides": 0, "observation_deformed_guides": 0, "scaffold_retained_guides": 0}

    references = []
    for cid, c in canon_guides:
        u, pts, tngs = _reference_tangents(c, p_med)
        _, _, _, lat, nrm = c.evaluate_darboux_frame(len(pts))
        references.append((cid, c, pts, tngs, lat, nrm, u))

    # Collect confirmed nearby 3D points from raw source network (or context_net)
    lane_net = source_net_for_lanes if source_net_for_lanes is not None else context_net
    anchor = cKDTree(np.concatenate([r[2] for r in references], axis=0))
    src_pts_l, src_tng_l, src_id_l = [], [], []
    for cid_s, cs in sorted(lane_net.curves.items()):
        if cs.role == "BRIDGE" or (cs.ribbon is not None and cs.ribbon.view_mode == "HORIZON_CONTOUR"):
            continue
        _, p_s, t_s = _sample_curve(cs, p_med)
        if np.isfinite(anchor.query(p_s, distance_upper_bound=6.5 * p_med)[0]).any():
            src_pts_l.append(p_s)
            src_tng_l.append(t_s)
            src_id_l.append(np.full(len(p_s), cid_s, dtype=np.int32))

    if src_pts_l:
        sp = np.concatenate(src_pts_l, axis=0)
        st = np.concatenate(src_tng_l, axis=0)
        sid = np.concatenate(src_id_l, axis=0)
        pr_s = evidence.query(sp, st)
        conf = (pr_s.independent_views >= 2) | ((pr_s.supporting_views == 1) & (pr_s.observable_views >= 3))
        if np.any(conf):
            voters = pr_s.support_mask[:, conf]
            cnt_v = voters.sum(axis=0)
            rep = np.where(voters, pr_s.reprojection_distance_px[:, conf], 0.0).sum(axis=0)
            s_rank = np.log1p(np.minimum(cnt_v, 12)) - 0.33 * rep / np.maximum(cnt_v, 1)
            sp, st, sid = sp[conf], st[conf], sid[conf]
            src_tree: cKDTree | None = cKDTree(sp)
        else:
            src_tree = sp = st = cnt_v = s_rank = sid = None
    else:
        src_tree = sp = st = cnt_v = s_rank = sid = None

    rgb_lanes = _rgbd_lanes(references, evidence, p_med)

    next_cid = max(context_net.curves.keys(), default=-1) + 1
    next_nid = max(context_net.nodes.keys(), default=-1) + 1
    next_kid = max(context_net.carriers.keys(), default=-1) + 1

    # Map guide shared node IDs (e.g. window corners, closed ring SMOOTH_CONTINUATION seams) into context_net!
    guide_node_map: dict[int, int] = {}
    guide_carrier_map: dict[int, int] = {}

    def _map_guide_node(g_nid: int, fallback_pos: np.ndarray) -> int:
        nonlocal next_nid
        if g_nid >= 0 and g_nid in guides.nodes:
            if g_nid not in guide_node_map:
                gn = guides.nodes[g_nid]
                new_id = next_nid
                next_nid += 1
                context_net.nodes[new_id] = JunctionNode(new_id, gn.position.copy(), kind=gn.kind)
                guide_node_map[g_nid] = new_id
            return guide_node_map[g_nid]
        new_id = next_nid
        next_nid += 1
        context_net.nodes[new_id] = JunctionNode(new_id, fallback_pos.copy(), kind="ENDPOINT")
        return new_id

    def _map_guide_carrier(g_kid: int, prim_type: str, p0: np.ndarray, t0: np.ndarray) -> int:
        nonlocal next_kid
        if g_kid >= 0 and g_kid in guides.carriers:
            if g_kid not in guide_carrier_map:
                gc = guides.carriers[g_kid]
                new_k = next_kid
                next_kid += 1
                context_net.carriers[new_k] = GeometricCarrierSpec(
                    carrier_id=new_k,
                    carrier_type=gc.carrier_type,
                    origin=gc.origin.copy(),
                    axis_or_normal=gc.axis_or_normal.copy(),
                    radius=gc.radius,
                    is_closed_loop=gc.is_closed_loop,
                    member_curve_ids=[],
                )
                guide_carrier_map[g_kid] = new_k
            return guide_carrier_map[g_kid]
        new_k = next_kid
        next_kid += 1
        context_net.carriers[new_k] = GeometricCarrierSpec(
            carrier_id=new_k,
            carrier_type=prim_type,
            origin=p0.copy(),
            axis_or_normal=t0.copy(),
            is_closed_loop=False,
            member_curve_ids=[],
        )
        return new_k

    n_deformed = 0
    n_retained = 0

    for g_cid, template, xyz, direction, _, _, u in references:
        geom = _source_lanes(xyz, direction, src_tree, sp, st, cnt_v, s_rank, sid, p_med)
        ordered = []
        for a, b in zip(geom, islice(rgb_lanes, len(xyz))):
            row = []
            for opt in sorted(a + b, key=lambda q: -q.strength):
                if all(np.linalg.norm(opt.point - it.point) >= 0.64 * p_med for it in row):
                    row.append(opt)
            ordered.append(row[:5])

        # Check if an observation track covers >= 75% of the guide span so we deform smoothly
        # while keeping exact corner/ring endpoint topology!
        best_path = None
        best_start = 0
        for st_idx, path in _observed_runs(ordered, xyz, direction, p_med):
            if best_path is None or len(path) > len(best_path):
                best_path = path
                best_start = st_idx

        installed = copy.deepcopy(template)
        if best_path is not None and len(best_path) >= max(6, int(0.75 * len(xyz))):
            obs_pts = np.array([o.point for o in best_path], dtype=np.float64)
            # Pin exact guide endpoints when guide shares corners or closed-ring seams
            if best_start == 0:
                obs_pts[0] = template.control_points[0].copy()
            if best_start + len(best_path) >= len(xyz) - 1:
                obs_pts[-1] = template.control_points[-1].copy()

            seg_d = np.linalg.norm(np.diff(obs_pts, axis=0), axis=1)
            if np.all(seg_d > 1e-6 * p_med):
                u_obs = np.r_[0.0, np.cumsum(seg_d)]
                u_obs /= max(float(u_obs[-1]), 1e-8)
                w_obs = np.clip(np.asarray([o.donors for o in best_path], dtype=np.float64) / 4.0, 0.5, 2.0)
                end_t = (
                    -template.endpoint_tangent(0) if template.is_closed_or_smooth_end(guides, 0) else None,
                    template.endpoint_tangent(1) if template.is_closed_or_smooth_end(guides, 1) else None,
                ) if hasattr(template, "is_closed_or_smooth_end") else (
                    -template.endpoint_tangent(0) if (template.start_node_id in guides.nodes and guides.nodes[template.start_node_id].kind == "SMOOTH_CONTINUATION") else None,
                    template.endpoint_tangent(1) if (template.end_node_id in guides.nodes and guides.nodes[template.end_node_id].kind == "SMOOTH_CONTINUATION") else None,
                )
                fitted = fit_balanced_shape(
                    obs_pts,
                    xyz[best_start : best_start + len(best_path)],
                    scale=p_med,
                    weights=w_obs,
                    stations=u_obs,
                    endpoint_tangents=end_t,
                    max_displacement=1.25,
                )
                if fitted is not None and best_start <= 1 and (best_start + len(best_path) >= len(xyz) - 2):
                    ctrls, kts, deg = fitted
                    ctrls[0] = template.control_points[0].copy()
                    ctrls[-1] = template.control_points[-1].copy()
                    installed.primitive_type = "CUBIC_BSPLINE_3D"
                    installed.control_points = ctrls
                    installed.knots = kts
                    installed.degree = deg
                    if installed.ribbon is not None:
                        n_mean = template.mean_surface_normal()
                        if n_mean is not None:
                            installed.ribbon.control_normals = np.tile(n_mean, (len(ctrls), 1))
                    n_deformed += 1
                else:
                    n_retained += 1
            else:
                n_retained += 1
        else:
            n_retained += 1

        # Preserve exact canonical semantic role (`CANONICAL_COAXIAL_ARC`, `CANONICAL_WINDOW_MUNTIN`, etc.)!
        installed.role = template.role
        installed.curve_id = next_cid
        next_cid += 1
        installed.start_node_id = _map_guide_node(template.start_node_id, installed.control_points[0])
        installed.end_node_id = _map_guide_node(template.end_node_id, installed.control_points[-1])
        installed.carrier_id = _map_guide_carrier(
            template.carrier_id,
            installed.primitive_type,
            installed.control_points[0],
            -installed.endpoint_tangent(0),
        )
        context_net.carriers[installed.carrier_id].member_curve_ids.append(installed.curve_id)
        context_net.curves[installed.curve_id] = installed

    context_net.coaxial_families = copy.deepcopy(guides.coaxial_families)
    context_net.planar_patches = copy.deepcopy(guides.planar_patches)
    context_net.sync_endpoints_from_nodes()
    context_net.rebuild_node_incidence()
    return {
        "installed_guides": len(canon_guides),
        "observation_deformed_guides": n_deformed,
        "scaffold_retained_guides": n_retained,
    }
