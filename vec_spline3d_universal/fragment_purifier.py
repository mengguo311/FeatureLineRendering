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
from itertools import count
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from .balanced_shape_fit import fit_balanced_shape, _within_observed_tube, _interpolate
from .canonical_contract import (
    ARCHITECTURAL_APERTURE, COAXIAL_REVOLUTION_RIM, is_certified_structural_anchor,
    remap_members, subtype, validate_canonical_integrity,
)
from .canonical_detail_evidence import CanonicalDetailEvidence
from .canonical_detail_preservation import _restrict_curve, _sample_curve, _runs, _CurveCoverage, _endpoint
from .canonical_soft_refinement import _unit
from .schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
    clamped_uniform_knots,
)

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
        c for c in guides.curves.values() if c.role in ("CANONICAL_RECTANGLE_EDGE", "CANONICAL_FRAME_EDGE", "CANONICAL_ARCH")
        and subtype(c) in ("", ARCHITECTURAL_APERTURE) and len(c.control_points) >= 2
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
            np.asarray(pl["axis_v"], dtype=np.float64), pl,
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
        if len(comp) < 4 or any(len(by_node.get(n, ())) != 2 for i in comp
                                for n in (guides.curves[i].start_node_id, guides.curves[i].end_node_id)):
            continue

        pts_comp = np.concatenate([guides.curves[k].control_points for k in comp], axis=0)
        # Match best planar patch
        best_pl = None
        best_w_std = 1e9
        for n_w, e_u, e_v, patch in patches:
            if "member_curve_ids" in patch and not set(comp).issubset(patch["member_curve_ids"]):
                continue
            w_vals = pts_comp @ n_w
            w_std = float(np.std(w_vals))
            if w_std < best_w_std:
                best_w_std = w_std
                best_pl = (n_w, e_u, e_v, float(np.median(w_vals)), patch)
        if best_pl is None or best_w_std > 4.0 * p_med:
            continue

        n_w, e_u, e_v, w_med, patch = best_pl
        us = pts_comp @ e_u
        vs = pts_comp @ e_v
        u0, u1 = float(np.min(us)), float(np.max(us))
        v0, v1 = float(np.min(vs)), float(np.max(vs))
        if any(not subtype(guides.curves[i]) for i in comp):
            verified = patch.get("is_vertical_wall") and patch.get("window_fit_records")
            # Pre-metadata packages stored only plane axes. Recover a legacy
            # window record only from a complete, coplanar spanning sash.
            if "window_fit_records" not in patch and "is_vertical_wall" not in patch:
                for bar in guides.curves.values():
                    if bar.role != "CANONICAL_WINDOW_MUNTIN" or subtype(bar):
                        continue
                    ends = bar.control_points[[0, -1]]
                    if np.max(abs(ends @ n_w - w_med)) > p_med:
                        continue
                    x, y = ends @ e_u, ends @ e_v
                    if ((np.all((u0 < x) & (x < u1)) and np.max(abs(np.sort(y) - [v0, v1])) <= p_med)
                            or (np.all((v0 < y) & (y < v1)) and np.max(abs(np.sort(x) - [u0, u1])) <= p_med)):
                        verified = True
                        break
            if not verified:
                continue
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
                member_ids = [int(k) for k in fam.get("member_curve_ids", ())]
                if any(i not in guides.curves for i in member_ids):
                    continue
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
            fam_curves = [guides.curves[k] for k in member_ids
                          if guides.curves[k].role == "CANONICAL_COAXIAL_ARC"
                          and subtype(guides.curves[k]) in ("", COAXIAL_REVOLUTION_RIM)]
            if (len(fam_curves) < 2 or len(fam_curves) != len(member_ids)
                    or (isinstance(fam, dict) and fam.get("num_coaxial_rings", 2) < 2)
                    or np.ptp([np.mean(c.control_points @ axis) for c in fam_curves]) < p_med):
                continue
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
    if not apertures or is_certified_structural_anchor(prof):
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
    if not shells or is_certified_structural_anchor(prof):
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
            if is_certified_structural_anchor(c1) or c1.role != c2.role:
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
    observation_only: bool = False,
    band_radius_px: float = 2.1,
    tube_radius_p: float = 2.25,
    min_unclaimed_p: float = 4.6,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Apply 3-Pillar Global Fragment & Redundancy Purification to `net_in`."""
    net = copy.deepcopy(net_in)
    before_count = len(net.curves)
    if before_count == 0:
        net.coaxial_families = remap_members(net.coaxial_families, {})
        net.planar_patches = remap_members(net.planar_patches, {})
        return net, {"before_curves": 0, "after_curves": 0}

    profiles = _profile_all_curves(net, evidence, p_med)
    apertures = [] if observation_only else _extract_planar_apertures_from_guides(guides, p_med)
    shells = [] if observation_only else _extract_revolution_shells_from_guides(guides, p_med)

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

        if is_certified_structural_anchor(prof):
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
        canon_mult = 2.4 if is_certified_structural_anchor(pr) else 1.0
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
        if is_certified_structural_anchor(prof) or prof.cole_category == "EXTERIOR_SILHOUETTE" or c.role == "BRIDGE":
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
    fused_pairs = 0 if observation_only else _fuse_post_purification_collinear_lines(net, p_med)

    # Prune orphaned nodes with degree == 0
    net.rebuild_node_incidence()
    for nid in [k for k, nd in net.nodes.items() if len(nd.incident) == 0]:
        del net.nodes[nid]

    if not observation_only:
        _stitch_context(net, p_med)
    surviving = {i: [i] for i in net.curves}
    net.coaxial_families = remap_members(net.coaxial_families, surviving)
    net.planar_patches = remap_members(net.planar_patches, surviving)
    after_count = len(net.curves)
    stats = {
        "stale_family_ids": validate_canonical_integrity(net)["stale_family_ids"],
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


@dataclass
class _ObservationRun:
    guide: ParametricCurvePrimitive
    reference: np.ndarray
    observed: np.ndarray
    weights: np.ndarray
    donors: np.ndarray
    guide_nodes: tuple[int, int]
    interval: tuple[float, float]


def _image_observations(evidence, xyz, tangent, lateral, p, wall_spans):
    """Estimate transverse edge location from calibrated tangent distance fields."""
    offsets = np.array([-.55, -.275, 0., .275, .55])
    samples = xyz[:, None] + p * offsets[None, :, None] * lateral[:, None]
    flat = samples.reshape(-1, 3)
    directions = np.broadcast_to(tangent[:, None], samples.shape).reshape(-1, 3)
    ev = evidence.evaluator
    q = ev.query_points(flat, p, directions, return_tangent_mask=True)
    valid = evidence.independent_support(flat, q["tangent_mask"], minimum_views=2)
    visible = (q["hull_viol_rate"] <= .055) & (q["free_space_viol"] <= max(1, .1*ev.num_depth_views))
    votes = np.where(valid & visible, q["tang_edge_support_cnt"], 0).reshape(samples.shape[:2])
    cost = q["tang_edge_cost_mean"].reshape(votes.shape)
    # A corner or sash crossing may switch the measured 2D tangent.
    # Require two independent visible edge witnesses even there, and
    # limit this exception to a short neighborhood of a clean wall run.
    if wall_spans:
        crossing = np.zeros(len(xyz), bool)
        for span in wall_spans:
            strong = votes[span].max(axis=1) >= 2
            if strong.mean() >= .65:
                crossing[span] = maximum_filter1d(strong, 13) & ~strong
        at = np.flatnonzero(np.repeat(crossing, len(offsets)) & visible)
        if len(at):
            ok = evidence.independent_support(flat[at], q["edge_mask"][:, at], minimum_views=2)
            at = at[ok]
            votes.flat[at] = q["edge_support_cnt"][at]
            cost.flat[at] = q["edge_cost_mean"][at]
    mass = votes * np.exp(-3.*(cost-cost.min(axis=1, keepdims=True)))
    shift = (mass @ offsets) / np.maximum(mass.sum(1), 1.e-12)
    return xyz + p*shift[:, None]*lateral, votes.max(axis=1)


def _wall_depth_observations(proofs, xyz, tangent, lateral, p):
    """Test a one-pixel cross section at missed stations on a supported wall.

    Prefer actual RGB-D contact. At a shallow reveal the front plane can
    fail free-space checks even though an adjacent depth is well observed.
    Select one measured candidate, never extrapolate along the guide.
    """
    offsets = np.arange(-1., 1.01, .25)
    grid = np.array([(a, b) for a in offsets for b in offsets if a*a+b*b <= 1.])
    normal = np.cross(tangent, lateral)
    points = xyz[:, None] + p*(grid[None, :, 0:1]*lateral[:, None] + grid[None, :, 1:2]*normal[:, None])
    flat = points.reshape(-1, 3)
    directions = np.repeat(tangent, len(grid), axis=0)
    score = np.full(len(flat), np.inf)
    for evidence in proofs:
        ev = evidence.evaluator
        depth = evidence.query(flat, directions)
        q = ev.query_points(flat, p, directions, return_tangent_mask=True)
        image = evidence.independent_support(flat, q["tangent_mask"], minimum_views=2)
        image &= (q["hull_viol_rate"] <= .055) & (q["free_space_viol"] <= max(1, .1*ev.num_depth_views))
        cost = np.where(depth.independent_views >= 2, 0., np.where(image, .25, np.inf))
        score = np.minimum(score, cost + .1*q["tang_edge_cost_mean"])
    score = score.reshape(points.shape[:2]) + np.linalg.norm(grid, axis=1)
    return points[np.arange(len(xyz)), score.argmin(1)], np.isfinite(score.min(1))


def _match_observations(templates, source, proofs, p):
    """Associate dense ordered stations with finite tangent-compatible donor samples."""
    frames = [c.evaluate_darboux_frame(max(7, int(np.ceil(c.arc_length() / (.5*p))) + 1))
              for c in templates]
    xyz, tangent, lateral = [np.concatenate([f[i] for f in frames]) for i in (1, 2, 3)]
    tree = cKDTree(xyz)
    seed_ids = {i for c in templates for i in c.metadata.get("ring_seed_ids", ())}
    samples = []
    for cid, c in sorted(source.curves.items()):
        if is_certified_structural_anchor(c) or c.role == "BRIDGE":
            continue
        _, pts, ts = _sample_curve(c, p)
        near = tree.query(pts, distance_upper_bound=(14 if cid in seed_ids else 5)*p)[0] < np.inf
        if not near.any():
            continue
        normals = c.evaluate_darboux_frame(len(pts))[-1]
        samples.append((pts[near], ts[near], normals[near], np.full(near.sum(), cid, int)))
    if not samples:
        return [], None
    pts, ts, normals, ids = [np.concatenate(a) for a in zip(*samples)]
    distance, idx = cKDTree(pts).query(xyz, k=min(16, len(pts)))
    if idx.ndim == 1:
        distance, idx = distance[:, None], idx[:, None]
    axial = np.einsum("ijk,ik->ij", pts[idx] - xyz[:, None], tangent)
    aligned = np.abs(np.einsum("ijk,ik->ij", ts[idx], tangent)) >= .91
    score = distance + .6*abs(axial) + 6*p*(~aligned | (abs(axial) > .45*p))
    choice = score.argmin(axis=1)
    row = np.arange(len(xyz))
    donor = idx[row, choice]
    matched = score[row, choice] <= 2.25*p
    # The radial profile of a revolution shell can be displaced from
    # the measured rim. Reassociate only with original members of this
    # height cluster at the same azimuth, never with a neighboring ring.
    start = 0
    for c, f in zip(templates, frames):
        at = np.arange(start, start+len(f[0]))
        start += len(at)
        seeds = c.metadata.get("ring_seed_ids")
        if not seeds:
            continue
        candidates = np.flatnonzero(np.isin(ids, seeds))
        if not len(candidates):
            continue
        at = at[~matched[at]]
        dist, k = cKDTree(pts[candidates]).query(xyz[at], k=list(range(1, min(len(candidates), 48)+1)))
        k = candidates[k]
        along = np.einsum("ijk,ik->ij", pts[k]-xyz[at,None], tangent[at])
        agreement = abs(np.einsum("ijk,ik->ij", ts[k], tangent[at]))
        ok = (abs(along) <= .42*p) & (agreement >= .90) & (dist <= 14*p)
        best = np.argmin(np.where(ok, dist + abs(along), np.inf), axis=1)
        found = ok.any(1)
        donor[at[found]] = k[found, best[found]]
        matched[at[found]] = True
    # Transfer the nearby sample to its cross section, without extending a
    # donor beyond the sampling footprint of its finite endpoints.
    path = pts[donor] - np.sum((pts[donor]-xyz)*tangent, axis=1, keepdims=True)*tangent
    weight = np.ones(len(xyz))
    supported = matched.copy()
    if proofs:
        votes = np.maximum.reduce([e.query(path, tangent).independent_views for e in proofs])
        for evidence in proofs:
            if isinstance(evidence, CanonicalDetailEvidence):
                q = evidence.evaluator.query_points(path, p, ts[donor], return_tangent_mask=True)
                good = evidence.independent_support(path, q["tangent_mask"], minimum_views=2)
                good &= (q["hull_viol_rate"] <= .055) & (q["free_space_viol"] <= 1)
                votes = np.maximum(votes, np.where(good, q["tang_edge_support_cnt"], 0))
        supported &= votes >= 2
        weight = votes.astype(float)
        wall = np.concatenate([np.full(len(f[0]), subtype(c) == ARCHITECTURAL_APERTURE)
                               for c, f in zip(templates, frames)])
        # An image-only continuation is permitted only on verified aperture
        # sides. Other roles must stay alongside a finite aligned donor.
        limits = np.cumsum([0] + [len(f[0]) for f in frames])
        wall_spans = [slice(a, b) for a, b in zip(limits, limits[1:]) if wall[a]]
        eligible = wall | (score[row, choice] <= 4.2*p)
        for evidence in proofs:
            if not isinstance(evidence, CanonicalDetailEvidence):
                continue
            image, strength = _image_observations(evidence, xyz, tangent, lateral, p, wall_spans)
            take = eligible & (strength >= 2) & (
                ~supported | (np.linalg.norm(path-xyz, axis=1) > .52*p))
            path[take] = image[take]
            weight[take] = strength[take]
            supported[take] = True

        measured = [e for e in proofs if isinstance(e, CanonicalDetailEvidence)]
        if wall_spans and measured:
            missed = np.zeros(len(xyz), bool)
            for span in wall_spans:
                if supported[span].mean() >= .65:
                    missed[span] = ~supported[span]
            at = np.flatnonzero(missed)
            if len(at):
                points, valid = _wall_depth_observations(measured, xyz[at], tangent[at], lateral[at], p)
                path[at[valid]] = points[valid]
                weight[at[valid]] = 2.
                supported[at[valid]] = True

    # Local proposals may only follow their own finite, RGB-D witnessed donors.
    start = 0
    for c, frame in zip(templates, frames):
        sl = slice(start, start+len(frame[0]))
        start = sl.stop
        if "proposal_sources" in c.metadata:
            supported[sl] &= matched[sl] & np.isin(ids[donor[sl]], c.metadata["proposal_sources"])
    local = np.concatenate([np.full(len(f[0]), "proposal_sources" in c.metadata)
                            for c, f in zip(templates, frames)])
    at = np.flatnonzero(local & supported)
    if len(at):
        if not proofs:
            supported[at] = False
        else:
            supported[at] &= proofs[0].query(path[at], tangent[at]).independent_views >= 2

    runs = []
    start = 0
    for c, (u, reference, _, _, _) in zip(templates, frames):
        sl = slice(start, start + len(u))
        start = sl.stop
        delta = np.diff(path[sl] - reference, axis=0)
        linked = np.linalg.norm(delta, axis=1) <= 1.1*p
        for indices in _runs(supported[sl], linked):
            if len(indices) < 5:
                continue
            a, b = indices[0], indices[-1]
            nodes = (c.start_node_id if a == 0 else -1, c.end_node_id if b == len(u)-1 else -1)
            runs.append(_ObservationRun(c, reference[indices], path[sl][indices], weight[sl][indices],
                                        donor[sl][indices], nodes, (float(u[a]), float(u[b]))))
    return runs, (ids, normals, set(map(int, ids[donor[matched]])))


def _apply_donor_ribbon(curve, run, source, samples, u):
    ids, normals, _ = samples
    donors = ids[run.donors]
    curves = [source.curves[i] for i in donors]
    curve.width_px = float(np.median([c.width_px for c in curves]))
    curve.opacity = float(np.median([c.opacity for c in curves]))
    curve.source_parent_ids = sorted(set(map(int, donors)))
    curve.supporting_views = sorted({v for c in curves for v in c.supporting_views})
    local = normals[run.donors].copy()
    flips = np.sum(local[1:]*local[:-1], axis=1) < 0
    local[1:] *= np.cumprod(np.where(flips, -1., 1.))[:, None]
    # Smooth the local normal field around each Greville abscissa.
    g = np.array([np.mean(curve.knots[i+1:i+4]) for i in range(len(curve.control_points))])
    kernel = np.exp(-.5*((g[:, None]-u)*len(g))**2)
    if curve.ribbon is None:
        curve.ribbon = RibbonGeometry("DIHEDRAL_CREASE", local)
    curve.ribbon.control_normals = _unit(kernel @ local)
    curve.ribbon.half_width_px = curve.width_px
    curve.metadata.pop("ring_seed_ids", None)
    curve.metadata.update(canonical_guide_id=int(run.guide.curve_id),
                          canonical_source_curve_ids=curve.source_parent_ids,
                          canonical_guide_interval=list(run.interval))


def _prepare_host_split(host, station, point, evidence, p):
    """Solve a minimum-change interior pin and certify both exact restrictions.

    The two outer endpoints are fixed variables. A branch fit must also pass
    before the caller can commit this proposed edit.
    """
    rail = copy.deepcopy(host)
    basis = BSpline(host.knots, np.eye(len(host.control_points)), host.degree)(station)
    hit = basis @ host.control_points
    distance = np.linalg.norm(point-hit)
    if station <= 1.e-8 or station >= 1.-1.e-8:
        if distance <= .64*p:
            return hit, None
        return None
    if distance > .64*p:
        free = basis[1:-1]
        norm_sq = free @ free
        if norm_sq < 1.e-8:
            return None
        shift = (point-hit)*(1.-.60*p/distance)
        rail.control_points[1:-1] += free[:, None]*shift/norm_sq
        hit = basis @ rail.control_points
    u, observed = evidence
    parts = []
    for a, b in ((0., station), (station, 1.)):
        child = _restrict_curve(rail, a, b)
        at = np.r_[a, u[(u > a) & (u < b)], b]
        path = _interpolate(at, u, observed)
        v = (at-a)/(b-a)
        metrics = {}
        if not _within_observed_tube((child.control_points-path[0])/p, child.knots, v,
                                     (path-path[0])/p, 1., pinned=(True, True), metrics=metrics):
            return None
        child.metadata["canonical_fit_metrics"] = metrics
        lo, hi = rail.metadata["canonical_guide_interval"]
        child.metadata["canonical_guide_interval"] = [lo+a*(hi-lo), lo+b*(hi-lo)]
        parts.append((child, (v, path)))
    return hit, parts


def _host_contact(point, branch, hosts, observations, p):
    """Find a feasible shared node within the transverse contact radius."""
    best = None
    for host in hosts.values():
        cp = host.control_points
        if np.any(point < cp.min(0)-1.5*p) or np.any(point > cp.max(0)+1.5*p):
            continue
        curve = BSpline(host.knots, cp, host.degree)
        grid = np.linspace(0., 1., max(8, len(cp)*2))
        u = grid[np.argmin(np.linalg.norm(curve(grid)-point, axis=1))]
        for _ in range(5):
            t = curve(u, 1)
            u = float(np.clip(u + (point-curve(u)) @ t / max(t @ t, 1.e-20), 0., 1.))
        distance = np.linalg.norm(curve(u)-point)
        if distance > 1.5*p or abs(_unit(curve(u, 1)) @ branch) > .55:
            continue
        if best is None or distance < best[0]:
            split = _prepare_host_split(host, u, point, observations[host.curve_id], p)
            if split is not None:
                hit, parts = split
                best = distance, host, u, parts, hit
    return best


def _restore_uncovered_donors(net, source, donor_ids, p, curve_ids, node_ids, carrier_ids):
    """Undo provisional retirement where a guide has no certified replacement."""
    coverage = _CurveCoverage([c for c in net.curves.values() if is_certified_structural_anchor(c)], p)
    restored = {}
    total = 0
    for i in sorted(donor_ids):
        original = source.curves[i]
        u, x, t = _sample_curve(original, p)
        missing = ~coverage.fixed_coverage(x, t)
        for group in _runs(missing, np.ones(len(x)-1, bool)):
            if not len(group):
                continue
            lo = float(u[max(0, group[0]-1)])
            hi = float(u[min(len(x)-1, group[-1]+1)])
            c = _restrict_curve(original, lo, hi)
            c.curve_id = next(curve_ids)
            c.metadata["preserved_source_interval"] = [int(i), lo, hi]
            c.start_node_id = _endpoint(net, source, original, 0, lo, c.control_points[0], restored, node_ids)
            c.end_node_id = _endpoint(net, source, original, 1, hi, c.control_points[-1], restored, node_ids)
            carrier = source.carriers.get(c.carrier_id)
            if carrier is not None:
                c.carrier_id = next(carrier_ids)
                copy_carrier = copy.deepcopy(carrier)
                copy_carrier.carrier_id = c.carrier_id
                copy_carrier.is_closed_loop = False
                copy_carrier.member_curve_ids = [c.curve_id]
                net.carriers[c.carrier_id] = copy_carrier
            else:
                c.carrier_id = -1
            net.curves[c.curve_id] = c
            total += 1
    return total


def _stitch_context(net, p):
    """Attach compatible free context tips without moving any certified point."""
    net.rebuild_node_incidence()
    anchors = [n for n in net.nodes.values()
               if any(is_certified_structural_anchor(net.curves[i]) for i, _ in n.incident)]
    if not anchors:
        return
    tree = cKDTree([n.position for n in anchors])
    for node in list(net.nodes.values()):
        if node.degree != 1:
            continue
        i, end = node.incident[0]
        c = net.curves[i]
        if is_certified_structural_anchor(c) or "preserved_source_interval" in c.metadata:
            continue
        dist, k = tree.query(node.position, distance_upper_bound=1.6*p)
        if not np.isfinite(dist):
            continue
        target = anchors[k]
        if target.node_id in (c.start_node_id, c.end_node_id):
            continue
        # A short control polygon edge must not reverse or collapse.
        inner = c.control_points[1 if end == 0 else -2]
        old, new = node.position-inner, target.position-inner
        if np.linalg.norm(new) < .6*np.linalg.norm(old) or _unit(old) @ _unit(new) < .94:
            continue
        if end:
            c.end_node_id = target.node_id
        else:
            c.start_node_id = target.node_id
        c.control_points[-end] = target.position
    net.rebuild_node_incidence()
    for node in anchors:
        if node.degree == 3:
            node.kind = "JUNCTION_T"
        elif node.degree >= 4:
            node.kind = "JUNCTION_MULTI"
        elif node.degree == 2 and node.kind != "SMOOTH_CONTINUATION":
            node.kind = "CORNER"
        elif node.degree == 1:
            node.kind = "ENDPOINT"


def _install_observation_fitted_guides(
    context_net: CurveNetwork3D,
    guides: CurveNetwork3D,
    evidence: CanonicalDetailEvidence | None,
    p_med: float,
    *,
    source_net_for_lanes: CurveNetwork3D | None = None,
    geometry_evidence: CanonicalDetailEvidence | None = None,
) -> dict[str, int]:
    """Commit only supported, certified runs. Never substitute the original template."""
    source = source_net_for_lanes if source_net_for_lanes is not None else context_net
    templates = [c for _, c in sorted(guides.curves.items()) if is_certified_structural_anchor(c)]
    proofs = [e for e in (evidence, geometry_evidence) if e is not None]
    runs, samples = _match_observations(templates, source, proofs, p_med) if templates else ([], None)
    net = context_net
    curve_ids = count(max(net.curves, default=-1)+1)
    node_ids = count(max(net.nodes, default=-1)+1)
    carrier_ids = count(max(net.carriers, default=-1)+1)
    net.rebuild_node_incidence()
    existing_curves = set(net.curves)
    existing = list(net.nodes)
    tree = cKDTree([net.nodes[n].position for n in existing]) if existing else None
    mapped_nodes, carriers, old_to_new = {}, {}, {}
    hosts, observations = {}, {}
    rejected = 0

    def new_node(point, kind):
        nid = next(node_ids)
        net.nodes[nid] = JunctionNode(nid, point.copy(), kind=kind)
        return nid

    def insert(c):
        c.curve_id = next(curve_ids)
        net.curves[c.curve_id] = c
        net.carriers[c.carrier_id].member_curve_ids.append(c.curve_id)
        old_to_new.setdefault(c.metadata["canonical_guide_id"], []).append(c.curve_id)

    def split_host(host, u, parts, point):
        if parts is None:
            return host.start_node_id if u < .5 else host.end_node_id
        nid = new_node(point, "JUNCTION_T")
        (left, left_obs), (right, right_obs) = parts
        left.end_node_id = right.start_node_id = nid
        net.curves[host.curve_id] = left
        insert(right)
        for child, data in ((left, left_obs), (right, right_obs)):
            hosts[child.curve_id] = child
            observations[child.curve_id] = data
        return nid

    bars = {"CANONICAL_WINDOW_MUNTIN", "CANONICAL_MUNTIN"}
    rails = {"CANONICAL_RECTANGLE_EDGE", "CANONICAL_FRAME_EDGE", "CANONICAL_BEAM_RAIL"}
    for run in sorted(runs, key=lambda r: r.guide.role in bars):
        template, obs = run.guide, run.observed
        u = np.linspace(0., 1., len(obs))
        pins, contacts, endpoints = [None, None], [None, None], [None, None]
        for e, gn in enumerate(run.guide_nodes):
            point = obs[-e]
            if gn in mapped_nodes:
                endpoints[e] = mapped_nodes[gn]
            elif template.role in bars:
                branch = _unit(obs[1 if e == 0 else -2] - point)
                contacts[e] = _host_contact(point, branch, hosts, observations, p_med)
                if e and contacts[0] and contacts[1] and contacts[0][1] is contacts[1][1]:
                    contacts[e] = None
            if contacts[e] is not None:
                pins[e] = contacts[e][-1]
            elif endpoints[e] is None and tree is not None:
                distance, k = tree.query(point, distance_upper_bound=1.6*p_med)
                if distance <= .62*p_med:
                    endpoints[e] = existing[k]
            if endpoints[e] is not None:
                pins[e] = net.nodes[endpoints[e]].position
            elif pins[e] is None and gn in guides.nodes and guides.nodes[gn].degree >= 2:
                corner = guides.nodes[gn].position
                if np.linalg.norm(corner-point) <= .62*p_med:
                    pins[e] = corner

        metrics = {}
        deviation = (obs-run.reference)/p_med
        pull = 1. / (1. + 4.*np.linalg.norm(deviation, axis=1)**2)
        fitted = fit_balanced_shape(obs, run.reference, scale=p_med, stations=u,
                                    obs_weights=run.weights, prior_weights=pull,
                                    pin_start=pins[0], pin_end=pins[1], metrics=metrics)
        if fitted is None:
            rejected += 1
            continue
        c = copy.deepcopy(template)
        c.primitive_type = "CUBIC_BSPLINE_3D"
        c.control_points, c.knots, c.degree = fitted
        c.canonical_fit_mode = "observation_fitted"
        c.metadata["canonical_fit_metrics"] = metrics
        _apply_donor_ribbon(c, run, source, samples, u)
        for e, gn in enumerate(run.guide_nodes):
            if contacts[e] is not None:
                endpoints[e] = split_host(*contacts[e][1:])
            if endpoints[e] is None:
                endpoints[e] = new_node(c.control_points[-e], "ENDPOINT")
            if gn >= 0:
                mapped_nodes[gn] = endpoints[e]
        c.start_node_id, c.end_node_id = endpoints
        if template.carrier_id not in carriers or template.carrier_id < 0:
            kid = next(carrier_ids)
            carriers[template.carrier_id] = kid
            if template.carrier_id in guides.carriers:
                carrier = copy.deepcopy(guides.carriers[template.carrier_id])
                carrier.carrier_id, carrier.member_curve_ids = kid, []
                carrier.is_closed_loop = False
            else:
                carrier = GeometricCarrierSpec(kid, c.primitive_type, c.control_points[0], -c.endpoint_tangent(0))
            net.carriers[kid] = carrier
        c.carrier_id = carriers[template.carrier_id]
        insert(c)
        if c.role in rails or c.role in bars or c.role == "CANONICAL_ARCH":
            hosts[c.curve_id] = c
            observations[c.curve_id] = u, obs

    # Commit coupled local structures only if every independent member
    # has at least one fitted interval. Original source tracks remain live.
    groups = {}
    for template in templates:
        if template.metadata.get("proposal_family") in ("frames_rects_boxes", "beams_rails", "coaxial_stacks"):
            groups.setdefault(template.metadata["canonical_family_id"], []).append(template.curve_id)
    incomplete = 0
    for group in groups.values():
        if all(old_to_new.get(i) for i in group):
            continue
        incomplete += 1
        for i in group:
            for cid in old_to_new.pop(i, ()):
                c = net.curves.pop(cid)
                carrier = net.carriers[c.carrier_id]
                carrier.member_curve_ids.remove(cid)
                if not carrier.member_curve_ids:
                    del net.carriers[c.carrier_id]
    if incomplete:
        net.rebuild_node_incidence()
        for i in set(net.nodes).difference(existing):
            if not net.nodes[i].incident:
                del net.nodes[i]

    net.coaxial_families = remap_members(guides.coaxial_families, old_to_new)
    for family in net.coaxial_families:
        if isinstance(family, dict) and "member_curve_ids" in family:
            family["num_coaxial_rings"] = len({net.curves[i].carrier_id for i in family["member_curve_ids"]})
    net.planar_patches = remap_members(guides.planar_patches, old_to_new)
    preserved = 0
    if samples is not None and source is not net:
        retired = samples[2].difference(guides.curves, existing_curves)
        preserved = _restore_uncovered_donors(net, source, retired, p_med, curve_ids, node_ids, carrier_ids)
    _stitch_context(net, p_med)
    installed = sum(map(len, old_to_new.values()))
    return {"source_intervals_preserved": preserved, "installed_guides": installed, "observation_deformed_guides": installed,
            "scaffold_retained_guides": 0, "rejected_runs": rejected, "candidate_runs": len(runs),
            "incomplete_structures": incomplete, "proposed_guides": len(templates), "guides_with_support": len(old_to_new)}


def purify_observed_stage6(net_in, bundle, evaluator, *, detail_evaluator=None):
    """Purify an annotated base network before Cole grading, without creating guides."""
    from .cole_line_taxonomy import _validate_training_only_views
    from .observed_track_refinement import refine_observation_tracks

    if bundle.eval_views or not bundle.train_views:
        raise ValueError("Stage 6 requires a training-only bundle")
    cameras = {v.view_name: v for v in bundle.train_views}
    if len(cameras) != len(bundle.train_views):
        raise ValueError("Duplicate training camera")
    if detail_evaluator is None:
        detail_evaluator = evaluator
    for ev in (evaluator, detail_evaluator):
        _validate_training_only_views(bundle, ev)
        if not ev.views or len({v.view_name for v in ev.views}) != len(ev.views):
            raise ValueError("Expected unique training observations")
        for view in ev.views:
            original = cameras[view.view_name]
            if not np.array_equal(original.w2c, view.w2c) or any(
                    getattr(view, k) != getattr(original, k) for k in ("width", "height", "fx", "fy", "cx", "cy")):
                raise ValueError("Mismatched training calibration")
    if any(is_certified_structural_anchor(c) for c in net_in.curves.values()):
        raise ValueError("Expected the pre-canonical base network")
    p = bundle.median_pixel_scale
    evidence = CanonicalDetailEvidence(detail_evaluator, pixel_scale=p)
    net = copy.deepcopy(net_in)
    tracks = refine_observation_tracks(net, evidence, p, allow_partial=True, observation_only=True)
    result, purification = purify_fragmented_curve_network(net, evidence, p, observation_only=True)
    stats = dict(before_curves=len(net_in.curves), after_curves=len(result.curves),
                 guide_installation={"installed_guides": 0}, track_refinement=tracks,
                 purification=purification, train_views=list(cameras), eval_camera_count=0)
    result.metadata["observed_stage6"] = stats
    return result, stats


def grade_observed_stage6(net, bundle, evaluator, *, detail_evaluator):
    """Recompute ribbons, visibility and Cole grades on the purified network."""
    from .cole_line_taxonomy import _validate_training_only_views, classify_cole_line_categories, summarize_cole_grades
    from .g1_boundary_optimizer import optimize_g1_outer_boundaries
    from .g2_wireframe_optimizer import optimize_g2_structural_wireframe
    from .g3_sculptural_optimizer import optimize_g3_sculptural_curves
    from .g4_g5_detail_optimizer import optimize_g4_g5_detail_tiers
    from .horizon_decoupling import decouple_static_vs_horizon_curves
    from .ribbon_geometry import SurfaceRibbonEstimator

    if bundle.eval_views:
        raise ValueError("Cole grading requires training views only")
    for ev in (evaluator, detail_evaluator):
        _validate_training_only_views(bundle, ev)
    device = evaluator.device
    SurfaceRibbonEstimator(bundle=bundle, evaluator=evaluator, device=device).annotate_network_ribbons(net)
    decouple_static_vs_horizon_curves(net, bundle, evaluator, device)
    stats = classify_cole_line_categories(net, bundle, evaluator, device, detail_evaluator=detail_evaluator)
    stats["g1_boundary_optimization"] = optimize_g1_outer_boundaries(net, bundle, evaluator, device)
    for key, optimize in (("g2_wireframe", optimize_g2_structural_wireframe),
                          ("g3_sculptural", optimize_g3_sculptural_curves),
                          ("g4_g5_detail", optimize_g4_g5_detail_tiers)):
        stats[key + "_optimization"] = optimize(net, bundle, evaluator, device, detail_evaluator=detail_evaluator)
    stats.update(summarize_cole_grades(net))
    net.metadata["cole_line_taxonomy"] = stats
    return net
