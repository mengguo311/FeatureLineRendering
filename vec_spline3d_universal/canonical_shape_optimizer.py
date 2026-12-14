"""Stage 6: Universal Canonical 3D Scaffold-Guided Actual-Segment Fitting (v4).

Two-stage canonical geometric optimization using strictly universal, dimensionless multi-view
native CUDA RaDe-GS equations (zero scene-specific branches, zero test-view access):
  Stage A — Accurate 3D Geometric Scaffold Discovery:
    1. Surfaces of Revolution (`COAXIAL_RING_FAMILY_3D` / `CIRCLE_3D`):
       Discovers coaxial revolution axis `(p0, a_hat)` and normal-filtered physical surface radius
       profile `R_surf(h)` verified by azimuthal coverage (`>= 250 deg`), shell tightness, and the
       Plücker surface-normal condition `median(|n_surf . (a_hat x e_rad)|) <= 0.30`.
    2. Planar Orthogonal & Architectural Window Frameworks (`PLANAR_ORTHO_3D` / `RECTANGLE_3D`):
       Discovers camera-up-oriented planar frames `(e_u, e_v, n_w)` and façade-deduplicated 3D window
       scaffolds `B_k = (u0, u1, v0, v1, w)` per wall depth slab (`tol = 18p`) with *GlobFit* row/column
       coupling and half-edge continuity verification.

  Stage B — Scaffold-Guided Actual-Segment Fitting (NOT blind template stamping!):
    1. On Revolution Scaffolds:
       Seeds coaxial carriers ONLY at axial heights populated by actual observed azimuthal groove/rim
       segments (`|t . a_hat| <= 0.42`), refines `(h*, r*)` on GPU, fits exact coaxial `ARC_3D`s over
       the genuinely observed & multi-view-corroborated angular intervals (closing to `360 deg` only when
       corroborated around the circumference), preserves meridional strokes, and retires oblique shell scratches.
    2. On Planar & Window Scaffolds:
       - Preserves ALL exterior wall structures (protruding sills, twin narrow slit windows, stepped gables,
         dormers, cornices), snapping & merging their actual `H`/`V` segments onto exact `0°/90°` coplanar rails.
       - Inside each window scaffold `B_k`, retires ONLY non-scaffold clutter (depth-skewed glass reflection rays,
         diagonal spiderwebs, chaotic squiggles), fits actual curved segmental arch lintels as coplanar `ARC_3D`s,
         fits & endpoint-snaps actual border jamb/sill/lintel segments onto exact `0°/90°` frame rails (rescuing a
         missing side only when multi-view 2D edges corroborate a straight edge), and fits ONLY actual observed
         interior sash transoms/mullions (`T`, `+`, or multi-pane) onto orthogonal rails.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from .canonical_contract import (
    ARCHITECTURAL_APERTURE, COAXIAL_REVOLUTION_RIM, PLANAR_FRAME, STANDALONE_CIRCLE_ARC,
    is_certified_structural_anchor, validate_canonical_integrity,
)
from .multimodal_data import MultiModalSceneBundle
from .schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
    circular_arc_geometry_from_3pt,
    clamped_uniform_knots,
    fit_circular_arc_to_polyline,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


def _orthonormal_plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(n, up))) > 0.92:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e1 = np.cross(up, n)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(n, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    return e1, e2, n


def _make_arc_primitive(
    curve_id: int,
    carrier_id: int,
    start_node_id: int,
    end_node_id: int,
    center: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    axis_up: np.ndarray,
    radius: float,
    th0: float,
    th1: float,
    pixel_scale: float,
    cole_category: str,
    cole_salience: float,
    coaxial_family_id: int = -1,
    axial_crest_normal: bool = False,
    width_px: float = 0.26,
    opacity: float = 0.36,
) -> ParametricCurvePrimitive:
    kind = COAXIAL_REVOLUTION_RIM if coaxial_family_id >= 0 else STANDALONE_CIRCLE_ARC
    thm = 0.5 * (th0 + th1)
    r0 = math.cos(th0) * e1 + math.sin(th0) * e2
    rm = math.cos(thm) * e1 + math.sin(thm) * e2
    r1 = math.cos(th1) * e1 + math.sin(th1) * e2
    pts_ctrl = np.stack([center + radius * r0, center + radius * rm, center + radius * r1], axis=0)
    if axial_crest_normal:
        au = axis_up / max(float(np.linalg.norm(axis_up)), 1e-12)
        n_out = np.vstack([au, au, au])
    else:
        n_out = np.stack([r0, rm, r1], axis=0)

    edge_cls = (
        "SILHOUETTE_CONTOUR"
        if cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR")
        else ("DIHEDRAL_CREASE" if cole_category == "SHARP_CREASE" else "SURFACE_STRIPE")
    )
    rib = RibbonGeometry(
        edge_class=edge_cls,
        control_normals=n_out,
        half_width_px=width_px,
        thickness_px=0.25,
        coaxial_family_id=coaxial_family_id,
        view_mode="STATIC_FEATURE",
        cole_category=cole_category,
        cole_salience=cole_salience,
    )
    return ParametricCurvePrimitive(
        curve_id=curve_id,
        primitive_type="ARC_3D",
        control_points=pts_ctrl,
        knots=clamped_uniform_knots(3, 2),
        degree=2,
        start_node_id=start_node_id,
        end_node_id=end_node_id,
        carrier_id=carrier_id,
        pixel_scale=pixel_scale,
        width_px=width_px,
        opacity=opacity,
        canonical_subtype=kind,
        metadata={"canonical_subtype": kind, "canonical_family_id": coaxial_family_id},
        role="CANONICAL_COAXIAL_ARC" if coaxial_family_id >= 0 else "CANONICAL_CIRCLE_ARC",
        supporting_views=["canonical_multiview_radegs"],
        confidence=4.0,
        ribbon=rib,
    )


def _make_line_primitive(
    curve_id: int,
    carrier_id: int,
    start_node_id: int,
    end_node_id: int,
    p0: np.ndarray,
    p1: np.ndarray,
    surf_normal: np.ndarray,
    pixel_scale: float,
    cole_category: str,
    cole_salience: float,
    role: str = "CANONICAL_RECTANGLE_EDGE",
    width_px: float = 0.26,
    opacity: float = 0.36,
) -> ParametricCurvePrimitive:
    edge_cls = (
        "SILHOUETTE_CONTOUR"
        if cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR")
        else ("DIHEDRAL_CREASE" if cole_category == "SHARP_CREASE" else "SURFACE_STRIPE")
    )
    n_u = surf_normal / max(float(np.linalg.norm(surf_normal)), 1e-12)
    rib = RibbonGeometry(
        edge_class=edge_cls,
        control_normals=np.vstack([n_u, n_u]),
        half_width_px=width_px,
        thickness_px=0.25,
        view_mode="STATIC_FEATURE",
        cole_category=cole_category,
        cole_salience=cole_salience,
    )
    return ParametricCurvePrimitive(
        curve_id=curve_id,
        primitive_type="LINE_3D",
        control_points=np.vstack([p0, p1]).astype(np.float64),
        knots=clamped_uniform_knots(2, 1),
        degree=1,
        start_node_id=start_node_id,
        end_node_id=end_node_id,
        carrier_id=carrier_id,
        pixel_scale=pixel_scale,
        width_px=width_px,
        opacity=opacity,
        role=role,
        supporting_views=["canonical_multiview_radegs"],
        confidence=4.0,
        ribbon=rib,
    )


def _extract_cyclic_bool_runs(active: np.ndarray) -> list[tuple[int, int]]:
    """Return `(start_bin, len_bins)` for each True run on a cyclic boolean ring of length `N`."""
    n = int(len(active))
    if n == 0 or not np.any(active):
        return []
    if np.all(active):
        return [(0, n)]
    # Rotate start to the first False bin so no True run wraps across index 0
    first_false = int(np.flatnonzero(~active)[0])
    rot = np.roll(active, -first_false)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not rot[i]:
            i += 1
            continue
        j = i
        while j < n and rot[j]:
            j += 1
        runs.append(((first_false + i) % n, j - i))
        i = j
    runs.sort(key=lambda x: x[0])
    return runs


def _bridge_cyclic_bool_gaps(
    active: np.ndarray,
    geom_ok: np.ndarray,
    tc_arr: np.ndarray,
    tr_arr: np.ndarray,
    uncond_max_bins: int = 3,
    corrob_max_bins: int = 12,
    corrob_tc_lim: float = 2.55,
    corrob_tr_min: float = 0.18,
) -> np.ndarray:
    """Bridge short fragmentation gaps & multi-view-corroborated gaps around a cyclic `N`-bin circle."""
    out = active.copy()
    n = int(len(out))
    if not np.any(out) or np.all(out):
        return out
    first_true = int(np.flatnonzero(out)[0])
    rot_out = np.roll(out, -first_true)
    i = 0
    while i < n:
        if rot_out[i]:
            i += 1
            continue
        j = i
        while j < n and not rot_out[j]:
            j += 1
        gap_len = j - i
        gap_bins = (first_true + np.arange(i, j)) % n
        if np.all(geom_ok[gap_bins]):
            if gap_len <= uncond_max_bins:
                out[gap_bins] = True
            elif (
                gap_len <= corrob_max_bins
                and float(np.mean(tc_arr[gap_bins])) <= corrob_tc_lim
                and float(np.mean(tr_arr[gap_bins])) >= corrob_tr_min
            ):
                out[gap_bins] = True
        i = j
    return out


def _optimize_coaxial_revolution_rings(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> dict[str, Any]:
    """Discover 3D revolution scaffolds and fit ACTUAL observed azimuthal groove/rim segments onto coaxial circles."""
    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))
    n_azim = 72
    dtheta_bin = 2.0 * math.pi / float(n_azim)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_azim, endpoint=False)
    cos_th = np.cos(thetas)
    sin_th = np.sin(thetas)

    arc_hyps: list[dict[str, Any]] = []
    for cid, c in sorted(net.curves.items()):
        if c.ribbon is not None and c.ribbon.view_mode == "HORIZON_CONTOUR":
            continue
        arc_l = c.arc_length()
        if arc_l < 15.0 * p_med:
            continue
        if c.primitive_type == "ARC_3D" and len(c.control_points) == 3:
            g = circular_arc_geometry_from_3pt(c.control_points[0], c.control_points[1], c.control_points[2])
            if g["is_collinear"]:
                continue
            rad, sw, ctr, nrm = float(g["radius"]), float(g["sweep_rad"]), g["center"], g["normal"]
        elif c.primitive_type == "CUBIC_BSPLINE_3D" and arc_l >= 22.0 * p_med:
            _, pts_s, _, _ = c.evaluate(24)
            _, err_fit, meta_fit = fit_circular_arc_to_polyline(pts_s, pin_endpoints=False)
            if not meta_fit.get("valid") or err_fit > 1.15 * p_med:
                continue
            rad, sw, ctr, nrm = (
                float(meta_fit["radius"]),
                float(meta_fit["sweep_rad"]),
                meta_fit["center"],
                meta_fit["normal"],
            )
        else:
            continue

        if not (6.0 * p_med <= rad <= 200.0 * p_med and math.degrees(sw) >= 40.0):
            continue
        n_can = nrm.copy()
        for ax_d in (2, 1, 0):
            if abs(n_can[ax_d]) > 1e-4:
                if n_can[ax_d] < 0:
                    n_can = -n_can
                break
        arc_hyps.append(
            {
                "cid": cid,
                "center": ctr,
                "normal": n_can,
                "radius": rad,
                "sweep": sw,
                "arc_len": arc_l,
                "cole_category": c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE",
                "cole_salience": c.ribbon.cole_salience if c.ribbon is not None else 0.80,
            }
        )

    if not arc_hyps:
        return {
            "revolution_families": 0,
            "coaxial_rings_built": 0,
            "coaxial_arcs_emitted": 0,
            "standalone_circles_built": 0,
            "retired_azimuthal_fragments": 0,
        }

    used_h = np.zeros(len(arc_hyps), dtype=bool)
    circle_clusters: list[dict[str, Any]] = []
    cos_11 = math.cos(math.radians(11.0))
    order_h = np.argsort([-h["arc_len"] for h in arc_hyps])

    for idx_seed in order_h:
        if used_h[idx_seed]:
            continue
        seed = arc_hyps[idx_seed]
        members = [int(idx_seed)]
        used_h[idx_seed] = True
        for j in order_h:
            if used_h[j]:
                continue
            cand = arc_hyps[j]
            if abs(float(np.dot(seed["normal"], cand["normal"]))) < cos_11:
                continue
            dc = cand["center"] - seed["center"]
            dh = abs(float(np.dot(dc, seed["normal"])))
            dr_c = float(np.linalg.norm(dc - np.dot(dc, seed["normal"]) * seed["normal"]))
            if dh <= 3.2 * p_med and dr_c <= 4.0 * p_med and abs(cand["radius"] - seed["radius"]) <= 3.8 * p_med:
                members.append(int(j))
                used_h[j] = True

        wts = np.array([arc_hyps[m]["arc_len"] for m in members], dtype=np.float64)
        wts /= wts.sum()
        c_mean = sum(w * arc_hyps[m]["center"] for w, m in zip(wts, members))
        n_raw = sum(
            w * (arc_hyps[m]["normal"] if np.dot(arc_hyps[m]["normal"], seed["normal"]) >= 0 else -arc_hyps[m]["normal"])
            for w, m in zip(wts, members)
        )
        n_mean = n_raw / max(float(np.linalg.norm(n_raw)), 1e-12)
        r_mean = float(sum(w * arc_hyps[m]["radius"] for w, m in zip(wts, members)))
        tot_sw = float(sum(arc_hyps[m]["sweep"] for m in members))
        tot_len = float(sum(arc_hyps[m]["arc_len"] for m in members))
        circle_clusters.append(
            {
                "members": [arc_hyps[m] for m in members],
                "center": c_mean,
                "normal": n_mean,
                "radius": r_mean,
                "total_sweep": tot_sw,
                "total_len": tot_len,
            }
        )

    strong_idxs = [
        i
        for i, cl in enumerate(circle_clusters)
        if cl["total_sweep"] >= math.radians(65.0) and cl["total_len"] >= 24.0 * p_med
    ]
    adj: dict[int, set[int]] = {i: set() for i in strong_idxs}
    cos_10 = math.cos(math.radians(10.0))
    for a_i in range(len(strong_idxs)):
        ia = strong_idxs[a_i]
        ca = circle_clusters[ia]
        for b_i in range(a_i + 1, len(strong_idxs)):
            ib = strong_idxs[b_i]
            cb = circle_clusters[ib]
            if abs(float(np.dot(ca["normal"], cb["normal"]))) < cos_10:
                continue
            n_avg = ca["normal"] + (cb["normal"] if np.dot(ca["normal"], cb["normal"]) >= 0 else -cb["normal"])
            n_avg /= max(float(np.linalg.norm(n_avg)), 1e-12)
            dc = cb["center"] - ca["center"]
            axial_sep = abs(float(np.dot(dc, n_avg)))
            radial_off = float(np.linalg.norm(dc - np.dot(dc, n_avg) * n_avg))
            if 12.0 * p_med <= axial_sep <= 320.0 * p_med and radial_off <= 4.8 * p_med:
                adj[ia].add(ib)
                adj[ib].add(ia)

    visited_cl: set[int] = set()
    coaxial_components: list[list[int]] = []
    for i in strong_idxs:
        if i in visited_cl or not adj[i]:
            continue
        comp: list[int] = []
        stack = [i]
        visited_cl.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited_cl:
                    visited_cl.add(nb)
                    stack.append(nb)
        if len(comp) >= 2:
            coaxial_components.append(comp)

    surf_pts_l: list[np.ndarray] = []
    surf_nrm_l: list[np.ndarray] = []
    view_stride = max(1, len(bundle.train_views) // 18)
    for vw in bundle.train_views[::view_stride]:
        if vw.depth is None:
            continue
        ys, xs = np.nonzero((vw.alpha > 0.80) & (vw.depth > 0.18) & np.isfinite(vw.depth))
        if len(xs) == 0:
            continue
        px_stride = max(1, len(xs) // 4500)
        ys, xs = ys[::px_stride], xs[::px_stride]
        z_s = vw.depth[ys, xs].astype(np.float64)
        dirs = np.stack([(xs - vw.cx) / vw.fx, (ys - vw.cy) / vw.fy, np.ones_like(z_s)], axis=1)
        pts_w = vw.cam_center[None, :] + z_s[:, None] * (dirs @ vw.c2w[:3, :3].T)
        surf_pts_l.append(pts_w)
        if vw.normal_map is not None:
            surf_nrm_l.append(vw.normal_map[ys, xs].astype(np.float64))
        else:
            surf_nrm_l.append(np.zeros_like(pts_w))

    surf_pts_all = np.concatenate(surf_pts_l, axis=0) if surf_pts_l else np.zeros((0, 3), dtype=np.float64)
    surf_nrm_all = np.concatenate(surf_nrm_l, axis=0) if surf_nrm_l else np.zeros((0, 3), dtype=np.float64)

    next_cid = (max(net.curves.keys()) + 1) if net.curves else 0
    next_nid = (max(net.nodes.keys()) + 1) if net.nodes else 0
    next_kid = (max(net.carriers.keys()) + 1) if net.carriers else 0

    retired_cids: set[int] = set()
    in_rev_cluster_ids: set[int] = set()
    rev_families_built = 0
    coaxial_rings_built = 0
    coaxial_arcs_emitted = 0
    standalone_circles_built = 0

    all_curve_samples: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    for cid, c in net.curves.items():
        _, pts_c, d1_c, _ = c.evaluate(24)
        tu = d1_c / np.maximum(np.linalg.norm(d1_c, axis=1, keepdims=True), 1e-12)
        all_curve_samples[cid] = (pts_c, tu, c.arc_length())

    mean_cam_pos = np.mean([v.cam_center for v in bundle.train_views], axis=0)

    for comp in coaxial_components:
        wts = np.array([circle_clusters[i]["total_len"] for i in comp], dtype=np.float64)
        wts /= wts.sum()
        p0 = sum(w * circle_clusters[i]["center"] for w, i in zip(wts, comp))
        n_ref = circle_clusters[comp[0]]["normal"]
        a_sum = sum(
            w * (circle_clusters[i]["normal"] if np.dot(circle_clusters[i]["normal"], n_ref) >= 0 else -circle_clusters[i]["normal"])
            for w, i in zip(wts, comp)
        )
        ctrs = np.array([circle_clusters[i]["center"] for i in comp], dtype=np.float64)
        span_c = float(np.max(np.linalg.norm(ctrs - p0[None, :], axis=1)))
        if span_c >= 20.0 * p_med and len(comp) >= 2:
            cov_c = ((ctrs - p0[None, :]) * wts[:, None]).T @ (ctrs - p0[None, :])
            evals_c, evecs_c = np.linalg.eigh(cov_c)
            dir_c = evecs_c[:, int(np.argmax(evals_c))]
            if np.dot(dir_c, a_sum) < 0:
                dir_c = -dir_c
            a_hat = 0.55 * dir_c + 0.45 * (a_sum / max(float(np.linalg.norm(a_sum)), 1e-12))
        else:
            a_hat = a_sum
        a_hat = a_hat / max(float(np.linalg.norm(a_hat)), 1e-12)
        if float(np.dot(mean_cam_pos - p0, a_hat)) < 0.0:
            a_hat = -a_hat
        e1, e2, a_hat = _orthonormal_plane_basis(a_hat)

        hs_comp = [float(np.dot(circle_clusters[i]["center"] - p0, a_hat)) for i in comp]
        rs_comp = [circle_clusters[i]["radius"] for i in comp]
        h_min, h_max = min(hs_comp), max(hs_comp)
        r_max = max(rs_comp)

        has_surf_depth = len(surf_pts_all) >= 64
        if has_surf_depth:
            rel_s = surf_pts_all - p0[None, :]
            h_s = rel_s @ a_hat
            vec_perp = rel_s - h_s[:, None] * a_hat[None, :]
            rho_s = np.linalg.norm(vec_perp, axis=1)
            in_cyl = (
                (h_s >= h_min - 9.0 * p_med)
                & (h_s <= h_max + 4.0 * p_med)
                & (rho_s >= 3.0 * p_med)
                & (rho_s <= 1.45 * r_max)
            )
            if int(np.sum(in_cyl)) < 40:
                continue
            h_in = h_s[in_cyl]
            rho_in = rho_s[in_cyl]
            vp_in = vec_perp[in_cyl]
            nrm_in = surf_nrm_all[in_cyl]

            core_m = (h_in >= h_min - 3.5 * p_med) & (h_in <= h_max + 3.5 * p_med)
            if int(np.sum(core_m)) < 30:
                continue
            az_s = np.arctan2(vp_in[core_m] @ e2, vp_in[core_m] @ e1)
            az_bins = np.unique(np.floor((az_s + math.pi) / (2.0 * math.pi / 36.0)).astype(int) % 36)
            if len(az_bins) < 25:
                continue
            rho_core = rho_in[core_m]
            r_iqr_ratio = float((np.percentile(rho_core, 75.0) - np.percentile(rho_core, 25.0)) / max(np.median(rho_core), 1e-6))
            if r_iqr_ratio > 0.30:
                continue

            valid_n = np.linalg.norm(nrm_in, axis=1) > 0.5
            if int(np.sum(valid_n)) >= 30:
                e_rad = vp_in[valid_n] / np.maximum(rho_in[valid_n, None], 1e-9)
                e_azim = np.cross(a_hat[None, :], e_rad)
                azim_dots = np.abs(np.sum(nrm_in[valid_n] * e_azim, axis=1))
                plucker_res = float(np.median(azim_dots))
                if plucker_res > 0.30:
                    continue
                rev_nrm_mask = np.ones(len(h_in), dtype=bool)
                rev_nrm_mask[valid_n] = azim_dots <= 0.32
                if int(np.sum(rev_nrm_mask)) >= 30:
                    h_in = h_in[rev_nrm_mask]
                    rho_in = rho_in[rev_nrm_mask]
        else:
            h_in = np.linspace(h_min, h_max, 32)
            rho_in = np.interp(h_in, [h_min, h_max], [rs_comp[int(np.argmin(hs_comp))], rs_comp[int(np.argmax(hs_comp))]])

        in_rev_cluster_ids.update(comp)
        fam_id = rev_families_built

        n_h_steps = max(32, min(280, int(math.ceil((h_max - h_min + 12.0 * p_med) / max(0.8 * p_med, 1e-5)))))
        h_grid = np.linspace(h_min - 8.5 * p_med, h_max + 3.5 * p_med, n_h_steps)
        r_grid = np.zeros_like(h_grid)
        valid_h = np.zeros(n_h_steps, dtype=bool)
        win_h = max(2.2 * p_med, 1.5 * (h_grid[1] - h_grid[0]))
        for idx_h, hv in enumerate(h_grid):
            m_sl = np.abs(h_in - hv) <= win_h
            if int(np.sum(m_sl)) >= (8 if has_surf_depth else 2):
                r_grid[idx_h] = float(np.percentile(rho_in[m_sl], 50.0))
                valid_h[idx_h] = True
        if int(np.sum(valid_h)) < 4:
            continue
        v_idx = np.flatnonzero(valid_h)
        r_grid = np.interp(h_grid, h_grid[v_idx], r_grid[v_idx])
        h_shell_lo = max(h_min - 9.8 * p_med, float(h_grid[v_idx[0]]) - 2.5 * p_med) if has_surf_depth else (h_min - 3.0 * p_med)
        h_shell_hi = min(h_max + 3.0 * p_med, float(h_grid[v_idx[-1]]) + 1.5 * p_med) if has_surf_depth else (h_max + 3.0 * p_med)

        # Partition ALL curves on this revolution shell into:
        #   (1) Meridional / Horizon curves -> PRESERVE
        #   (2) Actual Azimuthal Groove / Rim segments -> FIT ONTO COAXIAL SCAFFOLD
        #   (3) Oblique glaze scratches / chaotic shell chips -> RETIRE
        azim_obs_list: list[dict[str, Any]] = []
        oblique_shell_cids: list[int] = []

        for cid, (pts_c, tu_c, len_c) in all_curve_samples.items():
            c_obj = net.curves[cid]
            if c_obj.ribbon is not None and c_obj.ribbon.view_mode == "HORIZON_CONTOUR":
                continue
            rel_c = pts_c - p0[None, :]
            hc = rel_c @ a_hat
            h_med = float(np.median(hc))
            if h_med < h_shell_lo or h_med > h_shell_hi:
                continue
            vpc = rel_c - hc[:, None] * a_hat[None, :]
            rhoc = np.linalg.norm(vpc, axis=1)
            r_exp_pts = np.interp(hc, h_grid, r_grid)
            r_in_floor = np.where(hc > h_max - 14.0 * p_med, 0.60 * r_exp_pts, 0.30 * r_exp_pts)
            on_shell_mask = (
                (hc >= h_shell_lo - 1.0 * p_med)
                & (hc <= h_shell_hi + 1.0 * p_med)
                & (rhoc >= r_in_floor)
                & (rhoc <= r_exp_pts + 8.5 * p_med)
            )
            if float(np.mean(on_shell_mask)) < 0.50:
                continue

            az_dot = float(np.median(np.abs(tu_c @ a_hat)))
            # Preserve clean meridional lines (e.g. drum tension rods)
            if az_dot >= 0.85 and len_c >= 14.0 * p_med:
                continue

            hc_on = hc[on_shell_mask]
            h_span_c = float(np.percentile(hc_on, 90.0) - np.percentile(hc_on, 10.0))
            if az_dot <= 0.42 and h_span_c <= 5.5 * p_med:
                # Actual observed azimuthal groove/rim segment: record exact angular coverage on the 72-bin scaffold
                vp_on = vpc[on_shell_mask]
                ang_on = np.mod(np.arctan2(vp_on @ e2, vp_on @ e1), 2.0 * math.pi)
                th_mask = np.zeros(n_azim, dtype=bool)
                b_on = np.floor(ang_on / dtheta_bin).astype(int) % n_azim
                th_mask[b_on] = True
                # Fill sub-steps between consecutive samples on the same segment
                ang_all = np.mod(np.arctan2(vpc @ e2, vpc @ e1), 2.0 * math.pi)
                for k_pt in range(len(pts_c) - 1):
                    if not (on_shell_mask[k_pt] and on_shell_mask[k_pt + 1]):
                        continue
                    a0_p, a1_p = float(ang_all[k_pt]), float(ang_all[k_pt + 1])
                    da = (a1_p - a0_p + math.pi) % (2.0 * math.pi) - math.pi
                    if abs(da) <= math.radians(35.0):
                        n_interp = max(2, int(math.ceil(abs(da) / (0.5 * dtheta_bin))))
                        angs_seg = np.mod(a0_p + np.linspace(0.0, da, n_interp), 2.0 * math.pi)
                        th_mask[np.floor(angs_seg / dtheta_bin).astype(int) % n_azim] = True

                azim_obs_list.append(
                    {
                        "cid": cid,
                        "h_med": h_med,
                        "r_med": float(np.median(rhoc[on_shell_mask])),
                        "len": len_c,
                        "th_mask": th_mask,
                        "cole_category": c_obj.ribbon.cole_category if c_obj.ribbon is not None else "RIDGE_VALLEY_SUGGESTIVE",
                        "cole_salience": c_obj.ribbon.cole_salience if c_obj.ribbon is not None else 0.80,
                    }
                )
            else:
                # Non-scaffold oblique glaze scratch or squiggle on the revolution shell
                oblique_shell_cids.append(cid)

        if len(azim_obs_list) < 2:
            continue

        # Cluster ACTUAL observed azimuthal segments by axial height `h_med` (NO synthetic heights without observations!)
        obs_kde = np.zeros_like(h_grid)
        for seg_o in azim_obs_list:
            w_g = np.exp(-0.5 * ((h_grid - seg_o["h_med"]) / max(1.30 * p_med, 1e-5)) ** 2)
            obs_kde += (seg_o["len"] / max(p_med, 1e-6)) * w_g

        min_groove_sep = 6.4 * p_med
        min_dist_b = max(2, int(round(min_groove_sep / max(h_grid[1] - h_grid[0], 1e-6))))
        pk_idxs, _ = find_peaks(obs_kde, distance=min_dist_b, prominence=1.2)
        seed_hs: list[float] = [float(h_grid[b]) for b in sorted(pk_idxs.tolist(), key=lambda b: -float(obs_kde[b]))]
        for hc_seed in hs_comp:
            if all(abs(hc_seed - sh) >= 5.6 * p_med for sh in seed_hs):
                seed_hs.append(hc_seed)

        # Rescue any unassigned observed groove band (`>= 11p` total length) sitting on a KDE shoulder
        for _ in range(8):
            unassigned = [s for s in azim_obs_list if all(abs(s["h_med"] - sh) > 4.2 * p_med for sh in seed_hs)]
            if not unassigned:
                break
            best_h_u = 0.0
            best_len_u = 0.0
            for s_u in unassigned:
                cand_h = s_u["h_med"]
                if any(abs(cand_h - sh) < 5.6 * p_med for sh in seed_hs):
                    continue
                tot_u = sum(x["len"] for x in unassigned if abs(x["h_med"] - cand_h) <= 2.5 * p_med)
                if tot_u > best_len_u:
                    best_len_u = tot_u
                    best_h_u = cand_h
            if best_len_u >= 11.0 * p_med:
                seed_hs.append(best_h_u)
            else:
                break
        seed_hs.sort()

        clusters_by_seed: list[list[dict[str, Any]]] = [[] for _ in seed_hs]
        for seg_o in azim_obs_list:
            dists = [abs(seg_o["h_med"] - sh) for sh in seed_hs]
            bi = int(np.argmin(dists))
            if dists[bi] <= 4.2 * p_med:
                clusters_by_seed[bi].append(seg_o)

        unit_circ = cos_th[:, None] * e1[None, :] + sin_th[:, None] * e2[None, :]
        tng_unit = -sin_th[:, None] * e1[None, :] + cos_th[:, None] * e2[None, :]

        accepted_ring_hs: list[float] = []
        ring_curve_ids_fam: list[int] = []
        fitted_obs_cids: set[int] = set()

        for cl_segs in clusters_by_seed:
            if not cl_segs:
                continue
            tot_obs_len = sum(s["len"] for s in cl_segs)
            if tot_obs_len < 7.0 * p_med and len(cl_segs) < 2:
                continue

            wts_s = np.array([s["len"] for s in cl_segs], dtype=np.float64)
            wts_s /= wts_s.sum()
            h_obs = float(np.sum(wts_s * np.array([s["h_med"] for s in cl_segs])))
            r_obs = float(np.sum(wts_s * np.array([s["r_med"] for s in cl_segs])))
            r_surf_m = float(np.interp(h_obs, h_grid, r_grid))
            obs_mask_72 = np.zeros(n_azim, dtype=bool)
            for s in cl_segs:
                obs_mask_72 |= s["th_mask"]
            if int(np.sum(obs_mask_72)) < 2:
                continue

            # Refine `(h*, r*)` of this coaxial circle carrier on GPU anchored to actual observations & surface R(h)
            dh_cand = np.linspace(-1.4 * p_med, 1.4 * p_med, 5)
            r_center = 0.5 * (r_surf_m + r_obs) if abs(r_obs - r_surf_m) <= 4.5 * p_med else r_surf_m
            dr_cand = np.linspace(-4.0 * p_med, 2.8 * p_med, 11)
            sub_pts_l: list[np.ndarray] = []
            sub_tng_l: list[np.ndarray] = []
            sub_hr: list[tuple[float, float]] = []
            for dh_v in dh_cand:
                hh = float(np.clip(h_obs + float(dh_v), h_shell_lo, h_shell_hi))
                for dr_v in dr_cand:
                    rr = max(4.0 * p_med, r_center + float(dr_v))
                    sub_hr.append((hh, rr))
                    sub_pts_l.append((p0 + hh * a_hat)[None, :] + rr * unit_circ)
                    sub_tng_l.append(tng_unit)

            q_sub = evaluator.query_points(
                np.concatenate(sub_pts_l, axis=0),
                pixel_scale=p_med,
                tangents_world=np.concatenate(sub_tng_l, axis=0),
            )

            best_k = -1
            best_sc = 1e9
            for k_i, (hh, rr) in enumerate(sub_hr):
                sl = slice(k_i * n_azim, (k_i + 1) * n_azim)
                fsv_k = q_sub["free_space_viol"][sl] > max_fsv
                hul_k = q_sub["hull_viol_rate"][sl] > 0.055
                if float(np.mean(fsv_k[obs_mask_72])) > 0.18 or float(np.mean(hul_k[obs_mask_72])) > 0.08:
                    continue
                if float(np.mean(hul_k)) > 0.10:
                    continue
                tc_sl = q_sub["tang_edge_cost_mean"][sl]
                obs_tc = float(np.mean(tc_sl[obs_mask_72]))
                all_tc = float(np.median(tc_sl))
                reg_pen = 0.10 * abs(hh - h_obs) / max(p_med, 1e-6) + 0.06 * abs(rr - r_obs) / max(p_med, 1e-6)
                sc_k = 0.72 * obs_tc + 0.28 * all_tc + reg_pen + 14.0 * float(np.mean(q_sub["hull_viol_rate"][sl]))
                if sc_k < best_sc:
                    best_sc = sc_k
                    best_k = k_i

            if best_k < 0:
                continue
            h_opt, r_opt = sub_hr[best_k]
            if any(abs(h_opt - hex_v) < 5.5 * p_med for hex_v in accepted_ring_hs):
                for s in cl_segs:
                    fitted_obs_cids.add(int(s["cid"]))
                continue

            sl_opt = slice(best_k * n_azim, (best_k + 1) * n_azim)
            tc_opt = q_sub["tang_edge_cost_mean"][sl_opt]
            vis_opt = np.maximum(q_sub["visible_cnt"][sl_opt], 1)
            tr_opt = q_sub["tang_edge_support_cnt"][sl_opt] / vis_opt
            geom_ok = (q_sub["free_space_viol"][sl_opt] <= max_fsv) & (q_sub["hull_viol_rate"][sl_opt] <= 0.055)

            if float(np.mean(tc_opt[obs_mask_72])) > 3.65 and tot_obs_len < 22.0 * p_med:
                continue

            # Scaffold-Guided Angular Span Fitting:
            #   1) Start from actual observed bins on `(h_opt, r_opt)`
            #   2) Bridge short fragmentation gaps (`<= 20 deg`) and multi-view-corroborated gaps (`<= 80 deg`)
            #   3) Smoothly extend run ends where multi-view 2D edges clearly continue (`tc <= 2.20`, `tr >= 0.22`)
            #   4) Close to seamless 360-deg loop ONLY when `>= 305 deg` is supported and remaining gap passes `geom_ok`
            active = obs_mask_72 & geom_ok
            if not np.any(active):
                continue
            active = _bridge_cyclic_bool_gaps(
                active, geom_ok, tc_opt, tr_opt, uncond_max_bins=4, corrob_max_bins=16, corrob_tc_lim=2.82, corrob_tr_min=0.15
            )
            changed_ext = True
            while changed_ext:
                changed_ext = False
                for b_i in range(n_azim):
                    if active[b_i] or not geom_ok[b_i]:
                        continue
                    if active[(b_i - 1) % n_azim] or active[(b_i + 1) % n_azim]:
                        if float(tc_opt[b_i]) <= 2.20 and float(tr_opt[b_i]) >= 0.22:
                            active[b_i] = True
                            changed_ext = True
            active = _bridge_cyclic_bool_gaps(
                active, geom_ok, tc_opt, tr_opt, uncond_max_bins=4, corrob_max_bins=14, corrob_tc_lim=2.85, corrob_tr_min=0.15
            )
            if 61 <= int(np.sum(active)) < n_azim:
                rem_b = ~active
                if np.all(geom_ok[rem_b]) and float(np.mean(tc_opt[rem_b])) <= 3.15:
                    active[:] = True

            runs = _extract_cyclic_bool_runs(active)
            valid_runs = [(bs, bl) for bs, bl in runs if bl == n_azim or (r_opt * float(bl) * dtheta_bin) >= 13.5 * p_med]
            if not valid_runs:
                continue

            cats_cl = [s["cole_category"] for s in cl_segs]
            is_top_mouth = abs(h_opt - h_max) <= 4.8 * p_med
            is_end_cap = is_top_mouth or abs(h_opt - h_min) <= 4.8 * p_med
            if is_end_cap:
                sil_cnt = sum(1 for ct in cats_cl if ct in ("EXTERIOR_SILHOUETTE", "INTERIOR_OCCLUSION"))
                ring_cat = "EXTERIOR_SILHOUETTE" if sil_cnt >= max(1, len(cats_cl) // 3) else "SHARP_CREASE"
                ring_sal = 0.92
            else:
                non_sil = [ct for ct in cats_cl if ct not in ("EXTERIOR_SILHOUETTE", "INTERIOR_OCCLUSION")]
                ring_cat = Counter(non_sil if non_sil else ["RIDGE_VALLEY_SUGGESTIVE"]).most_common(1)[0][0]
                ring_sal = max(0.80, float(np.median([s["cole_salience"] for s in cl_segs])))

            c_ring = p0 + h_opt * a_hat
            kid = next_kid
            next_kid += 1
            carrier_cids: list[int] = []
            is_closed = len(valid_runs) == 1 and valid_runs[0][1] == n_azim

            if is_closed:
                n0_id, n1_id = next_nid, next_nid + 1
                next_nid += 2
                net.nodes[n0_id] = JunctionNode(node_id=n0_id, position=c_ring + r_opt * e1, kind="SMOOTH_CONTINUATION")
                net.nodes[n1_id] = JunctionNode(node_id=n1_id, position=c_ring - r_opt * e1, kind="SMOOTH_CONTINUATION")
                net.curves[next_cid] = _make_arc_primitive(
                    next_cid, kid, n0_id, n1_id, c_ring, e1, e2, a_hat, r_opt, 0.0, math.pi,
                    p_med, ring_cat, ring_sal, coaxial_family_id=fam_id, axial_crest_normal=is_top_mouth,
                )
                net.curves[next_cid + 1] = _make_arc_primitive(
                    next_cid + 1, kid, n1_id, n0_id, c_ring, e1, e2, a_hat, r_opt, math.pi, 2.0 * math.pi,
                    p_med, ring_cat, ring_sal, coaxial_family_id=fam_id, axial_crest_normal=is_top_mouth,
                )
                carrier_cids.extend([next_cid, next_cid + 1])
                next_cid += 2
            else:
                for b_start, b_len in valid_runs:
                    th_a = float(b_start) * dtheta_bin
                    th_b = float(b_start + b_len) * dtheta_bin
                    span_rad = th_b - th_a
                    pa = c_ring + r_opt * (math.cos(th_a) * e1 + math.sin(th_a) * e2)
                    pb = c_ring + r_opt * (math.cos(th_b) * e1 + math.sin(th_b) * e2)
                    if span_rad <= math.radians(185.0):
                        na_id, nb_id = next_nid, next_nid + 1
                        next_nid += 2
                        net.nodes[na_id] = JunctionNode(node_id=na_id, position=pa, kind="FREE_ENDPOINT")
                        net.nodes[nb_id] = JunctionNode(node_id=nb_id, position=pb, kind="FREE_ENDPOINT")
                        net.curves[next_cid] = _make_arc_primitive(
                            next_cid, kid, na_id, nb_id, c_ring, e1, e2, a_hat, r_opt, th_a, th_b,
                            p_med, ring_cat, ring_sal, coaxial_family_id=fam_id, axial_crest_normal=is_top_mouth,
                        )
                        carrier_cids.append(next_cid)
                        next_cid += 1
                    else:
                        th_mid = 0.5 * (th_a + th_b)
                        pmid = c_ring + r_opt * (math.cos(th_mid) * e1 + math.sin(th_mid) * e2)
                        na_id, nm_id, nb_id = next_nid, next_nid + 1, next_nid + 2
                        next_nid += 3
                        net.nodes[na_id] = JunctionNode(node_id=na_id, position=pa, kind="FREE_ENDPOINT")
                        net.nodes[nm_id] = JunctionNode(node_id=nm_id, position=pmid, kind="SMOOTH_CONTINUATION")
                        net.nodes[nb_id] = JunctionNode(node_id=nb_id, position=pb, kind="FREE_ENDPOINT")
                        net.curves[next_cid] = _make_arc_primitive(
                            next_cid, kid, na_id, nm_id, c_ring, e1, e2, a_hat, r_opt, th_a, th_mid,
                            p_med, ring_cat, ring_sal, coaxial_family_id=fam_id, axial_crest_normal=is_top_mouth,
                        )
                        net.curves[next_cid + 1] = _make_arc_primitive(
                            next_cid + 1, kid, nm_id, nb_id, c_ring, e1, e2, a_hat, r_opt, th_mid, th_b,
                            p_med, ring_cat, ring_sal, coaxial_family_id=fam_id, axial_crest_normal=is_top_mouth,
                        )
                        carrier_cids.extend([next_cid, next_cid + 1])
                        next_cid += 2

            net.carriers[kid] = GeometricCarrierSpec(
                carrier_id=kid,
                carrier_type="CIRCLE_3D",
                origin=c_ring,
                axis_or_normal=a_hat,
                radius=r_opt,
                is_closed_loop=is_closed,
                member_curve_ids=carrier_cids,
            )
            for cid in carrier_cids:
                net.curves[cid].metadata["ring_seed_ids"] = [int(s["cid"]) for s in cl_segs]
            ring_curve_ids_fam.extend(carrier_cids)
            coaxial_arcs_emitted += len(carrier_cids)
            coaxial_rings_built += 1
            accepted_ring_hs.append(h_opt)
            for s in cl_segs:
                fitted_obs_cids.add(int(s["cid"]))

        if len(accepted_ring_hs) >= 2:
            rev_families_built += 1
            net.coaxial_families.append(
                {
                    "family_id": fam_id,
                    "axis_origin": [float(x) for x in p0],
                    "axis_dir": [float(x) for x in a_hat],
                    "axial_span": [round(float(min(accepted_ring_hs)), 5), round(float(max(accepted_ring_hs)), 5)],
                    "num_coaxial_rings": len(accepted_ring_hs),
                    "member_curve_ids": ring_curve_ids_fam,
                }
            )
            retired_cids.update(fitted_obs_cids)
            # Retire uncorroborated azimuthal chips & oblique glaze scratches on the revolution shell
            for seg_o in azim_obs_list:
                if seg_o["cid"] not in fitted_obs_cids and seg_o["len"] < 18.0 * p_med:
                    retired_cids.add(int(seg_o["cid"]))
            for ob_cid in oblique_shell_cids:
                pts_ob, tu_ob, len_ob = all_curve_samples[ob_cid]
                if len_ob < 24.0 * p_med:
                    retired_cids.add(int(ob_cid))
                else:
                    q_ob = evaluator.query_points(pts_ob, pixel_scale=p_med, tangents_world=tu_ob)
                    if float(np.mean(q_ob["tang_edge_cost_mean"])) > 1.50:
                        retired_cids.add(int(ob_cid))

    # Standalone closed planar circles: ONLY emit true large, well-supported closed 3D circles
    for cl_i, cl in enumerate(circle_clusters):
        if cl_i in in_rev_cluster_ids or cl["total_sweep"] < math.radians(265.0) or cl["radius"] < 12.0 * p_med:
            continue
        c_ctr = cl["center"]
        n_c = cl["normal"].copy()
        if float(np.dot(mean_cam_pos - c_ctr, n_c)) < 0.0:
            n_c = -n_c
        e1_c, e2_c, n_c = _orthonormal_plane_basis(n_c)
        r_c = cl["radius"]
        pts_chk = c_ctr[None, :] + r_c * (cos_th[:, None] * e1_c[None, :] + sin_th[:, None] * e2_c[None, :])
        tng_chk = -sin_th[:, None] * e1_c[None, :] + cos_th[:, None] * e2_c[None, :]
        q_chk = evaluator.query_points(pts_chk, pixel_scale=p_med, tangents_world=tng_chk)
        if float(np.mean(q_chk["free_space_viol"] > max_fsv)) > 0.08 or float(np.mean(q_chk["hull_viol_rate"] > 0.035)) > 0.06:
            continue
        if float(np.mean(q_chk["tang_edge_cost_mean"])) > 2.20:
            continue

        cats_m = [m["cole_category"] for m in cl["members"]]
        dom_cat = Counter(cats_m).most_common(1)[0][0]
        dom_sal = float(np.median([m["cole_salience"] for m in cl["members"]]))

        kid = next_kid
        next_kid += 1
        n0_id, n1_id = next_nid, next_nid + 1
        next_nid += 2
        net.nodes[n0_id] = JunctionNode(node_id=n0_id, position=c_ctr + r_c * e1_c, kind="SMOOTH_CONTINUATION")
        net.nodes[n1_id] = JunctionNode(node_id=n1_id, position=c_ctr - r_c * e1_c, kind="SMOOTH_CONTINUATION")
        net.curves[next_cid] = _make_arc_primitive(
            next_cid, kid, n0_id, n1_id, c_ctr, e1_c, e2_c, n_c, r_c, 0.0, math.pi,
            p_med, dom_cat, dom_sal, axial_crest_normal=True,
        )
        net.curves[next_cid + 1] = _make_arc_primitive(
            next_cid + 1, kid, n1_id, n0_id, c_ctr, e1_c, e2_c, n_c, r_c, math.pi, 2.0 * math.pi,
            p_med, dom_cat, dom_sal, axial_crest_normal=True,
        )
        net.carriers[kid] = GeometricCarrierSpec(
            carrier_id=kid,
            carrier_type="CIRCLE_3D",
            origin=c_ctr,
            axis_or_normal=n_c,
            radius=r_c,
            is_closed_loop=True,
            member_curve_ids=[next_cid, next_cid + 1],
        )
        next_cid += 2
        standalone_circles_built += 1
        for m in cl["members"]:
            retired_cids.add(int(m["cid"]))

    for r_cid in retired_cids:
        net.curves.pop(r_cid, None)
    if retired_cids or coaxial_rings_built > 0 or standalone_circles_built > 0:
        net.sync_endpoints_from_nodes()
        net.rebuild_node_incidence()

    return {
        "revolution_families": rev_families_built,
        "coaxial_rings_built": coaxial_rings_built,
        "coaxial_arcs_emitted": coaxial_arcs_emitted,
        "standalone_circles_built": standalone_circles_built,
        "retired_azimuthal_fragments": len(retired_cids),
    }


def _merge_1d_tracks(
    raw_tracks: list[tuple[float, float, float, float, list[int]]],
    perp_tol: float,
    depth_tol: float,
    gap_tol: float,
) -> list[dict[str, Any]]:
    if not raw_tracks:
        return []
    items = sorted(raw_tracks, key=lambda x: (x[0], x[1]))
    used = [False] * len(items)
    merged: list[dict[str, Any]] = []

    for i in range(len(items)):
        if used[i]:
            continue
        c_p, s0, s1, w0, cids0 = items[i]
        len_sum = max(s1 - s0, 1e-6)
        cp_wsum = c_p * len_sum
        w_wsum = w0 * len_sum
        cur_s0, cur_s1 = s0, s1
        cur_cids = list(cids0)
        used[i] = True

        changed = True
        while changed:
            changed = False
            cur_cp = cp_wsum / len_sum
            cur_w = w_wsum / len_sum
            for j in range(len(items)):
                if used[j]:
                    continue
                cp_j, sj0, sj1, wj, cids_j = items[j]
                if abs(cp_j - cur_cp) > perp_tol or abs(wj - cur_w) > depth_tol:
                    continue
                if sj0 <= cur_s1 + gap_tol and sj1 >= cur_s0 - gap_tol:
                    lj = max(sj1 - sj0, 1e-6)
                    cp_wsum += cp_j * lj
                    w_wsum += wj * lj
                    len_sum += lj
                    cur_s0 = min(cur_s0, sj0)
                    cur_s1 = max(cur_s1, sj1)
                    cur_cids.extend(cids_j)
                    used[j] = True
                    changed = True

        merged.append(
            {
                "coord": cp_wsum / len_sum,
                "s0": cur_s0,
                "s1": cur_s1,
                "w": w_wsum / len_sum,
                "cids": sorted(set(cur_cids)),
            }
        )
    return merged


def _merge_1d_intervals(intervals: list[tuple[float, float]], gap_tol: float) -> list[tuple[float, float]]:
    if not intervals:
        return []
    srt = sorted((min(a, b), max(a, b)) for a, b in intervals)
    out = [srt[0]]
    for a, b in srt[1:]:
        pa, pb = out[-1]
        if a <= pb + gap_tol:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out


def _cluster_1d_values(vals: list[float], tol: float) -> list[list[int]]:
    if not vals:
        return []
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    groups: list[list[int]] = [[order[0]]]
    for idx in order[1:]:
        med_prev = float(np.median([vals[k] for k in groups[-1]]))
        if abs(vals[idx] - med_prev) <= tol:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


def _optimize_planar_rectangles_and_grids(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
    validated_faces: list | None = None,
) -> dict[str, Any]:
    """Discover planar & window scaffolds, then fit ACTUAL observed segments onto exact orthogonal/arch rails."""
    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))
    mean_cam_pos = np.mean([v.cam_center for v in bundle.train_views], axis=0)
    # Universal world-up vector from pinhole camera convention (`-c2w[:3, 1]` points toward image top in all datasets)
    up_raw = np.mean([-v.c2w[:3, 1] for v in bundle.train_views], axis=0)
    world_up = up_raw / max(float(np.linalg.norm(up_raw)), 1e-12)

    seg_list: list[dict[str, Any]] = []
    for cid, c in sorted(net.curves.items()):
        if c.ribbon is not None and c.ribbon.view_mode == "HORIZON_CONTOUR":
            continue
        if c.role in ("CANONICAL_COAXIAL_ARC", "CANONICAL_CIRCLE_ARC"):
            continue
        p0, p1 = c.control_points[0].copy(), c.control_points[-1].copy()
        vec = p1 - p0
        ln = float(np.linalg.norm(vec))
        if ln < 2.5 * p_med:
            continue
        dir_u = vec / ln
        is_line = c.primitive_type == "LINE_3D"
        max_sag = 0.0
        if not is_line:
            if ln < 4.5 * p_med:
                continue
            _, pts_chk, _, _ = c.evaluate(9)
            rel_chk = pts_chk - p0[None, :]
            proj_chk = (rel_chk @ dir_u)[:, None] * dir_u[None, :]
            max_sag = float(np.max(np.linalg.norm(rel_chk - proj_chk, axis=1)))
            if max_sag > 2.2 * p_med:
                continue
        seg_list.append(
            {
                "cid": cid,
                "is_line": is_line,
                "max_sag": max_sag,
                "p0": p0,
                "p1": p1,
                "mid": 0.5 * (p0 + p1),
                "dir": dir_u,
                "len": ln,
                "cole_category": c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE",
                "cole_salience": c.ribbon.cole_salience if c.ribbon is not None else 0.78,
            }
        )

    if len(seg_list) < 3:
        return {
            "dominant_planes": 0,
            "rectangles_reconstructed": 0,
            "muntins_reconstructed": 0,
            "arches_fitted": 0,
            "corners_snapped_90deg": 0,
            "collinear_merged": 0,
            "retired_window_fragments": 0,
        }

    mids = np.array([s["mid"] for s in seg_list], dtype=np.float64)
    dirs = np.array([s["dir"] for s in seg_list], dtype=np.float64)
    lens = np.array([s["len"] for s in seg_list], dtype=np.float64)

    rng = np.random.default_rng(1729)
    plane_normals: list[np.ndarray] = []
    used_for_n = np.zeros(len(seg_list), dtype=bool)
    cos_same_n = math.cos(math.radians(24.0))

    for _ in range(8):
        avail = np.flatnonzero(~used_for_n & (lens >= 3.5 * p_med))
        if len(avail) < 3:
            break
        best_n: np.ndarray | None = None
        best_inl: np.ndarray = np.zeros(0, dtype=np.int64)
        best_w = 0.0

        for _ in range(320):
            i = int(rng.choice(avail))
            d_near = np.linalg.norm(mids[avail] - mids[i], axis=1)
            orth = np.abs(dirs[avail] @ dirs[i]) < 0.25
            cands = avail[(d_near < 85.0 * p_med) & orth]
            if len(cands) == 0:
                continue
            j = int(rng.choice(cands))
            n_cand = np.cross(dirs[i], dirs[j])
            nn = float(np.linalg.norm(n_cand))
            if nn < 0.5:
                continue
            n_cand /= nn
            if any(abs(float(np.dot(n_cand, pn))) >= cos_same_n for pn in plane_normals):
                continue
            d_pl = np.abs((mids - mids[i]) @ n_cand)
            ang_pl = np.abs(dirs @ n_cand)
            inl = np.flatnonzero((d_pl <= 4.5 * p_med) & (ang_pl <= 0.15))
            w_tot = float(np.sum(lens[inl]))
            if len(inl) >= 3 and w_tot > best_w and w_tot >= 20.0 * p_med:
                best_w = w_tot
                best_n = n_cand
                best_inl = inl

        if best_n is None:
            break
        D_inl = dirs[best_inl] * np.sqrt(lens[best_inl])[:, None]
        evals_n, evecs_n = np.linalg.eigh(D_inl.T @ D_inl)
        n_ref = evecs_n[:, int(np.argmin(evals_n))]
        pl_center = mids[best_inl].mean(axis=0)
        if float(np.dot(mean_cam_pos - pl_center, n_ref)) < 0.0:
            n_ref = -n_ref
        plane_normals.append(n_ref / max(float(np.linalg.norm(n_ref)), 1e-12))
        used_for_n[best_inl] = True

    next_cid = (max(net.curves.keys()) + 1) if net.curves else 0
    next_nid = (max(net.nodes.keys()) + 1) if net.nodes else 0
    next_kid = (max(net.carriers.keys()) + 1) if net.carriers else 0

    all_existing_pts: dict[int, tuple[np.ndarray, float]] = {}
    for cid_e, c_e in net.curves.items():
        if c_e.role in ("CANONICAL_COAXIAL_ARC", "CANONICAL_CIRCLE_ARC"):
            continue
        if c_e.ribbon is not None and c_e.ribbon.view_mode == "HORIZON_CONTOUR":
            continue
        _, pts_e, _, _ = c_e.evaluate(15)
        all_existing_pts[cid_e] = (pts_e, c_e.arc_length())

    retired_cids: set[int] = set()
    claimed_by_rect: set[int] = set()
    global_fitted_windows: list[tuple[np.ndarray, float]] = []
    total_rects = 0
    total_muntins = 0
    total_arches = 0
    total_corners_90 = 0
    total_collinear_merged = 0

    def _score_segments_batch(seg_pairs: list[tuple[np.ndarray, np.ndarray]], n_s: int = 14) -> dict[str, np.ndarray]:
        if not seg_pairs:
            return {}
        u_t = np.linspace(0.0, 1.0, n_s)
        pts_b = np.concatenate(
            [(1.0 - u_t)[:, None] * pa[None, :] + u_t[:, None] * pb[None, :] for pa, pb in seg_pairs], axis=0
        )
        tng_b = np.concatenate(
            [
                np.repeat(((pb - pa) / max(float(np.linalg.norm(pb - pa)), 1e-12))[None, :], n_s, axis=0)
                for pa, pb in seg_pairs
            ],
            axis=0,
        )
        q = evaluator.query_points(pts_b, pixel_scale=p_med, tangents_world=tng_b)
        m = len(seg_pairs)
        vis_m = np.maximum(q["visible_cnt"].reshape(m, n_s), 1)
        tc_mat = q["tang_edge_cost_mean"].reshape(m, n_s)
        mid_sl = slice(2, max(3, n_s - 2)) if n_s >= 6 else slice(0, n_s)
        half_mid = max(2, n_s // 2)
        h0_tc = tc_mat[:, 1:half_mid].mean(axis=1) if n_s >= 6 else tc_mat.mean(axis=1)
        h1_tc = tc_mat[:, half_mid : max(half_mid + 1, n_s - 1)].mean(axis=1) if n_s >= 6 else tc_mat.mean(axis=1)
        return {
            "tcost": tc_mat.mean(axis=1),
            "mid_p75_tcost": np.percentile(tc_mat[:, mid_sl], 75.0, axis=1),
            "mid_p90_tcost": np.percentile(tc_mat[:, mid_sl], 90.0, axis=1),
            "mid_max_tcost": np.max(tc_mat[:, mid_sl], axis=1),
            "max_half_tcost": np.maximum(h0_tc, h1_tc),
            "tratio": (q["tang_edge_support_cnt"].reshape(m, n_s) / vis_m).mean(axis=1),
            "fsv_bad": (q["free_space_viol"].reshape(m, n_s) > max_fsv).mean(axis=1),
            "hull_bad": (q["hull_viol_rate"].reshape(m, n_s) > 0.055).mean(axis=1),
        }

    for pl_idx, n_w in enumerate(plane_normals):
        in_dir_idx = np.flatnonzero(np.abs(dirs @ n_w) <= math.sin(math.radians(10.5)))
        if len(in_dir_idx) < 3:
            continue

        u_base, v_base, n_w = _orthonormal_plane_basis(n_w)
        angs_90 = np.mod(np.arctan2(dirs[in_dir_idx] @ v_base, dirs[in_dir_idx] @ u_base), 0.5 * math.pi)
        h_a, e_a = np.histogram(angs_90, bins=90, range=(0.0, 0.5 * math.pi), weights=lens[in_dir_idx])
        pk_a = int(np.argmax(h_a))
        th_0 = 0.5 * (e_a[pk_a] + e_a[pk_a + 1])
        near_a = np.abs(np.mod(angs_90 - th_0 + 0.25 * math.pi, 0.5 * math.pi) - 0.25 * math.pi) <= math.radians(8.0)
        if np.any(near_a):
            w_sub = lens[in_dir_idx][near_a]
            a_sub = angs_90[near_a]
            th_0 = 0.25 * math.atan2(float(np.sum(w_sub * np.sin(4.0 * a_sub))), float(np.sum(w_sub * np.cos(4.0 * a_sub))))
            th_0 = th_0 % (0.5 * math.pi)

        e_u = math.cos(th_0) * u_base + math.sin(th_0) * v_base
        e_v = np.cross(n_w, e_u)
        e_u /= max(float(np.linalg.norm(e_u)), 1e-12)
        e_v /= max(float(np.linalg.norm(e_v)), 1e-12)
        # Canonicalize `(e_u, e_v)` so `+e_v` points upward (`world_up`) and `e_u` is horizontal (`e_v x n_w` right-handed)
        if abs(float(np.dot(n_w, world_up))) < 0.88:
            if abs(float(np.dot(e_u, world_up))) > abs(float(np.dot(e_v, world_up))):
                e_u, e_v = e_v, -e_u
            if float(np.dot(e_v, world_up)) < 0.0:
                e_u, e_v = -e_u, -e_v

        def _pt_uvw(u_c: float, v_c: float, w_c: float) -> np.ndarray:
            return u_c * e_u + v_c * e_v + w_c * n_w

        w_vals = mids[in_dir_idx] @ n_w
        w_min, w_max = float(w_vals.min()), float(w_vals.max())
        if w_max - w_min <= 6.0 * p_med:
            slab_ws = [float(np.median(w_vals))]
        else:
            lo_w, hi_w = w_min - 2.0 * p_med, w_max + 2.0 * p_med
            n_wbins = max(4, int(math.ceil((hi_w - lo_w) / max(3.5 * p_med, 1e-5))))
            w_hist, w_edges = np.histogram(w_vals, bins=n_wbins, range=(lo_w, hi_w), weights=lens[in_dir_idx] / p_med)
            w_ctrs = 0.5 * (w_edges[:-1] + w_edges[1:])
            slab_pks, _ = find_peaks(np.pad(w_hist, 1), distance=2, prominence=35.0)
            slab_ws = [float(w_ctrs[p - 1]) for p in slab_pks] if len(slab_pks) > 0 else [float(np.median(w_vals))]

        facade_cand_rects: list[dict[str, Any]] = []
        facade_segs_uv: list[dict[str, Any]] = []
        seen_seg_ids: set[int] = set()
        cos_13 = math.cos(math.radians(13.0))

        for w_slab in slab_ws:
            slab_idx = [int(i) for i in in_dir_idx if abs(float(mids[i] @ n_w) - w_slab) <= 8.5 * p_med]
            if len(slab_idx) < 3:
                continue

            raw_h: list[tuple[float, float, float, float, list[int]]] = []
            raw_v: list[tuple[float, float, float, float, list[int]]] = []

            for si in slab_idx:
                s = seg_list[si]
                if s["cid"] in retired_cids or s["cid"] in claimed_by_rect:
                    continue
                u0_s, u1_s = float(s["p0"] @ e_u), float(s["p1"] @ e_u)
                v0_s, v1_s = float(s["p0"] @ e_v), float(s["p1"] @ e_v)
                w_s = float(s["mid"] @ n_w)
                du_align = abs(float(s["dir"] @ e_u))
                dv_align = abs(float(s["dir"] @ e_v))
                orient = "H" if du_align >= cos_13 else ("V" if dv_align >= cos_13 else "OTHER")
                if s["cid"] not in seen_seg_ids and (s["is_line"] or s["max_sag"] <= 0.85 * p_med):
                    seen_seg_ids.add(s["cid"])
                    facade_segs_uv.append(
                        {
                            "cid": s["cid"],
                            "orient": orient,
                            "u_min": min(u0_s, u1_s),
                            "u_max": max(u0_s, u1_s),
                            "v_min": min(v0_s, v1_s),
                            "v_max": max(v0_s, v1_s),
                            "u_mid": 0.5 * (u0_s + u1_s),
                            "v_mid": 0.5 * (v0_s + v1_s),
                            "w": w_s,
                            "len": s["len"],
                            "cole_category": s["cole_category"],
                            "cole_salience": s["cole_salience"],
                        }
                    )
                if orient == "H":
                    raw_h.append((0.5 * (v0_s + v1_s), min(u0_s, u1_s), max(u0_s, u1_s), w_s, [s["cid"]]))
                elif orient == "V":
                    raw_v.append((0.5 * (u0_s + u1_s), min(v0_s, v1_s), max(v0_s, v1_s), w_s, [s["cid"]]))

            h_tracks = _merge_1d_tracks(raw_h, perp_tol=2.2 * p_med, depth_tol=8.5 * p_med, gap_tol=3.2 * p_med)
            v_tracks = _merge_1d_tracks(raw_v, perp_tol=2.2 * p_med, depth_tol=8.5 * p_med, gap_tol=3.2 * p_med)

            slab_cands: list[dict[str, Any]] = []
            for a_i in range(len(v_tracks)):
                va = v_tracks[a_i]
                if va["s1"] - va["s0"] < 7.5 * p_med:
                    continue
                for b_i in range(a_i + 1, len(v_tracks)):
                    vb = v_tracks[b_i]
                    if vb["s1"] - vb["s0"] < 7.5 * p_med or abs(va["w"] - vb["w"]) > 10.5 * p_med:
                        continue
                    u_lo, u_hi = (va["coord"], vb["coord"]) if va["coord"] < vb["coord"] else (vb["coord"], va["coord"])
                    width_r = u_hi - u_lo
                    if not (5.5 * p_med <= width_r <= 85.0 * p_med):
                        continue
                    ov_h = min(va["s1"], vb["s1"]) - max(va["s0"], vb["s0"])
                    max_span = max(va["s1"], vb["s1"]) - min(va["s0"], vb["s0"])
                    if ov_h < 7.5 * p_med or (ov_h / max(max_span, 1e-6)) < 0.55:
                        continue
                    v_lo_i, v_hi_i = 0.5 * (va["s0"] + vb["s0"]), 0.5 * (va["s1"] + vb["s1"])
                    w_i = 0.5 * (va["w"] + vb["w"])
                    bot_h = [
                        ht for ht in h_tracks
                        if abs(ht["coord"] - v_lo_i) <= 4.0 * p_med
                        and abs(ht["w"] - w_i) <= 10.5 * p_med
                        and min(ht["s1"], u_hi) - max(ht["s0"], u_lo) >= 0.45 * width_r
                    ]
                    top_h = [
                        ht for ht in h_tracks
                        if abs(ht["coord"] - v_hi_i) <= 4.0 * p_med
                        and abs(ht["w"] - w_i) <= 10.5 * p_med
                        and min(ht["s1"], u_hi) - max(ht["s0"], u_lo) >= 0.45 * width_r
                    ]
                    if not bot_h and not top_h:
                        continue
                    v_lo = float(np.median([h["coord"] for h in bot_h])) if bot_h else v_lo_i
                    v_hi = float(np.median([h["coord"] for h in top_h])) if top_h else v_hi_i
                    height_r = v_hi - v_lo
                    if not (8.0 * p_med <= height_r <= 85.0 * p_med) or max(width_r / height_r, height_r / width_r) > 5.0:
                        continue
                    slab_cands.append(
                        {"u0": u_lo, "u1": u_hi, "v0": v_lo, "v1": v_hi, "w": w_i, "track_sides": 2 + bool(bot_h) + bool(top_h)}
                    )

            for a_i in range(len(h_tracks)):
                ha = h_tracks[a_i]
                if ha["s1"] - ha["s0"] < 5.5 * p_med:
                    continue
                for b_i in range(a_i + 1, len(h_tracks)):
                    hb = h_tracks[b_i]
                    if hb["s1"] - hb["s0"] < 5.5 * p_med or abs(ha["w"] - hb["w"]) > 10.5 * p_med:
                        continue
                    v_lo, v_hi = (ha["coord"], hb["coord"]) if ha["coord"] < hb["coord"] else (hb["coord"], ha["coord"])
                    height_r = v_hi - v_lo
                    if not (8.0 * p_med <= height_r <= 85.0 * p_med):
                        continue
                    ov_w = min(ha["s1"], hb["s1"]) - max(ha["s0"], hb["s0"])
                    max_span = max(ha["s1"], hb["s1"]) - min(ha["s0"], hb["s0"])
                    if ov_w < 5.5 * p_med or (ov_w / max(max_span, 1e-6)) < 0.55:
                        continue
                    u_lo_i, u_hi_i = 0.5 * (ha["s0"] + hb["s0"]), 0.5 * (ha["s1"] + hb["s1"])
                    w_i = 0.5 * (ha["w"] + hb["w"])
                    left_v = [
                        vt for vt in v_tracks
                        if abs(vt["coord"] - u_lo_i) <= 4.0 * p_med
                        and abs(vt["w"] - w_i) <= 10.5 * p_med
                        and min(vt["s1"], v_hi) - max(vt["s0"], v_lo) >= 0.45 * height_r
                    ]
                    right_v = [
                        vt for vt in v_tracks
                        if abs(vt["coord"] - u_hi_i) <= 4.0 * p_med
                        and abs(vt["w"] - w_i) <= 10.5 * p_med
                        and min(vt["s1"], v_hi) - max(vt["s0"], v_lo) >= 0.45 * height_r
                    ]
                    if not left_v and not right_v:
                        continue
                    u_lo = float(np.median([v["coord"] for v in left_v])) if left_v else u_lo_i
                    u_hi = float(np.median([v["coord"] for v in right_v])) if right_v else u_hi_i
                    width_r = u_hi - u_lo
                    if not (5.5 * p_med <= width_r <= 85.0 * p_med) or max(width_r / height_r, height_r / width_r) > 5.0:
                        continue
                    slab_cands.append(
                        {"u0": u_lo, "u1": u_hi, "v0": v_lo, "v1": v_hi, "w": w_i, "track_sides": 2 + bool(left_v) + bool(right_v)}
                    )

            for cr in slab_cands:
                c_score = 0.0
                for v_edge in (cr["v0"], cr["v1"]):
                    for ht in h_tracks:
                        if abs(ht["coord"] - v_edge) <= 3.8 * p_med and abs(ht["w"] - cr["w"]) <= 6.5 * p_med:
                            if min(ht["s1"], cr["u1"]) - max(ht["s0"], cr["u0"]) >= 0.42 * (cr["u1"] - cr["u0"]):
                                c_score += 1.0 if abs(ht["s0"] - cr["u0"]) <= 3.8 * p_med else (-0.9 if ht["s0"] < cr["u0"] - 4.2 * p_med else 0.0)
                                c_score += 1.0 if abs(ht["s1"] - cr["u1"]) <= 3.8 * p_med else (-0.9 if ht["s1"] > cr["u1"] + 4.2 * p_med else 0.0)
                for u_edge in (cr["u0"], cr["u1"]):
                    for vt in v_tracks:
                        if abs(vt["coord"] - u_edge) <= 3.8 * p_med and abs(vt["w"] - cr["w"]) <= 6.5 * p_med:
                            if min(vt["s1"], cr["v1"]) - max(vt["s0"], cr["v0"]) >= 0.42 * (cr["v1"] - cr["v0"]):
                                c_score += 1.0 if abs(vt["s0"] - cr["v0"]) <= 3.8 * p_med else (-0.9 if vt["s0"] < cr["v0"] - 4.2 * p_med else 0.0)
                                c_score += 1.0 if abs(vt["s1"] - cr["v1"]) <= 3.8 * p_med else (-0.9 if vt["s1"] > cr["v1"] + 4.2 * p_med else 0.0)
                cr["corner_score"] = c_score
                facade_cand_rects.append(cr)

        facade_cand_rects.sort(
            key=lambda r: (-round(r["corner_score"], 2), -r["track_sides"], -(r["u1"] - r["u0"]) * (r["v1"] - r["v0"]))
        )
        dedup_rects: list[dict[str, Any]] = []
        pad_d = 1.8 * p_med
        for cr in facade_cand_rects:
            area_c = (cr["u1"] - cr["u0"]) * (cr["v1"] - cr["v0"])
            is_dup = False
            for dr in dedup_rects:
                if abs(cr["w"] - dr["w"]) > 24.0 * p_med:
                    continue
                ix0 = max(cr["u0"] - pad_d, dr["u0"] - pad_d)
                ix1 = min(cr["u1"] + pad_d, dr["u1"] + pad_d)
                iy0 = max(cr["v0"] - pad_d, dr["v0"] - pad_d)
                iy1 = min(cr["v1"] + pad_d, dr["v1"] + pad_d)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    area_d = (dr["u1"] - dr["u0"]) * (dr["v1"] - dr["v0"])
                    iou_approx = inter / max(area_c + area_d - inter, 1e-9)
                    if iou_approx >= 0.42 or (
                        inter / max(min(area_c, area_d), 1e-9) >= 0.65 and max(area_c, area_d) / max(min(area_c, area_d), 1e-9) < 1.55
                    ):
                        is_dup = True
                        break
            if not is_dup:
                dedup_rects.append(cr)
                if len(dedup_rects) >= 180:
                    break

        offsets_1d_std = np.linspace(-2.0 * p_med, 2.0 * p_med, 9)
        offsets_1d_grid = np.linspace(-2.2 * p_med, 2.2 * p_med, 9)
        w_offsets = np.linspace(-4.5 * p_med, 4.5 * p_med, 9)

        def _validate_rect_candidate(
            cr: dict[str, Any],
            fourth_tc_lim: float = 2.85,
            fourth_p75_lim: float = 3.05,
            half_tc_lim: float = 3.05,
            fsv_lim: float = 0.10,
            min_strong: int = 3,
            max_tc_lim: float = 4.15,
            use_wide_search: bool = False,
        ) -> dict[str, Any] | None:
            u0, u1, v0, v1, w0 = cr["u0"], cr["u1"], cr["v0"], cr["v1"], cr["w"]
            offsets_1d = offsets_1d_grid if use_wide_search else offsets_1d_std
            w_seg_pairs: list[tuple[np.ndarray, np.ndarray]] = []
            for dw in w_offsets:
                ww = w0 + float(dw)
                p00, p10, p11, p01 = _pt_uvw(u0, v0, ww), _pt_uvw(u1, v0, ww), _pt_uvw(u1, v1, ww), _pt_uvw(u0, v1, ww)
                w_seg_pairs.extend([(p00, p10), (p10, p11), (p11, p01), (p01, p00)])
            qw = _score_segments_batch(w_seg_pairs, n_s=12)
            best_wi = -1
            best_wsc = 1e9
            for wi in range(len(w_offsets)):
                sl = slice(4 * wi, 4 * (wi + 1))
                if np.any(qw["fsv_bad"][sl] > fsv_lim) or np.any(qw["hull_bad"][sl] > 0.10):
                    continue
                sc_w = float(np.mean(qw["tcost"][sl]))
                if sc_w < best_wsc:
                    best_wsc = sc_w
                    best_wi = wi
            if best_wi < 0:
                return None
            w_opt = w0 + float(w_offsets[best_wi])

            side_cands: list[tuple[np.ndarray, np.ndarray]] = []
            for du in offsets_1d:
                side_cands.append((_pt_uvw(u0 + float(du), v0, w_opt), _pt_uvw(u0 + float(du), v1, w_opt)))
            for du in offsets_1d:
                side_cands.append((_pt_uvw(u1 + float(du), v0, w_opt), _pt_uvw(u1 + float(du), v1, w_opt)))
            for dv in offsets_1d:
                side_cands.append((_pt_uvw(u0, v0 + float(dv), w_opt), _pt_uvw(u1, v0 + float(dv), w_opt)))
            for dv in offsets_1d:
                side_cands.append((_pt_uvw(u0, v1 + float(dv), w_opt), _pt_uvw(u1, v1 + float(dv), w_opt)))

            qs = _score_segments_batch(side_cands, n_s=14)
            k_len = len(offsets_1d)
            chosen_offs = [0.0, 0.0, 0.0, 0.0]
            side_tcosts = [9.0, 9.0, 9.0, 9.0]
            side_p75s = [9.0, 9.0, 9.0, 9.0]
            side_p90s = [9.0, 9.0, 9.0, 9.0]
            side_maxs = [9.0, 9.0, 9.0, 9.0]
            side_half_maxs = [9.0, 9.0, 9.0, 9.0]
            side_tratios = [0.0, 0.0, 0.0, 0.0]

            for s_idx in range(4):
                sl = slice(s_idx * k_len, (s_idx + 1) * k_len)
                valid_k = np.flatnonzero((qs["fsv_bad"][sl] <= fsv_lim) & (qs["hull_bad"][sl] <= 0.10))
                if len(valid_k) == 0:
                    return None
                bk = int(valid_k[int(np.argmin(qs["tcost"][sl][valid_k]))])
                chosen_offs[s_idx] = float(offsets_1d[bk])
                side_tcosts[s_idx] = float(qs["tcost"][sl][bk])
                side_p75s[s_idx] = float(qs["mid_p75_tcost"][sl][bk])
                side_p90s[s_idx] = float(qs["mid_p90_tcost"][sl][bk])
                side_maxs[s_idx] = float(qs["mid_max_tcost"][sl][bk])
                side_half_maxs[s_idx] = float(qs["max_half_tcost"][sl][bk])
                side_tratios[s_idx] = float(qs["tratio"][sl][bk])

            u0_r, u1_r = u0 + chosen_offs[0], u1 + chosen_offs[1]
            v0_r, v1_r = v0 + chosen_offs[2], v1 + chosen_offs[3]
            w_dim, h_dim = u1_r - u0_r, v1_r - v0_r
            if w_dim < 5.5 * p_med or h_dim < 8.0 * p_med or max(w_dim / h_dim, h_dim / w_dim) > 5.0:
                return None

            strong_sides = sum(
                1
                for tc, p75, hmax, tr in zip(side_tcosts, side_p75s, side_half_maxs, side_tratios)
                if tc <= 2.42 and p75 <= 2.62 and hmax <= 2.75 and tr >= 0.26
            )
            fourth_ok = (
                max(side_tcosts) <= fourth_tc_lim
                and max(side_p75s) <= fourth_p75_lim
                and max(side_p90s) <= fourth_p75_lim + 0.55
                and max(side_maxs) <= max_tc_lim
                and max(side_half_maxs) <= half_tc_lim
                and min(side_tratios) >= 0.20
            )
            if strong_sides >= min_strong and fourth_ok:
                return {
                    "u0": u0_r,
                    "u1": u1_r,
                    "v0": v0_r,
                    "v1": v1_r,
                    "w": w_opt,
                    "mean_tcost": float(np.mean(side_tcosts)),
                    "max_half_tcost": float(max(side_half_maxs)),
                    "side_tcosts": side_tcosts,
                    "from_lattice": bool(cr.get("from_lattice", False)),
                }
            return None

        validated_rects: list[dict[str, Any]] = []
        for cr in dedup_rects:
            vr = _validate_rect_candidate(cr)
            if vr is not None:
                validated_rects.append(vr)

        # Universal *GlobFit* Cartesian Façade Lattice Completion PER WALL DEPTH SLAB (`tol = 18p`)
        for w_grp in _cluster_1d_values([r["w"] for r in validated_rects], 18.0 * p_med):
            slab_vrs = [validated_rects[i] for i in w_grp]
            if len(slab_vrs) < 4:
                continue
            u0_obs = [float(np.median([slab_vrs[i]["u0"] for i in g])) for g in _cluster_1d_values([r["u0"] for r in slab_vrs], 3.2 * p_med)]
            u1_obs = [float(np.median([slab_vrs[i]["u1"] for i in g])) for g in _cluster_1d_values([r["u1"] for r in slab_vrs], 3.2 * p_med)]
            v0_obs = [float(np.median([slab_vrs[i]["v0"] for i in g])) for g in _cluster_1d_values([r["v0"] for r in slab_vrs], 3.2 * p_med)]
            v1_obs = [float(np.median([slab_vrs[i]["v1"] for i in g])) for g in _cluster_1d_values([r["v1"] for r in slab_vrs], 3.2 * p_med)]

            obs_u_spans = [(r["u0"], r["u1"]) for r in slab_vrs]
            cand_u_bands: list[tuple[float, float]] = []
            for ua in u0_obs:
                for ub in u1_obs:
                    du = ub - ua
                    if not (10.0 * p_med <= du <= 72.0 * p_med):
                        continue
                    if any(abs(ua - oa) <= 3.5 * p_med and abs(ub - ob) <= 3.5 * p_med for oa, ob in obs_u_spans):
                        if not any(abs(ua - ca) <= 3.0 * p_med and abs(ub - cb) <= 3.0 * p_med for ca, cb in cand_u_bands):
                            cand_u_bands.append((ua, ub))

            obs_v_spans = [(r["v0"], r["v1"]) for r in slab_vrs]
            cand_v_bands: list[tuple[float, float]] = []
            for va in v0_obs:
                for vb in v1_obs:
                    dv = vb - va
                    if not (10.0 * p_med <= dv <= 72.0 * p_med):
                        continue
                    if any(abs(va - oa) <= 3.5 * p_med and abs(vb - ob) <= 3.5 * p_med for oa, ob in obs_v_spans):
                        if not any(abs(va - ca) <= 3.0 * p_med and abs(vb - cb) <= 3.0 * p_med for ca, cb in cand_v_bands):
                            cand_v_bands.append((va, vb))

            w_med_slab = float(np.median([r["w"] for r in slab_vrs]))
            if len(slab_vrs) >= 5:
                A_w = np.array([[1.0, 0.5 * (r["u0"] + r["u1"]), 0.5 * (r["v0"] + r["v1"])] for r in slab_vrs], dtype=np.float64)
                b_w = np.array([r["w"] for r in slab_vrs], dtype=np.float64)
                coef_w, _, _, _ = np.linalg.lstsq(A_w, b_w, rcond=None)
            else:
                coef_w = np.array([w_med_slab, 0.0, 0.0], dtype=np.float64)

            grid_tested = 0
            for ua, ub in cand_u_bands:
                for va, vb in cand_v_bands:
                    if max((ub - ua) / (vb - va), (vb - va) / (ub - ua)) > 3.1:
                        continue
                    cell_area = (ub - ua) * (vb - va)
                    already_cov = False
                    for vr in slab_vrs:
                        ix = min(ub, vr["u1"]) - max(ua, vr["u0"])
                        iy = min(vb, vr["v1"]) - max(va, vr["v0"])
                        if ix > 0 and iy > 0 and (ix * iy) / max(cell_area, 1e-9) >= 0.80:
                            already_cov = True
                            break
                    if already_cov:
                        continue
                    w_pred = float(
                        np.clip(
                            coef_w[0] + coef_w[1] * 0.5 * (ua + ub) + coef_w[2] * 0.5 * (va + vb),
                            w_med_slab - 8.0 * p_med,
                            w_med_slab + 8.0 * p_med,
                        )
                    )
                    vr_grid = _validate_rect_candidate(
                        {"u0": ua, "u1": ub, "v0": va, "v1": vb, "w": w_pred, "from_lattice": True},
                        fourth_tc_lim=3.15,
                        fourth_p75_lim=3.35,
                        half_tc_lim=3.30,
                        fsv_lim=0.38,
                        min_strong=2,
                        max_tc_lim=3.85,
                        use_wide_search=True,
                    )
                    if vr_grid is not None and vr_grid["mean_tcost"] <= 2.65:
                        validated_rects.append(vr_grid)
                    grid_tested += 1
                    if grid_tested >= 400:
                        break
                if grid_tested >= 400:
                    break

        def _rect_area(r: dict[str, Any]) -> float:
            return float((r["u1"] - r["u0"]) * (r["v1"] - r["v0"]))

        if validated_faces is not None:
            for r in validated_rects:
                validated_faces.append(np.array([
                    _pt_uvw(r[a], r[b], r["w"]) for a, b in
                    (("u0", "v0"), ("u1", "v0"), ("u1", "v1"), ("u0", "v1"))
                ]) / p_med)
        validated_rects.sort(key=lambda r: r["mean_tcost"])
        suppressed = [False] * len(validated_rects)
        # Suppress narrow sill/transom/half-pane sub-boxes when >= 2 bay/row siblings are >= 1.75x taller/wider
        # (Note: tall narrow lancet/slit windows share FULL row height `dv_i` with siblings, so `sib_wider_v` only checks `dv_i < 16p`!)
        for i_r, ri in enumerate(validated_rects):
            du_i, dv_i = ri["u1"] - ri["u0"], ri["v1"] - ri["v0"]
            sib_taller_in_col = sum(
                1
                for j_r, rj in enumerate(validated_rects)
                if j_r != i_r
                and abs(ri["w"] - rj["w"]) <= 22.0 * p_med
                and (min(ri["u1"], rj["u1"]) - max(ri["u0"], rj["u0"])) / max(du_i, 1e-9) >= 0.65
                and (rj["v1"] - rj["v0"]) >= 1.70 * dv_i
            )
            sib_wider_at_same_u = sum(
                1
                for j_r, rj in enumerate(validated_rects)
                if j_r != i_r
                and abs(ri["w"] - rj["w"]) <= 22.0 * p_med
                and (min(ri["u1"], rj["u1"]) - max(ri["u0"], rj["u0"])) / max(du_i, 1e-9) >= 0.80
                and (rj["u1"] - rj["u0"]) >= 1.70 * du_i
            )
            if (sib_taller_in_col >= 2 and dv_i < 18.0 * p_med) or sib_wider_at_same_u >= 2:
                suppressed[i_r] = True

        # Topological Multi-Bay Bridge Guard
        for i_r, ri in enumerate(validated_rects):
            if suppressed[i_r]:
                continue
            ai = _rect_area(ri)
            contained_full: list[dict[str, Any]] = []
            for j_r, rj in enumerate(validated_rects):
                if i_r == j_r or suppressed[j_r] or abs(ri["w"] - rj["w"]) > 24.0 * p_med:
                    continue
                aj = _rect_area(rj)
                if ai < 1.45 * aj or (rj["v1"] - rj["v0"]) < 16.0 * p_med:
                    continue
                ix = min(ri["u1"], rj["u1"]) - max(ri["u0"], rj["u0"])
                iy = min(ri["v1"], rj["v1"]) - max(ri["v0"], rj["v0"])
                if ix > 0 and iy > 0 and (ix * iy) / max(aj, 1e-9) >= 0.25:
                    contained_full.append(rj)
            if len(contained_full) >= 2:
                found_disjoint_pair = False
                for a_c in range(len(contained_full)):
                    ra_c = contained_full[a_c]
                    for b_c in range(a_c + 1, len(contained_full)):
                        rb_c = contained_full[b_c]
                        ox = min(ra_c["u1"], rb_c["u1"]) - max(ra_c["u0"], rb_c["u0"])
                        oy = min(ra_c["v1"], rb_c["v1"]) - max(ra_c["v0"], rb_c["v0"])
                        if ox <= 1.5 * p_med or oy <= 1.5 * p_med:
                            found_disjoint_pair = True
                            break
                    if found_disjoint_pair:
                        break
                if found_disjoint_pair:
                    suppressed[i_r] = True

        # Cross-depth NMS (`|dw| <= 30p` so recessed sub-panes never survive alongside outer window scaffolds!)
        for i_r in range(len(validated_rects)):
            if suppressed[i_r]:
                continue
            ri = validated_rects[i_r]
            ai = _rect_area(ri)
            for j_r in range(len(validated_rects)):
                if i_r == j_r or suppressed[j_r]:
                    continue
                rj = validated_rects[j_r]
                if abs(ri["w"] - rj["w"]) > 30.0 * p_med:
                    continue
                ix0, ix1 = max(ri["u0"] - pad_d, rj["u0"] - pad_d), min(ri["u1"] + pad_d, rj["u1"] + pad_d)
                iy0, iy1 = max(ri["v0"] - pad_d, rj["v0"] - pad_d), min(ri["v1"] + pad_d, rj["v1"] + pad_d)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                inter = (ix1 - ix0) * (iy1 - iy0)
                aj = _rect_area(rj)
                if inter / max(min(ai, aj), 1e-9) < 0.22:
                    continue
                if ai >= 1.30 * aj and inter / max(aj, 1e-9) >= 0.50:
                    hi, hj = ri["v1"] - ri["v0"], rj["v1"] - rj["v0"]
                    if abs(hi - hj) <= 3.8 * p_med and hj >= 14.0 * p_med and (
                        ri["mean_tcost"] > rj["mean_tcost"] + 0.08 or ri["max_half_tcost"] > rj["max_half_tcost"] + 0.35
                    ):
                        suppressed[i_r] = True
                        break
                    suppressed[j_r] = True
                elif aj >= 1.30 * ai and inter / max(ai, 1e-9) >= 0.50:
                    hi, hj = ri["v1"] - ri["v0"], rj["v1"] - rj["v0"]
                    if abs(hi - hj) <= 3.8 * p_med and hi >= 14.0 * p_med and (
                        rj["mean_tcost"] > ri["mean_tcost"] + 0.08 or rj["max_half_tcost"] > ri["max_half_tcost"] + 0.35
                    ):
                        suppressed[j_r] = True
                    else:
                        suppressed[i_r] = True
                        break
                else:
                    if ri["mean_tcost"] <= rj["mean_tcost"]:
                        suppressed[j_r] = True
                    else:
                        suppressed[i_r] = True
                        break

        raw_accepted: list[dict[str, Any]] = [vr for k_v, vr in enumerate(validated_rects) if not suppressed[k_v]]
        is_vertical_wall = abs(float(np.dot(n_w, world_up))) <= 0.42

        # Strict architectural array verification PER WALL SLAB (`|dw| <= 20p`), plus ultra-clean standalone frames
        accepted_rects: list[dict[str, Any]] = []
        for idx_a, ra in enumerate(raw_accepted):
            w_a, h_a = ra["u1"] - ra["u0"], ra["v1"] - ra["v0"]
            ctr_cand = _pt_uvw(0.5 * (ra["u0"] + ra["u1"]), 0.5 * (ra["v0"] + ra["v1"]), ra["w"])
            rad_cand = 0.5 * math.hypot(w_a, h_a)
            if any(float(np.linalg.norm(ctr_cand - gc)) < 0.72 * (rad_cand + gr) for gc, gr in global_fitted_windows):
                continue
            asp_a = max(w_a / max(h_a, 1e-9), h_a / max(w_a, 1e-9))
            slab_peers = [
                rb
                for idx_b, rb in enumerate(raw_accepted)
                if idx_b != idx_a and abs(ra["w"] - rb["w"]) <= 20.0 * p_med
            ]
            aligned_peers = sum(
                1
                for rb in slab_peers
                if (
                    abs(ra["u0"] - rb["u0"]) <= 4.0 * p_med
                    or abs(ra["u1"] - rb["u1"]) <= 4.0 * p_med
                    or abs(ra["v0"] - rb["v0"]) <= 4.0 * p_med
                    or abs(ra["v1"] - rb["v1"]) <= 4.0 * p_med
                )
            )
            row_height_peers = sum(
                1
                for rb in slab_peers
                if abs(ra["v0"] - rb["v0"]) <= 3.8 * p_med and abs(ra["v1"] - rb["v1"]) <= 4.2 * p_med
            )
            is_ultra_clean_single = (
                ra["mean_tcost"] <= 1.15
                and ra["max_half_tcost"] <= 1.45
                and min(w_a, h_a) >= 13.0 * p_med
                and asp_a <= 2.2
            )
            if asp_a > 3.1:
                if is_vertical_wall and len(slab_peers) >= 3 and row_height_peers >= 2:
                    accepted_rects.append(ra)
            elif (is_vertical_wall and len(slab_peers) >= 3 and aligned_peers >= 2) or is_ultra_clean_single:
                accepted_rects.append(ra)

        if validated_faces is not None and (not is_vertical_wall or len(accepted_rects)<2):
            # Standalone faces are reconsidered by the local detector without
            # any of the architectural retirement or sash operations.
            continue

        # Row-Height Top Expansion: if a window latched onto its upper transom (`3p..14p` below row peers' `v1`),
        # expand its scaffold top `v1` to match the row peers when multi-view/observed top arches exist!
        for i_a, ra in enumerate(accepted_rects):
            same_row_v1s = [
                rb["v1"]
                for j_b, rb in enumerate(accepted_rects)
                if j_b != i_a
                and abs(ra["w"] - rb["w"]) <= 20.0 * p_med
                and abs(ra["v0"] - rb["v0"]) <= 3.5 * p_med
                and abs((ra["u1"] - ra["u0"]) - (rb["u1"] - rb["u0"])) <= 5.0 * p_med
                and 3.0 * p_med <= (rb["v1"] - ra["v1"]) <= 14.0 * p_med
            ]
            if len(same_row_v1s) >= 2:
                v1_target = float(np.median(same_row_v1s))
                overlaps_upper = any(
                    j_b != i_a
                    and abs(ra["w"] - rb["w"]) <= 20.0 * p_med
                    and min(ra["u1"], rb["u1"]) - max(ra["u0"], rb["u0"]) > 2.0 * p_med
                    and rb["v0"] < v1_target + 2.0 * p_med
                    and rb["v1"] > v1_target
                    for j_b, rb in enumerate(accepted_rects)
                )
                if not overlaps_upper:
                    q_exp = _score_segments_batch(
                        [
                            (_pt_uvw(ra["u0"], ra["v1"], ra["w"]), _pt_uvw(ra["u0"], v1_target, ra["w"])),
                            (_pt_uvw(ra["u1"], ra["v1"], ra["w"]), _pt_uvw(ra["u1"], v1_target, ra["w"])),
                            (_pt_uvw(ra["u0"], v1_target, ra["w"]), _pt_uvw(ra["u1"], v1_target, ra["w"])),
                        ],
                        n_s=10,
                    )
                    if np.all(q_exp["fsv_bad"][:2] <= 0.38) and float(np.mean(q_exp["tcost"][:2])) <= 2.75:
                        ra["v1"] = v1_target

        # Coupled Façade Row / Column Alignment (*GlobFit* regularity per wall slab)
        if len(accepted_rects) >= 2:
            for w_s_grp in _cluster_1d_values([r["w"] for r in accepted_rects], 20.0 * p_med):
                if len(w_s_grp) < 2:
                    continue
                for key_coord, is_vert_edge in [("u0", True), ("u1", True), ("v0", False), ("v1", False)]:
                    vals = [accepted_rects[i][key_coord] for i in w_s_grp]
                    for grp_local in _cluster_1d_values(vals, tol=2.4 * p_med):
                        if len(grp_local) < 2:
                            continue
                        grp = [w_s_grp[idx_l] for idx_l in grp_local]
                        target_val = float(np.median([accepted_rects[gi][key_coord] for gi in grp]))
                        chk_pairs = [
                            (_pt_uvw(target_val, accepted_rects[gi]["v0"], accepted_rects[gi]["w"]),
                             _pt_uvw(target_val, accepted_rects[gi]["v1"], accepted_rects[gi]["w"]))
                            if is_vert_edge
                            else (_pt_uvw(accepted_rects[gi]["u0"], target_val, accepted_rects[gi]["w"]),
                                  _pt_uvw(accepted_rects[gi]["u1"], target_val, accepted_rects[gi]["w"]))
                            for gi in grp
                        ]
                        q_reg = _score_segments_batch(chk_pairs, n_s=12)
                        s_i = {"u0": 0, "u1": 1, "v0": 2, "v1": 3}[key_coord]
                        for k_g, gi in enumerate(grp):
                            rc = accepted_rects[gi]
                            if (
                                q_reg["fsv_bad"][k_g] <= 0.15
                                and q_reg["hull_bad"][k_g] == 0.0
                                and float(q_reg["tcost"][k_g]) <= rc["side_tcosts"][s_i] + 0.25
                            ):
                                rc[key_coord] = target_val

        # ============================================================================================================
        # STAGE B: SCAFFOLD-GUIDED ACTUAL-SEGMENT FITTING INSIDE EACH WINDOW SCAFFOLD `B_k`
        # (NO wall-slab wipeout! NO blind 4-edge box stamping! Fit actual arches, borders & observed muntins!)
        # ============================================================================================================
        cos_14 = math.cos(math.radians(14.0))
        cos_36 = math.cos(math.radians(36.0))
        row_fitted_muntins: list[dict[str, Any]] = []
        window_fit_records: list[dict[str, Any]] = []

        plane_first_id = next_cid
        for rc in accepted_rects:
            frame_first_id = next_cid
            u0_r, u1_r, v0_r, v1_r, w_r = rc["u0"], rc["u1"], rc["v0"], rc["v1"], rc["w"]
            W_r, H_r = u1_r - u0_r, v1_r - v0_r
            if W_r < 5.5 * p_med or H_r < 8.0 * p_med:
                continue

            max_win_len = 2.2 * max(W_r, H_r)
            win_h_segs: list[dict[str, Any]] = []
            win_v_segs: list[dict[str, Any]] = []
            cand_arch_frags: list[dict[str, Any]] = []

            for cid_e, (pts_e, len_e) in all_existing_pts.items():
                if cid_e in retired_cids or cid_e in claimed_by_rect or len_e > max_win_len or cid_e not in net.curves:
                    continue
                ue = pts_e @ e_u
                ve = pts_e @ e_v
                we = pts_e @ n_w
                # Keep bottom cut above `v0_r - 2.3p` so protruding terracotta windowsills (`3.5p..6.5p` below `v0_r`) stay intact!
                in_prism = (
                    (ue >= u0_r - 3.4 * p_med)
                    & (ue <= u1_r + 3.4 * p_med)
                    & (ve >= v0_r - 2.3 * p_med)
                    & (ve <= v1_r + 5.8 * p_med)
                    & (we >= w_r - 16.5 * p_med)
                    & (we <= w_r + 8.5 * p_med)
                )
                if float(np.mean(in_prism)) < 0.55:
                    continue

                # Extra safeguard: never absorb a protruding exterior windowsill ledge (`v < v0_r - 1.3p` & `w > w_r + 1.2p`)
                if float(np.median(ve)) < v0_r - 1.3 * p_med and float(np.median(we)) > w_r + 1.2 * p_med:
                    continue

                p_a, p_b = pts_e[0], pts_e[-1]
                chord = p_b - p_a
                chord_ln = float(np.linalg.norm(chord))
                c_obj_e = net.curves[cid_e]

                if chord_ln < 2.5 * p_med:
                    retired_cids.add(cid_e)
                    continue

                d_unit = chord / chord_ln
                # Retire depth-skewed glass reflection rays (`|d . n_w| > 0.24`)
                if abs(float(np.dot(d_unit, n_w))) > 0.24:
                    retired_cids.add(cid_e)
                    continue

                du_e = abs(float(np.dot(d_unit, e_u)))
                dv_e = abs(float(np.dot(d_unit, e_v)))
                cat_e = c_obj_e.ribbon.cole_category if c_obj_e.ribbon is not None else "SHARP_CREASE"
                sal_e = c_obj_e.ribbon.cole_salience if c_obj_e.ribbon is not None else 0.85

                rel_e = pts_e - p_a[None, :]
                proj_e = (rel_e @ d_unit)[:, None] * d_unit[None, :]
                sag_e = float(np.max(np.linalg.norm(rel_e - proj_e, axis=1)))

                # Collect ALL coplanar curve/chord pieces in the top lintel/arch band (`v >= v1_r - 3.2p`) so multi-piece
                # brick arches (left spring + crown + right spring) fuse cleanly into one coplanar `ARC_3D`!
                if (
                    float(np.median(ve)) >= v1_r - 3.2 * p_med
                    and float(np.max(ve)) <= v1_r + 6.5 * p_med
                    and float(np.std(we)) <= 3.2 * p_med
                    and du_e >= cos_36
                    and sag_e <= 6.5 * p_med
                ):
                    cand_arch_frags.append(
                        {
                            "cid": cid_e,
                            "pts": pts_e,
                            "ue": ue,
                            "ve": ve,
                            "we": we,
                            "du": du_e,
                            "sag": sag_e,
                            "len": len_e,
                            "cat": cat_e,
                            "sal": sal_e,
                        }
                    )
                    retired_cids.add(cid_e)
                    continue

                if chord_ln < 2.8 * p_med or sag_e > 1.8 * p_med:
                    retired_cids.add(cid_e)
                    continue

                if du_e >= cos_14:
                    win_h_segs.append(
                        {
                            "cid": cid_e,
                            "v": float(np.median(ve)),
                            "u0": float(np.min(ue)),
                            "u1": float(np.max(ue)),
                            "w": float(np.median(we)),
                            "len": len_e,
                            "cat": cat_e,
                            "sal": sal_e,
                        }
                    )
                    retired_cids.add(cid_e)
                elif dv_e >= cos_14:
                    win_v_segs.append(
                        {
                            "cid": cid_e,
                            "u": float(np.median(ue)),
                            "v0": float(np.min(ve)),
                            "v1": float(np.max(ve)),
                            "w": float(np.median(we)),
                            "len": len_e,
                            "cat": cat_e,
                            "sal": sal_e,
                        }
                    )
                    retired_cids.add(cid_e)
                else:
                    # Retire diagonal interior glass-pane spiderwebs
                    retired_cids.add(cid_e)

            top_arch_pts: list[np.ndarray] = []
            if cand_arch_frags:
                ua_comb = np.concatenate([f["ue"] for f in cand_arch_frags])
                va_comb = np.concatenate([f["ve"] for f in cand_arch_frags])
                mid_b = np.abs(ua_comb - 0.5 * (u0_r + u1_r)) <= 0.24 * W_r
                end_b = np.abs(ua_comb - 0.5 * (u0_r + u1_r)) >= 0.30 * W_r
                if (
                    float(np.max(ua_comb) - np.min(ua_comb)) >= 0.46 * W_r
                    and np.any(mid_b)
                    and np.any(end_b)
                    and 0.55 * p_med <= float(np.percentile(va_comb[mid_b], 65.0) - np.percentile(va_comb[end_b], 50.0)) <= 6.5 * p_med
                ):
                    top_arch_pts = [f["pts"] for f in cand_arch_frags]
                else:
                    for f in cand_arch_frags:
                        if f["du"] >= cos_14 and f["sag"] <= 1.8 * p_med:
                            win_h_segs.append(
                                {
                                    "cid": f["cid"],
                                    "v": float(np.median(f["ve"])),
                                    "u0": float(np.min(f["ue"])),
                                    "u1": float(np.max(f["ue"])),
                                    "w": float(np.median(f["we"])),
                                    "len": f["len"],
                                    "cat": f["cat"],
                                    "sal": f["sal"],
                                }
                            )

            # 1. Refine the 4 orthogonal border coordinates `(u0*, u1*, v0*, v1*, w*)` from actual border segments + scaffold
            left_obs = [s for s in win_v_segs if abs(s["u"] - u0_r) <= 3.4 * p_med]
            right_obs = [s for s in win_v_segs if abs(s["u"] - u1_r) <= 3.4 * p_med]
            bot_obs = [s for s in win_h_segs if abs(s["v"] - v0_r) <= 3.0 * p_med]
            top_obs = [s for s in win_h_segs if abs(s["v"] - v1_r) <= 3.5 * p_med]

            def _refine_border_coord(
                c_scaf: float, obs_segs: list[dict[str, Any]], coord_key: str, is_vert: bool
            ) -> tuple[float, float]:
                if obs_segs:
                    w_sum = sum(s["len"] for s in obs_segs)
                    c_obs = sum(s[coord_key] * s["len"] for s in obs_segs) / max(w_sum, 1e-6)
                    w_obs = float(np.clip(sum(s["w"] * s["len"] for s in obs_segs) / max(w_sum, 1e-6), w_r - 3.0 * p_med, w_r + 2.0 * p_med))
                else:
                    return c_scaf, w_r
                if abs(c_obs - c_scaf) <= 0.35 * p_med:
                    return c_scaf, w_obs
                c_grid = np.linspace(min(c_scaf, c_obs) - 0.5 * p_med, max(c_scaf, c_obs) + 0.5 * p_med, 5)
                pairs_b = [
                    (_pt_uvw(cc, v0_r, w_obs), _pt_uvw(cc, v1_r, w_obs))
                    if is_vert
                    else (_pt_uvw(u0_r, cc, w_obs), _pt_uvw(u1_r, cc, w_obs))
                    for cc in c_grid
                ]
                pairs_b.append(
                    (_pt_uvw(c_scaf, v0_r, w_r), _pt_uvw(c_scaf, v1_r, w_r))
                    if is_vert
                    else (_pt_uvw(u0_r, c_scaf, w_r), _pt_uvw(u1_r, c_scaf, w_r))
                )
                qb = _score_segments_batch(pairs_b, n_s=12)
                scaf_tc = float(qb["tcost"][-1])
                best_i = int(np.argmin(qb["tcost"][:-1]))
                if qb["fsv_bad"][-1] <= 0.25 and scaf_tc <= float(qb["tcost"][best_i]) + 0.16:
                    return c_scaf, w_r
                if qb["fsv_bad"][best_i] <= 0.35:
                    return float(c_grid[best_i]), w_obs
                return c_scaf, w_r

            u0_f, w_l = _refine_border_coord(u0_r, left_obs, "u", True)
            u1_f, w_ri = _refine_border_coord(u1_r, right_obs, "u", True)
            v0_f, w_b = _refine_border_coord(v0_r, bot_obs, "v", False)
            v1_f, w_t = _refine_border_coord(v1_r, top_obs, "v", False)
            w_frame = float(np.median([w_l, w_ri, w_b, w_t, w_r]))
            if u1_f - u0_f < 5.0 * p_med or v1_f - v0_f < 7.5 * p_med:
                continue

            # 2. Fit Actual Curved Segmental Arch Lintel (`ARC_3D`) if observed near `v1_f`
            has_top_arch = False
            v_top_jamb_l = v1_f
            v_top_jamb_r = v1_f
            arch_apex_v = v1_f

            if top_arch_pts:
                pts_a_all = np.concatenate(top_arch_pts, axis=0)
                ua_pts = pts_a_all @ e_u
                va_pts = pts_a_all @ e_v
                wa_pts = pts_a_all @ n_w
                if float(np.max(ua_pts) - np.min(ua_pts)) >= 0.48 * (u1_f - u0_f):
                    order_u = np.argsort(ua_pts)
                    u_bins_a = np.linspace(max(u0_f, float(np.min(ua_pts))), min(u1_f, float(np.max(ua_pts))), 9)
                    poly_uv: list[np.ndarray] = []
                    w_arch = float(np.clip(np.median(wa_pts), w_frame - 2.5 * p_med, w_frame + 3.0 * p_med))
                    for k_ub in range(len(u_bins_a) - 1):
                        m_ub = (ua_pts[order_u] >= u_bins_a[k_ub] - 0.5 * p_med) & (ua_pts[order_u] <= u_bins_a[k_ub + 1] + 0.5 * p_med)
                        if np.any(m_ub):
                            u_m = 0.5 * (u_bins_a[k_ub] + u_bins_a[k_ub + 1])
                            v_m = float(np.percentile(va_pts[order_u][m_ub], 65.0))
                            poly_uv.append(_pt_uvw(u_m, v_m, w_arch))
                    if len(poly_uv) >= 4:
                        ctrl_a, err_a, meta_a = fit_circular_arc_to_polyline(np.array(poly_uv), pin_endpoints=False)
                        if meta_a.get("valid") and err_a <= 1.25 * p_med:
                            # Project circle onto exact `(e_u, e_v)` wall plane at `w_arch` and evaluate over `[u0_f, u1_f]`
                            ctr_u = float(meta_a["center"] @ e_u)
                            ctr_v = float(meta_a["center"] @ e_v)
                            rad_a = float(meta_a["radius"])
                            du_l, du_m, du_r = u0_f - ctr_u, 0.5 * (u0_f + u1_f) - ctr_u, u1_f - ctr_u
                            if ctr_v < min(v1_f, float(np.min(va_pts))) and max(abs(du_l), abs(du_r)) < 0.96 * rad_a:
                                vl_a = ctr_v + math.sqrt(rad_a * rad_a - du_l * du_l)
                                vm_a = ctr_v + math.sqrt(rad_a * rad_a - du_m * du_m)
                                vr_a = ctr_v + math.sqrt(rad_a * rad_a - du_r * du_r)
                                sag_fit = vm_a - 0.5 * (vl_a + vr_a)
                                if 0.65 * p_med <= sag_fit <= 6.5 * p_med and abs(vl_a - vr_a) <= 3.0 * p_med:
                                    # Verify fitted arch against multi-view 2D edges
                                    th_l = math.atan2(vl_a - ctr_v, du_l)
                                    th_r = math.atan2(vr_a - ctr_v, du_r)
                                    ths_chk = np.linspace(th_r, th_l, 14)
                                    c_arch_3d = _pt_uvw(ctr_u, ctr_v, w_arch)
                                    pts_arch_chk = (
                                        c_arch_3d[None, :]
                                        + rad_a * (np.cos(ths_chk)[:, None] * e_u[None, :] + np.sin(ths_chk)[:, None] * e_v[None, :])
                                    )
                                    tng_arch_chk = -np.sin(ths_chk)[:, None] * e_u[None, :] + np.cos(ths_chk)[:, None] * e_v[None, :]
                                    qa_chk = evaluator.query_points(pts_arch_chk, pixel_scale=p_med, tangents_world=tng_arch_chk)
                                    if (
                                        float(np.mean(qa_chk["free_space_viol"] > max_fsv)) <= 0.35
                                        and float(np.mean(qa_chk["tang_edge_cost_mean"])) <= 2.45
                                    ):
                                        has_top_arch = True
                                        v_top_jamb_l = vl_a
                                        v_top_jamb_r = vr_a
                                        arch_apex_v = vm_a
                                        # Absorb flat top chord splinters lying inside the arch band
                                        top_obs = [s for s in top_obs if s["v"] < min(vl_a, vr_a) - 1.6 * p_med]
                if not has_top_arch and cand_arch_frags:
                    for f in cand_arch_frags:
                        if f["du"] >= cos_14 and f["sag"] <= 1.8 * p_med:
                            seg_fb = {
                                "cid": f["cid"],
                                "v": float(np.median(f["ve"])),
                                "u0": float(np.min(f["ue"])),
                                "u1": float(np.max(f["ue"])),
                                "w": float(np.median(f["we"])),
                                "len": f["len"],
                                "cat": f["cat"],
                                "sal": f["sal"],
                            }
                            win_h_segs.append(seg_fb)
                            if abs(seg_fb["v"] - v1_f) <= 3.5 * p_med:
                                top_obs.append(seg_fb)

            # 3. Fit Actual Border Rails (`left`, `right`, `bottom`, `top`) & Share Exact Corner Nodes
            corner_nodes: dict[str, int] = {}

            def _get_corner_node(key: str, pos: np.ndarray) -> int:
                if key not in corner_nodes:
                    nid_c = next_nid_box[0]
                    next_nid_box[0] += 1
                    net.nodes[nid_c] = JunctionNode(node_id=nid_c, position=pos.copy(), kind="CORNER")
                    corner_nodes[key] = nid_c
                return corner_nodes[key]

            next_nid_box = [next_nid]
            p_bl = _pt_uvw(u0_f, v0_f, w_frame)
            p_br = _pt_uvw(u1_f, v0_f, w_frame)
            p_tl = _pt_uvw(u0_f, v_top_jamb_l, w_frame)
            p_tr = _pt_uvw(u1_f, v_top_jamb_r, w_frame)

            if has_top_arch:
                na_arch = _get_corner_node("TR", p_tr)
                nb_arch = _get_corner_node("TL", p_tl)
                kid_a = next_kid
                next_kid += 1
                c_arch_3d = _pt_uvw(ctr_u, ctr_v, w_frame)
                th_r_f = math.atan2(v_top_jamb_r - ctr_v, u1_f - ctr_u)
                th_l_f = math.atan2(v_top_jamb_l - ctr_v, u0_f - ctr_u)
                if th_l_f < th_r_f:
                    th_l_f += 2.0 * math.pi
                arc_p = _make_arc_primitive(
                    next_cid, kid_a, na_arch, nb_arch, c_arch_3d, e_u, e_v, n_w, rad_a, th_r_f, th_l_f,
                    p_med, "SHARP_CREASE", 0.88, coaxial_family_id=-1, axial_crest_normal=True,
                )
                arc_p.role = "CANONICAL_ARCH"
                net.curves[next_cid] = arc_p
                net.carriers[kid_a] = GeometricCarrierSpec(
                    carrier_id=kid_a,
                    carrier_type="CIRCLE_3D",
                    origin=c_arch_3d,
                    axis_or_normal=n_w,
                    radius=rad_a,
                    is_closed_loop=False,
                    member_curve_ids=[next_cid],
                )
                claimed_by_rect.add(next_cid)
                next_cid += 1
                total_arches += 1

            border_emitted = 1 if has_top_arch else 0

            def _fit_and_emit_border_side(
                obs_segs: list[dict[str, Any]],
                s0_lim: float,
                s1_lim: float,
                fixed_c: float,
                is_vert: bool,
                start_corner_key: str,
                end_corner_key: str,
                start_corner_pt: np.ndarray,
                end_corner_pt: np.ndarray,
                allow_rescue: bool = True,
            ) -> bool:
                nonlocal next_cid, next_kid, border_emitted
                span_full = s1_lim - s0_lim
                if span_full < 4.5 * p_med:
                    return False

                def _mk_pt(sv: float) -> np.ndarray:
                    return _pt_uvw(fixed_c, sv, w_frame) if is_vert else _pt_uvw(sv, fixed_c, w_frame)

                raw_ivs = [
                    (
                        max(s0_lim, (s["v0"] if is_vert else s["u0"])),
                        min(s1_lim, (s["v1"] if is_vert else s["u1"])),
                    )
                    for s in obs_segs
                ]
                raw_ivs = [(a, b) for a, b in raw_ivs if b - a >= 1.8 * p_med]
                merged_ivs = _merge_1d_intervals(raw_ivs, gap_tol=5.0 * p_med)
                obs_cov = sum(b - a for a, b in merged_ivs)

                final_ivs: list[tuple[float, float]] = []
                if obs_cov >= 0.35 * span_full:
                    # Bridge any remaining internal gaps corroborated by multi-view 2D edges
                    cur_ivs = [merged_ivs[0]]
                    for nxt_a, nxt_b in merged_ivs[1:]:
                        prv_a, prv_b = cur_ivs[-1]
                        qg = _score_segments_batch([(_mk_pt(prv_b), _mk_pt(nxt_a))], n_s=8)
                        if qg["fsv_bad"][0] <= 0.35 and float(qg["tcost"][0]) <= 2.65:
                            cur_ivs[-1] = (prv_a, nxt_b)
                        else:
                            cur_ivs.append((nxt_a, nxt_b))
                    # Endpoint snap/extension to exact corners
                    fa, fb = cur_ivs[0][0], cur_ivs[0][1]
                    if fa - s0_lim <= 5.2 * p_med:
                        fa = s0_lim
                    else:
                        qe0 = _score_segments_batch([(_mk_pt(s0_lim), _mk_pt(fa))], n_s=8)
                        if qe0["fsv_bad"][0] <= 0.35 and float(qe0["tcost"][0]) <= 2.55:
                            fa = s0_lim
                    cur_ivs[0] = (fa, fb)

                    la, lb = cur_ivs[-1][0], cur_ivs[-1][1]
                    if s1_lim - lb <= 5.2 * p_med:
                        lb = s1_lim
                    else:
                        qe1 = _score_segments_batch([(_mk_pt(lb), _mk_pt(s1_lim))], n_s=8)
                        if qe1["fsv_bad"][0] <= 0.35 and float(qe1["tcost"][0]) <= 2.55:
                            lb = s1_lim
                    cur_ivs[-1] = (la, lb)
                    final_ivs = [(a, b) for a, b in cur_ivs if b - a >= 3.5 * p_med]
                elif allow_rescue:
                    # Missing-side rescue ONLY if multi-view 2D edges strongly corroborate a straight edge here
                    qr = _score_segments_batch([(_mk_pt(s0_lim), _mk_pt(s1_lim))], n_s=14)
                    if (
                        qr["fsv_bad"][0] <= 0.38
                        and qr["hull_bad"][0] <= 0.08
                        and float(qr["tcost"][0]) <= 2.48
                        and float(qr["mid_p75_tcost"][0]) <= 2.75
                        and float(qr["max_half_tcost"][0]) <= 2.85
                        and float(qr["tratio"][0]) >= 0.20
                    ):
                        final_ivs = [(s0_lim, s1_lim)]

                if not final_ivs:
                    return False

                ax_dir = e_v if is_vert else e_u
                for ia, ib in final_ivs:
                    if abs(ia - s0_lim) <= 1e-5:
                        na_id = _get_corner_node(start_corner_key, start_corner_pt)
                        pa_pt = start_corner_pt.copy()
                    else:
                        na_id = next_nid_box[0]
                        next_nid_box[0] += 1
                        pa_pt = _mk_pt(ia)
                        net.nodes[na_id] = JunctionNode(node_id=na_id, position=pa_pt.copy(), kind="FREE_ENDPOINT")

                    if abs(ib - s1_lim) <= 1e-5:
                        nb_id = _get_corner_node(end_corner_key, end_corner_pt)
                        pb_pt = end_corner_pt.copy()
                    else:
                        nb_id = next_nid_box[0]
                        next_nid_box[0] += 1
                        pb_pt = _mk_pt(ib)
                        net.nodes[nb_id] = JunctionNode(node_id=nb_id, position=pb_pt.copy(), kind="FREE_ENDPOINT")

                    kid = next_kid
                    next_kid += 1
                    net.curves[next_cid] = _make_line_primitive(
                        next_cid, kid, na_id, nb_id, pa_pt, pb_pt, n_w, p_med, "SHARP_CREASE", 0.88, role="CANONICAL_RECTANGLE_EDGE"
                    )
                    net.carriers[kid] = GeometricCarrierSpec(
                        carrier_id=kid, carrier_type="LINE_3D", origin=pa_pt.copy(), axis_or_normal=ax_dir.copy(), member_curve_ids=[next_cid]
                    )
                    claimed_by_rect.add(next_cid)
                    next_cid += 1
                    border_emitted += 1
                return True

            _fit_and_emit_border_side(bot_obs, u0_f, u1_f, v0_f, False, "BL", "BR", p_bl, p_br, allow_rescue=True)
            _fit_and_emit_border_side(left_obs, v0_f, v_top_jamb_l, u0_f, True, "BL", "TL", p_bl, p_tl, allow_rescue=True)
            _fit_and_emit_border_side(right_obs, v0_f, v_top_jamb_r, u1_f, True, "BR", "TR", p_br, p_tr, allow_rescue=True)
            if not has_top_arch:
                _fit_and_emit_border_side(top_obs, u0_f, u1_f, v1_f, False, "TL", "TR", p_tl, p_tr, allow_rescue=True)
            elif top_obs:
                # If an inner horizontal top sash rail ALSO exists meaningfully below the brick arch, fit only if strongly corroborated
                v_inner_top = float(np.average([s["v"] for s in top_obs], weights=[s["len"] for s in top_obs]))
                if v_inner_top < min(v_top_jamb_l, v_top_jamb_r) - 2.0 * p_med:
                    qi_top = _score_segments_batch([(_pt_uvw(u0_f, v_inner_top, w_frame), _pt_uvw(u1_f, v_inner_top, w_frame))], n_s=10)
                    if qi_top["fsv_bad"][0] <= 0.30 and float(qi_top["tcost"][0]) <= 1.85:
                        na_it, nb_it = next_nid_box[0], next_nid_box[0] + 1
                        next_nid_box[0] += 2
                        pa_it, pb_it = _pt_uvw(u0_f, v_inner_top, w_frame), _pt_uvw(u1_f, v_inner_top, w_frame)
                        net.nodes[na_it] = JunctionNode(node_id=na_it, position=pa_it, kind="JUNCTION_T")
                        net.nodes[nb_it] = JunctionNode(node_id=nb_it, position=pb_it, kind="JUNCTION_T")
                        kid = next_kid
                        next_kid += 1
                        net.curves[next_cid] = _make_line_primitive(
                            next_cid, kid, na_it, nb_it, pa_it, pb_it, n_w, p_med, "SHARP_CREASE", 0.86, role="CANONICAL_RECTANGLE_EDGE"
                        )
                        net.carriers[kid] = GeometricCarrierSpec(
                            carrier_id=kid, carrier_type="LINE_3D", origin=pa_it.copy(), axis_or_normal=e_u.copy(), member_curve_ids=[next_cid]
                        )
                        claimed_by_rect.add(next_cid)
                        next_cid += 1

            next_nid = next_nid_box[0]
            for i in range(frame_first_id, next_cid):
                net.curves[i].metadata["canonical_family_id"] = frame_first_id
            first_bar_id = next_cid
            if border_emitted >= 3:
                total_rects += 1
                global_fitted_windows.append(
                    (
                        _pt_uvw(0.5 * (u0_f + u1_f), 0.5 * (v0_f + max(v_top_jamb_l, v_top_jamb_r)), w_frame),
                        0.5 * math.hypot(u1_f - u0_f, max(v_top_jamb_l, v_top_jamb_r) - v0_f),
                    )
                )

            # 4. Fit ACTUAL Observed Interior Sash Transoms & Mullions (NEVER stamp a synthetic template `+`!)
            W_f = u1_f - u0_f
            H_f = max(v_top_jamb_l, v_top_jamb_r, arch_apex_v) - v0_f
            v1_ceil = 0.5 * (v_top_jamb_l + v_top_jamb_r)
            if min(W_f, H_f) < 12.0 * p_med:
                continue

            pad_in_u = max(2.8 * p_med, 0.18 * W_f)
            pad_in_v = max(2.8 * p_med, 0.16 * H_f)
            int_h_segs = [s for s in win_h_segs if v0_f + pad_in_v <= s["v"] <= v1_ceil - pad_in_v]
            int_v_segs = [s for s in win_v_segs if u0_f + pad_in_u <= s["u"] <= u1_f - pad_in_u]
            w_sash_cands = np.linspace(w_frame - 4.2 * p_med, w_frame + 1.0 * p_med, 5)

            fitted_h_bars: list[tuple[float, float]] = []
            if int_h_segs:
                h_grps = _cluster_1d_values([s["v"] for s in int_h_segs], tol=2.4 * p_med)
                cand_h_bars: list[tuple[float, float, list[dict[str, Any]]]] = []
                for g_idx in h_grps:
                    g_segs = [int_h_segs[i] for i in g_idx]
                    ivs_g = _merge_1d_intervals([(max(u0_f, s["u0"]), min(u1_f, s["u1"])) for s in g_segs], gap_tol=4.0 * p_med)
                    cov_g = sum(b - a for a, b in ivs_g if b > a)
                    if cov_g >= max(3.2 * p_med, 0.22 * W_f):
                        v_m = float(np.average([s["v"] for s in g_segs], weights=[s["len"] for s in g_segs]))
                        cand_h_bars.append((cov_g, v_m, g_segs))
                cand_h_bars.sort(key=lambda x: -x[0])
                min_h_bar_sep = max(4.5 * p_med, 0.20 * H_f)
                kept_h_bars: list[tuple[float, list[dict[str, Any]]]] = []
                for _, vm_c, gs_c in cand_h_bars:
                    if all(abs(vm_c - vk) >= min_h_bar_sep for vk, _ in kept_h_bars):
                        kept_h_bars.append((vm_c, gs_c))
                        if len(kept_h_bars) >= 3:
                            break
                kept_h_bars.sort(key=lambda x: x[0])

                for vm_c, gs_c in kept_h_bars:
                    v_try = np.linspace(vm_c - 1.0 * p_med, vm_c + 1.0 * p_med, 5)
                    cands_try = [
                        (_pt_uvw(u0_f + 1.0 * p_med, vv, ws), _pt_uvw(u1_f - 1.0 * p_med, vv, ws))
                        for vv in v_try
                        for ws in w_sash_cands
                    ]
                    qt = _score_segments_batch(cands_try, n_s=12)
                    valid_t = np.flatnonzero((qt["fsv_bad"] <= 0.35) & (qt["hull_bad"] <= 0.08))
                    if len(valid_t) == 0:
                        continue
                    bt = int(valid_t[int(np.argmin(qt["tcost"][valid_t]))])
                    if float(qt["tcost"][bt]) > 2.28 or float(qt["mid_p75_tcost"][bt]) > 2.55:
                        continue
                    v_opt_m = float(v_try[bt // len(w_sash_cands)])
                    w_opt_m = float(w_sash_cands[bt % len(w_sash_cands)])

                    ivs_m = _merge_1d_intervals([(max(u0_f, s["u0"]), min(u1_f, s["u1"])) for s in gs_c], gap_tol=5.0 * p_med)
                    ua_m, ub_m = ivs_m[0][0], ivs_m[-1][1]
                    if ua_m - u0_f <= 4.5 * p_med:
                        ua_m = u0_f
                    else:
                        q_ext_l = _score_segments_batch([(_pt_uvw(u0_f, v_opt_m, w_opt_m), _pt_uvw(ua_m, v_opt_m, w_opt_m))], n_s=8)
                        if q_ext_l["fsv_bad"][0] <= 0.35 and float(q_ext_l["tcost"][0]) <= 2.25:
                            ua_m = u0_f
                    if u1_f - ub_m <= 4.5 * p_med:
                        ub_m = u1_f
                    else:
                        q_ext_r = _score_segments_batch([(_pt_uvw(ub_m, v_opt_m, w_opt_m), _pt_uvw(u1_f, v_opt_m, w_opt_m))], n_s=8)
                        if q_ext_r["fsv_bad"][0] <= 0.35 and float(q_ext_r["tcost"][0]) <= 2.25:
                            ub_m = u1_f

                    if ub_m - ua_m >= 4.0 * p_med:
                        na_m, nb_m = next_nid, next_nid + 1
                        next_nid += 2
                        pa_m, pb_m = _pt_uvw(ua_m, v_opt_m, w_opt_m), _pt_uvw(ub_m, v_opt_m, w_opt_m)
                        net.nodes[na_m] = JunctionNode(node_id=na_m, position=pa_m, kind="JUNCTION_T")
                        net.nodes[nb_m] = JunctionNode(node_id=nb_m, position=pb_m, kind="JUNCTION_T")
                        kid = next_kid
                        next_kid += 1
                        net.curves[next_cid] = _make_line_primitive(
                            next_cid, kid, na_m, nb_m, pa_m, pb_m, n_w, p_med, "SHARP_CREASE", 0.86, role="CANONICAL_WINDOW_MUNTIN"
                        )
                        net.carriers[kid] = GeometricCarrierSpec(
                            carrier_id=kid, carrier_type="LINE_3D", origin=pa_m.copy(), axis_or_normal=e_u.copy(), member_curve_ids=[next_cid]
                        )
                        claimed_by_rect.add(next_cid)
                        next_cid += 1
                        total_muntins += 1
                        fitted_h_bars.append((v_opt_m, w_opt_m))
                        row_fitted_muntins.append(
                            {"orient": "H", "rel": (v_opt_m - v0_f) / max(v1_ceil - v0_f, 1e-6), "v0": v0_f, "H": v1_ceil - v0_f, "W": W_f, "w": w_frame}
                        )

            fitted_v_bars: list[tuple[float, float]] = []
            if int_v_segs:
                v_grps = _cluster_1d_values([s["u"] for s in int_v_segs], tol=2.4 * p_med)
                cand_v_bars: list[tuple[float, float, list[dict[str, Any]]]] = []
                for g_idx in v_grps:
                    g_segs = [int_v_segs[i] for i in g_idx]
                    ivs_g = _merge_1d_intervals([(max(v0_f, s["v0"]), min(v1_ceil, s["v1"])) for s in g_segs], gap_tol=4.0 * p_med)
                    cov_g = sum(b - a for a, b in ivs_g if b > a)
                    if cov_g >= max(3.2 * p_med, 0.22 * (v1_ceil - v0_f)):
                        u_m = float(np.average([s["u"] for s in g_segs], weights=[s["len"] for s in g_segs]))
                        cand_v_bars.append((cov_g, u_m, g_segs))
                cand_v_bars.sort(key=lambda x: -x[0])
                min_v_bar_sep = max(4.5 * p_med, 0.22 * W_f)
                kept_v_bars: list[tuple[float, list[dict[str, Any]]]] = []
                for _, um_c, gs_c in cand_v_bars:
                    if all(abs(um_c - uk) >= min_v_bar_sep for uk, _ in kept_v_bars):
                        kept_v_bars.append((um_c, gs_c))
                        if len(kept_v_bars) >= 2:
                            break
                kept_v_bars.sort(key=lambda x: x[0])

                for um_c, gs_c in kept_v_bars:
                    ivs_obs_v = _merge_1d_intervals([(max(v0_f, s["v0"]), min(v1_ceil, s["v1"])) for s in gs_c], gap_tol=5.0 * p_med)
                    obs_va, obs_vb = ivs_obs_v[0][0], ivs_obs_v[-1][1]
                    u_try = np.linspace(um_c - 1.0 * p_med, um_c + 1.0 * p_med, 5)
                    cands_try = [
                        (_pt_uvw(uu, obs_va, ws), _pt_uvw(uu, obs_vb, ws))
                        for uu in u_try
                        for ws in w_sash_cands
                    ]
                    qt = _score_segments_batch(cands_try, n_s=10)
                    valid_t = np.flatnonzero((qt["fsv_bad"] <= 0.35) & (qt["hull_bad"] <= 0.08))
                    if len(valid_t) == 0:
                        continue
                    bt = int(valid_t[int(np.argmin(qt["tcost"][valid_t]))])
                    if float(qt["tcost"][bt]) > 2.28 or float(qt["mid_p75_tcost"][bt]) > 2.55:
                        continue
                    u_opt_m = float(u_try[bt // len(w_sash_cands)])
                    w_opt_m = float(w_sash_cands[bt % len(w_sash_cands)])

                    # Partition `[v0_f, v_arch_at_u]` by fitted horizontal transoms to faithfully preserve `T` vs `+` mullions!
                    if has_top_arch and abs(u_opt_m - ctr_u) < 0.96 * rad_a:
                        v_top_at_u = ctr_v + math.sqrt(rad_a * rad_a - (u_opt_m - ctr_u) ** 2)
                    else:
                        v_top_at_u = v1_ceil
                    splits_v = [v0_f] + [vh for vh, _ in fitted_h_bars if v0_f + 3.0 * p_med < vh < v_top_at_u - 3.0 * p_med] + [v_top_at_u]
                    active_sub_spans: list[tuple[float, float]] = []
                    for idx_sp in range(len(splits_v) - 1):
                        sa, sb = splits_v[idx_sp], splits_v[idx_sp + 1]
                        if sb - sa < 3.0 * p_med:
                            continue
                        obs_in_sp = sum(max(0.0, min(sb, b_o) - max(sa, a_o)) for a_o, b_o in ivs_obs_v)
                        q_sp = _score_segments_batch(
                            [(_pt_uvw(u_opt_m, sa + 0.6 * p_med, w_opt_m), _pt_uvw(u_opt_m, sb - 0.6 * p_med, w_opt_m))], n_s=10
                        )
                        if obs_in_sp >= 0.26 * (sb - sa) and q_sp["fsv_bad"][0] <= 0.35 and float(q_sp["tcost"][0]) <= 2.32:
                            active_sub_spans.append((sa, sb))
                        elif q_sp["fsv_bad"][0] <= 0.30 and float(q_sp["tcost"][0]) <= 1.92 and float(q_sp["mid_p75_tcost"][0]) <= 2.12:
                            active_sub_spans.append((sa, sb))

                    merged_v_spans = _merge_1d_intervals(active_sub_spans, gap_tol=0.5 * p_med)
                    for va_s, vb_s in merged_v_spans:
                        if vb_s - va_s < 4.0 * p_med:
                            continue
                        na_m, nb_m = next_nid, next_nid + 1
                        next_nid += 2
                        pa_m, pb_m = _pt_uvw(u_opt_m, va_s, w_opt_m), _pt_uvw(u_opt_m, vb_s, w_opt_m)
                        net.nodes[na_m] = JunctionNode(node_id=na_m, position=pa_m, kind="JUNCTION_T")
                        net.nodes[nb_m] = JunctionNode(node_id=nb_m, position=pb_m, kind="JUNCTION_T")
                        kid = next_kid
                        next_kid += 1
                        net.curves[next_cid] = _make_line_primitive(
                            next_cid, kid, na_m, nb_m, pa_m, pb_m, n_w, p_med, "SHARP_CREASE", 0.86, role="CANONICAL_WINDOW_MUNTIN"
                        )
                        net.carriers[kid] = GeometricCarrierSpec(
                            carrier_id=kid, carrier_type="LINE_3D", origin=pa_m.copy(), axis_or_normal=e_v.copy(), member_curve_ids=[next_cid]
                        )
                        claimed_by_rect.add(next_cid)
                        next_cid += 1
                        total_muntins += 1
                        fitted_v_bars.append((u_opt_m, w_opt_m))
                        row_fitted_muntins.append(
                            {"orient": "V", "rel": (u_opt_m - u0_f) / max(W_f, 1e-6), "v0": v0_f, "H": v1_ceil - v0_f, "W": W_f, "w": w_frame}
                        )

            for i in range(first_bar_id, next_cid):
                net.curves[i].metadata["canonical_family_id"] = frame_first_id
            window_fit_records.append(
                {
                    "family_id": frame_first_id,
                    "u0": u0_f,
                    "u1": u1_f,
                    "v0": v0_f,
                    "v1": v1_ceil,
                    "w": w_frame,
                    "h_bars": [x[0] for x in fitted_h_bars],
                    "v_bars": [x[0] for x in fitted_v_bars],
                }
            )

        # Row-Consistent Sash Bar Rescue: ONLY when >= 2 same-row sister windows observed a bar at `rel` AND the
        # missing window's 2D training views strongly corroborate that exact bar (`tcost <= 1.78`, `tratio >= 0.35`)!
        for wrec in window_fit_records:
            rescue_first_id = next_cid
            W_w = wrec["u1"] - wrec["u0"]
            H_w = wrec["v1"] - wrec["v0"]
            peer_h_rels = [
                m["rel"]
                for m in row_fitted_muntins
                if m["orient"] == "H"
                and abs(m["w"] - wrec["w"]) <= 20.0 * p_med
                and abs(m["v0"] - wrec["v0"]) <= 3.5 * p_med
                and abs(m["H"] - H_w) <= 4.0 * p_med
                and abs(m["W"] - W_w) <= 4.5 * p_med
            ]
            for g_r in _cluster_1d_values(peer_h_rels, tol=0.08):
                if len(g_r) < 2:
                    continue
                rel_t = float(np.median([peer_h_rels[k] for k in g_r]))
                vt_cand = wrec["v0"] + rel_t * H_w
                if any(abs(vt_cand - hb) <= 0.16 * H_w for hb in wrec["h_bars"]):
                    continue
                q_chk_h = _score_segments_batch(
                    [(_pt_uvw(wrec["u0"] + 1.0 * p_med, vt_cand, ws), _pt_uvw(wrec["u1"] - 1.0 * p_med, vt_cand, ws)) for ws in w_sash_cands],
                    n_s=12,
                )
                vk_h = np.flatnonzero((q_chk_h["fsv_bad"] <= 0.30) & (q_chk_h["hull_bad"] <= 0.06))
                if len(vk_h) > 0:
                    bh = int(vk_h[int(np.argmin(q_chk_h["tcost"][vk_h]))])
                    if float(q_chk_h["tcost"][bh]) <= 1.78 and float(q_chk_h["mid_p75_tcost"][bh]) <= 1.98 and float(q_chk_h["tratio"][bh]) >= 0.35:
                        ws_h = float(w_sash_cands[bh])
                        na_m, nb_m = next_nid, next_nid + 1
                        next_nid += 2
                        pa_m, pb_m = _pt_uvw(wrec["u0"], vt_cand, ws_h), _pt_uvw(wrec["u1"], vt_cand, ws_h)
                        net.nodes[na_m] = JunctionNode(node_id=na_m, position=pa_m, kind="JUNCTION_T")
                        net.nodes[nb_m] = JunctionNode(node_id=nb_m, position=pb_m, kind="JUNCTION_T")
                        kid = next_kid
                        next_kid += 1
                        net.curves[next_cid] = _make_line_primitive(
                            next_cid, kid, na_m, nb_m, pa_m, pb_m, n_w, p_med, "SHARP_CREASE", 0.86, role="CANONICAL_WINDOW_MUNTIN"
                        )
                        net.carriers[kid] = GeometricCarrierSpec(
                            carrier_id=kid, carrier_type="LINE_3D", origin=pa_m.copy(), axis_or_normal=e_u.copy(), member_curve_ids=[next_cid]
                        )
                        claimed_by_rect.add(next_cid)
                        next_cid += 1
                        total_muntins += 1
                        wrec["h_bars"].append(vt_cand)

            peer_v_rels = [
                m["rel"]
                for m in row_fitted_muntins
                if m["orient"] == "V"
                and abs(m["w"] - wrec["w"]) <= 20.0 * p_med
                and abs(m["v0"] - wrec["v0"]) <= 3.5 * p_med
                and abs(m["H"] - H_w) <= 4.0 * p_med
                and abs(m["W"] - W_w) <= 4.5 * p_med
            ]
            for g_r in _cluster_1d_values(peer_v_rels, tol=0.08):
                if len(g_r) < 2:
                    continue
                rel_t = float(np.median([peer_v_rels[k] for k in g_r]))
                ut_cand = wrec["u0"] + rel_t * W_w
                if any(abs(ut_cand - vb) <= 0.18 * W_w for vb in wrec["v_bars"]):
                    continue
                q_chk_v = _score_segments_batch(
                    [(_pt_uvw(ut_cand, wrec["v0"] + 1.0 * p_med, ws), _pt_uvw(ut_cand, wrec["v1"] - 1.0 * p_med, ws)) for ws in w_sash_cands],
                    n_s=12,
                )
                vk_v = np.flatnonzero((q_chk_v["fsv_bad"] <= 0.30) & (q_chk_v["hull_bad"] <= 0.06))
                if len(vk_v) > 0:
                    bv = int(vk_v[int(np.argmin(q_chk_v["tcost"][vk_v]))])
                    if float(q_chk_v["tcost"][bv]) <= 1.78 and float(q_chk_v["mid_p75_tcost"][bv]) <= 1.98 and float(q_chk_v["tratio"][bv]) >= 0.35:
                        ws_v = float(w_sash_cands[bv])
                        na_m, nb_m = next_nid, next_nid + 1
                        next_nid += 2
                        pa_m, pb_m = _pt_uvw(ut_cand, wrec["v0"], ws_v), _pt_uvw(ut_cand, wrec["v1"], ws_v)
                        net.nodes[na_m] = JunctionNode(node_id=na_m, position=pa_m, kind="JUNCTION_T")
                        net.nodes[nb_m] = JunctionNode(node_id=nb_m, position=pb_m, kind="JUNCTION_T")
                        kid = next_kid
                        next_kid += 1
                        net.curves[next_cid] = _make_line_primitive(
                            next_cid, kid, na_m, nb_m, pa_m, pb_m, n_w, p_med, "SHARP_CREASE", 0.86, role="CANONICAL_WINDOW_MUNTIN"
                        )
                        net.carriers[kid] = GeometricCarrierSpec(
                            carrier_id=kid, carrier_type="LINE_3D", origin=pa_m.copy(), axis_or_normal=e_v.copy(), member_curve_ids=[next_cid]
                        )
                        claimed_by_rect.add(next_cid)
                        next_cid += 1
                        total_muntins += 1
                        wrec["v_bars"].append(ut_cand)

            for i in range(rescue_first_id, next_cid):
                net.curves[i].metadata["canonical_family_id"] = wrec["family_id"]

        # ============================================================================================================
        # STAGE C: ORTHOGONAL SCAFFOLD ALIGNMENT, COLLINEAR MERGING & 90-DEG CORNER SNAPPING FOR EXTERIOR WALL LINES
        # (Preserves & sharpens protruding windowsills, twin narrow slit windows, stepped gables, dormers & cornices!)
        # ============================================================================================================
        plane_end_id = next_cid
        verified = is_vertical_wall and len(window_fit_records) >= 2
        for i in range(plane_first_id, next_cid):
            c = net.curves[i]
            c.canonical_subtype = ARCHITECTURAL_APERTURE if verified else PLANAR_FRAME
            c.metadata.update(canonical_subtype=c.canonical_subtype, plane_id=pl_idx)
        if not verified:
            continue
        surv_h: list[int] = []
        surv_v: list[int] = []
        cos_9_5 = math.cos(math.radians(9.5))
        snap_orig: list[tuple[np.ndarray, np.ndarray]] = []
        snap_new: list[tuple[np.ndarray, np.ndarray]] = []
        snap_meta: list[tuple[int, str]] = []

        for sv in facade_segs_uv:
            cid_s = sv["cid"]
            if cid_s in retired_cids or cid_s in claimed_by_rect or cid_s not in net.curves:
                continue
            c_obj = net.curves[cid_s]
            p0_c, p1_c = c_obj.control_points[0], c_obj.control_points[-1]
            d_c = p1_c - p0_c
            ln_c = float(np.linalg.norm(d_c))
            if ln_c < 3.8 * p_med:
                continue
            du_a = abs(float((d_c / ln_c) @ e_u))
            dv_a = abs(float((d_c / ln_c) @ e_v))
            mid_c = 0.5 * (p0_c + p1_c)
            if du_a >= cos_9_5:
                sgn = 1.0 if float(d_c @ e_u) >= 0 else -1.0
                snap_orig.append((p0_c, p1_c))
                snap_new.append((mid_c - 0.5 * ln_c * sgn * e_u, mid_c + 0.5 * ln_c * sgn * e_u))
                snap_meta.append((cid_s, "H"))
            elif dv_a >= cos_9_5:
                sgn = 1.0 if float(d_c @ e_v) >= 0 else -1.0
                snap_orig.append((p0_c, p1_c))
                snap_new.append((mid_c - 0.5 * ln_c * sgn * e_v, mid_c + 0.5 * ln_c * sgn * e_v))
                snap_meta.append((cid_s, "V"))

        snapped_tcost: dict[int, float] = {}
        if snap_new:
            qo = _score_segments_batch(snap_orig, n_s=10)
            qn = _score_segments_batch(snap_new, n_s=10)
            for idx_m, (cid_m, ori_m) in enumerate(snap_meta):
                if (
                    qn["fsv_bad"][idx_m] == 0.0
                    and qn["hull_bad"][idx_m] == 0.0
                    and float(qn["tcost"][idx_m]) <= float(qo["tcost"][idx_m]) + 0.18
                ):
                    c_obj = net.curves[cid_m]
                    pa_n, pb_n = snap_new[idx_m]
                    if c_obj.primitive_type != "LINE_3D":
                        c_obj.primitive_type = "LINE_3D"
                        c_obj.control_points = np.vstack([pa_n, pb_n]).astype(np.float64)
                        c_obj.knots = clamped_uniform_knots(2, 1)
                        c_obj.degree = 1
                        if c_obj.ribbon is not None and c_obj.ribbon.control_normals is not None:
                            c_obj.ribbon.control_normals = np.vstack([n_w, n_w])
                    else:
                        c_obj.control_points[0] = pa_n
                        c_obj.control_points[-1] = pb_n
                    if c_obj.start_node_id in net.nodes and net.nodes[c_obj.start_node_id].degree <= 1:
                        net.nodes[c_obj.start_node_id].position = pa_n.copy()
                    if c_obj.end_node_id in net.nodes and net.nodes[c_obj.end_node_id].degree <= 1:
                        net.nodes[c_obj.end_node_id].position = pb_n.copy()
                    snapped_tcost[cid_m] = float(qn["tcost"][idx_m])
                    if ori_m == "H":
                        surv_h.append(cid_m)
                    else:
                        surv_v.append(cid_m)

        # Retire erroneous cross-window horizontal/vertical bridge artifacts that cut straight across >= 1 window interior
        # AND extend into exterior brick piers!
        if window_fit_records:
            for sv in facade_segs_uv:
                cid_x = sv["cid"]
                if cid_x in retired_cids or cid_x in claimed_by_rect or cid_x not in net.curves:
                    continue
                cross_wins = 0
                for wr in window_fit_records:
                    if abs(sv["w"] - wr["w"]) > 10.0 * p_med:
                        continue
                    if sv["orient"] == "H" and (wr["v0"] + 3.0 * p_med <= sv["v_mid"] <= wr["v1"] - 3.0 * p_med):
                        ov_u = min(sv["u_max"], wr["u1"]) - max(sv["u_min"], wr["u0"])
                        if ov_u >= 0.45 * (wr["u1"] - wr["u0"]) and (sv["u_max"] - sv["u_min"]) >= 1.35 * (wr["u1"] - wr["u0"]):
                            cross_wins += 1
                if cross_wins >= 1:
                    retired_cids.add(cid_x)

        # Batched GPU collinear merging along exterior planar rails (`< 0.3s` per plane instead of sequential GPU calls!)
        def _crosses_window_interior(pm0: np.ndarray, pm1: np.ndarray, is_vert: bool) -> bool:
            u_a, u_b = min(float(pm0 @ e_u), float(pm1 @ e_u)), max(float(pm0 @ e_u), float(pm1 @ e_u))
            v_a, v_b = min(float(pm0 @ e_v), float(pm1 @ e_v)), max(float(pm0 @ e_v), float(pm1 @ e_v))
            w_m = 0.5 * float((pm0 + pm1) @ n_w)
            for wr in window_fit_records:
                if abs(w_m - wr["w"]) > 9.0 * p_med:
                    continue
                if not is_vert and (wr["v0"] + 2.5 * p_med <= 0.5 * (v_a + v_b) <= wr["v1"] - 2.5 * p_med):
                    if min(u_b, wr["u1"] - 1.5 * p_med) > max(u_a, wr["u0"] + 1.5 * p_med):
                        return True
                elif is_vert and (wr["u0"] + 2.5 * p_med <= 0.5 * (u_a + u_b) <= wr["u1"] - 2.5 * p_med):
                    if min(v_b, wr["v1"] - 1.5 * p_med) > max(v_a, wr["v0"] + 1.5 * p_med):
                        return True
            return False

        def _merge_collinear_exterior(cids_ori: list[int], is_vert: bool) -> list[int]:
            nonlocal total_collinear_merged
            ax_main = e_v if is_vert else e_u
            ax_perp = e_u if is_vert else e_v
            active_list = [cid for cid in cids_ori if cid in net.curves and cid not in retired_cids]
            for _ in range(5):
                if len(active_list) < 2:
                    break
                recs = []
                for cid_i in active_list:
                    c_i = net.curves[cid_i]
                    p0_i, p1_i = c_i.control_points[0], c_i.control_points[-1]
                    s0_i = min(float(p0_i @ ax_main), float(p1_i @ ax_main))
                    s1_i = max(float(p0_i @ ax_main), float(p1_i @ ax_main))
                    perp_i = 0.5 * float((p0_i + p1_i) @ ax_perp)
                    w_i = 0.5 * float((p0_i + p1_i) @ n_w)
                    recs.append((perp_i, s0_i, s1_i, w_i, cid_i))
                recs.sort(key=lambda x: (x[0], x[1]))

                paired: set[int] = set()
                cand_merges: list[tuple[int, int, np.ndarray, np.ndarray, float]] = []
                cand_pairs_pts: list[tuple[np.ndarray, np.ndarray]] = []
                for ia_i in range(len(recs)):
                    perp_a, sa0, sa1, wa, ca_id = recs[ia_i]
                    if ca_id in paired:
                        continue
                    lna = max(sa1 - sa0, 1e-6)
                    for ib_i in range(ia_i + 1, len(recs)):
                        perp_b, sb0, sb1, wb, cb_id = recs[ib_i]
                        if perp_b - perp_a > 1.35 * p_med:
                            break
                        if cb_id in paired or abs(wa - wb) > 2.2 * p_med:
                            continue
                        if max(sa0, sb0) - min(sa1, sb1) > 2.8 * p_med:
                            continue
                        lnb = max(sb1 - sb0, 1e-6)
                        perp_m = (perp_a * lna + perp_b * lnb) / (lna + lnb)
                        wm = (wa * lna + wb * lnb) / (lna + lnb)
                        sm0, sm1 = min(sa0, sb0), max(sa1, sb1)
                        pm0 = _pt_uvw(perp_m, sm0, wm) if is_vert else _pt_uvw(sm0, perp_m, wm)
                        pm1 = _pt_uvw(perp_m, sm1, wm) if is_vert else _pt_uvw(sm1, perp_m, wm)
                        if _crosses_window_interior(pm0, pm1, is_vert):
                            continue
                        tc_lim_m = max(snapped_tcost.get(ca_id, 2.2), snapped_tcost.get(cb_id, 2.2)) + 0.16
                        cand_merges.append((ca_id, cb_id, pm0, pm1, tc_lim_m))
                        cand_pairs_pts.append((pm0, pm1))
                        paired.add(ca_id)
                        paired.add(cb_id)
                        break

                if not cand_merges:
                    break
                qm_batch = _score_segments_batch(cand_pairs_pts, n_s=10)
                any_merged = False
                for k_m, (ca_id, cb_id, pm0, pm1, tc_lim_m) in enumerate(cand_merges):
                    if qm_batch["fsv_bad"][k_m] == 0.0 and qm_batch["hull_bad"][k_m] == 0.0 and float(qm_batch["tcost"][k_m]) <= tc_lim_m:
                        ca = net.curves[ca_id]
                        ca.control_points[0] = pm0
                        ca.control_points[-1] = pm1
                        if ca.start_node_id in net.nodes and net.nodes[ca.start_node_id].degree <= 1:
                            net.nodes[ca.start_node_id].position = pm0.copy()
                        if ca.end_node_id in net.nodes and net.nodes[ca.end_node_id].degree <= 1:
                            net.nodes[ca.end_node_id].position = pm1.copy()
                        snapped_tcost[ca_id] = float(qm_batch["tcost"][k_m])
                        retired_cids.add(cb_id)
                        total_collinear_merged += 1
                        any_merged = True
                active_list = [cid for cid in active_list if cid not in retired_cids and cid in net.curves]
                if not any_merged:
                    break
            return active_list

        surv_h = _merge_collinear_exterior(surv_h, is_vert=False)
        surv_v = _merge_collinear_exterior(surv_v, is_vert=True)

        for cid_h in surv_h:
            ch = net.curves[cid_h]
            vh_y = float(0.5 * (ch.control_points[0] + ch.control_points[-1]) @ e_v)
            wh_z = float(0.5 * (ch.control_points[0] + ch.control_points[-1]) @ n_w)
            for cid_v in surv_v:
                cv = net.curves[cid_v]
                wv_z = float(0.5 * (cv.control_points[0] + cv.control_points[-1]) @ n_w)
                if abs(wh_z - wv_z) > 3.0 * p_med:
                    continue
                uv_x = float(0.5 * (cv.control_points[0] + cv.control_points[-1]) @ e_u)
                p_inter = _pt_uvw(uv_x, vh_y, 0.5 * (wh_z + wv_z))
                for eh in (0, -1):
                    if float(np.linalg.norm(ch.control_points[eh] - p_inter)) > 2.8 * p_med:
                        continue
                    for ev_i in (0, -1):
                        if float(np.linalg.norm(cv.control_points[ev_i] - p_inter)) <= 2.8 * p_med:
                            ch.control_points[eh] = p_inter.copy()
                            cv.control_points[ev_i] = p_inter.copy()
                            nid_c = next_nid
                            next_nid += 1
                            net.nodes[nid_c] = JunctionNode(node_id=nid_c, position=p_inter.copy(), kind="CORNER")
                            if eh == 0:
                                ch.start_node_id = nid_c
                            else:
                                ch.end_node_id = nid_c
                            if ev_i == 0:
                                cv.start_node_id = nid_c
                            else:
                                cv.end_node_id = nid_c
                            total_corners_90 += 1

        net.planar_patches.append(
            {
                "plane_id": pl_idx,
                "member_curve_ids": list(range(plane_first_id, plane_end_id)),
                "is_vertical_wall": True,
                "window_fit_records": len(window_fit_records),
                "normal": [float(x) for x in n_w],
                "axis_u": [float(x) for x in e_u],
                "axis_v": [float(x) for x in e_v],
            }
        )

    for r_cid in retired_cids:
        if r_cid not in claimed_by_rect:
            net.curves.pop(r_cid, None)
    net.sync_endpoints_from_nodes()
    net.rebuild_node_incidence()

    return {
        "dominant_planes": len(plane_normals),
        "rectangles_reconstructed": total_rects,
        "muntins_reconstructed": total_muntins,
        "arches_fitted": total_arches,
        "corners_snapped_90deg": total_corners_90,
        "collinear_merged": total_collinear_merged,
        "retired_window_fragments": len(retired_cids),
    }


def optimize_canonical_standard_shapes(
    net_in: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    *,
    preserve_supported_fine_details: bool = False,
    detail_evaluator: GPUViewFieldEvaluator | None = None,
    soft_scaffold_shapes: bool = False,
    soft_scaffold_rgbd_offsets: bool = False,
    soft_scaffold_track_first: bool = False,
    soft_scaffold_track_partial: bool = False,
    balanced_shapes: bool = False,
    purified_shapes: bool = False,
    generalized_shapes: bool = True,
    pre_g1_save_dir: Any | None = None,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Fit canonical scaffolds, optionally keeping supported detail outside their finite 3D coverage."""
    soft_scaffold_shapes = soft_scaffold_shapes or soft_scaffold_rgbd_offsets
    soft_scaffold_track_partial = soft_scaffold_track_partial or balanced_shapes or purified_shapes
    soft_scaffold_track_first = soft_scaffold_track_first or soft_scaffold_track_partial
    preserve_supported_fine_details = preserve_supported_fine_details or soft_scaffold_shapes or soft_scaffold_track_first
    if getattr(bundle, "eval_views", []):
        raise ValueError("Canonical optimization requires training cameras only and eval_views=[].")
    training = {view.view_name: view for view in bundle.train_views}
    if len(training) != len(bundle.train_views) or any(v.split != "train" for v in training.values()):
        raise ValueError("Expected unique training cameras.")
    if detail_evaluator is None:
        detail_evaluator = evaluator
    for ev in (evaluator, detail_evaluator):
        if len(ev.views) != len({v.view_name for v in ev.views}):
            raise ValueError("Duplicate training cameras.")
        for view in ev.views:
            original = training.get(view.view_name)
            if (original is None or getattr(view, "split", None) != "train"
                    or not np.array_equal(original.w2c, view.w2c)
                    or any(getattr(original, key) != getattr(view, key)
                           for key in ("width", "height", "fx", "fy", "cx", "cy"))):
                raise ValueError("Expected the calibrated training cameras.")
    split = hashlib.sha256()
    for view in sorted(training.values(), key=lambda v: v.view_name):
        split.update(view.view_name.encode() + b"\0")
        split.update(np.asarray(view.w2c, dtype="<f8").tobytes())
        split.update(np.asarray([view.width, view.height, view.fx, view.fy, view.cx, view.cy], dtype="<f8").tobytes())

    def finish(result, stats):
        audit = validate_canonical_integrity(result)
        audit["source_intervals_preserved"] = stats.get("guide_installation", {}).get("source_intervals_preserved", 0)
        audit.update(camera_split_hash=split.hexdigest(), training_camera_count=len(training), eval_camera_count=0)
        if audit["stale_family_ids"]:
            raise ValueError("Stale canonical family membership after optimization.")
        stats["canonical_audit"] = audit
        if "h10_proposal_audit" in stats:
            from .canonical_generalized_proposals import structure_counts
            families, types = structure_counts(result)
            stats["h10_proposal_audit"].update(audit, unique_structures=families,
                                               unique_subtypes=types, rigid_fallbacks=audit["preserved_count"])
        result.metadata["canonical_shape_optimization"] = stats
        return result, stats

    net = copy.deepcopy(net_in)
    p_med = bundle.median_pixel_scale
    before_curves = len(net.curves)

    if purified_shapes:
        from .canonical_detail_evidence import CanonicalDetailEvidence
        from .cole_line_taxonomy import _validate_training_only_views, classify_cole_line_categories, summarize_cole_grades
        from .fragment_purifier import _install_observation_fitted_guides, purify_fragmented_curve_network
        from .g1_boundary_optimizer import optimize_g1_outer_boundaries
        from .g2_wireframe_optimizer import optimize_g2_structural_wireframe
        from .g3_sculptural_optimizer import optimize_g3_sculptural_curves
        from .g4_g5_detail_optimizer import optimize_g4_g5_detail_tiers
        from .observed_track_refinement import refine_observation_tracks

        _validate_training_only_views(bundle, evaluator)
        _validate_training_only_views(bundle, detail_evaluator)
        if generalized_shapes and detail_evaluator is evaluator and not all(
                getattr(v, "is_original_c2l_build", False) for v in evaluator.views):
            raise ValueError("Generalized fitting requires original training RGB edges in detail_evaluator.")
        evidence = CanonicalDetailEvidence(detail_evaluator, pixel_scale=p_med)
        guides = copy.deepcopy(net_in)
        rev_stats = _optimize_coaxial_revolution_rings(guides, bundle, evaluator, p_med=p_med)
        validated = [] if generalized_shapes else None
        rect_stats = _optimize_planar_rectangles_and_grids(
            guides, bundle, evaluator, p_med=p_med, validated_faces=validated)
        if generalized_shapes:
            from .canonical_generalized_proposals import build_generalized_guides
            guides, competition = build_generalized_guides(net_in, guides, evidence, p_med, validated)
            if competition["rolled_back_legacy"]:
                for key in ("corners_snapped_90deg", "collinear_merged", "retired_window_fragments"):
                    rect_stats[key] = 0

        # Build clean non-canonical context network (superseded window/pot fragment clouds already retired)
        context_net = copy.deepcopy(guides)
        for g_cid in [k for k, c in context_net.curves.items() if is_certified_structural_anchor(c)]:
            del context_net.curves[g_cid]
        context_net.rebuild_node_incidence()
        for nid_o in [k for k, nd in context_net.nodes.items() if len(nd.incident) == 0]:
            del context_net.nodes[nid_o]

        tracks = refine_observation_tracks(context_net, evidence, p_med, allow_partial=True)
        guide_fit_stats = _install_observation_fitted_guides(
            context_net, guides, evidence, p_med, source_net_for_lanes=net_in,
            geometry_evidence=CanonicalDetailEvidence(evaluator, pixel_scale=p_med),
        )
        purified_net, purify_stats = purify_fragmented_curve_network(
            context_net, evidence, p_med, guides=context_net
        )
        cole_stats = classify_cole_line_categories(
            purified_net,
            bundle,
            evaluator,
            evaluator.device,
            detail_evaluator=detail_evaluator,
        )
        if pre_g1_save_dir is not None:
            from .schema import resolve_safe_path

            purified_net.save_package(resolve_safe_path(pre_g1_save_dir), include_derived=False)
        g1_opt_stats = optimize_g1_outer_boundaries(
            purified_net,
            bundle,
            evaluator,
            evaluator.device,
        )
        g2_opt_stats = optimize_g2_structural_wireframe(
            purified_net, bundle, evaluator, evaluator.device, detail_evaluator=detail_evaluator
        )
        g3_opt_stats = optimize_g3_sculptural_curves(
            purified_net, bundle, evaluator, evaluator.device, detail_evaluator=detail_evaluator
        )
        detail_stats = optimize_g4_g5_detail_tiers(
            purified_net, bundle, evaluator, evaluator.device, detail_evaluator=detail_evaluator
        )
        purified_net.metadata["g2_wireframe_optimization"] = g2_opt_stats
        purified_net.metadata["g3_sculptural_optimization"] = g3_opt_stats
        purified_net.metadata["g4_g5_detail_optimization"] = detail_stats
        cole_stats["g2_wireframe_optimization"] = g2_opt_stats
        cole_stats["g3_sculptural_optimization"] = g3_opt_stats
        cole_stats["g4_g5_detail_optimization"] = detail_stats
        cole_stats.update(summarize_cole_grades(purified_net))
        cole_stats["g1_boundary_optimization"] = g1_opt_stats
        purified_net.metadata["cole_line_taxonomy"] = cole_stats
        stats = {
            "before_curves": before_curves,
            "after_curves": len(purified_net.curves),
            "coaxial_and_circles": rev_stats,
            "planar_rectangles_and_grids": rect_stats,
            "track_refinement": tracks,
            "guide_installation": guide_fit_stats,
            "purification": purify_stats,
            "cole_line_taxonomy": cole_stats,
            "g1_boundary_optimization": g1_opt_stats,
            "g2_wireframe_optimization": g2_opt_stats,
            "g3_sculptural_optimization": g3_opt_stats,
            "g4_g5_detail_optimization": detail_stats,
        }
        if generalized_shapes:
            stats["h10_proposal_audit"] = competition
        return finish(purified_net, stats)

    if soft_scaffold_track_first:
        from .canonical_detail_evidence import CanonicalDetailEvidence
        from .observed_track_refinement import refine_observation_tracks

        evidence = CanonicalDetailEvidence(detail_evaluator, pixel_scale=p_med)
        tracks = refine_observation_tracks(net, evidence, p_med, allow_partial=soft_scaffold_track_partial)
        stats = {"before_curves": before_curves, "after_curves": len(net.curves), "track_refinement": tracks}
        if balanced_shapes:
            from .balanced_shape_refinement import refine_balanced_shapes

            guides = copy.deepcopy(net_in)
            _optimize_coaxial_revolution_rings(guides, bundle, evaluator, p_med=p_med)
            _optimize_planar_rectangles_and_grids(guides, bundle, evaluator, p_med=p_med)
            stats["balanced_refinement"] = refine_balanced_shapes(net, guides, evidence, p_med)
            stats["after_curves"] = len(net.curves)
        return finish(net, stats)

    rev_stats = _optimize_coaxial_revolution_rings(net, bundle, evaluator, p_med=p_med)
    rect_stats = _optimize_planar_rectangles_and_grids(net, bundle, evaluator, p_med=p_med)

    detail_stats, soft_stats = None, None
    if preserve_supported_fine_details:
        from .canonical_detail_evidence import CanonicalDetailEvidence
        from .canonical_detail_preservation import preserve_supported_intervals

        evidence = CanonicalDetailEvidence(detail_evaluator, pixel_scale=p_med)
        if soft_scaffold_shapes:
            from .canonical_soft_refinement import refine_observed_shapes

            soft_stats = refine_observed_shapes(
                net_in, net, evidence, p_med, allow_rgbd_offsets=soft_scaffold_rgbd_offsets)
        detail_stats = preserve_supported_intervals(net_in, net, evidence, p_med)

    after_curves = len(net.curves)
    stats = {
        "before_curves": before_curves,
        "after_curves": after_curves,
        "coaxial_and_circles": rev_stats,
        "planar_rectangles_and_grids": rect_stats,
    }
    if detail_stats is not None:
        stats["detail_preservation"] = detail_stats
    if soft_stats is not None:
        stats["soft_scaffold_refinement"] = soft_stats
    return finish(net, stats)
