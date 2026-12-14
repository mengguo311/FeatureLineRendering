"""Stage 2: Universal overcomplete carrier proposals + global submodular MDL set-cover selection."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .multimodal_data import MultiModalSceneBundle
from .schema import (
    GeometricCarrierSpec,
    ParametricCurvePrimitive,
    circular_arc_geometry_from_3pt,
    clamped_uniform_knots,
    fit_circular_arc_to_polyline,
    fit_clamped_bspline_to_polyline,
)
from .stage1_epipolar_triangulate import ConsolidatedRidgeChain, GPUViewFieldEvaluator, _compute_polyline_tangents


@dataclass
class _CandidateProposal:
    """Single or paired (closed-circle) candidate in the universal MDL set-cover pool."""

    cand_id: int
    source: str  # "ATOMIC", "MERGED_LINE", "MERGED_ARC", "CLOSED_CIRCLE", "G1_SPLINE", "TRIMMED_TAIL"
    carrier_type: str  # "LINE_3D", "CIRCLE_3D", "ARC_3D", "CUBIC_BSPLINE_3D"
    primitives: list[ParametricCurvePrimitive]  # 1 primitive, or 2 antipodal 180-deg arcs for CLOSED_CIRCLE
    origin: np.ndarray
    axis_or_normal: np.ndarray
    radius: float
    is_closed_loop: bool
    dof_cost: float
    obs_indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    obs_utilities: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    gap_bonus: float = 0.0
    donor_ridge_ids: list[int] = field(default_factory=list)


def _atomic_primitive_for_ridge(ridge: ConsolidatedRidgeChain) -> tuple[ParametricCurvePrimitive, str, np.ndarray, np.ndarray, float]:
    pts = ridge.points_3d
    p = max(ridge.pixel_scale, 1e-5)
    role = "SILHOUETTE_DEPTH_JUMP" if ridge.is_silhouette_jump else "PRIMARY"

    ctrl_line, knots_line, deg_line, err_line = fit_clamped_bspline_to_polyline(pts, num_ctrl=2)
    if err_line <= 0.68 * p or len(pts) <= 3:
        vec = ctrl_line[-1] - ctrl_line[0]
        d_u = vec / max(float(np.linalg.norm(vec)), 1e-12)
        prim = ParametricCurvePrimitive(
            curve_id=-1,
            primitive_type="LINE_3D",
            control_points=ctrl_line,
            knots=knots_line,
            degree=deg_line,
            pixel_scale=p,
            role=role,
            supporting_views=list(ridge.supporting_views),
            source_parent_ids=list(ridge.source_parent_ids),
            confidence=ridge.confidence,
        )
        return prim, "LINE_3D", 0.5 * (ctrl_line[0] + ctrl_line[-1]), d_u, 0.0

    if len(pts) >= 4:
        ctrl_arc, err_arc, arc_meta = fit_circular_arc_to_polyline(pts, pin_endpoints=True)
        sagitta = (
            float(arc_meta["radius"]) * (1.0 - math.cos(0.5 * min(float(arc_meta["sweep_rad"]), math.pi)))
            if arc_meta.get("valid")
            else 0.0
        )
        # Universal Curvature SNR check: promote to ARC_3D only when sagitta >= 1.35p AND arc cuts line error by >= 40%!
        if (
            arc_meta.get("valid")
            and err_arc <= 0.62 * p
            and err_arc <= 0.60 * err_line
            and sagitta >= 1.35 * p
            and math.radians(15.0) <= arc_meta["sweep_rad"] <= math.radians(352.0)
            and 3.0 * p <= arc_meta["radius"] <= 180.0 * p
        ):
            prim = ParametricCurvePrimitive(
                curve_id=-1,
                primitive_type="ARC_3D",
                control_points=ctrl_arc,
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p,
                role=role,
                supporting_views=list(ridge.supporting_views),
                source_parent_ids=list(ridge.source_parent_ids),
                confidence=ridge.confidence,
            )
            return prim, "ARC_3D", arc_meta["center"], arc_meta["normal"], float(arc_meta["radius"])

    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    m_max = max(4, min(len(pts), min(24, int(np.ceil(length / (4.5 * p))) + 3)))
    best_ctrl, best_knots, best_deg = ctrl_line, knots_line, deg_line
    best_bic = (err_line / p) + 0.08 * 2

    for m in sorted({4, min(m_max, 6), min(m_max, 10), min(m_max, 16), m_max}):
        if m > len(pts):
            continue
        ctrl, knots, deg, max_err = fit_clamped_bspline_to_polyline(pts, num_ctrl=m, reg_smooth=2e-3)
        bic = (max_err / p) + 0.028 * m
        if max_err <= 0.52 * p:
            best_ctrl, best_knots, best_deg = ctrl, knots, deg
            break
        if bic < best_bic:
            best_bic = bic
            best_ctrl, best_knots, best_deg = ctrl, knots, deg

    prim_type = "LINE_3D" if len(best_ctrl) == 2 else "CUBIC_BSPLINE_3D"
    chord = best_ctrl[-1] - best_ctrl[0]
    d_u = chord / max(float(np.linalg.norm(chord)), 1e-12)
    prim = ParametricCurvePrimitive(
        curve_id=-1,
        primitive_type=prim_type,
        control_points=best_ctrl,
        knots=best_knots,
        degree=best_deg,
        pixel_scale=p,
        role=role,
        supporting_views=list(ridge.supporting_views),
        source_parent_ids=list(ridge.source_parent_ids),
        confidence=ridge.confidence,
    )
    return prim, prim_type, best_ctrl[0].copy(), d_u, 0.0


def _fit_irls_3d_line(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit weighted IRLS 3D line (origin, unit_dir) to N points."""
    w = weights / max(float(weights.sum()), 1e-12)
    origin = np.sum(w[:, None] * points, axis=0)
    centered = points - origin[None, :]
    cov = (centered * w[:, None]).T @ centered
    _, _, vt = np.linalg.svd(cov, full_matrices=False)
    direction = vt[0]
    direction /= max(float(np.linalg.norm(direction)), 1e-12)

    for _ in range(3):
        rel = points - origin[None, :]
        proj = (rel @ direction)[:, None] * direction[None, :]
        perp = np.linalg.norm(rel - proj, axis=1)
        scale = max(float(np.median(perp)) * 1.4826, 1e-5)
        huber = np.where(perp <= 1.5 * scale, 1.0, (1.5 * scale) / np.maximum(perp, 1e-9))
        w_eff = weights * huber
        w_eff /= max(float(w_eff.sum()), 1e-12)
        origin = np.sum(w_eff[:, None] * points, axis=0)
        centered = points - origin[None, :]
        cov = (centered * w_eff[:, None]).T @ centered
        _, _, vt = np.linalg.svd(cov, full_matrices=False)
        direction = vt[0]
        direction /= max(float(np.linalg.norm(direction)), 1e-12)

    return origin, direction


def _propose_collinear_line_carriers(
    ridges: list[ConsolidatedRidgeChain],
    atomic_types: list[str],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[list[_CandidateProposal], dict[str, Any]]:
    """Propose multi-hop IRLS 3D line carriers across occluded or junction-interrupted collinear segments."""
    line_items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for idx, (r, ptype) in enumerate(zip(ridges, atomic_types)):
        pts = r.points_3d
        chord = pts[-1] - pts[0]
        clen = float(np.linalg.norm(chord))
        if clen < 2.0 * p_med:
            continue
        d_u = chord / clen
        if ptype != "LINE_3D":
            # Also allow shallow arcs/splines that deviate <= 0.90p from their chord to participate in long line hypotheses!
            rel = pts - pts[0][None, :]
            perp = np.linalg.norm(rel - (rel @ d_u)[:, None] * d_u[None, :], axis=1)
            if float(np.max(perp)) > 0.90 * p_med:
                continue
        line_items.append((idx, pts[0], pts[-1], d_u, clen))

    if len(line_items) < 2:
        return [], {"line_donors": len(line_items), "merged_line_proposals": 0}

    mids = np.stack([0.5 * (a + b) for _, a, b, _, _ in line_items], axis=0)
    dirs = np.stack([d for _, _, _, d, _ in line_items], axis=0)
    lens = np.array([ln for _, _, _, _, ln in line_items], dtype=np.float64)
    starts = np.stack([a for _, a, _, _, _ in line_items], axis=0)
    ends = np.stack([b for _, _, b, _, _ in line_items], axis=0)

    # Query candidate neighbors around endpoints and midpoints
    ep_pts = np.concatenate([starts, ends, mids], axis=0)
    ep_owner = np.tile(np.arange(len(line_items), dtype=np.int32), 3)
    ep_tree = cKDTree(ep_pts)

    cos_col = float(np.cos(np.deg2rad(12.0)))
    adj: list[set[int]] = [set() for _ in range(len(line_items))]
    pairs = ep_tree.query_pairs(r=18.0 * p_med)
    for ia, ib in pairs:
        u = int(ep_owner[ia])
        v = int(ep_owner[ib])
        if u == v or v in adj[u]:
            continue
        if abs(float(np.dot(dirs[u], dirs[v]))) < cos_col:
            continue
        du, dv = dirs[u], dirs[v]
        if float(np.dot(du, dv)) < 0.0:
            dv = -dv
        d_avg = du + dv
        d_avg /= max(float(np.linalg.norm(d_avg)), 1e-12)
        origin_uv = 0.5 * (mids[u] + mids[v])

        # Check orthogonal offset of all 4 endpoints from common axis <= 1.65p
        four = np.stack([starts[u], ends[u], starts[v], ends[v]], axis=0) - origin_uv[None, :]
        proj_s = four @ d_avg
        perp_d = np.linalg.norm(four - proj_s[:, None] * d_avg[None, :], axis=1)
        if float(np.max(perp_d)) > 1.65 * p_med:
            continue

        su0, su1 = min(proj_s[0], proj_s[1]), max(proj_s[0], proj_s[1])
        sv0, sv1 = min(proj_s[2], proj_s[3]), max(proj_s[2], proj_s[3])
        gap = max(0.0, max(su0, sv0) - min(su1, sv1))
        if gap <= 16.0 * p_med:
            adj[u].add(v)
            adj[v].add(u)

    # Seed greedy RANSAC collinear tracks from longest segments (unbounded multi-hop along infinite 3D line!)
    used_in_track = np.zeros(len(line_items), dtype=bool)
    raw_tracks: list[tuple[np.ndarray, np.ndarray, list[tuple[float, float, int]]]] = []
    cos_track = float(np.cos(np.deg2rad(10.0)))
    for seed_u in np.argsort(-lens):
        u = int(seed_u)
        if used_in_track[u] or not adj[u]:
            continue
        # Connected component BFS along collinear adjacency, strictly filtered to the running IRLS 3D axis (<= 1.08p)
        visited = {u}
        frontier = [u]
        seed_origin = mids[u].copy()
        seed_axis = dirs[u].copy()
        for _ in range(16):
            nxt_f = []
            for cur_n in frontier:
                for nb in adj[cur_n]:
                    if nb in visited or abs(float(np.dot(seed_axis, dirs[nb]))) < cos_track:
                        continue
                    rel_ep = np.stack([starts[nb], ends[nb]], axis=0) - seed_origin[None, :]
                    perp_ep = np.linalg.norm(rel_ep - (rel_ep @ seed_axis)[:, None] * seed_axis[None, :], axis=1)
                    if float(np.max(perp_ep)) <= 1.20 * p_med:
                        visited.add(nb)
                        nxt_f.append(nb)
            if not nxt_f:
                break
            pts_tmp = np.concatenate([ridges[line_items[m][0]].points_3d for m in sorted(visited)], axis=0)
            wts_tmp = np.concatenate(
                [np.full(len(ridges[line_items[m][0]].points_3d), max(ridges[line_items[m][0]].confidence, 1.0)) for m in sorted(visited)]
            )
            seed_origin, seed_axis = _fit_irls_3d_line(pts_tmp, wts_tmp)
            frontier = nxt_f

        cand_members = sorted(visited)
        pts_cat = np.concatenate([ridges[line_items[m][0]].points_3d for m in cand_members], axis=0)
        wts_cat = np.concatenate(
            [np.full(len(ridges[line_items[m][0]].points_3d), max(ridges[line_items[m][0]].confidence, 1.0)) for m in cand_members]
        )
        origin, axis = _fit_irls_3d_line(pts_cat, wts_cat)

        # Keep members whose 90th-percentile perpendicular distance to IRLS line <= 1.05p (never merges parallel lines!)
        inlier_members: list[int] = []
        for m in cand_members:
            r_pts = ridges[line_items[m][0]].points_3d
            rel = r_pts - origin[None, :]
            perp = np.linalg.norm(rel - (rel @ axis)[:, None] * axis[None, :], axis=1)
            if float(np.percentile(perp, 90)) <= 1.05 * p_med and abs(float(np.dot(dirs[m], axis))) >= cos_track:
                inlier_members.append(m)

        if len(inlier_members) < 2:
            continue

        pts_in = np.concatenate([ridges[line_items[m][0]].points_3d for m in inlier_members], axis=0)
        wts_in = np.concatenate(
            [np.full(len(ridges[line_items[m][0]].points_3d), max(ridges[line_items[m][0]].confidence, 1.0)) for m in inlier_members]
        )
        origin, axis = _fit_irls_3d_line(pts_in, wts_in)

        intervals: list[tuple[float, float, int]] = []
        for m in inlier_members:
            used_in_track[m] = True
            rid = line_items[m][0]
            s_vals = (ridges[rid].points_3d - origin[None, :]) @ axis
            intervals.append((float(s_vals.min()), float(s_vals.max()), rid))
        intervals.sort(key=lambda x: x[0])
        raw_tracks.append((origin, axis, intervals))

    if not raw_tracks:
        return [], {"line_donors": len(line_items), "merged_line_proposals": 0}

    # Merge overlapping intervals within each track, then batch-verify internal gaps on GPU!
    gap_queries: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    merged_track_runs: list[tuple[np.ndarray, np.ndarray, list[tuple[float, float, list[int]]]]] = []
    for t_idx, (origin, axis, intervals) in enumerate(raw_tracks):
        coalesced: list[tuple[float, float, list[int]]] = []
        for s0, s1, rid in intervals:
            if coalesced and s0 <= coalesced[-1][1] + 1.2 * p_med:
                prev_s0, prev_s1, prev_rids = coalesced[-1]
                coalesced[-1] = (prev_s0, max(prev_s1, s1), prev_rids + [rid])
            else:
                coalesced.append((s0, s1, [rid]))
        merged_track_runs.append((origin, axis, coalesced))
        for g_i in range(len(coalesced) - 1):
            a_end = coalesced[g_i][1]
            b_start = coalesced[g_i + 1][0]
            gap_len = b_start - a_end
            if 0.0 < gap_len <= 16.0 * p_med:
                n_g = max(4, int(math.ceil(gap_len / (0.5 * p_med))) + 1)
                s_smp = np.linspace(a_end + 0.1 * gap_len, b_start - 0.1 * gap_len, n_g)
                g_pts = origin[None, :] + s_smp[:, None] * axis[None, :]
                g_tng = np.repeat(axis[None, :], n_g, axis=0)
                gap_queries.append((t_idx, g_i, g_pts, g_tng))

    gap_pass: dict[tuple[int, int], tuple[bool, float]] = {}
    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))
    if gap_queries:
        all_g_pts = np.concatenate([q[2] for q in gap_queries], axis=0)
        all_g_tng = np.concatenate([q[3] for q in gap_queries], axis=0)
        q_res = evaluator.query_points(all_g_pts, pixel_scale=p_med, tangents_world=all_g_tng)
        off = 0
        for t_idx, g_i, g_pts, _ in gap_queries:
            m = len(g_pts)
            sl = slice(off, off + m)
            off += m
            gap_len_p = float(np.linalg.norm(g_pts[-1] - g_pts[0]) / max(p_med, 1e-6))
            no_sky = float(q_res["hull_viol_rate"][sl].max()) <= 0.055
            no_fsv = int(q_res["free_space_viol"][sl].max()) <= max_fsv
            sup = q_res["tang_edge_support_cnt"][sl] >= 2
            direct_frac = float(np.mean(sup))
            # Require direct multi-view tangent-edge evidence across line gaps (never tunnel blindly through solid walls!)
            ok = no_sky and no_fsv and (
                (gap_len_p <= 2.8 and float(q_res["tang_edge_cost_mean"][sl].mean()) <= 2.45 and direct_frac >= 0.45)
                or (gap_len_p <= 7.5 and direct_frac >= 0.78 and float(q_res["tang_edge_cost_mean"][sl].max()) <= 2.65)
            )
            bonus = float(np.sum(sup) * 0.45) if ok else 0.0
            gap_pass[(t_idx, g_i)] = (ok, bonus)

    proposals: list[_CandidateProposal] = []
    for t_idx, (origin, axis, coalesced) in enumerate(merged_track_runs):
        i = 0
        while i < len(coalesced):
            s_lo, s_hi, donor_rids = coalesced[i][0], coalesced[i][1], list(coalesced[i][2])
            tot_bonus = 0.0
            j = i
            while j + 1 < len(coalesced):
                ok, b_val = gap_pass.get((t_idx, j), (False, 0.0))
                if not ok:
                    break
                s_hi = max(s_hi, coalesced[j + 1][1])
                donor_rids.extend(coalesced[j + 1][2])
                tot_bonus += b_val
                j += 1
            if len(donor_rids) >= 2 and (s_hi - s_lo) >= 3.0 * p_med:
                p0 = origin + s_lo * axis
                p1 = origin + s_hi * axis
                views = sorted({v for rid in donor_rids for v in ridges[rid].supporting_views})
                pids = sorted({pid for rid in donor_rids for pid in ridges[rid].source_parent_ids})
                conf = float(np.mean([ridges[rid].confidence for rid in donor_rids]))
                prim = ParametricCurvePrimitive(
                    curve_id=-1,
                    primitive_type="LINE_3D",
                    control_points=np.vstack([p0, p1]),
                    knots=clamped_uniform_knots(2, 1),
                    degree=1,
                    pixel_scale=p_med,
                    role="PRIMARY",
                    supporting_views=views,
                    source_parent_ids=pids,
                    confidence=conf,
                )
                proposals.append(
                    _CandidateProposal(
                        cand_id=-1,
                        source="MERGED_LINE",
                        carrier_type="LINE_3D",
                        primitives=[prim],
                        origin=0.5 * (p0 + p1),
                        axis_or_normal=axis.copy(),
                        radius=0.0,
                        is_closed_loop=False,
                        dof_cost=4.0,
                        gap_bonus=tot_bonus,
                        donor_ridge_ids=donor_rids,
                    )
                )
            i = j + 1

    return proposals, {"line_donors": len(line_items), "merged_line_proposals": len(proposals)}


def _fit_6dof_circle_to_points(
    points: np.ndarray, init_center: np.ndarray, init_normal: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit exact 3D circle (center, normal, e1, e2, radius, p90_err) to points."""
    centroid = points.mean(axis=0)
    centered = points - centroid[None, :]
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    if len(vt) < 3 or s_vals[1] < 1e-8:
        return init_center, init_normal, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 0.0, 1e9
    e1, e2, normal = vt[0], vt[1], vt[2]
    if float(np.dot(normal, init_normal)) < 0.0:
        normal = -normal
        e2 = -e2

    xy = np.column_stack([centered @ e1, centered @ e2])
    A = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(points))])
    sol, _, rank, _ = np.linalg.lstsq(A, xy[:, 0] ** 2 + xy[:, 1] ** 2, rcond=None)
    if rank < 3:
        return init_center, normal, e1, e2, 0.0, 1e9
    cx, cy, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r_sq = c0 + cx * cx + cy * cy
    if r_sq <= 1e-10:
        return init_center, normal, e1, e2, 0.0, 1e9
    radius = math.sqrt(r_sq)
    for _ in range(4):
        dx, dy = xy[:, 0] - cx, xy[:, 1] - cy
        dist = np.hypot(dx, dy)
        if np.any(dist < 1e-8):
            break
        res = dist - radius
        scale = max(float(np.median(np.abs(res))) * 1.4826, 1e-5)
        w = np.where(np.abs(res) <= 1.8 * scale, 1.0, (1.8 * scale) / np.maximum(np.abs(res), 1e-9))
        J = np.column_stack([-dx / dist, -dy / dist, -np.ones(len(points))])
        step, _, _, _ = np.linalg.lstsq(J * w[:, None], -(res * w), rcond=None)
        cx += float(step[0])
        cy += float(step[1])
        radius = max(1e-6, radius + float(step[2]))

    center = centroid + cx * e1 + cy * e2
    rel = points - center[None, :]
    z_oop = rel @ normal
    rho = np.hypot(rel @ e1, rel @ e2)
    err_3d = np.hypot(rho - radius, z_oop)
    return center, normal, e1, e2, float(radius), float(np.percentile(err_3d, 90))


def _discover_polygonal_chord_chain_arcs(
    ridges: list[ConsolidatedRidgeChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[list[_CandidateProposal], list[dict[str, Any]]]:
    """Universal differential-geometry chord-chain proposer: recovers circular arcs broken into short straight chords."""
    n_r = len(ridges)
    if n_r < 2:
        return [], []

    ep_pos = np.zeros((2 * n_r, 3), dtype=np.float64)
    ep_out_tng = np.zeros((2 * n_r, 3), dtype=np.float64)
    for i, r in enumerate(ridges):
        tng = _compute_polyline_tangents(r.points_3d)
        ep_pos[2 * i] = r.points_3d[0]
        ep_out_tng[2 * i] = -tng[0]
        ep_pos[2 * i + 1] = r.points_3d[-1]
        ep_out_tng[2 * i + 1] = tng[-1]

    tree = cKDTree(ep_pos)
    pairs = tree.query_pairs(r=3.2 * p_med)
    cos_min = float(np.cos(np.deg2rad(42.0)))

    cand_links: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
    for ea, eb in pairs:
        ra, rb = ea // 2, eb // 2
        if ra == rb:
            continue
        pa, pb = ep_pos[ea], ep_pos[eb]
        ta, tb = ep_out_tng[ea], ep_out_tng[eb]
        # Outward tangents ta, tb meet smoothly/polygonally when dot(ta, -tb) >= cos(42 deg)
        align = float(np.dot(ta, -tb))
        if align < cos_min:
            continue
        d = float(np.linalg.norm(pb - pa))
        if d > 1e-6:
            u_ab = (pb - pa) / d
            if float(np.dot(ta, u_ab)) < cos_min or float(np.dot(tb, -u_ab)) < cos_min:
                continue
        g_pts = np.linspace(pa, pb, 5)
        g_dir = ta - tb
        g_tng = np.repeat((g_dir / max(float(np.linalg.norm(g_dir)), 1e-9))[None, :], 5, axis=0)
        score = (d / p_med) + 2.5 * (1.0 - align)
        cand_links.append((score, ea, eb, g_pts, g_tng))

    if not cand_links:
        return [], []

    cand_links.sort(key=lambda x: x[0])
    q_g = evaluator.query_points(
        np.concatenate([c[3] for c in cand_links], axis=0),
        pixel_scale=p_med,
        tangents_world=np.concatenate([c[4] for c in cand_links], axis=0),
    )
    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))
    partner: dict[int, int] = {}
    for idx_l, (_, ea, eb, _, _) in enumerate(cand_links):
        if ea in partner or eb in partner:
            continue
        sl = slice(5 * idx_l, 5 * (idx_l + 1))
        if float(q_g["hull_viol_rate"][sl].max()) > 0.06 or int(q_g["free_space_viol"][sl].max()) > max_fsv:
            continue
        if float(q_g["tang_edge_cost_mean"][sl].mean()) > 2.50:
            continue
        partner[ea] = eb
        partner[eb] = ea

    visited_r = np.zeros(n_r, dtype=bool)
    arc_props: list[_CandidateProposal] = []
    extra_donors: list[dict[str, Any]] = []

    for r0 in range(n_r):
        if visited_r[r0] or ((2 * r0 not in partner) and (2 * r0 + 1 not in partner)):
            continue
        cur_r, cur_enter = r0, 0
        seen = {r0}
        while True:
            b_ep = 2 * cur_r + cur_enter
            if b_ep not in partner:
                break
            p_ep = partner[b_ep]
            p_r = p_ep // 2
            if p_r in seen:
                break
            seen.add(p_r)
            cur_r = p_r
            cur_enter = 1 - (p_ep % 2)

        chain_rids: list[int] = []
        pts_parts: list[np.ndarray] = []
        walk_r, enter_end = cur_r, cur_enter
        vis_loc: set[int] = set()
        while walk_r not in vis_loc and len(chain_rids) < 12:
            vis_loc.add(walk_r)
            visited_r[walk_r] = True
            chain_rids.append(walk_r)
            rp = ridges[walk_r].points_3d if enter_end == 0 else ridges[walk_r].points_3d[::-1]
            pts_parts.append(rp if not pts_parts else rp)
            ex_ep = 2 * walk_r + (1 - enter_end)
            if ex_ep not in partner:
                break
            nx_ep = partner[ex_ep]
            walk_r = nx_ep // 2
            enter_end = nx_ep % 2

        if len(chain_rids) < 2:
            continue
        pts_chain = np.concatenate(pts_parts, axis=0)
        if len(pts_chain) < 5:
            continue

        _, _, _, err_line = fit_clamped_bspline_to_polyline(pts_chain, num_ctrl=2)
        ctrl_arc, err_arc, meta = fit_circular_arc_to_polyline(pts_chain, pin_endpoints=True)
        sag = (
            float(meta["radius"]) * (1.0 - math.cos(0.5 * min(float(meta["sweep_rad"]), math.pi)))
            if meta.get("valid")
            else 0.0
        )
        if (
            meta.get("valid")
            and err_arc <= 0.78 * p_med
            and err_arc <= 0.56 * err_line
            and sag >= 1.30 * p_med
            and math.radians(16.0) <= meta["sweep_rad"] <= math.radians(352.0)
            and 3.0 * p_med <= meta["radius"] <= 175.0 * p_med
        ):
            views = sorted({v for rid in chain_rids for v in ridges[rid].supporting_views})
            pids = sorted({pid for rid in chain_rids for pid in ridges[rid].source_parent_ids})
            conf = float(np.mean([ridges[rid].confidence for rid in chain_rids]))
            prim = ParametricCurvePrimitive(
                curve_id=-1,
                primitive_type="ARC_3D",
                control_points=ctrl_arc,
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_med,
                role="PRIMARY",
                supporting_views=views,
                source_parent_ids=pids,
                confidence=conf,
            )
            arc_props.append(
                _CandidateProposal(
                    cand_id=-1,
                    source="MERGED_ARC",
                    carrier_type="ARC_3D",
                    primitives=[prim],
                    origin=meta["center"].copy(),
                    axis_or_normal=meta["normal"].copy(),
                    radius=float(meta["radius"]),
                    is_closed_loop=False,
                    dof_cost=5.5,
                    gap_bonus=0.45 * (len(chain_rids) - 1),
                    donor_ridge_ids=chain_rids,
                )
            )
            extra_donors.append(
                {
                    "rids": chain_rids,
                    "center": meta["center"],
                    "normal": meta["normal"],
                    "radius": float(meta["radius"]),
                    "sweep": float(meta["sweep_rad"]),
                    "arc_len": float(meta["radius"] * meta["sweep_rad"]),
                }
            )
    return arc_props, extra_donors


def _propose_cocircular_and_closed_ring_carriers(
    ridges: list[ConsolidatedRidgeChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[list[_CandidateProposal], dict[str, Any]]:
    """Universal 6-DoF co-planar circle & arc proposer with foreground-occlusion bridging (zero axis assumptions)."""
    chord_arc_props, chord_donors = _discover_polygonal_chord_chain_arcs(ridges, evaluator, p_med)
    arc_donors: list[dict[str, Any]] = list(chord_donors)
    for rid, r in enumerate(ridges):
        if len(r.points_3d) < 4:
            continue
        _, err_a, meta = fit_circular_arc_to_polyline(r.points_3d, pin_endpoints=False)
        sag_d = (
            float(meta["radius"]) * (1.0 - math.cos(0.5 * min(float(meta["sweep_rad"]), math.pi)))
            if meta.get("valid")
            else 0.0
        )
        if (
            meta.get("valid")
            and err_a <= 1.05 * p_med
            and sag_d >= 0.45 * p_med
            and float(meta["radius"] * meta["sweep_rad"]) >= 3.2 * p_med
            and math.radians(9.0) <= meta["sweep_rad"] <= math.radians(355.0)
            and 3.0 * p_med <= meta["radius"] <= 165.0 * p_med
        ):
            arc_donors.append(
                {
                    "rids": [rid],
                    "center": meta["center"],
                    "normal": meta["normal"],
                    "radius": float(meta["radius"]),
                    "sweep": float(meta["sweep_rad"]),
                    "arc_len": float(meta["radius"] * meta["sweep_rad"]),
                }
            )

    if not arc_donors:
        return chord_arc_props, {
            "arc_donors": 0,
            "chord_chain_arc_proposals": len(chord_arc_props),
            "merged_arc_proposals": len(chord_arc_props),
            "closed_circle_proposals": 0,
        }

    centers = np.stack([d["center"] for d in arc_donors], axis=0)
    normals = np.stack([d["normal"] for d in arc_donors], axis=0)
    radii = np.array([d["radius"] for d in arc_donors], dtype=np.float64)
    sweeps = np.array([d["sweep"] for d in arc_donors], dtype=np.float64)

    c_tree = cKDTree(centers)
    max_c_tol = max(4.5 * p_med, float(np.max(radii)) * 0.14)
    cand_pairs = c_tree.query_pairs(r=max_c_tol)
    cos_n = float(np.cos(np.deg2rad(11.0)))

    adj: list[set[int]] = [set() for _ in range(len(arc_donors))]
    for i, j in cand_pairs:
        if abs(float(np.dot(normals[i], normals[j]))) < cos_n:
            continue
        r_avg = 0.5 * (radii[i] + radii[j])
        if abs(radii[i] - radii[j]) > max(2.4 * p_med, 0.09 * r_avg):
            continue
        c_diff = centers[j] - centers[i]
        if float(np.linalg.norm(c_diff)) > max(3.2 * p_med, 0.11 * r_avg):
            continue
        # Co-planarity check: centers must lie in the same plane perpendicular to normal
        if abs(float(np.dot(c_diff, normals[i]))) > 2.2 * p_med:
            continue
        adj[i].add(j)
        adj[j].add(i)

    visited_d = np.zeros(len(arc_donors), dtype=bool)
    circle_models: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, list[int]]] = []
    order = np.argsort(-(sweeps * radii))
    for idx0 in order:
        u = int(idx0)
        if visited_d[u]:
            continue
        # Allow multi-arc clusters OR strong single wide arcs (sweep >= 85 deg) that may close into rings
        if not adj[u] and sweeps[u] < math.radians(85.0):
            continue
        comp = {u}
        frontier = [u]
        for _ in range(3):
            nxt = []
            for cur_n in frontier:
                for nb in adj[cur_n]:
                    if nb not in comp and abs(float(np.dot(normals[u], normals[nb]))) >= cos_n:
                        comp.add(nb)
                        nxt.append(nb)
            frontier = nxt
            if not frontier:
                break

        members = sorted(comp)
        member_rids = sorted({rid for m in members for rid in arc_donors[m]["rids"]})
        pts_all = np.concatenate([ridges[rid].points_3d for rid in member_rids], axis=0)
        c_fit, n_fit, e1, e2, r_fit, p90_err = _fit_6dof_circle_to_points(pts_all, centers[u], normals[u])
        if p90_err > 1.55 * p_med or not (3.0 * p_med <= r_fit <= 170.0 * p_med):
            continue
        inliers: list[int] = []
        for m in members:
            m_rids = arc_donors[m]["rids"]
            rp = np.concatenate([ridges[rid].points_3d for rid in m_rids], axis=0)
            rel = rp - c_fit[None, :]
            err_m = np.hypot(np.hypot(rel @ e1, rel @ e2) - r_fit, rel @ n_fit)
            if float(np.percentile(err_m, 85)) <= 1.5 * p_med:
                for rid in m_rids:
                    if rid not in inliers:
                        inliers.append(rid)
                visited_d[m] = True
        if len(inliers) >= 2 or (len(inliers) == 1 and sweeps[u] >= math.radians(190.0)):
            pts_in = np.concatenate([ridges[rid].points_3d for rid in inliers], axis=0)
            c_fit, n_fit, e1, e2, r_fit, p90_err = _fit_6dof_circle_to_points(pts_in, c_fit, n_fit)
            if p90_err <= 0.95 * p_med and 3.5 * p_med <= r_fit <= 170.0 * p_med:
                circle_models.append((c_fit, n_fit, e1, e2, r_fit, inliers))

    if not circle_models:
        return chord_arc_props, {
            "arc_donors": len(arc_donors),
            "chord_chain_arc_proposals": len(chord_arc_props),
            "merged_arc_proposals": len(chord_arc_props),
            "closed_circle_proposals": 0,
        }

    # Batch-evaluate all candidate circles at M_ang = 120 angular stations on GPU
    M_ang = 120
    thetas = np.linspace(0.0, 2.0 * math.pi, M_ang, endpoint=False, dtype=np.float64)
    ct = np.cos(thetas)[:, None]
    st = np.sin(thetas)[:, None]
    pts_batch, tng_batch = [], []
    for c_fit, _, e1, e2, r_fit, _ in circle_models:
        pts_c = c_fit[None, :] + r_fit * (ct * e1[None, :] + st * e2[None, :])
        tng_c = -st * e1[None, :] + ct * e2[None, :]
        pts_batch.append(pts_c)
        tng_batch.append(tng_c)

    q_circ = evaluator.query_points(
        np.concatenate(pts_batch, axis=0),
        pixel_scale=p_med,
        tangents_world=np.concatenate(tng_batch, axis=0),
    )

    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))
    proposals: list[_CandidateProposal] = []
    closed_cnt = 0
    arc_cnt = 0

    for c_i, (c_fit, n_fit, e1, e2, r_fit, donor_rids) in enumerate(circle_models):
        sl = slice(c_i * M_ang, (c_i + 1) * M_ang)
        h_viol = q_circ["hull_viol_rate"][sl]
        fsv = q_circ["free_space_viol"][sl]
        tsup = q_circ["tang_edge_support_cnt"][sl]
        occ = q_circ["occluded_cnt"][sl]
        tcost = q_circ["tang_edge_cost_mean"][sl]

        safe = (h_viol <= 0.055) & (fsv <= max_fsv)
        arc_direct = safe & (tsup >= 2) & (tcost <= 2.35)
        ring_direct = safe & (tsup >= 2) & (tcost <= 2.15)
        truly_occluded = safe & (occ >= 2) & (fsv == 0)
        bridgeable = safe & (arc_direct | truly_occluded | (tcost <= 2.40))

        views = sorted({v for rid in donor_rids for v in ridges[rid].supporting_views})
        pids = sorted({pid for rid in donor_rids for pid in ridges[rid].source_parent_ids})
        conf = float(np.mean([ridges[rid].confidence for rid in donor_rids]))

        # Measure angular sector occupancy of actual Stage 1 donor points around the 360-deg circle (36 x 10-deg bins)
        donor_pts = np.concatenate([ridges[rid].points_3d for rid in donor_rids], axis=0) - c_fit[None, :]
        donor_ang = np.mod(np.arctan2(donor_pts @ e2, donor_pts @ e1), 2.0 * math.pi)
        occupied_sectors = len(np.unique(np.floor(donor_ang / (2.0 * math.pi / 36.0)).astype(np.int32) % 36))

        # Bayesian visibility-normalized 360-deg closed-circle check:
        # Unoccluded stations must be >= 78% crisp circular edge hits, while foreground-occluded spans pass cleanly!
        unocc_mask = ~truly_occluded
        unocc_hit_rate = float(np.mean(ring_direct[unocc_mask])) if np.any(unocc_mask) else 0.0
        direct_frac = float(np.mean(ring_direct))
        explained_frac = float(np.mean(ring_direct | truly_occluded))
        if (
            r_fit >= 9.0 * p_med
            and occupied_sectors >= 15
            and direct_frac >= 0.48
            and unocc_hit_rate >= 0.78
            and explained_frac >= 0.88
            and float(np.mean(h_viol <= 0.065)) >= 0.96
            and float(np.mean(fsv <= max_fsv)) >= 0.95
        ):
            # Emit closed circle as two antipodal 180-deg exact ARC_3D halves in ONE joint MDL candidate!
            p_0 = c_fit + r_fit * e1
            p_90 = c_fit + r_fit * e2
            p_180 = c_fit - r_fit * e1
            p_270 = c_fit - r_fit * e2
            half1 = ParametricCurvePrimitive(
                curve_id=-1,
                primitive_type="ARC_3D",
                control_points=np.vstack([p_0, p_90, p_180]),
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_med,
                role="CLOSED_CIRCLE_ARC",
                supporting_views=views,
                source_parent_ids=pids,
                confidence=conf,
            )
            half2 = ParametricCurvePrimitive(
                curve_id=-1,
                primitive_type="ARC_3D",
                control_points=np.vstack([p_180, p_270, p_0]),
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_med,
                role="CLOSED_CIRCLE_ARC",
                supporting_views=views,
                source_parent_ids=pids,
                confidence=conf,
            )
            proposals.append(
                _CandidateProposal(
                    cand_id=-1,
                    source="CLOSED_CIRCLE",
                    carrier_type="CIRCLE_3D",
                    primitives=[half1, half2],
                    origin=c_fit.copy(),
                    axis_or_normal=n_fit.copy(),
                    radius=r_fit,
                    is_closed_loop=True,
                    dof_cost=6.0,
                    gap_bonus=float(np.sum(ring_direct) * 0.12),
                    donor_ridge_ids=donor_rids,
                )
            )
            closed_cnt += 1
            continue

        # Otherwise close short occluded/NMS gaps (<= 10 stations = 30 deg) on circular mask and emit valid merged ARC_3D spans
        if len(donor_rids) < 2:
            continue
        closed_mask = arc_direct.copy()
        doubled_b = np.concatenate([bridgeable, bridgeable])
        doubled_d = np.concatenate([arc_direct, arc_direct])
        for start_i in range(M_ang):
            if doubled_d[start_i] and not doubled_d[start_i + 1]:
                gap_w = 0
                while gap_w < 12 and not doubled_d[start_i + 1 + gap_w] and doubled_b[start_i + 1 + gap_w]:
                    gap_w += 1
                if 0 < gap_w <= 10 and doubled_d[start_i + 1 + gap_w]:
                    for k_fill in range(1, gap_w + 1):
                        closed_mask[(start_i + k_fill) % M_ang] = True

        if np.all(closed_mask):
            continue
        # Find circular runs of True in closed_mask
        first_false = int(np.flatnonzero(~closed_mask)[0])
        rolled = np.roll(closed_mask, -first_false)
        idx_true = np.flatnonzero(rolled)
        if len(idx_true) == 0:
            continue
        runs = np.split(idx_true, np.flatnonzero(np.diff(idx_true) != 1) + 1)
        for run in runs:
            if len(run) < 6:
                continue
            sw_rad = (len(run) - 1) * (2.0 * math.pi / M_ang)
            if sw_rad < math.radians(18.0) or sw_rad > math.radians(348.0) or r_fit * sw_rad < 4.0 * p_med:
                continue
            th0 = ((int(run[0]) + first_false) % M_ang) * (2.0 * math.pi / M_ang)
            th1 = th0 + sw_rad
            thm = 0.5 * (th0 + th1)
            ctrl_3 = np.vstack(
                [
                    c_fit + r_fit * (math.cos(th0) * e1 + math.sin(th0) * e2),
                    c_fit + r_fit * (math.cos(thm) * e1 + math.sin(thm) * e2),
                    c_fit + r_fit * (math.cos(th1) * e1 + math.sin(th1) * e2),
                ]
            )
            prim = ParametricCurvePrimitive(
                curve_id=-1,
                primitive_type="ARC_3D",
                control_points=ctrl_3,
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_med,
                role="PRIMARY",
                supporting_views=views,
                source_parent_ids=pids,
                confidence=conf,
            )
            proposals.append(
                _CandidateProposal(
                    cand_id=-1,
                    source="MERGED_ARC",
                    carrier_type="ARC_3D",
                    primitives=[prim],
                    origin=c_fit.copy(),
                    axis_or_normal=n_fit.copy(),
                    radius=r_fit,
                    is_closed_loop=False,
                    dof_cost=5.5,
                    gap_bonus=0.6,
                    donor_ridge_ids=donor_rids,
                )
            )
            arc_cnt += 1

    proposals = chord_arc_props + proposals
    return proposals, {
        "arc_donors": len(arc_donors),
        "chord_chain_arc_proposals": len(chord_arc_props),
        "merged_arc_proposals": arc_cnt + len(chord_arc_props),
        "closed_circle_proposals": closed_cnt,
    }


def _propose_g1_smooth_chains(
    ridges: list[ConsolidatedRidgeChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[list[_CandidateProposal], dict[str, Any]]:
    """Propose smooth G1 continuations across short endpoint gaps for curved freeform ridges."""
    n_r = len(ridges)
    if n_r < 2:
        return [], {"g1_spline_proposals": 0}

    ep_pos = np.zeros((2 * n_r, 3), dtype=np.float64)
    ep_out_tang = np.zeros((2 * n_r, 3), dtype=np.float64)
    for i, r in enumerate(ridges):
        tng = _compute_polyline_tangents(r.points_3d)
        ep_pos[2 * i] = r.points_3d[0]
        ep_out_tang[2 * i] = -tng[0]
        ep_pos[2 * i + 1] = r.points_3d[-1]
        ep_out_tang[2 * i + 1] = tng[-1]

    tree = cKDTree(ep_pos)
    pairs = tree.query_pairs(r=4.8 * p_med)
    cos_g1 = float(np.cos(np.deg2rad(26.0)))

    cand_links: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
    for ea, eb in pairs:
        ra, rb = ea // 2, eb // 2
        if ra == rb:
            continue
        pa, pb = ep_pos[ea], ep_pos[eb]
        ta, tb = ep_out_tang[ea], ep_out_tang[eb]
        d = float(np.linalg.norm(pb - pa))
        if d < 1e-6:
            if float(np.dot(ta, -tb)) < cos_g1:
                continue
            score = 1.0 - float(np.dot(ta, -tb))
        else:
            u_ab = (pb - pa) / d
            if float(np.dot(ta, u_ab)) < cos_g1 or float(np.dot(tb, -u_ab)) < cos_g1 or float(np.dot(ta, -tb)) < cos_g1:
                continue
            score = (d / p_med) + 2.0 * (2.0 - float(np.dot(ta, u_ab)) - float(np.dot(tb, -u_ab)))
        g_pts = np.linspace(pa, pb, 6)
        g_tng = np.repeat((ta - tb)[None, :] / max(float(np.linalg.norm(ta - tb)), 1e-9), 6, axis=0)
        cand_links.append((score, ea, eb, g_pts, g_tng))

    if not cand_links:
        return [], {"g1_spline_proposals": 0}

    cand_links.sort(key=lambda x: x[0])
    q_gaps = evaluator.query_points(
        np.concatenate([c[3] for c in cand_links], axis=0),
        pixel_scale=p_med,
        tangents_world=np.concatenate([c[4] for c in cand_links], axis=0),
    )
    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))

    ep_partner: dict[int, int] = {}
    for idx_l, (_, ea, eb, _, _) in enumerate(cand_links):
        if ea in ep_partner or eb in ep_partner:
            continue
        sl = slice(6 * idx_l, 6 * (idx_l + 1))
        if float(q_gaps["hull_viol_rate"][sl].max()) > 0.055 or int(q_gaps["free_space_viol"][sl].max()) > max_fsv:
            continue
        if float(q_gaps["tang_edge_cost_mean"][sl].mean()) > 2.55:
            continue
        ep_partner[ea] = eb
        ep_partner[eb] = ea

    visited_r = np.zeros(n_r, dtype=bool)
    proposals: list[_CandidateProposal] = []
    for r0 in range(n_r):
        if visited_r[r0]:
            continue
        if (2 * r0 not in ep_partner) and (2 * r0 + 1 not in ep_partner):
            continue
        # Walk backward to chain start if open
        cur_r, cur_enter_end = r0, 0
        seen_walk = {r0}
        while True:
            back_ep = 2 * cur_r + cur_enter_end
            if back_ep not in ep_partner:
                break
            prev_ep = ep_partner[back_ep]
            prev_r = prev_ep // 2
            if prev_r in seen_walk:
                break
            seen_walk.add(prev_r)
            cur_r = prev_r
            cur_enter_end = 1 - (prev_ep % 2)

        # Walk forward collecting ordered points
        chain_rids: list[int] = []
        pts_seq: list[np.ndarray] = []
        walk_r, enter_end = cur_r, cur_enter_end
        visited_local: set[int] = set()
        while walk_r not in visited_local and len(chain_rids) < 8:
            visited_local.add(walk_r)
            visited_r[walk_r] = True
            chain_rids.append(walk_r)
            r_pts = ridges[walk_r].points_3d if enter_end == 0 else ridges[walk_r].points_3d[::-1]
            if pts_seq and float(np.linalg.norm(pts_seq[-1][-1] - r_pts[0])) < 0.25 * p_med:
                pts_seq.append(r_pts[1:])
            else:
                pts_seq.append(r_pts)
            exit_ep = 2 * walk_r + (1 - enter_end)
            if exit_ep not in ep_partner:
                break
            nxt_ep = ep_partner[exit_ep]
            walk_r = nxt_ep // 2
            enter_end = nxt_ep % 2

        if len(chain_rids) < 2:
            continue
        merged_pts = np.concatenate(pts_seq, axis=0)
        if len(merged_pts) < 4:
            continue
        synth_ridge = ConsolidatedRidgeChain(
            ridge_id=-1,
            points_3d=merged_pts,
            pixel_scale=p_med,
            supporting_views=sorted({v for rid in chain_rids for v in ridges[rid].supporting_views}),
            source_parent_ids=sorted({pid for rid in chain_rids for pid in ridges[rid].source_parent_ids}),
            is_silhouette_jump=sum(1 for rid in chain_rids if ridges[rid].is_silhouette_jump) >= len(chain_rids) / 2.0,
            confidence=float(np.mean([ridges[rid].confidence for rid in chain_rids])),
        )
        prim, ctype, orig, ax, rad = _atomic_primitive_for_ridge(synth_ridge)
        dof = 4.0 if prim.primitive_type == "LINE_3D" else (5.5 if prim.primitive_type == "ARC_3D" else 2.2 * len(prim.control_points))
        proposals.append(
            _CandidateProposal(
                cand_id=-1,
                source="G1_SPLINE",
                carrier_type=ctype,
                primitives=[prim],
                origin=orig,
                axis_or_normal=ax,
                radius=rad,
                is_closed_loop=False,
                dof_cost=dof,
                gap_bonus=0.35 * (len(chain_rids) - 1),
                donor_ridge_ids=chain_rids,
            )
        )

    return proposals, {"g1_spline_proposals": len(proposals)}


def run_stage2_mdl_carrier_cover(
    ridges: list[ConsolidatedRidgeChain],
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
) -> tuple[dict[int, ParametricCurvePrimitive], dict[int, GeometricCarrierSpec], dict[str, Any]]:
    """Build overcomplete universal carrier pool and solve global submodular MDL set-cover."""
    p_med = bundle.median_pixel_scale
    if not ridges:
        return {}, {}, {"selected_carriers": 0}

    # 1. Build multi-view corroborated 3D edgel observation universe O
    obs_pts_list, obs_tng_list, obs_wt_list, obs_owner_list = [], [], [], []
    ridge_obs_slices: list[slice] = []
    cur_q = 0
    for rid, r in enumerate(ridges):
        pts = r.points_3d
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        tot_l = float(diffs.sum())
        n_q = max(3, int(math.ceil(tot_l / (0.85 * p_med))) + 1)
        cum = np.concatenate([[0.0], np.cumsum(diffs)])
        s_grid = np.linspace(0.0, max(tot_l, 1e-8), n_q)
        q_pts = np.column_stack([np.interp(s_grid, cum, pts[:, dim]) for dim in range(3)])
        q_tng = _compute_polyline_tangents(q_pts)
        w_val = float(np.clip(r.confidence, 1.6, 5.5))
        obs_pts_list.append(q_pts)
        obs_tng_list.append(q_tng)
        obs_wt_list.append(np.full(n_q, w_val, dtype=np.float64))
        obs_owner_list.append(np.full(n_q, rid, dtype=np.int32))
        ridge_obs_slices.append(slice(cur_q, cur_q + n_q))
        cur_q += n_q

    X_obs = np.concatenate(obs_pts_list, axis=0)
    T_obs = np.concatenate(obs_tng_list, axis=0)
    W_obs = np.concatenate(obs_wt_list, axis=0)
    obs_tree = cKDTree(X_obs)

    # 2. Generate overcomplete universal candidate pool P = Atomic + Merged Lines + Merged Arcs/Circles + G1 Splines
    pool: list[_CandidateProposal] = []
    atomic_types: list[str] = []
    for rid, r in enumerate(ridges):
        prim, ctype, orig, ax, rad = _atomic_primitive_for_ridge(r)
        atomic_types.append(prim.primitive_type)
        dof = 4.0 if prim.primitive_type == "LINE_3D" else (5.5 if prim.primitive_type == "ARC_3D" else 2.2 * len(prim.control_points))
        pool.append(
            _CandidateProposal(
                cand_id=-1,
                source="ATOMIC",
                carrier_type=ctype,
                primitives=[prim],
                origin=orig,
                axis_or_normal=ax,
                radius=rad,
                is_closed_loop=False,
                dof_cost=dof,
                donor_ridge_ids=[rid],
            )
        )

    line_props, line_st = _propose_collinear_line_carriers(ridges, atomic_types, evaluator, p_med)
    circ_props, circ_st = _propose_cocircular_and_closed_ring_carriers(ridges, evaluator, p_med)
    g1_props, g1_st = _propose_g1_smooth_chains(ridges, evaluator, p_med)
    pool.extend(line_props)
    pool.extend(circ_props)
    pool.extend(g1_props)

    # 3. Batch-evaluate 2D multi-view image-space quality & 3D observation coverage for every candidate in P
    cand_pts_chunks: list[np.ndarray] = []
    cand_tng_chunks: list[np.ndarray] = []
    cand_slices: list[slice] = []
    off_s = 0
    for idx_c, cand in enumerate(pool):
        cand.cand_id = idx_c
        p_samples, t_samples = [], []
        for prim in cand.primitives:
            arc_l = prim.arc_length(num_samples=24)
            n_s = max(6, min(180, int(math.ceil(arc_l / (0.65 * p_med))) + 1))
            _, pts_p, d1_p, _ = prim.evaluate(num_samples=n_s)
            d1_n = np.linalg.norm(d1_p, axis=1, keepdims=True)
            t_u = np.where(d1_n > 1e-12, d1_p / np.maximum(d1_n, 1e-12), np.array([1.0, 0.0, 0.0]))
            p_samples.append(pts_p)
            t_samples.append(t_u)
        c_pts = np.concatenate(p_samples, axis=0)
        c_tng = np.concatenate(t_samples, axis=0)
        cand_pts_chunks.append(c_pts)
        cand_tng_chunks.append(c_tng)
        cand_slices.append(slice(off_s, off_s + len(c_pts)))
        off_s += len(c_pts)

    all_c_pts = np.concatenate(cand_pts_chunks, axis=0)
    all_c_tng = np.concatenate(cand_tng_chunks, axis=0)
    q_cand = evaluator.query_points(all_c_pts, pixel_scale=p_med, tangents_world=all_c_tng)

    # Query observation coverage via KDTree around candidate sample points
    # Flat-top plateau within 1.25p noise floor prevents noisy splines/fragments from earning overfitting crumbs!
    plateau_r = 1.25 * p_med
    cov_r = 2.05 * p_med
    cos_cov = float(np.cos(np.deg2rad(25.0)))
    max_fsv_cand = max(1, int(0.12 * evaluator.num_depth_views))

    valid_candidates: list[_CandidateProposal] = []
    cand_mean_tcost: list[float] = []
    for idx_c, cand in enumerate(pool):
        sl = cand_slices[idx_c]
        if cand.source != "ATOMIC":
            if float(np.mean(q_cand["hull_viol_rate"][sl] <= 0.075)) < 0.95 or float(np.mean(q_cand["free_space_viol"][sl] <= max_fsv_cand)) < 0.95:
                continue
        mean_tcost = float(q_cand["tang_edge_cost_mean"][sl].mean())

        c_pts = cand_pts_chunks[idx_c]
        c_tng = cand_tng_chunks[idx_c]
        nbr_lists = obs_tree.query_ball_point(c_pts, r=cov_r)
        best_u_for_q: dict[int, float] = {}
        for s_i, q_list in enumerate(nbr_lists):
            if not q_list:
                continue
            q_arr = np.asarray(q_list, dtype=np.int32)
            dots = np.abs(T_obs[q_arr] @ c_tng[s_i])
            aligned = dots >= cos_cov
            if not np.any(aligned):
                continue
            q_ok = q_arr[aligned]
            dists = np.linalg.norm(X_obs[q_ok] - c_pts[s_i][None, :], axis=1)
            taper = np.where(
                dists <= plateau_r,
                1.0,
                np.maximum(0.0, 1.0 - (dists - plateau_r) / max(cov_r - plateau_r, 1e-6)),
            )
            util = W_obs[q_ok] * taper
            for qi, uv in zip(q_ok.tolist(), util.tolist()):
                if uv > best_u_for_q.get(qi, 0.0):
                    best_u_for_q[qi] = uv

        if not best_u_for_q:
            continue
        q_keys = np.array(sorted(best_u_for_q.keys()), dtype=np.int32)
        q_vals = np.array([best_u_for_q[k] for k in q_keys], dtype=np.float64)
        cand.obs_indices = q_keys
        cand.obs_utilities = q_vals
        valid_candidates.append(cand)
        cand_mean_tcost.append(mean_tcost)

    # 4. CELF (Cost-Effective Lazy Forward) Global Submodular MDL Maximization
    # Put 2D reprojection quality + parameter DoF strictly into Cost(P) while u(P, q) saturates cleanly at W_obs[q]!
    c_base = 1.45
    c_dof = 0.28
    current_cover = np.zeros(len(X_obs), dtype=np.float64)

    pq: list[tuple[float, int, int]] = []
    cand_costs = np.zeros(len(valid_candidates), dtype=np.float64)
    for pos, (cand, mtc) in enumerate(zip(valid_candidates, cand_mean_tcost)):
        cost_m = max(0.55, c_base + c_dof * cand.dof_cost + 0.30 * min(mtc, 4.0) - cand.gap_bonus)
        cand_costs[pos] = cost_m
        gain0 = float(cand.obs_utilities.sum()) + cand.gap_bonus
        if gain0 > cost_m:
            eff = gain0 / cost_m
            heapq.heappush(pq, (-eff, pos, pos))

    selected: list[_CandidateProposal] = []
    selected_pos_set: set[int] = set()
    while pq:
        _, _, pos = heapq.heappop(pq)
        if pos in selected_pos_set:
            continue
        cand = valid_candidates[pos]
        cost_m = cand_costs[pos]
        prev_cov = current_cover[cand.obs_indices]
        inc = np.maximum(0.0, cand.obs_utilities - prev_cov)
        # Only count genuine marginal gain on observations not already >= 75% saturated
        unsat = prev_cov < 0.75 * W_obs[cand.obs_indices]
        gain = float(inc[unsat].sum()) + cand.gap_bonus
        if gain <= cost_m:
            continue
        new_eff = gain / cost_m
        if not pq or (-new_eff) <= pq[0][0] + 1e-5:
            selected.append(cand)
            selected_pos_set.add(pos)
            current_cover[cand.obs_indices] = np.maximum(prev_cov, cand.obs_utilities)
        else:
            heapq.heappush(pq, (-new_eff, pos, pos))

    # 5. Uncovered Tail Trimming: rescue genuine uncovered sub-intervals (>= 2.8p) of partially covered ridges
    trimmed_rescued = 0
    for rid, r in enumerate(ridges):
        sl_q = ridge_obs_slices[rid]
        uncov = current_cover[sl_q] < 0.28 * W_obs[sl_q]
        if not np.any(uncov) or np.all(uncov):
            continue
        idx_u = np.flatnonzero(uncov)
        runs = np.split(idx_u, np.flatnonzero(np.diff(idx_u) != 1) + 1)
        n_q = sl_q.stop - sl_q.start
        for run in runs:
            if len(run) < 3:
                continue
            u0 = max(0.0, (int(run[0]) - 0.5) / max(1, n_q - 1))
            u1 = min(1.0, (int(run[-1]) + 0.5) / max(1, n_q - 1))
            pts = r.points_3d
            diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            tot_l = float(diffs.sum())
            if (u1 - u0) * tot_l < 2.8 * p_med:
                continue
            cum_u = np.concatenate([[0.0], np.cumsum(diffs)]) / max(tot_l, 1e-8)
            s_sub = np.linspace(u0, u1, max(4, len(run) + 1))
            sub_pts = np.column_stack([np.interp(s_sub, cum_u, pts[:, dim]) for dim in range(3)])
            sub_r = ConsolidatedRidgeChain(
                ridge_id=-1,
                points_3d=sub_pts,
                pixel_scale=r.pixel_scale,
                supporting_views=list(r.supporting_views),
                source_parent_ids=list(r.source_parent_ids),
                is_silhouette_jump=r.is_silhouette_jump,
                confidence=r.confidence,
            )
            prim, ctype, orig, ax, rad = _atomic_primitive_for_ridge(sub_r)
            dof = 4.0 if prim.primitive_type == "LINE_3D" else (5.5 if prim.primitive_type == "ARC_3D" else 2.2 * len(prim.control_points))
            rem_gain = float(np.sum(W_obs[sl_q][run] - current_cover[sl_q][run]))
            if rem_gain > (c_base + c_dof * dof):
                selected.append(
                    _CandidateProposal(
                        cand_id=-1,
                        source="TRIMMED_TAIL",
                        carrier_type=ctype,
                        primitives=[prim],
                        origin=orig,
                        axis_or_normal=ax,
                        radius=rad,
                        is_closed_loop=False,
                        dof_cost=dof,
                        donor_ridge_ids=[rid],
                    )
                )
                current_cover[sl_q][run] = W_obs[sl_q][run]
                trimmed_rescued += 1

    # 6. Backward Redundancy Sweep: drop any short curve >= 82% shadowed within 1.4p & 20 deg by longer selected carriers
    curves_out: dict[int, ParametricCurvePrimitive] = {}
    carriers_out: dict[int, GeometricCarrierSpec] = {}
    next_cid = 0
    next_kid = 0
    source_counts: dict[str, int] = {}

    for cand in selected:
        kid = next_kid
        next_kid += 1
        member_cids: list[int] = []
        for prim in cand.primitives:
            cid = next_cid
            next_cid += 1
            prim.curve_id = cid
            prim.carrier_id = kid
            curves_out[cid] = prim
            member_cids.append(cid)
        carriers_out[kid] = GeometricCarrierSpec(
            carrier_id=kid,
            carrier_type=cand.carrier_type,
            origin=cand.origin.copy(),
            axis_or_normal=cand.axis_or_normal.copy(),
            radius=cand.radius,
            is_closed_loop=cand.is_closed_loop,
            member_curve_ids=member_cids,
        )
        source_counts[cand.source] = source_counts.get(cand.source, 0) + 1

    # Shadow duplicate removal among selected curves
    S_dup = 15
    cids_all = sorted(curves_out.keys())
    if len(cids_all) >= 2:
        pts_d, tng_d, own_d = [], [], []
        lengths = {cid: curves_out[cid].arc_length(num_samples=24) for cid in cids_all}
        for cid in cids_all:
            _, p_s, d1_s, _ = curves_out[cid].evaluate(num_samples=S_dup)
            dn = np.linalg.norm(d1_s, axis=1, keepdims=True)
            tu = np.where(dn > 1e-12, d1_s / np.maximum(dn, 1e-12), np.array([1.0, 0.0, 0.0]))
            pts_d.append(p_s)
            tng_d.append(tu)
            own_d.extend([cid] * S_dup)
        pts_cat = np.concatenate(pts_d, axis=0)
        tng_cat = np.concatenate(tng_d, axis=0)
        own_arr = np.array(own_d, dtype=np.int32)
        dtree = cKDTree(pts_cat)
        dists_q, nbrs_q = dtree.query(pts_cat, k=10, distance_upper_bound=1.25 * p_med)
        cos_20 = float(np.cos(np.deg2rad(20.0)))
        cid_pos = {cid: i for i, cid in enumerate(cids_all)}
        dropped_shadow = 0
        removed_set: set[int] = set()
        for cid_s in sorted(cids_all, key=lambda c: lengths[c]):
            if curves_out[cid_s].role == "CLOSED_CIRCLE_ARC":
                continue
            row0 = cid_pos[cid_s] * S_dup
            shadowed_samples = 0
            for si in range(S_dup):
                gi = row0 + si
                ta = tng_cat[gi]
                hit_longer = False
                for dv, gj in zip(dists_q[gi], nbrs_q[gi]):
                    if not np.isfinite(dv) or gj >= len(pts_cat):
                        continue
                    ch = int(own_arr[gj])
                    if ch == cid_s or ch in removed_set or lengths[ch] <= lengths[cid_s] * 1.02:
                        continue
                    if abs(float(np.dot(ta, tng_cat[gj]))) >= cos_20:
                        hit_longer = True
                        break
                if hit_longer:
                    shadowed_samples += 1
            if shadowed_samples >= int(0.82 * S_dup):
                del curves_out[cid_s]
                removed_set.add(cid_s)
                dropped_shadow += 1
        for kid in list(carriers_out.keys()):
            carriers_out[kid].member_curve_ids = [c for c in carriers_out[kid].member_curve_ids if c in curves_out]
            if not carriers_out[kid].member_curve_ids:
                del carriers_out[kid]
    else:
        dropped_shadow = 0

    stats = {
        "input_ridges": len(ridges),
        "observation_edgels": len(X_obs),
        "total_candidate_pool": len(pool),
        "valid_candidate_pool": len(valid_candidates),
        "selected_mdl_proposals": len(selected),
        "selected_by_source": source_counts,
        "trimmed_tails_rescued": trimmed_rescued,
        "shadow_duplicates_dropped": dropped_shadow,
        "output_carriers": len(carriers_out),
        "output_primitives_before_junction_split": len(curves_out),
        "observation_coverage_pct": round(100.0 * float(np.mean(current_cover > 0.25 * W_obs)), 2),
        **line_st,
        **circ_st,
        **g1_st,
    }
    return curves_out, carriers_out, stats
