"""Stage 3: Carrier-preserving non-destructive L / T / X / Y topological incidence & crossing graph."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

from .multimodal_data import MultiModalSceneBundle
from .schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    circular_arc_geometry_from_3pt,
    clamped_uniform_knots,
    fit_clamped_bspline_to_polyline,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


@dataclass
class _InteriorCut:
    u_param: float
    node_id: int


def _closest_between_two_rays(
    p_a: np.ndarray, d_a: np.ndarray, p_b: np.ndarray, d_b: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray, float]:
    """Minimize || (p_a + s_a d_a) - (p_b + s_b d_b) ||^2 for unit vectors d_a, d_b."""
    w0 = p_a - p_b
    b = float(np.dot(d_a, d_b))
    denom = 1.0 - b * b
    if denom < 1e-6:
        return 0.0, 0.0, p_a.copy(), p_b.copy(), float(np.linalg.norm(w0))
    d = float(np.dot(d_a, w0))
    e = float(np.dot(d_b, w0))
    s_a = (b * e - d) / denom
    s_b = (e - b * d) / denom
    qa = p_a + s_a * d_a
    qb = p_b + s_b * d_b
    return s_a, s_b, qa, qb, float(np.linalg.norm(qa - qb))


def _refine_curve_curve_closest(
    curve_a: ParametricCurvePrimitive,
    u_a_init: float,
    curve_b: ParametricCurvePrimitive,
    u_b_init: float,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Refine continuous closest approach (u_a, u_b) in [0.02, 0.98]^2 via 2x2 Gauss-Newton."""
    ua = float(np.clip(u_a_init, 0.02, 0.98))
    ub = float(np.clip(u_b_init, 0.02, 0.98))

    def eval_single(c: ParametricCurvePrimitive, u_val: float) -> tuple[np.ndarray, np.ndarray]:
        if c.primitive_type == "LINE_3D" and len(c.control_points) == 2:
            p0, p1 = c.control_points[0], c.control_points[-1]
            return (1.0 - u_val) * p0 + u_val * p1, p1 - p0
        eps = 1e-3
        u_lo = max(0.0, u_val - eps)
        u_hi = min(1.0, u_val + eps)
        if c.primitive_type == "ARC_3D" and len(c.control_points) == 3:
            from .schema import evaluate_circular_arc_3pt_numpy

            pts, d1, _ = evaluate_circular_arc_3pt_numpy(c.control_points, np.array([u_val]))
            return pts[0], d1[0]
        from .schema import bspline_basis_matrices

        B, B_du, _, _, _ = bspline_basis_matrices(len(c.control_points), np.array([u_val]), degree=c.degree, knots=c.knots)
        return (B @ c.control_points)[0], (B_du @ c.control_points)[0]

    for _ in range(4):
        pa, da = eval_single(curve_a, ua)
        pb, db = eval_single(curve_b, ub)
        r = pa - pb
        J = np.column_stack([da, -db])
        JTJ = J.T @ J + 1e-9 * np.eye(2)
        step = -np.linalg.solve(JTJ, J.T @ r)
        ua = float(np.clip(ua + step[0], 0.02, 0.98))
        ub = float(np.clip(ub + step[1], 0.02, 0.98))
        if abs(step[0]) < 1e-4 and abs(step[1]) < 1e-4:
            break

    pa, da = eval_single(curve_a, ua)
    pb, db = eval_single(curve_b, ub)
    ta = da / max(float(np.linalg.norm(da)), 1e-12)
    tb = db / max(float(np.linalg.norm(db)), 1e-12)
    return ua, ub, pa, pb, ta, tb, float(np.linalg.norm(pa - pb))


@torch.no_grad()
def _batch_verify_cosurface_pairs(
    qa_arr: np.ndarray,
    qb_arr: np.ndarray,
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Check wide-baseline multi-view 2D reprojection convergence & edge proximity for 3D pair (qa, qb).

    Returns:
      agree_views: (M,) count of unoccluded views where ||pi_v(qa) - pi_v(qb)|| <= 1.65 px and edt(mid) <= 2.45 px
      max_parallax_deg: (M,) maximum stereo angle (deg) among agreeing views
      hull_viol: (M,) hull violation rate of midpoint J = 0.5*(qa + qb)
      fsv_cnt: (M,) free-space violation count of midpoint J
    """
    m = len(qa_arr)
    if m == 0:
        z_i = np.zeros(0, dtype=np.int32)
        z_f = np.zeros(0, dtype=np.float32)
        return z_i, z_f, z_f, z_i

    mid_arr = 0.5 * (qa_arr + qb_arr)
    q_mid = evaluator.query_points(mid_arr, pixel_scale=p_med)

    agree_views = np.zeros(m, dtype=np.int32)
    max_parallax_deg = np.zeros(m, dtype=np.float32)

    chunk = 4096
    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        Qa = torch.as_tensor(qa_arr[s:e], dtype=torch.float32, device=evaluator.device)
        Qb = torch.as_tensor(qb_arr[s:e], dtype=torch.float32, device=evaluator.device)
        Jm = 0.5 * (Qa + Qb)

        Xca = torch.einsum("vij,bj->vbi", evaluator.R, Qa) + evaluator.t[:, None, :]
        Xcb = torch.einsum("vij,bj->vbi", evaluator.R, Qb) + evaluator.t[:, None, :]
        Xcm = 0.5 * (Xca + Xcb)

        za = Xca[:, :, 2].clamp(min=1e-3)
        zb = Xcb[:, :, 2].clamp(min=1e-3)
        zm = Xcm[:, :, 2].clamp(min=1e-3)

        ua = evaluator.fx[:, None] * (Xca[:, :, 0] / za) + evaluator.cx[:, None]
        va = evaluator.fy[:, None] * (Xca[:, :, 1] / za) + evaluator.cy[:, None]
        ub = evaluator.fx[:, None] * (Xcb[:, :, 0] / zb) + evaluator.cx[:, None]
        vb = evaluator.fy[:, None] * (Xcb[:, :, 1] / zb) + evaluator.cy[:, None]
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)

        in_f = (Xcm[:, :, 2] > 0.2) & (um >= 0.0) & (um <= evaluator.w - 1.0) & (vm >= 0.0) & (vm <= evaluator.h - 1.0)
        gx = 2.0 * (um / (evaluator.w - 1.0)) - 1.0
        gy = 2.0 * (vm / (evaluator.h - 1.0)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
        smp = F.grid_sample(
            evaluator.maps[:, [0, 2], :, :], grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1)
        smp_d = F.grid_sample(
            evaluator.maps[:, 4:6, :, :], grid, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)

        alpha = smp[:, 0, :]
        edt = smp[:, 1, :]
        surf_d = smp_d[:, 0, :]
        d_jump = smp_d[:, 1, :]

        smooth_op = evaluator.has_depth[:, None] & in_f & (alpha > 0.95) & (surf_d > 0.2) & (d_jump < 0.004)
        occ = smooth_op & (zm > surf_d + 5.0 * p_med)
        vis = in_f & (~occ)

        sep_2d = torch.hypot(ua - ub, va - vb)
        hit = vis & (sep_2d <= 1.65) & (edt <= 2.45)  # (V, B)
        agree_views[s:e] = hit.sum(dim=0).cpu().numpy()

        # Compute max stereo parallax angle among agreeing views
        rays_v = F.normalize(evaluator.cams[:, None, :] - Jm[None, :, :], dim=-1, eps=1e-8)  # (V, B, 3)
        hit_np = hit.cpu().numpy()
        rays_np = rays_v.cpu().numpy()
        for bi in range(e - s):
            v_idx = np.flatnonzero(hit_np[:, bi])
            if len(v_idx) >= 2:
                rv = rays_np[v_idx, bi]
                dots = np.clip(rv @ rv.T, -1.0, 1.0)
                min_dot = float(np.min(dots))
                max_parallax_deg[s + bi] = math.degrees(math.acos(min_dot))

    return agree_views, max_parallax_deg, q_mid["hull_viol_rate"], q_mid["free_space_viol"]


def _subdivide_primitive_preserving_carrier(
    curve: ParametricCurvePrimitive,
    cuts: list[_InteriorCut],
    nodes: dict[int, JunctionNode],
    next_cid_start: int,
) -> list[ParametricCurvePrimitive]:
    """Analytically subdivide `curve` at sorted interior cuts while preserving exact carrier geometry & `carrier_id`."""
    cuts_sorted = sorted(cuts, key=lambda c: c.u_param)
    # Coalesce cuts closer than 0.03 in parameter or already sharing node_id
    filtered: list[_InteriorCut] = []
    for c in cuts_sorted:
        if c.node_id not in nodes or c.node_id in (curve.start_node_id, curve.end_node_id):
            continue
        if filtered and (c.node_id == filtered[-1].node_id or abs(c.u_param - filtered[-1].u_param) < 0.03):
            continue
        filtered.append(c)

    if not filtered:
        return [curve]

    u_bounds = [0.0] + [c.u_param for c in filtered] + [1.0]
    n_bounds = [curve.start_node_id] + [c.node_id for c in filtered] + [curve.end_node_id]

    arc_geom = None
    if curve.primitive_type == "ARC_3D" and len(curve.control_points) == 3:
        ag = circular_arc_geometry_from_3pt(curve.control_points[0], curve.control_points[1], curve.control_points[2])
        if not ag["is_collinear"]:
            arc_geom = ag

    out_pieces: list[ParametricCurvePrimitive] = []
    cid_cur = next_cid_start
    for i in range(len(u_bounds) - 1):
        u0, u1 = u_bounds[i], u_bounds[i + 1]
        na, nb = n_bounds[i], n_bounds[i + 1]
        if na == nb or na not in nodes or nb not in nodes:
            continue
        pa = nodes[na].position.copy()
        pb = nodes[nb].position.copy()

        if curve.primitive_type == "LINE_3D":
            sub_prim = ParametricCurvePrimitive(
                curve_id=cid_cur,
                primitive_type="LINE_3D",
                control_points=np.vstack([pa, pb]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                start_node_id=na,
                end_node_id=nb,
                carrier_id=curve.carrier_id,
                pixel_scale=curve.pixel_scale,
                width_px=curve.width_px,
                opacity=curve.opacity,
                role=curve.role,
                supporting_views=list(curve.supporting_views),
                source_parent_ids=list(curve.source_parent_ids),
                confidence=curve.confidence,
            )
        elif arc_geom is not None:
            u_mid = 0.5 * (u0 + u1)
            th_mid = u_mid * arc_geom["sweep_rad"]
            pm = arc_geom["center"] + arc_geom["radius"] * (
                math.cos(th_mid) * arc_geom["e1"] + math.sin(th_mid) * arc_geom["e2"]
            )
            sub_prim = ParametricCurvePrimitive(
                curve_id=cid_cur,
                primitive_type="ARC_3D",
                control_points=np.vstack([pa, pm, pb]),
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                start_node_id=na,
                end_node_id=nb,
                carrier_id=curve.carrier_id,
                pixel_scale=curve.pixel_scale,
                width_px=curve.width_px,
                opacity=curve.opacity,
                role=curve.role,
                supporting_views=list(curve.supporting_views),
                source_parent_ids=list(curve.source_parent_ids),
                confidence=curve.confidence,
            )
        else:
            # Evaluate exact carrier spline on [u0, u1] and fit clamped B-spline pinned to (pa, pb)
            from .schema import bspline_basis_matrices

            u_sub = np.linspace(u0, u1, 20, dtype=np.float64)
            B, _, _, _, _ = bspline_basis_matrices(len(curve.control_points), u_sub, degree=curve.degree, knots=curve.knots)
            pts_sub = B @ curve.control_points
            pts_sub[0] = pa
            pts_sub[-1] = pb
            sub_len = float(np.linalg.norm(np.diff(pts_sub, axis=0), axis=1).sum())
            m_ctrl = max(2, min(len(curve.control_points), int(math.ceil(sub_len / (4.5 * curve.pixel_scale))) + 2))
            if sub_len < 3.0 * curve.pixel_scale:
                m_ctrl = 2
            ctrl_s, knots_s, deg_s, _ = fit_clamped_bspline_to_polyline(pts_sub, num_ctrl=m_ctrl, pin_endpoints=True)
            ptype_s = "LINE_3D" if len(ctrl_s) == 2 else "CUBIC_BSPLINE_3D"
            sub_prim = ParametricCurvePrimitive(
                curve_id=cid_cur,
                primitive_type=ptype_s,
                control_points=ctrl_s,
                knots=knots_s,
                degree=deg_s,
                start_node_id=na,
                end_node_id=nb,
                carrier_id=curve.carrier_id,
                pixel_scale=curve.pixel_scale,
                width_px=curve.width_px,
                opacity=curve.opacity,
                role=curve.role,
                supporting_views=list(curve.supporting_views),
                source_parent_ids=list(curve.source_parent_ids),
                confidence=curve.confidence,
            )

        out_pieces.append(sub_prim)
        cid_cur += 1

    return out_pieces if out_pieces else [curve]


def _unify_degree2_smooth_chains(net: CurveNetwork3D, p_med: float) -> int:
    """Unify curves meeting at degree-2 non-corner nodes (turn <= 24 deg) into single continuous carriers."""
    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()
    cos_g1 = float(np.cos(np.deg2rad(24.0)))

    smooth_deg2: set[int] = set()
    for nid, node in net.nodes.items():
        if node.degree != 2 or node.kind == "CORNER":
            continue
        (c1, e1), (c2, e2) = node.incident
        if c1 == c2:
            continue
        if net.curves[c1].role == "CLOSED_CIRCLE_ARC" or net.curves[c2].role == "CLOSED_CIRCLE_ARC":
            continue
        t1 = net.curves[c1].endpoint_tangent(e1)
        t2 = net.curves[c2].endpoint_tangent(e2)
        # Outward tangents from the two curves into `nid` point opposite (~180 deg) when smooth!
        if float(np.dot(t1, t2)) <= -cos_g1:
            smooth_deg2.add(nid)

    if not smooth_deg2:
        return 0

    visited_c: set[int] = set()
    unified_count = 0
    next_cid = max(net.curves.keys(), default=0) + 1
    next_kid = max(net.carriers.keys(), default=0) + 1

    for cid0 in sorted(list(net.curves.keys())):
        if cid0 in visited_c or cid0 not in net.curves:
            continue
        c0 = net.curves[cid0]
        if c0.start_node_id not in smooth_deg2 and c0.end_node_id not in smooth_deg2:
            continue

        # Walk backward from start_node_id to find chain start
        cur_cid = cid0
        cur_enter_end = 0
        seen_chain = {cid0}
        while True:
            enter_nid = net.curves[cur_cid].start_node_id if cur_enter_end == 0 else net.curves[cur_cid].end_node_id
            if enter_nid not in smooth_deg2 or enter_nid not in net.nodes or len(net.nodes[enter_nid].incident) != 2:
                break
            inc = net.nodes[enter_nid].incident
            other_cid, other_end = inc[1] if inc[0][0] == cur_cid else inc[0]
            if other_cid in seen_chain or other_cid in visited_c:
                break
            seen_chain.add(other_cid)
            cur_cid = other_cid
            cur_enter_end = 1 - other_end

        # Walk forward collecting ordered curve chain
        chain_cids: list[int] = []
        pts_parts: list[np.ndarray] = []
        walk_cid, enter_end = cur_cid, cur_enter_end
        start_nid_final = net.curves[walk_cid].start_node_id if enter_end == 0 else net.curves[walk_cid].end_node_id
        end_nid_final = start_nid_final

        while walk_cid not in visited_c and len(chain_cids) < 16:
            visited_c.add(walk_cid)
            chain_cids.append(walk_cid)
            cw = net.curves[walk_cid]
            n_s = max(6, min(24, int(math.ceil(cw.arc_length(num_samples=16) / (0.8 * p_med))) + 2))
            _, pts_w, _, _ = cw.evaluate(num_samples=n_s)
            if enter_end == 1:
                pts_w = pts_w[::-1]
            pts_parts.append(pts_w if not pts_parts else pts_w[1:])
            exit_nid = cw.end_node_id if enter_end == 0 else cw.start_node_id
            end_nid_final = exit_nid
            if exit_nid == start_nid_final or exit_nid not in smooth_deg2 or exit_nid not in net.nodes or len(net.nodes[exit_nid].incident) != 2:
                break
            inc = net.nodes[exit_nid].incident
            nxt_cid, nxt_end = inc[1] if inc[0][0] == walk_cid else inc[0]
            if nxt_cid in visited_c:
                break
            walk_cid = nxt_cid
            enter_end = nxt_end

        if len(chain_cids) < 2 or start_nid_final == end_nid_final:
            continue

        pts_merged = np.concatenate(pts_parts, axis=0)
        pts_merged[0] = net.nodes[start_nid_final].position.copy()
        pts_merged[-1] = net.nodes[end_nid_final].position.copy()

        views = sorted({v for cid_m in chain_cids for v in net.curves[cid_m].supporting_views})
        pids = sorted({pid for cid_m in chain_cids for pid in net.curves[cid_m].source_parent_ids})
        conf = float(np.mean([net.curves[cid_m].confidence for cid_m in chain_cids]))

        ctrl_l, knots_l, deg_l, err_l = fit_clamped_bspline_to_polyline(pts_merged, num_ctrl=2, pin_endpoints=True)
        if err_l <= 0.72 * p_med:
            ptype, ctrl, knots, deg = "LINE_3D", ctrl_l, knots_l, deg_l
            ctype = "LINE_3D"
            orig = 0.5 * (ctrl[0] + ctrl[-1])
            ax = (ctrl[-1] - ctrl[0]) / max(float(np.linalg.norm(ctrl[-1] - ctrl[0])), 1e-12)
            rad = 0.0
        else:
            from .schema import fit_circular_arc_to_polyline

            ctrl_a, err_a, meta_a = fit_circular_arc_to_polyline(pts_merged, pin_endpoints=True)
            sag_a = (
                float(meta_a["radius"]) * (1.0 - math.cos(0.5 * min(float(meta_a["sweep_rad"]), math.pi)))
                if meta_a.get("valid")
                else 0.0
            )
            if (
                meta_a.get("valid")
                and err_a <= 0.68 * p_med
                and err_a <= 0.60 * err_l
                and sag_a >= 1.35 * p_med
                and math.radians(15.0) <= meta_a["sweep_rad"] <= math.radians(350.0)
                and 3.0 * p_med <= meta_a["radius"] <= 180.0 * p_med
            ):
                ptype, ctrl, knots, deg = "ARC_3D", ctrl_a, clamped_uniform_knots(3, 2), 2
                ctype, orig, ax, rad = "ARC_3D", meta_a["center"], meta_a["normal"], float(meta_a["radius"])
            else:
                tot_l = float(np.linalg.norm(np.diff(pts_merged, axis=0), axis=1).sum())
                m_c = max(4, min(len(pts_merged), min(24, int(math.ceil(tot_l / (4.5 * p_med))) + 3)))
                ctrl_s, knots_s, deg_s, _ = fit_clamped_bspline_to_polyline(pts_merged, num_ctrl=m_c, pin_endpoints=True)
                ptype, ctrl, knots, deg = "CUBIC_BSPLINE_3D", ctrl_s, knots_s, deg_s
                ctype = "CUBIC_BSPLINE_3D"
                orig = ctrl[0].copy()
                ax = (ctrl[-1] - ctrl[0]) / max(float(np.linalg.norm(ctrl[-1] - ctrl[0])), 1e-12)
                rad = 0.0

        for cid_old in chain_cids:
            del net.curves[cid_old]

        new_c = ParametricCurvePrimitive(
            curve_id=next_cid,
            primitive_type=ptype,
            control_points=ctrl,
            knots=knots,
            degree=deg,
            start_node_id=start_nid_final,
            end_node_id=end_nid_final,
            carrier_id=next_kid,
            pixel_scale=p_med,
            role="PRIMARY",
            supporting_views=views,
            source_parent_ids=pids,
            confidence=conf,
        )
        net.curves[next_cid] = new_c
        net.carriers[next_kid] = GeometricCarrierSpec(
            carrier_id=next_kid,
            carrier_type=ctype,
            origin=orig,
            axis_or_normal=ax,
            radius=rad,
            is_closed_loop=False,
            member_curve_ids=[next_cid],
        )
        next_cid += 1
        next_kid += 1
        unified_count += len(chain_cids) - 1

    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()
    return unified_count


def run_stage3_carrier_topology(
    curves: dict[int, ParametricCurvePrimitive],
    carriers: dict[int, GeometricCarrierSpec],
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Build explicit shared L, T, and X junctions while preserving underlying carrier identity."""
    p_med = bundle.median_pixel_scale
    if not curves:
        return CurveNetwork3D(scene_name=bundle.scene_name), {"num_curves": 0}

    # Corroborate supporting training views on GPU
    view_names = [v.view_name for v in bundle.train_views]
    cids_init = sorted(curves.keys())
    S_ev = 16
    all_smp = np.concatenate([curves[cid].evaluate(num_samples=S_ev)[1] for cid in cids_init], axis=0)
    with torch.no_grad():
        pts_t = torch.as_tensor(all_smp, dtype=torch.float32, device=evaluator.device)
        hit_counts = np.zeros((len(cids_init), len(view_names)), dtype=np.int32)
        for s in range(0, len(pts_t), S_ev * 512):
            e = min(len(pts_t), s + S_ev * 512)
            Xc = torch.einsum("vij,bj->vbi", evaluator.R, pts_t[s:e]) + evaluator.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
            v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]
            in_f = (Xc[:, :, 2] > 0.2) & (u >= 0.0) & (u <= evaluator.w - 1.0) & (v >= 0.0) & (v <= evaluator.h - 1.0)
            gx = 2.0 * (u / (evaluator.w - 1.0)) - 1.0
            gy = 2.0 * (v / (evaluator.h - 1.0)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
            smp = F.grid_sample(evaluator.maps[:, [0, 2], :, :], grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
            smp_d = F.grid_sample(evaluator.maps[:, 4:6, :, :], grid, mode="nearest", padding_mode="border", align_corners=True).squeeze(-1)
            smooth_op = evaluator.has_depth[:, None] & (smp[:, 0, :] > 0.95) & (smp_d[:, 0, :] > 0.2) & (smp_d[:, 1, :] < 0.004)
            occ = smooth_op & (z > smp_d[:, 0, :] + 5.0 * p_med)
            hit = (in_f & (~occ) & (smp[:, 1, :] <= 2.1)).cpu().numpy()
            n_ch = (e - s) // S_ev
            hit_counts[s // S_ev : s // S_ev + n_ch] = hit.reshape(len(view_names), n_ch, S_ev).sum(axis=2).T
    for idx, cid in enumerate(cids_init):
        corr = [view_names[vi] for vi in range(len(view_names)) if hit_counts[idx, vi] >= int(0.55 * S_ev)]
        curves[cid].supporting_views = sorted(set(curves[cid].supporting_views) | set(corr))

    # Step 3A.1: Sub-pixel endpoint snapping (<= 1.35p)
    ep_list: list[tuple[int, int]] = []
    ep_coords: list[np.ndarray] = []
    for cid in cids_init:
        c = curves[cid]
        ep_list.append((cid, 0))
        ep_coords.append(c.control_points[0])
        ep_list.append((cid, 1))
        ep_coords.append(c.control_points[-1])

    ep_arr = np.stack(ep_coords, axis=0)
    ep_tree = cKDTree(ep_arr)
    snap_pairs = ep_tree.query_pairs(r=1.35 * p_med)
    ep_uf = np.arange(len(ep_list), dtype=np.int32)

    def find_ep(i: int) -> int:
        while ep_uf[i] != i:
            ep_uf[i] = ep_uf[ep_uf[i]]
            i = int(ep_uf[i])
        return i

    for ia, ib in snap_pairs:
        if ep_list[ia][0] == ep_list[ib][0] and curves[ep_list[ia][0]].arc_length() < 6.0 * p_med:
            continue
        ra, rb = find_ep(ia), find_ep(ib)
        if ra != rb:
            ep_uf[rb] = ra

    nodes: dict[int, JunctionNode] = {}
    root_to_nid: dict[int, int] = {}
    next_nid = 0
    for ep_i, (cid, end_idx) in enumerate(ep_list):
        r = find_ep(ep_i)
        if r not in root_to_nid:
            nid = next_nid
            next_nid += 1
            root_to_nid[r] = nid
            nodes[nid] = JunctionNode(node_id=nid, position=ep_arr[ep_i].copy(), incident=[])
        nid = root_to_nid[r]
        nodes[nid].incident.append((cid, end_idx))
        if end_idx == 0:
            curves[cid].start_node_id = nid
        else:
            curves[cid].end_node_id = nid

    for node in nodes.values():
        pts_inc = [curves[cid].control_points[0 if ei == 0 else -1] for cid, ei in node.incident]
        node.position = np.mean(pts_inc, axis=0)

    net = CurveNetwork3D(scene_name=bundle.scene_name, curves=curves, nodes=nodes, carriers=carriers)
    net.sync_endpoints_from_nodes()

    # Step 3A.2: Analytical L-Corner Ray Welding & Short E2E Continuation MILP
    max_fsv = max(1, int(0.11 * evaluator.num_depth_views))
    open_nids = [nid for nid, nd in net.nodes.items() if nd.degree == 1]
    l_corners_welded = 0
    e2e_welded = 0

    if len(open_nids) >= 2:
        open_pos = np.array([net.nodes[nid].position for nid in open_nids], dtype=np.float64)
        open_tang = np.array(
            [net.curves[net.nodes[nid].incident[0][0]].endpoint_tangent(net.nodes[nid].incident[0][1]) for nid in open_nids],
            dtype=np.float64,
        )
        o_tree = cKDTree(open_pos)
        pair_cands = o_tree.query_pairs(r=6.8 * p_med)

        e2e_props: list[dict[str, Any]] = []
        cos_l_max = float(np.cos(np.deg2rad(20.0)))
        for i, j in pair_cands:
            nid_a, nid_b = open_nids[i], open_nids[j]
            cid_a, end_a = net.nodes[nid_a].incident[0]
            cid_b, end_b = net.nodes[nid_b].incident[0]
            if cid_a == cid_b:
                continue
            ca, cb = net.curves[cid_a], net.curves[cid_b]
            pa, pb = open_pos[i], open_pos[j]
            ta, tb = open_tang[i], open_tang[j]

            # 1) Try analytical L-corner ray intersection for two non-parallel LINE_3D / ARC_3D tangents
            if abs(float(np.dot(ta, tb))) <= cos_l_max:
                sa, sb, qa, qb, skew = _closest_between_two_rays(pa, ta, pb, tb)
                if -0.8 * p_med <= sa <= 5.2 * p_med and -0.8 * p_med <= sb <= 5.2 * p_med and skew <= 1.95 * p_med:
                    j_pt = 0.5 * (qa + qb)
                    ext_pts = np.vstack([np.linspace(pa, j_pt, 5), np.linspace(pb, j_pt, 5)])
                    ext_tng = np.vstack([np.repeat(ta[None, :], 5, axis=0), np.repeat(tb[None, :], 5, axis=0)])
                    cost_base = 0.25 * (max(0.0, sa) + max(0.0, sb)) / p_med + 0.8 * (skew / p_med)
                    e2e_props.append(
                        {
                            "mode": "L_CORNER",
                            "nid_a": nid_a,
                            "nid_b": nid_b,
                            "j_pt": j_pt,
                            "qa": qa,
                            "qb": qb,
                            "samples": ext_pts,
                            "tangents": ext_tng,
                            "geom_cost": cost_base,
                        }
                    )
                    continue

            # 2) Smooth / collinear E2E continuation
            chord = pb - pa
            d = float(np.linalg.norm(chord))
            if d < 1e-6:
                continue
            u_ab = chord / d
            cos_a = float(np.dot(ta, u_ab))
            cos_b = float(np.dot(tb, -u_ab))
            if cos_a >= 0.62 and cos_b >= 0.62:
                ext_pts = np.linspace(pa, pb, 10)
                ext_tng = np.repeat(u_ab[None, :], 10, axis=0)
                cost_base = 0.30 * (d / p_med) + 1.3 * ((1.0 - cos_a) + (1.0 - cos_b))
                e2e_props.append(
                    {
                        "mode": "E2E_CONT",
                        "nid_a": nid_a,
                        "nid_b": nid_b,
                        "j_pt": 0.5 * (pa + pb),
                        "qa": pa,
                        "qb": pb,
                        "samples": ext_pts,
                        "tangents": ext_tng,
                        "geom_cost": cost_base,
                    }
                )

        if e2e_props:
            q_e2e = evaluator.query_points(
                np.concatenate([p["samples"] for p in e2e_props], axis=0),
                pixel_scale=p_med,
                tangents_world=np.concatenate([p["tangents"] for p in e2e_props], axis=0),
            )
            valid_e2e: list[dict[str, Any]] = []
            for idx_p, prop in enumerate(e2e_props):
                sl = slice(10 * idx_p, 10 * (idx_p + 1))
                if float(q_e2e["hull_viol_rate"][sl].max()) > 0.06 or int(q_e2e["free_space_viol"][sl].max()) > max_fsv:
                    continue
                m_tcost = float(q_e2e["tang_edge_cost_mean"][sl].mean())
                if m_tcost > 2.45:
                    continue
                obj = prop["geom_cost"] + 0.50 * m_tcost - 3.6
                if obj < -0.05:
                    prop["obj"] = obj
                    valid_e2e.append(prop)

            if valid_e2e:
                m_v = len(valid_e2e)
                c_obj = np.array([p["obj"] for p in valid_e2e], dtype=np.float64)
                nid_vars: dict[int, list[int]] = {}
                for vi, prop in enumerate(valid_e2e):
                    nid_vars.setdefault(prop["nid_a"], []).append(vi)
                    nid_vars.setdefault(prop["nid_b"], []).append(vi)
                rows, cols, vals, ub = [], [], [], []
                ri = 0
                for _, vlist in nid_vars.items():
                    if len(vlist) > 1:
                        for vi in vlist:
                            rows.append(ri)
                            cols.append(vi)
                            vals.append(1.0)
                        ub.append(1.0)
                        ri += 1
                res = (
                    milp(
                        c=c_obj,
                        integrality=np.ones(m_v, dtype=np.int8),
                        bounds=Bounds(np.zeros(m_v), np.ones(m_v)),
                        constraints=LinearConstraint(csc_matrix((vals, (rows, cols)), shape=(ri, m_v)), -np.inf, np.array(ub)),
                    )
                    if ri > 0
                    else milp(c=c_obj, integrality=np.ones(m_v, dtype=np.int8), bounds=Bounds(np.zeros(m_v), np.ones(m_v)))
                )
                if res.success and res.x is not None:
                    next_cid_br = max(net.curves.keys()) + 1
                    for vi in np.flatnonzero(res.x > 0.5):
                        prop = valid_e2e[int(vi)]
                        na, nb = prop["nid_a"], prop["nid_b"]
                        if na not in net.nodes or nb not in net.nodes:
                            continue
                        if prop["mode"] == "L_CORNER" or float(np.linalg.norm(net.nodes[nb].position - net.nodes[na].position)) <= 2.2 * p_med:
                            # Direct analytical weld to shared corner/continuation node!
                            net.nodes[na].position = prop["j_pt"].copy()
                            net.nodes[na].kind = "CORNER" if prop["mode"] == "L_CORNER" else "SMOOTH_CONTINUATION"
                            for cid_m, end_m in list(net.nodes[nb].incident):
                                if end_m == 0:
                                    net.curves[cid_m].start_node_id = na
                                else:
                                    net.curves[cid_m].end_node_id = na
                            del net.nodes[nb]
                            if prop["mode"] == "L_CORNER":
                                l_corners_welded += 1
                            else:
                                e2e_welded += 1
                        else:
                            # Short straight connector
                            kid_br = max(net.carriers.keys(), default=0) + 1
                            pa, pb = net.nodes[na].position.copy(), net.nodes[nb].position.copy()
                            d_br = (pb - pa) / max(float(np.linalg.norm(pb - pa)), 1e-12)
                            br_c = ParametricCurvePrimitive(
                                curve_id=next_cid_br,
                                primitive_type="LINE_3D",
                                control_points=np.vstack([pa, pb]),
                                knots=clamped_uniform_knots(2, 1),
                                degree=1,
                                start_node_id=na,
                                end_node_id=nb,
                                carrier_id=kid_br,
                                pixel_scale=p_med,
                                role="BRIDGE",
                            )
                            net.curves[next_cid_br] = br_c
                            net.carriers[kid_br] = GeometricCarrierSpec(
                                carrier_id=kid_br,
                                carrier_type="LINE_3D",
                                origin=0.5 * (pa + pb),
                                axis_or_normal=d_br,
                                member_curve_ids=[next_cid_br],
                            )
                            next_cid_br += 1
                            e2e_welded += 1

                    net.rebuild_node_incidence()
                    net.sync_endpoints_from_nodes()

    # Step 3A.3: Unify smooth/collinear degree-2 chains into continuous carriers BEFORE T/X crossing discovery!
    g1_unified = _unify_degree2_smooth_chains(net, p_med)

    # Step 3B & 3C: Universal T-Junctions (Endpoint -> Interior) AND Universal X-Junctions (Interior x Interior)
    # Build dense interior index over all curves >= 3.5p
    int_pts_list: list[np.ndarray] = []
    int_tng_list: list[np.ndarray] = []
    int_meta: list[tuple[int, float]] = []
    curve_lengths = {cid: c.arc_length(num_samples=24) for cid, c in net.curves.items()}

    for cid, c in sorted(net.curves.items()):
        clen = curve_lengths[cid]
        if clen < 2.4 * p_med:
            continue
        n_int = max(9, min(65, int(math.ceil(clen / (0.9 * p_med))) + 1))
        u_all, pts_all, d1_all, _ = c.evaluate(num_samples=n_int)
        dn = np.linalg.norm(d1_all, axis=1, keepdims=True)
        tu = np.where(dn > 1e-12, d1_all / np.maximum(dn, 1e-12), np.array([1.0, 0.0, 0.0]))
        # Exclude 1 sample at each end to avoid duplicating endpoint snaps
        int_pts_list.append(pts_all[1:-1])
        int_tng_list.append(tu[1:-1])
        for uv in u_all[1:-1]:
            int_meta.append((cid, float(uv)))

    t_junctions_created = 0
    x_junctions_created = 0
    cuts_by_curve: dict[int, list[_InteriorCut]] = {}

    def _merge_nodes_in_place(keep_nid: int, drop_nid: int, new_pos: np.ndarray, new_kind: str | None = None) -> int:
        if keep_nid == drop_nid or drop_nid not in net.nodes or keep_nid not in net.nodes:
            if keep_nid in net.nodes:
                net.nodes[keep_nid].position = new_pos
                if new_kind is not None:
                    net.nodes[keep_nid].kind = new_kind
            return keep_nid
        net.nodes[keep_nid].position = new_pos
        if new_kind is not None:
            net.nodes[keep_nid].kind = new_kind
        for c_other in net.curves.values():
            if c_other.start_node_id == drop_nid:
                c_other.start_node_id = keep_nid
            if c_other.end_node_id == drop_nid:
                c_other.end_node_id = keep_nid
        for c_list in cuts_by_curve.values():
            for cut_item in c_list:
                if cut_item.node_id == drop_nid:
                    cut_item.node_id = keep_nid
        del net.nodes[drop_nid]
        return keep_nid

    if int_pts_list:
        int_pts = np.concatenate(int_pts_list, axis=0)
        int_tng = np.concatenate(int_tng_list, axis=0)
        int_tree = cKDTree(int_pts)

        # --- 3B: T-Junction Candidates ---
        rem_open = [nid for nid, nd in net.nodes.items() if nd.degree == 1]
        t_cands: list[dict[str, Any]] = []
        cos_t_max = float(np.cos(np.deg2rad(18.0)))
        if rem_open:
            probe_pts = np.array(
                [
                    net.nodes[nid].position
                    + 1.6 * p_med * net.curves[net.nodes[nid].incident[0][0]].endpoint_tangent(net.nodes[nid].incident[0][1])
                    for nid in rem_open
                ]
            )
            dists_t, idxs_t = int_tree.query(probe_pts, k=8, distance_upper_bound=4.8 * p_med)
            for i_o, nid_a in enumerate(rem_open):
                cid_a, end_a = net.nodes[nid_a].incident[0]
                ca = net.curves[cid_a]
                pa = net.nodes[nid_a].position
                ta = ca.endpoint_tangent(end_a)
                # Represent ray from pa along ta as a virtual line segment [-1.85p, 5.2p] (closes overshoot dead-zone!)
                ray_seg = ParametricCurvePrimitive(
                    curve_id=-1,
                    primitive_type="LINE_3D",
                    control_points=np.vstack([pa - 1.85 * p_med * ta, pa + 5.2 * p_med * ta]),
                    knots=clamped_uniform_knots(2, 1),
                    degree=1,
                )
                seen_hosts: set[int] = set()
                for dv, idx_m in zip(dists_t[i_o], idxs_t[i_o]):
                    if not np.isfinite(dv) or idx_m >= len(int_pts):
                        continue
                    cid_b, u_b0 = int_meta[int(idx_m)]
                    cb = net.curves[cid_b]
                    if cid_b == cid_a or cb.carrier_id == ca.carrier_id or cid_b in seen_hosts:
                        continue
                    seen_hosts.add(cid_b)
                    ua_r, ub_r, qa, qb, _, tb, skew = _refine_curve_curve_closest(ray_seg, 0.30, cb, u_b0)
                    s_along = -1.85 * p_med + ua_r * (7.05 * p_med)
                    if skew > 2.35 * p_med or not (-1.80 * p_med <= s_along <= 5.0 * p_med):
                        continue
                    if abs(float(np.dot(ta, tb))) > cos_t_max:
                        continue
                    # Do not cut too close to host endpoints (snap to host endpoint instead if within 1.5p!)
                    dist_b_start = float(np.linalg.norm(qb - cb.control_points[0]))
                    dist_b_end = float(np.linalg.norm(qb - cb.control_points[-1]))
                    t_cands.append(
                        {
                            "nid_a": nid_a,
                            "cid_a": cid_a,
                            "end_a": end_a,
                            "cid_b": cid_b,
                            "u_b": ub_r,
                            "qa": qa,
                            "qb": qb,
                            "pa": pa,
                            "ta": ta,
                            "s_along": s_along,
                            "skew": skew,
                            "near_b_start": dist_b_start <= 1.5 * p_med,
                            "near_b_end": dist_b_end <= 1.5 * p_med,
                        }
                    )

        if t_cands:
            qa_t = np.stack([c["qa"] for c in t_cands], axis=0)
            qb_t = np.stack([c["qb"] for c in t_cands], axis=0)
            ag_v, par_deg, h_v, fsv_v = _batch_verify_cosurface_pairs(qa_t, qb_t, evaluator, p_med)

            # Also batch-verify the extension segment [pa -> J]
            ext_s = np.concatenate([np.linspace(c["pa"], 0.5 * (c["qa"] + c["qb"]), 6) for c in t_cands], axis=0)
            ext_t = np.concatenate([np.repeat(c["ta"][None, :], 6, axis=0) for c in t_cands], axis=0)
            q_ext = evaluator.query_points(ext_s, pixel_scale=p_med, tangents_world=ext_t)

            # Greedily accept best T-junction per open endpoint nid_a
            best_for_nid: dict[int, tuple[float, dict[str, Any]]] = {}
            for idx_tc, tc in enumerate(t_cands):
                sl = slice(6 * idx_tc, 6 * (idx_tc + 1))
                if h_v[idx_tc] > 0.06 or fsv_v[idx_tc] > max_fsv:
                    continue
                if float(q_ext["hull_viol_rate"][sl].max()) > 0.06 or int(q_ext["free_space_viol"][sl].max()) > max_fsv:
                    continue
                m_tc = float(q_ext["tang_edge_cost_mean"][sl].mean())
                if m_tc > 2.40:
                    continue
                if not (ag_v[idx_tc] >= 3 or (ag_v[idx_tc] >= 2 and par_deg[idx_tc] >= 8.0)):
                    continue
                score = tc["skew"] / p_med + 0.25 * max(0.0, tc["s_along"]) / p_med + 0.35 * m_tc
                prev = best_for_nid.get(tc["nid_a"])
                if prev is None or score < prev[0]:
                    best_for_nid[tc["nid_a"]] = (score, tc)

            for _, tc in best_for_nid.values():
                cid_a, end_a = tc["cid_a"], tc["end_a"]
                cid_b = tc["cid_b"]
                if cid_a not in net.curves or cid_b not in net.curves:
                    continue
                ca = net.curves[cid_a]
                cb = net.curves[cid_b]
                live_nid_a = ca.start_node_id if end_a == 0 else ca.end_node_id
                if live_nid_a not in net.nodes:
                    continue
                j_pos = 0.5 * (tc["qa"] + tc["qb"])

                if tc["near_b_start"] and cb.start_node_id in net.nodes:
                    target_nid = cb.start_node_id
                    if target_nid == (ca.end_node_id if end_a == 0 else ca.start_node_id):
                        continue
                    _merge_nodes_in_place(target_nid, live_nid_a, 0.5 * (net.nodes[target_nid].position + j_pos))
                elif tc["near_b_end"] and cb.end_node_id in net.nodes:
                    target_nid = cb.end_node_id
                    if target_nid == (ca.end_node_id if end_a == 0 else ca.start_node_id):
                        continue
                    _merge_nodes_in_place(target_nid, live_nid_a, 0.5 * (net.nodes[target_nid].position + j_pos))
                else:
                    net.nodes[live_nid_a].position = j_pos
                    net.nodes[live_nid_a].kind = "JUNCTION_T"
                    cuts_by_curve.setdefault(cid_b, []).append(_InteriorCut(u_param=tc["u_b"], node_id=live_nid_a))
                t_junctions_created += 1

        # --- 3C: Universal X-Junctions (Interior x Interior Same-Surface Crossings!) ---
        x_pairs_raw = int_tree.query_pairs(r=2.55 * p_med)
        cos_x_max = float(np.cos(np.deg2rad(22.0)))
        best_pair_hit: dict[tuple[int, int], tuple[float, float, float]] = {}
        for ia, ib in x_pairs_raw:
            cid_a, ua0 = int_meta[ia]
            cid_b, ub0 = int_meta[ib]
            if cid_a == cid_b:
                continue
            ca, cb = net.curves[cid_a], net.curves[cid_b]
            if ca.carrier_id == cb.carrier_id:
                continue
            # Skip curves that already share an endpoint node
            if {ca.start_node_id, ca.end_node_id} & {cb.start_node_id, cb.end_node_id}:
                continue
            if abs(float(np.dot(int_tng[ia], int_tng[ib]))) > cos_x_max:
                continue
            d3 = float(np.linalg.norm(int_pts[ia] - int_pts[ib]))
            pk = (min(cid_a, cid_b), max(cid_a, cid_b))
            u1, u2 = (ua0, ub0) if cid_a < cid_b else (ub0, ua0)
            if pk not in best_pair_hit or d3 < best_pair_hit[pk][0]:
                best_pair_hit[pk] = (d3, u1, u2)

        x_cands: list[dict[str, Any]] = []
        for (cid_a, cid_b), (_, ua0, ub0) in best_pair_hit.items():
            ca, cb = net.curves[cid_a], net.curves[cid_b]
            ua_r, ub_r, qa, qb, ta, tb, skew = _refine_curve_curve_closest(ca, ua0, cb, ub0)
            if skew > 2.35 * p_med or abs(float(np.dot(ta, tb))) > cos_x_max:
                continue
            # Ensure strictly interior (> 1.45p from both curves' endpoints)
            if (
                float(np.linalg.norm(qa - ca.control_points[0])) < 1.45 * p_med
                or float(np.linalg.norm(qa - ca.control_points[-1])) < 1.45 * p_med
                or float(np.linalg.norm(qb - cb.control_points[0])) < 1.45 * p_med
                or float(np.linalg.norm(qb - cb.control_points[-1])) < 1.45 * p_med
            ):
                continue
            x_cands.append(
                {
                    "cid_a": cid_a,
                    "cid_b": cid_b,
                    "u_a": ua_r,
                    "u_b": ub_r,
                    "qa": qa,
                    "qb": qb,
                    "ta": ta,
                    "tb": tb,
                    "skew": skew,
                }
            )

        if x_cands:
            qa_x = np.stack([c["qa"] for c in x_cands], axis=0)
            qb_x = np.stack([c["qb"] for c in x_cands], axis=0)
            ag_vx, par_degx, h_vx, fsv_vx = _batch_verify_cosurface_pairs(qa_x, qb_x, evaluator, p_med)

            # Verify all 4 local arms (+- 1.8p around J) have crisp tangent-aligned 2D edge support
            arm_pts_list, arm_tng_list = [], []
            for xc in x_cands:
                jm = 0.5 * (xc["qa"] + xc["qb"])
                ta, tb = xc["ta"], xc["tb"]
                arm_pts_list.append(
                    np.stack([jm - 1.8 * p_med * ta, jm + 1.8 * p_med * ta, jm - 1.8 * p_med * tb, jm + 1.8 * p_med * tb])
                )
                arm_tng_list.append(np.stack([ta, ta, tb, tb]))
            q_arms = evaluator.query_points(
                np.concatenate(arm_pts_list, axis=0),
                pixel_scale=p_med,
                tangents_world=np.concatenate(arm_tng_list, axis=0),
            )

            next_x_nid = max(net.nodes.keys(), default=0) + 1
            for idx_x, xc in enumerate(x_cands):
                if h_vx[idx_x] > 0.055 or fsv_vx[idx_x] > max_fsv:
                    continue
                if not (ag_vx[idx_x] >= 3 or (ag_vx[idx_x] >= 2 and par_degx[idx_x] >= 10.0)):
                    continue
                sl_a = slice(4 * idx_x, 4 * (idx_x + 1))
                if float(q_arms["tang_edge_cost_mean"][sl_a].max()) > 2.45 or int(q_arms["tang_edge_support_cnt"][sl_a].min()) < 2:
                    continue

                jm = 0.5 * (xc["qa"] + xc["qb"])
                x_nid = next_x_nid
                next_x_nid += 1
                net.nodes[x_nid] = JunctionNode(node_id=x_nid, position=jm.copy(), incident=[], kind="JUNCTION_X")
                cuts_by_curve.setdefault(xc["cid_a"], []).append(_InteriorCut(u_param=xc["u_a"], node_id=x_nid))
                cuts_by_curve.setdefault(xc["cid_b"], []).append(_InteriorCut(u_param=xc["u_b"], node_id=x_nid))
                x_junctions_created += 1

    # Step 3D: Coalesce nearby cuts (<= 1.4p) on the same host curve (fusing opposing T's into true degree-4 X nodes!)
    for cid_h, cut_list in list(cuts_by_curve.items()):
        if len(cut_list) < 2 or cid_h not in net.curves:
            continue
        clen = max(curve_lengths.get(cid_h, net.curves[cid_h].arc_length()), 1e-6)
        cut_list.sort(key=lambda c: c.u_param)
        merged_cuts: list[_InteriorCut] = []
        for cut in cut_list:
            if merged_cuts and (cut.u_param - merged_cuts[-1].u_param) * clen <= 2.25 * p_med:
                keep_nid = merged_cuts[-1].node_id
                drop_nid = cut.node_id
                if keep_nid != drop_nid and drop_nid in net.nodes and keep_nid in net.nodes:
                    _merge_nodes_in_place(
                        keep_nid,
                        drop_nid,
                        0.5 * (net.nodes[keep_nid].position + net.nodes[drop_nid].position),
                        new_kind="JUNCTION_X",
                    )
                merged_cuts[-1] = _InteriorCut(u_param=0.5 * (merged_cuts[-1].u_param + cut.u_param), node_id=keep_nid)
            else:
                merged_cuts.append(cut)
        cuts_by_curve[cid_h] = merged_cuts

    # Also snap any interior cut landing within 0.65p of its host curve's start/end node directly into that endpoint node
    for cid_h, cut_list in list(cuts_by_curve.items()):
        if cid_h not in net.curves or not cut_list:
            continue
        hc = net.curves[cid_h]
        for cut in list(cut_list):
            if cut.node_id not in net.nodes:
                continue
            cpos = net.nodes[cut.node_id].position
            if hc.start_node_id in net.nodes and float(np.linalg.norm(cpos - net.nodes[hc.start_node_id].position)) <= 0.65 * p_med:
                _merge_nodes_in_place(hc.start_node_id, cut.node_id, net.nodes[hc.start_node_id].position.copy())
            elif hc.end_node_id in net.nodes and float(np.linalg.norm(cpos - net.nodes[hc.end_node_id].position)) <= 0.65 * p_med:
                _merge_nodes_in_place(hc.end_node_id, cut.node_id, net.nodes[hc.end_node_id].position.copy())

    # Execute analytical carrier-preserving subdivision
    next_sub_cid = max(net.curves.keys(), default=0) + 1
    for cid_h, cut_list in cuts_by_curve.items():
        if cid_h not in net.curves or not cut_list:
            continue
        host_c = net.curves[cid_h]
        kid = host_c.carrier_id
        pieces = _subdivide_primitive_preserving_carrier(host_c, cut_list, net.nodes, next_sub_cid)
        if len(pieces) == 1 and pieces[0].curve_id == cid_h:
            continue
        next_sub_cid = max(p.curve_id for p in pieces) + 1
        del net.curves[cid_h]
        for p in pieces:
            net.curves[p.curve_id] = p
        if kid in net.carriers:
            old_m = net.carriers[kid].member_curve_ids
            new_m: list[int] = []
            for m_id in old_m:
                if m_id == cid_h:
                    new_m.extend(p.curve_id for p in pieces)
                elif m_id in net.curves:
                    new_m.append(m_id)
            net.carriers[kid].member_curve_ids = new_m

    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()

    # Classify final node kinds accurately by degree
    for node in net.nodes.values():
        if node.degree == 1:
            node.kind = "ENDPOINT"
        elif node.degree == 2 and node.kind not in ("CORNER", "SMOOTH_CONTINUATION"):
            node.kind = "SMOOTH_CONTINUATION"
        elif node.degree == 3:
            node.kind = "JUNCTION_T"
        elif node.degree >= 4:
            node.kind = "JUNCTION_X"

    stats = {
        "l_corners_welded": l_corners_welded,
        "e2e_continuations_welded": e2e_welded,
        "degree2_smooth_unifications": g1_unified,
        "t_junctions_created": t_junctions_created,
        "x_junctions_created": x_junctions_created,
        "subdivided_carriers": len(cuts_by_curve),
        "post_topology_summary": net.summary_stats(),
    }
    return net, stats
