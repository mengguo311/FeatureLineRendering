"""Stage 4: Carrier-coupled differentiable multi-view bundle adjustment + local Darboux surflet calibration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .horizon_decoupling import decouple_static_vs_horizon_curves
from .multimodal_data import MultiModalSceneBundle, MultiModalView
from .radegs_backend import GaussianRasterizationSettings
from .ribbon_geometry import SurfaceRibbonEstimator
from .schema import (
    CurveNetwork3D,
    bspline_basis_matrices,
    clamped_uniform_knots,
    evaluate_circular_arc_3pt_torch,
    fit_circular_arc_to_polyline,
    fit_clamped_bspline_to_polyline,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


def _make_raster_settings(view: MultiModalView, device: torch.device, bg_val: float = 1.0) -> GaussianRasterizationSettings:
    w, h = view.width, view.height
    E = view.w2c.astype(np.float32)
    P = np.zeros((4, 4), dtype=np.float32)
    near, far = 0.2, 100.0
    P[0, 0] = 2.0 * view.fx / w
    P[1, 1] = 2.0 * view.fy / h
    P[0, 2] = (2.0 * view.cx + 1.0 - w) / w
    P[1, 2] = (2.0 * view.cy + 1.0 - h) / h
    P[2, 2] = far / (far - near)
    P[2, 3] = -far * near / (far - near)
    P[3, 2] = 1.0

    bg = torch.tensor([bg_val, bg_val, bg_val], dtype=torch.float32, device=device)
    viewmat = torch.tensor(E.T, dtype=torch.float32, device=device).contiguous()
    projmat = torch.tensor((P @ E).T, dtype=torch.float32, device=device).contiguous()
    campos = torch.tensor(view.cam_center, dtype=torch.float32, device=device).contiguous()

    extra_kw = (
        {"kernel_size": 0.0, "require_depth": False}
        if "kernel_size" in getattr(GaussianRasterizationSettings, "_fields", ())
        else {}
    )
    return GaussianRasterizationSettings(
        image_height=h,
        image_width=w,
        tanfovx=float(w / (2.0 * view.fx)),
        tanfovy=float(h / (2.0 * view.fy)),
        bg=bg,
        scale_modifier=1.0,
        viewmatrix=viewmat,
        projmatrix=projmat,
        sh_degree=0,
        campos=campos,
        prefiltered=False,
        debug=False,
        **extra_kw,
    )


def _normalized_free_space_loss(
    depth: torch.Tensor,
    z: torch.Tensor,
    reliable_ray: torch.Tensor,
    pixel_scale: float,
) -> torch.Tensor:
    """Penalize worst foreground smooth-opaque penetration at each curve sample."""
    valid = reliable_ray & torch.isfinite(depth)
    separation = (depth.detach() - z) / max(pixel_scale, 1e-6)
    penetration = torch.where(valid, (separation - 5.2).clamp_min(0.0), 0.0).amax(dim=0)
    cost = F.smooth_l1_loss(penetration, torch.zeros_like(penetration), beta=1.0, reduction="sum")
    return cost / valid.any(dim=0).sum().clamp_min(1)


def run_stage4_carrier_ba(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
    num_steps: int = 70,
    lr_scale_p: float = 0.045,
    samples_per_curve: int = 14,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Jointly optimize shared junction nodes & curve controls under multi-view 2D edge fields + carrier rigidity."""
    if not net.curves:
        return net, {"steps": 0}

    p_med = bundle.median_pixel_scale
    if bundle.stroke_calibration is not None:
        net.stroke_calibration = bundle.stroke_calibration
    is_k_cal = bundle.stroke_calibration is not None and bundle.stroke_calibration.is_3d_kernel_calibrated
    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()

    node_ids = sorted(net.nodes.keys())
    nid_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    node_init = np.stack([net.nodes[nid].position for nid in node_ids], axis=0)
    node_init_t = torch.tensor(node_init, dtype=torch.float32, device=device)
    node_delta = torch.nn.Parameter(torch.zeros_like(node_init_t))

    # Group curves by primitive type for fully vectorized differentiable evaluation
    line_cids: list[int] = []
    arc_cids: list[int] = []
    spline_groups: dict[int, list[int]] = {}
    for cid in sorted(net.curves.keys()):
        c = net.curves[cid]
        if c.primitive_type == "LINE_3D" and len(c.control_points) == 2:
            line_cids.append(cid)
        elif c.primitive_type == "ARC_3D" and len(c.control_points) == 3:
            arc_cids.append(cid)
        else:
            spline_groups.setdefault(len(c.control_points), []).append(cid)

    S = samples_per_curve
    u_grid = torch.linspace(0.0, 1.0, S, dtype=torch.float32, device=device)

    line_start_idx = torch.tensor([nid_to_idx[net.curves[c].start_node_id] for c in line_cids], dtype=torch.long, device=device) if line_cids else None
    line_end_idx = torch.tensor([nid_to_idx[net.curves[c].end_node_id] for c in line_cids], dtype=torch.long, device=device) if line_cids else None

    arc_start_idx = torch.tensor([nid_to_idx[net.curves[c].start_node_id] for c in arc_cids], dtype=torch.long, device=device) if arc_cids else None
    arc_end_idx = torch.tensor([nid_to_idx[net.curves[c].end_node_id] for c in arc_cids], dtype=torch.long, device=device) if arc_cids else None
    arc_mid_init = (
        torch.tensor(np.stack([net.curves[c].control_points[1] for c in arc_cids], axis=0), dtype=torch.float32, device=device)
        if arc_cids
        else None
    )
    arc_mid_delta = torch.nn.Parameter(torch.zeros_like(arc_mid_init)) if arc_mid_init is not None else None

    spline_pack: list[dict[str, Any]] = []
    params: list[torch.nn.Parameter] = [node_delta]
    if arc_mid_delta is not None:
        params.append(arc_mid_delta)

    u_np = np.linspace(0.0, 1.0, S, dtype=np.float64)
    for m_ctrl, cids_m in sorted(spline_groups.items()):
        deg = min(3, m_ctrl - 1)
        B_np, Bdu_np, _, _, _ = bspline_basis_matrices(m_ctrl, u_np, degree=deg)
        s_idx = torch.tensor([nid_to_idx[net.curves[c].start_node_id] for c in cids_m], dtype=torch.long, device=device)
        e_idx = torch.tensor([nid_to_idx[net.curves[c].end_node_id] for c in cids_m], dtype=torch.long, device=device)
        if m_ctrl > 2:
            in_init = torch.tensor(
                np.stack([net.curves[c].control_points[1:-1] for c in cids_m], axis=0), dtype=torch.float32, device=device
            )
            in_delta = torch.nn.Parameter(torch.zeros_like(in_init))
            params.append(in_delta)
        else:
            in_init, in_delta = None, None
        spline_pack.append(
            {
                "m_ctrl": m_ctrl,
                "cids": cids_m,
                "start_idx": s_idx,
                "end_idx": e_idx,
                "in_init": in_init,
                "in_delta": in_delta,
                "B": torch.tensor(B_np, dtype=torch.float32, device=device),
                "B_du": torch.tensor(Bdu_np, dtype=torch.float32, device=device),
                "D2": torch.tensor(np.diff(np.eye(m_ctrl), n=2, axis=0), dtype=torch.float32, device=device) if m_ctrl >= 3 else None,
            }
        )

    # Build universal Carrier Rigidity index tensors!
    # 1) Collinear LINE_3D carriers subdivided across >= 2 segments: keep intermediate junction nodes strictly collinear!
    collinear_triplets: list[tuple[int, int, int]] = []  # (outer_start_idx, mid_node_idx, outer_end_idx)
    cocircular_groups: list[list[int]] = []  # indices into arc_cids sharing a CIRCLE_3D / ARC_3D carrier
    arc_cid_to_pos = {cid: pos for pos, cid in enumerate(arc_cids)}

    for car in net.carriers.values():
        mcids = [c for c in car.member_curve_ids if c in net.curves]
        if len(mcids) < 2:
            continue
        if car.carrier_type == "LINE_3D" and all(net.curves[c].primitive_type == "LINE_3D" for c in mcids):
            # Ordered chain from first curve start to last curve end
            first_nid = net.curves[mcids[0]].start_node_id
            last_nid = net.curves[mcids[-1]].end_node_id
            if first_nid != last_nid and first_nid in nid_to_idx and last_nid in nid_to_idx:
                ia, ib = nid_to_idx[first_nid], nid_to_idx[last_nid]
                inter_nids = set()
                for c_id in mcids:
                    inter_nids.add(net.curves[c_id].start_node_id)
                    inter_nids.add(net.curves[c_id].end_node_id)
                inter_nids.discard(first_nid)
                inter_nids.discard(last_nid)
                for mnid in sorted(inter_nids):
                    if mnid in nid_to_idx:
                        collinear_triplets.append((ia, nid_to_idx[mnid], ib))
        elif car.carrier_type in ("CIRCLE_3D", "ARC_3D"):
            apos = [arc_cid_to_pos[c] for c in mcids if c in arc_cid_to_pos]
            if len(apos) >= 2:
                cocircular_groups.append(apos)

    col_idx_t = torch.tensor(collinear_triplets, dtype=torch.long, device=device) if collinear_triplets else None

    eff_lr_scale = 0.015 if is_k_cal else lr_scale_p
    lr = max(eff_lr_scale * p_med, 1e-6)
    opt = torch.optim.Adam(params, lr=lr)
    max_shift = (0.45 if is_k_cal else 2.0) * p_med
    anchor_w = 0.65 if is_k_cal else 0.04

    init_loss_val = 0.0
    final_loss_val = 0.0

    for step in range(num_steps):
        opt.zero_grad()
        node_pos = node_init_t + torch.clamp(node_delta, -max_shift, max_shift)

        pts_chunks: list[torch.Tensor] = []
        tng_chunks: list[torch.Tensor] = []
        loss_smooth = torch.tensor(0.0, dtype=torch.float32, device=device)

        if line_cids and line_start_idx is not None and line_end_idx is not None:
            pa = node_pos[line_start_idx]
            pb = node_pos[line_end_idx]
            pts_l = ((1.0 - u_grid)[None, :, None] * pa[:, None, :] + u_grid[None, :, None] * pb[:, None, :]).reshape(-1, 3)
            d1_l = (pb - pa)[:, None, :].expand(-1, S, -1).reshape(-1, 3)
            pts_chunks.append(pts_l)
            tng_chunks.append(d1_l)

        arc_p0 = arc_pm = arc_p1 = None
        if arc_cids and arc_start_idx is not None and arc_end_idx is not None and arc_mid_init is not None and arc_mid_delta is not None:
            arc_p0 = node_pos[arc_start_idx]
            arc_pm = arc_mid_init + torch.clamp(arc_mid_delta, -max_shift, max_shift)
            arc_p1 = node_pos[arc_end_idx]
            pts_a, d1_a = evaluate_circular_arc_3pt_torch(arc_p0, arc_pm, arc_p1, u_grid)
            pts_chunks.append(pts_a)
            tng_chunks.append(d1_a)

        for sp in spline_pack:
            p0_s = node_pos[sp["start_idx"]][:, None, :]
            p1_s = node_pos[sp["end_idx"]][:, None, :]
            if sp["in_init"] is not None and sp["in_delta"] is not None:
                pin = sp["in_init"] + torch.clamp(sp["in_delta"], -max_shift, max_shift)
                ctrl_s = torch.cat([p0_s, pin, p1_s], dim=1)
            else:
                ctrl_s = torch.cat([p0_s, p1_s], dim=1)
            pts_s = torch.einsum("sm,nmj->nsj", sp["B"], ctrl_s).reshape(-1, 3)
            d1_s = torch.einsum("sm,nmj->nsj", sp["B_du"], ctrl_s).reshape(-1, 3)
            pts_chunks.append(pts_s)
            tng_chunks.append(d1_s)
            if sp["D2"] is not None:
                d2_c = torch.einsum("km,nmj->nkj", sp["D2"], ctrl_s)
                loss_smooth = loss_smooth + 0.08 * ((d2_c * d2_c).sum(dim=-1) / (p_med * p_med)).mean()

        pts_all = torch.cat(pts_chunks, dim=0)
        tng_all = F.normalize(torch.cat(tng_chunks, dim=0), dim=-1, eps=1e-7)

        # Multi-view 2D edge DT + tangent alignment + free-space + hull loss (chunked for low memory)
        total_edge_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        total_hull_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        total_fsv_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        n_pts = len(pts_all)
        chunk_sz = 18000
        n_chunks = max(1, math.ceil(n_pts / chunk_sz))

        for s in range(0, n_pts, chunk_sz):
            e = min(n_pts, s + chunk_sz)
            Xb = pts_all[s:e]
            Tb = tng_all[s:e]
            Xc = torch.einsum("vij,bj->vbi", evaluator.R, Xb) + evaluator.t[:, None, :]
            z = Xc[:, :, 2].clamp(min=1e-3)
            u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
            v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]
            in_f = (Xc[:, :, 2] > 0.2) & (u >= 1.0) & (u <= evaluator.w - 2.0) & (v >= 1.0) & (v <= evaluator.h - 2.0)

            gx = 2.0 * (u / (evaluator.w - 1.0)) - 1.0
            gy = 2.0 * (v / (evaluator.h - 1.0)) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)

            smp = F.grid_sample(
                evaluator.maps[:, :3, :, :], grid, mode="bilinear", padding_mode="border", align_corners=True
            ).squeeze(-1)
            with torch.no_grad():
                smp_d = F.grid_sample(
                    evaluator.maps[:, 4:6, :, :], grid, mode="nearest", padding_mode="border", align_corners=True
                ).squeeze(-1)
                tgt_t = F.normalize(
                    F.grid_sample(evaluator.tang2d, grid, mode="bilinear", padding_mode="border", align_corners=True)
                    .squeeze(-1)
                    .transpose(1, 2),
                    dim=-1,
                    eps=1e-6,
                )

            out_dt = smp[:, 1, :]
            edt = smp[:, 2, :]
            alpha_d = smp[:, 0, :].detach()
            surf_d = smp_d[:, 0, :]
            d_jump = smp_d[:, 1, :]

            smooth_op = evaluator.has_depth[:, None] & in_f & (alpha_d > 0.95) & (surf_d > 0.2) & (d_jump < 0.004)
            occ = smooth_op & (z.detach() > surf_d + 5.0 * p_med)
            vis = (in_f & (~occ)).float().detach()

            Tc = torch.einsum("vij,bj->vbi", evaluator.R, Tb)
            du = evaluator.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
            dv = evaluator.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
            proj_t = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
            t_align = (proj_t * tgt_t).sum(dim=-1).abs()

            charb_edt = torch.sqrt(torch.clamp(edt, max=6.5) ** 2 + 0.04) - 0.2
            tang_pen = torch.where(edt.detach() <= 3.0, 0.35 * (1.0 - t_align), torch.zeros_like(t_align))
            e_loss_b = ((charb_edt + tang_pen) * vis).sum(dim=0) / vis.sum(dim=0).clamp(min=1.0)
            total_edge_loss = total_edge_loss + e_loss_b.mean() / n_chunks

            in_f_f = in_f.float().detach()
            h_loss_b = (out_dt * in_f_f).sum(dim=0) / in_f_f.sum(dim=0).clamp(min=1.0)
            total_hull_loss = total_hull_loss + h_loss_b.mean() / n_chunks
            total_fsv_loss = total_fsv_loss + _normalized_free_space_loss(surf_d, z, smooth_op, p_med) / n_chunks

        # Universal Carrier Rigidity Loss (keeps subdivided straight lines collinear & closed circles co-circular!)
        loss_carrier = torch.tensor(0.0, dtype=torch.float32, device=device)
        if col_idx_t is not None and len(col_idx_t) > 0:
            p_outer_a = node_pos[col_idx_t[:, 0]]
            p_mid_j = node_pos[col_idx_t[:, 1]]
            p_outer_b = node_pos[col_idx_t[:, 2]]
            chord_ab = p_outer_b - p_outer_a
            dir_ab = chord_ab / torch.linalg.norm(chord_ab, dim=-1, keepdim=True).clamp(min=1e-6)
            perp_vec = torch.linalg.cross(p_mid_j - p_outer_a, dir_ab, dim=-1)
            loss_carrier = loss_carrier + 2.5 * ((perp_vec * perp_vec).sum(dim=-1) / (p_med * p_med)).mean()

        if cocircular_groups and arc_p0 is not None and arc_pm is not None and arc_p1 is not None:
            circ_pen = torch.tensor(0.0, dtype=torch.float32, device=device)
            for grp in cocircular_groups:
                idx_g = torch.tensor(grp, dtype=torch.long, device=device)
                pts_g = torch.cat([arc_p0[idx_g], arc_pm[idx_g], arc_p1[idx_g]], dim=0)
                c_mean = pts_g.mean(dim=0, keepdim=True)
                radii_g = torch.linalg.norm(pts_g - c_mean, dim=-1)
                r_mean = radii_g.mean()
                circ_pen = circ_pen + ((radii_g - r_mean) ** 2).mean() / (p_med * p_med)
            loss_carrier = loss_carrier + 0.6 * (circ_pen / len(cocircular_groups))

        loss_anchor = anchor_w * ((node_pos - node_init_t).pow(2).sum(dim=-1) / (p_med * p_med)).mean()
        loss = total_edge_loss + 1.8 * total_hull_loss + 1.4 * total_fsv_loss + loss_carrier + loss_smooth + loss_anchor

        if step == 0:
            init_loss_val = float(loss.item())
        final_loss_val = float(loss.item())

        loss.backward()
        for p_t in params:
            if p_t.grad is not None:
                p_t.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        opt.step()

    # Write back refined coordinates
    with torch.no_grad():
        clean_nd = torch.nan_to_num(node_delta, nan=0.0, posinf=0.0, neginf=0.0)
        final_nodes = (node_init_t + torch.clamp(clean_nd, -max_shift, max_shift)).cpu().numpy().astype(np.float64)
        for i, nid in enumerate(node_ids):
            net.nodes[nid].position = final_nodes[i]

        if arc_cids and arc_mid_init is not None and arc_mid_delta is not None:
            clean_md = torch.nan_to_num(arc_mid_delta, nan=0.0, posinf=0.0, neginf=0.0)
            final_mids = (arc_mid_init + torch.clamp(clean_md, -max_shift, max_shift)).cpu().numpy().astype(np.float64)
            for i, cid in enumerate(arc_cids):
                net.curves[cid].control_points[1] = final_mids[i]

        for sp in spline_pack:
            if sp["in_init"] is not None and sp["in_delta"] is not None:
                clean_id = torch.nan_to_num(sp["in_delta"], nan=0.0, posinf=0.0, neginf=0.0)
                final_in = (sp["in_init"] + torch.clamp(clean_id, -max_shift, max_shift)).cpu().numpy().astype(np.float64)
                for i, cid in enumerate(sp["cids"]):
                    net.curves[cid].control_points[1:-1] = final_in[i]

    net.sync_endpoints_from_nodes()

    # Post-BA parsimony promotion (promote shallow splines to exact LINE_3D or ARC_3D) & isolated spur prune
    linearized = 0
    arc_promoted = 0
    for cid, c in list(net.curves.items()):
        if c.start_node_id == c.end_node_id:
            del net.curves[cid]
            continue
        if c.primitive_type == "CUBIC_BSPLINE_3D":
            _, pts, _, _ = c.evaluate(num_samples=24)
            ctrl_l, knots_l, deg_l, err_l = fit_clamped_bspline_to_polyline(pts, num_ctrl=2)
            if err_l <= 0.58 * c.pixel_scale:
                c.primitive_type = "LINE_3D"
                c.control_points = ctrl_l
                c.knots = knots_l
                c.degree = deg_l
                linearized += 1
                continue
            ctrl_a, err_a, meta_a = fit_circular_arc_to_polyline(pts, pin_endpoints=True)
            sag_a = (
                float(meta_a["radius"]) * (1.0 - math.cos(0.5 * min(float(meta_a["sweep_rad"]), math.pi)))
                if meta_a.get("valid")
                else 0.0
            )
            if (
                meta_a.get("valid")
                and err_a <= 0.54 * c.pixel_scale
                and err_a <= 0.60 * err_l
                and sag_a >= 1.35 * c.pixel_scale
                and math.radians(15.0) <= meta_a["sweep_rad"] <= math.radians(350.0)
                and 3.0 * c.pixel_scale <= meta_a["radius"] <= 180.0 * c.pixel_scale
            ):
                c.primitive_type = "ARC_3D"
                c.control_points = ctrl_a
                c.knots = clamped_uniform_knots(3, 2)
                c.degree = 2
                arc_promoted += 1

    # Prune isolated floating spurs violating visual hull or unsupported
    pruned = 0
    rem_cids = sorted(net.curves.keys())
    if rem_cids:
        S_pr = 12
        chk_pts = np.concatenate([net.curves[c].evaluate(num_samples=S_pr)[1] for c in rem_cids], axis=0)
        q_pr = evaluator.query_points(chk_pts, pixel_scale=p_med)
        for i_c, cid in enumerate(rem_cids):
            c = net.curves[cid]
            if c.role == "CLOSED_CIRCLE_ARC":
                continue
            sl = slice(i_c * S_pr, (i_c + 1) * S_pr)
            h_viol = float(q_pr["hull_viol_rate"][sl].max())
            m_edt = float(q_pr["edge_cost_mean"][sl].mean())
            d0 = net.nodes[c.start_node_id].degree if c.start_node_id in net.nodes else 1
            d1 = net.nodes[c.end_node_id].degree if c.end_node_id in net.nodes else 1
            if h_viol > 0.10 or (d0 == 1 and d1 == 1 and c.arc_length() < 2.8 * p_med and m_edt > 2.35):
                del net.curves[cid]
                pruned += 1

    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()

    # Calibrate local Darboux surface-normal surflets, decouple horizons, & classify Cole-2008 artist categories
    from .cole_line_taxonomy import classify_cole_line_categories

    ribbon_est = SurfaceRibbonEstimator(bundle=bundle, evaluator=evaluator, device=device)
    rib_stats = ribbon_est.annotate_network_ribbons(net)
    horizon_stats = decouple_static_vs_horizon_curves(net=net, bundle=bundle, evaluator=evaluator, device=device)
    cole_stats = classify_cole_line_categories(net=net, bundle=bundle, evaluator=evaluator, device=device)

    return net, {
        "steps": num_steps,
        "init_loss": round(init_loss_val, 5),
        "final_loss": round(final_loss_val, 5),
        "collinear_carrier_constraints": len(collinear_triplets),
        "cocircular_carrier_groups": len(cocircular_groups),
        "post_ba_linearized": linearized,
        "post_ba_arc_promoted": arc_promoted,
        "pruned_spurs": pruned,
        "ribbon_calibration": rib_stats,
        "horizon_decoupling": horizon_stats,
        "cole_line_taxonomy": cole_stats,
    }
