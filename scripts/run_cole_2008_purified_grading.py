#!/usr/bin/env python3
"""Stratify purified 3D parametric curve networks according to
'Where Do People Draw Lines?' (Cole et al., ACM TOG / SIGGRAPH 2008):

  1. Re-annotates surface Darboux ribbons, static/horizon view modes, 6 physical
     feature mechanisms (`C1`..`C6`), continuous human-drawing consensus probability
     `p_draw in [0, 1]`, and 5 human-consensus grades (`G1`..`G5`) strictly from
     calibrated training views (`held_views_in_grading == 0`).
  2. Saves updated graded 3D curve packages (`curve_network.json` + `curve_controls.npz`)
     and structural layered vector SVGs (`<g id="G1_PRIMARY_CONTOUR">..`).
  3. Evaluates progressive `G1 -> G1..G5` and `L1 -> L5` accuracy on held-out test views.
  4. Renders 3x-supersampled 3D-occluded vector diagnostic plates per scene:
     - 8-Panel (`4x2`) Physical Mechanism, `p_draw` Heatmap & Isolated `G1`..`G5` Decomposition
     - 6-Panel (`3x2`) Progressive Cumulative Human-Drawing Abstraction Ladder
     - 4-Panel (`2x2`) G1 boundary and G2 structural wireframe optimization spotlights
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scipy.spatial import cKDTree

from scripts.run_canonical_shape_experiment import _load_cached_training_rgb_edges, _load_scene_and_base_network
from scripts.run_cole_artist_taxonomy_experiment import PRESET_ORDER, load_saved_network
from scripts.run_three_directions_experiment import _atomic_merge_summary_json
from vec_spline3d_universal.cole_line_taxonomy import (
    COLE_GRADE_SPECS,
    classify_cole_line_categories,
    resolve_artist_filter,
    resolve_cole_grade_filter,
)
from vec_spline3d_universal.g1_boundary_optimizer import (
    compute_view_dependent_g1_promotions,
    optimize_g1_outer_boundaries,
)
from vec_spline3d_universal.g2_wireframe_optimizer import optimize_g2_structural_wireframe
from vec_spline3d_universal.g3_sculptural_optimizer import optimize_g3_sculptural_curves
from vec_spline3d_universal.horizon_decoupling import (
    SurfaceCoupledHorizonRenderer,
    decouple_static_vs_horizon_curves,
)
from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.render_eval import evaluate_network_vs_views, render_gaussian_bank, v05_hash_colors
from vec_spline3d_universal.ribbon_geometry import SurfaceRibbonEstimator
from vec_spline3d_universal.schema import (
    COLE_CATEGORIES,
    COLE_CATEGORY_COLORS,
    COLE_GRADE_COLORS,
    COLE_GRADES,
    CurveNetwork3D,
    ParametricCurvePrimitive,
    cole_consensus_heatmap_rgb,
    resolve_safe_path,
)
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

DEFAULT_SCENES = ("scan24", "ficus", "scan65", "scan37")

GRADE_WIDTH_PX: dict[str, float] = {
    "G1_PRIMARY_CONTOUR": 2.05,
    "G2_STRUCTURAL_CREASE": 1.48,
    "G3_SCULPTURAL_SUGGESTIVE": 1.18,
    "G4_MATERIAL_ALBEDO": 1.05,
    "G5_SHADING_MICRODETAIL": 0.78,
}

GRADE_INK_RGB_U8: dict[str, tuple[int, int, int]] = {
    "G1_PRIMARY_CONTOUR": (18, 20, 26),
    "G2_STRUCTURAL_CREASE": (26, 30, 38),
    "G3_SCULPTURAL_SUGGESTIVE": (44, 48, 58),
    "G4_MATERIAL_ALBEDO": (36, 42, 52),
    "G5_SHADING_MICRODETAIL": (104, 110, 124),
}


def _rgb_float_to_bgr_u8(rgb_f: np.ndarray | tuple[float, float, float]) -> tuple[int, int, int]:
    r = int(round(float(np.clip(rgb_f[0], 0.0, 1.0)) * 255.0))
    g = int(round(float(np.clip(rgb_f[1], 0.0, 1.0)) * 255.0))
    b = int(round(float(np.clip(rgb_f[2], 0.0, 1.0)) * 255.0))
    return (b, g, r)


def _consolidate_g1_2d_boundary_polylines(items_in: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Eliminate multi-azimuth 2D parallel overlaps & weld smooth <=5.5px G1 boundary handoffs."""
    g1_items = [it for it in items_in if it["cole_grade"] == "G1_PRIMARY_CONTOUR" and len(it["uv"]) >= 2]
    other_items = [it for it in items_in if it["cole_grade"] != "G1_PRIMARY_CONTOUR"]
    if len(g1_items) <= 1:
        return items_in

    def _poly_len_and_tang(uv: np.ndarray) -> tuple[float, np.ndarray]:
        diffs = np.diff(uv, axis=0)
        l_px = float(np.linalg.norm(diffs, axis=1).sum())
        tv = np.zeros_like(uv)
        if len(uv) >= 3:
            tv[1:-1] = uv[2:] - uv[:-2]
        tv[0] = uv[1] - uv[0]
        tv[-1] = uv[-1] - uv[-2]
        tn = np.linalg.norm(tv, axis=1, keepdims=True)
        tu = np.where(tn > 1e-6, tv / np.maximum(tn, 1e-6), np.array([[1.0, 0.0]], dtype=np.float64))
        return l_px, tu

    # 1) Parallel 2D overlap deduplication (longest & closed loops take priority)
    cos_28 = math.cos(math.radians(28.0))
    enriched = []
    for it in g1_items:
        uv = np.asarray(it["uv"], dtype=np.float64)
        l_px, tu = _poly_len_and_tang(uv)
        is_closed = l_px >= 18.0 and float(np.linalg.norm(uv[-1] - uv[0])) <= 3.2
        enriched.append((l_px * (1.5 if is_closed else 1.0), l_px, is_closed, uv, tu, it))
    enriched.sort(key=lambda x: x[0], reverse=True)

    kept_g1: list[dict[str, Any]] = []
    kept_trees: list[tuple[cKDTree, np.ndarray, np.ndarray, float]] = []
    for _, l_px, is_closed, uv, tu, it in enriched:
        if l_px < 4.0:
            continue
        if not is_closed and kept_trees:
            dup = False
            for tr_k, uv_k, tu_k, lk in kept_trees:
                if l_px > 0.85 * lk:
                    continue
                d_k, idx_k = tr_k.query(uv, k=1)
                if float(np.median(d_k)) > 4.8:
                    continue
                tk = tu_k[idx_k]
                diff_k = uv - uv_k[idx_k]
                along_k = np.abs(np.sum(diff_k * tk, axis=1))
                lat_k = np.linalg.norm(diff_k - np.sum(diff_k * tk, axis=1, keepdims=True) * tk, axis=1)
                dots = np.abs(np.sum(tu * tk, axis=1))
                if float(np.mean((along_k <= 2.2) & (lat_k <= 4.8) & (dots >= cos_28))) >= 0.74:
                    dup = True
                    break
            if dup:
                continue
        kept_g1.append(dict(it, uv=uv))
        kept_trees.append((cKDTree(uv), uv, tu, l_px))

    # 2) Iterative degree-2 smooth 2D boundary continuation welding (<= 5.5 px gap, <= 34 deg turn)
    cos_34 = math.cos(math.radians(34.0))
    work = kept_g1
    for _round in range(4):
        nw = len(work)
        if nw <= 1:
            break
        ep = np.zeros((2 * nw, 2), dtype=np.float64)
        out_t = np.zeros((2 * nw, 2), dtype=np.float64)
        closed_f = np.zeros(nw, dtype=bool)
        for i, it in enumerate(work):
            uv = it["uv"]
            ep[2 * i] = uv[0]
            ep[2 * i + 1] = uv[-1]
            l_i = float(np.linalg.norm(np.diff(uv, axis=0), axis=1).sum())
            if l_i >= 18.0 and float(np.linalg.norm(uv[-1] - uv[0])) <= 3.2:
                closed_f[i] = True
            kw = min(len(uv) - 1, max(1, len(uv) // 5))
            v0 = uv[0] - uv[kw]
            v1 = uv[-1] - uv[-1 - kw]
            n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
            out_t[2 * i] = v0 / n0 if n0 > 1e-6 else np.array([-1.0, 0.0])
            out_t[2 * i + 1] = v1 / n1 if n1 > 1e-6 else np.array([1.0, 0.0])

        tr_ep = cKDTree(ep)
        cands: list[tuple[float, int, int]] = []
        for ea, eb in tr_ep.query_pairs(r=5.5):
            ca, cb = ea // 2, eb // 2
            if ca == cb or closed_f[ca] or closed_f[cb]:
                continue
            ct = float(np.dot(out_t[ea], -out_t[eb]))
            if ct >= cos_34:
                d_ab = float(np.linalg.norm(ep[ea] - ep[eb]))
                cands.append((d_ab + 4.0 * (1.0 - ct), ea, eb))
        if not cands:
            break
        cands.sort(key=lambda x: x[0])
        used_c: set[int] = set()
        next_w: list[dict[str, Any]] = []
        welds = 0
        for _, ea, eb in cands:
            ca, cb = ea // 2, eb // 2
            if ca in used_c or cb in used_c:
                continue
            used_c.add(ca)
            used_c.add(cb)
            ua = work[ca]["uv"][::-1] if (ea % 2 == 0) else work[ca]["uv"]
            ub = work[cb]["uv"] if (eb % 2 == 0) else work[cb]["uv"][::-1]
            la = float(np.linalg.norm(np.diff(ua, axis=0), axis=1).sum())
            lb = float(np.linalg.norm(np.diff(ub, axis=0), axis=1).sum())
            dom = work[ca] if la >= lb else work[cb]
            merged_uv = np.vstack([ua, ub[1:] if float(np.linalg.norm(ua[-1] - ub[0])) < 1.0 else ub])
            m_it = dict(dom)
            m_it["uv"] = merged_uv
            m_it["is_dynamic"] = bool(work[ca]["is_dynamic"] and work[cb]["is_dynamic"])
            next_w.append(m_it)
            welds += 1
        for i, it in enumerate(work):
            if i not in used_c:
                next_w.append(it)
        work = next_w
        if welds == 0:
            break

    # Drop tiny isolated <= 8 px view-clipped crumbs that connect to nothing
    if len(work) >= 2:
        all_pts = np.vstack([it["uv"] for it in work])
        cleaned: list[dict[str, Any]] = []
        for it in work:
            uv = it["uv"]
            l_px = float(np.linalg.norm(np.diff(uv, axis=0), axis=1).sum())
            if l_px >= 8.5:
                cleaned.append(it)
            else:
                other_pts = np.vstack([o["uv"] for o in work if o is not it])
                d_min = float(np.min(cKDTree(other_pts).query([uv[0], uv[-1]], k=1)[0]))
                if d_min <= 4.5:
                    cleaned.append(it)
        work = cleaned if cleaned else work

    return other_items + work


def _extract_visible_2d_polylines_for_view(
    net: CurveNetwork3D,
    hr: SurfaceCoupledHorizonRenderer,
    view: MultiModalView,
    geom_b: Any,
    device: torch.device,
    *,
    allowed_grades: frozenset[str] | None = None,
    allowed_categories: frozenset[str] | None = None,
    include_dynamic_horizon: bool = True,
    include_dynamic_suggestive: bool = False,
    consolidate_g1_2d: bool = True,
) -> list[dict[str, Any]]:
    """Project visible 3D curve segments & dynamic smooth-surface occluding contours into 2D polylines."""
    p_med = max(float(hr.p_med), 1e-6)
    view_prom_g1: set[int] = (
        compute_view_dependent_g1_promotions(net, view, geom_b=geom_b, hr=hr) if consolidate_g1_2d else set()
    )
    selected: list[ParametricCurvePrimitive] = []
    eff_cats: list[str] = []
    eff_grades: list[str] = []
    pts_chunks: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    offset = 0

    for cid in sorted(net.curves.keys()):
        c = net.curves[cid]
        if cid in view_prom_g1:
            c_cat = "OCCLUDING_CONTOUR"
            c_grd = "G1_PRIMARY_CONTOUR"
        else:
            c_cat = c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE"
            c_grd = c.ribbon.cole_grade if c.ribbon is not None else "G2_STRUCTURAL_CREASE"
        if allowed_categories is not None and c_cat not in allowed_categories:
            continue
        if allowed_grades is not None and c_grd not in allowed_grades:
            continue
        arc_l = c.arc_length(num_samples=28)
        n_s = max(10, min(110, int(math.ceil(arc_l / max(0.65 * p_med, 1e-5)))))
        _, pts_c, _, _, _ = c.evaluate_darboux_frame(num_samples=n_s)
        selected.append(c)
        eff_cats.append(c_cat)
        eff_grades.append(c_grd)
        pts_chunks.append(pts_c)
        slices.append((offset, offset + len(pts_c)))
        offset += len(pts_c)

    items_out: list[dict[str, Any]] = []
    R, t = view.w2c[:3, :3], view.w2c[:3, 3]

    if selected:
        pts_all = np.concatenate(pts_chunks, axis=0)
        is_occ, ndotv = hr.compute_point_occlusion_and_ndotv(pts_all, view, geom_b)
        b_dt = hr.compute_pure_geometry_boundary_dt(geom_b) if consolidate_g1_2d else None
        for idx, c in enumerate(selected):
            s0, s1 = slices[idx]
            vis_m = ~is_occ[s0:s1]
            pts_c = pts_chunks[idx]
            Xc = pts_c @ R.T + t[None, :]
            z = np.maximum(Xc[:, 2], 1e-4)
            u = view.fx * (Xc[:, 0] / z) + view.cx
            v = view.fy * (Xc[:, 1] / z) + view.cy
            vis_m = vis_m & (Xc[:, 2] > 0.15)

            if (
                b_dt is not None
                and c.ribbon is not None
                and c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR"
                and c.ribbon.cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR")
                and c.ribbon.planar_dihedral_deg < 24.0
                and c.ribbon.albedo_contrast < 0.12
            ):
                ui = np.clip(np.rint(u).astype(np.int32), 0, view.width - 1)
                vi = np.clip(np.rint(v).astype(np.int32), 0, view.height - 1)
                ghost_s = (np.abs(ndotv[s0:s1]) > 0.22) & (b_dt[vi, ui] > 6.0)
                vis_m = vis_m & (~ghost_s)

            if c.ribbon is not None and c.ribbon.view_mode == "HORIZON_CONTOUR":
                vis_m = vis_m & (np.abs(ndotv[s0:s1]) <= 1.20 * max(float(c.ribbon.grazing_sigma), 0.16))
            if eff_grades[idx] == "G1_PRIMARY_CONTOUR":
                # 1D hysteresis closing bridges <= 6-sample grazing Z-buffer flickers along G1 silhouettes
                # so 1 continuous 3D boundary stroke never shatters into dotted sub-fragments!
                if int(vis_m.sum()) >= 2:
                    on_idx = np.flatnonzero(vis_m)
                    a_i, b_i = int(on_idx[0]), int(on_idx[-1])
                    for gap_s in range(a_i, b_i):
                        if not vis_m[gap_s]:
                            nxt_on = on_idx[on_idx > gap_s]
                            prv_on = on_idx[on_idx < gap_s]
                            if len(nxt_on) > 0 and len(prv_on) > 0 and int(nxt_on[0] - prv_on[-1]) <= 7:
                                vis_m[gap_s] = True
            if int(vis_m.sum()) < 2:
                continue

            k = 0
            while k < len(vis_m):
                if not vis_m[k]:
                    k += 1
                    continue
                ks = k
                while k < len(vis_m) and vis_m[k]:
                    k += 1
                if k - ks >= 2:
                    uv = np.column_stack([u[ks:k], v[ks:k]])
                    rib = c.ribbon
                    is_v_prom = int(c.curve_id) in view_prom_g1
                    base_sal = float(rib.cole_salience) if rib is not None else 0.74
                    items_out.append(
                        {
                            "curve_id": int(c.curve_id),
                            "uv": uv,
                            "z_med": float(np.median(z[ks:k])),
                            "cole_category": eff_cats[idx],
                            "cole_grade": eff_grades[idx],
                            "p_draw": max(base_sal, 0.90) if is_v_prom else base_sal,
                            "role": "VIEW_PROMOTED_G1" if is_v_prom else c.role,
                            "is_dynamic": False,
                        }
                    )

    want_g1 = (allowed_grades is None) or ("G1_PRIMARY_CONTOUR" in allowed_grades)
    want_c12 = (allowed_categories is None) or bool(
        {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"} & set(allowed_categories)
    )
    dyn_prims = []
    if include_dynamic_horizon and want_g1 and want_c12:
        # Compute static coverage mask strictly from G1 primary contours (including view-promoted polyhedral G1)
        if view_prom_g1:
            g1_cov_net = CurveNetwork3D(
                scene_name=net.scene_name,
                curves={
                    cid: cv
                    for cid, cv in net.curves.items()
                    if (cv.ribbon is not None and cv.ribbon.cole_grade == "G1_PRIMARY_CONTOUR")
                    or (cid in view_prom_g1)
                },
                stroke_calibration=net.stroke_calibration,
            )
            gs_g1 = g1_cov_net.to_line_gaussians(color_mode="ink")
        else:
            gs_g1 = net.to_line_gaussians(
                color_mode="ink",
                allowed_cole_grades=frozenset({"G1_PRIMARY_CONTOUR"}),
            )
        vis_stat = hr.filter_static_bank_for_view(gs_g1, view, geom_b)
        im_stat = render_gaussian_bank(vis_stat, view, device=device, bg_val=1.0)
        cov_mask = np.min(im_stat, axis=2) < 0.86
        _, dyn_prims = hr.extract_dynamic_horizon_gaussians(view, geom_b, cov_mask, color_mode="ink")
    if (include_dynamic_suggestive and allowed_grades is None and
            (allowed_categories is None or "RIDGE_VALLEY_SUGGESTIVE" in allowed_categories)):
        coverage = np.zeros(geom_b.alpha.shape, dtype=np.uint8)
        for item in items_out:
            cv2.polylines(coverage, [np.rint(item["uv"]).astype(np.int32)], False, 1, 1)
        dyn_prims.extend(hr.extract_dynamic_suggestive_contours(view, geom_b, coverage.astype(bool)))
    for dc in dyn_prims:
        d_cat = dc.ribbon.cole_category if dc.ribbon is not None else "EXTERIOR_SILHOUETTE"
        if allowed_categories is not None and d_cat not in allowed_categories:
            continue
        _, pts_d, _, _ = dc.evaluate(num_samples=max(16, len(dc.control_points) * 4))
        Xc = pts_d @ R.T + t[None, :]
        ok = Xc[:, 2] > 0.15
        if int(ok.sum()) < 2:
            continue
        z = np.maximum(Xc[ok, 2], 1e-4)
        uv = np.column_stack([view.fx * (Xc[ok, 0] / z) + view.cx, view.fy * (Xc[ok, 1] / z) + view.cy])
        items_out.append(
            {
                "curve_id": int(dc.curve_id),
                "uv": uv,
                "z_med": float(np.median(z)),
                "cole_category": d_cat,
                "cole_grade": dc.ribbon.cole_grade if dc.ribbon else "G1_PRIMARY_CONTOUR",
                "p_draw": float(dc.ribbon.cole_salience) if dc.ribbon is not None else 0.94,
                "role": dc.role,
                "is_dynamic": True,
            }
        )

    if consolidate_g1_2d and want_g1:
        items_out = _consolidate_g1_2d_boundary_polylines(items_out)

    # Back-to-front painter's sort, drawing higher-consensus primary strokes cleanly on top
    grade_rank = {g: 5 - i for i, g in enumerate(COLE_GRADES)}
    items_out.sort(key=lambda it: (grade_rank.get(it["cole_grade"], 1), it["p_draw"], -it["z_med"]))
    return items_out


def _render_vector_polylines_panel(
    polylines: list[dict[str, Any]],
    out_w: int,
    out_h: int,
    crop_box: tuple[int, int, int, int],
    *,
    color_style: str,
    base_rgb_u8: np.ndarray | None = None,
    ghost_opacity: float = 0.0,
    paper_rgb_u8: tuple[int, int, int] = (252, 251, 248),
) -> np.ndarray:
    """Render 3x-supersampled anti-aliased 2D polylines onto paper or faint reference ghost."""
    ss = 3
    cw, ch = out_w * ss, out_h * ss
    x0, y0, x1, y1 = crop_box

    if base_rgb_u8 is not None and ghost_opacity > 0.0:
        sub = base_rgb_u8[y0:y1, x0:x1]
        ghost = cv2.resize(sub, (cw, ch), interpolation=cv2.INTER_CUBIC if (x1 - x0) < cw else cv2.INTER_AREA)
        gray = cv2.cvtColor(ghost, cv2.COLOR_RGB2GRAY)[..., None].astype(np.float32)
        paper_arr = np.array(paper_rgb_u8, dtype=np.float32)[None, None, :]
        blended = ghost_opacity * (0.45 * ghost.astype(np.float32) + 0.55 * gray) + (1.0 - ghost_opacity) * paper_arr
        canvas_bgr = cv2.cvtColor(np.clip(blended, 0.0, 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    else:
        canvas_bgr = np.full((ch, cw, 3), (paper_rgb_u8[2], paper_rgb_u8[1], paper_rgb_u8[0]), dtype=np.uint8)

    sx = float(cw) / max(float(x1 - x0), 1.0)
    sy = float(ch) / max(float(y1 - y0), 1.0)
    s_mean = 0.5 * (sx + sy)

    for it in polylines:
        uv = it["uv"]
        pts_px = np.column_stack([(uv[:, 0] - x0) * sx, (uv[:, 1] - y0) * sy])
        if (
            np.max(pts_px[:, 0]) < -8
            or np.min(pts_px[:, 0]) > cw + 8
            or np.max(pts_px[:, 1]) < -8
            or np.min(pts_px[:, 1]) > ch + 8
        ):
            continue

        grd = it["cole_grade"]
        cat = it["cole_category"]
        p_d = float(it["p_draw"])
        base_w = GRADE_WIDTH_PX.get(grd, 1.25) * (0.82 + 0.36 * p_d)

        if color_style == "cole_category":
            col_bgr = _rgb_float_to_bgr_u8(COLE_CATEGORY_COLORS.get(cat, np.array([0.2, 0.2, 0.2])))
            thick = max(2, int(round(base_w * 0.92 * min(s_mean, 4.2))))
        elif color_style == "cole_grade":
            col_bgr = _rgb_float_to_bgr_u8(COLE_GRADE_COLORS.get(grd, np.array([0.2, 0.2, 0.2])))
            thick = max(2, int(round(base_w * 0.95 * min(s_mean, 4.2))))
        elif color_style == "consensus_heatmap":
            col_bgr = _rgb_float_to_bgr_u8(cole_consensus_heatmap_rgb(p_d))
            thick = max(2, int(round(base_w * 0.96 * min(s_mean, 4.2))))
        elif color_style == "isolated_grade_accent":
            col_bgr = _rgb_float_to_bgr_u8(COLE_GRADE_COLORS.get(grd, np.array([0.1, 0.1, 0.1])))
            thick = max(3, int(round(1.45 * min(s_mean, 4.2))))
        elif color_style == "per_stroke_rainbow":
            hc = v05_hash_colors(np.array([int(it["curve_id"])], dtype=np.int64))[0]
            col_bgr = _rgb_float_to_bgr_u8(hc)
            thick = max(4, int(round(1.65 * min(s_mean, 4.4))))
        else:
            ink_rgb = GRADE_INK_RGB_U8.get(grd, (24, 28, 36))
            col_bgr = (ink_rgb[2], ink_rgb[1], ink_rgb[0])
            thick = max(1, int(round(base_w * 0.85 * min(s_mean, 4.0))))

        poly_i32 = np.round(pts_px).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas_bgr, [poly_i32], isClosed=False, color=col_bgr, thickness=thick, lineType=cv2.LINE_AA)

        if color_style == "per_stroke_rainbow":
            r_dot = max(4, int(round(2.1 * min(s_mean, 3.8))))
            for ep_xy in (pts_px[0], pts_px[-1]):
                ex, ey = int(round(ep_xy[0])), int(round(ep_xy[1]))
                if -4 <= ex <= cw + 4 and -4 <= ey <= ch + 4:
                    cv2.circle(canvas_bgr, (ex, ey), r_dot + 1, (250, 250, 252), -1, lineType=cv2.LINE_AA)
                    cv2.circle(canvas_bgr, (ex, ey), r_dot - 1, (18, 20, 26), -1, lineType=cv2.LINE_AA)

    out_bgr = cv2.resize(canvas_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def _draw_consensus_colorbar_inset(panel_rgb: np.ndarray) -> np.ndarray:
    """Overlay a clean horizontal colorbar legend for `p_draw in [0.15, 0.95]` at bottom of heatmap panel."""
    out = panel_rgb.copy()
    h, w, _ = out.shape
    bw, bh = min(250, w - 24), 34
    x0, y0 = w - bw - 10, h - bh - 10
    pil = Image.fromarray(out)
    draw = ImageDraw.Draw(pil)
    draw.rectangle([x0, y0, x0 + bw, y0 + bh], fill=(248, 249, 252), outline=(170, 176, 188), width=1)
    bar_x0, bar_x1 = x0 + 10, x0 + bw - 10
    bar_y0, bar_y1 = y0 + 18, y0 + 28
    arr = np.asarray(pil).copy()
    for px in range(bar_x0, bar_x1):
        p_val = 0.12 + 0.84 * (px - bar_x0) / max(1, bar_x1 - bar_x0 - 1)
        rgb_c = (np.clip(cole_consensus_heatmap_rgb(p_val), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        arr[bar_y0:bar_y1, px] = rgb_c
    pil2 = Image.fromarray(arr)
    d2 = ImageDraw.Draw(pil2)
    d2.text((bar_x0, y0 + 3), "p_draw: 0.15 (Low)  ->  0.55  ->  0.95 (High)", fill=(24, 28, 36))
    return np.asarray(pil2)


def export_cole_2008_layered_svg(
    out_svg: Path,
    polylines: list[dict[str, Any]],
    width: int,
    height: int,
    scene: str,
    view_name: str,
) -> Path:
    """Export structural XML SVG grouped into Cole-2008 `G1..G5` layers with `data-p-draw` attributes."""
    dest = resolve_safe_path(out_svg)
    dest.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "version": "1.1",
            "width": str(int(width)),
            "height": str(int(height)),
            "viewBox": f"0 0 {int(width)} {int(height)}",
            "data-paper": "Where Do People Draw Lines? (Cole et al., SIGGRAPH 2008)",
            "data-scene": str(scene),
            "data-view": str(view_name),
        },
    )
    ET.SubElement(
        root,
        "rect",
        {"x": "0", "y": "0", "width": str(int(width)), "height": str(int(height)), "fill": "#fcfbf8"},
    )

    groups: dict[str, ET.Element] = {}
    # Back-to-front SVG layer order: G5 bottom -> G1 top
    for grd in reversed(COLE_GRADES):
        groups[grd] = ET.SubElement(
            root,
            "g",
            {
                "id": grd,
                "data-tier-label": COLE_GRADE_SPECS[grd]["short_en"],
                "fill": "none",
                "stroke-linecap": "round",
                "stroke-linejoin": "round",
            },
        )

    for it in polylines:
        uv = it["uv"]
        if len(uv) < 2:
            continue
        grd = it["cole_grade"]
        p_d = float(it["p_draw"])
        ink_r, ink_g, ink_b = GRADE_INK_RGB_U8.get(grd, (24, 28, 36))
        hex_col = f"#{ink_r:02x}{ink_g:02x}{ink_b:02x}"
        sw = round(GRADE_WIDTH_PX.get(grd, 1.2) * (0.82 + 0.36 * p_d), 3)
        op = round(0.58 + 0.40 * p_d if grd == "G5_SHADING_MICRODETAIL" else 0.85 + 0.14 * p_d, 3)
        cmds = [f"M {uv[0, 0]:.2f} {uv[0, 1]:.2f}"] + [f"L {pt[0]:.2f} {pt[1]:.2f}" for pt in uv[1:]]
        ET.SubElement(
            groups[grd],
            "path",
            {
                "d": " ".join(cmds),
                "stroke": hex_col,
                "stroke-width": str(sw),
                "stroke-opacity": str(op),
                "data-cole-grade": grd,
                "data-is-dynamic": str(bool(it.get("is_dynamic", False))).lower(),
                "data-cole-category": str(it["cole_category"]),
                "data-p-draw": f"{p_d:.4f}",
            },
        )

    tree = ET.ElementTree(root)
    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}.svg")
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, dest)
    return dest


def _atomic_copy(source: Path, destination: Path) -> None:
    dest = resolve_safe_path(destination)
    tmp = resolve_safe_path(dest.with_name(f"{dest.name}.tmp-{os.getpid()}"))
    try:
        shutil.copyfile(resolve_safe_path(source), tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _compose_grid_plate(
    out_path: Path,
    panels: list[np.ndarray],
    titles: list[str],
    banner: str,
    legend_items: list[tuple[tuple[int, int, int], str]],
    cols: int,
    rows: int,
    pw: int,
    ph: int,
) -> Path:
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pad = 12
    top_h = 42
    hdr_h = 30
    leg_h = 34
    tot_w = cols * pw + (cols + 1) * pad
    tot_h = top_h + rows * (ph + hdr_h) + (rows + 1) * pad + leg_h

    grid = Image.new("RGB", (tot_w, tot_h), color=(242, 244, 248))
    draw = ImageDraw.Draw(grid)
    draw.rectangle([0, 0, tot_w, top_h], fill=(22, 28, 40))
    draw.text((pad + 6, 12), banner, fill=(246, 248, 252))

    for idx, (pan, ttl) in enumerate(zip(panels, titles)):
        c_i = idx % cols
        r_i = idx // cols
        ox = pad + c_i * (pw + pad)
        oy = top_h + pad + r_i * (ph + hdr_h + pad)
        draw.rectangle([ox - 1, oy + hdr_h - 1, ox + pw, oy + hdr_h + ph], outline=(194, 200, 210), width=1)
        grid.paste(Image.fromarray(pan), (ox, oy + hdr_h))
        draw.text((ox + 5, oy + 7), ttl, fill=(20, 24, 34))

    lx = pad + 6
    ly = tot_h - leg_h + 7
    draw.text((lx, ly), "Cole et al. (SIGGRAPH 2008) Legend:", fill=(24, 28, 36))
    lx += 238
    for rgb_c, lbl in legend_items:
        draw.rectangle([lx, ly + 1, lx + 14, ly + 13], fill=rgb_c, outline=(40, 44, 52))
        draw.text((lx + 19, ly), lbl, fill=(24, 28, 36))
        lx += int(draw.textlength(lbl)) + 36

    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}.png")
    grid.save(tmp, format="PNG")
    os.replace(tmp, dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade purified 3D line networks by Cole et al. (SIGGRAPH 2008).")
    parser.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES))
    parser.add_argument(
        "--training-edge-cache",
        type=Path,
        default=Path(
            "/home/u00134/Documents/Codex/2026-11-26/experiments-vec-spline3d-v05-docs-vec/work/personalized_npr_training_rgb_cache"
        ),
    )
    parser.add_argument("--artifact-dir", type=Path, default=Path(
        "/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee/cole_2008_grading"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    art_dir = resolve_safe_path(args.artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    summary_json = resolve_safe_path(PROJECT_ROOT / "outputs" / "COLE_2008_PURIFIED_GRADING_SUMMARY.json")

    cat_legend = [
        (tuple(int(round(x * 255)) for x in COLE_CATEGORY_COLORS["EXTERIOR_SILHOUETTE"]), "C1 Exterior Silhouette"),
        (tuple(int(round(x * 255)) for x in COLE_CATEGORY_COLORS["OCCLUDING_CONTOUR"]), "C2 Occluding Contour"),
        (tuple(int(round(x * 255)) for x in COLE_CATEGORY_COLORS["SHARP_CREASE"]), "C3 Sharp 3D Crease"),
        (tuple(int(round(x * 255)) for x in COLE_CATEGORY_COLORS["RIDGE_VALLEY_SUGGESTIVE"]), "C4 Ridge/Valley & Suggestive"),
        (tuple(int(round(x * 255)) for x in COLE_CATEGORY_COLORS["MATERIAL_ALBEDO_EDGE"]), "C5 Material / Albedo"),
        (tuple(int(round(x * 255)) for x in COLE_CATEGORY_COLORS["SHADING_DETAIL_LINE"]), "C6 Shading / Micro-Detail"),
    ]
    grade_legend = [
        (tuple(int(round(x * 255)) for x in COLE_GRADE_COLORS[g]), COLE_GRADE_SPECS[g]["short_en"])
        for g in COLE_GRADES
    ]

    for sc in args.scenes:
        t0 = time.time()
        print(f"\n=== [Cole-2008 Line Grading | {sc}] Loading scene & purified Stage 6 network ===", flush=True)
        bundle, _, crop_box = _load_scene_and_base_network(sc, device)
        assert bundle.surface_ply_path is not None

        train_bundle = replace(bundle, eval_views=[])
        training_rgb = _load_cached_training_rgb_edges(args.training_edge_cache, sc, train_bundle)
        evaluator = GPUViewFieldEvaluator(train_bundle.train_views, device=device)
        detail_ev = GPUViewFieldEvaluator(training_rgb, device=device)

        pre_g1_pkg = resolve_safe_path(
            PROJECT_ROOT / "outputs" / f"personalized_npr_stage6_purified_{sc}" / "stage6_network_pre_g1"
        )
        pur_pkg = (
            pre_g1_pkg
            if (pre_g1_pkg / "curve_network.json").is_file()
            else resolve_safe_path(
                PROJECT_ROOT / "outputs" / f"personalized_npr_stage6_purified_{sc}" / "stage6_network"
            )
        )
        raw_doc = json.loads((pur_pkg / "curve_network.json").read_text(encoding="utf-8"))
        net = load_saved_network(pur_pkg)
        net.stroke_calibration = bundle.stroke_calibration
        net.coaxial_families = list(raw_doc.get("coaxial_families", []))
        net.planar_patches = list(raw_doc.get("planar_patches", []))

        # Re-annotate local Darboux normals, horizon grazing mode & dual-axis Cole-2008 grading strictly on train_bundle
        SurfaceRibbonEstimator(bundle=train_bundle, evaluator=evaluator, device=device).annotate_network_ribbons(net)
        hor_stats = decouple_static_vs_horizon_curves(net=net, bundle=train_bundle, evaluator=evaluator, device=device)
        cole_stats_before_g1 = classify_cole_line_categories(
            net=net, bundle=train_bundle, evaluator=evaluator, device=device, detail_evaluator=detail_ev
        )
        net_before_g1 = copy.deepcopy(net)

        # Optimize G1 into outermost/major-occluding complete boundaries with minimal strokes
        g1_opt_stats = optimize_g1_outer_boundaries(
            net=net, bundle=train_bundle, evaluator=evaluator, device=device
        )

        net_before_g2 = copy.deepcopy(net)
        g2_opt_stats = optimize_g2_structural_wireframe(
            net=net, bundle=train_bundle, evaluator=evaluator, device=device, detail_evaluator=detail_ev
        )
        g3_opt_stats = optimize_g3_sculptural_curves(
            net=net, bundle=train_bundle, evaluator=evaluator, device=device, detail_evaluator=detail_ev
        )
        print(f"  [{sc}] G3 Strokes: {g3_opt_stats['before_g3_curves']} -> {g3_opt_stats['after_g3_curves']} "
              f"(-{g3_opt_stats['reduction_pct']:.1f}%)", flush=True)
        print(
            f"  [{sc}] G2 Strokes: {g2_opt_stats['before_g2_curves']} -> {g2_opt_stats['after_g2_curves']} "
            f"(-{g2_opt_stats['reduction_pct']:.1f}% | par={g2_opt_stats['parallel_absorbed']}, "
            f"bridge={g2_opt_stats['bridged_gaps']}, corners={g2_opt_stats['corners_snapped']}, "
            f"t_junc={g2_opt_stats['t_junctions_snapped']}, snap_g1={g2_opt_stats['endpoints_snapped_g1']}, "
            f"trim_g1={g2_opt_stats['g1_overshoots_trimmed']})", flush=True,
        )

        n_tot_opt = len(net.curves)
        cat_counts_opt = {k: 0 for k in COLE_CATEGORIES}
        grd_counts_opt = {g: 0 for g in COLE_GRADES}
        p_vals_opt: list[float] = []
        for c_o in net.curves.values():
            r_o = c_o.ribbon
            cat_o = r_o.cole_category if r_o is not None else "SHARP_CREASE"
            grd_o = r_o.cole_grade if r_o is not None else "G2_STRUCTURAL_CREASE"
            sal_o = float(r_o.cole_salience) if r_o is not None else 0.74
            cat_counts_opt[cat_o] = cat_counts_opt.get(cat_o, 0) + 1
            grd_counts_opt[grd_o] = grd_counts_opt.get(grd_o, 0) + 1
            p_vals_opt.append(sal_o)

        cole_stats = dict(cole_stats_before_g1)
        cole_stats["total_curves"] = n_tot_opt
        cole_stats["category_counts"] = cat_counts_opt
        cole_stats["category_percentages"] = {
            k: round(100.0 * v / max(1, n_tot_opt), 2) for k, v in cat_counts_opt.items()
        }
        cole_stats["grade_counts"] = grd_counts_opt
        cole_stats["grade_percentages"] = {
            g: round(100.0 * v / max(1, n_tot_opt), 2) for g, v in grd_counts_opt.items()
        }
        cole_stats["g1_boundary_optimization"] = g1_opt_stats
        cole_stats["g2_wireframe_optimization"] = g2_opt_stats
        cole_stats["g3_sculptural_optimization"] = g3_opt_stats
        net.metadata["g2_wireframe_optimization"] = g2_opt_stats
        net.metadata["g3_sculptural_optimization"] = g3_opt_stats
        net.metadata["cole_line_taxonomy"] = cole_stats
        net.metadata["horizon_decoupling"] = hor_stats
        net.metadata["g1_boundary_optimization"] = g1_opt_stats

        out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"cole_2008_graded_{sc}")
        out_dir.mkdir(parents=True, exist_ok=True)
        net.save_package(out_dir / "graded_network", include_derived=False)

        print(
            f"  [{sc}] G1 Strokes: {g1_opt_stats['before_g1_curves']} -> {g1_opt_stats['after_g1_curves']} "
            f"(-{g1_opt_stats['reduction_pct']:.1f}% | prom3d={g1_opt_stats.get('promoted_outer_g2_to_g1', 0)}, "
            f"loops={g1_opt_stats['closed_loop_boundaries']}, "
            f"bridges={g1_opt_stats['bridged_silhouette_gaps']}, demoted={g1_opt_stats['demoted_interior_to_g2_g3']}) | "
            f"Total={n_tot_opt} | Grades={grd_counts_opt}",
            flush=True,
        )

        hr = SurfaceCoupledHorizonRenderer(
            surface_ply_path=bundle.surface_ply_path,
            net=net,
            train_views_for_orientation=bundle.train_views,
            device=device,
        )

        # Evaluate progressive G1..G5 cumulative ladder on held-out test views
        grade_ladder_eval: dict[str, Any] = {}
        for g_key in COLE_GRADES:
            g_set, _ = resolve_cole_grade_filter(g_key, isolated=False)
            if g_key == "G1_PRIMARY_CONTOUR" and bundle.eval_views:
                p_list, r_list, f1_list, ch_list, c_cnts = [], [], [], [], []
                for ev_vw in bundle.eval_views:
                    gb_ev = hr.render_geometry_buffer(ev_vw)
                    prom_ev = compute_view_dependent_g1_promotions(net, ev_vw, geom_b=gb_ev, hr=hr)
                    sub_ev = CurveNetwork3D(
                        scene_name=net.scene_name,
                        curves={
                            cid: c
                            for cid, c in net.curves.items()
                            if (c.ribbon is not None and c.ribbon.cole_grade in g_set) or (cid in prom_ev)
                        },
                        nodes=net.nodes,
                        carriers=net.carriers,
                        stroke_calibration=net.stroke_calibration,
                    )
                    res_ev = evaluate_network_vs_views(
                        sub_ev,
                        [ev_vw],
                        bundle.train_views,
                        bundle.median_pixel_scale,
                        surface_ply_path=bundle.surface_ply_path,
                        device=device,
                        horizon_renderer=hr,
                    )
                    p_list.append(float(res_ev["precision_2_5px_pct"]))
                    r_list.append(float(res_ev["recall_2_5px_pct"]))
                    f1_list.append(float(res_ev["f1_2_5px_pct"]))
                    ch_list.append(float(res_ev["bidirectional_chamfer_2d_px"]))
                    c_cnts.append(len(sub_ev.curves))
                mean_c = int(round(float(np.mean(c_cnts))))
                grade_ladder_eval[g_key] = {
                    "cumulative_curves": mean_c,
                    "cumulative_pct": round(100.0 * mean_c / max(1, len(net.curves)), 2),
                    "precision_2_5px_pct": round(float(np.mean(p_list)), 3),
                    "recall_2_5px_pct": round(float(np.mean(r_list)), 3),
                    "f1_2_5px_pct": round(float(np.mean(f1_list)), 3),
                    "chamfer_2d_px": round(float(np.mean(ch_list)), 3),
                }
            else:
                sub_net = CurveNetwork3D(
                    scene_name=net.scene_name,
                    curves={
                        cid: c for cid, c in net.curves.items() if c.ribbon is not None and c.ribbon.cole_grade in g_set
                    },
                    nodes=net.nodes,
                    carriers=net.carriers,
                    stroke_calibration=net.stroke_calibration,
                )
                ev_g = evaluate_network_vs_views(
                    sub_net,
                    bundle.eval_views,
                    bundle.train_views,
                    bundle.median_pixel_scale,
                    surface_ply_path=bundle.surface_ply_path,
                    device=device,
                    horizon_renderer=hr,
                )
                grade_ladder_eval[g_key] = {
                    "cumulative_curves": len(sub_net.curves),
                    "cumulative_pct": round(100.0 * len(sub_net.curves) / max(1, len(net.curves)), 2),
                    "precision_2_5px_pct": round(float(ev_g["precision_2_5px_pct"]), 3),
                    "recall_2_5px_pct": round(float(ev_g["recall_2_5px_pct"]), 3),
                    "f1_2_5px_pct": round(float(ev_g["f1_2_5px_pct"]), 3),
                    "chamfer_2d_px": round(float(ev_g["bidirectional_chamfer_2d_px"]), 3),
                }

        # Also evaluate L1..L5 mechanism presets on held-out test views
        mech_ladder_eval: dict[str, Any] = {}
        for p_key in PRESET_ORDER:
            cats, min_sal = resolve_artist_filter(preset=p_key)
            n_k = sum(1 for c in net.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
            ev_l = evaluate_network_vs_views(
                net,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                surface_ply_path=bundle.surface_ply_path,
                device=device,
                horizon_renderer=hr,
                allowed_cole_categories=cats,
                min_cole_salience=min_sal,
            )
            mech_ladder_eval[p_key] = {
                "cumulative_curves": int(n_k),
                "cumulative_pct": round(100.0 * n_k / max(1, len(net.curves)), 2),
                "precision_2_5px_pct": round(float(ev_l["precision_2_5px_pct"]), 3),
                "recall_2_5px_pct": round(float(ev_l["recall_2_5px_pct"]), 3),
                "f1_2_5px_pct": round(float(ev_l["f1_2_5px_pct"]), 3),
            }

        # Render visual plates on primary held-out view
        vw = bundle.eval_views[0]
        geom_b = hr.render_geometry_buffer(vw)
        prom_primary_ids = compute_view_dependent_g1_promotions(net, vw, geom_b=geom_b, hr=hr)
        g1_opt_stats["view_dependent_promoted_g2_primary_view"] = len(prom_primary_ids)
        full_box = (0, 0, vw.width, vw.height)
        zoom_box = crop_box if crop_box is not None else full_box
        ref_u8 = (
            (np.clip(vw.rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            if vw.rgb is not None
            else np.full((vw.height, vw.width, 3), 245, dtype=np.uint8)
        )

        all_polys = _extract_visible_2d_polylines_for_view(net, hr, vw, geom_b, device, include_dynamic_suggestive=True)
        svg_path = export_cole_2008_layered_svg(
            out_dir / f"{sc}_{vw.view_name}_cole_2008_grades.svg",
            all_polys,
            vw.width,
            vw.height,
            sc,
            vw.view_name,
        )

        # Build 8-panel (4x2) Physical Mechanism, Consensus Heatmap & Isolated G1..G5 Decomposition (Full & Zoom)
        for tag, cbox in (("full", full_box), ("zoom", zoom_box)):
            pw, ph = 430, 430
            x0, y0, x1, y1 = cbox
            ref_crop = cv2.resize(
                ref_u8[y0:y1, x0:x1],
                (pw, ph),
                interpolation=cv2.INTER_CUBIC if (x1 - x0) < pw else cv2.INTER_AREA,
            )
            p_mech = _render_vector_polylines_panel(all_polys, pw, ph, cbox, color_style="cole_category")
            p_heat = _draw_consensus_colorbar_inset(
                _render_vector_polylines_panel(all_polys, pw, ph, cbox, color_style="consensus_heatmap")
            )

            iso_panels: list[np.ndarray] = []
            iso_titles: list[str] = []
            for grd in COLE_GRADES:
                g_polys = [it for it in all_polys if it["cole_grade"] == grd]
                g_cnt = cole_stats["grade_counts"][grd]
                g_pct = cole_stats["grade_percentages"][grd]
                g_p_vals = [
                    float(c.ribbon.cole_salience)
                    for c in net.curves.values()
                    if c.ribbon is not None and c.ribbon.cole_grade == grd
                ]
                mean_p = float(np.mean(g_p_vals)) if g_p_vals else 0.0
                pan_g = _render_vector_polylines_panel(
                    g_polys,
                    pw,
                    ph,
                    cbox,
                    color_style="isolated_grade_accent",
                    base_rgb_u8=ref_u8,
                    ghost_opacity=0.16,
                )
                iso_panels.append(pan_g)
                spec_g = COLE_GRADE_SPECS[grd]
                iso_titles.append(f"Isolated {spec_g['short_en']} ({g_cnt} | {g_pct:.1f}% | p={mean_p:.2f})")

            panels_8 = [ref_crop, p_mech, p_heat] + iso_panels
            titles_8 = [
                f"[1] Held-Out Reference RGB ({vw.view_name})",
                f"[2] Cole-2008 6 Physical Mechanisms (C1..C6)",
                f"[3] Human Consensus Probability p_draw (p50={cole_stats['consensus_prob_quantiles']['p50']:.2f})",
            ] + [f"[{i + 4}] {t}" for i, t in enumerate(iso_titles)]

            p8_out = _compose_grid_plate(
                out_dir / f"cole_2008_{sc}_decomposition_{tag}.png",
                panels_8,
                titles_8,
                f"[{sc} | {tag.upper()}] 'Where Do People Draw Lines?' (Cole et al., SIGGRAPH 2008) - "
                f"6 Physical Mechanisms, Consensus p_draw & Isolated G1..G5 Tiers ({len(net.curves)} Purified 3D Curves)",
                cat_legend,
                cols=4,
                rows=2,
                pw=pw,
                ph=ph,
            )
            _atomic_copy(p8_out, art_dir / p8_out.name)

        # Build 6-panel (3x2) Progressive Cumulative Human-Drawing Ladder (Zoom)
        pw_l, ph_l = 480, 480
        x0, y0, x1, y1 = zoom_box
        ref_z = cv2.resize(
            ref_u8[y0:y1, x0:x1],
            (pw_l, ph_l),
            interpolation=cv2.INTER_CUBIC if (x1 - x0) < pw_l else cv2.INTER_AREA,
        )
        # Split panel 1: top-left Reference RGB | bottom-right Color-Coded G1..G5 Map
        grade_map_z = _render_vector_polylines_panel(all_polys, pw_l, ph_l, zoom_box, color_style="cole_grade")
        yy, xx = np.meshgrid(np.arange(ph_l), np.arange(pw_l), indexing="ij")
        split_line = 0.45 * pw_l - 0.10 * (yy - 0.5 * ph_l)
        split_p1 = grade_map_z.copy()
        split_p1[xx < split_line] = ref_z[xx < split_line]
        split_p1[np.abs(xx - split_line) <= 1.5] = np.array([225, 58, 44], dtype=np.uint8)

        ladder_panels = [split_p1]
        ladder_titles = [f"[1] Held-Out RGB / G1..G5 Tier Map ({vw.view_name})"]
        for idx_g, g_key in enumerate(COLE_GRADES):
            g_set, _ = resolve_cole_grade_filter(g_key, isolated=False)
            cum_polys = [it for it in all_polys if it["cole_grade"] in g_set]
            pan_c = _render_vector_polylines_panel(cum_polys, pw_l, ph_l, zoom_box, color_style="hierarchical_ink")
            ev_info = grade_ladder_eval[g_key]
            code = COLE_GRADE_SPECS[g_key]["code"]
            short_n = COLE_GRADE_SPECS[g_key]["short_en"].split(" ", 1)[1]
            ladder_panels.append(pan_c)
            ladder_titles.append(
                f"[{idx_g + 2}] G1..{code} (+{short_n}): {ev_info['cumulative_curves']} ({ev_info['cumulative_pct']:.0f}%) | "
                f"P={ev_info['precision_2_5px_pct']:.1f}% F1={ev_info['f1_2_5px_pct']:.1f}%"
            )

        p6_out = _compose_grid_plate(
            out_dir / f"cole_2008_{sc}_progressive_ladder.png",
            ladder_panels,
            ladder_titles,
            f"[{sc}] Progressive Human-Drawing Consensus Ladder (G1 Primary Contours -> G1..G4 Clean Illustration -> G1..G5 Full Detail)",
            grade_legend,
            cols=3,
            rows=2,
            pw=pw_l,
            ph=ph_l,
        )
        _atomic_copy(p6_out, art_dir / p6_out.name)

        # Build Dedicated 4-Panel (2x2) Before-vs-After Isolated G1 Minimal-Stroke Boundary Spotlight (Full & Zoom)
        hr_bef = SurfaceCoupledHorizonRenderer(
            surface_ply_path=bundle.surface_ply_path,
            net=net_before_g1,
            train_views_for_orientation=bundle.train_views,
            device=device,
        )
        g1_only_set = frozenset({"G1_PRIMARY_CONTOUR"})
        polys_g1_bef = _extract_visible_2d_polylines_for_view(
            net_before_g1,
            hr_bef,
            vw,
            geom_b,
            device,
            allowed_grades=g1_only_set,
            consolidate_g1_2d=False,
        )
        polys_g1_aft = [it for it in all_polys if it["cole_grade"] == "G1_PRIMARY_CONTOUR"]
        n_vis_bef = len(polys_g1_bef)
        n_vis_aft_stat = sum(1 for it in polys_g1_aft if not it["is_dynamic"])
        n_vis_aft_dyn = sum(1 for it in polys_g1_aft if it["is_dynamic"])

        g2_grades = frozenset({"G2_STRUCTURAL_CREASE"})
        before_g2, after_g2 = [
            _extract_visible_2d_polylines_for_view(
                snapshot, hr, vw, geom_b, device, allowed_grades=g2_grades,
                include_dynamic_horizon=False, consolidate_g1_2d=False,
            ) for snapshot in (net_before_g2, net)
        ]
        structural_g1 = _extract_visible_2d_polylines_for_view(
            net, hr, vw, geom_b, device, allowed_grades=g1_only_set,
            include_dynamic_horizon=False, consolidate_g1_2d=False,
        )
        g1_legend = [
            ((220, 32, 42), "Complete G1 Boundary Ink"),
            ((36, 152, 236), "Distinct Color = 1 Continuous Stroke"),
            ((20, 22, 28), "Black Dot = Stroke Start/End"),
        ]
        for tag, cbox in (("full", full_box), ("zoom", zoom_box)):
            pw_g, ph_g = 480, 480
            x0, y0, x1, y1 = cbox
            ref_g = cv2.resize(
                ref_u8[y0:y1, x0:x1],
                (pw_g, ph_g),
                interpolation=cv2.INTER_CUBIC if (x1 - x0) < pw_g else cv2.INTER_AREA,
            )
            pan_bef_rb = _render_vector_polylines_panel(
                polys_g1_bef, pw_g, ph_g, cbox, color_style="per_stroke_rainbow", base_rgb_u8=ref_u8, ghost_opacity=0.14
            )
            pan_aft_rb = _render_vector_polylines_panel(
                polys_g1_aft, pw_g, ph_g, cbox, color_style="per_stroke_rainbow", base_rgb_u8=ref_u8, ghost_opacity=0.14
            )
            pan_aft_ink = _render_vector_polylines_panel(
                polys_g1_aft,
                pw_g,
                ph_g,
                cbox,
                color_style="isolated_grade_accent",
                base_rgb_u8=ref_u8,
                ghost_opacity=0.15,
            )
            p_g1_out = _compose_grid_plate(
                out_dir / f"g1_minimal_boundary_{sc}_{tag}.png",
                [ref_g, pan_bef_rb, pan_aft_rb, pan_aft_ink],
                [
                    f"[1] Held-Out Reference RGB ({vw.view_name})",
                    f"[2] Before: Fragmented G1 ({g1_opt_stats['before_g1_curves']} 3D / {n_vis_bef} vis strokes)",
                    f"[3] After: Minimal-Stroke G1 ({g1_opt_stats['after_g1_curves']} 3D +{n_vis_aft_dyn}d / {n_vis_aft_stat + n_vis_aft_dyn} vis strokes)",
                    f"[4] After: Complete G1 Outer Boundary (med len={g1_opt_stats['median_g1_stroke_len_p']:.1f}p, P={grade_ladder_eval['G1_PRIMARY_CONTOUR']['precision_2_5px_pct']:.1f}%)",
                ],
                f"[{sc} | {tag.upper()}] Isolated G1 Optimization: Complete Outer Boundary in Minimal Strokes "
                f"({g1_opt_stats['before_g1_curves']} -> {g1_opt_stats['after_g1_curves']} 3D G1 Strokes, -{g1_opt_stats['reduction_pct']:.1f}%)",
                g1_legend,
                cols=2,
                rows=2,
                pw=pw_g,
                ph=ph_g,
            )
            _atomic_copy(p_g1_out, art_dir / p_g1_out.name)
            panels = [ref_g]
            for items, style in ((before_g2, "per_stroke_rainbow"), (after_g2, "per_stroke_rainbow"),
                                 (after_g2 + structural_g1, "isolated_grade_accent")):
                panels.append(_render_vector_polylines_panel(
                    items, pw_g, ph_g, cbox, color_style=style, base_rgb_u8=ref_u8, ghost_opacity=0.14
                ))
            g2_plate = _compose_grid_plate(
                out_dir / f"g2_wireframe_opt_{sc}_{tag}.png", panels,
                [f"[1] Held-Out Reference RGB ({vw.view_name})",
                 f"[2] Before G2 | {g2_opt_stats['before_g2_curves']} 3D / {len(before_g2)} visible",
                 f"[3] After G2 | {g2_opt_stats['after_g2_curves']} 3D / {len(after_g2)} visible",
                 f"[4] G1..G2 | Held-out precision {grade_ladder_eval['G2_STRUCTURAL_CREASE']['precision_2_5px_pct']:.1f}%"],
                f"[{sc} | {tag.upper()}] G2 wireframe | {g2_opt_stats['before_g2_curves']} -> "
                f"{g2_opt_stats['after_g2_curves']} 3D (-{g2_opt_stats['reduction_pct']:.1f}%) | "
                f"{len(before_g2)} -> {len(after_g2)} visible | med/P90 "
                f"{g2_opt_stats['median_g2_stroke_len_p']:.1f}/{g2_opt_stats['p90_g2_stroke_len_p']:.1f} p",
                [((20, 22, 28), "Black Dot = Stroke Start/End")], cols=2, rows=2, pw=pw_g, ph=ph_g,
            )
            _atomic_copy(g2_plate, art_dir / g2_plate.name)

        elapsed = round(time.time() - t0, 2)
        payload = {
            "primary_view": vw.view_name,
            "held_views_in_grading": len(train_bundle.eval_views),
            "wall_seconds": elapsed,
            "g1_boundary_optimization": g1_opt_stats,
            "g2_wireframe_optimization": g2_opt_stats,
            "g3_sculptural_optimization": g3_opt_stats,
            "cole_taxonomy": cole_stats,
            "grade_ladder_held_eval": grade_ladder_eval,
            "mechanism_ladder_held_eval": mech_ladder_eval,
            "layered_svg": str(svg_path),
            "figures": {
                "g2_wireframe_full": str(art_dir / f"g2_wireframe_opt_{sc}_full.png"),
                "g2_wireframe_zoom": str(art_dir / f"g2_wireframe_opt_{sc}_zoom.png"),
                "g1_minimal_full": str(art_dir / f"g1_minimal_boundary_{sc}_full.png"),
                "g1_minimal_zoom": str(art_dir / f"g1_minimal_boundary_{sc}_zoom.png"),
                "decomposition_full": str(art_dir / f"cole_2008_{sc}_decomposition_full.png"),
                "decomposition_zoom": str(art_dir / f"cole_2008_{sc}_decomposition_zoom.png"),
                "progressive_ladder": str(art_dir / f"cole_2008_{sc}_progressive_ladder.png"),
            },
        }
        _atomic_merge_summary_json(summary_json, sc, payload)
        print(f"[Cole-2008 Line Grading | {sc}] Done in {elapsed:.1f}s -> {summary_json}", flush=True)


if __name__ == "__main__":
    main()
