#!/usr/bin/env python3
"""Benchmark & visual gallery for L1-L5 Progressive Stratified Curve Defragmentation & Macro-Reparameterization."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_cole_artist_taxonomy_experiment import PRESET_ORDER, ZOOM_CROPS, load_saved_network
from vec_spline3d_universal.cole_line_taxonomy import (
    ARTIST_STYLE_PRESETS,
    classify_cole_line_categories,
    resolve_artist_filter,
)
from vec_spline3d_universal.horizon_decoupling import (
    SurfaceCoupledHorizonRenderer,
    decouple_static_vs_horizon_curves,
)
from vec_spline3d_universal.multimodal_data import MultiModalView, load_line_kernel_v05_scene_bundle
from vec_spline3d_universal.progressive_level_consolidator import consolidate_network_by_cole_levels
from vec_spline3d_universal.render_eval import (
    draw_vector_junctions_overlay,
    evaluate_network_vs_views,
    render_gaussian_bank,
    render_surface_coupled_network_view,
    v05_hash_colors,
)
from vec_spline3d_universal.ribbon_geometry import SurfaceRibbonEstimator
from vec_spline3d_universal.schema import CurveNetwork3D, resolve_safe_path
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

V05_SCENES = ("scan24", "ficus", "scan65")


def _per_stroke_distinct_gaussians(
    net: CurveNetwork3D,
    allowed_cats: frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    """Color each individual 3D curve primitive with a deterministic hash color so fragmentation vs macro-strokes are obvious."""
    gs = net.to_line_gaussians(
        color_mode="primitive",
        use_ribbon_surflets=True,
        allowed_cole_categories=allowed_cats,
    )
    if len(gs["means"]) > 0 and "primitive_id" in gs:
        gs["colors"] = v05_hash_colors(gs["primitive_id"].astype(np.int64))
    return gs


PARAMETRIC_TYPE_COLORS: dict[str, tuple[float, float, float]] = {
    "LINE_3D": (0.09, 0.37, 0.88),        # Cobalt Blue: 2-pt exact straight line
    "ARC_3D": (0.88, 0.20, 0.18),         # Crimson: 3-pt exact circular arc
    "BEZIER_4PT": (0.08, 0.64, 0.31),     # Emerald Green: 4-pt single-span cubic Bezier
    "SPLINE_MULTI": (0.58, 0.22, 0.82),   # Royal Purple: >=5-pt multi-span B-spline
}


def _parametric_class_key(c: Any) -> str:
    if c.primitive_type == "LINE_3D":
        return "LINE_3D"
    if c.primitive_type == "ARC_3D":
        return "ARC_3D"
    if len(c.control_points) <= 4:
        return "BEZIER_4PT"
    return "SPLINE_MULTI"


def _parametric_typed_gaussians(
    net: CurveNetwork3D,
    allowed_cats: frozenset[str] | None = None,
    use_ribbon_surflets: bool = True,
) -> dict[str, np.ndarray]:
    """Color each 3D curve primitive by its parametric family (LINE_3D / ARC_3D / 4-pt Bezier / Multi-Spline)."""
    gs = net.to_line_gaussians(
        color_mode="primitive",
        use_ribbon_surflets=use_ribbon_surflets,
        allowed_cole_categories=allowed_cats,
    )
    if len(gs["means"]) > 0 and "primitive_id" in gs:
        pids = gs["primitive_id"].astype(np.int64)
        cols = np.zeros((len(pids), 3), dtype=np.float64)
        for uid in np.unique(pids):
            c_obj = net.curves.get(int(uid))
            col = PARAMETRIC_TYPE_COLORS[_parametric_class_key(c_obj)] if c_obj is not None else (0.4, 0.4, 0.4)
            cols[pids == uid] = col
        gs["colors"] = cols
    return gs


def _draw_parametric_endpoints_overlay(
    base_rgb: np.ndarray,
    curves: list[Any],
    view: MultiModalView,
    horizon_renderer: SurfaceCoupledHorizonRenderer,
    geom_buffer: Any,
) -> np.ndarray:
    """Draw crisp vector endpoint markers at the start/end control points of visible parametric curves."""
    canvas = (np.clip(base_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).copy()
    if not curves:
        return canvas
    ep_pts = np.vstack([[c.control_points[0], c.control_points[-1]] for c in curves])
    is_occ, _ = horizon_renderer.compute_point_occlusion_and_ndotv(ep_pts, view, geom_buffer)

    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    drawn_uv: list[tuple[int, int]] = []
    for idx_e, pt in enumerate(ep_pts):
        c_parent = curves[idx_e // 2]
        if c_parent.role != "DYNAMIC_HORIZON" and is_occ[idx_e]:
            continue
        xc = R @ pt + t
        if xc[2] <= 0.2:
            continue
        u = int(round(view.fx * (xc[0] / xc[2]) + view.cx))
        v = int(round(view.fy * (xc[1] / xc[2]) + view.cy))
        if 0 <= u < view.width and 0 <= v < view.height:
            if any((u - du) ** 2 + (v - dv) ** 2 <= 4 for du, dv in drawn_uv):
                continue
            drawn_uv.append((u, v))
            cv2.circle(canvas, (u, v), 2, (20, 20, 25), -1, lineType=cv2.LINE_AA)
    return canvas


def save_l1_macro_consolidation_spotlight(
    out_path: Path,
    view: MultiModalView,
    net_before: CurveNetwork3D,
    net_after: CurveNetwork3D,
    hr_before: SurfaceCoupledHorizonRenderer,
    hr_after: SurfaceCoupledHorizonRenderer,
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """5-column spotlight comparing fragmented L1 vs parsimoniously parameterized L1 (`LINE / ARC / 4-pt Bezier`)."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    geom_b = hr_before.render_geometry_buffer(view)

    l1_cats, _ = resolve_artist_filter(preset="L1_contour_only")
    l1_bef_curves = [c for c in net_before.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l1_cats]
    l1_aft_curves = [c for c in net_after.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l1_cats]
    n_l1_bef, n_l1_aft = len(l1_bef_curves), len(l1_aft_curves)

    bef_ink_gs = net_before.to_line_gaussians(color_mode="ink", allowed_cole_categories=l1_cats)
    bef_col_gs = _per_stroke_distinct_gaussians(net_before, allowed_cats=l1_cats)
    aft_ink_gs = net_after.to_line_gaussians(color_mode="ink", allowed_cole_categories=l1_cats)
    aft_typ_gs = _parametric_typed_gaussians(net_after, allowed_cats=l1_cats)

    bef_vis_ink = hr_before.filter_static_bank_for_view(bef_ink_gs, view, geom_b)
    bef_vis_col = hr_before.filter_static_bank_for_view(bef_col_gs, view, geom_b)
    p2_u8 = (render_gaussian_bank(bef_vis_ink, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)
    p3_u8 = (render_gaussian_bank(bef_vis_col, view, device=device, bg_val=1.0) * 255.0 + 0.5).astype(np.uint8)

    aft_ink_f, n_dyn = render_surface_coupled_network_view(
        aft_ink_gs, view, hr_after, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=l1_cats
    )
    p4_u8 = (aft_ink_f * 255.0 + 0.5).astype(np.uint8)

    # Render Panel 5 colored by exact parametric family (LINE_3D / ARC_3D / 4-pt Bezier / Multi-Spline) + Endpoint Nodes!
    stat_vis_typ = hr_after.filter_static_bank_for_view(aft_typ_gs, view, geom_b)
    stat_vis_ink = hr_after.filter_static_bank_for_view(aft_ink_gs, view, geom_b)
    stat_mask = (1.0 - render_gaussian_bank(stat_vis_ink, view, device=device, bg_val=1.0).mean(axis=2)) > 0.07
    _, dyn_prims = hr_after.extract_dynamic_horizon_gaussians(
        view=view, geom=geom_b, static_covered_mask=stat_mask, color_mode="ink", allowed_cole_categories=l1_cats
    )
    if dyn_prims:
        dyn_net = CurveNetwork3D(
            scene_name="dyn_tmp",
            curves={c.curve_id: c for c in dyn_prims},
            stroke_calibration=net_after.stroke_calibration,
        )
        dyn_typ_gs = _parametric_typed_gaussians(dyn_net, allowed_cats=None, use_ribbon_surflets=False)
        comb_typ_gs = {
            k: np.concatenate([stat_vis_typ[k], dyn_typ_gs[k]], axis=0)
            for k in ("means", "covariance", "opacity", "colors")
        }
    else:
        comb_typ_gs = stat_vis_typ

    p5_base = render_gaussian_bank(comb_typ_gs, view, device=device, bg_val=1.0)
    vis_pids = (
        set(np.unique(stat_vis_typ["primitive_id"]).astype(int).tolist())
        if "primitive_id" in stat_vis_typ and len(stat_vis_typ["primitive_id"]) > 0
        else {c.curve_id for c in l1_aft_curves}
    )
    vis_l1_static = [c for c in l1_aft_curves if c.curve_id in vis_pids]
    p5_u8 = _draw_parametric_endpoints_overlay(p5_base, vis_l1_static + dyn_prims, view, hr_after, geom_b)

    all_l1_p = l1_aft_curves + dyn_prims
    cnt_line = sum(1 for c in all_l1_p if _parametric_class_key(c) == "LINE_3D")
    cnt_arc = sum(1 for c in all_l1_p if _parametric_class_key(c) == "ARC_3D")
    cnt_bez = sum(1 for c in all_l1_p if _parametric_class_key(c) == "BEZIER_4PT")
    cnt_spl = sum(1 for c in all_l1_p if _parametric_class_key(c) == "SPLINE_MULTI")

    red_pct = 100.0 * (1.0 - n_l1_aft / max(1, n_l1_bef))
    panels = [rgb_u8, p2_u8, p3_u8, p4_u8, p5_u8]
    titles = [
        f"{net_after.scene_name} {view.view_name} (Reference)",
        f"L1 Before: Fragmented ({n_l1_bef} static segs)",
        "L1 Before: Per-Fragment Colors",
        f"L1 Parametric Ink ({n_l1_aft} st, -{red_pct:.0f}% +{n_dyn}d)",
        f"Parametric: {cnt_line}L / {cnt_arc}A / {cnt_bez}Bez4 / {cnt_spl}Sp",
    ]

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        panels = [cv2.resize(p[y0:y1, x0:x1], (360, 360), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h = 34
    legend_h = 26
    grid = Image.new("RGB", (pw * len(panels), ph + header_h + legend_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 6, 9), title[:54], fill=(20, 20, 25))

    lx, ly = 12, header_h + ph + 5
    draw.text((lx, ly), "Column 5 Parametric Legend:", fill=(30, 30, 35))
    lx += 195
    leg_items = [
        ("LINE_3D", "LINE_3D (2-pt TLS Line)"),
        ("ARC_3D", "ARC_3D (3-pt Exact Circle Arc)"),
        ("BEZIER_4PT", "4-pt Single-Span Cubic Bezier"),
        ("SPLINE_MULTI", "Multi-Span B-Spline"),
    ]
    for k_c, lbl in leg_items:
        rgb_c = tuple(int(round(x * 255.0)) for x in PARAMETRIC_TYPE_COLORS[k_c])
        draw.rectangle([lx, ly + 2, lx + 14, ly + 13], fill=rgb_c, outline=(35, 35, 35))
        draw.text((lx + 19, ly), lbl, fill=(25, 25, 30))
        lx += 24 + len(lbl) * 7 + 16
    draw.ellipse([lx, ly + 4, lx + 8, ly + 12], fill=(20, 20, 25))
    draw.text((lx + 13, ly), "Curve Start/End Control Points", fill=(25, 25, 30))

    grid.save(dest)
    return dest


def save_consolidated_progressive_gallery(
    out_path: Path,
    view: MultiModalView,
    net_after: CurveNetwork3D,
    hr_after: SurfaceCoupledHorizonRenderer,
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """6-column gallery: [RGB | Consolidated Macro-Primitives + Nodes | L1 | L2 | L3 | L4 Clean Illustration]."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    geom_b = hr_after.render_geometry_buffer(view)

    l4_cats, _ = resolve_artist_filter(preset="L4_clean_illustration")
    stroke_col_gs = _per_stroke_distinct_gaussians(net_after, allowed_cats=l4_cats)
    col_f, _ = render_surface_coupled_network_view(
        stroke_col_gs, view, hr_after, device=device, color_mode="primitive", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=l4_cats
    )
    col_u8 = draw_vector_junctions_overlay(col_f, net_after, view, horizon_renderer=hr_after, geom_buffer=geom_b)

    panels = [rgb_u8, col_u8]
    titles = [
        f"{net_after.scene_name} {view.view_name} (Reference)",
        f"Consolidated Strokes ({len(net_after.curves)} total, Hash Colors)",
    ]

    for p_key in ("L1_contour_only", "L2_structural_crease", "L3_sculptural_form", "L4_clean_illustration"):
        cats, min_sal = resolve_artist_filter(preset=p_key)
        kept = sum(1 for c in net_after.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
        p_gs = net_after.to_line_gaussians(color_mode="ink", allowed_cole_categories=cats, min_cole_salience=min_sal)
        img_f, n_dyn = render_surface_coupled_network_view(
            p_gs, view, hr_after, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=cats
        )
        panels.append((img_f * 255.0 + 0.5).astype(np.uint8))
        titles.append(f"{ARTIST_STYLE_PRESETS[p_key]['short_en']} ({kept} strokes +{n_dyn}d)")

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        panels = [cv2.resize(p[y0:y1, x0:x1], (340, 340), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h = 34
    grid = Image.new("RGB", (pw * len(panels), ph + header_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 6, 9), title[:50], fill=(20, 20, 25))
    grid.save(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run progressive L1-L5 stratified curve consolidation experiment.")
    parser.add_argument("--scenes", nargs="+", default=list(V05_SCENES), choices=list(V05_SCENES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--artifact-dir",
        default="/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee",
    )
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    art_dir = resolve_safe_path(args.artifact_dir)

    report_all: dict[str, Any] = {"scenes": {}}
    for sc in args.scenes:
        t0 = time.time()
        out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"universal_v05base_{sc}")
        eff_extra = 24 if sc == "ficus" else 16
        print(f"[{sc}] Loading scene bundle & pre-consolidation Universal v04 network...", flush=True)
        bundle = load_line_kernel_v05_scene_bundle(sc, num_extra_eval_field_views=eff_extra, device=device)
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)

        net_before = load_saved_network(out_dir)
        net_before.stroke_calibration = bundle.stroke_calibration
        SurfaceRibbonEstimator(bundle=bundle, evaluator=evaluator, device=device).annotate_network_ribbons(net_before)
        decouple_static_vs_horizon_curves(net=net_before, bundle=bundle, evaluator=evaluator, device=device)
        classify_cole_line_categories(net=net_before, bundle=bundle, evaluator=evaluator, device=device)

        net_after, cons_stats = consolidate_network_by_cole_levels(net_before, bundle, evaluator)
        prog_dir = resolve_safe_path(out_dir / "progressive_consolidated")
        net_after.save_package(prog_dir, include_derived=True)

        print(
            f"[{sc}] Consolidated {cons_stats['before_total_curves']} -> {cons_stats['after_total_curves']} curves "
            f"(-{cons_stats['total_curve_reduction_pct']:.1f}%), median_len: {cons_stats['before_median_len_p']}p -> "
            f"{cons_stats['after_median_len_p']}p, p90_len: {cons_stats['before_p90_len_p']}p -> {cons_stats['after_p90_len_p']}p",
            flush=True,
        )
        for lk, lv in cons_stats["levels"].items():
            print(
                f"  {lk:22s}: {lv['before_curves']:4d} -> {lv['after_curves']:4d} (-{lv['reduction_pct']:5.1f}%) | "
                f"med_len {lv['before_median_len_p']:5.2f}p -> {lv['after_median_len_p']:5.2f}p (p90={lv['after_p90_len_p']:5.1f}p, "
                f"avg_ctrl={lv.get('mean_ctrl_pts_per_curve', 0.0):.2f}) | {lv['primitive_breakdown']} "
                f"[par={lv.get('absorbed_parallel_duplicates', 0)}, sh={lv.get('spliced_shingled_overlaps', 0)}, "
                f"car={lv.get('carrier_super_bridges', 0)}, demL3={lv.get('demoted_to_l3', 0)}]",
                flush=True,
            )

        assert bundle.surface_ply_path is not None
        hr_before = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_before, bundle.train_views, device=device)
        hr_after = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_after, bundle.train_views, device=device)

        preset_ablation: dict[str, Any] = {}
        for p_key in PRESET_ORDER:
            cats, min_sal = resolve_artist_filter(preset=p_key)
            c_bef = sum(1 for c in net_before.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
            c_aft = sum(1 for c in net_after.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
            ev_bef = evaluate_network_vs_views(
                net_before,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                device=device,
                surface_ply_path=bundle.surface_ply_path,
                allowed_cole_categories=cats,
                min_cole_salience=min_sal,
                horizon_renderer=hr_before,
            )
            ev_aft = evaluate_network_vs_views(
                net_after,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                device=device,
                surface_ply_path=bundle.surface_ply_path,
                allowed_cole_categories=cats,
                min_cole_salience=min_sal,
                horizon_renderer=hr_after,
            )
            preset_ablation[p_key] = {
                "before_curves": c_bef,
                "after_curves": c_aft,
                "curve_reduction_pct": round(100.0 * (1.0 - c_aft / max(1, c_bef)), 2),
                "before_eval": ev_bef,
                "after_eval": ev_aft,
            }
            print(
                f"  Eval [{p_key:22s}] {c_bef:4d}->{c_aft:4d} (-{preset_ablation[p_key]['curve_reduction_pct']:4.1f}%): "
                f"F1 {ev_bef['f1_2_5px_pct']:.2f}% -> {ev_aft['f1_2_5px_pct']:.2f}% "
                f"(P {ev_bef['precision_2_5px_pct']:.2f}%->{ev_aft['precision_2_5px_pct']:.2f}%, "
                f"R {ev_bef['recall_2_5px_pct']:.2f}%->{ev_aft['recall_2_5px_pct']:.2f}%, "
                f"CD {ev_bef['bidirectional_chamfer_2d_px']:.3f}->{ev_aft['bidirectional_chamfer_2d_px']:.3f}px)",
                flush=True,
            )

        figs: dict[str, str] = {}
        for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
            p_l1_full = save_l1_macro_consolidation_spotlight(
                prog_dir / f"l1_spotlight_full_{vw.view_name}.png",
                vw,
                net_before,
                net_after,
                hr_before,
                hr_after,
                device=device,
                crop_box=None,
            )
            p_l1_zoom = save_l1_macro_consolidation_spotlight(
                prog_dir / f"l1_spotlight_zoom_{vw.view_name}.png",
                vw,
                net_before,
                net_after,
                hr_before,
                hr_after,
                device=device,
                crop_box=ZOOM_CROPS.get(sc),
            )
            p_gal_full = save_consolidated_progressive_gallery(
                prog_dir / f"consolidated_gallery_full_{vw.view_name}.png",
                vw,
                net_after,
                hr_after,
                device=device,
                crop_box=None,
            )
            p_gal_zoom = save_consolidated_progressive_gallery(
                prog_dir / f"consolidated_gallery_zoom_{vw.view_name}.png",
                vw,
                net_after,
                hr_after,
                device=device,
                crop_box=ZOOM_CROPS.get(sc),
            )
            shutil.copy2(p_l1_full, art_dir / f"prog_l1_{sc}_full_{vw.view_name}.png")
            shutil.copy2(p_l1_zoom, art_dir / f"prog_l1_{sc}_zoom_{vw.view_name}.png")
            shutil.copy2(p_gal_full, art_dir / f"prog_gal_{sc}_full_{vw.view_name}.png")
            shutil.copy2(p_gal_zoom, art_dir / f"prog_gal_{sc}_zoom_{vw.view_name}.png")
            figs[f"l1_full_{vw.view_name}"] = str(p_l1_full)
            figs[f"l1_zoom_{vw.view_name}"] = str(p_l1_zoom)
            figs[f"gal_full_{vw.view_name}"] = str(p_gal_full)
            figs[f"gal_zoom_{vw.view_name}"] = str(p_gal_zoom)

        scene_rec = {
            "wall_seconds": round(time.time() - t0, 2),
            "consolidation_summary": cons_stats,
            "preset_ablation": preset_ablation,
            "figures": figs,
        }
        sc_json = resolve_safe_path(prog_dir / "progressive_ablation_summary.json")
        tmp_sc = sc_json.with_name(f"{sc_json.name}.tmp-{os.getpid()}")
        tmp_sc.write_text(json.dumps(scene_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_sc, sc_json)
        report_all["scenes"][sc] = scene_rec

    out_json = resolve_safe_path(PROJECT_ROOT / "outputs" / "PROGRESSIVE_LEVEL_CONSOLIDATION_SUMMARY.json")
    if out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        merged_scenes = dict(prev.get("scenes", {}))
        merged_scenes.update(report_all["scenes"])
        report_all["scenes"] = merged_scenes
    tmp_j = out_json.with_name(f"{out_json.name}.tmp-{os.getpid()}")
    tmp_j.write_text(json.dumps(report_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_json)
    print(f"Saved progressive consolidation benchmark -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
