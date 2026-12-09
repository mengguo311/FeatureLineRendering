#!/usr/bin/env python3
"""Benchmark & visual gallery for Plan B: Native 32-36 View CUDA RaDe-GS Direct Parametric Reconstruction (Zero v05)."""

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
from scripts.run_progressive_level_consolidation_experiment import (
    PARAMETRIC_TYPE_COLORS,
    _draw_parametric_endpoints_overlay,
    _parametric_class_key,
    _parametric_typed_gaussians,
)
from vec_spline3d_universal.cole_line_taxonomy import resolve_artist_filter
from vec_spline3d_universal.direct_radegs_builder import (
    build_planb_direct_parametric_network,
    load_direct_radegs_scene_bundle,
)
from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.render_eval import (
    evaluate_network_vs_views,
    render_gaussian_bank,
    render_surface_coupled_network_view,
)
from vec_spline3d_universal.schema import COLE_CATEGORIES, COLE_CATEGORY_COLORS, CurveNetwork3D, resolve_safe_path

SCENES = ("scan24", "ficus", "scan65")


def save_planb_comparison_plate(
    out_path: Path,
    view: MultiModalView,
    net_v05_l4: CurveNetwork3D | None,
    hr_v05: SurfaceCoupledHorizonRenderer | None,
    net_planb_full: CurveNetwork3D,
    net_planb_param: CurveNetwork3D,
    hr_planb_full: SurfaceCoupledHorizonRenderer,
    hr_planb_param: SurfaceCoupledHorizonRenderer,
    num_build_views: int,
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """6-column plate comparing 8-View v05-Based L4 vs Plan B (32/36-View Direct RaDe-GS) Full & Parametric."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    geom_b = hr_planb_param.render_geometry_buffer(view)

    l1_cats, _ = resolve_artist_filter(preset="L1_contour_only")
    l4_cats, l4_sal = resolve_artist_filter(preset="L4_clean_illustration")

    # Panel 2: Previous 8-View v05-Based Parametric L4 (for head-to-head visual comparison)
    if net_v05_l4 is not None and hr_v05 is not None:
        v05_gs = net_v05_l4.to_line_gaussians(color_mode="ink", allowed_cole_categories=l4_cats, min_cole_salience=l4_sal)
        v05_f, v05_d = render_surface_coupled_network_view(
            v05_gs, view, hr_v05, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=l4_cats
        )
        p2_u8 = (v05_f * 255.0 + 0.5).astype(np.uint8)
        n_v05_l4 = sum(1 for c in net_v05_l4.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l4_cats)
        p2_title = f"8-View v05+Param L4 ({n_v05_l4} st +{v05_d}d)"
    else:
        p2_u8 = np.full_like(rgb_u8, 255)
        p2_title = "8-View v05 Baseline (N/A)"

    # Panel 3: Plan B Cole-2008 Semantic Map (all 6 categories)
    cole_gs = net_planb_param.to_line_gaussians(color_mode="cole_category")
    cole_f, _ = render_surface_coupled_network_view(
        cole_gs, view, hr_planb_param, device=device, color_mode="cole_category", bg_val=1.0, geom_buffer=geom_b
    )
    p3_u8 = (cole_f * 255.0 + 0.5).astype(np.uint8)

    # Panel 4: Plan B L1 Parametric Primitives + Endpoints (Blue=LINE, Red=ARC, Green=Bez4)
    l1_p_curves = [c for c in net_planb_param.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l1_cats]
    l1_typ_gs = _parametric_typed_gaussians(net_planb_param, allowed_cats=l1_cats)
    l1_ink_gs = net_planb_param.to_line_gaussians(color_mode="ink", allowed_cole_categories=l1_cats)
    stat_vis_typ = hr_planb_param.filter_static_bank_for_view(l1_typ_gs, view, geom_b)
    stat_vis_ink = hr_planb_param.filter_static_bank_for_view(l1_ink_gs, view, geom_b)
    stat_mask = (1.0 - render_gaussian_bank(stat_vis_ink, view, device=device, bg_val=1.0).mean(axis=2)) > 0.07
    _, dyn_prims = hr_planb_param.extract_dynamic_horizon_gaussians(
        view=view, geom=geom_b, static_covered_mask=stat_mask, color_mode="ink", allowed_cole_categories=l1_cats
    )
    if dyn_prims:
        dyn_net = CurveNetwork3D(
            scene_name="dyn_pb",
            curves={c.curve_id: c for c in dyn_prims},
            stroke_calibration=net_planb_param.stroke_calibration,
        )
        dyn_typ_gs = _parametric_typed_gaussians(dyn_net, allowed_cats=None, use_ribbon_surflets=False)
        comb_typ_gs = {
            k: np.concatenate([stat_vis_typ[k], dyn_typ_gs[k]], axis=0)
            for k in ("means", "covariance", "opacity", "colors")
        }
    else:
        comb_typ_gs = stat_vis_typ
    p4_base = render_gaussian_bank(comb_typ_gs, view, device=device, bg_val=1.0)
    vis_pids = (
        set(np.unique(stat_vis_typ["primitive_id"]).astype(int).tolist())
        if "primitive_id" in stat_vis_typ and len(stat_vis_typ["primitive_id"]) > 0
        else {c.curve_id for c in l1_p_curves}
    )
    vis_l1 = [c for c in l1_p_curves if c.curve_id in vis_pids]
    p4_u8 = _draw_parametric_endpoints_overlay(p4_base, vis_l1 + dyn_prims, view, hr_planb_param, geom_b)

    # Panel 5: Plan B L4 Parametric Consolidated Ink
    pb_p_gs = net_planb_param.to_line_gaussians(color_mode="ink", allowed_cole_categories=l4_cats, min_cole_salience=l4_sal)
    pb_p_f, pb_p_d = render_surface_coupled_network_view(
        pb_p_gs, view, hr_planb_param, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=l4_cats
    )
    p5_u8 = (pb_p_f * 255.0 + 0.5).astype(np.uint8)
    n_pb_p_l4 = sum(1 for c in net_planb_param.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l4_cats)

    # Panel 6: Plan B L4 Full Pre-Consolidation Ink (high-recall direct 32/36-view RaDe-GS)
    pb_f_gs = net_planb_full.to_line_gaussians(color_mode="ink", allowed_cole_categories=l4_cats, min_cole_salience=l4_sal)
    pb_f_f, pb_f_d = render_surface_coupled_network_view(
        pb_f_gs, view, hr_planb_full, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=l4_cats
    )
    p6_u8 = (pb_f_f * 255.0 + 0.5).astype(np.uint8)
    n_pb_f_l4 = sum(1 for c in net_planb_full.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l4_cats)

    cnt_l = sum(1 for c in l1_p_curves + dyn_prims if _parametric_class_key(c) == "LINE_3D")
    cnt_a = sum(1 for c in l1_p_curves + dyn_prims if _parametric_class_key(c) == "ARC_3D")
    cnt_b = sum(1 for c in l1_p_curves + dyn_prims if _parametric_class_key(c) == "BEZIER_4PT")

    panels = [rgb_u8, p2_u8, p3_u8, p4_u8, p5_u8, p6_u8]
    titles = [
        f"{net_planb_param.scene_name} {view.view_name} (Held-Out Ref)",
        p2_title,
        f"PlanB ({num_build_views}v RaDe-GS) Cole Semantic",
        f"PlanB L1 Param ({cnt_l}L/{cnt_a}A/{cnt_b}Bez4)",
        f"PlanB L4 Parametric ({n_pb_p_l4} st +{pb_p_d}d)",
        f"PlanB L4 Direct Full ({n_pb_f_l4} st +{pb_f_d}d)",
    ]

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        panels = [cv2.resize(p[y0:y1, x0:x1], (340, 340), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h = 34
    legend_h = 26
    grid = Image.new("RGB", (pw * len(panels), ph + header_h + legend_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 6, 9), title[:50], fill=(20, 20, 25))

    lx, ly = 12, header_h + ph + 5
    draw.text((lx, ly), "Plan B Zero-v05 Legend:", fill=(30, 30, 35))
    lx += 165
    for k_c, lbl in [("LINE_3D", "2-pt LINE_3D"), ("ARC_3D", "3-pt ARC_3D"), ("BEZIER_4PT", "4-pt Bezier")]:
        rgb_c = tuple(int(round(x * 255.0)) for x in PARAMETRIC_TYPE_COLORS[k_c])
        draw.rectangle([lx, ly + 2, lx + 13, ly + 13], fill=rgb_c, outline=(35, 35, 35))
        draw.text((lx + 17, ly), lbl, fill=(25, 25, 30))
        lx += 20 + len(lbl) * 7 + 14
    for cat_k, short_n in [
        ("EXTERIOR_SILHOUETTE", "Cole:ExtSil"),
        ("SHARP_CREASE", "Cole:Crease"),
        ("RIDGE_VALLEY_SUGGESTIVE", "Cole:Ridge"),
        ("MATERIAL_ALBEDO_EDGE", "Cole:Albedo"),
    ]:
        rgb_c = tuple(int(round(x * 255.0)) for x in COLE_CATEGORY_COLORS[cat_k])
        draw.rectangle([lx, ly + 2, lx + 13, ly + 13], fill=rgb_c, outline=(35, 35, 35))
        draw.text((lx + 17, ly), short_n, fill=(25, 25, 30))
        lx += 20 + len(short_n) * 7 + 12

    grid.save(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Plan B: Native Multi-View RaDe-GS Direct Parametric Reconstruction.")
    parser.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    parser.add_argument("--num-views", type=int, default=0, help="Override build views (0 -> 36 if >60 cams else 32)")
    parser.add_argument("--replot-only", action="store_true", help="Reload saved PlanB networks and regenerate 6-col plates")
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

    c2l_reg = json.loads(
        resolve_safe_path("/mnt/hdd1/u00134/radegs_paper_reproduction_v01/c2l50_multiview05_v01/REGISTRY.json").read_text(
            encoding="utf-8"
        )
    )["scenes"]

    report_all: dict[str, Any] = {"scenes": {}}
    for sc in args.scenes:
        t0 = time.time()
        n_avail = len(c2l_reg[sc]["cameras"])
        n_build = args.num_views if args.num_views > 0 else (36 if n_avail >= 60 else 32)
        waves = (12, 12, 12) if n_build >= 36 else (12, 10, 10)

        print(f"[Plan B | {sc}] Loading {n_build} native CUDA RaDe-GS build views (zero v05 / zero c2l50-8build)...", flush=True)
        bundle = load_direct_radegs_scene_bundle(sc, num_build_views=n_build, device=device)
        t_load = time.time() - t0
        print(
            f"[Plan B | {sc}] Loaded {len(bundle.train_views)} train views + {len(bundle.eval_views)} eval views in {t_load:.1f}s "
            f"(intrinsic p={bundle.median_pixel_scale:.6f})",
            flush=True,
        )

        out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"planb_direct_radegs_{sc}")
        if args.replot_only and (out_dir / "full_direct" / "curve_network.json").is_file():
            from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories
            from vec_spline3d_universal.horizon_decoupling import decouple_static_vs_horizon_curves
            from vec_spline3d_universal.ribbon_geometry import SurfaceRibbonEstimator
            from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

            ev_re = GPUViewFieldEvaluator(bundle.train_views, device=device)
            rib_re = SurfaceRibbonEstimator(bundle=bundle, evaluator=ev_re, device=device)

            def _restore_net(d_path: Path) -> CurveNetwork3D:
                nt = load_saved_network(d_path)
                nt.stroke_calibration = bundle.stroke_calibration
                rib_re.annotate_network_ribbons(nt)
                decouple_static_vs_horizon_curves(net=nt, bundle=bundle, evaluator=ev_re, device=device)
                classify_cole_line_categories(net=nt, bundle=bundle, evaluator=ev_re, device=device)
                return nt

            net_full = _restore_net(out_dir / "full_direct")
            net_param = _restore_net(out_dir / "parametric_consolidated")
            assert bundle.surface_ply_path is not None
            hr_full = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_full, bundle.train_views, device=device)
            hr_param = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_param, bundle.train_views, device=device)
            v05_param_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"universal_v05base_{sc}" / "progressive_consolidated")
            net_v05_p = _restore_net(v05_param_dir) if (v05_param_dir / "curve_network.json").is_file() else None
            hr_v05_p = (
                SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_v05_p, bundle.train_views, device=device)
                if net_v05_p is not None
                else None
            )
            for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
                p_full = save_planb_comparison_plate(
                    out_dir / f"planb_compare_full_{vw.view_name}.png",
                    vw,
                    net_v05_p,
                    hr_v05_p,
                    net_full,
                    net_param,
                    hr_full,
                    hr_param,
                    num_build_views=len(bundle.train_views),
                    device=device,
                    crop_box=None,
                )
                p_zoom = save_planb_comparison_plate(
                    out_dir / f"planb_compare_zoom_{vw.view_name}.png",
                    vw,
                    net_v05_p,
                    hr_v05_p,
                    net_full,
                    net_param,
                    hr_full,
                    hr_param,
                    num_build_views=len(bundle.train_views),
                    device=device,
                    crop_box=ZOOM_CROPS.get(sc),
                )
                shutil.copy2(p_full, art_dir / f"planb_{sc}_full_{vw.view_name}.png")
                shutil.copy2(p_zoom, art_dir / f"planb_{sc}_zoom_{vw.view_name}.png")
            print(f"[Plan B | {sc}] Replotted 6-column comparison plates with Column 2 baseline!", flush=True)
            continue

        net_full, net_param, diag = build_planb_direct_parametric_network(bundle, device=device, wave_sizes=waves)
        net_full.save_package(out_dir / "full_direct", include_derived=True)
        net_param.save_package(out_dir / "parametric_consolidated", include_derived=True)

        cons_st = diag["stage5_progressive_parametric"]
        print(
            f"[Plan B | {sc}] Direct Ridges={diag['direct_stage1_radegs_lifting']['output_consolidated_ridges']} -> "
            f"Stage4 Full={len(net_full.curves)} -> Parametric={len(net_param.curves)} "
            f"(-{cons_st['total_curve_reduction_pct']:.1f}%, avg_ctrl={cons_st['after_mean_ctrl_pts_per_curve']:.2f})",
            flush=True,
        )
        for lk, lv in cons_st["levels"].items():
            print(
                f"  {lk:22s}: {lv['before_curves']:4d} -> {lv['after_curves']:4d} (-{lv['reduction_pct']:5.1f}%) | "
                f"med_len {lv['after_median_len_p']:5.2f}p (p90={lv['after_p90_len_p']:5.1f}p, "
                f"avg_ctrl={lv['mean_ctrl_pts_per_curve']:.2f}) | {lv['primitive_breakdown']}",
                flush=True,
            )

        assert bundle.surface_ply_path is not None
        hr_full = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_full, bundle.train_views, device=device)
        hr_param = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_param, bundle.train_views, device=device)

        # Optional head-to-head load of previous 8-view v05+Parametric network
        v05_param_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"universal_v05base_{sc}" / "progressive_consolidated")
        net_v05_p: CurveNetwork3D | None = None
        hr_v05_p: SurfaceCoupledHorizonRenderer | None = None
        if (v05_param_dir / "curve_network.json").is_file():
            net_v05_p = load_saved_network(v05_param_dir)
            net_v05_p.stroke_calibration = bundle.stroke_calibration
            hr_v05_p = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_v05_p, bundle.train_views, device=device)

        preset_eval: dict[str, Any] = {}
        for p_key in PRESET_ORDER:
            cats, min_sal = resolve_artist_filter(preset=p_key)
            c_full = sum(1 for c in net_full.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
            c_param = sum(1 for c in net_param.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
            ev_full = evaluate_network_vs_views(
                net_full,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                device=device,
                surface_ply_path=bundle.surface_ply_path,
                allowed_cole_categories=cats,
                min_cole_salience=min_sal,
                horizon_renderer=hr_full,
            )
            ev_param = evaluate_network_vs_views(
                net_param,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                device=device,
                surface_ply_path=bundle.surface_ply_path,
                allowed_cole_categories=cats,
                min_cole_salience=min_sal,
                horizon_renderer=hr_param,
            )
            preset_eval[p_key] = {
                "full_curves": c_full,
                "parametric_curves": c_param,
                "full_eval": ev_full,
                "parametric_eval": ev_param,
            }
            print(
                f"  Eval [{p_key:22s}] Full({c_full:4d}): F1={ev_full['f1_2_5px_pct']:.2f}% "
                f"(P={ev_full['precision_2_5px_pct']:.2f}%, R={ev_full['recall_2_5px_pct']:.2f}%, CD={ev_full['bidirectional_chamfer_2d_px']:.3f}px) | "
                f"Param({c_param:4d}): F1={ev_param['f1_2_5px_pct']:.2f}% "
                f"(P={ev_param['precision_2_5px_pct']:.2f}%, R={ev_param['recall_2_5px_pct']:.2f}%, CD={ev_param['bidirectional_chamfer_2d_px']:.3f}px)",
                flush=True,
            )

        figs: dict[str, str] = {}
        for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
            p_full = save_planb_comparison_plate(
                out_dir / f"planb_compare_full_{vw.view_name}.png",
                vw,
                net_v05_p,
                hr_v05_p,
                net_full,
                net_param,
                hr_full,
                hr_param,
                num_build_views=len(bundle.train_views),
                device=device,
                crop_box=None,
            )
            p_zoom = save_planb_comparison_plate(
                out_dir / f"planb_compare_zoom_{vw.view_name}.png",
                vw,
                net_v05_p,
                hr_v05_p,
                net_full,
                net_param,
                hr_full,
                hr_param,
                num_build_views=len(bundle.train_views),
                device=device,
                crop_box=ZOOM_CROPS.get(sc),
            )
            shutil.copy2(p_full, art_dir / f"planb_{sc}_full_{vw.view_name}.png")
            shutil.copy2(p_zoom, art_dir / f"planb_{sc}_zoom_{vw.view_name}.png")
            figs[f"full_{vw.view_name}"] = str(p_full)
            figs[f"zoom_{vw.view_name}"] = str(p_zoom)

        sc_rec = {
            "wall_seconds": round(time.time() - t0, 2),
            "num_build_views": len(bundle.train_views),
            "build_view_names": [v.view_name for v in bundle.train_views],
            "eval_view_names": [v.view_name for v in bundle.eval_views],
            "intrinsic_pixel_scale_p": bundle.median_pixel_scale,
            "diagnostics": diag,
            "preset_eval": preset_eval,
            "figures": figs,
        }
        sc_json = resolve_safe_path(out_dir / "planb_summary.json")
        tmp_sc = sc_json.with_name(f"{sc_json.name}.tmp-{os.getpid()}")
        tmp_sc.write_text(json.dumps(sc_rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_sc, sc_json)
        report_all["scenes"][sc] = sc_rec

    out_json = resolve_safe_path(PROJECT_ROOT / "outputs" / "PLANB_DIRECT_RADEGS_SUMMARY.json")
    if out_json.is_file():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        merged = dict(prev.get("scenes", {}))
        merged.update(report_all["scenes"])
        report_all["scenes"] = merged
    tmp_j = out_json.with_name(f"{out_json.name}.tmp-{os.getpid()}")
    tmp_j.write_text(json.dumps(report_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_json)
    print(f"Saved Plan B benchmark -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
