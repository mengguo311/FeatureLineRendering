#!/usr/bin/env python3
"""Unified benchmark runner for all three follow-up directions:
  1. Direction 1 (`Hybrid_AB`): 8-View v05 Clean Trunk + 32-36 View Native CUDA RaDe-GS Blind-Spot Completion.
  2. Direction 2 (`PlanB_v2_Clean`): Pure Zero-v05 32-36 View RaDe-GS with Proportional Smooth-Surface Filtering.
  3. Direction 3 (`Unseen Zero-v05 Generalization`): End-to-end Zero-v05 reconstruction, Cole-2008 6-category
     taxonomy, and L1-L5 progressive parametric consolidation on unseen NeRF-Synthetic (`chair`, `drums`, `lego`)
     and real-world DTU MVS (`scan37`) scenes.
"""

from __future__ import annotations

import argparse
import fcntl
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
from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories, resolve_artist_filter
from vec_spline3d_universal.direct_radegs_builder import (
    build_hybrid_ab_parametric_network,
    build_planb_direct_parametric_network,
    load_direct_radegs_scene_bundle,
    load_dtu_model_radegs_bundle,
    load_nerf_synthetic_radegs_bundle,
)
from vec_spline3d_universal.horizon_decoupling import (
    SurfaceCoupledHorizonRenderer,
    decouple_static_vs_horizon_curves,
)
from vec_spline3d_universal.multimodal_data import MultiModalSceneBundle, MultiModalView, load_line_kernel_v05_scene_bundle
from vec_spline3d_universal.pipeline import run_universal_pipeline
from vec_spline3d_universal.render_eval import (
    evaluate_network_vs_views,
    render_gaussian_bank,
    render_surface_coupled_network_view,
)
from vec_spline3d_universal.ribbon_geometry import SurfaceRibbonEstimator
from vec_spline3d_universal.schema import COLE_CATEGORY_COLORS, CurveNetwork3D, resolve_safe_path
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

KNOWN_SCENES = ("scan24", "ficus", "scan65")

UNSEEN_SCENE_CONFIGS: dict[str, dict[str, Any]] = {
    "chair": {
        "kind": "nerf_synthetic",
        "ply": "/home/u00134/3dgs_line/tier1/out/multiscene_foundation/training/chair/seed_1729/checkpoints/point_cloud/iteration_30000/point_cloud.ply",
        "data_dir": "/home/u00134/cglib/data/full/chair",
        "num_build_views": 36,
        "waves": (12, 12, 12),
        "bg_val": 1.0,
        "zoom": (210, 170, 590, 550),
    },
    "drums": {
        "kind": "nerf_synthetic",
        "ply": "/home/u00134/3dgs_line/tier1/out/multiscene_foundation/training/drums/seed_1729/checkpoints/point_cloud/iteration_30000/point_cloud.ply",
        "data_dir": "/home/u00134/cglib/data/full/drums",
        "num_build_views": 36,
        "waves": (12, 12, 12),
        "bg_val": 1.0,
        "zoom": (190, 210, 590, 610),
    },
    "lego": {
        "kind": "nerf_synthetic",
        "ply": "/home/u00134/3dgs_line/tier1/out/multiscene_foundation/training/lego/seed_1729/checkpoints/point_cloud/iteration_30000/point_cloud.ply",
        "data_dir": "/home/u00134/cglib/data/full/lego",
        "num_build_views": 36,
        "waves": (12, 12, 12),
        "bg_val": 1.0,
        "zoom": (200, 210, 600, 610),
    },
    "scan37": {
        "kind": "dtu",
        "ply": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/models/scan37_official_half30k/point_cloud/iteration_30000/point_cloud.ply",
        "cameras_json": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/models/scan37_official_half30k/cameras.json",
        "orig_images_dir": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/data/prepared/scan37/images",
        "num_build_views": 32,
        "waves": (12, 10, 10),
        "bg_val": 0.0,
        "zoom": (180, 110, 560, 490),
    },
    "scan40": {
        "kind": "dtu",
        "ply": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/depth_only_v01/models/scan40_official_half30k/point_cloud/iteration_30000/point_cloud.ply",
        "cameras_json": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/depth_only_v01/models/scan40_official_half30k/cameras.json",
        "orig_images_dir": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/data/prepared/scan40/images",
        "num_build_views": 32,
        "waves": (12, 10, 10),
        "bg_val": 0.0,
        "zoom": (130, 110, 510, 490),
    },
    "scan55": {
        "kind": "dtu",
        "ply": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/depth_only_v01/models/scan55_official_half30k_eigen_fallback_v01/point_cloud/iteration_30000/point_cloud.ply",
        "cameras_json": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/depth_only_v01/models/scan55_official_half30k_eigen_fallback_v01/cameras.json",
        "orig_images_dir": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/data/prepared/scan55/images",
        "num_build_views": 32,
        "waves": (12, 10, 10),
        "bg_val": 0.0,
        "zoom": (130, 100, 510, 480),
    },
    "scan63": {
        "kind": "dtu",
        "ply": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/depth_only_v01/models/scan63_official_half30k_eigen_fallback_v01/point_cloud/iteration_30000/point_cloud.ply",
        "cameras_json": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/depth_only_v01/models/scan63_official_half30k_eigen_fallback_v01/cameras.json",
        "orig_images_dir": "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/data/prepared/scan63/images",
        "num_build_views": 32,
        "waves": (12, 10, 10),
        "bg_val": 0.0,
        "zoom": (90, 100, 470, 480),
    },
}

ALL_EVAL_PRESETS = (*PRESET_ORDER, "albedo_graphic")


def _atomic_merge_summary_json(out_json: Path, scene_key: str, scene_payload: dict[str, Any]) -> None:
    dest = resolve_safe_path(out_json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dest.with_name(f"{dest.name}.lock")
    with open(lock_path, "w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            doc: dict[str, Any] = {"scenes": {}}
            if dest.is_file():
                doc = json.loads(dest.read_text(encoding="utf-8"))
                if "scenes" not in doc or not isinstance(doc["scenes"], dict):
                    doc["scenes"] = {}
            doc["scenes"][scene_key] = scene_payload
            tmp_p = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
            tmp_p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp_p, dest)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _restore_annotated_network(
    pkg_dir: Path,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
) -> CurveNetwork3D:
    nt = load_saved_network(pkg_dir)
    nt.stroke_calibration = bundle.stroke_calibration
    rib_re = SurfaceRibbonEstimator(bundle=bundle, evaluator=evaluator, device=device)
    rib_re.annotate_network_ribbons(nt)
    decouple_static_vs_horizon_curves(net=nt, bundle=bundle, evaluator=evaluator, device=device)
    classify_cole_line_categories(net=nt, bundle=bundle, evaluator=evaluator, device=device)
    return nt


def _evaluate_all_presets(
    net_full: CurveNetwork3D,
    net_param: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    hr_full: SurfaceCoupledHorizonRenderer,
    hr_param: SurfaceCoupledHorizonRenderer,
    device: torch.device,
    tag: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p_key in ALL_EVAL_PRESETS:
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
        out[p_key] = {
            "full_curves": c_full,
            "parametric_curves": c_param,
            "full_eval": ev_full,
            "parametric_eval": ev_param,
        }
        print(
            f"  [{tag} | {p_key:22s}] Full({c_full:4d}): F1={ev_full['f1_2_5px_pct']:.2f}% "
            f"(P={ev_full['precision_2_5px_pct']:.2f}%, R={ev_full['recall_2_5px_pct']:.2f}%, CD={ev_full['bidirectional_chamfer_2d_px']:.3f}px) | "
            f"Param({c_param:4d}): F1={ev_param['f1_2_5px_pct']:.2f}% "
            f"(P={ev_param['precision_2_5px_pct']:.2f}%, R={ev_param['recall_2_5px_pct']:.2f}%, CD={ev_param['bidirectional_chamfer_2d_px']:.3f}px)",
            flush=True,
        )
    return out


def _render_l1_parametric_panel(
    net_param: CurveNetwork3D,
    hr_param: SurfaceCoupledHorizonRenderer,
    view: MultiModalView,
    geom_b: Any,
    device: torch.device,
) -> tuple[np.ndarray, int, int, int]:
    l1_cats, _ = resolve_artist_filter(preset="L1_contour_only")
    l1_p_curves = [c for c in net_param.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l1_cats]
    l1_typ_gs = _parametric_typed_gaussians(net_param, allowed_cats=l1_cats)
    l1_ink_gs = net_param.to_line_gaussians(color_mode="ink", allowed_cole_categories=l1_cats)
    stat_vis_typ = hr_param.filter_static_bank_for_view(l1_typ_gs, view, geom_b)
    stat_vis_ink = hr_param.filter_static_bank_for_view(l1_ink_gs, view, geom_b)
    stat_mask = (1.0 - render_gaussian_bank(stat_vis_ink, view, device=device, bg_val=1.0).mean(axis=2)) > 0.07
    _, dyn_prims = hr_param.extract_dynamic_horizon_gaussians(
        view=view, geom=geom_b, static_covered_mask=stat_mask, color_mode="ink", allowed_cole_categories=l1_cats
    )
    if dyn_prims:
        dyn_net = CurveNetwork3D(
            scene_name="dyn_l1",
            curves={c.curve_id: c for c in dyn_prims},
            stroke_calibration=net_param.stroke_calibration,
        )
        dyn_typ_gs = _parametric_typed_gaussians(dyn_net, allowed_cats=None, use_ribbon_surflets=False)
        comb_typ_gs = {
            k: np.concatenate([stat_vis_typ[k], dyn_typ_gs[k]], axis=0)
            for k in ("means", "covariance", "opacity", "colors")
        }
    else:
        comb_typ_gs = stat_vis_typ
    base_img = render_gaussian_bank(comb_typ_gs, view, device=device, bg_val=1.0)
    vis_pids = (
        set(np.unique(stat_vis_typ["primitive_id"]).astype(int).tolist())
        if "primitive_id" in stat_vis_typ and len(stat_vis_typ["primitive_id"]) > 0
        else {c.curve_id for c in l1_p_curves}
    )
    vis_l1 = [c for c in l1_p_curves if c.curve_id in vis_pids]
    panel_u8 = _draw_parametric_endpoints_overlay(base_img, vis_l1 + dyn_prims, view, hr_param, geom_b)
    cnt_l = sum(1 for c in vis_l1 + dyn_prims if _parametric_class_key(c) == "LINE_3D")
    cnt_a = sum(1 for c in vis_l1 + dyn_prims if _parametric_class_key(c) == "ARC_3D")
    cnt_b = sum(1 for c in vis_l1 + dyn_prims if _parametric_class_key(c) == "BEZIER_4PT")
    return panel_u8, cnt_l, cnt_a, cnt_b


def save_directions_1_2_plate(
    out_path: Path,
    view: MultiModalView,
    net_v05_p: CurveNetwork3D | None,
    hr_v05_p: SurfaceCoupledHorizonRenderer | None,
    net_pb1_p: CurveNetwork3D | None,
    hr_pb1_p: SurfaceCoupledHorizonRenderer | None,
    net_pb2_p: CurveNetwork3D,
    hr_pb2_p: SurfaceCoupledHorizonRenderer,
    net_hyb_p: CurveNetwork3D,
    hr_hyb_p: SurfaceCoupledHorizonRenderer,
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """6-column head-to-head plate: Held-Out Ref | 8v v05 | PlanB v1 | PlanB v2 Clean | Hybrid A+B L1 | Hybrid A+B L4."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    geom_b = hr_hyb_p.render_geometry_buffer(view)
    l4_cats, l4_sal = resolve_artist_filter(preset="L4_clean_illustration")

    def _render_l4(nt: CurveNetwork3D | None, hr: SurfaceCoupledHorizonRenderer | None, lbl: str) -> tuple[np.ndarray, str]:
        if nt is None or hr is None:
            return np.full_like(rgb_u8, 255), f"{lbl} (N/A)"
        gs = nt.to_line_gaussians(color_mode="ink", allowed_cole_categories=l4_cats, min_cole_salience=l4_sal)
        im_f, n_dyn = render_surface_coupled_network_view(
            gs, view, hr, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=l4_cats
        )
        n_st = sum(1 for c in nt.curves.values() if c.ribbon is not None and c.ribbon.cole_category in l4_cats)
        return (im_f * 255.0 + 0.5).astype(np.uint8), f"{lbl} ({n_st} st +{n_dyn}d)"

    p2_u8, p2_t = _render_l4(net_v05_p, hr_v05_p, "8v v05+Param L4")
    p3_u8, p3_t = _render_l4(net_pb1_p, hr_pb1_p, "Pure PlanB v1 L4")
    p4_u8, p4_t = _render_l4(net_pb2_p, hr_pb2_p, "Dir2: PlanB v2 Clean L4")
    p5_u8, cnt_l, cnt_a, cnt_b = _render_l1_parametric_panel(net_hyb_p, hr_hyb_p, view, geom_b, device)
    p6_u8, p6_t = _render_l4(net_hyb_p, hr_hyb_p, "Dir1: Hybrid A+B L4")

    panels = [rgb_u8, p2_u8, p3_u8, p4_u8, p5_u8, p6_u8]
    titles = [
        f"{net_hyb_p.scene_name} {view.view_name} (Held-Out Ref)",
        p2_t,
        p3_t,
        p4_t,
        f"Dir1: Hybrid A+B L1 ({cnt_l}L/{cnt_a}A/{cnt_b}Bez4)",
        p6_t,
    ]

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        panels = [cv2.resize(p[y0:y1, x0:x1], (340, 340), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h, legend_h = 34, 26
    grid = Image.new("RGB", (pw * len(panels), ph + header_h + legend_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 6, 9), title[:48], fill=(20, 20, 25))

    lx, ly = 12, header_h + ph + 5
    draw.text((lx, ly), "Directions 1 & 2 Legend:", fill=(30, 30, 35))
    lx += 175
    for k_c, lbl in [("LINE_3D", "2-pt LINE_3D"), ("ARC_3D", "3-pt ARC_3D"), ("BEZIER_4PT", "4-pt Bezier")]:
        rgb_c = tuple(int(round(x * 255.0)) for x in PARAMETRIC_TYPE_COLORS[k_c])
        draw.rectangle([lx, ly + 2, lx + 13, ly + 13], fill=rgb_c, outline=(35, 35, 35))
        draw.text((lx + 17, ly), lbl, fill=(25, 25, 30))
        lx += 20 + len(lbl) * 7 + 16
    grid.save(dest)
    return dest


def save_unseen_scene_plate(
    out_path: Path,
    view: MultiModalView,
    net_param: CurveNetwork3D,
    hr_param: SurfaceCoupledHorizonRenderer,
    num_build_views: int,
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """6-column plate for Unseen Zero-v05 Scenes: Ref | Cole Semantic | L1 Param | L2 Crease | L3 Sculptural | L4 Illust."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    geom_b = hr_param.render_geometry_buffer(view)

    # Panel 2: Cole-2008 6-Category Semantic Map
    cole_gs = net_param.to_line_gaussians(color_mode="cole_category")
    cole_f, _ = render_surface_coupled_network_view(
        cole_gs, view, hr_param, device=device, color_mode="cole_category", bg_val=1.0, geom_buffer=geom_b
    )
    p2_u8 = (cole_f * 255.0 + 0.5).astype(np.uint8)

    # Panel 3: L1 Parametric Primitives + Endpoints
    p3_u8, cnt_l, cnt_a, cnt_b = _render_l1_parametric_panel(net_param, hr_param, view, geom_b, device)

    def _render_preset(p_name: str, short_lbl: str) -> tuple[np.ndarray, str]:
        cats, sal = resolve_artist_filter(preset=p_name)
        gs = net_param.to_line_gaussians(color_mode="ink", allowed_cole_categories=cats, min_cole_salience=sal)
        im_f, n_d = render_surface_coupled_network_view(
            gs, view, hr_param, device=device, color_mode="ink", bg_val=1.0, geom_buffer=geom_b, allowed_cole_categories=cats
        )
        n_s = sum(1 for c in net_param.curves.values() if c.ribbon is not None and c.ribbon.cole_category in cats)
        return (im_f * 255.0 + 0.5).astype(np.uint8), f"{short_lbl} ({n_s} st +{n_d}d)"

    p4_u8, p4_t = _render_preset("L2_structural_crease", "L2 +Sharp Crease")
    p5_u8, p5_t = _render_preset("L3_sculptural_form", "L3 +Sculptural")
    p6_u8, p6_t = _render_preset("L4_clean_illustration", "L4 Clean Illust.")

    panels = [rgb_u8, p2_u8, p3_u8, p4_u8, p5_u8, p6_u8]
    titles = [
        f"Unseen {net_param.scene_name} {view.view_name} (Ref)",
        f"Zero-v05 ({num_build_views}v) Cole Semantic",
        f"L1 Param ({cnt_l}L/{cnt_a}A/{cnt_b}Bez4)",
        p4_t,
        p5_t,
        p6_t,
    ]

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        h_im, w_im = panels[0].shape[:2]
        x0, x1 = max(0, min(x0, w_im - 32)), max(32, min(x1, w_im))
        y0, y1 = max(0, min(y0, h_im - 32)), max(32, min(y1, h_im))
        panels = [cv2.resize(p[y0:y1, x0:x1], (340, 340), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h, legend_h = 34, 26
    grid = Image.new("RGB", (pw * len(panels), ph + header_h + legend_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 6, 9), title[:48], fill=(20, 20, 25))

    lx, ly = 12, header_h + ph + 5
    draw.text((lx, ly), "Unseen Zero-v05 Legend:", fill=(30, 30, 35))
    lx += 170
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


def run_directions_1_and_2(scenes: list[str], device: torch.device, art_dir: Path) -> None:
    c2l_reg = json.loads(
        resolve_safe_path("/mnt/hdd1/u00134/radegs_paper_reproduction_v01/c2l50_multiview05_v01/REGISTRY.json").read_text(
            encoding="utf-8"
        )
    )["scenes"]
    summary_path = resolve_safe_path(PROJECT_ROOT / "outputs" / "DIRECTIONS_1_2_ABLATION_SUMMARY.json")

    for sc in scenes:
        t_sc0 = time.time()
        n_avail = len(c2l_reg[sc]["cameras"])
        n_build = 36 if n_avail >= 60 else 32
        waves = (12, 12, 12) if n_build >= 36 else (12, 10, 10)

        print(f"\n=== [Directions 1 & 2 | {sc}] Loading {n_build} native CUDA RaDe-GS views ===", flush=True)
        bundle = load_direct_radegs_scene_bundle(sc, num_build_views=n_build, device=device)
        assert bundle.surface_ply_path is not None

        # --- Direction 2: Pure Zero-v05 PlanB_v2_Clean ---
        t_pb2 = time.time()
        print(f"[Dir 2 PlanB_v2_Clean | {sc}] Reconstructing pure zero-v05 network with clean smooth-surface filtering...", flush=True)
        pb2_full, pb2_param, pb2_diag = build_planb_direct_parametric_network(
            bundle, device=device, wave_sizes=waves, clean_surface_filter=True
        )
        pb2_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"planb_v2_clean_{sc}")
        pb2_full.save_package(pb2_dir / "full_direct", include_derived=True)
        pb2_param.save_package(pb2_dir / "parametric_consolidated", include_derived=True)
        hr_pb2_full = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, pb2_full, bundle.train_views, device=device)
        hr_pb2_param = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, pb2_param, bundle.train_views, device=device)
        pb2_eval = _evaluate_all_presets(pb2_full, pb2_param, bundle, hr_pb2_full, hr_pb2_param, device, f"PlanB_v2_Clean:{sc}")
        pb2_wall = round(time.time() - t_pb2, 2)

        # --- Direction 1: Hybrid A+B (8-View v05 Clean Trunk + 32/36-View RaDe-GS Blind-Spot Completion) ---
        t_hyb = time.time()
        v05_base_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"universal_v05base_{sc}")
        if (v05_base_dir / "curve_network.json").is_file():
            trunk_net = load_saved_network(v05_base_dir)
        else:
            v05_b = load_line_kernel_v05_scene_bundle(sc, device=device)
            trunk_net, _ = run_universal_pipeline(v05_b, device=device)

        print(f"[Dir 1 Hybrid_AB | {sc}] Running v05 trunk ({len(trunk_net.curves)} curves) + {n_build}v RaDe-GS blind-spot completion...", flush=True)
        hyb_full, hyb_param, hyb_diag = build_hybrid_ab_parametric_network(trunk_net, bundle, device=device)
        hyb_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"hybrid_ab_{sc}")
        hyb_full.save_package(hyb_dir / "full_hybrid", include_derived=True)
        hyb_param.save_package(hyb_dir / "parametric_consolidated", include_derived=True)
        hr_hyb_full = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, hyb_full, bundle.train_views, device=device)
        hr_hyb_param = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, hyb_param, bundle.train_views, device=device)
        hyb_eval = _evaluate_all_presets(hyb_full, hyb_param, bundle, hr_hyb_full, hr_hyb_param, device, f"Hybrid_AB:{sc}")
        hyb_wall = round(time.time() - t_hyb, 2)

        # Restore v05+Param and PlanB v1+Param for 6-column visual ablation plates
        ev_re = GPUViewFieldEvaluator(bundle.train_views, device=device)
        v05_p_dir = v05_base_dir / "progressive_consolidated"
        pb1_p_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"planb_direct_radegs_{sc}" / "parametric_consolidated")
        net_v05_p = _restore_annotated_network(v05_p_dir, bundle, ev_re, device) if (v05_p_dir / "curve_network.json").is_file() else None
        hr_v05_p = (
            SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_v05_p, bundle.train_views, device=device)
            if net_v05_p is not None
            else None
        )
        net_pb1_p = _restore_annotated_network(pb1_p_dir, bundle, ev_re, device) if (pb1_p_dir / "curve_network.json").is_file() else None
        hr_pb1_p = (
            SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_pb1_p, bundle.train_views, device=device)
            if net_pb1_p is not None
            else None
        )

        figs: dict[str, str] = {}
        for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
            p_full = save_directions_1_2_plate(
                hyb_dir / f"ab_clean_full_{vw.view_name}.png",
                vw,
                net_v05_p,
                hr_v05_p,
                net_pb1_p,
                hr_pb1_p,
                pb2_param,
                hr_pb2_param,
                hyb_param,
                hr_hyb_param,
                device=device,
                crop_box=None,
            )
            p_zoom = save_directions_1_2_plate(
                hyb_dir / f"ab_clean_zoom_{vw.view_name}.png",
                vw,
                net_v05_p,
                hr_v05_p,
                net_pb1_p,
                hr_pb1_p,
                pb2_param,
                hr_pb2_param,
                hyb_param,
                hr_hyb_param,
                device=device,
                crop_box=ZOOM_CROPS.get(sc),
            )
            shutil.copy2(p_full, art_dir / f"ab_clean_{sc}_full_{vw.view_name}.png")
            shutil.copy2(p_zoom, art_dir / f"ab_clean_{sc}_zoom_{vw.view_name}.png")
            figs[f"full_{vw.view_name}"] = str(p_full)
            figs[f"zoom_{vw.view_name}"] = str(p_zoom)

        sc_payload = {
            "total_wall_seconds": round(time.time() - t_sc0, 2),
            "num_build_views": len(bundle.train_views),
            "eval_view_names": [v.view_name for v in bundle.eval_views],
            "intrinsic_pixel_scale_p": bundle.median_pixel_scale,
            "direction_2_planb_v2_clean": {
                "wall_seconds": pb2_wall,
                "diagnostics": pb2_diag,
                "preset_eval": pb2_eval,
            },
            "direction_1_hybrid_ab": {
                "wall_seconds": hyb_wall,
                "diagnostics": hyb_diag,
                "preset_eval": hyb_eval,
            },
            "figures": figs,
        }
        _atomic_merge_summary_json(summary_path, sc, sc_payload)
        print(f"=== [Directions 1 & 2 | {sc}] Saved -> {summary_path} ===", flush=True)


def run_direction_3_unseen(scenes: list[str], device: torch.device, art_dir: Path) -> None:
    summary_path = resolve_safe_path(PROJECT_ROOT / "outputs" / "DIRECTION_3_UNSEEN_SCENES_SUMMARY.json")

    for sc in scenes:
        cfg = UNSEEN_SCENE_CONFIGS[sc]
        t0 = time.time()
        print(f"\n=== [Direction 3 Unseen Zero-v05 | {sc} ({cfg['kind']})] Rendering & loading {cfg['num_build_views']} RaDe-GS views ===", flush=True)

        if cfg["kind"] == "nerf_synthetic":
            bundle = load_nerf_synthetic_radegs_bundle(
                scene_name=sc,
                ply_path=cfg["ply"],
                data_dir=cfg["data_dir"],
                num_build_views=int(cfg["num_build_views"]),
                bg_val=float(cfg["bg_val"]),
                device=device,
            )
        else:
            bundle = load_dtu_model_radegs_bundle(
                scene_name=sc,
                ply_path=cfg["ply"],
                cameras_json_path=cfg["cameras_json"],
                num_build_views=int(cfg["num_build_views"]),
                bg_val=float(cfg["bg_val"]),
                device=device,
            )

        t_load = round(time.time() - t0, 2)
        print(
            f"[Unseen {sc}] Loaded {len(bundle.train_views)} build views + {len(bundle.eval_views)} held-out eval views in {t_load:.1f}s "
            f"(p={bundle.median_pixel_scale:.6f}, has_sil={bundle.has_silhouette_mask})",
            flush=True,
        )

        t_rec0 = time.time()
        net_full, net_param, diag = build_planb_direct_parametric_network(
            bundle, device=device, wave_sizes=tuple(cfg["waves"]), clean_surface_filter=True
        )
        rec_wall = round(time.time() - t_rec0, 2)

        out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"unseen_radegs_{sc}")
        net_full.save_package(out_dir / "full_direct", include_derived=True)
        net_param.save_package(out_dir / "parametric_consolidated", include_derived=True)

        assert bundle.surface_ply_path is not None
        hr_full = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_full, bundle.train_views, device=device)
        hr_param = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_param, bundle.train_views, device=device)
        preset_eval = _evaluate_all_presets(net_full, net_param, bundle, hr_full, hr_param, device, f"Unseen:{sc}")

        figs: dict[str, str] = {}
        for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
            p_full = save_unseen_scene_plate(
                out_dir / f"unseen_full_{vw.view_name}.png",
                vw,
                net_param,
                hr_param,
                num_build_views=len(bundle.train_views),
                device=device,
                crop_box=None,
            )
            p_zoom = save_unseen_scene_plate(
                out_dir / f"unseen_zoom_{vw.view_name}.png",
                vw,
                net_param,
                hr_param,
                num_build_views=len(bundle.train_views),
                device=device,
                crop_box=cfg.get("zoom"),
            )
            shutil.copy2(p_full, art_dir / f"unseen_{sc}_full_{vw.view_name}.png")
            shutil.copy2(p_zoom, art_dir / f"unseen_{sc}_zoom_{vw.view_name}.png")
            figs[f"full_{vw.view_name}"] = str(p_full)
            figs[f"zoom_{vw.view_name}"] = str(p_zoom)

        sc_payload = {
            "dataset_kind": cfg["kind"],
            "load_and_render_seconds": t_load,
            "reconstruct_seconds": rec_wall,
            "total_wall_seconds": round(time.time() - t0, 2),
            "num_build_views": len(bundle.train_views),
            "build_view_names": [v.view_name for v in bundle.train_views],
            "eval_view_names": [v.view_name for v in bundle.eval_views],
            "intrinsic_pixel_scale_p": bundle.median_pixel_scale,
            "has_silhouette_mask": bundle.has_silhouette_mask,
            "diagnostics": diag,
            "preset_eval": preset_eval,
            "figures": figs,
        }
        _atomic_merge_summary_json(summary_path, sc, sc_payload)
        print(f"=== [Direction 3 Unseen | {sc}] Saved -> {summary_path} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Directions 1, 2, and 3 benchmarks.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["directions_1_2", "direction_3_unseen"],
        help="Which experiment group to execute.",
    )
    parser.add_argument("--scenes", nargs="+", required=True, help="Scene names to process.")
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

    if args.mode == "directions_1_2":
        for s in args.scenes:
            if s not in KNOWN_SCENES:
                raise ValueError(f"Unknown scene for directions_1_2: {s}")
        run_directions_1_and_2(args.scenes, device=device, art_dir=art_dir)
    else:
        for s in args.scenes:
            if s not in UNSEEN_SCENE_CONFIGS:
                raise ValueError(f"Unknown scene for direction_3_unseen: {s}")
        run_direction_3_unseen(args.scenes, device=device, art_dir=art_dir)


if __name__ == "__main__":
    main()
