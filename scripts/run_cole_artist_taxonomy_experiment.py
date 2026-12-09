#!/usr/bin/env python3
"""Cole et al. (SIGGRAPH 2008) 'Where Do People Draw Lines?' taxonomy & artist line-control benchmark."""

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
from vec_spline3d_universal.render_eval import evaluate_network_vs_views, render_surface_coupled_network_view
from vec_spline3d_universal.ribbon_geometry import SurfaceRibbonEstimator
from vec_spline3d_universal.schema import (
    COLE_CATEGORIES,
    COLE_CATEGORY_COLORS,
    CurveNetwork3D,
    resolve_safe_path,
)
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

V05_SCENES = ("scan24", "ficus", "scan65")

ZOOM_CROPS: dict[str, tuple[int, int, int, int]] = {
    "scan24": (280, 140, 560, 420),
    "scan65": (250, 120, 550, 420),
    "ficus": (250, 450, 550, 750),
}

PRESET_ORDER = (
    "L1_contour_only",
    "L2_structural_crease",
    "L3_sculptural_form",
    "L4_clean_illustration",
    "L5_full_detail",
)


def load_saved_network(out_dir: Path) -> CurveNetwork3D:
    return CurveNetwork3D.load_package(out_dir)


def save_cole_artist_progression_plate(
    out_path: Path,
    view: MultiModalView,
    net: CurveNetwork3D,
    hor_renderer: SurfaceCoupledHorizonRenderer,
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
) -> Path:
    """Save 7-column plate: [RGB | Cole 6-Class Semantic Map | L1 Contour | L2 +Crease | L3 +Ridge | L4 -Shading | L5 Full]."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    geom_buf = hor_renderer.render_geometry_buffer(view)

    # Panel 2: Color-coded Cole-2008 6-Category Semantic Map
    cole_gs = net.to_line_gaussians(color_mode="cole_category", use_ribbon_surflets=True)
    cole_f, _ = render_surface_coupled_network_view(
        cole_gs, view, hor_renderer, device=device, color_mode="cole_category", bg_val=1.0, geom_buffer=geom_buf
    )
    cole_u8 = (cole_f * 255.0 + 0.5).astype(np.uint8)

    panels = [rgb_u8, cole_u8]
    titles = [
        f"{net.scene_name} {view.view_name} (Reference)",
        "Cole-2008 6-Class Map (Red=Sil, Cyan=Occ, Blue=Crease, Gold=Ridge, Grn=Albedo, Viol=Shade)",
    ]

    tot_curves = max(1, len(net.curves))
    for p_key in PRESET_ORDER:
        cats, min_sal = resolve_artist_filter(preset=p_key)
        kept_c = sum(
            1
            for c in net.curves.values()
            if c.ribbon is not None and c.ribbon.cole_category in cats and c.ribbon.cole_salience >= min_sal
        )
        pct = 100.0 * kept_c / tot_curves
        p_gs = net.to_line_gaussians(
            color_mode="ink", use_ribbon_surflets=True, allowed_cole_categories=cats, min_cole_salience=min_sal
        )
        img_f, n_dyn = render_surface_coupled_network_view(
            p_gs,
            view,
            hor_renderer,
            device=device,
            color_mode="ink",
            bg_val=1.0,
            geom_buffer=geom_buf,
            allowed_cole_categories=cats,
        )
        panels.append((img_f * 255.0 + 0.5).astype(np.uint8))
        short_lbl = ARTIST_STYLE_PRESETS[p_key]["short_en"]
        titles.append(f"{short_lbl} ({kept_c} st / {pct:.0f}% +{n_dyn}d)")

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        panels = [cv2.resize(p[y0:y1, x0:x1], (340, 340), interpolation=cv2.INTER_NEAREST) for p in panels]

    ph, pw = panels[0].shape[:2]
    header_h = 36
    legend_h = 28
    grid = Image.new("RGB", (pw * len(panels), ph + header_h + legend_h), color=(248, 248, 250))
    draw = ImageDraw.Draw(grid)
    for i, (pan, title) in enumerate(zip(panels, titles)):
        grid.paste(Image.fromarray(pan), (i * pw, header_h))
        draw.text((i * pw + 6, 10), title[:52], fill=(20, 20, 25))

    # Draw Cole-2008 color legend bar along bottom
    lx = 12
    ly = header_h + ph + 6
    draw.text((lx, ly), "Cole et al. (SIGGRAPH 2008) Legend:", fill=(30, 30, 35))
    lx += 245
    short_cat_names = {
        "EXTERIOR_SILHOUETTE": "1. Exterior Silhouette",
        "OCCLUDING_CONTOUR": "2. Occluding Contour",
        "SHARP_CREASE": "3. Sharp Crease",
        "RIDGE_VALLEY_SUGGESTIVE": "4. Ridge / Valley / Suggestive",
        "MATERIAL_ALBEDO_EDGE": "5. Material / Albedo Edge",
        "SHADING_DETAIL_LINE": "6. Shading / Micro-Detail",
    }
    for cat_k in COLE_CATEGORIES:
        rgb_c = tuple(int(round(x * 255.0)) for x in COLE_CATEGORY_COLORS[cat_k])
        draw.rectangle([lx, ly + 2, lx + 14, ly + 13], fill=rgb_c, outline=(40, 40, 40))
        lbl = short_cat_names[cat_k]
        draw.text((lx + 19, ly), lbl, fill=(25, 25, 30))
        lx += 22 + len(lbl) * 7 + 18

    grid.save(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cole et al. (2008) line taxonomy & artist preset experiment.")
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
    summary_all: dict[str, Any] = {"paper": "Where Do People Draw Lines? (Cole et al., SIGGRAPH 2008)", "scenes": {}}

    for sc in args.scenes:
        t0 = time.time()
        out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"universal_v05base_{sc}")
        eff_extra = 24 if sc == "ficus" else 16
        print(f"[{sc}] Loading scene bundle & saved Universal v04 curve network...", flush=True)
        bundle = load_line_kernel_v05_scene_bundle(sc, num_extra_eval_field_views=eff_extra, device=device)
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)
        net = load_saved_network(out_dir)
        net.stroke_calibration = bundle.stroke_calibration

        SurfaceRibbonEstimator(bundle=bundle, evaluator=evaluator, device=device).annotate_network_ribbons(net)
        hor_stats = decouple_static_vs_horizon_curves(net=net, bundle=bundle, evaluator=evaluator, device=device)
        cole_stats = classify_cole_line_categories(net=net, bundle=bundle, evaluator=evaluator, device=device)
        net.metadata["cole_line_taxonomy"] = cole_stats
        net.save_package(out_dir, include_derived=True)

        assert bundle.surface_ply_path is not None
        hor_renderer = SurfaceCoupledHorizonRenderer(
            surface_ply_path=bundle.surface_ply_path,
            net=net,
            train_views_for_orientation=bundle.train_views,
            device=device,
        )

        preset_evals: dict[str, Any] = {}
        for p_key in (*PRESET_ORDER, "albedo_graphic"):
            cats, min_sal = resolve_artist_filter(preset=p_key)
            kept_curves = sum(
                1
                for c in net.curves.values()
                if c.ribbon is not None and c.ribbon.cole_category in cats and c.ribbon.cole_salience >= min_sal
            )
            ev_res = evaluate_network_vs_views(
                net,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                device=device,
                surface_ply_path=bundle.surface_ply_path,
                allowed_cole_categories=cats,
                min_cole_salience=min_sal,
                horizon_renderer=hor_renderer,
            )
            preset_evals[p_key] = {
                "label_zh": ARTIST_STYLE_PRESETS[p_key]["label_zh"],
                "categories": sorted(cats),
                "static_curves_kept": kept_curves,
                "static_curves_pct": round(100.0 * kept_curves / max(1, len(net.curves)), 2),
                **ev_res,
            }
            print(
                f"  [{sc} | {p_key:22s}] static={kept_curves:4d} ({preset_evals[p_key]['static_curves_pct']:5.1f}%) "
                f"+dyn={ev_res['mean_dynamic_horizon_primitives']:4.1f} | "
                f"P={ev_res['precision_2_5px_pct']:6.2f}% R={ev_res['recall_2_5px_pct']:6.2f}% "
                f"F1={ev_res['f1_2_5px_pct']:6.2f}% CD={ev_res['bidirectional_chamfer_2d_px']:.3f}px",
                flush=True,
            )

        figs: dict[str, str] = {}
        for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
            f_full = save_cole_artist_progression_plate(
                out_dir / f"cole_progression_full_{vw.view_name}.png",
                vw,
                net,
                hor_renderer,
                device=device,
                crop_box=None,
            )
            f_zoom = save_cole_artist_progression_plate(
                out_dir / f"cole_progression_zoom_{vw.view_name}.png",
                vw,
                net,
                hor_renderer,
                device=device,
                crop_box=ZOOM_CROPS.get(sc),
            )
            shutil.copy2(f_full, art_dir / f"cole_{sc}_full_{vw.view_name}.png")
            shutil.copy2(f_zoom, art_dir / f"cole_{sc}_zoom_{vw.view_name}.png")
            figs[f"full_{vw.view_name}"] = str(f_full)
            figs[f"zoom_{vw.view_name}"] = str(f_zoom)

        summary_all["scenes"][sc] = {
            "wall_seconds": round(time.time() - t0, 2),
            "horizon_decoupling": hor_stats,
            "cole_taxonomy": cole_stats,
            "artist_presets": preset_evals,
            "figures": figs,
        }

    out_json = resolve_safe_path(PROJECT_ROOT / "outputs" / "COLE_ARTIST_TAXONOMY_SUMMARY.json")
    tmp_j = out_json.with_name(f"{out_json.name}.tmp-{os.getpid()}")
    tmp_j.write_text(json.dumps(summary_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_json)
    print(f"Saved Cole-2008 artist taxonomy experiment summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
