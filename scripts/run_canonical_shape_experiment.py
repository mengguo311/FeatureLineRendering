#!/usr/bin/env python3
"""Benchmark & visual spotlight gallery for Stage 6: Universal Canonical 3D Shape Optimization & Reconstruction
(Coaxial Surface-of-Revolution Rings/Circles + Coplanar Orthogonal 3D Rectangles & Window Muntin Grids).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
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

from scripts.run_cole_artist_taxonomy_experiment import PRESET_ORDER, ZOOM_CROPS
from scripts.run_three_directions_experiment import UNSEEN_SCENE_CONFIGS, _atomic_merge_summary_json, _restore_annotated_network
from vec_spline3d_universal.canonical_shape_optimizer import optimize_canonical_standard_shapes
from vec_spline3d_universal.cole_line_taxonomy import resolve_artist_filter
from vec_spline3d_universal.direct_radegs_builder import (
    load_direct_radegs_scene_bundle,
    load_dtu_model_radegs_bundle,
    load_nerf_synthetic_radegs_bundle,
)
from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.multimodal_data import MultiModalSceneBundle, MultiModalView
from vec_spline3d_universal.render_eval import (
    evaluate_network_vs_views,
    render_gaussian_bank,
    render_surface_coupled_network_view,
)
from vec_spline3d_universal.schema import CurveNetwork3D, resolve_safe_path
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

ALL_SCENES = ("ficus", "scan24", "scan65", "drums", "lego", "scan37", "chair", "scan40", "scan55", "scan63")

CANONICAL_ROLE_COLORS_BGR_U8: dict[str, tuple[int, int, int]] = {
    "COAXIAL_OR_CIRCLE": (40, 28, 225),   # Vivid Crimson (BGR)
    "RECTANGLE_FRAME": (230, 82, 16),     # Crisp Royal Blue (BGR)
    "WINDOW_MUNTIN": (72, 168, 14),       # Crisp Emerald Green (BGR)
    "TRACK_REFINEMENT": (40, 28, 225),
    "TRACK_GAP": (185, 126, 0),
    "OTHER_CONTEXT": (105, 108, 118),     # Crisp Slate Context (BGR)
    "INK_BLACK": (18, 18, 22),            # Deep Vector Ink Black (BGR)
}
CANONICAL_ROLE_HIGHLIGHTS = {
    "CANONICAL_COAXIAL_ARC": "COAXIAL_OR_CIRCLE",
    "CANONICAL_CIRCLE_ARC": "COAXIAL_OR_CIRCLE",
    "CANONICAL_RECTANGLE_EDGE": "RECTANGLE_FRAME",
    "CANONICAL_WINDOW_MUNTIN": "WINDOW_MUNTIN",
}


def _render_crisp_3d_vector_panel(
    net: CurveNetwork3D,
    hr: SurfaceCoupledHorizonRenderer,
    view: MultiModalView,
    geom_b: Any,
    allowed_cats: set[str] | frozenset[str],
    min_salience: float,
    out_w: int,
    out_h: int,
    crop_box: tuple[int, int, int, int],
    device: torch.device,
    highlight_canonical: bool = False,
    base_canvas_u8: np.ndarray | None = None,
    track_highlights: dict[int, str] | None = None,
) -> tuple[np.ndarray, int, int]:
    """True 3x supersampled 3D-occluded vector renderer (zero Gaussian blur, infinite vector zoom sharpness)."""
    ss = 3
    cw, ch = out_w * ss, out_h * ss
    if base_canvas_u8 is not None:
        canvas = cv2.resize(base_canvas_u8, (cw, ch), interpolation=cv2.INTER_LINEAR)
    else:
        canvas = np.full((ch, cw, 3), 255, dtype=np.uint8)

    x0, y0, x1, y1 = crop_box
    scale_x = float(cw) / max(float(x1 - x0), 1.0)
    scale_y = float(ch) / max(float(y1 - y0), 1.0)
    p_med = max(float(hr.p_med), 1e-5)

    # 1. Collect filtered static 3D curves & sample along each curve for exact point-wise RaDe-GS occlusion
    selected_curves: list[Any] = []
    pts_chunks: list[np.ndarray] = []
    nrm_chunks: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    offset = 0

    for cid in sorted(net.curves.keys()):
        c = net.curves[cid]
        c_cat = c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE"
        c_sal = c.ribbon.cole_salience if c.ribbon is not None else 0.78
        if c_cat not in allowed_cats or c_sal < min_salience:
            continue
        arc_l = c.arc_length(num_samples=32)
        n_s = max(12, min(110, int(np.ceil(arc_l / max(0.65 * p_med, 1e-5)))))
        _, pts_c, _, _, nrm_c = c.evaluate_darboux_frame(num_samples=n_s)
        selected_curves.append(c)
        pts_chunks.append(pts_c)
        nrm_chunks.append(nrm_c)
        slices.append((offset, offset + len(pts_c)))
        offset += len(pts_c)

    # 2. Extract dynamic smooth-surface horizon contour polylines (`dyn_prims`) excluding interior coaxial grooves
    # from `cov_mask` so horizontal rings never puncture vertical barrel silhouettes!
    gs_stat = net.to_line_gaussians(color_mode="ink", allowed_cole_categories=allowed_cats, min_cole_salience=min_salience)
    vis_stat = hr.filter_static_bank_for_view(gs_stat, view, geom_b)
    if "primitive_id" in vis_stat and len(vis_stat["primitive_id"]) > 0:
        non_groove_ids = [
            cid
            for cid, c in net.curves.items()
            if not (c.role == "CANONICAL_COAXIAL_ARC" and (c.ribbon is None or c.ribbon.cole_category != "EXTERIOR_SILHOUETTE"))
        ]
        keep_cov = np.isin(vis_stat["primitive_id"], non_groove_ids)
        vis_stat = {k: v[keep_cov] for k, v in vis_stat.items() if len(v) == len(keep_cov)}
    im_stat = render_gaussian_bank(vis_stat, view, device=device, bg_val=1.0)
    cov_mask = np.min(im_stat, axis=2) < 0.86
    _, dyn_prims = hr.extract_dynamic_horizon_gaussians(
        view, geom_b, cov_mask, color_mode="ink", allowed_cole_categories=allowed_cats
    )

    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    in_frustum_static = 0

    def _draw_runs(pts_3d: np.ndarray, vis_mask: np.ndarray, col_bgr: tuple[int, int, int], thick: int) -> bool:
        xc = pts_3d @ R.T + t
        zc = xc[:, 2]
        ok = vis_mask & (zc > 0.18)
        if int(np.sum(ok)) < 2:
            return False
        u_o = view.fx * xc[:, 0] / np.maximum(zc, 1e-4) + view.cx
        v_o = view.fy * xc[:, 1] / np.maximum(zc, 1e-4) + view.cy
        in_box = ok & (u_o >= x0 - 8) & (u_o <= x1 + 8) & (v_o >= y0 - 8) & (v_o <= y1 + 8)
        if not np.any(in_box):
            return False
        u_s = (u_o - x0) * scale_x
        v_s = (v_o - y0) * scale_y
        uv_i = np.round(np.stack([u_s, v_s], axis=1)).astype(np.int32)

        # Split into contiguous visible runs
        idx_ok = np.flatnonzero(ok)
        splits = np.where(np.diff(idx_ok) > 1)[0] + 1
        drew_any = False
        for run in np.split(idx_ok, splits):
            if len(run) >= 2:
                cv2.polylines(canvas, [uv_i[run].reshape(-1, 1, 2)], False, col_bgr, thick, lineType=cv2.LINE_AA)
                drew_any = True
        return drew_any

    if pts_chunks:
        all_pts = np.concatenate(pts_chunks, axis=0)
        all_nrms = np.concatenate(nrm_chunks, axis=0)
        occ_all, ndotv_all = hr.compute_point_occlusion_and_ndotv(all_pts, view, geom_b, normals=all_nrms)

        # Draw the highlighted edits over the surrounding context.
        for draw_highlights in (False, True):
            for c, (s0, s1) in zip(selected_curves, slices):
                key = (track_highlights.get(c.curve_id) if track_highlights is not None
                       else CANONICAL_ROLE_HIGHLIGHTS.get(c.role))
                if (key is not None) != draw_highlights:
                    continue
                vis_m = ~occ_all[s0:s1]
                if c.ribbon is not None and c.ribbon.view_mode == "HORIZON_CONTOUR":
                    g_sig = max(float(c.ribbon.grazing_sigma), 0.15)
                    vis_m = vis_m & (np.abs(ndotv_all[s0:s1]) <= 1.25 * g_sig)

                if highlight_canonical:
                    col = CANONICAL_ROLE_COLORS_BGR_U8[key or "OTHER_CONTEXT"]
                    thk = max(1, ss - 1)
                    if key is not None:
                        thk = ss + (1 if key == "WINDOW_MUNTIN" else 2)
                else:
                    col = CANONICAL_ROLE_COLORS_BGR_U8["INK_BLACK"]
                    thk = (ss + 1) if c.role in ("CANONICAL_COAXIAL_ARC", "CANONICAL_CIRCLE_ARC", "CANONICAL_RECTANGLE_EDGE") else ss

                if _draw_runs(all_pts[s0:s1], vis_m, col, thk):
                    in_frustum_static += 1

    # Draw dynamic smooth-surface horizon silhouettes
    in_frustum_dyn = 0
    dyn_col = CANONICAL_ROLE_COLORS_BGR_U8["OTHER_CONTEXT"] if highlight_canonical else CANONICAL_ROLE_COLORS_BGR_U8["INK_BLACK"]
    dyn_thk = max(1, ss - 1) if highlight_canonical else (ss + 1)
    for dp in dyn_prims:
        _, pts_d, _, _ = dp.evaluate(num_samples=max(12, min(64, len(dp.control_points) * 3)))
        if _draw_runs(pts_d, np.ones(len(pts_d), dtype=bool), dyn_col, dyn_thk):
            in_frustum_dyn += 1

    # Area-average downsample `3x -> 1x` and convert BGR -> RGB
    crisp_bgr = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(crisp_bgr, cv2.COLOR_BGR2RGB), in_frustum_static, in_frustum_dyn


def save_canonical_spotlight_plate(
    out_path: Path,
    view: MultiModalView,
    net_before: CurveNetwork3D,
    hr_before: SurfaceCoupledHorizonRenderer,
    net_after: CurveNetwork3D,
    hr_after: SurfaceCoupledHorizonRenderer,
    canon_stats: dict[str, Any],
    device: torch.device,
    crop_box: tuple[int, int, int, int] | None = None,
    partial_intervals: bool = False,
) -> Path:
    """High-resolution 2x2 Quad Comparison Plate (3x supersampled crisp vector rendering, zero Gaussian blur):
    [Top-Left: Original RGB]              | [Top-Right: Before Geometric Simplification]
    [Bottom-Left: After Simplification]   | [Bottom-Right: 1:1 Vector Overlay on Original RGB]
    """
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    rgb_vis = view.rgb if view.rgb is not None else np.repeat(view.alpha[..., None], 3, axis=2)
    rgb_u8 = (np.clip(rgb_vis, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h_im, w_im = rgb_u8.shape[:2]

    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        x0, x1 = max(0, min(x0, w_im - 32)), max(32, min(x1, w_im))
        y0, y1 = max(0, min(y0, h_im - 32)), max(32, min(y1, h_im))
        eff_crop = (x0, y0, x1, y1)
        pw = 740
        ph = int(round(pw * float(y1 - y0) / max(float(x1 - x0), 1.0)))
        rgb_crop = cv2.resize(rgb_u8[y0:y1, x0:x1], (pw, ph), interpolation=cv2.INTER_LANCZOS4)
    else:
        eff_crop = (0, 0, w_im, h_im)
        pw = 800
        ph = int(round(pw * float(h_im) / max(float(w_im), 1.0)))
        rgb_crop = cv2.resize(rgb_u8, (pw, ph), interpolation=cv2.INTER_AREA)

    geom_b = hr_after.render_geometry_buffer(view)
    l4_cats, l4_sal = resolve_artist_filter(preset="L4_clean_illustration")
    track_stats = canon_stats.get("track_refinement")
    track_highlights = None
    if track_stats is not None:
        track_highlights = {int(receipt["curve_id"]): "TRACK_REFINEMENT"
                            for receipt in track_stats["replacement_receipts"]}
        track_highlights.update({int(receipt["curve_id"]): "TRACK_GAP"
                                 for receipt in track_stats["gap_receipts"]})

    pan_bef, n_vis_bef, _ = _render_crisp_3d_vector_panel(
        net_before, hr_before, view, geom_b, l4_cats, l4_sal, pw, ph, eff_crop, device, highlight_canonical=False
    )

    # Bottom-Left: After Target-Region Geometric Simplification (pure crisp black vector ink on white)
    pan_aft, n_vis_aft, d_vis_aft = _render_crisp_3d_vector_panel(
        net_after, hr_after, view, geom_b, l4_cats, l4_sal, pw, ph, eff_crop, device, highlight_canonical=False
    )

    # Bottom-Right: Crisp Canonical Vector Overlay directly on Faded Original RGB
    faded_rgb_u8 = np.clip(0.46 * rgb_crop.astype(np.float32) + 0.54 * 255.0, 0.0, 255.0).astype(np.uint8)
    faded_bgr_u8 = cv2.cvtColor(faded_rgb_u8, cv2.COLOR_RGB2BGR)
    pan_ovl, _, _ = _render_crisp_3d_vector_panel(
        net_after,
        hr_after,
        view,
        geom_b,
        l4_cats,
        l4_sal,
        pw,
        ph,
        eff_crop,
        device,
        highlight_canonical=True,
        base_canvas_u8=faded_bgr_u8,
        track_highlights=track_highlights,
    )

    if track_stats is not None:
        after_name = "After Observation-First Fitting"
        if partial_intervals:
            after_name += " with Partial Intervals"
        overlay_title = "Accepted Edits on Held-Out RGB"
        legend_title = (f"Scene totals   {track_stats['accepted_replacements']} refined intervals"
                        f"   {track_stats['accepted_gaps']} reconnected gaps")
        legend = [
            ("TRACK_REFINEMENT", "Refined interval"),
            ("TRACK_GAP", "Reconnected gap"),
            ("OTHER_CONTEXT", "Context structure and silhouette"),
        ]
    else:
        circles = canon_stats["coaxial_and_circles"]
        planes = canon_stats["planar_rectangles_and_grids"]
        n_rings = circles["coaxial_rings_built"] + circles["standalone_circles_built"] + planes.get("arches_fitted", 0)
        n_rects, n_muns = planes["rectangles_reconstructed"], planes["muntins_reconstructed"]
        after_name = "After Scaffold-Guided Fitting"
        overlay_title = f"Fitted Overlay ({n_rings} Rings/Arcs / {n_rects} Windows / {n_muns} Muntins)"
        legend_title = "3D Vector Primitives"
        legend = [
            ("COAXIAL_OR_CIRCLE", "Coaxial ring or arc"),
            ("RECTANGLE_FRAME", "Rectangle edge"),
            ("WINDOW_MUNTIN", "Mullion"),
            ("OTHER_CONTEXT", "Context structure and silhouette"),
        ]

    pad = 12
    hdr_h = 34
    leg_h = 32
    tot_w = 2 * pw + 3 * pad
    tot_h = 2 * (ph + hdr_h) + 3 * pad + leg_h
    grid = Image.new("RGB", (tot_w, tot_h), color=(244, 245, 248))
    draw = ImageDraw.Draw(grid)

    quad_specs = [
        (0, 0, rgb_crop, f"[1] Original Held-Out RGB ({net_after.scene_name} {view.view_name})"),
        (1, 0, pan_bef, f"[2] Before Scaffold Fitting ({n_vis_bef} visible curves in view)"),
        (0, 1, pan_aft, f"[3] {after_name} ({n_vis_aft} visible curves +{d_vis_aft} silhouette)"),
        (1, 1, pan_ovl, f"[4] {overlay_title}"),
    ]
    for col_i, row_i, pan_img, title in quad_specs:
        ox = pad + col_i * (pw + pad)
        oy = pad + row_i * (ph + hdr_h + pad)
        draw.rectangle([ox - 1, oy + hdr_h - 1, ox + pw, oy + hdr_h + ph], outline=(205, 208, 215), width=1)
        grid.paste(Image.fromarray(pan_img), (ox, oy + hdr_h))
        draw.text((ox + 6, oy + 8), title, fill=(18, 20, 26))

    ly = tot_h - leg_h + 6
    lx = pad + 8
    draw.text((lx, ly), legend_title, fill=(25, 28, 34))
    lx += int(draw.textlength(legend_title)) + 28
    for k_c, lbl in legend:
        bgr = CANONICAL_ROLE_COLORS_BGR_U8[k_c]
        rgb_c = (bgr[2], bgr[1], bgr[0])
        draw.rectangle([lx, ly + 1, lx + 14, ly + 13], fill=rgb_c, outline=(35, 35, 40))
        draw.text((lx + 19, ly), lbl, fill=(25, 28, 34))
        lx += int(draw.textlength(lbl)) + 42

    grid.save(dest)
    return dest


def _load_scene_and_base_network(sc: str, device: torch.device, *, training_only: bool = False) -> tuple[MultiModalSceneBundle, Path, tuple[int, int, int, int] | None]:
    if sc in ("scan24", "ficus", "scan65"):
        n_b = 36 if sc == "ficus" else 32
        bundle = load_direct_radegs_scene_bundle(sc, num_build_views=n_b, device=device, training_only=training_only)
        pkg_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"hybrid_ab_{sc}" / "parametric_consolidated")
        crop = ZOOM_CROPS.get(sc)
        return bundle, pkg_dir, crop

    cfg = UNSEEN_SCENE_CONFIGS[sc]
    if cfg["kind"] == "nerf_synthetic":
        bundle = load_nerf_synthetic_radegs_bundle(
            scene_name=sc,
            ply_path=cfg["ply"],
            data_dir=cfg["data_dir"],
            num_build_views=int(cfg["num_build_views"]),
            bg_val=float(cfg["bg_val"]), training_only=training_only,
            device=device,
        )
    else:
        bundle = load_dtu_model_radegs_bundle(
            scene_name=sc,
            ply_path=cfg["ply"],
            cameras_json_path=cfg["cameras_json"],
            num_build_views=int(cfg["num_build_views"]),
            bg_val=float(cfg["bg_val"]), training_only=training_only,
            device=device,
        )
    pkg_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"unseen_radegs_{sc}" / "parametric_consolidated")
    return bundle, pkg_dir, cfg.get("zoom")


def _build_single_training_rgb_c2l50_cache(
    out_npz: Path,
    scene: str,
    view: MultiModalView,
    boundary_mod: Any,
) -> None:
    """Compute C2L50 original-RGB fields for a single calibrated training camera and atomically cache inside outputs/."""
    from skimage.morphology import skeletonize

    from vec_spline3d_universal.multimodal_data import _compute_edge_dt_and_tangent

    cfg = UNSEEN_SCENE_CONFIGS.get(scene)
    if cfg is None:
        raise ValueError(f"Cannot auto-build original RGB training cache for unregistered scene {scene}.")

    h, w = int(view.height), int(view.width)
    if cfg["kind"] == "nerf_synthetic":
        stem = view.view_name[len("train_") :] if view.view_name.startswith("train_") else view.view_name
        orig_p = resolve_safe_path(Path(cfg["data_dir"]) / "train" / f"{stem}.png")
        with Image.open(orig_p) as im_pil:
            rgba = np.asarray(im_pil.convert("RGBA"), dtype=np.float32) / 255.0
        if rgba.shape[:2] != (h, w):
            rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_AREA)
        a = rgba[..., 3:4]
        rgb_f = np.clip(rgba[..., :3] * a + 1.0 * (1.0 - a), 0.0, 1.0)
        resampler_desc = "Original NeRF Synthetic RGBA composited over white, native 800x800 without resampling"
    else:
        img_dir = cfg.get("orig_images_dir")
        if not img_dir:
            raise ValueError(f"Missing orig_images_dir in UNSEEN_SCENE_CONFIGS for DTU scene {scene}.")
        orig_p = resolve_safe_path(Path(img_dir) / f"{view.view_name}.png")
        resample_bicubic = getattr(Image, "Resampling", Image).BICUBIC
        with Image.open(orig_p) as im_pil:
            im_rs = im_pil.convert("RGB").resize((w, h), resample=resample_bicubic)
            rgb_f = np.asarray(im_rs, dtype=np.float32) / 255.0
        resampler_desc = "Original DTU RGB channels, Pillow BICUBIC 2x downsample, prepared alpha unused"

    rgb_u8 = np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)
    rgb_det = rgb_u8.astype(np.float32) / 255.0
    f_det = boundary_mod.analyze(rgb_det, dict(scales=[1.4, 2.8, 5.6]))
    soft = np.maximum(f_det["structural"], 0.5 * f_det["detail"])
    darkness = np.clip(1.0 - boundary_mod.ink(soft, gain=1, sigma=0.5)[..., 0], 0.0, 1.0).astype(np.float32)
    marked = darkness > 0.2
    skel = skeletonize(marked)
    edge_mask = skel | (marked & (darkness > 0.22))
    edge_dt, edge_tang = _compute_edge_dt_and_tangent(darkness, edge_mask)

    entry_doc = {
        "scene": scene,
        "split": "train",
        "view_name": view.view_name,
        "pixel_grid_wh": [w, h],
        "detector": "C2L50 (RGB only)",
        "original_rgb_source": str(orig_p),
        "resampler": resampler_desc,
    }
    dest = resolve_safe_path(out_npz)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dest.with_name(f"{dest.stem}.tmp-{os.getpid()}.npz")
    np.savez_compressed(
        tmp_p,
        entry=np.array(json.dumps(entry_doc, sort_keys=True)),
        rgb=rgb_u8,
        skeleton=skel.astype(bool),
        edge_strength=darkness.astype(np.float32),
        edge_mask=edge_mask.astype(bool),
        edge_dt=edge_dt.astype(np.float32),
        edge_tangent_2d=edge_tang.astype(np.float32),
    )
    os.replace(tmp_p, dest)


def _load_cached_training_rgb_edges(
    cache_root: Path, scene: str, bundle: MultiModalSceneBundle,
) -> list[MultiModalView]:
    """Read per-camera C2L50 fields and keep the calibrated training geometry (building missing local cache inside outputs/)."""
    cache_root = resolve_safe_path(cache_root)
    local_cache_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / "cache_training_rgb_edges" / scene)
    ext_scene_dir = cache_root / scene
    if ext_scene_dir.is_dir():
        scene_dir = ext_scene_dir
    elif (cache_root / f"{bundle.train_views[0].view_name}.npz").is_file() if bundle.train_views else False:
        scene_dir = cache_root
    else:
        scene_dir = local_cache_dir

    eval_names = {view.view_name for view in bundle.eval_views}
    boundary_mod: Any = None
    c2l_code_dir = resolve_safe_path(
        "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01"
    )
    views = []
    for view in bundle.train_views:
        if view.split != "train" or view.view_name in eval_names:
            raise ValueError(f"RGB edge cache requires training cameras. Found {view.view_name}.")
        path = scene_dir / f"{view.view_name}.npz"
        if not path.is_file():
            local_path = local_cache_dir / f"{view.view_name}.npz"
            if not local_path.is_file():
                if boundary_mod is None:
                    if str(c2l_code_dir) not in sys.path:
                        sys.path.insert(0, str(c2l_code_dir))
                    import boundary as _b_mod  # type: ignore

                    boundary_mod = _b_mod
                _build_single_training_rgb_c2l50_cache(local_path, scene, view, boundary_mod)
            path = local_path
        shape = (view.height, view.width)
        with np.load(resolve_safe_path(path), allow_pickle=False) as cached:
            entry = json.loads(str(cached["entry"]))
            if (entry.get("split", "train") != "train" or entry.get("scene") != scene
                    or entry.get("view_name") != view.view_name
                    or entry.get("pixel_grid_wh") != list(shape[::-1])):
                raise ValueError(f"RGB edge cache camera or pixel grid mismatch for {path}.")
            if entry.get("detector") != "C2L50 (RGB only)":
                raise ValueError(f"RGB edge cache detector must be C2L50 (RGB only) for {path}.")
            fields = {
                key: cached[key]
                for key in ("rgb", "edge_strength", "skeleton", "edge_mask", "edge_dt", "edge_tangent_2d")
            }
        for key, values in fields.items():
            expected = shape + {"rgb": (3,), "edge_tangent_2d": (2,)}.get(key, ())
            if values.shape != expected:
                raise ValueError(f"RGB edge cache field {key} has shape {values.shape} in {path}. Expected {expected}.")
        if fields["rgb"].dtype != np.uint8:
            raise ValueError(f"RGB edge cache field rgb must use uint8 pixels in {path}.")
        fields["rgb"] = fields["rgb"].astype(np.float32) / 255.
        views.append(replace(view, is_original_c2l_build=True, **fields))
    return views


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 Canonical Shape Optimization & Reconstruction.")
    parser.add_argument("--scenes", nargs="+", default=list(ALL_SCENES), choices=list(ALL_SCENES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preserve-supported-fine-details", action="store_true",
                        help="Keep fine 3D intervals corroborated by training-view RGB lines and depth.")
    parser.add_argument("--soft-scaffold-shapes", action="store_true",
                        help="Use standard shapes as weak references for observed finite curve fitting.")
    parser.add_argument("--soft-scaffold-rgbd-offsets", action="store_true",
                        help="Also fit observed offsets lifted from calibrated training RGB and depth pixels.")
    parser.add_argument("--track-first", action="store_true",
                        help="Associate supported finite 3D tracks before weak shape fitting and guarded replacement.")
    parser.add_argument("--track-first-partial", action="store_true",
                        help="Use observation-first fitting and allow independently supported sub-intervals.")
    parser.add_argument("--training-edge-cache", type=Path,
                        help="Read original-photo C2L50 training fields from per-camera NPZ files in this directory or its scene subdirectory.")
    parser.add_argument(
        "--artifact-dir",
        default="/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee",
    )
    args = parser.parse_args()
    track_first = args.track_first or args.track_first_partial
    if args.training_edge_cache and not (track_first or args.soft_scaffold_shapes
                                         or args.soft_scaffold_rgbd_offsets or args.preserve_supported_fine_details):
        parser.error("--training-edge-cache requires a training evidence mode.")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    art_dir = resolve_safe_path(args.artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    training_edge_cache = resolve_safe_path(args.training_edge_cache) if args.training_edge_cache else None
    track_mode = "Track-first partial" if args.track_first_partial else "Track-first"
    if args.track_first_partial:
        experiment_tag = "canonical_shapes_track_first_partial"
    elif track_first:
        experiment_tag = "canonical_shapes_track_first"
    elif args.soft_scaffold_rgbd_offsets:
        experiment_tag = "canonical_shapes_soft_rgbd"
    elif args.soft_scaffold_shapes:
        experiment_tag = "canonical_shapes_soft"
    elif args.preserve_supported_fine_details:
        experiment_tag = "canonical_shapes_supported"
    else:
        experiment_tag = "canonical_shapes"
    if training_edge_cache:
        experiment_tag += "_rgb_edges"

    report_all: dict[str, Any] = {"scenes": {}}
    for sc in args.scenes:
        t0 = time.time()
        print(f"\n=== [Canonical Shape Optimizer | {sc}] Loading cached RaDe-GS bundle & parametric network ===", flush=True)
        bundle, base_pkg, crop_box = _load_scene_and_base_network(sc, device=device)
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)
        net_before = _restore_annotated_network(base_pkg, bundle, evaluator, device)
        detail_evaluator = None
        if training_edge_cache:
            training_rgb = _load_cached_training_rgb_edges(training_edge_cache, sc, bundle)
            detail_evaluator = GPUViewFieldEvaluator(training_rgb, device=device)

        t_opt0 = time.time()
        net_after, canon_stats = optimize_canonical_standard_shapes(
            net_before, replace(bundle, eval_views=[]), evaluator, preserve_supported_fine_details=args.preserve_supported_fine_details,
            detail_evaluator=detail_evaluator,
            soft_scaffold_shapes=args.soft_scaffold_shapes,
            soft_scaffold_rgbd_offsets=args.soft_scaffold_rgbd_offsets,
            soft_scaffold_track_first=track_first,
            soft_scaffold_track_partial=args.track_first_partial)
        opt_wall = round(time.time() - t_opt0, 2)

        out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"{experiment_tag}_{sc}")
        net_after.save_package(out_dir / "canonical_network", include_derived=True)

        if track_first:
            tracks = canon_stats["track_refinement"]
            print(f"[{track_mode} | {sc}] Optimized in {opt_wall:.2f}s: "
                  f"{tracks['accepted_replacements']} replaced intervals, {tracks['accepted_gaps']} joined gaps", flush=True)
        else:
            print(
            f"[Canonical | {sc}] Optimized in {opt_wall:.2f}s: curves {canon_stats['before_curves']} -> {canon_stats['after_curves']} | "
            f"RevFamilies={canon_stats['coaxial_and_circles']['revolution_families']}, "
            f"CoaxialRings={canon_stats['coaxial_and_circles']['coaxial_rings_built']}, "
            f"Circles={canon_stats['coaxial_and_circles']['standalone_circles_built']}, "
            f"RetiredAzim={canon_stats['coaxial_and_circles']['retired_azimuthal_fragments']} | "
            f"Planes={canon_stats['planar_rectangles_and_grids']['dominant_planes']}, "
            f"Rects={canon_stats['planar_rectangles_and_grids']['rectangles_reconstructed']}, "
            f"Arches={canon_stats['planar_rectangles_and_grids'].get('arches_fitted', 0)}, "
            f"Muntins={canon_stats['planar_rectangles_and_grids']['muntins_reconstructed']}, "
            f"Merged={canon_stats['planar_rectangles_and_grids'].get('collinear_merged', 0)}, "
            f"Corners90={canon_stats['planar_rectangles_and_grids']['corners_snapped_90deg']}",
                flush=True,
            )

        assert bundle.surface_ply_path is not None
        hr_before = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_before, bundle.train_views, device=device)
        hr_after = SurfaceCoupledHorizonRenderer(bundle.surface_ply_path, net_after, bundle.train_views, device=device)

        preset_eval: dict[str, Any] = {}
        for p_key in (*PRESET_ORDER, "albedo_graphic"):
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
            preset_eval[p_key] = {
                "before_curves": c_bef,
                "after_curves": c_aft,
                "before_eval": ev_bef,
                "after_eval": ev_aft,
            }
            print(
                f"  [{sc} | {p_key:22s}] Before({c_bef:4d}): F1={ev_bef['f1_2_5px_pct']:.2f}% (P={ev_bef['precision_2_5px_pct']:.2f}%, R={ev_bef['recall_2_5px_pct']:.2f}%, CD={ev_bef['bidirectional_chamfer_2d_px']:.3f}px) -> "
                f"After({c_aft:4d}): F1={ev_aft['f1_2_5px_pct']:.2f}% (P={ev_aft['precision_2_5px_pct']:.2f}%, R={ev_aft['recall_2_5px_pct']:.2f}%, CD={ev_aft['bidirectional_chamfer_2d_px']:.3f}px)",
                flush=True,
            )

        figs: dict[str, str] = {}
        for vw in bundle.eval_views[: min(2, len(bundle.eval_views))]:
            p_full = save_canonical_spotlight_plate(
                out_dir / f"canon_full_{vw.view_name}.png",
                vw,
                net_before,
                hr_before,
                net_after,
                hr_after,
                canon_stats,
                device=device,
                crop_box=None,
                partial_intervals=args.track_first_partial,
            )
            p_zoom = save_canonical_spotlight_plate(
                out_dir / f"canon_zoom_{vw.view_name}.png",
                vw,
                net_before,
                hr_before,
                net_after,
                hr_after,
                canon_stats,
                device=device,
                crop_box=crop_box,
                partial_intervals=args.track_first_partial,
            )
            name_prefix = experiment_tag.replace("canonical_shapes", "canon")
            shutil.copy2(p_full, art_dir / f"{name_prefix}_{sc}_full_{vw.view_name}.png")
            shutil.copy2(p_zoom, art_dir / f"{name_prefix}_{sc}_zoom_{vw.view_name}.png")
            figs[f"full_{vw.view_name}"] = str(p_full)
            figs[f"zoom_{vw.view_name}"] = str(p_zoom)

        sc_rec = {
            "optimize_seconds": opt_wall,
            "total_wall_seconds": round(time.time() - t0, 2),
            "canonical_stats": canon_stats,
            "preset_eval": preset_eval,
            "figures": figs,
        }
        if training_edge_cache:
            sc_rec["training_edge_cache"] = str(training_edge_cache)
        report_all["scenes"][sc] = sc_rec
        out_json = resolve_safe_path(PROJECT_ROOT / "outputs" / f"{experiment_tag.upper()}_SUMMARY.json")
        _atomic_merge_summary_json(out_json, sc, sc_rec)
        print(f"[Canonical | {sc}] Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
