#!/usr/bin/env python3
"""Benchmark the frozen G1/G2 backbone and depth-coupled image-space strokes."""
from __future__ import annotations

import argparse
import json
import os
import warnings
from tempfile import NamedTemporaryFile
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_canonical_shape_experiment import _load_scene_and_base_network
from scripts.run_personalized_npr_showcase import (
    _build_equal_width_baseline_spec, _build_orbital_turntable_views, _compose_6panel_grid,
    _crop_and_resize_u8, _make_split_ref_vs_baseline,
)
from scripts.run_three_directions_experiment import _atomic_merge_summary_json
from vec_spline3d_universal.image_space_line_layer import (
    ImageSpaceLineConfig, _get_c2l50_boundary, rasterize_image_space_strokes_mask,
)
from vec_spline3d_universal.image_space_selection import SELECTION_MODES
from vec_spline3d_universal.multiview_detail_field import MultiviewDetailField
from vec_spline3d_universal.npr_layered_renderer import (
    PersonalizedNPRSceneSession, export_layered_npr_svg, plan_ink_mask, render_plan_ink,
)
from vec_spline3d_universal.npr_style_spec import SIGNATURE_NPR_PRESET_ORDER, get_npr_style_preset
from vec_spline3d_universal.render_eval import score_projected_edges
from vec_spline3d_universal.schema import COLE_GRADES, CurveNetwork3D, _atomic_output, resolve_safe_path

SCENES = ("scan24", "scan37", "scan40", "scan55", "scan63", "scan65", "drums", "lego", "chair", "ficus")
OUTPUTS = PROJECT_ROOT / "outputs"
ARTIFACT_DIR = Path("/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee/hybrid_3d_is")
METRICS = ("precision_2_5px_pct", "recall_2_5px_pct", "f1_2_5px_pct", "bidirectional_chamfer_2d_px")
COLORS = {"IS_DEPTH_GEOM": (214, 105, 20), "IS_FLOW_APPEARANCE": (28, 145, 77),
          "IS_SPECULAR_ACCENT": (154, 67, 196)}


def _render_camera(vw):
    """Expose only pose, intrinsics, dimensions and a label to the session."""
    return SimpleNamespace(view_name=vw.view_name, width=vw.width, height=vw.height,
                           fx=vw.fx, fy=vw.fy, cx=vw.cx, cy=vw.cy, w2c=vw.w2c,
                           c2w=vw.c2w, cam_center=vw.cam_center)


def _u8(image):
    return (np.clip(image, 0., 1.) * 255. + .5).astype(np.uint8)


def _predictions(res):
    """Style-independent extraction diagnostics retained for paired H7 comparisons."""
    backbone = res.backbone_cov_mask
    geom_flow = [s for s in res.strokes if s.layer != "IS_SPECULAR_ACCENT"]
    hybrid = backbone | rasterize_image_space_strokes_mask(geom_flow, *backbone.shape)
    if res.soft_detail_ink is not None:
        hybrid |= res.soft_detail_ink >= res.stats.get("soft_detail_eval_thresh", .24)
    spec = [s for s in res.strokes if s.layer == "IS_SPECULAR_ACCENT"]
    return {"backbone_g1_g2_only": backbone, "hybrid_geom_flow": hybrid,
            "hybrid_all_layers": hybrid | rasterize_image_space_strokes_mask(spec, *backbone.shape)}


def _original_png_reference(directory, cam, cfg):
    """Build an evaluation target independently, after freezing the predictions."""
    stem = cam.view_name.removeprefix("test_")
    path = resolve_safe_path(directory / (stem + ".png"))
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"), np.float32) / 255.
    if rgba.shape[:2] != (cam.height, cam.width):
        raise ValueError(f"Reference PNG dimensions differ from camera grid at {path}")
    alpha = rgba[..., 3:]
    rgb = np.rint(255. * (rgba[..., :3] * alpha + (1. - alpha))) / 255.
    detector = _get_c2l50_boundary(cfg.c2l_code_dir)
    if detector is None:
        raise RuntimeError("Original PNG scoring requires the C2L50 detector")
    fields = detector.analyze(rgb, dict(scales=[1.4, 2.8, 5.6]))
    soft = np.maximum(fields["structural"], .5 * fields["detail"])
    darkness = 1. - detector.ink(soft, gain=1., sigma=.5)[..., 0]
    return skeletonize(darkness > .2) | (darkness > .22)


def _save_plate(out_dir, art_dir, filename, images, titles, banner, crop=None):
    panels = [_crop_and_resize_u8(image, crop, 480, 480) for image in images]
    path = _compose_6panel_grid(out_dir / filename, panels, titles, banner, pw=480, ph=480)
    dest = resolve_safe_path(art_dir / filename)
    if dest != path:
        with path.open("rb") as src, _atomic_output(dest) as tmp:
            shutil.copyfileobj(src, tmp)
    return str(dest)


def _primary_plates(sc, out_dir, art_dir, crop, cam, geom, sh_rgb, res, sess, ref_rgb, arch_render):
    buffers = dict(geom_buf=geom, sh_rgb_buf=sh_rgb, supersample=3)
    baseline, _ = sess.render_view(cam, _build_equal_width_baseline_spec(), **buffers)
    styles = []
    svg_info = {}
    for name in SIGNATURE_NPR_PRESET_ORDER:
        spec = get_npr_style_preset(name)
        image, plan = arch_render if name == "arch_pen_wash" else sess.render_view(cam, spec, **buffers)
        styles.append(_u8(image))
        if name == "arch_pen_wash":
            svg = export_layered_npr_svg(out_dir / f"{sc}_{cam.view_name}_hybrid_arch.svg",
                                         plan, spec, allowed_root=out_dir)
            groups = ET.parse(svg).getroot().findall("{http://www.w3.org/2000/svg}g")
            svg_info = {"path": str(svg), "svg_kb": svg.stat().st_size / 1024.,
                        "layer_counts": {g.attrib["id"]: len(g) for g in groups}}

    ref = _u8(ref_rgb)
    split = _make_split_ref_vs_baseline(ref, _u8(baseline))
    titles = ["[1] Split RGB / Equal-Width Hybrid", "[2] Arch Pen & Wash", "[3] Eastern Baimiao Ink",
              "[4] Ligne Claire Cel (+ IS Glints)", "[5] Scientific Copperplate", "[6] Technical ISO Blueprint"]
    figures = {}
    for suffix, box in (("full", None), ("zoom", crop)):
        figures[f"styles_{suffix}"] = _save_plate(
            out_dir, art_dir, f"hybrid_npr_{sc}_styles_{suffix}.png", [split, *styles], titles,
            f"{sc} | {cam.view_name} | Signature NPR styles ({suffix})", box)

    backbone = np.full_like(ref, 255)
    backbone[res.backbone_cov_mask] = (29, 48, 85)
    detail = np.full_like(ref, 255)
    if res.soft_detail_ink is not None:
        alpha = res.soft_detail_ink[..., None]
        detail = np.rint((1. - alpha) * detail + alpha * np.array([46, 86, 91])).astype(np.uint8)
    unified = detail.copy()
    unified[res.backbone_cov_mask] = backbone[res.backbone_cov_mask]
    for layer, color in COLORS.items():
        mask = rasterize_image_space_strokes_mask([s for s in res.strokes if s.layer == layer],
                                                  cam.height, cam.width)
        detail[mask] = unified[mask] = color
    stats = sess.backbone_prune_stats
    titles = [f"[1] Held-Out RGB ({cam.view_name})",
              f"[2] 3D G1+G2 only ({stats['drawable_curves']} curves)",
              "[3] Depth-Coupled Image-Space Layer",
              f"[4] Unified Hybrid (snap={res.stats['snapped_endpoints_to_3d']} 3D-IS welds)",
              "[5] Hybrid Arch Pen & Wash", "[6] Hybrid Eastern Baimiao Ink"]
    panels = [ref, backbone, detail, unified, *styles[:2]]
    banner = (f"{sc}   |   Slate-teal: soft ink   |   Navy: 3D G1+G2   |   Orange: IS_DEPTH_GEOM"
              "   |   Green: IS_FLOW_APPEARANCE   |   Purple: IS_SPECULAR_ACCENT")
    figures["decomposition"] = _save_plate(
        out_dir, art_dir, f"hybrid_decomp_{sc}_full.png", panels, titles, banner)
    if crop is not None:
        figures["decomposition_zoom"] = _save_plate(
            out_dir, art_dir, f"hybrid_decomp_{sc}_zoom.png", panels, titles, banner, crop)
    return figures, svg_info


def _point_persistence(a, b, radius):
    """Symmetric fraction of 3D samples with a same-layer neighbor in the adjacent frame."""
    if not len(a) or not len(b):
        return float(not len(a) and not len(b))
    matched = sum(np.count_nonzero(cKDTree(dst).query(src)[0] <= radius)
                  for src, dst in ((a, b), (b, a)))
    return matched / (len(a) + len(b))


def _write_mp4(dest, frames):
    dest = resolve_safe_path(dest)
    with NamedTemporaryFile(dir=dest.parent, suffix=".mp4", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 16., frames[0].size)
        try:
            if not writer.isOpened():
                warnings.warn(f"MP4 encoder unavailable for {dest.name}")
                return
            for frame in frames:
                writer.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if path.stat().st_size:
            os.replace(path, dest)
        else:
            warnings.warn(f"MP4 encoder produced an empty file for {dest.name}")
    finally:
        path.unlink(missing_ok=True)


def _turntable(sc, art_dir, sess, camera, train_views):
    views = _build_orbital_turntable_views(camera, train_views, sess.net, num_frames=36, orbit_sweep_deg=36.)
    spec = get_npr_style_preset("arch_pen_wash")
    frames, points, chains, alphas = [], [], [], []
    static_ids = {chain.chain_id for chain in sess.chains}
    layers = ("IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE", "IS_SPECULAR_ACCENT")
    sess.enable_temporal_stabilization(True)
    try:
        for pose in views[-4:]:
            geom, sh_rgb = sess.prepare_view_buffers(pose, bg_val=.97)
            sess.render_view(pose, spec, geom_buf=geom, sh_rgb_buf=sh_rgb, supersample=1)
        for pose in views:
            geom, sh_rgb = sess.prepare_view_buffers(pose, bg_val=.97)
            image, plan = sess.render_view(pose, spec, geom_buf=geom, sh_rgb_buf=sh_rgb, supersample=2)
            strokes = sess.get_image_space_layer(pose, geom, sh_rgb).strokes
            frame_points = {}
            for layer in layers:
                parts = [st.pts_3d for st in strokes if st.layer == layer]
                frame_points[layer] = np.concatenate(parts) if parts else np.empty((0, 3))
            arcs = [prim.evaluate(num_samples=24)[1] for prim in sess._is_horizons]
            frame_points["horizons"] = np.concatenate(arcs) if arcs else np.empty((0, 3))
            points.append(frame_points)
            samples = defaultdict(list)
            for ribbons in plan.ribbons_by_category.values():
                for ribbon in ribbons:
                    if ribbon.chain_id in static_ids and not ribbon.role.startswith("IMAGE_SPACE_"):
                        samples[ribbon.chain_id].append(ribbon.alpha)
            chains.append(set(samples))
            alphas.append({cid: float(np.concatenate(parts).mean()) for cid, parts in samples.items()})
            frames.append(Image.fromarray(_crop_and_resize_u8(_u8(image), None, 520, 520)))
    finally:
        sess.enable_temporal_stabilization(False)

    _write_mp4(art_dir / f"hybrid_turntable_{sc}.mp4", frames)
    mosaic = Image.new("RGB", (1040, 1040))
    for i, index in enumerate((0, 9, 18, 27)):
        mosaic.paste(frames[index], (520 * (i % 2), 520 * (i // 2)))
    palette = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    dest = resolve_safe_path(art_dir / f"hybrid_turntable_{sc}.gif")
    with _atomic_output(dest) as tmp:
        frames[0].save(tmp, format="GIF", save_all=True, append_images=frames[1:], loop=0,
                       # GIF stores centiseconds. Alternate delays to average 65 ms.
                       duration=[60, 70] * (len(frames) // 2), palette=palette.getpalette(), optimize=False)

    # Include the last-to-first transition of the encoded loop.
    metrics = defaultdict(list)
    previous = np.asarray(frames[-1].convert("RGB"), dtype=np.int16)
    for i, frame in enumerate(frames):
        current = np.asarray(frame.convert("RGB"), dtype=np.int16)
        metrics["mean_frame_rgb_diff"].append(np.abs(current - previous).mean() / 255.)
        previous = current
        union = chains[i] | chains[i-1]
        metrics["mean_3d_chain_jaccard"].append(len(chains[i] & chains[i-1]) / len(union) if union else 1.)
        metrics["mean_3d_static_pops_per_frame"].append(sum(
            abs(alphas[i].get(cid, 0.) - alphas[i-1].get(cid, 0.)) > .25 for cid in union))
        metrics["mean_dyn_horizon_3d_persistence"].append(
            _point_persistence(points[i]["horizons"], points[i-1]["horizons"], 3.5 * sess.hr.p_med))
        for layer, key in zip(layers, ("mean_is_geom_3d_persistence", "mean_is_flow_3d_persistence",
                                       "mean_is_specular_3d_persistence")):
            metrics[key].append(_point_persistence(points[i][layer], points[i-1][layer], 2.5 * sess.hr.p_med))
    summary = {key: float(np.mean(values)) for key, values in metrics.items()}
    summary["loop_seam_rgb_diff"] = metrics["mean_frame_rgb_diff"][0]
    summary["interior_median_rgb_diff"] = float(np.median(metrics["mean_frame_rgb_diff"][1:]))
    return str(dest), summary


def _run_scene(sc, device, art_dir, turntable, turntable_only=False, reference_dir=None, graded_root=OUTPUTS,
               selection_mode="h7", h11_detail=False, h12_detail=False):
    bundle, _, crop = _load_scene_and_base_network(sc, device)
    if not bundle.eval_views:
        raise ValueError(f"{sc} has no held-out views")
    scene_root = graded_root / f"cole_2008_graded_{sc}"
    net = CurveNetwork3D.load_package(scene_root / "graded_network")
    field = MultiviewDetailField.load(scene_root / "detail_field") if h12_detail else None
    if h12_detail:
        cfg = ImageSpaceLineConfig.h12()
    elif h11_detail:
        cfg = ImageSpaceLineConfig.h11()
    else:
        cfg = ImageSpaceLineConfig(selection_mode=selection_mode)
    sess = PersonalizedNPRSceneSession(net, bundle.surface_ply_path, bundle.train_views, device,
                                       hybrid_image_space=True, image_space_config=cfg, detail_field=field)
    if turntable_only:
        path, stability = _turntable(sc, art_dir, sess, _render_camera(bundle.eval_views[0]), bundle.train_views)
        _atomic_merge_summary_json(art_dir / "turntable_stability.json", sc,
                                   {"turntable": path, "turntable_stability": stability,
                                    "selection_mode": cfg.selection_mode, "h11_detail": bool(h11_detail),
                                    "h12_detail": bool(h12_detail)})
        return
    run_root = OUTPUTS if art_dir == ARTIFACT_DIR else art_dir
    out_dir = resolve_safe_path(run_root / f"hybrid_3d_is_{sc}")
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = defaultdict(list)
    extraction = defaultdict(list)
    record = {"selection_mode": cfg.selection_mode, "h11_detail": bool(h11_detail or h12_detail),
              "h12_detail": bool(h12_detail), "held_views_in_extraction": 0,
              "held_view_count": len(bundle.eval_views),
              "primary_view": bundle.eval_views[0].view_name, "backbone_pruning": sess.backbone_prune_stats}
    for idx, vw in enumerate(bundle.eval_views):
        cam = _render_camera(vw)
        geom, sh_rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        res = sess.get_image_space_layer(cam, geom, sh_rgb)
        predictions = _predictions(res)
        # Evaluate the exact plan exported below, including its visibility,
        # soft gain and depth-gated knockouts. Keep H7 extraction metrics separate.
        arch_render = sess.render_view(cam, get_npr_style_preset("arch_pen_wash"),
                                       geom_buf=geom, sh_rgb_buf=sh_rgb, supersample=3)
        predictions["arch_pen_wash_ink"] = plan_ink_mask(_u8(render_plan_ink(arch_render[1])))
        distant = distance_transform_edt(~res.fg_core_mask) > 4.
        record.setdefault("foreground_audit", {})[cam.view_name] = {
            "distant_pixels": int(distant.sum()),
            "soft_ink_px_above_threshold": int(np.count_nonzero(
                distant & (res.soft_detail_ink >= sess.image_space_config.soft_detail_eval_thresh)
            )) if res.soft_detail_ink is not None else None,
            "hybrid_edge_px": int((distant & predictions["hybrid_all_layers"]).sum())}
        if reference_dir is not None:
            target = _original_png_reference(reference_dir, cam, sess.image_space_config)
            row = score_projected_edges(predictions["hybrid_all_layers"], target)
            scores["original_png_hybrid_all_layers"].append(row)
            scores["original_png_arch_pen_wash_ink"].append(score_projected_edges(
                predictions["arch_pen_wash_ink"], target))
            record.setdefault("original_png_views", {})[cam.view_name] = row
        for variant, mask in predictions.items():
            scores[variant].append(score_projected_edges(mask, vw.edge_mask, vw.edge_dt))
        for key, value in res.stats.items():
            extraction[key].append(value)
        if idx == 0:
            record["figures"], record["layered_svg"] = _primary_plates(
                sc, out_dir, art_dir, crop, cam, geom, sh_rgb, res, sess, vw.rgb, arch_render)
    record["mean_extraction"] = {key: float(np.mean(values)) for key, values in extraction.items()}
    record["held_eval"] = {}
    for variant, rows in scores.items():
        scored = [row for row in rows if row["edge_status"] != "both_empty"]
        record["held_eval"][variant] = {
            key: float(np.mean([row[key] for row in scored])) if scored else None for key in METRICS}
        record["held_eval"][variant]["scored_views"] = len(scored)

    baseline = resolve_safe_path(graded_root / "COLE_2008_PURIFIED_GRADING_SUMMARY.json")
    if baseline.is_file():
        archived = json.loads(baseline.read_text(encoding="utf-8"))["scenes"].get(sc, {})
        record["full_3d_baseline"] = archived.get("grade_ladder_held_eval", {}).get(COLE_GRADES[-1])
    if turntable:
        print(f"Held-out {sc}: {record['held_eval']}", flush=True)
        record["figures"]["turntable"], record["turntable_stability"] = _turntable(
            sc, art_dir, sess, _render_camera(bundle.eval_views[0]), bundle.train_views)
    _atomic_merge_summary_json(run_root / "HYBRID_3D_IMAGE_SPACE_SUMMARY.json", sc, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graded-root", type=Path, default=OUTPUTS)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--selection-mode", choices=SELECTION_MODES, default="h7",
                        help="H7 baseline, no_suggestive control, or H8-A competitive / verified / expressive")
    parser.add_argument("--h11-detail", action="store_true",
                        help="Use Stage H11-B multimodal detail detection, oriented tracing & calibrated ink")
    parser.add_argument("--h12-detail", action="store_true",
                        help="Use Stage H12 zero-CAD multiview 3D detail field & pure non-parametric spline backbone")
    parser.add_argument("--turntable-scenes", nargs="*", choices=SCENES, default=[])
    parser.add_argument("--reference-png-dir", type=Path, help="Score a single scene against original test PNGs")
    parser.add_argument("--turntable-only", action="store_true", help="Skip held-out scores and reference plates")
    args = parser.parse_args()
    if args.turntable_only and set(args.scenes) - set(args.turntable_scenes):
        parser.error("--turntable-only requires all selected scenes in --turntable-scenes")
    if args.reference_png_dir and len(args.scenes) != 1:
        parser.error("--reference-png-dir requires a single scene")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    art_dir = resolve_safe_path(args.artifact_dir)
    if art_dir == ARTIFACT_DIR and args.selection_mode != "h7" and not (args.h11_detail or args.h12_detail):
        art_dir = resolve_safe_path(OUTPUTS / ("hybrid_" + args.selection_mode))
    art_dir.mkdir(parents=True, exist_ok=True)
    for sc in args.scenes:
        print(f"Running {sc} on {device}", flush=True)
        _run_scene(sc, device, art_dir, sc in args.turntable_scenes, args.turntable_only,
                   args.reference_png_dir, args.graded_root, args.selection_mode, args.h11_detail, args.h12_detail)
        print(f"Saved {sc} results", flush=True)


if __name__ == "__main__":
    main()
