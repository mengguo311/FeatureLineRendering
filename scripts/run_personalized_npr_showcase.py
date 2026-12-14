#!/usr/bin/env python3
"""End-to-end Personalized Multi-Level 3D NPR Showcase Runner across 6 scenes:
  - 6-Panel Signature Multi-Style Showcase Plates (Full + 2.5x Spotlight Zoom)
  - 6-Stage Progressive Operator & Pure-Ink vs. Surface-Wash Ablation Plates
  - 1-Shot Reference Image Style Calibration & 6-Channel Layer Mixer Demo
  - Multi-View Continuous Orbital Turntable GIFs (proving zero shower-door swimming)
  - Infinite-Resolution Layered Vector SVG Exports (`C1`..`C6` groups)

NPR renders, washes, cel bands, and turntables use a frozen 3D network and
RaDe-GS surface. Optional Stage 6 refinement uses calibrated training RGB-D.
Held-out observations are read for display and evaluation after fitting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_canonical_shape_experiment import _load_cached_training_rgb_edges, _load_scene_and_base_network
from scripts.run_three_directions_experiment import _atomic_merge_summary_json, _restore_annotated_network
from vec_spline3d_universal.fragment_purifier import purify_observed_stage6, grade_observed_stage6
from vec_spline3d_universal.image_space_line_layer import ImageSpaceLineConfig
from vec_spline3d_universal.cole_line_taxonomy import resolve_artist_filter
from vec_spline3d_universal.multimodal_data import MultiModalSceneBundle, MultiModalView
from vec_spline3d_universal.npr_layered_renderer import (
    PersonalizedNPRSceneSession,
    export_layered_npr_svg,
)
from vec_spline3d_universal.npr_style_spec import (
    SIGNATURE_NPR_PRESET_ORDER,
    LevelStrokeRule,
    PersonalizedNPRStyleSpec,
    calibrate_style_from_reference_image,
    get_npr_style_preset,
)
from vec_spline3d_universal.render_eval import evaluate_network_vs_views
from vec_spline3d_universal.schema import COLE_CATEGORIES, CurveNetwork3D, resolve_safe_path
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

ALL_SCENES = ("scan24", "ficus", "scan65", "drums", "lego", "scan37", "chair", "scan40", "scan55", "scan63")
TURNTABLE_SCENES: dict[str, str] = {
    "ficus": "eastern_baimiao_ink",
    "scan24": "arch_pen_wash",
    "drums": "ligne_claire_cel",
}


def _load_canonical_or_base_network(
    sc: str,
    bundle: MultiModalSceneBundle,
    fallback_pkg_dir: Path,
    device: torch.device,
) -> CurveNetwork3D:
    canon_pkg = resolve_safe_path(PROJECT_ROOT / "outputs" / f"canonical_shapes_{sc}" / "canonical_network")
    pkg_use = canon_pkg if (canon_pkg / "curve_network.json").is_file() else fallback_pkg_dir
    evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)
    net = _restore_annotated_network(pkg_use, bundle, evaluator, device)

    # Also restore saved canonical metadata (`coaxial_families`, `planar_patches`) from JSON
    doc = json.loads((pkg_use / "curve_network.json").read_text(encoding="utf-8"))
    net.coaxial_families = list(doc.get("coaxial_families", []))
    net.planar_patches = list(doc.get("planar_patches", []))
    return net


def _fit_observed_stage6(
    sc: str,
    bundle: MultiModalSceneBundle,
    base_pkg: Path,
    training_edge_cache: Path,
    output_pkg: Path,
    device: torch.device,
    *,
    geometry: str,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    if geometry == "observed":
        if bundle.eval_views:
            raise ValueError("Load Stage 6 with training_only=True")
        # The H11 workflow only reads the training archives.
        for v in bundle.train_views:
            filename = v.view_name + ".npz"
            if not any((root / filename).is_file() for root in (
                    training_edge_cache / sc, training_edge_cache,
                    PROJECT_ROOT / "outputs" / "cache_training_rgb_edges" / sc)):
                raise FileNotFoundError(filename)
    training_rgb = _load_cached_training_rgb_edges(training_edge_cache, sc, bundle)
    train_bundle = replace(bundle, eval_views=[])
    evaluator = GPUViewFieldEvaluator(train_bundle.train_views, device=device)
    source = _restore_annotated_network(base_pkg, train_bundle, evaluator, device)
    evidence = GPUViewFieldEvaluator(training_rgb, device=device)
    if geometry == "observed":
        net, stats = purify_observed_stage6(source, train_bundle, evaluator, detail_evaluator=evidence)
        net.save_package(output_pkg.parent / "stage6_network_pre_g1", include_derived=False)
        grade_observed_stage6(net, train_bundle, evaluator, detail_evaluator=evidence)
    else:
        from vec_spline3d_universal.canonical_shape_optimizer import optimize_canonical_standard_shapes

        options = (
            {"purified_shapes": True, "pre_g1_save_dir": output_pkg.parent / "stage6_network_pre_g1"}
            if geometry == "purified"
            else ({"balanced_shapes": True} if geometry == "balanced" else {"soft_scaffold_track_partial": True})
        )
        net, stats = optimize_canonical_standard_shapes(
            source, train_bundle, evaluator, detail_evaluator=evidence, **options,
        )
    net.save_package(output_pkg, include_derived=False)
    names = ("curve_network.json", "curve_controls.npz")
    receipt = {
        "mode": geometry if geometry in ("balanced", "purified", "observed") else "track_first_partial",
        "source_package": str(base_pkg),
        "source_sha256": {name: sha256((base_pkg / name).read_bytes()).hexdigest() for name in names},
        "output_package": str(output_pkg),
        "output_sha256": {name: sha256((output_pkg / name).read_bytes()).hexdigest() for name in names},
        "training_edge_cache": str(training_edge_cache),
        "training_edge_source": "original_rgb_c2l50",
        "train_views": [view.view_name for view in train_bundle.train_views],
        "held_views": [view.view_name for view in bundle.eval_views],
        "held_views_in_fit": len(train_bundle.eval_views),
        "source_curve_count": stats["before_curves"],
        "output_curve_count": stats["after_curves"],
        "track_refinement": {k: v for k, v in stats["track_refinement"].items()
                             if k not in {"replacement_receipts", "gap_receipts", "source_partitions"}},
    }
    if geometry == "balanced":
        balanced = stats["balanced_refinement"]
        receipt["balanced_refinement"] = {
            **{k: v for k, v in balanced.items() if k not in {"structured_receipts", "retired_receipts", "ink_weights"}},
            "structured_interval_count": len(balanced["structured_receipts"]),
            "retired_interval_count": len(balanced["retired_receipts"]),
            "downweighted_curve_count": sum(weight < 1. for weight in balanced["ink_weights"].values()),
        }
    elif geometry in ("observed", "purified"):
        receipt["guide_installation"] = stats["guide_installation"]
        receipt["purification"] = stats["purification"]
    return net, receipt


def _build_equal_width_baseline_spec() -> PersonalizedNPRStyleSpec:
    """Flat equal-width pure black binary baseline (L4 categories, zero hierarchy/halo/taper)."""
    flat_rule = LevelStrokeRule(
        enabled=True,
        width_px=1.35,
        opacity=0.96,
        ink_rgb=(0.08, 0.08, 0.10),
        color_mode="fixed_ink",
        stroke_mode="solid",
        taper_in_p=0.0,
        taper_out_p=0.0,
        min_taper_frac=1.0,
        halo_width_px=0.0,
        overstroke_p=0.0,
        tremor_amp_p=0.0,
        outward_shift_frac=0.0,
    )
    rules = {cat: replace(flat_rule) for cat in COLE_CATEGORIES}
    rules["SHADING_DETAIL_LINE"] = LevelStrokeRule(enabled=False)
    return PersonalizedNPRStyleSpec(
        name="baseline_equal_width",
        title_zh="等宽二值基线",
        subtitle_en="Equal-Width Binary Baseline",
        underpaint_mode="clean_white",
        paper_rgb=(1.0, 1.0, 1.0),
        paper_grain_strength=0.0,
        light_weight_gain=0.0,
        cavity_ao_gain=0.0,
        gravity_weight_gain=0.0,
        curvature_weight_gain=0.0,
        persp_scale_exp=0.0,
        aerial_fade_strength=0.0,
        coaxial_silhouette_fade=False,
        hysteresis_gap_p=0.0,
        level_rules=rules,
    )


def _crop_and_resize_u8(img_u8: np.ndarray, crop_box: tuple[int, int, int, int] | None, pw: int, ph: int) -> np.ndarray:
    h, w, _ = img_u8.shape
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        x0 = max(0, min(w - 16, int(x0)))
        y0 = max(0, min(h - 16, int(y0)))
        x1 = max(x0 + 16, min(w, int(x1)))
        y1 = max(y0 + 16, min(h, int(y1)))
        sub = img_u8[y0:y1, x0:x1]
        interp = cv2.INTER_CUBIC if (x1 - x0) < pw else cv2.INTER_AREA
    else:
        sub = img_u8
        interp = cv2.INTER_AREA
    return cv2.resize(sub, (pw, ph), interpolation=interp)


def _compose_6panel_grid(
    out_path: Path,
    panels_u8: list[np.ndarray],
    titles: list[str],
    banner_title: str,
    pw: int = 520,
    ph: int = 520,
) -> Path:
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pad = 12
    top_h = 38
    hdr_h = 30
    cols, rows = 3, 2
    tot_w = cols * pw + (cols + 1) * pad
    tot_h = top_h + rows * (ph + hdr_h) + (rows + 1) * pad

    grid = Image.new("RGB", (tot_w, tot_h), color=(242, 244, 248))
    draw = ImageDraw.Draw(grid)
    draw.rectangle([0, 0, tot_w, top_h], fill=(24, 30, 42))
    draw.text((pad + 6, 10), banner_title, fill=(245, 247, 252))

    for idx, (pan, ttl) in enumerate(zip(panels_u8, titles)):
        c_i = idx % cols
        r_i = idx // cols
        ox = pad + c_i * (pw + pad)
        oy = top_h + pad + r_i * (ph + hdr_h + pad)
        draw.rectangle([ox - 1, oy + hdr_h - 1, ox + pw, oy + hdr_h + ph], outline=(196, 202, 212), width=1)
        grid.paste(Image.fromarray(pan), (ox, oy + hdr_h))
        draw.text((ox + 5, oy + 7), ttl, fill=(20, 24, 32))

    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
    grid.save(tmp, format="PNG")
    os.replace(tmp, dest)
    return dest


def _make_split_ref_vs_baseline(ref_u8: np.ndarray, base_u8: np.ndarray) -> np.ndarray:
    """Left 42% Held-Out Reference RGB + diagonal wipe + Right 58% Equal-Width Binary Baseline."""
    h, w, _ = base_u8.shape
    out = base_u8.copy()
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    split_x = 0.44 * w - 0.10 * (yy - 0.5 * h)
    left_m = xx < split_x
    out[left_m] = ref_u8[left_m]
    line_m = np.abs(xx - split_x) <= 1.4
    out[line_m] = np.array([220, 58, 42], dtype=np.uint8)
    return out


def _build_orbital_turntable_views(
    base_view: MultiModalView,
    train_views: list[MultiModalView],
    net: CurveNetwork3D,
    num_frames: int = 24,
    orbit_sweep_deg: float = 44.0,
) -> list[MultiModalView]:
    """Build a smooth continuous camera orbit around the 3D curve-network centroid."""
    if net.curves:
        pts_all = np.concatenate([c.evaluate(num_samples=6)[1] for c in net.curves.values()], axis=0)
        target = np.median(pts_all, axis=0)
    else:
        target = np.zeros(3, dtype=np.float64)

    ups = np.stack([-v.w2c[1, :3] for v in train_views], axis=0) if train_views else np.array([[0.0, 0.0, 1.0]])
    up_world = np.mean(ups, axis=0)
    up_world /= max(float(np.linalg.norm(up_world)), 1e-8)

    rel0 = base_view.cam_center - target
    # Orthonormal basis around `up_world`
    v_vert = np.dot(rel0, up_world) * up_world
    v_horiz = rel0 - v_vert
    r_horiz = float(np.linalg.norm(v_horiz))
    if r_horiz < 1e-4:
        ref = np.array([1.0, 0.0, 0.0]) if abs(up_world[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u1 = np.cross(up_world, ref)
        u1 /= np.linalg.norm(u1)
        r_horiz = 1.5
    else:
        u1 = v_horiz / r_horiz
    u2 = np.cross(up_world, u1)
    u2 /= max(float(np.linalg.norm(u2)), 1e-8)

    dummy_hw = np.zeros((base_view.height, base_view.width), dtype=np.float32)
    dummy_b = np.zeros((base_view.height, base_view.width), dtype=bool)
    dummy_t = np.zeros((base_view.height, base_view.width, 2), dtype=np.float32)

    views_out: list[MultiModalView] = []
    for f_i in range(num_frames):
        # Smooth sinusoidal pendulum orbit (loops seamlessly back to frame 0 with zero jump!)
        phase = 2.0 * math.pi * float(f_i) / float(num_frames)
        ang = math.radians(0.5 * orbit_sweep_deg) * math.sin(phase)
        elev_bob = 0.04 * r_horiz * math.cos(phase)
        cam_pos = target + v_vert + elev_bob * up_world + r_horiz * (math.cos(ang) * u1 + math.sin(ang) * u2)

        fwd = target - cam_pos
        fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
        right = np.cross(fwd, up_world)
        rn = float(np.linalg.norm(right))
        right = right / rn if rn > 1e-6 else u2
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ cam_pos
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w = np.linalg.inv(w2c)

        views_out.append(
            MultiModalView(
                view_name=f"orbit_{f_i:02d}",
                split="orbit",
                width=base_view.width,
                height=base_view.height,
                fx=base_view.fx,
                fy=base_view.fy,
                cx=base_view.cx,
                cy=base_view.cy,
                w2c=w2c,
                c2w=c2w,
                cam_center=cam_pos,
                alpha=dummy_hw,
                outside_hull_dt=dummy_hw,
                edge_strength=dummy_hw,
                edge_mask=dummy_b,
                edge_dt=dummy_hw,
                edge_tangent_2d=dummy_t,
                rgb=None,
            )
        )
    return views_out


def _render_turntable_gif(
    out_gif: Path,
    session: PersonalizedNPRSceneSession,
    base_view: MultiModalView,
    train_views: list[MultiModalView],
    preset_name: str,
    num_frames: int = 20,
) -> Path:
    dest = resolve_safe_path(out_gif)
    dest.parent.mkdir(parents=True, exist_ok=True)
    spec_wash = get_npr_style_preset(preset_name)
    spec_pure = spec_wash.with_pure_line_paper("paper_grain")

    orbit_views = _build_orbital_turntable_views(base_view, train_views, session.net, num_frames=num_frames)
    pil_frames: list[Image.Image] = []
    side_sz = 420
    hdr_h = 30
    pad = 8

    for f_idx, ov in enumerate(orbit_views):
        geom_b, sh_rgb = session.prepare_view_buffers(ov, bg_val=float(sum(spec_wash.paper_rgb) / 3.0))
        im_pure, _ = session.render_view(ov, spec_pure, geom_buf=geom_b, sh_rgb_buf=None, supersample=2)
        im_wash, _ = session.render_view(ov, spec_wash, geom_buf=geom_b, sh_rgb_buf=sh_rgb, supersample=2)

        u8_pure = cv2.resize((np.clip(im_pure, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), (side_sz, side_sz), interpolation=cv2.INTER_AREA)
        u8_wash = cv2.resize((np.clip(im_wash, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), (side_sz, side_sz), interpolation=cv2.INTER_AREA)

        canvas = Image.new("RGB", (2 * side_sz + 3 * pad, side_sz + hdr_h + 2 * pad), color=(238, 240, 245))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad + 4, 7), f"[{session.net.scene_name}] Pure-Line Paper ({spec_wash.subtitle_en}) | Frame {f_idx + 1}/{num_frames}", fill=(24, 28, 36))
        draw.text((2 * pad + side_sz + 4, 7), f"Surface-Coupled NPR (3D Arc-Length Locked, Zero Swim)", fill=(24, 28, 36))
        canvas.paste(Image.fromarray(u8_pure), (pad, hdr_h + pad))
        canvas.paste(Image.fromarray(u8_wash), (2 * pad + side_sz, hdr_h + pad))
        pil_frames.append(canvas.quantize(colors=192, method=Image.Quantize.MEDIANCUT))

    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}.gif")
    pil_frames[0].save(
        tmp,
        save_all=True,
        append_images=pil_frames[1:],
        duration=95,
        loop=0,
        optimize=False,
    )
    os.replace(tmp, dest)
    return dest


def _create_synthetic_reference_exemplar(kind: str, size: int = 360) -> np.ndarray:
    """Create deterministic 2D style exemplar drawings for 1-shot calibration demo."""
    if kind == "bold_sepia_reed":
        canvas = np.full((size, size, 3), (244, 234, 212), dtype=np.uint8)
        ink = (54, 30, 18)
        cv2.circle(canvas, (180, 180), 118, ink, thickness=7, lineType=cv2.LINE_AA)
        cv2.ellipse(canvas, (180, 195), (95, 42), 0, 10, 170, ink, thickness=4, lineType=cv2.LINE_AA)
        for y in (125, 155, 225, 255):
            cv2.line(canvas, (72, y), (288, y), (78, 46, 28), thickness=2, lineType=cv2.LINE_AA)
        return canvas
    # Fine cool-indigo botanical pen exemplar with dense stipple/hatching
    canvas = np.full((size, size, 3), (247, 249, 252), dtype=np.uint8)
    ink = (22, 38, 76)
    cv2.rectangle(canvas, (55, 55), (305, 305), ink, thickness=3, lineType=cv2.LINE_AA)
    for k in range(75, 295, 16):
        cv2.line(canvas, (65, k), (295, k), (36, 58, 104), thickness=1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (k, 65), (k, 295), (36, 58, 104), thickness=1, lineType=cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Personalized Multi-Level 3D NPR Showcase.")
    parser.add_argument("--scenes", nargs="+", default=list(ALL_SCENES), choices=list(ALL_SCENES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-turntable", action="store_true")
    parser.add_argument("--geometry", choices=("observed", "canonical", "track-first-partial", "balanced", "purified"), default="observed",
                        help="Use training-only H11 observations by default, or select a legacy geometry mode.")
    parser.add_argument("--training-edge-cache", type=Path,
                        help="Per-camera original RGB C2L50 archives, optionally grouped by scene.")
    parser.add_argument("--artifact-dir", type=Path, help="Directory for showcase figures.")
    parser.add_argument("--evaluate-geometry", action="store_true", help="Evaluate the frozen geometry on the held L5 views.")
    args = parser.parse_args()
    h11 = args.geometry == "observed"
    if h11 and args.evaluate_geometry:
        parser.error("The observation-only showcase uses training views. Use the frozen audit for scoring.")
    observed_stage6 = args.geometry != "canonical"
    if observed_stage6 and not h11 and args.training_edge_cache is None:
        parser.error(f"--geometry {args.geometry} requires --training-edge-cache")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    output_root = PROJECT_ROOT / "outputs"
    if h11:
        output_root = resolve_safe_path(output_root / "h11_audit" / "phase_a" / "showcase", [PROJECT_ROOT])
    artifact_root = output_root / "figures"
    stage_suffix, title_geometry = {
        "observed": ("_stage6_observed", "Observation-only Stage 6"),
        "canonical": ("", "Personalized NPR"),
        "track-first-partial": ("_stage6_local", "Local Stage 6 Geometry"),
        "balanced": ("_stage6_balanced", "Balanced Stage 6 Geometry"),
        "purified": ("_stage6_purified", "Purified Stage 6 Geometry"),
    }[args.geometry]
    if stage_suffix:
        artifact_root /= "npr" + stage_suffix
    art_dir = resolve_safe_path(args.artifact_dir or artifact_root)
    if h11:
        art_dir = resolve_safe_path(art_dir, [output_root])
    art_dir.mkdir(parents=True, exist_ok=True)
    variant = "personalized_npr" + stage_suffix
    summary_json = resolve_safe_path(output_root / f"{variant.upper()}_SUMMARY.json")

    for sc in args.scenes:
        t0 = time.time()
        print(f"\n=== [Personalized NPR Showcase | {sc}] Loading network & RaDe-GS surface on {device} ===", flush=True)
        out_dir = resolve_safe_path(output_root / f"{variant}_{sc}")
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle, base_pkg, crop_box = _load_scene_and_base_network(sc, device, training_only=h11)
        if h11:
            crop_box = None
        assert bundle.surface_ply_path is not None
        geometry = None
        if observed_stage6:
            cache = args.training_edge_cache
            if cache is None:
                archive = PROJECT_ROOT / "outputs" / "PERSONALIZED_NPR_STAGE6_PURIFIED_SUMMARY.json"
                cache = resolve_safe_path(json.loads(archive.read_text())["scenes"][sc]["geometry"]["training_edge_cache"])
            net, geometry = _fit_observed_stage6(sc, bundle, base_pkg, cache,
                                                 out_dir / "stage6_network", device, geometry=args.geometry)
            track = geometry["track_refinement"]
            print(f"  [{sc}] Stage 6: {track['accepted_replacements']} replacements, {track['accepted_gaps']} gaps joined",
                  flush=True)
            if args.geometry == "balanced":
                balanced = geometry["balanced_refinement"]
                print(f"  [{sc}] Balanced: {balanced['structured_interval_count']} structured, "
                      f"{balanced['retired_interval_count']} retired, {balanced['downweighted_curve_count']} ink fades",
                      flush=True)
            elif args.geometry == "purified":
                gi = geometry["guide_installation"]
                pu = geometry["purification"]
                print(
                    f"  [{sc}] Purified: guides={gi['installed_guides']} (deformed={gi['observation_deformed_guides']}), "
                    f"curves {pu['before_curves']} -> {pu['after_curves']} (-{pu['net_reduction_pct']:.1f}% | "
                    f"contra={pu['retired_contradiction_or_phantom']}, patch={pu['retired_surface_patch_clutter']}, "
                    f"dup={pu['retired_band_duplicates']}, trim={pu['trimmed_partial_overlaps']}, fuse={pu['fused_collinear_pairs']})",
                    flush=True,
                )
        else:
            net = _load_canonical_or_base_network(sc, bundle, base_pkg, device)

        t_sess0 = time.time()
        session = PersonalizedNPRSceneSession(
            net=net,
            surface_ply_path=bundle.surface_ply_path,
            train_views_for_orientation=bundle.train_views,
            device=device,
            enable_sh_underpainting=True,
            hybrid_image_space=h11,
            image_space_config=ImageSpaceLineConfig.h11() if h11 else None,
        )
        sess_init_s = round(time.time() - t_sess0, 3)

        n_closed = sum(1 for ch in session.chains if ch.is_closed_loop)
        n_merged = sum(1 for ch in session.chains if len(ch.curve_ids) >= 2)
        print(
            f"  [{sc}] Curves={len(net.curves)} -> Chains={len(session.chains)} "
            f"(Merged={n_merged}, ClosedLoops={n_closed}) in {sess_init_s:.2f}s",
            flush=True,
        )

        l5 = None
        if args.evaluate_geometry:
            categories, salience = resolve_artist_filter(preset="L5_full_detail")
            l5 = evaluate_network_vs_views(
                net, bundle.eval_views, bundle.train_views, bundle.median_pixel_scale,
                surface_ply_path=bundle.surface_ply_path, device=device, horizon_renderer=session.hr,
                allowed_cole_categories=categories, min_cole_salience=salience, include_per_view=True,
            )
            print(f"  [{sc}] Held L5 F1: {l5['f1_2_5px_pct']:.3f}%", flush=True)

        # Use the first training camera for observation-only previews.
        vw: MultiModalView = bundle.train_views[0] if h11 else bundle.eval_views[0]
        geom_buf, sh_rgb = session.prepare_view_buffers(vw, bg_val=0.97)

        # Reference RGB strictly for Panel [1] split visual comparison
        if vw.rgb is not None:
            ref_u8 = (np.clip(vw.rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        else:
            ref_u8 = (np.clip(sh_rgb if sh_rgb is not None else np.ones((vw.height, vw.width, 3)), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

        # 1) Render Equal-Width Baseline + All 5 Signature Styles
        base_spec = _build_equal_width_baseline_spec()
        base_f32, _ = session.render_view(vw, base_spec, geom_buf=geom_buf, sh_rgb_buf=None, supersample=3)
        base_u8 = (base_f32 * 255.0 + 0.5).astype(np.uint8)
        split_u8 = _make_split_ref_vs_baseline(ref_u8, base_u8)

        style_renders_u8: dict[str, np.ndarray] = {}
        preset_metrics: dict[str, Any] = {}
        svg_exports: dict[str, str] = {}

        for p_name in SIGNATURE_NPR_PRESET_ORDER:
            spec = get_npr_style_preset(p_name)
            t_r0 = time.time()
            img_f32, plan = session.render_view(vw, spec, geom_buf=geom_buf, sh_rgb_buf=sh_rgb, supersample=3)
            render_ms = round((time.time() - t_r0) * 1000.0, 1)
            u8 = (img_f32 * 255.0 + 0.5).astype(np.uint8)
            style_renders_u8[p_name] = u8

            # Save individual high-res style render
            cv2.imwrite(str(out_dir / f"{sc}_{vw.view_name}_{p_name}.png"), cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))

            n_ribs = sum(len(v) for v in plan.ribbons_by_category.values())
            preset_metrics[p_name] = {
                "render_ms": render_ms,
                "visible_ribbons": int(n_ribs),
                "stipple_dots": int(len(plan.stipple_dots)),
                "glint_ribbons": int(len(plan.glint_ribbons)),
                "xray_ribbons": int(len(plan.xray_ribbons)),
            }
            print(
                f"  [{sc} | {p_name:28s}] {render_ms:6.1f} ms | ribbons={n_ribs:4d} "
                f"stipples={len(plan.stipple_dots):4d} glints={len(plan.glint_ribbons):3d} xray={len(plan.xray_ribbons):3d}",
                flush=True,
            )

            if p_name in ("arch_pen_wash", "scientific_stipple_engraving", "technical_cad_xray"):
                svg_p = export_layered_npr_svg(out_dir / f"{sc}_{vw.view_name}_{p_name}.svg", plan, spec)
                svg_exports[p_name] = str(svg_p)
                preset_metrics[p_name]["svg_kb"] = round(svg_p.stat().st_size / 1024.0, 1)

        # Compose 6-Panel Multi-Style Showcase Plates (Full + Spotlight Zoom)
        pw, ph = 520, 520
        has_canonical_roles = args.geometry in ("canonical", "purified")
        titles_6 = [
            f"[1] Held-Out RGB / Flat Baseline ({vw.view_name})",
            "[2] Arch Pen & Wash (Overstroke + C2 Halo)",
            "[3] Eastern Baimiao Ink (Calligraphy + Dry-Brush)",
            "[4] Ligne Claire & 3-Band Cel (+ C6 White Glint)",
            "[5] Scientific Copperplate (+ C6 3D Stippling)",
            "[6] Technical ISO Blueprint (+ X-Ray Canonical)" if has_canonical_roles else "[6] Technical ISO Blueprint",
        ]
        raw_6 = [split_u8] + [style_renders_u8[k] for k in SIGNATURE_NPR_PRESET_ORDER]

        full_panels = [_crop_and_resize_u8(im, None, pw, ph) for im in raw_6]
        p_styles_full = _compose_6panel_grid(
            out_dir / f"npr_{sc}_styles_full.png",
            full_panels,
            titles_6,
            f"{sc} - {title_geometry} "
            f"({len(net.curves)} 3D Primitives, {len(session.chains)} Stroke Chains)",
            pw=pw,
            ph=ph,
        )
        shutil.copy2(p_styles_full, art_dir / f"npr_{sc}_styles_full.png")

        zoom_panels = [_crop_and_resize_u8(im, crop_box, pw, ph) for im in raw_6]
        p_styles_zoom = _compose_6panel_grid(
            out_dir / f"npr_{sc}_styles_zoom.png",
            zoom_panels,
            titles_6,
            f"2.5x Spotlight Detail - {sc} (Per-Level Width, C2 Occlusion Halo, C3 Overstroke, C5 Self-Color, C6 Stipple/Glint)",
            pw=pw,
            ph=ph,
        )
        shutil.copy2(p_styles_zoom, art_dir / f"npr_{sc}_styles_zoom.png")

        # 2) Progressive 6-Stage Physical Operator & Pure-Line vs. Surface-Wash Ablation Plate
        base_arch = get_npr_style_preset("arch_pen_wash")
        # Stage 2: Hierarchy + Self-Color on Pure Paper (no halo, no overstroke, no C6, no wash)
        s2_spec = base_arch.with_pure_line_paper("paper_grain").with_layer_mixer(
            {
                "EXTERIOR_SILHOUETTE": {"halo_px": 0.0, "outward_shift_frac": 0.0, "tremor_amp_p": 0.0},
                "OCCLUDING_CONTOUR": {"halo_px": 0.0, "tremor_amp_p": 0.0},
                "SHARP_CREASE": {"overstroke_p": 0.0, "tremor_amp_p": 0.0},
                "RIDGE_VALLEY_SUGGESTIVE": {"stroke_mode": "solid", "dry_brush_strength": 0.0},
            },
            role_overrides={
                "CANONICAL_RECTANGLE_EDGE": {"overstroke_p": 0.0, "tremor_amp_p": 0.0},
                "CANONICAL_WINDOW_MUNTIN": {"overstroke_p": 0.0, "tremor_amp_p": 0.0},
            },
            hysteresis_gap_p=0.0,
        )
        # Stage 3: + C2 Depth-Gated Occlusion Halo & C1 Outward Shift
        s3_spec = s2_spec.with_layer_mixer(
            {
                "EXTERIOR_SILHOUETTE": {"halo_px": 1.8, "outward_shift_frac": 0.35},
                "OCCLUDING_CONTOUR": {"halo_px": 2.4},
            }
        )
        # Stage 4: + C3 Corner Overstrokes, C4 Dry-Brush & 1D Hysteresis Visibility
        s4_spec = base_arch.with_pure_line_paper("paper_grain")
        # Stage 5: + C6 3D-Locked Stippling on Pure Paper
        s5_spec = get_npr_style_preset("scientific_stipple_engraving")
        s6_spec = base_arch

        ab_imgs = [base_u8]
        for sp_ab in (s2_spec, s3_spec, s4_spec, s5_spec, s6_spec):
            im_ab, _ = session.render_view(vw, sp_ab, geom_buf=geom_buf, sh_rgb_buf=sh_rgb, supersample=3)
            ab_imgs.append((im_ab * 255.0 + 0.5).astype(np.uint8))

        ab_titles = [
            "[1] Equal-Width Binary Baseline (Flat)",
            "[2] + C1-C5 Width Hierarchy & C5 Self-Color",
            "[3] + C2 Depth-Gated Halo & C1 Outward Shift",
            "[4] + C3 Overstrokes, C4 Dry-Brush & Hysteresis",
            "[5] + C6 3D-Locked Stippling (Pure Paper Mode)",
            f"[6] + RaDe-GS 3D Surface Wash ({s6_spec.subtitle_en})",
        ]
        ab_panels = [_crop_and_resize_u8(im, crop_box, pw, ph) for im in ab_imgs]
        p_ablation = _compose_6panel_grid(
            out_dir / f"npr_{sc}_ablation.png",
            ab_panels,
            ab_titles,
            f"Progressive Multi-Level Stroke Physics & Pure-Ink vs. Surface-Wash Ablation - {sc} ({vw.view_name})",
            pw=pw,
            ph=ph,
        )
        shutil.copy2(p_ablation, art_dir / f"npr_{sc}_ablation.png")

        # 3) Optional 1-Shot Style Calibration & 6-Channel Mixer Demo on scan24 & ficus
        calib_fig_str = None
        if not h11 and sc in ("scan24", "ficus"):
            ex_sepia = _create_synthetic_reference_exemplar("bold_sepia_reed")
            ex_indigo = _create_synthetic_reference_exemplar("fine_indigo_grid")
            cal_sepia, diag_sepia = calibrate_style_from_reference_image(
                ex_sepia, base_preset="eastern_baimiao_ink", style_name="reed_sepia_calibrated"
            )
            cal_indigo, diag_indigo = calibrate_style_from_reference_image(
                ex_indigo, base_preset="scientific_stipple_engraving", style_name="indigo_etch_calibrated"
            )
            cal_sepia.save_json(out_dir / f"{sc}_calibrated_reed_sepia.json")
            cal_indigo.save_json(out_dir / f"{sc}_calibrated_indigo_etch.json")

            # Custom 6-channel + role-override artist mix
            custom_mix = get_npr_style_preset("arch_pen_wash").with_layer_mixer(
                {
                    "EXTERIOR_SILHOUETTE": {"width_scale": 1.25, "ink_rgb": [0.08, 0.14, 0.24]},
                    "MATERIAL_ALBEDO_EDGE": {"width_scale": 0.85},
                },
                role_overrides={
                    "CANONICAL_COAXIAL_ARC": {"ink_rgb": [0.68, 0.24, 0.14], "width_px": 1.35, "stroke_mode": "dry_brush", "dry_brush_strength": 0.50},
                    "CANONICAL_WINDOW_MUNTIN": {"ink_rgb": [0.16, 0.36, 0.58], "width_px": 0.65},
                },
            )
            im_sepia, _ = session.render_view(vw, cal_sepia, geom_buf=geom_buf, sh_rgb_buf=sh_rgb, supersample=3)
            im_indigo, _ = session.render_view(vw, cal_indigo, geom_buf=geom_buf, sh_rgb_buf=sh_rgb, supersample=3)
            im_mix, _ = session.render_view(vw, custom_mix, geom_buf=geom_buf, sh_rgb_buf=sh_rgb, supersample=3)

            cal_panels = [
                cv2.resize(ex_sepia, (pw, ph), interpolation=cv2.INTER_AREA),
                _crop_and_resize_u8((im_sepia * 255.0 + 0.5).astype(np.uint8), crop_box, pw, ph),
                cv2.resize(ex_indigo, (pw, ph), interpolation=cv2.INTER_AREA),
                _crop_and_resize_u8((im_indigo * 255.0 + 0.5).astype(np.uint8), crop_box, pw, ph),
                _crop_and_resize_u8(style_renders_u8["arch_pen_wash"], crop_box, pw, ph),
                _crop_and_resize_u8((im_mix * 255.0 + 0.5).astype(np.uint8), crop_box, pw, ph),
            ]
            cal_titles = [
                f"[1] Exemplar A: Bold Reed-Sepia (w90={diag_sepia['width_quantiles_px']['p90']:.1f}px)",
                "[2] 1-Shot Calibrated Render from Exemplar A",
                f"[3] Exemplar B: Fine Indigo Etch (cov={100*diag_indigo['stroke_coverage']:.1f}%)",
                "[4] 1-Shot Calibrated Render from Exemplar B",
                "[5] Default Arch Pen & Wash Preset",
                "[6] Custom 6-Ch Mixer + Canonical Role Override" if has_canonical_roles else "[6] Custom 6-Ch Mixer",
            ]
            p_calib = _compose_6panel_grid(
                out_dir / f"npr_{sc}_personalization_demo.png",
                cal_panels,
                cal_titles,
                f"1-Shot Style Calibration & 6-Channel Role Mixer - {sc}",
                pw=pw,
                ph=ph,
            )
            shutil.copy2(p_calib, art_dir / f"npr_{sc}_personalization_demo.png")
            calib_fig_str = str(p_calib)

        # 4) Smooth Multi-View Orbital Turntable GIF (Temporal Coherence Proof)
        gif_str = None
        if h11 or sc in TURNTABLE_SCENES:
            preset_tt = "arch_pen_wash" if h11 else TURNTABLE_SCENES[sc]
            cand_gif = out_dir / f"npr_turntable_{sc}_{preset_tt}.gif"
            if not args.skip_turntable:
                t_g0 = time.time()
                p_gif = _render_turntable_gif(
                    cand_gif,
                    session=session,
                    base_view=vw,
                    train_views=bundle.train_views,
                    preset_name=preset_tt,
                    num_frames=20,
                )
                shutil.copy2(p_gif, art_dir / f"npr_turntable_{sc}_{preset_tt}.gif")
                gif_str = str(p_gif)
                print(f"  [{sc}] Rendered 20-frame orbital turntable GIF in {time.time() - t_g0:.1f}s -> {p_gif.name}", flush=True)
            elif cand_gif.is_file():
                gif_str = str(cand_gif)

        rec = {
            "primary_view": vw.view_name,
            "num_curves": int(len(net.curves)),
            "num_chains": int(len(session.chains)),
            "merged_multi_curve_chains": int(n_merged),
            "closed_loop_chains": int(n_closed),
            "session_precompute_seconds": sess_init_s,
            "total_wall_seconds": round(time.time() - t0, 2),
            "presets": preset_metrics,
            "svg_exports": svg_exports,
            "figures": {
                "styles_full": str(p_styles_full),
                "styles_zoom": str(p_styles_zoom),
                "ablation": str(p_ablation),
                "personalization_demo": calib_fig_str,
                "turntable_gif": gif_str,
            },
        }
        if geometry is not None:
            rec["geometry"] = geometry
        if l5 is not None:
            rec["geometry_eval_l5"] = l5
        _atomic_merge_summary_json(summary_json, sc, rec)
        print(f"[Personalized NPR | {sc}] Done in {rec['total_wall_seconds']:.1f}s -> {summary_json}", flush=True)


if __name__ == "__main__":
    main()
