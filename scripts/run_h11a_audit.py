"""H11-A paired ablation using the archived scene manifest and training cameras.

Requires system librsvg and resvg-py for independent SVG scoring. With a
project-local installation, add outputs/h11_audit/phase_a/deps to PYTHONPATH.
Run --phase all, then --phase freeze and --phase held for the H10 comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h8_independent_eval_matrix as metrics
from scripts.run_hybrid_3d_image_space_experiment import _render_camera, _u8, _predictions
from scripts.run_h9_audit import on_white
from vec_spline3d_universal.image_space_line_layer import ImageSpaceLineConfig
from vec_spline3d_universal.npr_layered_renderer import (
    PersonalizedNPRSceneSession, render_plan_ink, plan_ink_mask, export_layered_npr_svg,
)
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.render_eval import score_projected_edges

from scripts.run_canonical_shape_experiment import _load_cached_training_rgb_edges, _load_scene_and_base_network
from scripts.run_three_directions_experiment import _restore_annotated_network
from vec_spline3d_universal.fragment_purifier import purify_observed_stage6, grade_observed_stage6
from vec_spline3d_universal.schema import CurveNetwork3D, resolve_safe_path, _atomic_output
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

BASE = ROOT / "outputs"
OUT = resolve_safe_path(BASE / "h11_audit" / "phase_a", [ROOT])
ARCHIVE = json.loads((BASE / "PERSONALIZED_NPR_STAGE6_PURIFIED_SUMMARY.json").read_text())["scenes"]


def save_json(path, data):
    with _atomic_output(resolve_safe_path(path, [OUT])) as f:
        f.write(json.dumps(data, indent=2, allow_nan=False).encode())


def training_data(scene, device):
    bundle, package, _ = _load_scene_and_base_network(scene, device, training_only=True)
    if bundle.eval_views or any(v.split != "train" for v in bundle.train_views):
        raise ValueError("Unexpected evaluation camera")
    cache = resolve_safe_path(ARCHIVE[scene]["geometry"]["training_edge_cache"])
    for v in bundle.train_views:
        if not any((root / scene / (v.view_name + ".npz")).is_file()
                   for root in (cache, BASE / "cache_training_rgb_edges")):
            raise FileNotFoundError(v.view_name)
    return bundle, package, _load_cached_training_rgb_edges(cache, scene, bundle)


def fit(scene, device, dest):
    bundle, package, rgb = training_data(scene, device)
    ev = GPUViewFieldEvaluator(bundle.train_views, device=device)
    detail = GPUViewFieldEvaluator(rgb, device=device)
    source = _restore_annotated_network(package, bundle, ev, device)
    print(scene, "source", len(source.curves), flush=True)
    stage, stats = purify_observed_stage6(source, bundle, ev, detail_evaluator=detail)
    stage.save_package(dest / "stage6", include_derived=False)
    print(scene, stats["purification"], flush=True)
    graded = grade_observed_stage6(CurveNetwork3D.load_package(dest / "stage6"), bundle, ev,
                                   detail_evaluator=detail)
    graded.save_package(dest / "cole", include_derived=False)
    save_json(dest / "fit.json", dict(curves=len(graded.curves), **stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit", "render", "all", "freeze", "held", "summary"), default="all",
                        help="all runs training only. Run freeze then held to compare with archived H10.")
    parser.add_argument("--scenes", nargs="+", choices=list(ARCHIVE), default=list(ARCHIVE))
    parser.add_argument("--device")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "freeze":
        save_json(OUT / "freeze.json", frozen_config())
        return
    if args.phase == "summary":
        summarize(args.scenes, held=True)
        return
    if not args.device:
        jobs = [subprocess.Popen([sys.executable, __file__, "--device", f"cuda:{i}", "--phase", args.phase,
                                  "--scenes", *subset]) for i in range(2) if (subset := args.scenes[i::2])]
        if any([job.wait() for job in jobs]):
            raise RuntimeError("Incomplete scene audit")
        if args.phase != "fit" and set(args.scenes) == set(ARCHIVE):
            summarize(args.scenes, held=args.phase == "held")
        return
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    for scene in args.scenes:
        if not scene or Path(scene).name != scene or scene in (".", ".."):
            raise ValueError("Invalid scene key")
        dest = resolve_safe_path(OUT / scene, [OUT])
        dest.mkdir(exist_ok=True)
        print(scene, device, time.ctime(), flush=True)
        if args.phase == "held":
            compare_frozen(scene, device, dest)
        if args.phase in ("fit", "all"):
            fit(scene, device, dest)
        if args.phase in ("render", "all"):
            render(scene, device, dest)
        torch.cuda.empty_cache()


STYLE = get_npr_style_preset("arch_pen_wash")
CONFIGS = {
    "A0": ImageSpaceLineConfig(selection_mode="h7", promote_architectural_frames=True),
    "A1": ImageSpaceLineConfig(selection_mode="h7", promote_architectural_frames=False),
    "Control": ImageSpaceLineConfig(selection_mode="h7", promote_architectural_frames=False, soft_detail_gain=1.5),
    "A4": replace(ImageSpaceLineConfig.h11(), multimodal_detail=False),
}


def save_image(path, image):
    path = resolve_safe_path(path, [OUT])
    path.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_output(path) as f:
        Image.fromarray(image).save(f, format="PNG")


def plates(scene, view, photo, images):
    prefix = OUT / "plates" / (scene + "_h11a_")
    panels = ["A0", "A1", "A4", "SVG"]
    labels = ["A0   H10 Arch", "A1   No CAD", "H11-A   Arch", "H11-A   SVG / resvg"]
    # Choose one shared crop by local visible-detail disagreement.
    a, b = (plan_ink_mask(images[k + "_detail"]) for k in ("A0", "A4"))
    side = min(a.shape)//3
    energy = cv2.boxFilter((a ^ b).astype(np.float32), -1, (side, side), borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(energy.argmax(), a.shape)
    x, y = max(0, min(x-side//2, a.shape[1]-side)), max(0, min(y-side//2, a.shape[0]-side))

    def row(name, tiles, titles):
        w, h = tiles[0].shape[1], tiles[0].shape[0]
        canvas = Image.new("RGB", ((w+10)*len(tiles)+10, h+84), "#172838")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
        draw.text((16, 8), f"{scene}     /     Training view {view}     /     Arch ink on white", "#93d5ce", font)
        for i, (im, title) in enumerate(zip(tiles, titles)):
            left = 10+i*(w+10)
            draw.text((left+4, 40), title, "white", font)
            canvas.paste(Image.fromarray(im), (left, 74))
        save_image(Path(str(prefix)+name+".png"), np.asarray(canvas))

    tiles = [images[k] for k in panels]
    row("full", tiles, labels)
    row("zoom", [cv2.resize(im[y:y+side, x:x+side], (side*3, side*3),
                            interpolation=cv2.INTER_LANCZOS4) for im in tiles], labels)
    row("detail", [photo, images["A0_detail"], images["A4_detail"]],
        ["Original training RGB", "H10   Isolated detail", "H11-A   Isolated detail"])


def session(scene, dest, ply, train, device, tag):
    package = BASE / f"cole_2008_graded_{scene}" / "graded_network" if tag == "A0" else dest / "cole"
    return PersonalizedNPRSceneSession(CurveNetwork3D.load_package(package), ply, train, device,
                                       hybrid_image_space=True, image_space_config=CONFIGS[tag])


def frame(sess, cam):
    torch.cuda.synchronize(sess.device)
    start = time.perf_counter()
    geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
    image, plan = sess.render_view(cam, STYLE, geom_buf=geom, sh_rgb_buf=rgb, supersample=3)
    torch.cuda.synchronize(sess.device)
    ms = 1000*(time.perf_counter()-start)
    res = sess.get_image_space_layer(cam, geom, rgb)
    return ms, res, image, plan


def parity(dest, plan, mask, images, idx):
    path = dest / f"arch_{idx}.svg"
    export_layered_npr_svg(path, plan, STYLE, allowed_root=OUT)
    root = ET.parse(path).getroot()
    paths = root.findall(".//{*}path")
    asset = on_white(path)
    if not idx:
        images["SVG"] = asset
        save_image(dest / "resvg.png", asset)
    return dict(**metrics.agreement(mask, plan_ink_mask(asset)), paths=len(paths),
                hidden=sum(p.get("data-rasterized") == "0" for p in paths),
                images=len(root.findall(".//{*}image")))


def measure(dest, tag, idx, outputs, target, images):
    ms, res, image, plan = outputs
    ink = _u8(render_plan_ink(plan))
    mask = plan_ink_mask(ink)
    isolated = replace(plan, ribbons_by_category={}, halo_ribbons=[], glint_ribbons=[], xray_ribbons=[],
                       stipple_dots=[])
    detail = _u8(render_plan_ink(isolated))
    visible = plan_ink_mask(detail)
    if idx == 0:
        images[tag], images[tag+"_detail"] = ink, detail
        for suffix, data in (("wash", _u8(image)), ("ink", ink), ("detail", detail)):
            save_image(dest / f"{tag}_{suffix}.png", data)
    chains = [r for r in plan.soft_detail_ribbons if not r.is_closed]
    detected = res.soft_detail_ink >= res.stats["soft_detail_eval_thresh"] * CONFIGS[tag].soft_detail_gain
    row = dict(online_ms=ms, canny=score_projected_edges(mask, target),
               open=len(chains), tiny=sum(len(r.uv) <= 5 for r in chains),
               loops=len(plan.soft_detail_ribbons)-len(chains),
               waterfall=dict(raw=res.stats["raw_detail_px"], foreground=res.stats["foreground_detail_px"],
                              after_backbone=int(detected.sum()), visible_arch=int((detected & mask).sum()),
                              visible_detail=int((detected & visible).sum()), total_detail=int(visible.sum())))
    if tag == "A4":
        row["parity"] = parity(dest, plan, mask, images, idx)
    return row


def aggregate(rows):
    tiny, opened = [sum(r[k] for r in rows) for k in ("tiny", "open")]
    result = dict(tiny=tiny, open=opened, tiny_fraction=tiny/max(1, opened),
                  loops=sum(r["loops"] for r in rows),
                  median_ms=float(np.median([r["online_ms"] for r in rows])),
                  waterfall={k: sum(r["waterfall"][k] for r in rows) for k in rows[0]["waterfall"]},
                  canny={k: float(np.mean([r["canny"][k+"_2_5px_pct"] for r in rows]))
                         for k in ("precision", "recall", "f1")})
    if "parity" in rows[0]:
        result["parity"] = {k: float(np.mean([r["parity"][k] for r in rows])) for k in ("f1", "exact_iou")}
        result["parity"].update({k: sum(r["parity"][k] for r in rows) for k in ("images", "hidden")})
    return result


def render(scene, device, dest):
    bundle, _, photos = training_data(scene, device)
    train = bundle.train_views
    indices = np.linspace(0, len(train)-1, 3, dtype=int)
    cameras = [_render_camera(train[i]) for i in indices]
    targets = [metrics.independent_canny(photos[i].rgb) for i in indices]
    result = {"views": {}, "train_names": [cam.view_name for cam in cameras]}
    images = {}
    sess = None
    for tag in CONFIGS:
        if tag in ("A0", "A1"):
            del sess
            sess = session(scene, dest, bundle.surface_ply_path, train, device, tag)
        else:
            sess.image_space_config = CONFIGS[tag]
        if tag in ("A0", "A4"):
            frame(sess, cameras[0])
        rows = []
        for i, cam in enumerate(cameras):
            rows.append(measure(dest, tag, i, frame(sess, cam), targets[i], images))
            print(scene, tag, cam.view_name, rows[-1], flush=True)
        result["views"][tag] = rows
        result[tag] = aggregate(rows)
    result["tiny_reduction_pct"] = 100*(1-result["A4"]["tiny_fraction"]/max(1e-10, result["A0"]["tiny_fraction"]))
    result["runtime_ratio"] = result["A4"]["median_ms"]/result["A0"]["median_ms"]
    plates(scene, cameras[0].view_name, _u8(photos[indices[0]].rgb), images)
    save_json(dest / "training.json", result)


def digest(path):
    return hashlib.sha256(resolve_safe_path(path, [ROOT]).read_bytes()).hexdigest()


def frozen_config():
    files = sorted((ROOT / "vec_spline3d_universal").glob("*.py"))
    return dict(configs={k: asdict(v) for k, v in CONFIGS.items()}, style=STYLE.to_dict(),
                source_sha256={p.name: digest(p) for p in files}, supersample=3,
                threshold=.24, calibration="Training observations only, no held-out tuning")


def check_freeze():
    path = OUT / "freeze.json"
    if json.loads(path.read_text()) != json.loads(json.dumps(frozen_config())):
        raise ValueError("Source or configuration changed after freeze")
    return digest(path)


def compare_frozen(scene, device, dest):
    """Score the H10 camera list only after sealing the training-only network."""
    freeze = check_freeze()
    fit_stats = json.loads((dest / "fit.json").read_text())
    if fit_stats["eval_camera_count"] or fit_stats["guide_installation"]["installed_guides"]:
        raise ValueError("Expected observation-only training geometry")
    files = [dest / "cole" / k for k in ("curve_network.json", "curve_controls.npz")]
    files.extend([dest / "training.json", dest / "fit.json"])
    hashes = {p.name: digest(p) for p in files}
    save_json(dest / "freeze.json", dict(configuration=freeze, files=hashes))
    old = json.loads((BASE / "HYBRID_3D_IMAGE_SPACE_SUMMARY.json").read_text())["scenes"][scene]
    ply, train, poses = metrics.calibration(scene)
    names = list(old["foreground_audit"])
    lookup = {c.view_name: c for c in poses}
    if len(names) != old["held_view_count"] or set(names).intersection(fit_stats["train_views"]):
        raise ValueError("Split mismatch")
    if [v.view_name for v in train] != fit_stats["train_views"]:
        bundle, _, _ = _load_scene_and_base_network(scene, device, training_only=True)
        train = bundle.train_views
    if [v.view_name for v in train] != fit_stats["train_views"] or any(v.split != "train" for v in train):
        raise ValueError("Training camera mismatch")
    sess = session(scene, dest, ply, train, device, "A1")
    rows = {}
    for name in names:
        cam = lookup[name]
        if cam.split != "test":
            raise ValueError("Unexpected comparison split")
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        predictions = {}
        for tag in ("A1", "Control", "A4"):
            sess.image_space_config = CONFIGS[tag]
            _, plan = sess.render_view(cam, STYLE, geom_buf=geom, sh_rgb_buf=rgb, supersample=3)
            res = sess.get_image_space_layer(cam, geom, rgb)
            predictions[tag] = dict(arch_pen_wash_ink=plan_ink_mask(_u8(render_plan_ink(plan))),
                                    hybrid_all_layers=_predictions(res)["hybrid_all_layers"])
        target = metrics.cached(scene, name)
        rows[name] = {tag: {k: score_projected_edges(m, target)["f1_2_5px_pct"] for k, m in pred.items()}
                      for tag, pred in predictions.items()}
        print(scene, "comparison completed", name, flush=True)
    if check_freeze() != freeze or hashes != {p.name: digest(p) for p in files}:
        raise RuntimeError("Frozen inputs changed during scoring")
    keys = ("arch_pen_wash_ink", "hybrid_all_layers")
    means = {"A0": {k: old["held_eval"][k]["f1_2_5px_pct"] for k in keys}}
    for tag in ("A1", "Control", "A4"):
        means[tag] = {k: float(np.mean([row[tag][k] for row in rows.values()])) for k in keys}
    save_json(dest / "comparison.json", dict(freeze=freeze, views=rows, f1_pct=means))


def summarize(scenes, held=False):
    import resvg_py

    report = dict(
        protocol=dict(
            train="All training cameras for Stage 6 and Cole. First, middle and last training index for paired diagnostics.",
            canny="Original training RGB, independent multiscale Lab/Y Scharr-Canny, whole-frame 2.5 px P/R/F1 in percent, macro over cameras.",
            waterfall="Summed pixels at 24% response before gain. Visible counts intersect the post-backbone set with Arch ink or isolated detail at 24% darkness.",
            vectors="Tiny fraction among open soft ribbons with <=5 samples, pooled over training frames. Excludes closed loops.",
            parity="White paper Arch ink, 8-bit, librsvg/Cairo vs independent resvg-py "+resvg_py.__version__+
                   ", exact IoU and 1.5 px F1 as fractions. Mean over three cameras.",
            timing="Synchronized milliseconds from fresh camera buffers to finished Arch PNG array, excluding disk writes, SVG export and diagnostics. One warmup for A0/A4 then median over three poses.",
            held="H10 archived HYBRID_3D_IMAGE_SPACE_SUMMARY.json vs frozen predictions on the same cached targets, 2.5 px F1 percent." if held else None),
        scenes={})
    for scene in scenes:
        dest = resolve_safe_path(OUT / scene, [OUT])
        r = json.loads((dest / "training.json").read_text())
        fit_data = json.loads((dest / "fit.json").read_text())
        tracks = fit_data["track_refinement"]
        r["stage6"] = dict(purification=fit_data["purification"], installed_guides=fit_data["guide_installation"]["installed_guides"],
                           eval_camera_count=fit_data["eval_camera_count"], train_camera_count=len(fit_data["train_views"]),
                           replacements=tracks["accepted_replacements"], gaps=tracks["accepted_gaps"],
                           max_shift=max((v["maximum_shift_scene_px"] for v in tracks["replacement_receipts"]), default=0.))
        if held:
            r["held"] = json.loads((dest / "comparison.json").read_text())
            seal = json.loads((dest / "freeze.json").read_text())
            if r["held"]["freeze"] != check_freeze() or seal["configuration"] != r["held"]["freeze"]:
                raise ValueError("Stale comparison configuration")
            for name, expected in seal["files"].items():
                directory = dest if name in ("fit.json", "training.json") else dest / "cole"
                if digest(resolve_safe_path(directory / name, [dest])) != expected:
                    raise ValueError(f"Stale input {scene}/{name}")
        report["scenes"][scene] = r
    rows = list(report["scenes"].values())
    overall = report["overall"] = {}
    for tag in CONFIGS:
        pooled = aggregate([v for r in rows for v in r["views"][tag]])
        if held:
            pooled["held"] = {k: float(np.mean([r["held"]["f1_pct"][tag][k] for r in rows]))
                              for k in ("arch_pen_wash_ink", "hybrid_all_layers")}
        overall[tag] = pooled
    overall["tiny_reduction_pct"] = 100*(1-overall["A4"]["tiny_fraction"]/overall["A0"]["tiny_fraction"])
    overall["runtime_ratio"] = overall["A4"]["median_ms"]/overall["A0"]["median_ms"]
    save_json(OUT / "summary.json", report)
    write_review(report)


def write_review(report):
    """Link the matched plates to their measured training and comparison rows."""
    lines = ["# H11-A review", "",
             "A0 uses archived H10 geometry and H7/H9 rendering. A1 removes canonical fitting and frame rescue. "
             "Control applies 1.5× global gain to A1. A4 uses verified selection, oriented ridges and calibrated vector ink.",
             "", "## Training photos", "",
             "Each cell gives Scharr-Canny precision / recall / F1 in percent at 2.5 px. "
             "The last row averages the three training cameras per scene with equal weight.", "",
             "| Scene | A0 | A1 | Control | A4 | Plates |", "|---|---|---|---|---|---|"]
    data = [*report["scenes"].items(), ("Overall", report["overall"])]
    for scene, r in data:
        scores = [" / ".join(f"{r[tag]['canny'][m]:.2f}" for m in ("precision", "recall", "f1"))
                  for tag in CONFIGS]
        links = " ".join(f"[{k}](plates/{scene}_h11a_{k}.png)" for k in ("full", "zoom", "detail"))
        lines.append("| " + " | ".join([scene, *scores, links if scene in report["scenes"] else ""]) + " |")
    lines.extend(["", "## Visibility and vector quality", "",
                  "Counts pool three views. Visible Arch counts only pixels over threshold in both the detected map "
                  "after backbone exclusion and the final ink on white. The isolated detail count excludes all other layers. "
                  "The SVG columns compare independent rasterizers. Times are warm medians in milliseconds.", "",
                  "| Scene | Raw → foreground → after exclusion → visible Arch (A4) | Isolated visible A0 → A4 | Tiny % A0 → A4 | IoU / F1 % | A0 → A4 ms |",
                  "|---|---|---|---|---|---|"])
    for scene, r in data:
        a, b = r["A0"], r["A4"]
        w = b["waterfall"]
        flow = " → ".join(f"{w[k]:,}" for k in ("raw", "foreground", "after_backbone", "visible_arch"))
        lines.append(f"| {scene} | {flow} | {a['waterfall']['visible_detail']:,} → {w['visible_detail']:,} | "
                     f"{a['tiny_fraction']:.2%} → {b['tiny_fraction']:.2%} | "
                     f"{b['parity']['exact_iou']:.2%} / {b['parity']['f1']:.2%} | "
                     f"{a['median_ms']:.0f} → {b['median_ms']:.0f} |")
    if report["protocol"]["held"]:
        lines.extend(["", "## Frozen H10 comparison", "",
                      "Each cell gives held-out Arch Ink / Hybrid F1 in percent. A0 comes from the existing H10 report. "
                      "A1, Control and A4 use the same cameras with the frozen configuration.", "",
                      "| Scene | A0 | A1 | Control | A4 |", "|---|---|---|---|---|"])
        for scene, r in data:
            scores = r["held"]["f1_pct"] if scene in report["scenes"] else {k: r[k]["held"] for k in CONFIGS}
            cells = [f"{scores[k]['arch_pen_wash_ink']:.2f} / {scores[k]['hybrid_all_layers']:.2f}" for k in CONFIGS]
            lines.append("| " + " | ".join([scene, *cells]) + " |")
    lines.extend(["", "## Measurement notes", ""])
    lines.extend("- " + v for v in report["protocol"].values() if v)
    lines.extend(["", "See [summary.json](summary.json) for frame counts and unrounded results."])
    with _atomic_output(resolve_safe_path(OUT / "review.md", [OUT])) as tmp:
        tmp.write(("\n".join(lines)+"\n").encode())


if __name__ == "__main__":
    main()
