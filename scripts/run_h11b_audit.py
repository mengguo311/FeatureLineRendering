"""Paired H11-B audit on previously sealed observation-only packages.

Use phase_a/deps on PYTHONPATH for the independent resvg renderer. Run
train, orbit10 --scenes ..., orbitB --scenes ..., freeze, held, summary.
The two orbit phases take the same subset of training scenes. The other
phases default to the complete archived manifest. A phase without --device
assigns scenes round-robin across two CUDA devices.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h11a_audit as base
from scripts.run_personalized_npr_showcase import _build_orbital_turntable_views
from vec_spline3d_universal.schema import resolve_safe_path, _atomic_output, CurveNetwork3D
from vec_spline3d_universal.npr_layered_renderer import PersonalizedNPRSceneSession, plan_ink_mask, render_plan_ink
from vec_spline3d_universal.image_space_line_layer import ImageSpaceLineConfig

A = base.OUT
OUT = resolve_safe_path(A.parent / "phase_b", [ROOT])
CONFIGS = {"H10": base.CONFIGS["A0"], "H11A": replace(ImageSpaceLineConfig.h11(), multimodal_detail=False),
           "H11B": ImageSpaceLineConfig.h11()}


def save(path, data):
    with _atomic_output(resolve_safe_path(path, [OUT])) as f:
        f.write(json.dumps(data, indent=2, allow_nan=False).encode())


def read(path):
    return json.loads(resolve_safe_path(path, [ROOT]).read_text())


def network(scene, tag):
    path = (base.BASE / f"cole_2008_graded_{scene}" / "graded_network"
            if tag == "H10" else A / scene / "cole")
    return CurveNetwork3D.load_package(resolve_safe_path(path, [base.BASE]))


def session(scene, tag, ply, train_views, device):
    return PersonalizedNPRSceneSession(network(scene, tag), ply, train_views, device,
                                       hybrid_image_space=True, image_space_config=CONFIGS[tag])


def isolated(plan):
    return replace(plan, ribbons_by_category={}, halo_ribbons=[], glint_ribbons=[], xray_ribbons=[],
                   stipple_dots=[])


def orbit(scene, device, dest, tag):
    bundle, _, _ = base._load_scene_and_base_network(scene, device, training_only=True)
    train = bundle.train_views
    if bundle.eval_views or any(v.split != "train" for v in train):
        raise ValueError("Expected train split")
    cams = _build_orbital_turntable_views(base._render_camera(train[0]), train, network(scene, "H10"), 36, 36.)
    sess = session(scene, tag, bundle.surface_ply_path, train, device)
    sess.enable_temporal_stabilization(True)
    ids = {ch.chain_id for ch in sess.chains}
    frames = []
    for i, cam in enumerate(cams[-4:] + cams, -4):
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        image, plan = sess.render_view(cam, base.STYLE, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
        if i < 0:
            continue
        chains = {r.chain_id for ribbons in plan.ribbons_by_category.values() for r in ribbons
                  if r.chain_id in ids and not r.role.startswith("IMAGE_SPACE_")}
        mask = plan_ink_mask(base._u8(render_plan_ink(isolated(plan))))
        frames.append((chains, base._u8(image), mask, geom.depth))
        print(scene, tag, i, len(chains), mask.sum(), flush=True)
    rows = []
    for i, (ids, rgb, mask, z) in enumerate(frames):
        old, prev, detail, depth = frames[i-1]
        warp = base.metrics.warped_consistency(detail, mask, depth, z, cams[i-1], cams[i])
        rows.append(dict(chain_jaccard=len(old & ids)/max(1, len(old | ids)),
                         rgb_diff=float(cv2.absdiff(rgb, prev).mean()/255),
                         warp_f1=warp["f1"], detail_pixels=int(mask.sum())))
    save(dest / (tag+"_orbit.json"), dict(frames=rows,
         mean_3d_chain_jaccard=float(np.mean([r["chain_jaccard"] for r in rows])),
         mean_frame_rgb_diff=float(np.mean([r["rgb_diff"] for r in rows])),
         mean_detail_warp_f1=float(np.mean([r["warp_f1"] for r in rows]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "orbit10", "orbitB", "freeze", "held", "summary"))
    parser.add_argument("--scenes", nargs="+", choices=list(base.ARCHIVE), default=list(base.ARCHIVE))
    parser.add_argument("--device")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "freeze":
        save(OUT / "freeze.json", frozen(args.scenes))
        return
    if args.phase == "summary":
        summarize(args.scenes)
        return
    if not args.device:
        workers = min(10, len(args.scenes))
        jobs = [subprocess.Popen([sys.executable, __file__, args.phase, "--device", f"cuda:{i%2}",
                                  "--scenes", *subset]) for i in range(workers) if (subset := args.scenes[i::workers])]
        if any([job.wait() for job in jobs]):
            raise RuntimeError("Audit worker failed")
        return
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    for scene in args.scenes:
        if Path(scene).name != scene or scene in ("", ".", ".."):
            raise ValueError(scene)
        dest = resolve_safe_path(OUT / scene, [OUT])
        dest.mkdir(exist_ok=True)
        print(scene, device, flush=True)
        if args.phase.startswith("orbit"):
            orbit(scene, device, dest, "H10" if args.phase == "orbit10" else "H11B")
        elif args.phase == "train":
            training(scene, device, dest)
        else:
            held(scene, device, dest)
        torch.cuda.empty_cache()


def save_image(path, pixels):
    path = resolve_safe_path(path, [OUT])
    path.parent.mkdir(exist_ok=True, parents=True)
    with _atomic_output(path) as f:
        Image.fromarray(pixels).save(f, format="PNG")


def load_image(path):
    with Image.open(resolve_safe_path(path, [ROOT])) as im:
        return np.asarray(im.convert("RGB"))


def attribution(result, detail):
    k = result.detail_kind
    scores = np.stack((np.maximum(k["geom_ridge"], k["geom_valley"]),
                       k["photo_groove"], k["photo_step"]), -1)
    # Assign the locally strongest cue to the visible antialiased footprint.
    winner = cv2.dilate(scores, np.ones((3, 3), np.uint8)).argmax(-1)
    palette = np.array([[24, 103, 211], [211, 44, 36], [31, 33, 38]])
    weight = np.minimum(1., (255.-detail.mean(-1))/95.)
    return np.rint(255.-weight[..., None]*(255.-palette[winner])).astype(np.uint8)


def plates(scene, view):
    dest = OUT / scene
    prefix = OUT / "plates" / (scene + "_h11b_")
    full = [load_image(dest / name) for name in ("H10_ink.png", "H11A_ink.png", "H11B_ink.png", "resvg.png")]
    detail = [load_image(dest / name) for name in ("H10_detail.png", "H11A_detail.png", "H11B_detail.png",
                                                  "resvg_detail.png")]
    photo = load_image(dest / "original.png")
    kinds = load_image(dest / "attribution.png")
    # Seek a region with both changed detail and geometric/groove support.
    diff = abs(detail[1].astype(np.float32)-detail[2]).mean(-1)
    h, w = diff.shape
    # Prefer new evidence on low-contrast materials. A gentle center bias
    # avoids spending the entire crop on peripheral ground or backdrop.
    v, u = np.indices(diff.shape, np.float32)
    central = np.exp(-5.*((v/h-.5)**2+(u/w-.5)**2))
    salience = .35+np.ptp(photo, axis=-1)/120.+photo.mean(-1)/510.
    score = (diff + .9*np.ptp(kinds, axis=-1))*central*salience
    side = round(.42*min(h, w))
    def zoom(tiles, energy):
        totals = cv2.boxFilter(energy, -1, (side, side), borderType=cv2.BORDER_CONSTANT)
        y, x = np.unravel_index(totals.argmax(), totals.shape)
        x, y = np.clip(x-side//2, 0, w-side), np.clip(y-side//2, 0, h-side)
        return [cv2.resize(tile[y:y+side, x:x+side], (side*3, side*3),
                           interpolation=cv2.INTER_LANCZOS4) for tile in tiles]

    def row(name, tiles, titles):
        h, w = tiles[0].shape[:2]
        canvas = Image.new("RGB", (4*(w+10)+10, h+91), "#162536")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
        draw.text((16, 9), f"{scene}    /    Training view {view}    /    Arch ink on white", "#95ddd3", font)
        for i, (tile, title) in enumerate(zip(tiles, titles)):
            x = 10+i*(w+10)
            draw.text((x+4, 44), title, "white", font)
            canvas.paste(Image.fromarray(tile), (x, 81))
        save_image(Path(str(prefix)+name+".png"), np.asarray(canvas))

    labels = ["H10   Arch PNG", "H11-A   Arch PNG", "H11-B   Arch PNG", "H11-B   Pure vector SVG / resvg"]
    row("full", full, labels)
    row("zoom", zoom(full, abs(full[1].astype(np.float32)-full[2]).mean(-1)), labels)
    row("detail", [photo, detail[1], detail[2], kinds],
        ["Original training RGB", "H11-A   Isolated detail", "H11-B   Isolated detail",
         "Blue   geometry      Red   groove      Dark   albedo step"])
    row("zoom_detail", zoom(detail, score),
        ["H10   Detail", "H11-A   Detail", "H11-B   Detail", "H11-B   Detail SVG / resvg"])


def measure(dest, tag, i, output, target):
    ms, res, _, plan = output
    ink, detail = [base._u8(render_plan_ink(p)) for p in (plan, isolated(plan))]
    mask = plan_ink_mask(ink)
    visible = plan_ink_mask(detail)
    if i == 0:
        save_image(dest / (tag+"_ink.png"), ink)
        save_image(dest / (tag+"_detail.png"), detail)
    chains = [r for r in plan.soft_detail_ribbons if not r.is_closed]
    detected = res.soft_detail_ink >= res.stats["soft_detail_eval_thresh"]
    row = dict(online_ms=ms, canny=base.score_projected_edges(mask, target),
               open=len(chains), tiny=sum(len(r.uv) <= 5 for r in chains),
               loops=len(plan.soft_detail_ribbons)-len(chains),
               waterfall=dict(raw=res.stats["raw_detail_px"], foreground=res.stats["foreground_detail_px"],
                              after_backbone=int(detected.sum()), visible_arch=int((detected & mask).sum()),
                              visible_detail=int((detected & visible).sum()), total_detail=int(visible.sum())))
    if tag == "H11B":
        path = dest / f"arch_{i}.svg"
        base.export_layered_npr_svg(path, plan, base.STYLE, allowed_root=OUT)
        root = ET.parse(path).getroot()
        asset = base.on_white(path)
        row["parity"] = dict(**base.metrics.agreement(mask, plan_ink_mask(asset)),
                             hidden=sum(p.get("data-rasterized") == "0" for p in root.findall(".//{*}path")),
                             images=len(root.findall(".//{*}image")))
        row["specular_discount_px"] = int((res.specular_gain < .8).sum())
        row["cue_px"] = {k: int(((v >= .24) & detected).sum()) for k, v in res.detail_kind.items()}
        if i == 0:
            save_image(dest / "resvg.png", asset)
            save_image(dest / "attribution.png", attribution(res, detail))
            path = dest / "detail.svg"
            base.export_layered_npr_svg(path, isolated(plan), base.STYLE, allowed_root=OUT)
            save_image(dest / "resvg_detail.png", base.on_white(path))
    return row


def training(scene, device, dest):
    training_receipt(scene)
    config = source()
    bundle, _, photos = base.training_data(scene, device)
    train = bundle.train_views
    indices = np.linspace(0, len(train)-1, 3, dtype=int)
    cams = [base._render_camera(train[i]) for i in indices]
    names = [c.view_name for c in cams]
    archived = read(A / scene / "training.json")
    if names != archived["train_names"] or [v.view_name for v in train] != read(A / scene / "fit.json")["train_views"]:
        raise ValueError("Unpaired training cameras")
    targets = [base.metrics.independent_canny(photos[i].rgb) for i in indices]
    save_image(dest / "original.png", base._u8(photos[0].rgb))
    rows = {}
    for tag in CONFIGS:
        sess = session(scene, tag, bundle.surface_ply_path, train, device)
        base.frame(sess, cams[0])
        rows[tag] = []
        for i, cam in enumerate(cams):
            row = measure(dest, tag, i, base.frame(sess, cam), targets[i])
            print(scene, tag, i, round(row["online_ms"]), row["loops"], row["tiny"], row["open"], flush=True)
            rows[tag].append(row)
        del sess
    plates(scene, names[0])
    if config != source():
        raise ValueError("Training source changed")
    save(dest / "training.json", dict(views=rows, train_names=names, config=config))


def source():
    files = sorted((ROOT / "vec_spline3d_universal").glob("*.py"))
    return dict(configs={k: asdict(v) for k, v in CONFIGS.items()}, style=base.STYLE.to_dict(),
                sha256={p.name: base.digest(p) for p in files}, supersample=3, threshold=.24)


def training_receipt(scene):
    prior = A / scene
    seal = read(prior / "freeze.json")
    if seal["configuration"] != base.digest(A / "freeze.json"):
        raise ValueError("Unverified H11-A configuration")
    for name in ("curve_network.json", "curve_controls.npz", "training.json", "fit.json"):
        root = prior if name in ("training.json", "fit.json") else prior / "cole"
        if base.digest(root / name) != seal["files"][name]:
            raise ValueError(f"Unverified training input {scene}/{name}")
    fit = read(prior / "fit.json")
    if fit["eval_camera_count"] or fit["guide_installation"]["installed_guides"]:
        raise ValueError("Expected observation-only geometry")
    return fit


def frozen(scenes):
    config = source()
    inputs = {}
    for scene in scenes:
        training_receipt(scene)
        training_path = OUT / scene / "training.json"
        if read(training_path)["config"] != json.loads(json.dumps(config)):
            raise ValueError(f"Stale training configuration for {scene}")
        inputs[scene] = dict(phase_a=base.digest(A / scene / "freeze.json"), training=base.digest(training_path))
    return dict(inputs=inputs, parameters=config, audit=base.digest(Path(__file__)),
                calibration="Training only. No gradients, target RGB or held-out data in rendering.")


def check_freeze(scenes):
    path = OUT / "freeze.json"
    config = read(path)
    if not set(scenes).issubset(config["inputs"]):
        raise ValueError("Unsealed scene")
    current = frozen(scenes)
    current["inputs"] = {**config["inputs"], **current["inputs"]}
    if config != json.loads(json.dumps(current)):
        raise ValueError("Source, packages or parameters changed since freeze")
    return base.digest(path)


def held(scene, device, dest):
    seal = check_freeze([scene])
    fit = training_receipt(scene)
    old = read(base.BASE / "HYBRID_3D_IMAGE_SPACE_SUMMARY.json")["scenes"][scene]
    archive = read(A / scene / "comparison.json")
    names = list(old["foreground_audit"])
    if (len(names) != old["held_view_count"] or set(names) != set(archive["views"])
            or set(names).intersection(fit["train_views"])
            or archive["freeze"] != base.digest(A / "freeze.json")):
        raise ValueError("Held-out reference mismatch")
    ply, train, poses = base.metrics.calibration(scene)
    if [v.view_name for v in train] != fit["train_views"]:
        bundle, _, _ = base._load_scene_and_base_network(scene, device, training_only=True)
        train = bundle.train_views
    if [v.view_name for v in train] != fit["train_views"] or any(v.split != "train" for v in train):
        raise ValueError("Wrong training cameras")
    sess = session(scene, "H11B", ply, train, device)
    lookup = {cam.view_name: cam for cam in poses if cam.split == "test"}
    rows = {}
    for name in names:
        _, res, _, plan = base.frame(sess, lookup[name])
        masks = dict(arch_pen_wash_ink=plan_ink_mask(base._u8(render_plan_ink(plan))),
                     hybrid_all_layers=base._predictions(res)["hybrid_all_layers"])
        target = base.metrics.cached(scene, name)
        rows[name] = {k: base.score_projected_edges(m, target)["f1_2_5px_pct"] for k, m in masks.items()}
        print(scene, name, flush=True)
    means = dict(H10={k: old["held_eval"][k]["f1_2_5px_pct"] for k in rows[names[0]]},
                 H11A=archive["f1_pct"]["A4"],
                 H11B={k: float(np.mean([r[k] for r in rows.values()])) for k in rows[names[0]]})
    if check_freeze([scene]) != seal:
        raise ValueError("Freeze changed during reporting")
    save(dest / "comparison.json", dict(freeze=seal, views=rows, f1_pct=means))


def summarize(scenes):
    seal = check_freeze(scenes)
    report = dict(freeze=seal, scenes={}, orbit={}, protocol=dict(
        training="Three training cameras per scene. Matched H10, H11-A and H11-B renders on archived networks.",
        timing="One warmup per method. Synchronized median ms from fresh buffers through Arch array at 3x, excluding diagnostic renders and disk I/O.",
        held="Archived H10 and H11-A, frozen H11-B. Whole-frame F1 at 2.5 px, percent. Macro over camera then scene.",
        tiny="Open paths with at most five samples divided by open paths, pooled.",
        parity="Mean exact IoU and 1.5 px F1 on 24% darkness masks from librsvg and resvg Arch ink on white.",
        attribution="Dominant cue within one pixel of visible soft ink. Depth cliffs grouped with geometry.",
        temporal="Same 36 degree pendulum from first training camera and H10 network. Four warmups, 36 transitions including wrap, 2x supersampling. Static chain set Jaccard, mean absolute full-frame 8-bit RGB difference / 255 before encoding, and 1.5 px F1 on mutually visible inverse-depth warped isolated detail."))
    for scene in scenes:
        dest = OUT / scene
        data = read(dest / "training.json")
        comparison = read(dest / "comparison.json")
        if comparison["freeze"] != seal:
            raise ValueError("Stale comparison")
        r = report["scenes"][scene] = dict(train_names=data["train_names"], held=comparison,
            plates={k: str(OUT / "plates" / f"{scene}_h11b_{k}.png")
                    for k in ("full", "zoom", "detail", "zoom_detail")})
        if (dest / "H10_orbit.json").exists() or (dest / "H11B_orbit.json").exists():
            report["orbit"][scene] = {tag: read(dest / (tag+"_orbit.json")) for tag in ("H10", "H11B")}
        for path in r["plates"].values():
            with Image.open(resolve_safe_path(path, [OUT])) as plate:
                plate.verify()
        for tag in CONFIGS:
            r[tag] = base.aggregate(data["views"][tag])
            r[tag]["held"] = comparison["f1_pct"][tag]
    overall = report["overall"] = {}
    for tag in CONFIGS:
        overall[tag] = base.aggregate([row for s in scenes for row in read(OUT / s / "training.json")["views"][tag]])
        overall[tag]["held"] = {k: float(np.mean([r[tag]["held"][k] for r in report["scenes"].values()]))
                                for k in ("arch_pen_wash_ink", "hybrid_all_layers")}
    for r in [*report["scenes"].values(), overall]:
        r["tiny_reduction_pct"] = 100*(1.-r["H11B"]["tiny_fraction"]/r["H10"]["tiny_fraction"])
        r["runtime_ratio"] = r["H11B"]["median_ms"]/r["H10"]["median_ms"]
    report["held_view_count"] = sum(len(r["held"]["views"]) for r in report["scenes"].values())
    report["training_view_count"] = sum(len(r["train_names"]) for r in report["scenes"].values())
    save(OUT / "summary.json", report)
    review(report)


def review(report):
    lines = ["# H11-B supervisor review", "",
             "Triples follow H10 → H11-A → H11-B. Held-out Arch and Hybrid F1 are percentages. "
             "Loops and timings use the three matched training frames per scene.", "",
             "| Scene | Arch ink | Hybrid | Loops | Median ms | H11-B IoU / F1 | Plates |",
             "|---|---|---|---|---|---|---|"]
    for name, r in [*report["scenes"].items(), ("Overall", report["overall"])]:
        cells = [name]
        for key in ("arch_pen_wash_ink", "hybrid_all_layers"):
            cells.append(" → ".join(f"{r[t]['held'][key]:.2f}" for t in CONFIGS))
        for key in ("loops", "median_ms"):
            cells.append(" → ".join(f"{r[t][key]:.0f}" for t in CONFIGS))
        parity = r["H11B"]["parity"]
        cells.append(f"{parity['exact_iou']:.2%} / {parity['f1']:.2%}")
        cells.append(" ".join(f"[{k}](plates/{Path(v).name})" for k, v in r.get("plates", {}).items()))
        lines.append("| " + " | ".join(cells) + " |")
    r = report["overall"]
    lines.extend(["", f"Across {report['training_view_count']} training views, the H11-B tiny-chain fraction "
                  f"fell {r['tiny_reduction_pct']:.2f}% relative to H10. Median warm runtime was "
                  f"{r['runtime_ratio']:.3f}× H10. The held-out comparison covers {report['held_view_count']} cameras.",
                  "", "## Temporal stability", "",
                  "| Scene | Method | Chain Jaccard | RGB difference | Detail warp F1 |", "|---|---|---|---|---|"])
    for name, pair in report["orbit"].items():
        for tag, r in pair.items():
            lines.append(f"| {name} | {tag} | {r['mean_3d_chain_jaccard']:.4f} | "
                         f"{r['mean_frame_rgb_diff']:.5f} | {r['mean_detail_warp_f1']:.2%} |")
    lines.extend(["", "## Protocol", "", *["- "+v for v in report["protocol"].values()]])
    with _atomic_output(resolve_safe_path(OUT / "review.md", [OUT])) as f:
        f.write(("\n".join(lines)+"\n").encode())


if __name__ == "__main__":
    main()
