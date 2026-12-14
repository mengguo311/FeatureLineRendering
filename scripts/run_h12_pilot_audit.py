"""Paired production H11-B and train-only H12-A diagnostic pilot.

Run bake, graph, train, profile --device cuda:1, freeze, held, summary.
Run H11B and H12A with --scenes lego drums for the two temporal passes
before summary. Use the existing training caches and resvg-py.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h11b_audit as previous
from vec_spline3d_universal.multiview_detail_field import MultiviewDetailField, training_hash
from vec_spline3d_universal.schema import CurveNetwork3D, resolve_safe_path, _atomic_output

base = previous.base
OUT = resolve_safe_path(ROOT / "outputs/h12_audit/phase_a", [ROOT])
SCENES = ("scan24", "lego", "drums", "scan65")
sys.path.append(str(resolve_safe_path(OUT / "deps", [OUT])))
read = previous.read


def save(path, obj):
    with _atomic_output(resolve_safe_path(path, [OUT])) as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False).encode())


def training_bundle(scene, device):
    bundle, _, _ = base._load_scene_and_base_network(scene, device, training_only=True)
    if bundle.eval_views:
        raise ValueError("Unexpected eval cameras")
    training_hash(bundle.train_views)
    return bundle


def bake(scene, device, dest):
    bundle = training_bundle(scene, device)
    print(scene, len(bundle.train_views), bundle.median_pixel_scale, flush=True)
    start = time.perf_counter()
    field = MultiviewDetailField.build(bundle, device, training_only=True)
    field.save(dest)
    save(dest / "bake.json", dict(seconds=time.perf_counter()-start,
                                  source=base.digest(ROOT / "vec_spline3d_universal/multiview_detail_field.py")))
    print(scene, len(field.position_xyz), time.perf_counter()-start, flush=True)


def graph(scene, device, dest):
    from vec_spline3d_universal.observed_detail_graph import build_spline_backbone
    start = time.perf_counter()
    field = MultiviewDetailField.load(dest)
    net = build_spline_backbone(field, scene)
    net.save_package(dest / "backbone", include_derived=False)
    stats = dict(seconds=time.perf_counter()-start, grades=Counter(c.ribbon.cole_grade for c in net.curves.values()),
                 source=base.digest(ROOT / "vec_spline3d_universal/observed_detail_graph.py"))
    print(scene, stats, flush=True)
    save(dest / "graph.json", stats)


CONFIGS = {"H11B": previous.ImageSpaceLineConfig.h11(), "H12A": previous.ImageSpaceLineConfig.h12()}


def legacy(scene):
    path = base.BASE / f"cole_2008_graded_{scene}" / "graded_network"
    net = CurveNetwork3D.load_package(resolve_safe_path(path, [base.BASE]))
    if net.metadata["observed_stage6"]["guide_installation"]["installed_guides"]:
        raise ValueError("Unexpected canonical guides")
    return net


def session(scene, bundle, device, dest, tag):
    field = MultiviewDetailField.load(dest) if tag == "H12A" else None
    net = CurveNetwork3D.load_package(dest / "backbone") if field else legacy(scene)
    return previous.PersonalizedNPRSceneSession(net, bundle.surface_ply_path, bundle.train_views,
           device, hybrid_image_space=True, image_space_config=CONFIGS[tag], detail_field=field)


def orbit(scene, device, dest, tag):
    from scripts.run_hybrid_3d_image_space_experiment import _point_persistence
    bundle = training_bundle(scene, device)
    train = bundle.train_views
    cams = previous._build_orbital_turntable_views(base._render_camera(train[0]), train, legacy(scene), 36, 36.)
    sess = session(scene, bundle, device, dest, tag)
    sess.enable_temporal_stabilization(True)
    static = {ch.chain_id for ch in sess.chains}
    frames = []
    for i, cam in enumerate(cams[-4:] + cams, -4):
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        image, plan = sess.render_view(cam, base.STYLE, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
        if i < 0:
            continue
        strokes = sess.get_image_space_layer(cam, geom, rgb).strokes
        pts = [s.pts_3d for s in strokes if s.layer == "IS_FLOW_APPEARANCE"]
        flow = np.concatenate(pts) if pts else np.empty((0, 3))
        chains = {r.chain_id for ribbons in plan.ribbons_by_category.values() for r in ribbons
                  if r.chain_id in static and not r.role.startswith("IMAGE_SPACE_")}
        mask = base.plan_ink_mask(base.render_plan_ink(previous.isolated(plan)))
        frames.append((chains, base._u8(image), mask, geom.depth, flow))
        print(scene, tag, i, len(chains), mask.sum(), flush=True)
    rows = []
    for i, (ids, rgb, mask, z, flow) in enumerate(frames):
        old, prev, detail, depth, pts = frames[i-1]
        warp = base.metrics.warped_consistency(detail, mask, depth, z, cams[i-1], cams[i])
        rows.append({"3d_chain_jaccard": len(old & ids)/max(1, len(old | ids)),
                     "frame_rgb_diff": float(cv2.absdiff(rgb, prev).mean()/255),
                     "detail_warp_f1": warp["f1"],
                     "is_flow_3d_persistence": _point_persistence(pts, flow, 2.5*sess.hr.p_med)})
    save(dest / (tag+"_orbit.json"), dict(frames=rows, **{"mean_"+k: float(np.mean([r[k] for r in rows]))
                                                        for k in rows[0]}))
    with _atomic_output(resolve_safe_path(dest / (tag+"_orbit.gif"), [OUT])) as f:
        images = [Image.fromarray(row[1]) for row in frames]
        images[0].save(f, format="GIF", save_all=True, append_images=images[1:], duration=80, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bake", "graph", "train", "profile", *CONFIGS, "freeze", "held", "summary"))
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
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
        jobs = [subprocess.Popen([sys.executable, __file__, args.phase, "--device", f"cuda:{i%2}",
                                  "--scenes", scene]) for i, scene in enumerate(args.scenes)]
        if any([job.wait() for job in jobs]):
            raise RuntimeError("Incomplete audit")
        return
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    for scene in args.scenes:
        dest = resolve_safe_path(OUT / scene, [OUT])
        dest.mkdir(exist_ok=True)
        if args.phase in CONFIGS:
            orbit(scene, device, dest, args.phase)
        else:
            {"bake": bake, "graph": graph, "train": train, "profile": profile, "held": held}[args.phase](scene, device, dest)



def png(path, pixels):
    with _atomic_output(resolve_safe_path(path, [OUT])) as f:
        Image.fromarray(pixels).save(f, format="PNG")


def parity(dest, tag, index, plan, ink):
    path = dest / f"{tag}_{index}.svg"
    base.export_layered_npr_svg(path, plan, base.STYLE, allowed_root=OUT)
    images = len(ET.parse(path).getroot().findall(".//{*}image"))
    if images:
        raise ValueError("Non-vector output")
    raster = base.on_white(path)
    png(path.with_suffix(".png"), ink)
    if index == "primary":
        png(dest / f"{tag}_resvg.png", raster)
    return dict(images=images, **base.metrics.agreement(base.plan_ink_mask(ink), base.plan_ink_mask(raster)))


def config():
    return dict(configs={k: asdict(v) for k, v in CONFIGS.items()}, style=base.STYLE.to_dict(),
                sha256={p.name: base.digest(p) for p in sorted((ROOT/"vec_spline3d_universal").glob("*.py"))},
                supersample=3, darkness=.24)


def train(scene, device, dest):
    settings = config()
    bundle, _, photos = base.training_data(scene, device)
    slots = np.linspace(0, len(photos)-1, 3, dtype=int)
    cams = [base._render_camera(bundle.train_views[i]) for i in slots]
    targets = [base.metrics.independent_canny(photos[i].rgb) for i in slots]
    results = dict(train_names=[v.view_name for v in cams], configuration=settings)
    for tag in CONFIGS:
        sess = session(scene, bundle, device, dest, tag)
        curves = sess._drawable_backbone.curves.values()
        counts = Counter(c.primitive_type for c in curves)
        if tag == "H12A" and (set(counts) != {"CUBIC_BSPLINE_3D"} or any(
                c.degree != 3 or c.canonical_subtype or c.role == "BRIDGE" for c in curves)):
            raise ValueError("Non-spline backbone")
        print(scene, tag, counts, flush=True)
        base.frame(sess, cams[0])
        result = results[tag] = dict(counts=counts, rows=[])
        if sess.detail_projector:
            geom, _ = sess.prepare_view_buffers(cams[0], .97)
            times = []
            for _ in range(12):
                start = time.perf_counter()
                sess.detail_projector.project(cams[0], geom)
                times.append((time.perf_counter()-start)*1000.)
            result["prior_ms"] = float(np.median(times))
        for i, cam in enumerate(cams):
            ms, res, _, plan = base.frame(sess, cam)
            ink = base._u8(base.render_plan_ink(plan))
            result["rows"].append(dict(ms=ms, parity=parity(dest, tag, i, plan, ink),
                canny=base.score_projected_edges(base.plan_ink_mask(ink), targets[i])))
            print(scene, tag, i, round(ms), flush=True)
        del sess
    if settings != config():
        raise ValueError("Source changed during training")
    save(dest / "training.json", results)


def profile(scene, device, dest):
    """Time a resident field separately from concurrent full-frame audits."""
    from vec_spline3d_universal.detail_surfel_projection import DetailSurfelProjector
    bundle = training_bundle(scene, device)
    field = MultiviewDetailField.load(dest)
    if training_hash(bundle.train_views) != field.training_camera_hash:
        raise ValueError("Mismatched training camera manifest")
    projector = DetailSurfelProjector(field, device)
    times = []
    for i in np.linspace(0, len(bundle.train_views)-1, 3, dtype=int):
        view = bundle.train_views[i]
        projector.project(view, view)
        for _ in range(12):
            start = time.perf_counter()
            projector.project(view, view)
            times.append(1000*(time.perf_counter()-start))
    print(scene, device, np.median(times), flush=True)
    save(dest / "profile.json", dict(device=str(device), times_ms=times, prior_ms=float(np.median(times)),
                                    p90_ms=float(np.percentile(times, 90))))


def frozen(scenes):
    settings = config()
    seal = dict(configuration=settings, audit=base.digest(Path(__file__)), scenes={})
    for scene in scenes:
        dest = OUT / scene
        if read(dest / "training.json")["configuration"] != json.loads(json.dumps(settings)):
            raise ValueError("Unpaired render configuration")
        for stage, module in (("bake", "multiview_detail_field"), ("graph", "observed_detail_graph")):
            if read(dest / (stage+".json"))["source"] != settings["sha256"][module+".py"]:
                raise ValueError("Stale offline package")
        paths = [dest / f for f in ("training.json", "manifest.json", "detail_surfels.npz", "graph.json", "bake.json")]
        for folder in (dest / "backbone", base.BASE / f"cole_2008_graded_{scene}" / "graded_network"):
            paths.extend(folder / f for f in ("curve_network.json", "curve_controls.npz"))
        seal["scenes"][scene] = {str(p.relative_to(ROOT)): base.digest(p) for p in paths}
    return seal


def check_freeze():
    path = OUT / "freeze.json"
    seal = read(path)
    if seal != json.loads(json.dumps(frozen(seal["scenes"]))):
        raise ValueError("Source, calibration or parameters changed after freeze")
    return base.digest(path), seal["scenes"]


def primary(dest, tag, plan, sess, cam, ink):
    # Keep static ribbons with the identical width, depth order and halo knockouts.
    ids = {c.chain_id for c in sess.chains}

    def static(r):
        return r.chain_id in ids and not r.role.startswith(("IMAGE_SPACE_", "DYNAMIC_"))

    bank = {cat: [r for r in ribs if static(r)] for cat, ribs in plan.ribbons_by_category.items()}
    only = replace(plan, ribbons_by_category=bank, halo_ribbons=[r for r in plan.halo_ribbons if static(r)],
                   soft_detail_ribbons=[], soft_detail_ink=None, glint_ribbons=[], xray_ribbons=[], stipple_dots=[])
    png(dest / f"{tag}_backbone.png", base._u8(base.render_plan_ink(only)))
    if sess.detail_projector:
        geom, _ = sess.prepare_view_buffers(cam, .97)
        prior, _ = sess.detail_projector.project(cam, geom)
        png(dest / "prior.png", base._u8(1.-prior[..., None]*np.array([.96, .74, .53])))
    return parity(dest, tag, "primary", plan, ink)


def held(scene, device, dest):
    seal, allowed = check_freeze()
    if scene not in allowed:
        raise ValueError("Unsealed scene")
    bundle = training_bundle(scene, device)
    ply, _, poses = base.metrics.calibration(scene)
    names = {v.view_name for v in bundle.train_views}
    if ply != bundle.surface_ply_path or any(c.split != "test" or c.view_name in names for c in poses):
        raise ValueError("Unpaired held-out split")
    report = dict(freeze=seal)
    for tag in CONFIGS:
        sess = session(scene, bundle, device, dest, tag)
        rows = report[tag] = {}
        for i, cam in enumerate(poses):
            _, result, _, plan = base.frame(sess, cam)
            ink = base._u8(base.render_plan_ink(plan))
            mask = base.plan_ink_mask(ink)
            hybrid = base._predictions(result)["hybrid_all_layers"]
            target = base.metrics.cached(scene, cam.view_name)
            row = rows[cam.view_name] = dict(arch=base.score_projected_edges(mask, target),
                                            hybrid=base.score_projected_edges(hybrid, target))
            if i == 0:
                row["parity"] = primary(dest, tag, plan, sess, cam, ink)
            print(scene, tag, cam.view_name, row["arch"]["f1_2_5px_pct"], flush=True)
        del sess
    photo, _, _ = base.metrics.photo(scene, poses[0])
    png(dest / "reference.png", base._u8(photo))
    if check_freeze()[0] != seal:
        raise ValueError("Freeze changed")
    save(dest / "held.json", report)
    plates(scene, poses[0].view_name)


def plates(scene, name):
    dest = OUT / scene
    directory = resolve_safe_path(OUT / "plates", [OUT])
    directory.mkdir(exist_ok=True)
    original, old, new, svg, legacy_net, spline, prior = [
        previous.load_image(dest / (f+".png")) for f in (
            "reference", "H11B_primary", "H12A_primary", "H12A_resvg",
            "H11B_backbone", "H12A_backbone", "prior")]
    h, w = old.shape[:2]
    side = int(.48*min(h, w))
    # One shared, automatic region of concentrated backbone disagreement.
    v, u = np.indices((h, w), dtype=np.float32)
    bias = np.exp(-4.*((u/w-.5)**2+(v/h-.5)**2))
    diff = cv2.absdiff(legacy_net, spline).mean(2)*bias
    total = cv2.boxFilter(diff, -1, (side, side), borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(total.argmax(), total.shape)
    x, y = np.clip(x-side//2, 0, w-side), np.clip(y-side//2, 0, h-side)

    def panel(key, titles, tiles, zoom):
        if zoom:
            tiles = [cv2.resize(a[y:y+side, x:x+side], (3*side, 3*side),
                                interpolation=cv2.INTER_LANCZOS4) for a in tiles]
        height, width = tiles[0].shape[:2]
        page = Image.new("RGB", (len(tiles)*(width+10)+10, height+92), "#142331")
        draw = ImageDraw.Draw(page)
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
        caption = f"{scene}    /    Held-out {name}    /    " + ("3× detail" if zoom else "Full frame")
        draw.text((16, 10), caption, "#95ddd3", font)
        for i, (title, tile) in enumerate(zip(titles, tiles)):
            left = 10+i*(width+10)
            draw.text((left+5, 45), title, "#ffffff", font)
            page.paste(Image.fromarray(tile), (left, 82))
        png(directory / f"{scene}_h12_{key}.png", np.asarray(page))

    for zoom in (False, True):
        panel("backbone_compare"+("_zoom" if zoom else ""),
              ["H11-B    Legacy 3D G1 + G2", "H12-A    Observed 3D splines", "H12-A    Projected field strength"],
              [legacy_net, spline, prior], zoom)
        panel("hybrid_"+("zoom" if zoom else "full"),
              ["Reference RGB", "H11-B    Arch PNG", "H12-A    Arch PNG", "H12-A    Vector SVG / resvg"],
              [original, old, new, svg], zoom)


def summarize(scenes):
    seal, _ = check_freeze()
    summary = dict(freeze=seal, scenes={}, protocol=dict(
        scores="Macro camera means at 2.5 px, capped symmetric Chamfer in px. Scharr-Canny on three training photos and frozen detector targets on held-out poses.",
        parity="Mean exact IoU and 1.5 px F1 on three training views. Primary held-out parity is in held.json.",
        timing="Median of three synchronized Arch renders at 3x after warmup. Separate prior median over 36 warm projections including host transfer. Offline seconds include graph and field serialization.",
        orbit="Shared 36 degree orbit, four warmups, 36 transitions including wrap at 2x. Pre-encoding RGB, inverse depth warp at 1.5 px, flow persistence at 2.5 p_med."))
    for scene in scenes:
        dest = OUT / scene
        data, comparison = read(dest / "training.json"), read(dest / "held.json")
        if comparison["freeze"] != seal:
            raise ValueError("Stale comparison")
        results = summary["scenes"][scene] = dict(
            surfels=read(dest / "manifest.json")["surfel_count"],
            bake_seconds=sum(read(dest / (stage+".json"))["seconds"] for stage in ("bake", "graph")),
            prior_ms=read(dest / "profile.json")["prior_ms"], concurrent_prior_ms=data["H12A"]["prior_ms"], held_count=len(comparison["H12A"]),
            plates=[str(p.relative_to(OUT)) for p in sorted((OUT/"plates").glob(scene+"_h12_*.png"))])
        for path in results["plates"]:
            with Image.open(resolve_safe_path(OUT / path, [OUT])) as im:
                im.verify()
        for tag in CONFIGS:
            rows = data[tag]["rows"]
            held_rows = list(comparison[tag].values())
            metrics = results[tag] = dict(counts=data[tag]["counts"],
                warm_ms=float(np.median([r["ms"] for r in rows])),
                train={k: float(np.mean([r["canny"][k+"_2_5px_pct"] for r in rows]))
                       for k in ("precision", "recall", "f1")},
                parity={k: float(np.mean([r["parity"][k] for r in rows])) for k in ("exact_iou", "f1", "images")})
            for layer in ("arch", "hybrid"):
                metrics[layer] = {k: float(np.mean([r[layer][k] for r in held_rows]))
                                  for k in ("f1_2_5px_pct", "bidirectional_chamfer_2d_px")}
            if scene in ("lego", "drums"):
                orbit_data = read(dest / (tag+"_orbit.json"))
                if len(orbit_data["frames"]) != 36:
                    raise ValueError("Incomplete orbit")
                metrics["orbit"] = {k: v for k, v in orbit_data.items() if k.startswith("mean_")}
    save(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
