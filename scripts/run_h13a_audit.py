"""Read-only production audit. Run with resvg-py installed or under phase_a/deps.

For exact frozen H12 parity use the RaDe-GS c24_py39 environment (OpenCV 4.10,
NumPy 1.26.4, SciPy 1.13.1). Other builds can change image-space stroke selection.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h8_independent_eval_matrix import calibration
from vec_spline3d_universal.multiview_detail_field import MultiviewDetailField
from vec_spline3d_universal.npr_layered_renderer import (
    PersonalizedNPRSceneSession, ImageSpaceLineConfig, export_layered_npr_svg, plan_ink_mask)
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.schema import resolve_safe_path, _atomic_output, CurveNetwork3D
from vec_spline3d_universal.boundary_ownership import foreground_mask

BASE = ROOT / "outputs"
OUT = resolve_safe_path(BASE / "h13_audit/phase_a", [ROOT])
sys.path.append(str(resolve_safe_path(OUT/"deps", [OUT])))
SCENES = ("scan24", "lego", "drums", "chair", "scan65", "ficus", "scan37", "scan40", "scan55", "scan63")
ARCH, MINIMAL, BLUE = STYLES = ("arch_pen_wash", "minimal_graphic", "technical_cad_xray")


def path(name):
    return resolve_safe_path(OUT/name, [OUT])


def save(name, value):
    dest = path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _atomic_output(dest) as tmp:
        if isinstance(value, dict):
            tmp.write(json.dumps(value, indent=2, allow_nan=False).encode())
        else:
            value.save(tmp, format="PNG")


def raster(svg):
    xml = svg.read_text()
    root = ET.fromstring(xml)
    images = len(root.findall(".//{*}image"))
    try:
        import resvg_py
    except ModuleNotFoundError:
        from vec_spline3d_universal.vector_raster import composite_vectors
        w, h = int(round(float(root.attrib["width"]))), int(round(float(root.attrib["height"])))
        rgb = composite_vectors(xml.encode("utf-8"), np.ones((h, w, 3), np.float32), supersample=1)
        return Image.fromarray(np.rint(np.clip(rgb, 0., 1.) * 255.).astype(np.uint8)), images
    png = resvg_py.svg_to_bytes(svg_string=xml, skip_system_fonts=True)
    return Image.open(io.BytesIO(png)).convert("RGB"), images


def iou(a, b):
    return float((a & b).sum()/max(1, (a | b).sum()))


def parity(png, svg, paper):
    def mask(im):
        return abs(np.asarray(im, np.float32).mean(2)/255.-np.mean(paper)) >= .24

    def hit(a, b):
        return cv2.dilate(a.astype(np.uint8), None)[b].mean() if b.any() else 0.

    a, b = mask(png), mask(svg)
    p, r = hit(a, b), hit(b, a)
    return dict(png_svg_ink_iou=iou(a, b), png_svg_ink_f1_1_5px=float(2*p*r/max(p+r, 1e-9)))


def metrics(plan):
    groups = plan.ribbons_by_category
    dropped = {"RIDGE_VALLEY_SUGGESTIVE", "MATERIAL_ALBEDO_EDGE", "SHADING_DETAIL_LINE"}
    scale = max(plan.width, plan.height)/800.

    def median(cat, role, macro=False):
        widths = [r.width_px[r.body_thickness_px >= 14.*scale] if macro else r.width_px
                  for r in groups[cat] if r.boundary_role == role]
        return float(np.median(np.concatenate(widths)) / scale) if any(map(len, widths)) else 0.

    ext = median("EXTERIOR_SILHOUETTE", "EXTERIOR")
    macro = median("EXTERIOR_SILHOUETTE", "EXTERIOR", macro=True)
    interior = median("OCCLUDING_CONTOUR", "INTERIOR")
    return dict(exterior_width_med_px=ext, macro_exterior_width_med_px=macro,
                interior_c2_width_med_px=interior,
                exterior_to_interior_ratio=ext/interior if interior else None,
                macro_exterior_to_interior_ratio=macro/interior if interior else None,
                exterior_count=sum(r.boundary_role == "EXTERIOR" for r in groups["EXTERIOR_SILHOUETTE"]),
                hole_count=sum(r.boundary_role == "HOLE" for r in groups["EXTERIOR_SILHOUETTE"]),
                g3_g4_g5_ribbon_count=sum(len(groups[c]) for c in dropped)
                + sum(r.cole_category in dropped for r in plan.soft_detail_ribbons),
                glint_count=len(plan.glint_ribbons), stipple_count=len(plan.stipple_dots),
                xray_ribbon_count=len(plan.xray_ribbons), soft_count=len(plan.soft_detail_ribbons))


def interest(plan, size):
    scores = np.zeros((3, plan.height, plan.width), np.float32)
    for r in [*plan.ribbons_by_category["EXTERIOR_SILHOUETTE"], *plan.xray_ribbons]:
        x, y = np.rint(r.uv).astype(int).clip(0, [plan.width-1, plan.height-1]).T
        index = {"EXTERIOR": 0, "HOLE": 1, "": 2}[r.boundary_role]
        np.add.at(scores[index], (y, x), 1.)
    def density(channel):
        weight = cv2.boxFilter(channel, -1, (size, size), borderType=cv2.BORDER_CONSTANT)
        return np.sqrt(weight/max(weight.max(), 1e-8))
    exterior, holes, xray = map(density, scores)
    field = exterior * (1. + .6*holes + xray)
    margin = size//2
    y, x = np.unravel_index(field[margin:-margin, margin:-margin].argmax(),
                            field[margin:-margin, margin:-margin].shape)
    return list(map(int, (x, y, x+size, y+size)))


def audit(scene, device, repeats):
    summary = json.loads(resolve_safe_path(BASE/"HYBRID_3D_IMAGE_SPACE_SUMMARY.json", [BASE]).read_text())
    name = summary["scenes"][scene]["primary_view"]
    ply, train, held = calibration(scene)
    view, = [v for v in held if v.view_name == name and v.split == "test"]
    if name in {v.view_name for v in train}:
        raise ValueError("Overlapping camera splits")
    root = resolve_safe_path(BASE/f"cole_2008_graded_{scene}", [BASE])
    net = CurveNetwork3D.load_package(root/"graded_network")
    field = MultiviewDetailField.load(root/"detail_field")
    session = PersonalizedNPRSceneSession(net, ply, train, device, hybrid_image_space=True,
                                         image_space_config=ImageSpaceLineConfig.h12(), detail_field=field)
    geom, rgb = session.prepare_view_buffers(view, bg_val=.97)
    layer = session.get_image_space_layer(view, geom, rgb)
    row = dict(primary_view=name, training_camera_hash=field.training_camera_hash)
    specs = {s: get_npr_style_preset(s) for s in STYLES}

    def render(style):
        return session.render_view(view, specs[style], geom_buf=geom, sh_rgb_buf=rgb, supersample=3)

    times = {s: [] for s in STYLES}
    for i in range(repeats+1):
        for style in STYLES[i % 3:] + STYLES[:i % 3]:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            image, plan = render(style)
            torch.cuda.synchronize(device)
            if i:
                times[style].append(1000*(time.perf_counter()-start))
            if i != repeats:
                continue
            spec = specs[style]
            png = Image.fromarray((image.clip(0., 1.)*255.+.5).astype(np.uint8))
            save(f"{scene}/{style}.png", png)
            svg_path = export_layered_npr_svg(path(f"{scene}/{style}.svg"), plan, spec, allowed_root=OUT)
            svg, images = raster(svg_path)
            save(f"{scene}/{style}_resvg.png", svg)
            row[style] = dict(svg_image_tag_count=images, **metrics(plan))
            if style == ARCH:
                ref = resolve_safe_path(BASE/f"hybrid_3d_is_{scene}/{scene}_{name}_hybrid_arch.svg", [BASE])
                frozen, _ = raster(ref)
                row["legacy_h12_compat_iou"] = iou(plan_ink_mask(np.asarray(frozen)), plan_ink_mask(np.asarray(svg)))
            else:
                row[style].update(parity(png, svg, spec.paper_rgb))
            if style == BLUE:
                row["roi_xyxy"] = interest(plan, 208)
    for style in STYLES:
        ms = float(np.median(times[style]))
        row[style].update(warm_render_ms=ms, timing_ratio_vs_h12=ms/float(np.median(times[ARCH])),
                          timing_samples_ms=times[style])
    samples = []
    for _ in range(9):
        start = time.perf_counter()
        fg, isolated = foreground_mask(view, geom, session.hr, layer.fg_core_mask)
        samples.append(1000*(time.perf_counter()-start))
    row.update(foreground_mask_ms=float(np.median(samples)), alpha_isolated=isolated)
    save(f"{scene}/metrics.json", row)
    print(scene, json.dumps(row), flush=True)
    plates(scene, row)


def plates(scene, row):
    panels = [Image.open(path(f"{scene}/{s}.png")).convert("RGB") for s in
              (ARCH, MINIMAL, MINIMAL+"_resvg", BLUE)]
    titles = ("[1] H12 Arch (Compat)", "[2] Minimal Graphic (PNG)",
              "[3] Minimal Graphic (SVG resvg)", "[4] Blueprint X-Ray (PNG)")
    for kind in ("full", "zoom"):
        if kind == "zoom":
            panels = [im.crop(row["roi_xyxy"]).resize((624, 624), Image.Resampling.BICUBIC) for im in panels]
        w, h = panels[0].size
        plate = Image.new("RGB", (4*w+15, h+52), "#232a35")
        draw = ImageDraw.Draw(plate)
        font = ImageFont.truetype("DejaVuSans.ttf", 21)
        for j, (im, title) in enumerate(zip(panels, titles)):
            x = j*(w+5)
            plate.paste(im, (x, 52))
            draw.text((x+16, 12), title, font=font, fill="white")
        save(f"plates/h13a_{scene}_{kind}.png", plate)


def summarize():
    import resvg_py
    rows = {s: json.loads(path(f"{s}/metrics.json").read_text()) for s in SCENES}
    sheet = Image.new("RGB", (480, 1352), "#232a35")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 13)
    for j, title in enumerate(("H12 Arch", "Minimal Graphic", "Blueprint X-Ray")):
        draw.text((80+133*j, 10), title, font=font, fill="white")
    for i, scene in enumerate(SCENES):
        y = 26+i*133
        draw.text((9, y+56), scene, font=font, fill="white")
        for j, s in enumerate(STYLES):
            im = Image.open(path(f"{scene}/{s}.png")).convert("RGB")
            tile = ImageOps.pad(im, (128, 128), method=Image.Resampling.LANCZOS, color="#d9dce1")
            sheet.paste(tile, (81+j*133, y))
    save("plates/h13a_thumbnails_128px_color.png", sheet)
    save("plates/h13a_thumbnails_128px_gray.png", ImageOps.grayscale(sheet))
    def mean(seq):
        return float(np.mean(list(seq)))

    for scene, row in rows.items():
        minimal, blue = row[MINIMAL], row[BLUE]
        roots = [ET.parse(path(f"{scene}/{s}.svg")).getroot() for s in (MINIMAL, BLUE)]
        if any(root.get("data-view") != row["primary_view"] or root.get("data-scene") != scene
               or not root.findall(".//{*}path") for root in roots):
            raise ValueError(f"Incorrect or empty SVG for {scene}")
        excluded = [g for g in roots[0].findall(".//{*}g")
                    if g.get("id", "").startswith(("C4", "C5", "C6", "L3", "L4", "L5")) and len(g)]
        row["gates"] = dict(
            legacy=row["legacy_h12_compat_iou"] >= .99,
            class_exclusion=not (minimal["g3_g4_g5_ribbon_count"] or minimal["glint_count"]
                                 or minimal["stipple_count"] or excluded),
            width=minimal["macro_exterior_width_med_px"] >= 5.
                  and (minimal["macro_exterior_to_interior_ratio"] or 0.) >= 2.2,
            vector=all(not root.findall(".//{*}image") for root in roots),
            xray=blue["xray_ribbon_count"] > 0 and bool(roots[1].findall(".//{*}g[@id='XRAY_CANONICAL']/{*}path")),
            timing=max(minimal["timing_ratio_vs_h12"], blue["timing_ratio_vs_h12"]) <= 1.25,
            mask=row["foreground_mask_ms"] < 15.)

    aggregate = {k: mean(r[k] for r in rows.values()) for k in ("legacy_h12_compat_iou", "foreground_mask_ms")}
    for s in STYLES:
        aggregate[s] = {k: mean(r[s][k] for r in rows.values() if r[s][k] is not None)
                        for k in rows[SCENES[0]][s] if k != "timing_samples_ms"
                        and any(r[s][k] is not None for r in rows.values())}
    aggregate["scenes_passing"] = {gate: sum(r["gates"][gate] for r in rows.values())
                                   for gate in rows[SCENES[0]]["gates"]}
    aggregate["xray_ribbon_total"] = sum(r[BLUE]["xray_ribbon_count"] for r in rows.values())
    save("h13a_summary.json", dict(scenes=rows, aggregate=aggregate, resvg_py=resvg_py.__version__,
         style_specs={s: get_npr_style_preset(s).to_dict() for s in STYLES},
         method="Arithmetic scene means. Warm median render_view on shared buffers and extracted layer. "
                "Foreground mask time uses the existing projected core, excluding distance fields and contour fitting. "
                "Exact vector PNGs use 3x Cairo coverage with premultiplied box averaging. "
                "Arch compares resvg exports against frozen resvg at darkness .24. Showcase masks use "
                "absolute mean RGB delta from paper >= .24, symmetric 1.5 px F1. Widths normalized to 800 px. "
                "Width and C1/C2 gates use macro exterior samples with pre-shift body thickness >= 14 px."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cv2.setNumThreads(4)
    if not args.summary_only:
        for scene in args.scenes:
            audit(scene, torch.device(args.device), args.repeats)
    if args.summary_only or set(args.scenes) == set(SCENES):
        summarize()
