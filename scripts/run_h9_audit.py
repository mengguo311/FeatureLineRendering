"""Stage H9 calibration-only freeze, native SVG parity, warm profile and paired photo scores.

Uses resvg-py 0.3.2 for independent rendering. The optional reference_weights
directory holds first-camera session._view_weights results from 41b2122.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_h8_independent_eval_matrix as h
from vec_spline3d_universal import npr_layered_renderer as renderer

OUT = ROOT / "outputs/h9_audit"
BASE = ROOT / "outputs/h8_independent_eval"
STYLES = ("arch_pen_wash", "eastern_baimiao_ink", "ligne_claire_cel", "technical_cad_xray")
MODES = ("vector", "hybrid_raster")
SCENES = ("lego", "scan65", "scan24", "drums")


def on_white(path):
    import resvg_py

    root = ET.parse(path).getroot()
    root.remove(root.find("./{*}rect[@id='PAPER_BACKGROUND']"))
    # Preserve all actual stroke colors and paper-colored halo knockouts.
    png = resvg_py.svg_to_bytes(
        svg_string=ET.tostring(root, encoding="unicode"), background="#ffffff", skip_system_fonts=True
    )
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def freeze(sc, device, detector_dir):
    _, sess, _, cams = h.setup(sc, device)
    checks = {}
    for index, cam in enumerate(cams[:1] if sc == "scan55" else cams):
        print(sc, cam.view_name, flush=True)
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=0.97)
        res = sess.get_image_space_layer(cam, geom, rgb)
        stem = sc + "_" + cam.view_name
        masks = {"h9_extraction": h._predictions(res)["hybrid_all_layers"]}
        if index == 0:
            legacy = h.output("reference_weights/" + sc + ".json")
            if legacy.is_file():
                old = h.read_json(legacy)
                new = sess._view_weights(cam, geom)
                ids = sess._drawable_backbone.curves
                checks["weights"] = dict(
                    drawable=len(ids),
                    max_abs_diff=max(abs(old.get(str(cid), 0.0) - new.get(cid, 0.0)) for cid in ids),
                )
            if detector_dir and sc in ("lego", "scan65"):
                external = h.layer._get_c2l50_boundary(detector_dir)
                if external is None:
                    raise ValueError("Missing requested C2L50 reference")
                v, u = np.indices(geom.depth.shape, dtype=np.float32)
                fields = [
                    h.layer._surface_ink(det, np.clip(rgb, 0.0, 1.0), u, v)
                    for det in (external, h.layer._get_c2l50_boundary(""))
                ]
                checks["detector_max_abs_diff"] = [float(abs(a - b).max()) for a, b in zip(*fields)]
        specs = [h.get_npr_style_preset(STYLES[0])]
        if not index and sc != "scan55":
            specs.append(h._build_equal_width_baseline_spec())
        if not index and sc in ("lego", "scan65"):
            specs.extend(h.get_npr_style_preset(name) for name in STYLES[1:])
        for spec in specs:
            prefix = (sc if not index else stem) + "_" + spec.name
            image, plan = sess.render_view(cam, spec, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
            if not index:
                h.save_image(prefix + ".png", h._u8(image))
            if spec.name in STYLES[1:]:
                continue
            ink = h._u8(renderer.render_plan_ink(plan))
            masks[spec.name + "_png"] = renderer.plan_ink_mask(ink)
            if not index:
                h.save_image(prefix + "_ink.png", ink)
            for mode in MODES[:1] if index or sc == "scan55" else MODES:
                path = h.output(prefix + ("_hybrid" if mode == MODES[1] else "") + ".svg")
                renderer.export_layered_npr_svg(path, plan, spec, allowed_root=OUT, svg_mode=mode)
                asset = on_white(path)
                masks[spec.name + "_" + mode] = renderer.plan_ink_mask(asset)
                if not index:
                    h.save_image(prefix + "_" + mode + ".png", asset)
                    # Count the source ribbons suppressed before SVG path splitting.
                    checks[spec.name + "_" + mode] = dict(
                        excluded_ribbons=sum(
                            not r.rasterize
                            for group in [
                                *plan.ribbons_by_category.values(),
                                plan.glint_ribbons,
                                plan.xray_ribbons,
                            ]
                            for r in group
                        ),
                        soft_ribbons=len(plan.soft_detail_ribbons),
                    )
        h._atomic_save_npz(h.output(stem + ".npz"), **masks)
    h.write_json(sc + "_checks.json", checks)


def read_rgb(path):
    with Image.open(path) as file:
        return np.asarray(file.convert("RGB"))


def parity(sc, style, baseline):
    prefix = sc + "_" + style
    old = baseline[sc][style]
    png = read_rgb(OUT / (prefix + "_ink.png"))
    mask = renderer.plan_ink_mask(png)
    rows = dict(
        h8=dict(
            png_vs_svg=old["png_vs_svg"],
            hidden_paths=old["hidden_paths"],
            svg_kib=old["svg_bytes"] / 1024,
            resvg=h.agreement(mask, renderer.plan_ink_mask(on_white(BASE / (prefix + ".svg")))),
        )
    )
    for suffix in (".png", "_ink.png"):
        delta = read_rgb(OUT / (prefix + suffix)).astype(int) - read_rgb(BASE / (prefix + suffix))
        rows["h7_changed_pixels" + suffix] = int(np.count_nonzero(delta.any(axis=2)))
    for mode in MODES:
        svg = OUT / (prefix + ("_hybrid" if mode == MODES[1] else "") + ".svg")
        root = ET.parse(svg).getroot()
        data = on_white(svg)
        np.testing.assert_array_equal(data, read_rgb(OUT / (prefix + "_" + mode + ".png")))
        ids = [node.get("id") for node in root.iter() if "id" in node.attrib]
        assert len(set(ids)) == len(ids)
        assert len(root.findall(".//{*}image")) == int(mode == MODES[1])
        paths = root.findall(".//{*}path")
        discrete = [p for p in paths if p.get("data-source") == "image_space_depth"]
        assert all("data-rasterized" in p.attrib for p in discrete)
        hidden = sum(p.get("data-rasterized") == "0" for p in paths)
        assert not hidden
        rows[mode] = dict(
            png_vs_svg=h.agreement(mask, renderer.plan_ink_mask(data)),
            svg_kib=svg.stat().st_size / 1024,
            reduction_pct=100 * (1 - svg.stat().st_size / old["svg_bytes"]),
            paths=len(paths),
            hidden_paths=hidden,
        )
    return rows


def independent(sc):
    archived = h.read_json(BASE / (sc + "_scores.json"))
    views = {}
    for i, cam in enumerate(h.calibration(sc)[2]):
        print("score", sc, cam.view_name, flush=True)
        name = sc + "_" + cam.view_name + ".npz"
        with np.load(OUT / name, allow_pickle=False) as data:
            masks = dict(data)
        with np.load(BASE / name, allow_pickle=False) as data:
            masks["h7_extraction"] = data[h.H7]
        if not i:
            for style in (STYLES[0], "baseline_equal_width"):
                masks[style + "_h7_png"] = renderer.plan_ink_mask(
                    read_rgb(BASE / (sc + "_" + style + "_ink.png"))
                )
                masks[style + "_h8_svg"] = renderer.plan_ink_mask(
                    on_white(BASE / (sc + "_" + style + ".svg"))
                )
        photo, _, source = h.photo(sc, cam)
        refs = {
            h.A: h.cached(sc, cam.view_name),
            h.B: h.original_detector(photo),
            h.C: h.independent_canny(photo),
        }
        scores = {}
        for tag, target in refs.items():
            dt = h.distance_transform_edt(~target)
            scores[tag] = {k: h.score_projected_edges(m, target, dt) for k, m in masks.items()}
        views[cam.view_name] = dict(
            photo=source,
            photo_sha256=h.digest(photo),
            scores=scores,
            changed_extraction_pixels=int(np.count_nonzero(masks["h7_extraction"] != masks["h9_extraction"])),
        )
    means = {}
    for tag in refs:
        rows = [v["scores"][tag] for v in views.values()]
        f1 = {
            k: float(np.mean([r[k]["f1_2_5px_pct"] for r in rows]))
            for k in set.intersection(*(set(r) for r in rows))
        }
        means[tag] = {
            **dict(sorted(f1.items())),
            "archived_h7": archived["means"][tag][h.H7]["f1_2_5px_pct"],
            "extraction_delta_pp": f1["h9_extraction"] - f1["h7_extraction"],
            "vector_minus_png_pp": f1["arch_pen_wash_vector"] - f1["arch_pen_wash_png"],
            "vector_minus_h7_extraction_pp": f1["arch_pen_wash_vector"] - f1["h7_extraction"],
        }
    return dict(held_views=len(views), means_f1_pct=means, views=views)


def score():
    import resvg_py

    result = dict(
        baseline="H8 41b2122, H7 selection",
        renderer="resvg-py " + resvg_py.__version__,
        protocol=dict(
            parity="Native SVG rasterization on white with paper rectangle removed, 8-bit mean darkness >= 24%, 1.5 px F1. H8 original and resvg scores included.",
            independent="H8 2.5 px whole-frame F1. Same references for all predictions. Extraction includes discrete lines before visibility and styling. Delivered masks use final composites.",
            png_choice="2a. Preserve continuous PNG. Candidate 2b is the PNG obtained by rendering the editable vector plan with resvg. Its delivered scores are the vector column.",
            timings="One warmup and three synchronized H8 runs. Includes preparation through vector SVG export. Excludes session construction and file encoding of the PNG.",
        ),
        scenes={},
    )
    baseline = h.read_json(BASE / "diagnostics.json")["parity"]
    for sc in SCENES:
        entry = dict(
            checks=h.read_json(OUT / (sc + "_checks.json")),
            parity={style: parity(sc, style, baseline) for style in (STYLES[0], "baseline_equal_width")},
            independent=independent(sc),
        )
        if sc in h.ORBIT:
            old, new = [h.read_json(d / (sc + "_profile.json"))["median_ms"] for d in (BASE, OUT)]
            entry["latency"] = {
                "h8_ms": old,
                "h9_ms": new,
                "weights_speedup": old["_view_weights"] / new["_view_weights"],
                "end_to_end_saved_ms": old["end_to_end"] - new["end_to_end"],
            }
        result["scenes"][sc] = entry
    h.write_json("H8_H9_comparison.json", result)

    plates(result)


def plate(filename, title, subtitle, labels, rows, width, height):
    gap, margin, pitch = 16, 36, height + 78
    w = 2 * margin + (width + gap) * len(labels) - gap
    image = Image.new("RGB", (w, 192 + len(rows) * pitch), "#e8eef1")
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size, color="#172f42", bold=True):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
        draw.text((x, y), label, font=font, fill=color)

    draw.rectangle((0, 0, w, 116), fill="#172f42")
    text(margin, 14, title, 38, "white")
    text(margin, 68, subtitle, 24, "#c2e6e3", False)
    for col, label in enumerate(labels):
        text(margin + col * (width + gap), 131, label, 27, "#006d68")
    for row, panels in enumerate(rows):
        for col, (tile, caption) in enumerate(panels):
            x, y = margin + col * (width + gap), 178 + row * pitch
            thumbnail = Image.fromarray(tile)
            scale = min(width / thumbnail.width, height / thumbnail.height)
            size = (round(thumbnail.width * scale), round(thumbnail.height * scale))
            thumbnail = thumbnail.resize(size, Image.Resampling.LANCZOS)
            draw.rectangle((x, y, x + width - 1, y + height + 48), fill="white")
            image.paste(thumbnail, (x + (width - size[0]) // 2, y + (height - size[1]) // 2))
            text(x + 12, y + height + 8, caption, 21)
    h.save_image(filename, np.asarray(image))


def plates(result):
    rows = []
    for sc in SCENES:
        prefix = sc + "_arch_pen_wash_"
        png, svg = [read_rgb(OUT / (prefix + s + ".png")) for s in ("ink", "vector")]
        a, b = map(renderer.plan_ink_mask, (png, svg))
        diff = np.full_like(png, 255)
        diff[a & b], diff[a & ~b], diff[b & ~a] = (66, 77, 83), (223, 54, 35), (11, 90, 217)
        stats = result["scenes"][sc]["parity"][STYLES[0]]
        new = stats["vector"]
        match = new["png_vs_svg"]
        rows.append(
            [
                (png, f"{sc}    /    {a.sum():,} ink pixels"),
                (
                    svg,
                    f"{new['svg_kib']:.0f} KiB    /    {new['reduction_pct']:.1f}% smaller    /    {new['hidden_paths']} hidden paths",
                ),
                (diff, f"Exact IoU  {match['exact_iou']:.2%}    /    F1  {match['f1']:.2%}"),
            ]
        )
    plate(
        "h9_svg_vs_png_parity.png",
        "H9    /    Arch Pen & Wash on white",
        "Darkness ≥ 24%     /     Red PNG only, blue SVG only, gray shared     /     F1 at 1.5 px",
        ["PNG ink", "Editable SVG", "Pixel disagreement"],
        rows,
        800,
        800,
    )
    boxes = {"lego": (248, 245, 536, 533), "scan65": (160, 191, 448, 479), "scan55": (129, 144, 417, 432)}

    def crop(sc, name):
        x, y, x1, y1 = boxes[sc]
        return read_rgb(OUT / (sc + "_" + name + ".png"))[y:y1, x:x1]

    rows = [
        [(crop(sc, style), f"{sc}    /    {caption}") for style in STYLES]
        for sc, caption in [("lego", "Cab and studs"), ("scan65", "Eye sockets and nasal cavity")]
    ]
    plate(
        "h9_lego_scan65_styles_zoom.png",
        "H9    /    Surface detail across four styles",
        "Matched 288 × 288 pixel crops at 2×     /     Continuous surface ink beneath the visible ribbons",
        ["Arch Pen & Wash", "Eastern Baimiao Ink", "Ligne Claire Cel", "Technical CAD X-ray"],
        rows,
        576,
        576,
    )
    rows = [[(crop(sc, STYLES[0] + "_" + mode), sc) for mode in ("ink", "vector")] for sc in boxes]
    plate(
        "h9_detail_options.png",
        "H9    /    Choosing the PNG detail pass",
        "Identical crops at 3×     /     White canvas     /     Arch Pen & Wash",
        ["2a    Continuous ink", "2b    Rasterized vector plan"],
        rows,
        864,
        864,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "score", "profile"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scenes", nargs="+", choices=SCENES + ("scan55",), default=SCENES + ("scan55",))
    parser.add_argument("--detector-dir")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    with patch.object(h, "OUT", OUT):
        if args.phase == "score":
            score()
        for sc in args.scenes:
            if args.phase == "freeze":
                freeze(sc, device, args.detector_dir)
            elif args.phase == "profile" and sc in h.ORBIT:
                h.profile(sc, device)


if __name__ == "__main__":
    main()
