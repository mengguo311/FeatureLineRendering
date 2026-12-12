"""Reproduce object-space botanical renders and paired wind measurements."""

import argparse
import json

import numpy as np
from PIL import Image, ImageOps

from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud
from brep_unified.botanical_line_assets import load_botanical_line_assets, ORGAN
from brep_unified.botanical_npr import BOTANICAL_NPR_PRESETS, stylize_botanical_cloud_npr
from brep_unified.cross_domain_npr import compute_voxel_light_field_gpu
from brep_unified.schema_and_io import (
    ROOT,
    load_brep_graph,
    load_gaussian_ply,
    RIM,
    TEXTURE,
)
from brep_unified.scene_loader import render_gaussian_cloud_gpu as raster, load_scene_bundle
from brep_unified.unified_clamping import load_anchor_bundle
from run_botanical_iter2_clamping import SPECIES, paths, asset_path
from iter3_evidence import plate, font
from brep_unified.botanical_wind_audit import measure_wind, save, temporal_frame, temporal_pair

OUT = ROOT / "outputs/botanical/iter3"
CACHE = ROOT / ".cache/botanical/iter3"
STYLES = tuple(BOTANICAL_NPR_PRESETS)
ABLATION = ("cotton_rose", "rubber_tree", "brassica", "bonsai")


def inputs(scene):
    source = load_scene_bundle(scene, 0, 1)
    checkpoint = ROOT / ".cache/iter2" / f"{scene}.graph.npz"
    if checkpoint.exists():
        graph = load_brep_graph(checkpoint)
    else:
        from scripts.run_opt_iter1_line_assets import inputs as perceive

        _, graph, _ = perceive(scene)
    ply, anchors = paths(scene)
    return (
        source,
        load_gaussian_ply(ply),
        graph,
        load_anchor_bundle(anchors),
        load_botanical_line_assets(asset_path(scene)),
    )


def render_static(scene):
    d = CACHE / scene
    d.mkdir(exist_ok=True, parents=True)
    b, cloud, graph, bundle, lines = inputs(scene)
    view = b.eval_views[0]
    light = compute_voxel_light_field_gpu(cloud)
    save(d / "input.png", raster(b.cloud, view)[0])
    data = {}
    for name in STYLES:
        styled, counts = stylize_botanical_cloud_npr(
            cloud, graph, bundle, lines, name, light, view, return_counts=True
        )
        paper = BOTANICAL_NPR_PRESETS[name].background
        save(d / f"{name}.png", raster(styled, view, paper)[0])
        data[name] = dict(counts=counts, violations=audit_botanical_dual_axis_cloud(styled, bundle))
    if scene in ABLATION:
        for tag, enabled in (("wash", ()), ("margin", (RIM,)), ("stem", set(ORGAN) - {TEXTURE})):
            styled = stylize_botanical_cloud_npr(
                cloud,
                graph,
                bundle,
                lines,
                STYLES[0],
                light,
                view,
                role_overrides={r: r in enabled for r in ORGAN},
            )
            save(d / f"{tag}.png", raster(styled, view, BOTANICAL_NPR_PRESETS[STYLES[0]].background)[0])
    (d / "styles.json").write_text(json.dumps(data, indent=2))


def specimen_crop(paths):
    """Fit one registered presentation crop to every supplied pose."""
    boxes = []
    for path in paths:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=int)
        h, w = rgb.shape[:2]
        background = np.median(rgb[0], axis=0)
        y, x = np.nonzero(np.max(np.abs(rgb - background), axis=2) > 22)
        if len(x):
            boxes.append((x.min(), y.min(), x.max() + 1, y.max() + 1))
    if not boxes:
        return (0, 0, w, h)
    left, top = np.min(boxes, axis=0)[:2]
    right, bottom = np.max(boxes, axis=0)[2:]
    margin = round(0.075 * max(right - left, bottom - top))
    return (max(0, left - margin), max(0, top - margin), min(w, right + margin), min(h, bottom + margin))


def matrix(filename, title, subtitle, scenes, headers, images):
    w, h, left = 420, 340, 155
    output, draw = plate(title, subtitle, headers, len(scenes), w, h, left)
    for row, scene in enumerate(scenes):
        y = 158 + row * (h + 12)
        draw.text((20, y + h // 2), scene.replace("_", " ").title(), font=font(19), fill="#214037")
        paths = images(scene)
        crop = specimen_crop([paths[0]])
        for col, path in enumerate(paths):
            with Image.open(path) as img:
                if path.stem != "fixed_inset":
                    img = img.crop(specimen_crop([path]) if path.stem == "hero_pose" else crop)
                img = ImageOps.contain(img, (w, h), Image.Resampling.LANCZOS)
                output.paste(
                    img, (left + col * (w + 12) + (w - img.width) // 2, y + (h - img.height) // 2)
                )
    output.save(OUT / filename)


def galleries():
    matrix(
        "botanical_iter3_6species_4style_npr_gallery.png",
        "Botanical plates",
        "Six specimens rendered with object-space pigments and Gaussian ink.",
        SPECIES,
        ("Input 3DGS", "Herbarium", "Gongbi", "Sumi-e", "Clamped impasto"),
        lambda s: [CACHE / s / f"{key}.png" for key in ("input", *STYLES)],
    )
    matrix(
        "botanical_iter3_organ_npr_ablation.png",
        "Drawing the specimen",
        "Each column adds one anatomical layer to the same watercolor surface.",
        ABLATION,
        ("Input", "Base wash", "+ Leaf margins", "+ Stems and folds", "+ Venation"),
        lambda s: [CACHE / s / f"{key}.png" for key in ("input", "wash", "margin", "stem", STYLES[0])],
    )


def run_wind(scene):
    from brep_unified.botanical_npr import botanical_ribbons
    from brep_unified.role_driven_npr import _join
    d = CACHE / scene
    b, cloud, graph, bundle, lines = inputs(scene)
    view = b.eval_views[0]
    showcase = {
        "cotton_rose": None,
        "rubber_tree": STYLES[0],
        "bonsai": STYLES[1],
        "brassica": STYLES[2],
    }
    measure_wind(scene, cloud, graph, bundle, lines, view, d,
                 json.loads((d / "styles.json").read_text()), showcase, hero=True)
    if scene in ABLATION:
        ink = botanical_ribbons(lines, BOTANICAL_NPR_PRESETS[STYLES[0]], view)
        save(
            d / "lines.png",
            raster(_join(list(ink.values())), view, BOTANICAL_NPR_PRESETS[STYLES[0]].background)[0],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=("all", "static", "galleries", "wind", "report"), default="all"
    )
    parser.add_argument("--species", nargs="+", choices=SPECIES, default=SPECIES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for species in args.species:
        if args.phase in ("static", "all"):
            render_static(species)
        if args.phase in ("wind", "all"):
            run_wind(species)
    if args.phase in ("all", "galleries", "report") or (
        args.phase == "static" and set(args.species) == set(SPECIES)
    ):
        galleries()
    if args.phase in ("all", "report"):
        from botanical_iter3_evidence import report

        report()
