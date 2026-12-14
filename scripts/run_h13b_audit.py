"""Read-only held-out portfolio audit. Only phase_b2 receives generated files."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage.metrics import structural_similarity
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h13a_audit import BASE, SCENES, ARCH, calibration, raster, iou, parity
from vec_spline3d_universal.multiview_detail_field import MultiviewDetailField
from vec_spline3d_universal.npr_layered_renderer import (
    PersonalizedNPRSceneSession, ImageSpaceLineConfig, export_layered_npr_svg, plan_ink_mask)
from vec_spline3d_universal.npr_style_spec import H13_PORTFOLIO_PRESET_ORDER, get_npr_style_preset
from vec_spline3d_universal.schema import resolve_safe_path, _atomic_output, CurveNetwork3D

OUT = resolve_safe_path(BASE/"h13_audit/phase_b2", [ROOT])
sys.path.append(str(resolve_safe_path(OUT/"deps", [OUT])))
STYLES = (ARCH, *H13_PORTFOLIO_PRESET_ORDER)
TITLES = ("H12 Arch (Compat)", "01 Minimal Graphic", "02 Noir Ink", "03 American Comic",
          "04 Ligne Claire", "06 Swiss Risograph", "07 Blueprint X-Ray", "08 Arch Wash v2")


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


def compare(png, svg, paper):
    a, b = (np.asarray(img, np.float32)/255. for img in (png, svg))
    def region(im):
        # Local painted support includes thin lines and dilute wash but excludes grid lines.
        contrast = abs(im-np.float32(paper)).mean(2)
        return cv2.GaussianBlur(contrast, (0, 0), 2.)
    left, right = region(a), region(b)
    return dict(png_svg_rgb_mae=float(abs(a-b).mean()), png_svg_fg_region_iou=iou(left >= .02, right >= .02),
                region_iou_at_04=iou(left >= .04, right >= .04),
                **parity(png, svg, paper))


def signature(plan, svg_path):
    surface = plan.surface_paint_plan
    if surface is None:
        return {}
    ribbons = [r for group in plan.ribbons_by_category.values() for r in group]+plan.soft_detail_ribbons
    material = "MATERIAL_ALBEDO_EDGE"
    if surface.mode == "noir_shadow_mass":
        return dict(shadow_fg_fraction=surface.shadow_fg_fraction,
                    highlight_ribbon_count=sum(r.layer_tag == "SURFACE_HIGHLIGHT" for r in ribbons),
                    g4_g5_count=sum(r.cole_category in (material, "SHADING_DETAIL_LINE") for r in ribbons))
    if surface.mode == "comic_halftone":
        return dict(halftone_count=surface.halftone_count,
                    halftone_dot_count=len(ET.parse(svg_path).findall(".//{*}circle")),
                    color_island_count=sum(p.layer_id == "COMIC_COLOR" for p in surface.shapes),
                    shadow_fg_fraction=surface.shadow_fg_fraction)
    if surface.mode == "cel_flat_islands":
        widths = np.concatenate([r.width_px for r in ribbons])
        return dict(stroke_width_cv=float(widths.std()/widths.mean()),
                    color_island_count=sum(p.layer_id == "CEL_COLOR" for p in surface.shapes))
    if surface.mode == "risograph_duotone":
        inks = {node.get("fill") for node in ET.parse(svg_path).iter() if node.get("fill", "").startswith("#")}
        return dict(c5_line_count=sum(r.cole_category == material for r in ribbons),
                    halftone_count=surface.halftone_count, unique_ink_palette_count=len(inks))
    return dict(wash_shape_count=sum(p.layer_id == "ARCH_WASH" for p in surface.shapes),
                overstroke_count=plan.overstroke_count)


def footprint(element, width, height):
    """Rasterize just one path or isolated pigment group on transparent paper."""
    import resvg_py
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width), height=str(height))
    root.append(element)
    data = resvg_py.svg_to_bytes(svg_string=ET.tostring(root, encoding="unicode"), skip_system_fonts=True)
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))[..., 3] >= 128


def plate_fractions(root):
    """Measure registered solid plates before compositing the two inks."""
    size = root.get("width"), root.get("height")
    fg = footprint(root.find(".//{*}clipPath[@id='FOREGROUND']/{*}path"), *size)
    fractions = {}
    for ink in ("VERMILION", "INDIGO"):
        group = root.find(f".//{{*}}g[@data-layer='{ink}']")
        pigment = ET.Element("g")
        pigment.extend(group)
        fractions[ink.lower()+"_fg_fraction"] = float(footprint(pigment, *size)[fg].mean())
    return fractions


def coverage(view, geom, layer, surface):
    """Reconstruct the previous foreground and measure both palette footprints."""
    from vec_spline3d_universal.boundary_ownership import foreground_mask, _exterior_confidence
    from vec_spline3d_universal.surface_paint_plan import polygon_regions, _path

    old, isolated = foreground_mask(view, geom, None, layer.fg_core_mask)
    h, w = old.shape
    if isolated:
        support = geom.alpha >= .42
    else:
        support = layer.fg_core_mask & (layer.backbone_cov_mask | (layer.soft_detail_ink > .12))
        # Frozen H13-B peripheral-sheet heuristic, before paint and ink split.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(old.astype(np.uint8))
        if n > 2:
            confidence = _exterior_confidence(old, geom.depth)
            main = 1+stats[1:, cv2.CC_STAT_AREA].argmax()
            for i in range(1, n):
                x, y, dx, dy, _ = stats[i]
                if i != main and min(x, y, w-x-dx, h-y-dy) <= .04*min(h, w):
                    m = labels == i
                    if np.median(geom.dc_rgb[m]) > .85 and (confidence[m] >= .55).mean() < .05:
                        old[m] = False
    scale = max(h, w)/800.
    rings = [r for region in polygon_regions(old, scale, 6*scale**2) for r in region]

    def measure(mask, paths):
        painted = footprint(ET.Element("path", d=_path(paths), **{"fill-rule": "evenodd"}), w, h)
        return dict(mask_pixels=int(mask.sum()), paint_fg=float(mask[support].mean()),
                    painted=float(painted[support].mean()), clip_recall=float(painted[mask].mean()))
    return dict(support_pixels=int(support.sum()), isolated=isolated, before=measure(old, rings),
                after=measure(surface.fg_mask, surface.shapes[0].rings))


def comic_zoom(svg_path, shape, size=208):
    """Find a shared crop containing both dot sizes."""
    root = ET.parse(svg_path)
    scores = []
    for tier in ("MID", "DEEP"):
        group = root.find(f".//{{*}}g[@data-layer='COMIC_HALFTONE_{tier}']")
        centers = np.zeros(shape, np.float32)
        for circle in group:
            x, y = (round(float(circle.get(k))) for k in ("cx", "cy"))
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                centers[y, x] = 1.
        scores.append(cv2.boxFilter(centers, -1, (size, size), borderType=cv2.BORDER_CONSTANT))
    mid, deep = scores
    # The large dots overprint the small dots at the same centres.
    score = np.maximum(mid-deep, 0.)*deep
    m = size//2
    y, x = np.unravel_index(score[m:-m, m:-m].argmax(), score[m:-m, m:-m].shape)
    return list(map(int, (x, y, x+size, y+size)))


def audit(scene, device, styles=STYLES):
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
    row = dict(primary_view=name, training_camera_hash=field.training_camera_hash)
    if set(styles) != set(STYLES):
        old = json.loads(path(f"{scene}/metrics.json").read_text())
        if any(row[k] != old[k] for k in row):
            raise ValueError("Camera manifest changed")
        row = old
    for style in styles:
        spec = get_npr_style_preset(style)
        image, plan = session.render_view(view, spec, geom_buf=geom, sh_rgb_buf=rgb, supersample=3)
        png = Image.fromarray((image.clip(0., 1.)*255.+.5).astype(np.uint8))
        save(f"{scene}/{style}.png", png)
        svg_path = export_layered_npr_svg(path(f"{scene}/{style}.svg"), plan, spec, allowed_root=OUT)
        svg, images = raster(svg_path)
        save(f"{scene}/{style}_resvg.png", svg)
        metrics = row[style] = dict(svg_image_tag_count=images, **signature(plan, svg_path))
        if spec.surface_paint_mode == "comic_halftone":
            row["roi_xyxy"] = comic_zoom(svg_path, geom.depth.shape)
            row["coverage"] = coverage(view, geom, session.get_image_space_layer(view, geom, rgb),
                                       plan.surface_paint_plan)
        if style == ARCH:
            ref = resolve_safe_path(BASE/f"hybrid_3d_is_{scene}/{scene}_{name}_hybrid_arch.svg", [BASE])
            frozen, _ = raster(ref)
            metrics.update(byte_identical=ref.read_bytes() == svg_path.read_bytes(),
                           iou=iou(plan_ink_mask(np.asarray(frozen)), plan_ink_mask(np.asarray(svg))))
        else:
            metrics.update(compare(png, svg, spec.paper_rgb))
        print(scene, style, metrics, flush=True)
    save(f"{scene}/metrics.json", row)
    plates(scene, row)


def panel(name, images, titles):
    w, h = images[0].size
    canvas = Image.new("RGB", (4*w+15, 2*h+104), "#202936")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 22)
    for i, (im, title) in enumerate(zip(images, titles)):
        x, y = i%4*(w+5), i//4*(h+52)
        canvas.paste(im, (x, y+52))
        draw.text((x+16, y+12), title, font=font, fill="white")
    save(name, canvas)


def plates(scene, row):
    def load(s):
        return Image.open(path(f"{scene}/{s}.png")).convert("RGB")
    base = f"plates/h13b_{scene}_"
    images = [load(s) for s in STYLES]
    panel(base+"portfolio_full.png", images, TITLES)
    zoom = [im.crop(row["roi_xyxy"]).resize((624, 624), Image.Resampling.LANCZOS) for im in images]
    panel(base+"portfolio_zoom.png", zoom, TITLES)
    panel(base+"svg_parity.png", [load(s+suffix) for s in STYLES[2:6] for suffix in ("", "_resvg")],
          [title+"  /  "+label for title in TITLES[2:6] for label in ("PNG", "resvg")])


def distances(tiles):
    result = {}
    styles = H13_PORTFOLIO_PRESET_ORDER
    for mode in ("rgb", "gray"):
        a = np.asarray(tiles, np.float32)/255.
        if mode == "gray":
            a = a @ np.float32([.299, .587, .114])
        matrices = {}
        for metric in ("l1", "one_minus_ssim"):
            m = np.zeros((7, 7))
            for i, j in zip(*np.triu_indices(7, 1)):
                if metric == "l1":
                    d = np.abs(a[:, i]-a[:, j]).mean()
                else:
                    d = np.mean([1.-structural_similarity(x, y, data_range=1.,
                                 channel_axis=-1 if mode == "rgb" else None)
                                 for x, y in zip(a[:, i], a[:, j])])
                m[i, j] = m[j, i] = d
            i, j = min(zip(*np.triu_indices(7, 1)), key=lambda pair: m[pair])
            matrices[metric] = dict(matrix=m.tolist(), minimum=m[i, j], pair=[styles[i], styles[j]])
        result[mode] = matrices
    return result


def summarize():
    import resvg_py
    rows = {s: json.loads(path(f"{s}/metrics.json").read_text()) for s in SCENES}
    sheet = Image.new("RGB", (80+7*133, 32+10*133), "#202936")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 11)
    for j, title in enumerate(TITLES[1:]):
        draw.text((82+133*j, 9), title, font=font, fill="white")
    tiles = []
    for i, (scene, row) in enumerate(rows.items()):
        tiles.append([])
        for style in H13_PORTFOLIO_PRESET_ORDER:
            images = [Image.open(path(f"{scene}/{style}{suffix}.png")).convert("RGB")
                      for suffix in ("", "_resvg")]
            root = ET.parse(path(f"{scene}/{style}.svg")).getroot()
            if (root.get("data-scene"), root.get("data-view"), root.get("data-style")) != (
                    scene, row["primary_view"], style) or not root.findall(".//{*}path"):
                raise ValueError(f"Incorrect SVG for {scene}/{style}")
            if style == "swiss_risograph":
                row[style].update(plate_fractions(root))
            row[style].update(compare(*images, get_npr_style_preset(style).paper_rgb),
                              svg_image_tag_count=len(root.findall(".//{*}image")))
        save(f"{scene}/metrics.json", row)
        y = 32+i*133
        draw.text((10, y+55), scene, font=font, fill="white")
        for j, style in enumerate(H13_PORTFOLIO_PRESET_ORDER):
            im = Image.open(path(f"{scene}/{style}.png")).convert("RGB")
            tile = ImageOps.pad(im, (128, 128), method=Image.Resampling.LANCZOS, color="#d9dce1")
            sheet.paste(tile, (80+j*133, y))
            tiles[-1].append(np.asarray(tile))
        compat, minimal, noir, comic, cel, riso, blue, arch = [row[s] for s in STYLES]
        row["gates"] = dict(
            legacy=compat["byte_identical"] and compat["iou"] == 1.,
            parity=all(m["svg_image_tag_count"] == 0 and m["png_svg_rgb_mae"] <= .005
                       and m["png_svg_fg_region_iou"] >= .985 and m["png_svg_ink_f1_1_5px"] >= .99
                       for m in (minimal, noir, comic, cel, riso, blue, arch)),
            noir=.28 <= noir["shadow_fg_fraction"] <= .52 and noir["highlight_ribbon_count"] > 0
                 and noir["g4_g5_count"] == 0,
            comic=comic["halftone_count"] == 2 and comic["halftone_dot_count"] > 0
                  and comic["color_island_count"] > 0 and .10 <= comic["shadow_fg_fraction"] <= .22
                  and comic["png_svg_rgb_mae"] <= .004 and comic["png_svg_fg_region_iou"] >= .99
                  and comic["png_svg_ink_f1_1_5px"] >= .995,
            cel=cel["color_island_count"] > 0,
            riso=riso["c5_line_count"] == 0 and riso["unique_ink_palette_count"] <= 3
                 and riso["halftone_count"] > 0,
            arch=arch["wash_shape_count"] > 0 and arch["overstroke_count"] > 0)
    save("plates/h13b_thumbnails_128px_color.png", sheet)
    save("plates/h13b_thumbnails_128px_gray.png", ImageOps.grayscale(sheet))
    aggregate = {s: {k: float(np.mean([row[s][k] for row in rows.values()]))
                     for k in rows[SCENES[0]][s]} for s in STYLES}
    aggregate["scenes_passing"] = {k: sum(row["gates"][k] for row in rows.values())
                                   for k in rows[SCENES[0]]["gates"]}
    aggregate[ARCH]["byte_identical"] = all(row[ARCH]["byte_identical"] for row in rows.values())
    portfolio = [r[s] for r in rows.values() for s in H13_PORTFOLIO_PRESET_ORDER]
    aggregate["coverage"] = {
        phase: {key: float(np.mean([r["coverage"][phase][key] for r in rows.values()]))
                for key in ("paint_fg", "painted", "clip_recall")}
        for phase in ("before", "after")}
    comics = [row["american_comic_halftone"] for row in rows.values()]
    aggregate["comic_range"] = {key: [min(m[key] for m in comics), max(m[key] for m in comics)]
                                for key in comics[0]}
    aggregate["portfolio"] = dict(
        export_count=len(portfolio), image_tags=sum(m["svg_image_tag_count"] for m in portfolio),
        max_mae=max(m["png_svg_rgb_mae"] for m in portfolio),
        min_region_iou=min(m["png_svg_fg_region_iou"] for m in portfolio),
        min_ink_f1=min(m["png_svg_ink_f1_1_5px"] for m in portfolio),
        counts={s: {k: sum(r[s][k] for r in rows.values()) for k in rows[SCENES[0]][s]
                    if k.endswith("_count") and k != "unique_ink_palette_count"} for s in STYLES})
    matrices = distances(tiles)
    index = H13_PORTFOLIO_PRESET_ORDER.index("american_comic_halftone")
    aggregate["comic_thumbnail_l1"] = {
        mode: {style: metrics["l1"]["matrix"][index][i] for i, style in enumerate(H13_PORTFOLIO_PRESET_ORDER)
               if i != index} for mode, metrics in matrices.items()}
    save("h13b2_summary.json", dict(scenes=rows, aggregate=aggregate, resvg_py=resvg_py.__version__,
         thumbnail_style_order=H13_PORTFOLIO_PRESET_ORDER, thumbnail_distances=matrices,
         style_specs={s: get_npr_style_preset(s).to_dict() for s in STYLES},
         method="Arithmetic scene means. Legacy compares SVG bytes and resvg darkness masks. "
                "Native resvg vs 3x Cairo with box averaging, normalized RGB MAE. Region IoU uses "
                "mean absolute RGB paper contrast smoothed at sigma 2px >= .02, also reported at .04. Raw ink IoU and "
                "symmetric 1.5px F1 use absolute mean RGB delta from paper >= .24. "
                "Coverage support is alpha >= .42 for isolated scenes and projected core intersecting visible "
                "backbone or detail > .12 for opaque views. Painted coverage measures palette base path alpha "
                ">= .5 in resvg. Before uses the H13-B mask and contour settings. "
                "Distances average 10 corresponding 128px tile pairs with common neutral padding."))
    print(json.dumps(aggregate, indent=2))
    if min(aggregate["scenes_passing"].values()) < len(rows):
        raise SystemExit("One or more portfolio checks failed. See h13b2_summary.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=STYLES)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if resolve_safe_path(args.out_dir, [OUT]) != OUT:
        parser.error("This audit writes only to outputs/h13_audit/phase_b2")
    cv2.setNumThreads(4)
    if not args.summary_only:
        for scene in args.scenes:
            audit(scene, torch.device(args.device), args.styles)
    if args.summary_only or set(args.scenes) == set(SCENES):
        summarize()
