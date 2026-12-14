"""Isolated H10 training-only audit and matched-camera ablations."""

from __future__ import annotations

import argparse
import fcntl
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_h10_phase_a_audit as phase_a
from scripts.run_canonical_shape_experiment import _load_scene_and_base_network
from vec_spline3d_universal.canonical_contract import is_certified_structural_anchor
from vec_spline3d_universal.canonical_generalized_proposals import structure_counts
from vec_spline3d_universal.schema import CurveNetwork3D, _atomic_output, resolve_safe_path

OUT = resolve_safe_path(ROOT / "outputs/h10_audit/phase_c", [ROOT])
SCENES = ("drums", "lego", "scan40", "scan37", "chair", "scan24", "ficus", "scan55", "scan63", "scan65")


def run(scene, device, cache):
    if scene not in SCENES:
        raise ValueError("Unregistered audit input")
    torch.cuda.set_device(device)
    cv2.setNumThreads(1)
    dest = resolve_safe_path(OUT / scene, [OUT])
    phase_a.audit(scene, cache, device, destination=dest)
    stage = CurveNetwork3D.load_package(dest / "stage6")
    print(scene, stage.metadata["canonical_shape_optimization"]["h10_proposal_audit"], flush=True)


COLORS = {
    "circles_arcs": (20, 87, 222),
    "coaxial_stacks": (20, 87, 222),
    "frames_rects_boxes": (215, 36, 49),
    "beams_rails": (0, 143, 79),
    "legacy": (230, 117, 6),
}


def save_png(path, image):
    with _atomic_output(resolve_safe_path(path, [OUT])) as out:
        Image.fromarray(image).save(out, format="PNG")


def write_json(path, report):
    with _atomic_output(resolve_safe_path(path, [OUT])) as out:
        out.write(json.dumps(report, indent=2, allow_nan=False).encode())


def plate(scene, camera, kind, labels, images):
    w, h = images[0].shape[1], images[0].shape[0]
    margin = 20
    canvas = Image.new("RGB", (margin + (w + margin) * len(labels), h + 130), "#eef2f5")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
    text = ImageFont.truetype("DejaVuSans.ttf", 21)
    draw.text(
        (margin, 16), f"{scene}    /    {camera}    /    {kind.replace('_', ' ')}", font=font, fill="#152d42"
    )
    if len(labels) == 4:
        for i, (key, label) in enumerate(
            zip(
                ("circles_arcs", "frames_rects_boxes", "beams_rails", "legacy"),
                ("Circles and arcs", "Frames and boxes", "Beams and rails", "Legacy"),
            )
        ):
            x = margin + w * 2 + i * w // 2
            draw.rectangle((x, 21, x + 16, 37), fill=COLORS[key])
            draw.text((x + 26, 15), label, font=text, fill="#152d42")
    for i, (label, array) in enumerate(zip(labels, images)):
        x = margin + (w + margin) * i
        draw.text((x, 66), label, font=font, fill="#234860")
        im = Image.fromarray(array)
        canvas.paste(im, (x, 106))
    save_png(OUT / "plates" / f"{scene}_{kind}.png", np.asarray(canvas))


def project(x, cam):
    xyz = x @ cam.w2c[:3, :3].T + cam.w2c[:3, 3]
    uv = xyz[:, :2] / np.maximum(xyz[:, 2:], 1.0e-8) * [cam.fx, cam.fy] + [cam.cx, cam.cy]
    return uv, xyz[:, 2]


def camera_for(net, bundle):
    """Select a training pose with high visible anchor coverage."""
    anchors = [c for c in net.curves.values() if is_certified_structural_anchor(c)]
    if not anchors:
        return bundle.train_views[0]
    xyz = np.vstack([c.evaluate(15)[1] for c in anchors])

    def score(v):
        uv, z = project(xyz, v)
        x, y = np.rint(uv).astype(int).T
        inside = (x >= 0) & (y >= 0) & (x < v.width) & (y < v.height) & (z > 0)
        return int((abs(v.depth[y[inside], x[inside]] - z[inside]) < 3 * bundle.median_pixel_scale).sum())

    return max(bundle.train_views, key=score)


def geometry(net, cam, session, geom, p, overlay=False):
    """Same native width, visibility and sampling for all stages. No image-space ink."""
    ss = 3
    canvas = np.full((ss * cam.height, ss * cam.width, 3), 255, np.uint8)
    marked = canvas.copy() if overlay else None
    curves = sorted(net.curves.values(), key=is_certified_structural_anchor)
    pts = [c.evaluate(max(5, int(np.ceil(c.arc_length() / (0.5 * p))) + 1))[1] for c in curves]
    x = np.vstack(pts)
    uv, z = project(x, cam)
    occluded, _ = session.hr.compute_point_occlusion_and_ndotv(x, cam, geom)
    good = ~occluded & (z > 0) & (uv >= 0).all(1) & (uv < [cam.width, cam.height]).all(1)
    xy = np.rint(ss * uv).astype(np.int32)
    offset = 0
    for c, samples in zip(curves, pts):
        end = offset + len(samples)
        ids = np.flatnonzero(good[offset:end]) + offset
        offset = end
        if len(ids) < 2:
            continue
        anchor = is_certified_structural_anchor(c)
        color = COLORS[c.metadata.get("proposal_family", "legacy")] if anchor else (170, 176, 181)
        for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            if len(run) >= 2:
                cv2.polylines(canvas, [xy[run]], False, (23, 30, 38), ss, cv2.LINE_AA)
                if overlay:
                    cv2.polylines(marked, [xy[run]], False, color, 2 * ss if anchor else ss, cv2.LINE_AA)
    return [im for im in (canvas, marked) if im is not None]


def render(scene, device):
    import resvg_py
    from scripts.run_h8_independent_eval_matrix import agreement
    from scripts.run_h9_audit import on_white
    from scripts.run_hybrid_3d_image_space_experiment import _render_camera, _u8
    from scripts.run_personalized_npr_showcase import _build_equal_width_baseline_spec
    from vec_spline3d_universal import npr_layered_renderer as renderer
    from vec_spline3d_universal.npr_style_spec import get_npr_style_preset

    torch.cuda.set_device(device)
    cv2.setNumThreads(1)
    dest = resolve_safe_path(OUT / scene, [OUT])
    bundle, package, _ = _load_scene_and_base_network(scene, device, training_only=True)
    if bundle.eval_views:
        raise ValueError("Expected training split only")
    p = bundle.median_pixel_scale
    stage = CurveNetwork3D.load_package(dest / "stage6")
    cam = _render_camera(camera_for(stage, bundle))
    print(scene, cam.view_name, flush=True)
    old = CurveNetwork3D.load_package(ROOT / f"outputs/cole_2008_graded_{scene}/graded_network")
    graded = CurveNetwork3D.load_package(dest / "cole")
    images = []
    stats = {}
    for tag, net in (("h9", old), ("h10", graded)):
        session = renderer.PersonalizedNPRSceneSession(
            net, bundle.surface_ply_path, bundle.train_views, device, hybrid_image_space=True
        )
        geom, rgb = session.prepare_view_buffers(cam, bg_val=0.97)
        stats[tag] = {}
        for style in (get_npr_style_preset("arch_pen_wash"), _build_equal_width_baseline_spec()):
            image, plan = session.render_view(cam, style, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
            stem = tag + "_" + style.name
            save_png(dest / (stem + ".png"), _u8(image))
            path = dest / (stem + ".svg")
            renderer.export_layered_npr_svg(path, plan, style, allowed_root=OUT, svg_mode="vector")
            root = ET.parse(path).getroot()
            count = len(root.findall(".//{*}image"))
            if count:
                raise RuntimeError("Embedded image in vector export")
            ink = _u8(renderer.render_plan_ink(plan))
            save_png(dest / (stem + "_ink.png"), ink)
            raster = np.asarray(
                Image.open(
                    io.BytesIO(
                        resvg_py.svg_to_bytes(
                            svg_string=ET.tostring(root, encoding="unicode"), skip_system_fonts=True
                        )
                    )
                ).convert("RGB")
            )
            save_png(dest / (stem + "_vector.png"), raster)
            stats[tag][style.name] = dict(
                image_elements=count,
                paths=len(root.findall(".//{*}path")),
                **agreement(renderer.plan_ink_mask(ink), renderer.plan_ink_mask(on_white(path))),
            )
            if style.name == "arch_pen_wash":
                images.append(_u8(image))
                if tag == "h10":
                    images.append(raster)
        if tag == "h9":
            del session
    pre = CurveNetwork3D.load_package(dest / "pre_g1")
    survived = phase_a.survival(pre, session._drawable_backbone)
    if survived[0] != survived[1]:
        raise RuntimeError("Live renderer lost anchors")
    (OUT / "plates").mkdir(exist_ok=True)
    plate(
        scene,
        cam.view_name,
        "hybrid_ablation",
        ["H9 hybrid", "H10 hybrid", "H10 vector SVG  /  resvg"],
        images,
    )
    old_stage = CurveNetwork3D.load_package(
        ROOT / f"outputs/personalized_npr_stage6_purified_{scene}/stage6_network"
    )
    static = []
    for net in (CurveNetwork3D.load_package(package), old_stage, stage):
        static.extend(geometry(net, cam, session, geom, p, net is stage))
    labels = [
        "Original consolidated",
        "H9 Stage 6",
        "H10 Stage 6   /   equal width",
        "H10 canonical families",
    ]
    w, h = cam.width, cam.height
    full = [cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA) for im in static]
    plate(scene, cam.view_name, "geometry_ablation", labels, full)
    # Center a native supersampled crop on visible colored ink. Scenes
    # without verified structures use the central third for comparison.
    heat = np.maximum(0.0, np.ptp(full[-1].astype(float), axis=2) - 20)
    heat = cv2.boxFilter(heat, -1, (w // 4, h // 4), borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(heat.argmax(), heat.shape) if heat.max() > 0 else (h // 2, w // 2)
    x, y = int(np.clip(x - w // 6, 0, w - w // 3)), int(np.clip(y - h // 6, 0, h - h // 3))
    crop = (x, y, x + w // 3, y + h // 3)
    zoom = [im[3 * y : 3 * y + h, 3 * x : 3 * x + w] for im in static]
    plate(scene, cam.view_name, "geometry_zoom", labels, zoom)
    report = json.loads((dest / "audit.json").read_text())
    report.update(camera=cam.view_name, crop=crop, vector_parity=stats, live_drawable_survival=survived)
    report["after"]["proposal_audit"] = stage.metadata["canonical_shape_optimization"]["h10_proposal_audit"]
    report["before"]["unique_structures"] = dict.fromkeys(structure_counts(stage)[0], 0)
    report["before"]["unique_structures"].update(
        legacy_windows=report["before"]["pre"]["closed_frames"],
        legacy_rings=report["before"]["pre"]["ring_carriers"],
    )
    write_json(dest / "report.json", report)
    print(scene, stats, flush=True)


def inspect_legacy(scene, device, cache, ids):
    """Rebuild pre-fit aperture sides and separate occlusion from angular mismatch."""
    from vec_spline3d_universal.canonical_detail_evidence import CanonicalDetailEvidence
    from vec_spline3d_universal.canonical_shape_optimizer import (
        _optimize_coaxial_revolution_rings,
        _optimize_planar_rectangles_and_grids,
    )

    torch.cuda.set_device(device)
    cv2.setNumThreads(1)
    dest = resolve_safe_path(OUT / scene, [OUT])
    bundle, path, _ = _load_scene_and_base_network(scene, device, training_only=True)
    if bundle.eval_views:
        raise ValueError("Expected no evaluation cameras")
    p = bundle.median_pixel_scale
    if not all(
        any(
            (base / scene / f"{v.view_name}.npz").is_file()
            for base in (cache, ROOT / "outputs/cache_training_rgb_edges")
        )
        for v in bundle.train_views
    ):
        raise FileNotFoundError("Missing training RGB fields")
    rgb = phase_a._load_cached_training_rgb_edges(cache, scene, bundle)
    ev = phase_a.GPUViewFieldEvaluator(bundle.train_views, device=device)
    detail = phase_a.GPUViewFieldEvaluator(rgb, device=device)
    net = phase_a._restore_annotated_network(path, bundle, ev, device)
    _optimize_coaxial_revolution_rings(net, bundle, ev, p)
    _optimize_planar_rectangles_and_grids(net, bundle, ev, p)
    report = dict(
        training_cameras=len(bundle.train_views),
        eval_cameras=0,
        grid_step_p=0.25,
        search_radius_p=1.0,
        guides={},
    )
    offsets = np.arange(-1.0, 1.01, 0.25)
    grid = np.array([(a, b) for a in offsets for b in offsets if a * a + b * b <= 1.0])
    for i in ids:
        c = net.curves[i]
        _, x, t, l, n = c.evaluate_darboux_frame(max(7, int(np.ceil(c.arc_length() / (0.5 * p))) + 1))
        y = (x[:, None] + p * (grid[None, :, :1] * l[:, None] + grid[None, :, 1:] * n[:, None])).reshape(
            -1, 3
        )
        z = np.repeat(t, len(grid), axis=0)
        row = dict(family=c.metadata["canonical_family_id"], stations=len(x))
        report["guides"][i] = row
        for name, field in (("original_rgb", detail), ("geometry", ev)):
            evidence = CanonicalDetailEvidence(field, pixel_scale=p)
            center = field.query_points(x, p, t, return_tangent_mask=True)
            q = field.query_points(y, p, z, return_tangent_mask=True)
            contact = evidence.query(y, z).independent_views >= 2
            result = dict(
                median_occluded_cameras=float(np.median(center["occluded_cnt"])),
                no_depth_pair=int((~contact.reshape(len(x), -1).any(1)).sum()),
            )
            for key in ("edge_mask", "tangent_mask"):
                good = evidence.independent_support(y, q[key], minimum_views=2).reshape(len(x), -1)
                result["missing_" + key] = np.flatnonzero(~good.any(1)).tolist()
            row[name] = result
    write_json(dest / "legacy_evidence.json", report)


def check_report(scene, doc):
    """Check the persisted packages and all comparisons before publishing a summary."""
    from types import SimpleNamespace
    from vec_spline3d_universal.image_space_line_layer import (
        ImageSpaceLineConfig,
        drawable_backbone,
        prune_network_to_g1_g2_backbone,
    )

    dest = resolve_safe_path(OUT / scene, [OUT])
    for kind in ("geometry_ablation", "geometry_zoom", "hybrid_ablation"):
        plate_path = resolve_safe_path(OUT / "plates" / f"{scene}_{kind}.png", [OUT])
        with Image.open(plate_path) as im:
            im.verify()
    for tag, styles in doc["vector_parity"].items():
        for style, result in styles.items():
            stem = tag + "_" + style
            path = resolve_safe_path(dest / (stem + ".svg"), [OUT])
            svg = ET.parse(path).getroot()
            if svg.findall(".//{*}image") or not result["paths"]:
                raise ValueError(f"Invalid vector export {path}")
            for suffix in (".png", "_ink.png", "_vector.png"):
                with Image.open(resolve_safe_path(dest / (stem + suffix), [OUT])) as im:
                    im.verify()
    audit = doc["after"]["proposal_audit"]
    if audit["eval_camera_count"] or audit["max_disp_p"] > 1.0 or audit["p95_disp_p"] > 0.65:
        raise ValueError(f"{scene} failed the training or fit certificate")
    current = json.loads((dest / "stage6" / "curve_network.json").read_text())["metadata"]
    if current["canonical_shape_optimization"]["h10_proposal_audit"] != audit:
        raise ValueError(f"Stale render report for {scene}")
    before, after = doc["before"], doc["after"]
    old_base = ROOT / f"outputs/personalized_npr_stage6_purified_{scene}" / before["package"]
    old_pre = CurveNetwork3D.load_package(old_base)
    old = CurveNetwork3D.load_package(ROOT / f"outputs/cole_2008_graded_{scene}/graded_network")
    p = doc["p_med"]
    pruned, _ = prune_network_to_g1_g2_backbone(old, p_med=p)
    drawable = drawable_backbone(
        pruned, SimpleNamespace(p_med=p, net=pruned, core_net_tree=None), ImageSpaceLineConfig()
    )
    before["drawable_survival"] = phase_a.survival(old_pre, drawable)
    # The Phase A G1/G2 count is a grade proxy, not a drawable geometry check.
    before["grade_proxy"] = before.pop("backbone_survival", before.get("grade_proxy"))
    for tier in (before, after):
        tier["survival"] = dict(
            pre_g1=tier["pre"]["canonical_curves"],
            cole=tier["same_id_geometry"][0],
            drawable=tier["drawable_survival"][0],
        )
        tier["rigid_fallbacks"] = tier["fit"]["scaffold_retained_guides"]
    after["unique_structures"] = audit["unique_structures"]
    if any(v != audit["canonical_curves"] for v in after["survival"].values()):
        raise ValueError(f"{scene} lost canonical geometry")
    doc["parity_basis"] = "Native resolution ink on white, resvg, 1.5 px tolerance for F1"
    doc["plates"] = [
        f"plates/{scene}_{kind}.png" for kind in ("geometry_ablation", "geometry_zoom", "hybrid_ablation")
    ]


def gallery(reports):
    """A local review index. All images link to the original PNG plates."""
    html = ET.Element("html", lang="en")
    head = ET.SubElement(html, "head")
    ET.SubElement(head, "meta", charset="utf-8")
    ET.SubElement(head, "meta", name="viewport", content="width=device-width, initial-scale=1")
    ET.SubElement(head, "title").text = "Stage H10-C | Geometry and render audit"
    ET.SubElement(
        head, "style"
    ).text = """
    body { margin:0 auto; padding:0 3vw 6vh; background:#f7f9fb; color:#19334a;
           font:16px/1.5 system-ui,sans-serif; max-width:1850px }
    h1 { margin:1.4em 0 0 } h2 { font-size:1.8em; margin:0 }
    a { color:#145991; text-underline-offset:4px }
    nav { position:sticky; top:0; background:#19334a; padding:12px 16px;
          display:flex; gap:1.3em; flex-wrap:wrap; border-radius:6px }
    nav a { color:white; font-weight:600; text-decoration:none }
    section { scroll-margin-top:100px; margin:2.5em 0; border-top:1px solid #cad6e0; padding-top:2em }
    img { width:100%; height:auto; margin-top:12px; border:1px solid #dce4ec }
    table { border-collapse:collapse; font-variant-numeric:tabular-nums; margin-top:22px }
    th,td { border-bottom:1px solid #cfdae3; padding:.35em 1em; text-align:right }
    td:first-child,th:first-child { text-align:left }
    .metrics { font-variant-numeric:tabular-nums; color:#35556e }
    """
    body = ET.SubElement(html, "body")
    ET.SubElement(body, "h1").text = "Stage H10-C  /  Geometry and render audit"
    ET.SubElement(body, "p").text = (
        "Each scene uses one training camera for all panels. Select a plate for full resolution. "
        "Parity compares ink on white with independently rasterized vector SVG."
    )
    nav = ET.SubElement(body, "nav")
    for scene in reports:
        ET.SubElement(nav, "a", href="#" + scene).text = scene
    ET.SubElement(nav, "a", href="summary.json").text = "Summary JSON"
    if (OUT / "detail_check.json").exists():
        ET.SubElement(nav, "a", href="detail_check.json").text = "Context coverage"
    if all("parity_change" in doc for doc in reports.values()):
        changes = [row for doc in reports.values() for row in doc["parity_change"].values()]
        declines = [sum(row[m] < 0 for row in changes) for m in ("f1", "exact_iou")]
        ET.SubElement(body, "p").text = (
            f"Across {len(changes)} matched scene and style pairs, {declines[0]} have lower F1 "
            f"and {declines[1]} have lower exact IoU than H10-B. "
            "Each scene shows the change in both metrics below."
        )
    if (OUT / "detail_check.json").exists():
        ET.SubElement(body, "p").text = (
            "Context coverage measures the distance from H10-B noncanonical samples to the nearest "
            "H10-C curve before G1. Samples are at most half a median pixel apart. A change in this "
            "distance can also reflect a moved endpoint or a replacement curve."
        )
    ET.SubElement(body, "h2").text = "Canonical curves before G1"
    table = ET.SubElement(body, "table")
    header = ET.SubElement(table, "tr")
    for name in (
        "Scene",
        "H9",
        "H10-B",
        "H10-C",
        "Arcs",
        "Open frames",
        "Closed frames / boxes",
        "Beam groups",
        "Rim groups fitted to lines",
    ):
        ET.SubElement(header, "th").text = name
    for scene, doc in reports.items():
        row = ET.SubElement(table, "tr")
        ET.SubElement(ET.SubElement(row, "td"), "a", href="#" + scene).text = scene
        audit = doc["after"]["proposal_audit"]
        kinds = audit["unique_subtypes"]
        values = (
            doc["before"]["pre"]["canonical_curves"],
            doc["phase_b"]["survival"]["pre_g1"],
            audit["canonical_curves"],
            kinds.get("STANDALONE_CIRCLE_ARC", 0),
            kinds.get("OPEN_FRAME", 0),
            kinds.get("PLANAR_FRAME", 0) + kinds.get("SOLID_BOX_FACE", 0),
            kinds.get("PARALLEL_BEAM_RAIL", 0),
            len(doc["rim_sources"]["fitted_from_lines"]),
        )
        for value in values:
            ET.SubElement(row, "td").text = str(value)
    ET.SubElement(body, "p").text = (
        "The last five columns count distinct H10-C structures. One structure can yield several fitted curves. "
        "Legacy windows and rings are included in the curve totals."
    )
    for scene, doc in reports.items():
        section = ET.SubElement(body, "section", id=scene)
        ET.SubElement(section, "h2").text = f"{scene}   /   {doc['camera']}"
        a = doc["after"]["proposal_audit"]
        parity = doc["vector_parity"]["h10"]["arch_pen_wash"]
        labels = ("arcs", "coaxial stacks", "frames", "beam groups", "legacy windows", "legacy rings")
        counts = "    ·    ".join(
            f"{n} {label}" for label, n in zip(labels, a["unique_structures"].values()) if n
        )
        if not counts:
            counts = "No canonical structures installed"
        ET.SubElement(section, "p", {"class": "metrics"}).text = (
            f"{counts}    /    {a['canonical_curves']} canonical curves    /    "
            f"arch_pen_wash IoU {parity['exact_iou']:.2%}    ·    F1 {parity['f1']:.2%}"
        )
        if "parity_change" in doc:
            changes = doc["parity_change"]
            ET.SubElement(section, "p", {"class": "metrics"}).text = (
                "Change from H10-B at the same camera, in percentage points. "
                + "  ·  ".join(
                    f"{style} F1 {100*d['f1']:+.3f}, exact IoU {100*d['exact_iou']:+.3f}"
                    for style, d in changes.items()
                )
            )
        for name, label in (("arch_pen_wash", "Pen wash SVG"), ("baseline_equal_width", "Equal-width SVG")):
            link = ET.SubElement(section, "a", href=f"{scene}/h10_{name}.svg")
            link.text = label
            link.tail = "     ·     "
        ET.SubElement(section, "a", href=f"{scene}/report.json").text = "Scene report"
        ET.SubElement(section, "p").text = (
            "Installed length in median pixels. "
            + "  ·  ".join(
                f"{key.replace('_', ' ')} {value:.1f}" for key, value in doc["installed_length_p"].items()
            )
            if doc["installed_length_p"]
            else "No new structural guides."
        )
        for path in doc["plates"]:
            ET.SubElement(
                ET.SubElement(section, "a", href=path), "img", src=path, alt=Path(path).stem, loading="lazy"
            )
    with _atomic_output(resolve_safe_path(OUT / "index.html", [OUT])) as out:
        out.write(b"<!doctype html>\n" + ET.tostring(html, method="html", encoding="utf-8"))


def compare_phase_b(scene, doc, baseline):
    """Separate turning seeds, proposed fragments, and actual fitted line donors."""
    after = baseline["after"]
    if after["proposal_audit"]["camera_split_hash"] != doc["training"]["camera_split_hash"]:
        raise ValueError(f"Camera split changed for {scene}")
    doc["phase_b"] = dict(
        survival=after["survival"],
        unique_structures=after["unique_structures"],
        subtypes=after["proposal_audit"]["unique_subtypes"],
    )
    stage = CurveNetwork3D.load_package(OUT / scene / "stage6")
    source = CurveNetwork3D.load_package(resolve_safe_path(ROOT / doc["source"], [ROOT]))
    lines = {i for i, c in source.curves.items() if c.primitive_type == "LINE_3D"}
    seeds, proposed, fitted = set(), set(), set()
    lengths = {}
    for c in stage.curves.values():
        if not is_certified_structural_anchor(c):
            continue
        family = c.metadata.get("proposal_family")
        if not family:
            continue
        lengths[family] = lengths.get(family, 0.0) + c.arc_length() / doc["p_med"]
        if family in ("circles_arcs", "coaxial_stacks"):
            fid = c.metadata["canonical_family_id"]
            if c.metadata.get("turning_seed"):
                seeds.add(fid)
            if lines.intersection(c.metadata["proposal_sources"]):
                proposed.add(fid)
            if lines.intersection(c.metadata["canonical_source_curve_ids"]):
                fitted.add(fid)
    doc["rim_sources"] = dict(
        turning_seeds=sorted(seeds), proposed_with_lines=sorted(proposed), fitted_from_lines=sorted(fitted)
    )
    doc["installed_length_p"] = lengths
    matched = resolve_safe_path(OUT / scene / "phase_b_matched.json", [OUT])
    if matched.is_file():
        ref = json.loads(matched.read_text())
        if ref["camera"] != doc["camera"]:
            raise ValueError(f"Stale phase B reference for {scene}")
        doc["phase_b"]["matched_parity"] = ref["parity"]
        doc["parity_change"] = {
            style: {metric: values[metric] - ref["parity"][style][metric] for metric in ("exact_iou", "f1")}
            for style, values in doc["vector_parity"]["h10"].items()
        }


def summarize():
    reports = {}
    baseline = json.loads((OUT.parent / "phase_b" / "summary.json").read_text())
    for scene in SCENES:
        doc = json.loads(resolve_safe_path(OUT / scene / "report.json", [OUT]).read_text())
        check_report(scene, doc)
        compare_phase_b(scene, doc, baseline[scene])
        evidence = resolve_safe_path(OUT / scene / "legacy_evidence.json", [OUT])
        if evidence.is_file():
            doc["legacy_evidence"] = json.loads(evidence.read_text())
        reports[scene] = doc
        audit = doc["after"]["proposal_audit"]
        if audit["rigid_fallbacks"] or audit["canonical_curves"] != audit["deformed_count"]:
            raise ValueError(f"{scene} failed observation fitting")
        if audit["preserved_count"] or audit["degree_1_junction_t"] or audit["stale_family_ids"]:
            raise ValueError(f"{scene} failed canonical integrity")
        if scene in ("scan55", "scan63", "scan65"):
            planar = doc["after"]["planar"]
            if audit["canonical_curves"] or planar["corners_snapped_90deg"] or planar["collinear_merged"]:
                raise ValueError(f"{scene} failed organic safety")
    write_json(OUT / "summary.json", reports)
    gallery(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes", nargs="*", default=SCENES)
    parser.add_argument("--training-edge-cache", type=Path)
    parser.add_argument("--inspect-legacy", nargs="+", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--step", choices=("all", "stage", "render", "summary"), default="all")
    args = parser.parse_args()
    if args.step in ("stage", "all") and not args.training_edge_cache:
        parser.error("--training-edge-cache is required for the Stage 6 run")
    for scene in args.scenes:
        if scene not in SCENES:
            parser.error("Unknown audit scene")
        if args.step == "summary" and not args.inspect_legacy:
            continue
        # Stage packages are individually atomic. Hold a scene lock across
        # all reads and writes so a render cannot mix two different runs.
        folder = resolve_safe_path(OUT / scene, [OUT])
        folder.mkdir(parents=True, exist_ok=True)
        with resolve_safe_path(folder / ".audit.lock", [folder]).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.inspect_legacy:
                if not args.training_edge_cache:
                    parser.error("--inspect-legacy needs --training-edge-cache")
                inspect_legacy(
                    scene,
                    torch.device(args.device),
                    resolve_safe_path(args.training_edge_cache),
                    args.inspect_legacy,
                )
                continue
            if args.step in ("stage", "all"):
                run(scene, torch.device(args.device), resolve_safe_path(args.training_edge_cache))
            if args.step in ("render", "all"):
                render(scene, torch.device(args.device))
    if not args.inspect_legacy and (
        args.step == "summary" or (args.step == "all" and set(args.scenes) == set(SCENES))
    ):
        summarize()
