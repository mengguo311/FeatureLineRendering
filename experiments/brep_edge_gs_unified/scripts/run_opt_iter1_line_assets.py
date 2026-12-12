"""Eight-scene, split-quarantined vector line audit."""

import argparse
import json
from dataclasses import replace

import cv2
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw, ImageFont

from brep_unified.edge_roles import project, unit
from brep_unified.line_asset_refiner import (
    edge_maps,
    ends,
    lengths,
    nearby_pairs,
    refine_3d_line_assets,
    save_line_assets,
    load_line_assets,
    visible,
    resample,
)
from brep_unified.schema_and_io import (
    ROOT,
    ROLES,
    BRepConfig,
    load_brep_graph,
    require_camera_split,
)
from brep_unified.scene_loader import load_scene_bundle
from brep_unified import perceive_brep_entities, disentangle_object_space_edges

SCENES = "scan24 drums chair scan65 ficus brassica cotton_rose rubber_tree".split()
OUT = ROOT / "outputs/line_opt/iter1"
CACHE = ROOT / ".cache/line_opt_iter1"
COLORS = [(246, 103, 62), (75, 182, 255), (247, 195, 48), (85, 214, 151)]


def inputs(scene, evaluation=False):
    b = load_scene_bundle(scene, 12, 10000 if evaluation else 0, original_train_rgb=True)
    cfg = BRepConfig()
    checkpoint = ROOT / ".cache/iter2" / f"{scene}.graph.npz"
    record = ROOT / "outputs/iter2/records" / f"{scene}_core.json"
    if checkpoint.exists() and record.exists():
        names = set(json.loads(record.read_text())["train"])
        if names & {v.view_name for v in b.eval_views}:
            raise ValueError("Held-out camera in cached graph")
        graph = load_brep_graph(checkpoint)
        if graph.scene_name.casefold() != scene.casefold() or any(
            set(c.supporting_views) - names for c in graph.curves
        ):
            raise ValueError("Cached curve evidence does not match the training-camera record")
    else:
        # Reproduce the three-view v05 classification used for the cached baseline.
        baseline_views = load_scene_bundle(scene, 3, 0, original_train_rgb=True).train_views
        raw = disentangle_object_space_edges(b.cloud, b.v05_network, baseline_views, cfg)
        graph = perceive_brep_entities(b.cloud, raw, b.v05_network, baseline_views, cfg, b.stem_graph)
    return b, graph, cfg


def asset_path(scene):
    return OUT / "assets" / f"{scene}_v06_lines.npz"


def build(scene):
    b, g, cfg = inputs(scene)
    print("Refining", scene, len(g.curves), flush=True)
    assets = refine_3d_line_assets(b.cloud, g.curves, b.v05_network, b.train_views, cfg, g)
    save_line_assets(asset_path(scene), *assets)
    print(scene, assets[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--stage", choices=["build", "audit", "figures", "all"], default="all")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for scene in [args.scene] if args.scene else SCENES:
        if args.stage in ("all", "build"):
            build(scene)
        if args.stage in ("all", "audit"):
            audit(scene)
    if args.stage == "figures" or (args.stage == "all" and args.scene is None):
        figures()


def geometry(curves, tree):
    arc = [lengths(c.points_3d).sum() for c in curves]
    angles, roughness, distances = [], [], []
    per_role = {r: dict(count=0, arc_length=0.0) for r in ROLES}
    for c, l in zip(curves, arc):
        q = resample(c.points_3d, 24)
        t = unit(np.diff(q, axis=0))
        turn = np.rad2deg(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)))
        angles.extend(turn)
        roughness.extend(np.abs(np.diff(turn)))
        distances.extend(tree.query(q)[0])
        per_role[c.physical_role]["count"] += 1
        per_role[c.physical_role]["arc_length"] += float(l)
    consistent = pairs = 0
    if curves:
        p, t = ends(curves)
        ij = nearby_pairs(p, np.repeat([2.5 * c.width_world for c in curves], 2))
        for a, b in ij:
            if a // 2 != b // 2 and t[a] @ t[b] < -np.cos(np.deg2rad(25)):
                pairs += 1
                consistent += curves[a // 2].physical_role == curves[b // 2].physical_role
    return dict(
        curve_count=len(curves),
        short_fragment_frac=float(np.mean(np.array(arc) < 0.02)) if arc else None,
        median_length=float(np.median(arc)) if arc else None,
        p90_length=float(np.percentile(arc, 90)) if arc else None,
        curvature_jitter=float(np.mean(angles)) if angles else None,
        curvature_roughness_deg=float(np.mean(roughness)) if roughness else None,
        per_role=per_role,
        heldout_3d_surface_error=float(np.mean(distances)) if distances else None,
        collinear_pairs=pairs,
        collinear_role_consistency_pct=100 * consistent / pairs if pairs else None,
    )


def raster(curves, v):
    """Depth-test both methods at the same projected sampling density."""
    img = np.zeros((v.height, v.width), np.uint8)
    if not curves:
        return img
    for start in range(0, len(curves), 128):
        batch = curves[start : start + 128]
        a = np.concatenate([c.points_3d[:-1] for c in batch])
        b = np.concatenate([c.points_3d[1:] for c in batch])
        role = np.repeat(
            [1 + ROLES.index(c.physical_role) for c in batch], [len(c.points_3d) - 1 for c in batch]
        )
        u, z = project(a, v)
        w, h = project(b, v)
        n = np.ceil(np.clip(np.linalg.norm(u - w, axis=1) * 2, 1, 2 * (v.width + v.height))).astype(int)
        n[(z <= 0) | (h <= 0)] = 0
        idx = np.repeat(np.arange(len(a)), n)
        s = (np.arange(len(idx)) - np.repeat(n.cumsum() - n, n) + 0.5) / n[idx]
        uv, _, ok = visible(a[idx] + s[:, None] * (b - a)[idx], v)
        x, y = np.rint(uv[ok]).astype(int).T
        img[y, x] = role[idx[ok]]
    return img


def optical(curves, views):
    require_camera_split(views, "eval")
    distances = []
    total_ref = 0
    recalled = {2: 0, 3: 0}
    first = None
    for v in views:
        dt = edge_maps(v)[0]
        ref = dt == 0
        img = raster(curves, v)
        if first is None:
            first = img
        pred = img > 0
        distances.append(dt[pred])
        total_ref += int(ref.sum())
        if pred.any():
            rev = cv2.distanceTransform((~pred).astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            for tol in recalled:
                recalled[tol] += int((rev[ref] <= tol).sum())
    ds = np.concatenate(distances)
    scores = dict(
        heldout_reproj_chamfer_px=dict(
            mean=float(ds.mean()) if ds.size else None, median=float(np.median(ds)) if ds.size else None
        )
    )
    for tol, n in recalled.items():
        pre = float(np.mean(ds <= tol)) if ds.size else None
        rec = n / total_ref if total_ref else None
        scores.update(
            {
                f"heldout_edge_precision_{tol}px": pre,
                f"heldout_edge_recall_{tol}px": rec,
                f"heldout_edge_f1_{tol}px": 2 * pre * rec / (pre + rec) if pre and rec else 0.0,
            }
        )
    return scores, first


def spaced_markers(uv, spacing):
    """One marker per display cell keeps junction glyphs from hiding the strokes."""
    if not len(uv):
        return uv
    _, indices = np.unique(np.floor(uv / spacing).astype(int), axis=0, return_index=True)
    return uv[indices]


def line_panel(rgb, roles, markers=(), scale=1):
    panel = (rgb.astype(float) * 0.20 + np.array([17, 25, 30])).astype("B")
    for k, color in enumerate(COLORS, 1):
        mask = (roles == k).astype("B")
        if scale > 1:
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (scale, scale)))
        panel[mask != 0] = color
    for x, y in np.rint(markers).astype(int).reshape(-1, 2):
        cv2.circle(panel, (x, y), max(1, scale // 2), (236, 241, 245), -1, cv2.LINE_AA)
    return panel


def detail_box(img, dt):
    height, width = img.shape
    size = max(16, min(width, height) // 7)
    density = cv2.boxFilter(((img > 0) & (dt <= 2)).astype("f"), -1, (size, size))
    interior = density[size // 2 : height - size // 2, size // 2 : width - size // 2]
    y, x = np.unravel_index(interior.argmax(), interior.shape)
    return int(x), int(y), size


def detail(v, raw, refined, box, junctions):
    # Rasterize the original 3D geometry at four times the camera resolution.
    x, y, size = box
    crop = np.s_[y : y + size, x : x + size]
    scale = 4
    wh = (size * scale,) * 2
    camera = replace(
        v,
        width=wh[0],
        height=wh[1],
        cx=(v.cx - x + 0.5) * scale - 0.5,
        cy=(v.cy - y + 0.5) * scale - 0.5,
        fx=v.fx * scale,
        fy=v.fy * scale,
        alpha=cv2.resize(v.alpha[crop], wh, interpolation=cv2.INTER_NEAREST),
        front_depth=cv2.resize(v.front_depth[crop], wh, interpolation=cv2.INTER_NEAREST),
    )
    rgb = cv2.resize(np.uint8(np.clip(v.rgb[crop] * 255, 0, 255)), wh, interpolation=cv2.INTER_CUBIC)
    uv, _, ok = visible(junctions, camera)
    return np.hstack(
        [
            line_panel(rgb, raster(raw, camera), scale=2),
            line_panel(rgb, raster(refined, camera), spaced_markers(uv[ok], 10 * scale), 2),
        ]
    )


def audit(scene):
    b, g, cfg = inputs(scene, evaluation=True)
    refined, junctions, stats = load_line_assets(asset_path(scene))
    tree = cKDTree(b.cloud.means[b.cloud.opacities >= cfg.active_opacity_min])
    record = dict(
        refinement=stats,
        reference_source=b.reference_source,
        eval_views=[v.view_name for v in b.eval_views],
    )
    v = b.eval_views[0]
    images = []
    for tag, curves in [("raw", g.curves), ("refined", refined)]:
        scores, img = optical(curves, b.eval_views)
        record[tag] = geometry(curves, tree) | scores
        images.append(img)
    record["fragment_reduction_pct"] = 100 * (1 - len(refined) / len(g.curves)) if g.curves else None
    record["snapped_junction_count"] = len(junctions)
    for key in ("median_length", "p90_length"):
        record[key + "_gain"] = (
            record["refined"][key] / record["raw"][key] if record["raw"][key] else None
        )
    uv, _, ok = visible(junctions, v)
    box = detail_box(images[0] if images[0].any() else images[1], edge_maps(v)[0])
    np.savez_compressed(
        CACHE / f"{scene}.npz",
        rgb=np.uint8(np.clip(v.rgb * 255, 0, 255)),
        raw=images[0],
        refined=images[1],
        junctions=uv[ok],
        box=box,
        detail=detail(v, g.curves, refined, box, junctions),
    )
    (CACHE / f"{scene}.json").write_text(json.dumps(record, allow_nan=False, indent=2))
    print(scene, "evaluated on", len(b.eval_views), "held-out cameras", flush=True)


def overview():
    w, h = 388, 248
    margin, label = 30, 150
    fig = Image.new("RGB", (2 * margin + label + 3 * w + 2 * h, 146 + 8 * (h + 10) + 25), "#f4f3ef")
    draw = ImageDraw.Draw(fig)
    font = lambda size: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)

    def caption(x, y, s, size=18):
        draw.text((x, y), s, font=font(size), fill="#1d3038")

    caption(margin, 14, "Object-space strokes on held-out cameras", 38)
    for i, (name, color) in enumerate(
        zip(["Open trim rim", "Sharp crease", "Contour generator", "Surface vein"], COLORS)
    ):
        x = margin + 240 * i
        draw.line((x, 83, x + 36, 83), fill=color, width=5)
        caption(x + 46, 71, name)
    caption(1010, 71, "White dots mark selected visible junctions")
    for i, s in enumerate(["Reference RGB", "Raw v05", "Refined v06", "Detail     v05   |   v06"]):
        caption(margin + label + i * w, 114, s)
    for r, scene in enumerate(SCENES):
        y = 146 + r * (h + 10)
        caption(margin, y + 12, scene.replace("_", " "), 20)
        with np.load(CACHE / f"{scene}.npz", allow_pickle=False) as z:
            rgb, raw, new, junc = [z[k] for k in ("rgb", "raw", "refined", "junctions")]
            zoom = z["detail"]
            x0, y0, side = z["box"]
        old = line_panel(rgb, raw)
        fresh = line_panel(rgb, new, spaced_markers(junc, 14))
        cv2.rectangle(rgb, (x0, y0), (x0 + side - 1, y0 + side - 1), (184, 69, 106), 2, cv2.LINE_AA)
        for k, arr in enumerate([rgb, old, fresh, zoom]):
            tile = Image.fromarray(arr)
            col_width = 2 * h if k == 3 else w - 7
            ratio = min(col_width / tile.width, h / tile.height)
            tile = tile.resize(
                (round(tile.width * ratio), round(tile.height * ratio)), Image.Resampling.LANCZOS
            )
            x = margin + label + k * w
            fig.paste(tile, (x + (col_width - tile.width) // 2, y + (h - tile.height) // 2))
        if not raw.any():
            draw.text(
                (margin + label + w + 90, y + h // 2 - 10),
                "No v05 curves",
                font=font(20),
                fill="white",
                stroke_width=2,
                stroke_fill="#283238",
            )
    fig.save(OUT / "iter1_v05_vs_v06_line_assets_8scene.png")


def check_assets(scene, record):
    curves, junctions, stats = load_line_assets(asset_path(scene))
    if stats != record["refinement"] or len(curves) != record["refined"]["curve_count"]:
        raise ValueError(f"Stale evaluation for {scene}")
    if set(stats["train_views"]) & set(record["eval_views"]):
        raise ValueError("Camera overlap in serialized assets")
    if not np.isfinite(junctions).all():
        raise ValueError("Non-finite junction coordinates")
    incident = np.zeros(len(junctions), int)
    hosts = np.zeros(len(junctions), int)
    vertices = {tuple(p): i for i, p in enumerate(junctions)}
    for c in curves:
        for j in {vertices[tuple(p)] for p in c.points_3d[1:-1] if tuple(p) in vertices}:
            hosts[j] += 1
        if c.is_barrier != (c.physical_role in ROLES[:2]):
            raise ValueError("Physical role and barrier flag disagree")
        if not np.isfinite(c.points_3d).all() or not np.allclose(
            np.linalg.norm(c.tangents_3d, axis=1), 1
        ):
            raise ValueError("Invalid curve samples or tangents")
        for k, j in zip((0, -1), c.junction_ids):
            if j >= 0:
                if not np.array_equal(c.points_3d[k], junctions[j]):
                    raise ValueError("Detached junction endpoint")
                incident[j] += 1
    if np.any(incident + hosts < 2):
        raise ValueError("Unshared junction")
    return dict(
        interior_junction_contacts=int(hosts.sum()),
        verified_curves=len(curves),
        exactly_snapped_endpoints=int(incident.sum()),
        nonbarrier_vein_curves=sum(c.physical_role == ROLES[3] for c in curves),
    )


def figures():
    import matplotlib.pyplot as plt

    report = {s: json.loads((CACHE / f"{s}.json").read_text()) for s in SCENES}
    for scene, record in report.items():
        record["asset_checks"] = check_assets(scene, record)
    (OUT / "ITER1_LINE_ASSETS_REPORT.json").write_text(
        json.dumps(
            dict(
                iteration="1b",
                methodology=dict(
                    refinement="Two fusion and chaining passes. Training-view registration between passes. Final junctions can touch stroke interiors.",
                    detail_crop="Densest optically supported v05 region in the first held-out view, using v06 when v05 is empty. Both detail panels use the same camera and crop.",
                    optical="Unique visible projected pixels pooled over held-out cameras. Reference edges use the union of RGB and alpha Canny detections.",
                    baseline="Three training views for v05 roles and entity perception. Up to twelve training views for v06 optical refinement.",
                    color_key=dict(zip(ROLES, ["coral", "blue", "gold", "green"])),
                    curvature="Mean turning angle in degrees at 24 uniform arc-length samples per stroke. Roughness is the mean absolute difference between consecutive turning angles.",
                    surface="Mean distance of 24 samples per stroke to nearest active Gaussian center.",
                    missing="Null denotes an undefined statistic, including precision for empty predictions.",
                ),
                scenes=report,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    overview()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
    for ax, key, title in zip(
        axes.flat,
        [
            "curve_count",
            "median_length",
            "curvature_roughness_deg",
            "heldout_reproj_chamfer_px",
            "heldout_edge_f1_2px",
            "collinear_role_consistency_pct",
        ],
        [
            "Stroke count",
            "Median length · world units (log scale)",
            "Turning-angle roughness · degrees",
            "Mean edge distance · pixels",
            "Optical edge F1 · 2 px",
            "Collinear role agreement · %",
        ],
    ):
        for i, tag, color in [(0, "raw", "#a9afb2"), (1, "refined", "#087e84")]:
            values = [report[s][tag][key] for s in SCENES]
            if key == "heldout_reproj_chamfer_px":
                values = [v["mean"] for v in values]
            ax.bar(
                np.arange(8) + (i - 0.5) * 0.38,
                [np.nan if v is None else v for v in values],
                0.37,
                color=color,
                label="v05" if tag == "raw" else "v06 · Iter 1b",
            )
        if key == "median_length":
            ax.set_yscale("log")
            ax.set_ylim(bottom=0.005)
        if key in ("curve_count", "median_length"):
            for k, scene in enumerate(SCENES):
                value = report[scene][
                    "fragment_reduction_pct" if key == "curve_count" else "median_length_gain"
                ]
                if value is None:
                    continue
                top = max(report[scene][tag][key] for tag in ("raw", "refined"))
                ax.annotate(
                    f"−{value:.0f}%" if key == "curve_count" else f"{value:.2f}×",
                    (k, top),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=7,
                    ha="center",
                )
            ax.margins(y=0.15)
        ax.set_xticks(np.arange(8), [s.replace("_", " ") for s in SCENES], rotation=38, ha="right")
        ax.set_title(title, loc="left")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Vector line assets   /   v05 and v06 · Iteration 1b", fontsize=20)
    fig.savefig(OUT / "iter1_v05_vs_v06_line_metrics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
