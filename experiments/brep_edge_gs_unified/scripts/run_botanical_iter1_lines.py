"""Build and audit the six botanical assets. Run from the repository root."""

import argparse
import json
from dataclasses import asdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from shapely import intersects_xy
import numpy as np
from shapely.geometry import Polygon, LineString

from brep_unified.botanical_line_assets import (
    build_botanical_line_assets,
    save_botanical_line_assets,
    load_botanical_line_assets,
)
from brep_unified.edge_roles import project
from brep_unified.line_asset_refiner import lengths, visible
from brep_unified.schema_and_io import ROOT, PATCH, require_camera_split
from scripts.run_opt_iter1_line_assets import inputs, optical, raster

SPECIES = ("ficus", "brassica", "cotton_rose", "rubber_tree", "bonsai", "flowers")
OUT = ROOT / "outputs/botanical/iter1"
CACHE = ROOT / ".cache/botanical/audit"
GROUPS = ("Margin / rim", "Stem contour", "Primary midrib", "Lateral vein", "Fold / crease")
COLORS = ("#009978", "#ac591b", "#4b52ba", "#6499df", "#d34676")
FS = ("precision_2px", "recall_2px", "f1_2px", "f1_3px")


def group(c):
    if c.vein_order:
        return 1 + c.vein_order
    if c.stem_limb_id >= 0:
        return 1
    return 4 if c.organ_role == "BOTANICAL_FOLD_CREASE" else 0


def anatomy(bundle, graph):
    curves = bundle.curves
    per_group = {k: dict(count=0, arc_length=0.0) for k in GROUPS}
    for c in curves:
        record = per_group[GROUPS[group(c)]]
        record["count"] += 1
        record["arc_length"] += float(lengths(c.points_3d).sum())
    entities = {e.entity_id: e for e in graph.entities}
    patch_count = sum(e.archetype == PATCH for e in entities.values())
    closed = anchored = outside = samples = 0
    petiole_gap = lateral_gap = segment_escape = 0.0
    for r in bundle.leaf_records:
        e = entities[r["entity_id"]]
        plane = lambda p: (p - e.local_origin) @ e.local_axes[:2].T
        rim = curves[r["margin_curve_id"]].points_3d
        mid = curves[r["midrib_curve_id"]].points_3d
        anchor = bundle.junctions_3d[r["petiole_junction_id"]]
        gap = max(np.linalg.norm(p - anchor) for p in [mid[0], rim[0], rim[-1]])
        petiole_gap = max(petiole_gap, gap)
        anchored += int(e.archetype == PATCH and gap < 1e-6)
        polygon = Polygon(plane(rim))
        closed += int(e.archetype == PATCH and polygon.is_valid and np.array_equal(rim[0], rim[-1]))
        # Floating point projection of shared boundary points has world-unit roundoff.
        safe = polygon.buffer(max(1e-12, 1e-9 * r["blade_length"]))
        for idx in [r["midrib_curve_id"], *r["lateral_vein_curve_ids"]]:
            c = curves[idx]
            if c.vein_order == 2:
                lateral_gap = max(
                    lateral_gap,
                    np.linalg.norm(c.points_3d[0] - mid, axis=1).min(),
                    np.linalg.norm(c.points_3d[0] - bundle.junctions_3d[c.junction_ids[0]]),
                )
            xy = plane(c.points_3d)

            outside += int((~intersects_xy(safe, xy[:, 0], xy[:, 1])).sum())
            samples += len(xy)
            segment_escape = max(segment_escape, LineString(xy).difference(safe).length)
    veins = [c for c in curves if c.vein_order]
    return dict(
        per_organ=per_group,
        perceived_leaves=patch_count,
        residual_blades=len(bundle.leaf_records) - patch_count,
        leaves_with_closed_margin_pct=100 * closed / patch_count,
        leaves_with_anchored_midrib_pct=100 * anchored / patch_count,
        petiole_junction_max_gap=petiole_gap,
        lateral_to_midrib_max_gap=lateral_gap,
        vein_margin_overshoot_pct=100 * outside / samples,
        vein_samples=samples,
        max_exterior_segment_length=segment_escape,
        nonbarrier_vein_pct=100 * sum(not c.is_barrier for c in veins) / len(veins),
    )


def asset_path(s):
    return OUT / "assets" / f"{s}_botanical_v07_lines.npz"


def build(s):
    b, g, cfg = inputs(s)
    result = build_botanical_line_assets(b.cloud, g, g.curves, b.v05_network, b.train_views, cfg)
    path = save_botanical_line_assets(asset_path(s), result)
    np.testing.assert_equal(asdict(result), asdict(load_botanical_line_assets(path)))


def panels(s, v, raw_img, organ_img, bundle):
    # A zoom uses the most screen-resolved visible venated leaf in this evaluation pose.
    def quality(r):
        p = bundle.curves[r["margin_curve_id"]].points_3d
        uv, _, ok = visible(p, v)
        area = abs(cv2.contourArea(uv.astype("f")))
        hull_area = cv2.contourArea(cv2.convexHull(uv.astype("f")))
        return (
            np.sqrt(area)
            * (area / max(hull_area, 1)) ** 3
            * ok.mean() ** 2
            * (1 + min(4, len(r["lateral_vein_curve_ids"])) / 4)
        )

    r = max(bundle.leaf_records, key=quality)
    rgb = np.clip(v.rgb, 0, 1)
    rgb8 = np.uint8(rgb * 255)
    images = [rgb8]
    organ_img = organ_img.copy()
    laterals = raster([c for c in bundle.curves if c.vein_order == 2], v)
    organ_img[(organ_img == 4) & (laterals > 0)] = 5
    for role_map in (raw_img, organ_img):
        canvas = np.uint8(225 + rgb * 29)

        for i, color in enumerate([COLORS[0], COLORS[4], COLORS[1], COLORS[2], COLORS[3]], 1):
            canvas[role_map == i] = np.array(to_rgb(color)) * 255
        images.append(canvas)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    ys, xs = np.where(v.alpha > 0.20)
    half = 0.56 * max(np.ptp(xs), np.ptp(ys))
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    for a, img in zip(ax, images):
        a.imshow(img)
        a.set_xlim(cx - half, cx + half)
        a.set_ylim(cy + half, cy - half)
    if not raw_img.any():
        ax[1].text(0.5, 0.04, "No raw curves", ha="center", transform=ax[1].transAxes, color="#58646a")
    a = ax[-1]
    a.imshow(rgb, alpha=0.24)
    for idx in [r["margin_curve_id"], r["midrib_curve_id"], *r["lateral_vein_curve_ids"]]:
        c = bundle.curves[idx]
        xy, _ = project(c.points_3d, v)
        a.plot(*xy.T, color=COLORS[group(c)], lw=1.4 if c.vein_order < 2 else 1)
    rim, _ = project(bundle.curves[r["margin_curve_id"]].points_3d, v)
    a.scatter(*rim[0], s=28, color="#242932", edgecolors="white", linewidths=0.8, zorder=5)
    center = (rim.max(0) + rim.min(0)) / 2
    half = max(5, np.ptp(rim, axis=0).max() * 0.61)
    a.set_xlim(center[0] - half, center[0] + half)
    a.set_ylim(center[1] + half, center[1] - half)
    for a in ax:
        a.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, wspace=0.025)
    fig.savefig(CACHE / f"{s}.png", dpi=170, facecolor="white")
    plt.close(fig)
    return r["entity_id"]


def audit(s):
    b, g, _ = inputs(s, True)
    bundle = load_botanical_line_assets(asset_path(s))
    require_camera_split(b.eval_views, "eval")
    assert not set(bundle.stats["refinement"]["train_views"]) & {v.view_name for v in b.eval_views}
    raw, im0 = optical(g.curves, b.eval_views)
    final, im1 = optical(bundle.curves, b.eval_views)
    short = lambda curves: sum(int(lengths(c.points_3d).sum() < 0.02) for c in curves)
    row = dict(
        raw_v05_count=len(g.curves),
        botanical_v07_count=len(bundle.curves),
        short_v05=short(g.curves),
        short_v07=short(bundle.curves),
        v05=raw,
        botanical_v07=final,
        anatomy=anatomy(bundle, g),
        eval_views=[v.view_name for v in b.eval_views],
        reference=b.reference_source,
        train_views=bundle.stats["refinement"]["train_views"],
    )
    row["short_fragment_reduction"] = row["short_v05"] - row["short_v07"]
    row["detail_entity_id"] = panels(s, b.eval_views[0], im0, im1, bundle)
    (CACHE / f"{s}.json").write_text(json.dumps(row, indent=2, allow_nan=False))


def report():
    data = {s: json.loads((CACHE / f"{s}.json").read_text()) for s in SPECIES}
    (OUT / "BOTANICAL_ITER1_REPORT.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Botanical line assets · Iteration 1",
        "",
        "Five held-out views per species. Optical scores are pooled over pixels. A dash denotes an empty prediction.",
        "",
        "| Species | Version | Curves | Short | P@2 | R@2 | F1@2 | F1@3 | Mean distance (px) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, row in data.items():
        for version, count, short in [
            ("v05", "raw_v05_count", "short_v05"),
            ("botanical_v07", "botanical_v07_count", "short_v07"),
        ]:
            m = row[version]
            scores = [m["heldout_edge_" + k] for k in FS] + [m["heldout_reproj_chamfer_px"]["mean"]]
            cells = ["—" if x is None else f"{x:.3f}" for x in scores]
            lines.append(
                "| " + " | ".join([s, version, str(row[count]), str(row[short]), *cells]) + " |"
            )
    lines += [
        "",
        "Organ cells give count / world-space arc length.",
        "",
        "| Species | " + " | ".join(GROUPS) + " |",
        "|---|" + "---:|" * 5,
    ]
    for s, row in data.items():
        cells = [f"{x['count']} / {x['arc_length']:.2f}" for x in row["anatomy"]["per_organ"].values()]
        lines.append("| " + " | ".join([s, *cells]) + " |")
    keys = [
        "perceived_leaves",
        "leaves_with_closed_margin_pct",
        "leaves_with_anchored_midrib_pct",
        "petiole_junction_max_gap",
        "lateral_to_midrib_max_gap",
        "vein_margin_overshoot_pct",
        "nonbarrier_vein_pct",
    ]
    lines += [
        "",
        "| Species | Leaves | Closed % | Anchored % | Petiole gap | Lateral gap | Outside % | Nonbarrier % |",
        "|---|" + "---:|" * 7,
    ]
    for s, row in data.items():
        lines.append("| " + " | ".join([s, *[f"{row['anatomy'][k]:g}" for k in keys]]) + " |")
    lines += [
        "",
        "The anatomical denominator is the registered freeform patch count. "
        "Midrib and lateral counts also include thin residual patches accepted by training-view evidence.",
        "",
        "| Species | Additional residual blades | Evaluated reference |",
        "|---|---:|---|",
    ]
    for s, row in data.items():
        lines.append(f"| {s} | {row['anatomy']['residual_blades']} | {row['reference']} |")
    lines += [
        "",
        "Containment is measured in each blade’s tangent plane. The JSON report includes the "
        "maximum length of any exterior polyline segment as well as the sample overshoot rate. "
        "The detail panel shows one identified blade in the first held-out view of each species.",
    ]
    (OUT / "BOTANICAL_ITER1_TABLES.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(6, 1, figsize=(13, 18))
    for a, s in zip(axes, SPECIES):
        a.imshow(plt.imread(CACHE / f"{s}.png"))
        a.axis("off")
        a.text(
            -0.01,
            0.5,
            s.replace("_", " ").title(),
            transform=a.transAxes,
            rotation=90,
            va="center",
            ha="right",
        )
    fig.subplots_adjust(0.055, 0.04, 0.99, 0.95, hspace=0.04)
    for x, title in zip(
        [0.17, 0.405, 0.645, 0.875],
        ["Reference RGB", "Raw v05 curves", "Botanical v07 organ lines", "Leaf attachment and venation"],
    ):
        fig.text(x, 0.968, title, ha="center", weight="bold", fontsize=13)
    fig.legend(
        [Line2D([], [], color=c, lw=2) for c in COLORS]
        + [Line2D([], [], marker="o", color="#242932", ls="")],
        [*GROUPS, "Petiole"],
        loc="lower center",
        ncol=6,
        frameon=False,
    )
    fig.savefig(OUT / "botanical_iter1_6species_organ_lines.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
    axes = axes.ravel()
    x = np.arange(6)

    def bars(a, series, title):
        for j, (name, vals, col) in enumerate(series):
            a.bar(
                x + 0.82 * ((j + 0.5) / len(series) - 0.5),
                vals,
                width=0.79 / len(series),
                label=name,
                color=col,
            )
        a.set_title(title, loc="left", weight="bold")
        a.legend(fontsize=8, frameon=False, ncol=2)

    rows = list(data.values())
    bars(
        axes[0],
        [
            (v, [r[k] for r in rows], c)
            for v, k, c in [
                ("v05", "raw_v05_count", "#a9b4b8"),
                ("v07", "botanical_v07_count", COLORS[0]),
            ]
        ],
        "Curve count",
    )
    for a, tol in zip(axes[1:3], [2, 3]):
        bars(
            a,
            [
                (v, [r[k][f"heldout_edge_f1_{tol}px"] for r in rows], c)
                for v, k, c in [("v05", "v05", "#a9b4b8"), ("v07", "botanical_v07", COLORS[0])]
            ],
            f"Held-out F1 at {tol} px",
        )
        a.set_ylim(0, 1.15)
    bars(
        axes[3],
        [
            (v, np.asarray([r[k]["heldout_reproj_chamfer_px"]["mean"] for r in rows], dtype=float), c)
            for v, k, c in [("v05", "v05", "#a9b4b8"), ("v07", "botanical_v07", COLORS[0])]
        ],
        "Mean edge distance (px)",
    )
    bottom = np.zeros(6)
    for g, c in zip(GROUPS, COLORS):
        val = [r["anatomy"]["per_organ"][g]["arc_length"] for r in rows]
        axes[4].bar(x, val, bottom=bottom, color=c, label=g)
        bottom += val
    axes[4].set_title("Organ arc length (world units)", loc="left", weight="bold")
    axes[4].legend(fontsize=8, ncol=2, frameon=False)
    bars(
        axes[5],
        [
            (name, [r["anatomy"][key] for r in rows], color)
            for name, key, color in [
                ("Closed margins", keys[1], COLORS[0]),
                ("Anchored midribs", keys[2], COLORS[2]),
                ("Vein overshoot", keys[5], COLORS[4]),
            ]
        ],
        "Anatomical checks (%)",
    )
    axes[5].set_ylim(0, 125)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels([s.replace("_", " ") for s in SPECIES], rotation=18, ha="right")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "botanical_iter1_6species_metrics.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SPECIES)
    parser.add_argument("--stage", choices=("build", "audit", "report", "all"), default="all")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    for scene in [args.scene] if args.scene else SPECIES:
        if args.stage in ("all", "build"):
            build(scene)
        if args.stage in ("all", "audit"):
            audit(scene)
    if args.stage == "report" or (args.stage == "all" and not args.scene):
        report()
