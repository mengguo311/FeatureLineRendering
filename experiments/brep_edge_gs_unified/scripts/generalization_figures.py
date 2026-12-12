"""Assemble registered organ, optical and temporal evidence from the OOD audit."""

from dataclasses import replace
from hashlib import sha256
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from brep_unified.botanical_line_assets import load_botanical_line_assets
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from brep_unified.botanical_npr import botanical_ribbons, BOTANICAL_NPR_PRESETS
from brep_unified.botanical_line_assets import LEAF_MIDRIB_AND_VEIN
from brep_unified.role_driven_npr import _join
from brep_unified.edge_roles import project
from brep_unified.scene_loader import render_gaussian_cloud_gpu
from run_botanical_iter1_lines import COLORS, GROUPS, group, FS
from iter3_evidence import font
from run_botanical_iter3_wind_and_npr import specimen_crop
from botanical_iter3_evidence import summarize
from botanical_iter2_evidence import GRAD, WIDTH, HALO
from run_unified_iter2_fusion import dump, png

STYLES = tuple(BOTANICAL_NPR_PRESETS)


def organ_panels(view, lines, d):
    def draw(curves, cam, petiole=None):
        preset = BOTANICAL_NPR_PRESETS[STYLES[0]]
        preset = replace(
            preset,
            roles={
                role: replace(
                    style, px_width=style.px_width * (3 if petiole is not None else 1.5), opacity=0.98
                )
                for role, style in preset.roles.items()
            },
        )
        blocks = []
        for i, color in enumerate(COLORS):
            selected = [c for c in curves if group(c) == i]
            ribbons = botanical_ribbons(replace(lines, curves=selected), preset, cam)
            for block in ribbons.values():
                block.shs[:] = 0
                block.shs[:, 0] = (np.asarray(to_rgb(color)) - 0.5) / 0.28209479
                blocks.append(block)
        if petiole is not None:
            point = replace(blocks[0], **{k: v[:1].copy() for k, v in vars(blocks[0]).items()})
            point.means[0] = petiole
            point.scales[:] = 3 * project(point.means, cam)[1][0] / cam.fx
            point.opacities[:] = 0.99
            point.shs[:] = 0
            point.shs[:, 0] = -0.46 / 0.28209479
            blocks.append(point)
        return render_gaussian_cloud_gpu(_join(blocks), cam, 1)[0]

    png(d / "organs.png", draw(lines.curves, view))

    # Select a resolved crown patch by its projected area and silhouette compactness.
    centers = [
        project(lines.curves[r["margin_curve_id"]].points_3d, view)[0][:, 1].mean()
        for r in lines.leaf_records
    ]

    def size(r):
        uv, z = project(lines.curves[r["margin_curve_id"]].points_3d, view)
        poly = uv.astype("f")
        area = abs(cv2.contourArea(poly))
        hull = max(cv2.contourArea(cv2.convexHull(poly)), 1)
        return (
            area * (area / hull) ** 3 * (1 + min(len(r["lateral_vein_curve_ids"]), 4) / 4)
            if np.all(z > 0)
            else 0
        )

    r = max((r for r, h in zip(lines.leaf_records, centers) if h <= np.median(centers)), key=size)
    curves = [
        lines.curves[i]
        for i in (r["margin_curve_id"], r["midrib_curve_id"], *r["lateral_vein_curve_ids"])
    ]
    uv, _ = project(curves[0].points_3d, view)
    cx, cy = (uv.min(0) + uv.max(0)) / 2
    scale = 480 / max(np.ptp(uv, axis=0).max(), 1)
    cam = replace(
        view,
        width=540,
        height=540,
        fx=view.fx * scale,
        fy=view.fy * scale,
        cx=269.5 + scale * (view.cx - cx),
        cy=269.5 + scale * (view.cy - cy),
    )
    png(d / "detail.png", draw(curves, cam, curves[1].points_3d[0]))


def metric(x):
    return "—" if x is None else f"{x:.4g}"


def artifact_paths(out, name):
    return [
        out / "assets" / f"{name}_botanical_v07_lines.npz",
        out / "clamped_plys" / f"{name}_botanical_v07_fixed.ply",
        out / "anchors" / f"{name}_botanical_v07_anchors.npz",
    ]


def report(out, sources, show):
    rows = {}
    for name in sources:
        d = out / "evidence" / name
        row = json.loads((d / "static.json").read_text())
        wind = json.loads((d / "wind.json").read_text())
        files = artifact_paths(out, name)
        lines = load_botanical_line_assets(files[0])
        edges = np.concatenate(
            [np.column_stack((s["node_ids"][:-1], s["node_ids"][1:])) for s in lines.stem_limbs]
        )
        nodes, indices = np.unique(edges, return_inverse=True)
        adj = coo_matrix((np.ones(len(edges)), indices.reshape(-1, 2).T), shape=(len(nodes), len(nodes)))
        row["cycles"] = int(
            len(edges) - len(nodes) + connected_components(adj, directed=False, return_labels=False)
        )
        row["sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
        rows[name] = dict(row, frames=wind, wind=summarize(wind))
    dump(out / "BOTANICAL_GENERALIZATION_REPORT.json", rows)
    tables = []

    def table(title, headers, values):
        tables.extend(
            [
                "",
                f"## {title}",
                "",
                "| Species | " + " | ".join(headers) + " |",
                "|---|" + "---:|" * len(headers),
            ]
        )
        for name, row in rows.items():
            tables.append("| " + " | ".join([name, *values(row)]) + " |")

    def organs(r):
        a, e = r["anatomy"], r["edge"]
        return [
            str(r["gaussians"]),
            str(r["stem_limbs"]),
            str(r["cycles"]),
            str(a["perceived_leaves"]),
        ] + list(
            map(
                metric,
                [
                    a["leaves_with_closed_margin_pct"],
                    a["leaves_with_anchored_midrib_pct"],
                    a["petiole_junction_max_gap"],
                    a["lateral_to_midrib_max_gap"],
                    a["vein_margin_overshoot_pct"],
                    *[e["heldout_edge_" + s] for s in FS],
                    e["heldout_reproj_chamfer_px"]["mean"],
                ],
            )
        )

    def optical(r):
        v = r["clamping"]["violations"]
        values = [
            metric(r["clamping"]["frozen_pct"]),
            *[metric(np.mean([q[k] for q in r["quality"]])) for k in ("ssim", "psnr")],
            "/".join(str(v[k]) for k in ("margin", "sheet", "centerline", "stem")),
        ]
        for tag in ("blade", "bark"):
            for version in ("raw", "v07"):
                scores = r["optical"].get(tag, {}).get(version, {})
                values.append(
                    "/".join(
                        map(
                            metric,
                            [
                                scores.get(GRAD),
                                scores.get(WIDTH),
                                100 * scores[HALO] if HALO in scores else None,
                                scores.get("gaps"),
                            ],
                        )
                    )
                )
        return values

    def wind(r):
        w = r["wind"]

        def pair(k, methods):
            if k == "wind_frame_boundary_violations":
                return "/".join(str(int(w[m][k])) for m in methods)
            return "/".join(metric(w[m][k]) for m in methods)

        values = [
            pair(k, ("legacy", "coupled"))
            for k in (
                "petiole_stem_detachment_max",
                "fork_collar_gap_max",
                "basal_support_drift_max",
                "midrib_arc_length_drift_pct",
                "margin_to_midrib_flutter_ratio",
                "wind_frame_boundary_violations",
            )
        ]
        styles = r["frames"]["styles"]
        return (
            values
            + [
                pair(k, ("botanical", "canny"))
                for k in ("warped_rgb_l1", "warped_ink_iou", "warped_psnr_db")
            ]
            + [
                "/".join(str(styles[k]["counts"][LEAF_MIDRIB_AND_VEIN]) for k in STYLES[2:]),
                str(sum(styles[STYLES[-1]]["violations"].values())),
            ]
        )

    tables.append(
        "# Zero-shot botanical audit\n\nRaw PLY references are held-out renders of the source model. Garden uses registered source-model views and a published stem graph. Perceived leaves count freeform patches. Optical cells give P90 gradient / 10–90% width (px) / soft halo (%) / core gap pixels. A dash denotes unavailable evidence."
    )
    table(
        "Organ geometry and held-out edges",
        [
            "Gaussians",
            "Limbs",
            "Cycles",
            "Leaves",
            "Closed %",
            "Anchored %",
            "Petiole gap",
            "Lateral gap",
            "Overshoot %",
            "P@2",
            "R@2",
            "F1@2",
            "F1@3",
            "Dist px",
        ],
        organs,
    )
    table(
        "Reloaded dual-axis SH3",
        [
            "Frozen %",
            "SSIM",
            "PSNR",
            "Margin/sheet/center/stem",
            "Blade raw",
            "Blade v07",
            "Bark raw",
            "Bark v07",
        ],
        optical,
    )
    table(
        "Wind (legacy/coupled) and temporal NPR (3D/Canny)",
        [
            "Slip",
            "Fork gap",
            "Support drift",
            "Arc drift %",
            "Flutter",
            "Violations",
            "L1",
            "Ink IoU",
            "PSNR",
            "Sumi/impasto veins",
            "Impasto violations",
        ],
        wind,
    )
    tables.extend(
        [
            "",
            "The registered Garden reference shows an isolated pot on white. Its scores cover the registered plant crop. "
            "All seven raw models share the same geometry-derived orbit and stem settings. The orientation estimator was revised after inspecting these inputs. "
            "The final run measures a shared configuration on previously unseen assets, with no per-specimen settings. "
            "The experiment lacks independent ground truth for the anatomical counts and wind field.",
            "",
            "The frozen denominator is all original rows. For inputs with filter_3D the byte comparison uses their stock SH3 representation after filter folding. "
            "The wind table sums violations over 16 PLY reloads per method. Slip is displacement from the transported rest attachment. "
            "The optical columns use the first measurable matched crop from the held-out views.",
            "",
            "The organ plate renders the stored 3D curves. The NPR renderer tapers ink opacity "
            "with the posed Gaussian surface alpha and breaks strokes between independently "
            "moving materials. It uses the current render for coverage.",
        ]
    )
    tables.extend(
        [
            "",
            "After inspection found vessel edges in the initial Blueberry and Garden blade crops, "
            "the blade selector was restricted to visible points in the upper 30% of active center heights. "
            "This shared crop rule uses raw geometry and opacity. The table below reports the "
            "unrestricted measurements from the same run.",
        ]
    )
    widths = {
        name: (crop["raw"][WIDTH], crop["v07"][WIDTH])
        for name, row in rows.items()
        for crop in [row["optical"].get("blade", {})]
        if crop and all(crop[key].get(WIDTH) is not None for key in ("raw", "v07"))
    }
    narrower = sum(after < before for before, after in widths.values())
    tables.append(f"At 8×, {narrower} of {len(widths)} measured crown contours narrowed.")
    for name, (before, after) in widths.items():
        if after >= before:
            tables.append(f"The {name.replace('_', ' ')} crop measured {before:.2f} px before "
                          f"clamping and {after:.2f} px after clamping.")
    table(
        "Original unrestricted patch selection",
        ["Raw P90 / width / halo % / gaps", "v07 P90 / width / halo % / gaps"],
        lambda r: optical(dict(r, optical=r["unrestricted_optical"]))[4:6],
    )
    table(
        "Detected line classes",
        GROUPS,
        lambda r: [str(r["anatomy"]["per_organ"][k]["count"]) for k in GROUPS],
    )
    (out / "BOTANICAL_GENERALIZATION_TABLES.md").write_text("\n".join(tables) + "\n")
    for filename, keys, headers in [
        (
            "organ_lines_plate",
            ["input", "organs", "detail"],
            ["Reference RGB", "Organ lines", "Petiole and venation"],
        ),
        (
            "8x_leaf_bark_proof",
            ["blade_raw", "blade_v07", "blade_delta"],
            ["Raw 3DGS · 8×", "Dual-axis v07 · 8×", "Alpha change · teal = reduction"],
        ),
        (
            "4style_npr_gallery",
            ["input", *STYLES],
            ["Input", "Herbarium", "Gongbi", "Sumi-e · no veins", "Clamped impasto"],
        ),
    ]:
        fig, axes = plt.subplots(
            len(rows), len(keys), figsize=((4.8 if keys[0] == "blade_raw" else 3) * len(keys), 20)
        )
        for i, (name, r) in enumerate(rows.items()):
            crop = specimen_crop([out / "evidence" / name / "input.png"])
            for j, key in enumerate(keys):
                ax = axes[i, j]
                path = out / "evidence" / name / (key + ".png")
                if path.exists():
                    if key.startswith("blade_"):
                        bark = path.with_name(key.replace("blade_", "bark_") + ".png")
                        blade = plt.imread(path)
                        ax.imshow(
                            np.concatenate(
                                (blade, plt.imread(bark) if bark.exists() else np.ones_like(blade)),
                                axis=1,
                            )
                        )
                    else:
                        with Image.open(path) as tile:
                            ax.imshow(tile if key == "detail" else tile.crop(crop))
                else:
                    ax.text(0.5, 0.5, "No visible contour", ha="center")
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if not i:
                    ax.set_title(headers[j], weight="bold")
                if not j:
                    ax.set_ylabel(name.replace("_", " ").title())
                if key.startswith("blade_") and j < 2:
                    ax.set_xlabel(
                        "Blade  " + optical(r)[4 + j] + "     Bark  " + optical(r)[6 + j], fontsize=8
                    )
        if keys[0] == "blade_raw":
            fig.text(
                0.5,
                0.009,
                "Paired crops: blade (left), bark (right)     •     P90 gradient  /  10–90% width (px)  /  soft halo (%)  /  core gaps (pixels)",
                ha="center",
                fontsize=12,
            )
        if keys[1] == "organs":
            fig.legend(
                [Line2D([], [], color=c, lw=3) for c in COLORS]
                + [Line2D([], [], color="#202020", marker="o", ls="")],
                [*GROUPS, "Petiole"],
                ncol=6,
                loc="lower center",
                frameon=False,
            )
        fig.tight_layout(rect=(0, 0.026, 1, 1))
        fig.savefig(out / f"gen_8unseen_{filename}.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), layout="constrained")
    x = np.arange(len(rows))
    for ax, key, title in zip(
        axes.flat,
        [
            HALO,
            WIDTH,
            "wind_frame_boundary_violations",
            "margin_to_midrib_flutter_ratio",
            "warped_ink_iou",
        ],
        [
            "Crown blade halo drop (percentage points)",
            "Crown blade width drop (pixels)",
            "Wind boundary violations",
            "Margin / midrib flutter",
            "Temporal ink IoU",
        ],
    ):
        if key in (WIDTH, HALO):
            vals = []
            for r in rows.values():
                m = r["optical"].get("blade", {})
                a, b = (m.get(k, {}).get(key) for k in ("raw", "v07"))
                vals.append(np.nan if a is None or b is None else (a - b) * (100 if key == HALO else 1))
            ax.bar(x, vals, color="#338978")
        else:
            methods = ("botanical", "canny") if key == "warped_ink_iou" else ("legacy", "coupled")
            for j, m in enumerate(methods):
                ax.bar(
                    x + (j - 0.5) * 0.4,
                    [r["wind"][m][key] for r in rows.values()],
                    0.4,
                    label=m,
                    color=["#617b96", "#d68748"][j],
                )
            ax.legend(frameon=False)
        ax.set_title(title, loc="left")
        ax.set_xticks(x, [s.replace("_", " ") for s in rows], rotation=30, ha="right", fontsize=8)
    axes.flat[-1].axis("off")
    fig.savefig(out / "gen_8unseen_quantitative_summary.png", dpi=150)
    plt.close(fig)
    crops = {name: specimen_crop(sorted((out / "evidence" / name).glob("frame_*.png"))) for name in show}
    frames = []
    for k in range(24):
        canvas = Image.new("RGB", (896, 744), "white")
        draw = ImageDraw.Draw(canvas)
        for i, (name, style) in enumerate(show.items()):
            x, y = 448 * (i % 2), 372 * (i // 2)
            with Image.open(out / "evidence" / name / f"frame_{k:02}.png") as im:
                tile = ImageOps.contain(im.crop(crops[name]), (444, 344), Image.Resampling.LANCZOS)
                canvas.paste(tile, (x + (448 - tile.width) // 2, y + 28 + (344 - tile.height) // 2))
            draw.text(
                (x + 10, y + 4),
                name.replace("_", " ").title()
                + " · "
                + (
                    {STYLES[0]: "Herbarium", STYLES[1]: "Gongbi", STYLES[2]: "Sumi-e"}.get(
                        style, "Photorealistic"
                    )
                ),
                font=font(18),
                fill="#203c32",
            )
        frames.append(canvas)
    atlas = Image.new("RGB", (896, 558))
    for i, frame in enumerate(frames):
        atlas.paste(frame.resize((149, 139)), (149 * (i % 6), 139 * (i // 6)))
    palette = atlas.quantize(colors=256)
    frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    frames[0].save(
        out / "gen_unseen_wind_and_npr_showcase.gif",
        save_all=True,
        append_images=frames[1:],
        duration=85,
        loop=0,
    )
