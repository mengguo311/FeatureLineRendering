"""Registered stock-SH3 comparisons and botanical proof plates."""

import json
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from brep_unified.schema_and_io import ROOT, load_gaussian_ply, save_gaussian_ply, require_camera_split
from brep_unified.scene_loader import load_scene_bundle, render_gaussian_cloud_gpu as render
from brep_unified.unified_clamping import load_anchor_bundle, certify_ply_constraints, audit
from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud
from brep_unified.unified_editor import bend_branch_and_canopy
from brep_unified.baselines_and_ablations import intra_leaf_strain
from iter2_evidence import (
    optical_targets,
    optical_camera,
    target_boundary,
    subset,
    zoom_metrics,
    gap_mask,
)
from iter3_evidence import plate, font
from run_unified_iter2_fusion import quality, png, dump
from run_botanical_iter2_clamping import CACHE, OUT, SPECIES, paths, inputs

METHODS = ("raw", "v05", "v07")
GRAD = "superzoom8x_edge_grad_p90"
WIDTH = "w_10_90_px"
HALO = "soft_alpha_halo_fraction"


def evaluate(scene):
    data = json.loads((CACHE / f"{scene}_train.json").read_text())
    _, graph, _ = inputs(scene)
    b = load_scene_bundle(scene, 0, 10000, original_train_rgb=True)
    require_camera_split(b.eval_views, "eval")
    graph_record = ROOT / "outputs/iter2/records" / f"{scene}_core.json"
    data["graph_train"] = json.loads(graph_record.read_text())["train"]
    assert set(data["graph_train"] + data["train"]).isdisjoint(v.view_name for v in b.eval_views)
    ply, anchor = paths(scene)
    a = load_anchor_bundle(anchor)
    clouds = [
        load_gaussian_ply(p)
        for p in (
            data["raw_path"],
            ROOT / "outputs/iter2/clamped_plys" / f"{scene}_unified_clamped.ply",
            ply,
        )
    ]
    data["reference"] = b.reference_source
    data["views"] = {}
    for v in b.eval_views:
        images = [render(c, v) for c in clouds]
        data["views"][v.view_name] = {
            key: dict(quality(rgb, v.rgb), gaps=int(gap_mask(images[0][1], alpha).sum()))
            for key, (rgb, alpha) in zip(METHODS, images)
        }
    data["quality"] = {
        key: {m: np.mean([r[key][m] for r in data["views"].values()]) for m in ("psnr", "ssim")}
        for key in METHODS
    }
    d = CACHE / scene
    d.mkdir(exist_ok=True)
    old = ROOT / "outputs/iter2/records" / f"{scene}_optical.json"
    # Missing legacy targets use the same raw-only organ selection as the prior benchmark.
    crops = (
        json.loads(old.read_text())
        if old.exists()
        else optical_targets(clouds[0], graph, b.eval_views[0])
    )
    v = b.eval_views[0]
    data["optical"] = {}
    for tag, spec in crops.items():
        assert spec["view"] == v.view_name
        camera = optical_camera(v, *spec["center"])
        rgb, alpha, z = render(clouds[0], camera, return_depth=True)
        images = [(rgb, alpha)] + [render(c, camera) for c in clouds[1:]]
        trim = target_boundary(
            subset(clouds[0], graph.entities[spec["entity"]].gaussian_indices), camera, z
        )
        scores = zoom_metrics(images, True, trim)
        for key, (im, al), score in zip(METHODS, images, scores):
            png(d / f"{tag}_{key}.png", im)
            score["gaps"] = int(gap_mask(alpha, al).sum())
        delta = images[-1][1] - alpha
        bg = np.array([0.13, 0.16, 0.20])
        ink = np.where(delta[..., None] < 0, [0.18, 0.86, 0.91], [1, 0.57, 0.20])
        png(d / f"{tag}_delta.png", bg + (ink - bg) * np.minimum(abs(delta[..., None]) / 0.25, 1))
        data["optical"][tag] = dict(
            methods=dict(zip(METHODS, scores)), **{k: spec[k] for k in ("center", "entity", "view")}
        )
    op = bend_branch_and_canopy(clouds[-1], graph, a, angle=28.0)
    certify_ply_constraints(op.cloud, op.bundle)
    posed = load_gaussian_ply(save_gaussian_ply(CACHE / f"{scene}_posed.ply", op.cloud))
    data["bend"] = dict(
        degrees=28,
        fork_gap=op.fork_gap,
        **intra_leaf_strain(clouds[-1], posed, graph, a),
        violations=audit_botanical_dual_axis_cloud(posed, op.bundle),
        audit=audit(posed, op.bundle),
    )
    if data["bend"]["audit"] or any(data["bend"]["violations"].values()):
        raise AssertionError("Posed PLY violates covariance bounds")
    dump(CACHE / f"{scene}_result.json", data)


def metric(m):
    w = m[WIDTH]
    return (
        f"{m[GRAD]:.4f} / {w:.2f} / {100*m[HALO]:.2f} / {m['gaps']}"
        if w is not None
        else f"{m[GRAD]:.4f} / — / {100*m[HALO]:.2f} / {m['gaps']}"
    )


def report():
    records = {s: json.loads((CACHE / f"{s}_result.json").read_text()) for s in SPECIES}
    for r in records.values():
        r["optical_targets"] = {
            tag: {
                name: all(
                    scores["methods"]["v07"][field] is not None
                    and scores["methods"][baseline][field] is not None
                    and scores["methods"]["v07"][field] < scores["methods"][baseline][field]
                    for baseline in ("raw", "v05")
                )
                for name, field in (("less_halo_than_both", HALO), ("narrower_than_both", WIDTH))
            }
            for tag, scores in r["optical"].items()
        }
        r["violation_percent"] = {
            key: 100 * r["violations"][key] / max(1, r[denom])
            for key, denom in (
                ("margin", "leaf_margin_bound_rows"),
                ("sheet", "sheet_bound_rows"),
                ("stem", "stem_interior_rows"),
                ("centerline", "center_bound_rows"),
            )
        }
    dump(OUT / "BOTANICAL_ITER2_REPORT.json", records)
    md = [
        "# Held-out botanical SH3 benchmark",
        "",
        "Each quality cell gives mean PSNR (dB) / SSIM over the full registered held-out roster. "
        "Ficus uses original RGB, cotton rose and rubber tree use orbit references, and the other "
        "three species use canonical source-model renders.",
        "",
        "| Species | Views | Raw | Prior v05 | Botanical v07 |",
        "|---|---:|---:|---:|---:|",
    ]
    for s, r in records.items():
        md.append(
            "| "
            + " | ".join(
                [s, str(len(r["views"]))]
                + [f"{r['quality'][k]['psnr']:.2f} / {r['quality'][k]['ssim']:.4f}" for k in METHODS]
            )
            + " |"
        )
    md += [
        "",
        "The paired 8× profile cells give gradient P90 / width (px) / soft-alpha halo (%) / core gap pixels. "
        "All three models share the raw-defined organ band and valid profiles. A core gap is a pixel with "
        "rendered alpha below 0.15 inside the 5×5-eroded raw alpha > 0.95 region. Bonsai and flowers "
        "use the prior benchmark’s raw-only crop selection rule because they lack registered crop files.",
        "",
        "| Species | Organ | Profiles | Raw | Prior v05 | Botanical v07 |",
        "|---|---|---:|---|---|---|",
    ]
    w, h, left = 340, 381, 158
    image, draw = plate(
        "Leaf and bark boundaries at 8× optical zoom",
        "P90 / 10–90% width (px) / halo (%) / core gap pixels     •     Cyan: lower alpha. Amber: higher alpha. Saturation at |Δα| = 0.25.",
        ["Raw 3DGS", "Prior v05", "Botanical dual-axis v07", "Alpha change · v07 − raw"],
        12,
        w,
        h,
        left,
    )
    row = 0
    for s, r in records.items():
        for tag in ("blade", "bark"):
            m = r["optical"][tag]["methods"]
            md.append(
                "| "
                + " | ".join(
                    [s, tag, str(m["raw"]["paired_profiles"])] + [metric(m[k]) for k in METHODS]
                )
                + " |"
            )
            y = 158 + row * (h + 12)
            draw.text((16, y + 12), s.replace("_", " "), font=font(18, "bold"), fill="#173c43")
            draw.text((16, y + 41), tag, font=font(18), fill="#173c43")
            draw.text(
                (16, y + 70), f"{m['raw']['paired_profiles']} profiles", font=font(16), fill="#426966"
            )
            for j, k in enumerate((*METHODS, "delta")):
                x = left + j * (w + 12)
                with Image.open(CACHE / s / f"{tag}_{k}.png") as tile:
                    image.paste(tile.resize((w, w), Image.Resampling.LANCZOS), (x, y))
                if k in METHODS:
                    score = m[k]
                    width = "—" if score[WIDTH] is None else f"{score[WIDTH]:.2f} px"
                    draw.text(
                        (x, y + w + 2),
                        f"P90 {score[GRAD]:.4f}    Width {width}",
                        font=font(15, "mono"),
                        fill="#173c43",
                    )
                    draw.text(
                        (x, y + w + 21),
                        f"Halo {100*score[HALO]:.2f}%    Gaps {score['gaps']}",
                        font=font(15, "mono"),
                        fill="#173c43",
                    )
            row += 1
    image.save(OUT / "botanical_iter2_6species_8x_leaf_bark_proof.png")
    md += [
        "",
        "Frozen percentage compares all standard float32 SH3 vertex fields against source rows. For inputs "
        "with a filter_3D field the reference folds that filter into the standard scales and opacity once. "
        "Counts of clamped rows include M2 children.",
        "",
        "| Species | Frozen % of source | Margin | Sheet | Stem clamped / bound | Leaf fringe | Violations margin/sheet/stem/centerline | 28° fork gap | Intra-leaf RMSE | Posed violations | Held-out v07 gap pixels |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for s, r in records.items():
        counts = "/".join(str(r["violations"][k]) for k in ("margin", "sheet", "stem", "centerline"))
        md.append(
            f"| {s} | {r['identical_source_pct']:.3f} | {r['margin_rows']} | {r['sheet_thickness_clamped_rows']} | {r['stem_clamped']} / {r['stem_interior_rows']} | {r['leaf_fringe']} | {counts} | {r['bend']['fork_gap']:.5f} | {r['bend']['intra_leaf_strain_rmse']:.2e} | {r['bend']['audit']} | {sum(v['v07']['gaps'] for v in r['views'].values())} |"
        )
    md += ["", "## Optical target checks", ""]
    for tag in ("blade", "bark"):
        for flag, label in (
            ("less_halo_than_both", "lower halo"),
            ("narrower_than_both", "narrower width"),
        ):
            misses = [s for s, r in records.items() if not r["optical_targets"][tag][flag]]
            result = f"{len(records)-len(misses)}/{len(records)} species"
            if misses:
                result += ". Exceptions include " + ", ".join(misses)
            md.append(f"- {tag.capitalize()}, {label} than both baselines in {result}.")
    (OUT / "BOTANICAL_ITER2_TABLES.md").write_text("\n".join(md) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), layout="constrained")
    x = np.arange(len(records))
    for ax, (tag, field, label) in zip(
        axes.flat,
        [
            ("blade", HALO, "Leaf halo reduction (percentage points)"),
            ("blade", WIDTH, "Leaf width reduction (px)"),
            ("bark", HALO, "Bark halo reduction (percentage points)"),
            (None, "ssim", "Held-out SSIM"),
        ],
    ):
        keys = METHODS[1:] if tag else METHODS
        for i, k in enumerate(keys):
            vals = []
            for r in records.values():
                if tag:
                    scores = r["optical"][tag]["methods"]
                    raw, current = scores["raw"][field], scores[k][field]
                    vals.append(
                        np.nan
                        if raw is None or current is None
                        else (raw - current) * (100 if field == HALO else 1)
                    )
                else:
                    vals.append(r["quality"][k]["ssim"])
            ax.bar(
                x + (i - (len(keys) - 1) / 2) * 0.23,
                vals,
                0.23,
                label=k,
                color={"raw": "#909ba4", "v05": "#bb7849", "v07": "#19796b"}[k],
            )
        ax.axhline(0, color="#616d69", lw=0.7)
        ax.set_xticks(x, [s.replace("_", "\n") for s in records])
        ax.set_title(label, loc="left")
        if tag:
            ax.legend(frameon=False, ncol=3)
        else:
            ax.set_ylim(0, 1.15)
            ax.legend(frameon=False, ncol=3, loc="upper center")
            for i, r in enumerate(records.values()):
                ax.text(i, 1.01, f"{r['quality']['v07']['ssim']:.4f}", ha="center", fontsize=9, color="#19796b")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].set_xlabel(
        f"Reloaded cap violations across six species: {sum(sum(r['violations'].values()) for r in records.values())}"
    )
    fig.savefig(OUT / "botanical_iter2_6species_halo_width_charts.png", dpi=160)
    plt.close(fig)
