"""Camera-matched 16x GPU crops and aggregate trade-offs for Bound to Bloom."""

import json
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from brep_unified.scene_loader import render_gaussian_cloud_gpu
from brep_unified.schema_and_io import load_gaussian_ply
from iter3_evidence import font
from run_siggraph_rank1_benchmark import (
    bc,
    OUT,
    Q,
    camera,
    screen,
    silhouette,
    real_inputs,
    append_children,
    STRESS,
)

INK = "#142431"
TEAL = "#00eee0"
RED = "#ff354f"
W, H = 308, 218


def panel(cloud, ch, view):
    leaf = bc.subset(cloud, ch.ids)
    rgb, alpha = render_gaussian_cloud_gpu(leaf, view)
    p = screen(ch.rim, view)
    mask = silhouette(p, W)
    offset = (W - H) // 2
    sl = slice(offset, offset + H)
    mask, alpha = mask[sl], alpha[sl]
    bleed = np.sum(alpha * (1 - mask), dtype=float)
    interior = 100 * np.sum(alpha * mask, dtype=float) / max(1, mask.sum())
    image = Image.fromarray(np.uint8(255 * rgb))
    draw = ImageDraw.Draw(image)
    ids, _, a, b, _ = bc.measure_blade(cloud, ch)
    ids = ids[np.minimum(a, b) < Q]
    xy = screen(cloud.means[ids], view)
    ok = (np.abs(xy - W / 2) < [W / 2, H / 2]).all(1)
    ids, xy = ids[ok], xy[ok]
    if len(ids):
        # Project the actual 3D q-ellipsoid with the local pinhole derivative.
        R = view.w2c[:3, :3]
        xyz = (cloud.means[ids] - view.cam_center) @ R.T
        grad = R[:2] - xyz[:, :2, None] / xyz[:, 2:, None] * R[2]
        A = grad @ bc._factor(cloud, ids) * (view.fx * Q / xyz[:, 2, None, None])
        u, s, _ = np.linalg.svd(A, full_matrices=False)
        t = np.linspace(0, np.pi * 2, 96)
        circles = (u * s[:, None, :]) @ np.stack([np.cos(t), np.sin(t)])
        for j in np.argsort(-cloud.opacities[ids] * np.minimum(s[:, 0], 30))[:10]:
            curve = xy[j] + circles[j].T
            draw.line(list(map(tuple, curve)), fill=RED, width=2)
    path = list(map(tuple, np.vstack([p, p[0]])))
    draw.line(path, fill=INK, width=5)
    draw.line(path, fill=TEAL, width=3)
    image = image.crop((0, offset, W, offset + H))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((6, H - 30, W - 6, H - 5), radius=5, fill=INK)
    draw.text((14, H - 27), f"out {bleed:,.0f}   in {interior:.1f}%", fill="white", font=font(16))
    draw.text(
        (W - 12, H - 27),
        f"×{len(ids)}",
        fill=RED if len(ids) else TEAL,
        anchor="ra",
        font=font(16, "bold"),
    )
    return image, dict(exterior_alpha=bleed, interior_pct=interior, violations=len(ids))


def specimen(scene):
    canvas = Image.new("RGB", (4 * (W + 6), 5 * (H + 6)), "#f4f4f1")
    rows = {}
    for h, pose in enumerate(("rest", "60", "90")):
        raw, first, c, atlas, _ = real_inputs(scene, pose)
        if h == 0:
            k = max(range(len(atlas)), key=lambda j: len(atlas[j].ids))
            ch = atlas[k]
            ids, _, a, b, _ = bc.measure_blade(c, ch)
            bad = ids[np.minimum(a, b) < Q]
            # Pick a stressed rim station once, then hold the material index.
            radius = np.ptp(ch.rim, axis=0).max() * 0.085
            scores = cKDTree(c.means[bad]).query_ball_point(ch.rim, radius, return_length=True)
            station = np.argmax(scores)
        ch = atlas[k]
        axes = np.linalg.svd(ch.rim - ch.rim.mean(0), full_matrices=False)[2]
        if not h:
            basis = axes.copy()
        axes *= np.sign((axes * basis).sum(1))[:, None]
        view = camera(ch.rim, axes, W, 16 * 96 / W, ch.rim[station])
        folder = OUT / scene / pose
        with np.load(folder / "parents.npz", allow_pickle=False) as z:
            split = append_children(ch, z["parents"], len(c.means))
        for v in range(5):
            source, binding = (raw, first[k]) if v == 0 else (c, ch)
            if v in (1, 3, 4):
                source, charts, _ = bc.repair_blades(c, [ch], isotropic=v == 1, split=v == 4)
                binding = charts[0]
            im, stats = panel(source, binding, view)
            rows[f"{pose}/V{v}"] = stats
            canvas.paste(im, (h * (W + 6), v * (H + 6)))
            if h == 2:
                loaded = load_gaussian_ply(folder / f"V{v}.ply")
                im, stats = panel(loaded, first[k] if v == 0 else split if v == 4 else ch, view)
                rows[f"reload/V{v}"] = stats
                canvas.paste(im, (3 * (W + 6), v * (H + 6)))
    canvas.save(OUT / scene / "crops.png")
    (OUT / scene / "crops.json").write_text(
        json.dumps(dict(leaf=k, station=int(station), rows=rows), indent=2)
    )


def hero():
    names = ("cotton_rose", "ficus", "brassica")
    paper = "#f4f4f1"
    image = Image.new("RGB", (216 + 3 * (4 * (W + 6) + 20), 1440), paper)
    draw = ImageDraw.Draw(image)
    draw.text((36, 18), "Bound to Bloom", font=font(62, "bold"), fill=INK)
    draw.text(
        (670, 39),
        "Whole-boundary support after deformation    /    16× optical detail",
        font=font(36),
        fill=INK,
    )
    draw.rectangle((0, 100, image.width, 104), fill=INK)
    for i, name in enumerate(names):
        x = 208 + i * (4 * (W + 6) + 20)
        draw.text((x, 120), name.replace("_", " ").title(), font=font(33, "bold"), fill=INK)
        for j, title in enumerate(
            ["Rest", "60° twist + 30° bend", "90° twist + 45° bend", "90°  /  SH3 reload"]
        ):
            draw.text((x + j * (W + 6), 171), title, font=font(23), fill=INK)
        image.paste(Image.open(OUT / name / "crops.png"), (x, 215))
    for v, label in enumerate(
        ["Jacobian", "Isotropic", "Nearest edge", "LogDet", "LogDet + split"]
    ):
        y = 280 + v * (H + 6)
        draw.text((28, y), f"V{v}", font=font(40, "bold"), fill=INK if v < 3 else "#006a65")
        draw.text((28, y + 62), label, font=font(21), fill=INK)
    draw.rectangle((28, 1372, 88, 1380), fill="#00bcae")
    draw.text((110, 1356), "Posed rim", font=font(28), fill=INK)
    draw.ellipse((355, 1360, 417, 1389), outline=RED, width=4)
    draw.text(
        (440, 1356),
        "Puncturing support at 2.78σ   •   up to ten shown per crop",
        font=font(28),
        fill=INK,
    )
    draw.text(
        (1460, 1356),
        "out   Exterior alpha sum                 in   Interior alpha coverage                 ×   Violating centers in crop",
        font=font(28),
        fill=INK,
    )
    image.save(OUT / "rank1_bound_to_bloom_16x_killer_figure.png")


def pareto(groups):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    colors = ["#52677d", "#c76b1d", "#8c5bb6", "#277da1", "#008673"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8))
    fig.subplots_adjust(left=0.075, bottom=0.21, right=0.975, top=0.755, wspace=0.22)
    fig.text(
        0.037,
        0.905,
        "Bound to Bloom    /    Coverage versus spill",
        fontsize=23,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.037,
        0.845,
        "Lower exterior alpha and higher interior retention are preferable. Dashed segments connect non-dominated means.",
        fontsize=12,
        color=INK,
    )
    for ax, (label, data) in zip(axes, groups.items()):
        ax.set_title(label, loc="left", fontsize=14, pad=16, weight="bold", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#92a5aa")
        ax.grid(True, alpha=0.18)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:,.0f}"))
        ax.set_xlabel("Exterior alpha sum   ·   log scale", labelpad=10)
        ax.set_ylabel("Interior alpha relative to V0 (%)")
        dots = []
        for v in range(5):
            x, y, t = np.mean(
                [
                    [r[f"V{v}"][key] for key in ("bleed", "retention_pct", "major_pct")]
                    for r in data
                ],
                axis=0,
            )
            dots.append((x, y))
            ax.scatter(x, y, s=140, color=colors[v], edgecolor="white", linewidth=1.6, zorder=3)
            offset = [(-12, -20), (11, 0), (-12, 0), (10, -14), (8, 23)][v]
            ax.annotate(
                f"V{v}   {t:.1f}%",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                ha="right" if offset[0] < 0 else "left",
                va="center",
                color=colors[v],
                weight="bold",
                fontsize=11,
            )
        frontier = []
        for x, y in sorted(dots):
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
        ax.plot(*zip(*frontier), linestyle="--", color="#90a1ab", zorder=1)
        ax.margins(0.13, 0.15)
    fig.text(
        0.04,
        0.055,
        "Labels give major-axis retention within each input cloud. Real V1, V3 and V4 use the released V2 input. Each pose has equal weight.",
        color=INK,
        fontsize=11,
    )
    fig.savefig(OUT / "rank1_pareto_exterior_vs_interior.png", dpi=190)
    plt.close(fig)
