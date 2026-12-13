"""GPU splat study and annotated material-space measurements for Rank 2."""

from copy import copy
from dataclasses import replace
import os
import shutil
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
from run_siggraph_rank2_benchmark import (
    OUT,
    assets,
    wind,
    vein,
    impulse_fixture,
    impulse_field,
    collision,
    contact,
    unit,
)

BG = "#0c1729"
LINE = "#32465f"
TEXT = "#eef4fc"
MUTED = "#aac0d8"
A = "#ffb356"
B = "#6ed0ff"
LILAC = "#c5adff"
WIDTH, HEIGHT = 1440, 1024


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
    )


def blades():
    rig = wind.build_botanical_wind_rig(*assets("cotton_rose"), mechanics="M3")
    parts = [
        l for l in rig.leaves if l.width > 0.5 and len(l.record["lateral_vein_curve_ids"]) >= 8
    ]
    leaf = max(parts, key=lambda l: np.linalg.norm(l.modes[:, 2]))
    x = unit(leaf.spine[-1] - leaf.spine[0])
    y = unit(np.cross(leaf.normal, x))
    z = unit(np.cross(x, y))
    axes = np.stack([x, 0.60 * y - 0.80 * z])
    paths = []
    for k in (0.25, 1.0, 4.0):
        l = copy(leaf)
        l.moduli = replace(leaf.moduli, midrib_stiffness=k, lateral_vein_stiffness=k)
        veins = [c.points_3d for c in l.owned if c.vein_order == 2]
        l.material = wind._material(leaf.material.x, l.spine, veins, l.width, l.moduli)
        vein.set_modes(l, rig.air.cfg.loop_seconds)
        poses = []
        for t in np.arange(72) * 2 * np.pi / 72:
            p = wind._blade(
                rig, l, t, l.spine[0], np.eye(3), False, True, l.material, coupled=True
            )[0]
            poses.append((p - l.spine[0]) @ axes.T)
        paths.append(poses)
    coords = np.array(paths)
    rim = next(i for i, c in enumerate(l.owned, 1) if c.curve_id == l.record["margin_curve_id"])
    boundary = coords[:, :, slice(*l.offsets[rim : rim + 2])].reshape(-1, 2)
    center = (boundary.min(0) + boundary.max(0)) / 2
    scale = min(np.array([398, 224]) / np.ptp(boundary, axis=0))
    return leaf, (coords - center) * scale + [218, 118]


def splats(leaf, p, device):
    """Rasterize posed Gaussian samples with separable Gaussian accumulation."""
    import torch
    import torch.nn.functional as F

    h, w = 236, 436
    xy = torch.as_tensor(p[:, : len(leaf.ids)], device=device).round().long()
    x, y = xy.unbind(-1)
    ids = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    acc = torch.zeros((3, h * w), device=device)
    acc.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float32))
    g = torch.exp(-torch.arange(-6, 7, device=device) ** 2 / 10.0)
    a = F.conv2d(acc.view(3, 1, h, w), g.view(1, 1, 1, -1), padding=(0, 6))
    a = F.conv2d(a, g.view(1, 1, -1, 1), padding=(6, 0)).reshape(3, h, w)
    rgb = torch.tensor(
        [[254.0, 170.0, 66.0], [114.0, 193.0, 255.0], [185.0, 158.0, 255.0]], device=device
    )
    color = (0.35 + 0.6 * (1 - torch.exp(-a * 0.45)))[:, :, :, None] * rgb[:, None, None]
    return color.byte().cpu().numpy()


def render():
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    leaf, paths = blades()
    state, r, x = impulse_fixture(8, 12.5)
    field = contact.SeamField(r, r.order)
    n = len(x)
    y = r.points[:n, 1]
    axis = np.flatnonzero(y == 0)
    upper = np.array([np.flatnonzero(x == i)[-1] for i in range(81)])
    lower = np.array([np.flatnonzero(x == i)[0] for i in range(81)])
    trace = collision()
    tip = trace[:, 0]
    frames = []
    for frame in range(72):
        image = Image.new("RGB", (WIDTH, HEIGHT), BG)
        d = ImageDraw.Draw(image)

        def label(x, y, s, size=20, color=TEXT, bold=False, anchor="lm"):
            d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

        def line(p, color, width):
            d.line(list(map(tuple, p)), fill=color, width=width, joint="curve")

        def dot(p, color, size):
            i, j = p
            d.ellipse((i - size, j - size, i + size, j + size), fill=color)

        label(43, 44, "Veins in the Wind", 35, TEXT, True)
        label(1388, 44, "A   Driven blade", 20, A, True, "rm")
        label(1136, 44, "B   Resting blade", 20, B, True, "rm")
        for j in (84, 390, 676):
            line([(42, j), (1398, j)], LINE, 2)
        label(45, 120, "01    Independent impulse", 24, TEXT, True)
        label(
            1396,
            120,
            "8 sp initial gap    /    dashed lines mark rest positions",
            19,
            MUTED,
            False,
            "rm",
        )
        if frame >= 5:
            for j in range(6):
                vein.step_causal_vein_dynamics(
                    state, 1 / 240, 0, [-440.0, 0] if frame == 5 and j == 0 else 0
                )
        for k, (mode, name) in enumerate([("M1", "Global spline"), ("M3", "Local rod")]):
            disp = impulse_field(state, r, x, mode, field if not k else None)
            ox = 78 + k * 704
            label(ox, 166, mode + "   " + name, 21, TEXT, True)
            label(ox + 564, 166, f"B motion   {abs(disp[1,axis[-1],2]):.2f} sp", 19, B, True, "rm")
            for i, col in enumerate([A, B]):
                rest = 288 - i * 54
                for j in range(ox, ox + 563, 17):
                    line([(j, rest), (j + 8, rest)], MUTED, 1)
                q = disp[i]
                xy = np.column_stack([ox + 7 * (x + q[:, 0]), rest - 7 * q[:, 2] + 0.63 * y])
                poly = np.vstack([xy[upper], xy[lower[::-1]]])
                d.polygon(
                    list(map(tuple, poly)), fill=["#a25c28", "#25729f"][i], outline=col, width=2
                )
                line(xy[axis], col, 2)
                for j in range(8, 72, 8):
                    for edge in (upper, lower):
                        line([xy[axis[j]], xy[edge[j + 6]]], col, 1)
                dot(xy[axis[-1]], col, 4)
                label(ox - 16, rest, "AB"[i], 17, col, True, "rm")
        label(45, 431, "02    Collision and release", 24, TEXT, True)
        label(1396, 431, "4 sp initial gap    /    frictionless contact", 19, MUTED, False, "rm")
        idx = max(0, (frame - 5) * 5 - 3)
        state2, _, _ = impulse_fixture(4, 0)
        if frame >= 5:
            state2.q[:] = trace[idx, 1:3]
        pair = state2.geometry()[0]
        for i, col in enumerate([A, B]):
            pos = np.column_stack([78 + 8 * pair[i, :, 0], 592 - 7 * pair[i, :, 2]])
            line(pos, col, 5)
            dot(pos[0], col, 6)
            dot(pos[-1], col, 5)
            label(62, pos[0, 1], "AB"[i], 17, col, True, "rm")
        x0 = 826
        label(x0, 483, "Minimum gap", 19, MUTED)
        label(1383, 483, f"{tip[idx] if frame>=5 else 4:.2f} sp", 20, TEXT, True, "rm")
        for val in (0, 4):
            h = 632 - 25 * val
            label(x0 - 15, h, str(val), 16, MUTED, False, "rm")
            line([(x0, h), (1384, h)], LINE, 2)
        plot = np.column_stack([x0 + np.arange(331) * 558 / 330, 632 - 25 * tip[:331]])
        line(plot, "#495e79", 2)
        if frame >= 5:
            line(plot[: idx + 1], LILAC, 3)
            dot(plot[idx], TEXT, 5)
        label(45, 717, "03    Vein stiffness", 24, TEXT, True)
        label(
            1396,
            717,
            "Cotton rose    /    same wind and blade    /    midrib + lateral veins",
            19,
            MUTED,
            False,
            "rm",
        )
        colors = splats(leaf, paths[:, frame], device)
        for i, name in enumerate(("Soft    0.25×", "Default    1×", "Stiff    4×")):
            ox = 36 + i * 467
            p = paths[i, frame]
            mask = Image.new("L", (436, 236))
            for c, a, b in zip(leaf.owned, leaf.offsets[1:-1], leaf.offsets[2:]):
                if c.curve_id == leaf.record["margin_curve_id"]:
                    ImageDraw.Draw(mask).polygon(list(map(tuple, p[a:b])), fill=255)
                    image.paste(Image.fromarray(colors[i]), (ox, 775), mask)
                    line(p[a:b] + [ox, 775], [A, B, LILAC][i], 2)
                    break
            for c, a, b in zip(leaf.owned, leaf.offsets[1:-1], leaf.offsets[2:]):
                if c.vein_order:
                    line(p[a:b] + [ox, 775], TEXT, 3 if c.vein_order == 1 else 1)
            label(ox + 218, 762, name, 20, [A, B, LILAC][i], True, "mm")
        frames.append(image)
    return frames


def media():
    frames = render()
    prefix = OUT / "rank2_two_leaf_impulse_and_vein"
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    mp4 = f"{prefix}_24fps.mp4"
    with subprocess.Popen(
        [
            exe,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "faststart",
            mp4,
        ],
        stdin=subprocess.PIPE,
    ) as process:
        for f in frames:
            process.stdin.write(f.tobytes())
    if process.returncode:
        raise RuntimeError("Encoding failed")
    gif = [
        frames[k].resize((900, 640), Image.Resampling.LANCZOS)
        for k in np.linspace(0, 71, 48).round().astype(int)
    ]
    gif[0].save(
        f"{prefix}_20fps.gif", save_all=True, append_images=gif[1:], duration=50, loop=0, disposal=2
    )
    return frames


def figure(report, frames):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    ink = "#14263e"
    colors = ["#bc5320", "#8656bf", "#006eb0"]
    modes = ("M1", "M2", "M3")
    fig = plt.figure(figsize=(19, 12), facecolor="white")
    fig.text(0.036, 0.947, "Veins in the Wind", fontsize=29, weight="bold", color=ink)
    fig.text(
        0.966,
        0.95,
        "CONTACT-LOCAL BLADE MECHANICS     /     8 PLANTS   •   48 PHASES",
        ha="right",
        fontsize=13,
        color="#466386",
    )

    def title(x, y, s):
        fig.text(x, y, s, color=ink, weight="bold", fontsize=17)

    title(0.036, 0.873, "A    Impulse leakage")
    title(0.395, 0.873, "B    Elastic fidelity after projection")
    title(0.036, 0.413, "C    Independent impulse, release and stiffness response")

    def style(ax):
        ax.tick_params(labelsize=10, colors=ink, length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis="x", color="#dce4ea", zorder=0)
        ax.set_axisbelow(True)

    ax = fig.add_axes([0.058, 0.528, 0.266, 0.275])
    style(ax)
    gaps = report["analytic"]["gaps"]
    x = list(map(int, gaps))
    m1 = np.array([v["M1"]["causal"] for v in gaps.values()])
    ax.fill_between(x, 0, m1, color="#fbeddf")
    for m, col, mark, size in zip(modes, colors, ["o", "s", "o"], [7, 9, 4]):
        y = [v[m]["causal"] for v in gaps.values()]
        ax.plot(x, y, color=col, marker=mark, ms=size, lw=2.5)
    ax.set(xticks=x, ylim=(-0.055, 1.02), xlim=(1, 49))
    ax.set_xlabel("Initial gap in median spacings", fontsize=12, color=ink, labelpad=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.text(5, 0.88, f"M1   {m1[0]:.1%} at 2 sp", fontsize=12, color=colors[0], weight="bold")
    ax.text(26, 0.49, "Median over 16\nlattice offsets", fontsize=12, color=ink)
    ax.text(30, 0.16, "M2 = M3 = 0", fontsize=11, color=colors[2], weight="bold")
    samples = list(report["plants"].values())
    labels = [
        "Cotton rose",
        "Rubber tree",
        "Brassica",
        "Golden pothos",
        "Green pepper",
        "Lucky bamboo",
        "Ficus",
        "White flag bush",
    ]
    metrics = [
        ("strain", "Strain  %", 13),
        ("width", "Width  %", 13),
        ("tilt", "Tilt  °", 14),
        ("apex_pct", "Apex  %", 500),
        ("contrast_pct", "Control  %", 110),
    ]
    for k, (metric, name, cap) in enumerate(metrics):
        ax = fig.add_axes([0.484 + 0.098 * k, 0.528, 0.086, 0.275])
        style(ax)
        ax.set_title(name, fontsize=12, color=ink, weight="bold", pad=10)
        ax.set(
            yticks=np.arange(8),
            yticklabels=labels if k == 0 else [],
            ylim=(7.55, -0.55),
            xlim=(-cap * 0.06, cap),
        )
        for j in range(8):
            ax.axhline(j, color="#edf2f5", lw=1, zorder=0)
        for j, (mode, color, mark) in enumerate(zip(modes, colors, ["o", "s", "D"])):
            vals = [s[mode][metric] if k >= 3 else s[mode][metric]["p95"] for s in samples]
            ax.scatter(vals, np.arange(8) + 0.183 * (j - 1), s=32, marker=mark, c=color, zorder=4)
        if k >= 3:
            ax.axvline(100, lw=1, ls="--", color=ink)
    fig.legend(
        [Line2D([], [], lw=0, color=c, marker=m, ms=8) for c, m in zip(colors, "osD")],
        ["M1  Global spline", "M2  Organ splines", "M3  Local rods"],
        loc="center right",
        bbox_to_anchor=(0.975, 0.881),
        frameon=False,
        ncol=3,
        fontsize=11,
        handletextpad=0.3,
        columnspacing=1.3,
    )
    fig.text(
        0.395,
        0.475,
        "Strain, width drift and tilt show P95 errors. Apex motion and stiffness contrast use M0 as 100%.",
        color=ink,
        fontsize=11,
    )
    # Show the same impulse on both fields, three times after impact and the
    # material triplet. All strips are direct crops of the simulation frames.
    panel = Image.new("RGB", (1440, 525), BG)
    panel.paste(frames[13].crop((0, 141, 1440, 395)), (0, 16))
    for k, idx in enumerate((5, 7, 15)):
        section = frames[idx].crop((20, 462, 760, 666)).resize((473, 150), Image.Resampling.LANCZOS)
        panel.paste(section, (4 + 480 * k, 333))
        ImageDraw.Draw(panel).text(
            (240 + 480 * k, 310),
            ["Approach", "Impact", "Separation"][k],
            font=font(23, True),
            fill=TEXT,
            anchor="mm",
        )
    # Preserve aspect ratios by arranging the impulse and contact strips
    # on the left and a vertically stacked set of larger real blades on the right.
    strip = Image.new("RGB", (2020, 525), BG)
    strip.paste(panel.crop((0, 0, 1440, 525)))
    draw = ImageDraw.Draw(strip)
    draw.line((1440, 20, 1440, 505), fill=LINE, width=2)
    for i, name in enumerate(("0.25×", "1×", "4×")):
        x = 36 + 467 * i
        tile = frames[13].crop((x, 775, x + 436, 1011)).resize((310, 168), Image.Resampling.LANCZOS)
        strip.paste(tile, (1640, 4 + 172 * i))
        draw.text(
            (1545, 86 + 172 * i), name, font=font(28, True), fill=[A, B, LILAC][i], anchor="mm"
        )
    ax = fig.add_axes([0.036, 0.018, 0.93, 0.37])
    ax.imshow(strip)
    ax.axis("off")
    fig.text(
        0.963,
        0.416,
        "A  Driven blade      B  Resting blade      •      Cotton rose under the same wind",
        color=ink,
        fontsize=11,
        ha="right",
    )
    fig.savefig(
        OUT / "rank2_veins_in_the_wind_ablation_figure.png",
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.25,
    )
    plt.close(fig)
