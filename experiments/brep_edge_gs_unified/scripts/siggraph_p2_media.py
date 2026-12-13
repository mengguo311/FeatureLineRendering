"""Build the systems plate and encode an orbit captured from resident CUDA frames."""

import os
import shutil
import subprocess
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from run_siggraph_p2_gpu_benchmark import OUT, SCENES, LABELS, STAGES, gpu, read, rank2
from brep_unified.schema_and_io import CalibratedView, ROOT
from time import perf_counter


def unit(v):
    return v / np.linalg.norm(v)


def orbit(r):
    basis = r.d.basis.cpu().numpy().astype(float)
    up = unit(np.cross(*basis))
    x = r.d.rest_centers.cpu().numpy()[r.d.opacity.cpu().numpy() > 0.03]
    axes = np.vstack((basis, up))
    q = x @ axes.T
    center = np.quantile(q, [0.0005, 0.9995], axis=0).mean(0) @ axes
    radius = np.quantile(np.linalg.norm(x - center, axis=1), 0.9995)
    views = []
    for j in range(180):
        angle = 2 * np.pi * j / 180
        forward = -unit(np.cos(angle) * basis[0] + np.sin(angle) * basis[1] + 0.25 * up)
        eye = center - 3.6 * radius * forward
        right = unit(np.cross(forward, up))
        w = np.eye(4)
        w[:3, :3] = [right, np.cross(forward, right), forward]
        w[:3, 3] = -w[:3, :3] @ eye
        views.append(
            gpu.camera_gpu(
                CalibratedView(
                    str(j),
                    "p2",
                    800,
                    800,
                    1210.0,
                    1210.0,
                    399.5,
                    399.5,
                    w,
                    np.linalg.inv(w),
                    eye,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            )
        )
    return views


def executable():
    return (
        os.environ.get("FFMPEG")
        or shutil.which("ffmpeg")
        or str(next((ROOT / ".cache/formatters/imageio_ffmpeg/binaries").glob("ffmpeg-linux*")))
    )


def font(size, weight=""):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans" + weight + ".ttf", size)


def capture():
    plants = [gpu.load_gpu_rig_cache(OUT / (s + ".npz")) for s in ["ficus", "cotton_rose"]]
    views = list(map(orbit, plants))
    video = OUT / "p2_realtime_orbit_wind_npr_60fps.mp4"
    gif = OUT / "p2_realtime_orbit_wind_npr_20fps.gif"
    encoder = subprocess.Popen(
        [
            executable(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            "60",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ],
        stdin=subprocess.PIPE,
    )
    names = ["SH3", "HERBARIUM", "GONGBI", "SUMI-E"]
    styles = (None, *gpu.STYLES)
    sequence = [0, 2, 3, 1, 0]
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(6)] for _ in range(4)]
    log = []
    for tick in range(-30, 180):
        j = tick % 180
        # Four transitions centered at successive quarter-orbit midpoints.
        k = min(3, j // 45)
        a, b = sequence[k : k + 2]
        u = np.clip((j % 45 - 15) / 14, 0, 1)
        u = float(u * u * (3 - 2 * u))
        blend = [a, b] if 0 < u < 1 else [a if u == 0 else b]
        if tick < 0:
            blend = [0, 2]
            u = 0.5
        phase = 2 * np.pi * tick / 180
        torch.cuda.synchronize()
        t = perf_counter()
        images = []
        count = 0
        for r, cameras in zip(plants, views):
            colors = []
            for style in blend:
                colors.append(
                    r.step_and_render_gpu(phase, cameras[j], styles[style], events=events[count])[0]
                )
                count += 1
            images.append(colors[0] if len(colors) == 1 else torch.lerp(*colors, u))
        pair = torch.cat(images, 1)
        torch.cuda.synchronize()
        total = 1000 * (perf_counter() - t)
        if tick < 0:
            continue
        dt = np.sum(
            [[a.elapsed_time(b) for a, b in zip(ev, ev[1:])] for ev in events[:count]], axis=0
        )
        style = "  /  ".join(names[i] for i in blend)
        if any(r.overflow.item() for r in plants):
            raise ArithmeticError("Orbit exceeded bin capacity")
        t = perf_counter()
        host = pair.cpu().numpy()
        log.append(
            dict(
                frame=j,
                style=style,
                ms=total,
                stages=dict(zip(STAGES, dt)),
                download_ms=1000 * (perf_counter() - t),
            )
        )
        im = Image.new("RGB", (1600, 900), "#14232a")
        im.paste(Image.fromarray(np.uint8(host * 255 + 0.5)), (0, 0))
        d = ImageDraw.Draw(im)
        d.line((799, 0, 799, 799), fill="#c6c8c5")
        for x, name in [(24, "FICUS"), (824, "COTTON ROSE")]:
            d.text((x, 20), name, fill="#27383b", font=font(17, "-Bold"))
        d.rectangle((0, 800, (j + 1) * 1600 / 180, 803), fill="#f0a563")
        d.text((28, 819), "M3   /   " + style, fill="#f4f5eb", font=font(23, "-Bold"))
        d.text(
            (28, 857), f"ORBIT   {j*2:03}°      •      BOTH PLANTS", fill="#a9ccd0", font=font(16)
        )
        for i, (key, value) in enumerate(
            zip(
                ["FPS", "DEFORM ms", "CERT ms", "NPR ms", "RASTER ms"],
                [1000 / total, dt[0] + dt[1], *dt[2:]],
            )
        ):
            x = 608 + 201 * i
            d.text((x, 818), key, fill="#a9ccd0", font=font(15, "-Bold"))
            d.text((x, 845), f"{value:.1f}", fill="#ffffff", font=font(29, "-Bold"))
        encoder.stdin.write(im.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("Video encoding failed")
    rank2.dump(OUT / "capture.json", dict(frames=log))
    subprocess.run(
        [
            executable(),
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video),
            "-filter_complex",
            "select=not(mod(n\\,3)),setpts=N/20/TB,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
            "-r",
            "20",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    with Image.open(gif) as im:
        assert im.n_frames == 60 and im.info["duration"] == 50


def figure(report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    from matplotlib.patches import Patch

    ink = "#142f39"
    accent = "#b74f2f"
    colors = ["#22355d", "#387b9c", "#68b6a9", "#eab961", "#ce7357"]
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "font.size": 10,
        }
    )
    f = plt.figure(figsize=(18, 10.8), dpi=150, facecolor="#faf9f5")
    scenes = report["plants"]

    def label(x, y, s, size=12, **kw):
        f.text(x, y, s, fontsize=size, **kw)

    label(0.035, 0.945, "Wind, boundary enforcement and rendering on one GPU", 25, weight="bold")
    label(
        0.036,
        0.906,
        "RTX A6000    /    SHARED GPU 0        •        30 WARMUP + 120 SYNCHRONIZED FRAMES PER CASE        •        NO FRAME DOWNLOAD OR ENCODING",
        10,
        weight="bold",
        color="#4c757e",
    )
    label(0.036, 0.845, "A    Frame latency   /   Ficus", 16, weight="bold")
    label(0.542, 0.845, "B    Startup by specimen", 16, weight="bold")

    def chart(x, w):
        a = f.add_axes([x, 0.49, w, 0.266], facecolor="none")
        a.grid(axis="y", color="#cfd7d8", linewidth=0.65)
        a.tick_params(length=0, pad=5)
        a.set_axisbelow(True)
        return a

    a = chart(0.064, 0.434)
    b = chart(0.569, 0.404)
    data = scenes["ficus"]
    cpu = data["cpu"]
    names = ["M1", "M3", "Photo\n800²", "Ink\n800²", "Photo\n1080p", "Ink\n1080p"]
    a.set_yscale("log")
    a.set_ylim(0.2, 10000)
    a.set_yticks([1, 10, 100, 1000])
    a.yaxis.set_major_formatter(ScalarFormatter())
    for threshold, style in [(16.7, ":"), (33.3, "--")]:
        a.axhline(threshold, color=accent, ls=style, zorder=4, lw=1.3)
        a.text(5.53, threshold, f"{threshold}", color=accent, va="center", fontsize=9)
    for i, mode in enumerate(names[:2]):
        y = cpu[mode]["step_ms"]
        a.bar(i, y, color="#62717b", width=0.6)
        a.text(i, y * 1.23, f"{y:,.0f}", ha="center", weight="bold")
    for i, key in enumerate(["800 Photo", "800 Gongbi", "1920 Photo", "1920 Gongbi"], 2):
        row = data["timings"][key]
        values = np.mean(np.asarray(row["raw_ms"])[:, :5], axis=0)
        y = 0.0
        for color, part in zip(colors, values):
            a.bar(i, part, bottom=y, color=color, width=0.6)
            y += part
        a.scatter(i, row["p95_ms"], marker="D", s=24, color=ink, zorder=5)
        a.text(i, row["p95_ms"] * 1.48, f"{row['p95_ms']:.1f}", ha="center", weight="bold")
    a.set_xticks(range(6), names)
    a.set_xlim(-0.55, 5.59)
    a.set_ylabel("Milliseconds   ·   log scale")
    a.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in zip(colors, ["Stem", "Blade + curves", "Bounds", "NPR + alpha", "Raster"])
        ],
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.08),
        frameon=False,
        ncol=5,
        fontsize=9,
        handlelength=1,
        columnspacing=1.4,
    )
    label(
        0.036,
        0.41,
        "Gray bars show one CPU pose before rendering. GPU stacks show mean stage time.",
        10,
    )
    label(
        0.036,
        0.387,
        "Diamonds mark end-to-end P95. Ink uses Gongbi. Dashed and dotted lines mark 30 and 60 FPS.",
        9,
    )
    b.set_yscale("log")
    b.set_ylim(0.05, 240)
    b.set_yticks([0.1, 1, 10, 100])
    b.yaxis.set_major_formatter(ScalarFormatter())
    b.set_ylabel("Seconds   ·   log scale")
    for i, (color, name) in enumerate(
        zip(
            ["#496276", "#8eb4c2", "#d69756", "#197566"],
            ["CPU M1", "CPU M3", "P2 uncached", "P2 cached"],
        )
    ):
        y = []
        for s in SCENES:
            d = scenes[s]
            y.append(
                d["cpu"][name[-2:]]["cold_s"]
                if i < 2
                else d["startup"]["uncached_s" if i == 2 else "cached_s"]
            )
        b.bar(np.arange(8) + (i - 1.5) * 0.205, y, width=0.18, label=name, color=color)
    b.axhline(1, color=accent, ls="--", lw=1)
    b.set_xticks(np.arange(8), [s.replace("_", "\n").title() for s in SCENES], fontsize=8.5)
    b.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.08),
        ncol=4,
        frameon=False,
        fontsize=9,
        handlelength=1,
    )
    start = data["startup"]
    label(
        0.542,
        0.41,
        f"Ficus    /    {start['gaussians']:,} splats      •      {start['uncached_s']:.2f} s uncached      •      {start['cached_s']:.2f} s cached",
        11,
        weight="bold",
    )
    label(
        0.542,
        0.387,
        "Cached timing includes file read, SHA-256 verification, upload and CUDA synchronization.",
        9,
    )
    label(0.036, 0.33, "C    Peak gust   /   CPU and resident GPU playback", 16, weight="bold")
    for side, s in enumerate(["ficus", "cotton_rose"]):
        with np.load(OUT / (s + "_parity.npz"), allow_pickle=False) as pair:
            cpu, live = pair["cpu"], pair["gpu"]
        audit = scenes[s]["audit"]
        error = max(audit["active"]["max_sp"], audit["curves"]["max_sp"])
        x = 0.036 + side * 0.496
        label(x, 0.285, s.replace("_", " ").title(), 14, weight="bold")
        label(
            x + 0.116,
            0.285,
            f"{audit['render']['psnr_db']:.2f} dB    /    max offset {error:.5f} sp",
            11,
            color="#1c7269",
            weight="bold",
        )
        for j, (name, im) in enumerate(
            zip(
                ["CPU reference", "GPU playback", "10× absolute error"],
                [cpu, live, np.clip(abs(cpu - live) * 10, 0, 1)],
            )
        ):
            ax = f.add_axes([x + j * 0.149, 0.055, 0.143, 0.211])
            if s == "cotton_rose":
                im = im[::-1, ::-1]  # Present the held-out camera upright in all three panels.
            ax.imshow(im, interpolation="lanczos")
            ax.axis("off")
            label(x + j * 0.149 + 0.0715, 0.028, name, 10, ha="center")
    f.savefig(OUT / "p2_gpu_realtime_benchmark.png")
    plt.close(f)
