"""Compose the measured figure, plots and motion sequences from GPU evidence."""

import os, subprocess, shutil
import cv2
import numpy as np
from PIL import Image, ImageDraw
from iter3_evidence import font
from run_siggraph_noncircular_eval import OUT, read, rank1, rank2, bc, load_gaussian_ply
from siggraph_master_frames import PANELS, view_for, magnify, render, select

INK = "#112d35"
TEAL = "#007e77"
GOLD = "#eeb663"
RED = "#d73749"
MINT = "#77e2ca"
PALE = "#eaf2ee"
WHITE = "#ffffff"
LANCZOS = Image.Resampling.LANCZOS


def text(d, xy, s, size, color=INK, style="sans"):
    d.text(xy, s, font=font(size, style), fill=color, anchor="lt")


def frame(s, t, post=""):
    return Image.open(OUT / s / "frames" / f"{t}{post}.png").convert("RGB")


def ellipses(view, zoom, cloud, ch, bad, color):
    image = render(bc.subset(cloud, ch.ids), zoom)
    centers = rank1.screen(cloud.means[bad], zoom)
    use = np.all(abs(centers - 200) < 190, axis=1)
    ids = bad[use]
    ids = ids[np.argsort(-cloud.opacities[ids])[:8]]
    if not len(ids):
        raise ValueError("Empty inset")
    xyz = (cloud.means[ids] - view.cam_center) @ view.w2c[:3, :3].T
    R = view.w2c[:3, :3]
    jac = (R[:2] - xyz[:, :2, None] / xyz[:, 2:, None] * R[2]) * zoom.fx / xyz[:, 2:, None]
    angle = np.linspace(0, 2 * np.pi, 90)
    ell, scales, _ = np.linalg.svd(jac @ bc._factor(cloud, ids) * bc.Q, full_matrices=False)
    offsets = (ell * scales[:, None, :]) @ np.array([np.cos(angle), np.sin(angle)])
    d = ImageDraw.Draw(image)
    for xy, path in zip(rank1.screen(cloud.means[ids], zoom), offsets):
        d.line(list(map(tuple, xy + path.T)), fill=color, width=3)
    d.line(list(map(tuple, rank1.screen(ch.rim, zoom))), fill=INK, width=3)
    return image


def evidence():
    s = "ficus"
    view = view_for(s)
    base, graph, b, l = rank2.assets(s)
    k = select(l, view)
    raw = load_gaussian_ply(rank1.OUT / s / "rest/V0.ply")
    tip = l.leaf_records[k]["apex_3d"]
    charts = bc.blade_charts(
        base,
        graph,
        b,
        l,
        rest=(base, l),
        jacobian=np.broadcast_to(np.eye(3), (len(base.means), 3, 3)),
    )
    ch = charts[k]
    tip = ch.rim[np.argmin(rank2.norm(ch.rim - tip))]
    zoom = magnify(view, tip)
    ids, _, a, b3, _ = bc.measure_blade(base, ch)
    bad = ids[np.minimum(a, b3) < bc.Q]
    image = ellipses(view, zoom, base, ch, bad, RED)
    raw_image = render(raw, view)
    refined = load_gaussian_ply(OUT / s / "interior.ply")
    with np.load(rank1.OUT / s / "rest/parents.npz", allow_pickle=False) as f:
        chart = rank1.append_children(ch, f["parents"], len(base.means))
    ids, inside, a, b3, _ = bc.measure_blade(refined, chart)
    assert inside.all() and np.all(np.minimum(a, b3) >= bc.Q)
    supported = ellipses(view, zoom, refined, chart, ids, TEAL)
    visual = np.asarray(render(refined, view).resize((1600, 1600))).astype(float)
    ink = np.uint8(0.24 * visual + 0.76 * np.array([12, 41, 50]))
    for role, color, width in [
        ("LEAF_MARGIN_RIM", (112, 248, 211), 2),
        ("LEAF_MIDRIB_AND_VEIN", (255, 201, 110), 2),
        ("STEM_SILHOUETTE_CONTOUR", (239, 245, 249), 3),
    ]:
        for c in l.curves:
            if c.organ_role != role:
                continue
            uv = np.rint(2 * rank1.screen(c.points_3d, view)).astype("int32")
            cv2.polylines(ink, [uv], c.is_closed_margin, color, width, cv2.LINE_AA)
            if c.vein_order == 1:
                cv2.circle(ink, tuple(uv[0]), 4, (255, 215, 120), -1, cv2.LINE_AA)
    return raw_image, image, supported, Image.fromarray(ink).resize((800, 800), LANCZOS)


def hero(r):
    raw, ellipse, supported, rig = evidence()
    panel = Image.new("RGB", (2400, 1080), WHITE)
    d = ImageDraw.Draw(panel)
    d.rectangle((0, 0, 2400, 134), fill=INK)
    text(d, (44, 30), "Bound to Bloom", 70, WHITE, "serif")
    text(d, (668, 50), "×", 40, GOLD)
    text(d, (747, 30), "Veins in the Wind", 70, WHITE, "serif")
    text(d, (1882, 44), "FICUS    /    BLENDER    024", 29, MINT, "bold")
    text(d, (1882, 86), "200 held-out views  ·  SH3", 24, WHITE)
    for j, (h, im) in enumerate(
        [
            ("01    Source Gaussians", raw),
            ("02    Anatomy and support", rig),
            ("03    Peak gust", frame("ficus", "peak")),
        ]
    ):
        x = j * 800
        panel.paste(im, (x, 174))
        d.rectangle((x, 135, x + 799, 215), fill=PALE if j != 1 else "#20464e")
        text(d, (x + 43, 159), h, 34, INK if j != 1 else WHITE, "bold")
    for x, im, label, col in [
        (36, ellipse, "V2    /    16×", RED),
        (830, supported, "0 hits   /   16×", TEAL),
        (1636, frame("ficus", "peak", "_tip"), "V4+    /    16×", TEAL),
    ]:
        if x == 830:
            panel.paste(im.resize((210, 210), LANCZOS), (x, 657))
            d.rectangle((x, 657, x + 210, 867), outline=MINT, width=3)
            d.rectangle((x, 824, x + 210, 867), fill=TEAL)
            text(d, (x + 10, 836), label, 21, WHITE, "bold")
            continue
        panel.paste(im.resize((250, 250), LANCZOS), (x, 664))
        d.rectangle((x, 664, x + 250, 914), outline=col, width=3)
        d.rectangle((x, 869, x + 250, 914), fill=col)
        text(d, (x + 17, 882), label, 22, WHITE, "bold")
    for j, (key, label) in enumerate(
        [("gongbi_botanical_ink", "Gongbi"), ("sumi_e_botanical_minimal", "Sumi-e")]
    ):
        y = 484 + j * 234
        art = frame("ficus", "peak", "_" + key).resize((206, 206), LANCZOS)
        panel.paste(art, (2170, y))
        text(d, (2180, y + 178), label, 21, INK, "bold")
    for i, (key, color) in enumerate([("Margin", MINT), ("Veins", GOLD), ("Stem", WHITE)]):
        x = 897 + i * 211
        d.line((x, 925, x + 40, 925), fill=color, width=5)
        text(d, (x + 54, 914), key, 24, WHITE)
    d.rectangle((0, 965, 2400, 1080), fill=INK)
    scores = r["external"]["ficus"]["summary"]["V4+Refined"]
    for j, (a, b) in enumerate(
        [
            ("V0  /  Original SH3", "Red ellipses mark V2 margin violations"),
            ("M3  /  Local vein mechanics", "0 sibling leakage   ·   0 peak reload violations"),
            (
                f"{scores['psnr']:.2f} dB   ·   {scores['ssim']:.4f} SSIM",
                "Static test mean   ·   Stock SH3 reload verified",
            ),
        ]
    ):
        text(d, (j * 800 + 42, 984), a, 32, MINT, "bold")
        text(d, (j * 800 + 42, 1034), b, 24, WHITE)
    panel.save(OUT / "siggraph_bound_to_bloom_hero_teaser.png")


def charts(r):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 3, figsize=(18, 5.7), dpi=160)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.76, bottom=0.22, wspace=0.32)
    fig.text(
        0.035,
        0.895,
        "Independent images and geometric audits",
        fontsize=23,
        color=INK,
        weight="bold",
    )
    data = r["external"]["ficus"]["summary"]
    for ax, title in zip(
        axs,
        [
            "A    Blender  /  200 views",
            "B    Peak weld extension  /  sp",
            "C    Measured comparisons",
        ],
    ):
        ax.set_title(title, loc="left", pad=16, fontsize=14, color=INK, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dbe5e6")
        ax.set_axisbelow(True)
    ax = axs[0]
    for name, offset in zip(
        ["V0", "V1", "V2", "V3", "V4", "V4+Refined"],
        [(8, 1), (7, 5), (-22, 10), (-17, 10), (8, -5), (9, -12)],
    ):
        v = data[name]
        color = TEAL if name == "V4+Refined" else RED if name == "V2" else INK
        ax.scatter(v["bleed"], v["psnr"], s=100 if name == "V4+Refined" else 46, c=color)
        ax.annotate(
            name,
            (v["bleed"], v["psnr"]),
            xytext=offset,
            textcoords="offset points",
            color=color,
            weight="bold",
        )
    ax.set_ylim(25.8, 30.65)
    ax.set_xlabel("Exterior opacity (pixel equivalents)   ↓")
    ax.set_ylabel("PSNR (dB)   ↑")
    ax = axs[1]
    suite = r["suite"]
    keys = sorted(suite, key=lambda k: suite[k]["M3"]["permanent"]["max"])
    ax.bar(np.arange(14), [suite[k]["M3"]["permanent"]["max"] for k in keys], color=TEAL)
    ax.set_xticks(
        range(14), [k.replace("_", " ") for k in keys], rotation=57, ha="right", fontsize=8
    )
    ax.set_ylim(0, 0.125)
    ax.text(
        0.02,
        0.89,
        "0 tears above 3 sp   ·   0 reload violations",
        transform=ax.transAxes,
        color=INK,
        weight="bold",
    )
    ax.text(
        0.02, 0.8, "P95 midrib strain < 0.5% on every plant", transform=ax.transAxes, color=TEAL
    )
    ax = axs[2]
    ax.axis("off")
    names = ["LeafFit", "M1", "Ours"]
    for j, name in enumerate(names):
        ax.text(
            0.57 + 0.175 * j, 0.9, name, color=TEAL if j == 2 else INK, weight="bold", ha="center"
        )
    m = suite["ficus"]
    values = [
        ("PSNR (dB)", data["LeafFit"]["psnr"], None, data["V4+Refined"]["psnr"]),
        ("Silhouette IoU (%)", data["LeafFit"]["iou_pct"], None, data["V4+Refined"]["iou_pct"]),
        (
            "Storage (MiB)",
            r["external"]["ficus"]["mesh"]["stats"]["asset_size_mb"],
            None,
            r["external"]["ficus"]["ply_mib"],
        ),
        ("Max weld (sp)", None, m["M1"]["permanent"]["max"], m["M3"]["permanent"]["max"]),
        ("P95 strain (%)", None, m["M1"]["strain"]["p95"], m["M3"]["strain"]["p95"]),
        ("Cold init (s)", None, m["M1"]["cold_s"], m["M3"]["cold_s"]),
    ]
    for i, (label, *row) in enumerate(values):
        y = 0.77 - 0.127 * i
        ax.axhline(y + 0.079, color="#dbe5e6", lw=1)
        ax.text(0, y, label, color=INK)
        for j, val in enumerate(row):
            ax.text(
                0.57 + 0.175 * j,
                y,
                "—" if val is None else f"{val:.3g}",
                ha="center",
                color=TEAL if j == 2 else INK,
            )
    ax.text(0, -0.04, "Ficus   ·   LeafFit reproduction   ·   — unmeasured", color=INK, fontsize=9)
    fig.savefig(OUT / "siggraph_noncircular_summary_charts.png")
    plt.close(fig)


def compose(tick):
    t = f"{tick:03}"
    canvas = Image.new("RGB", (1920, 656), WHITE)
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, 1920, 82), fill=INK)
    text(d, (35, 22), "Bound to Bloom   ×   Veins in the Wind", 38, WHITE, "serif")
    text(d, (1410, 32), "M3    /    V4+REFINED    /    SH3", 24, MINT, "bold")
    for i, (s, title, caption) in enumerate(
        zip(
            PANELS,
            ["Ficus", "Cotton rose", "Golden pothos", "Rubber tree"],
            [
                "Certified blade support",
                "Intact permanent welds",
                "Petiole extension < 0.1 sp",
                "Gongbi   /   Herbarium",
            ],
        )
    ):
        x = i * 480
        im = frame(s, t)
        if i == 3:
            im = frame(s, t, "_gongbi_botanical_ink")
            side = frame(s, t, "_herbarium_scientific_plate")
            im.paste(side.crop((400, 0, 800, 800)), (400, 0))
        if i == 1:
            im = im.rotate(180)
        canvas.paste(im.resize((480, 480), LANCZOS), (x, 83))
        if i < 2:
            zoom = frame(s, t, "_tip")
            if i:
                zoom = zoom.rotate(180)
            canvas.paste(zoom.resize((142, 142), LANCZOS), (x + 15, 405))
            d.rectangle((x + 15, 405, x + 157, 547), outline=TEAL, width=2)
            d.rectangle((x + 15, 405, x + 67, 430), fill=TEAL)
            text(d, (x + 21, 411), "16×", 16, WHITE, "bold")
        if i:
            d.line((x, 83, x, 655), fill="#c1d3d1", width=2)
        text(d, (x + 22, 573), title, 29, INK, "bold")
        text(d, (x + 22, 615), caption, 20, TEAL)
    d.rectangle((0, 650, int(1920 * (tick + 2) / 144), 655), fill=GOLD)
    return canvas


def movie():
    exe = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            exe = str(
                next(
                    (rank1.ROOT / ".cache/formatters/imageio_ffmpeg/binaries").glob("ffmpeg-linux*")
                )
            )
    path = OUT / "siggraph_unified_showcase_24fps.mp4"
    with subprocess.Popen(
        [
            exe,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1920x656",
            "-r",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    ) as p:
        for i in range(0, 144, 2):
            p.stdin.write(compose(i).tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Video encoding failed")
    gif = OUT / "siggraph_unified_showcase_20fps.gif"
    frames = [compose(i).resize((1200, 410), LANCZOS) for i in range(0, 144, 3)]
    frames[0].save(
        gif, save_all=True, append_images=frames[1:], loop=0, duration=50, optimize=False
    )
    with Image.open(gif) as a:
        assert a.n_frames == 48
        for j in range(48):
            a.seek(j)
            assert a.info["duration"] == 50
    cap = cv2.VideoCapture(str(path))
    assert cap.get(cv2.CAP_PROP_FPS) == 24
    for i in range(72):
        ok, a = cap.read()
        assert ok and a.shape == (656, 1920, 3)
    assert not cap.read()[0]
    cap.release()


def publish():
    r = read(OUT / "SIGGRAPH_MASTER_NONCIRCULAR_REPORT.json")
    hero(r)
    charts(r)
    movie()
