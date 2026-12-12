"""GPU junction cutaways and full specimen views for the wind contact report."""

import json
import os
import subprocess
from PIL import Image, ImageDraw
import numpy as np

from botanical_contact_release import CACHE, COMPARE, show
from iter3_evidence import font

INK = "#143831"
SEA = "#007568"
RUST = "#b54726"
LIGHT = "#d1e4dd"


def read(path):
    return json.loads(path.read_text())


def plate():
    canvas = Image.new("RGB", (2620, 3290), "#f3f5f0")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 2620, 171), fill=INK)
    draw.text((46, 22), "Botanical wind   /   Contact under load", fill="white", font=font(54, "serif"))
    draw.text(
        (48, 104),
        "Each row tracks the pair with the largest gap increase at peak separation.   Rings mark the two Gaussian centers.   8× views remove foreground occlusion.",
        fill=LIGHT,
        font=font(26),
    )
    for x, title in [
        (46, "32bc3dd    /    Before"),
        (1036, "Rest    /    8×"),
        (1598, "Coupled    /    After"),
    ]:
        draw.text((x, 192), title, font=font(30, "bold"), fill=INK)
    for row, scene in enumerate(show.SPECIES):
        d = CACHE / scene
        top = 252 + row * 490
        before, after = [read(d / (v + ".json")) for v in ("before", "after")]
        after["support_moving"] = read(d / "paired.json")["support_moving"]
        tick = before["all"]["tick"]
        points = read(d / "points.json")
        draw.rectangle((36, top, 2584, top + 470), fill="white")
        for name, x, full, im, color in [
            ("before", 444, 40, f"{tick}.png", RUST),
            ("after", 1596, 2178, f"new{tick}.png", SEA),
        ]:
            canvas.paste(Image.open(d / im).resize((400, 400), Image.Resampling.LANCZOS), (full, top))
            center = np.mean(points[name]["full"], axis=0) / 2 + [full, top]
            draw.rectangle(
                (*tuple(center - [36, 23.625]), *tuple(center + [36, 23.625])), outline=color, width=3
            )
            crop = Image.open(d / f"zoom_{name}.png").resize((576, 378), Image.Resampling.LANCZOS)
            canvas.paste(crop, (x, top + 11))
            for u, v in points[name]["crop"]:
                a, b = x + u * 0.45, top + 11 + v * 0.45
                for rad, col in ((11, "white"), (9, color)):
                    draw.ellipse((a - rad, b - rad, a + rad, b + rad), outline=col, width=3)
            draw.rectangle((x, top + 10, x + 576, top + 389), width=2, outline=LIGHT)
            draw.text((x + 14, top + 21), "8×", font=font(22, "bold"), fill=color)
        canvas.paste(
            Image.open(d / "zoom_rest.png").resize((480, 315), Image.Resampling.LANCZOS),
            (1070, top + 44),
        )
        draw.text(
            (1310, top + 3),
            scene.replace("_", " ").title(),
            anchor="ma",
            font=font(32, "serif"),
            fill=INK,
        )
        draw.text(
            (1310, top + 360),
            f"Physical time   {tick / 36:.2f} s",
            font=font(22),
            anchor="ma",
            fill=INK,
        )
        for col, stats, color in [(36, before, RUST), (1596, after, SEA)]:
            draw.rectangle((col, top + 400, col + 988, top + 470), fill=color)
            text = "      ".join(
                f"{label}   {stats[k]['max']:.2f}"
                for k, label in [
                    ("stem_leaf", "Stem–leaf"),
                    ("leaf_leaf", "Leaf–leaf"),
                    ("support_moving", "Orig. support"),
                ]
            )
            draw.text((col + 494, top + 435), text, font=font(26, "bold"), anchor="mm", fill="white")
        draw.text(
            (1310, top + 435),
            "Loop maxima   /   × spacing",
            font=font(24, "bold"),
            anchor="mm",
            fill=INK,
        )
    draw.text(
        (46, 3210),
        "48 phases per plant    •    Rest contacts below 3.5× median active spacing    •    No increase above 3× spacing after coupling",
        font=font(27),
        fill=INK,
    )
    canvas.save(show.OUT / "stem_leaf_junction_8x_before_after.png")


def comparison(tick):
    canvas = Image.new("RGB", (1440, 1328), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label, color in [(0, "Before    /    32bc3dd", RUST), (720, "After    /    Coupled", SEA)]:
        draw.rectangle((col, 0, col + 719, 67), fill=color)
        draw.text((col + 360, 34), label, font=font(30, "bold"), anchor="mm", fill="white")
    for row, scene in enumerate(COMPARE):
        top = 68 + 315 * row
        d = CACHE / scene
        for left, base, key in [(0, "", "a"), (720, "new", "b")]:
            canvas.paste(
                Image.open(d / f"{base}{tick}.png").resize((264, 264), Image.Resampling.LANCZOS),
                (left, top),
            )
            canvas.paste(
                Image.open(d / f"{key}{tick}.png").resize((456, 252), Image.Resampling.LANCZOS),
                (left + 264, top + 6),
            )
            draw.line((left + 264, top + 10, left + 264, top + 254), fill=LIGHT, width=2)
        draw.line((720, top, 720, top + 264), fill=INK, width=2)
        draw.rectangle((0, top + 264, 1439, top + 314), fill=INK)
        draw.text(
            (720, top + 288),
            scene.replace("_", " ").title(),
            font=font(29, "serif"),
            fill="white",
            anchor="mm",
        )
    return canvas


def movie():
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    video = show.OUT / "stem_leaf_before_after_24fps.mp4"
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1440x1328",
        "-framerate",
        "24",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(0, 144, 2):
            proc.stdin.write(comparison(i).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("H.264 encoding failed")
    frames = [comparison(i).resize((900, 830), Image.Resampling.LANCZOS) for i in range(0, 144, 3)]
    atlas = Image.new("RGB", (900, 830 * 6))
    for k, f in enumerate(frames[::8]):
        atlas.paste(f, (0, 830 * k))
    pal = atlas.quantize(256)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        show.OUT / "stem_leaf_before_after_20fps.gif",
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
        optimize=False,
    )


if __name__ == "__main__":
    plate()
    movie()
