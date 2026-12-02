#!/usr/bin/env python3
"""Natural Botanical NPR v02 Showcase: v01 vs v02 Head-to-Head, Dir 1 vs Dir 1+2 Macro Ablation, 4 Master Styles & 3D Breeze GIF."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizer
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from universal_botanical.adaptive_lamina_and_graph import _make_raster_settings, render_sh3_cloud
from universal_botanical.natural_npr_v02 import (
    NATURAL_NPR_V02_PRESETS,
    apply_direction1_lighting_only,
    compute_3d_botanical_light_field,
    stylize_natural_botanical_v02,
)
from universal_botanical.schema_and_io import (
    CANONICAL_SCENES,
    CalibratedBuildOrEvalView,
    SceneGaussianCloud,
    UniversalBotanicalModel,
    atomic_write_text,
    export_standard_sh3_ply,
    load_canonical_scene,
    load_universal_model_npz,
    resolve_write_path,
)
from universal_botanical.stochastic_wind import (
    WIND_REGIME_PRESETS,
    build_stochastic_wind_rig,
    step_stochastic_turbulent_wind,
)
from universal_botanical.stylize_and_edit import compose_stylized_universal_plant

PAPER_GROUNDS: dict[str, tuple[float, float, float]] = {
    "oga_ghibli_gouache": (0.975, 0.974, 0.958),
    "plein_air_impasto": (0.972, 0.968, 0.952),
    "song_ink_celadon": (0.962, 0.942, 0.892),
    "curtis_botanical_watercolor": (0.978, 0.965, 0.935),
}


def _select_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    torch.cuda.set_device(dev)
    return dev


@torch.no_grad()
def _render_cloud_on_paper(
    cloud: SceneGaussianCloud,
    view: CalibratedBuildOrEvalView,
    device: torch.device,
    paper_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    zoom_crop: tuple[int, int, int, int] | None = None,
    out_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Render full SH3 SceneGaussianCloud over subtle warm paper/museum mat background."""
    rgb_w, al = render_sh3_cloud(cloud, view, device, zoom_crop=zoom_crop, out_size=out_size)
    if paper_rgb == (1.0, 1.0, 1.0):
        return rgb_w, al
    # Replace white (1 - alpha) background contribution with warm paper tone + subtle organic paper grain!
    h, w = al.shape
    yy, xx = np.ogrid[:h, :w]
    grain = 0.009 * np.sin(xx * 1.7 + yy * 0.9) * np.cos(yy * 2.1 - xx * 0.6)
    bg = np.clip(np.asarray(paper_rgb, dtype=np.float32)[None, None, :] + grain[:, :, None], 0.0, 1.0)
    # Since render_sh3_cloud rendered against white (1.0), unblend white & composite over bg cleanly:
    fg_premult = np.clip(rgb_w - (1.0 - al[:, :, None]), 0.0, 1.0)
    comp = np.clip(fg_premult + (1.0 - al[:, :, None]) * bg, 0.0, 1.0)
    return comp.astype(np.float32), al


def _fg_bbox(alpha: np.ndarray, pad_frac: float = 0.13) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha > 0.10)
    h, w = alpha.shape
    if len(xs) < 16:
        return (0, 0, w, h)
    pad = int(max(h, w) * pad_frac)
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w, int(xs.max()) + pad + 1),
        min(h, int(ys.max()) + pad + 1),
    )


def _crop_and_fit(
    img_f01: np.ndarray,
    box: tuple[int, int, int, int],
    tw: int,
    th: int,
    pad_rgb: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = img_f01[y0:y1, x0:x1]
    u8 = (np.clip(crop, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h, w = u8.shape[:2]
    sc = min((tw - 8) / max(w, 1), (th - 8) / max(h, 1))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    im = Image.fromarray(u8).resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), pad_rgb)
    canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _save_grid_panel(
    path: Path,
    col_titles: list[str],
    rows: list[tuple[str, list[Image.Image]]],
    tw: int,
    th: int,
    lw: int = 225,
    hh: int = 40,
) -> None:
    panel = Image.new("RGB", (lw + len(col_titles) * tw, hh + len(rows) * th), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    for ci, ct in enumerate(col_titles):
        draw.text((lw + ci * tw + 8, 12), ct, fill=(18, 24, 32))
    for ri, (rlbl, ims) in enumerate(rows):
        y0 = hh + ri * th
        draw.line([(0, y0), (panel.width, y0)], fill=(225, 230, 236), width=1)
        for li, ln in enumerate(rlbl.split("\n")):
            draw.text((12, y0 + 16 + li * 20), ln, fill=(18, 24, 32) if li == 0 else (58, 70, 82))
        for ci, im in enumerate(ims):
            panel.paste(im, (lw + ci * tw, y0))
    panel.save(resolve_write_path(path))


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/natural_npr_v02")
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, UniversalBotanicalModel] = {}
    evals: dict[str, list[CalibratedBuildOrEvalView]] = {}
    lfs: dict[str, Any] = {}
    boxes: dict[str, tuple[int, int, int, int]] = {}

    for sc in CANONICAL_SCENES:
        _, _, evs, _, _, _, _ = load_canonical_scene(sc)
        v02_p = PROJECT_ROOT / "outputs/universal_5scene_v02" / sc / "model_v02_cache.npz"
        v01_p = PROJECT_ROOT / "outputs/universal_5scene_v01" / sc / "model_cache.npz"
        m = load_universal_model_npz(v02_p if v02_p.is_file() else v01_p)
        models[sc] = m
        evals[sc] = evs
        lfs[sc] = compute_3d_botanical_light_field(m)
        _, al0 = render_sh3_cloud(m.cloud, evs[0], device)
        boxes[sc] = _fg_bbox(al0, pad_frac=0.13)
        print(f"[NPR v02] LightField ready {sc.upper()}: organs={len(m.organs)}, floaters_suppressed={int(lfs[sc].floater_mask.sum())}", flush=True)

    report: dict[str, Any] = {
        "schema": "natural_botanical_npr_v02_dir1_dir2_evaluation",
        "device": str(device),
        "presets": list(NATURAL_NPR_V02_PRESETS),
        "scenes": {},
    }

    # -----------------------------------------------------------------------
    # Panel 1: Direct Head-to-Head Comparison (Old v01 vs New v02 Dir 1+2 across 5 Scenes!)
    # -----------------------------------------------------------------------
    tw1, th1 = 205, 215
    h2h_rows: list[tuple[str, list[Image.Image]]] = []
    cached_v02_models: dict[tuple[str, str], UniversalBotanicalModel] = {}

    for sc in CANONICAL_SCENES:
        m, ev0, bx, lf = models[sc], evals[sc][0], boxes[sc], lfs[sc]
        rgb_orig, al_orig = render_sh3_cloud(m.cloud, ev0, device)

        # Old v01 baselines
        m_v01_gh, _ = compose_stylized_universal_plant(m, "ghibli_gouache")
        m_v01_im, _ = compose_stylized_universal_plant(m, "vangogh_impasto")
        m_v01_su, _ = compose_stylized_universal_plant(m, "sumie_ink_wash")
        r_v01_gh, _ = render_sh3_cloud(m_v01_gh.cloud, ev0, device)
        r_v01_im, _ = render_sh3_cloud(m_v01_im.cloud, ev0, device)
        r_v01_su, _ = render_sh3_cloud(m_v01_su.cloud, ev0, device)

        # New v02 (Direction 1 + Direction 2 Full!)
        sc_rep: dict[str, Any] = {}
        for pr in NATURAL_NPR_V02_PRESETS:
            m_v2, st_v2 = stylize_natural_botanical_v02(m, preset=pr, lf=lf)
            cached_v02_models[(sc, pr)] = m_v2
            _, al_v2 = render_sh3_cloud(m_v2.cloud, ev0, device)
            iou_sil = 100.0 * float(((al_v2 >= 0.45) & (al_orig >= 0.45)).sum()) / max(int(((al_v2 >= 0.45) | (al_orig >= 0.45)).sum()), 1)
            st_v2["heldout_silhouette_iou_pct"] = round(iou_sil, 2)
            sc_rep[pr] = st_v2
        report["scenes"][sc] = sc_rep

        # Export standard SH3 .ply for Oga Ghibli Gouache on Brassica & Ficus
        if sc in ("brassica", "ficus", "bonsai"):
            export_standard_sh3_ply(out_dir / f"{sc}_oga_ghibli_v02_sh3.ply", cached_v02_models[(sc, "oga_ghibli_gouache")].cloud)

        r_v2_gh, _ = _render_cloud_on_paper(cached_v02_models[(sc, "oga_ghibli_gouache")].cloud, ev0, device, PAPER_GROUNDS["oga_ghibli_gouache"])
        r_v2_im, _ = _render_cloud_on_paper(cached_v02_models[(sc, "plein_air_impasto")].cloud, ev0, device, PAPER_GROUNDS["plein_air_impasto"])
        r_v2_su, _ = _render_cloud_on_paper(cached_v02_models[(sc, "song_ink_celadon")].cloud, ev0, device, PAPER_GROUNDS["song_ink_celadon"])

        pad_gh = tuple(int(c * 255) for c in PAPER_GROUNDS["oga_ghibli_gouache"])
        pad_im = tuple(int(c * 255) for c in PAPER_GROUNDS["plein_air_impasto"])
        pad_su = tuple(int(c * 255) for c in PAPER_GROUNDS["song_ink_celadon"])

        lbl_h2h = (
            f"{sc.upper()}\n"
            f"Sil IoU: {sc_rep['oga_ghibli_gouache']['heldout_silhouette_iou_pct']:.1f}%\n"
            f"3D Blades: {sc_rep['oga_ghibli_gouache']['resampled_3d_brushstroke_blades']}\n"
            f"Floaters cut: {sc_rep['oga_ghibli_gouache']['suppressed_sky_floaters']}"
        )
        h2h_rows.append((
            lbl_h2h,
            [
                _crop_and_fit(rgb_orig, bx, tw1, th1),
                _crop_and_fit(r_v01_gh, bx, tw1, th1),
                _crop_and_fit(r_v2_gh, bx, tw1, th1, pad_gh),
                _crop_and_fit(r_v01_im, bx, tw1, th1),
                _crop_and_fit(r_v2_im, bx, tw1, th1, pad_im),
                _crop_and_fit(r_v01_su, bx, tw1, th1),
                _crop_and_fit(r_v2_su, bx, tw1, th1, pad_su),
            ],
        ))

    _save_grid_panel(
        out_dir / "npr_v01_vs_v02_head_to_head.png",
        [
            "Original SH3",
            "Old v01 Ghibli (Flat)",
            "v02 Oga Ghibli (Dir 1+2)",
            "Old v01 Impasto (Zebra)",
            "v02 Plein-Air Oil (Dir 1+2)",
            "Old v01 Sumi-e",
            "v02 Song Ink+Mineral",
        ],
        h2h_rows,
        tw1,
        th1,
        lw=195,
    )
    print("[NPR v02] Saved Panel 1: Head-to-Head v01 vs v02", flush=True)

    # -----------------------------------------------------------------------
    # Panel 2: 3.2x Macro Close-Up Scientific Ablation (Source -> Old v01 -> Dir 1 Only -> Dir 1+2 Full!)
    # -----------------------------------------------------------------------
    tw2, th2 = 255, 240
    ab_rows: list[tuple[str, list[Image.Image]]] = []
    macro_specs = [
        ("brassica", "plein_air_impasto", "vangogh_impasto", (0.50, 0.56)),
        ("bonsai", "oga_ghibli_gouache", "vangogh_impasto", (0.46, 0.36)),
        ("flowers", "oga_ghibli_gouache", "ghibli_gouache", (0.52, 0.48)),
        ("ficus", "song_ink_celadon", "sumie_ink_wash", (0.50, 0.35)),
    ]
    for sc, pr_v2, pr_v1, (fx_c, fy_c) in macro_specs:
        m, ev0, bx, lf = models[sc], evals[sc][0], boxes[sc], lfs[sc]
        x0, y0, x1, y1 = bx
        zw, zh = max(80, int((x1 - x0) * 0.36)), max(80, int((y1 - y0) * 0.34))
        cx_z, cy_z = int(x0 + fx_c * (x1 - x0)), int(y0 + fy_c * (y1 - y0))
        zcrop = (max(0, cx_z - zw // 2), max(0, cy_z - zh // 2), min(ev0.width, cx_z + zw // 2), min(ev0.height, cy_z + zh // 2))

        r_src, _ = render_sh3_cloud(m.cloud, ev0, device, zoom_crop=zcrop, out_size=(tw2, th2))
        m_old, _ = compose_stylized_universal_plant(m, pr_v1)
        r_old, _ = render_sh3_cloud(m_old.cloud, ev0, device, zoom_crop=zcrop, out_size=(tw2, th2))

        m_d1 = apply_direction1_lighting_only(m, preset=pr_v2, lf=lf)
        p_rgb = PAPER_GROUNDS[pr_v2]
        r_d1, _ = _render_cloud_on_paper(m_d1.cloud, ev0, device, p_rgb, zoom_crop=zcrop, out_size=(tw2, th2))
        r_d12, _ = _render_cloud_on_paper(cached_v02_models[(sc, pr_v2)].cloud, ev0, device, p_rgb, zoom_crop=zcrop, out_size=(tw2, th2))

        def _to_im(arr: np.ndarray) -> Image.Image:
            return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        ab_rows.append((
            f"{sc.upper()} 3.2x Macro\nPreset: {pr_v2}\nDir1: 3D AO + Sun + SSS\nDir2: 3D Flow Brushstrokes",
            [_to_im(r_src), _to_im(r_old), _to_im(r_d1), _to_im(r_d12)],
        ))

    _save_grid_panel(
        out_dir / "npr_v02_ablation_dir1_vs_dir12_macro.png",
        [
            "Held-Out 3.2x Source",
            "Old v01 (Stripes / Spikes / Flat)",
            "+ Direction 1 Only (3D AO & Light)",
            "+ Direction 1 & 2 (3D Brushstrokes)",
        ],
        ab_rows,
        tw2,
        th2,
        lw=230,
    )
    print("[NPR v02] Saved Panel 2: 3.2x Macro Step-by-Step Ablation", flush=True)

    # -----------------------------------------------------------------------
    # Panel 3: All 4 Master Natural Botanical Styles Gallery across 5 Species
    # -----------------------------------------------------------------------
    tw3, th3 = 235, 230
    gal_rows: list[tuple[str, list[Image.Image]]] = []
    for sc in CANONICAL_SCENES:
        m, ev0, bx = models[sc], evals[sc][0], boxes[sc]
        r_orig, _ = render_sh3_cloud(m.cloud, ev0, device)
        row_ims = [_crop_and_fit(r_orig, bx, tw3, th3)]
        for pr in NATURAL_NPR_V02_PRESETS:
            p_rgb = PAPER_GROUNDS[pr]
            pad_u8 = tuple(int(c * 255) for c in p_rgb)
            r_p, _ = _render_cloud_on_paper(cached_v02_models[(sc, pr)].cloud, ev0, device, p_rgb)
            row_ims.append(_crop_and_fit(r_p, bx, tw3, th3, pad_u8))
        gal_rows.append((f"{sc.upper()}\n{len(m.organs)} 3D Organs\n{m.support.regime}", row_ims))

    _save_grid_panel(
        out_dir / "npr_v02_4master_styles_gallery.png",
        [
            "Original Photorealistic",
            "1. Oga Ghibli Gouache",
            "2. Plein-Air Impasto Oil",
            "3. Song Ink & Mineral Wash",
            "4. Curtis Botanical Watercolor",
        ],
        gal_rows,
        tw3,
        th3,
        lw=210,
    )
    print("[NPR v02] Saved Panel 3: 4 Master Natural Styles Gallery", flush=True)

    # -----------------------------------------------------------------------
    # GIF: 24-Frame 3D Stochastic Breeze on v02 3D Brushstroke Stylized Plants (Zero Shower-Door Flicker!)
    # -----------------------------------------------------------------------
    n_frames = 24
    gif_dur_ms = 65
    gw, gh = 265, 255
    breeze_cfg = WIND_REGIME_PRESETS["lively_gusty_breeze"]
    gif_specs = [
        ("BRASSICA: Oga Ghibli Gouache", cached_v02_models[("brassica", "oga_ghibli_gouache")], evals["brassica"][0], boxes["brassica"], PAPER_GROUNDS["oga_ghibli_gouache"]),
        ("BONSAI: Song Ink & Sakura Wash", cached_v02_models[("bonsai", "song_ink_celadon")], evals["bonsai"][0], boxes["bonsai"], PAPER_GROUNDS["song_ink_celadon"]),
        ("FICUS: Plein-Air Impasto Oil", cached_v02_models[("ficus", "plein_air_impasto")], evals["ficus"][0], boxes["ficus"], PAPER_GROUNDS["plein_air_impasto"]),
        ("FLOWERS: Curtis Watercolor", cached_v02_models[("flowers", "curtis_botanical_watercolor")], evals["flowers"][0], boxes["flowers"], PAPER_GROUNDS["curtis_botanical_watercolor"]),
    ]
    rigs_gif = [build_stochastic_wind_rig(sp[1], cfg=breeze_cfg, seed=700 + i * 31) for i, sp in enumerate(gif_specs)]

    frames_gif: list[Image.Image] = []
    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames
        canvas = Image.new("RGB", (gw * 4, gh + 36), (250, 248, 242))
        draw = ImageDraw.Draw(canvas)
        for ci, ((title_c, m_c, ev_c, bx_c, p_rgb), rig_c) in enumerate(zip(gif_specs, rigs_gif)):
            def_c, _, _ = step_stochastic_turbulent_wind(m_c, rig_c, phase_rad=ph, cfg=breeze_cfg)
            rgb_f, _ = _render_cloud_on_paper(def_c, ev_c, device, p_rgb)
            pad_u8 = tuple(int(c * 255) for c in p_rgb)
            canvas.paste(_crop_and_fit(rgb_f, bx_c, gw, gh, pad_u8), (ci * gw, 36))
            draw.text((ci * gw + 8, 10), title_c, fill=(24, 30, 38))
        frames_gif.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    frames_gif[0].save(
        resolve_write_path(out_dir / "anim_npr_v02_3d_brushstrokes_breeze.gif"),
        save_all=True,
        append_images=frames_gif[1:],
        duration=gif_dur_ms,
        loop=0,
        optimize=False,
    )

    report["total_wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_text(out_dir / "NATURAL_NPR_V02_REPORT.json", json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[NPR v02 Complete] All 3 panels, SH3 PLYs & 24-frame breeze GIF saved in {report['total_wall_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
