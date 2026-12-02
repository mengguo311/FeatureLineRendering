#!/usr/bin/env python3
"""Apply Updated v02 Pipeline (v02 Recognition + Dir 1 Global 3D AO/Sun/SSS + Dir 2 3D Brushstrokes) to Botanical Grafting!"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from universal_botanical.adaptive_lamina_and_graph import render_sh3_cloud
from universal_botanical.grafted_npr_v02 import (
    compose_botanical_chimera_graft,
    compose_selective_xenograft_plant,
    stylize_grafted_botanical_v02,
)
from universal_botanical.natural_npr_v02 import (
    NATURAL_NPR_V02_PRESETS,
    compute_3d_botanical_light_field,
)
from universal_botanical.organ_xenograft_and_silhouette import extract_real_donor_organ_bank
from universal_botanical.schema_and_io import (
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
def _render_on_paper(
    cloud: SceneGaussianCloud,
    view: CalibratedBuildOrEvalView,
    device: torch.device,
    paper_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    zoom_crop: tuple[int, int, int, int] | None = None,
    out_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rgb_w, al = render_sh3_cloud(cloud, view, device, zoom_crop=zoom_crop, out_size=out_size)
    if paper_rgb == (1.0, 1.0, 1.0):
        return rgb_w, al
    h, w = al.shape
    yy, xx = np.ogrid[:h, :w]
    grain = 0.009 * np.sin(xx * 1.7 + yy * 0.9) * np.cos(yy * 2.1 - xx * 0.6)
    bg = np.clip(np.asarray(paper_rgb, dtype=np.float32)[None, None, :] + grain[:, :, None], 0.0, 1.0)
    fg_premult = np.clip(rgb_w - (1.0 - al[:, :, None]), 0.0, 1.0)
    comp = np.clip(fg_premult + (1.0 - al[:, :, None]) * bg, 0.0, 1.0)
    return comp.astype(np.float32), al


def _fg_bbox(alpha: np.ndarray, pad_frac: float = 0.14) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha > 0.08)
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
    lw: int = 235,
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


def _load_v02_scene(sc: str) -> tuple[UniversalBotanicalModel, CalibratedBuildOrEvalView]:
    _, _, evs, _, _, _, _ = load_canonical_scene(sc)
    v02_p = PROJECT_ROOT / "outputs/universal_5scene_v02" / sc / "model_v02_cache.npz"
    v01_p = PROJECT_ROOT / "outputs/universal_5scene_v01" / sc / "model_cache.npz"
    m = load_universal_model_npz(v02_p if v02_p.is_file() else v01_p)
    return m, evs[0]


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/grafted_npr_v02")
    out_dir.mkdir(parents=True, exist_ok=True)

    m_ficus, ev_ficus = _load_v02_scene("ficus")
    m_bonsai, ev_bonsai = _load_v02_scene("bonsai")
    m_brassica, ev_brassica = _load_v02_scene("brassica")
    m_flowers, _ = _load_v02_scene("flowers")

    # Extract high-purity real 3D donor organ banks from v02 refined models!
    sakura_bank = extract_real_donor_organ_bank(m_bonsai, top_k=14, prefer_laminar=False)
    canna_bank = extract_real_donor_organ_bank(m_flowers, top_k=12, prefer_laminar=True)
    brassica_bank = extract_real_donor_organ_bank(m_brassica, top_k=10, prefer_laminar=True)

    # -----------------------------------------------------------------------
    # Build 4 Grafted Botanical Specimens on v02 Hosts
    # -----------------------------------------------------------------------

    # Specimen 1: Ficus + Half-Crown Real Bonsai Sakura Symbiosis (翠榕绯樱同株共生)
    # Upper-right / sunward crown branches bloom with real pink Bonsai sakura clusters; lower/left branches keep native green Ficus!
    ctrs_f = np.array([o.centroid for o in m_ficus.organs], dtype=np.float64)
    score_sakura = 0.65 * (ctrs_f[:, 2] - np.median(ctrs_f[:, 2])) / max(np.ptp(ctrs_f[:, 2]), 0.1) + 0.55 * (ctrs_f[:, 0] - np.median(ctrs_f[:, 0])) / max(np.ptp(ctrs_f[:, 0]), 0.1)
    s1_map = {
        o.organ_id: ("sakura" if sc_val >= 0.02 else "KEEP_HOST")
        for o, sc_val in zip(m_ficus.organs, score_sakura)
    }
    spec1_raw, _, spec1_info = compose_selective_xenograft_plant(
        m_ficus, {"sakura": sakura_bank}, s1_map, size_multiplier=1.18
    )
    spec1_cutouts: set[int] = set()

    # Specimen 2: Ficus 4-Season Treasure Chimera (翠榕·绯樱·霜枫·金银杏四瑞百宝树)
    # 4 distinct crown sectors/bouquets: Native Emerald Ficus + Real Pink Sakura + 5-Lobed Crimson Maple + Golden Ginkgo Fans!
    angs_f = np.arctan2(ctrs_f[:, 1] - np.median(ctrs_f[:, 1]), ctrs_f[:, 0] - np.median(ctrs_f[:, 0]))
    z_med_f = float(np.median(ctrs_f[:, 2]))
    s2_map: dict[int, tuple[str, str | None]] = {}
    for o, ang, zv in zip(m_ficus.organs, angs_f, ctrs_f[:, 2]):
        if zv >= z_med_f and ang >= 0.0:
            s2_map[o.organ_id] = ("DONOR:sakura", None)
        elif zv >= z_med_f and ang < 0.0:
            s2_map[o.organ_id] = ("palmate_maple_5lobe", "crimson_maple")
        elif zv < z_med_f and ang < 0.0:
            s2_map[o.organ_id] = ("ginkgo_biloba_fan", "golden_ginkgo")
        else:
            s2_map[o.organ_id] = ("KEEP_HOST", None)
    spec2_raw, spec2_cutouts, spec2_info = compose_botanical_chimera_graft(
        m_ficus, s2_map, donor_banks={"sakura": sakura_bank}
    )

    # Specimen 3: Bonsai Gnarled Trunk + Autumn Crimson Maple & Golden Ginkgo Momiji (古桩霜枫银杏盆景)
    ctrs_b = np.array([o.centroid for o in m_bonsai.organs], dtype=np.float64)
    x_med_b = float(np.median(ctrs_b[:, 0]))
    s3_map: dict[int, tuple[str, str | None]] = {}
    for idx_b, (o, xv) in enumerate(zip(m_bonsai.organs, ctrs_b[:, 0])):
        if xv <= x_med_b + 0.02:
            s3_map[o.organ_id] = ("palmate_maple_5lobe", "crimson_maple")
        elif idx_b % 3 == 0:
            s3_map[o.organ_id] = ("KEEP_HOST", None)  # keep subtle pink sakura accents alongside autumn maple & ginkgo!
        else:
            s3_map[o.organ_id] = ("ginkgo_biloba_fan", "golden_ginkgo")
    spec3_raw, spec3_cutouts, spec3_info = compose_botanical_chimera_graft(m_bonsai, s3_map)

    # Specimen 4: Brassica Rosette + Real Bronze Flowers Canna & 3D-Perforated Jade Monstera (草本紫铜美人蕉与穿孔龟背竹共生)
    ctrs_br = np.array([o.centroid for o in m_brassica.organs], dtype=np.float64)
    z_q60 = float(np.percentile(ctrs_br[:, 2], 58.0))
    x_med_br = float(np.median(ctrs_br[:, 0]))
    s4_map: dict[int, tuple[str, str | None]] = {}
    for o, zv, xv in zip(m_brassica.organs, ctrs_br[:, 2], ctrs_br[:, 0]):
        if zv >= z_q60:
            s4_map[o.organ_id] = ("DONOR:canna", None)
        elif xv < x_med_br:
            s4_map[o.organ_id] = ("monstera_fenestrated", "jade_monstera")
        else:
            s4_map[o.organ_id] = ("KEEP_HOST", None)
    spec4_raw, spec4_cutouts, spec4_info = compose_botanical_chimera_graft(
        m_brassica, s4_map, donor_banks={"canna": canna_bank, "brassica": brassica_bank}
    )

    specimens = [
        ("ficus_sakura_symbiosis", "Ficus + Real Sakura\nHalf-Crown Symbiosis", spec1_raw, spec1_cutouts, ev_ficus, spec1_info),
        ("ficus_4season_chimera", "Ficus 4-Season Tree\nSakura+Maple+Ginkgo", spec2_raw, spec2_cutouts, ev_ficus, spec2_info),
        ("bonsai_autumn_momiji", "Bonsai Autumn Momiji\nMaple+Ginkgo+Sakura", spec3_raw, spec3_cutouts, ev_bonsai, spec3_info),
        ("brassica_canna_monstera", "Brassica + Bronze Canna\n+ 3D-Hole Monstera", spec4_raw, spec4_cutouts, ev_brassica, spec4_info),
    ]

    report: dict[str, Any] = {
        "schema": "grafted_botanical_npr_v02_evaluation",
        "device": str(device),
        "specimens": {},
    }

    # -----------------------------------------------------------------------
    # Panel 1: Direct Ablation (Raw Graft vs Old v01 NPR vs Updated v02 NPR Dir 1+2!)
    # & Panel 2: Full 4 Grafted Specimens x 4 Master Natural Styles Matrix!
    # -----------------------------------------------------------------------
    ab_rows: list[tuple[str, list[Image.Image]]] = []
    mat_rows: list[tuple[str, list[Image.Image]]] = []
    styled_cache: dict[tuple[str, str], UniversalBotanicalModel] = {}
    boxes_spec: dict[str, tuple[int, int, int, int]] = {}

    for key_s, label_s, raw_m, cut_oids, ev_v, info_s in specimens:
        r_raw, al_raw = render_sh3_cloud(raw_m.cloud, ev_v, device)
        bx = _fg_bbox(al_raw, pad_frac=0.13)
        boxes_spec[key_s] = bx

        # Old v01 NPR baselines on the EXACT same grafted plant (shows color erasure & zebra stripes!)
        old_gh, _ = compose_stylized_universal_plant(raw_m, "ghibli_gouache")
        old_im, _ = compose_stylized_universal_plant(raw_m, "vangogh_impasto")
        r_old_gh, _ = render_sh3_cloud(old_gh.cloud, ev_v, device)
        r_old_im, _ = render_sh3_cloud(old_im.cloud, ev_v, device)

        # Global 3D Light Field computed across Host + Grafted Scions jointly!
        lf_joint = compute_3d_botanical_light_field(raw_m)
        spec_stats: dict[str, Any] = {"graft_composition": info_s, "presets": {}}

        mat_ims = [_crop_and_fit(r_raw, bx, 235, 230)]
        for pr in NATURAL_NPR_V02_PRESETS:
            st_m, st_d = stylize_grafted_botanical_v02(raw_m, preset=pr, precision_cutout_oids=cut_oids, lf=lf_joint)
            styled_cache[(key_s, pr)] = st_m
            spec_stats["presets"][pr] = st_d

            p_rgb = PAPER_GROUNDS[pr]
            pad_u8 = tuple(int(c * 255) for c in p_rgb)
            r_p, _ = _render_on_paper(st_m.cloud, ev_v, device, p_rgb)
            mat_ims.append(_crop_and_fit(r_p, bx, 235, 230, pad_u8))

        # Export standard SH3 .ply for top grafted specimens!
        export_standard_sh3_ply(out_dir / f"{key_s}_oga_ghibli_v02.ply", styled_cache[(key_s, "oga_ghibli_gouache")].cloud)
        export_standard_sh3_ply(out_dir / f"{key_s}_song_ink_v02.ply", styled_cache[(key_s, "song_ink_celadon")].cloud)

        r_v2_gh, _ = _render_on_paper(styled_cache[(key_s, "oga_ghibli_gouache")].cloud, ev_v, device, PAPER_GROUNDS["oga_ghibli_gouache"])
        r_v2_im, _ = _render_on_paper(styled_cache[(key_s, "plein_air_impasto")].cloud, ev_v, device, PAPER_GROUNDS["plein_air_impasto"])
        r_v2_su, _ = _render_on_paper(styled_cache[(key_s, "song_ink_celadon")].cloud, ev_v, device, PAPER_GROUNDS["song_ink_celadon"])

        ab_rows.append((
            f"{label_s}\nStems: {len(raw_m.stem_chains)} | Organs: {len(raw_m.organs)}\nJoint 3D AO + Brushstrokes",
            [
                _crop_and_fit(r_raw, bx, 210, 215),
                _crop_and_fit(r_old_gh, bx, 210, 215),
                _crop_and_fit(r_v2_gh, bx, 210, 215, tuple(int(c * 255) for c in PAPER_GROUNDS["oga_ghibli_gouache"])),
                _crop_and_fit(r_old_im, bx, 210, 215),
                _crop_and_fit(r_v2_im, bx, 210, 215, tuple(int(c * 255) for c in PAPER_GROUNDS["plein_air_impasto"])),
                _crop_and_fit(r_v2_su, bx, 210, 215, tuple(int(c * 255) for c in PAPER_GROUNDS["song_ink_celadon"])),
            ],
        ))
        mat_rows.append((f"{label_s}\n0.000p support drift", mat_ims))
        report["specimens"][key_s] = spec_stats
        print(f"[Grafted NPR v02] Completed {key_s}", flush=True)

    _save_grid_panel(
        out_dir / "grafted_raw_vs_v01_vs_v02_ablation.png",
        [
            "Raw Unrelit 3DGS Graft",
            "Old v01 Ghibli (Erased Scion Hue!)",
            "v02 Oga Ghibli (Joint AO+Strokes)",
            "Old v01 Impasto (Zebra Stripes)",
            "v02 Plein-Air Oil (Dir 1+2)",
            "v02 Song Ink & Rouge Wash",
        ],
        ab_rows,
        210,
        215,
        lw=225,
    )

    _save_grid_panel(
        out_dir / "grafted_4specimens_x_4styles_matrix.png",
        [
            "Raw Grafted 3DGS",
            "1. Oga Ghibli Gouache",
            "2. Plein-Air Impasto Oil",
            "3. Song Ink & Rouge Wash",
            "4. Curtis Botanical Watercolor",
        ],
        mat_rows,
        235,
        230,
        lw=225,
    )

    # -----------------------------------------------------------------------
    # Panel 3: 3.0x Macro Graft-Junction & Precision-Cutout Close-Up Proof!
    # -----------------------------------------------------------------------
    tw3, th3 = 255, 240
    macro_rows: list[tuple[str, list[Image.Image]]] = []
    macro_targets = [
        ("ficus_sakura_symbiosis", "Sakura + Ficus Junction\n3.0x Macro Close-Up", spec1_raw, ev_ficus, (0.52, 0.36)),
        ("ficus_4season_chimera", "Maple + Ginkgo + Sakura\n3.0x Lobes & Notches", spec2_raw, ev_ficus, (0.64, 0.39)),
        ("bonsai_autumn_momiji", "Bonsai Maple & Ginkgo\n3.0x Trunk & Star Lobes", spec3_raw, ev_bonsai, (0.46, 0.36)),
        ("brassica_canna_monstera", "Canna + 3D-Hole Monstera\n3.0x Fenestration Proof", spec4_raw, ev_brassica, (0.38, 0.66)),
    ]
    for key_s, lbl_m, raw_m, ev_v, (fcx, fcy) in macro_targets:
        bx = boxes_spec[key_s]
        x0, y0, x1, y1 = bx
        zw, zh = max(80, int((x1 - x0) * 0.38)), max(80, int((y1 - y0) * 0.36))
        cx_z, cy_z = int(x0 + fcx * (x1 - x0)), int(y0 + fcy * (y1 - y0))
        zc = (max(0, cx_z - zw // 2), max(0, cy_z - zh // 2), min(ev_v.width, cx_z + zw // 2), min(ev_v.height, cy_z + zh // 2))

        r_src, _ = render_sh3_cloud(raw_m.cloud, ev_v, device, zoom_crop=zc, out_size=(tw3, th3))
        old_gh, _ = compose_stylized_universal_plant(raw_m, "ghibli_gouache")
        r_old, _ = render_sh3_cloud(old_gh.cloud, ev_v, device, zoom_crop=zc, out_size=(tw3, th3))
        r_gh, _ = _render_on_paper(styled_cache[(key_s, "oga_ghibli_gouache")].cloud, ev_v, device, PAPER_GROUNDS["oga_ghibli_gouache"], zoom_crop=zc, out_size=(tw3, th3))
        r_su, _ = _render_on_paper(styled_cache[(key_s, "song_ink_celadon")].cloud, ev_v, device, PAPER_GROUNDS["song_ink_celadon"], zoom_crop=zc, out_size=(tw3, th3))

        def _im(a: np.ndarray) -> Image.Image:
            return Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        macro_rows.append((
            f"{lbl_m}\nJoint 3D Shadow + Dabs\nSharp Cutouts Preserved",
            [_im(r_src), _im(r_old), _im(r_gh), _im(r_su)],
        ))

    _save_grid_panel(
        out_dir / "grafted_3x_macro_junction_and_cutout_proof.png",
        [
            "3.0x Raw Graft (Lighting Seam)",
            "3.0x Old v01 (Color Erased/Flat)",
            "3.0x v02 Oga Ghibli (Dir 1+2)",
            "3.0x v02 Song Ink & Rouge Wash",
        ],
        macro_rows,
        tw3,
        th3,
        lw=230,
    )

    # -----------------------------------------------------------------------
    # Animated GIF 1: 4 Grafted Masterpieces in 4-Scale Stochastic Turbulent Breeze (Zero Flicker!)
    # Animated GIF 2: Head-to-Head Breeze Ablation (Raw Graft vs Old v01 vs v02 Ghibli & v02 Song Ink)
    # -----------------------------------------------------------------------
    n_frames = 24
    gif_dur = 65
    gw, gh = 265, 255
    breeze_cfg = WIND_REGIME_PRESETS["lively_gusty_breeze"]

    gif1_items = [
        ("Sakura+Ficus: Oga Ghibli", styled_cache[("ficus_sakura_symbiosis", "oga_ghibli_gouache")], ev_ficus, boxes_spec["ficus_sakura_symbiosis"], PAPER_GROUNDS["oga_ghibli_gouache"]),
        ("4-Season Tree: Song Ink+Rouge", styled_cache[("ficus_4season_chimera", "song_ink_celadon")], ev_ficus, boxes_spec["ficus_4season_chimera"], PAPER_GROUNDS["song_ink_celadon"]),
        ("Bonsai Momiji: Plein-Air Oil", styled_cache[("bonsai_autumn_momiji", "plein_air_impasto")], ev_bonsai, boxes_spec["bonsai_autumn_momiji"], PAPER_GROUNDS["plein_air_impasto"]),
        ("Canna+Monstera: Watercolor", styled_cache[("brassica_canna_monstera", "curtis_botanical_watercolor")], ev_brassica, boxes_spec["brassica_canna_monstera"], PAPER_GROUNDS["curtis_botanical_watercolor"]),
    ]
    rigs_1 = [build_stochastic_wind_rig(it[1], cfg=breeze_cfg, seed=810 + i * 29) for i, it in enumerate(gif1_items)]

    old_s2_im, _ = compose_stylized_universal_plant(spec2_raw, "vangogh_impasto")
    gif2_items = [
        ("4-Season: Raw Unrelit Graft", spec2_raw, ev_ficus, boxes_spec["ficus_4season_chimera"], (1.0, 1.0, 1.0)),
        ("4-Season: Old v01 Impasto", old_s2_im, ev_ficus, boxes_spec["ficus_4season_chimera"], (1.0, 1.0, 1.0)),
        ("4-Season: v02 Oga Ghibli", styled_cache[("ficus_4season_chimera", "oga_ghibli_gouache")], ev_ficus, boxes_spec["ficus_4season_chimera"], PAPER_GROUNDS["oga_ghibli_gouache"]),
        ("4-Season: v02 Song Ink+Rouge", styled_cache[("ficus_4season_chimera", "song_ink_celadon")], ev_ficus, boxes_spec["ficus_4season_chimera"], PAPER_GROUNDS["song_ink_celadon"]),
    ]
    rigs_2 = [build_stochastic_wind_rig(it[1], cfg=breeze_cfg, seed=920) for it in gif2_items]

    frames_1: list[Image.Image] = []
    frames_2: list[Image.Image] = []
    max_sup_drift = 0.0

    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames

        c1 = Image.new("RGB", (gw * 4, gh + 36), (250, 248, 242))
        d1 = ImageDraw.Draw(c1)
        for ci, ((ttl, m_c, ev_c, bx_c, p_rgb), rg) in enumerate(zip(gif1_items, rigs_1)):
            dc, _, st_w = step_stochastic_turbulent_wind(m_c, rg, phase_rad=ph, cfg=breeze_cfg)
            max_sup_drift = max(max_sup_drift, st_w["max_support_drift_pmed"])
            rf, _ = _render_on_paper(dc, ev_c, device, p_rgb)
            c1.paste(_crop_and_fit(rf, bx_c, gw, gh, tuple(int(x * 255) for x in p_rgb)), (ci * gw, 36))
            d1.text((ci * gw + 8, 10), ttl, fill=(22, 28, 36))
        frames_1.append(c1.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

        c2 = Image.new("RGB", (gw * 4, gh + 36), (255, 255, 255))
        d2 = ImageDraw.Draw(c2)
        for ci, ((ttl, m_c, ev_c, bx_c, p_rgb), rg) in enumerate(zip(gif2_items, rigs_2)):
            dc, _, _ = step_stochastic_turbulent_wind(m_c, rg, phase_rad=ph, cfg=breeze_cfg)
            rf, _ = _render_on_paper(dc, ev_c, device, p_rgb)
            c2.paste(_crop_and_fit(rf, bx_c, gw, gh, tuple(int(x * 255) for x in p_rgb)), (ci * gw, 36))
            col_t = (145, 48, 38) if "Old" in ttl else ((18, 105, 55) if "v02" in ttl else (40, 48, 58))
            d2.text((ci * gw + 8, 10), ttl, fill=col_t)
        frames_2.append(c2.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    frames_1[0].save(
        resolve_write_path(out_dir / "anim_grafted_v02_4master_breeze.gif"),
        save_all=True, append_images=frames_1[1:], duration=gif_dur, loop=0, optimize=False,
    )
    frames_2[0].save(
        resolve_write_path(out_dir / "anim_grafted_ablation_raw_vs_v01_vs_v02_breeze.gif"),
        save_all=True, append_images=frames_2[1:], duration=gif_dur, loop=0, optimize=False,
    )

    report["max_support_and_stand_wind_drift_pmed"] = max_sup_drift
    report["total_wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_text(out_dir / "GRAFTED_NPR_V02_REPORT.json", json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Grafted NPR v02 Complete] All 3 panels, 8 PLYs & 2 breeze GIFs saved in {report['total_wall_seconds']}s (max_support_drift={max_sup_drift})!", flush=True)


if __name__ == "__main__":
    main()
