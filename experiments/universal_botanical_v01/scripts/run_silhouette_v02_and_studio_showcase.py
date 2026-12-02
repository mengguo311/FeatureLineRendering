#!/usr/bin/env python3
"""Showcase Arbitrary Custom 2D Silhouette Grafting + Interactive Studio Workflow under Natural NPR v02 (Dir 1+2)."""

from __future__ import annotations

import io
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
    PAPER_GROUNDS_V02,
    build_builtin_silhouette_library,
    compose_botanical_chimera_graft,
    stylize_grafted_botanical_v02,
    validate_and_ingest_custom_silhouette_bytes,
)
from universal_botanical.interactive_editor_engine import (
    BotanicalSceneEditorSession,
    BotanicalStudioAssetRegistry,
    CameraState,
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


def _fg_bbox(alpha: np.ndarray, pad_frac: float = 0.13) -> tuple[int, int, int, int]:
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


def _paste_silhouette_badge(tile: Image.Image, preview_u8: np.ndarray, size: int = 52) -> Image.Image:
    out = tile.copy()
    ic = Image.fromarray(preview_u8).resize((size, size), Image.Resampling.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(out)
    x0, y0 = out.width - size - 7, 7
    draw.rectangle([x0 - 2, y0 - 2, x0 + size + 1, y0 + size + 1], fill=(255, 255, 255), outline=(95, 110, 130), width=1)
    out.paste(ic, (x0, y0))
    return out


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


def _make_hand_sketched_custom_swallow_png() -> bytes:
    """Synthesize a custom hand-sketched symmetrical Crane / Lotus-Star silhouette PNG to test custom upload pipeline."""
    im = Image.new("L", (256, 256), 255)
    dr = ImageDraw.Draw(im)
    # Hand-sketched symmetrical 6-petal star-lotus with central petiole & 3 interior cutouts
    pts_l = [
        (128, 242), (123, 198), (72, 186), (92, 152), (26, 124), (88, 104),
        (46, 54), (108, 78), (128, 18),
    ]
    pts_r = [(256 - x, y) for (x, y) in reversed(pts_l[:-1])]
    dr.polygon(pts_l + pts_r, fill=14)
    dr.ellipse([(112, 108), (144, 140)], fill=255)
    dr.ellipse([(76, 118), (96, 136)], fill=255)
    dr.ellipse([(160, 118), (180, 136)], fill=255)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/silhouette_v02_studio")
    out_dir.mkdir(parents=True, exist_ok=True)

    sil_lib = build_builtin_silhouette_library(PROJECT_ROOT / "outputs/editor_silhouettes_v02/builtin")
    sil_templates = {k: v[1] for k, v in sil_lib.items()}

    # Also ingest a fresh custom hand-sketched PNG through the exact hardened upload pipeline!
    custom_id, custom_lbl, custom_tmpl, _ = validate_and_ingest_custom_silhouette_bytes(
        _make_hand_sketched_custom_swallow_png(),
        "hand_sketched_star_lotus.png",
        PROJECT_ROOT / "outputs/editor_silhouettes_v02/uploads",
        custom_label="手绘镂空星莲剪影",
    )
    sil_templates[custom_id] = custom_tmpl

    m_ficus, ev_ficus = _load_v02_scene("ficus")
    m_bonsai, ev_bonsai = _load_v02_scene("bonsai")
    m_brassica, ev_brassica = _load_v02_scene("brassica")
    sakura_bank = extract_real_donor_organ_bank(m_bonsai, top_k=12, prefer_laminar=False)

    # -----------------------------------------------------------------------
    # 1. Build 4 Arbitrary-2D-Silhouette & Multi-Modal Grafted Specimens
    # -----------------------------------------------------------------------

    # Specimen 1: Ficus + Morpho Azure Swallowtail Butterfly (2D PNG) + Real Sakura Symbiosis
    ctrs_f = np.array([o.centroid for o in m_ficus.organs], dtype=np.float64)
    z_med_f = float(np.median(ctrs_f[:, 2]))
    x_med_f = float(np.median(ctrs_f[:, 0]))
    s1_map: dict[int, tuple[str, str | None]] = {}
    for o, zv, xv in zip(m_ficus.organs, ctrs_f[:, 2], ctrs_f[:, 0]):
        if zv >= z_med_f and xv >= x_med_f - 0.02:
            s1_map[o.organ_id] = ("SILHOUETTE:swallowtail_butterfly", "morpho_azure_butterfly")
        elif zv >= z_med_f and xv < x_med_f - 0.02:
            s1_map[o.organ_id] = ("DONOR:sakura", None)
        else:
            s1_map[o.organ_id] = ("KEEP_HOST", None)
    sp1_raw, sp1_cut, sp1_info = compose_botanical_chimera_graft(
        m_ficus, s1_map, donor_banks={"sakura": sakura_bank}, silhouette_templates=sil_templates, size_multiplier=1.18
    )

    # Specimen 2: Bonsai Gnarled Trunk + Soaring Peace Dove (2D PNG) & Hand-Drawn 5-Petal Sakura (2D PNG)
    ctrs_b = np.array([o.centroid for o in m_bonsai.organs], dtype=np.float64)
    x_med_b = float(np.median(ctrs_b[:, 0]))
    s2_map: dict[int, tuple[str, str | None]] = {}
    for idx_b, (o, xv) in enumerate(zip(m_bonsai.organs, ctrs_b[:, 0])):
        if xv <= x_med_b:
            s2_map[o.organ_id] = ("SILHOUETTE:soaring_songbird_dove", "celadon_dove_jade")
        elif idx_b % 3 == 0:
            s2_map[o.organ_id] = ("ginkgo_biloba_fan", "golden_ginkgo")
        else:
            s2_map[o.organ_id] = ("SILHOUETTE:handdrawn_sakura_blossom", "sakura_rose_blossom")
    sp2_raw, sp2_cut, sp2_info = compose_botanical_chimera_graft(
        m_bonsai, s2_map, silhouette_templates=sil_templates, size_multiplier=1.15
    )

    # Specimen 3: Ficus + Amber Crescent Moon Moth (2D PNG) + Kirigami Lace-Cut Bodhi Heart (2D PNG)
    s3_map: dict[int, tuple[str, str | None]] = {}
    for o, zv, xv in zip(m_ficus.organs, ctrs_f[:, 2], ctrs_f[:, 0]):
        if zv >= z_med_f:
            s3_map[o.organ_id] = ("SILHOUETTE:crescent_moon_moth", "monarch_amber_butterfly")
        elif xv < x_med_f:
            s3_map[o.organ_id] = ("SILHOUETTE:kirigami_lace_heart", "jade_monstera")
        else:
            s3_map[o.organ_id] = ("KEEP_HOST", None)
    sp3_raw, sp3_cut, sp3_info = compose_botanical_chimera_graft(
        m_ficus, s3_map, silhouette_templates=sil_templates, size_multiplier=1.18
    )

    # Specimen 4: Brassica + User Hand-Sketched Star-Lotus PNG (`custom_*`) + 3D Fenestrated Monstera
    ctrs_br = np.array([o.centroid for o in m_brassica.organs], dtype=np.float64)
    z_q55 = float(np.percentile(ctrs_br[:, 2], 55.0))
    x_med_br = float(np.median(ctrs_br[:, 0]))
    s4_map: dict[int, tuple[str, str | None]] = {}
    for o, zv, xv in zip(m_brassica.organs, ctrs_br[:, 2], ctrs_br[:, 0]):
        if zv >= z_q55:
            s4_map[o.organ_id] = (f"SILHOUETTE:{custom_id}", "sakura_rose_blossom")
        elif xv < x_med_br:
            s4_map[o.organ_id] = ("monstera_fenestrated", "jade_monstera")
        else:
            s4_map[o.organ_id] = ("KEEP_HOST", None)
    sp4_raw, sp4_cut, sp4_info = compose_botanical_chimera_graft(
        m_brassica, s4_map, silhouette_templates=sil_templates, size_multiplier=1.14
    )

    specimens = [
        ("ficus_butterfly_sakura", "Ficus + 2D Butterfly\n+ Real Sakura Canopy", sp1_raw, sp1_cut, ev_ficus, sil_templates["swallowtail_butterfly"].preview_u8, sp1_info),
        ("bonsai_dove_blossom", "Bonsai + 2D Peace Dove\n+ Hand-Drawn Sakura", sp2_raw, sp2_cut, ev_bonsai, sil_templates["soaring_songbird_dove"].preview_u8, sp2_info),
        ("ficus_moth_kirigami", "Ficus + 2D Moon Moth\n+ Kirigami Lace Leaf", sp3_raw, sp3_cut, ev_ficus, sil_templates["crescent_moon_moth"].preview_u8, sp3_info),
        ("brassica_sketch_lotus", "Brassica + Hand-Sketch\nStar-Lotus + Monstera", sp4_raw, sp4_cut, ev_brassica, custom_tmpl.preview_u8, sp4_info),
    ]

    report: dict[str, Any] = {
        "schema": "custom_2d_silhouette_graft_and_studio_npr_v02",
        "device": str(device),
        "builtin_silhouettes": list(sil_lib.keys()),
        "ingested_custom_silhouette_id": custom_id,
        "specimens": {},
    }

    mat_rows: list[tuple[str, list[Image.Image]]] = []
    styled_cache: dict[tuple[str, str], UniversalBotanicalModel] = {}
    boxes_spec: dict[str, tuple[int, int, int, int]] = {}

    for key_s, lbl_s, raw_m, cut_ids, ev_v, badge_u8, info_s in specimens:
        r_raw, al_raw = render_sh3_cloud(raw_m.cloud, ev_v, device)
        bx = _fg_bbox(al_raw, pad_frac=0.13)
        boxes_spec[key_s] = bx

        lf_j = compute_3d_botanical_light_field(raw_m)
        raw_tile = _paste_silhouette_badge(_crop_and_fit(r_raw, bx, 235, 230), badge_u8)
        row_ims = [raw_tile]
        spec_st: dict[str, Any] = {"composition": info_s, "presets": {}}

        for pr in NATURAL_NPR_V02_PRESETS:
            st_m, st_d = stylize_grafted_botanical_v02(raw_m, preset=pr, precision_cutout_oids=cut_ids, lf=lf_j)
            styled_cache[(key_s, pr)] = st_m
            spec_st["presets"][pr] = st_d
            p_rgb = PAPER_GROUNDS_V02[pr]
            r_p, _ = _render_on_paper(st_m.cloud, ev_v, device, p_rgb)
            row_ims.append(_crop_and_fit(r_p, bx, 235, 230, tuple(int(c * 255) for c in p_rgb)))

        export_standard_sh3_ply(out_dir / f"{key_s}_oga_ghibli_v02.ply", styled_cache[(key_s, "oga_ghibli_gouache")].cloud)
        mat_rows.append((f"{lbl_s}\n2D PNG -> 3D + Joint AO", row_ims))
        report["specimens"][key_s] = spec_st
        print(f"[2D Silhouette v02] Completed {key_s}", flush=True)

    _save_grid_panel(
        out_dir / "silhouette_graft_v02_4specimens_x_4styles.png",
        [
            "Raw 2D->3D Graft (+Mask)",
            "1. Oga Ghibli Gouache",
            "2. Plein-Air Impasto Oil",
            "3. Song Ink & Mineral Wash",
            "4. Curtis Botanical Watercolor",
        ],
        mat_rows,
        235,
        230,
        lw=225,
    )

    # -----------------------------------------------------------------------
    # 2. Panel 2: 3.0x Macro Close-Ups (2D Silhouette Eyelets, Streamers & Old v01 vs v02!)
    # -----------------------------------------------------------------------
    tw2, th2 = 250, 235
    macro_rows: list[tuple[str, list[Image.Image]]] = []
    macro_specs = [
        ("ficus_butterfly_sakura", "Butterfly Ocelli + Sakura\n3.0x Wing Cutouts & AO", sp1_raw, ev_ficus, (0.58, 0.34)),
        ("bonsai_dove_blossom", "Soaring Dove + 5-Petal\n3.0x Eyelets & Notches", sp2_raw, ev_bonsai, (0.45, 0.36)),
        ("ficus_moth_kirigami", "Moon Moth + Kirigami\n3.0x Streamers & Lace", sp3_raw, ev_ficus, (0.44, 0.44)),
        ("brassica_sketch_lotus", "Hand-Sketched Star-Lotus\n3.0x Custom 3-Hole Mask", sp4_raw, ev_brassica, (0.48, 0.36)),
    ]
    for key_s, lbl_m, raw_m, ev_v, (fcx, fcy) in macro_specs:
        bx = boxes_spec[key_s]
        x0, y0, x1, y1 = bx
        zw, zh = max(80, int((x1 - x0) * 0.38)), max(80, int((y1 - y0) * 0.36))
        cx_z, cy_z = int(x0 + fcx * (x1 - x0)), int(y0 + fcy * (y1 - y0))
        zc = (max(0, cx_z - zw // 2), max(0, cy_z - zh // 2), min(ev_v.width, cx_z + zw // 2), min(ev_v.height, cy_z + zh // 2))

        r_src, _ = render_sh3_cloud(raw_m.cloud, ev_v, device, zoom_crop=zc, out_size=(tw2, th2))
        old_gh, _ = compose_stylized_universal_plant(raw_m, "ghibli_gouache")
        r_old, _ = render_sh3_cloud(old_gh.cloud, ev_v, device, zoom_crop=zc, out_size=(tw2, th2))
        r_gh, _ = _render_on_paper(styled_cache[(key_s, "oga_ghibli_gouache")].cloud, ev_v, device, PAPER_GROUNDS_V02["oga_ghibli_gouache"], zoom_crop=zc, out_size=(tw2, th2))
        r_su, _ = _render_on_paper(styled_cache[(key_s, "song_ink_celadon")].cloud, ev_v, device, PAPER_GROUNDS_V02["song_ink_celadon"], zoom_crop=zc, out_size=(tw2, th2))

        def _u8im(a: np.ndarray) -> Image.Image:
            return Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        macro_rows.append((f"{lbl_m}\nSharp Eyelets Preserved", [_u8im(r_src), _u8im(r_old), _u8im(r_gh), _u8im(r_su)]))

    _save_grid_panel(
        out_dir / "silhouette_graft_3x_macro_cutout_and_shadow_proof.png",
        [
            "3.0x Raw 2D->3D Silhouette",
            "3.0x Old v01 (Erased Hue!)",
            "3.0x v02 Oga Ghibli (Dir 1+2)",
            "3.0x v02 Song Ink & Mineral",
        ],
        macro_rows,
        tw2,
        th2,
        lw=230,
    )

    # -----------------------------------------------------------------------
    # 3. Panel 3: Live Web Studio Interactive Authoring Workflow Proof!
    # -----------------------------------------------------------------------
    reg = BotanicalStudioAssetRegistry(PROJECT_ROOT)
    ed_ficus = BotanicalSceneEditorSession("ficus", PROJECT_ROOT, device, registry=reg)
    cam0 = CameraState(view_idx=0, yaw_offset_deg=0.0, pitch_offset_deg=0.0, zoom=1.18)

    # Step A: Select Upper Crown via Studio API
    upper_ids = ed_ficus.select_organs_by_crown_sector("UPPER_CROWN")
    png_step1, _, _ = ed_ficus.render_viewport_png(cam0, mode="sh3_hybrid", selected_ids=upper_ids[:36], show_splines=True)

    # Step B: Interactively Graft Half Upper Crown -> Morpho Butterfly 2D PNG, Other Half -> 5-Lobed Crimson Maple!
    half_n = len(upper_ids) // 2
    ed_ficus.graft_selected_organs(upper_ids[:half_n], "SILHOUETTE:swallowtail_butterfly", palette_name="morpho_azure_butterfly", size_multiplier=1.18)
    ed_ficus.graft_selected_organs(upper_ids[half_n:], "palmate_maple_5lobe", palette_name="crimson_maple", size_multiplier=1.12)
    png_step2, _, _ = ed_ficus.render_viewport_png(cam0, mode="sh3_hybrid", selected_ids=[], show_splines=False)

    # Step C: Switch Live Studio to Oga Ghibli Gouache (`npr_v02`)
    ed_ficus.set_npr_style("oga_ghibli_gouache", use_paper_ground=True)
    png_step3, _, _ = ed_ficus.render_viewport_png(cam0, mode="npr_v02", selected_ids=[], show_splines=False)

    # Step D: Switch Live Studio to Song Ink & Mineral Azurite/Rouge (`song_ink_celadon`)
    ed_ficus.set_npr_style("song_ink_celadon", use_paper_ground=True)
    png_step4, _, _ = ed_ficus.render_viewport_png(cam0, mode="npr_v02", selected_ids=[], show_splines=False)

    # Step E: Switch Live Studio to Curtis Botanical Watercolor (`curtis_botanical_watercolor`)
    ed_ficus.set_npr_style("curtis_botanical_watercolor", use_paper_ground=True)
    png_step5, _, _ = ed_ficus.render_viewport_png(cam0, mode="npr_v02", selected_ids=[], show_splines=False)

    def _fit_bytes(b: bytes, w: int = 230, h: int = 235) -> Image.Image:
        im = Image.open(io.BytesIO(b)).convert("RGB")
        sc = min((w - 6) / im.width, (h - 6) / im.height)
        nw, nh = int(round(im.width * sc)), int(round(im.height * sc))
        rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
        cv = Image.new("RGB", (w, h), rs.getpixel((2, 2)))
        cv.paste(rs, ((w - nw) // 2, (h - nh) // 2))
        return cv

    _save_grid_panel(
        out_dir / "studio_interactive_graft_and_npr_workflow.png",
        [
            "1. Pick/Sector Select Organs",
            "2. Graft 2D Butterfly + Maple",
            "3. Live Studio: Oga Ghibli",
            "4. Live Studio: Song Ink",
            "5. Live Studio: Watercolor",
        ],
        [(
            "Web Studio Live Session\nhttp://127.0.0.1:18790\nPoint-Click + Undo/Redo",
            [_fit_bytes(png_step1), _fit_bytes(png_step2), _fit_bytes(png_step3), _fit_bytes(png_step4), _fit_bytes(png_step5)],
        )],
        230,
        235,
        lw=220,
    )

    # -----------------------------------------------------------------------
    # 4. Animated GIF: 4 Custom 2D Silhouette v02 Trees in Stochastic Breeze!
    # -----------------------------------------------------------------------
    n_frames = 24
    gw, gh = 265, 255
    breeze_cfg = WIND_REGIME_PRESETS["lively_gusty_breeze"]
    gif_items = [
        ("Butterfly+Sakura: Oga Ghibli", styled_cache[("ficus_butterfly_sakura", "oga_ghibli_gouache")], ev_ficus, boxes_spec["ficus_butterfly_sakura"], PAPER_GROUNDS_V02["oga_ghibli_gouache"]),
        ("Peace Dove+Sakura: Song Ink", styled_cache[("bonsai_dove_blossom", "song_ink_celadon")], ev_bonsai, boxes_spec["bonsai_dove_blossom"], PAPER_GROUNDS_V02["song_ink_celadon"]),
        ("Moon Moth+Lace: Plein-Air Oil", styled_cache[("ficus_moth_kirigami", "plein_air_impasto")], ev_ficus, boxes_spec["ficus_moth_kirigami"], PAPER_GROUNDS_V02["plein_air_impasto"]),
        ("Hand-Sketch Lotus: Watercolor", styled_cache[("brassica_sketch_lotus", "curtis_botanical_watercolor")], ev_brassica, boxes_spec["brassica_sketch_lotus"], PAPER_GROUNDS_V02["curtis_botanical_watercolor"]),
    ]
    rigs = [build_stochastic_wind_rig(it[1], cfg=breeze_cfg, seed=710 + i * 31) for i, it in enumerate(gif_items)]
    frames: list[Image.Image] = []
    max_sup_drift = 0.0

    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames
        c = Image.new("RGB", (gw * 4, gh + 36), (250, 248, 242))
        d = ImageDraw.Draw(c)
        for ci, ((ttl, m_c, ev_c, bx_c, p_rgb), rg) in enumerate(zip(gif_items, rigs)):
            dc, _, st_w = step_stochastic_turbulent_wind(m_c, rg, phase_rad=ph, cfg=breeze_cfg)
            max_sup_drift = max(max_sup_drift, st_w["max_support_drift_pmed"])
            rf, _ = _render_on_paper(dc, ev_c, device, p_rgb)
            c.paste(_crop_and_fit(rf, bx_c, gw, gh, tuple(int(x * 255) for x in p_rgb)), (ci * gw, 36))
            d.text((ci * gw + 8, 10), ttl, fill=(22, 28, 36))
        frames.append(c.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    frames[0].save(
        resolve_write_path(out_dir / "anim_silhouette_graft_v02_breeze.gif"),
        save_all=True, append_images=frames[1:], duration=65, loop=0, optimize=False,
    )

    report["max_support_and_stand_wind_drift_pmed"] = max_sup_drift
    report["total_wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_text(out_dir / "SILHOUETTE_GRAFT_AND_STUDIO_V02_REPORT.json", json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Silhouette v02 & Studio Showcase Complete] Saved in {report['total_wall_seconds']}s (max_support_drift={max_sup_drift})!", flush=True)


if __name__ == "__main__":
    main()
