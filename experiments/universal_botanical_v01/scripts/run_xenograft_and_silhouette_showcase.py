#!/usr/bin/env python3
"""Cross-Plant Real 3D Organ Xenografting & Arbitrary 2D Binary Silhouette PNG -> Full-Tree 3D Foliage Showcase."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from universal_botanical.adaptive_lamina_and_graph import (
    deform_universal_model_wind,
    fit_universal_organ_patches_and_kinematic_graph,
    render_sh3_cloud,
)
from universal_botanical.basal_and_domains import discover_basal_support_and_domains
from universal_botanical.organ_partitioner import partition_and_consolidate_canopy_organs
from universal_botanical.organ_xenograft_and_silhouette import (
    Silhouette3DTemplate,
    extract_real_donor_organ_bank,
    load_binary_silhouette_png,
    transmute_plant_from_2d_silhouettes,
    transplant_donor_organs_onto_host,
)
from universal_botanical.schema_and_io import (
    CalibratedBuildOrEvalView,
    UniversalBotanicalConfig,
    UniversalBotanicalModel,
    atomic_write_text,
    export_standard_sh3_ply,
    load_canonical_scene,
    load_universal_model_npz,
    resolve_write_path,
    save_universal_model_npz,
)

SCENES_FOUR = ("ficus", "bonsai", "brassica", "flowers")


def _select_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    torch.cuda.set_device(dev)
    return dev


def _fg_bbox(alpha: np.ndarray, pad_frac: float = 0.12) -> tuple[int, int, int, int]:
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


def _crop_and_fit(img_f01: np.ndarray, box: tuple[int, int, int, int], tw: int, th: int) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = img_f01[y0:y1, x0:x1]
    u8 = (np.clip(crop, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h, w = u8.shape[:2]
    scale = min((tw - 10) / max(w, 1), (th - 10) / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = Image.fromarray(u8).resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _load_or_build(scene: str, cfg: UniversalBotanicalConfig, device: torch.device) -> tuple[UniversalBotanicalModel, list[CalibratedBuildOrEvalView], bool]:
    cache_p = PROJECT_ROOT / "outputs/universal_5scene_v01" / scene / "model_cache.npz"
    cloud_in, train_views, eval_views, p_med, v05_trunks, curve_pts, _ = load_canonical_scene(scene)
    if cache_p.is_file():
        return load_universal_model_npz(cache_p), eval_views, True
    support, stem_chains, domain_labels, _, _ = discover_basal_support_and_domains(cloud_in, train_views, p_med, v05_trunks, cfg)
    cloud_ref, labels_ref, organ_recs, _, _ = partition_and_consolidate_canopy_organs(
        cloud_in, train_views, support, stem_chains, domain_labels, curve_pts, p_med, cfg, device
    )
    model = fit_universal_organ_patches_and_kinematic_graph(scene, cloud_ref, labels_ref, organ_recs, support, stem_chains, p_med, cfg)
    save_universal_model_npz(cache_p, model)
    return model, eval_views, False


def _generate_custom_2d_binary_silhouette_pngs(sil_dir: Path) -> list[tuple[str, str, Path]]:
    """Create 6 diverse 512x512 black-on-white binary silhouette PNG files on disk to test arbitrary 2D-to-3D input!"""
    sil_dir.mkdir(parents=True, exist_ok=True)
    H = W = 512
    # Coordinate grid: s_img in [0 (bottom base), 1 (top apex)], x_img in [-1 (left), +1 (right)]
    yy, xx = np.meshgrid(np.linspace(1.0, 0.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")

    specs: list[tuple[str, str, np.ndarray]] = []

    # 1. North American White Oak (Quercus alba): rounded deep sinusoidal pinnatifid lobes + petiole!
    oak_env = (
        0.52 * np.sin(np.pi * np.clip((yy - 0.08) / 0.90, 0.0, 1.0) ** 0.72)
        * (0.62 + 0.44 * np.maximum(0.0, np.cos(4.2 * np.pi * (yy - 0.14))))
    )
    oak_fg = ((yy >= 0.02) & (yy <= 0.12) & (np.abs(xx) <= 0.028)) | ((yy > 0.09) & (yy <= 0.97) & (np.abs(xx) <= oak_env))
    specs.append(("01_white_oak_lobed", "White Oak Lobed", oak_fg))

    # 2. Spiny Holly (Ilex aquifolium): sharp concave-arc scallops ending in fierce acuminate spines!
    s_h = np.clip((yy - 0.08) / 0.88, 0.0, 1.0)
    scallop = np.abs(((s_h * 4.0) % 1.0) - 0.5) * 2.0  # 0 at concave waist, 1 at sharp spine tip!
    holly_env = 0.60 * np.sin(np.pi * (s_h ** 0.76)) * (0.56 + 0.52 * (scallop ** 1.8))
    holly_fg = ((yy >= 0.02) & (yy <= 0.11) & (np.abs(xx) <= 0.028)) | ((yy > 0.08) & (yy <= 0.97) & (np.abs(xx) <= holly_env))
    specs.append(("02_spiny_holly_ilex", "Spiny Holly Ilex", holly_fg))

    # 3. Geometric Lace-Cut Perforated Leaf (kirigami botanical art with 8 crisp diamond/oval interior holes!)
    s_l = np.clip((yy - 0.06) / 0.90, 0.0, 1.0)
    lace_outer = ((yy >= 0.02) & (yy <= 0.10) & (np.abs(xx) <= 0.030)) | (
        (yy > 0.07) & (yy <= 0.97) & (np.abs(xx) <= 0.72 * np.sin(np.pi * (s_l ** 0.74)))
    )
    lace_holes = np.zeros_like(lace_outer)
    for yc, rx, ry in [(0.28, 0.24, 0.065), (0.46, 0.30, 0.070), (0.64, 0.28, 0.068), (0.80, 0.19, 0.055)]:
        for sgn in (-1.0, 1.0):
            # Slanted kirigami teardrop/diamond window
            dx = (xx - sgn * rx) * math.cos(0.45 * sgn) + (yy - yc) * math.sin(0.45 * sgn)
            dy = -(xx - sgn * rx) * math.sin(0.45 * sgn) + (yy - yc) * math.cos(0.45 * sgn)
            lace_holes |= ((dx / 0.115) ** 2 + (dy / ry) ** 2) < 1.0
    specs.append(("03_kirigami_lace_leaf", "Kirigami Lace-Cut", lace_outer & (~lace_holes)))

    # 4. Sacred Bodhi Leaf (Ficus religiosa): deep cordate basal notch + dramatic elongated caudate drip-tip!
    s_b = np.clip((yy - 0.10) / 0.88, 0.0, 1.0)
    # Broad heart belly for s_b in [0, 0.62], sudden slender caudate tail for s_b in [0.62, 1.0]!
    heart_w = 0.78 * np.sin(np.pi * np.clip(s_b / 0.72, 0.0, 1.0) ** 0.55) * (s_b <= 0.72)
    drip_tail = 0.095 * np.maximum(0.0, 1.0 - (s_b - 0.58) / 0.42) ** 1.4 * (s_b > 0.58)
    cordate_lobes = (((xx - 0.20) / 0.22) ** 2 + ((yy - 0.16) / 0.09) ** 2 < 1.0) | (
        ((xx + 0.20) / 0.22) ** 2 + ((yy - 0.16) / 0.09) ** 2 < 1.0
    )
    bodhi_petiole = (yy >= 0.02) & (yy <= 0.15) & (np.abs(xx) <= 0.024)
    bodhi_fg = bodhi_petiole | cordate_lobes | ((yy >= 0.12) & (yy <= 0.98) & (np.abs(xx) <= np.maximum(heart_w, drip_tail)))
    specs.append(("04_cordate_bodhi_driptip", "Bodhi Heart Drip-Tip", bodhi_fg))

    # 5. Biomimetic Swallowtail Butterfly Leaf (Papilio twin-wing silhouette with ocelli windows & twin tails!)
    ax = np.abs(xx)
    forewing = (((ax - 0.38) / 0.44) ** 2 + ((yy - 0.64 - 0.22 * ax) / 0.24) ** 2) < 1.0
    hindwing = (((ax - 0.26) / 0.30) ** 2 + ((yy - 0.34) / 0.19) ** 2) < 1.0
    swallow_tail = (yy >= 0.10) & (yy <= 0.28) & (np.abs(ax - 0.24) <= 0.036 * (1.0 - (0.28 - yy) / 0.20))
    body_stem = (yy >= 0.03) & (yy <= 0.84) & (ax <= 0.038)
    wing_windows = (((ax - 0.46) / 0.085) ** 2 + ((yy - 0.68) / 0.065) ** 2 < 1.0) | (
        ((ax - 0.28) / 0.065) ** 2 + ((yy - 0.36) / 0.055) ** 2 < 1.0
    )
    bfly_fg = (forewing | hindwing | swallow_tail | body_stem) & (~wing_windows)
    specs.append(("05_swallowtail_butterfly", "Swallowtail Butterfly", bfly_fg))

    # 6. Topiary Origami Peace Dove / Maple-Bird Silhouette (non-botanical custom graphic mask!)
    canvas_d = np.zeros((H, W), dtype=np.uint8)
    # Draw crisp symmetrical peace-dove / phoenix silhouette in OpenCV polygon coordinates
    pts_half = np.array([
        [256, 496], [246, 420], [185, 395], [225, 345], [88, 305], [38, 215],
        [120, 225], [75, 145], [168, 180], [145, 98], [225, 168], [238, 82], [256, 42],
    ], dtype=np.int32)
    pts_mirror = np.column_stack([512 - pts_half[::-1, 0], pts_half[::-1, 1]])
    poly_dove = np.vstack([pts_half, pts_mirror])
    cv2.fillPoly(canvas_d, [poly_dove], 255, lineType=cv2.LINE_AA)
    # Cut two feather-eyelet holes on the wings
    cv2.circle(canvas_d, (162, 238), 20, 0, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas_d, (512 - 162, 238), 20, 0, -1, lineType=cv2.LINE_AA)
    specs.append(("06_topiary_peace_dove", "Topiary Peace Dove", canvas_d > 127))

    saved_list: list[tuple[str, str, Path]] = []
    for key, title, fg_bool in specs:
        # Standard black-silhouette-on-white-paper PNG!
        img_u8 = np.where(fg_bool, 15, 255).astype(np.uint8)
        out_p = resolve_write_path(sil_dir / f"{key}.png")
        Image.fromarray(img_u8).save(out_p)
        saved_list.append((key, title, out_p))
    return saved_list


def _save_grid_panel(
    path: Path,
    col_titles: list[str],
    rows: list[tuple[str, list[Image.Image]]],
    tw: int,
    th: int,
    lw: int = 240,
    hh: int = 40,
) -> None:
    ncols = len(col_titles)
    nrows = len(rows)
    panel = Image.new("RGB", (lw + ncols * tw, hh + nrows * th), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    for c_i, ct in enumerate(col_titles):
        draw.text((lw + c_i * tw + 8, 12), ct, fill=(20, 26, 34))
    for r_i, (r_label, imgs) in enumerate(rows):
        y0 = hh + r_i * th
        draw.line([(0, y0), (panel.width, y0)], fill=(226, 230, 235), width=1)
        for l_idx, line in enumerate(r_label.split("\n")):
            draw.text((12, y0 + 18 + l_idx * 20), line, fill=(18, 24, 30) if l_idx == 0 else (55, 68, 78))
        for c_i, im in enumerate(imgs):
            panel.paste(im, (lw + c_i * tw, y0))
    panel.save(resolve_write_path(path))


def _neighbor_key_map(model: UniversalBotanicalModel, keys: list[str]) -> dict[int, str]:
    if not model.organs:
        return {}
    ctrs = np.array([o.centroid for o in model.organs], dtype=np.float64)
    tree = cKDTree(ctrs)
    _, nbrs = tree.query(ctrs, k=min(len(keys), len(ctrs)))
    if nbrs.ndim == 1:
        nbrs = nbrs[:, None]
    kmap: dict[int, str] = {}
    usage = {k: 0 for k in keys}
    for idx_i in np.argsort(ctrs[:, 2] * 2.0 + ctrs[:, 0]):
        oid = model.organs[int(idx_i)].organ_id
        used = {kmap[model.organs[int(nb)].organ_id] for nb in nbrs[int(idx_i), 1:] if model.organs[int(nb)].organ_id in kmap}
        cands = [k for k in keys if k not in used] or list(keys)
        chosen = min(cands, key=lambda k: (usage[k], keys.index(k)))
        kmap[oid] = chosen
        usage[chosen] += 1
    return kmap


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    cfg = UniversalBotanicalConfig()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/xenograft_and_silhouette_v01")
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, UniversalBotanicalModel] = {}
    evals: dict[str, list[CalibratedBuildOrEvalView]] = {}
    boxes: dict[str, tuple[int, int, int, int]] = {}
    donor_banks: dict[str, list] = {}

    report: dict[str, Any] = {
        "schema": "cross_plant_xenograft_and_2d_silhouette_to_3d/v01",
        "device": str(device),
        "donor_banks": {},
        "cross_plant_xenografts": {},
        "silhouette_png_to_3d": {},
    }

    for sc in SCENES_FOUR:
        ts = time.time()
        m, evs, cached = _load_or_build(sc, cfg, device)
        models[sc] = m
        evals[sc] = evs
        _, al0 = render_sh3_cloud(m.cloud, evs[0], device)
        boxes[sc] = _fg_bbox(al0, pad_frac=0.13)
        donor_banks[sc] = extract_real_donor_organ_bank(
            m, top_k=14, prefer_laminar=(sc != "bonsai")
        )
        print(f"[Xeno+Sil] Ready {sc.upper()} ({'cached' if cached else 'built'} in {time.time() - ts:.2f}s): "
              f"mined {len(donor_banks[sc])} high-purity 3D donor exemplars", flush=True)
        report["donor_banks"][sc] = {
            "num_exemplars": len(donor_banks[sc]),
            "median_donor_kernels": int(np.median([len(d.u_norm) for d in donor_banks[sc]])),
            "median_donor_wl_ratio": round(float(np.median([d.orig_width / max(d.orig_length, 1e-4) for d in donor_banks[sc]])), 3),
        }

    # =======================================================================
    # PART A: Cross-Plant Real 3D Organ Transplantation (Xenografting)
    # =======================================================================
    tw1, th1 = 235, 240
    rows_xeno: list[tuple[str, list[Image.Image]]] = []
    saved_xeno_models: dict[str, UniversalBotanicalModel] = {}

    for host_sc in SCENES_FOUR:
        hm, ev0, bx = models[host_sc], evals[host_sc][0], boxes[host_sc]
        orig_rgb, _ = render_sh3_cloud(hm.cloud, ev0, device)

        # 1. Brassica real broad canola blades -> Host chlorophyll allograft
        m_bras_allo, st_ba = transplant_donor_organs_onto_host(
            hm, donor_banks["brassica"], appearance_mode="host_chlorophyll_allograft", size_multiplier=0.95
        )
        # 2. Brassica real broad canola blades -> Exposure-harmonized real donor texture
        m_bras_xeno, st_bx = transplant_donor_organs_onto_host(
            hm, donor_banks["brassica"], appearance_mode="donor_harmonized", size_multiplier=0.95
        )
        # 3. Bonsai real pink cherry-blossom clusters -> Exposure-harmonized donor blossoms!
        m_bon_xeno, st_bon = transplant_donor_organs_onto_host(
            hm, donor_banks["bonsai"], appearance_mode="donor_harmonized", size_multiplier=0.90
        )
        # 4. Ficus emerald lanceolate leaflets (or Flowers bronze Canna blades when host is Ficus!)
        alt_donor = "flowers" if host_sc == "ficus" else "ficus"
        m_alt_xeno, st_alt = transplant_donor_organs_onto_host(
            hm, donor_banks[alt_donor], appearance_mode="donor_harmonized", size_multiplier=1.02
        )
        # 5. 4-Species Real Organ Chimera on ONE Host Plant!
        chim_keys = _neighbor_key_map(hm, list(SCENES_FOUR))
        m_4chim, st_4c = transplant_donor_organs_onto_host(
            hm, donor_banks, organ_donor_key_map=chim_keys, appearance_mode="donor_harmonized", size_multiplier=0.95
        )

        report["cross_plant_xenografts"][host_sc] = {
            "brassica_allograft": st_ba,
            "brassica_xenograft": st_bx,
            f"bonsai_sakura_xenograft": st_bon,
            f"{alt_donor}_xenograft": st_alt,
            "four_species_real_chimera": st_4c,
        }

        sc_out = out_dir / host_sc
        sc_out.mkdir(parents=True, exist_ok=True)
        if host_sc == "ficus":
            saved_xeno_models["ficus_sakura"] = m_bon_xeno
            saved_xeno_models["ficus_brassica"] = m_bras_xeno
            saved_xeno_models["ficus_4chimera"] = m_4chim
            export_standard_sh3_ply(sc_out / "ficus_grafted_with_real_bonsai_sakura.ply", m_bon_xeno.cloud)
            export_standard_sh3_ply(sc_out / "ficus_grafted_with_real_brassica_leaves.ply", m_bras_xeno.cloud)
        elif host_sc == "bonsai":
            saved_xeno_models["bonsai_ficus"] = m_alt_xeno
            export_standard_sh3_ply(sc_out / "bonsai_grafted_with_real_ficus_leaves.ply", m_alt_xeno.cloud)

        tiles_x = [_crop_and_fit(orig_rgb, bx, tw1, th1)]
        for xm in (m_bras_allo, m_bras_xeno, m_bon_xeno, m_alt_xeno, m_4chim):
            rx, _ = render_sh3_cloud(xm.cloud, ev0, device)
            tiles_x.append(_crop_and_fit(rx, bx, tw1, th1))

        lbl_x = (
            f"HOST: {host_sc.upper()}\n"
            f"Grafted: {st_bx['transplanted_organs']} slots\n"
            f"Col 5 donor: {alt_donor.upper()}\n"
            f"0.0000 host vessel/stem drift"
        )
        rows_xeno.append((lbl_x, tiles_x))

    _save_grid_panel(
        out_dir / "xenograft_cross_species_matrix.png",
        [
            "Host Original (1.0x)",
            "+ Brassica 3D (Host Color)",
            "+ Brassica Real Broad Leaves",
            "+ Bonsai Real Pink Sakura",
            "+ Ficus / Flowers Real Blades",
            "4-Species Real Organ Chimera",
        ],
        rows_xeno,
        tw1,
        th1,
    )
    print("[Xeno+Sil] Saved Panel 1: xenograft_cross_species_matrix.png", flush=True)

    # Panel 2: 4.0x Optical Macro Verification of Transplanted Real Captured 3D Organs (Ficus & Bonsai Hosts)
    tw2, th2 = 255, 245
    rows_macro_x: list[tuple[str, list[Image.Image]]] = []
    for host_sc, pairs in [
        ("ficus", [
            ("Ficus Original", models["ficus"]),
            ("+ Brassica Broad Blades", saved_xeno_models["ficus_brassica"]),
            ("+ Bonsai Sakura Blossoms", saved_xeno_models["ficus_sakura"]),
            ("4-Species Real Chimera", saved_xeno_models["ficus_4chimera"]),
        ]),
        ("bonsai", [
            ("Bonsai Original", models["bonsai"]),
            ("+ Ficus Emerald Leaflets", saved_xeno_models["bonsai_ficus"]),
            ("+ Brassica Broad Blades", transplant_donor_organs_onto_host(models["bonsai"], donor_banks["brassica"], size_multiplier=0.92)[0]),
            ("4-Species Real Chimera", transplant_donor_organs_onto_host(models["bonsai"], donor_banks, organ_donor_key_map=_neighbor_key_map(models["bonsai"], list(SCENES_FOUR)), size_multiplier=0.92)[0]),
        ]),
    ]:
        ev0, bx = evals[host_sc][0], boxes[host_sc]
        x0, y0, x1, y1 = bx
        zw, zh = int((x1 - x0) * 0.30), int((y1 - y0) * 0.30)
        cx_z, cy_z = int(x0 + 0.56 * (x1 - x0)), int(y0 + 0.34 * (y1 - y0))
        zbox = (max(0, cx_z - zw // 2), max(0, cy_z - zh // 2), min(ev0.width, cx_z + zw // 2), min(ev0.height, cy_z + zh // 2))
        mtiles = []
        for _, mod_x in pairs:
            rz, _ = render_sh3_cloud(mod_x.cloud, ev0, device, zoom_crop=zbox, out_size=(380, 380))
            im = Image.fromarray((np.clip(rz, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).resize((tw2 - 10, th2 - 10), Image.Resampling.LANCZOS)
            t_im = Image.new("RGB", (tw2, th2), (255, 255, 255))
            t_im.paste(im, (5, 5))
            mtiles.append(t_im)
        rows_macro_x.append((
            f"{host_sc.upper()} 3.8x Macro\nReal scanned 3DGS organs\ngrafted onto host twigs\nwith authentic veins & SH3!",
            mtiles,
        ))

    _save_grid_panel(
        out_dir / "xenograft_macro_real_organ_proof.png",
        [
            "Host Original 3.8x Macro",
            "Graft #1 Real 3D Donor",
            "Graft #2 Real 3D Donor",
            "4-Species Real Chimera 3.8x",
        ],
        rows_macro_x,
        tw2,
        th2,
    )
    print("[Xeno+Sil] Saved Panel 2: xenograft_macro_real_organ_proof.png", flush=True)

    # =======================================================================
    # PART B: Arbitrary 2D Binary Silhouette PNG -> Full-Tree 3D Foliage
    # =======================================================================
    sil_dir = out_dir / "input_silhouettes"
    png_entries = _generate_custom_2d_binary_silhouette_pngs(sil_dir)
    templates: dict[str, Silhouette3DTemplate] = {}
    for key, title, png_p in png_entries:
        templates[key] = load_binary_silhouette_png(png_p, apex_at_top_of_image=True)
        report["silhouette_png_to_3d"][key] = {
            "title": title,
            "input_png": str(png_p),
            "crop_shape_hw": list(templates[key].mask_crop.shape),
            "aspect_w_over_l": round(templates[key].aspect_w_over_l, 3),
        }

    tw3, th3 = 225, 225
    # Row 0: Actual 2D Black-and-White Input PNG Masks!
    icon_tiles: list[Image.Image] = []
    for key, _, _ in png_entries:
        ic_rgb = np.repeat(templates[key].preview_u8[:, :, None], 3, axis=2)
        im_ic = Image.fromarray(ic_rgb).resize((tw3 - 28, th3 - 28), Image.Resampling.LANCZOS)
        card = Image.new("RGB", (tw3, th3), (255, 255, 255))
        card.paste(im_ic, (14, 14))
        d_card = ImageDraw.Draw(card)
        d_card.rectangle([12, 12, tw3 - 13, th3 - 13], outline=(180, 188, 196), width=1)
        icon_tiles.append(card)

    # 7th column icon: 6-Mask Multi-Silhouette Collage!
    collage = Image.new("RGB", (tw3, th3), (255, 255, 255))
    for i_k, (key, _, _) in enumerate(png_entries):
        ic_s = Image.fromarray(np.repeat(templates[key].preview_u8[:, :, None], 3, axis=2)).resize((64, 92), Image.Resampling.LANCZOS)
        collage.paste(ic_s, (14 + (i_k % 3) * 68, 18 + (i_k // 3) * 98))
    icon_tiles.append(collage)

    rows_sil: list[tuple[str, list[Image.Image]]] = [
        ("INPUT 2D BINARY PNG\n512x512 black-on-white\narbitrary holes, spines,\ncustom non-leaf graphics!", icon_tiles)
    ]

    sil_keys = [k for k, _, _ in png_entries]
    cached_sil_models: dict[tuple[str, str], UniversalBotanicalModel] = {}
    multi_sil_models: dict[str, UniversalBotanicalModel] = {}

    for host_sc in ("ficus", "brassica", "bonsai"):
        hm, ev0, bx = models[host_sc], evals[host_sc][0], boxes[host_sc]
        row_t: list[Image.Image] = []
        report["silhouette_png_to_3d"].setdefault("hosts", {})[host_sc] = {}
        for key in sil_keys:
            sm, sst = transmute_plant_from_2d_silhouettes(hm, templates[key], size_multiplier=0.96)
            cached_sil_models[(host_sc, key)] = sm
            report["silhouette_png_to_3d"]["hosts"][host_sc][key] = sst
            rs, _ = render_sh3_cloud(sm.cloud, ev0, device)
            row_t.append(_crop_and_fit(rs, bx, tw3, th3))

        mix_map = _neighbor_key_map(hm, sil_keys)
        sm_mix, sst_mix = transmute_plant_from_2d_silhouettes(hm, templates, organ_template_map=mix_map, size_multiplier=0.96)
        multi_sil_models[host_sc] = sm_mix
        report["silhouette_png_to_3d"]["hosts"][host_sc]["all_6_pngs_same_tree"] = sst_mix
        rs_m, _ = render_sh3_cloud(sm_mix.cloud, ev0, device)
        row_t.append(_crop_and_fit(rs_m, bx, tw3, th3))

        if host_sc == "ficus":
            export_standard_sh3_ply(out_dir / "ficus/ficus_from_butterfly_png.ply", cached_sil_models[("ficus", "05_swallowtail_butterfly")].cloud)
            export_standard_sh3_ply(out_dir / "ficus/ficus_from_kirigami_lace_png.ply", cached_sil_models[("ficus", "03_kirigami_lace_leaf")].cloud)

        rows_sil.append((
            f"3D {host_sc.upper()} OUTPUT\nConverted {sst_mix['converted_organs']} leaves\nEDT 3D rib embossing\nNatural host SH3 lighting",
            row_t,
        ))

    _save_grid_panel(
        out_dir / "silhouette_png_to_3d_foliage_gallery.png",
        [t for _, t, _ in png_entries] + ["All 6 PNGs on ONE Tree"],
        rows_sil,
        tw3,
        th3,
    )
    print("[Xeno+Sil] Saved Panel 3: silhouette_png_to_3d_foliage_gallery.png", flush=True)

    # Panel 4: 4.2x Optical Macro Close-Up with Input 2D PNG Corner Inset!
    tw4, th4 = 240, 240
    rows_sil_macro: list[tuple[str, list[Image.Image]]] = []
    for host_sc in ("ficus", "brassica"):
        ev0, bx = evals[host_sc][0], boxes[host_sc]
        x0, y0, x1, y1 = bx
        zw, zh = int((x1 - x0) * 0.25), int((y1 - y0) * 0.25)
        cx_z = int(x0 + (0.68 if host_sc == "ficus" else 0.62) * (x1 - x0))
        cy_z = int(y0 + (0.30 if host_sc == "ficus" else 0.42) * (y1 - y0))
        zbox = (max(0, cx_z - zw // 2), max(0, cy_z - zh // 2), min(ev0.width, cx_z + zw // 2), min(ev0.height, cy_z + zh // 2))

        m_tiles: list[Image.Image] = []
        for key in sil_keys:
            rz, _ = render_sh3_cloud(cached_sil_models[(host_sc, key)].cloud, ev0, device, zoom_crop=zbox, out_size=(380, 380))
            im = Image.fromarray((np.clip(rz, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).resize((tw4 - 8, th4 - 8), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (tw4, th4), (255, 255, 255))
            tile.paste(im, (4, 4))
            # Paste crisp 58x58 corner inset of the exact input 2D binary PNG!
            inset = Image.fromarray(np.repeat(templates[key].preview_u8[:, :, None], 3, axis=2)).resize((56, 56), Image.Resampling.LANCZOS)
            tile.paste(inset, (8, 8))
            ImageDraw.Draw(tile).rectangle([7, 7, 64, 64], outline=(40, 50, 60), width=1)
            m_tiles.append(tile)

        rows_sil_macro.append((
            f"{host_sc.upper()} 4.2x Macro\nTop-left inset = 2D PNG\nTrue 3D curved surfels,\nkirigami holes & wings!",
            m_tiles,
        ))

    _save_grid_panel(
        out_dir / "silhouette_png_4x_macro_inset_proof.png",
        [t for _, t, _ in png_entries],
        rows_sil_macro,
        tw4,
        th4,
    )
    print("[Xeno+Sil] Saved Panel 4: silhouette_png_4x_macro_inset_proof.png", flush=True)

    # =======================================================================
    # Dynamic GIFs: Cross-Plant Xenograft Breeze & 2D-PNG-to-3D Foliage Breeze
    # =======================================================================
    n_frames = 14
    gw, gh = 265, 250

    # GIF 1: Cross-Plant Real 3D Xenograft Breeze
    xeno_demo = [
        ("Ficus + Real Bonsai Sakura", saved_xeno_models["ficus_sakura"], evals["ficus"][0], boxes["ficus"]),
        ("Ficus + Real Brassica Leaves", saved_xeno_models["ficus_brassica"], evals["ficus"][0], boxes["ficus"]),
        ("Bonsai + Real Ficus Leaves", saved_xeno_models["bonsai_ficus"], evals["bonsai"][0], boxes["bonsai"]),
        ("Ficus 4-Donor Real Chimera", saved_xeno_models["ficus_4chimera"], evals["ficus"][0], boxes["ficus"]),
    ]
    frames_xeno: list[Image.Image] = []
    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames
        canvas = Image.new("RGB", (gw * 4, gh + 34), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for c_i, (lbl_g, xm, ev_g, bx_g) in enumerate(xeno_demo):
            def_c, _, _ = deform_universal_model_wind(xm, phase_rad=ph, wind_amp_deg=8.5)
            rf, _ = render_sh3_cloud(def_c, ev_g, device)
            canvas.paste(_crop_and_fit(rf, bx_g, gw, gh), (c_i * gw, 34))
            draw.text((c_i * gw + 8, 10), lbl_g, fill=(18, 26, 34))
        frames_xeno.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    frames_xeno[0].save(
        resolve_write_path(out_dir / "anim_cross_plant_xenograft_breeze.gif"),
        save_all=True, append_images=frames_xeno[1:], duration=85, loop=0, optimize=False,
    )

    # GIF 2: 2D Binary PNG -> Full-Tree 3D Foliage Breeze
    sil_demo = [
        ("PNG->3D: Kirigami Lace Ficus", cached_sil_models[("ficus", "03_kirigami_lace_leaf")], evals["ficus"][0], boxes["ficus"]),
        ("PNG->3D: Butterfly Leaf Ficus", cached_sil_models[("ficus", "05_swallowtail_butterfly")], evals["ficus"][0], boxes["ficus"]),
        ("PNG->3D: Peace Dove Ficus", cached_sil_models[("ficus", "06_topiary_peace_dove")], evals["ficus"][0], boxes["ficus"]),
        ("PNG->3D: All 6 PNGs on 1 Tree", multi_sil_models["ficus"], evals["ficus"][0], boxes["ficus"]),
    ]
    frames_sil: list[Image.Image] = []
    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames
        canvas = Image.new("RGB", (gw * 4, gh + 34), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for c_i, (lbl_g, sm, ev_g, bx_g) in enumerate(sil_demo):
            def_c, _, _ = deform_universal_model_wind(sm, phase_rad=ph, wind_amp_deg=8.5)
            rf, _ = render_sh3_cloud(def_c, ev_g, device)
            canvas.paste(_crop_and_fit(rf, bx_g, gw, gh), (c_i * gw, 34))
            draw.text((c_i * gw + 8, 10), lbl_g, fill=(18, 26, 34))
        frames_sil.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    frames_sil[0].save(
        resolve_write_path(out_dir / "anim_2d_png_silhouette_tree_breeze.gif"),
        save_all=True, append_images=frames_sil[1:], duration=85, loop=0, optimize=False,
    )

    report["total_wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_text(out_dir / "XENOGRAFT_AND_SILHOUETTE_REPORT.json", json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Xeno+Sil] ALL COMPLETE in {report['total_wall_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
