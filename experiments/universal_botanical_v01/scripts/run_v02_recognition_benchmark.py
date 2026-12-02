#!/usr/bin/env python3
"""Run v02 Recognition Refiner across all 5 canonical plant scenes, benchmark vs v01, and save v02 caches for the Web Editor."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_universal_5scene_benchmark import _evaluate_brassica_spot_check
from universal_botanical.adaptive_lamina_and_graph import (
    eval_clamped_bspline,
    render_sh3_cloud,
    render_universal_spline_hybrid,
)
from universal_botanical.recognition_refiner import (
    LINE_ROLE_INTERNAL_VEIN,
    LINE_ROLE_OCCLUDING_RIM,
    LINE_ROLE_STEM_AXIS,
    RefinedBotanicalRecognition,
    refine_universal_recognition_v02,
    save_refined_recognition_v02,
)
from universal_botanical.schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    CalibratedBuildOrEvalView,
    UniversalBotanicalModel,
    atomic_write_text,
    load_canonical_scene,
    load_universal_model_npz,
    resolve_write_path,
)

CANONICAL_SCENES = ("ficus", "brassica", "bonsai", "garden", "flowers")


def _select_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    torch.cuda.set_device(dev)
    return dev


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


def _crop_and_fit(img_u8: np.ndarray, box: tuple[int, int, int, int], tw: int, th: int) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = img_u8[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    scale = min((tw - 8) / max(w, 1), (th - 8) / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _render_organ_id_image(model: UniversalBotanicalModel, view: CalibratedBuildOrEvalView, device: torch.device) -> np.ndarray:
    lbl = model.kernel_labels
    n = len(lbl)
    col = np.zeros((n, 3), dtype=np.float32)
    col[lbl == LABEL_STATIC_STAND_OR_TABLE] = [0.22, 0.24, 0.27]
    col[lbl == LABEL_BASAL_SUPPORT] = [0.34, 0.42, 0.52]
    col[lbl == LABEL_STEM_SKELETON] = [0.76, 0.44, 0.16]

    pos_m = lbl >= 0
    if np.any(pos_m):
        oids = lbl[pos_m]
        # Golden-ratio hue dispersion so adjacent IDs have vividly distinct colors
        hues = ((oids * 0.61803398875) % 1.0) * 180.0
        sats = 175.0 + ((oids * 37) % 65)
        vals = 195.0 + ((oids * 53) % 50)
        hsv = np.stack([hues, sats, vals], axis=-1).astype(np.uint8).reshape(-1, 1, 3)
        rgb_pos = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).reshape(-1, 3).astype(np.float32) / 255.0
        col[pos_m] = rgb_pos

    rgb_f, _ = render_sh3_cloud(model.cloud, view, device, override_rgb=col)
    return (np.clip(rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _render_line_roles_and_qa_overlay(
    base_rgb: np.ndarray,
    rec: RefinedBotanicalRecognition,
    view: CalibratedBuildOrEvalView,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (line_role_overlay_u8, confidence_qa_overlay_u8)."""
    faded = np.ascontiguousarray((np.clip(0.45 * base_rgb + 0.55, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    qa_img = np.ascontiguousarray((np.clip(0.50 * base_rgb + 0.50, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    h, w = view.height, view.width

    # 1. Line-role points (Occluding Rim = emerald, Internal Vein = cyan-blue, Stem Axis = warm orange)
    if len(rec.curve_pts) > 0:
        Xc = rec.curve_pts.astype(np.float64) @ R.T + t[None, :]
        zc = Xc[:, 2]
        u = np.rint(view.fx * Xc[:, 0] / np.maximum(zc, 0.05) + view.cx).astype(np.int32)
        v = np.rint(view.fy * Xc[:, 1] / np.maximum(zc, 0.05) + view.cy).astype(np.int32)
        inb = (zc > 0.15) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        for idx in np.flatnonzero(inb).tolist():
            ui, vi, zi = int(u[idx]), int(v[idx]), float(zc[idx])
            if zi > float(view.front_depth[vi, ui]) + 4.0 * rec.model.p_med:
                continue
            rl = int(rec.curve_roles[idx])
            if rl == LINE_ROLE_OCCLUDING_RIM:
                cv2.circle(faded, (ui, vi), 1, (20, 175, 85), -1, cv2.LINE_AA)
            elif rl == LINE_ROLE_INTERNAL_VEIN:
                cv2.circle(faded, (ui, vi), 1, (20, 130, 235), -1, cv2.LINE_AA)
            elif rl == LINE_ROLE_STEM_AXIS:
                cv2.circle(faded, (ui, vi), 2, (240, 110, 20), -1, cv2.LINE_AA)

    # Overlay closed laminar splines + 3D midribs + stem chains on line-role canvas
    for ch in rec.model.stem_chains:
        ps, _ = eval_clamped_bspline(ch.ctrl_points, np.linspace(0.0, 1.0, 24))
        Xs = ps @ R.T + t[None, :]
        if np.all(Xs[:, 2] > 0.10):
            uvs = np.rint(np.column_stack([view.fx * Xs[:, 0] / Xs[:, 2] + view.cx, view.fy * Xs[:, 1] / Xs[:, 2] + view.cy])).astype(np.int32)
            cv2.polylines(faded, [uvs], False, (235, 95, 15), 2, cv2.LINE_AA)

    for org in rec.model.organs:
        qa = rec.organ_qa.get(org.organ_id)
        if org.organ_kind == "LAMINAR_BLADE":
            lp = org.eval_3d_boundary_loop(n_samples=44)
            Xl = lp @ R.T + t[None, :]
            if np.all(Xl[:, 2] > 0.10):
                uvl = np.rint(np.column_stack([view.fx * Xl[:, 0] / Xl[:, 2] + view.cx, view.fy * Xl[:, 1] / Xl[:, 2] + view.cy])).astype(np.int32)
                cv2.polylines(faded, [uvl], True, (18, 160, 75), 1, cv2.LINE_AA)
        if qa is not None and len(qa.midrib_3d) >= 2:
            Xm = qa.midrib_3d.astype(np.float64) @ R.T + t[None, :]
            if np.all(Xm[:, 2] > 0.10):
                uvm = np.rint(np.column_stack([view.fx * Xm[:, 0] / Xm[:, 2] + view.cx, view.fy * Xm[:, 1] / Xm[:, 2] + view.cy])).astype(np.int32)
                cv2.polylines(faded, [uvm], False, (30, 115, 235), 1, cv2.LINE_AA)

        # Draw confidence badge / contour on qa_img for flagged review candidates!
        if qa is not None and qa.flags:
            Xc_o = org.centroid @ R.T + t
            if Xc_o[2] > 0.12:
                uc = int(round(view.fx * Xc_o[0] / Xc_o[2] + view.cx))
                vc = int(round(view.fy * Xc_o[1] / Xc_o[2] + view.cy))
                if 0 <= uc < w and 0 <= vc < h:
                    c_fl = (235, 65, 45) if qa.confidence < 0.72 else (240, 155, 20)
                    cv2.circle(qa_img, (uc, vc), 6, c_fl, 2, cv2.LINE_AA)

    return faded, qa_img


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    out_root = resolve_write_path(PROJECT_ROOT / "outputs/universal_5scene_v02")
    out_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "schema": "universal_botanical_5scene_recognition_v02",
        "device": str(device),
        "zero_scene_hardcoding": True,
        "scenes": {},
    }

    tw, th = 250, 240
    lw, hh = 230, 40
    rows_vis: list[tuple[str, list[Image.Image]]] = []

    for sc in CANONICAL_SCENES:
        ts = time.time()
        _, tr_views, ev_views, _, _, v05_curves, _ = load_canonical_scene(sc)
        m_v01 = load_universal_model_npz(PROJECT_ROOT / "outputs/universal_5scene_v01" / sc / "model_cache.npz")

        rec_v02 = refine_universal_recognition_v02(m_v01, tr_views, v05_curves)
        save_refined_recognition_v02(out_root / sc, rec_v02)

        ev0 = ev_views[0]
        rgb_base, al_base = render_sh3_cloud(rec_v02.model.cloud, ev0, device)
        rgb_hyb, al_hyb = render_universal_spline_hybrid(rec_v02.model, ev0, device)
        iou_hyb = 100.0 * float(((al_hyb >= 0.5) & (ev0.alpha >= 0.5)).sum()) / max(int(((al_hyb >= 0.5) | (ev0.alpha >= 0.5)).sum()), 1)

        box = _fg_bbox(al_base)
        id_v01 = _render_organ_id_image(m_v01, ev0, device)
        id_v02 = _render_organ_id_image(rec_v02.model, ev0, device)
        line_ov, qa_ov = _render_line_roles_and_qa_overlay(rgb_hyb, rec_v02, ev0)

        sc_entry = dict(rec_v02.stats)
        sc_entry["heldout_ev0_hybrid_silhouette_iou_pct"] = round(iou_hyb, 2)
        sc_entry["elapsed_sec"] = round(time.time() - ts, 2)

        if sc == "brassica":
            spot_v02, _ = _evaluate_brassica_spot_check(rec_v02.model, ev_views, device)
            sc_entry["brassica_blade_spot_check_v02"] = spot_v02
            print(
                f"  [BRASSICA Blade Spot Check v02] "
                f"A={spot_v02['A']['largest_positive_label_area_share_pct']:.2f}% | "
                f"B={spot_v02['B']['largest_positive_label_area_share_pct']:.2f}% | "
                f"C={spot_v02['C']['largest_positive_label_area_share_pct']:.2f}%",
                flush=True,
            )

        summary["scenes"][sc] = sc_entry
        print(
            f"[v02 Ready] {sc.upper()}: organs {m_v01.organs.__len__()}->{len(rec_v02.model.organs)}, "
            f"stems {len(m_v01.stem_chains)}->{len(rec_v02.model.stem_chains)}, "
            f"review_queue={len(rec_v02.review_queue)} ({sc_entry['elapsed_sec']}s)",
            flush=True,
        )

        row_lbl = (
            f"{sc.upper()} (v02)\n"
            f"Organs: {len(m_v01.organs)} -> {len(rec_v02.model.organs)}\n"
            f"Stems: {len(m_v01.stem_chains)} -> {len(rec_v02.model.stem_chains)}\n"
            f"Conf: {rec_v02.stats['mean_organ_confidence']:.2f} | Queue: {len(rec_v02.review_queue)}"
        )
        rows_vis.append((
            row_lbl,
            [
                _crop_and_fit(id_v01, box, tw, th),
                _crop_and_fit(id_v02, box, tw, th),
                _crop_and_fit(line_ov, box, tw, th),
                _crop_and_fit(qa_ov, box, tw, th),
            ],
        ))

    col_titles = [
        "v01 Organ Partition IDs",
        "v02 Refined Organ & Stem IDs",
        "Dual-Role Line Assets (Rim/Vein/Stem)",
        "AI Review Flags (Editor Queue)",
    ]
    panel = Image.new("RGB", (lw + 4 * tw, hh + len(rows_vis) * th), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    for ci, ct in enumerate(col_titles):
        draw.text((lw + ci * tw + 8, 12), ct, fill=(18, 24, 32))
    for ri, (rlbl, ims) in enumerate(rows_vis):
        y0 = hh + ri * th
        draw.line([(0, y0), (panel.width, y0)], fill=(225, 230, 235), width=1)
        for li, ln in enumerate(rlbl.split("\n")):
            draw.text((12, y0 + 16 + li * 20), ln, fill=(18, 24, 32) if li == 0 else (58, 70, 82))
        for ci, im in enumerate(ims):
            panel.paste(im, (lw + ci * tw, y0))

    panel.save(resolve_write_path(out_root / "v01_vs_v02_recognition_and_line_roles.png"))
    summary["total_wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_text(out_root / "V02_RECOGNITION_BENCHMARK.json", json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[v02 Benchmark Complete] Total {summary['total_wall_seconds']}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
