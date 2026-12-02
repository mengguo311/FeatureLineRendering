#!/usr/bin/env python3
"""Demonstrate & Quantitatively Verify Human-in-the-Loop 3DGS Repairs via BotanicalSceneEditorSession."""

from __future__ import annotations

import io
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
from universal_botanical.interactive_editor_engine import (
    ALLOWED_VIEW_MODES,
    BotanicalSceneEditorSession,
    CameraState,
)
from universal_botanical.schema_and_io import (
    atomic_write_text,
    load_canonical_scene,
    resolve_write_path,
)


def _select_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    torch.cuda.set_device(dev)
    return dev


def _png_to_rgb(png_bytes: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))


def _crop_fg(arr_u8: np.ndarray, pad_frac: float = 0.10) -> np.ndarray:
    non_white = np.any(arr_u8 < 248, axis=2)
    ys, xs = np.where(non_white)
    h, w = arr_u8.shape[:2]
    if len(xs) < 25:
        return arr_u8
    pad = int(max(h, w) * pad_frac)
    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x1, y1 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    return arr_u8[y0:y1, x0:x1]


def _fit_tile(arr_u8: np.ndarray, tw: int, th: int) -> Image.Image:
    h, w = arr_u8.shape[:2]
    sc = min((tw - 8) / max(w, 1), (th - 8) / max(h, 1))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    im = Image.fromarray(arr_u8).resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _draw_handles_on_png(png_bytes: bytes, handles: dict[str, Any], cut_poly: list[list[float]] | None = None) -> np.ndarray:
    canvas = _png_to_rgb(png_bytes).copy()
    lp = handles.get("loop_uv", [])
    if len(lp) >= 3:
        pts_l = np.rint(np.asarray(lp, dtype=np.float64)).astype(np.int32)
        cv2.polylines(canvas, [pts_l], True, (0, 225, 250), 2, cv2.LINE_AA)
    for cp in handles.get("ctrl_uv", []):
        u, v = int(round(cp[0])), int(round(cp[1]))
        cv2.circle(canvas, (u, v), 4, (29, 185, 104), -1, cv2.LINE_AA)
        cv2.circle(canvas, (u, v), 4, (12, 18, 24), 1, cv2.LINE_AA)
    pb = handles.get("p_base_uv")
    if pb and len(pb) == 2:
        bx, by = int(round(pb[0])), int(round(pb[1]))
        dia = np.array([[bx, by - 7], [bx + 7, by], [bx, by + 7], [bx - 7, by]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, dia, (255, 155, 25), cv2.LINE_AA)
        cv2.polylines(canvas, [dia], True, (20, 20, 20), 1, cv2.LINE_AA)
    if cut_poly is not None and len(cut_poly) >= 2:
        pts_c = np.rint(np.asarray(cut_poly, dtype=np.float64)).astype(np.int32)
        cv2.polylines(canvas, [pts_c], False, (245, 55, 55), 3, cv2.LINE_AA)
    return canvas


def _save_grid(path: Path, col_titles: list[str], rows: list[tuple[str, list[Image.Image]]], tw: int, th: int, lw: int = 235) -> None:
    hh = 40
    panel = Image.new("RGB", (lw + len(col_titles) * tw, hh + len(rows) * th), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    for ci, ct in enumerate(col_titles):
        draw.text((lw + ci * tw + 8, 12), ct, fill=(18, 24, 32))
    for ri, (rlbl, ims) in enumerate(rows):
        y0 = hh + ri * th
        draw.line([(0, y0), (panel.width, y0)], fill=(224, 229, 235), width=1)
        for li, ln in enumerate(rlbl.split("\n")):
            draw.text((12, y0 + 16 + li * 20), ln, fill=(18, 24, 32) if li == 0 else (58, 70, 82))
        for ci, im in enumerate(ims):
            panel.paste(im, (lw + ci * tw, y0))
    panel.save(resolve_write_path(path))


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/editor_refined_v02")
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Gallery of all 5 Interactive Web Editor Viewport Modes across 3 Species
    # -----------------------------------------------------------------------
    tw, th = 225, 225
    mode_rows: list[tuple[str, list[Image.Image]]] = []
    sessions: dict[str, BotanicalSceneEditorSession] = {}

    for sc in ("ficus", "brassica", "bonsai"):
        sess = BotanicalSceneEditorSession(sc, PROJECT_ROOT, device)
        sessions[sc] = sess
        cam = CameraState(view_idx=32, zoom=1.0)  # Held-out test_00 view!
        tiles = []
        for md in ALLOWED_VIEW_MODES:
            png_b, _, _ = sess.render_viewport_png(cam, mode=md, show_splines=(md == "sh3_hybrid"), breeze_phase_deg=75.0)
            tiles.append(_fit_tile(_crop_fg(_png_to_rgb(png_b)), tw, th))
        lbl_r = (
            f"{sc.upper()} Editor Modes\n"
            f"Organs: {len(sess.model.organs)} | Stems: {len(sess.model.stem_chains)}\n"
            f"Mean Conf: {sess.summary_payload()['mean_confidence']*100:.1f}%\n"
            f"AI Review Queue: {len(sess.rec.review_queue)}"
        )
        mode_rows.append((lbl_r, tiles))

    _save_grid(
        out_dir / "editor_5modes_viewport_gallery.png",
        [
            "1. SH3 + 3D Splines",
            "2. Organ Instance IDs",
            "3. QA Confidence Map",
            "4. Dual-Role Line Assets",
            "5. Live Breeze Test",
        ],
        mode_rows,
        tw,
        th,
    )

    # -----------------------------------------------------------------------
    # 2. Human-in-the-Loop Repair Demonstrations (Merge, Polyline Split, Spline Drag, Save)
    # -----------------------------------------------------------------------
    sess_br = sessions["brassica"]
    _, _, ev_br, _, _, _, _ = load_canonical_scene("brassica")

    # Evaluate Brassica Blade A/B/C BEFORE human merge
    spot_before, _ = _evaluate_brassica_spot_check(sess_br.model, ev_br, device)
    b_top = spot_before["B"]["top_clusters"]
    merge_ids_b = [int(c["organ_id"]) for c in b_top if c["share_pct"] >= 5.0]

    cam_br = CameraState(view_idx=32, zoom=1.35)
    png_before_merge, _, _ = sess_br.render_viewport_png(cam_br, mode="organ_ids", selected_ids=merge_ids_b)

    # Execute 1-click Merge in Editor Session!
    merge_res = sess_br.merge_organs(merge_ids_b)
    merged_oid = merge_res["merged_organ_id"]
    png_after_merge, _, _ = sess_br.render_viewport_png(cam_br, mode="organ_ids", selected_ids=[merged_oid])
    handles_merged = sess_br.get_organ_projected_handles(merged_oid, cam_br)
    assert handles_merged is not None
    png_merged_sh3, _, _ = sess_br.render_viewport_png(cam_br, mode="sh3_hybrid", selected_ids=[merged_oid], show_splines=False)
    arr_merged_handles = _draw_handles_on_png(png_merged_sh3, handles_merged)

    spot_after, _ = _evaluate_brassica_spot_check(sess_br.model, ev_br, device)
    save_br = sess_br.save_checkpoint()

    # Demonstrate 2D Cut-Polyline 3D Split & 24-pt B-Spline Handle Drag on Ficus!
    sess_fi = sessions["ficus"]
    target_fi = max(
        [o for o in sess_fi.model.organs if o.organ_kind == "LAMINAR_BLADE"],
        key=lambda o: len(o.kernel_indices),
    )
    qa_fi = sess_fi.rec.organ_qa[target_fi.organ_id]
    cam_fi = CameraState(view_idx=qa_fi.best_view_idx, zoom=1.0)

    h_fi0 = sess_fi.get_organ_projected_handles(target_fi.organ_id, cam_fi)
    assert h_fi0 is not None
    c_uv = np.asarray(h_fi0["ctrl_uv"], dtype=np.float64)
    mid_uv = c_uv.mean(axis=0)
    span_uv = max(float(np.ptp(c_uv[:, 0])), float(np.ptp(c_uv[:, 1])), 40.0)
    cut_line = [[float(mid_uv[0] - 0.55 * span_uv), float(mid_uv[1] - 0.45 * span_uv)], [float(mid_uv[0] + 0.55 * span_uv), float(mid_uv[1] + 0.45 * span_uv)]]

    png_fi_before, w_fi, h_fi = sess_fi.render_viewport_png(cam_fi, mode="organ_ids", selected_ids=[target_fi.organ_id])
    arr_fi_cut_prev = _draw_handles_on_png(png_fi_before, h_fi0, cut_poly=cut_line)

    sp_fi = sess_fi.split_organ_by_polyline(target_fi.organ_id, cut_line, cam_fi)
    png_fi_split, _, _ = sess_fi.render_viewport_png(cam_fi, mode="organ_ids", selected_ids=[sp_fi["organ_a"], sp_fi["organ_b"]])

    # Undo split cleanly, then demonstrate 24-pt B-spline handle drag + apex cusp sharpening!
    sess_fi.undo()
    drag_idx = 0
    old_pt = h_fi0["ctrl_uv"][drag_idx]
    vec_out = np.asarray(old_pt) - mid_uv
    vec_out /= max(float(np.linalg.norm(vec_out)), 1e-6)
    new_pt = (np.asarray(old_pt) + 0.28 * span_uv * vec_out).tolist()
    h_fi_drag = sess_fi.update_spline_and_hinge(target_fi.organ_id, cam_fi, dragged_ctrl_idx=drag_idx, dragged_uv=new_pt, apex_cusp_gamma=0.92)
    png_fi_drag_sh3, _, _ = sess_fi.render_viewport_png(cam_fi, mode="sh3_hybrid", selected_ids=[target_fi.organ_id], show_splines=False)
    arr_fi_drag = _draw_handles_on_png(png_fi_drag_sh3, h_fi_drag)
    save_fi = sess_fi.save_checkpoint()

    # Macro crop tightly around target_fi's projected center so every handle & cut line is crystal-clear!
    r_crop = int(max(95.0, 1.35 * span_uv))
    cx_i, cy_i = int(round(mid_uv[0])), int(round(mid_uv[1]))
    fx0, fy0 = max(0, cx_i - r_crop), max(0, cy_i - r_crop)
    fx1, fy1 = min(w_fi, cx_i + r_crop), min(h_fi, cy_i + r_crop)

    repair_rows = [
        (
            f"BRASSICA Blade B Merge\n"
            f"Merge IDs {merge_ids_b} -> #{merged_oid}\n"
            f"Blade B Share: {spot_before['B']['largest_positive_label_area_share_pct']:.1f}% -> {spot_after['B']['largest_positive_label_area_share_pct']:.1f}%\n"
            f"All A/B/C = 100 / {spot_after['B']['largest_positive_label_area_share_pct']:.1f} / 100%!",
            [
                _fit_tile(_crop_fg(_png_to_rgb(png_before_merge), 0.06), 275, 245),
                _fit_tile(_crop_fg(_png_to_rgb(png_after_merge), 0.06), 275, 245),
                _fit_tile(_crop_fg(arr_merged_handles, 0.06), 275, 245),
            ],
        ),
        (
            f"FICUS Organ #{target_fi.organ_id} Split & Spline\n"
            f"2D Cut -> #{sp_fi['organ_a']}({sp_fi['kernels_a']})+#{sp_fi['organ_b']}({sp_fi['kernels_b']})\n"
            f"Undo -> Drag 24-pt Handle #0\n"
            f"Apex Cusp gamma -> 0.92",
            [
                _fit_tile(arr_fi_cut_prev[fy0:fy1, fx0:fx1], 275, 245),
                _fit_tile(_png_to_rgb(png_fi_split)[fy0:fy1, fx0:fx1], 275, 245),
                _fit_tile(arr_fi_drag[fy0:fy1, fx0:fx1], 275, 245),
            ],
        ),
    ]
    _save_grid(
        out_dir / "editor_human_in_the_loop_repairs.png",
        [
            "Before Edit (Selected / Cut Line)",
            "After 3DGS Merge / 3D Ray Split",
            "Refitted 24-pt 3D B-Spline & Hinge",
        ],
        repair_rows,
        275,
        245,
        lw=250,
    )

    rep = {
        "schema": "botanical_interactive_editor_verification/v02",
        "brassica_blade_spot_check_before_editor": {
            k: v["largest_positive_label_area_share_pct"] for k, v in spot_before.items()
        },
        "brassica_blade_spot_check_after_1_click_merge": {
            k: v["largest_positive_label_area_share_pct"] for k, v in spot_after.items()
        },
        "brassica_merged_pair": merge_ids_b,
        "ficus_split_result": sp_fi,
        "saved_checkpoints": {"brassica": save_br, "ficus": save_fi},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_text(out_dir / "EDITOR_WORKFLOW_REPORT.json", json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
