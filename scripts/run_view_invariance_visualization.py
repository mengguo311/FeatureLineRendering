#!/usr/bin/env python3
"""Quantitative & multi-view visual verification of View-Invariant vs. View-Dependent 3D line decoupling.

Evaluates all 10 graded 3D curve networks across two distinct held-out viewpoints (`View A` vs. `View B`)
using strictly frozen 3D networks & pure-3D RaDe-GS geometry buffers (zero target RGB/edge access):
  1. View-Invariant (`STATIC_FEATURE`): fixed 3D physical creases, ridges, albedo & static silhouettes.
  2. View-Dependent Type 1 (`HORIZON_CONTOUR`): grazing-angle-gated 3D curves (`|n . v| <= 1.25 * sigma`),
     turning ON near grazing rims and suppressed face-on.
  3. View-Dependent Type 2 (`POLYHEDRAL / FOOTPRINT DUAL G2->G1`): sharp 3D edges dynamically promoted
     from `[5] G2` into `[4] G1` for the active camera pose (`(N_1 . v)(N_2 . v) <= 0.04` or 2D outer footprint).
  4. View-Dependent Type 3 (`DYNAMIC_SMOOTH_HORIZON`): real-time pure-3D smooth-surface `n(x) . v = 0` &
     depth-jump silhouette contours extracted on-the-fly from `RaDeGeometryBuffer`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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

from scripts.run_canonical_shape_experiment import _load_scene_and_base_network
from scripts.run_cole_artist_taxonomy_experiment import load_saved_network
from vec_spline3d_universal.g1_boundary_optimizer import compute_view_dependent_g1_promotions
from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.render_eval import render_gaussian_bank
from vec_spline3d_universal.schema import CurveNetwork3D, resolve_safe_path

ALL_10_SCENES = (
    "scan24",
    "scan37",
    "scan40",
    "scan55",
    "scan63",
    "scan65",
    "ficus",
    "drums",
    "lego",
    "chair",
)

PLATE_SCENES = frozenset({"scan24", "scan37", "scan40", "scan63", "scan65", "ficus", "drums"})

# High-contrast perceptual palette (RGB uint8)
COL_STATIC_RGB = (44, 58, 86)       # Deep Slate Navy — View-Invariant STATIC_FEATURE
COL_HORIZON_RGB = (236, 136, 18)    # Vivid Amber Orange — View-Dependent HORIZON_CONTOUR (grazing-gated)
COL_DUAL_G2G1_RGB = (224, 30, 68)   # Vivid Crimson — View-Dependent Polyhedral/Footprint G2->G1 Dual Switch
COL_DYN_SURF_RGB = (0, 174, 214)    # Electric Cyan — View-Dependent Real-Time Smooth Surface Horizon


def _rgb_to_bgr(c: tuple[int, int, int]) -> tuple[int, int, int]:
    return (int(c[2]), int(c[1]), int(c[0]))


def _extract_view_decoupling_items(
    net: CurveNetwork3D,
    hr: SurfaceCoupledHorizonRenderer,
    view: MultiModalView,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract all visible 2D polylines partitioned into View-Invariant vs. 3 View-Dependent types."""
    geom_b = hr.render_geometry_buffer(view)
    p_med = max(float(hr.p_med), 1e-5)
    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    h_im, w_im = int(view.height), int(view.width)

    # 1) View-dependent polyhedral / outer-footprint G2 -> G1 dynamic promotions (pure 3D, zero RGB)
    promoted_g1_ids = compute_view_dependent_g1_promotions(net, view, geom_b=geom_b, hr=hr)

    # 2) Sample all static 3D curves & compute exact RaDe-GS solid-matter occlusion + |n . v|
    cids = sorted(net.curves.keys())
    pts_chunks: list[np.ndarray] = []
    nrm_chunks: list[np.ndarray] = []
    slices: list[tuple[int, int]] = []
    off = 0
    for cid in cids:
        c = net.curves[cid]
        arc_l = c.arc_length(num_samples=24)
        n_s = max(10, min(96, int(np.ceil(arc_l / max(0.75 * p_med, 1e-5)))))
        _, pts_c, _, _, nrm_c = c.evaluate_darboux_frame(num_samples=n_s)
        pts_chunks.append(pts_c)
        nrm_chunks.append(nrm_c)
        slices.append((off, off + len(pts_c)))
        off += len(pts_c)

    items: list[dict[str, Any]] = []
    stat_vis_ids: set[int] = set()
    hor_unocc_ids: set[int] = set()
    hor_active_ids: set[int] = set()
    hor_suppressed_faceon_ids: set[int] = set()
    dual_vis_ids: set[int] = set()

    if pts_chunks:
        all_pts = np.concatenate(pts_chunks, axis=0)
        all_nrms = np.concatenate(nrm_chunks, axis=0)
        occ_all, ndotv_all = hr.compute_point_occlusion_and_ndotv(all_pts, view, geom_b, normals=all_nrms)

        # Pure-3D smooth-dome interior ghost boundary DT (matching horizon_decoupling.py)
        b_dt_view = hr.compute_pure_geometry_boundary_dt(geom_b)

        for cid, (s0, s1) in zip(cids, slices):
            c = net.curves[cid]
            rib = c.ribbon
            pts_c = all_pts[s0:s1]
            xc = pts_c @ R.T + t[None, :]
            zc = xc[:, 2]
            u = view.fx * (xc[:, 0] / np.maximum(zc, 1e-4)) + view.cx
            v = view.fy * (xc[:, 1] / np.maximum(zc, 1e-4)) + view.cy
            in_f = (zc > 0.18) & (u >= 0.0) & (u < w_im) & (v >= 0.0) & (v < h_im)
            unocc_m = (~occ_all[s0:s1]) & in_f
            if int(unocc_m.sum()) < 2:
                continue

            is_hor = rib is not None and rib.view_mode == "HORIZON_CONTOUR"
            if is_hor:
                hor_unocc_ids.add(cid)
                g_sig = max(float(rib.grazing_sigma), 0.15)
                vis_m = unocc_m & (np.abs(ndotv_all[s0:s1]) <= 1.25 * g_sig)
                if int(vis_m.sum()) < 2:
                    hor_suppressed_faceon_ids.add(cid)
                    continue
                hor_active_ids.add(cid)
                kind = "HORIZON_GATED"
            else:
                vis_m = unocc_m
                # Apply the same smooth-dome interior ghost filter on smooth G1 curves
                if (
                    rib is not None
                    and rib.cole_grade == "G1_PRIMARY_CONTOUR"
                    and rib.cole_category in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR")
                    and rib.planar_dihedral_deg < 24.0
                    and rib.albedo_contrast < 0.12
                ):
                    ui = np.clip(np.rint(u).astype(np.int32), 0, w_im - 1)
                    vi = np.clip(np.rint(v).astype(np.int32), 0, h_im - 1)
                    ghost = (np.abs(ndotv_all[s0:s1]) > 0.22) & (b_dt_view[vi, ui] > 6.0)
                    vis_m = vis_m & (~ghost)
                    if int(vis_m.sum()) < 2:
                        continue

                if cid in promoted_g1_ids:
                    dual_vis_ids.add(cid)
                    kind = "POLYHEDRAL_DUAL_G2_TO_G1"
                else:
                    stat_vis_ids.add(cid)
                    kind = "STATIC_INVARIANT"

            idx_ok = np.flatnonzero(vis_m)
            splits = np.where(np.diff(idx_ok) > 1)[0] + 1
            for run in np.split(idx_ok, splits):
                if len(run) >= 2:
                    items.append(
                        {
                            "curve_id": cid,
                            "kind": kind,
                            "uv": np.column_stack([u[run], v[run]]),
                            "cole_grade": rib.cole_grade if rib is not None else "G2_STRUCTURAL_CREASE",
                        }
                    )

    # 3) Real-time pure-3D smooth-surface dynamic horizon contours (n(x) . v = 0 & depth jumps)
    gs_stat = net.to_line_gaussians(color_mode="ink")
    vis_stat = hr.filter_static_bank_for_view(gs_stat, view, geom_b)
    if "primitive_id" in vis_stat and len(vis_stat["primitive_id"]) > 0:
        non_groove_ids = [
            cid
            for cid, c in net.curves.items()
            if not (
                c.role == "CANONICAL_COAXIAL_ARC"
                and (c.ribbon is None or c.ribbon.cole_category != "EXTERIOR_SILHOUETTE")
            )
        ]
        keep_cov = np.isin(vis_stat["primitive_id"], non_groove_ids)
        vis_stat = {k: v[keep_cov] for k, v in vis_stat.items() if len(v) == len(keep_cov)}
    im_stat = render_gaussian_bank(vis_stat, view, device=device, bg_val=1.0)
    cov_mask = np.min(im_stat, axis=2) < 0.86
    _, dyn_prims = hr.extract_dynamic_horizon_gaussians(view, geom_b, cov_mask, color_mode="ink")

    n_dyn_strokes = 0
    for dp in dyn_prims:
        _, pts_d, _, _ = dp.evaluate(num_samples=max(12, min(64, len(dp.control_points) * 3)))
        xc = pts_d @ R.T + t[None, :]
        zc = xc[:, 2]
        ok = zc > 0.18
        if int(ok.sum()) < 2:
            continue
        u = view.fx * (xc[ok, 0] / zc[ok]) + view.cx
        v = view.fy * (xc[ok, 1] / zc[ok]) + view.cy
        items.append(
            {
                "curve_id": int(dp.curve_id),
                "kind": "DYNAMIC_SMOOTH_HORIZON",
                "uv": np.column_stack([u, v]),
                "cole_grade": "G1_PRIMARY_CONTOUR",
            }
        )
        n_dyn_strokes += 1

    stats = {
        "view_name": view.view_name,
        "static_visible_ids": sorted(stat_vis_ids),
        "horizon_unocc_ids": sorted(hor_unocc_ids),
        "horizon_active_ids": sorted(hor_active_ids),
        "horizon_suppressed_faceon_ids": sorted(hor_suppressed_faceon_ids),
        "dual_promoted_g2_to_g1_ids": sorted(dual_vis_ids),
        "dynamic_smooth_horizon_strokes": int(n_dyn_strokes),
    }
    return items, stats


def _render_decoupling_panel(
    items: list[dict[str, Any]],
    out_w: int,
    out_h: int,
    src_w: int,
    src_h: int,
    mode: str,
    ref_u8: np.ndarray,
) -> np.ndarray:
    """3x supersampled crisp vector panel showing combined, invariant-only, or view-dependent-only strokes."""
    ss = 3
    cw, ch = out_w * ss, out_h * ss
    sx = float(cw) / max(float(src_w), 1.0)
    sy = float(ch) / max(float(src_h), 1.0)

    if mode == "combined":
        canvas = np.full((ch, cw, 3), 255, dtype=np.uint8)
    else:
        ghost = np.clip(0.16 * ref_u8.astype(np.float32) + 0.84 * 255.0, 0.0, 255.0).astype(np.uint8)
        canvas = cv2.resize(cv2.cvtColor(ghost, cv2.COLOR_RGB2BGR), (cw, ch), interpolation=cv2.INTER_LINEAR)

    # Paint invariant first, then view-dependent overlays on top for crystal-clear visual separation
    draw_order = (
        ("STATIC_INVARIANT", COL_STATIC_RGB, 1.05 if mode == "combined" else 1.25),
        ("HORIZON_GATED", COL_HORIZON_RGB, 2.25),
        ("POLYHEDRAL_DUAL_G2_TO_G1", COL_DUAL_G2G1_RGB, 2.55),
        ("DYNAMIC_SMOOTH_HORIZON", COL_DYN_SURF_RGB, 2.55),
    )

    for kind_k, col_rgb, base_w in draw_order:
        if mode == "invariant_only" and kind_k != "STATIC_INVARIANT":
            continue
        if mode == "dependent_only" and kind_k == "STATIC_INVARIANT":
            continue
        col_bgr = _rgb_to_bgr(col_rgb)
        for it in items:
            if it["kind"] != kind_k:
                continue
            uv = np.asarray(it["uv"], dtype=np.float64)
            if len(uv) < 2:
                continue
            w_eff = base_w
            if kind_k == "STATIC_INVARIANT" and it.get("cole_grade") == "G1_PRIMARY_CONTOUR":
                w_eff = 1.55 if mode == "combined" else 1.75
            thk = max(1, int(round(w_eff * ss)))
            pts_i = np.round(np.column_stack([uv[:, 0] * sx, uv[:, 1] * sy])).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts_i], False, col_bgr, thk, lineType=cv2.LINE_AA)

    down = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(down, cv2.COLOR_BGR2RGB)


def _compose_2view_plate(
    out_path: Path,
    scene: str,
    vw_a: MultiModalView,
    items_a: list[dict[str, Any]],
    st_a: dict[str, Any],
    vw_b: MultiModalView,
    items_b: list[dict[str, Any]],
    st_b: dict[str, Any],
    n_3d_static: int,
    n_3d_horizon: int,
    switch_summary: dict[str, Any],
) -> Path:
    """Compose 2-row (View A vs. View B) x 4-col visual proof plate."""
    dest = resolve_safe_path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pw, ph = 420, 420
    if vw_a.width > vw_a.height:
        pw, ph = 450, int(round(450 * float(vw_a.height) / float(vw_a.width)))

    panels: list[np.ndarray] = []
    titles: list[str] = []

    for row_lbl, vw, items, st in (("View A", vw_a, items_a, st_a), ("View B", vw_b, items_b, st_b)):
        ref_u8 = (
            (np.clip(vw.rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            if vw.rgb is not None
            else np.full((vw.height, vw.width, 3), 245, dtype=np.uint8)
        )
        ref_pan = cv2.resize(ref_u8, (pw, ph), interpolation=cv2.INTER_AREA)
        p_comb = _render_decoupling_panel(items, pw, ph, vw.width, vw.height, "combined", ref_u8)
        p_inv = _render_decoupling_panel(items, pw, ph, vw.width, vw.height, "invariant_only", ref_u8)
        p_dep = _render_decoupling_panel(items, pw, ph, vw.width, vw.height, "dependent_only", ref_u8)

        n_st = len(st["static_visible_ids"])
        n_ha = len(st["horizon_active_ids"])
        n_hs = len(st["horizon_suppressed_faceon_ids"])
        n_du = len(st["dual_promoted_g2_to_g1_ids"])
        n_dy = int(st["dynamic_smooth_horizon_strokes"])

        panels.extend([ref_pan, p_comb, p_inv, p_dep])
        titles.extend(
            [
                f"[{row_lbl}: {vw.view_name}] Held-Out Reference RGB",
                f"[{row_lbl}] Combined: Invariant (Navy) + View-Dependent (Color)",
                f"[{row_lbl}] View-Invariant Static Features ({n_st} vis curves)",
                f"[{row_lbl}] View-Dependent ({n_ha} Hor ON/{n_hs} OFF | +{n_du} G2->G1 | +{n_dy} Dyn)",
            ]
        )

    pad = 10
    top_h = 40
    hdr_h = 26
    leg_h = 34
    cols, rows = 4, 2
    tot_w = cols * pw + (cols + 1) * pad
    tot_h = top_h + rows * (ph + hdr_h) + (rows + 1) * pad + leg_h

    grid = Image.new("RGB", (tot_w, tot_h), color=(243, 245, 249))
    draw = ImageDraw.Draw(grid)
    draw.rectangle([0, 0, tot_w, top_h], fill=(22, 28, 40))
    banner = (
        f"[{scene}] View-Invariant vs. View-Dependent Discrimination ({n_3d_static} Static 3D vs. {n_3d_horizon} Horizon 3D | "
        f"Cross-View Switch: Horizon ON/OFF={switch_summary['horizon_sym_diff']}, "
        f"Polyhedral G2<->G1={switch_summary['dual_g2_g1_sym_diff']} [A-only={switch_summary['dual_only_a']}, B-only={switch_summary['dual_only_b']}])"
    )
    draw.text((pad + 6, 11), banner, fill=(246, 248, 252))

    for idx, (pan, ttl) in enumerate(zip(panels, titles)):
        ci, ri = idx % cols, idx // cols
        ox = pad + ci * (pw + pad)
        oy = top_h + pad + ri * (ph + hdr_h + pad)
        draw.rectangle([ox - 1, oy + hdr_h - 1, ox + pw, oy + hdr_h + ph], outline=(196, 202, 212), width=1)
        grid.paste(Image.fromarray(pan), (ox, oy + hdr_h))
        draw.text((ox + 5, oy + 6), ttl, fill=(20, 24, 34))

    legend = [
        (COL_STATIC_RGB, "View-Invariant STATIC_FEATURE"),
        (COL_HORIZON_RGB, "View-Dep Type 1: HORIZON_CONTOUR (|n.v| Gated)"),
        (COL_DUAL_G2G1_RGB, "View-Dep Type 2: Polyhedral/Outer G2->G1 Dual Switch"),
        (COL_DYN_SURF_RGB, "View-Dep Type 3: Dynamic Smooth Horizon (n.v=0)"),
    ]
    lx = pad + 8
    ly = tot_h - leg_h + 9
    for col_rgb, lbl in legend:
        draw.rectangle([lx, ly + 1, lx + 14, ly + 13], fill=col_rgb, outline=(36, 40, 48))
        draw.text((lx + 19, ly), lbl, fill=(24, 28, 36))
        lx += int(draw.textlength(lbl)) + 34

    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}.png")
    grid.save(tmp, format="PNG")
    os.replace(tmp, dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze & visualize view-invariant vs view-dependent 3D lines.")
    parser.add_argument("--scenes", nargs="+", default=list(ALL_10_SCENES))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    art_dir = resolve_safe_path(
        Path("/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee/view_invariance")
    )
    art_dir.mkdir(parents=True, exist_ok=True)
    out_root = resolve_safe_path(PROJECT_ROOT / "outputs" / "view_invariance_analysis")
    out_root.mkdir(parents=True, exist_ok=True)
    summary_json = resolve_safe_path(PROJECT_ROOT / "outputs" / "VIEW_INVARIANCE_DECOUPLING_SUMMARY.json")

    results: dict[str, Any] = {"scenes": {}}
    for sc in args.scenes:
        t0 = time.time()
        bundle, _, _ = _load_scene_and_base_network(sc, device)
        assert bundle.surface_ply_path is not None

        pkg_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"cole_2008_graded_{sc}" / "graded_network")
        raw_doc = json.loads((pkg_dir / "curve_network.json").read_text(encoding="utf-8"))
        net = load_saved_network(pkg_dir)
        net.stroke_calibration = bundle.stroke_calibration

        n_tot = len(net.curves)
        n_hor = sum(1 for c in net.curves.values() if c.ribbon is not None and c.ribbon.view_mode == "HORIZON_CONTOUR")
        n_stat = n_tot - n_hor
        n_two_face = sum(
            1 for c in net.curves.values() if c.ribbon is not None and c.ribbon.face_normal_pos is not None
        )
        hd_meta = raw_doc.get("metadata", {}).get("horizon_decoupling", {})

        hr = SurfaceCoupledHorizonRenderer(
            surface_ply_path=bundle.surface_ply_path,
            net=net,
            train_views_for_orientation=bundle.train_views,
            device=device,
        )

        vw_a = bundle.eval_views[0]
        vw_b = bundle.eval_views[1] if len(bundle.eval_views) >= 2 else bundle.eval_views[0]

        items_a, st_a = _extract_view_decoupling_items(net, hr, vw_a, device)
        items_b, st_b = _extract_view_decoupling_items(net, hr, vw_b, device)

        hor_a, hor_b = set(st_a["horizon_active_ids"]), set(st_b["horizon_active_ids"])
        dual_a, dual_b = set(st_a["dual_promoted_g2_to_g1_ids"]), set(st_b["dual_promoted_g2_to_g1_ids"])
        stat_a, stat_b = set(st_a["static_visible_ids"]), set(st_b["static_visible_ids"])

        # Cross-view switching metrics
        hor_sym_diff = len(hor_a ^ hor_b)
        hor_union = max(1, len(hor_a | hor_b))
        dual_only_a = len(dual_a - dual_b)
        dual_only_b = len(dual_b - dual_a)
        dual_both = len(dual_a & dual_b)
        dual_sym_diff = dual_only_a + dual_only_b
        dual_union = max(1, len(dual_a | dual_b))

        switch_summary = {
            "static_shared_visible": len(stat_a & stat_b),
            "static_vis_a": len(stat_a),
            "static_vis_b": len(stat_b),
            "horizon_active_a": len(hor_a),
            "horizon_suppressed_faceon_a": len(st_a["horizon_suppressed_faceon_ids"]),
            "horizon_active_b": len(hor_b),
            "horizon_suppressed_faceon_b": len(st_b["horizon_suppressed_faceon_ids"]),
            "horizon_sym_diff": hor_sym_diff,
            "horizon_switch_rate_pct": round(100.0 * hor_sym_diff / hor_union, 1),
            "dual_g2_g1_a": len(dual_a),
            "dual_g2_g1_b": len(dual_b),
            "dual_only_a": dual_only_a,
            "dual_only_b": dual_only_b,
            "dual_shared": dual_both,
            "dual_g2_g1_sym_diff": dual_sym_diff,
            "dual_g2_g1_switch_rate_pct": round(100.0 * dual_sym_diff / dual_union, 1),
            "dyn_smooth_a": st_a["dynamic_smooth_horizon_strokes"],
            "dyn_smooth_b": st_b["dynamic_smooth_horizon_strokes"],
        }

        plate_art_str = None
        if sc in PLATE_SCENES:
            p_out = _compose_2view_plate(
                out_root / f"view_invariance_{sc}.png",
                sc,
                vw_a,
                items_a,
                st_a,
                vw_b,
                items_b,
                st_b,
                n_stat,
                n_hor,
                switch_summary,
            )
            shutil.copy2(p_out, art_dir / p_out.name)
            plate_art_str = str(art_dir / p_out.name)

        results["scenes"][sc] = {
            "view_a": vw_a.view_name,
            "view_b": vw_b.view_name,
            "total_3d_curves": n_tot,
            "static_3d_curves": n_stat,
            "static_3d_pct": round(100.0 * n_stat / max(1, n_tot), 2),
            "horizon_3d_curves": n_hor,
            "horizon_3d_pct": round(100.0 * n_hor / max(1, n_tot), 2),
            "pre_g1_opt_horizon_pct": hd_meta.get("decoupled_horizon_pct"),
            "two_face_normal_3d_curves": n_two_face,
            "cross_view_switching": switch_summary,
            "plate": plate_art_str,
            "wall_seconds": round(time.time() - t0, 2),
        }
        print(
            f"[{sc:7s}] 3D Static={n_stat:4d} ({100.0 * n_stat / max(1, n_tot):5.1f}%) | "
            f"3D Horizon={n_hor:3d} ({100.0 * n_hor / max(1, n_tot):4.1f}%) | "
            f"Hor ON/OFF: A={len(hor_a)}/{len(st_a['horizon_suppressed_faceon_ids'])}, "
            f"B={len(hor_b)}/{len(st_b['horizon_suppressed_faceon_ids'])} (switch={switch_summary['horizon_switch_rate_pct']:.1f}%) | "
            f"G2->G1 Dual: A={len(dual_a)}, B={len(dual_b)} (onlyA={dual_only_a}, onlyB={dual_only_b}, switch={switch_summary['dual_g2_g1_switch_rate_pct']:.1f}%) | "
            f"DynSmooth: A={st_a['dynamic_smooth_horizon_strokes']}, B={st_b['dynamic_smooth_horizon_strokes']} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    tmp_j = summary_json.with_name(f"{summary_json.name}.tmp-{os.getpid()}")
    tmp_j.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_j, summary_json)
    print(f"Saved -> {summary_json}", flush=True)


if __name__ == "__main__":
    main()
