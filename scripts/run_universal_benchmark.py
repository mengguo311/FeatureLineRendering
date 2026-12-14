#!/usr/bin/env python3
"""Zero-tuning universal 3D curve-network benchmark on origin/line-kernel-edge-growth-v05 baseline."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.multimodal_data import (
    V05_CANONICAL_UNIT_MAP,
    MultiModalView,
    load_c2l_registry_scene_bundle,
    load_line_kernel_v05_scene_bundle,
    load_synthetic_3dgs_scene_bundle,
)
from vec_spline3d_universal.pipeline import run_universal_pipeline
from vec_spline3d_universal.render_eval import (
    evaluate_line_bank_vs_views,
    evaluate_network_vs_views,
    save_universal_comparison_panel,
    v05_hash_colors,
)
from vec_spline3d_universal.schema import resolve_safe_path

V05_SCENES = ("scan24", "ficus", "scan65")
ALL_SCENES = ("scan24", "ficus", "scan65", "drums", "chair")

ZOOM_CROPS: dict[str, tuple[int, int, int, int]] = {
    "scan24": (280, 140, 560, 420),
    "scan65": (250, 120, 550, 420),
    "ficus": (250, 450, 550, 750),
    "drums": (220, 220, 580, 580),
    "chair": (230, 220, 570, 560),
}


def score_frozen_scan24_junctions_from_json(
    curve_network_json: Path,
    curve_controls_npz: Path,
    eval_views: list[MultiModalView],
    annotations_path: Path = Path(
        "/home/u00134/Documents/Codex/2026-11-26/experiments-vec-spline3d-v05-docs-vec/work/scan24_sash_junction_annotations.json"
    ),
    radius_px: float = 2.5,
) -> dict[str, Any]:
    """Post-hoc external scorer checking shared 3D node + oriented incident arm completeness on 48 frozen targets."""
    ann_safe = resolve_safe_path(annotations_path)
    if not ann_safe.is_file():
        return {"available": False}

    ann = json.loads(ann_safe.read_text(encoding="utf-8"))
    doc = json.loads(resolve_safe_path(curve_network_json).read_text(encoding="utf-8"))
    with np.load(resolve_safe_path(curve_controls_npz), allow_pickle=False) as cz:
        ctrl_all = np.array(cz["control_points"], dtype=np.float64)
        ctrl_off = np.array(cz["ctrl_offsets"], dtype=np.int32)

    curves_by_id: dict[int, np.ndarray] = {}
    for idx, c_entry in enumerate(doc["curves"]):
        lo, hi = int(ctrl_off[idx, 0]), int(ctrl_off[idx, 1])
        curves_by_id[int(c_entry["curve_id"])] = ctrl_all[lo:hi]

    view_map = {v.view_name: v for v in eval_views}
    targets = ann["targets"]
    cos_25 = math.cos(math.radians(25.0))

    total_targets = len(targets)
    matched_position = 0
    branch_complete = 0
    by_type = {"T": [0, 0], "X": [0, 0]}

    for vname, vw in view_map.items():
        v_targets = [t for t in targets if t["view"] == vname]
        if not v_targets:
            continue
        R = vw.w2c[:3, :3]
        t_vec = vw.w2c[:3, 3]

        cand_nodes = [nd for nd in doc["nodes"] if int(nd["degree"]) >= 3]
        proj_uv: list[np.ndarray] = []
        valid_nodes: list[dict[str, Any]] = []
        for nd in cand_nodes:
            pos = np.asarray(nd["position"], dtype=np.float64)
            xc = R @ pos + t_vec
            if xc[2] <= 0.2:
                continue
            u = vw.fx * (xc[0] / xc[2]) + vw.cx
            v = vw.fy * (xc[1] / xc[2]) + vw.cy
            proj_uv.append(np.array([u, v], dtype=np.float64))
            valid_nodes.append(nd)

        for tgt in v_targets:
            by_type[tgt["type"]][1] += 1

        if not valid_nodes:
            continue

        node_xy = np.stack(proj_uv, axis=0)
        tgt_xy = np.array([t["xy"] for t in v_targets], dtype=np.float64)
        dmat = np.linalg.norm(tgt_xy[:, None, :] - node_xy[None, :, :], axis=-1)
        cost_m = np.where(dmat <= radius_px, dmat, 1e6)
        r_ind, c_ind = linear_sum_assignment(cost_m)

        for ti, ni in zip(r_ind, c_ind):
            if dmat[ti, ni] > radius_px:
                continue
            matched_position += 1
            tgt = v_targets[int(ti)]
            nd = valid_nodes[int(ni)]
            n_uv = node_xy[int(ni)]

            inc_dirs: list[np.ndarray] = []
            for cid_raw, end_raw in nd["incident"]:
                cid_i, end_i = int(cid_raw), int(end_raw)
                if cid_i not in curves_by_id:
                    continue
                c_pts = curves_by_id[cid_i]
                p_ep = c_pts[0] if end_i == 0 else c_pts[-1]
                p_other = c_pts[-1] if end_i == 0 else c_pts[0]
                dir_3d = p_other - p_ep
                ln3 = float(np.linalg.norm(dir_3d))
                if ln3 < 1e-9:
                    continue
                step_world = min(ln3, 4.0 * float(xc[2]) / math.sqrt(vw.fx * vw.fy))
                p_step = p_ep + (dir_3d / ln3) * step_world
                xc0 = R @ p_ep + t_vec
                xc1 = R @ p_step + t_vec
                if xc0[2] <= 0.2 or xc1[2] <= 0.2:
                    continue
                uv0 = np.array([vw.fx * (xc0[0] / xc0[2]) + vw.cx, vw.fy * (xc0[1] / xc0[2]) + vw.cy])
                uv1 = np.array([vw.fx * (xc1[0] / xc1[2]) + vw.cx, vw.fy * (xc1[1] / xc1[2]) + vw.cy])
                if float(np.linalg.norm(uv0 - n_uv)) > 0.75:
                    continue
                dv2 = uv1 - uv0
                n2 = float(np.linalg.norm(dv2))
                if n2 > 1e-6:
                    inc_dirs.append(dv2 / n2)

            exp_rays = [np.asarray(r, dtype=np.float64) for r in tgt["expected_unit_rays"]]
            if len(inc_dirs) >= len(exp_rays):
                ang_cost = np.ones((len(exp_rays), len(inc_dirs)), dtype=np.float64) * 1e6
                for ei, er in enumerate(exp_rays):
                    for ai, ar in enumerate(inc_dirs):
                        dot_v = float(np.dot(er, ar))
                        if dot_v >= cos_25:
                            ang_cost[ei, ai] = 1.0 - dot_v
                er_i, ar_i = linear_sum_assignment(ang_cost)
                if all(ang_cost[e_k, a_k] < 1e5 for e_k, a_k in zip(er_i, ar_i)):
                    branch_complete += 1
                    by_type[tgt["type"]][0] += 1

    return {
        "available": True,
        "radius_px": radius_px,
        "total_targets": total_targets,
        "position_matched_deg3plus_nodes": matched_position,
        "branch_complete_shared_nodes": branch_complete,
        "T_complete": f"{by_type['T'][0]}/{by_type['T'][1]}",
        "X_complete": f"{by_type['X'][0]}/{by_type['X'][1]}",
    }


def run_single_scene(scene_name: str, device: torch.device, baseline_mode: str = "v05") -> dict[str, Any]:
    t0 = time.time()
    suffix = "v05base" if (baseline_mode == "v05" and scene_name in V05_CANONICAL_UNIT_MAP) else "3dgs"
    out_dir = resolve_safe_path(PROJECT_ROOT / "outputs" / f"universal_{suffix}_{scene_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    v05_assigned_gs: dict[str, np.ndarray] | None = None
    v05_assigned_label = "v05 Assigned Ink"

    if baseline_mode == "v05" and scene_name in V05_CANONICAL_UNIT_MAP:
        eff_extra = 24 if scene_name == "ficus" else 16
        print(f"[{scene_name}] Loading origin/line-kernel-edge-growth-v05 baseline...", flush=True)
        bundle = load_line_kernel_v05_scene_bundle(
            scene_name=scene_name, num_extra_eval_field_views=eff_extra, device=device
        )
        assert bundle.canonical_gaussians_path is not None and bundle.v05_edge_ids is not None
        with np.load(resolve_safe_path(bundle.canonical_gaussians_path), allow_pickle=False) as gz:
            means_all = np.array(gz["means"], dtype=np.float64, copy=True)
            cov_all = np.array(gz["covariance"], dtype=np.float64, copy=True)
            opac_all = np.array(gz["opacity"], dtype=np.float64, copy=True)

        # 1) All-kernel ink bank (L0 / raw dedicated line-GS)
        raw_all_ink_gs = {
            "means": means_all,
            "covariance": cov_all,
            "opacity": opac_all,
            "colors": np.zeros((len(means_all), 3), dtype=np.float64),
        }
        # 2) Exact v05 Full Display (M5/M4 hash colors + 0.68 gray UNKNOWN, bit-for-bit style of 0012_FULL.png!)
        v05_full_display_gs = {
            "means": means_all,
            "covariance": cov_all,
            "opacity": opac_all,
            "colors": v05_hash_colors(bundle.v05_edge_ids),
        }
        # 3) Assigned-only ink bank (only M5/M4 grouped kernels edge_id >= 0)
        asgn_mask = bundle.v05_edge_ids >= 0
        n_groups_v05 = len(np.unique(bundle.v05_edge_ids[asgn_mask]))
        v05_assigned_gs = {
            "means": means_all[asgn_mask],
            "covariance": cov_all[asgn_mask],
            "opacity": opac_all[asgn_mask],
            "colors": np.zeros((int(asgn_mask.sum()), 3), dtype=np.float64),
        }
        st_lbl = bundle.v05_stage_label or "M5"
        panel_raw_gs = v05_full_display_gs
        raw_label = f"v05 {st_lbl} Full ({len(means_all) // 1000}k, UNK gray)"
        v05_assigned_label = f"v05 {st_lbl} Assigned ({n_groups_v05} grps)"
    elif scene_name in ("scan24", "scan65", "ficus"):
        eff_extra = 24 if scene_name == "ficus" else 16
        bundle = load_c2l_registry_scene_bundle(scene_name, num_extra_train_views=eff_extra, device=device)
        assert bundle.canonical_gaussians_path is not None
        with np.load(resolve_safe_path(bundle.canonical_gaussians_path), allow_pickle=False) as gz:
            raw_all_ink_gs = {k: np.array(gz[k], copy=True) for k in ("means", "covariance", "opacity", "colors")}
        panel_raw_gs = raw_all_ink_gs
        raw_label = f"Raw C2L ({len(bundle.parents)} chains)"
    else:
        bundle, raw_all_ink_gs = load_synthetic_3dgs_scene_bundle(
            scene_name, num_base_views=8, num_extra_views=16, device=device
        )
        panel_raw_gs = raw_all_ink_gs
        raw_label = f"Raw 8-View ({len(bundle.parents)} chains)"

    print(
        f"[{scene_name}] Running zero-tuning 4-stage universal pipeline (p={bundle.median_pixel_scale:.6f})...",
        flush=True,
    )
    net, diag = run_universal_pipeline(bundle, device=device)
    pkg = net.save_package(out_dir, include_derived=True)

    orig_build_views = [v for v in bundle.train_views if v.is_original_c2l_build]
    raw_eval = {
        "train_build_8views": evaluate_line_bank_vs_views(
            raw_all_ink_gs, orig_build_views, bundle.train_views, bundle.median_pixel_scale, device
        ),
        "heldout_eval_views": evaluate_line_bank_vs_views(
            raw_all_ink_gs, bundle.eval_views, bundle.train_views, bundle.median_pixel_scale, device, include_per_view=True
        ),
    }

    v05_assigned_eval = None
    if v05_assigned_gs is not None:
        v05_assigned_eval = {
            "train_build_8views": evaluate_line_bank_vs_views(
                v05_assigned_gs, orig_build_views, bundle.train_views, bundle.median_pixel_scale, device
            ),
            "heldout_eval_views": evaluate_line_bank_vs_views(
                v05_assigned_gs,
                bundle.eval_views,
                bundle.train_views,
                bundle.median_pixel_scale,
                device,
                include_per_view=True,
            ),
        }

    univ_static_xray_eval = {
        "train_build_8views": evaluate_network_vs_views(
            net, orig_build_views, bundle.train_views, bundle.median_pixel_scale, device, surface_ply_path=None
        ),
        "heldout_eval_views": evaluate_network_vs_views(
            net,
            bundle.eval_views,
            bundle.train_views,
            bundle.median_pixel_scale,
            device,
            surface_ply_path=None,
            include_per_view=True,
        ),
    }

    univ_eval = {
        "train_build_8views": evaluate_network_vs_views(
            net,
            orig_build_views,
            bundle.train_views,
            bundle.median_pixel_scale,
            device,
            surface_ply_path=bundle.surface_ply_path,
        ),
        "heldout_eval_views": evaluate_network_vs_views(
            net,
            bundle.eval_views,
            bundle.train_views,
            bundle.median_pixel_scale,
            device,
            surface_ply_path=bundle.surface_ply_path,
            include_per_view=True,
        ),
    }

    hor_renderer = (
        SurfaceCoupledHorizonRenderer(
            surface_ply_path=bundle.surface_ply_path,
            net=net,
            train_views_for_orientation=bundle.train_views,
            device=device,
        )
        if bundle.surface_ply_path is not None and Path(bundle.surface_ply_path).is_file()
        else None
    )

    # Render both fixed canonical views on v05 scenes (0012 & 0036, or test_r_1 & test_r_79)
    vis_views = bundle.eval_views[: min(2, len(bundle.eval_views))]
    figures: dict[str, str] = {}
    for idx_v, vw in enumerate(vis_views):
        fp = save_universal_comparison_panel(
            out_dir / f"heldout_full_{vw.view_name}.png",
            vw,
            panel_raw_gs,
            v05_assigned_gs,
            net,
            device=device,
            raw_label=raw_label,
            v05_label=v05_assigned_label,
            horizon_renderer=hor_renderer,
            crop_box=None,
        )
        zp = save_universal_comparison_panel(
            out_dir / f"heldout_zoom_{vw.view_name}.png",
            vw,
            panel_raw_gs,
            v05_assigned_gs,
            net,
            device=device,
            raw_label=raw_label,
            v05_label=v05_assigned_label,
            horizon_renderer=hor_renderer,
            crop_box=ZOOM_CROPS.get(scene_name),
        )
        figures[f"full_{vw.view_name}"] = str(fp)
        figures[f"zoom_{vw.view_name}"] = str(zp)
        if idx_v == 0:
            figures["full"] = str(fp)
            figures["zoom"] = str(zp)

    junction_bench = None
    if scene_name == "scan24":
        junction_bench = {
            "universal_2_5px": score_frozen_scan24_junctions_from_json(
                Path(pkg["json"]), Path(pkg["controls_npz"]), bundle.eval_views, radius_px=2.5
            ),
            "universal_3_5px": score_frozen_scan24_junctions_from_json(
                Path(pkg["json"]), Path(pkg["controls_npz"]), bundle.eval_views, radius_px=3.5
            ),
        }

    sm = net.summary_stats()
    hev = univ_eval["heldout_eval_views"]
    p_s = max(bundle.median_pixel_scale, 1e-8)
    print(
        f"[{scene_name}] DONE in {time.time() - t0:.1f}s | carriers={sm['num_unique_carriers']} "
        f"(med_len={sm['median_carrier_length']/p_s:.1f}p, p90_len={sm['p90_carrier_length']/p_s:.1f}p, "
        f"arcs={sm['num_arc_3d']}, rings={sm['num_closed_loop_carriers']}), edges={sm['num_curves']}, "
        f"T={sm['node_degrees']['deg3_t']}, X={sm['node_degrees']['deg4plus_x']} | "
        f"Held-out P={hev['precision_2_5px_pct']:.2f}% R={hev['recall_2_5px_pct']:.2f}% F1={hev['f1_2_5px_pct']:.2f}% "
        f"CD={hev['bidirectional_chamfer_2d_px']:.3f}px FSV={hev['free_space_violation_node_pct']:.2f}%",
        flush=True,
    )

    report = {
        "scene": scene_name,
        "baseline_mode": baseline_mode,
        "v05_stage": bundle.v05_stage_label,
        "median_pixel_scale": bundle.median_pixel_scale,
        "stroke_calibration": bundle.stroke_calibration.to_dict() if bundle.stroke_calibration is not None else None,
        "universal_summary": sm,
        "carrier_length_in_p": {
            "median_p": round(sm["median_carrier_length"] / p_s, 3),
            "mean_p": round(sm["mean_carrier_length"] / p_s, 3),
            "p90_p": round(sm["p90_carrier_length"] / p_s, 3),
        },
        "pipeline_diagnostics": diag,
        "evaluation": {
            "v05_all_kernels_ink": raw_eval,
            "v05_assigned_groups_ink": v05_assigned_eval,
            "universal_static_xray": univ_static_xray_eval,
            "universal": univ_eval,
        },
        "heldout_junction_benchmark": junction_bench,
        "figures": figures,
    }
    rep_path = out_dir / "EVALUATION_REPORT_UNIVERSAL_V05BASE.json"
    tmp_p = rep_path.with_name(f"{rep_path.name}.tmp-{os.getpid()}")
    tmp_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_p, rep_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run zero-tuning universal 3D curve benchmark on v05 baseline.")
    parser.add_argument("--scenes", nargs="+", default=list(V05_SCENES), choices=list(ALL_SCENES))
    parser.add_argument("--baseline-mode", default="v05", choices=["v05", "c2l"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--summary-name", default="UNIVERSAL_V05_BASELINE_SUMMARY.json")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    all_reports: dict[str, Any] = {}
    for sc in args.scenes:
        all_reports[sc] = run_single_scene(sc, device=device, baseline_mode=args.baseline_mode)

    summary_out = resolve_safe_path(PROJECT_ROOT / "outputs" / args.summary_name)
    tmp_s = summary_out.with_name(f"{summary_out.name}.tmp-{os.getpid()}")
    tmp_s.write_text(json.dumps({"scenes": all_reports}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_s, summary_out)
    print(f"Saved universal benchmark summary -> {summary_out}", flush=True)


if __name__ == "__main__":
    main()
