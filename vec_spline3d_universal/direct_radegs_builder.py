"""Plan B: Native Multi-View CUDA RaDe-GS Direct 3D Parametric Curve Reconstruction (Zero v05 / Zero c2l50-8build Dependency).

Replaces the legacy 8-view `c2l50` / `line-kernel-edge-growth-v05` discrete Gaussian kernel stage with
a pure, coverage-guided 24-36 view native CUDA RaDe-GS direct geometric lifting & triangulation engine:
  1. Coverage-Aware Farthest-Point Camera Selection: Maximizes joint 3D camera-sphere chordal baseline +
     viewing-axis spread over non-holdout training poses (strictly zero held-out test view access).
  2. Sub-Pixel Parabolic 2D Edge Extraction + Foreground Dual-Side RaDe-GS Ray-Plane Lifting:
     Eliminates 1-px raster staircasing and silhouette background depth spikes at the source.
  3. 3-Wave Progressive Blind-Spot Epipolar Triangulation:
     - Wave 1 lifts 12 spherical core views and refines ray depths via batched GPU Dynamic Programming
       against all 24-36 RaDe-GS views using visibility-adaptive tangential corroboration.
     - Waves 2 & 3 project already-reconstructed 3D ridges (with RaDe-GS occlusion culling & 2D tangent
       orientation matching) into the remaining 12-24 views, lifting ONLY uncovered blind-spot crevices!
  4. Ray-Anisotropic SCMS Contraction + View-Normal Optical Polish -> feeds cleanly into Stage 2-4,
     Cole-2008 6-category classification, and L1-L5 progressive parametric consolidation.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .cole_line_taxonomy import classify_cole_line_categories
from .horizon_decoupling import decouple_static_vs_horizon_curves
from .multimodal_data import (
    DEFAULT_RADEGS_CACHE_ROOT,
    MultiModalSceneBundle,
    MultiModalView,
    ParentFragmentChain,
    Surface3DGSRendererAndDetector,
    _compute_depth_normals_and_jumps,
    _compute_edge_dt_and_tangent,
    _compute_foreground_depth,
    trace_2d_skeleton_chains,
)
from .pipeline import run_universal_pipeline
from .progressive_level_consolidator import consolidate_network_by_cole_levels
from .radegs_backend import IS_NATIVE_RADEGS, compute_rade_depth_jump
from .ribbon_geometry import SurfaceRibbonEstimator
from .schema import CurveNetwork3D, StrokeCalibrationSpec, resolve_safe_path
from .stage1_epipolar_triangulate import (
    CleanedChainSegment,
    ConsolidatedRidgeChain,
    GPUViewFieldEvaluator,
    _compute_polyline_tangents,
    _consolidate_ray_anisotropic_scms,
    _polish_consolidated_ridges_along_view_normal,
    _ray_aabb_interval,
)
from .stage2_mdl_carrier_cover import run_stage2_mdl_carrier_cover
from .stage3_carrier_topology import run_stage3_carrier_topology
from .stage4_carrier_ba import run_stage4_carrier_ba


def select_coverage_aware_build_views(
    cam_lookup: dict[str, dict[str, Any]],
    holdout_set: set[str],
    num_views: int = 32,
) -> list[str]:
    """Deterministically select `num_views` non-holdout cameras maximizing 3D sphere + optical-axis coverage."""
    cand_names = sorted(k for k in cam_lookup.keys() if k not in holdout_set)
    if len(cand_names) <= num_views:
        return cand_names

    centers: dict[str, np.ndarray] = {}
    axes: dict[str, np.ndarray] = {}
    seen_poses: set[tuple[float, ...]] = set()
    uniq_cands: list[str] = []

    for k in cand_names:
        w2c = np.asarray(cam_lookup[k]["extrinsic"], dtype=np.float64)
        pose_key = tuple(np.round(w2c.ravel(), 7).tolist())
        if pose_key in seen_poses:
            continue
        seen_poses.add(pose_key)
        c2w = np.linalg.inv(w2c)
        centers[k] = c2w[:3, 3].copy()
        ax = w2c[2, :3].copy()
        axes[k] = ax / max(float(np.linalg.norm(ax)), 1e-9)
        uniq_cands.append(k)

    if len(uniq_cands) <= num_views:
        return uniq_cands

    all_c = np.stack([centers[k] for k in uniq_cands], axis=0)
    span = max(float(np.linalg.norm(all_c.max(axis=0) - all_c.min(axis=0))), 1e-4)

    # Seed with the widest-baseline pair among non-holdout views
    best_pair = (uniq_cands[0], uniq_cands[1])
    best_d0 = -1.0
    for i in range(len(uniq_cands)):
        for j in range(i + 1, len(uniq_cands)):
            ka, kb = uniq_cands[i], uniq_cands[j]
            score_ij = float(np.linalg.norm(centers[ka] - centers[kb])) / span + 0.65 * (
                1.0 - float(np.clip(np.dot(axes[ka], axes[kb]), -1.0, 1.0))
            )
            if score_ij > best_d0:
                best_d0 = score_ij
                best_pair = (ka, kb)

    chosen = [best_pair[0], best_pair[1]]
    remaining = [k for k in uniq_cands if k not in chosen]

    while remaining and len(chosen) < num_views:
        best_k = remaining[0]
        best_gain = -1.0
        for k in remaining:
            c_k, a_k = centers[k], axes[k]
            min_dist = min(
                float(np.linalg.norm(c_k - centers[y])) / span
                + 0.65 * (1.0 - float(np.clip(np.dot(a_k, axes[y]), -1.0, 1.0)))
                for y in chosen
            )
            if min_dist > best_gain:
                best_gain = min_dist
                best_k = k
        chosen.append(best_k)
        remaining.remove(best_k)

    return chosen


def load_direct_radegs_scene_bundle(
    scene_name: str,
    num_build_views: int = 32,
    device: torch.device | None = None,
    c2l_root: str | Path = "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/c2l50_multiview05_v01",
    c2l_code_dir: str | Path = "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01",
    cache_root: str | Path = DEFAULT_RADEGS_CACHE_ROOT,
    training_only: bool = False,
) -> MultiModalSceneBundle:
    """Load `num_build_views` pure CUDA RaDe-GS training views + frozen held-out eval views (zero v05 / c2l50-8build)."""
    c2l = resolve_safe_path(c2l_root)
    reg_all = json.loads((c2l / "REGISTRY.json").read_text(encoding="utf-8"))["scenes"]
    if scene_name not in reg_all:
        raise ValueError(f"Unknown scene in REGISTRY.json: {scene_name}")
    reg = reg_all[scene_name]

    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ply_path = resolve_safe_path(reg["model"])
    default_white_bg = "nerf_synthetic" in str(reg.get("dataset", reg.get("model", ""))).lower()
    bg_val = 1.0 if bool(reg.get("white_background", default_white_bg)) else 0.0

    cache_dir = resolve_safe_path(Path(cache_root) / f"cache_{scene_name}_radegs_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)

    inp_dir = c2l / f"scenes/{scene_name}/inputs"
    det_dir = c2l / f"scenes/{scene_name}/detector"

    cam_lookup = {str(c["view"]): c for c in reg["cameras"]}
    eval_list = [str(v) for v in reg["eval_views"]]
    eval_set = set(eval_list)
    gs_ho = reg.get("GS_holdout", [])
    holdout_set = eval_set | (set(str(v) for v in gs_ho) if isinstance(gs_ho, (list, tuple, set)) else set())

    chosen_train_names = select_coverage_aware_build_views(cam_lookup, holdout_set, num_views=num_build_views)
    renderer_det: Surface3DGSRendererAndDetector | None = None

    train_views: list[MultiModalView] = []
    fg_pixel_scales: list[float] = []

    for vname in chosen_train_names:
        meta = cam_lookup[vname]
        w2c = np.asarray(meta["extrinsic"], dtype=np.float64)
        c2w = np.linalg.inv(w2c)
        cfile = cache_dir / f"{vname}_radegs_v2.npz"
        if cfile.is_file():
            with np.load(cfile, allow_pickle=False) as zc_cache:
                rgb = np.array(zc_cache["rgb"], dtype=np.float32)
                alpha = np.array(zc_cache["alpha"], dtype=np.float32)
                depth = np.array(zc_cache["depth"], dtype=np.float32)
                normals = np.array(zc_cache["normal_world"], dtype=np.float32)
                darkness = np.array(zc_cache["darkness"], dtype=np.float32)
                marked = np.array(zc_cache["marked"], dtype=bool)
                skeleton = np.array(zc_cache["skeleton"], dtype=bool)
        else:
            if renderer_det is None:
                renderer_det = Surface3DGSRendererAndDetector(ply_path, Path(c2l_code_dir), device=dev)
            rendered = renderer_det.render_and_detect(
                w2c,
                float(meta["fx"]),
                float(meta["fy"]),
                float(meta["cx"]),
                float(meta["cy"]),
                int(meta["width"]),
                int(meta["height"]),
                bg_val=bg_val,
            )
            rgb, alpha, depth = rendered["rgb"], rendered["alpha"], rendered["depth"]
            normals = rendered["normal_world"]
            darkness, marked, skeleton = rendered["darkness"], rendered["marked"], rendered["skeleton"]
            tmp_cf = cfile.with_name(f"{cfile.stem}.tmp-{os.getpid()}.npz")
            np.savez_compressed(
                tmp_cf,
                rgb=rgb,
                alpha=alpha,
                depth=depth,
                normal_world=normals,
                darkness=darkness,
                marked=marked,
                skeleton=skeleton,
            )
            os.replace(tmp_cf, cfile)

        edge_mask = skeleton | (marked & (darkness > 0.22))
        edge_dt, edge_tang = _compute_edge_dt_and_tangent(darkness, edge_mask)
        has_bg = bool(np.mean(alpha < 0.05) > 0.01)
        outside_dt = (
            distance_transform_edt(alpha < 0.05).astype(np.float32)
            if has_bg
            else np.zeros_like(alpha, dtype=np.float32)
        )
        front_d = _compute_foreground_depth(depth, alpha)
        depth_jump = compute_rade_depth_jump(depth, alpha)

        fg_z = depth[(alpha > 0.65) & (depth > 0.20) & np.isfinite(depth)]
        if len(fg_z) >= 32:
            fg_pixel_scales.append(float(np.median(fg_z)) / math.sqrt(float(meta["fx"]) * float(meta["fy"])))

        train_views.append(
            MultiModalView(
                view_name=vname,
                split="train",
                width=int(meta["width"]),
                height=int(meta["height"]),
                fx=float(meta["fx"]),
                fy=float(meta["fy"]),
                cx=float(meta["cx"]),
                cy=float(meta["cy"]),
                w2c=w2c,
                c2w=c2w,
                cam_center=c2w[:3, 3].copy(),
                alpha=alpha,
                outside_hull_dt=outside_dt,
                edge_strength=darkness,
                edge_mask=edge_mask,
                edge_dt=edge_dt,
                edge_tangent_2d=edge_tang,
                skeleton=skeleton,
                rgb=rgb,
                depth=depth,
                front_depth=front_d,
                depth_jump=depth_jump,
                normal_map=normals,
                is_original_c2l_build=False,
            )
        )

    # Load frozen benchmark eval_views strictly for downstream held-out scoring (never touched during build!)
    eval_views: list[MultiModalView] = []
    for vname in (() if training_only else eval_list):
        npz_file = inp_dir / f"{vname}.npz"
        det_file = det_dir / f"{vname}.npz"
        if not (vname in cam_lookup and npz_file.is_file() and det_file.is_file()):
            continue
        meta = cam_lookup[vname]
        w2c = np.asarray(meta["extrinsic"], dtype=np.float64)
        c2w = np.linalg.inv(w2c)
        with np.load(npz_file, allow_pickle=False) as z_in, np.load(det_file, allow_pickle=False) as z_det:
            rgb = np.clip(np.array(z_in["rgb"], dtype=np.float32), 0.0, 1.0)
            alpha = np.clip(np.array(z_in["alpha"], dtype=np.float32), 0.0, 1.0)
            depth = np.array(z_in["median_camera_z"], dtype=np.float32)
            darkness = np.clip(np.array(z_det["darkness"], dtype=np.float32), 0.0, 1.0)
            marked = np.array(z_det["marked"], dtype=bool)
            skeleton = np.array(z_det["skeleton"], dtype=bool)

        edge_mask = skeleton | (marked & (darkness > 0.22))
        edge_dt, edge_tang = _compute_edge_dt_and_tangent(darkness, edge_mask)
        has_bg = bool(np.mean(alpha < 0.05) > 0.01)
        outside_dt = (
            distance_transform_edt(alpha < 0.05).astype(np.float32)
            if has_bg
            else np.zeros_like(alpha, dtype=np.float32)
        )
        front_d = _compute_foreground_depth(depth, alpha)
        normals_cam, depth_jump = _compute_depth_normals_and_jumps(
            depth, alpha, float(meta["fx"]), float(meta["fy"]), float(meta["cx"]), float(meta["cy"])
        )
        normals = np.einsum("ij,hwj->hwi", c2w[:3, :3].astype(np.float32), normals_cam).astype(np.float32)
        eval_views.append(
            MultiModalView(
                view_name=vname,
                split="test",
                width=int(meta["width"]),
                height=int(meta["height"]),
                fx=float(meta["fx"]),
                fy=float(meta["fy"]),
                cx=float(meta["cx"]),
                cy=float(meta["cy"]),
                w2c=w2c,
                c2w=c2w,
                cam_center=c2w[:3, 3].copy(),
                alpha=alpha,
                outside_hull_dt=outside_dt,
                edge_strength=darkness,
                edge_mask=edge_mask,
                edge_dt=edge_dt,
                edge_tangent_2d=edge_tang,
                skeleton=skeleton,
                rgb=rgb,
                depth=depth,
                front_depth=front_d,
                depth_jump=depth_jump,
                normal_map=normals,
                is_original_c2l_build=False,
            )
        )

    p_intrinsic = float(np.median(fg_pixel_scales)) if fg_pixel_scales else 0.0025
    has_sil = bool(np.median([np.mean(v.alpha < 0.05) for v in train_views]) > 0.02)

    # Universal sub-pixel EWA Beer-Lambert stroke calibration (derived solely from libjoint.so floor=0.0144 PSF)
    universal_stroke_cal = StrokeCalibrationSpec(
        spacing_px=0.30,
        sigma_perp_px=0.33,
        sigma_para_px=0.68,
        single_stroke_opacity=0.185,
        is_3d_kernel_calibrated=True,
    )

    return MultiModalSceneBundle(
        scene_name=scene_name,
        train_views=train_views,
        eval_views=eval_views,
        parents=[],
        canonical_gaussians_path=None,
        median_pixel_scale=p_intrinsic,
        surface_ply_path=ply_path,
        has_silhouette_mask=has_sil,
        bg_val=bg_val,
        pregrouped_carriers=None,
        stroke_calibration=universal_stroke_cal,
        v05_stage_label=f"direct_radegs_{len(train_views)}v",
        v05_edge_ids=None,
    )


def _render_or_load_cached_view(
    view_name: str,
    split: str,
    meta: dict[str, Any],
    ply_path: Path,
    bg_val: float,
    cache_dir: Path,
    c2l_code_dir: Path,
    device: torch.device,
    renderer_box: list[Surface3DGSRendererAndDetector | None],
) -> tuple[MultiModalView, float | None]:
    """Render or load atomic-cached native CUDA RaDe-GS + C2L50 detector view (`train` or held-out `test`)."""
    w2c = np.asarray(meta["extrinsic"], dtype=np.float64)
    c2w = np.linalg.inv(w2c)
    prefix = "" if split == "train" else "eval_"
    cfile = cache_dir / f"{prefix}{view_name}_radegs_v2.npz"
    if cfile.is_file():
        with np.load(cfile, allow_pickle=False) as zc_cache:
            rgb = np.array(zc_cache["rgb"], dtype=np.float32)
            alpha = np.array(zc_cache["alpha"], dtype=np.float32)
            depth = np.array(zc_cache["depth"], dtype=np.float32)
            normals = np.array(zc_cache["normal_world"], dtype=np.float32)
            darkness = np.array(zc_cache["darkness"], dtype=np.float32)
            marked = np.array(zc_cache["marked"], dtype=bool)
            skeleton = np.array(zc_cache["skeleton"], dtype=bool)
    else:
        if renderer_box[0] is None:
            renderer_box[0] = Surface3DGSRendererAndDetector(ply_path, c2l_code_dir, device=device)
        rendered = renderer_box[0].render_and_detect(
            w2c,
            float(meta["fx"]),
            float(meta["fy"]),
            float(meta["cx"]),
            float(meta["cy"]),
            int(meta["width"]),
            int(meta["height"]),
            bg_val=bg_val,
        )
        rgb, alpha, depth = rendered["rgb"], rendered["alpha"], rendered["depth"]
        normals = rendered["normal_world"]
        darkness, marked, skeleton = rendered["darkness"], rendered["marked"], rendered["skeleton"]
        tmp_cf = cfile.with_name(f"{cfile.stem}.tmp-{os.getpid()}.npz")
        np.savez_compressed(
            tmp_cf,
            rgb=rgb,
            alpha=alpha,
            depth=depth,
            normal_world=normals,
            darkness=darkness,
            marked=marked,
            skeleton=skeleton,
        )
        os.replace(tmp_cf, cfile)

    edge_mask = skeleton | (marked & (darkness > 0.22))
    edge_dt, edge_tang = _compute_edge_dt_and_tangent(darkness, edge_mask)
    has_bg = bool(np.mean(alpha < 0.05) > 0.01)
    outside_dt = (
        distance_transform_edt(alpha < 0.05).astype(np.float32)
        if has_bg
        else np.zeros_like(alpha, dtype=np.float32)
    )
    front_d = _compute_foreground_depth(depth, alpha)
    depth_jump = compute_rade_depth_jump(depth, alpha)

    p_view: float | None = None
    fg_z = depth[(alpha > 0.65) & (depth > 0.20) & np.isfinite(depth)]
    if len(fg_z) >= 32:
        p_view = float(np.median(fg_z)) / math.sqrt(float(meta["fx"]) * float(meta["fy"]))

    mv = MultiModalView(
        view_name=view_name,
        split=split,
        width=int(meta["width"]),
        height=int(meta["height"]),
        fx=float(meta["fx"]),
        fy=float(meta["fy"]),
        cx=float(meta["cx"]),
        cy=float(meta["cy"]),
        w2c=w2c,
        c2w=c2w,
        cam_center=c2w[:3, 3].copy(),
        alpha=alpha,
        outside_hull_dt=outside_dt,
        edge_strength=darkness,
        edge_mask=edge_mask,
        edge_dt=edge_dt,
        edge_tangent_2d=edge_tang,
        skeleton=skeleton,
        rgb=rgb,
        depth=depth,
        front_depth=front_d,
        depth_jump=depth_jump,
        normal_map=normals,
        is_original_c2l_build=False,
    )
    return mv, p_view


def load_nerf_synthetic_radegs_bundle(
    scene_name: str,
    ply_path: str | Path,
    data_dir: str | Path,
    num_build_views: int = 36,
    eval_view_names: tuple[str, ...] = ("test_r_1", "test_r_79", "test_r_14", "test_r_99", "test_r_7"),
    width: int = 800,
    height: int = 800,
    bg_val: float = 1.0,
    device: torch.device | None = None,
    c2l_code_dir: str | Path = "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01",
    cache_root: str | Path = DEFAULT_RADEGS_CACHE_ROOT,
    training_only: bool = False,
) -> MultiModalSceneBundle:
    """Universal zero-v05 loader for any NeRF-Synthetic / Blender 3DGS model (`transforms_train.json` + `transforms_test.json`)."""
    ply_safe = resolve_safe_path(ply_path)
    data_safe = resolve_safe_path(data_dir)
    code_safe = resolve_safe_path(c2l_code_dir)
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache_dir = resolve_safe_path(Path(cache_root) / f"cache_{scene_name}_radegs_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)

    def _parse_transforms(tf_path: Path, split_prefix: str) -> dict[str, dict[str, Any]]:
        tf = json.loads(resolve_safe_path(tf_path).read_text(encoding="utf-8"))
        fov_x = float(tf["camera_angle_x"])
        fx = 0.5 * float(width) / math.tan(0.5 * fov_x)
        fy = fx
        cx = (float(width) - 1.0) * 0.5
        cy = (float(height) - 1.0) * 0.5
        lookup: dict[str, dict[str, Any]] = {}
        for fr in tf["frames"]:
            stem = Path(str(fr["file_path"])).name
            vname = f"{split_prefix}_{stem}"
            c2w_gl = np.asarray(fr["transform_matrix"], dtype=np.float64)
            c2w_cv = c2w_gl.copy()
            c2w_cv[:3, 1:3] *= -1.0
            w2c_cv = np.linalg.inv(c2w_cv)
            lookup[vname] = {
                "view": vname,
                "extrinsic": w2c_cv,
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "width": width,
                "height": height,
            }
        return lookup

    train_lookup = _parse_transforms(data_safe / "transforms_train.json", "train")
    test_lookup = {} if training_only else _parse_transforms(data_safe / "transforms_test.json", "test")
    chosen_train = select_coverage_aware_build_views(train_lookup, holdout_set=set(), num_views=num_build_views)

    renderer_box: list[Surface3DGSRendererAndDetector | None] = [None]
    train_views: list[MultiModalView] = []
    fg_scales: list[float] = []
    for vname in chosen_train:
        mv, p_v = _render_or_load_cached_view(
            vname, "train", train_lookup[vname], ply_safe, bg_val, cache_dir, code_safe, dev, renderer_box
        )
        train_views.append(mv)
        if p_v is not None:
            fg_scales.append(p_v)

    eval_views: list[MultiModalView] = []
    for ev_name in (() if training_only else eval_view_names):
        if ev_name not in test_lookup:
            continue
        mv_ev, _ = _render_or_load_cached_view(
            ev_name, "test", test_lookup[ev_name], ply_safe, bg_val, cache_dir, code_safe, dev, renderer_box
        )
        eval_views.append(mv_ev)

    p_intrinsic = float(np.median(fg_scales)) if fg_scales else 0.0030
    has_sil = bool(np.median([np.mean(v.alpha < 0.05) for v in train_views]) > 0.02)
    universal_stroke_cal = StrokeCalibrationSpec(
        spacing_px=0.30,
        sigma_perp_px=0.33,
        sigma_para_px=0.68,
        single_stroke_opacity=0.185,
        is_3d_kernel_calibrated=True,
    )
    return MultiModalSceneBundle(
        scene_name=scene_name,
        train_views=train_views,
        eval_views=eval_views,
        parents=[],
        canonical_gaussians_path=None,
        median_pixel_scale=p_intrinsic,
        surface_ply_path=ply_safe,
        has_silhouette_mask=has_sil,
        bg_val=bg_val,
        pregrouped_carriers=None,
        stroke_calibration=universal_stroke_cal,
        v05_stage_label=f"unseen_nerfsynth_radegs_{len(train_views)}v",
        v05_edge_ids=None,
    )


def load_dtu_model_radegs_bundle(
    scene_name: str,
    ply_path: str | Path,
    cameras_json_path: str | Path,
    num_build_views: int = 32,
    eval_view_names: tuple[str, ...] = ("0012", "0036"),
    downsample: int = 2,
    bg_val: float = 0.0,
    device: torch.device | None = None,
    c2l_code_dir: str | Path = "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01",
    cache_root: str | Path = DEFAULT_RADEGS_CACHE_ROOT,
    training_only: bool = False,
) -> MultiModalSceneBundle:
    """Universal zero-v05 loader for any COLMAP / DTU native RaDe-GS checkpoint (`point_cloud.ply` + `cameras.json`)."""
    ply_safe = resolve_safe_path(ply_path)
    cams_safe = resolve_safe_path(cameras_json_path)
    code_safe = resolve_safe_path(c2l_code_dir)
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cache_dir = resolve_safe_path(Path(cache_root) / f"cache_{scene_name}_radegs_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)

    raw_cams = json.loads(cams_safe.read_text(encoding="utf-8"))
    cam_lookup: dict[str, dict[str, Any]] = {}
    ds = max(1, int(downsample))
    for entry in raw_cams:
        im_nm = str(entry["img_name"])
        if im_nm.startswith("._"):
            continue
        vname = f"{int(im_nm):04d}" if im_nm.isdigit() else Path(im_nm).stem
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = np.asarray(entry["rotation"], dtype=np.float64)
        c2w[:3, 3] = np.asarray(entry["position"], dtype=np.float64)
        w2c = np.linalg.inv(c2w)
        w = int(entry["width"]) // ds
        h = int(entry["height"]) // ds
        cam_lookup[vname] = {
            "view": vname,
            "extrinsic": w2c,
            "fx": float(entry["fx"]) / float(ds),
            "fy": float(entry["fy"]) / float(ds),
            "cx": (float(w) - 1.0) * 0.5,
            "cy": (float(h) - 1.0) * 0.5,
            "width": w,
            "height": h,
        }

    eval_set = set(str(x) for x in eval_view_names)
    chosen_train = select_coverage_aware_build_views(cam_lookup, holdout_set=eval_set, num_views=num_build_views)

    renderer_box: list[Surface3DGSRendererAndDetector | None] = [None]
    train_views: list[MultiModalView] = []
    fg_scales: list[float] = []
    for vname in chosen_train:
        mv, p_v = _render_or_load_cached_view(
            vname, "train", cam_lookup[vname], ply_safe, bg_val, cache_dir, code_safe, dev, renderer_box
        )
        train_views.append(mv)
        if p_v is not None:
            fg_scales.append(p_v)

    eval_views: list[MultiModalView] = []
    for ev_name in (() if training_only else eval_view_names):
        if ev_name not in cam_lookup:
            continue
        mv_ev, _ = _render_or_load_cached_view(
            ev_name, "test", cam_lookup[ev_name], ply_safe, bg_val, cache_dir, code_safe, dev, renderer_box
        )
        eval_views.append(mv_ev)

    p_intrinsic = float(np.median(fg_scales)) if fg_scales else 0.0020
    has_sil = bool(np.median([np.mean(v.alpha < 0.05) for v in train_views]) > 0.02)
    universal_stroke_cal = StrokeCalibrationSpec(
        spacing_px=0.30,
        sigma_perp_px=0.33,
        sigma_para_px=0.68,
        single_stroke_opacity=0.185,
        is_3d_kernel_calibrated=True,
    )
    return MultiModalSceneBundle(
        scene_name=scene_name,
        train_views=train_views,
        eval_views=eval_views,
        parents=[],
        canonical_gaussians_path=None,
        median_pixel_scale=p_intrinsic,
        surface_ply_path=ply_safe,
        has_silhouette_mask=has_sil,
        bg_val=bg_val,
        pregrouped_carriers=None,
        stroke_calibration=universal_stroke_cal,
        v05_stage_label=f"unseen_dtu_radegs_{len(train_views)}v",
        v05_edge_ids=None,
    )


def _bilinear_sample_2d(img: np.ndarray, us: np.ndarray, vs: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear sampling of `(H, W)` float array at `(us, vs)`."""
    h, w = img.shape
    x = np.clip(us, 0.0, w - 1.001)
    y = np.clip(vs, 0.0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = x - x0
    wy = y - y0
    return (
        (1.0 - wx) * (1.0 - wy) * img[y0, x0]
        + wx * (1.0 - wy) * img[y0, x1]
        + (1.0 - wx) * wy * img[y1, x0]
        + wx * wy * img[y1, x1]
    )


def _extract_subpixel_2d_chains(
    vw: MultiModalView,
    covered_mask: np.ndarray | None = None,
    cov_tx: np.ndarray | None = None,
    cov_ty: np.ndarray | None = None,
    min_pixels: int = 5,
    clean_surface_filter: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract sub-pixel parabolic-refined 2D chains `(uv_subpixel, normal_2d)` on uncovered edge regions."""
    assert vw.skeleton is not None and vw.depth is not None
    alpha_dil = cv2.dilate((vw.alpha > 0.18).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if clean_surface_filter and vw.depth_jump is not None:
        # Preserve low-contrast outer silhouettes/depth jumps (>0.19) while suppressing smooth-surface specular ripples
        jump_dil = cv2.dilate((vw.depth_jump > 0.015).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        thr_smooth = 0.25 if covered_mask is not None else 0.225
        strength_ok = np.where(jump_dil, vw.edge_strength > 0.19, vw.edge_strength > thr_smooth)
        cand_skel = vw.skeleton & strength_ok & alpha_dil
    else:
        cand_skel = vw.skeleton & (vw.edge_strength > 0.20) & alpha_dil
    raw_chains = trace_2d_skeleton_chains(cand_skel, min_pixels=min_pixels)
    if not raw_chains:
        return []

    cos_cov = math.cos(math.radians(28.0))
    out_chains: list[tuple[np.ndarray, np.ndarray]] = []
    strength = vw.edge_strength

    for ch in raw_chains:
        uv_f = ch.astype(np.float64)
        n_p = len(uv_f)
        tang = np.zeros_like(uv_f)
        k_w = min(2, max(1, n_p // 2))
        if n_p > 2 * k_w:
            tang[k_w:-k_w] = uv_f[2 * k_w :] - uv_f[: -2 * k_w]
            tang[:k_w] = uv_f[k_w] - uv_f[0]
            tang[-k_w:] = uv_f[-1] - uv_f[-1 - k_w]
        else:
            tang[:] = uv_f[-1] - uv_f[0]
        tn = np.linalg.norm(tang, axis=1, keepdims=True)
        tang_u = np.where(tn > 1e-8, tang / np.maximum(tn, 1e-8), np.array([[1.0, 0.0]]))

        # Filter out sub-intervals already covered by parallel-oriented 3D curves in earlier waves
        if covered_mask is not None and cov_tx is not None and cov_ty is not None:
            ci = np.clip(ch[:, 0], 0, vw.width - 1)
            ri = np.clip(ch[:, 1], 0, vw.height - 1)
            dot_c = np.abs(tang_u[:, 0] * cov_tx[ri, ci] + tang_u[:, 1] * cov_ty[ri, ci])
            is_cov = covered_mask[ri, ci] & (dot_c >= cos_cov)
            uncov = ~is_cov
            if int(uncov.sum()) < min_pixels:
                continue
            idx_u = np.flatnonzero(uncov)
            runs = np.split(idx_u, np.flatnonzero(np.diff(idx_u) > 2) + 1)
            sub_slices = [r for r in runs if len(r) >= min_pixels and float(np.mean(uncov[r])) >= 0.60]
        else:
            sub_slices = [np.arange(n_p)]

        for r_idx in sub_slices:
            u0 = uv_f[r_idx, 0]
            v0 = uv_f[r_idx, 1]
            tu = tang_u[r_idx]
            nx = -tu[:, 1]
            ny = tu[:, 0]

            # 1D 3-point parabolic peak localization perpendicular to the 2D edge
            i_c = _bilinear_sample_2d(strength, u0, v0)
            i_m = _bilinear_sample_2d(strength, u0 - nx, v0 - ny)
            i_p = _bilinear_sample_2d(strength, u0 + nx, v0 + ny)
            denom = 2.0 * i_c - i_m - i_p
            valid_peak = (i_c >= np.maximum(i_m, i_p) - 1e-4) & (denom > 1e-4)
            delta = np.where(valid_peak, 0.5 * (i_m - i_p) / np.maximum(denom, 1e-4), 0.0)
            delta = np.clip(delta, -0.48, 0.48)

            uv_sub = np.column_stack([u0 + delta * nx, v0 + delta * ny])
            n2d = np.column_stack([nx, ny])
            out_chains.append((uv_sub, n2d))

    return out_chains


def _lift_chains_from_views(
    views: list[MultiModalView],
    start_pid: int,
    covered_per_view: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    min_pixels: int = 5,
    clean_surface_filter: bool = True,
) -> tuple[list[ParentFragmentChain], int]:
    """Lift sub-pixel 2D chains from `views` using dual-side foreground RaDe-GS ray-plane depth."""
    parents: list[ParentFragmentChain] = []
    pid = start_pid

    for vw in views:
        assert vw.depth is not None and vw.front_depth is not None
        cov_tuple = covered_per_view.get(vw.view_name) if covered_per_view is not None else None
        c_mask = cov_tuple[0] if cov_tuple is not None else None
        c_tx = cov_tuple[1] if cov_tuple is not None else None
        c_ty = cov_tuple[2] if cov_tuple is not None else None

        chains = _extract_subpixel_2d_chains(
            vw,
            covered_mask=c_mask,
            cov_tx=c_tx,
            cov_ty=c_ty,
            min_pixels=min_pixels,
            clean_surface_filter=clean_surface_filter,
        )
        if not chains:
            continue

        R_c2w = vw.c2w[:3, :3]
        fx, fy, cx, cy = float(vw.fx), float(vw.fy), float(vw.cx), float(vw.cy)
        f_mean = math.sqrt(fx * fy)
        h, w = vw.height, vw.width
        depth_map = vw.depth
        front_map = vw.front_depth
        alpha_map = vw.alpha

        for uv_full, n2d_full in chains:
            # Subsample every 2 pixels while preserving exact start, end, and 2D corners
            if len(uv_full) > 5:
                idx_sub = sorted(set(range(0, len(uv_full) - 1, 2)) | {len(uv_full) - 1})
                uv_s = uv_full[idx_sub]
                n2_s = n2d_full[idx_sub]
            else:
                uv_s = uv_full
                n2_s = n2d_full

            m = len(uv_s)
            z_init = np.zeros(m, dtype=np.float64)
            z_sec = np.full(m, np.nan, dtype=np.float64)
            states = np.ones(m, dtype=np.uint8)
            valid_n = np.ones(m, dtype=bool)

            # Dual-side normal offsets (+/- 2.2 px) capture foreground occluder cleanly at silhouette edges!
            for k_i in range(m):
                u_c, v_c = float(uv_s[k_i, 0]), float(uv_s[k_i, 1])
                nx, ny = float(n2_s[k_i, 0]), float(n2_s[k_i, 1])
                probes = [
                    (int(round(u_c)), int(round(v_c))),
                    (int(round(u_c + 2.2 * nx)), int(round(v_c + 2.2 * ny))),
                    (int(round(u_c - 2.2 * nx)), int(round(v_c - 2.2 * ny))),
                ]
                fg_zs: list[float] = []
                alphas_p: list[float] = []
                for pc, pr in probes:
                    pc_c = min(max(pc, 0), w - 1)
                    pr_c = min(max(pr, 0), h - 1)
                    a_v = float(alpha_map[pr_c, pc_c])
                    z_v = float(depth_map[pr_c, pc_c])
                    alphas_p.append(a_v)
                    if a_v > 0.58 and z_v > 0.15 and math.isfinite(z_v):
                        fg_zs.append(z_v)

                if fg_zs:
                    z0 = min(fg_zs)
                    z_max = max(fg_zs)
                    p_loc = z0 / f_mean
                    z_init[k_i] = z0
                    if z_max - z0 > 4.2 * p_loc:
                        z_sec[k_i] = z_max
                        states[k_i] = 2
                    elif min(alphas_p) < 0.78:
                        states[k_i] = 2
                else:
                    ci = min(max(int(round(u_c)), 0), w - 1)
                    ri = min(max(int(round(v_c)), 0), h - 1)
                    patch = front_map[max(0, ri - 3) : min(h, ri + 4), max(0, ci - 3) : min(w, ci + 4)]
                    patch_a = alpha_map[max(0, ri - 3) : min(h, ri + 4), max(0, ci - 3) : min(w, ci + 4)]
                    good = patch[(patch_a > 0.42) & (patch > 0.15) & np.isfinite(patch)]
                    if len(good) == 0:
                        valid_n[k_i] = False
                        continue
                    z_init[k_i] = float(np.percentile(good, 25.0))
                    states[k_i] = 2

            if int(valid_n.sum()) < 3:
                continue

            uv_v = uv_s[valid_n]
            z_v = z_init[valid_n]
            sec_v = z_sec[valid_n]
            st_v = states[valid_n]
            cam_dirs = np.stack([(uv_v[:, 0] - cx) / fx, (uv_v[:, 1] - cy) / fy, np.ones(len(uv_v))], axis=1)
            rays_w = cam_dirs @ R_c2w.T
            pts_3d = vw.cam_center[None, :] + z_v[:, None] * rays_w
            node_px = z_v / f_mean

            parents.append(
                ParentFragmentChain(
                    parent_id=pid,
                    source_view=vw.view_name,
                    cam_center=vw.cam_center.copy(),
                    uv=uv_v,
                    rays=rays_w,
                    fitted_z=z_v,
                    raw_z=z_v.copy(),
                    second_z=sec_v,
                    state=st_v,
                    node_pixel=node_px,
                    points_3d=pts_3d,
                    is_complementary_seed=(covered_per_view is not None),
                )
            )
            pid += 1

    return parents, pid


def _triangulate_and_validate_radegs_parents(
    parents: list[ParentFragmentChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
    num_ray_samples: int = 72,
    clean_surface_filter: bool = True,
) -> tuple[list[CleanedChainSegment], dict[str, Any]]:
    """Multi-view optical ray DP triangulation + visibility-adaptive tangential corroboration filter."""
    if not parents:
        return [], {"input_chains": 0, "valid_segments": 0}

    offsets: list[tuple[int, int]] = []
    pts_all_l: list[np.ndarray] = []
    st_all_l: list[np.ndarray] = []
    cur = 0
    for ch in parents:
        m = len(ch.points_3d)
        offsets.append((cur, cur + m))
        pts_all_l.append(ch.points_3d)
        st_all_l.append(ch.state)
        cur += m

    all_pts = np.concatenate(pts_all_l, axis=0)
    all_state = np.concatenate(st_all_l, axis=0)
    max_fsv = max(1, int(0.10 * evaluator.num_depth_views))

    # Compute initial 3D chain tangents for tangent-aligned multi-view scoring
    all_tng = np.concatenate([_compute_polyline_tangents(ch.points_3d) for ch in parents], axis=0)
    init_q = evaluator.query_points(all_pts, pixel_scale=p_med, tangents_world=all_tng)

    hull_bad = init_q["hull_viol_rate"] > 0.055
    fsv_bad = init_q["free_space_viol"] > max_fsv
    trusted = (all_state == 1) & (~hull_bad) & (~fsv_bad) & (init_q["tang_edge_support_cnt"] >= 3)
    if int(trusted.sum()) >= 32:
        t_pts = all_pts[trusted]
        bbox_min = np.percentile(t_pts, 0.2, axis=0) - 0.08
        bbox_max = np.percentile(t_pts, 99.8, axis=0) + 0.08
    else:
        bbox_min = np.percentile(all_pts, 1.0, axis=0) - 0.10
        bbox_max = np.percentile(all_pts, 99.0, axis=0) + 0.10

    needs_repair = hull_bad | fsv_bad | ((all_state == 2) & (init_q["tang_edge_support_cnt"] < 4))
    for pid_i, ch in enumerate(parents):
        lo, hi = offsets[pid_i]
        if hi - lo >= 2:
            jump = np.abs(np.diff(ch.fitted_z)) > 4.5 * ch.node_pixel[:-1]
            if np.any(jump):
                j_idx = np.flatnonzero(jump)
                needs_repair[lo + j_idx] = True
                needs_repair[lo + j_idx + 1] = True

    repaired_pts = all_pts.copy()
    was_repaired = np.zeros(len(all_pts), dtype=bool)
    flagged = np.flatnonzero(needs_repair)

    if len(flagged) > 0:
        parent_of = np.empty(len(all_pts), dtype=np.int32)
        local_of = np.empty(len(all_pts), dtype=np.int32)
        for pid_i, (lo, hi) in enumerate(offsets):
            parent_of[lo:hi] = pid_i
            local_of[lo:hi] = np.arange(hi - lo, dtype=np.int32)

        cam_o = np.zeros((len(flagged), 3), dtype=np.float64)
        rays_f = np.zeros((len(flagged), 3), dtype=np.float64)
        z_orig = np.zeros(len(flagged), dtype=np.float64)
        z_sec = np.zeros(len(flagged), dtype=np.float64)
        tng_f = all_tng[flagged]

        for k_idx, g_idx in enumerate(flagged):
            ch = parents[parent_of[g_idx]]
            li = local_of[g_idx]
            cam_o[k_idx] = ch.cam_center
            rays_f[k_idx] = ch.rays[li]
            z_orig[k_idx] = ch.fitted_z[li]
            z_sec[k_idx] = ch.second_z[li]

        z_med_fb = float(np.median(z_orig)) if len(z_orig) > 0 else 3.0
        z_lo, z_hi = _ray_aabb_interval(cam_o, rays_f, bbox_min, bbox_max, z_fallback=z_med_fb)
        # Focus dense candidates within +/- 18p around RaDe-GS depth + full ray interval for large occlusion jumps
        z_local = z_orig[:, None] + (p_med * np.linspace(-18.0, 18.0, 37, dtype=np.float64))[None, :]
        z_local = np.clip(z_local, z_lo[:, None], z_hi[:, None])
        z_global = z_lo[:, None] + (z_hi - z_lo)[:, None] * np.linspace(0.0, 1.0, max(16, num_ray_samples - 39))[None, :]
        extra = np.stack(
            [
                np.clip(z_orig, z_lo, z_hi),
                np.where(np.isfinite(z_sec), np.clip(z_sec, z_lo, z_hi), np.clip(z_orig, z_lo, z_hi)),
            ],
            axis=1,
        )
        z_grid = np.concatenate([z_local, z_global, extra], axis=1)
        z_grid.sort(axis=1)

        unary_cost, _ = evaluator.score_ray_candidates(
            cam_o, rays_f, z_grid, pixel_scale=p_med, tangents_3d=tng_f
        )
        # Trust native RaDe-GS ray-plane depth unless multi-view epipolar evidence strongly prefers jump
        unary_cost += 0.045 * np.minimum(np.abs(z_grid - z_orig[:, None]) / max(p_med, 1e-5), 22.0).astype(np.float32)

        flag_pos = np.full(len(all_pts), -1, dtype=np.int32)
        flag_pos[flagged] = np.arange(len(flagged), dtype=np.int32)
        k_tot = z_grid.shape[1]

        for pid_i, ch in enumerate(parents):
            lo, hi = offsets[pid_i]
            f_sl = flag_pos[lo:hi]
            if not np.any(f_sl >= 0):
                continue
            m_len = hi - lo
            c_z = np.repeat(ch.fitted_z[:, None], k_tot, axis=1)
            c_cost = np.zeros((m_len, k_tot), dtype=np.float32)
            for li in range(m_len):
                fp = f_sl[li]
                if fp >= 0:
                    c_z[li] = z_grid[fp]
                    c_cost[li] = unary_cost[fp]
                else:
                    c_cost[li, 1:] = 1e4

            dp = c_cost[0].copy()
            back = np.zeros((m_len, k_tot), dtype=np.int32)
            for li in range(1, m_len):
                p_s = max(float(ch.node_pixel[li]), 1e-5)
                dz_p = np.abs(c_z[li - 1, :, None] - c_z[li, None, :]) / p_s
                trans = 0.50 * np.minimum(dz_p, 7.0).astype(np.float32)
                scores = dp[:, None] + trans
                best_prev = np.argmin(scores, axis=0)
                back[li] = best_prev
                dp = c_cost[li] + scores[best_prev, np.arange(k_tot)]

            curr_k = int(np.argmin(dp))
            chosen_z = np.empty(m_len, dtype=np.float64)
            for li in range(m_len - 1, -1, -1):
                chosen_z[li] = c_z[li, curr_k]
                curr_k = int(back[li, curr_k])

            for li in range(m_len):
                if f_sl[li] >= 0 and abs(chosen_z[li] - ch.fitted_z[li]) > 0.20 * ch.node_pixel[li]:
                    g_i = lo + li
                    repaired_pts[g_i] = ch.cam_center + chosen_z[li] * ch.rays[li]
                    was_repaired[g_i] = True

    # Re-evaluate tangents & visibility-adaptive multi-view corroboration
    rep_tng = np.concatenate(
        [_compute_polyline_tangents(repaired_pts[lo:hi]) for lo, hi in offsets], axis=0
    )
    post_q = evaluator.query_points(repaired_pts, pixel_scale=p_med, tangents_world=rep_tng)

    if clean_surface_filter:
        # Decouple geometric depth-jumps / narrow crevices from open smooth surfaces:
        #   - Silhouettes & narrow crevices keep high-recall 16% support (2..5 views).
        #   - Open smooth interior surfaces require uncapped proportional tangent corroboration (27% of visible views)
        #     plus bounded multi-view tangential reprojection cost (<= 4.35), eliminating moving specular glints.
        vis_cnt = post_q["visible_cnt"]
        tsup_cnt = post_q["tang_edge_support_cnt"]
        esup_cnt = post_q["edge_support_cnt"]
        is_geom_boundary = (post_q["depth_jump_mean"] >= 0.012) | (vis_cnt <= 9)

        req_tsup_b = np.maximum(2, np.minimum(5, np.ceil(0.16 * vis_cnt).astype(np.int32)))
        sup_ok_b = (tsup_cnt >= req_tsup_b) | ((esup_cnt >= req_tsup_b + 1) & (tsup_cnt >= 3))

        min_smooth_sup = min(4, max(2, evaluator.num_depth_views - 1))
        req_tsup_s = np.maximum(min_smooth_sup, np.ceil(0.27 * vis_cnt).astype(np.int32))
        sup_ok_s = (tsup_cnt >= req_tsup_s) & (post_q["tang_edge_cost_mean"] <= 4.35)

        sup_ok = np.where(is_geom_boundary, sup_ok_b, sup_ok_s)
    else:
        req_tsup = np.maximum(2, np.minimum(4, np.floor(0.15 * post_q["visible_cnt"]).astype(np.int32)))
        sup_ok = (post_q["tang_edge_support_cnt"] >= req_tsup) | (
            (post_q["edge_support_cnt"] >= req_tsup + 1) & (post_q["tang_edge_support_cnt"] >= 2)
        )

    valid_node = (
        (post_q["hull_viol_rate"] <= 0.060)
        & (post_q["free_space_viol"] <= max_fsv)
        & sup_ok
        & np.all(repaired_pts >= bbox_min[None, :] - 0.05, axis=1)
        & np.all(repaired_pts <= bbox_max[None, :] + 0.05, axis=1)
    )

    segments: list[CleanedChainSegment] = []
    next_cid = 0
    for pid_i, ch in enumerate(parents):
        lo, hi = offsets[pid_i]
        vmask = valid_node[lo:hi].copy()
        if len(vmask) >= 3:
            for k_i in range(1, len(vmask) - 1):
                if (not vmask[k_i]) and vmask[k_i - 1] and vmask[k_i + 1] and (post_q["hull_viol_rate"][lo + k_i] <= 0.060):
                    vmask[k_i] = True

        pts_c = repaired_pts[lo:hi]
        px_c = ch.node_pixel
        tsup_c = post_q["tang_edge_support_cnt"][lo:hi]
        rep_c = was_repaired[lo:hi]
        dj_c = post_q["depth_jump_mean"][lo:hi]

        idx = 0
        m_len = hi - lo
        while idx < m_len:
            if not vmask[idx]:
                idx += 1
                continue
            r0 = idx
            idx += 1
            while idx < m_len and vmask[idx]:
                if float(np.linalg.norm(pts_c[idx] - pts_c[idx - 1])) > 4.8 * max(float(px_c[idx]), float(px_c[idx - 1])):
                    break
                idx += 1
            if idx - r0 >= 3:
                sl = slice(r0, idx)
                sub_p = pts_c[sl].copy()
                arc_l = float(np.linalg.norm(np.diff(sub_p, axis=0), axis=1).sum())
                if arc_l >= 1.6 * float(np.median(px_c[sl])):
                    vecs = sub_p - ch.cam_center[None, :]
                    rdirs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
                    segments.append(
                        CleanedChainSegment(
                            chain_id=next_cid,
                            parent_id=ch.parent_id,
                            source_view=ch.source_view,
                            cam_center=ch.cam_center.copy(),
                            points_3d=sub_p,
                            tangents_3d=_compute_polyline_tangents(sub_p),
                            ray_dirs=rdirs,
                            node_pixel=px_c[sl].copy(),
                            mv_support_views=tsup_c[sl].copy(),
                            was_repaired=rep_c[sl].copy(),
                            is_silhouette_jump=bool(np.median(dj_c[sl]) > 0.015),
                        )
                    )
                    next_cid += 1

    return segments, {
        "input_chains": len(parents),
        "input_nodes": len(all_pts),
        "repaired_nodes": int(was_repaired.sum()),
        "valid_segments": len(segments),
        "clean_surface_filter": bool(clean_surface_filter),
    }


def _prune_low_purity_interior_ridges(
    ridges: list[ConsolidatedRidgeChain],
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> tuple[list[ConsolidatedRidgeChain], int]:
    """Prune short non-silhouette interior micro-fragments with weak proportional multi-view tangent agreement."""
    if not ridges:
        return [], 0

    offsets: list[tuple[int, int]] = []
    pts_l: list[np.ndarray] = []
    tng_l: list[np.ndarray] = []
    cur = 0
    for r in ridges:
        m = len(r.points_3d)
        offsets.append((cur, cur + m))
        pts_l.append(r.points_3d)
        tng_l.append(_compute_polyline_tangents(r.points_3d))
        cur += m

    q_all = evaluator.query_points(np.concatenate(pts_l, axis=0), pixel_scale=p_med, tangents_world=np.concatenate(tng_l, axis=0))
    kept: list[ConsolidatedRidgeChain] = []
    pruned = 0

    for r_i, r in enumerate(ridges):
        lo, hi = offsets[r_i]
        arc_l = float(np.linalg.norm(np.diff(r.points_3d, axis=0), axis=1).sum())
        dj_med = float(np.median(q_all["depth_jump_mean"][lo:hi]))
        vis_m = np.maximum(q_all["visible_cnt"][lo:hi].astype(np.float64), 1.0)
        tsup_ratio = float(np.median(q_all["tang_edge_support_cnt"][lo:hi] / vis_m))
        tcost_med = float(np.median(q_all["tang_edge_cost_mean"][lo:hi]))

        if (not r.is_silhouette_jump) and (dj_med < 0.012) and (arc_l < 6.0 * p_med):
            if tsup_ratio < 0.30 or tcost_med > 4.10:
                pruned += 1
                continue
        r.ridge_id = len(kept)
        kept.append(r)

    return kept, pruned


def _project_ridges_tangent_coverage(
    ridges: list[ConsolidatedRidgeChain],
    views: list[MultiModalView],
    p_med: float,
    radius_px: int = 2,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Project visible 3D ridges into `views` -> `(covered_mask, tx_map, ty_map)` for tangent-aware blind-spot seeding."""
    if not ridges:
        return {}

    pts_l: list[np.ndarray] = []
    tng_l: list[np.ndarray] = []
    for r in ridges:
        pts_r = r.points_3d
        seg_d = np.linalg.norm(np.diff(pts_r, axis=0), axis=1)
        tot = float(seg_d.sum())
        if tot < 1e-6:
            continue
        n_s = max(3, int(math.ceil(tot / max(0.55 * p_med, 1e-5))) + 1)
        cum = np.concatenate([[0.0], np.cumsum(seg_d)])
        ug = np.linspace(0.0, tot, n_s)
        sp = np.column_stack([np.interp(ug, cum, pts_r[:, d]) for d in range(3)])
        pts_l.append(sp)
        tng_l.append(_compute_polyline_tangents(sp))

    if not pts_l:
        return {}

    P_all = np.concatenate(pts_l, axis=0)
    T_all = np.concatenate(tng_l, axis=0)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1))

    for vw in views:
        h, w = vw.height, vw.width
        R, t = vw.w2c[:3, :3], vw.w2c[:3, 3]
        Xc = P_all @ R.T + t[None, :]
        z = Xc[:, 2]
        in_z = z > 0.2
        if not np.any(in_z):
            continue
        idx_z = np.flatnonzero(in_z)
        xz = Xc[idx_z]
        zz = z[idx_z]
        u = np.rint(vw.fx * (xz[:, 0] / zz) + vw.cx).astype(np.int32)
        v = np.rint(vw.fy * (xz[:, 1] / zz) + vw.cy).astype(np.int32)
        in_im = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx_im = idx_z[in_im]
        u_v, v_v, z_v = u[in_im], v[in_im], zz[in_im]

        if vw.depth is not None:
            surf_z = vw.depth[v_v, u_v]
            vis = (vw.alpha[v_v, u_v] < 0.94) | (surf_z <= 0.15) | (z_v <= surf_z + 5.5 * p_med)
            idx_im, u_v, v_v, z_v = idx_im[vis], u_v[vis], v_v[vis], z_v[vis]

        if len(idx_im) == 0:
            continue

        Tc = T_all[idx_im] @ R.T
        xc_v = Xc[idx_im]
        du = vw.fx * (Tc[:, 0] / z_v - xc_v[:, 0] * Tc[:, 2] / (z_v * z_v))
        dv = vw.fy * (Tc[:, 1] / z_v - xc_v[:, 1] * Tc[:, 2] / (z_v * z_v))
        dn = np.hypot(du, dv)
        du_u = np.where(dn > 1e-6, du / np.maximum(dn, 1e-6), 1.0).astype(np.float32)
        dv_u = np.where(dn > 1e-6, dv / np.maximum(dn, 1e-6), 0.0).astype(np.float32)

        raw_m = np.zeros((h, w), dtype=np.uint8)
        tx_m = np.zeros((h, w), dtype=np.float32)
        ty_m = np.zeros((h, w), dtype=np.float32)
        raw_m[v_v, u_v] = 1
        tx_m[v_v, u_v] = du_u
        ty_m[v_v, u_v] = dv_u

        cov_m = cv2.dilate(raw_m, k_dil) > 0
        _, near_rc = distance_transform_edt(raw_m == 0, return_indices=True)
        tx_prop = tx_m[near_rc[0], near_rc[1]]
        ty_prop = ty_m[near_rc[0], near_rc[1]]
        out[vw.view_name] = (cov_m, tx_prop, ty_prop)

    return out


def _ridges_to_segments_for_merge(ridges: list[ConsolidatedRidgeChain], cam_ref: np.ndarray) -> list[CleanedChainSegment]:
    """Wrap already-consolidated ridges as high-weight `CleanedChainSegment`s for incremental wave merging."""
    segs: list[CleanedChainSegment] = []
    for i, r in enumerate(ridges):
        pts = r.points_3d
        vecs = pts - cam_ref[None, :]
        rdirs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)
        segs.append(
            CleanedChainSegment(
                chain_id=i,
                parent_id=i,
                source_view=r.supporting_views[0] if r.supporting_views else "wave0",
                cam_center=cam_ref.copy(),
                points_3d=pts.copy(),
                tangents_3d=_compute_polyline_tangents(pts),
                ray_dirs=rdirs,
                node_pixel=np.full(len(pts), r.pixel_scale, dtype=np.float64),
                mv_support_views=np.full(len(pts), max(3, int(round(r.confidence))), dtype=np.int32),
                was_repaired=np.zeros(len(pts), dtype=bool),
                is_silhouette_jump=r.is_silhouette_jump,
            )
        )
    return segs


def reconstruct_direct_radegs_ridges(
    bundle: MultiModalSceneBundle,
    device: torch.device,
    wave_sizes: tuple[int, ...] = (12, 12, 12),
    clean_surface_filter: bool = True,
) -> tuple[list[ConsolidatedRidgeChain], GPUViewFieldEvaluator, dict[str, Any]]:
    """Run 3-Wave Coverage-Guided Native CUDA RaDe-GS Multi-View Epipolar Lifting & Consolidation."""
    evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)
    p_med = bundle.median_pixel_scale
    views = bundle.train_views
    n_tot_v = len(views)

    wave_stats: list[dict[str, Any]] = []
    ridges: list[ConsolidatedRidgeChain] = []
    next_pid = 0
    v_cursor = 0

    for w_idx, w_sz in enumerate(wave_sizes):
        if v_cursor >= n_tot_v:
            break
        w_end = n_tot_v if (w_idx == len(wave_sizes) - 1) else min(n_tot_v, v_cursor + w_sz)
        w_views = views[v_cursor:w_end]
        v_cursor = w_end

        cov_map = (
            _project_ridges_tangent_coverage(ridges, w_views, p_med=p_med, radius_px=3 if clean_surface_filter else 2)
            if w_idx > 0 and ridges
            else None
        )
        min_px = 5 if w_idx == 0 else (7 if clean_surface_filter else 6)
        w_parents, next_pid = _lift_chains_from_views(
            w_views,
            start_pid=next_pid,
            covered_per_view=cov_map,
            min_pixels=min_px,
            clean_surface_filter=clean_surface_filter,
        )
        w_segs, tri_st = _triangulate_and_validate_radegs_parents(
            w_parents, evaluator, p_med=p_med, clean_surface_filter=clean_surface_filter
        )

        if w_idx > 0 and ridges and w_segs:
            # Keep only complementary segments genuinely adding new 3D structure (> 2.0p from existing parallel ridges)
            ex_pts = np.concatenate([r.points_3d for r in ridges], axis=0)
            ex_tng = np.concatenate([_compute_polyline_tangents(r.points_3d) for r in ridges], axis=0)
            ex_tree = cKDTree(ex_pts)
            cos_25 = math.cos(math.radians(25.0))
            nov_thr = 2.15 * p_med if clean_surface_filter else 1.85 * p_med
            novel_segs: list[CleanedChainSegment] = []
            for seg in w_segs:
                d_ex, idx_ex = ex_tree.query(seg.points_3d, k=1)
                par_hit = (d_ex <= nov_thr) & (np.abs(np.sum(seg.tangents_3d * ex_tng[idx_ex], axis=1)) >= cos_25)
                if float(np.mean(~par_hit)) >= 0.45:
                    novel_segs.append(seg)
            w_segs = novel_segs

        if not ridges and not w_segs:
            wave_stats.append({"wave": w_idx, "views": len(w_views), **tri_st, "ridges_after_wave": 0})
            continue

        if w_segs:
            anchor_segs = _ridges_to_segments_for_merge(ridges, w_views[0].cam_center) if ridges else []
            combined_segs = anchor_segs + w_segs
            for idx_s, s_obj in enumerate(combined_segs):
                s_obj.chain_id = idx_s
            ridges, scms_st = _consolidate_ray_anisotropic_scms(combined_segs, p_med=p_med, num_scms_iters=5)
            pol_st = _polish_consolidated_ridges_along_view_normal(ridges, evaluator, p_med=p_med)
        else:
            scms_st = {"output_consolidated_ridges": len(ridges)}
            pol_st = {"polished_shifted_nodes": 0}

        wave_stats.append(
            {
                "wave": w_idx,
                "views_used": [v.view_name for v in w_views],
                "triangulation": tri_st,
                "scms": scms_st,
                "polish": pol_st,
                "ridges_after_wave": len(ridges),
            }
        )

    pruned_micro = 0
    if clean_surface_filter and ridges:
        ridges, pruned_micro = _prune_low_purity_interior_ridges(ridges, evaluator, p_med=p_med)

    return ridges, evaluator, {
        "mode": "direct_multiview_radegs_progressive_lifting",
        "clean_surface_filter": bool(clean_surface_filter),
        "num_build_views": n_tot_v,
        "is_native_cuda_radegs": bool(IS_NATIVE_RADEGS),
        "intrinsic_pixel_scale_p": p_med,
        "waves": wave_stats,
        "pruned_interior_micro_ridges": pruned_micro,
        "output_consolidated_ridges": len(ridges),
    }


def build_planb_direct_parametric_network(
    bundle: MultiModalSceneBundle,
    device: torch.device,
    wave_sizes: tuple[int, ...] = (12, 12, 12),
    clean_surface_filter: bool = True,
) -> tuple[CurveNetwork3D, CurveNetwork3D, dict[str, Any]]:
    """End-to-end Plan B: Direct Multi-View RaDe-GS Lifting -> Stage 2-4 + Cole -> L1-L5 Parametric Consolidation.

    Returns `(net_planb_full, net_planb_parametric, diagnostics)`.
    """
    ridges, evaluator, s1_direct_stats = reconstruct_direct_radegs_ridges(
        bundle=bundle,
        device=device,
        wave_sizes=wave_sizes,
        clean_surface_filter=clean_surface_filter,
    )
    curves_s2, carriers_s2, s2_stats = run_stage2_mdl_carrier_cover(ridges, bundle, evaluator)
    net_s3, s3_stats = run_stage3_carrier_topology(curves_s2, carriers_s2, bundle, evaluator)
    net_full, s4_stats = run_stage4_carrier_ba(net_s3, bundle, evaluator, device=device)
    net_full.stroke_calibration = bundle.stroke_calibration

    net_param, cons_stats = consolidate_network_by_cole_levels(net_full, bundle, evaluator)

    diagnostics = {
        "direct_stage1_radegs_lifting": s1_direct_stats,
        "stage2_mdl_carrier_cover": s2_stats,
        "stage3_carrier_topology": s3_stats,
        "stage4_carrier_ba": s4_stats,
        "stage5_progressive_parametric": cons_stats,
    }
    net_full.metadata["planb_diagnostics"] = diagnostics
    net_param.metadata["planb_diagnostics"] = diagnostics
    return net_full, net_param, diagnostics


def build_hybrid_ab_parametric_network(
    trunk_net: CurveNetwork3D,
    direct_bundle: MultiModalSceneBundle,
    device: torch.device,
    coverage_radius_px: int = 3,
    novelty_dist_p: float = 2.4,
) -> tuple[CurveNetwork3D, CurveNetwork3D, dict[str, Any]]:
    """Direction 1 (`Hybrid_AB`): Clean Trunk + Dense Multi-View Native CUDA RaDe-GS Blind-Spot Completion.

    1. Audits `trunk_net` against all 32-36 native CUDA RaDe-GS views to prune any sparse-view occlusion ghosts.
    2. Masks all 2D regions already explained by the verified trunk (`radius_px = 3`, `<= 28 deg`).
    3. Lifts, triangulates, and fits 3D curves ONLY in genuinely uncovered multi-view blind spots (`> novelty_dist_p`).
    4. Merges trunk + blind-spot curves cleanly, re-annotates Cole-2008 categories on the full dense view field,
       and executes `L1-L5` progressive parametric consolidation to weld broken contours seamlessly.
    """
    evaluator = GPUViewFieldEvaluator(direct_bundle.train_views, device=device)
    p_med = direct_bundle.median_pixel_scale
    trunk_work = copy.deepcopy(trunk_net)

    # Step 1: Audit trunk curves against dense 32-36 RaDe-GS depth/hull field to eliminate sparse-view ghosts
    c_ids = sorted(trunk_work.curves.keys())
    c_offsets: list[tuple[int, int, int]] = []
    pts_buf: list[np.ndarray] = []
    tng_buf: list[np.ndarray] = []
    cur = 0
    for cid in c_ids:
        curve = trunk_work.curves[cid]
        n_s = max(8, min(64, int(math.ceil(curve.arc_length() / max(0.8 * p_med, 1e-5))) + 1))
        _, pts_c, d1_c, _ = curve.evaluate(num_samples=n_s)
        dn = np.linalg.norm(d1_c, axis=1, keepdims=True)
        tu = np.where(dn > 1e-9, d1_c / np.maximum(dn, 1e-9), np.array([[1.0, 0.0, 0.0]]))
        c_offsets.append((cid, cur, cur + len(pts_c)))
        pts_buf.append(pts_c)
        tng_buf.append(tu)
        cur += len(pts_c)

    pruned_ghost_trunk = 0
    trunk_ridges: list[ConsolidatedRidgeChain] = []
    surviving_pts_l: list[np.ndarray] = []
    surviving_tng_l: list[np.ndarray] = []

    if pts_buf:
        q_tr = evaluator.query_points(
            np.concatenate(pts_buf, axis=0),
            pixel_scale=p_med,
            tangents_world=np.concatenate(tng_buf, axis=0),
        )
        max_tr_fsv = max(2, int(0.11 * evaluator.num_depth_views))
        for idx_c, (cid, lo, hi) in enumerate(c_offsets):
            pts_c = pts_buf[idx_c]
            tng_c = tng_buf[idx_c]
            if evaluator.num_depth_views >= 8:
                bad_frac = float(
                    np.mean((q_tr["free_space_viol"][lo:hi] > max_tr_fsv) | (q_tr["hull_viol_rate"][lo:hi] > 0.080))
                )
                if bad_frac > 0.45:
                    del trunk_work.curves[cid]
                    pruned_ghost_trunk += 1
                    continue

            curve = trunk_work.curves[cid]
            dj_med = float(np.median(q_tr["depth_jump_mean"][lo:hi]))
            trunk_ridges.append(
                ConsolidatedRidgeChain(
                    ridge_id=len(trunk_ridges),
                    points_3d=pts_c,
                    pixel_scale=p_med,
                    supporting_views=list(curve.supporting_views),
                    source_parent_ids=list(curve.source_parent_ids),
                    is_silhouette_jump=(dj_med > 0.015),
                    confidence=max(3.0, float(curve.confidence)),
                )
            )
            surviving_pts_l.append(pts_c)
            surviving_tng_l.append(tng_c)

        if pruned_ghost_trunk > 0:
            trunk_work.rebuild_node_incidence()

    # Step 2: Project verified trunk into all dense RaDe-GS training views and extract uncovered blind-spot chains
    cov_map = _project_ridges_tangent_coverage(
        trunk_ridges, direct_bundle.train_views, p_med=p_med, radius_px=coverage_radius_px
    )
    blind_parents, _ = _lift_chains_from_views(
        direct_bundle.train_views,
        start_pid=200000,
        covered_per_view=cov_map if cov_map else None,
        min_pixels=7,
        clean_surface_filter=True,
    )
    blind_segs, tri_st = _triangulate_and_validate_radegs_parents(
        blind_parents, evaluator, p_med=p_med, clean_surface_filter=True
    )

    # Step 3: Filter for genuine 3D blind-spot novelty relative to verified trunk
    if surviving_pts_l and blind_segs:
        tr_pts_all = np.concatenate(surviving_pts_l, axis=0)
        tr_tng_all = np.concatenate(surviving_tng_l, axis=0)
        tr_tree = cKDTree(tr_pts_all)
        cos_28 = math.cos(math.radians(28.0))
        novel_blind_segs: list[CleanedChainSegment] = []
        for seg in blind_segs:
            d_tr, idx_tr = tr_tree.query(seg.points_3d, k=1)
            par_cov = (d_tr <= novelty_dist_p * p_med) & (
                np.abs(np.sum(seg.tangents_3d * tr_tng_all[idx_tr], axis=1)) >= cos_28
            )
            if float(np.mean(~par_cov)) >= 0.55:
                novel_blind_segs.append(seg)
        blind_segs = novel_blind_segs

    added_blind_curves = 0
    blind_stage_stats: dict[str, Any] = {"triangulation": tri_st, "novel_blind_segments": len(blind_segs)}

    if blind_segs:
        for idx_s, s_obj in enumerate(blind_segs):
            s_obj.chain_id = idx_s
        blind_ridges, scms_st = _consolidate_ray_anisotropic_scms(blind_segs, p_med=p_med, num_scms_iters=5)
        pol_st = _polish_consolidated_ridges_along_view_normal(blind_ridges, evaluator, p_med=p_med)
        blind_ridges, pruned_b = _prune_low_purity_interior_ridges(blind_ridges, evaluator, p_med=p_med)
        blind_stage_stats.update(
            {"scms": scms_st, "polish": pol_st, "pruned_micro_ridges": pruned_b, "blind_ridges": len(blind_ridges)}
        )

        if blind_ridges:
            b_s2_curves, b_s2_carriers, b_s2_st = run_stage2_mdl_carrier_cover(blind_ridges, direct_bundle, evaluator)
            b_net_s3, b_s3_st = run_stage3_carrier_topology(b_s2_curves, b_s2_carriers, direct_bundle, evaluator)
            b_net_s4, b_s4_st = run_stage4_carrier_ba(b_net_s3, direct_bundle, evaluator, device=device)
            blind_stage_stats.update({"stage2": b_s2_st, "stage3": b_s3_st, "stage4": b_s4_st})

            cid_off = (max(trunk_work.curves.keys()) + 1) if trunk_work.curves else 0
            nid_off = (max(trunk_work.nodes.keys()) + 1) if trunk_work.nodes else 0
            kid_off = (max(trunk_work.carriers.keys()) + 1) if trunk_work.carriers else 0

            for old_nid, node in sorted(b_net_s4.nodes.items()):
                new_node = copy.deepcopy(node)
                new_node.node_id = old_nid + nid_off
                new_node.incident = [(c_i + cid_off, e_i) for c_i, e_i in node.incident]
                trunk_work.nodes[new_node.node_id] = new_node

            for old_kid, car in sorted(b_net_s4.carriers.items()):
                new_car = copy.deepcopy(car)
                new_car.carrier_id = old_kid + kid_off
                new_car.member_curve_ids = [c_i + cid_off for c_i in car.member_curve_ids]
                trunk_work.carriers[new_car.carrier_id] = new_car

            for old_cid, curve in sorted(b_net_s4.curves.items()):
                new_c = copy.deepcopy(curve)
                new_c.curve_id = old_cid + cid_off
                if new_c.start_node_id >= 0:
                    new_c.start_node_id += nid_off
                if new_c.end_node_id >= 0:
                    new_c.end_node_id += nid_off
                if new_c.carrier_id >= 0:
                    new_c.carrier_id += kid_off
                trunk_work.curves[new_c.curve_id] = new_c
                added_blind_curves += 1

            trunk_work.sync_endpoints_from_nodes()
            trunk_work.rebuild_node_incidence()

    # Step 4: Unified ribbon, horizon decoupling & Cole-2008 taxonomy across all dense RaDe-GS views + L1-L5 consolidation
    trunk_work.stroke_calibration = direct_bundle.stroke_calibration
    rib_est = SurfaceRibbonEstimator(bundle=direct_bundle, evaluator=evaluator, device=device)
    rib_stats = rib_est.annotate_network_ribbons(trunk_work)
    hor_stats = decouple_static_vs_horizon_curves(
        net=trunk_work, bundle=direct_bundle, evaluator=evaluator, device=device
    )
    cole_stats = classify_cole_line_categories(
        net=trunk_work, bundle=direct_bundle, evaluator=evaluator, device=device
    )

    net_hybrid_param, cons_stats = consolidate_network_by_cole_levels(trunk_work, direct_bundle, evaluator)

    diagnostics = {
        "mode": "hybrid_ab_trunk_plus_radegs_blindspot_completion",
        "num_dense_radegs_views": len(direct_bundle.train_views),
        "input_trunk_curves": len(c_ids),
        "pruned_ghost_trunk_curves": pruned_ghost_trunk,
        "kept_trunk_curves": len(c_ids) - pruned_ghost_trunk,
        "added_blindspot_curves": added_blind_curves,
        "hybrid_full_curves": len(trunk_work.curves),
        "hybrid_parametric_curves": len(net_hybrid_param.curves),
        "blindspot_pipeline": blind_stage_stats,
        "ribbon_annotation": rib_stats,
        "horizon_decoupling": hor_stats,
        "cole_taxonomy": cole_stats,
        "stage5_progressive_parametric": cons_stats,
    }
    trunk_work.metadata["hybrid_ab_diagnostics"] = diagnostics
    net_hybrid_param.metadata["hybrid_ab_diagnostics"] = diagnostics
    return trunk_work, net_hybrid_param, diagnostics
