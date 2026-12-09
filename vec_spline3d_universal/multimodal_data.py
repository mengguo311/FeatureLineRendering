"""Universal multi-modal scene loader: calibrated views, 2D edge DT/tangent fields, and 3DGS depth/alpha."""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, minimum_filter
from skimage.morphology import skeletonize

from .radegs_backend import RaDeGSSurfaceModel, compute_rade_depth_jump
from .schema import StrokeCalibrationSpec, resolve_safe_path

DEFAULT_RADEGS_CACHE_ROOT = Path(
    "/home/u00134/.gemini/antigravity/scratch/vec_spline3d_universal/outputs/cache_radegs_views"
)

_NBR8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class MultiModalView:
    """Calibrated camera view with 2D edge DT/tangent fields, visual-hull mask, and 3DGS surface depth."""

    view_name: str
    split: str  # "train" or "test"
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    w2c: np.ndarray  # (4, 4) float64
    c2w: np.ndarray  # (4, 4) float64
    cam_center: np.ndarray  # (3,) float64
    alpha: np.ndarray  # (H, W) float32 in [0, 1]
    outside_hull_dt: np.ndarray  # (H, W) float32
    edge_strength: np.ndarray  # (H, W) float32 in [0, 1]
    edge_mask: np.ndarray  # (H, W) bool
    edge_dt: np.ndarray  # (H, W) float32
    edge_tangent_2d: np.ndarray  # (H, W, 2) float32
    skeleton: np.ndarray | None = None
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    front_depth: np.ndarray | None = None
    depth_jump: np.ndarray | None = None
    normal_map: np.ndarray | None = None
    is_original_c2l_build: bool = False
    raster_scale: float = 1.0


@dataclass
class ParentFragmentChain:
    """Single initial 2D-lifted polyline with full ray provenance and per-node depth state."""

    parent_id: int
    source_view: str
    cam_center: np.ndarray  # (3,) float64
    uv: np.ndarray  # (L, 2) float64 [u=col, v=row]
    rays: np.ndarray  # (L, 3) float64 world ray per unit camera_z
    fitted_z: np.ndarray  # (L,) float64
    raw_z: np.ndarray  # (L,) float64
    second_z: np.ndarray  # (L,) float64
    state: np.ndarray  # (L,) uint8
    node_pixel: np.ndarray  # (L,) float64
    points_3d: np.ndarray  # (L, 3) float64
    is_complementary_seed: bool = False


@dataclass
class PregroupedCarrier3D:
    """Single 3D line-kernel carrier imported directly from a 3D line-kernel grouping baseline (e.g. v05)."""

    carrier_id: int
    points_3d: np.ndarray  # (K, 3) float64 world coordinates
    is_active_group: bool
    is_baseline: bool
    reason_code: int  # 0=assigned, 1=insufficient_support, 2=ambiguous_junction, 3=invalid
    num_kernels: int
    num_seedlets: int
    supported_length_p: float
    kind: str


@dataclass
class MultiModalSceneBundle:
    """Complete multi-modal input bundle for any line-kernel, C2L, or 3DGS scene."""

    scene_name: str
    train_views: list[MultiModalView]
    eval_views: list[MultiModalView]
    parents: list[ParentFragmentChain]
    canonical_gaussians_path: Path | None
    median_pixel_scale: float
    surface_ply_path: Path | None = None
    has_silhouette_mask: bool = True
    bg_val: float = 1.0
    pregrouped_carriers: list[PregroupedCarrier3D] | None = None
    stroke_calibration: StrokeCalibrationSpec | None = None
    v05_stage_label: str | None = None
    v05_edge_ids: np.ndarray | None = None


def trace_2d_skeleton_chains(skel: np.ndarray, min_pixels: int = 7) -> list[np.ndarray]:
    """Trace ordered 8-connected (col=u, row=v) chains from a binary 1-px skeleton image."""
    h, w = skel.shape
    mask = skel.astype(np.uint8)
    if mask.sum() < min_pixels:
        return []

    kern = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(mask, cv2.CV_16U, kern, borderType=cv2.BORDER_CONSTANT) * mask

    visited = np.zeros((h, w), dtype=bool)
    chains: list[np.ndarray] = []

    ys, xs = np.where(mask > 0)
    degs_at = deg[ys, xs]
    order = np.argsort(np.where(degs_at == 1, 0, np.where(degs_at >= 3, 1, 2)))

    for idx in order:
        r0, c0 = int(ys[idx]), int(xs[idx])
        if visited[r0, c0] and deg[r0, c0] == 2:
            continue
        if deg[r0, c0] == 0:
            visited[r0, c0] = True
            continue

        for dr, dc in _NBR8:
            nr, nc = r0 + dr, c0 + dc
            if not (0 <= nr < h and 0 <= nc < w) or mask[nr, nc] == 0 or visited[nr, nc]:
                continue

            pts = [(c0, r0), (nc, nr)]
            visited[r0, c0] = True
            visited[nr, nc] = True

            cr, cc = nr, nc
            while deg[cr, cc] == 2:
                nxt = None
                for dr2, dc2 in _NBR8:
                    rr, cc2 = cr + dr2, cc + dc2
                    if 0 <= rr < h and 0 <= cc2 < w and mask[rr, cc2] > 0 and not visited[rr, cc2]:
                        nxt = (rr, cc2)
                        break
                if nxt is None:
                    for dr2, dc2 in _NBR8:
                        rr, cc2 = cr + dr2, cc + dc2
                        if (
                            0 <= rr < h
                            and 0 <= cc2 < w
                            and mask[rr, cc2] > 0
                            and deg[rr, cc2] >= 3
                            and (cc2, rr) != pts[-2]
                        ):
                            pts.append((cc2, rr))
                            break
                    break
                cr, cc = nxt
                visited[cr, cc] = True
                pts.append((cc, cr))

            if len(pts) >= min_pixels:
                chains.append(np.array(pts, dtype=np.int32))
            if deg[r0, c0] <= 2:
                break

    return chains


def _compute_edge_dt_and_tangent(edge_strength: np.ndarray, edge_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2D Euclidean distance transform to edge_mask and propagate unit 2D edge tangents."""
    h, w = edge_strength.shape
    if not np.any(edge_mask):
        return (
            np.full((h, w), 50.0, dtype=np.float32),
            np.zeros((h, w, 2), dtype=np.float32),
        )

    smooth = gaussian_filter(edge_strength.astype(np.float32), sigma=1.0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    tx = -gy
    ty = gx
    nrm = np.hypot(tx, ty)
    valid = nrm > 1e-6
    tx_u = np.where(valid, tx / np.maximum(nrm, 1e-6), 1.0).astype(np.float32)
    ty_u = np.where(valid, ty / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)

    dt, nearest_idx = distance_transform_edt(~edge_mask, return_indices=True)
    rr, cc = nearest_idx[0], nearest_idx[1]
    tang = np.stack([tx_u[rr, cc], ty_u[rr, cc]], axis=-1)
    return dt.astype(np.float32), tang.astype(np.float32)


def _compute_foreground_depth(depth: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    valid_fg = (alpha > 0.55) & np.isfinite(depth) & (depth > 0.15)
    sentinel = np.where(valid_fg, depth, 1e6).astype(np.float32)
    min_3x3 = minimum_filter(sentinel, size=3)
    min_5x5 = minimum_filter(sentinel, size=5)
    out = np.where(min_3x3 < 9e5, min_3x3, np.where(min_5x5 < 9e5, min_5x5, depth))
    return out.astype(np.float32)


def _compute_depth_normals_and_jumps(
    depth: np.ndarray, alpha: np.ndarray, fx: float, fy: float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray]:
    h, w = depth.shape
    z = np.where((alpha > 0.3) & np.isfinite(depth) & (depth > 0.1), depth, 0.0).astype(np.float32)
    dz_dx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dz_dy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    rel_jump = np.hypot(dz_dx, dz_dy) / np.maximum(z, 0.25)
    rel_jump = np.where(alpha > 0.3, rel_jump, 0.0).astype(np.float32)

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    X = (uu - float(cx)) * z / float(fx)
    Y = (vv - float(cy)) * z / float(fy)
    pts = np.stack([X, Y, z], axis=-1)
    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = 0.5 * (pts[:, 2:] - pts[:, :-2])
    dy[1:-1, :] = 0.5 * (pts[2:, :] - pts[:-2, :])
    normals = np.cross(dx, dy)
    n_len = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = np.where((n_len > 1e-8) & (alpha[..., None] > 0.3), normals / np.maximum(n_len, 1e-8), 0.0)
    flip = normals[..., 2] > 0
    normals[flip] *= -1.0
    return normals.astype(np.float32), rel_jump


class Surface3DGSRendererAndDetector:
    """Fast GPU native CUDA RaDe-GS renderer + multi-scale C2L50 edge detector."""

    def __init__(self, ply_path: Path, c2l_code_dir: Path, device: torch.device) -> None:
        self.device = device
        ply_safe = resolve_safe_path(ply_path)
        code_safe = resolve_safe_path(c2l_code_dir)
        if str(code_safe) not in sys.path:
            sys.path.insert(0, str(code_safe))
        import boundary  # type: ignore

        self._boundary = boundary
        self.rade_model = RaDeGSSurfaceModel(ply_safe, device=device, include_sh=True, build_surfel_tree=False)

    @torch.no_grad()
    def render_geometry_only(
        self, w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float, w: int, h: int
    ) -> dict[str, np.ndarray]:
        geom = self.rade_model.render_geometry(w2c, fx, fy, cx, cy, w, h)
        return {
            "alpha": geom.alpha,
            "depth": geom.front_skin_depth,
            "middepth": geom.middepth,
            "normal_world": geom.normal_world,
            "depth_jump": geom.depth_jump,
            "distortion": geom.distortion,
        }

    @torch.no_grad()
    def render_and_detect(
        self, w2c: np.ndarray, fx: float, fy: float, cx: float, cy: float, w: int, h: int, bg_val: float = 1.0
    ) -> dict[str, np.ndarray]:
        rgb, geom = self.rade_model.render_rgb_and_geometry(w2c, fx, fy, cx, cy, w, h, bg_val=bg_val)
        f_det = self._boundary.analyze(rgb, dict(scales=[1.4, 2.8, 5.6]))
        soft = np.maximum(f_det["structural"], 0.5 * f_det["detail"])
        darkness = np.clip(1.0 - self._boundary.ink(soft, gain=1, sigma=0.5)[..., 0], 0.0, 1.0).astype(np.float32)
        marked = darkness > 0.2
        skel = skeletonize(marked)
        return {
            "rgb": rgb,
            "alpha": geom.alpha,
            "depth": geom.front_skin_depth,
            "normal_world": geom.normal_world,
            "depth_jump": geom.depth_jump,
            "darkness": darkness,
            "marked": marked,
            "skeleton": skel,
        }


def load_c2l_registry_scene_bundle(
    scene_name: str,
    num_extra_train_views: int = 16,
    device: torch.device | None = None,
    c2l_root: str | Path = "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/c2l50_multiview05_v01",
    c2l_code_dir: str | Path = "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01",
    cache_root: str | Path = DEFAULT_RADEGS_CACHE_ROOT,
) -> MultiModalSceneBundle:
    """Load any scene registered in C2L50 REGISTRY.json with unified native CUDA RaDe-GS geometry."""
    c2l = resolve_safe_path(c2l_root)
    reg_all = json.loads((c2l / "REGISTRY.json").read_text(encoding="utf-8"))["scenes"]
    if scene_name not in reg_all:
        raise ValueError(f"Unknown C2L registry scene: {scene_name}")
    reg = reg_all[scene_name]

    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ply_path = resolve_safe_path(reg["model"])
    default_white_bg = "nerf_synthetic" in str(reg.get("dataset", reg.get("model", ""))).lower()
    bg_val = 1.0 if bool(reg.get("white_background", default_white_bg)) else 0.0

    eff_cache_base = DEFAULT_RADEGS_CACHE_ROOT if "vec_spline3d_v01" in str(cache_root) else Path(cache_root)
    cache_dir = resolve_safe_path(eff_cache_base / f"cache_{scene_name}_radegs_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)

    full_dir = c2l / f"arms/C/scenes/{scene_name}/full"
    inp_dir = c2l / f"scenes/{scene_name}/inputs"
    det_dir = c2l / f"scenes/{scene_name}/detector"

    cam_lookup = {str(c["view"]): c for c in reg["cameras"]}
    build_set = set(str(v) for v in reg["build_views"])
    eval_set = set(str(v) for v in reg["eval_views"])
    gs_ho = reg.get("GS_holdout", [])
    holdout_set = eval_set | (set(str(v) for v in gs_ho) if isinstance(gs_ho, (list, tuple, set)) else set())

    renderer_det: Surface3DGSRendererAndDetector | None = (
        Surface3DGSRendererAndDetector(ply_path, Path(c2l_code_dir), device=dev) if ply_path.is_file() else None
    )

    train_views: list[MultiModalView] = []
    eval_views: list[MultiModalView] = []
    loaded_train_names: set[str] = set()

    for npz_file in sorted(inp_dir.glob("*.npz")):
        vname = npz_file.stem
        if vname not in cam_lookup:
            continue
        is_build = vname in build_set
        is_eval = vname in eval_set
        if not (is_build or is_eval):
            continue

        det_file = det_dir / f"{vname}.npz"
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
            distance_transform_edt(alpha < 0.05).astype(np.float32) if has_bg else np.zeros_like(alpha, dtype=np.float32)
        )

        # Upgrade all training build views to exact native CUDA RaDe-GS ray-plane median depth & world normals!
        if is_build and renderer_det is not None:
            g_rade = renderer_det.render_geometry_only(
                w2c,
                float(meta["fx"]),
                float(meta["fy"]),
                float(meta["cx"]),
                float(meta["cy"]),
                int(meta["width"]),
                int(meta["height"]),
            )
            depth = g_rade["depth"]
            alpha_d = g_rade["alpha"]
            front_d = _compute_foreground_depth(depth, alpha_d)
            normals = g_rade["normal_world"]
            depth_jump = g_rade["depth_jump"]
        else:
            front_d = _compute_foreground_depth(depth, alpha)
            normals_cam, depth_jump = _compute_depth_normals_and_jumps(
                depth, alpha, float(meta["fx"]), float(meta["fy"]), float(meta["cx"]), float(meta["cy"])
            )
            normals = np.einsum("ij,hwj->hwi", c2w[:3, :3].astype(np.float32), normals_cam).astype(np.float32)

        mv = MultiModalView(
            view_name=vname,
            split="train" if is_build else "test",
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
            is_original_c2l_build=is_build,
        )
        if is_build:
            train_views.append(mv)
            loaded_train_names.add(vname)
        else:
            eval_views.append(mv)

    if num_extra_train_views > 0:
        cand_names = sorted(k for k in cam_lookup.keys() if k not in loaded_train_names and k not in holdout_set)
        selected_centers = [v.cam_center for v in train_views]
        chosen_extra: list[str] = []
        remaining = list(cand_names)
        while remaining and len(chosen_extra) < num_extra_train_views:
            best_name = None
            best_min_d = -1.0
            for cname in remaining:
                c_pos = np.linalg.inv(np.asarray(cam_lookup[cname]["extrinsic"], dtype=np.float64))[:3, 3]
                min_d = min(float(np.linalg.norm(c_pos - sc)) for sc in selected_centers) if selected_centers else 1.0
                if min_d > best_min_d:
                    best_min_d = min_d
                    best_name = cname
            assert best_name is not None
            chosen_extra.append(best_name)
            remaining.remove(best_name)
            selected_centers.append(np.linalg.inv(np.asarray(cam_lookup[best_name]["extrinsic"], dtype=np.float64))[:3, 3])

        for vname in chosen_extra:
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

    node_depth_cache: dict[str, dict[str, np.ndarray]] = {}
    for nd_path in sorted((full_dir / "depth_graph").glob("*_NODE_DEPTH.npz")):
        vprefix = nd_path.name.replace("_NODE_DEPTH.npz", "")
        with np.load(nd_path, allow_pickle=False) as z_nd:
            node_depth_cache[vprefix] = {
                "state": np.array(z_nd["state"], dtype=np.uint8),
                "raw_z": np.array(z_nd["raw_z"], dtype=np.float64),
                "second_z": np.array(z_nd["second_z"], dtype=np.float64),
            }

    with np.load(full_dir / "SHARED_CONTROL_AND_SAMPLING.npz", allow_pickle=False) as scs:
        scs_control = np.array(scs["control"], dtype=np.float64)
        scs_rays = np.array(scs["rays"], dtype=np.float64)
        scs_node_px = np.array(scs["node_pixel"], dtype=np.float64)
        scs_offsets = np.array(scs["parent_control_offsets"], dtype=np.int64)

    parents_raw = json.loads((full_dir / "parents.json").read_text(encoding="utf-8"))
    parent_chains: list[ParentFragmentChain] = []
    for pid, prow in enumerate(parents_raw):
        lo, hi = int(scs_offsets[pid, 0]), int(scs_offsets[pid, 1])
        vname = str(prow["view"])
        w2c = np.asarray(cam_lookup[vname]["extrinsic"], dtype=np.float64)
        cam_center = np.linalg.inv(w2c)[:3, 3]
        pts = scs_control[lo:hi].copy()
        rays = scs_rays[lo:hi].copy()
        node_px = scs_node_px[lo:hi].copy()
        uv = np.asarray(prow["uv"], dtype=np.float64)
        ray_sq = np.sum(rays * rays, axis=1)
        z_cam = np.sum((pts - cam_center[None, :]) * rays, axis=1) / np.maximum(ray_sq, 1e-12)

        node_ids = np.asarray(prow["node_ids"], dtype=np.int64)
        nd_info = node_depth_cache.get(vname)
        if nd_info is not None and len(node_ids) == len(pts):
            st = nd_info["state"][node_ids]
            raw_z = nd_info["raw_z"][node_ids]
            sec_z = nd_info["second_z"][node_ids]
        else:
            st = np.ones(len(pts), dtype=np.uint8)
            raw_z = z_cam.copy()
            sec_z = np.full(len(pts), np.nan, dtype=np.float64)

        parent_chains.append(
            ParentFragmentChain(
                parent_id=pid,
                source_view=vname,
                cam_center=cam_center,
                uv=uv,
                rays=rays,
                fitted_z=z_cam,
                raw_z=raw_z,
                second_z=sec_z,
                state=st,
                node_pixel=node_px,
                points_3d=pts,
                is_complementary_seed=False,
            )
        )

    has_sil = bool(np.median([np.mean(v.alpha < 0.05) for v in train_views]) > 0.02)
    return MultiModalSceneBundle(
        scene_name=scene_name,
        train_views=train_views,
        eval_views=eval_views,
        parents=parent_chains,
        canonical_gaussians_path=full_dir / "gaussians.npz",
        median_pixel_scale=float(np.median(scs_node_px)),
        surface_ply_path=ply_path,
        has_silhouette_mask=has_sil,
        bg_val=bg_val,
    )


V05_CANONICAL_UNIT_MAP: dict[str, tuple[str, str]] = {
    "scan24": ("unit_018", "M5_MERGE_ONLY"),
    "ficus": ("unit_019", "M5_MERGE_ONLY"),
    "scan65": ("unit_017", "M4_MERGE_ONLY"),
}


def _calibrate_stroke_spec_from_v05(
    gaussians_npz: Path,
    reps_npz: Path,
    carriers_npz: Path,
    edge_ids: np.ndarray,
    p_scale: float,
) -> StrokeCalibrationSpec:
    """Derive sub-pixel Gaussian stroke width, spacing, and Beer-Lambert single-stroke opacity from baseline kernels."""
    with np.load(resolve_safe_path(gaussians_npz), allow_pickle=False) as gz:
        cov = np.asarray(gz["covariance"], dtype=np.float64)
        opac = np.asarray(gz["opacity"], dtype=np.float64)
    with np.load(resolve_safe_path(reps_npz), allow_pickle=False) as rz:
        valid_k = np.asarray(rz["valid_kernel"], dtype=bool)
        r_cnt = np.asarray(rz["count"], dtype=np.int32)
        r_len = np.asarray(rz["length"], dtype=np.float64)

    stride = max(1, len(cov) // 6000)
    cov_sub = cov[::stride]
    if cov_sub.ndim == 2 and cov_sub.shape[1] == 6:
        c3 = np.zeros((len(cov_sub), 3, 3), dtype=np.float64)
        c3[:, 0, 0] = cov_sub[:, 0]
        c3[:, 0, 1] = c3[:, 1, 0] = cov_sub[:, 1]
        c3[:, 0, 2] = c3[:, 2, 0] = cov_sub[:, 2]
        c3[:, 1, 1] = cov_sub[:, 3]
        c3[:, 1, 2] = c3[:, 2, 1] = cov_sub[:, 4]
        c3[:, 2, 2] = cov_sub[:, 5]
    else:
        c3 = cov_sub
    evals = np.linalg.eigvalsh(c3)
    stds_p = np.sqrt(np.maximum(evals, 0.0)) / max(p_scale, 1e-8)
    sigma_perp_p = float(np.clip(np.median(0.5 * (stds_p[:, 0] + stds_p[:, 1])), 0.25, 0.45))
    sigma_para_p = float(np.clip(np.median(stds_p[:, 2]), 0.50, 0.90))

    op_med = float(np.median(opac[valid_k])) if np.any(valid_k) else float(np.median(opac))
    valid_r = r_cnt >= 2
    spacing_p = (
        float(np.clip(np.median((r_len[valid_r] / np.maximum(r_cnt[valid_r] - 1, 1)) / max(p_scale, 1e-8)), 0.24, 0.42))
        if np.any(valid_r)
        else 0.32
    )

    with np.load(resolve_safe_path(carriers_npz), allow_pickle=False) as cz:
        ro = np.asarray(cz["row_offsets"], dtype=np.int64)
        rows = np.asarray(cz["rows"], dtype=np.int64)
        io = np.asarray(cz["interval_offsets"], dtype=np.int64)
        ivs = np.asarray(cz["supported_intervals"], dtype=np.float64)

    mults: list[float] = []
    for k in range(len(ro) - 1):
        rk = rows[ro[k] : ro[k + 1]]
        if len(rk) < 6 or edge_ids[rk[0]] < 0:
            continue
        iv_k = ivs[io[k] : io[k + 1]]
        sup_p = float(np.diff(iv_k, axis=1).sum()) / max(p_scale, 1e-8) if len(iv_k) else 0.0
        if sup_p >= 4.0:
            mults.append((len(rk) * spacing_p) / sup_p)
    m_med = float(np.clip(np.median(mults) if mults else 1.55, 1.25, 1.85))
    single_opac = float(np.clip(1.0 - ((1.0 - op_med) ** m_med), 0.14, 0.24))

    return StrokeCalibrationSpec(
        spacing_px=spacing_p,
        sigma_perp_px=sigma_perp_p,
        sigma_para_px=sigma_para_p,
        single_stroke_opacity=single_opac,
        is_3d_kernel_calibrated=True,
    )


def load_line_kernel_v05_scene_bundle(
    scene_name: str,
    num_extra_eval_field_views: int = 16,
    device: torch.device | None = None,
    v05_root: str | Path = "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/line_kernel_edge_growth_v05_20261031",
    c2l_root: str | Path = "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/c2l50_multiview05_v01",
    c2l_code_dir: str | Path = "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01",
    cache_root: str | Path = DEFAULT_RADEGS_CACHE_ROOT,
) -> MultiModalSceneBundle:
    """Load `origin/line-kernel-edge-growth-v05` dedicated 3D line-Gaussian carriers & calibrated views cleanly."""
    v05_base = resolve_safe_path(v05_root)
    if scene_name in V05_CANONICAL_UNIT_MAP:
        unit_name, stage_dir_name = V05_CANONICAL_UNIT_MAP[scene_name]
    else:
        raise ValueError(f"Scene '{scene_name}' is not in line-kernel-edge-growth-v05 ({list(V05_CANONICAL_UNIT_MAP)})")

    unit_dir = resolve_safe_path(v05_base / "units" / unit_name)
    cfg = json.loads((unit_dir / "CONFIG.json").read_text(encoding="utf-8"))
    p_scale = float(cfg["p"])
    gaussians_path = resolve_safe_path(cfg["gaussians"])
    reps_path = resolve_safe_path(cfg["representatives"])
    stage_dir = resolve_safe_path(unit_dir / "scenes" / scene_name / "stages" / stage_dir_name)
    carriers_path = resolve_safe_path(stage_dir / "CARRIERS.npz")
    membership_path = resolve_safe_path(stage_dir / "MEMBERSHIP.npz")

    # Reuse the calibrated multi-view 2D edge/depth/hull fields (strictly excluding held-out views),
    # while replacing noisy monocular 2D skeleton chains with v05's verified 3D line-kernel carriers!
    base_bundle = load_c2l_registry_scene_bundle(
        scene_name=scene_name,
        num_extra_train_views=num_extra_eval_field_views,
        device=device,
        c2l_root=c2l_root,
        c2l_code_dir=c2l_code_dir,
        cache_root=cache_root,
    )

    # Ensure v05 fixed cameras appear first in eval_views in exact canonical order
    v05_view_order = [str(v) for v in cfg.get("views", [])]
    eval_by_name = {v.view_name: v for v in base_bundle.eval_views}
    ordered_eval = [eval_by_name[vn] for vn in v05_view_order if vn in eval_by_name]
    for v in base_bundle.eval_views:
        if v.view_name not in v05_view_order:
            ordered_eval.append(v)

    with np.load(membership_path, allow_pickle=False) as mz:
        edge_ids = np.array(mz["edge_id"], dtype=np.int64)
        reason_codes = np.array(mz["reason_code"], dtype=np.uint8)

    with np.load(carriers_path, allow_pickle=False) as cz:
        c_ids = np.asarray(cz["carrier_id"], dtype=np.int64)
        c_valid = np.asarray(cz["valid"], dtype=bool)
        c_base = np.asarray(cz["baseline"], dtype=bool)
        c_kind = np.asarray(cz["kind"])
        ko = np.asarray(cz["knot_offsets"], dtype=np.int64)
        knots = np.asarray(cz["knots"], dtype=np.float64)
        ro = np.asarray(cz["row_offsets"], dtype=np.int64)
        rows = np.asarray(cz["rows"], dtype=np.int64)
        so = np.asarray(cz["seed_offsets"], dtype=np.int64)
        io = np.asarray(cz["interval_offsets"], dtype=np.int64)
        ivs = np.asarray(cz["supported_intervals"], dtype=np.float64)

    pregrouped: list[PregroupedCarrier3D] = []
    for k in range(len(c_ids)):
        rk = rows[ro[k] : ro[k + 1]]
        qk = knots[ko[k] : ko[k + 1]]
        if len(rk) == 0 or len(qk) < 2:
            continue
        is_active = bool(edge_ids[rk[0]] >= 0)
        if not (bool(c_valid[k]) or bool(c_base[k]) or is_active):
            continue
        iv_k = ivs[io[k] : io[k + 1]]
        sup_len_p = float(np.diff(iv_k, axis=1).sum()) / max(p_scale, 1e-8) if len(iv_k) else 0.0
        rc_val = int(reason_codes[rk[0]])
        pregrouped.append(
            PregroupedCarrier3D(
                carrier_id=int(c_ids[k]),
                points_3d=qk.copy(),
                is_active_group=is_active,
                is_baseline=bool(c_base[k]),
                reason_code=rc_val,
                num_kernels=int(len(rk)),
                num_seedlets=int(so[k + 1] - so[k]),
                supported_length_p=sup_len_p,
                kind=str(c_kind[k]),
            )
        )

    stroke_cal = _calibrate_stroke_spec_from_v05(
        gaussians_npz=gaussians_path,
        reps_npz=reps_path,
        carriers_npz=carriers_path,
        edge_ids=edge_ids,
        p_scale=p_scale,
    )

    return MultiModalSceneBundle(
        scene_name=scene_name,
        train_views=base_bundle.train_views,
        eval_views=ordered_eval,
        parents=[],  # Zero noisy monocular 2D skeleton chains!
        canonical_gaussians_path=gaussians_path,
        median_pixel_scale=p_scale,
        surface_ply_path=base_bundle.surface_ply_path,
        has_silhouette_mask=base_bundle.has_silhouette_mask,
        bg_val=base_bundle.bg_val,
        pregrouped_carriers=pregrouped,
        stroke_calibration=stroke_cal,
        v05_stage_label=f"{unit_name}_{stage_dir_name.split('_')[0]}",
        v05_edge_ids=edge_ids,
    )


def load_synthetic_3dgs_scene_bundle(
    scene_name: str,
    num_base_views: int = 8,
    num_extra_views: int = 16,
    device: torch.device | None = None,
    foundation_root: str | Path = "/home/u00134/3dgs_line/tier1/out/multiscene_foundation/training",
    cglib_root: str | Path = "/home/u00134/cglib/data/full",
    c2l_code_dir: str | Path = "/home/u00134/3dgs_line/gaer_rade_depth_lift_v01/reproduction/radegs_c2l50_multiview05_v01",
    cache_root: str | Path = DEFAULT_RADEGS_CACHE_ROOT,
) -> tuple[MultiModalSceneBundle, dict[str, np.ndarray]]:
    """End-to-end loader for 3DGS models ('drums', 'chair', etc.) with native CUDA RaDe-GS geometry."""
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ply_path = resolve_safe_path(
        Path(foundation_root) / f"{scene_name}/seed_1729/checkpoints/point_cloud/iteration_30000/point_cloud.ply"
    )
    scene_data_dir = resolve_safe_path(Path(cglib_root) / scene_name)
    eff_cache_base = DEFAULT_RADEGS_CACHE_ROOT if "vec_spline3d_v01" in str(cache_root) else Path(cache_root)
    cache_dir = resolve_safe_path(eff_cache_base / f"cache_{scene_name}_radegs_v1")
    cache_dir.mkdir(parents=True, exist_ok=True)

    gl_flip = np.diag([1.0, -1.0, -1.0, 1.0])
    cam_lookup: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "test"):
        tf_doc = json.loads(resolve_safe_path(scene_data_dir / f"transforms_{split_name}.json").read_text(encoding="utf-8"))
        fov_x = float(tf_doc["camera_angle_x"])
        w = h = 800
        fx = fy = 0.5 * w / math.tan(0.5 * fov_x)
        for frame in tf_doc["frames"]:
            stem = Path(frame["file_path"]).name
            vname = f"{split_name}_{stem}"
            c2w_gl = np.asarray(frame["transform_matrix"], dtype=np.float64)
            c2w = c2w_gl @ gl_flip
            w2c = np.linalg.inv(c2w)
            cam_lookup[vname] = {
                "view": vname,
                "split": split_name,
                "width": w,
                "height": h,
                "fx": fx,
                "fy": fy,
                "cx": 399.5,
                "cy": 399.5,
                "extrinsic": w2c,
                "c2w": c2w,
                "cam_center": c2w[:3, 3].copy(),
                "file_path": str(scene_data_dir / f"{frame['file_path']}.png"),
            }

    train_cands = sorted(k for k, v in cam_lookup.items() if v["split"] == "train")
    chosen_train = [train_cands[0]]
    rem_train = train_cands[1:]
    tot_train_needed = num_base_views + num_extra_views
    while rem_train and len(chosen_train) < tot_train_needed:
        best_k = max(
            rem_train,
            key=lambda k: min(float(np.linalg.norm(cam_lookup[k]["cam_center"] - cam_lookup[s]["cam_center"])) for s in chosen_train),
        )
        chosen_train.append(best_k)
        rem_train.remove(best_k)

    eval_names = [k for k in ("test_r_1", "test_r_7", "test_r_14", "test_r_79", "test_r_99") if k in cam_lookup]
    renderer_det: Surface3DGSRendererAndDetector | None = None

    def _load_or_render_view(vname: str, is_train: bool, is_base: bool) -> MultiModalView:
        nonlocal renderer_det
        meta = cam_lookup[vname]
        w2c, c2w = meta["extrinsic"], meta["c2w"]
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
                bg_val=1.0,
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

        if is_train and Path(meta["file_path"]).is_file():
            gt_rgba = np.asarray(Image.open(resolve_safe_path(meta["file_path"])).convert("RGBA"), dtype=np.uint8)
            gt_alpha = gt_rgba[..., 3].astype(np.float32) / 255.0
            hull_alpha = np.minimum(alpha, gt_alpha)
        elif (not is_train) and Path(meta["file_path"]).is_file():
            gt_rgba = np.asarray(Image.open(resolve_safe_path(meta["file_path"])).convert("RGBA"), dtype=np.uint8)
            gt_a = gt_rgba[..., 3:4].astype(np.float32) / 255.0
            rgb = (gt_rgba[..., :3].astype(np.float32) / 255.0) * gt_a + (1.0 - gt_a)
            hull_alpha = gt_a[..., 0]
        else:
            hull_alpha = alpha

        edge_mask = skeleton | (marked & (darkness > 0.22))
        edge_dt, edge_tang = _compute_edge_dt_and_tangent(darkness, edge_mask)
        outside_dt = distance_transform_edt(hull_alpha < 0.05).astype(np.float32)
        front_d = _compute_foreground_depth(depth, alpha)
        depth_jump = compute_rade_depth_jump(depth, alpha)
        return MultiModalView(
            view_name=vname,
            split="train" if is_train else "test",
            width=int(meta["width"]),
            height=int(meta["height"]),
            fx=float(meta["fx"]),
            fy=float(meta["fy"]),
            cx=float(meta["cx"]),
            cy=float(meta["cy"]),
            w2c=w2c,
            c2w=c2w,
            cam_center=meta["cam_center"].copy(),
            alpha=hull_alpha,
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
            is_original_c2l_build=is_base,
        )

    train_views = [_load_or_render_view(vn, True, idx < num_base_views) for idx, vn in enumerate(chosen_train)]
    eval_views = [_load_or_render_view(vn, False, False) for vn in eval_names]

    parents: list[ParentFragmentChain] = []
    raw_means, raw_covs, raw_opacs, raw_cols = [], [], [], []
    eye3 = np.eye(3, dtype=np.float64)
    pid = 0
    all_node_px: list[np.ndarray] = []

    for vw in train_views[:num_base_views]:
        assert vw.skeleton is not None and vw.front_depth is not None and vw.depth is not None
        alpha_dil = cv2.dilate((vw.alpha > 0.20).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        cand_skel = vw.skeleton & (vw.edge_strength > 0.22) & alpha_dil
        chains_2d = trace_2d_skeleton_chains(cand_skel, min_pixels=6)
        R_c2w = vw.c2w[:3, :3]
        fx, fy, cx, cy = vw.fx, vw.fy, vw.cx, vw.cy
        fg_mask = (vw.alpha > 0.45) & (vw.front_depth > 0.2)

        for uv_full in chains_2d:
            idx_sub = list(range(0, len(uv_full) - 1, 2)) + [len(uv_full) - 1]
            uv_sub = uv_full[idx_sub].astype(np.float64)
            z_init = np.zeros(len(uv_sub), dtype=np.float64)
            states = np.ones(len(uv_sub), dtype=np.uint8)
            valid_n = np.ones(len(uv_sub), dtype=bool)

            for k_i, (u_val, v_val) in enumerate(uv_sub):
                ci, ri = int(round(u_val)), int(round(v_val))
                patch_fg = fg_mask[max(0, ri - 2) : min(vw.height, ri + 3), max(0, ci - 2) : min(vw.width, ci + 3)]
                if int(patch_fg.sum()) < 1:
                    patch_any = vw.depth[max(0, ri - 4) : min(vw.height, ri + 5), max(0, ci - 4) : min(vw.width, ci + 5)]
                    pos_z = patch_any[patch_any > 0.2]
                    if len(pos_z) == 0:
                        valid_n[k_i] = False
                        continue
                    z_init[k_i] = float(np.median(pos_z))
                    states[k_i] = 2
                else:
                    patch_z = vw.depth[max(0, ri - 2) : min(vw.height, ri + 3), max(0, ci - 2) : min(vw.width, ci + 3)][patch_fg]
                    z0 = float(np.median(patch_z))
                    z_init[k_i] = z0
                    p_loc = z0 / math.sqrt(fx * fy)
                    if vw.alpha[ri, ci] < 0.80 or float(patch_z.max() - patch_z.min()) > 3.5 * p_loc:
                        states[k_i] = 2

            if int(valid_n.sum()) < 3:
                continue
            uv_sub, z_init, states = uv_sub[valid_n], z_init[valid_n], states[valid_n]
            cam_dirs = np.stack([(uv_sub[:, 0] - cx) / fx, (uv_sub[:, 1] - cy) / fy, np.ones(len(uv_sub))], axis=1)
            rays_w = cam_dirs @ R_c2w.T
            pts_3d = vw.cam_center[None, :] + z_init[:, None] * rays_w
            node_px = z_init / math.sqrt(fx * fy)
            all_node_px.append(node_px)

            parents.append(
                ParentFragmentChain(
                    parent_id=pid,
                    source_view=vw.view_name,
                    cam_center=vw.cam_center.copy(),
                    uv=uv_sub,
                    rays=rays_w,
                    fitted_z=z_init,
                    raw_z=z_init.copy(),
                    second_z=np.full(len(uv_sub), np.nan),
                    state=states,
                    node_pixel=node_px,
                    points_3d=pts_3d,
                    is_complementary_seed=False,
                )
            )
            pid += 1

            p_c = float(np.median(node_px))
            seg_v = pts_3d[1:] - pts_3d[:-1]
            seg_l = np.linalg.norm(seg_v, axis=1)
            for s_i in range(len(seg_v)):
                n_g = max(1, min(16, int(math.ceil(seg_l[s_i] / max(0.35 * p_c, 1e-4)))))
                t_dir = seg_v[s_i] / max(seg_l[s_i], 1e-9)
                us = (np.arange(n_g, dtype=np.float64) + 0.5) / n_g
                mids = pts_3d[s_i][None, :] + us[:, None] * seg_v[s_i][None, :]
                sp = max(0.75 * p_c, 0.65 * (seg_l[s_i] / n_g))
                sw = 0.38 * p_c
                tt = np.outer(t_dir, t_dir)
                cov = (sp**2) * tt + (sw**2) * (eye3 - tt)
                raw_means.append(mids)
                raw_covs.append(np.repeat(cov[None, :, :], n_g, axis=0))
                raw_opacs.append(np.full(n_g, 0.125, dtype=np.float64))
                raw_cols.append(np.zeros((n_g, 3), dtype=np.float64))

    med_p = float(np.median(np.concatenate(all_node_px))) if all_node_px else 0.0035
    raw_gs = {
        "means": np.concatenate(raw_means, axis=0) if raw_means else np.zeros((0, 3)),
        "covariance": np.concatenate(raw_covs, axis=0) if raw_covs else np.zeros((0, 3, 3)),
        "opacity": np.concatenate(raw_opacs, axis=0) if raw_opacs else np.zeros((0,)),
        "colors": np.concatenate(raw_cols, axis=0) if raw_cols else np.zeros((0, 3)),
    }
    bundle = MultiModalSceneBundle(
        scene_name=scene_name,
        train_views=train_views,
        eval_views=eval_views,
        parents=parents,
        canonical_gaussians_path=None,
        median_pixel_scale=med_p,
        surface_ply_path=ply_path,
        has_silhouette_mask=True,
        bg_val=1.0,
    )
    return bundle, raw_gs
