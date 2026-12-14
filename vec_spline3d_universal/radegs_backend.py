"""Unified native CUDA RaDe-GS geometry & surface-normal rasterization backend.

Binds to the compiled official RaDe-GS CUDA extension (7-tuple output:
`render, radii, expected_depth, middepth, alpha, normal, depth_distortion`)
before any fallback 3DGS rasterizer import, and provides pure-geometry and
SH-enabled surface evaluation without scene-specific heuristics or test leakage.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from plyfile import PlyData
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .schema import resolve_safe_path

DEFAULT_OFFICIAL_RADEGS_PYTHON_DIR = Path(
    "/mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/build/official_python"
)

if DEFAULT_OFFICIAL_RADEGS_PYTHON_DIR.is_dir():
    _safe_rade_dir = str(resolve_safe_path(DEFAULT_OFFICIAL_RADEGS_PYTHON_DIR))
    if _safe_rade_dir not in sys.path:
        sys.path.insert(0, _safe_rade_dir)

from diff_gaussian_rasterization import (  # noqa: E402
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

IS_NATIVE_RADEGS: bool = hasattr(GaussianRasterizer, "integrate")


@dataclass
class RaDeGeometryBuffer:
    """Per-view RaDe-GS ray-plane median depth, front-skin envelope, alpha, normals, and distortion."""

    depth: np.ndarray  # (H, W) float32 pinhole-cleaned T=0.5 median ray-plane depth (fringe-completed)
    front_skin_depth: np.ndarray  # (H, W) float32 min(depth, expected_depth) front-matter envelope for FSV
    middepth: np.ndarray  # (H, W) float32 raw T=0.5 median ray-plane depth
    expected_depth: np.ndarray  # (H, W) float32 alpha-normalized ray-plane depth
    alpha: np.ndarray  # (H, W) float32 in [0, 1]
    normal_cam: np.ndarray  # (H, W, 3) float32 unit camera-space ray-plane normal (z <= 0)
    normal_world: np.ndarray  # (H, W, 3) float32 unit outward world-space ray-plane normal
    distortion: np.ndarray  # (H, W) float32 ray depth distortion
    depth_jump: np.ndarray  # (H, W) float32 relative Sobel discontinuity on pinhole-cleaned depth

    dc_rgb: np.ndarray | None = None

    @property
    def geom_conf(self) -> np.ndarray:
        """Continuous sheet reliability. Native distortion is a small ray-depth variance."""
        error = np.abs(self.expected_depth - self.middepth) / np.maximum(self.depth, .25)
        penalty = (error / .016)**2 + np.maximum(self.distortion, 0.) / 2.e-5
        return np.nan_to_num(self.alpha.clip(0., 1.)**2 / (1. + penalty)).astype(np.float32)


def compute_rade_depth_jump(depth: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Compute relative depth gradient |grad z| / max(z, 0.25) from RaDe-GS surface depth."""
    z_clean = np.where((alpha > 0.30) & np.isfinite(depth) & (depth > 0.10), depth, 0.0).astype(np.float32)
    dz_dx = cv2.Sobel(z_clean, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dz_dy = cv2.Sobel(z_clean, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    rel_jump = np.hypot(dz_dx, dz_dy) / np.maximum(z_clean, 0.25)
    return np.where(alpha > 0.30, rel_jump, 0.0).astype(np.float32)


def _finite_diff_normals_from_depth(
    depth: np.ndarray,
    alpha: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """Fallback camera-space normal estimation only if running without native RaDe-GS CUDA extension."""
    h, w = depth.shape
    z = np.where((alpha > 0.15) & np.isfinite(depth) & (depth > 0.10), depth, 0.0).astype(np.float32)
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
    normals = np.where((n_len > 1e-8) & (alpha[..., None] > 0.15), normals / np.maximum(n_len, 1e-8), 0.0)
    normals[normals[..., 2] > 0.0] *= -1.0
    return normals.astype(np.float32)


class RaDeGSSurfaceModel:
    """GPU-resident RaDe-GS / 3DGS surface model with filter_3D support and analytical normal/depth rendering."""

    def __init__(
        self,
        ply_path: str | Path,
        device: torch.device,
        *,
        include_sh: bool = False,
        build_surfel_tree: bool = False,
        orientation_cam_centers: np.ndarray | None = None,
    ) -> None:
        self.device = device
        self.ply_path = resolve_safe_path(ply_path)
        self.include_sh = include_sh

        vdata = PlyData.read(self.ply_path)["vertex"].data
        names_set = set(vdata.dtype.names or ())
        get_v = lambda cols: np.stack([vdata[c] for c in cols], axis=-1).astype(np.float32)

        means = get_v(["x", "y", "z"])
        sc_raw = np.exp(get_v([f"scale_{i}" for i in range(3)]))
        quat = get_v([f"rot_{i}" for i in range(4)])
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)

        raw_op = vdata["opacity"].astype(np.float32)
        op_sig = np.where(
            np.isposinf(raw_op),
            1.0,
            np.where(np.isneginf(raw_op), 0.0, expit(np.clip(raw_op, -40.0, 40.0))),
        ).astype(np.float32)

        self.has_filter_3d = "filter_3D" in names_set
        if self.has_filter_3d:
            f3d = vdata["filter_3D"].astype(np.float32)[:, None]
            sf_sq = sc_raw * sc_raw + f3d * f3d
            scales_act = np.sqrt(np.maximum(sf_sq, 1e-18)).astype(np.float32)
            op_act = (op_sig * np.sqrt(np.prod((sc_raw * sc_raw) / np.maximum(sf_sq, 1e-12), axis=1)))[:, None].astype(
                np.float32
            )
        else:
            scales_act = sc_raw.astype(np.float32)
            op_act = op_sig[:, None].astype(np.float32)

        if device.type == "cuda":
            torch.cuda.set_device(device)
        self.means_t = torch.tensor(means, device=device).contiguous()
        self.scales_t = torch.tensor(scales_act, device=device).contiguous()
        self.rots_t = torch.tensor(quat, device=device).contiguous()
        self.op_t = torch.tensor(op_act, device=device).contiguous()
        self.zero_cols_t = torch.zeros_like(self.means_t)
        self.m2d_t = torch.zeros_like(self.means_t)

        self.dc_rgb_t = None
        if include_sh and "f_dc_0" in names_set:
            dc = get_v([f"f_dc_{i}" for i in range(3)])
            self.dc_rgb_t = torch.clamp(.28209479177387814 * torch.as_tensor(dc, device=device) + .5,
                                        0., 1.).contiguous()
            rest = get_v([f"f_rest_{i}" for i in range(45)]).reshape(-1, 3, 15)
            shs = np.ascontiguousarray(np.concatenate([dc[:, :, None], rest], axis=-1).transpose(0, 2, 1))
            self.shs_t: torch.Tensor | None = torch.tensor(shs, device=device).contiguous()
        else:
            self.shs_t = None

        self.surfel_pts: np.ndarray | None = None
        self.surfel_normals: np.ndarray | None = None
        self.surfel_tree: cKDTree | None = None
        if build_surfel_tree:
            keep_s = op_act[:, 0] > 0.12
            xyz_s = means[keep_s].astype(np.float64)
            quat_s = quat[keep_s].astype(np.float64)
            # Use intrinsic pre-filter_3D scale axis to identify true surfel disk minor axis
            sc_s = sc_raw[keep_s]
            R_mat = Rotation.from_quat(quat_s[:, [1, 2, 3, 0]]).as_matrix()
            min_ax = np.argmin(sc_s, axis=1)
            normals_s = R_mat[np.arange(len(xyz_s)), :, min_ax]
            if orientation_cam_centers is not None and len(orientation_cam_centers) > 0:
                mean_cam = np.asarray(orientation_cam_centers, dtype=np.float64).mean(axis=0)
                dots = np.sum(normals_s * (mean_cam[None, :] - xyz_s), axis=1)
                normals_s[dots < 0.0] *= -1.0
            self.surfel_pts = xyz_s
            self.surfel_normals = normals_s
            self.surfel_tree = cKDTree(xyz_s)

    def _build_settings(
        self,
        w2c: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        w: int,
        h: int,
        bg_val: float,
        sh_degree: int,
    ) -> GaussianRasterizationSettings:
        E = np.asarray(w2c, dtype=np.float32)
        P = np.zeros((4, 4), dtype=np.float32)
        near, far = 0.01, 100.0
        P[0, 0] = 2.0 * float(fx) / w
        P[1, 1] = 2.0 * float(fy) / h
        P[0, 2] = (2.0 * float(cx) + 1.0 - w) / w
        P[1, 2] = (2.0 * float(cy) + 1.0 - h) / h
        P[2, 2] = far / (far - near)
        P[2, 3] = -far * near / (far - near)
        P[3, 2] = 1.0
        campos = (-E[:3, :3].T @ E[:3, 3]).astype(np.float32)

        viewmat = torch.tensor(E.T, device=self.device).contiguous()
        projmat = torch.tensor((P @ E).T, device=self.device).contiguous()
        campos_t = torch.tensor(campos, device=self.device).contiguous()
        bg_t = torch.full((3,), float(bg_val), dtype=torch.float32, device=self.device)

        extra_kw: dict[str, Any] = {}
        fields = getattr(GaussianRasterizationSettings, "_fields", ())
        if "kernel_size" in fields:
            extra_kw["kernel_size"] = 0.0
        if "require_depth" in fields:
            extra_kw["require_depth"] = True
        if "require_coord" in fields:
            extra_kw["require_coord"] = False

        return GaussianRasterizationSettings(
            image_height=int(h),
            image_width=int(w),
            tanfovx=float(w / (2.0 * fx)),
            tanfovy=float(h / (2.0 * fy)),
            bg=bg_t,
            scale_modifier=1.0,
            viewmatrix=viewmat,
            projmatrix=projmat,
            sh_degree=int(sh_degree),
            campos=campos_t,
            prefiltered=False,
            debug=False,
            **extra_kw,
        )

    def _unpack_geometry(
        self,
        rast_out: tuple[torch.Tensor, ...],
        w2c: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> RaDeGeometryBuffer:
        R_c2w = np.linalg.inv(np.asarray(w2c, dtype=np.float64))[:3, :3].astype(np.float32)
        if len(rast_out) >= 7:
            exp_raw = rast_out[2][0].cpu().numpy().astype(np.float32)
            mid_raw = rast_out[3][0].cpu().numpy().astype(np.float32)
            alpha = np.clip(rast_out[4][0].cpu().numpy(), 0.0, 1.0).astype(np.float32)
            n_cam_raw = rast_out[5].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            dist = rast_out[6][0].cpu().numpy().astype(np.float32)

            exp_norm = np.where((alpha > 0.15) & (exp_raw > 0.0), exp_raw / np.maximum(alpha, 0.15), 0.0).astype(
                np.float32
            )
            # Hybrid RaDe-GS ray-plane depth: T=0.5 median depth on >=0.52 alpha, normalized ray-plane depth on fringe
            z_rade_raw = np.where((alpha >= 0.52) & (mid_raw > 0.0), mid_raw, exp_norm).astype(np.float32)
            # 3x3 median filter seals 1-pixel T=0.5 pinholes while preserving 100% sharp occlusion step edges
            z_rade = np.where(alpha > 0.15, median_filter(z_rade_raw, size=3), 0.0).astype(np.float32)
            front_skin = np.where((z_rade > 0.15) & (exp_norm > 0.15), np.minimum(z_rade, exp_norm), z_rade).astype(
                np.float32
            )

            n_len = np.linalg.norm(n_cam_raw, axis=-1, keepdims=True)
            valid_n = (alpha[..., None] > 0.15) & (n_len > 1e-6)
            n_cam = np.where(valid_n, n_cam_raw / np.maximum(n_len, 1e-6), 0.0).astype(np.float32)
            n_cam[n_cam[..., 2] > 0.0] *= -1.0
        else:
            exp_raw = rast_out[2][0].cpu().numpy().astype(np.float32)
            alpha = np.clip(rast_out[3][0].cpu().numpy(), 0.0, 1.0).astype(np.float32)
            exp_norm = np.where((alpha > 0.15) & (exp_raw > 0.0), exp_raw / np.maximum(alpha, 0.15), 0.0).astype(
                np.float32
            )
            mid_raw = exp_norm.copy()
            z_rade = exp_norm.copy()
            front_skin = exp_norm.copy()
            n_cam = _finite_diff_normals_from_depth(z_rade, alpha, fx, fy, cx, cy)
            dist = np.zeros_like(alpha, dtype=np.float32)

        n_world = np.einsum("ij,hwj->hwi", R_c2w, n_cam).astype(np.float32)
        nw_len = np.linalg.norm(n_world, axis=-1, keepdims=True)
        n_world = np.where(nw_len > 1e-6, n_world / np.maximum(nw_len, 1e-6), 0.0).astype(np.float32)
        d_jump = compute_rade_depth_jump(z_rade, alpha)

        return RaDeGeometryBuffer(
            depth=z_rade,
            front_skin_depth=front_skin,
            middepth=mid_raw,
            expected_depth=exp_norm,
            alpha=alpha,
            normal_cam=n_cam,
            normal_world=n_world,
            distortion=dist,
            depth_jump=d_jump,
        )

    @torch.no_grad()
    def render_geometry(
        self,
        w2c: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        w: int,
        h: int,
    ) -> RaDeGeometryBuffer:
        """Render pure RaDe-GS geometry buffer without evaluating RGB or spherical harmonics."""
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        settings = self._build_settings(w2c, fx, fy, cx, cy, w, h, bg_val=0.0, sh_degree=0)
        rast_out = GaussianRasterizer(settings)(
            means3D=self.means_t,
            means2D=self.m2d_t,
            colors_precomp=self.zero_cols_t,
            opacities=self.op_t,
            scales=self.scales_t,
            rotations=self.rots_t,
        )
        return self._unpack_geometry(rast_out, w2c, fx, fy, cx, cy)

    @torch.no_grad()
    def render_rgb_and_geometry(
        self,
        w2c: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        w: int,
        h: int,
        bg_val: float = 1.0,
    ) -> tuple[np.ndarray, RaDeGeometryBuffer]:
        """Render SH-shaded RGB alongside full RaDe-GS geometry buffer (for training views only)."""
        assert self.shs_t is not None, "RaDeGSSurfaceModel initialized with include_sh=False"
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        settings = self._build_settings(w2c, fx, fy, cx, cy, w, h, bg_val=bg_val, sh_degree=3)
        rast_out = GaussianRasterizer(settings)(
            means3D=self.means_t,
            means2D=self.m2d_t,
            shs=self.shs_t,
            opacities=self.op_t,
            scales=self.scales_t,
            rotations=self.rots_t,
        )
        rgb = rast_out[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        geom = self._unpack_geometry(rast_out, w2c, fx, fy, cx, cy)
        return rgb, geom

    @torch.no_grad()
    def render_dc_rgb(self, view, bg_val: float = 1.) -> np.ndarray:
        """Render clamped SH0 colors using the same camera and Gaussian footprint."""
        if self.dc_rgb_t is None:
            raise ValueError("DC rendering requires an SH-enabled model")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        settings = self._build_settings(view.w2c, view.fx, view.fy, view.cx, view.cy,
                                        view.width, view.height, bg_val, 0)
        rgb = GaussianRasterizer(settings)(
            means3D=self.means_t, means2D=self.m2d_t, colors_precomp=self.dc_rgb_t,
            opacities=self.op_t, scales=self.scales_t, rotations=self.rots_t)[0]
        return rgb.permute(1, 2, 0).clamp(0., 1.).contiguous().cpu().numpy()
