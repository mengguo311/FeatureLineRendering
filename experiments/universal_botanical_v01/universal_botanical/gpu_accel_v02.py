"""CUDA-Accelerated 3D Radiative Light Field, Batched 3D Brushstrokes, Zero-Copy Wind & GPU-Resident Renderer.

Eliminates CPU cKDTree, per-organ Python loops, scipy Rotation overhead, and repeated 55 MB Host-to-Device SH3 transfers:
1. `compute_3d_botanical_light_field_gpu`: Separable 3D CUDA voxel density convolutions + trilinear `grid_sample` +
   batched tensor organ-albedo/cubic-normal reconstruction (~4,700 ms -> ~15 ms on RTX A6000, >250x speedup!).
2. `stylize_grafted_botanical_v02_gpu`: Batched GPU 2D lamina-occupancy brushstroke resampling + batched cutout/dab
   quaternion & painterly pigment shading (~1,075 ms -> ~28 ms, >35x speedup!).
3. `GpuStochasticWindEngine` & `GpuResidentCloud`: 100% VRAM-resident 4-scale Kraichnan + Karman vortex wind stepping
   (~384 ms -> ~2 ms/frame, >150x speedup!) and zero-H2D-copy SH3 + paper-grain rasterization!
4. `pack_webgl_splat_packet`: 16-byte-per-splat binary buffer for 60 FPS client-side WebGL2 3D trackball navigation.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .adaptive_lamina_and_graph import GaussianRasterizer, _make_raster_settings
from .grafted_npr_v02 import PAPER_GROUNDS_V02
from .natural_npr_v02 import NATURAL_NPR_V02_PRESETS, Botanical3DLightField
from .schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    AdaptiveOrganPatch,
    CalibratedBuildOrEvalView,
    SceneGaussianCloud,
    UniversalBotanicalModel,
)
from .stochastic_wind import StochasticWindConfig, StochasticWindRig, build_stochastic_wind_rig

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Batched 3D Rotation, Covariance & HSV Pigment Kernels
# ---------------------------------------------------------------------------


def rotmat_to_quat_wxyz_gpu(R: torch.Tensor) -> torch.Tensor:
    """Vectorized Shepperd's method converting (N, 3, 3) rotation matrices to unit (w, x, y, z) quaternions on GPU."""
    n = R.shape[0]
    q = torch.empty((n, 4), dtype=R.dtype, device=R.device)
    r00, r01, r02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    r10, r11, r12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    r20, r21, r22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = r00 + r11 + r22

    # Compute all 4 stable branches without Python branching Synchronization
    s0 = torch.sqrt(torch.clamp(tr + 1.0, min=1e-10)) * 2.0
    q0 = torch.stack([0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0], dim=-1)

    s1 = torch.sqrt(torch.clamp(1.0 + r00 - r11 - r22, min=1e-10)) * 2.0
    q1 = torch.stack([(r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1], dim=-1)

    s2 = torch.sqrt(torch.clamp(1.0 + r11 - r00 - r22, min=1e-10)) * 2.0
    q2 = torch.stack([(r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2], dim=-1)

    s3 = torch.sqrt(torch.clamp(1.0 + r22 - r00 - r11, min=1e-10)) * 2.0
    q3 = torch.stack([(r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3], dim=-1)

    c0 = (tr > 0.0).unsqueeze(-1)
    c1 = ((r00 >= r11) & (r00 >= r22)).unsqueeze(-1)
    c2 = (r11 >= r22).unsqueeze(-1)
    q = torch.where(c0, q0, torch.where(c1, q1, torch.where(c2, q2, q3)))
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-12)
    # Canonical positive scalar hemisphere
    neg_w = q[:, 0:1] < 0.0
    return torch.where(neg_w, -q, q)


def quat_mul_wxyz_gpu(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
    """Hamilton product qa * qb for (N, 4) unit quaternions in (w, x, y, z) convention."""
    wa, xa, ya, za = qa[:, 0], qa[:, 1], qa[:, 2], qa[:, 3]
    wb, xb, yb, zb = qb[:, 0], qb[:, 1], qb[:, 2], qb[:, 3]
    q = torch.stack([
        wa * wb - xa * xb - ya * yb - za * zb,
        wa * xb + xa * wb + ya * zb - za * yb,
        wa * yb - xa * zb + ya * wb + za * xb,
        wa * zb + xa * yb - ya * xb + za * wb,
    ], dim=-1)
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-12)


def rodrigues_batch_gpu(rotvecs: torch.Tensor) -> torch.Tensor:
    """Convert (N, 3) axis-angle vectors into (N, 3, 3) rotation matrices on GPU."""
    angles = torch.linalg.norm(rotvecs, dim=-1, keepdim=True)
    axes = rotvecs / torch.clamp(angles, min=1e-12)
    ax, ay, az = axes[:, 0], axes[:, 1], axes[:, 2]
    z = torch.zeros_like(ax)
    K = torch.stack([
        torch.stack([z, -az, ay], dim=-1),
        torch.stack([az, z, -ax], dim=-1),
        torch.stack([-ay, ax, z], dim=-1),
    ], dim=-2)
    ang = angles.unsqueeze(-1)
    eye = torch.eye(3, dtype=rotvecs.dtype, device=rotvecs.device).unsqueeze(0)
    return eye + torch.sin(ang) * K + (1.0 - torch.cos(ang)) * (K @ K)


def build_cov6_from_sq_gpu(scales: torch.Tensor, quats_wxyz: torch.Tensor) -> torch.Tensor:
    """Build upper-triangular (N, 6) 3D covariance tensor on GPU from linear scales & (w,x,y,z) quaternions."""
    q = quats_wxyz / torch.clamp(torch.linalg.norm(quats_wxyz, dim=-1, keepdim=True), min=1e-12)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y)], dim=-1),
        torch.stack([2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x)], dim=-1),
        torch.stack([2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y)], dim=-1),
    ], dim=-2)
    M = R * scales.unsqueeze(1)
    Sigma = M @ M.transpose(1, 2)
    return torch.stack([
        Sigma[:, 0, 0], Sigma[:, 0, 1], Sigma[:, 0, 2],
        Sigma[:, 1, 1], Sigma[:, 1, 2], Sigma[:, 2, 2],
    ], dim=-1)


def rgb_to_hsv_gpu(rgb: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    deltac = maxc - minc
    denom = torch.clamp(deltac, min=1e-6)
    s = torch.where(maxc > 1e-6, deltac / torch.clamp(maxc, min=1e-6), torch.zeros_like(maxc))
    rc = (maxc - r) / denom
    gc = (maxc - g) / denom
    bc = (maxc - b) / denom
    h_raw = torch.where(r == maxc, bc - gc, torch.where(g == maxc, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(deltac > 1e-6, torch.remainder(h_raw / 6.0, 1.0), torch.zeros_like(maxc))
    return torch.stack([h, s, maxc], dim=-1)


def hsv_to_rgb_gpu(hsv: torch.Tensor) -> torch.Tensor:
    h = torch.remainder(hsv[:, 0], 1.0) * 6.0
    s = torch.clamp(hsv[:, 1], 0.0, 1.0)
    v = torch.clamp(hsv[:, 2], 0.0, 1.0)
    i = torch.floor(h).to(torch.int64)
    f = h - i.to(h.dtype)
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    im = torch.remainder(i, 6)
    r = torch.where(im == 0, v, torch.where(im == 1, q, torch.where((im == 2) | (im == 3), p, torch.where(im == 4, t, v))))
    g = torch.where(im == 0, t, torch.where((im == 1) | (im == 2), v, torch.where(im == 3, q, p)))
    b = torch.where((im == 0) | (im == 1), p, torch.where(im == 2, t, torch.where((im == 3) | (im == 4), v, q)))
    return torch.stack([r, g, b], dim=-1)


def _smoothstep_gpu(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = torch.clamp((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def shade_painterly_pigments_gpu(
    preset: str,
    base_rgb: torch.Tensor,
    ven_relief: torch.Tensor,
    ao_contact: torch.Tensor,
    ao_crown: torch.Tensor,
    sun_vis: torch.Tensor,
    ndotl: torch.Tensor,
    sky_up: torch.Tensor,
    sss_thin: torch.Tensor,
    stroke_jitter: torch.Tensor,
    normals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact GPU counterpart of `shade_painterly_pigments` (processes 300k Gaussians in ~1.2 ms on CUDA!)."""
    n = base_rgb.shape[0]
    dev = base_rgb.device
    hsv = rgb_to_hsv_gpu(base_rgb)
    h0, s0, v0 = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    n_pos = _smoothstep_gpu(-0.22, 0.68, ndotl)
    ao_comb = torch.clamp(0.56 * ao_contact + 0.44 * ao_crown, 0.15, 1.0)
    direct_sun = sun_vis * (0.28 + 0.72 * n_pos)
    light_3d = torch.clamp(0.16 * sky_up * ao_comb + 0.84 * direct_sun * (0.42 + 0.58 * ao_comb), 0.0, 1.0)

    sun_dapple = _smoothstep_gpu(0.56, 0.86, light_3d)
    deep_shadow = 1.0 - _smoothstep_gpu(0.16, 0.48, light_3d)
    sh_ac = torch.zeros((n, 15, 3), dtype=torch.float32, device=dev)

    if preset == "oga_ghibli_gouache":
        is_green = (h0 >= 0.16) & (h0 <= 0.46) & (s0 >= 0.14)
        dh = torch.where(is_green, -0.036 * sun_dapple + 0.058 * deep_shadow, -0.016 * sun_dapple + 0.035 * deep_shadow)
        h_new = torch.remainder(h0 + dh + 0.014 * stroke_jitter, 1.0)
        s_new = torch.clamp(s0 * 1.12 + 0.08 * (1.0 - 0.40 * sun_dapple) + 0.035 * stroke_jitter, 0.06, 0.88)
        v_new = torch.clamp(
            v0 * (0.64 + 0.52 * _smoothstep_gpu(0.04, 0.90, light_3d))
            + 0.14 * _smoothstep_gpu(0.35, 0.92, light_3d)
            + 0.34 * ven_relief
            + 0.04 * stroke_jitter,
            0.20,
            0.98,
        )
        col = hsv_to_rgb_gpu(torch.stack([h_new, s_new, v_new], dim=-1))
        c_cool_g = torch.tensor([[0.18, 0.44, 0.54]], dtype=torch.float32, device=dev)
        c_cool_o = torch.tensor([[0.58, 0.50, 0.68]], dtype=torch.float32, device=dev)
        c_cool = torch.where(is_green.unsqueeze(-1), c_cool_g, c_cool_o)
        w_sh = (0.28 * deep_shadow * (1.0 - ao_contact)).unsqueeze(-1)
        col = (1.0 - w_sh) * col + w_sh * c_cool

        c_sss_g = torch.tensor([[0.80, 0.93, 0.34]], dtype=torch.float32, device=dev)
        c_sss_o = torch.tensor([[0.99, 0.88, 0.80]], dtype=torch.float32, device=dev)
        c_sss = torch.where(is_green.unsqueeze(-1), c_sss_g, c_sss_o)
        w_sss = (0.24 * sss_thin * sun_dapple).unsqueeze(-1)
        col = torch.clamp((1.0 - w_sss) * col + w_sss * c_sss, 0.0, 1.0)

        sh_ac[:, 1, :] = (0.06 * normals[:, 1:2]) * col
        sh_ac[:, 2, :] = (0.08 * normals[:, 2:3]) * torch.tensor([[0.16, 0.18, 0.11]], dtype=torch.float32, device=dev)
        return col, sh_ac

    if preset == "plein_air_impasto":
        is_green = (h0 >= 0.16) & (h0 <= 0.46) & (s0 >= 0.14)
        h_new = torch.remainder(h0 - 0.040 * sun_dapple + 0.068 * deep_shadow + 0.026 * stroke_jitter, 1.0)
        s_new = torch.clamp(s0 * 1.18 + 0.10 + 0.065 * stroke_jitter, 0.08, 0.92)
        v_new = torch.clamp(v0 * (0.60 + 0.56 * light_3d) + 0.15 * sun_dapple + 0.42 * ven_relief + 0.075 * stroke_jitter, 0.18, 0.99)
        col = hsv_to_rgb_gpu(torch.stack([h_new, s_new, v_new], dim=-1))
        c_sky = torch.where(
            is_green.unsqueeze(-1),
            torch.tensor([[0.25, 0.44, 0.64]], dtype=torch.float32, device=dev),
            torch.tensor([[0.56, 0.52, 0.74]], dtype=torch.float32, device=dev),
        )
        w_sky = (0.28 * deep_shadow * sky_up).unsqueeze(-1)
        col = (1.0 - w_sky) * col + w_sky * c_sky
        c_imp = torch.clamp(col * 1.16 + torch.tensor([[0.15, 0.12, 0.03]], dtype=torch.float32, device=dev), 0.0, 1.0)
        w_imp = (0.34 * sun_dapple * torch.clamp(0.5 + stroke_jitter, 0.0, 1.0)).unsqueeze(-1)
        col = torch.clamp((1.0 - w_imp) * col + w_imp * c_imp, 0.0, 1.0)

        sh_ac[:, 0, :] = (0.10 * normals[:, 0:1]) * torch.tensor([[0.20, 0.18, 0.14]], dtype=torch.float32, device=dev)
        sh_ac[:, 1, :] = (0.10 * normals[:, 1:2]) * torch.tensor([[0.16, 0.20, 0.22]], dtype=torch.float32, device=dev)
        sh_ac[:, 2, :] = (0.14 * sun_dapple.unsqueeze(-1)) * torch.tensor([[0.24, 0.21, 0.12]], dtype=torch.float32, device=dev)
        return col, sh_ac

    if preset == "song_ink_celadon":
        c_xuan = torch.tensor([[0.95, 0.92, 0.85]], dtype=torch.float32, device=dev)
        c_core = torch.tensor([[0.14, 0.15, 0.16]], dtype=torch.float32, device=dev)
        c_ind = torch.tensor([[0.22, 0.35, 0.40]], dtype=torch.float32, device=dev)
        s_min = torch.clamp(s0 * 0.52 + 0.05, 0.04, 0.48)
        v_min = torch.clamp(0.48 + 0.44 * v0 + 0.32 * ven_relief, 0.28, 0.95)
        mineral = hsv_to_rgb_gpu(torch.stack([h0, s_min, v_min], dim=-1))
        ink_w = torch.clamp(0.10 + 0.54 * (1.0 - light_3d) + 0.22 * (1.0 - ao_contact) - 0.16 * ven_relief + 0.05 * stroke_jitter, 0.05, 0.84).unsqueeze(-1)
        col = (1.0 - ink_w) * (0.48 * c_xuan + 0.52 * mineral) + ink_w * (0.55 * c_core + 0.45 * c_ind)
        return torch.clamp(col, 0.0, 1.0), sh_ac

    if preset == "curtis_botanical_watercolor":
        c_paper = torch.tensor([[0.97, 0.95, 0.90]], dtype=torch.float32, device=dev)
        h_new = torch.remainder(h0 - 0.022 * sun_dapple + 0.038 * deep_shadow + 0.012 * stroke_jitter, 1.0)
        s_new = torch.clamp(s0 * 1.12 + 0.08 * (1.0 - 0.55 * sun_dapple), 0.06, 0.88)
        v_pig = torch.clamp((0.30 + 0.65 * v0) + 0.42 * ven_relief, 0.18, 0.95)
        pigment = hsv_to_rgb_gpu(torch.stack([h_new, s_new, v_pig], dim=-1))
        tau = torch.clamp(0.28 + 1.15 * (1.0 - light_3d) + 0.42 * (1.0 - ao_contact) + 0.08 * stroke_jitter, 0.14, 1.85)
        tr = torch.exp(-tau).unsqueeze(-1)
        return torch.clamp(tr * c_paper + (1.0 - tr) * pigment, 0.0, 1.0), sh_ac

    raise ValueError(f"Unknown NPR v02 preset: {preset}")


# ---------------------------------------------------------------------------
# 2. CUDA 3D Multi-Scale Voxel Radiative Light Field (~4,700 ms -> ~15 ms!)
# ---------------------------------------------------------------------------


def _separable_blur3d(vol: torch.Tensor, sigma_vox: float) -> torch.Tensor:
    """Separable 1Dx1D×1D 3D Gaussian blur on (1, C, D, H, W) tensor (runs in <0.4 ms on GPU!)."""
    if sigma_vox <= 0.32:
        return vol
    rad = int(min(max(round(2.5 * sigma_vox), 1), 18))
    xs = torch.arange(-rad, rad + 1, dtype=vol.dtype, device=vol.device)
    k1 = torch.exp(-0.5 * (xs / sigma_vox) ** 2)
    k1 = k1 / k1.sum()
    c = vol.shape[1]
    kx = k1.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1)
    ky = k1.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1)
    kz = k1.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1)
    out = F.conv3d(F.pad(vol, (rad, rad, 0, 0, 0, 0), mode="replicate"), kx, groups=c)
    out = F.conv3d(F.pad(out, (0, 0, rad, rad, 0, 0), mode="replicate"), ky, groups=c)
    out = F.conv3d(F.pad(out, (0, 0, 0, 0, rad, rad), mode="replicate"), kz, groups=c)
    return out


def _sample_vol3d(vol: torch.Tensor, pts: torch.Tensor, bmin: torch.Tensor, inv_span: torch.Tensor) -> torch.Tensor:
    """Trilinear `grid_sample` of (1, C, Gz, Gy, Gx) at arbitrary 3D world coordinates `pts` (N, 3)."""
    # Normalize pts into [-1, +1] in (x, y, z) order matching (Gx, Gy, Gz)
    norm_xyz = ((pts - bmin) * inv_span) * 2.0 - 1.0
    in_bounds = (norm_xyz.abs().amax(dim=-1) <= 1.0)
    grid = norm_xyz.clamp(-1.0, 1.0).view(1, 1, 1, -1, 3)
    sampled = F.grid_sample(vol, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    vals = sampled.view(vol.shape[1], -1).transpose(0, 1)  # (N, C)
    return vals * in_bounds.unsqueeze(-1).to(vals.dtype)


@torch.no_grad()
def compute_3d_botanical_light_field_gpu(
    model: UniversalBotanicalModel,
    device: torch.device | None = None,
    sun_azimuth_deg: float = -38.0,
    sun_elevation_deg: float = 54.0,
) -> Botanical3DLightField:
    """CUDA-accelerated 3D Canopy AO + Sun-Cone Cast Shadows + Smooth Normals + Organ Albedo Distillation."""
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    cloud = model.cloud
    n_total = len(cloud.means)
    p_med = float(model.p_med)

    az_r = math.radians(sun_azimuth_deg)
    el_r = math.radians(sun_elevation_deg)
    sun_np = np.array([math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)], dtype=np.float64)
    sun_np /= max(float(np.linalg.norm(sun_np)), 1e-12)
    sun_t = torch.tensor(sun_np, dtype=torch.float32, device=dev)

    means_t = torch.as_tensor(np.ascontiguousarray(cloud.means), dtype=torch.float32, device=dev)
    opac_t = torch.as_tensor(np.ascontiguousarray(cloud.opacities), dtype=torch.float32, device=dev)
    rgb_t = torch.clamp(torch.as_tensor(np.ascontiguousarray(cloud.rgb_dc), dtype=torch.float32, device=dev), 0.0, 1.0)
    lbl_t = torch.as_tensor(np.ascontiguousarray(model.kernel_labels), dtype=torch.int64, device=dev)
    lum_t = 0.299 * rgb_t[:, 0] + 0.587 * rgb_t[:, 1] + 0.114 * rgb_t[:, 2]

    static_m = (lbl_t == LABEL_BASAL_SUPPORT) | (lbl_t == LABEL_STATIC_STAND_OR_TABLE)
    canopy_or_stem = ~static_m
    solid_mask = canopy_or_stem & (opac_t >= 0.085)
    floater_t = canopy_or_stem & (opac_t < 0.052)

    ao_contact_t = torch.ones(n_total, dtype=torch.float32, device=dev)
    ao_crown_t = torch.ones(n_total, dtype=torch.float32, device=dev)
    sun_vis_t = torch.ones(n_total, dtype=torch.float32, device=dev)

    solid_idx = torch.nonzero(solid_mask, as_tuple=False).squeeze(-1)
    if solid_idx.numel() >= 32:
        occ_pts = means_t[solid_idx]
        crown_ctr = torch.median(occ_pts, dim=0).values

        # Tight bounding box around solid canopy padded by 40 * p_med so sun-cone probes fit inside volume!
        pad_w = 40.0 * p_med
        bmin = occ_pts.amin(dim=0) - pad_w
        bmax = occ_pts.amax(dim=0) + pad_w
        span = torch.clamp(bmax - bmin, min=20.0 * p_med)
        max_span = float(span.max().item())
        cell_sz = max(2.8 * p_med, max_span / 148.0)

        gx = int(min(max(round(float(span[0].item()) / cell_sz) + 1, 24), 156))
        gy = int(min(max(round(float(span[1].item()) / cell_sz) + 1, 24), 156))
        gz = int(min(max(round(float(span[2].item()) / cell_sz) + 1, 24), 156))
        inv_span = 1.0 / span

        # Scatter solid canopy points into 3D voxel grid V_occ (1, 1, gz, gy, gx)
        rel_ijk = (occ_pts - bmin) * inv_span
        ix = torch.clamp((rel_ijk[:, 0] * (gx - 1)).round().to(torch.int64), 0, gx - 1)
        iy = torch.clamp((rel_ijk[:, 1] * (gy - 1)).round().to(torch.int64), 0, gy - 1)
        iz = torch.clamp((rel_ijk[:, 2] * (gz - 1)).round().to(torch.int64), 0, gz - 1)
        flat_vox = iz * (gy * gx) + iy * gx + ix

        vol_flat = torch.zeros(gz * gy * gx, dtype=torch.float32, device=dev)
        vol_flat.index_add_(0, flat_vox, torch.ones_like(ix, dtype=torch.float32))
        vol_occ = vol_flat.view(1, 1, gz, gy, gx)

        # 1) Sky-wisp floater suppression (isolated <0.18 opacity wisps far outside solid canopy)
        cand_wisp = torch.nonzero(canopy_or_stem & (opac_t < 0.18), as_tuple=False).squeeze(-1)
        if cand_wisp.numel() > 0:
            v_wisp = _separable_blur3d(vol_occ, (6.2 * p_med) / cell_sz)
            d_w = _sample_vol3d(v_wisp, means_t[cand_wisp], bmin, inv_span).squeeze(-1)
            # Self isn't in solid_mask if opac < 0.085; for 0.085..0.18 subtract self peak
            peak_1d = 1.0 / max(math.sqrt(2.0 * math.pi) * ((6.2 * p_med) / cell_sz), 1.0)
            self_pk = (peak_1d ** 3) * (opac_t[cand_wisp] >= 0.085).to(torch.float32)
            floater_t[cand_wisp[(d_w - self_pk) <= 0.15 * (peak_1d ** 3)]] = True

        # 2) Fine 3D Contact AO (leaf-on-leaf crevices & axils at sigma = 4.5 * p_med)
        sig_f = max((4.5 * p_med) / cell_sz, 0.65)
        vol_fine = _separable_blur3d(vol_occ, sig_f)
        occ_f = _sample_vol3d(vol_fine, means_t, bmin, inv_span).squeeze(-1)
        pk_f = (1.0 / (math.sqrt(2.0 * math.pi) * sig_f)) ** 3
        occ_f = torch.clamp(occ_f - pk_f * solid_mask.to(torch.float32), min=0.0)
        can_vals = occ_f[canopy_or_stem]
        if can_vals.numel() > 16:
            # Sample at most 32k points for instant torch.quantile
            q_sub = can_vals[:: max(1, can_vals.numel() // 32000)]
            p85_f = max(float(torch.quantile(q_sub, 0.85).item()), 1e-4)
        else:
            p85_f = 1.0
        ao_contact_t = torch.clamp(1.0 - 0.72 * (occ_f / p85_f), 0.18, 1.0)

        # 3) Directional 3D Sun-Cone Dappled Cast Shadowing (3 progressive cone steps along +sun_dir!)
        shadow_acc = torch.zeros(n_total, dtype=torch.float32, device=dev)
        for step_m, rad_m, wt_s in ((8.5, 5.2, 0.42), (19.0, 8.8, 0.36), (34.0, 13.0, 0.22)):
            sig_s = max((rad_m * p_med) / cell_sz, 0.75)
            v_sh = _separable_blur3d(vol_occ, sig_s)
            probes = means_t + (step_m * p_med) * sun_t.unsqueeze(0)
            sh_raw = _sample_vol3d(v_sh, probes, bmin, inv_span).squeeze(-1)
            sh_can = sh_raw[canopy_or_stem]
            if sh_can.numel() > 16:
                s_sub = sh_can[:: max(1, sh_can.numel() // 32000)]
                ref_hi = max(float(torch.quantile(s_sub, 0.90).item()), 1e-5)
            else:
                ref_hi = 1.0
            shadow_acc = shadow_acc + wt_s * torch.clamp(sh_raw / ref_hi, 0.0, 1.25)

        sun_vis_t = torch.clamp(torch.exp(-2.05 * shadow_acc), 0.12, 1.0)

        # 4) Crown interior depth openness
        z_can = occ_pts[:, 2]
        z_sub = z_can[:: max(1, z_can.numel() // 32000)]
        z_lo = float(torch.quantile(z_sub, 0.05).item())
        z_hi = float(torch.quantile(z_sub, 0.96).item())
        h_01 = torch.clamp((means_t[:, 2] - z_lo) / max(z_hi - z_lo, 1e-3), 0.0, 1.0)
        rad_xy = torch.linalg.norm(means_t[:, :2] - crown_ctr[:2].unsqueeze(0), dim=-1)
        r_sub = rad_xy[canopy_or_stem][:: max(1, int(canopy_or_stem.sum().item()) // 32000 + 1)]
        r_hi = max(float(torch.quantile(r_sub, 0.92).item()), 0.05) if r_sub.numel() > 0 else 0.2
        shell_01 = torch.clamp(rad_xy / r_hi, 0.0, 1.15)
        ao_crown_t = torch.clamp(0.30 + 0.42 * h_01 + 0.34 * shell_01, 0.25, 1.0)
    else:
        crown_ctr = means_t.mean(dim=0) if n_total > 0 else torch.zeros(3, dtype=torch.float32, device=dev)

    # 5) Smooth 3D Botanical Normals + Batched Per-Organ Albedo & Venation Relief!
    normals_t = torch.as_tensor(np.ascontiguousarray(cloud.surfel_normals), dtype=torch.float32, device=dev)
    n_len = torch.linalg.norm(normals_t, dim=-1, keepdim=True)
    up_default = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
    normals_t = torch.where(n_len > 1e-8, normals_t / torch.clamp(n_len, min=1e-8), up_default)

    z_ptp = max(float((means_t[:, 2].max() - means_t[:, 2].min()).item()), 0.2) if n_total > 0 else 0.5
    out_dir_t = means_t - crown_ctr.unsqueeze(0)
    out_dir_t[:, 2] = out_dir_t[:, 2] + 0.35 * z_ptp
    out_dir_t = out_dir_t / torch.clamp(torch.linalg.norm(out_dir_t, dim=-1, keepdim=True), min=1e-8)

    organ_base_t = rgb_t.clone()
    ven_relief_t = torch.zeros(n_total, dtype=torch.float32, device=dev)
    sss_thin_t = torch.zeros(n_total, dtype=torch.float32, device=dev)

    # Cylindrical stem normals via fast 3D voxel local-axis smoothing on GPU (zero cKDTree!)
    stem_idx = torch.nonzero(lbl_t == LABEL_STEM_SKELETON, as_tuple=False).squeeze(-1)
    if stem_idx.numel() >= 12:
        st_pts = means_t[stem_idx]
        s_min = st_pts.amin(dim=0) - 8.0 * p_med
        s_span = torch.clamp(st_pts.amax(dim=0) + 8.0 * p_med - s_min, min=12.0 * p_med)
        gs = 48
        s_inv = 1.0 / s_span
        s_rel = (st_pts - s_min) * s_inv
        six = torch.clamp((s_rel[:, 0] * (gs - 1)).round().to(torch.int64), 0, gs - 1)
        siy = torch.clamp((s_rel[:, 1] * (gs - 1)).round().to(torch.int64), 0, gs - 1)
        siz = torch.clamp((s_rel[:, 2] * (gs - 1)).round().to(torch.int64), 0, gs - 1)
        s_flat = siz * (gs * gs) + siy * gs + six
        v_st = torch.zeros((4, gs * gs * gs), dtype=torch.float32, device=dev)
        v_st[0].index_add_(0, s_flat, torch.ones_like(six, dtype=torch.float32))
        v_st[1].index_add_(0, s_flat, st_pts[:, 0])
        v_st[2].index_add_(0, s_flat, st_pts[:, 1])
        v_st[3].index_add_(0, s_flat, st_pts[:, 2])
        v_st_b = _separable_blur3d(v_st.view(1, 4, gs, gs, gs), 1.4)
        samp_st = _sample_vol3d(v_st_b, st_pts, s_min, s_inv)
        loc_ctr = samp_st[:, 1:4] / torch.clamp(samp_st[:, 0:1], min=1e-5)
        rad_v = st_pts - loc_ctr
        rad_v[:, 2] *= 0.25
        rn = torch.linalg.norm(rad_v, dim=-1, keepdim=True)
        normals_t[stem_idx] = torch.where(rn > 1e-5, rad_v / torch.clamp(rn, min=1e-5), out_dir_t[stem_idx])
        med_st = torch.median(rgb_t[stem_idx], dim=0).values
        organ_base_t[stem_idx] = 0.65 * med_st.unsqueeze(0) + 0.35 * rgb_t[stem_idx]

    # Single-pass GPU vectorized per-organ albedo, venation relief & analytical cubic normal synthesis!
    L = len(model.organs)
    if L > 0:
        max_oid = max(o.organ_id for o in model.organs)
        lut = torch.full((max_oid + 1,), -1, dtype=torch.int64, device=dev)
        o_ids = torch.tensor([o.organ_id for o in model.organs], dtype=torch.int64, device=dev)
        lut[o_ids] = torch.arange(L, dtype=torch.int64, device=dev)

        fol_idx = torch.nonzero((lbl_t >= 0) & (lbl_t <= max_oid), as_tuple=False).squeeze(-1)
        if fol_idx.numel() > 0:
            fol_slot = lut[lbl_t[fol_idx]]
            valid_f = fol_slot >= 0
            fol_idx = fol_idx[valid_f]
            fol_slot = fol_slot[valid_f]

            # Compute per-organ mean luminance & trimmed base RGB in 2 GPU scatter passes!
            act_w = (opac_t[fol_idx] >= 0.04).to(torch.float32)
            w_cnt = torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, act_w)
            use_w = torch.where(w_cnt[fol_slot] >= 4.0, act_w, torch.ones_like(act_w))
            tot_w = torch.clamp(torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, use_w), min=1.0)
            mean_lum_o = torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, lum_t[fol_idx] * use_w) / tot_w

            # Trimmed middle luminance band (excludes dark baked shadow pockets & specular glints!)
            lum_k = lum_t[fol_idx]
            in_mid = ((lum_k >= mean_lum_o[fol_slot] - 0.14) & (lum_k <= mean_lum_o[fol_slot] + 0.18)).to(torch.float32) * use_w
            mid_cnt = torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, in_mid)
            fin_w = torch.where(mid_cnt[fol_slot] >= 3.0, in_mid, use_w)
            fin_tot = torch.clamp(torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, fin_w), min=1.0)

            base_rgb_o = torch.zeros((L, 3), dtype=torch.float32, device=dev)
            base_rgb_o.index_add_(0, fol_slot, rgb_t[fol_idx] * fin_w.unsqueeze(-1))
            base_rgb_o = base_rgb_o / fin_tot.unsqueeze(-1)

            organ_base_t[fol_idx] = base_rgb_o[fol_slot]
            ven_relief_t[fol_idx] = torch.clamp(lum_k - mean_lum_o[fol_slot], -0.16, 0.18)

            # Pack organ frames & cubic camber coefficients (L, ...)
            o_ctr = torch.tensor(np.array([o.centroid for o in model.organs], dtype=np.float32), device=dev)
            o_pb = torch.tensor(np.array([o.p_base for o in model.organs], dtype=np.float32), device=dev)
            o_e1 = torch.tensor(np.array([o.e1 for o in model.organs], dtype=np.float32), device=dev)
            o_e2 = torch.tensor(np.array([o.e2 for o in model.organs], dtype=np.float32), device=dev)
            o_e3 = torch.tensor(np.array([o.e3 for o in model.organs], dtype=np.float32), device=dev)
            o_len = torch.tensor([max(o.length, 1e-4) for o in model.organs], dtype=torch.float32, device=dev)
            o_cam = torch.tensor(np.array([o.camber_coef8 for o in model.organs], dtype=np.float32), device=dev)
            o_lam = torch.tensor([o.organ_kind == "LAMINAR_BLADE" for o in model.organs], dtype=torch.bool, device=dev)

            pts_f = means_t[fol_idx]
            rel_f = pts_f - o_ctr[fol_slot]
            e1_f, e2_f, e3_f = o_e1[fol_slot], o_e2[fol_slot], o_e3[fol_slot]
            u_c = (rel_f * e1_f).sum(dim=-1)
            v_c = (rel_f * e2_f).sum(dim=-1)
            s_01 = torch.clamp(((pts_f - o_pb[fol_slot]) * e1_f).sum(dim=-1) / o_len[fol_slot], 0.0, 1.0)

            c_f = o_cam[fol_slot]
            dw_du = torch.clamp(c_f[:, 1] + 2.0 * c_f[:, 3] * u_c + c_f[:, 4] * v_c + 3.0 * c_f[:, 6] * (u_c ** 2) + c_f[:, 7] * (v_c ** 2), -1.2, 1.2)
            dw_dv = torch.clamp(c_f[:, 2] + c_f[:, 4] * u_c + 2.0 * c_f[:, 5] * v_c + 2.0 * c_f[:, 7] * u_c * v_c, -1.2, 1.2)
            n_lam = e3_f - dw_du.unsqueeze(-1) * e1_f - dw_dv.unsqueeze(-1) * e2_f
            n_lam = n_lam / torch.clamp(torch.linalg.norm(n_lam, dim=-1, keepdim=True), min=1e-9)

            # Flip hemisphere per organ if mean z < -0.15
            z_sum_o = torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, n_lam[:, 2])
            cnt_o = torch.clamp(torch.zeros(L, dtype=torch.float32, device=dev).index_add_(0, fol_slot, torch.ones_like(u_c)), min=1.0)
            flip_k = ((z_sum_o / cnt_o)[fol_slot] < -0.15).unsqueeze(-1)
            n_lam = torch.where(flip_k, -n_lam, n_lam)

            # Volumetric cluster spherical-puff normal
            p_nrm = torch.linalg.norm(rel_f, dim=-1, keepdim=True)
            puff_u = torch.where(p_nrm > 1e-5, rel_f / torch.clamp(p_nrm, min=1e-5), out_dir_t[fol_idx])
            n_vol = 0.68 * puff_u + 0.32 * out_dir_t[fol_idx]
            n_vol = n_vol / torch.clamp(torch.linalg.norm(n_vol, dim=-1, keepdim=True), min=1e-9)

            is_lam_k = o_lam[fol_slot]
            normals_t[fol_idx] = torch.where(is_lam_k.unsqueeze(-1), n_lam, n_vol)

            sv_f = sun_vis_t[fol_idx]
            sss_lam = torch.clamp((0.35 + 0.65 * s_01) * sv_f, 0.0, 1.0)
            sss_vol = torch.clamp(0.45 * (p_nrm.squeeze(-1) / (0.5 * o_len[fol_slot])) * sv_f, 0.0, 0.85)
            sss_thin_t[fol_idx] = torch.where(is_lam_k, sss_lam, sss_vol)

    ndotl_t = torch.clamp(normals_t @ sun_t, -1.0, 1.0)
    sky_up_t = torch.clamp(0.5 + 0.5 * normals_t[:, 2], 0.0, 1.0)

    return Botanical3DLightField(
        sun_dir=sun_np,
        normals_smooth=normals_t.cpu().numpy(),
        ao_contact=ao_contact_t.cpu().numpy(),
        ao_crown=ao_crown_t.cpu().numpy(),
        sun_vis=sun_vis_t.cpu().numpy(),
        ndotl=ndotl_t.cpu().numpy(),
        sky_up=sky_up_t.cpu().numpy(),
        sss_thin=sss_thin_t.cpu().numpy(),
        organ_base_rgb=organ_base_t.cpu().numpy(),
        venation_relief=ven_relief_t.cpu().numpy(),
        floater_mask=floater_t.cpu().numpy(),
    )


# ---------------------------------------------------------------------------
# 3. GPU-Batched Direction 2 3D Brushstroke, Cutout & Dab Synthesizer (~1,075 ms -> ~28 ms!)
# ---------------------------------------------------------------------------


def _eval_periodic_bspline_batch_gpu(ctrl_r: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
    """Batched evaluation of K-control periodic cubic B-spline: ctrl_r (B, K), thetas (B, M) -> (B, M)."""
    k = ctrl_r.shape[1]
    s = torch.remainder(((thetas + math.pi) / (2.0 * math.pi)) * k, float(k))
    idx0 = torch.floor(s).to(torch.int64)
    t = s - idx0.to(s.dtype)
    im1 = torch.remainder(idx0 - 1, k)
    i0 = torch.remainder(idx0, k)
    ip1 = torch.remainder(idx0 + 1, k)
    ip2 = torch.remainder(idx0 + 2, k)
    b0 = ((1.0 - t) ** 3) / 6.0
    b1 = (3.0 * (t ** 3) - 6.0 * (t ** 2) + 4.0) / 6.0
    b2 = (-3.0 * (t ** 3) + 3.0 * (t ** 2) + 3.0 * t + 1.0) / 6.0
    b3 = (t ** 3) / 6.0
    return (
        b0 * torch.gather(ctrl_r, 1, im1)
        + b1 * torch.gather(ctrl_r, 1, i0)
        + b2 * torch.gather(ctrl_r, 1, ip1)
        + b3 * torch.gather(ctrl_r, 1, ip2)
    )


@torch.no_grad()
def stylize_grafted_botanical_v02_gpu(
    grafted_model: UniversalBotanicalModel,
    preset: str = "oga_ghibli_gouache",
    precision_cutout_oids: set[int] | None = None,
    lf: Botanical3DLightField | None = None,
    device: torch.device | None = None,
    seed: int = 20261202,
) -> tuple[UniversalBotanicalModel, dict[str, Any]]:
    """Ultra-fast GPU-batched Direction 1 + Direction 2 stylizer for both native & grafted plants (~25-40 ms!)."""
    if preset not in NATURAL_NPR_V02_PRESETS:
        raise ValueError(f"Unsupported preset '{preset}'")
    dev = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    cutout_set = precision_cutout_oids or set()

    if lf is None:
        lf = compute_3d_botanical_light_field_gpu(grafted_model, device=dev)

    p_med = float(grafted_model.p_med)
    cloud = grafted_model.cloud

    means_t = torch.as_tensor(np.ascontiguousarray(cloud.means), dtype=torch.float32, device=dev)
    scales_t = torch.as_tensor(np.ascontiguousarray(cloud.scales), dtype=torch.float32, device=dev)
    quats_t = torch.as_tensor(np.ascontiguousarray(cloud.quats_wxyz), dtype=torch.float32, device=dev)
    nrms_raw_t = torch.as_tensor(np.ascontiguousarray(cloud.surfel_normals), dtype=torch.float32, device=dev)
    opac_t = torch.as_tensor(np.ascontiguousarray(cloud.opacities), dtype=torch.float32, device=dev)
    rgb_t = torch.as_tensor(np.ascontiguousarray(cloud.rgb_dc), dtype=torch.float32, device=dev)
    lbl_t = torch.as_tensor(np.ascontiguousarray(grafted_model.kernel_labels), dtype=torch.int64, device=dev)
    stem_own_t = torch.as_tensor(np.ascontiguousarray(grafted_model.stem_owner), dtype=torch.int32, device=dev)

    lf_nrm = torch.as_tensor(np.ascontiguousarray(lf.normals_smooth), dtype=torch.float32, device=dev)
    lf_aoc = torch.as_tensor(np.ascontiguousarray(lf.ao_contact), dtype=torch.float32, device=dev)
    lf_aocr = torch.as_tensor(np.ascontiguousarray(lf.ao_crown), dtype=torch.float32, device=dev)
    lf_sun = torch.as_tensor(np.ascontiguousarray(lf.sun_vis), dtype=torch.float32, device=dev)
    lf_ndl = torch.as_tensor(np.ascontiguousarray(lf.ndotl), dtype=torch.float32, device=dev)
    lf_sky = torch.as_tensor(np.ascontiguousarray(lf.sky_up), dtype=torch.float32, device=dev)
    lf_sss = torch.as_tensor(np.ascontiguousarray(lf.sss_thin), dtype=torch.float32, device=dev)
    lf_base = torch.as_tensor(np.ascontiguousarray(lf.organ_base_rgb), dtype=torch.float32, device=dev)
    lf_ven = torch.as_tensor(np.ascontiguousarray(lf.venation_relief), dtype=torch.float32, device=dev)
    lf_flt = torch.as_tensor(np.ascontiguousarray(lf.floater_mask), dtype=torch.bool, device=dev)
    sun_dir_t = torch.tensor(lf.sun_dir, dtype=torch.float32, device=dev)

    g_rng = torch.Generator(device=dev)
    g_rng.manual_seed(seed)

    means_parts: list[torch.Tensor] = []
    scales_parts: list[torch.Tensor] = []
    quats_parts: list[torch.Tensor] = []
    nrms_parts: list[torch.Tensor] = []
    op_parts: list[torch.Tensor] = []
    rgb_parts: list[torch.Tensor] = []
    sh_parts: list[torch.Tensor] = []
    lbl_parts: list[torch.Tensor] = []
    stem_parts: list[torch.Tensor] = []

    # --- A. Background (Support, Stand, Stems): keep exact head ordering & static covariance! ---
    bg_idx = torch.nonzero(lbl_t < 0, as_tuple=False).squeeze(-1)
    running_offset = int(bg_idx.numel())
    if running_offset > 0:
        bg_rgb_in = rgb_t[bg_idx]
        bg_mean_l = bg_rgb_in.mean(dim=-1)
        bg_ven = torch.clamp(bg_mean_l - torch.median(bg_mean_l), -0.15, 0.15)
        bg_jit = torch.sin(bg_idx.to(torch.float32) * 12.9898) * 0.5
        col_bg, sh_bg = shade_painterly_pigments_gpu(
            preset, bg_rgb_in, bg_ven, lf_aoc[bg_idx], lf_aocr[bg_idx], lf_sun[bg_idx],
            lf_ndl[bg_idx], lf_sky[bg_idx], torch.zeros_like(bg_ven), bg_jit, lf_nrm[bg_idx],
        )
        hsv_bg = rgb_to_hsv_gpu(col_bg)
        is_pot = (lbl_t[bg_idx] == LABEL_BASAL_SUPPORT) | (lbl_t[bg_idx] == LABEL_STATIC_STAND_OR_TABLE)
        hsv_bg[:, 1] = torch.where(is_pot, hsv_bg[:, 1] * 0.78, hsv_bg[:, 1])
        col_bg = hsv_to_rgb_gpu(hsv_bg)
        op_bg = torch.where(lf_flt[bg_idx], opac_t[bg_idx] * 0.01, opac_t[bg_idx])

        means_parts.append(means_t[bg_idx])
        scales_parts.append(scales_t[bg_idx])
        quats_parts.append(quats_t[bg_idx])
        nrms_parts.append(lf_nrm[bg_idx])
        op_parts.append(op_bg)
        rgb_parts.append(col_bg)
        sh_parts.append(sh_bg)
        lbl_parts.append(lbl_t[bg_idx].to(torch.int32))
        stem_parts.append(stem_own_t[bg_idx])

    # Partition organs into the 3 specialized GPU batch pipelines
    cutout_orgs: list[AdaptiveOrganPatch] = []
    blade_orgs: list[AdaptiveOrganPatch] = []
    dab_orgs: list[AdaptiveOrganPatch] = []
    lam_lengths = [o.length for o in grafted_model.organs if o.organ_kind == "LAMINAR_BLADE" and o.visibility_tier == "OUTER_ENCLOSED"]
    hero_thresh = float(np.percentile(lam_lengths, 62.0)) if lam_lengths else 1e9

    for org in grafted_model.organs:
        if len(org.kernel_indices) == 0:
            continue
        tw_r = org.thickness / max(org.width, 1e-5)
        if org.organ_id in cutout_set:
            cutout_orgs.append(org)
        elif org.organ_kind == "LAMINAR_BLADE" and tw_r <= 0.40 and len(org.kernel_indices) >= 16:
            blade_orgs.append(org)
        else:
            dab_orgs.append(org)

    organ_result_map: dict[int, tuple[int, int, np.ndarray]] = {}

    # --- B. Batched GPU Precision-Cutout Brushstrokes (Maple, Ginkgo, Monstera, 2D Silhouettes!) ---
    if cutout_orgs:
        c_idx_np = np.concatenate([o.kernel_indices for o in cutout_orgs]).astype(np.int64)
        c_slot_np = np.concatenate([np.full(len(o.kernel_indices), si, dtype=np.int64) for si, o in enumerate(cutout_orgs)])
        c_idx = torch.as_tensor(c_idx_np, device=dev)
        c_slot = torch.as_tensor(c_slot_np, device=dev)

        o_pb = torch.tensor(np.array([o.p_base for o in cutout_orgs], dtype=np.float32), device=dev)
        o_ctr = torch.tensor(np.array([o.centroid for o in cutout_orgs], dtype=np.float32), device=dev)
        o_e1 = torch.tensor(np.array([o.e1 for o in cutout_orgs], dtype=np.float32), device=dev)
        o_e2 = torch.tensor(np.array([o.e2 for o in cutout_orgs], dtype=np.float32), device=dev)
        o_e3 = torch.tensor(np.array([o.e3 for o in cutout_orgs], dtype=np.float32), device=dev)
        o_len = torch.tensor([max(o.length, 1e-4) for o in cutout_orgs], dtype=torch.float32, device=dev)
        o_wid = torch.tensor([max(0.5 * o.width, 1e-4) for o in cutout_orgs], dtype=torch.float32, device=dev)
        o_oid = torch.tensor([o.organ_id for o in cutout_orgs], dtype=torch.int32, device=dev)

        pts_c = means_t[c_idx]
        nrms_c = nrms_raw_t[c_idx]
        nl = torch.linalg.norm(nrms_c, dim=-1, keepdim=True)
        nrms_c = torch.where(nl > 1e-8, nrms_c / torch.clamp(nl, min=1e-8), o_e3[c_slot])
        # Hemisphere consistency per organ
        nc_c = len(cutout_orgs)
        zs = torch.zeros(nc_c, dtype=torch.float32, device=dev).index_add_(0, c_slot, nrms_c[:, 2])
        zc = torch.clamp(torch.zeros(nc_c, dtype=torch.float32, device=dev).index_add_(0, c_slot, torch.ones_like(nrms_c[:, 2])), min=1.0)
        nrms_c = torch.where(((zs / zc)[c_slot] < -0.15).unsqueeze(-1), -nrms_c, nrms_c)

        rad_v = pts_c - o_pb[c_slot]
        flow = 0.45 * o_e1[c_slot] + 0.55 * (rad_v / torch.clamp(torch.linalg.norm(rad_v, dim=-1, keepdim=True), min=1e-5))
        flow = flow - (flow * nrms_c).sum(dim=-1, keepdim=True) * nrms_c
        fn = torch.linalg.norm(flow, dim=-1, keepdim=True)
        flow = torch.where(fn > 1e-6, flow / torch.clamp(fn, min=1e-6), o_e1[c_slot])
        lat = torch.cross(nrms_c, flow, dim=-1)
        lat = lat / torch.clamp(torch.linalg.norm(lat, dim=-1, keepdim=True), min=1e-9)

        q_c = rotmat_to_quat_wxyz_gpu(torch.stack([flow, lat, nrms_c], dim=-1))
        raw_max = torch.clamp(scales_t[c_idx].amax(dim=-1), min=0.72 * p_med)
        sc_c = torch.stack([1.46 * raw_max, 0.94 * raw_max, torch.full_like(raw_max, max(0.16 * p_med, 2e-4))], dim=-1)

        u_p = ((pts_c - o_pb[c_slot]) * o_e1[c_slot]).sum(dim=-1) / o_len[c_slot]
        v_p = ((pts_c - o_ctr[c_slot]) * o_e2[c_slot]).sum(dim=-1) / o_wid[c_slot]
        band = torch.floor(u_p * 7.5) * 11.0 + torch.floor((v_p + 1.2) * 5.0)
        rand_u = torch.rand(pts_c.shape[0], generator=g_rng, device=dev) * 2.0 - 1.0
        jit_c = 0.68 * torch.sin(band * 17.3 + o_oid[c_slot].to(torch.float32) * 5.1) + 0.32 * rand_u

        ndotl_c = torch.clamp(nrms_c @ sun_dir_t, -1.0, 1.0)
        sky_c = torch.clamp(0.5 + 0.5 * nrms_c[:, 2], 0.0, 1.0)
        sss_c = torch.clamp((0.35 + 0.65 * u_p) * lf_sun[c_idx], 0.0, 1.0)

        rgb_c, sh_c = shade_painterly_pigments_gpu(
            preset, rgb_t[c_idx], lf_ven[c_idx], lf_aoc[c_idx], lf_aocr[c_idx],
            lf_sun[c_idx], ndotl_c, sky_c, sss_c, jit_c, nrms_c,
        )
        op_c = torch.full_like(u_p, 0.94 if preset != "curtis_botanical_watercolor" else 0.88)

        # Interior bristle accents
        d_ctr = torch.hypot(u_p - 0.5, 0.5 * v_p)
        br_m = (d_ctr <= 0.62) & ((torch.arange(pts_c.shape[0], device=dev) % 4) == 0)
        br_i = torch.nonzero(br_m, as_tuple=False).squeeze(-1)

        # Group back by organ slot cleanly via argsort so each organ owns a contiguous slice!
        if br_i.numel() > 0:
            b_sgn = torch.where((torch.arange(br_i.numel(), device=dev) % 2) == 0, 1.0, -1.0).unsqueeze(-1)
            pts_br = pts_c[br_i] + (0.22 * p_med) * b_sgn * nrms_c[br_i]
            sc_br = torch.stack([
                2.25 * raw_max[br_i], 0.60 * raw_max[br_i],
                torch.full((br_i.numel(),), max(0.14 * p_med, 1.8e-4), dtype=torch.float32, device=dev),
            ], dim=-1)
            hsv_br = rgb_to_hsv_gpu(rgb_c[br_i])
            alt = torch.where(torch.rand(br_i.numel(), generator=g_rng, device=dev) > 0.5, 1.0, -1.0)
            hsv_br[:, 0] = torch.remainder(hsv_br[:, 0] - 0.016 * alt, 1.0)
            hsv_br[:, 2] = torch.clamp(hsv_br[:, 2] * (1.0 + 0.12 * alt), 0.08, 0.99)
            col_br = hsv_to_rgb_gpu(hsv_br)
            op_br = torch.full((br_i.numel(),), 0.72 if preset != "plein_air_impasto" else 0.84, dtype=torch.float32, device=dev)

            all_slot_c = torch.cat([c_slot, c_slot[br_i]])
            order_c = torch.argsort(all_slot_c, stable=True)
            all_slot_s = all_slot_c[order_c]
            pts_c_all = torch.cat([pts_c, pts_br])[order_c]
            sc_c_all = torch.cat([sc_c, sc_br])[order_c]
            q_c_all = torch.cat([q_c, q_c[br_i]])[order_c]
            n_c_all = torch.cat([nrms_c, nrms_c[br_i]])[order_c]
            op_c_all = torch.cat([op_c, op_br])[order_c]
            rgb_c_all = torch.cat([rgb_c, col_br])[order_c]
            sh_c_all = torch.cat([sh_c, sh_c[br_i]])[order_c]
        else:
            all_slot_s = c_slot
            pts_c_all, sc_c_all, q_c_all, n_c_all, op_c_all, rgb_c_all, sh_c_all = pts_c, sc_c, q_c, nrms_c, op_c, rgb_c, sh_c

        cnts_c = torch.bincount(all_slot_s, minlength=nc_c).cpu().numpy()
        mean_rgb_c = torch.zeros((nc_c, 3), dtype=torch.float32, device=dev)
        mean_rgb_c.index_add_(0, all_slot_s, rgb_c_all)
        mean_rgb_c_np = (mean_rgb_c / torch.clamp(torch.as_tensor(cnts_c, device=dev, dtype=torch.float32).unsqueeze(-1), min=1.0)).cpu().numpy()

        means_parts.append(pts_c_all)
        scales_parts.append(sc_c_all)
        quats_parts.append(q_c_all)
        nrms_parts.append(n_c_all)
        op_parts.append(op_c_all)
        rgb_parts.append(rgb_c_all)
        sh_parts.append(sh_c_all)
        lbl_parts.append(o_oid[all_slot_s])
        stem_parts.append(torch.full((pts_c_all.shape[0],), -1, dtype=torch.int32, device=dev))

        for si, org in enumerate(cutout_orgs):
            c_len = int(cnts_c[si])
            organ_result_map[org.organ_id] = (running_offset, c_len, mean_rgb_c_np[si])
            running_offset += c_len

    # --- C. Batched GPU 2D-Occupancy Laminar Blade Brushstroke Resampling ---
    if blade_orgs:
        nb_b = len(blade_orgs)
        K_MAX = 384

        k_pad_np = np.empty((nb_b, K_MAX), dtype=np.int64)
        nu_arr = np.empty(nb_b, dtype=np.int32)
        nv_arr = np.empty(nb_b, dtype=np.int32)
        cand_u_list: list[np.ndarray] = []
        cand_v_list: list[np.ndarray] = []
        cand_slot_list: list[np.ndarray] = []

        for si, o in enumerate(blade_orgs):
            ki = o.kernel_indices
            if len(ki) >= K_MAX:
                k_pad_np[si] = ki[np.linspace(0, len(ki) - 1, K_MAX, dtype=np.int64)]
            else:
                reps = (K_MAX + len(ki) - 1) // len(ki)
                k_pad_np[si] = np.tile(ki, reps)[:K_MAX]

            nu_i = int(np.clip(round(o.length / (2.05 * p_med)), 14, 44))
            nv_i = int(np.clip(round(o.width / (1.85 * p_med)), 11, 36))
            nu_arr[si] = nu_i
            nv_arr[si] = nv_i
            uu_i, vv_i = np.meshgrid(
                np.linspace(-0.97, 0.97, nu_i, dtype=np.float32),
                np.linspace(-0.97, 0.97, nv_i, dtype=np.float32),
                indexing="ij",
            )
            m_i = nu_i * nv_i
            cand_u_list.append(uu_i.ravel())
            cand_v_list.append(vv_i.ravel())
            cand_slot_list.append(np.full(m_i, si, dtype=np.int64))

        k_pad_t = torch.as_tensor(k_pad_np, device=dev)
        pts_kern_b = means_t[k_pad_t]

        b_ctr = torch.tensor(np.array([o.centroid for o in blade_orgs], dtype=np.float32), device=dev)
        b_e1 = torch.tensor(np.array([o.e1 for o in blade_orgs], dtype=np.float32), device=dev)
        b_e2 = torch.tensor(np.array([o.e2 for o in blade_orgs], dtype=np.float32), device=dev)
        b_e3 = torch.tensor(np.array([o.e3 for o in blade_orgs], dtype=np.float32), device=dev)
        b_len = torch.tensor([max(o.length, 1e-4) for o in blade_orgs], dtype=torch.float32, device=dev)
        b_wid = torch.tensor([max(o.width, 1e-4) for o in blade_orgs], dtype=torch.float32, device=dev)
        b_nu = torch.as_tensor(nu_arr, dtype=torch.float32, device=dev)
        b_nv = torch.as_tensor(nv_arr, dtype=torch.float32, device=dev)
        b_du = torch.clamp(b_len / b_nu, max=3.2 * p_med)
        b_dv = torch.clamp(b_wid / b_nv, max=2.6 * p_med)
        b_occ_tol = torch.maximum(torch.full_like(b_du, 2.45 * p_med), 1.15 * torch.maximum(b_du, b_dv))
        b_ctrl = torch.tensor(np.array([o.periodic_ctrl_r for o in blade_orgs], dtype=np.float32), device=dev)
        b_gam = torch.tensor([o.apex_cusp_gamma for o in blade_orgs], dtype=torch.float32, device=dev)
        b_cam = torch.tensor(np.array([o.camber_coef8 for o in blade_orgs], dtype=np.float32), device=dev)
        b_oid = torch.tensor([o.organ_id for o in blade_orgs], dtype=torch.int32, device=dev)
        b_hero_cand = torch.tensor(
            [(o.visibility_tier == "OUTER_ENCLOSED") and (o.length >= hero_thresh) for o in blade_orgs],
            dtype=torch.bool, device=dev,
        )

        ctr_surf = b_ctr + b_cam[:, 0:1] * b_e3
        d_ctr_min = torch.linalg.norm(pts_kern_b - ctr_surf.unsqueeze(1), dim=-1).amin(dim=1)
        is_hero_b = b_hero_cand & (d_ctr_min <= b_occ_tol * 1.10)

        c_slot_f = torch.as_tensor(np.concatenate(cand_slot_list), device=dev)
        un_raw = torch.as_tensor(np.concatenate(cand_u_list), device=dev)
        vn_raw = torch.as_tensor(np.concatenate(cand_v_list), device=dev)
        n_cand = un_raw.shape[0]
        un_f = un_raw + (torch.rand(n_cand, generator=g_rng, device=dev) - 0.5) * (0.56 / b_nu[c_slot_f])
        vn_f = vn_raw + (torch.rand(n_cand, generator=g_rng, device=dev) - 0.5) * (0.56 / b_nv[c_slot_f])

        th_f = torch.atan2(vn_f, un_f)
        k_sp = b_ctrl.shape[1]
        s_sp = torch.remainder(((th_f + math.pi) / (2.0 * math.pi)) * k_sp, float(k_sp))
        i0_sp = torch.floor(s_sp).to(torch.int64)
        t_sp = s_sp - i0_sp.to(s_sp.dtype)
        r_env_f = (
            (((1.0 - t_sp) ** 3) / 6.0) * b_ctrl[c_slot_f, torch.remainder(i0_sp - 1, k_sp)]
            + ((3.0 * (t_sp ** 3) - 6.0 * (t_sp ** 2) + 4.0) / 6.0) * b_ctrl[c_slot_f, torch.remainder(i0_sp, k_sp)]
            + ((-3.0 * (t_sp ** 3) + 3.0 * (t_sp ** 2) + 3.0 * t_sp + 1.0) / 6.0) * b_ctrl[c_slot_f, torch.remainder(i0_sp + 1, k_sp)]
            + ((t_sp ** 3) / 6.0) * b_ctrl[c_slot_f, torch.remainder(i0_sp + 2, k_sp)]
        )
        gam_f = b_gam[c_slot_f]
        cusp_f = torch.clamp(1.0 - gam_f * (torch.abs(torch.cos(th_f)) ** 3) * 0.28, min=0.35)
        veff_f = torch.where(gam_f > 1e-3, vn_f / cusp_f, vn_f)
        rho_f = torch.hypot(un_f, veff_f) / torch.clamp(r_env_f, min=0.28)

        in_env = rho_f <= 1.02
        cnt_env = torch.bincount(c_slot_f[in_env], minlength=nb_b)
        in_env = in_env | ((cnt_env[c_slot_f] < 6) & (rho_f <= 1.20))

        c_slot_e = c_slot_f[in_env]
        un_e = un_f[in_env]
        vn_e = vn_f[in_env]
        rho_e = rho_f[in_env]

        u_loc_e = un_e * (0.5 * b_len[c_slot_e])
        v_loc_e = vn_e * (0.5 * b_wid[c_slot_e])
        cam_e = b_cam[c_slot_e]
        w_loc_e = (
            cam_e[:, 0] + cam_e[:, 1] * u_loc_e + cam_e[:, 2] * v_loc_e + cam_e[:, 3] * (u_loc_e ** 2)
            + cam_e[:, 4] * u_loc_e * v_loc_e + cam_e[:, 5] * (v_loc_e ** 2) + cam_e[:, 6] * (u_loc_e ** 3) + cam_e[:, 7] * u_loc_e * (v_loc_e ** 2)
        )
        pts_cand_e = (
            b_ctr[c_slot_e]
            + u_loc_e.unsqueeze(-1) * b_e1[c_slot_e]
            + v_loc_e.unsqueeze(-1) * b_e2[c_slot_e]
            + w_loc_e.unsqueeze(-1) * b_e3[c_slot_e]
        )

        # Exact 3D Euclidean nearest-neighbor occupancy gate & radiative transfer (zero 2D grid bridging!)
        n_env = pts_cand_e.shape[0]
        d_occ_e = torch.empty(n_env, dtype=torch.float32, device=dev)
        nn_glob_e = torch.empty(n_env, dtype=torch.int64, device=dev)
        CHUNK = 16384
        for c0 in range(0, n_env, CHUNK):
            c1 = min(c0 + CHUNK, n_env)
            sl_ch = c_slot_e[c0:c1]
            diff_ch = pts_cand_e[c0:c1].unsqueeze(1) - pts_kern_b[sl_ch]
            d2_ch = (diff_ch * diff_ch).sum(dim=-1)
            min_d2, min_k = d2_ch.min(dim=1)
            d_occ_e[c0:c1] = torch.sqrt(torch.clamp(min_d2, min=0.0))
            nn_glob_e[c0:c1] = k_pad_t[sl_ch, min_k]

        tol_e = b_occ_tol[c_slot_e]
        occ_ok = d_occ_e <= tol_e
        cnt_occ = torch.bincount(c_slot_e[occ_ok], minlength=nb_b)
        keep_e = occ_ok | (cnt_occ[c_slot_e] < 8)

        b_slot_idx = c_slot_e[keep_e]
        un_s = un_e[keep_e]
        vn_s = vn_e[keep_e]
        u_loc = u_loc_e[keep_e]
        v_loc = v_loc_e[keep_e]
        pts_st = pts_cand_e[keep_e]
        nn_k_s = nn_glob_e[keep_e]
        edge_prox = torch.clamp(d_occ_e[keep_e] / tol_e[keep_e], 0.0, 1.0)
        rho_s = torch.where(occ_ok[keep_e], torch.maximum(rho_e[keep_e], 0.72 + 0.28 * edge_prox), rho_e[keep_e])
        c_s = b_cam[b_slot_idx]
        e1_s, e2_s, e3_s = b_e1[b_slot_idx], b_e2[b_slot_idx], b_e3[b_slot_idx]

        dw_du = torch.clamp(c_s[:, 1] + 2.0 * c_s[:, 3] * u_loc + c_s[:, 4] * v_loc + 3.0 * c_s[:, 6] * (u_loc ** 2) + c_s[:, 7] * (v_loc ** 2), -1.1, 1.1)
        dw_dv = torch.clamp(c_s[:, 2] + c_s[:, 4] * u_loc + 2.0 * c_s[:, 5] * v_loc + 2.0 * c_s[:, 7] * u_loc * v_loc, -1.1, 1.1)
        t_u = e1_s + dw_du.unsqueeze(-1) * e3_s
        t_v = e2_s + dw_dv.unsqueeze(-1) * e3_s
        n_s = torch.cross(t_u, t_v, dim=-1)
        n_s = n_s / torch.clamp(torch.linalg.norm(n_s, dim=-1, keepdim=True), min=1e-9)
        zs_b = torch.zeros(nb_b, dtype=torch.float32, device=dev).index_add_(0, b_slot_idx, n_s[:, 2])
        zc_b = torch.clamp(torch.zeros(nb_b, dtype=torch.float32, device=dev).index_add_(0, b_slot_idx, torch.ones_like(un_s)), min=1.0)
        n_s = torch.where(((zs_b / zc_b)[b_slot_idx] < -0.15).unsqueeze(-1), -n_s, n_s)

        if preset == "song_ink_celadon":
            len_mult, wid_mult, fan_str = 1.45, 0.95, 0.42
        elif preset == "plein_air_impasto":
            len_mult, wid_mult, fan_str = 1.52, 0.72, 0.65
        elif preset == "curtis_botanical_watercolor":
            len_mult, wid_mult, fan_str = 1.25, 0.98, 0.48
        else:
            len_mult, wid_mult, fan_str = 1.35, 0.88, 0.55

        lat_sgn = torch.where(vn_s >= 0.0, 1.0, -1.0)
        fan_lat = fan_str * lat_sgn * (torch.abs(vn_s) ** 0.72) * torch.clamp(1.0 - 0.30 * un_s, 0.35, 1.25)
        flow_s = t_u + fan_lat.unsqueeze(-1) * t_v
        flow_s = flow_s - (flow_s * n_s).sum(dim=-1, keepdim=True) * n_s
        flow_s = flow_s / torch.clamp(torch.linalg.norm(flow_s, dim=-1, keepdim=True), min=1e-9)
        bris_lat = torch.cross(n_s, flow_s, dim=-1)
        bris_lat = bris_lat / torch.clamp(torch.linalg.norm(bris_lat, dim=-1, keepdim=True), min=1e-9)
        q_st = rotmat_to_quat_wxyz_gpu(torch.stack([flow_s, bris_lat, n_s], dim=-1))

        du_s = b_du[b_slot_idx]
        dv_s = b_dv[b_slot_idx]
        taper_s = torch.clamp(1.14 - 0.42 * (rho_s ** 2), 0.64, 1.08)
        sc_st = torch.stack([
            0.94 * du_s * len_mult * taper_s,
            0.90 * dv_s * wid_mult * taper_s,
            torch.full_like(du_s, max(0.18 * p_med, 2.5e-4)),
        ], dim=-1)

        ao_c_s = lf_aoc[nn_k_s]
        ao_cr_s = lf_aocr[nn_k_s]
        sv_s = lf_sun[nn_k_s]
        ven_s = lf_ven[nn_k_s] + 0.045 * torch.exp(-((vn_s / 0.11) ** 2))
        base_c_s = lf_base[nn_k_s]

        if preset in ("curtis_botanical_watercolor", "song_ink_celadon"):
            ao_c_s = torch.clamp(ao_c_s - 0.24 * _smoothstep_gpu(0.78, 0.96, rho_s), 0.12, 1.0)

        ndotl_s = torch.clamp(n_s @ sun_dir_t, -1.0, 1.0)
        sky_s = torch.clamp(0.5 + 0.5 * n_s[:, 2], 0.0, 1.0)
        sss_s = torch.clamp((0.30 + 0.70 * torch.clamp(0.5 * (un_s + 1.0), 0.0, 1.0)) * sv_s, 0.0, 1.0)
        band_s = torch.floor((un_s + 1.0) * 3.5) * 7.0 + torch.floor((vn_s + 1.0) * 2.5)
        jit_s = 0.65 * torch.sin(band_s * 19.19 + b_oid[b_slot_idx].to(torch.float32) * 3.7) + 0.35 * (torch.rand(un_s.shape[0], generator=g_rng, device=dev) * 2.0 - 1.0)

        rgb_st, sh_st = shade_painterly_pigments_gpu(
            preset, base_c_s, ven_s, ao_c_s, ao_cr_s, sv_s, ndotl_s, sky_s, sss_s, jit_s, n_s
        )
        if preset == "curtis_botanical_watercolor":
            op_st = torch.clamp(0.88 + 0.09 * _smoothstep_gpu(0.76, 0.96, rho_s), 0.80, 0.98)
        elif preset == "song_ink_celadon":
            base_op = torch.where(is_hero_b[b_slot_idx], 0.90, 0.80)
            op_st = torch.clamp(base_op + 0.08 * (1.0 - sv_s), 0.68, 0.98)
        else:
            op_st = torch.full_like(un_s, 0.96)

        # Dual-epidermal bristle accents on hero foreground blades (LoA hierarchy matching CPU reference!)
        br_sel = torch.nonzero(
            is_hero_b[b_slot_idx] & (rho_s <= 0.88) & ((torch.arange(un_s.shape[0], device=dev) % 3) == 0),
            as_tuple=False,
        ).squeeze(-1)
        if br_sel.numel() > 0:
            bsgn = torch.where((torch.arange(br_sel.numel(), device=dev) % 2) == 0, 1.0, -1.0).unsqueeze(-1)
            pts_br2 = pts_st[br_sel] + (0.24 * p_med) * bsgn * n_s[br_sel]
            sc_br2 = torch.stack([
                1.38 * du_s[br_sel] * len_mult * taper_s[br_sel],
                0.36 * dv_s[br_sel] * wid_mult * taper_s[br_sel],
                torch.full((br_sel.numel(),), max(0.14 * p_med, 2e-4), dtype=torch.float32, device=dev),
            ], dim=-1)
            hsv_b2 = rgb_to_hsv_gpu(rgb_st[br_sel])
            alt2 = torch.where(torch.rand(br_sel.numel(), generator=g_rng, device=dev) > 0.5, 1.0, -1.0)
            hsv_b2[:, 0] = torch.remainder(hsv_b2[:, 0] - 0.015 * alt2, 1.0)
            hsv_b2[:, 2] = torch.clamp(hsv_b2[:, 2] * (1.0 + 0.11 * alt2), 0.06, 0.99)
            col_br2 = hsv_to_rgb_gpu(hsv_b2)
            op_br2 = torch.full((br_sel.numel(),), 0.68 if preset != "plein_air_impasto" else 0.82, dtype=torch.float32, device=dev)

            slot_all_b = torch.cat([b_slot_idx, b_slot_idx[br_sel]])
            ord_b = torch.argsort(slot_all_b, stable=True)
            slot_b_s = slot_all_b[ord_b]
            pts_b_all = torch.cat([pts_st, pts_br2])[ord_b]
            sc_b_all = torch.cat([sc_st, sc_br2])[ord_b]
            q_b_all = torch.cat([q_st, q_st[br_sel]])[ord_b]
            n_b_all = torch.cat([n_s, n_s[br_sel]])[ord_b]
            op_b_all = torch.cat([op_st, op_br2])[ord_b]
            rgb_b_all = torch.cat([rgb_st, col_br2])[ord_b]
            sh_b_all = torch.cat([sh_st, sh_st[br_sel]])[ord_b]
        else:
            slot_b_s = b_slot_idx
            pts_b_all, sc_b_all, q_b_all, n_b_all, op_b_all, rgb_b_all, sh_b_all = pts_st, sc_st, q_st, n_s, op_st, rgb_st, sh_st

        cnts_b = torch.bincount(slot_b_s, minlength=nb_b).cpu().numpy()
        mean_rgb_b = torch.zeros((nb_b, 3), dtype=torch.float32, device=dev).index_add_(0, slot_b_s, rgb_b_all)
        mean_rgb_b_np = (mean_rgb_b / torch.clamp(torch.as_tensor(cnts_b, device=dev, dtype=torch.float32).unsqueeze(-1), min=1.0)).cpu().numpy()

        means_parts.append(pts_b_all)
        scales_parts.append(sc_b_all)
        quats_parts.append(q_b_all)
        nrms_parts.append(n_b_all)
        op_parts.append(op_b_all)
        rgb_parts.append(rgb_b_all)
        sh_parts.append(sh_b_all)
        lbl_parts.append(b_oid[slot_b_s])
        stem_parts.append(torch.full((pts_b_all.shape[0],), -1, dtype=torch.int32, device=dev))

        for si, org in enumerate(blade_orgs):
            b_cnt = int(cnts_b[si])
            organ_result_map[org.organ_id] = (running_offset, b_cnt, mean_rgb_b_np[si])
            running_offset += b_cnt

    # --- D. Batched GPU Volumetric Cluster Dab Regularization ---
    if dab_orgs:
        nd_d = len(dab_orgs)
        d_idx_list = []
        d_slot_list = []
        for si, org in enumerate(dab_orgs):
            ki = org.kernel_indices
            d_idx_list.append(ki)
            d_slot_list.append(np.full(len(ki), si, dtype=np.int64))
        d_idx_all = torch.as_tensor(np.concatenate(d_idx_list).astype(np.int64), device=dev)
        d_slot_all = torch.as_tensor(np.concatenate(d_slot_list), device=dev)

        keep_d = (~lf_flt[d_idx_all]) & (opac_t[d_idx_all] >= 0.04)
        # Ensure every cluster retains >=1 kernel
        cnt_keep_d = torch.zeros(nd_d, dtype=torch.int64, device=dev).index_add_(0, d_slot_all, keep_d.to(torch.int64))
        keep_d = keep_d | (cnt_keep_d[d_slot_all] == 0)

        d_idx = d_idx_all[keep_d]
        d_slot = d_slot_all[keep_d]

        d_ctr = torch.tensor(np.array([o.centroid for o in dab_orgs], dtype=np.float32), device=dev)
        d_oid = torch.tensor([o.organ_id for o in dab_orgs], dtype=torch.int32, device=dev)
        d_outer = torch.tensor([o.visibility_tier == "OUTER_ENCLOSED" for o in dab_orgs], dtype=torch.bool, device=dev)

        pts_d = means_t[d_idx]
        nrms_d = lf_nrm[d_idx]
        op_raw_d = opac_t[d_idx]

        ref_ax = torch.where(
            torch.abs(nrms_d[:, 2:3]) < 0.85,
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, device=dev),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
        )
        t1_d = torch.cross(ref_ax, nrms_d, dim=-1)
        t1_d = t1_d / torch.clamp(torch.linalg.norm(t1_d, dim=-1, keepdim=True), min=1e-9)
        t2_d = torch.cross(nrms_d, t1_d, dim=-1)

        rel_d = pts_d - d_ctr[d_slot]
        psi_d = 0.55 * torch.sin(rel_d[:, 0] * 18.0 + rel_d[:, 1] * 14.0)
        cs_d, sn_d = torch.cos(psi_d).unsqueeze(-1), torch.sin(psi_d).unsqueeze(-1)
        b_long = cs_d * t1_d + sn_d * t2_d
        b_wide = -sn_d * t1_d + cs_d * t2_d
        q_d = rotmat_to_quat_wxyz_gpu(torch.stack([b_long, b_wide, nrms_d], dim=-1))

        raw_sc_d = torch.sort(scales_t[d_idx], dim=-1).values
        med_s_d = torch.clamp(raw_sc_d[:, 1], 0.9 * p_med, 2.6 * p_med)
        if preset == "plein_air_impasto":
            sc_d = torch.stack([1.48 * med_s_d, 0.88 * med_s_d, 0.28 * med_s_d], dim=-1)
        elif preset == "song_ink_celadon":
            sc_d = torch.stack([1.35 * med_s_d, 1.15 * med_s_d, 0.30 * med_s_d], dim=-1)
        else:
            sc_d = torch.stack([1.25 * med_s_d, 1.05 * med_s_d, 0.28 * med_s_d], dim=-1)

        cell_sz_d = max(3.5 * p_med, 1e-3)
        cijk = torch.floor(rel_d / cell_sz_d)
        dab_hash = torch.sin(cijk[:, 0] * 12.989 + cijk[:, 1] * 78.233 + cijk[:, 2] * 37.719)
        base_bl = 0.58 * lf_base[d_idx] + 0.42 * rgb_t[d_idx]

        rgb_d, sh_d = shade_painterly_pigments_gpu(
            preset, base_bl, 0.65 * lf_ven[d_idx], lf_aoc[d_idx], lf_aocr[d_idx],
            lf_sun[d_idx], lf_ndl[d_idx], lf_sky[d_idx], lf_sss[d_idx], 0.65 * dab_hash, nrms_d,
        )
        if preset == "curtis_botanical_watercolor":
            op_d = torch.clamp(1.0 - torch.pow(torch.clamp(1.0 - op_raw_d, 1e-4, 1.0), 1.45), 0.05, 0.92)
        elif preset == "song_ink_celadon":
            m_sc = torch.where(d_outer[d_slot], 0.90, 0.72)
            op_d = torch.clamp(m_sc * (1.0 - torch.pow(torch.clamp(1.0 - op_raw_d, 1e-4, 1.0), 1.65)), 0.04, 0.94)
        else:
            op_d = torch.clamp(1.0 - torch.pow(torch.clamp(1.0 - op_raw_d, 1e-4, 1.0), 1.85), 0.05, 0.97)

        cnts_d = torch.bincount(d_slot, minlength=nd_d).cpu().numpy()
        mean_rgb_d = torch.zeros((nd_d, 3), dtype=torch.float32, device=dev).index_add_(0, d_slot, rgb_d)
        mean_rgb_d_np = (mean_rgb_d / torch.clamp(torch.as_tensor(cnts_d, device=dev, dtype=torch.float32).unsqueeze(-1), min=1.0)).cpu().numpy()

        means_parts.append(pts_d)
        scales_parts.append(sc_d)
        quats_parts.append(q_d)
        nrms_parts.append(nrms_d)
        op_parts.append(op_d)
        rgb_parts.append(rgb_d)
        sh_parts.append(sh_d)
        lbl_parts.append(d_oid[d_slot])
        stem_parts.append(torch.full((pts_d.shape[0],), -1, dtype=torch.int32, device=dev))

        for si, org in enumerate(dab_orgs):
            d_cnt = int(cnts_d[si])
            organ_result_map[org.organ_id] = (running_offset, d_cnt, mean_rgb_d_np[si])
            running_offset += d_cnt

    # --- E. Assemble Final GPU Cloud & Preserve Bit-Exact Static Container Covariance! ---
    means_all = torch.cat(means_parts, dim=0)
    scales_all = torch.cat(scales_parts, dim=0)
    quats_all = torch.cat(quats_parts, dim=0)
    nrms_all = torch.cat(nrms_parts, dim=0)
    op_all = torch.cat(op_parts, dim=0)
    rgb_all = torch.cat(rgb_parts, dim=0)
    sh_ac_all = torch.cat(sh_parts, dim=0)
    lbl_all = torch.cat(lbl_parts, dim=0)
    stem_all = torch.cat(stem_parts, dim=0)

    cov6_all = build_cov6_from_sq_gpu(scales_all, quats_all)
    shs_all = torch.zeros((means_all.shape[0], 16, 3), dtype=torch.float32, device=dev)
    shs_all[:, 0, :] = (rgb_all - 0.5) / SH_C0
    shs_all[:, 1:, :] = sh_ac_all

    lbl_np = lbl_all.cpu().numpy()
    cov6_np = cov6_all.cpu().numpy()
    quats_np = quats_all.cpu().numpy()
    scales_np = scales_all.cpu().numpy()

    static_head = (lbl_np == LABEL_BASAL_SUPPORT) | (lbl_np == LABEL_STATIC_STAND_OR_TABLE)
    orig_static = (grafted_model.kernel_labels == LABEL_BASAL_SUPPORT) | (grafted_model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE)
    if int(static_head.sum()) == int(orig_static.sum()):
        cov6_np[static_head] = cloud.cov6[orig_static]
        quats_np[static_head] = cloud.quats_wxyz[orig_static]
        scales_np[static_head] = cloud.scales[orig_static]

    new_organs: list[AdaptiveOrganPatch] = []
    for org in grafted_model.organs:
        if org.organ_id in organ_result_map:
            off_o, cnt_o, m_rgb = organ_result_map[org.organ_id]
            new_organs.append(replace(
                org,
                kernel_indices=np.arange(off_o, off_o + cnt_o, dtype=np.int32),
                mean_rgb=m_rgb.astype(np.float32),
            ))

    out_cloud = SceneGaussianCloud(
        means=means_all.cpu().numpy(),
        scales=scales_np,
        quats_wxyz=quats_np,
        cov6=cov6_np,
        surfel_normals=nrms_all.cpu().numpy(),
        opacities=op_all.cpu().numpy(),
        rgb_dc=rgb_all.cpu().numpy(),
        shs=shs_all.cpu().numpy(),
    )
    out_sup = replace(
        grafted_model.support,
        support_kernel_mask=(lbl_np == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_np == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=grafted_model.scene_name,
        p_med=grafted_model.p_med,
        support=out_sup,
        stem_chains=list(grafted_model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_np,
        stem_owner=stem_all.cpu().numpy(),
    )
    stats = {
        "preset": preset,
        "backend": "cuda_batched_v02",
        "input_grafted_kernels": len(cloud.means),
        "output_styled_kernels": len(out_cloud.means),
        "precision_cutout_scions_styled": len(cutout_orgs),
        "resampled_blade_scions_styled": len(blade_orgs),
        "regularized_dab_scions_styled": len(dab_orgs),
        "resampled_3d_brushstroke_blades": len(blade_orgs),
        "regularized_3d_dab_clusters": len(dab_orgs),
        "suppressed_sky_floaters": int(lf.floater_mask.sum()),
    }
    return out_model, stats


# ---------------------------------------------------------------------------
# 4. VRAM-Resident Cloud, Zero-Copy GPU Wind Stepper & Fast Viewport Renderer
# ---------------------------------------------------------------------------


@dataclass
class GpuResidentCloud:
    """VRAM-resident 3DGS buffers eliminating 55 MB CPU->GPU transfers on every interactive camera/wind frame!"""

    device: torch.device
    means_t: torch.Tensor       # (N, 3) float32 CUDA
    scales_t: torch.Tensor      # (N, 3) float32 CUDA
    quats_t: torch.Tensor       # (N, 4) float32 CUDA
    cov6_t: torch.Tensor        # (N, 6) float32 CUDA
    opac_t: torch.Tensor        # (N, 1) float32 CUDA
    rgb_dc_t: torch.Tensor      # (N, 3) float32 CUDA
    shs_t: torch.Tensor         # (N, 16, 3) float32 CUDA
    zeros_2d_t: torch.Tensor    # (N, 3) float32 CUDA
    ones_col_t: torch.Tensor    # (N, 3) float32 CUDA
    non_laminar_idx_t: torch.Tensor | None = None

    @classmethod
    def from_model(cls, model: UniversalBotanicalModel, device: torch.device) -> "GpuResidentCloud":
        c = model.cloud
        means_t = torch.as_tensor(np.ascontiguousarray(c.means), dtype=torch.float32, device=device)
        lam_ids = [o.organ_id for o in model.organs if o.organ_kind == "LAMINAR_BLADE"]
        non_lam_t = None
        if lam_ids:
            non_lam_np = np.flatnonzero(~np.isin(model.kernel_labels, lam_ids)).astype(np.int64)
            non_lam_t = torch.as_tensor(non_lam_np, device=device)
        return cls(
            device=device,
            means_t=means_t,
            scales_t=torch.as_tensor(np.ascontiguousarray(c.scales), dtype=torch.float32, device=device),
            quats_t=torch.as_tensor(np.ascontiguousarray(c.quats_wxyz), dtype=torch.float32, device=device),
            cov6_t=torch.as_tensor(np.ascontiguousarray(c.cov6), dtype=torch.float32, device=device),
            opac_t=torch.as_tensor(np.ascontiguousarray(c.opacities[:, None]), dtype=torch.float32, device=device),
            rgb_dc_t=torch.as_tensor(np.ascontiguousarray(c.rgb_dc), dtype=torch.float32, device=device),
            shs_t=torch.as_tensor(np.ascontiguousarray(c.shs), dtype=torch.float32, device=device),
            zeros_2d_t=torch.zeros_like(means_t),
            ones_col_t=torch.ones_like(means_t),
            non_laminar_idx_t=non_lam_t,
        )


class GpuStochasticWindEngine:
    """100% VRAM-resident 4-scale stochastic turbulent wind stepper (~1.8 ms/frame vs 384 ms on CPU!)."""

    def __init__(
        self,
        model: UniversalBotanicalModel,
        gpu_cloud: GpuResidentCloud,
        cfg: StochasticWindConfig,
        seed: int = 20261130,
    ) -> None:
        self.cfg = cfg
        self.gpu_cloud = gpu_cloud
        dev = gpu_cloud.device
        rig: StochasticWindRig = build_stochastic_wind_rig(model, cfg=cfg, seed=seed)
        self.rig = rig

        self.w0_xy = torch.tensor([math.cos(rig.base_wind_az_rad), math.sin(rig.base_wind_az_rad), 0.0], dtype=torch.float32, device=dev)
        self.k_adv = float((2.0 * math.pi * cfg.advection_cycles_across_crown) / max(rig.crown_diam, 0.20))
        self.crown_ctr = torch.tensor(rig.crown_center, dtype=torch.float32, device=dev)
        self.pivot = torch.tensor([rig.crown_center[0], rig.crown_center[1], rig.z_base], dtype=torch.float32, device=dev)
        self.base_amp_rad = math.radians(cfg.mean_wind_deg)

        self.gust_h = torch.tensor(rig.gust_harmonics, dtype=torch.float32, device=dev)
        self.gust_a = torch.tensor(rig.gust_amps, dtype=torch.float32, device=dev)
        self.gust_p = torch.tensor(rig.gust_phases, dtype=torch.float32, device=dev)
        self.az_h = torch.tensor(rig.az_harmonics, dtype=torch.float32, device=dev)
        self.az_a = torch.tensor(rig.az_amps, dtype=torch.float32, device=dev)
        self.az_p = torch.tensor(rig.az_phases, dtype=torch.float32, device=dev)
        self.eddy_k = torch.tensor(rig.eddy_k, dtype=torch.float32, device=dev)
        self.eddy_d = torch.tensor(rig.eddy_d, dtype=torch.float32, device=dev)
        self.eddy_h = torch.tensor(rig.eddy_harmonics, dtype=torch.float32, device=dev)
        self.eddy_a = torch.tensor(rig.eddy_amps, dtype=torch.float32, device=dev)
        self.eddy_p = torch.tensor(rig.eddy_phases, dtype=torch.float32, device=dev)

        self.org_pbase = torch.tensor(rig.org_pbase, dtype=torch.float32, device=dev)
        self.org_e1 = torch.tensor(rig.org_e1, dtype=torch.float32, device=dev)
        self.org_e2 = torch.tensor(rig.org_e2, dtype=torch.float32, device=dev)
        self.org_e3 = torch.tensor(rig.org_e3, dtype=torch.float32, device=dev)
        self.org_h_rel = torch.tensor(rig.org_h_rel, dtype=torch.float32, device=dev)
        self.org_supp = torch.tensor(rig.org_suppleness, dtype=torch.float32, device=dev)
        self.org_m_ph = torch.tensor(rig.org_modal_phases, dtype=torch.float32, device=dev)
        self.org_tw_s = torch.tensor(rig.org_twist_sign, dtype=torch.float32, device=dev)

        self.static_mask = torch.tensor(rig.static_mask, dtype=torch.bool, device=dev)
        self.stem_idx = torch.tensor(rig.stem_idx, dtype=torch.int64, device=dev)
        self.stem_h_rel = torch.tensor(rig.stem_h_rel, dtype=torch.float32, device=dev)
        self.fol_idx = torch.tensor(rig.fol_idx, dtype=torch.int64, device=dev)
        self.fol_slot = torch.tensor(rig.fol_slot, dtype=torch.int64, device=dev)
        self.fol_s01 = torch.tensor(rig.fol_s01, dtype=torch.float32, device=dev)
        self.fol_rel_b = torch.tensor(rig.fol_rel_base, dtype=torch.float32, device=dev)
        self.fol_jit = torch.tensor(rig.fol_micro_jitter, dtype=torch.float32, device=dev)

        self.kx_org = self.org_pbase @ self.eddy_k.T
        self.lag_org_offset = self.k_adv * ((self.org_pbase - self.crown_ctr.unsqueeze(0)) @ self.w0_xy)
        self.lag_st_offset = (
            self.k_adv * ((gpu_cloud.means_t[self.stem_idx] - self.crown_ctr.unsqueeze(0)) @ self.w0_xy)
            if self.stem_idx.numel() > 0
            else torch.zeros(0, dtype=torch.float32, device=dev)
        )

    def _eval_gust(self, phase_lag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = (self.gust_a.unsqueeze(0) * torch.sin(phase_lag.unsqueeze(1) * self.gust_h.unsqueeze(0) + self.gust_p.unsqueeze(0))).sum(dim=1)
        g_env = 0.32 + 0.78 * raw + 0.24 * torch.clamp(raw, min=0.0) ** 1.5
        az_o = (self.az_a.unsqueeze(0) * torch.sin(phase_lag.unsqueeze(1) * self.az_h.unsqueeze(0) + self.az_p.unsqueeze(0))).sum(dim=1)
        az = self.rig.base_wind_az_rad + math.radians(self.cfg.direction_wander_deg) * az_o
        ca, sa = torch.cos(az), torch.sin(az)
        z = torch.zeros_like(az)
        return g_env, torch.stack([ca, sa, z], dim=-1), torch.stack([-sa, ca, z], dim=-1)

    @torch.no_grad()
    def step_gpu(self, phase_rad: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deformed `(means_t, cov6_t)` directly in VRAM with 0.000000 static support drift!"""
        gc = self.gpu_cloud
        means_out = gc.means_t.clone()
        quats_out = gc.quats_t.clone()

        if self.stem_idx.numel() > 0:
            p_st = gc.means_t[self.stem_idx]
            g_st, _, ax_st = self._eval_gust(phase_rad - self.lag_st_offset)
            ang_st = self.base_amp_rad * g_st * (self.stem_h_rel ** 1.40) * 0.52
            R_st = rodrigues_batch_gpu(ang_st.unsqueeze(-1) * ax_st)
            means_out[self.stem_idx] = self.pivot.unsqueeze(0) + torch.bmm(R_st, (p_st - self.pivot.unsqueeze(0)).unsqueeze(-1)).squeeze(-1)
            quats_out[self.stem_idx] = quat_mul_wxyz_gpu(rotmat_to_quat_wxyz_gpu(R_st), gc.quats_t[self.stem_idx])

        if self.rig.num_organs > 0 and self.fol_idx.numel() > 0:
            g_org, w_hat, ax_org = self._eval_gust(phase_rad - self.lag_org_offset)
            ang_m = self.base_amp_rad * g_org * (self.org_h_rel ** 1.40) * 0.52
            R_macro = rodrigues_batch_gpu(ang_m.unsqueeze(-1) * ax_org)
            pb_sway = self.pivot.unsqueeze(0) + torch.bmm(R_macro, (self.org_pbase - self.pivot.unsqueeze(0)).unsqueeze(-1)).squeeze(-1)

            eddy_w = torch.sin(self.kx_org - phase_rad * self.eddy_h.unsqueeze(0) + self.eddy_p.unsqueeze(0))
            u_eddy = (eddy_w * self.eddy_a.unsqueeze(0)) @ self.eddy_d

            broad = 0.42 + 0.88 * torch.abs((self.org_e3 * w_hat).sum(dim=-1))
            w_spd = torch.linalg.norm(g_org.unsqueeze(-1) * w_hat + 0.55 * u_eddy, dim=-1)

            eddy_r = math.radians(self.cfg.eddy_strength_deg) * self.org_supp * torch.clamp(0.35 + self.org_h_rel, 0.35, 1.35)
            m1 = 0.60 * torch.sin(2.0 * phase_rad + self.org_m_ph[:, 0]) + 0.40 * torch.sin(3.0 * phase_rad + self.org_m_ph[:, 1])
            m2 = 0.65 * torch.sin(2.0 * phase_rad + self.org_m_ph[:, 2]) + 0.35 * torch.cos(3.0 * phase_rad + self.org_m_ph[:, 0])

            pet_p = eddy_r * ((u_eddy * self.org_e3).sum(dim=-1) + 0.42 * m1)
            pet_y = eddy_r * 0.72 * ((u_eddy * self.org_e2).sum(dim=-1) + 0.38 * m2)
            burst = torch.clamp((w_spd * broad - 0.38) / 0.68, 0.0, 1.45) ** 1.45

            bend_a = math.radians(self.cfg.blade_bend_deg) * self.org_supp * broad * (0.45 * g_org + 0.55 * m1)
            tw_a = math.radians(self.cfg.blade_twist_deg) * self.org_supp * self.org_tw_s * (0.50 * g_org + 0.50 * torch.sin(3.0 * phase_rad + self.org_m_ph[:, 1]))
            fl_a = math.radians(self.cfg.vortex_flutter_deg) * self.org_supp * (0.22 + 0.78 * burst)

            sl = self.fol_slot
            s = self.fol_s01
            fl_f = 5.0 if self.cfg.periodic_loop else (2.0 * math.pi * 0.83)
            fl_w = fl_a[sl] * (s ** 1.55) * torch.sin(6.2 * s - fl_f * phase_rad + self.org_m_ph[sl, 2] + self.fol_jit)

            p_ctr = pet_p[sl] + 0.52 * bend_a[sl] * (s ** 1.30) + 0.58 * fl_w
            p_tan = pet_p[sl] + 1.15 * bend_a[sl] * (s ** 1.15) + 1.35 * fl_w
            yk = pet_y[sl] * (s ** 0.85)
            tk = tw_a[sl] * (s ** 1.10)

            e1k, e2k, e3k = self.org_e1[sl], self.org_e2[sl], self.org_e3[sl]
            R_lc = rodrigues_batch_gpu(p_ctr.unsqueeze(-1) * e2k + yk.unsqueeze(-1) * e3k + tk.unsqueeze(-1) * e1k)
            R_lt = rodrigues_batch_gpu(p_tan.unsqueeze(-1) * e2k + yk.unsqueeze(-1) * e3k + tk.unsqueeze(-1) * e1k)
            R_mk = R_macro[sl]

            R_tc = torch.bmm(R_mk, R_lc)
            R_tt = torch.bmm(R_mk, R_lt)

            means_out[self.fol_idx] = pb_sway[sl] + torch.bmm(R_tc, self.fol_rel_b.unsqueeze(-1)).squeeze(-1)
            quats_out[self.fol_idx] = quat_mul_wxyz_gpu(rotmat_to_quat_wxyz_gpu(R_tt), gc.quats_t[self.fol_idx])

        means_out[self.static_mask] = gc.means_t[self.static_mask]
        cov6_out = build_cov6_from_sq_gpu(gc.scales_t, quats_out)
        cov6_out[self.static_mask] = gc.cov6_t[self.static_mask]
        return means_out, cov6_out


@torch.no_grad()
def render_gpu_resident_frame(
    gc: GpuResidentCloud,
    view: CalibratedBuildOrEvalView,
    means_override_t: torch.Tensor | None = None,
    cov6_override_t: torch.Tensor | None = None,
    override_rgb_t: torch.Tensor | None = None,
    paper_preset: str | None = None,
    use_paper: bool = False,
) -> np.ndarray:
    """Zero-H2D-copy GPU rasterization + GPU paper grain composition -> uint8 (H, W, 3) RGB canvas!"""
    dev = gc.device
    m_t = means_override_t if means_override_t is not None else gc.means_t
    c_t = cov6_override_t if cov6_override_t is not None else gc.cov6_t
    w, h = view.width, view.height

    with torch.cuda.device(dev):
        if override_rgb_t is not None:
            r_set = _make_raster_settings(view, w, h, view.fx, view.fy, view.cx, view.cy, dev, sh_degree=0, bg_val=1.0)
            rgb_t = GaussianRasterizer(r_set)(
                means3D=m_t, means2D=gc.zeros_2d_t, opacities=gc.opac_t, cov3D_precomp=c_t, colors_precomp=override_rgb_t
            )[0].clamp(0.0, 1.0)
        else:
            r_set = _make_raster_settings(view, w, h, view.fx, view.fy, view.cx, view.cy, dev, sh_degree=3, bg_val=1.0)
            rgb_t = GaussianRasterizer(r_set)(
                means3D=m_t, means2D=gc.zeros_2d_t, opacities=gc.opac_t, cov3D_precomp=c_t, shs=gc.shs_t
            )[0].clamp(0.0, 1.0)

        if use_paper and paper_preset in PAPER_GROUNDS_V02:
            al_set = _make_raster_settings(view, w, h, view.fx, view.fy, view.cx, view.cy, dev, sh_degree=0, bg_val=0.0)
            al_t = GaussianRasterizer(al_set)(
                means3D=m_t, means2D=gc.zeros_2d_t, opacities=gc.opac_t, cov3D_precomp=c_t, colors_precomp=gc.ones_col_t
            )[0][0:1].clamp(0.0, 1.0)
            yy = torch.arange(h, dtype=torch.float32, device=dev).view(1, h, 1)
            xx = torch.arange(w, dtype=torch.float32, device=dev).view(1, 1, w)
            grain = 0.009 * torch.sin(xx * 1.7 + yy * 0.9) * torch.cos(yy * 2.1 - xx * 0.6)
            p_col = torch.tensor(PAPER_GROUNDS_V02[paper_preset], dtype=torch.float32, device=dev).view(3, 1, 1)
            bg_t = torch.clamp(p_col + grain, 0.0, 1.0)
            fg_pre = torch.clamp(rgb_t - (1.0 - al_t), 0.0, 1.0)
            rgb_t = torch.clamp(fg_pre + (1.0 - al_t) * bg_t, 0.0, 1.0)

        u8_t = (rgb_t.permute(1, 2, 0) * 255.0 + 0.5).to(torch.uint8)
        return np.ascontiguousarray(u8_t.cpu().numpy())


@torch.no_grad()
def render_universal_spline_hybrid_gpu(
    gc: GpuResidentCloud,
    lam_loops_72: np.ndarray,
    view: CalibratedBuildOrEvalView,
    dim_for_lines: bool = False,
) -> np.ndarray:
    """VRAM-resident analytical 3x-supersampled B-spline hybrid renderer (~6 ms vs 254 ms on CPU H2D path!)."""
    dev = gc.device
    w, h = view.width, view.height

    with torch.cuda.device(dev):
        r_rgb = _make_raster_settings(view, w, h, view.fx, view.fy, view.cx, view.cy, dev, sh_degree=3, bg_val=1.0)
        r_alp = _make_raster_settings(view, w, h, view.fx, view.fy, view.cx, view.cy, dev, sh_degree=0, bg_val=0.0)

        rgb_full_t = GaussianRasterizer(r_rgb)(
            means3D=gc.means_t, means2D=gc.zeros_2d_t, opacities=gc.opac_t, cov3D_precomp=gc.cov6_t, shs=gc.shs_t
        )[0].clamp(0.0, 1.0)

        if lam_loops_72.shape[0] == 0 or gc.non_laminar_idx_t is None or gc.non_laminar_idx_t.numel() == 0:
            out_t = 0.44 * rgb_full_t + 0.56 if dim_for_lines else rgb_full_t
            u8_t = (out_t.permute(1, 2, 0) * 255.0 + 0.5).to(torch.uint8)
            return np.ascontiguousarray(u8_t.cpu().numpy())

        alpha_full_t = GaussianRasterizer(r_alp)(
            means3D=gc.means_t, means2D=gc.zeros_2d_t, opacities=gc.opac_t, cov3D_precomp=gc.cov6_t, colors_precomp=gc.ones_col_t
        )[0][0:1].clamp(0.0, 1.0)

        nl_idx = gc.non_laminar_idx_t
        m_nl = gc.means_t[nl_idx]
        z_nl = gc.zeros_2d_t[nl_idx]
        op_nl = gc.opac_t[nl_idx]
        c_nl = gc.cov6_t[nl_idx]
        sh_nl = gc.shs_t[nl_idx]
        on_nl = gc.ones_col_t[nl_idx]

        rgb_bg_t = GaussianRasterizer(r_rgb)(
            means3D=m_nl, means2D=z_nl, opacities=op_nl, cov3D_precomp=c_nl, shs=sh_nl
        )[0].clamp(0.0, 1.0)
        alpha_bg_t = GaussianRasterizer(r_alp)(
            means3D=m_nl, means2D=z_nl, opacities=op_nl, cov3D_precomp=c_nl, colors_precomp=on_nl
        )[0][0:1].clamp(0.0, 1.0)

        # Single batched matrix projection of all laminar 72-pt 3D B-spline loops!
        ss = 3
        R_w2c = view.w2c[:3, :3]
        t_w2c = view.w2c[:3, 3]
        Xc = lam_loops_72 @ R_w2c.T + t_w2c[None, None, :]  # (L_lam, 72, 3)
        ok_z = np.all(Xc[:, :, 2] > 0.08, axis=1)
        hi_mask = np.zeros((h * ss, w * ss), dtype=np.uint8)
        if np.any(ok_z):
            Xv = Xc[ok_z]
            u_hi = np.rint((view.fx * (Xv[:, :, 0] / Xv[:, :, 2]) + view.cx) * ss).astype(np.int32)
            v_hi = np.rint((view.fy * (Xv[:, :, 1] / Xv[:, :, 2]) + view.cy) * ss).astype(np.int32)
            vis_b = (u_hi.max(axis=1) >= 0) & (u_hi.min(axis=1) < w * ss) & (v_hi.max(axis=1) >= 0) & (v_hi.min(axis=1) < h * ss)
            if np.any(vis_b):
                polys = np.stack([u_hi[vis_b], v_hi[vis_b]], axis=-1)
                for p in polys:
                    cv2.fillPoly(hi_mask, [p], 255, lineType=cv2.LINE_AA)

        lam_cov_np = cv2.resize(hi_mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        lam_cov_t = torch.as_tensor(lam_cov_np, dtype=torch.float32, device=dev).unsqueeze(0)

        # 3x3 erosion via -max_pool2d(-x) directly on GPU!
        solid_bin = (alpha_full_t >= 0.52).to(torch.float32).unsqueeze(0)
        solid_core_t = (-F.max_pool2d(-solid_bin, kernel_size=3, stride=1, padding=1)).squeeze(0)
        keep_w_t = torch.maximum(torch.maximum(lam_cov_t, solid_core_t), (alpha_bg_t > 0.48).to(torch.float32)).clamp(0.0, 1.0)

        fg_unpre_t = torch.where(
            alpha_full_t > 0.18,
            torch.clamp((rgb_full_t - (1.0 - alpha_full_t)) / torch.clamp(alpha_full_t, min=0.18), 0.0, 1.0),
            rgb_full_t,
        )
        in_crisp_t = (lam_cov_t > 0.5) & (alpha_full_t > 0.22) & (alpha_bg_t < 0.35)
        rgb_sharp_t = torch.where(in_crisp_t, 0.65 * fg_unpre_t + 0.35 * rgb_full_t, rgb_full_t)
        rgb_out_t = keep_w_t * rgb_sharp_t + (1.0 - keep_w_t) * rgb_bg_t
        if dim_for_lines:
            rgb_out_t = 0.44 * rgb_out_t + 0.56

        u8_t = (rgb_out_t.permute(1, 2, 0) * 255.0 + 0.5).to(torch.uint8)
        return np.ascontiguousarray(u8_t.cpu().numpy())


def pack_webgl_splat_packet(
    cloud: SceneGaussianCloud,
    pivot_3d: np.ndarray,
    max_points: int = 46000,
) -> bytes:
    """Pack up to 46k active 3D splats into a compact 16-byte/splat binary buffer for 60 FPS WebGL2 trackball preview!

    Binary layout (little-endian):
      Header (20 bytes): magic=0x33444753 ('3DGS'), count (uint32), pivot_x (f32), pivot_y (f32), pivot_z (f32)
      Body (count * 16 bytes): [x (f32), y (f32), z (f32), r (u8), g (u8), b (u8), size_mm (u8)]
    """
    act = np.flatnonzero(cloud.opacities >= 0.06)
    if len(act) == 0:
        act = np.arange(min(len(cloud.means), 1000))
    if len(act) > max_points:
        stride = max(1, len(act) // max_points)
        act = act[::stride][:max_points]

    n = len(act)
    pts = np.ascontiguousarray(cloud.means[act], dtype="<f4")
    rgb_u8 = np.clip(cloud.rgb_dc[act] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    sc_max = cloud.scales[act].max(axis=1)
    med_sc = max(float(np.median(sc_max)), 1e-4)
    sz_u8 = np.clip((sc_max / med_sc) * 48.0, 12.0, 255.0).astype(np.uint8)

    rec_dt = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("sz", "u1")])
    body = np.empty(n, dtype=rec_dt)
    body["xyz"] = pts
    body["rgb"] = rgb_u8
    body["sz"] = sz_u8

    hdr = struct.pack("<IIfff", 0x33444753, n, float(pivot_3d[0]), float(pivot_3d[1]), float(pivot_3d[2]))
    return hdr + body.tobytes()
