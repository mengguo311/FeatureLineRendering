"""Universal 3D parametric curve carrier, topological graph, and local Darboux surflet schema."""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from scipy.interpolate import BSpline

DEFAULT_ALLOWED_ROOTS: tuple[Path, ...] = (
    (Path(__file__).resolve().parents[1] / "outputs").resolve(),
    Path("/home/u00134/.gemini/antigravity/scratch/vec_spline3d_universal").resolve(),
    Path("/home/u00134/.gemini/antigravity/scratch/vec_spline3d_v01").resolve(),
    Path("/mnt/hdd1/u00134/radegs_paper_reproduction_v01").resolve(),
    Path("/home/u00134/cglib/data/full").resolve(),
    Path("/home/u00134/3dgs_line").resolve(),
    Path("/home/u00134/Documents/Codex/2026-11-26/experiments-vec-spline3d-v05-docs-vec").resolve(),
    Path("/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee").resolve(),
)

COLOR_PALETTE = np.array(
    [
        [0.18, 0.52, 0.88],
        [0.88, 0.36, 0.22],
        [0.18, 0.70, 0.46],
        [0.62, 0.34, 0.84],
        [0.86, 0.62, 0.12],
        [0.14, 0.68, 0.76],
    ],
    dtype=np.float64,
)

EDGE_CLASS_COLORS: dict[str, np.ndarray] = {
    "SILHOUETTE_CONTOUR": np.array([0.10, 0.72, 0.38], dtype=np.float64),
    "DIHEDRAL_CREASE": np.array([0.14, 0.44, 0.88], dtype=np.float64),
    "SURFACE_STRIPE": np.array([0.56, 0.34, 0.78], dtype=np.float64),
    "TOPOLOGY_BRIDGE": np.array([0.92, 0.24, 0.18], dtype=np.float64),
}

COLE_CATEGORIES: tuple[str, ...] = (
    "EXTERIOR_SILHOUETTE",
    "OCCLUDING_CONTOUR",
    "SHARP_CREASE",
    "RIDGE_VALLEY_SUGGESTIVE",
    "MATERIAL_ALBEDO_EDGE",
    "SHADING_DETAIL_LINE",
)

COLE_CATEGORY_COLORS: dict[str, np.ndarray] = {
    "EXTERIOR_SILHOUETTE": np.array([0.86, 0.14, 0.18], dtype=np.float64),
    "OCCLUDING_CONTOUR": np.array([0.04, 0.68, 0.78], dtype=np.float64),
    "SHARP_CREASE": np.array([0.14, 0.40, 0.88], dtype=np.float64),
    "RIDGE_VALLEY_SUGGESTIVE": np.array([0.90, 0.58, 0.06], dtype=np.float64),
    "MATERIAL_ALBEDO_EDGE": np.array([0.14, 0.68, 0.36], dtype=np.float64),
    "SHADING_DETAIL_LINE": np.array([0.64, 0.42, 0.80], dtype=np.float64),
}

COLE_GRADES: tuple[str, ...] = (
    "G1_PRIMARY_CONTOUR",
    "G2_STRUCTURAL_CREASE",
    "G3_SCULPTURAL_SUGGESTIVE",
    "G4_MATERIAL_ALBEDO",
    "G5_SHADING_MICRODETAIL",
)

COLE_GRADE_COLORS: dict[str, np.ndarray] = {
    "G1_PRIMARY_CONTOUR": np.array([0.86, 0.12, 0.16], dtype=np.float64),
    "G2_STRUCTURAL_CREASE": np.array([0.12, 0.38, 0.88], dtype=np.float64),
    "G3_SCULPTURAL_SUGGESTIVE": np.array([0.90, 0.56, 0.06], dtype=np.float64),
    "G4_MATERIAL_ALBEDO": np.array([0.12, 0.68, 0.36], dtype=np.float64),
    "G5_SHADING_MICRODETAIL": np.array([0.62, 0.42, 0.80], dtype=np.float64),
}


def cole_consensus_heatmap_rgb(p_draw: float) -> np.ndarray:
    """Map human-drawing consensus probability `p_draw in [0, 1]` to a high-contrast 4-stop perceptual colormap."""
    t = float(np.clip((p_draw - 0.12) / 0.82, 0.0, 1.0))
    stops = np.array(
        [
            [0.44, 0.50, 0.68],  # Low consensus (~0.12): Cool Slate-Indigo
            [0.14, 0.58, 0.72],  # Moderate-low (~0.40): Teal
            [0.92, 0.58, 0.08],  # Moderate-high (~0.68): Warm Amber
            [0.84, 0.10, 0.16],  # Universal consensus (~0.94): Deep Crimson
        ],
        dtype=np.float64,
    )
    pos = t * (len(stops) - 1)
    i0 = min(int(math.floor(pos)), len(stops) - 2)
    f = pos - i0
    return (1.0 - f) * stops[i0] + f * stops[i0 + 1]


def resolve_safe_path(path: str | Path, allowed_roots: Iterable[Path] = DEFAULT_ALLOWED_ROOTS) -> Path:
    """Resolve a path and enforce strict directory boundary containment."""
    resolved = Path(path).resolve()
    for root in allowed_roots:
        root_res = root.resolve()
        if resolved == root_res or resolved.is_relative_to(root_res):
            return resolved
    raise ValueError(f"Path '{resolved}' is outside allowed directory boundaries.")


@contextmanager
def _atomic_output(path: Path):
    dest = resolve_safe_path(path)
    tmp = NamedTemporaryFile(dir=dest.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    with _atomic_output(path) as tmp:
        np.savez_compressed(tmp, **arrays)


def clamped_uniform_knots(num_ctrl: int, degree: int) -> np.ndarray:
    """Construct a clamped uniform knot vector on [0, 1] for M control points and degree p."""
    if num_ctrl < degree + 1:
        raise ValueError(f"num_ctrl ({num_ctrl}) must be >= degree + 1 ({degree + 1})")
    num_internal = num_ctrl - degree - 1
    if num_internal == 0:
        internal = np.empty(0, dtype=np.float64)
    else:
        internal = np.linspace(0.0, 1.0, num_internal + 2, dtype=np.float64)[1:-1]
    return np.concatenate(
        [
            np.zeros(degree + 1, dtype=np.float64),
            internal,
            np.ones(degree + 1, dtype=np.float64),
        ]
    )


def bspline_basis_matrices(
    num_ctrl: int,
    u_samples: np.ndarray,
    degree: int | None = None,
    knots: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact B-spline evaluation and 1st/2nd derivative matrices (S, M) on [0, 1]."""
    u = np.clip(np.asarray(u_samples, dtype=np.float64), 0.0, 1.0)
    if degree is None:
        degree = 1 if num_ctrl == 2 else min(3, num_ctrl - 1)
    if knots is None:
        knots = clamped_uniform_knots(num_ctrl, degree)
    else:
        knots = np.asarray(knots, dtype=np.float64)

    eye = np.eye(num_ctrl, dtype=np.float64)
    spl = BSpline(knots, eye, degree, extrapolate=False)
    B = spl(u)
    B_du = spl.derivative(1)(u) if degree >= 1 else np.zeros_like(B)
    B_d2u = spl.derivative(2)(u) if degree >= 2 else np.zeros_like(B)
    return B, B_du, B_d2u, knots, degree


def circular_arc_geometry_from_3pt(
    p0: np.ndarray, pm: np.ndarray, p1: np.ndarray
) -> dict[str, Any]:
    """Derive exact 3D circle (center, normal, e1, e2, radius, sweep_rad) passing through p0 -> pm -> p1."""
    p0 = np.asarray(p0, dtype=np.float64)
    pm = np.asarray(pm, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    a = pm - p0
    b = p1 - p0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    w = np.cross(a, b)
    nw = float(np.linalg.norm(w))

    if na < 1e-10 or nb < 1e-10 or nw / max(na * nb, 1e-15) < 1e-3:
        return {
            "is_collinear": True,
            "center": 0.5 * (p0 + p1),
            "normal": np.array([0.0, 0.0, 1.0]),
            "radius": np.inf,
            "sweep_rad": 0.0,
        }

    center = p0 + np.cross((na * na) * b - (nb * nb) * a, w) / (2.0 * nw * nw)
    r0_vec = p0 - center
    rm_vec = pm - center
    r1_vec = p1 - center
    radius = float(np.linalg.norm(r0_vec))
    if radius < 1e-10 or radius > 1e5:
        return {
            "is_collinear": True,
            "center": 0.5 * (p0 + p1),
            "normal": np.array([0.0, 0.0, 1.0]),
            "radius": np.inf,
            "sweep_rad": 0.0,
        }

    e1 = r0_vec / radius
    rm_u = rm_vec / max(float(np.linalg.norm(rm_vec)), 1e-12)
    r1_u = r1_vec / max(float(np.linalg.norm(r1_vec)), 1e-12)

    n_arc = np.cross(e1, rm_u)
    n_len = float(np.linalg.norm(n_arc))
    if n_len < 1e-8:
        return {
            "is_collinear": True,
            "center": 0.5 * (p0 + p1),
            "normal": np.array([0.0, 0.0, 1.0]),
            "radius": np.inf,
            "sweep_rad": 0.0,
        }
    n_arc /= n_len
    e2 = np.cross(n_arc, e1)

    sweep = math.atan2(float(np.dot(r1_u, e2)), float(np.dot(r1_u, e1)))
    if sweep <= 0.0:
        sweep += 2.0 * math.pi
    return {
        "is_collinear": False,
        "center": center,
        "normal": n_arc,
        "e1": e1,
        "e2": e2,
        "radius": radius,
        "sweep_rad": float(sweep),
    }


def evaluate_circular_arc_3pt_numpy(
    ctrl_3x3: np.ndarray, u_samples: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact 3D circular arc (points, d1, d2) defined by (P0, Pmid, P1) at u in [0, 1]."""
    u = np.clip(np.asarray(u_samples, dtype=np.float64), 0.0, 1.0)
    p0, pm, p1 = ctrl_3x3[0], ctrl_3x3[1], ctrl_3x3[2]
    geom = circular_arc_geometry_from_3pt(p0, pm, p1)
    if geom["is_collinear"]:
        q1 = 2.0 * pm - 0.5 * (p0 + p1)
        omu = 1.0 - u
        pts = (omu**2)[:, None] * p0 + (2.0 * omu * u)[:, None] * q1 + (u**2)[:, None] * p1
        d1 = (2.0 * omu)[:, None] * (q1 - p0) + (2.0 * u)[:, None] * (p1 - q1)
        d2 = np.repeat((2.0 * (p0 - 2.0 * q1 + p1))[None, :], len(u), axis=0)
        return pts, d1, d2

    c = geom["center"]
    e1 = geom["e1"]
    e2 = geom["e2"]
    r = geom["radius"]
    sw = geom["sweep_rad"]
    theta = u * sw
    ct = np.cos(theta)[:, None]
    st = np.sin(theta)[:, None]
    pts = c[None, :] + r * (ct * e1[None, :] + st * e2[None, :])
    d1 = (r * sw) * (-st * e1[None, :] + ct * e2[None, :])
    d2 = -(r * sw * sw) * (ct * e1[None, :] + st * e2[None, :])
    return pts, d1, d2


def evaluate_circular_arc_3pt_torch(
    p0: torch.Tensor, pm: torch.Tensor, p1: torch.Tensor, u_grid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched differentiable PyTorch evaluation of A circular arcs (A,3) x S samples -> (A*S, 3) pts & tangents."""
    a = pm - p0
    b = p1 - p0
    na_sq = (a * a).sum(dim=-1, keepdim=True)
    nb_sq = (b * b).sum(dim=-1, keepdim=True)
    w = torch.linalg.cross(a, b, dim=-1)
    nw_sq = (w * w).sum(dim=-1, keepdim=True)
    sin_ang = torch.sqrt(nw_sq + 1e-16) / torch.sqrt((na_sq * nb_sq) + 1e-16)

    safe_denom = (2.0 * nw_sq).clamp(min=1e-12)
    center = p0 + torch.linalg.cross(na_sq * b - nb_sq * a, w, dim=-1) / safe_denom
    r0_vec = p0 - center
    rm_vec = pm - center
    r1_vec = p1 - center
    radius = torch.sqrt((r0_vec * r0_vec).sum(dim=-1, keepdim=True) + 1e-12).clamp(min=1e-6, max=1e3)

    e1 = r0_vec / radius
    rm_u = rm_vec / torch.sqrt((rm_vec * rm_vec).sum(dim=-1, keepdim=True) + 1e-12)
    r1_u = r1_vec / torch.sqrt((r1_vec * r1_vec).sum(dim=-1, keepdim=True) + 1e-12)

    n_raw = torch.linalg.cross(e1, rm_u, dim=-1)
    n_arc = n_raw / torch.sqrt((n_raw * n_raw).sum(dim=-1, keepdim=True) + 1e-12)
    e2 = torch.linalg.cross(n_arc, e1, dim=-1)

    y_arg = (r1_u * e2).sum(dim=-1, keepdim=True)
    x_arg = (r1_u * e1).sum(dim=-1, keepdim=True)
    x_safe = torch.where(x_arg.abs() < 1e-9, torch.full_like(x_arg, 1e-9), x_arg)
    sweep = torch.atan2(y_arg, x_safe)
    sweep = torch.where(sweep <= 0.0, sweep + 2.0 * math.pi, sweep)

    u = u_grid[None, :, None]
    theta = u * sweep[:, None, :]
    ct = torch.cos(theta)
    st = torch.sin(theta)

    pts_arc = center[:, None, :] + radius[:, None, :] * (ct * e1[:, None, :] + st * e2[:, None, :])
    d1_arc = (radius * sweep)[:, None, :] * (-st * e1[:, None, :] + ct * e2[:, None, :])

    q1 = 2.0 * pm - 0.5 * (p0 + p1)
    omu = 1.0 - u
    pts_quad = (omu**2) * p0[:, None, :] + (2.0 * omu * u) * q1[:, None, :] + (u**2) * p1[:, None, :]
    d1_quad = (2.0 * omu) * (q1 - p0)[:, None, :] + (2.0 * u) * (p1 - q1)[:, None, :]

    use_arc = ((sin_ang[:, None, :] >= 0.015) & (radius[:, None, :] < 50.0)).detach()
    pts = torch.where(use_arc, pts_arc, pts_quad).reshape(-1, 3)
    d1 = torch.where(use_arc, d1_arc, d1_quad).reshape(-1, 3)
    return pts, d1


def fit_circular_arc_to_polyline(
    points: np.ndarray, pin_endpoints: bool = False
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Fit a 3D circular arc (P0, Pmid, P1) to an ordered 3D polyline via PCA plane + Kåsa + Gauss-Newton."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 3 or not np.all(np.isfinite(pts)):
        p_s = np.nan_to_num(pts[0], nan=0.0) if n >= 1 else np.zeros(3)
        p_e = np.nan_to_num(pts[-1], nan=0.0) if n >= 1 else np.zeros(3)
        mid = 0.5 * (p_s + p_e)
        return np.vstack([p_s, mid, p_e]), 1e9, {"valid": False}

    centroid = pts.mean(axis=0)
    centered = pts - centroid
    try:
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(centered.T @ centered)
        order = np.argsort(evals)[::-1]
        s_vals = np.sqrt(np.maximum(evals[order], 0.0))
        vt = evecs[:, order].T
    if len(vt) < 3 or s_vals[1] < 1e-9:
        mid = 0.5 * (pts[0] + pts[-1])
        return np.vstack([pts[0], mid, pts[-1]]), 1e9, {"valid": False}

    u_ax, v_ax, n_ax = vt[0], vt[1], vt[2]
    plane_err = float(np.max(np.abs(centered @ n_ax)))

    xy = np.column_stack([centered @ u_ax, centered @ v_ax])
    A_kasa = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(n, dtype=np.float64)])
    rhs_kasa = xy[:, 0] ** 2 + xy[:, 1] ** 2
    sol, _, rank, _ = np.linalg.lstsq(A_kasa, rhs_kasa, rcond=None)
    if rank < 3:
        mid = 0.5 * (pts[0] + pts[-1])
        return np.vstack([pts[0], mid, pts[-1]]), 1e9, {"valid": False}

    cx_2d, cy_2d, c0 = float(sol[0]), float(sol[1]), float(sol[2])
    r_sq = c0 + cx_2d * cx_2d + cy_2d * cy_2d
    if r_sq <= 1e-12 or r_sq > 1e4:
        mid = 0.5 * (pts[0] + pts[-1])
        return np.vstack([pts[0], mid, pts[-1]]), 1e9, {"valid": False}
    radius = math.sqrt(r_sq)

    for _ in range(3):
        dx = xy[:, 0] - cx_2d
        dy = xy[:, 1] - cy_2d
        dist = np.hypot(dx, dy)
        if np.any(dist < 1e-9):
            break
        res = dist - radius
        J = np.column_stack([-dx / dist, -dy / dist, -np.ones(n)])
        step, _, _, _ = np.linalg.lstsq(J, -res, rcond=None)
        cx_2d += float(step[0])
        cy_2d += float(step[1])
        radius = max(1e-6, radius + float(step[2]))

    ang = np.arctan2(xy[:, 1] - cy_2d, xy[:, 0] - cx_2d)
    ang_unwrapped = np.unwrap(ang)
    th0, th1 = float(ang_unwrapped[0]), float(ang_unwrapped[-1])
    sweep_signed = th1 - th0
    sweep_abs = abs(sweep_signed)

    if sweep_abs < math.radians(8.0) or sweep_abs > math.radians(355.0):
        mid = 0.5 * (pts[0] + pts[-1])
        return np.vstack([pts[0], mid, pts[-1]]), 1e9, {"valid": False}

    c_3d = centroid + cx_2d * u_ax + cy_2d * v_ax
    th_mid = 0.5 * (th0 + th1)

    def pt_at(th: float) -> np.ndarray:
        return c_3d + radius * (math.cos(th) * u_ax + math.sin(th) * v_ax)

    p0_fit = pts[0].copy() if pin_endpoints else pt_at(th0)
    pm_fit = pt_at(th_mid)
    p1_fit = pts[-1].copy() if pin_endpoints else pt_at(th1)
    ctrl_3x3 = np.vstack([p0_fit, pm_fit, p1_fit])

    geom_chk = circular_arc_geometry_from_3pt(p0_fit, pm_fit, p1_fit)
    if geom_chk["is_collinear"]:
        dense_arc, _, _ = evaluate_circular_arc_3pt_numpy(ctrl_3x3, np.linspace(0.0, 1.0, 64))
        dists_to_arc = np.min(np.linalg.norm(pts[:, None, :] - dense_arc[None, :, :], axis=-1), axis=1)
    else:
        rel_q = pts - geom_chk["center"][None, :]
        z_oop = rel_q @ geom_chk["normal"]
        x_ip = rel_q @ geom_chk["e1"]
        y_ip = rel_q @ geom_chk["e2"]
        rho = np.hypot(x_ip, y_ip)
        phi = np.mod(np.arctan2(y_ip, x_ip), 2.0 * math.pi)
        in_span = phi <= geom_chk["sweep_rad"] + 1e-9
        d_interior = np.hypot(rho - geom_chk["radius"], z_oop)
        d_ends = np.minimum(
            np.linalg.norm(pts - p0_fit[None, :], axis=1),
            np.linalg.norm(pts - p1_fit[None, :], axis=1),
        )
        dists_to_arc = np.where(in_span, d_interior, d_ends)
    max_err = float(np.max(dists_to_arc))

    orient_sign = 1.0 if sweep_signed >= 0 else -1.0
    return ctrl_3x3, max_err, {
        "valid": True,
        "center": c_3d,
        "normal": n_ax * orient_sign,
        "e1": u_ax,
        "e2": v_ax * orient_sign,
        "radius": float(radius),
        "sweep_rad": float(sweep_abs),
        "plane_err": plane_err,
    }


def fit_clamped_bspline_to_polyline(
    points: np.ndarray,
    num_ctrl: int,
    reg_smooth: float = 1e-3,
    pin_endpoints: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Fit a clamped B-spline (or line if num_ctrl==2) to an ordered 3D point chain."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        raise ValueError("Need at least 2 points to fit a curve.")

    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    total_len = float(cum[-1])
    if total_len < 1e-12:
        ctrl = np.repeat(pts[:1], 2, axis=0)
        knots = clamped_uniform_knots(2, 1)
        return ctrl, knots, 1, 0.0

    u = cum / total_len
    num_ctrl = max(2, min(num_ctrl, n))
    degree = 1 if num_ctrl == 2 else min(3, num_ctrl - 1)
    knots = clamped_uniform_knots(num_ctrl, degree)

    if num_ctrl == 2:
        ctrl = np.vstack([pts[0], pts[-1]])
        pred = (1.0 - u)[:, None] * ctrl[0] + u[:, None] * ctrl[1]
        max_err = float(np.linalg.norm(pred - pts, axis=1).max())
        return ctrl, knots, 1, max_err

    B, _, _, _, _ = bspline_basis_matrices(num_ctrl, u, degree=degree, knots=knots)
    D2 = np.diff(np.eye(num_ctrl, dtype=np.float64), n=2, axis=0)

    if pin_endpoints and num_ctrl > 2:
        p0, p1 = pts[0], pts[-1]
        rhs_pts = pts - B[:, :1] @ p0[None, :] - B[:, -1:] @ p1[None, :]
        B_in = B[:, 1:-1]
        D2_in = D2[:, 1:-1]
        D2_rhs = -(D2[:, :1] @ p0[None, :] + D2[:, -1:] @ p1[None, :])
        lhs = B_in.T @ B_in + reg_smooth * (D2_in.T @ D2_in) + 1e-9 * np.eye(num_ctrl - 2)
        rhs = B_in.T @ rhs_pts + reg_smooth * (D2_in.T @ D2_rhs)
        ctrl_in = np.linalg.solve(lhs, rhs)
        ctrl = np.vstack([p0[None, :], ctrl_in, p1[None, :]])
    else:
        lhs = B.T @ B + reg_smooth * (D2.T @ D2) + 1e-9 * np.eye(num_ctrl)
        rhs = B.T @ pts
        ctrl = np.linalg.solve(lhs, rhs)

    pred = B @ ctrl
    max_err = float(np.linalg.norm(pred - pts, axis=1).max())
    return ctrl, knots, degree, max_err


@dataclass
class StrokeCalibrationSpec:
    """Sub-pixel Gaussian stroke calibration derived directly from input 3D line-kernel baseline."""

    spacing_px: float = 0.32
    sigma_perp_px: float = 0.36
    sigma_para_px: float = 0.72
    single_stroke_opacity: float = 0.185
    is_3d_kernel_calibrated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "spacing_px": round(float(self.spacing_px), 5),
            "sigma_perp_px": round(float(self.sigma_perp_px), 5),
            "sigma_para_px": round(float(self.sigma_para_px), 5),
            "single_stroke_opacity": round(float(self.single_stroke_opacity), 5),
            "is_3d_kernel_calibrated": bool(self.is_3d_kernel_calibrated),
        }


@dataclass
class RibbonGeometry:
    """Local surface-normal Darboux frame & stroke appearance along a 3D curve."""

    edge_class: str  # "SILHOUETTE_CONTOUR", "DIHEDRAL_CREASE", "SURFACE_STRIPE", "TOPOLOGY_BRIDGE"
    control_normals: np.ndarray  # (M, 3) unit outward surface normal at each control point
    half_width_px: float = 0.40
    thickness_px: float = 0.26
    inward_shift_px: float = 0.0
    inward_sign: float = 1.0
    dihedral_deg: float = 0.0
    depth_jump_rel: float = 0.0
    albedo_contrast: float = 0.0
    coaxial_family_id: int = -1
    view_mode: str = "STATIC_FEATURE"  # "STATIC_FEATURE" or "HORIZON_CONTOUR"
    grazing_sigma: float = 0.30
    horizon_grazing_support_ratio: float = 0.0
    front_blank_contradiction_ratio: float = 0.0
    cole_category: str = "SHARP_CREASE"  # One of COLE_CATEGORIES (Cole et al., SIGGRAPH 2008)
    cole_salience: float = 0.74          # Predicted human-drawing consensus probability p_draw in [0, 1]
    cole_grade: str = "G2_STRUCTURAL_CREASE"  # One of COLE_GRADES (G1..G5 human-consensus tier)
    planar_dihedral_deg: float = 0.0
    photometric_stationarity: float = 1.0
    face_normal_pos: tuple[float, float, float] | None = None
    face_normal_neg: tuple[float, float, float] | None = None
    is_support_contact: bool = False
    chroma_contrast: float = 0.0
    luma_contrast: float = 0.0
    detail_subrole: str = ""


@dataclass
class GeometricCarrierSpec:
    """Underlying infinite/closed/smooth geometric carrier shared by 1..K topological curve edges."""

    carrier_id: int
    carrier_type: str  # "LINE_3D", "CIRCLE_3D", "ARC_3D", "CUBIC_BSPLINE_3D"
    origin: np.ndarray  # (3,) line origin, circle center, or spline start
    axis_or_normal: np.ndarray  # (3,) unit line direction or circle plane normal
    radius: float = 0.0
    is_closed_loop: bool = False
    member_curve_ids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "carrier_id": int(self.carrier_id),
            "carrier_type": self.carrier_type,
            "origin": [float(x) for x in self.origin],
            "axis_or_normal": [float(x) for x in self.axis_or_normal],
            "radius": float(self.radius),
            "is_closed_loop": bool(self.is_closed_loop),
            "member_curve_ids": [int(c) for c in self.member_curve_ids],
        }


@dataclass
class ParametricCurvePrimitive:
    """Single topological 3D parametric curve interval referencing an underlying GeometricCarrierSpec."""

    curve_id: int
    primitive_type: str  # "LINE_3D", "ARC_3D", "CUBIC_BSPLINE_3D"
    control_points: np.ndarray  # (M, 3) float64
    knots: np.ndarray  # (M + degree + 1,) float64
    degree: int
    start_node_id: int = -1
    end_node_id: int = -1
    carrier_id: int = -1
    pixel_scale: float = 0.0035
    width_px: float = 0.42
    opacity: float = 0.145
    role: str = "PRIMARY"
    supporting_views: list[str] = field(default_factory=list)
    source_parent_ids: list[int] = field(default_factory=list)
    confidence: float = 1.0
    ribbon: RibbonGeometry | None = None
    canonical_subtype: str = ""
    canonical_fit_mode: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.canonical_subtype:
            self.metadata["canonical_subtype"] = self.canonical_subtype
        elif "canonical_subtype" in self.metadata:
            self.canonical_subtype = self.metadata["canonical_subtype"]

    def evaluate(self, num_samples: int = 32) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (u, points, d1, d2) at uniform parameter samples on [0, 1]."""
        u = np.linspace(0.0, 1.0, max(2, num_samples), dtype=np.float64)
        if self.primitive_type == "ARC_3D" and len(self.control_points) == 3:
            pts, d1, d2 = evaluate_circular_arc_3pt_numpy(self.control_points, u)
            return u, pts, d1, d2

        B, B_du, B_d2u, _, _ = bspline_basis_matrices(
            len(self.control_points), u, degree=self.degree, knots=self.knots
        )
        pts = B @ self.control_points
        d1 = B_du @ self.control_points
        d2 = B_d2u @ self.control_points
        return u, pts, d1, d2

    def evaluate_darboux_frame(
        self, num_samples: int = 32
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (u, pts, T_unit, B_unit, N_surf_unit) along the curve."""
        u, pts, d1, _ = self.evaluate(num_samples=num_samples)
        d1_nrm = np.linalg.norm(d1, axis=1, keepdims=True)
        T = np.where(d1_nrm > 1e-12, d1 / np.maximum(d1_nrm, 1e-12), np.array([1.0, 0.0, 0.0]))

        if self.ribbon is not None and len(self.ribbon.control_normals) == len(self.control_points):
            cn = self.ribbon.control_normals
            if self.primitive_type == "ARC_3D" and len(cn) == 3:
                omu = (1.0 - u)[:, None]
                uu = u[:, None]
                n_interp = (omu * omu) * cn[0] + (2.0 * omu * uu) * cn[1] + (uu * uu) * cn[2]
            else:
                B_mat, _, _, _, _ = bspline_basis_matrices(
                    len(cn), u, degree=min(self.degree, len(cn) - 1), knots=self.knots if len(cn) == len(self.control_points) else None
                )
                n_interp = B_mat @ cn
        else:
            n_interp = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(u), 1))

        n_proj = n_interp - np.sum(n_interp * T, axis=1, keepdims=True) * T
        n_len = np.linalg.norm(n_proj, axis=1, keepdims=True)
        bad = n_len[:, 0] < 1e-6
        if np.any(bad):
            ref = np.where(np.abs(T[bad, 0:1]) < 0.85, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
            n_proj[bad] = np.cross(T[bad], ref)
            n_len = np.linalg.norm(n_proj, axis=1, keepdims=True)
        N_surf = n_proj / np.maximum(n_len, 1e-9)
        B_tangent = np.cross(N_surf, T)
        B_tangent /= np.maximum(np.linalg.norm(B_tangent, axis=1, keepdims=True), 1e-9)
        return u, pts, T, B_tangent, N_surf

    def mean_surface_normal(self) -> np.ndarray | None:
        if self.ribbon is None or len(self.ribbon.control_normals) == 0:
            return None
        avg = self.ribbon.control_normals.mean(axis=0)
        ln = float(np.linalg.norm(avg))
        return avg / ln if ln > 1e-8 else None

    def arc_length(self, num_samples: int = 48) -> float:
        if self.primitive_type == "LINE_3D" and len(self.control_points) == 2:
            return float(np.linalg.norm(self.control_points[-1] - self.control_points[0]))
        _, pts, _, _ = self.evaluate(num_samples=num_samples)
        return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    def endpoint_tangent(self, end: int) -> np.ndarray:
        """Unit tangent pointing OUTWARD from curve interior at endpoint `end` (0=start, 1=end)."""
        _, _, d1, _ = self.evaluate(num_samples=8)
        vec = -d1[0] if end == 0 else d1[-1]
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-12:
            chord = self.control_points[0] - self.control_points[-1] if end == 0 else self.control_points[-1] - self.control_points[0]
            cn = float(np.linalg.norm(chord))
            return chord / max(cn, 1e-12)
        return vec / nrm


@dataclass
class JunctionNode:
    """Explicit 3D topological graph vertex shared by 1..K curve endpoints."""

    node_id: int
    position: np.ndarray  # (3,) float64
    incident: list[tuple[int, int]] = field(default_factory=list)  # [(curve_id, end_idx 0|1), ...]
    kind: str = "ENDPOINT"  # "ENDPOINT", "SMOOTH_CONTINUATION", "CORNER", "JUNCTION_T", "JUNCTION_X", "JUNCTION_MULTI"

    @property
    def degree(self) -> int:
        return len(self.incident)


@dataclass
class CurveNetwork3D:
    """Universal 3D parametric curve network with carrier-topology separation."""

    scene_name: str
    curves: dict[int, ParametricCurvePrimitive] = field(default_factory=dict)
    nodes: dict[int, JunctionNode] = field(default_factory=dict)
    carriers: dict[int, GeometricCarrierSpec] = field(default_factory=dict)
    coaxial_families: list[Any] = field(default_factory=list)
    lathe_generators: list[Any] = field(default_factory=list)
    tube_generators: list[Any] = field(default_factory=list)
    planar_patches: list[dict[str, Any]] = field(default_factory=list)
    stroke_calibration: StrokeCalibrationSpec | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def sync_endpoints_from_nodes(self) -> None:
        """Enforce exact C0 continuity by copying shared JunctionNode coordinates into curve endpoints."""
        for curve in self.curves.values():
            if curve.start_node_id in self.nodes:
                curve.control_points[0] = self.nodes[curve.start_node_id].position.copy()
            if curve.end_node_id in self.nodes:
                curve.control_points[-1] = self.nodes[curve.end_node_id].position.copy()

    def rebuild_node_incidence(self) -> None:
        for node in self.nodes.values():
            node.incident.clear()
        for cid, curve in self.curves.items():
            if curve.start_node_id in self.nodes:
                self.nodes[curve.start_node_id].incident.append((cid, 0))
            if curve.end_node_id in self.nodes:
                self.nodes[curve.end_node_id].incident.append((cid, 1))
        orphan_ids = [nid for nid, node in self.nodes.items() if len(node.incident) == 0]
        for nid in orphan_ids:
            del self.nodes[nid]

        for node in self.nodes.values():
            if node.kind == "JUNCTION_T" and node.degree < 3:
                node.kind = "ENDPOINT" if node.degree == 1 else "CORNER"

        # Sync carrier membership
        for car in self.carriers.values():
            car.member_curve_ids = [cid for cid in car.member_curve_ids if cid in self.curves]
        empty_carriers = [kid for kid, car in self.carriers.items() if not car.member_curve_ids]
        for kid in empty_carriers:
            del self.carriers[kid]

    def summary_stats(self) -> dict[str, Any]:
        lengths = np.array([c.arc_length() for c in self.curves.values()], dtype=np.float64)
        n_curves = len(self.curves)
        n_lines = sum(1 for c in self.curves.values() if c.primitive_type == "LINE_3D")
        n_arcs = sum(1 for c in self.curves.values() if c.primitive_type == "ARC_3D")
        n_splines = sum(1 for c in self.curves.values() if c.primitive_type == "CUBIC_BSPLINE_3D")
        n_closed_rings = sum(1 for car in self.carriers.values() if car.is_closed_loop)
        mv_supported = sum(1 for c in self.curves.values() if len(c.supporting_views) >= 2)
        total_ctrl = sum(len(c.control_points) for c in self.curves.values())

        carrier_Ids = {c.carrier_id for c in self.curves.values() if c.carrier_id >= 0}
        n_unique_carriers = len(carrier_Ids) if carrier_Ids else n_curves
        carrier_lengths: list[float] = []
        if self.carriers:
            for car in self.carriers.values():
                if car.member_curve_ids:
                    carrier_lengths.append(sum(self.curves[cid].arc_length() for cid in car.member_curve_ids if cid in self.curves))
        else:
            carrier_lengths = lengths.tolist()
        car_len_arr = np.array(carrier_lengths, dtype=np.float64) if carrier_lengths else np.zeros(0, dtype=np.float64)

        edge_class_counts: dict[str, int] = {}
        view_mode_counts: dict[str, int] = {}
        cole_category_counts: dict[str, int] = {}
        cole_grade_counts: dict[str, int] = {}
        for c in self.curves.values():
            if c.ribbon is not None:
                ec = c.ribbon.edge_class
                edge_class_counts[ec] = edge_class_counts.get(ec, 0) + 1
                vm = c.ribbon.view_mode
                view_mode_counts[vm] = view_mode_counts.get(vm, 0) + 1
                cc = c.ribbon.cole_category
                cole_category_counts[cc] = cole_category_counts.get(cc, 0) + 1
                cg = c.ribbon.cole_grade
                cole_grade_counts[cg] = cole_grade_counts.get(cg, 0) + 1

        deg_counts: dict[str, int] = {"deg1_open": 0, "deg2_cont": 0, "deg3_t": 0, "deg4plus_x": 0, "deg3plus_junction": 0}
        for node in self.nodes.values():
            if node.degree == 1:
                deg_counts["deg1_open"] += 1
            elif node.degree == 2:
                deg_counts["deg2_cont"] += 1
            elif node.degree == 3:
                deg_counts["deg3_t"] += 1
                deg_counts["deg3plus_junction"] += 1
            elif node.degree >= 4:
                deg_counts["deg4plus_x"] += 1
                deg_counts["deg3plus_junction"] += 1

        return {
            "scene": self.scene_name,
            "num_curves": n_curves,
            "num_unique_carriers": n_unique_carriers,
            "num_closed_loop_carriers": n_closed_rings,
            "num_line_3d": n_lines,
            "num_arc_3d": n_arcs,
            "num_cubic_bspline_3d": n_splines,
            "edge_class_counts": edge_class_counts,
            "view_mode_counts": view_mode_counts,
            "cole_category_counts": cole_category_counts,
            "cole_grade_counts": cole_grade_counts,
            "total_control_points": total_ctrl,
            "num_nodes": len(self.nodes),
            "node_degrees": deg_counts,
            "open_endpoint_ratio": float(deg_counts["deg1_open"] / max(1, 2 * n_curves)),
            "carrier_open_endpoint_ratio": float(deg_counts["deg1_open"] / max(1, 2 * n_unique_carriers)),
            "multiview_2plus_curve_count": mv_supported,
            "multiview_2plus_curve_ratio": float(mv_supported / max(1, n_curves)),
            "total_arc_length": float(lengths.sum()) if n_curves else 0.0,
            "median_arc_length": float(np.median(lengths)) if n_curves else 0.0,
            "mean_arc_length": float(lengths.mean()) if n_curves else 0.0,
            "p90_arc_length": float(np.percentile(lengths, 90)) if n_curves else 0.0,
            "median_carrier_length": float(np.median(car_len_arr)) if len(car_len_arr) else 0.0,
            "mean_carrier_length": float(car_len_arr.mean()) if len(car_len_arr) else 0.0,
            "p90_carrier_length": float(np.percentile(car_len_arr, 90)) if len(car_len_arr) else 0.0,
        }

    def to_line_gaussians(
        self,
        spacing_px: float | None = None,
        longitudinal_sigma_px: float | None = None,
        color_mode: str = "ink",
        use_ribbon_surflets: bool = True,
        camera_center: np.ndarray | None = None,
        allowed_cole_categories: set[str] | frozenset[str] | None = None,
        allowed_cole_grades: set[str] | frozenset[str] | None = None,
        min_cole_salience: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Sample static curves/ribbons into an anisotropic 3D Gaussian bank, optionally filtered by Cole-2008 artist layers."""
        _ = camera_center  # Universal representation uses zero view-baked lathe/tube hacks
        cal = self.stroke_calibration
        eff_spacing_px = float(spacing_px) if spacing_px is not None else (cal.spacing_px if cal is not None else 0.35)
        eff_para_px = (
            float(longitudinal_sigma_px)
            if longitudinal_sigma_px is not None
            else (cal.sigma_para_px if cal is not None else 0.75)
        )
        means_list: list[np.ndarray] = []
        cov_list: list[np.ndarray] = []
        opac_list: list[np.ndarray] = []
        color_list: list[np.ndarray] = []
        prim_ids: list[np.ndarray] = []
        normals_list: list[np.ndarray] = []
        is_hor_list: list[np.ndarray] = []
        graze_sig_list: list[np.ndarray] = []

        eye3 = np.eye(3, dtype=np.float64)
        for idx, cid in enumerate(sorted(self.curves.keys())):
            curve = self.curves[cid]
            if allowed_cole_categories is not None or allowed_cole_grades is not None or min_cole_salience > 0.0:
                c_cat = curve.ribbon.cole_category if curve.ribbon is not None else "SHARP_CREASE"
                c_grd = curve.ribbon.cole_grade if curve.ribbon is not None else "G2_STRUCTURAL_CREASE"
                c_sal = curve.ribbon.cole_salience if curve.ribbon is not None else 0.74
                if allowed_cole_categories is not None and c_cat not in allowed_cole_categories:
                    continue
                if allowed_cole_grades is not None and c_grd not in allowed_cole_grades:
                    continue
                if c_sal < min_cole_salience:
                    continue
            p = max(float(curve.pixel_scale), 1e-5)
            length = curve.arc_length(num_samples=48)
            step = max(eff_spacing_px * p, 1e-5)
            n_seg = max(1, int(np.ceil(length / step)))

            if use_ribbon_surflets and curve.ribbon is not None:
                _, pts, _, B_frame, N_frame = curve.evaluate_darboux_frame(num_samples=n_seg + 1)
                seg_vecs = pts[1:] - pts[:-1]
                seg_mids = 0.5 * (pts[1:] + pts[:-1])
                seg_lens = np.linalg.norm(seg_vecs, axis=1)
                tangents = np.zeros_like(seg_vecs)
                valid = seg_lens > 1e-12
                tangents[valid] = seg_vecs[valid] / seg_lens[valid, None]
                tangents[~valid] = np.array([1.0, 0.0, 0.0], dtype=np.float64)

                n_mid = 0.5 * (N_frame[1:] + N_frame[:-1])
                n_mid = n_mid - np.sum(n_mid * tangents, axis=1, keepdims=True) * tangents
                n_len = np.linalg.norm(n_mid, axis=1, keepdims=True)
                bad_n = n_len[:, 0] < 1e-6
                if np.any(bad_n):
                    b_fallback = 0.5 * (B_frame[1:] + B_frame[:-1])
                    n_mid[bad_n] = np.cross(tangents[bad_n], b_fallback[bad_n])
                    n_len = np.linalg.norm(n_mid, axis=1, keepdims=True)
                N_seg = n_mid / np.maximum(n_len, 1e-9)
                B_seg = np.cross(N_seg, tangents)
                B_seg /= np.maximum(np.linalg.norm(B_seg, axis=1, keepdims=True), 1e-9)

                if abs(curve.ribbon.inward_shift_px) > 1e-6:
                    seg_mids = seg_mids + (curve.ribbon.inward_shift_px * curve.ribbon.inward_sign * p) * B_seg

                sig_para = np.maximum(eff_para_px * p, 0.65 * seg_lens)
                sig_width = max(curve.ribbon.half_width_px * p, 1e-5)
                sig_thick = max(curve.ribbon.thickness_px * p, 1e-5)

                tt = tangents[:, :, None] * tangents[:, None, :]
                bb = B_seg[:, :, None] * B_seg[:, None, :]
                nn = N_seg[:, :, None] * N_seg[:, None, :]
                cov = (sig_para[:, None, None] ** 2) * tt + (sig_width**2) * bb + (sig_thick**2) * nn
            else:
                _, pts, _, _ = curve.evaluate(num_samples=n_seg + 1)
                seg_vecs = pts[1:] - pts[:-1]
                seg_mids = 0.5 * (pts[1:] + pts[:-1])
                seg_lens = np.linalg.norm(seg_vecs, axis=1)
                tangents = np.zeros_like(seg_vecs)
                valid = seg_lens > 1e-12
                tangents[valid] = seg_vecs[valid] / seg_lens[valid, None]
                tangents[~valid] = np.array([1.0, 0.0, 0.0], dtype=np.float64)

                w_px = cal.sigma_perp_px if (cal is not None and curve.ribbon is None) else curve.width_px
                sigma_perp = max(w_px * p, 1e-5)
                sigma_para = np.maximum(eff_para_px * p, 0.65 * seg_lens)
                tt = tangents[:, :, None] * tangents[:, None, :]
                cov = (sigma_para[:, None, None] ** 2) * tt + (sigma_perp**2) * (eye3[None, :, :] - tt)
                N_seg = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(seg_mids), 1))

            m = len(seg_mids)
            eff_opac = cal.single_stroke_opacity if (cal is not None and curve.ribbon is None) else curve.opacity
            is_h = curve.ribbon is not None and curve.ribbon.view_mode == "HORIZON_CONTOUR"
            g_sig = curve.ribbon.grazing_sigma if curve.ribbon is not None else 0.30
            means_list.append(seg_mids)
            cov_list.append(cov)
            opac_list.append(np.full(m, np.clip(eff_opac, 0.01, 0.99), dtype=np.float64))
            prim_ids.append(np.full(m, cid, dtype=np.int32))
            normals_list.append(N_seg.astype(np.float64))
            is_hor_list.append(np.full(m, is_h, dtype=bool))
            graze_sig_list.append(np.full(m, g_sig, dtype=np.float64))

            if color_mode == "ink":
                color_list.append(np.zeros((m, 3), dtype=np.float64))
            elif color_mode == "cole_category":
                c_cat = curve.ribbon.cole_category if curve.ribbon is not None else "SHARP_CREASE"
                col = COLE_CATEGORY_COLORS.get(c_cat, np.array([0.2, 0.2, 0.2], dtype=np.float64))
                color_list.append(np.repeat(col[None, :], m, axis=0))
            elif color_mode == "cole_grade":
                c_grd = curve.ribbon.cole_grade if curve.ribbon is not None else "G2_STRUCTURAL_CREASE"
                col = COLE_GRADE_COLORS.get(c_grd, np.array([0.2, 0.2, 0.2], dtype=np.float64))
                color_list.append(np.repeat(col[None, :], m, axis=0))
            elif color_mode == "cole_consensus_heatmap":
                c_sal = float(curve.ribbon.cole_salience) if curve.ribbon is not None else 0.74
                col = cole_consensus_heatmap_rgb(c_sal)
                color_list.append(np.repeat(col[None, :], m, axis=0))
            elif color_mode == "edge_class" and curve.ribbon is not None:
                col = EDGE_CLASS_COLORS.get(curve.ribbon.edge_class, np.array([0.2, 0.2, 0.2], dtype=np.float64))
                color_list.append(np.repeat(col[None, :], m, axis=0))
            else:
                if curve.role == "CLOSED_CIRCLE_ARC":
                    col = np.array([0.96, 0.52, 0.0], dtype=np.float64)
                elif curve.role == "BRIDGE":
                    col = np.array([0.95, 0.20, 0.10], dtype=np.float64)
                elif curve.primitive_type == "ARC_3D":
                    col = np.array([0.88, 0.68, 0.06], dtype=np.float64)
                elif curve.primitive_type == "LINE_3D":
                    col = np.array([0.12, 0.45, 0.86], dtype=np.float64)
                else:
                    col = COLOR_PALETTE[(curve.carrier_id if curve.carrier_id >= 0 else idx) % len(COLOR_PALETTE)]
                color_list.append(np.repeat(col[None, :], m, axis=0))

        if not means_list:
            return {
                "means": np.zeros((0, 3), dtype=np.float64),
                "covariance": np.zeros((0, 3, 3), dtype=np.float64),
                "opacity": np.zeros((0,), dtype=np.float64),
                "colors": np.zeros((0, 3), dtype=np.float64),
                "primitive_id": np.zeros((0,), dtype=np.int32),
                "normals": np.zeros((0, 3), dtype=np.float64),
                "is_horizon": np.zeros((0,), dtype=bool),
                "grazing_sigma": np.zeros((0,), dtype=np.float64),
            }

        return {
            "means": np.concatenate(means_list, axis=0),
            "covariance": np.concatenate(cov_list, axis=0),
            "opacity": np.concatenate(opac_list, axis=0),
            "colors": np.concatenate(color_list, axis=0),
            "primitive_id": np.concatenate(prim_ids, axis=0),
            "normals": np.concatenate(normals_list, axis=0),
            "is_horizon": np.concatenate(is_hor_list, axis=0),
            "grazing_sigma": np.concatenate(graze_sig_list, axis=0),
        }

    def export_obj(self, path: str | Path, samples_per_curve: int = 24) -> Path:
        out_path = resolve_safe_path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines_out: list[str] = [f"# vec_spline3d_universal CurveNetwork3D scene={self.scene_name}"]
        v_offset = 1
        for cid in sorted(self.curves.keys()):
            curve = self.curves[cid]
            n_s = 2 if curve.primitive_type == "LINE_3D" else max(12, samples_per_curve)
            _, pts, _, _ = curve.evaluate(num_samples=n_s)
            for p in pts:
                lines_out.append(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            idx_str = " ".join(str(v_offset + k) for k in range(len(pts)))
            lines_out.append(f"l {idx_str}")
            v_offset += len(pts)
        with _atomic_output(out_path) as tmp:
            tmp.write(("\n".join(lines_out) + "\n").encode("utf-8"))
        return out_path

    @classmethod
    def load_package(cls, out_dir: str | Path) -> CurveNetwork3D:
        out_dir = resolve_safe_path(out_dir)
        doc = json.loads(resolve_safe_path(out_dir / "curve_network.json").read_text(encoding="utf-8"))
        with np.load(resolve_safe_path(out_dir / "curve_controls.npz"), allow_pickle=False) as cz:
            ctrl_all = np.array(cz["control_points"], dtype=np.float64)
            nrm_all = np.array(cz["control_normals"], dtype=np.float64) if "control_normals" in cz.files else None
            knots_all = np.array(cz["knots"], dtype=np.float64)
            c_off = np.array(cz["ctrl_offsets"], dtype=np.int32)
            k_off = np.array(cz["knot_offsets"], dtype=np.int32)

        curves: dict[int, ParametricCurvePrimitive] = {}
        for i, c in enumerate(doc["curves"]):
            cid = int(c["curve_id"])
            cp = ctrl_all[c_off[i, 0] : c_off[i, 1]].copy()
            rib: RibbonGeometry | None = None
            if "cole_category" in c or (nrm_all is not None and c_off[i, 1] <= len(nrm_all)):
                cn = (
                    nrm_all[c_off[i, 0] : c_off[i, 1]].copy()
                    if (nrm_all is not None and c_off[i, 1] <= len(nrm_all))
                    else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(cp), 1))
                )
                cat_c = str(c.get("cole_category", "SHARP_CREASE"))
                ec = (
                    "SILHOUETTE_CONTOUR"
                    if cat_c in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR")
                    else ("DIHEDRAL_CREASE" if cat_c == "SHARP_CREASE" else "SURFACE_STRIPE")
                )
                fn_pos_raw = c.get("face_normal_pos")
                fn_neg_raw = c.get("face_normal_neg")
                fn_pos = (
                    (float(fn_pos_raw[0]), float(fn_pos_raw[1]), float(fn_pos_raw[2]))
                    if isinstance(fn_pos_raw, (list, tuple)) and len(fn_pos_raw) == 3
                    else None
                )
                fn_neg = (
                    (float(fn_neg_raw[0]), float(fn_neg_raw[1]), float(fn_neg_raw[2]))
                    if isinstance(fn_neg_raw, (list, tuple)) and len(fn_neg_raw) == 3
                    else None
                )
                rib = RibbonGeometry(
                    edge_class=ec,
                    control_normals=cn,
                    half_width_px=float(c.get("width_px", 0.40)),
                    view_mode=str(c.get("view_mode", "STATIC_FEATURE")),
                    cole_category=cat_c,
                    cole_grade=str(c.get("cole_grade", "G2_STRUCTURAL_CREASE")),
                    cole_salience=float(c.get("cole_salience", 0.74)),
                    planar_dihedral_deg=float(c.get("planar_dihedral_deg", 0.0)),
                    photometric_stationarity=float(c.get("photometric_stationarity", 1.0)),
                    chroma_contrast=float(c.get("chroma_contrast", 0.0)),
                    luma_contrast=float(c.get("luma_contrast", 0.0)),
                    albedo_contrast=float(c.get("albedo_contrast", 0.0)),
                    coaxial_family_id=int(c.get("coaxial_family_id", -1)),
                    detail_subrole=str(c.get("detail_subrole", "")),
                    face_normal_pos=fn_pos,
                    face_normal_neg=fn_neg,
                    is_support_contact=bool(c.get("is_support_contact", False)),
                )
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type=c["primitive_type"],
                control_points=cp,
                knots=knots_all[k_off[i, 0] : k_off[i, 1]].copy(),
                degree=int(c["degree"]),
                start_node_id=int(c.get("start_node_id", -1)),
                end_node_id=int(c.get("end_node_id", -1)),
                carrier_id=int(c.get("carrier_id", -1)),
                pixel_scale=float(c["pixel_scale"]),
                width_px=float(c["width_px"]),
                opacity=float(c["opacity"]),
                role=c.get("role", "PRIMARY"),
                canonical_subtype=c.get("canonical_subtype", c.get("metadata", {}).get("canonical_subtype", "")),
                canonical_fit_mode=c.get("canonical_fit_mode", ""),
                metadata=dict(c.get("metadata", {})),
                supporting_views=list(c.get("supporting_views", [])),
                source_parent_ids=[int(x) for x in c.get("source_parent_ids", [])],
                confidence=float(c.get("confidence", 1.0)),
                ribbon=rib,
            )

        nodes: dict[int, JunctionNode] = {}
        for nd in doc.get("nodes", []):
            nid = int(nd["node_id"])
            nodes[nid] = JunctionNode(
                node_id=nid,
                position=np.asarray(nd["position"], dtype=np.float64),
                kind=nd.get("kind", "CORNER"),
                incident=[(int(a), int(b)) for a, b in nd.get("incident", [])],
            )

        carriers: dict[int, GeometricCarrierSpec] = {}
        for cr in doc.get("carriers", []):
            kid = int(cr["carrier_id"])
            carriers[kid] = GeometricCarrierSpec(
                carrier_id=kid,
                carrier_type=cr["carrier_type"],
                origin=np.asarray(cr["origin"], dtype=np.float64),
                axis_or_normal=np.asarray(cr["axis_or_normal"], dtype=np.float64),
                radius=float(cr.get("radius", 0.0)),
                is_closed_loop=bool(cr.get("is_closed_loop", False)),
                member_curve_ids=[int(m) for m in cr.get("member_curve_ids", [])],
            )

        net = cls(scene_name=doc["scene"], curves=curves, nodes=nodes, carriers=carriers)
        net.coaxial_families = doc.get("coaxial_families", [])
        net.planar_patches = doc.get("planar_patches", [])
        if doc.get("stroke_calibration"):
            net.stroke_calibration = StrokeCalibrationSpec(**doc["stroke_calibration"])
        net.metadata = dict(doc.get("metadata", {}))
        return net

    def save_package(self, out_dir: str | Path, *, include_derived: bool = True) -> dict[str, str]:
        out = resolve_safe_path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.sync_endpoints_from_nodes()

        all_ctrl: list[np.ndarray] = []
        all_ctrl_nrm: list[np.ndarray] = []
        all_knots: list[np.ndarray] = []
        ctrl_offsets: list[tuple[int, int]] = []
        knot_offsets: list[tuple[int, int]] = []
        curves_doc: list[dict[str, Any]] = []

        c_off = 0
        k_off = 0
        for cid in sorted(self.curves.keys()):
            c = self.curves[cid]
            m = len(c.control_points)
            km = len(c.knots)
            all_ctrl.append(c.control_points)
            if c.ribbon is not None and len(c.ribbon.control_normals) == m:
                all_ctrl_nrm.append(c.ribbon.control_normals)
            else:
                all_ctrl_nrm.append(np.zeros((m, 3), dtype=np.float64))
            all_knots.append(c.knots)
            ctrl_offsets.append((c_off, c_off + m))
            knot_offsets.append((k_off, k_off + km))
            c_off += m
            k_off += km

            entry: dict[str, Any] = {
                "curve_id": int(cid),
                "carrier_id": int(c.carrier_id),
                "primitive_type": c.primitive_type,
                "degree": int(c.degree),
                "num_control_points": int(m),
                "ctrl_slice": [ctrl_offsets[-1][0], ctrl_offsets[-1][1]],
                "knot_slice": [knot_offsets[-1][0], knot_offsets[-1][1]],
                "start_node_id": int(c.start_node_id),
                "end_node_id": int(c.end_node_id),
                "pixel_scale": float(c.pixel_scale),
                "width_px": float(c.width_px),
                "opacity": float(c.opacity),
                "role": c.role,
                "canonical_subtype": c.canonical_subtype,
                "canonical_fit_mode": c.canonical_fit_mode,
                "metadata": c.metadata,
                "coaxial_family_id": int(c.ribbon.coaxial_family_id) if c.ribbon else -1,
                "supporting_views": list(c.supporting_views),
                "source_parent_ids": [int(x) for x in c.source_parent_ids],
                "confidence": float(c.confidence),
                "view_mode": c.ribbon.view_mode if c.ribbon is not None else "STATIC_FEATURE",
                "cole_category": c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE",
                "cole_grade": c.ribbon.cole_grade if c.ribbon is not None else "G2_STRUCTURAL_CREASE",
                "cole_salience": float(c.ribbon.cole_salience) if c.ribbon is not None else 0.74,
                "planar_dihedral_deg": round(float(c.ribbon.planar_dihedral_deg), 2) if c.ribbon is not None else 0.0,
                "photometric_stationarity": round(float(c.ribbon.photometric_stationarity), 4) if c.ribbon is not None else 1.0,
                "chroma_contrast": float(c.ribbon.chroma_contrast) if c.ribbon is not None else 0.0,
                "luma_contrast": float(c.ribbon.luma_contrast) if c.ribbon is not None else 0.0,
                "albedo_contrast": float(c.ribbon.albedo_contrast) if c.ribbon is not None else 0.0,
                "detail_subrole": c.ribbon.detail_subrole if c.ribbon is not None else "",
                "is_support_contact": bool(c.ribbon.is_support_contact) if c.ribbon is not None else False,
            }
            if c.ribbon is not None and c.ribbon.face_normal_pos is not None:
                entry["face_normal_pos"] = [round(float(x), 5) for x in c.ribbon.face_normal_pos]
            if c.ribbon is not None and c.ribbon.face_normal_neg is not None:
                entry["face_normal_neg"] = [round(float(x), 5) for x in c.ribbon.face_normal_neg]
            if c.primitive_type == "ARC_3D" and m == 3:
                ag = circular_arc_geometry_from_3pt(c.control_points[0], c.control_points[1], c.control_points[2])
                if not ag["is_collinear"]:
                    entry["arc_geometry"] = {
                        "center": [float(x) for x in ag["center"]],
                        "normal": [float(x) for x in ag["normal"]],
                        "radius": float(ag["radius"]),
                        "sweep_deg": round(math.degrees(ag["sweep_rad"]), 3),
                    }
            curves_doc.append(entry)

        nodes_doc = [
            {
                "node_id": int(nid),
                "position": [float(x) for x in self.nodes[nid].position],
                "degree": int(self.nodes[nid].degree),
                "kind": self.nodes[nid].kind,
                "incident": [[int(a), int(b)] for a, b in self.nodes[nid].incident],
            }
            for nid in sorted(self.nodes.keys())
        ]

        summary = self.summary_stats()
        json_path = out / "curve_network.json"
        doc = {
            "schema": "vec_spline3d_universal/v02",
            "scene": self.scene_name,
            "summary": summary,
            "stroke_calibration": self.stroke_calibration.to_dict() if self.stroke_calibration is not None else None,
            "carriers": [self.carriers[k].to_dict() for k in sorted(self.carriers.keys())],
            "coaxial_families": self.coaxial_families,
            "planar_patches": self.planar_patches,
            "metadata": self.metadata,
            "nodes": nodes_doc,
            "curves": curves_doc,
        }
        npz_path = out / "curve_controls.npz"
        _atomic_save_npz(
            npz_path,
            control_points=np.concatenate(all_ctrl, axis=0) if all_ctrl else np.zeros((0, 3)),
            control_normals=np.concatenate(all_ctrl_nrm, axis=0) if all_ctrl_nrm else np.zeros((0, 3)),
            knots=np.concatenate(all_knots, axis=0) if all_knots else np.zeros((0,)),
            ctrl_offsets=np.array(ctrl_offsets, dtype=np.int32),
            knot_offsets=np.array(knot_offsets, dtype=np.int32),
        )
        with _atomic_output(json_path) as tmp:
            tmp.write((json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        if not include_derived:
            return {"json": str(json_path), "controls_npz": str(npz_path)}

        obj_path = self.export_obj(out / "curves_wireframe.obj")
        ink_gs = self.to_line_gaussians(color_mode="ink")
        col_gs = self.to_line_gaussians(color_mode="primitive")
        sem_gs = self.to_line_gaussians(color_mode="edge_class")
        ink_path = out / "resampled_ink_gaussians.npz"
        col_path = out / "resampled_colored_gaussians.npz"
        sem_path = out / "resampled_semantic_gaussians.npz"
        _atomic_save_npz(ink_path, **ink_gs)
        _atomic_save_npz(col_path, **col_gs)
        _atomic_save_npz(sem_path, **sem_gs)

        return {
            "json": str(json_path),
            "controls_npz": str(npz_path),
            "obj": str(obj_path),
            "ink_gaussians_npz": str(ink_path),
            "colored_gaussians_npz": str(col_path),
            "semantic_gaussians_npz": str(sem_path),
        }
