"""Progressive Cole-2008 Level-by-Level 3D Curve Defragmentation & Parsimonious Parametric Vectorization.

Optimizes fragmented 3D curve segments progressively from L1 -> L5 toward clean, parsimonious
parametric curve primitives (`LINE_3D`, `ARC_3D`, single-span 4-point Cubic Bezier / sparse `CUBIC_BSPLINE_3D`):
  1. 3D Ribbon-Tube Medial Consolidation: Fuses parallel multi-track double-strokes AND shingled
     partially overlapping multi-view fragments into clean single-track medial polylines.
  2. Two-Stage Continuation Chaining: Local Hermite gap bridging + global co-linear / co-circular
     analytic carrier super-bridging across foreground occlusions (verified on RaDe-GS train fields).
  3. Hierarchical L1 Interior Speck Demotion: Isolates macroscopic L1 object silhouettes by demoting
     tiny unchained interior depth-jitter specks (< 6.5p) to L3 sculptural ridges instead of cluttering L1.
  4. Bilateral Corner-Preserving Fairing + Strict MDL Parametric Fitting:
     Total-Least-Squares `LINE_3D` (2 pts) -> Gauss-Newton Orthogonal `ARC_3D` (3 pts) ->
     Single-Span 4-pt Cubic Bezier (`num_ctrl=4`) -> Sparse `CUBIC_BSPLINE_3D`.

Strictly scene-agnostic (dimensionless thresholds in pixel scale `p`) and zero test-view leakage.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .cole_line_taxonomy import _build_planar_disk_surfel_field
from .multimodal_data import MultiModalSceneBundle
from .schema import (
    COLE_CATEGORIES,
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
    circular_arc_geometry_from_3pt,
    clamped_uniform_knots,
    fit_circular_arc_to_polyline,
    fit_clamped_bspline_to_polyline,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator


@dataclass(frozen=True)
class LevelConsolidationSpec:
    """Category-specific physical bundling, chaining & parametric vectorization parameters (in units of `p`)."""

    level_name: str
    categories: tuple[str, ...]
    tube_radius_p: float
    tube_angle_deg: float
    max_gap_p: float
    carrier_gap_p: float
    max_turn_deg: float
    max_chord_deg: float
    max_normal_deg: float
    fairing_sigma_p: float
    corner_split_deg: float
    line_p90_tol_p: float
    line_max_tol_p: float
    arc_p90_tol_p: float
    arc_max_tol_p: float
    bezier4_p90_tol_p: float
    spline_p90_tol_p: float
    spline_ctrl_spacing_p: float
    spline_max_ctrl: int
    spline_reg_smooth: float
    require_edge_gap_support: bool
    clamp_to_surface: bool


LEVEL_SPECS: tuple[LevelConsolidationSpec, ...] = (
    LevelConsolidationSpec(
        level_name="L1_silhouettes",
        categories=("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"),
        tube_radius_p=3.4,
        tube_angle_deg=25.0,
        max_gap_p=16.5,
        carrier_gap_p=26.0,
        max_turn_deg=42.0,
        max_chord_deg=34.0,
        max_normal_deg=72.0,
        fairing_sigma_p=1.65,
        corner_split_deg=36.0,
        line_p90_tol_p=1.50,
        line_max_tol_p=2.45,
        arc_p90_tol_p=1.78,
        arc_max_tol_p=2.85,
        bezier4_p90_tol_p=1.82,
        spline_p90_tol_p=1.55,
        spline_ctrl_spacing_p=16.0,
        spline_max_ctrl=10,
        spline_reg_smooth=2.4e-2,
        require_edge_gap_support=True,
        clamp_to_surface=False,
    ),
    LevelConsolidationSpec(
        level_name="L2_sharp_creases",
        categories=("SHARP_CREASE",),
        tube_radius_p=2.2,
        tube_angle_deg=17.0,
        max_gap_p=10.5,
        carrier_gap_p=16.5,
        max_turn_deg=18.0,
        max_chord_deg=15.0,
        max_normal_deg=38.0,
        fairing_sigma_p=1.05,
        corner_split_deg=19.0,
        line_p90_tol_p=1.12,
        line_max_tol_p=1.85,
        arc_p90_tol_p=1.25,
        arc_max_tol_p=2.05,
        bezier4_p90_tol_p=1.20,
        spline_p90_tol_p=1.05,
        spline_ctrl_spacing_p=11.0,
        spline_max_ctrl=12,
        spline_reg_smooth=1.2e-2,
        require_edge_gap_support=True,
        clamp_to_surface=False,
    ),
    LevelConsolidationSpec(
        level_name="L3_ridges_suggestive",
        categories=("RIDGE_VALLEY_SUGGESTIVE",),
        tube_radius_p=2.4,
        tube_angle_deg=22.0,
        max_gap_p=12.0,
        carrier_gap_p=16.0,
        max_turn_deg=30.0,
        max_chord_deg=25.0,
        max_normal_deg=36.0,
        fairing_sigma_p=1.25,
        corner_split_deg=32.0,
        line_p90_tol_p=1.20,
        line_max_tol_p=1.95,
        arc_p90_tol_p=1.42,
        arc_max_tol_p=2.25,
        bezier4_p90_tol_p=1.40,
        spline_p90_tol_p=1.18,
        spline_ctrl_spacing_p=12.0,
        spline_max_ctrl=12,
        spline_reg_smooth=1.8e-2,
        require_edge_gap_support=True,
        clamp_to_surface=True,
    ),
    LevelConsolidationSpec(
        level_name="L4_material_albedo",
        categories=("MATERIAL_ALBEDO_EDGE",),
        tube_radius_p=1.8,
        tube_angle_deg=16.0,
        max_gap_p=7.0,
        carrier_gap_p=10.5,
        max_turn_deg=20.0,
        max_chord_deg=16.0,
        max_normal_deg=22.0,
        fairing_sigma_p=0.85,
        corner_split_deg=21.0,
        line_p90_tol_p=0.98,
        line_max_tol_p=1.60,
        arc_p90_tol_p=1.08,
        arc_max_tol_p=1.75,
        bezier4_p90_tol_p=1.05,
        spline_p90_tol_p=0.90,
        spline_ctrl_spacing_p=9.0,
        spline_max_ctrl=12,
        spline_reg_smooth=9.0e-3,
        require_edge_gap_support=True,
        clamp_to_surface=True,
    ),
    LevelConsolidationSpec(
        level_name="L5_shading_detail",
        categories=("SHADING_DETAIL_LINE",),
        tube_radius_p=1.6,
        tube_angle_deg=18.0,
        max_gap_p=4.2,
        carrier_gap_p=0.0,
        max_turn_deg=18.0,
        max_chord_deg=15.0,
        max_normal_deg=25.0,
        fairing_sigma_p=0.70,
        corner_split_deg=22.0,
        line_p90_tol_p=0.90,
        line_max_tol_p=1.50,
        arc_p90_tol_p=1.00,
        arc_max_tol_p=1.65,
        bezier4_p90_tol_p=0.95,
        spline_p90_tol_p=0.85,
        spline_ctrl_spacing_p=8.0,
        spline_max_ctrl=10,
        spline_reg_smooth=1.0e-2,
        require_edge_gap_support=True,
        clamp_to_surface=False,
    ),
)


def _resample_polyline_uniform(pts: np.ndarray, step: float, min_pts: int = 6, max_pts: int = 96) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample 3D polyline uniformly by arc length and compute unit tangents `(pts_u, tang_u, total_len)`."""
    if len(pts) < 2:
        p2 = np.repeat(pts[:1], 2, axis=0)
        return p2, np.tile([[1.0, 0.0, 0.0]], (2, 1)), 0.0
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-8])
    pts_c = pts[keep]
    if len(pts_c) < 2:
        p2 = np.vstack([pts[0], pts[-1]])
        dv = p2[1] - p2[0]
        ln = float(np.linalg.norm(dv))
        tu = dv / ln if ln > 1e-9 else np.array([1.0, 0.0, 0.0])
        return p2, np.tile(tu[None, :], (2, 1)), ln

    s_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts_c, axis=0), axis=1))])
    tot = float(s_cum[-1])
    if tot < 1e-8:
        return pts_c[:2], np.tile([[1.0, 0.0, 0.0]], (2, 1)), 0.0

    n_u = max(min_pts, min(max_pts, int(math.ceil(tot / max(step, 1e-6))) + 1))
    s_grid = np.linspace(0.0, tot, n_u, dtype=np.float64)
    pts_u = np.column_stack([np.interp(s_grid, s_cum, pts_c[:, d]) for d in range(3)])

    tang = np.zeros_like(pts_u)
    tang[1:-1] = pts_u[2:] - pts_u[:-2]
    tang[0] = pts_u[min(2, n_u - 1)] - pts_u[0]
    tang[-1] = pts_u[-1] - pts_u[max(0, n_u - 3)]
    tn = np.linalg.norm(tang, axis=1, keepdims=True)
    tang_u = np.where(tn > 1e-9, tang / np.maximum(tn, 1e-9), np.array([[1.0, 0.0, 0.0]]))
    return pts_u, tang_u, tot


def _bilateral_corner_preserving_fairing(pts: np.ndarray, p_scale: float, sigma_p: float) -> np.ndarray:
    """Smooth multi-view pixel staircasing along arc length while keeping endpoints & sharp corners crisp."""
    if len(pts) < 5 or sigma_p <= 0.15:
        return pts
    seg_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(seg_d)])
    tot = float(s_cum[-1])
    sig_s = sigma_p * p_scale
    if tot < 2.2 * sig_s:
        return pts

    # Estimate chord-smoothed local tangents over ~2p window so sharp corners block cross-corner blurring
    win_t = max(1.8 * p_scale, sig_s)
    left = np.searchsorted(s_cum, s_cum - win_t, side="left")
    right = np.minimum(len(pts) - 1, np.searchsorted(s_cum, s_cum + win_t, side="right"))
    tangent = pts[right] - pts[left]
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = np.where(norm > 1e-9, tangent / np.maximum(norm, 1e-9), [1., 0., 0.])

    # Gather just the arc-length neighborhood of each sample. Bound temporary
    # storage even when a projected path contains many tightly clustered points.
    lo = np.searchsorted(s_cum, s_cum - 2.6 * sig_s)
    hi = np.searchsorted(s_cum, s_cum + 2.6 * sig_s, side="right")
    width = int(np.max(hi - lo))
    batch = max(1, 32768 // width)
    out = pts.copy()
    for start in range(1, len(pts) - 1, batch):
        rows = np.arange(start, min(start + batch, len(pts) - 1))
        neighbors = lo[rows, None] + np.arange(np.max(hi[rows] - lo[rows]))
        valid = neighbors < hi[rows, None]
        neighbors = np.minimum(neighbors, len(pts) - 1)
        ds = (s_cum[neighbors] - s_cum[rows, None]) / sig_s
        cos_t = np.einsum("ijk,ik->ij", tangent[neighbors], tangent[rows])
        weights = valid * np.exp(-.5 * ds**2 - np.maximum(0., 1. - cos_t) / .14)
        smoothed = np.einsum("ij,ijk->ik", weights, pts[neighbors]) / weights.sum(axis=1, keepdims=True)
        edge_dist = np.minimum(s_cum[rows], tot - s_cum[rows])
        blend = np.minimum(1., edge_dist / max(1.8 * p_scale, 1e-6))[:, None]
        out[rows] = (1. - blend) * pts[rows] + blend * smoothed
    return out


def _hermite_bridge(p0: np.ndarray, t0_into_gap: np.ndarray, p1: np.ndarray, t1_along_chain: np.ndarray, n_pts: int) -> np.ndarray:
    """Evaluate cubic Hermite bridge from p0 to p1 with tangents pointing from p0 -> p1."""
    d = float(np.linalg.norm(p1 - p0))
    s = np.linspace(0.0, 1.0, max(2, n_pts), dtype=np.float64)[:, None]
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    m0 = (0.80 * d) * t0_into_gap
    m1 = (0.80 * d) * t1_along_chain
    return h00 * p0[None, :] + h10 * m0[None, :] + h01 * p1[None, :] + h11 * m1[None, :]


def _polyline_to_curve_errors(pts: np.ndarray, prim: ParametricCurvePrimitive) -> tuple[float, float, float]:
    """Return `(p90_err, p95_err, max_err)` from polyline `pts` to `prim`."""
    n_eval = max(40, min(192, len(pts) * 3))
    _, c_pts, _, _ = prim.evaluate(num_samples=n_eval)
    if len(c_pts) == 2:
        ab = c_pts[1] - c_pts[0]
        l2 = float(np.dot(ab, ab))
        if l2 < 1e-18:
            dists = np.linalg.norm(pts - c_pts[0][None, :], axis=1)
        else:
            t = np.clip(((pts - c_pts[0][None, :]) @ ab) / l2, 0.0, 1.0)
            proj = c_pts[0][None, :] + t[:, None] * ab[None, :]
            dists = np.linalg.norm(pts - proj, axis=1)
    else:
        tr = cKDTree(c_pts)
        dists, _ = tr.query(pts, k=1)
    return float(np.percentile(dists, 90.0)), float(np.percentile(dists, 95.0)), float(np.max(dists))


def _safe_pca_3d(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
        return s_vals, vt
    except np.linalg.LinAlgError:
        evals, evecs = np.linalg.eigh(centered.T @ centered)
        order = np.argsort(evals)[::-1]
        return np.sqrt(np.maximum(evals[order], 0.0)), evecs[:, order].T


def fit_tls_line_3d(pts: np.ndarray, pin_start: bool = False, pin_end: bool = False) -> tuple[np.ndarray, float, float]:
    """Fit 3D Total-Least-Squares (PCA) line segment `(ctrl_2x3, p90_err, max_err)`."""
    if len(pts) <= 2 or not np.all(np.isfinite(pts)):
        p_a = np.nan_to_num(pts[0], nan=0.0)
        p_b = np.nan_to_num(pts[-1], nan=0.0)
        return np.vstack([p_a, p_b]), 0.0, 0.0
    mu = pts.mean(axis=0)
    centered = pts - mu[None, :]
    _, vt = _safe_pca_3d(centered)
    d = vt[0]
    if float(np.dot(pts[-1] - pts[0], d)) < 0.0:
        d = -d
    s = centered @ d
    p0 = pts[0].copy() if pin_start else (mu + float(s[0]) * d)
    p1 = pts[-1].copy() if pin_end else (mu + float(s[-1]) * d)
    # Guard against inverted tiny projections
    if float(np.linalg.norm(p1 - p0)) < 1e-8:
        p0, p1 = mu + float(np.min(s)) * d, mu + float(np.max(s)) * d

    ab = p1 - p0
    l2 = max(float(np.dot(ab, ab)), 1e-18)
    t = np.clip(((pts - p0[None, :]) @ ab) / l2, 0.0, 1.0)
    dists = np.linalg.norm(pts - (p0[None, :] + t[:, None] * ab[None, :]), axis=1)
    return np.vstack([p0, p1]), float(np.percentile(dists, 90.0)), float(np.max(dists))


def fit_orthogonal_circular_arc_3d(
    pts: np.ndarray,
    pin_start: bool = False,
    pin_end: bool = False,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Fit exact 3D circular arc `(P0, Pmid, P1)` via SVD plane + damped Gauss-Newton orthogonal circle fit."""
    if len(pts) < 4 or not np.all(np.isfinite(pts)):
        ctrl_f, err_f, meta_f = fit_circular_arc_to_polyline(pts, pin_endpoints=True)
        return ctrl_f, err_f, err_f, meta_f

    mu = pts.mean(axis=0)
    centered = pts - mu[None, :]
    s_vals, vt = _safe_pca_3d(centered)
    if len(s_vals) < 2 or s_vals[1] < 1e-7:
        return np.zeros((3, 3)), 1e9, 1e9, {"valid": False}

    e1, e2 = vt[0], vt[1]
    u = centered @ e1
    v = centered @ e2
    scale = max(float(np.sqrt(np.mean(u * u + v * v))), 1e-7)
    un, vn = u / scale, v / scale
    zn = un * un + vn * vn

    # Algebraic Kasa seed in normalized 2D coordinates
    A = np.column_stack([un, vn, np.ones_like(un)])
    rhs = zn
    sol, _, rank, _ = np.linalg.lstsq(A, rhs, rcond=1e-8)
    if rank < 2:
        return np.zeros((3, 3)), 1e9, 1e9, {"valid": False}
    cu = 0.5 * float(sol[0])
    cv_c = 0.5 * float(sol[1])
    r_sq = cu * cu + cv_c * cv_c + float(sol[2])
    if r_sq <= 1e-8 or r_sq > 1e6:
        return np.zeros((3, 3)), 1e9, 1e9, {"valid": False}
    rad = math.sqrt(r_sq)

    # 4 damped Gauss-Newton steps minimizing exact geometric radial distance sqrt((u-cu)^2+(v-cv)^2) - R
    for _ in range(4):
        du = un - cu
        dv = vn - cv_c
        ri = np.sqrt(du * du + dv * dv + 1e-16)
        res = ri - rad
        J = np.column_stack([-du / ri, -dv / ri, -np.ones_like(ri)])
        H = J.T @ J + 1e-3 * np.eye(3)
        g = J.T @ res
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if float(np.linalg.norm(step)) > 5.0:
            step *= 5.0 / float(np.linalg.norm(step))
        cu_n, cv_n, rad_n = cu + float(step[0]), cv_c + float(step[1]), rad + float(step[2])
        if rad_n <= 1e-4 or rad_n > 500.0:
            break
        cu, cv_c, rad = cu_n, cv_n, rad_n
        if float(np.linalg.norm(step)) < 1e-5:
            break

    cu_w, cv_w, rad_w = cu * scale, cv_c * scale, rad * scale
    ang = np.unwrap(np.arctan2(v - cv_w, u - cu_w))
    sweep = float(ang[-1] - ang[0])
    abs_sweep = abs(sweep)
    if abs_sweep < math.radians(9.0) or abs_sweep > math.radians(352.0):
        return np.zeros((3, 3)), 1e9, 1e9, {"valid": False}

    # Reject folded / non-monotonic angular progressions
    d_ang = np.diff(ang) * (1.0 if sweep >= 0.0 else -1.0)
    if float(np.min(d_ang)) < -math.radians(18.0):
        return np.zeros((3, 3)), 1e9, 1e9, {"valid": False}

    th0 = float(ang[0])
    th1 = float(ang[-1])
    thm = 0.5 * (th0 + th1)
    center_3d = mu + cu_w * e1 + cv_w * e2

    def pt_at(th: float) -> np.ndarray:
        return center_3d + rad_w * (math.cos(th) * e1 + math.sin(th) * e2)

    p0 = pts[0].copy() if pin_start else pt_at(th0)
    p1 = pts[-1].copy() if pin_end else pt_at(th1)
    pm = pt_at(thm)
    if pin_start or pin_end:
        ctrl_p, _, meta_p = fit_circular_arc_to_polyline(pts, pin_endpoints=True)
        if meta_p.get("valid"):
            p0, pm, p1 = ctrl_p[0], ctrl_p[1], ctrl_p[2]

    ctrl = np.vstack([p0, pm, p1])
    cand = ParametricCurvePrimitive(
        curve_id=0,
        primitive_type="ARC_3D",
        control_points=ctrl,
        knots=clamped_uniform_knots(3, 2),
        degree=2,
    )
    p90_e, _, max_e = _polyline_to_curve_errors(pts, cand)
    return ctrl, p90_e, max_e, {
        "valid": True,
        "center": center_3d,
        "radius": rad_w,
        "sweep_rad": abs_sweep,
    }


def _split_polyline_at_sharp_corners(pts: np.ndarray, p_scale: float, corner_deg: float) -> tuple[list[np.ndarray], list[tuple[bool, bool]]]:
    """Split a 3D polyline at genuine C0 sharp corners; return `(sub_polys, [(pin_start, pin_end), ...])`."""
    if len(pts) < 5:
        return [pts], [(False, False)]
    seg_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s_cum = np.concatenate([[0.0], np.cumsum(seg_d)])
    total_l = float(s_cum[-1])
    win = max(2.4 * p_scale, 0.04 * min(total_l, 28.0 * p_scale))
    if total_l < 2.5 * win:
        return [pts], [(False, False)]

    cos_thr = math.cos(math.radians(corner_deg))
    cand_splits: list[tuple[int, float]] = []
    for i in range(2, len(pts) - 2):
        if s_cum[i] < win or (total_l - s_cum[i]) < win:
            continue
        i_prev = int(np.searchsorted(s_cum, s_cum[i] - win, side="left"))
        i_next = min(len(pts) - 1, int(np.searchsorted(s_cum, s_cum[i] + win, side="right")))
        v_in = pts[i] - pts[i_prev]
        v_out = pts[i_next] - pts[i]
        li, lo = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
        if li > 1e-9 and lo > 1e-9:
            c_ang = float(np.dot(v_in / li, v_out / lo))
            if c_ang < cos_thr:
                cand_splits.append((i, c_ang))

    if not cand_splits:
        return [pts], [(False, False)]

    chosen: list[int] = []
    for idx_v, _ in sorted(cand_splits, key=lambda x: x[1]):
        if all(abs(s_cum[idx_v] - s_cum[c_idx]) >= 3.2 * p_scale for c_idx in chosen):
            chosen.append(idx_v)
    chosen.sort()

    sub_polys: list[np.ndarray] = []
    pins: list[tuple[bool, bool]] = []
    prev = 0
    for sp in chosen:
        if sp - prev >= 2:
            sub_polys.append(pts[prev : sp + 1].copy())
            pins.append((prev > 0, True))
            prev = sp
    if len(pts) - prev >= 2:
        sub_polys.append(pts[prev:].copy())
        pins.append((prev > 0, False))
    if not sub_polys:
        return [pts], [(False, False)]
    return sub_polys, pins


def fit_parsimonious_macro_primitive(
    pts: np.ndarray,
    curve_id: int,
    p_loc: float,
    width_px: float,
    opacity: float,
    role: str,
    supporting_views: list[str],
    template_ribbon: RibbonGeometry,
    spec: LevelConsolidationSpec,
    surfel_tree: cKDTree | None = None,
    surfel_normals: np.ndarray | None = None,
    pin_start: bool = False,
    pin_end: bool = False,
) -> ParametricCurvePrimitive:
    """Fit simplest 3D CAD/Vector primitive (`TLS LINE_3D` -> `Orthogonal ARC_3D` -> `4-pt Bezier` -> `Sparse B-Spline`)."""
    if len(pts) > 2:
        keep_m = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-7])
        if int(keep_m.sum()) >= 2:
            pts = pts[keep_m]

    arc_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())

    # 1) Analytic 2-point LINE_3D via Total Least Squares (6 DOF)
    ctrl_line, p90_l, max_l = fit_tls_line_3d(pts, pin_start=pin_start, pin_end=pin_end)
    ptype = "LINE_3D"
    ctrl = ctrl_line
    knots = clamped_uniform_knots(2, 1)
    deg = 1

    if len(pts) >= 3 and (p90_l > spec.line_p90_tol_p * p_loc or max_l > spec.line_max_tol_p * p_loc):
        fitted = False
        # 2) Analytic 3-point Circular ARC_3D via SVD Plane + Orthogonal Gauss-Newton Circle Fit (7 DOF)
        ctrl_a, p90_a, max_a, meta_a = fit_orthogonal_circular_arc_3d(pts, pin_start=pin_start, pin_end=pin_end)
        if meta_a.get("valid"):
            rad_a = float(meta_a["radius"])
            sw_a = float(meta_a["sweep_rad"])
            sag_a = rad_a * (1.0 - math.cos(0.5 * min(sw_a, math.pi)))
            if (
                sag_a >= 1.05 * p_loc
                and math.radians(10.0) <= sw_a <= math.radians(350.0)
                and 2.2 * p_loc <= rad_a <= 360.0 * p_loc
                and p90_a <= spec.arc_p90_tol_p * p_loc
                and max_a <= spec.arc_max_tol_p * p_loc
            ):
                ptype, ctrl, knots, deg = "ARC_3D", ctrl_a, clamped_uniform_knots(3, 2), 2
                fitted = True

        # 3) Single-Span 4-Control-Point Cubic Bezier FIRST, then sparse B-spline only if multi-inflection!
        if not fitted:
            m_cap = max(
                4,
                min(
                    len(pts),
                    min(spec.spline_max_ctrl, int(math.ceil(arc_len / max(spec.spline_ctrl_spacing_p * p_loc, 1e-6))) + 3),
                ),
            )
            if len(pts) < 4:
                c_sp, k_sp, d_sp, _ = fit_clamped_bspline_to_polyline(pts, num_ctrl=len(pts), reg_smooth=spec.spline_reg_smooth)
                ctrl, knots, deg = c_sp, k_sp, d_sp
                ptype = "CUBIC_BSPLINE_3D" if d_sp >= 2 else "LINE_3D"
            else:
                # Always test single-span 4-pt Cubic Bezier first!
                c4, k4, d4, _ = fit_clamped_bspline_to_polyline(pts, num_ctrl=4, reg_smooth=spec.spline_reg_smooth)
                cand4 = ParametricCurvePrimitive(
                    curve_id=curve_id,
                    primitive_type="CUBIC_BSPLINE_3D",
                    control_points=c4,
                    knots=k4,
                    degree=d4,
                    pixel_scale=p_loc,
                )
                p90_4, _, max_4 = _polyline_to_curve_errors(pts, cand4)
                if p90_4 <= spec.bezier4_p90_tol_p * p_loc and max_4 <= 1.65 * spec.bezier4_p90_tol_p * p_loc:
                    ctrl, knots, deg, ptype = c4, k4, d4, "CUBIC_BSPLINE_3D"
                else:
                    best_sp = (c4, k4, d4)
                    for m_try in range(5, m_cap + 1):
                        c_sp, k_sp, d_sp, _ = fit_clamped_bspline_to_polyline(
                            pts, num_ctrl=m_try, reg_smooth=spec.spline_reg_smooth
                        )
                        cand_sp = ParametricCurvePrimitive(
                            curve_id=curve_id,
                            primitive_type="CUBIC_BSPLINE_3D",
                            control_points=c_sp,
                            knots=k_sp,
                            degree=d_sp,
                            pixel_scale=p_loc,
                        )
                        p90_s, _, max_s = _polyline_to_curve_errors(pts, cand_sp)
                        best_sp = (c_sp, k_sp, d_sp)
                        if p90_s <= spec.spline_p90_tol_p * p_loc and max_s <= 1.65 * spec.spline_p90_tol_p * p_loc:
                            break
                    ctrl, knots, deg = best_sp
                    ptype = "CUBIC_BSPLINE_3D" if deg >= 2 else "LINE_3D"

    m_ctrl = len(ctrl)
    if surfel_tree is not None and surfel_normals is not None and len(surfel_normals) > 0:
        _, idx_n = surfel_tree.query(ctrl, k=1)
        c_nrms = surfel_normals[idx_n].copy()
        for k_i in range(1, m_ctrl):
            if float(np.dot(c_nrms[k_i], c_nrms[k_i - 1])) < -0.2:
                c_nrms[k_i] *= -1.0
    else:
        mean_n = template_ribbon.control_normals.mean(axis=0)
        ln = float(np.linalg.norm(mean_n))
        u_n = mean_n / ln if ln > 1e-8 else np.array([0.0, 0.0, 1.0])
        c_nrms = np.tile(u_n[None, :], (m_ctrl, 1))

    new_rib = copy.deepcopy(template_ribbon)
    new_rib.control_normals = c_nrms

    return ParametricCurvePrimitive(
        curve_id=curve_id,
        primitive_type=ptype,
        control_points=ctrl,
        knots=knots,
        degree=deg,
        pixel_scale=p_loc,
        width_px=width_px,
        opacity=opacity,
        role=role,
        supporting_views=supporting_views,
        confidence=1.0,
        ribbon=new_rib,
    )


@dataclass
class _RibbonBundleTrack:
    """Mutable medial polyline bundle accumulating parallel twins and shingled multi-view overlaps."""

    pts: np.ndarray
    tang: np.ndarray
    weights: np.ndarray
    arc_len: float
    mean_nrm: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    members: list[ParametricCurvePrimitive]
    tree: cKDTree


def _consolidate_ribbon_tubes(
    curves: list[ParametricCurvePrimitive],
    spec: LevelConsolidationSpec,
    p_med: float,
) -> tuple[list[_RibbonBundleTrack], int, int]:
    """Fuse parallel multi-track double-strokes AND shingled partial overlaps into clean single-track medial ribbons."""
    if not curves:
        return [], 0, 0

    step_s = 0.75 * p_med
    sorted_in = sorted(curves, key=lambda c: c.arc_length(), reverse=True)
    r_tube = spec.tube_radius_p * p_med
    cos_par = math.cos(math.radians(spec.tube_angle_deg))
    cos_nrm = math.cos(math.radians(spec.max_normal_deg))

    tracks: list[_RibbonBundleTrack] = []
    absorbed_parallel = 0
    spliced_shingles = 0

    for c in sorted_in:
        n_s = max(6, min(64, int(math.ceil(c.arc_length() / max(step_s, 1e-5))) + 2))
        _, raw_pts, _, _, n_u = c.evaluate_darboux_frame(num_samples=n_s)
        pts_b, tang_b, len_b = _resample_polyline_uniform(raw_pts, step=step_s)
        mn = n_u.mean(axis=0)
        ml = float(np.linalg.norm(mn))
        nrm_b = mn / ml if ml > 1e-9 else np.array([0.0, 0.0, 1.0])
        w_b = float(max(1, len(c.supporting_views)))

        merged = False
        pad_box = r_tube + 1.1 * p_med
        b_min = pts_b.min(axis=0)
        b_max = pts_b.max(axis=0)
        if tracks and len_b > 1e-6:
            mid_b = pts_b[len(pts_b) // 2]
            for trk in tracks:
                # O(1) AABB reject eliminates >99% of non-overlapping tracks before KD-tree queries
                if (
                    b_max[0] < trk.bbox_min[0] or b_min[0] > trk.bbox_max[0]
                    or b_max[1] < trk.bbox_min[1] or b_min[1] > trk.bbox_max[1]
                    or b_max[2] < trk.bbox_min[2] or b_min[2] > trk.bbox_max[2]
                ):
                    continue
                if abs(float(np.dot(trk.mean_nrm, nrm_b))) < cos_nrm:
                    continue
                d_probe, _ = trk.tree.query([pts_b[0], mid_b, pts_b[-1]], k=1)
                if float(np.min(d_probe)) > pad_box:
                    continue

                dists, idx_a = trk.tree.query(pts_b, k=1)
                t_a = trk.tang[idx_a]
                dots = np.sum(tang_b * t_a, axis=1)
                diff_v = pts_b - trk.pts[idx_a]
                along_v = np.sum(diff_v * t_a, axis=1, keepdims=True) * t_a
                lat_d = np.linalg.norm(diff_v - along_v, axis=1)

                co_mask = (dists <= r_tube + 0.85 * p_med) & (lat_d <= r_tube) & (np.abs(dots) >= cos_par)
                co_frac = float(np.mean(co_mask))

                # Case A: Redundant parallel twin (>= 68% inside active ribbon tube!)
                if co_frac >= 0.68:
                    # Pull matched active samples gently toward weighted medial consensus (clamped <= 1.0p)
                    valid_j = np.flatnonzero(co_mask)
                    for j in valid_j:
                        ka = int(idx_a[j])
                        alpha = (0.30 * w_b) / (trk.weights[ka] + 0.30 * w_b)
                        shift = alpha * (pts_b[j] - trk.pts[ka])
                        sn = float(np.linalg.norm(shift))
                        if sn > 1.0 * p_med:
                            shift *= (1.0 * p_med) / sn
                        trk.pts[ka] += shift
                        trk.weights[ka] += 0.30 * w_b
                    trk.members.append(c)
                    trk.bbox_min = trk.pts.min(axis=0) - pad_box
                    trk.bbox_max = trk.pts.max(axis=0) + pad_box
                    trk.tree = cKDTree(trk.pts)
                    absorbed_parallel += 1
                    merged = True
                    break

                # Case B: Shingled partial overlap extending cleanly past an open end of `trk`!
                co_len = float(np.sum(co_mask)) * (len_b / max(1, len(pts_b) - 1))
                if spec.level_name != "L5_shading_detail" and co_len >= min(1.8 * p_med, 0.40 * len_b) and int(np.sum(co_mask)) >= 3:
                    # Orient `pts_b` consistently with `trk` in the overlap zone
                    med_dot = float(np.median(dots[co_mask]))
                    if med_dot < 0.0:
                        pts_bo = pts_b[::-1].copy()
                        tang_bo = -tang_b[::-1].copy()
                        co_m = co_mask[::-1]
                        idx_ao = idx_a[::-1]
                    else:
                        pts_bo, tang_bo, co_m, idx_ao = pts_b, tang_b, co_mask, idx_a

                    na = len(trk.pts)
                    nb = len(pts_bo)
                    co_js = np.flatnonzero(co_m)
                    j_first, j_last = int(co_js[0]), int(co_js[-1])
                    ka_first, ka_last = int(idx_ao[j_first]), int(idx_ao[j_last])

                    # Subcase B1: `pts_bo` overlaps the TAIL of `trk` (`ka_last >= na - 4`) and extends forward!
                    if (
                        j_first <= 2
                        and j_last < nb - 2
                        and ka_last >= na - 4
                        and ka_first < ka_last
                        and float(np.dot(pts_bo[-1] - trk.pts[-1], trk.tang[-1])) > 1.2 * p_med
                    ):
                        ov_a = trk.pts[ka_first:]
                        ov_b = pts_bo[: j_last + 1]
                        m_ov = max(len(ov_a), len(ov_b))
                        s_u = np.linspace(0.0, 1.0, m_ov)
                        qa = np.column_stack([np.interp(s_u, np.linspace(0.0, 1.0, len(ov_a)), ov_a[:, d]) for d in range(3)])
                        qb = np.column_stack([np.interp(s_u, np.linspace(0.0, 1.0, len(ov_b)), ov_b[:, d]) for d in range(3)])
                        blended = (1.0 - s_u[:, None]) * qa + s_u[:, None] * qb
                        new_raw = np.vstack([trk.pts[:ka_first], blended, pts_bo[j_last + 1 :]])
                        trk.pts, trk.tang, trk.arc_len = _resample_polyline_uniform(new_raw, step=step_s, max_pts=128)
                        trk.weights = np.full(len(trk.pts), float(np.mean(trk.weights)) + 0.5 * w_b, dtype=np.float64)
                        trk.bbox_min = trk.pts.min(axis=0) - pad_box
                        trk.bbox_max = trk.pts.max(axis=0) + pad_box
                        trk.members.append(c)
                        trk.tree = cKDTree(trk.pts)
                        spliced_shingles += 1
                        merged = True
                        break

                    # Subcase B2: `pts_bo` enters from BEFORE the HEAD of `trk` (`ka_first <= 3`) and overlaps head!
                    if (
                        j_last >= nb - 3
                        and j_first > 1
                        and ka_first <= 3
                        and ka_first < ka_last
                        and float(np.dot(trk.pts[0] - pts_bo[0], trk.tang[0])) > 1.2 * p_med
                    ):
                        ov_b = pts_bo[j_first:]
                        ov_a = trk.pts[: ka_last + 1]
                        m_ov = max(len(ov_a), len(ov_b))
                        s_u = np.linspace(0.0, 1.0, m_ov)
                        qb = np.column_stack([np.interp(s_u, np.linspace(0.0, 1.0, len(ov_b)), ov_b[:, d]) for d in range(3)])
                        qa = np.column_stack([np.interp(s_u, np.linspace(0.0, 1.0, len(ov_a)), ov_a[:, d]) for d in range(3)])
                        blended = (1.0 - s_u[:, None]) * qb + s_u[:, None] * qa
                        new_raw = np.vstack([pts_bo[:j_first], blended, trk.pts[ka_last + 1 :]])
                        trk.pts, trk.tang, trk.arc_len = _resample_polyline_uniform(new_raw, step=step_s, max_pts=128)
                        trk.weights = np.full(len(trk.pts), float(np.mean(trk.weights)) + 0.5 * w_b, dtype=np.float64)
                        trk.bbox_min = trk.pts.min(axis=0) - pad_box
                        trk.bbox_max = trk.pts.max(axis=0) + pad_box
                        trk.members.append(c)
                        trk.tree = cKDTree(trk.pts)
                        spliced_shingles += 1
                        merged = True
                        break

        if not merged:
            tracks.append(
                _RibbonBundleTrack(
                    pts=pts_b,
                    tang=tang_b,
                    weights=np.full(len(pts_b), w_b, dtype=np.float64),
                    arc_len=len_b,
                    mean_nrm=nrm_b,
                    bbox_min=b_min - pad_box,
                    bbox_max=b_max + pad_box,
                    members=[c],
                    tree=cKDTree(pts_b),
                )
            )

    return tracks, absorbed_parallel, spliced_shingles


def _chain_ordered_polylines(
    polys: list[np.ndarray],
    mean_nrms: list[np.ndarray],
    member_lists: list[list[ParametricCurvePrimitive]],
    spec: LevelConsolidationSpec,
    p_med: float,
    evaluator: GPUViewFieldEvaluator,
    surfel_tree: cKDTree | None,
    surfel_pts: np.ndarray | None,
    surfel_normals: np.ndarray | None,
    enable_global_carrier_bridge: bool = False,
) -> tuple[list[tuple[np.ndarray, list[ParametricCurvePrimitive]]], int]:
    """Chain polylines via Hermite continuation OR global co-linear / co-circular carrier super-bridging."""
    n_w = len(polys)
    if n_w <= 1:
        return [(polys[i], member_lists[i]) for i in range(n_w)], 0

    ep_pos = np.zeros((2 * n_w, 3), dtype=np.float64)
    ep_out_t = np.zeros((2 * n_w, 3), dtype=np.float64)
    poly_lens = np.zeros(n_w, dtype=np.float64)

    for i, pts in enumerate(polys):
        ep_pos[2 * i] = pts[0]
        ep_pos[2 * i + 1] = pts[-1]
        seg_l = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        poly_lens[i] = seg_l
        k_step = min(len(pts) - 1, max(1, int(round(2.5 * len(pts) * p_med / max(seg_l, p_med)))))
        v0 = pts[0] - pts[k_step]
        v1 = pts[-1] - pts[-1 - k_step]
        l0, l1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
        ep_out_t[2 * i] = v0 / l0 if l0 > 1e-9 else np.array([-1.0, 0.0, 0.0])
        ep_out_t[2 * i + 1] = v1 / l1 if l1 > 1e-9 else np.array([1.0, 0.0, 0.0])

    max_r = (spec.carrier_gap_p if enable_global_carrier_bridge else spec.max_gap_p) * p_med
    if max_r <= 0.0:
        return [(polys[i], member_lists[i]) for i in range(n_w)], 0

    ep_tree = cKDTree(ep_pos)
    pairs = ep_tree.query_pairs(r=max_r)
    cos_turn_min = math.cos(math.radians(spec.max_turn_deg))
    cos_chord_min = math.cos(math.radians(spec.max_chord_deg))
    cos_nrm_min = math.cos(math.radians(spec.max_normal_deg))

    cand_links: list[tuple[float, int, int, np.ndarray, bool]] = []
    gap_pts_batches: list[np.ndarray] = []
    gap_tang_batches: list[np.ndarray] = []
    gap_meta: list[tuple[float, int, int, np.ndarray, float, bool]] = []
    S_gap = 7

    for ea, eb in pairs:
        ca, cb = ea // 2, eb // 2
        if ca == cb:
            continue
        if abs(float(np.dot(mean_nrms[ca], mean_nrms[cb]))) < cos_nrm_min:
            continue

        pa, pb = ep_pos[ea], ep_pos[eb]
        ta_out, tb_out = ep_out_t[ea], ep_out_t[eb]
        d_vec = pb - pa
        gap = float(np.linalg.norm(d_vec))
        gap_p = gap / p_med
        u_chord = d_vec / max(gap, 1e-9)

        bridge: np.ndarray | None = None
        score = 1e9
        is_carrier = False

        if not enable_global_carrier_bridge:
            cos_turn = float(np.dot(ta_out, -tb_out))
            if cos_turn < cos_turn_min:
                continue
            if gap_p > 1.35:
                if float(np.dot(ta_out, u_chord)) < cos_chord_min or float(np.dot(tb_out, -u_chord)) < cos_chord_min:
                    continue
            bridge = _hermite_bridge(pa, ta_out, pb, -tb_out, n_pts=S_gap)
            score = gap_p + 3.2 * (1.0 - cos_turn)
        else:
            # Global Co-Linear OR Co-Circular Carrier Super-Bridging across foreground occlusions!
            if poly_lens[ca] < 3.4 * p_med or poly_lens[cb] < 3.4 * p_med:
                continue
            if float(np.dot(ta_out, u_chord)) < 0.75 or float(np.dot(tb_out, -u_chord)) < 0.75:
                continue

            # Orient `pts_a` so it exits at `ea` and `pts_b` so it enters at `eb`
            pts_a = polys[ca][::-1] if (ea % 2 == 0) else polys[ca]
            pts_b = polys[cb] if (eb % 2 == 0) else polys[cb][::-1]
            joint = np.vstack([pts_a, pts_b])

            # 1) Joint 3D TLS Co-Linear Carrier Test
            _, p90_jl, max_jl = fit_tls_line_3d(joint)
            if p90_jl <= spec.line_p90_tol_p * p_med and max_jl <= spec.line_max_tol_p * p_med:
                # Ensure strictly monotonic 1D intervals (zero foldback)
                sa = (pts_a - pts_a[0][None, :]) @ u_chord
                sb = (pts_b - pts_a[0][None, :]) @ u_chord
                if float(np.max(sa)) <= float(np.min(sb)) + 0.8 * p_med:
                    s_br = np.linspace(0.0, 1.0, S_gap)[:, None]
                    bridge = (1.0 - s_br) * pa[None, :] + s_br * pb[None, :]
                    score = 0.65 * gap_p + 2.0 * (p90_jl / p_med)
                    is_carrier = True

            # 2) Joint 3D Orthogonal Co-Circular Carrier Test (`L1` & `L3` curved rims/skulls/ribs)
            if bridge is None and spec.level_name in ("L1_silhouettes", "L3_ridges_suggestive") and gap_p <= 22.0:
                ctrl_ja, p90_ja, max_ja, meta_ja = fit_orthogonal_circular_arc_3d(joint)
                if (
                    meta_ja.get("valid")
                    and 5.5 * p_med <= float(meta_ja["radius"]) <= 280.0 * p_med
                    and p90_ja <= 0.92 * spec.arc_p90_tol_p * p_med
                    and max_ja <= 0.95 * spec.arc_max_tol_p * p_med
                ):
                    bridge = _hermite_bridge(pa, ta_out, pb, -tb_out, n_pts=S_gap)
                    score = 0.80 * gap_p + 2.5 * (p90_ja / p_med)
                    is_carrier = True

        if bridge is None:
            continue

        if spec.clamp_to_surface and surfel_tree is not None and surfel_pts is not None and surfel_normals is not None and gap_p > 1.5:
            d_sf, idx_sf = surfel_tree.query(bridge[1:-1], k=1)
            if float(np.max(d_sf)) > 3.8 * p_med:
                continue
            sf_p = surfel_pts[idx_sf]
            sf_n = surfel_normals[idx_sf]
            off = np.sum((bridge[1:-1] - sf_p) * sf_n, axis=1, keepdims=True)
            bridge[1:-1] = bridge[1:-1] - np.clip(off, -1.8 * p_med, 1.8 * p_med) * sf_n

        if gap_p <= 1.45:
            cand_links.append((score, ea, eb, bridge, is_carrier))
        else:
            b_tng = np.tile(u_chord[None, :], (S_gap, 1))
            gap_pts_batches.append(bridge)
            gap_tang_batches.append(b_tng)
            gap_meta.append((score, ea, eb, bridge, gap_p, is_carrier))

    if gap_pts_batches:
        pts_g = np.concatenate(gap_pts_batches, axis=0)
        tng_g = np.concatenate(gap_tang_batches, axis=0)
        q_g = evaluator.query_points(pts_g, pixel_scale=p_med, tangents_world=tng_g)
        max_fsv = max(1, int(0.10 * evaluator.num_depth_views))

        for idx_g, (score, ea, eb, bridge, gap_p, is_carrier) in enumerate(gap_meta):
            sl = slice(idx_g * S_gap + 1, (idx_g + 1) * S_gap - 1)
            if float(q_g["hull_viol_rate"][sl].max()) > 0.075:
                continue
            if int(q_g["free_space_viol"][sl].max()) > max_fsv:
                continue
            if spec.require_edge_gap_support:
                if spec.level_name == "L1_silhouettes":
                    sup_ok = (
                        float(np.median(q_g["tang_edge_support_cnt"][sl])) >= 1.0
                        or float(np.median(q_g["edge_support_cnt"][sl])) >= 1.5
                        or float(np.median(q_g["depth_jump_mean"][sl])) >= 0.007
                        or (is_carrier and float(q_g["hull_viol_rate"][sl].max()) <= 0.04 and float(np.median(q_g["edge_cost_mean"][sl])) <= 4.2)
                    )
                elif spec.level_name == "L3_ridges_suggestive" and spec.clamp_to_surface:
                    sup_ok = (
                        float(np.median(q_g["tang_edge_support_cnt"][sl])) >= 1.0
                        or (gap_p <= 9.5 and float(np.median(q_g["edge_cost_mean"][sl])) <= 3.8)
                    )
                else:
                    min_sup = 1.5 if gap_p <= 4.5 else (1.5 if is_carrier else 2.0)
                    sup_ok = float(np.median(q_g["tang_edge_support_cnt"][sl])) >= min_sup
                if not sup_ok:
                    continue
            cand_links.append((score, ea, eb, bridge, is_carrier))

    cand_links.sort(key=lambda x: x[0])
    ep_partner: dict[int, tuple[int, np.ndarray, bool]] = {}
    carrier_bridges_used = 0
    for _, ea, eb, bridge, is_carrier in cand_links:
        if ea in ep_partner or eb in ep_partner:
            continue
        ep_partner[ea] = (eb, bridge, is_carrier)
        ep_partner[eb] = (ea, bridge[::-1].copy(), is_carrier)
        if is_carrier:
            carrier_bridges_used += 1

    visited = np.zeros(n_w, dtype=bool)
    ordered_chains: list[tuple[np.ndarray, list[ParametricCurvePrimitive]]] = []

    def walk_from(start_c: int, start_end: int) -> tuple[np.ndarray, list[ParametricCurvePrimitive]]:
        visited[start_c] = True
        pts_acc = [polys[start_c].copy() if start_end == 0 else polys[start_c][::-1].copy()]
        members = list(member_lists[start_c])
        cur_exit = 2 * start_c + (1 - start_end)

        while cur_exit in ep_partner:
            nxt_ep, br_pts, _ = ep_partner[cur_exit]
            nxt_c, nxt_enter = nxt_ep // 2, nxt_ep % 2
            if visited[nxt_c]:
                break
            visited[nxt_c] = True
            if float(np.linalg.norm(br_pts[-1] - br_pts[0])) > 0.6 * p_med and len(br_pts) > 2:
                pts_acc.append(br_pts[1:-1])
            nxt_poly = polys[nxt_c].copy() if nxt_enter == 0 else polys[nxt_c][::-1].copy()
            pts_acc[-1][-1] = 0.5 * (pts_acc[-1][-1] + nxt_poly[0])
            pts_acc.append(nxt_poly[1:])
            members.extend(member_lists[nxt_c])
            cur_exit = 2 * nxt_c + (1 - nxt_enter)

        return np.concatenate(pts_acc, axis=0), members

    for ci in range(n_w):
        if visited[ci]:
            continue
        open0 = (2 * ci) not in ep_partner
        open1 = (2 * ci + 1) not in ep_partner
        if open0 or open1:
            ordered_chains.append(walk_from(ci, 0 if open0 else 1))

    for ci in range(n_w):
        if not visited[ci]:
            ordered_chains.append(walk_from(ci, 0))

    return ordered_chains, carrier_bridges_used


def _consolidate_single_level(
    curves_in: list[ParametricCurvePrimitive],
    spec: LevelConsolidationSpec,
    p_med: float,
    evaluator: GPUViewFieldEvaluator,
    surfel_tree: cKDTree | None,
    surfel_pts: np.ndarray | None,
    surfel_normals: np.ndarray | None,
    next_cid_start: int,
) -> tuple[list[ParametricCurvePrimitive], list[ParametricCurvePrimitive], int, dict[str, Any]]:
    """Bundle parallel/shingled ribbons, chain continuations, demote L1 chaff, and fit parsimonious CAD primitives."""
    n_before = len(curves_in)
    if n_before == 0:
        return [], [], next_cid_start, {"before_curves": 0, "after_curves": 0, "reduction_pct": 0.0}

    # Step 1: 3D Ribbon-Tube Medial Consolidation (eliminates parallel double-strokes & splices shingled overlaps)
    tracks, absorbed_parallel, spliced_shingles = _consolidate_ribbon_tubes(curves_in, spec=spec, p_med=p_med)

    polys_1 = [trk.pts for trk in tracks]
    nrms_1 = [trk.mean_nrm for trk in tracks]
    members_1 = [trk.members for trk in tracks]

    # Step 2A: Local Hermite continuation chaining
    chains_a, _ = _chain_ordered_polylines(
        polys=polys_1,
        mean_nrms=nrms_1,
        member_lists=members_1,
        spec=spec,
        p_med=p_med,
        evaluator=evaluator,
        surfel_tree=surfel_tree,
        surfel_pts=surfel_pts,
        surfel_normals=surfel_normals,
        enable_global_carrier_bridge=False,
    )

    # Step 2B: Global Co-Linear & Co-Circular Carrier Super-Bridging across foreground occlusions!
    carrier_bridges = 0
    if spec.carrier_gap_p > spec.max_gap_p and len(chains_a) >= 2:
        polys_2: list[np.ndarray] = []
        nrms_2: list[np.ndarray] = []
        members_2: list[list[ParametricCurvePrimitive]] = []
        for ch_pts, ch_mem in chains_a:
            p_u, _, _ = _resample_polyline_uniform(ch_pts, step=0.80 * p_med, max_pts=140)
            polys_2.append(p_u)
            m_n = np.mean([m.ribbon.control_normals.mean(axis=0) for m in ch_mem if m.ribbon is not None], axis=0)
            ln = float(np.linalg.norm(m_n))
            nrms_2.append(m_n / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0]))
            members_2.append(ch_mem)

        ordered_chains, carrier_bridges = _chain_ordered_polylines(
            polys=polys_2,
            mean_nrms=nrms_2,
            member_lists=members_2,
            spec=spec,
            p_med=p_med,
            evaluator=evaluator,
            surfel_tree=surfel_tree,
            surfel_pts=surfel_pts,
            surfel_normals=surfel_normals,
            enable_global_carrier_bridge=True,
        )
    else:
        ordered_chains = chains_a

    # Step 2C: Second-pass parallel cleanup in case newly bridged macro-contours now enclose leftover short parallel ticks
    if spec.level_name in ("L1_silhouettes", "L2_sharp_creases") and len(ordered_chains) >= 2:
        ordered_chains.sort(key=lambda it: float(np.linalg.norm(np.diff(it[0], axis=0), axis=1).sum()), reverse=True)
        kept_chains: list[tuple[np.ndarray, list[ParametricCurvePrimitive]]] = []
        kept_trees: list[tuple[cKDTree, np.ndarray, np.ndarray]] = []
        r_clean = 0.90 * spec.tube_radius_p * p_med
        cos_clean = math.cos(math.radians(spec.tube_angle_deg))
        for ch_pts, ch_mem in ordered_chains:
            p_u, t_u, _ = _resample_polyline_uniform(ch_pts, step=0.85 * p_med, max_pts=140)
            is_dup = False
            for k_tr, k_pts, k_tng in kept_trees:
                d_k, idx_k = k_tr.query(p_u, k=1)
                if float(np.mean((d_k <= r_clean) & (np.abs(np.sum(t_u * k_tng[idx_k], axis=1)) >= cos_clean))) >= 0.72:
                    is_dup = True
                    absorbed_parallel += 1
                    break
            if not is_dup:
                kept_chains.append((p_u, ch_mem))
                kept_trees.append((cKDTree(p_u), p_u, t_u))
        ordered_chains = kept_chains

    # Step 3: L1 isolated interior speck demotion + bilateral fairing + corner-preserving MDL parametric fitting
    out_curves: list[ParametricCurvePrimitive] = []
    demoted_to_l3: list[ParametricCurvePrimitive] = []
    next_cid = next_cid_start
    pruned_tiny = 0

    for full_pts, members in ordered_chains:
        total_len_p = float(np.linalg.norm(np.diff(full_pts, axis=0), axis=1).sum()) / p_med

        has_ext = any(m.ribbon is not None and m.ribbon.cole_category == "EXTERIOR_SILHOUETTE" for m in members)
        if spec.level_name == "L1_silhouettes" and (total_len_p < 6.2 or (not has_ext and len(members) == 1 and total_len_p < 9.5)):
            q_chk = evaluator.query_points(full_pts, pixel_scale=p_med)
            med_sup = float(np.median(q_chk["tang_edge_support_cnt"]))
            med_dj = float(np.median(q_chk["depth_jump_mean"]))
            is_strong_ext = has_ext and med_sup >= 4.0
            if total_len_p < 3.0 and med_sup < 3.0:
                pruned_tiny += 1
                continue
            if not is_strong_ext and med_dj < 0.042:
                # Demote short interior occlusion-jitter ticks from L1 to L3 sculptural ridges so L1 stays pure macro-contour!
                for m in members:
                    mc = copy.deepcopy(m)
                    if mc.ribbon is not None:
                        mc.ribbon.cole_category = "RIDGE_VALLEY_SUGGESTIVE"
                        mc.ribbon.cole_salience = min(float(mc.ribbon.cole_salience), 0.58)
                    demoted_to_l3.append(mc)
                continue
        elif spec.level_name == "L5_shading_detail" and len(members) == 1 and total_len_p < 3.0:
            q_chk = evaluator.query_points(full_pts, pixel_scale=p_med)
            if float(np.median(q_chk["tang_edge_support_cnt"])) < 3.0:
                pruned_tiny += 1
                continue

        m_lens = np.array([max(m.arc_length(), 1e-6) for m in members], dtype=np.float64)
        dom_member = members[int(np.argmax(m_lens))]
        assert dom_member.ribbon is not None
        p_loc = float(np.average([m.pixel_scale for m in members], weights=m_lens))
        w_px = float(np.average([m.width_px for m in members], weights=m_lens))
        opac = float(np.average([m.opacity for m in members], weights=m_lens))
        sup_views = sorted({vw for m in members for vw in m.supporting_views})

        faired_pts = _bilateral_corner_preserving_fairing(full_pts, p_scale=p_loc, sigma_p=spec.fairing_sigma_p)
        sub_polys, sub_pins = _split_polyline_at_sharp_corners(faired_pts, p_scale=p_loc, corner_deg=spec.corner_split_deg)

        for sp_pts, (pin_s, pin_e) in zip(sub_polys, sub_pins):
            if len(sp_pts) < 2 or float(np.linalg.norm(np.diff(sp_pts, axis=0), axis=1).sum()) < 1.3 * p_loc:
                continue
            prim = fit_parsimonious_macro_primitive(
                pts=sp_pts,
                curve_id=next_cid,
                p_loc=p_loc,
                width_px=w_px,
                opacity=opac,
                role=dom_member.role,
                supporting_views=sup_views,
                template_ribbon=dom_member.ribbon,
                spec=spec,
                surfel_tree=surfel_tree,
                surfel_normals=surfel_normals,
                pin_start=pin_s,
                pin_end=pin_e,
            )
            out_curves.append(prim)
            next_cid += 1

    before_lens = np.array([c.arc_length() / p_med for c in curves_in], dtype=np.float64)
    after_lens = np.array([c.arc_length() / p_med for c in out_curves], dtype=np.float64) if out_curves else np.zeros(1)
    ctrl_counts = [len(c.control_points) for c in out_curves]
    prim_counts = {
        pt: sum(1 for c in out_curves if c.primitive_type == pt)
        for pt in ("LINE_3D", "ARC_3D", "CUBIC_BSPLINE_3D")
    }
    single_span_bezier = sum(1 for c in out_curves if c.primitive_type == "CUBIC_BSPLINE_3D" and len(c.control_points) == 4)

    stats = {
        "level": spec.level_name,
        "categories": list(spec.categories),
        "before_curves": n_before,
        "after_curves": len(out_curves),
        "reduction_pct": round(100.0 * (1.0 - len(out_curves) / max(1, n_before)), 2),
        "absorbed_parallel_duplicates": absorbed_parallel,
        "spliced_shingled_overlaps": spliced_shingles,
        "carrier_super_bridges": carrier_bridges,
        "demoted_to_l3": len(demoted_to_l3),
        "pruned_isolated_crumbs": pruned_tiny,
        "before_median_len_p": round(float(np.median(before_lens)), 2),
        "after_median_len_p": round(float(np.median(after_lens)), 2),
        "after_p90_len_p": round(float(np.percentile(after_lens, 90.0)), 2),
        "mean_ctrl_pts_per_curve": round(float(np.mean(ctrl_counts)), 2) if ctrl_counts else 0.0,
        "single_span_bezier_4pt": single_span_bezier,
        "primitive_breakdown": prim_counts,
    }
    return out_curves, demoted_to_l3, next_cid, stats


def _snap_open_endpoints_to_higher_levels(
    lower_curves: list[ParametricCurvePrimitive],
    higher_curves: list[ParametricCurvePrimitive],
    p_med: float,
    max_snap_p: float = 2.8,
) -> int:
    """Snap open endpoints of `lower_curves` onto nearby `higher_curves` frames along tangent direction."""
    if not lower_curves or not higher_curves:
        return 0
    anchor_pts = np.concatenate([c.evaluate(num_samples=20)[1] for c in higher_curves], axis=0)
    if len(anchor_pts) == 0:
        return 0
    anc_tree = cKDTree(anchor_pts)
    low_eps = np.vstack([[c.control_points[0], c.control_points[-1]] for c in lower_curves])
    low_ep_tree = cKDTree(low_eps)

    snapped = 0
    cos_28 = math.cos(math.radians(28.0))
    for i, c in enumerate(lower_curves):
        for end_side in (0, 1):
            ep_idx = 2 * i + end_side
            nbs_same = low_ep_tree.query_ball_point(low_eps[ep_idx], r=0.5 * p_med)
            if any((nb // 2) != i for nb in nbs_same):
                continue
            p_ep = c.control_points[0] if end_side == 0 else c.control_points[-1]
            p_in = c.control_points[1] if end_side == 0 else c.control_points[-2]
            t_out = p_ep - p_in
            lt = float(np.linalg.norm(t_out))
            if lt < 1e-9:
                continue
            t_out /= lt

            dist, idx_a = anc_tree.query(p_ep, k=1, distance_upper_bound=max_snap_p * p_med)
            if not np.isfinite(dist) or idx_a >= len(anchor_pts):
                continue
            target = anchor_pts[idx_a]
            step_v = target - p_ep
            sd = float(np.linalg.norm(step_v))
            if sd < 0.15 * p_med:
                continue
            if sd <= 0.9 * p_med or float(np.dot(step_v / sd, t_out)) >= cos_28:
                if end_side == 0:
                    c.control_points[0] = target.copy()
                else:
                    c.control_points[-1] = target.copy()
                snapped += 1
    return snapped


def _rebuild_topology_from_consolidated_curves(
    scene_name: str,
    all_curves: list[ParametricCurvePrimitive],
    p_med: float,
) -> CurveNetwork3D:
    """Cluster curve endpoints within `0.85p` into explicit shared `JunctionNode`s and build `GeometricCarrierSpec`s."""
    net = CurveNetwork3D(scene_name=scene_name)
    if not all_curves:
        return net

    eps = np.vstack([[c.control_points[0], c.control_points[-1]] for c in all_curves])
    tr = cKDTree(eps)
    n_ep = len(eps)
    parent = list(range(n_ep))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in tr.query_pairs(r=0.85 * p_med):
        if a // 2 == b // 2:
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    clusters: dict[int, list[int]] = {}
    for ei in range(n_ep):
        clusters.setdefault(find(ei), []).append(ei)

    ep_to_nid: dict[int, int] = {}
    for nid, members in enumerate(clusters.values()):
        pos = eps[members].mean(axis=0)
        deg = len(members)
        kind = "OPEN" if deg == 1 else ("JUNCTION" if deg >= 3 else "CORNER")
        net.nodes[nid] = JunctionNode(node_id=nid, position=pos, kind=kind)
        for ei in members:
            ep_to_nid[ei] = nid

    for idx_c, c in enumerate(all_curves):
        nid0 = ep_to_nid[2 * idx_c]
        nid1 = ep_to_nid[2 * idx_c + 1]
        c.start_node_id = nid0
        c.end_node_id = nid1
        c.control_points[0] = net.nodes[nid0].position.copy()
        c.control_points[-1] = net.nodes[nid1].position.copy()
        c.carrier_id = c.curve_id

        if c.primitive_type == "LINE_3D":
            dv = c.control_points[-1] - c.control_points[0]
            ln = float(np.linalg.norm(dv))
            axis = dv / ln if ln > 1e-9 else np.array([1.0, 0.0, 0.0])
            car = GeometricCarrierSpec(
                carrier_id=c.carrier_id,
                carrier_type="LINE_3D",
                origin=c.control_points[0].copy(),
                axis_or_normal=axis,
                member_curve_ids=[c.curve_id],
            )
        elif c.primitive_type == "ARC_3D" and len(c.control_points) == 3:
            ag = circular_arc_geometry_from_3pt(c.control_points[0], c.control_points[1], c.control_points[2])
            car = GeometricCarrierSpec(
                carrier_id=c.carrier_id,
                carrier_type="ARC_3D",
                origin=ag["center"].copy(),
                axis_or_normal=ag["normal"].copy(),
                radius=float(ag["radius"]),
                member_curve_ids=[c.curve_id],
            )
        else:
            dv = c.control_points[-1] - c.control_points[0]
            ln = float(np.linalg.norm(dv))
            axis = dv / ln if ln > 1e-9 else np.array([1.0, 0.0, 0.0])
            car = GeometricCarrierSpec(
                carrier_id=c.carrier_id,
                carrier_type="CUBIC_BSPLINE_3D",
                origin=c.control_points[0].copy(),
                axis_or_normal=axis,
                member_curve_ids=[c.curve_id],
            )
        net.curves[c.curve_id] = c
        net.carriers[c.carrier_id] = car

    net.rebuild_node_incidence()
    net.sync_endpoints_from_nodes()
    return net


def consolidate_network_by_cole_levels(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Progressively optimize L1 -> L2 -> L3 -> L4 -> L5 curve layers toward parsimonious parametric primitives."""
    if not net.curves:
        return net, {"before_total_curves": 0, "after_total_curves": 0}

    p_med = max(float(bundle.median_pixel_scale), 1e-6)
    cam_centers = (
        np.stack([vw.cam_center for vw in bundle.train_views], axis=0)
        if bundle.train_views
        else np.zeros((0, 3), dtype=np.float64)
    )
    ply_str = str(bundle.surface_ply_path) if bundle.surface_ply_path is not None else None
    surfel_tree, surfel_pts, surfel_normals, _ = _build_planar_disk_surfel_field(ply_str, cam_centers)

    by_cat: dict[str, list[ParametricCurvePrimitive]] = {k: [] for k in COLE_CATEGORIES}
    for cid in sorted(net.curves.keys()):
        c = copy.deepcopy(net.curves[cid])
        cat = c.ribbon.cole_category if c.ribbon is not None else "SHARP_CREASE"
        by_cat.setdefault(cat, []).append(c)

    accumulated_curves: list[ParametricCurvePrimitive] = []
    level_reports: dict[str, Any] = {}
    next_cid = 0
    total_snaps = 0

    for spec in LEVEL_SPECS:
        lvl_input = [c for cat in spec.categories for c in by_cat.get(cat, [])]
        lvl_out, demoted_l3, next_cid, lvl_st = _consolidate_single_level(
            curves_in=lvl_input,
            spec=spec,
            p_med=p_med,
            evaluator=evaluator,
            surfel_tree=surfel_tree,
            surfel_pts=surfel_pts,
            surfel_normals=surfel_normals,
            next_cid_start=next_cid,
        )
        if demoted_l3:
            by_cat.setdefault("RIDGE_VALLEY_SUGGESTIVE", []).extend(demoted_l3)

        if accumulated_curves and spec.level_name in ("L2_sharp_creases", "L3_ridges_suggestive", "L4_material_albedo"):
            snap_r = 2.8 if spec.level_name != "L4_material_albedo" else 3.2
            n_snapped = _snap_open_endpoints_to_higher_levels(lvl_out, accumulated_curves, p_med=p_med, max_snap_p=snap_r)
            lvl_st["snapped_to_higher_levels"] = n_snapped
            total_snaps += n_snapped

        accumulated_curves.extend(lvl_out)
        level_reports[spec.level_name] = lvl_st

    out_net = _rebuild_topology_from_consolidated_curves(net.scene_name, accumulated_curves, p_med=p_med)
    out_net.stroke_calibration = net.stroke_calibration
    out_net.metadata = copy.deepcopy(net.metadata)

    before_tot = len(net.curves)
    after_tot = len(out_net.curves)
    before_lens = np.array([c.arc_length() / p_med for c in net.curves.values()], dtype=np.float64)
    after_lens = (
        np.array([c.arc_length() / p_med for c in out_net.curves.values()], dtype=np.float64)
        if after_tot
        else np.zeros(1)
    )
    all_ctrl = [len(c.control_points) for c in out_net.curves.values()]

    summary = {
        "before_total_curves": before_tot,
        "after_total_curves": after_tot,
        "total_curve_reduction_pct": round(100.0 * (1.0 - after_tot / max(1, before_tot)), 2),
        "before_median_len_p": round(float(np.median(before_lens)), 2),
        "after_median_len_p": round(float(np.median(after_lens)), 2),
        "before_p90_len_p": round(float(np.percentile(before_lens, 90.0)), 2),
        "after_p90_len_p": round(float(np.percentile(after_lens, 90.0)), 2),
        "after_mean_ctrl_pts_per_curve": round(float(np.mean(all_ctrl)), 2) if all_ctrl else 0.0,
        "hierarchical_cross_level_snaps": total_snaps,
        "levels": level_reports,
    }
    out_net.metadata["progressive_consolidation"] = summary
    return out_net, summary
