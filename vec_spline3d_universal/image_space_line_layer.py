"""View-dependent lines from frozen rendered geometry and SH radiance."""
from __future__ import annotations

import importlib.util
import hashlib
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from inspect import getattr_static
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum_filter, minimum_filter, percentile_filter
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .canonical_contract import is_certified_structural_anchor
from .c2l50_boundary import _parallel_profile_fitter
from .g2_wireframe_optimizer import promote_and_regularize_architectural_g2_frames
from .horizon_decoupling import SurfaceCoupledHorizonRenderer
from .image_space_selection import (
    SELECTION_MODES, SEGMENT_MODES, SpanOrigin, StrokePath as _StrokePath, select_line_spans,
)
from .multimodal_data import MultiModalView, trace_2d_skeleton_chains
from .progressive_level_consolidator import _bilateral_corner_preserving_fairing
from .radegs_backend import RaDeGeometryBuffer
from .schema import COLE_GRADES, CurveNetwork3D, resolve_safe_path


G1_G2_BACKBONE_GRADES: frozenset[str] = frozenset(COLE_GRADES[:2])
G1_G2_BACKBONE_CATEGORIES: frozenset[str] = frozenset(
    {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR", "SHARP_CREASE"}
)


def _grade(curve):
    if curve.ribbon is not None:
        return curve.ribbon.cole_grade
    role = curve.role.upper()
    if role in {"PRIMARY", "PRIMARY_CONTOUR"}:
        return COLE_GRADES[0]
    if role in {"STRUCTURAL", "STRUCTURAL_CREASE"}:
        return COLE_GRADES[1]
    return role


def prune_network_to_g1_g2_backbone(
    net: CurveNetwork3D, *, promote_architectural_frames: bool = True, p_med: float | None = None,
    h12_field_mode: bool = False,
) -> tuple[CurveNetwork3D, dict[str, Any]]:
    """Rescue supported facade edges before pruning an independent network."""
    pruned = deepcopy(net)
    rescue = (promote_and_regularize_architectural_g2_frames(pruned, p_med)
              if not h12_field_mode and promote_architectural_frames and len(pruned.curves) >= 64 else None)
    kept = {k: c for k, c in pruned.curves.items()
            if _grade(c) in G1_G2_BACKBONE_GRADES or is_certified_structural_anchor(c)
            or (h12_field_mode and _grade(c) in COLE_GRADES[2:4]
                and c.primitive_type == "CUBIC_BSPLINE_3D" and c.metadata.get("h12_persistent_detail") is True)}
    counts = Counter(_grade(c) for c in kept.values())
    removed = Counter(_grade(c) for k, c in pruned.curves.items() if k not in kept)
    pruned.curves = kept
    pruned.rebuild_node_incidence()
    dropped = len(net.curves) - len(kept)
    stats = dict(before_curves=len(net.curves), after_g1_g2_curves=len(kept),
                 kept_g1_curves=counts[COLE_GRADES[0]], kept_g2_curves=counts[COLE_GRADES[1]],
                 dropped_g3_curves=removed[COLE_GRADES[2]], dropped_g4_curves=removed[COLE_GRADES[3]],
                 dropped_g5_curves=removed[COLE_GRADES[4]], dropped_total_curves=dropped,
                 dropped_total_pct=100.0 * dropped / max(len(net.curves), 1))
    if rescue is not None:
        stats["architectural_g2_rescue"] = rescue
    pruned.metadata["g1_g2_backbone_pruning"] = stats.copy()
    return pruned, stats


@dataclass
class ImageSpaceLineConfig:
    fg_core_max_dist_p: float = 28.0
    mutual_excl_radius_px: float = 2.6
    mutual_excl_rel_dz: float = 0.038
    enable_depth_geom: bool = True
    enable_flow_appearance: bool = True
    enable_specular_accent: bool = True
    depth_jump_strong: float = 0.022
    depth_jump_weak: float = 0.012
    normal_fold_strong_deg: float = 21.0
    normal_fold_weak_deg: float = 11.5
    lab_grad_strong: float = 0.102
    lab_grad_weak: float = 0.048
    min_chain_pixels: int = 8
    etf_iterations: int = 2
    depth_split_rel_dz: float = 0.028
    snap_3d_radius_px: float = 5.5
    snap_3d_rel_dz: float = 0.038
    enable_bidirectional_snap: bool = True
    temporal_blend: float = .45
    temporal_sticky_ratio: float = .76
    fold_photo_corrob_min: float = .082
    fold_uncorrob_min_deg: float = 34.0
    enable_clutter_indication: bool = True
    enable_macro_backbone_mode: bool = True
    enable_soft_c2l50_detail: bool = True
    c2l_code_dir: str = ""
    soft_detail_eval_thresh: float = 0.24
    enable_backbone_dedup_purify: bool = True
    selection_mode: str = "h7"
    promote_architectural_frames: bool = True
    h11_detail_mode: bool = False
    soft_detail_gain: float = 1.
    multimodal_detail: bool = True
    h12_field_mode: bool = False
    disable_chord_straightening: bool = False

    @classmethod
    def h12(cls):
        return cls(selection_mode="verified", promote_architectural_frames=False, h11_detail_mode=True,
                   multimodal_detail=True, h12_field_mode=True, disable_chord_straightening=True,
                   enable_macro_backbone_mode=False, enable_bidirectional_snap=False,
                   mutual_excl_radius_px=1., mutual_excl_rel_dz=.018)

    @classmethod
    def h11(cls):
        return cls(selection_mode="verified", promote_architectural_frames=False, h11_detail_mode=True)

    def __post_init__(self):
        if self.selection_mode not in SELECTION_MODES:
            raise ValueError(f"Unknown line selection mode {self.selection_mode!r}")


@dataclass
class TemporalImageSpaceState:
    prev_view: SimpleNamespace | None = None
    prev_depth: np.ndarray | None = None
    prev_raw_cliff: np.ndarray | None = None
    prev_raw_fold: np.ndarray | None = None
    prev_raw_energy: np.ndarray | None = None
    prev_stroke_prior: np.ndarray | None = None
    prev_view_g1_weights: dict[int, float] = field(default_factory=dict)
    prev_3d_alpha: dict[int, float] = field(default_factory=dict)
    prev_tracked: list[tuple[ImageSpaceStroke2D, int, int]] = field(default_factory=list)
    prev_dyn_horizons: list[tuple[Any, np.ndarray, int, int]] = field(default_factory=list)
    prev_3d_initialized: bool = False
    prev_soft_ink: np.ndarray | None = None


@dataclass
class ImageSpaceStroke2D:
    stroke_id: int
    layer: str
    cole_category: str
    uv: np.ndarray
    depth: np.ndarray
    pts_3d: np.ndarray
    normals_3d: np.ndarray
    darker_rgb: np.ndarray
    salience: float
    phase_seed: float
    snapped_3d_endpoints: tuple[bool, bool] = (False, False)
    origin: SpanOrigin | None = None
    geometry_support: np.ndarray | None = None


@dataclass
class ImageSpaceLineLayerResult:
    strokes: list[ImageSpaceStroke2D]
    fg_core_mask: np.ndarray
    backbone_cov_mask: np.ndarray
    backbone_depth_buf: np.ndarray
    stats: dict[str, Any]
    soft_detail_ink: np.ndarray | None = None
    soft_detail_depth: np.ndarray | None = None
    soft_detail_dark_rgb: np.ndarray | None = None
    h11_detail_mode: bool = False
    soft_detail_geometry: np.ndarray | None = None
    tangent_xy: np.ndarray | None = None
    detail_confidence: np.ndarray | None = None
    detail_kind: dict[str, np.ndarray] | None = None
    specular_gain: np.ndarray | None = None
    surfel_channels: dict[str, np.ndarray] | None = None
    surface_sign: np.ndarray | None = None


@lru_cache(maxsize=8)
def _get_c2l50_boundary(c2l_code_dir: str):
    """Load the configured detector without changing the process module search path."""
    if c2l_code_dir == "":
        from . import c2l50_boundary
        return c2l50_boundary
    try:
        source = resolve_safe_path(resolve_safe_path(c2l_code_dir) / "boundary.py")
        if not source.is_file():
            return None
        spec = importlib.util.spec_from_file_location("_surface_c2l50_boundary", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # This private module instance leaves other users of boundary untouched.
        if callable(getattr(module, "fit_profiles", None)) and "profile_radius" in getattr(module, "DEFAULT", {}):
            module.fit_profiles = _parallel_profile_fitter(module.fit_profiles)
        if callable(getattr(module, "analyze", None)) and callable(getattr(module, "ink", None)):
            return module
    except (ImportError, OSError, ValueError, SyntaxError):
        pass
    return None


# The detector and vector tracers operate on independent, read-only buffers.
_DETAIL_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c2l50")


def _surface_ink(boundary, rgb, u, v):
    return _surface_profiles(boundary, rgb, u, v)[:2]


def _surface_profiles(boundary, rgb, u, v):
    fields = boundary.analyze(rgb, dict(scales=[1.4, 2.8, 5.6]))
    coherence = np.clip(fields.get("coherence", 1.), 0., 1.)
    gate = .35 + .65 * np.clip((coherence - .18) / .42, 0., 1.)
    response = np.maximum(fields["structural"], .48 * fields["detail"] * gate)
    ink = np.clip(1. - boundary.ink(response, gain=1., sigma=.45)[..., 0], 0., 1.).astype(np.float32)
    dx, dy = np.moveaxis(1.6 * fields["normal"], -1, 0)
    plus, minus = _sample(rgb, u + dx, v + dy), _sample(rgb, u - dx, v - dy)
    luma = np.array([.2126, .7152, .0722], np.float32)
    return ink, np.where(((plus - minus) @ luma < 0)[..., None], plus, minus), fields["normal"]


def _backbone_samples(polylines, shape, for_welding=False):
    """Clip segments before allocating samples, retaining subpixel depth interpolation."""
    h, w = shape
    for uv, depth in polylines:
        uv, depth = np.asarray(uv, dtype=float), np.asarray(depth, dtype=float)
        if not len(uv):
            continue
        if for_welding:
            inside = (np.isfinite(uv).all(axis=1) & np.isfinite(depth) & (depth > 0)
                      & ((uv >= 0) & (uv <= [w - 1, h - 1])).all(axis=1))
            yield uv[inside], depth[inside]
        a, b = (uv[:-1], uv[1:]) if len(uv) > 1 else (uv, uv)
        za, zb = (depth[:-1], depth[1:]) if len(uv) > 1 else (depth, depth)
        yield from _sample_segments(a, b, za, zb, shape, for_welding)


def _sample_segments(a, b, za, zb, shape, for_welding=False):
    h, w = shape
    delta = b - a
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    valid = np.isfinite(a + b).all(axis=1) & np.isfinite(za + zb) & (np.minimum(za, zb) > 0)
    for axis, limit in enumerate((w, h)):
        start, step = a[:, axis], delta[:, axis]
        moving = step != 0
        denom = np.where(moving, step, 1.)
        lower, upper = (0., limit - 1.) if for_welding else (-0.499999, limit - 0.500001)
        t0, t1 = (lower - start) / denom, (upper - start) / denom
        lo = np.where(moving, np.maximum(lo, np.minimum(t0, t1)), lo)
        hi = np.where(moving, np.minimum(hi, np.maximum(t0, t1)), hi)
        valid &= moving | ((start >= lower) & (start <= upper))
    seg = np.flatnonzero(valid & (lo <= hi))
    span = hi[seg] - lo[seg]
    if for_welding:
        length = span * np.linalg.norm(delta[seg], axis=1)
        long = length > 2.
        seg, span = seg[long], span[long]
        steps = np.ceil(length[long] / 1.5).astype(int)
    else:
        steps = np.ceil(span * np.abs(delta[seg]).max(axis=1)).astype(int)
    count = steps + 1
    index = np.repeat(seg, count)
    offset = np.arange(len(index)) - np.repeat(np.cumsum(count) - count, count)
    t = lo[index] + offset * np.repeat(span / np.maximum(steps, 1), count)
    screen_uv = a[index] + t[:, None] * delta[index]
    if for_welding:
        # Reciprocal depth interpolates linearly along a perspective-projected segment.
        yield screen_uv, 1. / ((1. - t) / za[index] + t / zb[index])
    else:
        yield screen_uv, za[index] + t * (zb[index] - za[index])


def _raster_depth(polylines, shape):
    buf = np.full(shape, np.inf, np.float32)
    # Clip all spans in one batch. Never connect the end of a polyline
    # to the next start. A lone visible vertex owns one degenerate segment.
    lines = [(uv, z) for uv, z in polylines if len(uv)]
    if lines:
        sizes = np.array([len(uv) for uv, _ in lines])
        points = np.concatenate([uv for uv, _ in lines]).astype(float, copy=False)
        depths = np.concatenate([z for _, z in lines]).astype(float, copy=False)
        ends = sizes.cumsum()-1
        start = np.ones(len(points), bool)
        start[ends[sizes > 1]] = False
        left = np.flatnonzero(start)
        right = np.arange(len(points))+1
        right[ends] = ends
        right = right[left]
        for uv, depth in _sample_segments(points[left], points[right], depths[left], depths[right], shape):
            x, y = np.rint(uv).astype(int).T
            np.minimum.at(buf, (y, x), depth)
    return np.isfinite(buf), buf


def rasterize_image_space_strokes_mask(
    strokes: list[ImageSpaceStroke2D] | list[_StrokePath], height: int, width: int, line_width: int = 1,
) -> np.ndarray:
    """Return binary pixel coverage of the stroke centerlines at the requested width."""
    mask = np.zeros((height, width), np.uint8)
    paths = [np.rint(s.uv).astype(np.int32) for s in strokes if len(s.uv)]
    cv2.polylines(mask, paths, False, 1, line_width, cv2.LINE_8)
    return mask.astype(bool)


def _lift(view, u, v, z):
    rays = np.stack(((u - view.cx) / view.fx, (v - view.cy) / view.fy, np.ones_like(u)), axis=-1)
    return (rays @ view.c2w[:3, :3].T) * z[..., None] + view.cam_center


def _core(view, depth, valid, hr, config):
    if hr is None or hr.core_net_tree is None:
        return valid.copy()
    stride = 2 if len(hr.net.curves) >= 16 else 1
    grid = valid[::stride, ::stride]
    y, x = np.nonzero(grid)
    world = _lift(view, x * stride, y * stride, depth[y * stride, x * stride])
    near = np.zeros_like(grid)
    if getattr_static(hr, "is_in_foreground_core", None) is not None:
        near[y, x] = hr.is_in_foreground_core(world, max_dist_p=config.fg_core_max_dist_p, hull_margin_p=42.)
    else:
        near[y, x] = hr.core_net_tree.query(world, workers=-1)[0] <= config.fg_core_max_dist_p * hr.p_med
    if stride == 2:
        h, w = depth.shape
        near = near.repeat(2, 0).repeat(2, 1)[:h, :w]
        near = cv2.dilate(near.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return near & valid


def _sample(field, x, y):
    return cv2.remap(field, x.astype(np.float32, copy=False), y.astype(np.float32, copy=False),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _sample_points(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample a scalar or multichannel field using OpenCV's replicated linear stencil."""
    h, w = field.shape[:2]
    # INTER_LINEAR selects the nearest entry in its 32-phase interpolation table.
    phases = 1 << cv2.INTER_BITS
    x = np.rint(np.clip(np.asarray(x, dtype=np.float32), 0, w - 1) * phases) / phases
    y = np.rint(np.clip(np.asarray(y, dtype=np.float32), 0, h - 1) * phases) / phases
    x0, y0 = x.astype(np.intp), y.astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = x - x0.astype(np.float32), y - y0.astype(np.float32)
    if field.ndim == 3:
        wx, wy = wx[..., None], wy[..., None]
    values = (field[y0, x0] * ((1 - wx) * (1 - wy)) + field[y0, x1] * (wx * (1 - wy))
              + field[y1, x0] * ((1 - wx) * wy) + field[y1, x1] * (wx * wy))
    if field.dtype == np.uint8:
        return np.floor(values + .5).astype(field.dtype)
    if np.issubdtype(field.dtype, np.integer):
        return np.rint(values).astype(field.dtype)
    return values


def _nms(response, u, v, gx, gy):
    peak = ((response >= _sample(response, u + gx, v + gy)) &
            (response >= _sample(response, u - gx, v - gy)))
    return np.where(peak, response, 0.)


def _chains(weak, strong, minimum):
    if np.count_nonzero(strong) < 2:
        return []
    cc, n = label(weak, structure=np.ones((3, 3), bool))
    counts = np.bincount(cc[strong], minlength=n + 1)
    counts[0] = 0
    return trace_2d_skeleton_chains(skeletonize(counts[cc] >= 2), min_pixels=minimum)


def _grad(field):
    return (cv2.Sobel(field, cv2.CV_32F, 1, 0, scale=.125),
            cv2.Sobel(field, cv2.CV_32F, 0, 1, scale=.125))


def _blur(field, sigma):
    return cv2.GaussianBlur(field, (0, 0), sigma)


def _geom_response(geom, depth, valid, core, u, v):
    dx, dy = _grad(depth)
    mag = np.maximum(np.hypot(dx, dy), 1e-9)
    dx, dy = dx / mag, dy / mag
    cliff = np.where(core, geom.depth_jump, 0.).astype(np.float32)
    # Normalizing the blurred vector cancels the scalar valid-weight denominator.
    normal = _blur(np.where(valid[..., None], geom.normal_world, 0.).astype(np.float32), 1.2)
    length = np.sqrt(np.einsum("ijk,ijk->ij", normal, normal))
    normal /= np.maximum(length[..., None], 1e-9)
    nu, nv = _grad(normal)
    xx, xy, yy = [_blur(np.einsum("ijk,ijk->ij", a, b), 1.2)
                  for a, b in ((nu, nu), (nu, nv), (nv, nv))]
    theta = .5 * np.arctan2(2 * xy, xx - yy)
    fx, fy = np.cos(theta), np.sin(theta)
    sides = [(u + d * fx, v + d * fy) for d in (2., -2.)]
    plus, minus = [_sample(normal, *side) for side in sides]
    dot = np.einsum("ijk,ijk->ij", plus, minus)
    norm = np.sqrt(np.einsum("ijk,ijk->ij", plus, plus) * np.einsum("ijk,ijk->ij", minus, minus))
    angles = np.rad2deg(np.arccos(np.clip(np.abs(dot) / np.maximum(norm, 1e-9), 0., 1.)))
    interior = core & (geom.depth_jump < .035) & minimum_filter(valid, 5, mode="constant")
    known = (valid & (length > 1e-8)).astype(np.float32)
    for side in sides:
        interior &= _sample(known, *side) >= 1.
    fold = np.where(interior & (norm > 1e-8), angles, 0.)
    return cliff, fold, dx, dy, fx, fy


_BILATERAL_OFFSETS = [(dy, dx, (dx*dx + dy*dy) / (2 * 1.4**2))
                      for dy in range(-2, 3) for dx in range(-2, 3) if dx or dy]


def _joint_bilateral(lab, depth, valid):
    """Filter dense row tiles or compact foreground transition bands with the same stencil."""
    h, w = depth.shape
    # A constant stencil returns its center color for every set of weights.
    # Find varying neighborhoods on sparse renders before allocating dense tiles.
    kernel = np.ones((5, 5), np.uint8)
    spread = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, kernel)
    active = (spread[..., 0] + spread[..., 1] + spread[..., 2]) > 0
    active &= cv2.dilate(valid.astype(np.uint8), kernel).astype(bool)
    sparse = np.count_nonzero(active) < h * w // 12
    pitch = w + 4
    planes = np.ascontiguousarray(lab.transpose(2, 0, 1))
    colors = np.pad(planes, ((0, 0), (2, 2), (2, 2)), mode="edge").reshape(3, -1)
    zs = np.pad(depth, 2).ravel()
    fg = np.pad(valid, 2).ravel()
    out = colors.copy()
    if sparse:
        y, x = np.nonzero(active)
        blocks = [(y + 2) * pitch + x + 2]
    else:
        # Include the two side gutters between rows for contiguous SIMD loads.
        # Those outputs are discarded when the padding is removed below.
        first, stop = 2 * pitch + 2, (h + 2) * pitch - 2
        tile = 48 * pitch
        blocks = [slice(i, min(i + tile, stop)) for i in range(first, stop, tile)]
    for block in blocks:
        center = colors[:, block]
        z = zs[block]
        scale = 1. / (.015 * np.maximum(z, .25))
        total = fg[block].astype(np.float32)
        acc = center * total
        for dy, dx, spatial in _BILATERAL_OFFSETS:
            shift = dy * pitch + dx
            near = block + shift if sparse else slice(block.start + shift, block.stop + shift)
            neighbor = colors[:, near]
            delta = neighbor - center
            energy = np.einsum("ij,ij->j", delta, delta) / (2 * .14**2)
            energy += ((zs[near] - z) * scale)**2
            weight = np.exp(-(energy + spatial)) * fg[near]
            total += weight
            acc += weight * neighbor
        out[:, block] = np.where(total > 0, acc / np.maximum(total, 1e-30), center)
    return out.reshape(3, h + 4, pitch)[:, 2:-2, 2:-2].transpose(1, 2, 0)


def _appearance_response(rgb, depth, alpha, valid, core, jump, u, v, iterations):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab) * .01
    lab = _joint_bilateral(lab, depth, valid)
    dx, dy = _grad(lab)
    weights = np.array([.85, 1.45, 1.45], np.float32)
    dx *= weights
    dy *= weights
    tensor = np.stack([np.einsum("ijk,ijk->ij", a, b)
                       for a, b in ((dx, dx), (dx, dy), (dy, dy))], axis=-1)
    continuous = (valid & (jump < .025)).astype(np.float32)[..., None]
    denom = np.maximum(_blur(continuous[..., 0], 2.), 1e-8)[..., None]
    tensor *= continuous
    for _ in range(iterations):
        tensor = _blur(tensor, 2.) / denom * continuous
    xx, xy, yy = np.moveaxis(tensor, -1, 0)
    theta = .5 * np.arctan2(2 * xy, xx - yy)
    gx, gy = np.cos(theta), np.sin(theta)
    sides = [(u + d * gx, v + d * gy) for d in (1.5, -1.5)]
    plus, minus = [_sample(lab, *side) for side in sides]
    zp, zm = [_sample(depth, *side) for side in sides]
    same = core & (np.abs(zp - zm) < .022 * np.maximum(depth, .25))
    valid_weight = valid.astype(np.float32)
    for side in sides:
        same &= (_sample(alpha, *side) > .75) & (_sample(valid_weight, *side) >= 1.)
    dl = np.abs(plus[..., 0] - minus[..., 0])
    dc = np.hypot(plus[..., 1] - minus[..., 1], plus[..., 2] - minus[..., 2])
    energy = np.where(same, np.hypot(.85 * dl, 1.45 * dc), 0.)
    bright = np.maximum(plus[..., 0], minus[..., 0])
    dark_l = np.minimum(plus[..., 0], minus[..., 0])
    return energy, gx, gy, dl, dc, bright, dark_l


def _camera(view, shape):
    # Horizon fitting records a source label. Supply a constant and expose only calibration.
    return SimpleNamespace(fx=view.fx, fy=view.fy, cx=view.cx, cy=view.cy,
                           w2c=view.w2c, c2w=view.c2w, cam_center=view.cam_center,
                           width=shape[1], height=shape[0], view_name="rendered")


def _project(points, view):
    camera = points @ view.w2c[:3, :3].T + view.w2c[:3, 3]
    z = camera[:, 2]
    uv = camera[:, :2] / np.maximum(z[:, None], 1e-9)
    uv = uv * [view.fx, view.fy] + [view.cx, view.cy]
    inside = (z > .15) & ((uv >= 0) & (uv <= [view.width-1, view.height-1])).all(axis=1)
    return uv, z, inside


def _project_curve(curve, view, p):
    # Native horizon/suggestive fits lie on the current visible surface. Sample
    # at subpixel spacing even when the reference network has a coarser scale.
    samples = curve.evaluate(num_samples=32)[1]
    uv, _, inside = _project(samples, view)
    steps = np.linalg.norm(np.diff(uv, axis=0), axis=1)
    visible_steps = steps[inside[1:] & inside[:-1]]
    screen_count = 1 + int(np.ceil(31 * visible_steps.max() / .75)) if len(visible_steps) else 0
    count = max(8, screen_count, int(np.ceil(curve.arc_length() / (.6 * p))) + 1)
    return _project(curve.evaluate(num_samples=count)[1], view)


def _runs(mask):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(indices) else []


def _isolated_micro_confetti(net, p):
    curves = list(net.curves.values())
    lengths = np.array([c.arc_length() for c in curves])
    structural = [c for c, length in zip(curves, lengths)
                  if length >= 8.5 * p and _grade(c) in G1_G2_BACKBONE_GRADES]
    if len(structural) < 2:
        return set()
    midpoints = cKDTree([c.evaluate(num_samples=3)[1][1] for c in structural])
    endpoints = np.array([c.control_points[[0, -1]] for c in curves])
    endpoint_tree = cKDTree(endpoints.reshape(-1, 3))
    dropped = set()
    for idx, (curve, length) in enumerate(zip(curves, lengths)):
        if (length >= 5.2 * p or _grade(curve) != COLE_GRADES[1]
                or is_certified_structural_anchor(curve) or curve.role == "CLOSED_CIRCLE_ARC"
                or (curve.ribbon is not None and curve.ribbon.planar_dihedral_deg >= 52.)):
            continue
        neighbors = endpoint_tree.query_ball_point(endpoints[idx], 2.2 * p)
        if any(j // 2 != idx for group in neighbors for j in group):
            continue
        midpoint = curve.evaluate(num_samples=3)[1][1]
        if len(midpoints.query_ball_point(midpoint, 10. * p)) >= 2:
            dropped.add(curve.curve_id)
    return dropped


@dataclass
class _BackboneShape:
    points: np.ndarray
    tangents: np.ndarray
    length: float  # lengths and chord deviation in units of p_med
    tort: float
    turn: float
    flips: int
    deviation: float
    protected: bool
    primary: bool


def _backbone_shape(curve, p):
    _, points, _, _ = curve.evaluate(num_samples=24)
    steps = np.diff(points, axis=0)
    sizes = np.linalg.norm(steps, axis=1)
    segments = steps[sizes > 0] / sizes[sizes > 0, None]
    bends = np.cross(segments[:-1], segments[1:])
    sine = np.linalg.norm(bends, axis=1)
    cosine = (segments[:-1] * segments[1:]).sum(axis=1)
    turn = np.degrees(np.arctan2(sine, cosine)).sum()
    bends = bends[sine > .08]
    flips = np.count_nonzero((bends[:-1] * bends[1:]).sum(axis=1) < 0)
    tangents = np.gradient(points, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-15)
    chord = points[-1] - points[0]
    distance = np.linalg.norm(chord)
    deviation = np.linalg.norm(np.cross(points - points[0], chord / max(distance, 1e-15)), axis=1)
    length = sizes.sum() / p
    return _BackboneShape(points, tangents, length, length / max(distance / p, 1e-6),
                          turn, flips, deviation.max() / p,
                          is_certified_structural_anchor(curve) or curve.role == "CLOSED_CIRCLE_ARC",
                          _grade(curve) == COLE_GRADES[0])


def _same_sparse_stroke(src, dst, samples):
    """Require one aligned neighbor to cover both paths, including all four ends."""
    for neighbor in np.unique(dst // samples):
        pair = dst // samples == neighbor
        covered = np.unique(src[pair])
        other = np.unique(dst[pair] % samples)
        if (min(len(covered), len(other)) >= .72 * samples
                and covered[0] == other[0] == 0 and covered[-1] == other[-1] == samples - 1):
            return True
    return False


def _parallel_nms(shapes, dense, p):
    order = sorted(shapes, key=lambda k: (
        not shapes[k].protected, not (shapes[k].protected or shapes[k].primary),
        -shapes[k].length / (1 + .5 * shapes[k].flips + max(0., shapes[k].tort - 1.25)), k))
    points = np.stack([shapes[k].points for k in order])
    samples = points.shape[1]
    tangents = np.concatenate([shapes[k].tangents for k in order])
    tree = cKDTree(points.reshape(-1, 3))
    kept = np.zeros(len(order), dtype=bool)
    for i, k in enumerate(order):
        shape = shapes[k]
        if not shape.protected:
            neighbors = tree.query_ball_point(points[i], (4.8 if dense else 2.6) * p)
            counts = np.fromiter(map(len, neighbors), dtype=int)
            src = np.repeat(np.arange(samples), counts)
            dst = np.concatenate(neighbors).astype(np.intp)
            aligned = np.abs((shape.tangents[src] * tangents[dst]).sum(axis=1))
            hit = kept[dst // samples] & (aligned >= (.70 if dense else .82))
            if dense:
                threshold = .60 if shape.primary else .50
                if len(np.unique(src[hit])) >= threshold * samples:
                    continue
            elif _same_sparse_stroke(src[hit], dst[hit], samples):
                continue
        kept[i] = True
    return {k for k, retain in zip(order, kept) if retain}


def _endpoint_attachments(shapes, ids, p):
    if not ids:
        return {}
    points = np.stack([shapes[k].points for k in ids])
    tree = cKDTree(points.reshape(-1, 3))
    hits = tree.query_ball_point(points[:, [0, -1]], 3.5 * p)
    return {k: sum(any(j // points.shape[1] != i for j in group) for group in hits[i])
            for i, k in enumerate(ids)}


def _keep_dense_curve(curve, shape, attached):
    if shape.protected:
        return True
    if shape.primary:
        return attached > 0 or shape.length >= 18.
    if curve.primitive_type == "CUBIC_BSPLINE_3D" and (
            shape.flips or shape.turn > 105. or shape.tort > 1.35):
        return False
    if curve.primitive_type == "ARC_3D" and (shape.flips or shape.turn > 125.):
        return False
    if shape.length < 16.:
        return (curve.primitive_type == "LINE_3D" and attached == 2 and
                curve.ribbon is not None and curve.ribbon.planar_dihedral_deg >= 55.)
    return shape.length >= (32., 20., 0.)[attached]


def drawable_backbone(net, hr, cfg):
    """Select static drawing geometry once, using only the training network and scale."""
    if cfg.h12_field_mode:
        # H12 already performed tube NMS before assigning explicit topology.
        return net
    selected = _macro_backbone(net, hr, cfg)
    if not cfg.enable_backbone_dedup_purify or hr is None or not selected.curves:
        return selected
    p = hr.p_med
    dense = sum(_grade(c) in G1_G2_BACKBONE_GRADES for c in net.curves.values()) >= 3000
    shapes = {k: _backbone_shape(c, p) for k, c in selected.curves.items()}
    viable = {k: s for k, s in shapes.items() if s.protected or s.length >= 2.}
    kept = _parallel_nms(viable, dense, p) if viable else set()
    if dense:
        attached = _endpoint_attachments(shapes, sorted(kept), p)
        kept = {k for k in kept if _keep_dense_curve(selected.curves[k], shapes[k], attached[k])}
        attached = _endpoint_attachments(shapes, sorted(kept), p)
        kept = {k for k in kept if shapes[k].protected or shapes[k].primary
                or attached[k] or shapes[k].length >= 34.}

    curves = {}
    for k, curve in selected.curves.items():
        if k not in kept:
            continue
        s = shapes[k]
        if (not cfg.disable_chord_straightening and curve.primitive_type == "CUBIC_BSPLINE_3D" and not s.protected
                and s.length >= 18. and s.tort <= 1.07 and (s.flips or s.turn >= 40.)
                and s.deviation <= min(3., .032 * s.length / s.tort)):
            curve = replace(curve, control_points=np.linspace(s.points[0], s.points[-1],
                                                              len(curve.control_points)))
        curves[k] = curve
    return replace(selected, curves=curves)


def _macro_backbone(net, hr, cfg):
    """Select drawable G1/G2 geometry while preserving the session's pruned network."""
    n = len(net.curves)
    if cfg.enable_macro_backbone_mode and hr is not None and n >= 2000:
        floor = float(np.clip(6. + 10. * (n - 2000) / 4000., 6., 15.)) * hr.p_med
        kept = {}
        for k, curve in net.curves.items():
            grade = _grade(curve)
            if grade == COLE_GRADES[0] or is_certified_structural_anchor(curve) or curve.role == "CLOSED_CIRCLE_ARC":
                kept[k] = curve
            elif grade == COLE_GRADES[1]:
                length = curve.arc_length()
                straight = (curve.primitive_type == "LINE_3D" and length >= 9.5 * hr.p_med
                            and curve.ribbon is not None and curve.ribbon.planar_dihedral_deg >= 46.)
                if length >= floor or straight:
                    kept[k] = curve
        return replace(net, curves=kept)
    confetti = (_isolated_micro_confetti(net, hr.p_med)
                if cfg.enable_clutter_indication and hr is not None and len(net.curves) >= 1500 else set())
    kept = {}
    for k, curve in net.curves.items():
        grade = _grade(curve)
        if is_certified_structural_anchor(curve):
            kept[k] = curve
            continue
        if grade not in G1_G2_BACKBONE_GRADES or k in confetti:
            continue
        if (grade == COLE_GRADES[1] and not is_certified_structural_anchor(curve)
                and curve.role != "CLOSED_CIRCLE_ARC"
                and hr is not None and hr.core_net_tree is not None and curve.arc_length() < 4.5 * hr.p_med
                and len(hr.net.curves) >= 16):
            midpoint = curve.evaluate(num_samples=3)[1][1]
            if hr.core_net_tree.query(midpoint)[0] > cfg.fg_core_max_dist_p * hr.p_med:
                continue
        kept[k] = curve
    return replace(net, curves=kept)


def remote_crease_centers(net, hr, cfg):
    """Find micro-creases far outside both the 3D support tree and expanded hull."""
    if hr.core_net_tree is None or getattr(hr, "core_hull_eq", None) is None:
        return {}
    candidates = {k: c.evaluate(num_samples=3)[1][1] for k, c in net.curves.items()
                  if _grade(c) == COLE_GRADES[1] and not is_certified_structural_anchor(c)
                  and c.role != "CLOSED_CIRCLE_ARC" and c.arc_length() < 9.5 * hr.p_med}
    if not candidates:
        return {}
    # A generous margin preserves even isolated creases near the object.
    margin = 4. * cfg.fg_core_max_dist_p
    near = hr.is_in_foreground_core(np.array(list(candidates.values())), max_dist_p=margin, hull_margin_p=margin)
    return {k: point for (k, point), supported in zip(candidates.items(), near) if not supported}


def background_creases_in_view(centers, hr, view, geom, cfg):
    """Hide a remote crease only where its projection also falls on remote visible matter."""
    if not centers:
        return set()
    uv, _, inside = _project(np.array(list(centers.values())), view)
    ids = np.array(list(centers))[inside]
    x, y = np.rint(uv[inside]).astype(int).T
    z = geom.depth[y, x]
    valid = np.isfinite(z) & (z > .15) & (geom.alpha[y, x] > .7)
    if not valid.any():
        return set()
    surface = _lift(view, x[valid], y[valid], z[valid])
    near = hr.is_in_foreground_core(surface, max_dist_p=cfg.fg_core_max_dist_p, hull_margin_p=42.)
    return set(ids[valid][~near])


def project_3d_backbone_polylines(net, hr, view, geom_buf, device, config=None, *,
                                    horizon_prims=None, stabilize_horizons=None, selected_backbone=None,
                                    static_bank=None):
    """Project ordered samples on CPU, breaking paths at each culled sample."""
    view = _camera(view, geom_buf.depth.shape)
    cfg = config or ImageSpaceLineConfig()
    backbone = drawable_backbone(net, hr, cfg) if selected_backbone is None else selected_backbone
    bank = static_bank
    if bank is None:
        bank = backbone.to_line_gaussians(color_mode="ink")
        bank["sample_index"] = np.arange(len(bank["means"]))
    visible = hr.filter_static_bank_for_view(bank, view, geom_buf)
    uv, z, inside = _project(visible["means"], view)
    lines = []
    for run in _runs(inside):
        gaps = ((np.diff(visible["sample_index"][run]) != 1) |
                (np.diff(visible["primitive_id"][run]) != 0))
        lines.extend((uv[i], z[i]) for i in np.split(run, np.flatnonzero(gaps) + 1))
    coverage, _ = _raster_depth(lines, geom_buf.depth.shape)
    _, horizons = hr.extract_dynamic_horizon_gaussians(
        view, geom_buf, coverage, allowed_cole_categories=G1_G2_BACKBONE_CATEGORIES)
    if stabilize_horizons is not None:
        horizons = stabilize_horizons(horizons, view, coverage=coverage)
    if horizon_prims is not None:
        horizon_prims.extend(horizons)
    for curve in horizons:
        uv, z, inside = _project_curve(curve, view, hr.p_med)
        lines.extend((uv[i], z[i]) for i in _runs(inside))
    return lines


def _split_chain(uv, z, max_jump):
    discontinuity = np.abs(np.diff(z)) > max_jump * np.maximum(np.minimum(z[:-1], z[1:]), .25)
    gaps = np.abs(np.diff(uv, axis=0)).max(axis=1) > 1.5
    return np.split(np.arange(len(z)), np.flatnonzero(discontinuity | gaps) + 1)


_CATEGORIES = {"IS_DEPTH_GEOM": "RIDGE_VALLEY_SUGGESTIVE",
               "IS_FLOW_APPEARANCE": "MATERIAL_ALBEDO_EDGE",
               "IS_SPECULAR_ACCENT": "SHADING_DETAIL_LINE"}


def _stroke(view, geom, rgb, paths: list[_StrokePath], p) -> list[ImageSpaceStroke2D]:
    """Lift and shade accepted paths in one batch, preserving their order and boundaries."""
    if not paths:
        return []
    lengths = [len(path.uv) for path in paths]
    uv = np.concatenate([path.uv for path in paths])
    depth = np.concatenate([path.depth for path in paths]).astype(np.float64)
    xyz = _lift(view, *uv.T, depth)
    x, y = np.rint(uv).astype(int).T
    # A cliff lifted onto the nearer sheet needs that sheet's normal as well.
    nx, ny = x.copy(), y.copy()
    is_geom = np.repeat([path.layer == "IS_DEPTH_GEOM" for path in paths], lengths)
    moved = np.flatnonzero(is_geom & (np.abs(geom.depth[y, x] - depth) > 1e-7 * depth))
    if len(moved):
        dy, dx = np.indices((7, 7)).reshape(2, 49) - 3
        h, w = geom.depth.shape
        xs = np.clip(x[moved, None] + dx, 0, w - 1)
        ys = np.clip(y[moved, None] + dy, 0, h - 1)
        error = np.abs(geom.depth[ys, xs] - depth[moved, None])
        nearest = np.argmin(np.where((geom.alpha[ys, xs] > .70) & np.isfinite(error),
                                     error, np.inf), axis=1)
        nx[moved] = xs[np.arange(len(moved)), nearest]
        ny[moved] = ys[np.arange(len(moved)), nearest]
    normals = geom.normal_world[ny, nx].astype(np.float64)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 1e-8, normals / np.maximum(length, 1e-8), -view.c2w[:3, 2])
    dark = np.zeros_like(xyz)
    if rgb is not None:
        # Sample only along accepted chains instead of allocating two full RGB rasters.
        direction = np.concatenate([path.direction for path in paths])
        sides = [uv + sign * 2 * direction for sign in (1, -1)]
        a, b = [_sample_points(rgb, side[:, 0], side[:, 1]) for side in sides]
        light = np.array([.2126, .7152, .0722])
        darker_a = np.einsum("ij,j->i", a - b, light) <= 0
        dark = np.where(darker_a[:, None], a, b).astype(np.float64)

    strokes = []
    start = 0
    for index, path in enumerate(paths):
        end = start + len(path.uv)
        span = slice(start, end)
        center = np.rint(xyz[start + len(path.uv) // 2] / (2 * p)).astype("<i8")
        digest = hashlib.blake2b(center.tobytes(), digest_size=8).digest()
        phase = (int.from_bytes(digest, "little") >> 11) / 2**53
        strokes.append(ImageSpaceStroke2D(index, path.layer, _CATEGORIES[path.layer], path.uv,
                                          depth[span], xyz[span], normals[span], dark[span],
                                          float(np.clip(path.salience, 0., 1.)), phase, origin=path.origin,
                                          geometry_support=path.geometry_support))
        start = end
    return strokes


def _fair_uv(uv: np.ndarray) -> np.ndarray:
    padded = np.column_stack((uv, np.zeros(len(uv))))
    if len(uv) < 6:
        return _bilateral_corner_preserving_fairing(padded, 1., .75)[:, :2]

    # Use two-sample chords to avoid pinning individual pixel staircase steps.
    idx = np.arange(1, len(uv) - 1) if len(uv) >= 7 else np.empty(0, dtype=int)
    left = uv[idx] - uv[np.maximum(idx - 2, 0)]
    right = uv[np.minimum(idx + 2, len(uv) - 1)] - uv[idx]
    norms = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    cosine = np.divide((left * right).sum(axis=1), norms, out=np.ones(len(idx)), where=norms > 1e-12)
    blocked = np.zeros(len(uv), dtype=bool)
    pins = [0, len(uv) - 1]
    for k in np.argsort(cosine, kind="stable"):
        if cosine[k] > math.cos(math.radians(36.)):
            break
        i = idx[k]
        if not blocked[i]:
            pins.append(i)
            blocked[max(0, i - 2):i + 3] = True

    result = padded[:, :2].copy()
    pins.sort()
    for lo, hi in zip(pins, pins[1:]):
        segment = padded[lo:hi + 1]
        faired = _bilateral_corner_preserving_fairing(segment, 1., .75)
        chord = segment[-1] - segment[0]
        norm_sq = chord @ chord
        if len(segment) >= 6 and norm_sq > 1e-12:
            along = np.clip((segment - segment[0]) @ chord / norm_sq, 0., 1.)
            projected = segment[0] + along[:, None] * chord
            if np.linalg.norm(segment - projected, axis=1).max() <= 1.05:
                faired = .72 * projected + .28 * faired
        result[lo:hi + 1] = faired[:, :2]
    result[pins] = uv[pins]
    return result


def fuse_image_space_endpoints_to_3d_backbone(
    strokes: list[ImageSpaceStroke2D], backbone_polylines: list[tuple[np.ndarray, np.ndarray]],
    view: MultiModalView, geom_buf: RaDeGeometryBuffer, config: ImageSpaceLineConfig,
) -> int:
    """Extend eligible stroke tips in place and return the number of new welds."""
    samples = [(uv, z) for uv, z in _backbone_samples(
        backbone_polylines, geom_buf.depth.shape, for_welding=True) if len(uv)]
    if not samples:
        return 0
    uv_bb, z_bb = (np.concatenate(parts) for parts in zip(*samples))
    tree = cKDTree(uv_bb)
    min_alignment = math.cos(math.radians(58.0))
    snapped = 0
    for st in strokes:
        if st.layer not in ("IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE") or len(st.uv) < 3:
            continue
        original = st.uv
        flags = list(st.snapped_3d_endpoints)
        for side, tip, inner in ((0, 0, min(3, len(original)-1)),
                                 (1, -1, max(0, len(original)-4))):
            if st.origin is not None:
                # A clipped endpoint terminates a rejected span. A nearest-neighbor
                # weld must not grow it back, even at a compatible depth.
                clipped = st.origin.start > 0 if not side else st.origin.stop < st.origin.size
                if clipped or st.origin.source == "suggestive":
                    continue
            if flags[side]:
                continue
            uv, z = original[tip], st.depth[tip]
            tangent = uv - original[inner]
            tangent = tangent / max(np.linalg.norm(tangent), 1e-12)
            indices = tree.query_ball_point(uv, config.snap_3d_radius_px)
            if not indices:
                continue
            delta = uv_bb[indices] - uv
            dist = np.linalg.norm(delta, axis=1)
            valid = ((dist > .25) & (delta @ tangent >= min_alignment * dist)
                     & (np.abs(z_bb[indices] - z) <= config.snap_3d_rel_dz * max(z, .25)))
            if st.origin is not None:
                # A long extension must continue the observed tangent, not cut
                # diagonally across an adjacent edge or into another depth sheet.
                valid &= (dist <= 2.2) | ((delta @ tangent >= .90 * dist)
                                         & (np.abs(z_bb[indices] - z) <= .012 * max(z, .25)))
            if not valid.any():
                continue
            i = indices[np.argmin(np.where(valid, dist, np.inf))]
            target, depth = uv_bb[i], z_bb[i]
            xyz = _lift(view, *target, depth)
            for name, value in (("uv", target), ("depth", depth), ("pts_3d", xyz),
                                ("normals_3d", st.normals_3d[tip]), ("darker_rgb", st.darker_rgb[tip])):
                old = getattr(st, name)
                row = np.asarray(value)[None]
                setattr(st, name, np.concatenate((old, row) if side else (row, old)))
            if st.geometry_support is not None:
                st.geometry_support = np.pad(st.geometry_support, (0, 1) if side else (1, 0))
            flags[side] = True
            snapped += 1
        st.snapped_3d_endpoints = tuple(flags)
    return snapped


def _track_strokes(state, strokes, view, lifted, eligible, p, cliff, fold, energy, cfg, geom_eligible=None):
    tracked = []
    for layer in ("IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE", "IS_SPECULAR_ACCENT"):
        accent = layer == "IS_SPECULAR_ACCENT"
        birth = (.38, .78, 1.) if accent else (.48, .80, 1.)
        max_missed = 1 if accent else 3
        allowed = geom_eligible if layer == "IS_DEPTH_GEOM" and geom_eligible is not None else eligible
        previous = [entry for entry in state.prev_tracked if entry[0].layer == layer]
        current = [st for st in strokes if st.layer == layer]
        if current and previous:
            tree = cKDTree(np.concatenate([st.pts_3d for st, _, _ in previous]))
            ages = np.concatenate([np.full(len(st.pts_3d), age) for st, age, _ in previous])
        for st in current:
            age = 1
            if previous:
                distance, idx = tree.query(st.pts_3d)
                matched = distance <= 3.5 * p
                if matched.mean() >= .40:
                    age += int(np.median(ages[idx[matched]]))
            st.salience *= birth[min(age, 3) - 1]
            tracked.append((st, age, 0))

        coverage = rasterize_image_space_strokes_mask(current, *lifted.shape)
        if coverage.any():
            coverage = distance_transform_edt(~coverage) <= 3.2
        for st, age, missed in previous:
            if age < 2 or missed >= max_missed:
                continue
            uv, z, visible = _project(st.pts_3d, view)
            idx = np.flatnonzero(visible)
            x, y = np.rint(uv[idx]).astype(int).T
            visible[idx] &= allowed[y, x] & (np.abs(z[idx] - lifted[y, x]) <= .034 * np.maximum(z[idx], .25))
            run = max(_runs(visible), key=len, default=[])
            if len(run) < 6:
                continue
            x, y = np.rint(uv[run]).astype(int).T
            if coverage[y, x].mean() >= .55:
                continue
            if layer == "IS_DEPTH_GEOM":
                support = np.maximum(cliff[y, x] / cfg.depth_jump_weak, fold[y, x] / cfg.normal_fold_weak_deg)
            else:
                support = energy[y, x] / cfg.lab_grad_weak
            if np.median(support) < (.45 if accent else .48):
                continue
            missed += 1
            carried = replace(st, stroke_id=len(strokes), uv=uv[run], depth=z[run],
                              pts_3d=st.pts_3d[run], normals_3d=st.normals_3d[run],
                              darker_rgb=st.darker_rgb[run], salience=st.salience * (.70 if accent else .76),
                              geometry_support=(None if st.geometry_support is None else st.geometry_support[run]),
                              snapped_3d_endpoints=(False, False))
            strokes.append(carried)
            if missed < max_missed:
                tracked.append((carried, age, missed))
    state.prev_tracked = tracked


def _remember_frame(state, view, depth, cliff, fold, energy, strokes, raw_soft_ink=None):
    state.prev_soft_ink = raw_soft_ink
    state.prev_view = deepcopy(view)
    state.prev_depth = depth
    state.prev_raw_cliff, state.prev_raw_fold, state.prev_raw_energy = cliff, fold, energy
    # A ribbon-width footprint retains a usable seed after the 1.3 px blur.
    mask = rasterize_image_space_strokes_mask(strokes, *depth.shape, line_width=3)
    state.prev_stroke_prior = _blur(mask.astype(np.float32), 1.3)


def _warp_previous(state, view, depth, core, u, v):
    """Map current camera-space points through world space into the previous camera."""
    prev = state.prev_view
    transform = prev.w2c @ view.c2w
    x = (u - view.cx) * depth / view.fx
    y = (v - view.cy) * depth / view.fy
    px, py, z = (row[0] * x + row[1] * y + row[2] * depth + row[3]
                 for row in transform[:3].astype(np.float32))
    inv_z = 1. / np.maximum(z, 1e-6)
    sx, sy = prev.fx * px * inv_z + prev.cx, prev.fy * py * inv_z + prev.cy
    old_z = _sample(state.prev_depth, sx, sy)
    valid = (core & (sx >= 0) & (sx <= prev.width - 1) & (sy >= 0) & (sy <= prev.height - 1)
             & (old_z > .15) & (np.abs(z - old_z) <= .028 * np.maximum(z, .25)))
    return valid, sx, sy


def _salience_weight(value, low, high):
    t = np.clip((value - low) / (high - low), 0., 1.)
    return t * t * (3. - 2. * t)


def _path_salience(base, response, uv, minimum, prior):
    # Response is normalized to zero at the weak threshold and one at 1.35 x strong.
    margin_w = .22 + .78 * _salience_weight(np.percentile(response, 75), 0., 1.)
    length = np.linalg.norm(np.diff(uv, axis=0), axis=1).sum()
    len_w = .25 + .75 * _salience_weight(length, minimum - 1.5, minimum + 7.5)
    birth = .62 if prior is not None and prior.mean() < .20 else 1.
    return float(np.clip(base, 0., 1.) * margin_w * len_w * birth)


def extract_depth_coupled_image_space_lines(
    view: MultiModalView,
    geom_buf: RaDeGeometryBuffer,
    sh_rgb_buf: np.ndarray | None,
    backbone_polylines: list[tuple[np.ndarray, np.ndarray]],
    hr: SurfaceCoupledHorizonRenderer | None = None,
    *,
    config: ImageSpaceLineConfig | None = None,
    temporal_state: TemporalImageSpaceState | None = None,
    detail_prior=None,
) -> ImageSpaceLineLayerResult:
    """Extract surface-coupled strokes using only camera calibration and rendered buffers."""
    cfg = config or ImageSpaceLineConfig()
    start = time.perf_counter()
    select_spans = cfg.selection_mode in SEGMENT_MODES
    geom = geom_buf
    shape = geom.depth.shape
    view = _camera(view, shape)
    valid = (geom.alpha > .70) & np.isfinite(geom.depth) & (geom.depth > .15)
    depth = np.where(valid, geom.depth, 0.).astype(np.float32)
    fg_z = minimum_filter(np.where(valid, depth, np.inf), 7)
    lifted = np.where((geom.depth_jump >= cfg.depth_jump_weak) & np.isfinite(fg_z), fg_z, depth)
    core = _core(view, lifted, valid, hr, cfg)
    if cfg.h12_field_mode and detail_prior is not None:
        # Thinning can disconnect a thin appendage from the foreground hull.
        # A local cluster of visible surfels can restore eligibility. The
        # detectors still need to measure a ridge in this view to draw it.
        support = detail_prior[0]
        cluster = cv2.boxFilter(support, -1, (7, 7)) > .15
        supported = cv2.dilate((cluster & (support > .55)).astype(np.uint8),
                               np.ones((7, 7), np.uint8))
        core |= valid & (supported != 0)
    coverage, backbone_z = _raster_depth(backbone_polylines, shape)
    paths: list[_StrokePath] = []
    stats = {layer.lower() + "_count": 0 for layer in _CATEGORIES}
    stats.update(stroke_count=0, snapped_endpoints_to_3d=0, soft_detail_active=0,
                 soft_detail_eval_thresh=cfg.soft_detail_eval_thresh, soft_detail_px=0,
                 raw_detail_px=0, foreground_detail_px=0)
    if select_spans:
        stats.update(candidate_paths=0, split_paths=0, rejected_paths=0, duplicate_samples=0,
                     unsupported_samples=0, kept_cliff=0, kept_fold=0, kept_suggestive=0,
                     kept_appearance=0, kept_specular=0, reinforced_samples=0)
    result = ImageSpaceLineLayerResult([], core, coverage, backbone_z, stats)
    raw_cliff = raw_fold = raw_energy = np.zeros_like(depth) if temporal_state is not None else None
    if not core.any():
        if temporal_state is not None:
            _remember_frame(temporal_state, view, depth, raw_cliff, raw_fold, raw_energy, [])
            temporal_state.prev_tracked.clear()
        stats["extract_ms"] = 1000 * (time.perf_counter() - start)
        return result
    rgb = None if sh_rgb_buf is None else np.clip(sh_rgb_buf, 0., 1.).astype(np.float32, copy=False)
    v, u = np.indices(shape, dtype=np.float32)
    detail_job = None
    if cfg.enable_soft_c2l50_detail and rgb is not None and min(shape) >= 64:
        boundary = _get_c2l50_boundary(cfg.c2l_code_dir)
        if boundary is not None:
            detector = _surface_profiles if cfg.h11_detail_mode and cfg.multimodal_detail else _surface_ink
            detail_job = _DETAIL_WORKER.submit(detector, boundary, rgb, u, v)
    eligible = core.copy()
    geom_eligible = eligible
    if coverage.any():
        distance, (ny, nx) = distance_transform_edt(~coverage, return_indices=True)
        same_depth = np.abs(backbone_z[ny, nx] - lifted) <= cfg.mutual_excl_rel_dz * np.maximum(lifted, .25)
        eligible &= ~((distance <= cfg.mutual_excl_radius_px) & same_depth)
        near_z = backbone_z[ny, nx]
        skirt = ((distance <= 4.) & (geom.depth_jump >= cfg.depth_jump_weak)
                 & (lifted > near_z + .045 * np.maximum(near_z, .25)))
        geom_eligible = eligible & ~skirt

    z_ref = float(np.median(depth[core]))
    p = hr.p_med if hr is not None else z_ref / np.sqrt(view.fx * view.fy)
    prior = None
    seed_ratio = 1.
    relaxation = 0
    warp = None
    if temporal_state is not None and temporal_state.prev_view is not None:
        valid_warp, sx, sy = _warp_previous(temporal_state, view, lifted, core, u, v)
        warp = (sx, sy)
        prior = np.where(valid_warp, _sample(temporal_state.prev_stroke_prior, *warp), 0.)
        sticky = prior >= .40
        seed_ratio = np.where(sticky, cfg.temporal_sticky_ratio, 1.)
        relaxation = 2

    def blend(current, previous):
        warped = _sample(previous, *warp)
        return np.where(valid_warp, current + cfg.temporal_blend * (warped - current), current)

    en3x3 = None
    if rgb is not None and (cfg.enable_flow_appearance or cfg.enable_depth_geom):
        raw_energy, app_gx, app_gy, dl, dc, bright, dark_l = _appearance_response(
            rgb, depth, geom.alpha.astype(np.float32, copy=False), valid, core,
            geom.depth_jump, u, v, cfg.etf_iterations)
        if warp is not None:
            raw_energy = blend(raw_energy, temporal_state.prev_raw_energy)
        if cfg.enable_depth_geom:
            en3x3 = maximum_filter(raw_energy, size=3)

    surface = None
    if detail_job is not None and cfg.h11_detail_mode and cfg.multimodal_detail:
        from .surface_detail_cues import surface_geometry
        surface = surface_geometry(view, geom)
        if not cfg.enable_depth_geom:
            surface.fold.fill(0.)
            surface.cliff.fill(0.)
            surface.fold_corrob.fill(0.)
    if cfg.enable_depth_geom:
        raw_cliff, raw_fold, dx, dy, fx, fy = _geom_response(geom, depth, valid, core, u, v)
        if warp is not None:
            raw_cliff = blend(raw_cliff, temporal_state.prev_raw_cliff)
            raw_fold = blend(raw_fold, temporal_state.prev_raw_fold)
        cliff = _nms(raw_cliff, u, v, dx, dy)
        fold = _nms(raw_fold, u, v, fx, fy)
        gx, gy = np.where(fold > 0, fx, dx), np.where(fold > 0, fy, dy)
        weak = geom_eligible & ((cliff >= cfg.depth_jump_weak) | (fold >= cfg.normal_fold_weak_deg))
        strong = geom_eligible & ((cliff >= seed_ratio * cfg.depth_jump_strong) | (fold >= seed_ratio * cfg.normal_fold_strong_deg))
        minimum = max(6, cfg.min_chain_pixels - 2)
        for chain in _chains(weak, strong, minimum - relaxation):
            x, y = chain.T
            z = lifted[y, x]
            cliff_px = geom.depth_jump[y, x] >= cfg.depth_jump_weak
            for span in _runs(cliff_px):
                z[span] = percentile_filter(z[span], percentile=20, size=min(7, len(span)))
            for i in _split_chain(chain, z, cfg.depth_split_rel_dz):
                pixels = (y[i], x[i])
                if len(i) < minimum - (2 if prior is not None and sticky[pixels].any() else 0):
                    continue
                is_cliff = float(np.median(raw_cliff[pixels])) >= cfg.depth_jump_weak
                if not is_cliff and en3x3 is not None:
                    med_fold = float(np.median(raw_fold[pixels]))
                    med_en = float(np.median(en3x3[pixels]))
                    segment = chain[i]
                    arc = np.linalg.norm(np.diff(segment, axis=0), axis=1).sum()
                    tort = arc / max(np.linalg.norm(segment[-1] - segment[0]), 1.)
                    straight = med_fold >= cfg.fold_uncorrob_min_deg and len(i) >= 12 and tort <= 1.24
                    persistent = surface is not None and np.median(surface.fold[pixels]) >= .30
                    if med_en < cfg.fold_photo_corrob_min and not (straight or persistent):
                        continue
                    if not persistent and len(i) <= 18 and tort >= 1.30 and med_fold < 36. and med_en < .135:
                        continue
                strength = np.maximum(cliff[pixels] / cfg.depth_jump_strong,
                                      fold[pixels] / cfg.normal_fold_strong_deg)
                margin = np.maximum(
                    (cliff[pixels] - cfg.depth_jump_weak) / (1.35 * cfg.depth_jump_strong - cfg.depth_jump_weak),
                    (fold[pixels] - cfg.normal_fold_weak_deg) /
                    (1.35 * cfg.normal_fold_strong_deg - cfg.normal_fold_weak_deg))
                salience = _path_salience(.65 * np.median(strength), margin, chain[i], minimum,
                                          prior[pixels] if prior is not None else None)
                paths.append(_StrokePath(_fair_uv(chain[i]), z[i], np.column_stack((gx[pixels], gy[pixels])),
                                         "IS_DEPTH_GEOM", salience, is_cliff,
                                         "cliff" if is_cliff else "fold"))
        if (cfg.selection_mode in ("h7", "expressive")
                and hr is not None and hr.core_net_tree is not None):
            covered = rasterize_image_space_strokes_mask(paths, *shape)
            curves = hr.extract_dynamic_suggestive_contours(view, geom, coverage | covered)
            for curve in curves:
                uv, z, inside = _project_curve(curve, view, p)
                idx = np.flatnonzero(inside)
                x, y = np.rint(uv[idx]).astype(int).T
                inside[idx] &= geom_eligible[y, x] & (np.abs(z[idx] - depth[y, x]) <=
                                                  cfg.depth_split_rel_dz * depth[y, x])
                for run in _runs(inside):
                    for part in _split_chain(uv[run], z[run], cfg.depth_split_rel_dz):
                        i = run[part]
                        if len(i) < 2:
                            continue
                        tangent = np.gradient(uv[i], axis=0)
                        direction = tangent[:, ::-1] * [-1, 1]
                        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
                        x, y = np.rint(uv[i]).astype(int).T
                        salience = _path_salience(curve.ribbon.cole_salience, curve.confidence, uv[i], minimum,
                                                  prior[y, x] if prior is not None else None)
                        paths.append(_StrokePath(uv[i], z[i], direction, "IS_DEPTH_GEOM", salience,
                                                 source="suggestive"))
    backbone_eligible = eligible
    if cfg.enable_flow_appearance and rgb is not None:
        if not select_spans:
            geom_mask = rasterize_image_space_strokes_mask(paths, *shape)
            if geom_mask.any():
                eligible = eligible & (distance_transform_edt(~geom_mask) > 2.2)
        gx, gy = app_gx, app_gy
        energy = _nms(raw_energy, u, v, gx, gy)
        weak = eligible & (energy >= cfg.lab_grad_weak)
        strong = eligible & (energy >= seed_ratio * cfg.lab_grad_strong)
        for chain in _chains(weak, strong, 6 - relaxation):
            x, y = chain.T
            z = depth[y, x]
            for i in _split_chain(chain, z, cfg.depth_split_rel_dz):
                scale = np.clip(z_ref / np.median(z[i]), .75, 1.30)
                pixels = (y[i], x[i])
                minimum = max(6, round(cfg.min_chain_pixels * scale))
                if len(i) < minimum - (2 if prior is not None and sticky[pixels].any() else 0):
                    continue
                luminance = np.median(dl[pixels])
                accent = (cfg.enable_specular_accent and np.median(dark_l[pixels]) >= .50 and
                          np.median(bright[pixels]) >= .80 and
                          np.median(dc[pixels]) < .30 * luminance and luminance >= .10)
                salience = np.median(energy[pixels])
                if not accent:
                    margin = (energy[pixels] - cfg.lab_grad_weak) / (1.35 * cfg.lab_grad_strong - cfg.lab_grad_weak)
                    salience = _path_salience(salience, margin, chain[i], minimum,
                                              prior[pixels] if prior is not None else None)
                elif prior is not None and prior[pixels].mean() < .20:
                    salience *= .62
                layer = "IS_SPECULAR_ACCENT" if accent else "IS_FLOW_APPEARANCE"
                paths.append(_StrokePath(_fair_uv(chain[i]), z[i], np.column_stack((gx[pixels], gy[pixels])),
                                         layer, salience, source="specular" if accent else "appearance"))
    if cfg.enable_clutter_indication and paths:
        major = [p for p in paths if p.is_depth_cliff or len(p.uv) >= 18 or p.salience >= .72]
        major_mask = coverage | rasterize_image_space_strokes_mask(major, *shape)
        density = cv2.GaussianBlur(major_mask.astype(np.float32), (0, 0), sigmaX=7.5)
        indicated = []
        for path in paths:
            if (not path.is_depth_cliff and path.layer != "IS_SPECULAR_ACCENT"
                    and len(path.uv) <= 14 and path.salience < .52):
                x, y = np.rint(path.uv).astype(int).T
                d_loc = float(np.median(density[y, x]))
                if d_loc > .24:
                    continue
                if d_loc > .14:
                    path.salience *= float(np.clip(1. - .55 * (d_loc - .14) / .10, .45, 1.))
            indicated.append(path)
        paths = indicated
    if select_spans:
        paths = select_line_spans(paths, geom, rgb, raw_energy, cfg, stats)
    strokes = result.strokes = _stroke(view, geom, rgb, paths, p)
    if (hr is not None and getattr_static(hr, "is_in_foreground_core", None) is not None
            and len(hr.net.curves) >= 16):
        geom_strokes = [st for st in strokes if st.layer == "IS_DEPTH_GEOM"]
        if geom_strokes:
            vertices = np.concatenate([st.pts_3d for st in geom_strokes])
            inside_core = hr.is_in_foreground_core(vertices, max_dist_p=cfg.fg_core_max_dist_p + 14.,
                                                    hull_margin_p=55.)
            ends = np.cumsum([len(st.pts_3d) for st in geom_strokes])
            rejected = {st.stroke_id for st, mask in zip(geom_strokes, np.split(inside_core, ends[:-1]))
                        if mask.mean() < .50}
            strokes[:] = [st for st in strokes if st.stroke_id not in rejected]
            for index, st in enumerate(strokes):
                st.stroke_id = index
    if cfg.enable_bidirectional_snap and backbone_polylines and strokes:
        stats["snapped_endpoints_to_3d"] = fuse_image_space_endpoints_to_3d_backbone(
            strokes, backbone_polylines, view, geom, cfg)
    raw_soft_ink = None
    if detail_job is not None:
        if cfg.h11_detail_mode and cfg.enable_depth_geom:
            result.soft_detail_geometry = np.maximum(
                raw_cliff / cfg.depth_jump_strong, raw_fold / cfg.normal_fold_strong_deg).clip(0., 1.)
        if surface is None:
            raw_soft_ink, result.soft_detail_dark_rgb = detail_job.result()
        else:
            raw_soft_ink, result.soft_detail_dark_rgb, step_n = detail_job.result()
            from .surface_detail_cues import fuse_detail
            field = fuse_detail(rgb, getattr(geom, "dc_rgb", None), raw_soft_ink, step_n, surface,
                                result.soft_detail_geometry, prior=detail_prior)
            raw_soft_ink = field.fused_ink
            result.tangent_xy = field.tangent_xy
            result.detail_confidence = field.detail_confidence
            result.detail_kind = field.detail_kind
            result.surface_sign = surface.sign
            result.specular_gain = field.specular_gain
        if warp is not None and temporal_state.prev_soft_ink is not None:
            if cfg.h12_field_mode:
                # Preserve history at a measured ridge, and discard it at
                # disocclusions or where the current view supplies no signal.
                history = _sample(temporal_state.prev_soft_ink, *warp)
                mix = np.where(valid_warp, .65*np.clip(raw_soft_ink/.065, 0., 1.), 0.)
                raw_soft_ink += mix*(history-raw_soft_ink)
            else:
                raw_soft_ink = blend(raw_soft_ink, temporal_state.prev_soft_ink).astype(np.float32)
        core_soft = cv2.GaussianBlur((core & (geom.alpha > .48)).astype(np.float32), (0, 0), .7)
        soft_ink = raw_soft_ink * core_soft
        stats["raw_detail_px"] = int((raw_soft_ink >= cfg.soft_detail_eval_thresh).sum())
        stats["foreground_detail_px"] = int((soft_ink >= cfg.soft_detail_eval_thresh).sum())
        if coverage.any():
            t = np.clip((distance - .9) / 1.7, 0., 1.).astype(np.float32)
            if cfg.h12_field_mode:
                # Hard strokes already exclude duplicates. Keep the soft ridge
                # connected as a short static span enters or leaves visibility.
                t = np.where(skirt, t, .76 + .24*np.minimum(distance/1.6, 1.)).astype(np.float32)
            soft_ink *= np.where(same_depth | skirt, t * t * (3. - 2. * t), 1.)
        if cfg.soft_detail_gain != 1.:
            soft_ink = np.clip(soft_ink * cfg.soft_detail_gain, 0., 1.)
        result.h11_detail_mode = cfg.h11_detail_mode
        result.soft_detail_ink = soft_ink
        result.soft_detail_depth = lifted.astype(np.float32, copy=False)
        stats.update(soft_detail_active=1, soft_detail_px=int((soft_ink >= cfg.soft_detail_eval_thresh).sum()))
    if temporal_state is not None:
        _track_strokes(temporal_state, strokes, view, lifted, backbone_eligible, p,
                       raw_cliff, raw_fold, raw_energy, cfg, geom_eligible)
        _remember_frame(temporal_state, view, np.where(valid, lifted, 0.), raw_cliff, raw_fold, raw_energy, strokes, raw_soft_ink)
    for st in strokes:
        stats[st.layer.lower() + "_count"] += 1
        if select_spans and st.origin is not None:
            stats["kept_" + st.origin.source] += 1
            if st.geometry_support is not None:
                stats["reinforced_samples"] += int(np.count_nonzero(st.geometry_support))
    stats["stroke_count"] = len(strokes)
    stats["extract_ms"] = 1000 * (time.perf_counter() - start)
    return result
