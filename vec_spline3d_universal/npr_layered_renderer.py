"""Multi-level NPR surface underpainting (paper grain / RaDe-GS watercolor wash /
3-band cel / blueprint), depth-gated C2 occlusion-halo 3x supersampled stroke
compositor, and infinite-resolution layered variable-width SVG vector exporter.

Strict zero-leakage invariant: surface washes and cel bands are synthesized
exclusively from the 3D `.ply` (`RaDeGSSurfaceModel(..., include_sh=True)`),
never accessing held-out 2D `view.rgb` or `view.edge_mask`.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import cv2
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from .g1_boundary_optimizer import compute_view_dependent_g1_weights
from .horizon_decoupling import SurfaceCoupledHorizonRenderer
from .image_space_line_layer import (
    ImageSpaceLineConfig, ImageSpaceLineLayerResult, TemporalImageSpaceState, drawable_backbone, extract_depth_coupled_image_space_lines,
    background_creases_in_view, remote_crease_centers, _project, _runs, project_3d_backbone_polylines, prune_network_to_g1_g2_backbone,
)
from .multimodal_data import MultiModalView
from .npr_stroke_physics import (
    NetworkSurfaceCues,
    StippleDot2D,
    StrokeChain3D,
    ViewStrokePlan,
    VisibleStrokeRibbon,
    _key_light_world_dir,
    assemble_stroke_chains,
    evaluate_view_stroke_plan,
    precompute_network_surface_cues,
)
from .npr_style_spec import PersonalizedNPRStyleSpec
from .radegs_backend import RaDeGSSurfaceModel, RaDeGeometryBuffer
from .render_eval import render_gaussian_bank
from .schema import COLE_CATEGORIES, CurveNetwork3D, ParametricCurvePrimitive, resolve_safe_path


def _stabilize_dynamic_horizons(state, prims, view, geom_buf, hr, coverage):
    """Match world-space arcs and briefly retain dropped arcs with projected edge support."""
    previous = state.prev_dyn_horizons
    tracked = []
    if previous:
        tree = cKDTree(np.concatenate([pts for _, pts, _, _ in previous]))
        ages = np.concatenate([np.full(len(pts), age) for _, pts, age, _ in previous])
    mask = np.zeros_like(coverage if coverage is not None else geom_buf.depth_jump, dtype=np.uint8)
    for prim in prims:
        pts = prim.evaluate(num_samples=24)[1]
        age = 1
        if previous:
            distance, idx = tree.query(pts)
            matched = distance <= 4.5 * hr.p_med
            if matched.mean() >= .35:
                age += int(np.median(ages[idx[matched]]))
        outer = prim.ribbon.cole_category == "EXTERIOR_SILHOUETTE" and prim.arc_length() >= 38. * hr.p_med
        ramp = (.82, .94, 1.) if outer else (.42, .78, 1.)
        current = deepcopy(prim)
        current.ribbon.cole_salience *= ramp[min(age, 3) - 1]
        tracked.append((current, pts, age, 0))
        uv, _, inside = _project(pts, view)
        for run in _runs(inside):
            cv2.polylines(mask, [np.rint(uv[run]).astype(np.int32)], False, 1, 9)

    if any(age >= 2 and missed < 2 for _, _, age, missed in previous):
        h, w = mask.shape
        guard_border = min(h, w) >= 64 and len(hr.net.curves) >= 16
        silhouette = (geom_buf.alpha > .12) & (geom_buf.alpha < .94)
        support = (maximum_filter(geom_buf.depth_jump, size=7) >= .022) | maximum_filter(silhouette, size=5)
        for prim, pts, age, missed in previous:
            if age < 2 or missed >= 2:
                continue
            uv, _, inside = _project(pts, view)
            if guard_border:
                inside &= ((uv >= 5) & (uv <= [w - 6, h - 6])).all(axis=1)
            if inside.mean() < .50:
                continue
            x, y = np.rint(uv[inside]).astype(int).T
            if mask[y, x].mean() >= .55 or support[y, x].mean() < .40:
                continue
            carried = deepcopy(prim)
            carried.ribbon.cole_salience *= .72
            tracked.append((carried, pts, age, missed + 1))
    state.prev_dyn_horizons = tracked
    return [prim for prim, _, _, _ in tracked]


def _synthesize_paper_canvas(
    h: int,
    w: int,
    paper_rgb: tuple[float, float, float],
    grain_strength: float,
    blueprint_grid: bool = False,
    fg_alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic cold-press / Xuan fiber paper texture or technical blueprint grid."""
    base = np.empty((h, w, 3), dtype=np.float32)
    base[:, :, 0] = float(paper_rgb[0])
    base[:, :, 1] = float(paper_rgb[1])
    base[:, :, 2] = float(paper_rgb[2])

    if grain_strength > 1e-4:
        rng = np.random.default_rng(seed=20261207 + h * 31 + w * 17)
        fine = rng.standard_normal((h, w), dtype=np.float32)
        coarse = cv2.GaussianBlur(fine, (0, 0), sigmaX=3.2) * 2.4
        # Subtle horizontal/vertical laid-paper fiber weave
        y_coord = np.arange(h, dtype=np.float32)[:, None]
        x_coord = np.arange(w, dtype=np.float32)[None, :]
        fiber = 0.25 * np.sin(y_coord * 0.45) + 0.18 * np.cos(x_coord * 0.37)
        tex = (0.45 * fine + 0.40 * coarse + 0.15 * fiber) * float(grain_strength)
        base = np.clip(base + tex[:, :, None], 0.0, 1.0)

    if blueprint_grid:
        # Subtle ISO engineering grid (minor 20px, major 80px)
        minor_mask = np.zeros((h, w), dtype=np.float32)
        major_mask = np.zeros((h, w), dtype=np.float32)
        minor_mask[::20, :] = 1.0
        minor_mask[:, ::20] = 1.0
        major_mask[::80, :] = 1.0
        major_mask[:, ::80] = 1.0
        grid_tint = np.array([0.22, 0.48, 0.72], dtype=np.float32)
        w_grid = np.clip(0.055 * minor_mask + 0.095 * major_mask, 0.0, 0.15)[:, :, None]
        base = (1.0 - w_grid) * base + w_grid * grid_tint[None, None, :]
        if fg_alpha is not None:
            lift = (0.045 * np.clip(fg_alpha, 0.0, 1.0))[:, :, None]
            base = np.clip(base + lift * np.array([0.12, 0.28, 0.45], dtype=np.float32), 0.0, 1.0)

    return base


def _adjust_saturation(rgb: np.ndarray, sat_scale: float) -> np.ndarray:
    lum = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2])[:, :, None]
    return np.clip(lum + float(sat_scale) * (rgb - lum), 0.0, 1.0)


def render_surface_underpainting(
    view: MultiModalView,
    style_spec: PersonalizedNPRStyleSpec,
    geom_buf: RaDeGeometryBuffer,
    *,
    sh_rgb_buf: np.ndarray | None = None,
    rade_sh_model: RaDeGSSurfaceModel | None = None,
) -> np.ndarray:
    """Synthesize `HxWx3` float32 underpainting canvas in `[0, 1]` strictly from 3D `.ply` geometry/SH."""
    h, w = int(view.height), int(view.width)
    mode = style_spec.underpaint_mode

    if mode == "clean_white":
        return _synthesize_paper_canvas(h, w, style_spec.paper_rgb, 0.0)

    if mode == "paper_grain":
        return _synthesize_paper_canvas(h, w, style_spec.paper_rgb, style_spec.paper_grain_strength)

    if mode == "blueprint_dark":
        return _synthesize_paper_canvas(
            h,
            w,
            style_spec.paper_rgb,
            style_spec.paper_grain_strength,
            blueprint_grid=True,
            fg_alpha=geom_buf.alpha,
        )

    paper = _synthesize_paper_canvas(h, w, style_spec.paper_rgb, style_spec.paper_grain_strength)

    if sh_rgb_buf is None and rade_sh_model is not None and rade_sh_model.shs_t is not None:
        bg_v = float(sum(style_spec.paper_rgb) / 3.0)
        sh_rgb_buf, _ = rade_sh_model.render_rgb_and_geometry(
            w2c=view.w2c,
            fx=float(view.fx),
            fy=float(view.fy),
            cx=float(view.cx),
            cy=float(view.cy),
            w=w,
            h=h,
            bg_val=bg_v,
        )

    if sh_rgb_buf is None:
        return paper

    fg = np.clip(geom_buf.alpha, 0.0, 1.0)
    light_dir = _key_light_world_dir(view, style_spec.light_azimuth_deg, style_spec.light_elevation_deg).astype(
        np.float32
    )
    n_world = geom_buf.normal_world
    n_smooth = cv2.GaussianBlur(n_world, (0, 0), sigmaX=1.6)
    n_len = np.linalg.norm(n_smooth, axis=-1, keepdims=True)
    n_smooth = np.where(n_len > 1e-5, n_smooth / np.maximum(n_len, 1e-5), n_world)
    ndotl = np.sum(n_smooth * light_dir[None, None, :], axis=-1)

    if mode == "watercolor_wash":
        # Bilateral abstraction of 3D SH color into broad painterly washes
        wash_rgb = cv2.bilateralFilter(sh_rgb_buf.astype(np.float32), d=9, sigmaColor=0.16, sigmaSpace=9.0)
        wash_rgb = cv2.GaussianBlur(wash_rgb, (0, 0), sigmaX=1.4)
        wash_rgb = _adjust_saturation(wash_rgb, style_spec.wash_saturation)
        # Lift dark glazes so dark ink lines remain high-contrast over watercolor washes
        wash_rgb = 0.30 + 0.70 * wash_rgb

        # Watercolor edge granulation & normal-cavity pooling
        gx = cv2.Sobel(n_smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(n_smooth, cv2.CV_32F, 0, 1, ksize=3)
        curv_pool = np.clip(np.linalg.norm(gx, axis=-1) + np.linalg.norm(gy, axis=-1), 0.0, 1.8) / 1.8
        curv_pool = cv2.GaussianBlur(curv_pool, (0, 0), sigmaX=2.2)
        shadow_pool = 0.55 * (1.0 - np.clip(ndotl, -0.3, 1.0)) * 0.75 + 0.45 * curv_pool
        gran = float(style_spec.wash_edge_granulation) * shadow_pool[:, :, None]
        pigment = np.clip(wash_rgb * (1.0 - 0.32 * gran), 0.12, 1.0)

        # Transparent watercolor glazing onto textured paper inside foreground silhouette
        soft_fg = cv2.GaussianBlur(fg, (0, 0), sigmaX=1.5)[:, :, None]
        eff_op = float(style_spec.wash_opacity) * soft_fg
        glazed = paper * ((1.0 - eff_op) + eff_op * pigment)
        return np.clip(glazed, 0.0, 1.0).astype(np.float32)

    if mode == "cel_3band":
        # Flat anime local color + quantized 3-band normal shading
        flat_rgb = cv2.bilateralFilter(sh_rgb_buf.astype(np.float32), d=9, sigmaColor=0.14, sigmaSpace=8.0)
        flat_rgb = _adjust_saturation(flat_rgb, 1.12)
        # Prevent pure-black local color from swallowing cel ink lines
        flat_rgb = 0.14 + 0.86 * flat_rgb

        lit_val = 0.52 + 0.48 * ndotl
        n_b = max(2, int(style_spec.cel_bands))
        # Smooth-stepped quantized cel bands
        scaled = np.clip(lit_val, 0.0, 1.0) * float(n_b - 1)
        b_floor = np.floor(scaled)
        b_frac = scaled - b_floor
        aa_step = np.clip((b_frac - 0.44) / 0.12, 0.0, 1.0)
        q_band = (b_floor + aa_step) / float(n_b - 1)  # in [0, 1]

        shade_mult = 0.72 + 0.36 * q_band[:, :, None]
        cel_rgb = flat_rgb * shade_mult
        # Subtle cool-lavender anime shadow shift in lowest band
        shadow_w = ((1.0 - q_band) * float(style_spec.cel_shadow_warmth))[:, :, None]
        cool_shadow = np.array([0.78, 0.82, 0.96], dtype=np.float32)[None, None, :]
        cel_rgb = np.clip((1.0 - shadow_w) * cel_rgb + shadow_w * (flat_rgb * cool_shadow), 0.0, 1.0)

        fg_cel = np.clip((fg - 0.25) / 0.55, 0.0, 1.0)[:, :, None]
        out = (1.0 - fg_cel) * paper + fg_cel * cel_rgb
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    return paper


def _ribbon_normals_2d(pts_ss: np.ndarray) -> np.ndarray:
    """Unit 2D normals along supersampled polyline `pts_ss` (`(M, 2)`)."""
    d = np.gradient(pts_ss, axis=0)
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    t = np.where(ln > 1e-5, d / np.maximum(ln, 1e-5), np.array([[1.0, 0.0]], dtype=np.float64))
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def _rasterize_ribbon_onto_canvas(
    comp_ss: np.ndarray,
    underpaint_ss: np.ndarray,
    stroke_z_ss: np.ndarray,
    rib: VisibleStrokeRibbon,
    ss: int,
    p_med: float,
    apply_halo_knockout: bool = False,
) -> None:
    """Rasterize a single variable-width, variable-color/alpha ribbon onto bounded ROI of `comp_ss`."""
    m = len(rib.uv)
    if m < 2:
        return

    h_ss, w_ss_img, _ = comp_ss.shape
    pts_ss = rib.uv * float(ss)
    rad_ss = np.maximum(0.45, 0.5 * rib.width_px * float(ss))
    halo_extra_ss = max(0.0, float(rib.halo_width_px) * float(ss)) if apply_halo_knockout else 0.0
    pad = int(math.ceil(float(np.max(rad_ss)) + halo_extra_ss + 3.0))

    x0 = max(0, int(math.floor(float(np.min(pts_ss[:, 0])))) - pad)
    y0 = max(0, int(math.floor(float(np.min(pts_ss[:, 1])))) - pad)
    x1 = min(w_ss_img, int(math.ceil(float(np.max(pts_ss[:, 0])))) + pad)
    y1 = min(h_ss, int(math.ceil(float(np.max(pts_ss[:, 1])))) + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return

    roi_w = x1 - x0
    roi_h = y1 - y0
    pts_loc = pts_ss - np.array([[float(x0), float(y0)]], dtype=np.float64)
    n2d = _ribbon_normals_2d(pts_loc)
    med_z = float(np.median(rib.depth))

    # 1) Optional depth-gated C2/C1 Occlusion Halo Knockout (restores local underpainting over deeper strokes!)
    if halo_extra_ss > 0.0:
        z_roi = stroke_z_ss[y0:y1, x0:x1]
        deeper_mask = (z_roi < 1e8) & (z_roi > (med_z + 4.5 * p_med))
        if np.any(deeper_mask):
            halo_mask_u8 = np.zeros((roi_h, roi_w), dtype=np.uint8)
            r_h = rad_ss + halo_extra_ss
            left_h = pts_loc + r_h[:, None] * n2d
            right_h = pts_loc - r_h[:, None] * n2d
            poly_h = np.concatenate([left_h, right_h[::-1]], axis=0)
            cv2.fillPoly(halo_mask_u8, [np.rint(poly_h).astype(np.int32)], 255, lineType=cv2.LINE_AA)
            halo_f = cv2.GaussianBlur(halo_mask_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=0.85 * ss)
            # Fade subpixel halos in as the blended width leaves zero.
            strength = 0.92 * min(1.0, halo_extra_ss)
            knock_w = (strength * np.clip(halo_f, 0.0, 1.0) * deeper_mask)[:, :, None]
            comp_roi = comp_ss[y0:y1, x0:x1]
            under_roi = underpaint_ss[y0:y1, x0:x1]
            comp_ss[y0:y1, x0:x1] = (1.0 - knock_w) * comp_roi + knock_w * under_roi

    # 2) Variable-width, variable-color/alpha stroke quad strip rasterization using tight per-span micro-ROIs
    span_step = 4
    alpha_acc = np.zeros((roi_h, roi_w), dtype=np.float32)
    color_acc = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
    z_write = np.full((roi_h, roi_w), 1e9, dtype=np.float32)

    left_pts = pts_loc + rad_ss[:, None] * n2d
    right_pts = pts_loc - rad_ss[:, None] * n2d

    raster_alpha = rib.raster_alpha
    for s_i in range(0, m - 1, span_step):
        e_i = min(m - 1, s_i + span_step)
        sl = slice(s_i, e_i + 1)
        a_mean = float(np.mean(raster_alpha[sl]))
        if a_mean <= 0.02:
            continue
        c_mean = np.mean(rib.rgb[sl], axis=0).astype(np.float32)
        z_mean = float(np.mean(rib.depth[sl]))

        quad = np.concatenate([left_pts[sl], right_pts[sl][::-1]], axis=0)
        r_cap = int(math.ceil(max(float(rad_ss[s_i]), float(rad_ss[e_i])) + 2.0))
        sx0 = max(0, int(math.floor(float(np.min(quad[:, 0])))) - r_cap)
        sy0 = max(0, int(math.floor(float(np.min(quad[:, 1])))) - r_cap)
        sx1 = min(roi_w, int(math.ceil(float(np.max(quad[:, 0])))) + r_cap)
        sy1 = min(roi_h, int(math.ceil(float(np.max(quad[:, 1])))) + r_cap)
        if sx1 - sx0 < 2 or sy1 - sy0 < 2:
            continue

        mask_u8 = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.uint8)
        quad_sub = quad - np.array([[float(sx0), float(sy0)]], dtype=np.float64)
        cv2.fillPoly(mask_u8, [np.rint(quad_sub).astype(np.int32)], 255, lineType=cv2.LINE_AA)
        for cap_k in (s_i, e_i):
            r_int = max(1, int(round(float(rad_ss[cap_k]))))
            cx_i = int(round(float(pts_loc[cap_k, 0]) - sx0))
            cy_i = int(round(float(pts_loc[cap_k, 1]) - sy0))
            cv2.circle(mask_u8, (cx_i, cy_i), r_int, 255, -1, lineType=cv2.LINE_AA)

        cov = (mask_u8.astype(np.float32) * (1.0 / 255.0)) * a_mean
        a_sub = alpha_acc[sy0:sy1, sx0:sx1]
        upd = cov > a_sub
        if np.any(upd):
            a_sub[upd] = cov[upd]
            color_acc[sy0:sy1, sx0:sx1][upd] = c_mean
            if rib.layer_tag != "XRAY_CANONICAL":
                z_sub = z_write[sy0:sy1, sx0:sx1]
                z_sub[upd] = np.minimum(z_sub[upd], z_mean)

    active = alpha_acc > 0.01
    if np.any(active):
        w_b = alpha_acc[:, :, None]
        comp_ss[y0:y1, x0:x1] = (1.0 - w_b) * comp_ss[y0:y1, x0:x1] + w_b * color_acc
        if rib.layer_tag != "XRAY_CANONICAL":
            z_cur = stroke_z_ss[y0:y1, x0:x1]
            z_upd = active & (alpha_acc > 0.25) & (z_write < z_cur)
            z_cur[z_upd] = z_write[z_upd]


def _rasterize_stipples_onto_canvas(
    comp_ss: np.ndarray,
    stroke_z_ss: np.ndarray,
    dots: list[StippleDot2D],
    ss: int,
) -> None:
    if not dots:
        return
    h_ss, w_ss_img, _ = comp_ss.shape
    for d in dots:
        cx_f = d.uv[0] * float(ss)
        cy_f = d.uv[1] * float(ss)
        r_f = max(0.8, d.radius_px * float(ss))
        pad = int(math.ceil(r_f + 2.0))
        x0 = max(0, int(math.floor(cx_f)) - pad)
        y0 = max(0, int(math.floor(cy_f)) - pad)
        x1 = min(w_ss_img, int(math.ceil(cx_f)) + pad)
        y1 = min(h_ss, int(math.ceil(cy_f)) + pad)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        mask_u8 = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        scale_sub = 4
        cv2.circle(
            mask_u8,
            (int(round((cx_f - x0) * scale_sub)), int(round((cy_f - y0) * scale_sub))),
            max(1, int(round(r_f * scale_sub))),
            255,
            -1,
            lineType=cv2.LINE_AA,
            shift=2,
        )
        w_b = ((mask_u8.astype(np.float32) / 255.0) * float(d.alpha))[:, :, None]
        col = np.asarray(d.rgb, dtype=np.float32)[None, None, :]
        comp_ss[y0:y1, x0:x1] = (1.0 - w_b) * comp_ss[y0:y1, x0:x1] + w_b * col
        z_cur = stroke_z_ss[y0:y1, x0:x1]
        hit = mask_u8 > 96
        z_cur[hit] = np.minimum(z_cur[hit], float(d.depth))


def render_personalized_npr_from_plan(
    underpaint_f32: np.ndarray,
    stroke_plan: ViewStrokePlan,
    p_med: float,
    *,
    supersample: int = 3,
) -> np.ndarray:
    """Composite multi-level `ViewStrokePlan` over `underpaint_f32` (`HxWx3` in `[0, 1]`)
    using ordered semantic tiers and depth-gated C2/C1 occlusion halo knockouts.
    """
    ss = max(1, int(supersample))
    h, w, _ = underpaint_f32.shape
    if ss > 1:
        under_ss = cv2.resize(underpaint_f32, (w * ss, h * ss), interpolation=cv2.INTER_LINEAR)
    else:
        under_ss = underpaint_f32.astype(np.float32).copy()

    comp_ss = under_ss.copy()
    stroke_z_ss = np.full((h * ss, w * ss), 1e9, dtype=np.float32)

    # Tier 1: Optional X-Ray occluded canonical dashed construction curves
    for rib in stroke_plan.xray_ribbons:
        _rasterize_ribbon_onto_canvas(comp_ss, under_ss, stroke_z_ss, rib, ss, p_med, apply_halo_knockout=False)

    halo_ids = {id(rib) for rib in stroke_plan.halo_ribbons}
    _rasterize_stipples_onto_canvas(comp_ss, stroke_z_ss, stroke_plan.stipple_dots, ss)
    if stroke_plan.soft_detail_ink is not None and stroke_plan.soft_detail_opacity > .01:
        size = (w * ss, h * ss)
        ink = cv2.resize(stroke_plan.soft_detail_ink, size, interpolation=cv2.INTER_CUBIC)
        weight = np.clip(np.clip(ink, 0., 1.) * stroke_plan.soft_detail_opacity, 0., .96)
        color = np.asarray(stroke_plan.soft_detail_style_rgb, dtype=np.float32)
        if color.mean() <= .5 and stroke_plan.soft_detail_dark_rgb is not None:
            tint = cv2.resize(stroke_plan.soft_detail_dark_rgb, size, interpolation=cv2.INTER_LINEAR)
            if stroke_plan.soft_detail_paper_tint:
                color = .65 * color + .35 * (.45 * tint)
            color = .68 * color + .32 * np.clip(.42 * tint, .03, .45)
        comp_ss += weight[..., None] * (color - comp_ss)
        if stroke_plan.soft_detail_depth is not None:
            z = cv2.resize(stroke_plan.soft_detail_depth, size, interpolation=cv2.INTER_NEAREST)
            np.minimum(stroke_z_ss, z, out=stroke_z_ss, where=(weight > .22) & (z > 0.))
    contours = ("OCCLUDING_CONTOUR", "EXTERIOR_SILHOUETTE")
    layers = ("SHADING_DETAIL_LINE", "MATERIAL_ALBEDO_EDGE", "RIDGE_VALLEY_SUGGESTIVE", "SHARP_CREASE")
    if stroke_plan.image_space_ribbon_count:
        # One back-to-front pass across both sources, retaining semantic order at equal depth.
        ribbons = [r for cat in layers + contours for r in stroke_plan.ribbons_by_category.get(cat, [])]
        ribbons.extend(stroke_plan.glint_ribbons)
        ribbons.sort(key=lambda r: -float(np.median(r.depth)))
    else:
        ribbons = []
        for cat in layers:
            ribbons.extend(sorted(stroke_plan.ribbons_by_category.get(cat, []),
                                  key=lambda r: -float(np.median(r.depth))))
        foreground = [r for cat in contours for r in stroke_plan.ribbons_by_category.get(cat, [])]
        ribbons.extend(sorted(foreground, key=lambda r: -round(float(np.median(r.depth)), 3)))
        ribbons.extend(stroke_plan.glint_ribbons)
    for rib in ribbons:
        if not rib.rasterize:
            continue
        halo = id(rib) in halo_ids or (rib.cole_category in contours and rib.halo_width_px > 0.)
        _rasterize_ribbon_onto_canvas(comp_ss, under_ss, stroke_z_ss, rib, ss, p_med, apply_halo_knockout=halo)

    if ss > 1:
        out = cv2.resize(comp_ss, (w, h), interpolation=cv2.INTER_AREA)
    else:
        out = comp_ss
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _rgb_to_hex(rgb: tuple[float, float, float] | np.ndarray) -> str:
    r = int(np.clip(round(float(rgb[0]) * 255.0), 0, 255))
    g = int(np.clip(round(float(rgb[1]) * 255.0), 0, 255))
    b = int(np.clip(round(float(rgb[2]) * 255.0), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def _smooth_outline_svg_path_d(uv: np.ndarray, half_w: np.ndarray) -> str:
    """Build smooth quadratic-Bezier variable-width closed outline SVG `<path d="...">`."""
    n2d = _ribbon_normals_2d(uv)
    left = uv + half_w[:, None] * n2d
    right = uv - half_w[:, None] * n2d
    ring = np.concatenate([left, right[::-1]], axis=0)
    m = len(ring)
    if m < 4:
        return ""
    parts = [f"M {ring[0, 0]:.2f} {ring[0, 1]:.2f}"]
    for i in range(1, m - 1):
        mx = 0.5 * (ring[i, 0] + ring[i + 1, 0])
        my = 0.5 * (ring[i, 1] + ring[i + 1, 1])
        parts.append(f"Q {ring[i, 0]:.2f} {ring[i, 1]:.2f} {mx:.2f} {my:.2f}")
    parts.append(f"L {ring[-1, 0]:.2f} {ring[-1, 1]:.2f} Z")
    return " ".join(parts)


def export_layered_npr_svg(
    out_svg_path: str | Path,
    stroke_plan: ViewStrokePlan,
    style_spec: PersonalizedNPRStyleSpec,
    *,
    allowed_root: str | Path | None = None,
) -> Path:
    """Export infinite-resolution layered SVG with variable-width smooth outlines grouped by
    Cole C1-C6 semantic layer (`ElementTree` structural XML construction — zero injection risk).
    """
    dest = (
        resolve_safe_path(out_svg_path, allowed_roots=(Path(allowed_root),))
        if allowed_root is not None
        else resolve_safe_path(out_svg_path)
    )
    if dest.suffix.lower() != ".svg":
        raise ValueError(f"SVG export path must end with .svg, got {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    w_str = str(int(stroke_plan.width))
    h_str = str(int(stroke_plan.height))
    svg_el = ET.Element(
        "svg",
        attrib={
            "xmlns": "http://www.w3.org/2000/svg",
            "version": "1.1",
            "width": w_str,
            "height": h_str,
            "viewBox": f"0 0 {w_str} {h_str}",
            "data-scene": str(stroke_plan.scene_name),
            "data-view": str(stroke_plan.view_name),
            "data-style": str(style_spec.name),
        },
    )

    paper_hex = _rgb_to_hex(style_spec.paper_rgb)
    ET.SubElement(
        svg_el,
        "rect",
        attrib={"id": "PAPER_BACKGROUND", "x": "0", "y": "0", "width": w_str, "height": h_str, "fill": paper_hex},
    )

    halo_ids = {id(rib) for rib in stroke_plan.halo_ribbons}

    def provenance(rib):
        attributes = {"data-source": "image_space_depth" if str(rib.role).startswith("IMAGE_SPACE_") else "3d_vector",
                      "data-depth-med": f"{float(np.median(rib.depth)):.4f}"}
        if rib.origin is not None:
            origin = rib.origin
            attributes.update({"data-kind": origin.source, "data-parent": str(origin.parent),
                               "data-span": f"{origin.start} {origin.stop}", "data-selection": origin.decision,
                               "data-welded": " ".join(str(int(x)) for x in rib.snapped_3d_endpoints),
                               "data-rasterized": str(int(rib.rasterize))})
        return attributes

    def _emit_ribbon_group(group_id: str, ribbons: list[VisibleStrokeRibbon], emit_halo: bool = False) -> None:
        g_el = ET.SubElement(svg_el, "g", attrib={"id": group_id})
        for idx, rib in enumerate(ribbons):
            if len(rib.uv) < 2:
                continue
            mean_alpha = float(np.clip(np.mean(rib.alpha), 0.02, 1.0))
            mean_hex = _rgb_to_hex(np.mean(rib.rgb, axis=0))
            half_w = np.maximum(0.18, 0.5 * rib.width_px)

            if (emit_halo or id(rib) in halo_ids) and rib.halo_width_px > 0.0:
                d_halo = _smooth_outline_svg_path_d(rib.uv, half_w + rib.halo_width_px)
                if d_halo:
                    ET.SubElement(
                        g_el,
                        "path",
                        attrib={
                            **provenance(rib),
                            "id": f"{group_id}_halo_{idx}",
                            "d": d_halo,
                            "fill": paper_hex,
                            "fill-opacity": f"{0.88 * min(1.0, 3.0 * rib.halo_width_px):.3f}",
                        },
                    )

            d_main = _smooth_outline_svg_path_d(rib.uv, half_w)
            if d_main:
                ET.SubElement(
                    g_el,
                    "path",
                    attrib={
                        **provenance(rib),
                        "id": f"{group_id}_stroke_{idx}",
                        "data-role": str(rib.role),
                        "d": d_main,
                        "fill": mean_hex,
                        "fill-opacity": f"{mean_alpha:.3f}",
                    },
                )

    if stroke_plan.xray_ribbons:
        _emit_ribbon_group("XRAY_CANONICAL", stroke_plan.xray_ribbons, emit_halo=False)

    g_c6 = ET.SubElement(svg_el, "g", attrib={"id": "C6_SHADING_DETAIL_LINE"})
    for s_idx, dot in enumerate(stroke_plan.stipple_dots):
        ET.SubElement(
            g_c6,
            "circle",
            attrib={
                "id": f"stipple_{s_idx}",
                "cx": f"{dot.uv[0]:.2f}",
                "cy": f"{dot.uv[1]:.2f}",
                "r": f"{max(0.25, dot.radius_px):.2f}",
                "fill": _rgb_to_hex(dot.rgb),
                "fill-opacity": f"{np.clip(dot.alpha, 0.02, 1.0):.3f}",
            },
        )
    for idx_r, rib in enumerate(stroke_plan.ribbons_by_category.get("SHADING_DETAIL_LINE", [])):
        d_s = _smooth_outline_svg_path_d(rib.uv, np.maximum(0.18, 0.5 * rib.width_px))
        if d_s:
            ET.SubElement(
                g_c6,
                "path",
                attrib={
                    **provenance(rib),
                    "id": f"c6_stroke_{idx_r}",
                    "d": d_s,
                    "fill": _rgb_to_hex(np.mean(rib.rgb, axis=0)),
                    "fill-opacity": f"{float(np.clip(np.mean(rib.alpha), 0.02, 1.0)):.3f}",
                },
            )

    def emit_mixed(group, image_group, ribbons):
        projected = [r for r in ribbons if str(r.role).startswith("IMAGE_SPACE_")]
        if projected:
            spatial = [r for r in ribbons if not str(r.role).startswith("IMAGE_SPACE_")]
            if spatial:
                _emit_ribbon_group(group, spatial)
            _emit_ribbon_group(image_group, projected)
        else:
            _emit_ribbon_group(group, ribbons)

    emit_mixed("C5_MATERIAL_ALBEDO_EDGE", "L4_IS_FLOW_APPEARANCE",
               stroke_plan.ribbons_by_category.get("MATERIAL_ALBEDO_EDGE", []))
    emit_mixed("C4_RIDGE_VALLEY_SUGGESTIVE", "L3_IS_DEPTH_GEOM",
               stroke_plan.ribbons_by_category.get("RIDGE_VALLEY_SUGGESTIVE", []))
    _emit_ribbon_group(
        "C3_SHARP_CREASE",
        stroke_plan.ribbons_by_category.get("SHARP_CREASE", []),
    )
    _emit_ribbon_group(
        "C2_OCCLUDING_CONTOUR",
        sorted(
            stroke_plan.ribbons_by_category.get("OCCLUDING_CONTOUR", []),
            key=lambda r: -float(np.median(r.depth)),
        ),
        emit_halo=True,
    )
    _emit_ribbon_group(
        "C1_EXTERIOR_SILHOUETTE",
        sorted(
            stroke_plan.ribbons_by_category.get("EXTERIOR_SILHOUETTE", []),
            key=lambda r: -float(np.median(r.depth)),
        ),
        emit_halo=True,
    )
    if stroke_plan.glint_ribbons:
        emit_mixed("C6_SPECULAR_GLINTS", "L5_IS_SPECULAR_ACCENT", stroke_plan.glint_ribbons)

    xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg_el, encoding="utf-8")
    tmp = NamedTemporaryFile(dir=dest.parent, delete=False)
    try:
        with tmp:
            tmp.write(xml_bytes + b"\n")
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dest


class PersonalizedNPRSceneSession:
    """Reusable scene session caching 3D chains, cavity/albedo cues, and GPU RaDe-GS models
    for fast multi-style rendering, ablations, turntables, and SVG exports (`< 40 ms` style switch).
    """

    def __init__(
        self,
        net: CurveNetwork3D,
        surface_ply_path: str | Path,
        train_views_for_orientation: list[MultiModalView],
        device: torch.device,
        *,
        hor_renderer: SurfaceCoupledHorizonRenderer | None = None,
        enable_sh_underpainting: bool = True,
        hybrid_image_space: bool = False,
        image_space_config: ImageSpaceLineConfig | None = None,
    ) -> None:
        self._temporal_state: TemporalImageSpaceState | None = None
        self._alpha_input_frame = None
        self._weight_frame = None
        self.hybrid_image_space = hybrid_image_space
        self.image_space_config = image_space_config or ImageSpaceLineConfig()
        self.backbone_prune_stats = None
        self._is_cache_key = None
        self._is_cache_result: ImageSpaceLineLayerResult | None = None
        self._is_backbone_lines = []
        self._is_horizons = []
        self._prepared_view = self._prepared_buffers = None
        foreground_support_net = net if hybrid_image_space else None
        if hybrid_image_space:
            net, self.backbone_prune_stats = prune_network_to_g1_g2_backbone(
                net, p_med=net.metadata.get("median_pixel_scale"))
            enable_sh_underpainting = True
            # The renderer owns a network-specific core tree and scale calibration.
            if hor_renderer is not None:
                hor_renderer = copy(hor_renderer)
                hor_renderer.bind_network(net, foreground_support_net)
        self.net = net
        self.device = device
        self.surface_ply_path = resolve_safe_path(surface_ply_path)
        self.hr = (
            hor_renderer
            if hor_renderer is not None
            else SurfaceCoupledHorizonRenderer(
                self.surface_ply_path, net, train_views_for_orientation, device=device,
                foreground_support_net=foreground_support_net,
            )
        )
        if hybrid_image_space:
            # Stroke assembly must use the same splinter guard as the weld target bank.
            net = drawable_backbone(net, self.hr, self.image_space_config)
            self._drawable_backbone = net
            self._remote_creases = (remote_crease_centers(net, self.hr, self.image_space_config)
                                    if self.image_space_config.enable_macro_backbone_mode else {})
            self._hidden_creases = set()
            self.backbone_prune_stats["drawable_curves"] = len(net.curves)
        self.chains: list[StrokeChain3D] = assemble_stroke_chains(net)
        self.cues: NetworkSurfaceCues = precompute_network_surface_cues(
            net=net,
            chains=self.chains,
            surface_ply_path=self.surface_ply_path,
            train_views_for_up=train_views_for_orientation,
        )
        cam_centers = (
            np.stack([v.cam_center for v in train_views_for_orientation], axis=0)
            if train_views_for_orientation
            else None
        )
        self.rade_sh_model: RaDeGSSurfaceModel | None = (
            RaDeGSSurfaceModel(
                ply_path=self.surface_ply_path,
                device=device,
                include_sh=True,
                build_surfel_tree=False,
                orientation_cam_centers=cam_centers,
            )
            if enable_sh_underpainting
            else None
        )
        # Prebuild static non-groove Gaussian coverage bank ONCE per scene (~100x faster multi-style/orbit!)
        non_groove_cats = set(COLE_CATEGORIES) - {"SHADING_DETAIL_LINE"}
        gs_cov = net.to_line_gaussians(color_mode="ink", allowed_cole_categories=non_groove_cats)
        if "primitive_id" in gs_cov and len(gs_cov["primitive_id"]) > 0:
            non_groove_ids = [
                cid
                for cid, c in net.curves.items()
                if not (
                    c.role == "CANONICAL_COAXIAL_ARC"
                    and (c.ribbon is None or c.ribbon.cole_category != "EXTERIOR_SILHOUETTE")
                )
            ]
            keep_cov = np.isin(gs_cov["primitive_id"], non_groove_ids)
            gs_cov = {k: v[keep_cov] for k, v in gs_cov.items() if len(v) == len(keep_cov)}
        self._cached_cov_gs = gs_cov
        self._dyn_cache_geom: RaDeGeometryBuffer | None = None
        self._dyn_cache_view: MultiModalView | None = None
        self._cached_coverage: np.ndarray | None = None
        self._suggestive_cache: list[ParametricCurvePrimitive] | None = None
        self._dyn_cache_prims: list[ParametricCurvePrimitive] = []

    def enable_temporal_stabilization(self, enabled: bool = True) -> None:
        if enabled != (self._temporal_state is not None):
            self._temporal_state = TemporalImageSpaceState() if enabled else None
            self._alpha_input_frame = self._dyn_cache_geom = self._weight_frame = self._is_cache_key = None

    def reset_temporal_state(self) -> None:
        if self._temporal_state is not None:
            self._temporal_state = TemporalImageSpaceState()
        self._alpha_input_frame = self._dyn_cache_geom = self._weight_frame = self._is_cache_key = None

    def _view_weights(self, view, geom):
        state = self._temporal_state
        if state is not None and self._weight_frame is not None:
            if self._weight_frame[0] is view and self._weight_frame[1] is geom:
                return state.prev_view_g1_weights
        weights = compute_view_dependent_g1_weights(self.net, view, geom_b=geom, hr=self.hr)
        if state is not None:
            if self._weight_frame is not None:
                prev = state.prev_view_g1_weights
                weights = {cid: .62 * weight + .38 * prev.get(cid, 0.) for cid, weight in weights.items()}
                weights.update({cid: .38 * w for cid, w in prev.items() if cid not in weights and .38 * w > .02})
            state.prev_view_g1_weights = weights
            self._weight_frame = (view, geom)
        return weights

    def _get_dynamic_horizon_prims(
        self, view: MultiModalView, geom_buf: RaDeGeometryBuffer
    ) -> list[ParametricCurvePrimitive]:
        if self._dyn_cache_geom is geom_buf and self._dyn_cache_view is view:
            return self._dyn_cache_prims
        if not self.net.curves:
            return []
        vis_stat = self.hr.filter_static_bank_for_view(self._cached_cov_gs, view, geom_buf)
        im_stat = render_gaussian_bank(vis_stat, view, device=self.device, bg_val=1.0)
        cov_mask = np.min(im_stat, axis=2) < 0.86
        _, dyn_prims = self.hr.extract_dynamic_horizon_gaussians(
            view,
            geom_buf,
            cov_mask,
            color_mode="ink",
            allowed_cole_categories={"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"},
        )
        self._dyn_cache_geom = geom_buf
        self._dyn_cache_view = view
        self._cached_coverage = cov_mask
        self._suggestive_cache = None
        if self._temporal_state is not None:
            dyn_prims = _stabilize_dynamic_horizons(self._temporal_state, dyn_prims, view, geom_buf,
                                                   self.hr, self._cached_coverage)
        self._dyn_cache_prims = dyn_prims
        return dyn_prims

    def get_image_space_layer(
        self, view: MultiModalView, geom_buf: RaDeGeometryBuffer, sh_rgb_buf: np.ndarray | None
    ) -> ImageSpaceLineLayerResult:
        """Reuse the projection and extraction across styles sharing the rendered buffers."""
        key = self._is_cache_key
        same_geometry = key is not None and key[0] is geom_buf and key[1] is view
        if same_geometry and key[2] is sh_rgb_buf and key[3] == self.image_space_config.selection_mode:
            return self._is_cache_result
        if not same_geometry:
            horizons = []
            stabilize = None
            if self._temporal_state is not None:
                stabilize = partial(_stabilize_dynamic_horizons, self._temporal_state, geom_buf=geom_buf, hr=self.hr)
            selected = self._drawable_backbone
            self._hidden_creases = background_creases_in_view(
                self._remote_creases, self.hr, view, geom_buf, self.image_space_config)
            if self._hidden_creases:
                # Joined foreground chains stay intact in both the raster and welding banks.
                self._hidden_creases = {cid for chain in self.chains
                                        if self._hidden_creases.issuperset(chain.curve_ids)
                                        for cid in chain.curve_ids}
                selected = replace(selected, curves={k: c for k, c in selected.curves.items()
                                                     if k not in self._hidden_creases})
            lines = project_3d_backbone_polylines(
                self.net, self.hr, view, geom_buf, self.device, self.image_space_config,
                horizon_prims=horizons, stabilize_horizons=stabilize, selected_backbone=selected)
        else:
            lines, horizons = self._is_backbone_lines, self._is_horizons
        result = extract_depth_coupled_image_space_lines(
            view, geom_buf, sh_rgb_buf, lines, self.hr, config=self.image_space_config,
            temporal_state=self._temporal_state)
        self._is_backbone_lines, self._is_horizons = lines, horizons
        self._is_cache_key = (geom_buf, view, sh_rgb_buf, self.image_space_config.selection_mode)
        self._is_cache_result = result
        return result

    def prepare_view_buffers(
        self, view: MultiModalView, bg_val: float = 1.0
    ) -> tuple[RaDeGeometryBuffer, np.ndarray | None]:
        """Render pure 3D `.ply` geometry buffer + SH RGB buffer for camera pose `view` (zero `view.rgb` read!)."""
        if self.rade_sh_model is not None and self.rade_sh_model.shs_t is not None:
            sh_rgb, geom = self.rade_sh_model.render_rgb_and_geometry(
                w2c=view.w2c,
                fx=float(view.fx),
                fy=float(view.fy),
                cx=float(view.cx),
                cy=float(view.cy),
                w=int(view.width),
                h=int(view.height),
                bg_val=bg_val,
            )
            return geom, sh_rgb
        return self.hr.render_geometry_buffer(view), None

    def render_view(
        self,
        view: MultiModalView,
        style_spec: PersonalizedNPRStyleSpec,
        *,
        geom_buf: RaDeGeometryBuffer | None = None,
        sh_rgb_buf: np.ndarray | None = None,
        supersample: int = 3,
    ) -> tuple[np.ndarray, ViewStrokePlan]:
        """Render `(image_f32_HxWx3, stroke_plan)` for `view` under `style_spec`."""
        if geom_buf is None and self.hybrid_image_space:
            if self._prepared_view is not view:
                self._prepared_buffers = self.prepare_view_buffers(view)
                self._prepared_view = view
            geom_buf, sh_rgb_buf = self._prepared_buffers
        elif geom_buf is None:
            geom_buf, sh_rgb_buf = self.prepare_view_buffers(
                view, bg_val=float(sum(style_spec.paper_rgb) / 3.0)
            )
        underpaint = render_surface_underpainting(
            view=view,
            style_spec=style_spec,
            geom_buf=geom_buf,
            sh_rgb_buf=sh_rgb_buf,
            rade_sh_model=self.rade_sh_model,
        )
        is_result = None
        if self.hybrid_image_space:
            is_result = self.get_image_space_layer(view, geom_buf, sh_rgb_buf)
            dyn_prims = self._is_horizons
        else:
            dyn_prims = self._get_dynamic_horizon_prims(view, geom_buf)
        if is_result is None and style_spec.level_rules["RIDGE_VALLEY_SUGGESTIVE"].enabled and self.net.curves:
            if self._suggestive_cache is None:
                self._suggestive_cache = self.hr.extract_dynamic_suggestive_contours(
                    view, geom_buf, self._cached_coverage
                )
            dyn_prims = list(dyn_prims) + list(self._suggestive_cache)
        # Multiple styles or supersampling passes at one pose share the previous frame's EMA input.
        state = self._temporal_state
        if state is not None:
            cached = self._alpha_input_frame
            if cached is not None and cached[0] is view and cached[1] is geom_buf:
                state.prev_3d_initialized, state.prev_3d_alpha = cached[2:]
            else:
                self._alpha_input_frame = (view, geom_buf, state.prev_3d_initialized, state.prev_3d_alpha)
        plan = evaluate_view_stroke_plan(
            net=self.net,
            chains=self.chains,
            cues=self.cues,
            view=view,
            hr=self.hr,
            geom_buf=geom_buf,
            style_spec=style_spec,
            device=self.device,
            cached_dyn_prims=dyn_prims,
            image_space_result=is_result,
            hidden_curve_ids=self._hidden_creases if is_result is not None else None,
            temporal_state=self._temporal_state,
            view_g1_weights=self._view_weights(view, geom_buf),
        )
        img_f32 = render_personalized_npr_from_plan(
            underpaint_f32=underpaint,
            stroke_plan=plan,
            p_med=self.cues.p_med,
            supersample=supersample,
        )
        return img_f32, plan
