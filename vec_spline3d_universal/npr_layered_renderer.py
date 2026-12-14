"""Multi-level NPR surface underpainting (paper grain / RaDe-GS watercolor wash /
3-band cel / blueprint), depth-gated C2 occlusion-halo 3x supersampled stroke
compositor, and infinite-resolution layered variable-width SVG vector exporter.

Strict zero-leakage invariant: surface washes and cel bands are synthesized
exclusively from the 3D `.ply` (`RaDeGSSurfaceModel(..., include_sh=True)`),
never accessing held-out 2D `view.rgb` or `view.edge_mask`.
"""

from __future__ import annotations

import base64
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

from .canonical_contract import is_certified_structural_anchor
from .surface_paint_plan import SurfaceTemporalLock, NPRCompositionPlan, emit_surface_svg
from .soft_ink_vectorizer import detail_color
from .g1_boundary_optimizer import compute_view_dependent_g1_weights, prepare_g1_view_samples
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
    gravity_up=(0., 1., 0.),
) -> np.ndarray:
    """Synthesize `HxWx3` float32 underpainting canvas in `[0, 1]` strictly from 3D `.ply` geometry/SH."""
    h, w = int(view.height), int(view.width)
    mode = style_spec.underpaint_mode

    if mode == "clean_white" or style_spec.render_mode == "vector_strict":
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
    light_dir = _key_light_world_dir(view, style_spec.light_azimuth_deg, style_spec.light_elevation_deg,
                                     style_spec.light_space, gravity_up).astype(np.float32)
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
    coverage_paths=None,
) -> None:
    """Rasterize a single variable-width, variable-color/alpha ribbon onto bounded ROI of `comp_ss`."""
    rib.halo_paths = []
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
            # Only knock out the parts backed by a deeper stroke in this view.
            contours, _ = cv2.findContours((knock_w[..., 0] > .38).astype(np.uint8),
                                           cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            rings = ["M" + _path_points((c[:, 0] + [x0+.5, y0+.5]) / ss, .22) + "Z"
                     for c in contours if len(c) >= 3]
            if rings:
                rib.halo_paths.append("".join(rings))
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
    # Batch the repeated five-sample span reductions and ROI bounds. The last
    # span may be shorter. Padding duplicates only affect its bounding box.
    starts = np.arange(0, m - 1, span_step)
    grid = starts[:, None] + np.arange(span_step + 1)
    last_size = m - starts[-1]
    grid = np.minimum(grid, m - 1)
    quads = np.concatenate((left_pts[grid], right_pts[grid[:, ::-1]]), axis=1)
    caps = np.ceil(np.maximum(rad_ss[starts], rad_ss[grid[:, -1]]) + 2.0).astype(int)
    lo = np.maximum(0, np.floor(quads.min(axis=1)).astype(int) - caps[:, None])
    hi = np.minimum([roi_w, roi_h], np.ceil(quads.max(axis=1)).astype(int) + caps[:, None])

    def span_means(values):
        result = values[grid].mean(axis=1)
        if last_size < span_step + 1:
            result[-1] = values[starts[-1] :].mean(axis=0)
        return result

    alphas = span_means(raster_alpha)
    colors = span_means(rib.rgb).astype(np.float32)
    depths = span_means(rib.depth)
    for i, s_i in enumerate(starts):
        e_i = min(m - 1, s_i + span_step)
        a_mean = float(alphas[i])
        if a_mean <= 0.02:
            continue
        c_mean, z_mean = colors[i], float(depths[i])
        quad = quads[i]
        if e_i - s_i < span_step:
            quad = np.concatenate((quad[:last_size], quad[-last_size:]))
        sx0, sy0 = lo[i]
        sx1, sy1 = hi[i]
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
        if coverage_paths is not None:
            coverage_paths[id(rib)] = _coverage_outlines(alpha_acc, color_acc, x0, y0, ss)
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


def _ordered_ribbons(stroke_plan):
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
    return [rib for rib in ribbons if rib.rasterize and len(rib.uv) >= 2]


def render_personalized_npr_from_plan(
    underpaint_f32: np.ndarray,
    stroke_plan: ViewStrokePlan | NPRCompositionPlan,
    p_med: float,
    *,
    supersample: int = 3,
    _coverage_paths=None,
    _ink_only=False,
) -> np.ndarray:
    """Composite multi-level `ViewStrokePlan` over `underpaint_f32` (`HxWx3` in `[0, 1]`)
    using ordered semantic tiers and depth-gated C2/C1 occlusion halo knockouts.
    """
    if isinstance(stroke_plan, NPRCompositionPlan):
        stroke_plan = stroke_plan.stroke_plan
    ss = max(1, int(supersample))
    stroke_plan.supersample = ss
    stroke_plan.pixel_scale = p_med
    if stroke_plan.vector_only:
        from .vector_raster import composite_vectors

        tree = _stroke_svg(stroke_plan, stroke_plan.style_name, stroke_plan.paper_rgb, "vector",
                           paper=stroke_plan.vector_strict and not _ink_only, ink_only=_ink_only)
        # Scale the viewport, leaving the SVG viewBox (and all stroke widths)
        # in native pixel units. Legacy vector plans keep Cairo's native AA.
        factor = ss if stroke_plan.exact_vector_width else 1
        if factor > 1:
            tree.set("width", str(stroke_plan.width*factor))
            tree.set("height", str(stroke_plan.height*factor))
        return composite_vectors(ET.tostring(tree, encoding="utf-8"), underpaint_f32, supersample=factor)
    h, w, _ = underpaint_f32.shape
    if ss > 1:
        under_ss = cv2.resize(underpaint_f32, (w * ss, h * ss), interpolation=cv2.INTER_LINEAR)
    else:
        under_ss = underpaint_f32.astype(np.float32).copy()

    comp_ss = under_ss.copy()
    stroke_z_ss = np.full((h * ss, w * ss), 1e9, dtype=np.float32)

    # Tier 1: Optional X-Ray occluded canonical dashed construction curves
    for rib in stroke_plan.xray_ribbons:
        if not rib.rasterize:
            continue
        _rasterize_ribbon_onto_canvas(comp_ss, under_ss, stroke_z_ss, rib, ss, p_med, apply_halo_knockout=False)

    halo_ids = {id(rib) for rib in stroke_plan.halo_ribbons}
    _rasterize_stipples_onto_canvas(comp_ss, stroke_z_ss, stroke_plan.stipple_dots, ss)
    if stroke_plan.soft_detail_ink is not None and stroke_plan.soft_detail_opacity > .01:
        size = (w * ss, h * ss)
        weight, color = _detail_fields(stroke_plan, size)
        comp_ss += weight[..., None] * (color - comp_ss)
        if stroke_plan.soft_detail_depth is not None:
            z = cv2.resize(stroke_plan.soft_detail_depth, size, interpolation=cv2.INTER_NEAREST)
            np.minimum(stroke_z_ss, z, out=stroke_z_ss, where=(weight > .22) & (z > 0.))
    contours = ("OCCLUDING_CONTOUR", "EXTERIOR_SILHOUETTE")
    for rib in _ordered_ribbons(stroke_plan):
        halo = id(rib) in halo_ids or (rib.cole_category in contours and rib.halo_width_px > 0.)
        _rasterize_ribbon_onto_canvas(comp_ss, under_ss, stroke_z_ss, rib, ss, p_med, apply_halo_knockout=halo,
                                      coverage_paths=_coverage_paths)

    if ss > 1:
        out = cv2.resize(comp_ss, (w, h), interpolation=cv2.INTER_AREA)
    else:
        out = comp_ss
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def render_plan_ink(plan: ViewStrokePlan) -> np.ndarray:
    """Composite on white for a style-aware evaluation without the underpainting."""
    white = np.ones((plan.height, plan.width, 3), np.float32)
    return render_personalized_npr_from_plan(white, plan, plan.pixel_scale, supersample=plan.supersample, _ink_only=True)


def plan_ink_mask(ink_rgb: np.ndarray, threshold: float = 0.24) -> np.ndarray:
    """H8 darkness criterion on the actual 8-bit PNG or rasterized SVG."""
    if np.issubdtype(ink_rgb.dtype, np.floating):
        ink_rgb = (np.clip(ink_rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return ink_rgb.mean(axis=2) <= 255 * (1.0 - threshold)


def _rgb_to_hex(rgb):
    return "#" + "".join(f"{max(0, min(255, round(float(v) * 255))):02x}" for v in rgb)


def _coverage_outlines(alpha, color, x0, y0, ss):
    """Fit two editable opacity bands to the compositor's antialiased quad strip.

    The outer band supplies half the opacity. Source-over on the inner band
    restores the peak without darkening the overlapping region twice.
    """
    peak = float(np.percentile(alpha[alpha > 0.01], 98))
    # Bound temporary allocation for a long diagonal across a large canvas.
    zoom = max(1, min(5, int(math.sqrt(16_000_000 / alpha.size))))
    enlarged = cv2.resize(alpha, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    paths = []
    for level, opacity in ((0.20, peak * 0.5), (0.70, peak / (2.0 - peak))):
        mask = enlarged >= peak * level
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        rings = []
        for c in contours:
            if len(c) < 3:
                continue
            approx = cv2.approxPolyDP(c, 0.10 * zoom * ss, True)
            # Integer tenths keep the two coverage bands compact.
            xy = np.rint(((approx[:, 0] + 0.5) / zoom + [x0, y0]) * (10.0 / ss)).astype(int)
            rings.append("M" + " ".join(f"{x} {y}" for x, y in xy) + "Z")
        if rings:
            ink = color[alpha >= peak * level].mean(axis=0)
            paths.append(
                {
                    "d": "".join(rings),
                    "fill": _rgb_to_hex(ink),
                    "transform": "scale(.1)",
                    "fill-opacity": f"{min(opacity, 1.):.3f}",
                    "fill-rule": "evenodd",
                }
            )
    return paths


def _path_points(points, tolerance=0.14):
    reduced = cv2.approxPolyDP(np.asarray(points, np.float32), tolerance, False)
    return " ".join(f"{x:.1f} {y:.1f}" for x, y in reduced[:, 0])


def _outline(uv, radius, normal, *, drafting=False):
    """Douglas-Peucker on both offsets preserves tapers even on straight centerlines."""
    left = uv + radius[:, None] * normal
    right = uv - radius[:, None] * normal

    def cap(r, pt):
        # Use butt ends on subpixel drafting lines. The two SVG engines
        # flatten tiny semicircular caps differently at native resolution.
        if drafting and r <= .5:
            return f"L{pt[0]:.1f} {pt[1]:.1f}"
        return f"A{r:.2f} {r:.2f} 0 0 0 {pt[0]:.1f} {pt[1]:.1f}"

    return (
        f"M{_path_points(left)}{cap(radius[-1], right[-1])}"
        f"L{_path_points(right[::-1])}{cap(radius[0], left[0])}Z"
    )


def _detail_rgba(plan, ss):
    """Premultiply before filtering so transparent pixels cannot bleed color."""
    size = (plan.width, plan.height)
    weight, color = _detail_fields(plan, (size[0] * ss, size[1] * ss))
    rgb = cv2.resize(weight[..., None] * color, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
    rgb /= np.maximum(alpha[..., None], 1e-8)
    bgra = np.rint(np.dstack((rgb[..., ::-1], alpha)) * 255).clip(0, 255).astype(np.uint8)
    bgra[bgra[..., 3] == 0] = 0
    return bgra


def _detail_fields(plan, size):
    ink = cv2.resize(plan.soft_detail_ink, size, interpolation=cv2.INTER_CUBIC)
    weight = np.clip(np.clip(ink, 0.0, 1.0) * plan.soft_detail_opacity, 0.0, 0.96)
    tint = plan.soft_detail_dark_rgb
    if tint is not None and np.mean(plan.soft_detail_style_rgb) <= 0.5:
        tint = cv2.resize(tint, size, interpolation=cv2.INTER_LINEAR)
    return weight, detail_color(plan.soft_detail_style_rgb, tint, plan.soft_detail_paper_tint)


def _svg_layer(rib):
    if rib.layer_tag in {"SURFACE_HIGHLIGHT", "CALLIGRAPHY_BRISTLE"}:
        return rib.layer_tag
    if rib.layer_tag.startswith("IS_") and rib.layer_tag != "IS_SOFT_DETAIL":
        return {
            "IS_DEPTH_GEOM": "L3_IS_DEPTH_GEOM",
            "IS_FLOW_APPEARANCE": "L4_IS_FLOW_APPEARANCE",
            "IS_SPECULAR_ACCENT": "L5_IS_SPECULAR_ACCENT",
        }[rib.layer_tag]
    return {
        "EXTERIOR_SILHOUETTE": "C1_EXTERIOR_SILHOUETTE",
        "OCCLUDING_CONTOUR": "C2_OCCLUDING_CONTOUR",
        "SHARP_CREASE": "C3_SHARP_CREASE",
        "RIDGE_VALLEY_SUGGESTIVE": "C4_RIDGE_VALLEY_SUGGESTIVE",
        "MATERIAL_ALBEDO_EDGE": "C5_MATERIAL_ALBEDO_EDGE",
        "SHADING_DETAIL_LINE": "C6_SHADING_DETAIL_LINE",
    }[rib.cole_category]


def _emit_ink(group, rib, attributes, ss, *, detail=False, exact=False, graphic=False, drafting=False):
    if not rib.rasterize or len(rib.uv) < 2:
        return
    # Pixel centers in OpenCV are integral; SVG addresses the corner. The
    # continuous field is sampled at native resolution, quads at supersample.
    uv = rib.uv + (0.5 if detail or exact else 0.5 / ss)
    radius = 0.5 * rib.width_px
    if exact:
        # Half-pixel drafting hairlines at low opacity can disappear under
        # native SVG antialiasing. Preserve a 0.7 px footprint on blueprints.
        floor = .35 if drafting else (.06 if graphic else .25)
        radius = np.maximum(floor, radius)
    elif not detail:
        # Inclusive fillPoly edges plus the LINE_AA fringe.
        radius = np.maximum(0.45 / ss, radius) + 0.80 / ss
    normal = _ribbon_normals_2d(uv)
    alpha = rib.raster_alpha
    cuts = [0]
    # Split only where the change in wash is visible, tracking the four-sample
    # compositor spans. Avoid an entire ribbon inheriting one dark endpoint.
    if np.ptp(alpha) > 0.12 or np.max(np.ptp(rib.rgb, axis=0)) > 0.10:
        for i in range(2 if detail else 4, len(uv) - 1, 2 if detail else 4):
            if abs(alpha[i] - alpha[cuts[-1]]) > 0.105 or np.max(abs(rib.rgb[i] - rib.rgb[cuts[-1]])) > 0.1:
                cuts.append(i)
    cuts.append(len(uv) - 1)
    for a, b in zip(cuts, cuts[1:]):
        sl = slice(a, b + 1)
        opacity = float(np.mean(alpha[sl]))
        if opacity <= 0.02:
            continue
        if rib.soft_ink_gain is not None:
            # Preserve the editable base wash independently of overlap attenuation.
            base = float(np.mean(rib.alpha[sl]))
            attributes = {**attributes, "opacity": f"{min(1., opacity/base):.4f}"}
            opacity = base
        color = rib.rgb[sl].mean(axis=0)
        if graphic:
            # Stabilize half-byte ties (e.g. 0.10 * 255) across span lengths.
            color = np.round(color, 10)
        ET.SubElement(
            group,
            "path",
            {
                **attributes,
                "d": _outline(uv[sl], radius[sl], normal[sl], drafting=drafting),
                "fill": _rgb_to_hex(color),
                "fill-opacity": f"{min(1., opacity):.3f}",
            },
        )


def export_layered_npr_svg(
    out_svg_path: str | Path,
    stroke_plan: ViewStrokePlan | NPRCompositionPlan,
    style_spec: PersonalizedNPRStyleSpec,
    *,
    allowed_root: str | Path | None = None,
    svg_mode: str = "vector",
) -> Path:
    """Write editable strokes, optionally retaining continuous ink as a lossless image."""
    if svg_mode not in ("vector", "hybrid_raster"):
        raise ValueError(f"Unsupported SVG mode: {svg_mode}")
    dest = (
        resolve_safe_path(out_svg_path, allowed_roots=(Path(allowed_root),))
        if allowed_root is not None
        else resolve_safe_path(out_svg_path)
    )
    if dest.suffix.lower() != ".svg":
        raise ValueError(f"SVG export path must end with .svg, got {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(stroke_plan, NPRCompositionPlan):
        stroke_plan = stroke_plan.stroke_plan
    if style_spec.render_mode == "vector_strict":
        svg_mode = "vector"
    svg_el = _stroke_svg(stroke_plan, style_spec.name, style_spec.paper_rgb, svg_mode)
    xml_bytes = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg_el, encoding="utf-8")
    tmp = NamedTemporaryFile(dir=dest.parent, delete=False)
    try:
        with tmp:
            tmp.write(xml_bytes + b"\n")
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dest


def _vector_halos(plan, ribbons):
    """Compute depth knockouts without painting the legacy soft ink field."""
    ss = plan.supersample
    z = np.full((plan.height*ss, plan.width*ss), 1e9, np.float32)
    halos = {id(r) for r in plan.halo_ribbons}
    for rib in [*plan.soft_detail_ribbons, *ribbons]:
        rib.halo_paths = []
        if not rib.rasterize or len(rib.uv) < 2:
            continue
        # Use the same offset outlines as the SVG. This depth buffer is only
        # used to decide where to insert paper knockouts in painter order.
        detail = rib.layer_tag == "IS_SOFT_DETAIL"
        pts = rib.uv*ss + (.5*ss if detail or plan.exact_vector_width else .5)
        normal = _ribbon_normals_2d(pts)
        radius = .5*rib.width_px*ss
        if plan.exact_vector_width:
            radius = np.maximum(.25*ss, radius)
        elif not detail:
            radius = np.maximum(.45, radius)+.8
        depth = float(np.median(rib.depth))
        halo = rib.halo_width_px*ss
        if halo > 0 and (id(rib) in halos or rib.cole_category in ("OCCLUDING_CONTOUR", "EXTERIOR_SILHOUETTE")):
            delta = (radius+halo)[:, None]*normal
            poly = np.rint(np.concatenate((pts+delta, (pts-delta)[::-1]))).astype(np.int32)
            x, y, w, h = cv2.boundingRect(poly)
            x0, y0 = max(0, x), max(0, y)
            region = z[y0:max(0, y+h), x0:max(0, x+w)]
            if region.size:
                mask = np.zeros_like(region, np.uint8)
                cv2.fillPoly(mask, [poly], 1, offset=(-x0, -y0))
                mask &= (region < 1e8) & (region > depth + 4.5*plan.pixel_scale)
                contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                rings = ["M"+_path_points((c[:, 0]+[x0+.5, y0+.5])/ss, .22)+"Z"
                         for c in contours if len(c) >= 3]
                if rings:
                    rib.halo_paths.append("".join(rings))
        if rib.raster_alpha.max() > .22:
            delta = radius[:, None]*normal
            poly = np.rint(np.concatenate((pts+delta, (pts-delta)[::-1]))).astype(np.int32)
            cv2.fillPoly(z, [poly], depth)


def _stroke_svg(stroke_plan, style_name, paper_rgb, svg_mode, *, paper=True, ink_only=False):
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
            "data-style": str(style_name),
        },
    )

    paper_hex = _rgb_to_hex(paper_rgb)
    if paper:
        ET.SubElement(
            svg_el,
            "rect",
            attrib={"id": "PAPER_BACKGROUND", "x": "0", "y": "0", "width": w_str, "height": h_str, "fill": paper_hex},
        )

        if stroke_plan.blueprint_grid:
            grid = ET.SubElement(svg_el, "g", id="PAPER_GRID", stroke="#387ab8", fill="none")
            for major, opacity in ((False, ".055"), (True, ".15")):
                lines = [f"M{x+.5} 0V{h_str}" for x in range(0, stroke_plan.width, 20) if (x % 80 == 0) == major]
                lines += [f"M0 {y+.5}H{w_str}" for y in range(0, stroke_plan.height, 20) if (y % 80 == 0) == major]
                ET.SubElement(grid, "path", d="".join(lines), opacity=opacity)

    if stroke_plan.surface_paint_plan is not None and not ink_only:
        emit_surface_svg(svg_el, stroke_plan.surface_paint_plan, _rgb_to_hex)

    def provenance(rib):
        attributes = {
            "data-source": "image_space_depth" if str(rib.role).startswith("IMAGE_SPACE_") else "3d_vector",
            "data-depth-med": f"{float(np.median(rib.depth)):.4f}",
        }
        if str(rib.role).startswith("IMAGE_SPACE_"):
            attributes["data-rasterized"] = str(int(rib.rasterize))
        if rib.physical_kind:
            attributes["data-physical-kind"] = rib.physical_kind
            attributes["data-surface-sign"] = f"{rib.surface_sign:.3f}"
        if rib.boundary_role:
            attributes["data-boundary-role"] = rib.boundary_role
        if rib.origin is not None:
            origin = rib.origin
            attributes.update(
                {
                    "data-kind": origin.source,
                    "data-parent": str(origin.parent),
                    "data-span": f"{origin.start} {origin.stop}",
                    "data-selection": origin.decision,
                    "data-welded": " ".join(str(int(x)) for x in rib.snapped_3d_endpoints),
                }
            )
        return attributes

    ss = stroke_plan.supersample
    ribbons = _ordered_ribbons(stroke_plan)
    if stroke_plan.vector_only:
        svg_mode = "vector"
    coverage = {} if svg_mode == "hybrid_raster" else None
    # Standalone plans may not have passed through the compositor yet. Reuse
    # its depth tests instead of erasing co-depth intersections with paper.
    if stroke_plan.vector_only:
        _vector_halos(stroke_plan, ribbons)
    elif coverage is not None or any(r.halo_width_px and r.halo_paths is None for r in ribbons):
        white = np.ones((stroke_plan.height, stroke_plan.width, 3), np.float32)
        render_personalized_npr_from_plan(
            white, stroke_plan, stroke_plan.pixel_scale, supersample=ss, _coverage_paths=coverage
        )
    if stroke_plan.xray_ribbons:
        group = ET.SubElement(svg_el, "g", id="XRAY_CANONICAL")
        for rib in stroke_plan.xray_ribbons:
            if rib.rasterize:
                _emit_ink(group, rib, provenance(rib), ss, exact=stroke_plan.exact_vector_width,
                          drafting=stroke_plan.blueprint_grid)

    shading = ET.SubElement(svg_el, "g", id="C6_SHADING_DETAIL_LINE")
    for dot in stroke_plan.stipple_dots:
        ET.SubElement(
            shading,
            "circle",
            cx=f"{dot.uv[0]+.5/ss:.2f}",
            cy=f"{dot.uv[1]+.5/ss:.2f}",
            r=f"{max(.8/ss, dot.radius_px):.2f}",
            fill=_rgb_to_hex(dot.rgb),
            **{"fill-opacity": f"{dot.alpha:.3f}"},
        )

    if stroke_plan.expressive_mode:
        ribbons = [*stroke_plan.soft_detail_ribbons, *ribbons]
        ribbons.sort(key=lambda r: r.layer_tag == "SURFACE_HIGHLIGHT")
    elif stroke_plan.soft_detail_ink is not None and stroke_plan.soft_detail_opacity > 0.01:
        if svg_mode == "hybrid_raster":
            group = ET.SubElement(svg_el, "g", id="L4_IS_SOFT_DETAIL_RASTER")
            _, data = cv2.imencode(".png", _detail_rgba(stroke_plan, ss))
            svg_el.set("xmlns:xlink", "http://www.w3.org/1999/xlink")
            ET.SubElement(
                group,
                "image",
                width=w_str,
                height=h_str,
                **{"xlink:href": "data:image/png;base64," + base64.b64encode(data).decode("ascii")},
            )
        else:
            group = ET.SubElement(svg_el, "g", id="L4_IS_SOFT_DETAIL")
            for rib in stroke_plan.soft_detail_ribbons:
                _emit_ink(group, rib, {}, ss, detail=True, exact=stroke_plan.exact_vector_width)

    # A semantic layer may recur at several depths. Preserve painter order
    # with unique group IDs instead of sorting all paths back into categories.
    counts = {"C6_SHADING_DETAIL_LINE": 1}
    previous = None
    glints = {id(rib) for rib in stroke_plan.glint_ribbons}
    for rib in ribbons:
        layer = (
            "C6_SPECULAR_GLINTS" if id(rib) in glints and not rib.layer_tag.startswith("IS_") else _svg_layer(rib)
        )
        if layer != previous:
            n = counts.get(layer, 0)
            group = ET.SubElement(svg_el, "g", id=layer if not n else f"{layer}_{n}")
            counts[layer] = n + 1
            previous = layer
        for path in rib.halo_paths or ():
            ET.SubElement(group, "path", d=path, fill=paper_hex, **{"fill-opacity": ".85", "fill-rule": "evenodd"})
        attributes = {**provenance(rib), "data-role": str(rib.role)}
        if coverage is None:
            _emit_ink(group, rib, attributes, ss, detail=rib.layer_tag == "IS_SOFT_DETAIL",
                      exact=stroke_plan.exact_vector_width, graphic=stroke_plan.surface_paint_plan is not None,
                      drafting=stroke_plan.blueprint_grid)
        else:
            for band in coverage.get(id(rib), ()):
                ET.SubElement(group, "path", {**attributes, **band})

    return svg_el


class PersonalizedNPRSceneSession:
    """Reusable scene session caching 3D chains, cavity/albedo cues, and GPU RaDe-GS models
    for multi-style rendering, ablations, turntables, and SVG exports.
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
        detail_field=None,
    ) -> None:
        self._temporal_state: TemporalImageSpaceState | None = None
        self._alpha_input_frame = None
        self._weight_frame = None
        self.hybrid_image_space = hybrid_image_space
        self.image_space_config = image_space_config or ImageSpaceLineConfig()
        self.detail_projector = None
        if detail_field is not None:
            from .detail_surfel_projection import DetailSurfelProjector
            from .multiview_detail_field import training_hash
            digest = training_hash(train_views_for_orientation)
            if detail_field.training_camera_hash != digest or net.metadata.get("training_camera_hash") != digest:
                raise ValueError("Training camera manifest mismatch")
            if not hybrid_image_space or not self.image_space_config.h12_field_mode:
                raise ValueError("A detail field requires H12 hybrid mode")
            self.detail_projector = DetailSurfelProjector(detail_field, device)
        self.backbone_prune_stats = None
        self._is_cache_key = None
        self._is_cache_result: ImageSpaceLineLayerResult | None = None
        self._is_backbone_lines = []
        self._is_horizons = []
        self._prepared_view = self._prepared_buffers = None
        foreground_support_net = net if hybrid_image_space else None
        if hybrid_image_space:
            net, self.backbone_prune_stats = prune_network_to_g1_g2_backbone(
                net, p_med=net.metadata.get("median_pixel_scale"),
                h12_field_mode=self.image_space_config.h12_field_mode,
                promote_architectural_frames=self.image_space_config.promote_architectural_frames)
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
            self.backbone_prune_stats["drawable_canonical_curves"] = sum(
                is_certified_structural_anchor(c) for c in net.curves.values())
        self._weight_samples = prepare_g1_view_samples(self.net, net) if hybrid_image_space else None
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
        categories = None if hybrid_image_space else set(COLE_CATEGORIES) - {"SHADING_DETAIL_LINE"}
        gs_cov = net.to_line_gaussians(color_mode="ink", allowed_cole_categories=categories)
        if hybrid_image_space:
            # Weld targets include canonical arcs. Keep original sample order.
            gs_cov["sample_index"] = np.arange(len(gs_cov["means"]))
        elif "primitive_id" in gs_cov and len(gs_cov["primitive_id"]) > 0:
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
        weights = compute_view_dependent_g1_weights(
            self.net, view, geom_b=geom, hr=self.hr, samples=getattr(self, "_weight_samples", None))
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
        config_key = (self.image_space_config.selection_mode, self.image_space_config.h11_detail_mode,
                      self.image_space_config.soft_detail_gain, self.image_space_config.multimodal_detail)
        if same_geometry and key[2] is sh_rgb_buf and key[3] == config_key:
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
                horizon_prims=horizons, stabilize_horizons=stabilize, selected_backbone=selected,
                static_bank=self._cached_cov_gs if selected is self._drawable_backbone else None)
        else:
            lines, horizons = self._is_backbone_lines, self._is_horizons
        projection = self.detail_projector.project(view, geom_buf, return_channels=True) if self.detail_projector else None
        result = extract_depth_coupled_image_space_lines(
            view, geom_buf, sh_rgb_buf, lines, self.hr, config=self.image_space_config,
            detail_prior=projection[:2] if projection else None,
            temporal_state=self._temporal_state)
        if projection:
            result.surfel_channels = projection[2]
        self._is_backbone_lines, self._is_horizons = lines, horizons
        self._is_cache_key = (geom_buf, view, sh_rgb_buf, config_key)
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
            cfg = self.image_space_config
            if self.hybrid_image_space and cfg.h11_detail_mode and cfg.multimodal_detail and cfg.enable_soft_c2l50_detail:
                geom.dc_rgb = self.rade_sh_model.render_dc_rgb(view, bg_val)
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
        surface_temporal_lock: SurfaceTemporalLock | None = None,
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
            gravity_up=self.cues.gravity_up,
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
            sh_rgb_buf=sh_rgb_buf,
            style_spec=style_spec,
            device=self.device,
            cached_dyn_prims=dyn_prims,
            image_space_result=is_result,
            surface_temporal_lock=surface_temporal_lock,
            hidden_curve_ids=self._hidden_creases if is_result is not None else None,
            temporal_state=self._temporal_state,
            view_g1_weights=self._view_weights(view, geom_buf),
        )
        img_f32 = render_personalized_npr_from_plan(
            underpaint_f32=underpaint,
            stroke_plan=NPRCompositionPlan(plan),
            p_med=self.cues.p_med,
            supersample=supersample,
        )
        return img_f32, plan
