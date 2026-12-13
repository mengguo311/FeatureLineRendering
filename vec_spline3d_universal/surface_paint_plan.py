"""Camera-conditioned paint geometry. Coordinates are in SVG viewport pixels."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

if TYPE_CHECKING:
    from .npr_stroke_physics import ViewStrokePlan

RGB = tuple[float, float, float]


@dataclass
class VectorPolygonShape:
    rings: list[np.ndarray]
    fill_rgb: RGB
    fill_opacity: float
    layer_id: str
    offset_xy: tuple[float, float] = (0., 0.)
    clip_to_fg: bool = False
    stroke_width_px: float = 0.


@dataclass
class VectorHalftoneSpec:
    rings: list[np.ndarray]
    ink_rgb: RGB
    opacity: float
    dot_spacing_px: float
    dot_radius_px: float
    angle_deg: float
    offset_xy: tuple[float, float] = (0., 0.)


@dataclass
class SurfacePaintPlan:
    mode: str
    fg_clip_rings: list[np.ndarray] = field(default_factory=list)
    shapes: list[VectorPolygonShape] = field(default_factory=list)
    halftones: list[VectorHalftoneSpec] = field(default_factory=list)
    shadow_mask: np.ndarray | None = None
    shadow_fg_fraction: float = 0.
    fg_mask: np.ndarray | None = None

    @property
    def region_count(self):
        return len(self.shapes)

    @property
    def halftone_count(self):
        return len(self.halftones)


@dataclass
class NPRCompositionPlan:
    stroke_plan: ViewStrokePlan
    surface_plan: SurfacePaintPlan | None = None

    def __post_init__(self):
        if self.surface_plan is None:
            self.surface_plan = self.stroke_plan.surface_paint_plan
        else:
            self.stroke_plan.surface_paint_plan = self.surface_plan


def polygon_regions(mask, scale=1., min_area_px=24., smooth=1., *, pixel_edges=False):
    """Yield one outer contour and its direct holes. CCOMP promotes nested islands."""
    cells = mask.astype(np.uint8)
    if pixel_edges:
        # Contours normally follow pixel centers, leaving a full pixel between
        # labels. Trace the corners of each cell so the two sides meet.
        cells = cv2.dilate(cv2.copyMakeBorder(cells, 0, 1, 0, 1, cv2.BORDER_CONSTANT),
                           np.ones((2, 2), np.uint8))
    contours, tree = cv2.findContours(cells, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if tree is None:
        return

    def ring(c):
        points = gaussian_filter1d(c[:, 0].astype(np.float32), max(.35, smooth*scale), axis=0, mode="wrap")
        return cv2.approxPolyDP(points, .85*scale, True)[:, 0] + (0. if pixel_edges else .5)

    for i, (_, _, child, parent) in enumerate(tree[0]):
        if parent >= 0 or cv2.contourArea(contours[i]) < min_area_px:
            continue
        outer = ring(contours[i])
        if len(outer) < 3:
            continue
        rings = [outer]
        while child >= 0:
            if cv2.contourArea(contours[child]) >= min(10.*scale**2, min_area_px):
                hole = ring(contours[child])
                if len(hole) >= 3:
                    rings.append(hole)
            child = tree[0, child, 0]
        yield rings


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), max(.4, sigma))


def _smooth(a, fg, sigma):
    # Normalized convolution keeps background colors and depth out of edge pixels.
    weight = fg.astype(np.float32)
    den = np.maximum(_blur(weight, sigma), 1e-6)
    if a.ndim == 3:
        weight, den = weight[..., None], den[..., None]
    return _blur(np.nan_to_num(a.astype(np.float32))*weight, sigma)/den


def surface_lighting(geom, fg, light_dir, scale):
    normals = getattr(geom, "normal_world", None)
    if normals is None:
        return np.full(fg.shape, .5, np.float32)
    n = _smooth(normals, fg, 2.2*scale)
    return ((n @ np.asarray(light_dir, np.float32)) /
            np.maximum(1e-6, np.linalg.norm(n, axis=2))).clip(-1., 1.)


def _palette(rgb, fg, k):
    """Fit Lab centers on a bounded sample, then classify the full foreground."""
    lab = cv2.cvtColor(np.rint(255*rgb).astype(np.uint8), cv2.COLOR_RGB2Lab)
    ids = np.flatnonzero(fg)
    pixels = np.take(lab.reshape(-1, 3), ids, axis=0).astype(np.float32)
    samples = pixels[::max(1, int(np.ceil(len(pixels)/4096)))].copy()
    cv2.setRNGSeed(139)
    _, _, centers = cv2.kmeans(samples, min(len(samples), k), None,
                              (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 16, .3),
                              1, cv2.KMEANS_PP_CENTERS)
    centers = centers[centers[:, 0].argsort()]
    # Batch distance avoids allocating an H x W x K x 3 tensor.
    _, nearest = cv2.batchDistance(pixels, centers, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)
    labels = np.zeros(fg.shape, np.uint8)
    labels.ravel()[ids] = nearest[:, 0]
    median = cv2.medianBlur(labels, 5)
    interior = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8))
    cv2.copyTo(median, interior, labels)
    colors = cv2.cvtColor(centers.round().astype(np.uint8)[None], cv2.COLOR_Lab2RGB)[0]/255.
    return labels, colors


def build_surface_paint_plan(style, geom, owner, ndotl, scale=1., *, sh_rgb_buf=None, image_space_result=None):
    mode = style.surface_paint_mode
    plan = SurfacePaintPlan(mode)
    if mode == "none" or not owner.fg.any():
        return plan
    dc = getattr(geom, "dc_rgb", None)
    if dc is None:
        dc = sh_rgb_buf
    if dc is None:
        dc = np.full((*owner.fg.shape, 3), .5, np.float32)
    fg = np.asarray(owner.fg, dtype=bool)
    plan.fg_mask = fg
    area = scale**2
    plan.fg_clip_rings = [r for rings in polygon_regions(fg, scale, 6*area) for r in rings]
    rgb = np.where(fg[..., None], np.nan_to_num(dc).clip(0., 1.), -2.).astype(np.float32)
    rgb = cv2.bilateralFilter(rgb, 9, .22, 5.).clip(0., 1.)
    lum = rgb @ np.array([.299, .587, .114], np.float32)

    def add(mask, color, opacity, layer, minimum=26, smooth=1., offset=(0., 0.), clip=True):
        for rings in polygon_regions(mask & fg, scale, minimum*area, smooth):
            plan.shapes.append(VectorPolygonShape(rings, tuple(color), opacity, layer, offset, clip))

    def top(score, fraction):
        # A weak directional gradient breaks ties on perfectly planar surfaces.
        y, x = np.indices(fg.shape, dtype=np.float32)
        ranked = score.astype(float) + .0001*(x/fg.shape[1]+.3*y/fg.shape[0])
        return fg & (ranked >= np.quantile(ranked[fg], 1.-fraction))

    if mode in ("noir_shadow_mass", "sumi_soft_wash"):
        z = geom.depth
        cavity = ((z-_smooth(z, fg, 6*scale))/np.maximum(.012*z, 1e-5)).clip(0., 1.)
        for source, key in (("detail_kind", "geom_valley"), ("surfel_channels", "valley")):
            cue = (getattr(image_space_result, source, None) or {}).get(key)
            if cue is not None:
                cavity = np.maximum(cavity, cv2.dilate(cue.astype(np.float32), None))
        if mode == "noir_shadow_mass":
            score = _smooth(1.-ndotl + .58*cavity + .18*(1.-lum), fg, 1.5*scale)
            size = 2*max(1, round(2*scale))+1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            target = style.noir_shadow_target_frac
            mask = cv2.morphologyEx(top(score, target).astype(np.uint8), cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel).astype(bool) & fg
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            mask &= (stats[:, cv2.CC_STAT_AREA] >= 36*area)[labels]
            plan.shadow_mask = mask
            plan.shadow_fg_fraction = float(mask[fg].mean())
            add(mask, (.04, .04, .05), 1., "NOIR_MASS", 30)
        else:
            score = _smooth(1.-ndotl + .35*cavity + .68*(1.-lum), fg, 10.*scale)
            # Reserve extra paper for ink where narrow forms are mostly edges.
            distance = getattr(owner, "fg_dt", None)
            if distance is None:
                distance = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
            pool = .37 * max(.33, np.mean(distance[fg] > 5.*scale))
            for j, (frac, opacity) in enumerate(((pool, .14), (.5*pool, .32))):
                add(top(score, frac), (.10, .10, .11), opacity, f"SUMI_{j}", 260, 3.)
    elif mode == "risograph_duotone":
        warm = _smooth(.65*(rgb[..., 0]-rgb[..., 2]) + .48*lum + .35*ndotl, fg, 3.*scale)
        add(top(warm, .51), style.riso_ink_a_rgb, 1., "VERMILION", 35, 1.6,
            tuple(v*scale for v in style.riso_offset_px), False)
        add(ndotl < .08, style.riso_ink_b_rgb, .88, "INDIGO")
        mid = fg & (ndotl >= .12) & (ndotl <= .52)
        rings = [r for region in polygon_regions(mid, scale, 20*area) for r in region]
        if rings:
            plan.halftones.append(VectorHalftoneSpec(rings, style.riso_ink_b_rgb, .62, 6.5*scale, 1.8*scale, 45.))
    else:
        cel = mode == "cel_flat_islands"
        lift, saturation = (.18, 1.18) if cel else (.26, style.wash_saturation)
        tint = (lum[..., None] + saturation*(rgb-lum[..., None])).clip(0., 1.)
        palette_input = _smooth(lift+(1.-lift)*tint, fg, (1.6 if cel else 4.)*scale)
        labels, colors = _palette(palette_input.clip(0., 1.), fg, style.cel_palette_colors if cel else 5)
        opacity = 1. if cel else style.wash_opacity
        dominant = colors[np.bincount(labels[fg]).argmax()]
        plan.shapes.append(VectorPolygonShape(plan.fg_clip_rings, tuple(dominant), opacity,
                                              "PALETTE_BASE", clip_to_fg=True))
        for i, color in enumerate(colors):
            for rings in polygon_regions(fg & (labels == i), scale, (24 if cel else 60)*area,
                                         1. if cel else 2., pixel_edges=True):
                plan.shapes.append(VectorPolygonShape(rings, tuple(color), opacity,
                                                      "CEL_COLOR" if cel else "ARCH_WASH",
                                                      clip_to_fg=True, stroke_width_px=.9*scale))
        add(ndotl < .22, (.14, .18, .34), .20 if cel else .14, "COOL_SHADE")
        if cel:
            add(ndotl > .72, (1., .99, .94), .16, "WARM_LIGHT")
    return plan


def _path(rings, offset=(0., 0.)):
    return "".join("M"+" ".join(f"{x:.2f},{y:.2f}" for x, y in ring+offset)+"Z" for ring in rings)


def emit_surface_svg(root, plan, hex_color):
    """Explicit dot centers avoid the renderer-dependent rounding of rotated pattern tiles."""
    defs = ET.SubElement(root, "defs")

    def clip(name, rings, offset=(0., 0.)):
        node = ET.SubElement(defs, "clipPath", id=name)
        ET.SubElement(node, "path", d=_path(rings, offset), **{"clip-rule": "evenodd", "fill-rule": "evenodd"})
        return f"url(#{name})"

    fg = clip("FOREGROUND", plan.fg_clip_rings)
    group = ET.SubElement(root, "g", id="SURFACE_PAINT")
    # Composite the base, seams and islands as one glaze. Applying alpha
    # per path would darken overlaps and mute the pigment with the base.
    palette = None
    previous = None
    for shape in plan.shapes:
        if shape.layer_id == "PALETTE_BASE":
            palette = ET.SubElement(group, "g", opacity=str(round(shape.fill_opacity*255)/255),
                                    **{"clip-path": fg})
        pigment = palette is not None and shape.layer_id in ("PALETTE_BASE", "CEL_COLOR", "ARCH_WASH")
        key = (shape.layer_id, shape.clip_to_fg)
        if key != previous:
            layer = ET.SubElement(palette if pigment else group, "g", **{"data-layer": shape.layer_id})
            if shape.clip_to_fg and not pigment:
                layer.set("clip-path", fg)
            previous = key
        # Snap translucent glazing to a common 8-bit coverage. Cairo and
        # resvg otherwise round a 14% glaze in opposite directions.
        opacity = round(shape.fill_opacity*255)/255 if plan.mode == "arch_wash_v2" else shape.fill_opacity
        color = hex_color(shape.fill_rgb)
        path = ET.SubElement(layer, "path", d=_path(shape.rings, shape.offset_xy), fill=color,
                             **{"fill-rule": "evenodd", "fill-opacity": str(1. if pigment else opacity)})
        if shape.stroke_width_px:
            path.attrib.update(stroke=color, **{"stroke-width": str(shape.stroke_width_px),
                                                "stroke-linejoin": "round"})
    if plan.halftones:
        screen = ET.SubElement(group, "g", **{"clip-path": fg})
    for i, spec in enumerate(plan.halftones):
        region = clip(f"SCREEN_{i}", spec.rings, spec.offset_xy)
        dots = ET.SubElement(screen, "g", fill=hex_color(spec.ink_rgb),
                             **{"clip-path": region, "fill-opacity": str(spec.opacity)})
        angle = np.deg2rad(spec.angle_deg)
        c, s = np.cos(angle), np.sin(angle)
        basis = np.array([[c, s], [-s, c]])*spec.dot_spacing_px
        # Enumerate only lattice cells near a painted island.
        cells = set()
        for ring in spec.rings:
            coords = ring @ basis.T / spec.dot_spacing_px**2
            x0, y0 = np.floor(coords.min(0)).astype(int)
            x1, y1 = np.ceil(coords.max(0)).astype(int)
            cells.update((x, y) for y in range(y0, y1+1) for x in range(x0, x1+1))
        for x, y in np.array(sorted(cells)) @ basis + spec.offset_xy:
            ET.SubElement(dots, "circle", cx=f"{x:.3f}", cy=f"{y:.3f}", r=f"{spec.dot_radius_px:.3f}")
