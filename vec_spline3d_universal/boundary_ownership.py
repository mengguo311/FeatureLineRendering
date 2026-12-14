"""Pose-local figure/ground ownership and screen-space silhouette geometry."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_closing
from skimage.measure import find_contours


def _border(a):
    return np.concatenate((a[0], a[-1], a[1:-1, 0], a[1:-1, -1]))


def _plane(depth, core, outside=False):
    """Robust backdrop estimate. Inverse depth on a plane is affine in pixel coordinates."""
    h, w = depth.shape
    stride = max(1, max(h, w)//48)
    grid = core[::stride, ::stride]
    y, x = np.nonzero(~grid) if outside else np.indices(grid.shape).reshape(2, -1)
    y, x = y*stride, x*stride
    z = depth[y, x]
    good = z > .15
    if good.sum() < 12:
        return None
    xyz = np.column_stack((x[good], y[good], 1./z[good])).astype(np.float32)
    triples = np.random.default_rng(42).integers(len(xyz), size=(3, 128))
    a, b, c = xyz[triples]
    normal = np.cross(b-a, c-a)
    valid = abs(normal[:, 2]) > 1.
    if not valid.any():
        return None
    slopes = -normal[valid, :2]/normal[valid, 2:]
    offset = a[valid, 2] - (a[valid, :2]*slopes).sum(1)
    err = abs(slopes @ xyz[:, :2].T + offset[:, None] - xyz[None, :, 2])
    match = err < .012*xyz[None, :, 2]
    # Prefer broad supporting surfaces over incidental flat facets.
    weights = np.where(core[y[good], x[good]], .45, 1.).astype(np.float32)
    inliers = match[(match @ weights).argmax()]
    points = xyz[inliers]
    dx, dy, bias = np.linalg.lstsq(np.column_stack((points[:, :2], np.ones(len(points)))),
                                    points[:, 2], rcond=None)[0]
    plane = (np.arange(w, dtype=np.float32)*dx+bias) + np.arange(h, dtype=np.float32)[:, None]*dy
    relief = (1.-depth[::stride, ::stride]*plane[::stride, ::stride])[grid]
    if not outside and relief.size and (relief > .04).mean() < .03:
        return _plane(depth, core, True)
    return plane


def foreground_mask(view, geom, hr, core=None):
    """Reuse the hybrid pass's back-projected core, or sample one for standalone plans."""
    alpha = geom.alpha
    transparent = _border(alpha) < .50
    # Small gaps in a reconstructed booth do not make the whole scene transparent.
    if transparent.mean() > .5:
        return alpha >= .5, True
    depth = cv2.bilateralFilter(np.asarray(geom.depth, np.float32), 3, .012, 1.)
    h, w = depth.shape
    valid = (depth > .15) & np.isfinite(depth) & (alpha >= .5)
    if core is None and callable(getattr(hr, "is_in_foreground_core", None)):
        from .image_space_line_layer import _lift
        stride = max(1, max(h, w)//80)
        y, x = np.nonzero(valid[::stride, ::stride])
        yy, xx = y*stride, x*stride
        world = _lift(view, xx, yy, depth[yy, xx])
        small = np.zeros_like(valid[::stride, ::stride], np.uint8)
        small[y, x] = hr.is_in_foreground_core(world, max_dist_p=30., hull_margin_p=32.)
        core = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    if core is not None:
        core = np.asarray(core, dtype=bool)
    if core is None or not core.any() or core.mean() > .98:
        core = valid & (depth < .955*np.median(_border(depth)))
    plane = _plane(depth, core)
    kernel = np.ones((3, 3), np.uint8)
    seeds = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    support = cv2.dilate(seeds, np.ones((17, 17), np.uint8)).astype(bool)
    raised = None
    if plane is not None:
        relief = 1. - depth*plane
        # Low-relief subjects on a raised support need a finer separation.
        high = np.percentile(relief[::16, ::16][core[::16, ::16]], 90) if core[::16, ::16].any() else 0.
        cutoff = np.clip(.3*high, .012, .05)
        raised = relief > cutoff
        support &= raised
        seeds &= relief > 1.3*cutoff
    # Grow within smooth sheets. Remove a one-pixel cliff band before component
    # labelling, then restore only neighbors on the same side of the step.
    tolerance = .045*depth
    cliff = (cv2.dilate(depth, kernel)-cv2.erode(depth, kernel)) > tolerance
    if getattr(geom, "depth_jump", None) is not None:
        cliff |= geom.depth_jump > .045
    support &= valid
    smooth = support & ~cliff
    count, labels = cv2.connectedComponents(smooth.view(np.uint8))
    votes = np.bincount(labels[seeds != 0], minlength=count)
    votes[0] = 0
    keep = votes >= max(12, .016*votes.max())
    if count <= 256:
        lut = np.zeros(256, np.uint8)
        lut[:count] = keep
        fg = cv2.LUT(labels.astype(np.uint8), lut)
    else:
        fg = keep[labels].view(np.uint8)
    for _ in range(2):
        near = cv2.dilate(cv2.copyTo(depth, fg), kernel)
        fg |= support & (cv2.absdiff(depth, near) < tolerance)
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, ellipse)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, ellipse)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if count > 2:
        x, y, dx, dy, area = stats[1:].T
        margin = .04*min(h, w)
        peripheral = np.minimum.reduce((x, y, w-x-dx, h-y-dy)) < margin
        for label in np.flatnonzero(peripheral & (area < .008*h*w)) + 1:
            fg[labels == label] = 0
    gaps = _core_gaps(geom, core, valid, cliff, raised)
    return fg.view(bool) | gaps, False


def _core_gaps(geom, core, valid, cliff, raised):
    """Repair undersampled surfaces while retaining depth steps around openings."""
    closed = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    labels, border, sizes = _background_components(~closed)
    repair = ~border & (sizes <= .012*core.size)
    if raised is not None:
        # A crop can cut through a smooth sheet. Repair a small notch only
        # where depth or colour clearly separates it from the backdrop.
        rgb = getattr(geom, "dc_rgb", None)
        if rgb is not None:
            samples = _border(rgb)[_border(valid & ~core)]
            if len(samples) and np.median(samples) > .9:
                raised |= rgb.max(axis=2) < .8
        votes = np.bincount(labels[raised & valid & (geom.alpha > .95) & ~cliff], minlength=len(sizes))
        repair |= border & (sizes <= .03*core.size) & (votes > .9*sizes)
    # Treat regions containing frame corners as open background.
    repair[labels[[0, 0, -1, -1], [0, -1, 0, -1]]] = False
    repair[0] = False
    gaps = (closed | repair[labels]) & ~core
    gaps &= cv2.dilate(cliff.astype(np.uint8), None) == 0
    return gaps & valid


@dataclass
class BoundaryOwnership:
    fg: np.ndarray
    ext_bg: np.ndarray
    hole_bg: np.ndarray
    exterior_confidence: np.ndarray
    outward_n2d: np.ndarray
    gap_clearance_px: np.ndarray
    body_thickness_px: np.ndarray
    fg_dt: np.ndarray
    bg_dt: np.ndarray
    crowding: np.ndarray
    isolated: bool
    paint_fg: np.ndarray | None = None
    paint_bg_dt: np.ndarray | None = None

    def __post_init__(self):
        if self.paint_fg is None:
            self.paint_fg = self.fg
        if self.paint_bg_dt is None:
            self.paint_bg_dt = cv2.distanceTransform((~self.paint_fg).astype(np.uint8), cv2.DIST_L2, 0)

    def classify(self, x, y):
        if not self.fg[y, x] or self.fg_dt[y, x] > 1.5:
            return "INTERIOR"
        sl = np.s_[max(0, y-1):y+2, max(0, x-1):x+2]
        if self.hole_bg[sl].any():
            return "HOLE"
        if self.ext_bg[sl].any() and self.exterior_confidence[y, x] >= .55:
            return "EXTERIOR"
        return "INTERIOR"


def _exterior_confidence(solid, d):
    kernel = np.ones((5, 5), np.uint8)
    far = cv2.dilate(np.where(solid, 0., d), kernel)
    cliff = (far-d)/np.maximum(d, .15)
    confidence = cv2.dilate(np.clip(.18+11.*cliff, 0., 1.).astype(np.float32), None)
    confidence[:4] = confidence[-4:] = confidence[:, :4] = confidence[:, -4:] = 0.
    return confidence


def _paint_support(fg, lab, curves):
    """Exclude detached overexposed backdrop sheets from opaque scan pigment."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    if count <= 2:
        return fg
    h, w = fg.shape
    keep = np.ones(count, bool)
    keep[0] = False
    main = 1+stats[1:, cv2.CC_STAT_AREA].argmax()
    for i in range(1, count):
        x, y, dx, dy, _ = stats[i]
        if i == main or min(x, y, w-x-dx, h-y-dy) > .04*min(h, w):
            continue
        sample = labels[y:y+dy, x:x+dx] == i
        color = lab[y:y+dy, x:x+dx][sample]
        if (not curves[y:y+dy, x:x+dx][sample].any() and np.median(color[:, 0]) > .88
                and color.std(axis=0).max() < .03):
            keep[i] = False
    return keep[labels]


def _background_components(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask.astype(np.uint8), 4, cv2.CV_32S, cv2.CCL_WU)
    border = np.zeros(count, bool)
    border[_border(labels)] = True
    border[0] = False
    return labels, border, stats[:, cv2.CC_STAT_AREA]


def _fill_holes(mask, limit):
    labels, border, sizes = _background_components(~mask)
    holes = ~border & (sizes <= limit)
    holes[0] = False
    return mask | holes[labels]


def _border_connected(mask):
    labels, border, _ = _background_components(mask)
    return border[labels]


def _backdrop_masks(samples, lab, contrast, fg, curves):
    """Separate a lit table from a dark booth before testing local colour."""
    backdrop = np.zeros_like(fg)
    uniform = np.zeros_like(fg)
    lo, hi = np.percentile(samples[:, 0], (5, 95))
    groups = [samples]
    bimodal = hi-lo > .3
    if bimodal:
        dark = samples[:, 0] < (lo+hi)/2
        groups = [samples[dark], samples[~dark]]
    for group in groups:
        color = np.median(group, axis=0)
        diff = np.abs(lab-color)
        delta = diff.max(axis=2)
        chroma = diff[..., 1:].max(axis=2)
        flat = (chroma < .035) & (delta < .21) & (contrast < .065)
        backdrop |= flat
        if color[0] >= .9:
            uniform |= (delta < .042) & (contrast < .04)
        else:
            uniform |= flat
            # Scratches on the same flat sheet are weak curve evidence.
            size = 2*max(2, round(20*max(fg.shape)/800))+1
            table = cv2.blur(flat.astype(np.float32), (size, size)) > .60
            curves = curves & ~(table & (cv2.blur(chroma, (5, 5)) < .04) & ~fg)
    return backdrop, uniform, curves, hi, bimodal


def _remove_paint_debris(paint, fg, curves, backdrop, kernel, mixed, table_plane, distant):
    """Remove small edge sheets and detached flecks left by backdrop rejection."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(paint.astype(np.uint8))
    drop = np.zeros(len(stats), bool)
    drop[_border(labels)] = True
    nearby = cv2.dilate(backdrop.astype(np.uint8), kernel).astype(bool)
    counts = np.bincount(labels[nearby & ~fg], minlength=len(stats))
    drop |= counts > .65*stats[:, cv2.CC_STAT_AREA]
    drop &= stats[:, cv2.CC_STAT_AREA] < .004*paint.size
    drop[labels[curves]] = False
    # A receding booth corner can be too small to affect the border quantiles.
    # Discard detached sheets entirely beyond the depth range of the subject.
    if distant is not None:
        remote = np.zeros_like(drop)
        remote[_border(labels)] = True
        remote[labels[~distant]] = False
        drop |= remote
    if mixed:
        h, w = paint.shape
        x, y, dx, dy, area = stats.T
        peripheral = np.minimum.reduce((x, y, w-x-dx, h-y-dy)) < .04*min(h, w)
        drop |= peripheral & (area < .02*paint.size) & (area < .1*area[1:].max(initial=0))
    area = stats[:, cv2.CC_STAT_AREA]
    if len(area) > 2:
        main = 1+area[1:].argmax()
        tiny = area < min(.004*paint.size, .01*area[main])
        if not (mixed or table_plane):
            # Retain small details alongside the main surface.
            near = cv2.dilate((labels == main).astype(np.uint8), np.ones((17, 17), np.uint8))
            tiny[labels[near != 0]] = False
            tiny[labels[curves]] = False
        drop |= tiny
    return paint & ~drop[labels]


def _complete_paint(fg, geom, core, dc, curves, detail):
    """Grow pigment onto low-relief surfaces without granting them silhouette ownership."""
    z = geom.depth
    valid = np.isfinite(z) & (z > .15) & (geom.alpha >= .5)
    core = np.asarray(core, bool) & valid
    curves = np.zeros_like(fg) if curves is None else np.asarray(curves, bool)
    plane = _plane(z, core)
    relief = np.abs(1.-z*plane) if plane is not None else np.full_like(z, np.inf)
    evidence = curves.copy()
    if detail is not None:
        evidence |= (detail > .12) & core
    allowed = valid & (fg | core)
    table_plane = False
    mixed = (_border(geom.alpha) < .5).any()
    lab = None
    backdrop = np.zeros_like(fg)
    uniform = relief < .001
    if dc is None:
        # Without colour, rely on coherent relative height above the support.
        evidence |= core & (relief > .003)
    else:
        lab = cv2.cvtColor(np.rint(255*np.clip(dc, 0., 1.)).astype(np.uint8), cv2.COLOR_RGB2Lab)
        lab = lab.astype(np.float32)/255.
        # Prefer samples outside the projected core so clipped faces do not
        # bias the estimate. Fall back for dense or full-frame cores.
        samples = _border(lab)[_border(valid & ~fg & ~core)]
        if len(samples) < 12:
            samples = _border(lab)[_border(valid & ~fg)]
        if len(samples):
            contrast = (cv2.dilate(lab, None)-cv2.erode(lab, None)).max(axis=2)
            evidence |= core & (contrast > .06)
            backdrop, uniform, curves, hi, bimodal = _backdrop_masks(samples, lab, contrast, fg, curves)
            mixed |= bimodal
            # A uniformly coloured stone or facade can itself be the fitted plane.
            evidence |= core & ~backdrop
        fg = _paint_support(fg, lab, curves)
        if len(samples):
            if hi > .95:
                # A second depth plane can make an entire bright table pass the
                # relief test. Reject only the flat sheet connected to the border.
                white = (lab[..., 0] > .95) & (contrast < .04)
                if mixed:
                    white |= (lab[..., 0] > .85) & (contrast < .06) & backdrop
                sheet = _border_connected(white)
                if mixed or (sheet & fg).sum() > .01*z.size:
                    allowed &= ~sheet

            if mixed:
                weak = geom.alpha < .94
                # Suppress wispy, neutral splats in the same border component.
                neutral = np.abs(lab[..., 1:]-.5).max(axis=2) < .02
                weak |= neutral & (geom.alpha < .99) & (contrast < .06)
                allowed &= ~_border_connected(weak)
            if hi < .9:
                # Follow the support plane through contact shadows.
                support_plane = _plane(z, core, outside=True)
                if support_plane is not None:
                    contact = np.abs(1.-z*support_plane) < .01
                    outside = valid & ~core
                    table_plane = outside.any() and contact[outside].mean() > (.6 if mixed else .8)
                    if table_plane:
                        allowed &= ~_border_connected(contact)

    radius = max(1, round(5*max(z.shape)/800))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    protected = cv2.dilate(evidence.astype(np.uint8), kernel).astype(bool)
    empty = ~fg & (~core | (relief <= .022) | uniform) & (~protected | (uniform & ~curves))
    paint = valid & (fg | core) & ~_border_connected(empty)
    paint = cv2.morphologyEx(paint.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    paint = _fill_holes(paint.astype(bool), .002*z.size) & allowed
    distant = None
    if core.any():
        q1, q3 = np.percentile(z[core], [25, 75])
        distant = z > q3 + max(.1*q3, 2*(q3-q1))
        if mixed:
            paint &= ~distant
    paint = _remove_paint_debris(paint, fg, curves, backdrop, kernel, mixed, table_plane, distant)
    return _paint_support(paint, lab, curves) if lab is not None else paint


def boundary_ownership(view, geom_buf, hr=None, net=None, *, core=None, paint_rgb=None,
                       curve_mask=None, detail=None):
    fg, isolated = foreground_mask(view, geom_buf, hr, core)
    if isolated:
        paint = _fill_holes(geom_buf.alpha >= .42, 24) | fg
    else:
        if core is None and callable(getattr(hr, "is_in_foreground_core", None)):
            from .image_space_line_layer import _lift
            y, x = np.nonzero((geom_buf.depth > .15) & (geom_buf.alpha >= .5))
            core = np.zeros_like(fg)
            core[y, x] = hr.is_in_foreground_core(_lift(view, x, y, geom_buf.depth[y, x]),
                                                  max_dist_p=30., hull_margin_p=32.)
        if curve_mask is None and getattr(net, "curves", None):
            # Standalone plans do not have the hybrid pass's visible backbone.
            from .image_space_line_layer import _project
            curve_mask = np.zeros_like(fg)
            xyz = net.to_line_gaussians(color_mode="ink")["means"]
            uv, depth, inside = _project(xyz, view)
            x, y = np.rint(uv[inside]).astype(int).T
            z = geom_buf.depth[y, x]
            visible = np.abs(z-depth[inside]) <= .015*z
            curve_mask[y[visible], x[visible]] = True
        if paint_rgb is None:
            paint_rgb = getattr(geom_buf, "dc_rgb", None)
        paint = _complete_paint(fg, geom_buf, fg if core is None else core, paint_rgb, curve_mask, detail)
        fg = fg & paint
    h, w = fg.shape
    # Explicit SAUF avoids the default 4-connected labeller crash in OpenCV 4.5.5.
    labels, exterior, sizes = _background_components(~fg)
    holes = ~exterior & (sizes >= max(48, .00012*h*w))
    holes[0] = False
    # A clipped subject can also enclose a tiny backdrop notch against the frame.
    # Absorb these into the solid without reclassifying them as interior holes.
    if not isolated and exterior.sum() > 1:
        exterior &= sizes >= .008*h*w
    ext_bg, hole_bg = exterior[labels], holes[labels]
    # Treat sub-threshold holes as solid for distance and clearance as well.
    solid = ~(ext_bg | hole_bg)
    inside, outside = [cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                       for m in (solid, ~solid)]
    sdf = cv2.GaussianBlur(outside-inside, (5, 5), .8)
    ny, nx = np.gradient(sdf)
    normal = np.stack((nx, ny), -1)
    normal /= np.maximum(np.hypot(nx, ny), 1e-6)[..., None]
    if isolated:
        confidence = np.ones_like(inside)
        confidence[:1] = confidence[-1:] = confidence[:, :1] = confidence[:, -1:] = 0.
    else:
        confidence = _exterior_confidence(solid, geom_buf.depth)
    # Only boundary samples can own ink. Probe from pixel centers in both directions.
    edge = solid & (inside <= 1.5)
    crowding = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), sigmaX=5.5)
    y, x = np.nonzero(edge)
    dx, dy = normal[y, x].T
    gap, body = np.zeros_like(inside), np.zeros_like(inside)
    for direction, target in ((1, gap), (-1, body)):
        live = np.ones(len(x), bool)
        length = np.zeros(len(x), np.float32)
        for step in range(max(24, int(np.ceil(16*max(h, w)/800.)))):
            t = step+1 if direction > 0 else -step
            xx = np.rint(x+t*dx).astype(int).clip(0, w-1)
            yy = np.rint(y+t*dy).astype(int).clip(0, h-1)
            live &= solid[yy, xx] == (direction < 0)
            length += live
        target[y, x] = length
    return BoundaryOwnership(fg, ext_bg, hole_bg, confidence, normal, gap, body, inside, outside, crowding, isolated, paint)


def _smoothstep(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def solve_width(width, minimum, gap, body, rule, hole=False, *, crowding=0., scale=1.):
    """Constrain the outer edge, even if a very narrow channel forces an inward shift."""
    width = np.asarray(width) * (rule.hole_width_scale if hole else 1.)
    floor = min(minimum, max(1.15*scale, .50*minimum))
    cap = .36*body + .16*np.minimum(gap, width)
    broad = _smoothstep((body/scale - 14.)/2.)
    width = width - (1.-broad)*np.maximum(width-cap, 0.)
    crowd_scale = 1. - .65*np.clip((crowding-.18)/.22, 0., 1.)
    width = np.maximum(floor, width*crowd_scale)
    budget = (.30 if hole else .42)*gap
    width = np.minimum(width, budget + .65*body)
    shift = np.minimum(rule.outward_shift_frac*.5*width, budget-.5*width)
    return width, shift


def boundary_ribbons(owner, depth, style, scale):
    """March half-pixel crossings, keeping only confirmed runs away from camera crops."""
    from .npr_stroke_physics import VisibleStrokeRibbon

    category = "EXTERIOR_SILHOUETTE"
    rule = style.level_rules[category]
    if not rule.draws_line:
        return
    lo, hi = style.width_limits(rule, scale)
    # Solve clearance at maximum brush load. Pressure can only narrow this envelope.
    load = 1.34 if rule.stroke_mode == "calligraphy" else 1.
    width = np.clip(rule.width_px*scale*load, lo, hi)
    h, w = depth.shape
    solid = ~(owner.ext_bg | owner.hole_bg)
    for path in find_contours(solid, .5, fully_connected="high"):
        if len(path) < (6 if owner.isolated else 24):
            continue
        uv = path[:, ::-1]
        # Each crossing has exactly one integer foreground and one background neighbor.
        a, b = np.floor(uv).astype(int), np.ceil(uv).astype(int)
        first = solid[a[:, 1], a[:, 0]][:, None]
        x, y = np.where(first, a, b).T
        bx, by = np.where(first, b, a).T
        hole = owner.hole_bg[by, bx]
        conf = owner.exterior_confidence[y, x]
        closed = np.array_equal(path[0], path[-1])
        if not owner.isolated:
            # One or two missing depth samples should not split a continuous
            # silhouette into two opposing tapers. Keep crop clipping independent.
            if closed:
                conf[:-1] = grey_closing(conf[:-1], size=3, mode="wrap")
                conf[-1] = conf[0]
            else:
                conf = grey_closing(conf, size=3, mode="nearest")
        ok = (conf >= max(.55, rule.min_salience)) & (x >= 4) & (x <= w-5) & (y >= 4) & (y <= h-5)
        path_width = width
        if owner.isolated and closed:
            contour = uv.astype(np.float32)
            size = min(cv2.arcLength(contour, True)/(28.*scale),
                       np.sqrt(cv2.contourArea(contour)/48.)/scale)
            # Release the island cap gradually as the loop grows past both thresholds.
            path_width -= max(0., width-2.2*scale)*(1.-_smoothstep(size-1.))
        if closed and not ok.all():
            order = np.roll(np.arange(len(ok)-1), -int(np.argmin(ok)))
        else:
            order = np.arange(len(ok))
        indices = order[ok[order]]
        if len(indices) < 3:
            continue
        breaks = ((np.diff(indices) % max(2, len(ok)-1)) != 1) | (np.diff(hole[indices]) != 0)
        for run in np.split(indices, np.flatnonzero(breaks)+1):
            if len(run) < (4 if owner.isolated else 14):
                continue
            loop = closed and len(run) == len(ok)
            if loop:
                run = run[:-1]
            mode = "wrap" if loop else "nearest"
            sl = y[run], x[run]
            points = gaussian_filter1d(uv[run], 1.35, axis=0, mode=mode)
            length = cv2.arcLength(points.astype(np.float32), loop)
            if length < rule.min_chain_length_px*scale:
                continue
            taper = None
            if not owner.isolated and not loop:
                clipped = ((points < 8) | (points > [w-9, h-9])).any(axis=1)
                if length < 28.*scale and not clipped.any():
                    continue
                arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
                reach = min(24.*scale, .30*length)
                conf_smooth = gaussian_filter1d(conf[run], 3., mode="nearest")
                taper = _smoothstep((conf_smooth-.55)/.45)
                for end, distance in ((0, arc), (-1, arc[-1]-arc)):
                    if not clipped[end]:
                        taper *= _smoothstep(distance/reach)
            normal = owner.outward_n2d[sl] + owner.outward_n2d[by[run], bx[run]]
            normal = gaussian_filter1d(normal, 1.6, axis=0, mode=mode)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
            gap, body = owner.gap_clearance_px[sl], owner.body_thickness_px[sl]
            is_hole = bool(hole[run[0]])
            widths, shift = solve_width(path_width, lo, gap, body, rule, is_hole,
                                        crowding=owner.crowding[sl], scale=scale)
            widths = np.minimum(widths, gaussian_filter1d(widths, 1.4, mode=mode))
            shift = np.minimum(shift, gaussian_filter1d(shift, 1.4, mode=mode))
            if taper is not None:
                c2 = style.level_rules["OCCLUDING_CONTOUR"].width_px*scale
                tip = np.minimum(widths, np.maximum(c2, .30*widths))
                widths = tip + taper*(widths-tip)
                shift *= taper
            # Smoothing a concave bend can itself displace a point into a gap.
            # Charge that displacement against the same outward budget.
            displacement = ((points-uv[run])*normal).sum(1)
            budget = (.30 if is_hole else .42)*gap
            shift = np.minimum(shift, budget - .5*widths - displacement)
            points += normal * shift[:, None]
            if not owner.isolated:
                points = np.clip(points, [4., 4.], [w-5., h-5.])
            z = depth[sl]
            if loop:
                points, widths, z, body = (np.concatenate((a, a[:1])) for a in (points, widths, z, body))
            yield VisibleStrokeRibbon(
                -1, category, "IMAGE_SPACE_BOUNDARY", category, points, widths,
                np.broadcast_to(rule.ink_rgb, (len(z), 3)), np.full(len(z), rule.opacity), z,
                halo_width_px=rule.halo_width_px*scale, is_closed=loop, view_silhouette=True,
                boundary_role="HOLE" if is_hole else "EXTERIOR", body_thickness_px=body)


def interior_ribbons(owner, depth, core, occupied, style, scale):
    """Recover continuous C2 runs from relative depth steps between foreground sheets."""
    from .npr_stroke_physics import VisibleStrokeRibbon
    from .soft_ink_vectorizer import _chains

    category = "OCCLUDING_CONTOUR"
    rule = style.level_rules[category]
    if not rule.draws_line:
        return
    z = cv2.GaussianBlur(np.log(np.maximum(depth, .1)).astype(np.float32), (5, 5), .7)
    # Log-depth Sobel derivatives encoded at 20000 units per relative pixel step.
    gradients = [(cv2.Sobel(z, cv2.CV_32F, i, 1-i)*2500).clip(-32767, 32767).astype(np.int16)
                 for i in (1, 0)]
    eligible = owner.fg
    if core is not None and not owner.isolated:
        # Allow modest uncertainty along a contact plane, inside the projected hull.
        eligible = core & (owner.bg_dt < 12.)
    interior = cv2.erode(eligible.astype(np.uint8), np.ones((5, 5), np.uint8)) != 0
    edges = (cv2.Canny(*gradients, 70, 150, L2gradient=True) != 0) & interior & ~occupied
    paths, points = _chains(edges)
    start = 0
    for path in paths:
        uv = points[start:start+len(path)]
        start += len(path)
        if len(path) < max(6, .65*rule.min_chain_length_px*scale):
            continue
        x, y = uv.astype(int).T
        salience = np.minimum(1., np.hypot(gradients[0][y, x], gradients[1][y, x])/300.)
        if salience.mean() < rule.min_salience:
            continue
        loop = path[0] == path[-1]
        uv = gaussian_filter1d(uv, 1.15, axis=0, mode="wrap" if loop else "nearest")
        if cv2.arcLength(uv, loop) < rule.min_chain_length_px*scale:
            continue
        width = np.full(len(uv), rule.width_px*scale)
        if not loop:
            arc = np.r_[0., np.linalg.norm(np.diff(uv, axis=0), axis=1).cumsum()]
            for distance, length in ((arc, rule.taper_in_p), (arc[-1]-arc, rule.taper_out_p)):
                if length > 0:
                    envelope = np.minimum(1., distance/(scale*length))**rule.taper_power
                    width *= rule.min_taper_frac + (1.-rule.min_taper_frac)*envelope
        yield VisibleStrokeRibbon(
            -1, category, "IMAGE_SPACE_OCCLUSION", category, uv, np.clip(width, *style.width_limits(rule, scale)),
            np.broadcast_to(rule.ink_rgb, (len(uv), 3)), rule.opacity*(.55+.45*salience), depth[y, x],
            halo_width_px=rule.halo_width_px*scale, is_closed=loop, boundary_role="INTERIOR")
