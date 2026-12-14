"""Deterministic screen-space brush dynamics on visible, depth-tested ribbons."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


_SAMPLES = ("uv", "width_px", "rgb", "alpha", "depth", "soft_ink_gain", "measured_width_px", "body_thickness_px",
            "valley_load")


def ribbon_span(ribbon, index):
    return replace(ribbon, is_closed=False, **{
        name: getattr(ribbon, name)[index] for name in _SAMPLES if getattr(ribbon, name) is not None})


def _arc(uv):
    return np.r_[0., np.linalg.norm(np.diff(uv, axis=0), axis=1).cumsum()]


def merge_perceptual_ribbons(ribbons, scale=1.):
    """Pair endpoints once, shortest compatible gaps first, then traverse each path."""
    if len(ribbons) < 2:
        return list(ribbons)
    points, tangent, depth, keys = [], [], [], []
    for r in ribbons:
        for i, j in ((0, min(3, len(r.uv)-1)), (-1, -min(4, len(r.uv)))):
            delta = r.uv[i]-r.uv[j]
            points.append(r.uv[i])
            tangent.append(delta/max(np.linalg.norm(delta), 1e-9))
            depth.append(r.depth[i])
            keys.append((r.cole_category, r.boundary_role))
    pairs = cKDTree(points).query_pairs(4.*scale)
    links = {}
    for a, b in sorted(pairs, key=lambda ij: (np.linalg.norm(points[ij[0]]-points[ij[1]]), ij)):
        if a in links or b in links or a//2 == b//2 or keys[a] != keys[b]:
            continue
        if ribbons[a//2].is_closed or ribbons[b//2].is_closed:
            continue
        z = min(depth[a], depth[b])
        if not z > 0 or abs(depth[a]-depth[b]) > .03*z or tangent[a] @ tangent[b] > -.70:
            continue
        gap = points[b]-points[a]
        if min(gap @ tangent[a], -gap @ tangent[b]) < -.25*scale:
            continue
        links[a], links[b] = b, a
    result, used = [], set()
    for start in sorted(range(len(points)), key=lambda i: i in links):
        if start//2 in used:
            continue
        parts = []
        i = start
        while i//2 not in used:
            used.add(i//2)
            r = ribbons[i//2]
            parts.append(r if i%2 == 0 else ribbon_span(r, slice(None, None, -1)))
            if (i ^ 1) not in links:
                break
            i = links[i ^ 1]
        if len(parts) == 1:
            result.append(parts[0])
            continue
        attrs = {}
        for name in _SAMPLES:
            values = [getattr(r, name) for r in parts]
            attrs[name] = np.concatenate(values) if all(v is not None for v in values) else None
        sign = np.average([r.surface_sign for r in parts], weights=[len(r.uv) for r in parts])
        result.append(replace(parts[0], **attrs, surface_sign=float(sign), is_closed=i == start))
    return result


def _unit_tangent(uv):
    t = gaussian_filter1d(np.gradient(uv, axis=0), 1.5, axis=0, mode="nearest")
    return t/np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)


def _phase(uv):
    return float(uv[0] @ [.173, .319]+uv[-1] @ [.073, .041])


def apply_calligraphy_brush(ribbon, rule, scale=1., ndotl=None, max_width_px=8.8):
    """Resample in arc length so dynamics and percentile widths are sampling invariant."""
    arc = _arc(ribbon.uv)
    length = arc[-1]
    if length < scale:
        return ribbon
    s = np.linspace(0., length, max(8, int(np.ceil(length/scale))+1))
    attrs = {}
    for name in _SAMPLES:
        v = getattr(ribbon, name)
        if v is not None:
            attrs[name] = (np.interp(s, arc, v) if v.ndim == 1 else
                           np.column_stack([np.interp(s, arc, c) for c in v.T]))
    uv = attrs["uv"]
    u = s/length
    tangent = _unit_tangent(uv)
    turn = np.linalg.norm(np.gradient(tangent, axis=0), axis=1)
    curvature = np.tanh(9.*gaussian_filter1d(turn, 2.))
    shadow = .5
    if ndotl is not None:
        y, x = np.rint(uv[:, ::-1]).astype(int).clip(0, np.array(ndotl.shape)-1).T
        shadow = 1.-ndotl[y, x].clip(0., 1.)
    phase = _phase(uv)
    wave = .12*np.sin(s/(13*scale)+phase)+.08*np.sin(12*u+phase*.6)
    valley = attrs.get("valley_load", ribbon.surface_sign < -.2 or ribbon.physical_kind == "geom_valley")
    body = ((.34 + .40*shadow + .82*curvature + wave).clip(.23, 1.34)*(1.+.45*valley)).clip(.23, 1.34)
    # A loaded brush settles into the first downstroke before accelerating.
    body = np.maximum(body, 1.32*np.exp(-((u-.21)/.11)**2))
    entry = np.clip(u/.14, 0., 1.)
    exit = np.clip((1.-u)/.24, 0., 1.)
    envelope = np.minimum(entry, exit)
    envelope = envelope**2*(3.-2.*envelope)
    peak = rule.width_px*scale
    cap = max_width_px*scale
    if ribbon.boundary_role in ("EXTERIOR", "HOLE"):
        cap = np.minimum(attrs["width_px"], cap)
        if ribbon.boundary_role == "HOLE":
            peak *= rule.hole_width_scale
    width = np.minimum(peak*(.105+(body-.105)*envelope), cap)
    if length >= 40*scale:
        # Compress only light pressure when clearance limits the available peak.
        low, high = np.percentile(width, [5, 95])
        if low*5.1 > high > 0.:
            # Reserve the outer 4% at both ends for the hairline, easing back
            # into the body. Use the interior peak to avoid percentile drift.
            distance = np.minimum(u, 1.-u)
            peak = np.sort(width[distance >= .09])[-int(np.ceil(.05*len(u)))-1]
            tip = np.clip((distance-.04)/.05, 0., 1.)
            width = np.minimum(width, peak/5.1 + tip*width)
    attrs["width_px"] = width
    return replace(ribbon, **attrs)


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def split_flying_white_bristles(ribbon, rule, scale=1.):
    """Remove the wet core on fast runs, replacing it with separate tapered strands."""
    s = _arc(ribbon.uv)
    if rule.stroke_mode != "calligraphy" or rule.dry_brush_strength <= .25 or s[-1] < 28*scale:
        return [ribbon]
    u = s/s[-1]
    phase = _phase(ribbon.uv)
    tangent = _unit_tangent(ribbon.uv)
    normal = tangent[:, ::-1]*[-1., 1.]
    speed = np.exp(-5.*np.linalg.norm(np.gradient(tangent, axis=0), axis=1))
    dry = ((.47*speed + .24*np.sin(s/(7.*scale)+phase) + .4*(u >= .65)
            + rule.dry_brush_strength > .98) & (u > .14) & (ribbon.width_px >= 1.8*scale))
    result = []
    last = 0
    for a, b in _runs(dry):
        if s[b-1]-s[a] < 4.*scale:
            continue
        if a > last:
            result.append(ribbon_span(ribbon, slice(last, a+1)))
        for j, shift in enumerate((-.39, -.14, .13, .39)):
            gate = np.ones(b-a, bool)
            if j in (0, 3) and b-a > 10:
                gate = np.sin(s[a:b]/(5.*scale)+phase+j) > -.78
                gate[:3] = True
            for i, k in _runs(gate):
                if k-i < 2:
                    continue
                sl = slice(a+i, a+k)
                part = ribbon_span(ribbon, sl)
                w = part.width_px
                result.append(replace(part, layer_tag="CALLIGRAPHY_BRISTLE",
                                      uv=part.uv+normal[sl]*(shift*w[:, None]),
                                      width_px=w*(.15 if j in (0, 3) else .18)))
        last = b-1
    if not result:
        return [ribbon]
    if last < len(s)-1:
        result.append(ribbon_span(ribbon, slice(last, None)))
    return result


def brush_pass(plan, style, scale, ndotl):
    def process(ribbons):
        painted = []
        for r in merge_perceptual_ribbons(ribbons, scale):
            rule = style.effective_detail_kind_rule(r.physical_kind, r.cole_category)
            if rule.stroke_mode != "calligraphy":
                painted.append(r)
                continue
            brush = apply_calligraphy_brush(r, rule, scale, ndotl, style.width_bounds_px[1])
            if _arc(brush.uv)[-1] >= 40*scale:
                lo, hi = np.percentile(brush.width_px, [5, 95])
                plan.long_stroke_width_ratios.append(float(hi/max(lo, 1e-9)))
            painted.extend(split_flying_white_bristles(brush, rule, scale))
        return painted

    for category, ribbons in plan.ribbons_by_category.items():
        if style.level_rules[category].stroke_mode == "calligraphy":
            plan.ribbons_by_category[category] = process(ribbons)
    plan.soft_detail_ribbons = process(plan.soft_detail_ribbons)
