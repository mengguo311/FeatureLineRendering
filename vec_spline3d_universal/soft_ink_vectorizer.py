"""Trace the continuous surface ink in pixel-center coordinates."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .c2l50_boundary import hysteresis
from .image_space_line_layer import _sample_points


def detail_color(style_rgb, tint, paper_tint):
    """Shared wash, dark-side and blueprint color transfer."""
    color = np.asarray(style_rgb, dtype=np.float32)
    if color.mean() <= 0.5 and tint is not None:
        if paper_tint:
            color = 0.65 * color + 0.35 * (0.45 * tint)
        color = 0.68 * color + 0.32 * np.clip(0.42 * tint, 0.03, 0.45)
    return color


def _chains(mask):
    """Walk every undirected edge once, splitting at junctions and closing loops."""
    stride = mask.shape[1] + 2
    ids = np.flatnonzero(np.pad(mask, 1)).tolist()
    graph = {i: [] for i in ids}
    for i in ids:
        for step in (1, stride, stride - 1, stride + 1):
            j = i + step
            if j not in graph:
                continue
            # A diagonal shortcut across a right angle would create a false fork.
            if step > 1 and step != stride and (i + stride in graph or j - stride in graph):
                continue
            graph[i].append(j)
            graph[j].append(i)
    junctions = {i for i in ids if len(graph[i]) != 2}
    paths = []
    for i in sorted(junctions) + ids:
        while graph[i]:
            path = [i]
            k = i
            while graph[k]:
                j = graph[k].pop()
                graph[j].remove(k)
                path.append(j)
                k = j
                if k in junctions:
                    break
            paths.append(path)
    if not paths:
        return [], None
    y, x = np.divmod(np.concatenate(paths), stride)
    return paths, np.column_stack((x - 1, y - 1)).astype(np.float32)


def _semantic_ribbons(data, kinds, channels, sign, style, scale, paper):
    """Vote at the fitted centerline, then calibrate whole classes in batches."""
    from .detail_ink_calibration import calibrate_detail
    from .npr_stroke_physics import VisibleStrokeRibbon

    uv = data["uv"]
    starts, ends = data["starts"], data["ends"]
    sizes = ends - starts + 1

    def mean(values):
        return np.add.reduceat(values, starts) / sizes

    def sample(field):
        return np.zeros(len(starts)) if field is None else mean(_sample_points(field, *uv.T))

    physical = ("geom_ridge", "geom_valley", "photo_groove", "photo_step")
    local = np.stack([sample((kinds or {}).get(k)) for k in physical])
    persistent = np.stack([sample((channels or {}).get(k))
                           for k in ("crease", "valley", "groove", "albedo", "contour")])
    polarity = sample(sign)
    scores = local + 1.4 * persistent[:4]
    scores[0] += .45 * persistent[4]
    scores[:2] *= 1. + .25 * np.stack((polarity, -polarity))
    winner = scores.argmax(0)
    # Stable folds have priority over a coincident change of reflectance.
    fold = persistent[:2].max(0)
    strong = (fold > .08) & (fold >= .65 * persistent[2:4].max(0))
    winner[strong] = scores[:2, strong].argmax(0)
    winner[scores.max(0) == 0] = 3
    corroborated = (local[:2].max(0) + fold + persistent[4]) > .08
    salience = np.maximum(mean(data["peak"]), scores.max(0)).clip(0., 1.)
    # A coherent, geometrically attributed fold can have a weak photometric peak.
    geometric_vote = (winner < 2) & (scores[:2].max(0) > .20)
    salience = np.where(geometric_vote, np.maximum(salience, mean(data["geometry"])), salience)
    step = np.linalg.norm(np.diff(uv, axis=0, prepend=uv[:1]), axis=1)
    step[starts] = 0.
    arc = step.astype(float).cumsum()
    arc -= np.repeat(arc[starts], sizes)
    ribbons = []
    for k, kind in enumerate(physical):
        for geometric in (True, False):
            selected = (winner == k) & (((k < 2) | ((k == 2) & corroborated)) == geometric)
            cat = "SHARP_CREASE" if geometric else "MATERIAL_ALBEDO_EDGE"
            rule = style.effective_detail_kind_rule(kind, cat)
            if not rule.draws_line and not (rule.enabled and rule.action == "CONVERT_TO_HIGHLIGHT"):
                continue
            selected &= (salience >= rule.min_salience) & (arc[ends] >= scale * rule.min_chain_length_px)
            chains = np.flatnonzero(selected)
            if not len(chains):
                continue
            ix = np.repeat(selected, sizes)
            taper = np.ones(ix.sum())
            for length, distance in ((rule.taper_in_p, arc[ix]),
                                     (rule.taper_out_p, np.repeat(arc[ends[selected]], sizes[selected])-arc[ix])):
                if length > 0:
                    taper = np.minimum(taper, np.clip(distance/(scale*length), 0., 1.)**rule.taper_power)
            taper[np.repeat(data["closed"][selected], sizes[selected])] = 1.
            width = scale * rule.width_px * (rule.min_taper_frac + (1.-rule.min_taper_frac)*taper)
            width *= 1. + rule.isolation_boost * np.maximum(0., 1.-6.*data["density"][ix])
            width = np.clip(width, *style.width_limits(rule, scale))
            rgb = np.broadcast_to(rule.ink_rgb, (len(width), 3))
            _, alpha, _ = calibrate_detail(
                data["peak"][ix], data["coherence"][ix], data["density"][ix], rgb, width,
                geometry=data["geometry"][ix], opacity=rule.opacity, paper_rgb=paper)
            alpha = np.minimum(alpha, rule.opacity)
            offset = 0
            for i in chains:
                sl = slice(starts[i], ends[i]+1)
                packed = slice(offset, offset+sizes[i])
                offset += sizes[i]
                if alpha[packed].max() > .02:
                    ribbons.append(VisibleStrokeRibbon(
                        -1-int(i), cat, "IMAGE_SPACE_SOFT_DETAIL", "IS_SOFT_DETAIL", uv[sl],
                        width[packed], rgb[packed], alpha[packed], data["depth"][sl],
                        is_closed=bool(data["closed"][i]), physical_kind=kind,
                        measured_width_px=data["measured_width"][sl], surface_sign=float(polarity[i])))
    return ribbons


def vectorize_soft_detail_ink(
    ink, depth=None, dark_rgb=None, *, style_rgb=(0.14, 0.14, 0.16), opacity=0.86, paper_tint=False,
    detail_kind=None, surfel_channels=None, surface_sign=None, style_spec=None,
    viewport_scale=1., paper_rgb=(1., 1., 1.),
    oriented=False, normal_dir=None, confidence=None, tangent_xy=None, detail_confidence=None,
):
    """Fit subpixel centers and linear half-height crossings in one batched stencil."""
    from .npr_stroke_physics import VisibleStrokeRibbon

    expressive = style_spec is not None and style_spec.expressive_mode
    if opacity <= 0.01 and not expressive:
        return []
    if oriented or expressive:
        from .detail_ink_calibration import calibrate_detail
        from .oriented_detail_tracer import trace_oriented_ridges

        data = trace_oriented_ridges(ink, depth, normal_dir, confidence, dark_rgb,
                                      tangent_xy=tangent_xy, detail_confidence=detail_confidence)
        if data is None:
            return []
        if expressive:
            return _semantic_ribbons(data, detail_kind, surfel_channels, surface_sign,
                                     style_spec, viewport_scale, paper_rgb)
        color = detail_color(style_rgb, data["tint"], paper_tint)
        rgb = np.broadcast_to(color, (len(data["uv"]), 3))
        _, alpha, width = calibrate_detail(
            data["peak"], data["coherence"], data["density"], rgb, data["width"],
            geometry=data["geometry"], opacity=opacity)
        return [
            VisibleStrokeRibbon(-1-i, "MATERIAL_ALBEDO_EDGE", "IMAGE_SPACE_SOFT_DETAIL",
                                "IS_SOFT_DETAIL", data["uv"][a:b], width[a:b], rgb[a:b],
                                alpha[a:b], data["depth"][a:b], is_closed=bool(data["closed"][i]))
            for i, (a, b) in enumerate(zip(data["starts"], data["ends"]+1))
            if alpha[a:b].max() > .02
        ]

    paths, xy = _chains(skeletonize(hysteresis(ink, 0.125, 0.215)))
    if not paths:
        return []
    sizes = np.array([len(path) for path in paths])
    ends = sizes.cumsum() - 1
    starts = ends - sizes + 1
    indices = np.arange(len(xy))
    prev = np.maximum(indices - 1, np.repeat(starts, sizes))
    nxt = np.minimum(indices + 1, np.repeat(ends, sizes))
    closed = np.array([p[0] == p[-1] for p in paths])
    prev[starts[closed]] = ends[closed] - 1
    nxt[ends[closed]] = starts[closed] + 1
    tangent = xy[nxt] - xy[prev]
    normal = tangent[:, ::-1] * np.array([-1.0, 1.0], np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)

    def sample(field, points):
        return _sample_points(field, points[..., 0], points[..., 1])

    left, center, right = (sample(ink, xy + i * normal) for i in (-1, 0, 1))
    shift = 0.5 * (right - left) / np.maximum(2 * center - left - right, 1e-5)
    uv = xy + np.clip(shift, -0.5, 0.5)[:, None] * normal
    # Fair only the component normal to the chain, leaving tips and corners anchored.
    bend = (uv[prev] + uv[nxt]) * 0.5 - uv
    fair = np.clip((bend * normal).sum(axis=1), -0.4, 0.4)
    fair[starts[~closed]] = fair[ends[~closed]] = 0
    uv += 0.48 * fair[:, None] * normal
    peak = np.maximum(center, sample(ink, uv))
    width = np.zeros_like(peak)
    for sign in (-1, 1):
        offsets = sign * np.arange(5, dtype=np.float32) * 0.5
        profile = sample(ink, uv[:, None] + normal[:, None] * offsets[None, :, None])
        profile[:, 0] = peak
        below = profile <= 0.5 * peak[:, None]
        k = np.where(below.any(axis=1), below.argmax(axis=1), 4)
        a, b = profile[indices, k - 1], profile[indices, k]
        width += 0.5 * (k - 1 + np.clip((a - 0.5 * peak) / np.maximum(a - b, 1e-6), 0.0, 1.0))
    width = np.clip(width, 0.65, 2.8)
    alpha = np.clip(opacity * peak, 0.0, 0.96)
    tint = None if dark_rgb is None else sample(dark_rgb, uv)
    rgb = np.broadcast_to(detail_color(style_rgb, tint, paper_tint), (len(uv), 3))
    z = sample(depth, uv) if depth is not None else np.full(len(uv), 1e9)
    return [
        VisibleStrokeRibbon(
            -1 - i,
            "MATERIAL_ALBEDO_EDGE",
            "IMAGE_SPACE_SOFT_DETAIL",
            "IS_SOFT_DETAIL",
            uv[a:b],
            width[a:b],
            rgb[a:b],
            alpha[a:b],
            z[a:b],
            is_closed=bool(closed[i]),
        )
        for i, (a, b) in enumerate(zip(starts, ends + 1))
    ]
