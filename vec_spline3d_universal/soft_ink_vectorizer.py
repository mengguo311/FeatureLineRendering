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


def vectorize_soft_detail_ink(
    ink, depth=None, dark_rgb=None, *, style_rgb=(0.14, 0.14, 0.16), opacity=0.86, paper_tint=False,
    oriented=False, normal_dir=None, confidence=None, tangent_xy=None, detail_confidence=None,
):
    """Fit subpixel centers and linear half-height crossings in one batched stencil."""
    from .npr_stroke_physics import VisibleStrokeRibbon

    if opacity <= 0.01:
        return []
    if oriented:
        from .detail_ink_calibration import calibrate_detail
        from .oriented_detail_tracer import trace_oriented_ridges

        data = trace_oriented_ridges(ink, depth, normal_dir, confidence, dark_rgb,
                                      tangent_xy=tangent_xy, detail_confidence=detail_confidence)
        if data is None:
            return []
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
