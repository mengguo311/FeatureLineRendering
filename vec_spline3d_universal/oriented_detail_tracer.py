"""Depth-gated subpixel ridge tracing on continuous response fields."""
from __future__ import annotations

import cv2
import numpy as np

from .image_space_line_layer import _sample_points


def _dot(a, b):
    return (a*b).sum(-1)


def _unit(a):
    return a / np.maximum(1e-7, np.sqrt(_dot(a, a))[:, None])


def _orientation(ink, depth, x, y, normal_dir):
    # Integrate gradient outer products on the local sheet only. Use the
    # double angle representation so reversing a normal has no effect.
    gx, gy = [cv2.Scharr(ink, cv2.CV_32F, i, 1-i) for i in (1, 0)]
    tensor = np.stack((gx*gx - gy*gy, 2*gx*gy, gx*gx + gy*gy), axis=-1)
    if depth is None:
        moment = cv2.GaussianBlur(tensor, (5, 5), 1.)[y, x]
    else:
        z = depth[y, x]
        moment = np.zeros((len(x), 3), np.float32)
        for j in range(-2, 3):
            v = np.clip(y+j, 0, ink.shape[0]-1)
            for i in range(-2, 3):
                u = np.clip(x+i, 0, ink.shape[1]-1)
                same = abs(depth[v, u]-z) <= .02*z
                moment += tensor[v, u] * (same[:, None] * np.float32(np.exp(-.5*(i*i+j*j))))
    a, b, energy = moment.T
    angle = .5*np.arctan2(b, a)
    n = np.column_stack((np.cos(angle), np.sin(angle)))
    if normal_dir is not None:
        supplied = _unit(np.asarray(normal_dir, np.float32)[y, x])
        n = np.where((_dot(supplied, supplied) > .9)[:, None], supplied, n)
    return n, np.clip(np.hypot(a, b)/np.maximum(energy, 1e-8), 0., 1.)


def _link(ink, z, x, y, uv, tangent, low, quality=None, rings=()):
    """Predict along either tangent, then correct to the best centered maximum."""
    index = np.full(ink.shape, -1, np.int32)
    index[y, x] = np.arange(len(x))
    links = np.full((len(x), 2), -1, np.int32)
    for ring in rings:
        links[ring, 0], links[ring, 1] = np.roll(ring, 1), np.roll(ring, -1)
    h, w = ink.shape
    for radius in (1, 2, 3):
        src = np.flatnonzero((links < 0).any(axis=1))
        if not len(src):
            break
        offsets = [(i, j) for j in range(radius+1) for i in range(-radius, radius+1)
                   if max(abs(i), j) == radius and (j or i > 0) and np.hypot(i, j) <= 3.61]
        pairs = []
        for dx, dy in offsets:
            u, v = x[src]+dx, y[src]+dy
            valid = (u >= 0) & (u < w) & (v < h)
            a = src[valid]
            b = index[v[valid], u[valid]]
            hit = b >= 0
            pairs.append(np.column_stack((a[hit], b[hit])))
        a, b = np.concatenate(pairs).T
        step = _unit(uv[b]-uv[a])
        da, db = _dot(step, tangent[a]), _dot(-step, tangent[b])
        align = abs(_dot(tangent[a], tangent[b]))
        good = ((align >= np.cos(np.deg2rad(32 if radius == 1 else 26))) &
                (np.minimum(abs(da), abs(db)) >= np.cos(np.deg2rad(35 if radius == 1 else 26))))
        if quality is not None and z is not None:
            strong = np.minimum(quality[a], quality[b]) >= .31
            curved = (align >= .707) & (np.minimum(abs(da), abs(db)) >= .73)
            # Consistent rotation on the two sides of the chord.
            curved &= abs(da+np.sign(_dot(tangent[a], tangent[b]))*db) <= .25
            good |= strong & curved & (np.linalg.norm(uv[a]-uv[b], axis=1) <= 3.)
        if z is not None:
            za, zb = z[y[a], x[a]], z[y[b], x[b]]
            good &= abs(za-zb) <= .015*np.minimum(za, zb)
            for k in range(1, radius):
                mid_z = z[np.rint(y[a]+(y[b]-y[a])*k/radius).astype(int),
                          np.rint(x[a]+(x[b]-x[a])*k/radius).astype(int)]
                good &= abs(mid_z-za) <= .015*za
        if radius > 1:
            good &= _sample_points(ink, *((uv[a]+uv[b])*.5).T) >= .55*low
        # One continuation per side. Adjacent links always precede bridges.
        score = abs(da)+abs(db)+align - .38*np.linalg.norm(uv[a]-uv[b], axis=1) + .03*(ink[y[a], x[a]]+ink[y[b], x[b]])
        order = np.flatnonzero(good)
        order = order[np.argsort(-score[order], kind="stable")]
        slots = links.ravel()
        ia, ib = 2*a+(da > 0), 2*b+(db > 0)
        for i, j in zip(ia[order].tolist(), ib[order].tolist()):
            if slots[i] < 0 and slots[j] < 0:
                slots[i], slots[j] = j//2, i//2
    return links


def _walk(links):
    seen = set()
    graph = links.tolist()
    for start in np.r_[np.flatnonzero((links < 0).any(1)), np.arange(len(links))].tolist():
        if start in seen:
            continue
        path = []
        prev, i = -1, start
        while i >= 0 and i not in seen:
            path.append(i)
            seen.add(i)
            a, b = graph[i]
            prev, i = i, b if a < 0 or a == prev else a
        if i == start:
            path.append(start)
        if len(path) >= 2:
            yield path


def _ridge_pixels(uv, shape):
    # A subpixel peak at the last pixel + 0.5 can round past an even-sized canvas.
    return np.rint(uv).astype(int).clip(0, [shape[1]-1, shape[0]-1]).T


def _contacts(paths, uv, ink, depth, low):
    """End at a supported corner or T contact. Never continue through a turn."""
    from scipy.spatial import cKDTree

    if len(paths) < 2:
        return
    tree = cKDTree(uv)
    for path in paths:
        if path[0] == path[-1]:
            continue
        for end, inner in ((0, 1), (-1, -2)):
            i = path[end]
            direction = uv[i]-uv[path[inner]]
            best = None
            for j in tree.query_ball_point(uv[i], 1.55):
                if j in path:
                    continue
                delta = uv[j]-uv[i]
                d = np.linalg.norm(delta)
                if d < .35 or direction @ delta < .83*d*np.linalg.norm(direction):
                    continue
                x, y = _ridge_pixels(uv[[i, j]], ink.shape)
                if depth is not None:
                    a, b = depth[y, x]
                    if abs(a-b) > .015*min(a, b):
                        continue
                if min(ink[y, x]) < low:
                    continue
                if best is None or (d, j) < best:
                    best = d, j
            if best is not None:
                path.insert(0 if end == 0 else len(path), best[1])


def _protected_rings(ink, depth, tangent_xy, low):
    """Propose simple cycles only around fully enclosed, small ridge interiors.

    Global closure can disambiguate local links where a ring touches a branch.
    Follow the measured rim, never fit or insert a primitive across a gap.
    """
    contours, hierarchy = cv2.findContours((ink >= low).astype(np.uint8),
                                          cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return
    for c, parent in zip(contours, hierarchy[0, :, 3]):
        if parent < 0 or not 14 <= len(c) <= 82:
            continue
        area = cv2.contourArea(c)
        if not 24 <= area <= 450 or 4*np.pi*area < .48*cv2.arcLength(c, True)**2:
            continue
        if area < .74*cv2.contourArea(cv2.convexHull(c)):
            continue
        x, y = c[:, 0].T
        if len(np.unique(y*ink.shape[1]+x)) != len(c):
            continue
        z = depth[y, x]
        prev = np.roll(z, 1)
        if not np.isfinite(z).all() or z.min() <= 0 or (abs(z-prev) > .015*np.minimum(z, prev)).any():
            continue
        if ink[y, x].mean() < .255:
            continue
        # Average the digital staircase before checking the tangent around
        # the entire cycle. Reject accidental holes in dense texture.
        xy = c[:, 0].astype(np.float32)
        t = _unit(np.roll(xy, -2, axis=0)-np.roll(xy, 2, axis=0))
        alignment = abs(_dot(t, tangent_xy[y, x]))
        if alignment.mean() < .85 or (alignment < .6).mean() > .18:
            continue
        yield x, y, t

def _can_close(path, uv, depth, ink, low, tangent):
    if depth is None or len(path) < 8:
        return False
    start, nxt, prev, end = uv[[path[0], path[1], path[-2], path[-1]]]
    delta = start-end
    d = np.linalg.norm(delta)
    if not .3 < d <= 3.:
        return False
    directions = _unit(np.stack((end-prev, nxt-start)))
    axes = tangent[[path[-1], path[0]]]
    axes = axes*np.sign(_dot(directions, axes))[:, None]
    if min(_unit(directions+.9*axes) @ delta) < .69*d:
        return False
    samples = end + np.linspace(0., 1., 5)[:, None]*delta
    x, y = _ridge_pixels(samples, ink.shape)
    z = depth[y, x]
    return (z.min() > 0 and np.ptp(z) <= .015*z.min() and
            _sample_points(ink, *samples[2:3].T)[0] >= .45*low)


def trace_oriented_ridges(ink, depth=None, normal_dir=None, confidence=None, dark_rgb=None,
                          *, low_thresh=.125, high_thresh=.215, tangent_xy=None, detail_confidence=None):
    """Return batched centerlines, widths, evidence and path offsets, or None."""
    ink = np.nan_to_num(np.asarray(ink, np.float32)).clip(0, 1)
    active = ink >= low_thresh
    if depth is not None:
        depth = np.asarray(depth, np.float32)
        active &= np.isfinite(depth) & (depth > 0)
    y, x = np.nonzero(active)
    if not len(x):
        return None
    n, coherence = _orientation(ink, depth, x, y, normal_dir)
    if tangent_xy is not None:
        t = np.asarray(tangent_xy, np.float32)[y, x]
        supplied = _unit(np.column_stack((t[:, 1], -t[:, 0])))
        supplied *= np.where(_dot(n, supplied) < 0., -1., 1.)[:, None]
        # Localize thin ridges using the response tensor, steer ambiguous
        # junctions and broad folds by the physical tangent.
        weight = (.75-.50*coherence)[:, None]
        n = _unit((1.-weight)*n+weight*supplied)
    xy = np.column_stack((x, y)).astype(np.float32)
    left, right = [_sample_points(ink, *p.T) for p in (xy-n, xy+n)]
    peak = ink[y, x]
    denom = 2*peak-left-right
    keep = (peak >= np.maximum(left, right)-.001) & (denom > 1e-4)
    # A diagonal ridge can have two directional maxima in the same
    # transverse pixel row. Resolve the tie before predicting continuations.
    across_x = abs(n[:, 0]) >= abs(n[:, 1])
    dx, dy = across_x.astype(int), (~across_x).astype(int)
    minus = ink[np.maximum(y-dy, 0), np.maximum(x-dx, 0)]
    plus = ink[np.minimum(y+dy, ink.shape[0]-1), np.minimum(x+dx, ink.shape[1]-1)]
    beyond = ink[np.minimum(y+2*dy, ink.shape[0]-1), np.minimum(x+2*dx, ink.shape[1]-1)]
    keep &= (peak >= minus) & ((peak > plus) | ((peak == plus) & (peak == beyond)))
    if not keep.any():
        return None
    shift = (.5*(right-left)/np.maximum(denom, 1e-4)).clip(-.5, .5)
    rings = []
    if tangent_xy is not None and depth is not None:
        # Reserve continuous cycles before local maxima at nearby branches
        # can steal their samples. The inner rim is refined along the normal.
        lookup = np.full(ink.shape, -1, np.int32)
        lookup[y, x] = np.arange(len(x))
        reserved = np.zeros(ink.shape, np.uint8)
        for rx, ry, t in _protected_rings(ink, depth, tangent_xy, low_thresh):
            ids = lookup[ry, rx]
            if (ids < 0).any() or reserved[ry, rx].any():
                continue
            reserved[ry, rx] = 1
            rings.append(ids)
            axis = np.column_stack((t[:, 1], -t[:, 0]))
            n[ids] = axis
            a, b = [_sample_points(ink, *pts.T) for pts in (xy[ids]-axis, xy[ids]+axis)]
            shift[ids] = (.5*(b-a)/np.maximum(2*peak[ids]-a-b, .01)).clip(-.5, .5)
        if rings:
            keep &= cv2.dilate(reserved, np.ones((3, 3), np.uint8))[y, x] == 0
            keep[reserved[y, x] != 0] = True
            index = keep.cumsum()-1
            rings = [index[ids] for ids in rings]
    uv = (xy + n*shift[:, None])[keep]
    x, y, n, coherence, peak = [v[keep] for v in (x, y, n, coherence, peak)]
    tangent = np.column_stack((-n[:, 1], n[:, 0]))
    geo = np.zeros_like(peak) if confidence is None else np.asarray(confidence)[y, x]
    link_quality = None
    if detail_confidence is not None:
        geo = np.asarray(detail_confidence, np.float32)[y, x]
        link_quality = np.minimum(peak*2., np.maximum(geo, coherence*peak*1.65))
    links = _link(ink, depth, x, y, uv, tangent, low_thresh, link_quality, rings)
    # Hysteresis on oriented components, never across unrelated binary neighbors.
    paths = []
    for path in _walk(links):
        if peak[path].max() < high_thresh and geo[path].max() < .65:
            continue
        if link_quality is not None and path[0] != path[-1] and _can_close(path, uv, depth, ink, low_thresh, tangent):
            path.append(path[0])
        if path[0] == path[-1]:
            if len(path) < 5 or cv2.contourArea(uv[path]) < 1.:
                continue
        elif len(path) <= 5:
            # A single high fold sample on a noisy surface is insufficient.
            # Require sustained support along the short stroke.
            quality = peak[path].mean() * coherence[path].mean()
            if link_quality is not None and (len(path) < 4 or quality < .42):
                continue
            if len(path) < 3 or quality < .46 and (geo[path].mean() < .72 or quality < .27):
                continue
        paths.append(path)
    if not paths:
        return None
    _contacts(paths, uv, ink, depth, low_thresh)
    sizes = np.array(list(map(len, paths)))
    ends = sizes.cumsum()-1
    starts = ends-sizes+1
    ids = np.concatenate(paths)
    closed = ids[starts] == ids[ends]
    idx = np.arange(len(ids))
    prev = np.maximum(idx-1, np.repeat(starts, sizes))
    nxt = np.minimum(idx+1, np.repeat(ends, sizes))
    prev[starts[closed]], nxt[ends[closed]] = ends[closed]-1, starts[closed]+1
    points, normals = uv[ids], n[ids]
    a, b = points-points[prev], points[nxt]-points
    straight = _dot(_unit(a), _unit(b))
    fair = (.28*_dot(b-a, normals)).clip(-.45, .45) * ((straight-.745)/.255).clip(0, 1)
    fair[np.bincount(ids)[ids] > 1] = 0
    points += fair[:, None]*normals
    response = np.maximum(peak[ids], _sample_points(ink, *points.T))
    width = np.zeros_like(response)
    for sign in (-1, 1):
        offsets = sign * np.arange(5, dtype=np.float32) * .5
        p = points[:, None] + normals[:, None]*offsets[None, :, None]
        profile = _sample_points(ink, p[..., 0], p[..., 1])
        profile[:, 0] = response
        below = profile <= .5 * response[:, None]
        k = np.where(below.any(1), below.argmax(1), 4)
        a, b = profile[idx, k-1], profile[idx, k]
        width += .5*(k-1 + np.clip((a-.5*response)/np.maximum(a-b, 1e-6), 0., 1.))
    occupancy = np.zeros_like(ink)
    occupancy[y[ids], x[ids]] = 1.
    density = cv2.GaussianBlur(occupancy, (0, 0), 5.)[y[ids], x[ids]]
    tint = None if dark_rgb is None else _sample_points(dark_rgb, *points.T)
    z = depth[y[ids], x[ids]] if depth is not None else np.full(len(ids), 1e9)
    return dict(uv=points, measured_width=width, width=np.clip(.75+.38*width, .85, 1.95), peak=response,
                coherence=coherence[ids], density=density, geometry=geo[ids], tint=tint,
                depth=z, starts=starts, ends=ends, closed=closed)
