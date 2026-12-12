"""Train-view refinement of sampled object-space strokes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from scipy.special import softmax

from .stem.geometry import limbs
from .edge_roles import project, pixels, unit, memberships
from .schema_and_io import (
    ObjectSpaceCurve,
    ROLES,
    RIM,
    CREASE,
    GENERATOR,
    TEXTURE,
    PATCH,
    RESIDUAL,
    STEM,
    require_camera_split,
    resolve_read_path,
    resolve_write_path,
)


@dataclass
class LineAsset(ObjectSpaceCurve):
    junction_ids: tuple = (-1, -1)
    role_confidence: float = 1.0


def lengths(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def resample(p, n):
    s = np.r_[0.0, np.cumsum(lengths(p))]
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, x) for x in p.T], axis=1)


def edge_maps(v):
    rgb = np.uint8(np.clip(v.rgb * 255, 0, 255))
    mask = cv2.Canny(cv2.GaussianBlur(rgb, (3, 3), 0.7), 40, 95, L2gradient=True)
    alpha = np.uint8(np.clip(v.alpha * 255, 0, 255))
    mask |= cv2.Canny(alpha, 55, 120, L2gradient=True)
    dt = cv2.distanceTransform((mask == 0).astype("B"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dy, dx = np.gradient(np.minimum(dt, 16))
    return dt, dx, dy


def training_maps(view):
    dt, _, _ = edge_maps(view)
    # Locate continuous gradient peaks across the normal to each Canny pixel.
    gray = cv2.cvtColor(view.rgb.astype("f"), cv2.COLOR_RGB2GRAY)
    channels = [cv2.GaussianBlur(field, (3, 3), 0.7) for field in (gray, view.alpha.astype("f"))]
    gradients = [
        np.stack([cv2.Sobel(field, -1, 1, 0), cv2.Sobel(field, -1, 0, 1)], -1) for field in channels
    ]
    power = [np.linalg.norm(g, axis=-1) for g in gradients]
    g = np.where((power[0] >= power[1])[..., None], *gradients)
    strength = np.maximum(*power)
    y, x = np.where(dt == 0)
    nx, ny = unit(g[y, x]).T
    a = map_coordinates(strength, [y - ny, x - nx], order=1, mode="nearest")
    b = map_coordinates(strength, [y + ny, x + nx], order=1, mode="nearest")
    offset = np.clip(0.5 * (a - b) / np.minimum(a + b - 2 * strength[y, x], -1e-6), -0.5, 0.5)
    # Store the local signed normal residual as an affine function of pixel xy.
    normal = np.zeros((*dt.shape, 3), "f")
    normal[y, x] = np.stack([nx, ny, -(nx * x + ny * y + offset)], axis=-1)
    nearest = distance_transform_edt(dt > 0, return_distances=False, return_indices=True)
    return dt, normal[tuple(nearest)]


def visible(p, v):
    uv, z = project(p, v)
    ij = pixels(uv, v)
    ok = (
        (z > 0)
        & (v.alpha[ij] > 0.12)
        & (v.front_depth[ij] > 0)
        & (abs(v.front_depth[ij] - z) <= np.maximum(0.016 * z, 4 * z / v.fx))
        & ((uv >= 1) & (uv < [v.width - 2, v.height - 2])).all(-1)
    )
    return uv, z, ok


def bilinear(field, uv):
    return map_coordinates(field, uv.T[::-1], order=1, mode="nearest", prefilter=False)


def nearest_span(points, path):
    """Closest points on continuous segments, including their local tangents."""
    d = np.diff(path, axis=0)
    rel = points[:, None] - path[:-1]
    u = np.clip(np.einsum("ijk,jk->ij", rel, d) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    q = path[:-1] + u[..., None] * d
    dist = np.linalg.norm(points[:, None] - q, axis=2)
    i = np.arange(len(points))
    j = dist.argmin(1)
    return dist[i, j], q[i, j], unit(d[j])


def separate_optical_edges(a, b, maps):
    """Keep parallel spans when a training image resolves two distinct ridges."""
    for view, (dt, _) in maps:
        ua, _, va = visible(a, view)
        ub, _, vb = visible(b, view)
        both = va & vb
        if not both.any():
            continue
        da, db = bilinear(dt, ua), bilinear(dt, ub)
        middle = bilinear(dt, (ua + ub) * 0.5)
        resolved = both & (np.maximum(da, db) < 1.8) & (middle > np.maximum(da, db) + 0.8)
        if resolved.sum() >= max(2, 0.35 * both.sum()):
            return True
    return False


def fuse(curves, spacing, maps, counts=None):
    sample = np.array([resample(c.points_3d, 11) for c in curves])
    lower = np.array([c.points_3d.min(0) for c in curves])
    upper = np.array([c.points_3d.max(0) for c in curves])
    absorbed = tails = 0
    span = np.array([lengths(c.points_3d).sum() for c in curves])
    width = np.array([c.width_world for c in curves])
    radius = np.maximum(2.2 * width, 2.8 * spacing)
    authority = (
        np.array([max(0.01, c.confidence) * max(1, len(c.supporting_views)) for c in curves]) * span
    )
    used = set()
    out, scales = [], []
    for i in np.lexsort((-authority, -span)):
        if i in used:
            continue
        used.add(i)
        c = curves[i]
        p = c.points_3d.copy()
        votes = np.ones((len(p), 1)) * authority[i]
        attrs = np.array([c.width_world, c.confidence])
        mass = authority[i]
        representative = c
        views = set(c.supporting_views)
        padding = np.maximum(radius[i], radius)[:, None]
        nearby = np.flatnonzero(
            np.all((upper + padding >= lower[i]) & (lower - padding <= upper[i]), axis=1)
        )
        for j in nearby:
            if j == i or j in used or span[j] > 1.1 * span[i]:
                continue
            tol = max(radius[i], radius[j])
            dist, q, t = nearest_span(sample[j], c.points_3d)
            aligned = abs((unit(np.gradient(sample[j], axis=0)) * t).sum(1)) >= np.cos(np.deg2rad(24))
            # Check axial extent too: end-to-end fragments are continuations.
            residual = sample[j] - q
            covered = aligned & (dist <= tol) & (abs((residual * t).sum(1)) < 0.12 * span[j] + 1e-9)
            overlap = covered.mean()
            if overlap < 0.45:
                continue
            # Keep protruding tails for chaining instead of deleting unique geometry.
            if separate_optical_edges(sample[j][covered], q[covered], maps):
                continue
            # Keep unique runs in their original geometry, including curved tails.
            if not covered.all():
                shorter = curves[j].points_3d
                arc = np.r_[0.0, np.cumsum(lengths(shorter))]
                grid = np.linspace(0, arc[-1], len(covered))
                runs = np.flatnonzero(np.diff(np.r_[False, ~covered, False]))
                # Intermittent matches on curved tracks can leave distinct interior
                # geometry. Defer fusion when that geometry exits the support tube.
                if any(
                    start > 0 and stop < len(grid) and np.any(dist[start:stop] > tol)
                    for start, stop in runs.reshape(-1, 2)
                ):
                    continue
                for start, stop in runs.reshape(-1, 2):
                    if np.max(dist[start:stop]) <= tol:
                        continue
                    lo, hi = grid[max(0, start - 1)], grid[min(stop, len(grid) - 1)]
                    tail = np.vstack(
                        (
                            sample[j, max(0, start - 1)],
                            shorter[(arc > lo) & (arc < hi)],
                            sample[j, min(stop, len(grid) - 1)],
                        )
                    )
                    if lengths(tail).sum() > 1e-9:
                        out.append(replace(curves[j], points_3d=tail))
                        scales.append(spacing[j])
                        tails += 1
            dist, q, t = nearest_span(c.points_3d, curves[j].points_3d)
            valid = (dist <= tol) & (abs(((c.points_3d - q) * t).sum(1)) < 0.12 * span[j] + 1e-9)
            weight = authority[j] * valid[:, None]
            p += (q - p) * weight / (votes + weight)
            votes += weight
            attrs += (
                (np.array([curves[j].width_world, curves[j].confidence]) - attrs)
                * authority[j]
                / (mass + authority[j])
            )
            mass += authority[j]
            if anchored(curves[j]) and not anchored(representative):
                representative = curves[j]
            views.update(curves[j].supporting_views)
            used.add(j)
            absorbed += 1
        out.append(
            replace(
                representative,
                points_3d=p,
                width_world=float(attrs[0]),
                confidence=float(attrs[1]),
                supporting_views=sorted(views),
            )
        )
        scales.append(spacing[i])
    if counts is not None:
        counts.update(absorbed=absorbed, unique_tails=tails)
    return out, np.asarray(scales)


def ends(curves):
    p = np.array([[c.points_3d[0], c.points_3d[-1]] for c in curves]).reshape(-1, 3)
    t = np.array(
        [
            [
                c.points_3d[0] - c.points_3d[min(3, len(c.points_3d) - 1)],
                c.points_3d[-1] - c.points_3d[max(-4, -len(c.points_3d))],
            ]
            for c in curves
        ]
    )
    return p, unit(t.reshape(-1, 3))


def nearby_pairs(p, radius):
    tree = cKDTree(p)
    # Search by each endpoint's own radius to avoid a scene-wide maximum query.
    rows = tree.query_ball_point(p, radius)
    return np.array(
        [
            (i, j)
            for i, row in enumerate(rows)
            for j in row
            if i < j and np.linalg.norm(p[i] - p[j]) <= radius[j]
        ],
        int,
    ).reshape(-1, 2)


def chain(curves, spacing, maps, tree):
    p, t = ends(curves)
    widths = np.array([c.width_world for c in curves])
    spans = np.array([lengths(c.points_3d).sum() for c in curves])
    short = np.maximum(3 * spacing, 2.8 * widths)
    extended = np.minimum(0.85 * spans, np.maximum(6 * widths, 6.5 * spacing))
    r = np.repeat(np.maximum(short, extended), 2)
    a, b = nearby_pairs(p, r).T
    delta = p[b] - p[a]
    gap = np.linalg.norm(delta, axis=1)
    line = unit(delta)
    alignment = -(t[a] * t[b]).sum(1)
    forward = np.minimum((line * t[a]).sum(1), (-line * t[b]).sum(1))
    tight = alignment >= np.cos(np.deg2rad(20))
    lateral = np.maximum(
        np.linalg.norm(np.cross(delta, t[a]), axis=1), np.linalg.norm(np.cross(delta, t[b]), axis=1)
    )
    limit = np.maximum(1.8 * widths, 2.2 * spacing)
    extended_ok = (
        tight
        & (lateral <= np.minimum(limit[a // 2], limit[b // 2]))
        & (gap <= np.minimum(extended[a // 2], extended[b // 2]))
    )
    short_ok = gap <= np.minimum(short[a // 2], short[b // 2])
    # Staggered collinear endpoints can overlap axially. Trim both ends to a
    # common cross-section before joining, avoiding a backward zigzag.
    overlap = (
        tight
        & (forward <= 0)
        & (lateral <= np.minimum(limit[a // 2], limit[b // 2]))
        & (gap < 0.55 * np.minimum(spans[a // 2], spans[b // 2]))
        & short_ok
    )
    good = (
        (a // 2 != b // 2)
        & (alignment >= np.cos(np.deg2rad(32)))
        & (
            (short_ok & ((gap < 1e-9) | (forward >= np.cos(np.deg2rad(32)))))
            | (extended_ok & (forward > 0))
            | overlap
        )
    )
    a, b, gap, alignment = a[good], b[good], gap[good], alignment[good]
    bridge = p[a, None] + (p[b] - p[a])[:, None] * np.array([0.25, 0.5, 0.75])[None, :, None]
    distance, nearest = tree.query(bridge)
    local = tree.query(tree.data[nearest], k=2)[0][..., 1]
    near_surface = np.all(distance <= 2 * local, axis=1)
    observed = np.zeros(len(a), int)
    supported = observed.copy()
    midpoint = np.zeros(len(a), bool)
    for v, (dt, _) in maps:
        uv, _, ok = visible(bridge, v)
        error = bilinear(dt, uv.reshape(-1, 2)).reshape(ok.shape)
        observed += ok.all(1)
        supported += (ok & (error <= 2.2)).all(1)
        midpoint |= ok[:, 1] & (error[:, 1] <= 2.5)
    seen = (short_ok[good] & midpoint & ((gap < 1e-9) | (forward[good] >= np.cos(np.deg2rad(32))))) | (
        near_surface & (supported >= np.clip(observed, 1, 2)) & extended_ok[good]
    )
    staggered = overlap[good]
    seen |= staggered & (supported >= np.clip(observed, 1, 2))
    link = {}
    trim = {}
    for k in np.argsort(gap / r[a] + 2 * (1 - alignment)):
        if seen[k] and a[k] not in link and b[k] not in link:
            if staggered[k]:
                left, right = a[k], b[k]
                axis = unit(t[left] - t[right])
                midpoint_3d = (p[left] + p[right]) / 2
                hit = []
                for endpoint in (left, right):
                    path = curves[endpoint // 2].points_3d[:: 1 if endpoint % 2 == 0 else -1]
                    h = (path - midpoint_3d) @ axis
                    crossing = np.flatnonzero(h[1:] * h[:-1] <= 0)
                    if not len(crossing):
                        break
                    j = crossing[0]
                    f = abs(h[j]) / max(abs(h[j]) + abs(h[j + 1]), 1e-12)
                    hit.append((j, path[j] + f * (path[j + 1] - path[j])))
                if len(hit) != 2:
                    continue
                first = resample(np.array([p[left], hit[0][1]]), 7)
                _, other, _ = nearest_span(first, curves[right // 2].points_3d)
                if separate_optical_edges(first, other, maps):
                    continue
                pos = (hit[0][1] + hit[1][1]) / 2
                trim[left], trim[right] = (hit[0][0] + 1, pos), (hit[1][0] + 1, pos)
            link[a[k]], link[b[k]] = b[k], a[k]
    return join_paths(curves, spacing, link, trim)


def join_paths(curves, spacing, link, trim):
    done = set()
    out, scales = [], []
    for start in sorted(range(2 * len(curves)), key=lambda k: k in link):
        if start // 2 in done:
            continue
        k = start
        parts, ids = [], []
        while k // 2 not in done:
            i = k // 2
            done.add(i)
            ids.append(i)
            pts = curves[i].points_3d[:: 1 if k % 2 == 0 else -1]
            start_cut, start_pos = trim.get(k, (0, None))
            end_cut, end_pos = trim.get(k ^ 1, (0, None))
            if start_pos is not None:
                parts.append(start_pos[None])
            parts.append(pts[start_cut : len(pts) - end_cut])
            if end_pos is not None:
                parts.append(end_pos[None])
            last = k ^ 1
            if last not in link:
                break
            k = link[k ^ 1]
        if last in link and link[last] == start:
            parts.append(parts[0][:1])
        base = max(
            ids,
            key=lambda i: (
                anchored(curves[i]),
                lengths(curves[i].points_3d).sum() * curves[i].confidence,
            ),
        )
        points = np.concatenate(parts)
        points = points[np.r_[True, lengths(points) > 0]]
        out.append(
            replace(
                curves[base],
                points_3d=points,
                junction_ids=(
                    curves[start // 2].junction_ids[start % 2],
                    curves[last // 2].junction_ids[last % 2],
                ),
                supporting_views=sorted(set().union(*(curves[i].supporting_views for i in ids))),
            )
        )
        scales.append(np.median(spacing[ids]))
    return out, np.array(scales)


def snap_tip(path, end, target):
    oriented = path if end == 0 else path[::-1]
    displacement = target - oriented[0]
    if np.any(displacement):
        arc = np.r_[0, np.cumsum(lengths(oriented))]
        reach = max(1e-12, min(0.45 * arc[-1], 3 * np.linalg.norm(displacement)))
        u = np.clip(1 - arc / reach, 0, 1)
        oriented += (u * u * (3 - 2 * u))[:, None] * displacement
        oriented[0] = target


def topology(curves, spacing):
    p, t = ends(curves)
    radius = np.maximum(2.5 * spacing, [2.2 * c.width_world for c in curves])
    # A snap must stay local relative to both incident stroke lengths.
    radius = np.minimum(radius, [0.22 * lengths(c.points_3d).sum() for c in curves])
    pairs = nearby_pairs(p, np.repeat(radius, 2))
    nodes = {}
    junctions = []

    def assign(ids, pos):
        jid = len(junctions)
        junctions.append(pos)
        nodes.update((i, jid) for i in ids)
        return jid

    for a, b in sorted(pairs, key=lambda ab: np.linalg.norm(p[ab[0]] - p[ab[1]])):
        if a // 2 == b // 2 and lengths(curves[a // 2].points_3d).sum() < 4 * radius[a // 2]:
            continue
        if a not in nodes and b not in nodes:
            assign((a, b), (p[a] + p[b]) / 2)
        elif (a in nodes) != (b in nodes):
            known, new = (a, b) if a in nodes else (b, a)
            if np.linalg.norm(p[new] - junctions[nodes[known]]) < radius[new // 2]:
                nodes[new] = nodes[known]

    paths = []
    for c, scale in zip(curves, spacing):
        arc = np.r_[0, np.cumsum(lengths(c.points_3d))]
        count = int(np.clip(arc[-1] / max(scale, 1e-8), 8, 256))
        sites = np.unique(np.r_[arc, np.linspace(0, arc[-1], count)])
        paths.append(np.column_stack([np.interp(sites, arc, x) for x in c.points_3d.T]))
    for i, path in enumerate(paths):
        for k, end in enumerate((0, -1)):
            if 2 * i + k in nodes:
                snap_tip(path, end, junctions[nodes[2 * i + k]])
    # Segment bounding spheres make the broad phase complete even when the
    # closest contact falls between two widely spaced samples on a long span.
    midpoints = np.concatenate([(q[:-1] + q[1:]) * 0.5 for q in paths])
    half = np.concatenate([lengths(q) * 0.5 for q in paths])
    owner = np.repeat(np.arange(len(paths)), [len(q) - 1 for q in paths])
    tree = cKDTree(midpoints)
    insertions = defaultdict(list)
    longest_half = half.max()
    groups = defaultdict(list)
    for k in range(len(p)):
        groups[nodes.get(k, -1 - k)].append(k)
    for jid, members in groups.items():
        endpoint = junctions[jid] if jid >= 0 else p[members[0]]
        incident = np.asarray(members) // 2
        limit = min(radius[incident])
        adjacent = np.asarray(tree.query_ball_point(endpoint, limit + longest_half), dtype=int)
        candidates = adjacent[
            np.linalg.norm(midpoints[adjacent] - endpoint, axis=1) <= limit + half[adjacent]
        ]
        best = None
        for i in np.setdiff1d(np.unique(owner[candidates]), incident):
            q = paths[i]
            delta = np.diff(q, axis=0)
            frac = np.clip(
                ((endpoint - q[:-1]) * delta).sum(1) / np.maximum((delta * delta).sum(1), 1e-18), 0, 1
            )
            candidates = q[:-1] + frac[:, None] * delta
            distances = np.linalg.norm(candidates - endpoint, axis=1)
            h = distances.argmin()
            pos = candidates[h]
            if (
                distances[h] > min(radius[i], limit)
                or np.all(abs(t[members] @ unit(delta[h])) > 0.82)
                or min(np.linalg.norm(q[[0, -1]] - pos, axis=1)) <= radius[i]
            ):
                continue
            if best is None or distances[h] < best[0]:
                best = distances[h], i, h, frac[h], pos
        if best is not None:
            _, i, h, f, pos = best
            contact = next(
                (j for _, _, j in insertions[i] if np.linalg.norm(junctions[j] - pos) < 1e-9), None
            )
            if contact is None:
                if jid < 0:
                    contact = assign(members, pos)
                else:
                    contact = jid
                    junctions[jid] = pos
                insertions[i].append((h, f, contact))
            nodes.update((k, contact) for k in members)
    out = []
    for i, (c, q) in enumerate(zip(curves, paths)):
        ja, jb = nodes.get(2 * i, -1), nodes.get(2 * i + 1, -1)
        for end, jid in ((0, ja), (-1, jb)):
            if jid >= 0:
                snap_tip(q, end, junctions[jid])
        for h, _, jid in sorted(insertions[i], reverse=True):
            q = np.insert(q, h + 1, junctions[jid], axis=0)
        # Keep exact inserted coordinates if two knots coincide numerically.
        pins = {tuple(junctions[j]) for _, _, j in insertions[i]}
        pins.update(tuple(junctions[j]) for j in (ja, jb) if j >= 0)
        for index in np.flatnonzero(lengths(q) < 1e-11):
            if tuple(q[index + 1]) in pins:
                q[index] = q[index + 1]
            else:
                q[index + 1] = q[index]
        q = q[np.r_[True, lengths(q) > 0]]
        out.append(replace(c, points_3d=q, junction_ids=(ja, jb)))
    return out, np.asarray(junctions).reshape(-1, 3)


def continue_at_nodes(curves, spacing, junctions):
    """Trace straight through a shared vertex while retaining its branch contacts."""
    rows = defaultdict(list)
    for i, c in enumerate(curves):
        for end, j in enumerate(c.junction_ids):
            if j >= 0:
                rows[j].append(2 * i + end)
    _, tangent = ends(curves)
    link = {}
    for row in rows.values():
        candidates = sorted(
            (tangent[a] @ tangent[b], a, b) for a, b in combinations(row, 2) if a // 2 != b // 2
        )
        for dot, a, b in candidates:
            if dot > -np.cos(np.deg2rad(32)):
                break
            if a not in link and b not in link:
                link[a], link[b] = b, a
    curves, spacing = join_paths(curves, spacing, link, {})
    # Remove only vertices that have become ordinary interior samples.
    vertices = {tuple(p): i for i, p in enumerate(junctions)}
    degree = np.zeros(len(junctions), int)
    for c in curves:
        for j in c.junction_ids:
            if j >= 0:
                degree[j] += 1
        for j in {vertices[tuple(p)] for p in c.points_3d[1:-1] if tuple(p) in vertices}:
            degree[j] += 1
    keep = degree >= 2
    remap = np.where(keep, np.cumsum(keep) - 1, -1)
    for c in curves:
        c.junction_ids = tuple(remap[j] if j >= 0 else -1 for j in c.junction_ids)
    return curves, spacing, junctions[keep]


def regularize(curves, net, cfg):
    planes = memberships(net, "planar_patches", "plane_id")
    normals = {p["plane_id"]: unit(np.asarray(p["normal"])) for p in net.get("planar_patches", [])}
    by_j, groups = defaultdict(list), defaultdict(list)
    unary = []
    p, t = ends(curves)
    for i, c in enumerate(curves):
        plane = sorted(planes.get(c.curve_id, []))
        intersection = any(abs(normals[a] @ normals[b]) < 0.85 for a, b in combinations(plane, 2))
        for name, key in [
            ("planes", tuple(plane) if intersection else None),
            ("axis", c.coaxial_family_id),
            ("generator", c.generator_id),
        ]:
            if key is not None:
                groups[name, key].append(i)
        for k, j in enumerate(c.junction_ids):
            if j >= 0:
                by_j[j].append(2 * i + k)
        crease = min(
            c.dihedral_deg / cfg.crease_dihedral_min_deg, c.side_support_balance / cfg.side_balance_min
        )
        rim = max(
            c.depth_step_ratio / cfg.depth_step_min,
            c.alpha_drop / cfg.alpha_drop_min,
            cfg.side_balance_min / max(0.01, c.side_support_balance),
        )
        # Input role carries the ray-grazing and swept-envelope tests in edge_roles.
        evidence = np.array(
            [
                min(2, rim),
                max(min(2, crease), 2 * intersection),
                max(
                    2.5 * (c.generator_id is not None),
                    2.0 * (c.physical_role == GENERATOR and (crease < 1 or rim >= 1)),
                ),
                1 + min(0.4, c.albedo_contrast),
            ]
        )
        evidence[ROLES.index(c.physical_role)] += 1.15
        if c.physical_role == TEXTURE and rim < 1 and crease < 1:
            evidence[:3] -= 3
        unary.append(evidence)
    edges = [
        (a // 2, b // 2)
        for row in by_j.values()
        for a, b in combinations(row, 2)
        if a // 2 != b // 2 and t[a] @ t[b] < -0.866
    ]
    # Remaining straight continuations include optically aligned free tips.
    # Their neighborhood is defined on the geometry that will be serialized.
    pairs = nearby_pairs(p, np.repeat([2.5 * c.width_world for c in curves], 2))
    edges = set(edges)
    edges.update(
        (a // 2, b // 2) for a, b in pairs if a // 2 != b // 2 and t[a] @ t[b] < -np.cos(np.deg2rad(25))
    )
    edges = sorted(edges)
    unary = np.array(unary)
    prob = softmax(unary, axis=1)
    for _ in range(4):
        msg = np.zeros_like(prob)
        degree = np.zeros(len(prob))
        for a, b in edges:
            msg[a] += prob[b]
            msg[b] += prob[a]
            degree[[a, b]] += 1
        for row in groups.values():
            if len(row) > 1:
                msg[row] += prob[row].mean(0)
                degree[row] += 1
        prob = softmax(unary + 2.8 * msg / np.maximum(degree[:, None], 1), axis=1)
    for c, row in zip(curves, prob):
        c.physical_role = ROLES[row.argmax()]
        c.is_barrier = c.physical_role in (RIM, CREASE)
        c.role_confidence = float(row.max())


def fair_spline(p, tree, bound, tolerance, free):
    """Fit the coarsest admissible clamped spline, preserving both endpoints."""
    arc = np.r_[0.0, np.cumsum(lengths(p))]
    if arc[-1] < 1e-12:
        return p
    u = arc / arc[-1]
    chord = p[0] + u[:, None] * (p[-1] - p[0])

    # A closed rim must retain its circumference. For open curves the
    # endpoint span is the lower bound, independent of interior staircase noise.
    end_span = np.linalg.norm(p[-1] - p[0])
    minimum_length = 0.7 * arc[-1] if end_span < 0.03 * arc[-1] else 0.9 * end_span

    def admissible(q):
        if lengths(q).sum() < minimum_length:
            return False
        return np.max(np.linalg.norm(q - p, axis=1)) <= 1.6 * tolerance and np.all(
            tree.query(q)[0] <= bound + 1e-8
        )

    if end_span < 1e-10 and len(p) >= 8:
        for count in (8, 12, 20, 32):
            if count >= len(p):
                break
            control = resample(p, count + 1)
            control[-1] = control[0]
            q = CubicSpline(np.linspace(0, 1, count + 1), control, bc_type="periodic")(u)
            q[[0, -1]] = p[[0, -1]]
            if admissible(q):
                return q

    chord[[0, -1]] = p[[0, -1]]
    # Fit free endpoints jointly over all samples. This preserves a straight
    # primitive under image forces that would otherwise bow its interior.
    basis = np.column_stack((1 - u, u))
    free = np.asarray(free, bool)
    control = p[[0, -1]].copy()
    if free.any():
        residual = p - basis[:, ~free] @ control[~free]
        control[free] = np.linalg.lstsq(basis[:, free], residual, rcond=1e-8)[0]
    line = basis @ control
    if admissible(line):
        return line
    if admissible(chord):
        return chord
    for count in (4, 6, 10, 18, 34):
        if count > len(p):
            break
        knots = np.r_[np.zeros(3), np.linspace(0, 1, count - 2), np.ones(3)]
        basis = BSpline(knots, np.eye(count), 3)(u)
        penalty = 0.08 * count * np.diff(np.eye(count), n=2, axis=0)
        design = np.vstack((basis, penalty))
        observations = np.vstack((p, np.zeros((len(penalty), 3))))
        interior = np.linalg.lstsq(
            design[:, 1:-1], observations - design[:, [0, -1]] @ p[[0, -1]], rcond=1e-7
        )[0]
        q = basis @ np.vstack((p[0], interior, p[-1]))
        if admissible(q):
            return q
    return p


def refit(curves, maps, tree, junctions):
    sizes = [len(c.points_3d) for c in curves]
    offsets = np.r_[0, np.cumsum(sizes)]
    p = np.concatenate([c.points_3d for c in curves])
    origin = p.copy()
    left = np.arange(len(p)) - 1
    right = left + 2
    left[offsets[:-1]] += 1
    right[offsets[1:] - 1] -= 1
    fixed = np.zeros(len(p), bool)
    for i, c in enumerate(curves):
        fixed[[offsets[i], offsets[i + 1] - 1]] = np.array(c.junction_ids) >= 0
        # Preserve a sharp corner only when the turn persists beyond its immediate neighbors.
        path = c.points_3d
        delta = unit(np.diff(path, axis=0))
        sharp = np.flatnonzero((delta[:-1] * delta[1:]).sum(1) < np.cos(np.deg2rad(38))) + 1
        if len(sharp):
            arc = np.r_[0.0, np.cumsum(lengths(path))]
            window = max(3 * c.width_world, 0.08 * arc[-1])
            lo = np.maximum(0, np.searchsorted(arc, arc[sharp] - window) - 1)
            hi = np.minimum(len(path) - 1, np.searchsorted(arc, arc[sharp] + window))
            before = path[sharp] - path[lo]
            after = path[hi] - path[sharp]
            straight = (
                (np.linalg.norm(before, axis=1) > 0.995 * (arc[sharp] - arc[lo]))
                & (np.linalg.norm(after, axis=1) > 0.995 * (arc[hi] - arc[sharp]))
                & (arc[sharp] - arc[lo] >= window)
                & (arc[hi] - arc[sharp] >= window)
            )
            corners = straight & ((unit(before) * unit(after)).sum(1) < np.cos(np.deg2rad(38)))
            fixed[offsets[i] + sharp[corners]] = True
    if len(junctions):
        fixed |= cKDTree(junctions).query(p)[0] == 0
    initial, ids = tree.query(p)
    spacing = tree.query(tree.data[ids], k=2)[0][:, 1]
    bound = np.maximum.reduce([initial, spacing, np.repeat([c.width_world for c in curves], sizes)])
    # Refresh multiview Gauss-Newton linearizations every five damped updates.
    for step in range(25):
        if step % 5 == 0:
            start = p.copy()
            grad = np.zeros_like(p)
            hessian = np.zeros((len(p), 3, 3))
            for v, (dt, field) in maps:
                uv, z, ok = visible(p, v)
                ok &= dt[pixels(uv, v)] < 6
                u = uv[ok]
                # Bilinearly interpolate the local signed edge equations.
                normal = np.stack([bilinear(field[..., j], u) for j in range(3)], axis=1)
                residual = (normal[:, :2] * u).sum(1) + normal[:, 2]
                g = normal[:, :2] * [v.fx, v.fy]
                normalized = (u - [v.cx, v.cy]) / [v.fx, v.fy]
                jac = np.column_stack([g, -(g * normalized).sum(1)]) @ v.w2c[:3, :3] / z[ok, None]
                grad[ok] += jac * residual[:, None]
                hessian[ok] += jac[:, :, None] * jac[:, None, :]
            near = tree.data[tree.query(p)[1]]
            damped = hessian + np.eye(3) / np.maximum(bound[:, None, None], 1e-8) ** 2
            target = start - np.linalg.solve(damped, grad[..., None])[..., 0]
        optical = target - p
        distance = np.linalg.norm(near - p, axis=1)
        surface = unit(near - p) * np.clip(distance - 1.5 * spacing, 0, spacing)[:, None]
        lap = (p[left] + p[right]) / 2 - p
        lap[offsets[:-1]] = lap[offsets[1:] - 1] = 0
        move = 0.16 * optical + 0.46 * lap + 0.025 * (origin - p) + 0.04 * surface
        q = p + move
        # Project onto the ball around a known active surface sample.
        q = (
            near
            + (q - near)
            * np.minimum(1, bound / np.maximum(np.linalg.norm(q - near, axis=1), 1e-12))[:, None]
        )
        p[~fixed] = q[~fixed]
    for i, c in enumerate(curves):
        pts = p[offsets[i] : offsets[i + 1]].copy()
        sl = slice(offsets[i], offsets[i + 1])
        # Permit one local inter-Gaussian interval about the original support
        # tube, including at Voronoi boundaries between adjacent surfels.
        local_bound = bound[sl] + spacing[sl]
        tolerance = max(c.width_world, np.median(spacing[sl]) * 1.35, 1e-8)
        pins = fixed[sl]
        breaks = np.unique(np.r_[0, np.flatnonzero(pins), len(pts) - 1])
        for a, b in zip(breaks, breaks[1:]):
            section = slice(a, b + 1)
            pts[section] = fair_spline(
                pts[section], tree, local_bound[section], tolerance, ~pins[[a, b]]
            )
        # One pixel footprint in supporting views constrains the physical ribbon.
        footprints = []
        for v, _ in maps:
            if v.view_name in c.supporting_views:
                z = pts[len(pts) // 2] @ v.w2c[2, :3] + v.w2c[2, 3]
                if z > 0:
                    footprints.append(z / np.sqrt(v.fx * v.fy))
        if footprints:
            c.width_world = float(
                np.clip(c.width_world, 0.55 * np.median(footprints), 3 * np.median(footprints))
            )
        c.points_3d = pts
        c.tangents_3d = unit(np.gradient(pts, axis=0))
        c.primitive_type = "CUBIC_SPLINE_SAMPLES"


def fit_open_extents(curves, maps, tree):
    """Recover optically supported stroke tips, stopping at the first unsupported sample."""
    ends_3d, tangent = ends(curves)
    free = np.array([j < 0 for c in curves for j in c.junction_ids])
    if not free.any():
        return
    which = np.flatnonzero(free)
    tip, direction = ends_3d[free], tangent[free]
    distance, nearest = tree.query(tip)
    spacing = tree.query(tree.data[nearest], k=2)[0][:, 1]
    width = np.array([curves[k // 2].width_world for k in which])
    arc = np.array([lengths(curves[k // 2].points_3d).sum() for k in which])
    reach = np.minimum(0.55 * arc, np.maximum(7.5 * spacing, 7.5 * width))
    offsets = reach[:, None] * np.linspace(0.125, 1, 8)
    sample = tip[:, None] + direction[:, None] * offsets[..., None]
    count = np.zeros(offsets.shape, int)
    visible_count = np.zeros_like(count)
    for view, (dt, normal) in maps:
        uv, _, seen = visible(sample, view)
        t = unit(uv - project(tip, view)[0][:, None])
        ij = pixels(uv, view)
        alignment = abs((normal[ij][..., :2] * t).sum(-1))
        count += seen & (dt[ij] <= 2.0) & (alignment < 0.55)
        visible_count += seen
    surface = tree.query(sample)[0] <= (np.maximum(distance, spacing) + spacing)[:, None]
    good = surface & (count >= 2) & (count * 2 >= visible_count)
    n = np.cumprod(good, axis=1).sum(1)
    for row in np.flatnonzero(n):
        k = which[row]
        c = curves[k // 2]
        q = sample[row, n[row] - 1]
        c.points_3d = np.vstack((c.points_3d, q)) if k % 2 else np.vstack((q, c.points_3d))
        c.tangents_3d = unit(np.gradient(c.points_3d, axis=0))


def compact_samples(curve, junctions):
    """Drop redundant spline samples within one percent of the ribbon width."""
    p = curve.points_3d
    if len(p) <= 8:
        return
    # Retain the endpoint tangent stencils and each exact interior contact.
    pins = [i for i in range(4, len(p) - 4) if tuple(p[i]) in junctions]
    keep = set(range(4)) | set(range(len(p) - 4, len(p))) | set(pins)
    bounds = [3, *pins, len(p) - 4]
    spans = list(zip(bounds, bounds[1:]))
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        delta = p[b] - p[a]
        relative = p[a + 1 : b] - p[a]
        u = np.clip((relative @ delta) / max(delta @ delta, 1e-24), 0, 1)
        error = np.linalg.norm(relative - u[:, None] * delta, axis=1)
        k = np.argmax(error)
        if error[k] > 0.01 * curve.width_world:
            i = a + 1 + k
            keep.add(i)
            spans.extend(((a, i), (i, b)))
    indices = sorted(keep)
    curve.points_3d = p[indices]
    curve.tangents_3d = curve.tangents_3d[indices]


def optical_agreement(probe, curves, maps):
    support, errors = [], []
    threshold = np.array([3.0 if c.physical_role == GENERATOR else 2.5 for c in curves])
    votes = np.zeros(len(curves), int)
    for view, (dt, _) in maps:
        uv, _, seen = visible(probe, view)
        observed = seen.mean(1) >= 0.25
        dist = bilinear(dt, uv.reshape(-1, 2)).reshape(seen.shape)
        field = np.ma.array(dist, mask=~(seen & observed[:, None]))
        votes += np.ma.median(field, axis=1).filled(np.inf) <= threshold
        support.append(observed)
        errors.append(field)
    counts = np.sum(support, axis=0)
    median = np.ma.median(np.ma.concatenate(errors, axis=1), axis=1).filled(np.inf)
    return support, votes / np.maximum(counts, 1), median


def anchored(c):
    return any(x is not None for x in (c.plane_id, c.coaxial_family_id, c.generator_id))


def refine_3d_line_assets(cloud, raw_curves, v05_network, train_views, config, entities=None):
    """Return independent sampled strokes, shared world-space vertices and stage counts.

    Camera evidence is restricted to the supplied training split. For an empty
    raw network, pass its perceived entity graph to seed the same refinement.
    A junction index of -1 denotes a free endpoint.
    """
    require_camera_split(train_views, "train")
    source = list(raw_curves)
    if not source and entities is not None:
        source = synthesize_curves_from_entities(cloud, entities, train_views, config)
    tree = cKDTree(cloud.means[cloud.opacities >= config.active_opacity_min])
    stats = dict(
        input_count=len(raw_curves),
        seed_count=len(source),
        train_views=[v.view_name for v in train_views],
    )
    if not source:
        return [], np.empty((0, 3)), stats
    if tree.n < 2:
        raise ValueError("Line refinement requires at least two active Gaussian centers")
    maps = [(v, training_maps(v)) for v in train_views]
    probe = np.array([resample(c.points_3d, 7) for c in source])
    near = tree.query(probe)[1]
    scale = np.maximum(1e-8, np.median(tree.query(tree.data[near], k=2)[0][..., 1], axis=1))
    support, agreement, median = optical_agreement(probe, source, maps)
    curves, spacing = [], []
    for i, c in enumerate(source):
        views = [v.view_name for (v, _), s in zip(maps, support) if s[i]]
        arc = lengths(c.points_3d).sum()
        floater = len(views) >= 2 and (
            (agreement[i] < 0.25 and median[i] > 4) or (agreement[i] < 0.5 and median[i] > 7)
        )
        dust = len(views) < 2 and arc < 1.8 * scale[i] and (c.opacity < 0.45 or c.confidence < 0.45)
        if arc < 1e-9 or (not anchored(c) and (floater or (dust and agreement[i] == 0))):
            continue
        curves.append(
            LineAsset(**(vars(c) | dict(points_3d=c.points_3d.astype(float), supporting_views=views)))
        )
        spacing.append(scale[i])
    stats["dust_removed"] = len(source) - len(curves)
    if not curves:
        return [], np.empty((0, 3)), stats
    spacing = np.asarray(spacing)
    stats["passes"] = []
    for iteration in range(2):
        counts = {}
        fused, spacing = fuse(curves, spacing, maps, counts)
        chained, spacing = chain(fused, spacing, maps, tree)
        stats["passes"].append(dict(input=len(curves), fused=len(fused), chained=len(chained), **counts))
        curves = chained
        if iteration == 0:
            # Register the first-pass spans to training ridges. This exposes
            # duplicates and fills supported dashes before the second search.
            registered, pins = topology(curves, spacing)
            refit(registered, maps, tree, pins)
            fit_open_extents(registered, maps, tree)
            curves = [
                replace(c, points_3d=r.points_3d, tangents_3d=r.tangents_3d)
                for c, r in zip(curves, registered)
            ]
    refined, junctions = topology(curves, spacing)
    before = len(refined)
    refined, spacing, junctions = continue_at_nodes(refined, spacing, junctions)
    stats["junction_continuations"] = before - len(refined)
    probe = np.array([resample(c.points_3d, 7) for c in refined])
    _, agreement, _ = optical_agreement(probe, refined, maps)
    vertices = {tuple(p) for p in junctions}
    keep = [
        c
        for i, c in enumerate(refined)
        if anchored(c)
        or c.junction_ids != (-1, -1)
        or lengths(c.points_3d).sum() >= max(2.8 * c.width_world, 3.2 * spacing[i])
        or agreement[i] >= 0.60
        or any(tuple(p) in vertices for p in c.points_3d[1:-1])
    ]
    stats["isolated_removed"] = len(refined) - len(keep)
    refined = keep
    if refined:
        refit(refined, maps, tree, junctions)
        fit_open_extents(refined, maps, tree)
        regularize(refined, v05_network, config)
        for index, c in enumerate(refined):
            compact_samples(c, vertices)
            c.curve_id = index
    stats.update(
        duplicates_fused=sum(row["absorbed"] for row in stats["passes"]),
        links_chained=sum(row["fused"] - row["chained"] for row in stats["passes"]),
        junction_count=len(junctions),
        refined_count=len(refined),
    )
    return refined, junctions, stats


def synthesize_curves_from_entities(cloud, graph, train_views, config):
    """Seed patch rims, optically supported surface ridges and branch envelopes."""
    require_camera_split(train_views, "train")
    curves = []
    maps = [(v, edge_maps(v)[0]) for v in train_views]

    def add(q, role, width, generator=None, contrast=0.0):
        q = np.asarray(q, float)
        if len(q) < 2 or lengths(q).sum() < 1e-9:
            return
        if len(q) >= 8:
            # Fair image-pixel and sector-bin quantization in arc length.
            # Periodic convolution keeps the fitted rim continuous at the seam.
            q = resample(q, len(q))
            if np.linalg.norm(q[-1] - q[0]) < 1e-9:
                body = gaussian_filter1d(q[:-1], 1.25, axis=0, mode="wrap")
                q = np.vstack((body, body[0]))
            else:
                q[1:-1] = gaussian_filter1d(q, 1.0, axis=0, mode="nearest")[1:-1]
        curves.append(
            ObjectSpaceCurve(
                len(curves),
                "POLYLINE",
                q,
                unit(np.gradient(q, axis=0)),
                float(width),
                1.0,
                1.0,
                "",
                role,
                0.0,
                0.0,
                0.7,
                contrast,
                role == RIM,
                [],
                generator_id=generator,
                alpha_drop=float(role == RIM),
            )
        )

    for e in graph.entities:
        if e.archetype == PATCH:
            ids = e.gaussian_indices
            p = cloud.means[ids]
            width = max(1e-7, np.median(cloud.scales[ids].min(1)))
            for loop in e.boundary_loops_3d:
                add(loop, RIM, width)
            local = (p - e.local_origin) @ e.local_axes.T
            # Lift ridge pixels onto visible patch Gaussians in longitudinal strips.
            score = np.zeros(len(p))
            gradient = np.zeros(len(p))
            for v, dt in maps:
                uv, _, ok = visible(p, v)
                gray = cv2.cvtColor(v.rgb.astype("f"), cv2.COLOR_RGB2GRAY)
                gx = cv2.Sobel(gray, -1, 1, 0, ksize=3) / 4
                gy = cv2.Sobel(gray, -1, 0, 1, ksize=3) / 4
                strength = bilinear(np.hypot(gx, gy), uv)
                interior = bilinear(cv2.erode(v.alpha.astype("f"), np.ones((5, 5), "B")), uv) > 0.65
                strength *= ok & interior
                score += (strength > 0.045) * np.exp(-bilinear(dt, uv) ** 2 / 2)
                gradient = np.maximum(gradient, strength)
            stripe = abs(local[:, 1]) < 0.32 * np.quantile(abs(local[:, 1]), 0.95)
            ridge = []
            for band in np.array_split(np.argsort(local[:, 0]), 18):
                good = band[stripe[band] & (score[band] >= 0.6)]
                if len(good):
                    ridge.append(good[np.argmax(score[good] + gradient[good])])
                elif ridge:
                    if len(ridge) >= 4:
                        add(p[ridge], TEXTURE, width, contrast=float(np.median(gradient[ridge])))
                    ridge = []
            if len(ridge) >= 4:
                add(p[ridge], TEXTURE, width, contrast=float(np.median(gradient[ridge])))
        elif e.archetype == STEM and e.stem_graph is not None:
            g = e.stem_graph
            nodes = g.source_points(g.node_xyz)
            # A degree-two chain is one physical limb. Its envelope should
            # have no endpoint at the discretization nodes inside the limb.
            for limb, (ns, es) in enumerate(limbs(vars(g))):
                spine = nodes[ns]
                radius = g.edge_radius[es].copy()
                rev = g.edge_nodes[es, 0] != ns[:-1]
                radius[rev] = radius[rev, ::-1]
                r = (
                    np.r_[radius[0, 0], (radius[1:, 0] + radius[:-1, 1]) / 2, radius[-1, 1]]
                    / g.normalization_scale
                )
                tangent = unit(np.gradient(spine, axis=0))

                # Use the visible camera with the clearest side-on view.
                def score(view):
                    vis = visible(spine, view)[2]
                    ray = unit(view.cam_center - spine)
                    return np.mean(vis * np.linalg.norm(np.cross(tangent, ray), axis=1))

                camera = max(train_views, key=score)
                side = unit(np.cross(tangent, unit(camera.cam_center - spine)))
                for sign in (-1, 1):
                    q = spine + sign * side * r[:, None]
                    add(q, GENERATOR, max(1e-7, 0.18 * r.mean()), limb)
    lift_surface_edges(cloud, graph, maps, config, curves, add)
    return curves


def lift_surface_edges(cloud, graph, maps, config, curves, add):
    # A patch's single radial envelope can span multiple lobes. Recover
    # missing boundaries and interior ridges directly on visible entity support.
    surfaces = [
        e.gaussian_indices
        for e in graph.entities
        if e.archetype in (PATCH, RESIDUAL) and len(e.gaussian_indices) >= 3
    ]
    if not surfaces:
        return
    ids = np.concatenate(surfaces)
    owners = np.repeat(np.arange(len(surfaces)), [len(group) for group in surfaces])
    pts = cloud.means[ids]
    tree = cKDTree(pts)
    width = float(max(1e-7, np.median(cloud.scales[ids].min(1))))
    thin = []
    for group in surfaces:
        eigen = np.linalg.eigvalsh(np.cov(cloud.means[group].T))
        thin.append(eigen[0] < 0.25 * eigen[1])
    thin = np.asarray(thin)
    for view, dt in maps:
        # Lift actual Canny pixels to the visible front surface. Reject
        # segments that cross a depth discontinuity or switch entities.
        edge = (dt == 0).astype("B")
        contours, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        gray = cv2.cvtColor(view.rgb.astype("f"), cv2.COLOR_RGB2GRAY)
        strength = np.hypot(cv2.Sobel(gray, -1, 1, 0), cv2.Sobel(gray, -1, 0, 1)) / 4
        alpha = cv2.erode(view.alpha.astype("f"), np.ones((5, 5), "B"))
        existing = [
            resample(c.points_3d, max(3, int(lengths(c.points_3d).sum() / max(width, 1e-4))))
            for c in curves
        ]
        covered = cKDTree(np.concatenate(existing)) if existing else None
        occupied = np.zeros(dt.shape, bool)
        for contour in sorted(contours, key=len, reverse=True):
            if len(contour) < 10:
                continue
            uv = contour[:, 0]
            x, y = uv.T
            z = view.front_depth[y, x]
            camera = np.column_stack(((x - view.cx) * z / view.fx, (y - view.cy) * z / view.fy, z))
            world = camera @ view.c2w[:3, :3].T + view.c2w[:3, 3]
            dist, nearest = tree.query(world)
            footprint = z / view.fx
            valid = (
                (z > 0)
                & (dist < np.maximum(3 * width, 3 * footprint))
                & (view.alpha[y, x] > 0.12)
                & ~occupied[y, x]
            )
            if covered is not None:
                valid &= covered.query(world)[0] > np.maximum(4 * width, 4 * footprint)
            rim = (alpha[y, x] < 0.65) | (view.depth_jump[y, x] > config.depth_step_min)
            valid &= (rim | thin[owners[nearest]]) & (rim | (strength[y, x] > 0.05))
            cut = np.r_[
                True,
                (np.diff(owners[nearest]) != 0)
                | (lengths(world) > np.maximum(4 * width, 4 * footprint[1:]))
                | (rim[1:] != rim[:-1])
                | ~valid[1:]
                | ~valid[:-1],
                True,
            ]
            for lo, hi in zip(np.flatnonzero(cut)[:-1], np.flatnonzero(cut)[1:]):
                if hi - lo < 8 or not valid[lo] or occupied[y[lo:hi], x[lo:hi]].mean() > 0.35:
                    continue
                # Canny contours may trace a one-pixel ridge out and back.
                _, first = np.unique(uv[lo:hi], axis=0, return_index=True)
                first.sort()
                runs = np.split(first, np.flatnonzero(np.diff(first) > 1) + 1)
                for run in runs:
                    if len(run) < 14:
                        continue
                    sel = lo + run
                    path = world[sel]
                    # Require independent views to agree on a newly lifted track.
                    probe = resample(path, 9)
                    seen_count = vote = 0
                    for other, other_dt in maps:
                        uv_other, _, ok = visible(probe, other)
                        if ok.sum() < 4:
                            continue
                        seen_count += 1
                        vote += np.median(bilinear(other_dt, uv_other[ok])) <= (2.2 if rim[lo] else 1.8)
                    if vote < min(2, max(1, seen_count)) or vote < 0.6 * seen_count:
                        continue
                    if np.linalg.norm(uv[sel[0]] - uv[sel[-1]]) < 2:
                        path = np.vstack((path, path[0]))
                    add(
                        path,
                        RIM if rim[lo] else TEXTURE,
                        width,
                        contrast=float(np.median(strength[y[sel], x[sel]])),
                    )
                    occupied[y[sel], x[sel]] = True


def save_line_assets(path, curves, junctions_3d, stats):
    """Atomically store ragged numeric geometry and its JSON metadata in one NPZ."""
    path = resolve_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{k: v for k, v in vars(c).items() if k not in ("points_3d", "tangents_3d")} for c in curves]

    def scalar(x):
        return x.item()

    def packed(key):
        return np.concatenate([getattr(c, key) for c in curves]) if curves else np.empty((0, 3))

    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(
            f,
            points=packed("points_3d"),
            tangents=packed("tangents_3d"),
            offsets=np.r_[0, np.cumsum([len(c.points_3d) for c in curves])].astype(int),
            junctions=junctions_3d,
            metadata=json.dumps([rows, stats], default=scalar, allow_nan=False),
        )
    Path(f.name).replace(path)
    return path


def load_line_assets(path):
    """Restore the (curves, junctions_3d, stats) tuple without object arrays."""
    with np.load(resolve_read_path(path), allow_pickle=False) as data:
        rows, stats = json.loads(str(data["metadata"]))
        pts, tan, offset = data["points"], data["tangents"], data["offsets"]
        curves = []
        for row, a, b in zip(rows, offset, offset[1:]):
            row["junction_ids"] = tuple(row["junction_ids"])
            curves.append(LineAsset(points_3d=pts[a:b], tangents_3d=tan[a:b], **row))
        return curves, data["junctions"], stats
