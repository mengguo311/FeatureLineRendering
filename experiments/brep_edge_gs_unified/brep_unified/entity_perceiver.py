"""Curve-anchored envelope fitting and object-space surface connectivity."""

from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from .edge_roles import project, pixels, unit, validate_training, swept_profile
from .schema_and_io import (
    STEM,
    PetioleAttachment,
    cloud_rows,
    PLANE,
    SHELL,
    PATCH,
    RESIDUAL,
    CREASE,
    GeometricEntity,
    SharedCreaseEdge,
    BRepEntityGraph,
)


def grouped(keys):
    order = np.argsort(keys, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(keys[order])) + 1) if len(keys) else []


def frame(x):
    center = x.mean(0)
    q = x - center
    eigen, axes = np.linalg.eigh(q.T @ q / max(len(q), 1))
    axes = axes[:, ::-1].T.copy()
    axes[2] = np.cross(axes[0], axes[1])
    return center, axes, float(np.sqrt(max(0, eigen[0]) / max(1e-12, eigen[1])))


class Barriers:
    def __init__(self, curves, junctions_3d=None):
        samples = [c for c in curves if c.is_barrier]
        self.refined = any(hasattr(c, "junction_ids") for c in curves)
        self.tree = None
        if self.refined and samples:
            self.starts = np.concatenate([c.points_3d[:-1] for c in samples])
            self.ends = np.concatenate([c.points_3d[1:] for c in samples])
            self.segment_ids = np.repeat(
                [c.curve_id for c in samples], [len(c.points_3d) - 1 for c in samples]
            )
            self.midpoints = cKDTree((self.starts + self.ends) / 2)
            self.half = np.linalg.norm(self.ends - self.starts, axis=1).max() / 2
            if junctions_3d is None:
                junctions_3d = [
                    c.points_3d[i]
                    for c in curves
                    for i, j in zip((0, -1), getattr(c, "junction_ids", (-1, -1)))
                    if j >= 0
                ]
            # A T-junction can lie on the interior of a consolidated barrier.
            known = {tuple(p) for p in junctions_3d}
            corners = [p for c in samples for p in c.points_3d if tuple(p) in known]
            self.corners = cKDTree(np.unique(corners, axis=0)) if corners else None
        if samples:
            self.p = np.concatenate([c.points_3d for c in samples])
            self.t = np.concatenate([c.tangents_3d for c in samples])
            self.cid = np.concatenate([np.full(len(c.points_3d), c.curve_id) for c in samples])
            self.tree = cKDTree(self.p)

    def crosses(self, a, b, n):
        if self.tree is None:
            return np.zeros(len(a), bool)
        mid = (a + b) * 0.5
        d, j = self.tree.query(mid)
        cross = unit(np.cross(n, self.t[j]))
        left = np.sum((a - self.p[j]) * cross, axis=1)
        right = np.sum((b - self.p[j]) * cross, axis=1)
        return (left * right < 0) & (d < 0.56 * np.linalg.norm(b - a, axis=1))


def surface_graph(x, n, views, cfg, barriers, spacing):
    tree = cKDTree(x)
    rows, cols = [], []
    # A jump can only veto a segment when the center is visible and the two ends
    # straddle different observed depths. A nearby unrelated silhouette is insufficient.
    for start in range(0, len(x), 8192):
        q = x[start : start + 8192]
        d, j = tree.query(q, k=min(len(x), cfg.k_neighbors + 1))
        if d.ndim == 1:
            continue
        valid = (
            d[:, 1:]
            < np.minimum(9 * spacing, 2.4 * np.maximum(d[:, min(4, d.shape[1] - 1)], spacing * 0.55))[
                :, None
            ]
        )
        r, k = np.where(valid)
        a, b = r + start, j[r, k + 1]
        delta = x[b] - x[a]
        length = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
        alignment = abs((n[a] * n[b]).sum(1))
        offset = np.maximum(abs((delta * n[a]).sum(1)), abs((delta * n[b]).sum(1)))
        ok = (alignment > cfg.normal_cos_min) & (offset < 0.55 * length + 0.20 * spacing)
        a, b = a[ok], b[ok]
        ok = ~barriers.crosses(x[a], x[b], n[a])
        a, b = a[ok], b[ok]
        cut = np.zeros(len(a), bool)
        mid = (x[a] + x[b]) * 0.5
        for v in views:
            uv, z = project(mid, v)
            px = pixels(uv, v)
            hit = (
                (~cut)
                & (z > 0)
                & (v.alpha[px] > 0.4)
                & (abs(v.front_depth[px] - z) < 0.023 * z)
                & (v.depth_jump[px] > cfg.depth_step_min)
                & np.all((uv >= 0) & (uv < [v.width, v.height]), axis=1)
            )
            ai, bi = a[hit], b[hit]
            if len(ai):
                za = v.front_depth[pixels(project(x[ai], v)[0], v)]
                zb = v.front_depth[pixels(project(x[bi], v)[0], v)]
                cut[hit] = abs(za - zb) > cfg.depth_step_min * z[hit]
        rows.append(a[~cut])
        cols.append(b[~cut])
    a = np.concatenate(rows) if rows else np.empty(0, int)
    b = np.concatenate(cols) if cols else np.empty(0, int)
    return coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(x), len(x))).tocsr()


def fit_boundary(entity, x, barriers, spacing):
    q = (x - entity.local_origin) @ entity.local_axes.T
    u, v, w = q.T
    basis = np.column_stack((np.ones(len(x)), u, v, u * u, u * v, v * v))
    entity.camber_coeffs = np.linalg.lstsq(basis, w, rcond=1e-7)[0]
    ang = np.arctan2(v, u)
    radius = np.hypot(u, v)
    sector = ((ang + np.pi) * 72 / (2 * np.pi)).astype(int) % 72
    indices = []
    for ids in grouped(sector):
        indices.append(ids[np.argsort(radius[ids])[int(0.975 * (len(ids) - 1))]])
    loop = x[indices].copy()
    if len(loop) < 3:
        return
    # Uniform arc-length sampling completes gaps between outer surface samples.
    closed = np.vstack((loop, loop[0]))
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    if length[-1] < 1e-10:
        return
    s = np.linspace(0, length[-1], 97)
    loop = np.stack([np.interp(s, length, col) for col in closed.T], axis=1)
    if barriers.refined and barriers.tree is not None:
        from .unified_clamping import nearest_segments

        tol = 2.25 * spacing
        n = int(np.clip(np.ceil(length[-1] / tol), 48, 96))
        positions = np.linspace(0, length[-1], n, endpoint=False)
        vertices = np.stack([np.interp(positions, length, col) for col in closed.T], axis=1)
        ids = np.unique(
            [
                i
                for group in barriers.midpoints.query_ball_point(vertices, tol + barriers.half)
                for i in group
            ]
        ).astype(int)
        if len(ids):
            seg, t, d = nearest_segments(vertices, barriers.starts[ids], barriers.ends[ids])
            near = d <= tol
            a, b = barriers.starts[ids[seg[near]]], barriers.ends[ids[seg[near]]]
            vertices[near] = a + t[near, None] * (b - a)
            entity.boundary_curve_ids = np.unique(barriers.segment_ids[ids[seg[near]]]).tolist()
            entity.boundary_support_fraction = float(near.mean())
        if barriers.corners is not None:
            lengths = np.diff(length)
            ids = np.unique(
                [
                    i
                    for group in barriers.corners.query_ball_point(
                        (closed[:-1] + closed[1:]) / 2, tol + lengths / 2
                    )
                    for i in group
                ]
            ).astype(int)
            corners = barriers.corners.data[ids]
            seg, t, d = nearest_segments(corners, closed[:-1], closed[1:])
            keep = np.flatnonzero(d <= tol)
            keep = keep[np.argsort(d[keep], kind="stable")[:96]]
            corner_pos = length[seg[keep]] + t[keep] * lengths[seg[keep]]
            if len(keep):
                distance = abs(positions[:, None] - corner_pos)
                nearest = np.minimum(distance, length[-1] - distance).min(1)
                free = np.argsort(-nearest)[: min(n, 96 - len(keep))]
                free = free[nearest[free] > length[-1] / (2 * n)]
                order = np.argsort(np.r_[positions[free], corner_pos])
                vertices = np.vstack((vertices[free], corners[keep]))[order]
        vertices = vertices[np.linalg.norm(vertices - np.roll(vertices, 1, axis=0), axis=1) > 1e-9]
        if len(vertices) >= 3:
            loop = np.vstack((vertices, vertices[0]))
            entity.refined_boundary = True
    elif barriers.tree is not None:
        d, j = barriers.tree.query(loop)
        near = d < 2.25 * spacing
        loop[near] = barriers.p[j[near]]
        entity.boundary_support_fraction = float(near[:-1].mean())
        entity.boundary_curve_ids = np.unique(barriers.cid[j[near]]).tolist()
    entity.boundary_loops_3d = [loop if entity.refined_boundary else loop.astype("f")]
    xy = (loop - entity.local_origin) @ entity.local_axes[:2].T
    entity.area_world = float(0.5 * abs(np.sum(xy[:-1, 0] * xy[1:, 1] - xy[1:, 0] * xy[:-1, 1])))
    # Cyclic uniform cubic collocation (1,4,1)/6 at the 24 knot sites.
    basis = (4 * np.eye(24) + np.roll(np.eye(24), 1, axis=0) + np.roll(np.eye(24), -1, axis=0)) / 6
    entity.periodic_ctrl_2d = np.linalg.solve(basis, xy[np.arange(24) * (len(xy) - 1) // 24])


def surface_regions(graph, idx, x, spacing, cfg):
    """Split linked sheets at thin graph necks, retaining curved single sheets."""
    queue = [idx]
    while queue:
        i = queue.pop()
        if len(i) < cfg.min_patch_size:
            continue
        center, axes, thickness = frame(x[i])
        u, v, w = ((x[i] - center) @ axes.T).T
        basis = np.column_stack((np.ones(len(i)), u, v, u * u, u * v, v * v))
        coef = np.linalg.lstsq(basis, w, rcond=1e-7)[0]
        residual = np.std(w - basis @ coef) / max(np.std(v), spacing)
        if thickness < cfg.max_thickness_ratio or residual < 0.23:
            yield i
            continue
        if len(i) <= 4 * cfg.min_patch_size:
            continue
        sub = graph[i][:, i].maximum(graph[i][:, i].T)
        # Geodesic ordering separates folded, touching sheets where Euclidean PCA cannot.
        dist = dijkstra(sub, directed=False, indices=int(np.argmin(u)), unweighted=True)
        dist = dijkstra(sub, directed=False, indices=dist.argmax(), unweighted=True)
        order = np.argsort(dist, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(i))
        r, c = sub.nonzero()
        a, b = rank[r], rank[c]
        forward = a < b
        cut = np.cumsum(
            np.bincount(a[forward], minlength=len(i)) - np.bincount(b[forward], minlength=len(i))
        )
        size = np.arange(1, len(i) + 1)
        score = cut / np.maximum(1, np.minimum(size, len(i) - size)) ** 0.72
        margin = max(cfg.min_patch_size * 2, len(i) // 12)
        pos = margin + int(np.argmin(score[margin : len(i) - margin])) + 1
        for part in (order[:pos], order[pos:]):
            _, owner = connected_components(sub[part][:, part], directed=False)
            queue.extend(i[part[g]] for g in grouped(owner) if len(g) >= cfg.min_patch_size)


def rooted_vessel(stem, origin, axis, h, r, radial, wall, spacing):
    """Recognize a closed basal support from a fitted multi-ring shell and forest roots."""
    if stem is None or len(h) < 3 or not wall.any():
        return False
    roots = stem.source_points(stem.node_xyz[stem.anchor_node])
    projected = (roots - origin) @ axis
    distance = np.linalg.norm(roots - origin - projected[:, None] * axis, axis=1)
    # A root must emerge through an end disk of the fitted shell.
    cap_dist = np.minimum(abs(projected - h[0]), abs(projected - h[-1]))
    if not np.any(
        (distance < np.maximum(r[0], r[-1])) & (cap_dist < max(5 * spacing, 0.3 * np.median(r)))
    ):
        return False
    basis = unit(np.cross(axis, np.eye(3)[abs(axis).argmin()]))
    azimuth = np.arctan2(radial[wall] @ np.cross(axis, basis), radial[wall] @ basis)
    return np.count_nonzero(np.histogram(azimuth, bins=16, range=(-np.pi, np.pi))[0] >= 2) >= 14


def basal_vessel(region, points, stem, spacing):
    """Fit a grounded circular perimeter around an emerging primary stem."""
    center, axes, _ = frame(region)
    up = stem.source_to_canonical_rotation[2]
    axis = axes[2] * np.sign(axes[2] @ up)
    if axis @ up < 0.8:
        return None
    roots = stem.source_points(stem.node_xyz[stem.anchor_node])
    if not len(roots):
        return None
    nearest_root = np.argmin(np.linalg.norm(roots - center, axis=1))
    root = roots[nearest_root]
    height = np.ptp(np.quantile(points @ up, [0.005, 0.995]))
    if (center - root) @ up > 0.08 * height:
        return None
    xy = (region - center) @ axes[:2].T
    offset = np.mean(np.quantile(xy, [0.01, 0.99], axis=0), axis=0)
    center = center + offset @ axes[:2]
    xy -= offset
    radius = np.linalg.norm(xy, axis=1)
    sector = ((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi) * 12 / (2 * np.pi)).astype(int) % 12
    outer = [np.quantile(radius[sector == k], 0.95) for k in range(12) if (sector == k).sum() >= 3]
    if len(outer) < 11:
        return None
    rim = np.median(outer)
    at_root = stem.edge_nodes == stem.anchor_node[nearest_root]
    if not at_root.any():
        return None
    trunk = np.median(stem.edge_radius[at_root]) / stem.normalization_scale
    if (
        rim < max(2.2 * trunk, 5 * spacing)
        or np.ptp(outer) > 0.32 * rim
        or np.linalg.norm((root - center) @ axes[:2].T) > rim
    ):
        return None
    rel = points - center
    z = rel @ axis
    r = np.linalg.norm(rel @ axes[:2].T, axis=1)
    top = np.quantile((region - center) @ axis, 0.99) + 2 * spacing
    # Include the enclosed base below the observed lip, on its own tilted axis.
    inside = (z <= top) & (z >= top - 2.5 * rim) & (r <= rim * 1.06 + spacing)
    low = np.quantile(z[inside], 0.01)
    bottom_r = np.quantile(r[inside & (z <= low + 2 * spacing)], 0.95)
    return inside, dict(
        axis_origin=center,
        axis_dir=axis,
        profile_h=np.array([low, top]),
        profile_r=np.array([max(bottom_r, spacing), rim]),
    )


def shallow_shell(height, radius, radial, normals, axis, rim_h, rim_r, spacing):
    """Fit h(r) inside a tilted rim only if most azimuths support a curved cap."""
    base = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    angle = np.arctan2(radial @ np.cross(axis, base), radial @ base)
    sectors = np.floor((angle + np.pi) * 12 / (2 * np.pi)).astype(int) % 12
    axial = abs(normals @ axis)
    candidates = (radius < 1.04 * rim_r) & (abs(height - rim_h) < 0.32 * rim_r) & (axial > 0.60)
    rho, profile, scatter = [], [], []
    for lo in np.linspace(0, 0.9, 10):
        idx = np.flatnonzero(candidates & (radius >= lo * rim_r) & (radius < (lo + 0.1) * rim_r))
        if len(idx) < 10 or len(np.unique(sectors[idx])) < 8:
            continue
        z = height[idx]
        rho.append(np.median(radius[idx]))
        profile.append(np.median(z))
        scatter.append(np.median(abs(z - profile[-1])))
    if len(rho) < 8 or rho[0] > 0.22 * rim_r or np.ptp(profile) < 2 * spacing:
        return None
    rho = np.r_[rho, rim_r]
    profile = np.r_[profile, rim_h]
    predicted = np.interp(radius, rho, profile)
    tolerance = np.interp(radius, rho, np.r_[scatter, scatter[-1]]) * 2.8 + 2 * spacing
    grad = np.interp(radius, rho, np.gradient(profile, rho))
    normal = unit(axis - grad[:, None] * radial)
    supported = (
        (radius < rim_r + 2 * spacing)
        & (abs(height - predicted) < np.minimum(tolerance, 0.12 * rim_r))
        & (abs((normals * normal).sum(1)) > 0.5)
    )
    return supported, profile, rho


def trim_loops(members, spacing):
    """Join paired v05 semicircular arcs; generator lines anchor the envelope."""
    remaining = [c.points_3d for c in members if c.primitive_type == "ARC_3D"]
    loops = []
    while remaining:
        loop = remaining.pop()
        while np.linalg.norm(loop[-1] - loop[0]) > spacing and remaining:
            distances = np.array(
                [[np.linalg.norm(loop[-1] - p[0]), np.linalg.norm(loop[-1] - p[-1])] for p in remaining]
            )
            j, reverse = np.unravel_index(distances.argmin(), distances.shape)
            if distances[j, reverse] > spacing:
                break
            p = remaining.pop(j)
            loop = np.vstack((loop, (p[::-1] if reverse else p)[1:]))
        if np.linalg.norm(loop[-1] - loop[0]) <= spacing:
            loop[-1] = loop[0]
            loops.append(loop)
    return loops


def perceive_brep_entities(
    cloud, curves, v05_network, train_views, config, stem_graph=None, *, junctions_3d=None, botanical=False
):
    validate_training(train_views)
    active = cloud.opacities >= config.active_opacity_min
    stem_ids = np.empty(0, int)
    if stem_graph is not None:
        from .stem.stem_gaussian_clamping import build_anchors

        stem_ids = build_anchors(cloud_rows(cloud), stem_graph.model()).ids
        active[stem_ids] = True
    ids = np.flatnonzero(active)
    x, n = cloud.means[ids], cloud.surfel_normals[ids]
    if len(ids) < 3:
        full = np.full(len(cloud.means), -1, np.int32)
        return BRepEntityGraph(
            v05_network.get("scene", ""),
            [],
            curves,
            [],
            full,
            {"active_count": len(ids), "spacing": 0.0},
        )
    labels = np.full(len(x), -1, np.int32)
    entities = []
    by_id = {
        c.curve_id: c for c in curves if not hasattr(c, "junction_ids")
    }  # v05 network IDs predate consolidation
    barriers = Barriers(curves, junctions_3d)
    tree = cKDTree(x)
    spacing = max(1e-7, float(np.median(tree.query(x[:: max(1, len(x) // 30000)], k=2)[0][:, 1])))

    def claim(i, kind, **kwargs):
        center, axes, ratio = frame(x[i])
        ent = GeometricEntity(
            len(entities),
            kind,
            ids[i].astype("i"),
            [],
            [],
            center,
            axes,
            thickness_ratio=ratio,
            **kwargs,
        )
        labels[i] = ent.entity_id
        entities.append(ent)
        return ent

    if len(stem_ids):
        claim(np.searchsorted(ids, stem_ids), STEM, stem_graph=stem_graph)

    shells = v05_network.get("contour_generators", []) + v05_network.get("coaxial_families", [])
    for g in shells:
        if "spine_control_points" in g:
            spine, r = swept_profile(g)
            dist, j = cKDTree(spine).query(x)
            radial = unit(x - spine[j])
            near = abs(dist - r[j]) < np.maximum(2 * spacing, 0.15 * r[j])
            origin, axis = spine[0], unit(spine[-1] - spine[0])
            h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spine, axis=0), axis=1))]
        else:
            origin, axis = np.array(g["axis_origin"]), unit(np.asarray(g["axis_dir"]))
            h = np.asarray(g.get("ring_heights", g.get("profile_h")))
            r = np.asarray(g.get("ring_radii", g.get("profile_r")))
            order = np.argsort(h)
            h, r = h[order], r[order]
            height = (x - origin) @ axis
            radial = x - origin - height[:, None] * axis
            rad = np.linalg.norm(radial, axis=1)
            radial = unit(radial)
            expected = np.interp(height, h, r)
            pad = max(3 * spacing, 0.16 * np.median(r)) if len(h) == 1 else 3 * spacing
            near = (
                (height >= h[0] - pad)
                & (height <= h[-1] + pad)
                & (abs(rad - expected) < np.maximum(2 * spacing, 0.065 * expected))
            )
        match = near & (abs((n * radial).sum(1)) > 0.52) & (labels < 0)
        if "spine_control_points" not in g and rooted_vessel(
            stem_graph, origin, axis, h, r, radial, match, spacing
        ):
            # The end disks and enclosed kernels belong to the same editable vessel.
            match |= (
                (labels < 0)
                & (height >= h[0] - spacing)
                & (height <= h[-1] + 2 * spacing)
                & (rad <= expected + np.maximum(2 * spacing, 0.08 * expected))
            )
        if "ring_heights" in g and len(h) == 1:
            cap = shallow_shell(height, rad, radial, n, axis, h[0], r[0], spacing)
            if cap is not None:
                supported, h, r = cap
                match |= supported & (labels < 0)
        i = np.flatnonzero(match)
        if len(i) >= config.min_patch_size:
            ent = claim(i, SHELL, axis_origin=origin, axis_dir=axis, profile_h=h, profile_r=r)
            members = [by_id[j] for j in g.get("member_curve_ids", []) if j in by_id]
            if not members:
                local = cKDTree(x[i])
                for c in curves:
                    if c.coaxial_family_id is not None or c.generator_id == g.get("generator_id", -1):
                        if np.median(local.query(c.points_3d)[0]) < 4 * spacing:
                            members.append(c)
            ent.boundary_curve_ids = [c.curve_id for c in members]
            ent.boundary_loops_3d = trim_loops(members, spacing)
            if not ent.boundary_loops_3d:
                theta = np.linspace(0, 2 * np.pi, 97)
                for k in np.unique([0, len(h) - 1]):
                    direction = (
                        unit(np.gradient(spine, axis=0)[k]) if "spine_control_points" in g else axis
                    )
                    center = spine[k] if "spine_control_points" in g else origin + h[k] * axis
                    ex = unit(np.cross(direction, np.eye(3)[np.argmin(abs(direction))]))
                    ey = np.cross(direction, ex)
                    ent.boundary_loops_3d.append(
                        center + r[k] * (np.cos(theta)[:, None] * ex + np.sin(theta)[:, None] * ey)
                    )
            ent.boundary_support_fraction = (
                float(
                    np.mean(
                        cKDTree(np.concatenate([c.points_3d for c in members])).query(
                            np.concatenate(ent.boundary_loops_3d)
                        )[0]
                        < 3 * spacing
                    )
                )
                if members
                else 0.0
            )
            ent.area_world = (
                float(np.pi * np.sum((r[1:] + r[:-1]) * np.hypot(np.diff(h), np.diff(r))))
                if len(r) > 1
                else float(2 * np.pi * r[0] * np.ptp(x[i] @ axis))
            )

    # Stabilize noisy shortest-axis directions using only neighborhoods that
    # themselves have a clearly resolved tangent plane.
    n = n.copy()
    for start in range(0, len(x), 8192):
        sl = slice(start, start + 8192)
        _, near = tree.query(x[sl], k=min(20, len(x)))
        q = x[near] - x[near].mean(axis=1, keepdims=True)
        eig, axes = np.linalg.eigh(q.transpose(0, 2, 1) @ q)
        estimate = axes[:, :, 0]
        agreement = np.sum(estimate * n[sl], axis=1)
        reliable = (eig[:, 0] < 0.28 * eig[:, 1]) & (abs(agreement) > 0.25)
        blend = unit(n[sl] + 2 * estimate * np.sign(agreement[:, None]))
        n[sl] = np.where(reliable[:, None], blend, n[sl])
    graph = surface_graph(x, n, train_views, config, barriers, spacing)

    def components(idx):
        _, owner = connected_components(graph[idx][:, idx], directed=False)
        return (idx[g] for g in grouped(owner))

    for plane in v05_network.get("planar_patches", []):
        normal = unit(np.array(plane["normal"]))
        offset = -float(plane["offset_d"])
        match = (
            (abs(x @ normal + offset) < 2.8 * spacing)
            & (abs(n @ normal) > config.plane_normal_cos_min)
            & (labels < 0)
        )
        members = [by_id[k].points_3d for k in plane.get("member_curve_ids", []) if k in by_id]
        anchors = cKDTree(np.concatenate(members)) if members else None
        for i in components(np.flatnonzero(match)):
            if anchors is not None and anchors.query(x[i])[0].min() > 4 * spacing:
                continue
            if len(i) >= config.min_patch_size:
                ent = claim(i, PLANE, plane_normal=normal, plane_offset=offset)
                fit_boundary(ent, x[i], barriers, spacing)
    regions = [
        i for comp in components(np.flatnonzero(labels < 0))
        for i in surface_regions(graph, comp, x, spacing, config)
    ]
    if botanical and stem_graph is not None and not shells:
        for i in sorted(regions, key=len, reverse=True):
            vessel = basal_vessel(x[i], x, stem_graph, spacing)
            if vessel is not None:
                inside, profile = vessel
                inside[i] = True
                claim(np.flatnonzero(inside & (labels < 0)), SHELL, **profile)
                break
    for i in regions:
        i = i[labels[i] < 0]
        if len(i) >= config.min_patch_size:
            ent = claim(i, PATCH)
            fit_boundary(ent, x[i], barriers, spacing)

    # Absorb nearby co-smooth slivers through verified segments. Refit each
    # changed patch once after growing. Test midpoint jumps in the same cameras.
    eligible = np.array([e.archetype in (PATCH, PLANE) for e in entities], bool)
    seeds = np.flatnonzero((labels >= 0) & eligible[labels]) if len(eligible) else np.empty(0, int)
    changed = set()
    if len(seeds):
        normals_by_label = np.array(
            [e.plane_normal if e.plane_normal is not None else np.zeros(3) for e in entities]
        )
        offsets_by_label = np.array([e.plane_offset or 0.0 for e in entities])
        for wave in range(4):
            tree_seed = cKDTree(x[seeds])
            left = np.flatnonzero(labels < 0)
            frontier = []
            for a in np.array_split(left, max(1, len(left) // 8192)):
                d, j = tree_seed.query(x[a], k=min(4, len(seeds)))
                j = seeds[j]
                delta = x[a, None] - x[j]
                good = (
                    (d < 5 * spacing)
                    & (abs((n[a, None] * n[j]).sum(2)) > 0.78)
                    & (abs((n[j] * delta).sum(2)) < 1.25 * spacing)
                )
                r, k = np.where(good)
                if not len(r):
                    continue
                src, dst = a[r], j[r, k]
                plane_normals = normals_by_label[labels[dst]]
                plane_error = abs((x[src] * plane_normals).sum(1) + offsets_by_label[labels[dst]])
                valid = (plane_error < 2.8 * spacing) & ~barriers.crosses(x[src], x[dst], n[dst])
                for view in train_views:
                    uv, z = project((x[src] + x[dst]) * 0.5, view)
                    ij = pixels(uv, view)
                    visible = (
                        (z > 0) & (abs(view.front_depth[ij] - z) < 0.02 * z) & (view.alpha[ij] > 0.5)
                    )
                    za = view.front_depth[pixels(project(x[src], view)[0], view)]
                    zb = view.front_depth[pixels(project(x[dst], view)[0], view)]
                    valid &= ~(
                        visible
                        & (view.depth_jump[ij] > config.depth_step_min)
                        & (abs(za - zb) > config.depth_step_min * z)
                    )
                src, dst = src[valid], dst[valid]
                _, first = np.unique(src, return_index=True)
                labels[src[first]] = labels[dst[first]]
                frontier.extend(src[first])
                changed.update(labels[dst[first]].tolist())
            if len(frontier) < 4:
                break
            seeds = np.array(frontier)
        assigned = np.flatnonzero(labels >= 0)
        for g in grouped(labels[assigned]):
            i = assigned[g]
            eid = labels[i[0]]
            if eid in changed:
                ent = entities[eid]
                ent.gaussian_indices = ids[i].astype("i")
                ent.local_origin, ent.local_axes, ent.thickness_ratio = frame(x[i])
                fit_boundary(ent, x[i], barriers, spacing)
    if botanical:
        from .botanical_line_assets import Blade

        for ent in list(entities):
            if ent.archetype != PATCH:
                continue
            i = np.searchsorted(ids, ent.gaussian_indices)
            chart = Blade(x[i], ent)
            groups = chart.surface_groups(x[i], config.min_patch_size)
            for k, group in enumerate(groups):
                part = i[group]
                if k == 0:
                    ent.gaussian_indices = ids[part].astype("i")
                    ent.local_origin, ent.local_axes, ent.thickness_ratio = frame(x[part])
                else:
                    ent = claim(part, PATCH)
                fit_boundary(ent, x[part], barriers, spacing)
    leftover = np.flatnonzero(labels < 0)
    if len(leftover):
        # Sparse voxel components preserve isolated volumetric islands.
        vox = np.floor((x[leftover] - np.median(x, axis=0)) / (9 * spacing)).astype(np.int64)
        cells, inverse = np.unique(vox, axis=0, return_inverse=True)
        pairs = cKDTree(cells).query_pairs(1.75, output_type="ndarray")
        mat = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(cells),) * 2)
        _, owner = connected_components(mat, directed=False)
        groups = sorted(grouped(owner[inverse]), key=len, reverse=True)
        # Isolated low-density kernels have no evidence for an independent object.
        # Keep at least 95% of all active mass, with unsupported outliers labeled -1.
        assigned_count = len(x) - len(leftover)
        for g in groups:
            if len(g) < config.min_patch_size and assigned_count >= 0.95 * len(x):
                break
            claim(leftover[g], RESIDUAL)
            assigned_count += len(g)
    shared = build_creases(x, cloud.surfel_normals[ids], labels, entities, curves, tree, spacing, config)
    full = np.full(len(cloud.means), -1, np.int32)
    full[ids] = labels
    attachments = []
    if len(stem_ids):
        nodes = np.unique(stem_graph.edge_nodes[stem_graph.edge_group == 1])
        twig_tree = cKDTree(stem_graph.source_points(stem_graph.node_xyz[nodes]))
        for entity in entities:
            if entity.archetype == PATCH:
                d, nearest = twig_tree.query(cloud.means[entity.gaussian_indices])
                attachments.append(
                    PetioleAttachment(entity.entity_id, 0, int(nodes[nearest[d.argmin()]]))
                )
    return BRepEntityGraph(
        v05_network.get("scene", ""),
        entities,
        curves,
        shared,
        full,
        {"active_count": len(ids), "spacing": spacing},
        attachments,
    )


def build_creases(x, n, labels, entities, curves, tree, spacing, cfg):
    shared = []
    explicit = defaultdict(list)

    def add(pair, p, angle, cids):
        a, b = pair
        shared.append(
            SharedCreaseEdge(
                len(shared),
                int(a),
                int(b),
                cids,
                p,
                unit(np.gradient(p, axis=0)),
                angle,
                float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
            )
        )
        for i, j in ((a, b), (b, a)):
            ent = entities[i]
            if j not in ent.adjacent_entity_ids:
                ent.adjacent_entity_ids.append(int(j))
            ent.boundary_curve_ids.extend(cid for cid in cids if cid not in ent.boundary_curve_ids)

    is_surface = np.array([e.archetype != RESIDUAL for e in entities])
    for c in curves:
        if c.physical_role != CREASE:
            continue
        d, j = tree.query(c.points_3d, k=min(24, len(x)))
        votes = defaultdict(list)
        for k, (dist, idx) in enumerate(zip(d, j)):
            close = idx[(dist < 3.5 * spacing) & (labels[idx] >= 0) & is_surface[labels[idx]]]
            if len(close) < 2:
                continue
            a = labels[close[0]]
            other = close[labels[close] != a]
            if len(other):
                votes[tuple(sorted((a, labels[other[0]])))].append(k)
        for pair, samples in votes.items():
            for run in np.split(samples, np.flatnonzero(np.diff(samples) > 1) + 1):
                if len(run) >= 4:
                    p = c.points_3d[run]
                    explicit[pair].append(p)
                    add(pair, p, c.dihedral_deg, [c.curve_id])
    # Check geometric interfaces even when no v05 segment was reconstructed.
    traces = defaultdict(list)
    for start in range(0, len(x), 16384):
        d, j = tree.query(x[start : start + 16384], k=min(8, len(x)))
        aa = np.broadcast_to(np.arange(start, start + len(j))[:, None], j.shape)
        hit = (
            (aa < j)
            & (labels[aa] >= 0)
            & (labels[j] >= 0)
            & (labels[aa] != labels[j])
            & is_surface[labels[aa]]
            & is_surface[labels[j]]
            & (d < 2.8 * spacing)
        )
        a, b = aa[hit], j[hit]
        cos = abs((n[a] * n[b]).sum(1))
        ok = cos < np.cos(np.deg2rad(cfg.crease_dihedral_min_deg))
        a, b, cos = a[ok], b[ok], cos[ok]
        pairs = np.sort(np.c_[labels[a], labels[b]], axis=1)
        for group in grouped(pairs[:, 0].astype("int64") * len(entities) + pairs[:, 1]):
            pair = tuple(pairs[group[0]])
            if pair not in explicit:
                traces[pair].append(
                    np.c_[(x[a[group]] + x[b[group]]) * 0.5, np.rad2deg(np.arccos(cos[group]))]
                )
    for pair, parts in traces.items():
        obs = np.concatenate(parts)
        if len(obs) < 5:
            continue
        # Collapse repeated kNN contacts before connecting local interface samples.
        cell = np.floor(obs[:, :3] / (2 * spacing)).astype("int64")
        _, indices = np.unique(cell, axis=0, return_index=True)
        obs = obs[indices]
        pairs = cKDTree(obs[:, :3]).query_pairs(4 * spacing, output_type="ndarray")
        mat = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(obs),) * 2)
        _, owner = connected_components(mat, directed=False)
        for group in grouped(owner):
            if len(group) < 3:
                continue
            p = obs[group, :3]
            center, axes, _ = frame(p)
            u = (p - center) @ axes[0]
            if np.ptp(u) < 4 * spacing:
                continue
            bins = np.floor((u - u.min()) / (2 * spacing)).astype(int)
            poly = np.stack([p[g].mean(0) for g in grouped(bins)])
            add(pair, poly, float(obs[group, 3].mean()), [])
    return shared
