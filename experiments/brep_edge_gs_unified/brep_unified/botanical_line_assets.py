"""Organ-aware botanical line assets in source-world coordinates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay, QhullError, cKDTree
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse import coo_matrix
from shapely.geometry import LineString, Point, Polygon, MultiLineString
from shapely.ops import polygonize
from shapely import contains_xy, distance, points as planar_points

from .edge_roles import unit, pixels
from .line_asset_refiner import (
    LineAsset,
    bilinear,
    lengths,
    refine_3d_line_assets,
    resample,
    training_maps,
    visible,
    nearest_span,
    lift_surface_edges,
)
from .schema_and_io import (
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
from .stem.geometry import limbs

LEAF_MARGIN_RIM = "LEAF_MARGIN_RIM"
BOTANICAL_FOLD_CREASE = "BOTANICAL_FOLD_CREASE"
STEM_SILHOUETTE_CONTOUR = "STEM_SILHOUETTE_CONTOUR"
LEAF_MIDRIB_AND_VEIN = "LEAF_MIDRIB_AND_VEIN"
ORGAN = dict(
    zip(
        (RIM, CREASE, GENERATOR, TEXTURE),
        (LEAF_MARGIN_RIM, BOTANICAL_FOLD_CREASE, STEM_SILHOUETTE_CONTOUR, LEAF_MIDRIB_AND_VEIN),
    )
)


@dataclass
class BotanicalCurve(LineAsset):
    organ_role: str = LEAF_MARGIN_RIM
    entity_id: int = -1
    stem_limb_id: int = -1
    parent_node_id: int = -1
    vein_order: int = 0
    is_closed_margin: bool = False
    radii_3d: np.ndarray | None = None
    optical_confidence: float = 1.0
    disconnected_segments: list[int] = field(default_factory=list)


@dataclass
class BotanicalLineAssetBundle:
    curves: list[BotanicalCurve] = field(default_factory=list)
    junctions_3d: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    leaf_records: list[dict] = field(default_factory=list)
    stem_limbs: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def add(self, points, role, entity, width, **anatomy):
        idx = len(self.curves)
        self.curves.append(
            BotanicalCurve(
                idx,
                "POLYLINE",
                points,
                unit(np.gradient(points, axis=0)),
                width,
                1.0,
                1.0,
                "",
                role,
                0.0,
                0.0,
                1.0,
                0.0,
                role in (RIM, CREASE),
                [],
                entity_id=entity,
                organ_role=ORGAN[role],
                **anatomy,
            )
        )
        return idx


def _stem_assets(out, entity, views):
    g = entity.stem_graph
    nodes = g.source_points(g.node_xyz)
    for ns, es in limbs(vars(g)):
        spine = nodes[ns]
        pairs = g.edge_radius[es].copy()
        rev = g.edge_nodes[es, 0] != ns[:-1]
        pairs[rev] = pairs[rev, ::-1]
        r = np.r_[pairs[0, 0], (pairs[:-1, 1] + pairs[1:, 0]) / 2, pairs[-1, 1]] / g.normalization_scale
        t = unit(np.gradient(spine, axis=0))

        def score(v):
            return np.mean(
                visible(spine, v)[2] * np.linalg.norm(np.cross(t, unit(v.cam_center - spine)), axis=1)
            )

        v = max(views, key=score)
        normal = np.cross(t, unit(v.cam_center - spine))
        singular = np.linalg.norm(normal, axis=1) < 1e-8
        normal[singular] = np.cross(t[singular], np.eye(3)[np.argmin(abs(t[singular]), axis=1)])
        side = unit(normal)
        i = len(out.stem_limbs)
        ids = []
        for sign in (-1, 1):
            ids.append(
                out.add(
                    spine + sign * side * r[:, None],
                    GENERATOR,
                    entity.entity_id,
                    0.18 * r.mean(),
                    stem_limb_id=i,
                    generator_id=i,
                    radii_3d=r.copy(),
                )
            )
            out.curves[-1].supporting_views = [v.view_name]
        out.stem_limbs.append(
            dict(
                limb_id=i,
                entity_id=entity.entity_id,
                node_ids=ns.tolist(),
                edge_ids=es.tolist(),
                spine_3d=spine,
                radii_3d=r,
                contour_curve_ids=ids,
            )
        )
    return nodes


class Blade:
    """Adaptive exterior ring and a local height interpolant on the blade."""

    def __init__(self, points, entity):
        self.origin = entity.local_origin.astype(float)
        self.axes = np.linalg.qr(entity.local_axes.astype(float).T)[0].T
        local = (points - self.origin) @ self.axes.T
        xy, idx = np.unique(local[:, :2], return_index=True, axis=0)
        if len(xy) < 3:
            raise ValueError("Blade needs three distinct projected points")
        self.tree = cKDTree(xy)
        self.height = local[idx, 2]
        h = self.tree.query(xy, k=min(5, len(xy)))[0][:, 1:].mean(1)
        self.spacing = np.median(h)
        try:
            tri = Delaunay(xy).simplices
        except QhullError as exc:
            raise ValueError("Blade needs a nondegenerate projected surface") from exc
        prev = np.roll(tri, 1, axis=1)
        h_cap = np.minimum(h, 3.0 * self.spacing)
        limit = np.minimum(3.25 * np.maximum(h_cap[tri], h_cap[prev]), 7.5 * self.spacing)
        xyz = local[idx]
        mid = (xy[tri] + xy[prev]) / 2
        distance = self.tree.query(mid)[0]
        short = np.linalg.norm(xyz[tri] - xyz[prev], axis=2) <= limit
        keep = (short & (distance <= 2.6 * self.spacing)).all(1)
        if not keep.any():
            raise ValueError("No supported blade triangles")
        self.vertex_indices = idx
        self.triangles = tri[keep]
        edges = np.vstack([self.triangles[:, [a, b]] for a, b in ((0, 1), (1, 2), (2, 0))])
        edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        rings = polygonize(MultiLineString(xy[edges[count == 1]].tolist()))
        self.ring = np.asarray(max(rings, key=lambda p: p.area).exterior.coords)[:-1]

    def surface_groups(self, points, min_size):
        """Separate substantial disconnected sheets before assigning each a margin."""
        vertices = self.triangles.ravel()
        adjacent = np.roll(self.triangles, 1, axis=1).ravel()
        graph = coo_matrix(
            (np.ones(len(vertices), bool), (vertices, adjacent)), shape=(self.tree.n, self.tree.n)
        )
        _, labels = connected_components(graph, directed=False)
        counts = np.bincount(labels)
        groups = np.flatnonzero(counts >= max(min_size, 0.08 * self.tree.n))
        if len(groups) < 2:
            return []
        # Fringe splats inherit the closest supported sheet in source-world space.
        keep = np.isin(labels, groups)
        supported = points[self.vertex_indices[keep]]
        owners = labels[keep][cKDTree(supported).query(points)[1]]
        return [np.flatnonzero(owners == g) for g in groups[np.argsort(-counts[groups])]]

    def lift(self, xy):
        xy = np.asarray(xy)
        d, idx = self.tree.query(xy, k=min(5, self.tree.n))
        w = 1 / np.maximum(d, 1e-12) ** 2
        z = (w * self.height[idx]).sum(-1) / w.sum(-1)
        return np.column_stack((xy, z)) @ self.axes + self.origin

    def plane(self, xyz):
        return (xyz - self.origin) @ self.axes[:2].T

    def smooth_lift(self, path):
        xyz = self.lift(path)
        z = (xyz - self.origin) @ self.axes[2]
        dz = np.clip(gaussian_filter1d(z, 1.3) - z, -self.spacing, self.spacing)
        dz[[0, -1]] = 0
        return xyz + dz[:, None] * self.axes[2]


def _evidence(view):
    gray = cv2.cvtColor(view.rgb.astype("f"), cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.1)
    contrast = abs(blurred - cv2.GaussianBlur(gray, (0, 0), 3))
    ridge = abs(cv2.Laplacian(blurred, -1, ksize=3))
    gradient = np.hypot(cv2.Sobel(blurred, -1, 1, 0), cv2.Sobel(blurred, -1, 0, 1))
    strength = np.clip(5 * contrast + 1.8 * ridge + 0.15 * gradient, 0, 1)
    strength *= cv2.erode(view.alpha.astype("f"), np.ones((5, 5), "B")) > 0.65
    return view, *training_maps(view), strength


def _fit_ring(blade, maps, rim_tree):
    xy = blade.ring.copy()
    origin = xy.copy()
    bound = 0.7 * blade.spacing
    if rim_tree is not None:
        d, i = rim_tree.query(blade.lift(xy))
        xy += np.where((d < bound)[:, None], 0.5 * (blade.plane(rim_tree.data[i]) - xy), 0)
    tangent = unit(np.roll(origin, -1, axis=0) - origin)
    corners = (tangent * np.roll(tangent, 1, axis=0)).sum(1) < np.cos(np.deg2rad(35))
    for _ in range(24):
        xyz = blade.lift(xy)
        H = np.tile(np.eye(2) / bound**2, (len(xy), 1, 1))
        grad = np.zeros_like(xy)
        for v, dt, normals, _ in maps:
            uv, z, ok = visible(xyz, v)
            ok &= dt[pixels(uv, v)] < 5
            u = uv[ok]
            normal = np.stack([bilinear(normals[..., j], u) for j in range(3)], axis=1)
            g = normal[:, :2] * [v.fx, v.fy]
            jac = (
                np.column_stack((g, -(g * (u - [v.cx, v.cy]) / [v.fx, v.fy]).sum(1)))
                @ v.w2c[:3, :3]
                @ blade.axes[:2].T
            ) / z[ok, None]
            H[ok] += jac[:, :, None] * jac[:, None, :]
            grad[ok] += jac * ((normal[:, :2] * u).sum(1) + normal[:, 2])[:, None]
        target = xy - np.linalg.solve(H, grad[..., None])[..., 0]
        lap = 0.5 * (np.roll(xy, 1, axis=0) + np.roll(xy, -1, axis=0)) - xy
        q = xy + 0.23 * (target - xy) + 0.08 * lap * (~corners[:, None])
        xy = (
            origin
            + (q - origin)
            * np.minimum(1, bound / np.maximum(np.linalg.norm(q - origin, axis=1), 1e-12))[:, None]
        )
        xy[0] = origin[0]
    # Backtrack when local displacements invert a narrow sinus.
    for fraction in (1, 0.5, 0.25, 0.1, 0):
        q = origin + fraction * (xy - origin)
        world = blade.lift(q)
        longest_edge = np.linalg.norm(world - np.roll(world, 1, axis=0), axis=1).max()
        if Polygon(q).is_valid and longest_edge <= 8 * blade.spacing:
            return q
    raise ValueError("Invalid exterior ring")


def _inside_route(poly, ring, apex):
    """Shortest interior route via visible concave corners when the direct chord exits."""
    chord = ring[[0, apex]]
    if poly.covers(LineString(chord)):
        return chord
    before = ring - np.roll(ring, 1, axis=0)
    after = np.roll(ring, -1, axis=0) - ring
    cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    ids = np.unique(np.r_[0, apex, np.flatnonzero(cross * (1 if poly.exterior.is_ccw else -1) < 0)])
    vertices = ring[ids]
    rows, cols, cost = [], [], []
    for j, p in enumerate(vertices):
        for k in range(j):
            if poly.covers(LineString([p, vertices[k]])):
                rows.append(j)
                cols.append(k)
                cost.append(np.linalg.norm(p - vertices[k]))
    graph = coo_matrix((cost, (rows, cols)), shape=(len(ids), len(ids))).tocsr()
    _, pred = dijkstra(graph, directed=False, indices=0, return_predecessors=True)
    trail = [np.searchsorted(ids, apex)]
    while trail[-1]:
        trail.append(pred[trail[-1]])
        if trail[-1] < 0:
            raise ValueError("Disconnected blade polygon")
    return vertices[trail[::-1]]


def _ridge_evidence(blade, maps, vein_tree):
    # Pre-lift ridge evidence once, then interpolate it for all blade paths.
    support = blade.lift(blade.tree.data)
    score = np.zeros(len(support))
    seen = np.zeros(len(support))
    for view, _, _, strength in maps:
        uv, _, ok = visible(support, view)
        score[ok] += bilinear(strength, uv[ok])
        seen += ok
    score /= np.maximum(seen, 1)
    if vein_tree is not None:
        score = np.maximum(
            score, 0.8 * np.exp(-0.5 * (vein_tree.query(support)[0] / blade.spacing) ** 2)
        )

    def evidence(xy):
        d, i = blade.tree.query(xy, k=3)
        w = 1 / np.maximum(d, 0.01 * blade.spacing)
        return (w * score[i]).sum(-1) / w.sum(-1)

    return evidence


def _primary_spine(poly, ring, apex, spacing, evidence):
    skeleton = _inside_route(poly, ring, apex)
    # Preserve every geodesic turn while sampling the route at uniform arc stations.
    arc = np.r_[0, np.cumsum(lengths(skeleton))]
    stations = np.unique(np.r_[np.linspace(0, 0.94 * arc[-1], 29), arc[arc < 0.94 * arc[-1]]])
    spine = np.stack([np.interp(stations, arc, x) for x in skeleton.T], axis=1)
    normal = unit(np.gradient(spine, axis=0))[:, ::-1] * [-1, 1]
    limit = min(0.11 * arc[-1], 4 * spacing)
    offsets = np.linspace(-limit, limit, 11)
    cand = spine[:, None] + normal[:, None] * offsets[None, :, None]
    clearance = distance(poly.boundary, planar_points(cand))
    merit = evidence(cand) + 0.4 * np.minimum(clearance / limit, 1) - 0.09 * (offsets / limit) ** 2
    merit[~contains_xy(poly, cand[..., 0], cand[..., 1])] = -np.inf
    targets = cand[np.arange(len(spine)), merit.argmax(1)]
    targets = spine + gaussian_filter1d(targets - spine, 1.6, axis=0, mode="nearest")
    for i in range(1, len(spine) - 1):
        for amount in (0.65, 0.3, 0.1):
            p = spine[i] + amount * (targets[i] - spine[i])
            if poly.covers(LineString([spine[i - 1], p, spine[i + 1]])):
                spine[i] = p
                break
    return spine, arc[-1]


def _leaf_assets(out, junctions, entity, cloud, ids, parent, node, maps, seeds, blade):
    q = blade.lift(blade.ring)
    basal = (
        np.argmin(np.linalg.norm(q - node, axis=1)) if node is not None else np.argmin(blade.ring[:, 0])
    )
    blade.ring = np.roll(blade.ring, -basal, axis=0)

    def seed_tree(role):
        paths = [
            resample(c.points_3d, max(4, min(256, int(lengths(c.points_3d).sum() / blade.spacing) * 2)))
            for c in seeds
            if c.physical_role == role
        ]
        return cKDTree(np.concatenate(paths)) if paths else None

    ring = _fit_ring(blade, maps, seed_tree(RIM))
    poly = Polygon(ring)
    apex = np.argmax(np.linalg.norm(ring - ring[0], axis=1))
    closed = blade.lift(np.vstack((ring, ring[0])))
    jid = len(junctions)
    junctions.append(closed[0])
    width = float(np.median(cloud.scales[ids].min(1)))
    meta = dict(entity=entity.entity_id, width=width, parent_node_id=parent)
    margin = out.add(closed, RIM, **meta, is_closed_margin=True, junction_ids=(jid, jid))
    evidence = _ridge_evidence(blade, maps, seed_tree(TEXTURE))
    spine, blade_length = _primary_spine(poly, ring, apex, blade.spacing, evidence)
    primary = blade.smooth_lift(spine)
    primary[0] = closed[0]
    mid = out.add(
        primary,
        TEXTURE,
        **meta,
        vein_order=1,
        junction_ids=(jid, -1),
        optical_confidence=float(evidence(spine).mean()),
    )
    inset = poly.buffer(-1.5 * blade.spacing)
    lateral = []
    for i in range(4, len(spine) - 4, 4):
        heading = unit(spine[i + 1] - spine[i - 1])
        for sign in (-1, 1):
            best = None
            for angle in np.deg2rad([22, 34, 46, 58, 72]):
                direction = heading * np.cos(angle) + sign * heading[::-1] * [-1, 1] * np.sin(angle)
                ray = spine[i] + np.linspace(0, 0.45 * blade_length, 25)[:, None] * direction
                inside = contains_xy(inset, ray[:, 0], ray[:, 1])
                stop = np.flatnonzero(~inside)
                path = ray[: stop[0]] if len(stop) else ray
                if len(path) < 4 or not inset.covers(LineString(path)):
                    continue
                values = evidence(path[1:])
                strength = float(values.mean())
                if (
                    strength >= 0.085
                    and (values > 0.065).mean() >= 0.6
                    and (best is None or strength > best[0])
                ):
                    best = strength, path
            if best is not None:
                strength, path = best
                normal = unit(path[-1] - path[0])[::-1] * [-1, 1]
                delta = np.linspace(-blade.spacing, blade.spacing, 7)
                candidates = path[:, None] + normal * delta[:, None]
                strength_map = evidence(candidates) - 0.05 * (delta / blade.spacing) ** 2
                strength_map[~contains_xy(inset, candidates[..., 0], candidates[..., 1])] = -np.inf
                displacement = gaussian_filter1d(delta[strength_map.argmax(1)], 1.6)
                displacement *= np.sin(np.linspace(0, np.pi, len(path)))
                curved = path + displacement[:, None] * normal
                if inset.covers(LineString(curved)):
                    path = curved
                pts = blade.smooth_lift(path)
                pts[0] = primary[i]
                j = len(junctions)
                junctions.append(pts[0])
                lateral.append(
                    out.add(
                        pts,
                        TEXTURE,
                        **meta,
                        vein_order=2,
                        junction_ids=(j, -1),
                        optical_confidence=strength,
                    )
                )
    # Lift the portions of observed strokes that actually branch off this midrib.
    # Inserting the closest point preserves earlier T-junctions and the unsplit primary.
    for seed in seeds:
        if seed.physical_role != TEXTURE or inset.is_empty:
            continue
        sampled = resample(seed.points_3d, 24)
        xy = blade.plane(sampled)
        valid = contains_xy(inset, xy[:, 0], xy[:, 1])
        valid &= np.linalg.norm(sampled - blade.lift(xy), axis=1) < 2.5 * blade.spacing
        for run in np.split(
            np.flatnonzero(valid), np.flatnonzero(np.diff(np.flatnonzero(valid)) != 1) + 1
        ):
            if len(run) < 4:
                continue
            path = xy[run]
            pts = blade.smooth_lift(path)
            ds, bases, tangents = nearest_span(pts[[0, -1]], primary)
            end = int(ds.argmin())
            if end:
                path, pts = path[::-1], pts[::-1]
            base = bases[end]
            arm = pts[-1] - base
            angle = np.rad2deg(np.arccos(np.clip(abs(unit(arm) @ tangents[end]), 0, 1)))
            if not (18 <= angle <= 78 and ds[end] < min(4 * blade.spacing, 0.55 * np.linalg.norm(arm))):
                continue
            pts = np.vstack((base, pts))
            if not inset.covers(LineString(blade.plane(pts))):
                continue
            if any(
                (nearest_span(pts, out.curves[k].points_3d)[0] < 1.3 * blade.spacing).mean() > 0.6
                for k in lateral
            ):
                continue
            seg = np.argmin(
                [
                    nearest_span(base[None], pair)[0][0]
                    for pair in (primary[k : k + 2] for k in range(len(primary) - 1))
                ]
            )
            nearest = np.linalg.norm(primary - base, axis=1).argmin()
            if np.linalg.norm(primary[nearest] - base) > 1e-12:
                primary = np.insert(primary, seg + 1, base, axis=0)
            else:
                base = primary[nearest]
                pts[0] = base
            j = len(junctions)
            junctions.append(base)
            lateral.append(
                out.add(
                    pts,
                    TEXTURE,
                    **meta,
                    vein_order=2,
                    junction_ids=(j, -1),
                    optical_confidence=float(max(0.5, evidence(path).mean())),
                )
            )
    # Nearby optical maxima can explain the same lateral twice. Keep the stronger
    # branch where candidate paths cross, preserving a branching venation hierarchy.
    midline = LineString(blade.plane(primary))
    accepted = []
    accepted_paths = []
    for idx in sorted(lateral, key=lambda k: out.curves[k].optical_confidence, reverse=True):
        xy = blade.plane(out.curves[idx].points_3d)
        free = LineString(xy).difference(Point(xy[0]).buffer(0.15 * blade.spacing))
        if free.intersects(midline) or any(free.intersects(path) for path in accepted_paths):
            continue
        accepted.append(out.curves[idx])
        accepted_paths.append(LineString(xy))
    del out.curves[mid + 1 :]
    lateral = []
    for c in sorted(accepted, key=lambda c: c.curve_id):
        c.curve_id = len(out.curves)
        lateral.append(c.curve_id)
        out.curves.append(c)
    out.curves[mid].points_3d = primary
    out.curves[mid].tangents_3d = unit(np.gradient(primary, axis=0))
    axis = unit(ring[apex] - ring[0])
    out.leaf_records.append(
        dict(
            entity_id=entity.entity_id,
            parent_node_id=parent,
            petiole_junction_id=jid,
            petiole_3d=closed[0],
            apex_3d=closed[apex],
            margin_curve_id=margin,
            midrib_curve_id=mid,
            lateral_vein_curve_ids=lateral,
            blade_length=blade_length,
            blade_width=np.ptp(ring @ (axis[::-1] * [-1, 1])),
        )
    )


def _tube_samples(out):
    centers, radii, axes = [], [], []
    for limb in out.stem_limbs:
        p, r = limb["spine_3d"], limb["radii_3d"]
        for a, b, r0, r1 in zip(p, p[1:], r, r[1:]):
            n = max(2, int(np.ceil(np.linalg.norm(b - a) / min(r0, r1) * 2)) + 1)
            t = np.linspace(0, 1, n)
            centers.append(a + (b - a) * t[:, None])
            radii.append(r0 + (r1 - r0) * t)
            axes.append(np.broadcast_to(unit(b - a), (n, 3)))
    if centers:
        return cKDTree(np.concatenate(centers)), np.concatenate(radii), np.concatenate(axes)


def build_botanical_line_assets(cloud, graph, raw_curves, v05_network, train_views, config):
    """Fit static organ lines and their reusable attachment geometry using training cameras."""
    require_camera_split(train_views, "train")
    refined = refine_3d_line_assets(cloud, raw_curves, v05_network, train_views, config, graph)
    return _assemble(cloud, graph, refined, train_views, config)


def _assemble(cloud, graph, refined, train_views, config):
    require_camera_split(train_views, "train")
    curves, joints, stats = refined
    if stats["train_views"] != [v.view_name for v in train_views]:
        raise ValueError("Refinement camera provenance mismatch")
    out = BotanicalLineAssetBundle(stats=dict(refinement=stats))
    maps = [_evidence(v) for v in train_views]
    junctions = list(joints.astype(float))
    active = np.flatnonzero(cloud.opacities >= config.active_opacity_min)
    surface = cKDTree(cloud.means[active])
    by_owner = {}
    owners = []
    for c in curves:
        samples = resample(c.points_3d, 9)
        ids = graph.gaussian_entity_ids[active[surface.query(samples)[1]]]
        keys, counts = np.unique(ids, return_counts=True)
        owner = int(keys[counts.argmax()])
        by_owner.setdefault(owner, []).append(c)
        owners.append(owner)
    stems = {
        e.entity_id: _stem_assets(out, e, train_views)
        for e in graph.entities
        if e.archetype == STEM and e.stem_graph is not None
    }
    attach = {a.leaf_id: a for a in graph.petiole_attachments}
    for e in graph.entities:
        residual = e.archetype == RESIDUAL and stats["input_count"] == 0
        if e.archetype != PATCH and not residual:
            continue
        ids = e.gaussian_indices[cloud.opacities[e.gaussian_indices] >= config.active_opacity_min]
        if residual:
            if len(ids) < 6:
                continue
            xyz = cloud.means[ids]
            eigen = np.linalg.eigvalsh(np.cov(xyz.T))
            if eigen[0] > 0.20 * eigen[1]:
                continue
        if len(ids) < 3:
            raise ValueError(f"Leaf {e.entity_id} lacks active surface support")
        try:
            candidate = Blade(cloud.means[ids], e)
        except ValueError:
            if residual:
                continue
            raise
        if residual:
            from .scene_loader import render_gaussian_cloud_gpu

            component = replace(cloud, **{k: v[ids] for k, v in vars(cloud).items()})
            poly = Polygon(candidate.ring)
            lo, hi = candidate.ring.min(0), candidate.ring.max(0)
            grid_x, grid_y = np.linspace(lo, hi, 13).T
            probes = np.stack(np.meshgrid(grid_x, grid_y), axis=-1).reshape(-1, 2)
            interior = candidate.lift(probes[contains_xy(poly, *probes.T)])
            if len(interior) < 3:
                continue
            probe = candidate.lift(candidate.ring)
            votes = 0
            for view, dt, _, _ in maps:
                uv, _, ok = visible(probe, view)
                if ok.sum() >= 3 and (bilinear(dt, uv[ok]) <= 2.5).mean() >= 0.55:
                    inside_uv, _, seen = visible(interior, view)
                    if seen.mean() < 0.5:
                        continue
                    _, alpha = render_gaussian_cloud_gpu(component, view)
                    if (bilinear(alpha, inside_uv[seen]) >= 0.5).mean() >= 0.75:
                        votes += 1
                        if votes >= min(2, len(maps)):
                            break
            if votes < min(2, len(maps)):
                continue
        a = attach.get(e.entity_id)
        node = None
        parent = -1
        if a is not None:
            parent = a.node_id
            node = stems[a.stem_id][parent]
        elif stems:
            pts = cloud.means[ids]
            tree = cKDTree(pts)
            options = [
                (dist.min(), int(dist.argmin()), nodes)
                for nodes in stems.values()
                for dist in [tree.query(nodes)[0]]
            ]
            _, parent, nodes = min(options, key=lambda row: row[0])
            node = nodes[parent]
        _leaf_assets(
            out, junctions, e, cloud, ids, parent, node, maps, by_owner.get(e.entity_id, []), candidate
        )
        out.leaf_records[-1]["archetype"] = e.archetype
    tube = _tube_samples(out)
    margins = {}
    for r in out.leaf_records:
        c = out.curves[r["margin_curve_id"]]
        samples = resample(
            c.points_3d,
            max(len(c.points_3d), int(lengths(c.points_3d).sum() / max(c.width_world, 1e-7))),
        )
        margins[c.entity_id] = cKDTree(samples)
    suppressed = 0
    for owner, c in zip(owners, curves):
        if c.physical_role not in (RIM, CREASE):
            continue
        p = resample(c.points_3d, 17)
        if tube is not None:
            d, i = tube[0].query(p)
            aligned = abs((unit(np.gradient(p, axis=0)) * tube[2][i]).sum(1)) >= np.cos(np.deg2rad(30))
            if (
                lengths(p).sum() < 12 * np.median(tube[1][i])
                and ((d <= 1.25 * tube[1][i]) & aligned).mean() >= 0.6
            ):
                suppressed += 1
                continue
        if (
            owner in margins
            and c.physical_role == RIM
            and (margins[owner].query(p)[0] <= 2.2 * c.width_world).mean() >= 0.6
        ):
            continue
        out.curves.append(
            BotanicalCurve(
                **(
                    vars(c)
                    | dict(
                        curve_id=len(out.curves),
                        entity_id=owner,
                        organ_role=ORGAN[c.physical_role],
                        is_barrier=True,
                    )
                )
            )
        )
    if stats["input_count"] == 0:
        # The initial edge lift excludes areas covered by provisional patch loops.
        # Recheck silhouette gaps using the final concave loops as the coverage mask.
        def add_missing_rim(path, role, width, contrast):
            if role != RIM:
                return
            ids = graph.gaussian_entity_ids[active[surface.query(path)[1]]]
            entities, counts = np.unique(ids, return_counts=True)
            owner = int(entities[counts.argmax()])
            if counts.max() < 0.8 * len(path):
                return
            path = resample(path, max(3, len(path) // 3))
            c = out.add(path, RIM, owner, width)
            out.curves[c].albedo_contrast = contrast

        lift_surface_edges(
            cloud, graph, [(v, dt) for v, dt, _, _ in maps], config, out.curves, add_missing_rim
        )
    all_joints = np.asarray(junctions, dtype=float).reshape(-1, 3)
    coordinates = {tuple(p) for c in out.curves for p in c.points_3d}
    keep = [j for j, p in enumerate(all_joints) if tuple(p) in coordinates]
    out.junctions_3d, inverse = np.unique(all_joints[keep], axis=0, return_inverse=True)
    remap = dict(zip(keep, inverse.tolist()))
    for c in out.curves:
        c.junction_ids = tuple(remap[j] if j >= 0 else -1 for j in c.junction_ids)
    for r in out.leaf_records:
        r["petiole_junction_id"] = remap[r["petiole_junction_id"]]
    out.stats.update(stem_snippets_removed=suppressed)
    return out


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item()


def save_botanical_line_assets(path, bundle):
    path = resolve_write_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    curves = bundle.curves
    rows = [{k: v for k, v in vars(c).items() if k not in ("points_3d", "tangents_3d")} for c in curves]
    meta = json.dumps(
        [rows, bundle.leaf_records, bundle.stem_limbs, bundle.stats],
        default=_json_value,
        allow_nan=False,
    )
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(
            f,
            metadata=meta,
            junctions=bundle.junctions_3d,
            offsets=np.r_[0, np.cumsum([len(c.points_3d) for c in curves], dtype=int)],
            points=np.concatenate([c.points_3d for c in curves]) if curves else np.empty((0, 3)),
            tangents=np.concatenate([c.tangents_3d for c in curves]) if curves else np.empty((0, 3)),
        )
    Path(f.name).replace(path)
    return path


def load_botanical_line_assets(path):
    with np.load(resolve_read_path(path), allow_pickle=False) as data:
        rows, leaves, stems, stats = json.loads(str(data["metadata"]))
        p, t, off = data["points"], data["tangents"], data["offsets"]
        curves = []
        for row, a, b in zip(rows, off, off[1:]):
            row["junction_ids"] = tuple(row["junction_ids"])
            if row["radii_3d"] is not None:
                row["radii_3d"] = np.asarray(row["radii_3d"])
            curves.append(BotanicalCurve(points_3d=p[a:b], tangents_3d=t[a:b], **row))
        for records, keys in ((leaves, ("petiole_3d", "apex_3d")), (stems, ("spine_3d", "radii_3d"))):
            for record in records:
                for key in keys:
                    record[key] = np.asarray(record[key])
        return BotanicalLineAssetBundle(curves, data["junctions"], leaves, stems, stats)
