"""Protect finite 3D curve intervals with independent training-view evidence."""

from __future__ import annotations

import copy
from collections import defaultdict
from itertools import count, product

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from .schema import CurveNetwork3D, JunctionNode, ParametricCurvePrimitive, evaluate_circular_arc_3pt_numpy


_MIN_RUN = 3.5
_STEP = .60
_MERGE_DISTANCE = .85
_TANGENT_AGREEMENT = np.cos(np.deg2rad(22.))
_COVERED_EDGE_DISTANCE_PX = 1.20
_NEIGHBOR_CELLS = tuple(product((-1, 0, 1), repeat=3))


def _sample_curve(curve, scale):
    length = curve.arc_length()
    count_samples = max(7, int(np.ceil(length/(_STEP*scale))) + 1)
    u, points, tangents, _ = curve.evaluate(num_samples=count_samples)
    norm = np.linalg.norm(tangents, axis=1, keepdims=True)
    return u, points, tangents/np.maximum(norm, 1.e-12)


def _segments(points, scale):
    """Bound chord length in the spatial index even on non-uniform splines."""
    a, b = points[:-1], points[1:]
    lengths = np.linalg.norm(b - a, axis=1)
    for start, end, length in zip(a, b, lengths):
        if length <= 1.e-10:
            continue
        count = max(1, int(np.ceil(length/(_STEP*scale))))
        u = np.arange(count + 1)/count
        pieces = start + u[:, None]*(end - start)
        yield np.stack((pieces[:-1], pieces[1:]), axis=1)


def _matches(points, tangents, segments, radius):
    origins = segments[..., 0, :]
    vectors = segments[..., 1, :] - origins
    square_lengths = np.sum(vectors*vectors, axis=-1)
    offsets = points[:, None, :] - origins
    u = np.clip(np.sum(offsets*vectors, axis=-1)/np.maximum(square_lengths, 1.e-20), 0., 1.)
    distance_sq = np.sum((offsets - u[..., None]*vectors)**2, axis=-1)
    dot = np.sum(tangents[:, None, :]*vectors, axis=-1)
    return (distance_sq <= radius**2) & (dot**2 >= _TANGENT_AGREEMENT**2*square_lengths)


class _CurveCoverage:
    """Find finite, tangent-compatible 3D replacements and suppress repeats."""

    def __init__(self, curves, scale):
        self.scale = scale
        self.radius = _MERGE_DISTANCE*scale
        self.cell_size = self.radius + .5*_STEP*scale
        chords = [edges for curve in curves for edges in _segments(_sample_curve(curve, scale)[1], scale)]
        self.segments = np.concatenate(chords) if chords else np.empty((0, 2, 3))
        self.tree = cKDTree(self.segments.mean(axis=1))
        self.restored = defaultdict(list)

    def fixed_coverage(self, points, tangents):
        candidates = self.tree.query_ball_point(points, self.cell_size)
        sizes = np.asarray([len(indices) for indices in candidates], dtype=int)
        if not sizes.any():
            return sizes.astype(bool)
        i = np.repeat(np.arange(len(points)), sizes)
        j = np.concatenate([indices for indices in candidates if len(indices)]).astype(int)
        matches = _matches(points[i], tangents[i], self.segments[j, None], self.radius)[:, 0]
        found = np.zeros(len(points), dtype=bool)
        found[i[matches]] = True
        return found

    def add(self, points):
        for edges in _segments(points, self.scale):
            cells = np.floor(edges.mean(axis=1)/self.cell_size).astype(np.int64)
            for cell, edge in zip(cells, edges):
                self.restored[tuple(cell)].append(edge)

    def restored_coverage(self, points, tangents):
        result = np.zeros(len(points), dtype=bool)
        if not self.restored:
            return result
        cells = np.floor(points/self.cell_size).astype(np.int64)
        for i, ((x, y, z), point, tangent) in enumerate(zip(cells, points, tangents)):
            near = [edge for dx, dy, dz in _NEIGHBOR_CELLS
                    for edge in self.restored.get((x+dx, y+dy, z+dz), ())]
            if near:
                result[i] = _matches(point[None], tangent[None], np.asarray(near)[None], self.radius).any()
        return result


def _same_parameterization(a, b):
    return (a.primitive_type == b.primitive_type and a.degree == b.degree
            and np.array_equal(a.control_points, b.control_points) and np.array_equal(a.knots, b.knots))


def _runs(active, linked):
    selected = np.flatnonzero(active)
    cuts = np.flatnonzero((np.diff(selected) > 1) | (~linked[selected[:-1]])) + 1
    return np.split(selected, cuts)


def _long_enough(points, scale):
    return len(points) >= 3 and np.linalg.norm(np.diff(points, axis=0), axis=1).sum() >= _MIN_RUN*scale


def _explain_pixels(claimed, match_pixels):
    camera, station = np.where(match_pixels >= 0)
    claimed[camera, match_pixels[camera, station]] = True


def _unexplained_pixels(claimed, match_pixels):
    cameras = np.arange(len(claimed))[:, None]
    return (match_pixels >= 0) & ~claimed[cameras, np.maximum(match_pixels, 0)]


def _connected_evidence(points, available, evidence):
    observed = available.sum(axis=0) >= 3
    observed[observed] = evidence.independent_support(points[observed], available[:, observed])
    sharing = available[:, :-1] & available[:, 1:]
    adjacent = observed[:-1] & observed[1:] & (sharing.sum(axis=0) >= 3)
    connected = np.zeros(len(points), dtype=bool)
    index = np.flatnonzero(adjacent)
    connected[index] = evidence.independent_support(.5*(points[index] + points[index+1]), sharing[:, index])
    return observed, connected


def _insert_bspline_knot(
    knots: np.ndarray,
    coeffs: np.ndarray,
    degree: int,
    x: float,
    m: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Boehm knot insertion compatible with SciPy < 1.13 for vector-valued coefficients (N, D)."""
    t = np.asarray(knots, dtype=np.float64).copy()
    c = np.asarray(coeffs, dtype=np.float64).copy()
    for _ in range(int(m)):
        n = len(c)
        if x >= t[n]:
            j = int(np.searchsorted(t, x, side="left")) - 1
        else:
            j = int(np.searchsorted(t, x, side="right")) - 1
        j = int(np.clip(j, degree, n - 1))
        c_new = np.empty((n + 1, c.shape[1]), dtype=np.float64)
        c_new[: j - degree + 1] = c[: j - degree + 1]
        for i in range(j - degree + 1, j + 1):
            denom = float(t[i + degree] - t[i])
            alpha = (float(x) - float(t[i])) / denom if denom > 0.0 else 0.0
            c_new[i] = (1.0 - alpha) * c[i - 1] + alpha * c[i]
        c_new[j + 1 :] = c[j:]
        t = np.insert(t, j + 1, float(x))
        c = c_new
    return t, c


def _restrict_curve(source: ParametricCurvePrimitive, lo: float, hi: float) -> ParametricCurvePrimitive:
    """Restrict the original analytic primitive without refitting control positions."""
    clipped = copy.deepcopy(source)
    if lo == 0. and hi == 1.:
        return clipped
    u = np.asarray([lo, .5*(lo+hi), hi])
    normals = source.ribbon.control_normals if source.ribbon is not None else None
    with_normals = normals is not None and len(normals) == len(source.control_points)
    if source.primitive_type == "ARC_3D" and len(source.control_points) == 3:
        clipped.control_points = evaluate_circular_arc_3pt_numpy(source.control_points, u)[0]
        if with_normals:
            interpolated = ((1-u[:, None])**2*normals[0] + (2*u*(1-u))[:, None]*normals[1]
                            + u[:, None]**2*normals[2])
            # The quadratic midpoint is a value on the original normal
            # profile. Recover the middle control for the restricted span.
            interpolated[1] = 2*interpolated[1] - .5*(interpolated[0] + interpolated[2])
            clipped.ribbon.control_normals = interpolated
        return clipped

    coefficients = np.column_stack((source.control_points, normals)) if with_normals else source.control_points
    spline_t = np.asarray(source.knots, dtype=np.float64).copy()
    spline_c = np.asarray(coefficients, dtype=np.float64).copy()
    for bound in (lo, hi):
        multiplicity = np.count_nonzero(spline_t == bound)
        insertions = source.degree + 1 - multiplicity
        if insertions > 0:
            if hasattr(BSpline, "insert_knot"):
                sp = BSpline(spline_t, spline_c, source.degree).insert_knot(bound, m=insertions)
                spline_t, spline_c = sp.t, sp.c
            else:
                spline_t, spline_c = _insert_bspline_knot(spline_t, spline_c, source.degree, bound, m=insertions)
    start = int(np.searchsorted(spline_t, lo, side="left"))
    stop = int(np.searchsorted(spline_t, hi, side="right"))
    clipped.knots = (spline_t[start:stop].copy() - lo)/(hi-lo)
    positions = spline_c[start:stop-source.degree-1]
    clipped.control_points = positions[:, :3].copy()
    if with_normals:
        clipped.ribbon.control_normals = positions[:, 3:].copy()
    return clipped


def _restore_proposals(old, simplified, evidence, scale):
    coverage = _CurveCoverage(simplified.curves.values(), scale)
    cameras = evidence.evaluator
    claimed = np.zeros((len(cameras.views), cameras.h*cameras.w), dtype=bool)
    work = []
    for cid, curve in sorted(old.curves.items()):
        if cid in simplified.curves and _same_parameterization(curve, simplified.curves[cid]):
            continue
        if curve.role == "BRIDGE" or (curve.ribbon is not None and curve.ribbon.view_mode == "HORIZON_CONTOUR"):
            continue
        u, points, tangent = _sample_curve(curve, scale)
        if not _long_enough(points, scale):
            continue
        uncovered = ~coverage.fixed_coverage(points, tangent)
        if not any(_long_enough(points[run], scale) for run in _runs(uncovered, np.ones(len(u), dtype=bool))):
            continue
        work.append((cid, u, points, tangent, uncovered))
    if not work:
        return coverage, claimed, [], 0, 0

    if len(coverage.segments):
        a, b = np.moveaxis(coverage.segments, 1, 0)
        rails = evidence.query(.5*(a + b), b - a, edge_distance_px=_COVERED_EDGE_DISTANCE_PX)
        # Claim only the nearest coherent RGB+depth cell. Nearby alternative
        # edges stay eligible if the scaffold does not actually explain them.
        _explain_pixels(claimed, rails.match_pixel)

    samples = np.concatenate([row[2] for row in work])
    witnesses = evidence.query(samples, np.concatenate([row[3] for row in work])).match_pixel
    fresh = _unexplained_pixels(claimed, witnesses)
    supported, shared_bearings = _connected_evidence(samples, fresh, evidence)
    repeated = int(np.count_nonzero((witnesses >= 0) & ~fresh))
    offset, proposals = 0, []
    for cid, u, points, tangent, uncovered in work:
        region = slice(offset, offset + len(u))
        active = uncovered & supported[region]
        # Neighboring samples require the same angularly independent witnesses.
        linked = shared_bearings[region]
        local_support = fresh[:, region].sum(axis=0)
        for run in _runs(active, linked):
            if _long_enough(points[run], scale):
                rank = (float(np.mean(local_support[run])), float(np.linalg.norm(np.diff(points[run], axis=0), axis=1).sum()))
                proposals.append((rank, cid, u[run], points[run], tangent[run], witnesses[:, offset+run],
                                  fresh[:, offset+run]))
        offset += len(u)
    proposals.sort(key=lambda row: row[0], reverse=True)
    return coverage, claimed, proposals, len(work), repeated


def _endpoint(net, original, curve, end, u, point, restored, new_ids):
    if (end == 0 and u == 0.) or (end == 1 and u == 1.):
        old_id = curve.start_node_id if end == 0 else curve.end_node_id
        node = original.nodes.get(old_id)
        if node is not None and np.allclose(point, node.position, atol=1.e-9, rtol=0.):
            current = net.nodes.get(old_id)
            if current is not None and np.allclose(point, current.position, atol=1.e-9, rtol=0.):
                return old_id
            if old_id not in restored:
                restored[old_id] = next(new_ids)
                net.nodes[restored[old_id]] = JunctionNode(restored[old_id], node.position.copy(), kind=node.kind)
            return restored[old_id]
    new_id = next(new_ids)
    net.nodes[new_id] = JunctionNode(new_id, point.copy())
    return new_id


def preserve_supported_intervals(original: CurveNetwork3D, simplified: CurveNetwork3D, evidence, scale: float) -> dict:
    """Keep non-duplicated pieces independently supported in the training cameras."""
    coverage, claimed, proposals, checked, repeated = _restore_proposals(original, simplified, evidence, scale)
    curve_ids = count(max((*original.curves, *simplified.curves), default=-1) + 1)
    node_ids = count(max((*original.nodes, *simplified.nodes), default=-1) + 1)
    carrier_ids = count(max((*original.carriers, *simplified.carriers), default=-1) + 1)
    restored_nodes, restored_carriers, receipt = {}, {}, []
    for _, cid, u, points, tangents, matched, previous in proposals:
        pending = np.ones(len(u), dtype=bool)
        while pending.any():
            uncovered = pending & ~coverage.restored_coverage(points, tangents)
            fresh = _unexplained_pixels(claimed, matched)
            if np.array_equal(previous, fresh):
                active, connected = uncovered, np.ones(len(u), dtype=bool)
            else:
                supported, connected = _connected_evidence(points, fresh, evidence)
                active = uncovered & supported
            run = next((part for part in _runs(active, connected) if _long_enough(points[part], scale)), None)
            if run is None:
                break
            pending[run] = False
            source = original.curves[cid]
            lo, hi = map(float, u[run[[0, -1]]])
            curve = _restrict_curve(source, lo, hi)
            curve.curve_id = next(curve_ids)
            curve.start_node_id = _endpoint(simplified, original, source, 0, lo, curve.control_points[0],
                                           restored_nodes, node_ids)
            curve.end_node_id = _endpoint(simplified, original, source, 1, hi, curve.control_points[-1],
                                         restored_nodes, node_ids)
            carrier = original.carriers.get(source.carrier_id)
            if carrier is not None:
                if source.carrier_id not in restored_carriers:
                    restored_carriers[source.carrier_id] = next(carrier_ids)
                    copy_carrier = copy.deepcopy(carrier)
                    copy_carrier.carrier_id = restored_carriers[source.carrier_id]
                    copy_carrier.member_curve_ids = []
                    copy_carrier.is_closed_loop = False
                    simplified.carriers[copy_carrier.carrier_id] = copy_carrier
                curve.carrier_id = restored_carriers[source.carrier_id]
                simplified.carriers[curve.carrier_id].member_curve_ids.append(curve.curve_id)
            else:
                curve.carrier_id = -1
            explained = np.where(fresh[:, run], matched[:, run], -1)
            witnesses = [v.view_name for v, seen in zip(evidence.evaluator.views, fresh[:, run].sum(axis=1))
                         if seen >= 2]
            curve.supporting_views = witnesses
            simplified.curves[curve.curve_id] = curve
            coverage.add(points[run])
            _explain_pixels(claimed, explained)
            receipt.append({"source_curve_id": cid, "curve_id": curve.curve_id, "source_interval_u": [lo, hi],
                            "minimum_supporting_training_views": int(np.min(fresh[:, run].sum(axis=0))),
                            "supporting_training_views": witnesses,
                            "length_scene_pixels": float(curve.arc_length()/scale)})
    if receipt:
        simplified.rebuild_node_incidence()
    return {"tested_source_curves": checked, "supported_uncovered_runs": len(proposals),
            "training_pixel_votes_already_explained_by_scaffold": repeated,
            "preserved_intervals": len(receipt), "interval_receipts": receipt}
