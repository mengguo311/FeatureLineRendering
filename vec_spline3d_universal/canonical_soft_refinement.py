"""Use canonical scaffolds to organize observed shape, then fit finite curves."""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from itertools import count, islice

import numpy as np
from scipy.spatial import cKDTree

from .canonical_detail_preservation import (
    _CurveCoverage, _long_enough, _restrict_curve, _runs, _same_parameterization, _sample_curve,
)
from .schema import (
    GeometricCarrierSpec, JunctionNode, RibbonGeometry, bspline_basis_matrices,
    fit_clamped_bspline_to_polyline,
)
from .soft_scaffold_fit import fit_soft_scaffold


_SEARCH = 4.0
_AXIAL_NEAR = .72
_MATCH_DIRECTION = np.cos(np.deg2rad(32.))
_LANE_SEPARATION = .72
_STEP = .86
_MIN_SPAN = 3.5
_JUNCTION_DISTANCE = .66
_RGBD_CLUSTER_RADIUS = 1.2


@dataclass(frozen=True)
class _Hypothesis:
    point: np.ndarray
    direction: np.ndarray
    strength: float
    donors: int
    curve_id: int


def _unit(vector):
    return vector/np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1.e-12)


def _tracks_at_stations(reference, tangents, tree, points, original_tangents, strengths, cameras, ids, scale):
    candidate_lists = tree.query_ball_point(reference, _SEARCH*scale)
    all_stations = []
    for point, direction, found in zip(reference, tangents, candidate_lists):
        if not found:
            all_stations.append([])
            continue
        ids_local = np.asarray(found, dtype=int)
        alignment = original_tangents[ids_local] @ direction
        delta = (points[ids_local] - point)/scale
        axial = np.abs(delta @ direction)
        keep = (abs(alignment) >= _MATCH_DIRECTION) & (axial <= _AXIAL_NEAR)
        strength = strengths[ids_local] - .17*np.linalg.norm(delta, axis=1) - .28*axial
        selected = []
        for index in np.flatnonzero(keep)[np.argsort(-strength[keep], kind="stable")]:
            i = ids_local[index]
            measured = points[i]
            if any(np.linalg.norm(measured - old.point) < _LANE_SEPARATION*scale for old in selected):
                continue
            selected.append(_Hypothesis(measured, np.sign(alignment[index])*original_tangents[i],
                                        float(strength[index]), int(cameras[i]), int(ids[i])))
            if len(selected) == 5:
                break
        all_stations.append(selected)
    return all_stations


def _observed_runs(hypotheses, reference, tangents, scale):
    """Select a continuous observation path without jumping between local tracks."""
    start, costs, parents = 0, [], []

    def backtrace():
        last = int(np.argmax(costs[-1]))
        indices = [last]
        for predecessor in parents[:0:-1]:
            indices.append(int(predecessor[indices[-1]]))
        return start, [hypotheses[start+i][choice] for i, choice in enumerate(reversed(indices))]

    for i, current in enumerate(hypotheses):
        if not current:
            if costs:
                yield backtrace()
                costs, parents = [], []
            continue
        strength = np.asarray([row.strength for row in current])
        if costs:
            previous = hypotheses[i-1]
            displacement = np.asarray([q.point for q in current])[None] - np.asarray([q.point for q in previous])[:, None]
            direction = _unit(tangents[i-1] + tangents[i])
            advance = displacement @ direction
            transverse = np.linalg.norm(displacement - advance[..., None]*direction, axis=-1)/scale
            nominal = np.linalg.norm(reference[i]-reference[i-1])/scale
            allowed = ((advance > .12*scale) & (advance <= (nominal+1.22)*scale)
                       & (transverse <= .55 + .34*nominal))
            scores = costs[-1][:, None] - .95*transverse - .24*abs(advance/scale - nominal)
            scores = np.where(allowed, scores, -np.inf)
            if np.isfinite(scores).any():
                parents.append(np.argmax(scores, axis=0))
                costs.append(strength + np.max(scores, axis=0))
                continue
            yield backtrace()
        start, costs, parents = i, [strength], [None]
    if costs:
        yield backtrace()


def _reference_tangents(curve, scale):
    n = int(np.clip(np.ceil(curve.arc_length()/(_STEP*scale)) + 1, 5, 512))
    u, x, d, _ = curve.evaluate(n)
    return u, x, _unit(d)


def _fit_parametric(template, fitted, scale):
    """Use the smallest finite model which describes the measured soft shape."""
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(fitted, axis=0), axis=1))]
    if lengths[-1] < _MIN_SPAN*scale or np.any(np.diff(lengths) <= 1.e-9*scale):
        return None
    u = lengths/lengths[-1]
    normals = template.mean_surface_normal()
    for count_points in sorted({min(k, len(fitted)) for k in (2, 4, 5, 6, 8)}):
        controls, knots, degree, max_error = fit_clamped_bspline_to_polyline(
            fitted, count_points, reg_smooth=.0015)
        allowed = .20 if count_points == 2 else .38
        if max_error > allowed*scale:
            continue
        b, d, _, _, _ = bspline_basis_matrices(count_points, u, degree=degree, knots=knots)
        result = copy.deepcopy(template)
        result.primitive_type = "LINE_3D" if count_points == 2 else "CUBIC_BSPLINE_3D"
        result.control_points, result.knots, result.degree = controls, knots, degree
        result.role = "PRIMARY" if template.role.startswith("CANONICAL_") else template.role
        if result.ribbon is not None:
            if normals is None:
                result.ribbon = None
            else:
                result.ribbon.control_normals = np.tile(normals, (count_points, 1))
                result.ribbon.coaxial_family_id = -1
        elif normals is not None:
            result.ribbon = RibbonGeometry("DIHEDRAL_CREASE", np.tile(normals, (count_points, 1)))
        return result, u, b @ controls, _unit(d @ controls)
    return None


def _source_observations(original, reference_points, evidence, scale):
    """Only query original spans within reach of a proposed geometry edit."""
    anchors = cKDTree(reference_points)
    observed = []
    for cid, curve in sorted(original.curves.items()):
        if curve.role == "BRIDGE" or (curve.ribbon is not None and curve.ribbon.view_mode == "HORIZON_CONTOUR"):
            continue
        _, xyz, direction = _sample_curve(curve, scale)
        near, _ = anchors.query(xyz, distance_upper_bound=(_SEARCH + _STEP)*scale)
        keep = np.isfinite(near)
        if keep.any():
            observed.append((cid, xyz[keep], direction[keep]))
    if not observed:
        return None
    points = np.concatenate([p for _, p, _ in observed])
    tangents = np.concatenate([t for _, _, t in observed])
    ids = np.concatenate([np.full(len(p), cid) for cid, p, _ in observed])
    proof = evidence.query(points, tangents)
    usable = proof.supported
    if not usable.any():
        return None
    distances = proof.reprojection_distance_px[:, usable]
    counts = proof.supporting_views[usable]
    error = np.where(np.isfinite(distances), distances, 0.).sum(axis=0)/counts
    # A larger camera count helps choose among nearby original samples, with
    # saturation to avoid preferring dense camera sectors over good 3D contact.
    weights = np.log1p(np.minimum(counts, 12)) - .38*error
    return points[usable], tangents[usable], weights, counts, ids[usable]


def _rgbd_stations(references, evidence, scale):
    """Recover measured transverse offsets when the original 3D tracks are sparse."""
    points = np.concatenate([row[3] for row in references])
    directions = np.concatenate([row[4] for row in references])
    for start in range(0, len(points), 256):
        p = points[start:start+256]
        t = directions[start:start+256]
        proof = evidence.query(p, t)
        votes = proof.support_mask.T
        lifted = evidence.lift_witness_pixels(proof.match_pixel).transpose(1, 0, 2)
        offsets = (np.where(votes[..., None], lifted, p[:, None]) - p[:, None])/scale
        # Witness pixels need not land at the same longitudinal station.
        offsets -= np.sum(offsets*t[:, None], axis=-1)[..., None]*t[:, None]
        separation = np.linalg.norm(offsets[:, :, None] - offsets[:, None], axis=-1)
        clusters = (separation <= _RGBD_CLUSTER_RADIUS) & votes[:, :, None] & votes[:, None]
        sizes = clusters.sum(axis=-1)
        distances = np.where(clusters, separation, 0.).sum(axis=-1)/np.maximum(sizes, 1)
        center = np.argmax(sizes - .5*distances, axis=1)
        indices = np.arange(len(p))
        witnesses = clusters[indices, center]
        enough = sizes[indices, center] >= 3
        positions = p.copy()
        # The robust offset comes from the cameras, including its length and sign.
        positions[enough] += scale*np.nanmedian(
            np.where(witnesses[enough, :, None], offsets[enough], np.nan), axis=1)
        if enough.any():
            enough[enough] = evidence.independent_support(positions[enough], witnesses[enough].T)
        for i in range(len(p)):
            donors = sizes[i, center[i]]
            yield [_Hypothesis(positions[i], t[i], float(np.log1p(donors)), int(donors), -1)] if enough[i] else []


def _path_proposals(cid, template, uref, reference, directions, alternatives, scale):
    for start, sequence in _observed_runs(alternatives, reference, directions, scale):
        samples = np.asarray([row.point for row in sequence])
        if not _long_enough(samples, scale):
            continue
        spatial = slice(start, start+len(sequence))
        progress = uref[spatial]
        measure = np.clip(np.asarray([row.donors for row in sequence])/5., .6, 2.)
        rel_u = (progress - progress[0])/(progress[-1] - progress[0])
        fitted = fit_soft_scaffold(rel_u, samples, measure, reference[spatial], scale=scale)
        shape = _fit_parametric(template, fitted, scale)
        if shape is not None:
            fitted_curve, u, xyz, direction = shape
            sources = sorted({row.curve_id for row in sequence if row.curve_id >= 0})
            yield cid, fitted_curve, u, xyz, direction, sources, reference[spatial], progress


def _confirmed_runs(evidence, curves):
    if not curves:
        return
    coords = np.concatenate([item[3] for item in curves])
    tangents = np.concatenate([item[4] for item in curves])
    proof = evidence.query(coords, tangents)
    common = proof.support_mask[:, :-1] & proof.support_mask[:, 1:]
    linked = np.zeros(len(coords), dtype=bool)
    idx = np.flatnonzero(proof.supported[:-1] & proof.supported[1:] & (common.sum(axis=0) >= 3))
    linked[idx] = evidence.independent_support(.5*(coords[idx]+coords[idx+1]), common[:, idx])
    offset = 0
    for item in curves:
        n = len(item[3])
        region = slice(offset, offset+n)
        yield item, proof.supported[region], linked[region], proof.support_mask[:, region]
        offset += n


def _restore_junctions(net, endpoints, evidence, scale):
    """Share endpoints only if the proposed junction survives raw ray checks."""
    actions = []
    for samples in endpoints.values():
        if len(samples) < 2:
            continue
        positions = np.asarray([net.nodes[n].position for n, _, _ in samples])
        if np.linalg.norm(positions[:, None] - positions[None], axis=-1).max() > _JUNCTION_DISTANCE*scale:
            continue
        joint = positions.mean(axis=0)
        tangents = np.asarray([net.curves[cid].endpoint_tangent(end) for _, cid, end in samples])
        actions.append((samples, joint, tangents))
    if not actions:
        return 0
    points = np.concatenate([np.tile(p, (len(s), 1)) for s, p, _ in actions])
    directions = np.concatenate([t for _, _, t in actions])
    prepared = evidence.query(points, directions).supported
    offset, joined = 0, 0
    for samples, joint, _ in actions:
        usable = prepared[offset:offset+len(samples)].all()
        offset += len(samples)
        if not usable:
            continue
        key = samples[0][0]
        node = net.nodes[key]
        node.position = joint
        node.kind = "CORNER" if len(samples) == 2 else "JUNCTION_T" if len(samples) == 3 else "JUNCTION_MULTI"
        for _, cid, end in samples:
            curve = net.curves[cid]
            if end == 0:
                curve.start_node_id = key
            else:
                curve.end_node_id = key
            curve.control_points[0 if end == 0 else -1] = joint.copy()
        joined += 1
    return joined


def refine_observed_shapes(original, canonical, evidence, scale, *, allow_rgbd_offsets=False):
    """Replace hard edited geometry with evidence-backed soft finite intervals."""
    templates = [(cid, curve) for cid, curve in sorted(canonical.curves.items())
                 if cid not in original.curves or not _same_parameterization(original.curves[cid], curve)]
    references = [(cid, curve, *_reference_tangents(curve, scale)) for cid, curve in templates]
    result = {"scaffold_candidates": len(templates), "confirmed_intervals": 0,
              "observed_junctions": 0, "evaluated_proposals": 0, "confirmed_rgbd_intervals": 0,
              "interval_receipts": []}
    if not references:
        return result
    observed = _source_observations(original, np.concatenate([row[3] for row in references]), evidence, scale)
    proposals = []
    if observed is not None:
        tree = cKDTree(observed[0])
        for cid, template, uref, reference, directions in references:
            alternatives = _tracks_at_stations(reference, directions, tree, *observed, scale)
            proposals.extend(_path_proposals(cid, template, uref, reference, directions, alternatives, scale))
    if allow_rgbd_offsets:
        stations = _rgbd_stations(references, evidence, scale)
        for cid, template, uref, reference, directions in references:
            alternatives = list(islice(stations, len(reference)))
            proposals.extend(_path_proposals(cid, template, uref, reference, directions, alternatives, scale))

    next_curve = count(max((*original.curves, *canonical.curves), default=-1) + 1)
    next_node = count(max((*original.nodes, *canonical.nodes), default=-1) + 1)
    next_carrier = count(max((*original.carriers, *canonical.carriers), default=-1) + 1)
    remove = {cid for cid, _ in templates}
    for cid in remove:
        del canonical.curves[cid]
    canonical.coaxial_families = [
        dict(family, member_curve_ids=kept) for family in canonical.coaxial_families
        if (kept := [cid for cid in family["member_curve_ids"] if cid not in remove])
    ]
    coverage = _CurveCoverage(canonical.curves.values(), scale)
    endpoints = defaultdict(list)
    accepted_source_spans = defaultdict(list)
    accepted = result["interval_receipts"]
    result["evaluated_proposals"] = len(proposals)
    for item, valid, links, witnesses in _confirmed_runs(evidence, proposals):
        cid, curve, u, xyz, tangent, source_curves, ref, uref = item
        missing = ~(coverage.fixed_coverage(xyz, tangent) | coverage.restored_coverage(xyz, tangent))
        if not source_curves:
            for lo, hi in accepted_source_spans[cid]:
                missing &= (uref < lo) | (uref > hi)
        for run in _runs(valid & missing, links):
            if not _long_enough(xyz[run], scale):
                continue
            a, b = run[[0, -1]]
            new = _restrict_curve(curve, float(u[a]), float(u[b]))
            new.curve_id, new.carrier_id = next(next_curve), next(next_carrier)
            fetched = witnesses[:, run].sum(axis=1)
            new.supporting_views = [v.view_name for v, n in zip(evidence.evaluator.views, fetched) if n >= 2]
            new.start_node_id, new.end_node_id = next(next_node), next(next_node)
            for key, point in zip((new.start_node_id, new.end_node_id), new.control_points[[0, -1]]):
                canonical.nodes[key] = JunctionNode(key, point.copy())
            if uref[a] <= .01 and curve.start_node_id >= 0:
                endpoints[curve.start_node_id].append((new.start_node_id, new.curve_id, 0))
            if uref[b] >= .99 and curve.end_node_id >= 0:
                endpoints[curve.end_node_id].append((new.end_node_id, new.curve_id, 1))
            canonical.curves[new.curve_id] = new
            canonical.carriers[new.carrier_id] = GeometricCarrierSpec(
                new.carrier_id, new.primitive_type, new.control_points[0].copy(),
                _unit(new.control_points[-1] - new.control_points[0]), member_curve_ids=[new.curve_id])
            coverage.add(xyz[run])
            offset = np.linalg.norm(xyz[run] - ref[run], axis=1)/scale
            if source_curves:
                accepted_source_spans[cid].append((uref[a], uref[b]))
            else:
                result["confirmed_rgbd_intervals"] += 1
            accepted.append({"curve_id": new.curve_id, "scaffold_curve_id": cid, "source_curve_ids": source_curves,
                             "observation_type": "stage5_track" if source_curves else "lifted_rgbd_pixels",
                             "scaffold_interval_u": [float(uref[a]), float(uref[b])],
                             "median_scaffold_offset_scene_px": float(np.median(offset)),
                             "maximum_scaffold_offset_scene_px": float(np.max(offset)),
                             "minimum_training_views": int(witnesses[:, run].sum(axis=0).min())})
    result["observed_junctions"] = _restore_junctions(canonical, endpoints, evidence, scale)
    canonical.rebuild_node_incidence()
    result["confirmed_intervals"] = len(accepted)
    return result
