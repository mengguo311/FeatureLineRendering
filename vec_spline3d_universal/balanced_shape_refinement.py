"""Weak shape fitting and finite multi-view ownership for a cleaner drawing."""

from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from itertools import count, islice

import numpy as np
from scipy.spatial import cKDTree

from .balanced_shape_fit import fit_balanced_shape
from .canonical_detail_preservation import _long_enough, _restrict_curve, _runs, _sample_curve
from .canonical_soft_refinement import _Hypothesis, _observed_runs, _reference_tangents, _restore_junctions, _unit
from .schema import GeometricCarrierSpec, JunctionNode, ParametricCurvePrimitive, bspline_basis_matrices


_LOCAL_REACH = 6.0
_SAME_TANGENT = np.cos(np.deg2rad(23.))
_MATCH_TANGENT = np.cos(np.deg2rad(32.))
_DUPLICATE_RADIUS = 1.05
_MIN_TRACK_PX = 5.0


@dataclass(frozen=True)
class _SampleSpan:
    curve_id: int
    region: slice
    points: np.ndarray
    tangents: np.ndarray


@dataclass(frozen=True)
class _FittedTrack:
    guide_id: int
    curve: ParametricCurvePrimitive
    points: np.ndarray
    tangents: np.ndarray
    observations: np.ndarray
    guide_points: np.ndarray
    guide_parameters: np.ndarray


def _nearby_samples(net, anchor, scale):
    spans = []
    start = 0
    for cid, curve in sorted(net.curves.items()):
        if curve.role == "BRIDGE" or (curve.ribbon is not None and curve.ribbon.view_mode == "HORIZON_CONTOUR"):
            continue
        _, points, tangents = _sample_curve(curve, scale)
        if not np.isfinite(anchor.query(points, distance_upper_bound=(_LOCAL_REACH + .8)*scale)[0]).any():
            continue
        region = slice(start, start+len(points))
        spans.append(_SampleSpan(cid, region, points, tangents))
        start = region.stop
    return spans


def _source_lanes(reference, directions, source_index, source_points, source_tangent, votes, quality, ids, scale):
    if source_index is None:
        return [[] for _ in reference]
    result = []
    for point, tangent, inds in zip(reference, directions, source_index.query_ball_point(reference, _LOCAL_REACH*scale)):
        inds = np.asarray(inds, dtype=int)
        delta = (source_points[inds]-point)/scale
        axial = delta @ tangent
        alignment = source_tangent[inds] @ tangent
        keep = (abs(alignment) >= _MATCH_TANGENT) & (abs(axial) <= 1.05)
        pos = source_points[inds]-axial[:, None]*scale*tangent
        ranks = quality[inds] - .15*np.linalg.norm(delta, axis=1) - .27*abs(axial)
        row = []
        for j in np.flatnonzero(keep)[np.argsort(-ranks[keep], kind="stable")]:
            if all(np.linalg.norm(pos[j]-old.point) >= .66*scale for old in row):
                idx = inds[j]
                row.append(_Hypothesis(pos[j], tangent, float(ranks[j]), int(votes[idx]), int(ids[idx])))
                if len(row) == 4:
                    break
        result.append(row)
    return result


def _rgbd_lanes(references, evidence, scale):
    """Recognize nearby cross-section lanes by lifting actual RGB/depth pixels."""
    xyz = np.concatenate([row[2] for row in references])
    tangents, lateral, normal = (np.concatenate([row[k] for row in references]) for k in (3, 4, 5))
    options = np.stack((np.zeros_like(xyz), lateral*2.1, -lateral*2.1, normal*1.65, -normal*1.65), axis=1)
    for start in range(0, len(xyz), 128):
        region = slice(start, start+128)
        center, tangent = xyz[region], tangents[region]
        seed = center[:, None]+scale*options[region]
        direction = np.broadcast_to(tangent[:, None], seed.shape)
        flat = seed.reshape(-1, 3)
        proof = evidence.query(flat, direction.reshape(-1, 3))
        mask = proof.support_mask.T
        lifted = evidence.lift_witness_pixels(proof.match_pixel).transpose(1, 0, 2)
        points = np.repeat(center, seed.shape[1], axis=0)
        t = direction.reshape(-1, 3)
        delta = (np.where(mask[..., None], lifted, points[:, None])-points[:, None])/scale
        delta -= (delta*t[:, None]).sum(axis=2)[..., None]*t[:, None]
        separation = np.linalg.norm(delta[:, None]-delta[:, :, None], axis=-1)
        clusters = (separation <= 1.10) & mask[:, :, None] & mask[:, None]
        size = clusters.sum(axis=-1)
        cost = np.where(clusters, separation, 0.).sum(axis=-1)/np.maximum(size, 1)
        chosen = np.argmax(size-.6*cost, axis=1)
        votes = clusters[np.arange(len(flat)), chosen]
        counts = votes.sum(axis=1)
        offset = np.sum(delta*votes[..., None], axis=1)/np.maximum(counts[:, None], 1)
        positions = points+scale*offset
        displacement = np.linalg.norm(offset, axis=1)
        multiple = (counts >= 2) & (displacement <= _LOCAL_REACH)
        if multiple.any():
            multiple[multiple] = evidence.independent_support(positions[multiple], votes[multiple].T, minimum_views=2)
        single = (counts == 1) & (displacement <= 2.65)
        valid = multiple | single
        residual = np.where(votes, proof.reprojection_distance_px.T, 0.).sum(axis=1)/np.maximum(counts, 1)
        quality = np.log1p(np.minimum(counts, 12)) - .34*residual - .16*displacement - .45*single
        for i in range(len(center)):
            row = []
            candidates = np.arange(i*seed.shape[1], (i+1)*seed.shape[1])
            for j in candidates[np.argsort(-quality[candidates], kind="stable")]:
                if valid[j] and all(np.linalg.norm(positions[j]-other.point) >= .66*scale for other in row):
                    row.append(_Hypothesis(positions[j], t[j], float(quality[j]), int(counts[j]), -1))
            yield row


def _fit_track(guide_id, template, reference, guide_parameters, sequence, scale):
    observed = np.array([o.point for o in sequence])
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(observed, axis=0), axis=1))]
    if lengths[-1] < _MIN_TRACK_PX*scale or len(lengths) < 6:
        return None
    u = lengths/lengths[-1]
    weights = np.clip(np.asarray([o.donors for o in sequence])/4., .5, 2.)
    fitted = fit_balanced_shape(observed, reference, scale=scale, weights=weights, stations=u, max_displacement=1.35)
    if fitted is None:
        return None
    controls, knots, degree = fitted
    basis, derivative, _, _, _ = bspline_basis_matrices(len(controls), u, degree=degree, knots=knots)
    new = copy.deepcopy(template)
    new.primitive_type = "CUBIC_BSPLINE_3D" if degree > 1 else "LINE_3D"
    new.control_points, new.knots, new.degree, new.role = controls, knots, degree, "PRIMARY"
    if new.ribbon is not None:
        normal = template.mean_surface_normal()
        new.ribbon.coaxial_family_id = -1
        if normal is not None:
            new.ribbon.control_normals = np.tile(normal, (len(controls), 1))
    # Keep the original fit parameter for exact restriction of its finite accepted span.
    return _FittedTrack(guide_id, new, basis @ controls, _unit(derivative @ controls), observed,
                        reference, guide_parameters), u


def _same_shape_votes(points, a, b, evidence):
    common = (a >= 0) & (a == b)
    valid = common.sum(axis=0) >= 3
    if valid.any():
        valid[valid] = evidence.independent_support(points[valid], common[:, valid])
    return valid


def _near_track(tree, points, tangents, later, later_tangent, scale):
    ds, inds = tree.query(points, k=min(9, len(later)), distance_upper_bound=(_LOCAL_REACH+.3)*scale)
    if ds.ndim == 1:
        ds, inds = ds[:, None], inds[:, None]
    found = np.isfinite(ds)
    safe = np.minimum(inds, len(later)-1)
    directional = np.sum(later_tangent[safe]*tangents[:, None], axis=2)
    close = found & (ds <= _DUPLICATE_RADIUS*scale) & (abs(directional) >= _SAME_TANGENT)
    dense = np.where(close, ds, np.inf)
    row = np.arange(len(points))
    best = np.argmin(dense, axis=1)
    return found[:, 0], np.isfinite(dense[row, best]), safe[row, best], abs(directional[:, 0])


def _bounded_witness_runs(strong, votes, separation, scale):
    """Include singly observed stations between nearby multi-view anchors."""
    n = len(strong)
    stations = np.r_[0., np.cumsum(separation)]
    hits = np.flatnonzero(strong)
    if len(hits) < 2:
        return np.zeros(n, dtype=bool)
    left = np.maximum.accumulate(np.where(strong, np.arange(n), 0))
    right = np.minimum.accumulate(np.where(strong, np.arange(n), n-1)[::-1])[::-1]
    bounded = ((np.arange(n) >= hits[0]) & (np.arange(n) <= hits[-1]) & (left < right)
               & (stations[right]-stations[left] <= 2.60*scale))
    # Every included weak sample still needs its own measured RGB-D contact.
    return strong | (bounded & votes.any(axis=0))


def _emit_tracks(net, proposals, evidence, scale, stats):
    if not proposals:
        return []
    points = np.concatenate([fit.points for fit, _ in proposals])
    tangents = np.concatenate([fit.tangents for fit, _ in proposals])
    proof = evidence.query(points, tangents)
    pair = proof.support_mask[:, :-1] & proof.support_mask[:, 1:]
    strong = proof.independent_views >= 2
    links = np.zeros(len(points), dtype=bool)
    nearby = np.flatnonzero(strong[:-1] & strong[1:] & (pair.sum(axis=0) >= 2))
    if len(nearby):
        links[nearby] = evidence.independent_support(.5*(points[nearby]+points[nearby+1]), pair[:, nearby], minimum_views=2)
    curve_ids = count(max(net.curves, default=-1)+1)
    node_ids = count(max(net.nodes, default=-1)+1)
    carrier_ids = count(max(net.carriers, default=-1)+1)
    emitted = []
    ends = defaultdict(list)
    start = 0
    for fit, u in proposals:
        region = slice(start, start+len(u))
        start = region.stop
        locally_strong = strong[region]
        valid = _bounded_witness_runs(locally_strong, proof.support_mask[:, region],
                                      np.linalg.norm(np.diff(fit.points, axis=0), axis=1), scale)
        connected = links[region].copy()
        adjacent = (pair[:, region.start:region.stop-1].sum(axis=0) >= 1)
        connected[:-1] |= adjacent & ~(locally_strong[:-1] & locally_strong[1:])
        for run in _runs(valid, connected):
            anchors = np.flatnonzero(locally_strong[run])
            if len(anchors) < 4:
                continue
            run = run[anchors[0]:anchors[-1]+1]
            span = fit.points[run]
            strong_fraction = float(locally_strong[run].mean())
            if strong_fraction < .68:
                continue
            if not _long_enough(span, scale) or np.linalg.norm(np.diff(span, axis=0), axis=1).sum() < _MIN_TRACK_PX*scale:
                continue
            idx = region.start+run
            votes = proof.support_mask[:, idx]
            cameras = votes.sum(axis=1) >= 2
            # This is a track-level certificate as well as point/neighbor checks.
            if cameras.sum() < 3 or not evidence.independent_support(span.mean(axis=0, keepdims=True), cameras[:, None]).item():
                continue
            if np.max(np.linalg.norm(fit.points[run]-fit.observations[run], axis=1)) > 1.35*scale:
                continue
            a, b = run[[0, -1]]
            curve = _restrict_curve(fit.curve, float(u[a]), float(u[b]))
            old_start, old_end = curve.start_node_id, curve.end_node_id
            curve.curve_id, curve.carrier_id = next(curve_ids), next(carrier_ids)
            curve.start_node_id, curve.end_node_id = next(node_ids), next(node_ids)
            for nid, point in zip((curve.start_node_id, curve.end_node_id), curve.control_points[[0, -1]]):
                net.nodes[nid] = JunctionNode(nid, point.copy(), kind="ENDPOINT")
            net.curves[curve.curve_id] = curve
            net.carriers[curve.carrier_id] = GeometricCarrierSpec(curve.carrier_id, curve.primitive_type,
                curve.control_points[0].copy(), -curve.endpoint_tangent(0), member_curve_ids=[curve.curve_id])
            curve.supporting_views = [view.view_name for view, yes in zip(evidence.evaluator.views, cameras) if yes]
            if old_start >= 0 and fit.guide_parameters[a] == 0.:
                ends[old_start].append((curve.start_node_id, curve.curve_id, 0))
            if old_end >= 0 and fit.guide_parameters[b] == 1.:
                ends[old_end].append((curve.end_node_id, curve.curve_id, 1))
            emitted.append((curve.curve_id, span, fit.tangents[run], proof.match_pixel[:, idx]))
            stats["structured_receipts"].append({"curve_id": curve.curve_id, "guide_curve_id": fit.guide_id,
                "guide_interval_u": [float(fit.guide_parameters[a]), float(fit.guide_parameters[b])],
                "span_length_scene_px": curve.arc_length()/scale, "minimum_angular_views": 2 if strong_fraction == 1. else 1,
                "two_view_station_fraction": strong_fraction,
                "training_view_names": curve.supporting_views,
                "median_template_deviation_scene_px": float(np.median(np.linalg.norm(span-fit.guide_points[run], axis=1))/scale)})
    stats["certified_guide_junctions"] = _restore_junctions(net, ends, evidence, scale)
    return emitted


def _suppress_redundancy(net, sampled, source_proof, emitted, evidence, scale, stats):
    if not sampled or not emitted:
        return
    later = np.concatenate([span for _, span, _, _ in emitted])
    tangent = np.concatenate([direction for _, _, direction, _ in emitted])
    pixels = np.concatenate([proof for _, _, _, proof in emitted], axis=1)
    ids = np.concatenate([np.full(len(span), cid) for cid, span, _, _ in emitted])
    tree = cKDTree(later)
    weights = stats["ink_weights"]
    overlap_load = np.zeros(len(later))
    endpoints = {nid: node.degree for nid, node in net.nodes.items()}
    for span in sampled:
        cid, r = span.curve_id, span.region
        curve = net.curves[cid]
        near, close, assignment, agreement = _near_track(tree, span.points, span.tangents, later, tangent, scale)
        context = near.mean()
        if context < .55:
            continue
        same = np.zeros(len(near), dtype=bool)
        if close.any():
            same[close] = _same_shape_votes(span.points[close], source_proof.match_pixel[:, r][:, close],
                                          pixels[:, assignment[close]], evidence)
        degree = max(endpoints.get(curve.start_node_id, 0), endpoints.get(curve.end_node_id, 0))
        role = curve.ribbon.cole_category if curve.ribbon is not None else "SHARP_CREASE"
        structural_boundary = role == "EXTERIOR_SILHOUETTE"
        # Only remove an isolated curve if its entire finite extent has the same
        # surface and native-pixel evidence from one already retained curve.
        cover = same.mean()
        if degree <= 1 and not structural_boundary and cover >= .90 and same[[0, -1]].all():
            owners, counts = np.unique(ids[assignment[same]], return_counts=True)
            if counts.max()/len(same) >= .90:
                del net.curves[cid]
                stats["retired_receipts"].append({"curve_id": cid, "owner_curve_id": int(owners[np.argmax(counts)]),
                    "shared_training_span_fraction": float(cover), "operation": "same_finite_edge"})
                continue

        two = (source_proof.independent_views[r] >= 2).mean()
        three = source_proof.supported[r].mean()
        observable = (source_proof.observable_views[r] >= 3).mean()
        length = np.linalg.norm(np.diff(span.points, axis=0), axis=1).sum()/scale
        # Soft visibility is reserved for ambiguous details in the immediate
        # neighborhood of supported structure. Geometric evaluation retains them.
        rank = .57*two+.43*three
        junction_floor = .38 if degree > 2 else .19
        orientation = np.where(near, agreement < .81, False).mean()
        shade = 1.
        if observable >= .48 and length < 33. and not structural_boundary:
            shade = 1.-context*(.73+.15*orientation)*np.clip((.78-rank)/.63, 0., 1.)
            # Retain photometrically valid fine texture as a secondary layer
            # where longer, independently supported structure is already drawn.
            if length < 19.:
                shade = min(shade, 1. - context*.73*orientation*np.clip((.96-rank)/.68, 0., 1.))
        shade = min(shade, 1.-.78*cover, 1.-.54*close.mean())
        if shade < .97:
            weights[str(cid)] = float(max(junction_floor if not structural_boundary else .55, shade))
        if close.any():
            # Sample counts vary by primitive. Charge one shared span per
            # remaining curve rather than one charge per sampled vertex.
            np.maximum.at(overlap_load, np.unique(assignment[close]), weights.get(str(cid), 1.))

    start = 0
    for cid, span, _, _ in emitted:
        stop = start+len(span)
        overlap = overlap_load[start:stop]
        # One neighboring sample is enough to describe an overlapping stroke
        # footprint at this sampling pitch. Leave exposed tracks at full ink.
        footprint = np.maximum.reduce((overlap, np.r_[overlap[1:], 0.], np.r_[0., overlap[:-1]]))
        fraction = float((footprint > .15).mean())
        if fraction >= .30:
            weights[str(cid)] = max(.38, 1.-.81*fraction)
            stats["shared_ink_structures"] = stats.get("shared_ink_structures", 0)+1
        start = stop


def refine_balanced_shapes(net, guides, evidence, scale):
    """Install finite measured shape representatives over an observation-first network."""
    references = []
    for cid, curve in sorted(guides.curves.items()):
        if curve.role.startswith("CANONICAL_") and curve.arc_length() >= _MIN_TRACK_PX*scale:
            u, points, tangents = _reference_tangents(curve, scale)
            _, _, _, lateral, normal = curve.evaluate_darboux_frame(len(points))
            references.append((cid, curve, points, tangents, lateral, normal, u))
    stats = {"guide_count": len(references), "proposal_count": 0, "structured_intervals": 0, "certified_guide_junctions": 0,
             "retired_duplicate_intervals": 0, "ink_weighted_intervals": 0,
             "structured_receipts": [], "retired_receipts": [], "ink_weights": {}}
    if not references:
        return stats
    anchor = cKDTree(np.concatenate([row[2] for row in references]))
    sampled = _nearby_samples(net, anchor, scale)
    source = None
    if sampled:
        source_points = np.concatenate([s.points for s in sampled])
        source_tangents = np.concatenate([s.tangents for s in sampled])
        source = evidence.query(source_points, source_tangents)
        confirmed = (source.independent_views >= 2) | ((source.supporting_views == 1) & (source.observable_views >= 3))
        voters = source.support_mask[:, confirmed]
        count_views = voters.sum(axis=0)
        reprojection = np.where(voters, source.reprojection_distance_px[:, confirmed], 0.).sum(axis=0)
        source_rank = (np.log1p(np.minimum(count_views, 12)) - .33*reprojection/np.maximum(count_views, 1)
                       - .45*(source.independent_views[confirmed] < 2))
        source_ids = np.concatenate([np.full(len(s.points), s.curve_id) for s in sampled])[confirmed]
        source_points, source_tangents = source_points[confirmed], source_tangents[confirmed]
        source_index = cKDTree(source_points) if len(source_points) else None
    else:
        source_index = source_points = source_tangents = count_views = source_rank = source_ids = None

    rgb_lanes = _rgbd_lanes(references, evidence, scale)
    proposals = []
    for cid, template, xyz, direction, _, _, u in references:
        geom = _source_lanes(xyz, direction, source_index, source_points, source_tangents,
                             count_views, source_rank, source_ids, scale)
        ordered = []
        for a, b in zip(geom, islice(rgb_lanes, len(xyz))):
            row = []
            for option in sorted(a+b, key=lambda q: -q.strength):
                if all(np.linalg.norm(option.point-item.point) >= .64*scale for item in row):
                    row.append(option)
            ordered.append(row[:5])
        for start, path in _observed_runs(ordered, xyz, direction, scale):
            region = slice(start, start+len(path))
            fit = _fit_track(cid, template, xyz[region], u[region], path, scale)
            if fit is not None:
                proposals.append(fit)
    stats["proposal_count"] = len(proposals)
    emitted = _emit_tracks(net, proposals, evidence, scale, stats)
    _suppress_redundancy(net, sampled, source, emitted, evidence, scale, stats)
    stats["structured_intervals"] = len(emitted)
    stats["retired_duplicate_intervals"] = len(stats["retired_receipts"])
    stats["ink_weighted_intervals"] = len(stats["ink_weights"])
    net.rebuild_node_incidence()
    return stats
