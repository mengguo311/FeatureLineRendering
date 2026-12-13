"""Associate observed 3D tracks before considering weak shape references."""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import dataclass
from itertools import count

import numpy as np
from scipy.spatial import cKDTree

from .canonical_detail_preservation import _long_enough, _restrict_curve, _runs, _sample_curve
from .observed_track_reference import estimate_track_reference
from .schema import (GeometricCarrierSpec, JunctionNode, ParametricCurvePrimitive, bspline_basis_matrices,
                     clamped_uniform_knots, fit_clamped_bspline_to_polyline)
from .soft_scaffold_fit import fit_soft_scaffold


_MAX_EDIT = .65
_MAX_GAP = 2.25
_CONTINUATION = np.cos(np.deg2rad(24.))
_GAP_ALIGNMENT = np.cos(np.deg2rad(30.))
_MAX_ANGLE_CHANGE = np.cos(np.deg2rad(18.))


def _unit(vectors):
    return vectors/np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-12)


@dataclass(frozen=True)
class _Samples:
    u: np.ndarray
    points: np.ndarray
    tangents: np.ndarray
    start: int

    @property
    def region(self):
        return slice(self.start, self.start+len(self.points))

    def end(self, end):
        i = -1 if end else 0
        return self.points[i], self.tangents[i] if end else -self.tangents[i]


@dataclass(frozen=True)
class _Replacement:
    source_id: int
    reference: str
    track_size: int
    source_region: slice
    source_interval: tuple[float, float]
    curve: ParametricCurvePrimitive
    points: np.ndarray
    tangents: np.ndarray
    shift: float


def _eligible(curve):
    return curve.role != "BRIDGE" and (curve.ribbon is None or (
        curve.ribbon.view_mode == "STATIC_FEATURE" and curve.ribbon.coaxial_family_id < 0
        and len(curve.ribbon.control_normals) != 0))


def _compatible(a, b):
    return a.role == b.role and (a.ribbon is None or b.ribbon is None or a.ribbon.edge_class == b.ribbon.edge_class)


def _pixel_neighbors(a, b, width, tolerance):
    return ((a >= 0) & (b >= 0)
            & ((a % width-b % width)**2 + (a // width-b // width)**2 <= tolerance*tolerance))


def _samples(net, scale):
    result = {}
    offset = 0
    for cid, curve in sorted(net.curves.items()):
        if _eligible(curve):
            u, p, t = _sample_curve(curve, scale)
            if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() >= 3.5*scale:
                result[cid] = _Samples(u, p, t, offset)
                offset += len(p)
    return result


def _supported_links(evidence, points, mask):
    shared = mask[:, :-1] & mask[:, 1:]
    linked = np.zeros(len(points), dtype=bool)
    indices = np.flatnonzero(shared.sum(axis=0) >= 3)
    if len(indices):
        linked[indices] = evidence.independent_support(.5*(points[indices]+points[indices+1]), shared[:, indices])
    return linked


def _joint_sources(net, samples, proof, evidence):
    links = {}
    for node in net.nodes.values():
        if node.degree != 2:
            continue
        a, b = node.incident
        if a[0] == b[0] or a[0] not in samples or b[0] not in samples:
            continue
        if not _compatible(net.curves[a[0]], net.curves[b[0]]):
            continue
        left, right = samples[a[0]], samples[b[0]]
        if -left.end(a[1])[1] @ right.end(b[1])[1] < _CONTINUATION:
            continue
        li = left.region.stop-2 if a[1] else left.region.start
        ri = right.region.stop-2 if b[1] else right.region.start
        support = (proof.support_mask[:, li:li+2] & proof.support_mask[:, ri:ri+2]).all(axis=1)
        if support.sum() >= 3 and evidence.independent_support(node.position[None], support[:, None]).item():
            links[a], links[b] = b, a
    return links


def _gap_geometry(net, a, b, scale):
    ca, cb = (net.curves[key[0]] for key in (a, b))
    if not _compatible(ca, cb):
        return None
    pa, pb = (curve.control_points[-1 if key[1] else 0] for curve, key in ((ca, a), (cb, b)))
    ta, tb = (curve.endpoint_tangent(key[1]) for curve, key in ((ca, a), (cb, b)))
    gap = np.linalg.norm(pb-pa)
    if not .65*scale <= gap <= _MAX_GAP*scale or -ta @ tb < _CONTINUATION:
        return None
    direction = (pb-pa)/gap
    facing = np.array([ta @ direction, -tb @ direction])
    if facing.min() < _GAP_ALIGNMENT:
        return None
    controls = np.asarray([pa, pa+gap/3.*ta, pb+gap/3.*tb, pb])
    arms = [(ca.evaluate(7)[1][-2 if a[1] else 1], ta), (cb.evaluate(7)[1][-2 if b[1] else 1], tb)]
    # Probe just inside each source arm, within one local sampling step.
    points = [p + _unit(inner-p)*min(.62*scale, np.linalg.norm(inner-p))
              for p, (inner, _) in zip((pa, pb), arms)]
    return controls, np.asarray(points), np.asarray([t for _, t in arms]), gap/scale + .9*(2.-facing.sum())


def _certify_gaps(net, pairs, evidence, scale):
    if not pairs:
        return []
    u = np.linspace(0., 1., 7)
    knots = clamped_uniform_knots(4, 3)
    b, d, _, _, _ = bspline_basis_matrices(4, u, degree=3, knots=knots)
    work = []
    for a, z in pairs:
        item = _gap_geometry(net, a, z, scale)
        if item is not None:
            controls, arms, directions, cost = item
            work.append((a, z, controls, np.vstack([b @ controls, arms]),
                         np.vstack([_unit(d @ controls), directions]), cost))
    if not work:
        return []
    points = np.concatenate([row[3] for row in work])
    proof = evidence.query(points, np.concatenate([row[4] for row in work]))
    rgb = proof.match_pixel.reshape(len(proof.support_mask), len(work), 9)
    distances = proof.reprojection_distance_px.reshape(rgb.shape)
    all_support = proof.support_mask.reshape(rgb.shape).all(axis=2)
    # Resolve the gap in the image, and check tighter contact in its interior.
    all_support &= (rgb[:, :, 0] != rgb[:, :, 6]) & (distances[:, :, 2:5].max(axis=2) <= 1.15)
    centers = points.reshape(-1, 9, 3)[:, 3]
    enough = all_support.sum(axis=0) >= 3
    if enough.any():
        enough[enough] = evidence.independent_support(centers[enough], all_support[:, enough])
    return [(a, z, controls, all_support[:, i], cost-.065*min(12, all_support[:, i].sum()))
            for i, (a, z, controls, _, _, cost) in enumerate(work) if enough[i]]


def _associate_gaps(net, samples, evidence, scale):
    ends = [node.incident[0] for node in net.nodes.values()
            if node.degree == 1 and node.incident[0][0] in samples]
    if len(ends) < 2:
        return [], 0
    points = [samples[cid].end(end)[0] for cid, end in ends]
    near = cKDTree(points).query_pairs(r=_MAX_GAP*scale, output_type="ndarray")
    pairs = [(ends[i], ends[j]) for i, j in near if ends[i][0] != ends[j][0]]
    supported = _certify_gaps(net, pairs, evidence, scale)
    ranked = defaultdict(list)
    for i, (a, z, _, _, cost) in enumerate(supported):
        ranked[a].append((cost, i))
        ranked[z].append((cost, i))
    selected = Counter()
    for choices in ranked.values():
        best, *rest = sorted(choices)
        if not rest or rest[0][0]-best[0] >= .20:
            selected[best[1]] += 1
    return [(a, z) for i, (a, z, *_rest) in enumerate(supported) if selected[i] == 2], len(supported)


def _tracks(curve_ids, links):
    """Walk the unambiguous open chains. Closed tracks keep their original representation."""
    pending = set(curve_ids)
    for first in sorted((cid, end) for cid in pending for end in (0, 1) if (cid, end) not in links):
        track = []
        current = first
        while current is not None and current[0] in pending:
            cid, end = current
            pending.remove(cid)
            track.append(current)
            current = links.get((cid, 1-end))
        if track:
            yield track


def _measure_lifted_offsets(points, tangents, proof, indices, evidence, scale):
    """Estimate transverse offsets from compact, independent 3D witness clusters."""
    output = points.copy()
    for start in range(0, len(points), 256):
        sl = slice(start, start+256)
        p, t, ids = points[sl], tangents[sl], indices[sl]
        mask = proof.support_mask[:, ids].T
        raw = evidence.lift_witness_pixels(proof.match_pixel[:, ids]).transpose(1, 0, 2)
        offsets = (np.where(mask[..., None], raw, p[:, None])-p[:, None])/scale
        offsets -= np.sum(offsets*t[:, None], axis=-1)[..., None]*t[:, None]
        distance = np.linalg.norm(offsets[:, :, None]-offsets[:, None], axis=-1)
        neighbors = (distance <= 1.2) & mask[:, :, None] & mask[:, None, :]
        size = neighbors.sum(axis=-1)
        cost = np.where(neighbors, distance, 0.).sum(axis=-1)/np.maximum(size, 1)
        center = np.argmax(size-.5*cost, axis=1)
        witnesses = neighbors[np.arange(len(p)), center]
        n = witnesses.sum(axis=1)
        delta = np.sum(offsets*witnesses[..., None], axis=1)/np.maximum(n[:, None], 1)
        # A bounded update retains the original local path even for biased depth.
        length = np.linalg.norm(delta, axis=1)
        result = p + (np.minimum(length, .75)*scale)[:, None]*_unit(delta)
        valid = (n >= 3) & (length <= 1.2)
        if valid.any():
            valid[valid] = evidence.independent_support(result[valid], witnesses[valid].T)
        output[sl][valid] = result[valid]
    return output


def _shape_proposal(source, p, t, measured, reference, weights, scale, *, pin_tangents=(False, False)):
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if np.any(np.diff(length) <= 1.e-9*scale):
        return None
    desired = measured.copy()
    desired[[0, -1]] = p[[0, -1]]
    fitted = fit_soft_scaffold(length/length[-1], desired, weights, reference, scale=scale)
    progress = np.r_[0., np.cumsum(np.linalg.norm(np.diff(fitted, axis=0), axis=1))]
    if not .94 <= progress[-1]/length[-1] <= 1.06:
        return None
    if np.max(np.linalg.norm(fitted-p, axis=1)) < .04*scale:
        return None
    u = progress/progress[-1]
    for n in sorted({min(k, len(p)) for k in (4, 5, 7, 10)}):
        controls, knots, degree, error = fit_clamped_bspline_to_polyline(fitted, n, reg_smooth=.0015)
        if error > .16*scale:
            continue
        if pin_tangents[0]:
            first = controls[1]-controls[0]
            controls[1] = controls[0] + t[0]*max(.02*scale, first @ t[0])
        if pin_tangents[1]:
            last = controls[-1]-controls[-2]
            controls[-2] = controls[-1] - t[-1]*max(.02*scale, last @ t[-1])
        b, d, _, _, _ = bspline_basis_matrices(n, u, degree=degree, knots=knots)
        xyz, direction = b @ controls, _unit(d @ controls)
        if np.linalg.norm(xyz-fitted, axis=1).max() > .16*scale:
            continue
        # Check sub-station coverage too, in the same monotonic correspondence.
        ub = .5*(u[:-1]+u[1:])
        mid = bspline_basis_matrices(n, ub, degree=degree, knots=knots)[0] @ controls
        move = np.linalg.norm(xyz-p, axis=1)
        bend = np.sum(t*direction, axis=1)
        if (move.max() > _MAX_EDIT*scale or move.max() < .04*scale or bend.min() < _MAX_ANGLE_CHANGE
                or np.linalg.norm(mid-.5*(p[:-1]+p[1:]), axis=1).max() > _MAX_EDIT*scale):
            continue
        curve = copy.deepcopy(source)
        curve.primitive_type = "CUBIC_BSPLINE_3D"
        curve.control_points, curve.knots, curve.degree = controls, knots, degree
        if curve.ribbon is not None:
            normals = curve.ribbon.control_normals
            grid = np.linspace(0., 1., len(normals))
            curve.ribbon.control_normals = _unit(np.stack([np.interp(np.linspace(0., 1., n), grid, c)
                                                           for c in normals.T], axis=1))
        return curve, xyz, direction, float(move.max()/scale)
    return None


def _accept_replacements(proposals, original_proof, evidence):
    if not proposals:
        return
    points = np.concatenate([row.points for row in proposals])
    proof = evidence.query(points, np.concatenate([row.tangents for row in proposals]))
    offset = 0
    for row in proposals:
        r = slice(offset, offset+len(row.points))
        offset += len(row.points)
        old = row.source_region
        matches = _pixel_neighbors(original_proof.match_pixel[:, old], proof.match_pixel[:, r], evidence.evaluator.w, 1.45)
        common = original_proof.support_mask[:, old] & proof.support_mask[:, r] & matches
        if (common.sum() < .83*original_proof.support_mask[:, old].sum()
                or not _supported_links(evidence, row.points, common)[:-1].all()):
            continue
        delta = original_proof.reprojection_distance_px[:, old][common] - proof.reprojection_distance_px[:, r][common]
        gain = float(delta.mean())
        if gain >= .025:
            yield row, gain, int(common.sum(axis=0).min())


def _install_curve(net, curve, carrier_ids):
    old = net.carriers.get(curve.carrier_id)
    if old is not None:
        old.member_curve_ids = [cid for cid in old.member_curve_ids if cid != curve.curve_id]
    curve.carrier_id = next(carrier_ids)
    net.carriers[curve.carrier_id] = GeometricCarrierSpec(
        curve.carrier_id, curve.primitive_type, curve.control_points[0].copy(),
        -curve.endpoint_tangent(0), member_curve_ids=[curve.curve_id])
    net.curves[curve.curve_id] = curve


def _install_partitions(net, source_id, accepted, curve_ids, node_ids, carrier_ids):
    """Splice only accepted intervals, retaining exact analytic geometry on every complement."""
    source = net.curves[source_id]
    accepted.sort(key=lambda x: x[0].source_interval)
    pieces = []
    previous = 0.
    for edit, gain, votes in accepted:
        lo, hi = edit.source_interval
        if previous < lo:
            pieces.append((previous, lo, _restrict_curve(source, previous, lo), None))
        pieces.append((lo, hi, edit.curve, (edit, gain, votes)))
        previous = hi
    if previous < 1.:
        pieces.append((previous, 1., _restrict_curve(source, previous, 1.), None))
    old_carrier = net.carriers.get(source.carrier_id)
    if old_carrier is not None:
        old_carrier.member_curve_ids = [cid for cid in old_carrier.member_curve_ids if cid != source_id]

    start = source.start_node_id
    receipts, intervals = [], []
    for i, (lo, hi, curve, edit) in enumerate(pieces):
        curve.curve_id = source_id if i == 0 else next(curve_ids)
        curve.start_node_id = start
        if lo > 0.:
            curve.control_points[0] = net.nodes[start].position.copy()
        if hi == 1.:
            curve.end_node_id = source.end_node_id
        else:
            curve.end_node_id = next(node_ids)
            net.nodes[curve.end_node_id] = JunctionNode(curve.end_node_id, curve.control_points[-1].copy(),
                                                       kind="SMOOTH_CONTINUATION")
        start = curve.end_node_id
        if edit is not None:
            _install_curve(net, curve, carrier_ids)
            proposal, gain, votes = edit
            receipts.append(_edit_receipt(proposal, gain, votes))
        else:
            net.curves[curve.curve_id] = curve
            if old_carrier is not None:
                old_carrier.member_curve_ids.append(curve.curve_id)
        intervals.append({"curve_id": curve.curve_id, "source_interval_u": [lo, hi], "replaced": edit is not None})
    endpoints = {0: (intervals[0]["curve_id"], 0), 1: (intervals[-1]["curve_id"], 1)}
    return receipts, intervals, endpoints


def _edit_receipt(proposal, gain, votes):
    return {"curve_id": proposal.curve.curve_id, "source_curve_id": proposal.source_id,
            "reference": proposal.reference, "track_sources": proposal.track_size,
            "source_interval_u": list(proposal.source_interval), "maximum_shift_scene_px": proposal.shift,
            "mean_training_rgb_error_improvement_camera_px": gain, "minimum_common_training_views": votes}


def refine_observation_tracks(net, evidence, scale, *, allow_partial=False, observation_only=False):
    """Modify only fully reverified intervals and repair observable short continuations."""
    samples = _samples(net, scale)
    stats = {"sampled_sources": len(samples), "fully_supported_sources": 0, "supported_shared_links": 0,
             "supported_gap_candidates": 0, "selected_gap_pairs": 0, "track_count": 0, "multi_source_tracks": 0,
             "reference_types": {}, "candidate_replacements": 0, "accepted_replacements": 0, "accepted_gaps": 0,
             "replacement_receipts": [], "gap_receipts": [], "eligible_partial_runs": 0,
             "source_partitions": []}
    if not samples:
        return stats
    points = np.concatenate([s.points for s in samples.values()])
    tangents = np.concatenate([s.tangents for s in samples.values()])
    proof = evidence.query(points, tangents)
    linked_samples = _supported_links(evidence, points, proof.support_mask)
    shared = _joint_sources(net, samples, proof, evidence)
    gaps, stats["supported_gap_candidates"] = _associate_gaps(net, samples, evidence, scale)
    stats["supported_shared_links"], stats["selected_gap_pairs"] = len(shared)//2, len(gaps)
    links = dict(shared)
    for a, b in gaps:
        links[a], links[b] = b, a

    full = {cid for cid, s in samples.items()
            if linked_samples[s.region][:-1].all()}
    links = {a: b for a, b in links.items() if a[0] in full and b[0] in full}
    partial = []
    if allow_partial:
        for cid, s in samples.items():
            if cid in full:
                continue
            for run in _runs(proof.supported[s.region], linked_samples[s.region]):
                if _long_enough(s.points[run], scale):
                    partial.append((cid, run))
    stats["eligible_partial_runs"] = len(partial)
    ids = np.concatenate([np.arange(s.region.start, s.region.stop) for cid, s in samples.items() if cid in full]
                         + [samples[cid].start+run for cid, run in partial] + [np.empty(0, dtype=int)])
    observed = points.copy()
    observed[ids] = _measure_lifted_offsets(points[ids], tangents[ids], proof, ids, evidence, scale)
    stats["fully_supported_sources"] = len(full)
    proposals, models = [], Counter()
    for path in _tracks(full, links):
        stats["track_count"] += 1
        stats["multi_source_tracks"] += len(path) > 1
        assembled = np.concatenate([samples[cid].points[::-1 if end else 1] for cid, end in path])
        keep = np.r_[True, np.linalg.norm(np.diff(assembled, axis=0), axis=1) > 1.e-7*scale]
        prior = estimate_track_reference(assembled[keep], scale, observation_only=observation_only)
        if prior is None:
            continue
        kind, coords = prior
        reference = coords[np.cumsum(keep)-1]
        models[kind] += 1
        offset = 0
        for cid, end in path:
            s = samples[cid]
            source = net.curves[cid]
            ref = reference[offset:offset+len(s.points)][::-1 if end else 1]
            offset += len(s.points)
            protected = tuple(allow_partial and key in net.nodes and net.nodes[key].degree > 1
                              for key in (source.start_node_id, source.end_node_id))
            fit = _shape_proposal(source, s.points, s.tangents, observed[s.region], ref,
                                  np.clip(proof.supporting_views[s.region]/5., .6, 2.), scale, pin_tangents=protected)
            if fit is not None:
                proposals.append(_Replacement(cid, kind, len(path), s.region, (0., 1.), *fit))
    for cid, run in partial:
        s = samples[cid]
        prior = estimate_track_reference(s.points[run], scale, observation_only=observation_only)
        if prior is None:
            continue
        kind, ref = prior
        models[kind] += 1
        a, b = run[[0, -1]]
        lo, hi = float(s.u[a]), float(s.u[b])
        region = slice(s.start+a, s.start+b+1)
        source = _restrict_curve(net.curves[cid], lo, hi)
        fit = _shape_proposal(source, s.points[run], s.tangents[run], observed[region], ref,
                              np.clip(proof.supporting_views[region]/5., .6, 2.), scale, pin_tangents=(True, True))
        if fit is not None:
            proposals.append(_Replacement(cid, kind, 1, region, (lo, hi), *fit))
    stats["reference_types"], stats["candidate_replacements"] = dict(models), len(proposals)

    carrier_ids = count(max(net.carriers, default=-1)+1)
    curve_ids = count(max(net.curves, default=-1)+1)
    node_ids = count(max(net.nodes, default=-1)+1)
    by_source = defaultdict(list)
    for proposal, gain, votes in _accept_replacements(proposals, proof, evidence):
        if proposal.source_interval == (0., 1.):
            _install_curve(net, proposal.curve, carrier_ids)
            stats["replacement_receipts"].append(_edit_receipt(proposal, gain, votes))
        else:
            by_source[proposal.source_id].append((proposal, gain, votes))
    mapped_endpoints = {}
    for cid, edits in by_source.items():
        receipts, intervals, ends = _install_partitions(net, cid, edits, curve_ids, node_ids, carrier_ids)
        stats["replacement_receipts"].extend(receipts)
        stats["source_partitions"].append({"source_curve_id": cid, "pieces": intervals})
        mapped_endpoints.update({(cid, end): pair for end, pair in ends.items()})

    mapped_gaps = [(mapped_endpoints.get(a, a), mapped_endpoints.get(b, b)) for a, b in gaps]
    for a, b, controls, witnesses, _ in _certify_gaps(net, mapped_gaps, evidence, scale):
        first, second = (net.curves[k[0]] for k in (a, b))
        bridge = copy.deepcopy(first)
        bridge.curve_id, bridge.carrier_id = next(curve_ids), -1
        bridge.primitive_type, bridge.degree = "CUBIC_BSPLINE_3D", 3
        bridge.control_points, bridge.knots = controls, clamped_uniform_knots(4, 3)
        bridge.start_node_id = first.end_node_id if a[1] else first.start_node_id
        bridge.end_node_id = second.end_node_id if b[1] else second.start_node_id
        bridge.supporting_views = [v.view_name for v, present in zip(evidence.evaluator.views, witnesses) if present]
        bridge.source_parent_ids = sorted(set(first.source_parent_ids) | set(second.source_parent_ids))
        if bridge.ribbon is not None:
            n1 = first.ribbon.control_normals[-1 if a[1] else 0]
            n2 = second.ribbon.control_normals[-1 if b[1] else 0] if second.ribbon is not None else n1
            bridge.ribbon.control_normals = _unit(np.linspace(n1, n2, 4))
            bridge.ribbon.coaxial_family_id = -1
        _install_curve(net, bridge, carrier_ids)
        for key in (bridge.start_node_id, bridge.end_node_id):
            net.nodes[key].kind = "SMOOTH_CONTINUATION"
        stats["gap_receipts"].append({"curve_id": bridge.curve_id, "source_endpoints": [list(a), list(b)],
            "endpoint_node_ids": [bridge.start_node_id, bridge.end_node_id],
            "length_scene_px": bridge.arc_length()/scale, "common_training_views": bridge.supporting_views})
    net.rebuild_node_incidence()
    stats["accepted_replacements"] = len(stats["replacement_receipts"])
    stats["accepted_gaps"] = len(stats["gap_receipts"])
    return stats
