"""Trace the certified oriented field without proposing global shape primitives."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

from .image_space_line_layer import _backbone_shape
from .multiview_detail_field import MultiviewDetailField, unit
from .oriented_detail_tracer import _walk
from .schema import (COLE_GRADES, CurveNetwork3D, GeometricCarrierSpec, JunctionNode,
                     ParametricCurvePrimitive, RibbonGeometry, fit_clamped_bspline_to_polyline)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def transverse_keep(field, x, i, j):
    """Greedy transverse NMS on pairs in median pixel units. Keep equal peaks."""
    t, n = field.edge_tangent_xyz, field.surface_normal_xyz
    score = field.support_ratio * field.geom_conf
    swap = score[j] > score[i]
    i, j = np.where(swap, j, i), np.where(swap, i, j)
    ok = (score[i] > score[j]) & ~(field.is_junction[i] | field.is_junction[j])
    ok &= (abs(dot(t[i], t[j])) >= np.cos(np.deg2rad(26))) & (dot(n[i], n[j]) >= .8)
    i, j = i[ok], j[ok]
    delta = x[j]-x[i]
    binormal = unit(np.cross(n, t))
    across = abs(dot(delta, binormal[i]))
    reverse = abs(dot(delta, binormal[j]))
    ok = (dot(delta, delta) <= 4.) & (abs(dot(delta, n[i])) <= 1.2)
    ok &= (abs(dot(delta, t[i])) <= 1.) & (across >= .35) & (across <= 1.85)
    # Both frames must see a side flank, not successive samples on a bend.
    ok &= (reverse >= .35) & (reverse <= 1.85) & (abs(dot(delta, t[j])) <= 1.)
    ok &= abs(dot(delta, n[j])) <= 1.2
    i, j = i[ok], j[ok]
    keep = np.ones(len(x), bool)
    for a, b in np.column_stack((i, j))[np.argsort(-score[i], kind="stable")].tolist():
        if keep[a]:
            keep[b] = False
    return keep


def trace_chains(field):
    x = field.position_xyz / field.p_med
    t, n, junction = field.edge_tangent_xyz, field.surface_normal_xyz, field.is_junction
    tree = cKDTree(x)
    i, j = tree.query_pairs(2.6, output_type="ndarray").T
    keep = transverse_keep(field, x, i, j)
    valid = keep[i] & keep[j]
    i, j = i[valid], j[valid]
    step = unit(x[j]-x[i])
    a, b = dot(t[i], step), dot(t[j], -step)
    align = abs(dot(t[i], t[j]))
    sheet = dot(n[i], n[j]) >= np.where(np.minimum(field.contour[i], field.contour[j]) > .5, .2, .6)
    compatible = (align >= np.cos(np.deg2rad(32))) & sheet & ~(junction[i] | junction[j])
    compatible &= np.minimum(abs(a), abs(b)) >= np.cos(np.deg2rad(34))
    if junction.any():
        # Do not skip a crossing simply because its tensor has no unique axis.
        ids = np.flatnonzero(compatible)
        mid = .5*(x[i[ids]]+x[j[ids]])
        dist = cKDTree(x[junction]).query(mid, distance_upper_bound=.72)[0]
        compatible[ids[dist <= .72]] = False
    # A half-edge can be used only once. Prefer short, centered continuations.
    cost = np.linalg.norm(x[j]-x[i], axis=1) + 3*(2-abs(a)-abs(b)) + 2*(1-align)
    order = np.flatnonzero(compatible)
    order = order[np.argsort(cost[order], kind="stable")]
    ends = np.stack((2*i+(a > 0), 2*j+(b > 0)), 1)[order]
    links = [-1]*(2*len(x))
    for left, right in ends.tolist():
        if links[left] == links[right] == -1:
            links[left], links[right] = right//2, left//2
    paths = []
    for path in _walk(np.asarray(links).reshape(-1, 2)):
        steps = unit(np.diff(x[path], axis=0))
        sharp = np.flatnonzero(dot(steps[1:], steps[:-1]) < np.cos(np.deg2rad(42)))+1
        cuts = [0, *sharp, len(path)-1]
        paths.extend(path[a:b+1] for a, b in zip(cuts, cuts[1:]) if b-a >= 2)
    if not paths:
        return
    # Contacts terminate on an observed vertex, never on an extrapolated
    # intersection. Only a terminal arm uses its own tangent at a crossing.
    used = junction.copy()
    used[np.concatenate(paths)] = True
    contacts = set()
    ends = [path[e] for path in paths for e in (0, -1)]
    near = tree.query_ball_point(x[ends], 2.)
    for k, path in enumerate(paths):
        if path[0] == path[-1]:
            continue
        for e, f in ((0, 1), (-1, -2)):
            i = path[e]
            candidates = [j for j in near[2*k+int(e == -1)] if used[j] and j not in path
                          and (junction[j] or abs(t[i] @ t[j]) < .74) and n[i] @ n[j] > .55]
            if not candidates:
                continue
            d = x[candidates]-x[i]
            cost = np.linalg.norm(d, axis=1)
            aligned = unit(d) @ unit(x[i]-x[path[f]]) >= np.cos(np.deg2rad(34))
            if aligned.any():
                j = candidates[np.argmin(np.where(aligned, cost, np.inf))]
                contacts.add(j)
                path.insert(0 if e == 0 else len(path), j)
    for path in paths:
        cuts = [0, *[k for k, i in enumerate(path[1:-1], 1) if i in contacts], len(path)-1]
        for a, b in zip(cuts, cuts[1:]):
            if b-a >= 3:
                yield np.array(path[a:b+1])


def fit_span(x, weights):
    """Work in pixel units and check the fitted spline against the original polyline."""
    d = np.diff(x, axis=0)
    s = np.r_[0., np.cumsum(np.linalg.norm(d, axis=1))]
    if s[-1] < 4. or np.any(np.diff(s) <= 0):
        return
    steps = unit(d)
    straight = np.clip((dot(steps[1:], steps[:-1])-.74)/.26, 0., 1.)
    target = (weights[:-2, None]*x[:-2]+weights[2:, None]*x[2:])/(weights[:-2]+weights[2:])[:, None]
    delta = (target-x[1:-1])*straight[:, None]*(.52-.25*weights[1:-1, None])
    fair = x.copy()
    fair[1:-1] += delta / np.maximum(1., np.linalg.norm(delta, axis=1, keepdims=True)/.32)
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(fair, axis=0), axis=1))]
    grid = np.unique(np.r_[s, np.linspace(0, s[-1], int(5*s[-1])+2)])
    reference = np.column_stack([np.interp(grid, s, v) for v in x.T])
    u = np.interp(grid, s, length)/length[-1]
    for spacing in (4.25, 3.5, 2.5):
        count = max(4, int(np.ceil(s[-1]/spacing))+2)
        ctrl, knots, degree, _ = fit_clamped_bspline_to_polyline(fair, count, reg_smooth=.015)
        if degree != 3:
            continue
        err = np.linalg.norm(BSpline(knots, ctrl, degree)(u)-reference, axis=1).max()
        if err <= .65:
            return ctrl, knots, float(err)


def merge_smooth_chains(field, paths):
    """Refit only unambiguous two-arm contacts, retaining every measured sample."""
    if len(paths) < 2:
        return paths
    x = field.position_xyz.astype(float)/field.p_med
    ends = np.array([path[[0, -1]] for path in paths]).ravel()
    near = cKDTree(x[ends]).query_ball_point(x[ends], 1.6)
    protected = field.is_junction[ends].copy()
    if field.is_junction.any():
        protected |= cKDTree(x[field.is_junction]).query(x[ends])[0] <= .8
    weights = field.support_ratio*(.5+.5*field.geom_conf)
    active = dict(enumerate(paths))
    owner = np.repeat(np.arange(len(paths)), 2)
    tips = {i: [2*i, 2*i+1] for i in active}
    smooth = np.cos(np.deg2rad(28))
    for a, neighbors in enumerate(near):
        if len(neighbors) != 2 or protected[a]:
            continue
        b = max(neighbors)
        left, right = owner[a], owner[b]
        if left == right or len(near[b]) != 2 or protected[b]:
            continue
        u, v = active[left], active[right]
        if tips[left][0] == a:
            u = u[::-1]
        if tips[right][1] == b:
            v = v[::-1]
        i, j = u[-1], v[0]
        if field.surface_normal_xyz[i] @ field.surface_normal_xyz[j] < .8:
            continue
        t1, t2 = unit(x[i]-x[u[-2]]), unit(x[v[1]]-x[j])
        if t1 @ t2 < smooth:
            continue
        if i != j:
            step = unit(x[j]-x[i])
            if min(step @ t1, step @ t2) < smooth:
                continue
        joined = np.r_[u, v[int(i == j):]]
        if fit_span(x[joined]-x[joined[0]], weights[joined]) is None:
            continue
        active[left] = joined
        del active[right]
        tips[left] = [sum(tips[left])-a, sum(tips.pop(right))-b]
        owner[tips[left]] = left
    return list(active.values())


def parallel_keep(net, p):
    """Require a single longer stroke on the same sheet to cover 65% of a span."""
    shapes = {k: _backbone_shape(c, p) for k, c in net.curves.items()}
    order = sorted(shapes, key=lambda k: (-shapes[k].length, -net.curves[k].confidence, k))
    points = np.stack([shapes[k].points for k in order])/p
    size = points.shape[1]
    tangents = np.concatenate([shapes[k].tangents for k in order])
    normals = unit(np.stack([net.curves[k].ribbon.control_normals.mean(0) for k in order]))
    tree = cKDTree(points.reshape(-1, 3))
    keep = np.zeros(len(order), bool)
    for i, k in enumerate(order):
        near = tree.query_ball_point(points[i], 2.4)
        dst = np.concatenate(near)
        hit = keep[dst//size]
        if hit.any():
            src = np.repeat(np.arange(size), list(map(len, near)))[hit]
            dst = dst[hit]
            other = dst//size
            aligned = abs(dot(shapes[k].tangents[src], tangents[dst])) >= np.cos(np.deg2rad(24))
            aligned &= (normals[other] @ normals[i]) >= .8
            aligned &= abs((points[other, dst%size]-points[i, src]) @ normals[i]) <= 1.2
            covered = np.unique((other*size+src)[aligned])//size
            if covered.size and np.unique(covered, return_counts=True)[1].max() >= .65*size:
                continue
        keep[i] = True
    return {k for k, retained in zip(order, keep) if retained}


def build_spline_backbone(field: MultiviewDetailField, scene_name="", *, spline_only=True):
    if not spline_only:
        raise ValueError("Observed detail requires spline-only fitting")
    p = field.p_med
    net = CurveNetwork3D(scene_name, metadata=dict(h12_field_mode=True, median_pixel_scale=p,
                         training_camera_hash=field.training_camera_hash, eval_camera_count=0))
    traced = list(trace_chains(field))
    pending = merge_smooth_chains(field, traced)
    net.metadata.update(traced_count=len(traced), smooth_merges=len(traced)-len(pending))
    endpoints = np.bincount([i for path in pending for i in (path[0], path[-1])],
                            minlength=len(field.position_xyz))
    while pending:
        ids = pending.pop()
        x = field.position_xyz[ids].astype(float)/p
        weights = field.support_ratio[ids]*(.5+.5*field.geom_conf[ids])
        # Isolated short fragments inform the prior but make poor static strokes.
        # View-dependent contours need longer runs than surface markings.
        if max(endpoints[ids[0]], endpoints[ids[-1]]) < 2:
            minimum = 8.5 if field.contour[ids].mean() >= .45 else 6.5
            if np.linalg.norm(np.diff(x, axis=0), axis=1).sum() < minimum:
                continue
        fit = fit_span(x-x[0], weights)
        if fit is None:
            if len(ids) >= 9:
                mid = len(ids)//2
                pending.extend((ids[:mid+1], ids[mid:]))
            continue
        ctrl, knots, error = fit
        ctrl += x[0]
        normals = field.surface_normal_xyz[ids[cKDTree(x).query(ctrl)[1]]]
        ratio = float(field.support_ratio[ids].mean())
        independent = float(field.independent_view_count[ids].mean())
        crease, valley, groove, albedo, rim = [float(a[ids].mean()) for a in
            (field.crease, field.valley, field.groove, field.albedo, field.contour)]
        if rim >= .45:
            grade, category, edge = 0, "OCCLUDING_CONTOUR", "SILHOUETTE_CONTOUR"
        elif max(crease, groove) >= .16 and max(crease, groove) >= valley:
            grade, category, edge = 1, "SHARP_CREASE", "DIHEDRAL_CREASE"
        elif valley >= .12:
            grade, category, edge = 2, "RIDGE_VALLEY_SUGGESTIVE", "SURFACE_STRIPE"
        else:
            grade, category, edge = 3, "MATERIAL_ALBEDO_EDGE", "SURFACE_STRIPE"
        ribbon = RibbonGeometry(edge, normals, cole_category=category, cole_grade=COLE_GRADES[grade],
                                cole_salience=.5+.48*ratio, photometric_stationarity=ratio,
                                dihedral_deg=90.*crease, planar_dihedral_deg=90.*crease,
                                albedo_contrast=albedo, front_blank_contradiction_ratio=1.-ratio)
        start, end = int(ids[0]), int(ids[-1])
        for node in (start, end):
            net.nodes.setdefault(node, JunctionNode(node, field.position_xyz[node].astype(float)))
        k = len(net.curves)
        meta = dict(h12_persistent_detail=grade >= 2 and ratio >= .62 and independent >= 4,
                    dark_rgb=field.dark_rgb[ids].mean(0).tolist(), independent_views=independent,
                    max_disp_p=error, max_step_p=float(np.linalg.norm(np.diff(x, axis=0), axis=1).max()))
        net.curves[k] = ParametricCurvePrimitive(k, "CUBIC_BSPLINE_3D", ctrl*p, knots, 3, start, end, k,
                           pixel_scale=p, role="H12_OBSERVED", confidence=ratio, ribbon=ribbon, metadata=meta)
        net.carriers[k] = GeometricCarrierSpec(k, "CUBIC_BSPLINE_3D", ctrl[0]*p, normals[0],
                                               is_closed_loop=start == end, member_curve_ids=[k])
    if net.curves:
        keep = parallel_keep(net, p)
        net.metadata["parallel_pruned"] = len(net.curves)-len(keep)
        net.curves = {k: c for k, c in net.curves.items() if k in keep}
        net.carriers = {k: c for k, c in net.carriers.items() if k in keep}
    net.rebuild_node_incidence()
    net.nodes = {k: node for k, node in net.nodes.items() if node.degree}
    for node in net.nodes.values():
        node.kind = {1: "ENDPOINT", 2: "CORNER", 3: "JUNCTION_T", 4: "JUNCTION_X"}.get(node.degree, "JUNCTION_MULTI")
        if node.degree == 2 and node.incident[0][0] == node.incident[1][0]:
            node.kind = "SMOOTH_CONTINUATION"
    return net
