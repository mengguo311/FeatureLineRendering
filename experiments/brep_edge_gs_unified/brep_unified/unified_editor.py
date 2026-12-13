"""Object-space deformation of surface-owned Gaussian rows, including split children."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

from .schema_and_io import PLANE, PATCH, RESIDUAL, SHELL, STEM, cloud_rows
from .edge_roles import project
from .unified_clamping import (
    enforce_additional_constraints,
    row_kappa,
    unit,
    dot,
    cross2,
    boundary,
    camber,
    nearest_segments,
    refresh,
    spread,
    congruence_scales_rotation,
    shell_basis,
    shell_rings,
    reconstruct,
    audit,
)


@dataclass
class Edit:
    cloud: object
    bundle: object
    graph: object
    traces: dict
    elapsed_ms: float
    changed_rows: int
    fork_gap: float = 0.0
    removed_rows: int = 0
    rim_violations: int = 0
    rim_constraint: tuple = ()


def _rotation(cloud, idx):
    return Rotation.from_quat(cloud.quats_wxyz[idx][:, [1, 2, 3, 0]]).as_matrix()


def _set_factor(cloud, idx, factor):
    axes, widths, _ = np.linalg.svd(factor)
    axes[:, :, -1] *= np.sign(np.linalg.det(axes))[:, None]
    cloud.scales[idx] = np.maximum(widths, 1e-12)
    cloud.quats_wxyz[idx] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]


def clamp_rows(cloud, idx, normal, cap):
    if not len(idx):
        return
    widths, axes = congruence_scales_rotation(
        cloud.scales[idx], _rotation(cloud, idx), normal, np.maximum(cap * 0.99999, 1e-12)
    )
    cloud.scales[idx] = widths
    cloud.quats_wxyz[idx] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    refresh(cloud, idx)


def _start(cloud, graph, bundle):
    c = replace(cloud, **{k: v.copy() for k, v in vars(cloud).items()})
    a = bundle.anchors
    a = replace(
        a,
        **{
            k: getattr(a, k).copy()
            for k in ("d_perp", "inward_normal_3d", "edge_tangent_3d", "surface_normal_3d")
        }
    )
    g = replace(
        graph,
        entities=list(graph.entities),
        shared_creases=list(graph.shared_creases),
        curves=list(graph.curves),
    )
    cuts = tuple(
        (ids, normals.copy(), caps.copy()) for ids, normals, caps in bundle.additional_constraints
    )
    return Edit(c, replace(bundle, anchors=a, additional_constraints=cuts), g, {}, 0.0, 0)


def _transport(edit, rows, mapping, eps, jac=None, points=None, batch_map=None):
    a, c = edit.bundle.anchors, edit.cloud
    for r in np.array_split(rows, max(1, int(np.ceil(len(rows) / (4096 if batch_map else 1024))))):
        if not len(r):
            continue
        idx = a.indices[r]
        x = c.means[idx].astype(float)
        foot = x - a.d_perp[r, None] * a.inward_normal_3d[r]
        if batch_map is not None:
            stencil = eps * np.eye(3)
            samples = np.concatenate([x, foot, *(x + h for h in stencil), *(x - h for h in stencil)])
            y, mapped_foot, *probes = np.split(batch_map(samples), 8)
            j = np.stack([(p - m) / (2 * eps) for p, m in zip(probes[:3], probes[3:])], axis=2)
        else:
            j = (
                np.stack(
                    [(mapping(x + h) - mapping(x - h)) / (2 * eps) for h in eps * np.eye(3)], axis=2
                )
                if jac is None
                else np.broadcast_to(jac, (len(r), 3, 3))
            )
            y = mapping(x) if points is None else points[r]
            mapped_foot = mapping(foot)
        for cut_ids, normals, caps in edit.bundle.additional_constraints:
            _, local, cut = np.intersect1d(idx, cut_ids, return_indices=True)
            if len(local):
                dual = np.linalg.solve(j[local].transpose(0, 2, 1), normals[cut, :, None])[:, :, 0]
                caps[cut] /= np.linalg.norm(dual, axis=1)
                normals[cut] = unit(dual)
        tangent = unit((j @ a.edge_tangent_3d[r, :, None])[:, :, 0])
        across = (j @ a.inward_normal_3d[r, :, None])[:, :, 0]
        inward = unit(across - dot(across, tangent)[:, None] * tangent)
        # Transport the rest-chart foot as well as the center (finite distance,
        # not the infinitesimal stretch of the center's Jacobian).
        dist = dot(y - mapped_foot, inward)
        a.d_perp[r] = np.sign(a.d_perp[r]) * abs(dist)
        a.edge_tangent_3d[r], a.inward_normal_3d[r] = tangent, inward
        a.surface_normal_3d[r] = np.cross(tangent, inward)
        c.means[idx] = y
        _set_factor(c, idx, j @ (_rotation(c, idx) * c.scales[idx, None, :]))
        refresh(c, idx)
        valid = (a.curve_anchored_mask if a.curve_anchored_mask is not None else ~a.exterior_residual)[
            r
        ]
        clamp_rows(c, idx[valid], inward[valid], row_kappa(edit.bundle, r[valid]) * a.d_perp[r[valid]])
    edit.changed_rows += len(rows)


def _reclamp_boundary(edit, e, rows, mapping, graph, batch_map=None):
    """Measure center-to-curve clearance on deformed boundary segments.
    Retain the segment ownership recorded by the rest chart, including creases
    embedded inside an outer loop. Sample nonlinear images of each segment.
    """
    a = edit.bundle.anchors
    verified = a.curve_anchored_mask if a.curve_anchored_mask is not None else ~a.exterior_residual
    rows = rows[verified[rows]]
    if not len(rows):
        return
    keys = np.c_[a.crease_id[rows], a.edge_idx[rows]]
    groups, owner = np.unique(keys, axis=0, return_inverse=True)
    seams = {s.crease_id: s.polyline_3d for s in graph.shared_creases}
    if e.archetype in (PLANE, PATCH):
        uv = boundary(e)
        loop = e.local_origin + np.c_[uv, camber(e, uv)[0]] @ e.local_axes
    rings = shell_rings(e) if e.archetype == SHELL else {}
    lines = []
    for crease, segment in groups:
        if crease >= 0:
            line = seams[crease][segment : segment + 2]
        elif e.archetype == SHELL:
            ring = rings[segment]
            line = np.vstack([ring, ring[:1]])
        else:
            line = loop[[segment, (segment + 1) % len(loop)]]
        if len(line) == 2:
            line = np.linspace(line[0], line[1], 33)
        lines.append(line)
    # Group equal-length curves so each row projects only onto its own
    # segments. This also batches the deformation of all boundary samples.
    lengths = np.array([len(line) for line in lines])
    for length in np.unique(lengths):
        which = np.flatnonzero(lengths == length)
        points = np.vstack([lines[k] for k in which]).astype(float)
        mapper = batch_map or mapping
        curve = np.concatenate(
            [
                mapper(part)
                for part in np.array_split(
                    points, max(1, int(np.ceil(len(points) / (16384 if batch_map else 512))))
                )
            ]
        )
        starts = curve.reshape(-1, length, 3)[:, :-1]
        vec = np.diff(curve.reshape(-1, length, 3), axis=1)
        length2 = np.maximum((vec * vec).sum(2), 1e-20)
        selected = np.flatnonzero(np.isin(owner, which))
        for block in np.array_split(selected, max(1, int(np.ceil(len(selected) * length / 131072)))):
            r = rows[block]
            k = np.searchsorted(which, owner[block])
            directions = vec[k]
            dr = edit.cloud.means[a.indices[r], None] - starts[k]
            t = (np.einsum("nki,nki->nk", dr, directions) / length2[k]).clip(0, 1)
            offsets = dr - t[:, :, None] * directions
            j = np.einsum("nki,nki->nk", offsets, offsets).argmin(1)
            idx = np.arange(len(j)), j
            offset, tangent3 = offsets[idx], directions[idx]
            n = a.surface_normal_3d[r]
            tangent = unit(tangent3 - dot(tangent3, n)[:, None] * n)
            inward = unit(np.cross(n, tangent))
            sign = np.where(dot(inward, a.inward_normal_3d[r]) < 0, -1.0, 1.0)
            a.edge_tangent_3d[r] = tangent * sign[:, None]
            a.inward_normal_3d[r] = inward * sign[:, None]
            a.d_perp[r] = abs(dot(offset, inward))
    clamp_rows(
        edit.cloud, a.indices[rows], a.inward_normal_3d[rows], row_kappa(edit.bundle, rows) * a.d_perp[rows]
    )


def _extent(e):
    return max(np.ptp(np.vstack(e.boundary_loops_3d), axis=0).max(), 1e-6)


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _surface_map(e, starts, ends, delta, width):
    def target(x):
        j, t, d = nearest_segments(x, starts, ends)
        foot = starts[j] + t[:, None] * (ends - starts)[j]
        return delta(foot), d

    if e.archetype not in (PLANE, PATCH):

        def field(x):
            value, d = target(x)
            return x + (1 - _smooth(d / width))[:, None] * value

        return field
    axes = e.local_axes.astype(float)
    loop = boundary(e)
    z, _ = camber(e, loop)
    world = e.local_origin + np.c_[loop, z] @ axes
    value, d = target(world)
    disp = (1 - _smooth(d / width))[:, None] * value
    step = width * 1e-4

    def surface(uv):
        if e.archetype == PLANE:
            rays = loop[None] - uv[:, None]
            following = np.roll(rays, -1, axis=1)
            length = np.linalg.norm(rays, axis=2).clip(1e-14)
            half = np.tan(0.5 * np.arctan2(cross2(rays, following), dot(rays, following)))
            weights = (half + np.roll(half, 1, axis=1)) / length
            total = weights.sum(1)
            valid = (abs(total) > 1e-9) & (np.max(abs(weights), axis=1) < 10 * abs(total))
            # Regular exterior extension where signed MVC becomes ill-conditioned.
            weights[~valid] = length[~valid] ** -2
            weights /= weights.sum(1, keepdims=True)
            shift = weights @ disp
        else:
            direction = unit(uv)
            # Intersect the radial ray with the sampled periodic contour.
            vec = np.roll(loop, -1, axis=0) - loop
            den = cross2(direction[:, None], vec)
            den = np.where(abs(den) > 1e-14, den, np.inf)
            radius = cross2(loop, vec) / den
            frac = cross2(loop, direction[:, None]) / den
            radii = np.where((frac >= 0) & (frac <= 1), radius, 0)
            j = radii.argmax(1)
            i = np.arange(len(uv))
            t = frac[i, j, None].clip(0, 1)
            rho = np.linalg.norm(uv, axis=1) / np.maximum(radii[i, j], 1e-10)
            shift = _smooth(rho)[:, None] * ((1 - t) * disp[j] + t * disp[(j + 1) % len(disp)])
        height, _ = camber(e, uv)
        return e.local_origin + np.c_[uv, height] @ axes + shift

    def mapping(x):
        q = (x - e.local_origin) @ axes.T
        uv = q[:, :2]
        center = surface(uv)
        du, dv = [surface(uv + h) - surface(uv - h) for h in np.eye(2) * step]
        normal = unit(np.cross(du, dv)) * np.sign(np.linalg.det(axes))
        height, grad = camber(e, uv)
        rest = unit(np.c_[-grad, np.ones(len(x))] @ axes)
        # Rotate the through-thickness component with the bent sheet.
        cross = np.cross(rest, normal)
        rotated = (
            axes[2]
            + np.cross(cross, axes[2])
            + np.cross(cross, np.cross(cross, axes[2]))
            / np.maximum(1 + dot(rest, normal)[:, None], 1e-10)
        )
        y = center + (q[:, 2] - height)[:, None] * rotated
        val, d = target(x)
        # Creases can lie inside the outer trim and off the fitted surface.
        # A compact interpolatory correction enforces the prescribed trace.
        return y + (1 - _smooth(d / width))[:, None] * (x + val - y)

    return mapping


def _update_entity(edit, e, mapping, **changes):
    loops = [mapping(p.astype(float)) for p in e.boundary_loops_3d]
    if e.periodic_ctrl_2d is not None:
        uv = e.periodic_ctrl_2d
        ctrl = mapping(e.local_origin + np.c_[uv, camber(e, uv)[0]] @ e.local_axes)
        changes["periodic_ctrl_3d"] = ctrl
        changes["periodic_ctrl_2d"] = ((ctrl - e.local_origin) @ e.local_axes.T)[:, :2]
    i = next(i for i, v in enumerate(edit.graph.entities) if v.entity_id == e.entity_id)
    edit.graph.entities[i] = replace(e, boundary_loops_3d=loops, **changes)


def _update_curves(edit, graph, maps, selected_edges=()):
    """Push physical boundary polylines through their owning surface map."""
    owners = {}
    for e in graph.entities:
        if e.entity_id in maps:
            for cid in e.boundary_curve_ids:
                owners.setdefault(cid, e.entity_id)
    for edge in selected_edges:
        for cid in edge.curve_ids:
            owners[cid] = edge.entity_a
    by_owner = {}
    for i, curve in enumerate(graph.curves):
        owner = owners.get(curve.curve_id)
        if owner is not None:
            by_owner.setdefault(owner, []).append(i)
    for entity, mapper in maps.items():
        indices = by_owner.get(entity, [])
        if not indices:
            continue
        paths = [graph.curves[i].points_3d for i in indices]
        flat = np.vstack(paths).astype(float)
        mapped = np.concatenate(
            [mapper(chunk) for chunk in np.array_split(flat, max(1, int(np.ceil(len(flat) / 2048))))]
        )
        for i, p in zip(indices, np.split(mapped, np.cumsum([len(p) for p in paths])[:-1])):
            edit.graph.curves[i] = replace(
                graph.curves[i], points_3d=p, tangents_3d=unit(np.gradient(p, axis=0))
            )


def _crease_edit(cloud, graph, bundle, crease_id, delta_fn, coupled, touch_tolerance):
    start = perf_counter()
    edit = _start(cloud, graph, bundle)
    ids = set(np.atleast_1d(crease_id))
    edges = [s for s in graph.shared_creases if s.crease_id in ids]
    if len(edges) != len(ids) or not edges:
        raise ValueError("Unknown or empty crease selection")
    starts = np.vstack([s.polyline_3d[:-1] for s in edges])
    ends = np.vstack([s.polyline_3d[1:] for s in edges])
    endpoints = np.vstack([s.polyline_3d[[0, -1]] for s in edges])
    incident = {s.entity_a for s in edges}
    if coupled:
        incident.update(s.entity_b for s in edges)
    rigid = np.broadcast_to(delta_fn(np.vstack([starts, ends])), (2 * len(starts), 3)).mean(0)
    constant = np.allclose(
        delta_fn(np.vstack([starts, ends, (starts + ends) / 2])), rigid, atol=1e-12, rtol=0
    )
    maps = {}
    for e in graph.entities:
        if not e.boundary_loops_3d:
            continue
        width = _extent(e)
        if e.entity_id not in incident:
            tol = 0.005 * width if touch_tolerance is None else touch_tolerance
            if (
                not coupled
                or min(
                    np.linalg.norm(p[:, None] - endpoints, axis=2).min() for p in e.boundary_loops_3d
                )
                > tol
            ):
                continue
        mapping = (
            _surface_map(e, starts, ends, delta_fn, 0.42 * width)
            if coupled or not constant
            else lambda x: x + rigid
        )
        maps[e.entity_id] = mapping
        r = np.flatnonzero(bundle.anchors.entity_id == e.entity_id)
        if not coupled and constant:
            edit.cloud.means[bundle.anchors.indices[r]] += rigid
            edit.changed_rows += len(r)
        else:
            batch_map = None
            if coupled and len(r) >= 256 and e.archetype in (PLANE, PATCH):
                import torch

                if torch.cuda.is_available():
                    from ._crease_cuda import surface_batch

                    batch_map = surface_batch(e, starts, ends, delta_fn, 0.42 * width)
            _transport(edit, r, mapping, width * 1e-5, batch_map=batch_map)
            _reclamp_boundary(edit, e, r, mapping, graph, batch_map)
            maps[e.entity_id] = batch_map or mapping
        _update_entity(edit, e, mapping)
    _update_curves(edit, graph, maps, edges)
    for i, s in enumerate(graph.shared_creases):
        if s.crease_id in ids:
            p = s.polyline_3d.astype(float)
            a, b = [maps.get(k, lambda x: x)(p) for k in (s.entity_a, s.entity_b)]
            edit.traces[s.crease_id] = (p, a, b)
            edit.graph.shared_creases[i] = replace(
                s,
                polyline_3d=a,
                tangents_3d=unit(np.gradient(a, axis=0)),
                length_world=float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum()),
            )
    enforce_additional_constraints(edit.cloud, edit.bundle)
    edit.elapsed_ms = 1000 * (perf_counter() - start)
    return edit


def deform_shared_crease(cloud, graph, bundle, crease_id, delta_fn, touch_tolerance=None):
    return _crease_edit(cloud, graph, bundle, crease_id, delta_fn, True, touch_tolerance)


def deform_uncoupled_rigid_baseline(cloud, graph, bundle, crease_id, delta_fn):
    return _crease_edit(cloud, graph, bundle, crease_id, delta_fn, False, None)


def deform_revolution_shell(
    cloud,
    graph,
    bundle,
    entity_id,
    radius_scale=1.0,
    axial_stretch=1.0,
    tilt_deg=0.0,
    tilt_axis=(1, 0, 0),
):
    start = perf_counter()
    e = next(e for e in graph.entities if e.entity_id == entity_id)
    if e.archetype != SHELL or min(radius_scale, axial_stretch) <= 0 or np.linalg.norm(tilt_axis) == 0:
        raise ValueError("Expected a shell and nondegenerate scales and axis")
    edit = _start(cloud, graph, bundle)
    axis, _, _ = shell_basis(e)
    rot = Rotation.from_rotvec(np.deg2rad(tilt_deg) * unit(np.array(tilt_axis))).as_matrix()
    jac = rot @ (radius_scale * np.eye(3) + (axial_stretch - radius_scale) * np.outer(axis, axis))

    def mapping(x):
        return e.axis_origin + (x - e.axis_origin) @ jac.T

    a = bundle.anchors
    rows = np.flatnonzero(a.entity_id == entity_id)
    sub = replace(a, intrinsic=a.intrinsic[rows])
    points = np.empty((len(a.indices), 3))
    # Preserve trained rest-position residuals relative to the intrinsic chart.
    rest = reconstruct(e, sub)
    points[rows] = mapping(rest) + (cloud.means[a.indices[rows]] - rest) @ jac.T
    _transport(edit, rows, mapping, 0, jac, points)
    _reclamp_boundary(edit, e, rows, mapping, graph)
    _update_entity(
        edit,
        e,
        mapping,
        axis_dir=rot @ axis,
        profile_h=e.profile_h * axial_stretch,
        profile_r=e.profile_r * radius_scale,
    )
    new_entity = next(ent for ent in edit.graph.entities if ent.entity_id == entity_id)
    _, old_x, old_y = shell_basis(e)
    _, new_x, new_y = shell_basis(new_entity)
    coords = a.intrinsic[rows].copy()
    radial = (np.cos(coords[:, 1:2]) * old_x + np.sin(coords[:, 1:2]) * old_y) @ rot.T
    coords[:, 1] = np.arctan2(radial @ new_y, radial @ new_x)
    coords[:, 3] *= radius_scale
    coords[:, 4] *= axial_stretch
    edit.bundle.anchors.intrinsic = a.intrinsic.copy()
    edit.bundle.anchors.intrinsic[rows] = coords
    _update_curves(edit, graph, {entity_id: mapping})
    enforce_additional_constraints(edit.cloud, edit.bundle)
    edit.elapsed_ms = 1000 * (perf_counter() - start)
    return edit


def polygon_sdf(uv, polygon):
    p = np.asarray(polygon)
    v = np.roll(p, -1, axis=0)
    _, _, distance = nearest_segments(uv, p, v)
    a = p - uv[:, None]
    b = v - uv[:, None]
    inside = (((a[..., 1] > 0) != (b[..., 1] > 0)) & ((cross2(a, b) > 0) == (v[:, 1] > p[:, 1]))).sum(
        1
    ) % 2
    return np.where(inside, distance, -distance)


def deform_freeform_curve_and_cutout(
    cloud, graph, bundle, entity_id, bend=0.0, elongate=1.0, twist_deg=0.0, sdf=None, polygon=None
):
    start = perf_counter()
    e = next(e for e in graph.entities if e.entity_id == entity_id)
    if e.archetype not in (PLANE, PATCH) or elongate <= 0:
        raise ValueError("Expected a surface chart and positive stretch")
    edit = _start(cloud, graph, bundle)
    size = _extent(e)
    axes = e.local_axes

    def mapping(x):
        q = (x - e.local_origin) @ axes.T
        u, v, h = q.T
        t = np.deg2rad(twist_deg) * u / size
        return (
            e.local_origin
            + np.c_[
                u * elongate,
                v * np.cos(t) - h * np.sin(t),
                v * np.sin(t) + h * np.cos(t) + bend * u * u / size,
            ]
            @ axes
        )

    a = bundle.anchors
    rows = np.flatnonzero(a.entity_id == entity_id)
    eps = size * 1e-5
    _transport(edit, rows, mapping, eps)
    _reclamp_boundary(edit, e, rows, mapping, graph)
    changes = {}
    if e.camber_coeffs is not None:
        ctrl = boundary(e)
        y = (mapping(e.local_origin + np.c_[ctrl, camber(e, ctrl)[0]] @ axes) - e.local_origin) @ axes.T
        u, v, h = y.T
        changes["camber_coeffs"] = np.linalg.lstsq(
            np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v], h, rcond=None
        )[0]
    _update_entity(edit, e, mapping, **changes)
    _update_curves(edit, graph, {entity_id: mapping})
    if polygon is not None or sdf is not None:

        def distance(uv):
            d = sdf(uv) if sdf else np.full(len(uv), np.inf)
            return np.minimum(d, polygon_sdf(uv, polygon)) if polygon is not None else d

        idx = a.indices[rows]
        x = cloud.means[idx].astype(float)
        uv = ((x - e.local_origin) @ axes.T)[:, :2]
        d = distance(uv)
        edit.cloud.opacities[idx[d <= 0]] = 1e-12
        edit.removed_rows = int((d <= 0).sum())
        grad = np.column_stack(
            [(distance(uv + h) - distance(uv - h)) / (2 * eps) for h in np.eye(2) * eps]
        )
        grad = unit(grad) @ axes[:2]
        j = np.stack([(mapping(x + h) - mapping(x - h)) / (2 * eps) for h in eps * np.eye(3)], axis=2)
        covector = np.linalg.solve(j.transpose(0, 2, 1), grad[:, :, None])[:, :, 0]
        n = unit(covector)
        cap = edit.bundle.kappa * d / np.maximum(np.linalg.norm(covector, axis=1), 1e-12)
        cap = np.minimum(cap, edit.bundle.kappa * d)
        live = (d > 0) & (np.linalg.norm(n, axis=1) > 0.5)
        # Uniform shrink for intersecting constraints preserves both congruences.
        clamp_rows(edit.cloud, idx[live], n[live], cap[live])
        anchored = a.curve_anchored_mask[rows] & live
        axis = edit.bundle.anchors.inward_normal_3d[rows[anchored]]
        ids = idx[anchored]
        ratio = (
            row_kappa(edit.bundle, rows[anchored])
            * edit.bundle.anchors.d_perp[rows[anchored]]
            / np.maximum(spread(edit.cloud, ids, axis), 1e-20)
        )
        edit.cloud.scales[ids] *= np.minimum(1, ratio)[:, None]
        if len(ids):
            refresh(edit.cloud, ids)
        edit.rim_constraint = (idx[live], n[live], cap[live])
        edit.bundle.additional_constraints += (edit.rim_constraint,)
        edit.rim_violations = int((spread(edit.cloud, idx[live], n[live]) > cap[live] + 1e-5).sum())
    enforce_additional_constraints(edit.cloud, edit.bundle)
    edit.elapsed_ms = 1000 * (perf_counter() - start)
    return edit


def evaluate_seam_integrity(edit, original=None, eval_views=(), object_rows=None):
    from .scene_loader import render_gaussian_cloud_gpu

    gap = (
        np.concatenate([np.linalg.norm(a - b, axis=1) for _, a, b in edit.traces.values()])
        if edit.traces
        else []
    )
    views = []
    for v in eval_views:

        def selected(c):
            return (
                c
                if object_rows is None
                else replace(c, **{k: a[object_rows] for k, a in vars(c).items()})
            )

        _, alpha, depth = render_gaussian_cloud_gpu(selected(original), v, return_depth=True)
        _, new, z = render_gaussian_cloud_gpu(selected(edit.cloud), v, return_depth=True)
        im = Image.new("1", (v.width, v.height))
        draw = ImageDraw.Draw(im)
        for p, _, _ in edit.traces.values():
            uv, zz = project(p, v)
            for i in range(len(p) - 1):
                if min(zz[i : i + 2]) > 0:
                    draw.line(
                        [tuple(k) for k in uv[i : i + 2]], fill=1, width=max(5, round(0.012 * v.width))
                    )
        region = np.asarray(im) & (alpha > 0.9)
        crack = region & ((new < 0.5) | ((z - depth) > 0.04 * np.maximum(depth, 1e-6)))
        # Follow corresponding seam material. The rigid gap is sampled halfway
        # between its two lips. A translating silhouette can vacate a stationary
        # corridor even when the material there is still watertight.
        from scipy.ndimage import map_coordinates

        traced = np.zeros(region.shape, bool)
        tracked = np.zeros_like(traced)
        for rest, side_a, side_b in edit.traces.values():
            src, sz = project(rest, v)
            dst, dz = project((side_a + side_b) * 0.5, v)
            y, x = np.nonzero(region)
            if not len(x):
                continue
            j, t, d = nearest_segments(np.c_[x, y], src[:-1], src[1:])
            shift = (1 - t[:, None]) * (dst - src)[j] + t[:, None] * (dst - src)[j + 1]
            expected = (1 - t) * sz[j] + t * sz[j + 1]
            advance = (1 - t) * (dz - sz)[j] + t * (dz - sz)[j + 1]
            sx, sy = x + shift[:, 0], y + shift[:, 1]
            ok = (
                (d <= max(5, round(0.012 * v.width)) / 2)
                & (expected > 0)
                & (sx >= 0)
                & (sx < v.width - 1)
                & (sy >= 0)
                & (sy < v.height - 1)
                & (abs(depth[y, x] - expected) < 0.035 * expected)
            )
            sample_alpha = map_coordinates(new, [sy, sx], order=1)
            sample_depth = map_coordinates(z, [sy, sx], order=1)
            bad = (sample_alpha < 0.5) | (sample_depth > depth[y, x] + advance + 0.04 * expected)
            tracked[y[ok & bad], x[ok & bad]] = True
            traced[y[ok], x[ok]] = True
        views.append(
            dict(
                view=v.view_name,
                opaque_pixels=int(region.sum()),
                fixed_cracks=int(crack.sum()),
                visible_tracked_pixels=int(traced.sum()),
                cracks=int(tracked.sum()),
            )
        )
    a = edit.bundle.anchors
    count = audit(edit.cloud, edit.bundle)
    rim_count = 0
    if edit.rim_constraint:
        idx, normal, cap = edit.rim_constraint
        rim_count = int((spread(edit.cloud, idx, normal) > cap + 1e-5).sum())
    return dict(
        seam_gap_3d_mean=float(np.mean(gap)) if len(gap) else None,
        seam_gap_3d_max=float(np.max(gap)) if len(gap) else None,
        seam_crack_pixels_2d=sum(v["cracks"] for v in views),
        views=views,
        post_edit_violation_rate=count / max(1, int(a.curve_anchored_mask.sum())),
        violations=count,
        rim_violations=rim_count,
        rim_checked=len(edit.rim_constraint[0]) if edit.rim_constraint else 0,
        edit_latency_ms=edit.elapsed_ms,
        changed_rows=edit.changed_rows,
        removed_rows=edit.removed_rows,
    )


def prepare_branch_rig(cloud, graph, bundle, *, tree_only=False):
    """Cache rest geometry and one petiole per aerial residual component."""
    from .stem.articulated_branch_rig import build_articulated_plant_rig

    model = next(e.stem_graph for e in graph.entities if e.archetype == STEM)
    rig = build_articulated_plant_rig(cloud_rows(cloud), model.model(), bundle.stem_anchors,
                                      infer_canopy=False)
    from scipy.spatial import cKDTree
    ids_by_leaf = {p.leaf_id:p.node_id for p in graph.petiole_attachments}
    labels = graph.gaussian_entity_ids
    # Extend rest ownership to faint edge splats omitted by the perception
    # opacity cutoff. A splat inherits the entire neighbouring entity's pose.
    known = np.flatnonzero(labels >= 0)
    # Already anchored faint rows inherit the recorded leaf pose, including M2 children.
    faint = np.setdiff1d(np.flatnonzero(labels < 0), bundle.anchors.indices)
    rig.candidate_cache = {}
    if tree_only:
        return rig
    rig.fringe = {}
    if len(known) and len(faint):
        tree = cKDTree(cloud.means[known])
        _, near = tree.query(cloud.means[faint])
        owners = labels[known[near]]
        for owner in np.unique(owners):
            rig.fringe[owner] = faint[owners == owner]
    structured = np.flatnonzero(np.isin(labels,list(ids_by_leaf) + [e.entity_id for e in graph.entities if e.archetype in (SHELL,STEM,PLANE)]))
    neighbors = cKDTree(cloud.means[structured])
    rig.residual_nodes = {}
    for entity in graph.entities:
        if entity.archetype != RESIDUAL:
            continue
        ids = entity.gaussian_indices
        if len(ids) and not rig.pinned[ids].any():
            _, nearest = neighbors.query(cloud.means[ids])
            owners = labels[structured[nearest]]
            votes = np.bincount(owners, weights=cloud.opacities[ids])
            owner = votes.argmax()
            if owner in ids_by_leaf:
                rig.residual_nodes[entity.entity_id] = ids_by_leaf[owner]
            elif graph.entities[owner].archetype == STEM:
                distances, local = rig.tree.query(cloud.means[ids])
                rig.residual_nodes[entity.entity_id] = rig.active[local[distances.argmin()]]
    return rig


def bend_branch_and_canopy(cloud, graph, bundle, commands=None, angle=28.0, *, rig=None):
    """Pose a source-frame forest and carry each entire leaf on its recorded petiole."""
    from .stem.articulated_branch_rig import directives, field, fork_gap
    from .stem.stem_gaussian_clamping import build_anchors

    start = perf_counter()
    stem = next(e for e in graph.entities if e.archetype == STEM)
    model = stem.stem_graph
    rest = bundle.stem_anchors
    rig = prepare_branch_rig(cloud, graph, bundle) if rig is None else rig
    commands = directives(rig, angle) if commands is None else commands
    if any(edge not in rig.primary for edge, _, _ in commands):
        raise ValueError("Expected a primary stem edge")
    edit = _start(cloud, graph, bundle)
    a = edit.bundle.anchors
    ids = rest.ids
    pos, jac = field(rig, rig.points[ids], rig.bind[ids], commands, derivative=True)
    if (np.linalg.det(jac) <= 0).any():
        raise ValueError("Folded stem collar")
    # Carry previously constrained material walls through the finite collar map.
    # The posed straight-segment tube provides a second bound after re-binding.
    rows = np.flatnonzero(a.entity_id == stem.entity_id)
    stem_k = np.broadcast_to(row_kappa(bundle, rows), ids.shape)
    interior = rest.clearance > 0
    previous = (
        ids[interior],
        rest.normal[interior].copy(),
        stem_k[interior] * rest.clearance[interior].copy(),
    )
    edit.bundle.additional_constraints += (previous,)
    for constrained, normals, caps in edit.bundle.additional_constraints:
        _, local, selected = np.intersect1d(ids, constrained, return_indices=True)
        if not len(local):
            continue
        moved_normals = unit(
            np.linalg.solve(jac[local].transpose(0, 2, 1), normals[selected, :, None])[:, :, 0]
        )
        foot = rig.points[ids[local]] - (caps[selected] / stem_k[local])[:, None] * normals[selected]
        wall = field(rig, foot, rig.bind[ids[local]], commands)[0]
        clearance = dot(pos[local] - wall, moved_normals)
        if (clearance <= 0).any():
            raise ValueError("Branch pose crosses a bound material wall")
        normals[selected], caps[selected] = moved_normals, stem_k[local] * clearance
    edit.cloud.means[ids] = pos
    moved = np.any(jac != np.eye(3), axis=(1, 2))
    changed_ids = ids[moved]
    if len(changed_ids):
        _set_factor(edit.cloud, changed_ids, jac[moved] @ (_rotation(cloud, changed_ids) * cloud.scales[changed_ids,None,:]))
        refresh(edit.cloud, changed_ids)
    nodes, rot = field(
        rig, rig.nodes, np.arange(len(rig.nodes)), commands, rigid_at=rig.nodes, derivative=True
    )
    canonical = (
        (nodes - model.source_origin) @ model.source_to_canonical_rotation.T * model.normalization_scale
    )
    posed_model = replace(
        model,
        node_xyz=canonical,
        mesh_metadata={},
        source_means_sha256=None,
        evidence={**model.evidence, "edge_rest_xyz": canonical[model.edge_nodes]},
    )
    if "surface_xyz" in model.evidence:
        points = edit.cloud.means[model.surface_ids]
        posed_model.evidence["surface_xyz"] = (
            (points - model.source_origin)
            @ model.source_to_canonical_rotation.T
            * model.normalization_scale
        )
        from .stem.skeleton_consolidator import project as project_segments

        posed_model.surface_t, posed_model.evidence["surface_distance"] = project_segments(
            posed_model.evidence["surface_xyz"], canonical[model.edge_nodes[model.surface_edge]]
        )
    binding = posed_model.model()
    binding.update(surface_ids=np.arange(len(ids)), surface_edge=rest.source_edge_id)
    subset = replace(edit.cloud, **{key: value[ids] for key, value in vars(edit.cloud).items()})
    posed = build_anchors(cloud_rows(subset), binding, protected=np.ones(len(ids), bool), candidate_cache=rig.candidate_cache)
    posed.ids = ids
    edit.bundle.stem_anchors = posed
    inside = posed.clearance > 0
    over = inside & (posed.sigma > stem_k * posed.clearance * .99999)
    clamp_rows(edit.cloud, ids[over], posed.normal[over], stem_k[over] * posed.clearance[over])
    tangent = unit(np.diff(posed.chart_ends[posed.edge_id], axis=1)[:, 0])
    a.d_perp[rows] = posed.clearance
    a.inward_normal_3d[rows] = posed.normal
    a.edge_tangent_3d[rows] = tangent
    a.surface_normal_3d[rows] = np.cross(tangent, posed.normal)
    a.radial_mask = a.radial_mask.copy()
    a.radial_mask[rows] = inside
    a.edge_idx = a.edge_idx.copy()
    a.edge_idx[rows] = posed.edge_id
    a.edge_t = a.edge_t.copy()
    a.edge_t[rows] = posed.s_t
    a.intrinsic = a.intrinsic.copy()
    a.intrinsic[rows] = np.column_stack(
        (posed.s_t, posed.theta_bishop, posed.rho_norm, posed.source_edge_id, posed.cap_overhang)
    )
    edit.graph.entities[stem.entity_id] = replace(
        stem, stem_graph=posed_model, local_origin=pos.mean(0)
    )
    maps = {}
    attachments = {p.leaf_id: p.node_id for p in graph.petiole_attachments}
    for eid, node in (attachments | rig.residual_nodes).items():
        entity = graph.entities[eid]
        if np.array_equal(rot[node], np.eye(3)) and np.array_equal(nodes[node], rig.nodes[node]):
            continue

        def rigid(x, n=node):
            return (x - rig.nodes[n]) @ rot[n].T + nodes[n]

        maps[entity.entity_id] = rigid
        rows = np.flatnonzero(a.entity_id == entity.entity_id)
        idx = a.indices[rows] if len(rows) else entity.gaussian_indices
        if eid in rig.fringe:
            idx = np.concatenate([idx,rig.fringe[eid]])
        edit.cloud.means[idx] = rigid(cloud.means[idx])
        orientation = Rotation.from_matrix(rot[node]) * Rotation.from_quat(
            cloud.quats_wxyz[idx][:, [1, 2, 3, 0]]
        )
        edit.cloud.quats_wxyz[idx] = orientation.as_quat()[:, [3, 0, 1, 2]]
        refresh(edit.cloud, idx)
        for cut_ids, normals, caps in edit.bundle.additional_constraints[:-1]:
            use = np.isin(cut_ids, idx)
            normals[use] = normals[use] @ rot[node].T
        for vectors in (a.inward_normal_3d, a.edge_tangent_3d, a.surface_normal_3d):
            vectors[rows] = vectors[rows] @ rot[node].T
        edit.graph.entities[entity.entity_id] = replace(
            entity,
            local_origin=rigid(entity.local_origin),
            local_axes=entity.local_axes @ rot[node].T,
            boundary_loops_3d=[rigid(p) for p in entity.boundary_loops_3d],
            periodic_ctrl_3d=(
                None if entity.periodic_ctrl_3d is None else rigid(entity.periodic_ctrl_3d)
            ),
        )
    _update_curves(edit, graph, maps)
    for i, seam in enumerate(graph.shared_creases):
        mapper = maps.get(seam.entity_a) or maps.get(seam.entity_b)
        if mapper:
            p = mapper(seam.polyline_3d)
            edit.graph.shared_creases[i] = replace(
                seam, polyline_3d=p, tangents_3d=unit(np.gradient(p, axis=0))
            )
    edit.fork_gap = fork_gap(rig, commands)
    edit.changed_rows = int(np.any(cloud.means != edit.cloud.means, axis=1).sum())
    enforce_additional_constraints(edit.cloud, edit.bundle)
    edit.elapsed_ms = (perf_counter() - start) * 1000
    return edit
