"""Boundary coordinates, edge-aligned covariance transport frames and vanilla SH3 refinement."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from .schema_and_io import (
    GaussianCloud,
    GeometricEntity,
    EntityKernelAnchor,
    AnchorBundle,
    UnifiedAnchorBundle,
    stabilize_ply_parameters,
    STEM,
    cloud_rows,
    BRepEntityGraph,
    PLANE,
    PATCH,
    SHELL,
    RESIDUAL,
    resolve_read_path,
    resolve_write_path,
)
from .edge_roles import validate_training


@dataclass(frozen=True)
class ClampConfig:
    clamp_kappa: float = 0.48
    sigma_min: float = 1e-7
    steps: int = 60
    role_differentiated: bool = False
    kappa_rim: float = 0.42
    kappa_crease: float = 0.56
    kappa_stem: float = 0.45


def row_kappa(bundle, rows):
    values = bundle.anchors.kappa_row
    return bundle.kappa if values is None else values[rows]


def save_anchor_bundle(path: Path, bundle: AnchorBundle) -> Path:
    dest = resolve_write_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        np.savez_compressed(
            f,
            **(
                {"stem_" + k: v for k, v in vars(bundle.stem_anchors).items()}
                if bundle.stem_anchors
                else {}
            ),
            **{
                f"cut_{i}_{j}": v
                for i, constraint in enumerate(bundle.additional_constraints)
                for j, v in enumerate(constraint)
            },
            kappa=bundle.kappa,
            sigma_min=bundle.sigma_min,
            **{k: v for k, v in vars(bundle.anchors).items() if v is not None},
        )
    Path(f.name).replace(dest)
    return dest


def load_anchor_bundle(path: Path) -> AnchorBundle:
    with np.load(resolve_read_path(path), allow_pickle=False) as data:
        from .stem.stem_gaussian_clamping import StemKernelAnchors

        stem = {k[5:]: data[k] for k in data.files if k.startswith("stem_")}
        return AnchorBundle(
            EntityKernelAnchor(
                **{f.name: data[f.name] for f in fields(EntityKernelAnchor) if f.name in data}
            ),
            float(data["kappa"]),
            float(data["sigma_min"]),
            StemKernelAnchors(**stem) if stem else None,
            tuple(
                tuple(data[f"cut_{i}_{j}"] for j in range(3))
                for i in range(sum(k.startswith("cut_") for k in data.files) // 3)
            ),
        )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def spline_point(ctrl, parameter):
    j = np.floor(parameter).astype(int)
    u = (parameter - j)[:, None]
    j %= len(ctrl)
    return (
        (1 - u) ** 3 * ctrl[j - 1]
        + (3 * u**3 - 6 * u * u + 4) * ctrl[j]
        + (-3 * u**3 + 3 * u * u + 3 * u + 1) * ctrl[(j + 1) % len(ctrl)]
        + u**3 * ctrl[(j + 2) % len(ctrl)]
    ) / 6


def boundary(e):
    if e.archetype == PLANE or e.refined_boundary:
        loop = (e.boundary_loops_3d[0] - e.local_origin) @ e.local_axes[:2].T
        if np.allclose(loop[-1], loop[0]):
            loop = loop[:-1]
        if not e.refined_boundary:
            loop = loop[np.arange(min(len(loop), 48)) * len(loop) // min(len(loop), 48)]
    else:
        ctrl = e.periodic_ctrl_2d
        loop = spline_point(ctrl, np.arange(len(ctrl) * 4) / 4)
    return loop[np.linalg.norm(loop - np.roll(loop, 1, axis=0), axis=1) > 1e-10].astype(float)


def camber(e, uv):
    u, v = uv.T
    c = e.camber_coeffs if e.archetype == PATCH else np.zeros(6)
    return (
        c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v,
        np.stack([c[1] + 2 * c[3] * u + c[4] * v, c[2] + c[4] * u + 2 * c[5] * v], axis=1),
    )


def ray_radius(direction, loop, ctrl):
    vec = np.roll(loop, -1, axis=0) - loop
    den = cross2(direction[:, None], vec)
    den = np.where(abs(den) > 1e-15, den, np.inf)
    r = cross2(loop, vec) / den
    t = cross2(loop, direction[:, None]) / den
    # Outermost intersection defines an invertible radial chart even for folded trims.
    candidates = np.where((t >= 0) & (t <= 1), r, 0)
    j = candidates.argmax(axis=1)
    radius = candidates[np.arange(len(j)), j]
    # Refine the ray intersection on the continuous periodic cubic, within the
    # knot interval bracketed by the sampled contour.
    if ctrl is not None and len(loop) == 4 * len(ctrl):
        lo = j / 4
        hi = (j + 1) / 4
        side = cross2(direction, loop[j]) >= 0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            same = (cross2(direction, spline_point(ctrl, mid)) >= 0) == side
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        exact = dot(direction, spline_point(ctrl, 0.5 * (lo + hi)))
        radius = np.where(radius > 1e-12, exact, radius)
    return np.where(radius > 1e-12, radius, np.linalg.norm(loop, axis=1).mean())


def shell_basis(e):
    axis = unit(np.asarray(e.axis_dir))
    ex = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    return axis, ex, np.cross(axis, ex)


def shell_chart(e, x):
    axis, ex, ey = shell_basis(e)
    q = x - e.axis_origin
    height = q @ axis
    theta = np.arctan2(q @ ey, q @ ex)
    radial = np.cos(theta[:, None]) * ex + np.sin(theta[:, None]) * ey
    r = dot(q, radial)
    h, rp = e.profile_h, e.profile_r
    order = np.argsort(h)
    lo, hi = min(h), max(h)
    clipped = np.clip(height, lo, hi)
    expected = np.interp(clipped, h[order], rp[order])
    ratio = r / np.maximum(expected, 1e-9)
    coord = np.stack(
        [(clipped - lo) / max(hi - lo, 1e-12), theta, ratio, r - ratio * expected, height - clipped],
        axis=1,
    )
    disc = len(h) == 1 or (np.ptp(rp) > 2 * np.ptp(h) and min(rp) < 0.35 * max(rp))
    if disc:
        k = np.argmax(rp)
        d = rp[k] - r
        order = np.argsort(rp)
        slope = (
            np.interp(r, rp[order], np.gradient(h[order]) / np.maximum(np.gradient(rp[order]), 1e-9))
            if len(h) > 1
            else np.zeros(len(x))
        )
        inward = -unit(radial + slope[:, None] * axis)
        idx = np.full(len(x), k)
        d = np.sign(d) * np.hypot(d, height - h[k])
    else:
        distances = np.stack([np.hypot(height - h[k], r - rp[k]) for k in (order[0], order[-1])], axis=1)
        end = distances.argmin(axis=1)
        idx = np.where(end, order[-1], order[0])
        d = distances[np.arange(len(x)), end] * np.where((height < lo) | (height > hi), -1, 1)
        slope = np.interp(
            height, h[order], np.gradient(rp[order]) / np.maximum(np.gradient(h[order]), 1e-9)
        )
        inward = unit(axis + slope[:, None] * radial) * np.where(end, -1.0, 1.0)[:, None]
    tangent = np.cross(axis, radial)
    return coord, idx, theta, d, tangent, inward, np.cross(tangent, inward)


def nearest_segments(x, starts, ends, gradient=None):
    """Exact segment projection with midpoint-tree lower bounds."""
    vec = ends - starts
    length2 = dot(vec, vec)
    mid = (starts + ends) * 0.5
    tree = cKDTree(mid)
    rows = np.arange(len(x))
    result = np.empty(len(x), int)
    frac = np.empty(len(x))
    best = np.empty(len(x))
    k = min(8, len(vec))
    while len(rows):
        md, ix = tree.query(x[rows], k=list(range(1, k + 1)))
        delta = x[rows, None] - starts[ix]
        numerator = dot(delta, vec[ix])
        denominator = length2[ix]
        if gradient is not None:
            # Length of a projected displacement in the local surface tangent plane.
            g = gradient[rows, None, :]
            dz = dot(g, vec[ix])
            numerator += dot(g, delta) * dz
            denominator = denominator + dz * dz
        t = np.clip(numerator / np.maximum(denominator, 1e-20), 0, 1)
        offset = delta - t[..., None] * vec[ix]
        ds = dot(offset, offset)
        if gradient is not None:
            ds += dot(g, offset) ** 2
        col = ds.argmin(axis=1)
        pick = np.arange(len(rows)), col
        result[rows], frac[rows], best[rows] = ix[pick], t[pick], np.sqrt(ds[pick])
        if k == len(vec):
            break
        rows = rows[md[:, -1] - 0.5 * np.sqrt(length2.max()) < best[rows]]
        k = min(k * 2, len(vec))
    return result, frac, best


def chart(e, x, creases=(), *, margin=None):
    """Encode rows in bounded chunks. Crease segments use graph IDs and local segment indices."""
    if e.archetype == SHELL:
        coord, j, t, d, T, N, n = shell_chart(e, x)
        curve = np.full(len(x), -1)
        if creases:
            starts, ends, ids, segments = creases
            seg, frac, dist = nearest_segments(x, starts, ends)
            direction = (ends - starts)[seg]
            tangent = direction - dot(direction, n)[:, None] * n
            use = (d > 0) & (dist < d) & (np.linalg.norm(tangent, axis=1) > 1e-9)
            T[use] = unit(tangent[use])
            N[use] = np.cross(n[use], T[use])
            offset = x - starts[seg] - frac[:, None] * direction
            sign = np.where(dot(offset, N) < 0, -1, 1)
            T[use] *= sign[use, None]
            N[use] *= sign[use, None]
            j[use], t[use], curve[use] = segments[seg[use]], frac[use], ids[seg[use]]
            d[use] = np.linalg.norm((offset - dot(offset, n)[:, None] * n)[use], axis=1)
        return coord, np.zeros((len(x), 48), "f"), j, t, curve, d, T, N, n
    axes = e.local_axes.astype(float)
    q = (x - e.local_origin) @ axes.T
    uv = q[:, :2]
    loop = boundary(e) if margin is None else margin
    vec = np.roll(loop, -1, axis=0) - loop
    delta = loop[None] - uv[:, None]
    after = np.roll(delta, -1, axis=1)
    cross = cross2(delta, after)
    inside = (
        np.count_nonzero(
            ((delta[..., 1] > 0) != (after[..., 1] > 0)) & ((cross > 0) == (vec[:, 1] > 0)), axis=1
        )
        % 2
        == 1
    )
    z, grad = camber(e, uv)
    normal = unit(np.c_[-grad, np.ones(len(x))] @ axes)
    j, t, d = nearest_segments(uv, loop, np.roll(loop, -1, axis=0), grad)

    def lift(vec2):
        return np.c_[vec2, dot(grad, vec2)] @ axes

    seg = lift(vec[j])
    foot = loop[j] + t[:, None] * vec[j]
    side = lift(uv - foot) * np.where(inside, 1, -1)[:, None]
    d *= np.where(inside, 1, -1)
    curve = np.full(len(x), -1)
    # Keep the outer-loop coordinate for extrapolated planar points even if a crease is nearer.
    oj, ot = j.copy(), t.copy()
    if len(creases):
        starts, ends, ids, segments = creases
        a2 = (starts - e.local_origin) @ axes[:2].T
        b2 = (ends - e.local_origin) @ axes[:2].T
        k, u, dist = nearest_segments(uv, a2, b2, grad)
        use = inside & (dist < d) & (np.linalg.norm((b2 - a2)[k], axis=1) > 1e-9)
        seg[use] = lift((b2 - a2)[k])[use]
        side[use] = lift(uv - a2[k] - u[:, None] * (b2 - a2)[k])[use]
        j[use], t[use], curve[use], d[use] = segments[k[use]], u[use], ids[k[use]], dist[use]
    tangent = unit(seg - dot(seg, normal)[:, None] * normal)
    inward = np.cross(normal, tangent)
    sign = np.where(dot(inward, side) < 0, -1, 1)[:, None]
    tangent, inward = tangent * sign, inward * sign
    mvc = np.zeros((len(x), max(48, len(loop)) if e.archetype != PATCH else 48), "f")
    coord = np.zeros((len(x), 5))
    if e.archetype == PATCH:
        theta = np.arctan2(uv[:, 1], uv[:, 0])
        direction = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        coord[:, :3] = np.stack(
            [
                np.linalg.norm(uv, axis=1)
                / ray_radius(
                    direction,
                    boundary(e) if margin is not None else loop,
                    None if e.refined_boundary else e.periodic_ctrl_2d,
                ),
                theta,
                q[:, 2] - z,
            ],
            axis=1,
        )
    else:
        lengths = np.linalg.norm(delta, axis=2)
        angles = np.arctan2(cross, np.sum(delta * after, axis=2))
        half = np.tan(angles / 2)
        weights = (half + np.roll(half, 1, axis=1)) / np.maximum(lengths, 1e-20)
        denom = weights.sum(axis=1, keepdims=True)
        weights /= np.where(abs(denom) > 1e-20, denom, 1)
        use = inside & (np.linalg.norm(weights @ loop - uv, axis=1) < 1e-6)
        mvc[use, : len(loop)] = weights[use]
        edge = unit(vec[oj])
        err = uv - loop[oj] - ot[:, None] * vec[oj]
        coord[:] = np.stack([oj, ot, dot(err, edge), cross2(edge, err), q[:, 2]], axis=1)
    return coord, mvc, j, t, curve, d, tangent, inward, normal


def reconstruct(e: GeometricEntity, a: EntityKernelAnchor) -> np.ndarray:
    """Decode one entity's rows using its current graph boundary."""
    c = a.intrinsic
    if e.archetype == STEM:
        from .stem.stem_gaussian_clamping import cylindrical_frames

        g = e.stem_graph
        nodes = g.source_points(g.node_xyz)
        ends = nodes[g.edge_nodes]
        axes = unit(ends[:, 1] - ends[:, 0])
        basis, side = cylindrical_frames(g.model(), nodes, axes)
        edge = c[:, 3].astype(int)
        overhang = c[:, 4]
        t = np.where(overhang > 1e-12, 1, np.where(overhang < -1e-12, 0, c[:, 0]))[:, None]
        center = (1 - t) * ends[edge, 0] + t * ends[edge, 1] + overhang[:, None] * axes[edge]
        radii = g.edge_radius[edge] / g.normalization_scale
        radius = (1 - t) * radii[:, :1] + t * radii[:, 1:]
        outward = np.cos(c[:, 1:2]) * basis[edge] + np.sin(c[:, 1:2]) * side[edge]
        return center + radius * c[:, 2:3] * outward
    if e.archetype == SHELL:
        axis, ex, ey = shell_basis(e)
        h = min(e.profile_h) + np.ptp(e.profile_h) * c[:, 0]
        order = np.argsort(e.profile_h)
        r = c[:, 2] * np.interp(h, e.profile_h[order], e.profile_r[order]) + c[:, 3]
        return (
            e.axis_origin
            + (h + c[:, 4])[:, None] * axis
            + r[:, None] * (np.cos(c[:, 1:2]) * ex + np.sin(c[:, 1:2]) * ey)
        )
    loop = boundary(e)
    if e.archetype == PLANE:
        j = c[:, 0].astype(int)
        vec = loop[(j + 1) % len(loop)] - loop[j]
        edge = unit(vec)
        uv = (
            loop[j]
            + c[:, 1:2] * vec
            + c[:, 2:3] * edge
            + c[:, 3:4] * np.stack([-edge[:, 1], edge[:, 0]], axis=1)
        )
        use = np.any(a.mvc != 0, axis=1)
        uv[use] = a.mvc[use, : len(loop)] @ loop
        h = c[:, 4]
    else:
        direction = np.c_[np.cos(c[:, 1]), np.sin(c[:, 1])]
        uv = (
            direction
            * (
                ray_radius(direction, loop, None if e.refined_boundary else e.periodic_ctrl_2d) * c[:, 0]
            )[:, None]
        )
        h = camber(e, uv)[0] + c[:, 2]
    return e.local_origin + np.c_[uv, h] @ e.local_axes


def spread(cloud, idx, axis):
    if not len(idx):
        return np.empty(0)
    rot = Rotation.from_quat(cloud.quats_wxyz[idx][:, [1, 2, 3, 0]]).as_matrix()
    return np.linalg.norm(np.einsum("ni,nij->nj", axis, rot) * cloud.scales[idx], axis=1)


def congruence_scales_rotation(scales, rotations, inward, cap):
    """Recover the principal axes of M Sigma M.T from its square root.

    SVD of M R diag(s) diagonalizes the congruence without squaring its
    condition number, which matters for very thin Gaussians.
    """
    factor = rotations * scales[:, None, :]
    normal = unit(inward.astype(float))
    projected = np.einsum("ni,nij->nj", normal, factor)
    gamma = np.minimum(1, cap / np.linalg.norm(projected, axis=1))
    factor = factor - ((1 - gamma)[:, None] * normal)[:, :, None] * projected[:, None, :]
    axes, widths, _ = np.linalg.svd(factor)
    axes[:, :, -1] *= np.sign(np.linalg.det(axes))[:, None]
    return widths, axes


def refresh(cloud, idx):
    if not len(idx):
        return
    rot = Rotation.from_quat(cloud.quats_wxyz[idx][:, [1, 2, 3, 0]]).as_matrix()
    cov = (rot * cloud.scales[idx, None, :] ** 2) @ rot.transpose(0, 2, 1)
    cloud.cov6[idx] = cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    cloud.surfel_normals[idx] = rot[np.arange(len(idx)), :, cloud.scales[idx].argmin(1)]
    cloud.rgb_dc[idx] = np.clip(0.5 + 0.28209479177387814 * cloud.shs[idx, 0], 0, 1)


def audit(cloud, bundle):
    a = bundle.anchors
    use = a.constraint_mask
    d = a.d_perp[use]
    sigma = spread(cloud, a.indices[use], a.inward_normal_3d[use])
    excess = sigma - row_kappa(bundle, use) * d
    if not np.isfinite(excess).all():
        raise ValueError("Invalid exported covariance")
    violations = int(np.count_nonzero((excess > (0 if a.kappa_row is not None else 1e-5)) | (d < 0)))
    for ids, normal, cap in bundle.additional_constraints:
        sigma = spread(cloud, ids, normal)
        tolerance = 0 if a.kappa_row is not None else 1e-5
        violations += int(np.count_nonzero(~(sigma <= cap + tolerance)))
    return violations


def enforce_additional_constraints(cloud, bundle):
    for ids, normal, cap in bundle.additional_constraints:
        sigma = spread(cloud, ids, normal)
        bad = sigma > cap
        if bad.any():
            cloud.scales[ids[bad]] *= (0.99999 * cap[bad] / sigma[bad])[:, None]
            refresh(cloud, ids[bad])


def entity_creases(graph, e, verified_only=False):
    parts = []
    for crease in graph.shared_creases:
        if verified_only and not crease.curve_ids:
            continue
        if e.entity_id in (crease.entity_a, crease.entity_b):
            p = crease.polyline_3d
            keep = np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9
            parts.append(
                (p[:-1][keep], p[1:][keep], np.full(keep.sum(), crease.crease_id), np.flatnonzero(keep))
            )
    return tuple(np.concatenate(a) for a in zip(*parts)) if parts else ()


def shell_rings(e):
    axis, ex, ey = shell_basis(e)
    angle = np.arange(128) * (2 * np.pi / 128)
    circle = np.cos(angle[:, None]) * ex + np.sin(angle[:, None]) * ey
    disc = len(e.profile_h) == 1 or (
        np.ptp(e.profile_r) > 2 * np.ptp(e.profile_h) and min(e.profile_r) < 0.35 * max(e.profile_r)
    )
    ends = [np.argmax(e.profile_r)] if disc else [np.argmin(e.profile_h), np.argmax(e.profile_h)]
    return {j: e.axis_origin + e.profile_h[j] * axis + e.profile_r[j] * circle for j in ends}


def verified_segments(graph, cloud):
    """Classify chart segments once from their lifted 3D midpoints and v05 polylines."""
    barriers = [
        c
        for c in graph.curves
        if c.physical_role in ("OPEN_TRIM_RIM", "SHARP_CREASE_EDGE") and len(c.points_3d) >= 2
    ]
    if barriers:
        starts = np.concatenate([c.points_3d[:-1] for c in barriers])
        ends = np.concatenate([c.points_3d[1:] for c in barriers])
        roles = np.concatenate(
            [np.full(len(c.points_3d) - 1, c.physical_role == "OPEN_TRIM_RIM") for c in barriers]
        )
        tree = cKDTree((starts + ends) / 2)
        half_length = np.linalg.norm(ends - starts, axis=1).max() / 2
        width = np.median([c.width_world for c in barriers])

    def classify(e, xyz):
        mid = (xyz + np.roll(xyz, -1, axis=0)) / 2
        supported = np.zeros(len(mid), bool)
        rim = supported.copy()
        if barriers and len(e.gaussian_indices):
            points = cloud.means[e.gaussian_indices]
            local = cKDTree(points)
            neighbors = local.query(mid, k=list(range(1, min(5, len(points)) + 1)))[1]
            spacing = (
                np.median(local.query(points[neighbors], k=2)[0][..., 1], axis=1)
                if len(points) > 1
                else graph.stats.get("spacing", 0.0)
            )
            tol = np.broadcast_to(np.maximum(3 * spacing, 2.5 * width), (len(mid),))
            for j, ids in enumerate(tree.query_ball_point(mid, tol + half_length)):
                if not ids:
                    continue
                vec = ends[ids] - starts[ids]
                delta = mid[j] - starts[ids]
                t = np.clip(dot(delta, vec) / np.maximum(dot(vec, vec), 1e-30), 0, 1)
                distances = np.linalg.norm(delta - t[:, None] * vec, axis=1)
                best = distances.argmin()
                supported[j] = distances[best] <= tol[j]
                rim[j] = supported[j] and roles[ids[best]]
        return xyz, supported, rim

    result = {}
    for e in graph.entities:
        if e.archetype == SHELL:
            for j, xyz in shell_rings(e).items():
                result[e.entity_id, j] = classify(e, xyz)
        elif e.archetype not in (RESIDUAL, STEM):
            uv = boundary(e)
            xyz = e.local_origin + np.c_[uv, camber(e, uv)[0]] @ e.local_axes
            result[e.entity_id] = classify(e, xyz)
    return result


def segment_support(e, data, verified, strict=False):
    shared = data[4] >= 0
    if e.archetype == SHELL:
        rim = np.zeros(len(shared), bool)
        supported = shared.copy()
        sector = np.floor(np.mod(data[3], 2 * np.pi) * (128 / (2 * np.pi))).astype(int) % 128
        for j in np.unique(data[2][~shared]):
            rows = ~shared & (data[2] == j)
            supported[rows] = verified[e.entity_id, j][1][sector[rows]]
            rim[rows] = verified[e.entity_id, j][2][sector[rows]]
        return supported if strict else np.ones(len(shared), bool), rim
    _, ok, rim = verified[e.entity_id]
    j = np.where(shared, 0, data[2])
    return shared | ok[j], ~shared & rim[j]


def build_clamped_edge_anchored_cloud(
    cloud: GaussianCloud,
    graph: BRepEntityGraph,
    config: ClampConfig,
    *,
    frame_replacement=None,
    botanical_leaves=None,
) -> tuple[GaussianCloud, AnchorBundle, dict]:
    out = GaussianCloud(**{k: v.copy() for k, v in vars(cloud).items()})
    chunks, children = [], []
    sheet_constraints = []
    sheet_changed = 0
    stem_anchors = None
    total = len(cloud.means)
    band_count = violations = 0
    k, floor = config.clamp_kappa, config.sigma_min
    generic_graph = graph
    if botanical_leaves:
        from dataclasses import replace

        generic_graph = replace(
            graph, entities=[e for e in graph.entities if e.entity_id not in botanical_leaves]
        )
    verified = verified_segments(generic_graph, cloud)
    roles = config.role_differentiated
    generic_surfaces = any(
        e.archetype not in (RESIDUAL, STEM) and e.entity_id not in (botanical_leaves or {})
        for e in graph.entities
    )
    if roles and graph.curves and generic_surfaces:
        # Use the closest physical stroke as a veto against accidental trim
        # associations on veins, contours, and unsupported smooth surfaces.
        spacing = max(float(graph.stats.get("spacing", 0)), float(np.median(cloud.scales)), floor)
        samples, labels = [], []
        for curve in graph.curves:
            p = curve.points_3d
            counts = np.maximum(
                1, np.ceil(np.linalg.norm(np.diff(p, axis=0), axis=1) / spacing).astype(int)
            )
            segment = np.repeat(np.arange(len(counts)), counts)
            t = (np.arange(len(segment)) - np.repeat(np.cumsum(counts) - counts, counts)) / counts[
                segment
            ]
            pts = np.vstack((p[segment] + t[:, None] * (p[segment + 1] - p[segment]), p[-1]))
            samples.append(pts)
            labels.append(
                np.full(
                    len(pts),
                    {"OPEN_TRIM_RIM": 1, "SHARP_CREASE_EDGE": 2}.get(curve.physical_role, 0),
                    np.int8,
                )
            )
        stroke_tree = cKDTree(np.vstack(samples))
        stroke_roles = np.concatenate(labels)
    all_points = cKDTree(cloud.means)
    opaque_groups = []
    if roles and generic_surfaces:
        # Bound every opaque 3-sigma ellipsoid by its circumsphere. Radius bins
        # keep an isolated large splat from expanding every neighborhood query.
        ids = np.flatnonzero(cloud.opacities >= 0.48)
        radii = 3 * cloud.scales.max(axis=1)
        bins = np.floor(np.log2(np.maximum(radii[ids], floor)))
        for bucket in np.unique(bins):
            group = ids[bins == bucket]
            opaque_groups.append((cKDTree(cloud.means[group]), group, radii[group].max()))
    for e in graph.entities:
        leaf = botanical_leaves.get(e.entity_id) if botanical_leaves else None
        if e.archetype == RESIDUAL and leaf is None:
            continue
        if e.archetype == STEM:
            from .stem.stem_gaussian_clamping import build_anchors

            protected = np.ones(len(cloud.means), bool)
            protected[e.gaussian_indices] = False
            stem_anchors = a = build_anchors(cloud_rows(cloud), e.stem_graph.model(), protected)
            idx = a.ids
            if not np.array_equal(np.sort(e.gaussian_indices), idx):
                raise ValueError("Stem ownership differs from cylindrical binding")
            k = config.kappa_stem if roles else config.clamp_kappa
            inside = a.clearance > 0
            clamp = inside & (a.sigma > k * a.clearance)
            fixed = idx[clamp]
            tangent = unit(np.diff(a.chart_ends[a.edge_id], axis=1)[:, 0])
            if len(fixed):
                rot = Rotation.from_quat(cloud.quats_wxyz[fixed][:, [1, 2, 3, 0]]).as_matrix()
                args = cloud.scales[fixed], rot, a.normal[clamp], 0.99999 * k * a.clearance[clamp]
                if frame_replacement is None:
                    widths, axes = congruence_scales_rotation(*args)
                else:
                    widths, axes = frame_replacement(
                        *args, tangent[clamp], np.cross(tangent[clamp], a.normal[clamp])
                    )
                out.scales[fixed] = widths
                out.quats_wxyz[fixed] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
                refresh(out, fixed)
            blank = np.zeros(len(idx), bool)
            chunks.append(
                EntityKernelAnchor(
                    idx,
                    idx,
                    np.full(len(idx), e.entity_id),
                    np.column_stack(
                        (a.s_t, a.theta_bishop, a.rho_norm, a.source_edge_id, a.cap_overhang)
                    ),
                    np.zeros((len(idx), 48), "f"),
                    a.edge_id,
                    a.s_t,
                    np.full(len(idx), -1),
                    a.clearance,
                    tangent,
                    a.normal,
                    np.cross(tangent, a.normal),
                    a.sigma,
                    clamp,
                    ~inside,
                    blank.copy(),
                    blank.copy(),
                    blank.copy(),
                    blank.copy(),
                    blank.copy(),
                    inside,
                    np.full(len(idx), k) if roles else None,
                    blank.copy() if roles else None,
                )
            )
            band_count += inside.sum()
            violations += clamp.sum()
            continue
        seams = () if leaf else entity_creases(graph, e, verified_only=roles)
        margin = leaf.loop if leaf else None

        for src in np.array_split(
            e.gaussian_indices, max(1, int(np.ceil(len(e.gaussian_indices) / 768)))
        ):
            x = cloud.means[src].copy()
            data = chart(e, x, seams, margin=margin)
            d, T, N, n = data[5:]
            raw = spread(cloud, src, N)
            scale = np.median(cloud.scales[src], axis=1)
            if leaf:
                supported, band, clamp, center, halo, split = leaf.classify(cloud, src, data, raw, scale, floor)
                rim = supported
                k = np.full(len(src), config.kappa_leaf)
            else:
                supported, rim = segment_support(e, data, verified, roles)
                if roles and graph.curves:
                    dist, nearest = stroke_tree.query(x)
                    supported &= (dist <= 2.25 * spacing) & (stroke_roles[nearest] == np.where(rim, 1, 2))
                    rim &= supported
                k = (
                    np.where(rim, config.kappa_rim, config.kappa_crease)
                    if roles
                    else np.full(len(d), config.clamp_kappa)
                )
                band = supported & (d > 0) & (d < np.where(roles & ~rim, 1.85, 3.0) * raw)
                band_count += band.sum()
                clamp = band & (raw > k * d)
                violations += clamp.sum()
                center = supported & (d <= 0) & (d >= -1.2 * scale) & (cloud.opacities[src] >= 0.45)
                halo = (
                    rim
                    & (d < (-0.35 if roles else -0.5) * scale)
                    & (d >= -3 * raw)
                    & (cloud.opacities[src] < (0.48 if roles else 0.45))
                )
                candidates = np.flatnonzero(halo)
                for i, neighbors in zip(
                    candidates, all_points.query_ball_point(x[candidates], 1.5 * scale[candidates])
                ):
                    halo[i] = not np.any(graph.gaussian_entity_ids[neighbors] != e.entity_id)
                if roles:
                    for tree, group, max_radius in opaque_groups:
                        candidates = np.flatnonzero(halo)
                        radius = radii[src[candidates]]
                        for i, hits in zip(
                            candidates, tree.query_ball_point(x[candidates], radius + max_radius)
                        ):
                            neighbors = group[hits]
                            neighbors = neighbors[graph.gaussian_entity_ids[neighbors] != e.entity_id]
                            distances = np.linalg.norm(x[i] - cloud.means[neighbors], axis=1)
                            halo[i] = not (distances <= radii[src[i]] + radii[neighbors]).any()
                split = (
                    clamp
                    & (raw > (np.where(rim, 1.55, 2.20) if roles else 1.65) * k * np.maximum(d, floor))
                    & (d < np.where(roles & rim, 1.25, 1.2) * raw)
                    & (cloud.opacities[src] > 0.12)
                )
            band_count += band.sum()
            violations += clamp.sum()
            parent = np.flatnonzero(split)
            d1 = np.maximum.reduce(
                [
                    0.55 * d[parent],
                    np.minimum(d[parent], 0.30 * raw[parent]),
                    4 * floor / k[parent],
                ]
            )
            d2 = d[parent] + 0.35 * raw[parent]
            positions = []
            accept = d1 <= d[parent]
            for target in (d1, d2):
                trial = (x[parent] + (target - d[parent])[:, None] * N[parent]).astype(x.dtype)
                positions.append(trial)
                if len(parent):
                    updated = chart(e, trial, seams, margin=margin)
                    accept &= updated[5] >= 0.8 * target
                    if leaf:
                        accept &= leaf.available(trial)
                    else:
                        accept &= segment_support(e, updated, verified, roles)[0]
                    if roles and not leaf:
                        accept &= segment_support(e, updated, verified, True)[1] == rim[parent]
                    if e.archetype != SHELL:
                        loop = margin if leaf else boundary(e)
                        starts, ends = loop, np.roll(loop, -1, axis=0)
                        if seams:
                            starts = np.vstack(
                                (starts, (seams[0] - e.local_origin) @ e.local_axes[:2].T)
                            )
                            ends = np.vstack((ends, (seams[1] - e.local_origin) @ e.local_axes[:2].T))
                        origin = (x[parent] - e.local_origin) @ e.local_axes[:2].T
                        ray = ((trial - x[parent]) @ e.local_axes[:2].T)[:, None]
                        edge = ends - starts
                        delta = starts - origin[:, None]
                        det = cross2(ray, edge)
                        det = np.where(abs(det) > 1e-20, det, np.inf)
                        t, u = cross2(delta, edge) / det, cross2(delta, ray) / det
                        accept &= ~((t > 0) & (t <= 1) & (u >= 0) & (u <= 1)).any(1)
            split[parent] = accept
            parent = parent[accept]
            row = np.r_[np.arange(len(src)), parent]
            extra = len(parent)
            idx = np.r_[src, np.arange(total, total + extra)]
            total += extra
            ribbon = np.r_[split, np.zeros(extra, bool)]
            src = src[row]
            x = x[row]
            if extra:
                x[parent] = positions[0][accept]
                x[len(split) :] = positions[1][accept]
            final = [v[row].copy() for v in data]
            moved = split[row]
            if moved.any():
                for old, new in zip(final, chart(e, x[moved], seams, margin=margin)):
                    old[moved] = new
            d, T, N, n = final[5:]
            active = (clamp | center)[row]
            halo = halo[row]
            block = GaussianCloud(**{key: v[src].copy() for key, v in vars(cloud).items()})
            block.means[:] = x
            fixed = active
            if fixed.any():
                ids = src[fixed]
                original = Rotation.from_quat(cloud.quats_wxyz[ids][:, [1, 2, 3, 0]]).as_matrix()
                cap = np.where(
                    center[row],
                    (0.42 if leaf else np.where(roles & ~rim[row], 0.78, 0.65)) * raw[row],
                    k[row] * d * (0.99998 if roles else 1.0),
                )
                args = cloud.scales[ids], original, N[fixed], cap[fixed]
                if frame_replacement is None:
                    widths, axes = congruence_scales_rotation(*args)
                else:
                    widths, axes = frame_replacement(*args, T[fixed], n[fixed])
                block.scales[fixed] = widths
                block.quats_wxyz[fixed] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
            if leaf:
                rows = np.flatnonzero((band | center)[row])
                constraint, changed = leaf.apply_sheet(block, idx, rows, d, n)
                active[changed] = True
                sheet_changed += len(changed)
                sheet_constraints.append(constraint)
            block.opacities[halo] *= 0.08 if leaf else (0.14 if roles else 0.25)
            if active.any():
                refresh(block, np.flatnonzero(active))
            if extra:
                # Match the parent's optical depth on the retained side of the
                # boundary with a two-column least-squares fit in the normal direction.
                parent = np.flatnonzero(split)
                child = np.arange(len(split), len(row))
                raw_width = raw[parent]
                original_distance = data[5][parent]
                taps = np.maximum(
                    0, original_distance[:, None] + raw_width[:, None] * np.linspace(-2, 2, 17)
                )

                def footprint(center, width):
                    return np.exp(
                        -0.5 * ((taps - center[:, None]) / np.maximum(width[:, None], floor)) ** 2
                    )

                u = footprint(d[parent], spread(block, parent, N[parent]))
                v = footprint(d[child], spread(block, child, N[child]))
                target = footprint(original_distance, raw_width)
                uu, vv, uv = dot(u, u) + 0.05, dot(v, v) + 0.05, dot(u, v)
                ut, vt = dot(u, target) + 0.05, dot(v, target) + 0.05
                det = uu * vv - uv * uv
                weights = np.stack([(vv * ut - uv * vt) / det, (uu * vt - uv * ut) / det])
                depth = -np.log1p(-block.opacities[parent].astype(float))
                blend = -np.expm1(-np.clip(weights, 0.35, 2.5) * depth)
                block.opacities[parent], block.opacities[child] = np.clip(blend, 1e-12, 1 - 1e-7)
                children.append({name: v[len(split) :] for name, v in vars(block).items()})
            for name, v in vars(block).items():
                getattr(out, name)[idx[: len(split)]] = v[: len(split)]
            chunks.append(
                EntityKernelAnchor(
                    idx,
                    src,
                    np.full(len(idx), e.entity_id),
                    *final,
                    raw[row],
                    active,
                    d <= 0,
                    ribbon,
                    halo,
                    supported[row],
                    band[row],
                    center[row],
                    np.zeros(len(idx), bool),
                    k[row] if roles else None,
                    rim[row] if roles else None,
                )
            )
    for name, v in vars(out).copy().items():
        setattr(out, name, np.concatenate([v] + [b[name] for b in children]))

    def concatenate(f):
        if f.name in ("kappa_row", "open_rim") and not roles:
            return None
        if chunks and f.name == "mvc":
            width = max(c.mvc.shape[1] for c in chunks)
            return np.concatenate([np.pad(c.mvc, ((0, 0), (0, width - c.mvc.shape[1]))) for c in chunks])
        if chunks:
            return np.concatenate([getattr(c, f.name) for c in chunks])
        # Residual-only scenes have no intrinsic charts.
        if f.name in ("intrinsic", "mvc"):
            return np.empty((0, 5 if f.name == "intrinsic" else 48))
        if f.name.endswith("_3d"):
            return np.empty((0, 3))
        if f.name in ("indices", "source_indices", "entity_id", "edge_idx", "crease_id"):
            return np.empty(0, int)
        return np.empty(
            0, float if f.name in ("edge_t", "d_perp", "sigma_perp_raw", "kappa_row") else bool
        )

    a = EntityKernelAnchor(**{f.name: concatenate(f) for f in fields(EntityKernelAnchor)})
    bundle = AnchorBundle(a, config.clamp_kappa, floor, stem_anchors)
    if sheet_constraints:
        bundle.additional_constraints = (
            tuple(np.concatenate(parts) for parts in zip(*sheet_constraints)),
        )
        center = a.edge_centerline & np.isin(a.entity_id, list(botanical_leaves))
        bundle.additional_constraints += (
            (a.indices[center], a.inward_normal_3d[center], 0.42 * a.sigma_perp_raw[center]),
        )
    if roles:
        certify_ply_constraints(out, bundle)
    count = audit(out, bundle)
    if count:
        raise AssertionError(f"{count} covariance violations")
    return (
        out,
        bundle,
        dict(
            raw_violation_rate=float(violations / max(1, band_count)),
            sheet_thickness_clamped_rows=sheet_changed,
            raw_band_count=int(band_count),
            clamped_violation_rate=0.0,
            curve_anchored_violation_rate=count / max(1, int(a.curve_anchored_mask.sum())),
            curve_anchored_rows=int(a.curve_anchored_mask.sum()),
            curve_anchored_frozen_rows=int((a.curve_anchored_mask & ~a.clamped).sum()),
            frozen_rows=total - int((a.clamped | a.halo).sum()),
            edge_centerline_sharpened_rows=int(a.edge_centerline.sum()),
            halo_attenuated_rows=int(a.halo.sum()),
            unclipped_overhang_rows=int((a.exterior_residual & ~a.clamped & ~a.halo).sum()),
            stem_rows=len(stem_anchors.ids) if stem_anchors else 0,
            stem_interior_rows=int(a.radial_mask.sum()),
            stem_violation_rate=0.0,
            surface_rows=len(a.indices) - (len(stem_anchors.ids) if stem_anchors else 0),
            exterior_residual=int(a.exterior_residual.sum()),
            clamped_rows=int(a.clamped.sum()),
            ribbons=int(a.ribbon.sum()),
        ),
    )


def image_ssim(pred, target):
    """Valid-window Gaussian-weighted SSIM on unit-range channel-first images."""
    x = torch.arange(-5, 6, device=pred.device, dtype=pred.dtype)
    g = torch.softmax(-x.square() / 4.5, dim=0)
    kernel = (g[:, None] * g).expand(3, 1, 11, 11).contiguous()

    def smooth(im):
        return F.conv2d(im[None], kernel, groups=3)[0]

    a, b = smooth(pred), smooth(target)
    return (
        ((2 * a * b + 0.0001) * (2 * (smooth(pred * target) - a * b) + 0.0009))
        / (
            (a.square() + b.square() + 0.0001)
            * (smooth(pred.square()) - a.square() + smooth(target.square()) - b.square() + 0.0009)
        )
    ).mean()


def refine_clamped_cloud_gpu(
    cloud: GaussianCloud,
    bundle: AnchorBundle,
    train_views,
    config: ClampConfig,
    has_silhouette: bool = True,
    *, botanical=False,
):
    from .scene_loader import rasterizer_for_view

    validate_training(train_views)
    if not train_views:
        raise ValueError("Training views required")

    def gpu(v):
        return torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device="cuda")

    a = bundle.anchors
    editable = a.clamped.copy()
    if a.halo is not None:
        editable |= a.halo
    idx = a.indices[editable]
    if not len(idx):
        return cloud, []
    ids = torch.as_tensor(idx, device="cuda", dtype=torch.long)
    ribbon = a.clamped if a.ribbon is None else a.ribbon
    # Both M2 children are parameterized in the local boundary frame.
    ribbon = ribbon | (a.indices != a.source_indices)
    if a.radial_mask is not None:
        ribbon |= a.radial_mask & a.clamped
    if config.role_differentiated or config.steps >= 80:
        ribbon |= a.clamped & a.constraint_mask
    ribbons = a.indices[ribbon]
    rid = torch.as_tensor(ribbons, device="cuda", dtype=torch.long)
    xyz, cov, sh = map(gpu, (cloud.means, cloud.cov6, cloud.shs))
    opacity = gpu(cloud.opacities).reshape(-1, 1)
    cap = gpu(a.d_perp[ribbon] * row_kappa(bundle, ribbon))
    floor = torch.minimum(cap * 0.25, torch.full_like(cap, bundle.sigma_min))
    z = torch.nn.Parameter(torch.full_like(cap, 3.9))
    axes = (
        Rotation.from_quat(cloud.quats_wxyz[ribbons][:, [1, 2, 3, 0]]).as_matrix()
        if len(ribbons)
        else np.empty((0, 3, 3))
    )
    frame = gpu(
        np.stack(
            [a.edge_tangent_3d[ribbon], a.inward_normal_3d[ribbon], a.surface_normal_3d[ribbon]], axis=2
        )
    )
    factor = frame.transpose(1, 2) @ gpu(axes * cloud.scales[ribbons, None, :])
    lengths = torch.linalg.vector_norm(factor, dim=2)
    directions = F.normalize(factor, dim=2, eps=1e-20)
    ribbon_shape = torch.nn.Parameter(torch.zeros((len(ribbons), 2), device="cuda"))
    compensator = gpu((a.indices != a.source_indices)[ribbon])[:, None, None]
    tilt = torch.nn.Parameter(torch.zeros_like(factor))
    color_ids = torch.as_tensor(a.indices[a.clamped], device="cuda", dtype=torch.long)
    dc = torch.nn.Parameter(sh[color_ids, 0].clone())
    advanced = config.role_differentiated or config.steps >= 80
    sh1_initial = sh[color_ids, 1:4].clone()
    sh1 = torch.nn.Parameter(sh1_initial.clone())
    fringe = (
        torch.as_tensor(a.halo[editable] & a.open_rim[editable], device="cuda") if botanical else None
    )
    if botanical:
        sheet_ids, _, sheet_caps = bundle.additional_constraints[0]
        limits = np.full(len(cloud.means), np.inf)
        limits[sheet_ids] = sheet_caps
        thickness = gpu(limits[ribbons])
    alpha = torch.nn.Parameter(opacity[ids].clone())
    opt = torch.optim.Adam(
        [
            dict(params=[z, ribbon_shape, tilt], lr=0.035),
            dict(params=[dc, sh1], lr=0.035),
            dict(params=[alpha], lr=0.02),
        ],
        eps=1e-12,
    )
    steps = max(config.steps, 80) if config.role_differentiated else config.steps
    schedule = (
        torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: 0.56 + 0.44 * np.cos(np.pi * i / max(1, steps - 1))
        )
        if advanced
        else None
    )
    views = [
        (rasterizer_for_view(v), gpu(v.rgb).permute(2, 0, 1), gpu(v.alpha).squeeze())
        for v in train_views
    ]

    rim_masks = []
    if advanced and has_silhouette and a.open_rim is not None:
        from .edge_roles import project

        rim_points = cloud.means[a.indices[a.open_rim & editable]]
        for v in train_views:
            uv, depth = project(rim_points, v)
            xy = np.rint(uv).astype(int)
            inside = (depth > 0) & (xy >= 0).all(1) & (xy < [v.width, v.height]).all(1)
            x, y = xy[inside].T
            seen = abs(v.front_depth[y, x] - depth[inside]) < 0.035 * depth[inside]
            mask = np.zeros((v.height, v.width), "f")
            mask[y[seen], x[seen]] = 1
            rim_masks.append(F.max_pool2d(gpu(mask)[None, None], 7, 1, 3)[0, 0])

    def params():
        # The row norms of this square root are the three frame-axis spreads.
        # Change compensator correlations without changing its hard inward cap.
        tn = lengths[:, ::2] * torch.exp(np.log(1.8) * ribbon_shape.tanh())
        inward = floor + (torch.minimum(cap, lengths[:, 1]) - floor) * z.sigmoid()
        normal = torch.minimum(tn[:, 1], thickness) if botanical else tn[:, 1]
        widths = torch.stack((tn[:, 0], inward, normal), dim=1)
        direction = F.normalize(directions + compensator * 0.35 * tilt.tanh(), dim=2, eps=1e-20)
        return frame @ (widths[:, :, None] * direction)

    def view_loss(index):
        render, target, mask = views[index]
        factor = params()
        covariance = factor @ factor.transpose(1, 2)
        packed = covariance[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
        coeff = sh.clone()
        coeff[color_ids, 0] = dc
        if advanced:
            coeff[color_ids, 1:4] = sh1
        out = render(
            means3D=xyz,
            means2D=torch.zeros_like(xyz),
            shs=coeff,
            cov3D_precomp=cov.index_copy(0, rid, packed),
            opacities=opacity.index_copy(0, ids, alpha),
        )
        rgb = out[0].clamp(0, 1)
        loss = 0.8 * (rgb - target).abs().mean() + 0.2 * (1 - image_ssim(rgb, target))
        if advanced and len(color_ids):
            loss = loss + 1e-3 * (sh1 - sh1_initial).square().mean()
        if has_silhouette:
            rendered_alpha = out[4].squeeze()
            loss = loss + 0.15 * (rendered_alpha - mask).abs().mean()
            if rim_masks:
                fringe = (
                    rim_masks[index] * (mask < 0.08) * (rendered_alpha > 0.08) * (rendered_alpha < 0.85)
                )
                loss = loss + 0.002 * (fringe * rendered_alpha).sum() / fringe.sum().clamp_min(1)
            if botanical:
                band = (mask > 0.06) & (mask < 0.92) & rim_masks[index].bool()
                loss = loss + config.lambda_crisp * (
                    band * rendered_alpha * (1 - rendered_alpha)
                ).sum() / band.sum().clamp_min(1)
                core = mask > 0.88
                loss = loss + 0.5 * (core * F.relu(0.95 - rendered_alpha)).sum() / core.sum().clamp_min(
                    1
                )
            opaque = mask > 0.85
            loss = loss + 0.005 * ((1 - rendered_alpha) * opaque).sum() / opaque.sum().clamp_min(1)
        if len(ribbons):
            loss = loss + 0.0001 * z.sigmoid().mean()
        return loss

    losses = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        batch = np.unique((step + np.arange(min(8, len(views))) * max(1, len(views) // 8)) % len(views))
        batch_loss = 0.0
        for view_index in batch:
            loss = view_loss(view_index) / len(batch)
            loss.backward()
            batch_loss += float(loss.detach())
        if botanical:
            if not np.isfinite(batch_loss):
                raise FloatingPointError("Nonfinite training render loss")
            # The rasterizer can return undefined derivatives for subpixel,
            # nearly singular projections. Keep those parameter components fixed.
            for group in opt.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.nan_to_num_(nan=0, posinf=0, neginf=0)
        opt.step()
        if schedule is not None:
            schedule.step()
        with torch.no_grad():
            alpha.clamp_(1e-10, 1 - 1e-7)
            if botanical:
                alpha[fringe] = alpha[fringe].clamp_max(0.13999)
        losses.append(batch_loss)
    with torch.no_grad():
        if len(ribbons):
            axes, widths, _ = np.linalg.svd(params().cpu().numpy().astype(float))
            axes[:, :, -1] *= np.sign(np.linalg.det(axes))[:, None]
            cloud.scales[ribbons] = widths
            cloud.quats_wxyz[ribbons] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
        if advanced:
            cloud.shs[a.indices[a.clamped], 1:4] = sh1.cpu().numpy()
        cloud.shs[a.indices[a.clamped], 0] = dc.cpu().numpy()
        cloud.opacities[idx] = alpha.cpu().numpy().ravel().clip(1e-12, 1 - 1e-7)
    changed = GaussianCloud(**{key: value[idx].copy() for key, value in vars(cloud).items()})
    stabilize_ply_parameters(changed)
    cloud.opacities[idx] = changed.opacities
    geometry = a.clamped[editable]
    for key in ("scales", "quats_wxyz"):
        getattr(cloud, key)[idx[geometry]] = getattr(changed, key)[geometry]
    refresh(cloud, idx[geometry])
    enforce_additional_constraints(cloud, bundle)
    certify_ply_constraints(cloud, bundle)
    return cloud, losses


def certify_ply_constraints(cloud, bundle):
    """Account for the float32 quaternion and log-scale actually read from the PLY.

    Extremely thin splats can rotate by an appreciable fraction of their
    inward width when encoded. Correct only offending editable rows.
    """
    a = bundle.anchors
    use = a.constraint_mask & a.clamped
    constraints = [(a.indices[use], a.inward_normal_3d[use], row_kappa(bundle, use) * a.d_perp[use])]
    for ids, normals, caps in constraints + list(bundle.additional_constraints):
        if not len(ids):
            continue
        q = cloud.quats_wxyz[ids].astype("f")
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        rotation = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        local = np.einsum("nij,ni->nj", rotation, normals)
        scales = np.exp(np.log(cloud.scales[ids]).astype("f"))
        sigma = np.linalg.norm(scales * local, axis=1)
        if a.kappa_row is not None:
            sigma = np.maximum(sigma, spread(cloud, ids, normals))
            bad = sigma > caps
            if bad.any():
                cloud.scales[ids[bad]] *= (0.99995 * caps[bad] / sigma[bad])[:, None]
                refresh(cloud, ids[bad])
            continue
        excess = sigma > caps
        if excess.any():
            bad = ids[excess]
            corrected = GaussianCloud(**{k: v[bad].copy() for k, v in vars(cloud).items()})
            corrected.scales *= (0.99998 * caps[excess] / sigma[excess])[:, None]
            stabilize_ply_parameters(corrected)
            cloud.scales[bad] = corrected.scales
            refresh(cloud, bad)
