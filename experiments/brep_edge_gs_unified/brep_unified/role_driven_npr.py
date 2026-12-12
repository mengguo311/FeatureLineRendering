"""Role-specific object-space pigments and view-conditioned Gaussian ribbons."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .cross_domain_npr import compute_voxel_light_field_gpu
from .edge_roles import project, pixels
from .schema_and_io import (
    GaussianCloud,
    RIM,
    CREASE,
    GENERATOR,
    TEXTURE,
    ROLES,
    SHELL,
    PATCH,
    RESIDUAL,
)
from .unified_clamping import unit, dot, refresh, spread, enforce_additional_constraints
from .unified_editor import _rotation, _set_factor, clamp_rows


@dataclass(frozen=True)
class RoleStrokeStyle:
    enabled: bool
    px_width: float
    color_rgb: tuple[float, float, float]
    opacity: float
    taper_free_ends: bool = False
    curvature_swell: float = 0.0
    min_arc_ratio: float = 0.0
    depth_bias_factor: float = 0.65

    def __post_init__(self):
        if not 0 <= self.opacity <= 0.98:
            raise ValueError("Stroke opacity must be between zero and 0.98")
        if not np.isfinite(self.px_width) or self.px_width < 0:
            raise ValueError("Stroke width must be finite and nonnegative")


@dataclass(frozen=True)
class RoleNPRPreset:
    surface: str
    background: tuple[float, float, float]
    roles: dict[str, RoleStrokeStyle]


def _preset(surface, paper, rows):
    return RoleNPRPreset(
        surface,
        paper,
        {
            role: RoleStrokeStyle(width > 0, width, color, alpha, taper, swell)
            for role, (width, color, alpha, taper, swell) in zip(ROLES, rows)
        },
    )


ROLE_NPR_PRESETS = {
    "technical_pen_blueprint": _preset(
        "cel",
        (0.97, 0.975, 0.985),
        [
            (1.65, (0.06, 0.07, 0.10), 0.96, False, 0),
            (1.15, (0.16, 0.22, 0.34), 0.90, False, 0),
            (1.45, (0.10, 0.12, 0.17), 0.92, False, 0),
            (0.68, (0.30, 0.34, 0.40), 0.48, True, 0),
        ],
    ),
    "botanical_scientific_plate": _preset(
        "wash",
        (0.975, 0.955, 0.905),
        [
            (1.55, (0.15, 0.09, 0.06), 0.94, True, 0.14),
            (1.05, (0.24, 0.16, 0.10), 0.84, True, 0.08),
            (1.35, (0.17, 0.11, 0.07), 0.90, True, 0.14),
            (0.78, (0.25, 0.28, 0.15), 0.58, True, 0.10),
        ],
    ),
    "sumi_e_minimalist_ink": _preset(
        "sumi",
        (0.955, 0.945, 0.920),
        [
            (2.05, (0.04, 0.04, 0.05), 0.97, True, 0.30),
            (1.15, (0.12, 0.12, 0.14), 0.86, True, 0.12),
            (1.70, (0.05, 0.05, 0.06), 0.94, True, 0.24),
            (0, (0.29, 0.28, 0.27), 0, False, 0),
        ],
    ),
    "boundary_clamped_impasto": _preset(
        "oil",
        (0.94, 0.935, 0.91),
        [
            (1.10, (0.16, 0.10, 0.07), 0.72, True, 0.10),
            (0.95, (0.23, 0.16, 0.12), 0.68, True, 0),
            (0.92, (0.20, 0.14, 0.11), 0.60, True, 0.08),
            (0, (0.36, 0.32, 0.22), 0, False, 0),
        ],
    ),
}


def _style(spec, overrides=None):
    p = ROLE_NPR_PRESETS[spec] if isinstance(spec, str) else spec
    roles = p.roles.copy()
    for r, enabled in (overrides or {}).items():
        roles[r] = replace(roles[r], enabled=enabled)
    return replace(p, roles=roles)


def _cloud(pos, tangent, sight, width, ds, opacity, style):
    side = np.cross(sight, tangent)
    singular = np.linalg.norm(side, axis=1) < 1e-7
    side[singular] = np.cross(tangent[singular], np.eye(3)[abs(tangent[singular]).argmin(1)])
    side = unit(side)
    frame = np.stack([tangent, side, np.cross(tangent, side)], axis=2)
    n = len(pos)
    sh = np.zeros((n, 16, 3), "f")
    sh[:, 0] = (np.array(style.color_rgb) - 0.5) / 0.28209479
    cloud = GaussianCloud(
        pos.astype("f"),
        np.stack([0.75 * ds, 0.5 * width, 0.22 * width], 1).astype("f"),
        Rotation.from_matrix(frame).as_quat()[:, [3, 0, 1, 2]].astype("f"),
        np.empty((n, 6), "f"),
        np.empty((n, 3), "f"),
        opacity.astype("f"),
        np.empty((n, 3), "f"),
        sh,
    )
    refresh(cloud, np.arange(n))
    return cloud


def calibrate_texture_gate(curves, preset, reference, budget=73000):
    """Reserve the structural ribbons first, then set a fixed decorative length gate.

    The reference pose stays fixed for an entire orbit. The live limb count and
    perspective changes can move the final count slightly above the target.
    """
    p = _style(preset)
    texture = p.roles[TEXTURE]
    if not texture.enabled or not curves:
        return p
    structural = 0
    decorative = []
    for c in curves:
        style = p.roles[c.physical_role]
        if not style.enabled or len(c.points_3d) < 2:
            continue
        arc = np.linalg.norm(np.diff(c.points_3d, axis=0), axis=1).sum()
        ref = c.width_world
        pixel = _depth((c.points_3d[0] + c.points_3d[-1]) * 0.5, reference) / np.sqrt(
            reference.fx * reference.fy
        )
        width = np.clip(style.px_width * pixel, 0.45 * ref, 3.8 * ref)
        count = 1 + np.ceil(arc / max(0.75 * width, 1e-12))
        if c.physical_role == TEXTURE:
            decorative.append((arc / max(ref, 1e-12), count))
        else:
            structural += count
    cutoff = texture.min_arc_ratio
    for ratio, count in sorted(decorative, reverse=True):
        structural += count
        if structural > budget:
            cutoff = max(cutoff, ratio + 1e-8)
            break
    return replace(p, roles={**p.roles, TEXTURE: replace(texture, min_arc_ratio=cutoff)})


def _depth(p, view):
    return p @ view.w2c[2, :3] + view.w2c[2, 3]


def _ribbons(paths, widths, ends, style, role, view, calibration, cloud, rail=False):
    """Batch independent arc-length interpolants in disjoint parameter intervals."""
    if not paths:
        return
    p = np.concatenate(paths).astype(float)
    start = np.cumsum([0] + [len(path) for path in paths[:-1]])
    delta = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)
    delta[start] = 0
    arc = np.cumsum(delta)
    stop = np.r_[start[1:] - 1, len(p) - 1]
    length = arc[stop] - arc[start]
    middle = (p[start] + p[stop]) * 0.5
    ref = np.array(widths)
    pixel = np.maximum(_depth(middle, view), 0) / np.sqrt(view.fx * view.fy) if view else calibration
    width = np.clip(style.px_width * (ref if pixel is None else pixel), 0.45 * ref, 3.8 * ref)
    count = 1 + np.ceil(length / np.maximum(0.75 * width, 1e-12)).astype(int)
    count[(length <= np.maximum(1e-10, style.min_arc_ratio * ref)) | (width <= 0)] = 0
    if not count.any():
        return
    row = np.repeat(np.arange(len(paths)), count)
    u = (np.arange(len(row)) - (np.cumsum(count) - count)[row]) / (count[row] - 1)
    # A unit gap prevents endpoint interpolation across adjacent paths.
    knots = arc + np.repeat(np.arange(len(paths)), stop - start + 1)
    s = knots[start[row]] + u * length[row]
    idx = np.minimum(np.searchsorted(knots, s, side="right") - 1, stop[row] - 1)
    t = unit(p[idx + 1] - p[idx])
    pos = p[idx] + (s - knots[idx])[:, None] * t
    tangent = unit(np.gradient(pos, axis=0))
    first, last = u == 0, u == 1
    tangent[first] = unit(pos[np.flatnonzero(first) + 1] - pos[first])
    tangent[last] = unit(pos[last] - pos[np.flatnonzero(last) - 1])
    bad = np.linalg.norm(tangent, axis=1) < 0.5
    tangent[bad] = t[bad]
    width = width[row]
    if style.taper_free_ends:
        a, b = np.asarray(ends)[row].T
        phase = np.clip(np.minimum(np.where(a < 0, u, 1), np.where(b < 0, 1 - u, 1)) / 0.15, 0, 1)
        width *= 0.28 + 0.72 * phase**2 * (3 - 2 * phase)
    turn = np.linalg.norm(tangent - np.roll(tangent, 1, axis=0), axis=1).clip(0, 1)
    turn[first | last] = 0
    width *= 1 + style.curvature_swell * turn
    opacity = np.full(len(row), style.opacity)
    if view:
        sight = unit(view.cam_center - pos)
        if role == GENERATOR:
            grazing = np.linalg.norm(np.cross(tangent, sight), axis=1)
            opacity *= np.clip(grazing / 0.25, 0, 1) ** 2 if rail else 0.55 + 0.45 * grazing
        bias = np.minimum(style.depth_bias_factor * width, 0.0035 * np.maximum(_depth(pos, view), 0))
    else:
        near = cKDTree(cloud.means).query(pos)[1]
        sight = unit(cloud.surfel_normals[near])
        # Covariance eigenvectors have unsigned axes. Choose the exterior-facing
        # half-space for the normal bias when no camera can resolve its sign.
        radial = pos - np.median(cloud.means, axis=0)
        sight *= np.where(dot(sight, radial) < 0, -1, 1)[:, None]
        bias = style.depth_bias_factor * width
    return _cloud(
        pos + bias[:, None] * sight,
        tangent,
        sight,
        width,
        length[row] / (count[row] - 1),
        opacity,
        style,
    )


def build_role_ribbon_splats(
    cloud, v06_curves, junctions_3d, style_spec, view=None, train_views=(), role_overrides=None
):
    """Return one GaussianCloud per emitted role, preserving stored asset order."""
    preset = _style(style_spec, role_overrides)
    calibration = None
    if view is None and train_views:
        center = np.median(cloud.means, axis=0)
        calibration = np.median([_depth(center, v) / np.sqrt(v.fx * v.fy) for v in train_views])
    result = {}
    for role, style in preset.roles.items():
        if not style.enabled or style.px_width <= 0:
            continue
        paths, widths, ends = [], [], []
        for c in v06_curves:
            if c.physical_role != role or len(c.points_3d) < 2:
                continue
            p = c.points_3d.copy()
            ids = c.junction_ids
            for end in (0, -1):
                if ids[end] >= 0:
                    p[end] = junctions_3d[ids[end]]
            p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
            if len(p) >= 2:
                paths.append(p)
                widths.append(c.width_world)
                ends.append(ids)
        block = _ribbons(paths, widths, ends, style, role, view, calibration, cloud)
        if block is not None:
            result[role] = block
    return result


def _join(blocks):
    return GaussianCloud(
        **{k: np.concatenate([getattr(c, k) for c in blocks]) for k in vars(blocks[0])}
    )


def curved_samples(cloud, graph):
    """Estimate local normal variation within each curved entity, ignoring normal sign."""
    samples, normals = [], []
    for e in graph.entities:
        if e.archetype not in (SHELL, PATCH, RESIDUAL):
            continue
        ids = e.gaussian_indices
        ids = ids[cloud.opacities[ids] > 0.35]
        if len(ids) < 12:
            continue
        x = cloud.means[ids]
        tree = cKDTree(x)
        n = cloud.surfel_normals[ids]
        for chunk in np.array_split(np.arange(len(x)), 1 + len(x) // 8192):
            nb = n[tree.query(x[chunk], k=12)[1]]
            align = np.einsum("nki,ni->nk", nb, n[chunk])
            smooth = unit((nb * np.where(align < 0, -1, 1)[:, :, None]).mean(1))
            agreement = abs(np.einsum("nki,ni->nk", nb, smooth))
            use = (agreement.min(1) > 0.80) & (agreement.mean(1) < 0.996)
            samples.append(ids[chunk[use]])
            normals.append(smooth[use])
    if not samples:
        return np.empty(0, int), np.empty((0, 3))
    return np.concatenate(samples), np.concatenate(normals)


def build_dynamic_contour_splats(cloud, graph, style_spec, view, samples=None, surface_depth=None):
    """Generate 3D limbs. An optional depth cache must match this cloud and pose."""
    style = _style(style_spec).roles[GENERATOR]
    blocks = []
    if view is None or not style.enabled or style.px_width <= 0:
        return blocks
    for e in graph.entities:
        stem = e.stem_graph
        if stem is None:
            continue
        nodes = stem.source_points(stem.node_xyz)
        primary = stem.edge_group == 1
        primary &= (_depth(nodes[stem.edge_nodes], view) > 0.01).any(axis=1)
        edges = stem.edge_nodes[primary]
        if not len(edges):
            continue
        tangent = unit(nodes[edges[:, 1]] - nodes[edges[:, 0]])
        # Average the unoriented tangent at degree-two joints before offsetting.
        axes = np.repeat(tangent[:, None, :], 2, axis=1)
        flat = edges.ravel()
        order = np.argsort(flat)
        _, start, counts = np.unique(flat[order], return_index=True, return_counts=True)
        a, b = order[start[counts == 2]], order[start[counts == 2] + 1]
        basis = axes.reshape(-1, 3)
        shared = unit(basis[a] + np.where(dot(basis[a], basis[b]) < 0, -1, 1)[:, None] * basis[b])
        basis[a] = basis[b] = shared
        across = unit(np.cross(axes, unit(view.cam_center - nodes[edges])))
        across[:, 1] *= np.where(dot(across[:, 0], across[:, 1]) < 0, -1, 1)[:, None]
        radius = stem.edge_radius[primary] / stem.normalization_scale
        offset = radius[:, :, None] * across
        width = style.px_width * np.maximum(_depth(nodes[edges].mean(1), view), 1e-6) / view.fx
        for sign in (-1, 1):
            ribbon = _ribbons(
                list(nodes[edges] + sign * offset),
                width,
                edges,
                style,
                GENERATOR,
                view,
                None,
                cloud,
                rail=True,
            )
            if ribbon is not None:
                blocks.append(ribbon)
    ids, n = curved_samples(cloud, graph) if samples is None else samples
    if len(ids):
        x = cloud.means[ids]
        uv, z = project(x, view)
        ij = pixels(uv, view)
        depth = surface_depth
        if depth is None:
            from .scene_loader import render_gaussian_cloud_gpu

            _, alpha, depth = render_gaussian_cloud_gpu(cloud, view, return_depth=True)
            depth = np.where(alpha > 0.4, depth, 0)
        jump = maximum_filter(depth, 5) - minimum_filter(depth, 5)
        sight = unit(view.cam_center - x)
        angle = abs(dot(n, sight))
        pixel = z / np.sqrt(view.fx * view.fy)
        use = (
            (angle < 0.24)
            & (z > 0)
            & (uv >= 0).all(1)
            & (uv < [view.width, view.height]).all(1)
            & (depth[ij] > 0)
            & (abs(depth[ij] - z) < 4 * pixel)
            & (jump[ij] > 6 * pixel)
        )
        if use.any():
            width = style.px_width * pixel[use]
            tangent = unit(np.cross(n[use], sight[use]))
            opacity = style.opacity * (1 - (angle[use] / 0.24) ** 2) * 0.82
            bias = np.minimum(style.depth_bias_factor * width, 0.0035 * z[use])
            blocks.append(
                _cloud(
                    x[use] + bias[:, None] * sight[use],
                    tangent,
                    sight[use],
                    width,
                    1.5 * width,
                    opacity,
                    style,
                )
            )
    return blocks


def barrier_geometry(cloud, curves, roles=(RIM, CREASE)):
    """Exact closest point over every selected polyline segment (libigl AABB tree)."""
    import igl

    paths = [c.points_3d for c in curves if c.physical_role in roles and len(c.points_3d) > 1]
    if not paths:
        return None
    p = np.concatenate(paths).astype(float)
    keep = np.ones(len(p), bool)
    keep[np.cumsum([len(path) for path in paths]) - 1] = False
    i = np.flatnonzero(keep)
    i = i[np.any(p[i + 1] != p[i], axis=1)]
    if not len(i):
        return None
    seg = np.stack([i, i + 1], axis=1)
    d2, idx, foot = igl.point_mesh_squared_distance(cloud.means.astype(float), p, seg)
    t = unit(p[i[idx] + 1] - p[i[idx]])
    return np.sqrt(np.atleast_1d(d2)), unit(cloud.means - foot), np.atleast_2d(t), p[seg]


def _contract(cloud, ids, normal, cap):
    bad = spread(cloud, ids, normal) > cap
    clamp_rows(cloud, ids[bad], normal[bad], cap[bad])


def barrier_excess(cloud, geometry, kappa):
    """Inspect all possibly intersecting segments, bounding pairs by principal radius."""
    distance, _, _, segments = geometry
    reach = cloud.scales.max(1) / kappa
    candidates = np.flatnonzero(distance <= reach)
    excess = np.zeros(len(reach))
    ratio = np.ones(len(reach))
    # Bin edges by length so a single long edge cannot inflate every search ball.
    length = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    bins = np.floor(np.log2(length)).astype(int)
    for group in np.unique(bins):
        a, b = segments[bins == group].transpose(1, 0, 2)
        direction = b - a
        length2 = dot(direction, direction)
        half = 0.5 * np.sqrt(length2.max())
        tree = cKDTree(0.5 * (a + b))
        for rows in np.array_split(candidates, 1 + len(candidates) // 256):
            hits = tree.query_ball_point(cloud.means[rows], reach[rows] + half)
            sizes = np.fromiter(map(len, hits), int, count=len(rows))
            if not sizes.any():
                continue
            ids = np.repeat(rows, sizes)
            seg = np.concatenate(hits).astype(int)
            offset = cloud.means[ids] - a[seg]
            fraction = np.clip(dot(offset, direction[seg]) / length2[seg], 0, 1)
            offset -= fraction[:, None] * direction[seg]
            d = np.linalg.norm(offset, axis=1)
            close = d <= reach[ids]
            ids, d, offset = ids[close], d[close], offset[close]
            if not len(ids):
                continue
            axis = unit(offset)
            sigma = spread(cloud, ids, axis)
            # On a centerline every positive transverse footprint intersects the line.
            sigma = np.where(d <= 1e-12, cloud.scales[ids].max(1), sigma)
            cap = np.maximum(kappa * d, 1e-12)
            np.maximum.at(excess, ids, sigma - cap)
            np.maximum.at(ratio, ids, sigma / cap)
    return excess, ratio


def _oil(cloud, bundle, barrier):
    a = bundle.anchors
    tangent = np.zeros_like(cloud.means) if barrier is None else barrier[2].copy()
    if barrier is None:
        tangent[a.indices] = a.edge_tangent_3d
    normal = unit(cloud.surfel_normals)
    t = unit(tangent - dot(tangent, normal)[:, None] * normal)
    for ids in np.array_split(np.arange(len(t)), 1 + len(t) // 20000):
        stretch = np.eye(3) + 0.65 * t[ids, :, None] * t[ids, None, :]
        _set_factor(cloud, ids, stretch @ (_rotation(cloud, ids) * cloud.scales[ids, None, :]))
    refresh(cloud, np.arange(len(t)))
    use = a.constraint_mask
    _contract(cloud, a.indices[use], a.inward_normal_3d[use], bundle.kappa * a.d_perp[use])
    if barrier is not None:
        distance, normal, _, _ = barrier
        cap = np.maximum(bundle.kappa * distance, 1e-12)
        _contract(cloud, np.arange(len(t)), normal, cap)
        _, ratio = barrier_excess(cloud, barrier, bundle.kappa)
        cloud.scales /= np.where(ratio > 1, 1.00002 * ratio, 1)[:, None]
    # Uniform contractions preserve all preceding caps even at multi-way corners.
    ids = a.indices[use]
    cloud.scales[ids] *= np.minimum(
        1,
        0.99999
        * bundle.kappa
        * a.d_perp[use]
        / np.maximum(spread(cloud, ids, a.inward_normal_3d[use]), 1e-30),
    )[:, None]
    refresh(cloud, np.arange(len(t)))
    enforce_additional_constraints(cloud, bundle)


def shade_role_surface(cloud, curves, bundle, style_spec, light=None):
    p = _style(style_spec)
    sun, ao = compute_voxel_light_field_gpu(cloud) if light is None else light
    c = replace(cloud, **{k: v.copy() for k, v in vars(cloud).items()})
    rgb = np.clip(cloud.rgb_dc, 0, 1)
    lum = rgb @ [0.2126, 0.7152, 0.0722]
    tone = np.sqrt(lum) * (0.82 + 0.18 * sun) * (1 - 0.12 * ao)
    if p.surface == "cel":
        tone = 0.22 + 0.77 * (0.25 * tone + 0.75 * np.round(7 * tone) / 7)
        color = (1 - tone[:, None]) * [0.12, 0.18, 0.26] + tone[:, None] * [1, 0.965, 0.86]
        color += 0.12 * (rgb - lum[:, None])
    elif p.surface == "wash":
        color = (
            0.27 * np.array(p.background)
            + 0.75 * np.sqrt(rgb) * (0.91 + 0.13 * sun - 0.05 * ao)[:, None]
        )
        rim = barrier_geometry(cloud, curves, (RIM,))
        if rim is not None:
            color *= 1 - 0.09 * np.exp(-rim[0] / np.maximum(cloud.scales.max(1), 1e-9))[:, None]
    elif p.surface == "sumi":
        tone = np.clip(0.26 + 0.78 * tone**0.7 - 0.08 * ao, 0, 1)
        color = tone[:, None] * p.background + (1 - tone[:, None]) * [0.13, 0.14, 0.16]
    elif p.surface == "oil":
        color = (0.09 + 1.3 * rgb - 0.30 * lum[:, None]) * (0.84 + 0.28 * sun - 0.05 * ao)[:, None]
        color *= np.array([0.96, 1, 1.04]) + sun[:, None] * [0.10, 0.03, -0.08]
        _oil(c, bundle, barrier_geometry(cloud, curves))
    else:
        raise ValueError(p.surface)
    c.rgb_dc[:] = np.clip(color, 0, 1)
    c.shs.fill(0)
    c.shs[:, 0] = (c.rgb_dc - 0.5) / 0.28209479
    return c


def stylize_role_driven_npr(
    cloud,
    v06_curves,
    junctions_3d,
    graph,
    bundle,
    style_spec,
    light=None,
    view=None,
    *,
    role_overrides=None,
    train_views=(),
    shaded=None,
    samples=None,
    surface_depth=None,
    return_counts=False,
):
    """Render-ready Gaussian parameters; optional caches belong to the same input cloud.

    A preset name enables automatic decorative LOD. For an animation pass a
    RoleNPRPreset returned by calibrate_texture_gate once for its reference pose.
    Supply train_views for median-depth calibration when no active view exists.
    """
    if isinstance(style_spec, str) and (view is not None or train_views):
        reference = train_views[0] if train_views else view
        style_spec = calibrate_texture_gate(v06_curves, style_spec, reference)
    p = _style(style_spec, role_overrides)
    base = shade_role_surface(cloud, v06_curves, bundle, p, light) if shaded is None else shaded
    ink = build_role_ribbon_splats(cloud, v06_curves, junctions_3d, p, view, train_views)
    if samples is None and view is not None and p.roles[GENERATOR].enabled:
        samples = curved_samples(cloud, graph)
    live = build_dynamic_contour_splats(base, graph, p, view, samples, surface_depth)
    counts = {r: len(ink[r].means) if r in ink else 0 for r in ROLES}
    counts[GENERATOR] += sum(len(block.means) for block in live)
    result = _join([base, *ink.values(), *live]) if ink or live else base
    return (result, counts) if return_counts else result
