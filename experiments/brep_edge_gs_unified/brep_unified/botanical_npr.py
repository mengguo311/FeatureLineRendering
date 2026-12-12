"""Botanical pigments and continuous, organ-weighted object-space Gaussian ribbons."""

from dataclasses import replace

import numpy as np

from .botanical_line_assets import ORGAN
from .edge_roles import project
from .line_asset_refiner import bilinear
from .scene_loader import render_gaussian_cloud_gpu
from .cross_domain_npr import compute_voxel_light_field_gpu
from .role_driven_npr import ROLE_NPR_PRESETS, _cloud, _join, shade_role_surface
from .schema_and_io import RIM, GENERATOR, CREASE, TEXTURE
from .unified_clamping import unit, spread, refresh, enforce_additional_constraints, nearest_segments
from .unified_editor import _rotation, _set_factor

_plate = ROLE_NPR_PRESETS["botanical_scientific_plate"]
_silk = replace(
    _plate,
    surface="mineral",
    background=(0.960, 0.935, 0.875),
    roles={
        key: replace(
            style,
            px_width=style.px_width * 0.75,
            color_rgb=(0.055, 0.058, 0.050) if key == RIM else (0.13, 0.16, 0.09),
        )
        for key, style in _plate.roles.items()
    },
)
BOTANICAL_NPR_PRESETS = {
    "herbarium_scientific_plate": _plate,
    "gongbi_botanical_ink": _silk,
    "sumi_e_botanical_minimal": ROLE_NPR_PRESETS["sumi_e_minimalist_ink"],
    "botanical_impasto_clamped": ROLE_NPR_PRESETS["boundary_clamped_impasto"],
}


def _wash(cloud, bundle, preset, light, lines=None):
    a = bundle.anchors
    # Use the saved per-organ clearance, so pigment cannot pool on a nearby leaf.
    surface = replace(preset, surface="wash") if preset.surface in ("mineral", "oil") else preset
    base = shade_role_surface(cloud, [], bundle, surface, light)
    rgb = base.rgb_dc
    if preset.surface == "mineral":
        pigment = np.sqrt(cloud.rgb_dc.clip(0, 1))
        rgb[:] = (
            0.18 * np.array(preset.background)
            + 0.87 * pigment * (0.78 + 0.22 * light[0] - 0.08 * light[1])[:, None]
        )
        rgb += 0.22 * (pigment - pigment.mean(1, keepdims=True))
    if preset.surface == "oil":
        rgb[:] = (0.10 + 1.24 * cloud.rgb_dc - 0.22 * cloud.rgb_dc.mean(1, keepdims=True)) * (
            0.8 + 0.28 * light[0] - 0.07 * light[1]
        )[:, None]
        ids = a.indices
        tangent = unit(a.edge_tangent_3d)
        if lines is not None:
            for rec in lines.leaf_records:
                rows = np.flatnonzero(a.entity_id == rec["entity_id"])
                if not len(rows):
                    continue
                guides = [lines.curves[rec[k]].points_3d for k in ("midrib_curve_id", "margin_curve_id")]
                starts, ends = (
                    np.concatenate([p[sl] for p in guides]) for sl in (slice(None, -1), slice(1, None))
                )
                k, _, _ = nearest_segments(cloud.means[ids[rows]], starts, ends)
                tangent[rows] = unit(ends[k] - starts[k])
        stretch = np.eye(3) + 0.58 * tangent[:, :, None] * tangent[:, None, :]
        _set_factor(base, ids, stretch @ (_rotation(cloud, ids) * cloud.scales[ids, None, :]))
        use = a.constraint_mask
        ids = a.indices[use]
        ratio = (
            0.99997
            * a.kappa_row[use]
            * a.d_perp[use]
            / np.maximum(spread(base, ids, a.inward_normal_3d[use]), 1e-30)
        )
        base.scales[ids] *= np.minimum(1, ratio)[:, None]
        # refresh also rebuilds DC; store the pigment first.
        base.shs[:, 0] = (rgb.clip(0, 1) - 0.5) / 0.28209479
        refresh(base, a.indices)
        enforce_additional_constraints(base, bundle)
    if surface.surface == "wash":
        use = a.curve_anchored_mask
        ids = a.indices[use]
        rgb[ids] *= (1 - 0.12 * np.exp(-abs(a.d_perp[use]) / cloud.scales[ids].max(1).clip(1e-10)))[
            :, None
        ]
    rgb[:] = rgb.clip(0, 1)
    base.shs[:, 0] = (rgb - 0.5) / 0.28209479
    return base


def botanical_ribbons(lines, preset, view=None, role_overrides=None, *, surface_alpha=None):
    """Sample intervals using their narrowest endpoint to bound physical spacing."""
    limbs = lines.stem_limbs
    median = np.median(np.concatenate([limb["radii_3d"] for limb in limbs])) if limbs else 1.0
    overrides = role_overrides or {}
    groups = {}
    for curve in lines.curves:
        role = curve.physical_role
        style = preset.roles[role]
        if not overrides.get(ORGAN[role], overrides.get(role, style.enabled)) or not style.px_width:
            continue
        p = curve.points_3d
        factor = np.ones(len(p))
        alpha = np.ones(len(p))
        if role == GENERATOR and curve.stem_limb_id >= 0:
            limb = limbs[curve.stem_limb_id]
            radius = limb["radii_3d"]
            factor = np.clip((radius / median) ** 0.45, 0.55, 2.20)
            if view is not None:
                spine = limb["spine_3d"]
                axis = unit(np.gradient(spine, axis=0))
                side = unit(np.cross(axis, unit(view.cam_center - spine)))
                sign = -1 if curve.curve_id == limb["contour_curve_ids"][0] else 1
                p = spine + sign * radius[:, None] * side
        length = np.linalg.norm(np.diff(p, axis=0), axis=1)
        if not length.any():
            continue
        u = np.r_[0, np.cumsum(length)] / length.sum()
        if curve.vein_order == 1:
            factor = 1 - 0.75 * u
        elif curve.vein_order == 2:
            alpha = 0.85 - 0.70 * u
            factor = 0.55 * alpha
        elif role == RIM:
            factor *= 1 - 0.28 * np.sin(np.pi * u) ** 6
        pixel = (
            curve.width_world
            if view is None
            else max(np.mean(p @ view.w2c[2, :3] + view.w2c[2, 3]), 0.001) / np.sqrt(view.fx * view.fy)
        )
        w = np.maximum(style.px_width * pixel * factor, 1e-10)
        count = np.ceil(length / (0.72 * np.minimum(w[:-1], w[1:]))).astype(int)
        count[curve.disconnected_segments] = 0
        if not count.any():
            continue
        seg = np.repeat(np.arange(len(count)), count)
        f = (np.arange(len(seg)) - np.repeat(np.cumsum(count) - count, count) + 0.5) / count[seg]
        tangent = unit(np.diff(p, axis=0)[seg])
        pos = p[seg] + (f * length[seg])[:, None] * tangent
        width = w[seg] + f * np.diff(w)[seg]
        sight = (
            unit(view.cam_center - pos) if view is not None else np.tile([0.0, 0.0, 1.0], (len(f), 1))
        )
        pos += (0.85 * width)[:, None] * sight
        opacity = style.opacity * (alpha[seg] + f * np.diff(alpha)[seg])
        if surface_alpha is not None:
            # Test the rendered material at the ink center in this pose. A curve may
            # follow its material exactly while its sparse supporting splats are transparent.
            uv, _ = project(pos, view)
            coverage = bilinear(surface_alpha, uv)
            opacity *= np.clip((coverage - 0.05) / 0.35, 0, 1)
        groups.setdefault(role, []).append(
            (pos, tangent, sight, width, length[seg] / count[seg], opacity)
        )
    return {
        role: _cloud(*(np.concatenate(col) for col in zip(*rows)), preset.roles[role])
        for role, rows in groups.items()
    }


def stylize_botanical_cloud_npr(
    cloud,
    graph,
    bundle,
    v07_lines,
    style_name,
    light=None,
    view=None,
    *,
    role_overrides=None,
    return_counts=False
):
    preset = BOTANICAL_NPR_PRESETS[style_name]
    light = compute_voxel_light_field_gpu(cloud) if light is None else light
    base = _wash(cloud, bundle, preset, light, v07_lines)
    alpha = render_gaussian_cloud_gpu(base, view)[1] if view is not None else None
    ink = botanical_ribbons(v07_lines, preset, view, role_overrides, surface_alpha=alpha)
    counts = {organ: len(ink[key].means) if key in ink else 0 for key, organ in ORGAN.items()}
    result = _join([base, *ink.values()]) if ink else base
    return (result, counts) if return_counts else result
