"""View-independent volumetric illumination and Gaussian pigment strokes."""

from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .schema_and_io import RIM, CREASE, GaussianCloud
from .unified_clamping import refresh, unit, enforce_additional_constraints
from .unified_editor import _rotation, _set_factor, clamp_rows


@torch.no_grad()
def compute_voxel_light_field_gpu(cloud, resolution=96, sun_direction=(0.45, -0.55, 0.8)):
    """Deposit optical thickness by trilinear splatting a seven-point
    quadrature of each ellipsoid. Integrate transmittance along object-space rays.
    AO denotes occlusion (one is fully occluded).
    """

    def gpu(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    x = gpu(cloud.means)
    alpha = gpu(cloud.opacities).flatten()
    active = alpha > 0.03
    if not active.any():
        return np.ones(len(x), "f"), np.zeros(len(x), "f")
    pts = x[active]
    lo, hi = pts.amin(0), pts.amax(0)
    cell = (hi - lo).max().clamp_min(1e-6) / (resolution - 5)
    origin = (lo + hi) / 2 - cell * (resolution - 1) / 2
    g = (x - origin) / cell
    volume = x.new_zeros(resolution**3)
    tau = -torch.log1p(-alpha[active].clamp(max=0.995))
    q = gpu(cloud.quats_wxyz)[active]
    w = q[:, :1]
    v = q[:, 1:]
    scales = gpu(cloud.scales)[active] / cell
    # Integrate opacity over the fraction of the voxel face covered by a splat.
    footprint = 2 * np.pi * scales.topk(2, dim=1).values.prod(1)
    tau = tau * footprint.clamp(max=4.0)
    basis = torch.eye(3, device=x.device)
    offsets = [(0, 0.4)]
    for k in range(3):
        axis = basis[k].expand_as(v)
        h = 2 * torch.cross(v, axis, dim=1)
        offset = (axis + w * h + torch.cross(v, h, dim=1)) * scales[:, k : k + 1]
        offsets.extend([(offset, 0.1), (-offset, 0.1)])
    center = g[active]
    bits = torch.cartesian_prod(*[torch.arange(2, device=x.device)] * 3)
    for offset, weight in offsets:
        pos = center + offset
        base = pos.floor()
        frac = pos - base
        ij = (base.long()[:, None] + bits).clamp(0, resolution - 1)
        weights = torch.where(bits.bool(), frac[:, None], 1 - frac[:, None]).prod(2)
        linear = ij[:, :, 0] + resolution * (ij[:, :, 1] + resolution * ij[:, :, 2])
        volume.scatter_add_(0, linear.flatten(), (tau[:, None] * weights * weight).flatten())
    volume = volume.view(1, 1, resolution, resolution, resolution)

    def transmission(direction):
        optical = torch.zeros_like(alpha)
        for step, ds in [
            (1.6, 1.0),
            (3, 1.5),
            (5, 2.0),
            (8, 3.0),
            (12, 4.0),
            (18, 6.0),
            (27, 9.0),
            (40, 13.0),
        ]:
            coords = 2 * (g + step * direction) / (resolution - 1) - 1
            optical += (
                ds * F.grid_sample(volume, coords.view(1, 1, 1, -1, 3), align_corners=True).flatten()
            )
        return torch.exp(-optical)

    sun = F.normalize(gpu(sun_direction), dim=0)
    vis = transmission(sun)
    n = F.normalize(gpu(cloud.surfel_normals), dim=1)
    n = torch.where((n * sun).sum(1, keepdim=True) < 0, -n, n)
    t = F.normalize(torch.cross(n, basis[n.abs().argmin(1)], dim=1), dim=1)
    b = torch.cross(n, t, dim=1)
    ao = 1 - sum(transmission(0.65 * n + d * 0.759934) for d in [t, -t, b, -b]) / 4
    return vis.cpu().numpy(), ao.clamp(0, 1).cpu().numpy()


def _ink(cloud, graph, color, view=None):
    pos, frames, widths = [], [], []
    for c in graph.curves:
        if c.physical_role not in (RIM, CREASE) or len(c.points_3d) < 2:
            continue
        for a, b in zip(c.points_3d[:-1], c.points_3d[1:]):
            length = np.linalg.norm(b - a)
            if length < 1e-8:
                continue
            tangent = (b - a) / length
            side = unit(np.cross(tangent, np.eye(3)[np.argmin(abs(tangent))]))
            frames.append(np.stack([tangent, side, np.cross(tangent, side)], axis=1))
            pos.append((a + b) * 0.5)
            width = max(c.width_world * 0.28, 1e-6)
            widths.append([max(length * 0.6, width), width, width])
    for e in graph.entities:
        stem = e.stem_graph
        if stem is None:
            continue
        nodes = stem.source_points(stem.node_xyz)
        for edge in np.flatnonzero(stem.edge_group == 1):
            a, b = nodes[stem.edge_nodes[edge]]
            axis = unit(b - a)
            center = (a + b) / 2
            sight = unit(view.cam_center - center) if view is not None else np.array([0.0, 0.0, 1.0])
            across = np.cross(axis, sight)
            if np.linalg.norm(across) < 1e-5:
                continue
            across = unit(across)
            radii = stem.edge_radius[edge] / stem.normalization_scale
            width = 0.035 * min(radii)
            for sign in (-1, 1):
                lo, hi = np.array([a, b]) + sign * (radii - 3 * width)[:, None] * across
                tangent = unit(hi - lo)
                side = unit(np.cross(tangent, across))
                frames.append(np.stack([tangent, side, np.cross(tangent, side)], axis=1))
                pos.append((lo + hi) / 2)
                widths.append([max(width, np.linalg.norm(hi - lo) / 3), width, width])
    if not pos:
        return cloud
    n = len(pos)
    ink = GaussianCloud(
        np.array(pos, "f"),
        np.array(widths, "f"),
        Rotation.from_matrix(frames).as_quat()[:, [3, 0, 1, 2]].astype("f"),
        np.empty((n, 6), "f"),
        np.empty((n, 3), "f"),
        np.full(n, 0.92, "f"),
        np.empty((n, 3), "f"),
        np.zeros((n, 16, 3), "f"),
    )
    ink.shs[:, 0] = (np.asarray(color) - 0.5) / 0.28209479
    refresh(ink, np.arange(n))
    return GaussianCloud(**{k: np.concatenate([v, getattr(ink, k)]) for k, v in vars(cloud).items()})


def stylize_brep_cloud_npr(cloud, graph, bundle, style, light=None, view=None):
    sun, ao = light if light is not None else compute_voxel_light_field_gpu(cloud)
    c = replace(cloud, **{k: v.copy() for k, v in vars(cloud).items()})
    rgb = c.rgb_dc
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    lit = 0.70 + 0.24 * sun + 0.12 * (1 - ao)
    a = bundle.anchors
    if style == "relit":
        color = rgb * lit[:, None] * (0.95 + 0.22 * sun[:, None]) * [1.04, 1.0, 0.91]
    elif style == "architectural_ink_wash":
        tone = np.clip((0.22 + 0.87 * np.sqrt(lum)) * (0.81 + 0.19 * sun) * (1 - 0.08 * ao), 0, 1)
        bands = 0.4 * tone + 0.6 * np.round(tone * 9) / 9
        color = (1 - bands[:, None]) * [0.095, 0.14, 0.19] + bands[:, None] * [1.0, 0.939, 0.79]
        color += 0.18 * (rgb - lum[:, None])
    elif style == "impasto_oil_tangential":
        color = (rgb * 1.36 - 0.36 * lum[:, None]) * (0.83 + 0.22 * sun[:, None]) + 0.084
        color = color * (np.array([0.84, 0.96, 1.13]) + sun[:, None] * [0.26, 0.1, -0.16])
        brush_width = np.median(cloud.scales[a.indices].max(1)) if len(a.indices) else 0
        for rows in np.array_split(np.arange(len(a.indices)), max(1, len(a.indices) // 20000)):
            if not len(rows):
                continue
            idx = a.indices[rows]
            normal = unit(c.surfel_normals[idx])
            flow = a.edge_tangent_3d[rows]
            t = unit(flow - (flow * normal).sum(1, keepdims=True) * normal)
            width = c.scales[idx].max(1).clip(1e-12)
            # Broad existing splats already read as strokes. Fade extra length at
            # the trim and limit the additional reach in world units.
            clearance = np.clip(a.d_perp[rows] / (3 * width), 0, 1)
            gain = clearance * np.minimum(0.85, brush_width / width)
            stretch = np.eye(3) + gain[:, None, None] * t[:, :, None] * t[:, None, :]
            _set_factor(c, idx, stretch @ (_rotation(c, idx) * c.scales[idx, None, :]))
            refresh(c, idx)
            use = a.constraint_mask[rows]
            clamp_rows(c, idx[use], a.inward_normal_3d[rows[use]], bundle.kappa * a.d_perp[rows[use]])
    elif style == "watercolor_botanical_studio":
        color = 0.27 * np.array([1, 0.96, 0.83]) + 0.78 * np.sqrt(rgb) * lit[:, None]
        pooling = np.exp(-abs(a.d_perp) / np.maximum(2 * a.sigma_perp_raw, 1e-8))
        color[a.indices] *= 1 - 0.14 * pooling[:, None]
    else:
        raise ValueError(style)
    c.rgb_dc[:] = np.clip(color, 0, 1)
    c.shs.fill(0)
    c.shs[:, 0] = (c.rgb_dc - 0.5) / 0.28209479
    if style in ("architectural_ink_wash", "watercolor_botanical_studio"):
        c = _ink(
            c,
            graph,
            [0.055, 0.059, 0.07] if style.startswith("architectural") else [0.21, 0.13, 0.085],
            view,
        )
    enforce_additional_constraints(c, bundle)
    return c
