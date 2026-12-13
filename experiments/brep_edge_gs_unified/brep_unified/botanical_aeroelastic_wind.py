"""Periodic wind on a rooted stem forest and inextensible segmented leaf spines."""

from copy import copy
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.ndimage import convolve1d
from scipy.stats import rankdata
from .stem.geometry import limbs
from . import botanical_contact as contact
from . import botanical_vein_mechanics as vein

from .schema_and_io import STEM, SHELL, PLANE, BRepConfig, cloud_rows
from .stem.stem_gaussian_clamping import build_anchors
from .unified_clamping import (
    unit,
    dot,
    nearest_segments,
    refresh,
    spread,
    enforce_additional_constraints,
    certify_ply_constraints,
)
from .unified_editor import prepare_branch_rig, _start, _rotation, _set_factor


@dataclass(frozen=True)
class BotanicalWindConfig:
    mean_wind_deg: float = 9.2
    direction_wander_deg: float = 18.0
    eddy_strength_deg: float = 8.0
    blade_bend_deg: float = 16.5
    blade_twist_deg: float = 20.0
    vortex_flutter_deg: float = 12.5
    advection_cycles_across_crown: float = 0.55
    periodic_loop: bool = True
    loop_seconds: float = 4.0


BOTANICAL_WIND_PRESETS = {
    "gentle_zephyr": BotanicalWindConfig(4.8, 14, 4.5, 8.5, 10, 6),
    "lively_gusty_breeze": BotanicalWindConfig(),
    "swirling_squall": BotanicalWindConfig(13.5, 18, 11.5, 23, 28, 17, 0.75),
}


def apply(matrix, points):
    return np.einsum("...ij,...j->...i", matrix, points)


def rotation(rotvec):
    return Rotation.from_rotvec(rotvec).as_matrix()


class Atmosphere:
    def __init__(self, points, up, config, rng):
        self.cfg = config
        self.center = np.median(points, axis=0)
        self.span = max(
            np.linalg.norm(np.quantile(points, 0.95, axis=0) - np.quantile(points, 0.05, axis=0)),
            0.25,
        )
        horizontal = unit(np.cross(up, np.eye(3)[abs(up).argmin()]))
        self.basis = np.array([horizontal, np.cross(up, horizontal)])
        self.macro = np.arange(1.0, 4.0)
        self.azimuth = self.macro
        self.modes = np.repeat(np.arange(1.0, 5.0), 2)
        self.gp, self.ap = rng.uniform(0, 2 * np.pi, (2, 3))
        k = unit(rng.normal(size=(8, 3)))
        self.k = k * (2 * np.pi / (self.span * np.linspace(0.95, 0.28, 8)))[:, None]
        self.d = unit(np.cross(k, rng.normal(size=(8, 3))))
        self.ep = rng.uniform(0, 2 * np.pi, 8)

    def sample(self, x, phase):
        az = np.deg2rad(18.0)
        w0 = np.array([np.cos(az), np.sin(az)]) @ self.basis
        lag = (
            phase
            - 2
            * np.pi
            * self.cfg.advection_cycles_across_crown
            * ((x - self.center) @ w0)
            / self.span
        )
        raw = np.sin(lag[:, None] * self.macro + self.gp) @ np.array([0.65, 0.24, 0.11])
        gust = 0.85 + 0.60 * raw
        weights = self.azimuth**-0.9
        angle = az + np.deg2rad(self.cfg.direction_wander_deg) * (
            np.sin(lag[:, None] * self.azimuth + self.ap) @ (weights / weights.sum())
        )
        direction = np.column_stack([np.cos(angle), np.sin(angle)]) @ self.basis
        eddy = (
            np.sin(x @ self.k.T - phase * self.modes + self.ep) * unit(self.modes ** (-5 / 6))
        ) @ self.d
        return (
            gust,
            direction,
            eddy,
            gust[:, None] * direction + (0.12 * self.cfg.eddy_strength_deg / 8) * eddy,
        )


def _material(
    x, spine, veins, width, moduli=vein.VeinMaterialConfig(), *, project=nearest_segments
):
    delta = np.diff(spine, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0.0, np.cumsum(lengths)]
    j, t, d = project(x, spine[:-1], spine[1:])
    foot = spine[j] + t[:, None] * delta[j]
    ds = unit(delta[j]) / arc[-1]
    ds[(t <= 0) | (t >= 1)] = 0
    s = (arc[j] + t * lengths[j]) / arc[-1]

    # Away from the tubular neighborhood, the closest point can jump between
    # remote stations. Fade to the global axial chart before reaching that locus.
    chord = spine[-1] - spine[0]
    axis = chord / max(chord @ chord, (0.6 * arc[-1]) ** 2)
    q = np.clip((x - spine[0]) @ axis, 0, 1)
    dq = ((q > 0) & (q < 1))[:, None] * axis
    scale = 0.22 * arc[-1]
    z = np.clip(d / scale, 0, 1)
    w = z * z * (3 - 2 * z)
    dw = (6 * z * (1 - z) / scale)[:, None] * unit(x - foot)
    ds += w[:, None] * (dq - ds) + (q - s)[:, None] * dw
    s += w * (q - s)
    j = np.minimum(np.searchsorted(arc, s * arc[-1], side="right") - 1, len(delta) - 1)
    t = (s * arc[-1] - arc[j]) / lengths[j]

    # Smooth support vanishes on either venation tier. Its derivative enters J.
    def support(distance, offset, scale):
        weight = np.exp(-((distance / scale) ** 2))
        return 1 - weight, (2 * weight / scale**2)[:, None] * offset

    primary, gp = support(d, x - foot, width * 0.32)
    lateral, gl = np.ones(len(x)), np.zeros_like(x)
    nearest_vein = d
    lateral_offset = np.zeros_like(x)
    if veins:
        starts = np.concatenate([v[:-1] for v in veins])
        ends = np.concatenate([v[1:] for v in veins])
        k, f, dv = project(x, starts, ends)
        nearest_vein = np.minimum(d, dv)
        lateral_offset = x - starts[k] - f[:, None] * (ends - starts)[k]
        lateral, gl = support(
            dv,
            lateral_offset,
            width * 0.18 * moduli.lateral_vein_stiffness**0.5,
        )
    floor = 1 / (1 + (7 / 3) * moduli.lateral_vein_stiffness)
    weight = primary * (floor + (1 - floor) * lateral)
    grad = gp * (floor + (1 - floor) * lateral[:, None]) + (1 - floor) * primary[:, None] * gl
    return SimpleNamespace(
        x=x,
        j=j,
        t=t,
        s=s,
        ds=ds,
        weight=weight,
        grad=grad,
        arc=arc,
        midrib_distance=d,
        nearest_vein_distance=nearest_vein,
        lateral_offset=lateral_offset,
        primary=primary,
        primary_grad=gp,
    )


@dataclass
class BotanicalAeroelasticWindRig:
    cloud: object
    graph: object
    bundle: object
    lines: object
    tree: object
    air: Atmosphere
    leaves: list
    centers: np.ndarray
    compliance: np.ndarray
    moment: np.ndarray
    pivot: np.ndarray
    height: float


def build_botanical_wind_rig(
    cloud,
    graph,
    bundle,
    v07_lines,
    config=BotanicalWindConfig(),
    seed=20261129,
    *,
    mechanics="auto",
    material=vein.VeinMaterialConfig(),
    leaf_materials=None,
    playback_project=None,
):
    """Bind a reloaded Gaussian cloud and v07 curves to a common rest-space rig.

    Rest-space contacts determine the kinematic order independently of record order.
    Choose mechanics="M3" for local rods, "M0" for independent blades,
    "M1" for a global spline or "M2" for disjoint spline blocks. "auto"
    keeps the previous field selection. Pass a VeinMaterialConfig as
    material and a mapping of entity IDs to overrides as leaf_materials.
    playback_project is a packing-only projection callback. That path skips
    duplicate diagnostic tracers and CPU-only wall seeds.
    """
    if isinstance(config, str):
        config = BOTANICAL_WIND_PRESETS[config]
    if mechanics not in ("auto", "M0", "M1", "M2", "M3"):
        raise ValueError("Unknown mechanics mode")
    if playback_project is not None and mechanics != "M3":
        raise ValueError("Playback packing requires M3")
    r = prepare_branch_rig(cloud, graph, bundle, tree_only=playback_project is not None)
    rng = np.random.default_rng(seed)
    a = bundle.anchors
    air = Atmosphere(cloud.means[~r.pinned], r.up, config, rng)
    leaves = []
    mass = np.zeros(len(r.nodes))
    first = np.zeros_like(r.nodes)
    curves = list(v07_lines.curves)
    v07_lines = replace(v07_lines, curves=curves)
    # The opacity-based perception graph leaves some aerial rows in residual
    # components. Propagate their bindings on the active material surface.
    owners = np.full(len(cloud.means), -1, int)
    leaf_entities = {rec["entity_id"] for rec in v07_lines.leaf_records}
    stem_id = next(e.entity_id for e in graph.entities if e.archetype == STEM)
    for e in graph.entities:
        if e.entity_id in leaf_entities or e.archetype in (SHELL, STEM, PLANE):
            owners[e.gaussian_indices] = e.entity_id
            owners[a.indices[a.entity_id == e.entity_id]] = e.entity_id
    contact.surface_graph(r, cloud, graph, owners, stem_id, bundle.stem_anchors.ids)
    r.station_bind = np.arange(len(r.nodes))
    inactive = r.parent < 0
    r.station_bind[inactive] = r.active[r.tree.query(r.nodes[inactive])[1]]
    # Recorded curves inherit the blade even when an older asset lacks its entity ID.
    recorded = {
        cid: rec["entity_id"]
        for rec in v07_lines.leaf_records
        for cid in (rec["margin_curve_id"], rec["midrib_curve_id"], *rec["lateral_vein_curve_ids"])
    }
    active = np.flatnonzero(cloud.opacities >= BRepConfig().active_opacity_min)
    material_tree = cKDTree(cloud.means[active])
    curve_owners = {}
    r.stem_curve_bindings = {}
    r.curve_samples = {}
    for curve in curves:
        cid = curve.curve_id
        eid = recorded.get(cid, curve.entity_id)
        if cid in recorded:
            curve_owners.setdefault(eid, []).append(curve)
        elif curve.stem_limb_id < 0:
            near = active[material_tree.query(curve.points_3d)[1]]
            # Initialize all samples at rest. Static support keeps that pose.
            bindings = np.full(len(near), -1)
            if eid == stem_id:
                bindings[:] = r.bind[near]
            elif eid < 0 or graph.entities[eid].archetype not in (SHELL, PLANE):
                sample_owner = owners[near].copy()
                sample_owner[r.pinned[near]] = -1
                # Adjacent samples on distinct materials may separate in a gust.
                # Preserve both transported endpoints without drawing a chord between them.
                splits = np.flatnonzero(sample_owner[:-1] != sample_owner[1:])
                if len(splits):
                    curves[cid] = replace(curve, disconnected_segments=splits.tolist())
                on_stem = sample_owner == stem_id
                bindings[on_stem] = r.bind[near[on_stem]]
                for owner in leaf_entities.intersection(sample_owner):
                    samples = np.flatnonzero(sample_owner == owner)
                    part = replace(curve, points_3d=curve.points_3d[samples])
                    curve_owners.setdefault(owner, []).append(part)
                    r.curve_samples[(owner, cid)] = samples
            r.stem_curve_bindings[cid] = bindings
    for record in v07_lines.leaf_records:
        eid, node = record["entity_id"], record["parent_node_id"]
        entity = graph.entities[eid]
        rows = np.flatnonzero(a.entity_id == eid)
        ids = np.flatnonzero(owners == eid)
        owned = curve_owners[eid]
        spine = curves[record["midrib_curve_id"]].points_3d
        spine = spine[np.r_[True, np.linalg.norm(np.diff(spine, axis=0), axis=1) > 1e-12]]
        veins = [c.points_3d for c in owned if c.vein_order == 2]
        paths = [cloud.means[ids], *(c.points_3d for c in owned)]
        offsets = np.r_[0, np.cumsum([len(p) for p in paths])]
        width = max(record["blade_width"], 1e-7)
        moduli = (leaf_materials or {}).get(eid, material)
        mat = _material(
            np.concatenate(paths).astype(float),
            spine,
            veins,
            width,
            moduli,
            project=playback_project or nearest_segments,
        )
        _, _, axes = np.linalg.svd(cloud.means[ids] - cloud.means[ids].mean(0), full_matrices=False)
        e1 = axes[0] * np.sign(axes[0] @ (spine[-1] - spine[0]) or 1.0)
        normal = unit(entity.local_axes[2])
        e2 = unit(np.cross(normal, e1))
        leaf = SimpleNamespace(
            record=record,
            ids=ids,
            rows=rows,
            node=node,
            owned=owned,
            spine=spine,
            material=mat,
            moduli=moduli,
            offsets=offsets,
            normal=normal,
            e1=e1,
            e2=e2,
            width=width,
            phase=rng.uniform(0, 2 * np.pi, 3),
            soft=np.clip(rng.lognormal(0, 0.28), 0.45, 1.65),
            sign=rng.choice([-1, 1]),
        )
        leaf.pca_length = max(((cloud.means[ids] - spine[0]) @ e1).max(), 1e-8)
        if playback_project is None:
            # Independently bind material tracers at each curve vertex for the tracking audit.
            leaf.tracers = _material(
                np.concatenate(paths[1:]).astype(float), spine, veins, width, moduli
            )
            wall_rows = rows[a.curve_anchored_mask[rows]]
            rim = curves[record["margin_curve_id"]].points_3d
            leaf.wall_seed = nearest_segments(cloud.means[a.indices[wall_rows]], rim[:-1], rim[1:])[
                0
            ]
        leaves.append(leaf)
    contact.attach(r, leaves, local=mechanics == "M3")
    contact.interface_masks(r)
    r.mechanics = mechanics
    vein.classify(r)
    for leaf in r.order:
        if leaf.grounded:
            continue
        node = leaf.mass_node = leaf.contact_node
        area = leaf.width * leaf.material.arc[-1]
        mass[node] += area
        first[node] += area * leaf.spine.mean(0)
    r.leaf_mass, r.leaf_first = mass.copy(), first.copy()
    # A lone chart with an unambiguous parent admits the exact local solution.
    # Multiple charts and distant bindings can impose incompatible conditions.
    moving = [leaf for leaf in leaves if not leaf.grounded]
    stem_pairs = r.surface.edges[r.surface.groups["stem_stem"]]
    branches = r.bind[stem_pairs]
    conflict = (np.abs(np.diff(r.depth[branches], axis=1)) > 1).any()
    shared = (
        conflict
        or r.surface.groups["leaf_leaf"].any()
        or (mechanics == "auto" and any(len(np.unique(leaf.contact_bind)) > 1 for leaf in moving))
    )
    r.seams = (
        contact.SeamField(r, leaves, separate=mechanics == "M2")
        if moving and (mechanics in ("M1", "M2") or (shared and mechanics == "auto"))
        else None
    )
    if mechanics == "M3":
        vein.prepare(r)
    edges = r.primary
    j = r.child[edges]
    i = r.parent[j]
    rad = r.radii[edges].mean(1)
    length = np.linalg.norm(r.nodes[j] - r.nodes[i], axis=1)
    wood = 2 * rad * length
    mass[j] += wood
    first[j] += wood[:, None] * (r.nodes[j] + r.nodes[i]) / 2
    for n in j[np.argsort(-r.depth[j])]:
        first[r.parent[n]] += first[n]
        mass[r.parent[n]] += mass[n]
    r.mass, r.first = mass, first
    centers = first[j] / mass[j, None]
    moment = mass[j] * np.linalg.norm(centers - r.nodes[i], axis=1)
    compliance = length / np.maximum(rad, 0.30 * np.median(rad)) ** 4
    bottom = min(r.nodes[r.parent == np.arange(len(r.nodes))] @ r.up)
    pivot = air.center + (bottom - air.center @ r.up) * r.up
    height = max(np.quantile(cloud.means @ r.up, 0.985) - bottom, 0.15)
    rig = BotanicalAeroelasticWindRig(
        cloud, graph, bundle, v07_lines, r, air, leaves, centers, compliance, moment, pivot, height
    )

    _prepare_modes(rig, length, rad, mass[j])
    return rig


def _response(force, frequency, damping, period):
    """Real Fourier coefficients of the steady response to sampled elastic load F/k."""
    if not np.isfinite(period) or period <= 0:
        raise ValueError("Expected positive finite loop duration")
    count = len(force)
    spectrum = np.fft.rfft(force, axis=0) / count
    ratio = np.arange(len(spectrum))[:, None] / (period * frequency)
    transfer = 1 / (1 - ratio**2 + 2j * damping * ratio)
    spectrum[1 : (count + 1) // 2] *= 2
    return spectrum * transfer[..., None]


def _evaluate(spectrum, phase):
    return np.einsum("m,m...->...", np.exp(1j * np.arange(len(spectrum)) * phase), spectrum).real


def _prepare_modes(rig, length, radius, mass):
    r = rig.tree
    child = r.child[r.primary]
    parent = r.parent[child]
    axis = unit(r.nodes[child] - r.nodes[parent])
    side = unit(np.cross(axis, np.eye(3)[abs(axis).argmin(1)]))
    basis = np.stack([side, np.cross(axis, side)], axis=1)
    phases = np.arange(64) * (2 * np.pi / 64)
    speed = np.stack([rig.air.sample(rig.centers, t)[3] for t in phases])
    perp = speed - np.sum(speed * axis, axis=-1, keepdims=True) * axis
    drag = np.linalg.norm(perp, axis=-1, keepdims=True) * np.cross(axis, perp)
    gain = rig.compliance * rig.moment
    size = (rankdata(radius) + rankdata(mass) - 2) / (2 * max(1, len(radius) - 1))
    frequency = np.interp(size, [0, 0.5, 1], [2.8, 1.2, 0.50])
    damping = np.interp(size, [0, 0.5, 1], [0.18, 0.24, 0.34])
    force = gain[:, None] * np.einsum("mei,eji->mej", drag, basis)
    response = _response(force, frequency, damping, rig.air.cfg.loop_seconds)
    curvature = np.einsum("mej,eji->mei", response, basis) / length[:, None]
    for _, edges in limbs(dict(edge_nodes=r.edges[r.primary])):
        curvature[:, edges] = convolve1d(
            curvature[:, edges], [0.25, 0.5, 0.25], axis=1, mode="nearest"
        )
    curvature -= np.sum(curvature * axis, axis=-1, keepdims=True) * axis
    modes = curvature * length[:, None]
    # Preserve the unconstrained oscillator energy budget when formerly
    # stationary low tips join the moving canopy. Only the reference load
    # uses the historical support convention, never the posed geometry.
    if getattr(r, "seams", None) is not None:
        fixed = np.zeros(len(r.nodes), bool)
        for leaf in rig.leaves:
            if not leaf.grounded and r.below_base[leaf.ids].any():
                n = leaf.contact_node
                while not fixed[n]:
                    fixed[n] = True
                    n = r.parent[n]
        r.reference = modes.copy()
        r.reference[:, fixed[child]] = 0
    modes[:, r.grounded_nodes[child]] = 0
    # Set one angular budget per rooted tree using the maximum path integral over the loop.
    target = np.interp(rig.air.cfg.mean_wind_deg, [0, 4.8, 9.2, 13.5], [0, 4.5, 11, 18])

    def normalize_paths(spectrum):
        sampled = np.stack([np.linalg.norm(_evaluate(spectrum, t), axis=1) for t in phases])
        roots = np.arange(len(r.nodes))
        sums = np.zeros((len(phases), len(r.nodes)))
        for k in np.argsort(r.depth[child]):
            roots[child[k]] = roots[parent[k]]
            sums[:, child[k]] = sums[:, parent[k]] + sampled[:, k]
        for root in np.unique(roots[child]):
            mask = roots[child] == root
            spectrum[:, mask] *= np.deg2rad(target) / max(sums[:, child[mask]].max(), 1e-16)

    normalize_paths(modes)
    if getattr(r, "seams", None) is not None:
        normalize_paths(r.reference)
    rig.branch_modes = modes
    rig.collar_radius = np.ones(len(r.nodes))
    rig.collar_radius[child] = r.radii[r.primary, (r.edges[r.primary, 1] == parent).astype(int)]
    bases = np.asarray([l.spine[0] for l in rig.leaves])
    speeds = np.stack([rig.air.sample(bases, t)[3] for t in phases]) if len(bases) else ()
    for index, leaf in enumerate(rig.leaves):
        cfg = rig.air.cfg
        velocities = speeds[:, index]
        normal = velocities @ leaf.normal
        lateral = velocities @ leaf.e2
        pressure = np.linalg.norm(velocities, axis=1)
        loads = (
            np.column_stack([-normal, lateral, -normal, lateral * leaf.sign]) * pressure[:, None]
        )
        loads *= np.deg2rad(
            [
                cfg.eddy_strength_deg,
                0.7 * cfg.eddy_strength_deg,
                cfg.blade_bend_deg,
                cfg.blade_twist_deg,
            ]
        )
        freq = np.clip(0.75 / np.sqrt(leaf.material.arc[-1] / rig.air.span), 1.0, 3.0)
        leaf.loads, leaf.base_freq = loads, freq
        vein.set_modes(leaf, cfg.loop_seconds)
        tangent = unit(np.diff(leaf.spine, axis=0))
        leaf.tangents = tangent
        leaf.sides = unit(np.cross(leaf.normal, leaf.tangents))


def _branch_load(rig, phase):
    vec = np.zeros_like(rig.tree.nodes)
    response = _evaluate(rig.branch_modes, phase)
    vec[rig.tree.child[rig.tree.primary]] = response
    return vec, rig.collar_radius, np.linalg.norm(response, axis=1)


def _collar_frames(r, vec, radius):
    """Compose rigid transforms and bound groups of ancestral collars in posed space."""
    child = r.child[r.primary]
    full = np.broadcast_to(np.eye(3), (len(r.nodes), 3, 3)).copy()
    origin = r.nodes.copy()
    local = rotation(vec)
    for depth in np.unique(r.depth[child]):
        n = child[r.depth[child] == depth]
        parent = r.parent[n]
        full[n] = full[parent] @ local[n]
        origin[n] = origin[parent] + apply(full[n], r.nodes[n] - r.nodes[parent])
    parent = np.where(r.parent >= 0, r.parent, np.arange(len(r.nodes)))
    pivot = origin[parent]
    axis = apply(full, vec)
    far = 2.5 * radius[:, None]
    low, high = pivot - far, pivot + far
    # Each box encloses every transition sphere up to (but excluding) jump[n].
    # Outside it the already composed rigid map is exact for this entire block.
    jump = parent
    for _ in range(4):
        low = np.minimum(low, low[jump])
        high = np.maximum(high, high[jump])
        jump = jump[jump]
    return SimpleNamespace(
        full=full, origin=origin, pivot=pivot, axis=axis, jump=jump, low=low, high=high
    )


def _collars(r, x, bind, frames, radius, rigid=False):
    """Apply only the radial corrections to the fully rotated child-first chain."""
    p = x.astype(float).copy()
    jac = np.broadcast_to(np.eye(3), (len(x), 3, 3)).copy()
    nodes = bind.copy()
    use = np.flatnonzero((nodes >= 0) & (r.parent[nodes] >= 0) & (r.parent[nodes] != nodes))
    n = nodes[use]
    jac[use] = frames.full[n]
    p[use] = frames.origin[n] + apply(jac[use], p[use] - r.nodes[n])
    while len(use):
        n = nodes[use]
        skip = np.any((p[use] < frames.low[n]) | (p[use] > frames.high[n]), axis=1)
        nodes[use[skip]] = frames.jump[n[skip]]
        rows = use[~skip]
        n = nodes[rows]
        delta = p[rows] - frames.pivot[n]
        dist = np.linalg.norm(delta, axis=1)
        near = (dist < 2.5 * radius[n]) & np.any(frames.axis[n] != 0, axis=1)
        nodes[rows] = r.parent[n]
        if near.any():
            rows, n, delta = rows[near], n[near], delta[near]
            t = np.clip((dist[near] / radius[n] - 1) / 1.5, 0, 1)
            rot = rotation(frames.axis[n] * (t * t * (3 - 2 * t) - 1)[:, None])
            q = apply(rot, delta)
            p[rows] = frames.pivot[n] + q
            if not rigid:
                grad = unit(delta) * (4 * t * (1 - t) / radius[n])[:, None]
                rot += np.cross(frames.axis[n], q)[:, :, None] * grad[:, None, :]
            jac[rows] = rot @ jac[rows]
        use = use[r.parent[nodes[use]] != nodes[use]]
    return p, jac


def _global(rig, x, phase):
    g, w, _, _ = rig.air.sample(x, phase)
    rel = x - rig.pivot
    h = np.clip(rel @ rig.tree.up / rig.height, 0, 1.25)
    rot = rotation(
        np.deg2rad(0.52 * rig.air.cfg.mean_wind_deg)
        * (g * h**1.4)[:, None]
        * np.cross(rig.tree.up, w)
    )
    return rig.pivot + apply(rot, rel), rot


def _blade(
    rig, leaf, phase, anchor, branch, legacy, flutter_enabled=True, material=None, *, coupled=False
):
    cfg = rig.air.cfg
    m = leaf.material if material is None else material
    base = leaf.spine[0]
    gust, w, eddy, velocity = rig.air.sample(base[None], phase)
    drag = 0.42 + 0.88 * abs(w[0] @ leaf.normal)
    burst = np.clip((np.linalg.norm(velocity) * drag - 0.38) / 0.68, 0, 1.45) ** 1.45
    strength = (
        float(flutter_enabled)
        * np.deg2rad(cfg.vortex_flutter_deg)
        * leaf.soft
        * (0.22 + 0.78 * burst)
    )
    if legacy:
        a, b, c = leaf.phase
        mode = 0.6 * np.sin(2 * phase + a) + 0.4 * np.sin(3 * phase + b)
        bend = np.deg2rad(cfg.blade_bend_deg) * leaf.soft * drag * (0.45 * gust[0] + 0.55 * mode)
        twist = (
            np.deg2rad(cfg.blade_twist_deg)
            * leaf.soft
            * leaf.sign
            * (0.5 * gust[0] + 0.5 * np.sin(3 * phase + b))
        )
        h = np.clip((base - rig.pivot) @ rig.tree.up / rig.height, 0, 1.25)
        gust_angle = np.deg2rad(cfg.eddy_strength_deg) * leaf.soft * np.clip(0.35 + h, 0.35, 1.35)
        pitch = gust_angle * (eddy[0] @ leaf.normal + 0.42 * mode)
        yaw = (
            0.72
            * gust_angle
            * (
                eddy[0] @ leaf.e2
                + 0.38 * (0.65 * np.sin(2 * phase + c) + 0.35 * np.cos(3 * phase + a))
            )
        )

        def local(rel, tangent=False):
            s = np.clip(rel @ leaf.e1 / leaf.pca_length, 0, 1.05)
            wave = (
                strength
                * s**1.55
                * np.sin(6.2 * s - 5 * phase + c + 1.6 * (rel @ leaf.e2) / leaf.pca_length)
            )
            common = (yaw * s**0.85)[:, None] * leaf.normal + (twist * s**1.1)[:, None] * leaf.e1
            angle = (
                1.15 * bend * s**1.15 + 1.35 * wave
                if tangent
                else 0.52 * bend * s**1.30 + 0.58 * wave
            )
            rot = branch @ rotation(common + (pitch + angle)[:, None] * leaf.e2)
            return rot if tangent else apply(rot, rel)

        rel = m.x - base
        points = anchor + local(rel)
        if material is not None or not flutter_enabled:
            return points, None, None
        rel = rel[: len(leaf.ids)]
        eps = 1e-5 * leaf.pca_length
        geometric = np.stack(
            [(local(rel + d) - local(rel - d)) / (2 * eps) for d in eps * np.eye(3)], axis=2
        )
        return points, local(rel, True), geometric
    pitch, yaw, bend, twist = leaf.soft * _evaluate(leaf.modes, phase)
    u = m.arc / m.arc[-1]
    wave_phase = leaf.phase[2] - 3 * phase
    # Nodal rotations and geodesic interpolation share one moving SO(3) frame.
    ripple_angle = 0.0108 * strength * leaf.width / m.arc[-1]
    flex = bend * u + ripple_angle * u**1.6 * np.sin(4 * u + wave_phase)
    delta = np.diff(leaf.spine, axis=0)
    turns = rotation(np.diff(flex)[:, None] * leaf.sides) @ rotation(
        (twist * np.diff(u))[:, None] * leaf.tangents
    )
    frames = np.empty((len(u), 3, 3))
    frames[0] = np.eye(3)
    for k, turn in enumerate(turns):
        frames[k + 1] = frames[k] @ turn
    spin = apply(frames[:-1], Rotation.from_matrix(turns).as_rotvec())
    center, bent = vein.integrate_spine(delta, rotation(0.5 * spin) @ frames[:-1])
    frame = rotation(m.t[:, None] * spin[m.j]) @ frames[m.j]
    foot = leaf.spine[m.j] + m.t[:, None] * delta[m.j]
    s = m.s
    amplitude = 0.032 * leaf.width * strength / leaf.moduli.lamina_stiffness
    wave = 4 * s + wave_phase
    flutter = amplitude * s**1.6 * np.sin(wave)
    offset = apply(frame, m.x - foot + (flutter * m.weight)[:, None] * leaf.normal)
    pos = center[m.j] + m.t[:, None] * bent[m.j] + offset
    petiole_turn = pitch * leaf.e2 + yaw * leaf.normal
    hinge = branch @ rotation(petiole_turn)
    points = anchor + apply(hinge, pos)
    # Standalone blade probes may specify a virtual parent behind the rib.
    # The coupled solver instead supplies the measured interface below.
    if not coupled:
        tangent = leaf.tangents[0]
        extent = max((base - rig.tree.nodes[leaf.node]) @ tangent, 1e-10)
        t = np.clip(((base - m.x) @ tangent) / extent, 0, 1)
        w = t * t * (3 - 2 * t)
        diff = anchor + apply(branch, m.x - base) - points
        points += w[:, None] * diff
    if material is not None or not flutter_enabled:
        return points, None, None
    j = m.j[: len(leaf.ids)]
    sl = slice(len(j))
    dt_ds = m.arc[-1] / np.diff(m.arc)[j]
    along = bent[j] - apply(frame[sl], delta[j]) + np.cross(spin[j], offset[sl])
    derivative = amplitude * (1.6 * s**0.6 * np.sin(wave) + 4 * s**1.6 * np.cos(wave))
    grad = (derivative * m.weight)[:, None] * m.ds + flutter[:, None] * m.grad
    jac = (
        frame[sl]
        + (along * dt_ds[:, None])[:, :, None] * m.ds[sl, None, :]
        + apply(frame[sl], leaf.normal)[:, :, None] * grad[sl, None, :]
    )
    jac = hinge @ jac
    if not coupled:
        grad = (-6 * t[sl] * (1 - t[sl]) / extent)[:, None] * tangent
        jac += w[sl, None, None] * (branch - jac) + diff[sl, :, None] * grad[:, None, :]
    return points, jac, None


def _parent_field(r, leaf, stem_field, means, jac):
    m = leaf.material
    x = m.x[m.near]
    if leaf.parent_kind == "stem":
        p, j = stem_field(x, leaf.contact_bind)
    else:
        ids = m.sources
        maps = jac[ids]
        y = means[ids] + apply(maps, x[:, None] - r.points[ids])
        p = np.einsum("nk,nki->ni", m.weights, y)
        j = np.einsum("nk,nkij->nij", m.weights, maps)
        j += np.einsum("nki,nkj->nij", y - p[:, None], m.dw)
    k = np.searchsorted(m.near, leaf.anchor_index)
    u, _, vh = np.linalg.svd(j[k])
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return SimpleNamespace(points=p, jac=j, origin=p[k], frame=u @ vh)


def _coupled(rig, leaf, phase, parent, flutter, material):
    m = leaf.material
    n = len(leaf.ids)
    # Evaluate the elastic map at the pivot too, even on a curved or reversed rib.
    p, j, _ = _blade(rig, leaf, phase, parent.origin, parent.frame, False, flutter, coupled=True)
    shift = parent.origin - p[leaf.anchor_index]
    start = 0
    if material is not None:
        p = _blade(
            rig, leaf, phase, parent.origin, parent.frame, False, flutter, material, coupled=True
        )[0]
        start = n
    p += shift
    sl = slice(np.searchsorted(m.near, start), None)
    rows = m.near[sl]
    diff = p[rows - start] - parent.points[sl]
    p[rows - start] = parent.points[sl] + m.blend[rows, None] * diff
    if material is None and flutter:
        count = np.searchsorted(rows, n)
        ids = rows[:count]
        jp = parent.jac[:count]
        j[ids] = (
            jp
            + m.blend[ids, None, None] * (j[ids] - jp)
            + diff[:count, :, None] * m.blend_grad[ids, None, :]
        )
    if rig.tree.seams is None:
        # For a single unambiguous collar compensate axial extension due to
        # the off-axis hinge, without changing position or slope on the seam.
        cid = leaf.record["midrib_curve_id"]
        k = next(i for i, c in enumerate(leaf.owned, 1) if c.curve_id == cid)
        rib = slice(leaf.offsets[k] - start, leaf.offsets[k + 1] - start)
        direction = parent.frame @ (leaf.spine[-1] - leaf.spine[0])
        weight = m.blend * m.s
        tangent = np.diff(p[rib], axis=0)
        change = np.diff(weight[start:][rib])[:, None] * direction
        factor = 0.0
        for _ in range(3):
            d = tangent + factor * change
            derivative = np.sum(unit(d) * change)
            if abs(derivative) < 0.2 * m.arc[-1]:
                break
            factor += (m.arc[-1] - np.linalg.norm(d, axis=1).sum()) / derivative
        p += factor * weight[start:, None] * direction
        if material is None and flutter:
            grad = m.blend[:, None] * m.ds + m.s[:, None] * m.blend_grad
            j += factor * direction[None, :, None] * grad[:n, None]
    return p, j, None


def deform_botanical_lines(lines, nodes, paths, tree_map):
    curves = []
    limbs = [dict(limb, spine_3d=nodes[limb["node_ids"]]) for limb in lines.stem_limbs]
    joints = lines.junctions_3d.copy()
    for c in lines.curves:
        p = paths.get(c.curve_id)
        if p is None and c.stem_limb_id >= 0:
            limb = limbs[c.stem_limb_id]
            p = tree_map(c.points_3d, np.asarray(limb["node_ids"]))
        if p is None:
            p = tree_map(c.points_3d, None) if c.parent_node_id >= 0 else c.points_3d
        curves.append(replace(c, points_3d=p, tangents_3d=unit(np.gradient(p, axis=0))))
        for idx, q in zip(c.junction_ids, (p[0], p[-1])):
            if idx >= 0:
                joints[idx] = q
    records = [
        dict(
            rec,
            petiole_3d=curves[rec["midrib_curve_id"]].points_3d[0],
            apex_3d=curves[rec["midrib_curve_id"]].points_3d[-1],
        )
        for rec in lines.leaf_records
    ]
    return replace(
        lines, curves=curves, junctions_3d=joints, stem_limbs=limbs, leaf_records=records
    )


def _closest_margin_offsets(x, owner, rims, seeds):
    """Prune contiguous segment blocks against an upper bound from the rest correspondence."""
    edges = np.diff(rims, axis=1)
    length2 = np.maximum(np.sum(edges**2, axis=-1), 1e-20)
    blocks = np.minimum(np.arange(0, edges.shape[1], 8)[:, None] + np.arange(8), edges.shape[1] - 1)
    low = np.minimum(rims[:, :-1], rims[:, 1:])[:, blocks].min(axis=2)
    high = np.maximum(rims[:, :-1], rims[:, 1:])[:, blocks].max(axis=2)

    def project(points, chart, idx):
        delta = points - rims[chart, idx]
        direction = edges[chart, idx]
        t = np.clip(np.sum(delta * direction, axis=-1) / length2[chart, idx], 0, 1)
        return delta - t[..., None] * direction

    result = np.empty_like(x, dtype=float)
    for lo in range(0, len(x), 1024):
        sl = slice(lo, lo + 1024)
        points, chart = x[sl], owner[sl]
        seed = project(points, chart, seeds[sl])
        upper = np.sum(seed**2, axis=1)
        separation = np.maximum(
            np.maximum(low[chart] - points[:, None], points[:, None] - high[chart]), 0
        )
        possible = np.sum(separation**2, axis=2) <= upper[:, None] * (1 + 1e-12) + 1e-24
        possible[np.arange(len(chart)), seeds[sl] // 8] = True
        row, block = np.nonzero(possible)
        delta = project(points[row, None], chart[row, None], blocks[block])
        d2 = np.sum(delta**2, axis=2)
        index = np.argmin(d2, axis=1)
        dist = d2[np.arange(len(row)), index]
        # np.nonzero enumerates blocks in segment order, including ties at a vertex.
        starts = np.flatnonzero(np.r_[True, np.diff(row) != 0])
        best = np.minimum.reduceat(dist, starts)
        winners = np.flatnonzero(dist == best[row])
        first = winners[np.r_[True, np.diff(row[winners]) != 0]]
        result[sl] = delta[first, index[first]]
    return result


def _update_bounds(rig, edit, geometry, nodes, paths, legacy, diagnostics):
    jac = geometry
    a = edit.bundle.anchors

    # Transport material half-spaces by inverse transpose, including sheet and
    # centerline bounds. Rebind the tube to the actual posed graph stations.
    def normal_transform(ids, normal):
        dual = np.linalg.solve(jac[ids].transpose(0, 2, 1), normal[:, :, None])[:, :, 0]
        return unit(dual), np.linalg.norm(dual, axis=1).clip(1e-20)

    normal, stretch = normal_transform(a.indices, a.inward_normal_3d)
    movable = np.linalg.norm(normal, axis=1) > 0.5
    a.inward_normal_3d[movable] = normal[movable]
    a.d_perp[movable] /= stretch[movable]
    a.edge_tangent_3d[:] = unit(apply(jac[a.indices], a.edge_tangent_3d))
    a.surface_normal_3d[:] = unit(np.cross(a.edge_tangent_3d, a.inward_normal_3d))
    for ids, n, cap in edit.bundle.additional_constraints:
        dual, mag = normal_transform(ids, n)
        n[:] = dual
        cap /= mag
    # The transported plane is a local approximation to a curved boundary.
    # Also fit a half-space at the closest point of the actual posed margin.
    groups = {}
    for leaf in rig.leaves:
        rows = leaf.rows[a.curve_anchored_mask[leaf.rows]]
        if len(rows):
            rim = paths[leaf.record["margin_curve_id"]]
            groups.setdefault(len(rim), []).append((rows, rim, leaf.wall_seed))
    wall = []
    for size, group in groups.items():
        rows = np.concatenate([rows for rows, _, _ in group])
        owner = np.repeat(np.arange(len(group)), [len(rows) for rows, _, _ in group])
        rims = np.stack([rim for _, rim, _ in group])
        if not diagnostics:
            ids = a.indices[rows]
            offset = _closest_margin_offsets(
                edit.cloud.means[ids], owner, rims, np.concatenate([seed for _, _, seed in group])
            )
            sheet = a.surface_normal_3d[rows]
            offset -= dot(offset, sheet)[:, None] * sheet
            wall.append((ids, unit(offset), a.kappa_row[rows] * np.linalg.norm(offset, axis=1)))
            continue
        edges = np.diff(rims, axis=1)
        length2 = np.maximum(np.sum(edges**2, axis=-1), 1e-20)
        batch = max(1, 32768 // size)
        for lo in range(0, len(rows), batch):
            group_rows = rows[lo : lo + batch]
            k = owner[lo : lo + batch]
            ids = a.indices[group_rows]
            offsets = edit.cloud.means[ids, None] - rims[k, :-1]
            t = np.clip(np.sum(offsets * edges[k], axis=-1) / length2[k], 0, 1)
            offsets -= t[..., None] * edges[k]
            closest = np.sum(offsets**2, axis=-1).argmin(1)
            offset = offsets[np.arange(len(ids)), closest]
            sheet = a.surface_normal_3d[group_rows]
            offset -= dot(offset, sheet)[:, None] * sheet
            wall.append(
                (ids, unit(offset), a.kappa_row[group_rows] * np.linalg.norm(offset, axis=1))
            )
    if wall:
        edit.bundle.additional_constraints += (tuple(np.concatenate(col) for col in zip(*wall)),)
    stem = next(e for e in rig.graph.entities if e.archetype == STEM)
    model = stem.stem_graph
    canonical = (
        (nodes - model.source_origin)
        @ model.source_to_canonical_rotation.T
        * model.normalization_scale
    )
    posed_model = replace(model, node_xyz=canonical, source_means_sha256=None, mesh_metadata={})
    edit.graph.entities[stem.entity_id] = replace(stem, stem_graph=posed_model)
    rest = rig.bundle.stem_anchors
    ids = rest.ids
    binding = posed_model.model()
    binding.update(surface_ids=np.arange(len(ids)), surface_edge=rest.source_edge_id)
    sub = replace(edit.cloud, **{k: v[ids] for k, v in vars(edit.cloud).items()})
    posed = build_anchors(
        cloud_rows(sub),
        binding,
        protected=np.ones(len(ids), bool),
        candidate_cache=rig.tree.candidate_cache,
    )
    posed.ids = ids
    rows = np.flatnonzero(a.entity_id == stem.entity_id)
    a.d_perp[rows] = posed.clearance
    a.inward_normal_3d[rows] = posed.normal
    a.radial_mask = a.radial_mask.copy()
    a.radial_mask[rows] = posed.clearance > 0
    edit.bundle.stem_anchors = posed
    if legacy:
        return
    use = a.constraint_mask
    ids = a.indices[use]
    cap = a.kappa_row[use] * a.d_perp[use]
    sigma = spread(edit.cloud, ids, a.inward_normal_3d[use])
    bad = sigma > cap * 0.99999
    edit.cloud.scales[ids[bad]] *= (0.99997 * cap[bad] / sigma[bad])[:, None]
    refresh(edit.cloud, ids[bad])
    enforce_additional_constraints(edit.cloud, edit.bundle)
    certify_ply_constraints(edit.cloud, edit.bundle)


def prepare_periodic_contacts(rig):
    """Bake one loop of contact controls for subsequent random phase access."""
    field = rig.tree.seams
    if field is None:
        return
    field.phases = np.arange(20) * (2 * np.pi / 20)
    for leaf in field.parts:
        leaf.tip_probe = _material(leaf.spine[-1:], leaf.spine, [], leaf.width)
    samples, tips = zip(*[_step(rig, t, False, False, sample=True) for t in field.phases])
    field.prepare(samples, tips)
    return samples, tips


def _step(rig, phase, legacy, diagnostics=True, *, sample=False, mechanics_only=False):
    r = rig.tree
    edit = _start(rig.cloud, rig.graph, rig.bundle)
    cloud = edit.cloud
    cfg = rig.air.cfg
    if cfg.periodic_loop:
        phase = float(phase % (2 * np.pi))
    elif not sample:
        # Slowly varying advection speed for unlooped playback.
        phase += 0.14 * np.sin(phase / np.sqrt(3.0))
    vec, radius, angles = _branch_load(rig, phase)

    frames = None if legacy else _collar_frames(r, vec, radius)

    def stem_field(x, bind, rigid=False):
        if legacy:
            return _global(rig, x, phase)
        if bind is None:
            bind = r.active[r.tree.query(x)[1]]
        return _collars(r, x, bind, frames, radius, rigid)

    nodes, rot = stem_field(r.nodes, r.station_bind, True)
    ids = rig.bundle.stem_anchors.ids
    pos, j = stem_field(r.points[ids], r.bind[ids])
    jac = np.broadcast_to(np.eye(3), (len(cloud.means), 3, 3)).copy()
    jac[ids] = j
    cloud.means[ids] = pos
    idx = r.extra_stem
    if len(idx):
        cloud.means[idx], jac[idx] = stem_field(r.points[idx], r.bind[idx])
    paths = {}
    for key, bind in r.stem_curve_bindings.items():
        p = rig.lines.curves[key].points_3d.copy()
        moving = bind >= 0
        if moving.any():
            p[moving] = stem_field(p[moving], bind[moving], True)[0]
        paths[key] = p
    limb_curves = [c for c in rig.lines.curves if c.stem_limb_id >= 0 and c.curve_id not in paths]
    if limb_curves:
        bind = np.concatenate(
            [rig.lines.stem_limbs[c.stem_limb_id]["node_ids"] for c in limb_curves]
        )
        points = np.concatenate([c.points_3d for c in limb_curves])
        moved = stem_field(points, bind, True)[0]
        cuts = np.cumsum([len(c.points_3d) for c in limb_curves])[:-1]
        paths.update((c.curve_id, pts) for c, pts in zip(limb_curves, np.split(moved, cuts)))
    probes = {}
    control = None
    geometry = jac.copy() if legacy else jac
    tracking = []
    absolute, margin, midrib = [], [], []
    projected = not legacy and r.seams is not None and not sample
    for leaf in [] if projected else r.order:
        n = leaf.node
        base = leaf.spine[0]
        attachment = (
            base
            if np.array_equal(nodes[n], r.nodes[n]) and np.array_equal(rot[n], np.eye(3))
            else nodes[n] + rot[n] @ (base - r.nodes[n])
        )
        anchor, branch = (
            _global(rig, base[None], phase) if legacy else (attachment[None], rot[n : n + 1])
        )
        if leaf.grounded:
            leaf = copy(leaf)
            leaf.soft = 0.0
            anchor, branch = base[None], np.eye(3)[None]
        if legacy or leaf.grounded:

            def evaluate(flutter=True, material=None):
                return _blade(rig, leaf, phase, anchor[0], branch[0], legacy, flutter, material)

        elif r.mechanics in ("M0", "M3") or (r.mechanics == "M2" and leaf.virtual):
            parent = vein.parent_pose(r, leaf, stem_field, cloud.means, jac)

            def evaluate(flutter=True, material=None):
                return vein.pose_blade(rig, leaf, phase, parent, flutter, material)

        else:
            parent = _parent_field(r, leaf, stem_field, cloud.means, jac)

            def evaluate(flutter=True, material=None):
                return _coupled(rig, leaf, phase, parent, flutter, material)

        p, j, derivative = evaluate()
        threshold = 0.655 if r.mechanics in ("M0", "M3") and not leaf.grounded else 0.0
        if not legacy and np.linalg.det(j).min() <= threshold:
            leaf = copy(leaf)
            for _ in range(12 if r.seams is None else 1):
                leaf.soft *= 0.8 if threshold else 0.5
                p, j, derivative = evaluate()
                if np.linalg.det(j).min() > threshold:
                    break
        if mechanics_only and threshold and hasattr(leaf, "gauge"):
            probes[leaf.record["entity_id"]] = (leaf, parent)
        if legacy:
            geometry[leaf.ids] = derivative
        if diagnostics:
            tracer = evaluate(material=leaf.tracers)[0]
            tracking.append(np.linalg.norm(tracer - p[len(leaf.ids) :], axis=1).max())
            quiet = evaluate(False)[0]
            delta = np.linalg.norm(p - quiet, axis=1)
        ids = leaf.ids
        cloud.means[ids] = p[: len(ids)]
        jac[ids] = j[: len(ids)]
        for c, lo, hi in zip(leaf.owned, leaf.offsets[1:-1], leaf.offsets[2:]):
            samples = r.curve_samples.get((leaf.record["entity_id"], c.curve_id))
            if samples is None:
                paths[c.curve_id] = p[lo:hi]
            else:
                paths[c.curve_id][samples] = p[lo:hi]
            if diagnostics and (c.vein_order == 1 or c.is_closed_margin):
                (midrib if c.vein_order else margin).append(np.mean(delta[lo:hi]))
        if not diagnostics:
            continue
        rec = leaf.record
        mid = paths[rec["midrib_curve_id"]]

        absolute.append(np.linalg.norm(mid[0] - nodes[n]))
    if sample:
        # Independent response energy is a scalar budget only. No recorded
        # station is used as the constraint or pivot of a coupled blade.
        tips = []
        vec[r.child[r.primary]] = _evaluate(r.reference, phase)
        ref = _collar_frames(r, vec, radius)
        nodes, rot = _collars(r, r.nodes, r.station_bind, ref, radius, True)
        for leaf in r.seams.parts:
            k = leaf.contact_node
            anchor = nodes[k] + rot[k] @ (leaf.spine[0] - r.nodes[k])
            tip = _blade(
                rig, leaf, phase, anchor, rot[k], False, False, leaf.tip_probe, coupled=True
            )[0]
            tips.append(tip[0])
        return r.seams.controls(r, cloud.means, jac), np.array(tips)
    if projected:
        # A nonnegative periodic kernel preserves the convex edge bounds
        # before the final arclength solve.
        if not hasattr(r.seams, "samples"):
            prepare_periodic_contacts(rig)
        weights = np.cos(0.5 * (r.seams.phases - phase)) ** 28
        disp = np.einsum("i,ijk->jk", weights / weights.sum(), r.seams.samples)
        for leaf in rig.leaves:
            for c in leaf.owned:
                if (leaf.record["entity_id"], c.curve_id) not in r.curve_samples:
                    paths[c.curve_id] = c.points_3d.astype(float).copy()
        control = r.seams.project(r, cloud.means, jac, paths, disp)
        if diagnostics:
            # Re-evaluate the fitted map on the independent curve tracers.
            # The quiet-control flutter test isolates the free blade mode.
            for leaf, start in zip(r.seams.parts, r.seams.cuts):
                tracer = leaf.tracers
                idx = np.arange(start, start + len(tracer.x))
                ref = tracer.x + r.seams.splines[0][idx] @ control
                active = _blade(
                    rig, leaf, phase, leaf.spine[0], np.eye(3), False, True, tracer, coupled=True
                )[0]
                quiet = _blade(
                    rig, leaf, phase, leaf.spine[0], np.eye(3), False, False, tracer, coupled=True
                )[0]
                delta = np.linalg.norm(active - quiet, axis=1)
                eid = leaf.record["entity_id"]
                for c, lo, hi in zip(leaf.owned, leaf.offsets[1:-1], leaf.offsets[2:]):
                    samples = r.curve_samples.get((eid, c.curve_id), slice(None))
                    actual = paths[c.curve_id][samples]
                    sl = slice(lo - len(leaf.ids), hi - len(leaf.ids))
                    tracking.append(np.linalg.norm(actual - ref[sl], axis=1).max())
                    if c.vein_order == 1 or c.is_closed_margin:
                        (midrib if c.vein_order else margin).append(delta[sl].mean())
                mid = paths[leaf.record["midrib_curve_id"]]
                absolute.append(np.linalg.norm(mid[0] - nodes[leaf.node]))
    if not legacy and r.mechanics == "M3":
        vein.reconcile(r, cloud.means)
    cloud.means[r.support] = rig.cloud.means[r.support]
    jac[r.support] = np.eye(3)
    geometry[r.support] = np.eye(3)
    if mechanics_only:
        return SimpleNamespace(
            points=cloud.means, jacobian=jac, paths=paths, control=control, probes=probes
        )
    ids = np.flatnonzero(np.any(jac != np.eye(3), axis=(1, 2)))
    if np.any(np.linalg.det(jac[ids]) <= 0):
        raise ValueError("Folded wind deformation")
    if legacy:
        cloud.quats_wxyz[ids] = Rotation.from_matrix(jac[ids] @ _rotation(cloud, ids)).as_quat()[
            :, [3, 0, 1, 2]
        ]
    else:
        _set_factor(cloud, ids, jac[ids] @ (_rotation(cloud, ids) * cloud.scales[ids, None, :]))
    refresh(cloud, ids)
    _update_bounds(rig, edit, geometry, nodes, paths, legacy, diagnostics)
    lines = deform_botanical_lines(rig.lines, nodes, paths, lambda x, b: stem_field(x, b)[0])
    if not diagnostics:
        return SimpleNamespace(
            jacobian=jac,
            cloud=cloud,
            bundle=edit.bundle,
            graph=edit.graph,
            lines=lines,
            nodes=nodes,
            angles=angles,
            metrics={},
        )
    child = r.child[r.primary]
    parent = r.parent[child]
    # Sample coincident child/parent collar rings under independent subtree bindings.
    axis = unit(r.nodes[child] - r.nodes[parent])
    side = unit(np.cross(axis, np.eye(3)[abs(axis).argmin(1)]))
    rays = np.arange(8) * np.pi / 4
    ring = r.nodes[parent, None, :] + radius[child, None, None] * (
        np.cos(rays)[None, :, None] * side[:, None]
        + np.sin(rays)[None, :, None] * np.cross(axis, side)[:, None]
    )
    caps = [stem_field(ring.reshape(-1, 3), ns.repeat(8))[0] for ns in (parent, child)]
    if legacy:
        rest_axis = apply(rot[parent], axis)
        new_axis = unit(nodes[child] - nodes[parent])
        angles = np.arctan2(
            np.linalg.norm(np.cross(rest_axis, new_axis), axis=1), dot(rest_axis, new_axis)
        )
    support = r.support
    arc_drift = []
    junction_errors = []
    for leaf in rig.leaves:
        mid = paths[leaf.record["midrib_curve_id"]]
        junction_errors.append(np.linalg.norm(mid[0] - paths[leaf.record["margin_curve_id"]][0]))
        arc_drift.append(
            abs(np.linalg.norm(np.diff(mid, axis=0), axis=1).sum() / leaf.material.arc[-1] - 1)
            * 100
        )
    metrics = dict(
        **contact.measure(r.surface, cloud.means),
        min_det_j=float(np.linalg.det(jac).min()),
        **contact.attachment_gaps(r, cloud.means),
        absolute_node_gap_max=max(absolute),
        station_angle_deg_max=np.rad2deg(angles.max()),
        root_drift_max=np.linalg.norm(
            (nodes - r.nodes)[r.parent == np.arange(len(nodes))], axis=1
        ).max(),
        fork_collar_gap_max=np.linalg.norm(caps[0] - caps[1], axis=1).max(),
        basal_support_drift_max=np.linalg.norm(
            cloud.means[support] - rig.cloud.means[support], axis=1
        ).max(initial=0),
        midrib_arc_length_drift_pct=max(arc_drift),
        margin_flutter=np.mean(margin),
        midrib_flutter=np.mean(midrib),
        line_to_leaf_detachment_max=max(tracking),
        petiole_curve_closure_max=max(junction_errors),
    )
    return SimpleNamespace(
        jacobian=jac,
        cloud=cloud,
        bundle=edit.bundle,
        graph=edit.graph,
        lines=lines,
        nodes=nodes,
        angles=angles,
        metrics=metrics,
    )


def step_botanical_aeroelastic_wind(rig, phase_rad, *, diagnostics: bool = True):
    """Pose geometry, ink and material bounds at a phase measured in radians."""
    return _step(rig, phase_rad, False, diagnostics)


def step_legacy_global_pca_wind_baseline(rig, phase_rad):
    """Evaluate the global-pivot and straight-PCA control in the same atmosphere."""
    return _step(rig, phase_rad, True)
