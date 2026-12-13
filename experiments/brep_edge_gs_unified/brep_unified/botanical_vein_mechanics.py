"""Organ-local material parameters, welds and reduced blade dynamics."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components

from .unified_clamping import unit, dot


@dataclass(frozen=True)
class VeinMaterialConfig:
    """Relative bending moduli at constant mass."""

    midrib_stiffness: float = 1.0
    lateral_vein_stiffness: float = 1.0
    lamina_stiffness: float = 1.0
    petiole_stiffness: float = 1.0

    def __post_init__(self):
        if any(not np.isfinite(x) or x <= 0 for x in vars(self).values()):
            raise ValueError("Relative stiffness must be positive and finite")


def classify(r):
    """Only inferred attachment edges and broad tangent seams transmit tension."""
    from .botanical_contact import _interfaces

    s = r.surface
    groups = s.groups
    zones = _interfaces(s, r.support)
    leaves = {l.record["entity_id"]: l for l in r.order if not l.grounded}
    continuation = []
    r.links = {}
    for eid, l in leaves.items():
        if r.mechanics in ("M0", "M3"):
            # A sampled weld may contain the root of the rod itself.
            # Enforce that Dirichlet datum before integrating the rod.
            ids = np.unique(l.interface[:, 0])
            dist = np.linalg.norm(r.points[ids] - l.spine[0], axis=1)
            if dist.min() < 1e-7 * s.spacing:
                idx = ids[dist.argmin()]
                l.anchor_index = np.searchsorted(l.ids, idx)
                l.contact_center = r.points[idx]
        a, b = l.interface.T
        l.virtual = np.min(np.linalg.norm(r.points[a] - r.points[b], axis=1)) > 3.5 * s.spacing
        if l.virtual:
            continue
        r.links[tuple(sorted((eid, l.parent_id)))] = "WELD"
    for eid, l in leaves.items():
        for pid, pairs in zones.get(eid, {}).items():
            if pid not in leaves or pid >= eid:
                continue
            parent = leaves[pid]
            a, b = [np.unique(p) for p in pairs.T]
            # A long, tangential, edge-to-edge join. Broad stacked sheets
            # have offsets normal to the surface and are collision candidates.
            x, y = r.points[a], r.points[b]
            if min(len(a), len(b)) < 8 or abs(l.normal @ parent.normal) < 0.90:
                continue
            if np.linalg.norm(np.ptp(x, axis=0)) < 8 * s.spacing:
                continue
            _, idx = cKDTree(y).query(x)
            if np.median(abs(unit(x - y[idx]) @ l.normal)) > 0.45:
                continue
            if min(len(l.ids) / len(a), len(parent.ids) / len(b)) < 3:
                continue
            key = (pid, eid)
            r.links[key] = "CONTINUATION"
            continuation.append(pairs)
    n = len(r.points)

    def keys(p):
        i, j = np.sort(p, axis=1).T
        return i.astype(np.int64) * n + j

    cont = (
        np.isin(keys(s.edges), keys(np.vstack(continuation)))
        if continuation
        else np.zeros(len(s.edges), bool)
    )
    groups["continuation"] = cont
    groups["weld"] = (groups["stem_leaf_interface"] | groups["parent_child_interface"]) & ~cont
    groups["permanent"] = groups["weld"] | cont
    groups["independent"] = groups["leaf_leaf"] & ~groups["permanent"]


def connectivity(r, a, b):
    return r.links.get(tuple(sorted((a, b))), "INDEPENDENT")


def set_modes(leaf, period):
    from .botanical_aeroelastic_wind import _response

    v = leaf.moduli
    stiffness = np.array(
        [v.petiole_stiffness, v.petiole_stiffness, v.midrib_stiffness, v.lamina_stiffness]
    )
    leaf.frequency = leaf.base_freq * np.sqrt(stiffness)
    leaf.modes = _response((leaf.loads / stiffness)[:, :, None], leaf.frequency, 0.22, period)[
        :, :, 0
    ]


def collar(leaf, spacing):
    """Shortest paths confined to one sampled surface, with a clamped rod.

    A front from a weld site stops before the nearest point of the rod.
    This Dirichlet condition keeps a collar on one side of the midrib from
    moving the opposite side. Include ink sites in the graph.
    """
    m = leaf.material
    x = m.x
    src = np.unique(np.searchsorted(leaf.ids, leaf.interface[:, 0]))
    edges = cKDTree(x).query_pairs(3.5 * spacing, output_type="ndarray")
    i, j = edges.T
    graph = csr_matrix((np.linalg.norm(x[i] - x[j], axis=1), (i, j)), shape=(len(x),) * 2)
    # Limit the collar support by both local spacing and section width.
    radius = min(1.5 * spacing, 0.1 * leaf.width)
    distance, prev, seed = dijkstra(
        graph, directed=False, indices=src, min_only=True, limit=radius, return_predecessors=True
    )
    seed[src] = src
    reachable = np.flatnonzero(seed >= 0)
    span = np.minimum(radius, 0.95 * m.midrib_distance[seed[reachable]])
    span = np.maximum(span, 1e-9 * spacing)
    core = np.minimum(1.5 * spacing, span / 4)
    t = np.clip((distance[reachable] - core) / (span - core), 0, 1)
    m.blend = np.ones(len(x))
    m.blend[reachable] = t * t * (3 - 2 * t)
    m.blend_grad = np.zeros_like(x)
    use = (t > 0) & (t < 1)
    ids = reachable[use]
    m.blend_grad[ids] = (
        unit(x[ids] - x[prev[ids]]) * (6 * t[use] * (1 - t[use]) / (span - core)[use])[:, None]
    )
    m.near = reachable[t < 1]
    m.front = distance[m.near]
    m.span = span[t < 1]
    m.core = core[t < 1]
    parent = np.unique(leaf.interface[:, 1])
    return parent


def prepare(r):
    for l in r.order:
        if l.grounded:
            continue
        parent = collar(l, r.surface.spacing)
        m = l.material
        m.source = parent[cKDTree(r.points[parent]).query(m.x[m.near])[1]]
        l.contact_bind = r.bind[m.source]
    s = r.surface
    pairs = s.edges[s.groups["permanent"]]
    r.weld_ids, local = np.unique(pairs, return_inverse=True)
    r.weld_edges = local.reshape(-1, 2)
    i, j = r.weld_edges.T
    _, r.island = connected_components(
        csr_matrix((np.ones(len(i)), (i, j)), shape=(len(r.weld_ids),) * 2), directed=False
    )
    r.weld_limit = np.minimum(s.rest[s.groups["permanent"]] + 0.07 * s.spacing, 3.499 * s.spacing)


def polar(j):
    u, _, v = np.linalg.svd(j)
    if np.linalg.det(u @ v) < 0:
        u[:, -1] *= -1
    return u @ v


def chain_frame(origin, frame, support, basis, length):
    """Dissipate the inherited part of motion relative to the woody support.

    Bound the translation by the child arc length and interpolate rotations
    on SO(3). Hard weld constraints are applied separately to incident sites.
    """
    from scipy.spatial.transform import Rotation

    delta = origin - support
    gain = 1 / (6 + np.linalg.norm(delta) / max(1e-12, 0.04 * length))
    spin = Rotation.from_matrix(frame @ basis.T).as_rotvec()
    return support + gain * delta, Rotation.from_rotvec(gain * spin).as_matrix() @ basis


def parent_pose(r, l, stem, points, jac):
    m = l.material
    if r.mechanics == "M0" or l.virtual:
        p, j = stem(l.contact_center[None], np.array([l.contact_node]))
        return SimpleNamespace(origin=p[0], frame=polar(j[0]))
    x = m.x[m.near]
    if l.parent_kind == "stem":
        p, j = stem(x, l.contact_bind)
    else:
        # Extend the parent's posed meshless chart from the closest
        # incident material vertex, including its complete affine jet.
        ids = m.source
        j = jac[ids]
        p = points[ids] + np.einsum("nij,nj->ni", j, x - r.points[ids])
    k = np.searchsorted(m.near, l.anchor_index)
    origin, frame = p[k], polar(j[k])
    if l.parent_kind == "leaf":
        base, jet = stem(l.contact_center[None], np.array([l.contact_node]))
        origin, frame = chain_frame(origin, frame, base[0], polar(jet[0]), m.arc[-1])
    return SimpleNamespace(origin=origin, frame=frame, points=p, jac=j)


def collar_jet(weight, gradient, delta, offset=None):
    """Hermite extension of a nodal collar weight in its surface chart.

    The two cubic pieces join at the sampled weight with equal slope.
    They reach 0 and 1 with zero derivative. The central slope bounds
    the transition term when the incident maps are far apart. Freeze
    chart coefficients (including the nodal map difference) when sampling
    material offsets, just as for the affine part of a meshless jet.
    """
    rate = np.linalg.norm(delta, axis=1) * np.linalg.norm(gradient, axis=1)
    slope = np.minimum(1.0, 0.18 / np.maximum(1e-15, rate))
    if offset is None:
        return weight, slope[:, None] * gradient
    travel = dot(offset, gradient)
    extent = np.where(travel >= 0, 1 - weight, weight)
    t = np.minimum(1, np.abs(travel) / np.maximum(1e-15, extent))
    h = t * (slope + t * (3 - 2 * slope + (slope - 2) * t))
    dh = (1 - t) * (slope + (6 - 3 * slope) * t)
    return weight + np.sign(travel) * extent * h, dh[:, None] * gradient


def section_weight(w, delta, distance):
    """Limit each collar correction to 1% of the local rod lever arm.

    Freeze this trust radius on the nodal jet. Hard weld inequalities
    are then imposed by reconcile on the actual incident sites only.
    """
    return np.minimum(1 - w, 0.01 * distance / np.maximum(1e-14, np.linalg.norm(delta, axis=1)))


def blend(p, j, parent, m, start):
    lo = np.searchsorted(m.near, start)
    ids = m.near[lo:]
    a = ids - start
    delta = p[a] - parent.points[lo:]
    w, grad = collar_jet(m.blend[ids], m.blend_grad[ids], delta)
    beta = section_weight(w, delta, m.midrib_distance[ids])
    grad *= (beta >= 1 - w)[:, None]
    w = 1 - beta
    p[a] -= beta[:, None] * delta
    if j is None:
        return
    count = np.searchsorted(a, len(j))
    a = a[:count]
    jp = parent.jac[lo : lo + count]
    j[a] = jp + w[:count, None, None] * (j[a] - jp) + delta[:count, :, None] * grad[:count, None, :]


def pose_blade(rig, leaf, phase, parent, flutter=True, material=None):
    from .botanical_aeroelastic_wind import _blade

    m = leaf.material

    def free(probe):
        return _blade(
            rig, leaf, phase, parent.origin, parent.frame, False, flutter, probe, coupled=True
        )

    p, j, _ = free(None)
    shift = parent.origin - p[leaf.anchor_index]
    start = 0
    if material is not None:
        p, j, _ = free(material)
        start = len(leaf.ids)
    p += shift
    if leaf.virtual:
        return p, j, None
    if material is not None and material is not leaf.tracers and rig.tree.mechanics == "M3":
        # Continue a material gauge through its nearest surface chart.
        if not hasattr(material, "site"):
            d, k = cKDTree(m.x[m.near]).query(material.x)
            t = np.clip((m.front[k] + d - m.core[k]) / (m.span[k] - m.core[k]), 0, 1)
            a = np.flatnonzero(t < 1)
            material.site = a, k[a], t[a] ** 2 * (3 - 2 * t[a])
        a, k, w = material.site
        q = parent.points[k] + np.einsum(
            "nij,nj->ni", parent.jac[k], material.x[a] - m.x[m.near[k]]
        )
        from .unified_clamping import nearest_segments

        dist = (
            nearest_segments(material.x[a], leaf.spine[:-1], leaf.spine[1:])[2]
            if len(a)
            else np.empty(0)
        )
        p[a] -= section_weight(w, p[a] - q, dist)[:, None] * (p[a] - q)
    elif rig.tree.mechanics == "M3":
        blend(p, j, parent, m, start)
    return p, j, None


def reconcile(r, points):
    """Project only the end sites of incompatible weld chords.

    Each correction is a translation in the site's local chart. Average
    concurrent updates (Jacobi) at vertices incident on several seams.
    A constant translation on a connected weld component is feasible
    even for closed loops.
    """
    ids = r.weld_ids
    y = points[ids].astype(float)
    i, j = r.weld_edges.T
    if not len(i):
        return
    for _ in range(24):
        d = y[i] - y[j]
        length = np.sqrt(dot(d, d))
        excess = length - r.weld_limit
        use = excess > 1e-5 * r.surface.spacing
        if not use.any():
            break
        a, b = i[use], j[use]
        corr = d[use] * (0.5 * excess[use] / length[use])[:, None]
        change = np.zeros_like(y)
        np.add.at(change, a, -corr)
        np.add.at(change, b, corr)
        y += change / np.maximum(1, np.bincount(np.r_[a, b], minlength=len(y)))[:, None]
    # For long, inconsistent cycles fall back to the least-squares
    # translation on the affected boundary component only.
    bad = np.linalg.norm(y[i] - y[j], axis=1) > r.weld_limit + 0.02 * r.surface.spacing
    if bad.any():
        use = np.isin(r.island, np.unique(r.island[i[bad]]))
        rest = r.points[ids[use]]
        _, labels = np.unique(r.island[use], return_inverse=True)
        shift = np.column_stack([np.bincount(labels, v) for v in (y[use] - rest).T])
        y[use] = rest + (shift / np.bincount(labels)[:, None])[labels]
    points[ids] = y


def integrate_spine(delta, midframes):
    """Integrate rotations of rest chords, never of world-space offsets."""
    bent = np.einsum("...ij,...j->...i", midframes, delta)
    return (
        np.concatenate([np.zeros_like(bent[..., :1, :]), np.cumsum(bent, axis=-2)], axis=-2),
        bent,
    )


class CausalVeinState:
    """One longitudinal bending mode per rod and frictionless contact strips.

    Spines have shape (organs, stations, 3). Each contact (i, j, n)
    pairs two overlapping monotone strips, with normal from i to j.
    Tangential motion is unconstrained. Mass denotes modal inertia, forces
    are generalized torques, q is the rotation at the distal end in radians.
    """

    def __init__(
        self,
        spines,
        axes,
        contacts=(),
        *,
        mass=1.0,
        frequency=1.0,
        damping=0.12,
        stiffness=1.0,
        restitution=0.65
    ):
        self.spines = np.asarray(spines, float)
        self.axes = unit(np.asarray(axes, float))
        delta = np.diff(self.spines, axis=1)
        length = np.linalg.norm(delta, axis=2)
        self.u = (np.cumsum(length, axis=1) - 0.5 * length) / length.sum(1, keepdims=True)
        n = len(delta)
        self.mass = np.broadcast_to(mass, (n,))
        self.omega = 2 * np.pi * np.broadcast_to(frequency, (n,)) * np.sqrt(stiffness)
        self.damping = np.asarray(damping)
        self.restitution = restitution
        self.contacts = [(a, b, unit(np.asarray(normal, float))) for a, b, normal in contacts]
        self.q = np.zeros(n)
        self.velocity = np.zeros(n)
        self.impulses = np.zeros(len(self.contacts))
        if (
            (length <= 0).any()
            or (self.mass <= 0).any()
            or not 0 <= restitution <= 1
            or not np.all(self.omega > 0)
        ):
            raise ValueError("Invalid rod or oscillator parameters")

    def geometry(self):
        from scipy.spatial.transform import Rotation

        spin = self.u[:, :, None] * self.axes[:, None]
        frames = Rotation.from_rotvec((self.q[:, None, None] * spin).reshape(-1, 3)).as_matrix()
        offset, chords = integrate_spine(
            np.diff(self.spines, axis=1), frames.reshape(*self.u.shape, 3, 3)
        )
        derivative = np.zeros_like(offset)
        derivative[:, 1:] = np.cumsum(np.cross(spin, chords), axis=1)
        return self.spines[:, :1] + offset, derivative

    def contact(self, k):
        a, b, normal = self.contacts[k]
        p, j = self.geometry()
        # The minimum of a piecewise linear gap occurs at a breakpoint
        # of one of the profiles. Recompute overlap after every update,
        # including sliding of a station along the opposing segment.
        axis = self.spines[a, -1] - self.spines[a, 0]
        axis = unit(axis - normal * (axis @ normal))
        best = np.inf
        J = np.zeros_like(self.q)
        for u, v, sign in ((a, b, 1.0), (b, a, -1.0)):
            x = p[u] @ axis
            y = p[v] @ axis
            order = np.arange(len(y))
            if y[-1] < y[0]:
                y = y[::-1]
                order = order[::-1]
            if np.any(np.diff(y) <= 0):
                raise ValueError("Contact strips must be monotone along their sliding axis")
            ids = np.flatnonzero((x >= y[0]) & (x <= y[-1]))
            if not len(ids):
                continue
            i = np.searchsorted(y, x[ids], side="right").clip(1, len(y) - 1)
            left, right = order[i - 1], order[i]
            t = (x[ids] - y[i - 1]) / (y[i] - y[i - 1])
            chord = p[v, right] - p[v, left]
            gaps = sign * ((p[v, left] + t[:, None] * chord - p[u, ids]) @ normal)
            h = gaps.argmin()
            if gaps[h] >= best:
                continue
            best = gaps[h]
            dual = sign * (normal - axis * (chord[h] @ normal) / (chord[h] @ axis))
            J[u] = -j[u, ids[h]] @ dual
            J[v] = ((1 - t[h]) * j[v, left[h]] + t[h] * j[v, right[h]]) @ dual
        return best, J


def step_causal_vein_dynamics(state, dt, f_wind, f_user, unilateral_contact=True):
    """Symplectic Euler with implicit damping and mass-metric Signorini projection."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a positive finite time step")
    s = state
    count = max(1, int(np.ceil(dt * s.omega.max() / 0.2)))
    h = dt / count
    s.impulses.fill(0)
    for _ in range(count):
        s.velocity += h * ((np.asarray(f_wind) + f_user) / s.mass - s.omega**2 * s.q)
        s.velocity /= 1 + 2 * h * s.damping * s.omega
        s.q += h * s.velocity
        if not unilateral_contact or not s.contacts:
            continue
        for iteration in range(32):
            resolved = True
            for k in range(len(s.contacts)):
                g, J = s.contact(k)
                if g > 0:
                    continue
                direction = J / s.mass
                inv = J @ direction
                if inv < 1e-16:
                    if g < -1e-10:
                        raise ValueError("Infeasible pinned collision")
                    continue
                vn = J @ s.velocity
                if vn < 0:
                    impulse = -(1 + s.restitution) * vn / inv
                    s.velocity += direction * impulse
                    s.impulses[k] += impulse
                if g < 0:
                    # Resolve curvature of the holonomic gap even if the
                    # first Newton update overshoots onto the positive side.
                    for _ in range(8):
                        s.q += direction * (1e-12 - g) / inv
                        g, J = s.contact(k)
                        if 0 <= g < 1e-10:
                            break
                        direction = J / s.mass
                        inv = J @ direction
                        if inv < 1e-16:
                            break
                    resolved = False
            if resolved:
                break
        else:
            raise ArithmeticError("Contact projection did not converge")
    return state
