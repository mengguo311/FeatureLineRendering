"""Rooted-forest skinning with rigid petiole groups and analytic collar derivatives."""

from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation
from .geometry import normalize
from .stem_gaussian_clamping import (
    source_space,
    covariance,
    encode,
    radial_sigma,
    congruence,
    set_columns,
)
from .vanilla_sh3 import xyz, cols


def build_articulated_plant_rig(rows, g, a, *, infer_canopy=True):
    nodes = source_space(g, g["node_xyz"])
    edges = g["edge_nodes"]
    primary = np.flatnonzero(g["edge_group"] == 1)
    adj = [[] for _ in nodes]
    for e in primary:
        i, j = edges[e]
        adj[i].append((j, e))
        adj[j].append((i, e))
    active = np.unique(edges[primary])
    graph = coo_matrix((np.ones(len(primary)), edges[primary].T), shape=(len(nodes),) * 2)
    _, cc = connected_components(graph, directed=False)
    up = g["source_to_canonical_rotation"][2]
    roots = []
    parent = np.full(len(nodes), -1)
    child = np.full(len(edges), -1)
    depth = np.zeros(len(nodes))
    dist = np.zeros(len(nodes))
    order = []
    for comp in np.unique(cc[active]):
        ns = active[cc[active] == comp]
        opts = np.intersect1d(ns, g.get("anchor_node", [])).astype(int)
        if not len(opts):
            opts = ns
        root = int(opts[(nodes[opts] @ up).argmin()])
        roots.append(root)
        stack = [root]
        parent[root] = root
        while stack:
            i = stack.pop()
            order.append(i)
            for j, e in adj[i]:
                if j == parent[i]:
                    continue
                if parent[j] >= 0:
                    raise ValueError("Primary component contains a cycle")
                parent[j] = i
                child[e] = j
                depth[j] = depth[i] + 1
                dist[j] = dist[i] + np.linalg.norm(nodes[j] - nodes[i])
                stack.append(j)
    # DFS intervals make subtree membership constant-time for each vertex.
    enter = np.zeros(len(nodes), int)
    enter[order] = np.arange(len(order))
    end = enter + 1
    for i in reversed(order):
        end[parent[i]] = max(end[parent[i]], end[i])
    tree = cKDTree(nodes[active])
    p = xyz(rows).astype(float)
    bind = active[tree.query(p)[1]]
    stem = np.zeros(len(rows), bool)
    stem[a.ids] = True
    margin = np.median(g["edge_radius"][primary]) / g["normalization_scale"]
    pinned = p @ up < min(nodes[roots] @ up) - margin
    basal_nodes = np.asarray(roots)
    candidate = np.flatnonzero(~stem & ~pinned)
    clusters = 0
    if infer_canopy and len(candidate):
        pt = p[candidate]
        d, k = cKDTree(pt).query(pt, k=min(7, len(pt)))
        if len(pt) > 1:
            # Mutual short kNN links follow contiguous laminae. Restrict
            # cross-sheet links using the shortest Gaussian axis at each end.
            from .stem_gaussian_clamping import matrix

            scales = cols(rows[candidate], "scale", 3)
            normal = matrix(rows[candidate])[np.arange(len(pt)), :, scales.argmin(1)]
            near = k[:, 1:]
            dr = normalize(pt[near] - pt[:, None, :])
            tangent = abs(np.einsum("nkj,nj->nk", dr, normal)) < 0.78
            tangent &= abs((dr * normal[near]).sum(2)) < 0.78
            aligned = abs(np.einsum("nkj,nj->nk", normal[near], normal)) > 0.55
            mutual = (d[:, 1:] <= d[near, -1]) & (d[:, 1:] < 1.4 * margin)
            i, j = np.nonzero(mutual & (tangent | aligned))
            links = coo_matrix((np.ones(len(i)), (i, k[i, j + 1])), shape=(len(pt),) * 2)
            clusters, label = connected_components(links, directed=False)
        else:
            clusters, label = 1, np.array([0])
        # Use the closest part of each cluster to find its petiole, so blade
        # size and asymmetry do not shift the attachment toward a distant trunk.
        d, k = tree.query(pt, k=min(5, len(active)))
        preferred = np.array([len(adj[n]) == 1 and n not in basal_nodes for n in active])
        score = d - 0.5 * margin * preferred[k]
        pick = np.argmin(score, axis=1)
        idx = np.arange(len(pt))
        ranking = np.lexsort((score[idx, pick], label))
        first = ranking[np.r_[True, np.diff(label[ranking]) != 0]]
        bind[candidate] = active[k[first, pick[first]]][label]
    hit = child[a.source_edge_id] >= 0
    bind[a.ids[hit]] = child[a.source_edge_id[hit]]
    return SimpleNamespace(
        rows=rows,
        anchors=a,
        nodes=nodes,
        edges=edges,
        primary=primary,
        parent=parent,
        child=child,
        enter=enter,
        end=end,
        depth=depth,
        dist=dist,
        up=up,
        adj=adj,
        active=active,
        bind=bind,
        pinned=pinned,
        points=p,
        stem=stem,
        clusters=int(clusters),
        radii=g["edge_radius"] / g["normalization_scale"],
        tree=tree,
    )


def directives(rig, angle=28.0):
    r = rig
    choices = []
    for e in r.primary:
        j = r.child[e]
        i = r.parent[j]
        ns = r.active[(r.enter[r.active] >= r.enter[j]) & (r.enter[r.active] < r.end[j])]
        arm = r.nodes[ns[np.argmax(r.dist[ns])]] - r.nodes[i]
        fork = len(r.adj[i]) >= 3
        # When a component has no fork, actuate a substantial free limb at
        # an interior station, keeping its anchored basal portion fixed.
        fraction = r.dist[i] / max(r.dist[ns].max(), 1e-12)
        if not fork and not 0.35 <= fraction <= 0.55:
            continue
        score = np.linalg.norm(arm) * np.sqrt(r.radii[e].mean())
        choices.append((fork, score, e, i, arm))
    if not choices:
        e = max(
            r.primary, key=lambda k: np.linalg.norm(r.nodes[r.edges[k, 1]] - r.nodes[r.edges[k, 0]])
        )
        j = r.child[e]
        i = r.parent[j]
        choices.append((False, 0.0, e, i, r.nodes[j] - r.nodes[i]))
    chosen = []
    for fork, _, e, i, arm in sorted(choices, key=lambda x: (x[0], x[1]), reverse=True):
        if any(
            prev == i
            or (r.enter[r.child[old]] <= r.enter[r.child[e]] < r.end[r.child[old]])
            or (r.enter[r.child[e]] <= r.enter[r.child[old]] < r.end[r.child[e]])
            for prev, old, _, _ in chosen
        ):
            continue
        axis = np.cross(normalize(arm), r.up)
        if np.linalg.norm(axis) < 0.05:
            axis = np.cross(normalize(arm), np.eye(3)[abs(arm).argmin()])
        chosen.append((i, e, normalize(axis), angle if not chosen else -angle))
        if len(chosen) == 2:
            break
    return [(e, axis, ang) for _, e, axis, ang in chosen]


def field(r, points, bind, commands, rigid_at=None, cut=False, derivative=False):
    """Compose child-local rotations first, including the outer-product Jacobian."""
    p = points.copy()
    attachment = None if rigid_at is None else rigid_at.copy()
    mats = np.broadcast_to(np.eye(3), (len(p), 3, 3)).copy() if derivative else None
    for e, axis, angle in sorted(commands, key=lambda cmd: r.depth[r.child[cmd[0]]], reverse=True):
        j = r.child[e]
        pivot = r.nodes[r.parent[j]]
        use = np.flatnonzero((bind >= 0) & (r.enter[bind] >= r.enter[j]) & (r.enter[bind] < r.end[j]))
        if not len(use) or not angle:
            continue
        delta = p[use] - pivot
        sample = delta if attachment is None else attachment[use] - pivot
        length = np.linalg.norm(sample, axis=1)
        rad = r.radii[e, int(r.edges[e, 1] == r.parent[j])]
        t = np.clip((length - rad) / (1.5 * rad), 0, 1)
        w = np.ones(len(use)) if cut else t * t * (3 - 2 * t)
        axis = normalize(np.asarray(axis, float))
        radians = np.deg2rad(angle)
        rot = Rotation.from_rotvec((radians * w)[:, None] * axis).as_matrix()
        q = np.einsum("nij,nj->ni", rot, delta)
        p[use] = pivot + q
        if attachment is not None:
            attachment[use] = pivot + np.einsum("nij,nj->ni", rot, sample)
        if derivative:
            if not cut and attachment is None:
                grad = normalize(sample) * (radians * 6 * t * (1 - t) / (1.5 * rad))[:, None]
                rot += np.cross(axis, q)[:, :, None] * grad[:, None, :]
            mats[use] = rot @ mats[use]
    return p, mats


def pose(r, commands, cut=False):
    rows = r.rows.copy()
    a = r.anchors
    ids = a.ids[~r.pinned[a.ids]]
    anchor = ~r.pinned[a.ids]
    stem_pos, J = field(r, r.points[ids], r.bind[ids], commands, cut=cut, derivative=True)
    if (np.linalg.det(J) <= 0).any():
        raise ValueError("Folded stem collar")
    changed = np.any(J != np.eye(3), axis=(1, 2))
    cov = (
        J[changed] @ covariance(rows[ids[changed]]) @ J[changed].transpose(0, 2, 1)
        if changed.any()
        else None
    )
    if changed.any():
        encode(rows, ids[changed], cov)
    for k, v in zip("xyz", stem_pos.T):
        rows[k][ids] = v
    n = normalize(np.linalg.solve(J.transpose(0, 2, 1), a.normal[anchor, :, None])[:, :, 0])
    # Measure the pushed-forward tube wall along the transported normal.
    wall = r.points[ids] - a.normal[anchor] * a.clearance[anchor, None]
    moved_wall = field(r, wall, r.bind[ids], commands, cut=cut)[0]
    clearance = ((stem_pos - moved_wall) * n).sum(1)
    sigma = radial_sigma(rows[ids], n)
    inside = (a.clearance[anchor] > 0) & (clearance > 0)
    adjust = inside & (sigma > 0.48 * clearance)
    if adjust.any():
        encode(
            rows,
            ids[adjust],
            congruence(
                covariance(rows[ids[adjust]]), n[adjust], 0.47999 * clearance[adjust] / sigma[adjust]
            ),
        )
    errors = np.count_nonzero((radial_sigma(rows[ids], n) > 0.48 * clearance) & inside)
    errors += np.count_nonzero((a.clearance[anchor] > 0) & (clearance <= 0))
    leaf = np.flatnonzero(~r.stem & ~r.pinned)
    # A single rigid motion per attachment node exactly preserves cluster shape.
    ns = r.active
    centers, rot = field(r, r.nodes[ns], ns, commands, rigid_at=r.nodes[ns], cut=cut, derivative=True)
    index = np.zeros(len(r.nodes), int)
    index[ns] = np.arange(len(ns))
    owners = index[r.bind[leaf]]
    move = np.any(rot[owners] != np.eye(3), axis=(1, 2))
    leaf, owners = leaf[move], owners[move]
    if len(leaf):
        coords = centers[owners] + np.einsum(
            "nij,nj->ni", rot[owners], r.points[leaf] - r.nodes[ns[owners]]
        )
        for k, v in zip("xyz", coords.T):
            rows[k][leaf] = v
        quat = Rotation.from_quat(np.roll(cols(rows[leaf], "rot", 4), -1, axis=1))
        q = (Rotation.from_matrix(rot[owners]) * quat).as_quat()
        set_columns(rows, "rot", leaf, np.roll(q, 1, axis=1))
    return rows, int(errors)


def pose_articulated_plant(rig, commands):
    return pose(rig, commands)


def pose_uncoupled_rigid_baseline(rig, commands):
    return pose(rig, commands, True)


def fork_gap(r, commands, cut=False):
    gaps = []
    for e, _, _ in commands:
        j = r.child[e]
        i = r.parent[j]
        axis = normalize(r.nodes[j] - r.nodes[i])
        u = normalize(np.cross(axis, np.eye(3)[abs(axis).argmin()]))
        theta = np.arange(64) * 2 * np.pi / 64
        ring = r.nodes[i] + r.radii[e, int(r.edges[e, 1] == i)] * (
            np.cos(theta[:, None]) * u + np.sin(theta[:, None]) * np.cross(axis, u)
        )
        caps = [field(r, ring, np.full(len(ring), node), commands, cut=cut)[0] for node in (i, j)]
        gaps.append(np.linalg.norm(caps[0] - caps[1], axis=1).max())
    return float(max(gaps, default=0.0))
