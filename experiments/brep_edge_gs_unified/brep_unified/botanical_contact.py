"""Rest-space surface graph, organ hierarchy and independent strain probes."""

from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .schema_and_io import BRepConfig, SHELL, PLANE
from .unified_clamping import nearest_segments, unit, dot


def _propagate(edges, costs, labels, valid):
    # Multi-source Dijkstra needs only edges incident on the unknown set.
    i, j = edges.T
    use = valid[i] & valid[j] & ((labels[i] < 0) | (labels[j] < 0))
    if not use.any():
        return
    i, j = edges[use].T
    graph = csr_matrix((costs[use], (i, j)), shape=(len(labels),) * 2)
    seeds = np.flatnonzero(valid & (labels >= 0))
    _, _, source = dijkstra(
        graph, directed=False, indices=seeds, min_only=True, return_predecessors=True
    )
    take = (source >= 0) & (labels < 0)
    labels[take] = labels[source[take]]


def surface_graph(r, cloud, graph, owners, stem_id, anchors):
    x = r.points
    active = cloud.opacities >= BRepConfig().active_opacity_min
    ids = np.flatnonzero(active)
    tree = cKDTree(x[ids])
    sp = np.median(tree.query(x[ids], k=2, workers=6)[0][:, 1])
    if sp <= 0:
        raise ValueError("Degenerate active Gaussian spacing")
    edges = ids[tree.query_pairs(3.5 * sp, output_type="ndarray")].astype(np.int32)
    i, j = edges.T
    delta = x[i] - x[j]
    rest = np.linalg.norm(delta, axis=1)
    # Only propagation edges need the normal penalties.
    unknown = owners < 0
    unknown[anchors] = False
    # Include owned residual stem rows which need a second bind propagation.
    unknown |= (owners == stem_id) & ~r.stem
    needed = unknown[i] | unknown[j]
    normals = Rotation.from_quat(cloud.quats_wxyz[:, [1, 2, 3, 0]]).as_matrix()
    normals = normals[np.arange(len(x)), :, cloud.scales.argmin(1)]
    # Crossing a sheet costs more than travelling in either tangent plane.
    costs = rest.copy()
    z = delta[needed]
    costs[needed] = rest[needed] + abs(dot(z, normals[i[needed]])) + abs(dot(z, normals[j[needed]]))
    owners[anchors] = stem_id
    _propagate(edges, costs, owners, active)
    free = np.flatnonzero(owners < 0)
    known = np.flatnonzero(owners >= 0)
    owners[free] = owners[known[cKDTree(x[known]).query(x[free])[1]]]
    stem = owners == stem_id
    r.extra_stem = np.flatnonzero(stem & ~r.stem)
    r.bind[r.extra_stem] = -1
    _propagate(edges, costs, r.bind, active & stem)
    orphan = np.flatnonzero(stem & (r.bind < 0))
    child = r.child[r.primary]
    seg = nearest_segments(x[orphan], r.nodes[r.parent[child]], r.nodes[child])[0]
    r.bind[orphan] = child[seg]
    roots = r.parent == np.arange(len(r.nodes))
    height = (x @ r.up - min(r.nodes[roots] @ r.up)) / sp
    support = np.isin(
        owners, [e.entity_id for e in graph.entities if e.archetype in (SHELL, PLANE)]
    )
    # A wholly low fragment may itself be the tip of an aerial chain.
    cross = (owners[i] != owners[j]) & ~support[i] & ~support[j]
    elevated = set(
        owners[np.r_[i[cross & stem[j] & (height[j] > 32)], j[cross & stem[i] & (height[i] > 32)]]]
    )
    a, b = owners[i[cross & ~stem[i] & ~stem[j]]], owners[j[cross & ~stem[i] & ~stem[j]]]
    while True:
        count = len(elevated)
        elevated.update(a[np.isin(b, list(elevated))])
        elevated.update(b[np.isin(a, list(elevated))])
        if len(elevated) == count:
            break
    for k in set(owners[r.pinned & ~stem & ~support]) - elevated:
        mask = owners == k
        basal = np.mean(r.pinned[mask]) > 0.25
        touch = np.r_[i[mask[i] & stem[j]], j[mask[j] & stem[i]]]
        if basal and np.percentile(height[mask], 95) < 32 and height[touch].max(initial=0) < 20:
            support[mask] = True
    support |= stem & r.pinned
    r.below_base = r.pinned
    r.pinned = r.support = support
    boundary = np.r_[i[stem[i] & support[j]], j[stem[j] & support[i]]]
    r.grounded_nodes = np.zeros(len(r.nodes), bool)
    for n in np.unique(r.bind[np.r_[boundary, np.flatnonzero(stem & support)]]):
        while n >= 0 and not r.grounded_nodes[n]:
            r.grounded_nodes[n] = True
            n = r.parent[n]
    r.surface = SimpleNamespace(
        active=active, owners=owners, stem=stem, edges=edges, spacing=sp, rest=rest, stem_id=stem_id
    )


def _interfaces(surface, support):
    owners = surface.owners
    i, j = surface.edges.T
    cross = (owners[i] != owners[j]) & ~support[i] & ~support[j]
    pairs = surface.edges[cross]
    pairs = np.vstack([pairs, pairs[:, ::-1]])
    labels = owners[pairs]
    order = np.lexsort(labels.T)
    zones = {}
    for block in np.split(order, np.flatnonzero(np.diff(labels[order], axis=0).any(1)) + 1):
        if len(block):
            k, parent = labels[block[0]]
            zones.setdefault(k, {})[parent] = pairs[block]
    return zones


def _primary(r, pairs):
    """Grow one contact neighborhood, rejecting remote branch brushes."""
    bind = r.bind[pairs[:, 1]]
    node = np.bincount(bind).argmax()
    reached = {node}
    for _ in range(5):
        reached.update({j for i in reached for j, _ in r.adj[i]})
    keep = np.isin(bind, list(reached))
    # A continuous bark seam can span arbitrarily many short stations.
    if not keep.all():
        x = r.points[pairs[:, 0]]
        while True:
            near = cKDTree(x[keep]).query(x[~keep])[0] < 5 * r.surface.spacing
            if not near.any():
                break
            keep[~keep] = near
    return pairs[keep], node


def _collar(m, contact, parent_x, parent_ids, sp, span):
    distance, nearest = cKDTree(contact).query(m.x)
    length = max(0.24 * span, 8 * sp)
    t = np.clip((distance - 1.5 * sp) / length, 0, 1)
    m.blend = t * t * (3 - 2 * t)
    m.blend_grad = (6 * t * (1 - t) / length)[:, None] * unit(m.x - contact[nearest])
    m.near = np.flatnonzero(t < 1)
    d, idx = cKDTree(parent_x).query(m.x[m.near], k=list(range(1, min(len(parent_ids), 8) + 1)))
    m.sources = parent_ids[idx]
    # Normalized inverse-quartic Shepard weights and their spatial derivatives.
    h = np.maximum(d, 1e-9 * sp) ** 2
    w = h**-2
    m.weights = w / w.sum(1, keepdims=True)
    g = -4 * (m.x[m.near, None] - parent_x[idx]) / h[:, :, None]
    m.dw = m.weights[:, :, None] * (g - np.sum(m.weights[:, :, None] * g, axis=1, keepdims=True))


class _BridgeGraph:
    """Prim cut on a fixed complete component graph with lazy edge weights.

    Box distances give admissible heap keys. Resolve only edges that can
    win the cut, querying the smaller point set against the larger tree.
    """

    def __init__(self, r, attached, pending):
        s = r.surface
        self.x = r.points
        valid = np.flatnonzero(s.active & ~r.support)
        ids = valid[np.argsort(s.owners[valid], kind="stable")]
        self.rows = {
            s.owners[g[0]]: g
            for g in np.split(ids, np.flatnonzero(np.diff(s.owners[ids])) + 1)
            if len(g)
        }
        self.inactive = {k: l.ids for k, l in pending.items() if k not in self.rows}
        self.trees = {}
        self.used = set()
        self.heap = []
        keys = list(attached) + list(pending)
        self.index = {k: i for i, k in enumerate(keys)}
        points = [self.x[self.rows.get(k, self.inactive.get(k, []))] for k in keys]
        lo = np.array([a.min(0, initial=np.inf) for a in points])
        hi = np.array([a.max(0, initial=-np.inf) for a in points])
        gap = lo[:, None] - hi
        self.bound = np.linalg.norm(np.maximum(0, np.maximum(gap, gap.transpose(1, 0, 2))), axis=2)

    def closest(self, attached, pending):
        from heapq import heappush, heappop

        if (
            self.inactive
            and not self.inactive.keys() <= self.rows.keys()
            and pending.keys() <= self.inactive.keys()
        ):
            self.rows.update(self.inactive)
            self.used.clear()
            self.heap.clear()
        for pid in attached.keys() - self.used:
            self.used.add(pid)
            if pid in self.rows and pid not in self.inactive:
                for k in pending.keys() & self.rows.keys():
                    heappush(
                        self.heap, (self.bound[self.index[k], self.index[pid]], -1, -1, pid, k)
                    )
        while self.heap:
            d, a, b, pid, k = heappop(self.heap)
            if k not in pending:
                continue
            if a >= 0:
                # Legacy nearest queries minimize the fixed row first within
                # each parent, then compare (distance, free, fixed) across parents.
                ties = [(d, a, b, pid, k)]
                while self.heap and self.heap[0][0] == d:
                    item = heappop(self.heap)
                    if item[-1] in pending:
                        ties.append(item)
                per_parent = {}
                for item in sorted(ties, key=lambda v: (v[2], v[1])):
                    per_parent.setdefault(item[3], item)
                winner = min(per_parent.values())
                for item in ties:
                    if item != winner:
                        heappush(self.heap, item)
                return winner[1:3]
            left, right = self.rows[k], self.rows[pid]
            reverse = len(left) > len(right)
            src, dst, target = (right, left, k) if reverse else (left, right, pid)
            if target not in self.trees:
                self.trees[target] = cKDTree(self.x[dst])
            # One sparse sample supplies an upper bound for the full query.
            tree = self.trees[target]
            limit = np.inf
            if len(src) > 64:
                limit = np.nextafter(tree.query(self.x[src[::32]])[0].min(), np.inf)
            dist, ix = tree.query(self.x[src], distance_upper_bound=limit)
            if not np.isfinite(dist.min()):
                dist, ix = tree.query(self.x[src])
            m = dist.argmin()
            if not reverse:
                ties = np.flatnonzero(dist == dist[m])
                if len(ties) > 1:
                    m = ties[ix[ties].argmin()]
            a, b = src[m], dst[ix[m]]
            if reverse:
                a, b = b, a
            heappush(self.heap, (dist[m], a, b, pid, k))
        raise ValueError("No active component to bridge")


def attach(r, leaves, *, local=False):
    """Strongest first within each contact tier. Bridge gaps only after exhausting contacts."""
    s = r.surface
    x = r.points
    zones = _interfaces(s, r.support)
    attached = {s.stem_id: None}
    pending = {}
    r.order = []
    for leaf in leaves:
        leaf.grounded = bool(r.support[leaf.ids].all())
        if leaf.grounded:
            r.order.append(leaf)
        else:
            pending[leaf.record["entity_id"]] = leaf
    bridges = None
    while pending:
        tier = []
        for k in pending:
            links = zones.get(k, {})
            choices = links.keys() & attached.keys()
            if not choices:
                continue
            parent = max(choices, key=lambda p: len(links[p]))
            if s.stem_id in choices:
                # Defer a fragment with only incidental stem contact to its dominant seam.
                best = max(links, key=lambda p: len(links[p]))
                if (
                    len(links[best]) > 3 * len(links[s.stem_id])
                    and best in pending
                    and len(pending[best].ids) > len(pending[k].ids)
                ):
                    continue
            tier.append((k, parent, links[parent]))
        if not tier:
            # Closest component pair (including disconnected scans). Keep its
            # measured gap, never count a virtual bridge as a touching pair.
            if bridges is None:
                bridges = _BridgeGraph(r, attached, pending)
            a, b = bridges.closest(attached, pending)
            tier = [(s.owners[a], s.owners[b], np.array([[a, b]]))]
        for k, parent, pairs in tier:
            leaf = pending.pop(k)
            leaf.parent_kind = "stem" if parent == s.stem_id else "leaf"
            leaf.parent_id = parent
            if parent == s.stem_id:
                pairs, node = _primary(r, pairs)
            else:
                node = attached[parent].contact_node
            leaf.node = leaf.contact_node = node
            leaf.interface = pairs
            ids = np.unique(pairs[:, 0])
            sources = np.unique(pairs[:, 1])
            leaf.contact_points = x[ids]
            modal = pairs[r.bind[pairs[:, 1]] == node, 1] if parent == s.stem_id else pairs[:, 1]
            center = np.median(x[modal], axis=0)
            leaf.anchor_index = np.linalg.norm(x[ids] - center, axis=1).argmin()
            leaf.contact_center = x[ids[leaf.anchor_index]]
            leaf.anchor_index = np.searchsorted(leaf.ids, ids[leaf.anchor_index])
            if not local:
                _collar(
                    leaf.material,
                    leaf.contact_points,
                    x[sources],
                    sources,
                    s.spacing,
                    leaf.material.arc[-1],
                )
                leaf.contact_bind = r.bind[leaf.material.sources[:, 0]]
            r.order.append(leaf)
            attached[k] = leaf
    i, j = s.edges.T
    stem = s.stem
    moving = ~r.support
    leaf = moving & ~stem
    s.groups = dict(
        stem_leaf=(stem[i] & leaf[j]) | (stem[j] & leaf[i]),
        stem_stem=stem[i] & stem[j],
        in_leaf=leaf[i] & (s.owners[i] == s.owners[j]),
        leaf_leaf=leaf[i] & leaf[j] & (s.owners[i] != s.owners[j]),
        support_moving=moving[i] != moving[j],
    )


def strain(surface, points):
    i, j = surface.edges.T
    d = points[i] - points[j]
    return (np.sqrt(dot(d, d)) - surface.rest) / surface.spacing


def measure(surface, points):
    tear = strain(surface, points)
    result = {}
    for name, mask in surface.groups.items():
        values = tear[mask]
        result[name + "_tear_max_sp"] = values.max(initial=0)
    for name in ("stem_leaf_interface", "parent_child_interface"):
        values = tear[surface.groups[name]]
        result[name + "_tear_max_sp"] = values.max(initial=0)
        result[name + "_tear_p95_sp"] = np.percentile(values, 95) if len(values) else 0.0
        result[name + "_over_3sp"] = int((values > 3).sum())
    result["all_tear_p95_sp"], result["all_tear_p99_sp"] = np.percentile(tear, [95, 99])
    result["all_over_3sp"] = int((tear > 3).sum())
    return result


def interface_masks(r):
    s = r.surface
    n = len(s.active)
    key = s.edges[:, 0].astype(np.int64) * n + s.edges[:, 1]
    candidates = np.flatnonzero(s.owners[s.edges[:, 0]] != s.owners[s.edges[:, 1]])
    for kind, name in (("stem", "stem_leaf_interface"), ("leaf", "parent_child_interface")):
        parts = [leaf.interface for leaf in r.order if getattr(leaf, "parent_kind", "") == kind]
        pairs = np.sort(np.vstack(parts), axis=1) if parts else np.empty((0, 2), int)
        mask = np.zeros(len(s.edges), bool)
        mask[candidates] = np.isin(key[candidates], pairs[:, 0].astype(np.int64) * n + pairs[:, 1])
        s.groups[name] = mask


class SeamField:
    """C1 quadratic spline projection for incompatible charts and closed contact cycles.

    A single tree cannot satisfy two different parent maps along a long seam.
    Sample the local affine jets on a common rest lattice. Limit the displacement
    differences of adjacent control points (the coefficients of the derivative
    splines). All evaluations, including ink, use the same partition of unity.
    """

    def __init__(self, r, leaves, *, separate=False):
        s = r.surface
        self.h = 16 * s.spacing
        self.parts = [l for l in leaves if not l.grounded]
        self.aerial = np.array([not r.below_base[l.ids].any() for l in self.parts])
        if not self.aerial.any():
            self.aerial[:] = True
        self.cuts = np.cumsum(
            [len(r.points)] + [len(l.material.x) - len(l.ids) for l in self.parts]
        )
        self.x = np.vstack([r.points] + [l.material.x[len(l.ids) :] for l in self.parts])
        coord = self.x / self.h
        base = np.floor(coord + 0.5).astype(int)
        t = coord - base
        w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2], axis=1)
        dw = np.stack([t - 0.5, -2 * t, t + 0.5], axis=1) / self.h
        delta = np.indices((3, 3, 3)).reshape(3, -1) - 1
        stride = np.cumprod(np.r_[1, np.ptp(base, axis=0)[:2] + 5])
        keys = (base - base.min(0) + 2) @ stride
        if separate:
            # A disjoint integer address interval per organ, including
            # the derivative stencil and one empty guard layer.
            owner = np.concatenate(
                [s.owners]
                + [
                    np.full(len(l.material.x) - len(l.ids), l.record["entity_id"])
                    for l in self.parts
                ]
            )
            block = stride[-1] * (np.ptp(base[:, 2]) + 6)
            keys += owner * block
        grid, idx = np.unique(keys[:, None] + stride @ delta, return_inverse=True)
        idx = idx.reshape(len(keys), -1).astype(np.int32)
        self.grid, self.stride, self.offset, self.block = (
            grid,
            stride,
            base.min(0),
            block if separate else 0,
        )
        self.lock = np.zeros(len(grid), bool)
        self.lock[idx[: len(r.points)][r.support]] = True
        local = grid % block if separate else grid
        xyz = (local[:, None] // stride) % np.r_[stride[1:] // stride[:-1], np.ptp(base[:, 2]) + 5]
        xyz = (xyz + base.min(0) - 2) * self.h
        ids = np.flatnonzero(s.active)
        if separate:
            self.src = np.empty(len(grid), int)
            for eid in np.unique(owner):
                rows = np.flatnonzero(grid // block == eid)
                part = ids[s.owners[ids] == eid]
                if not len(part):
                    part = np.flatnonzero(s.owners == eid)
                self.src[rows] = part[cKDTree(r.points[part]).query(xyz[rows])[1]]
        else:
            self.src = ids[cKDTree(r.points[ids]).query(xyz)[1]]
        self.arm = xyz - r.points[self.src]
        i, axis = np.nonzero(np.isin(grid[:, None] + stride, grid))
        self.edges = i, np.searchsorted(grid, grid[i] + stride[axis])
        self.splines = []
        for derivative in (-1, 0, 1, 2):
            count = len(self.x) if derivative == -1 else len(r.points)
            vals = np.ones((count, 27))
            for k in range(3):
                vals *= (dw if derivative == k else w)[:count, delta[k] + 1, k]
            self.splines.append(
                csr_matrix(
                    (vals.ravel(), idx[:count].ravel(), np.arange(count + 1) * 27),
                    shape=(count, len(grid)),
                )
            )

        # Keep at least one original pair within the contact radius on
        # each attachment, even where the rest seam is only one splat wide.
        rows = s.edges[s.groups["stem_stem"]]
        self.n_wood = len(rows)
        self.seam_slices = []
        parts = [rows]
        start = len(rows)
        for leaf in self.parts:
            i, j = leaf.interface.T
            if len(i) and np.linalg.norm(r.points[i] - r.points[j], axis=1).min() < 3.5 * s.spacing:
                parts.append(leaf.interface)
                self.seam_slices.append(slice(start, start + len(i)))
                start += len(i)
        if separate:
            # A translational null mode per free block can pin the primary
            # attachment without imposing a local Newton stretch on its grid.
            self.seam_slices = []
            self.pins = []
            for leaf in r.order:
                if leaf.grounded or not len(leaf.interface) or leaf.virtual:
                    continue
                a, b = leaf.interface.T
                k = np.linalg.norm(r.points[a] - r.points[b], axis=1).argmin()
                nodes = np.flatnonzero(grid // block == leaf.record["entity_id"])
                self.pins.append((nodes, self.splines[0][b[k]] - self.splines[0][a[k]]))
        indices, edges = np.unique(np.vstack(parts), return_inverse=True)
        self.boundary = self.splines[0][indices]
        self.chords = edges.reshape(-1, 2)
        self.rest_x = r.points[indices]
        self.limits = np.full(start, 3.4995 * s.spacing)
        self.limits[: self.n_wood] = s.rest[s.groups["stem_stem"]] + 0.94 * s.spacing

    def probe(self, x, owners):
        """Spline basis for external material gauges. Extend empty cells
        by their nearest lattice value on the same organ."""
        coord = x / self.h
        base = np.floor(coord + 0.5).astype(int)
        t = coord - base
        w = np.stack([0.5 * (0.5 - t) ** 2, 0.75 - t * t, 0.5 * (0.5 + t) ** 2], axis=1)
        delta = np.indices((3, 3, 3)).reshape(3, -1) - 1
        origin = base - self.offset + 2
        key = (origin @ self.stride + self.block * owners)[:, None] + self.stride @ delta
        idx = np.searchsorted(self.grid, key).clip(0, len(self.grid) - 1)
        missing = self.grid[idx] != key
        if missing.any():
            rows, cols = np.nonzero(missing)
            labels = owners[rows] if self.block else np.zeros_like(rows)
            for eid in np.unique(labels):
                use = labels == eid
                ids = (
                    np.flatnonzero(self.grid // self.block == eid)
                    if self.block
                    else np.arange(len(self.grid))
                )
                xyz = self.arm[ids] + self.x[self.src[ids]]
                a, b = rows[use], cols[use]
                idx[a, b] = ids[
                    cKDTree(xyz).query((origin[a] + delta.T[b] + self.offset - 2) * self.h)[1]
                ]
        weights = np.prod([w[:, delta[k] + 1, k] for k in range(3)], axis=0)
        return csr_matrix(
            (weights.ravel(), idx.ravel(), np.arange(len(x) + 1) * 27),
            shape=(len(x), len(self.grid)),
        )

    def controls(self, r, means, jac):
        ids = self.src
        u, _, vh = np.linalg.svd(jac[ids])
        u[np.linalg.det(u @ vh) < 0, :, -1] *= -1
        rigid = u @ vh
        disp = means[ids] - r.points[ids] + np.einsum("nij,nj->ni", rigid - np.eye(3), self.arm)
        disp[self.lock] = 0
        i, j = self.edges
        # Accelerated gradient of the sum of squared distances to the
        # admissible edge balls. The graph Laplacian has norm at most 12.
        prev = disp
        for k in range(600):
            diff = disp[j] - disp[i]
            length = np.sqrt(dot(diff, diff))
            excess = length - 0.135 * self.h
            if excess.max() < 0.01 * self.h:
                break
            use = excess > 0
            a, b = i[use], j[use]
            corr = (excess[use] / (12 * length[use]))[:, None] * diff[use]
            np.add.at(disp, a, corr)
            np.add.at(disp, b, -corr)
            disp[self.lock] = 0
            prev, disp = disp, disp + (k / (k + 3)) * (disp - prev)
        return disp

    def prepare(self, samples, tips):
        apex = []
        for leaf, start in zip(self.parts, self.cuts):
            cid = leaf.record["midrib_curve_id"]
            k = next(i for i, c in enumerate(leaf.owned, 1) if c.curve_id == cid)
            apex.append(start + leaf.offsets[k + 1] - len(leaf.ids) - 1)
        probe = self.splines[0][apex]
        paths = np.stack([probe @ y for y in samples])
        weights = np.cos((self.phases[:, None] - self.phases) / 2) ** 28
        paths = np.einsum("ij,jkl->ikl", weights / weights.sum(1, keepdims=True), paths)
        budget = np.var(np.asarray(tips)[:, self.aerial], axis=0).sum() / self.aerial.mean()
        gain = np.sqrt(budget / max(np.var(paths, axis=0).sum(), 1e-20))
        self.gain = np.clip(gain, 0.4, 1.17)
        if self.block:
            # Independent calibration. An impulse on one organ cannot
            # change the normalization of another organ.
            gains = np.ones(len(self.grid))
            for leaf, ref, path in zip(
                self.parts, np.swapaxes(tips, 0, 1), np.swapaxes(paths, 0, 1)
            ):
                ratio = np.var(ref, axis=0).sum() / max(np.var(path, axis=0).sum(), 1e-20)
                gains[self.grid // self.block == leaf.record["entity_id"]] = np.clip(
                    np.sqrt(ratio), 0.4, 1.17
                )
            self.gain = gains[:, None]
        self.samples = np.stack(samples) * self.gain
        # Each integrated length is a scalar holonomic constraint. Restrict
        # Newton corrections to the support of the rib basis functions.
        ribs = [np.arange(a - len(l.spine) + 1, a + 1) for a, l in zip(apex, self.parts)]
        i = np.concatenate([rib[:-1] for rib in ribs])
        self.segment = self.x[i + 1] - self.x[i]
        self.lengths = np.array([l.material.arc[-1] for l in self.parts])
        self.difference = self.splines[0][i + 1] - self.splines[0][i]
        self.mobile = np.flatnonzero(~self.lock)
        from scipy.sparse import eye

        i, j = self.edges
        n = len(self.lock)
        graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
        graph = (graph + graph.T)[self.mobile][:, self.mobile]
        self.filter = eye(len(self.mobile), format="csr") * 0.54 + graph * (0.46 / 6)
        self.segment_owner = np.repeat(np.arange(len(ribs)), [len(a) - 1 for a in ribs])
        self.segment_start = np.flatnonzero(np.r_[True, np.diff(self.segment_owner) != 0])

    def constrain(self, disp):
        from scipy.sparse import vstack

        pins = []
        for _ in range(16):
            d = self.segment + self.difference @ disp
            lengths = np.linalg.norm(d, axis=1)
            error = self.lengths - np.add.reduceat(lengths, self.segment_start)
            # An axial correction near a woody fork can consume the strain
            # reserve. Add the limiting chord to the active set if necessary.
            if pins or np.max(abs(error) / self.lengths) < 1e-10:
                y = self.rest_x + self.boundary @ disp
                i, j = self.chords.T
                chord = y[j] - y[i]
                stretch = np.linalg.norm(chord, axis=1) - self.limits
                worst = stretch[: self.n_wood].argmax() if self.n_wood else None
                added = False
                if worst is not None and stretch[worst] > 1e-7 and worst not in pins:
                    pins.append(worst)
                    added = True
                for sl in self.seam_slices:
                    nearest = sl.start + stretch[sl].argmin()
                    if stretch[nearest] > 1e-7 and not any(sl.start <= p < sl.stop for p in pins):
                        pins.append(nearest)
                        added = True
                if not added and (
                    np.max(abs(error) / self.lengths) < 1e-10
                    and abs(stretch[pins]).max(initial=0) < 1e-7
                ):
                    break
                if pins:
                    error = np.r_[error, -stretch[pins]]
                    basis = self.boundary[j[pins]] - self.boundary[i[pins]]
                    normal = unit(chord[pins])
            gradients = []
            for axis, component in enumerate(unit(d).T):
                mat = csr_matrix(
                    (component, (self.segment_owner, np.arange(len(d)))),
                    shape=(len(self.lengths), len(d)),
                )
                g = mat @ self.difference
                if pins:
                    g = vstack([g, basis.multiply(normal[:, axis, None])], format="csr")
                gradients.append(g[:, self.mobile])
            filtered = [g @ self.filter @ self.filter for g in gradients]
            gram = sum((g @ g.T).toarray() for g in filtered)
            impulse = np.linalg.solve(gram + 1e-9 * np.eye(len(error)), error)
            disp[self.mobile] += self.filter @ (
                self.filter @ np.stack([g.T @ impulse for g in filtered], axis=1)
            )
        return disp

    def project(self, r, means, jac, paths, disp):
        disp = self.constrain(disp)
        if self.block:
            for nodes, pin in self.pins:
                disp[nodes] += pin @ disp
        y = self.x + self.splines[0] @ disp
        means[:] = y[: len(means)]
        jac[:] = np.eye(3) + np.stack([a @ disp for a in self.splines[1:]], axis=2)
        for leaf, start in zip(self.parts, self.cuts):
            for curve, lo, hi in zip(leaf.owned, leaf.offsets[1:-1], leaf.offsets[2:]):
                cid = curve.curve_id
                rows = r.curve_samples.get((leaf.record["entity_id"], cid), slice(None))
                offset = start - len(leaf.ids)
                paths[cid][rows] = y[offset + lo : offset + hi]
        return disp


def attachment_gaps(r, points):
    """World gap past the contact radius when an entire attachment loses contact.

    A single stretched pair is strain, reported separately by measure(). A
    detached petiole has no remaining neighbor on its original parent seam.
    Virtual links across pre-existing gaps are excluded.
    """
    limit = 3.5 * r.surface.spacing
    gaps = []
    for leaf in r.order:
        if leaf.grounded:
            continue
        a, b = leaf.interface.T
        if np.linalg.norm(r.points[a] - r.points[b], axis=1).min() < limit:
            gaps.append(max(0.0, np.linalg.norm(points[a] - points[b], axis=1).min() - limit))
    return dict(
        petiole_stem_detachment_max=max(gaps, default=0.0),
        petiole_stem_detachment_mean=np.mean(gaps) if gaps else 0.0,
    )
