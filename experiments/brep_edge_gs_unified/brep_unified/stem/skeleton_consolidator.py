"""Consolidate overlapping axis tracks before estimating a common physical caliber."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import normalize


def project(points, segments):
    axis = segments[..., 1, :] - segments[..., 0, :]
    offset = points - segments[..., 0, :]
    t = np.clip(np.sum(offset * axis, axis=-1) / np.maximum(np.sum(axis * axis, axis=-1), 1e-30), 0, 1)
    return t, np.linalg.norm(offset - t[..., None] * axis, axis=-1)


def nearest(points, segments):
    """Exact segment search. Midpoint spheres bound all potentially closer segments."""
    centers = segments.mean(1)
    tree = cKDTree(centers)
    _, seed = tree.query(points)
    t, distance = project(points, segments[seed])
    half = np.linalg.norm(segments[:, 1] - centers, axis=1).max()
    neighbors = tree.query_ball_point(points, distance + half + 1e-12)
    for i, candidates in enumerate(neighbors):
        fractions, distances = project(points[i], segments[candidates])
        j = distances.argmin()
        seed[i], t[i], distance[i] = candidates[j], fractions[j], distances[j]
    return seed, t, distance


def refresh_bindings(model):
    ids = model["surface_edge"]
    model["surface_t"], model["surface_distance"] = project(
        model["surface_xyz"], model["edge_rest_xyz"][ids]
    )
    model["edge_shell_count"] = np.bincount(ids, minlength=len(model["edge_nodes"]))


def consolidate_coaxial_stem_graph(model):
    xyz, edges = model["node_xyz"], model["edge_nodes"]
    segments, radius = xyz[edges], model["edge_radius"]
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    unit = normalize(segments[:, 1] - segments[:, 0])
    primary = model["edge_group"] == 1
    support = model["edge_shell_count"]
    anchors = set(model["anchor_node"])
    keys = np.where(model["edge_path_id"] >= 0, model["edge_path_id"], -2 - model["edge_link_id"])
    # Independently rooted trees may approach at a fork or cross in 3D. Their
    # basal separation is evidence against interpreting contact as a duplicate.
    adjacency = coo_matrix((lengths[primary], edges[primary].T), shape=(len(xyz),) * 2)
    _, component = connected_components(adjacency, directed=False)
    basal = model["anchor_node"]
    node_radius = np.zeros(len(xyz))
    np.maximum.at(node_radius, edges.ravel(), radius.ravel())
    protected = set()
    for a in basal:
        for b in basal:
            if (
                component[a] != component[b]
                and np.linalg.norm(xyz[a] - xyz[b]) > node_radius[a] + node_radius[b]
            ):
                protected.add((component[a], component[b]))
    paths = []
    for key in np.unique(keys[primary]):
        ids = np.flatnonzero(primary & (keys == key))
        ids = ids[np.argsort(model["edge_vertex_index"][ids], kind="stable")]
        for path in np.split(ids, 1 + np.flatnonzero(edges[ids[:-1], 1] != edges[ids[1:], 0])):
            paths.append(path)
    paths.sort(
        key=lambda p: (
            np.any(model["edge_kind"][p] == 0),
            bool(anchors.intersection(edges[p].ravel())),
            lengths[p][model["edge_kind"][p] == 0].sum(),
            support[p].sum(),
        ),
        reverse=True,
    )
    # Source-node aliases persist across paths, including inferred attachment links.
    alias = np.full(len(xyz), -1, int)
    parent = np.arange(len(xyz))

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    keep, ends = [], []
    edge_map = np.full(len(edges), -1, int)
    for path in paths:
        nodes = np.r_[edges[path, 0], edges[path[-1], 1]]
        redundant = np.zeros(len(path), bool)
        eligible = np.array(
            [
                i
                for i, e in enumerate(keep)
                if (component[nodes[0]], component[edges[e, 0]]) not in protected
            ],
            int,
        )
        if len(eligible):
            canon = np.asarray(keep)[eligible]
            ce = np.asarray(ends)[eligible]
            cs = xyz[ce]
            sample = segments[path].mean(1)
            near, t, d = nearest(sample, cs)
            total = radius[path].mean(1) + (
                (1 - t) * radius[canon[near], 0] + t * radius[canon[near], 1]
            )
            alignment = abs((unit[path] * normalize(cs[near, 1] - cs[near, 0])).sum(1))
            redundant = (d <= 0.90 * total) & (
                (alignment >= np.cos(np.deg2rad(35))) | (d <= 0.45 * total)
            )
            # A shared endpoint by itself is not evidence for a duplicate run.
            for run in np.split(np.arange(len(path)), 1 + np.flatnonzero(np.diff(redundant))):
                if not redundant[run[0]]:
                    continue
                attached = alias[nodes[run[0]]] >= 0 or alias[nodes[run[-1] + 1]] >= 0
                if attached and alignment[run].max() < 0.819 and len(run) < len(path):
                    redundant[run] = False
            for run in np.split(np.arange(len(path)), 1 + np.flatnonzero(np.diff(redundant))):
                if redundant[run[0]]:
                    continue
                buried = np.all(d[run] < total[run] * 0.5)
                short = lengths[path[run]].sum() < 2.5 * radius[canon[near[run]]].mean()
                if buried and short and redundant.any():
                    redundant[run] = True
            edge_map[path[redundant]] = eligible[near[redundant]]
            swallowed = np.unique(edges[path[redundant]])
            swallowed = swallowed[alias[swallowed] < 0]
            if len(swallowed):
                idx, frac, _ = nearest(xyz[swallowed], cs)
                alias[swallowed] = ce[idx, (frac > 0.5).astype(int)]
        preserve = set()
        for run in np.split(np.arange(len(path)), 1 + np.flatnonzero(np.diff(redundant))):
            if not redundant[run[0]] and lengths[path[run]].sum() >= 3.5 * model["p_med"]:
                preserve.update(path[run])
        for e in path[~redundant]:
            a, b = edges[e]
            if alias[a] < 0:
                alias[a] = a
            if alias[b] < 0:
                alias[b] = b
            a, b = alias[[a, b]]
            if root(a) == root(b):
                # Retain a long exposed continuation as an open limb at re-entry.
                if e not in preserve:
                    continue
                b = edges[e, 1]
                if root(a) == root(b):
                    # Open the cycle at the return port while retaining the full
                    # exposed span. A coincident port is a distinct graph node.
                    b = len(xyz)
                    xyz = np.vstack((xyz, segments[e, 1]))
                    parent = np.append(parent, b)
            if np.linalg.norm(xyz[a] - xyz[b]) < 1e-12:
                continue
            parent[root(b)] = root(a)
            edge_map[e] = len(keep)
            keep.append(e)
            ends.append((a, b))
    # Swallowing a span can leave two accepted islands in one source tree.
    # Replay the source incidences across those cuts in increasing physical gap.
    # Weld the lower-degree port, preserving the higher-authority axis position.
    live = np.asarray(ends)
    weld = np.arange(len(xyz))
    degree = np.bincount(live.ravel(), minlength=len(xyz))
    candidates = []
    for e in np.flatnonzero(primary):
        a, b = alias[edges[e]]
        if a >= 0 and b >= 0 and root(a) != root(b):
            candidates.append((np.linalg.norm(xyz[a] - xyz[b]), e, a, b))
    for gap, e, a, b in sorted(candidates):
        while weld[a] != a:
            a = weld[a]
        while weld[b] != b:
            b = weld[b]
        if root(a) == root(b):
            continue
        parent[root(b)] = root(a)
        if gap > radius[e].sum():
            edge_map[e] = len(keep)
            keep.append(e)
            ends.append((a, b))
        else:
            if (a in anchors, degree[a]) < (b in anchors, degree[b]):
                a, b = b, a
            weld[b] = a
            degree[a] += degree[b]
    for i in np.flatnonzero(weld != np.arange(len(weld))):
        while weld[i] != weld[weld[i]]:
            weld[i] = weld[weld[i]]
    ends = weld[np.asarray(ends)].tolist()
    alias[alias >= 0] = weld[alias[alias >= 0]]
    missing = primary & (edge_map < 0)
    if missing.any():
        edge_map[missing] = nearest(segments[missing].mean(1), xyz[np.asarray(ends)])[0]
    for e in np.flatnonzero(~primary):
        edge_map[e] = len(keep)
        keep.append(e)
        ends.append(edges[e])
        alias[edges[e]] = edges[e]
    keep = np.array(keep)
    used, compact = np.unique(ends, return_inverse=True)
    compact = compact.reshape(-1, 2)
    out = {k: (v[keep].copy() if k.startswith("edge_") else np.copy(v)) for k, v in model.items()}
    out.update(
        edge_nodes=compact,
        node_xyz=xyz[used].copy(),
        source_edge_index=keep,
        source_edge_to_canonical=edge_map,
    )
    if np.any(alias[model["anchor_node"]] < 0):
        raise ValueError("Unmapped basal anchor")
    anchor = alias[model["anchor_node"]]
    out["anchor_node"] = np.searchsorted(used, anchor)
    assert np.array_equal(used[out["anchor_node"]], anchor)
    # Blend transverse offsets only: axial sampling differences carry no center signal.
    removed = np.flatnonzero(primary & ~np.isin(np.arange(len(edges)), keep))
    target = edge_map[removed]
    mid = segments[removed].mean(1)
    cs = out["node_xyz"][compact[target]]
    t, _ = project(mid, cs)
    delta = mid - (cs[:, 0] + t[:, None] * (cs[:, 1] - cs[:, 0]))
    # Integrate along arc length to avoid giving densely resampled tracks extra mass.
    evidence = np.bincount(model["surface_edge"], weights=model["surface_weight"], minlength=len(edges))
    # Count each kernel exactly once and give unsupported segments a length prior.
    mass = lengths / model["p_med"] + evidence
    node_mass = np.bincount(compact.ravel(), np.repeat(mass[keep] * 0.5, 2), minlength=len(used))
    shift = np.zeros_like(out["node_xyz"])
    for side, w in enumerate((1 - t, t)):
        weight = w * mass[removed]
        np.add.at(node_mass, compact[target, side], weight)
        np.add.at(shift, compact[target, side], delta * weight[:, None])
    out["node_xyz"] += shift / node_mass[:, None]
    for key in ("edge_radius", "edge_radius_prior"):
        if key not in out:
            continue
        rw = np.bincount(target, mass[removed], minlength=len(keep))
        value = np.bincount(target, mass[removed] * model[key][removed].mean(1), minlength=len(keep))
        merged = rw > 0
        out[key][merged] = (out[key][merged] * mass[keep[merged], None] + value[merged, None]) / (
            mass[keep[merged]] + rw[merged]
        )[:, None]
    out["edge_rest_xyz"] = out["node_xyz"][compact]
    out["surface_edge"] = edge_map[model["surface_edge"]]
    refresh_bindings(out)
    components = connected_components(
        coo_matrix((np.ones(len(keep)), compact.T), shape=(len(used),) * 2),
        directed=False,
        return_labels=False,
    )
    assert len(keep) - len(used) + components == 0
    assert len(np.unique(np.sort(compact, axis=1), axis=0)) == len(keep)
    assert np.all(np.linalg.norm(np.diff(out["edge_rest_xyz"], axis=1), axis=2) > 0)
    return out


def physical_coverage(source, fitted, mesh=None):
    """Arc-length quadrature on original edges; distance to union of radius-swept balls."""
    rows = np.flatnonzero(source["edge_group"] == 1)
    seg = source["edge_rest_xyz"][rows]
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    counts = np.maximum(1, np.ceil(length / (0.25 * source["p_med"])).astype(int))
    edge = np.repeat(np.arange(len(rows)), counts)
    t = (np.arange(len(edge)) - np.repeat(np.cumsum(counts) - counts, counts) + 0.5) / counts[edge]
    pts = seg[edge, 0] + t[:, None] * (seg[edge, 1] - seg[edge, 0])
    rad = source["edge_radius"][rows[edge]]
    r = rad[:, 0] * (1 - t) + rad[:, 1] * t
    keep = fitted["edge_group"] == 1
    cs = fitted["edge_rest_xyz"][keep]
    cr = fitted["edge_radius"][keep]
    axis_dist = []
    tube_dist = []
    for x in np.array_split(pts, max(1, len(pts) // 64)):
        u, d = project(x[:, None], cs)
        axis_dist.extend(d.min(1))
        tube_dist.extend((d - (1 - u) * cr[:, 0] - u * cr[:, 1]).min(1))
    weight = length[edge] / counts[edge]

    def fraction(d, k):
        return float(np.average(np.asarray(d) <= k * r, weights=weight))

    e = fitted["surface_edge"]
    u = fitted["surface_t"]
    rr = (1 - u) * fitted["edge_radius"][e, 0] + u * fitted["edge_radius"][e, 1]
    for key in ("surface_ids", "surface_xyz", "surface_weight"):
        np.testing.assert_array_equal(source[key], fitted[key])
    np.testing.assert_array_equal(
        fitted["surface_edge"], fitted["source_edge_to_canonical"][source["surface_edge"]]
    )
    detached = source["edge_group"] == 2
    target = fitted["source_edge_to_canonical"][detached]
    np.testing.assert_array_equal(source["edge_rest_xyz"][detached], fitted["edge_rest_xyz"][target])
    np.testing.assert_array_equal(source["edge_radius"][detached], fitted["edge_radius"][target])
    ends = fitted["edge_nodes"]
    count = connected_components(
        coo_matrix((np.ones(len(ends)), ends.T), shape=(len(fitted["node_xyz"]),) * 2),
        directed=False,
        return_labels=False,
    )
    rank = len(ends) - len(fitted["node_xyz"]) + count
    assert rank == 0
    result = dict(
        primary_edges_before=len(rows),
        primary_edges_after=int(keep.sum()),
        samples=len(pts),
        tube_within_1r=fraction(tube_dist, 1),
        tube_within_1_5r=fraction(tube_dist, 1.5),
        axis_within_1r=fraction(axis_dist, 1),
        axis_within_1_5r=fraction(axis_dist, 1.5),
        observations=len(e),
        observations_transferred=int(
            np.count_nonzero(~np.isin(source["surface_edge"], fitted["source_edge_index"]))
        ),
        cycle_rank=int(rank),
        detached_edges_preserved=int(detached.sum()),
        observations_preserved=len(e),
        mapped_within_1_5r=float(np.mean(fitted["surface_distance"] <= 1.5 * rr)),
        mapped_within_1_5r_of_tube=float(np.mean(fitted["surface_distance"] <= 2.5 * rr)),
    )
    if mesh is not None:
        actual = distance_to_solid(pts, *mesh)
        primary_obs = fitted["edge_group"][e] == 1
        gaussian_dist = distance_to_solid(fitted["surface_xyz"][primary_obs], *mesh)
        result.update(
            obj_within_1r=fraction(actual, 1),
            obj_within_1_5r=fraction(actual, 1.5),
            primary_observations=int(primary_obs.sum()),
            primary_observations_within_1_5r_of_obj=float(
                np.mean(gaussian_dist <= 1.5 * rr[primary_obs])
            ),
        )
    return result


def distance_to_solid(points, vertices, faces):
    """Ray parity inside each closed surface, exact closest triangle outside."""
    from trimesh.triangles import closest_point

    tri = vertices[faces]
    # Choose a non-axis-aligned ray to avoid structured rings and cap vertices.
    direction = normalize(np.array([0.739, 0.377, 0.561]))
    u = normalize(np.cross(direction, [1, 0, 0]))
    rotation = np.stack((u, np.cross(direction, u), direction), axis=1)
    view = tri @ rotation
    sample = points @ rotation
    centers = view[:, :, :2].mean(1)
    bound = np.linalg.norm(view[:, :, :2] - centers[:, None], axis=2).max(1)
    tree = cKDTree(centers)
    e1 = view[:, 1] - view[:, 0]
    e2 = view[:, 2] - view[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    _, component = connected_components(
        coo_matrix(
            (np.ones(2 * len(faces)), (faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel())),
            shape=(len(vertices),) * 2,
        ),
        directed=False,
    )
    inside = np.zeros(len(points), bool)
    for start in range(0, len(points), 128):
        batch = sample[start : start + 128]
        for j, candidates in enumerate(tree.query_ball_point(batch[:, :2], bound.max() + 1e-12)):
            ids = np.asarray(candidates, int)
            ids = ids[np.abs(det[ids]) > 1e-18]
            x, y = (batch[j, :2] - view[ids, 0, :2]).T
            a = (x * e2[ids, 1] - y * e2[ids, 0]) / det[ids]
            b = (y * e1[ids, 0] - x * e1[ids, 1]) / det[ids]
            z = view[ids, 0, 2] + a * e1[ids, 2] + b * e2[ids, 2]
            hits = ids[(a >= 0) & (b >= 0) & (a + b <= 1) & (z > batch[j, 2])]
            inside[start + j] = np.any(np.bincount(component[faces[hits, 0]]) % 2)
    dist = np.zeros(len(points))
    outer = np.flatnonzero(~inside)
    if len(outer):
        center = tri.mean(1)
        tree = cKDTree(center)
        bound = np.linalg.norm(tri - center[:, None], axis=2).max()
        approx, _ = tree.query(points[outer])
        for i, ids in zip(outer, tree.query_ball_point(points[outer], approx + bound + 1e-12)):
            near = closest_point(tri[ids], np.broadcast_to(points[i], (len(ids), 3)))
            dist[i] = np.linalg.norm(near - points[i], axis=1).min()
    return dist
