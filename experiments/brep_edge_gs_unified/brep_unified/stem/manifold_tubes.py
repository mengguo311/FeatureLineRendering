"""Port-matched fork hulls and radially clipped, parallel-transported rings."""

from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
from .geometry import limbs, normalize, hull_with_ports, topology
from .intersection_audit import calculate


def bishop_frames(centers):
    chord = normalize(np.diff(centers, axis=0))
    tang = normalize(np.vstack((chord[0], chord[1:] + chord[:-1], chord[-1])))
    u = np.empty_like(tang)
    u[0] = normalize(np.cross(tang[0], np.eye(3)[abs(tang[0]).argmin()]))
    for i, (a, b) in enumerate(zip(tang, tang[1:]), 1):
        v = np.cross(a, b)
        u[i] = (
            u[i - 1]
            if a @ b < -1 + 1e-12
            else u[i - 1]
            + np.cross(v, u[i - 1])
            + np.cross(v, np.cross(v, u[i - 1])) / max(1 + a @ b, 1e-12)
        )
        u[i] = normalize(u[i] - b * (b @ u[i]))
    return u, np.cross(tang, u)


def ports(graph, paths):
    incident = defaultdict(list)
    for i, (ns, es) in enumerate(paths):
        for end in (0, -1):
            seq = ns if end == 0 else ns[::-1]
            pos = graph["node_xyz"][seq]
            arc = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1).cumsum()]
            e = es[end]
            r = graph["edge_radius"][e, int(graph["edge_nodes"][e, 1] == seq[0])]
            probe = np.array([np.interp(2.2 * r, arc, v) for v in pos.T])
            incident[seq[0]].append((i, end, normalize(probe - pos[0]), r, arc[-1]))
    pull = {}
    for items in incident.values():
        if len(items) < 3:
            continue
        dirs = np.array([x[2] for x in items])
        dot = np.clip(dirs @ dirs.T, -1, 1)
        np.fill_diagonal(dot, -1)
        theta = np.arccos(dot.max(1))
        rmax = max(x[3] for x in items)
        for j, (i, end, _, r, L) in enumerate(items):
            pull[i, end] = min(
                0.46 * L,
                max(2.2 * r, 1.2 * (r + rmax) / max(1e-12, np.sin(max(theta[j], np.deg2rad(14))))),
            )
    return pull


def safe_stations(pos, arc, rad, lo, hi):
    locations = [lo]
    for a, r in zip(arc, rad):
        if a > lo and a < hi and min(a - locations[-1], hi - a) > 1e-10:
            locations.append(a)
    locations.append(hi)
    while len(locations) > 2:
        centers = np.stack([np.interp(locations, arc, v) for v in pos.T], axis=1)
        chord = np.diff(centers, axis=0)
        d = np.linalg.norm(chord, axis=1)
        angle = np.arccos(np.clip((normalize(chord[:-1]) * normalize(chord[1:])).sum(1), -1, 1))
        ratio = (
            np.tan(0.5 * angle)
            * np.interp(locations[1:-1], arc, rad)
            / np.minimum(d[1:], d[:-1]).clip(1e-12)
        )
        if ratio.max() < 0.68:
            break
        locations.pop(1 + int(ratio.argmax()))
    return np.array(locations)


def radial_clearance(centers, spokes, edge_ids, graph):
    """Clip each ring against the weighted bisectors of overlapping remote sweeps."""
    nodes = graph["edge_nodes"]
    seg = graph["node_xyz"][nodes]
    radius = graph["edge_radius"]
    axis = seg[:, 1] - seg[:, 0]
    length = np.linalg.norm(axis, axis=1)
    dist = shortest_path(
        coo_matrix((length, nodes.T), shape=(len(graph["node_xyz"]),) * 2), directed=False
    )
    tree = cKDTree(seg.mean(1))
    own = np.linalg.norm(spokes, axis=2).mean(1)
    query = tree.query_ball_point(centers, own + radius.max() + 0.5 * length.max())
    scale = np.ones(spokes.shape[:2])
    for i, near in enumerate(query):
        e = edge_ids[i]
        near = np.asarray(near, int)
        near = near[~np.isin(nodes[near], nodes[e]).any(1)]
        geod = dist[nodes[e]][:, nodes[near]].min(axis=(0, 2)) + 0.5 * (length[e] + length[near])
        near = near[geod > 4 * (radius[e].mean() + radius[near].mean(1)) + 2 * graph["p_med"]]
        if not len(near):
            continue
        a = axis[near]
        t = (((centers[i] - seg[near, 0]) * a).sum(1) / length[near] ** 2).clip(0, 1)
        delta = seg[near, 0] + t[:, None] * a - centers[i]
        rb = (1 - t) * radius[near, 0] + t * radius[near, 1]
        d = np.linalg.norm(delta, axis=1)
        close = d < 1.02 * (own[i] + rb)
        if not close.any():
            continue
        # A common separating plane allocates the available space by caliber.
        proj = normalize(delta[close]) @ spokes[i].T
        lim = 0.96 * d[close] * own[i] / (own[i] + rb[close])
        foreign = near[close]
        points = centers[i] + spokes[i]
        diff = points[None] - seg[foreign, 0, None]
        frac = np.clip((diff * axis[foreign, None]).sum(2) / length[foreign, None] ** 2, 0, 1)
        clearance = np.linalg.norm(diff - frac[:, :, None] * axis[foreign, None], axis=2)
        swept_radius = (1 - frac) * radius[foreign, :1] + frac * radius[foreign, 1:]
        intrudes = clearance < swept_radius + 0.02 * graph["p_med"]
        limits = np.where(intrudes, lim[:, None] / proj.clip(1e-16), 1.0)
        cap = limits.min(axis=0).clip(0.25, 1)
        filt = (np.roll(cap, 1) + 2 * cap + np.roll(cap, -1)) * 0.25
        scale[i] = np.where(cap < 1, np.minimum(cap, filt), 1)
    return scale


def build_manifold_stem_surface(model, nside=12):
    primary = np.flatnonzero(model["edge_group"] == 1)
    ids, ends = np.unique(model["edge_nodes"][primary], return_inverse=True)
    graph = dict(
        node_xyz=model["node_xyz"][ids],
        edge_nodes=ends.reshape(-1, 2),
        edge_radius=model["edge_radius"][primary],
        p_med=model["p_med"],
    )
    xyz = graph["node_xyz"]
    ends = graph["edge_nodes"]
    widths = graph["edge_radius"]
    degree = np.bincount(ends.ravel())
    paths = list(limbs(graph))
    pull = ports(graph, paths)
    angle = 2 * np.pi * np.arange(nside) / nside
    u = np.arange(nside)
    v = np.roll(u, -1)
    vertices = []
    triangles = []
    owners = []
    sections = defaultdict(list)
    ring_ids = []
    ring_center = []
    ring_edge = []

    def vertices_for(points):
        idx = len(vertices)
        vertices.extend(points)
        return np.arange(idx, idx + len(points))

    def face(rows, e):
        triangles.extend(rows)
        owners.extend(np.broadcast_to(e, len(rows)))

    def bridge(a, b, e):
        face(np.vstack((np.c_[a[u], a[v], b[v]], np.c_[a[u], b[v], b[u]])), e)

    for j, (ns, es) in enumerate(paths):
        pos = xyz[ns]
        arc = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1).cumsum()]
        rr = np.where((ends[es, 0] == ns[:-1])[:, None], widths[es], widths[es, ::-1])
        rad = np.r_[rr[0, 0], np.sqrt(rr[:-1, 1] * rr[1:, 0]), rr[-1, 1]]
        loc = safe_stations(pos, arc, rad, pull.get((j, 0), 0), arc[-1] - pull.get((j, -1), 0))
        centers = np.stack([np.interp(loc, arc, c) for c in pos.T], axis=1)
        a, b = bishop_frames(centers)
        r = np.interp(loc, arc, rad)
        wall = centers[:, None] + r[:, None, None] * (
            np.cos(angle)[None, :, None] * a[:, None] + np.sin(angle)[None, :, None] * b[:, None]
        )
        rings = vertices_for(wall.reshape(-1, 3)).reshape(-1, nside)
        ring_ids.extend(rings)
        ring_center.extend(centers)
        ring_edge.extend(es[np.searchsorted(arc[1:], loc).clip(0, len(es) - 1)])
        for i, e in enumerate(es[np.searchsorted(arc[1:], 0.5 * (loc[:-1] + loc[1:]))]):
            bridge(rings[i], rings[i + 1], e)
        for node, ring, c, size, e in (
            (ns[0], rings[0], centers[0], r[0], es[0]),
            (ns[-1], rings[-1][::-1], centers[-1], r[-1], es[-1]),
        ):
            if degree[node] == 1:
                tip = vertices_for(c[None])[0]
                face(np.c_[np.full(nside, tip), ring[v], ring[u]], e)
            else:
                sections[node].append((ring, c, size, e))
    ring_ids = np.asarray(ring_ids)
    cen = np.asarray(ring_center)
    original = np.asarray(vertices)[ring_ids] - cen[:, None]
    scales = radial_clearance(cen, original, np.asarray(ring_edge), graph)
    shape = cen[:, None] + scales[:, :, None] * original
    for idx, point in zip(ring_ids.ravel(), shape.reshape(-1, 3)):
        vertices[idx] = point
    patches = []
    for node, parts in sections.items():
        first_face = len(triangles)
        origin = xyz[node]
        rim = np.stack([s[0] for s in parts])
        centers = np.stack([s[1] for s in parts])
        radii = np.array([s[2] for s in parts])
        source = np.array([s[3] for s in parts])
        rings = np.asarray(vertices)[rim]
        directions = normalize(centers - origin)
        # Collar ports are perpendicular to the junction-to-port ray. Give
        # each port a disjoint angular disk before constructing its patch.
        dots = np.clip(directions @ directions.T, -1, 1)
        np.fill_diagonal(dots, -1)
        separation = np.arccos(dots.max(1))
        distances = np.linalg.norm(centers - origin, axis=1)
        port_radius = np.minimum(radii, distances * np.tan(np.minimum(0.46 * separation, 1.35)))
        for j, ring in enumerate(rim):
            d = directions[j]
            a = rings[j, 0] - centers[j]
            a = a - d * (d @ a)
            if np.linalg.norm(a) < 1e-14:
                a = np.cross(d, np.eye(3)[abs(d).argmin()])
            a = normalize(a)
            b = np.cross(d, a)
            rings[j] = centers[j] + port_radius[j] * (
                np.cos(angle)[:, None] * a + np.sin(angle)[:, None] * b
            )
            for idx, point in zip(ring, rings[j]):
                vertices[idx] = point
        radii = port_radius
        patch = hull_with_ports(rings.reshape(-1, 3), nside)
        if patch is None:
            dot = np.clip(directions @ directions.T, -1, 1)
            np.fill_diagonal(dot, -1)
            R = min(np.median(radii), 0.58 * np.linalg.norm(centers - origin, axis=1).min())
            alpha = np.minimum(0.46 * np.arccos(dot.max(1)), np.arctan2(radii, R))
            perp = rings[:, 0] - centers
            a = normalize(perp - directions * (perp * directions).sum(1)[:, None])
            b = np.cross(directions, a)
            axis = a[:, None] * np.cos(angle)[None, :, None] + b[:, None] * np.sin(angle)[None, :, None]
            chart = (
                directions[:, None] * np.cos(alpha)[:, None, None] + axis * np.sin(alpha)[:, None, None]
            )
            patch = hull_with_ports(chart.reshape(-1, 3), nside)
            if patch is None:
                raise ValueError("Invalid spherical port boundary")
            inner = vertices_for((origin + R * chart).reshape(-1, 3)).reshape(-1, nside)
            for i, e in enumerate(source):
                bridge(inner[i], rim[i], e)
            rim = inner
        rows = rim.ravel()[patch]
        mid = np.asarray(vertices)[rows].mean(1)
        face(rows, source[np.argmax(normalize(mid - origin) @ directions.T, axis=1)])
        patches.append((first_face, len(triangles)))
    vert = np.asarray(vertices)
    faces = np.asarray(triangles)
    owner = np.asarray(owners)
    spokes = original
    scales = np.linalg.norm(vert[ring_ids] - cen[:, None], axis=2) / np.linalg.norm(spokes, axis=2)
    port_vertices = np.zeros(len(vert), bool)
    for ports_at_node in sections.values():
        for ring, _, _, _ in ports_at_node:
            port_vertices[ring] = True
    fixed = port_vertices[ring_ids]
    port_positions = vert[ring_ids][fixed].copy()
    center_by_vertex = vert.copy()
    center_by_vertex[ring_ids] = cen[:, None]
    seg = xyz[ends]
    grid = 2 * np.median(widths)
    for step in range(3):
        wall = cen[:, None] + scales[:, :, None] * spokes
        wall[fixed] = port_positions
        vert[ring_ids] = wall
        stats, marked, pairs = calculate(vert, faces, owner, graph, grid)
        if not len(pairs) or step == 2:
            break
        hit = np.zeros(len(vert), bool)
        for src, dst in ((pairs[:, 0], pairs[:, 1]), (pairs[:, 1], pairs[:, 0])):
            vertices_hit = faces[src]
            foreign = seg[owner[dst]]
            other_axis = foreign[:, 1] - foreign[:, 0]
            own_center = center_by_vertex[vertices_hit]
            vector = vert[vertices_hit] - own_center
            u = np.clip(
                ((vert[vertices_hit] - foreign[:, None, 0]) * other_axis[:, None]).sum(2)
                / np.maximum((other_axis**2).sum(1)[:, None], 1e-16),
                0,
                1,
            )
            nearest = foreign[:, None, 0] + u[:, :, None] * other_axis[:, None]
            faces_neighbor = ((nearest - own_center) * vector).sum(2) > 0
            intruder_radius = (1 - u) * widths[owner[dst], :1] + u * widths[owner[dst], 1:]
            inside = (
                np.linalg.norm(vert[vertices_hit] - nearest, axis=2)
                < intruder_radius + 0.02 * graph["p_med"]
            )
            hit[vertices_hit[faces_neighbor & inside]] = True
        # Only touched wall vertices can move. Preserve the outer flank.
        active = hit[ring_ids]
        weight = 0.5 + 0.25 * np.roll(active, 1, axis=1) + 0.25 * np.roll(active, -1, axis=1)
        scales = np.maximum(0.25, scales * (1 - 0.28 * active * weight))
    patch_pairs = [
        int(((pairs[:, 0] >= lo) & (pairs[:, 0] < hi) & (pairs[:, 1] >= lo) & (pairs[:, 1] < hi)).sum())
        for lo, hi in patches
    ]
    topo = topology(vert, faces)
    components = connected_components(
        coo_matrix((np.ones(len(ends)), ends.T), shape=(len(xyz),) * 2),
        directed=False,
        return_labels=False,
    )
    if (
        topo["connected_surfaces"] != components
        or set(topo["euler_characteristics"]) != {2}
        or any(
            topo[k]
            for k in (
                "boundary_edges",
                "nonmanifold_edges",
                "inconsistent_winding_edges",
                "zero_area_triangles",
            )
        )
    ):
        raise RuntimeError(topo)
    return (
        vert,
        faces,
        primary[owner],
        dict(
            audit=stats,
            topology=topo,
            graph_components=components,
            fork_patch_crossing_pairs=patch_pairs,
            min_radial_scale=float(scales[~fixed].min()) if (~fixed).any() else 1.0,
            fraction_vertices_clipped=float((scales < 1).mean()),
        ),
        marked,
    )
