"""Forest traversal and surface invariants from the retained tube reference."""

from collections import defaultdict
import numpy as np
from scipy.spatial import ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def normalize(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-16)


def limbs(graph):
    ends = graph["edge_nodes"]
    incidence = defaultdict(list)
    for e, (a, b) in enumerate(ends):
        incidence[a].append((b, e))
        incidence[b].append((a, e))
    used = set()
    for start, adjacent in incidence.items():
        if len(adjacent) == 2:
            continue
        for head, edge in adjacent:
            if edge in used:
                continue
            nodes = [start, head]
            edges = [edge]
            used.add(edge)
            while len(incidence[head]) == 2:
                head, edge = next((n, e) for n, e in incidence[head] if e != edge)
                nodes.append(head)
                edges.append(edge)
                used.add(edge)
            yield np.array(nodes, int), np.array(edges, int)
    if len(used) != len(ends):
        raise ValueError("Expected a branch forest; found a cycle")


def hull_with_ports(xyz, side_count):
    hull = ConvexHull(xyz)
    tri = hull.simplices.copy()
    raw = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
    flip = (raw * hull.equations[:, :3]).sum(axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    part = tri // side_count
    face = tri[(part[:, 0] != part[:, 1]) | (part[:, 0] != part[:, 2])]
    edges = np.sort(np.concatenate([face[:, [0, 1]], face[:, [1, 2]], face[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    ids = np.arange(len(xyz))
    rim = np.sort(
        np.column_stack([ids, ids // side_count * side_count + (ids % side_count + 1) % side_count]),
        axis=1,
    )
    ref = {tuple(x) for x in rim}
    if {tuple(x) for x in unique[counts == 1]} != ref:
        return None
    return face


def topology(vertices, triangles):
    all_edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    ordered = np.sort(all_edges, axis=1)
    es, rev, num = np.unique(ordered, axis=0, return_inverse=True, return_counts=True)
    balance = np.bincount(rev, weights=np.where(all_edges[:, 1] > all_edges[:, 0], 1, -1))
    graph = coo_matrix((np.ones(len(es), dtype=np.uint8), es.T), shape=(len(vertices), len(vertices)))
    count, cc = connected_components(graph, directed=False)
    chi = (
        np.bincount(cc)
        - np.bincount(cc[es[:, 0]], minlength=count)
        + np.bincount(cc[triangles[:, 0]], minlength=count)
    )
    area2 = np.linalg.norm(
        np.cross(
            vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
            vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
        ),
        axis=1,
    )
    return dict(
        connected_surfaces=int(count),
        euler_characteristics=chi.tolist(),
        boundary_edges=int(np.count_nonzero(num == 1)),
        nonmanifold_edges=int(np.count_nonzero(num > 2)),
        inconsistent_winding_edges=int(np.count_nonzero(balance)),
        zero_area_triangles=int(np.count_nonzero(area2 == 0)),
    )
