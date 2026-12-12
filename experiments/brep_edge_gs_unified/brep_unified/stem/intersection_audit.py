"""Strict bidirectional, transverse edge-through-face audit from v04."""

from itertools import product
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from .geometry import limbs


def rectangular_candidates(points, grid):
    lo = np.floor(points.min(axis=1) / grid).astype(np.int32)
    hi = np.floor(points.max(axis=1) / grid).astype(np.int32)
    spans = hi - lo
    keys = []
    owners = []
    for shift in product(*(range(m + 1) for m in spans.max(axis=0))):
        ids = np.flatnonzero((spans >= shift).all(axis=1))
        if len(ids):
            owners.append(ids)
            keys.append(lo[ids] + shift)
    keys = np.concatenate(keys)
    owners = np.concatenate(owners)
    order = np.lexsort(keys.T)
    blocks = np.split(order, np.flatnonzero((np.diff(keys[order], axis=0) != 0).any(axis=1)) + 1)
    count = len(points)
    pairs = []
    for block in blocks:
        if len(block) < 2:
            continue
        u, v = np.triu_indices(len(block), k=1)
        a, b = owners[block[u]], owners[block[v]]
        pairs.append(np.minimum(a, b) * count + np.maximum(a, b))
    unique = np.unique(np.concatenate(pairs)) if pairs else np.empty(0, int)
    return unique // count, unique % count


def crosses(seg_a, seg_b, tri):
    # Möller--Trumbore with strict interior tests; touching or coplanar faces do
    # not count. Scaling det's tolerance by vector norms keeps it unit independent.
    v0, v1, v2 = tri.transpose(1, 0, 2)
    direction = seg_b - seg_a
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, h)
    norm = np.linalg.norm(e1, axis=1) * np.linalg.norm(h, axis=1)
    use = np.abs(det) > 1e-9 * norm
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=use)
    delta = seg_a - v0
    u = np.einsum("ij,ij->i", delta, h) * inv
    q = np.cross(delta, e1)
    v = np.einsum("ij,ij->i", direction, q) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    eps = 1e-7
    return use & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def calculate(vertices, faces, owner, model, grid):
    pos = vertices[faces]
    all_a, all_b = rectangular_candidates(pos, grid)
    n = len(faces)
    marked = np.zeros(n, bool)
    pairs = 0
    ends = model["edge_nodes"]
    lens = np.linalg.norm(np.diff(model["node_xyz"][ends], axis=1)[:, 0], axis=1)
    widths = model["edge_radius"].mean(axis=1)
    adjacency = coo_matrix((lens, ends.T), shape=(len(model["node_xyz"]),) * 2)
    distance = shortest_path(adjacency, directed=False)
    separate = remote = fork = kink = 0
    hits = []
    limb = np.empty(len(ends), int)
    for i, (_, edges) in enumerate(limbs(model)):
        limb[edges] = i
    lo, hi = pos.min(axis=1), pos.max(axis=1)
    for off in range(0, len(all_a), 30000):
        a, b = all_a[off : off + 30000], all_b[off : off + 30000]
        valid = (np.minimum(hi[a], hi[b]) >= np.maximum(lo[a], lo[b])).all(axis=1)
        valid &= ~(faces[a][:, :, None] == faces[b][:, None, :]).any(axis=(1, 2))
        a, b = a[valid], b[valid]
        A, B = pos[a], pos[b]
        hit = np.zeros(len(a), bool)
        for p, q in ((A, B), (B, A)):
            for k in range(3):
                hit |= crosses(p[:, k], p[:, (k + 1) % 3], q)
        marked[a[hit]] = True
        marked[b[hit]] = True
        hits.append(np.column_stack((a[hit], b[hit])))
        pairs += int(hit.sum())
        one, two = owner[a[hit]], owner[b[hit]]
        graph_dist = (
            np.minimum.reduce(
                [distance[ends[one, i], ends[two, j]] for i, j in product((0, 1), repeat=2)]
            )
            + (lens[one] + lens[two]) * 0.5
        )
        is_remote = graph_dist > 4 * (widths[one] + widths[two]) + 2 * float(model["p_med"])
        separate += int(np.isinf(graph_dist).sum())
        remote += int((is_remote & np.isfinite(graph_dist)).sum())
        same = limb[one] == limb[two]
        fork += int((~is_remote & ~same).sum())
        kink += int((~is_remote & same).sum())
    stats = dict(
        crossing_pairs=pairs,
        affected_faces=int(marked.sum()),
        total_faces=n,
        affected_face_fraction=float(marked.mean()),
        separate_components=separate,
        remote_same_component=remote,
        fork_collar_local=fork,
        same_limb_kink=kink,
    )
    return stats, marked, np.concatenate(hits) if hits else np.empty((0, 2), int)
