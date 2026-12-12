"""Union-of-tubes repair for colliding fork walls, one field per tree."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes
from .geometry import topology
from .intersection_audit import calculate
from .skeleton_consolidator import project


def union_surface(model):
    xyz = model["node_xyz"]
    primary = np.flatnonzero(model["edge_group"] == 1)
    ends = model["edge_nodes"][primary]
    _, component = connected_components(
        coo_matrix((np.ones(len(ends)), ends.T), shape=(len(xyz),) * 2), directed=False
    )
    parts = np.unique(component[ends[:, 0]])
    vertices, faces, owners = [], [], []
    offset = 0
    for label in parts:
        ids = primary[component[ends[:, 0]] == label]
        seg = xyz[model["edge_nodes"][ids]]
        radius = model["edge_radius"][ids]
        step = min(model["p_med"], radius.min() / 3)
        pad = radius.max() + 2 * step
        origin = seg.min(axis=(0, 1)) - pad
        shape = np.ceil((seg.max(axis=(0, 1)) + pad - origin) / step).astype(int) + 1
        field = np.full(shape, 2 * step, dtype=np.float32)
        for line, r in zip(seg, radius):
            extent = r.max() + 2 * step
            lo = np.maximum(0, np.floor((line.min(0) - extent - origin) / step).astype(int))
            hi = np.minimum(shape, np.ceil((line.max(0) + extent - origin) / step).astype(int) + 1)
            box = tuple(slice(a, b) for a, b in zip(lo, hi))
            pts = origin + (np.indices(hi - lo).transpose(1, 2, 3, 0) + lo) * step
            t, d = project(pts, line)
            np.minimum(field[box], d - (1 - t) * r[0] - t * r[1], out=field[box])
        v, f, _, _ = marching_cubes(field, 0, allow_degenerate=False, gradient_direction="ascent")
        v = origin + v.astype(float) * step
        # Orient closed triangles outward using signed volume.
        tri = v[f] - v.mean(0)
        if np.sum(tri[:, 0] * np.cross(tri[:, 1], tri[:, 2])) < 0:
            f = f[:, ::-1]
        for group in np.array_split(v[f].mean(1), max(1, len(f) // 128)):
            t, d = project(group[:, None], seg)
            owners.extend(ids[(d - (1 - t) * radius[:, 0] - t * radius[:, 1]).argmin(1)])
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    v, f, o = np.vstack(vertices), np.vstack(faces), np.asarray(owners)
    topo = topology(v, f)
    if topo["euler_characteristics"] != [2] * len(parts) or any(
        topo[k]
        for k in (
            "boundary_edges",
            "nonmanifold_edges",
            "inconsistent_winding_edges",
            "zero_area_triangles",
        )
    ):
        raise ValueError("Tube union changed forest topology", topo)
    audit, marked, _ = calculate(v, f, o, model, 2 * np.median(model["edge_radius"][primary]))
    return (
        v,
        f,
        o,
        dict(
            audit=audit,
            topology=topo,
            graph_components=len(parts),
            method="per-tree implicit union of fitted tubes",
        ),
        marked,
    )
