"""Closest points on nonlocal pairs of finite line segments."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def closest(a, b, c, d):
    u, v, w = b - a, d - c, a - c
    uu, vv = dot(u, u).clip(1e-24), dot(v, v).clip(1e-24)
    uv, uw, vw = dot(u, v), dot(u, w), dot(v, w)
    det = uu * vv - uv**2
    s = np.divide(uv * vw - vv * uw, det, out=np.zeros_like(det), where=det > 1e-12 * uu * vv).clip(
        0, 1
    )
    t = ((vw + s * uv) / vv).clip(0, 1)
    s = ((t * uv - uw) / uu).clip(0, 1)
    return s, t, np.linalg.norm(w + s[:, None] * u - t[:, None] * v, axis=1)


def nonlocal_candidates(x, e, r, p):
    seg = x[e]
    lens = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    tree = cKDTree(seg.mean(1))
    a, b = tree.query_pairs(2.4 * r.max() + lens.max() + 4.4 * r.max(), output_type="ndarray").T
    adj = coo_matrix((lens, e.T), shape=(len(x), len(x)))
    ds = shortest_path(adj, directed=False)
    gd = np.minimum.reduce([ds[e[a, i], e[b, j]] for i in (0, 1) for j in (0, 1)]) + 0.5 * (
        lens[a] + lens[b]
    )
    use = (gd > 4 * (r[a] + r[b]) + 2 * p) & ~(e[a, :, None] == e[b, None, :]).any(axis=(1, 2))
    return a[use], b[use]


def active_contacts(x, edges, a, b, radii, margin):
    """Refresh closest segment parameters on the optimizer device without autograd."""
    import torch

    with torch.no_grad():
        first = x[edges[a]]
        second = x[edges[b]]
        u = first[:, 1] - first[:, 0]
        v = second[:, 1] - second[:, 0]
        w = first[:, 0] - second[:, 0]
        uu = (u * u).sum(1).clamp_min(1e-20)
        vv = (v * v).sum(1).clamp_min(1e-20)
        uv = (u * v).sum(1)
        uw = (u * w).sum(1)
        vw = (v * w).sum(1)
        det = uu * vv - uv.square()
        s = torch.where(det > 1e-12 * uu * vv, (uv * vw - vv * uw) / det, 0.0).clamp(0, 1)
        t = ((vw + s * uv) / vv).clamp(0, 1)
        s = ((t * uv - uw) / uu).clamp(0, 1)
        distance = torch.linalg.vector_norm(w + s[:, None] * u - t[:, None] * v, dim=1)
        keep = distance < margin * (radii[a] + radii[b])
        return a[keep], b[keep], s[keep, None], t[keep, None]
