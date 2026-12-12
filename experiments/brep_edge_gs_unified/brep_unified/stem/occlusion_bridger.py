"""Train-only Hermite gap proposals and independent camera-space audits."""

from collections import Counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .geometry import normalize
from .contacts import closest


from ..schema_and_io import require_camera_split as require_split


def visibility(points, radius, views):
    totals = Counter()
    per_view = {}
    longest = support = 0
    for view in views:
        cam = points @ view.world_to_camera[:3, :3].T + view.world_to_camera[:3, 3]
        z = cam[:, 2]
        uv = cam[:, :2] / np.maximum(z[:, None], 1e-12) * view.focal + view.principal
        hw = np.array(view.alpha.shape)[::-1]
        valid = (z > 0) & ((uv >= 0) & (uv <= hw - 1)).all(1)
        x, y = np.rint(uv.clip(0, hw - 1)).astype(int).T
        alpha, depth = view.alpha[y, x], view.depth[y, x]
        opaque = valid & (alpha >= 0.55) & np.isfinite(depth) & (depth > 0)
        sky = valid & (alpha < 0.25)
        front = opaque & (z < depth - 3 * radius)
        empty = sky | front
        hidden = opaque & (z > depth + radius)
        # Assign the overlapping 1r..3r band to occlusion for exclusive percentages.
        surface = opaque & ~hidden & (abs(z - depth) <= 3 * radius)
        switches = np.flatnonzero(np.diff(np.r_[False, empty, False]))
        run = int(np.max(switches[1::2] - switches[::2], initial=0))
        counts = dict(
            in_frame=int(valid.sum()),
            sky=int(sky.sum()),
            front=int(front.sum()),
            empty=int(empty.sum()),
            occluded=int(hidden.sum()),
            on_surface=int(surface.sum()),
            unknown=int((valid & ~(empty | hidden | surface)).sum()),
        )
        totals.update(counts)
        per_view[view.name] = dict(counts, max_run=run)
        longest = max(longest, run)
        support += int((hidden | surface).any())
    n = totals["in_frame"]
    return dict(
        totals,
        per_view=per_view,
        max_contiguous_empty_samples=longest,
        supported_or_occluded_views=support,
        **{
            k + "_pct": 100 * totals[k] / n if n else None
            for k in ("empty", "occluded", "on_surface", "unknown")
        }
    )


def sample_interior(points, radii):
    arc = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    lo, hi = 1.5 * radii[0], arc[-1] - 1.5 * radii[-1]
    if hi <= lo:
        return None
    s = np.linspace(lo, hi, 66)[1:-1]
    pts = np.stack([np.interp(s, arc, coord) for coord in points.T], axis=1)
    inside = (np.linalg.norm(pts - points[0], axis=1) > lo) & (
        np.linalg.norm(pts - points[-1], axis=1) > 1.5 * radii[-1]
    )
    if inside.sum() < 16:
        return None
    return pts[inside], np.interp(s[inside], arc, radii)


def hermite(a, b, t0, t1, r0, r1):
    d = np.linalg.norm(b - a)
    # Write cubic in power basis to evaluate its exact derivatives.
    c = d * t0
    q = 3 * (b - a) - 2 * c - d * t1
    h = 2 * (a - b) + c + d * t1
    s = np.linspace(0, 1, 65)[:, None]
    x = a + s * (c + s * (q + s * h))
    vel = c + s * (2 * q + 3 * s * h)
    acc = 2 * q + 6 * s * h
    r = r0 + (r1 - r0) * (s[:, 0] ** 2 * (3 - 2 * s[:, 0]))
    kr = (
        r
        * np.linalg.norm(np.cross(vel, acc), axis=1)
        / np.maximum(np.linalg.norm(vel, axis=1), 1e-16) ** 3
    )
    return x, r, kr.max()


def clear(model, u, v, x, r, exclude=None):
    e = model["edge_nodes"]
    keep = np.ones(len(e), bool) if exclude is None else ~exclude
    e = e[keep]
    seg = model["node_xyz"][e].copy()
    rr = model["edge_radius"][keep].max(1)
    related = np.zeros(len(e), bool)
    # Exempt only the local arc of each limb incident on the attachment port.
    # Subdivision of an observed limb must not turn its attachment into a collision.
    for port, width in ((u, r[0]), (v, r[-1])):
        for edge in np.flatnonzero((e == port).any(1)):
            node, travel = port, 0.0
            while True:
                side = int(e[edge, 1] == node)
                delta = seg[edge, 1 - side] - seg[edge, side]
                length = np.linalg.norm(delta)
                remaining = 1.25 * (width + rr[edge]) - travel
                if remaining <= 0:
                    break
                if length > remaining:
                    seg[edge, side] += delta * (remaining / length)
                    break
                related[edge] = True
                travel += length
                node = e[edge, 1 - side]
                incident = np.flatnonzero((e == node).any(1))
                if len(incident) != 2:
                    break
                edge = incident[incident != edge][0]
    seg, rr = seg[~related], rr[~related]
    for a, b, rad in zip(x[:-1], x[1:], np.maximum(r[:-1], r[1:])):
        limit = 1.05 * (rad + rr)
        use = (
            (seg.max(1) >= np.minimum(a, b) - limit[:, None])
            & (seg.min(1) <= np.maximum(a, b) + limit[:, None])
        ).all(1)
        if use.any():
            c, d = seg[use].transpose(1, 0, 2)
            _, _, dist = closest(np.broadcast_to(a, c.shape), np.broadcast_to(b, c.shape), c, d)
            if (dist <= limit[use]).any():
                return False
    return True


def append_bridge(m, u, v, x, r, idx):
    first = len(m["node_xyz"])
    ns = np.r_[u, np.arange(first, first + len(x) - 2), v]
    es = np.column_stack((ns[:-1], ns[1:]))
    width = np.column_stack((r[:-1], r[1:]))
    fields = dict(
        edge_nodes=es,
        edge_rest_xyz=np.stack((x[:-1], x[1:]), axis=1),
        edge_kind=3,
        edge_group=1,
        edge_path_id=-1,
        edge_link_id=int(m["edge_link_id"].max()) + 1,
        edge_vertex_index=np.arange(len(es)),
        edge_source_t=-1,
        edge_shell_count=0,
        source_edge_index=-1,
        edge_bridge_id=idx,
    )
    for k, val in list(m.items()):
        if k.startswith("edge_") or k == "source_edge_index":
            shape = (len(es), *val.shape[1:])
            extra = fields.get(k, width if "radius" in k else -1)
            m[k] = np.concatenate((val, np.broadcast_to(extra, shape).astype(val.dtype)))
    m["node_xyz"] = np.vstack((m["node_xyz"], x[1:-1]))


def bridge_occluded_stem_gaps(graph, train_views, config=None):
    require_split(train_views, "train")
    m = dict(graph, edge_bridge_id=np.full(len(graph["edge_nodes"]), -1))
    use = m["edge_group"] == 1
    x, e, r = m["node_xyz"], m["edge_nodes"][use], m["edge_radius"][use]
    _, labels = connected_components(
        coo_matrix((np.ones(len(e)), e.T), shape=(len(x),) * 2), directed=False
    )
    ids = np.unique(e)
    components = len(np.unique(labels[ids]))
    assert len(e) - len(ids) + components == 0
    degree = np.bincount(e.ravel(), minlength=len(x))
    rad = np.zeros(len(x))
    np.maximum.at(rad, e.ravel(), r.ravel())
    tangent = np.zeros_like(x)
    tangent[e[:, 0]] = normalize(x[e[:, 0]] - x[e[:, 1]])
    tangent[e[:, 1]] = normalize(x[e[:, 1]] - x[e[:, 0]])
    p = float(m["p_med"])
    cap = (config or {}).get("d_max_p", 65) * p
    threshold = np.cos(np.deg2rad(65))
    anchored = set(labels[m.get("anchor_node", [])])
    proposals = []
    veto = Counter()
    nearest = None
    for u in np.flatnonzero(degree == 1):
        nodes = ids[(labels[ids] != labels[u]) & ((degree[ids] != 1) | (ids > u))]
        if not len(nodes):
            continue
        lengths = np.linalg.norm(x[nodes] - x[u], axis=1)
        j = np.argmin(lengths)
        if nearest is None or lengths[j] < nearest[0]:
            nearest = lengths[j], int(u), int(nodes[j])
        limit = np.minimum(cap, 14 * np.maximum(rad[u], rad[nodes]))
        good = (lengths >= 1.5 * p) & (lengths <= limit)
        veto["distance"] += int((~good).sum())
        for v, d in zip(nodes[good], lengths[good]):
            axis = (x[v] - x[u]) / d
            end = -tangent[v] if degree[v] == 1 else axis
            alignment = min(tangent[u] @ axis, end @ axis)
            if alignment <= threshold:
                veto["alignment"] += 1
                continue
            pts, rr, kr = hermite(x[u], x[v], tangent[u], end, rad[u], rad[v])
            samples = sample_interior(pts, rr)
            if kr > 0.72 or samples is None:
                veto["curvature_or_insufficient_interior"] += 1
                continue
            ev = visibility(*samples, train_views)
            if (
                ev["supported_or_occluded_views"] < 2
                or ev["max_contiguous_empty_samples"] > 1
                or ev["empty"] + ev["unknown"] > 0.04 * ev["in_frame"]
            ):
                veto["visibility"] += 1
                continue
            score = alignment * (ev["occluded"] + ev["on_surface"]) / ev["in_frame"]
            proposals.append(
                (bool({labels[u], labels[v]} & anchored), score, int(u), int(v), pts, rr, ev)
            )
    accepted = []
    for _, score, u, v, pts, rr, ev in sorted(proposals, key=lambda row: row[:2], reverse=True):
        if labels[u] == labels[v]:
            veto["cycle"] += 1
            continue
        if not clear(m, u, v, pts, rr):
            veto["clearance"] += 1
            continue
        append_bridge(m, u, v, pts, rr, len(accepted))
        labels[labels == labels[v]] = labels[u]
        accepted.append(dict(u=u, v=v, score=float(score), training=ev))
    diagnostic = None
    if nearest:
        d, u, v = nearest
        samples = sample_interior(x[[u, v]], rad[[u, v]])
        diagnostic = dict(
            u=u,
            v=v,
            distance_p=d / p,
            limit_p=min(cap, 14 * max(rad[u], rad[v])) / p,
            chord_train=visibility(*samples, train_views) if samples else None,
        )
    return m, dict(
        before=components,
        after=components - len(accepted),
        accepted=accepted,
        vetoes=dict(veto),
        closest_cross_component=diagnostic,
    )


def audit_bridges_on_heldout(model, test_views):
    require_split(test_views, "test")
    rows = []
    full_span = []
    for idx in np.unique(model["edge_bridge_id"]):
        if idx < 0:
            continue
        use = model["edge_bridge_id"] == idx
        es = model["edge_nodes"][use]
        r = model["edge_radius"][use]
        x = model["node_xyz"][np.r_[es[:, 0], es[-1, 1]]]
        samples = sample_interior(x, np.r_[r[:, 0], r[-1, 1]])
        if samples is None:
            raise ValueError("Final bridge lacks an auditable interior")
        rows.append(visibility(*samples, test_views))
        # Midpoint of every exported segment, including the endpoint neighborhoods.
        full_span.append(visibility((x[:-1] + x[1:]) * 0.5, r.mean(1), test_views))
    n = sum(row["in_frame"] for row in rows)
    return dict(
        bridges=rows,
        full_span_edge_midpoints=full_span,
        in_frame=n,
        **{
            "heldout_" + label + "_pct": 100 * sum(row[key] for row in rows) / n if n else None
            for key, label in [
                ("empty", "empty_sky_violation"),
                ("occluded", "occluded"),
                ("on_surface", "on_surface"),
                ("unknown", "unknown"),
            ]
        }
    )
