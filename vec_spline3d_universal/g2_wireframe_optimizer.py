"""Train-view-certified consolidation of structural wireframe creases."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from .cole_line_taxonomy import _validate_training_only_views
from .multimodal_data import MultiModalSceneBundle
from .progressive_level_consolidator import (
    _hermite_bridge, fit_orthogonal_circular_arc_3d, fit_tls_line_3d,
)
from .schema import (
    CurveNetwork3D, GeometricCarrierSpec, JunctionNode, circular_arc_geometry_from_3pt,
    clamped_uniform_knots, fit_clamped_bspline_to_polyline,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator

G1 = "G1_PRIMARY_CONTOUR"
G2 = "G2_STRUCTURAL_CREASE"
G3 = "G3_SCULPTURAL_SUGGESTIVE"
CANONICAL_ANCHOR_ROLES = ("CANONICAL_RECTANGLE_EDGE", "CANONICAL_WINDOW_MUNTIN",
                          "CANONICAL_COAXIAL_ARC", "CANONICAL_CIRCLE_ARC")
COS = np.cos(np.deg2rad(np.arange(181)))


def _anchor(c):
    return c.role in CANONICAL_ANCHOR_ROLES or c.role.startswith("CANONICAL_")


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-15)


def _lengths(x):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]


class _Track:
    """Arc-length samples and a piecewise linear projection of a primitive."""
    def __init__(self, c, p):
        self.c = c
        self.line = c.primitive_type == "LINE_3D"
        length = c.arc_length()
        n = max(5, int(np.ceil(length / (.6 * p))) + 1)
        if self.line:
            self.x = np.linspace(c.control_points[0], c.control_points[-1], n)
        else:
            raw = c.evaluate(max(16, 2 * n))[1]
            s = _lengths(raw)
            grid = np.linspace(0, s[-1], n)
            self.x = np.column_stack([np.interp(grid, s, v) for v in raw.T])
        self.s = _lengths(self.x)
        self.t = _unit(np.gradient(self.x, axis=0))
        self.tree = None

    def project(self, x):
        """Nearest point, local tangent and arc coordinate on the finite target."""
        if self.line:
            t = self.t[0]
            s = np.clip((x - self.x[0]) @ t, 0, self.s[-1])
            return self.x[0] + s[:, None] * t, np.broadcast_to(t, x.shape), s
        if self.tree is None:
            self.tree = cKDTree(self.x)
        _, idx = self.tree.query(x)
        left = np.clip(idx[:, None] + np.array([-1, 0]), 0, len(self.x) - 2)
        a = self.x[left]
        t = _unit(self.x[left + 1] - a)
        along = np.clip(np.sum((x[:, None] - a) * t, axis=2), 0, self.s[left + 1] - self.s[left])
        hits = a + along[:, :, None] * t
        best = np.linalg.norm(x[:, None] - hits, axis=2).argmin(axis=1)
        take = np.arange(len(x)), best
        return hits[take], t[take], self.s[left[take]] + along[take]


class _Index:
    """Broad phase with samples spaced at most 2.4 pixels apart."""
    def __init__(self, tracks, stride=4):
        samples, ids = [], []
        for cid, tr in tracks.items():
            pts = np.vstack((tr.x[::stride], tr.x[-1]))
            samples.append(pts)
            ids.extend([cid] * len(pts))
        self.ids = np.asarray(ids, dtype=int)
        self.tree = cKDTree(np.vstack(samples)) if ids else None

    def nearby(self, x, radius):
        if self.tree is None:
            return ()
        hits = self.tree.query_ball_point(x, radius)
        return {self.ids[i] for row in hits for i in row}


def _coverage(a, b, p, radius, angle):
    hit, t, s = b.project(a.x)
    d = a.x - hit
    along = np.sum(d * t, axis=1)
    lateral = np.linalg.norm(d - along[:, None] * t, axis=1)
    mask = ((abs(along) <= 1.35*p) & (lateral <= radius*p)
            & (abs(np.sum(t * a.t, axis=1)) >= COS[angle]))
    # An endpoint's tolerance alone is not an overlapping tube.
    if not np.any(mask & (s > 1e-8*p) & (s < b.s[-1]-1e-8*p)):
        mask[:] = False
    return mask


def _refit(c, x, p, members):
    normal_pts, normals = [], []
    for member in members:
        cn = member.ribbon.control_normals
        if len(cn) == len(member.control_points):
            normal_pts.extend(member.control_points)
            normals.extend(cn)
    ctrl, q, m = fit_tls_line_3d(x, True, True)
    kind, degree = "LINE_3D", 1
    if q > .85*p or m > 1.65*p:
        ctrl, q, m, meta = fit_orthogonal_circular_arc_3d(x, True, True)
        kind, degree = "ARC_3D", 2
        if not meta.get("valid") or q > .95*p or m > 1.85*p:
            count = min(len(x), max(4, int(np.ceil(_lengths(x)[-1] / (4*p))) + 1))
            ctrl, _, degree, _ = fit_clamped_bspline_to_polyline(x, count)
            kind = "CUBIC_BSPLINE_3D"
    c.control_points = ctrl
    c.degree = degree
    c.primitive_type = kind
    c.knots = clamped_uniform_knots(len(ctrl), degree)
    cn = (np.asarray(normals)[cKDTree(normal_pts).query(ctrl)[1]] if normals
          else np.tile([0., 0., 1.], (len(ctrl), 1)))
    cn = _unit(cn)
    for k in range(len(cn)):
        if not cn[k].any():
            cn[k] = cn[k-1] if k else [0., 0., 1.]
        elif k and cn[k] @ cn[k-1] < 0:
            cn[k] *= -1
    c.ribbon.control_normals = cn
    if c.ribbon.cole_grade == G2:
        c.ribbon.cole_category = "SHARP_CREASE"


def _blend(a, b, la, lb):
    w = lb / max(la + lb, 1e-15)
    for name in ("planar_dihedral_deg", "dihedral_deg", "cole_salience", "photometric_stationarity",
                 "albedo_contrast", "chroma_contrast", "luma_contrast", "depth_jump_rel", "grazing_sigma"):
        setattr(a.ribbon, name, (1-w)*getattr(a.ribbon, name) + w*getattr(b.ribbon, name))
    for name in ("face_normal_pos", "face_normal_neg"):
        left, right = getattr(a.ribbon, name), getattr(b.ribbon, name)
        if right is not None:
            v = _unit(np.asarray(right))
            if left is not None:
                u = _unit(np.asarray(left))
                v = _unit((1-w)*u + w*(v if u @ v >= 0 else -v))
            setattr(a.ribbon, name, tuple(v))
    a.ribbon.is_support_contact |= b.ribbon.is_support_contact
    a.supporting_views = sorted(set(a.supporting_views + b.supporting_views))
    a.source_parent_ids = sorted(set(a.source_parent_ids + b.source_parent_ids))


def _nid(c, e):
    return c.end_node_id if e else c.start_node_id


def _set_node(c, e, nid):
    if e:
        c.end_node_id = nid
    else:
        c.start_node_id = nid


def _degree(net, c, e):
    node = net.nodes.get(_nid(c, e))
    return node.degree if node else 0


def _evidence(ev, positions, tangents, p):
    q = ev.query_points(np.concatenate(positions), pixel_scale=p, tangents_world=np.concatenate(tangents))
    support = q["tang_edge_support_cnt"] / np.maximum(q["visible_cnt"], 1)
    return support, q.get("outside_hull_ratio", q.get("hull_viol_rate"))


def _shingle_remainders(tr, covered, p):
    """Refit each contiguous exposed span independently, keeping only its surviving nodes."""
    runs = np.flatnonzero(np.diff(np.r_[False, ~covered, False])).reshape(-1, 2)
    pieces = []
    for lo, hi in runs:
        if tr.s[hi-1] - tr.s[lo] < 4.5*p:
            continue
        c = replace(tr.c, ribbon=replace(tr.c.ribbon),
                    start_node_id=tr.c.start_node_id if lo == 0 else -1,
                    end_node_id=tr.c.end_node_id if hi == len(tr.x) else -1)
        _refit(c, tr.x[lo:hi], p, [tr.c])
        pieces.append(_Track(c, p))
    return pieces


def _consolidate(net, tracks, boundary, g1_index, p, stats, changed, weights):
    order = sorted(tracks, key=lambda i: (not _anchor(tracks[i].c), -tracks[i].s[-1], i))
    index = _Index(tracks)
    kept = set()
    split_ids = {}
    next_id = max(net.curves, default=-1) + 1
    for i in order:
        tr = tracks[i]
        if _anchor(tr.c):
            kept.add(i)
            continue
        seeds = np.vstack((tr.x[::6], tr.x[-1]))
        nearby_g1 = g1_index.nearby(seeds, 7*p)
        shadow = any(_coverage(tr, boundary[j], p, 3.8, 24).mean() >= .75 for j in nearby_g1)
        neighbors = set(index.nearby(seeds, 7*p))
        neighbors.update(k for j in tuple(neighbors) for k in split_ids.get(j, ()))
        neighbors.discard(i)
        retire = shadow
        if shadow:
            stats["g1_shadows"] += 1
        else:
            candidates = sorted(neighbors & kept, key=lambda j: (not _anchor(tracks[j].c), -tracks[j].s[-1], j))
            for j in candidates:
                other = tracks[j]
                if other.s[-1] + 1e-8*p < tr.s[-1]:
                    continue
                mask = _coverage(tr, other, p, 3.5, 22)
                frac = mask.mean()
                if frac >= .72:
                    if not _anchor(other.c):
                        _blend(other.c, tr.c, weights[j], weights[i])
                        weights[j] += weights[i]
                    stats["parallel_absorbed"] += 1
                    retire = True
                    break
                if frac < .25:
                    continue
                pieces = _shingle_remainders(tr, mask, p)
                stats["shingles_trimmed"] += 1
                if not pieces:
                    retire = True
                    break
                tr = tracks[i] = pieces[0]
                net.curves[i] = tr.c
                weights[i] = tr.s[-1]
                changed.add(i)
                for piece in pieces[1:]:
                    piece.c.curve_id = next_id
                    piece.c.carrier_id = -1
                    net.curves[next_id] = piece.c
                    tracks[next_id] = piece
                    weights[next_id] = piece.s[-1]
                    split_ids.setdefault(i, []).append(next_id)
                    order.append(next_id)
                    changed.add(next_id)
                    next_id += 1
        if retire:
            del net.curves[i], tracks[i]
            continue
        kept.add(i)


def _consolidate_post_chain(net, tracks, boundary, g1_index, p, stats, weights):
    index = _Index(tracks)
    kept = set()
    for i in sorted(tracks, key=lambda j: (not _anchor(tracks[j].c), -tracks[j].s[-1], j)):
        tr = tracks[i]
        if _anchor(tr.c):
            kept.add(i)
            continue
        seeds = np.vstack((tr.x[::6], tr.x[-1]))
        if any(_coverage(tr, boundary[j], p, 4., 26).mean() >= .72
               for j in g1_index.nearby(seeds, 8*p)):
            stats["g1_shadows"] += 1
        else:
            neighbors = kept.intersection(index.nearby(seeds, 8*p))
            for j in sorted(neighbors, key=lambda j: (-tracks[j].s[-1], j)):
                other = tracks[j]
                if other.s[-1] >= tr.s[-1] and _coverage(tr, other, p, 4.2, 26).mean() >= .68:
                    if not _anchor(other.c):
                        _blend(other.c, tr.c, weights[j], weights[i])
                        weights[j] += weights[i]
                    stats["parallel_absorbed"] += 1
                    break
            else:
                kept.add(i)
                continue
        del tracks[i], net.curves[i]


def _endpoints(tracks):
    ids = sorted(tracks)
    x = np.vstack([tracks[i].x[[0, -1]] for i in ids])
    t = np.vstack([tracks[i].t[[0, -1]] for i in ids])
    t[::2] *= -1
    return np.repeat(ids, 2), x, t


def _implicit_hubs(net, p):
    """Recognize coincident Y/X endpoints even in packages without shared node IDs."""
    if not net.curves:
        return set()
    ids = np.repeat(list(net.curves), 2)
    x = np.vstack([c.control_points[[0, -1]] for c in net.curves.values()])
    pairs = cKDTree(x).query_pairs(2.2*p, output_type="ndarray")
    touching = {}
    for a, b in pairs:
        if ids[a] != ids[b]:
            touching.setdefault(a, set()).add(ids[b])
            touching.setdefault(b, set()).add(ids[a])
    hubs = {tuple(x[k]) for k, others in touching.items() if len(others) >= 2}
    closed = np.linalg.norm(x[::2] - x[1::2], axis=1) <= 1e-8*p
    hubs.update(map(tuple, x[np.repeat(closed, 2)]))
    return hubs


def _chain(net, tracks, ev, p, stats, changed, weights, fixed, *, sculptural_refit=None):
    # Include other tiers when testing for an oblique leg or competing continuation.
    fixed_ends = _endpoints(fixed) if fixed else None
    for _ in range(6 if sculptural_refit else 8):
        if len(tracks) < 2:
            break
        ids, x, t = _endpoints(tracks)
        all_ids, points, tangents = (ids, x, t)
        if fixed_ends is not None:
            all_ids, points, tangents = [np.concatenate((g, f)) for g, f in zip((ids, x, t), fixed_ends)]
        local = cKDTree(points).query_ball_point(x, 2.2*p)
        hub_neighbors = [row if len({all_ids[h] for h in row}) >= 3 else () for row in local]
        closed = np.linalg.norm(x[::2] - x[1::2], axis=1) <= 1e-8*p
        pairs = cKDTree(x).query_pairs((11 if sculptural_refit else 16)*p, output_type="ndarray")
        a, b = pairs.T
        chord = x[b] - x[a]
        gap = np.linalg.norm(chord, axis=1)
        chord = _unit(chord)
        turn = -np.sum(t[a]*t[b], axis=1)
        align = np.minimum(np.sum(t[a]*chord, axis=1), -np.sum(t[b]*chord, axis=1))
        micro = gap <= 2.6*p
        if sculptural_refit:
            ok = ((micro & (turn >= COS[38])) |
                  (~micro & (turn >= COS[30]) & (align >= COS[24])))
        else:
            straight = []
            for i in ids[::2]:
                tr = tracks[i]
                for ts in (tr.t, tr.t[::-1]):
                    straight.append(np.min(ts[:min(5, len(ts))] @ ts[0]) >= COS[16])
            straight = np.array(straight)
            ok = ((micro & (turn >= COS[36])) | (~micro & (
                ((turn >= COS[22]) & (align >= COS[20]) & straight[a] & straight[b]) |
                ((gap <= 10*p) & (turn >= COS[30]) & (align >= COS[24])))))
        candidates, bridges = [], []
        for k in np.flatnonzero(ok & (ids[a] != ids[b])):
            u, v = a[k], b[k]
            ca, cb = tracks[ids[u]].c, tracks[ids[v]].c
            if (closed[u//2] or closed[v//2] or _anchor(ca) or _anchor(cb)
                    or ca.ribbon.view_mode != cb.ribbon.view_mode):
                continue
            # A lone contact at one end of a certified gap is not a multiway hub.
            # At an actual hub, require a unique through pair on the local rail.
            neighbors = set(hub_neighbors[u]).union(hub_neighbors[v])
            others = [h for h in neighbors if all_ids[h] not in (ids[u], ids[v])]
            if sculptural_refit:
                if others:
                    continue
                # Joining removes these endpoints. Preserve any node which also
                # belongs to a third curve, including a canonical anchor.
                nodes = (net.nodes.get(_nid(ca, u%2)), net.nodes.get(_nid(cb, v%2)))
                if any(cid not in (ids[u], ids[v]) for node in nodes if node for cid, _ in node.incident):
                    continue
            elif others:
                limit = 22 if straight[u] and straight[v] else 28
                if (turn[k] < COS[limit]
                        or np.any(abs(tangents[others] @ t[[u, v]].T) > COS[42])):
                    continue
            passthrough = bool(others) and gap[k] <= 2.2*p
            idx = None
            if not micro[k]:
                idx = len(bridges)
                bridges.append(_hermite_bridge(x[u], t[u], x[v], -t[v], 7))
            candidates.append((gap[k], u, v, idx, passthrough))
        if bridges:
            br = np.array(bridges)
            support, hull = _evidence(ev, br, _unit(np.gradient(br, axis=1)), p)
            certified = (np.median(support.reshape(-1, 7), axis=1) >= .24) & (np.asarray(hull).reshape(-1, 7).max(axis=1) <= .08)
        used = set()
        for _, u, v, idx, passthrough in sorted(candidates):
            i, j = ids[u], ids[v]
            if i in used or j in used or (idx is not None and not certified[idx]):
                continue
            left, right = tracks[i], tracks[j]
            ca, cb = left.c, right.c
            path = [left.x if u%2 else left.x[::-1]]
            if idx is not None:
                path.append(bridges[idx][1:-1])
                stats["bridged_gaps"] += 1
            path.append(right.x[::-1] if v%2 else right.x)
            ca.start_node_id, ca.end_node_id = _nid(ca, 1-u%2), _nid(cb, 1-v%2)
            _blend(ca, cb, weights[i], weights[j])
            weights[i] += weights[j]
            if sculptural_refit:
                sculptural_refit(ca, cb, path, u%2, v%2, p)
            else:
                _refit(ca, np.vstack(path), p, [ca, cb])
            tracks[i] = _Track(ca, p)
            del net.curves[j], tracks[j]
            used.update((i, j))
            changed.add(i)
            stats["chains_joined"] += 1
            stats["t_passthrough_merges"] += int(passthrough)
        if not used:
            break
        net.rebuild_node_incidence()


def _closest_lines(a, u, b, v):
    dot = u @ v
    denom = 1 - dot*dot
    d = b - a
    s = (d @ u - dot*(d @ v)) / denom
    t = dot*s - d @ v
    return a + s*u, b + t*v


def _corners(net, tracks, p, stats, changed, locked):
    if not tracks:
        return
    ids, x, _ = _endpoints(tracks)
    pairs = cKDTree(x).query_pairs(3.6*p, output_type="ndarray")
    a, b = pairs.T
    gaps = np.linalg.norm(x[a] - x[b], axis=1)
    next_node = max(net.nodes, default=-1) + 1
    for k in np.argsort(gaps):
        u, v = pairs[k]
        i, j = ids[u], ids[v]
        ea, eb = u%2, v%2
        ca, cb = tracks[i].c, tracks[j].c
        if (i == j or _anchor(ca) or _anchor(cb) or (i, ea) in locked or (j, eb) in locked
                or max(_degree(net, ca, ea), _degree(net, cb, eb)) >= 2):
            continue
        # Recompute directions after any earlier snap at the opposite end.
        tu = tracks[i].t[-ea] * (1 if ea else -1)
        tv = tracks[j].t[-eb] * (1 if eb else -1)
        if abs(tu @ tv) > COS[25]:
            continue
        if tracks[i].line and tracks[j].line:
            pa, pb = _closest_lines(x[u], tu, x[v], tv)
            point = (pa + pb) / 2
            if max(np.linalg.norm(point-x[u]), np.linalg.norm(point-x[v])) > 3.8*p:
                continue
        elif gaps[k] <= 2.8*p:
            point = (x[u] + x[v]) / 2
        else:
            continue
        if any((point-c.control_points[e-1]) @ tan <= 0
               for c, e, tan in ((ca, ea, tu), (cb, eb, tv))):
            continue
        net.nodes[next_node] = JunctionNode(next_node, point.copy(), kind="CORNER")
        for i, e in ((i, ea), (j, eb)):
            c = tracks[i].c
            c.control_points[-e] = point
            _set_node(c, e, next_node)
            tracks[i] = _Track(c, p)
            changed.add(i)
            locked.add((i, e))
        next_node += 1
        stats["corners_snapped"] += 1


def _junction_hit(x, tangents, lengths, other, p, boundary):
    """Return a trim or extension candidate against one finite target."""
    hit, target_t, along = other.project(x)
    dist = np.linalg.norm(hit - x, axis=1)
    alignment = abs(np.sum(target_t * tangents, axis=1))

    if boundary and len(x) > 1:
        k = int(dist.argmin())
        if k > 0 and dist[k] <= 1.2*p and dist[k] < dist[0] and alignment[k] <= COS[24]:
            pa, pb = _closest_lines(x[k], tangents[k], hit[k], target_t[k])
            tail = lengths[k] + (pa - x[k]) @ tangents[k]
            bounded, _, _ = other.project(pb[None])
            if (.4*p <= tail <= 3.8*p and tail < lengths[-1]
                    and np.linalg.norm(pa - bounded[0]) <= 1.2*p
                    and np.linalg.norm(pa - x[k]) <= .65*p):
                # Keep every source sample after the refined intersection.
                return 0, np.linalg.norm(pa - bounded[0]), np.searchsorted(lengths, tail, side="right"), bounded[0]

    if not boundary and not 0 < along[0] < other.s[-1]:
        return None
    if dist[0] > (4.2 if boundary else 3.2)*p or alignment[0] > COS[22 if boundary else 28]:
        return None
    # Exact planar intersection, or the closest point on the finite target
    # if the infinite-carrier solution would extend the source too far.
    _, pb = _closest_lines(x[0], tangents[0], hit[0], target_t[0])
    bounded, _, _ = other.project(pb[None])
    limit = (4.2 if boundary else 3.6)*p
    point = bounded[0] if np.linalg.norm(bounded[0] - x[0]) <= limit else hit[0]
    return 1, dist[0], 1, point


def _snap_ends(net, sources, targets, index, p, boundary, stats, changed, locked, contacts):
    """Keep earlier T-junctions incident if a receiving curve is subsequently edited."""
    for i, tr in sources.items():
        c = tr.c
        if _anchor(c):
            continue
        for e in (0, 1):
            if (i, e) in locked or _degree(net, c, e) >= 2:
                continue
            x = tr.x[::-1] if e else tr.x
            ts = -tr.t[::-1] if e else tr.t
            lengths = tr.s[-1] - tr.s[::-1] if e else tr.s
            n = np.searchsorted(lengths, 3.8*p, side="right") + 1 if boundary else 1
            best = None
            for j in index.nearby(x[:n:3], (6.6 if boundary else 4.5)*p):
                if j == i:
                    continue
                hit = _junction_hit(x[:n], ts[:n], lengths, targets[j], p, boundary)
                if hit is not None:
                    mode, dist, cut, point = hit
                    candidate = (mode, dist, j, cut, point)
                    if best is None or candidate[:3] < best[:3]:
                        best = candidate
            if best is None:
                continue
            mode, _, j, cut, point = best
            if (point - x[-1]) @ (x[0] - x[-1]) <= 0:
                continue
            candidate = replace(c, control_points=c.control_points.copy(), ribbon=replace(c.ribbon))
            if tr.line:
                candidate.control_points[-e] = point
            else:
                path = np.vstack((point, x[cut:]))
                _refit(candidate, path[::-1] if e else path, p, [c])
            updated = _Track(candidate, p)
            if i in contacts:
                pins = np.asarray(contacts[i])
                projected, _, _ = updated.project(pins)
                if np.any(np.linalg.norm(pins - projected, axis=1) > 1e-5*p):
                    continue
            c.control_points, c.primitive_type = candidate.control_points, candidate.primitive_type
            c.knots, c.degree, c.ribbon = candidate.knots, candidate.degree, candidate.ribbon
            updated.c = c
            tr = sources[i] = updated
            nid = _nid(c, e)
            if nid in net.nodes:
                net.nodes[nid].position = point.copy()
            changed.add(i)
            locked.add((i, e))
            contacts.setdefault(j, []).append(point)
            if boundary:
                key = "g1_overshoots_trimmed" if mode == 0 else "endpoints_snapped_g1"
            else:
                key = "t_junctions_snapped"
            stats[key] += 1


def _prune_micro_strokes(net, tracks, boundary, p, ev, locked, contacts, stats):
    short = [tr for tr in tracks.values() if not _anchor(tr.c) and tr.s[-1] < 6*p]
    if not short:
        return
    structural = {**boundary, **tracks}
    index = _Index(structural)
    support, _ = _evidence(ev, [tr.x for tr in short], [tr.t for tr in short], p)
    offset = 0
    for tr in short:
        c = tr.c
        i = c.curve_id
        strength = np.median(support[offset:offset + len(tr.x)])
        offset += len(tr.x)
        # Preserve receiving rails that carry an interior T-junction.
        if i in contacts:
            continue
        anchored = sum((i, e) in locked or _degree(net, c, e) >= 2 for e in (0, 1))
        if anchored < 2 and tr.s[-1] < 3.6*p and strength < .30:
            del tracks[i], net.curves[i]
            stats["retired_dangling_barbs"] += 1
            stats["noise_retired"] += 1
        elif anchored == 0 and (c.ribbon.planar_dihedral_deg < 46 or strength < .36):
            ends = tr.x[[0, -1]]
            nearby = index.nearby(ends, 3.7*p) - {i}
            if any(np.linalg.norm(structural[j].project(ends)[0] - ends, axis=1).min() <= 2.4*p
                   for j in nearby):
                continue
            c.ribbon.cole_grade = "G5_SHADING_MICRODETAIL"
            c.ribbon.cole_category = "SHADING_DETAIL_LINE"
            c.ribbon.cole_salience = round(min(float(c.ribbon.cole_salience), .28), 4)
            del tracks[i]
            stats["demoted_g2_splinters_to_g5"] += 1


def _refresh_carriers(net, changed):
    next_id = max(net.carriers, default=-1) + 1
    for i in sorted(changed.intersection(net.curves)):
        c = net.curves[i]
        old = net.carriers.get(c.carrier_id)
        if old is None or len(old.member_curve_ids) > 1:
            if old is not None:
                old.member_curve_ids = [j for j in old.member_curve_ids if j != i]
            c.carrier_id = next_id
            next_id += 1
        ctrl = c.control_points
        origin, axis, radius = ctrl[0], _unit(ctrl[-1]-ctrl[0]), 0.
        if c.primitive_type == "ARC_3D":
            geom = circular_arc_geometry_from_3pt(*ctrl)
            origin, axis, radius = geom["center"], geom["normal"], geom["radius"]
        net.carriers[c.carrier_id] = GeometricCarrierSpec(
            c.carrier_id, c.primitive_type, origin.copy(), axis, radius, member_curve_ids=[int(i)])


@torch.no_grad()
def optimize_g2_structural_wireframe(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
    *,
    detail_evaluator: GPUViewFieldEvaluator | None = None,
) -> dict[str, Any]:
    """Consolidate structural creases in place and anchor free crease ends to contours."""
    _validate_training_only_views(bundle, evaluator)
    ev = evaluator
    if detail_evaluator is not None:
        _validate_training_only_views(bundle, detail_evaluator)
        if detail_evaluator.num_views == evaluator.num_views:
            ev = detail_evaluator
    p = max(float(bundle.median_pixel_scale), 1e-6)
    grades = {G1: {}, G2: {}, G3: {}}
    for i, c in net.curves.items():
        if c.ribbon and c.ribbon.cole_grade in grades:
            grades[c.ribbon.cole_grade][i] = _Track(c, p)
    tracks, boundary = grades[G2], grades[G1]
    before = len(tracks)
    stats = dict.fromkeys(("parallel_absorbed", "shingles_trimmed", "noise_retired", "g1_shadows",
                           "chains_joined", "bridged_gaps", "corners_snapped", "t_junctions_snapped",
                           "g1_overshoots_trimmed", "endpoints_snapped_g1", "t_passthrough_merges",
                           "retired_dangling_barbs", "demoted_g2_splinters_to_g5"), 0)
    changed, locked = set(), set()
    net.rebuild_node_incidence()
    weights = {i: tr.s[-1] for i, tr in tracks.items()}
    g1_index = _Index(boundary, stride=1)
    _consolidate(net, tracks, boundary, g1_index, p, stats, changed, weights)
    net.rebuild_node_incidence()
    if len(tracks) >= 2:
        fixed = {**boundary, **grades[G3]}
        fixed.update((i, _Track(c, p)) for i, c in net.curves.items() if i not in tracks and i not in fixed)
        _chain(net, tracks, ev, p, stats, changed, weights, fixed)
    _consolidate_post_chain(net, tracks, boundary, g1_index, p, stats, weights)
    net.rebuild_node_incidence()
    hubs = _implicit_hubs(net, p)
    locked.update((i, e) for tier in (tracks, grades[G3]) for i, tr in tier.items()
                  for e in (0, 1) if tuple(tr.x[-e]) in hubs)
    _corners(net, tracks, p, stats, changed, locked)
    contacts = {}
    _snap_ends(net, tracks, tracks, _Index(tracks), p, False, stats, changed, locked, contacts)
    if boundary:
        for sources in (tracks, grades[G3]):
            _snap_ends(net, sources, boundary, g1_index, p, True, stats, changed, locked, contacts)
    net.rebuild_node_incidence()
    _prune_micro_strokes(net, tracks, boundary, p, ev, locked, contacts, stats)
    _refresh_carriers(net, changed)
    net.rebuild_node_incidence()
    major = 0
    for i, tr in tracks.items():
        anchored = sum(_degree(net, tr.c, e) >= 2 or (i, e) in locked for e in (0, 1))
        score = (.35 * np.clip(tr.c.ribbon.planar_dihedral_deg / 90., 0, 1)
                 + .35 * min(tr.s[-1] / (30*p), 1) + .15 * anchored + .6 * _anchor(tr.c))
        major += int(score >= .60)
    lengths = [tr.s[-1] / p for tr in tracks.values()]
    median, p90 = np.percentile(lengths, [50, 90]) if lengths else (0., 0.)
    stats.update(median_g2_stroke_len_p=float(median), p90_g2_stroke_len_p=float(p90),
                 before_g2_curves=before, after_g2_curves=len(tracks), major_g2_curves=major,
                 minor_g2_curves=len(tracks)-major, reduction_pct=100*(before-len(tracks))/max(1, before))
    return stats
