"""Local hypotheses in median-pixel units. Only the balanced installer writes geometry."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
from scipy.spatial import cKDTree

from .canonical_contract import (
    ARCHITECTURAL_APERTURE,
    COAXIAL_REVOLUTION_RIM,
    OPEN_FRAME,
    PARALLEL_BEAM_RAIL,
    PLANAR_FRAME,
    SOLID_BOX_FACE,
    STANDALONE_CIRCLE_ARC,
    is_certified_structural_anchor,
    remap_members,
    subtype,
)
from .schema import GeometricCarrierSpec, JunctionNode

norm = np.linalg.norm
tau = 2 * math.pi
FAMILIES = (
    "circles_arcs",
    "coaxial_stacks",
    "frames_rects_boxes",
    "beams_rails",
    "legacy_windows",
    "legacy_rings",
)


def unit(x):
    return x / np.maximum(norm(x, axis=-1, keepdims=True), 1.0e-12)


def cos(deg):
    return math.cos(math.radians(deg))


@dataclass
class Span:
    ids: tuple
    points: np.ndarray
    error: float = 0.0
    circle: tuple | None = None
    legacy_id: int | None = None
    dev90: float = 0.0
    turning_seed: bool = False

    @property
    def direction(self):
        return unit(self.points[-1] - self.points[0])

    @property
    def length(self):
        return norm(np.diff(self.points, axis=0), axis=1).sum()


@dataclass
class Proposal:
    family: str
    kind: str
    spans: list[Span]
    order: int
    delta: float = 0.0

    @property
    def claims(self):
        return {i for s in self.spans for i in s.ids}

    @property
    def length(self):
        return sum(s.length for s in self.spans)


def _samples(net, p):
    for i, c in sorted(net.curves.items()):
        if (
            is_certified_structural_anchor(c)
            or c.role == "BRIDGE"
            or (c.ribbon and c.ribbon.view_mode == "HORIZON_CONTOUR")
        ):
            continue
        if c.primitive_type == "LINE_3D":
            x = np.linspace(*c.control_points[[0, -1]], 5)
        else:
            x = c.evaluate(max(11, int(c.arc_length() / p) + 1))[1]
        if norm(x[-1] - x[0]) >= 1.5 * p:
            yield i, x / p


def _links(ends, gap):
    if not len(ends):
        return
    for i, j in sorted(cKDTree(ends.reshape(-1, 3)).query_pairs(gap)):
        if i // 2 != j // 2:
            yield i // 2, i % 2, j // 2, j % 2


def _chains(parts, turning):
    """Walk oriented end contacts. Reversing a path reverses its binormal."""
    if not parts:
        return
    ends = np.array([s[[0, -1]] for s in parts.values()])
    dirs = unit(ends[:, 1] - ends[:, 0])
    keys = list(parts)
    adj = defaultdict(list)
    for i, a, j, b in _links(ends, 3.5 if turning else 1.8):
        d, e = dirs[i] * (2 * a - 1), dirs[j] * (1 - 2 * b)
        angle = d @ e
        if turning:
            if not cos(45) <= angle <= cos(2.5):
                continue
            axis = unit(np.cross(d, e))
        else:
            offset = ends[i, a] - ends[j, b]
            if angle < cos(5.5) or max(norm(np.cross(offset, z)) for z in (d, e)) > 0.75:
                continue
            axis = None
        gap = norm(ends[i, a] - ends[j, b])
        adj[i, a].append((gap, j, 1 - b, axis))
        adj[j, b].append((gap, i, 1 - a, -axis if turning else None))
    seen = set()
    for start in sorted(adj, key=lambda k: (k[0], 1 - k[1]) in adj):
        path, axis, k = [start[0]], None, start
        while True:
            options = [
                (gap, j, b, v)
                for gap, j, b, v in adj.get(k, ())
                if j not in path and (axis is None or v @ axis >= cos(25))
            ]
            if not options:
                break
            _, j, b, axis = min(options, key=lambda o: o[:3])
            path.append(j)
            k = j, b
        ids = tuple(sorted(keys[j] for j in path))
        if len(ids) >= 2 and ids not in seen:
            seen.add(ids)
            yield ids


def angular_union(angles):
    """Union observed finite intervals on S1, joining only actual wraparound."""
    pieces = []
    for theta in angles:
        t = np.unwrap(theta)
        width = min(tau, np.ptp(t))
        lo = t.min() % tau
        pieces.append((lo, min(tau, lo + width)))
        if lo + width > tau:
            pieces.append((0.0, lo + width - tau))
    merged = []
    for a, b in sorted(pieces):
        if merged and a <= merged[-1][1] + 1.0e-9:
            merged[-1] = merged[-1][0], max(b, merged[-1][1])
        else:
            merged.append((a, b))
    if len(merged) > 1 and merged[0][0] <= 1.0e-9 and merged[-1][1] >= tau - 1.0e-9:
        merged[-1] = merged[-1][0], merged.pop(0)[1] + tau
    return merged


def _circle_fit(parts, ids):
    chunks = [parts[i] for i in ids]
    x = np.vstack(chunks)
    m = x.mean(0)
    # One trimmed refit limits leverage from outlying donor endpoints.
    n = np.linalg.svd(x - m, full_matrices=False)[2][-1]
    distance = abs((x - m) @ n)
    core = x[distance <= max(0.05, np.percentile(distance, 90))]
    m = core.mean(0)
    _, s, (u, v, n) = np.linalg.svd(core - m, full_matrices=False)
    if s[1] < 0.2 or s[2] > 0.045 * s[1]:
        return
    xy = (x - m) @ np.stack([u, v]).T
    a, b, k = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(x))], (xy * xy).sum(1), rcond=None)[0]
    r = math.sqrt(max(0.0, k + a * a + b * b))
    if r < 5.5:
        return
    center = m + a * u + b * v
    rel = x - center
    h = rel @ n
    radial = norm(rel - h[:, None] * n, axis=1) - r
    if np.percentile(abs(h), 90) > 0.65 or np.percentile(abs(radial), 90) > min(0.75, 0.05 * r):
        return
    d = unit(np.vstack([np.gradient(y, axis=0) for y in chunks]))
    if np.percentile(abs((unit(np.cross(n, rel)) * d).sum(1)), 10) < cos(12):
        return
    theta = np.arctan2(rel @ v, rel @ u)
    intervals = angular_union(np.split(theta, np.cumsum(list(map(len, chunks)))[:-1]))
    sweep = sum(b - a for a, b in intervals)
    if sweep < math.radians(30):
        return
    # Compare the circle with a TLS line and a piecewise cubic spline.
    # Penalize independent control coordinates and integrated turning variation.
    residual = np.mean(radial**2 + h**2)
    line = (s[1] ** 2 + s[2] ** 2) / len(x)
    curvature = np.concatenate([norm(np.diff(unit(np.diff(y, axis=0)), axis=0), axis=1) for y in chunks])
    spline = 0.22 * (3 * max(4, len(ids) + 1) - 6) / max(6, r * sweep) + np.var(curvature)
    # A smooth low-order fit can be cheaper than an interpolant. Fit
    # the cubic directly using the unwrapped angular coordinate, cutting
    # at the largest empty sector rather than at a fixed world direction.
    if residual > 1.0e-10:
        t = np.sort(theta)
        start = t[(np.diff(np.r_[t, t[0] + tau]).argmax() + 1) % len(t)]
        stations = (theta - start) % tau
        stations /= max(stations.max(), 1.0e-9)
        basis = np.vander(stations, 4)
        fitted = basis @ np.linalg.lstsq(basis, rel, rcond=None)[0]
        cubic = np.mean(norm(fitted - rel, axis=1) ** 2) + 0.22 * 6 / max(6, r * sweep)
        spline = min(spline, cubic)
    if residual >= min(line, spline):
        return
    return center, u, v, np.cross(u, v), r, intervals, sweep, residual, ids


def _structural(curve):
    return bool(curve.ribbon and curve.ribbon.edge_class in ("DIHEDRAL_CREASE", "SILHOUETTE_CONTOUR"))


def _sweep_fragments(parts, tree, owners, tangents, fit, used):
    """A dense ring query bounds the search, then test whole traces in 3D."""
    c, u, v, n, r = fit[:5]
    angles = np.arange(0, tau, 2 / r)[:, None]
    ring = c + r * (np.cos(angles) * u + np.sin(angles) * v)
    # A qualifying sample lies within 1.21p of the circle and within
    # another 1p of a query station, regardless of the seed's coverage.
    near = tree.query_ball_point(ring, 2.25)
    candidates = {owners[k] for hits in near for k in hits}
    ids = set(fit[-1])
    for i in sorted(candidates - ids - used):
        rel = parts[i] - c
        h = rel @ n
        if np.percentile(abs(h), 90) > 0.8:
            continue
        radial = norm(rel - h[:, None] * n, axis=1)
        if np.percentile(abs(radial - r), 90) > min(0.9, 0.05 * r):
            continue
        alignment = abs((unit(np.cross(n, rel)) * tangents[i]).sum(1))
        if np.percentile(alignment, 10) >= cos(15):
            ids.add(i)
    if len(ids) > len(fit[-1]):
        return _circle_fit(parts, tuple(sorted(ids))) or fit
    return fit


def propose_general_planar_circles(net, p_med, samples=None):
    parts = dict(_samples(net, p_med)) if samples is None else samples
    # Shallow arcs are locally indistinguishable from smooth free tracks.
    # Compare nearby material edges with texture before filtering donors.
    context = [i for i in parts if net.curves[i].ribbon]
    if context:
        neighborhood = cKDTree([parts[i].mean(0) for i in context])
        edge_balance = np.array(
            [
                {"DIHEDRAL_CREASE": 1, "SURFACE_STRIPE": -1}.get(net.curves[i].ribbon.edge_class, 0)
                for i in context
            ]
        )
    parts = {i: x for i, x in parts.items() if _structural(net.curves[i])}
    short = {i: x for i, x in parts.items() if norm(x[0] - x[-1]) <= 28}
    # A closed spline has no usable endpoint chord for a chain, but is
    # itself a finite trace. Keep it out of the rail and endpoint indices.
    closed = {}
    for i, c in net.curves.items():
        if (
            i not in parts
            and _structural(c)
            and "BSPLINE" in c.primitive_type
            and c.role != "BRIDGE"
            and not is_certified_structural_anchor(c)
            and not (c.ribbon and c.ribbon.view_mode == "HORIZON_CONTOUR")
            and c.arc_length() >= 10 * p_med
        ):
            closed[i] = c.evaluate(max(11, int(c.arc_length() / p_med) + 1))[1] / p_med
    parts = {**parts, **closed}
    seeds = [(i,) for i in parts if net.curves[i].primitive_type != "LINE_3D"]
    seeds.extend(_chains(short, True))
    fits = []
    for ids in seeds:
        fit = _circle_fit(parts, ids)
        if fit:
            fits.append(fit)
    if not fits:
        return []
    tree = cKDTree(np.vstack(list(parts.values())))
    owners = np.repeat(list(parts), list(map(len, parts.values()))).tolist()
    tangents = {i: unit(np.gradient(x, axis=0)) for i, x in parts.items()}
    used, rings = set(), []
    for fit in sorted(fits, key=lambda f: -f[6]):
        if used.intersection(fit[-1]):
            continue
        turning_seed = len(fit[-1]) > 1
        fit = _sweep_fragments(parts, tree, owners, tangents, fit, used)
        c, u, v, n, r, intervals, sweep, err, ids = fit
        if r * sweep < min(10.0, 1.15 * r):
            continue
        if r * (1 - math.cos(min(sweep, math.pi) / 2)) < 1.8:
            continue
        spans = []
        for a, b in intervals:
            if (b - a) * r < 4.0:
                continue
            cuts = np.linspace(a, b, 1 + int(np.ceil((b - a) / math.pi)))
            for lo, hi in zip(cuts, cuts[1:]):
                t = np.linspace(lo, hi, max(7, int((hi - lo) * r) + 1))
                x = c + r * (np.cos(t[:, None]) * u + np.sin(t[:, None]) * v)
                spans.append(Span(ids, x, err, (c, u, v, n, r, lo, hi), turning_seed=turning_seed))
        if spans:
            rings.append((c, n, r, sweep, spans))
            used.update(ids)
    proposals = []
    for i, (c, n, r, sweep, spans) in enumerate(rings):
        standalone = sweep >= math.radians(75)
        if not standalone and r * sweep >= 16 and context:
            position = np.vstack([s.points for s in spans]).mean(0)
            neighbors = neighborhood.query(position, k=min(128, len(context)))[1]
            standalone = edge_balance[neighbors].sum() >= 0
        if standalone:
            proposals.append(Proposal(FAMILIES[0], STANDALONE_CIRCLE_ARC, spans, 3))
        stack = list(spans)
        for d, m, t, _, more in rings[i + 1 :]:
            h = abs((c - d) @ n)
            if (
                abs(n @ m) >= cos(7)
                and 1.0 <= h <= 3 * max(r, t)
                and norm(np.cross(c - d, n)) <= max(1.2, 0.05 * min(r, t))
            ):
                stack.extend(more)
        if len(stack) > len(spans):
            proposals.append(Proposal(FAMILIES[1], COAXIAL_REVOLUTION_RIM, stack, 5))
    return proposals


def stable_rails(net, p_med, samples=None):
    parts = dict(_samples(net, p_med)) if samples is None else samples
    lines = {i: x for i, x in parts.items() if net.curves[i].primitive_type != "ARC_3D"}
    rails, used = [], set()
    chains = sorted(_chains(lines, False), key=len, reverse=True)
    for ids in chains + [(i,) for i in lines]:
        if used.intersection(ids):
            continue
        x = np.vstack([lines[i] for i in ids])
        if sum(norm(lines[i][-1] - lines[i][0]) for i in ids) < 4:
            continue
        m = x.mean(0)
        d = np.linalg.svd(x - m, full_matrices=False)[2][0]
        t = (x - m) @ d
        if np.ptp(t) < 4:
            continue
        dev = norm(x - m - t[:, None] * d, axis=1)
        dev90 = float(np.percentile(dev, 90))
        if dev90 > 0.8 or dev.max() > 1.4:
            continue
        if any(np.percentile(abs(unit(np.diff(lines[i], axis=0)) @ d), 10) < cos(11) for i in ids):
            continue
        rails.append(Span(ids, m + np.array([t.min(), t.max()])[:, None] * d, np.mean(dev**2), dev90=dev90))
        used.update(ids)
    return rails


def _crease(net, rail):
    return all(
        net.curves[i].ribbon and net.curves[i].ribbon.edge_class == "DIHEDRAL_CREASE" for i in rail.ids
    )


def propose_local_frames_and_boxes(net, p_med, rails=None, validated=()):
    rails = stable_rails(net, p_med) if rails is None else rails
    # Reassociate validated sides with finite TLS rails before the wall peer gate.
    ends = np.array([s.points for s in rails])
    dirs = np.array([s.direction for s in rails])
    adj = defaultdict(list)
    proposals, cycles = [], {}
    for i, a, j, b in _links(ends, 6.5):
        if abs(dirs[i] @ dirs[j]) > cos(82):
            continue
        # Closest points on the outward continuations. Permit only a
        # small overshoot behind a chipped endpoint, never a crossing.
        d, e = dirs[i] * (2 * a - 1), dirs[j] * (2 * b - 1)
        offset = ends[j, b] - ends[i, a]
        t, z = np.linalg.lstsq(np.stack((d, -e), axis=1), offset, rcond=None)[0]
        if min(t, z) < -1.2 or max(t, z) > 4.2 or norm(offset + z * e - t * d) > 1.2:
            continue
        adj[i, a].append((j, b))
        adj[j, b].append((i, a))
        if all(rails[k].length >= 12 and _crease(net, rails[k]) for k in (i, j)):
            proposals.append(Proposal(FAMILIES[2], OPEN_FRAME, [rails[i], rails[j]], 2))

    def frame(indices):
        x = ends[list(indices)].reshape(-1, 3)
        n = np.linalg.svd(x - x.mean(0), full_matrices=False)[2][-1]
        if np.percentile(abs((x - x.mean(0)) @ n), 90) > 0.9:
            return
        spans = [rails[k] for k in indices]
        if len(indices) == 4:
            cycles[frozenset(indices)] = n
        else:
            proposals.append(Proposal(FAMILIES[2], OPEN_FRAME, spans, 3))

    for corners in validated:
        # A validated side may be a subinterval of a longer rail or have
        # multiple collinear donors. Recheck extent, offset and both corners.
        sides = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            length = norm(b - a)
            if not len(rails) or length < 4:
                continue
            d = unit(b - a)
            projection = (ends - a) @ d
            lateral = norm(ends - a - projection[:, :, None] * d, axis=2)
            candidates = np.flatnonzero(
                (abs(dirs @ d) >= cos(8))
                & (lateral.max(1) <= 1.15)
                & (projection.max(1) > 0)
                & (projection.min(1) < length)
            )
            # Measure union support, never count overlaps or missing ends.
            runs = []
            for k in sorted(candidates, key=lambda k: projection[k].min()):
                lo, hi = sorted(projection[k].clip(0, length))
                if not runs or lo > runs[-1][1] + 2.5:
                    runs.append([lo, lo, 0.0, []])
                run = runs[-1]
                if hi > run[1]:
                    run[2] += hi - max(lo, run[1])
                    run[1] = hi
                    run[3].append(k)
            if runs:
                lo, hi, covered, keys = max(runs, key=lambda run: run[2])
                if covered >= 0.55 * length:
                    owners = tuple(i for k in keys for i in rails[k].ids)
                    sides.append(
                        Span(owners, a + np.array([lo, hi])[:, None] * d, float(np.mean(lateral[keys] ** 2)))
                    )
        if len(sides) == 3:
            proposals.append(Proposal(FAMILIES[2], OPEN_FRAME, sides, 3))
        if len(sides) == 4:
            proposals.append(Proposal(FAMILIES[2], PLANAR_FRAME, sides, 4))
            continue
        if not len(rails):
            break
        ids = []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            diff = np.minimum(norm(ends - [a, b], axis=2).max(1), norm(ends - [b, a], axis=2).max(1))
            if diff.min() <= 2.2 and abs(dirs[diff.argmin()] @ unit(b - a)) >= cos(4):
                ids.append(int(diff.argmin()))
        if len(set(ids)) == 4 and all(
            any(k == j for a in (0, 1) for k, _ in adj[i, a]) for i, j in zip(ids, ids[1:] + ids[:1])
        ):
            frame(ids)
    for i in range(len(rails)):
        for j, b in adj[i, 0]:
            for k, c in adj[i, 1]:
                if j == k or (dirs[j] * (1 - 2 * b)) @ (dirs[k] * (1 - 2 * c)) < cos(8):
                    continue
                frame((j, i, k))
                for l, d in adj[j, 1 - b]:
                    if (
                        (l, 1 - d) in adj[k, 1 - c]
                        and len({i, j, k, l}) == 4
                        and abs(dirs[l] @ dirs[i]) >= cos(8)
                    ):
                        frame((j, i, k, l))
    for ids in cycles:
        proposals.append(Proposal(FAMILIES[2], PLANAR_FRAME, [rails[k] for k in sorted(ids)], 4))
    for a, b in combinations(cycles, 2):
        if len(a & b) == 1 and abs(cycles[a] @ cycles[b]) <= cos(80):
            proposals.append(Proposal(FAMILIES[2], SOLID_BOX_FACE, [rails[k] for k in sorted(a | b)], 5))
    return proposals


def propose_parallel_collinear_beams(net, p_med, rails=None):
    all_rails = stable_rails(net, p_med) if rails is None else rails
    rails = [s for s in all_rails if s.length >= 14 and s.dev90 <= 0.65]
    if len(rails) < 2:
        return []
    ends = np.array([s.points for s in rails])
    mid = ends.mean(1)
    dirs = unit(ends[:, 1] - ends[:, 0])
    lengths = norm(ends[:, 1] - ends[:, 0], axis=1)
    # A connecting member must have its own observed endpoints on the
    # two rails. Proximity between the two rails alone is not a junction.
    contacts = defaultdict(set)
    tree = cKDTree(ends.reshape(-1, 3))
    for bar in all_rails:
        near = tree.query_ball_point(bar.points, 2.5)
        for a in near[0]:
            for b in near[1]:
                if a // 2 != b // 2 and max(
                    abs(dirs[a // 2] @ bar.direction), abs(dirs[b // 2] @ bar.direction)
                ) <= cos(75):
                    contacts[min(a, b) // 2].add(max(a, b) // 2)
    groups = defaultdict(set)
    pairs = set()
    structural = [all(_structural(net.curves[k]) for k in s.ids) for s in rails]
    crease = [_crease(net, s) for s in rails]
    # Index by projective direction first, then prune using finite extents.
    tree = cKDTree(np.vstack([dirs, -dirs]))
    candidates = {
        (min(i, j % len(rails)), max(i, j % len(rails)))
        for i, j in tree.query_pairs(math.sqrt(2 - 2 * cos(5)))
        if i < len(rails)
    }
    for i, j in sorted(candidates):
        if not (structural[i] and structural[j]) and j not in contacts[i]:
            continue
        longest = max(lengths[i], lengths[j])
        if norm(mid[i] - mid[j]) > max(2 * longest, longest + 16):
            continue
        if abs(dirs[i] @ dirs[j]) < cos(5):
            continue
        a, b = sorted((ends[j] - ends[i, 0]) @ dirs[i])
        lo, hi = max(0.0, a), min(lengths[i], b)
        sep = norm(np.cross(mid[j] - mid[i], dirs[i]))
        both_creases = crease[i] and crease[j]
        if hi < lo:
            # Keep the existing two finite collinear runs, never fill the gap.
            if both_creases and lo - hi <= 16 and sep <= 0.9 and abs(dirs[i] @ dirs[j]) >= cos(4.5):
                pairs.add((i, j))
            continue
        overlap = (hi - lo) / min(lengths[i], lengths[j])
        if overlap < 0.5 or not 1.2 <= sep <= longest:
            continue
        x = ends[i, 0] + np.linspace(lo, hi, 11)[:, None] * dirs[i]
        offsets = norm(np.cross(x - mid[j], dirs[j]), axis=1)
        spread = np.percentile(abs(offsets - np.median(offsets)), 90)
        if spread > 0.9:
            continue
        if structural[i] and structural[j]:
            groups[i].add(j)
            groups[j].add(i)
        termination = min(abs(a), abs(b - lengths[i])) <= 3.5
        tube = (
            sep <= 8
            and overlap >= 0.6
            and spread <= 0.75
            and (termination or j in contacts[i] or min(lengths[i], lengths[j]) >= 22)
        )
        # Cross-members also seed hypotheses. The physical prior still
        # checks both donors and the tube width before certification.
        if (both_creases and sep >= 1.5) or tube or j in contacts[i]:
            pairs.add((i, j))
    sets = set(pairs)
    for i, others in groups.items():
        for j, k in combinations(sorted(others), 2):
            if j in groups[k]:
                sets.add(tuple(sorted((i, j, k))))
    proposals = []
    for ids in sorted(sets):
        d = unit(sum(dirs[j] * np.sign(dirs[ids[0]] @ dirs[j]) for j in ids))
        spans = []
        for j in ids:
            x = ends[j] - mid[j]
            shift = (x @ d)[:, None] * d - x
            # Bound the prior itself, even on long or tapered members.
            y = ends[j] + shift * min(0.5, 0.5 / max(1.0e-9, norm(shift[0])))
            spans.append(
                Span(rails[j].ids, y, rails[j].error + np.mean((y - ends[j]) ** 2), dev90=rails[j].dev90)
            )
        proposals.append(Proposal(FAMILIES[3], PARALLEL_BEAM_RAIL, spans, 1))
    return proposals


def _persistent(x, lifted, cams, axes, required, arc, legacy, multi=False, tight=False):
    """Split cameras along their widest baseline and compare independent 3D lifts."""
    valid = np.isfinite(lifted).all(2)
    valid &= abs(np.einsum("vni,vi->vn", lifted - x, axes)) <= 1.8
    sight = unit(cams - x.mean(0))
    voters = np.flatnonzero(valid.mean(1) >= (0.12 if legacy else 0.25 if multi else 0.35))
    if len(voters) < required:
        return "insufficient_views", 0.0
    sim = sight[voters] @ sight[voters].T
    i, j = np.unravel_index(sim.argmin(), sim.shape)
    if sim[i, j] > cos(18 if multi and not legacy else 20):
        return "baseline", 0.0
    independent = [int(i), int(j)]
    for k in np.argsort(-valid[voters].sum(1)):
        if (sim[k, independent] <= cos(5)).all():
            independent.append(int(k))
    if len(independent) < required:
        return "dependent_views", 0.0
    ordered = voters[np.argsort(sim[i] - sim[j])]
    a, b = np.array_split(ordered, 2)
    shared = valid[a].any(0) & valid[b].any(0)
    coverage = float(shared.mean())
    if shared.sum() < 4 or coverage < (0.16 if legacy else 0.35 if multi else 0.55):
        return "subset_coverage", coverage

    def lift(group):
        return np.nanmedian(np.where(valid[group, :, None], lifted[group], np.nan)[:, shared], axis=0)

    left, right = lift(a), lift(b)
    limit = 1.65 if legacy else 1.25 if tight else 1.55
    if multi and not legacy and not arc:
        # Compare line estimates at corresponding shared stations. This
        # removes quantization jitter without fitting either group to the
        # proposed line or extrapolating beyond the common interval.
        t = x[shared] @ unit(x[-1] - x[0])
        basis = np.column_stack([t - t.mean(), np.ones_like(t)])
        left, right = (basis @ np.linalg.lstsq(basis, y, rcond=None)[0] for y in (left, right))
    if np.percentile(norm(left - right, axis=1), 75) > limit:
        return "subset_drift", coverage
    # Compare tangents over finite chords and, on curved spans, plane normals.
    step = max(2, len(left) // 3)
    dirs = [unit(y[step:] - y[:-step]) for y in (left, right, x[shared])]
    if min(np.median((a * b).sum(1)) for a, b in combinations(dirs, 2)) < cos(18):
        return "subset_tangent", coverage
    if arc:
        normals = [np.linalg.svd(y - y.mean(0), full_matrices=False)[2][-1] for y in (left, right, x[shared])]
        if min(abs(a @ b) for a, b in combinations(normals, 2)) < cos(20):
            return "subset_plane", coverage
    return "", coverage


def _tight_lift(q, source):
    if source is None or q.kind not in (PARALLEL_BEAM_RAIL, STANDALONE_CIRCLE_ARC):
        return False
    ribbons = [source.curves[i].ribbon for i in q.claims]
    if not all(ribbons) or not any(r.planar_dihedral_deg > 0 for r in ribbons):
        return False
    if q.kind == PARALLEL_BEAM_RAIL:
        return (
            all(r.edge_class == "SILHOUETTE_CONTOUR" for r in ribbons)
            and min(r.photometric_stationarity for r in ribbons) < 0.55
        )
    return len(ribbons) == 1 and q.length < 20 and ribbons[0].planar_dihedral_deg < 25


def _certificates(proposals, evidence, p, source=None):
    parts = {id(s): s for q in proposals for s in q.spans}
    if not parts:
        return {}
    ev = evidence.evaluator
    if any(v.split != "train" for v in ev.views):
        raise ValueError("Training cameras required")
    cams = np.stack([v.cam_center for v in ev.views]) / p
    axes = np.stack([v.w2c[2, :3] for v in ev.views])
    checks = {}
    multi = {id(s) for q in proposals if len(q.spans) > 1 for s in q.spans}
    tight = {id(s) for q in proposals if _tight_lift(q, source) for s in q.spans}
    keys = list(parts)
    for start in range(0, len(keys), 256):
        batch = keys[start : start + 256]
        paths = [
            s.points if len(s.points) > 2 else np.linspace(*s.points, 17) for s in (parts[k] for k in batch)
        ]
        xyz = np.vstack(paths)
        tangent = unit(np.vstack([np.gradient(x, axis=0) for x in paths]))
        proof = evidence.query(xyz * p, tangent)
        lifts = evidence.lift_witness_pixels(proof.match_pixel) / p
        lifts[~proof.support_mask] = np.nan
        offset = 0
        for k, x in zip(batch, paths):
            s = parts[k]
            data = lifts[:, offset : offset + len(x)]
            offset += len(x)
            for count in (3, 4) if s.circle else (3,):
                vote = _persistent(
                    x,
                    data,
                    cams,
                    axes,
                    count,
                    s.circle is not None,
                    s.legacy_id is not None,
                    multi=k in multi,
                    tight=k in tight,
                )
                if (
                    s.legacy_id is None
                    and k in multi
                    and not s.circle
                    and vote[0] in ("insufficient_views", "subset_coverage")
                ):
                    # A self-occluded rail may have a single finite visible
                    # interval. Choose by support alone before testing drift.
                    observed = np.flatnonzero(np.isfinite(data).all(2).sum(0) >= 2)
                    runs = np.split(observed, np.flatnonzero(np.diff(observed) > 1) + 1)
                    run = max(runs, key=len)
                    if len(x) > len(run) >= 0.25 * len(x) and norm(x[run[-1]] - x[run[0]]) >= 4:
                        reason, support = _persistent(
                            x[run],
                            data[:, run],
                            cams,
                            axes,
                            count,
                            False,
                            False,
                            multi=True,
                            tight=k in tight,
                        )
                        if not reason:
                            vote = "", support * len(run) / len(x)
                checks[k, count] = vote
    return checks


def _physical_prior(q, source):
    """A zero angle is not evidence of a flat edge on an unmeasured network."""
    curves = [source.curves[i] for i in q.claims]
    ribbons = [c.ribbon for c in curves]
    if not ribbons or not all(ribbons):
        return False
    angles = [r.planar_dihedral_deg for r in ribbons]
    has_dihedral = any(a > 0 for a in angles)
    if q.kind in (STANDALONE_CIRCLE_ARC, COAXIAL_REVOLUTION_RIM):
        lengths = np.array([c.arc_length() for c in curves])
        supported = np.array([_structural(c) for c in curves])
        if not supported.any() or lengths[supported].sum() < 0.65 * lengths.sum():
            return False
        if len(ribbons) == 1:
            sweep = sum(s.circle[-1] - s.circle[-2] for s in q.spans)
            if sweep < math.pi / 2 and q.length < 16:
                return False
            if has_dihedral and angles[0] < 45:
                # An isolated parametric arc fits its own samples exactly.
                # Look for an independent disk face or cylindrical wall.
                rib = ribbons[0]
                if angles[0] < 25 and rib.edge_class != "DIHEDRAL_CREASE":
                    return False
                if q.length < 20 or (rib.dihedral_deg >= 45 and angles[0] >= 30):
                    return True
                n = q.spans[0].circle[3]
                normals = unit(rib.control_normals)
                radial = unit(np.cross(n, curves[0].evaluate(len(normals))[2]))
                axial = abs(normals @ n)
                wall = abs((normals * radial).sum(1))
                return max(axial.min(), wall.min()) >= cos(15)
        return True
    if q.kind == PARALLEL_BEAM_RAIL:
        if (
            len(q.spans) < 2
            or not all(map(_structural, curves))
            or any(s.length < 14 - 1e-8 or s.dev90 > 0.65 for s in q.spans)
        ):
            return False
        if has_dihedral and len(q.spans) >= 3:
            # Avoid accidental triples of unrelated folds with weak,
            # changing normals along the individual fragments.
            return all(
                r.planar_dihedral_deg >= 22 or abs(r.control_normals[0] @ r.control_normals[-1]) >= cos(18)
                for r in ribbons
            )
        if len(q.spans) == 2:
            a, b = q.spans
            sep = norm(np.cross(b.points.mean(0) - a.points.mean(0), a.direction))
            both = all(_crease(source, s) for s in q.spans)
            if not both and sep > 8:
                return False
            if (
                has_dihedral
                and max(angles) < 22
                and all(r.edge_class == "SILHOUETTE_CONTOUR" for r in ribbons)
            ):
                return False
            # Short-separation crease pairs can be two sides of a smooth
            # fold. Require consistent surface normals along each donor.
            if has_dihedral and 1.2 <= sep <= 8 and (both or min(angles) < 25):
                return all(
                    abs(r.control_normals[0] @ r.control_normals[-1]) >= cos(18) or r.dihedral_deg >= 60
                    for r in ribbons
                )
        return True
    if q.kind == OPEN_FRAME and len(q.spans) == 2:
        return all(_crease(source, s) and s.length >= 12 and s.dev90 <= 0.65 for s in q.spans) and (
            not has_dihedral or min(angles) >= 22
        )
    sides = sum(all(_structural(source.curves[i]) for i in s.ids) for s in q.spans)
    return sides >= 0.6 * len(q.spans) and (
        any(_crease(source, s) for s in q.spans) or not has_dihedral or max(angles) >= 40
    )


def arbitrate_and_certify_proposals(proposals, evidence, p_med, source=None):
    reasons = {f: Counter() for f in FAMILIES}
    eligible = []
    for q in proposals:
        if q.family not in FAMILIES[4:] and source is not None and not _physical_prior(q, source):
            reasons[q.family]["weak_physical_prior"] += 1
        else:
            eligible.append(q)
    checks = _certificates(eligible, evidence, p_med, source)
    ranked = []
    for q in eligible:
        legacy = q.family in FAMILIES[4:]
        required = 4 if q.kind == STANDALONE_CIRCLE_ARC and len(q.spans) == 1 else 3
        votes = [checks[id(s), required] for s in q.spans]
        failures = Counter(reason for reason, _ in votes if reason)
        good = [v for reason, v in votes if not reason]
        if (
            q.kind in (PLANAR_FRAME, SOLID_BOX_FACE)
            and len(good) >= 3
            and len(good) == len(votes) - 1
            and set(failures) <= {"insufficient_views", "subset_coverage"}
        ):
            spans = [s for s, (reason, _) in zip(q.spans, votes) if not reason]
            q = Proposal(q.family, OPEN_FRAME, spans, 3)
            if source is not None and not _physical_prior(q, source):
                reasons[q.family]["weak_physical_prior"] += 1
                continue
        elif not good or (not legacy and failures):
            reasons[q.family][failures.most_common(1)[0][0]] += 1
            continue
        # Per unit length coding cost. Free tracks pay for independent
        # controls. Structured tracks pay for residuals and unsupported mass.
        coverage = np.mean(good)
        # A coupled lattice or stack shares its parameters across many
        # independent traces. Cap the corresponding description-length gain.
        saving = min(0.32, 0.04 * math.log2(1 + len(q.claims))) if legacy else 0.0
        # Compare the parameter cost of independent piecewise cubic tracks
        # against a shared model, per supported median-pixel of trace.
        knots = sum(max(4, math.ceil(s.length / 6) + 2) for s in q.spans)
        free = 0.34 + min(0.24, 0.18 * 3 * knots / q.length) + 0.02 * q.order + saving
        structured = 0.12 + sum(s.error * s.length for s in q.spans) / q.length
        risk = 1.0 - coverage
        q.delta = float(q.length * (free - structured - 0.45 * risk))
        if q.delta <= 0:
            reasons[q.family]["energy"] += 1
            continue
        ranked.append(q)
    accepted, claimed = [], set()
    for q in sorted(ranked, key=lambda q: (-q.delta / q.length, -q.order, -q.length)):
        if claimed.intersection(q.claims):
            reasons[q.family]["competing_claim"] += 1
            continue
        claimed.update(q.claims)
        accepted.append(q)
    return accepted, {
        f: {"accepted": sum(q.family == f for q in accepted), "rejected": sum(r.values()), "reasons": dict(r)}
        for f, r in reasons.items()
    }


def _legacy(guides, samples, p):
    """Facades and revolution stacks compete as coupled structures."""
    groups = defaultdict(list)
    if not samples:
        return []
    tree = cKDTree(np.vstack(list(samples.values())))
    donors = np.repeat(list(samples), list(map(len, samples.values())))
    for i, c in guides.curves.items():
        if not is_certified_structural_anchor(c):
            continue
        x = c.evaluate(max(12, int(c.arc_length() / p) + 1))[1] / p
        d, k = tree.query(x)
        ids = set(map(int, donors[k[d <= 2.25]]))
        ids.update(c.metadata.get("ring_seed_ids", ()))
        if subtype(c) == ARCHITECTURAL_APERTURE:
            key = FAMILIES[4], subtype(c), 0
        elif subtype(c) == COAXIAL_REVOLUTION_RIM:
            key = FAMILIES[5], subtype(c), c.metadata["canonical_family_id"]
        else:
            # Standalone traces go through the finite local arc detector.
            continue
        groups[key].append(Span(tuple(sorted(ids)), x, legacy_id=i))
    result = []
    for (family, kind, _), spans in groups.items():
        if family == FAMILIES[5]:
            # A shell prior is displaced from its observed grooves. Check
            # finite azimuthal donors at their own depth, without changing
            # the prior used by the balanced fitter.
            observed = {}
            for span in spans:
                c = guides.curves[span.legacy_id]
                for i in c.metadata.get("ring_seed_ids", ()):
                    if i in samples and i not in observed:
                        x = samples[i]
                        if norm(x[-1] - x[0]) >= 5:
                            if len(x) == 5:
                                x = np.linspace(x[0], x[-1], 13)
                            observed[i] = Span((i,), x, legacy_id=c.curve_id)
            spans.extend(observed.values())
        result.append(Proposal(family, kind, spans, 6))
    return result


def _orthogonal_prior(spans):
    """Polar fit of the local two or three axes with bounded endpoint pull."""
    axes = []
    labels = []
    for s in spans:
        d = s.direction
        k = next((i for i, a in enumerate(axes) if abs(unit(a) @ d) > cos(22)), len(axes))
        if k == len(axes):
            axes.append(d)
        else:
            axes[k] = axes[k] + np.sign(axes[k] @ d) * d
        labels.append(k)
    if len(axes) not in (2, 3):
        return spans
    left, _, right = np.linalg.svd(np.array(axes), full_matrices=False)
    fitted = left @ right
    result = []
    for s, k in zip(spans, labels):
        rel = s.points - s.points.mean(0)
        d = fitted[k]
        shift = (rel @ d)[:, None] * d - rel
        points = s.points + shift * min(1.0, 0.45 / max(1.0e-8, norm(shift[0])))
        result.append(Span(s.ids, points, s.error + np.mean((points - s.points) ** 2)))
    return result


def _emit(guides, accepted, p):
    from .canonical_shape_optimizer import _make_arc_primitive, _make_line_primitive

    cid = max(guides.curves, default=-1) + 1
    kid = max(guides.carriers, default=-1) + 1
    nid = max(guides.nodes, default=-1) + 1
    for q in accepted:
        if q.family in FAMILIES[4:]:
            for span in q.spans:
                guides.curves[span.legacy_id].metadata["delta_energy"] = q.delta
            continue
        fid = cid
        nodes, carriers, members = {}, {}, []
        spans = _orthogonal_prior(q.spans) if q.family == FAMILIES[2] else q.spans
        for span in spans:
            ends = []
            for point in span.points[[0, -1]]:
                # Do not weld near-coincident endpoints across an angular gap.
                tol = 1.0e-7 if span.circle else 0.6
                node = next((i for i, x in nodes.items() if norm(x - point) <= tol), None)
                if node is None:
                    node = nid
                    nid += 1
                    nodes[node] = point
                    guides.nodes[node] = JunctionNode(node, point * p, kind="ENDPOINT")
                ends.append(node)
            if span.circle:
                center, u, v, n, r, lo, hi = span.circle
                if span.ids not in carriers:
                    carriers[span.ids] = kid
                    guides.carriers[kid] = GeometricCarrierSpec(kid, "CIRCLE_3D", center * p, n, r * p)
                    kid += 1
                carrier = carriers[span.ids]
                c = _make_arc_primitive(
                    cid,
                    carrier,
                    *ends,
                    center * p,
                    u,
                    v,
                    n,
                    r * p,
                    lo,
                    hi,
                    p,
                    "SHARP_CREASE",
                    0.8,
                    fid if q.kind == COAXIAL_REVOLUTION_RIM else -1,
                )
                if q.kind == STANDALONE_CIRCLE_ARC:
                    c.role = "CANONICAL_PLANAR_ARC"
            else:
                carrier = kid
                kid += 1
                guides.carriers[carrier] = GeometricCarrierSpec(
                    carrier, "LINE_3D", span.points[0] * p, span.direction
                )
                c = _make_line_primitive(
                    cid,
                    carrier,
                    *ends,
                    *(span.points * p),
                    np.eye(3)[abs(span.direction).argmin()],
                    p,
                    "SHARP_CREASE",
                    0.8,
                    role="CANONICAL_BEAM_RAIL" if q.family == FAMILIES[3] else "CANONICAL_FRAME_EDGE",
                )
            c.canonical_subtype = q.kind
            c.metadata.update(
                canonical_subtype=q.kind,
                canonical_family_id=fid,
                proposal_family=q.family,
                proposal_sources=list(span.ids),
                turning_seed=span.turning_seed,
                delta_energy=q.delta,
            )
            guides.carriers[carrier].member_curve_ids.append(cid)
            guides.curves[cid] = c
            members.append(cid)
            cid += 1
        if q.kind == COAXIAL_REVOLUTION_RIM:
            guides.coaxial_families.append(
                dict(
                    family_id=fid,
                    member_curve_ids=members,
                    axis_origin=(center * p).tolist(),
                    axis_dir=n.tolist(),
                    num_coaxial_rings=len(carriers),
                )
            )
        elif q.family == FAMILIES[2]:
            guides.planar_patches.append(
                dict(plane_id=fid, member_curve_ids=members, canonical_subtype=q.kind)
            )
            for i in members:
                guides.curves[i].metadata["plane_id"] = fid
    guides.rebuild_node_incidence()


def structure_counts(net):
    groups = defaultdict(set)
    types = defaultdict(set)
    for c in net.curves.values():
        if not is_certified_structural_anchor(c):
            continue
        family = c.metadata.get("proposal_family")
        if not family:
            family = FAMILIES[5] if c.role.endswith("_ARC") else FAMILIES[4]
        key = c.metadata.get("canonical_family_id", c.carrier_id)
        if family == FAMILIES[5]:
            key = c.carrier_id
        groups[family].add(key)
        types[subtype(c)].add(key)
    return {k: len(groups[k]) for k in FAMILIES}, {k: len(v) for k, v in types.items()}


def build_generalized_guides(source, guides, evidence, p, validated):
    import copy

    samples = dict(_samples(source, p))
    rails = stable_rails(source, p, samples)
    old = _legacy(guides, samples, p)
    proposals = old + propose_general_planar_circles(source, p, samples)
    proposals += propose_local_frames_and_boxes(source, p, rails, validated)
    proposals += propose_parallel_collinear_beams(source, p, rails)
    accepted, counts = arbitrate_and_certify_proposals(proposals, evidence, p, source)
    keep = {s.legacy_id: [s.legacy_id] for q in accepted for s in q.spans if s.legacy_id is not None}
    anchors = {i for i, c in guides.curves.items() if is_certified_structural_anchor(c)}
    if anchors.difference(keep):
        # Roll back provisional source edits when a legacy claim fails.
        before = guides
        guides = copy.deepcopy(source)
        for i in keep:
            c = before.curves[i]
            guides.curves[i] = c
            for n in (c.start_node_id, c.end_node_id):
                guides.nodes[n] = before.nodes[n]
            guides.carriers[c.carrier_id] = before.carriers[c.carrier_id]
        guides.planar_patches = remap_members(before.planar_patches, keep)
        guides.coaxial_families = remap_members(before.coaxial_families, keep)
    _emit(guides, accepted, p)
    arcs = [q for q in accepted if q.family in FAMILIES[:2]]
    return guides, dict(
        families=counts,
        positive_source_dihedrals=sum(
            1 for c in source.curves.values() if c.ribbon and c.ribbon.planar_dihedral_deg > 0
        ),
        source_curve_count=len(source.curves),
        accepted_turning_chains=sum(any(s.turning_seed for s in q.spans) for q in arcs),
        accepted_arcs_with_lines=sum(
            any(source.curves[i].primitive_type == "LINE_3D" for i in q.claims) for q in arcs
        ),
        validated_rectangles=len(validated),
        stable_rails=len(rails),
        rolled_back_legacy=bool(anchors.difference(keep)),
    )
