"""Whole-loop certificates on a blade atlas and the embedded, posed rim.

An atlas stores material coordinates at the posed centers and a per-row
differential from space to material. The latter pulls support planes back to
space. The independent spatial query always uses the actual polygonal rim.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
from typing import NamedTuple
import numpy as np
import shapely
from scipy.spatial.transform import Rotation

from .schema_and_io import BRepConfig
from .unified_clamping import refresh

Q = 1 / 0.36
ACTIVE = BRepConfig().active_opacity_min


class Contact(NamedTuple):
    rho: np.ndarray
    point: np.ndarray
    segment: np.ndarray


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _mv(a, b):
    return np.einsum("...ij,...j->...i", a, b)


def _T(a):
    return a.swapaxes(-1, -2)


def _ring(poly):
    p = np.asarray(poly, float)
    if p.ndim != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Expected a finite margin polygon")
    return p[:-1] if np.array_equal(p[0], p[-1]) else p


def mahalanobis_clearance(means, covs, margin_poly, *, prune=True):
    """Return exact radii, witness positions and zero-based segment indices.

    A segment AABB gives a Euclidean lower bound. Whitening a seed segment
    gives an upper bound R on the answer. The axis extents R sqrt(S_jj)
    of its ellipsoid are even tighter than R sqrt(lambda_max). Using only
    the target level would lose the exact radius on already certified rows.
    """
    x, s = np.asarray(means, float), np.asarray(covs, float)
    p = _ring(margin_poly)
    if (
        x.shape != (len(x), p.shape[1])
        or p.shape[1] not in (2, 3)
        or s.shape != (len(x), x.shape[1], x.shape[1])
        or not np.isfinite(x).all()
        or not np.isfinite(s).all()
        or not np.allclose(s, _T(s), rtol=1e-10, atol=1e-15)
    ):
        raise ValueError("Expected matching finite means, symmetric covariances and rim")
    return _clear(
        x, np.linalg.inv(np.linalg.cholesky(s)), np.sqrt(s.diagonal(axis1=1, axis2=2)), p, prune
    )


def _clear(x, w, widths, p, prune=True):
    d = np.roll(p, -1, axis=0) - p
    lo, hi = np.minimum(p, p + d), np.maximum(p, p + d)
    rho, point, seg = np.empty(len(x)), np.empty_like(x), np.empty(len(x), int)
    batch = max(1, 131072 // len(p))
    for start in range(0, len(x), batch):
        sl = slice(start, start + batch)
        m, u = x[sl], w[sl]
        rows = np.arange(len(m))

        def solve(i, k):
            a = _mv(u[i], p[k] - m[i])
            b = _mv(u[i], d[k])
            den = _dot(b, b)
            t = np.clip(-_dot(a, b) / np.where(den > 0, den, 1), 0, 1)
            r = a + t[:, None] * b
            return _dot(r, r), t

        if prune:
            ext = widths[sl]
            lower = np.zeros((len(m), len(p)))
            for j in range(p.shape[1]):
                delta = np.maximum(lo[:, j] - m[:, j, None], m[:, j, None] - hi[:, j])
                np.maximum(lower, delta / ext[:, j, None], out=lower)
            seed = lower.argmin(1)
            bound = np.sqrt(solve(rows, seed)[0])
            keep = lower <= bound[:, None] * (1 + 1e-12) + 1e-14
            keep[rows, seed] = True
            i, k = np.nonzero(keep)
        else:
            i, k = np.indices((len(m), len(p))).reshape(2, -1)
        dist, t = solve(i, k)
        costs = np.full((len(m), len(p)), np.inf)
        costs[i, k] = dist
        best = costs.argmin(1)
        rho[sl] = np.sqrt(costs[rows, best])
        seg[sl] = best
        point[sl] = p[best] + t[k == best[i], None] * d[best]
    return Contact(rho, point, seg)


def verify_affine_boundary_invariance(means, covs, margin_poly, F, q=Q):
    """Maximum absolute radius error. F may include a translation column.

    For each t the residual becomes F r(t) and the inverse metric becomes
    F^{-T} S^{-1} F^{-1}. Cancellation preserves the entire quadratic,
    hence its clipped minimizer, minimum over segments and every level q.
    """
    x = np.asarray(means, float)
    f = np.asarray(F, float)
    n = x.shape[1]
    a = f[:n, :n]
    if a.shape != (n, n) or np.linalg.slogdet(a)[0] == 0:
        raise ValueError("Expected a nonsingular affine transform")
    b = f[:n, n] if f.shape[1] > n else 0
    before = mahalanobis_clearance(x, covs, margin_poly).rho
    after = mahalanobis_clearance(
        x @ a.T + b, a @ covs @ a.T, np.asarray(margin_poly) @ a.T + b
    ).rho
    if np.any(((before < q) != (after < q)) & (abs(before - q) > 1e-12)):
        raise ArithmeticError("Affine transform changed the certificate")
    return float(abs(before - after).max(initial=0))


def _project(s, normals, bounds):
    """Exact coordinate ascent on the nonnegative LogDet dual.

    Precision is S0^{-1} + sum lambda_j n_j n_j^T. Allowing negative
    increments down to -lambda_j releases stale cuts. Rank-one inverse
    updates avoid an inverse per coordinate. Check KKT on exit.
    """
    a = s.copy()
    dual = np.zeros(bounds.shape)
    limit = bounds**2
    for sweep in range(256):
        for j, n in enumerate(normals.transpose(1, 0, 2)):
            v = _mv(a, n)
            var = _dot(v, n)
            step = np.maximum(-dual[:, j], 1 / limit[:, j] - 1 / var)
            dual[:, j] += step
            a -= (step / (1 + step * var))[:, None, None] * v[:, :, None] * v[:, None, :]
        if normals.shape[1] == 1:
            break
        residual = _dot(normals @ a, normals) / limit - 1
        err = np.max(np.where(dual > 0, abs(residual), residual), axis=1)
        if np.all(err < 1e-9):
            break
    return (a + _T(a)) * 0.5


def _witness(x, s, rim):
    hit = mahalanobis_clearance(x, s, rim)
    v = x - hit.point
    if np.any(hit.rho == 0):
        raise ValueError("No SPD support at a boundary center")
    n = np.linalg.solve(s, v[..., None])[..., 0]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return hit.rho, n, _dot(n, v)


def _cutting_planes(s, query, q, passes, safety):
    if not (q > 0 and 0 < safety <= 1 and passes > 0):
        raise ValueError("Invalid support level, safety or iteration count")
    out = s.copy()
    idx = np.arange(len(s))
    normals, bounds = [], []
    for _ in range(passes):
        if not len(idx):
            break
        rho, n, dist = query(idx, out[idx])
        bad = rho < q
        if not bad.any():
            idx = idx[:0]
            break
        # At very small squared radii a rank-one downdate would cancel
        # the smallest eigenvalue. Use a conservative homothety there.
        tiny = bad & (rho < 1e-5 * q)
        if tiny.any():
            out[idx[tiny]] *= (0.9995 * rho[tiny, None, None] / q) ** 2
            bad = bad & ~tiny
        idx = idx[bad]
        if not len(idx):
            break
        normals = [v[bad] for v in normals] + [n[bad]]
        bounds = [v[bad] for v in bounds] + [dist[bad] * safety / q]
        out[idx] = _project(s[idx], np.stack(normals, 1), np.stack(bounds, 1))
    if len(idx):
        rho = query(idx, out[idx])[0]
        if np.any(rho < q):
            out[idx] *= np.where(rho < q, 0.9995 * rho / q, 1)[:, None, None] ** 2
    np.linalg.cholesky(out)
    return out


def project_logdet_whole_boundary(means, covs, margin_poly, q=Q, *, max_passes=8, safety=0.9995):
    """Project interior rows onto successive witness half-spaces.

    The convex LogDet subproblem minimizes distortion for the collected
    cuts. At a reflex vertex a separating plane is sufficient, not necessary
    for feasibility. There is no global optimality claim for that disjunction.
    """
    x = np.asarray(means, float)
    if x.shape[1] == 2 and not shapely.contains_xy(shapely.Polygon(margin_poly), *x.T).all():
        raise ValueError("Expected strictly interior centers")
    return _cutting_planes(
        np.asarray(covs, float), lambda i, s: _witness(x[i], s, margin_poly), q, max_passes, safety
    )


def covariance(cloud, ids):
    """Reconstruct from SH3 parameters without inverting rounded cov6."""
    rot = Rotation.from_quat(cloud.quats_wxyz[ids][:, [1, 2, 3, 0]]).as_matrix()
    factor = rot * cloud.scales[ids, None, :]
    return factor @ _T(factor)


def subset(cloud, ids):
    return replace(cloud, **{k: v[ids].copy() for k, v in vars(cloud).items()})


@dataclass
class BladeChart:
    ids: np.ndarray
    xyz: np.ndarray
    uv: np.ndarray
    pullback: np.ndarray
    rim: np.ndarray
    material: np.ndarray
    thickness: float
    sheet_normal: np.ndarray | None = None

    def __post_init__(self):
        if self.sheet_normal is None:
            self.sheet_normal = np.cross(self.pullback[:, 0], self.pullback[:, 1])
        self.polygon = shapely.Polygon(self.material)
        if (
            not self.polygon.is_valid
            or not self.polygon.area
            or not np.isfinite(self.pullback).all()
            or np.any(np.linalg.norm(np.cross(*self.pullback.transpose(1, 0, 2)), axis=1) == 0)
        ):
            raise ValueError("Invalid blade chart. Supply a registered material atlas")
        shapely.prepare(self.polygon)

    def coordinates(self, x, index):
        return self.uv[index] + _mv(self.pullback[index], x - self.xyz[index])


def _station_chart(x, p):
    """Unroll a blade along the chord, fitting transverse axes in local strips."""
    axis = p[np.argmax(np.linalg.norm(p - p[0], axis=1))] - p[0]
    axis /= np.linalg.norm(axis)
    t = (p - p[0]) @ axis
    stations = np.linspace(min(t), max(t), 25)
    step = np.ptp(t) / 10
    lateral = p - p[0] - t[:, None] * axis
    sides = []
    for u in stations:
        w = np.exp(-0.5 * ((t - u) / step) ** 2)
        delta = lateral - np.average(lateral, axis=0, weights=w)
        v = np.linalg.eigh((delta.T * w) @ delta)[1][:, -1]
        if sides and sides[-1] @ v < 0:
            v = -v
        sides.append(v)
    from scipy.interpolate import CubicSpline

    field = CubicSpline(stations, sides, bc_type="natural")

    def chart(y):
        h = (y - p[0]) @ axis
        u = h.clip(min(t), max(t))
        v = field(u)
        dv = field(u, 1) * (u == h)[:, None]
        grad = v + _dot(y - p[0], dv)[:, None] * axis
        return np.column_stack((h, _dot(y - p[0], v))), np.stack(
            (np.broadcast_to(axis, v.shape), grad), 1
        )

    uv, P = chart(x)
    return uv, P, chart(p)[0]


def blade_charts(cloud, graph, bundle, lines, *, rest=None, jacobian=None):
    """Build an atlas for the entire leaf ownership set, including vein rows.

    For registered deformation supply (rest_cloud, rest_lines) and the
    forward Jacobian per PLY row. Without registration try a low-distortion
    simple plane, then moving transverse frames. Never convexify a folded rim.
    """
    a = bundle.anchors
    charts = []
    source, original = rest if rest is not None else (cloud, lines)
    entities = {e.entity_id: e for e in graph.entities}
    for record in lines.leaf_records:
        eid, k = record["entity_id"], record["margin_curve_id"]
        e = entities[eid]
        ids = np.union1d(a.indices[a.entity_id == eid], e.gaussian_indices)
        ids = ids[ids < len(cloud.means)]
        if not len(ids):
            continue
        x = source.means[ids].astype(float)
        p = _ring(original.curves[k].points_3d)
        rim = _ring(lines.curves[k].points_3d)
        axes = np.linalg.qr(e.local_axes.astype(float).T)[0].T[:2]
        material = (p - p[0]) @ axes.T
        poly = shapely.Polygon(material)
        length = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).sum()
        if not poly.is_valid or (rest is None and poly.length < 0.9 * length):
            uv, P, material = _station_chart(x, p)
        else:
            uv = (x - p[0]) @ axes.T
            P = np.broadcast_to(axes, (len(ids), 2, 3))
        sheet = np.cross(P[:, 0], P[:, 1])
        if rest is not None:
            # Sheet planes are covectors. Crossing pulled-back coordinates
            # instead would push the director forward, incorrect under shear.
            inverse = np.linalg.inv(jacobian[ids])
            sheet = _mv(_T(inverse), sheet)
            P = P @ inverse
        charts.append(
            BladeChart(
                ids,
                cloud.means[ids].astype(float),
                uv,
                P,
                rim,
                material,
                0.5 * float(np.median(source.scales[ids])),
                sheet,
            )
        )
    return charts


def _factor(cloud, ids):
    rot = Rotation.from_quat(cloud.quats_wxyz[ids][:, [1, 2, 3, 0]]).as_matrix()
    return rot * cloud.scales[ids, None, :]


def _store(cloud, ids, factor):
    if len(ids):
        u, s, _ = np.linalg.svd(factor)
        u[:, :, 2] *= np.sign(np.linalg.det(u))[:, None]
        cloud.scales[ids] = s
        cloud.quats_wxyz[ids] = Rotation.from_matrix(u).as_quat()[:, [3, 0, 1, 2]]
        refresh(cloud, ids)


def _frame(chart, x, index):
    uv = chart.coordinates(x, index)
    P = chart.pullback[index]
    normal = chart.sheet_normal[index].copy()
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    # Extend the v07 sheet thickness model to all leaf rows.
    distance = shapely.distance(shapely.points(uv), chart.polygon.exterior)
    return uv, P, normal, np.maximum(chart.thickness, 0.7 * distance)


def _contacts(chart, x, uv, P, f):
    # QR avoids squaring the condition number of nearly flat splats.
    g = P @ f
    w = np.linalg.inv(_T(np.linalg.qr(_T(g), mode="r")))
    planar = _clear(uv, w, np.linalg.norm(g, axis=2), chart.material)
    inv = np.linalg.inv(f)
    spatial = _clear(x, inv, np.linalg.norm(f, axis=2), chart.rim)
    return planar, spatial, w, inv


def _repair(chart, x, index, f, q, isotropic):
    """Work in the original factor's coordinates, so the prior is identity."""
    uv, P, normal, cap = _frame(chart, x, index)

    def query(i, s):
        L = np.linalg.cholesky(s)
        a, b, w, inv = _contacts(chart, x[i], uv[i], P[i], f[i] @ L)
        n = _mv(_T(P[i]), _mv(_T(w), _mv(w, uv[i] - a.point)))
        d = _dot(_mv(w, uv[i] - a.point), _mv(w, uv[i] - a.point))
        spatial = b.rho < a.rho
        delta = x[i] - b.point
        m = _mv(_T(inv), _mv(inv, delta))
        n[spatial] = m[spatial]
        d[spatial] = _dot(m, delta)[spatial]
        wall = q * cap[i] / np.linalg.norm(_mv(_T(f[i] @ L), normal[i]), axis=1)
        use = wall < np.minimum(a.rho, b.rho)
        n[use] = normal[i][use]
        d[use] = q * cap[i][use]
        v = _mv(_T(f[i]), n)
        scale = np.linalg.norm(v, axis=1)
        if np.any(d <= 0):
            raise ValueError("Center has no positive clearance")
        return np.minimum(wall, np.minimum(a.rho, b.rho)), v / scale[:, None], d / scale

    eye = np.broadcast_to(np.eye(3), (len(x), 3, 3))
    if isotropic:
        rho = query(np.arange(len(x)), eye)[0]
        return f * np.where(rho < q, 0.9995 * rho / q, 1)[:, None, None]
    s = _cutting_planes(eye, query, q, 8, 0.9995)
    return f @ np.linalg.cholesky(s)


def _area(g):
    return np.linalg.norm(np.cross(g[:, 0], g[:, 1]), axis=1)


def _children(chart, x, index, f, repaired, opacity, q, budget):
    uv, P, _, _ = _frame(chart, x, index)
    g = P @ f
    area = _area(g)
    eligible = (_area(P @ repaired) < 0.55 * area) & (opacity >= 0.45)
    j = np.flatnonzero(eligible)
    j = j[np.argsort(-(opacity * area)[j])]
    if not len(j) or budget == 0:
        return None
    # Move along the conjugate of the most restrictive margin normal.
    h = g[j]
    w = np.linalg.inv(_T(np.linalg.qr(_T(h), mode="r")))
    hit = _clear(uv[j], w, np.linalg.norm(h, axis=2), chart.material)
    v = _mv(_T(w @ h), _mv(w, uv[j] - hit.point))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    axis = _mv(f[j], v)
    pair = (
        (x[j, None] + np.array([0.12, 1.12])[None, :, None] * axis[:, None])
        .astype("f")
        .astype(float)
    )
    xy = chart.coordinates(pair.reshape(-1, 3), np.repeat(index[j], 2))
    ok = shapely.contains_xy(chart.polygon, *xy.T).reshape(-1, 2).all(1)
    ok &= hit.rho < q
    k = np.flatnonzero(ok)[:budget]
    if not len(k):
        return None
    # A .6 longitudinal scale and 1/1.2 peak preserve integrated opacity
    # of the two proposed kernels before enforcing the new constraints.
    child = f[j[k]] - 0.4 * axis[k, :, None] * v[k, None, :]
    y = pair[k].reshape(-1, 3)
    both = _repair(chart, y, np.repeat(index[j[k]], 2), np.repeat(child, 2, axis=0), q, False)
    return j[k], y, both


def repair_blades(cloud, charts, q=Q, *, isotropic=False, split=False, budget=0.15, pinned=()):
    """Return repaired cloud, child bindings and parent IDs. Never split pinned welds."""
    if not 0 <= budget <= 0.15:
        raise ValueError("Split budget must be between zero and 15 percent")
    out = subset(cloud, slice(None))
    atlas, children, parents = [], [], []
    count = len(cloud.means)
    for chart in charts:
        ids = chart.ids
        index = np.flatnonzero(cloud.opacities[ids] >= ACTIVE)
        rows = ids[index]
        inside = shapely.contains_xy(chart.polygon, *chart.coordinates(cloud.means[rows], index).T)
        inside &= (
            shapely.distance(
                shapely.points(chart.coordinates(cloud.means[rows], index)), chart.polygon.exterior
            )
            > 1e-12 * chart.polygon.length
        )
        out.opacities[rows[~inside]] = 1e-12
        index, rows = index[inside], rows[inside]
        if len(rows):
            x = cloud.means[rows].astype(float)
            f = _factor(cloud, rows)
            r = _repair(chart, x, index, f, q, isotropic)
            changed = np.any(r != f, axis=(1, 2))
            _store(out, rows[changed], r[changed])
            pair = split and _children(
                chart,
                x,
                index,
                f,
                r,
                np.where(np.isin(rows, pinned), 0, cloud.opacities[rows]),
                q,
                int(budget * len(rows)),
            )
            if pair:
                j, y, both = pair
                selected = rows[j]
                parts = subset(cloud, np.repeat(selected, 2))
                parts.means[:] = y
                parts.opacities /= 1.2
                _store(parts, np.arange(len(y)), both)
                for key, data in vars(parts).items():
                    getattr(out, key)[selected] = data[::2]
                children.append(subset(parts, slice(1, None, 2)))
                parents.extend(selected)
                ref = np.r_[np.arange(len(ids)), index[j]]
                chart = replace(
                    chart,
                    ids=np.r_[ids, count + np.arange(len(j))],
                    xyz=chart.xyz[ref],
                    uv=chart.uv[ref],
                    pullback=chart.pullback[ref],
                    sheet_normal=chart.sheet_normal[ref],
                )
                count += len(j)
        atlas.append(chart)
    if children:
        out = replace(
            out,
            **{
                k: np.concatenate([v] + [getattr(c, k) for c in children])
                for k, v in vars(out).items()
            },
        )
    return out, atlas, np.r_[np.arange(len(cloud.means)), np.array(parents, int)]


def recertify_deformed_leaf_boundaries(
    cloud,
    graph,
    bundle,
    lines,
    q=Q,
    *,
    rest=None,
    jacobian=None,
    split=False,
    return_bindings=False,
    ply_path=None,
):
    """Re-certify a posed cloud. Request bindings for auditing split children."""
    atlas = blade_charts(cloud, graph, bundle, lines, rest=rest, jacobian=jacobian)
    result = repair_blades(cloud, atlas, q, split=split)
    if ply_path is not None:
        c, charts, parents = result
        loaded, _, _, _ = reload_certificate(
            ply_path, c, charts, getattr(bundle, "stem_anchors", None), q
        )
        result = loaded, charts, parents
    return result if return_bindings else result[0]


def measure_blade(cloud, chart):
    index = np.flatnonzero(cloud.opacities[chart.ids] >= ACTIVE)
    ids = chart.ids[index]
    x = cloud.means[ids].astype(float)
    uv, P, n, cap = _frame(chart, x, index)
    f = _factor(cloud, ids)
    a, b, _, _ = _contacts(chart, x, uv, P, f)
    inside = shapely.contains_xy(chart.polygon, *uv.T)
    sheet = np.linalg.norm(_mv(_T(f), n), axis=1) / cap
    return ids, inside, a.rho, b.rho, sheet


def _rate(total, covered, failed):
    return dict(
        total=int(total),
        covered=int(covered),
        violations=int(failed),
        coverage_pct=100 * int(covered) / total if total else None,
        violation_pct=100 * int(failed) / int(covered) if covered else None,
    )


def audit_boundaries(cloud, charts, stem=None, q=Q, *, return_failures=False):
    """Measure all active owners. Rates use covered rows as denominator."""
    records = [measure_blade(cloud, c) for c in charts]
    ids, inside, a, b, sheet = (np.concatenate(col) for col in zip(*records))
    if len(np.unique(ids)) != len(ids) or not np.isfinite([a, b, sheet]).all():
        raise ValueError("Ambiguous leaf ownership or invalid measurement")
    report = dict(
        exterior_centers=int(sum(~inside)),
        valid_chart_coverage_pct=_rate(len(ids), len(ids), 0)["coverage_pct"],
    )
    for key, mask in (("all_active", np.ones(len(ids), bool)), ("interior_only", inside)):
        n = int(mask.sum())

        def rate(bad):
            return _rate(n, n, np.count_nonzero(mask & bad))

        report[key] = dict(
            whole_margin_2d=rate(a < q),
            whole_margin_3d=rate(b < q),
            sheet_thinness=rate(sheet > 1),
            punctures={str(t): rate(np.minimum(a, b) < t) for t in (q, 2.0, 1.5)},
        )
    if stem is not None:
        active = cloud.opacities[stem.ids] >= ACTIVE
        positive = active & (stem.clearance > 0)
        f = _factor(cloud, stem.ids[positive])
        width = np.linalg.norm(_mv(_T(f), stem.normal[positive]), axis=1)
        report["stem_tube_positive_clearance"] = _rate(
            int(active.sum()), positive.sum(), (width > 0.42 * stem.clearance[positive]).sum()
        )
        report["stem_nonpositive_clearance_count"] = int((active & ~positive).sum())
    if return_failures:
        ratio = np.minimum(np.minimum(a, b) / q, 1 / sheet)
        return report, ids[ratio < 1], ratio[ratio < 1]
    return report


def reload_certificate(path, cloud, charts, stem=None, q=Q, *, repair=True):
    """Stock SH3 serialization is part of the certificate, including retries.

    Return the actual reloaded parameters, audit, number of row corrections
    and audit time. Re-check unchanged contacts too, since an input exactly
    on a bound can round outward. Never return a failed repair as certified.
    """
    from time import perf_counter
    from .schema_and_io import load_gaussian_ply, save_gaussian_ply

    elapsed = corrected = 0
    for attempt in range(4):
        save_gaussian_ply(path, cloud)
        loaded = load_gaussian_ply(path)
        start = perf_counter()
        stats, ids, ratios = audit_boundaries(loaded, charts, stem, q, return_failures=True)
        elapsed += perf_counter() - start
        if not repair or (not len(ids) and not stats["exterior_centers"]):
            return loaded, stats, corrected, elapsed
        if stats["exterior_centers"] or not np.all(ratios > 0):
            raise ValueError("Reloaded center lacks interior clearance")
        corrected += len(ids)
        if not attempt:
            cloud = replace(cloud, scales=cloud.scales.copy())
        cloud.scales[ids] *= 0.997 * ratios[:, None]
    raise ArithmeticError("Reload failed whole-boundary certification")


@dataclass
class CertificateState:
    charts: list
    stem: object = None
    path: object = None
    q: float = Q
    mask_weight: float = 0.0


def refine_certified_cloud_gpu(
    cloud, cert_state, train_views, *, steps=100, lr_sh=0.008, lr_opacity=0.04, lr_scale=0.004
):
    """Fit appearance inside the fixed V4 envelope. Return reload and diagnostics.

    Scale multipliers lie in (0,1] on each principal axis, hence every
    directional variance is bounded by the certified input variance.
    Freeze inactive support, including the PLY finite-logit zero sentinel.
    """
    from .schema_and_io import require_camera_split, ROOT

    require_camera_split(train_views, "train")
    from tempfile import TemporaryDirectory
    from pathlib import Path
    import torch
    from .scene_loader import rasterizer_for_view
    from .unified_clamping import image_ssim

    schedule = np.array([lr_sh, lr_opacity, lr_scale, cert_state.mask_weight])
    if steps < 1 or not np.isfinite(schedule).all() or schedule.min() < 0:
        raise ValueError("Invalid training schedule")

    def gpu(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device="cuda")

    views = [
        (rasterizer_for_view(v), gpu(v.rgb).permute(2, 0, 1), gpu(v.alpha)) for v in train_views
    ]
    xyz, scales, rot, sh, opacity = map(
        gpu, (cloud.means, cloud.scales, cloud.quats_wxyz, cloud.shs, cloud.opacities)
    )
    screen = torch.zeros_like(xyz)
    dc, rest, alpha, size = map(
        torch.nn.Parameter,
        (sh[:, :1].contiguous(), sh[:, 1:].contiguous(), opacity.clone(), torch.ones_like(scales)),
    )
    active = opacity >= ACTIVE
    frozen = ~active
    rates = [lr_sh, lr_sh * 0.15, lr_opacity, lr_scale]
    opt = torch.optim.Adam(
        [dict(params=[p], lr=lr) for p, lr in zip((dc, rest, alpha, size), rates)], eps=1e-10
    )

    def loss(i):
        render, target, mask = views[i]
        result = render(
            means3D=xyz,
            means2D=screen,
            shs=torch.cat((dc, rest), 1),
            opacities=alpha[:, None],
            scales=scales * size,
            rotations=rot,
        )
        rgb = result[0].clamp(0, 1)
        err = rgb - target
        silhouette = result[4][0]
        mask_loss = ((mask < 0.05) * silhouette + (mask > 0.95) * (1 - silhouette)).mean()
        return (
            cert_state.mask_weight * mask_loss
            + err.abs().mean() * 0.6
            + 2 * err.square().mean()
            + 0.16 * (1 - image_ssim(rgb, target))
            + 0.55 * (result[4][0] - mask).abs().mean()
        )

    rng = np.random.default_rng(1729)
    with torch.no_grad():
        initial = np.mean([loss(i).item() for i in range(len(views))])
    for step in range(steps):
        if step % len(views) == 0:
            order = rng.permutation(len(views))
        for group, rate in zip(opt.param_groups, rates):
            group["lr"] = rate * (0.1 + 0.9 * np.cos(0.5 * np.pi * step / steps) ** 2)
        opt.zero_grad(set_to_none=True)
        error = loss(order[step % len(views)])
        error.backward()
        for param in (alpha, size, dc, rest):
            param.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        opt.step()
        with torch.no_grad():
            alpha.clamp_(1e-12, 1 - 1e-7)
            alpha[frozen] = opacity[frozen]
            size.clamp_(0.5, 1)
            size[frozen] = 1
            dc[frozen] = sh[frozen, :1]
            rest[frozen] = sh[frozen, 1:]
    with torch.no_grad():
        final = np.mean([loss(i).item() for i in range(len(views))])
        if not np.isfinite(final):
            raise ArithmeticError("Nonfinite training objective")
        out = replace(
            cloud,
            shs=torch.cat((dc, rest), 1).cpu().numpy(),
            opacities=alpha.cpu().numpy(),
            scales=(scales * size).cpu().numpy(),
        )
    with TemporaryDirectory(dir=ROOT) as temp:
        out.opacities = np.clip(out.opacities, 1e-12, 1 - 1e-7)
        loaded, stats, fixes, _ = reload_certificate(
            cert_state.path or Path(temp) / "cloud.ply",
            out,
            cert_state.charts,
            cert_state.stem,
            cert_state.q,
        )
    if stats.get("stem_tube_positive_clearance", {}).get("violations", 0):
        raise ArithmeticError("Reload failed stem certification")
    loaded.opacities[cloud.opacities <= 1.01e-12] = 0
    return loaded, dict(initial=initial, final=final, steps=steps, audit=stats, corrections=fixes)
