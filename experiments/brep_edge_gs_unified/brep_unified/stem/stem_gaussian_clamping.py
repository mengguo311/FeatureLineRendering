"""Object-space bark binding and rank-one radial covariance updates."""

from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit
from .geometry import limbs, normalize
from .vanilla_sh3 import xyz, cols


def source_space(g, p):
    return p @ g["source_to_canonical_rotation"] / g["normalization_scale"] + g["source_origin"]


def matrix(rows):
    return Rotation.from_quat(np.roll(cols(rows, "rot", 4), -1, axis=1)).as_matrix()


def covariance(rows):
    r = matrix(rows)
    return (r * np.exp(2 * cols(rows, "scale", 3).astype(float))[:, None, :]) @ r.transpose(0, 2, 1)


def radial_sigma(rows, n):
    local = np.einsum("nij,ni->nj", matrix(rows), n)
    return np.linalg.norm(local * np.exp(cols(rows, "scale", 3).astype(float)), axis=1)


def set_columns(rows, key, ids, values):
    for i, column in enumerate(values.T):
        rows[f"{key}_{i}"][ids] = column


def encode(rows, ids, cov):
    if not len(ids):
        return
    vals, axes = np.linalg.eigh(cov)
    axes[:, :, 0] *= np.sign(np.linalg.det(axes))[:, None]
    set_columns(rows, "scale", ids, 0.5 * np.log(np.maximum(vals, 1e-36)))
    set_columns(rows, "rot", ids, np.roll(Rotation.from_matrix(axes).as_quat(), 1, axis=1))


def congruence(cov, n, gamma):
    m = np.eye(3) + (gamma - 1)[:, None, None] * n[:, :, None] * n[:, None, :]
    return m @ cov @ m


@dataclass
class StemKernelAnchors:
    ids: np.ndarray
    edge_id: np.ndarray
    s_t: np.ndarray
    theta_bishop: np.ndarray
    rho_norm: np.ndarray
    radius: np.ndarray
    clearance: np.ndarray
    normal: np.ndarray
    sigma: np.ndarray
    source_edge_id: np.ndarray
    chart_ends: np.ndarray
    chart_radii: np.ndarray
    chart_basis: np.ndarray
    chart_side: np.ndarray
    cap_overhang: np.ndarray
    roundtrip_error: float = 0.0

    def reconstruct(self):
        """Decode using only (chart, station, azimuth, normalized radius)."""
        edges = self.chart_ends[self.edge_id]
        rr = self.chart_radii[self.edge_id]
        t = self.s_t
        radius = (1 - t) * rr[:, 0] + t * rr[:, 1]
        center = edges[:, 0] + t[:, None] * (edges[:, 1] - edges[:, 0])
        outward = self.chart_basis[self.edge_id] * np.cos(self.theta_bishop[:, None]) + self.chart_side[
            self.edge_id
        ] * np.sin(self.theta_bishop[:, None])
        return center + (radius * self.rho_norm)[:, None] * outward


def cylindrical_frames(g, nodes, axis):
    def cross(a,b):
        return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])

    basis = np.empty_like(axis)
    for ns, es in limbs(g):
        tang = normalize(np.diff(nodes[ns], axis=0))
        u = normalize(cross(tang[0], np.eye(3)[abs(tang[0]).argmin()]))
        for j, e in enumerate(es):
            if j:
                v = cross(tang[j - 1], tang[j])
                u = normalize(
                    u
                    + cross(v, u)
                    + cross(v, cross(v, u)) / max(1 + tang[j - 1] @ tang[j], 1e-12)
                )
            basis[e] = normalize(u - axis[e] * (u @ axis[e]))
    side = np.cross(axis, basis)
    return basis, side


def build_anchors(rows, g, protected=None, *, candidate_cache=None):
    x = xyz(rows).astype(float)
    if "source_means_sha256" in g and sha256(x.astype("<f4").tobytes()).hexdigest() != str(
        g["source_means_sha256"]
    ):
        raise ValueError("PLY row identity mismatch")
    nodes = source_space(g, g["node_xyz"])
    ends = g["edge_nodes"]
    a, b = nodes[ends].transpose(1, 0, 2)
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    axis = normalize(delta)
    radius = g["edge_radius"] / g["normalization_scale"]
    basis, side = cylindrical_frames(g, nodes, axis)
    owner = np.full(len(x), -1)
    best = np.full(len(x), np.inf)
    seed = g["surface_ids"]
    owner[seed] = g["surface_edge"]
    best[seed] = -1
    # A binding inherited from an earlier fit can project beyond its segment.
    # Prefer a valid sidewall chart on the same local limb before using an end cap.
    original = owner[seed]
    along = np.einsum("ij,ij->i", x[seed] - a[original], axis[original])
    outside = (along < 0) | (along > length[original])
    paths = g.get("edge_path_id", np.arange(len(ends)))
    for edge in np.unique(original[outside]):
        selected = seed[outside & (original == edge)]
        candidates = candidate_cache.get(edge) if candidate_cache is not None else None
        if candidates is None:
            same = np.flatnonzero(paths == paths[edge])
            incident = np.flatnonzero(np.isin(ends, ends[edge]).any(axis=1))
            candidates = np.union1d(same, incident)
            if candidate_cache is not None:
                candidate_cache[edge] = candidates
        offset = x[selected, None, :] - a[candidates]
        proj = np.einsum("nej,ej->ne", offset, axis[candidates])
        radial = np.linalg.norm(offset - proj[:, :, None] * axis[candidates], axis=2)
        valid = (proj >= 0) & (proj <= length[candidates]) & (radial <= 2.2 * radius[candidates].max(1))
        distances = np.where(valid, radial, np.inf)
        best_edge = distances.argmin(1)
        ok = valid.any(1)
        owner[selected[ok]] = candidates[best_edge[ok]]
    eligible = expit(rows["opacity"]) > 0.015
    if protected is not None:
        eligible &= ~protected
    if eligible.any():
        tree = cKDTree(x)
        scales = np.exp(cols(rows, "scale", 3))
        order = np.argsort(scales, axis=1)
        axes = matrix(rows)
        small = axes[np.arange(len(x)), :, order[:, 0]]
        major = axes[np.arange(len(x)), :, order[:, 2]]
    for e in (np.flatnonzero(g["edge_group"] == 1) if eligible.any() else ()):
        ix = np.asarray(
            tree.query_ball_point((a[e] + b[e]) * 0.5, length[e] * 0.5 + 1.25 * max(radius[e])), int
        )
        ix = ix[eligible[ix]]
        v = x[ix] - a[e]
        along = v @ axis[e]
        t = along / length[e]
        off = v - along[:, None] * axis[e]
        dist = np.linalg.norm(off, axis=1)
        r = radius[e, 0] + t * np.diff(radius[e])[0]
        axial = abs(major[ix] @ axis[e])
        radial = abs((normalize(off) * small[ix]).sum(1))
        spread = np.sort(scales[ix], axis=1)
        width = np.hypot(spread[:, 1], spread[:, 2] * np.sqrt(np.maximum(0, 1 - axial**2)))
        ok = (
            (t >= 0)
            & (t <= 1)
            & (dist <= 1.25 * r)
            & (width < 1.35 * r)
            & (
                (radial > 0.65)
                | ((axial > 0.85) & (spread[:, 2] > 2 * spread[:, 1]))
                | ((dist < 0.5 * r) & (spread[:, 0] > 0.5 * spread[:, 1]))
            )
        )
        score = dist / np.maximum(r, 1e-20)
        ok &= score < best[ix]
        owner[ix[ok]] = e
        best[ix[ok]] = score[ok]
    ids = np.flatnonzero(owner >= 0)
    e = owner[ids]
    offset = x[ids] - a[e]
    along = (offset * axis[e]).sum(1)
    t = (along / length[e]).clip(0, 1)
    residual = along - t * length[e]
    perp = offset - along[:, None] * axis[e]
    theta = np.arctan2((perp * side[e]).sum(1), (perp * basis[e]).sum(1))
    n = -(basis[e] * np.cos(theta[:, None]) + side[e] * np.sin(theta[:, None]))
    r = radius[e, 0] * (1 - t) + radius[e, 1] * t
    dist = np.linalg.norm(perp, axis=1)
    # A finite open cylinder has no sidewall coordinates for a point
    # beyond its end plane. Keep the published centerline and all bound
    # centers intact. Add at most one collinear coordinate chart per cap,
    # shared by all rows at that cap and pinned to its original edge owner.
    chart = e.copy()
    endpoints = list(nodes[ends])
    chart_radii = list(radius)
    chart_basis = list(basis)
    chart_side = list(side)
    for sign in (-1, 1):
        cap = sign * residual > 1e-12
        for edge in np.unique(e[cap]):
            mask = cap & (e == edge)
            end = int(sign > 0)
            tip = nodes[ends[edge, end]]
            span = np.max(sign * residual[mask])
            extension = tip + sign * span * axis[edge]
            endpoints.append([tip, extension] if end else [extension, tip])
            chart_radii.append(np.repeat(radius[edge, end], 2))
            chart_basis.append(basis[edge])
            chart_side.append(side[edge])
            chart[mask] = len(endpoints) - 1
            t[mask] = residual[mask] / span + (1 - end)
    result = StemKernelAnchors(
        ids,
        chart,
        t,
        theta,
        dist / r,
        r,
        r - dist,
        n,
        radial_sigma(rows[ids], n),
        e,
        np.asarray(endpoints),
        np.asarray(chart_radii),
        np.asarray(chart_basis),
        np.asarray(chart_side),
        residual,
    )
    result.roundtrip_error = float(np.linalg.norm(x[ids] - result.reconstruct(), axis=1).max(initial=0))
    if result.roundtrip_error >= 1e-5 or np.any((t < 0) | (t > 1)):
        raise ArithmeticError("Cylindrical reconstruction failed")
    return result


def clamp(rows, anchors, kappa=0.48):
    out = rows.copy()
    a = anchors
    band = (a.clearance > 0) & (a.sigma > kappa * a.clearance)
    ids = a.ids[band]
    encode(
        out,
        ids,
        congruence(covariance(rows[ids]), a.normal[band], kappa * a.clearance[band] / a.sigma[band]),
    )
    if len(ids):
        sigma = radial_sigma(out[ids], a.normal[band])
        tol = kappa * a.clearance[band]
        fix = sigma > tol
        if fix.any():
            encode(
                out,
                ids[fix],
                congruence(
                    covariance(out[ids[fix]]), a.normal[band][fix], 0.99999 * tol[fix] / sigma[fix]
                ),
            )
    op = expit(rows["opacity"][a.ids])
    halo = (a.clearance <= 0) & (a.clearance > -1.2 * a.radius) & (op < 0.45)
    other = np.ones(len(rows), bool)
    other[a.ids] = False
    if other.any():
        distance = cKDTree(xyz(rows)[other]).query(xyz(rows)[a.ids[halo]])[0]
        halo[halo] = distance > 0.35 * a.radius[halo]
    out["opacity"][a.ids[halo]] = logit(0.30 * op[halo])
    return out, band, halo
