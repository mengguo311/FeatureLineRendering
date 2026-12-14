"""Optional local straight or circular references inferred from an observed path."""

from __future__ import annotations

import numpy as np


def _smooth_track(points, distance):
    """Remove sample jitter with a local linear fit in scene-pixel arc length."""
    length = distance[-1]
    count = int(np.clip(np.ceil(length/.45) + 1, 11, 193))
    grid = np.linspace(0., length, count)
    raw = np.column_stack([np.interp(grid, distance, axis) for axis in points.T])
    offset = (grid[None, :] - grid[:, None])/max(.85, .9*grid[1])
    weights = np.exp(-.5*offset**2)
    s0, s1, s2 = (np.sum(weights*offset**power, axis=1, keepdims=True) for power in range(3))
    local_linear = weights*(s2 - offset*s1)/(s0*s2 - s1**2)
    smooth = local_linear@raw
    noise = float(np.quantile(np.linalg.norm(raw - smooth, axis=1), .80))
    return grid, smooth, noise


def _circle(coordinates):
    """Fit a circle using a small robust geometric refinement of the algebraic seed."""
    xy = coordinates
    params, _, rank, _ = np.linalg.lstsq(
        np.c_[2.*xy, np.ones(len(xy))], np.sum(xy**2, axis=1), rcond=None)
    if rank < 3:
        return None
    center = params[:2]
    radius_sq = float(params[2] + center@center)
    if radius_sq <= 0.:
        return None
    radius = np.sqrt(radius_sq)
    for _ in range(4):
        vectors = xy - center
        lengths = np.linalg.norm(vectors, axis=1)
        errors = lengths - radius
        weight = (1. + (errors/.32)**2)**-.25
        jacobian = np.c_[vectors/np.maximum(lengths[:, None], 1.e-10), np.ones(len(xy))]
        correction = np.linalg.lstsq(jacobian*weight[:, None], errors*weight, rcond=None)[0]
        center = center + correction[:2]
        radius += correction[2]
        if radius <= 0. or not np.isfinite(radius):
            return None
    return center, radius


def _has_corner_or_reverse(path, reference):
    """Check the tangent field at a physical scale larger than the sample pitch."""
    # Resample only for the directional test. Continuous observations with a
    # sharp turn should not receive a single straight or circular reference.
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if s[-1] <= 1.e-8:
        return True
    grid = np.linspace(0., s[-1], 13)
    paths = [np.column_stack([np.interp(grid, s, axis) for axis in obj.T]) for obj in (path, reference)]
    vectors = [np.diff(p, axis=0) for p in paths]
    tangent, ideal = [v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.e-10) for v in vectors]
    if np.quantile(np.sum(tangent*ideal, axis=1), .12) < np.cos(np.deg2rad(25.)):
        return True
    bends = np.arccos(np.clip(np.sum(tangent[:-1]*tangent[1:], axis=1), -1., 1.))
    if np.max(bends) > np.deg2rad(24.) and np.max(bends) > .55*np.sum(bends):
        return True
    return False


def _arc_reference(frame, center, sweep, radius, progress):
    angles = sweep[0] + (sweep[1] - sweep[0])*progress
    offsets = radius*np.column_stack((np.cos(angles), np.sin(angles)))
    return (center + offsets)@frame


def _estimate_arc(relative, axes, scene_progress, noise, line_error):
    frame = axes[:2]
    coordinates = relative@frame.T
    result = _circle(coordinates)
    if result is None:
        return None
    center, radius = result
    if radius < 1.5:
        return None

    vectors = coordinates - center
    angle = np.unwrap(np.arctan2(vectors[:, 1], vectors[:, 0]))
    sweep = angle[-1] - angle[0]
    if not (.015 <= abs(sweep) < 2.*np.pi - .06):
        return None
    backtrack = np.maximum(-np.sign(sweep)*np.diff(angle), 0.)
    if radius*np.sum(backtrack) > max(.30, .03*abs(sweep)*radius):
        return None
    sagitta = radius*2.*np.sin(.25*sweep)**2
    if sagitta < max(.26, 1.35*noise):
        return None

    radial = np.linalg.norm(vectors, axis=1) - radius
    planar = relative@axes[2]
    error = float(np.quantile(np.hypot(radial, planar), .85))
    if error > min(.65, .28 + .12*sagitta, .67*line_error):
        return None

    bounds = angle[[0, -1]]
    proxy = _arc_reference(frame, center, bounds, radius, scene_progress)
    if np.quantile(np.linalg.norm(relative - proxy, axis=1), .90) > .85 or _has_corner_or_reverse(relative, proxy):
        return None
    return frame, center, bounds, radius


def estimate_track_reference(points: np.ndarray, scale: float, *, observation_only=False) -> tuple[str, np.ndarray] | None:
    """Estimate an optional primitive family and finite guiding samples.

    Points must follow one observed path in order. The output is registered
    to that path's denoised cumulative arc length, including nonuniform input
    sampling. Scale is scene units per pixel. An abrupt unsampled jump,
    corner, reversal, or poor geometric fit yields no reference.
    """
    path = np.asarray(points, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 3:
        raise ValueError("Expected an ordered (N, 3) world path.")
    if not np.isfinite(scale) or scale <= 0. or not np.isfinite(path).all():
        raise ValueError("Expected finite world points and a positive scene scale.")
    if len(path) < 5:
        return None
    origin = path[0]
    normalized = (path - origin)/scale
    steps = np.linalg.norm(np.diff(normalized, axis=0), axis=1)
    distance = np.r_[0., np.cumsum(steps)]
    keep = np.r_[True, steps > 1.e-7]
    if distance[-1] < 3.8 or np.count_nonzero(keep) < 5 or np.max(steps) > max(4., 3.8*np.median(steps[keep[1:]])):
        return None

    if observation_only:
        # Robust local linear regression in observed arc length, with no family selection.
        x = normalized[keep]
        d = distance[keep]
        h = max(1.1, 1.35 * np.median(np.diff(d)))
        delta = (d[None, :] - d[:, None]) / h
        kernel = np.exp(-.5 * delta**2)
        weight = kernel
        for _ in range(2):
            a, b, c = [(weight * delta**k).sum(1, keepdims=True) for k in range(3)]
            fit = (weight * (c - delta*b)) @ x / np.maximum(a*c - b*b, 1e-12)
            residual = np.linalg.norm(fit - x, axis=1)
            weight = kernel / (1 + (residual / max(.12, 2*np.median(residual)))**2)
        shift = fit - x
        shift *= np.minimum(1., .45 / np.maximum(np.linalg.norm(shift, axis=1), 1e-8))[:, None]
        shift[[0, -1]] = 0
        return "LOCAL", path + scale * shift[np.cumsum(keep)-1]

    grid, smooth, noise = _smooth_track(normalized[keep], distance[keep])
    arc_length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(smooth, axis=0), axis=1))]
    if arc_length[-1] < 3.6:
        return None
    measured_progress = arc_length/arc_length[-1]
    progress = np.interp(distance, grid, measured_progress)

    mean = smooth.mean(axis=0)
    relative = smooth - mean
    _, _, axes = np.linalg.svd(relative, full_matrices=False)
    along = relative@axes[0]
    projected = along[:, None]*axes[0]
    line_error = float(np.quantile(np.linalg.norm(relative - projected, axis=1), .85))

    if line_error >= max(.12, .70*noise):
        circle = _estimate_arc(relative, axes, measured_progress, noise, line_error)
        if circle is not None:
            return "ARC_3D", origin + scale*(mean + _arc_reference(*circle, progress))

    chord = projected[-1] - projected[0]
    if line_error > min(.46, .22 + .65*noise) or np.linalg.norm(chord) < .85*arc_length[-1]:
        return None
    proxy = projected[0] + measured_progress[:, None]*chord
    if _has_corner_or_reverse(relative, proxy):
        return None
    return "LINE_3D", origin + scale*(mean + projected[0] + progress[:, None]*chord)
