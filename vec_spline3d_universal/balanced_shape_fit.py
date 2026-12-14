"""Fit a finite, observation-constrained low-dimensional Stage 6 curve."""

from __future__ import annotations

import numpy as np

from .schema import bspline_basis_matrices


def _interpolate(u, stations, points):
    return np.column_stack([np.interp(u, stations, axis) for axis in points.T])


def _normalize(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1.e-12)


def _local_tangents(points, u, length, at):
    # Estimate direction over a physical neighborhood wider than point jitter.
    step = min(1.45 / length, .125)
    before = _interpolate(at - step, u, points)
    after = _interpolate(at + step, u, points)
    return _normalize(after - before)


def _within_observed_tube(controls, knots, u, observed, tolerance, *,
                          pinned=(False, False), metrics=None):
    # On each span the spline minus the piecewise-linear observation is a
    # cubic. All four Bernstein controls bound the displacement over the span.
    breaks = np.union1d(u, knots)
    b, derivative, _, _, _ = bspline_basis_matrices(len(controls), breaks, 3, knots)
    reference = _interpolate(breaks, u, observed)
    error = b @ controls - reference
    spans = np.diff(breaks)[:, None]
    observed_steps = np.diff(reference, axis=0)
    direction = derivative @ controls
    inner_start = error[:-1] + (spans * direction[:-1] - observed_steps) / 3.
    inner_end = error[1:] - (spans * direction[1:] - observed_steps) / 3.
    hull = np.stack((error[:-1], inner_start, inner_end, error[1:]))
    bounds = np.linalg.norm(hull, axis=2).max(axis=0)
    # Weight bounds by station length. Even with irregular knots, at least
    # 95% of the continuous parameter domain lies below this upper bound.
    order = np.argsort(bounds)
    p95 = bounds[order[np.searchsorted(np.cumsum(spans.ravel()[order]), .95)]]
    if metrics is not None:
        metrics.update(max_disp_p=float(bounds.max()), p95_disp_p=float(p95))
    return bool(bounds.max() <= min(tolerance, 1.) and p95 <= .65
                and (not pinned[0] or bounds[0] <= .65)
                and (not pinned[1] or bounds[-1] <= .65))


def fit_balanced_shape(
    points: np.ndarray,
    guide: np.ndarray | None = None,
    *,
    scale: float,
    weights: np.ndarray | None = None,
    obs_weights: np.ndarray | None = None,
    prior_weights: np.ndarray | None = None,
    bevel_mask: np.ndarray | None = None,
    pin_start: np.ndarray | None = None,
    pin_end: np.ndarray | None = None,
    metrics: dict[str, float] | None = None,
    stations: np.ndarray | None = None,
    endpoint_tangents: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
    max_displacement: float = 1.,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Return cubic spline controls, knots and degree for one supported span.

    Points and optional guide samples share the same ordered stations. The
    parameter is normalized chord length unless explicit stations are given,
    in which case their endpoints map to zero and one. Scale is world units
    per scene pixel. Endpoints are fixed at observations or explicit world pins. Optional endpoint
    tangents are forward directions even at the start. A zero weight marks
    a break in support, so it requires separate calls for the adjacent spans.
    Displacement is measured from the observed polyline in scene pixels.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected a finite ordered (N, 3) world path.")
    if not (np.isfinite(scale) and scale > 0. and np.isfinite(max_displacement) and max_displacement > 0.):
        raise ValueError("Scale and displacement tolerance must be finite and positive.")
    if len(points) < 5:
        return None
    observed = (points - points[:1]) / scale
    steps = np.linalg.norm(np.diff(observed, axis=0), axis=1)
    arc_length = np.r_[0., np.cumsum(steps)]
    length = float(arc_length[-1])
    if (length < 3.5 or np.any(steps < 1.e-7)
            or steps.max() > max(4.0, 4.0 * np.median(steps))):
        return None

    if stations is None:
        u = arc_length / length
    else:
        u = np.asarray(stations, dtype=np.float64)
        if u.shape != (len(points),) or not np.isfinite(u).all() or np.any(np.diff(u) <= 0.):
            raise ValueError("Stations must increase strictly along the world path.")
        u = (u - u[0]) / (u[-1] - u[0])
    if obs_weights is not None:
        if weights is not None:
            raise ValueError("Supply only one of weights and obs_weights.")
        weights = obs_weights
    pull = np.ones(len(points))
    if prior_weights is not None:
        pull = np.asarray(prior_weights, dtype=float).copy()
        if pull.shape != u.shape or not np.isfinite(pull).all() or np.any(pull < 0):
            raise ValueError("Expected nonnegative finite prior weights per station.")
    if bevel_mask is not None:
        mask = np.asarray(bevel_mask, dtype=bool)
        if mask.shape != u.shape:
            raise ValueError("Expected one bevel flag per station.")
        pull[mask] *= .1
    confidence = np.ones(len(points))
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != confidence.shape or not np.isfinite(weights).all() or np.any(weights < 0.):
            raise ValueError("Weights must be finite, nonnegative and aligned with the stations.")
        if np.any(weights == 0.):
            return None
        confidence = np.clip(weights / np.median(weights), .05, 8.)

    prior = observed
    guide_weight = np.zeros(len(u))
    if guide is not None:
        guide = np.asarray(guide, dtype=np.float64)
        if guide.shape != points.shape or not np.isfinite(guide).all():
            raise ValueError("Guide must provide a finite world point at each station.")
        prior = (guide - points[:1]) / scale
        difference = np.linalg.norm(prior - observed, axis=1)
        guide_weight = .035 * pull / (1. + (difference / .65)**2)

    if len(endpoint_tangents) != 2:
        raise ValueError("Expected a start direction and an end direction.")
    ends = np.array([0., 1.])
    reach = min(2.15 / length, .16)
    neighbors = _interpolate(np.array([reach, 1. - reach]), u, observed)
    end_segments = np.stack([neighbors[0] - observed[0], observed[-1] - neighbors[-1]])
    end_directions = _normalize(end_segments)
    end_speeds = np.linalg.norm(end_segments, axis=1) / reach
    for idx, direction in enumerate(endpoint_tangents):
        if direction is None:
            continue
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1.e-12:
            raise ValueError("Endpoint tangents must be finite and nonzero directions.")
        direction = _normalize(direction)
        if direction @ end_directions[idx] < .55:
            return None
        end_directions[idx] = direction

    lock_count = sum(tangent is not None for tangent in endpoint_tangents)
    n_controls = min(len(points), 12, max(4 + lock_count, 3 + int(np.ceil(length / 5.5))))
    basis, _, _, knots, degree = bspline_basis_matrices(n_controls, u, degree=3)
    controls = np.zeros((n_controls, 3))
    endpoints = points[[0, -1]].copy()
    for i, pin in enumerate((pin_start, pin_end)):
        if pin is not None:
            if np.shape(pin) != (3,) or not np.isfinite(pin).all():
                raise ValueError("Expected finite 3D endpoint pins.")
            endpoints[i] = pin
    controls[[0, -1]] = (endpoints - points[0]) / scale
    fixed = np.zeros(n_controls, dtype=bool)
    fixed[[0, -1]] = True
    if endpoint_tangents[0] is not None:
        controls[1] = controls[0] + end_directions[0] * (end_speeds[0] * knots[degree + 1] / degree)
        fixed[1] = True
    if endpoint_tangents[1] is not None:
        controls[-2] = controls[-1] - end_directions[1] * (end_speeds[1] * (1. - knots[-degree - 2]) / degree)
        fixed[-2] = True

    # Integrate the squared second derivative in physical length units. The
    # width scales down for short spans to preserve small, gradual bends.
    centers = (np.arange(4 * n_controls) + .5) / (4 * n_controls)
    _, _, curvature, _, _ = bspline_basis_matrices(n_controls, centers, degree, knots)
    width = min(1.7, length / 8.)
    curvature *= width**2 * np.sqrt(length / len(centers)) / length**2
    _, slope, _, _, _ = bspline_basis_matrices(n_controls, ends, degree, knots)
    slope *= np.sqrt(.22) / length
    penalty = np.vstack((curvature, slope))
    slope_target = np.sqrt(.22) * (end_speeds / length)[:, None] * end_directions
    # Smooth the residual from the guide's spline projection. This retains
    # arc curvature and avoids differencing noisy/nonuniform input stations.
    reference_curvature = np.zeros((len(centers), 3))
    if guide is not None:
        reference_curvature = curvature @ np.linalg.lstsq(basis, prior, rcond=None)[0]
        reference_curvature *= np.minimum(1., np.interp(centers, u, pull))[:, None]
    target = np.vstack((reference_curvature, slope_target))
    free = ~fixed
    fixed_basis = basis @ controls
    reduced = basis[:, free]
    penalty_reduced = penalty[:, free]
    regularizer = penalty_reduced.T @ penalty_reduced
    regularizer_rhs = penalty_reduced.T @ (target - penalty @ controls)
    spacing = np.diff(u) * length
    mass = .5 * np.r_[spacing[0], spacing[:-1] + spacing[1:], spacing[-1]]
    residual = np.zeros(len(points))
    for _ in range(4):
        data_weight = confidence / np.sqrt(1. + (residual / .52)**2)
        station_weight = mass * (data_weight + guide_weight)
        rhs = mass[:, None] * (data_weight[:, None] * observed + guide_weight[:, None] * prior)
        rhs -= station_weight[:, None] * fixed_basis
        lhs = reduced.T @ (station_weight[:, None] * reduced) + regularizer
        try:
            controls[free] = np.linalg.solve(lhs, reduced.T @ rhs + regularizer_rhs)
        except np.linalg.LinAlgError:
            return None
        residual = np.linalg.norm(basis @ controls - observed, axis=1)

    # Convert the solved fixed variables back exactly before certification.
    result = np.vstack((endpoints[0], points[0] + scale * controls[1:-1], endpoints[1]))
    controls = (result - points[0]) / scale
    if not _within_observed_tube(controls, knots, u, observed, max_displacement,
                                 pinned=(pin_start is not None, pin_end is not None), metrics=metrics):
        return None
    probe = np.sort(np.r_[u, .5 * (u[:-1] + u[1:])])
    _, derivative, _, _, _ = bspline_basis_matrices(n_controls, probe, degree, knots)
    direction = _normalize(derivative @ controls)
    observed_direction = _local_tangents(observed, u, length, probe)
    if np.min(np.sum(direction * observed_direction, axis=1)) < .45:
        return None
    return result, knots, degree
