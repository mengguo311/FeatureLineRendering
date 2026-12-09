"""Smooth a finite observed curve around a weak standard-shape reference."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded


_ROBUST_ERROR_P = .65
_WEAK_POSITION = .035
_WEAK_SLOPE = .08
_CURVATURE_WEIGHT = 1.1**4
_MAX_DISPLACEMENT_P = 1.20


def _normal_diagonals(stations):
    """Finite differences in physical arc-length units for a nonuniform grid."""
    steps = np.diff(stations)
    masses = np.r_[steps[0]/2., .5*(steps[:-1] + steps[1:]), steps[-1]/2.]

    slope = _WEAK_SLOPE/steps
    diag = np.r_[slope, 0.] + np.r_[0., slope]
    off_one = -slope
    left, right = steps[:-1], steps[1:]
    second = np.array([2./(left*(left+right)), -2./(left*right), 2./(right*(left+right))])
    weight = _CURVATURE_WEIGHT*masses[1:-1]
    square = (second**2)*weight
    diag[:-2] += square[0]
    diag[1:-1] += square[1]
    diag[2:] += square[2]
    off_one[:-1] += weight*second[0]*second[1]
    off_one[1:] += weight*second[1]*second[2]
    off_two = weight*second[0]*second[2]
    return masses, diag, off_one, off_two


def _solve_span(u, samples, confidence, scaffold, scale):
    # The residual subtracts small differences in the original world frame
    # first, so a distant origin does not affect the solve.
    data = (samples - scaffold)/scale
    ref_steps = np.linalg.norm(np.diff(scaffold, axis=0), axis=1)/scale
    obs_steps = np.linalg.norm(np.diff(samples, axis=0), axis=1)/scale
    speed = np.median(np.maximum(ref_steps, .60*obs_steps)/np.diff(u))
    if speed <= 1.e-10:
        return samples.copy()
    steps = np.maximum(speed*np.diff(u), 1.e-3)
    stations = np.r_[0., np.cumsum(steps)]
    # Solve for the world-space residual to the weak reference. The objective
    # combines robust observation error, weak residual position and slope, and
    # a smooth residual curvature. Only curvature is strongly regularized.
    masses, diag, first, second = _normal_diagonals(stations)

    # The template only makes a small contribution to position. Its weight
    # falls off further when directly observed points differ from the model.
    positional_prior = _WEAK_POSITION*masses/(1. + np.sum(data**2, axis=1))
    n = len(u) - 2
    band = np.zeros((3, n))
    band[1, :-1] = first[1:-1]
    band[2, :-2] = second[1:-1]
    rhs_boundary = np.zeros((n, 3))
    rhs_boundary[0] -= first[0]*data[0]
    rhs_boundary[-1] -= first[-1]*data[-1]
    if n > 1:
        rhs_boundary[1] -= second[0]*data[0]
        rhs_boundary[-2] -= second[-1]*data[-1]

    residual = data.copy()
    for _ in range(5):
        error = np.linalg.norm(residual - data, axis=1)
        robust = masses*confidence/np.sqrt(1. + (error/_ROBUST_ERROR_P)**2)
        band[0] = (diag + positional_prior + robust)[1:-1]
        rhs = robust[1:-1, None]*data[1:-1] + rhs_boundary
        residual[1:-1] = solveh_banded(band, rhs, lower=True, check_finite=False)

    correction = residual - data
    distance = np.linalg.norm(correction, axis=1)
    correction *= (np.minimum(1., _MAX_DISPLACEMENT_P/np.maximum(distance, 1.e-12)))[:, None]
    return samples + scale*correction


def fit_soft_scaffold(u, samples, weights, scaffold, *, scale: float) -> np.ndarray:
    """Smooth high-frequency residuals while retaining the observed finite path.

    Inputs are finite, ordered stations and matching `(N, 3)` world locations.
    Weights describe relative confidence. Zero weight and large jumps in the
    station grid interrupt the solve. Endpoints of every supported span stay
    at their original world locations. The scaffold need only be a locally
    corresponding reference so, for example, an arc can guide a curve with
    unequal radius or a straight rail can guide a shallow measured bow.
    """
    u = np.asarray(u, dtype=np.float64)
    samples = np.asarray(samples, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    scaffold = np.asarray(scaffold, dtype=np.float64)
    if (u.ndim != 1 or samples.shape != (len(u), 3) or scaffold.shape != samples.shape
            or weights.shape != u.shape):
        raise ValueError("Expected N stations, N weights, and two matching (N, 3) point arrays.")
    if (not np.isfinite(scale) or scale <= 0. or not all(np.isfinite(a).all() for a in (u, samples, weights, scaffold))
            or np.any(np.diff(u) <= 0.) or np.any(weights < 0.)):
        raise ValueError("Expected finite geometry, increasing stations, nonnegative weights, and positive scale.")
    result = samples.copy()
    indices = np.flatnonzero(weights > 0.)
    if len(indices) < 3:
        return result

    gap = np.diff(u[indices])
    pieces = np.split(indices, np.flatnonzero((np.diff(indices) > 1) | (gap > 3.5*np.median(np.diff(u)))) + 1)
    median = float(np.median(weights[indices]))
    confidence = np.clip(weights/median, .025, 10.)
    for span in pieces:
        if len(span) >= 3:
            result[span] = _solve_span(u[span], samples[span], confidence[span], scaffold[span], scale)
    return result
