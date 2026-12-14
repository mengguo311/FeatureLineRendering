"""Regression controls for finite observation-first Stage 6 fitting."""

import unittest

import numpy as np
from scipy.interpolate import BSpline

from vec_spline3d_universal.balanced_shape_fit import fit_balanced_shape


def _rail(u):
    x = 28. * u
    zero = np.zeros_like(u)
    guide = np.column_stack((x, zero, zero))
    measured = guide.copy()
    measured[:, 1] += .64 * np.sin(np.pi * u) + .17 * np.sin(2. * np.pi * u)
    ragged = measured.copy()
    ragged[:, 1] += .37 * np.sin(36. * np.pi * u) * np.sin(np.pi * u)**.2
    ragged[[0, -1]] = measured[[0, -1]]
    return measured, ragged, guide


def _spline(result):
    controls, knots, degree = result
    return BSpline(knots, controls, degree)


class TestBalancedShapeFit(unittest.TestCase):
    def test_straight_guide_removes_jitter_and_retains_asymmetric_bend(self):
        u = np.linspace(0., 1., 81)
        smooth, ragged, guide = _rail(u)
        result = fit_balanced_shape(ragged, guide, scale=1., stations=u)
        self.assertIsNotNone(result)
        self.assertLessEqual(len(result[0]), 12)
        recovered = _spline(result)(u)
        np.testing.assert_array_equal(recovered[[0, -1]], ragged[[0, -1]])
        self.assertLess(np.sqrt(np.mean((recovered - smooth)**2)), .025)
        self.assertGreater(recovered[:, 1].max(), .64)
        self.assertGreater(recovered[20, 1] - recovered[-21, 1], .25)

    def test_circular_guide_retains_measured_radius_changes(self):
        u = np.linspace(0., 1., 81)
        theta = 1.8 * (u - .5)
        axis = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(u)))
        radius = 12. + .65 * np.sin(2. * np.pi * u)
        jitter = .36 * np.sin(36. * np.pi * u) * np.sin(np.pi * u)
        ragged = axis * (radius + jitter)[:, None]
        result = fit_balanced_shape(ragged, 12. * axis, scale=1., stations=u)
        self.assertIsNotNone(result)
        recovered_radius = np.linalg.norm(_spline(result)(u), axis=1)
        self.assertLess(np.sqrt(np.mean((recovered_radius - radius)**2)), .07)
        self.assertGreater(recovered_radius.max(), 12.5)
        self.assertLess(recovered_radius.min(), 11.5)

    def test_preserves_endpoint_tangents_and_is_frame_equivariant(self):
        u = np.linspace(0., 1., 81)
        _, ragged, guide = _rail(u)
        tangent = np.array([[28., .98 * np.pi, 0.], [28., -.30 * np.pi, 0.]])
        result = fit_balanced_shape(ragged, guide, scale=1., stations=u, endpoint_tangents=tuple(tangent))
        self.assertIsNotNone(result)
        fitted = _spline(result)
        d = fitted.derivative()(np.array([0., 1.]))
        np.testing.assert_allclose(d / np.linalg.norm(d, axis=1, keepdims=True),
                                   tangent / np.linalg.norm(tangent, axis=1, keepdims=True), atol=1.e-12)
        xyz = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        offset = np.array([52., 17., -3.])
        size = .012
        other = fit_balanced_shape(size * (ragged @ xyz) + offset, size * (guide @ xyz) + offset,
                                   scale=size, stations=u, endpoint_tangents=tuple(tangent @ xyz))
        self.assertIsNotNone(other)
        np.testing.assert_allclose(_spline(other)(u), size * (fitted(u) @ xyz) + offset, atol=1.e-11)

    def test_bounds_complete_finite_span_and_refuses_missing_support(self):
        u = np.linspace(0., 1., 81)**1.35
        _, ragged, guide = _rail(u)
        result = fit_balanced_shape(ragged, guide, scale=1., stations=u, max_displacement=.45)
        self.assertIsNotNone(result)
        fine = np.linspace(0., 1., 8193)
        baseline = np.column_stack([np.interp(fine, u, p) for p in ragged.T])
        self.assertLess(np.linalg.norm(_spline(result)(fine) - baseline, axis=1).max(), .45)
        self.assertIsNone(fit_balanced_shape(ragged, guide, scale=1., stations=u, max_displacement=.12))
        weights = np.ones(len(u))
        weights[len(u) // 2] = 0.
        self.assertIsNone(fit_balanced_shape(ragged, guide, scale=1., stations=u, weights=weights))
        interrupted = ragged.copy()
        interrupted[len(u) // 2:, 0] += 8.
        self.assertIsNone(fit_balanced_shape(interrupted, scale=1.))

    def test_short_untemplated_bow_keeps_its_observed_curvature(self):
        u = np.linspace(0., 1., 29)
        truth = np.column_stack((6. * u, .48 * np.sin(np.pi * u), np.zeros_like(u)))
        ragged = truth.copy()
        ragged[:, 1] += .21 * np.sin(14. * np.pi * u) * np.sin(np.pi * u)
        result = fit_balanced_shape(ragged, scale=1., stations=u)
        self.assertIsNotNone(result)
        self.assertGreater(_spline(result)(u)[:, 1].max(), .44)
