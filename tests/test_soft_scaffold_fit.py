import unittest

import numpy as np

from vec_spline3d_universal.soft_scaffold_fit import fit_soft_scaffold


class TestSoftScaffoldFit(unittest.TestCase):
    def test_preserves_a_reproducible_shallow_bow_while_removing_jitter(self):
        u = np.linspace(0., 1., 41)
        template = np.column_stack((24.*u, np.zeros((len(u), 2))))
        true = template.copy()
        true[:, 1] = .75*np.sin(np.pi*u)**2
        points = true.copy()
        points[1:-1, 1] += .22*(-1.)**np.arange(1, len(u)-1)
        actual = fit_soft_scaffold(u, points, np.ones(len(u)), template, scale=1.)

        self.assertGreater(actual[:, 1].max(), .65)
        self.assertLess(np.linalg.norm(actual-true), .35*np.linalg.norm(points-true))
        np.testing.assert_array_equal(actual[[0, -1]], points[[0, -1]])

    def test_removing_noise_does_not_force_a_parallel_observed_line_onto_template(self):
        u = np.linspace(0., 1., 41)
        template = np.column_stack((20.*u, np.zeros((len(u), 2))))
        line = template + [0., .6, -.25]
        observed = line.copy()
        observed[1:-1, 1] += .27*(-1.)**np.arange(1, len(u)-1)
        observed[1:-1, 2] += .19*(-1.)**np.arange(1, len(u)-1)
        fitted = fit_soft_scaffold(u, observed, np.ones(len(u)), template, scale=1.)

        self.assertLess(np.linalg.norm(fitted-line), .30*np.linalg.norm(observed-line))
        self.assertGreater(float(np.min(fitted[:, 1])), .45)
        self.assertLess(float(np.max(fitted[:, 2])), -.15)

    def test_circular_guide_does_not_replace_measured_radial_variation(self):
        u = np.linspace(0., 1., 49)
        angle = 1.6*u
        radial = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(u))))
        template = 16.*radial
        deviation = .70*np.sin(2*np.pi*u)
        true = template + deviation[:, None]*radial
        noisy = true.copy()
        noisy[1:-1] += (.15*(-1.)**np.arange(1, len(u)-1))[:, None]*radial[1:-1]
        fitted = fit_soft_scaffold(u, noisy, np.ones(len(u)), template, scale=1.)
        measured = np.sum((fitted - template)*radial, axis=1)

        self.assertGreater(measured[12], .60)
        self.assertLess(measured[36], -.60)
        self.assertLess(np.linalg.norm(fitted-true), .40*np.linalg.norm(noisy-true))
        np.testing.assert_array_equal(fitted[[0, -1]], noisy[[0, -1]])

    def test_disconnected_observations_never_share_a_smoothness_stencil(self):
        # Distinct registered ranges, with one labeled gap and one large axial jump.
        u = np.r_[np.linspace(0., 1., 9), np.linspace(3., 4., 9)]
        reference = np.column_stack((6.*u, np.zeros((len(u), 2))))
        samples = reference.copy()
        samples[:, 1] = .15*np.sin(8*u) + .3
        weights = np.ones(len(u))
        weights[4] = 0.

        output = fit_soft_scaffold(u, samples, weights, reference, scale=1.)
        np.testing.assert_array_equal(output[[0, 3, 4, 5, 8, 9, 17]], samples[[0, 3, 4, 5, 8, 9, 17]])
        for portion in (slice(0, 4), slice(5, 9), slice(9, None)):
            part = fit_soft_scaffold(u[portion], samples[portion], weights[portion], reference[portion], scale=1.)
            np.testing.assert_allclose(output[portion], part, atol=1.e-12)

    def test_rotation_translation_and_world_scale_do_not_change_the_fit(self):
        u = np.linspace(0., 1., 55)**1.3
        ref = np.column_stack((17.*u, 1.2*u, .15*np.sin(np.pi*u)))
        observed = ref + np.column_stack((np.zeros_like(u), .5*np.sin(np.pi*u), .13*np.cos(195.*u)))
        observed[25] += [0., .4, 1.1]
        weights = .5 + .5*np.cos(u)
        basic = fit_soft_scaffold(u, observed, weights, ref, scale=1.)
        angle = .82
        rotation = np.array([[np.cos(angle), 0., -np.sin(angle)], [0., 1., 0.],
                             [np.sin(angle), 0., np.cos(angle)]])
        transform = lambda x: .0027*(x@rotation.T) + [2.3, -.77, .18]
        change = fit_soft_scaffold(u, transform(observed), weights, transform(ref), scale=.0027)
        np.testing.assert_allclose(change, transform(basic), atol=1.e-12)

    def test_requires_proper_station_order(self):
        with self.assertRaisesRegex(ValueError, "increasing stations"):
            fit_soft_scaffold([0., 0., 1.], np.ones((3, 3)), np.ones(3), np.zeros((3, 3)), scale=1.)


if __name__ == "__main__":
    unittest.main()
