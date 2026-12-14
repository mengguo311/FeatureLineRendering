import unittest

import numpy as np

from vec_spline3d_universal.observed_track_reference import estimate_track_reference


class TestObservedTrackReference(unittest.TestCase):
    def test_near_line_with_alternating_jitter_is_a_straight_reference(self):
        t = np.linspace(0., 1., 49)**1.24
        points = np.c_[27.*t, .23*(-1.)**np.arange(len(t)), .10*np.sin(95*t)]
        result = estimate_track_reference(points, 1.)
        self.assertIsNotNone(result)
        kind, guide = result
        self.assertEqual(kind, "LINE_3D")
        self.assertTrue(np.all(np.diff(guide[:, 0]) > 0.))
        self.assertLess(np.ptp(guide[:, 1]), .16)
        self.assertLess(np.quantile(np.linalg.norm(guide-points, axis=1), .90), .45)

    def test_a_shallow_coherent_bow_is_distinguished_from_high_frequency_noise(self):
        t = np.linspace(0., 1., 53)
        x = 24.*t
        bow = .0026*x*(24.-x)
        points = np.c_[x, bow + .15*(-1.)**np.arange(len(x)), .025*np.cos(95*t)]
        result = estimate_track_reference(points, 1.)
        self.assertIsNotNone(result)
        kind, guide = result
        self.assertEqual(kind, "ARC_3D")
        sag = guide[len(t)//2, 1] - guide[[0, -1], 1].mean()
        self.assertGreater(sag, .28)
        self.assertLess(np.quantile(np.linalg.norm(guide-points, axis=1), .90), .35)

    def test_nonuniform_arc_stations_register_in_length_and_transform_with_world(self):
        t = np.linspace(0., 1., 71)**1.35
        angle = -.3 + 1.7*t
        points = np.c_[13.*np.cos(angle), 13.*np.sin(angle), np.ones(len(t))*.42]
        kind, guide = estimate_track_reference(points, 1.)
        self.assertEqual(kind, "ARC_3D")
        self.assertLess(np.max(np.linalg.norm(guide - points, axis=1)), .18)
        knee = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
        transform = lambda v: .012*(v@knee.T) + [6., -.35, .2]
        second_kind, second_guide = estimate_track_reference(transform(points), .012)
        self.assertEqual(second_kind, kind)
        np.testing.assert_allclose(second_guide, transform(guide), atol=1.e-10)

    def test_explicit_corner_compound_bend_and_unsampled_jump_have_no_single_reference(self):
        t = np.linspace(0., 1., 61)
        corner = np.c_[22.*t, 12.*np.maximum(2.*t - 1., 0.), np.zeros(len(t))]
        s_curve = np.c_[24.*t, 1.7*np.sin(2*np.pi*t), np.zeros(len(t))]
        reverse = np.c_[np.r_[np.linspace(0., 12., 40), np.linspace(12., 7., 15)],
                        np.zeros((55, 2))]
        unsupported = np.c_[np.r_[np.linspace(0., 8., 28), np.linspace(13., 20., 22)], np.zeros((50, 2))]
        for points in (corner, s_curve, reverse, unsupported):
            with self.subTest(points=points.shape):
                self.assertIsNone(estimate_track_reference(points, 1.))


if __name__ == "__main__":
    unittest.main()
