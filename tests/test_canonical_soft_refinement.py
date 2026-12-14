from types import SimpleNamespace
import unittest

import numpy as np

from vec_spline3d_universal.canonical_soft_refinement import refine_observed_shapes
from vec_spline3d_universal.schema import CurveNetwork3D, ParametricCurvePrimitive, clamped_uniform_knots


class Evidence:
    evaluator = SimpleNamespace(views=[SimpleNamespace(view_name=f"train_{i}") for i in range(4)])

    def query(self, points, tangents):
        x = points[:, 0]
        valid = (x < 13.) | (x > 18.)
        return SimpleNamespace(supported=valid,
                               support_mask=np.broadcast_to(valid, (4, len(x))),
                               reprojection_distance_px=np.broadcast_to(np.where(valid, .3, np.inf), (4, len(x))),
                               supporting_views=4*valid)

    def independent_support(self, points, mask):
        return mask.sum(axis=0) >= 3


class LiftEvidence(Evidence):
    def query(self, points, tangents):
        proof = super().query(points, tangents)
        measured = points.copy()
        measured[:, 1] = .55 + .25*np.sin(points[:, 0]/6.)
        self.lifted = np.broadcast_to(measured, (4, *measured.shape)).copy()
        self.lifted[-1, :, 1] += 2.3
        proof.match_pixel = np.where(proof.support_mask, 1, -1)
        return proof

    def lift_witness_pixels(self, match_pixel):
        return np.where(match_pixel[..., None] >= 0, self.lifted, np.nan)


def primitive(key, points, role):
    controls = np.asarray(points, dtype=float)
    degree = min(3, len(controls) - 1)
    typ = "LINE_3D" if degree == 1 else "CUBIC_BSPLINE_3D"
    return ParametricCurvePrimitive(key, typ, controls, clamped_uniform_knots(len(controls), degree), degree, role=role)


class TestCanonicalSoftRefinement(unittest.TestCase):
    def test_shapes_follow_measured_curve_and_leave_gap_in_finite_reference(self):
        original = CurveNetwork3D("test", curves={
            1: primitive(1, [[0, .15, 0], [9, 2.0, 0], [21, 2.1, 0], [30, .22, 0]], "PRIMARY")})
        canonical = CurveNetwork3D("test", curves={
            2: primitive(2, [[0, 0, 0], [30, 0, 0]], "CANONICAL_RECTANGLE_EDGE")})
        stats = refine_observed_shapes(original, canonical, Evidence(), 1.)
        self.assertEqual(stats["scaffold_candidates"], 1)
        self.assertEqual(stats["confirmed_intervals"], 2)
        self.assertNotIn(2, canonical.curves)
        curves = [c.evaluate(33)[1] for c in canonical.curves.values()]
        self.assertLess(curves[0][-1, 0], 13.)
        self.assertGreater(curves[1][0, 0], 18.)
        self.assertGreater(max(curve[:, 1].max() for curve in curves), .9)
        for item in stats["interval_receipts"]:
            self.assertEqual(item["source_curve_ids"], [1])
            self.assertGreaterEqual(item["minimum_training_views"], 3)

    def test_unsupported_template_has_no_geometric_output(self):
        original = CurveNetwork3D("test", curves={1: primitive(1, [[0, 9, 0], [20, 9, 0]], "PRIMARY")})
        canonical = CurveNetwork3D("test", curves={
            1: original.curves[1],
            2: primitive(2, [[0, 0, 0], [20, 0, 0]], "CANONICAL_RECTANGLE_EDGE"),
        })
        stats = refine_observed_shapes(original, canonical, Evidence(), 1.)
        self.assertEqual(stats["confirmed_intervals"], 0)
        self.assertEqual(set(canonical.curves), {1})

    def test_lifted_rgbd_recovers_an_observed_bend_and_leaves_the_gap(self):
        original = CurveNetwork3D("test")
        canonical = CurveNetwork3D("test", curves={
            2: primitive(2, [[0, 0, 0], [30, 0, 0]], "CANONICAL_RECTANGLE_EDGE")})
        stats = refine_observed_shapes(original, canonical, LiftEvidence(), 1., allow_rgbd_offsets=True)
        self.assertEqual(stats["confirmed_rgbd_intervals"], 2)
        shapes = [c.evaluate(33)[1] for c in canonical.curves.values()]
        self.assertLess(shapes[0][-1, 0], 13.)
        self.assertGreater(shapes[1][0, 0], 18.)
        self.assertGreater(max(path[:, 1].max() for path in shapes), .62)
        self.assertLess(max(path[:, 1].max() for path in shapes), .83)


if __name__ == "__main__":
    unittest.main()
