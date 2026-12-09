from types import SimpleNamespace
import unittest

import numpy as np
from scipy.interpolate import BSpline

from vec_spline3d_universal.canonical_detail_preservation import _restrict_curve, preserve_supported_intervals
from vec_spline3d_universal.canonical_shape_optimizer import optimize_canonical_standard_shapes
from vec_spline3d_universal.schema import (
    CurveNetwork3D, JunctionNode, ParametricCurvePrimitive, RibbonGeometry, clamped_uniform_knots,
    evaluate_circular_arc_3pt_numpy,
)


def line(cid, x0, x1, y=0., nodes=(-1, -1)):
    return ParametricCurvePrimitive(cid, "LINE_3D", np.array([[x0, y, 0.], [x1, y, 0.]]),
                                    clamped_uniform_knots(2, 1), 1, *nodes)


class Evidence:
    evaluator = SimpleNamespace(views=[SimpleNamespace(view_name=f"train_{i}") for i in range(4)], w=512, h=1)

    def query(self, points, tangents, **options):
        x, y, _ = points.T
        good = (np.abs(y) <= .5) & ((x < 10.) | (x > 13.))
        good &= abs(tangents[:, 0]) > abs(tangents[:, 1])
        pixels = np.where(good, np.rint(10*x), -1).astype(int)
        return SimpleNamespace(match_pixel=np.broadcast_to(pixels, (4, len(points))))

    def independent_support(self, points, mask):
        return mask.sum(axis=0) >= 3


class TestCanonicalDetailPreservation(unittest.TestCase):
    def test_preserves_finite_supported_spans_and_drops_duplicates_without_bridging(self):
        source = CurveNetwork3D("synthetic", curves={1: line(1, 0., 20., nodes=(6, 7)),
                                                       3: line(3, 0., 20., .2), 4: line(4, 0., 20., 2.)},
                                nodes={6: JunctionNode(6, np.array([0., 0., 0.])),
                                       7: JunctionNode(7, np.array([20., 0., 0.]))})
        # A retained ID no longer has the original extent. An orthogonal
        # crossing and nearby copies cannot substitute for the original line.
        shorter = line(1, 0., 5.)
        crossing = line(2, 8., 12.)
        crossing.control_points = np.array([[8., -3., 0.], [8., 3., 0.]])
        target = CurveNetwork3D("synthetic", curves={1: shorter, 2: crossing},
                                nodes={7: JunctionNode(7, np.array([100., 0., 0.]))})
        receipt = preserve_supported_intervals(source, target, Evidence(), 1.)
        intervals = receipt["interval_receipts"]
        self.assertEqual(len(intervals), 2)
        self.assertEqual({r["source_curve_id"] for r in intervals}, {1})
        restored = sorted([target.curves[row["curve_id"]] for row in intervals],
                          key=lambda c: c.control_points[0, 0])
        self.assertTrue(all(c.curve_id > 4 for c in restored))
        self.assertGreater(restored[0].control_points[0, 0], 5.)
        self.assertLess(restored[0].control_points[1, 0], 10.)
        self.assertGreater(restored[1].control_points[0, 0], 13.)
        np.testing.assert_allclose(restored[1].control_points[-1], [20., 0., 0.])
        self.assertNotEqual(restored[1].end_node_id, 7)
        self.assertEqual(len(restored[0].supporting_views), 4)
        self.assertEqual(source.curves[1].end_node_id, 7)
        np.testing.assert_allclose(source.curves[1].control_points[-1], [20., 0., 0.])

    def test_arc_and_spline_restrictions_reuse_analytic_geometry(self):
        angle = np.radians([0., 135., 270.])
        arc = ParametricCurvePrimitive(1, "ARC_3D", np.c_[np.cos(angle), np.sin(angle), np.zeros(3)],
                                       clamped_uniform_knots(3, 2), 2)
        control = np.array([[0., 0., 0.], [1., 2., 0.], [2., 0., 1.], [3., 1., 1.], [4., 5., 0.]])
        ribbon = RibbonGeometry("DIHEDRAL_CREASE", np.broadcast_to([0., 0., 1.], (5, 3)).copy())
        spline = ParametricCurvePrimitive(2, "CUBIC_BSPLINE_3D", control,
                                          clamped_uniform_knots(5, 3), 3, ribbon=ribbon)
        lo, hi = .23, .83
        sample = np.linspace(0, 1, 33)
        arc_exact = evaluate_circular_arc_3pt_numpy(arc.control_points, lo + (hi-lo)*sample)[0]
        np.testing.assert_allclose(_restrict_curve(arc, lo, hi).evaluate(33)[1], arc_exact, atol=1.e-10)
        spline_exact = BSpline(spline.knots, spline.control_points, 3)
        clipped = _restrict_curve(spline, lo, hi)
        np.testing.assert_allclose(clipped.evaluate(33)[1], spline_exact(lo + (hi-lo)*sample), atol=1.e-10)
        self.assertEqual(len(clipped.control_points), len(clipped.ribbon.control_normals))

    def test_optimizer_rejects_held_camera_in_detail_evaluator(self):
        held = SimpleNamespace(view_name="held", w2c=np.eye(4))
        bundle = SimpleNamespace(train_views=[SimpleNamespace(view_name="train")], eval_views=[held])
        evaluator = SimpleNamespace(views=[held])
        with self.assertRaisesRegex(ValueError, "training cameras"):
            optimize_canonical_standard_shapes(CurveNetwork3D("synthetic"), bundle, evaluator,
                                                preserve_supported_fine_details=True)

    def test_explained_training_pixels_cannot_be_reused_by_another_parallel_hypothesis(self):
        class ParallelEvidence(Evidence):
            def query(self, points, tangents, **options):
                x, _, _ = points.T
                pixels = np.floor(x).astype(int)
                return SimpleNamespace(match_pixel=np.broadcast_to(pixels, (4, len(points))))

        source = CurveNetwork3D("synthetic", curves={1: line(1, 0., 20.)})
        target = CurveNetwork3D("synthetic", curves={2: line(2, 0., 20., y=1.5)})
        receipt = preserve_supported_intervals(source, target, ParallelEvidence(), 1.)
        self.assertEqual(receipt["preserved_intervals"], 0)
        self.assertGreater(receipt["training_pixel_votes_already_explained_by_scaffold"], 0)


if __name__ == "__main__":
    unittest.main()
