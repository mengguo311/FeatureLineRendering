"""Geometry, certification, and scaling regressions for structural crease optimization."""
from __future__ import annotations

from types import SimpleNamespace
import time
import unittest

import numpy as np
import torch

from vec_spline3d_universal.g2_wireframe_optimizer import G1, G2, G3, optimize_g2_structural_wireframe
from vec_spline3d_universal.schema import (
    CurveNetwork3D, JunctionNode, ParametricCurvePrimitive, RibbonGeometry, clamped_uniform_knots,
)


class TrainingField:
    def __init__(self, support=1., hull=0.):
        self.views = [SimpleNamespace(split="train", view_name=str(i)) for i in range(4)]
        self.num_views = len(self.views)
        self.support = support
        self.hull = hull
        self.queries = []

    def query_points(self, pts, pixel_scale, tangents_world):
        self.queries.append(pts.copy())
        np.testing.assert_allclose(np.linalg.norm(tangents_world, axis=1), 1)
        return {"visible_cnt": np.full(len(pts), 4), "tang_edge_support_cnt": np.full(len(pts), self.support*4),
                "hull_viol_rate": np.full(len(pts), self.hull)}


def line(i, start, end, grade=G2, role="PRIMARY"):
    cp = np.array([(*start, 0.), (*end, 0.)])
    ribbon = RibbonGeometry("DIHEDRAL_CREASE", np.tile([0., 0., 1.], (2, 1)),
                            face_normal_pos=(0., 0., 1.), face_normal_neg=(0., 1., 0.),
                            cole_grade=grade, planar_dihedral_deg=85.)
    return ParametricCurvePrimitive(i, "LINE_3D", cp, clamped_uniform_knots(2, 1), 1,
                                    ribbon=ribbon, role=role, supporting_views=[str(i)])


class TestG2Wireframe(unittest.TestCase):
    def setUp(self):
        self.ev = TrainingField()
        # No held-out view collection is available to the optimizer.
        self.bundle = SimpleNamespace(train_views=self.ev.views, median_pixel_scale=1.)

    def optimize(self, curves, **kwargs):
        self.net = CurveNetwork3D("fixture", curves={c.curve_id: c for c in curves})
        return optimize_g2_structural_wireframe(self.net, self.bundle, self.ev, torch.device("cpu"), **kwargs)

    def test_certified_merge_preserves_ribbon(self):
        a, b = line(0, (0, 0), (16, 0)), line(1, (42, 0), (22, 0))
        b.ribbon.face_normal_neg = (0., -1., 0.)
        b.ribbon.dihedral_deg = 90.
        b.ribbon.is_support_contact = True
        stats = self.optimize([a, b])
        self.assertEqual(stats["bridged_gaps"], 1)
        self.assertEqual(len(self.net.curves), 1)
        self.assertEqual(a.primitive_type, "LINE_3D")
        np.testing.assert_allclose(a.control_points[:, 0], [0, 42])
        np.testing.assert_allclose(a.ribbon.face_normal_pos, [0, 0, 1])
        np.testing.assert_allclose(a.ribbon.face_normal_neg, [0, 1, 0])
        self.assertAlmostEqual(a.ribbon.dihedral_deg, 50.)
        self.assertTrue(a.ribbon.is_support_contact)
        self.assertEqual(a.supporting_views, ["0", "1"])
        self.assertEqual(self.ev.queries[0].shape, (7, 3))

    def test_background_unsupported_and_incompatible_bridges(self):
        for support, hull in ((0., 0.), (1., .09)):
            stats = self.optimize([line(0, (0, 0), (12, 0)), line(1, (18, 0), (38, 0))],
                                  detail_evaluator=TrainingField(support, hull))
            self.assertEqual(stats["after_g2_curves"], 2)
        b = line(1, (13, 0), (30, 0))
        b.ribbon.view_mode = "HORIZON_CONTOUR"
        self.assertEqual(self.optimize([line(0, (0, 0), (12, 0)), b])["chains_joined"], 0)

    def test_canonical_parallel_and_longitudinal_gates(self):
        a = line(0, (0, 0), (25, 0), role="CANONICAL_RECTANGLE_EDGE")
        cp = a.control_points.copy()
        self.optimize([a, line(1, (4, 3), (20, 3)), line(2, (25.4, 0), (46, 0))])
        self.assertEqual(set(self.net.curves), {0, 2})
        np.testing.assert_array_equal(a.control_points, cp)

    def test_orthogonal_lines_share_exact_corner(self):
        a, b = line(0, (-22, 0), (-2.6, 0)), line(1, (0, 2.4), (0, 30))
        st = self.optimize([a, b])
        self.assertEqual(st["corners_snapped"], 1)
        np.testing.assert_allclose(a.control_points[-1], [0, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(a.control_points[-1], b.control_points[0])
        self.assertEqual(self.net.nodes[a.end_node_id].degree, 2)

    def test_corner_search_radius_is_euclidean(self):
        a, b = line(0, (-22, 0), (-2.6, 0)), line(1, (0, 2.6), (0, 30))
        stats = self.optimize([a, b])
        self.assertEqual(stats["corners_snapped"], 0)
        np.testing.assert_array_equal(a.control_points[-1], [-2.6, 0, 0])
        np.testing.assert_array_equal(b.control_points[0], [0, 2.6, 0])

    def test_boundary_extensions_and_barbs(self):
        outer = line(0, (0, -40), (0, 40), G1)
        a, b = line(1, (-20, -10), (-3, -10)), line(2, (2, 10), (-20, 10), G3)
        st = self.optimize([outer, a, b])
        self.assertEqual(st["endpoints_snapped_g1"], 1)
        self.assertEqual(st["g1_overshoots_trimmed"], 1)
        np.testing.assert_allclose(a.control_points[-1], [0, -10, 0], atol=1e-12)
        np.testing.assert_allclose(b.control_points[0], [0, 10, 0], atol=1e-12)
        self.assertEqual(b.ribbon.cole_grade, G3)

    def test_shadow_crumb_and_shingle(self):
        self.ev.support = 0.
        st = self.optimize([line(0, (0, 0), (30, 0)), line(1, (20, 2), (45, 2)),
                            line(2, (0, 40), (30, 40), G1), line(3, (2, 43), (28, 43)),
                            line(4, (50, 50), (53, 50))])
        self.assertEqual((st["noise_retired"], st["shingles_trimmed"], st["g1_shadows"]), (1, 1, 1))
        self.assertGreater(self.net.curves[1].control_points[0, 0], 30.)

    def test_no_held_out_evaluators(self):
        bad = TrainingField()
        bad.views[0].split = "test"
        with self.assertRaises(ValueError):
            self.optimize([], detail_evaluator=bad)
        self.ev = bad
        with self.assertRaises(ValueError):
            self.optimize([])

    def test_collinear_rail_passes_through_t_junction(self):
        a, b = line(0, (-20, 0), (0, 0)), line(1, (0, 0), (20, 0))
        leg = line(2, (0, 1), (0, 20))
        stats = self.optimize([a, b, leg])
        self.assertEqual(stats["t_passthrough_merges"], 1)
        self.assertEqual(stats["t_junctions_snapped"], 1)
        self.assertEqual(set(self.net.curves), {0, 2})
        self.assertEqual(a.primitive_type, "LINE_3D")
        np.testing.assert_allclose(a.control_points, [[-20, 0, 0], [20, 0, 0]])
        np.testing.assert_allclose(leg.control_points[0], [0, 0, 0])

    def test_fork_with_competing_continuations(self):
        curves = [line(0, (-20, 0), (0, 0)), line(1, (0, 0), (20, 7)),
                  line(2, (0, 0), (20, -7))]
        stats = self.optimize(curves)
        self.assertEqual(stats["chains_joined"], 0)
        self.assertEqual(stats["corners_snapped"], 0)

    def test_certified_gap_with_degree_two_cross_tier_contact(self):
        a = line(0, (0, 0), (15, 0))
        leg = line(2, (15, 0), (15, 12), G3)
        b = line(1, (30.9, 0), (50, 0))
        a.end_node_id = leg.start_node_id = 9
        self.net = CurveNetwork3D("fixture", curves={c.curve_id: c for c in (a, b, leg)},
                                  nodes={9: JunctionNode(9, leg.control_points[0].copy())})
        self.ev.support, self.ev.hull = .24, .08
        stats = optimize_g2_structural_wireframe(self.net, self.bundle, self.ev, torch.device("cpu"))
        self.assertEqual(stats["bridged_gaps"], 1)
        self.assertEqual(set(self.net.curves), {0, 2})

    def test_dangling_weak_barb_only_retires_with_a_free_end(self):
        self.ev.support = .29
        # Two separate corners lock the short crossbar in place.
        a = line(0, (0, 0), (3.5, 0))
        b = line(1, (0, 0), (0, 20))
        c = line(2, (3.5, 0), (3.5, -20))
        barb = line(3, (0, 10), (3.4, 10))
        stats = self.optimize([a, b, c, barb])
        self.assertEqual(stats["retired_dangling_barbs"], 1)
        self.assertEqual(set(self.net.curves), {0, 1, 2})

    def test_post_chain_absorbs_parallel_track(self):
        a, b = line(0, (0, 0), (15, 0)), line(1, (15, 0), (30, 0))
        shadow = line(2, (6, 4), (25, 4))
        shadow.ribbon.is_support_contact = True
        stats = self.optimize([a, b, shadow])
        self.assertEqual((stats["chains_joined"], stats["parallel_absorbed"]), (1, 1))
        self.assertEqual(set(self.net.curves), {0})
        self.assertTrue(a.ribbon.is_support_contact)
        self.assertEqual(a.supporting_views, ["0", "1", "2"])

    def test_shingle_trim_preserves_canonical_anchor(self):
        anchor = line(0, (0, 0), (35, 0), role="CANONICAL_RECTANGLE_EDGE")
        cp = anchor.control_points.copy()
        stats = self.optimize([anchor, line(1, (20, 2), (45, 2))])
        self.assertEqual(stats["shingles_trimmed"], 1)
        np.testing.assert_array_equal(anchor.control_points, cp)
        self.assertGreater(self.net.curves[1].control_points[0, 0], 35)
        self.assertEqual(anchor.supporting_views, ["0"])

    def test_isolated_splinter_demoted_without_removing_geometry(self):
        for dihedral, support in ((45., 1.), (70., .35)):
            c = line(0, (0, 0), (5.9, 0))
            c.ribbon.planar_dihedral_deg = dihedral
            c.ribbon.cole_salience = .7
            cp = c.control_points.copy()
            self.ev.support = support
            stats = self.optimize([c])
            self.assertIs(self.net.curves[0], c)
            np.testing.assert_array_equal(c.control_points, cp)
            self.assertEqual((stats["after_g2_curves"], stats["demoted_g2_splinters_to_g5"]), (0, 1))
            self.assertEqual((stats["median_g2_stroke_len_p"], stats["p90_g2_stroke_len_p"]), (0., 0.))
            self.assertEqual((c.ribbon.cole_grade, c.ribbon.cole_category, c.ribbon.cole_salience),
                             ("G5_SHADING_MICRODETAIL", "SHADING_DETAIL_LINE", .28))

    def test_g2_interior_target_preserves_collinearity(self):
        a, b = line(0, (0, -12), (0, 12)), line(1, (-15, -15), (-2.2, -2.2))
        stats = self.optimize([a, b])
        self.assertEqual(stats["t_junctions_snapped"], 1)
        np.testing.assert_allclose(b.control_points[-1], [0, 0, 0], atol=1e-12)

    def test_smooth_arc_fragments_refit_to_arc(self):
        curves = []
        for i, angles in enumerate(((-50, -30, -10), (4, 24, 44))):
            c = line(i, (0, 0), (1, 1))
            theta = np.deg2rad(angles)
            c.control_points = 28 * np.column_stack((np.cos(theta), np.sin(theta), np.zeros(3)))
            c.primitive_type, c.degree, c.knots = "ARC_3D", 2, clamped_uniform_knots(3, 2)
            c.ribbon.control_normals = np.tile([0., 0., 1.], (3, 1))
            curves.append(c)
        stats = self.optimize(curves)
        self.assertEqual(stats["bridged_gaps"], 1)
        self.assertEqual(curves[0].primitive_type, "ARC_3D")
        self.assertEqual(curves[0].ribbon.control_normals.shape, (3, 3))

    def test_scalability(self):
        curves = [line(i, (0, 12*i), (25, 12*i)) for i in range(400)]
        start = time.monotonic()
        stats = self.optimize(curves)
        self.assertLess(time.monotonic()-start, 3.)
        self.assertEqual(stats["major_g2_curves"] + stats["minor_g2_curves"], 400)
