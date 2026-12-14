import unittest
from types import SimpleNamespace

import numpy as np

from vec_spline3d_universal.observed_track_refinement import refine_observation_tracks
from vec_spline3d_universal.schema import CurveNetwork3D, JunctionNode, ParametricCurvePrimitive, clamped_uniform_knots


class Evidence:
    """An offset measured path, with an optional optical/depth hole along x."""
    evaluator = SimpleNamespace(w=512, views=[SimpleNamespace(view_name=f"train{i}") for i in range(4)])

    def __init__(self, missing=None):
        self.missing = missing

    def query(self, points, tangents):
        x, y, _ = points.T
        support = np.ones(len(x), dtype=bool)
        if self.missing is not None:
            lo, hi = self.missing
            support &= (x < lo) | (x > hi)
        width = self.evaluator.w
        native = np.round(10.*x+64).astype(int)+width*200
        votes = np.tile(support, (4, 1))
        return SimpleNamespace(supported=support, support_mask=votes, supporting_views=votes.sum(axis=0),
                               match_pixel=np.where(votes, native[None], -1),
                               reprojection_distance_px=np.where(votes, .10 + abs(y-.33)[None], np.inf))

    def independent_support(self, points, mask):
        return mask.sum(axis=0) >= 3

    def lift_witness_pixels(self, pixels):
        x = (pixels % self.evaluator.w-64)/10.
        return np.stack([x, np.full_like(x, .33), np.zeros_like(x)], axis=-1)


def graph(spans):
    net = CurveNetwork3D("synthetic")
    for cid, (x0, x1, z) in enumerate(spans):
        controls = np.asarray([[x0, 0., z], [x1, 0., z]])
        curve = ParametricCurvePrimitive(cid, "LINE_3D", controls, clamped_uniform_knots(2, 1), 1,
                                          start_node_id=2*cid, end_node_id=2*cid+1, pixel_scale=1.)
        for i, p in enumerate(controls):
            net.nodes[2*cid+i] = JunctionNode(2*cid+i, p.copy(), kind="OPEN")
        net.curves[cid] = curve
    net.rebuild_node_incidence()
    return net


class TestObservedTrackRefinement(unittest.TestCase):
    def test_fits_measured_offsets_and_bridges_only_the_observed_gap(self):
        net = graph([(0., 7., 0.), (8.7, 16., 0.), (17.8, 24., 0.)])
        positions = {cid: curve.control_points.copy() for cid, curve in net.curves.items()}
        stats = refine_observation_tracks(net, Evidence(missing=(16.25, 17.55)), 1.)
        self.assertEqual(stats["multi_source_tracks"], 1)
        self.assertEqual(stats["accepted_gaps"], 1)
        self.assertGreaterEqual(stats["accepted_replacements"], 2)
        self.assertEqual(stats["gap_receipts"][0]["endpoint_node_ids"], [1, 2])
        self.assertEqual(net.nodes[3].degree, 1)
        self.assertEqual(net.nodes[4].degree, 1)
        for cid, points in positions.items():
            np.testing.assert_array_equal(net.curves[cid].control_points[[0, -1]], points)
        self.assertGreater(net.curves[0].evaluate(21)[1][:, 1].max(), .15)

    def test_mutual_ambiguity_preserves_open_endpoints(self):
        net = graph([(0., 6., 0.), (7.2, 13., -.16), (7.2, 13., .16)])
        stats = refine_observation_tracks(net, Evidence(), 1.)
        self.assertEqual(stats["supported_gap_candidates"], 2)
        self.assertEqual(stats["accepted_gaps"], 0)
        self.assertEqual(net.nodes[1].degree, 1)

    def test_insufficient_full_path_evidence_keeps_original_geometry(self):
        net = graph([(0., 8., 0.)])
        original = net.curves[0].control_points.copy()
        stats = refine_observation_tracks(net, Evidence(missing=(2.7, 5.3)), 1.)
        self.assertEqual(stats["accepted_replacements"], 0)
        np.testing.assert_array_equal(net.curves[0].control_points, original)

    def test_partial_edit_keeps_exact_complement_nodes_and_tangents(self):
        net = graph([(0., 18., 0.)])
        before = net.curves[0]
        stats = refine_observation_tracks(net, Evidence(missing=(6., 11.)), 1., allow_partial=True)
        self.assertEqual(stats["eligible_partial_runs"], 2)
        self.assertEqual(stats["accepted_replacements"], 2)
        parts = stats["source_partitions"][0]["pieces"]
        self.assertEqual([part["replaced"] for part in parts], [True, False, True])
        self.assertEqual(parts[0]["source_interval_u"][0], 0.)
        self.assertEqual(parts[-1]["source_interval_u"][-1], 1.)
        curves = [net.curves[p["curve_id"]] for p in parts]
        self.assertEqual(curves[0].start_node_id, before.start_node_id)
        self.assertEqual(curves[-1].end_node_id, before.end_node_id)
        for a, b in zip(curves, curves[1:]):
            self.assertEqual(a.end_node_id, b.start_node_id)
            np.testing.assert_array_equal(a.control_points[-1], b.control_points[0])
            np.testing.assert_allclose(a.endpoint_tangent(1), -b.endpoint_tangent(0), atol=1.e-12)
        lo, hi = parts[1]["source_interval_u"]
        np.testing.assert_allclose(curves[1].evaluate(21)[1],
                                   (18.*np.linspace(lo, hi, 21))[:, None]*[[1., 0., 0.]])


if __name__ == "__main__":
    unittest.main()
