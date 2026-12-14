from types import SimpleNamespace
import unittest

import numpy as np

from vec_spline3d_universal.balanced_shape_refinement import _SampleSpan, _bounded_witness_runs, _suppress_redundancy
from vec_spline3d_universal.schema import CurveNetwork3D, JunctionNode, ParametricCurvePrimitive, clamped_uniform_knots


class _Evidence:
    def independent_support(self, points, matches):
        return matches.sum(axis=0) >= 3


def _curve(net, cid, a, b):
    controls = np.asarray([a, b], dtype=float)
    net.curves[cid] = ParametricCurvePrimitive(cid, "LINE_3D", controls, clamped_uniform_knots(2, 1), 1,
                                              start_node_id=2*cid, end_node_id=2*cid+1)
    for i, point in enumerate(controls):
        net.nodes[2*cid+i] = JunctionNode(2*cid+i, point.copy())
    _, points, tangents, _ = net.curves[cid].evaluate(13)
    return points, tangents/np.linalg.norm(tangents, axis=1, keepdims=True)


class TestBalancedShapeRefinement(unittest.TestCase):
    def test_single_view_stations_need_a_short_interval_and_two_anchors(self):
        anchors = np.array([False, True, False, True, False, False, False, True, False])
        cameras = np.ones((3, 9), dtype=bool)
        result = _bounded_witness_runs(anchors, cameras, np.full(8, .85), 1.)
        self.assertEqual(np.flatnonzero(result).tolist(), [1, 2, 3, 7])
        cameras[:, 2] = False
        result = _bounded_witness_runs(anchors, cameras, np.full(8, .85), 1.)
        self.assertEqual(np.flatnonzero(result).tolist(), [1, 3, 7])

    def test_only_same_line_pixels_allow_retirement_and_competing_strokes_keep_their_geometry(self):
        net = CurveNetwork3D("synthetic")
        owner, direction = _curve(net, 0, [0, 0, 0], [12, 0, 0])
        overlap, da = _curve(net, 1, [0, .22, 0], [12, .22, 0])
        separate, db = _curve(net, 2, [0, .6, 0], [12, .6, 0])
        crossing, dc = _curve(net, 3, [6, -3, 0], [6, 3, 0])
        net.rebuild_node_incidence()
        samples = [_SampleSpan(cid, slice(i*13, (i+1)*13), xyz, tangents)
                   for i, (cid, xyz, tangents) in enumerate(((1, overlap, da), (2, separate, db), (3, crossing, dc)))]
        pixels = np.arange(13)[None]+100*np.arange(1, 5)[:, None]
        proof = SimpleNamespace(match_pixel=np.concatenate([pixels, pixels+27, np.full_like(pixels, -1)], axis=1),
                                independent_views=np.r_[np.full(26, 3), np.zeros(13)],
                                supported=np.r_[np.ones(26, dtype=bool), np.zeros(13, dtype=bool)],
                                observable_views=np.full(39, 4))
        stats = {"ink_weights": {}, "retired_receipts": []}
        _suppress_redundancy(net, samples, proof, [(0, owner, direction, pixels)], _Evidence(), 1., stats)
        self.assertEqual(set(net.curves), {0, 2, 3})
        self.assertEqual(stats["retired_receipts"][0]["owner_curve_id"], 0)
        self.assertGreater(stats["ink_weights"].get("2", 1.), .40)
        self.assertLess(stats["ink_weights"]["3"], stats["ink_weights"].get("2", 1.))
        np.testing.assert_array_equal(net.curves[2].control_points, separate[[0, -1]])
        np.testing.assert_array_equal(net.curves[3].control_points, crossing[[0, -1]])


if __name__ == "__main__":
    unittest.main()
