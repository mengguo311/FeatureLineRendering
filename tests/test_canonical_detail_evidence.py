"""Synthetic coverage for the original RGB and depth retention gate."""

from dataclasses import replace
import unittest

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from vec_spline3d_universal.canonical_detail_evidence import CanonicalDetailEvidence
from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


def _camera(name: str, x: float, y_edge: int = 39) -> MultiModalView:
    h, w = 80, 80
    rgb_line = np.zeros((h, w), dtype=bool)
    rgb_line[y_edge, 11:68] = True
    tangents = np.broadcast_to(np.array([1., 0.], dtype=np.float32), (h, w, 2)).copy()
    c2w = np.eye(4)
    c2w[0, 3] = x
    alpha = np.ones((h, w), dtype=np.float32)
    return MultiModalView(
        view_name=name, split="train", width=w, height=h, fx=80., fy=80., cx=39., cy=39.,
        w2c=np.linalg.inv(c2w), c2w=c2w, cam_center=c2w[:3, 3].copy(), alpha=alpha,
        outside_hull_dt=np.zeros_like(alpha), edge_strength=rgb_line.astype(np.float32),
        edge_mask=rgb_line, edge_dt=distance_transform_edt(~rgb_line).astype(np.float32),
        edge_tangent_2d=tangents, skeleton=rgb_line, depth=2.*alpha,
    )


def _gate(views: list[MultiModalView]) -> CanonicalDetailEvidence:
    return CanonicalDetailEvidence(GPUViewFieldEvaluator(views, torch.device("cpu")), pixel_scale=.025)


class TestCanonicalDetailEvidence(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[-.02, 0., 2.], [.02, 0., 2.]])
        self.axis = np.tile([1., 0., 0.], (len(self.points), 1))
        self.views = [_camera(str(i), x) for i, x in enumerate((-.40, 0., .40))]

    def test_rgb_and_measured_depth_on_three_calibrated_rays_are_supported(self):
        gate = _gate(self.views)
        proof = gate.query(self.points, self.axis)
        np.testing.assert_array_equal(proof.support_mask, np.ones((3, 2), bool))
        np.testing.assert_array_equal(proof.match_pixel >= 0, proof.support_mask)
        np.testing.assert_array_equal(proof.match_pixel//80, np.full((3, 2), 39))
        np.testing.assert_array_equal(proof.supported, [True, True])
        self.assertTrue(gate.independent_support(self.points[:1],
                                                (proof.support_mask[:, :1] & proof.support_mask[:, 1:])).item())

    def test_lifts_matched_cells_with_their_own_depth_and_camera_pose(self):
        gate = _gate([_camera(str(i), x, y_edge=40) for i, x in enumerate((-.40, 0., .40))])
        proof = gate.query(self.points, self.axis)
        match_pixels = proof.match_pixel.copy()
        match_pixels[0, 0] = -1
        points = gate.lift_witness_pixels(match_pixels)
        self.assertTrue(np.isnan(points[0, 0]).all())
        np.testing.assert_allclose(points[match_pixels >= 0, 1], .025, atol=1.e-7)
        np.testing.assert_allclose(points[match_pixels >= 0, 2], 2., atol=1.e-7)
        np.testing.assert_allclose(points[:, 1, 0], .025, atol=1.e-7)

    def test_rgb_alignment_alone_cannot_certify_wrong_depth(self):
        gate = _gate(self.views)
        off_surface = self.points - np.array([0., 0., .14])
        self.assertFalse(gate.query(off_surface, self.axis).supported.any())
        vertical = np.tile([0., 1., 0.], (len(self.points), 1))
        self.assertFalse(gate.query(self.points, vertical).supported.any())

    def test_neighbor_color_cannot_borrow_depth_from_proposal_center(self):
        views = [_camera(str(i), x, y_edge=40) for i, x in enumerate((-.40, 0., .40))]
        for view in views:
            view.depth[40] = 2.30
        proof = _gate(views).query(self.points, self.axis)
        self.assertEqual(proof.support_mask.sum(), 0)
        self.assertTrue(np.all(proof.match_pixel == -1))
        self.assertTrue(np.all(np.isposinf(proof.reprojection_distance_px)))

    def test_narrow_search_does_not_explain_a_shifted_image_edge(self):
        points = self.points + np.array([0., .04, 0.])
        gate = _gate(self.views)
        self.assertTrue(gate.query(points, self.axis).supported.all())
        narrow = gate.query(points, self.axis, edge_distance_px=1.2)
        self.assertFalse(narrow.support_mask.any())
        self.assertTrue(np.all(narrow.match_pixel == -1))

    def test_best_pixel_is_selected_after_rgb_tangent_and_depth_gates(self):
        points = np.array([[0., .005, 2.]])
        direction = self.axis[:1]
        views = [_camera(str(i), x, y_edge=40) for i, x in enumerate((-.40, 0., .40))]
        for view in views:
            view.skeleton[38, 11:68] = True
        closest = _gate(views).query(points, direction)
        np.testing.assert_array_equal(closest.match_pixel[:, 0]//80, [40, 40, 40])
        np.testing.assert_allclose(closest.reprojection_distance_px[:, 0], .80, atol=1.e-4)
        # The other raw skeleton cell is admissible only while deciding
        # original correspondence, after this nearer cell fails depth.
        for view in views:
            view.depth[40] = 2.30
        matched = _gate(views).query(points, direction)
        np.testing.assert_array_equal(matched.match_pixel[:, 0]//80, [38, 38, 38])

    def test_near_occluder_and_missing_depth_cannot_vote(self):
        views = [_camera(str(i), x, y_edge=40) for i, x in enumerate((-.40, 0., .40))]
        views[0].depth[39] = 1.70
        views[1] = replace(views[1], depth=None)
        proof = _gate(views).query(self.points, self.axis)
        np.testing.assert_array_equal(proof.support_mask[:, 0], [False, False, True])
        self.assertFalse(proof.supported.any())

    def test_duplicates_or_small_angle_changes_do_not_certify(self):
        views = [_camera(str(i), x) for i, x in enumerate((-.40, -.38, .40))]
        proof = _gate(views).query(self.points, self.axis)
        np.testing.assert_array_equal(proof.supporting_views, [3, 3])
        np.testing.assert_array_equal(proof.independent_views, [2, 2])
        self.assertFalse(proof.supported.any())
        repeated = [self.views[0], self.views[0], self.views[-1]]
        self.assertFalse(_gate(repeated).query(self.points, self.axis).supported.any())

    def test_rejects_a_held_out_view(self):
        with self.assertRaisesRegex(ValueError, "training views"):
            _gate([self.views[0], replace(self.views[1], split="test"), self.views[2]])


if __name__ == "__main__":
    unittest.main()
