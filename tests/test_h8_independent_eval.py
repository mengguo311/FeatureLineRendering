"""Synthetic H8 checks. No external photo, checkpoint or CUDA access."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_h8_independent_eval_matrix as h8


def camera(x=0.):
    pose = np.eye(4)
    pose[0, 3] = x
    return h8.CalibrationOnly("synthetic", "test", 80, 64, 80., 80., 40., 32.,
                              np.linalg.inv(pose), pose, pose[:3, 3])


class IndependentEvalTests(unittest.TestCase):
    def test_color_reference_is_repeatable_and_detector_free(self):
        rgb = np.zeros((64, 80, 3), np.float32)
        rgb[:, :40, 0] = 1.
        rgb[:, 40:, 1] = .2126 / .7152  # luminance matched
        with patch.object(h8.layer, "_get_c2l50_boundary", side_effect=AssertionError), \
                patch.object(h8.layer, "_surface_ink", side_effect=AssertionError):
            first = h8.independent_canny(rgb)
            np.testing.assert_array_equal(first, h8.independent_canny(rgb.copy()))
            self.assertFalse(h8.independent_canny(np.ones_like(rgb)).any())
        self.assertEqual(first.dtype, np.bool_)
        self.assertGreater(first[:, 38:42].sum(), 48)
        self.assertFalse(first[:, :30].any())

    def test_warp_pose_occlusion_and_flicker(self):
        depth = np.full((64, 80), 2., np.float32)
        prev = np.zeros_like(depth, bool)
        prev[12:52, 40] = True
        current = np.roll(prev, -8, axis=1)

        def measure(now, z):
            return h8.warped_consistency(prev, now, depth, z, camera(), camera(.2))

        for key in ("f1", "iou", "precision", "recall"):
            self.assertEqual(measure(current, depth)[key], 1.)
        noisy = current | (np.random.default_rng(8).random(prev.shape) < .07)
        self.assertLess(measure(noisy, depth)["f1"], .5)
        occluded = depth.copy()
        occluded[10:30] = 1.
        self.assertEqual(measure(current, occluded)["reference"], 22)
        self.assertEqual(measure(current, occluded)["f1"], 1.)

    def test_svg_filled_quadratic_stroke_and_opacity(self):
        data = b'''<svg xmlns="http://www.w3.org/2000/svg" width="48" height="40">
        <rect width="48" height="40" fill="#eee"/>
        <g id="layer"><path d="M 8 8 Q 20 8 32 8 L 32 16 L 8 16 Z" fill="#000000"/>
        <path d="M 8 26 L 32 26" stroke="#000000" stroke-opacity="0.5" stroke-width="2"/>
        <circle cx="38" cy="32" r="2" fill="#000" fill-opacity="0.1"/></g></svg>'''
        rgb = h8.rasterize_svg(data, (40, 48))
        self.assertTrue(120 < rgb[26, 20, 0] < 140)
        self.assertTrue(220 < rgb[32, 38, 0] < 240)
        ref = np.zeros((40, 48), bool)
        ref[8:16, 8:32] = ref[25:27, 8:32] = True
        pred = rgb.mean(axis=2) <= 255 * .76
        row = h8.agreement(pred, ref)
        self.assertGreater(row["exact_iou"], .96)
        self.assertEqual(row["f1"], 1.)
        self.assertLess(h8.agreement(pred, np.roll(ref, 4, axis=0))["f1"], .75)

    def test_calibration_only_extraction(self):
        class Poison:
            def __getattr__(self, name):
                if name in ("rgb", "edge_mask", "edge_dt", "alpha", "depth"):
                    raise AssertionError("Held-out field read: " + name)
                return getattr(camera(), name)

        cam = h8.CalibrationOnly.from_pose(Poison())
        self.assertFalse(hasattr(cam, "rgb"))
        depth = np.full((64, 80), 2., np.float32)
        normal = np.zeros((64, 80, 3), np.float32)
        normal[..., 2] = -1.
        geom = SimpleNamespace(depth=depth, depth_jump=depth*0, alpha=depth*.5, normal_world=normal)
        rgb = np.zeros_like(normal)
        rgb[:, 40:] = 1.

        def fake_detector(_, rendered, u, v):
            np.testing.assert_array_equal(rendered, rgb)
            return rendered[..., 0], rendered

        with patch.object(h8.layer, "_get_c2l50_boundary", return_value=object()), \
                patch.object(h8.layer, "_surface_ink", fake_detector):
            for mode in ("h7", "verified", "competitive"):
                cfg = h8.layer.ImageSpaceLineConfig(selection_mode=mode)
                res = h8.layer.extract_depth_coupled_image_space_lines(cam, geom, rgb, [], config=cfg)
                np.testing.assert_array_equal(res.soft_detail_ink, rgb[..., 0])

    def test_overlapping_origins_are_counted_once(self):
        masks = {k: np.zeros((4, 4), bool) for k in h8.ORIGINS}
        masks["static_g1"][0, :2] = True
        masks["dynamic_horizon"][0, 1:3] = True
        masks[h8.H7] = masks["static_g1"] | masks["dynamic_horizon"]
        result = h8.drums_audit(masks, np.ones((4, 4), bool), masks["static_g1"])
        self.assertEqual(result["union"], dict(total=3, foreground=2, empty=1))
        self.assertEqual(result["disjoint_combinations"]["static_g1+dynamic_horizon"]["total"], 1)
