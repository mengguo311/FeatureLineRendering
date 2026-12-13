"""Observation-only Stage 6 and continuous, shared detail ink."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from scripts.run_h8_independent_eval_matrix import agreement
from scripts.run_h9_audit import on_white
from tests.test_fragment_purifier import _make_line, _make_train_view, _StubEvidence
from tests.test_observed_track_refinement import graph, Evidence
from vec_spline3d_universal.detail_ink_calibration import calibrate_detail
from vec_spline3d_universal.direct_radegs_builder import _extract_subpixel_2d_chains
from vec_spline3d_universal.fragment_purifier import purify_observed_stage6
from vec_spline3d_universal.image_space_line_layer import ImageSpaceLineConfig
from vec_spline3d_universal.npr_layered_renderer import export_layered_npr_svg, render_plan_ink, plan_ink_mask
from vec_spline3d_universal.npr_stroke_physics import ViewStrokePlan
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.observed_track_refinement import refine_observation_tracks
from vec_spline3d_universal.schema import CurveNetwork3D, JunctionNode
from vec_spline3d_universal.soft_ink_vectorizer import vectorize_soft_detail_ink


def trace(ink, **kwargs):
    return vectorize_soft_detail_ink(ink, oriented=True, **kwargs)


class StageH11A(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.indices((90, 100), dtype=np.float32)

    def test_shifted_gaussian_peak(self):
        for center in (40.31, 39.69):
            ridge = np.exp(-.5*((self.y-center)/1.25)**2)
            view = SimpleNamespace(skeleton=self.y == 40, edge_strength=ridge, depth=np.ones_like(ridge),
                                   alpha=np.ones_like(ridge), depth_jump=None)
            (uv, _), = _extract_subpixel_2d_chains(view)
            self.assertLess(abs(uv[:, 1]-center).max(), .05)

    def test_no_guides_and_duplicate_suppression(self):
        views = [_make_train_view(i, a) for i, a in enumerate((-35, -22, -10, 0, 10, 22, 35, 48))]
        bundle = SimpleNamespace(train_views=views, eval_views=[], median_pixel_scale=.01)
        ev = _StubEvidence(views)
        ev.independent_support = lambda points, mask: np.zeros(len(points), bool)
        curves = {0: _make_line(0, [-.12, 0., 0.], [.12, 0., 0.], 0, 1),
                  1: _make_line(1, [-.08, 0., .012], [.07, 0., .012], 2, 3)}
        nodes = {i: JunctionNode(i, point.copy()) for i, point in enumerate(
            np.vstack([c.control_points for c in curves.values()]))}
        net = CurveNetwork3D("synthetic", curves=curves, nodes=nodes)
        net.rebuild_node_incidence()
        with patch("vec_spline3d_universal.fragment_purifier.CanonicalDetailEvidence", return_value=ev), \
             patch("vec_spline3d_universal.fragment_purifier._install_observation_fitted_guides",
                   side_effect=AssertionError("guide generation")):
            out, stats = purify_observed_stage6(net, bundle, ev.evaluator)
        self.assertEqual(stats["guide_installation"]["installed_guides"], 0)
        self.assertEqual(stats["purification"]["retired_band_duplicates"], 1)
        self.assertEqual(list(out.curves), [0])
        self.assertEqual(len(net.curves), 2)
        bundle.eval_views = views[:1]
        with self.assertRaises(ValueError):
            purify_observed_stage6(net, bundle, ev.evaluator)
        cfg = ImageSpaceLineConfig.h11()
        self.assertFalse(cfg.promote_architectural_frames)
        self.assertEqual(cfg.selection_mode, "verified")

    def test_bounded_local_track(self):
        net = graph([(0., 12., 0.)])
        tips = net.curves[0].control_points.copy()
        stats = refine_observation_tracks(net, Evidence(), 1., allow_partial=True, observation_only=True)
        self.assertEqual(stats["reference_types"], {"LOCAL": 1})
        self.assertEqual(stats["accepted_replacements"], 1)
        self.assertLessEqual(stats["replacement_receipts"][0]["maximum_shift_scene_px"], .65)
        np.testing.assert_array_equal(net.curves[0].control_points[[0, -1]], tips)

    def test_continuous_curve(self):
        ridge = np.exp(-.5*((self.y-40-11*np.sin(self.x/15))/.95)**2)
        stroke, = trace(ridge)
        x, y = stroke.uv.T
        self.assertGreater(np.ptp(x), 96.)
        self.assertLess(abs(y-40-11*np.sin(x/15)).max(), .45)

    def test_narrow_diagonal_and_oblique_loop(self):
        ridge = np.exp(-.5*((self.y-50-15*np.sin(self.x/15))/.55)**2)
        stroke, = trace(ridge)
        self.assertGreater(np.ptp(stroke.uv[:, 0]), 96.)
        loop = np.exp(-.5*((np.hypot(self.x-40.25, self.y-40.35)-8)/.55)**2)
        ring, = trace(loop)
        self.assertTrue(ring.is_closed)

    def test_hysteresis_rejects_isolated_noise(self):
        ink = np.zeros_like(self.x)
        ink[40, 20:35] = .17
        ink[23, 40:43] = .19
        self.assertEqual(trace(ink), [])
        ink[40, 20:22] = .5
        stroke, = trace(ink)
        self.assertGreater(np.ptp(stroke.uv[:, 0]), 12)

    def test_small_loop(self):
        ring = np.exp(-.5*((np.hypot(self.x-40, self.y-40)-5)/.85)**2)
        stroke, = trace(ring)
        self.assertTrue(stroke.is_closed)
        np.testing.assert_array_equal(stroke.uv[0], stroke.uv[-1])

    def test_depth_cliff_and_midpoint(self):
        ridge = np.exp(-.5*((self.y-40)/.9)**2)
        ridge[:, 48:50] *= .09
        self.assertEqual(len(trace(ridge)), 1)
        for cliff in (self.x >= 49, self.x == 49):
            strokes = trace(ridge, depth=1.+cliff.astype(np.float32))
            self.assertEqual(len(strokes), 2)
            for r in strokes:
                self.assertLess(np.ptp(r.uv[:, 0]), 52)
        ridge[:, 48:50] = 0.
        self.assertEqual(len(trace(ridge)), 2)

    def test_corner_and_t(self):
        ink = np.zeros_like(self.x)
        ink[40, 10:71] = ink[40:80, 70] = ink[40:75, 45] = .9
        strokes = trace(ink)
        self.assertEqual(len(strokes), 3)
        tips = np.vstack([r.uv[[0, -1]] for r in strokes])
        self.assertEqual((np.linalg.norm(tips-[70, 40], axis=1) < .35).sum(), 2)
        self.assertLess(np.linalg.norm(tips-[45, 40], axis=1).min(), .6)

    def test_darkness_and_noise(self):
        rgb = np.array([[.11, .2, .24], [.11, .2, .24], [1., 1., 1.]])
        target, alpha, width = calibrate_detail([.48, .19, np.inf], [.94, .06, np.nan], [.05, .85, 1.],
                                                rgb, [1.3, 1.1, np.nan])
        self.assertTrue(np.isfinite([target, alpha, width]).all())
        self.assertGreater(target[0], .33)
        self.assertAlmostEqual(alpha[0]*(1-rgb[0].mean())*.69*width[0], target[0], places=5)
        self.assertLess(target[1], .05)
        self.assertTrue((alpha <= .96).all())

    def test_vector_parity(self):
        ink = np.exp(-.5*((self.y-40-11*np.sin(self.x/15))/.95)**2)
        spec = get_npr_style_preset("arch_pen_wash")
        plan = ViewStrokePlan("synthetic", "train", spec.name, 100, 90, soft_detail_ink=ink,
                              soft_detail_opacity=.86, soft_detail_ribbons=trace(ink), h11_detail_mode=True)
        mask = plan_ink_mask(render_plan_ink(plan))
        self.assertGreater(mask.sum(), 90)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.svg"
            export_layered_npr_svg(path, plan, spec, allowed_root=tmp)
            self.assertFalse(ET.parse(path).findall(".//{*}image"))
            if find_spec("resvg_py") is not None:
                exported = on_white(path)
            else:
                # Exercise the XML round trip on installations without the
                # optional independent scorer. The audit always requires resvg.
                from vec_spline3d_universal.vector_raster import composite_vectors

                root = ET.parse(path).getroot()
                root.remove(root.find("./{*}rect[@id='PAPER_BACKGROUND']"))
                exported = composite_vectors(ET.tostring(root), np.ones((90, 100, 3), np.float32))
            stats = agreement(mask, plan_ink_mask(exported))
            self.assertGreaterEqual(stats["f1"], .99)
            self.assertGreaterEqual(stats["exact_iou"], .90)
