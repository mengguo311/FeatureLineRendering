from __future__ import annotations

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from scipy.spatial import cKDTree

from vec_spline3d_universal.image_space_line_layer import (
    ImageSpaceLineConfig, _joint_bilateral, _sample_points, extract_depth_coupled_image_space_lines as extract,
    project_3d_backbone_polylines, prune_network_to_g1_g2_backbone,
    rasterize_image_space_strokes_mask,
)
from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.radegs_backend import RaDeGeometryBuffer, compute_rade_depth_jump
from vec_spline3d_universal.schema import (
    COLE_GRADES, CurveNetwork3D, GeometricCarrierSpec, JunctionNode, ParametricCurvePrimitive,
    RibbonGeometry, StrokeCalibrationSpec,
)


def scene(h=64, w=120):
    blank = np.zeros((h, w), np.float32)
    pose = np.eye(4)
    pose[:3, 3] = [3, -2, 1]
    angle = .32
    pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    view = MultiModalView("held-out", "test", w, h, w, w, w/2, h/2, np.linalg.inv(pose),
                          pose, pose[:3, 3], blank, blank, blank, blank, blank,
                          np.zeros((h, w, 2), np.float32))
    depth = np.full((h, w), 2., np.float32)
    depth[:, w//4:] = 3.2
    alpha = np.ones_like(depth)
    normal = np.zeros((h, w, 3), np.float32)
    normal[..., 2] = -1
    geom = RaDeGeometryBuffer(depth, depth, depth, depth, alpha, normal, normal, blank,
                              compute_rade_depth_jump(depth, alpha))
    rgb = np.full_like(normal, .2)
    rgb[:, w//3:w//2] = [1, 0, 0]
    rgb[:, w//2:2*w//3] = [0, 1, 0]
    rgb[:, 3*w//4:4*w//5] = .56
    rgb[:, 4*w//5:] = .98
    return view, geom, rgb


def line(k, grade, role="PRIMARY"):
    return ParametricCurvePrimitive(k, "LINE_3D", np.array([[0., 0., 2.], [.5, 0., 2.]]),
                                    np.array([0., 0., 1., 1.]), 1, k, k + 1, role=role,
                                    ribbon=RibbonGeometry("DIHEDRAL_CREASE", np.array([[0., 0., -1.]]*2),
                                                          cole_grade=grade) if grade else None)


class StageH0Tests(unittest.TestCase):
    def test_sample_points_matches_remap(self):
        x = np.array([-3.7, 0., .19, 1.015625, 2.983, 4., 8.2], np.float32)
        y = np.array([1.78, -2., 2.91, 1.61, -.4, 3., 7.], np.float32)
        rng = np.random.default_rng(219)
        for shape in ((4, 5), (4, 5, 3)):
            for dtype in (np.float32, np.uint8, np.uint16):
                with self.subTest(shape=shape, dtype=dtype):
                    field = (rng.random(shape) if dtype == np.float32 else rng.integers(256, size=shape)).astype(dtype)
                    expected = cv2.remap(field, x[:, None], y[:, None], cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)[:, 0]
                    np.testing.assert_allclose(_sample_points(field, x, y), expected, rtol=0, atol=1e-5)

    def test_prune_network_to_g1_g2_backbone(self):
        curves = [line(i, grade) for i, grade in enumerate(COLE_GRADES)]
        curves += [line(5, None), line(6, None, "STRUCTURAL"), line(7, None, "BRIDGE")]
        net = CurveNetwork3D("fixture", {c.curve_id: c for c in curves},
                             {i: JunctionNode(i, np.zeros(3)) for i in range(9)},
                             {i: GeometricCarrierSpec(i, "LINE_3D", np.zeros(3), np.ones(3),
                                                      member_curve_ids=ids)
                              for i, ids in enumerate(([0, 1, 2], [3, 4]))},
                             metadata={"nested": []}, stroke_calibration=StrokeCalibrationSpec(),
                             planar_patches=[{}], coaxial_families=[{}])
        pruned, stats = prune_network_to_g1_g2_backbone(net)
        self.assertEqual(stats, dict(before_curves=8, after_g1_g2_curves=4, kept_g1_curves=2,
                                     kept_g2_curves=2, dropped_g3_curves=1, dropped_g4_curves=1,
                                     dropped_g5_curves=1, dropped_total_curves=4, dropped_total_pct=50.))
        self.assertEqual(pruned.metadata["g1_g2_backbone_pruning"], stats)
        self.assertEqual(set(pruned.curves), {0, 1, 5, 6})
        self.assertEqual(set(pruned.nodes), {0, 1, 2, 5, 6, 7})
        self.assertEqual(pruned.nodes[1].incident, [(0, 1), (1, 0)])
        self.assertEqual(list(pruned.carriers), [0])
        self.assertEqual(pruned.carriers[0].member_curve_ids, [0, 1])
        self.assertEqual(net.carriers[0].member_curve_ids, [0, 1, 2])
        self.assertEqual(net.nodes[1].incident, [])
        for key in ("metadata", "stroke_calibration", "planar_patches", "coaxial_families"):
            self.assertIsNot(getattr(pruned, key), getattr(net, key))
        pruned.curves[0].control_points[:] = 999
        self.assertFalse((net.curves[0].control_points == 999).any())

    def test_strict_zero_held_out_leakage(self):
        view, geom, rgb = scene()
        first = extract(view, geom, rgb, []).strokes
        self.assertTrue(first)
        view.rgb = np.full_like(rgb, np.nan)
        view.edge_mask = np.ones_like(geom.depth, bool)
        view.edge_dt = np.zeros_like(geom.depth)
        view.edge_strength = np.ones_like(geom.depth)
        class CalibrationOnly:
            def __getattr__(self, name):
                if name in {"fx", "fy", "cx", "cy", "c2w", "w2c", "cam_center"}:
                    return getattr(view, name)
                raise AssertionError(name)
        for camera in (view, CalibrationOnly()):
            second = extract(camera, geom, rgb, []).strokes
            self.assertEqual(len(first), len(second))
            for a, b in zip(first, second):
                self.assertEqual((a.phase_seed, a.layer), (b.phase_seed, b.layer))
                for key in ("uv", "depth", "pts_3d", "normals_3d", "darker_rgb"):
                    np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def test_depth_consistent_mutual_exclusion(self):
        view, geom, rgb = scene()
        rgb[:, :60] = [1, 0, 0]
        rgb[:, 60:] = [0, 1, 0]
        geom.depth_jump.fill(0)
        uv = np.array([[60., 0.], [60., 63.]])
        geom.depth.fill(2.)
        result = extract(view, geom, rgb, [(uv, np.array([2., 2.]))])
        self.assertFalse(result.strokes)
        geom.depth.fill(3.2)
        crossing = np.array([[0., 32.], [119., 32.]])
        result = extract(view, geom, rgb, [(crossing, np.array([1.4, 1.4]))])
        self.assertEqual(len(result.strokes), 1)
        self.assertGreater(np.ptp(result.strokes[0].uv[:, 1]), 58)
        np.testing.assert_allclose(result.strokes[0].depth, 3.2)

    def test_foreground_core_depth_culls_distant_background(self):
        view, geom, rgb = scene()
        tree = cKDTree([view.cam_center + [0., 0., 30.]])
        for n in (1, 16):
            hr = SimpleNamespace(core_net_tree=tree, net=SimpleNamespace(curves=range(n)), p_med=.01)
            result = extract(view, geom, rgb, [], hr)
            self.assertFalse(result.strokes)
            self.assertFalse(result.fg_core_mask.any())

    def test_multi_channel_depth_geom_flow_appearance_and_specular(self):
        view, geom, rgb = scene()
        strokes = extract(view, geom, rgb, []).strokes
        self.assertEqual({s.layer for s in strokes},
                         {"IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE", "IS_SPECULAR_ACCENT"})
        for s in strokes:
            self.assertLess(np.ptp(s.depth), 1e-6)
            cam = s.pts_3d @ view.w2c[:3, :3].T + view.w2c[:3, 3]
            np.testing.assert_allclose(cam[:, 2], s.depth)
            np.testing.assert_allclose(cam[:, :2] / s.depth[:, None] * view.fx + [view.cx, view.cy],
                                       s.uv, atol=1e-10)
            np.testing.assert_allclose(np.linalg.norm(s.normals_3d, axis=1), 1.)
            if s.layer == "IS_DEPTH_GEOM":
                np.testing.assert_allclose(s.depth, 2.)
                self.assertLess(np.max(abs(s.uv[:, 0] - 30)), 2.)
            if s.layer == "IS_SPECULAR_ACCENT":
                np.testing.assert_allclose(s.darker_rgb, .56, atol=1e-5)
        mask = rasterize_image_space_strokes_mask(strokes, *geom.depth.shape)
        self.assertTrue(mask[32, 59:61].any())
        no_accent = extract(view, geom, rgb, [], config=ImageSpaceLineConfig(enable_specular_accent=False))
        self.assertNotIn("IS_SPECULAR_ACCENT", {s.layer for s in no_accent.strokes})

    def test_normal_fold_without_sh(self):
        view, geom, _ = scene()
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        geom.normal_world[:, 60:] = [1, 0, 0]
        strokes = extract(view, geom, None, []).strokes
        self.assertEqual(len(strokes), 1)
        self.assertLess(np.max(abs(strokes[0].uv[:, 0] - 60)), 2.)

    def test_projection_and_interpolated_nearest_depth(self):
        view, geom, _ = scene()
        net = CurveNetwork3D("test", {k: line(k, g) for k, g in enumerate(COLE_GRADES)})
        view.cam_center = np.zeros(3)
        view.w2c = view.c2w = np.eye(4)
        hr = Mock(p_med=.02)
        hr.filter_static_bank_for_view.side_effect = lambda bank, *_: bank
        hr.extract_dynamic_horizon_gaussians.return_value = ({}, [line(9, COLE_GRADES[0])])
        lines = project_3d_backbone_polylines(net, hr, view, geom, None)
        # The two coincident static strokes share one path after parallel NMS.
        self.assertEqual(len(lines), 2)
        self.assertTrue(hr.extract_dynamic_horizon_gaussians.call_args.args[2][32, 66])
        lines.append((np.array([[60, 32], [80, 32]]), np.array([1., 3.])))
        result = extract(view, geom, None, lines)
        np.testing.assert_allclose(result.backbone_depth_buf[32, 60:71], np.linspace(1, 2, 11))
        self.assertTrue(np.isinf(result.backbone_depth_buf[0, 0]))

    def test_dynamic_suggestive_and_visibility_gaps(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        curve = line(0, COLE_GRADES[2])
        hr = Mock(p_med=.1, net=CurveNetwork3D("fixture"),
                  core_net_tree=cKDTree([[0., 0., 2.]]))
        hr.extract_dynamic_suggestive_contours.return_value = [curve]
        # Only the middle of the fitted suggestive curve conflicts with the backbone.
        bar = (np.array([[74., 0.], [74., 63.]]), np.array([2., 2.]))
        result_unsnapped = extract(view, geom, None, [bar], hr, config=ImageSpaceLineConfig(enable_bidirectional_snap=False))
        self.assertTrue(hr.extract_dynamic_suggestive_contours.call_args.args[2][32, 74])
        self.assertEqual(len(result_unsnapped.strokes), 2)
        self.assertTrue(all(s.layer == "IS_DEPTH_GEOM" for s in result_unsnapped.strokes))
        mask_unsnapped = rasterize_image_space_strokes_mask(result_unsnapped.strokes, *geom.depth.shape)
        self.assertTrue(mask_unsnapped[32, 65] and mask_unsnapped[32, 85])
        self.assertFalse(mask_unsnapped[32, 74])
        # With H1 bidirectional endpoint welding enabled, both halves weld cleanly to x=74.
        result_welded = extract(view, geom, None, [bar], hr)
        self.assertEqual(result_welded.stats["snapped_endpoints_to_3d"], 2)
        mask_welded = rasterize_image_space_strokes_mask(result_welded.strokes, *geom.depth.shape)
        self.assertTrue(mask_welded[32, 74])

    def test_backbone_raster_clipping_and_occlusion_gaps(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        curve = line(0, COLE_GRADES[0])
        net = CurveNetwork3D("test", {0: curve})
        hr = Mock(p_med=.01)
        hr.extract_dynamic_horizon_gaussians.return_value = ({}, [])
        def cull(bank, *_):
            visible = np.abs(bank["means"][:, 0] - .25) > .06
            return {k: v[visible] for k, v in bank.items()}
        hr.filter_static_bank_for_view.side_effect = cull
        lines = project_3d_backbone_polylines(net, hr, view, geom, None)
        self.assertEqual(len(lines), 2)
        lines.append((np.array([[-1000., 2.], [1000., 2.]]), np.array([1., 3.])))
        result = extract(view, geom, None, lines)
        self.assertFalse(result.backbone_cov_mask[32, 75])
        self.assertTrue(result.backbone_cov_mask[2].all())
        self.assertAlmostEqual(result.backbone_depth_buf[2, 0], 2., places=3)

    def test_bilateral_matches_valid_depth_weighted_stencil(self):
        rng = np.random.default_rng(34)
        z = np.full((52, 64), 2., np.float32)
        z[:, 32:] = 3.
        valid = np.ones(z.shape, bool)
        valid[22, 30] = False
        for sparse in (True, False):
            lab = np.full((*z.shape, 3), .5, np.float32)
            if not sparse:
                lab += rng.normal(0, .05, lab.shape).astype(np.float32)
            lab[22, 32] += .10
            result = _joint_bilateral(lab, z, valid)
            for y, x in ((22, 31), (22, 32), (48, 30), (51, 63), (0, 0)):
                samples, weights = [], []
                for ny in range(max(0, y-2), min(y+3, z.shape[0])):
                    for nx in range(max(0, x-2), min(x+3, z.shape[1])):
                        if valid[ny, nx]:
                            spatial = ((ny-y)**2 + (nx-x)**2) / (2 * 1.4**2)
                            depth = ((z[ny, nx]-z[y, x]) / (.015 * z[y, x]))**2
                            color = np.sum((lab[ny, nx]-lab[y, x])**2) / (2 * .14**2)
                            samples.append(lab[ny, nx])
                            weights.append(np.exp(-spatial-depth-color))
                expected = np.average(samples, weights=weights, axis=0)
                np.testing.assert_allclose(result[y, x], expected, atol=2e-6)

    def test_performance_real_resolution(self):
        view, geom, rgb = scene(581, 777)
        grain = np.random.default_rng(42).normal(0., .007, rgb.shape).astype(np.float32)
        rgb = np.clip(rgb + grain, 0., 1.)
        bar = (np.array([[0., 300.], [776., 300.]]), np.array([1.4, 1.4]))
        start = time.perf_counter()
        result = extract(view, geom, rgb, [bar])
        duration = time.perf_counter() - start
        self.assertEqual(len({s.layer for s in result.strokes}), 3)
        self.assertLess(duration, 1.)
