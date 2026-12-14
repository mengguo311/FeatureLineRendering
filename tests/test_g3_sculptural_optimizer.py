"""Regression tests for the two-scale classifier, sculptural strokes and view contours."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial import cKDTree

from tests.test_g2_wireframe_optimizer import TrainingField, line
from tests.test_personalized_npr_renderer import _DummyHorizonRenderer, _make_camera_view, _make_flat_geom_buffer
from vec_spline3d_universal.npr_stroke_physics import NetworkSurfaceCues, evaluate_view_stroke_plan
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from tests.test_universal_pipeline import _make_synthetic_bundle
from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories
from vec_spline3d_universal.g2_wireframe_optimizer import G2, G3
from vec_spline3d_universal.g3_sculptural_optimizer import optimize_g3_sculptural_curves
from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.radegs_backend import RaDeGeometryBuffer, compute_rade_depth_jump
from vec_spline3d_universal.schema import CurveNetwork3D, StrokeCalibrationSpec
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


class TestSculpturalCurves(unittest.TestCase):
    def test_surfel_dihedral_at_two_scales(self):
        for ridge, albedo, grade in (
            ("narrow", .01, "G5_SHADING_MICRODETAIL"), ("narrow", .15, "G4_MATERIAL_ALBEDO"),
            ("two_bumps", .01, "G5_SHADING_MICRODETAIL"), ("wide", .01, G3),
        ):
            curve = line(1, (-.22, 0.), (.22, 0.), G3)
            curve.ribbon.albedo_contrast = albedo
            curve.ribbon.photometric_stationarity = .9
            bundle = _make_synthetic_bundle([curve.control_points])
            ev = GPUViewFieldEvaluator(bundle.train_views, device=torch.device("cpu"))
            net = CurveNetwork3D("field", curves={1: curve})
            x, y = np.meshgrid(np.arange(-23., 24., .5), np.arange(-12., 12., .5))
            angles = np.sign(y) * np.radians(11.)
            if ridge == "narrow":
                angles[abs(y) > 5.] = 0.
            elif ridge == "two_bumps":
                # Just the last two of the seven wide samples see a dihedral.
                angles[(abs(y) > 5.) & (x < 9.)] = 0.
            xyz = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3) * bundle.median_pixel_scale
            normals = np.stack((np.zeros_like(y), np.sin(angles), np.cos(angles)), axis=-1).reshape(-1, 3)
            field = (cKDTree(xyz), xyz, normals, np.ones(len(xyz)))
            with patch("vec_spline3d_universal.cole_line_taxonomy._build_planar_disk_surfel_field",
                       return_value=field):
                stats = classify_cole_line_categories(net, bundle, ev, torch.device("cpu"))
            self.assertAlmostEqual(curve.ribbon.planar_dihedral_deg, 22., places=1)
            self.assertEqual(stats["micro_bump_demoted_from_g3"], int(ridge != "wide"))
            self.assertEqual(curve.ribbon.cole_grade, grade)

    def test_table_rim_requires_geometric_turn(self):
        for dihedral, contact in ((5.0, False), (20.0, True)):
            with self.subTest(dihedral=dihedral):
                curve = line(1, (-.22, 0.), (.22, 0.), G3)
                curve.ribbon.control_normals[:] = [0., 1., 0.]
                curve.ribbon.albedo_contrast = .25
                curve.ribbon.photometric_stationarity = .9
                bundle = _make_synthetic_bundle([curve.control_points])
                ev = GPUViewFieldEvaluator(bundle.train_views, device=torch.device("cpu"))
                net = CurveNetwork3D("table", curves={1: curve})
                x, y = np.meshgrid(np.arange(-22., 23.), np.arange(-12., 13.))
                table = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
                # Overhang on one side of the stroke triggers the rim test.
                rim = np.column_stack((x[0], np.full(x.shape[1], 6.), np.full(x.shape[1], 7.5)))
                xyz = np.vstack((table, rim)) * bundle.median_pixel_scale
                angle = np.sign(xyz[:, 1]) * np.radians(dihedral / 2.)
                normals = np.column_stack((np.zeros(len(xyz)), np.sin(angle), np.cos(angle)))
                field = (cKDTree(xyz), xyz, normals, np.ones(len(xyz)))
                module = "vec_spline3d_universal.cole_line_taxonomy"
                planes = [(np.zeros(3), np.array([0., 0., 1.]))]
                with patch(module + "._build_planar_disk_surfel_field", return_value=field), patch(
                    module + "._find_object_support_planes", return_value=planes
                ):
                    classify_cole_line_categories(net, bundle, ev, torch.device("cpu"))
                self.assertAlmostEqual(curve.ribbon.planar_dihedral_deg, dihedral, places=1)
                self.assertEqual(curve.ribbon.is_support_contact, contact)
                if not contact:
                    self.assertEqual(curve.ribbon.cole_grade, "G4_MATERIAL_ALBEDO")

    def optimize(self, curves, ev, detail=None):
        net = CurveNetwork3D("tracks", curves={c.curve_id: c for c in curves})
        bundle = SimpleNamespace(train_views=ev.views, median_pixel_scale=1.)
        return net, optimize_g3_sculptural_curves(net, bundle, ev, torch.device("cpu"), detail_evaluator=detail)

    def test_merge_absorb_anchor_and_demote(self):
        curves = [
            line(0, (0, 0), (16, 0), G3), line(1, (17, 0), (32, 1), G3),
            line(2, (38, 1), (54, 2), G3), line(3, (2, 2), (13, 2), G3),
            line(4, (0, 40), (4, 40), G3), line(5, (0, 60), (4, 60), G3, "CANONICAL_COAXIAL_ARC"),
            line(6, (0, 75), (4, 75), G3), line(7, (6, 69), (6, 89), G2),
        ]

        class Field(TrainingField):
            def query_points(self, pts, **kwargs):
                values = super().query_points(pts, **kwargs)
                values["tang_edge_support_cnt"][pts[:, 1] > 30.] = 0
                return values

        anchor = curves[5].control_points.copy()
        net, stats = self.optimize(curves, Field())
        self.assertEqual(stats["absorbed_parallel_g3"], 1)
        self.assertEqual(stats["chained_g3_arcs"], 2)
        self.assertEqual(stats["bridged_g3_gaps"], 1)
        self.assertEqual(stats["demoted_g3_ticks_to_g5"], 1)
        self.assertEqual(net.curves[4].ribbon.cole_grade, "G5_SHADING_MICRODETAIL")
        self.assertLessEqual(net.curves[4].ribbon.cole_salience, .28)
        np.testing.assert_array_equal(net.curves[5].control_points, anchor)
        self.assertEqual(net.curves[5].ribbon.cole_grade, G3)
        self.assertEqual(net.curves[6].ribbon.cole_grade, G3)
        np.testing.assert_array_equal(net.curves[0].control_points[[0, -1]], [[0, 0, 0], [54, 2, 0]])

    def test_isolated_albedo_tick_keeps_geometry(self):
        tick = line(1, (0, 0), (5, 0), G3)
        tick.ribbon.planar_dihedral_deg = 22.
        tick.ribbon.albedo_contrast = .085
        tick.ribbon.photometric_stationarity = .30
        tick.ribbon.cole_salience = .8
        points = tick.control_points.copy()
        net, stats = self.optimize([tick], TrainingField())
        np.testing.assert_array_equal(net.curves[1].control_points, points)
        self.assertEqual(tick.ribbon.cole_grade, "G4_MATERIAL_ALBEDO")
        self.assertEqual(tick.ribbon.cole_category, "MATERIAL_ALBEDO_EDGE")
        self.assertEqual(tick.ribbon.cole_salience, .54)
        self.assertEqual(stats["regraded_g3_ticks_to_g4"], 1)
        self.assertEqual(stats["demoted_g3_ticks_to_g5"], 0)
        self.assertEqual(stats["after_g3_curves"], 0)

    def test_isolated_tick_g5_thresholds(self):
        for length, support, stationarity, demoted in (
            (5.8, .35, .9, True), (5., .35, .9, True), (5., 1., .29, True),
            (5.8, 1., .9, False), (6., .35, .9, False),
        ):
            with self.subTest(length=length, support=support, stationarity=stationarity):
                tick = line(1, (0, 0), (length, 0), G3)
                tick.ribbon.planar_dihedral_deg = 20.
                tick.ribbon.albedo_contrast = .12
                tick.ribbon.photometric_stationarity = stationarity
                _, stats = self.optimize([tick], TrainingField(support))
                self.assertEqual(stats["demoted_g3_ticks_to_g5"], int(demoted))
                self.assertEqual(tick.ribbon.cole_grade, "G5_SHADING_MICRODETAIL" if demoted else G3)

    def test_broken_reversed_circular_arcs(self):
        curves = []
        for i, angles in enumerate(([0., 20., 40.], [84., 64., 44.])):
            angle = np.radians(angles)
            c = line(i, (0, 0), (1, 0), G3)
            c.primitive_type = "ARC_3D"
            c.degree = 2
            c.knots = np.array([0., 0., 0., 1., 1., 1.])
            c.control_points = 40.*np.column_stack((np.cos(angle), np.sin(angle), np.zeros(3)))
            c.ribbon.control_normals = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(3)))
            c.ribbon.planar_dihedral_deg = 22.
            curves.append(c)
        exterior_normals = [c.ribbon.control_normals[0].copy() for c in curves]
        net, stats = self.optimize(curves, TrainingField())
        self.assertEqual(stats["bridged_g3_gaps"], 1)
        merged = net.curves[0]
        self.assertEqual(merged.primitive_type, "ARC_3D")
        self.assertEqual(merged.ribbon.cole_category, "RIDGE_VALLEY_SUGGESTIVE")
        self.assertAlmostEqual(merged.ribbon.planar_dihedral_deg, 22.)
        np.testing.assert_allclose(merged.ribbon.control_normals[[0, -1]], exterior_normals)
        np.testing.assert_allclose(np.linalg.norm(merged.ribbon.control_normals, axis=1), 1.)

    def test_gap_requires_training_evidence_and_unique_continuation(self):
        for detail in [TrainingField(.23, 0), TrainingField(1, .081)]:
            curves = [line(1, (0, 0), (20, 0), G3), line(2, (24, 0), (50, 1), G3)]
            _, stats = self.optimize(curves, TrainingField(), detail)
            self.assertEqual(stats["chained_g3_arcs"], 0)
        curves = [line(1, (-20, 0), (0, 0), G3), line(2, (0, 0), (20, 8), G3),
                  line(3, (0, 0), (20, -8), G3)]
        _, stats = self.optimize(curves, TrainingField())
        self.assertEqual(stats["chained_g3_arcs"], 0)

    def test_held_out_rejected_before_query(self):
        bad = TrainingField()
        bad.views[0].split = "test"
        for ev, detail in [(TrainingField(), bad), (bad, None)]:
            with self.assertRaises(ValueError):
                self.optimize([], ev, detail)
        self.assertFalse(bad.queries)

    def test_npr_draws_cached_suggestive_with_only_g3_enabled(self):
        ridge = line(1900000, (-.3, 0.), (.3, 0.), G3, role="DYNAMIC_SUGGESTIVE")
        ridge.ribbon.cole_category = "RIDGE_VALLEY_SUGGESTIVE"
        ridge.ribbon.cole_salience = .64
        style = get_npr_style_preset("arch_pen_wash")
        for category, rule in style.level_rules.items():
            rule.enabled = category == ridge.ribbon.cole_category
        cues = NetworkSurfaceCues(.01, np.array([0., 0., 1.]), [], [], [], [])
        plan = evaluate_view_stroke_plan(
            CurveNetwork3D("renderer"), [], cues, _make_camera_view(poison_rgb=True),
            _DummyHorizonRenderer(.01), _make_flat_geom_buffer(), style, cached_dyn_prims=[ridge],
        )
        drawn = plan.ribbons_by_category[ridge.ribbon.cole_category]
        self.assertTrue(drawn)
        self.assertTrue(all(r.role == ridge.role for r in drawn))

    def test_geometry_only_suggestive_hysteresis(self):
        size, focal = 101, 1000.
        v, u = np.indices((size, size), dtype=np.float32) - 50
        alpha = (np.maximum(abs(u), abs(v)) < 46).astype(np.float32)
        view = SimpleNamespace(view_name="held_out", split="test", fx=focal, fy=focal, cx=50., cy=50.,
                               cam_center=np.zeros(3), c2w=np.eye(4), w2c=np.eye(4),
                               rgb=np.zeros((*u.shape, 3)), edge_mask=np.zeros_like(u))
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.net = CurveNetwork3D("wave")
        hr.p_med = 2./focal
        hr.cal = StrokeCalibrationSpec()
        hr.core_net_tree = cKDTree([[0., 0., 2.]])
        for surface in ("wave", "weak", "plane"):
            if surface != "plane":
                # The 6 px width seeds dw2 ~.006 at the center. The wider flanks
                # produce dw2 ~.003 and need the connected strong pixels.
                width = 8. if surface == "weak" else 8. - 2.*np.exp(-.5*(v/12.)**2)
                slope = .35 + 5.*np.exp(-.5*(u/width)**2)
                log_z = np.cumsum(slope, axis=1) / focal
                depth = 2.*np.exp(log_z-log_z[:, 50:51] + .000001*v*v)
            else:
                depth = 2./(1.-2.5*u/focal)
            xyz = depth[..., None] * np.stack((u/focal, v/focal, np.ones_like(u)), axis=-1)
            normals = np.cross(np.gradient(xyz, axis=0), np.gradient(xyz, axis=1))
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
            geom = RaDeGeometryBuffer(depth, depth, depth, depth, alpha, normals, normals,
                                      np.zeros_like(u), compute_rade_depth_jump(depth, alpha))
            cov = np.zeros_like(alpha, dtype=bool)
            curves = hr.extract_dynamic_suggestive_contours(view, geom, cov)
            if surface != "wave":
                self.assertEqual(curves, [])
                continue
            self.assertTrue(curves)
            self.assertTrue(any(np.ptp(c.control_points[:, 1]) > 55*hr.p_med for c in curves))
            view.rgb[:] = np.nan
            view.edge_mask[:] = 1
            repeated = hr.extract_dynamic_suggestive_contours(view, geom, cov)
            self.assertEqual(len(repeated), len(curves))
            for a, b in zip(curves, repeated):
                self.assertEqual(a.role, "DYNAMIC_SUGGESTIVE")
                self.assertEqual(a.ribbon.cole_grade, G3)
                np.testing.assert_array_equal(a.control_points, b.control_points)
            self.assertEqual(hr.extract_dynamic_suggestive_contours(view, geom, ~cov), [])
