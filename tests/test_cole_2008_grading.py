"""Unit tests for Cole et al. (SIGGRAPH 2008) 'Where Do People Draw Lines?' dual-axis grading."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from scripts.run_cole_artist_taxonomy_experiment import load_saved_network
from tests.test_universal_pipeline import _make_synthetic_bundle
from vec_spline3d_universal.cole_line_taxonomy import (
    classify_cole_line_categories,
    resolve_cole_grade_filter,
)
from vec_spline3d_universal.schema import (
    COLE_CATEGORIES,
    COLE_GRADES,
    CurveNetwork3D,
    ParametricCurvePrimitive,
    RibbonGeometry,
    clamped_uniform_knots,
)
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


class TestCole2008Grading(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_dual_axis_mechanisms_muntin_coaxial_crease_and_occlusion(self) -> None:
        p_occ = np.linspace([-0.24, -0.15, 0.0], [0.24, -0.15, 0.0], 24)
        p_crs = np.linspace([-0.24, -0.05, 0.0], [0.24, -0.05, 0.0], 24)
        p_cox = np.linspace([-0.24, 0.05, 0.0], [0.24, 0.05, 0.0], 24)
        p_mun = np.linspace([-0.24, 0.00, 0.0], [0.24, 0.00, 0.0], 24)
        bundle = _make_synthetic_bundle([p_occ, p_crs, p_cox, p_mun], num_views=6)
        p_med = bundle.median_pixel_scale

        for vw in bundle.train_views:
            vw.rgb[: vw.height // 2, :, :] = 0.14
            vw.rgb[vw.height // 2 :, :, :] = 0.94

        def _mk_line(
            cid: int,
            y: float,
            *,
            role: str = "PRIMARY",
            dih: float = 2.0,
            dz: float = 0.0,
            alb: float = 0.0,
        ) -> ParametricCurvePrimitive:
            return ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="LINE_3D",
                control_points=np.array([[-0.22, y, 0.0], [0.22, y, 0.0]], dtype=np.float64),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                role=role,
                ribbon=RibbonGeometry(
                    edge_class="SURFACE_STRIPE",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64),
                    dihedral_deg=dih,
                    depth_jump_rel=dz,
                    albedo_contrast=alb,
                ),
            )

        curves = {
            0: _mk_line(0, -0.15, dz=0.055, dih=12.0),
            1: _mk_line(1, -0.05, dih=64.0),
            2: _mk_line(2, 0.05, role="CANONICAL_COAXIAL_ARC", dih=8.0),
            3: _mk_line(3, 0.00, role="CANONICAL_WINDOW_MUNTIN", dih=3.0, alb=0.52),
            4: _mk_line(4, 0.28, dih=1.2, alb=0.01),
        }
        net = CurveNetwork3D(scene_name="cole_dual_axis", curves=curves)
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = classify_cole_line_categories(net, bundle, ev, device=self.device)

        self.assertEqual(st["total_curves"], 5)
        self.assertEqual(sum(st["category_counts"].values()), 5)
        self.assertEqual(sum(st["grade_counts"].values()), 5)

        self.assertEqual(net.curves[0].ribbon.cole_category, "OCCLUDING_CONTOUR")
        self.assertEqual(net.curves[0].ribbon.cole_grade, "G1_PRIMARY_CONTOUR")

        self.assertEqual(net.curves[1].ribbon.cole_category, "SHARP_CREASE")
        self.assertEqual(net.curves[1].ribbon.cole_grade, "G2_STRUCTURAL_CREASE")

        self.assertEqual(net.curves[2].ribbon.cole_category, "RIDGE_VALLEY_SUGGESTIVE")
        self.assertEqual(net.curves[2].ribbon.cole_grade, "G3_SCULPTURAL_SUGGESTIVE")

        self.assertEqual(net.curves[3].ribbon.cole_category, "MATERIAL_ALBEDO_EDGE")
        self.assertEqual(net.curves[3].ribbon.cole_grade, "G4_MATERIAL_ALBEDO")

        self.assertEqual(net.curves[4].ribbon.cole_category, "SHADING_DETAIL_LINE")
        self.assertEqual(net.curves[4].ribbon.cole_grade, "G5_SHADING_MICRODETAIL")

    def test_lateral_proximity_suppression_and_cross_category_consensus_crossover(self) -> None:
        p_anchor = np.linspace([-0.25, 0.0, 0.0], [0.25, 0.0, 0.0], 30)
        p_far = np.linspace([-0.25, 0.22, 0.0], [0.25, 0.22, 0.0], 30)
        bundle = _make_synthetic_bundle([p_anchor, p_far], num_views=6)
        p_med = bundle.median_pixel_scale
        for vw in bundle.train_views:
            vw.rgb[: vw.height // 2, :, :] = 0.10
            vw.rgb[vw.height // 2 :, :, :] = 0.95

        # Dominant primary occluding contour at y=0
        c_anchor = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            carrier_id=10,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SILHOUETTE_CONTOUR",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                depth_jump_rel=0.08,
            ),
        )
        # Parallel ridge shadowed 1.8 * p_med next to the primary occluding contour
        c_near_ridge = ParametricCurvePrimitive(
            curve_id=1,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.20, 1.8 * p_med, 0.0], [0.20, 1.8 * p_med, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            carrier_id=11,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=22.0,
            ),
        )
        # Identical ridge far from any contour (y = 0.22)
        c_far_ridge = ParametricCurvePrimitive(
            curve_id=2,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.20, 0.22, 0.0], [0.20, 0.22, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            carrier_id=12,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=22.0,
            ),
        )
        # Tiny weak crease shadowed near contour vs long bold stationary albedo boundary
        c_tiny_crease = ParametricCurvePrimitive(
            curve_id=3,
            primitive_type="LINE_3D",
            control_points=np.array([[-1.5 * p_med, 1.5 * p_med, 0.0], [1.5 * p_med, 1.5 * p_med, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            carrier_id=13,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="DIHEDRAL_CREASE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=35.0,
            ),
        )
        c_bold_albedo = ParametricCurvePrimitive(
            curve_id=4,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.26, 0.0, 0.0], [0.26, 0.0, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            carrier_id=14,
            pixel_scale=p_med,
            role="CANONICAL_WINDOW_MUNTIN",
            ribbon=RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=2.0,
                albedo_contrast=0.65,
            ),
        )
        # Move bold albedo away from y=0 anchor so it isn't proximity-suppressed by c_anchor
        c_bold_albedo.control_points = np.array([[-0.26, 0.22, 0.0], [0.26, 0.22, 0.0]])

        net = CurveNetwork3D(
            scene_name="cole_prox",
            curves={0: c_anchor, 1: c_near_ridge, 2: c_far_ridge, 3: c_tiny_crease, 4: c_bold_albedo},
        )
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = classify_cole_line_categories(net, bundle, ev, device=self.device)

        self.assertGreaterEqual(st["proximity_suppressed_curves"], 1)
        self.assertLess(net.curves[1].ribbon.cole_salience, net.curves[2].ribbon.cole_salience - 0.10)
        # Cross-category crossover: bold long stationary albedo line beats tiny shadowed micro-crease
        self.assertGreater(net.curves[4].ribbon.cole_salience, net.curves[3].ribbon.cole_salience)

    def test_grade_filters_heatmap_gaussians_and_json_roundtrip(self) -> None:
        pts = np.linspace([-0.20, 0.0, 0.0], [0.20, 0.0, 0.0], 20)
        bundle = _make_synthetic_bundle([pts], num_views=4)
        p_med = bundle.median_pixel_scale
        net = CurveNetwork3D(
            scene_name="roundtrip_test",
            curves={
                0: ParametricCurvePrimitive(
                    curve_id=0,
                    primitive_type="LINE_3D",
                    control_points=np.array([[-0.20, 0.0, 0.0], [0.20, 0.0, 0.0]]),
                    knots=clamped_uniform_knots(2, 1),
                    degree=1,
                    pixel_scale=p_med,
                    ribbon=RibbonGeometry(
                        edge_class="SILHOUETTE_CONTOUR",
                        control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                        depth_jump_rel=0.06,
                    ),
                ),
                1: ParametricCurvePrimitive(
                    curve_id=1,
                    primitive_type="LINE_3D",
                    control_points=np.array([[-0.18, 0.15, 0.0], [0.18, 0.15, 0.0]]),
                    knots=clamped_uniform_knots(2, 1),
                    degree=1,
                    pixel_scale=p_med,
                    ribbon=RibbonGeometry(
                        edge_class="SURFACE_STRIPE",
                        control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                        dihedral_deg=1.0,
                        albedo_contrast=0.01,
                    ),
                ),
            },
        )
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        classify_cole_line_categories(net, bundle, ev, device=self.device)

        g1_only, _ = resolve_cole_grade_filter("G1", isolated=True)
        self.assertEqual(g1_only, frozenset({"G1_PRIMARY_CONTOUR"}))
        g1_to_g3, _ = resolve_cole_grade_filter("G3", isolated=False)
        self.assertEqual(len(g1_to_g3), 3)

        gs_g1 = net.to_line_gaussians(color_mode="cole_grade", allowed_cole_grades=g1_only)
        self.assertTrue(np.all(gs_g1["primitive_id"] == 0))
        gs_heat = net.to_line_gaussians(color_mode="cole_consensus_heatmap")
        self.assertGreater(len(gs_heat["colors"]), 0)

        out_base = Path("/home/u00134/.gemini/antigravity/scratch/vec_spline3d_universal/outputs")
        out_base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(out_base)) as tmp_d:
            pkg = Path(tmp_d) / "graded_pkg"
            net.save_package(pkg, include_derived=False)
            loaded = load_saved_network(pkg)
            self.assertIn(loaded.curves[0].ribbon.cole_category, COLE_CATEGORIES)
            self.assertIn(loaded.curves[0].ribbon.cole_grade, COLE_GRADES)
            self.assertEqual(loaded.curves[0].ribbon.cole_grade, net.curves[0].ribbon.cole_grade)
            self.assertAlmostEqual(loaded.curves[0].ribbon.cole_salience, net.curves[0].ribbon.cole_salience, places=4)

    def test_rejects_held_out_test_views_during_grading(self) -> None:
        pts = np.linspace([-0.15, 0.0, 0.0], [0.15, 0.0, 0.0], 16)
        bundle = _make_synthetic_bundle([pts], num_views=4)
        held_view = replace(bundle.train_views[0], view_name="test_held_0", split="test")
        bundle_with_held = replace(bundle, eval_views=[held_view])
        leaked_ev = GPUViewFieldEvaluator([held_view], device=self.device)
        net = CurveNetwork3D(scene_name="leak_check", curves={})
        with self.assertRaises(ValueError):
            classify_cole_line_categories(net, bundle_with_held, leaked_ev, device=self.device)


if __name__ == "__main__":
    unittest.main()
