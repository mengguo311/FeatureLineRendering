"""Unit tests for G1 Outermost Boundary & Minimal-Stroke Macro-Contour Optimizer."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from tests.test_universal_pipeline import _make_synthetic_bundle
from vec_spline3d_universal.cole_line_taxonomy import (
    _detect_dominant_support_planes,
    classify_cole_line_categories,
)
from vec_spline3d_universal.g1_boundary_optimizer import (
    _bundle_g1_boundary_tracks,
    _chain_and_close_g1_boundaries,
    _faithful_spline,
    _split_at_localized_sharp_corners,
    _super_merge_degree2_smooth_g1_primitives,
    compute_view_dependent_g1_promotions,
    compute_view_dependent_g1_weights,
    identify_foreground_object_core,
    optimize_g1_outer_boundaries,
)
from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.schema import (
    CurveNetwork3D,
    ParametricCurvePrimitive,
    RibbonGeometry,
    clamped_uniform_knots,
)
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


def _stamp_disk_or_rect_silhouette(bundle: object, kind: str, radius_or_half: float = 0.20) -> None:
    """Populate realistic foreground alpha (`z=0` disk or square) on every training view."""
    for vw in bundle.train_views:
        uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
        dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
        R_c2w = vw.c2w[:3, :3]
        dw = dc @ R_c2w.T
        t_hit = np.where(np.abs(dw[:, :, 2]) > 1e-5, -vw.cam_center[2] / dw[:, :, 2], -1.0)
        xw = vw.cam_center[0] + t_hit * dw[:, :, 0]
        yw = vw.cam_center[1] + t_hit * dw[:, :, 1]
        if kind == "disk":
            fg = (t_hit > 0.1) & ((xw * xw + yw * yw) <= radius_or_half * radius_or_half)
        else:
            fg = (t_hit > 0.1) & (np.abs(xw) <= radius_or_half) & (np.abs(yw) <= radius_or_half)
        vw.alpha = fg.astype(np.float32)
        vw.outside_hull_dt = distance_transform_edt(~fg).astype(np.float32)
        vw.depth = np.where(fg, t_hit, 0.0).astype(np.float32)


def _make_cam_view(base_vw, cam_pos: np.ndarray) -> object:
    fwd = -cam_pos / np.linalg.norm(cam_pos)
    up_ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    t_v = -R @ cam_pos
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = R, t_v
    c2w = np.linalg.inv(w2c)
    # Depth buffer: foreground box x <= 0.12 at z_cam, background roof/table behind x > 0.12 (+12% further)
    uu, vv = np.meshgrid(np.arange(base_vw.width, dtype=np.float64), np.arange(base_vw.height, dtype=np.float64))
    dc = np.stack([(uu - base_vw.cx) / base_vw.fx, (vv - base_vw.cy) / base_vw.fy, np.ones_like(uu)], axis=-1)
    dw = dc @ c2w[:3, :3].T
    t_hit = np.where(np.abs(dw[:, :, 2]) > 1e-5, -cam_pos[2] / dw[:, :, 2], 1.5)
    xw = cam_pos[0] + t_hit * dw[:, :, 0]
    z_fg = t_hit
    d_buf = np.where(xw <= 0.125, z_fg, z_fg * 1.15).astype(np.float32)
    return replace(
        base_vw,
        w2c=w2c,
        c2w=c2w,
        cam_center=cam_pos.copy(),
        alpha=np.ones((base_vw.height, base_vw.width), dtype=np.float32),
        depth=d_buf,
    )


def _crease(cid, start, end, p):
    return ParametricCurvePrimitive(
        cid, "LINE_3D", np.array([start, end], dtype=float), clamped_uniform_knots(2, 1), 1,
        pixel_scale=p,
        ribbon=RibbonGeometry("DIHEDRAL_CREASE", np.tile([1., 0., 0.], (2, 1)),
                              cole_grade="G2_STRUCTURAL_CREASE", cole_category="SHARP_CREASE"),
    )


class TestG1BoundaryOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_broken_circular_outer_silhouette_closes_into_single_closed_loop_stroke(self) -> None:
        rad = 0.20
        th_full = np.linspace(0.0, 2.0 * math.pi, 160)
        circle_gt = np.column_stack([rad * np.cos(th_full), rad * np.sin(th_full), np.zeros_like(th_full)])
        bundle = _make_synthetic_bundle([circle_gt], num_views=6, h=180, w=180)
        _stamp_disk_or_rect_silhouette(bundle, "disk", radius_or_half=rad)
        p_med = bundle.median_pixel_scale

        # Break the outer circular boundary into 8 disconnected short arcs with gaps + 2 parallel duplicates
        curves: dict[int, ParametricCurvePrimitive] = {}
        cid = 0
        for k in range(8):
            a0 = 2.0 * math.pi * k / 8.0
            a1 = a0 + (2.0 * math.pi / 8.0) * 0.72  # 28% missing silhouette gap between consecutive dashes!
            ts = np.linspace(a0, a1, 8)
            pts_k = np.column_stack([rad * np.cos(ts), rad * np.sin(ts), np.zeros_like(ts)])
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="ARC_3D",
                control_points=pts_k[[0, 4, -1]],
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_med,
                supporting_views=["v0", "v1", "v2"],
                ribbon=RibbonGeometry(
                    edge_class="SILHOUETTE_CONTOUR",
                    control_normals=np.tile([0., 0., 1.], (3, 1)),
                    cole_category="EXTERIOR_SILHOUETTE",
                    cole_grade="G1_PRIMARY_CONTOUR",
                    cole_salience=0.90,
                ),
            )
            cid += 1

        # Add 2 slightly offset parallel double-shards along sectors 0 and 3
        for k_dup in (0, 3):
            a0 = 2.0 * math.pi * k_dup / 8.0
            a1 = a0 + (2.0 * math.pi / 8.0) * 0.65
            r_off = rad - 1.4 * p_med
            p0 = np.array([r_off * math.cos(a0), r_off * math.sin(a0), 0.0])
            p1 = np.array([r_off * math.cos(a1), r_off * math.sin(a1), 0.0])
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="LINE_3D",
                control_points=np.vstack([p0, p1]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1"],
                ribbon=RibbonGeometry(
                    edge_class="SILHOUETTE_CONTOUR",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    cole_category="EXTERIOR_SILHOUETTE",
                    cole_grade="G1_PRIMARY_CONTOUR",
                    cole_salience=0.88,
                ),
            )
            cid += 1

        net = CurveNetwork3D(scene_name="circle_g1_test", curves=curves)
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = optimize_g1_outer_boundaries(net, bundle, ev, self.device)

        self.assertEqual(st["before_g1_curves"], 10)
        self.assertEqual(st["after_g1_curves"], 1)
        self.assertGreaterEqual(st["closed_loop_boundaries"], 1)
        only_c = next(iter(net.curves.values()))
        self.assertEqual(only_c.ribbon.cole_grade, "G1_PRIMARY_CONTOUR")
        self.assertEqual(only_c.start_node_id, only_c.end_node_id)
        self.assertTrue(net.carriers[only_c.carrier_id].is_closed_loop)

    def test_rectangular_outer_perimeter_fuses_to_4_lines_and_demotes_shallow_interior_sills(self) -> None:
        half = 0.18
        corners = [
            np.array([-half, -half, 0.0]),
            np.array([half, -half, 0.0]),
            np.array([half, half, 0.0]),
            np.array([-half, half, 0.0]),
        ]
        gt_edges = [np.linspace(corners[i], corners[(i + 1) % 4], 30) for i in range(4)]
        bundle = _make_synthetic_bundle(gt_edges, num_views=6, h=180, w=180)
        _stamp_disk_or_rect_silhouette(bundle, "rect", radius_or_half=half)
        p_med = bundle.median_pixel_scale

        curves: dict[int, ParametricCurvePrimitive] = {}
        cid = 0
        # 3 broken segments per side (12 fragments total) with gaps along each side and small corner gaps
        intervals = [(0.04, 0.31), (0.36, 0.64), (0.69, 0.96)]
        for side in range(4):
            ca, cb = corners[side], corners[(side + 1) % 4]
            for t0, t1 in intervals:
                p0 = (1.0 - t0) * ca + t0 * cb
                p1 = (1.0 - t1) * ca + t1 * cb
                curves[cid] = ParametricCurvePrimitive(
                    curve_id=cid,
                    primitive_type="LINE_3D",
                    control_points=np.vstack([p0, p1]),
                    knots=clamped_uniform_knots(2, 1),
                    degree=1,
                    pixel_scale=p_med,
                    supporting_views=["v0", "v1", "v2"],
                    ribbon=RibbonGeometry(
                        edge_class="SILHOUETTE_CONTOUR",
                        control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                        cole_category="EXTERIOR_SILHOUETTE",
                        cole_grade="G1_PRIMARY_CONTOUR",
                        cole_salience=0.90,
                    ),
                )
                cid += 1

        # Add 2 shallow interior window-sill recesses (`depth_jump_rel = 0.018`, far from outer boundary)
        for y_in in (-0.06, 0.06):
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="LINE_3D",
                control_points=np.array([[-0.08, y_in, 0.0], [0.08, y_in, 0.0]]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1"],
                ribbon=RibbonGeometry(
                    edge_class="SILHOUETTE_CONTOUR",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    depth_jump_rel=0.018,
                    dihedral_deg=42.0,
                    cole_category="OCCLUDING_CONTOUR",
                    cole_grade="G1_PRIMARY_CONTOUR",
                    cole_salience=0.78,
                ),
            )
            cid += 1

        net = CurveNetwork3D(scene_name="rect_g1_test", curves=curves)
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = optimize_g1_outer_boundaries(net, bundle, ev, self.device)

        self.assertEqual(st["before_g1_curves"], 14)
        self.assertEqual(st["demoted_interior_to_g2_g3"], 2)
        self.assertEqual(st["after_g1_curves"], 4)

        g1_curves = [c for c in net.curves.values() if c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR"]
        g2_curves = [c for c in net.curves.values() if c.ribbon.cole_grade == "G2_STRUCTURAL_CREASE"]
        self.assertEqual(len(g1_curves), 4)
        self.assertEqual(len(g2_curves), 2)
        self.assertTrue(all(c.primitive_type == "LINE_3D" for c in g1_curves))

    def test_promotes_outer_g2_perimeter_edges_under_partial_mask_views_and_absorbs_parallel_crumbs(self) -> None:
        half = 0.18
        corners = [
            np.array([-half, -half, 0.0]),
            np.array([half, -half, 0.0]),
            np.array([half, half, 0.0]),
            np.array([-half, half, 0.0]),
        ]
        gt_edges = [np.linspace(corners[i], corners[(i + 1) % 4], 30) for i in range(4)]
        bundle = _make_synthetic_bundle(gt_edges, num_views=8, h=180, w=180)
        _stamp_disk_or_rect_silhouette(bundle, "rect", radius_or_half=half)
        # Simulate DTU partial-mask training views: half of views have unmasked full-frame alpha == 1.0
        for vw in bundle.train_views[4:]:
            vw.alpha = np.ones_like(vw.alpha, dtype=np.float32)
            vw.outside_hull_dt = np.zeros_like(vw.outside_hull_dt, dtype=np.float32)
        p_med = bundle.median_pixel_scale

        curves: dict[int, ParametricCurvePrimitive] = {}
        # 3 sides in G1, 4th outer side (bottom base) initially in G2_STRUCTURAL_CREASE, plus 2 parallel right-wall crumbs
        for side in range(4):
            is_g2_base = side == 0
            curves[side] = ParametricCurvePrimitive(
                curve_id=side,
                primitive_type="LINE_3D",
                control_points=np.vstack([corners[side], corners[(side + 1) % 4]]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1", "v2"],
                ribbon=RibbonGeometry(
                    edge_class="DIHEDRAL_CREASE" if is_g2_base else "SILHOUETTE_CONTOUR",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    dihedral_deg=85.0,
                    cole_category="SHARP_CREASE" if is_g2_base else "EXTERIOR_SILHOUETTE",
                    cole_grade="G2_STRUCTURAL_CREASE" if is_g2_base else "G1_PRIMARY_CONTOUR",
                    cole_salience=0.82 if is_g2_base else 0.92,
                ),
            )

        # Two short parallel double-contour crumbs 5.2 * p_med inside the right wall
        for idx_c, (y0, y1) in enumerate([(-0.08, -0.02), (0.03, 0.09)]):
            curves[10 + idx_c] = ParametricCurvePrimitive(
                curve_id=10 + idx_c,
                primitive_type="LINE_3D",
                control_points=np.array([[half - 5.2 * p_med, y0, 0.0], [half - 5.2 * p_med, y1, 0.0]]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1"],
                ribbon=RibbonGeometry(
                    edge_class="SILHOUETTE_CONTOUR",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    cole_category="EXTERIOR_SILHOUETTE",
                    cole_grade="G1_PRIMARY_CONTOUR",
                    cole_salience=0.88,
                ),
            )

        net = CurveNetwork3D(scene_name="partial_mask_g2_promote", curves=curves)
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = optimize_g1_outer_boundaries(net, bundle, ev, self.device)

        self.assertEqual(st["promoted_outer_g2_to_g1"], 1)
        self.assertEqual(st["after_g1_curves"], 4)
        g1_curves = [c for c in net.curves.values() if c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR"]
        self.assertEqual(len(g1_curves), 4)

    def test_polyhedral_duality_and_support_contact_promotion_without_window_leakage(self) -> None:
        edge_pts = np.linspace([0.12, -0.14, 0.0], [0.12, 0.14, 0.0], 24)
        bundle = _make_synthetic_bundle([edge_pts], num_views=4, h=200, w=200)
        p_med = bundle.median_pixel_scale

        # 0: 90-deg polyhedral corner at x=0.12 between front face N1=(0,0,1) and right face N2=(1,0,0)
        c_poly = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="LINE_3D",
            control_points=np.array([[0.12, -0.14, 0.0], [0.12, 0.14, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="DIHEDRAL_CREASE",
                control_normals=np.array([[0.707, 0.0, 0.707], [0.707, 0.0, 0.707]]),
                planar_dihedral_deg=90.0,
                cole_category="SHARP_CREASE",
                cole_grade="G2_STRUCTURAL_CREASE",
                cole_salience=0.82,
                face_normal_pos=(0.0, 0.0, 1.0),
                face_normal_neg=(1.0, 0.0, 0.0),
            ),
        )
        # 1: Object-support contact seam (z_obj == z_table, no depth jump, is_support_contact=True)
        c_contact = ParametricCurvePrimitive(
            curve_id=1,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.12, -0.14, 0.0], [0.12, -0.14, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="DIHEDRAL_CREASE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                planar_dihedral_deg=90.0,
                cole_category="SHARP_CREASE",
                cole_grade="G2_STRUCTURAL_CREASE",
                cole_salience=0.80,
                is_support_contact=True,
            ),
        )
        # 2: Interior canonical window rectangle jamb (must NEVER promote to G1!)
        c_win = ParametricCurvePrimitive(
            curve_id=2,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.04, -0.06, 0.0], [-0.04, 0.06, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            role="CANONICAL_RECTANGLE_EDGE",
            ribbon=RibbonGeometry(
                edge_class="DIHEDRAL_CREASE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                planar_dihedral_deg=90.0,
                cole_category="SHARP_CREASE",
                cole_grade="G2_STRUCTURAL_CREASE",
                cole_salience=0.79,
                face_normal_pos=(0.0, 0.0, 1.0),
                face_normal_neg=(1.0, 0.0, 0.0),
            ),
        )
        net = CurveNetwork3D("poly_duality_test", curves={0: c_poly, 1: c_contact, 2: c_win})

        base_vw = bundle.train_views[0]

        # Oblique right view sees BOTH front face (N1) and right face (N2) -> c_poly stays G2!
        vw_both_faces = _make_cam_view(base_vw, np.array([0.85, 0.0, 1.10]))
        prom_both = compute_view_dependent_g1_promotions(net, vw_both_faces)
        self.assertNotIn(0, prom_both)
        self.assertIn(1, prom_both)
        self.assertNotIn(2, prom_both)

        # Oblique left view: front face N1 faces camera, right face N2 turns back-facing -> c_poly promotes to G1!
        vw_left_rim = _make_cam_view(base_vw, np.array([-0.65, 0.0, 1.25]))
        prom_rim = compute_view_dependent_g1_promotions(net, vw_left_rim)
        self.assertIn(0, prom_rim)
        self.assertIn(1, prom_rim)
        self.assertNotIn(2, prom_rim)

        # Poison target RGB & 2D edge maps -> zero test-view leakage guarantee
        rng = np.random.default_rng(42)
        vw_poisoned = replace(
            vw_left_rim,
            rgb=rng.random((base_vw.height, base_vw.width, 3), dtype=np.float32),
            edge_mask=np.zeros((base_vw.height, base_vw.width), dtype=bool),
            edge_dt=np.full((base_vw.height, base_vw.width), 999.0, dtype=np.float32),
        )
        self.assertEqual(compute_view_dependent_g1_promotions(net, vw_poisoned), prom_rim)

    def test_unmasked_table_network_outer_footprint_promotes_perimeter_g2_and_keeps_interior_g2(self) -> None:
        half = 0.20
        corners = [
            np.array([-half, -half, 0.0]),
            np.array([half, -half, 0.0]),
            np.array([half, half, 0.0]),
            np.array([-half, half, 0.0]),
        ]
        gt_edges = [np.linspace(corners[i], corners[(i + 1) % 4], 30) for i in range(4)]
        bundle = _make_synthetic_bundle(gt_edges, num_views=6, h=220, w=220)
        p_med = bundle.median_pixel_scale
        # Unmasked full-frame table alpha == 1.0 everywhere across ALL views (mimicking DTU table scenes)
        for vw in bundle.train_views:
            vw.alpha = np.ones((vw.height, vw.width), dtype=np.float32)
            vw.outside_hull_dt = np.zeros((vw.height, vw.width), dtype=np.float32)
            vw.depth = None

        curves: dict[int, ParametricCurvePrimitive] = {}
        # 4 outer stone-block perimeter edges initially classified as G2_STRUCTURAL_CREASE
        for side in range(4):
            curves[side] = ParametricCurvePrimitive(
                curve_id=side,
                primitive_type="LINE_3D",
                control_points=np.vstack([corners[side], corners[(side + 1) % 4]]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1", "v2"],
                ribbon=RibbonGeometry(
                    edge_class="DIHEDRAL_CREASE",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    dihedral_deg=88.0,
                    cole_category="SHARP_CREASE",
                    cole_grade="G2_STRUCTURAL_CREASE",
                    cole_salience=0.83,
                ),
            )
        # 16 interior grid creases strictly inside the stone block footprint (must remain G2!)
        cid = 10
        for k_in in range(8):
            yv = -0.10 + 0.028 * k_in
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="LINE_3D",
                control_points=np.array([[-0.11, yv, 0.0], [0.11, yv, 0.0]]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1"],
                ribbon=RibbonGeometry(
                    edge_class="DIHEDRAL_CREASE",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    dihedral_deg=65.0,
                    cole_category="SHARP_CREASE",
                    cole_grade="G2_STRUCTURAL_CREASE",
                    cole_salience=0.76,
                ),
            )
            cid += 1
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="LINE_3D",
                control_points=np.array([[yv, -0.11, 0.0], [yv, 0.11, 0.0]]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                supporting_views=["v0", "v1"],
                ribbon=RibbonGeometry(
                    edge_class="DIHEDRAL_CREASE",
                    control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                    dihedral_deg=65.0,
                    cole_category="SHARP_CREASE",
                    cole_grade="G2_STRUCTURAL_CREASE",
                    cole_salience=0.76,
                ),
            )
            cid += 1

        net = CurveNetwork3D("unmasked_table_footprint_test", curves=curves)
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = optimize_g1_outer_boundaries(net, bundle, ev, self.device)

        self.assertEqual(st["promoted_outer_g2_to_g1"], 4)
        self.assertEqual(st["after_g1_curves"], 4)
        g1_c = [c for c in net.curves.values() if c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR"]
        g2_c = [c for c in net.curves.values() if c.ribbon.cole_grade == "G2_STRUCTURAL_CREASE"]
        self.assertEqual(len(g1_c), 4)
        self.assertEqual(len(g2_c), 16)

    def test_continuous_view_dependent_g1_weights_monotonic_across_orbit_and_zero_leakage(self) -> None:
        pts = np.array([[0.12, -0.14, 0.0], [0.12, 0.14, 0.0]])
        bundle = _make_synthetic_bundle([pts])
        curve = _crease(0, *pts, bundle.median_pixel_scale)
        curve.ribbon.face_normal_pos = (0., 0., 1.)
        curve.ribbon.face_normal_neg = (1., 0., 0.)
        curve.ribbon.planar_dihedral_deg = 90.0
        net = CurveNetwork3D("orbit", curves={0: curve})
        weights = []
        for angle in np.radians([22, 8, 5, 2, -6]):
            cam = pts.mean(axis=0) + 1.4 * np.array([np.sin(angle), 0., np.cos(angle)])
            view = replace(_make_cam_view(bundle.train_views[0], cam), split="test")
            result = compute_view_dependent_g1_weights(net, view)
            poisoned = replace(view, rgb=np.full_like(view.rgb, np.nan),
                               edge_mask=np.zeros_like(view.edge_mask), edge_dt=np.full_like(view.edge_dt, np.nan),
                               edge_strength=np.full_like(view.edge_strength, np.nan))
            self.assertEqual(result, compute_view_dependent_g1_weights(net, poisoned))
            weights.append(result.get(0, 0.0))
        self.assertEqual(weights[0], 0.0)
        self.assertTrue(0.05 < weights[2] < 0.95)
        self.assertGreaterEqual(weights[-1], 0.90)
        self.assertTrue(np.all(np.diff(weights) > 0), weights)

    def test_distant_background_table_edge_isolated_while_object_contact_kept(self) -> None:
        bundle = _make_synthetic_bundle([np.array([[-.4, 0., 0.], [.4, 0., 0.]])])
        p = bundle.median_pixel_scale
        curves = {i: _crease(i, [-.4, i*p, 0.], [.4, i*p, 0.], p) for i in range(16)}
        seam = curves[0]
        seam.ribbon.is_support_contact = True
        border = _crease(16, [-8*p, -60*p, 0], [8*p, -60*p, 0], p)
        border.ribbon.cole_grade = "G1_PRIMARY_CONTOUR"
        curves[16] = border
        net = CurveNetwork3D("desktop", curves=curves)
        core, pts, outliers = identify_foreground_object_core(net, p)
        self.assertEqual(core, set(range(16)))
        np.testing.assert_array_equal(outliers, [16])
        self.assertGreater(cKDTree(pts).query(border.control_points)[0].min(), 38*p)
        # Backproject identical depth steps at the object and at the table rim.
        # Both have surfel support and both fall within the legacy 95p radius.
        view = _make_cam_view(bundle.train_views[0], np.array([0., 0., 2.2]))
        jump = np.zeros_like(view.alpha)
        jump[80, 72:88] = jump[140, 72:88] = .10
        geom = SimpleNamespace(alpha=view.alpha, depth=np.full_like(jump, 2.2), depth_jump=jump)
        surfels = np.concatenate([c.evaluate(32)[1] for c in [seam, border]])
        model = SimpleNamespace(surfel_tree=cKDTree(surfels), surfel_normals=np.tile([0., 1., 0.], (len(surfels), 1)))
        with patch("vec_spline3d_universal.horizon_decoupling.RaDeGSSurfaceModel", return_value=model):
            hr = SurfaceCoupledHorizonRenderer("unused.ply", net, [], self.device)
        _, spans = hr.extract_dynamic_horizon_gaussians(view, geom, np.zeros_like(jump, dtype=bool))
        self.assertEqual(len(spans), 1)
        self.assertLess(np.max(np.abs(spans[0].control_points[:, 1])), 2*p)

        ev = GPUViewFieldEvaluator(bundle.train_views, self.device)
        stats = optimize_g1_outer_boundaries(net, bundle, ev, self.device)
        self.assertEqual(stats["retired_bg_table_edges"], 1)
        self.assertGreaterEqual(stats["promoted_outer_g2_to_g1"], 1)
        self.assertTrue(any(c.ribbon.is_support_contact and c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR"
                            for c in net.curves.values()))
        self.assertTrue(all(c.control_points[:, 1].min() > -32*p for c in net.curves.values()))

    def test_support_plane_contact_detection_triggers_on_tabletop_object(self) -> None:
        bundle = _make_synthetic_bundle([np.array([[0., -.1, 0.], [0., .1, 0.]])])
        p = bundle.median_pixel_scale
        x, y = np.meshgrid(np.arange(-35, 36, 2), np.arange(-30, 31, 2))
        table = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        # The lateral probes straddle the table and the vertical object face.
        x, y = np.meshgrid(np.arange(4, 29), np.arange(-14, 15))
        top = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 10)])
        y, z = np.meshgrid(np.arange(-14, 15), np.arange(10))
        wall = np.column_stack([np.full(y.size, 3.2), y.ravel(), z.ravel()])
        cloud = np.vstack([table, top, wall]) * p
        normals = np.tile([0., 0., -1.], (len(cloud), 1))
        normals[-len(wall):] = [-1., 0., 0.]
        areas = np.ones(len(cloud))
        origin, normal = _detect_dominant_support_planes(cloud, normals, areas, p)[0]
        self.assertAlmostEqual(origin[2], 0.)
        self.assertGreater(normal[2], .99)

        curves = {i: _crease(i, [x*p, -8*p, 0], [x*p, 8*p, 0], p) for i, x in enumerate([0, 0, -25])}
        curves[1].role = "CANONICAL_RECTANGLE_EDGE"
        for curve in curves.values():
            curve.ribbon.albedo_contrast = .15
        net = CurveNetwork3D("support", curves=curves)
        field = (cKDTree(cloud), cloud, normals, areas)
        with patch("vec_spline3d_universal.cole_line_taxonomy._build_planar_disk_surfel_field", return_value=field):
            for isolated in (False, True):
                for view in bundle.train_views:
                    view.alpha.fill(0.0 if isolated else 1.0)
                ev = GPUViewFieldEvaluator(bundle.train_views, self.device)
                stats = classify_cole_line_categories(net, bundle, ev, self.device)
                self.assertEqual(stats["support_contact_curves"], int(not isolated))
                self.assertEqual(curves[0].ribbon.is_support_contact, not isolated)
                self.assertFalse(curves[1].ribbon.is_support_contact)
                self.assertFalse(curves[2].ribbon.is_support_contact)

    def test_self_loop_micro_gap_closure_preserves_pts_tang_alignment(self) -> None:
        # Single nearly-closed circular outer ring with gap <= 2.2 p_med triggers self-loop micro-gap closure
        rad = 0.22
        thetas = np.linspace(0.0, 2.0 * np.pi - 0.035, 36)
        ring_pts = np.stack([rad * np.cos(thetas), rad * np.sin(thetas), np.zeros_like(thetas)], axis=1)
        bundle = _make_synthetic_bundle([ring_pts], num_views=5, h=220, w=220)
        _stamp_disk_or_rect_silhouette(bundle, "disk", radius_or_half=rad)
        p_med = bundle.median_pixel_scale
        controls = np.vstack([ring_pts[::3], ring_pts[-1]])
        self.assertLess(np.linalg.norm(controls[0] - controls[-1]), 2.6 * p_med)
        c_almost = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="BSPLINE_3D",
            control_points=controls,
            knots=clamped_uniform_knots(len(controls), 3),
            degree=3,
            pixel_scale=p_med,
            supporting_views=["v0", "v1", "v2"],
            ribbon=RibbonGeometry(
                edge_class="SILHOUETTE_CONTOUR",
                control_normals=np.tile(np.array([[0.0, 0.0, 1.0]]), (len(controls), 1)),
                cole_category="EXTERIOR_SILHOUETTE",
                cole_grade="G1_PRIMARY_CONTOUR",
                cole_salience=0.95,
            ),
        )
        net = CurveNetwork3D("micro_gap_loop_test", curves={0: c_almost})
        ev = GPUViewFieldEvaluator(bundle.train_views, device=self.device)
        st = optimize_g1_outer_boundaries(net, bundle, ev, self.device)
        self.assertGreaterEqual(st["closed_loop_boundaries"], 1)
        self.assertEqual(st["after_g1_curves"], 1)

    def test_gap_bridging_requires_macro_evidence_for_long_gaps(self):
        def query(pts, **kwargs):
            return {"tang_edge_support_cnt": np.full(len(pts), 3), "visible_cnt": np.full(len(pts), 10)}

        for macro, expected_tracks in [(0., 2), (.22, 1)]:
            curves = [_crease(1, [-20, 0, 0], [0, 0, 0], 1), _crease(2, [12, 0, 0], [32, 0, 0], 1)]
            tracks, _, _ = _bundle_g1_boundary_tracks(curves, 1.)

            def evidence(pts, *args):
                return {"hull_bad": np.zeros(len(pts)), "sil_frac": np.full(len(pts), macro),
                        "occ_frac": np.zeros(len(pts))}

            with patch("vec_spline3d_universal.g1_boundary_optimizer._query_macro_boundary_support", evidence):
                result, _, _ = _chain_and_close_g1_boundaries(
                    tracks, 1., SimpleNamespace(query_points=query), None, None, None, None, None)
            self.assertEqual(len(result), expected_tracks)

    def test_touching_perpendicular_lines_share_corner(self):
        pts = [np.linspace([-.18, -.18, 0], [.18, -.18, 0], 30),
               np.linspace([.18, -.18, 0], [.18, .18, 0], 30)]
        bundle = _make_synthetic_bundle(pts, num_views=6, h=180, w=180)
        _stamp_disk_or_rect_silhouette(bundle, "rect", .18)
        curves = {i: _crease(i, seg[0], seg[-1], bundle.median_pixel_scale) for i, seg in enumerate(pts)}
        for c in curves.values():
            c.ribbon.cole_grade = "G1_PRIMARY_CONTOUR"
            c.ribbon.cole_category = "EXTERIOR_SILHOUETTE"
        net = CurveNetwork3D("corner", curves=curves)
        optimize_g1_outer_boundaries(net, bundle, GPUViewFieldEvaluator(bundle.train_views, self.device), self.device)
        a, b = net.curves.values()
        self.assertTrue(all(c.ribbon.cole_grade == "G1_PRIMARY_CONTOUR" for c in (a, b)))
        self.assertEqual((a.primitive_type, b.primitive_type), ("LINE_3D", "LINE_3D"))
        shared = {a.start_node_id, a.end_node_id} & {b.start_node_id, b.end_node_id}
        self.assertEqual(len(shared), 1)
        self.assertEqual(net.nodes[shared.pop()].kind, "CORNER")

    def test_multiscale_split_sharp_vertex_and_uniform_ring(self):
        elbow = np.vstack([np.linspace([-8, 0, 0], [0, 0, 0], 9), np.linspace([0, 1, 0], [0, 8, 0], 8)])
        pieces, _ = _split_at_localized_sharp_corners(elbow, 1., is_closed=False)
        self.assertEqual(len(pieces), 2)
        np.testing.assert_array_equal(pieces[1][0], elbow[8])
        t = np.linspace(0, 2 * np.pi, 65)
        ring = np.column_stack([3 * np.cos(t), 3 * np.sin(t), np.zeros_like(t)])
        pieces, _ = _split_at_localized_sharp_corners(ring, 1., is_closed=True)
        self.assertEqual(len(pieces), 1)

    def test_gapped_polygon_chords_do_not_become_a_ring(self):
        # Eight chord directions differ by 45 degrees, with gaps longer than 2.6 pixels.
        curves = []
        for i in range(8):
            t = (i + np.array([0., .72])) * np.pi / 4
            a, b = np.column_stack([30 * np.cos(t), 30 * np.sin(t), np.zeros_like(t)])
            curves.append(_crease(i, a, b, 1.))
        tracks, _, _ = _bundle_g1_boundary_tracks(curves, 1.)
        result, bridges, closed = _chain_and_close_g1_boundaries(tracks, 1., None, None, None, None, None, None)
        self.assertEqual((len(result), bridges, closed), (8, 0, 0))

    def test_self_loop_cannot_bridge_a_large_turn(self):
        # Omitting the final circular sample leaves a seven-pixel gap with
        # poorly aligned endpoint tangents in this open control polygon.
        angle = np.linspace(0., 2 * np.pi - .035, 36)[::3]
        controls = 20 * np.column_stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)])
        arc = ParametricCurvePrimitive(
            1, "CUBIC_BSPLINE_3D", controls, clamped_uniform_knots(len(controls), 3), 3)
        tracks, _, _ = _bundle_g1_boundary_tracks([arc], 1.)
        result, bridges, closed = _chain_and_close_g1_boundaries(tracks, 1., None, None, None, None, None, None)
        self.assertEqual((len(result), bridges, closed), (1, 0, 0))

    def test_wide_parallel_tracks_remain_separate(self):
        for offset, expected in ((2.0, 1), (2.6, 2)):
            curves = [_crease(0, [0, 0, 0], [20, 0, 0], 1.),
                      _crease(1, [10, offset, 0], [30, offset, 0], 1.)]
            tracks, _, _ = _bundle_g1_boundary_tracks(curves, 1.)
            self.assertEqual(len(tracks), expected)

    def test_super_merge_line_angle_limit(self):
        for angle in (0, 25, 30, 33):
            a = math.radians(angle)
            pair = [_crease(0, [-20, 0, 0], [0, 0, 0], 1.),
                    _crease(1, [0, 0, 0], [20 * math.cos(a), 20 * math.sin(a), 0], 1.)]
            curves, _ = _super_merge_degree2_smooth_g1_primitives(pair, 1., None, None, False)
            self.assertEqual(len(curves), 1 if angle == 0 else 2)
            self.assertTrue(all(c.primitive_type == "LINE_3D" for c in curves))

    def test_spline_fidelity_checks_curve_interior(self):
        ctrl = np.array([[0., 0., 0.], [4., 15., 0.], [8., 15., 0.], [12., 0., 0.]])
        curve = ParametricCurvePrimitive(1, "CUBIC_BSPLINE_3D", ctrl, clamped_uniform_knots(4, 3), 3)
        self.assertFalse(_faithful_spline(curve, np.linspace(ctrl[0], ctrl[-1], 40), 1., False))
        self.assertTrue(_faithful_spline(curve, curve.evaluate(100)[1], 1., False))

    def test_rejects_held_out_test_views(self) -> None:
        pts = np.linspace([-0.15, 0.0, 0.0], [0.15, 0.0, 0.0], 16)
        bundle = _make_synthetic_bundle([pts], num_views=4)
        held = replace(bundle.train_views[0], view_name="test_0", split="test")
        b_held = replace(bundle, eval_views=[held])
        ev_bad = GPUViewFieldEvaluator([held], device=self.device)
        with self.assertRaises(ValueError):
            optimize_g1_outer_boundaries(CurveNetwork3D("leak"), b_held, ev_bad, self.device)


if __name__ == "__main__":
    unittest.main()
