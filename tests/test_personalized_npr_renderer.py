"""Unit tests for Personalized Multi-Level 3D NPR Line Rendering:
  1. Closed-ring SMOOTH_CONTINUATION stroke chaining & zero mid-ring taper pinch.
  2. 1D carrier-wise hysteresis visibility (bridges glossy surface dropouts, keeps real occluders).
  3. 3D arc-length dry-brush & stipple stationarity across rotated camera poses.
  4. Depth-gated C2 occlusion halo (knocks out deeper rear T-junctions, preserves co-depth corners).
  5. 1-shot reference image style calibration, 6-channel layer mixer, and JSON round-trip.
  6. Layered SVG structural XML validity, special-character escaping, and safe-path traversal block.
  7. Strict zero test-view RGB/edge_mask leakage invariant.
"""

from __future__ import annotations

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.npr_layered_renderer import (
    export_layered_npr_svg,
    render_personalized_npr_from_plan,
    render_surface_underpainting,
)
from vec_spline3d_universal.npr_stroke_physics import (
    NetworkSurfaceCues,
    StippleDot2D,
    ViewStrokePlan,
    VisibleStrokeRibbon,
    _self_similar_paper_modulation,
    assemble_stroke_chains,
    compute_hysteresis_visibility,
    evaluate_view_stroke_plan,
)
from vec_spline3d_universal.npr_style_spec import (
    SIGNATURE_NPR_PRESET_ORDER,
    calibrate_style_from_reference_image,
    get_npr_style_preset,
)
from vec_spline3d_universal.radegs_backend import RaDeGeometryBuffer
from vec_spline3d_universal.schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
)


class _DummyHorizonRenderer:
    """Lightweight CPU geometry stub for deterministic unit testing of stroke physics."""

    def __init__(self, p_med: float = 0.005) -> None:
        self.p_med = p_med

    def compute_point_occlusion_and_ndotv(
        self,
        means: np.ndarray,
        view: MultiModalView,
        geom: RaDeGeometryBuffer,
        normals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(means)
        is_occ = np.zeros(n, dtype=bool)
        if normals is not None and len(normals) == n:
            v_vec = view.cam_center[None, :] - means
            v_vec /= np.maximum(np.linalg.norm(v_vec, axis=1, keepdims=True), 1e-9)
            ndotv = np.sum(normals * v_vec, axis=1)
        else:
            ndotv = np.ones(n, dtype=np.float64)
        return is_occ, ndotv


def _make_camera_view(angle_rad: float = 0.0, w: int = 256, h: int = 256, poison_rgb: bool = False) -> MultiModalView:
    cam_pos = np.array([3.0 * math.sin(angle_rad), -3.0 * math.cos(angle_rad), 0.8], dtype=np.float64)
    fwd = -cam_pos / np.linalg.norm(cam_pos)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ cam_pos
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t

    c2w = np.linalg.inv(w2c)
    rgb = np.full((h, w, 3), np.nan, dtype=np.float32) if poison_rgb else None
    edge = np.ones((h, w), dtype=bool) if poison_rgb else np.zeros((h, w), dtype=bool)
    return MultiModalView(
        view_name="test_cam",
        split="test",
        width=w,
        height=h,
        fx=280.0,
        fy=280.0,
        cx=w * 0.5,
        cy=h * 0.5,
        w2c=w2c,
        c2w=c2w,
        cam_center=cam_pos,
        alpha=np.ones((h, w), dtype=np.float32),
        outside_hull_dt=np.zeros((h, w), dtype=np.float32),
        edge_strength=np.zeros((h, w), dtype=np.float32),
        edge_mask=edge,
        edge_dt=np.zeros((h, w), dtype=np.float32),
        edge_tangent_2d=np.zeros((h, w, 2), dtype=np.float32),
        rgb=rgb,
        depth=np.full((h, w), 3.0, dtype=np.float32),
    )


def _make_flat_geom_buffer(h: int = 256, w: int = 256, depth_val: float = 3.2) -> RaDeGeometryBuffer:
    z = np.full((h, w), depth_val, dtype=np.float32)
    a = np.ones((h, w), dtype=np.float32)
    nc = np.tile(np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32), (h, w, 1))
    nw = np.tile(np.array([[[0.0, -1.0, 0.0]]], dtype=np.float32), (h, w, 1))
    zeros = np.zeros((h, w), dtype=np.float32)
    return RaDeGeometryBuffer(
        depth=z,
        front_skin_depth=z,
        middepth=z,
        expected_depth=z,
        alpha=a,
        normal_cam=nc,
        normal_world=nw,
        distortion=zeros,
        depth_jump=zeros,
    )


class TestPersonalizedNPRRenderer(unittest.TestCase):
    def test_closed_circle_stroke_chaining_eliminates_seam_taper_pinch(self) -> None:
        # Two 180-deg circular arcs forming a closed horizontal ring in XY plane
        c1_ctrl = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [-0.5, 0.0, 0.0]], dtype=np.float64)
        c2_ctrl = np.array([[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        rib1 = RibbonGeometry(
            edge_class="SURFACE_STRIPE",
            control_normals=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
            cole_category="EXTERIOR_SILHOUETTE",
            cole_salience=0.95,
        )
        rib2 = RibbonGeometry(
            edge_class="SURFACE_STRIPE",
            control_normals=np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]),
            cole_category="EXTERIOR_SILHOUETTE",
            cole_salience=0.95,
        )
        p1 = ParametricCurvePrimitive(
            curve_id=1,
            primitive_type="ARC_3D",
            control_points=c1_ctrl,
            knots=knots,
            degree=2,
            start_node_id=10,
            end_node_id=11,
            carrier_id=7,
            pixel_scale=0.01,
            role="CANONICAL_CIRCLE_ARC",
            ribbon=rib1,
        )
        p2 = ParametricCurvePrimitive(
            curve_id=2,
            primitive_type="ARC_3D",
            control_points=c2_ctrl,
            knots=knots,
            degree=2,
            start_node_id=11,
            end_node_id=10,
            carrier_id=7,
            pixel_scale=0.01,
            role="CANONICAL_CIRCLE_ARC",
            ribbon=rib2,
        )
        nodes = {
            10: JunctionNode(10, np.array([0.5, 0.0, 0.0]), [(1, 0), (2, 1)], kind="SMOOTH_CONTINUATION"),
            11: JunctionNode(11, np.array([-0.5, 0.0, 0.0]), [(1, 1), (2, 0)], kind="SMOOTH_CONTINUATION"),
        }
        carriers = {
            7: GeometricCarrierSpec(
                carrier_id=7,
                carrier_type="CIRCLE_3D",
                origin=np.zeros(3),
                axis_or_normal=np.array([0.0, 0.0, 1.0]),
                radius=0.5,
                is_closed_loop=True,
                member_curve_ids=[1, 2],
            )
        }
        net = CurveNetwork3D(scene_name="ring_test", curves={1: p1, 2: p2}, nodes=nodes, carriers=carriers)
        for explicit_topology in (False, True):
            with self.subTest(explicit_topology=explicit_topology):
                if explicit_topology:
                    net.metadata["canonical_shape_optimization"] = {"track_refinement": {}}
                chains = assemble_stroke_chains(net)
                self.assertEqual(len(chains), 1)
                self.assertTrue(chains[0].is_closed_loop)

        # Under strong taper preset, closed loop must NOT pinch down to min_taper_frac (0.10) at seam
        spec = get_npr_style_preset("eastern_baimiao_ink").with_layer_mixer(
            light_weight_gain=0.0,
            cavity_ao_gain=0.0,
            gravity_weight_gain=0.0,
            curvature_weight_gain=0.0,
            persp_scale_exp=0.0,
        )
        cues = NetworkSurfaceCues(
            p_med=0.01,
            gravity_up=np.array([0.0, 0.0, 1.0]),
            chain_cavity_ao=[np.zeros(len(chains[0].pts_3d))],
            chain_darker_albedo=[np.full((len(chains[0].pts_3d), 3), 0.2)],
            chain_brighter_lum=[np.full(len(chains[0].pts_3d), 0.5)],
            chain_albedo_step=[np.zeros(len(chains[0].pts_3d))],
        )
        view = _make_camera_view(0.0)
        geom = _make_flat_geom_buffer()
        plan = evaluate_view_stroke_plan(net, chains, cues, view, _DummyHorizonRenderer(0.01), geom, spec)
        ribs = plan.ribbons_by_category["EXTERIOR_SILHOUETTE"]
        self.assertEqual(len(ribs), 1)
        self.assertTrue(ribs[0].is_closed)
        w_ratio = float(np.min(ribs[0].width_px) / np.max(ribs[0].width_px))
        self.assertGreater(w_ratio, 0.96)

    def test_track_refinement_requires_an_explicit_join(self) -> None:
        x = (0.0, 0.1, 0.2, 0.21, 0.31)
        nodes = {i: JunctionNode(i, np.array([xi, 0.0, 0.0])) for i, xi in enumerate(x)}
        nodes[1].kind = "SMOOTH_CONTINUATION"

        def piece(curve_id: int, a: int, b: int, category: str = "SHARP_CREASE") -> ParametricCurvePrimitive:
            return ParametricCurvePrimitive(
                curve_id, "LINE_3D", np.stack([nodes[a].position, nodes[b].position]),
                np.array([0.0, 0.0, 1.0, 1.0]), 1, start_node_id=a, end_node_id=b, pixel_scale=0.01,
                ribbon=RibbonGeometry("DIHEDRAL_CREASE", np.array([[0., 0., 1.], [0., 0., 1.]]),
                                      cole_category=category),
            )

        net = CurveNetwork3D("track_test", curves={1: piece(1, 0, 1), 2: piece(2, 1, 2), 3: piece(3, 3, 4)}, nodes=nodes)
        net.rebuild_node_incidence()
        self.assertEqual([ch.curve_ids for ch in assemble_stroke_chains(net)], [[1, 2, 3]])

        track_refinement = {"gap_receipts": []}
        net.metadata["canonical_shape_optimization"] = {"track_refinement": track_refinement}
        self.assertEqual([ch.curve_ids for ch in assemble_stroke_chains(net)], [[1, 2], [3]])

        net.curves[4] = piece(4, 2, 3, "MATERIAL_ALBEDO_EDGE")
        net.rebuild_node_incidence()
        self.assertEqual([ch.curve_ids for ch in assemble_stroke_chains(net)], [[1, 2], [3], [4]])

        track_refinement["gap_receipts"].append({"curve_id": 4, "endpoint_node_ids": [2, 3]})
        self.assertEqual([ch.curve_ids for ch in assemble_stroke_chains(net)], [[1, 2, 4, 3]])

    def test_track_refinement_preserves_an_explicit_single_curve_loop(self) -> None:
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., 0., 0.]])
        knots = np.array([0., 0., 0., 0., .5, 1., 1., 1., 1.])
        curve = ParametricCurvePrimitive(1, "CUBIC_BSPLINE_3D", points, knots, 3, start_node_id=1, end_node_id=1)
        node = JunctionNode(1, points[0].copy(), kind="SMOOTH_CONTINUATION")
        net = CurveNetwork3D("loop_test", curves={1: curve}, nodes={1: node})
        net.metadata["canonical_shape_optimization"] = {"track_refinement": {}}
        net.rebuild_node_incidence()
        chains = assemble_stroke_chains(net)
        self.assertEqual(len(chains), 1)
        self.assertTrue(chains[0].is_closed_loop)

    def test_balanced_ink_weight_attenuates_visible_strokes_without_moving_them(self) -> None:
        points = np.array([[0., 0., 0.], [.10, 0., 0.], [.30, 0., 0.]])
        nodes = {i: JunctionNode(i, position) for i, position in enumerate(points)}
        nodes[1].kind = "SMOOTH_CONTINUATION"
        curves = {}
        for i in range(2):
            curves[i] = ParametricCurvePrimitive(
                i, "LINE_3D", points[i:i+2].copy(), np.array([0., 0., 1., 1.]), 1,
                start_node_id=i, end_node_id=i+1, pixel_scale=.01,
                ribbon=RibbonGeometry("DIHEDRAL_CREASE", np.tile([0., 0., 1.], (2, 1)),
                                      cole_category="OCCLUDING_CONTOUR"),
            )
        net = CurveNetwork3D("balanced_test", curves=curves, nodes=nodes)
        net.rebuild_node_incidence()
        optimization = {"track_refinement": {}}
        net.metadata["canonical_shape_optimization"] = optimization
        original = assemble_stroke_chains(net)
        self.assertEqual([item.curve_ids for item in original], [[0, 1]])
        self.assertEqual(original[0].ink_weight, 1.)

        optimization["balanced_refinement"] = {"ink_weights": {"0": .25}}
        balanced = assemble_stroke_chains(net)
        self.assertAlmostEqual(balanced[0].ink_weight, .75)
        n = len(original[0].pts_3d)
        cues = NetworkSurfaceCues(.01, np.array([0., 0., 1.]), [np.zeros(n)], [np.full((n, 3), .2)],
                                  [np.full(n, .5)], [np.zeros(n)])
        view = _make_camera_view(poison_rgb=True)
        geometry = _make_flat_geom_buffer()
        style = get_npr_style_preset("arch_pen_wash")
        renderer = _DummyHorizonRenderer(.01)
        plain, faded = [evaluate_view_stroke_plan(net, chains, cues, view, renderer, geometry, style)
                        for chains in (original, balanced)]
        self.assertTrue(plain.halo_ribbons)
        self.assertEqual(len(plain.halo_ribbons), len(faded.halo_ribbons))
        for a, b in zip(plain.halo_ribbons, faded.halo_ribbons):
            np.testing.assert_array_equal(a.uv, b.uv)
            np.testing.assert_allclose(b.width_px, (.46+.54*.75)*a.width_px)
            np.testing.assert_allclose(b.alpha, .75*a.alpha)
            self.assertAlmostEqual(b.halo_width_px, .75*a.halo_width_px)

    def test_npr_smooth_view_dependent_g1_width_and_halo_blending(self) -> None:
        curve = ParametricCurvePrimitive(
            7, "LINE_3D", np.array([[-.3, 0., 0.], [.3, 0., 0.]]), np.array([0., 0., 1., 1.]), 1,
            pixel_scale=.01, ribbon=RibbonGeometry("DIHEDRAL_CREASE", np.tile([0., 0., 1.], (2, 1)),
                                                   cole_category="SHARP_CREASE", cole_salience=.95),
        )
        net = CurveNetwork3D("blend", curves={7: curve})
        chains = assemble_stroke_chains(net)
        n = len(chains[0].pts_3d)
        cues = NetworkSurfaceCues(.01, np.array([0., 0., 1.]), [np.zeros(n)], [np.full((n, 3), .2)],
                                  [np.full(n, .5)], [np.zeros(n)])
        view = _make_camera_view(poison_rgb=True)
        style = get_npr_style_preset("arch_pen_wash")
        ribbons = []
        for w in (0.0, 0.5, 1.0):
            plan = evaluate_view_stroke_plan(net, chains, cues, view, _DummyHorizonRenderer(), _make_flat_geom_buffer(),
                                             style, view_g1_weights={7: w})
            rib, = plan.ribbons_by_category["SHARP_CREASE"]
            ribbons.append(rib)
            self.assertEqual(bool(plan.halo_ribbons), w > 0)
            self.assertEqual(plan.view_promoted_chain_count, int(w >= .5))
            self.assertAlmostEqual(plan.mean_view_promotion_weight, w)
        for attr in ("width_px", "alpha", "halo_width_px"):
            low, mid, high = [getattr(rib, attr) for rib in ribbons]
            self.assertTrue(np.all(high > low), attr)
            np.testing.assert_allclose(mid, .5 * (low + high))
        target = style.level_rules["EXTERIOR_SILHOUETTE"]
        base = style.level_rules["SHARP_CREASE"]
        np.testing.assert_allclose(ribbons[-1].width_px, ribbons[0].width_px * target.width_px / base.width_px)
        np.testing.assert_allclose(ribbons[-1].alpha, ribbons[0].alpha * target.opacity / base.opacity)
        self.assertAlmostEqual(ribbons[-1].halo_width_px, target.halo_width_px * view.width / 800)

    def test_hysteresis_visibility_bridges_glossy_microgap_not_real_occluder(self) -> None:
        p_med = 0.01
        arc_s = np.linspace(0.0, 0.30, 31)  # step = 1.0 * p_med
        raw_vis = np.ones(31, dtype=bool)
        raw_vis[12:17] = False  # 5 * p_med gap (< 8.5 * p_med)
        ndotv = np.full(31, 0.65)

        # Case A: surface-hugging glossy bump (dz_p = 4.0 < 18.0) -> bridged!
        dz_gloss = np.full(31, 4.0)
        v_gloss = compute_hysteresis_visibility(raw_vis, dz_gloss, ndotv, arc_s, p_med, max_gap_p=8.5)
        self.assertTrue(np.all(v_gloss[12:17] > 0.40))

        # Case B: genuine foreground stem occluder (dz_p = 34.0 >= 18.0) -> stays occluded!
        dz_occ = np.zeros(31)
        dz_occ[12:17] = 34.0
        v_occ = compute_hysteresis_visibility(raw_vis, dz_occ, ndotv, arc_s, p_med, max_gap_p=8.5)
        np.testing.assert_allclose(v_occ[12:17], 0.0, atol=1e-6)

    def test_3d_arclength_texture_and_stipples_are_view_stationary(self) -> None:
        s_norm = np.linspace(0.0, 60.0, 120)
        z_cam = np.full(120, 3.0)
        m1 = _self_similar_paper_modulation(s_norm, z_cam, 3.0, phase_seed=12.4, dry_brush_strength=0.55)
        m2 = _self_similar_paper_modulation(s_norm, z_cam, 3.0, phase_seed=12.4, dry_brush_strength=0.55)
        np.testing.assert_allclose(m1, m2, atol=1e-12)
        self.assertLess(float(np.min(m1)), 0.85)

        # 3D stipple curve rotated between two views keeps stationary 3D dot count under uniform ambient
        ctrl = np.array([[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float64)
        knots = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        rib = RibbonGeometry(
            edge_class="SURFACE_STRIPE",
            control_normals=np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]]),
            cole_category="SHADING_DETAIL_LINE",
            cole_salience=0.80,
        )
        c = ParametricCurvePrimitive(1, "LINE_3D", ctrl, knots, 1, pixel_scale=0.006, ribbon=rib)
        net = CurveNetwork3D("stipple_test", curves={1: c})
        chains = assemble_stroke_chains(net)
        cues = NetworkSurfaceCues(
            p_med=0.006,
            gravity_up=np.array([0.0, 0.0, 1.0]),
            chain_cavity_ao=[np.full(len(chains[0].pts_3d), 0.8)],
            chain_darker_albedo=[np.full((len(chains[0].pts_3d), 3), 0.2)],
            chain_brighter_lum=[np.full(len(chains[0].pts_3d), 0.3)],
            chain_albedo_step=[np.zeros(len(chains[0].pts_3d))],
        )
        spec = get_npr_style_preset("scientific_stipple_engraving")
        geom = _make_flat_geom_buffer()
        p_a = evaluate_view_stroke_plan(net, chains, cues, _make_camera_view(0.0), _DummyHorizonRenderer(0.006), geom, spec)
        p_b = evaluate_view_stroke_plan(net, chains, cues, _make_camera_view(0.08), _DummyHorizonRenderer(0.006), geom, spec)
        self.assertGreater(len(p_a.stipple_dots), 8)
        self.assertEqual(len(p_a.stipple_dots), len(p_b.stipple_dots))

    def test_depth_gated_c2_occlusion_halo_cuts_rear_line_preserves_codepth_corner(self) -> None:
        h, w = 128, 128
        under = np.ones((h, w, 3), dtype=np.float32)
        # Rear horizontal C3 crease at y = 44, depth = 4.0
        rear_crease = VisibleStrokeRibbon(
            chain_id=1,
            cole_category="SHARP_CREASE",
            role="PRIMARY",
            layer_tag="SHARP_CREASE",
            uv=np.array([[20.0, 44.0], [64.0, 44.0], [108.0, 44.0]]),
            width_px=np.full(3, 2.2),
            rgb=np.zeros((3, 3)),
            alpha=np.ones(3),
            depth=np.full(3, 4.0),
        )
        # Co-depth horizontal C3 crease at y = 84, depth = 2.0 (touching foreground contour at same 3D depth)
        codepth_crease = VisibleStrokeRibbon(
            chain_id=2,
            cole_category="SHARP_CREASE",
            role="PRIMARY",
            layer_tag="SHARP_CREASE",
            uv=np.array([[20.0, 84.0], [64.0, 84.0], [108.0, 84.0]]),
            width_px=np.full(3, 2.2),
            rgb=np.zeros((3, 3)),
            alpha=np.ones(3),
            depth=np.full(3, 2.0),
        )
        # Foreground vertical C2 occluding contour at x = 64, depth = 2.0, halo = 4.0 px
        fg_occ = VisibleStrokeRibbon(
            chain_id=3,
            cole_category="OCCLUDING_CONTOUR",
            role="PRIMARY",
            layer_tag="OCCLUDING_CONTOUR",
            uv=np.array([[64.0, 16.0], [64.0, 64.0], [64.0, 112.0]]),
            width_px=np.full(3, 2.4),
            rgb=np.zeros((3, 3)),
            alpha=np.ones(3),
            depth=np.full(3, 2.0),
            halo_width_px=4.0,
        )
        plan = ViewStrokePlan(
            scene_name="halo_test",
            view_name="v0",
            style_name="arch_pen_wash",
            width=w,
            height=h,
            ribbons_by_category={
                "SHARP_CREASE": [rear_crease, codepth_crease],
                "OCCLUDING_CONTOUR": [fg_occ],
            },
        )
        comp = render_personalized_npr_from_plan(under, plan, p_med=0.01, supersample=3)
        # Check halo zone 3 pixels to the left of x=64 (x=61):
        # At y=44 (deeper rear line), halo must restore white paper (> 0.75)!
        # At y=84 (co-depth corner), C3 stroke must stay dark (< 0.25)!
        rear_halo_lum = float(np.mean(comp[44, 61]))
        corner_lum = float(np.mean(comp[84, 61]))
        self.assertGreater(rear_halo_lum, 0.72)
        self.assertLess(corner_lum, 0.25)

    def test_1shot_reference_calibration_mixer_and_json_roundtrip(self) -> None:
        # Create synthetic warm sketch reference image
        ref = np.full((240, 240, 3), (246, 240, 226), dtype=np.uint8)
        cv2.line(ref, (30, 40), (210, 40), (28, 22, 18), thickness=6, lineType=cv2.LINE_AA)
        cv2.line(ref, (30, 100), (210, 100), (28, 22, 18), thickness=3, lineType=cv2.LINE_AA)
        cv2.line(ref, (30, 160), (210, 160), (28, 22, 18), thickness=1, lineType=cv2.LINE_AA)

        cal_spec, diag = calibrate_style_from_reference_image(ref, base_preset="arch_pen_wash")
        self.assertFalse(diag["dark_canvas"])
        self.assertGreater(
            cal_spec.level_rules["EXTERIOR_SILHOUETTE"].width_px,
            cal_spec.level_rules["MATERIAL_ALBEDO_EDGE"].width_px,
        )

        # Test all 5 presets, pure-line conversion, 6-channel mixer, and safe JSON roundtrip
        self.assertEqual(len(SIGNATURE_NPR_PRESET_ORDER), 5)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for p_name in SIGNATURE_NPR_PRESET_ORDER:
                sp = get_npr_style_preset(p_name)
                pure = sp.with_pure_line_paper()
                self.assertEqual(pure.underpaint_mode, "paper_grain")
                mixed = sp.with_layer_mixer(
                    {"EXTERIOR_SILHOUETTE": {"width_scale": 1.25, "halo_px": 2.5}},
                    role_overrides={"CANONICAL_COAXIAL_ARC": {"width_px": 1.3}},
                )
                j_path = mixed.save_json(td_path / f"{p_name}.json", allowed_root=td_path)
                reloaded = mixed.load_json(j_path, allowed_root=td_path)
                self.assertAlmostEqual(
                    reloaded.level_rules["EXTERIOR_SILHOUETTE"].halo_width_px, 2.5, places=4
                )

    def test_svg_export_xml_validity_escaping_and_traversal_guard(self) -> None:
        plan = ViewStrokePlan(
            scene_name='scene_<"quote">&test',
            view_name="v_1&2",
            style_name="scientific_stipple_engraving",
            width=200,
            height=200,
            ribbons_by_category={
                "EXTERIOR_SILHOUETTE": [
                    VisibleStrokeRibbon(
                        chain_id=0,
                        cole_category="EXTERIOR_SILHOUETTE",
                        role='ROLE_<"A">&B',
                        layer_tag="EXTERIOR_SILHOUETTE",
                        uv=np.array([[20.0, 20.0], [80.0, 40.0], [140.0, 30.0]]),
                        width_px=np.array([1.2, 2.6, 1.0]),
                        rgb=np.full((3, 3), 0.1),
                        alpha=np.full(3, 0.95),
                        depth=np.full(3, 2.5),
                        halo_width_px=1.8,
                    )
                ]
            },
            stipple_dots=[
                StippleDot2D(1, "SHADING_DETAIL_LINE", (60.0, 90.0), 1.1, (0.15, 0.15, 0.2), 0.8, 2.6)
            ],
        )
        spec = get_npr_style_preset("scientific_stipple_engraving")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            svg_p = export_layered_npr_svg(td_path / "out.svg", plan, spec, allowed_root=td_path)
            root = ET.fromstring(svg_p.read_bytes())
            self.assertTrue(root.tag.endswith("svg"))
            ids = {el.attrib.get("id") for el in root.iter() if "id" in el.attrib}
            self.assertIn("C1_EXTERIOR_SILHOUETTE", ids)
            self.assertIn("C6_SHADING_DETAIL_LINE", ids)

            # Path traversal outside allowed_root MUST fail closed
            with self.assertRaises(ValueError):
                export_layered_npr_svg(td_path / "../escape.svg", plan, spec, allowed_root=td_path)

    def test_zero_test_view_leakage_with_poisoned_view_rgb(self) -> None:
        poisoned_view = _make_camera_view(0.0, w=128, h=128, poison_rgb=True)
        geom = _make_flat_geom_buffer(128, 128)
        sh_synthetic = np.full((128, 128, 3), 0.65, dtype=np.float32)

        for p_name in SIGNATURE_NPR_PRESET_ORDER:
            spec = get_npr_style_preset(p_name)
            under = render_surface_underpainting(
                poisoned_view, spec, geom, sh_rgb_buf=sh_synthetic
            )
            self.assertTrue(np.all(np.isfinite(under)))
            self.assertEqual(under.shape, (128, 128, 3))


if __name__ == "__main__":
    unittest.main()
