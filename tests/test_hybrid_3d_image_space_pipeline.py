from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from scipy.spatial import cKDTree
from plyfile import PlyData, PlyElement

from test_image_space_line_layer import line, scene
from vec_spline3d_universal import image_space_line_layer as image_lines
from vec_spline3d_universal import npr_layered_renderer as renderer
from vec_spline3d_universal.image_space_line_layer import (
    ImageSpaceLineConfig, ImageSpaceStroke2D, TemporalImageSpaceState, _geom_response, _nms, extract_depth_coupled_image_space_lines,
    fuse_image_space_endpoints_to_3d_backbone, project_3d_backbone_polylines,
)
from vec_spline3d_universal.g2_wireframe_optimizer import promote_and_regularize_architectural_g2_frames
from vec_spline3d_universal.image_space_line_layer import _fair_uv, prune_network_to_g1_g2_backbone
from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
from vec_spline3d_universal.npr_stroke_physics import (
    assemble_stroke_chains, evaluate_view_stroke_plan, precompute_network_surface_cues,
)
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.schema import COLE_GRADES, CurveNetwork3D, clamped_uniform_knots


def stroke(view, layer="IS_DEPTH_GEOM"):
    uv = np.column_stack((np.arange(13.5, 34.), np.full(21, 15.)))
    depth = np.full(len(uv), 2.)
    camera = np.column_stack(((uv - [view.cx, view.cy]) / [view.fx, view.fy], np.ones(len(uv))))
    points = (camera * depth[:, None]) @ view.c2w[:3, :3].T + view.cam_center
    return ImageSpaceStroke2D(7, layer, "", uv, depth, points, np.tile([0., 0., -1.], (len(uv), 1)),
                              np.full_like(points, .4), .8, .123)


def write_surface(path):
    fields = ["x", "y", "z", "opacity", "rot_0", "rot_1", "rot_2", "rot_3",
              "scale_0", "scale_1", "scale_2"]
    fields += [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    data = np.zeros(3, dtype=[(f, "f4") for f in fields])
    data["z"], data["rot_0"], data["scale_2"] = 2., 1., -2.
    data["x"] = [0., .25, .5]
    PlyData([PlyElement.describe(data, "vertex")]).write(path)


class HybridPipelineTests(unittest.TestCase):
    def test_macro_g2_floor_preserves_protected_roles_and_strong_straight_bars(self):
        micro = line(0, COLE_GRADES[1])
        curves = {k: replace(micro, curve_id=k) for k in range(6000)}
        for k, grade, role, length, angle in (
                (0, 0, "PRIMARY", 1., 0.), (1, 1, "CANONICAL_RECTANGLE_EDGE", 1., 0.),
                (2, 1, "CLOSED_CIRCLE_ARC", 1., 0.), (3, 1, "STRUCTURAL", 7.25, 0.),
                (4, 1, "STRUCTURAL", 9.5, 46.), (5, 1, "STRUCTURAL", 9.5, 45.),
                (6, 1, "STRUCTURAL", 15., 0.)):
            c = line(k, COLE_GRADES[grade], role)
            c.control_points[1, 0] = length
            c.ribbon.planar_dihedral_deg = angle
            curves[k] = c
        for n, expected in ((500, set(range(500))), (2500, set(range(7))),
                            (6000, {0, 1, 2, 4, 6})):
            net = CurveNetwork3D("fixture", {k: curves[k] for k in range(n)})
            hr = Mock(net=net, p_med=1., core_net_tree=None)
            kept = image_lines.drawable_backbone(net, hr, ImageSpaceLineConfig(enable_backbone_dedup_purify=False))
            self.assertEqual(set(kept.curves), expected)

    def test_parallel_nms_keeps_crossing_and_distant_mullion(self):
        net = CurveNetwork3D("fixture")
        for k, (a, b) in enumerate([((0, 0), (80, 0)), ((79, 2), (1, 2)),
                                    ((40, -40), (40, 40)), ((0, 5), (80, 5)),
                                    ((0, 12), (0, 12)), ((0, 15), (1, 15))]):
            c = line(k, COLE_GRADES[1 if k == 1 else 0])
            c.control_points[:, :2] = [a, b]
            net.curves[k] = c
        net.curves[5].role = "CLOSED_CIRCLE_ARC"
        hr = Mock(net=net, p_med=1., core_net_tree=None)
        kept = image_lines.drawable_backbone(net, hr, ImageSpaceLineConfig())
        self.assertEqual(set(kept.curves), {0, 2, 3, 5})

    def test_sparse_nms_keeps_a_beam_that_extends_past_partial_neighbors(self):
        curves = {}
        # The G2 beam has two higher-priority parallel neighbors. Each covers half.
        for k, (start, end, y, grade) in enumerate(((0, 39, 1, 0), (40, 80, 2, 0),
                                                    (0, 80, 0, 1), (80, 0, 0, 1))):
            curve = line(k, COLE_GRADES[grade])
            curve.control_points[:, :2] = [[start, y], [end, y]]
            curves[k] = curve
        hr = Mock(p_med=1., core_net_tree=None)
        for items in (curves.items(), reversed(list(curves.items()))):
            net = CurveNetwork3D("fixture", dict(items))
            self.assertEqual(set(image_lines.drawable_backbone(net, hr, ImageSpaceLineConfig()).curves),
                             {0, 1, 2})

    def test_2500_curve_foliage_keeps_unattached_short_leaves(self):
        filler = line(-1, COLE_GRADES[1])
        net = CurveNetwork3D("foliage", {k: replace(filler, curve_id=k) for k in range(2500)})
        for k, length in enumerate((10., 12., 15.)):
            leaf = line(k, COLE_GRADES[1])
            leaf.control_points[:, :2] = [[0., 40. * k], [length, 40. * k]]
            net.curves[k] = leaf
        kept = image_lines.drawable_backbone(net, Mock(p_med=1.), ImageSpaceLineConfig())
        self.assertEqual(set(kept.curves), {0, 1, 2})

    def test_dense_attachments_scribble_and_second_pass_orphan(self):
        net = CurveNetwork3D("fixture")
        def add(points, kind="LINE_3D", grade=1):
            k = len(net.curves)
            c = line(k, COLE_GRADES[grade])
            ctrl = np.column_stack((points, np.zeros(len(points))))
            degree = min(3, len(points) - 1)
            net.curves[k] = replace(c, primitive_type=kind, control_points=ctrl, degree=degree,
                                    knots=clamped_uniform_knots(len(points), degree))
            return k

        # A long beam and a short high-dihedral crossbar ending on two beams.
        first = add([(0, 0), (80, 0)])
        second = add([(0, 15), (80, 15)])
        crossbar = add([(40, 0), (40, 15)])
        net.curves[crossbar].ribbon.planar_dihedral_deg = 60.
        add([(60, 0), (60, -18)])  # one attached end
        add([(120, 0), (147, 0)])  # isolated dash
        add([(180, 0), (180, 12)], grade=0)
        add([(200, 0), (200, 50), (230, -50), (230, 0)], "CUBIC_BSPLINE_3D")
        add([(230, 0), (259, 0)])  # loses sole attachment when the spline is dropped
        arc = add([(300, 0), (321.2132, 8.7868), (330, 30)], "ARC_3D")
        circle = add([(400, 0), (420, 20), (440, 0)], "ARC_3D")
        net.curves[circle].role = "CLOSED_CIRCLE_ARC"
        filler = line(-1, COLE_GRADES[1])
        net.curves.update({k: replace(filler, curve_id=k) for k in range(len(net.curves), 3000)})
        hr = Mock(net=net, p_med=1., core_net_tree=None)
        kept = image_lines.drawable_backbone(net, hr, ImageSpaceLineConfig())
        self.assertEqual(set(kept.curves), {first, second, crossbar, arc, circle})

    def test_fairing_preserves_spline_endpoints_metadata_and_original(self):
        x = np.linspace(0., 100., 12)
        ctrl = np.column_stack((x, np.tile([1.5, -1.5], 6), np.zeros_like(x)))
        c = replace(line(0, COLE_GRADES[0]), primitive_type="CUBIC_BSPLINE_3D",
                    control_points=ctrl.copy(), degree=3, knots=clamped_uniform_knots(len(x), 3))
        arc = replace(c, curve_id=1, control_points=np.column_stack(
            (x, 40. + 20. * np.sin(np.linspace(0., np.pi, len(x))), np.zeros_like(x))))
        net = CurveNetwork3D("fixture", {0: c, 1: arc})
        kept = image_lines.drawable_backbone(net, Mock(p_med=1., core_net_tree=None), ImageSpaceLineConfig())
        straight = kept.curves[0]
        np.testing.assert_array_equal(straight.control_points, np.linspace(ctrl[0], ctrl[-1], len(ctrl)))
        np.testing.assert_array_equal(straight.evaluate()[1][[0, -1]], ctrl[[0, -1]])
        self.assertAlmostEqual(straight.arc_length(), np.linalg.norm(ctrl[-1] - ctrl[0]))
        self.assertIs(straight.ribbon, c.ribbon)
        np.testing.assert_array_equal(straight.knots, c.knots)
        np.testing.assert_array_equal(c.control_points, ctrl)
        self.assertIs(kept.curves[1], arc)

    def test_fairing_respects_both_absolute_and_relative_deviation_limits(self):
        for length, bow, noise in ((150., 3.4, 1.5), (60., 2.6, .9)):
            with self.subTest(length=length):
                x = np.linspace(0., length, 12)
                y = bow * np.sin(np.pi * x / length) + np.tile([noise, -noise], 6)
                y[[0, -1]] = 0.
                curve = replace(line(0, COLE_GRADES[0]), primitive_type="CUBIC_BSPLINE_3D",
                                control_points=np.column_stack((x, y, np.zeros_like(x))),
                                degree=3, knots=clamped_uniform_knots(len(x), 3))
                shape = image_lines._backbone_shape(curve, 1.)
                self.assertLessEqual(shape.tort, 1.07)
                self.assertGreater(shape.flips, 0)
                self.assertGreater(shape.deviation, min(3., .032 * length))
                self.assertLess(shape.deviation, max(3., .032 * length))
                net = CurveNetwork3D("fixture", {0: curve})
                kept = image_lines.drawable_backbone(net, Mock(p_med=1., core_net_tree=None),
                                                     ImageSpaceLineConfig())
                self.assertIs(kept.curves[0], curve)

    def test_parallel_profile_rows_preserve_coordinates_neighbors_and_stencil(self):
        rng = np.random.default_rng(2026)
        rgb = rng.random((512, 512), dtype=np.float32)
        ridge = rgb > .5
        ridge[128:256] = False  # One worker has no profiles.
        def fit(image, field, centers, cfg):
            y, x = np.nonzero(centers)
            return dict(xy=np.stack((x, y), axis=-1), offsets=np.array([-1, 1]),
                        samples=image[np.clip(y[:, None] + [-1, 1], 0, 511), x[:, None]])
        expected = fit(rgb, None, ridge, None)
        actual = image_lines._parallel_profile_fitter(fit)(rgb, None, ridge, None)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])

    def test_remote_crease_visibility_uses_visible_surface_and_protects_primary_contours(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        net = CurveNetwork3D("table", {0: line(0, COLE_GRADES[0]), 1: line(1, COLE_GRADES[1]),
                                       2: line(2, COLE_GRADES[1], "CANONICAL_RECTANGLE_EDGE")})
        hr = Mock(p_med=.1)
        hr.is_in_foreground_core.side_effect = lambda pts, **kw: pts[:, 2] < 1.5
        cfg = ImageSpaceLineConfig()
        centers = image_lines.remote_crease_centers(net, hr, cfg)
        self.assertEqual(set(centers), {1})
        geom.depth.fill(2.)
        self.assertEqual(image_lines.background_creases_in_view(centers, hr, view, geom, cfg), {1})
        geom.depth.fill(1.)
        self.assertFalse(image_lines.background_creases_in_view(centers, hr, view, geom, cfg))

    def test_soft_detail_depth_exclusion_core_and_temporal_reprojection(self):
        view, geom, rgb = scene()
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        geom.alpha[:, :12] = 0.
        detector = Mock()
        def analyze(surface, config):
            np.testing.assert_equal(surface, rgb)
            self.assertEqual(config["scales"], [1.4, 2.8, 5.6])
            normal = np.zeros_like(surface[..., :2])
            normal[..., 0] = 1.
            return dict(structural=surface[..., 0], detail=np.zeros_like(geom.depth), normal=normal)
        detector.analyze.side_effect = analyze
        detector.ink.side_effect = lambda response, **kw: (1. - response)[..., None]
        cfg = ImageSpaceLineConfig(enable_depth_geom=False, enable_flow_appearance=False,
                                   enable_specular_accent=False)
        state = TemporalImageSpaceState()
        rgb.fill(.8)
        rgb[:, 60:64] = .4
        lines = [(np.array([[40., 8.], [40., 52.]]), np.full(2, 2.))]
        with patch.object(image_lines, "_get_c2l50_boundary", return_value=detector):
            first = extract_depth_coupled_image_space_lines(view, geom, rgb, lines, config=cfg, temporal_state=state)
            self.assertEqual(first.soft_detail_ink[32, 40], 0.)
            self.assertTrue(0. < first.soft_detail_ink[32, 42] < .8)
            self.assertEqual(first.soft_detail_ink[32, 3], 0.)
            np.testing.assert_allclose(state.prev_soft_ink, rgb[..., 0])
            np.testing.assert_allclose(first.soft_detail_dark_rgb[32, 59], .4)
            # Move the camera four pixels along its local x axis at depth 2.
            pose = view.c2w.copy()
            pose[:3, 3] += pose[:3, 0] * (4. * 2. / view.fx)
            moved = replace(view, c2w=pose, w2c=np.linalg.inv(pose), cam_center=pose[:3, 3])
            rgb.fill(0.)
            geom.depth[:, 80:] = 4.
            second = extract_depth_coupled_image_space_lines(moved, geom, rgb, [], config=cfg, temporal_state=state)
            self.assertAlmostEqual(second.soft_detail_ink[32, 40], .8 * cfg.temporal_blend, places=5)
            self.assertAlmostEqual(second.soft_detail_ink[32, 57], .4 * cfg.temporal_blend, places=5)
            self.assertEqual(second.soft_detail_ink[32, 90], 0.)
            np.testing.assert_equal(second.soft_detail_depth, np.where(geom.alpha > .7, geom.depth, 0.))
            rgb.fill(.8)
            front = extract_depth_coupled_image_space_lines(view, geom, rgb,
                      [(lines[0][0], np.full(2, 3.))], config=cfg)
            self.assertAlmostEqual(front.soft_detail_ink[32, 40], .8, places=5)

    def test_soft_detail_halo_removes_only_deeper_ink(self):
        view, geom, _ = scene()
        net = CurveNetwork3D("fixture")
        depth = np.full_like(geom.depth, 2.)
        depth[:32] = 4.
        layer = image_lines.ImageSpaceLineLayerResult([], None, None, None, {},
                    np.ones_like(depth), depth, np.zeros_like(geom.normal_world))
        style = get_npr_style_preset("arch_pen_wash")
        plan = evaluate_view_stroke_plan(net, [], precompute_network_surface_cues(net, []),
                                         view, None, geom, style, image_space_result=layer)
        contour = renderer.VisibleStrokeRibbon(1, "OCCLUDING_CONTOUR", "PRIMARY", "C2",
                      np.array([[50., 8.], [50., 54.]]), np.ones(2), np.zeros((2, 3)),
                      np.ones(2), np.full(2, 2.), halo_width_px=5.)
        plan.ribbons_by_category["OCCLUDING_CONTOUR"].append(contour)
        pixels = renderer.render_personalized_npr_from_plan(np.ones_like(geom.normal_world), plan, .01,
                                                            supersample=3)
        self.assertGreater(pixels[20, 47].mean(), .72)
        self.assertLess(pixels[40, 47].mean(), .3)

    def test_detector_fallback_preserves_vector_predictions(self):
        from scripts.run_hybrid_3d_image_space_experiment import _predictions

        view, geom, rgb = scene()
        state = TemporalImageSpaceState(prev_soft_ink=np.ones_like(geom.depth))
        cfg = ImageSpaceLineConfig(c2l_code_dir=str(Path(__file__).parent / "missing_detector"))
        res = extract_depth_coupled_image_space_lines(view, geom, rgb, [], config=cfg, temporal_state=state)
        self.assertIsNone(state.prev_soft_ink)
        self.assertIsNone(res.soft_detail_ink)
        pred = _predictions(res)
        np.testing.assert_equal(pred["hybrid_all_layers"], res.backbone_cov_mask |
                                image_lines.rasterize_image_space_strokes_mask(res.strokes, *geom.depth.shape))

    def test_soft_raster_uses_only_glints_and_salient_geometry_vectors(self):
        view, geom, _ = scene()
        net = CurveNetwork3D("test")
        strokes = [replace(stroke(view, layer), stroke_id=k, salience=salience)
                   for k, (layer, salience) in enumerate((("IS_DEPTH_GEOM", .70), ("IS_DEPTH_GEOM", .69),
                                                           ("IS_FLOW_APPEARANCE", .90), ("IS_SPECULAR_ACCENT", .80)))]
        layer = image_lines.ImageSpaceLineLayerResult(strokes, None, None, None, {}, np.ones_like(geom.depth))
        style = get_npr_style_preset("arch_pen_wash")
        plan = evaluate_view_stroke_plan(net, [], precompute_network_surface_cues(net, []), view, None, geom,
                                         style, image_space_result=layer)
        ribs = [r for group in plan.ribbons_by_category.values() for r in group] + plan.glint_ribbons
        self.assertEqual({r.chain_id for r in ribs}, set(range(4)))
        self.assertEqual({r.chain_id for r in ribs if r.rasterize}, {0, 3})
        self.assertEqual(plan.soft_detail_opacity, .86)

    def test_dense_crease_technical_pen_width(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth.fill(2.)
        net = CurveNetwork3D("fixture", {0: line(0, COLE_GRADES[1])})
        chains = assemble_stroke_chains(net)
        cues = precompute_network_surface_cues(net, chains)
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.bind_network(net)
        style = get_npr_style_preset("ligne_claire_cel")
        # Below-salience neighbors count toward scene density while the test measures one visible crease.
        neighbor = replace(chains[0], cole_salience=-1.)
        widths = []
        for n in (1, 1200):
            neighbors = [replace(neighbor, chain_id=k) for k in range(1, n)]
            bank = replace(cues, chain_cavity_ao=cues.chain_cavity_ao * n,
                           chain_brighter_lum=cues.chain_brighter_lum * n,
                           chain_darker_albedo=cues.chain_darker_albedo * n)
            plan = evaluate_view_stroke_plan(net, chains + neighbors, bank, view, hr, geom, style,
                                             cached_dyn_prims=[])
            ribbon, = plan.ribbons_by_category["SHARP_CREASE"]
            widths.append(ribbon.width_px.max())
        self.assertLess(widths[1], .8 * widths[0])

    def test_fold_corroboration_and_curly_micro_arc_rejection(self):
        view, geom, rgb = scene()
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        cfg = ImageSpaceLineConfig(enable_flow_appearance=False)
        straight = np.column_stack((np.arange(20, 36), np.full(16, 20)))
        curly = np.array([(20, y) for y in range(20, 24)] +
                         [(x, 23) for x in range(21, 26)] + [(25, y) for y in (22, 21, 20)])
        zero = np.zeros_like(geom.depth)
        one = np.ones_like(zero)
        for chain, fold, energy, expected in (
                (curly, 23., .04, 0), (curly, 23., .10, 0), (curly, 23., .14, 1),
                (straight, 23., .14, 1), (straight, 40., .04, 1), (straight[:11], 40., .04, 0)):
            with self.subTest(fold=fold, energy=energy, length=len(chain)):
                raw = zero.copy()
                x, y = chain.T
                raw[y + 1, x] = energy
                with patch.object(image_lines, "_chains", return_value=[chain]), patch.object(
                    image_lines, "_geom_response", return_value=(zero, one * fold, one, zero, one, zero)
                ), patch.object(image_lines, "_appearance_response",
                                return_value=(raw, one, zero, zero, zero, zero, zero)) as response:
                    result = extract_depth_coupled_image_space_lines(view, geom, rgb, [], config=cfg)
                response.assert_called_once()
                self.assertEqual(result.stats["is_depth_geom_count"], expected)

    def test_dense_backbone_prunes_only_isolated_redundant_g2(self):
        net = CurveNetwork3D("fixture")
        def add(x, y, length, grade=1, role="STRUCTURAL"):
            i = len(net.curves)
            curve = line(i, COLE_GRADES[grade], role)
            curve.control_points[:, :2] = [[x, y], [x + length, y]]
            net.curves[i] = curve
            return i

        add(-8., -3., 16.)
        add(-8., 3., 16.)
        isolated = add(-1., 0., 2.)
        add(9., 3., 2.)  # anchored to the second structural curve
        add(-1., 5., 2., grade=0)
        add(-1., -6., 2., role="CANONICAL_RECTANGLE_EDGE")
        add(-1., 9., 2., role="CLOSED_CIRCLE_ARC")
        steep = add(-5., 0., 1.)
        net.curves[steep].ribbon.planar_dihedral_deg = 52.
        add(50., 0., 2.)  # outside the structural neighborhood
        while len(net.curves) < 1499:
            add(100. + 20. * len(net.curves), 0., 9.)
        hr = Mock(net=net, p_med=1., core_net_tree=None)
        cfg = ImageSpaceLineConfig(enable_backbone_dedup_purify=False)
        self.assertEqual(set(image_lines.drawable_backbone(net, hr, cfg).curves), set(net.curves))
        add(100., 0., 9.)
        kept = image_lines.drawable_backbone(net, hr, cfg)
        self.assertEqual(set(net.curves) - set(kept.curves), {isolated})
        self.assertEqual(set(image_lines.drawable_backbone(net, hr, replace(
            cfg, enable_clutter_indication=False)).curves), set(net.curves))

    def test_projected_length_hierarchy_for_g2(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth.fill(2.)
        style = get_npr_style_preset("ligne_claire_cel")
        peaks = []
        for length in (8., 40.):
            curve = line(0, COLE_GRADES[1])
            curve.control_points[-1, 0] = length * 2. / view.fx
            net = CurveNetwork3D("fixture", {0: curve})
            chains = assemble_stroke_chains(net)
            cues = precompute_network_surface_cues(net, chains)
            hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
            hr.bind_network(net)
            plan = evaluate_view_stroke_plan(net, chains, cues, view, hr, geom, style,
                                             cached_dyn_prims=[])
            ribbon, = plan.ribbons_by_category["SHARP_CREASE"]
            peaks.append((ribbon.width_px.max(), ribbon.alpha.max()))
        self.assertLess(peaks[0][0], .8 * peaks[1][0])
        self.assertLess(peaks[0][1], .7 * peaks[1][1])

    def test_architectural_frame_rescues_window_jambs_and_mullions(self):
        net = CurveNetwork3D("fixture", metadata={"median_pixel_scale": 1.})
        def bar(start, end, grade):
            i = len(net.curves)
            c = line(i, COLE_GRADES[grade - 1])
            c.control_points = np.array([start, end], dtype=float)
            c.start_node_id = c.end_node_id = -1
            c.ribbon.cole_salience = .4
            net.curves[i] = c
            return c

        for k in range(12):
            x = 100*k
            bar((x, 0, 0), (x+40, 0, 0), 2)
            bar((x, 32, 0), (x+40, 32, 0), 2)
            bar((x, 0, 0), (x, 32, 0), 2)
            jamb = bar((x+39.7, 1, 0), (x+40.3, 31, 0), 3)
            mullion = bar((x+20, 2, 0), (x+20, 30, 0), 4)
            bar((x+1, 16, 0), (x+39, 16, 0), 3)

        # A detached facade bar has two coplanar neighbors, while its
        # counterpart on a different depth sheet has no facade support.
        grid = bar((0, 46, 0), (40, 46, 0), 4)
        remote = bar((0, 46, 12), (40, 46, 12), 4)
        texture = bar((0, 12, 0), (40, 12, 0), 5)
        curved = bar((0, 24, 0), (40, 24, 0), 3)
        curved.primitive_type, curved.degree = "CUBIC_BSPLINE_3D", 2
        curved.knots = np.array([0., 0., 0., 1., 1., 1.])
        curved.control_points = np.array([[0., 24., 0.], [20., 75., 0.], [40., 24., 0.]])
        rail = bar((0, 100, 0), (20, 100, 0), 2)
        duplicate = bar((4, 101, 0), (18, 101, 0), 2)
        fragment = bar((40, 101.8, 0), (24, 101.8, 0), 2)
        # Crosses a G2 rail in its interior, beyond endpoint attachment range.
        cross = bar((10, 85, 0), (10, 115, 0), 3)

        backbone, summary = prune_network_to_g1_g2_backbone(net)
        stats = summary["architectural_g2_rescue"]
        self.assertTrue(stats["activated"])
        self.assertEqual(stats["promoted_g3_to_g2"], 25)
        self.assertEqual(stats["promoted_g4_to_g2"], 13)
        self.assertGreater(stats["axis_straightened"], 0)
        self.assertGreater(stats["corners_snapped"], 0)
        self.assertGreater(stats["t_junctions_snapped"], 0)
        for c in (jamb, mullion, grid, cross):
            saved = backbone.curves[c.curve_id]
            self.assertEqual(saved.ribbon.cole_grade, COLE_GRADES[1])
            self.assertGreaterEqual(saved.ribbon.cole_salience, .72)
            self.assertEqual(saved.primitive_type, "LINE_3D")
        for c in (curved, texture, remote, duplicate, fragment):
            self.assertNotIn(c.curve_id, backbone.curves)
        np.testing.assert_allclose(backbone.curves[rail.curve_id].control_points[:, 0], [0., 40.])
        self.assertEqual(stats["collinear_bridged"], 1)
        self.assertEqual(stats["duplicates_absorbed"], 1)
        for c in (jamb, mullion):
            xyz = backbone.curves[c.curve_id].control_points
            np.testing.assert_allclose(xyz[:, 1], [0., 32.], atol=1e-8)
            self.assertAlmostEqual(xyz[0, 0], xyz[1, 0])
        self.assertEqual(backbone.nodes[backbone.curves[jamb.curve_id].start_node_id].degree, 2)
        self.assertEqual(jamb.ribbon.cole_grade, COLE_GRADES[2])
        self.assertEqual(mullion.ribbon.cole_grade, COLE_GRADES[3])
        before = curved.control_points.copy()
        promote_and_regularize_architectural_g2_frames(net)
        np.testing.assert_equal(curved.control_points, before)
        self.assertEqual(curved.ribbon.cole_grade, COLE_GRADES[2])
        self.assertEqual(texture.ribbon.cole_grade, COLE_GRADES[4])

    def test_curved_isotropic_network_skips_frame_rescue(self):
        rng = np.random.default_rng(2837)
        net = CurveNetwork3D("fixture")
        for i in range(128):
            c = line(i, COLE_GRADES[1 if i < 100 else 2])
            start, direction, bend = rng.normal(size=(3, 3))
            c.primitive_type, c.degree = "CUBIC_BSPLINE_3D", 2
            c.knots = np.array([0., 0., 0., 1., 1., 1.])
            c.control_points = start + np.array([np.zeros(3), direction*.5 + bend*.1, direction])
            net.curves[i] = c
        stats = promote_and_regularize_architectural_g2_frames(net, .01)
        self.assertFalse(stats["activated"])
        self.assertGreater(stats["manhattan3_frac"], 0.)
        self.assertLess(stats["manhattan3_frac"], .38)
        self.assertEqual(stats["promoted_g3_to_g2"] + stats["promoted_g4_to_g2"], 0)

    def test_fair_uv_pins_corner_and_straightens_jittery_legs(self):
        leg = np.arange(13.)
        uv = np.column_stack((leg, .38*np.sin(leg*np.pi/3)))
        uv = np.vstack((uv, np.column_stack((12 + .38*np.sin(leg[1:]*np.pi/3), leg[1:]))))
        result = _fair_uv(uv)
        np.testing.assert_equal(result[[0, 12, -1]], uv[[0, 12, -1]])
        self.assertLess(np.max(abs(result[:13, 1])), .15)
        self.assertLess(np.max(abs(result[12:, 0] - 12)), .15)

    def test_smooth_dome_inside_convex_hull_recovered_while_distant_table_rejected(self):
        view, geom, _ = scene(80, 120)
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        p = .002
        # Four vertical box edges leave the middle of the front face unsupported.
        net = CurveNetwork3D("fixture")
        for i in range(16):
            curve = line(i, COLE_GRADES[0])
            curve.pixel_scale = p
            curve.control_points[:, 0] = (-1 if i % 2 else 1) * 63 * p
            curve.control_points[:, 1] = [-.7, .7]
            curve.control_points[:, 2] = 2. + (15 if i % 4 < 2 else 75) * p
            net.curves[i] = curve
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.bind_network(net)
        dome = np.array([0., 0., 2.])
        table = dome - [0., 0., 285 * p]
        self.assertAlmostEqual(hr.core_net_tree.query(dome)[0] / p, 65., delta=1.)
        eq = hr.core_hull_eq
        self.assertAlmostEqual(np.max(eq[:, :3] @ dome + eq[:, 3]) / p, 15.)
        np.testing.assert_equal(hr.is_in_foreground_core([dome, table]), [True, False])

        for z, expected in ((dome[2], True), (table[2], False)):
            geom.depth[:, :60], geom.depth[:, 60:] = z, z + .9
            geom.depth_jump.fill(0.)
            geom.depth_jump[:, 60] = .16  # response on the far side of the cliff
            result = extract_depth_coupled_image_space_lines(view, geom, None, [], hr)
            self.assertEqual(bool(result.strokes), expected)
            for st in result.strokes:
                np.testing.assert_allclose(st.depth, z)
                self.assertGreater(np.ptp(st.uv[:, 1]), 50.)

    def test_isotropic_normal_fold_rotation_invariance(self):
        _, geom, _ = scene(96, 96)
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        valid = np.ones_like(geom.depth, dtype=bool)
        y, x = np.indices(valid.shape, dtype=np.float32)
        peaks = []
        for coordinate in (y - 48., (x + y - 96.) / np.sqrt(2.)):
            theta = .65 * (1. + np.tanh(coordinate / 1.6))
            geom.normal_world[:] = np.stack((np.sin(theta), np.zeros_like(theta), -np.cos(theta)), axis=-1)
            _, raw_fold, _, _, fx, fy = _geom_response(geom, geom.depth, valid, valid, x, y)
            fold = _nms(raw_fold, x, y, fx, fy)
            center = fold[12:-12, 12:-12]
            peaks.append(np.median(center[center > 15.]))
        self.assertGreater(peaks[0], 30.)
        self.assertAlmostEqual(peaks[0], peaks[1], delta=.15 * peaks[0])

    def assert_strokes_equal(self, lhs, rhs):
        self.assertEqual(len(lhs), len(rhs))
        for a, b in zip(lhs, rhs):
            for key in vars(a):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def test_temporal_stabilization_boosts_persistence_and_preserves_zero_leakage(self):
        rng = np.random.default_rng(122)
        frames = []
        for shift, response in ((0, .023), (4, .018)):
            view, geom, rgb = scene()
            view.c2w = np.eye(4)
            view.c2w[0, 3] = shift * 2. / view.fx
            view.w2c = np.linalg.inv(view.c2w)
            view.cam_center = view.c2w[:3, 3]
            geom.depth[:] = 2. + rng.normal(0., .00005, geom.depth.shape)
            geom.depth[:, 61-shift:] += .08
            geom.depth_jump.fill(0.)
            geom.depth_jump[:, 60-shift] = response
            rgb[:] = .4 + rng.normal(0., .0002, rgb.shape)
            rgb[:, 30-shift:] += .155 if shift == 0 else .132
            frames.append((view, geom, rgb))

        self.assertFalse(extract_depth_coupled_image_space_lines(*frames[1], []).strokes)
        outputs = []
        for poison in (False, True):
            state = TemporalImageSpaceState()
            sequence = []
            for view, geom, rgb in frames:
                if poison:
                    view = replace(view, rgb=np.full_like(rgb, np.nan), edge_mask=np.ones_like(geom.depth),
                                   edge_strength=None, edge_dt=None)
                result = extract_depth_coupled_image_space_lines(view, geom, rgb, [], temporal_state=state)
                self.assertFalse(hasattr(state.prev_view, "rgb"))
                sequence.append(result.strokes)
            first, second = sequence
            layers = ["IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE"]
            self.assertEqual([s.layer for s in first], layers)
            self.assertEqual([s.layer for s in second], layers)
            for old, new in zip(first, second):
                distances = cKDTree(old.pts_3d).query(new.pts_3d)[0]
                self.assertGreater(np.mean(distances < 1.1 * 2. / view.fx), .95)
            # The same weak evidence on a newly exposed sheet cannot borrow old seeds.
            displaced = replace(geom, depth=geom.depth + .5)
            self.assertFalse(extract_depth_coupled_image_space_lines(
                view, displaced, rgb, [], temporal_state=state).strokes)
            outputs.append(sequence)
        for a, b in zip(*outputs):
            self.assert_strokes_equal(a, b)

    def test_half_pixel_warp_blends_dense_ridge_before_nms(self):
        view, geom, _ = scene()
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        y, x = np.indices(geom.depth.shape, dtype=np.float32)
        direction, zero = np.ones_like(x), np.zeros_like(y)
        state = TemporalImageSpaceState()
        view.c2w = np.eye(4)
        for shift in (0., .5):
            view.c2w[0, 3] = shift * 2. / view.fx
            view.w2c = np.linalg.inv(view.c2w)
            view.cam_center = view.c2w[:3, 3]
            ridge = np.exp(-.5 * ((x + shift - 55.) / 5.) ** 2)
            with patch("vec_spline3d_universal.image_space_line_layer._geom_response",
                       return_value=(ridge, zero, direction, zero, direction, zero)), patch(
                           "vec_spline3d_universal.image_space_line_layer._nms", wraps=_nms) as nms:
                result = extract_depth_coupled_image_space_lines(view, geom, None, [], temporal_state=state)
            self.assertTrue(result.strokes)
            np.testing.assert_array_equal(nms.call_args_list[0].args[0], state.prev_raw_cliff)
            if shift == 0:
                old_peak = _nms(ridge, x, y, direction, zero)
        # A half-pixel warp of the thinned field would contribute only 0.5.
        self.assertEqual(old_peak[30, 54:56].mean(), .5)
        peak = _nms(state.prev_raw_cliff, x, y, direction, zero)[30].max()
        self.assertGreater(peak, .99)

    def test_weakly_supported_stroke_carries_exact_vertices_and_retires(self):
        view, geom, _ = scene()
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        state = TemporalImageSpaceState()
        cfg = ImageSpaceLineConfig(temporal_blend=0.)
        geom.depth_jump[5:-5, 55] = .05
        for age in (1, 2, 3):
            st, = extract_depth_coupled_image_space_lines(view, geom, None, [], config=cfg,
                                                         temporal_state=state).strokes
            self.assertEqual(state.prev_tracked[0][1:], (age, 0))
            self.assertAlmostEqual(st.salience, (.48, .80, 1.)[age - 1])
        geom.depth_jump[5:-5, 55] = .6 * cfg.depth_jump_weak
        for missed in (1, 2, 3):
            carried, = extract_depth_coupled_image_space_lines(view, geom, None, [], config=cfg,
                                                               temporal_state=state).strokes
            self.assertAlmostEqual(carried.salience, st.salience * .76 ** missed)
            np.testing.assert_allclose(carried.pts_3d, st.pts_3d, atol=1e-12)
        self.assertFalse(state.prev_tracked)
        self.assertFalse(extract_depth_coupled_image_space_lines(view, geom, None, [], config=cfg,
                                                                temporal_state=state).strokes)

    def test_horizon_border_guard_and_foreground_cliff_span(self):
        view, geom, _ = scene(80, 120)
        view.c2w = view.w2c = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth.fill(3.2)
        geom.depth_jump.fill(0.)
        # Both the interior and the frustum edge have grazing surfel support.
        x = np.arange(10, 111)
        surfels = []
        for y in (3, 35):
            geom.depth_jump[y, x] = .16
            geom.depth[y, x] = 2.
            surfels.extend(np.column_stack(((x-view.cx)*2/view.fx, np.full(len(x), (y-view.cy)*2/view.fy),
                                            np.full(len(x), 2.))))
        # Two far-sheet pixels survive the 7x7 minimum in each eight-pixel gap.
        for start in (28, 54, 80):
            geom.depth[35, start:start + 8] = 3.2
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.bind_network(CurveNetwork3D("fixture", {i: line(i, COLE_GRADES[0]) for i in range(16)}))
        hr.p_med = 2. / view.fx
        hr.surfel_tree = hr.core_net_tree = cKDTree(surfels)
        hr.surfel_normals = np.tile([0., 1., 0.], (len(surfels), 1))
        covered = np.zeros_like(geom.depth, bool)
        covered[-10, 60] = True
        _, curves = hr.extract_dynamic_horizon_gaussians(view, geom, covered)
        curve, = curves
        xyz = curve.evaluate(100)[1]
        uv = xyz[:, :2] / xyz[:, 2:] * [view.fx, view.fy] + [view.cx, view.cy]
        np.testing.assert_allclose(xyz[:, 2], 2., atol=1e-5)
        np.testing.assert_allclose(uv[:, 1], 35., atol=.1)
        self.assertGreater(np.ptp(uv[:, 0]), 98.)

    def test_offset_foreground_ray_supports_cliff_beside_parallel_static_curve(self):
        view, geom, _ = scene(80, 120)
        view.c2w = view.w2c = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth.fill(3.2)
        geom.depth_jump.fill(0.)
        x = np.arange(10, 111)
        geom.depth[32, x] = 2.
        geom.depth_jump[35, x] = .16
        surfels = np.column_stack(((x - view.cx) * 2. / view.fx,
                                   np.full(len(x), (32. - view.cy) * 2. / view.fy),
                                   np.full(len(x), 2.)))
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.bind_network(CurveNetwork3D("fixture", {i: line(i, COLE_GRADES[0]) for i in range(16)}))
        hr.p_med = .005
        hr.surfel_tree = hr.core_net_tree = cKDTree(surfels)
        hr.surfel_normals = np.tile([0., 1., 0.], (len(x), 1))
        covered = np.zeros_like(geom.depth, bool)
        covered[45, x] = True
        _, curves = hr.extract_dynamic_horizon_gaussians(view, geom, covered)
        curve, = curves
        xyz = curve.evaluate(100)[1]
        np.testing.assert_allclose(xyz[:, 2], 2., atol=1e-5)
        np.testing.assert_allclose(view.cy + view.fy * xyz[:, 1] / xyz[:, 2], 35., atol=.1)
        self.assertGreater(np.ptp(view.fx * xyz[:, 0] / xyz[:, 2]), 98.)
        # The real source ray still has to pass the original surfel distance gate.
        hr.surfel_tree = cKDTree(surfels + [0., 0., .20])
        _, unsupported = hr.extract_dynamic_horizon_gaussians(view, geom, covered)
        self.assertFalse(unsupported)

    def test_stateless_default_unchanged(self):
        view, geom, rgb = scene()
        args = (view, geom, rgb, [])
        original = extract_depth_coupled_image_space_lines(*args)
        extract_depth_coupled_image_space_lines(*args, temporal_state=TemporalImageSpaceState())
        repeated = extract_depth_coupled_image_space_lines(*args, temporal_state=None)
        self.assertTrue(original.strokes)
        self.assert_strokes_equal(original.strokes, repeated.strokes)
        np.testing.assert_array_equal(original.fg_core_mask, repeated.fg_core_mask)

    def test_interior_ribbon_alpha_fades_across_depth_cutoff(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        net = CurveNetwork3D("fixture", {0: line(0, COLE_GRADES[1])})
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.bind_network(net)
        chains = assemble_stroke_chains(net)
        cues = precompute_network_surface_cues(net, chains)
        style = get_npr_style_preset("ligne_claire_cel")
        peak = []
        for margin in (-1.5, -.5, .5, 1., 2.5):
            geom.depth.fill(2. - (22. + margin) * hr.p_med)
            plan = evaluate_view_stroke_plan(net, chains, cues, view, hr, geom, style)
            ribbons = plan.ribbons_by_category["SHARP_CREASE"]
            peak.append(max((np.max(r.alpha) for r in ribbons), default=0.))
        self.assertTrue(np.all(np.diff(peak) < 0.), peak)
        self.assertEqual(peak[-1], 0.)

    def test_static_chain_temporal_birth_and_occlusion_fade(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        net = CurveNetwork3D("fixture", {0: line(0, COLE_GRADES[1])})
        hr = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        hr.bind_network(net)
        chains = assemble_stroke_chains(net)
        cues = precompute_network_surface_cues(net, chains)
        style = get_npr_style_preset("ligne_claire_cel")
        state = TemporalImageSpaceState()

        def opacity(margin):
            geom.depth.fill(2. - (22. + margin) * hr.p_med)
            plan = evaluate_view_stroke_plan(net, chains, cues, view, hr, geom, style, temporal_state=state)
            ribbons = plan.ribbons_by_category["SHARP_CREASE"]
            emitted = float(np.mean(np.concatenate([r.alpha for r in ribbons]))) if ribbons else 0.
            self.assertAlmostEqual(state.prev_3d_alpha.get(chains[0].chain_id, 0.), emitted)
            return emitted

        sequence = [opacity(m) for m in (10., -2., -2., -2.)]
        self.assertEqual(sequence[0], 0.)
        self.assertTrue(np.all((np.diff(sequence) > 0.) & (np.diff(sequence) <= .22)), sequence)
        fade = [sequence[-1]] + [opacity(m) for m in (9., 15., 15., 15.)]
        self.assertGreater(fade[1], 0.)
        self.assertTrue(np.all((np.diff(fade) <= 0.) & (np.diff(fade) >= -.22)), fade)
        self.assertEqual(fade[-1], 0.)
        self.assertFalse(state.prev_3d_alpha)

        # One visible sample is insufficient to emit a raw ribbon.
        for _ in range(5):
            visible = opacity(-2.)
        single = np.zeros(len(chains[0].pts_3d))
        single[len(single) // 2] = 1.
        with patch("vec_spline3d_universal.npr_stroke_physics.compute_hysteresis_visibility",
                   return_value=single):
            self.assertAlmostEqual(opacity(-2.), visible - .20)

    def test_dynamic_horizon_birth_carry_and_support(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        prim = line(0, COLE_GRADES[0], "DYNAMIC_HORIZON")
        prim.ribbon.cole_salience = 1.
        hr = Mock(p_med=.03)
        hr.net.curves = {}
        state = TemporalImageSpaceState()
        geom.depth_jump.fill(0.)
        geom.depth_jump[int(view.cy)] = .03

        def advance(prims):
            return renderer._stabilize_dynamic_horizons(state, prims, view, geom, hr, None)

        for multiplier in (.42, .78):
            current, = advance([prim])
            self.assertAlmostEqual(current.ribbon.cole_salience, multiplier)
        self.assertEqual(prim.ribbon.cole_salience, 1.)
        carried, = advance([])
        self.assertAlmostEqual(carried.ribbon.cole_salience, .78 * .72)
        self.assertEqual(state.prev_dyn_horizons[0][2:], (2, 1))
        geom.depth_jump.fill(0.)
        self.assertFalse(advance([]))

    def test_skirt_and_post_lift_core_preserve_interior_edge(self):
        view, geom, _ = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth[:, :40] = 2.
        geom.depth[:, 40:] = 3.5
        geom.depth_jump.fill(0.)
        geom.depth_jump[5:-5, [20, 45, 80]] = .06
        y = np.arange(view.height)
        backbone = [(np.column_stack((np.full_like(y, 42), y)), np.full(len(y), 2.))]
        cfg = ImageSpaceLineConfig(enable_bidirectional_snap=False)
        hr = Mock(p_med=.02, core_net_tree=None)
        hr.net.curves = dict.fromkeys(range(16))

        def columns(strokes):
            return {int(np.median(st.uv[:, 0])) for st in strokes}

        extract = extract_depth_coupled_image_space_lines
        self.assertEqual(columns(extract(view, geom, None, [], config=cfg).strokes), {20, 45, 80})
        self.assertEqual(columns(extract(view, geom, None, backbone, config=cfg).strokes), {20, 80})
        hr.is_in_foreground_core = lambda pts, **kwargs: pts[:, 2] < 2.5
        self.assertEqual(columns(extract(view, geom, None, backbone, hr, config=cfg).strokes), {20})

    def test_specular_tracking_birth_and_single_frame_carry(self):
        view, geom, _ = scene()
        geom.depth.fill(2.)
        cfg = ImageSpaceLineConfig()
        eligible = np.ones_like(geom.depth, dtype=bool)
        energy = np.full_like(geom.depth, .46 * cfg.lab_grad_weak)
        state = TemporalImageSpaceState()
        for multiplier in (.38, .78, 1.):
            current = [stroke(view, "IS_SPECULAR_ACCENT")]
            image_lines._track_strokes(state, current, view, geom.depth, eligible, .02,
                                       energy, energy, energy, cfg)
            self.assertAlmostEqual(current[0].salience, .8 * multiplier)
        carried = []
        image_lines._track_strokes(state, carried, view, geom.depth, eligible, .02,
                                   energy, energy, energy, cfg)
        self.assertEqual(len(carried), 1)
        self.assertAlmostEqual(carried[0].salience, .8 * .70)
        self.assertFalse(state.prev_tracked)

    def test_temporal_g1_weights_advance_once_per_frame_and_reset(self):
        view, geom, _ = scene()
        second = replace(view, view_name="next")
        session = renderer.PersonalizedNPRSceneSession.__new__(renderer.PersonalizedNPRSceneSession)
        session.net = CurveNetwork3D("fixture")
        session.hr = session._temporal_state = None
        with patch.object(renderer, "compute_view_dependent_g1_weights",
                          side_effect=[{1: 1.}, {2: 1.}, {}, {2: 1.}]) as weights:
            session.enable_temporal_stabilization()
            self.assertEqual(session._view_weights(view, geom), {1: 1.})
            for _ in range(2):
                self.assertEqual(session._view_weights(second, geom), {1: .38, 2: .62})
            self.assertEqual(weights.call_count, 2)
            session.reset_temporal_state()
            self.assertEqual(session._view_weights(second, geom), {})
            session.enable_temporal_stabilization(False)
            self.assertIsNone(session._temporal_state)
            self.assertEqual(session._view_weights(second, geom), {2: 1.})

    def test_white_on_dark_stays_flow_appearance_not_specular(self):
        view, geom, rgb = scene()
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        for low, expected in ((.15, "IS_FLOW_APPEARANCE"), (.65, "IS_SPECULAR_ACCENT")):
            rgb[:, :60], rgb[:, 60:] = low, .98
            result = extract_depth_coupled_image_space_lines(view, geom, rgb, [])
            self.assertEqual([s.layer for s in result.strokes], [expected])
            self.assertEqual(result.stats[expected.lower() + "_count"], 1)
            self.assertEqual(result.stats["stroke_count"], 1)
            self.assertEqual(result.stats["snapped_endpoints_to_3d"], 0)
            self.assertGreater(result.stats["extract_ms"], 0.)
        geom.alpha.fill(0.)
        empty = extract_depth_coupled_image_space_lines(view, geom, rgb, [])
        self.assertEqual(set(result.stats), set(empty.stats))
        self.assertEqual(empty.stats["stroke_count"], 0)

    def test_bidirectional_depth_consistent_endpoint_snap(self):
        view, geom, _ = scene()
        for z, expected in ((2.02, 2), (2.5, 0)):
            st = stroke(view)
            lines = [(np.array([[x, 0.], [x, 30.]]), np.full(2, z)) for x in (10., 37.)]
            # A closer, co-depth point behind the start must lose to the forward target.
            lines.append((np.array([[14., 15.]]), np.array([2.])))
            count = fuse_image_space_endpoints_to_3d_backbone([st], lines, view, geom, ImageSpaceLineConfig())
            self.assertEqual(count, expected)
            self.assertEqual(st.snapped_3d_endpoints, (bool(expected), bool(expected)))
            if count:
                np.testing.assert_equal(st.uv[[0, -1]], [[10., 15.], [37., 15.]])
                np.testing.assert_equal(st.depth[[0, -1]], z)
                camera = (st.pts_3d - view.cam_center) @ view.c2w[:3, :3]
                np.testing.assert_allclose(camera[:, 2], st.depth)
                np.testing.assert_allclose(camera[:, :2] / st.depth[:, None] * [view.fx, view.fy]
                                           + [view.cx, view.cy], st.uv)
                for data in (st.normals_3d, st.darker_rgb):
                    np.testing.assert_equal(data[[0, -1]], data[[1, -2]])

    def test_hybrid_npr_plan_taper_and_glints(self):
        view, geom, _ = scene()
        net = CurveNetwork3D("test")
        cues = precompute_network_surface_cues(net, [])
        depth, flow, accent = [stroke(view, layer) for layer in
                               ("IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE", "IS_SPECULAR_ACCENT")]
        depth.snapped_3d_endpoints = (True, False)
        flow.snapped_3d_endpoints = (False, True)
        for name, glints in (("ligne_claire_cel", 1), ("scientific_stipple_engraving", 0),
                             ("arch_pen_wash", 0)):
            style = get_npr_style_preset(name)
            plan = evaluate_view_stroke_plan(net, [], cues, view, None, geom, style,
                                             image_space_strokes=[depth, flow, accent])
            self.assertEqual(plan.image_space_ribbon_count, 2 + glints)
            self.assertEqual(len(plan.glint_ribbons), glints)
            self.assertFalse(plan.stipple_dots)
            self.assertFalse(plan.ribbons_by_category["SHADING_DETAIL_LINE"])
            if glints:
                glint = plan.glint_ribbons[0]
                np.testing.assert_equal(glint.rgb[0], style.level_rules["SHADING_DETAIL_LINE"].ink_rgb)
                self.assertEqual(glint.role, "IMAGE_SPACE_SPECULAR_ACCENT")
            for cat, st, welded, free in (("RIDGE_VALLEY_SUGGESTIVE", depth, 0, -1),
                                         ("MATERIAL_ALBEDO_EDGE", flow, -1, 0)):
                rib, = plan.ribbons_by_category[cat]
                np.testing.assert_equal(rib.depth, st.depth)
                self.assertEqual(rib.width_px[welded], rib.width_px[10])
                self.assertLess(rib.width_px[free], rib.width_px[welded])

    def test_isolated_splinter_guard_preserves_g1_canonical_and_nearby_g2(self):
        view, geom, _ = scene()
        net = CurveNetwork3D("fixture", {i: line(i, COLE_GRADES[1]) for i in range(16)})
        for c in net.curves.values():
            c.control_points[1, 0] = .01
        net.curves[0].ribbon.cole_grade = COLE_GRADES[0]
        net.curves[1].role = "CANONICAL_WINDOW_MUNTIN"
        net.curves[2].control_points[:, 0] += 2.
        net.curves[3].control_points[1, 0] = .5
        hr = Mock(net=net, p_med=.02, core_net_tree=cKDTree([[2., 0., 2.]]))
        hr.filter_static_bank_for_view.side_effect = lambda bank, *_: bank
        hr.extract_dynamic_horizon_gaussians.return_value = ({}, [])
        project_3d_backbone_polylines(net, hr, view, geom, None,
                                      ImageSpaceLineConfig(enable_backbone_dedup_purify=False))
        bank = hr.filter_static_bank_for_view.call_args.args[0]
        self.assertEqual(set(bank["primitive_id"]), {0, 1, 2, 3})
        self.assertEqual(len(net.curves), 16)

    def test_hybrid_compositor_sorts_crossing_sources_by_depth(self):
        view, geom, _ = scene()
        net = CurveNetwork3D("test")
        style = get_npr_style_preset("ligne_claire_cel")
        plan = evaluate_view_stroke_plan(net, [], precompute_network_surface_cues(net, []),
                                         view, None, geom, style, image_space_strokes=[stroke(view)])
        image_ribbon, = plan.ribbons_by_category["RIDGE_VALLEY_SUGGESTIVE"]
        image_ribbon.rgb[:] = [1., 0., 0.]
        image_ribbon.alpha[:] = 1.
        image_ribbon.width_px[:] = 4.
        spatial = replace(image_ribbon, cole_category="SHARP_CREASE", role="STRUCTURAL",
                          rgb=np.tile([0., 0., 1.], (len(image_ribbon.uv), 1)),
                          depth=image_ribbon.depth + 1.)
        plan.ribbons_by_category["SHARP_CREASE"].append(spatial)
        paper = np.ones_like(geom.normal_world)
        for depth, color in ((3., [1., 0., 0.]), (1., [0., 0., 1.])):
            spatial.depth.fill(depth)
            image = renderer.render_personalized_npr_from_plan(paper, plan, .01, supersample=1)
            np.testing.assert_allclose(image[15, 20], color, atol=.02)

    def test_hybrid_session_rebinds_shared_renderer_with_full_foreground_hull(self):
        net = CurveNetwork3D("hybrid", {i: line(i, COLE_GRADES[0]) for i in range(16)})
        for cid, offset in ((16, [0., 1., 0.]), (17, [0., 0., 1.])):
            curve = line(cid, COLE_GRADES[cid - 14])
            curve.control_points += offset
            net.curves[cid] = curve
        for curve in net.curves.values():
            curve.pixel_scale = .05
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            path = Path(folder) / "surface.ply"
            write_surface(path)
            drawable, _ = prune_network_to_g1_g2_backbone(net)
            device = torch.device("cpu")
            shared = SurfaceCoupledHorizonRenderer(path, drawable, [], device)
            session = renderer.PersonalizedNPRSceneSession(
                net, path, [], device, hor_renderer=shared, hybrid_image_space=True)
            interior = np.array([[.25, .3, 2.3]])
            self.assertFalse(shared.is_in_foreground_core(interior, max_dist_p=0., hull_margin_p=0.)[0])
            self.assertTrue(session.hr.is_in_foreground_core(interior, max_dist_p=0., hull_margin_p=0.)[0])
            self.assertEqual(set(session.hr.net.curves), set(drawable.curves))

    def test_hybrid_session_prunes_g3_g4_g5_caches_is_and_exports_layered_svg(self):
        view, geom, rgb = scene()
        view.w2c = view.c2w = np.eye(4)
        view.cam_center = np.zeros(3)
        geom.depth.fill(2.)
        geom.depth_jump.fill(0.)
        geom.normal_world[:, 35:] = [1., 0., 0.]
        rgb[:, :80], rgb[:, 80:100], rgb[:, 100:] = .15, .65, .98
        net = CurveNetwork3D("hybrid", {i: line(i, g) for i, g in enumerate(COLE_GRADES)})
        for c in net.curves.values():
            c.pixel_scale = .05
        # Connected training detail extends beyond the G1/G2 proximity radius.
        net.curves[2].control_points[:, 0] = [.5, 3.]
        net.curves[3].control_points[:, 0] = [3., 5.]
        net.curves[4].control_points[:, 0] = [10., 11.]
        detail_roles = {f"DETAIL_{cid}" for cid in (2, 3, 4)}
        for cid in (2, 3, 4):
            net.curves[cid].role = f"DETAIL_{cid}"
        style = get_npr_style_preset("ligne_claire_cel")
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            path = Path(folder) / "surface.ply"
            write_surface(path)
            # Exercise all discrete IS layers in the absence of continuous surface ink.
            session = renderer.PersonalizedNPRSceneSession(
                net, path, [], torch.device("cpu"), hybrid_image_space=True, enable_sh_underpainting=False,
                image_space_config=ImageSpaceLineConfig(enable_soft_c2l50_detail=False))
            self.assertEqual(set(session.net.curves), {0, 1})
            self.assertIs(session.hr.net, session.net)
            np.testing.assert_array_equal(
                session.hr.is_in_foreground_core(np.array([[5., 0., 2.], [11., 0., 2.]])),
                [True, False])
            self.assertTrue(all(set(chain.curve_ids) <= {0, 1} for chain in session.chains))
            self.assertEqual(len(net.curves), 5)
            self.assertEqual(session.backbone_prune_stats["dropped_total_curves"], 3)
            self.assertIsNotNone(session.rade_sh_model.shs_t)
            with patch.object(renderer, "extract_depth_coupled_image_space_lines",
                              wraps=extract_depth_coupled_image_space_lines) as extract:
                def render(camera, spec):
                    return session.render_view(camera, spec, geom_buf=geom, sh_rgb_buf=rgb)
                pixels, plan = render(view, style)
                render(view, get_npr_style_preset("arch_pen_wash"))
                self.assertEqual(extract.call_count, 1)
                poisoned = replace(view, rgb=np.full_like(rgb, np.nan), edge_mask=np.ones_like(geom.depth),
                                   edge_dt=None, edge_strength=None)
                other, other_plan = render(poisoned, style)
                self.assertEqual(extract.call_count, 2)
                np.testing.assert_array_equal(other, pixels)
                self.assertEqual(other_plan.image_space_ribbon_count, plan.image_space_ribbon_count)
            svg = renderer.export_layered_npr_svg(Path(folder) / "hybrid.svg", plan, style, allowed_root=folder)
            root = ET.parse(svg).getroot()
            for ribbons in [*plan.ribbons_by_category.values(), plan.xray_ribbons,
                            plan.glint_ribbons, plan.halo_ribbons]:
                self.assertTrue(detail_roles.isdisjoint(r.role for r in ribbons))
            self.assertTrue(detail_roles.isdisjoint(p.get("data-role") for p in root.iter()))
            for name in ("L3_IS_DEPTH_GEOM", "L4_IS_FLOW_APPEARANCE", "L5_IS_SPECULAR_ACCENT"):
                paths = root.findall(f".//{{*}}g[@id='{name}']/{{*}}path")
                self.assertTrue(paths, name)
                for path in paths:
                    self.assertEqual(path.get("data-source"), "image_space_depth")
                    self.assertEqual(path.get("data-depth-med"), "2.0000")
            paths = root.findall(".//{*}g[@id='C3_SHARP_CREASE']/{*}path")
            self.assertTrue(paths)
            self.assertTrue(all(p.get("data-source") == "3d_vector" for p in paths))
