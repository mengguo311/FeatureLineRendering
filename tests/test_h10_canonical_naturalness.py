"""H10-A regression tests for finite support, topology and canonical identity."""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy.interpolate import BSpline

from tests.test_fragment_purifier import _make_line, _make_train_view, _StubEvidence
from tests.test_universal_pipeline import _make_synthetic_bundle
from vec_spline3d_universal.balanced_shape_fit import fit_balanced_shape
from vec_spline3d_universal.canonical_contract import (
    ANCHOR_ROLES, ARCHITECTURAL_APERTURE, COAXIAL_REVOLUTION_RIM, OPEN_FRAME, PLANAR_FRAME,
    SOLID_BOX_FACE, STANDALONE_CIRCLE_ARC, validate_canonical_integrity,
)
from vec_spline3d_universal.canonical_shape_optimizer import (
    _optimize_planar_rectangles_and_grids, optimize_canonical_standard_shapes,
)
from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories
from vec_spline3d_universal.fragment_purifier import (
    _extract_planar_apertures_from_guides, _extract_revolution_shells_from_guides,
    _install_observation_fitted_guides, _wall_depth_observations, purify_fragmented_curve_network,
)
from vec_spline3d_universal.g1_boundary_optimizer import optimize_g1_outer_boundaries
from vec_spline3d_universal.image_space_line_layer import (
    ImageSpaceLineConfig, drawable_backbone, prune_network_to_g1_g2_backbone,
)
from vec_spline3d_universal.schema import (
    COLE_GRADES, CurveNetwork3D, JunctionNode, ParametricCurvePrimitive, RibbonGeometry, clamped_uniform_knots,
)
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


def arc(cid, z=0., role="PRIMARY"):
    theta = np.linspace(0., np.pi, 3)
    radial = np.stack([np.cos(theta), np.sin(theta), np.zeros(3)], axis=1)
    return ParametricCurvePrimitive(
        cid, "ARC_3D", 12*radial+[0., 0., z], clamped_uniform_knots(3, 2), 2, role=role,
        width_px=.71, opacity=.82, pixel_scale=1., ribbon=RibbonGeometry("DIHEDRAL_CREASE", radial))


def line(cid, a, b, role="PRIMARY"):
    return _make_line(cid, a, b, -1, -1, role=role, p_med=1.)


class NaturalCanonicalTests(unittest.TestCase):
    def test_pins_and_continuous_certificate(self):
        u = np.linspace(0., 1., 65)
        ref = np.column_stack((24*u, np.zeros((len(u), 2))))
        obs = ref.copy()
        obs[:, 1] = .54*np.sin(np.pi*u)
        metrics = {}
        pins = obs[[0, -1]] + [0., .28, 0.]
        ctrl, knots, deg = fit_balanced_shape(
            obs, ref, scale=1., stations=u, obs_weights=1+u, prior_weights=1-u,
            bevel_mask=abs(u-.5)<.2, pin_start=pins[0], pin_end=pins[1], metrics=metrics)
        np.testing.assert_array_equal(ctrl[[0, -1]], pins)
        fine = np.linspace(0., 1., 10001)
        truth = np.stack([np.interp(fine, u, col) for col in obs.T], axis=1)
        disp = np.linalg.norm(BSpline(knots, ctrl, deg)(fine)-truth, axis=1)
        self.assertLessEqual(disp.max(), metrics["max_disp_p"]+1.e-10)
        self.assertLessEqual(metrics["max_disp_p"], 1.)
        self.assertLessEqual(np.percentile(disp, 95), .65)
        self.assertLessEqual(metrics["p95_disp_p"], .65)
        self.assertIsNone(fit_balanced_shape(obs, ref, scale=1., pin_start=np.array([0., .8, 0.])))
        self.assertIsNone(fit_balanced_shape(obs, ref, scale=1., pin_end=obs[-1]+[0., 1.3, 0.],
                                             max_displacement=2.))

    def test_partial_arc_no_occlusion_bridge_and_local_appearance(self):
        class Evidence:
            def query(self, points, tangents):
                return SimpleNamespace(independent_views=np.where(abs(points[:, 0]) > 5., 3, 0))

        source = CurveNetwork3D("source", {14: arc(14)})
        guide = CurveNetwork3D("guide", {90: arc(90, role="CANONICAL_PLANAR_ARC")})
        net = CurveNetwork3D("new")
        stats = _install_observation_fitted_guides(net, guide, Evidence(), 1., source_net_for_lanes=source)
        self.assertEqual(stats["installed_guides"], 2)
        for c in net.curves.values():
            if c.role == "PRIMARY":
                continue
            self.assertEqual(c.primitive_type, "CUBIC_BSPLINE_3D")
            self.assertTrue(np.all(abs(c.evaluate(300)[1][:, 0]) > 4.9))
            self.assertEqual(c.metadata["canonical_source_curve_ids"], [14])
            self.assertEqual((c.width_px, c.opacity), (.71, .82))
            self.assertGreater(np.linalg.norm(np.ptp(c.ribbon.control_normals, axis=0)), .3)
            self.assertLessEqual(c.metadata["canonical_fit_metrics"]["max_disp_p"], 1.)
        self.assertEqual(stats["scaffold_retained_guides"], 0)

    def test_wall_reveal_requires_independent_training_support(self):
        class Evidence:
            def __init__(self):
                self.evaluator = SimpleNamespace(query_points=self.project, num_depth_views=4)

            def project(self, xyz, p, tangent, **kwargs):
                empty = np.zeros(len(xyz))
                return dict(tangent_mask=np.zeros((4, len(xyz)), bool), hull_viol_rate=empty,
                            free_space_viol=empty, tang_edge_cost_mean=empty)

            def independent_support(self, points, mask, minimum_views):
                return mask.sum(0) >= minimum_views

            def query(self, xyz, tangent):
                seen = (xyz[:, 0] < 1.) & (xyz[:, 2] >= .5)
                return SimpleNamespace(independent_views=np.where(seen, 2, 1))

        points = np.array([[0.,0.,0.], [2.,0.,0.]])
        tangent = np.tile([1.,0.,0.], (2,1))
        lateral = np.tile([0.,1.,0.], (2,1))
        path, supported = _wall_depth_observations([Evidence()], points, tangent, lateral, 1.)
        np.testing.assert_array_equal(supported, [True, False])
        np.testing.assert_allclose(path[0], [0.,0.,.5])

    def test_failed_fit_restores_retired_source_and_empty_air_stays_empty(self):
        guide = CurveNetwork3D("g", {60: arc(60, role="CANONICAL_PLANAR_ARC")})
        net = CurveNetwork3D("n")
        _install_observation_fitted_guides(net, guide, None, 1.)
        self.assertFalse(net.curves)
        src = CurveNetwork3D("s", {4: arc(4)})
        with patch("vec_spline3d_universal.fragment_purifier.fit_balanced_shape", return_value=None):
            _install_observation_fitted_guides(net, guide, None, 1., source_net_for_lanes=src)
        restored, = net.curves.values()
        self.assertEqual(restored.role, "PRIMARY")
        np.testing.assert_array_equal(restored.control_points, src.curves[4].control_points)

    def test_member_id_expansion_compaction_and_shell_subtype(self):
        src = CurveNetwork3D("s", {i: arc(i, i*8.) for i in range(2)})
        guides = CurveNetwork3D("g", {90+i: arc(90+i, i*8., "CANONICAL_COAXIAL_ARC") for i in range(2)})
        for c in guides.curves.values():
            c.metadata["canonical_subtype"] = COAXIAL_REVOLUTION_RIM
        guides.coaxial_families = [dict(family_id=7, member_curve_ids=[90, 91, 500],
                                        axis_origin=[0, 0, 0], axis_dir=[0, 0, 1]), dict(member_curve_ids=[700])]
        self.assertGreater(validate_canonical_integrity(guides)["stale_family_ids"], 0)
        net = CurveNetwork3D("n")
        _install_observation_fitted_guides(net, guides, None, 1., source_net_for_lanes=src)
        ev = _StubEvidence([_make_train_view(i, 20*i) for i in range(4)])
        net, _ = purify_fragmented_curve_network(net, ev, 1.)
        family, = net.coaxial_families
        self.assertEqual(set(family["member_curve_ids"]), set(net.curves))
        self.assertEqual(validate_canonical_integrity(net)["stale_family_ids"], 0)
        self.assertEqual(len(_extract_revolution_shells_from_guides(net, 1.)), 1)
        next(iter(net.curves.values())).metadata["canonical_subtype"] = STANDALONE_CIRCLE_ARC
        self.assertFalse(_extract_revolution_shells_from_guides(net, 1.))

    def test_closed_frame_requires_aperture_subtype_or_verified_legacy_record(self):
        corners = [[0,0,0], [15,0,0], [15,0,20], [0,0,20]]
        net = CurveNetwork3D("g", {i: _make_line(i, corners[i], corners[(i+1)%4], i, (i+1)%4,
                                                role="CANONICAL_RECTANGLE_EDGE") for i in range(4)})
        wall = dict(normal=[0,1,0], axis_u=[1,0,0], axis_v=[0,0,1])
        net.planar_patches = [wall]
        self.assertFalse(_extract_planar_apertures_from_guides(net, 1.))
        wall.update(is_vertical_wall=True, window_fit_records=2)
        self.assertTrue(_extract_planar_apertures_from_guides(net, 1.))
        for kind in (SOLID_BOX_FACE, PLANAR_FRAME, OPEN_FRAME, ARCHITECTURAL_APERTURE):
            for c in net.curves.values():
                c.metadata["canonical_subtype"] = kind
            self.assertEqual(bool(_extract_planar_apertures_from_guides(net, 1.)), kind == ARCHITECTURAL_APERTURE)

    def test_box_interior_detail_survives_actual_purification(self):
        corners = np.array([[-.1,0.,-.12], [.1,0.,-.12], [.1,0.,.12], [-.1,0.,.12]])
        net = CurveNetwork3D("g", {i: _make_line(i, corners[i], corners[(i+1)%4], i, (i+1)%4,
                                                role="CANONICAL_RECTANGLE_EDGE") for i in range(4)})
        net.planar_patches = [dict(normal=[0,1,0], axis_u=[1,0,0], axis_v=[0,0,1],
                                   is_vertical_wall=True, window_fit_records=3, member_curve_ids=list(range(4)))]
        net.nodes = {i: JunctionNode(i, x) for i,x in enumerate(corners)}
        net.curves[41] = _make_line(41, [-.06,0.,-.05], [.05,0.,.06], -1, -1)
        net.rebuild_node_incidence()
        ev = _StubEvidence([_make_train_view(i, 20*i) for i in range(4)])
        for subtype in (SOLID_BOX_FACE, ARCHITECTURAL_APERTURE):
            for i in range(4):
                net.curves[i].metadata["canonical_subtype"] = subtype
            purified, stats = purify_fragmented_curve_network(net, ev, .01, guides=net)
            self.assertEqual(41 in purified.curves, subtype == SOLID_BOX_FACE)
            self.assertEqual(stats["planar_apertures_purified"], int(subtype == ARCHITECTURAL_APERTURE))

    def test_real_shared_t_and_noncanonical_endpoint(self):
        a, b, tip = [0,0,0], [24,0,0], [12,0,0]
        src = CurveNetwork3D("s", {0: line(0,a,b), 1: line(1,tip,[12,10,0])})
        guides = CurveNetwork3D("g", {70: line(70,a,b,"CANONICAL_FRAME_EDGE"),
                                      80: line(80,tip,[12,10,0],"CANONICAL_MUNTIN")})
        c = line(31, [-8,-2,0], [0,.2,0])
        c.end_node_id = 42
        net = CurveNetwork3D("n", {31:c}, {42:JunctionNode(42,c.control_points[-1])})
        _install_observation_fitted_guides(net, guides, None, 1., source_net_for_lanes=src)
        junction, = [n for n in net.nodes.values() if n.kind == "JUNCTION_T"]
        self.assertEqual(junction.degree, 3)
        self.assertEqual(net.nodes[42].degree, 2)
        for cid, end in junction.incident:
            np.testing.assert_allclose(net.curves[cid].control_points[-end], junction.position, atol=1.e-10)
        audit = validate_canonical_integrity(net)
        self.assertEqual(audit["degree_1_junction_t"], 0)
        self.assertGreater(audit["shared_canonical_noncanonical_junctions"], 0)

    def test_joint_shares_displacement_and_recertifies_both_sides(self):
        src = CurveNetwork3D("s", {0: line(0, [0,0,0], [24,0,0]), 1: line(1, [12,1,0], [12,14,0])})
        guides = CurveNetwork3D("g", {9: line(9, [0,0,0], [24,0,0], "CANONICAL_FRAME_EDGE"),
                                      10: line(10, [12,1,0], [12,14,0], "CANONICAL_WINDOW_MUNTIN")})
        net = CurveNetwork3D("context")
        _install_observation_fitted_guides(net, guides, None, 1., source_net_for_lanes=src)
        node, = [n for n in net.nodes.values() if n.kind == "JUNCTION_T"]
        self.assertEqual(node.degree, 3)
        self.assertTrue(.35 <= node.position[1] <= .65)
        for i, e in node.incident:
            c = net.curves[i]
            np.testing.assert_allclose(c.control_points[-e], node.position, atol=1.e-12)
            self.assertLessEqual(c.metadata["canonical_fit_metrics"]["p95_disp_p"], .65)

    def test_dominant_plane_without_wall_is_inert(self):
        segments = [([0,0,0],[14,.1,0]), ([14,.1,0],[26,0,0]), ([26,0,0],[26,12,0])]
        segments.extend(([0,5*i,0],[12,5*i,0]) for i in range(1,12))
        net = CurveNetwork3D("n", {i:line(i,a,b) for i,(a,b) in enumerate(segments)})
        bundle = _make_synthetic_bundle([np.linspace([0,0,0],[.1,0,0],10)])
        ev = GPUViewFieldEvaluator(bundle.train_views, device=torch.device("cpu"))
        stats = _optimize_planar_rectangles_and_grids(net, bundle, ev, 1.)
        self.assertGreater(stats["dominant_planes"], 0)
        self.assertEqual((stats["corners_snapped_90deg"], stats["collinear_merged"]), (0,0))
        self.assertFalse(net.planar_patches)
        for i, pair in enumerate(segments):
            np.testing.assert_array_equal(net.curves[i].control_points, pair)

    def test_provenance_round_trip_and_cole_g1_h9_survival(self):
        pts = np.linspace([-.1,0.,0.], [.1,0.,0.], 30)
        bundle = _make_synthetic_bundle([pts], num_views=4)
        device = torch.device("cpu")
        ev = GPUViewFieldEvaluator(bundle.train_views, device=device)
        net = CurveNetwork3D("n")
        for i, role in enumerate(sorted(ANCHOR_ROLES)):
            c = _make_line(i, pts[0], pts[-1], -1, -1, role=role)
            c.canonical_subtype = PLANAR_FRAME
            c.canonical_fit_mode = "observation_fitted"
            c.metadata = dict(canonical_subtype=PLANAR_FRAME, canonical_source_curve_ids=[51])
            net.curves[i] = c
        folder = Path(__file__).resolve().parents[1] / "outputs" / "h10_audit" / "phase_a"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            net.save_package(tmp, include_derived=False)
            loaded = CurveNetwork3D.load_package(tmp)
        classify_cole_line_categories(loaded, bundle, ev, device)
        for c in loaded.curves.values():
            c.ribbon.cole_grade = COLE_GRADES[0]
        with patch("vec_spline3d_universal.g1_boundary_optimizer.identify_foreground_object_core",
                   return_value=(set(), np.empty((0,3)), list(net.curves))):
            optimize_g1_outer_boundaries(loaded, bundle, ev, device)
        for c in loaded.curves.values():
            c.ribbon.cole_grade = COLE_GRADES[3]
        pruned, _ = prune_network_to_g1_g2_backbone(loaded)
        result = drawable_backbone(pruned, SimpleNamespace(p_med=.01), ImageSpaceLineConfig())
        self.assertEqual(set(net.curves), set(result.curves))
        for i, c in result.curves.items():
            self.assertEqual(c.metadata, net.curves[i].metadata)
            self.assertEqual(c.canonical_fit_mode, "observation_fitted")
            self.assertEqual(c.ribbon.cole_grade, COLE_GRADES[3])
            np.testing.assert_array_equal(c.control_points, net.curves[i].control_points)

    def test_training_only_preflight(self):
        v = _make_train_view(0, 30)
        held = replace(v, split="test")
        net = CurveNetwork3D("n")
        for evaluation, views in (([object()], [v]), ([], [held]), ([], [replace(v, fx=v.fx*2)])):
            bundle = SimpleNamespace(train_views=[v], eval_views=evaluation)
            with self.assertRaisesRegex(ValueError, "training cameras"):
                optimize_canonical_standard_shapes(net, bundle, SimpleNamespace(views=views))
