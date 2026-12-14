"""Training-only tests of finite local structural proposals and their installation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from tests.test_fragment_purifier import _make_train_view
from tests.test_h10_canonical_naturalness import line
from tests.test_universal_pipeline import _make_synthetic_bundle
from vec_spline3d_universal.canonical_contract import (
    OPEN_FRAME,
    PARALLEL_BEAM_RAIL,
    PLANAR_FRAME,
    SOLID_BOX_FACE,
    STANDALONE_CIRCLE_ARC,
    is_certified_structural_anchor,
    validate_canonical_integrity,
)
from vec_spline3d_universal.canonical_generalized_proposals import (
    Proposal,
    Span,
    angular_union,
    arbitrate_and_certify_proposals,
    build_generalized_guides,
    propose_general_planar_circles,
    propose_local_frames_and_boxes,
    propose_parallel_collinear_beams,
)
from vec_spline3d_universal.canonical_shape_optimizer import optimize_canonical_standard_shapes
from vec_spline3d_universal.fragment_purifier import (
    _extract_planar_apertures_from_guides,
    _extract_revolution_shells_from_guides,
    _install_observation_fitted_guides,
)
from vec_spline3d_universal.schema import CurveNetwork3D
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator


ROT = Rotation.from_rotvec([0.81, -0.37, 0.58]).as_matrix()


def network(segments):
    net = CurveNetwork3D("synthetic")
    for i, (a, b) in enumerate(segments):
        c = line(i, ROT @ a, ROT @ b)
        c.ribbon.planar_dihedral_deg = 80.0
        net.curves[i] = c
    return net


def circle(start, stop, count, height=0.0, radius=18):
    t = np.linspace(np.deg2rad(start), np.deg2rad(stop), count + 1)
    x = np.c_[radius * np.cos(t), radius * np.sin(t), np.full_like(t, height)]
    return list(zip(x, x[1:]))


class Witnesses:
    """Exact independent lifts with optional camera-dependent drift."""

    def __init__(self, drift=False):
        self.drift = drift
        self.evaluator = SimpleNamespace(
            views=[
                replace(
                    _make_train_view(i, a, 16, 16), cam_center=_make_train_view(i, a, 16, 16).cam_center * 100
                )
                for i, a in enumerate((-65, -35, -15, 15, 35, 65))
            ]
        )

    def query(self, x, d):
        self.x = x
        return SimpleNamespace(
            support_mask=np.ones((6, len(x)), bool),
            match_pixel=np.zeros((6, len(x)), int),
            independent_views=np.full(len(x), 3),
        )

    def lift_witness_pixels(self, pixel):
        x = np.tile(self.x, (6, 1, 1))
        if self.drift:
            x[:3, :, 2] += 1.3
            x[3:, :, 2] -= 1.3
        return x


def install(source, proof=None):
    proof = proof or Witnesses()
    guides, stats = build_generalized_guides(source, deepcopy(source), proof, 1.0, [])
    dest = deepcopy(source)
    result = _install_observation_fitted_guides(dest, guides, proof, 1.0, source_net_for_lanes=source)
    return dest, stats, result


def digest(net):
    h = hashlib.sha256()
    for i, c in sorted(net.curves.items()):
        h.update(str((i, c.role, c.start_node_id, c.end_node_id)).encode())
        h.update(c.control_points.tobytes())
        h.update(c.knots.tobytes())
    return h.hexdigest()


class GeneralizedCanonicalTests(unittest.TestCase):
    def test_unmeasured_dihedrals_and_pure_stripes(self):
        from tests.test_h10_canonical_naturalness import arc

        for net, kind in (
            (CurveNetwork3D("arc", {0: arc(0)}), STANDALONE_CIRCLE_ARC),
            (network(circle(0, 140, 14)), STANDALONE_CIRCLE_ARC),
            (network([([0, 0, 0], [26, 0, 0]), ([0, 4, 0], [26, 4, 0])]), PARALLEL_BEAM_RAIL),
            (network([([0, 0, 0], [26, 0, 0]), ([26, 0, 0], [26, 18, 0])]), OPEN_FRAME),
        ):
            for c in net.curves.values():
                c.ribbon.planar_dihedral_deg = 0.0
                c.ribbon.photometric_stationarity = 0.1
            dest, _, result = install(net)
            self.assertIn(kind, {c.canonical_subtype for c in dest.curves.values()})
            self.assertEqual(result["scaffold_retained_guides"], 0)
            for c in net.curves.values():
                c.ribbon.edge_class = "SURFACE_STRIPE"
            dest, _, result = install(net)
            self.assertEqual(result["installed_guides"], 0)
            self.assertEqual(digest(net), digest(dest))

    def test_sweep_disconnected_line_does_not_close_gap(self):
        from tests.test_h10_canonical_naturalness import arc

        net = network(circle(220, 244, 1, radius=12))
        seed = arc(1)
        seed.control_points = seed.control_points @ ROT.T
        net.curves[1] = seed
        (q,) = propose_general_planar_circles(net, 1.0)
        self.assertEqual(q.claims, {0, 1})
        # A semicircle just over pi after refitting splits at the primitive
        # limit. Count connected observed sectors, not serialization cuts.
        sectors = angular_union([np.linspace(*s.circle[-2:], 12) for s in q.spans])
        self.assertEqual(len(sectors), 2)
        self.assertTrue(all(s.length >= 4 for s in q.spans))
        self.assertAlmostEqual(sum(s.circle[-1] - s.circle[-2] for s in q.spans), np.deg2rad(204), delta=0.03)
        net.curves[0].ribbon.edge_class = "SURFACE_STRIPE"
        (q,) = propose_general_planar_circles(net, 1.0)
        self.assertEqual(q.claims, {1})

    def test_chipped_corner_retains_measured_endpoints(self):
        net = network([([0, 0, 0], [20, 0, 0]), ([24, 3, 0.4], [24, 23, 0.4])])
        (q,) = propose_local_frames_and_boxes(net, 1.0)
        self.assertEqual(q.kind, OPEN_FRAME)
        for s in q.spans:
            ref = net.curves[s.ids[0]].control_points
            self.assertTrue(np.allclose(s.points, ref) or np.allclose(s.points[::-1], ref))
        crossing = network([([0, 0, 0], [26, 0, 0]), ([23, 0, 0], [23, 20, 0])])
        self.assertFalse(propose_local_frames_and_boxes(crossing, 1.0))

    def test_one_occluded_side_degrades_to_certified_u_only(self):
        class HiddenSide(Witnesses):
            def query(self, x, d):
                proof = super().query(x, d)
                proof.support_mask[:, (x @ ROT)[:, 1] > 17.9] = False
                return proof

        vertices = np.array([[0, 0, 0], [28, 0, 0], [28, 18, 0], [0, 18, 0]])
        net = network(zip(vertices, np.roll(vertices, -1, axis=0)))
        rect = [q for q in propose_local_frames_and_boxes(net, 1.0) if q.kind == PLANAR_FRAME]
        self.assertEqual(len(rect), 1)
        accepted, _ = arbitrate_and_certify_proposals(rect, HiddenSide(), 1.0, net)
        self.assertEqual(len(accepted), 1)
        self.assertEqual((accepted[0].kind, accepted[0].claims), (OPEN_FRAME, {0, 1, 3}))
        self.assertEqual(rect[0].kind, PLANAR_FRAME)
        self.assertFalse(arbitrate_and_certify_proposals(rect, Witnesses(True), 1.0, net)[0])

    def test_weak_silhouette_tube_requires_tighter_lift(self):
        class Offset(Witnesses):
            def lift_witness_pixels(self, pixel):
                data = super().lift_witness_pixels(pixel)
                data[:3, :, 2] += 0.7
                data[3:, :, 2] -= 0.7
                return data

        net = network([([0, 0, 0], [28, 0, 0]), ([0, 5, 0], [28, 5, 0])])
        for c in net.curves.values():
            c.ribbon.edge_class = "SILHOUETTE_CONTOUR"
            c.ribbon.photometric_stationarity = 0.3
        pairs = propose_parallel_collinear_beams(net, 1.0)
        self.assertTrue(arbitrate_and_certify_proposals(pairs, Witnesses(), 1.0, net)[0])
        rejected, stats = arbitrate_and_certify_proposals(pairs, Offset(), 1.0, net)
        self.assertFalse(rejected)
        self.assertEqual(stats["beams_rails"]["reasons"]["subset_drift"], 1)

    def test_partial_views_require_shared_spatial_support(self):
        class Partial(Witnesses):
            def query(self, x, d):
                response = super().query(x, d)
                response.support_mask[:] = False
                for j in range(6):
                    selected = np.arange(len(x)) % 17
                    start = (j % 3) * 5
                    response.support_mask[j] = (selected >= start) & (selected < start + 5)
                return response

        net = network([([0, 0, 0], [30, 0, 0]), ([0, 5, 0], [30, 5, 0])])
        qs = propose_parallel_collinear_beams(net, 1.0)
        self.assertTrue(arbitrate_and_certify_proposals(qs, Partial(), 1.0, net)[0])
        self.assertFalse(arbitrate_and_certify_proposals(qs, Partial(True), 1.0, net)[0])

    def test_validated_sides_are_clipped_to_finite_support(self):
        corners = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [30.0, 20.0, 0.0], [0.0, 20.0, 0.0]])
        edges = list(zip(corners, np.roll(corners, -1, axis=0)))
        net = network([(a + 0.2 * (b - a), b - 0.2 * (b - a)) for a, b in edges])
        qs = propose_local_frames_and_boxes(net, 1.0, validated=[corners @ ROT.T])
        (rect,) = [q for q in qs if q.kind == PLANAR_FRAME]
        self.assertEqual(len(rect.claims), 4)
        for s in rect.spans:
            ref = net.curves[s.ids[0]].control_points
            self.assertTrue(np.allclose(s.points, ref) or np.allclose(s.points[::-1], ref))

    def test_tilted_fragment_chain_and_gap(self):
        for sweep in (360, 290, 120):
            source = network(circle(27, 27 + sweep, sweep // 10))
            proposals = propose_general_planar_circles(source, 1.0)
            self.assertEqual(len(proposals), 1)
            q = proposals[0]
            self.assertEqual(q.kind, STANDALONE_CIRCLE_ARC)
            self.assertAlmostEqual(
                sum(s.circle[-1] - s.circle[-2] for s in q.spans), np.deg2rad(sweep), places=3
            )
            dest, _, result = install(source)
            self.assertGreater(result["installed_guides"], 0)
            self.assertEqual(result["scaffold_retained_guides"], 0)
            self.assertFalse(_extract_revolution_shells_from_guides(dest, 1.0))
            for c in dest.curves.values():
                if is_certified_structural_anchor(c):
                    self.assertEqual(c.role, "CANONICAL_PLANAR_ARC")
                    self.assertEqual(c.canonical_fit_mode, "observation_fitted")
                    local = c.evaluate(200)[1] @ ROT
                    angles = (np.degrees(np.arctan2(local[:, 1], local[:, 0])) - 27 + 2) % 360
                    self.assertTrue(np.all(angles <= sweep + 4))

    def test_spline_and_arc_inputs(self):
        from scipy.interpolate import make_interp_spline
        from tests.test_h10_canonical_naturalness import arc

        trace = arc(0)
        trace.control_points = trace.control_points @ ROT.T
        self.assertTrue(propose_general_planar_circles(CurveNetwork3D("arc", {0: trace}), 1.0))
        u, xyz, _, _ = trace.evaluate(20)
        spline = make_interp_spline(u, xyz)
        trace.primitive_type = "CUBIC_BSPLINE_3D"
        trace.degree, trace.control_points, trace.knots = spline.k, spline.c, spline.t
        self.assertTrue(propose_general_planar_circles(CurveNetwork3D("spline", {0: trace}), 1.0))

        theta = np.linspace(0.0, 2 * np.pi, 41)
        ring = np.c_[15 * np.cos(theta), 15 * np.sin(theta), np.zeros_like(theta)] @ ROT.T
        spline = make_interp_spline(theta / (2 * np.pi), ring)
        trace.control_points, trace.knots = spline.c, spline.t
        full = propose_general_planar_circles(CurveNetwork3D("closed", {0: trace}), 1.0)
        self.assertEqual(len(full), 1)
        self.assertAlmostEqual(sum(s.circle[-1] - s.circle[-2] for s in full[0].spans), 2 * np.pi)

    def test_angular_union_and_stack(self):
        trace = np.deg2rad([340, 358, 13, 30])
        self.assertAlmostEqual(sum(b - a for a, b in angular_union([trace] * 10)), np.deg2rad(50))
        self.assertFalse(propose_general_planar_circles(network(circle(340, 390, 5) * 6), 1.0))
        net = network(circle(0, 130, 13) + circle(0, 130, 13, 6.0))
        dst, stats, _ = install(net)
        self.assertEqual(stats["families"]["coaxial_stacks"]["accepted"], 1)
        self.assertEqual(len(dst.coaxial_families), 1)
        self.assertEqual(validate_canonical_integrity(dst)["stale_family_ids"], 0)

    def test_tilted_rectangle_adjacent_box_and_open_frame(self):
        a, b, c, d, e, f = np.array(
            [[0, 0, 0], [30, 0, 0], [30, 18, 0], [0, 18, 0], [0, 0, 16], [30, 0, 16]], float
        )
        sides = [(a, b), (b, c), (c, d), (d, a), (a, e), (e, f), (f, b)]
        for k, kind in ((2, OPEN_FRAME), (3, OPEN_FRAME), (4, PLANAR_FRAME), (7, SOLID_BOX_FACE)):
            net = network(sides[:k] + [([5, 4, 0], [8, 8, 0])])
            proposals = propose_local_frames_and_boxes(net, 1.0)
            self.assertIn(kind, [q.kind for q in proposals])
            dst, _, result = install(net)
            self.assertGreaterEqual(result["installed_guides"], k)
            self.assertEqual(
                {c.canonical_subtype for c in dst.curves.values() if is_certified_structural_anchor(c)},
                {kind},
            )
            np.testing.assert_array_equal(dst.curves[k].control_points, net.curves[k].control_points)
            self.assertFalse(_extract_planar_apertures_from_guides(dst, 1.0))

    def test_finite_beams_taper_and_bevel(self):
        for other in (([0, 5, 0], [28, 6.2, 0]), ([34, 0.25, 0], [55, 0.25, 0])):
            net = network([([0, 0, 0], [28, 0, 0]), other, ([28, 0, 0], [30, -2, 0])])
            self.assertEqual(len(propose_parallel_collinear_beams(net, 1.0)), 1)
            dst, _, result = install(net)
            self.assertEqual(result["installed_guides"], 2)
            self.assertLessEqual(validate_canonical_integrity(dst)["max_disp_p"], 1.0)
            np.testing.assert_array_equal(dst.curves[2].control_points, net.curves[2].control_points)
            for c in dst.curves.values():
                if c.canonical_subtype == PARALLEL_BEAM_RAIL:
                    x = c.evaluate(50)[1] @ ROT
                    self.assertFalse(np.any((x[:, 0] > 28.1) & (x[:, 0] < 33.9)))
                    if c.source_parent_ids == [1] and other[0][0] == 0:
                        self.assertGreater(np.ptp(x[:, 1]), 0.5)

    def test_double_trace_is_not_a_connecting_member(self):
        net = network([([0, 0, 0], [20, 0, 0]), ([-5, 2, 0], [27, 2, 0])])
        for c in net.curves.values():
            c.ribbon.edge_class = "SURFACE_STRIPE"
        self.assertFalse(propose_parallel_collinear_beams(net, 1.0))
        connected = network([([0, 0, 0], [20, 0, 0]), ([-3, 14, 0], [27, 14, 0]), ([0, 0, 0], [-3, 14, 0])])
        for c in connected.curves.values():
            c.ribbon.edge_class = "SURFACE_STRIPE"
        self.assertTrue(propose_parallel_collinear_beams(connected, 1.0))

    def test_no_unsupported_half_of_a_beam_group(self):
        class MissingSide(Witnesses):
            def query(self, x, d):
                response = super().query(x, d)
                response.independent_views[(x @ ROT)[:, 1] > 2] = 0
                return response

        net = network([([0, 0, 0], [28, 0, 0]), ([0, 6, 0], [28, 6, 0])])
        dest, _, result = install(net, MissingSide())
        self.assertEqual(result["incomplete_structures"], 1)
        self.assertEqual(result["installed_guides"], 0)
        self.assertEqual(digest(net), digest(dest))

    def test_calibration_baseline_and_small_arc(self):
        net = network(circle(20, 180, 10, radius=6.5))
        proposals = propose_general_planar_circles(net, 1.0)
        self.assertTrue(proposals)
        proof = Witnesses()
        accepted, _ = arbitrate_and_certify_proposals(proposals, proof, 1.0)
        self.assertEqual(len(accepted), 1)
        center = proof.evaluator.views[0].cam_center
        proof.evaluator.views = [replace(v, cam_center=center) for v in proof.evaluator.views]
        accepted, stats = arbitrate_and_certify_proposals(proposals, proof, 1.0)
        self.assertFalse(accepted)
        self.assertEqual(stats["circles_arcs"]["reasons"]["baseline"], 1)

    def test_nonplanar_contour_and_view_drift_leave_no_edits(self):
        t = np.linspace(0, np.pi * 1.8, 33)
        organic = np.c_[23 * np.cos(t), 12 * np.sin(t), 4 * np.sin(3 * t)]
        for net in (network(zip(organic, organic[1:])), network(circle(0, 150, 15))):
            before = digest(net)
            dest, _, result = install(net, Witnesses(True))
            self.assertEqual(result["installed_guides"], 0)
            self.assertEqual(digest(dest), before)

    def test_arbitration_uses_energy_in_both_directions(self):
        source = network(circle(0, 150, 15))
        q = propose_general_planar_circles(source, 1.0)[0]
        rail = Span((0,), np.array([[0.0, 0, 0], [17.0, 0, 0]]))
        competitor = Proposal("beams_rails", PARALLEL_BEAM_RAIL, [rail], 1)
        for winner, loser in ((q, competitor), (competitor, q)):
            winner.spans[0].error = 0.0
            loser.spans[0].error = 0.23
            accepted, stats = arbitrate_and_certify_proposals([competitor, q], Witnesses(), 1.0)
            self.assertEqual(len(accepted), 1)
            self.assertIs(accepted[0], winner)
            self.assertEqual(stats[loser.family]["reasons"]["competing_claim"], 1)
        rail.error = 2.0
        self.assertFalse(arbitrate_and_certify_proposals([competitor], Witnesses(), 1.0)[0])

    def test_training_only_sentinel_geometry_hash(self):
        class HeldOut:
            split = "test"
            view_name = "held_out"

            @property
            def rgb(self):
                raise AssertionError("held-out RGB read")

            depth = rgb

        source = network(circle(0, 130, 13))
        p = 2.2 / 180
        for c in source.curves.values():
            c.control_points *= p
            c.pixel_scale = p
        bundle = _make_synthetic_bundle([c.control_points for c in source.curves.values()])
        views = []
        for v in bundle.train_views:
            depth = np.zeros_like(v.alpha)
            for c in source.curves.values():
                xyz = c.evaluate(32)[1] @ v.w2c[:3, :3].T + v.w2c[:3, 3]
                uv = np.rint(xyz[:, :2] / xyz[:, 2:] * [v.fx, v.fy] + [v.cx, v.cy]).astype(int)
                depth[uv[:, 1], uv[:, 0]] = xyz[:, 2]
            views.append(replace(v, depth=depth, depth_jump=np.zeros_like(depth)))
        bundle = replace(bundle, train_views=views)
        ev = GPUViewFieldEvaluator(views, device=torch.device("cpu"))

        def optimize(data):
            return optimize_canonical_standard_shapes(
                source, data, ev, purified_shapes=True, detail_evaluator=ev
            )[0]

        original = optimize(bundle)
        self.assertGreater(validate_canonical_integrity(original)["canonical_curves"], 0)
        held = replace(bundle, eval_views=[HeldOut()])
        with self.assertRaisesRegex(ValueError, "eval_views"):
            optimize(held)
        self.assertEqual(digest(original), digest(optimize(replace(held, eval_views=[]))))
