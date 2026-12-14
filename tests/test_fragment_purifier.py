"""Unit tests for the Three-Pillar 3D Fragment & Clutter Purifier (`fragment_purifier.py`):
  1. Pillar 1: High-contradiction / single-view phantom veto vs. wide-baseline detail retention.
  2. Pillar 2: Orientation-binned +-2.1px perceptual band explaining-away (retires parallel duplicate,
     trims shingled overlap tail, preserves perpendicular T-junction branch).
  3. Pillar 3: Planar aperture interior oblique glass-clutter removal + canonical role retention.
  4. Step D: Post-barb removal exposes degree-2 midpoint and fuses collinear LINE_3D halves.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import numpy as np

from vec_spline3d_universal.canonical_detail_evidence import DetailEvidence
from vec_spline3d_universal.fragment_purifier import purify_fragmented_curve_network
from vec_spline3d_universal.multimodal_data import MultiModalView
from vec_spline3d_universal.schema import (
    CurveNetwork3D,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
    clamped_uniform_knots,
)


def _make_train_view(idx: int, azim_deg: float, w: int = 256, h: int = 256) -> MultiModalView:
    rad = math.radians(azim_deg)
    cam_pos = np.array([2.5 * math.sin(rad), -2.5 * math.cos(rad), 0.3], dtype=np.float64)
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
    return MultiModalView(
        view_name=f"train_{idx:02d}",
        split="train",
        width=w,
        height=h,
        fx=260.0,
        fy=260.0,
        cx=w * 0.5,
        cy=h * 0.5,
        w2c=w2c,
        c2w=np.linalg.inv(w2c),
        cam_center=cam_pos,
        alpha=np.ones((h, w), dtype=np.float32),
        outside_hull_dt=np.zeros((h, w), dtype=np.float32),
        edge_strength=np.zeros((h, w), dtype=np.float32),
        edge_mask=np.zeros((h, w), dtype=bool),
        edge_dt=np.zeros((h, w), dtype=np.float32),
        edge_tangent_2d=np.zeros((h, w, 2), dtype=np.float32),
    )


class _StubEvidence:
    """Deterministic multi-view DetailEvidence stub controlled by spatial regions."""

    def __init__(self, views: list[MultiModalView], phantom_pred=None) -> None:
        self.evaluator = SimpleNamespace(views=views, w=views[0].width, h=views[0].height, num_views=len(views))
        self.phantom_pred = phantom_pred

    def query(self, points_world: np.ndarray, tangents_world: np.ndarray) -> DetailEvidence:
        v_cnt = len(self.evaluator.views)
        n = len(points_world)
        obs_mask = np.ones((v_cnt, n), dtype=bool)
        sup_mask = np.ones((v_cnt, n), dtype=bool)
        ind_views = np.full(n, 3, dtype=np.uint8)

        if self.phantom_pred is not None:
            is_ph = np.asarray([bool(self.phantom_pred(p)) for p in points_world], dtype=bool)
            sup_mask[1:, is_ph] = False  # Only 1 view supports phantom points out of `v_cnt` front views!
            ind_views[is_ph] = 1

        return DetailEvidence(
            supported=ind_views >= 3,
            supporting_views=sup_mask.sum(axis=0),
            independent_views=ind_views,
            support_mask=sup_mask,
            observable_views=obs_mask.sum(axis=0),
            observable_mask=obs_mask,
            match_pixel=np.zeros((v_cnt, n), dtype=np.int32),
            reprojection_distance_px=np.full((v_cnt, n), 0.4, dtype=np.float32),
        )


def _make_line(
    cid: int,
    p0: list[float],
    p1: list[float],
    n0: int,
    n1: int,
    *,
    p_med: float = 0.01,
    role: str = "PRIMARY",
    cat: str = "SHARP_CREASE",
) -> ParametricCurvePrimitive:
    rib = RibbonGeometry(
        edge_class="DIHEDRAL_CREASE",
        control_normals=np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64),
        cole_category=cat,
        cole_salience=0.82,
        planar_dihedral_deg=12.0,
    )
    return ParametricCurvePrimitive(
        curve_id=cid,
        primitive_type="LINE_3D",
        control_points=np.array([p0, p1], dtype=np.float64),
        knots=clamped_uniform_knots(2, 1),
        degree=1,
        start_node_id=n0,
        end_node_id=n1,
        pixel_scale=p_med,
        role=role,
        ribbon=rib,
    )


class TestFragmentPurifier(unittest.TestCase):
    def setUp(self) -> None:
        self.views = [_make_train_view(i, az) for i, az in enumerate((-35, -22, -10, 0, 10, 22, 35, 48))]
        self.p_med = 0.01

    def test_pillar1_vetoes_phantom_barb_and_stepd_fuses_collinear_trunk(self) -> None:
        # Long trunk split at x=0.10 (node 1, deg=3) by a 4p phantom barb pointing to (0.10, 0.0, 0.04)
        nodes = {
            0: JunctionNode(0, np.array([0.00, 0.0, 0.0])),
            1: JunctionNode(1, np.array([0.10, 0.0, 0.0])),
            2: JunctionNode(2, np.array([0.22, 0.0, 0.0])),
            3: JunctionNode(3, np.array([0.10, 0.0, 0.04])),
            4: JunctionNode(4, np.array([-0.15, 0.0, 0.12])),
            5: JunctionNode(5, np.array([-0.08, 0.0, 0.12])),
        }
        curves = {
            1: _make_line(1, [0.00, 0.0, 0.0], [0.10, 0.0, 0.0], 0, 1),
            2: _make_line(2, [0.10, 0.0, 0.0], [0.22, 0.0, 0.0], 1, 2),
            # Short 4p phantom barb (z > 0.005, z < 0.06) witnessed in only 1/8 front cameras
            3: _make_line(3, [0.10, 0.0, 0.0], [0.10, 0.0, 0.04], 1, 3),
            # Short 7p genuine structural crease (z = 0.12) witnessed in all 8 wide-baseline cameras
            4: _make_line(4, [-0.15, 0.0, 0.12], [-0.08, 0.0, 0.12], 4, 5),
        }
        net = CurveNetwork3D("barb_fusion_test", curves=curves, nodes=nodes)
        net.rebuild_node_incidence()

        ev = _StubEvidence(self.views, phantom_pred=lambda p: (0.005 < p[2] < 0.06))
        purified, stats = purify_fragmented_curve_network(net, ev, self.p_med)

        # Phantom barb #3 retired -> node 1 becomes degree 2 -> collinear halves #1 and #2 fuse into 1 line!
        # Meanwhile genuine short crease #4 (8/8 views across 83 deg baseline) is preserved!
        self.assertNotIn(3, purified.curves)
        self.assertIn(4, purified.curves)
        self.assertEqual(stats["retired_contradiction_or_phantom"], 1)
        self.assertEqual(stats["fused_collinear_pairs"], 1)
        self.assertEqual(len(purified.curves), 2)

    def test_pillar2_explaining_away_retires_parallel_dup_trims_shingle_preserves_t_branch(self) -> None:
        nodes = {
            0: JunctionNode(0, np.array([-0.12, 0.0, 0.0])),
            1: JunctionNode(1, np.array([0.12, 0.0, 0.0])),
            2: JunctionNode(2, np.array([-0.08, 0.0, 0.012])),
            3: JunctionNode(3, np.array([0.07, 0.0, 0.012])),
            4: JunctionNode(4, np.array([0.04, 0.0, -0.010])),
            5: JunctionNode(5, np.array([0.22, 0.0, -0.010])),
            6: JunctionNode(6, np.array([0.00, 0.0, 0.0])),
            7: JunctionNode(7, np.array([0.00, 0.0, 0.12])),
        }
        curves = {
            # Primary 24p horizontal trunk
            10: _make_line(10, [-0.12, 0.0, 0.0], [0.12, 0.0, 0.0], 0, 1),
            # 15p parallel duplicate offset by +1.2p (< 2.25p) -> fully explained -> retired!
            11: _make_line(11, [-0.08, 0.0, 0.012], [0.07, 0.0, 0.012], 2, 3),
            # 18p partially shingled continuation (x in [0.04, 0.22], overlaps [0.04, 0.12], extends +10p to 0.22) -> trimmed!
            12: _make_line(12, [0.04, 0.0, -0.010], [0.22, 0.0, -0.010], 4, 5),
            # 12p perpendicular vertical T-branch at x=0 -> different orientation bin -> 100% preserved!
            13: _make_line(13, [0.00, 0.0, 0.0], [0.00, 0.0, 0.12], 6, 7),
        }
        net = CurveNetwork3D("explaining_away_test", curves=curves, nodes=nodes)
        net.rebuild_node_incidence()

        purified, stats = purify_fragmented_curve_network(net, _StubEvidence(self.views), self.p_med)
        self.assertIn(10, purified.curves)
        self.assertNotIn(11, purified.curves)
        self.assertIn(12, purified.curves)
        self.assertIn(13, purified.curves)
        self.assertEqual(stats["retired_band_duplicates"], 1)
        self.assertEqual(stats["trimmed_partial_overlaps"], 1)
        # Verify shingled curve #12 had its overlapping left tail trimmed off
        self.assertGreater(float(purified.curves[12].control_points[0, 0]), 0.10)
        self.assertAlmostEqual(float(purified.curves[12].control_points[-1, 0]), 0.22, places=4)

    def test_pillar3_purges_oblique_glass_clutter_inside_window_aperture_and_keeps_muntin(self) -> None:
        # 20p x 24p window frame in XZ plane (normal = [0, -1, 0], e_u = [1, 0, 0], e_v = [0, 0, 1])
        g_nodes = {
            0: JunctionNode(0, np.array([-0.10, 0.0, -0.12]), kind="CORNER"),
            1: JunctionNode(1, np.array([0.10, 0.0, -0.12]), kind="CORNER"),
            2: JunctionNode(2, np.array([0.10, 0.0, 0.12]), kind="CORNER"),
            3: JunctionNode(3, np.array([-0.10, 0.0, 0.12]), kind="CORNER"),
            4: JunctionNode(4, np.array([0.00, 0.0, -0.12]), kind="JUNCTION_T"),
            5: JunctionNode(5, np.array([0.00, 0.0, 0.12]), kind="JUNCTION_T"),
            6: JunctionNode(6, np.array([-0.06, 0.0, -0.05])),
            7: JunctionNode(7, np.array([0.05, 0.0, 0.06])),
        }
        frame_curves = {
            1: _make_line(1, [-0.10, 0.0, -0.12], [0.10, 0.0, -0.12], 0, 1, role="CANONICAL_RECTANGLE_EDGE"),
            2: _make_line(2, [0.10, 0.0, -0.12], [0.10, 0.0, 0.12], 1, 2, role="CANONICAL_RECTANGLE_EDGE"),
            3: _make_line(3, [0.10, 0.0, 0.12], [-0.10, 0.0, 0.12], 2, 3, role="CANONICAL_RECTANGLE_EDGE"),
            4: _make_line(4, [-0.10, 0.0, 0.12], [-0.10, 0.0, -0.12], 3, 0, role="CANONICAL_RECTANGLE_EDGE"),
            5: _make_line(5, [0.00, 0.0, -0.12], [0.00, 0.0, 0.12], 4, 5, role="CANONICAL_WINDOW_MUNTIN", cat="MATERIAL_ALBEDO_EDGE"),
        }
        guides = CurveNetwork3D("guides", curves=dict(frame_curves), nodes=dict(g_nodes))
        guides.planar_patches = [
            {"plane_id": 0, "normal": [0.0, -1.0, 0.0], "axis_u": [1.0, 0.0, 0.0], "axis_v": [0.0, 0.0, 1.0]}
        ]
        guides.rebuild_node_incidence()

        net_curves = dict(frame_curves)
        # Add oblique 15.5p diagonal glass reflection scratch strictly inside window aperture
        net_curves[99] = _make_line(99, [-0.06, 0.0, -0.05], [0.05, 0.0, 0.06], 6, 7, role="PRIMARY")
        net = CurveNetwork3D("window_test", curves=net_curves, nodes=dict(g_nodes))
        net.rebuild_node_incidence()

        purified, stats = purify_fragmented_curve_network(net, _StubEvidence(self.views), self.p_med, guides=guides)
        self.assertNotIn(99, purified.curves)
        self.assertIn(5, purified.curves)
        self.assertEqual(purified.curves[5].role, "CANONICAL_WINDOW_MUNTIN")
        self.assertEqual(stats["retired_surface_patch_clutter"], 1)

    def test_pillar3_purges_oblique_glaze_scratch_on_coaxial_revolution_shell(self) -> None:
        g_nodes = {
            0: JunctionNode(0, np.array([-0.10, -0.02, -0.05])),
            1: JunctionNode(1, np.array([0.10, -0.02, -0.05])),
            2: JunctionNode(2, np.array([-0.10, -0.02, 0.05])),
            3: JunctionNode(3, np.array([0.10, -0.02, 0.05])),
            4: JunctionNode(4, np.array([-0.02, -0.10, -0.03])),
            5: JunctionNode(5, np.array([0.03, -0.095, 0.04])),
        }
        ring_curves = {
            1: _make_line(1, [-0.10, -0.02, -0.05], [0.10, -0.02, -0.05], 0, 1, role="CANONICAL_COAXIAL_ARC"),
            2: _make_line(2, [-0.10, -0.02, 0.05], [0.10, -0.02, 0.05], 2, 3, role="CANONICAL_COAXIAL_ARC"),
        }
        guides = CurveNetwork3D("rev_guides", curves=dict(ring_curves), nodes=dict(g_nodes))
        guides.coaxial_families = [
            {
                "family_id": 0,
                "axis_origin": [0.0, 0.0, 0.0],
                "axis_dir": [0.0, 0.0, 1.0],
                "member_curve_ids": [1, 2],
            }
        ]
        net_curves = dict(ring_curves)
        # Oblique glaze scratch on cylinder shell with weak RGB consistency
        net_curves[77] = _make_line(77, [-0.02, -0.10, -0.03], [0.03, -0.095, 0.04], 4, 5, role="PRIMARY")
        net = CurveNetwork3D("rev_test", curves=net_curves, nodes=dict(g_nodes))
        net.rebuild_node_incidence()

        ev = _StubEvidence(self.views, phantom_pred=lambda p: p[1] < -0.08)
        purified, stats = purify_fragmented_curve_network(net, ev, self.p_med, guides=guides)
        self.assertNotIn(77, purified.curves)
        self.assertIn(1, purified.curves)
        self.assertEqual(purified.curves[1].role, "CANONICAL_COAXIAL_ARC")


if __name__ == "__main__":
    unittest.main()
