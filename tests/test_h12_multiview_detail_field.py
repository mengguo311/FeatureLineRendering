"""H12 invariants on calibrated analytic observations, independent of external data."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from vec_spline3d_universal.g2_wireframe_optimizer import optimize_g2_structural_wireframe
from vec_spline3d_universal.image_space_line_layer import (
    ImageSpaceLineConfig, drawable_backbone, prune_network_to_g1_g2_backbone)
from vec_spline3d_universal.multiview_detail_field import (
    MultiviewDetailField, Observation, aggregate, certify, extract_observation, training_hash, unit)
from vec_spline3d_universal.detail_surfel_projection import project_detail_surfels
from vec_spline3d_universal.observed_detail_graph import (
    build_spline_backbone, fit_span, merge_smooth_chains, transverse_keep)
from vec_spline3d_universal.schema import COLE_GRADES, clamped_uniform_knots
from vec_spline3d_universal.surface_detail_cues import surface_geometry, fuse_detail


def cameras():
    views = []
    for i, x in enumerate(np.linspace(-2., 2., 5)):
        pose = np.eye(4)
        pose[0, 3] = x
        views.append(SimpleNamespace(view_name=str(i), split="train", w2c=np.linalg.inv(pose),
                     c2w=pose, cam_center=pose[:3, 3], fx=64., fy=64., cx=64., cy=64., width=128, height=128))
    return views


def samples(x, t):
    n = len(x)
    return dict(position_xyz=x, surface_normal_xyz=np.tile([0., 0., -1.], (n, 1)),
                edge_tangent_xyz=t, scores=np.tile([1., 0., 0., 0., 0.], (n, 1)),
                dark_rgb=np.zeros((n, 3)), geom_conf=np.ones(n), view_idx=np.zeros(n, int))


def ridge(views, occlude=False):
    u = np.arange(-22, 23, dtype=float)
    xyz = np.stack([u, .016*u**2, 256.+u*0], 1)/64.
    tangent = unit(np.stack([np.ones_like(u), .032*u, 0*u], 1))
    smudge = xyz + [0., .8, 0.]
    obs = []
    # One projected pixel equals 1/16 of a world unit.
    xyz[:, :2] *= 4
    smudge[:, :2] *= 4
    for i, v in enumerate(views):
        z = np.full((128, 128), 2. if occlude and i == 4 else 4., np.float32)
        ink, axis = np.zeros_like(z), np.zeros((*z.shape, 2), np.float32)
        for pts in ([xyz, smudge] if i == 0 else [xyz]):
            x, y = np.rint((pts-v.cam_center)[:, :2]*16+64).astype(int).T
            ink[y, x], axis[y, x] = 1., tangent[:, :2]
        obs.append(Observation(z, np.ones_like(z), ink, axis, np.zeros_like(z), np.ones_like(z)))
    return certify(views, obs, [samples(xyz, tangent), samples(smudge, tangent)], 1./16)


class H12Test(unittest.TestCase):
    @staticmethod
    def line_field(xyz):
        x = np.asarray(xyz, float)
        n = len(x)
        return MultiviewDetailField(training_hash(cameras()), 5, 1.,
            position_xyz=x, edge_tangent_xyz=np.tile([1., 0., 0.], (n, 1)),
            surface_normal_xyz=np.tile([0., 0., -1.], (n, 1)),
            dark_rgb=np.zeros_like(x), geom_conf=np.ones(n), tangent_coherence=np.ones(n),
            is_junction=np.zeros(n, bool), crease=np.ones(n), valley=np.zeros(n),
            groove=np.zeros(n), albedo=np.zeros(n), contour=np.zeros(n),
            visible_views=np.full(n, 5), supporting_views=np.full(n, 5),
            independent_view_count=np.full(n, 5), observable_contradictions=np.zeros(n),
            support_ratio=np.ones(n))

    def test_transverse_thinning_preserves_peaks_and_junctions(self):
        line = np.arange(14)[:, None]*np.array([1., 0., 0.])
        field = self.line_field(np.vstack((line, line+[0., 1., 0.])))
        i, j = np.arange(14), np.arange(14, 28)
        def keep(data):
            return transverse_keep(data, data.position_xyz, i, j)
        self.assertTrue(keep(field).all())  # tied scores
        field = replace(field, support_ratio=np.repeat([1., .7], 14))
        np.testing.assert_array_equal(keep(field), np.arange(28) < 14)
        net = build_spline_backbone(field)
        self.assertEqual(len(net.curves), 1)
        np.testing.assert_allclose(next(iter(net.curves.values())).control_points[:, 1], 0.)
        normals = field.surface_normal_xyz.copy()
        normals[-1] *= -1
        mask = keep(replace(field, surface_normal_xyz=normals, is_junction=np.arange(28) == 14))
        self.assertTrue(mask[14] and mask[-1])

    def test_smooth_degree_two_refit_rejects_corner_branch_and_gap(self):
        x = np.arange(21)[:, None]*np.array([1., 0., 0.])
        arms = [np.arange(11), np.arange(20, 9, -1)]
        joined = merge_smooth_chains(self.line_field(x), arms)
        self.assertEqual(len(joined), 1)
        np.testing.assert_array_equal(joined[0], np.arange(21))
        self.assertLessEqual(fit_span(x, np.ones(21))[2], .65)
        corner = x.copy()
        corner[11:] = x[10]+np.arange(1, 11)[:, None]*[0., 1., 0.]
        self.assertEqual(len(merge_smooth_chains(self.line_field(corner), arms)), 2)
        branch = self.line_field(np.vstack((x, corner[11:])))
        self.assertEqual(len(merge_smooth_chains(branch, arms+[np.r_[10, 21:31]])), 3)
        for offset, count in [(1.5, 1), (1.7, 2)]:
            pair = self.line_field(np.vstack((x[:11], x[10:]+[offset, 0., 0.])))
            self.assertEqual(len(merge_smooth_chains(pair, [arms[0], np.arange(11, 22)])), count)

    def test_subpixel_splat_and_empty_prior(self):
        cam = cameras()[2]
        z = np.full((128, 128), 4., np.float32)
        normal = np.tile(np.array([0., 0., -1.], np.float32), (*z.shape, 1))
        geom = SimpleNamespace(depth=z, alpha=np.ones_like(z), geom_conf=np.ones_like(z),
                               normal_cam=normal, depth_jump=np.zeros_like(z))
        def splat(dx):
            return project_detail_surfels(self.line_field([[dx/16., 0., 4.]]), cam, geom)
        strength, axis = splat(.5)
        self.assertAlmostEqual(strength[64, 64], strength[64, 65])
        self.assertLess(abs(splat(.49)[0]-splat(.51)[0]).max(), .02)
        flat = np.full_like(normal, .5)
        args = (flat, flat, np.zeros_like(z), axis, surface_geometry(cam, geom))
        self.assertEqual(fuse_detail(*args, prior=(strength, axis)).fused_ink.max(), 0.)
        weak = (flat, flat, np.full_like(z, .12), axis, args[-1])
        self.assertLessEqual(fuse_detail(*weak, prior=(strength, axis)).fused_ink[64, 64],
                             fuse_detail(*weak).fused_ink[64, 64])

    def test_ridge_vs_single_view_and_baseline(self):
        views = cameras()
        field = ridge(views, True)
        self.assertGreater(len(field.position_xyz), 30)
        self.assertLess(field.position_xyz[:, 1].max(), .6)
        np.testing.assert_array_equal(field.independent_view_count, 4)
        np.testing.assert_array_equal(field.observable_contradictions, 0)
        self.assertEqual(len(ridge([views[0]]*5).position_xyz), 0)
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as path:
            field.save(path)
            loaded = MultiviewDetailField.load(path)
            self.assertEqual(loaded.training_camera_hash, training_hash(views))
            np.testing.assert_array_equal(loaded.position_xyz, field.position_xyz)
            with self.assertRaises(ValueError):
                loaded.position_xyz[0] = 0

    def test_native_cliff_lifts_on_near_sheet(self):
        cam = cameras()[2]
        z = np.full((128, 128), 4., np.float32)
        z[:, 64:] = 7.
        normal = np.tile(np.array([0., 0., -1.], np.float32), (*z.shape, 1))
        jump = np.zeros_like(z)
        jump[:, 63:65] = .4
        geom = SimpleNamespace(depth=z, alpha=np.ones_like(z), geom_conf=np.ones_like(z),
                               normal_cam=normal, normal_world=normal, depth_jump=jump)
        rgb = np.full_like(normal, .8)
        rgb[:, 64:] = .2
        obs, lifted = extract_observation(cam, 2, geom, rgb, rgb)
        self.assertTrue(obs.contour[:, 63].all())
        self.assertFalse(obs.contour[:, 64].any())
        rim = np.concatenate([s["position_xyz"][s["scores"][:, 4] > .5] for s in lifted])
        self.assertGreater(len(rim), 90)
        np.testing.assert_allclose(rim[:, 2], 4.)
        for s in lifted:
            np.testing.assert_array_equal(s["view_idx"], 2)
            np.testing.assert_allclose(s["edge_tangent_xyz"][:, 2], 0., atol=1.e-6)

    def test_missing_or_corrupt_evidence_rejected(self):
        field = ridge(cameras())
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as path:
            field.save(path)
            with (Path(path) / "detail_surfels.npz").open("ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                MultiviewDetailField.load(path)

    def test_split_checked_before_render(self):
        views = cameras()
        views[-1].split = "test"
        with self.assertRaises(ValueError):
            MultiviewDetailField.build(SimpleNamespace(train_views=views, eval_views=[]), "cpu")
        with self.assertRaises(ValueError):
            MultiviewDetailField.build(SimpleNamespace(train_views=views[:-1], eval_views=views[-1:]), "cpu")

    def test_crossings_and_empty_gaps(self):
        for arms in (2, 3):
            pts, tangents = [], []
            for d in np.eye(3)[[0, 1, 0]][:arms]:
                if len(pts) == 2:
                    d = -d
                pts.append(np.arange(0, 13)[:, None]*d)
                tangents.append(np.tile(d, (13, 1)))
            pts.append(np.column_stack([np.arange(20., 32.), np.zeros((12, 2))]))
            tangents.append(np.tile([1., 0., 0.], (12, 1)))
            data = aggregate([samples(np.concatenate(pts), np.concatenate(tangents))], .8)
            n = len(data["crease"])
            self.assertEqual(data["is_junction"].sum(), 1)
            field = MultiviewDetailField(training_hash(cameras()), 5, .8, **data,
                     visible_views=np.full(n, 5), supporting_views=np.full(n, 5),
                     independent_view_count=np.full(n, 5), observable_contradictions=np.zeros(n),
                     support_ratio=np.ones(n))
            net = build_spline_backbone(field)
            self.assertEqual(len(net.curves), arms+1)
            self.assertEqual(max(node.degree for node in net.nodes.values()), arms)
            for c in net.curves.values():
                self.assertEqual((c.primitive_type, c.degree), ("CUBIC_BSPLINE_3D", 3))
                self.assertLessEqual(c.metadata["max_disp_p"], .70)
                self.assertLessEqual(c.metadata["max_step_p"], 2.6)
                x, y, _ = c.evaluate(80)[1].T
                self.assertLess(abs(x*y).max(), 1.e-5)
                self.assertFalse(((x > 12.1) & (x < 19.9)).any())

    def test_depth_test_and_fusion(self):
        views = cameras()
        cam, field = views[2], ridge(views)
        z = np.full((128, 128), 4., np.float32)
        normal = np.tile(np.array([0., 0., -1.], np.float32), (*z.shape, 1))
        geom = SimpleNamespace(depth=z, alpha=np.ones_like(z), geom_conf=np.ones_like(z),
                               normal_cam=normal, depth_jump=np.zeros_like(z))
        z[:, :63] = 2.
        prior = project_detail_surfels(field, cam, geom)
        self.assertEqual(prior[0][:, :63].max(), 0.)
        self.assertGreater(prior[0][64, 65], .3)
        rgb, step = np.full_like(normal, .5), np.full_like(z, .11)
        args = (rgb, rgb, step, np.tile(np.array([0., 1.], np.float32), (*z.shape, 1)),
                surface_geometry(cam, geom))
        base, fused = fuse_detail(*args), fuse_detail(*args, prior=prior)
        self.assertGreater(fused.fused_ink[64, 65], base.fused_ink[64, 65])
        self.assertLess(fused.fused_ink[64, 20], base.fused_ink[64, 20])

    def test_chord_switch_independent_of_field(self):
        net = build_spline_backbone(ridge(cameras()))
        c = next(iter(net.curves.values()))
        hr = SimpleNamespace(p_med=c.pixel_scale, core_net_tree=None)
        cp = np.stack([np.linspace(0, 40, 9), [0, 1, 0, -1, 0, 1, 0, -1, 0], np.zeros(9)], 1)
        c.control_points = cp*c.pixel_scale
        c.knots = clamped_uniform_knots(len(cp), 3)
        c.ribbon.control_normals = np.tile([0., 0., -1.], (len(cp), 1))
        cfg = ImageSpaceLineConfig.h11()
        flattened = drawable_backbone(net, hr, cfg).curves[c.curve_id]
        self.assertEqual(np.ptp(flattened.control_points[:, 1]), 0.)
        for mode in (replace(cfg, disable_chord_straightening=True), ImageSpaceLineConfig.h12()):
            kept = drawable_backbone(net, hr, mode).curves[c.curve_id]
            np.testing.assert_array_equal(kept.control_points, cp*c.pixel_scale)

    def test_g2_conversion_keeps_endpoints(self):
        views = cameras()
        field = ridge(views)
        net = build_spline_backbone(field)
        c = next(iter(net.curves.values()))
        c.primitive_type, c.degree = "LINE_3D", 1
        endpoints = c.control_points[[0, -1]]
        c.control_points = endpoints.copy()
        c.knots = clamped_uniform_knots(2, 1)
        c.ribbon.control_normals = c.ribbon.control_normals[[0, -1]]
        bundle = SimpleNamespace(train_views=views, median_pixel_scale=field.p_med, eval_views=[])
        optimize_g2_structural_wireframe(net, bundle, SimpleNamespace(views=views), "cpu", spline_only=True)
        self.assertEqual((c.primitive_type, c.degree), ("CUBIC_BSPLINE_3D", 3))
        np.testing.assert_array_equal(c.control_points[[0, -1]], endpoints)

    def test_spline_only_and_persistent_grades(self):
        views = cameras()
        field = ridge(views)
        net = build_spline_backbone(field)
        self.assertTrue(net.curves)
        cfg = ImageSpaceLineConfig.h12()
        bundle = SimpleNamespace(train_views=views, median_pixel_scale=field.p_med, eval_views=[])
        ev = SimpleNamespace(views=views)
        stats = optimize_g2_structural_wireframe(net, bundle, ev, "cpu", spline_only=True)
        self.assertEqual(stats["bridged_gaps"] + stats["corners_snapped"], 0)
        for c in drawable_backbone(net, SimpleNamespace(p_med=field.p_med), cfg).curves.values():
            self.assertEqual(c.primitive_type, "CUBIC_BSPLINE_3D")
            self.assertGreater(np.ptp(c.evaluate(64)[1][:, 1]), 2*field.p_med)
            c.ribbon.cole_grade = COLE_GRADES[3]
            c.metadata["h12_persistent_detail"] = True
        self.assertTrue(prune_network_to_g1_g2_backbone(net, h12_field_mode=True)[0].curves)
        self.assertFalse(prune_network_to_g1_g2_backbone(net)[0].curves)


if __name__ == "__main__":
    unittest.main()
