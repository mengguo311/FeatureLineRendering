"""Synthetic unit tests and security boundary checks for vec_spline3d_universal."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from vec_spline3d_universal.horizon_decoupling import decouple_static_vs_horizon_curves
from vec_spline3d_universal.multimodal_data import MultiModalSceneBundle, MultiModalView, PregroupedCarrier3D
from vec_spline3d_universal.radegs_backend import IS_NATIVE_RADEGS, GaussianRasterizationSettings, GaussianRasterizer
from vec_spline3d_universal.schema import (
    CurveNetwork3D,
    GeometricCarrierSpec,
    ParametricCurvePrimitive,
    RibbonGeometry,
    StrokeCalibrationSpec,
    clamped_uniform_knots,
    resolve_safe_path,
)
from vec_spline3d_universal.stage1_epipolar_triangulate import (
    ConsolidatedRidgeChain,
    GPUViewFieldEvaluator,
    run_stage1_epipolar_triangulate,
)
from vec_spline3d_universal.stage2_mdl_carrier_cover import run_stage2_mdl_carrier_cover
from vec_spline3d_universal.stage3_carrier_topology import run_stage3_carrier_topology
from vec_spline3d_universal.stage4_carrier_ba import run_stage4_carrier_ba


def _make_synthetic_bundle(
    polylines_gt: list[np.ndarray],
    num_views: int = 6,
    h: int = 160,
    w: int = 160,
) -> MultiModalSceneBundle:
    """Create a calibrated multi-view synthetic bundle observing 3D polylines on z=0."""
    views: list[MultiModalView] = []
    fx = fy = 180.0
    cx = cy = 79.5

    for k in range(num_views):
        ang = 2.0 * math.pi * k / num_views
        cam_c = np.array([0.85 * math.cos(ang), 0.85 * math.sin(ang), 2.2], dtype=np.float64)
        fwd = -cam_c / np.linalg.norm(cam_c)
        up_ref = np.array([0.0, 1.0, 0.0]) if abs(fwd[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        t = -R @ cam_c
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R
        w2c[:3, 3] = t
        c2w = np.linalg.inv(w2c)

        edge_mask = np.zeros((h, w), dtype=bool)
        tang2d = np.zeros((h, w, 2), dtype=np.float32)
        for pts_curve in polylines_gt:
            Xc = pts_curve @ R.T + t[None, :]
            u = fx * (Xc[:, 0] / Xc[:, 2]) + cx
            v = fy * (Xc[:, 1] / Xc[:, 2]) + cy
            for si in range(len(u) - 1):
                du = u[si + 1] - u[si]
                dv = v[si + 1] - v[si]
                tn = math.hypot(du, dv)
                tu, tv = (du / tn, dv / tn) if tn > 1e-6 else (1.0, 0.0)
                steps = max(2, int(math.ceil(tn * 2.0)))
                us = np.round(np.linspace(u[si], u[si + 1], steps)).astype(np.int32)
                vs = np.round(np.linspace(v[si], v[si + 1], steps)).astype(np.int32)
                ok = (us >= 0) & (us < w) & (vs >= 0) & (vs < h)
                edge_mask[vs[ok], us[ok]] = True
                tang2d[vs[ok], us[ok]] = [tu, tv]

        dt, idx_near = distance_transform_edt(~edge_mask, return_indices=True)
        tang_full = tang2d[idx_near[0], idx_near[1]]
        alpha = np.ones((h, w), dtype=np.float32)
        out_dt = np.zeros((h, w), dtype=np.float32)

        views.append(
            MultiModalView(
                view_name=f"v{k}",
                split="train",
                width=w,
                height=h,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
                w2c=w2c,
                c2w=c2w,
                cam_center=cam_c,
                alpha=alpha,
                outside_hull_dt=out_dt,
                edge_strength=edge_mask.astype(np.float32),
                edge_mask=edge_mask,
                edge_dt=dt.astype(np.float32),
                edge_tangent_2d=tang_full.astype(np.float32),
                skeleton=edge_mask,
                rgb=np.ones((h, w, 3), dtype=np.float32),
                depth=None,
                front_depth=None,
                depth_jump=None,
                is_original_c2l_build=True,
            )
        )

    return MultiModalSceneBundle(
        scene_name="synthetic_test",
        train_views=views,
        eval_views=[],
        parents=[],
        canonical_gaussians_path=None,
        median_pixel_scale=2.2 / fx,
        surface_ply_path=None,
    )


class TestUniversalPipeline(unittest.TestCase):
    def test_resolve_safe_path_rejects_traversal_and_prefix_bypass(self) -> None:
        allowed_dir = "/home/u00134/.gemini/antigravity/scratch/vec_spline3d_universal/outputs/ok.json"
        res = resolve_safe_path(allowed_dir)
        self.assertTrue(str(res).endswith("outputs/ok.json"))

        with self.assertRaises(ValueError):
            resolve_safe_path("/home/u00134/.gemini/antigravity/scratch/vec_spline3d_universal/../../../etc/passwd")

        with self.assertRaises(ValueError):
            resolve_safe_path("/home/u00134/cglib/data/full_malicious/file.json")

    def test_stage2_mdl_retires_collinear_fragments_into_single_carrier(self) -> None:
        line_pts = np.linspace(np.array([-0.35, 0.0, 0.0]), np.array([0.35, 0.0, 0.0]), 60)
        bundle = _make_synthetic_bundle([line_pts])
        p_med = bundle.median_pixel_scale
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)

        rng = np.random.default_rng(42)
        spans = [(-0.35, -0.19), (-0.17, -0.02), (0.00, 0.16), (0.18, 0.35), (-0.15, 0.12)]
        ridges = []
        for idx, (xa, xb) in enumerate(spans):
            xs = np.linspace(xa, xb, 10)
            pts = np.column_stack([xs, rng.normal(0.0, 0.15 * p_med, size=10), rng.normal(0.0, 0.15 * p_med, size=10)])
            ridges.append(
                ConsolidatedRidgeChain(
                    ridge_id=idx,
                    points_3d=pts,
                    pixel_scale=p_med,
                    supporting_views=["v0", "v1", "v2"],
                    source_parent_ids=[idx],
                    is_silhouette_jump=False,
                    confidence=3.5,
                )
            )

        curves, carriers, stats = run_stage2_mdl_carrier_cover(ridges, bundle, evaluator)
        self.assertEqual(len(carriers), 1, f"Expected 1 carrier, got {len(carriers)}: {stats}")
        only_curve = next(iter(curves.values()))
        self.assertEqual(only_curve.primitive_type, "LINE_3D")
        self.assertGreaterEqual(only_curve.arc_length(), 0.66)

    def test_stage2_mdl_recovers_closed_tilted_circle_and_retires_broken_arcs(self) -> None:
        # Arbitrary 20-deg tilted 3D circle with 3 broken arc fragments -> 1 CLOSED_CIRCLE carrier!
        th = np.linspace(0.0, 2.0 * math.pi, 160)
        r = 0.24
        tilt = math.radians(20.0)
        e1 = np.array([1.0, 0.0, 0.0])
        e2 = np.array([0.0, math.cos(tilt), math.sin(tilt)])
        circ_pts = r * (np.cos(th)[:, None] * e1[None, :] + np.sin(th)[:, None] * e2[None, :])
        bundle = _make_synthetic_bundle([circ_pts])
        p_med = bundle.median_pixel_scale
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)

        arc_spans = [(0.05, 1.85), (2.05, 4.10), (4.30, 6.10)]
        ridges = []
        for idx, (a0, a1) in enumerate(arc_spans):
            ts = np.linspace(a0, a1, 18)
            pts = r * (np.cos(ts)[:, None] * e1[None, :] + np.sin(ts)[:, None] * e2[None, :])
            ridges.append(
                ConsolidatedRidgeChain(
                    ridge_id=idx,
                    points_3d=pts,
                    pixel_scale=p_med,
                    supporting_views=["v0", "v1", "v2", "v3"],
                    source_parent_ids=[idx],
                    is_silhouette_jump=False,
                    confidence=4.0,
                )
            )

        curves, carriers, stats = run_stage2_mdl_carrier_cover(ridges, bundle, evaluator)
        self.assertEqual(len(carriers), 1, f"Expected 1 closed-circle carrier, got {len(carriers)}: {stats}")
        car = next(iter(carriers.values()))
        self.assertTrue(car.is_closed_loop)
        self.assertEqual(car.carrier_type, "CIRCLE_3D")
        self.assertEqual(len(curves), 2)

    def test_stage3_and_stage4_preserve_carrier_collinearity_across_x_and_t_junctions(self) -> None:
        h_pts = np.linspace(np.array([-0.35, 0.0, 0.0]), np.array([0.35, 0.0, 0.0]), 60)
        v_pts = np.linspace(np.array([0.0, -0.32, 0.0]), np.array([0.0, 0.32, 0.0]), 60)
        t_pts = np.linspace(np.array([0.20, -0.28, 0.0]), np.array([0.20, 0.0, 0.0]), 40)
        bundle = _make_synthetic_bundle([h_pts, v_pts, t_pts])
        p_med = bundle.median_pixel_scale
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)

        curves = {
            0: ParametricCurvePrimitive(
                0, "LINE_3D", np.vstack([h_pts[0], h_pts[-1]]), clamped_uniform_knots(2, 1), 1, carrier_id=0, pixel_scale=p_med
            ),
            1: ParametricCurvePrimitive(
                1,
                "LINE_3D",
                np.vstack([v_pts[0] + [0, 0, 1.2 * p_med], v_pts[-1] + [0, 0, 1.2 * p_med]]),
                clamped_uniform_knots(2, 1),
                1,
                carrier_id=1,
                pixel_scale=p_med,
            ),
            2: ParametricCurvePrimitive(
                2,
                "LINE_3D",
                np.vstack([t_pts[0], np.array([0.20, -1.5 * p_med, 0.8 * p_med])]),
                clamped_uniform_knots(2, 1),
                1,
                carrier_id=2,
                pixel_scale=p_med,
            ),
        }
        carriers = {
            0: GeometricCarrierSpec(0, "LINE_3D", np.zeros(3), np.array([1.0, 0.0, 0.0]), member_curve_ids=[0]),
            1: GeometricCarrierSpec(1, "LINE_3D", np.zeros(3), np.array([0.0, 1.0, 0.0]), member_curve_ids=[1]),
            2: GeometricCarrierSpec(2, "LINE_3D", np.array([0.2, -0.14, 0.0]), np.array([0.0, 1.0, 0.0]), member_curve_ids=[2]),
        }

        net, s3_stats = run_stage3_carrier_topology(curves, carriers, bundle, evaluator)
        self.assertEqual(s3_stats["x_junctions_created"], 1)
        self.assertEqual(s3_stats["t_junctions_created"], 1)

        sm = net.summary_stats()
        self.assertEqual(sm["num_unique_carriers"], 3)
        self.assertEqual(sm["node_degrees"]["deg4plus_x"], 1)
        self.assertEqual(sm["node_degrees"]["deg3_t"], 1)

        net_ba, _ = run_stage4_carrier_ba(net, bundle, evaluator, device=device, num_steps=40)
        h_members = net_ba.carriers[0].member_curve_ids
        self.assertEqual(len(h_members), 3)
        h_nids = list({net_ba.curves[c].start_node_id for c in h_members} | {net_ba.curves[c].end_node_id for c in h_members})
        pts_h = np.stack([net_ba.nodes[n].position for n in h_nids], axis=0)
        pts_h = pts_h[np.argsort(pts_h[:, 0])]
        chord = pts_h[-1] - pts_h[0]
        chord /= np.linalg.norm(chord)
        perp_dev = np.linalg.norm(np.cross(pts_h - pts_h[0], chord), axis=1)
        self.assertLess(float(np.max(perp_dev)), 0.15 * p_med)

    def test_stage2_polygonal_chord_chain_recovers_analytic_arc(self) -> None:
        # 5 short straight chords approximating a 120-deg circular arch -> recovered as exact ARC_3D!
        r = 0.28
        th_full = np.linspace(0.2, 2.3, 120)
        arch_gt = np.column_stack([r * np.cos(th_full), r * np.sin(th_full), np.zeros_like(th_full)])
        bundle = _make_synthetic_bundle([arch_gt])
        p_med = bundle.median_pixel_scale
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)

        knots_th = np.linspace(0.2, 2.3, 6)
        ridges = []
        for idx in range(5):
            p0 = np.array([r * math.cos(knots_th[idx]), r * math.sin(knots_th[idx]), 0.0])
            p1 = np.array([r * math.cos(knots_th[idx + 1]), r * math.sin(knots_th[idx + 1]), 0.0])
            pts = np.linspace(p0, p1, 6)
            ridges.append(
                ConsolidatedRidgeChain(
                    ridge_id=idx,
                    points_3d=pts,
                    pixel_scale=p_med,
                    supporting_views=["v0", "v1", "v2"],
                    source_parent_ids=[idx],
                    is_silhouette_jump=False,
                    confidence=3.8,
                )
            )

        curves, carriers, stats = run_stage2_mdl_carrier_cover(ridges, bundle, evaluator)
        self.assertGreaterEqual(stats["chord_chain_arc_proposals"], 1)
        arc_curves = [c for c in curves.values() if c.primitive_type == "ARC_3D"]
        self.assertEqual(len(arc_curves), 1, f"Expected unified ARC_3D, got {curves}")
        self.assertEqual(len(carriers), 1)

    def test_stage1_pregrouped_carriers_prune_sky_spike_and_rescue_corroborated_unknown(self) -> None:
        valid_line = np.linspace(np.array([-0.25, 0.0, 0.0]), np.array([0.25, 0.0, 0.0]), 40)
        bundle = _make_synthetic_bundle([valid_line])
        # Mark outer image border as alpha=0 sky so sky spike triggers hull violation
        for vw in bundle.train_views:
            vw.alpha[:15, :] = 0.0
            vw.alpha[-15:, :] = 0.0
        bundle.pregrouped_carriers = [
            PregroupedCarrier3D(
                carrier_id=10,
                points_3d=np.linspace(np.array([-0.25, 0.0, 0.0]), np.array([0.05, 0.0, 0.0]), 12),
                is_active_group=True,
                is_baseline=True,
                reason_code=0,
                num_kernels=25,
                num_seedlets=5,
                supported_length_p=20.0,
                kind="line",
            ),
            PregroupedCarrier3D(
                carrier_id=11,
                points_3d=np.linspace(np.array([0.06, 0.0, 0.0]), np.array([0.25, 0.0, 0.0]), 8),
                is_active_group=False,
                is_baseline=False,
                reason_code=2,
                num_kernels=9,
                num_seedlets=2,
                supported_length_p=12.0,
                kind="seedlet",
            ),
            PregroupedCarrier3D(
                carrier_id=12,
                points_3d=np.linspace(np.array([0.60, 0.72, 0.0]), np.array([0.85, 0.85, 0.0]), 10),
                is_active_group=True,
                is_baseline=False,
                reason_code=0,
                num_kernels=18,
                num_seedlets=3,
                supported_length_p=15.0,
                kind="line",
            ),
        ]
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ridges, _, st = run_stage1_epipolar_triangulate(bundle, device=device)
        self.assertEqual(st["active_subchains_kept"], 1)
        self.assertEqual(st["unknown_subchains_rescued"], 1)
        self.assertEqual(len(ridges), 2)

    def test_stroke_calibration_spec_controls_gaussian_sampling(self) -> None:
        cal = StrokeCalibrationSpec(
            spacing_px=0.30, sigma_perp_px=0.34, sigma_para_px=0.68, single_stroke_opacity=0.19, is_3d_kernel_calibrated=True
        )
        c0 = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="LINE_3D",
            control_points=np.array([[0.0, 0.0, 0.0], [0.03, 0.0, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=0.003,
        )
        net = CurveNetwork3D(scene_name="cal_test", curves={0: c0}, stroke_calibration=cal)
        gs = net.to_line_gaussians(color_mode="ink", use_ribbon_surflets=False)
        self.assertGreaterEqual(len(gs["means"]), 30)
        self.assertAlmostEqual(float(gs["opacity"][0]), 0.19, places=5)

    def test_decouple_static_vs_horizon_identifies_grazing_only_horizon_curve(self) -> None:
        # Static curve supported in all 6 front-facing views vs. fake baked horizon curve only supported in grazing views!
        static_pts = np.linspace(np.array([-0.20, 0.0, 0.0]), np.array([0.20, 0.0, 0.0]), 40)
        bundle = _make_synthetic_bundle([static_pts], num_views=6)
        p_med = bundle.median_pixel_scale

        def plane_z0_depth(vw: MultiModalView) -> np.ndarray:
            uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
            dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
            dw_z = dc @ vw.c2w[:3, :3].T[:, 2]
            z_cam = np.where(np.abs(dw_z) > 1e-4, -vw.cam_center[2] / dw_z, 0.0)
            return np.clip(z_cam, 0.0, 20.0).astype(np.float32)

        for vw_f in bundle.train_views:
            vw_f.depth = plane_z0_depth(vw_f)
            vw_f.depth_jump = np.zeros((vw_f.height, vw_f.width), dtype=np.float32)

        # Add 2 grazing side views that observe a "baked horizon" line at y = 0.28, while all 6 top views see blank smooth interior!
        hor_pts = np.linspace(np.array([-0.20, 0.28, 0.0]), np.array([0.20, 0.28, 0.0]), 40)
        for g_idx in range(2):
            vw_g = bundle.train_views[g_idx]
            # Construct a grazing camera looking nearly parallel to z=0 (surface normal [0,0,1] -> n.v ~ 0.15)
            cam_c = np.array([0.0, 1.8 * (1 if g_idx == 0 else -1), 0.25], dtype=np.float64)
            fwd = np.array([0.0, 0.28, 0.0]) - cam_c
            fwd /= np.linalg.norm(fwd)
            right = np.array([1.0, 0.0, 0.0])
            down = np.cross(fwd, right)
            R = np.vstack([right, down, fwd])
            t = -R @ cam_c
            w2c = np.eye(4)
            w2c[:3, :3] = R
            w2c[:3, 3] = t
            c2w = np.linalg.inv(w2c)
            edge_mask = np.zeros((vw_g.height, vw_g.width), dtype=bool)
            tang2d = np.zeros((vw_g.height, vw_g.width, 2), dtype=np.float32)
            Xc = hor_pts @ R.T + t[None, :]
            us = np.clip(np.round(vw_g.fx * (Xc[:, 0] / Xc[:, 2]) + vw_g.cx).astype(int), 0, vw_g.width - 1)
            vs = np.clip(np.round(vw_g.fy * (Xc[:, 1] / Xc[:, 2]) + vw_g.cy).astype(int), 0, vw_g.height - 1)
            edge_mask[vs, us] = True
            tang2d[:, :] = [1.0, 0.0]
            dt, _ = distance_transform_edt(~edge_mask, return_indices=True)
            gv = MultiModalView(
                view_name=f"graze_{g_idx}",
                split="train",
                width=vw_g.width,
                height=vw_g.height,
                fx=vw_g.fx,
                fy=vw_g.fy,
                cx=vw_g.cx,
                cy=vw_g.cy,
                w2c=w2c,
                c2w=c2w,
                cam_center=cam_c,
                alpha=np.ones((vw_g.height, vw_g.width), dtype=np.float32),
                outside_hull_dt=np.zeros((vw_g.height, vw_g.width), dtype=np.float32),
                edge_strength=edge_mask.astype(np.float32),
                edge_mask=edge_mask,
                edge_dt=dt.astype(np.float32),
                edge_tangent_2d=tang2d,
                skeleton=edge_mask,
                rgb=np.ones((vw_g.height, vw_g.width, 3), dtype=np.float32),
            )
            gv.depth = plane_z0_depth(gv)
            gv.depth_jump = np.zeros((vw_g.height, vw_g.width), dtype=np.float32)
            bundle.train_views.append(gv)

        c_stat = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.20, 0.0, 0.0], [0.20, 0.0, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(edge_class="SURFACE_STRIPE", control_normals=np.array([[0, 0, 1.0], [0, 0, 1.0]]), dihedral_deg=0.0),
        )
        c_hor = ParametricCurvePrimitive(
            curve_id=1,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.20, 0.28, 0.0], [0.20, 0.28, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(edge_class="SILHOUETTE_CONTOUR", control_normals=np.array([[0, 0, 1.0], [0, 0, 1.0]]), dihedral_deg=0.0),
        )
        net = CurveNetwork3D(scene_name="decouple_test", curves={0: c_stat, 1: c_hor})
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        evaluator = GPUViewFieldEvaluator(bundle.train_views, device=device)
        st = decouple_static_vs_horizon_curves(net, bundle, evaluator, device=device)
        self.assertEqual(st["static_feature_curves"], 1)
        self.assertEqual(st["decoupled_horizon_curves"], 1)
        self.assertEqual(net.curves[0].ribbon.view_mode, "STATIC_FEATURE")
        self.assertEqual(net.curves[1].ribbon.view_mode, "HORIZON_CONTOUR")
        gs = net.to_line_gaussians(color_mode="ink", use_ribbon_surflets=True)
        self.assertTrue(np.any(gs["is_horizon"]))
        self.assertTrue(np.any(~gs["is_horizon"]))

    def test_radegs_backend_is_native_and_cov3d_differentiable(self) -> None:
        self.assertTrue(IS_NATIVE_RADEGS)
        if not torch.cuda.is_available():
            return
        dev = torch.device("cuda:0")
        w, h = 64, 64
        fx = fy = 70.0
        cx = cy = 31.5
        P = np.zeros((4, 4), dtype=np.float32)
        near, far = 0.01, 50.0
        P[0, 0], P[1, 1] = 2.0 * fx / w, 2.0 * fy / h
        P[2, 2], P[2, 3], P[3, 2] = far / (far - near), -far * near / (far - near), 1.0
        s_r = GaussianRasterizationSettings(
            image_height=h,
            image_width=w,
            tanfovx=w / (2.0 * fx),
            tanfovy=h / (2.0 * fy),
            bg=torch.zeros(3, device=dev),
            scale_modifier=1.0,
            viewmatrix=torch.eye(4, device=dev),
            projmatrix=torch.tensor(P.T, device=dev).contiguous(),
            sh_degree=0,
            campos=torch.zeros(3, device=dev),
            prefiltered=False,
            debug=False,
        )
        m_t = torch.tensor([[0.0, 0.0, 2.0]], device=dev, requires_grad=True)
        cov_t = torch.tensor([[1e-3, 0.0, 0.0, 1e-3, 0.0, 1e-5]], device=dev, requires_grad=True)
        out = GaussianRasterizer(s_r)(
            means3D=m_t,
            means2D=torch.zeros_like(m_t, requires_grad=True),
            opacities=torch.tensor([[0.95]], device=dev),
            colors_precomp=torch.tensor([[1.0, 1.0, 1.0]], device=dev),
            cov3D_precomp=cov_t,
        )
        self.assertEqual(len(out), 7)
        self.assertAlmostEqual(float(out[3][0, 32, 32].item()), 2.0, delta=0.05)
        unit_nz = float((out[5][2, 32, 32] / out[4][0, 32, 32]).item())
        self.assertLess(unit_nz, -0.98)
        out[0].sum().backward()
        self.assertIsNotNone(m_t.grad)

    def test_cole_line_taxonomy_and_artist_presets_filter_cleanly(self) -> None:
        from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories, resolve_artist_filter

        static_pts = np.linspace(np.array([-0.20, 0.0, 0.0]), np.array([0.20, 0.0, 0.0]), 30)
        bundle = _make_synthetic_bundle([static_pts], num_views=6)
        p_med = bundle.median_pixel_scale
        for vw in bundle.train_views:
            uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
            dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
            dw_z = dc @ vw.c2w[:3, :3].T[:, 2]
            vw.depth = np.clip(np.where(np.abs(dw_z) > 1e-4, -vw.cam_center[2] / dw_z, 0.0), 0.0, 20.0).astype(np.float32)
            vw.depth_jump = np.zeros((vw.height, vw.width), dtype=np.float32)
            # Paint upper half dark, lower half white so y=0 is a view-stationary albedo boundary!
            vw.rgb[: vw.height // 2, :, :] = 0.15
            vw.rgb[vw.height // 2 :, :, :] = 0.95

        c_sil = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.20, 0.0, 0.0], [0.20, 0.0, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=48.0,
            ),
        )
        c_albedo = ParametricCurvePrimitive(
            curve_id=1,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.18, 0.0, 0.0], [0.18, 0.0, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=2.0,
                albedo_contrast=0.45,
            ),
        )
        c_shade = ParametricCurvePrimitive(
            curve_id=2,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.15, 0.25, 0.0], [0.15, 0.25, 0.0]]),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
                dihedral_deg=1.5,
                albedo_contrast=0.01,
            ),
        )
        net = CurveNetwork3D(scene_name="cole_test", curves={0: c_sil, 1: c_albedo, 2: c_shade})
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ev = GPUViewFieldEvaluator(bundle.train_views, device=device)
        st = classify_cole_line_categories(net, bundle, ev, device=device)
        self.assertEqual(st["total_curves"], 3)
        self.assertEqual(net.curves[0].ribbon.cole_category, "SHARP_CREASE")
        self.assertEqual(net.curves[1].ribbon.cole_category, "MATERIAL_ALBEDO_EDGE")
        self.assertEqual(net.curves[2].ribbon.cole_category, "SHADING_DETAIL_LINE")

        cats_l2, _ = resolve_artist_filter(preset="L2_structural_crease")
        gs_l2 = net.to_line_gaussians(color_mode="cole_category", allowed_cole_categories=cats_l2)
        self.assertTrue(np.all(gs_l2["primitive_id"] == 0))
        cats_l4, _ = resolve_artist_filter(preset="L4_clean_illustration")
        gs_l4 = net.to_line_gaussians(color_mode="ink", allowed_cole_categories=cats_l4)
        self.assertEqual(set(np.unique(gs_l4["primitive_id"]).tolist()), {0, 1})

    def test_progressive_level_consolidation_merges_l1_arc_and_l2_collinear_creases(self) -> None:
        from vec_spline3d_universal.progressive_level_consolidator import consolidate_network_by_cole_levels

        # Construct 4 broken L1 EXTERIOR_SILHOUETTE chord fragments along a semicircular arc + 3 broken L2 SHARP_CREASE line segments!
        rad = 0.22
        thetas = np.linspace(0.0, math.pi * 0.85, 60)
        arc_gt = np.stack([rad * np.cos(thetas), rad * np.sin(thetas), np.zeros_like(thetas)], axis=1)
        line_gt = np.linspace(np.array([-0.22, -0.15, 0.0]), np.array([0.22, -0.15, 0.0]), 50)
        bundle = _make_synthetic_bundle([arc_gt, line_gt], num_views=6)
        p_med = bundle.median_pixel_scale
        for vw in bundle.train_views:
            uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
            dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
            dw_z = dc @ vw.c2w[:3, :3].T[:, 2]
            vw.depth = np.clip(np.where(np.abs(dw_z) > 1e-4, -vw.cam_center[2] / dw_z, 0.0), 0.0, 20.0).astype(np.float32)
            vw.depth_jump = np.zeros((vw.height, vw.width), dtype=np.float32)

        curves: dict[int, ParametricCurvePrimitive] = {}
        cid = 0
        # 4 broken L1 silhouette fragments with small ~2p gaps along the circle
        arc_spans = [(0.0, 0.19), (0.22, 0.41), (0.44, 0.63), (0.66, 0.85)]
        for a0, a1 in arc_spans:
            th0, th1 = a0 * math.pi, a1 * math.pi
            thm = 0.5 * (th0 + th1)
            cp = np.array(
                [[rad * math.cos(th0), rad * math.sin(th0), 0.0],
                 [rad * math.cos(thm), rad * math.sin(thm), 0.0],
                 [rad * math.cos(th1), rad * math.sin(th1), 0.0]],
                dtype=np.float64,
            )
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="ARC_3D",
                control_points=cp,
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_med,
                ribbon=RibbonGeometry(
                    edge_class="SILHOUETTE_CONTOUR",
                    control_normals=np.tile([[0.0, 0.0, 1.0]], (3, 1)),
                    cole_category="EXTERIOR_SILHOUETTE",
                    cole_salience=0.95,
                ),
            )
            cid += 1

        # Add a parallel duplicate hairy L1 twin (+1.6p radially) AND a shingled overlapping L2 crease segment!
        th0_d, thm_d, th1_d = 0.03 * math.pi, 0.19 * math.pi, 0.35 * math.pi
        rad_dup = rad + 1.6 * p_med
        curves[cid] = ParametricCurvePrimitive(
            curve_id=cid,
            primitive_type="ARC_3D",
            control_points=np.array(
                [[rad_dup * math.cos(th0_d), rad_dup * math.sin(th0_d), 0.0],
                 [rad_dup * math.cos(thm_d), rad_dup * math.sin(thm_d), 0.0],
                 [rad_dup * math.cos(th1_d), rad_dup * math.sin(th1_d), 0.0]],
                dtype=np.float64,
            ),
            knots=clamped_uniform_knots(3, 2),
            degree=2,
            pixel_scale=p_med,
            ribbon=RibbonGeometry(
                edge_class="SILHOUETTE_CONTOUR",
                control_normals=np.tile([[0.0, 0.0, 1.0]], (3, 1)),
                cole_category="EXTERIOR_SILHOUETTE",
                cole_salience=0.90,
            ),
        )
        cid += 1

        # 3 broken + shingled overlapping collinear L2 sharp-crease segments (including partial overlap & ~2.5p gap)
        line_spans = [(-0.22, -0.06), (-0.11, 0.07), (0.09, 0.22)]
        for idx_ls, (x0, x1) in enumerate(line_spans):
            y_off = -0.15 + (0.9 * p_med if idx_ls == 1 else 0.0)
            curves[cid] = ParametricCurvePrimitive(
                curve_id=cid,
                primitive_type="LINE_3D",
                control_points=np.array([[x0, y_off, 0.0], [x1, y_off, 0.0]], dtype=np.float64),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_med,
                ribbon=RibbonGeometry(
                    edge_class="DIHEDRAL_CREASE",
                    control_normals=np.tile([[0.0, 0.0, 1.0]], (2, 1)),
                    dihedral_deg=60.0,
                    cole_category="SHARP_CREASE",
                    cole_salience=0.78,
                ),
            )
            cid += 1

        net_in = CurveNetwork3D(scene_name="prog_test", curves=curves)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ev = GPUViewFieldEvaluator(bundle.train_views, device=device)
        net_out, st = consolidate_network_by_cole_levels(net_in, bundle, ev)

        self.assertEqual(st["levels"]["L1_silhouettes"]["before_curves"], 5)
        self.assertEqual(st["levels"]["L1_silhouettes"]["after_curves"], 1)
        self.assertGreaterEqual(st["levels"]["L1_silhouettes"]["absorbed_parallel_duplicates"], 1)
        self.assertEqual(st["levels"]["L2_sharp_creases"]["before_curves"], 3)
        self.assertEqual(st["levels"]["L2_sharp_creases"]["after_curves"], 1)
        self.assertEqual(len(net_out.curves), 2)
        ptypes = sorted(c.primitive_type for c in net_out.curves.values())
        self.assertEqual(ptypes, ["ARC_3D", "LINE_3D"])

        # Regression check: 8-pixel silhouette skeleton chain (< 9-px 1D dilation kernel) in dynamic horizon extractor
        from scipy.spatial import cKDTree
        from vec_spline3d_universal.horizon_decoupling import SurfaceCoupledHorizonRenderer
        from vec_spline3d_universal.radegs_backend import RaDeGeometryBuffer

        vw0 = bundle.train_views[0]
        alpha_short = np.ones((vw0.height, vw0.width), dtype=np.float32)
        depth_short = np.full((vw0.height, vw0.width), 2.35, dtype=np.float32)
        dj_short = np.zeros((vw0.height, vw0.width), dtype=np.float32)
        dj_short[30:38, 40] = 0.09  # exact 8-px skeleton chain (< 9-px 1D dilation kernel!)
        geom_short = RaDeGeometryBuffer(
            depth=depth_short,
            front_skin_depth=depth_short,
            middepth=depth_short,
            expected_depth=depth_short,
            alpha=alpha_short,
            normal_cam=np.zeros((vw0.height, vw0.width, 3), dtype=np.float32),
            normal_world=np.zeros((vw0.height, vw0.width, 3), dtype=np.float32),
            distortion=np.zeros((vw0.height, vw0.width), dtype=np.float32),
            depth_jump=dj_short,
        )
        renderer_h = SurfaceCoupledHorizonRenderer.__new__(SurfaceCoupledHorizonRenderer)
        renderer_h.net = net_out
        renderer_h.p_med = p_med
        renderer_h.cal = StrokeCalibrationSpec()
        dirs_s = np.array([[(40.0 - vw0.cx) / vw0.fx, (r_y - vw0.cy) / vw0.fy, 1.0] for r_y in range(30, 38)])
        pts_s = vw0.cam_center[None, :] + 2.35 * (dirs_s @ vw0.c2w[:3, :3].T)
        graz_n = np.cross(vw0.cam_center - pts_s[0], np.array([0.0, 1.0, 0.0]))
        graz_n /= max(float(np.linalg.norm(graz_n)), 1e-9)
        renderer_h.net_tree = cKDTree(pts_s)
        renderer_h.surfel_tree = cKDTree(pts_s)
        renderer_h.surfel_normals = np.tile(graz_n[None, :], (len(pts_s), 1))
        cov_zero = np.zeros((vw0.height, vw0.width), dtype=bool)
        dyn_gs, dyn_cs = renderer_h.extract_dynamic_horizon_gaussians(vw0, geom_short, cov_zero)
        self.assertEqual(len(dyn_cs), 1)
        self.assertEqual(dyn_cs[0].primitive_type, "LINE_3D")
        self.assertGreater(len(dyn_gs["means"]), 0)

        # Parallel static-halo suppression check: parallel static line 4 px away suppresses duplicate dynamic halo!
        cov_parallel = np.zeros((vw0.height, vw0.width), dtype=bool)
        cov_parallel[28:40, 36] = True  # vertical static contour 4 px left of x=40!
        _, dyn_cs_sup = renderer_h.extract_dynamic_horizon_gaussians(vw0, geom_short, cov_parallel)
        self.assertEqual(len(dyn_cs_sup), 0)

    def test_planb_direct_radegs_builder_recovers_parametric_curves_without_v05(self) -> None:
        from vec_spline3d_universal.direct_radegs_builder import (
            build_planb_direct_parametric_network,
            select_coverage_aware_build_views,
        )

        # 1) Verify coverage-aware view selector strictly excludes holdouts and spans sphere
        cams_mock: dict[str, dict[str, Any]] = {}
        for idx in range(16):
            ang = 2.0 * math.pi * idx / 16.0
            c_pos = np.array([2.0 * math.cos(ang), 2.0 * math.sin(ang), 0.5], dtype=np.float64)
            fwd = -c_pos / np.linalg.norm(c_pos)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.vstack([right, down, fwd])
            w2c = np.eye(4)
            w2c[:3, :3] = R
            w2c[:3, 3] = -R @ c_pos
            cams_mock[f"v_{idx:02d}"] = {"view": f"v_{idx:02d}", "extrinsic": w2c}

        holdouts = {"v_00", "v_08"}
        picked = select_coverage_aware_build_views(cams_mock, holdouts, num_views=8)
        self.assertEqual(len(picked), 8)
        self.assertTrue(holdouts.isdisjoint(set(picked)))

        # 2) Verify end-to-end zero-v05 direct multi-view lifting + Stage 2-4 + Parametric Consolidation
        line_a = np.linspace(np.array([-0.22, 0.12, 0.0]), np.array([0.22, 0.12, 0.0]), 55)
        thetas = np.linspace(0.05 * math.pi, 0.90 * math.pi, 60)
        arc_b = np.stack([0.20 * np.cos(thetas), -0.05 - 0.20 * np.sin(thetas), np.zeros_like(thetas)], axis=1)
        bundle = _make_synthetic_bundle([line_a, arc_b], num_views=8)
        bundle.parents = []
        bundle.pregrouped_carriers = None
        for vw in bundle.train_views:
            uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
            dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
            dw_z = dc @ vw.c2w[:3, :3].T[:, 2]
            d_plane = np.clip(np.where(np.abs(dw_z) > 1e-4, -vw.cam_center[2] / dw_z, 0.0), 0.0, 20.0).astype(np.float32)
            vw.depth = d_plane
            vw.front_depth = d_plane
            vw.depth_jump = np.zeros((vw.height, vw.width), dtype=np.float32)
            vw.rgb = np.ones((vw.height, vw.width, 3), dtype=np.float32)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        net_full, net_param, diag = build_planb_direct_parametric_network(bundle, device=device, wave_sizes=(4, 4))
        self.assertGreaterEqual(diag["direct_stage1_radegs_lifting"]["output_consolidated_ridges"], 2)
        self.assertGreaterEqual(len(net_full.curves), 2)
        self.assertGreaterEqual(len(net_param.curves), 2)
        self.assertLessEqual(len(net_param.curves), 6)

    def test_planb_v2_clean_and_hybrid_ab_suppress_glints_and_recover_blindspots(self) -> None:
        from scipy.ndimage import distance_transform_edt
        from vec_spline3d_universal.direct_radegs_builder import (
            build_hybrid_ab_parametric_network,
            reconstruct_direct_radegs_ridges,
        )
        from vec_spline3d_universal.multimodal_data import _compute_edge_dt_and_tangent

        line_trunk = np.linspace(np.array([-0.20, 0.14, 0.0]), np.array([0.20, 0.14, 0.0]), 50)
        line_blind = np.linspace(np.array([-0.20, -0.14, 0.0]), np.array([0.20, -0.14, 0.0]), 50)
        bundle = _make_synthetic_bundle([line_trunk, line_blind], num_views=10)
        bundle.parents = []
        bundle.pregrouped_carriers = None
        p_med = bundle.median_pixel_scale

        # Populate opaque z=0 plane depth on all 10 views, and inject a 2-view specular glint on views 0 & 1 only!
        glint_3d = np.linspace(np.array([-0.15, 0.0, 0.0]), np.array([0.15, 0.0, 0.0]), 40)
        for v_i, vw in enumerate(bundle.train_views):
            uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
            dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
            dw_z = dc @ vw.c2w[:3, :3].T[:, 2]
            d_plane = np.clip(np.where(np.abs(dw_z) > 1e-4, -vw.cam_center[2] / dw_z, 0.0), 0.0, 20.0).astype(np.float32)
            vw.depth = d_plane
            vw.front_depth = d_plane
            vw.depth_jump = np.zeros((vw.height, vw.width), dtype=np.float32)
            vw.alpha = np.ones((vw.height, vw.width), dtype=np.float32)
            vw.outside_hull_dt = distance_transform_edt(vw.alpha < 0.05).astype(np.float32)
            vw.rgb = np.ones((vw.height, vw.width, 3), dtype=np.float32)

            if v_i < 2:
                Xc = glint_3d @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
                ug = np.clip(np.rint(vw.fx * (Xc[:, 0] / Xc[:, 2]) + vw.cx).astype(np.int32), 0, vw.width - 1)
                vg = np.clip(np.rint(vw.fy * (Xc[:, 1] / Xc[:, 2]) + vw.cy).astype(np.int32), 0, vw.height - 1)
                vw.skeleton[vg, ug] = True
                vw.edge_mask[vg, ug] = True
                vw.edge_strength[vg, ug] = 0.45
                vw.edge_dt, vw.edge_tangent_2d = _compute_edge_dt_and_tangent(vw.edge_strength, vw.edge_mask)

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # 1) PlanB v2 Clean rejects the 2/10-view smooth-surface glint while keeping both 10/10 real lines
        ridges_clean, _, _ = reconstruct_direct_radegs_ridges(
            bundle, device=device, wave_sizes=(5, 5), clean_surface_filter=True
        )
        self.assertGreaterEqual(len(ridges_clean), 2)
        for r in ridges_clean:
            med_y = abs(float(np.median(r.points_3d[:, 1])))
            self.assertGreater(med_y, 0.06, "2-view smooth-surface specular glint should be suppressed!")

        # 2) Hybrid A+B prunes floating 8-view ghost (z=+0.65 in front of z=0 plane), keeps trunk, and recovers blind spot
        c_trunk = ParametricCurvePrimitive(
            curve_id=0,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.20, 0.14, 0.0], [0.20, 0.14, 0.0]], dtype=np.float64),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
        )
        c_ghost = ParametricCurvePrimitive(
            curve_id=1,
            primitive_type="LINE_3D",
            control_points=np.array([[-0.16, 0.05, 0.65], [0.16, 0.05, 0.65]], dtype=np.float64),
            knots=clamped_uniform_knots(2, 1),
            degree=1,
            pixel_scale=p_med,
        )
        trunk_net = CurveNetwork3D(scene_name="hybrid_test", curves={0: c_trunk, 1: c_ghost})
        net_hyb_full, net_hyb_param, hyb_diag = build_hybrid_ab_parametric_network(trunk_net, bundle, device=device)

        self.assertEqual(hyb_diag["pruned_ghost_trunk_curves"], 1)
        self.assertEqual(hyb_diag["kept_trunk_curves"], 1)
        self.assertGreaterEqual(hyb_diag["added_blindspot_curves"], 1)
        self.assertEqual(len(net_hyb_param.curves), 2)

    def test_canonical_shape_optimizer_reconstructs_coaxial_rings_and_3d_window_rectangles(self) -> None:
        from scipy.ndimage import distance_transform_edt
        from vec_spline3d_universal.canonical_shape_optimizer import optimize_canonical_standard_shapes

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # --- Part A: Coplanar 3D Orthogonal Window Rectangle + Interior Vertical Muntin ---
        rect_bot = np.linspace(np.array([-0.14, -0.10, 0.0]), np.array([0.14, -0.10, 0.0]), 40)
        rect_top = np.linspace(np.array([-0.14, 0.10, 0.0]), np.array([0.14, 0.10, 0.0]), 40)
        rect_left = np.linspace(np.array([-0.14, -0.10, 0.0]), np.array([-0.14, 0.10, 0.0]), 35)
        rect_right = np.linspace(np.array([0.14, -0.10, 0.0]), np.array([0.14, 0.10, 0.0]), 35)
        muntin_v = np.linspace(np.array([0.0, -0.10, 0.0]), np.array([0.0, 0.10, 0.0]), 35)
        # Add extra planar wall rails so orthogonal-pair RANSAC sees >= 16 coplanar segments
        extra_gt = [rect_bot, rect_top, rect_left, rect_right, muntin_v]
        for k_e in range(6):
            yv = -0.22 + 0.08 * k_e
            extra_gt.append(np.linspace(np.array([-0.24, yv, 0.0]), np.array([-0.17, yv, 0.0]), 16))
            extra_gt.append(np.linspace(np.array([0.17, yv, 0.0]), np.array([0.24, yv, 0.0]), 16))

        b_rect = _make_synthetic_bundle(extra_gt, num_views=8)
        p_r = b_rect.median_pixel_scale
        for vw in b_rect.train_views:
            uu, vv = np.meshgrid(np.arange(vw.width, dtype=np.float64), np.arange(vw.height, dtype=np.float64))
            dc = np.stack([(uu - vw.cx) / vw.fx, (vv - vw.cy) / vw.fy, np.ones_like(uu)], axis=-1)
            dw_z = dc @ vw.c2w[:3, :3].T[:, 2]
            d_pl = np.clip(np.where(np.abs(dw_z) > 1e-4, -vw.cam_center[2] / dw_z, 0.0), 0.0, 20.0).astype(np.float32)
            vw.depth = d_pl
            vw.front_depth = d_pl
            vw.depth_jump = np.zeros((vw.height, vw.width), dtype=np.float32)
            vw.alpha = np.ones((vw.height, vw.width), dtype=np.float32)
            vw.outside_hull_dt = distance_transform_edt(vw.alpha < 0.05).astype(np.float32)

        # Input network has only 3 slightly skewed window sides (top lintel missing!) + partial interior muntin + wall context
        curves_r: dict[int, ParametricCurvePrimitive] = {}
        cid_r = 0
        skew_segs = [
            (np.array([-0.141, -0.098, 0.0]), np.array([-0.138, 0.099, 0.0])),   # left jamb
            (np.array([0.139, -0.101, 0.0]), np.array([0.142, 0.098, 0.0])),    # right jamb
            (np.array([-0.139, -0.101, 0.0]), np.array([0.138, -0.099, 0.0])),  # bottom sill (top missing!)
            (np.array([0.002, -0.06, 0.0]), np.array([-0.001, 0.07, 0.0])),     # partial interior muntin
        ]
        for k_e in range(8):
            yv = -0.22 + 0.06 * k_e
            skew_segs.append((np.array([-0.24, yv, 0.0]), np.array([-0.18, yv, 0.0])))
            skew_segs.append((np.array([0.18, yv, 0.0]), np.array([0.24, yv, 0.0])))
        for pa, pb in skew_segs:
            curves_r[cid_r] = ParametricCurvePrimitive(
                curve_id=cid_r,
                primitive_type="LINE_3D",
                control_points=np.vstack([pa, pb]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_r,
                ribbon=RibbonGeometry(
                    edge_class="DIHEDRAL_CREASE",
                    control_normals=np.tile([[0.0, 0.0, 1.0]], (2, 1)),
                    cole_category="SHARP_CREASE",
                ),
            )
            cid_r += 1

        net_r_in = CurveNetwork3D(scene_name="rect_test", curves=curves_r)
        ev_r = GPUViewFieldEvaluator(b_rect.train_views, device=device)
        net_r_out, st_r = optimize_canonical_standard_shapes(net_r_in, b_rect, ev_r)
        self.assertGreaterEqual(st_r["planar_rectangles_and_grids"]["rectangles_reconstructed"], 1)
        self.assertGreaterEqual(st_r["planar_rectangles_and_grids"]["muntins_reconstructed"], 1)
        rect_edges = [c for c in net_r_out.curves.values() if c.role == "CANONICAL_RECTANGLE_EDGE"]
        muntin_edges = [c for c in net_r_out.curves.values() if c.role == "CANONICAL_WINDOW_MUNTIN"]
        self.assertGreaterEqual(len(rect_edges), 4)
        self.assertGreaterEqual(len(muntin_edges), 1)

        # Verify exact 90-degree orthogonality between reconstructed rectangle edges and muntins
        m_dir = muntin_edges[0].control_points[-1] - muntin_edges[0].control_points[0]
        m_dir /= np.linalg.norm(m_dir)
        dots = [
            abs(float(np.dot(m_dir, (ce.control_points[-1] - ce.control_points[0]) / np.linalg.norm(ce.control_points[-1] - ce.control_points[0]))))
            for ce in rect_edges
        ]
        self.assertTrue(all(d < 1e-6 or abs(d - 1.0) < 1e-6 for d in dots))

        # --- Part B: Coaxial Surface-of-Revolution Ring Stack Reconstruction ---
        th_full = np.linspace(0.0, 2.0 * math.pi, 80, endpoint=False)
        rad_cyl = 0.14
        ring_top = np.stack([rad_cyl * np.cos(th_full), rad_cyl * np.sin(th_full), np.full_like(th_full, 0.10)], axis=1)
        ring_mid = np.stack([rad_cyl * np.cos(th_full), rad_cyl * np.sin(th_full), np.zeros_like(th_full)], axis=1)
        ring_bot = np.stack([rad_cyl * np.cos(th_full), rad_cyl * np.sin(th_full), np.full_like(th_full, -0.10)], axis=1)
        b_rev = _make_synthetic_bundle([ring_top, ring_mid, ring_bot], num_views=8)
        p_v = b_rev.median_pixel_scale
        # Leave depth=None on synthetic views so fallback axial interpolation runs cleanly
        for vw in b_rev.train_views:
            vw.depth = None
            vw.alpha = np.ones((vw.height, vw.width), dtype=np.float32)
            vw.outside_hull_dt = np.zeros((vw.height, vw.width), dtype=np.float32)

        def _arc_at(z_h: float, a0: float, a1: float, cid_v: int) -> ParametricCurvePrimitive:
            am = 0.5 * (a0 + a1)
            cp = np.array(
                [
                    [rad_cyl * math.cos(a0), rad_cyl * math.sin(a0), z_h],
                    [rad_cyl * math.cos(am), rad_cyl * math.sin(am), z_h],
                    [rad_cyl * math.cos(a1), rad_cyl * math.sin(a1), z_h],
                ]
            )
            return ParametricCurvePrimitive(
                curve_id=cid_v,
                primitive_type="ARC_3D",
                control_points=cp,
                knots=clamped_uniform_knots(3, 2),
                degree=2,
                pixel_scale=p_v,
                ribbon=RibbonGeometry(
                    edge_class="SURFACE_STRIPE",
                    control_normals=np.tile([[1.0, 0.0, 0.0]], (3, 1)),
                    cole_category="RIDGE_VALLEY_SUGGESTIVE",
                ),
            )

        curves_v: dict[int, ParametricCurvePrimitive] = {
            0: _arc_at(0.10, 0.0, 1.35 * math.pi, 0),
            1: _arc_at(-0.10, 0.2 * math.pi, 1.65 * math.pi, 1),
        }
        # Add 4 broken short azimuthal chord squiggles near middle groove z=0.0
        for idx_sq, a_st in enumerate([0.1, 0.9, 1.8, 2.7]):
            p_s0 = np.array([rad_cyl * math.cos(a_st), rad_cyl * math.sin(a_st), 0.002])
            p_s1 = np.array([rad_cyl * math.cos(a_st + 0.45), rad_cyl * math.sin(a_st + 0.45), -0.002])
            curves_v[2 + idx_sq] = ParametricCurvePrimitive(
                curve_id=2 + idx_sq,
                primitive_type="LINE_3D",
                control_points=np.vstack([p_s0, p_s1]),
                knots=clamped_uniform_knots(2, 1),
                degree=1,
                pixel_scale=p_v,
                ribbon=RibbonGeometry(
                    edge_class="SURFACE_STRIPE",
                    control_normals=np.tile([[1.0, 0.0, 0.0]], (2, 1)),
                    cole_category="RIDGE_VALLEY_SUGGESTIVE",
                ),
            )

        net_v_in = CurveNetwork3D(scene_name="rev_test", curves=curves_v)
        ev_v = GPUViewFieldEvaluator(b_rev.train_views, device=device)
        net_v_out, st_v = optimize_canonical_standard_shapes(net_v_in, b_rev, ev_v)
        self.assertEqual(st_v["coaxial_and_circles"]["revolution_families"], 1)
        self.assertGreaterEqual(st_v["coaxial_and_circles"]["coaxial_rings_built"], 3)
        self.assertGreaterEqual(st_v["coaxial_and_circles"]["retired_azimuthal_fragments"], 4)
        self.assertTrue(all(c.primitive_type == "ARC_3D" for c in net_v_out.curves.values()))


if __name__ == "__main__":
    unittest.main()
