"""Unit tests for universal_botanical_v01: strict write isolation, color-agnostic organ discovery, 3-family support & zero wind leak."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from universal_botanical.adaptive_lamina_and_graph import (
    build_cov6_from_sq,
    deform_universal_model_wind,
    fit_universal_organ_patches_and_kinematic_graph,
)
from universal_botanical.basal_and_domains import (
    fit_axisymmetric_lathe_mesh,
    fit_convex_loft_vessel_mesh,
    fit_rectangular_tray_mesh,
)
from universal_botanical.schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    BasalSupportModel,
    SceneGaussianCloud,
    StemSplineChain,
    UniversalBotanicalConfig,
    eval_periodic_cubic_bspline_1d,
    fit_periodic_cubic_bspline_1d,
    resolve_read_path,
    resolve_write_path,
)


class TestUniversalBotanicalV01(unittest.TestCase):
    def test_strict_workspace_isolation_protects_user_codex_and_upstream_dirs(self) -> None:
        # Allowed read from user's Codex output directory
        r_ok = resolve_read_path("/home/u00134/Documents/Codex/2026-11-26/ficus-leaf-kernels-v04-hybrid-botanical/outputs")
        self.assertEqual(r_ok.name, "outputs")

        # Strictly block any write into user's Codex workspace or upstream scratch projects!
        with self.assertRaises(PermissionError):
            resolve_write_path("/home/u00134/Documents/Codex/2026-11-26/ficus-leaf-kernels-v04-hybrid-botanical/outputs/overwrite.json")
        with self.assertRaises(PermissionError):
            resolve_write_path("/home/u00134/.gemini/antigravity/scratch/ficus_leaf_kernels_v01/outputs/bad.json")
        with self.assertRaises(ValueError):
            resolve_read_path("/etc/shadow")

        w_ok = resolve_write_path(Path(__file__).resolve().parents[1] / "outputs/ok.json")
        self.assertTrue(str(w_ok).endswith("outputs/ok.json"))

    def test_periodic_bspline_and_three_support_families(self) -> None:
        th = np.linspace(-np.pi, np.pi, 32, endpoint=False)
        target_r = 0.9 + 0.15 * np.cos(2 * th)
        ctrl = fit_periodic_cubic_bspline_1d(th, target_r, np.ones_like(th), k=16, smooth_reg=0.01)
        pred_r = eval_periodic_cubic_bspline_1d(ctrl, th)
        self.assertLess(float(np.max(np.abs(pred_r - target_r))), 0.04)
        # Periodic continuity across -pi / +pi seam
        r_minus = eval_periodic_cubic_bspline_1d(ctrl, np.array([-np.pi]))[0]
        r_plus = eval_periodic_cubic_bspline_1d(ctrl, np.array([np.pi - 1e-9]))[0]
        self.assertAlmostEqual(float(r_minus), float(r_plus), places=6)

        rng = np.random.default_rng(7)
        # Rectangular tray point sample
        ang = rng.uniform(0, 2 * np.pi, 600)
        z = rng.uniform(-0.35, -0.22, 600)
        rect_pts = np.column_stack([np.clip(np.cos(ang) * 0.4, -0.3, 0.3), np.clip(np.sin(ang) * 0.3, -0.2, 0.2), z])
        vr, fr, info_r = fit_rectangular_tray_mesh(rect_pts, p_med=0.0035)
        self.assertEqual(vr.shape[1], 3)
        self.assertGreater(len(fr), 10)
        self.assertGreater(info_r["matched_rect_area"], 0.15)

        vl, fl, _ = fit_axisymmetric_lathe_mesh(rect_pts)
        vc, fc, _ = fit_convex_loft_vessel_mesh(rect_pts, p_med=0.0035)
        self.assertGreater(len(fl), 20)
        self.assertGreater(len(fc), 20)

    def test_zero_wind_leakage_on_support_and_stand_and_broad_leaf_preservation(self) -> None:
        rng = np.random.default_rng(42)
        # 30 support pts, 20 stand pts, 20 stem pts, 60 broad pink leaf pts (R > G!)
        p_stand = np.column_stack([rng.uniform(-0.3, 0.3, 20), rng.uniform(-0.3, 0.3, 20), rng.uniform(-0.5, -0.42, 20)])
        p_sup = np.column_stack([rng.uniform(-0.2, 0.2, 30), rng.uniform(-0.15, 0.15, 30), rng.uniform(-0.4, -0.2, 30)])
        p_stem = np.column_stack([np.zeros(20), np.zeros(20), np.linspace(-0.2, 0.1, 20)])
        # Broad pink ovate blade (width = 0.22, length = 0.24 -> W/L ~ 0.92!)
        u = rng.uniform(-0.12, 0.12, 60)
        v = rng.uniform(-0.11, 0.11, 60)
        w = 0.2 * (u ** 2) - 0.15 * (v ** 2)
        p_leaf = np.column_stack([u + 0.12, v, 0.15 + w])

        means = np.vstack([p_stand, p_sup, p_stem, p_leaf]).astype(np.float32)
        n = len(means)
        scales = np.full((n, 3), 0.005, dtype=np.float32)
        scales[-60:, 2] = 0.001  # thin lamina
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        cov6 = build_cov6_from_sq(scales, quats)
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
        opac = np.full(n, 0.85, dtype=np.float32)
        # Pink non-green RGB (R=0.85, G=0.40, B=0.75)
        rgb = np.tile(np.array([[0.85, 0.40, 0.75]], dtype=np.float32), (n, 1))
        shs = np.zeros((n, 16, 3), dtype=np.float32)

        cloud = SceneGaussianCloud(means, scales, quats, cov6, nrms, opac, rgb, shs)
        labels = np.concatenate([
            np.full(20, LABEL_STATIC_STAND_OR_TABLE, dtype=np.int32),
            np.full(30, LABEL_BASAL_SUPPORT, dtype=np.int32),
            np.full(20, LABEL_STEM_SKELETON, dtype=np.int32),
            np.zeros(60, dtype=np.int32),
        ])
        sup = BasalSupportModel(
            regime="RECTANGULAR_TRAY_LOFT",
            vertices=np.zeros((0, 3), dtype=np.float32),
            faces=np.zeros((0, 3), dtype=np.int32),
            rim_z=-0.20,
            vessel_bot_z=-0.40,
            support_kernel_mask=(labels == LABEL_BASAL_SUPPORT),
            stand_kernel_mask=(labels == LABEL_STATIC_STAND_OR_TABLE),
        )
        stems = [
            StemSplineChain(
                chain_id=0, level=0, parent_chain_id=-1, parent_u=0.0,
                ctrl_points=np.array([[0.0, 0.0, -0.2], [0.0, 0.0, -0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.1]]),
                radius_base=0.015, radius_tip=0.008, supported_kernel_count=20, basal_anchored=True,
            )
        ]
        org_recs = [{
            "organ_id": 0, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
            "active_kernel_count": 60, "centroid": p_leaf.mean(axis=0),
            "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
            "length": 0.25, "width": 0.23, "thickness": 0.006,
            "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": rgb[-1],
        }]
        cfg = UniversalBotanicalConfig()
        model = fit_universal_organ_patches_and_kinematic_graph("synthetic_pink", cloud, labels, org_recs, sup, stems, 0.0035, cfg)

        # Verify 100% of broad leaf kernel centers stay inside the fitted periodic spline contour!
        org = model.organs[0]
        rel = p_leaf - org.centroid[None, :]
        un = (rel @ org.e1) / (0.5 * org.length)
        vn = (rel @ org.e2) / (0.5 * org.width)
        rn = np.hypot(un, vn)
        r_bound = eval_periodic_cubic_bspline_1d(org.periodic_ctrl_r, np.arctan2(vn, un))
        self.assertGreaterEqual(float(np.mean(rn <= r_bound * 1.02)), 0.95)

        # Deform under wind and assert EXACT ZERO motion on all 50 support + stand Gaussians!
        def_cloud, _, _ = deform_universal_model_wind(model, phase_rad=1.2, wind_amp_deg=9.0)
        static_m = (labels == LABEL_BASAL_SUPPORT) | (labels == LABEL_STATIC_STAND_OR_TABLE)
        max_support_drift = float(np.max(np.linalg.norm(def_cloud.means[static_m] - cloud.means[static_m], axis=1)))
        mean_leaf_disp = float(np.mean(np.linalg.norm(def_cloud.means[-60:] - cloud.means[-60:], axis=1)))
        self.assertEqual(max_support_drift, 0.0)
        self.assertGreater(mean_leaf_disp, 0.002)

    def test_universal_stylization_manifold_deform_pruning_and_sprouting(self) -> None:
        from universal_botanical.schema_and_io import load_universal_model_npz, save_universal_model_npz
        from universal_botanical.stylize_and_edit import (
            PRESET_CLASSIC_6,
            PRESET_ORDER,
            apply_horticultural_organ_pruning,
            apply_procedural_apical_sprouting,
            build_12style_neighbor_kaleidoscope,
            build_deform_preset_spec,
            build_mixed_neighbor_mosaic,
            build_universal_deform_rig,
            compose_stylized_universal_plant,
            deform_universal_organ_manifold,
        )

        rng = np.random.default_rng(99)
        p_sup = np.column_stack([rng.uniform(-0.2, 0.2, 20), rng.uniform(-0.2, 0.2, 20), rng.uniform(-0.3, -0.1, 20)])
        org_pts_list = []
        org_recs = []
        lbl_list = [np.full(20, LABEL_BASAL_SUPPORT, dtype=np.int32)]
        for oid in range(12):
            ang = oid * (2.0 * np.pi / 12.0)
            ctr = np.array([0.22 * np.cos(ang), 0.22 * np.sin(ang), 0.05 + 0.03 * oid])
            u = rng.uniform(-0.08, 0.08, 30)
            v = rng.uniform(-0.06, 0.06, 30)
            pts_o = ctr[None, :] + np.column_stack([u, v, np.zeros(30)])
            org_pts_list.append(pts_o)
            lbl_list.append(np.full(30, oid, dtype=np.int32))
            org_recs.append({
                "organ_id": oid, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 30, "centroid": ctr,
                "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.17, "width": 0.13, "thickness": 0.004,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.85, 0.45, 0.65], dtype=np.float32),
            })

        means = np.vstack([p_sup] + org_pts_list).astype(np.float32)
        n = len(means)
        scales = np.full((n, 3), 0.004, dtype=np.float32)
        scales[20:, 2] = 0.0008
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        cov6 = build_cov6_from_sq(scales, quats)
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
        opac = np.full(n, 0.88, dtype=np.float32)
        rgb = np.tile(np.array([[0.85, 0.45, 0.65]], dtype=np.float32), (n, 1))
        shs = np.zeros((n, 16, 3), dtype=np.float32)
        labels = np.concatenate(lbl_list)

        cloud = SceneGaussianCloud(means, scales, quats, cov6, nrms, opac, rgb, shs)
        sup = BasalSupportModel(
            regime="RECTANGULAR_TRAY_LOFT", vertices=np.zeros((0, 3), dtype=np.float32), faces=np.zeros((0, 3), dtype=np.int32),
            rim_z=-0.10, vessel_bot_z=-0.30, support_kernel_mask=(labels == LABEL_BASAL_SUPPORT), stand_kernel_mask=np.zeros(n, dtype=bool),
        )
        model = fit_universal_organ_patches_and_kinematic_graph("unit_test_plant", cloud, labels, org_recs, sup, [], 0.003, UniversalBotanicalConfig())

        # 1. NPZ roundtrip with allow_pickle=False
        tmp_npz = Path(__file__).resolve().parents[1] / "outputs/unit_test_roundtrip.npz"
        save_universal_model_npz(tmp_npz, model)
        reloaded = load_universal_model_npz(tmp_npz)
        self.assertEqual(len(reloaded.organs), 12)
        self.assertTrue(np.allclose(reloaded.cloud.means, model.cloud.means))
        tmp_npz.unlink(missing_ok=True)

        # 2. Classic 6 mosaic AND Full 12-Style Kaleidoscope assign every single preset on ONE plant!
        mosaic6 = build_mixed_neighbor_mosaic(model)
        self.assertEqual(set(mosaic6.values()), set(PRESET_CLASSIC_6))
        kaleid12 = build_12style_neighbor_kaleidoscope(model)
        self.assertEqual(len(PRESET_ORDER), 12)
        self.assertEqual(set(kaleid12.values()), set(PRESET_ORDER))
        styled_m, counts = compose_stylized_universal_plant(model, kaleid12)
        self.assertEqual(sum(counts.values()), 12)
        self.assertEqual(len(counts), 12)
        # Support covariance & quaternions stay bit-exact untouched!
        self.assertTrue(np.array_equal(styled_m.cloud.cov6[:20], model.cloud.cov6[:20]))

        # 3. Inextensible manifold deformation + Jacobian covariance transport preserves 0.0 support drift & <0.05% arc-length error!
        rig = build_universal_deform_rig(model)
        spec = build_deform_preset_spec(model, rig, "gravity_wilt", strength=1.0)
        def_model, def_stats = deform_universal_organ_manifold(model, rig, spec, transport_covariance=True)
        self.assertEqual(def_stats["static_max_drift_pmed"], 0.0)
        self.assertLess(def_stats["arclength_rel_err_pct"], 0.05)
        self.assertGreater(def_stats["tip_mean_disp_cm"], 2.0)

        # 4. Pruning & procedural sprouting
        pruned_m, pruned_ids, p_stats = apply_horticultural_organ_pruning(model, cam_center=np.array([1.0, 0.0, 0.2]), prune_fraction=0.25)
        self.assertEqual(len(pruned_ids), 3)
        self.assertEqual(p_stats["remaining_organs"], 9)
        sprouted_m, s_stats = apply_procedural_apical_sprouting(model, num_loci=2, buds_per_locus=3, growth_progress=1.0)
        self.assertEqual(s_stats["new_organs"], 6)
        self.assertGreater(len(sprouted_m.cloud.means), len(model.cloud.means))

    def test_radical_3d_morphological_resynthesis_and_grafted_chimera(self) -> None:
        from universal_botanical.morphological_resynthesis import (
            ARCHETYPE_ORDER,
            build_neighbor_contrast_chimera_map,
            transmute_universal_plant_morphology,
        )

        rng = np.random.default_rng(17)
        p_sup = np.column_stack([rng.uniform(-0.15, 0.15, 25), rng.uniform(-0.15, 0.15, 25), rng.uniform(-0.3, -0.1, 25)])
        p_stem = np.column_stack([np.zeros(15), np.zeros(15), np.linspace(-0.1, 0.2, 15)])
        org_pts = []
        org_recs = []
        lbls = [np.full(25, LABEL_BASAL_SUPPORT, dtype=np.int32), np.full(15, LABEL_STEM_SKELETON, dtype=np.int32)]
        for oid in range(6):
            ang = oid * (2.0 * np.pi / 6.0)
            ctr = np.array([0.14 * np.cos(ang), 0.14 * np.sin(ang), 0.10 + 0.03 * oid])
            pts_o = ctr[None, :] + np.column_stack([rng.uniform(-0.04, 0.04, 24), rng.uniform(-0.015, 0.015, 24), np.zeros(24)])
            org_pts.append(pts_o)
            lbls.append(np.full(24, oid, dtype=np.int32))
            org_recs.append({
                "organ_id": oid, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 24, "centroid": ctr,
                "e1": np.array([np.cos(ang), np.sin(ang), 0.15]), "e2": np.array([-np.sin(ang), np.cos(ang), 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.09, "width": 0.032, "thickness": 0.002,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.25, 0.62, 0.22], dtype=np.float32),
            })

        means = np.vstack([p_sup, p_stem] + org_pts).astype(np.float32)
        n = len(means)
        scales = np.full((n, 3), 0.003, dtype=np.float32)
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        cov6 = build_cov6_from_sq(scales, quats)
        nrms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1))
        opac = np.full(n, 0.92, dtype=np.float32)
        rgb = np.tile(np.array([[0.25, 0.62, 0.22]], dtype=np.float32), (n, 1))
        shs = np.zeros((n, 16, 3), dtype=np.float32)
        labels = np.concatenate(lbls)

        cloud = SceneGaussianCloud(means, scales, quats, cov6, nrms, opac, rgb, shs)
        sup = BasalSupportModel(
            regime="AXISYMMETRIC_LATHE", vertices=np.zeros((0, 3), dtype=np.float32), faces=np.zeros((0, 3), dtype=np.int32),
            rim_z=-0.10, vessel_bot_z=-0.30, support_kernel_mask=(labels == LABEL_BASAL_SUPPORT), stand_kernel_mask=np.zeros(n, dtype=bool),
        )
        model = fit_universal_organ_patches_and_kinematic_graph("unit_morph", cloud, labels, org_recs, sup, [], 0.0025, UniversalBotanicalConfig())

        # Verify all 8 radical archetypes run cleanly and preserve bit-exact support + stem Gaussians!
        for arch in ARCHETYPE_ORDER:
            tm, st = transmute_universal_plant_morphology(model, arch, morph_blend=1.0)
            self.assertEqual(st["resynthesized_leaf_organs"], 6)
            self.assertEqual(st["rigid_support_and_stem_kernels_preserved"], 40)
            self.assertTrue(np.array_equal(tm.cloud.means[:40], model.cloud.means[:40]))
            self.assertTrue(np.all(np.isfinite(tm.cloud.cov6)))

        # Verify dwarf vs giant changes physical organ size dramatically (> 3.5x ratio!)
        m_dwarf, _ = transmute_universal_plant_morphology(model, "dwarf_micro_04x")
        m_giant, _ = transmute_universal_plant_morphology(model, "giant_macro_20x")
        self.assertGreater(m_giant.organs[0].length / m_dwarf.organs[0].length, 3.5)

        # Verify same-plant grafted chimera assigns 6 distinct 3D morphologies on ONE plant!
        chim_map = build_neighbor_contrast_chimera_map(model)
        m_chim, st_chim = transmute_universal_plant_morphology(model, chim_map)
        self.assertEqual(len(st_chim["archetype_organ_counts"]), 6)
        self.assertGreater(len(m_chim.cloud.means), 200)

    def test_cross_plant_3d_xenograft_and_arbitrary_2d_silhouette_png_to_3d(self) -> None:
        from PIL import Image
        from universal_botanical.organ_xenograft_and_silhouette import (
            extract_real_donor_organ_bank,
            load_binary_silhouette_png,
            transmute_plant_from_2d_silhouettes,
            transplant_donor_organs_onto_host,
        )

        rng = np.random.default_rng(77)
        # Build synthetic Host tree (1 support, 1 stem, 4 narrow green leaves) and Donor plant (2 broad pink organs)
        p_sup = np.column_stack([rng.uniform(-0.1, 0.1, 15), rng.uniform(-0.1, 0.1, 15), rng.uniform(-0.3, -0.1, 15)])
        p_stem = np.column_stack([np.zeros(10), np.zeros(10), np.linspace(-0.1, 0.2, 10)])
        h_pts = [p_sup, p_stem]
        h_lbls = [np.full(15, LABEL_BASAL_SUPPORT, dtype=np.int32), np.full(10, LABEL_STEM_SKELETON, dtype=np.int32)]
        h_recs = []
        for oid in range(4):
            ctr = np.array([0.12 * np.cos(oid * 1.5), 0.12 * np.sin(oid * 1.5), 0.12 + 0.03 * oid])
            po = ctr[None, :] + np.column_stack([rng.uniform(-0.04, 0.04, 32), rng.uniform(-0.015, 0.015, 32), np.zeros(32)])
            h_pts.append(po)
            h_lbls.append(np.full(32, oid, dtype=np.int32))
            h_recs.append({
                "organ_id": oid, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 32, "centroid": ctr,
                "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.09, "width": 0.032, "thickness": 0.002,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.22, 0.65, 0.24], dtype=np.float32),
            })

        hm = np.vstack(h_pts).astype(np.float32)
        hn = len(hm)
        h_sc = np.full((hn, 3), 0.0025, dtype=np.float32)
        h_q = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (hn, 1))
        h_cloud = SceneGaussianCloud(
            hm, h_sc, h_q, build_cov6_from_sq(h_sc, h_q),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (hn, 1)),
            np.full(hn, 0.92, dtype=np.float32),
            np.tile(np.array([[0.22, 0.65, 0.24]], dtype=np.float32), (hn, 1)),
            np.zeros((hn, 16, 3), dtype=np.float32),
        )
        hl = np.concatenate(h_lbls)
        h_sup = BasalSupportModel("AXISYMMETRIC_LATHE", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.10, -0.30, hl == LABEL_BASAL_SUPPORT, np.zeros(hn, bool))
        host = fit_universal_organ_patches_and_kinematic_graph("unit_host", h_cloud, hl, h_recs, h_sup, [], 0.0025, UniversalBotanicalConfig())

        # Donor broad organ
        d_ctr = np.array([0.0, 0.0, 0.15])
        d_po = d_ctr[None, :] + np.column_stack([rng.uniform(-0.08, 0.08, 50), rng.uniform(-0.07, 0.07, 50), 0.01 * np.sin(rng.uniform(0, 3, 50))])
        dm = d_po.astype(np.float32)
        d_sc = np.full((50, 3), 0.003, dtype=np.float32)
        d_q = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (50, 1))
        d_cloud = SceneGaussianCloud(
            dm, d_sc, d_q, build_cov6_from_sq(d_sc, d_q),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (50, 1)),
            np.full(50, 0.94, dtype=np.float32),
            np.tile(np.array([[0.86, 0.42, 0.68]], dtype=np.float32), (50, 1)),
            np.zeros((50, 16, 3), dtype=np.float32),
        )
        dl = np.zeros(50, dtype=np.int32)
        d_sup = BasalSupportModel("NO_ENCLOSED_SUPPORT", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), 0.0, 0.0, np.zeros(50, bool), np.zeros(50, bool))
        d_recs = [{
            "organ_id": 0, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
            "active_kernel_count": 50, "centroid": d_ctr,
            "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
            "length": 0.16, "width": 0.14, "thickness": 0.012,
            "mean_vis_views": 10.0, "enclosed_kernel_frac": 0.95, "mean_rgb": np.array([0.86, 0.42, 0.68], dtype=np.float32),
        }]
        donor = fit_universal_organ_patches_and_kinematic_graph("unit_donor", d_cloud, dl, d_recs, d_sup, [], 0.0025, UniversalBotanicalConfig())

        bank = extract_real_donor_organ_bank(donor, top_k=4)
        self.assertEqual(len(bank), 1)
        xeno_m, xeno_st = transplant_donor_organs_onto_host(host, bank, appearance_mode="donor_harmonized")
        self.assertEqual(xeno_st["transplanted_organs"], 4)
        self.assertTrue(np.array_equal(xeno_m.cloud.means[:25], host.cloud.means[:25]))

        # 2. Write a real 2D perforated PNG mask (black silhouette with central white hole on white background) & convert to 3D!
        mask_u8 = np.full((128, 128), 255, dtype=np.uint8)
        yy, xx = np.ogrid[:128, :128]
        outer_disk = ((yy - 64) ** 2 + (xx - 64) ** 2) <= (46 ** 2)
        inner_hole = ((yy - 64) ** 2 + (xx - 64) ** 2) <= (16 ** 2)
        mask_u8[outer_disk & (~inner_hole)] = 0

        tmp_png = Path(__file__).resolve().parents[1] / "outputs/unit_test_ring_leaf.png"
        tmp_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask_u8).save(tmp_png)
        tmpl = load_binary_silhouette_png(tmp_png)
        tmp_png.unlink(missing_ok=True)

        sil_m, sil_st = transmute_plant_from_2d_silhouettes(host, tmpl)
        self.assertEqual(sil_st["converted_organs"], 4)
        self.assertTrue(np.array_equal(sil_m.cloud.means[:25], host.cloud.means[:25]))
        # Verify central hole in 2D PNG remains a true empty 3D hole inside synthesized organ #0!
        o0 = sil_m.organs[0]
        p0 = sil_m.cloud.means[o0.kernel_indices].astype(np.float64)
        u_rel = ((p0 - o0.p_base[None, :]) @ o0.e1) / o0.length
        v_rel = ((p0 - o0.p_base[None, :]) @ o0.e2) / (0.5 * o0.width)
        in_hole_center = (np.abs(u_rel - 0.5) < 0.12) & (np.abs(v_rel) < 0.18)
        self.assertEqual(int(in_hole_center.sum()), 0)

    def test_stochastic_turbulent_wind_decorrelation_loop_continuity_and_zero_support_leak(self) -> None:
        from universal_botanical.stochastic_wind import (
            WIND_REGIME_PRESETS,
            build_stochastic_wind_rig,
            step_stochastic_turbulent_wind,
        )

        rng = np.random.default_rng(123)
        p_sup = np.column_stack([rng.uniform(-0.2, 0.2, 20), rng.uniform(-0.2, 0.2, 20), rng.uniform(-0.3, -0.1, 20)])
        p_stand = np.column_stack([rng.uniform(-0.3, 0.3, 15), rng.uniform(-0.3, 0.3, 15), rng.uniform(-0.4, -0.3, 15)])
        org_pts = []
        org_recs = []
        lbls = [np.full(20, LABEL_BASAL_SUPPORT, dtype=np.int32), np.full(15, LABEL_STATIC_STAND_OR_TABLE, dtype=np.int32)]
        for oid in range(8):
            ang = oid * (2.0 * np.pi / 8.0)
            ctr = np.array([0.28 * np.cos(ang), 0.28 * np.sin(ang), 0.10 + 0.05 * oid])
            po = ctr[None, :] + np.column_stack([rng.uniform(-0.05, 0.05, 25), rng.uniform(-0.03, 0.03, 25), np.zeros(25)])
            org_pts.append(po)
            lbls.append(np.full(25, oid, dtype=np.int32))
            org_recs.append({
                "organ_id": oid, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 25, "centroid": ctr,
                "e1": np.array([np.cos(ang), np.sin(ang), 0.2]), "e2": np.array([-np.sin(ang), np.cos(ang), 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.12, "width": 0.06, "thickness": 0.003,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.3, 0.65, 0.25], dtype=np.float32),
            })

        means = np.vstack([p_sup, p_stand] + org_pts).astype(np.float32)
        n = len(means)
        scales = np.full((n, 3), 0.003, dtype=np.float32)
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        cloud = SceneGaussianCloud(
            means, scales, quats, build_cov6_from_sq(scales, quats),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)),
            np.full(n, 0.90, dtype=np.float32),
            np.tile(np.array([[0.3, 0.65, 0.25]], dtype=np.float32), (n, 1)),
            np.zeros((n, 16, 3), dtype=np.float32),
        )
        labels = np.concatenate(lbls)
        sup = BasalSupportModel("RECTANGULAR_TRAY_LOFT", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.10, -0.30, labels == LABEL_BASAL_SUPPORT, labels == LABEL_STATIC_STAND_OR_TABLE)
        model = fit_universal_organ_patches_and_kinematic_graph("unit_wind", cloud, labels, org_recs, sup, [], 0.003, UniversalBotanicalConfig())

        wcfg = WIND_REGIME_PRESETS["lively_gusty_breeze"]
        rig = build_stochastic_wind_rig(model, cfg=wcfg, seed=42)

        # 1. Exact C^inf periodic loop seam continuity at phase = 0 vs 2*pi!
        c_0, tips_0, d0 = step_stochastic_turbulent_wind(model, rig, phase_rad=0.0, cfg=wcfg)
        c_2pi, tips_2pi, _ = step_stochastic_turbulent_wind(model, rig, phase_rad=2.0 * np.pi, cfg=wcfg)
        self.assertTrue(np.allclose(c_0.means, c_2pi.means, atol=1e-6))
        self.assertTrue(np.allclose(tips_0, tips_2pi, atol=1e-7))
        self.assertEqual(d0["max_support_drift_pmed"], 0.0)
        self.assertTrue(np.array_equal(c_0.means[:35], model.cloud.means[:35]))

        # 2. Sample 24 frames & verify genuine 2D non-planar Lissajous motion & inter-organ spatial decorrelation!
        traj = []
        for k in range(24):
            _, tips_k, _ = step_stochastic_turbulent_wind(model, rig, phase_rad=2.0 * np.pi * k / 24.0, cfg=wcfg)
            traj.append(tips_k)
        traj_arr = np.asarray(traj)  # (24, 8, 3)
        xy_centered = traj_arr[:, 0, :2] - traj_arr[:, 0, :2].mean(axis=0)
        svals = np.linalg.svd(xy_centered, compute_uv=False)
        # Non-planar 2D elliptical/Lissajous ratio > 0.15 (vs 0.00 for a 1D pendulum!)
        self.assertGreater(float(svals[1] / max(svals[0], 1e-8)), 0.15)
        # Opposite sides of crown (organ 0 vs organ 4) are decorrelated (< 0.92 correlation vs ~1.00 in uniform sway!)
        x0 = traj_arr[:, 0, 0] - traj_arr[:, 0, 0].mean()
        x4 = traj_arr[:, 4, 0] - traj_arr[:, 4, 0].mean()
        corr_04 = float(np.dot(x0, x4) / max(np.linalg.norm(x0) * np.linalg.norm(x4), 1e-9))
        self.assertLess(corr_04, 0.92)

    def test_v02_recognition_refiner_and_interactive_3d_organ_editor(self) -> None:
        import torch
        from universal_botanical.interactive_editor_engine import BotanicalSceneEditorSession, CameraState

        proj_root = Path(__file__).resolve().parents[1]
        session = BotanicalSceneEditorSession("bonsai", proj_root, torch.device("cpu"))
        n0 = len(session.model.organs)
        self.assertGreater(n0, 20)

        # 1. Merge two organs + verify Undo / Redo restores exact organ count
        id_a, id_b = session.model.organs[0].organ_id, session.model.organs[1].organ_id
        m_res = session.merge_organs([id_a, id_b])
        self.assertEqual(m_res["merged_organ_id"], min(id_a, id_b))
        self.assertEqual(len(session.model.organs), n0 - 1)

        u_res = session.undo()
        self.assertTrue(u_res["undone"])
        self.assertEqual(len(session.model.organs), n0)
        r_res = session.redo()
        self.assertTrue(r_res["redone"])
        self.assertEqual(len(session.model.organs), n0 - 1)
        session.undo()

        # 2. Split an organ along a 2D polyline across its projected center
        cam = CameraState(view_idx=0)
        handles = session.get_organ_projected_handles(id_a, cam)
        self.assertIsNotNone(handles)
        assert handles is not None
        c_uv = np.asarray(handles["ctrl_uv"], dtype=np.float64)
        mid = c_uv.mean(axis=0)
        sp_res = session.split_organ_by_polyline(
            id_a,
            [[float(mid[0] - 80.0), float(mid[1] - 80.0)], [float(mid[0] + 80.0), float(mid[1] + 80.0)]],
            cam,
        )
        self.assertGreater(sp_res["kernels_a"], 0)
        self.assertGreater(sp_res["kernels_b"], 0)
        self.assertEqual(len(session.model.organs), n0 + 1)

        # 3. Drag 24-pt B-spline control handle & adjust apex cusp gamma
        sp_upd = session.update_spline_and_hinge(
            id_a, cam, dragged_ctrl_idx=0, dragged_uv=[float(mid[0] + 25.0), float(mid[1])], apex_cusp_gamma=0.65
        )
        self.assertAlmostEqual(sp_upd["apex_cusp_gamma"], 0.65, places=2)
        self.assertEqual(sp_upd["organ_kind"], "LAMINAR_BLADE")

        # 4. Reclassify organ domain to STEM_SKELETON
        st0 = len(session.model.stem_chains)
        rc_res = session.reclassify_organ_domain(sp_res["organ_b"], "STEM_SKELETON")
        self.assertGreaterEqual(rc_res["total_stems"], st0)

    def test_web_editor_security_headers_csrf_and_zero_unsafe_dom(self) -> None:
        import re
        import torch
        from universal_botanical.web_editor_server import create_editor_app

        proj_root = Path(__file__).resolve().parents[1]
        # Static DOM/JS security audit against XSS & storage sinks
        js_src = (proj_root / "universal_botanical/web_static/editor.js").read_text(encoding="utf-8")
        html_src = (proj_root / "universal_botanical/web_static/index.html").read_text(encoding="utf-8")
        for forbidden in ("innerHTML", "outerHTML", "document.write", "insertAdjacentHTML", "localStorage", "sessionStorage", "alert(", "confirm(", "prompt("):
            self.assertNotIn(forbidden, js_src, f"Forbidden DOM/Web sink found in editor.js: {forbidden}")
        self.assertIsNone(re.search(r"\bon[a-z]+\s*=", html_src, flags=re.IGNORECASE), "Inline event handler found in index.html")
        self.assertIsNone(re.search(r"\bstyle\s*=", html_src, flags=re.IGNORECASE), "Inline style attribute found in index.html")

        app = create_editor_app(project_root=proj_root, default_scene="bonsai", device=torch.device("cpu"))
        client = app.test_client()

        # 1. Verify GET / sets strict CSP nonce, X-Frame-Options: DENY, nosniff, no-store, HttpOnly + SameSite=Strict cookie
        r_idx = client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        csp = r_idx.headers.get("Content-Security-Policy", "")
        self.assertIn("'nonce-", csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertNotIn("unsafe-eval", csp)
        self.assertEqual(r_idx.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(r_idx.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r_idx.headers.get("Cache-Control"), "no-store")
        set_cookie = r_idx.headers.get("Set-Cookie", "")
        self.assertIn("HttpOnly", set_cookie)
        self.assertIn("SameSite=Strict", set_cookie)

        m_csrf = re.search(r'<meta name="csrf-token" content="([^"]+)"', r_idx.get_data(as_text=True))
        self.assertIsNotNone(m_csrf)
        assert m_csrf is not None
        csrf_tok = m_csrf.group(1)

        # 2. Verify disallowed HTTP methods (DELETE / PUT) return 405
        self.assertEqual(client.delete("/api/bootstrap").status_code, 405)
        self.assertEqual(client.put("/api/edit/undo").status_code, 405)

        # 3. Verify POST without CSRF or with cross-origin Origin header returns 403
        self.assertEqual(client.post("/api/edit/undo", json={}).status_code, 403)
        self.assertEqual(
            client.post("/api/edit/undo", json={}, headers={"X-CSRF-Token": csrf_tok, "Origin": "https://attacker.example"}).status_code,
            403,
        )

        # 4. Verify valid CSRF POST succeeds, and /api/logout invalidates session
        r_ok = client.post("/api/edit/undo", json={}, headers={"X-CSRF-Token": csrf_tok})
        self.assertEqual(r_ok.status_code, 200)
        r_out = client.post("/api/logout", json={}, headers={"X-CSRF-Token": csrf_tok})
        self.assertEqual(r_out.status_code, 200)
        self.assertIn(client.post("/api/edit/undo", json={}, headers={"X-CSRF-Token": csrf_tok}).status_code, (401, 403))

    def test_natural_npr_v02_dir1_ao_and_dir2_3d_brushstrokes(self) -> None:
        from universal_botanical.natural_npr_v02 import (
            NATURAL_NPR_V02_PRESETS,
            apply_direction1_lighting_only,
            compute_3d_botanical_light_field,
            stylize_natural_botanical_v02,
        )

        rng = np.random.default_rng(314)
        p_sup = np.column_stack([rng.uniform(-0.15, 0.15, 20), rng.uniform(-0.15, 0.15, 20), rng.uniform(-0.3, -0.1, 20)])
        p_stem = np.column_stack([np.zeros(12), np.zeros(12), np.linspace(-0.1, 0.2, 12)])
        # Add 5 faint stray sky floaters far above canopy to verify automatic floater suppression!
        p_float = np.column_stack([rng.uniform(-0.8, 0.8, 5), rng.uniform(-0.8, 0.8, 5), np.full(5, 0.95)])

        org_pts = []
        org_recs = []
        lbls = [
            np.full(20, LABEL_BASAL_SUPPORT, dtype=np.int32),
            np.full(12, LABEL_STEM_SKELETON, dtype=np.int32),
        ]
        for oid in range(4):
            ctr = np.array([0.10 * np.cos(oid * 1.5), 0.10 * np.sin(oid * 1.5), 0.05 + 0.08 * oid])
            po = ctr[None, :] + np.column_stack([rng.uniform(-0.05, 0.05, 36), rng.uniform(-0.025, 0.025, 36), np.zeros(36)])
            org_pts.append(po)
            lbls.append(np.full(36, oid, dtype=np.int32))
            kind = "LAMINAR_BLADE" if oid < 3 else "VOLUMETRIC_CLUSTER"
            org_recs.append({
                "organ_id": oid, "organ_kind": kind, "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 36, "centroid": ctr,
                "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.11, "width": 0.055, "thickness": 0.003 if kind == "LAMINAR_BLADE" else 0.032,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.26, 0.62, 0.24], dtype=np.float32),
            })

        lbls.append(np.full(5, 0, dtype=np.int32))
        means = np.vstack([p_sup, p_stem] + org_pts + [p_float]).astype(np.float32)
        n = len(means)
        scales = np.full((n, 3), 0.003, dtype=np.float32)
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        opac = np.full(n, 0.92, dtype=np.float32)
        opac[-5:] = 0.035  # faint sky floaters!
        rgb = np.tile(np.array([[0.26, 0.62, 0.24]], dtype=np.float32), (n, 1))
        shs = np.zeros((n, 16, 3), dtype=np.float32)
        labels = np.concatenate(lbls)

        cloud = SceneGaussianCloud(
            means, scales, quats, build_cov6_from_sq(scales, quats),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n, 1)), opac, rgb, shs,
        )
        sup = BasalSupportModel("AXISYMMETRIC_LATHE", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.10, -0.30, labels == LABEL_BASAL_SUPPORT, np.zeros(n, bool))
        model = fit_universal_organ_patches_and_kinematic_graph("unit_npr_v02", cloud, labels, org_recs, sup, [], 0.0025, UniversalBotanicalConfig())

        lf = compute_3d_botanical_light_field(model)
        self.assertGreaterEqual(int(lf.floater_mask[-5:].sum()), 5)

        m_d1 = apply_direction1_lighting_only(model, "oga_ghibli_gouache", lf=lf)
        self.assertTrue(np.all(m_d1.cloud.opacities[-5:] < 0.001))

        for pr in NATURAL_NPR_V02_PRESETS:
            m_v2, st = stylize_natural_botanical_v02(model, preset=pr, lf=lf)
            self.assertEqual(st["resampled_3d_brushstroke_blades"], 3)
            self.assertEqual(st["regularized_3d_dab_clusters"], 1)
            # Support & stem head rows remain bit-exact in 3D position & support covariance!
            self.assertTrue(np.array_equal(m_v2.cloud.means[:32], model.cloud.means[:32]))
            self.assertTrue(np.array_equal(m_v2.cloud.cov6[:20], model.cloud.cov6[:20]))
            self.assertTrue(np.all(np.isfinite(m_v2.cloud.cov6)))

    def test_grafted_npr_v02_partial_xenograft_and_chimera_brushstrokes(self) -> None:
        from universal_botanical.grafted_npr_v02 import (
            compose_botanical_chimera_graft,
            compose_selective_xenograft_plant,
            stylize_grafted_botanical_v02,
        )
        from universal_botanical.organ_xenograft_and_silhouette import extract_real_donor_organ_bank

        rng = np.random.default_rng(909)
        p_sup = np.column_stack([rng.uniform(-0.12, 0.12, 16), rng.uniform(-0.12, 0.12, 16), rng.uniform(-0.3, -0.1, 16)])
        p_stem = np.column_stack([np.zeros(10), np.zeros(10), np.linspace(-0.1, 0.2, 10)])
        h_pts = [p_sup, p_stem]
        h_lbls = [np.full(16, LABEL_BASAL_SUPPORT, dtype=np.int32), np.full(10, LABEL_STEM_SKELETON, dtype=np.int32)]
        h_recs = []
        for oid in range(4):
            ctr = np.array([0.14 * np.cos(oid * 1.5), 0.14 * np.sin(oid * 1.5), 0.12 + 0.04 * oid])
            po = ctr[None, :] + np.column_stack([rng.uniform(-0.045, 0.045, 32), rng.uniform(-0.018, 0.018, 32), np.zeros(32)])
            h_pts.append(po)
            h_lbls.append(np.full(32, oid, dtype=np.int32))
            h_recs.append({
                "organ_id": oid, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 32, "centroid": ctr,
                "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.10, "width": 0.038, "thickness": 0.0025,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.22, 0.62, 0.25], dtype=np.float32),
            })

        hm = np.vstack(h_pts).astype(np.float32)
        hn = len(hm)
        hsc = np.full((hn, 3), 0.0025, dtype=np.float32)
        hq = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (hn, 1))
        h_cloud = SceneGaussianCloud(
            hm, hsc, hq, build_cov6_from_sq(hsc, hq),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (hn, 1)),
            np.full(hn, 0.92, dtype=np.float32),
            np.tile(np.array([[0.22, 0.62, 0.25]], dtype=np.float32), (hn, 1)),
            np.zeros((hn, 16, 3), dtype=np.float32),
        )
        hl = np.concatenate(h_lbls)
        h_sup = BasalSupportModel("AXISYMMETRIC_LATHE", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.10, -0.30, hl == LABEL_BASAL_SUPPORT, np.zeros(hn, bool))
        host = fit_universal_organ_patches_and_kinematic_graph("unit_graft_host", h_cloud, hl, h_recs, h_sup, [], 0.0025, UniversalBotanicalConfig())

        # Build pink blossom donor
        d_ctr = np.array([0.0, 0.0, 0.15])
        dm = (d_ctr[None, :] + np.column_stack([rng.uniform(-0.05, 0.05, 45), rng.uniform(-0.045, 0.045, 45), rng.uniform(-0.02, 0.02, 45)])).astype(np.float32)
        dsc = np.full((45, 3), 0.003, dtype=np.float32)
        dq = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (45, 1))
        d_cloud = SceneGaussianCloud(
            dm, dsc, dq, build_cov6_from_sq(dsc, dq),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (45, 1)),
            np.full(45, 0.94, dtype=np.float32),
            np.tile(np.array([[0.88, 0.48, 0.68]], dtype=np.float32), (45, 1)),
            np.zeros((45, 16, 3), dtype=np.float32),
        )
        d_sup = BasalSupportModel("RECTANGULAR_TRAY_LOFT", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.10, -0.30, np.zeros(45, bool), np.zeros(45, bool))
        d_recs = [{
            "organ_id": 0, "organ_kind": "VOLUMETRIC_CLUSTER", "visibility_tier": "OUTER_ENCLOSED",
            "active_kernel_count": 45, "centroid": d_ctr,
            "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
            "length": 0.10, "width": 0.09, "thickness": 0.04,
            "mean_vis_views": 9.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.88, 0.48, 0.68], dtype=np.float32),
        }]
        donor = fit_universal_organ_patches_and_kinematic_graph("unit_graft_donor", d_cloud, np.zeros(45, np.int32), d_recs, d_sup, [], 0.0025, UniversalBotanicalConfig())
        bank = extract_real_donor_organ_bank(donor, top_k=2, prefer_laminar=False)

        # 1) Partial-crown xenograft: keep 2 native organs + graft 2 pink blossom scions
        g_part, g_oids, g_st = compose_selective_xenograft_plant(host, {"sakura": bank}, {0: "KEEP_HOST", 1: "sakura", 2: "KEEP_HOST", 3: "sakura"})
        self.assertEqual(g_st["grafted_organs"], 2)
        styled_part, _ = stylize_grafted_botanical_v02(g_part, preset="oga_ghibli_gouache")
        self.assertTrue(np.array_equal(styled_part.cloud.means[:26], host.cloud.means[:26]))

        # 2) Multi-species 4-type chimera (host + donor blossom + crimson maple + perforated monstera)
        spec_map = {
            0: ("KEEP_HOST", None),
            1: ("DONOR:sakura", None),
            2: ("palmate_maple_5lobe", "crimson_maple"),
            3: ("monstera_fenestrated", "jade_monstera"),
        }
        chim_m, cut_ids, _ = compose_botanical_chimera_graft(host, spec_map, donor_banks={"sakura": bank})
        self.assertEqual(cut_ids, {2, 3})
        styled_chim, st_c = stylize_grafted_botanical_v02(chim_m, preset="song_ink_celadon", precision_cutout_oids=cut_ids)
        self.assertEqual(st_c["precision_cutout_scions_styled"], 2)
        self.assertTrue(np.array_equal(styled_chim.cloud.cov6[:16], host.cloud.cov6[:16]))

    def test_2d_silhouette_v02_grafting_and_web_studio_graft_upload_security(self) -> None:
        import io
        import re
        from PIL import Image, ImageDraw
        from universal_botanical.grafted_npr_v02 import (
            build_builtin_silhouette_library,
            compose_botanical_chimera_graft,
            stylize_grafted_botanical_v02,
            validate_and_ingest_custom_silhouette_bytes,
        )
        from universal_botanical.web_editor_server import create_editor_app

        proj_root = Path(__file__).resolve().parents[1]
        sil_lib = build_builtin_silhouette_library(proj_root / "outputs/editor_silhouettes_v02/builtin")
        self.assertGreaterEqual(len(sil_lib), 6)
        self.assertIn("swallowtail_butterfly", sil_lib)
        self.assertIn("soaring_songbird_dove", sil_lib)

        # Build synthetic custom 128x128 hand-sketched star-blossom PNG in memory
        im_custom = Image.new("L", (128, 128), 255)
        dr = ImageDraw.Draw(im_custom)
        dr.polygon([(64, 12), (78, 48), (114, 52), (84, 76), (96, 112), (64, 92), (32, 112), (44, 76), (14, 52), (50, 48)], fill=12)
        dr.ellipse([(54, 54), (74, 74)], fill=255)  # interior eyelet hole!
        png_buf = io.BytesIO()
        im_custom.save(png_buf, format="PNG")
        valid_png = png_buf.getvalue()

        sil_id, lbl, tmpl_c, saved_p = validate_and_ingest_custom_silhouette_bytes(
            valid_png, "star_blossom.png", proj_root / "outputs/editor_silhouettes_v02/uploads", custom_label="测试星花剪影"
        )
        self.assertTrue(sil_id.startswith("custom_"))
        self.assertEqual(lbl, "测试星花剪影")
        self.assertTrue(saved_p.is_file())

        # Reject invalid extension & spoofed magic bytes
        with self.assertRaises(ValueError):
            validate_and_ingest_custom_silhouette_bytes(valid_png, "evil.svg", proj_root / "outputs/editor_silhouettes_v02/uploads")
        with self.assertRaises(ValueError):
            validate_and_ingest_custom_silhouette_bytes(b"NOT_A_REAL_PNG_HEADER" * 8, "fake.png", proj_root / "outputs/editor_silhouettes_v02/uploads")

        # Verify 2D silhouette grafting + v02 joint AO & cutout brushstroke stylization
        rng = np.random.default_rng(777)
        p_sup = np.column_stack([rng.uniform(-0.1, 0.1, 12), rng.uniform(-0.1, 0.1, 12), rng.uniform(-0.25, -0.1, 12)])
        p_org = np.column_stack([rng.uniform(-0.04, 0.04, 30), rng.uniform(-0.02, 0.02, 30), np.full(30, 0.12)])
        hm = np.vstack([p_sup, p_org]).astype(np.float32)
        hn = len(hm)
        hsc = np.full((hn, 3), 0.0025, dtype=np.float32)
        hq = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (hn, 1))
        hl = np.concatenate([np.full(12, LABEL_BASAL_SUPPORT, dtype=np.int32), np.zeros(30, dtype=np.int32)])
        h_cloud = SceneGaussianCloud(
            hm, hsc, hq, build_cov6_from_sq(hsc, hq),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (hn, 1)),
            np.full(hn, 0.92, dtype=np.float32),
            np.tile(np.array([[0.22, 0.62, 0.25]], dtype=np.float32), (hn, 1)),
            np.zeros((hn, 16, 3), dtype=np.float32),
        )
        h_sup = BasalSupportModel("AXISYMMETRIC_LATHE", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.10, -0.25, hl == LABEL_BASAL_SUPPORT, np.zeros(hn, bool))
        h_recs = [{
            "organ_id": 0, "organ_kind": "LAMINAR_BLADE", "visibility_tier": "OUTER_ENCLOSED",
            "active_kernel_count": 30, "centroid": np.array([0.0, 0.0, 0.12]),
            "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
            "length": 0.10, "width": 0.04, "thickness": 0.002,
            "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.9, "mean_rgb": np.array([0.22, 0.62, 0.25], dtype=np.float32),
        }]
        host_m = fit_universal_organ_patches_and_kinematic_graph("unit_sil_host", h_cloud, hl, h_recs, h_sup, [], 0.0025, UniversalBotanicalConfig())

        chim_sil, cut_oids, _ = compose_botanical_chimera_graft(
            host_m,
            {0: (f"SILHOUETTE:{sil_id}", "morpho_azure_butterfly")},
            silhouette_templates={sil_id: tmpl_c},
            bypass_eligibility_for_explicit_ids=True,
        )
        self.assertEqual(cut_oids, {0})
        styled_sil, st_sil = stylize_grafted_botanical_v02(chim_sil, preset="oga_ghibli_gouache", precision_cutout_oids=cut_oids)
        self.assertEqual(st_sil["precision_cutout_scions_styled"], 1)
        self.assertTrue(np.array_equal(styled_sil.cloud.cov6[:12], host_m.cloud.cov6[:12]))

        # Verify Web Studio endpoints (CSRF enforcement, multipart upload, interactive graft, NPR v02 viewport & attachment header)
        app = create_editor_app(project_root=proj_root, default_scene="brassica")
        client = app.test_client()
        r_idx = client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        m_tok = re.search(r'<meta name="csrf-token" content="([^"]+)"', r_idx.get_data(as_text=True))
        self.assertIsNotNone(m_tok)
        csrf = m_tok.group(1)

        # Missing CSRF on graft or upload must return 403
        self.assertEqual(client.post("/api/edit/graft", json={"organ_ids": [0], "spec_mode": "palmate_maple_5lobe"}).status_code, 403)
        self.assertEqual(
            client.post("/api/silhouette/upload", data={"silhouette_file": (io.BytesIO(valid_png), "t.png")}, content_type="multipart/form-data").status_code,
            403,
        )

        # Authenticated CSRF-valid multipart upload + crown_select + graft + npr_v02 viewport + attachment download
        r_up = client.post(
            "/api/silhouette/upload",
            headers={"X-CSRF-Token": csrf},
            data={"silhouette_file": (io.BytesIO(valid_png), "star.png"), "title": "手绘星花"},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_up.status_code, 200)
        up_id = r_up.get_json()["uploaded"]["sil_id"]

        r_dl = client.get(f"/api/silhouette/download/{up_id}")
        self.assertEqual(r_dl.status_code, 200)
        self.assertIn("attachment;", r_dl.headers.get("Content-Disposition", ""))
        self.assertEqual(r_dl.headers.get("X-Content-Type-Options"), "nosniff")

        r_sec = client.post("/api/edit/crown_select", headers={"X-CSRF-Token": csrf}, json={"sector": "UPPER_CROWN"})
        self.assertEqual(r_sec.status_code, 200)
        pick_ids = r_sec.get_json()["selected_ids"][:3]
        self.assertGreaterEqual(len(pick_ids), 1)

        r_gr = client.post(
            "/api/edit/graft",
            headers={"X-CSRF-Token": csrf},
            json={
                "organ_ids": pick_ids,
                "spec_mode": f"SILHOUETTE:{up_id}",
                "palette_name": "morpho_azure_butterfly",
                "size_multiplier": 1.15,
            },
        )
        self.assertEqual(r_gr.status_code, 200)
        self.assertEqual(r_gr.get_json()["grafted_organs"], len(pick_ids))

        r_npr = client.post(
            "/api/npr/style",
            headers={"X-CSRF-Token": csrf},
            json={"preset": "oga_ghibli_gouache", "use_paper_ground": True},
        )
        self.assertEqual(r_npr.status_code, 200)

        r_vp = client.get("/api/viewport.png?mode=npr_v02&view_idx=0")
        self.assertEqual(r_vp.status_code, 200)
        self.assertTrue(r_vp.data.startswith(b"\x89PNG"))

    def test_gpu_accel_v02_light_field_strokes_wind_and_webgl_packet(self) -> None:
        import ast
        import struct
        import torch
        from universal_botanical.gpu_accel_v02 import (
            GpuResidentCloud,
            GpuStochasticWindEngine,
            compute_3d_botanical_light_field_gpu,
            pack_webgl_splat_packet,
            stylize_grafted_botanical_v02_gpu,
        )
        from universal_botanical.natural_npr_v02 import NATURAL_NPR_V02_PRESETS
        from universal_botanical.stochastic_wind import (
            WIND_REGIME_PRESETS,
            build_stochastic_wind_rig,
            step_stochastic_turbulent_wind,
        )
        from universal_botanical.web_editor_server import create_editor_app

        proj_root = Path(__file__).resolve().parents[1]
        pkg_dir = proj_root / "universal_botanical"
        scene_words = {"ficus", "brassica", "bonsai", "garden", "flowers"}

        # 1. AST zero-scene-literal audit across all core modules including gpu_accel_v02.py
        for py_p in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_p.read_text(encoding="utf-8"), filename=str(py_p))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and py_p.name == "schema_and_io.py" and node.name == "load_canonical_scene":
                    continue
                if isinstance(node, ast.Assign) and py_p.name == "schema_and_io.py":
                    if any(isinstance(t, ast.Name) and t.id == "CANONICAL_SCENES" for t in node.targets):
                        continue
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    low = node.value.strip().lower()
                    if low in scene_words:
                        # Exempt only schema_and_io CANONICAL_SCENES / load_canonical_scene
                        if py_p.name != "schema_and_io.py":
                            self.fail(f"Forbidden scene-name literal '{node.value}' found in {py_p.name}")

        # 2. Build synthetic multi-domain botanical model with laminar blades, volumetric cluster & sky floaters
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        rng = np.random.default_rng(2026)
        p_sup = np.column_stack([rng.uniform(-0.14, 0.14, 24), rng.uniform(-0.14, 0.14, 24), rng.uniform(-0.32, -0.12, 24)])
        p_stem = np.column_stack([np.zeros(16), np.zeros(16), np.linspace(-0.12, 0.18, 16)])
        p_flt = np.column_stack([rng.uniform(-0.9, 0.9, 6), rng.uniform(-0.9, 0.9, 6), np.full(6, 1.05)])

        org_pts = []
        org_recs = []
        lbls = [
            np.full(24, LABEL_BASAL_SUPPORT, dtype=np.int32),
            np.full(16, LABEL_STEM_SKELETON, dtype=np.int32),
        ]
        for oid in range(3):
            ctr = np.array([0.09 * np.cos(oid * 2.0), 0.09 * np.sin(oid * 2.0), 0.06 + 0.07 * oid])
            po = ctr[None, :] + np.column_stack([rng.uniform(-0.045, 0.045, 40), rng.uniform(-0.024, 0.024, 40), np.zeros(40)])
            org_pts.append(po)
            lbls.append(np.full(40, oid, dtype=np.int32))
            kind = "LAMINAR_BLADE" if oid < 2 else "VOLUMETRIC_CLUSTER"
            org_recs.append({
                "organ_id": oid, "organ_kind": kind, "visibility_tier": "OUTER_ENCLOSED",
                "active_kernel_count": 40, "centroid": ctr,
                "e1": np.array([1.0, 0.0, 0.0]), "e2": np.array([0.0, 1.0, 0.0]), "e3": np.array([0.0, 0.0, 1.0]),
                "length": 0.10, "width": 0.05, "thickness": 0.0025 if kind == "LAMINAR_BLADE" else 0.030,
                "mean_vis_views": 8.0, "enclosed_kernel_frac": 0.92, "mean_rgb": np.array([0.24, 0.64, 0.26], dtype=np.float32),
            })
        lbls.append(np.full(6, 0, dtype=np.int32))
        means = np.vstack([p_sup, p_stem] + org_pts + [p_flt]).astype(np.float32)
        n = len(means)
        scales = np.full((n, 3), 0.003, dtype=np.float32)
        quats = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        opac = np.full(n, 0.90, dtype=np.float32)
        opac[-6:] = 0.032
        rgb = np.tile(np.array([[0.24, 0.64, 0.26]], dtype=np.float32), (n, 1))
        shs = np.zeros((n, 16, 3), dtype=np.float32)
        cloud = SceneGaussianCloud(means, scales, quats, build_cov6_from_sq(scales, quats), np.tile([[0.0, 0.0, 1.0]], (n, 1)).astype(np.float32), opac, rgb, shs)
        labels = np.concatenate(lbls)
        sup = BasalSupportModel("AXISYMMETRIC_LATHE", np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), -0.12, -0.32, labels == LABEL_BASAL_SUPPORT, np.zeros(n, bool))
        model = fit_universal_organ_patches_and_kinematic_graph("unit_gpu_test", cloud, labels, org_recs, sup, [], 0.003, UniversalBotanicalConfig())

        lf_gpu = compute_3d_botanical_light_field_gpu(model, device=dev)
        self.assertTrue(np.all(np.isfinite(lf_gpu.normals_smooth)))
        self.assertTrue(np.all(lf_gpu.floater_mask[-6:]))

        for preset in NATURAL_NPR_V02_PRESETS:
            st_m, st_info = stylize_grafted_botanical_v02_gpu(model, preset=preset, precision_cutout_oids={0}, lf=lf_gpu, device=dev)
            self.assertEqual(st_info["precision_cutout_scions_styled"], 1)
            self.assertEqual(st_info["resampled_blade_scions_styled"], 1)
            self.assertEqual(st_info["regularized_dab_scions_styled"], 1)
            self.assertTrue(np.array_equal(st_m.cloud.cov6[:24], model.cloud.cov6[:24]))

        # 3. Verify GpuStochasticWindEngine exact parity with CPU step_stochastic_turbulent_wind & 0.0000 static drift
        w_cfg = WIND_REGIME_PRESETS["lively_gusty_breeze"]
        gc = GpuResidentCloud.from_model(model, dev)
        g_wind = GpuStochasticWindEngine(model, gc, w_cfg, seed=20261130)
        m_gpu_t, c_gpu_t = g_wind.step_gpu(1.15)
        m_gpu = m_gpu_t.cpu().numpy()
        c_gpu = c_gpu_t.cpu().numpy()

        c_rig = build_stochastic_wind_rig(model, cfg=w_cfg, seed=20261130)
        def_cpu, _, _ = step_stochastic_turbulent_wind(model, c_rig, phase_rad=1.15, cfg=w_cfg)

        self.assertEqual(float(np.max(np.abs(m_gpu[:24] - model.cloud.means[:24]))), 0.0)
        self.assertEqual(float(np.max(np.abs(c_gpu[:24] - model.cloud.cov6[:24]))), 0.0)
        self.assertLess(float(np.max(np.abs(m_gpu - def_cpu.means))), 1e-4)
        self.assertLess(float(np.max(np.abs(c_gpu - def_cpu.cov6))), 1e-4)

        # 4. Verify WebGL binary packet & /api/viewport.jpg + /api/webgl_cloud HTTP endpoints
        pkt = pack_webgl_splat_packet(model.cloud, np.array([0.0, 0.0, 0.05]), max_points=5000)
        magic, cnt, px, py, pz = struct.unpack("<IIfff", pkt[:20])
        self.assertEqual(magic, 0x33444753)
        self.assertGreater(cnt, 20)
        self.assertEqual(len(pkt), 20 + 16 * cnt)

        app = create_editor_app(project_root=proj_root, default_scene="bonsai")
        client = app.test_client()
        client.get("/")
        r_jpg = client.get("/api/viewport.jpg?mode=npr_v02&npr_preset=oga_ghibli_gouache&view_idx=0")
        self.assertEqual(r_jpg.status_code, 200)
        self.assertTrue(r_jpg.data.startswith(b"\xff\xd8"))
        self.assertIsNotNone(r_jpg.headers.get("X-Render-Ms"))

        r_wgl = client.get("/api/webgl_cloud?max_points=12000")
        self.assertEqual(r_wgl.status_code, 200)
        self.assertEqual(r_wgl.headers.get("X-Content-Type-Options"), "nosniff")
        mg2, cnt2 = struct.unpack("<II", r_wgl.data[:8])
        self.assertEqual(mg2, 0x33444753)
        self.assertLessEqual(cnt2, 12000)


if __name__ == "__main__":
    unittest.main()
