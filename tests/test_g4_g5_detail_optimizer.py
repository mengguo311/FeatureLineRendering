"""Training photometry, geometric consolidation, and view-coherent detail rendering."""
from __future__ import annotations

import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from scripts.run_cole_2008_purified_grading import export_cole_2008_layered_svg
from tests.test_g2_wireframe_optimizer import TrainingField, line
from tests.test_personalized_npr_renderer import _DummyHorizonRenderer, _make_camera_view, _make_flat_geom_buffer
from tests.test_universal_pipeline import _make_synthetic_bundle
from vec_spline3d_universal.cole_line_taxonomy import classify_cole_line_categories, _srgb_to_lab_torch
from vec_spline3d_universal.g4_g5_detail_optimizer import G4, G5, optimize_g4_g5_detail_tiers
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.npr_stroke_physics import assemble_stroke_chains, NetworkSurfaceCues, evaluate_view_stroke_plan
from vec_spline3d_universal.schema import CurveNetwork3D
from vec_spline3d_universal.stage1_epipolar_triangulate import GPUViewFieldEvaluator

CPU = torch.device("cpu")
MATERIAL = "MATERIAL_ALBEDO_EDGE"
SHADING = "SHADING_DETAIL_LINE"


def stroke(i, start, end, grade=G4, role="PRIMARY"):
    c = line(i, start, end, grade, role)
    c.ribbon.planar_dihedral_deg = 0.
    c.ribbon.cole_category = MATERIAL if grade == G4 else SHADING
    c.ribbon.cole_salience = .52
    return c


class TestTrainingPhotometry(unittest.TestCase):
    def classify(self, pairs, length=.4):
        c = stroke(0, (-length/2, 0.), (length/2, 0.))
        bundle = _make_synthetic_bundle([c.control_points], num_views=len(pairs))
        # Project an oriented world boundary independently into each training raster.
        for vw, pair in zip(bundle.train_views, pairs):
            if pair is None:
                vw.rgb = None
                continue
            xyz = c.control_points @ vw.w2c[:3, :3].T + vw.w2c[:3, 3]
            uv = xyz[:, :2] / xyz[:, 2:] * [vw.fx, vw.fy] + [vw.cx, vw.cy]
            du, dv = uv[1] - uv[0]
            y, x = np.indices((vw.height, vw.width))
            side = du*(y-uv[0, 1]) > dv*(x-uv[0, 0])
            vw.rgb[side], vw.rgb[~side] = pair
        c.ribbon.albedo_contrast = .23
        ev = GPUViewFieldEvaluator(list(reversed(bundle.train_views)), device=CPU)
        net = CurveNetwork3D("boundary", {0: c})
        stats = classify_cole_line_categories(net, bundle, ev, CPU)
        optimize_g4_g5_detail_tiers(net, bundle, ev, CPU)
        return c.ribbon, stats

    def test_d65_reference_values(self):
        colors = torch.tensor([[1., 1., 1.], [0., 0., 0.], [1., 0., 0.]])
        np.testing.assert_allclose(_srgb_to_lab_torch(colors).numpy(),
                                   [[100, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20]], atol=.02)

    def test_stationary_chromatic_boundary(self):
        rib, _ = self.classify([([1., 0., 0.], [0., 1., 0.])] * 6)
        self.assertEqual(rib.cole_grade, G4)
        self.assertGreater(rib.chroma_contrast, 1.)
        self.assertGreaterEqual(rib.photometric_stationarity, .85)

    def test_flash_in_one_view(self):
        rib, stats = self.classify([(1., .4)] + [(.4, .4)]*5)
        self.assertLess(rib.photometric_stationarity, .40)
        self.assertEqual(rib.albedo_contrast, 0.)
        self.assertEqual((rib.cole_grade, rib.detail_subrole), (G5, "SPECULAR_GLINT"))
        self.assertEqual(stats["specular_demoted_to_g5"], 1)

    def test_short_achromatic_boundary(self):
        rib, stats = self.classify([(.50, .44)]*6, length=.04)
        self.assertEqual(rib.chroma_contrast, 0.)
        self.assertGreater(rib.luma_contrast, .04)
        self.assertEqual((rib.cole_grade, rib.detail_subrole), (G5, "MICRO_TEXTURE_SHADING"))
        self.assertEqual(stats["achromatic_speckle_demoted_to_g5"], 1)

    def test_missing_rgb_requires_two_observations(self):
        rib, _ = self.classify([None]*5 + [(.5, .5)])
        self.assertEqual((rib.albedo_contrast, rib.chroma_contrast, rib.luma_contrast), (.23, .23, .23))
        self.assertEqual(rib.photometric_stationarity, 1.)


class TestDetailOptimization(unittest.TestCase):
    def optimize(self, *curves):
        net = CurveNetwork3D("details", {c.curve_id: c for c in curves})
        ev = TrainingField()
        bundle = SimpleNamespace(train_views=ev.views, median_pixel_scale=1.)
        stats = optimize_g4_g5_detail_tiers(net, bundle, ev, CPU)
        return net, stats

    def test_absorption_chaining_anchors_and_unique_shading(self):
        a, duplicate, b = stroke(1, (0, 0), (10, 0)), stroke(2, (1, 1), (9, 1)), stroke(3, (20, 0), (10, 0))
        for c, contrast in zip([a, duplicate, b], [.24, .12, .05]):
            c.ribbon.chroma_contrast = contrast
            c.ribbon.luma_contrast = 2*contrast
            c.ribbon.photometric_stationarity = 3*contrast
        anchor = stroke(4, (20, 0), (26, 0), role="CANONICAL_WINDOW_MUNTIN")
        geometry = anchor.control_points.copy()
        net, stats = self.optimize(a, duplicate, b, anchor, stroke(5, (2, -1), (7, -1), G5),
                                   stroke(6, (2, -6), (15, -6), G5), stroke(7, (30, 8), (32, 8)))
        self.assertEqual((stats["absorbed_parallel_g4"], stats["chained_g4_arcs"], stats["absorbed_duplicate_g5"]),
                         (1, 1, 1))
        self.assertEqual(set(net.curves), {1, 4, 6, 7})
        np.testing.assert_allclose(a.control_points[[0, -1]], [[0, 0, 0], [20, 0, 0]])
        np.testing.assert_array_equal(anchor.control_points, geometry)
        self.assertEqual(anchor.ribbon.detail_subrole, "SEMANTIC_ALBEDO")
        self.assertEqual(net.curves[6].ribbon.detail_subrole, "SHADOW_TERMINATOR")
        self.assertEqual(net.curves[7].ribbon.detail_subrole, "TEXTURE_INDICATION")
        expected = (.24*10 + .12*8 + .05*10)/28
        np.testing.assert_allclose([a.ribbon.chroma_contrast, a.ribbon.luma_contrast,
                                    a.ribbon.photometric_stationarity], expected*np.arange(1, 4))
        self.assertIn(a.curve_id, net.carriers[a.carrier_id].member_curve_ids)

    def test_microgap_with_third_endpoint_protects_hub(self):
        _, stats = self.optimize(stroke(0, (-10, 0), (0, 0)), stroke(1, (2.3, 0), (12, 0)),
                                 stroke(2, (0, 2), (0, 9), G5))
        self.assertEqual(stats["chained_g4_arcs"], 0)

    def test_reject_held_out_inputs_before_processing(self):
        for fn in (classify_cole_line_categories, optimize_g4_g5_detail_tiers):
            for slot in ("train", "primary", "detail"):
                primary, detail, train = TrainingField(), TrainingField(), TrainingField()
                {"train": train, "primary": primary, "detail": detail}[slot].views[0].split = "test"
                with self.subTest(slot=slot, fn=fn.__name__), self.assertRaises(ValueError):
                    fn(CurveNetwork3D("empty"), SimpleNamespace(train_views=train.views), primary, CPU,
                       detail_evaluator=detail)

    def test_svg_subrole_is_optional(self):
        poly = dict(uv=np.array([[1., 2.], [3., 4.]]), cole_category=MATERIAL, cole_grade=G4, p_draw=.6)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            path = export_cole_2008_layered_svg(Path(folder)/"detail.svg",
                                                [dict(poly, detail_subrole="SEMANTIC_ALBEDO"), poly],
                                                10, 10, "fixture", "camera")
            paths = ET.parse(path).findall(".//{*}path")
        self.assertEqual([item.get("data-detail-subrole") for item in paths], ["SEMANTIC_ALBEDO", None])

    def test_package_roundtrip(self):
        c = stroke(4, (0, 0), (12, 0))
        c.ribbon.chroma_contrast, c.ribbon.luma_contrast, c.ribbon.albedo_contrast = .1234, .2345, .3456
        c.ribbon.detail_subrole = "SEMANTIC_ALBEDO"
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            CurveNetwork3D("roundtrip", {4: c}).save_package(folder, include_derived=False)
            saved = CurveNetwork3D.load_package(folder).curves[4].ribbon
        self.assertEqual((saved.chroma_contrast, saved.luma_contrast, saved.albedo_contrast, saved.detail_subrole),
                         (.1234, .2345, .3456, "SEMANTIC_ALBEDO"))


class TestDetailRendering(unittest.TestCase):
    def test_indication_and_glint_across_cameras(self):
        roles = ["TEXTURE_INDICATION"]*12 + ["SEMANTIC_ALBEDO", "SPECULAR_GLINT", "MICRO_TEXTURE_SHADING"]
        curves = {}
        for i, role in enumerate(roles):
            c = stroke(i, (-.12, i*.003), (.12, i*.003), G4 if i < 13 else G5)
            c.pixel_scale = .01
            c.ribbon.detail_subrole = role
            c.ribbon.cole_salience = .91 if i == 2 else .90
            curves[i] = c
        net = CurveNetwork3D("render", curves)
        chains = assemble_stroke_chains(net)
        counts = [len(ch.pts_3d) for ch in chains]
        cues = NetworkSurfaceCues(.01, np.array([0., 0., 1.]), [np.zeros(n) for n in counts],
                                  [np.zeros((n, 3)) for n in counts], [np.ones(n) for n in counts],
                                  [np.zeros(n) for n in counts])
        style = get_npr_style_preset("ligne_claire_cel")
        ids = {ch.curve_ids[0]: ch.chain_id for ch in chains}
        for angle in (0., .13):
            for sparsity in (0., .5):
                plan = evaluate_view_stroke_plan(net, chains, cues, _make_camera_view(angle, poison_rgb=True),
                                                 _DummyHorizonRenderer(.01), _make_flat_geom_buffer(),
                                                 replace(style, g4_indication_sparsity=sparsity))
                drawn = {r.chain_id for r in plan.ribbons_by_category[MATERIAL]}
                self.assertEqual(drawn, {ids[i] for i in (range(13) if sparsity == 0 else [2, 12])})
                self.assertEqual({r.chain_id for r in plan.glint_ribbons}, {ids[13]})

        engraving = get_npr_style_preset("engraving_stipple")
        # Cavity AO provides sufficient darkness even on the bright side.
        for ao in cues.chain_cavity_ao:
            ao.fill(1.)
        dotted = evaluate_view_stroke_plan(net, chains, cues, _make_camera_view(), _DummyHorizonRenderer(.01),
                                           _make_flat_geom_buffer(), engraving)
        self.assertEqual({dot.chain_id for dot in dotted.stipple_dots}, {ids[14]})
