"""H8-A finite support, independent extraction, and drawing ownership."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from vec_spline3d_universal import image_space_line_layer as layer
from vec_spline3d_universal.image_space_selection import StrokePath, select_line_spans
from vec_spline3d_universal.npr_layered_renderer import export_layered_npr_svg
from vec_spline3d_universal.npr_stroke_physics import evaluate_view_stroke_plan, precompute_network_surface_cues
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.schema import CurveNetwork3D


def path(kind, start=5, stop=55, y=20, z=2.):
    uv = np.column_stack([np.arange(start, stop), np.full(stop-start, y)]).astype(float)
    return StrokePath(uv, np.full(len(uv), z), np.tile([0., 1.], (len(uv), 1)),
                      "IS_FLOW_APPEARANCE" if kind == "appearance" else "IS_DEPTH_GEOM",
                      .85, kind == "cliff", kind)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        depth = np.full((48, 64), 2., np.float32)
        n = np.zeros((48, 64, 3), np.float32)
        n[..., 2] = -1.
        self.geom = SimpleNamespace(depth=depth, alpha=np.ones_like(depth), normal_world=n,
                                    depth_jump=np.zeros_like(depth))
        self.cam = SimpleNamespace(width=64, height=48, fx=90., fy=90., cx=32., cy=24.,
                                   w2c=np.eye(4), c2w=np.eye(4), cam_center=np.zeros(3),
                                   view_name="fixture")
        self.rgb = np.zeros_like(n)
        self.rgb[20:] = .85
        self.cfg = layer.ImageSpaceLineConfig(selection_mode="verified", enable_soft_c2l50_detail=False)

    def select(self, paths, mode="verified", energy=None):
        self.stats = {}
        return select_line_spans(paths, self.geom, self.rgb, energy,
                                 replace(self.cfg, selection_mode=mode), self.stats)

    def test_partial_overlap_clips_only_shared_middle_and_never_regrows(self):
        whole, other = path("fold"), path("appearance", 20, 35)
        spans = self.select([whole, other], "competitive")
        self.assertEqual(len(spans), 3)
        self.assertEqual(self.stats["split_paths"], 1)
        self.assertEqual(spans[0].origin.start, 0)
        self.assertEqual(spans[1].origin.stop, len(whole.uv))
        for p in spans[:2]:
            part = slice(p.origin.start, p.origin.stop)
            np.testing.assert_equal(whole.uv[part], p.uv)
            np.testing.assert_equal(whole.depth[part], p.depth)
            self.assertEqual(len(p.direction), len(p.uv))
        st = layer._stroke(self.cam, self.geom, self.rgb, spans, .02)
        x = spans[0].uv[-1, 0] + 2.
        bar = [(np.array([[x, 8.], [x, 33.]]), np.full(2, 2.))]
        self.assertEqual(layer.fuse_image_space_endpoints_to_3d_backbone(st[:1], bar, self.cam,
                                                                        self.geom, self.cfg), 0)

    def test_depth_separation_crossing_and_reversal(self):
        fold, flow = path("fold"), path("appearance")
        self.assertEqual(len(self.select([fold, path("appearance", z=2.14)], "competitive")), 2)
        cross = path("appearance", start=5, stop=42)
        cross.uv = cross.uv[:, ::-1]
        self.assertEqual(len(self.select([fold, cross], "competitive")), 2)
        flow.uv = flow.uv[::-1]
        result = self.select([fold, flow], "competitive")
        self.assertEqual([p.source for p in result], ["appearance"])

    def test_two_distinct_edges_survive_in_a_two_pixel_strip(self):
        self.rgb[22:] = 0
        self.assertEqual(len(self.select([path("fold", y=19.5), path("appearance", y=21.5)],
                                         "competitive")), 2)
        self.rgb[:] = 0
        energy = np.zeros_like(self.geom.depth)
        energy[[20, 22]] = 1.
        self.assertEqual(len(self.select([path("fold"), path("appearance", y=22)],
                                         "competitive", energy)), 2)

    def test_no_unsupported_bridge_and_no_fabricated_coordinates(self):
        self.rgb[:, 22:38] = 0
        spans = self.select([path("appearance")])
        self.assertEqual(len(spans), 2)
        self.assertLess(spans[0].uv[-1, 0], 23)
        self.assertGreater(spans[1].uv[0, 0], 36)
        self.assertGreater(self.stats["unsupported_samples"], 10)

    def test_normal_support_and_strong_depth_discontinuity(self):
        self.assertFalse(self.select([path("fold")]))
        self.geom.normal_world[20:] = [.6, 0., -.8]
        self.assertEqual(len(self.select([path("fold")])), 1)
        self.geom.normal_world[20:] = [0., 0., 1.]
        self.assertFalse(self.select([path("fold")]))
        self.rgb.fill(0)
        self.geom.depth[20:] += .45
        self.assertEqual(len(self.select([path("cliff")])), 1)
        self.assertFalse(self.select([path("cliff", z=2.45)]))

    def test_weak_suggestions_never_veto_structural_lines(self):
        self.geom.normal_world[20:] = [.2, 0., -.98]
        self.assertEqual(len(self.select([path("suggestive")], "expressive")), 1)
        chosen = self.select([path("suggestive"), path("appearance")], "expressive")
        self.assertEqual([x.source for x in chosen], ["appearance"])
        self.rgb.fill(0)
        self.assertFalse(self.select([path("suggestive")], "expressive"))

    def test_narrow_fold_reinforces_only_the_supported_interval(self):
        self.geom.normal_world[20:] = [.6, 0., -.8]
        self.geom.depth[23:] = 2.35  # The outer probe crosses onto another sheet.
        fold, flow = path("fold", 20, 35), path("appearance")
        self.assertEqual(len(self.select([fold])), 1)
        winner, = self.select([fold, flow])
        self.assertEqual(winner.source, "appearance")
        self.assertGreater(winner.geometry_support[22], .7)
        np.testing.assert_equal(winner.geometry_support[[0, -1]], 0.)
        self.assertEqual(self.stats["duplicate_samples"], 15)
        self.rgb.fill(0)
        self.assertFalse(self.select([fold]))

    def test_single_contact_does_not_steal_weight_across_parents(self):
        self.geom.normal_world[20:] = [.6, 0., -.8]
        # The fold tips are each one sample away from one end of the owner.
        # Consecutive indices in a stacked array must not create a common run.
        strokes = self.select([path("fold", 5, 20), path("fold", 35, 50), path("appearance", 20, 35)])
        self.assertEqual(len(strokes), 3)
        self.assertEqual(self.stats["duplicate_samples"], 0)
        np.testing.assert_equal(strokes[-1].geometry_support, 0.)

    def test_welding_does_not_extend_fold_reinforcement(self):
        self.geom.normal_world[20:] = [.6, 0., -.8]
        winner, = self.select([path("fold"), path("appearance")])
        strokes = layer._stroke(self.cam, self.geom, self.rgb, [winner], .02)
        bars = [(np.array([[x, 12.], [x, 28.]]), np.full(2, 2.)) for x in (2., 57.)]
        self.assertEqual(layer.fuse_image_space_endpoints_to_3d_backbone(
            strokes, bars, self.cam, self.geom, self.cfg), 2)
        st, = strokes
        self.assertEqual(len(st.uv), len(st.geometry_support))
        np.testing.assert_equal(st.geometry_support[1:-1], winner.geometry_support)
        np.testing.assert_equal(st.geometry_support[[0, -1]], 0.)

    def test_specular_highlight_never_replaces_verified_crease_ink(self):
        glint = replace(path("specular"), layer="IS_SPECULAR_ACCENT")
        fold = path("fold", 20, 35)
        self.assertEqual([p.source for p in self.select([glint, fold])], ["specular"])
        self.geom.normal_world[20:] = [.6, 0., -.8]
        for pair in ([glint, fold], [fold, glint]):
            winners = self.select(pair)
            self.assertEqual(sorted(p.source for p in winners), ["fold", "specular", "specular"])
            winner, = [p for p in winners if p.source == "fold"]
            np.testing.assert_equal(winner.uv, fold.uv)
            for part in (p for p in winners if p.source == "specular"):
                self.assertTrue(part.uv[-1, 0] < 20 or part.uv[0, 0] >= 35)

    def test_calibration_only_and_no_detector(self):
        with self.assertRaises(ValueError):
            layer.ImageSpaceLineConfig(selection_mode="invalid")
        cfg = replace(self.cfg, enable_soft_c2l50_detail=True, c2l_code_dir="missing_detector")
        output = layer.extract_depth_coupled_image_space_lines(self.cam, self.geom, self.rgb, [], config=cfg)
        self.assertIsNone(output.soft_detail_ink)
        self.assertGreater(len(output.strokes), 0)
        self.assertEqual(output.stats["kept_appearance"], len(output.strokes))
        self.cam.rgb = np.full_like(self.rgb, np.nan)
        self.cam.edge_mask = np.ones_like(self.geom.alpha)
        second = layer.extract_depth_coupled_image_space_lines(self.cam, self.geom, self.rgb, [], config=cfg)
        for a, b in zip(output.strokes, second.strokes):
            np.testing.assert_equal(a.uv, b.uv)
            self.assertEqual(a.origin, b.origin)

    def test_actual_raster_overlap_is_depth_sensitive_and_svg_traces_the_span(self):
        spans = self.select([path("appearance")])
        strokes = layer._stroke(self.cam, self.geom, self.rgb, spans, .02)
        style = get_npr_style_preset("arch_pen_wash")
        net = CurveNetwork3D("fixture")
        alphas, standalone = [], []
        for z in (2., 4.):
            soft = np.ones_like(self.geom.depth)
            result = layer.ImageSpaceLineLayerResult(strokes, None, None, None, {}, soft, z * soft)
            plan = evaluate_view_stroke_plan(net, [], precompute_network_surface_cues(net, []), self.cam,
                                             None, self.geom, style, image_space_result=result)
            rib, = plan.ribbons_by_category["MATERIAL_ALBEDO_EDGE"]
            self.assertTrue(rib.rasterize)
            alphas.append(rib.raster_alpha.copy())
            standalone.append(rib.alpha.copy())
        np.testing.assert_equal(standalone[0], standalone[1])
        np.testing.assert_allclose(alphas[0], .52 * alphas[1], rtol=1.e-5)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            svg = export_layered_npr_svg(Path(tmp) / "test.svg", plan, style, allowed_root=Path(tmp))
            item = ET.parse(svg).find(".//*[@data-parent='0']")
            self.assertAlmostEqual(float(item.get("fill-opacity")), np.mean(standalone[1]), places=3)
            self.assertEqual(item.get("data-kind"), "appearance")
            self.assertEqual(item.get("data-span"), "0 50")


if __name__ == "__main__":
    unittest.main()
