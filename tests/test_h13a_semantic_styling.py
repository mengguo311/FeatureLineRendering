"""Small analytic fixtures for semantic selection and image-space ownership."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from vec_spline3d_universal.boundary_ownership import boundary_ownership, boundary_ribbons, interior_ribbons, solve_width
from vec_spline3d_universal.detail_ink_calibration import calibrate_detail
from vec_spline3d_universal.detail_surfel_projection import DetailSurfelProjector
from vec_spline3d_universal.image_space_line_layer import ImageSpaceLineLayerResult, ImageSpaceStroke2D
from vec_spline3d_universal.npr_layered_renderer import export_layered_npr_svg, render_plan_ink
from vec_spline3d_universal.npr_stroke_physics import (
    NetworkSurfaceCues, ViewStrokePlan, VisibleStrokeRibbon, assemble_stroke_chains, evaluate_view_stroke_plan)
from vec_spline3d_universal.npr_style_spec import (
    H13_SHOWCASE_PRESET_ORDER, LevelStrokeRule, PersonalizedNPRStyleSpec, get_npr_style_preset)
from vec_spline3d_universal.schema import CurveNetwork3D, ParametricCurvePrimitive, RibbonGeometry
from vec_spline3d_universal.soft_ink_vectorizer import vectorize_soft_detail_ink


def camera():
    return SimpleNamespace(view_name="held", width=128, height=128, fx=128., fy=128., cx=64., cy=64.,
                           w2c=np.eye(4), c2w=np.eye(4), cam_center=np.zeros(3))


def geometry():
    a = np.zeros((128, 128), np.float32)
    a[14:110, 14:110] = 1.
    a[30:48, 30:48] = 0.
    a[40:42, 80:82] = 0.
    a[72:74, 110:124] = 1.
    return SimpleNamespace(depth=np.full_like(a, 2.), alpha=a)


class Visibility:
    def __init__(self, hidden):
        self.hidden = hidden

    def compute_point_occlusion_and_ndotv(self, pts, view, geom, normals):
        return np.full(len(pts), self.hidden), np.ones(len(pts))


def plan(style, *, hidden=False, category="SHARP_CREASE", detail=None, geom=None):
    ctrl = np.column_stack((np.linspace(-.55, .55, 4), np.zeros(4), np.full(4, 2.)))
    curve = ParametricCurvePrimitive(
        1, "CUBIC_BSPLINE_3D", ctrl, np.repeat([0., 1.], 4), 3, role="H12_OBSERVED",
        confidence=.85, pixel_scale=.01, ribbon=RibbonGeometry(
            "DIHEDRAL_CREASE", np.tile([0., 0., -1.], (4, 1)), cole_category=category, cole_salience=.95))
    net = CurveNetwork3D("analytic", curves={1: curve}, metadata={"median_pixel_scale": .01})
    chains = assemble_stroke_chains(net)
    n = len(chains[0].pts_3d)
    cues = NetworkSurfaceCues(.01, np.array([0., 1., 0.]), [np.zeros(n)], [np.full((n, 3), .2)],
                              [np.full(n, .5)], [np.zeros(n)])
    return evaluate_view_stroke_plan(net, chains, cues, camera(), Visibility(hidden), geom or geometry(), style,
                                     image_space_result=detail)


def detail_layer():
    ink = np.zeros((128, 128), np.float32)
    ink[64, 24:104] = .95
    points = np.column_stack((np.arange(24, 104), np.full(80, 64.)))
    z = np.full(80, 2.)
    xyz = np.column_stack(((points-64)/64, z))
    strokes = [ImageSpaceStroke2D(i, name, "", points, z, xyz, xyz*0, xyz*0, .98, .5)
               for i, name in enumerate(("IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE", "IS_SPECULAR_ACCENT"))]
    return ImageSpaceLineLayerResult(strokes, geometry().alpha > .5, ink*0, ink*0, {},
                                     soft_detail_ink=ink, soft_detail_depth=geometry().depth,
                                     detail_kind={"photo_step": ink}, specular_gain=np.ones_like(ink))


class SemanticStyling(unittest.TestCase):
    def test_projection(self):
        names = ("crease", "valley", "groove", "albedo", "contour")
        field = SimpleNamespace(p_med=.01, position_xyz=[[0., 0., 2.], [0., 0., 4.]],
                                edge_tangent_xyz=[[1., 0., 0.]]*2, support_ratio=np.ones(2),
                                tangent_coherence=np.ones(2), is_junction=np.zeros(2, bool),
                                **{k: [i/5, 1.] for i, k in enumerate(names)})
        projector = DetailSurfelProjector(field)
        strength, axis = projector.project(camera(), geometry())
        a, b, channels = projector.project(camera(), geometry(), return_channels=True)
        np.testing.assert_array_equal(strength, a)
        np.testing.assert_array_equal(axis, b)
        self.assertEqual(set(channels), set(names))
        for i, name in enumerate(names):
            m = channels[name]
            self.assertEqual(m.dtype, np.float32)
            self.assertEqual(m.shape, strength.shape)
            self.assertAlmostEqual(m[64, 64], i/5)
            self.assertEqual(m[0, 0], 0.)

    def test_kind_selection(self):
        style = get_npr_style_preset("technical_cad_xray")
        ink = detail_layer().soft_detail_ink
        for kind in style.detail_kind_rules:
            style.detail_kind_rules[kind] = LevelStrokeRule(width_px=4., min_width_px=2., max_width_px=3.)
            def trace(**kwargs):
                return vectorize_soft_detail_ink(ink, oriented=True, style_spec=style, detail_kind={kind: ink},
                                                  surface_sign=-np.ones_like(ink), paper_rgb=style.paper_rgb, **kwargs)
            rib, = trace()
            self.assertEqual(rib.physical_kind, kind)
            self.assertEqual(rib.surface_sign, -1.)
            self.assertEqual(rib.cole_category, "SHARP_CREASE" if kind.startswith("geom") else "MATERIAL_ALBEDO_EDGE")
            self.assertEqual(rib.artistic_width_px.max(), 3.)
            self.assertLess(np.median(rib.measured_width_px), 2.)
            if kind == "photo_step":
                persistent, = trace(surfel_channels={"valley": .55*ink})
                self.assertEqual(persistent.physical_kind, "geom_valley")
            for rule in (LevelStrokeRule(action="DROP"), LevelStrokeRule(enabled=False),
                         LevelStrokeRule(action="CONVERT_TO_TONE"), LevelStrokeRule(min_chain_length_px=150.)):
                style.detail_kind_rules[kind] = rule
                self.assertFalse(trace())
            style.detail_kind_rules[kind] = LevelStrokeRule()

    def test_exclusion_and_no_ink_fallback(self):
        style = get_npr_style_preset("minimal_graphic")
        layer = detail_layer()
        for category in ("SHADING_DETAIL_LINE", "MATERIAL_ALBEDO_EDGE", "RIDGE_VALLEY_SUGGESTIVE"):
            style.level_rules[category].enabled = True  # DROP alone must suffice.
            result = plan(style, category=category, detail=layer)
            self.assertFalse(result.ribbons_by_category[category])
            self.assertFalse(result.soft_detail_ribbons or result.glint_ribbons or result.stipple_dots)
            self.assertEqual(result.image_space_ribbon_count, 0)
            self.assertTrue(np.all(render_plan_ink(result)[64, 30:95] == 1.))
            root = self.export(result, style)
            self.assertFalse([g for g in root.findall(".//{*}g") if g.get("id").startswith(("C4", "C5", "C6", "L"))
                              and g.findall(".//{*}path")])

    def test_arbitrate_only_selected_ink(self):
        style = get_npr_style_preset("technical_cad_xray")
        style.detail_kind_rules["photo_step"].enabled = False
        layer = detail_layer()
        result = plan(style, detail=layer)
        self.assertFalse(result.soft_detail_ribbons)
        self.assertEqual(len(result.ribbons_by_category["RIDGE_VALLEY_SUGGESTIVE"]), 1)
        style.detail_kind_rules["photo_step"].enabled = True
        chosen = plan(style, detail=layer)
        self.assertTrue(chosen.soft_detail_ribbons)
        self.assertFalse(chosen.ribbons_by_category["RIDGE_VALLEY_SUGGESTIVE"])

    def test_alpha_ownership(self):
        geom = geometry()
        geom.depth[52:88, 55:80] = 1.
        owner = boundary_ownership(camera(), geom)
        self.assertEqual(owner.classify(14, 60), "EXTERIOR")
        self.assertEqual(owner.classify(29, 37), "HOLE")
        self.assertEqual(owner.classify(55, 60), "INTERIOR")
        self.assertFalse(owner.hole_bg[40, 80])
        self.assertLess(owner.outward_n2d[60, 14, 0], -.99)
        self.assertEqual(owner.body_thickness_px[72, 116], 2.)
        style = get_npr_style_preset("minimal_graphic")
        rims = list(boundary_ribbons(owner, geom.depth, style, 1.))
        self.assertEqual({r.boundary_role for r in rims}, {"EXTERIOR", "HOLE"})
        self.assertLess(min(r.uv[:, 0].min() for r in rims), 12.)
        rule = style.level_rules["EXTERIOR_SILHOUETTE"]
        for hole, fraction in ((True, .30), (False, .42)):
            width, shift = solve_width(7.4, 2.2, np.array([3., 24.]), np.array([2., 24.]), rule, hole)
            self.assertLessEqual(width[0]/2+shift[0], 3.*fraction+1e-6)
            self.assertLess(width[0], width[1])
            self.assertGreater(shift[1], 0.)

    def test_crowded_clearance_and_macro_width(self):
        geom = geometry()
        geom.alpha.fill(0.)
        for x in range(12, 64, 7):
            geom.alpha[12:112, x:x+5] = 1.
        geom.alpha[12:112, 85:105] = 1.
        owner = boundary_ownership(camera(), geom)
        self.assertGreater(owner.crowding[64, 40], .25)
        self.assertLess(owner.crowding[64, 85], .18)
        for name in ("minimal_graphic", "technical_cad_xray"):
            style = get_npr_style_preset(name)
            rule = style.level_rules["EXTERIOR_SILHOUETTE"]
            ribbons = list(boundary_ribbons(owner, geom.depth, style, 1.))
            narrow = next(r for r in ribbons if 40 < r.uv[:, 0].mean() < 45)
            broad = max(ribbons, key=lambda r: r.uv[:, 0].mean())
            self.assertAlmostEqual(np.median(broad.width_px), rule.width_px, places=5)
            self.assertEqual(np.median(broad.body_thickness_px), 20.)
            mid = np.abs(narrow.uv[:, 1]-64.) < 10.
            self.assertLess(narrow.width_px[mid].max(), min(2.2, rule.width_px))
            self.assertGreaterEqual(narrow.width_px[mid].min(), 1.15 if name == "minimal_graphic" else .35)
            self.assertEqual(len(narrow.body_thickness_px), len(narrow.uv))

    def test_micro_island_width(self):
        geom = geometry()
        geom.alpha.fill(0.)
        geom.alpha[50:56, 50:57] = 1.
        owner = boundary_ownership(camera(), geom)
        style = get_npr_style_preset("minimal_graphic")
        ring, = boundary_ribbons(owner, geom.depth, style, 1.)
        self.assertTrue(ring.is_closed)
        self.assertLessEqual(ring.width_px.max(), 2.2+1e-6)

    def test_peripheral_components_and_notches(self):
        geom = geometry()
        geom.alpha.fill(1.)
        geom.depth[2:12, 1:11] = 1.
        def classify():
            return boundary_ownership(camera(), geom, core=geom.depth < 1.5)
        self.assertTrue(classify().fg[6, 5])  # only component
        geom.depth[30:85, 35:90] = 1.
        owner = classify()
        self.assertFalse(owner.fg[6, 5])
        self.assertTrue(owner.fg[50, 50])
        geom.depth[:85, 35:] = 1.
        geom.depth[:8, 72:82] = 2.
        owner = classify()
        self.assertTrue(owner.ext_bg[0, 0])
        self.assertFalse(owner.ext_bg[0, 75] or owner.hole_bg[0, 75])

    def test_open_end_taper_and_stub_rejection(self):
        geom = geometry()
        geom.alpha.fill(1.)
        geom.depth[:115, 30:95] = 1.
        owner = boundary_ownership(camera(), geom, core=geom.depth < 1.5)
        owner.exterior_confidence.fill(0.)
        owner.exterior_confidence[4:96, 30] = 1.
        owner.exterior_confidence[45:47, 30] = .2  # two missing depth samples
        owner.exterior_confidence[40:61, 94] = 1.  # isolated short blip
        for name in ("minimal_graphic", "technical_cad_xray"):
            style = get_npr_style_preset(name)
            ribbon, = boundary_ribbons(owner, geom.depth, style, 1.)
            self.assertFalse(ribbon.is_closed)
            order = np.argsort(ribbon.uv[:, 1])
            widths = ribbon.width_px[order]
            exterior = style.level_rules["EXTERIOR_SILHOUETTE"].width_px
            c2 = style.level_rules["OCCLUDING_CONTOUR"].width_px
            self.assertAlmostEqual(widths[0], exterior, places=5)  # cropped
            self.assertAlmostEqual(widths[len(widths)//2], exterior, places=5)
            self.assertAlmostEqual(widths[-1], max(c2, .30*exterior), places=5)
            self.assertTrue(np.all(np.diff(widths[-24:]) <= 1e-6))
            self.assertLess(np.abs(np.diff(widths)).max(), .4)
            self.assertAlmostEqual(ribbon.uv[order[-1], 0], 29.5)

    def test_opaque_backdrop_ribbons(self):
        style = get_npr_style_preset("technical_cad_xray")
        geom = geometry()
        geom.alpha.fill(1.)
        geom.depth[12:40, 20:108] = 1.
        layer = detail_layer()
        # The core includes the test line at y=64, but the support plane does not.
        layer.fg_core_mask[:] = True
        result = plan(style, geom=geom, detail=layer)
        self.assertTrue(result.ribbons_by_category["EXTERIOR_SILHOUETTE"])
        self.assertFalse(result.ribbons_by_category["SHARP_CREASE"])
        self.assertFalse(result.soft_detail_ribbons)
        self.assertEqual(result.image_space_ribbon_count, 0)
        self.assertTrue(plan(style, hidden=True, geom=geom, detail=layer).xray_ribbons)
        geom.depth[40:90, 20:108] = 1.
        supported = plan(style, geom=geom, detail=layer)
        self.assertTrue(supported.ribbons_by_category["SHARP_CREASE"])
        self.assertTrue(supported.soft_detail_ribbons)

    def test_opaque_mask(self):
        geom = geometry()
        geom.alpha.fill(1.)
        geom.depth[10:100, 25:95] = 1.2
        geom.depth[30:70, 45:75] = 1.
        def core(pts, **kwargs):
            return pts[:, 2] < 1.5
        owner = boundary_ownership(camera(), geom, SimpleNamespace(is_in_foreground_core=core))
        self.assertFalse(owner.isolated)
        self.assertEqual(owner.classify(25, 45), "EXTERIOR")
        self.assertEqual(owner.classify(45, 45), "INTERIOR")
        self.assertFalse(owner.fg[105, 50])
        self.assertFalse(owner.exterior_confidence[:4].any())

        style = get_npr_style_preset("minimal_graphic")
        contours = list(interior_ribbons(owner, geom.depth, None, owner.fg_dt < 3, style, 1.))
        self.assertTrue(contours)
        for ribbon in contours:
            self.assertEqual(ribbon.boundary_role, "INTERIOR")
            self.assertEqual(ribbon.cole_category, "OCCLUDING_CONTOUR")
        geom.depth[:, :45] = 1.2
        cropped = boundary_ownership(camera(), geom, SimpleNamespace(is_in_foreground_core=core))
        for ribbon in boundary_ribbons(cropped, geom.depth, style, 1.):
            self.assertTrue(np.all((ribbon.uv >= 4) & (ribbon.uv <= 123)))

    def test_gap_clearance(self):
        geom = geometry()
        geom.alpha[14:95, 57:61] = 0.
        owner = boundary_ownership(camera(), geom)
        self.assertEqual(owner.gap_clearance_px[71, 56], 4.)
        self.assertEqual(owner.gap_clearance_px[71, 61], 4.)
        rule = get_npr_style_preset("minimal_graphic")
        ribbons = list(boundary_ribbons(owner, geom.depth, rule, 1.))
        left = []
        right = []
        for r in ribbons:
            x, y = r.uv.T
            left.extend((x + .5*r.width_px)[(y == 71) & (x < 58.5)])
            right.extend((x - .5*r.width_px)[(y == 71) & (x > 58.5)])
        self.assertGreaterEqual(min(right)-max(left), .16*4.-1e-5)

    def test_exact_width_coverage(self):
        for width in (.4, 8.):
            ink = VisibleStrokeRibbon(
                1, "SHARP_CREASE", "PRIMARY", "SHARP_CREASE", np.array([[8., 30.], [54., 30.]]),
                np.full(2, width), np.zeros((2, 3)), np.ones(2), np.ones(2))
            result = ViewStrokePlan("analytic", "held", "exact", 64, 64, exact_vector_width=True,
                                    ribbons_by_category={"SHARP_CREASE": [ink]})
            observed = (1.-render_plan_ink(result)[:, 30, 0]).sum()
            self.assertAlmostEqual(observed, max(.5, width), delta=.11)

    def test_disabled_category_dominates_detail_override(self):
        style = get_npr_style_preset("technical_cad_xray")
        style.level_rules["MATERIAL_ALBEDO_EDGE"].action = "CONVERT_TO_FILL_BOUNDARY"
        result = plan(style, detail=detail_layer())
        self.assertFalse(result.soft_detail_ribbons)
        self.assertFalse(result.ribbons_by_category["MATERIAL_ALBEDO_EDGE"])
        self.assertFalse(self.export(result, style).findall(".//{*}path[@data-physical-kind='photo_step']"))

    def test_contrast(self):
        rgb = np.array([[.76, .92, 1.]], np.float32)
        args = (np.ones(1), np.ones(1), np.zeros(1), rgb, np.ones(1))
        legacy = calibrate_detail(*args)
        for a, b in zip(legacy, calibrate_detail(*args, paper_rgb=(1., 1., 1.))):
            np.testing.assert_array_equal(a, b)
        target, alpha, _ = calibrate_detail(*args, paper_rgb=(.055, .115, .215))
        self.assertGreater(target[0], .6)
        self.assertGreater(alpha[0], .8)

    def test_hidden_spline(self):
        style = get_npr_style_preset("technical_cad_xray")
        hidden = plan(style, hidden=True)
        self.assertGreater(len(hidden.xray_ribbons), 1)
        self.assertTrue(all(r.layer_tag == "XRAY_CANONICAL" for r in hidden.xray_ribbons))
        style.xray_min_confidence = .9
        self.assertFalse(plan(style, hidden=True).xray_ribbons)
        style.xray_min_confidence = .5
        style.level_rules["SHARP_CREASE"].enabled = False
        self.assertFalse(plan(style, hidden=True).xray_ribbons)

    def export(self, result, style):
        with tempfile.TemporaryDirectory() as tmp:
            file = export_layered_npr_svg(Path(tmp)/"test.svg", result, style, allowed_root=tmp)
            return ET.parse(file).getroot()

    def test_vector_and_schema(self):
        for name in H13_SHOWCASE_PRESET_ORDER:
            style = get_npr_style_preset(name)
            doc = json.loads(json.dumps(style.to_dict()))
            restored = PersonalizedNPRStyleSpec.from_dict(doc)
            self.assertEqual(json.loads(json.dumps(restored.to_dict())), doc)
            result = plan(restored, detail=detail_layer())
            self.assertTrue(result.exact_vector_width)
            root = self.export(result, restored)
            self.assertFalse(root.findall(".//{*}image"))
            self.assertTrue(root.findall(".//{*}path[@data-boundary-role='EXTERIOR']"))
            if name == "technical_cad_xray":
                self.assertTrue(root.findall(".//{*}path[@data-physical-kind='photo_step']"))
        with self.assertRaises(ValueError):
            LevelStrokeRule(action="INVALID")
