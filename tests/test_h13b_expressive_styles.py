"""H13-B analytic plates, signed routing, pressure dynamics and independent raster parity."""
from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from scripts.run_h13b_audit import compare, raster, OUT
if __package__:
    from .test_h13a_semantic_styling import camera, detail_layer, geometry, plan
else:
    from test_h13a_semantic_styling import camera, detail_layer, geometry, plan
from vec_spline3d_universal.boundary_ownership import boundary_ownership
from vec_spline3d_universal.calligraphy_brush import (
    apply_calligraphy_brush, merge_perceptual_ribbons, split_flying_white_bristles)
from vec_spline3d_universal.npr_layered_renderer import (
    export_layered_npr_svg, render_personalized_npr_from_plan)
from vec_spline3d_universal.npr_stroke_physics import (
    VisibleStrokeRibbon, ViewStrokePlan, _architectural_run, _key_light_world_dir)
from vec_spline3d_universal.npr_style_spec import (
    H13_PORTFOLIO_PRESET_ORDER, PersonalizedNPRStyleSpec, get_npr_style_preset as preset)
from vec_spline3d_universal.surface_paint_plan import (
    _absorb_tiny_labels, _edge_safe_rgb, build_surface_paint_plan, polygon_regions, NPRCompositionPlan, surface_lighting)


def fixture():
    y, x = np.mgrid[:320, :400].astype(np.float32)
    mask = ((x-200)**2/176**2+(y-160)**2/141**2 < 1) & ((x-175)**2+(y-170)**2 > 31**2)
    light = (x-100)/280
    normals = np.stack((np.sqrt(np.maximum(0., 1-light**2)), y*0, -light), axis=2)
    colors = np.stack((.2+.6*(x > 190), .18+y/500, .4+.2*(x < 190)), axis=2)
    return (SimpleNamespace(fg=mask), SimpleNamespace(depth=2.+.001*y, normal_world=normals, dc_rgb=colors),
            light)


def line(start=0, end=100, depth=2., vertical=False):
    n = abs(end-start)+1
    uv = np.column_stack((np.linspace(start, end, n), np.zeros(n)))
    if vertical:
        uv = uv[:, ::-1]
    return VisibleStrokeRibbon(1, "EXTERIOR_SILHOUETTE", "PRIMARY", "C1", uv,
                               np.full(n, 6.), np.zeros((n, 3)), np.ones(n), np.full(n, depth))


class GraphicSurfaces(unittest.TestCase):
    def test_schema_and_order(self):
        self.assertEqual(H13_PORTFOLIO_PRESET_ORDER, (
            "minimal_graphic", "noir_ink", "american_comic_halftone", "ligne_claire_flat",
            "swiss_risograph", "technical_cad_xray", "arch_pen_wash_v2"))
        for name in H13_PORTFOLIO_PRESET_ORDER:
            style = preset(name)
            self.assertEqual(style.render_mode, "vector_strict")
            style.light_space = "world"
            style.noir_shadow_target_frac = .46
            style.cel_palette_colors = 4
            style.riso_offset_px = (-3., 4.)
            style.riso_ink_a_rgb = (.37, .6, .2)
            style.riso_ink_b_rgb = (.07, .11, .43)
            doc = json.loads(json.dumps(style.to_dict()))
            self.assertEqual(doc, json.loads(json.dumps(PersonalizedNPRStyleSpec.from_dict(doc).to_dict())))
        legacy = PersonalizedNPRStyleSpec.from_dict({"name": "old"})
        self.assertEqual((legacy.render_mode, legacy.light_space, legacy.surface_paint_mode),
                         ("legacy_h12", "camera", "none"))
        for k, v in (("light_space", "bad"), ("cel_palette_colors", 0), ("riso_offset_px", [1.])):
            with self.assertRaises(ValueError):
                PersonalizedNPRStyleSpec.from_dict({"name": "invalid", k: v})

    def test_low_relief_and_thin_paint_support(self):
        geom = geometry()
        geom.alpha.fill(1.)
        geom.depth[30:76, 36:84] = 1.5
        geom.depth[76:94, 36:84] = 1.98
        geom.depth[88, 84:115] = 1.98
        subject = geom.depth < 2.
        geom.dc_rgb = np.ones((*subject.shape, 3), np.float32)
        geom.dc_rgb[subject] = (.54, .24, .18)
        owner = boundary_ownership(camera(), geom, core=np.ones_like(subject))
        self.assertFalse(owner.fg[88, 108])
        self.assertTrue(owner.paint_fg[subject].all())
        self.assertFalse(owner.paint_fg[:24].any())
        self.assertEqual(owner.paint_bg_dt[88, 108], 0.)
        self.assertGreater(owner.paint_bg_dt[0, 0], 20.)
        geom.alpha[:] = subject
        geom.alpha[88, 84:115] = .43
        geom.alpha[50, 60] = 0.
        isolated = boundary_ownership(camera(), geom)
        self.assertTrue(isolated.paint_fg[subject].all())

    def test_local_island_majority_and_no_bleed(self):
        labels = np.zeros((80, 80), np.int32)
        labels[12:28, 12:28] = 1
        labels[19, 19] = 2
        labels[15:18, 15:18] = 3
        fg = np.zeros_like(labels, bool)
        fg[5:-5, 5:-5] = True
        voted = _absorb_tiny_labels(labels, fg, 6)
        self.assertEqual(voted[19, 19], 1)
        self.assertTrue((voted[15:18, 15:18] == 3).all())
        rgb = np.full((80, 80, 3), .1, np.float32)
        rgb[15:19, 15:19] = (.96, .04, .04)
        rgb[~fg] = 1.
        filtered = _edge_safe_rgb(rgb, fg)
        rgb[~fg] = -2.
        np.testing.assert_array_equal(filtered[fg], _edge_safe_rgb(rgb, fg)[fg])
        np.testing.assert_allclose(filtered[5, 5:-5], .1, atol=1e-6)
        geom = SimpleNamespace(dc_rgb=rgb, depth=np.ones_like(labels, np.float32))
        for name in ("ligne_claire_flat", "american_comic"):
            surface = build_surface_paint_plan(preset(name), geom, SimpleNamespace(fg=fg), geom.depth)
            self.assertTrue(any(p.fill_rgb[0] > .72 and p.fill_rgb[1] < .4 and
                                cv2.pointPolygonTest(p.rings[0], (17., 17.), False) >= 0
                                for p in surface.shapes if p.layer_id in ("CEL_COLOR", "COMIC_COLOR")))

    def test_indigo_transition(self):
        owner, geom, light = fixture()
        style = preset("swiss_risograph")
        surface = build_surface_paint_plan(style, geom, owner, light)
        self.assertTrue(all(s.clip_to_fg for s in surface.shapes))
        covered = np.zeros(light.shape, np.uint8)
        for rings in ([s.rings for s in surface.shapes if s.layer_id == "INDIGO"] +
                      [s.rings for s in surface.halftones]):
            cv2.fillPoly(covered, [np.rint(r).astype(np.int32) for r in rings], 1)
        transition = (light >= .08) & (light <= .12) & (cv2.erode(owner.fg.astype(np.uint8), None) > 0)
        self.assertTrue(transition.any())
        self.assertTrue(covered[transition].all())

    def test_comic_layers_and_registration(self):
        owner, geom, light = fixture()
        spec = preset("comic_halftone")
        self.assertEqual(spec.name, preset("american_comic").name)
        self.assertEqual(spec.surface_paint_mode, "comic_halftone")
        surface = build_surface_paint_plan(spec, geom, owner, light)
        self.assertEqual(surface.halftone_count, 2)
        mid, deep = surface.halftones
        self.assertEqual((mid.dot_radius_px, deep.dot_radius_px), (1.45, 2.25))
        for screen in (mid, deep):
            self.assertEqual((screen.angle_deg, screen.dot_spacing_px, screen.offset_xy), (45., 6.2, (0., 0.)))
        self.assertTrue(.10 <= surface.shadow_fg_fraction <= .22)
        self.assertTrue({"COMIC_BLACK_CORE", "COMIC_COLOR", "COMIC_HIGHLIGHT"} <=
                        {s.layer_id for s in surface.shapes})
        self.assertGreater(len({s.fill_rgb for s in surface.shapes if s.layer_id == "COMIC_COLOR"}), 3)

    def test_holes_and_filtering(self):
        mask = np.zeros((128, 128), bool)
        mask[10:120, 10:120] = True
        mask[30:90, 30:90] = False
        mask[60:63, 60:63] = True
        region, = polygon_regions(mask)
        self.assertEqual(len(region), 2)
        self.assertTrue(all(len(r) >= 4 and r.dtype.kind == "f" for r in region))

    def test_world_lighting(self):
        view = camera()
        up = np.array([0., 1., 0.])
        def direction(space):
            return _key_light_world_dir(view, -35., 30., space, up)
        world, cam = direction("world"), direction("camera")
        view.w2c[:3, :3] = np.diag([-1., 1., -1.])
        np.testing.assert_allclose(world, direction("world"))
        self.assertAlmostEqual(world @ up, .5)
        self.assertFalse(np.allclose(cam, direction("camera")))
        owner, geom, light = fixture()
        computed = surface_lighting(geom, owner.fg, [0., 0., -1.], .5)
        self.assertAlmostEqual(computed[120, 240], light[120, 240], places=3)

    def test_watercolor_pigment_and_sumi_paper(self):
        owner, geom, light = fixture()
        geom.dc_rgb[:, :200] = (.94, .66, .10)
        geom.dc_rgb[:, 200:] = (.20, .75, .10)
        arch = preset("arch_pen_wash_v2")
        wash = build_surface_paint_plan(arch, geom, owner, light)
        colors = [s for s in wash.shapes if s.layer_id == "ARCH_WASH"]
        # The lift retains 74% of the channel spread, up to Lab rounding.
        self.assertAlmostEqual(max(np.ptp(s.fill_rgb) for s in colors),
                               (.94-.10)*.74*arch.wash_saturation, delta=.03)
        self.assertEqual({s.fill_opacity for s in colors}, {.62})
        self.assertEqual({s.fill_opacity for s in wash.shapes if s.layer_id == "COOL_SHADE"}, {.14})

        sumi = preset("sumi_e_brush")
        surface = build_surface_paint_plan(sumi, geom, owner, light)
        self.assertEqual({(s.layer_id, s.fill_opacity) for s in surface.shapes},
                         {("SUMI_0", .14), ("SUMI_1", .32)})
        self.assertTrue(all(np.ptp(s.fill_rgb) < .02 for s in surface.shapes))
        strokes = ViewStrokePlan("analytic", "pose", sumi.name, 400, 320, paper_rgb=sumi.paper_rgb,
                                 expressive_mode=True, exact_vector_width=True, vector_strict=True)
        rendered = render_personalized_npr_from_plan(np.zeros_like(geom.dc_rgb, dtype=np.float32),
                                                     NPRCompositionPlan(strokes, surface), .01)
        paper = np.rint(np.array(sumi.paper_rgb)*255)
        untouched = np.all(np.rint(rendered[owner.fg]*255) == paper, axis=1)
        self.assertGreaterEqual(untouched.mean(), .5)
        self.assertLess(untouched.mean(), .85)
        self.assertFalse(sumi.detail_kind_rules["photo_step"].draws_line)
        for cat, length in (("SHARP_CREASE", 18.), ("RIDGE_VALLEY_SUGGESTIVE", 20.),
                            ("MATERIAL_ALBEDO_EDGE", 24.)):
            self.assertEqual(sumi.level_rules[cat].min_chain_length_px, length)

    def test_seams_do_not_expose_paper(self):
        owner, geom, light = fixture()
        # Both pigments have little blue. Paper showing at the join produces
        # a blue spike, even when the red and green channels interpolate.
        geom.dc_rgb[:, :200] = (.94, .66, .10)
        geom.dc_rgb[:, 200:] = (.20, .75, .10)
        OUT.mkdir(parents=True, exist_ok=True)
        for name in ("ligne_claire_flat", "arch_pen_wash_v2"):
            spec = preset(name)
            surface = build_surface_paint_plan(spec, geom, owner, np.full_like(light, .5))
            strokes = ViewStrokePlan("analytic", "pose", name, 400, 320, paper_rgb=spec.paper_rgb,
                                     expressive_mode=True, exact_vector_width=True, vector_strict=True)
            composition = NPRCompositionPlan(strokes, surface)
            pixels = render_personalized_npr_from_plan(np.zeros_like(geom.dc_rgb, dtype=np.float32),
                                                       composition, .01, supersample=3)
            with self.subTest(style=name), tempfile.TemporaryDirectory(dir=OUT) as directory:
                dest = export_layered_npr_svg(Path(directory)/"seam.svg", composition, spec, allowed_root=directory)
                svg, _ = raster(dest)
                for rgb in (pixels, np.asarray(svg)/255.):
                    band = rgb[70:110, 170:230]
                    self.assertGreater(np.ptp(band[..., 0]), .25)
                    self.assertLess(band[..., 2].max(), .60 if name == "arch_pen_wash_v2" else .25)
                    np.testing.assert_allclose(rgb[170, 175], spec.paper_rgb, atol=1/255)

    def test_all_vector_surfaces_and_parity(self):
        owner, geom, light = fixture()
        OUT.mkdir(parents=True, exist_ok=True)
        for name in H13_PORTFOLIO_PRESET_ORDER:
            spec = preset(name)
            if spec.surface_paint_mode == "none":
                continue
            with self.subTest(style=name), tempfile.TemporaryDirectory(dir=OUT) as directory:
                surface = build_surface_paint_plan(spec, geom, owner, light, .5)
                self.assertGreater(surface.region_count, 0)
                for shape in surface.shapes:
                    self.assertTrue(all(len(r) >= 3 and np.isfinite(r).all() for r in shape.rings))
                if name == "noir_ink":
                    self.assertTrue(.28 <= surface.shadow_fg_fraction <= .52)
                    self.assertFalse(surface.shadow_mask[~owner.fg].any())
                if name == "swiss_risograph":
                    self.assertEqual({s.fill_rgb for s in surface.shapes}, {spec.riso_ink_a_rgb, spec.riso_ink_b_rgb})
                    self.assertEqual(surface.halftones[0].ink_rgb, spec.riso_ink_b_rgb)
                    self.assertEqual(surface.shapes[0].offset_xy, (1.1, -.8))
                strokes = ViewStrokePlan("analytic", "pose", name, 400, 320, paper_rgb=spec.paper_rgb,
                                         expressive_mode=True, exact_vector_width=True, vector_strict=True)
                composition = NPRCompositionPlan(strokes, surface)
                background = np.zeros((320, 400, 3), np.float32)
                a = render_personalized_npr_from_plan(background, composition, .01)
                dest = export_layered_npr_svg(Path(directory)/"plate.svg", composition, spec,
                                              allowed_root=directory, svg_mode="hybrid_raster")
                b, images = raster(dest)
                self.assertEqual(images, 0)
                tree = ET.parse(dest)
                self.assertTrue(tree.findall(".//{*}path[@fill-rule='evenodd']"))
                if name in ("ligne_claire_flat", "arch_pen_wash_v2"):
                    base = surface.shapes[0]
                    self.assertIs(base.rings, surface.fg_clip_rings)
                    self.assertEqual(base.layer_id, "PALETTE_BASE")
                    palette = tree.find(".//{*}g[@id='SURFACE_PAINT']/{*}g")
                    self.assertEqual(palette.get("clip-path"), "url(#FOREGROUND)")
                    self.assertAlmostEqual(float(palette.get("opacity")), base.fill_opacity, delta=1/255)
                    self.assertEqual(palette[0].get("data-layer"), "PALETTE_BASE")
                    self.assertEqual(len(palette[0]), 1)
                    self.assertEqual(palette[0][0].get("d"), tree.find(".//{*}clipPath/{*}path").get("d"))
                    self.assertIn(palette[0][0].get("fill"), {p.get("fill") for p in palette[1]})
                    for island in palette[1]:
                        self.assertEqual(island.get("stroke"), island.get("fill"))
                        self.assertAlmostEqual(float(island.get("stroke-width")), .9*.5)
                        self.assertEqual(island.get("stroke-linejoin"), "round")
                if name == "swiss_risograph":
                    self.assertGreater(len(tree.findall(".//{*}circle")), 100)
                png = Image.fromarray(np.rint(255*a).astype(np.uint8))
                for im in (png, b):
                    np.testing.assert_allclose(im.getpixel((175, 170)), 255*np.array(spec.paper_rgb), atol=1)
                metrics = compare(png, b, spec.paper_rgb)
                self.assertGreaterEqual(metrics["png_svg_fg_region_iou"], .98)
                self.assertGreaterEqual(metrics["png_svg_ink_f1_1_5px"], .98)
                self.assertLess(metrics["png_svg_rgb_mae"], .025)
                if name == "american_comic_halftone":
                    self.assertLessEqual(metrics["png_svg_rgb_mae"], .005)
                    self.assertGreaterEqual(metrics["png_svg_fg_region_iou"], .985)
                    self.assertGreaterEqual(metrics["png_svg_ink_f1_1_5px"], .99)
                    dots = [{(d.get("cx"), d.get("cy")) for d in group}
                            for group in tree.findall(".//{*}g[@data-layer]")
                            if group.get("data-layer").startswith("COMIC_HALFTONE_")]
                    self.assertEqual(len(dots), 2)
                    self.assertGreater(len(dots[0] & dots[1]), 100)

    def test_screen_only_and_exported_palette(self):
        owner, geom, light = fixture()
        style = preset("swiss_risograph")
        surface = build_surface_paint_plan(style, geom, owner, np.full_like(light, .3), .5)
        surface.shapes.clear()
        strokes = ViewStrokePlan("analytic", "pose", style.name, 400, 320, paper_rgb=style.paper_rgb,
                                 expressive_mode=True, exact_vector_width=True, vector_strict=True)
        # Repeated 0.1 components must stay the same hex color as the screen,
        # even after the exporter reduces different numbers of samples.
        r = line(25, 101)
        r.rgb[:] = style.riso_ink_b_rgb
        r.uv[:, 1] += 10.
        strokes.ribbons_by_category[r.cole_category] = [r]
        composition = NPRCompositionPlan(strokes, surface)
        a = render_personalized_npr_from_plan(np.zeros((320, 400, 3), np.float32), composition, .01)
        OUT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as directory:
            dest = export_layered_npr_svg(Path(directory)/"dots.svg", strokes, style, allowed_root=directory)
            b, images = raster(dest)
            self.assertEqual(images, 0)
            colors = {el.get("fill") for el in ET.parse(dest).iter() if el.get("fill")}
            self.assertEqual(colors, {"#1a3680", "#f8f3e8"})
            png = Image.fromarray(np.rint(255*a).astype(np.uint8))
            metrics = compare(png, b, style.paper_rgb)
            self.assertGreaterEqual(metrics["png_svg_fg_region_iou"], .98)
            self.assertGreaterEqual(metrics["png_svg_ink_f1_1_5px"], .98)
            self.assertGreater((a[30:, :, 0] < .7).sum(), 5000)

    def test_palette_determinism_and_background_isolation(self):
        owner, geom, light = fixture()
        style = preset("ligne_claire_flat")
        a = build_surface_paint_plan(style, geom, owner, light, .5)
        geom.dc_rgb[~owner.fg] = 1.
        b = build_surface_paint_plan(style, geom, owner, light, .5)
        self.assertEqual([p.fill_rgb for p in a.shapes], [p.fill_rgb for p in b.shapes])
        for shape, other in zip(a.shapes, b.shapes):
            np.testing.assert_array_equal(shape.rings[0], other.rings[0])
        fallback, geom.dc_rgb = geom.dc_rgb, None
        c = build_surface_paint_plan(style, geom, owner, light, .5, sh_rgb_buf=fallback)
        self.assertEqual([p.fill_rgb for p in a.shapes], [p.fill_rgb for p in c.shapes])

    def test_material_action(self):
        style = preset("swiss_risograph")
        for rule in (style.detail_kind_rules["photo_step"], style.level_rules["MATERIAL_ALBEDO_EDGE"]):
            self.assertEqual(rule.action, "CONVERT_TO_FILL_BOUNDARY")
            self.assertFalse(rule.draws_line)
        result = plan(style, category="MATERIAL_ALBEDO_EDGE", detail=detail_layer())
        self.assertFalse(result.ribbons_by_category["MATERIAL_ALBEDO_EDGE"] or result.soft_detail_ribbons)
        owner, geom, light = fixture()
        surface = build_surface_paint_plan(style, geom, owner, np.full_like(light, .35))
        self.assertGreater(np.mean(surface.shapes[0].rings[0][:, 0]), 200)

    def test_signed_observed_and_traced(self):
        style = preset("noir_ink")
        geom = geometry()
        geom.normal_world = np.zeros((128, 128, 3), np.float32)
        geom.normal_world[:, :, 0] = np.where(np.arange(128) < 64, 1., -1.)
        layer = detail_layer()
        layer.detail_kind = {"geom_ridge": layer.soft_detail_ink}
        layer.surface_sign = np.ones_like(geom.depth)
        result = plan(style, detail=layer, geom=geom)
        for group in (result.ribbons_by_category["SHARP_CREASE"], result.soft_detail_ribbons):
            self.assertTrue(group)
            for r in group:
                self.assertEqual(r.layer_tag, "SURFACE_HIGHLIGHT")
                self.assertGreater(r.surface_sign, .2)
                self.assertLess(r.uv[:, 0].max(), 68)
                np.testing.assert_allclose(r.rgb[0], style.paper_rgb)
        def crease(sign):
            layer.surface_sign.fill(sign)
            return plan(style, detail=layer, geom=geom).ribbons_by_category["SHARP_CREASE"][0]
        neutral, pooled = crease(0.), crease(-1.)
        self.assertGreater(pooled.width_px.mean(), 1.3*neutral.width_px.mean())
        self.assertGreaterEqual(pooled.alpha.mean(), neutral.alpha.mean())

    def test_architectural_extensions(self):
        style = preset("arch_pen_wash_v2")
        result = plan(style)
        self.assertGreater(result.overstroke_count, 0)
        stroke = result.ribbons_by_category["SHARP_CREASE"][0]
        self.assertLess(stroke.width_px[0], .5*stroke.width_px.max())
        self.assertLess(stroke.uv[0, 0], 64-.55*64)
        chain = SimpleNamespace(role="H12_OBSERVED", cole_category="SHARP_CREASE", is_closed_loop=False,
                                pts_3d=np.array([[0., 0., 0.], [1., 1., 0.], [2., 0., 0.]]), total_length=2.83)
        self.assertFalse(_architectural_run(chain, .01))


class BrushPhysics(unittest.TestCase):
    def test_join(self):
        a, b = line(0, 25), line(50, 28)
        joined, = merge_perceptual_ribbons([a, b])
        self.assertAlmostEqual(np.ptp(joined.uv[:, 0]), 50.)
        for other in (line(28, 50, 2.2), line(30, 50), line(0, 10, vertical=True)):
            if other.uv[-1, 1]:
                other.uv[:, 0] += 25
            self.assertEqual(len(merge_perceptual_ribbons([a, other])), 2)
        b.boundary_role = "HOLE"
        self.assertEqual(len(merge_perceptual_ribbons([a, b])), 2)

    def test_pressure_and_bristles(self):
        rule = preset("sumi_e_brush").level_rules["EXTERIOR_SILHOUETTE"]
        r = line(end=160)
        for cap in (6., 1.1):
            r.boundary_role = "EXTERIOR"
            r.width_px.fill(cap)
            brush = apply_calligraphy_brush(r, rule)
            self.assertLessEqual(brush.width_px.max(), cap)
            a, b = np.percentile(brush.width_px, [5, 95])
            self.assertGreaterEqual(b/a, 5.)
            np.testing.assert_array_equal(brush.width_px, apply_calligraphy_brush(r, rule).width_px)
        r.width_px.fill(5.)
        parts = split_flying_white_bristles(r, rule)
        strands = [p for p in parts if p.layer_tag == "CALLIGRAPHY_BRISTLE"]
        self.assertGreaterEqual(len(set(p.uv[0, 1] for p in strands)), 3)
        self.assertTrue(all(np.ptp(p.uv[:, 1]) == 0 for p in strands))
        self.assertLess(sum(np.ptp(p.uv[:, 0]) for p in parts if p.layer_tag != "CALLIGRAPHY_BRISTLE"), 160.)
