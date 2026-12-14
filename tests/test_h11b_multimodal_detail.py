"""Camera-only synthetic checks for multimodal detail and vector ownership."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from scripts.run_h8_independent_eval_matrix import agreement
from scripts.run_h9_audit import on_white
from vec_spline3d_universal.image_space_line_layer import ImageSpaceLineConfig, extract_depth_coupled_image_space_lines
from vec_spline3d_universal.npr_layered_renderer import export_layered_npr_svg, render_plan_ink, plan_ink_mask
from vec_spline3d_universal.npr_stroke_physics import ViewStrokePlan, _unowned_spans
from vec_spline3d_universal.oriented_detail_tracer import _can_close, _protected_rings
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.radegs_backend import RaDeGeometryBuffer, compute_rade_depth_jump
from vec_spline3d_universal.soft_ink_vectorizer import vectorize_soft_detail_ink
from vec_spline3d_universal.surface_detail_cues import surface_geometry, specular_gain


class Camera(SimpleNamespace):
    @property
    def rgb(self):
        raise AssertionError("Source photograph accessed")

    edge_mask = rgb
    edge_strength = rgb


class MultimodalDetail(unittest.TestCase):
    def setUp(self):
        self.view = Camera(fx=160., fy=160., cx=47.5, cy=47.5, w2c=np.eye(4),
                           c2w=np.eye(4), cam_center=np.zeros(3))
        self.y, self.x = np.indices((96, 96), np.float32)
        z = np.ones_like(self.x)
        n = np.stack((0*z, 0*z, -z), -1)
        self.geom = RaDeGeometryBuffer(z, z, z, z, z, n, n, 0*z, 0*z)
        self.rgb = np.full(n.shape, [1., .83, .02], np.float32)

    def extract(self):
        return extract_depth_coupled_image_space_lines(self.view, self.geom, self.rgb, [],
                                                       config=ImageSpaceLineConfig.h11())

    def groove(self):
        self.rgb[:] = .91
        self.rgb[:, 47:49] = .12
        r = self.extract()
        return r, vectorize_soft_detail_ink(r.soft_detail_ink, r.soft_detail_depth, oriented=True,
                                           tangent_xy=r.tangent_xy, detail_confidence=r.detail_confidence)

    def test_signed_folds_and_uncertainty(self):
        g = self.geom
        for direction, kind in ((1, "geom_ridge"), (-1, "geom_valley")):
            g.normal_cam[..., 0] = direction*np.sign(self.x-47.5)*.45
            g.depth = 1.+direction*abs(self.x-47.5)*.45/self.view.fx
            g.expected_depth = g.middepth = g.depth
            r = self.extract()
            self.assertGreater(r.detail_kind[kind][:, 47:49].mean(), .45)
            self.assertEqual(r.soft_detail_ink[:, :40].max(), 0.)
            self.assertEqual(r.detail_kind["photo_step"].max(), 0.)
        g.normal_cam += np.random.default_rng(7).normal(0., .25, g.normal_cam.shape)
        g.expected_depth = g.depth+.12
        g.distortion = .0001*np.ones_like(g.depth)
        self.assertTrue((g.geom_conf > 0).all())
        # Even a real crease with this much uncertainty falls below hysteresis.
        self.assertLess(surface_geometry(self.view, g).fold.max(), .125)
        g.normal_cam[..., 0] += np.sign(self.x-47.5)*.45
        self.assertLess(surface_geometry(self.view, g).fold.max(), .05)
        self.assertLess(self.extract().soft_detail_ink.max(), .125)

    def test_constant_color_depth_step(self):
        g = self.geom
        g.depth = 1.+.08*(self.x >= 48).astype(np.float32)
        g.middepth = g.expected_depth = g.depth
        g.depth_jump = compute_rade_depth_jump(g.depth, g.alpha)
        field = surface_geometry(self.view, g)
        self.assertGreater(field.cliff.max(), .4)
        self.assertEqual(field.fine_deg.max(), 0.)

    def test_one_centered_stroke(self):
        r, strokes = self.groove()
        stroke, = strokes
        self.assertGreater(np.ptp(stroke.uv[:, 1]), 90.)
        np.testing.assert_allclose(stroke.uv[:, 0], 47.5, atol=.1)
        self.assertLess(r.soft_detail_ink[:, 45:47].max(), .125)

    def test_highlights_only(self):
        dc = np.full_like(self.rgb, .42)
        full = dc.copy()
        full[:, 48:] = .93
        flat = np.zeros_like(self.x)
        self.assertLess(specular_gain(full, dc, flat)[48, 48], .4)
        np.testing.assert_allclose(specular_gain(full, dc, flat+.6), 1.)
        np.testing.assert_allclose(specular_gain(full, full, flat), 1.)
        full[:, 48:] = [.02, .25, .06]
        np.testing.assert_allclose(specular_gain(full, dc, flat), 1.)

    def test_interrupted_ring(self):
        x, y = self.x-48, self.y-48
        d = np.hypot(x, y)
        ink = np.exp(-.5*((d-5)/.72)**2)
        ink[(x > 0) & (y == 0)] *= .075
        t = np.stack((-y, x), -1)/np.maximum(1., d[..., None])
        def trace(z):
            return vectorize_soft_detail_ink(ink, z, oriented=True, tangent_xy=t, detail_confidence=ink)
        ring, = trace(self.geom.depth)
        self.assertTrue(ring.is_closed)
        np.testing.assert_array_equal(ring.uv[0], ring.uv[-1])
        self.assertFalse(any(r.is_closed for r in trace(1.+(y == 0).astype(np.float32))))

    def test_supported_closure_and_depth_barrier(self):
        angle = np.linspace(.2, 2*np.pi-.2, 30, dtype=np.float32)
        uv = np.stack((np.cos(angle), np.sin(angle)), -1)*5.+48.
        t = np.stack((-np.sin(angle), np.cos(angle)), -1)
        ink = np.ones_like(self.x)
        z = self.geom.depth
        def closes():
            return _can_close(list(range(len(uv))), uv, z, ink, .125, t)
        self.assertTrue(closes())
        z[48, 53] = 1.03
        self.assertFalse(closes())
        z.fill(1.)
        ink[48, 52:54] = 0.
        self.assertFalse(closes())

    def test_continuous_rim_at_a_branch(self):
        x, y = self.x-48, self.y-48
        d = np.hypot(x, y)
        ink = np.exp(-.5*((d-6)/.64)**2)
        ink[48, 54:75] = .85
        t = np.stack((-y, x), -1)/np.maximum(1., d[..., None])
        self.assertEqual(len(list(_protected_rings(ink, self.geom.depth, t, .125))), 1)
        self.assertEqual(len(list(_protected_rings(ink, self.geom.depth, t[..., ::-1], .125))), 0)
        ribbons = vectorize_soft_detail_ink(ink, self.geom.depth, oriented=True,
                                             tangent_xy=t, detail_confidence=ink)
        self.assertEqual(sum(r.is_closed for r in ribbons), 1)

    def test_shared_peak_only_excludes_same_sheet(self):
        from scipy.spatial import cKDTree
        _, (ribbon,) = self.groove()
        tree = cKDTree(ribbon.uv)
        widths = ribbon.width_px
        self.assertFalse(list(_unowned_spans(ribbon, tree, ribbon.depth, widths)))
        self.assertEqual(len(list(_unowned_spans(ribbon, tree, ribbon.depth+.04, widths))), 1)
        z = ribbon.depth.copy()
        z[:24] += .04
        part, = _unowned_spans(ribbon, tree, z, widths)
        self.assertTrue(18 < len(part.uv) <= 24)

    def test_camera_only_vector_export(self):
        r, strokes = self.groove()
        spec = get_npr_style_preset("arch_pen_wash")
        plan = ViewStrokePlan("synthetic", "train", spec.name, 96, 96, soft_detail_ink=r.soft_detail_ink,
                              soft_detail_opacity=.86, soft_detail_ribbons=strokes, h11_detail_mode=True)
        mask = plan_ink_mask(render_plan_ink(plan))
        self.assertGreater(mask.sum(), 90)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"plate.svg"
            export_layered_npr_svg(path, plan, spec, allowed_root=tmp)
            root = ET.parse(path).getroot()
            self.assertFalse(root.findall(".//{*}image"))
            if find_spec("resvg_py"):
                svg = on_white(path)
            else:
                from vec_spline3d_universal.vector_raster import composite_vectors
                root.remove(root.find("./{*}rect[@id='PAPER_BACKGROUND']"))
                svg = composite_vectors(ET.tostring(root), np.ones_like(self.rgb))
            self.assertGreaterEqual(agreement(mask, plan_ink_mask(svg))["f1"], .99)
