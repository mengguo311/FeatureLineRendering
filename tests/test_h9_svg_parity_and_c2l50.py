"""H9 regressions for the renderer, detector and session sampling cache."""

import base64
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from tests.test_g1_boundary_optimizer import _crease, _make_cam_view, _make_synthetic_bundle
from vec_spline3d_universal import c2l50_boundary, image_space_line_layer as layer
from vec_spline3d_universal.g1_boundary_optimizer import (
    compute_view_dependent_g1_weights,
    prepare_g1_view_samples,
)
from vec_spline3d_universal.npr_layered_renderer import export_layered_npr_svg, render_plan_ink, plan_ink_mask
from vec_spline3d_universal.npr_stroke_physics import ViewStrokePlan, VisibleStrokeRibbon
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.schema import CurveNetwork3D
from vec_spline3d_universal.soft_ink_vectorizer import vectorize_soft_detail_ink


def stud():
    y, x = np.indices((80, 80), np.float32)
    radius = np.hypot(x - 40, y - 40)
    return (0.48 + x * 0.005) * np.exp(-0.5 * ((radius - 20) / (0.35 + 0.009 * x)) ** 2)


class StageH9(unittest.TestCase):
    def test_detector_is_internal_and_bad_override_still_disables(self):
        self.assertEqual(layer.ImageSpaceLineConfig().c2l_code_dir, "")
        self.assertIsNone(layer._get_c2l50_boundary("missing_detector"))
        self.assertIsNone(layer._get_c2l50_boundary("/etc"))
        self.assertTrue(hasattr(c2l50_boundary.fit_profiles, "__wrapped__"))
        self.assertFalse(c2l50_boundary.analyze(np.zeros((80, 80, 3), np.float32))["union"].any())

    def test_reference_detector(self):
        directory = (
            Path.home() / "3dgs_line/gaer_rade_depth_lift_v01/reproduction" / "radegs_c2l50_multiview05_v01"
        )
        if not (directory / "boundary.py").is_file():
            self.skipTest("Optional reference detector is absent")
        reference = layer._get_c2l50_boundary(str(directory))
        self.assertIsNotNone(reference)
        rgb = np.random.default_rng(12).random((120, 150, 3)).astype(np.float32)
        cfg = dict(scales=[1.4, 2.8, 5.6])
        actual, expected = [d.analyze(rgb, cfg) for d in (c2l50_boundary, reference)]
        for key in expected:
            if key != "profiles":
                np.testing.assert_allclose(actual[key], expected[key], atol=1e-5)
        for key in expected["profiles"]:
            np.testing.assert_allclose(actual["profiles"][key], expected["profiles"][key], atol=1e-5)
        np.testing.assert_allclose(
            c2l50_boundary.ink(actual["union"]), reference.ink(expected["union"]), atol=1e-5
        )

    def test_stud_profile_and_open_arc(self):
        ink = stud()
        ink[:4] = 0.06
        ink[2, 2] = 0.17
        depth = np.full_like(ink, 3.0)
        rings = vectorize_soft_detail_ink(ink, depth, opacity=0.8)
        self.assertEqual(len(rings), 1)
        ring = rings[0]
        self.assertTrue(ring.is_closed)
        np.testing.assert_array_equal(ring.uv[0], ring.uv[-1])
        np.testing.assert_allclose(np.linalg.norm(ring.uv - 40, axis=1), 20, atol=0.65)
        np.testing.assert_allclose(ring.depth, 3, atol=1e-5)
        self.assertGreater(np.ptp(ring.width_px), 0.35)
        self.assertGreater(np.ptp(ring.alpha), 0.1)
        self.assertTrue((ring.width_px >= 0.65).all() and (ring.width_px <= 2.8).all())
        ink[:, :40] = 0
        (arc,) = vectorize_soft_detail_ink(ink, style_rgb=(0.58, 0.86, 1.0))
        self.assertFalse(arc.is_closed)
        self.assertGreater(len(arc.uv), 40)
        np.testing.assert_allclose(arc.rgb[0], [0.58, 0.86, 1.0])
        self.assertFalse(vectorize_soft_detail_ink(np.zeros_like(ink)))

    def test_junction_splits_and_loop_seams_are_deterministic(self):
        mask = np.zeros((80, 80), np.float32)
        mask[12:68, 40] = 0.9
        mask[40, 15:65] = 0.9
        first = vectorize_soft_detail_ink(mask)
        self.assertEqual(len(first), 4)
        for a, b in zip(first, vectorize_soft_detail_ink(mask.copy())):
            np.testing.assert_array_equal(a.uv, b.uv)
            self.assertFalse(a.is_closed)
            self.assertTrue(np.any(np.all(a.uv[[0, -1]] == (40, 40), axis=1)))

    def test_export_modes_visibility_order_and_atomicity(self):
        spec = get_npr_style_preset("arch_pen_wash")

        def ribbon(z, role, category="SHARP_CREASE"):
            return VisibleStrokeRibbon(
                1,
                category,
                role,
                category,
                np.array([[5.0, 35.0], [65.0, 35.0]]),
                np.ones(2),
                np.zeros((2, 3)),
                np.full(2, 0.8),
                np.full(2, z),
            )

        hidden = replace(ribbon(3.0, "hidden"), rasterize=False)
        far = ribbon(4.0, "far", "EXTERIOR_SILHOUETTE")
        near = ribbon(2.0, "near", "OCCLUDING_CONTOUR")
        plan = ViewStrokePlan(
            "test",
            "cam",
            spec.name,
            80,
            80,
            ribbons_by_category={r.cole_category: [r] for r in (near, far, hidden)},
            xray_ribbons=[hidden],
            glint_ribbons=[hidden],
            image_space_ribbon_count=1,
            soft_detail_ink=stud(),
            soft_detail_opacity=0.86,
            soft_detail_ribbons=vectorize_soft_detail_ink(stud()),
        )
        rendered = render_plan_ink(plan)
        self.assertTrue((rendered[0] == 1.0).all())
        mask = plan_ink_mask(rendered)
        self.assertFalse(mask[0].any())
        self.assertTrue(mask[35, 35])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.svg"
            for mode in ("vector", "hybrid_raster"):
                export_layered_npr_svg(dest, plan, spec, svg_mode=mode, allowed_root=tmp)
                root = ET.parse(dest).getroot()
                self.assertNotIn("hidden", dest.read_text())
                roles = [p.get("data-role") for p in root.findall(".//{*}path") if p.get("data-role")]
                self.assertEqual(list(dict.fromkeys(roles)), ["far", "near"])
                layers = [g.get("id") for g in root.findall("{*}g")]
                images = root.findall(".//{*}image")
                if mode == "vector":
                    self.assertIn("L4_IS_SOFT_DETAIL", layers)
                    self.assertFalse(images)
                else:
                    self.assertIn("L4_IS_SOFT_DETAIL_RASTER", layers)
                    uri = images[0].get("{http://www.w3.org/1999/xlink}href")
                    png = base64.b64decode(uri.split(",")[1], validate=True)
                    self.assertEqual(cv2.imdecode(np.frombuffer(png, np.uint8), -1).shape, (80, 80, 4))
            before = dest.read_bytes()
            with self.assertRaises(ValueError):
                export_layered_npr_svg(dest, plan, spec, allowed_root=tmp, svg_mode="bad")
            with self.assertRaises(ValueError):
                export_layered_npr_svg(dest.parent / "../bad.svg", plan, spec, allowed_root=tmp)
            with patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
                export_layered_npr_svg(dest, plan, spec, allowed_root=tmp)
            self.assertEqual(dest.read_bytes(), before)
            self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_cached_subset_uses_full_network_scale_and_footprint(self):
        pts = np.array([[0.12, -0.14, 0.0], [0.12, 0.14, 0.0]])
        bundle = _make_synthetic_bundle([pts])
        curves = {}
        for i in range(20):
            curve = _crease(i, *(pts - [i * 0.012, 0.0, 0.0]), bundle.median_pixel_scale)
            curve.ribbon.face_normal_pos = (0.0, 0.0, 1.0)
            curve.ribbon.face_normal_neg = (1.0, 0.0, 0.0)
            curve.ribbon.planar_dihedral_deg = 90.0
            curves[i] = curve
        net = CurveNetwork3D("test", curves=curves)
        subset = CurveNetwork3D("draw", curves={i: curves[i] for i in (0, 2, 4, 9, 15, 17)})
        samples = prepare_g1_view_samples(net, subset)
        self.assertEqual(samples.footprint.shape, (20, 14, 3))
        # Frozen from 41b2122's per-curve implementation on this exact bundle.
        golden = [
            [1.0, 0.8269, 0.0, 0.0, 0.0, 0.8678],
            [1.0, 0.4807, 0.0, 0.0, 0.0, 0.5905],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.7821],
        ]
        for angle, expected in zip(np.radians([22, 5, -6]), golden):
            cam = pts.mean(axis=0) + 1.4 * np.array([np.sin(angle), 0.0, np.cos(angle)])
            view = _make_cam_view(bundle.train_views[0], cam)
            reference = compute_view_dependent_g1_weights(net, view)
            with patch.object(type(curve), "evaluate", side_effect=AssertionError("cache miss")):
                result = compute_view_dependent_g1_weights(net, view, samples=samples)
            self.assertTrue(result.keys() <= subset.curves.keys())
            np.testing.assert_allclose([result.get(cid, 0.0) for cid in subset.curves], expected, atol=1e-4)
            for cid in subset.curves:
                self.assertAlmostEqual(reference.get(cid, 0.0), result.get(cid, 0.0), delta=1e-4)
