"""Deterministic CPU coverage for H13 orbit, paint, compositing and containers."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from vec_spline3d_universal import npr_layered_renderer as renderer
from vec_spline3d_universal.boundary_ownership import _complete_paint, boundary_ownership, foreground_mask
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.oriented_detail_tracer import _contacts
from vec_spline3d_universal.surface_paint_plan import SurfaceTemporalLock, _palette, build_surface_paint_plan
from vec_spline3d_universal.turntable_showcase import (
    blend_style_transition, build_showcase_orbit_views, calibrate_surface_temporal_lock,
    frame_metrics, output_pose, overlay_style_hud, render_showcase_frames, style_schedule,
    write_filmstrip, write_gif, write_mp4,
)


def camera(angle):
    x, y = np.cos(angle), np.sin(angle)
    return SimpleNamespace(cam_center=np.array([x, y, .25]), width=777, height=581,
                           fx=800., fy=800., cx=388., cy=290.,
                           w2c=np.array([[-y, x, 0., 0.], [0., 0., -1., 0.],
                                         [-x, -y, 0., 1.], [0., 0., 0., 1.]]))


class Showcase(unittest.TestCase):
    def test_training_coverage_and_loop(self):
        for limit, mode in [(180, "full_360"), (55, "orbital_sweep")]:
            train = [camera(a) for a in np.deg2rad(np.linspace(-limit, limit, 16, endpoint=False))]
            views, actual = build_showcase_orbit_views(camera(0), train, SimpleNamespace(curves={}))
            self.assertEqual(actual, mode)
            self.assertEqual(len(views), 126)
            self.assertTrue(all(v.split == "orbit" and not hasattr(v, "rgb") for v in views))
            pos = np.stack([v.cam_center for v in views])
            angles = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
            steps = np.linalg.norm(np.roll(pos, -1, axis=0)-pos, axis=1)
            self.assertLess(steps[-1], .051)
            self.assertAlmostEqual(steps[0], steps[-1])
            phase = 2*np.pi*np.arange(126)/126
            if mode == "full_360":
                np.testing.assert_allclose(angles, phase)
                np.testing.assert_allclose(pos[:, 2], .25+.025*np.sin(phase))
            else:
                np.testing.assert_allclose(angles, np.deg2rad(13)*np.sin(phase))
                np.testing.assert_allclose(pos[:, 2], .25+.02*(np.cos(phase)-1))
            v = output_pose(views[0], 640)
            self.assertEqual((v.width, v.height), (640, 480))
            self.assertAlmostEqual(v.fx, v.fy)
            np.testing.assert_allclose(v.w2c @ v.c2w, np.eye(4), atol=1e-12)

    def test_central_training_camera_with_centered_projection(self):
        train = [camera(a) for a in (-.4, 0., 0., .4)]
        train[1].cx += 200.
        train[2].fx = 900.
        views, mode = build_showcase_orbit_views(None, train, SimpleNamespace(curves={}))
        self.assertEqual(mode, "orbital_sweep")
        np.testing.assert_allclose(views[0].cam_center, train[2].cam_center)
        self.assertTrue(all(v.fx == 900. and v.cx == 388. for v in views))

    def test_excludes_held_out_poses_before_reading_calibration(self):
        held = SimpleNamespace(split="test")
        for base, views in [(held, [camera(0)]), (None, [camera(0), held])]:
            with self.assertRaisesRegex(ValueError, "training split"):
                build_showcase_orbit_views(base, views, SimpleNamespace(curves={}))

    def test_runner_ignores_lens_overrides_for_sweeps(self):
        from scripts import run_h13_style_turntables as runner

        train = [camera(a) for a in (-.3, 0., .3)]
        args = SimpleNamespace(frames_per_style=18, width=640, focal_scale=.65, vertical_shift=.12)
        expected = output_pose(build_showcase_orbit_views(None, train, SimpleNamespace(curves={}))[0][0], 640)
        with patch.object(runner, "calibration", return_value=(None, train)) as calibration, \
                patch.object(runner.CurveNetwork3D, "load_package", return_value=SimpleNamespace(curves={})), \
                patch.object(runner.MultiviewDetailField, "load"), \
                patch.object(runner, "PersonalizedNPRSceneSession"), \
                patch.object(runner, "calibrate_surface_temporal_lock", side_effect=StopIteration) as calibrate, \
                self.assertRaises(StopIteration):
            runner.render("fixture", None, None, args)
        calibration.assert_called_once_with("fixture", train_only=True)
        for pose in calibrate.call_args.args[1]:
            self.assertEqual((pose.fx, pose.fy, pose.cy), (expected.fx, expected.fy, expected.cy))

    def test_opaque_support_stays_close_to_seeds(self):
        depth = np.full((100, 140), 2., np.float32)
        depth[28:72, 16:124] = 1.
        core = np.zeros_like(depth, bool)
        core[36:64, 50:90] = True
        geom = SimpleNamespace(depth=depth, alpha=np.ones_like(depth))
        fg, isolated = foreground_mask(None, geom, None, core)
        self.assertFalse(isolated)
        self.assertTrue(fg[50, 43])
        self.assertFalse(fg[50, 41])
        self.assertFalse(fg[50, 98])

    def test_mixed_booth_and_table(self):
        depth = np.full((120, 160), 2., np.float32)
        alpha = np.ones_like(depth)
        rgb = np.ones((*depth.shape, 3), np.float32)
        # Partially reconstructed booth, white tabletop, and low-relief block.
        depth[:30, :52] = 4.
        rgb[:30, :52] = .12
        alpha[0, :15] = .2
        depth[40:90, 55:130] = 1.99
        rgb[40:90, 55:130] = (.56, .28, .18)
        core = np.zeros_like(depth, bool)
        core[10:110, 10:150] = True
        geom = SimpleNamespace(depth=depth, alpha=alpha, dc_rgb=rgb)
        owner = boundary_ownership(None, geom, core=core)
        self.assertFalse(owner.isolated)
        self.assertTrue(owner.paint_fg[40:90, 55:130].all())
        self.assertFalse(owner.paint_fg[:25].any())
        self.assertFalse(owner.paint_fg[96:].any())

    def test_remote_corner_below_border_quantile(self):
        # A thin booth edge can be strong enough to register as a curve,
        # yet too short to move the fifth percentile of the border colours.
        depth = np.full((120, 160), 2., np.float32)
        rgb = np.ones((*depth.shape, 3), np.float32)
        core = np.zeros_like(depth, bool)
        core[30:95, 40:130] = True
        depth[core] = 1.
        rgb[core] = .5
        edge = np.zeros_like(core)
        edge[:4, :14] = True
        depth[edge] = 4.
        rgb[edge] = .15
        geom = SimpleNamespace(depth=depth, alpha=np.ones_like(depth))
        paint = _complete_paint(core, geom, core | edge, rgb, edge, None)
        np.testing.assert_array_equal(paint, core)

    def test_paint_closing_cannot_expand_ownership(self):
        fg = np.zeros((64, 80), bool)
        fg[10:50, 10:70] = True
        core = fg.copy()
        fg[22, 22] = core[22, 22] = False
        depth = np.ones_like(fg, np.float32)
        depth[20, 20] = 0.
        alpha = np.ones_like(depth)
        alpha[21, 21] = .2
        geom = SimpleNamespace(depth=depth, alpha=alpha)
        paint = _complete_paint(fg, geom, core, None, None, None)
        np.testing.assert_array_equal(paint, (depth > .15) & (alpha >= .5) & (fg | core))

    def test_half_pixel_contact_on_even_canvas(self):
        # Last-row ridge refinements round to 480 on a 480-row scan.
        uv = np.array([[10., 479.5], [11., 479.5], [12., 479.5], [13., 479.5]])
        paths = [[0, 1], [2, 3]]
        ink = np.ones((480, 640), np.float32)
        _contacts(paths, uv, ink, ink, .125)
        self.assertEqual(paths[0], [0, 1, 2])

    def test_locked_palette_skips_fit(self):
        fg = np.ones((80, 96), bool)
        centers = np.float32([[50, 128, 128], [230, 128, 128]])
        lock = SurfaceTemporalLock({"cel_flat_islands": centers})
        colors = []
        with patch.object(cv2, "kmeans", side_effect=AssertionError("refitted")):
            for i in (15, 62):
                rgb = np.full((80, 96, 3), .1, np.float32)
                rgb[:, i:] = .9
                labels, palette = _palette(rgb, fg, 2, centers)
                self.assertTrue((labels[:, :i] == 0).all() and (labels[:, i:] == 1).all())
                plan = build_surface_paint_plan(get_npr_style_preset("ligne_claire_flat"),
                                                SimpleNamespace(dc_rgb=rgb), SimpleNamespace(fg=fg),
                                                np.ones_like(fg, float), temporal_lock=lock)
                colors.append({s.fill_rgb for s in plan.shapes if s.layer_id == "CEL_COLOR"})
                self.assertEqual(colors[-1], set(map(tuple, palette)))
        self.assertEqual(*colors)

    def test_locked_shadow_and_legacy_fallback(self):
        light = np.tile(np.linspace(0., 1., 120, dtype=np.float32), (64, 1))
        geom = SimpleNamespace(depth=np.ones_like(light), dc_rgb=np.full((64, 120, 3), .5, np.float32))
        spec = get_npr_style_preset("noir_ink")
        args = spec, geom, SimpleNamespace(fg=np.ones_like(light, bool)), light
        original = build_surface_paint_plan(*args)
        for lock in (None, SurfaceTemporalLock()):
            plan = build_surface_paint_plan(*args, temporal_lock=lock)
            np.testing.assert_array_equal(plan.shadow_mask, original.shadow_mask)
        for threshold in (.9, 10., -10.):
            lock = SurfaceTemporalLock(thresholds={"noir_shadow_mass:shadow": threshold})
            value = build_surface_paint_plan(*args, temporal_lock=lock).shadow_fg_fraction
            self.assertTrue(.1 < value < .9)
            if threshold > 0:
                self.assertLess(value, original.shadow_fg_fraction)
            else:
                self.assertGreater(value, original.shadow_fg_fraction)

    def test_calibration(self):
        fg = np.ones((48, 64), bool)
        rng = np.random.default_rng(1)
        geom = SimpleNamespace(depth=np.ones(fg.shape, np.float32),
                               dc_rgb=rng.random((*fg.shape, 3), dtype=np.float32))
        layer = SimpleNamespace(fg_core_mask=fg, backbone_cov_mask=fg, soft_detail_ink=None)
        calls = []
        def prepare(pose, bg_val):
            calls.append(pose.view_name)
            return geom, None
        session = SimpleNamespace(hr=None, net=None, prepare_view_buffers=prepare,
                                  get_image_space_layer=lambda *args: layer, cues=SimpleNamespace(gravity_up=None))
        views, _ = build_showcase_orbit_views(camera(0), [camera(0)], SimpleNamespace(curves={}))
        with patch("vec_spline3d_universal.turntable_showcase.boundary_ownership",
                   return_value=SimpleNamespace(paint_fg=fg)):
            lock = calibrate_surface_temporal_lock(session, views)
        self.assertEqual(calls, [v.view_name for v in views[::9]])
        for key, k in (("comic_halftone", 8), ("cel_flat_islands", 7), ("arch_wash_v2", 5)):
            centers = lock.palettes_lab[key]
            self.assertEqual(centers.shape, (k, 3))
            self.assertEqual(centers.dtype, np.float32)
            self.assertTrue(np.all(np.diff(centers[:, 0]) >= 0))
        self.assertEqual(set(lock.thresholds), {"comic_halftone:mid", "comic_halftone:deep",
                                                 "comic_halftone:core", "noir_shadow_mass:shadow",
                                                 "risograph_duotone:warm"})
        self.assertLess(lock.thresholds["comic_halftone:mid"], lock.thresholds["comic_halftone:core"])

    def test_wipe_and_schedule(self):
        a = np.zeros((128, 256, 3), np.uint8)
        b = np.full_like(a, 255)
        np.testing.assert_array_equal(blend_style_transition(a, b, 0.), a)
        np.testing.assert_array_equal(blend_style_transition(a, b, 1.), b)
        mid = blend_style_transition(a, b, .5)
        self.assertTrue((mid[:, :64] == 255).all() and (mid[:, -64:] == 0).all())
        self.assertGreater(len(np.unique(mid[64])), 12)
        self.assertGreater(mid[0].mean(), mid[-1].mean())
        self.assertEqual(sum(style_schedule(i)[2] == 0 for i in range(126)), 77)
        self.assertEqual(style_schedule(14), (0, 14, .5))
        self.assertEqual(style_schedule(126), (0, 0, 0.))

    def test_hud(self):
        image = np.full((480, 640, 3), 150, np.uint8)
        out = overlay_style_hud(image, 14)
        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out.dtype, image.dtype)
        np.testing.assert_array_equal(image[:-56], out[:-56])
        np.testing.assert_array_equal(image[:-5, 300:], out[:-5, 300:])
        self.assertTrue((image[-56:-5] != out[-56:-5]).any())
        self.assertTrue((image[-5:] != out[-5:]).any())

    def test_hud_midpoint_has_no_text(self):
        image = np.full((480, 640, 3), (18, 22, 30), np.uint8)
        for start in range(0, 126, 18):
            self.assertEqual(style_schedule(start+14)[2], .5)
            np.testing.assert_array_equal(overlay_style_hud(image, start+14)[:-5], image[:-5])
            for offset in (13, 15):
                self.assertTrue((overlay_style_hud(image, start+offset)[:-5] != image[:-5]).any())

    def test_pose_buffer_reuse(self):
        calls, draws = [], []
        lock = SurfaceTemporalLock()
        def prepare(pose, bg_val):
            calls.append((pose, object(), object()))
            return calls[-1][1:]
        def render(pose, spec, **kw):
            self.assertEqual((pose, kw["geom_buf"], kw["sh_rgb_buf"]), calls[-1])
            self.assertIs(kw["surface_temporal_lock"], lock)
            draws.append(spec.name)
            return np.zeros((72, 96, 3), np.float32), None
        sess = SimpleNamespace(enable_temporal_stabilization=self.assertTrue, reset_temporal_state=lambda: None,
                               prepare_view_buffers=prepare, render_view=render)
        frames = list(render_showcase_frames(sess, list(range(126)), lock))
        self.assertEqual(len(frames), 126)
        self.assertEqual([v[0] for v in calls], list(range(122, 126))+list(range(126)))
        self.assertEqual(len(draws), 4+77+2*49)
        self.assertEqual(draws[-1], "minimal_graphic")

    def test_two_styles_restore_previous_ema(self):
        # Exercise the real render_view cache with deterministic stand-ins for GPU work.
        cls = renderer.PersonalizedNPRSceneSession
        sess = cls.__new__(cls)
        sess._temporal_state = None
        sess.enable_temporal_stabilization()
        sess.hybrid_image_space = True
        sess.net = sess.hr = sess.device = sess.rade_sh_model = sess._hidden_creases = None
        sess._is_horizons = sess.chains = []
        sess.cues = SimpleNamespace(p_med=1., gravity_up=None)
        sess.get_image_space_layer = lambda *args: object()
        sess._view_weights = lambda *args: {}
        pose, geom, lock = object(), object(), SurfaceTemporalLock()
        observed = []

        def evaluate(**kwargs):
            self.assertIs(kwargs["surface_temporal_lock"], lock)
            state = kwargs["temporal_state"]
            observed.append((state.prev_3d_initialized, state.prev_3d_alpha.get(1)))
            state.prev_3d_alpha = {1: len(observed)}
            state.prev_3d_initialized = True
            return SimpleNamespace(surface_paint_plan=None)

        with patch.object(renderer, "render_surface_underpainting"), \
                patch.object(renderer, "evaluate_view_stroke_plan", side_effect=evaluate), \
                patch.object(renderer, "render_personalized_npr_from_plan"):
            for view, style in ((pose, "noir_ink"), (pose, "american_comic_halftone"), (object(), "noir_ink")):
                sess.render_view(view, get_npr_style_preset(style), geom_buf=geom, surface_temporal_lock=lock)
        self.assertEqual(observed, [(False, None), (False, None), (True, 2)])

    def test_atomic_media(self):
        frames = [np.full((48, 64, 3), (i*7, 33, 210-i*5), np.uint8) for i in range(28)]
        out = Path(__file__).resolve().parents[1]/"outputs/h13_turntables"
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as directory:
            mp4, gif, plate = [Path(directory)/("video."+ext) for ext in ("mp4", "gif", "png")]
            write_mp4(mp4, frames)
            write_gif(gif, frames, width=64)
            write_filmstrip(plate, frames, 4)
            with Image.open(gif) as im:
                self.assertEqual(im.n_frames, 14)
                self.assertEqual(im.info["duration"], 110)
            with Image.open(plate) as im:
                self.assertEqual(im.size, (448, 96))
            old = mp4.read_bytes()
            with self.assertRaises(ValueError):
                write_mp4(mp4, [frames[0], frames[1][:30]])
            self.assertEqual(old, mp4.read_bytes())
            self.assertEqual(set(Path(directory).iterdir()), {mp4, gif, plate})
        metrics = frame_metrics(frames, 4)
        self.assertAlmostEqual(metrics["mean_pure_frame_rgb_diff"], 4/255)
        self.assertAlmostEqual(metrics["loop_seam_rgb_diff"], 108/255)
