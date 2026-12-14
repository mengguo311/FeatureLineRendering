"""Training-camera-only turntables with orbit-calibrated vector paint."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import GifImagePlugin, Image, ImageDraw, ImageFont

from .boundary_ownership import boundary_ownership
from .npr_stroke_physics import _key_light_world_dir
from .npr_style_spec import H13_PORTFOLIO_PRESET_ORDER, get_npr_style_preset
from .schema import resolve_safe_path
from .surface_paint_plan import (
    COMIC_ZONES, SurfaceTemporalLock, _cavity, _edge_safe_rgb, _fit_lab_centers,
    _palette_input, _ranked, _tone_score, surface_lighting,
)

LABELS = ("01 MINIMAL GRAPHIC", "02 NOIR INK", "03 AMERICAN COMIC", "04 LIGNE CLAIRE",
          "06 SWISS RISOGRAPH", "07 BLUEPRINT X-RAY", "08 ARCH WASH")


@dataclass(frozen=True)
class OrbitPose:
    """A calibration without any observation buffers."""
    view_name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    w2c: np.ndarray
    c2w: np.ndarray
    cam_center: np.ndarray
    split: str = "orbit"


def _unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError("Degenerate orbit basis")
    return v / norm


def build_showcase_orbit_views(base_view, train_views, net, num_frames=126):
    """Use the largest circular gap to distinguish rings from front-facing scans.

    With no explicit base, choose a central training direction on an arc or
    a moderately elevated training camera on a ring.
    """
    if num_frames < 1 or not train_views:
        raise ValueError("An orbit requires training poses and a positive frame count")
    if any(getattr(v, "split", "train") != "train" for v in train_views) or (
            base_view is not None and getattr(base_view, "split", "train") != "train"):
        raise ValueError("Showcase cameras must come from the training split")
    samples = [c.evaluate(num_samples=6)[1] for c in net.curves.values()]
    points = np.concatenate(samples) if samples else np.zeros((1, 3))
    target = np.median(points, axis=0)
    up = _unit(np.mean([-v.w2c[1, :3] for v in train_views], axis=0))
    offsets = np.stack([v.cam_center-target for v in train_views])
    heights = offsets @ up
    horizontal = offsets - heights[:, None]*up
    radii = np.linalg.norm(horizontal, axis=1)
    x = _unit(horizontal[radii.argmax()])
    y = np.cross(up, x)
    valid = horizontal[radii > 1e-6]
    az = np.sort(np.arctan2(valid @ y, valid @ x))
    gap = np.diff(np.r_[az, az[0]+2*np.pi]).max()
    full = np.degrees(gap) < 90.
    auto_frame = base_view is None and full and bool(samples)
    if base_view is None:
        if full:
            distances = np.linalg.norm(offsets, axis=1)
            cost = abs(heights/distances-.36) + abs(distances/np.median(distances)-1.)
        else:
            # Compare optical axes, then penalize off-centre projections in
            # fractions of the sensor dimensions, independent of resolution.
            axes = np.stack([v.w2c[2, :3] for v in train_views])
            cost = np.linalg.norm(axes-_unit(axes.mean(axis=0)), axis=1)
            centroid = points.mean(axis=0)
            for i, v in enumerate(train_views):
                px, py, z = v.w2c[:3, :3] @ centroid + v.w2c[:3, 3]
                if z <= 0:
                    cost[i] = np.inf
                    continue
                dx = (v.fx*px/z + v.cx - (v.width-1)/2)/v.width
                dy = (v.fy*py/z + v.cy - (v.height-1)/2)/v.height
                cost[i] += math.hypot(dx, dy)
        base_view = train_views[np.argmin(cost)]
    delta = base_view.cam_center-target
    height = delta @ up
    radial = delta-height*up
    radius = np.linalg.norm(radial)
    x = _unit(radial)
    y = np.cross(up, x)
    views = []
    for i in range(num_frames):
        phase = 2*math.pi*i/num_frames
        angle = phase if full else math.radians(13.0)*math.sin(phase)
        bob = radius*(.025*math.sin(phase) if full else .02*(math.cos(phase)-1))
        pos = target + (height+bob)*up + radius*(math.cos(angle)*x+math.sin(angle)*y)
        forward = _unit(target-pos)
        right = _unit(np.cross(forward, up))
        mat = np.eye(4)
        mat[:3, :3] = np.stack((right, np.cross(forward, right), forward))
        mat[:3, 3] = -mat[:3, :3] @ pos
        views.append(OrbitPose(f"orbit_{i:03d}", base_view.width, base_view.height,
                               base_view.fx, base_view.fy, base_view.cx, base_view.cy,
                               mat, np.linalg.inv(mat), pos))
    if auto_frame:
        # Reserve a constant margin for the entire ring, including the lowest
        # projected curve above the badge. Frontal scans have peripheral sheets
        # outside the subject, so retain their calibrated field of view.
        extent = 0.
        for v in views:
            xyz = points @ v.w2c[:3, :3].T + v.w2c[:3, 3]
            uv = xyz[:, :2] / xyz[:, 2:] * [2*v.fx/v.width, 2*v.fy/v.height]
            extent = max(extent, np.abs(uv).max())
        factor = min(1., .88/max(extent, 1e-6))
        views = [replace(v, fx=factor*v.fx, fy=factor*v.fy) for v in views]
    return views, "full_360" if full else "orbital_sweep"


def output_pose(view, width):
    """Uniform scale with a centered, even video canvas (allow rounded 4:3 sensors)."""
    if width < 2 or width % 2:
        raise ValueError("MP4 width must be positive and even")
    ratio = view.height/view.width
    if abs(ratio-.75) < .005:
        ratio = .75
    height = 2*math.ceil(width*ratio/2)
    scale = min(width/view.width, height/view.height)
    return replace(view, width=width, height=height, fx=scale*view.fx, fy=scale*view.fy,
                   cx=(width-1)/2+scale*(view.cx-(view.width-1)/2),
                   cy=(height-1)/2+scale*(view.cy-(view.height-1)/2))


def calibrate_surface_temporal_lock(sess, views, num_samples=14):
    """Pool bounded, equal-stride Lab samples and take medians of per-pose cuts."""
    specs = [get_npr_style_preset(name) for name in H13_PORTFOLIO_PRESET_ORDER]
    palette_sizes = {"comic_halftone": 8, "cel_flat_islands": 7, "arch_wash_v2": 5}
    samples, cuts = defaultdict(list), defaultdict(list)
    for idx in np.linspace(0, len(views), min(num_samples, len(views)), endpoint=False, dtype=int):
        pose = views[idx]
        geom, sh = sess.prepare_view_buffers(pose, bg_val=.97)
        layer = sess.get_image_space_layer(pose, geom, sh)
        dc = getattr(geom, "dc_rgb", None)
        if dc is None:
            dc = sh
        owner = boundary_ownership(pose, geom, sess.hr, sess.net, core=layer.fg_core_mask,
                                   paint_rgb=dc, curve_mask=layer.backbone_cov_mask, detail=layer.soft_detail_ink)
        fg = owner.paint_fg
        if not fg.any():
            continue
        scale = max(pose.width, pose.height)/800.
        rgb = _edge_safe_rgb(dc, fg)
        lum = rgb @ np.array([.299, .587, .114], np.float32)
        cavity = _cavity(geom, fg, scale, layer)
        ids = np.flatnonzero(fg)
        ids = ids[::max(1, math.ceil(len(ids)/8192))]
        for spec in specs:
            mode = spec.surface_paint_mode
            if mode in palette_sizes:
                colors = _palette_input(spec, rgb, lum, fg, scale).reshape(-1, 3)[ids]
                samples[mode].append(cv2.cvtColor(np.rint(255*colors[None]).astype(np.uint8),
                                                  cv2.COLOR_RGB2Lab)[0])
            if mode == "noir_shadow_mass":
                zones = (("shadow", spec.noir_shadow_target_frac),)
            elif mode == "comic_halftone":
                zones = [(key, frac) for key, frac, _ in COMIC_ZONES]
            elif mode == "risograph_duotone":
                zones = (("warm", .55),)
            else:
                continue
            light = _key_light_world_dir(pose, spec.light_azimuth_deg, spec.light_elevation_deg,
                                         spec.light_space, sess.cues.gravity_up)
            ndotl = surface_lighting(geom, fg, light, scale)
            score = _tone_score(mode, rgb, lum, ndotl, cavity, fg, scale)
            values = _ranked(score).ravel()[ids]
            for key, fraction in zones:
                cuts[f"{mode}:{key}"].append(np.quantile(values, 1.-fraction))
    if not samples:
        raise ValueError("No foreground found along orbit")
    return SurfaceTemporalLock(
        {k: _fit_lab_centers(np.concatenate(v).astype(np.float32), palette_sizes[k]) for k, v in samples.items()},
        {k: float(np.median(v)) for k, v in cuts.items()})


def _smoothstep(u):
    return u*u*(3.-2.*u)


def style_schedule(index, frames_per_style=18):
    """Return the active preset index, local frame and eased wipe position."""
    if frames_per_style < 2:
        raise ValueError("Each style requires a hold and a transition")
    segment, local = divmod(index, frames_per_style)
    wipe = max(1, round(frames_per_style*7/18))
    u = max(0., (local-frames_per_style+wipe+.5)/wipe)
    return segment % len(LABELS), local, _smoothstep(u)


def blend_style_transition(img_a, img_b, progress):
    """Feathered left-to-right curtain over two aligned uint8 RGB renders."""
    if progress <= 0:
        return img_a
    if progress >= 1:
        return img_b
    h, w = img_a.shape[:2]
    x = np.linspace(0., 1., w, dtype=np.float32)
    y = np.linspace(0., 1., h, dtype=np.float32)
    coord = (.94*x + .16*y[:, None])/1.10
    feather = .085
    distance = progress*(1+2*feather)-feather-coord
    alpha = _smoothstep(np.clip(distance/feather, 0., 1.))[..., None]
    edge = .35*np.exp(-np.square(distance/.008))[..., None]
    mixed = (1.-alpha)*img_a + alpha*img_b
    return np.rint((1.-edge)*mixed + edge*np.float32([255, 237, 194])).astype(np.uint8)


@lru_cache(maxsize=8)
def _font(size):
    for name in ("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def overlay_style_hud(frame, frame_index, frames_per_style=18):
    """Fade through an empty badge at the wipe midpoint and fill the cycle bar."""
    k, local, p = style_schedule(frame_index, frames_per_style)
    h, w = frame.shape[:2]
    scale = w/640
    font = _font(max(8, round(16*scale)))
    margin, pad = max(1, round(16*scale)), max(1, round(14*scale))
    height = max(12, round(34*scale))
    mix = _smoothstep(min(1., max(0., (p-.30)/.40)))
    badge = Image.new("RGBA", (w, height))
    draw = ImageDraw.Draw(badge)
    labels = [LABELS[k], LABELS[(k+1) % len(LABELS)]]
    boxes = [draw.textbbox((0, 0), text, font=font) for text in labels]
    width = round((1-mix)*boxes[0][2]+mix*boxes[1][2])+2*pad
    draw.rounded_rectangle((0, 0, width, height-1), height//2, fill=(18, 22, 30, 199))
    image = Image.fromarray(frame)
    pos = (margin, h-margin-height-5)
    image.paste(badge, pos, badge)
    index = 0 if mix < .5 else 1
    opacity = 1.-2.*mix if index == 0 else 2.*mix-1.
    box = boxes[index]
    mask = Image.new("L", badge.size)
    ImageDraw.Draw(mask).text(((width-box[2])//2, (height-box[3]-box[1])//2),
                              labels[index], font=font, fill=round(255*opacity))
    image.paste((255, 255, 255), (*pos, pos[0]+w, pos[1]+height), mask)
    out = np.array(image)
    gap = max(1, round(3*scale))
    for i in range(len(LABELS)):
        left = round(i*(w+gap)/len(LABELS))
        right = round((i+1)*(w+gap)/len(LABELS))-gap
        amount = min(1., max(0., k-i+(local+1)/frames_per_style))
        out[-5:, left:right] = (52, 63, 76)
        out[-5:, left:left+round(amount*(right-left))] = (235, 182, 98)
    return out


def render_showcase_frames(sess, views, lock, frames_per_style=18):
    """Advance time once per pose. Both styles share buffer identity and EMA input."""
    specs = [get_npr_style_preset(name) for name in H13_PORTFOLIO_PRESET_ORDER]
    if len(views) != len(specs)*frames_per_style:
        raise ValueError("Pose count does not match schedule")
    sess.enable_temporal_stabilization(True)
    sess.reset_temporal_state()
    for index in range(-4, len(views)):
        pose = views[index]
        geom, sh = sess.prepare_view_buffers(pose, bg_val=.97)

        def render(spec):
            # render_view fetches the cached image-space layer on the second pass.
            rgb, _ = sess.render_view(pose, spec, geom_buf=geom, sh_rgb_buf=sh,
                                      supersample=2, surface_temporal_lock=lock)
            return (rgb.clip(0., 1.)*255.+.5).astype(np.uint8)

        if index < 0:
            render(specs[0])
            continue
        k, _, p = style_schedule(index, frames_per_style)
        frame = render(specs[k])
        if p:
            frame = blend_style_transition(frame, render(specs[(k+1) % len(specs)]), p)
        yield overlay_style_hud(frame, index, frames_per_style)


@contextmanager
def _atomic_media(path):
    """Keep the extension so OpenCV can choose the container."""
    dest = resolve_safe_path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, suffix=dest.suffix, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        yield staging
        os.replace(staging, dest)
    finally:
        staging.unlink(missing_ok=True)


def verify_mp4(path, count, size, fps):
    path = resolve_safe_path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not path.stat().st_size or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .01:
            raise ValueError(f"Invalid MP4 header: {path}")
        for i in range(count):
            ok, frame = cap.read()
            if not ok or frame.shape[1::-1] != size:
                raise ValueError(f"Invalid MP4 frame {i}: {path}")
        if cap.read()[0]:
            raise ValueError(f"Extra MP4 frames: {path}")
    finally:
        cap.release()


def write_mp4(path, frames, fps=18):
    size = frames[0].shape[1::-1]
    with _atomic_media(path) as tmp:
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        try:
            if not writer.isOpened():
                raise OSError("Cannot initialize mp4v")
            for frame in frames:
                if frame.shape != (size[1], size[0], 3) or frame.dtype != np.uint8:
                    raise ValueError("Expected uniform uint8 RGB frames")
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        verify_mp4(tmp, len(frames), size, fps)


def verify_gif(path, count, size, duration):
    with Image.open(resolve_safe_path(path)) as im:
        if im.n_frames != count or im.size != size or im.info.get("loop") != 0:
            raise ValueError(f"Invalid GIF: {path}")
        for i in range(count):
            im.seek(i)
            im.load()
            if im.info.get("duration") != duration:
                raise ValueError(f"Unexpected delay on GIF frame {i}")


def write_gif(path, frames, fps=18, width=384):
    """Quantize every other frame against one palette spanning all style holds."""
    h, w = frames[0].shape[:2]
    size = width, round(width*h/w)
    def resize(frame):
        return Image.fromarray(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))

    indices = np.arange(len(LABELS)) + .3
    mosaic = np.hstack([np.asarray(resize(frames[int(i*len(frames)/len(LABELS))])) for i in indices])
    palette = Image.fromarray(mosaic).quantize(colors=256)
    preview = [resize(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames[::2]]
    duration = 10*max(1, round(200/fps))
    with _atomic_media(path) as tmp:
        # Pillow's save_all merges adjacent equal frames. Emit explicit blocks
        # if the global palette has collapsed a small motion to identical pixels.
        if any(a.tobytes() == b.tobytes() for a, b in zip(preview, preview[1:])):
            with tmp.open("wb") as f:
                header, _ = GifImagePlugin.getheader(preview[0], info={"loop": 0})
                f.writelines(header)
                for frame in preview:
                    f.writelines(GifImagePlugin.getdata(frame, duration=duration))
                f.write(b";")
        else:
            preview[0].save(tmp, format="GIF", save_all=True, append_images=preview[1:], duration=duration,
                            loop=0, optimize=False, palette=palette.getpalette())
        verify_gif(tmp, len(preview), size, duration)


def write_filmstrip(path, frames, frames_per_style=18):
    hold = frames_per_style-max(1, round(frames_per_style*7/18))
    rows = [np.hstack(frames[i::frames_per_style]) for i in ((hold-1)//2, (hold+frames_per_style)//2)]
    plate = Image.fromarray(np.vstack(rows))
    with _atomic_media(path) as tmp:
        plate.save(tmp, format="PNG")
        with Image.open(tmp) as check:
            check.verify()


def frame_metrics(frames, frames_per_style=18):
    """Mean absolute channel change in [0, 1], including HUD, before compression."""
    def diff(a, b):
        return float(cv2.absdiff(a, b).mean()/255.)
    pure = [diff(frames[i-1], frames[i]) for i in range(1, len(frames))
            if i % frames_per_style and style_schedule(i, frames_per_style)[2] == 0]
    return dict(mean_pure_frame_rgb_diff=float(np.mean(pure)) if pure else None,
                loop_seam_rgb_diff=diff(frames[-1], frames[0]))
