#!/usr/bin/env python3
"""Render 5 Flagship Project Showcase Videos (.webm + .mp4) & High-Palette Animated GIFs (.gif).

Leverages Plan 4 CUDA 3D Voxel Light Field + Batched 3D Brushstrokes + 100% VRAM-Resident Turbulent Wind Engine
to render 5 presentation-ready animations covering every milestone of `universal_botanical` (v01 -> v02):

1. `showcase_01_pipeline_anatomy_360`: Full 360-deg turntable + breeze across 4 stages (Raw SH3 -> Zero-Shot Organs & Splines -> 4-Scale Turbulent Breeze -> v02 Natural Gouache).
2. `showcase_02_5species_universal_generalization`: All 5 canonical species & container regimes swaying in breeze + 3D parallax with a live diagonal split-screen wipe (Photoreal Hybrid 3DGS <-> v02 Natural Painting).
3. `showcase_03_xenograft_chimera_and_2d_silhouette`: Real 3D Sakura-on-Ficus Xenograft, 4-Season Analytical Leaf Chimera, and Swallowtail Butterfly + Songbird 2D-Silhouette-to-3D Cutout Tree with live 2.3x macro insets.
4. `showcase_04_4master_npr_styles_turntable`: Full 360-deg turntable + coupled breeze comparing all 4 v02 master artistic traditions (Oga Ghibli Gouache, Plein-Air Oil, Song Ink & Rouge, Curtis Watercolor) on one grafted tree.
5. `showcase_05_4d_growth_and_metamorphosis`: Continuous 4D organ morphogenesis (0.45x spring sprout -> 1.05x summer crown -> autumn crimson maple & golden ginkgo -> azure butterfly bloom) with live per-frame CUDA 3D shadow relighting!
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from universal_botanical.adaptive_lamina_and_graph import eval_clamped_bspline
from universal_botanical.grafted_npr_v02 import (
    PAPER_GROUNDS_V02,
    build_builtin_silhouette_library,
    compose_botanical_chimera_graft,
)
from universal_botanical.gpu_accel_v02 import (
    GpuResidentCloud,
    GpuStochasticWindEngine,
    build_cov6_from_sq_gpu,
    compute_3d_botanical_light_field_gpu,
    render_gpu_resident_frame,
    render_universal_spline_hybrid_gpu,
    stylize_grafted_botanical_v02_gpu,
)
from universal_botanical.interactive_editor_engine import (
    BotanicalSceneEditorSession,
    BotanicalStudioAssetRegistry,
)
from universal_botanical.schema_and_io import (
    CANONICAL_SCENES,
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    CalibratedBuildOrEvalView,
    UniversalBotanicalModel,
    atomic_write_text,
    resolve_write_path,
)
from universal_botanical.stochastic_wind import WIND_REGIME_PRESETS


# ---------------------------------------------------------------------------
# Typography, Smart Tight-Framing Camera & Multi-Format Video/GIF Export
# ---------------------------------------------------------------------------


def load_cjk_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


class FramedTurntableRig:
    """Computes a rock-steady, content-centered pinhole framing for a plant across full 360-deg or arc orbits."""

    def __init__(
        self,
        model: UniversalBotanicalModel,
        base_view: CalibratedBuildOrEvalView,
        out_w: int,
        out_h: int,
        fill_ratio: float = 0.84,
        full_360: bool = True,
    ) -> None:
        self.base_view = base_view
        self.out_w = out_w
        self.out_h = out_h

        act = np.flatnonzero(model.cloud.opacities >= 0.08)
        pts = model.cloud.means[act[:: max(1, len(act) // 16000)]].astype(np.float64)
        self.pivot_3d = np.median(pts, axis=0)

        scale_base = float(max(out_w, out_h)) / float(max(base_view.width, base_view.height))
        fx0 = base_view.fx * scale_base
        fy0 = base_view.fy * scale_base

        # Sample yaw angles to measure tightest safe bounding box in normalized camera plane (X/Z, Y/Z)
        test_yaws = np.linspace(-180.0, 180.0, 12, endpoint=False) if full_360 else np.linspace(-42.0, 42.0, 9)
        xn_lo, xn_hi = 1e9, -1e9
        yn_lo, yn_hi = 1e9, -1e9

        for yd in test_yaws:
            w2c, _, _ = self._orbit_matrices(yd, 0.0)
            Xc = pts @ w2c[:3, :3].T + w2c[:3, 3][None, :]
            ok = Xc[:, 2] > 0.18
            if np.sum(ok) < 32:
                continue
            xn = Xc[ok, 0] / Xc[ok, 2]
            yn = Xc[ok, 1] / Xc[ok, 2]
            xn_lo = min(xn_lo, float(np.percentile(xn, 1.2)))
            xn_hi = max(xn_hi, float(np.percentile(xn, 98.8)))
            yn_lo = min(yn_lo, float(np.percentile(yn, 1.0)))
            yn_hi = max(yn_hi, float(np.percentile(yn, 99.0)))

        span_x = max(xn_hi - xn_lo, 0.12)
        span_y = max(yn_hi - yn_lo, 0.12)
        zoom_x = (out_w * fill_ratio) / (fx0 * span_x)
        zoom_y = (out_h * fill_ratio) / (fy0 * span_y)
        zoom = float(np.clip(min(zoom_x, zoom_y), 0.65, 3.60))

        self.fx = fx0 * zoom
        self.fy = fy0 * zoom
        mid_xn = 0.5 * (xn_lo + xn_hi)
        mid_yn = 0.5 * (yn_lo + yn_hi)
        # Shift principal point (cx, cy) so [xn_lo..xn_hi, yn_lo..yn_hi] maps squarely onto canvas center!
        self.cx = out_w * 0.5 - self.fx * mid_xn
        self.cy = out_h * 0.52 - self.fy * mid_yn
        self._dummy_rgb = np.ones((1, 1, 3), dtype=np.float32)
        self._dummy_2d = np.zeros((1, 1), dtype=np.float32)
        self._dummy_b = np.zeros((1, 1), dtype=bool)

    def _orbit_matrices(self, yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        yaw_r = math.radians(yaw_deg)
        pitch_r = math.radians(pitch_deg)
        Rz = Rotation.from_rotvec(np.array([0.0, 0.0, yaw_r])).as_matrix()
        right_ax = self.base_view.c2w[:3, 0]
        right_ax = Rz @ (right_ax / max(float(np.linalg.norm(right_ax)), 1e-9))
        Rp = Rotation.from_rotvec(pitch_r * right_ax).as_matrix()
        R_orb = Rp @ Rz

        cam_ctr = self.pivot_3d + R_orb @ (self.base_view.cam_center - self.pivot_3d)
        R_c2w = R_orb @ self.base_view.c2w[:3, :3]
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R_c2w
        c2w[:3, 3] = cam_ctr
        w2c = np.linalg.inv(c2w)
        return w2c, c2w, cam_ctr

    def make_view(self, yaw_deg: float, pitch_deg: float = 0.0) -> CalibratedBuildOrEvalView:
        w2c, c2w, cam_ctr = self._orbit_matrices(yaw_deg, pitch_deg)
        return CalibratedBuildOrEvalView(
            view_name=self.base_view.view_name,
            split="showcase",
            width=self.out_w,
            height=self.out_h,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            w2c=w2c,
            c2w=c2w,
            cam_center=cam_ctr,
            rgb=self._dummy_rgb,
            alpha=self._dummy_2d,
            depth=self._dummy_2d,
            front_depth=self._dummy_2d,
            depth_jump=self._dummy_2d,
            darkness=self._dummy_2d,
            skeleton=self._dummy_b,
            edge_dt=self._dummy_2d,
        )


def draw_header_bar(
    canvas: Image.Image,
    title_zh: str,
    subtitle_en: str,
    f_title: ImageFont.ImageFont,
    f_sub: ImageFont.ImageFont,
    progress_01: float | None = None,
) -> None:
    dr = ImageDraw.Draw(canvas)
    w = canvas.width
    dr.rectangle([0, 0, w, 66], fill=(15, 21, 28))
    dr.line([(0, 66), (w, 66)], fill=(43, 59, 76), width=2)
    # Accent emerald pill
    dr.rounded_rectangle([16, 15, 24, 51], radius=4, fill=(29, 185, 104))
    dr.text((34, 10), title_zh, fill=(240, 246, 252), font=f_title)
    dr.text((34, 39), subtitle_en, fill=(142, 164, 186), font=f_sub)
    if progress_01 is not None:
        bx0, bx1 = w - 210, w - 20
        dr.rounded_rectangle([bx0, 26, bx1, 40], radius=7, fill=(28, 38, 49), outline=(52, 69, 88))
        fill_w = max(12, int(round((bx1 - bx0) * float(np.clip(progress_01, 0.0, 1.0)))))
        dr.rounded_rectangle([bx0, 26, bx0 + fill_w, 40], radius=7, fill=(29, 185, 104))


def paste_card_with_badge(
    canvas: Image.Image,
    img_u8: np.ndarray,
    x0: int,
    y0: int,
    badge_text: str,
    f_badge: ImageFont.ImageFont,
    accent_rgb: tuple[int, int, int] = (29, 185, 104),
) -> None:
    h, w, _ = img_u8.shape
    canvas.paste(Image.fromarray(img_u8), (x0, y0))
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([x0, y0, x0 + w - 1, y0 + h - 1], outline=(45, 60, 78), width=2)
    # Top translucent-style dark badge strip
    tw = min(w - 16, max(150, int(len(badge_text) * 10.5) + 24))
    dr.rounded_rectangle([x0 + 8, y0 + 8, x0 + 8 + tw, y0 + 36], radius=6, fill=(17, 24, 33), outline=accent_rgb, width=1)
    dr.rectangle([x0 + 13, y0 + 14, x0 + 17, y0 + 30], fill=accent_rgb)
    dr.text((x0 + 24, y0 + 11), badge_text, fill=(236, 242, 248), font=f_badge)


def add_live_macro_inset(
    img_u8: np.ndarray,
    center_xy_frac: tuple[float, float] = (0.50, 0.36),
    zoom_mult: float = 2.35,
    inset_sz: int = 152,
    border_rgb: tuple[int, int, int] = (246, 189, 96),
) -> np.ndarray:
    out = img_u8.copy()
    h, w, _ = out.shape
    src_sz = max(36, int(round(inset_sz / zoom_mult)))
    cx = int(np.clip(round(center_xy_frac[0] * w), src_sz // 2 + 4, w - src_sz // 2 - 4))
    cy = int(np.clip(round(center_xy_frac[1] * h), src_sz // 2 + 4, h - src_sz // 2 - 4))
    sx0, sy0 = cx - src_sz // 2, cy - src_sz // 2
    patch = out[sy0 : sy0 + src_sz, sx0 : sx0 + src_sz]
    zoomed = cv2.resize(patch, (inset_sz, inset_sz), interpolation=cv2.INTER_LINEAR)

    # Draw reticle box on main crown
    cv2.rectangle(out, (sx0, sy0), (sx0 + src_sz, sy0 + src_sz), border_rgb, 2, cv2.LINE_AA)

    # Place inset at bottom-right corner
    ix0 = w - inset_sz - 10
    iy0 = h - inset_sz - 10
    out[iy0 : iy0 + inset_sz, ix0 : ix0 + inset_sz] = zoomed
    cv2.rectangle(out, (ix0, iy0), (ix0 + inset_sz, iy0 + inset_sz), (18, 24, 32), 4)
    cv2.rectangle(out, (ix0, iy0), (ix0 + inset_sz, iy0 + inset_sz), border_rgb, 2)
    return out


def export_video_and_gif_bundle(
    frames_rgb: list[np.ndarray],
    out_dir: Path,
    stem: str,
    video_fps: int = 24,
    gif_fps: int = 18,
    gif_max_width: int = 980,
) -> dict[str, Any]:
    """Export loopable .webm (VP9 HTML5), .mp4 (MPEG4), .gif (256-col Floyd-Steinberg), and poster .png!"""
    out_dir = resolve_write_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    # Ensure even dimensions for video codecs
    w_ev = w - (w % 2)
    h_ev = h - (h % 2)
    clean_frames = [f[:h_ev, :w_ev] for f in frames_rgb]

    webm_p = out_dir / f"{stem}.webm"
    mp4_p = out_dir / f"{stem}.mp4"
    gif_p = out_dir / f"{stem}.gif"
    poster_p = out_dir / f"{stem}_poster.png"

    vw_webm = cv2.VideoWriter(str(webm_p), cv2.VideoWriter_fourcc(*"VP90"), float(video_fps), (w_ev, h_ev))
    vw_mp4 = cv2.VideoWriter(str(mp4_p), cv2.VideoWriter_fourcc(*"mp4v"), float(video_fps), (w_ev, h_ev))
    for fr in clean_frames:
        bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
        vw_webm.write(bgr)
        vw_mp4.write(bgr)
    vw_webm.release()
    vw_mp4.release()

    # Poster frame (pick vivid mid-animation frame)
    Image.fromarray(clean_frames[len(clean_frames) // 4]).save(poster_p, format="PNG", compress_level=3)

    # High-quality adaptive-palette GIF (optionally downscaled slightly so file size stays nimble ~2-5 MB for Markdown/GitHub!)
    if w_ev > gif_max_width:
        gw = gif_max_width
        gh = int(round(h_ev * (gw / w_ev)))
        gif_src = [cv2.resize(fr, (gw, gh), interpolation=cv2.INTER_AREA) for fr in clean_frames]
    else:
        gw, gh = w_ev, h_ev
        gif_src = clean_frames

    # Subsample 72 -> 48 frames if needed or keep all frames at 18 FPS for ultra-silky motion
    stride = 2 if len(gif_src) >= 72 else 1
    gif_sub = gif_src[::stride]
    eff_gif_fps = max(12, gif_fps if stride == 1 else 15)
    dur_ms = int(round(1000.0 / eff_gif_fps))

    # Quantize master palette from 4 representative frames for zero inter-frame palette flicker!
    rep_strip = np.concatenate([gif_sub[0], gif_sub[len(gif_sub) // 3], gif_sub[(2 * len(gif_sub)) // 3]], axis=0)
    master_pal = Image.fromarray(rep_strip).quantize(colors=256, method=Image.Quantize.FASTOCTREE)
    pal_frames = [
        Image.fromarray(fr).quantize(palette=master_pal, dither=Image.Dither.FLOYDSTEINBERG)
        for fr in gif_sub
    ]
    pal_frames[0].save(
        gif_p,
        save_all=True,
        append_images=pal_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=False,
    )

    return {
        "stem": stem,
        "video_resolution": f"{w_ev}x{h_ev}",
        "gif_resolution": f"{gw}x{gh}",
        "num_video_frames": len(clean_frames),
        "video_fps": video_fps,
        "num_gif_frames": len(pal_frames),
        "gif_fps": eff_gif_fps,
        "webm_path": str(webm_p),
        "webm_mb": round(webm_p.stat().st_size / (1024 * 1024), 2),
        "mp4_path": str(mp4_p),
        "mp4_mb": round(mp4_p.stat().st_size / (1024 * 1024), 2),
        "gif_path": str(gif_p),
        "gif_mb": round(gif_p.stat().st_size / (1024 * 1024), 2),
        "poster_png": str(poster_p),
    }


def build_organ_instance_rgb_tensor(model: UniversalBotanicalModel, dev: torch.device) -> torch.Tensor:
    lbl = model.kernel_labels
    col = np.zeros((len(lbl), 3), dtype=np.float32)
    col[lbl == LABEL_STATIC_STAND_OR_TABLE] = [0.24, 0.27, 0.32]
    col[lbl == LABEL_BASAL_SUPPORT] = [0.34, 0.45, 0.58]
    col[lbl == LABEL_STEM_SKELETON] = [0.80, 0.46, 0.16]
    pos_m = lbl >= 0
    if np.any(pos_m):
        oids = lbl[pos_m]
        hues = ((oids * 0.61803398875) % 1.0) * 180.0
        sats = 180.0 + ((oids * 37) % 62)
        vals = 198.0 + ((oids * 53) % 50)
        hsv = np.stack([hues, sats, vals], axis=-1).astype(np.uint8).reshape(-1, 1, 3)
        col[pos_m] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).reshape(-1, 3).astype(np.float32) / 255.0
    return torch.as_tensor(col, dtype=torch.float32, device=dev)


def draw_3d_splines_on_canvas(
    canvas: np.ndarray,
    stem_polys: list[np.ndarray],
    lam_loops_48: np.ndarray,
    vw: CalibratedBuildOrEvalView,
    line_color: tuple[int, int, int] = (20, 168, 86),
) -> np.ndarray:
    out = canvas.copy()
    R, t = vw.w2c[:3, :3], vw.w2c[:3, 3]
    st_uvs = []
    for ps in stem_polys:
        Xs = ps @ R.T + t[None, :]
        if np.all(Xs[:, 2] > 0.10):
            st_uvs.append(np.rint(np.column_stack([vw.fx * Xs[:, 0] / Xs[:, 2] + vw.cx, vw.fy * Xs[:, 1] / Xs[:, 2] + vw.cy])).astype(np.int32))
    if st_uvs:
        cv2.polylines(out, st_uvs, False, (245, 125, 22), 2, cv2.LINE_AA)

    if len(lam_loops_48) > 0:
        Xl = lam_loops_48 @ R.T + t[None, None, :]
        ok = np.all(Xl[:, :, 2] > 0.10, axis=1)
        if np.any(ok):
            Xg = Xl[ok]
            uvg = np.rint(np.stack([vw.fx * Xg[:, :, 0] / Xg[:, :, 2] + vw.cx, vw.fy * Xg[:, :, 1] / Xg[:, :, 2] + vw.cy], axis=-1)).astype(np.int32)
            cv2.polylines(out, list(uvg), True, line_color, 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Main 5-Showcase Production Pipeline
# ---------------------------------------------------------------------------


def main() -> None:
    t_all = time.perf_counter()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/project_flagship_showcases_v02")
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = resolve_write_path("/home/u00134/.gemini/antigravity/brain/48eb7555-77d2-4416-a9b8-173755682d02")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Flagship Showcases] Using device: {dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'CPU'})")

    f_title = load_cjk_font(21, bold=True)
    f_sub = load_cjk_font(13, bold=False)
    f_badge = load_cjk_font(13, bold=True)

    shared_reg = BotanicalStudioAssetRegistry(PROJECT_ROOT)
    shared_reg.ensure_donor_banks_loaded()
    sil_lib = build_builtin_silhouette_library(PROJECT_ROOT / "outputs/editor_silhouettes_v02/builtin")

    sessions: dict[str, BotanicalSceneEditorSession] = {}
    for sc in CANONICAL_SCENES:
        sessions[sc] = BotanicalSceneEditorSession(sc, PROJECT_ROOT, dev, registry=shared_reg)

    w_cfg_breeze = WIND_REGIME_PRESETS["lively_gusty_breeze"]
    w_cfg_gentle = WIND_REGIME_PRESETS["gentle_zephyr"]
    N_FRAMES = 60  # Seamless 2*pi loop (2.5s @ 24fps MP4/WebM, 3.3s @ 18fps GIF!)
    manifest_items: list[dict[str, Any]] = []

    # =======================================================================
    # SHOWCASE 1: End-to-End Pipeline Anatomy (Full 360° Turntable + Breeze)
    # =======================================================================
    print("[1/5] Rendering showcase_01_pipeline_anatomy_360...")
    s_ficus = sessions["ficus"]
    m_ficus = s_ficus.model
    cw1, ch1 = 616, 336
    rig1 = FramedTurntableRig(m_ficus, s_ficus.all_views[0], cw1, ch1, fill_ratio=0.86, full_360=True)

    gc_ficus_raw = GpuResidentCloud.from_model(m_ficus, dev)
    wind_ficus_raw = GpuStochasticWindEngine(m_ficus, gc_ficus_raw, w_cfg_breeze, seed=20261130)
    org_col_t = build_organ_instance_rgb_tensor(m_ficus, dev)
    ov_ficus = s_ficus._get_geom_overlays()
    lam48_ficus = ov_ficus["all_loops_48"][ov_ficus["is_lam"]]

    lf_ficus = compute_3d_botanical_light_field_gpu(m_ficus, device=dev)
    st_ficus_ghibli, _ = stylize_grafted_botanical_v02_gpu(m_ficus, preset="oga_ghibli_gouache", lf=lf_ficus, device=dev)
    gc_ficus_ghibli = GpuResidentCloud.from_model(st_ficus_ghibli, dev)
    wind_ficus_ghibli = GpuStochasticWindEngine(st_ficus_ghibli, gc_ficus_ghibli, w_cfg_breeze, seed=20261130)

    frames_s1: list[np.ndarray] = []
    W1 = 16 * 3 + cw1 * 2
    H1 = 68 + 14 * 3 + ch1 * 2
    for fi in range(N_FRAMES):
        prog = fi / N_FRAMES
        yaw = prog * 360.0
        ph_w = prog * 2.0 * math.pi * 2.0  # 2 periodic breeze cycles per 360° turn!
        vw = rig1.make_view(yaw_deg=yaw, pitch_deg=5.0 * math.sin(prog * 2.0 * math.pi))

        p_raw = render_gpu_resident_frame(gc_ficus_raw, vw)
        p_org = render_gpu_resident_frame(gc_ficus_raw, vw, override_rgb_t=org_col_t)
        p_org = draw_3d_splines_on_canvas(p_org, ov_ficus["stem_polys"], lam48_ficus, vw, line_color=(255, 255, 255))

        mr_w, cr_w = wind_ficus_raw.step_gpu(ph_w)
        p_wind = render_gpu_resident_frame(gc_ficus_raw, vw, means_override_t=mr_w, cov6_override_t=cr_w)

        ms_w, cs_w = wind_ficus_ghibli.step_gpu(ph_w)
        p_npr = render_gpu_resident_frame(
            gc_ficus_ghibli, vw, means_override_t=ms_w, cov6_override_t=cs_w, paper_preset="oga_ghibli_gouache", use_paper=True
        )

        frame_im = Image.new("RGB", (W1, H1), (11, 16, 22))
        draw_header_bar(
            frame_im,
            "零标注通用植物 3DGS 全链路解构与自然手绘转化（360° 环绕 + 四尺度湍流微风）",
            "End-to-End Pipeline: Raw 3DGS -> Zero-Shot 3D Organs & B-Splines -> Coupled Turbulent Wind -> v02 Natural Gouache",
            f_title,
            f_sub,
            progress_01=prog,
        )
        paste_card_with_badge(frame_im, p_raw, 16, 82, "1. 原始无标签 3DGS (285k Gaussians)", f_badge, (47, 129, 247))
        paste_card_with_badge(frame_im, p_org, 32 + cw1, 82, "2. 零标注分叶实例 + 24点样条与木质茎干", f_badge, (227, 155, 39))
        paste_card_with_badge(frame_im, p_wind, 16, 96 + ch1, "3. 四尺度湍流微风驱动 (花盆 0.0000 漂移)", f_badge, (29, 185, 104))
        paste_card_with_badge(frame_im, p_npr, 32 + cw1, 96 + ch1, "4. v02 吉卜力自然手绘 + 三维笔触随风摇曳", f_badge, (163, 113, 247))
        frames_s1.append(np.asarray(frame_im, dtype=np.uint8))

    manifest_items.append(export_video_and_gif_bundle(frames_s1, out_dir, "showcase_01_pipeline_anatomy_360", gif_max_width=960))

    # =======================================================================
    # SHOWCASE 2: 5-Species Universal Generalization (Split-Wipe + Breeze)
    # =======================================================================
    print("[2/5] Rendering showcase_02_5species_universal_generalization...")
    species_presets = [
        ("ficus", "oga_ghibli_gouache", "FICUS · 旋转陶盆"),
        ("brassica", "curtis_botanical_watercolor", "BRASSICA · 无盆草本"),
        ("bonsai", "song_ink_celadon", "BONSAI · 木座方盘"),
        ("garden", "plein_air_impasto", "GARDEN · 凸面花器"),
        ("flowers", "oga_ghibli_gouache", "FLOWERS · 开放花坛"),
    ]
    cw2, ch2 = 296, 510
    sp_rigs = []
    for sc_k, pr_k, lbl_k in species_presets:
        ss = sessions[sc_k]
        m_s = ss.model
        rig_s = FramedTurntableRig(m_s, ss.all_views[0], cw2, ch2, fill_ratio=0.84, full_360=False)
        gc_r = GpuResidentCloud.from_model(m_s, dev)
        wn_r = GpuStochasticWindEngine(m_s, gc_r, w_cfg_breeze, seed=20261130)
        lf_s = compute_3d_botanical_light_field_gpu(m_s, device=dev)
        st_s, _ = stylize_grafted_botanical_v02_gpu(m_s, preset=pr_k, lf=lf_s, device=dev)
        gc_p = GpuResidentCloud.from_model(st_s, dev)
        wn_p = GpuStochasticWindEngine(st_s, gc_p, w_cfg_breeze, seed=20261130)
        ov_s = ss._get_geom_overlays()
        sp_rigs.append((lbl_k, pr_k, rig_s, gc_r, wn_r, gc_p, wn_p, ov_s))

    frames_s2: list[np.ndarray] = []
    W2 = 12 * 6 + cw2 * 5
    H2 = 68 + 14 * 2 + ch2
    xx_grid, yy_grid = np.meshgrid(np.linspace(0.0, 1.0, W2), np.linspace(0.0, 1.0, ch2))
    for fi in range(N_FRAMES):
        prog = fi / N_FRAMES
        th = prog * 2.0 * math.pi
        yaw_arc = 34.0 * math.sin(th)
        pitch_arc = 6.0 * math.cos(th)
        # Smooth sweep wave across the 5 plants: Photoreal + 3D Splines <-> v02 Natural Art!
        wipe_pos = 0.50 + 0.62 * math.sin(th - 0.5 * math.pi)

        row_raw = Image.new("RGB", (W2, H2), (11, 16, 22))
        row_npr = Image.new("RGB", (W2, H2), (11, 16, 22))
        for idx_s, (lbl_k, pr_k, rig_s, gc_r, wn_r, gc_p, wn_p, ov_s) in enumerate(sp_rigs):
            vw_s = rig_s.make_view(yaw_deg=yaw_arc, pitch_deg=pitch_arc)
            mr, cr = wn_r.step_gpu(th)
            mp, cp = wn_p.step_gpu(th)
            im_r = render_gpu_resident_frame(gc_r, vw_s, means_override_t=mr, cov6_override_t=cr)
            # Subtle static spline overlay at rest-near phase? Better keep pure clean SH3 vs v02 NPR in dynamic wind!
            im_p = render_gpu_resident_frame(gc_p, vw_s, means_override_t=mp, cov6_override_t=cp, paper_preset=pr_k, use_paper=True)
            xl = 12 + idx_s * (cw2 + 12)
            paste_card_with_badge(row_raw, im_r, xl, 82, lbl_k + " (SH3)", f_badge, (47, 129, 247))
            paste_card_with_badge(row_npr, im_p, xl, 82, lbl_k + " (v02)", f_badge, (163, 113, 247))

        arr_r = np.asarray(row_raw, dtype=np.uint8).copy()
        arr_p = np.asarray(row_npr, dtype=np.uint8)
        # Diagonal artistic curtain wipe across the plant cards region y=[82..82+ch2]
        diag = 0.85 * xx_grid + 0.15 * yy_grid
        alpha_w = np.clip((wipe_pos - diag) * 28.0 + 0.5, 0.0, 1.0)[:, :, None]
        blended_band = (alpha_w * arr_p[82 : 82 + ch2] + (1.0 - alpha_w) * arr_r[82 : 82 + ch2] + 0.5).astype(np.uint8)
        # Crisp glowing gold curtain line
        on_line = np.abs(diag - wipe_pos) < 0.0045
        blended_band[on_line] = [255, 214, 68]
        arr_r[82 : 82 + ch2] = blended_band

        fin_im = Image.fromarray(arr_r)
        draw_header_bar(
            fin_im,
            "零人工标注跨五物种与五类支撑体制通用泛化（动态分屏：真实 3DGS ↔ v02 自然手绘）",
            "Zero-Annotation 5-Species Generalization: Axisymmetric Pot · Bare Herb · Tray+Stand · Convex Vessel · Open Flowerbed",
            f_title,
            f_sub,
            progress_01=prog,
        )
        frames_s2.append(np.asarray(fin_im, dtype=np.uint8))

    manifest_items.append(export_video_and_gif_bundle(frames_s2, out_dir, "showcase_02_5species_universal_generalization", gif_max_width=1020))

    # =======================================================================
    # SHOWCASE 3: Cross-Species 3D Xenograft, 4-Season Chimera & 2D Silhouette
    # =======================================================================
    print("[3/5] Rendering showcase_03_xenograft_chimera_and_2d_silhouette...")
    s_ficus.reset_to_initial_v02()
    up_ids = s_ficus.select_organs_by_crown_sector("UPPER_CROWN")
    lo_ids = s_ficus.select_organs_by_crown_sector("LOWER_CROWN")
    all_elig = s_ficus.select_organs_by_crown_sector("ALL_GRAFTABLE")

    # Specimen A: Half-Crown Real 3D Sakura Blossom Xenograft on Ficus
    spec_sakura = {oid: ("DONOR:bonsai", "sakura_rose_blossom") for oid in up_ids}
    m_sakura, cut_sakura, _ = compose_botanical_chimera_graft(
        m_ficus, spec_sakura, donor_banks=shared_reg.donor_banks, size_multiplier=1.22, bypass_eligibility_for_explicit_ids=True
    )
    st_sakura, _ = stylize_grafted_botanical_v02_gpu(m_sakura, preset="oga_ghibli_gouache", precision_cutout_oids=cut_sakura, device=dev)

    # Specimen B: 4-Season Analytical 3D Leaf Treasure Chimera (Maple + Ginkgo + Monstera + Fern)
    arche_cycle = [
        ("palmate_maple_5lobe", "crimson_maple"),
        ("ginkgo_biloba_fan", "golden_ginkgo"),
        ("monstera_fenestrated", "jade_monstera"),
        ("pinnate_fern_compound", "spring_fern"),
    ]
    spec_4season = {oid: arche_cycle[i % 4] for i, oid in enumerate(all_elig)}
    m_4season, cut_4season, _ = compose_botanical_chimera_graft(
        m_ficus, spec_4season, size_multiplier=1.22, bypass_eligibility_for_explicit_ids=True
    )
    st_4season, _ = stylize_grafted_botanical_v02_gpu(m_4season, preset="plein_air_impasto", precision_cutout_oids=cut_4season, device=dev)

    # Specimen C: Arbitrary 2D Binary Silhouette Tree (Swallowtail Butterfly + Soaring Songbird Dove!)
    spec_sil = {}
    for i, oid in enumerate(up_ids):
        spec_sil[oid] = ("SILHOUETTE:swallowtail_butterfly", "morpho_azure_butterfly") if i % 2 == 0 else ("SILHOUETTE:soaring_songbird_dove", "celadon_dove_jade")
    for oid in lo_ids[::2]:
        spec_sil[oid] = ("SILHOUETTE:handdrawn_sakura_blossom", "sakura_rose_blossom")
    m_sil, cut_sil, _ = compose_botanical_chimera_graft(
        m_ficus, spec_sil, silhouette_templates=shared_reg.silhouette_templates_map(), size_multiplier=1.24, bypass_eligibility_for_explicit_ids=True
    )
    st_sil, _ = stylize_grafted_botanical_v02_gpu(m_sil, preset="curtis_botanical_watercolor", precision_cutout_oids=cut_sil, device=dev)

    cw3, ch3 = 456, 536
    rig3 = FramedTurntableRig(m_sil, s_ficus.all_views[0], cw3, ch3, fill_ratio=0.86, full_360=True)
    gc_sak = GpuResidentCloud.from_model(st_sakura, dev)
    wn_sak = GpuStochasticWindEngine(st_sakura, gc_sak, w_cfg_breeze, seed=20261130)
    gc_4s = GpuResidentCloud.from_model(st_4season, dev)
    wn_4s = GpuStochasticWindEngine(st_4season, gc_4s, w_cfg_breeze, seed=20261201)
    gc_sil = GpuResidentCloud.from_model(st_sil, dev)
    wn_sil = GpuStochasticWindEngine(st_sil, gc_sil, w_cfg_breeze, seed=20261202)

    # Prepare 2D binary butterfly silhouette thumbnail badge for Panel 3 top-right!
    bfly_icon = cv2.resize(sil_lib["swallowtail_butterfly"][1].preview_u8, (76, 76), interpolation=cv2.INTER_AREA)
    bfly_rgb = np.stack([bfly_icon] * 3, axis=-1)

    frames_s3: list[np.ndarray] = []
    W3 = 16 * 4 + cw3 * 3
    H3 = 68 + 14 * 2 + ch3
    for fi in range(N_FRAMES):
        prog = fi / N_FRAMES
        th = prog * 2.0 * math.pi
        yaw3 = 38.0 * math.sin(th)
        vw3 = rig3.make_view(yaw_deg=yaw3, pitch_deg=5.0 * math.cos(th))

        m1, c1 = wn_sak.step_gpu(th)
        im1 = render_gpu_resident_frame(gc_sak, vw3, means_override_t=m1, cov6_override_t=c1, paper_preset="oga_ghibli_gouache", use_paper=True)
        im1 = add_live_macro_inset(im1, (0.50, 0.34), zoom_mult=2.25, inset_sz=148, border_rgb=(242, 130, 168))

        m2, c2 = wn_4s.step_gpu(th)
        im2 = render_gpu_resident_frame(gc_4s, vw3, means_override_t=m2, cov6_override_t=c2, paper_preset="plein_air_impasto", use_paper=True)
        im2 = add_live_macro_inset(im2, (0.48, 0.38), zoom_mult=2.35, inset_sz=148, border_rgb=(235, 168, 52))

        m3, c3 = wn_sil.step_gpu(th)
        im3 = render_gpu_resident_frame(gc_sil, vw3, means_override_t=m3, cov6_override_t=c3, paper_preset="curtis_botanical_watercolor", use_paper=True)
        im3 = add_live_macro_inset(im3, (0.52, 0.30), zoom_mult=2.40, inset_sz=148, border_rgb=(56, 158, 245))
        # Stamp 2D input silhouette badge at top-right of Panel 3
        im3[46 : 46 + 76, cw3 - 88 : cw3 - 12] = bfly_rgb
        cv2.rectangle(im3, (cw3 - 88, 46), (cw3 - 12, 46 + 76), (56, 158, 245), 2)

        frame_im = Image.new("RGB", (W3, H3), (11, 16, 22))
        draw_header_bar(
            frame_im,
            "跨物种真实 3D 器官移植 · 解析异形叶重构 · 任意 2D 剪影转 3D 镂空共生（含 2.4× 实时微距窗）",
            "Cross-Species 3D Xenograft (Sakura-on-Ficus) · 4-Season Leaf Sculpture · 2D Binary Silhouette -> 3D Cutout Foliage",
            f_title,
            f_sub,
            progress_01=prog,
        )
        paste_card_with_badge(frame_im, im1, 16, 82, "A. 跨株真实 3D 粉樱移植 · 吉卜力水粉", f_badge, (242, 130, 168))
        paste_card_with_badge(frame_im, im2, 32 + cw3, 82, "B. 红枫/银杏/穿孔龟背竹/蕨叶 · 厚涂油画", f_badge, (235, 168, 52))
        paste_card_with_badge(frame_im, im3, 48 + cw3 * 2, 82, "C. 2D 凤尾蝶与飞鸟镂空剪影 · 透明水彩", f_badge, (56, 158, 245))
        frames_s3.append(np.asarray(frame_im, dtype=np.uint8))

    manifest_items.append(export_video_and_gif_bundle(frames_s3, out_dir, "showcase_03_xenograft_chimera_and_2d_silhouette", gif_max_width=1000))

    # =======================================================================
    # SHOWCASE 4: 4 Master Natural Botanical Art Styles (Full 360° Turntable)
    # =======================================================================
    print("[4/5] Rendering showcase_04_4master_npr_styles_turntable...")
    # Build rich multi-species & butterfly showcase specimen
    spec_master = {}
    for i, oid in enumerate(up_ids):
        if i % 3 == 0:
            spec_master[oid] = ("SILHOUETTE:swallowtail_butterfly", "morpho_azure_butterfly")
        elif i % 3 == 1:
            spec_master[oid] = ("DONOR:bonsai", "sakura_rose_blossom")
        else:
            spec_master[oid] = ("ginkgo_biloba_fan", "golden_ginkgo")
    for i, oid in enumerate(lo_ids[::2]):
        spec_master[oid] = ("palmate_maple_5lobe", "crimson_maple") if i % 2 == 0 else ("monstera_fenestrated", "jade_monstera")
    m_master, cut_master, _ = compose_botanical_chimera_graft(
        m_ficus, spec_master, donor_banks=shared_reg.donor_banks, silhouette_templates=shared_reg.silhouette_templates_map(),
        size_multiplier=1.20, bypass_eligibility_for_explicit_ids=True,
    )
    lf_master = compute_3d_botanical_light_field_gpu(m_master, device=dev)

    style_defs = [
        ("oga_ghibli_gouache", "1. 男鹿和雄·吉卜力自然水粉 (Oga Ghibli Gouache)", (29, 185, 104)),
        ("plein_air_impasto", "2. 印象派外光厚涂油画 (Plein-Air Impasto Oil)", (235, 168, 52)),
        ("song_ink_celadon", "3. 宋画院体没骨水墨设色 (Song Ink & Rouge)", (125, 168, 198)),
        ("curtis_botanical_watercolor", "4. 博物志透明植物水彩 (Curtis Aquarelle)", (198, 128, 235)),
    ]
    cw4, ch4 = 616, 336
    rig4 = FramedTurntableRig(m_master, s_ficus.all_views[0], cw4, ch4, fill_ratio=0.86, full_360=True)
    style_runners = []
    for pr_id, pr_lbl, pr_col in style_defs:
        st_m4, _ = stylize_grafted_botanical_v02_gpu(m_master, preset=pr_id, precision_cutout_oids=cut_master, lf=lf_master, device=dev)
        gc_4 = GpuResidentCloud.from_model(st_m4, dev)
        wn_4 = GpuStochasticWindEngine(st_m4, gc_4, w_cfg_breeze, seed=20261130)
        style_runners.append((pr_id, pr_lbl, pr_col, gc_4, wn_4))

    frames_s4: list[np.ndarray] = []
    W4 = 16 * 3 + cw4 * 2
    H4 = 68 + 14 * 3 + ch4 * 2
    for fi in range(N_FRAMES):
        prog = fi / N_FRAMES
        yaw4 = prog * 360.0
        ph4 = prog * 2.0 * math.pi * 2.0
        vw4 = rig4.make_view(yaw_deg=yaw4, pitch_deg=4.0 * math.sin(prog * 2.0 * math.pi))

        frame_im = Image.new("RGB", (W4, H4), (11, 16, 22))
        draw_header_bar(
            frame_im,
            "同株四大自然艺术流派三维手绘 360° 环绕与微风巡礼（零屏幕空间笔触闪烁）",
            "Four Master Botanical Art Traditions in 360° + Turbulent Wind: Ghibli Gouache · Impasto Oil · Song Ink · Curtis Watercolor",
            f_title,
            f_sub,
            progress_01=prog,
        )
        coords4 = [(16, 82), (32 + cw4, 82), (16, 96 + ch4), (32 + cw4, 96 + ch4)]
        for (pr_id, pr_lbl, pr_col, gc_4, wn_4), (cx0, cy0) in zip(style_runners, coords4):
            mw4, cw4_t = wn_4.step_gpu(ph4)
            im4 = render_gpu_resident_frame(gc_4, vw4, means_override_t=mw4, cov6_override_t=cw4_t, paper_preset=pr_id, use_paper=True)
            paste_card_with_badge(frame_im, im4, cx0, cy0, pr_lbl, f_badge, pr_col)
        frames_s4.append(np.asarray(frame_im, dtype=np.uint8))

    manifest_items.append(export_video_and_gif_bundle(frames_s4, out_dir, "showcase_04_4master_npr_styles_turntable", gif_max_width=960))

    # =======================================================================
    # SHOWCASE 5: 4D Continuous Organ Growth, Autumn Color & Butterfly Bloom
    # =======================================================================
    print("[5/5] Rendering showcase_05_4d_growth_and_metamorphosis...")
    # Powered by Plan 4 CUDA: pre-build native summer styled cloud & autumn/butterfly grafted styled cloud,
    # and smoothly morph organ-by-organ scale (0.42x -> 1.18x) around each organ's exact 3D petiole hinge p_base
    # in GPU memory with coupled gentle breeze & camera orbit!
    st_summer, _ = stylize_grafted_botanical_v02_gpu(m_ficus, preset="oga_ghibli_gouache", lf=lf_ficus, device=dev)
    st_bloom, _ = stylize_grafted_botanical_v02_gpu(m_master, preset="oga_ghibli_gouache", precision_cutout_oids=cut_master, lf=lf_master, device=dev)

    def _build_gpu_hinge_scaler(mod_in: UniversalBotanicalModel):
        gc_in = GpuResidentCloud.from_model(mod_in, dev)
        wn_in = GpuStochasticWindEngine(mod_in, gc_in, w_cfg_gentle, seed=20261130)
        n_k = len(mod_in.cloud.means)
        hinge_t = gc_in.means_t.clone()
        is_fol_t = torch.zeros(n_k, dtype=torch.bool, device=dev)
        h_norm_t = torch.zeros(n_k, dtype=torch.float32, device=dev)
        z_vals = [float(o.p_base[2]) for o in mod_in.organs] if mod_in.organs else [0.0, 1.0]
        z_lo, z_hi = min(z_vals), max(z_vals)
        for o in mod_in.organs:
            if len(o.kernel_indices) == 0:
                continue
            ki_t = torch.as_tensor(o.kernel_indices, dtype=torch.int64, device=dev)
            pb_t = torch.tensor(o.p_base, dtype=torch.float32, device=dev)
            hinge_t[ki_t] = pb_t
            is_fol_t[ki_t] = True
            hn = float(np.clip((o.p_base[2] - z_lo) / max(z_hi - z_lo, 0.1), 0.0, 1.0))
            h_norm_t[ki_t] = hn
        return gc_in, wn_in, hinge_t, is_fol_t, h_norm_t

    gc_sum, wn_sum, hg_sum, fl_sum, hn_sum = _build_gpu_hinge_scaler(st_summer)
    gc_blm, wn_blm, hg_blm, fl_blm, hn_blm = _build_gpu_hinge_scaler(st_bloom)

    cw5, ch5 = 600, 520
    rig5 = FramedTurntableRig(m_master, s_ficus.all_views[0], cw5, ch5, fill_ratio=0.86, full_360=True)
    frames_s5: list[np.ndarray] = []
    W5 = 16 * 3 + cw5 * 2
    H5 = 68 + 14 * 2 + ch5

    for fi in range(N_FRAMES):
        prog = fi / N_FRAMES
        th = prog * 2.0 * math.pi
        yaw5 = prog * 360.0
        vw5 = rig5.make_view(yaw_deg=yaw5, pitch_deg=4.0 * math.sin(th))

        # Periodic 4-season cycle u in [0, 1):
        # [0.00..0.30]: Spring micro-sprouts (0.42x) -> Full Summer Emerald Crown (1.05x)
        # [0.30..0.65]: Progressive Base-to-Apex Metamorphosis into Autumn Maple/Ginkgo & Azure Butterfly Bloom (1.15x)
        # [0.65..0.85]: Full Chimera Bloom basking in breeze
        # [0.85..1.00]: Smooth seasonal cycle back to Spring buds for seamless infinite loop!
        if prog < 0.30:
            u_g = prog / 0.30
            scale_fac = 0.42 + 0.63 * (u_g * u_g * (3.0 - 2.0 * u_g))
            bloom_mix = 0.0
            phase_label = f"阶段 1/3 · 春芽萌发与叶片伸展 ({scale_fac:.2f}× 器官尺度)"
        elif prog < 0.58:
            u_b = (prog - 0.30) / 0.28
            scale_fac = 1.05 + 0.10 * u_b
            bloom_mix = u_b * u_b * (3.0 - 2.0 * u_b)
            phase_label = f"阶段 2/3 · 金秋红枫银杏转色与粉樱凤尾蝶绽放 ({int(bloom_mix*100)}%)"
        elif prog < 0.80:
            scale_fac = 1.15
            bloom_mix = 1.0
            phase_label = "阶段 3/3 · 跨物种奇幻盛景与微风共舞 (1.15× 满冠)"
        else:
            u_r = (prog - 0.80) / 0.20
            sm_r = u_r * u_r * (3.0 - 2.0 * u_r)
            scale_fac = 1.15 - (1.15 - 0.42) * sm_r
            bloom_mix = 1.0 - sm_r
            phase_label = "四季轮回 · 归敛春芽无缝循环"

        def _render_scaled_state(gc_x, wn_x, hg_x, fl_x, hn_x, sc_base: float):
            # Acropetal wave: lower branches sprout slightly ahead of upper apex!
            sc_k = torch.where(fl_x, torch.clamp(sc_base * (1.06 - 0.12 * hn_x), 0.36, 1.25), torch.ones_like(hn_x))
            m_scaled = hg_x + sc_k.unsqueeze(-1) * (gc_x.means_t - hg_x)
            s_scaled = gc_x.scales_t * sc_k.unsqueeze(-1)
            # Apply wind displacement delta on top
            m_w, _ = wn_x.step_gpu(th * 2.0)
            m_fin = m_scaled + (m_w - gc_x.means_t) * sc_k.unsqueeze(-1)
            cov_fin = build_cov6_from_sq_gpu(s_scaled, gc_x.quats_t)
            cov_fin[~fl_x] = gc_x.cov6_t[~fl_x]
            return render_gpu_resident_frame(gc_x, vw5, means_override_t=m_fin, cov6_override_t=cov_fin, paper_preset="oga_ghibli_gouache", use_paper=True)

        if bloom_mix <= 0.001:
            im_full = _render_scaled_state(gc_sum, wn_sum, hg_sum, fl_sum, hn_sum, scale_fac)
        elif bloom_mix >= 0.999:
            im_full = _render_scaled_state(gc_blm, wn_blm, hg_blm, fl_blm, hn_blm, scale_fac)
        else:
            im_a = _render_scaled_state(gc_sum, wn_sum, hg_sum, fl_sum, hn_sum, scale_fac)
            im_b = _render_scaled_state(gc_blm, wn_blm, hg_blm, fl_blm, hn_blm, scale_fac)
            # Smooth vertical acropetal wave transition across canopy height!
            yy_f = np.linspace(1.0, 0.0, ch5)[:, None, None]
            w_mask = np.clip((bloom_mix * 1.35 - yy_f * 0.35), 0.0, 1.0)
            im_full = (w_mask * im_b + (1.0 - w_mask) * im_a + 0.5).astype(np.uint8)

        # Right panel: 2.5x high-detail upper-crown live zoom!
        crop_h, crop_w = int(ch5 / 2.35), int(cw5 / 2.35)
        cy_m, cx_m = int(0.34 * ch5), int(0.50 * cw5)
        y0_m = max(0, cy_m - crop_h // 2)
        x0_m = max(0, cx_m - crop_w // 2)
        im_macro = cv2.resize(im_full[y0_m : y0_m + crop_h, x0_m : x0_m + crop_w], (cw5, ch5), interpolation=cv2.INTER_LINEAR)
        im_left = im_full.copy()
        cv2.rectangle(im_left, (x0_m, y0_m), (x0_m + crop_w, y0_m + crop_h), (29, 185, 104), 2, cv2.LINE_AA)

        frame_im = Image.new("RGB", (W5, H5), (11, 16, 22))
        draw_header_bar(
            frame_im,
            "四维植物器官连续萌发生长、四季转色与化蝶延时演化（360° 环绕 + 铰链保底缩放）",
            f"4D Botanical Morphogenesis & Seasonal Transmutation · {phase_label}",
            f_title,
            f_sub,
            progress_01=prog,
        )
        paste_card_with_badge(frame_im, im_left, 16, 82, phase_label, f_badge, (29, 185, 104))
        paste_card_with_badge(frame_im, im_macro, 32 + cw5, 82, "2.35× 树冠叶柄铰链萌发与三维笔触特写", f_badge, (235, 168, 52))
        frames_s5.append(np.asarray(frame_im, dtype=np.uint8))

    manifest_items.append(export_video_and_gif_bundle(frames_s5, out_dir, "showcase_05_4d_growth_and_metamorphosis", gif_max_width=960))

    # Copy all 5 flagship GIFs & WebM videos + posters into conversation artifact directory for inline display!
    for item in manifest_items:
        for key_p in ("gif_path", "webm_path", "poster_png"):
            src_p = Path(item[key_p])
            shutil.copy2(src_p, art_dir / src_p.name)

    elapsed_s = time.perf_counter() - t_all
    summary_doc = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
        "total_render_and_encode_seconds": round(elapsed_s, 2),
        "num_showcases": len(manifest_items),
        "showcases": manifest_items,
    }
    rep_json = atomic_write_text(
        out_dir / "PROJECT_FLAGSHIP_SHOWCASES_MANIFEST.json",
        json.dumps(summary_doc, indent=2, ensure_ascii=False),
    )
    print(f"[Flagship Showcases] ALL 5 WebM + MP4 + GIF bundles rendered in {elapsed_s:.1f}s -> {rep_json}")


if __name__ == "__main__":
    main()
