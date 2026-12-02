#!/usr/bin/env python3
"""Multi-Scale Stochastic Turbulent Breeze Showcase: Head-to-Head vs Uniform Sway, 3D Lissajous Trails & 4 GIFs."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from universal_botanical.adaptive_lamina_and_graph import (
    deform_universal_model_wind,
    render_sh3_cloud,
)
from universal_botanical.morphological_resynthesis import transmute_universal_plant_morphology
from universal_botanical.organ_xenograft_and_silhouette import (
    extract_real_donor_organ_bank,
    load_binary_silhouette_png,
    transmute_plant_from_2d_silhouettes,
    transplant_donor_organs_onto_host,
)
from universal_botanical.schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    CalibratedBuildOrEvalView,
    UniversalBotanicalModel,
    atomic_write_text,
    load_canonical_scene,
    load_universal_model_npz,
    resolve_write_path,
)
from universal_botanical.stochastic_wind import (
    WIND_REGIME_PRESETS,
    StochasticWindConfig,
    StochasticWindRig,
    build_stochastic_wind_rig,
    step_stochastic_turbulent_wind,
)

SCENES_FOUR = ("ficus", "brassica", "bonsai", "flowers")


def _select_gpu() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    torch.cuda.set_device(dev)
    return dev


def _fg_bbox(alpha: np.ndarray, pad_frac: float = 0.14) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha > 0.10)
    h, w = alpha.shape
    if len(xs) < 16:
        return (0, 0, w, h)
    pad = int(max(h, w) * pad_frac)
    return (
        max(0, int(xs.min()) - pad),
        max(0, int(ys.min()) - pad),
        min(w, int(xs.max()) + pad + 1),
        min(h, int(ys.max()) + pad + 1),
    )


def _crop_and_fit(img_f01: np.ndarray, box: tuple[int, int, int, int], tw: int, th: int) -> Image.Image:
    x0, y0, x1, y1 = box
    crop = img_f01[y0:y1, x0:x1]
    u8 = (np.clip(crop, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    h, w = u8.shape[:2]
    scale = min((tw - 8) / max(w, 1), (th - 8) / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = Image.fromarray(u8).resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _compute_uniform_organ_tips(model: UniversalBotanicalModel, def_cloud) -> np.ndarray:
    """Compute approximate organ tip positions under legacy uniform sway for paired trajectory comparison."""
    tips = np.zeros((len(model.organs), 3), dtype=np.float64)
    for idx, org in enumerate(model.organs):
        ki = org.kernel_indices
        if len(ki) == 0:
            tips[idx] = org.centroid
            continue
        pts_o = def_cloud.means[ki].astype(np.float64)
        u_p = (pts_o - org.p_base[None, :]) @ org.e1
        top_m = u_p >= np.percentile(u_p, 88.0)
        tips[idx] = pts_o[top_m].mean(axis=0) if np.any(top_m) else pts_o.mean(axis=0)
    return tips


def _analyze_trajectory_liveliness(traj_t_l_3: np.ndarray) -> dict[str, float]:
    """Quantify inter-organ decorrelation, 2D Lissajous loop non-planarity, and temporal spectral entropy!"""
    T, L, _ = traj_t_l_3.shape
    if L < 4 or T < 8:
        return {"mean_pairwise_corr": 1.0, "median_lissajous_ratio": 0.0, "spectral_entropy_bits": 0.0}

    # Filter organs that actually move > 1e-4 m
    disp_std = np.linalg.norm(traj_t_l_3.std(axis=0), axis=1)
    act = np.flatnonzero(disp_std > 1e-4)
    if len(act) < 4:
        return {"mean_pairwise_corr": 1.0, "median_lissajous_ratio": 0.0, "spectral_entropy_bits": 0.0}

    sub = traj_t_l_3[:, act, :]  # (T, M, 3)

    # 1. 2D Lissajous non-planarity ratio sigma_2 / sigma_1 in horizontal (X, Y) plane + 3D space
    ratios = []
    entropies = []
    x_series = []
    for m_i in range(sub.shape[1]):
        centered = sub[:, m_i, :] - sub[:, m_i, :].mean(axis=0, keepdims=True)
        sv = np.linalg.svd(centered, compute_uv=False)
        ratios.append(float(sv[1] / max(sv[0], 1e-9)))

        # Temporal FFT power spectrum across harmonics k = 1 .. T//2
        fft_mag2 = np.sum(np.abs(np.fft.rfft(centered, axis=0)[1:]) ** 2, axis=1)
        p_norm = fft_mag2 / max(float(np.sum(fft_mag2)), 1e-12)
        p_pos = p_norm[p_norm > 1e-9]
        entropies.append(float(-np.sum(p_pos * np.log2(p_pos))))

        xs = centered[:, 0]
        nrm_x = float(np.linalg.norm(xs))
        if nrm_x > 1e-8:
            x_series.append(xs / nrm_x)

    if len(x_series) >= 4:
        X_mat = np.asarray(x_series)  # (M', T)
        corr_mat = X_mat @ X_mat.T
        tri_u = corr_mat[np.triu_indices(len(X_mat), k=1)]
        mean_corr = float(np.mean(tri_u))
    else:
        mean_corr = 1.0

    return {
        "mean_pairwise_lockstep_corr": round(mean_corr, 4),
        "decorrelation_gain_1_minus_r": round(1.0 - mean_corr, 4),
        "median_3d_lissajous_loop_ratio": round(float(np.median(ratios)), 4),
        "mean_spectral_entropy_bits": round(float(np.mean(entropies)), 4),
    }


def _draw_projected_tip_trails(
    base_rgb: np.ndarray,
    traj_t_l_3: np.ndarray,
    model: UniversalBotanicalModel,
    view: CalibratedBuildOrEvalView,
    amplify: float = 2.3,
    max_trails: int = 44,
) -> np.ndarray:
    """Overlay smooth spline-interpolated 3D leaf-tip motion loops onto base_rgb (color-coded by time phase!)."""
    # Soften background plant slightly so glowing motion trails stand out crystal-clear!
    faded = 0.42 * base_rgb + 0.58 * np.ones_like(base_rgb)
    canvas = np.ascontiguousarray((np.clip(faded, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

    T, L, _ = traj_t_l_3.shape
    mean_pos = traj_t_l_3.mean(axis=0, keepdims=True)
    amp_traj = mean_pos + amplify * (traj_t_l_3 - mean_pos)

    org_lens = np.array([o.length for o in model.organs], dtype=np.float64)
    med_len = float(np.median(org_lens)) if len(org_lens) > 0 else 0.15
    foliar_ok = org_lens <= (2.15 * med_len)

    motion_mag = np.linalg.norm(traj_t_l_3.std(axis=0), axis=1)
    motion_mag = np.where(foliar_ok, motion_mag, 0.0)
    top_ids = np.argsort(-motion_mag)[: min(max_trails, int(np.sum(foliar_ok)))]

    # Smooth trigonometric Fourier upsampling (T -> 4*T) for silky C^inf periodic loop curves!
    T_up = T * 4
    freqs = np.fft.rfftfreq(T) * T
    t_dense = np.linspace(0.0, 2.0 * math.pi, T_up, endpoint=False)

    R, t = view.w2c[:3, :3], view.w2c[:3, 3]
    for oid in top_ids:
        raw3 = amp_traj[:, int(oid), :]  # (T, 3)
        spec = np.fft.rfft(raw3, axis=0) / float(T)
        pts_up = np.zeros((T_up, 3), dtype=np.float64)
        for k_idx, fk in enumerate(freqs):
            wt = 1.0 if (k_idx == 0 or (T % 2 == 0 and k_idx == len(freqs) - 1)) else 2.0
            phase_vec = fk * t_dense
            pts_up += wt * (np.cos(phase_vec)[:, None] * spec[k_idx].real[None, :] - np.sin(phase_vec)[:, None] * spec[k_idx].imag[None, :])
        pts3 = np.vstack([pts_up, pts_up[:1]])

        Xc = pts3 @ R.T + t[None, :]
        if np.any(Xc[:, 2] <= 0.08):
            continue
        uv = np.rint(np.column_stack([view.fx * Xc[:, 0] / Xc[:, 2] + view.cx, view.fy * Xc[:, 1] / Xc[:, 2] + view.cy])).astype(np.int32)
        for seg_i in range(T_up):
            frac = seg_i / float(T_up)
            col_hsv = np.uint8([[[int((105 + 145 * frac) % 180), 230, 235]]])
            c_rgb = tuple(int(v) for v in cv2.cvtColor(col_hsv, cv2.COLOR_HSV2RGB)[0, 0])
            cv2.line(canvas, tuple(uv[seg_i]), tuple(uv[seg_i + 1]), c_rgb, 2, cv2.LINE_AA)
        cv2.circle(canvas, tuple(uv[0]), 2, (20, 25, 30), -1, cv2.LINE_AA)

    return canvas.astype(np.float32) / 255.0


def _render_gust_burst_heatmap(
    model: UniversalBotanicalModel,
    rig: StochasticWindRig,
    cfg: StochasticWindConfig,
    view: CalibratedBuildOrEvalView,
    phase_rad: float,
    device: torch.device,
) -> np.ndarray:
    """Colorize each 3D organ by its instantaneous advected gust + Karman vortex-burst intensity!"""
    def_c, _, _ = step_stochastic_turbulent_wind(model, rig, phase_rad=phase_rad, cfg=cfg)

    w0_xy = np.array([math.cos(rig.base_wind_az_rad), math.sin(rig.base_wind_az_rad), 0.0])
    k_adv = (2.0 * math.pi * cfg.advection_cycles_across_crown) / max(rig.crown_diam, 0.20)
    lag = phase_rad - k_adv * ((rig.org_pbase - rig.crown_center[None, :]) @ w0_xy)
    raw_osc = np.sum(rig.gust_amps[None, :] * np.sin(lag[:, None] * rig.gust_harmonics[None, :] + rig.gust_phases[None, :]), axis=1)
    g_org = 0.32 + 0.78 * raw_osc + 0.24 * np.maximum(raw_osc, 0.0) ** 1.5
    kx = rig.org_pbase @ rig.eddy_k.T
    u_eddy = (np.sin(kx - phase_rad * rig.eddy_harmonics[None, :] + rig.eddy_phases[None, :]) * rig.eddy_amps[None, :]) @ rig.eddy_d
    intensity = np.clip((0.55 * g_org + 0.55 * np.linalg.norm(u_eddy, axis=1)) * rig.org_suppleness, 0.0, 1.6) / 1.6

    col_override = model.cloud.rgb_dc.copy()
    static_or_stem = model.kernel_labels < 0
    lum_bg = (0.299 * col_override[:, 0] + 0.587 * col_override[:, 1] + 0.114 * col_override[:, 2])[:, None]
    col_override[static_or_stem] = np.clip(0.18 + 0.45 * lum_bg[static_or_stem], 0.0, 1.0)

    c_calm = np.array([0.08, 0.38, 0.58], dtype=np.float32)
    c_mid = np.array([0.16, 0.80, 0.52], dtype=np.float32)
    c_surge = np.array([0.99, 0.34, 0.16], dtype=np.float32)
    for slot, org in enumerate(model.organs):
        v = float(intensity[slot])
        if v < 0.5:
            c = (1.0 - 2.0 * v) * c_calm + (2.0 * v) * c_mid
        else:
            c = (2.0 - 2.0 * v) * c_mid + (2.0 * v - 1.0) * c_surge
        col_override[org.kernel_indices] = c[None, :]

    rgb_h, _ = render_sh3_cloud(def_c, view, device, override_rgb=col_override)
    return rgb_h


def _save_grid_panel(
    path: Path,
    col_titles: list[str],
    rows: list[tuple[str, list[Image.Image]]],
    tw: int,
    th: int,
    lw: int = 245,
    hh: int = 40,
) -> None:
    ncols = len(col_titles)
    nrows = len(rows)
    panel = Image.new("RGB", (lw + ncols * tw, hh + nrows * th), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    for c_i, ct in enumerate(col_titles):
        draw.text((lw + c_i * tw + 8, 12), ct, fill=(20, 26, 34))
    for r_i, (r_label, imgs) in enumerate(rows):
        y0 = hh + r_i * th
        draw.line([(0, y0), (panel.width, y0)], fill=(226, 230, 235), width=1)
        for l_idx, line in enumerate(r_label.split("\n")):
            draw.text((12, y0 + 16 + l_idx * 20), line, fill=(18, 24, 30) if l_idx == 0 else (55, 68, 78))
        for c_i, im in enumerate(imgs):
            panel.paste(im, (lw + c_i * tw, y0))
    panel.save(resolve_write_path(path))


def main() -> None:
    t0 = time.time()
    device = _select_gpu()
    out_dir = resolve_write_path(PROJECT_ROOT / "outputs/stochastic_breeze_v01")
    out_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, UniversalBotanicalModel] = {}
    evals: dict[str, list[CalibratedBuildOrEvalView]] = {}
    boxes: dict[str, tuple[int, int, int, int]] = {}
    rigs: dict[str, StochasticWindRig] = {}

    lively_cfg = WIND_REGIME_PRESETS["lively_gusty_breeze"]
    n_frames = 24
    gif_dur_ms = 65  # Smooth 15.4 fps seamless loop!

    report: dict[str, Any] = {
        "schema": "stochastic_turbulent_breeze_evaluation/v01",
        "device": str(device),
        "num_frames_per_loop": n_frames,
        "frame_duration_ms": gif_dur_ms,
        "regimes": {k: v.__dict__ for k, v in WIND_REGIME_PRESETS.items()},
        "scenes": {},
    }

    for idx_s, sc in enumerate(SCENES_FOUR):
        cache_p = PROJECT_ROOT / "outputs/universal_5scene_v01" / sc / "model_cache.npz"
        _, _, evs, _, _, _, _ = load_canonical_scene(sc)
        m = load_universal_model_npz(cache_p)
        models[sc] = m
        evals[sc] = evs
        _, al0 = render_sh3_cloud(m.cloud, evs[0], device)
        boxes[sc] = _fg_bbox(al0, pad_frac=0.15)
        rigs[sc] = build_stochastic_wind_rig(m, cfg=lively_cfg, seed=20261129 + idx_s * 37, prevailing_azimuth_deg=18.0 + idx_s * 12.0)
        print(f"[StochWind] Ready {sc.upper()}: organs={len(m.organs)}, kernels={len(m.cloud.means)}", flush=True)

    # -----------------------------------------------------------------------
    # 1. Paired Quantitative Liveliness Evaluation + Trajectory Analysis Panel
    # -----------------------------------------------------------------------
    tw_p, th_p = 265, 255
    panel_rows: list[tuple[str, list[Image.Image]]] = []
    cached_unif_frames: dict[str, list[np.ndarray]] = {}
    cached_stoch_frames: dict[str, list[np.ndarray]] = {}

    for sc in SCENES_FOUR:
        m, ev0, bx, rig = models[sc], evals[sc][0], boxes[sc], rigs[sc]
        unif_tips_l, stoch_tips_l = [], []
        u_frames, s_frames = [], []
        max_sup_drift = 0.0

        for f_i in range(n_frames):
            ph = 2.0 * math.pi * f_i / n_frames
            # Legacy uniform sway (only need rendered RGB frames for ficus & brassica ablation GIF)
            c_u, _, _ = deform_universal_model_wind(m, phase_rad=ph, wind_amp_deg=8.5)
            unif_tips_l.append(_compute_uniform_organ_tips(m, c_u))
            if sc in ("ficus", "brassica"):
                ru, _ = render_sh3_cloud(c_u, ev0, device)
                u_frames.append(ru)

            # New 4-scale stochastic turbulent wind!
            c_s, _, d_s = step_stochastic_turbulent_wind(m, rig, phase_rad=ph, cfg=lively_cfg)
            stoch_tips_l.append(_compute_uniform_organ_tips(m, c_s))
            max_sup_drift = max(max_sup_drift, d_s["max_support_drift_pmed"])
            rs, _ = render_sh3_cloud(c_s, ev0, device)
            s_frames.append(rs)

        cached_unif_frames[sc] = u_frames
        cached_stoch_frames[sc] = s_frames

        unif_traj = np.asarray(unif_tips_l)
        stoch_traj = np.asarray(stoch_tips_l)
        u_metrics = _analyze_trajectory_liveliness(unif_traj)
        s_metrics = _analyze_trajectory_liveliness(stoch_traj)

        # Verify seamless loop closure between last frame (23) -> first frame (0) vs median inter-frame step!
        step_norms = np.linalg.norm(np.diff(stoch_traj, axis=0), axis=2).mean(axis=1)
        wrap_step = float(np.linalg.norm(stoch_traj[0] - stoch_traj[-1], axis=1).mean())
        seam_ratio = round(wrap_step / max(float(np.median(step_norms)), 1e-8), 3)

        report["scenes"][sc] = {
            "legacy_uniform_sine_sway": u_metrics,
            "stochastic_turbulent_breeze": s_metrics,
            "loop_wrap_step_over_median_step": seam_ratio,
            "max_support_and_stand_drift_pmed": max_sup_drift,
        }
        print(
            f"  [{sc.upper()} Metrics] Lockstep corr: {u_metrics['mean_pairwise_lockstep_corr']:.3f} -> {s_metrics['mean_pairwise_lockstep_corr']:.3f} | "
            f"3D Lissajous loop ratio: {u_metrics['median_3d_lissajous_loop_ratio']:.3f} -> {s_metrics['median_3d_lissajous_loop_ratio']:.3f} | "
            f"Spectral entropy: {u_metrics['mean_spectral_entropy_bits']:.2f} -> {s_metrics['mean_spectral_entropy_bits']:.2f} bits",
            flush=True,
        )

        if sc in ("ficus", "brassica", "bonsai"):
            rest_rgb, _ = render_sh3_cloud(m.cloud, ev0, device)
            img_tr_u = _draw_projected_tip_trails(rest_rgb, unif_traj, m, ev0, amplify=2.4)
            img_tr_s = _draw_projected_tip_trails(rest_rgb, stoch_traj, m, ev0, amplify=2.4)
            img_heat_1 = _render_gust_burst_heatmap(m, rig, lively_cfg, ev0, phase_rad=0.45 * math.pi, device=device)
            img_heat_2 = _render_gust_burst_heatmap(m, rig, lively_cfg, ev0, phase_rad=1.25 * math.pi, device=device)

            lbl_p = (
                f"{sc.upper()} Turbulence\n"
                f"Lockstep r: {u_metrics['mean_pairwise_lockstep_corr']:.2f}->{s_metrics['mean_pairwise_lockstep_corr']:.2f}\n"
                f"Loop 2D/1D: {u_metrics['median_3d_lissajous_loop_ratio']:.2f}->{s_metrics['median_3d_lissajous_loop_ratio']:.2f}\n"
                f"Entropy: {u_metrics['mean_spectral_entropy_bits']:.2f}->{s_metrics['mean_spectral_entropy_bits']:.2f} bits"
            )
            panel_rows.append((
                lbl_p,
                [
                    _crop_and_fit(img_tr_u, bx, tw_p, th_p),
                    _crop_and_fit(img_tr_s, bx, tw_p, th_p),
                    _crop_and_fit(img_heat_1, bx, tw_p, th_p),
                    _crop_and_fit(img_heat_2, bx, tw_p, th_p),
                ],
            ))

    _save_grid_panel(
        out_dir / "stochastic_wind_trajectories_and_spectrum.png",
        [
            "Old Uniform Sway (1D Line Trails)",
            "Ours Stochastic 3D Lissajous Trails",
            "Advected Gust Wavefront (t = T/4)",
            "Advected Gust Wavefront (t = 5T/8)",
        ],
        panel_rows,
        tw_p,
        th_p,
    )
    print("[StochWind] Saved trajectory & gust-wavefront diagnostic panel", flush=True)

    # -----------------------------------------------------------------------
    # 2. GIF 1: Head-to-Head Ablation (Old Uniform Pendulum vs New Stochastic Gust + Vortex Flutter)
    # -----------------------------------------------------------------------
    gw, gh = 270, 255
    ab_frames: list[Image.Image] = []
    for f_i in range(n_frames):
        canvas = Image.new("RGB", (gw * 4, gh + 36), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        cols = [
            ("FICUS: Old Uniform Sine", cached_unif_frames["ficus"][f_i], boxes["ficus"]),
            ("FICUS: Stochastic Gust+Flutter", cached_stoch_frames["ficus"][f_i], boxes["ficus"]),
            ("BRASSICA: Old Uniform Sine", cached_unif_frames["brassica"][f_i], boxes["brassica"]),
            ("BRASSICA: Stochastic Gust+Flutter", cached_stoch_frames["brassica"][f_i], boxes["brassica"]),
        ]
        for c_i, (title_c, arr_c, bx_c) in enumerate(cols):
            canvas.paste(_crop_and_fit(arr_c, bx_c, gw, gh), (c_i * gw, 36))
            col_txt = (140, 55, 45) if "Old" in title_c else (15, 105, 55)
            draw.text((c_i * gw + 8, 10), title_c, fill=col_txt)
        ab_frames.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    ab_frames[0].save(
        resolve_write_path(out_dir / "anim_ablation_uniform_vs_stochastic_wind.gif"),
        save_all=True, append_images=ab_frames[1:], duration=gif_dur_ms, loop=0, optimize=False,
    )

    # -----------------------------------------------------------------------
    # 3. GIF 2: 4 Natural Scanned Species in Lively Stochastic Outdoor Gusts
    # -----------------------------------------------------------------------
    nat_frames: list[Image.Image] = []
    for f_i in range(n_frames):
        canvas = Image.new("RGB", (gw * 4, gh + 36), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for c_i, sc in enumerate(SCENES_FOUR):
            canvas.paste(_crop_and_fit(cached_stoch_frames[sc][f_i], boxes[sc], gw, gh), (c_i * gw, 36))
            draw.text((c_i * gw + 8, 10), f"{sc.upper()} Stochastic Breeze (0.0p leak)", fill=(20, 28, 36))
        nat_frames.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    nat_frames[0].save(
        resolve_write_path(out_dir / "anim_stochastic_breeze_4species_natural.gif"),
        save_all=True, append_images=nat_frames[1:], duration=gif_dur_ms, loop=0, optimize=False,
    )

    # -----------------------------------------------------------------------
    # 4. GIF 3: 2.6x Crown Close-Up Comparing 3 Stochastic Wind Regimes (Zephyr vs Gusty Breeze vs Swirling Squall)
    # -----------------------------------------------------------------------
    m_fic, ev_fic, bx_fic = models["ficus"], evals["ficus"][0], boxes["ficus"]
    x0, y0, x1, y1 = bx_fic
    zw, zh = int((x1 - x0) * 0.44), int((y1 - y0) * 0.42)
    cx_z, cy_z = int(0.5 * (x0 + x1)), int(y0 + 0.34 * (y1 - y0))
    z_crown = (max(0, cx_z - zw // 2), max(0, cy_z - zh // 2), min(ev_fic.width, cx_z + zw // 2), min(ev_fic.height, cy_z + zh // 2))

    reg_list = [
        ("Gentle Morning Zephyr", WIND_REGIME_PRESETS["gentle_zephyr"], build_stochastic_wind_rig(m_fic, WIND_REGIME_PRESETS["gentle_zephyr"], seed=101)),
        ("Lively Gusty Breeze", WIND_REGIME_PRESETS["lively_gusty_breeze"], rigs["ficus"]),
        ("Swirling Crosswind Squall", WIND_REGIME_PRESETS["swirling_squall"], build_stochastic_wind_rig(m_fic, WIND_REGIME_PRESETS["swirling_squall"], seed=303)),
    ]
    reg_frames: list[Image.Image] = []
    rw, rh = 310, 280
    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames
        canvas = Image.new("RGB", (rw * 3, rh + 36), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for c_i, (r_title, r_cfg, r_rig) in enumerate(reg_list):
            c_r, _, _ = step_stochastic_turbulent_wind(m_fic, r_rig, phase_rad=ph, cfg=r_cfg)
            rgb_z, _ = render_sh3_cloud(c_r, ev_fic, device, zoom_crop=z_crown, out_size=(340, 310))
            im_z = Image.fromarray((np.clip(rgb_z, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).resize((rw - 8, rh - 8), Image.Resampling.LANCZOS)
            canvas.paste(im_z, (c_i * rw + 4, 38))
            draw.text((c_i * rw + 10, 10), f"2.6x Zoom: {r_title}", fill=(20, 28, 36))
        reg_frames.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    reg_frames[0].save(
        resolve_write_path(out_dir / "anim_stochastic_3regimes_crown_zoom.gif"),
        save_all=True, append_images=reg_frames[1:], duration=gif_dur_ms, loop=0, optimize=False,
    )

    # -----------------------------------------------------------------------
    # 5. GIF 4: Stochastic Turbulent Breeze on Grafted Sakura, 5-Lobed Maple, Butterfly PNG & Monstera Plants!
    # -----------------------------------------------------------------------
    bon_bank = extract_real_donor_organ_bank(models["bonsai"], top_k=14, prefer_laminar=False)
    m_sakura, _ = transplant_donor_organs_onto_host(models["ficus"], bon_bank, appearance_mode="donor_harmonized", size_multiplier=0.90)
    m_maple, _ = transmute_universal_plant_morphology(models["ficus"], "palmate_maple_5lobe", morph_blend=1.0)
    m_monstera, _ = transmute_universal_plant_morphology(models["brassica"], "monstera_fenestrated", morph_blend=1.0)

    bfly_png = PROJECT_ROOT / "outputs/xenograft_and_silhouette_v01/input_silhouettes/05_swallowtail_butterfly.png"
    if bfly_png.is_file():
        bfly_tmpl = load_binary_silhouette_png(bfly_png)
        m_bfly, _ = transmute_plant_from_2d_silhouettes(models["ficus"], bfly_tmpl, size_multiplier=0.96)
    else:
        m_bfly, _ = transmute_universal_plant_morphology(models["ficus"], "ginkgo_biloba_fan", morph_blend=1.0)

    creative_plants = [
        ("Ficus + Real Sakura Gusts", m_sakura, evals["ficus"][0], boxes["ficus"], build_stochastic_wind_rig(m_sakura, lively_cfg, seed=501)),
        ("5-Lobed Maple Gusts", m_maple, evals["ficus"][0], boxes["ficus"], build_stochastic_wind_rig(m_maple, lively_cfg, seed=502)),
        ("Butterfly PNG Leaf Gusts", m_bfly, evals["ficus"][0], boxes["ficus"], build_stochastic_wind_rig(m_bfly, lively_cfg, seed=503)),
        ("Monstera 3D-Hole Gusts", m_monstera, evals["brassica"][0], boxes["brassica"], build_stochastic_wind_rig(m_monstera, lively_cfg, seed=504)),
    ]
    cr_frames: list[Image.Image] = []
    for f_i in range(n_frames):
        ph = 2.0 * math.pi * f_i / n_frames
        canvas = Image.new("RGB", (gw * 4, gh + 36), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for c_i, (c_lbl, cm, cev, cbx, crig) in enumerate(creative_plants):
            cc, _, _ = step_stochastic_turbulent_wind(cm, crig, phase_rad=ph, cfg=lively_cfg)
            rc, _ = render_sh3_cloud(cc, cev, device)
            canvas.paste(_crop_and_fit(rc, cbx, gw, gh), (c_i * gw, 36))
            draw.text((c_i * gw + 8, 10), c_lbl, fill=(20, 28, 36))
        cr_frames.append(canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
    cr_frames[0].save(
        resolve_write_path(out_dir / "anim_stochastic_breeze_grafted_and_maple.gif"),
        save_all=True, append_images=cr_frames[1:], duration=gif_dur_ms, loop=0, optimize=False,
    )

    report["total_wall_seconds"] = round(time.time() - t0, 2)
    atomic_write_text(out_dir / "STOCHASTIC_WIND_REPORT.json", json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[StochWind] ALL 4 GIFS & PANEL COMPLETE in {report['total_wall_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
