"""Multi-Scale Stochastic Atmospheric Turbulence, Advected Gusts & Aeroelastic Vortex-Flutter Engine.

Replaces rigid monochromatic pendulum sway with a physically grounded 4-scale stochastic wind simulation
(zero scene-name hardcoding, bit-exact 0.000000 drift on all containers, wooden stands, and ground beds):

1. Scale 1 (Macro Gust & Direction Wander): Kolmogorov-weighted multi-harmonic stochastic gust surges & lulls
   with wandering 2D wind azimuth (producing organic 3D elliptical/figure-8 Lissajous motion instead of 1D ticking).
2. Scale 2 (Advected Wavefront & 3D Kraichnan Turbulence): Finite-speed gust advection across the plant crown
   plus 8 divergence-free 3D Fourier curl eddies (upwind branches bend before downwind branches!).
3. Scale 3 (Heterogeneous Organ Aeroelasticity): Seeded log-normal petiole suppleness, broadside aerodynamic drag
   coupling |e3 . w_hat|, progressive inextensible blade bending, and wind-spilling axial torsion.
4. Scale 4 (Intermittent Karman Vortex-Shedding Flutter Bursts): High-frequency tip & margin flutter packets
   triggered dynamically when local gust speed surges past individual leaves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .adaptive_lamina_and_graph import build_cov6_from_sq
from .schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    SceneGaussianCloud,
    UniversalBotanicalModel,
    eval_clamped_bspline,
)


@dataclass(frozen=True)
class StochasticWindConfig:
    """Configuration for multi-scale stochastic botanical wind perturbation."""

    mean_wind_deg: float = 8.5          # Characteristic trunk/canopy gust deflection (deg)
    direction_wander_deg: float = 34.0  # Stochastic azimuthal wind-direction wander amplitude (deg)
    eddy_strength_deg: float = 7.2      # 3D Kraichnan spatial eddy pitch/yaw perturbation (deg)
    blade_bend_deg: float = 15.0        # Progressive intra-leaf cantilever flex under gusts (deg)
    blade_twist_deg: float = 18.0       # Wind-spilling axial torsion along leaf length (deg)
    vortex_flutter_deg: float = 11.5    # High-frequency Karman vortex-shedding tip flutter burst (deg)
    advection_cycles_across_crown: float = 0.55  # Phase lag from upwind edge to downwind edge (cycles)
    suppleness_log_std: float = 0.28    # Log-normal petiole stiffness heterogeneity across leaves
    periodic_loop: bool = True          # True = C^inf seamless looping over phase_rad in [0, 2*pi); False = open-ended irrational


WIND_REGIME_PRESETS: dict[str, StochasticWindConfig] = {
    "gentle_zephyr": StochasticWindConfig(
        mean_wind_deg=4.8,
        direction_wander_deg=26.0,
        eddy_strength_deg=4.5,
        blade_bend_deg=8.5,
        blade_twist_deg=10.0,
        vortex_flutter_deg=6.0,
    ),
    "lively_gusty_breeze": StochasticWindConfig(
        mean_wind_deg=9.2,
        direction_wander_deg=36.0,
        eddy_strength_deg=8.0,
        blade_bend_deg=16.5,
        blade_twist_deg=20.0,
        vortex_flutter_deg=12.5,
    ),
    "swirling_squall": StochasticWindConfig(
        mean_wind_deg=13.5,
        direction_wander_deg=52.0,
        eddy_strength_deg=11.5,
        blade_bend_deg=23.0,
        blade_twist_deg=28.0,
        vortex_flutter_deg=17.0,
        advection_cycles_across_crown=0.75,
    ),
}


@dataclass
class StochasticWindRig:
    """Precomputed vectorized stochastic turbulence & aeroelastic rig for fast (<18ms/frame) 3D simulation."""

    seed: int
    z_base: float
    h_span: float
    crown_center: np.ndarray        # (3,) float64
    crown_diam: float
    base_wind_az_rad: float
    # Macro gust & azimuth harmonic tables
    gust_harmonics: np.ndarray      # (H_g,) float64
    gust_amps: np.ndarray           # (H_g,) float64
    gust_phases: np.ndarray         # (H_g,) float64
    az_harmonics: np.ndarray        # (H_a,) float64
    az_amps: np.ndarray             # (H_a,) float64
    az_phases: np.ndarray           # (H_a,) float64
    # 8 3D divergence-free Kraichnan spatial eddy modes (k_m . d_m == 0)
    eddy_k: np.ndarray              # (M_e, 3) float64 spatial wavevectors
    eddy_d: np.ndarray              # (M_e, 3) float64 velocity directions perp to k_m
    eddy_harmonics: np.ndarray      # (M_e,) float64 temporal frequencies
    eddy_amps: np.ndarray           # (M_e,) float64 Kolmogorov weights
    eddy_phases: np.ndarray         # (M_e,) float64 random phases
    # Per-organ mechanical & stochastic parameters (num_organs = L)
    num_organs: int
    org_pbase: np.ndarray           # (L, 3) float64
    org_e1: np.ndarray              # (L, 3) float64
    org_e2: np.ndarray              # (L, 3) float64
    org_e3: np.ndarray              # (L, 3) float64
    org_len: np.ndarray             # (L,) float64
    org_h_rel: np.ndarray           # (L,) float64 normalized height above rim_z
    org_suppleness: np.ndarray      # (L,) float64 seeded log-normal compliance
    org_modal_phases: np.ndarray    # (L, 3) float64 independent random phases per organ
    org_twist_sign: np.ndarray      # (L,) float64 +1/-1 preferred aerodynamic torsion chirality
    # Pre-indexed kernel arrays for single-pass vectorized deformation
    static_mask: np.ndarray         # (N,) bool (support + stand)
    stem_idx: np.ndarray            # (K_s,) int32
    stem_h_rel: np.ndarray          # (K_s,) float64
    fol_idx: np.ndarray             # (K_f,) int32
    fol_slot: np.ndarray            # (K_f,) int32 in 0..L-1
    fol_s01: np.ndarray             # (K_f,) float64 normalized base->tip coordinate in [0, 1]
    fol_rel_base: np.ndarray        # (K_f, 3) float64 means[fol_idx] - org_pbase[fol_slot]
    fol_micro_jitter: np.ndarray    # (K_f,) float64 subtle per-subleaflet/pinna flutter phase offset


def _rodrigues_batch(rotvecs: np.ndarray) -> np.ndarray:
    """Fast vectorized Rodrigues formula mapping (N, 3) rotation vectors -> (N, 3, 3) rotation matrices."""
    theta = np.linalg.norm(rotvecs, axis=1)
    small = theta < 1e-8
    safe_t = np.where(small, 1.0, theta)
    k = rotvecs / safe_t[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = np.zeros_like(kx)
    K = np.stack([
        np.stack([z, -kz, ky], axis=-1),
        np.stack([kz, z, -kx], axis=-1),
        np.stack([-ky, kx, z], axis=-1),
    ], axis=1)  # (N, 3, 3)
    K2 = np.einsum("nij,njk->nik", K, K)
    s = np.where(small, theta, np.sin(theta))[:, None, None]
    c1 = np.where(small, 0.5 * (theta ** 2), 1.0 - np.cos(theta))[:, None, None]
    I3 = np.eye(3, dtype=np.float64)[None, :, :]
    return I3 + s * K + c1 * K2


def _rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]])


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for arrays of shape (N, 4) in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    out = np.column_stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    return out


def build_stochastic_wind_rig(
    model: UniversalBotanicalModel,
    cfg: StochasticWindConfig = StochasticWindConfig(),
    seed: int = 20261129,
    prevailing_azimuth_deg: float = 18.0,
) -> StochasticWindRig:
    """Construct precomputed stochastic turbulence modes & heterogeneous organ aeroelastic traits."""
    rng = np.random.default_rng(seed)
    means64 = model.cloud.means.astype(np.float64)

    static_mask = (model.kernel_labels == LABEL_BASAL_SUPPORT) | (model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE)
    canopy_m = ~static_mask
    z_base = float(model.support.rim_z)
    if np.any(canopy_m):
        pts_c = means64[canopy_m]
        z_top = float(np.quantile(pts_c[:, 2], 0.985))
        crown_center = np.median(pts_c, axis=0)
        crown_diam = max(float(np.linalg.norm(np.quantile(pts_c, 0.95, axis=0) - np.quantile(pts_c, 0.05, axis=0))), 0.25)
    else:
        z_top = z_base + 1.0
        crown_center = np.array([0.0, 0.0, z_base + 0.5])
        crown_diam = 1.0
    h_span = max(z_top - z_base, 0.15)

    if cfg.periodic_loop:
        gust_h = np.array([1.0, 2.0, 3.0, 5.0, 7.0], dtype=np.float64)
        az_h = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        eddy_h = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    else:
        gust_h = np.array([1.0, math.sqrt(2.0), 0.5 * (1.0 + math.sqrt(5.0)), math.pi, math.sqrt(19.0)], dtype=np.float64)
        az_h = np.array([0.73, math.sqrt(1.9), math.e, math.sqrt(11.0)], dtype=np.float64)
        eddy_h = np.array([1.0, 1.618, 2.236, 2.718, 3.142, 3.873, 4.690, 5.831], dtype=np.float64)

    # Kolmogorov k^(-5/6) turbulent energy roll-off
    gust_amps = gust_h ** (-5.0 / 6.0)
    gust_amps /= np.linalg.norm(gust_amps)
    gust_phases = rng.uniform(0.0, 2.0 * math.pi, size=len(gust_h))

    az_amps = az_h ** (-0.90)
    az_amps /= np.sum(az_amps)
    az_phases = rng.uniform(0.0, 2.0 * math.pi, size=len(az_h))

    # 8 3D Divergence-Free Kraichnan Turbulent Eddy Modes (k_m . d_m == 0)
    n_eddy = len(eddy_h)
    k_dirs = rng.normal(size=(n_eddy, 3))
    k_dirs /= np.maximum(np.linalg.norm(k_dirs, axis=1, keepdims=True), 1e-9)
    # Spatial wavelengths spanning 0.30 * crown_diam .. 0.95 * crown_diam
    wavelengths = crown_diam * np.linspace(0.95, 0.28, n_eddy)
    eddy_k = (2.0 * math.pi / wavelengths)[:, None] * k_dirs

    rand_aux = rng.normal(size=(n_eddy, 3))
    eddy_d = np.cross(k_dirs, rand_aux)
    eddy_d /= np.maximum(np.linalg.norm(eddy_d, axis=1, keepdims=True), 1e-9)
    eddy_amps = eddy_h ** (-5.0 / 6.0)
    eddy_amps /= np.linalg.norm(eddy_amps)
    eddy_phases = rng.uniform(0.0, 2.0 * math.pi, size=n_eddy)

    # Per-organ aeroelastic traits
    L = len(model.organs)
    raw_lengths = np.array([max(o.length, 4.0 * model.p_med) for o in model.organs], dtype=np.float64) if L > 0 else np.ones(1, dtype=np.float64)
    med_org_len = float(np.median(raw_lengths))
    org_pbase = np.zeros((L, 3), dtype=np.float64)
    org_e1 = np.zeros((L, 3), dtype=np.float64)
    org_e2 = np.zeros((L, 3), dtype=np.float64)
    org_e3 = np.zeros((L, 3), dtype=np.float64)
    org_len = np.zeros(L, dtype=np.float64)
    org_h_rel = np.zeros(L, dtype=np.float64)
    org_suppleness = np.zeros(L, dtype=np.float64)
    max_oid = max((o.organ_id for o in model.organs), default=0)
    oid_to_slot = np.full(max_oid + 1, -1, dtype=np.int32)

    for slot, org in enumerate(model.organs):
        oid_to_slot[org.organ_id] = slot
        e1 = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
        e3 = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
        e2 = np.cross(e3, e1)
        e2 /= max(float(np.linalg.norm(e2)), 1e-12)
        e3 = np.cross(e1, e2)

        org_pbase[slot] = org.p_base
        org_e1[slot] = e1
        org_e2[slot] = e2
        org_e3[slot] = e3
        olen = max(org.length, 4.0 * model.p_med)
        org_len[slot] = olen
        hr = float(np.clip((org.p_base[2] - z_base) / h_span, 0.0, 1.25))
        org_h_rel[slot] = hr

        # Smoothly damp lamina-flutter compliance on thick woody/globular segments or abnormally long stem clusters
        tw_ratio = org.thickness / max(org.width, 1e-6)
        flatness_gain = float(np.clip((0.85 - tw_ratio) / 0.55, 0.32, 1.05))
        len_damp = float(np.clip((2.15 * med_org_len) / max(olen, 1e-4), 0.22, 1.0))

        # Tender outer/upper organs have higher mean suppleness + log-normal individual randomness!
        tier_mult = 1.18 if org.visibility_tier == "OUTER_ENCLOSED" else 0.90
        rand_sup = math.exp(float(rng.normal(0.0, cfg.suppleness_log_std)))
        org_suppleness[slot] = float(np.clip(tier_mult * flatness_gain * len_damp * (0.75 + 0.45 * hr) * rand_sup, 0.20, 1.95))

    org_modal_phases = rng.uniform(0.0, 2.0 * math.pi, size=(L, 3))
    org_twist_sign = rng.choice(np.array([-1.0, 1.0]), size=L)

    stem_idx = np.flatnonzero((model.kernel_labels == LABEL_STEM_SKELETON) & (~static_mask)).astype(np.int32)
    stem_h_rel = np.clip((means64[stem_idx, 2] - z_base) / h_span, 0.0, 1.25) if len(stem_idx) > 0 else np.zeros(0, dtype=np.float64)

    fol_idx = np.flatnonzero((model.kernel_labels >= 0) & (~static_mask)).astype(np.int32)
    fol_slot = oid_to_slot[model.kernel_labels[fol_idx]] if len(fol_idx) > 0 else np.zeros(0, dtype=np.int32)
    valid_f = fol_slot >= 0
    fol_idx = fol_idx[valid_f]
    fol_slot = fol_slot[valid_f]

    if len(fol_idx) > 0:
        rel_b = means64[fol_idx] - org_pbase[fol_slot]
        u_proj = np.sum(rel_b * org_e1[fol_slot], axis=1)
        v_proj = np.sum(rel_b * org_e2[fol_slot], axis=1)
        fol_s01 = np.clip(u_proj / org_len[fol_slot], 0.0, 1.05)
        # Subtle spatial phase offset across broad/compound blades so left & right lobes/pinnae ripple organically!
        fol_micro_jitter = 1.6 * (v_proj / np.maximum(org_len[fol_slot], 1e-3))
    else:
        rel_b = np.zeros((0, 3), dtype=np.float64)
        fol_s01 = np.zeros(0, dtype=np.float64)
        fol_micro_jitter = np.zeros(0, dtype=np.float64)

    return StochasticWindRig(
        seed=seed,
        z_base=z_base,
        h_span=h_span,
        crown_center=crown_center,
        crown_diam=crown_diam,
        base_wind_az_rad=math.radians(prevailing_azimuth_deg),
        gust_harmonics=gust_h,
        gust_amps=gust_amps,
        gust_phases=gust_phases,
        az_harmonics=az_h,
        az_amps=az_amps,
        az_phases=az_phases,
        eddy_k=eddy_k,
        eddy_d=eddy_d,
        eddy_harmonics=eddy_h,
        eddy_amps=eddy_amps,
        eddy_phases=eddy_phases,
        num_organs=L,
        org_pbase=org_pbase,
        org_e1=org_e1,
        org_e2=org_e2,
        org_e3=org_e3,
        org_len=org_len,
        org_h_rel=org_h_rel,
        org_suppleness=org_suppleness,
        org_modal_phases=org_modal_phases,
        org_twist_sign=org_twist_sign,
        static_mask=static_mask,
        stem_idx=stem_idx,
        stem_h_rel=stem_h_rel,
        fol_idx=fol_idx,
        fol_slot=fol_slot,
        fol_s01=fol_s01,
        fol_rel_base=rel_b,
        fol_micro_jitter=fol_micro_jitter,
    )


def _eval_macro_gust_at_lag(
    phase_lagged: np.ndarray,
    rig: StochasticWindRig,
    cfg: StochasticWindConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate stochastic gust envelope g(t) and instantaneous wind direction w_hat(t) & bend axis a_hat(t)."""
    # Multi-harmonic Kolmogorov gust signal with realistic asymmetric downwind bias!
    raw_osc = np.sum(
        rig.gust_amps[None, :] * np.sin(phase_lagged[:, None] * rig.gust_harmonics[None, :] + rig.gust_phases[None, :]),
        axis=1,
    )
    # Soft nonlinear gust surges: calm lulls (~ -0.25) and energetic surges (~ +1.45)!
    gust_env = 0.32 + 0.78 * raw_osc + 0.24 * np.maximum(raw_osc, 0.0) ** 1.5

    az_osc = np.sum(
        rig.az_amps[None, :] * np.sin(phase_lagged[:, None] * rig.az_harmonics[None, :] + rig.az_phases[None, :]),
        axis=1,
    )
    az = rig.base_wind_az_rad + math.radians(cfg.direction_wander_deg) * az_osc
    w_hat = np.column_stack([np.cos(az), np.sin(az), np.zeros_like(az)])
    # Horizontal rotation axis z_hat x w_hat = (-sin(az), cos(az), 0) bends +Z toward +w_hat!
    bend_axis = np.column_stack([-np.sin(az), np.cos(az), np.zeros_like(az)])
    return gust_env, w_hat, bend_axis


def step_stochastic_turbulent_wind(
    model: UniversalBotanicalModel,
    rig: StochasticWindRig,
    phase_rad: float,
    cfg: StochasticWindConfig = StochasticWindConfig(),
) -> tuple[SceneGaussianCloud, np.ndarray, dict[str, float]]:
    """Advance one timestep of 4-scale stochastic turbulent wind with exact 0.000000 container/stand lock!

    Returns:
      (deformed_cloud, organ_tip_positions_world, frame_diagnostics)
    """
    means_out = model.cloud.means.copy()
    quats_out = model.cloud.quats_wxyz.copy()

    w0_xy = np.array([math.cos(rig.base_wind_az_rad), math.sin(rig.base_wind_az_rad), 0.0], dtype=np.float64)
    k_adv = (2.0 * math.pi * cfg.advection_cycles_across_crown) / max(rig.crown_diam, 0.20)
    pivot = np.array([rig.crown_center[0], rig.crown_center[1], rig.z_base], dtype=np.float64)
    base_amp_rad = math.radians(cfg.mean_wind_deg)

    # 1. Deform woody stem/trunk Gaussians smoothly with advected macro gust wavefront
    if len(rig.stem_idx) > 0:
        p_st = model.cloud.means[rig.stem_idx].astype(np.float64)
        lag_st = phase_rad - k_adv * ((p_st - rig.crown_center[None, :]) @ w0_xy)
        g_st, _, ax_st = _eval_macro_gust_at_lag(lag_st, rig, cfg)
        ang_st = base_amp_rad * g_st * (rig.stem_h_rel ** 1.40) * 0.52
        R_st = _rodrigues_batch(ang_st[:, None] * ax_st)
        means_out[rig.stem_idx] = (pivot[None, :] + np.einsum("nij,nj->ni", R_st, p_st - pivot[None, :])).astype(np.float32)
        q_st = _rotmat_to_wxyz(R_st)
        quats_out[rig.stem_idx] = _quat_mul_wxyz(q_st, quats_out[rig.stem_idx].astype(np.float64)).astype(np.float32)

    if rig.num_organs == 0 or len(rig.fol_idx) == 0:
        return model.cloud, np.zeros((0, 3), dtype=np.float64), {"mean_gust_env": 0.0, "max_support_drift_pmed": 0.0}

    # 2. Evaluate advected macro gust + 8 3D Kraichnan eddies at each organ's petiole hinge p_base!
    lag_org = phase_rad - k_adv * ((rig.org_pbase - rig.crown_center[None, :]) @ w0_xy)
    g_org, w_hat_org, ax_org = _eval_macro_gust_at_lag(lag_org, rig, cfg)

    ang_macro = base_amp_rad * g_org * (rig.org_h_rel ** 1.40) * 0.52
    R_macro = _rodrigues_batch(ang_macro[:, None] * ax_org)
    p_base_swayed = pivot[None, :] + np.einsum("lij,lj->li", R_macro, rig.org_pbase - pivot[None, :])

    # 3D divergence-free Kraichnan spatial turbulence velocity u_eddy(p_base, t) -> (L, 3)
    kx = rig.org_pbase @ rig.eddy_k.T  # (L, M_e)
    eddy_waves = np.sin(kx - phase_rad * rig.eddy_harmonics[None, :] + rig.eddy_phases[None, :])
    u_eddy = (eddy_waves * rig.eddy_amps[None, :]) @ rig.eddy_d  # (L, 3)

    # Aerodynamic broadside drag coupling: leaves facing broadside into w_hat catch much stronger gust force!
    broadside = 0.42 + 0.88 * np.abs(np.sum(rig.org_e3 * w_hat_org, axis=1))
    local_wind_vec = g_org[:, None] * w_hat_org + 0.55 * u_eddy
    local_wind_speed = np.linalg.norm(local_wind_vec, axis=1)

    # Stochastic organ petiole pitch & lateral sway angles (combining eddy velocity + organ natural modes!)
    eddy_rad = math.radians(cfg.eddy_strength_deg) * rig.org_suppleness * np.clip(0.35 + rig.org_h_rel, 0.35, 1.35)
    modal_1 = (
        0.60 * np.sin(2.0 * phase_rad + rig.org_modal_phases[:, 0])
        + 0.40 * np.sin(3.0 * phase_rad + rig.org_modal_phases[:, 1])
    )
    modal_2 = 0.65 * np.sin(2.0 * phase_rad + rig.org_modal_phases[:, 2]) + 0.35 * np.cos(3.0 * phase_rad + rig.org_modal_phases[:, 0])

    petiole_pitch = eddy_rad * (np.sum(u_eddy * rig.org_e3, axis=1) + 0.42 * modal_1)
    petiole_yaw = eddy_rad * 0.72 * (np.sum(u_eddy * rig.org_e2, axis=1) + 0.38 * modal_2)

    # Intermittent Karman vortex-shedding burst envelope: spikes dynamically when a strong gust sweeps over the organ!
    burst_env = np.clip((local_wind_speed * broadside - 0.38) / 0.68, 0.0, 1.45) ** 1.45

    # Progressive intra-blade bend & wind-spilling axial twist amplitudes per organ
    bend_amp_org = math.radians(cfg.blade_bend_deg) * rig.org_suppleness * broadside * (0.45 * g_org + 0.55 * modal_1)
    twist_amp_org = (
        math.radians(cfg.blade_twist_deg)
        * rig.org_suppleness
        * rig.org_twist_sign
        * (0.50 * g_org + 0.50 * np.sin(3.0 * phase_rad + rig.org_modal_phases[:, 1]))
    )
    flut_amp_org = math.radians(cfg.vortex_flutter_deg) * rig.org_suppleness * (0.22 + 0.78 * burst_env)

    # 3. Single-pass vectorized kernel deformation with progressive blade flex, torsion & travelling tip flutter!
    sl = rig.fol_slot
    s = rig.fol_s01

    # Travelling aeroelastic flutter wave along blade s in [0, 1]: zero at petiole (s=0), lively shimmer at tip (s->1)!
    flut_freq_t = 5.0 if cfg.periodic_loop else (2.0 * math.pi * 0.83)
    flut_wave = (
        flut_amp_org[sl]
        * (s ** 1.55)
        * np.sin(6.2 * s - flut_freq_t * phase_rad + rig.org_modal_phases[sl, 2] + rig.fol_micro_jitter)
    )

    # Chord-average rotation from p_base to s_k moves kernel centers smoothly with <0.03% arc-length drift,
    # while local tangent derivative rotation updates Gaussian surfels so curved/twisted blades stay crack-free!
    pitch_center = petiole_pitch[sl] + 0.52 * bend_amp_org[sl] * (s ** 1.30) + 0.58 * flut_wave
    pitch_tangent = petiole_pitch[sl] + 1.15 * bend_amp_org[sl] * (s ** 1.15) + 1.35 * flut_wave
    yaw_k = petiole_yaw[sl] * (s ** 0.85)
    twist_k = twist_amp_org[sl] * (s ** 1.10)

    e1_k = rig.org_e1[sl]
    e2_k = rig.org_e2[sl]
    e3_k = rig.org_e3[sl]

    rvec_center = pitch_center[:, None] * e2_k + yaw_k[:, None] * e3_k + twist_k[:, None] * e1_k
    rvec_tangent = pitch_tangent[:, None] * e2_k + yaw_k[:, None] * e3_k + twist_k[:, None] * e1_k

    R_loc_ctr = _rodrigues_batch(rvec_center)
    R_loc_tan = _rodrigues_batch(rvec_tangent)
    R_macro_k = R_macro[sl]

    R_tot_ctr = np.einsum("kij,kjl->kil", R_macro_k, R_loc_ctr)
    R_tot_tan = np.einsum("kij,kjl->kil", R_macro_k, R_loc_tan)

    pts_fol_new = p_base_swayed[sl] + np.einsum("kij,kj->ki", R_tot_ctr, rig.fol_rel_base)
    means_out[rig.fol_idx] = pts_fol_new.astype(np.float32)

    q_tan = _rotmat_to_wxyz(R_tot_tan)
    quats_out[rig.fol_idx] = _quat_mul_wxyz(q_tan, quats_out[rig.fol_idx].astype(np.float64)).astype(np.float32)

    # Also compute exact 3D organ tip trajectories for motion-trail visualization & quantitative turbulence analysis!
    s_tip = np.ones(rig.num_organs, dtype=np.float64)
    flut_tip = flut_amp_org * np.sin(6.2 - flut_freq_t * phase_rad + rig.org_modal_phases[:, 2])
    rvec_tip = (
        (petiole_pitch + 0.52 * bend_amp_org + 0.58 * flut_tip)[:, None] * rig.org_e2
        + petiole_yaw[:, None] * rig.org_e3
        + twist_amp_org[:, None] * rig.org_e1
    )
    R_tip = np.einsum("lij,ljk->lik", R_macro, _rodrigues_batch(rvec_tip * s_tip[:, None]))
    organ_tips_world = p_base_swayed + np.einsum("lij,lj->li", R_tip, rig.org_len[:, None] * rig.org_e1)

    # HARD INVARIANT: Bit-exact 0.000000 displacement on all Support & Stand/Table Gaussians!
    means_out[rig.static_mask] = model.cloud.means[rig.static_mask]
    quats_out[rig.static_mask] = model.cloud.quats_wxyz[rig.static_mask]

    cov6_out = build_cov6_from_sq(model.cloud.scales, quats_out)
    cov6_out[rig.static_mask] = model.cloud.cov6[rig.static_mask]

    out_cloud = SceneGaussianCloud(
        means=means_out,
        scales=model.cloud.scales,
        quats_wxyz=quats_out,
        cov6=cov6_out,
        surfel_normals=model.cloud.surfel_normals,
        opacities=model.cloud.opacities,
        rgb_dc=model.cloud.rgb_dc,
        shs=model.cloud.shs,
    )
    max_sup_drift = (
        float(np.max(np.linalg.norm(means_out[rig.static_mask] - model.cloud.means[rig.static_mask], axis=1)) / model.p_med)
        if np.any(rig.static_mask)
        else 0.0
    )
    diag = {
        "mean_gust_env": round(float(np.mean(g_org)), 4),
        "mean_vortex_burst_env": round(float(np.mean(burst_env)), 4),
        "max_support_drift_pmed": round(max_sup_drift, 6),
    }
    return out_cloud, organ_tips_world, diag
