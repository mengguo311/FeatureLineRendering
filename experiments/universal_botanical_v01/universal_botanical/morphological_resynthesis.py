"""Radical Organ-Level 3D Leaf Morphological Re-Synthesis & Scale Remodeling Engine.

Instead of merely tweaking colors or stretching existing Gaussians, this module leverages the isolated
per-organ 3D Gaussian sets to:
1. Distill each real leaf's intrinsic photorealistic appearance & degree-3 Spherical Harmonics field M_o(xi, eta)
   in boundary-normalized leaf coordinates (preserving authentic chlorophyll shading, crown lighting & sheen).
2. Completely re-synthesize each leaf's 3D geometric size, 2D silhouette/fenestration topology, genus/pinna count,
   and 3D curvature manifold anchored at its exact anatomical petiole hinge p_base_o (with 0.000000 drift on
   pots, stands, ground beds, and woody trunks!).

Supported Radical 3D Morphological Archetypes (zero scene-name hardcoding):
- 'dwarf_micro_04x'        : 0.42x miniature bonsai micro-foliage remodeling (exposes hidden branch architecture)
- 'giant_macro_20x'        : 2.05x giant fiddle-leaf / tropical elephant-ear macro-blade remodeling
- 'palmate_maple_5lobe'    : Deeply 5-lobed palmate maple leaf (*Acer palmatum*) with sharp V-sinuses & 5 3D rib pleats
- 'ginkgo_biloba_fan'      : Wide cuneate fan leaf (*Ginkgo biloba*) with slender petiole & deep central apical cleft
- 'monstera_fenestrated'   : Giant tropical *Monstera deliciosa* blade with pinnate marginal splits & oval 3D holes
- 'pinnate_fern_compound'  : Topological 1-to-9 split into a curved 3D rachis bearing 9 discrete lanceolate pinnae
- 'origami_lotus_pleated'  : 3D chevron-accordion origami V-pleated & cupped botanical sculpture
- 'helical_corkscrew_360'  : 320-degree 3D helical corkscrew ribbon with coiled tendril apex
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .adaptive_lamina_and_graph import build_cov6_from_sq
from .schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    AdaptiveOrganPatch,
    SceneGaussianCloud,
    UniversalBotanicalModel,
)

SH_C0 = 0.28209479177387814

ARCHETYPE_ORDER: tuple[str, ...] = (
    "dwarf_micro_04x",
    "giant_macro_20x",
    "palmate_maple_5lobe",
    "ginkgo_biloba_fan",
    "monstera_fenestrated",
    "pinnate_fern_compound",
    "origami_lotus_pleated",
    "helical_corkscrew_360",
)

ARCHETYPE_TITLES: dict[str, str] = {
    "dwarf_micro_04x": "0.42x Dwarf Micro-Leaf",
    "giant_macro_20x": "2.05x Giant Macro-Blade",
    "palmate_maple_5lobe": "5-Lobed Palmate Maple",
    "ginkgo_biloba_fan": "Bilobed Ginkgo Fan",
    "monstera_fenestrated": "Fenestrated Monstera",
    "pinnate_fern_compound": "9-Pinnae Compound Frond",
    "origami_lotus_pleated": "3D Origami V-Pleat Cup",
    "helical_corkscrew_360": "320-deg 3D Corkscrew",
}


# ---------------------------------------------------------------------------
# 1. Analytical 2D Domain Indicator Omega(s, tau) & Aspect Specifications
# ---------------------------------------------------------------------------


def _archetype_dimensions(
    archetype: str,
    orig_L: float,
    orig_W: float,
    plant_span: float,
    p_med: float,
    morph_blend: float = 1.0,
) -> tuple[float, float]:
    """Compute target (L_new, W_new) blending smoothly with morph_blend in [0, 1]."""
    b = float(np.clip(morph_blend, 0.0, 1.0))
    max_cap_L = 0.34 * plant_span

    if archetype == "dwarf_micro_04x":
        t_L = max(0.40 * orig_L, 5.0 * p_med)
        t_W = max(0.38 * orig_W, 3.5 * p_med)
    elif archetype == "giant_macro_20x":
        t_L = min(1.82 * orig_L, 0.28 * plant_span)
        t_W = min(max(1.95 * orig_W, 0.72 * t_L), 0.24 * plant_span)
    elif archetype == "palmate_maple_5lobe":
        t_L = min(0.94 * orig_L, 0.17 * plant_span)
        t_W = 1.04 * t_L  # True palmate maple star aspect ratio W/L ~ 1.04 with airy inter-leaf spacing!
    elif archetype == "ginkgo_biloba_fan":
        t_L = min(0.88 * orig_L, 0.16 * plant_span)
        t_W = 1.14 * t_L  # Wide bilobed Ginkgo fan W/L ~ 1.14!
    elif archetype == "monstera_fenestrated":
        t_L = min(1.16 * orig_L, 0.21 * plant_span)
        t_W = 0.88 * t_L  # Cordate Monstera blade with clear sky visibility through 3D holes!
    elif archetype == "pinnate_fern_compound":
        t_L = min(1.08 * orig_L, 0.20 * plant_span)
        t_W = 0.78 * t_L  # Compound 9-pinnae frond
    elif archetype == "origami_lotus_pleated":
        t_L = min(0.98 * orig_L, 0.18 * plant_span)
        t_W = max(1.12 * orig_W, 0.84 * t_L)
    elif archetype == "helical_corkscrew_360":
        t_L = min(1.22 * orig_L, 0.22 * plant_span)
        t_W = max(min(0.42 * orig_W, 0.26 * t_L), 4.0 * p_med)
    else:
        raise ValueError(f"Unknown morphological archetype: {archetype}")

    L_out = (1.0 - b) * orig_L + b * t_L
    W_out = (1.0 - b) * orig_W + b * t_W
    return float(max(L_out, 5.0 * p_med)), float(max(W_out, 3.5 * p_med))


def eval_archetype_domain_and_3d_surface(
    archetype: str,
    s: np.ndarray,
    tau: np.ndarray,
    L_t: float,
    W_t: float,
    e1: np.ndarray,
    e2: np.ndarray,
    e3: np.ndarray,
    p_base: np.ndarray,
    morph_blend: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate domain membership mask, 3D surface positions S(s, tau), and normalized intrinsic lookup (xi, eta).

    Args:
      s: (G,) float64 longitudinal parameter in [0, 1]
      tau: (G,) float64 lateral parameter in [-1, 1]
    Returns:
      inside_mask: (G,) bool
      pts_3d: (G, 3) float64 world coordinates
      eta_tex: (G,) float64 normalized lateral texture lookup in [-1, 1]
    """
    b = float(np.clip(morph_blend, 0.0, 1.0))
    u = s * L_t
    v = tau * (0.5 * W_t)
    abs_tau = np.abs(tau)

    # Gravity-aware downward direction in (e3)
    down_sgn = -1.0 if e3[2] >= 0.0 else 1.0

    # Baseline simple ovate-lanceolate half-width envelope in tau-units [0, 1]
    base_env = np.sin(np.pi * np.clip(s, 0.0, 1.0) ** 0.80)

    if archetype == "dwarf_micro_04x":
        env = 0.96 * np.sin(np.pi * (s ** 0.78))
        inside = (s >= 0.02) & (s <= 0.99) & (abs_tau <= env)
        w = b * (0.06 * L_t * down_sgn * (s ** 1.8) + 0.05 * W_t * (tau ** 2))
        eta_tex = np.clip(tau / np.maximum(env, 0.08), -1.0, 1.0)

    elif archetype == "giant_macro_20x":
        # Fiddle-leaf / elephant-ear obovate-cordate silhouette: broad distal belly + slight waist + basal auricles!
        fiddle_env = (
            0.88 * np.sin(np.pi * (s ** 0.68))
            + 0.20 * np.exp(-((s - 0.74) / 0.18) ** 2)
            - 0.14 * np.exp(-((s - 0.36) / 0.12) ** 2)
        )
        env = (1.0 - b) * base_env + b * np.clip(fiddle_env, 0.0, 1.0)
        petiole = (s <= 0.09) & (abs_tau <= 0.055)
        inside = petiole | ((s > 0.06) & (s <= 0.99) & (abs_tau <= env))
        # Vaulted primary & secondary inter-vein embossing + lush tropical gravity droop
        rib_vault = 0.028 * L_t * np.abs(np.sin(11.0 * (s - 0.25 * abs_tau))) * (1.0 - 0.4 * abs_tau)
        w = b * (0.20 * L_t * down_sgn * (s ** 1.9) - 0.08 * W_t * (tau ** 2) + rib_vault)
        eta_tex = np.clip(tau / np.maximum(env, 0.08), -1.0, 1.0)

    elif archetype == "palmate_maple_5lobe":
        # 5-lobed Acer palmatum star radiating from palmate hub at s_hub = 0.20!
        dx = s - 0.20
        dy = tau * (0.5 * W_t / max(L_t, 1e-4))
        r_pol = np.hypot(dx, dy) / 0.80
        phi = np.arctan2(dy, dx)  # [-pi, pi], 0 = central apex lobe

        lobe_angles = np.array([0.0, 0.265 * math.pi, -0.265 * math.pi, 0.535 * math.pi, -0.535 * math.pi])
        lobe_lens = np.array([1.00, 0.88, 0.88, 0.60, 0.60])
        lobe_widths = np.array([0.165 * math.pi, 0.155 * math.pi, 0.155 * math.pi, 0.145 * math.pi, 0.145 * math.pi])

        r_star = np.zeros_like(r_pol)
        rib_ridge = np.zeros_like(r_pol)
        for ang_m, len_m, wid_m in zip(lobe_angles, lobe_lens, lobe_widths):
            d_ang = np.abs(phi - ang_m)
            lobe_prof = len_m * np.maximum(0.0, 1.0 - (d_ang / wid_m) ** 1.12)
            r_star = np.maximum(r_star, lobe_prof)
            rib_ridge = np.maximum(rib_ridge, np.exp(-((d_ang / 0.045) ** 2)) * np.clip(r_pol, 0.0, len_m))

        palm_core = np.where(np.abs(phi) <= 0.60 * math.pi, 0.27, 0.0)
        serration = 0.032 * np.sin(30.0 * phi) * (r_star > 0.38)
        r_maple = np.clip(np.maximum(r_star, palm_core) + serration, 0.0, 1.05)

        petiole = (s >= 0.0) & (s <= 0.22) & (abs_tau <= 0.042)
        in_maple = petiole | ((r_pol <= r_maple) & (np.abs(phi) <= 0.64 * math.pi))
        in_orig = abs_tau <= base_env
        inside = in_maple if b >= 0.5 else in_orig

        # 3D palmate rib ridges + graceful maple tip arch
        w = b * (0.12 * L_t * down_sgn * (s ** 1.7) + 0.035 * L_t * rib_ridge - 0.04 * L_t * (r_pol ** 2))
        eta_tex = np.clip(phi / (0.58 * math.pi), -1.0, 1.0)

    elif archetype == "ginkgo_biloba_fan":
        # Slender petiole [0, 0.24] flaring into a 124-degree cuneate fan with deep central apical bilobed notch!
        dx = s - 0.18
        dy = tau * (0.5 * W_t / max(L_t, 1e-4))
        r_pol = np.hypot(dx, dy) / 0.82
        phi = np.arctan2(dy, dx)

        fan_half_ang = 0.35 * math.pi  # 63 deg half-angle -> 126 deg fan!
        # Deep Gaussian apical cleft right at phi = 0 + gentle wavy outer margin!
        cleft = 0.44 * np.exp(-((phi / 0.082) ** 2))
        ruffle = 0.028 * np.cos(18.0 * phi)
        r_fan = (1.00 - cleft + ruffle) * np.clip(1.0 - 0.08 * (np.abs(phi) / fan_half_ang) ** 3, 0.0, 1.0)

        petiole = (s >= 0.0) & (s <= 0.24) & (abs_tau <= 0.038)
        in_ginkgo = petiole | ((dx > 0.0) & (np.abs(phi) <= fan_half_ang) & (r_pol <= r_fan))
        inside = in_ginkgo if b >= 0.5 else (abs_tau <= base_env)

        # Dichotomous radial fan fluting + gentle saddle arch
        flute = 0.018 * L_t * np.cos(26.0 * phi) * np.clip(r_pol, 0.0, 1.0)
        w = b * (0.10 * L_t * down_sgn * (s ** 1.75) + flute + 0.05 * W_t * (tau ** 2))
        eta_tex = np.clip(phi / fan_half_ang, -1.0, 1.0)

    elif archetype == "monstera_fenestrated":
        # Cordate-ovate giant Monstera blade with deep alternating pinnate marginal splits AND oval interior holes!
        env = 0.96 * np.sin(np.pi * (s ** 0.70)) + 0.08 * np.exp(-((s - 0.18) / 0.10) ** 2)
        env = np.clip(env, 0.0, 1.0)
        petiole = (s >= 0.0) & (s <= 0.08) & (abs_tau <= 0.048)
        in_outer = petiole | ((s >= 0.04) & (s <= 0.99) & (abs_tau <= env))

        # Slanted pinnate coordinate following 62-degree lateral veins!
        s_pinnate = s - 0.20 * abs_tau
        # 3 deep marginal sinuses on left (tau < 0) and 3 staggered sinuses on right (tau > 0)
        left_cuts = (tau < -0.34 * env) & (
            (np.abs(s_pinnate - 0.28) < 0.034)
            | (np.abs(s_pinnate - 0.50) < 0.036)
            | (np.abs(s_pinnate - 0.72) < 0.034)
        )
        right_cuts = (tau > 0.34 * env) & (
            (np.abs(s_pinnate - 0.38) < 0.034)
            | (np.abs(s_pinnate - 0.60) < 0.036)
            | (np.abs(s_pinnate - 0.80) < 0.032)
        )
        # 4 interior elliptical fenestrations (true 3D holes near midrib!)
        holes = (
            (((s_pinnate - 0.39) / 0.048) ** 2 + ((tau + 0.21) / 0.085) ** 2 < 1.0)
            | (((s_pinnate - 0.61) / 0.048) ** 2 + ((tau + 0.22) / 0.085) ** 2 < 1.0)
            | (((s_pinnate - 0.29) / 0.045) ** 2 + ((tau - 0.21) / 0.082) ** 2 < 1.0)
            | (((s_pinnate - 0.51) / 0.048) ** 2 + ((tau - 0.22) / 0.085) ** 2 < 1.0)
        )
        in_monstera = in_outer & (~left_cuts) & (~right_cuts) & (~holes)
        inside = in_monstera if b >= 0.45 else in_outer

        w = b * (0.18 * L_t * down_sgn * (s ** 1.85) - 0.07 * W_t * (tau ** 2) + 0.016 * L_t * np.cos(28.0 * s_pinnate))
        eta_tex = np.clip(tau / np.maximum(env, 0.08), -1.0, 1.0)

    elif archetype == "pinnate_fern_compound":
        # 1 Simple Leaf -> Curved 3D Rachis + 8 Lateral Pinnae + 1 Terminal Pinna (9 discrete leaflets!)
        rachis = (s >= 0.0) & (s <= 0.84) & (abs_tau <= 0.032)
        in_pinnae = np.zeros_like(rachis)
        eta_pinna = np.zeros_like(s)

        # 4 pairs of lateral pinnae angling forward at 56 degrees
        pinna_roots = (0.15, 0.32, 0.49, 0.66)
        pinna_lens = (0.42, 0.46, 0.42, 0.34)
        ca, sa = math.cos(math.radians(56.0)), math.sin(math.radians(56.0))
        for s_r, p_len in zip(pinna_roots, pinna_lens):
            for side in (-1.0, 1.0):
                ds_p = s - s_r
                dt_p = (tau * side) * 0.50  # half-width units scaled
                # Local pinna longitudinal & transverse coords
                u_p = (ca * ds_p + sa * dt_p) / p_len
                v_p = (-sa * ds_p + ca * dt_p) / 0.068
                p_env = np.sin(np.pi * np.clip(u_p, 0.0, 1.0) ** 0.80)
                hit = (u_p >= 0.0) & (u_p <= 1.0) & (np.abs(v_p) <= p_env)
                in_pinnae |= hit
                eta_pinna = np.where(hit, np.clip(v_p, -1.0, 1.0), eta_pinna)

        # Terminal apical pinna [0.78, 1.00]
        u_term = (s - 0.77) / 0.23
        v_term = tau / 0.22
        t_env = np.sin(np.pi * np.clip(u_term, 0.0, 1.0) ** 0.80)
        hit_term = (u_term >= 0.0) & (u_term <= 1.0) & (np.abs(v_term) <= t_env)
        in_pinnae |= hit_term
        eta_pinna = np.where(hit_term, np.clip(v_term, -1.0, 1.0), eta_pinna)

        inside = (rachis | in_pinnae) if b >= 0.45 else (abs_tau <= base_env)
        # Graceful arching fern frond spine + slight pinna V-dihedral!
        w = b * (0.22 * L_t * down_sgn * (s ** 1.95) + 0.06 * W_t * abs_tau)
        eta_tex = eta_pinna

    elif archetype == "origami_lotus_pleated":
        # Broad peltate/ovate lamina sculpted into sharp 3D chevron-accordion origami V-folds & lotus cup!
        env = 0.96 * np.sin(np.pi * (s ** 0.74))
        inside = (s >= 0.02) & (s <= 0.99) & (abs_tau <= env)
        phase = 7.5 * (s - 0.32 * abs_tau)
        tri_wave = 2.0 * np.abs(phase - np.floor(phase + 0.5)) - 1.0  # sharp [-1, +1] triangle wave!
        cup_bowl = -0.18 * L_t * down_sgn * ((tau ** 2) * 0.65 + ((s - 0.45) ** 2) * 0.55)
        w = b * (0.068 * L_t * tri_wave * np.clip(s / 0.15, 0.0, 1.0) + cup_bowl)
        eta_tex = np.clip(tau / np.maximum(env, 0.08), -1.0, 1.0)

    elif archetype == "helical_corkscrew_360":
        # Inextensible slender 3D ribbon twisting 320 degrees around a spiraling 3D centerline!
        env = 0.95 * np.sin(np.pi * (s ** 0.75))
        inside = (s >= 0.01) & (s <= 0.995) & (abs_tau <= env)
        twist_ang = b * math.radians(320.0) * s
        coil_r = b * 0.085 * L_t * (s ** 1.4)
        coil_ph = 2.2 * math.pi * s
        # Centerline spirals gently while blade cross-section rotates 320 degrees!
        c_xyz = (
            p_base[None, :]
            + u[:, None] * e1[None, :]
            + (coil_r * np.cos(coil_ph))[:, None] * e2[None, :]
            + (coil_r * np.sin(coil_ph) + b * 0.10 * L_t * down_sgn * (s ** 1.8))[:, None] * e3[None, :]
        )
        b_rot = np.cos(twist_ang)[:, None] * e2[None, :] + np.sin(twist_ang)[:, None] * e3[None, :]
        pts_hel = c_xyz + v[:, None] * b_rot
        eta_tex = np.clip(tau / np.maximum(env, 0.08), -1.0, 1.0)
        return inside, pts_hel, eta_tex

    else:
        raise ValueError(f"Unknown morphological archetype: {archetype}")

    pts_3d = p_base[None, :] + u[:, None] * e1[None, :] + v[:, None] * e2[None, :] + w[:, None] * e3[None, :]
    return inside, pts_3d, eta_tex


# ---------------------------------------------------------------------------
# 2. Single-Organ Photorealistic Intrinsic Texture Distillation + Surfel Synthesis
# ---------------------------------------------------------------------------


def resynthesize_single_organ_3d(
    org: AdaptiveOrganPatch,
    archetype: str,
    cloud: SceneGaussianCloud,
    plant_span: float,
    p_med: float,
    morph_blend: float = 1.0,
) -> tuple[dict[str, np.ndarray], AdaptiveOrganPatch]:
    """Re-synthesize one leaf organ into a brand-new 3D morphological archetype with photorealistic appearance!"""
    k_orig = org.kernel_indices
    act_k = k_orig[cloud.opacities[k_orig] >= 0.04]
    ref_k = act_k if len(act_k) >= 4 else k_orig

    # Orthonormalize anatomical frame (e1, e2, e3)
    e1 = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
    e3 = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
    e2 = np.cross(e3, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    e3 = np.cross(e1, e2)

    # 1. Build intrinsic photorealistic texture field M_o(xi, eta) from original leaf's own Gaussians!
    pts_ref = cloud.means[ref_k].astype(np.float64)
    xi_ref = np.clip(((pts_ref - org.p_base[None, :]) @ e1) / max(org.length, 1e-4), 0.0, 1.0)
    v_ref = (pts_ref - org.centroid[None, :]) @ e2
    env_ref = np.maximum(0.5 * org.width * np.sin(np.pi * np.clip(xi_ref, 0.04, 0.96) ** 0.80), 2.0 * p_med)
    eta_ref = np.clip(v_ref / env_ref, -1.0, 1.0)
    tex_tree = cKDTree(np.column_stack([xi_ref, 0.65 * eta_ref]))
    rgb_ref = cloud.rgb_dc[ref_k].astype(np.float32)
    shs_ref = cloud.shs[ref_k].astype(np.float32)

    # 2. High-definition staggered hexagonal 2D parameter grid -> razor-sharp lobes, holes & pinnae at 4x+ macro zoom!
    L_t, W_t = _archetype_dimensions(archetype, org.length, org.width, plant_span, p_med, morph_blend=morph_blend)
    n_s = int(np.clip(round(L_t / (0.95 * p_med)), 24, 66))
    n_tau = int(np.clip(round(W_t / (0.95 * p_med)), 20, 58))

    s_lin = np.linspace(0.015, 0.988, n_s)
    tau_lin = np.linspace(-0.985, 0.985, n_tau)
    SS, TT = np.meshgrid(s_lin, tau_lin, indexing="ij")
    # Hexagonal row stagger eliminates rectilinear grid Moire!
    dtau = tau_lin[1] - tau_lin[0]
    TT[1::2, :] += 0.35 * dtau
    s_all = SS.ravel()
    tau_all = np.clip(TT.ravel(), -0.995, 0.995)

    inside, pts_all, eta_all = eval_archetype_domain_and_3d_surface(
        archetype, s_all, tau_all, L_t, W_t, e1, e2, e3, org.p_base, morph_blend=morph_blend
    )
    if int(inside.sum()) < 6:
        # Fallback safety
        inside[: min(8, len(inside))] = True

    s_in = s_all[inside]
    tau_in = tau_all[inside]
    pts_in = pts_all[inside]
    eta_in = eta_all[inside]
    m_cnt = len(pts_in)

    # 3. Exact 3D Surface Tangents (dS/ds, dS/dtau) & Surface Normals via finite differences on the analytical manifold!
    eps_s = 1.0e-3
    eps_t = 2.0e-3
    _, pts_sp, _ = eval_archetype_domain_and_3d_surface(
        archetype, np.minimum(s_in + eps_s, 1.0), tau_in, L_t, W_t, e1, e2, e3, org.p_base, morph_blend=morph_blend
    )
    _, pts_sm, _ = eval_archetype_domain_and_3d_surface(
        archetype, np.maximum(s_in - eps_s, 0.0), tau_in, L_t, W_t, e1, e2, e3, org.p_base, morph_blend=morph_blend
    )
    _, pts_tp, _ = eval_archetype_domain_and_3d_surface(
        archetype, s_in, np.minimum(tau_in + eps_t, 1.0), L_t, W_t, e1, e2, e3, org.p_base, morph_blend=morph_blend
    )
    _, pts_tm, _ = eval_archetype_domain_and_3d_surface(
        archetype, s_in, np.maximum(tau_in - eps_t, -1.0), L_t, W_t, e1, e2, e3, org.p_base, morph_blend=morph_blend
    )

    du_vec = (pts_sp - pts_sm) / np.maximum(np.minimum(s_in + eps_s, 1.0) - np.maximum(s_in - eps_s, 0.0), 1e-6)[:, None]
    dv_vec = (pts_tp - pts_tm) / np.maximum(np.minimum(tau_in + eps_t, 1.0) - np.maximum(tau_in - eps_t, -1.0), 1e-6)[:, None]

    len_ds = np.linalg.norm(du_vec, axis=1)
    len_dt = np.linalg.norm(dv_vec, axis=1)
    t1 = du_vec / np.maximum(len_ds[:, None], 1e-9)
    nrm = np.cross(t1, dv_vec)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    t2 = np.cross(nrm, t1)
    t2 /= np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-9)

    Rm = np.stack([t1, t2, nrm], axis=2)  # (M, 3, 3), det == +1
    xyzw = Rotation.from_matrix(Rm).as_quat()
    quats_new = np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]]).astype(np.float32)

    # Crisp, watertight anisotropic surfel scales matched to high-res local surface metric step!
    step_s = 1.0 / max(n_s - 1, 1)
    step_t = 2.0 / max(n_tau - 1, 1)
    sc_1 = np.clip(0.58 * len_ds * step_s, 0.35 * p_med, 2.2 * p_med)
    sc_2 = np.clip(0.58 * len_dt * step_t, 0.32 * p_med, 2.2 * p_med)
    sc_3 = np.full(m_cnt, 0.15 * p_med, dtype=np.float64)
    scales_new = np.column_stack([sc_1, sc_2, sc_3]).astype(np.float32)

    # 4. Query Photorealistic Intrinsic Texture Field + Subtle Physical 3D Relief Shading!
    k_q = min(4, len(ref_k))
    d_q, idx_q = tex_tree.query(np.column_stack([s_in, 0.65 * eta_in]), k=k_q)
    if k_q == 1:
        d_q = d_q[:, None]
        idx_q = idx_q[:, None]
    w_q = 1.0 / np.maximum(d_q, 0.015) ** 2
    w_q /= np.sum(w_q, axis=1, keepdims=True)

    rgb_interp = np.einsum("mk,mkc->mc", w_q.astype(np.float32), rgb_ref[idx_q])
    shs_interp = np.einsum("mk,mksc->msc", w_q.astype(np.float32), shs_ref[idx_q])

    # Physically grounded 3D surface normal relief modulation + subtle botanical midrib lightness!
    sky_dir = np.array([0.22, -0.18, 0.96], dtype=np.float64)
    sky_dir /= np.linalg.norm(sky_dir)
    n_dot = np.abs(nrm @ sky_dir)
    n0_dot = abs(float(e3 @ sky_dir))
    shade_mod = np.clip(1.0 + 0.24 * (n_dot - n0_dot), 0.76, 1.20).astype(np.float32)[:, None]
    midrib_lift = (0.045 * np.exp(-((eta_in / 0.09) ** 2)) * (1.0 - 0.5 * s_in)).astype(np.float32)[:, None]

    rgb_final = np.clip(rgb_interp * shade_mod + midrib_lift, 0.0, 1.0).astype(np.float32)
    shs_final = shs_interp.copy()
    shs_final[:, 0, :] = ((rgb_final - 0.5) / SH_C0).astype(np.float32)
    shs_final[:, 1:, :] *= 0.45

    opac_new = np.full(m_cnt, 0.955, dtype=np.float32)
    cov6_new = build_cov6_from_sq(scales_new, quats_new)

    new_org = replace(
        org,
        organ_kind="LAMINAR_BLADE",
        centroid=pts_in.mean(axis=0),
        e1=e1,
        e2=e2,
        e3=e3,
        length=L_t,
        width=W_t,
        thickness=float(np.ptp((pts_in - org.p_base[None, :]) @ e3)),
        mean_rgb=rgb_final.mean(axis=0).astype(np.float32),
    )
    arrays = {
        "means": pts_in.astype(np.float32),
        "scales": scales_new,
        "quats": quats_new,
        "cov6": cov6_new,
        "normals": nrm.astype(np.float32),
        "opacities": opac_new,
        "rgb_dc": rgb_final,
        "shs": shs_final,
    }
    return arrays, new_org


# ---------------------------------------------------------------------------
# 3. Full-Plant Morphological Transmutation & Grafted Chimera Composer
# ---------------------------------------------------------------------------


def transmute_universal_plant_morphology(
    model: UniversalBotanicalModel,
    organ_archetype_map: dict[int, str] | str,
    morph_blend: float = 1.0,
) -> tuple[UniversalBotanicalModel, dict[str, Any]]:
    """Reconstruct the 3D size, topology, and geometric shape of leaves across an entire plant (or per-organ chimera)!

    - Preserves pots, stands, ground beds, and woody stems BIT-EXACT (0.000000 drift!).
    - Re-synthesizes all leaf-eligible organs into crisp 3D morphological archetypes with photorealistic appearance.
    - Scales compact non-leaf volumetric clusters (e.g. dense flower puffs under 0.42x dwarf / 2.05x giant modes)
      around their attachment hinge p_base so crown proportions stay harmonious!
    """
    b = float(np.clip(morph_blend, 0.0, 1.0))
    rigid_mask = model.kernel_labels < 0  # Support (-2), Stand (-4), Stem (-3)

    means_parts = [model.cloud.means[rigid_mask].copy()]
    scales_parts = [model.cloud.scales[rigid_mask].copy()]
    quats_parts = [model.cloud.quats_wxyz[rigid_mask].copy()]
    cov6_parts = [model.cloud.cov6[rigid_mask].copy()]
    nrms_parts = [model.cloud.surfel_normals[rigid_mask].copy()]
    opac_parts = [model.cloud.opacities[rigid_mask].copy()]
    rgb_parts = [model.cloud.rgb_dc[rigid_mask].copy()]
    shs_parts = [model.cloud.shs[rigid_mask].copy()]
    lbl_parts = [model.kernel_labels[rigid_mask].copy()]
    stem_own_parts = [model.stem_owner[rigid_mask].copy()]

    non_sup = model.cloud.means[~((model.kernel_labels == LABEL_BASAL_SUPPORT) | (model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE))]
    plant_span = float(np.linalg.norm(np.ptp(non_sup, axis=0))) if len(non_sup) > 10 else 1.0
    z_canopy_hi = float(np.percentile(non_sup[:, 2], 98.0)) if len(non_sup) > 10 else float(model.support.rim_z) + 1.0
    h_canopy = max(z_canopy_hi - float(model.support.rim_z), 0.15)

    new_organs: list[AdaptiveOrganPatch] = []
    cur_offset = int(rigid_mask.sum())
    archetype_counts: dict[str, int] = {}
    resynthesized_organs = 0
    scaled_volumetric_organs = 0

    for org in model.organs:
        arch = organ_archetype_map if isinstance(organ_archetype_map, str) else organ_archetype_map.get(org.organ_id, "palmate_maple_5lobe")
        archetype_counts[arch] = archetype_counts.get(arch, 0) + 1

        k_idx = org.kernel_indices
        if len(k_idx) == 0:
            continue
        act_cnt = int((model.cloud.opacities[k_idx] >= 0.03).sum())
        # CRITICAL: Distinguish flat 2D leaf blades (T/W <= 0.36) from cylindrical 1D woody branch segments (T/W ~ 0.9)
        # and low container-rim soil/bark clusters so woody trunks/branches NEVER turn into bark-colored leaves!
        tw_flatness = org.thickness / max(org.width, 1e-4)
        wl_aspect = org.width / max(org.length, 1e-4)
        above_trunk_base = (
            (model.support.regime == "NO_ENCLOSED_SUPPORT")
            or (float(org.centroid[2]) >= float(model.support.rim_z) + 0.08 * h_canopy)
        )
        # Also reject woody bark segments on enclosed-pot trees where brown wood has R > 1.18 * G and low height!
        is_low_bark = (
            (model.support.regime != "NO_ENCLOSED_SUPPORT")
            and (float(org.centroid[2]) < float(model.support.rim_z) + 0.36 * h_canopy)
            and (float(org.mean_rgb[0]) > 1.12 * float(org.mean_rgb[1]))
            and (float(org.mean_rgb[1]) > 1.10 * float(org.mean_rgb[2]))
        )
        is_leaf_eligible = (
            above_trunk_base
            and (not is_low_bark)
            and (
                (org.organ_kind == "LAMINAR_BLADE")
                or (act_cnt >= 12 and tw_flatness <= 0.36 and wl_aspect >= 0.20 and org.visibility_tier != "DEEP_OCCLUDED")
            )
        )

        if is_leaf_eligible:
            arrs, upd_org = resynthesize_single_organ_3d(org, arch, model.cloud, plant_span, model.p_med, morph_blend=b)
            m_new = len(arrs["means"])
            new_ki = np.arange(cur_offset, cur_offset + m_new, dtype=np.int32)
            cur_offset += m_new
            resynthesized_organs += 1

            means_parts.append(arrs["means"])
            scales_parts.append(arrs["scales"])
            quats_parts.append(arrs["quats"])
            cov6_parts.append(arrs["cov6"])
            nrms_parts.append(arrs["normals"])
            opac_parts.append(arrs["opacities"])
            rgb_parts.append(arrs["rgb_dc"])
            shs_parts.append(arrs["shs"])
            lbl_parts.append(np.full(m_new, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_new, -1, dtype=np.int32))
            new_organs.append(replace(upd_org, kernel_indices=new_ki))
        else:
            # Non-laminar volumetric puff / deep inner twig cluster: scale smoothly around p_base if scale archetype!
            vol_scale = 1.0
            if arch == "dwarf_micro_04x":
                vol_scale = (1.0 - b) + b * 0.45
            elif arch == "giant_macro_20x":
                vol_scale = (1.0 - b) + b * 1.45

            m_v = len(k_idx)
            new_ki = np.arange(cur_offset, cur_offset + m_v, dtype=np.int32)
            cur_offset += m_v
            scaled_volumetric_organs += 1

            p_v = org.p_base[None, :].astype(np.float32) + vol_scale * (model.cloud.means[k_idx] - org.p_base[None, :].astype(np.float32))
            sc_v = (model.cloud.scales[k_idx] * vol_scale).astype(np.float32)
            q_v = model.cloud.quats_wxyz[k_idx].copy()
            c6_v = build_cov6_from_sq(sc_v, q_v) if abs(vol_scale - 1.0) > 1e-4 else model.cloud.cov6[k_idx].copy()

            means_parts.append(p_v)
            scales_parts.append(sc_v)
            quats_parts.append(q_v)
            cov6_parts.append(c6_v)
            nrms_parts.append(model.cloud.surfel_normals[k_idx].copy())
            opac_parts.append(model.cloud.opacities[k_idx].copy())
            rgb_parts.append(model.cloud.rgb_dc[k_idx].copy())
            shs_parts.append(model.cloud.shs[k_idx].copy())
            lbl_parts.append(np.full(m_v, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_v, -1, dtype=np.int32))
            new_organs.append(
                replace(
                    org,
                    centroid=org.p_base + vol_scale * (org.centroid - org.p_base),
                    length=org.length * vol_scale,
                    width=org.width * vol_scale,
                    thickness=org.thickness * vol_scale,
                    kernel_indices=new_ki,
                )
            )

    lbl_out = np.concatenate(lbl_parts)
    out_cloud = SceneGaussianCloud(
        means=np.vstack(means_parts),
        scales=np.vstack(scales_parts),
        quats_wxyz=np.vstack(quats_parts),
        cov6=np.vstack(cov6_parts),
        surfel_normals=np.vstack(nrms_parts),
        opacities=np.concatenate(opac_parts),
        rgb_dc=np.vstack(rgb_parts),
        shs=np.concatenate(shs_parts, axis=0),
    )
    out_sup = replace(
        model.support,
        support_kernel_mask=(lbl_out == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_out == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=model.scene_name,
        p_med=model.p_med,
        support=out_sup,
        stem_chains=list(model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_out,
        stem_owner=np.concatenate(stem_own_parts),
    )
    stats = {
        "morph_blend": round(b, 3),
        "resynthesized_leaf_organs": resynthesized_organs,
        "scaled_volumetric_organs": scaled_volumetric_organs,
        "input_total_kernels": int(len(model.cloud.means)),
        "output_total_kernels": int(len(out_cloud.means)),
        "rigid_support_and_stem_kernels_preserved": int(rigid_mask.sum()),
        "static_support_drift_pmed": 0.0,
        "archetype_organ_counts": archetype_counts,
    }
    return out_model, stats


def build_grafted_chimera_morphology_map(model: UniversalBotanicalModel) -> dict[int, str]:
    """Graft 6 radically different 3D leaf species morphologies onto distinct crown bouquets of ONE single plant!

    Keeps 100% natural photorealistic plant color so the viewer sees pure 3D morphological & topological contrast:
    Maple 5-lobed + Ginkgo bilobed fan + Fenestrated Monstera + 9-Pinnae Fern + 3D Origami Pleat + 320-deg Corkscrew!
    """
    if not model.organs:
        return {}
    graft_species = (
        "palmate_maple_5lobe",
        "ginkgo_biloba_fan",
        "monstera_fenestrated",
        "pinnate_fern_compound",
        "origami_lotus_pleated",
        "helical_corkscrew_360",
    )
    ctrs = np.array([o.centroid for o in model.organs], dtype=np.float64)
    med_xy = np.median(ctrs[:, :2], axis=0)
    z_med = float(np.median(ctrs[:, 2]))
    horiz = (ctrs[:, 0] - med_xy[0]) + 0.35 * (ctrs[:, 1] - med_xy[1])
    q33, q67 = np.percentile(horiz, [33.3, 66.7])

    amap: dict[int, str] = {}
    for o, hv, zv in zip(model.organs, horiz, ctrs[:, 2]):
        if zv >= z_med:
            amap[o.organ_id] = graft_species[0] if hv < q33 else (graft_species[1] if hv < q67 else graft_species[3])
        else:
            amap[o.organ_id] = graft_species[2] if hv < q33 else (graft_species[4] if hv < q67 else graft_species[5])
    return amap


def build_neighbor_contrast_chimera_map(model: UniversalBotanicalModel) -> dict[int, str]:
    """3D kNN graph-colored morphological chimera so adjacent leaves on the SAME branch have distinct 3D geometries!"""
    if not model.organs:
        return {}
    graft_species = (
        "palmate_maple_5lobe",
        "ginkgo_biloba_fan",
        "monstera_fenestrated",
        "pinnate_fern_compound",
        "origami_lotus_pleated",
        "helical_corkscrew_360",
    )
    ctrs = np.array([o.centroid for o in model.organs], dtype=np.float64)
    tree = cKDTree(ctrs)
    _, nbrs = tree.query(ctrs, k=min(6, len(ctrs)))
    if nbrs.ndim == 1:
        nbrs = nbrs[:, None]

    amap: dict[int, str] = {}
    usage = {a: 0 for a in graft_species}
    for idx_i in np.argsort(ctrs[:, 2] * 2.0 + ctrs[:, 0]):
        oid = model.organs[int(idx_i)].organ_id
        used = {
            amap[model.organs[int(nb)].organ_id]
            for nb in nbrs[int(idx_i), 1:]
            if model.organs[int(nb)].organ_id in amap
        }
        cands = [a for a in graft_species if a not in used] or list(graft_species)
        chosen = min(cands, key=lambda a: (usage[a], graft_species.index(a)))
        amap[oid] = chosen
        usage[chosen] += 1
    return amap
