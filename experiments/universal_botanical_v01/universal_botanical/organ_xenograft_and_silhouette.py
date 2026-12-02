"""Cross-Plant Real 3D Organ Transplantation (Xenografting) & Arbitrary 2D Silhouette-to-3D Foliage Engine.

Delivers two generalizable, zero-scene-hardcoding capabilities on UniversalBotanicalModel:
1. Cross-Plant Real 3D Organ Transplantation (Xenograft / Allograft):
   - Mines high-purity real captured 3D donor organs (with authentic ruffled 3D geometry, venation & SH3)
     from any donor UniversalBotanicalModel and transplants them onto the petiole hinges of any host plant!
   - Supports both 'donor_harmonized' (keeps donor organ texture/blossom hue with scene exposure matching)
     and 'host_chlorophyll_allograft' (transfers donor 3D geometry & vein contrast onto host chlorophyll palette).
2. Arbitrary 2D Binary Silhouette Image -> Full-Tree 3D Botanical Foliage:
   - Accepts ANY 2D binary silhouette mask (.png file or boolean/float array — including arbitrary holes,
     concave serrations, disconnected compound sub-blades, or custom artistic shapes like butterflies/doves!).
   - Uses Euclidean Distance Transform (EDT) medial-axis ridges to synthesize natural 3D structural rib relief
     plus contour-tangent rim surfels, converting a flat 2D mask into watertight, multi-view 3D foliage!
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .adaptive_lamina_and_graph import build_cov6_from_sq
from .schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    AdaptiveOrganPatch,
    SceneGaussianCloud,
    UniversalBotanicalModel,
    resolve_read_path,
)

SH_C0 = 0.28209479177387814
_ALLOWED_MASK_EXTS = {".png", ".bmp", ".jpg", ".jpeg"}


# ---------------------------------------------------------------------------
# 1. Helper: Leaf Eligibility Gate (Protects Woody Bark Branches & Containers)
# ---------------------------------------------------------------------------


def is_organ_leaf_graftable(
    org: AdaptiveOrganPatch,
    model: UniversalBotanicalModel,
    h_canopy: float,
    allow_floral_clusters: bool = False,
) -> bool:
    """Return True if org is a genuine canopy leaf/blossom target (never a lower woody trunk/branch or rim soil!)."""
    act_cnt = int((model.cloud.opacities[org.kernel_indices] >= 0.03).sum())
    if act_cnt < 10:
        return False

    above_base = (
        (model.support.regime == "NO_ENCLOSED_SUPPORT")
        or (float(org.centroid[2]) >= float(model.support.rim_z) + 0.08 * h_canopy)
    )
    if not above_base:
        return False

    is_low_bark = (
        (model.support.regime != "NO_ENCLOSED_SUPPORT")
        and (float(org.centroid[2]) < float(model.support.rim_z) + 0.36 * h_canopy)
        and (float(org.mean_rgb[0]) > 1.12 * float(org.mean_rgb[1]))
        and (float(org.mean_rgb[1]) > 1.10 * float(org.mean_rgb[2]))
    )
    if is_low_bark:
        return False

    if org.organ_kind == "LAMINAR_BLADE":
        return True

    tw_flatness = org.thickness / max(org.width, 1e-4)
    wl_aspect = org.width / max(org.length, 1e-4)
    if allow_floral_clusters and org.visibility_tier == "OUTER_ENCLOSED" and wl_aspect >= 0.32:
        return True
    return bool(act_cnt >= 12 and tw_flatness <= 0.38 and wl_aspect >= 0.20 and org.visibility_tier != "DEEP_OCCLUDED")


# ---------------------------------------------------------------------------
# 2. Pillar A: Cross-Plant Real 3D Organ Donor Bank & Xenograft Engine
# ---------------------------------------------------------------------------


@dataclass
class CanonicalDonorOrgan3D:
    """Real captured 3D organ normalized to its canonical petiole-origin frame (u, v, w) / L_donor."""

    source_scene: str
    source_organ_id: int
    organ_kind: str
    orig_length: float
    orig_width: float
    orig_thickness: float
    u_norm: np.ndarray          # (K,) float64 in ~[0, 1] along donor e1 from p_base
    v_norm: np.ndarray          # (K,) float64 along donor e2 / L_donor
    w_norm: np.ndarray          # (K,) float64 along donor e3 / L_donor
    scales_norm: np.ndarray     # (K, 3) float32 linear scales / L_donor
    local_rot_mats: np.ndarray  # (K, 3, 3) float64 R_frame^T @ R_splat
    local_normals: np.ndarray   # (K, 3) float64 R_frame^T @ surfel_normal
    opacities: np.ndarray       # (K,) float32
    rgb_dc: np.ndarray          # (K, 3) float32
    shs_ac: np.ndarray          # (K, 15, 3) float32
    vein_contrast: np.ndarray   # (K, 3) float32 local RGB / organ median RGB (captures real midrib & venation!)
    periodic_ctrl_r: np.ndarray
    apex_cusp_gamma: float


def extract_real_donor_organ_bank(
    donor_model: UniversalBotanicalModel,
    top_k: int = 12,
    prefer_laminar: bool = True,
) -> list[CanonicalDonorOrgan3D]:
    """Mine the highest-purity, cleanest real captured 3D organs from any donor UniversalBotanicalModel!"""
    non_sup = donor_model.cloud.means[
        ~((donor_model.kernel_labels == LABEL_BASAL_SUPPORT) | (donor_model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE))
    ]
    z_hi = float(np.percentile(non_sup[:, 2], 98.0)) if len(non_sup) > 10 else float(donor_model.support.rim_z) + 1.0
    h_can = max(z_hi - float(donor_model.support.rim_z), 0.15)

    scored: list[tuple[float, AdaptiveOrganPatch]] = []
    for org in donor_model.organs:
        if not is_organ_leaf_graftable(org, donor_model, h_can, allow_floral_clusters=True):
            continue
        k_act = org.kernel_indices[donor_model.cloud.opacities[org.kernel_indices] >= 0.05]
        if len(k_act) < 28:
            continue
        # Score by enclosed visibility, healthy kernel density (80..900), and broad clean aspect!
        tier_bonus = 2.0 if org.visibility_tier == "OUTER_ENCLOSED" else 0.8
        lam_bonus = 1.35 if (prefer_laminar and org.organ_kind == "LAMINAR_BLADE") else 1.0
        cnt_score = min(len(k_act) / 180.0, 2.2)
        wl = org.width / max(org.length, 1e-4)
        aspect_score = 1.0 + 0.4 * min(wl, 0.95)
        scored.append((tier_bonus * lam_bonus * cnt_score * aspect_score, org))

    if not scored:
        # Fallback to largest active organs
        for org in donor_model.organs:
            if len(org.kernel_indices) >= 12:
                scored.append((float(len(org.kernel_indices)), org))

    scored.sort(key=lambda x: -x[0])
    chosen = [o for _, o in scored[: max(1, top_k)]]

    bank: list[CanonicalDonorOrgan3D] = []
    means64 = donor_model.cloud.means.astype(np.float64)

    for org in chosen:
        # Strip faint sky/halo floaters (< 0.055 opacity) so grafted donor organs have crisp clean silhouettes!
        k_all = org.kernel_indices
        k_clean = k_all[donor_model.cloud.opacities[k_all] >= 0.055]
        if len(k_clean) < 10:
            k_clean = k_all

        e1 = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
        e3 = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
        if e3[2] < 0.0:
            e3 = -e3
        e2 = np.cross(e3, e1)
        e2 /= max(float(np.linalg.norm(e2)), 1e-12)
        e3 = np.cross(e1, e2)
        R_d = np.column_stack([e1, e2, e3])  # (3, 3), columns = donor basis

        pts = means64[k_clean]
        # Recompute tight p_base at 2nd percentile along e1 so hinge sits right at petiole attachment!
        u_raw = (pts - org.centroid[None, :]) @ e1
        u_lo = float(np.percentile(u_raw, 2.0))
        u_hi = float(np.percentile(u_raw, 98.5))
        L_eff = max(u_hi - u_lo, 4.0 * donor_model.p_med)
        p_base_tight = org.centroid + u_lo * e1

        rel = pts - p_base_tight[None, :]
        u_n = (rel @ e1) / L_eff
        v_n = (rel @ e2) / L_eff
        w_n = (rel @ e3) / L_eff

        # Filter extreme spatial outlier splats > 1.25 L_eff from donor organ core
        in_core = (u_n >= -0.08) & (u_n <= 1.12) & (np.abs(v_n) <= 0.85) & (np.abs(w_n) <= 0.45)
        if int(in_core.sum()) >= 12:
            k_clean = k_clean[in_core]
            u_n, v_n, w_n = u_n[in_core], v_n[in_core], w_n[in_core]

        q = donor_model.cloud.quats_wxyz[k_clean].astype(np.float64)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        R_splats = Rotation.from_quat(np.column_stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]])).as_matrix()
        loc_R = np.einsum("ij,njk->nik", R_d.T, R_splats)
        loc_nrm = donor_model.cloud.surfel_normals[k_clean].astype(np.float64) @ R_d

        rgb_k = donor_model.cloud.rgb_dc[k_clean].astype(np.float32)
        med_c = np.maximum(np.median(rgb_k, axis=0), 0.06)
        vein_contrast = np.clip(rgb_k / med_c[None, :], 0.72, 1.32).astype(np.float32)

        bank.append(
            CanonicalDonorOrgan3D(
                source_scene=donor_model.scene_name,
                source_organ_id=org.organ_id,
                organ_kind=org.organ_kind,
                orig_length=L_eff,
                orig_width=float(np.percentile(np.abs(v_n), 96.0) * 2.0 * L_eff),
                orig_thickness=float(np.ptp(w_n) * L_eff),
                u_norm=u_n,
                v_norm=v_n,
                w_norm=w_n,
                scales_norm=(donor_model.cloud.scales[k_clean] / L_eff).astype(np.float32),
                local_rot_mats=loc_R,
                local_normals=loc_nrm,
                opacities=donor_model.cloud.opacities[k_clean].copy(),
                rgb_dc=rgb_k,
                shs_ac=donor_model.cloud.shs[k_clean, 1:, :].copy(),
                vein_contrast=vein_contrast,
                periodic_ctrl_r=org.periodic_ctrl_r.copy(),
                apex_cusp_gamma=org.apex_cusp_gamma,
            )
        )
    return bank


def transplant_donor_organs_onto_host(
    host_model: UniversalBotanicalModel,
    donor_banks: list[CanonicalDonorOrgan3D] | dict[str, list[CanonicalDonorOrgan3D]],
    organ_donor_key_map: dict[int, str] | None = None,
    appearance_mode: str = "donor_harmonized",  # 'donor_harmonized' or 'host_chlorophyll_allograft'
    size_multiplier: float = 1.0,
) -> tuple[UniversalBotanicalModel, dict[str, Any]]:
    """Transplant real captured 3D donor organs onto a host UniversalBotanicalModel with exact SO(3) covariance transport!"""
    rigid_mask = host_model.kernel_labels < 0
    means_parts = [host_model.cloud.means[rigid_mask].copy()]
    scales_parts = [host_model.cloud.scales[rigid_mask].copy()]
    quats_parts = [host_model.cloud.quats_wxyz[rigid_mask].copy()]
    cov6_parts = [host_model.cloud.cov6[rigid_mask].copy()]
    nrms_parts = [host_model.cloud.surfel_normals[rigid_mask].copy()]
    opac_parts = [host_model.cloud.opacities[rigid_mask].copy()]
    rgb_parts = [host_model.cloud.rgb_dc[rigid_mask].copy()]
    shs_parts = [host_model.cloud.shs[rigid_mask].copy()]
    lbl_parts = [host_model.kernel_labels[rigid_mask].copy()]
    stem_own_parts = [host_model.stem_owner[rigid_mask].copy()]

    non_sup = host_model.cloud.means[
        ~((host_model.kernel_labels == LABEL_BASAL_SUPPORT) | (host_model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE))
    ]
    plant_span = float(np.linalg.norm(np.ptp(non_sup, axis=0))) if len(non_sup) > 10 else 1.0
    z_hi = float(np.percentile(non_sup[:, 2], 98.0)) if len(non_sup) > 10 else float(host_model.support.rim_z) + 1.0
    h_can = max(z_hi - float(host_model.support.rim_z), 0.15)

    # Host global foliage luminance reference for seamless exposure matching
    fol_m = host_model.kernel_labels >= 0
    host_med_lum = float(np.median(0.299 * host_model.cloud.rgb_dc[fol_m, 0] + 0.587 * host_model.cloud.rgb_dc[fol_m, 1] + 0.114 * host_model.cloud.rgb_dc[fol_m, 2])) if np.any(fol_m) else 0.42

    new_organs: list[AdaptiveOrganPatch] = []
    cur_offset = int(rigid_mask.sum())
    grafted_cnt = 0
    kept_cnt = 0
    donor_usage: dict[str, int] = {}

    for slot_i, org in enumerate(host_model.organs):
        k_idx = org.kernel_indices
        if len(k_idx) == 0:
            continue

        if is_organ_leaf_graftable(org, host_model, h_can, allow_floral_clusters=(host_model.support.regime == "RECTANGULAR_TRAY_LOFT")):
            if isinstance(donor_banks, dict):
                d_key = organ_donor_key_map.get(org.organ_id, next(iter(donor_banks.keys()))) if organ_donor_key_map else next(iter(donor_banks.keys()))
                bank_list = donor_banks[d_key]
            else:
                d_key = donor_banks[0].source_scene if donor_banks else "donor"
                bank_list = donor_banks

            donor = bank_list[slot_i % len(bank_list)]
            donor_usage[d_key] = donor_usage.get(d_key, 0) + 1
            grafted_cnt += 1

            # Orthonormalize host organ frame (e1, e2, e3) with upward normal consistency
            e1_h = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
            e3_h = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
            if e3_h[2] < 0.0:
                e3_h = -e3_h
            e2_h = np.cross(e3_h, e1_h)
            e2_h /= max(float(np.linalg.norm(e2_h)), 1e-12)
            e3_h = np.cross(e1_h, e2_h)
            R_h = np.column_stack([e1_h, e2_h, e3_h])

            # Target physical length on host branch (clamped gently so broad donor leaves have airy spacing!)
            L_tgt = float(np.clip(org.length * size_multiplier, 4.5 * host_model.p_med, 0.19 * plant_span))
            pts_local = np.column_stack([donor.u_norm, donor.v_norm, donor.w_norm]) * L_tgt
            pts_world = (org.p_base[None, :] + pts_local @ R_h.T).astype(np.float32)

            # Transport 3D Gaussian rotations & scales cleanly: R_world = R_h @ loc_R, scale_world = L_tgt * scales_norm!
            R_world = np.einsum("ij,njk->nik", R_h, donor.local_rot_mats)
            xyzw = Rotation.from_matrix(R_world).as_quat()
            quats_w = np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]]).astype(np.float32)
            scales_w = np.clip(donor.scales_norm * L_tgt, 0.22 * host_model.p_med, 3.8 * host_model.p_med).astype(np.float32)
            cov6_w = build_cov6_from_sq(scales_w, quats_w)
            nrms_w = (donor.local_normals @ R_h.T).astype(np.float32)

            # Appearance synthesis: either exposure-harmonized donor texture OR host chlorophyll + donor vein contrast!
            host_org_lum = float(0.299 * org.mean_rgb[0] + 0.587 * org.mean_rgb[1] + 0.114 * org.mean_rgb[2])
            crown_shade = float(np.clip(host_org_lum / max(host_med_lum, 0.08), 0.72, 1.25))

            if appearance_mode == "host_chlorophyll_allograft":
                rgb_w = np.clip(org.mean_rgb[None, :] * donor.vein_contrast * (0.94 + 0.10 * crown_shade), 0.0, 1.0).astype(np.float32)
                sh_ac_scale = 0.25
            else:
                donor_lum = float(np.median(0.299 * donor.rgb_dc[:, 0] + 0.587 * donor.rgb_dc[:, 1] + 0.114 * donor.rgb_dc[:, 2]))
                exp_gain = float(np.clip((host_med_lum / max(donor_lum, 0.10)) ** 0.42, 0.78, 1.28)) * crown_shade
                rgb_w = np.clip(donor.rgb_dc * exp_gain, 0.0, 1.0).astype(np.float32)
                sh_ac_scale = 0.35

            m_d = len(pts_world)
            shs_w = np.zeros((m_d, 16, 3), dtype=np.float32)
            shs_w[:, 0, :] = ((rgb_w - 0.5) / SH_C0).astype(np.float32)
            shs_w[:, 1:, :] = donor.shs_ac * sh_ac_scale

            new_ki = np.arange(cur_offset, cur_offset + m_d, dtype=np.int32)
            cur_offset += m_d

            means_parts.append(pts_world)
            scales_parts.append(scales_w)
            quats_parts.append(quats_w)
            cov6_parts.append(cov6_w)
            nrms_parts.append(nrms_w)
            opac_parts.append(donor.opacities.copy())
            rgb_parts.append(rgb_w)
            shs_parts.append(shs_w)
            lbl_parts.append(np.full(m_d, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_d, -1, dtype=np.int32))

            ratio_d = L_tgt / max(donor.orig_length, 1e-4)
            new_organs.append(
                replace(
                    org,
                    organ_kind=donor.organ_kind,
                    centroid=pts_world.mean(axis=0).astype(np.float64),
                    e1=e1_h,
                    e2=e2_h,
                    e3=e3_h,
                    length=L_tgt,
                    width=donor.orig_width * ratio_d,
                    thickness=donor.orig_thickness * ratio_d,
                    periodic_ctrl_r=donor.periodic_ctrl_r.copy(),
                    apex_cusp_gamma=donor.apex_cusp_gamma,
                    kernel_indices=new_ki,
                    mean_rgb=rgb_w.mean(axis=0).astype(np.float32),
                )
            )
        else:
            m_k = len(k_idx)
            new_ki = np.arange(cur_offset, cur_offset + m_k, dtype=np.int32)
            cur_offset += m_k
            kept_cnt += 1
            means_parts.append(host_model.cloud.means[k_idx].copy())
            scales_parts.append(host_model.cloud.scales[k_idx].copy())
            quats_parts.append(host_model.cloud.quats_wxyz[k_idx].copy())
            cov6_parts.append(host_model.cloud.cov6[k_idx].copy())
            nrms_parts.append(host_model.cloud.surfel_normals[k_idx].copy())
            opac_parts.append(host_model.cloud.opacities[k_idx].copy())
            rgb_parts.append(host_model.cloud.rgb_dc[k_idx].copy())
            shs_parts.append(host_model.cloud.shs[k_idx].copy())
            lbl_parts.append(np.full(m_k, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_k, -1, dtype=np.int32))
            new_organs.append(replace(org, kernel_indices=new_ki))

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
        host_model.support,
        support_kernel_mask=(lbl_out == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_out == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=host_model.scene_name,
        p_med=host_model.p_med,
        support=out_sup,
        stem_chains=list(host_model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_out,
        stem_owner=np.concatenate(stem_own_parts),
    )
    stats = {
        "appearance_mode": appearance_mode,
        "transplanted_organs": grafted_cnt,
        "untouched_non_leaf_organs": kept_cnt,
        "rigid_host_support_and_stem_kernels": int(rigid_mask.sum()),
        "host_support_drift_pmed": 0.0,
        "output_total_kernels": int(len(out_cloud.means)),
        "donor_usage_counts": donor_usage,
    }
    return out_model, stats


# ---------------------------------------------------------------------------
# 3. Pillar B: Arbitrary 2D Binary Silhouette PNG -> Full-Tree 3D Foliage
# ---------------------------------------------------------------------------


@dataclass
class Silhouette3DTemplate:
    """Preprocessed 2D binary silhouette template with Medial-Axis EDT 3D rib field & contour rim samples."""

    name: str
    mask_crop: np.ndarray       # (Hc, Wc) bool tight foreground mask (row 0 = base s=0, row Hc-1 = apex s=1!)
    edt_norm: np.ndarray        # (Hc, Wc) float32 normalized Euclidean Distance Transform in [0, 1]
    aspect_w_over_l: float      # Wc / Hc
    rim_s: np.ndarray           # (R,) float64 contour sample s in [0, 1]
    rim_tau: np.ndarray         # (R,) float64 contour sample tau in [-1, 1]
    preview_u8: np.ndarray      # (256, 256) uint8 clean silhouette icon (black foreground on white paper, apex up)


def prepare_silhouette_3d_template(
    mask_2d: np.ndarray,
    name: str = "custom_silhouette",
    apex_at_top_of_image: bool = True,
) -> Silhouette3DTemplate:
    """Convert any 2D binary mask (with arbitrary holes, teeth, or disconnected islands) into a 3D lamina template."""
    if mask_2d.ndim == 3:
        gray = mask_2d.mean(axis=2)
    else:
        gray = mask_2d.astype(np.float32)

    if gray.max() > 1.5:
        gray = gray / 255.0

    # Auto-detect polarity if background corners are white (1.0) vs black (0.0): foreground is the minority/centered object!
    border_mean = float(np.mean(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
    fg = (gray < 0.5) if border_mean > 0.55 else (gray >= 0.5)

    ys, xs = np.where(fg)
    if len(xs) < 16:
        raise ValueError(f"2D silhouette '{name}' has fewer than 16 foreground pixels.")

    # Flip vertically if image has apex at top (row 0) and petiole base at bottom (row H-1),
    # so row 0 of mask_crop always corresponds to petiole base s = 0 and row Hc-1 to distal apex s = 1!
    fg_oriented = fg[::-1, :] if apex_at_top_of_image else fg
    ys_o, xs_o = np.where(fg_oriented)
    y0, y1 = int(ys_o.min()), int(ys_o.max()) + 1
    x0, x1 = int(xs_o.min()), int(xs_o.max()) + 1
    crop = np.ascontiguousarray(fg_oriented[y0:y1, x0:x1])

    hc, wc = crop.shape
    aspect = float(np.clip(wc / max(float(hc), 1.0), 0.18, 2.20))

    # Smooth normalized Medial-Axis EDT -> drives automatic 3D structural rib embossing on ANY shape!
    edt_raw = distance_transform_edt(crop).astype(np.float32)
    edt_norm = edt_raw / max(float(edt_raw.max()), 1.0)
    edt_smooth = gaussian_filter(edt_norm, sigma=max(1.0, 0.012 * max(hc, wc)))

    # Extract both outer AND inner-hole contours (RETR_CCOMP) for crisp boundary surfel reinforcement!
    cnts, _ = cv2.findContours(crop.astype(np.uint8) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rim_pts = np.vstack([c.reshape(-1, 2) for c in cnts if len(c) >= 6]) if cnts else np.zeros((0, 2), dtype=np.int32)
    if len(rim_pts) > 220:
        stride = max(1, len(rim_pts) // 220)
        rim_pts = rim_pts[::stride]
    rim_s = (rim_pts[:, 1].astype(np.float64) + 0.5) / max(hc, 1)
    rim_tau = ((rim_pts[:, 0].astype(np.float64) + 0.5) / max(wc, 1)) * 2.0 - 1.0

    # Render crisp 256x256 visual icon (dark botanical silhouette on white card, apex at top)
    disp_fg = crop[::-1, :]
    scale_i = min(220.0 / max(wc, 1), 220.0 / max(hc, 1))
    iw, ih = max(1, int(round(wc * scale_i))), max(1, int(round(hc * scale_i)))
    im_fg = cv2.resize(disp_fg.astype(np.uint8) * 255, (iw, ih), interpolation=cv2.INTER_AREA)
    icon = np.full((256, 256), 255, dtype=np.uint8)
    ox, oy = (256 - iw) // 2, (256 - ih) // 2
    icon[oy : oy + ih, ox : ox + iw] = (255 - (im_fg.astype(np.int32) * 230 // 255)).astype(np.uint8)

    return Silhouette3DTemplate(
        name=name,
        mask_crop=crop,
        edt_norm=edt_smooth.astype(np.float32),
        aspect_w_over_l=aspect,
        rim_s=rim_s,
        rim_tau=rim_tau,
        preview_u8=icon,
    )


def load_binary_silhouette_png(path: str | Path, apex_at_top_of_image: bool = True) -> Silhouette3DTemplate:
    """Safely validate & load a 2D binary silhouette image (.png/.bmp/.jpg) from disk into Silhouette3DTemplate."""
    p = resolve_read_path(path)
    if p.suffix.lower() not in _ALLOWED_MASK_EXTS:
        raise ValueError(f"Unsupported silhouette image extension '{p.suffix}'; allowed: {sorted(_ALLOWED_MASK_EXTS)}")
    if p.stat().st_size > 20 * 1024 * 1024:
        raise ValueError(f"Silhouette image exceeds 20 MB safety limit: {p}")

    with Image.open(p) as im:
        w, h = im.size
        if w < 16 or h < 16 or w > 4096 or h > 4096:
            raise ValueError(f"Silhouette dimensions ({w}x{h}) outside safe bounds [16, 4096].")
        arr = np.asarray(im.convert("L"), dtype=np.float32)

    return prepare_silhouette_3d_template(arr, name=p.stem, apex_at_top_of_image=apex_at_top_of_image)


def _sample_template_3d_surface(
    tmpl: Silhouette3DTemplate,
    s: np.ndarray,
    tau: np.ndarray,
    L_t: float,
    W_t: float,
    e1: np.ndarray,
    e2: np.ndarray,
    e3: np.ndarray,
    p_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lookup 2D binary mask + Medial-Axis EDT relief and evaluate curved 3D lamina positions."""
    hc, wc = tmpl.mask_crop.shape
    iy = np.clip(np.rint(s * (hc - 1)).astype(np.int32), 0, hc - 1)
    ix = np.clip(np.rint(((tau + 1.0) * 0.5) * (wc - 1)).astype(np.int32), 0, wc - 1)
    inside = tmpl.mask_crop[iy, ix]
    edt_val = tmpl.edt_norm[iy, ix].astype(np.float64)

    down_sgn = -1.0 if e3[2] >= 0.0 else 1.0
    u = s * L_t
    v = tau * (0.5 * W_t)
    # Natural botanical arch + subtle V-cupping + Medial-Axis 3D structural rib relief!
    w = (
        0.13 * L_t * down_sgn * (s ** 1.80)
        + 0.045 * W_t * (tau ** 2)
        + 0.032 * L_t * (edt_val ** 0.80)
    )
    pts_3d = p_base[None, :] + u[:, None] * e1[None, :] + v[:, None] * e2[None, :] + w[:, None] * e3[None, :]
    return inside, pts_3d, edt_val


def transmute_plant_from_2d_silhouettes(
    host_model: UniversalBotanicalModel,
    templates: Silhouette3DTemplate | dict[str, Silhouette3DTemplate],
    organ_template_map: dict[int, str] | None = None,
    size_multiplier: float = 1.05,
) -> tuple[UniversalBotanicalModel, dict[str, Any]]:
    """Convert arbitrary 2D silhouette image(s) into full-plant 3D Gaussian foliage with host SH3 chlorophyll!"""
    rigid_mask = host_model.kernel_labels < 0
    means_parts = [host_model.cloud.means[rigid_mask].copy()]
    scales_parts = [host_model.cloud.scales[rigid_mask].copy()]
    quats_parts = [host_model.cloud.quats_wxyz[rigid_mask].copy()]
    cov6_parts = [host_model.cloud.cov6[rigid_mask].copy()]
    nrms_parts = [host_model.cloud.surfel_normals[rigid_mask].copy()]
    opac_parts = [host_model.cloud.opacities[rigid_mask].copy()]
    rgb_parts = [host_model.cloud.rgb_dc[rigid_mask].copy()]
    shs_parts = [host_model.cloud.shs[rigid_mask].copy()]
    lbl_parts = [host_model.kernel_labels[rigid_mask].copy()]
    stem_own_parts = [host_model.stem_owner[rigid_mask].copy()]

    non_sup = host_model.cloud.means[
        ~((host_model.kernel_labels == LABEL_BASAL_SUPPORT) | (host_model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE))
    ]
    plant_span = float(np.linalg.norm(np.ptp(non_sup, axis=0))) if len(non_sup) > 10 else 1.0
    z_hi = float(np.percentile(non_sup[:, 2], 98.0)) if len(non_sup) > 10 else float(host_model.support.rim_z) + 1.0
    h_can = max(z_hi - float(host_model.support.rim_z), 0.15)
    p_med = host_model.p_med

    sky_dir = np.array([0.22, -0.18, 0.96], dtype=np.float64)
    sky_dir /= np.linalg.norm(sky_dir)

    new_organs: list[AdaptiveOrganPatch] = []
    cur_offset = int(rigid_mask.sum())
    converted_cnt = 0
    tmpl_usage: dict[str, int] = {}

    for org in host_model.organs:
        k_orig = org.kernel_indices
        if len(k_orig) == 0:
            continue

        if is_organ_leaf_graftable(org, host_model, h_can, allow_floral_clusters=(host_model.support.regime == "RECTANGULAR_TRAY_LOFT")):
            if isinstance(templates, dict):
                t_key = organ_template_map.get(org.organ_id, next(iter(templates.keys()))) if organ_template_map else next(iter(templates.keys()))
                tmpl = templates[t_key]
            else:
                t_key = templates.name
                tmpl = templates

            tmpl_usage[t_key] = tmpl_usage.get(t_key, 0) + 1
            converted_cnt += 1

            e1 = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
            e3 = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
            if e3[2] < 0.0:
                e3 = -e3
            e2 = np.cross(e3, e1)
            e2 /= max(float(np.linalg.norm(e2)), 1e-12)
            e3 = np.cross(e1, e2)

            # Distill host leaf's own photorealistic SH3 & RGB field
            act_k = k_orig[host_model.cloud.opacities[k_orig] >= 0.04]
            ref_k = act_k if len(act_k) >= 4 else k_orig
            pts_ref = host_model.cloud.means[ref_k].astype(np.float64)
            xi_ref = np.clip(((pts_ref - org.p_base[None, :]) @ e1) / max(org.length, 1e-4), 0.0, 1.0)
            eta_ref = np.clip(((pts_ref - org.centroid[None, :]) @ e2) / max(0.5 * org.width, 2.0 * p_med), -1.0, 1.0)
            tex_tree = cKDTree(np.column_stack([xi_ref, 0.65 * eta_ref]))
            rgb_ref = host_model.cloud.rgb_dc[ref_k]
            shs_ref = host_model.cloud.shs[ref_k]

            L_t = float(np.clip(org.length * size_multiplier, 5.0 * p_med, 0.18 * plant_span))
            W_t = float(np.clip(L_t * tmpl.aspect_w_over_l, 3.8 * p_med, 0.20 * plant_span))

            n_s = int(np.clip(round(L_t / (0.92 * p_med)), 26, 68))
            n_tau = int(np.clip(round(W_t / (0.92 * p_med)), 22, 62))
            s_lin = np.linspace(0.012, 0.988, n_s)
            tau_lin = np.linspace(-0.988, 0.988, n_tau)
            SS, TT = np.meshgrid(s_lin, tau_lin, indexing="ij")
            TT[1::2, :] += 0.35 * (tau_lin[1] - tau_lin[0])
            s_grid = np.concatenate([SS.ravel(), tmpl.rim_s])
            tau_grid = np.clip(np.concatenate([TT.ravel(), tmpl.rim_tau]), -0.995, 0.995)
            is_rim_sample = np.zeros(len(s_grid), dtype=bool)
            if len(tmpl.rim_s) > 0:
                is_rim_sample[-len(tmpl.rim_s) :] = True

            inside, pts_all, edt_all = _sample_template_3d_surface(tmpl, s_grid, tau_grid, L_t, W_t, e1, e2, e3, org.p_base)
            keep_s = inside | is_rim_sample
            if int(keep_s.sum()) < 6:
                keep_s[: min(8, len(keep_s))] = True

            s_in = s_grid[keep_s]
            tau_in = tau_grid[keep_s]
            pts_in = pts_all[keep_s]
            edt_in = edt_all[keep_s]
            rim_in = is_rim_sample[keep_s]
            m_cnt = len(pts_in)

            # Compute 3D surface tangent frame & normals
            eps = 2.0e-3
            _, p_sp, _ = _sample_template_3d_surface(tmpl, np.minimum(s_in + eps, 1.0), tau_in, L_t, W_t, e1, e2, e3, org.p_base)
            _, p_sm, _ = _sample_template_3d_surface(tmpl, np.maximum(s_in - eps, 0.0), tau_in, L_t, W_t, e1, e2, e3, org.p_base)
            _, p_tp, _ = _sample_template_3d_surface(tmpl, s_in, np.minimum(tau_in + eps, 1.0), L_t, W_t, e1, e2, e3, org.p_base)
            _, p_tm, _ = _sample_template_3d_surface(tmpl, s_in, np.maximum(tau_in - eps, -1.0), L_t, W_t, e1, e2, e3, org.p_base)

            du_v = (p_sp - p_sm) / np.maximum(np.minimum(s_in + eps, 1.0) - np.maximum(s_in - eps, 0.0), 1e-6)[:, None]
            dv_v = (p_tp - p_tm) / np.maximum(np.minimum(tau_in + eps, 1.0) - np.maximum(tau_in - eps, -1.0), 1e-6)[:, None]
            len_ds = np.linalg.norm(du_v, axis=1)
            len_dt = np.linalg.norm(dv_v, axis=1)
            t1 = du_v / np.maximum(len_ds[:, None], 1e-9)
            nrm = np.cross(t1, dv_v)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
            t2 = np.cross(nrm, t1)
            t2 /= np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-9)

            xyzw = Rotation.from_matrix(np.stack([t1, t2, nrm], axis=2)).as_quat()
            quats_new = np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]]).astype(np.float32)

            step_s = 1.0 / max(n_s - 1, 1)
            step_t = 2.0 / max(n_tau - 1, 1)
            rim_shrink = np.where(rim_in, 0.72, 1.0)
            sc_1 = np.clip(0.56 * len_ds * step_s * rim_shrink, 0.30 * p_med, 2.0 * p_med)
            sc_2 = np.clip(0.56 * len_dt * step_t * rim_shrink, 0.28 * p_med, 2.0 * p_med)
            sc_3 = np.full(m_cnt, 0.14 * p_med, dtype=np.float64)
            scales_new = np.column_stack([sc_1, sc_2, sc_3]).astype(np.float32)
            cov6_new = build_cov6_from_sq(scales_new, quats_new)

            # Host photorealistic appearance + Medial-Axis EDT midrib/vein highlight!
            k_q = min(4, len(ref_k))
            d_q, idx_q = tex_tree.query(np.column_stack([s_in, 0.65 * tau_in]), k=k_q)
            if k_q == 1:
                d_q, idx_q = d_q[:, None], idx_q[:, None]
            w_q = 1.0 / np.maximum(d_q, 0.015) ** 2
            w_q /= np.sum(w_q, axis=1, keepdims=True)
            rgb_interp = np.einsum("mk,mkc->mc", w_q.astype(np.float32), rgb_ref[idx_q])
            shs_interp = np.einsum("mk,mksc->msc", w_q.astype(np.float32), shs_ref[idx_q])

            shade_mod = np.clip(1.0 + 0.24 * (np.abs(nrm @ sky_dir) - abs(float(e3 @ sky_dir))), 0.78, 1.20).astype(np.float32)[:, None]
            medial_vein_lift = (0.055 * (edt_in ** 1.4)).astype(np.float32)[:, None]
            rgb_final = np.clip(rgb_interp * shade_mod + medial_vein_lift, 0.0, 1.0).astype(np.float32)
            shs_final = shs_interp.copy()
            shs_final[:, 0, :] = ((rgb_final - 0.5) / SH_C0).astype(np.float32)
            shs_final[:, 1:, :] *= 0.40

            new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
            cur_offset += m_cnt

            means_parts.append(pts_in.astype(np.float32))
            scales_parts.append(scales_new)
            quats_parts.append(quats_new)
            cov6_parts.append(cov6_new)
            nrms_parts.append(nrm.astype(np.float32))
            opac_parts.append(np.full(m_cnt, 0.96, dtype=np.float32))
            rgb_parts.append(rgb_final)
            shs_parts.append(shs_final)
            lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_cnt, -1, dtype=np.int32))

            new_organs.append(
                replace(
                    org,
                    organ_kind="LAMINAR_BLADE",
                    centroid=pts_in.mean(axis=0),
                    e1=e1,
                    e2=e2,
                    e3=e3,
                    length=L_t,
                    width=W_t,
                    thickness=float(np.ptp((pts_in - org.p_base[None, :]) @ e3)),
                    kernel_indices=new_ki,
                    mean_rgb=rgb_final.mean(axis=0).astype(np.float32),
                )
            )
        else:
            m_k = len(k_orig)
            new_ki = np.arange(cur_offset, cur_offset + m_k, dtype=np.int32)
            cur_offset += m_k
            means_parts.append(host_model.cloud.means[k_orig].copy())
            scales_parts.append(host_model.cloud.scales[k_orig].copy())
            quats_parts.append(host_model.cloud.quats_wxyz[k_orig].copy())
            cov6_parts.append(host_model.cloud.cov6[k_orig].copy())
            nrms_parts.append(host_model.cloud.surfel_normals[k_orig].copy())
            opac_parts.append(host_model.cloud.opacities[k_orig].copy())
            rgb_parts.append(host_model.cloud.rgb_dc[k_orig].copy())
            shs_parts.append(host_model.cloud.shs[k_orig].copy())
            lbl_parts.append(np.full(m_k, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_k, -1, dtype=np.int32))
            new_organs.append(replace(org, kernel_indices=new_ki))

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
        host_model.support,
        support_kernel_mask=(lbl_out == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_out == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=host_model.scene_name,
        p_med=host_model.p_med,
        support=out_sup,
        stem_chains=list(host_model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_out,
        stem_owner=np.concatenate(stem_own_parts),
    )
    stats = {
        "converted_organs": converted_cnt,
        "rigid_host_support_and_stem_kernels": int(rigid_mask.sum()),
        "host_support_drift_pmed": 0.0,
        "output_total_kernels": int(len(out_cloud.means)),
        "template_usage_counts": tmpl_usage,
    }
    return out_model, stats
