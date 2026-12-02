"""Unified Natural Botanical NPR v02 for Cross-Species Xenografts, Arbitrary 2D Silhouettes & Chimeras.

Brings the updated v02 pipeline (v02 refined recognition + Direction 1 Global 3D Canopy AO/Sun-Cone/SSS relighting +
Direction 2 Flow-Aligned 3D Brushstroke & Petal-Dab Primitives) to ALL forms of botanical grafting:

1. Cross-Plant Real 3D Organ Xenografts & Partial-Crown Symbiosis (`DONOR:<key>`).
2. Analytical 3D Morphological Leaf Sculpting (`palmate_maple_5lobe`, `ginkgo_biloba_fan`, `monstera_fenestrated`, etc.).
3. Arbitrary 2D Binary Silhouette Grafting (`SILHOUETTE:<key>` — butterflies, soaring birds, hand-drawn blossoms/leaves,
   kirigami cutouts, or user-uploaded/sketched custom PNGs): Medial-Axis EDT 3D structural rib embossing + outer/inner-hole
   rim surfels + Joint 3D Canopy AO/Sun-Cone relighting + Cutout-Preserving Radial 3D Brushstrokes!
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import secrets
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .adaptive_lamina_and_graph import build_cov6_from_sq
from .morphological_resynthesis import resynthesize_single_organ_3d
from .natural_npr_v02 import (
    NATURAL_NPR_V02_PRESETS,
    Botanical3DLightField,
    _harmonize_support_and_stems_v02,
    _hsv_to_rgb_vec,
    _regularize_volumetric_cluster_dabs,
    _rgb_to_hsv_vec,
    _rotmat_to_wxyz,
    _synthesize_blade_brushstrokes,
    compute_3d_botanical_light_field,
    shade_painterly_pigments,
)
from .organ_xenograft_and_silhouette import (
    CanonicalDonorOrgan3D,
    Silhouette3DTemplate,
    _sample_template_3d_surface,
    is_organ_leaf_graftable,
    load_binary_silhouette_png,
    prepare_silhouette_3d_template,
)
from .schema_and_io import (
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    AdaptiveOrganPatch,
    SceneGaussianCloud,
    UniversalBotanicalModel,
    resolve_write_path,
)

SH_C0 = 0.28209479177387814
_ALLOWED_UPLOAD_EXTS = {".png", ".bmp", ".jpg", ".jpeg"}
_MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # Strict 2 MB cap per uploaded silhouette image

PAPER_GROUNDS_V02: dict[str, tuple[float, float, float]] = {
    "oga_ghibli_gouache": (0.975, 0.974, 0.958),
    "plein_air_impasto": (0.972, 0.968, 0.952),
    "song_ink_celadon": (0.962, 0.942, 0.892),
    "curtis_botanical_watercolor": (0.978, 0.965, 0.935),
}

# Botanical & biomimetic scion pigment palettes (modulated by intrinsic micro-venation & Medial-Axis EDT relief!)
SCION_BOTANICAL_PALETTES: dict[str, tuple[np.ndarray, np.ndarray]] = {
    # (proximal_base_rgb, distal_apex_rgb)
    "crimson_maple": (
        np.array([0.68, 0.16, 0.12], dtype=np.float32),
        np.array([0.91, 0.34, 0.16], dtype=np.float32),
    ),
    "golden_ginkgo": (
        np.array([0.78, 0.64, 0.14], dtype=np.float32),
        np.array([0.96, 0.84, 0.22], dtype=np.float32),
    ),
    "jade_monstera": (
        np.array([0.11, 0.42, 0.24], dtype=np.float32),
        np.array([0.24, 0.62, 0.32], dtype=np.float32),
    ),
    "spring_fern": (
        np.array([0.22, 0.54, 0.18], dtype=np.float32),
        np.array([0.52, 0.78, 0.26], dtype=np.float32),
    ),
    "morpho_azure_butterfly": (
        np.array([0.12, 0.35, 0.78], dtype=np.float32),
        np.array([0.24, 0.74, 0.96], dtype=np.float32),
    ),
    "monarch_amber_butterfly": (
        np.array([0.72, 0.26, 0.10], dtype=np.float32),
        np.array([0.97, 0.68, 0.16], dtype=np.float32),
    ),
    "sakura_rose_blossom": (
        np.array([0.80, 0.30, 0.50], dtype=np.float32),
        np.array([0.97, 0.72, 0.82], dtype=np.float32),
    ),
    "celadon_dove_jade": (
        np.array([0.54, 0.74, 0.66], dtype=np.float32),
        np.array([0.91, 0.95, 0.89], dtype=np.float32),
    ),
}

SCION_PALETTE_LABELS: dict[str, str] = {
    "host_chlorophyll": "原生叶绿素脉络 (Host Chlorophyll)",
    "crimson_maple": "秋日霜枫绯红 (Crimson Maple)",
    "golden_ginkgo": "金秋银杏藤黄 (Golden Ginkgo)",
    "jade_monstera": "热带翡翠浓绿 (Jade Emerald)",
    "spring_fern": "新芽嫩翠春绿 (Spring Sprout)",
    "morpho_azure_butterfly": "闪蝶石青宝蓝 (Morpho Azure)",
    "monarch_amber_butterfly": "金斑琥珀橙黄 (Monarch Amber)",
    "sakura_rose_blossom": "绯樱胭脂粉白 (Sakura Rose)",
    "celadon_dove_jade": "秘色青瓷白羽 (Celadon Alabaster)",
}


# ---------------------------------------------------------------------------
# 1. Built-In 2D Binary Silhouette Library & Hardened Custom Upload Ingestion
# ---------------------------------------------------------------------------


def encode_silhouette_icon_data_url(tmpl: Silhouette3DTemplate, size: int = 96) -> str:
    """Encode Silhouette3DTemplate.preview_u8 into a sanitized small PNG data URL for UI thumbnails."""
    im = Image.fromarray(tmpl.preview_u8).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=6)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_builtin_silhouette_library(sil_dir: str | Path) -> dict[str, tuple[str, Silhouette3DTemplate, Path]]:
    """Materialize 6 diverse 512x512 2D binary silhouette PNGs (butterflies, birds, blossoms, kirigami leaves)."""
    out_d = resolve_write_path(sil_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    H = W = 512
    yy, xx = np.meshgrid(np.linspace(1.0, 0.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    ax = np.abs(xx)

    specs: list[tuple[str, str, np.ndarray]] = []

    # 1. Swallowtail Butterfly (Papilio twin-wing silhouette with 4 wing ocelli cutouts & twin swallowtails!)
    forewing = (((ax - 0.38) / 0.44) ** 2 + ((yy - 0.64 - 0.22 * ax) / 0.24) ** 2) < 1.0
    hindwing = (((ax - 0.26) / 0.30) ** 2 + ((yy - 0.34) / 0.19) ** 2) < 1.0
    swallow_tail = (yy >= 0.10) & (yy <= 0.28) & (np.abs(ax - 0.24) <= 0.038 * (1.0 - (0.28 - yy) / 0.20))
    body_stem = (yy >= 0.03) & (yy <= 0.85) & (ax <= 0.038)
    wing_windows = (((ax - 0.46) / 0.088) ** 2 + ((yy - 0.68) / 0.068) ** 2 < 1.0) | (
        ((ax - 0.28) / 0.068) ** 2 + ((yy - 0.36) / 0.055) ** 2 < 1.0
    )
    specs.append(("swallowtail_butterfly", "凤尾蝶双翼穿孔剪影", (forewing | hindwing | swallow_tail | body_stem) & (~wing_windows)))

    # 2. Soaring Songbird / Origami Peace Dove (symmetrical spread-wing bird with feather notches & wing eyelets!)
    canvas_d = np.zeros((H, W), dtype=np.uint8)
    pts_half = np.array([
        [256, 496], [246, 420], [185, 395], [225, 345], [88, 305], [36, 212],
        [120, 224], [72, 142], [168, 178], [144, 96], [225, 166], [238, 80], [256, 40],
    ], dtype=np.int32)
    pts_mirror = np.column_stack([W - pts_half[::-1, 0], pts_half[::-1, 1]])
    cv2.fillPoly(canvas_d, [np.vstack([pts_half, pts_mirror])], 255, lineType=cv2.LINE_AA)
    cv2.circle(canvas_d, (162, 238), 21, 0, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas_d, (W - 162, 238), 21, 0, -1, lineType=cv2.LINE_AA)
    specs.append(("soaring_songbird_dove", "展翅飞鸟白鸽剪影", canvas_d > 127))

    # 3. Hand-Drawn 5-Petal Notched Sakura/Plum Blossom with Stamen Star Cutouts!
    dx_b = xx
    dy_b = yy - 0.54
    rad_b = np.hypot(dx_b, dy_b)
    ang_b = np.arctan2(dx_b, dy_b)  # 0 at top petal
    petal_wave = np.abs(np.cos(2.5 * ang_b)) ** 0.58
    # Subtle Sakura apical notch at the tip of each of the 5 petals!
    tip_notch = 0.075 * (np.abs(np.cos(2.5 * ang_b)) ** 14.0)
    r_outer = 0.43 * (0.34 + 0.66 * petal_wave - tip_notch)
    blossom_body = rad_b <= r_outer
    pedicel_stem = (yy >= 0.03) & (yy <= 0.34) & (ax <= 0.030)
    stamen_holes = (rad_b >= 0.085) & (rad_b <= 0.145) & (np.cos(5.0 * ang_b) > 0.52)
    specs.append(("handdrawn_sakura_blossom", "手绘五瓣樱梅镂空剪影", (blossom_body | pedicel_stem) & (~stamen_holes)))

    # 4. Kirigami Lace-Cut Cordate Bodhi Leaf (heart belly + caudate drip-tip + 8 diamond lace windows!)
    s_b = np.clip((yy - 0.10) / 0.88, 0.0, 1.0)
    heart_w = 0.78 * np.sin(np.pi * np.clip(s_b / 0.74, 0.0, 1.0) ** 0.56) * (s_b <= 0.74)
    drip_tail = 0.095 * np.maximum(0.0, 1.0 - (s_b - 0.58) / 0.42) ** 1.35 * (s_b > 0.58)
    cordate_lobes = (((xx - 0.20) / 0.22) ** 2 + ((yy - 0.16) / 0.09) ** 2 < 1.0) | (
        ((xx + 0.20) / 0.22) ** 2 + ((yy - 0.16) / 0.09) ** 2 < 1.0
    )
    petiole_b = (yy >= 0.02) & (yy <= 0.15) & (ax <= 0.026)
    lace_holes = np.zeros_like(petiole_b)
    for yc, rx, ry in [(0.27, 0.24, 0.058), (0.43, 0.29, 0.064), (0.58, 0.23, 0.055)]:
        for sgn in (-1.0, 1.0):
             u_rot = (xx - sgn * rx) * math.cos(0.45 * sgn) + (yy - yc) * math.sin(0.45 * sgn)
             v_rot = -(xx - sgn * rx) * math.sin(0.45 * sgn) + (yy - yc) * math.cos(0.45 * sgn)
             lace_holes |= ((u_rot / 0.105) ** 2 + (v_rot / ry) ** 2) < 1.0
    kirigami_fg = (petiole_b | cordate_lobes | ((yy >= 0.12) & (yy <= 0.98) & (ax <= np.maximum(heart_w, drip_tail)))) & (~lace_holes)
    specs.append(("kirigami_lace_heart", "剪纸镂空菩提心叶剪影", kirigami_fg))

    # 5. Crescent Moon Moth (Actias luna silhouette with sweeping hindwing tails & crescent eye-windows!)
    moth_fore = (((ax - 0.40) / 0.46) ** 2 + ((yy - 0.68 - 0.12 * ax) / 0.21) ** 2) < 1.0
    moth_hind = (((ax - 0.24) / 0.27) ** 2 + ((yy - 0.44) / 0.18) ** 2) < 1.0
    tail_curve = 0.20 + 0.09 * ((0.36 - np.clip(yy, 0.04, 0.36)) / 0.32) ** 1.5
    long_streamer = (yy >= 0.04) & (yy <= 0.38) & (np.abs(ax - tail_curve) <= 0.042 * (0.45 + 0.55 * (yy / 0.38)))
    moth_body = (yy >= 0.03) & (yy <= 0.84) & (ax <= 0.036)
    crescent_eye = (((ax - 0.42) / 0.075) ** 2 + ((yy - 0.70) / 0.055) ** 2) < 1.0
    specs.append(("crescent_moon_moth", "长尾水青蛾流苏剪影", (moth_fore | moth_hind | long_streamer | moth_body) & (~crescent_eye)))

    # 6. Spiny Holly Crest (Ilex aquifolium with concave arcs & acuminate marginal spines!)
    s_h = np.clip((yy - 0.08) / 0.88, 0.0, 1.0)
    scallop = np.abs(((s_h * 4.0) % 1.0) - 0.5) * 2.0
    holly_env = 0.60 * np.sin(np.pi * (s_h ** 0.76)) * (0.56 + 0.52 * (scallop ** 1.8))
    holly_fg = ((yy >= 0.02) & (yy <= 0.11) & (ax <= 0.028)) | ((yy > 0.08) & (yy <= 0.97) & (ax <= holly_env))
    specs.append(("spiny_holly_crest", "刺叶冬青尖齿剪影", holly_fg))

    library: dict[str, tuple[str, Silhouette3DTemplate, Path]] = {}
    for sil_id, zh_title, fg_bool in specs:
        png_p = resolve_write_path(out_d / f"{sil_id}.png")
        if not png_p.is_file():
            img_u8 = np.where(fg_bool, 15, 255).astype(np.uint8)
            Image.fromarray(img_u8).save(png_p)
        tmpl = load_binary_silhouette_png(png_p, apex_at_top_of_image=True)
        library[sil_id] = (zh_title, tmpl, png_p)
    return library


def _verify_image_magic_bytes(raw_bytes: bytes) -> bool:
    """Inspect magic bytes header to verify genuine PNG, JPEG, or BMP raster structure."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return True
    if raw_bytes.startswith(b"BM") and len(raw_bytes) >= 54:
        return True
    return False


def validate_and_ingest_custom_silhouette_bytes(
    raw_bytes: bytes,
    filename_hint: str,
    upload_dir: str | Path,
    custom_label: str | None = None,
) -> tuple[str, str, Silhouette3DTemplate, Path]:
    """Securely validate, CDR-sanitize, and ingest an untrusted user-uploaded 2D silhouette image.

    Enforces mandatory file-upload security controls:
    - Strict byte-length cap (<= 2 MB) & allow-listed extension (.png/.bmp/.jpg/.jpeg).
    - Magic-byte header verification + PIL structural verification.
    - Full CDR active-content & metadata stripping by re-encoding pure grayscale pixels into a fresh PNG.
    - Unpredictable CSPRNG UUID filename stored outside the web static root with non-executable permissions.
    """
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) < 64:
        raise ValueError("Uploaded silhouette file is empty or truncated.")
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded silhouette exceeds the 2 MB safety limit.")

    safe_base = os.path.basename(str(filename_hint or "upload.png"))
    ext = Path(safe_base).suffix.lower()
    if ext not in _ALLOWED_UPLOAD_EXTS:
        raise ValueError(f"Unsupported file type '{ext}'; only PNG, JPG, or BMP silhouette images are allowed.")

    if not _verify_image_magic_bytes(bytes(raw_bytes)):
        raise ValueError("File header magic bytes do not match a valid PNG, JPG, or BMP image.")

    # Structural verification pass
    with Image.open(io.BytesIO(raw_bytes)) as im_check:
        im_check.verify()

    # Decode pixels cleanly & strip all metadata/EXIF/chunks via pure array re-encoding (CDR)
    with Image.open(io.BytesIO(raw_bytes)) as im_dec:
        w, h = im_dec.size
        if w < 16 or h < 16 or w > 2048 or h > 2048:
            raise ValueError(f"Image dimensions ({w}x{h}) must be between 16x16 and 2048x2048.")
        # Handle RGBA transparency cleanly: composite over white background if alpha channel exists!
        if im_dec.mode in ("RGBA", "LA") or ("transparency" in im_dec.info):
            rgba = im_dec.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            comp = Image.alpha_composite(white_bg, rgba).convert("L")
            gray_u8 = np.asarray(comp, dtype=np.uint8)
        else:
            gray_u8 = np.asarray(im_dec.convert("L"), dtype=np.uint8)

    sil_id = f"custom_{secrets.token_hex(6)}"
    tmpl = prepare_silhouette_3d_template(gray_u8.astype(np.float32), name=sil_id, apex_at_top_of_image=True)

    up_root = resolve_write_path(upload_dir)
    up_root.mkdir(parents=True, exist_ok=True)
    dest_path = resolve_write_path(up_root / f"{sil_id}.png")

    # Save stripped pure grayscale PNG & enforce non-executable file mode (0o600)
    clean_buf = io.BytesIO()
    Image.fromarray(gray_u8).save(clean_buf, format="PNG", compress_level=6)
    tmp_path = dest_path.with_name(f".{dest_path.name}.tmp")
    tmp_path.write_bytes(clean_buf.getvalue())
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, dest_path)

    raw_lbl = (custom_label or Path(safe_base).stem or "自定义剪影").strip()
    clean_lbl = re.sub(r"[^\w\u4e00-\u9fff\-\s]", "", raw_lbl)[:28].strip() or "自定义 2D 剪影"
    return sil_id, clean_lbl, tmpl, dest_path


# ---------------------------------------------------------------------------
# 2. Single-Organ 2D Silhouette -> 3D Curved Lamina Scion Synthesizer
# ---------------------------------------------------------------------------


def synthesize_single_silhouette_organ_3d(
    org: AdaptiveOrganPatch,
    tmpl: Silhouette3DTemplate,
    host_cloud: SceneGaussianCloud,
    plant_span: float,
    p_med: float,
    palette_name: str | None = None,
    size_multiplier: float = 1.10,
) -> tuple[dict[str, np.ndarray], AdaptiveOrganPatch]:
    """Sculpt a single 3D organ from an arbitrary 2D binary silhouette template anchored at org.p_base!"""
    k_orig = org.kernel_indices
    e1 = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
    e3 = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
    if e3[2] < 0.0:
        e3 = -e3
    e2 = np.cross(e3, e1)
    e2 /= max(float(np.linalg.norm(e2)), 1e-12)
    e3 = np.cross(e1, e2)

    act_k = k_orig[host_cloud.opacities[k_orig] >= 0.04]
    ref_k = act_k if len(act_k) >= 4 else k_orig
    pts_ref = host_cloud.means[ref_k].astype(np.float64)
    xi_ref = np.clip(((pts_ref - org.p_base[None, :]) @ e1) / max(org.length, 1e-4), 0.0, 1.0)
    eta_ref = np.clip(((pts_ref - org.centroid[None, :]) @ e2) / max(0.5 * org.width, 2.0 * p_med), -1.0, 1.0)
    tex_tree = cKDTree(np.column_stack([xi_ref, 0.65 * eta_ref]))
    rgb_ref = host_cloud.rgb_dc[ref_k]
    shs_ref = host_cloud.shs[ref_k]

    L_t = float(np.clip(org.length * size_multiplier, 5.2 * p_med, 0.19 * plant_span))
    W_t = float(np.clip(L_t * tmpl.aspect_w_over_l, 4.0 * p_med, 0.21 * plant_span))

    n_s = int(np.clip(round(L_t / (0.90 * p_med)), 28, 68))
    n_tau = int(np.clip(round(W_t / (0.90 * p_med)), 24, 64))
    s_lin = np.linspace(0.012, 0.988, n_s)
    tau_lin = np.linspace(-0.988, 0.988, n_tau)
    SS, TT = np.meshgrid(s_lin, tau_lin, indexing="ij")
    TT[1::2, :] += 0.35 * (tau_lin[1] - tau_lin[0])
    s_grid = np.concatenate([SS.ravel(), tmpl.rim_s])
    tau_grid = np.clip(np.concatenate([TT.ravel(), tmpl.rim_tau]), -0.995, 0.995)
    is_rim = np.zeros(len(s_grid), dtype=bool)
    if len(tmpl.rim_s) > 0:
        is_rim[-len(tmpl.rim_s) :] = True

    inside, pts_all, edt_all = _sample_template_3d_surface(tmpl, s_grid, tau_grid, L_t, W_t, e1, e2, e3, org.p_base)
    keep_s = inside | is_rim
    if int(keep_s.sum()) < 6:
        keep_s[: min(8, len(keep_s))] = True

    s_in = s_grid[keep_s]
    tau_in = tau_grid[keep_s]
    pts_in = pts_all[keep_s]
    edt_in = edt_all[keep_s]
    rim_in = is_rim[keep_s]
    m_cnt = len(pts_in)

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
    if float(np.mean(nrm[:, 2])) < -0.15:
        nrm = -nrm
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

    k_q = min(4, len(ref_k))
    d_q, idx_q = tex_tree.query(np.column_stack([s_in, 0.65 * tau_in]), k=k_q)
    if k_q == 1:
        d_q, idx_q = d_q[:, None], idx_q[:, None]
    w_q = 1.0 / np.maximum(d_q, 0.015) ** 2
    w_q /= np.sum(w_q, axis=1, keepdims=True)
    rgb_interp = np.einsum("mk,mkc->mc", w_q.astype(np.float32), rgb_ref[idx_q])
    shs_interp = np.einsum("mk,mksc->msc", w_q.astype(np.float32), shs_ref[idx_q])

    sky_dir = np.array([0.22, -0.18, 0.96], dtype=np.float64)
    sky_dir /= np.linalg.norm(sky_dir)
    shade_mod = np.clip(1.0 + 0.22 * (np.abs(nrm @ sky_dir) - abs(float(e3 @ sky_dir))), 0.80, 1.18).astype(np.float32)[:, None]
    medial_vein_lift = (0.055 * (edt_in ** 1.35)).astype(np.float32)[:, None]
    rgb_final = np.clip(rgb_interp * shade_mod + medial_vein_lift, 0.0, 1.0).astype(np.float32)

    if palette_name and palette_name != "host_chlorophyll" and palette_name in SCION_BOTANICAL_PALETTES:
        c_prox, c_dist = SCION_BOTANICAL_PALETTES[palette_name]
        # Blend proximal->distal + lateral wing/petal spread so butterflies/birds/blossoms have rich 2D radial gradients!
        rad_prog = np.clip(0.58 * s_in + 0.42 * np.abs(tau_in), 0.0, 1.0).astype(np.float32)[:, None]
        lum_h = 0.299 * rgb_final[:, 0] + 0.587 * rgb_final[:, 1] + 0.114 * rgb_final[:, 2]
        med_lh = max(float(np.median(lum_h)), 0.12)
        rel_tex = np.clip(lum_h / med_lh, 0.78, 1.24)[:, None]
        rib_accent = (0.90 + 0.22 * (edt_in ** 0.85)).astype(np.float32)[:, None]
        pal_grad = (1.0 - rad_prog) * c_prox[None, :] + rad_prog * c_dist[None, :]
        rgb_final = np.clip(pal_grad * rel_tex * rib_accent, 0.0, 1.0).astype(np.float32)

    shs_final = shs_interp.copy()
    shs_final[:, 0, :] = ((rgb_final - 0.5) / SH_C0).astype(np.float32)
    shs_final[:, 1:, :] *= 0.22

    # Update 24-pt periodic B-spline radial envelope so editor wireframe tracks the new silhouette cleanly!
    ctr_new = pts_in.mean(axis=0)
    u_c = (pts_in - ctr_new[None, :]) @ e1 / max(0.5 * L_t, 1e-4)
    v_c = (pts_in - ctr_new[None, :]) @ e2 / max(0.5 * W_t, 1e-4)
    ang_c = np.arctan2(v_c, u_c)
    rad_c = np.hypot(u_c, v_c)
    K_ctrl = len(org.periodic_ctrl_r)
    thetas = np.linspace(-math.pi, math.pi, K_ctrl, endpoint=False)
    ctrl_r_new = np.ones(K_ctrl, dtype=np.float64)
    for bi, th in enumerate(thetas):
        d_ang = np.abs(((ang_c - th + math.pi) % (2.0 * math.pi)) - math.pi)
        in_sec = rad_c[d_ang <= (math.pi / K_ctrl) * 1.6]
        ctrl_r_new[bi] = float(np.clip(np.percentile(in_sec, 95.0), 0.28, 1.45)) if len(in_sec) >= 2 else 0.85

    patch_new = replace(
        org,
        organ_kind="LAMINAR_BLADE",
        centroid=ctr_new,
        e1=e1,
        e2=e2,
        e3=e3,
        length=L_t,
        width=W_t,
        thickness=max(float(np.ptp((pts_in - org.p_base[None, :]) @ e3)), 1.5 * p_med),
        periodic_ctrl_r=ctrl_r_new,
        mean_rgb=rgb_final.mean(axis=0).astype(np.float32),
    )
    pack = {
        "means": pts_in.astype(np.float32),
        "scales": scales_new,
        "quats": quats_new,
        "cov6": cov6_new,
        "normals": nrm.astype(np.float32),
        "opacities": np.full(m_cnt, 0.96, dtype=np.float32),
        "rgb_dc": rgb_final,
        "shs": shs_final,
    }
    return pack, patch_new


# ---------------------------------------------------------------------------
# 3. Selective Xenograft & Multi-Modal Chimera Composers (Host + Donor + 3D Morph + 2D Silhouette)
# ---------------------------------------------------------------------------


def compose_selective_xenograft_plant(
    host_model: UniversalBotanicalModel,
    donor_banks: dict[str, list[CanonicalDonorOrgan3D]],
    organ_assignment: dict[int, str],
    size_multiplier: float = 1.0,
) -> tuple[UniversalBotanicalModel, set[int], dict[str, Any]]:
    """Transplant real 3D donor organs onto selected host organs while preserving 'KEEP_HOST' native organs untouched!"""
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

    fol_m = host_model.kernel_labels >= 0
    host_med_lum = (
        float(np.median(0.299 * host_model.cloud.rgb_dc[fol_m, 0] + 0.587 * host_model.cloud.rgb_dc[fol_m, 1] + 0.114 * host_model.cloud.rgb_dc[fol_m, 2]))
        if np.any(fol_m)
        else 0.45
    )

    new_organs: list[AdaptiveOrganPatch] = []
    grafted_oids: set[int] = set()
    cur_offset = int(rigid_mask.sum())
    usage_counts: dict[str, int] = {}

    for slot_i, org in enumerate(host_model.organs):
        k_idx = org.kernel_indices
        if len(k_idx) == 0:
            continue

        choice = organ_assignment.get(org.organ_id, "KEEP_HOST")
        can_graft = (
            choice != "KEEP_HOST"
            and choice in donor_banks
            and len(donor_banks[choice]) > 0
            and is_organ_leaf_graftable(org, host_model, h_can, allow_floral_clusters=True)
        )

        if can_graft:
            bank_list = donor_banks[choice]
            donor = bank_list[slot_i % len(bank_list)]
            usage_counts[choice] = usage_counts.get(choice, 0) + 1
            grafted_oids.add(org.organ_id)

            e1_h = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
            e3_h = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
            if e3_h[2] < 0.0:
                e3_h = -e3_h
            e2_h = np.cross(e3_h, e1_h)
            e2_h /= max(float(np.linalg.norm(e2_h)), 1e-12)
            e3_h = np.cross(e1_h, e2_h)
            R_h = np.column_stack([e1_h, e2_h, e3_h])

            L_tgt = float(np.clip(org.length * size_multiplier, 4.5 * host_model.p_med, 0.20 * plant_span))
            pts_local = np.column_stack([donor.u_norm, donor.v_norm, donor.w_norm]) * L_tgt
            pts_world = (org.p_base[None, :] + pts_local @ R_h.T).astype(np.float32)

            R_world = np.einsum("ij,njk->nik", R_h, donor.local_rot_mats)
            xyzw = Rotation.from_matrix(R_world).as_quat()
            quats_w = np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]]).astype(np.float32)
            scales_w = np.clip(donor.scales_norm * L_tgt, 0.22 * host_model.p_med, 3.6 * host_model.p_med).astype(np.float32)
            cov6_w = build_cov6_from_sq(scales_w, quats_w)
            nrms_w = (donor.local_normals @ R_h.T).astype(np.float32)

            donor_lum = float(np.median(0.299 * donor.rgb_dc[:, 0] + 0.587 * donor.rgb_dc[:, 1] + 0.114 * donor.rgb_dc[:, 2]))
            exp_gain = float(np.clip((host_med_lum / max(donor_lum, 0.10)) ** 0.35, 0.82, 1.22))
            rgb_w = np.clip(donor.rgb_dc * exp_gain, 0.0, 1.0).astype(np.float32)

            m_cnt = len(pts_world)
            shs_w = np.zeros((m_cnt, 16, 3), dtype=np.float32)
            shs_w[:, 0, :] = ((rgb_w - 0.5) / SH_C0).astype(np.float32)
            shs_w[:, 1:, :] = donor.shs_ac * 0.45

            new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
            cur_offset += m_cnt

            means_parts.append(pts_world)
            scales_parts.append(scales_w)
            quats_parts.append(quats_w)
            cov6_parts.append(cov6_w)
            nrms_parts.append(nrms_w)
            opac_parts.append(donor.opacities.copy())
            rgb_parts.append(rgb_w)
            shs_parts.append(shs_w)
            lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_cnt, -1, dtype=np.int32))

            w_scale = donor.orig_width / max(donor.orig_length, 1e-5)
            t_scale = donor.orig_thickness / max(donor.orig_length, 1e-5)
            new_organs.append(
                replace(
                    org,
                    organ_kind=donor.organ_kind,
                    centroid=pts_world.mean(axis=0).astype(np.float64),
                    e1=e1_h,
                    e2=e2_h,
                    e3=e3_h,
                    length=L_tgt,
                    width=max(L_tgt * w_scale, 3.5 * host_model.p_med),
                    thickness=max(L_tgt * t_scale, 1.5 * host_model.p_med),
                    periodic_ctrl_r=donor.periodic_ctrl_r.copy(),
                    apex_cusp_gamma=donor.apex_cusp_gamma,
                    kernel_indices=new_ki,
                    mean_rgb=rgb_w.mean(axis=0).astype(np.float32),
                )
            )
        else:
            usage_counts["KEEP_HOST"] = usage_counts.get("KEEP_HOST", 0) + 1
            m_cnt = len(k_idx)
            new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
            cur_offset += m_cnt

            means_parts.append(host_model.cloud.means[k_idx].copy())
            scales_parts.append(host_model.cloud.scales[k_idx].copy())
            quats_parts.append(host_model.cloud.quats_wxyz[k_idx].copy())
            cov6_parts.append(host_model.cloud.cov6[k_idx].copy())
            nrms_parts.append(host_model.cloud.surfel_normals[k_idx].copy())
            opac_parts.append(host_model.cloud.opacities[k_idx].copy())
            rgb_parts.append(host_model.cloud.rgb_dc[k_idx].copy())
            shs_parts.append(host_model.cloud.shs[k_idx].copy())
            lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
            stem_own_parts.append(host_model.stem_owner[k_idx].copy())
            new_organs.append(replace(org, kernel_indices=new_ki))

    lbl_all = np.concatenate(lbl_parts).astype(np.int32)
    out_cloud = SceneGaussianCloud(
        means=np.vstack(means_parts).astype(np.float32),
        scales=np.vstack(scales_parts).astype(np.float32),
        quats_wxyz=np.vstack(quats_parts).astype(np.float32),
        cov6=np.vstack(cov6_parts).astype(np.float32),
        surfel_normals=np.vstack(nrms_parts).astype(np.float32),
        opacities=np.concatenate(opac_parts).astype(np.float32),
        rgb_dc=np.vstack(rgb_parts).astype(np.float32),
        shs=np.concatenate(shs_parts, axis=0).astype(np.float32),
    )
    out_sup = replace(
        host_model.support,
        support_kernel_mask=(lbl_all == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_all == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=host_model.scene_name,
        p_med=host_model.p_med,
        support=out_sup,
        stem_chains=list(host_model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_all,
        stem_owner=np.concatenate(stem_own_parts).astype(np.int32),
    )
    return out_model, grafted_oids, {"usage_counts": usage_counts, "grafted_organs": len(grafted_oids)}


def compose_botanical_chimera_graft(
    host_model: UniversalBotanicalModel,
    organ_spec_map: dict[int, tuple[str, str | None]],
    donor_banks: dict[str, list[CanonicalDonorOrgan3D]] | None = None,
    silhouette_templates: dict[str, Silhouette3DTemplate] | None = None,
    size_multiplier: float = 1.0,
    bypass_eligibility_for_explicit_ids: bool = False,
) -> tuple[UniversalBotanicalModel, set[int], dict[str, Any]]:
    """Assemble a multi-species grafted chimera uniting native leaves, 3D donors, 3D archetypes & arbitrary 2D silhouettes!

    Each entry in organ_spec_map maps `organ_id -> (mode_or_archetype, palette_name)`:
      - ("KEEP_HOST", None): preserve native host organ
      - ("DONOR:<key>", Optional[palette_name]): transplant real 3D scanned donor organ from donor_banks[<key>]
      - ("SILHOUETTE:<key>", Optional[palette_name]): sculpt 3D curved/embossed organ from 2D binary silhouette PNG!
      - ("palmate_maple_5lobe", "crimson_maple") / ("ginkgo_biloba_fan", "golden_ginkgo") / ("monstera_fenestrated", "jade_monstera"):
        sculpt razor-sharp 3D morphological leaf scion with natural botanical pigmentation!

    Returns: (chimera_model, precision_cutout_organ_ids, stats)
    """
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
    sz_mult = float(np.clip(size_multiplier, 0.45, 2.20))

    new_organs: list[AdaptiveOrganPatch] = []
    precision_cutout_oids: set[int] = set()
    cur_offset = int(rigid_mask.sum())
    spec_counts: dict[str, int] = {}

    for slot_i, org in enumerate(host_model.organs):
        k_idx = org.kernel_indices
        if len(k_idx) == 0:
            continue

        spec_mode, pal_name = organ_spec_map.get(org.organ_id, ("KEEP_HOST", None))
        explicit_hit = bypass_eligibility_for_explicit_ids and (org.organ_id in organ_spec_map) and (spec_mode != "KEEP_HOST")
        graft_ok = explicit_hit or is_organ_leaf_graftable(org, host_model, h_can, allow_floral_clusters=True)

        if not graft_ok or spec_mode == "KEEP_HOST":
            spec_counts["KEEP_HOST"] = spec_counts.get("KEEP_HOST", 0) + 1
            m_cnt = len(k_idx)
            new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
            cur_offset += m_cnt

            means_parts.append(host_model.cloud.means[k_idx].copy())
            scales_parts.append(host_model.cloud.scales[k_idx].copy())
            quats_parts.append(host_model.cloud.quats_wxyz[k_idx].copy())
            cov6_parts.append(host_model.cloud.cov6[k_idx].copy())
            nrms_parts.append(host_model.cloud.surfel_normals[k_idx].copy())
            opac_parts.append(host_model.cloud.opacities[k_idx].copy())
            rgb_parts.append(host_model.cloud.rgb_dc[k_idx].copy())
            shs_parts.append(host_model.cloud.shs[k_idx].copy())
            lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
            stem_own_parts.append(host_model.stem_owner[k_idx].copy())
            new_organs.append(replace(org, kernel_indices=new_ki))
            continue

        # Mode A: Cross-Plant Real 3D Donor Organ (`DONOR:<key>`)
        if spec_mode.startswith("DONOR:") and donor_banks is not None:
            d_key = spec_mode.split(":", 1)[1]
            if d_key not in donor_banks or len(donor_banks[d_key]) == 0:
                raise ValueError(f"Donor bank '{d_key}' not available.")
            bank_list = donor_banks[d_key]
            donor = bank_list[slot_i % len(bank_list)]
            spec_counts[spec_mode] = spec_counts.get(spec_mode, 0) + 1

            e1_h = org.e1 / max(float(np.linalg.norm(org.e1)), 1e-12)
            e3_h = org.e3 / max(float(np.linalg.norm(org.e3)), 1e-12)
            if e3_h[2] < 0.0:
                e3_h = -e3_h
            e2_h = np.cross(e3_h, e1_h)
            e2_h /= max(float(np.linalg.norm(e2_h)), 1e-12)
            e3_h = np.cross(e1_h, e2_h)
            R_h = np.column_stack([e1_h, e2_h, e3_h])

            L_tgt = float(np.clip(org.length * 1.12 * sz_mult, 4.5 * host_model.p_med, 0.22 * plant_span))
            pts_world = (org.p_base[None, :] + (np.column_stack([donor.u_norm, donor.v_norm, donor.w_norm]) * L_tgt) @ R_h.T).astype(np.float32)
            R_world = np.einsum("ij,njk->nik", R_h, donor.local_rot_mats)
            xyzw = Rotation.from_matrix(R_world).as_quat()
            quats_w = np.column_stack([xyzw[:, 3], xyzw[:, 0], xyzw[:, 1], xyzw[:, 2]]).astype(np.float32)
            scales_w = np.clip(donor.scales_norm * L_tgt, 0.22 * host_model.p_med, 3.6 * host_model.p_med).astype(np.float32)
            cov6_w = build_cov6_from_sq(scales_w, quats_w)
            nrms_w = (donor.local_normals @ R_h.T).astype(np.float32)
            rgb_w = np.clip(donor.rgb_dc, 0.0, 1.0).astype(np.float32)

            if pal_name and pal_name != "host_chlorophyll" and pal_name in SCION_BOTANICAL_PALETTES:
                c_prox, c_dist = SCION_BOTANICAL_PALETTES[pal_name]
                u_pr = np.clip(donor.u_norm, 0.0, 1.0).astype(np.float32)[:, None]
                lum_d = 0.299 * rgb_w[:, 0] + 0.587 * rgb_w[:, 1] + 0.114 * rgb_w[:, 2]
                rel_d = np.clip(lum_d / max(float(np.median(lum_d)), 0.12), 0.72, 1.28)[:, None]
                rgb_w = np.clip(((1.0 - u_pr) * c_prox[None, :] + u_pr * c_dist[None, :]) * rel_d, 0.0, 1.0).astype(np.float32)

            m_cnt = len(pts_world)
            shs_w = np.zeros((m_cnt, 16, 3), dtype=np.float32)
            shs_w[:, 0, :] = ((rgb_w - 0.5) / SH_C0).astype(np.float32)
            shs_w[:, 1:, :] = donor.shs_ac * 0.35

            new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
            cur_offset += m_cnt
            means_parts.append(pts_world)
            scales_parts.append(scales_w)
            quats_parts.append(quats_w)
            cov6_parts.append(cov6_w)
            nrms_parts.append(nrms_w)
            opac_parts.append(donor.opacities.copy())
            rgb_parts.append(rgb_w)
            shs_parts.append(shs_w)
            lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_cnt, -1, dtype=np.int32))

            w_scale = donor.orig_width / max(donor.orig_length, 1e-5)
            t_scale = donor.orig_thickness / max(donor.orig_length, 1e-5)
            new_organs.append(
                replace(
                    org,
                    organ_kind=donor.organ_kind,
                    centroid=pts_world.mean(axis=0).astype(np.float64),
                    e1=e1_h,
                    e2=e2_h,
                    e3=e3_h,
                    length=L_tgt,
                    width=max(L_tgt * w_scale, 3.5 * host_model.p_med),
                    thickness=max(L_tgt * t_scale, 1.5 * host_model.p_med),
                    periodic_ctrl_r=donor.periodic_ctrl_r.copy(),
                    apex_cusp_gamma=donor.apex_cusp_gamma,
                    kernel_indices=new_ki,
                    mean_rgb=rgb_w.mean(axis=0).astype(np.float32),
                )
            )
            continue

        # Mode B: Arbitrary 2D Binary Silhouette Grafting (`SILHOUETTE:<key>`)
        if spec_mode.startswith("SILHOUETTE:"):
            s_key = spec_mode.split(":", 1)[1]
            if silhouette_templates is None or s_key not in silhouette_templates:
                raise ValueError(f"2D silhouette template '{s_key}' not found in silhouette_templates.")
            tmpl = silhouette_templates[s_key]
            spec_counts[spec_mode] = spec_counts.get(spec_mode, 0) + 1
            precision_cutout_oids.add(org.organ_id)

            pack_sil, patch_sil = synthesize_single_silhouette_organ_3d(
                org, tmpl, host_model.cloud, plant_span, host_model.p_med,
                palette_name=pal_name, size_multiplier=1.12 * sz_mult,
            )
            m_cnt = len(pack_sil["means"])
            new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
            cur_offset += m_cnt

            means_parts.append(pack_sil["means"])
            scales_parts.append(pack_sil["scales"])
            quats_parts.append(pack_sil["quats"])
            cov6_parts.append(pack_sil["cov6"])
            nrms_parts.append(pack_sil["normals"])
            opac_parts.append(pack_sil["opacities"])
            rgb_parts.append(pack_sil["rgb_dc"])
            shs_parts.append(pack_sil["shs"])
            lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
            stem_own_parts.append(np.full(m_cnt, -1, dtype=np.int32))
            new_organs.append(replace(patch_sil, kernel_indices=new_ki))
            continue

        # Mode C: Analytical 3D Morphological Scion (5-Lobed Maple, Ginkgo Fan, Fenestrated Monstera, Fern, etc.)
        spec_counts[spec_mode] = spec_counts.get(spec_mode, 0) + 1
        precision_cutout_oids.add(org.organ_id)
        org_scaled = replace(org, length=org.length * sz_mult, width=org.width * sz_mult) if abs(sz_mult - 1.0) > 1e-3 else org
        pack, patch_new = resynthesize_single_organ_3d(
            org_scaled, spec_mode, host_model.cloud, plant_span, host_model.p_med, morph_blend=1.0
        )

        rgb_s = pack["rgb_dc"].copy()
        if pal_name is not None and pal_name != "host_chlorophyll" and pal_name in SCION_BOTANICAL_PALETTES:
            c_prox, c_dist = SCION_BOTANICAL_PALETTES[pal_name]
            pts_s = pack["means"].astype(np.float64)
            s_prog = np.clip(((pts_s - patch_new.p_base[None, :]) @ patch_new.e1) / max(patch_new.length, 1e-4), 0.0, 1.0).astype(np.float32)
            lum_s = 0.299 * rgb_s[:, 0] + 0.587 * rgb_s[:, 1] + 0.114 * rgb_s[:, 2]
            med_l = max(float(np.median(lum_s)), 0.12)
            rel_tex = np.clip(lum_s / med_l, 0.72, 1.28)[:, None]
            pal_grad = (1.0 - s_prog[:, None]) * c_prox[None, :] + s_prog[:, None] * c_dist[None, :]
            rgb_s = np.clip(pal_grad * rel_tex, 0.0, 1.0).astype(np.float32)
            pack["shs"][:, 0, :] = ((rgb_s - 0.5) / SH_C0).astype(np.float32)
            pack["shs"][:, 1:, :] *= 0.20

        m_cnt = len(pack["means"])
        new_ki = np.arange(cur_offset, cur_offset + m_cnt, dtype=np.int32)
        cur_offset += m_cnt

        means_parts.append(pack["means"])
        scales_parts.append(pack["scales"])
        quats_parts.append(pack["quats"])
        cov6_parts.append(pack["cov6"])
        nrms_parts.append(pack["normals"])
        opac_parts.append(pack["opacities"])
        rgb_parts.append(rgb_s)
        shs_parts.append(pack["shs"])
        lbl_parts.append(np.full(m_cnt, org.organ_id, dtype=np.int32))
        stem_own_parts.append(np.full(m_cnt, -1, dtype=np.int32))
        new_organs.append(replace(patch_new, kernel_indices=new_ki, mean_rgb=rgb_s.mean(axis=0).astype(np.float32)))

    lbl_all = np.concatenate(lbl_parts).astype(np.int32)
    out_cloud = SceneGaussianCloud(
        means=np.vstack(means_parts).astype(np.float32),
        scales=np.vstack(scales_parts).astype(np.float32),
        quats_wxyz=np.vstack(quats_parts).astype(np.float32),
        cov6=np.vstack(cov6_parts).astype(np.float32),
        surfel_normals=np.vstack(nrms_parts).astype(np.float32),
        opacities=np.concatenate(opac_parts).astype(np.float32),
        rgb_dc=np.vstack(rgb_parts).astype(np.float32),
        shs=np.concatenate(shs_parts, axis=0).astype(np.float32),
    )
    out_sup = replace(
        host_model.support,
        support_kernel_mask=(lbl_all == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_all == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=host_model.scene_name,
        p_med=host_model.p_med,
        support=out_sup,
        stem_chains=list(host_model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_all,
        stem_owner=np.concatenate(stem_own_parts).astype(np.int32),
    )
    return out_model, precision_cutout_oids, {"spec_counts": spec_counts}


# ---------------------------------------------------------------------------
# 4. Precision Cutout-Aware 3D Brushstrokes & Joint v02 Stylizer
# ---------------------------------------------------------------------------


def _stylize_precision_cutout_blade_brushstrokes(
    org: AdaptiveOrganPatch,
    model: UniversalBotanicalModel,
    lf: Botanical3DLightField,
    preset: str,
    ki_org: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a high-definition lobed/notched/perforated/2D-silhouette scion into flow-aligned 3D brushstrokes!

    Keeps the exact analytical/silhouette surfel positions (so butterfly wing windows, bird feather notches,
    5-pointed Maple clefts, Ginkgo V-notches & Monstera 3D holes remain 100% razor-sharp!) while orienting surfels
    along radial lobe/wing venation flow + adding dual-epidermal dry-brush bristle accents!
    """
    p_med = model.p_med
    pts = model.cloud.means[ki_org].copy()
    pts64 = pts.astype(np.float64)
    nrms = model.cloud.surfel_normals[ki_org].astype(np.float64)
    n_len = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms = np.where(n_len > 1e-8, nrms / np.maximum(n_len, 1e-8), org.e3[None, :])
    if float(np.mean(nrms[:, 2])) < -0.15:
        nrms = -nrms

    # Radial/pinnate venation or butterfly/bird wing-feather flow from p_base outward toward margins!
    radial_v = pts64 - org.p_base[None, :]
    flow_dir = 0.45 * org.e1[None, :] + 0.55 * (radial_v / np.maximum(np.linalg.norm(radial_v, axis=1, keepdims=True), 1e-5))
    flow_dir -= np.sum(flow_dir * nrms, axis=1, keepdims=True) * nrms
    f_nrm = np.linalg.norm(flow_dir, axis=1, keepdims=True)
    flow_dir = np.where(f_nrm > 1e-6, flow_dir / np.maximum(f_nrm, 1e-6), org.e1[None, :])
    lat_dir = np.cross(nrms, flow_dir)
    lat_dir /= np.maximum(np.linalg.norm(lat_dir, axis=1, keepdims=True), 1e-9)

    q_base = _rotmat_to_wxyz(np.stack([flow_dir, lat_dir, nrms], axis=-1))
    raw_max = np.maximum(model.cloud.scales[ki_org].max(axis=1), 0.72 * p_med)
    sc_base = np.column_stack([
        (1.46 * raw_max).astype(np.float32),
        (0.94 * raw_max).astype(np.float32),
        np.full(len(ki_org), max(0.16 * p_med, 2.0e-4), dtype=np.float32),
    ])

    u_p = ((pts64 - org.p_base[None, :]) @ org.e1) / max(org.length, 1e-4)
    v_p = ((pts64 - org.centroid[None, :]) @ org.e2) / max(0.5 * org.width, 1e-4)
    band_id = (np.floor(u_p * 7.5).astype(np.int32) * 11 + np.floor((v_p + 1.2) * 5.0).astype(np.int32))
    jitter = (0.68 * np.sin(band_id * 17.3 + org.organ_id * 5.1) + 0.32 * rng.uniform(-1.0, 1.0, size=len(ki_org))).astype(np.float32)

    ndotl_k = np.clip(nrms @ lf.sun_dir, -1.0, 1.0).astype(np.float32)
    sky_k = np.clip(0.5 + 0.5 * nrms[:, 2], 0.0, 1.0).astype(np.float32)

    rgb_b, sh_b = shade_painterly_pigments(
        preset=preset,
        base_rgb=model.cloud.rgb_dc[ki_org],
        ven_relief=lf.venation_relief[ki_org],
        ao_contact=lf.ao_contact[ki_org],
        ao_crown=lf.ao_crown[ki_org],
        sun_vis=lf.sun_vis[ki_org],
        ndotl=ndotl_k,
        sky_up=sky_k,
        sss_thin=np.clip((0.35 + 0.65 * u_p) * lf.sun_vis[ki_org], 0.0, 1.0).astype(np.float32),
        stroke_jitter=jitter,
        normals=nrms.astype(np.float32),
    )
    op_b = np.full(len(ki_org), 0.94 if preset != "curtis_botanical_watercolor" else 0.88, dtype=np.float32)

    # Interior-gated bristle strokes (skip outer 12% rim surfels so tiny eyelet holes & swallowtail tips stay razor-sharp!)
    d_ctr = np.hypot(u_p - 0.5, 0.5 * v_p)
    cand_br = np.flatnonzero((d_ctr <= 0.62) & ((np.arange(len(ki_org)) % 4) == 0))
    if len(cand_br) >= 4:
        b_sgn = np.where((np.arange(len(cand_br)) % 2) == 0, 1.0, -1.0)[:, None]
        pts_br = (pts64[cand_br] + (0.22 * p_med) * b_sgn * nrms[cand_br]).astype(np.float32)
        sc_br = np.column_stack([
            (2.25 * raw_max[cand_br]).astype(np.float32),
            (0.60 * raw_max[cand_br]).astype(np.float32),
            np.full(len(cand_br), max(0.14 * p_med, 1.8e-4), dtype=np.float32),
        ])
        hsv_br = _rgb_to_hsv_vec(rgb_b[cand_br])
        alt = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=len(cand_br))
        hsv_br[:, 0] = (hsv_br[:, 0] - 0.016 * alt) % 1.0
        hsv_br[:, 2] = np.clip(hsv_br[:, 2] * (1.0 + 0.12 * alt), 0.08, 0.99)
        col_br = _hsv_to_rgb_vec(hsv_br)
        op_br = np.full(len(cand_br), 0.72 if preset != "plein_air_impasto" else 0.84, dtype=np.float32)

        pts = np.vstack([pts, pts_br])
        sc_base = np.vstack([sc_base, sc_br])
        q_base = np.vstack([q_base, q_base[cand_br]])
        nrms_out = np.vstack([nrms, nrms[cand_br]]).astype(np.float32)
        op_b = np.concatenate([op_b, op_br])
        rgb_b = np.vstack([rgb_b, col_br])
        sh_b = np.concatenate([sh_b, sh_b[cand_br]], axis=0)
    else:
        nrms_out = nrms.astype(np.float32)

    return pts.astype(np.float32), sc_base.astype(np.float32), q_base.astype(np.float32), nrms_out, op_b, rgb_b.astype(np.float32), sh_b.astype(np.float32)


def stylize_grafted_botanical_v02(
    grafted_model: UniversalBotanicalModel,
    preset: str = "oga_ghibli_gouache",
    precision_cutout_oids: set[int] | None = None,
    lf: Botanical3DLightField | None = None,
    seed: int = 20261202,
) -> tuple[UniversalBotanicalModel, dict[str, Any]]:
    """Apply Global Unified Direction 1 (3D AO + Sun-Cone + SSS) & Cutout-Aware Direction 2 (3D Brushstrokes) to a grafted plant!"""
    if preset not in NATURAL_NPR_V02_PRESETS:
        raise ValueError(f"Unsupported preset '{preset}'")

    cutout_set = precision_cutout_oids or set()
    if lf is None:
        lf = compute_3d_botanical_light_field(grafted_model)

    rng = np.random.default_rng(seed)
    rgb_bg, op_bg, sc_bg, shs_bg = _harmonize_support_and_stems_v02(grafted_model, lf, preset)

    bg_idx = np.flatnonzero(grafted_model.kernel_labels < 0)
    means_list = [grafted_model.cloud.means[bg_idx].copy()]
    scales_list = [sc_bg[bg_idx].copy()]
    quats_list = [grafted_model.cloud.quats_wxyz[bg_idx].copy()]
    nrms_list = [lf.normals_smooth[bg_idx].copy()]
    op_list = [op_bg[bg_idx].copy()]
    rgb_list = [rgb_bg[bg_idx].copy()]
    sh_ac_list = [shs_bg[bg_idx, 1:, :].copy()]
    lbl_list = [grafted_model.kernel_labels[bg_idx].copy()]
    stem_own_list = [grafted_model.stem_owner[bg_idx].copy()]

    lam_lengths = [o.length for o in grafted_model.organs if o.organ_kind == "LAMINAR_BLADE" and o.visibility_tier == "OUTER_ENCLOSED"]
    hero_thresh = float(np.percentile(lam_lengths, 62.0)) if lam_lengths else 1e9

    new_organs: list[AdaptiveOrganPatch] = []
    running_offset = len(bg_idx)
    means64 = grafted_model.cloud.means.astype(np.float64)
    n_cutout_styled = 0
    n_blade_styled = 0
    n_dab_styled = 0

    for org in grafted_model.organs:
        ki_org = org.kernel_indices
        if len(ki_org) == 0:
            continue

        tw_ratio = org.thickness / max(org.width, 1e-5)
        if org.organ_id in cutout_set:
            m_o, sc_o, q_o, n_o, op_o, rgb_o, sh_o = _stylize_precision_cutout_blade_brushstrokes(
                org, grafted_model, lf, preset, ki_org, rng
            )
            n_cutout_styled += 1
        elif org.organ_kind == "LAMINAR_BLADE" and tw_ratio <= 0.40 and len(ki_org) >= 16:
            o_tree = cKDTree(means64[ki_org])
            ctr_occ = float(o_tree.query(org.centroid, k=1)[0]) <= 2.4 * grafted_model.p_med
            is_hero = (org.visibility_tier == "OUTER_ENCLOSED") and (org.length >= hero_thresh) and ctr_occ
            m_o, sc_o, q_o, n_o, op_o, rgb_o, sh_o = _synthesize_blade_brushstrokes(
                org, grafted_model, lf, preset, o_tree, ki_org, rng, is_hero_foreground=is_hero
            )
            n_blade_styled += 1
        else:
            m_o, sc_o, q_o, n_o, op_o, rgb_o, sh_o = _regularize_volumetric_cluster_dabs(
                org, grafted_model, lf, preset, ki_org, rng
            )
            n_dab_styled += 1

        cnt_o = len(m_o)
        new_ki = np.arange(running_offset, running_offset + cnt_o, dtype=np.int32)
        running_offset += cnt_o

        means_list.append(m_o)
        scales_list.append(sc_o)
        quats_list.append(q_o)
        nrms_list.append(n_o)
        op_list.append(op_o)
        rgb_list.append(rgb_o)
        sh_ac_list.append(sh_o)
        lbl_list.append(np.full(cnt_o, org.organ_id, dtype=np.int32))
        stem_own_list.append(np.full(cnt_o, -1, dtype=np.int32))
        new_organs.append(replace(org, kernel_indices=new_ki, mean_rgb=rgb_o.mean(axis=0).astype(np.float32)))

    means_all = np.vstack(means_list).astype(np.float32)
    scales_all = np.vstack(scales_list).astype(np.float32)
    quats_all = np.vstack(quats_list).astype(np.float32)
    nrms_all = np.vstack(nrms_list).astype(np.float32)
    op_all = np.concatenate(op_list).astype(np.float32)
    rgb_all = np.vstack(rgb_list).astype(np.float32)
    sh_ac_all = np.concatenate(sh_ac_list, axis=0).astype(np.float32)
    lbl_all = np.concatenate(lbl_list).astype(np.int32)
    stem_own_all = np.concatenate(stem_own_list).astype(np.int32)

    shs_all = np.zeros((len(means_all), 16, 3), dtype=np.float32)
    shs_all[:, 0, :] = ((rgb_all - 0.5) / SH_C0).astype(np.float32)
    shs_all[:, 1:, :] = sh_ac_all

    cov6_all = build_cov6_from_sq(scales_all, quats_all)
    static_head = (lbl_all == LABEL_BASAL_SUPPORT) | (lbl_all == LABEL_STATIC_STAND_OR_TABLE)
    orig_static = (grafted_model.kernel_labels == LABEL_BASAL_SUPPORT) | (grafted_model.kernel_labels == LABEL_STATIC_STAND_OR_TABLE)
    if int(static_head.sum()) == int(orig_static.sum()):
        cov6_all[static_head] = grafted_model.cloud.cov6[orig_static]
        quats_all[static_head] = grafted_model.cloud.quats_wxyz[orig_static]
        scales_all[static_head] = grafted_model.cloud.scales[orig_static]

    out_cloud = SceneGaussianCloud(
        means=means_all,
        scales=scales_all,
        quats_wxyz=quats_all,
        cov6=cov6_all,
        surfel_normals=nrms_all,
        opacities=op_all,
        rgb_dc=rgb_all,
        shs=shs_all,
    )
    out_sup = replace(
        grafted_model.support,
        support_kernel_mask=(lbl_all == LABEL_BASAL_SUPPORT),
        stand_kernel_mask=(lbl_all == LABEL_STATIC_STAND_OR_TABLE),
    )
    out_model = UniversalBotanicalModel(
        scene_name=grafted_model.scene_name,
        p_med=grafted_model.p_med,
        support=out_sup,
        stem_chains=list(grafted_model.stem_chains),
        organs=new_organs,
        cloud=out_cloud,
        kernel_labels=lbl_all,
        stem_owner=stem_own_all,
    )
    stats = {
        "preset": preset,
        "input_grafted_kernels": len(grafted_model.cloud.means),
        "output_styled_kernels": len(means_all),
        "precision_cutout_scions_styled": n_cutout_styled,
        "resampled_blade_scions_styled": n_blade_styled,
        "regularized_dab_scions_styled": n_dab_styled,
    }
    return out_model, stats
