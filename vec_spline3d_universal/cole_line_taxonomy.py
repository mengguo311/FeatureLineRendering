"""Cole et al. (SIGGRAPH 2008) 'Where Do People Draw Lines?' Dual-Axis 3D Line Grading.

Stratifies 3D parametric curves in a completely scene-agnostic manner along both axes
established by Cole et al., ACM TOG (SIGGRAPH 2008):

Axis 1 — Physical Feature Mechanism (Section 4, 'Explaining Human Lines', `COLE_CATEGORIES`):
  1. `EXTERIOR_SILHOUETTE`     (C1: Object-to-background silhouette / open-sheet depth boundary)
  2. `OCCLUDING_CONTOUR`       (C2: Interior foreground-to-foreground depth jump / occluding horizon)
  3. `SHARP_CREASE`            (C3: Sharp 3D surface dihedral corner across planar surfels)
  4. `RIDGE_VALLEY_SUGGESTIVE` (C4: Moderate surface ridge/valley, coaxial groove & suggestive inflection)
  5. `MATERIAL_ALBEDO_EDGE`    (C5: Locally smooth surface with view-stationary reflectance step)
  6. `SHADING_DETAIL_LINE`     (C6: View-dependent shading, cast shadow, specular glint & micro-detail)

Axis 2 — Human-Drawing Consensus Probability `p_draw in [0, 1]` & 5 Stratified Grades
(Section 5, 'Predicting Where People Draw Lines', `COLE_GRADES`):
  Predicts `p_draw` (`rib.cole_salience`) via a multi-cue logistic model over five
  dimensionless training-view predictors:
    - `f_img`:    Multi-view 2D RGB edge hit consensus & gradient strength,
    - `f_geom`:   3D exterior silhouette fraction, relative depth jump & planar dihedral,
    - `f_albedo`: View-stationary cross-edge RGB contrast weighted by contrast persistence and polarity coherence,
    - `f_scale`:  Carrier/curve dimensionless arc-length & topological junction anchoring,
    - `s_prox`:   Lateral proximity suppression near stronger parallel primary contours/creases
                  (Cole et al. Section 4.2 / Fig. 7).
  Stratifies every curve into five actionable human-drawing grades (`G1`..`G5`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from plyfile import PlyData
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .multimodal_data import MultiModalSceneBundle, MultiModalView
from .schema import (
    COLE_CATEGORIES,
    COLE_CATEGORY_COLORS,
    COLE_GRADE_COLORS,
    COLE_GRADES,
    CurveNetwork3D,
    RibbonGeometry,
    resolve_safe_path,
)
from .stage1_epipolar_triangulate import GPUViewFieldEvaluator

ARTIST_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "L1_contour_only": {
        "label_zh": "L1 纯轮廓线 (外轮廓 + 自遮挡轮廓)",
        "short_en": "L1 Contour Only",
        "categories": frozenset({"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"}),
        "min_salience": 0.0,
    },
    "L2_structural_crease": {
        "label_zh": "L2 结构轮廓 (+ 尖锐折痕)",
        "short_en": "L2 +Sharp Creases",
        "categories": frozenset({"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR", "SHARP_CREASE"}),
        "min_salience": 0.0,
    },
    "L3_sculptural_form": {
        "label_zh": "L3 纯几何体块 (+ 脊谷与暗示轮廓)",
        "short_en": "L3 +Ridges & Suggestive",
        "categories": frozenset(
            {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR", "SHARP_CREASE", "RIDGE_VALLEY_SUGGESTIVE"}
        ),
        "min_salience": 0.0,
    },
    "L4_clean_illustration": {
        "label_zh": "L4 干净插画 (+ 材质边界, 去明暗微噪)",
        "short_en": "L4 +Material Albedo",
        "categories": frozenset(
            {
                "EXTERIOR_SILHOUETTE",
                "OCCLUDING_CONTOUR",
                "SHARP_CREASE",
                "RIDGE_VALLEY_SUGGESTIVE",
                "MATERIAL_ALBEDO_EDGE",
            }
        ),
        "min_salience": 0.0,
    },
    "L5_full_detail": {
        "label_zh": "L5 全细节精绘 (+ 明暗高光与微纹理)",
        "short_en": "L5 Full Detail",
        "categories": frozenset(COLE_CATEGORIES),
        "min_salience": 0.0,
    },
    "albedo_graphic": {
        "label_zh": "平面图形风 (轮廓 + 折痕 + 材质贴图, 不含曲面脊谷与明暗)",
        "short_en": "Graphic + Albedo",
        "categories": frozenset(
            {"EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR", "SHARP_CREASE", "MATERIAL_ALBEDO_EDGE"}
        ),
        "min_salience": 0.0,
    },
}

COLE_GRADE_SPECS: dict[str, dict[str, Any]] = {
    "G1_PRIMARY_CONTOUR": {
        "tier": 1,
        "code": "G1",
        "label_zh": "G1 核心轮廓级 (外轮廓 / 强自遮挡 / 极高共识主干)",
        "short_en": "G1 Primary Contours",
        "typical_agreement": "80%-95%",
    },
    "G2_STRUCTURAL_CREASE": {
        "tier": 2,
        "code": "G2",
        "label_zh": "G2 结构折痕级 (三维尖锐二面角折痕 / 建筑与机械骨架)",
        "short_en": "G2 Structural Creases",
        "typical_agreement": "60%-80%",
    },
    "G3_SCULPTURAL_SUGGESTIVE": {
        "tier": 3,
        "code": "G3",
        "label_zh": "G3 曲面体块级 (脊谷线 / 同轴回转槽 / 暗示轮廓)",
        "short_en": "G3 Ridges & Suggestive",
        "typical_agreement": "40%-65%",
    },
    "G4_MATERIAL_ALBEDO": {
        "tier": 4,
        "code": "G4",
        "label_zh": "G4 固有材质级 (视角平稳反照率边界 / 平面窗棂与标识)",
        "short_en": "G4 Material & Albedo",
        "typical_agreement": "35%-65%",
    },
    "G5_SHADING_MICRODETAIL": {
        "tier": 5,
        "code": "G5",
        "label_zh": "G5 光影微纹级 (明暗交界 / 高光投影 / 邻近抑制次级微纹)",
        "short_en": "G5 Shading & Micro-Detail",
        "typical_agreement": "10%-30%",
    },
}

# Prior logits calibrated to Cole et al. (SIGGRAPH 2008) Section 4-5 human agreement baselines
_MECHANISM_PRIOR_LOGIT: dict[str, float] = {
    "EXTERIOR_SILHOUETTE": 1.45,
    "OCCLUDING_CONTOUR": 1.05,
    "SHARP_CREASE": 0.45,
    "RIDGE_VALLEY_SUGGESTIVE": -0.05,
    "MATERIAL_ALBEDO_EDGE": -0.25,
    "SHADING_DETAIL_LINE": -1.15,
}

_MECHANISM_PRIORITY: dict[str, int] = {
    "EXTERIOR_SILHOUETTE": 6,
    "OCCLUDING_CONTOUR": 5,
    "SHARP_CREASE": 4,
    "RIDGE_VALLEY_SUGGESTIVE": 3,
    "MATERIAL_ALBEDO_EDGE": 2,
    "SHADING_DETAIL_LINE": 1,
}


def resolve_artist_filter(
    preset: str | None = None,
    custom_categories: set[str] | frozenset[str] | list[str] | None = None,
    min_salience: float | None = None,
) -> tuple[frozenset[str], float]:
    """Resolve an artist preset name or custom category iterable into `(allowed_categories, min_salience)`."""
    if custom_categories is not None:
        cats = frozenset(str(c) for c in custom_categories if str(c) in COLE_CATEGORY_COLORS)
        return cats, float(0.0 if min_salience is None else min_salience)
    if preset is None or preset == "L5_full_detail":
        return frozenset(COLE_CATEGORIES), float(0.0 if min_salience is None else min_salience)
    if preset not in ARTIST_STYLE_PRESETS:
        raise ValueError(f"Unknown artist preset '{preset}'. Available: {sorted(ARTIST_STYLE_PRESETS)}")
    spec = ARTIST_STYLE_PRESETS[preset]
    eff_min = float(spec["min_salience"] if min_salience is None else min_salience)
    return spec["categories"], eff_min


def resolve_cole_grade_filter(
    max_grade: str = "G5_SHADING_MICRODETAIL",
    *,
    isolated: bool = False,
    min_consensus_prob: float = 0.0,
) -> tuple[frozenset[str], float]:
    """Resolve either an isolated Cole-2008 grade (`G1`..`G5`) or cumulative grades `G1..max_grade`."""
    short_map = {COLE_GRADE_SPECS[g]["code"]: g for g in COLE_GRADES}
    key = short_map.get(max_grade, max_grade)
    if key not in COLE_GRADE_COLORS:
        raise ValueError(f"Unknown Cole grade '{max_grade}'. Available: {list(COLE_GRADES)}")
    if isolated:
        return frozenset({key}), float(min_consensus_prob)
    idx = COLE_GRADES.index(key)
    return frozenset(COLE_GRADES[: idx + 1]), float(min_consensus_prob)


def _assign_cole_human_consensus_grade(cat: str, p_draw: float) -> str:
    """Map `(physical_mechanism, human_consensus_prob)` into stratified Cole-2008 grade `G1..G5`."""
    if p_draw < 0.34 or cat == "SHADING_DETAIL_LINE":
        return "G5_SHADING_MICRODETAIL"
    if cat in ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR"):
        return "G1_PRIMARY_CONTOUR" if p_draw >= 0.54 else "G2_STRUCTURAL_CREASE"
    if cat == "SHARP_CREASE":
        if p_draw >= 0.88:
            return "G1_PRIMARY_CONTOUR"
        if p_draw >= 0.42:
            return "G2_STRUCTURAL_CREASE"
        return "G3_SCULPTURAL_SUGGESTIVE"
    if cat == "RIDGE_VALLEY_SUGGESTIVE":
        return "G3_SCULPTURAL_SUGGESTIVE"
    if cat == "MATERIAL_ALBEDO_EDGE":
        return "G4_MATERIAL_ALBEDO"
    return "G5_SHADING_MICRODETAIL"


def _build_planar_disk_surfel_field(
    ply_path: str | None,
    cam_centers: np.ndarray,
) -> tuple[cKDTree | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Build KDTree of true 2D planar disk surfels (s_mid / s_min >= 1.75), excluding 1D texture needles."""
    if ply_path is None:
        return None, None, None, None
    safe_p = resolve_safe_path(ply_path)
    if not safe_p.is_file():
        return None, None, None, None

    vd = PlyData.read(safe_p)["vertex"].data
    xyz = np.stack([vd["x"], vd["y"], vd["z"]], axis=-1).astype(np.float64)
    sc_raw = np.exp(np.stack([vd["scale_0"], vd["scale_1"], vd["scale_2"]], axis=-1).astype(np.float64))
    raw_op = vd["opacity"].astype(np.float64)
    op = np.where(np.isposinf(raw_op), 1.0, np.where(np.isneginf(raw_op), 0.0, expit(np.clip(raw_op, -40.0, 40.0))))

    s_sorted = np.sort(sc_raw, axis=1)
    disk_ratio = s_sorted[:, 1] / np.maximum(s_sorted[:, 0], 1e-9)
    keep = (op > 0.15) & (disk_ratio >= 1.75)
    if int(keep.sum()) < 32:
        keep = op > 0.15
    if int(keep.sum()) == 0:
        return None, None, None, None

    xyz_d = xyz[keep]
    sc_d = sc_raw[keep]
    area_w = op[keep] * s_sorted[keep, 1] * s_sorted[keep, 2]
    quat = np.stack(
        [vd["rot_0"][keep], vd["rot_1"][keep], vd["rot_2"][keep], vd["rot_3"][keep]], axis=-1
    ).astype(np.float64)
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-12)
    R_m = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    nrm_d = R_m[np.arange(len(xyz_d)), :, np.argmin(sc_d, axis=1)]

    if len(cam_centers) > 0:
        cam_tree = cKDTree(np.asarray(cam_centers, dtype=np.float64))
        _, near_cam = cam_tree.query(xyz_d, k=1)
        ref_cams = np.asarray(cam_centers, dtype=np.float64)[near_cam]
        nrm_d[np.sum(nrm_d * (ref_cams - xyz_d), axis=1) < 0.0] *= -1.0

    return cKDTree(xyz_d), xyz_d, nrm_d, area_w


@torch.no_grad()
def _orient_disk_normals_by_visible_rays(
    xyz_d: np.ndarray,
    nrm_d: np.ndarray,
    evaluator: GPUViewFieldEvaluator,
    p_med: float,
) -> np.ndarray:
    """Orient planar-disk surfel normals strictly toward the training cameras from which each surfel is visible."""
    if len(xyz_d) == 0 or evaluator.num_views == 0:
        return nrm_d
    out_n = nrm_d.copy()
    chunk = 24000
    dev = evaluator.device
    for s in range(0, len(xyz_d), chunk):
        e = min(len(xyz_d), s + chunk)
        X_t = torch.tensor(xyz_d[s:e], dtype=torch.float32, device=dev)
        Xc = torch.einsum("vij,nj->vni", evaluator.R, X_t) + evaluator.t[:, None, :]
        z = Xc[:, :, 2].clamp(min=1e-3)
        u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
        v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]
        in_f = (Xc[:, :, 2] > 0.2) & (u >= 0.0) & (u <= evaluator.w - 1.0) & (v >= 0.0) & (v <= evaluator.h - 1.0)
        gx = 2.0 * (u / (evaluator.w - 1.0)) - 1.0
        gy = 2.0 * (v / (evaluator.h - 1.0)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
        smp_d = F.grid_sample(
            evaluator.maps[:, 4:5, :, :], grid, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        vis = in_f & ((~evaluator.has_depth[:, None]) | (z <= smp_d[:, 0, :] + 5.2 * p_med))
        v_dirs = F.normalize(evaluator.cams[:, None, :] - X_t[None, :, :], dim=-1, eps=1e-8)
        mean_v = (v_dirs * vis.unsqueeze(-1).float()).sum(dim=0).cpu().numpy().astype(np.float64)
        valid_mv = np.linalg.norm(mean_v, axis=1) > 1e-6
        flip = valid_mv & (np.sum(out_n[s:e] * mean_v, axis=1) < 0.0)
        out_n[s:e][flip] *= -1.0
    return out_n


def _detect_dominant_support_planes(
    xyz_d: np.ndarray,
    nrm_d: np.ndarray,
    area_w: np.ndarray,
    p_med: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Detect up to 2 macroscopic support planes (table / floor / roof) that carry elevated 3D object matter."""
    n_pts = len(xyz_d)
    if n_pts < 120:
        return []
    rng = np.random.default_rng(2008)
    tot_w = float(area_w.sum())
    if tot_w <= 0:
        return []
    # Sample area (not PLY record order) for inexpensive hypothesis scoring.
    # The final inlier and elevated fractions use the entire surfel field.
    if n_pts > 12000:
        ix = rng.choice(n_pts, size=12000, p=area_w / tot_w)
        w_sub = np.ones(len(ix))
    else:
        ix = np.arange(n_pts)
        w_sub = area_w
    pts_sub, nrm_sub = xyz_d[ix], nrm_d[ix]
    sample_mass = w_sub.sum()
    cos_22 = math.cos(math.radians(22.0))
    planes = []
    available = area_w > 0
    for _ in range(2):
        candidates = np.flatnonzero(available[ix] & (w_sub > 0))
        if len(candidates) < 3:
            break
        prob = w_sub[candidates]
        picks = rng.choice(candidates, min(384, len(candidates)), replace=False, p=prob / prob.sum())
        best_mass = 0.0
        best = None
        for pid in picks:
            normal = nrm_sub[pid]
            origin = pts_sub[pid]
            heights = (pts_sub - origin) @ normal
            inliers = available[ix] & (np.abs(heights) <= 4.5 * p_med) & (np.abs(nrm_sub @ normal) >= cos_22)
            mass = w_sub[inliers].sum()
            if mass <= best_mass:
                continue
            above = w_sub[heights > 6.5 * p_med].sum()
            below = w_sub[heights < -6.5 * p_med].sum()
            if max(above, below) >= 0.10 * sample_mass:
                best = (origin, normal)
                best_mass = mass
        if best is None:
            break
        origin, normal = best
        # Re-estimate both normal and slab membership as a noisy seed settles.
        spans_plane = False
        for _refine in range(3):
            heights = (xyz_d - origin) @ normal
            inliers = available & (np.abs(heights) <= 4.5 * p_med) & (np.abs(nrm_d @ normal) >= cos_22)
            if inliers.sum() < 3:
                break
            weights = area_w[inliers]
            origin = np.average(xyz_d[inliers], axis=0, weights=weights)
            centered = xyz_d[inliers] - origin
            variances, axes = np.linalg.eigh(centered.T @ (weights[:, None] * centered))
            spans_plane = variances[1] > 1e-10 * max(variances[-1], 0.0)
            if not spans_plane:
                break
            normal = axes[:, 0]
        heights = (xyz_d - origin) @ normal
        inliers = available & (np.abs(heights) <= 4.5 * p_med) & (np.abs(nrm_d @ normal) >= cos_22)
        if inliers.sum() < 3 or area_w[inliers].sum() < 0.065 * tot_w:
            break
        above = area_w[heights > 6.5 * p_med].sum()
        below = area_w[heights < -6.5 * p_med].sum()
        if spans_plane and above != below and max(above, below) >= 0.10 * tot_w:
            planes.append((origin, normal if above >= below else -normal))
        available[inliers] = False
    return planes


def _find_object_support_planes(
    xyz: np.ndarray, normals: np.ndarray, area: np.ndarray, curve_samples: np.ndarray,
    views: list[MultiModalView], p_med: float,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fit within the asset bounds, then its basal region on cropped desktop views."""
    pad = 28.0 * p_med
    lo, hi = curve_samples.min(axis=0) - pad, curve_samples.max(axis=0) + pad
    local = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    planes = _detect_dominant_support_planes(xyz[local], normals[local], area[local], p_med)
    if planes or len(views) < 3:
        return planes

    # Level cameras with different azimuths share a vertical direction
    # perpendicular to their image-right axes. Use it only to locate the
    # object's base. Surfel evidence determines both plane tilt and sign.
    axes = np.stack([v.w2c[0, :3] for v in views])
    _, singular, directions = np.linalg.svd(axes, full_matrices=False)
    if singular[1] <= 1e-6 or singular[-1] > 0.35 * singular[1]:
        return []
    up = directions[-1]
    if np.mean([v.w2c[1, :3] @ up for v in views]) > 0:
        up = -up
    lo, hi = np.percentile(curve_samples, [2, 98], axis=0)
    low_h, high_h = np.percentile(curve_samples @ up, [2, 25])
    height = xyz @ up
    basal = (height >= low_h - pad) & (height <= high_h + 7.0 * p_med)
    basal &= np.all((xyz >= lo - pad) & (xyz <= hi + pad), axis=1)
    return _detect_dominant_support_planes(xyz[basal], normals[basal], area[basal], p_med)


def _validate_training_only_views(
    bundle: MultiModalSceneBundle | list[MultiModalView], ev: GPUViewFieldEvaluator | None = None
) -> None:
    train_views = getattr(bundle, "train_views", bundle)
    training_names = {vw.view_name for vw in train_views if vw.split == "train"}
    checked = [*train_views, *ev.views] if ev is not None else train_views
    for vw in checked:
        if vw.split != "train" or vw.view_name not in training_names:
            raise ValueError(
                f"Cole-2008 line grading forbids held-out test views during classification: '{vw.view_name}'."
            )


def _compute_lateral_proximity_suppression(
    net: CurveNetwork3D,
    cids: list[int],
    pts_by_curve: list[np.ndarray],
    tng_by_curve: list[np.ndarray],
    cats: list[str],
    raw_strength: np.ndarray,
    carrier_ids: list[int],
    len_p_arr: np.ndarray,
    p_med: float,
) -> np.ndarray:
    """Cole et al. (SIGGRAPH 2008) Section 4.2 / Fig. 7 lateral proximity suppression.

    Secondary features running nearly parallel (`angle < 22 deg`) within `(0.28 p_med, 4.8 p_med)`
    of a strictly higher-strength primary contour or sharp structural crease are partially
    suppressed because human artists absorb parallel double-contours into the dominant stroke.
    """
    n_c = len(cids)
    suppression = np.zeros(n_c, dtype=np.float64)
    if n_c <= 1:
        return suppression

    anchor_pts: list[np.ndarray] = []
    anchor_tng: list[np.ndarray] = []
    anchor_cidx: list[int] = []
    for idx, cid in enumerate(cids):
        if _MECHANISM_PRIORITY[cats[idx]] >= 4 and raw_strength[idx] >= 0.50:
            n_dense = max(7, min(180, int(math.ceil(float(len_p_arr[idx]) / 1.4)) + 1))
            _, pts_i, tng_i, _, _ = net.curves[cid].evaluate_darboux_frame(num_samples=n_dense)
            anchor_pts.append(pts_i)
            anchor_tng.append(tng_i)
            anchor_cidx.extend([idx] * len(pts_i))

    if not anchor_pts:
        return suppression

    a_pts = np.concatenate(anchor_pts, axis=0)
    a_tng = np.concatenate(anchor_tng, axis=0)
    a_owner = np.asarray(anchor_cidx, dtype=np.int32)
    tree = cKDTree(a_pts)

    r_max = 4.8 * p_med
    r_min = 0.28 * p_med
    cos_22 = math.cos(math.radians(22.0))

    for idx in range(n_c):
        if cats[idx] == "EXTERIOR_SILHOUETTE":
            continue
        pts_i = pts_by_curve[idx]
        tng_i = tng_by_curve[idx]
        car_i = carrier_ids[idx]
        str_i = float(raw_strength[idx])
        pri_i = _MECHANISM_PRIORITY[cats[idx]]

        dists, nn_ids = tree.query(pts_i, k=min(6, len(a_pts)), distance_upper_bound=r_max)
        if dists.ndim == 1:
            dists = dists[:, None]
            nn_ids = nn_ids[:, None]

        station_pen = np.zeros(len(pts_i), dtype=np.float64)
        for s_k in range(len(pts_i)):
            best_p = 0.0
            for m_k in range(dists.shape[1]):
                d_val = float(dists[s_k, m_k])
                a_id = int(nn_ids[s_k, m_k])
                if not math.isfinite(d_val) or a_id >= len(a_pts) or d_val < r_min:
                    continue
                ow = int(a_owner[a_id])
                if ow == idx:
                    continue
                if car_i >= 0 and carrier_ids[ow] == car_i:
                    continue
                # Only suppress when the neighbor is a genuinely stronger primary feature
                if _MECHANISM_PRIORITY[cats[ow]] < pri_i:
                    continue
                if _MECHANISM_PRIORITY[cats[ow]] == pri_i and raw_strength[ow] <= str_i + 0.08:
                    continue
                if abs(float(np.dot(tng_i[s_k], a_tng[a_id]))) < cos_22:
                    continue
                w_d = max(0.0, 1.0 - d_val / r_max)
                if w_d > best_p:
                    best_p = w_d
            station_pen[s_k] = best_p
        suppression[idx] = float(np.mean(station_pen))
    return suppression


def summarize_cole_grades(net: CurveNetwork3D) -> dict[str, Any]:
    """Report current counts after consolidation has removed or regraded curves."""
    categories = dict.fromkeys(COLE_CATEGORIES, 0)
    grades = dict.fromkeys(COLE_GRADES, 0)
    cross_tab = {grade: categories.copy() for grade in grades}
    for curve in net.curves.values():
        category = curve.ribbon.cole_category if curve.ribbon else "SHARP_CREASE"
        grade = curve.ribbon.cole_grade if curve.ribbon else "G2_STRUCTURAL_CREASE"
        categories[category] += 1
        grades[grade] += 1
        cross_tab[grade][category] += 1
    total = len(net.curves)
    return {
        "total_curves": total,
        "category_counts": categories,
        "grade_counts": grades,
        "cross_tab_grade_by_category": cross_tab,
        "category_percentages": {k: round(100*v/max(1, total), 2) for k, v in categories.items()},
        "grade_percentages": {k: round(100*v/max(1, total), 2) for k, v in grades.items()},
    }


def _srgb_to_lab_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Convert channel-last sRGB samples to CIE L*a*b* under the D65 illuminant."""
    rgb = rgb.clamp(0, 1)
    linear = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).pow(2.4))
    matrix = rgb.new_tensor([[0.4124564, 0.3575761, 0.1804375],
                             [0.2126729, 0.7151522, 0.0721750],
                             [0.0193339, 0.1191920, 0.9503041]])
    xyz = (linear @ matrix.T) / rgb.new_tensor([0.95047, 1.0, 1.08883])
    delta = 6 / 29
    f = torch.where(xyz > delta**3, xyz.pow(1/3), xyz / (3 * delta**2) + 4/29)
    x, y, z = f.unbind(-1)
    return torch.stack((116*y - 16, 500*(x-y), 200*(y-z)), dim=-1)


def _photometric_samples(rgb_maps, gp, gm, visible):
    def sample(grid):
        return F.grid_sample(rgb_maps, grid, mode="bilinear", padding_mode="border",
                             align_corners=True).squeeze(-1).transpose(1, 2)

    plus, minus = sample(gp), sample(gm)
    lab = _srgb_to_lab_torch(plus) - _srgb_to_lab_torch(minus)
    delta = (plus - minus).masked_fill(~visible[..., None], 0)
    magnitude = delta.norm(dim=-1)
    channels = torch.stack((lab[..., 1:].norm(dim=-1)/100, lab[..., 0].abs()/100, magnitude), -1)
    medians = torch.nanquantile(channels.masked_fill(~visible[..., None], torch.nan), .5, dim=0)
    cd50 = medians[:, 2]
    p90 = torch.nanquantile(magnitude.masked_fill(~visible, torch.nan), .9, dim=0)
    persist = (cd50 / p90.clamp_min(.065)).clamp_max(1)
    count = visible.sum(0)
    coherence = delta.sum(0).norm(dim=-1) / torch.maximum(magnitude.sum(0), count * 1e-4)
    # A lone flash has perfectly aligned polarity but no repeated observation.
    isolated = ((magnitude >= .070) & visible).sum(0) == 1
    coherence = torch.where(isolated & (cd50 < 1e-4), 0., coherence)
    stationarity = (.55*persist + .45*coherence).clamp(0, 1)
    result = torch.column_stack((medians, stationarity, p90))
    return result.masked_fill((count < 2)[:, None], torch.nan).cpu().numpy()


@torch.no_grad()
def classify_cole_line_categories(
    net: CurveNetwork3D,
    bundle: MultiModalSceneBundle,
    evaluator: GPUViewFieldEvaluator,
    device: torch.device,
    *,
    detail_evaluator: GPUViewFieldEvaluator | None = None,
) -> dict[str, Any]:
    """Grade every curve in `net` by Cole et al. (SIGGRAPH 2008) 6 mechanisms, `p_draw`, and 5 grades."""
    _validate_training_only_views(bundle, evaluator)
    if detail_evaluator is not None:
        _validate_training_only_views(bundle, detail_evaluator)

    if not net.curves:
        return {
            "total_curves": 0,
            "micro_bump_demoted_from_g3": 0,
            "specular_demoted_to_g5": 0,
            "achromatic_speckle_demoted_to_g5": 0,
            "category_counts": {k: 0 for k in COLE_CATEGORIES},
            "category_percentages": {k: 0.0 for k in COLE_CATEGORIES},
            "grade_counts": {g: 0 for g in COLE_GRADES},
            "grade_percentages": {g: 0.0 for g in COLE_GRADES},
        }

    net.rebuild_node_incidence()
    p_med = max(float(bundle.median_pixel_scale), 1e-6)
    cids = sorted(net.curves.keys())
    n_curves = len(cids)
    S = 7

    # Carrier total arc-length table for topological macro-scale predictor
    carrier_len_p: dict[int, float] = {}
    for car_id, car in net.carriers.items():
        carrier_len_p[car_id] = sum(
            net.curves[m_cid].arc_length() / p_med for m_cid in car.member_curve_ids if m_cid in net.curves
        )

    pts_l: list[np.ndarray] = []
    tng_l: list[np.ndarray] = []
    curve_normals: list[np.ndarray] = []
    darboux_b_l: list[np.ndarray] = []
    len_p_arr = np.zeros(n_curves, dtype=np.float64)
    eff_len_p_arr = np.zeros(n_curves, dtype=np.float64)
    topo_anchor_arr = np.zeros(n_curves, dtype=np.float64)
    carrier_ids: list[int] = []

    for idx, cid in enumerate(cids):
        c = net.curves[cid]
        if c.ribbon is None:
            m_c = len(c.control_points)
            c.ribbon = RibbonGeometry(
                edge_class="SURFACE_STRIPE",
                control_normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (m_c, 1)),
            )
        _, pts, T_u, B_u, N_u = c.evaluate_darboux_frame(num_samples=S)
        curve_normals.append(N_u)
        pts_l.append(pts)
        tng_l.append(T_u)
        darboux_b_l.append(B_u)
        lp_c = c.arc_length() / p_med
        len_p_arr[idx] = lp_c
        eff_len_p_arr[idx] = max(lp_c, carrier_len_p.get(c.carrier_id, lp_c))
        carrier_ids.append(int(c.carrier_id))

        d0 = net.nodes[c.start_node_id].degree if c.start_node_id in net.nodes else 1
        d1 = net.nodes[c.end_node_id].degree if c.end_node_id in net.nodes else 1
        is_anchored = (d0 >= 2) or (d1 >= 2) or c.role.startswith("CANONICAL_")
        topo_anchor_arr[idx] = 0.20 if is_anchored else 0.0

    pts_cat = np.concatenate(pts_l, axis=0)
    tng_cat = np.concatenate(tng_l, axis=0)
    b_cat = np.concatenate(darboux_b_l, axis=0)

    # 1) Planar-disk 3D surface dihedral & 3D open-sheet boundary check
    cam_centers = (
        np.stack([vw.cam_center for vw in bundle.train_views], axis=0)
        if bundle.train_views
        else np.zeros((0, 3), dtype=np.float64)
    )
    ply_str = str(bundle.surface_ply_path) if bundle.surface_ply_path is not None else None
    tree, xyz_d, nrm_d, area_w = _build_planar_disk_surfel_field(ply_str, cam_centers)
    face_pos_out: list[tuple[float, float, float] | None] = [None] * n_curves
    face_neg_out: list[tuple[float, float, float] | None] = [None] * n_curves
    support_contact_arr = np.zeros(n_curves, dtype=bool)

    void_fracs_tr = [float(np.mean(np.asarray(vw.alpha, dtype=np.float32) < 0.45)) for vw in bundle.train_views]
    pos_vf = [vf for vf in void_fracs_tr if vf >= 0.012]
    is_isolated_void_scene = (float(np.median(pos_vf)) if pos_vf else 0.0) >= 0.45

    excluded_roles = ("CANONICAL_WINDOW_MUNTIN", "CANONICAL_RECTANGLE_EDGE", "CANONICAL_COAXIAL_ARC")
    eligible_contact = (len_p_arr >= 6.0) & np.array([net.curves[cid].role not in excluded_roles for cid in cids])
    if tree is not None and xyz_d is not None and nrm_d is not None and area_w is not None:
        nrm_d = _orient_disk_normals_by_visible_rays(xyz_d, nrm_d, evaluator, p_med)
        support_planes = []
        if not is_isolated_void_scene:
            support_planes = _find_object_support_planes(
                xyz_d, nrm_d, area_w, pts_cat, bundle.train_views, p_med
            )

        d_c, idx_c = tree.query(pts_cat, k=8, distance_upper_bound=6.0 * p_med, workers=-1)
        ok_c = np.isfinite(d_c) & (idx_c < len(xyz_d))
        safe_c = np.where(ok_c, idx_c, 0)
        w_c = np.where(ok_c, area_w[safe_c], 0.0)[..., None]
        n_base = (w_c * nrm_d[safe_c]).sum(axis=1)
        n_len = np.linalg.norm(n_base, axis=1, keepdims=True)
        valid_b = n_len[:, 0] > 1e-9
        b_disk = np.cross(n_base / np.maximum(n_len, 1e-9), tng_cat)
        b_dlen = np.linalg.norm(b_disk, axis=1, keepdims=True)
        B_use = np.where((valid_b & (b_dlen[:, 0] > 1e-6))[:, None], b_disk / np.maximum(b_dlen, 1e-9), b_cat)

        def lateral_faces(offset, neighbors, radius, percentile: float = 75.0):
            sides = []
            for sign in (1, -1):
                dist, indices = tree.query(
                    pts_cat + sign * offset * p_med * B_use, k=neighbors,
                    distance_upper_bound=radius * p_med, workers=-1,
                )
                ok = np.isfinite(dist)
                safe = np.where(ok, indices, 0)
                weights = np.where(ok, area_w[safe], 0.0)
                normal = (weights[..., None] * nrm_d[safe]).sum(axis=1)
                length = np.linalg.norm(normal, axis=1)
                sides.append((ok, normal / np.maximum(length[:, None], 1e-12), length > 1e-12))
            (okp, np_u, pos), (okm, nm_u, neg) = sides
            both = pos & neg
            cosine = np.clip(np.abs(np.sum(np_u * nm_u, axis=1)), 0., 1.)
            angles = np.where(both, np.degrees(np.arccos(cosine)), 0.).reshape(n_curves, S)
            return np.percentile(angles, percentile, axis=1), okp, okm, np_u, nm_u, both

        planar_dih_arr, okp, okm, np_u, nm_u, both_s = lateral_faces(3.2, 6, 4.5, 75.0)
        macro_dih_arr = lateral_faces(7.8, 10, 9.5, 50.0)[0]
        one_side_3d = ((okp.sum(axis=1) >= 2) & (okm.sum(axis=1) == 0)) | (
            (okm.sum(axis=1) >= 2) & (okp.sum(axis=1) == 0)
        )
        open_boundary_3d_frac = one_side_3d.reshape(n_curves, S).mean(axis=1)

        both_mat = both_s.reshape(n_curves, S)
        np_mat = np_u.reshape(n_curves, S, 3)
        nm_mat = nm_u.reshape(n_curves, S, 3)

        for idx_c_f, cid_f in enumerate(cids):
            ok_f = both_mat[idx_c_f]
            if int(ok_f.sum()) >= 2:
                fp = np.median(np_mat[idx_c_f, ok_f], axis=0)
                fn = np.median(nm_mat[idx_c_f, ok_f], axis=0)
                lfp, lfn = float(np.linalg.norm(fp)), float(np.linalg.norm(fn))
                if lfp > 1e-8 and lfn > 1e-8:
                    fp_u = fp / lfp
                    fn_u = fn / lfn
                    face_pos_out[idx_c_f] = (float(fp_u[0]), float(fp_u[1]), float(fp_u[2]))
                    face_neg_out[idx_c_f] = (float(fn_u[0]), float(fn_u[1]), float(fn_u[2]))

        cos_28 = math.cos(math.radians(28))
        cos_38 = math.cos(math.radians(38))
        for origin, normal in support_planes:
            elevated = xyz_d[(xyz_d - origin) @ normal > 6.5 * p_med]
            if not len(elevated):
                continue
            elevated_tree = cKDTree(elevated)
            probes = pts_cat + 7.5 * p_med * normal

            def elevated_fraction(points: np.ndarray, radius_p: float) -> np.ndarray:
                dist = elevated_tree.query(points, k=1, distance_upper_bound=radius_p * p_med)[0]
                return np.isfinite(dist).reshape(n_curves, S).mean(axis=1)

            heights = np.median(((pts_cat - origin) @ normal).reshape(n_curves, S), axis=1)
            at_base = (heights >= -4.5 * p_med) & (heights <= 5.5 * p_med) & eligible_contact
            at_base &= elevated_fraction(probes, 9.0) >= 0.35
            plus = elevated_fraction(probes + 6.0 * p_med * B_use, 4.5)
            minus = elevated_fraction(probes - 6.0 * p_med * B_use, 4.5)
            for idx in np.flatnonzero(at_base):
                fp, fn = face_pos_out[idx], face_neg_out[idx]
                if fp is not None and fn is not None:
                    a, b = abs(np.dot(fp, normal)), abs(np.dot(fn, normal))
                    support_contact_arr[idx] |= max(a, b) >= cos_28 and min(a, b) <= cos_38
                turns = np.median(np.abs(curve_normals[idx] @ normal)) <= cos_28
                at_rim = min(plus[idx], minus[idx]) == 0 and max(plus[idx], minus[idx]) >= 0.35
                support_contact_arr[idx] |= turns and at_rim and (planar_dih_arr[idx] >= 18.0)

    else:
        planar_dih_arr = np.array(
            [
                max(float(net.curves[cid].ribbon.planar_dihedral_deg), float(net.curves[cid].ribbon.dihedral_deg))
                if net.curves[cid].ribbon is not None
                else 0.0
                for cid in cids
            ],
            dtype=np.float64,
        )
        macro_dih_arr = planar_dih_arr.copy()
        open_boundary_3d_frac = np.zeros(n_curves, dtype=np.float64)
        for idx_c_f, cid_f in enumerate(cids):
            rib_f = net.curves[cid_f].ribbon
            if rib_f is not None:
                face_pos_out[idx_c_f] = rib_f.face_normal_pos
                face_neg_out[idx_c_f] = rib_f.face_normal_neg
                support_contact_arr[idx_c_f] = (
                    rib_f.is_support_contact and not is_isolated_void_scene and eligible_contact[idx_c_f]
                )

    # 2) Multi-view RaDe-GS silhouette / occlusion depth jump, and cached training edge consensus
    edge_ev = evaluator
    if detail_evaluator is not None and (
        [v.view_name for v in detail_evaluator.views] == [v.view_name for v in evaluator.views]
    ):
        edge_ev = detail_evaluator

    by_name = {vw.view_name: vw for vw in bundle.train_views}
    train_order = [by_name[vw.view_name] for vw in evaluator.views]
    has_mask_t = torch.tensor([bool(np.mean(vw.alpha < .45) >= .012) for vw in train_order], device=device)
    has_rgb_t = torch.tensor([vw.rgb is not None for vw in train_order], device=device)
    rgb_maps = None
    # Older geometry-only bundles carry fully saturated white placeholder rasters.
    # Keep flat observations in mixed banks: they establish that a flash is intermittent.
    if bool(has_rgb_t.any()) and any(vw.rgb is not None and np.min(vw.rgb) < 1. for vw in train_order):
        images = [vw.rgb if vw.rgb is not None else np.zeros((vw.height, vw.width, 3), np.float32)
                  for vw in train_order]
        rgb_maps = torch.as_tensor(np.stack(images), dtype=torch.float32, device=device).permute(0, 3, 1, 2)
    n_tot = len(pts_cat)
    photometry = np.full((n_tot, 5), np.nan, dtype=np.float32)
    ext_frac_all = np.zeros(n_tot, dtype=np.float32)
    bevel_cliff_frac_all = np.zeros(n_tot, dtype=np.float32)
    dz_p75_all = np.zeros(n_tot, dtype=np.float32)
    vis_cnt_all = np.zeros(n_tot, dtype=np.int32)
    edge_hit_frac_all = np.zeros(n_tot, dtype=np.float32)
    edge_str_med_all = np.zeros(n_tot, dtype=np.float32)

    chunk = 14000
    for s in range(0, n_tot, chunk):
        e = min(n_tot, s + chunk)
        X_t = torch.tensor(pts_cat[s:e], dtype=torch.float32, device=device)
        T_t = torch.tensor(tng_cat[s:e], dtype=torch.float32, device=device)
        Xc = torch.einsum("vij,nj->vni", evaluator.R, X_t) + evaluator.t[:, None, :]
        z = Xc[:, :, 2].clamp(min=1e-3)
        u = evaluator.fx[:, None] * (Xc[:, :, 0] / z) + evaluator.cx[:, None]
        v = evaluator.fy[:, None] * (Xc[:, :, 1] / z) + evaluator.cy[:, None]

        Tc = torch.einsum("vij,nj->vni", evaluator.R, T_t)
        du = evaluator.fx[:, None] * (Tc[:, :, 0] / z - Xc[:, :, 0] * Tc[:, :, 2] / (z * z))
        dv = evaluator.fy[:, None] * (Tc[:, :, 1] / z - Xc[:, :, 1] * Tc[:, :, 2] / (z * z))
        t2d = F.normalize(torch.stack([du, dv], dim=-1), dim=-1, eps=1e-6)
        nu, nv = -t2d[:, :, 1], t2d[:, :, 0]

        def to_grid(uu: torch.Tensor, vv: torch.Tensor) -> torch.Tensor:
            gx = 2.0 * (uu / (evaluator.w - 1.0)) - 1.0
            gy = 2.0 * (vv / (evaluator.h - 1.0)) - 1.0
            return torch.stack([gx, gy], dim=-1).unsqueeze(2)

        g0 = to_grid(u, v)
        gp = to_grid(u + 2.0 * nu, v + 2.0 * nv)
        gm = to_grid(u - 2.0 * nu, v - 2.0 * nv)
        gp_wide = to_grid(u + 4.8 * nu, v + 4.8 * nv)
        gm_wide = to_grid(u - 4.8 * nu, v - 4.8 * nv)
        gp_near = to_grid(u + 1.25 * nu, v + 1.25 * nv)
        gm_near = to_grid(u - 1.25 * nu, v - 1.25 * nv)

        s0 = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], g0, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sp = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], gp, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sm = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], gm, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sp_w = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], gp_wide, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)
        sm_w = F.grid_sample(
            evaluator.maps[:, [0, 4], :, :], gm_wide, mode="nearest", padding_mode="border", align_corners=True
        ).squeeze(-1)

        in_f = (Xc[:, :, 2] > 0.2) & (u >= 3.0) & (u <= evaluator.w - 4.0) & (v >= 3.0) & (v <= evaluator.h - 4.0)
        vis = in_f & ((~evaluator.has_depth[:, None]) | (s0[:, 0, :] < 0.95) | (z <= s0[:, 1, :] + 5.5 * p_med))
        vis_cnt_all[s:e] = vis.sum(dim=0).cpu().numpy()
        vis_denom = vis.float().sum(dim=0).clamp(min=1.0)

        one_side_alpha_narrow = (torch.maximum(sp[:, 0, :], sm[:, 0, :]) > 0.62) & (
            torch.minimum(sp[:, 0, :], sm[:, 0, :]) < 0.25
        )
        one_side_alpha_bevel = (
            (s0[:, 0, :] > 0.60)
            & (torch.maximum(sp_w[:, 0, :], sm_w[:, 0, :]) > 0.72)
            & (torch.minimum(sp_w[:, 0, :], sm_w[:, 0, :]) < 0.20)
        )
        one_side_alpha = one_side_alpha_narrow | one_side_alpha_bevel
        if rgb_maps is not None:
            photometry[s:e] = _photometric_samples(rgb_maps, gp, gm, vis & has_rgb_t[:, None] & ~one_side_alpha)
        both_fg = (
            vis
            & evaluator.has_depth[:, None]
            & (sp[:, 0, :] > 0.78)
            & (sm[:, 0, :] > 0.78)
            & (sp[:, 1, :] > 0.2)
            & (sm[:, 1, :] > 0.2)
        )
        rel_dz = torch.where(both_fg, torch.abs(sp[:, 1, :] - sm[:, 1, :]) / z, torch.zeros_like(z))

        vis_mask = vis & has_mask_t[:, None]
        alpha_frac = torch.where(
            vis_mask.any(dim=0),
            (vis_mask & one_side_alpha).float().sum(dim=0) / vis_mask.float().sum(dim=0).clamp(min=1.0),
            torch.zeros_like(vis_denom),
        )
        cliff_ext_frac = (vis & (rel_dz > 0.065)).float().sum(dim=0) / vis_denom
        ext_frac_all[s:e] = torch.maximum(alpha_frac, cliff_ext_frac).cpu().numpy()

        # Directional wide-stride (+/-4.8px) foreground-over-background bevel cliff (never borrows closer occluders!)
        both_fg_w = (
            vis
            & evaluator.has_depth[:, None]
            & (s0[:, 0, :] > 0.75)
            & (z <= s0[:, 1, :] + 4.2 * p_med)
            & (sp_w[:, 0, :] > 0.75)
            & (sm_w[:, 0, :] > 0.75)
            & (sp_w[:, 1, :] > 0.2)
            & (sm_w[:, 1, :] > 0.2)
        )
        z_near_w = torch.minimum(sp_w[:, 1, :], sm_w[:, 1, :])
        z_far_w = torch.maximum(sp_w[:, 1, :], sm_w[:, 1, :])
        is_fg_bevel_cliff = both_fg_w & (z_near_w <= z + 3.8 * p_med) & ((z_far_w - z) / z >= 0.025)
        bevel_cliff_frac_all[s:e] = (is_fg_bevel_cliff.float().sum(dim=0) / vis_denom).cpu().numpy()

        # Sample 2D RGB edge distance (ch 2) and edge gradient strength (ch 3) across visible training views
        ed0 = F.grid_sample(
            edge_ev.maps[:, [2, 3], :, :], g0, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1)
        edp = F.grid_sample(
            edge_ev.maps[:, [2, 3], :, :], gp_near, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1)
        edm = F.grid_sample(
            edge_ev.maps[:, [2, 3], :, :], gm_near, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(-1)
        best_dt = torch.minimum(ed0[:, 0, :], torch.minimum(edp[:, 0, :], edm[:, 0, :]))
        best_estr = torch.maximum(ed0[:, 1, :], torch.maximum(edp[:, 1, :], edm[:, 1, :]))
        edge_hit = vis & (best_dt <= 2.25)
        edge_hit_frac_all[s:e] = (edge_hit.float().sum(dim=0) / vis_denom).cpu().numpy()

        bfg_np = both_fg.cpu().numpy()
        rdz_np = rel_dz.cpu().numpy()
        vis_np = vis.cpu().numpy()
        estr_np = best_estr.cpu().numpy()

        for bi in range(e - s):
            dv_b = rdz_np[bfg_np[:, bi], bi]
            if len(dv_b) >= 2:
                dz_p75_all[s + bi] = float(np.percentile(dv_b, 75.0))
            es_b = estr_np[vis_np[:, bi], bi]
            if len(es_b) >= 1:
                edge_str_med_all[s + bi] = float(np.percentile(es_b, 65.0))

    # 3) Pass 1: Physical Feature Mechanism Classification (Cole et al. Section 4) & Raw Feature Strength
    cats_out: list[str] = []
    f_img_arr = np.zeros(n_curves, dtype=np.float64)
    f_geom_arr = np.zeros(n_curves, dtype=np.float64)
    f_albedo_arr = np.zeros(n_curves, dtype=np.float64)
    f_scale_arr = np.zeros(n_curves, dtype=np.float64)
    specular_demoted_to_g5 = 0
    achromatic_speckle_demoted_to_g5 = 0
    micro_bump_demoted_from_g3 = 0
    raw_strength = np.zeros(n_curves, dtype=np.float64)
    stat_r_curve = np.ones(n_curves, dtype=np.float64)
    cd50_curve = np.zeros(n_curves, dtype=np.float64)
    dz75_curve = np.zeros(n_curves, dtype=np.float64)

    for idx, cid in enumerate(cids):
        c = net.curves[cid]
        rib = c.ribbon
        assert rib is not None
        sl = slice(idx * S, (idx + 1) * S)

        ef = float(np.median(ext_frac_all[sl]))
        bevel_cf = float(np.percentile(bevel_cliff_frac_all[sl], 65.0))
        dz75 = max(float(np.median(dz_p75_all[sl])), float(rib.depth_jump_rel) if ply_str is None else 0.0)
        is_non_window = c.role not in excluded_roles
        if is_non_window and bevel_cf >= 0.24:
            dz75 = max(dz75, 0.026)
        cd50 = float(rib.albedo_contrast)
        stat_r = float(np.clip(rib.photometric_stationarity, 0.0, 1.0))
        measured = photometry[sl]
        measured = measured[np.isfinite(measured[:, 2])]
        has_rgb_lab = bool(len(measured))
        if has_rgb_lab:
            chroma_c, luma_c, cd50, stat_r, p90 = np.median(measured, axis=0)
        else:
            chroma_c = luma_c = p90 = cd50
        rib.chroma_contrast = round(float(chroma_c), 4)
        rib.luma_contrast = round(float(luma_c), 4)
        rib.detail_subrole = ""
        dih = float(planar_dih_arr[idx])
        ob3d = float(open_boundary_3d_frac[idx])
        is_sup_c = bool(support_contact_arr[idx])
        len_p = float(len_p_arr[idx])
        eff_lp = float(eff_len_p_arr[idx])
        ehit = float(np.median(edge_hit_frac_all[sl]))
        estr = float(np.median(edge_str_med_all[sl]))

        if ef >= 0.26 or (ob3d >= 0.58 and (dz75 >= 0.010 or len_p >= 8.0)):
            cat = "EXTERIOR_SILHOUETTE"
        elif dz75 >= 0.016 or (is_sup_c and len_p >= 8.0):
            cat = "OCCLUDING_CONTOUR"
            if is_sup_c:
                dz75 = max(dz75, 0.028)
        elif c.role == "CANONICAL_COAXIAL_ARC" and dih < 34.0:
            cat = "RIDGE_VALLEY_SUGGESTIVE"
        elif c.role == "CANONICAL_WINDOW_MUNTIN" and dih < 28.0:
            cat = "MATERIAL_ALBEDO_EDGE"
        elif dih >= 34.0:
            cat = "SHARP_CREASE"
        elif rib.view_mode == "HORIZON_CONTOUR" or (dih >= 15.0 and (
            c.role.startswith("CANONICAL_") or macro_dih_arr[idx] >= 12.5
            or (len_p >= 14.0 and macro_dih_arr[idx] >= 9.0)
        )):
            cat = "RIDGE_VALLEY_SUGGESTIVE"
        else:
            micro_bump_demoted_from_g3 += int(dih >= 15.0)
            cat = "SHADING_DETAIL_LINE"
            if not has_rgb_lab:
                if cd50 >= .070 and stat_r >= .27 and len_p >= 2.6:
                    cat = "MATERIAL_ALBEDO_EDGE"
            elif stat_r < .40:
                specular_demoted_to_g5 += int(max(cd50, p90) >= .070)
            elif ((chroma_c >= .062 and len_p >= 2.6)
                  or (cd50 >= .095 and luma_c >= .075 and len_p >= 4.8 and stat_r >= .46)):
                cat = "MATERIAL_ALBEDO_EDGE"
            elif cd50 >= .070:
                achromatic_speckle_demoted_to_g5 += 1

        f_img = 0.65 * min(ehit / 0.65, 1.0) + 0.35 * min(estr / 0.60, 1.0)
        f_geom = max(
            min(ef / 0.65, 1.0),
            math.tanh(dz75 / 0.055),
            math.tanh(dih / 65.0),
            0.65 if rib.view_mode == "HORIZON_CONTOUR" else 0.0,
        )
        f_alb = math.tanh(cd50 / 0.22) * float(np.clip(stat_r / 0.55, 0.15, 1.0))
        f_scl = float(np.clip(0.80 * math.tanh(eff_lp / 24.0) + topo_anchor_arr[idx], 0.0, 1.0))
        short_tick_pen = 0.75 * max(0.0, 1.0 - eff_lp / 7.0)

        logit_raw = (
            _MECHANISM_PRIOR_LOGIT[cat]
            + 0.85 * (f_img - 0.35)
            + 0.70 * (f_geom - 0.35)
            + 0.55 * (f_alb - 0.25)
            + 0.65 * (f_scl - 0.35)
            - short_tick_pen
        )
        cats_out.append(cat)
        f_img_arr[idx] = f_img
        f_geom_arr[idx] = f_geom
        f_albedo_arr[idx] = f_alb
        f_scale_arr[idx] = f_scl
        raw_strength[idx] = float(expit(logit_raw))
        stat_r_curve[idx] = stat_r
        cd50_curve[idx] = cd50
        dz75_curve[idx] = dz75

    # 4) Pass 2: Lateral Proximity Suppression & Final Human-Consensus Probability `p_draw` (Cole Section 5)
    prox_pen = _compute_lateral_proximity_suppression(
        net, cids, pts_l, tng_l, cats_out, raw_strength, carrier_ids, len_p_arr, p_med
    )

    cat_counts: dict[str, int] = {k: 0 for k in COLE_CATEGORIES}
    grade_counts: dict[str, int] = {g: 0 for g in COLE_GRADES}
    cross_tab: dict[str, dict[str, int]] = {g: {k: 0 for k in COLE_CATEGORIES} for g in COLE_GRADES}
    p_draws = np.zeros(n_curves, dtype=np.float64)

    for idx, cid in enumerate(cids):
        c = net.curves[cid]
        rib = c.ribbon
        assert rib is not None
        cat = cats_out[idx]
        # Discount 2D +/-2px edge & RGB contrast borrowed from an adjacent stronger parallel primary contour
        indep_factor = max(0.15, 1.0 - 0.85 * float(prox_pen[idx]))
        eff_f_img = f_img_arr[idx] * indep_factor
        eff_f_alb = f_albedo_arr[idx] * indep_factor
        short_tick_pen = 0.75 * max(0.0, 1.0 - float(eff_len_p_arr[idx]) / 7.0)

        logit = (
            _MECHANISM_PRIOR_LOGIT[cat]
            + 0.85 * (eff_f_img - 0.35)
            + 0.70 * (f_geom_arr[idx] - 0.35)
            + 0.55 * (eff_f_alb - 0.25)
            + 0.65 * (f_scale_arr[idx] - 0.35)
            - short_tick_pen
            - 1.15 * prox_pen[idx]
        )
        p_draw = float(np.clip(expit(logit), 0.05, 0.99))
        grade = _assign_cole_human_consensus_grade(cat, p_draw)

        rib.cole_category = cat
        rib.cole_salience = round(p_draw, 4)
        rib.cole_grade = grade
        rib.planar_dihedral_deg = round(float(planar_dih_arr[idx]), 2)
        rib.photometric_stationarity = round(float(stat_r_curve[idx]), 4)
        if tree is not None and not support_contact_arr[idx] and planar_dih_arr[idx] < 24.0:
            face_pos_out[idx] = face_neg_out[idx] = None
        rib.face_normal_pos = face_pos_out[idx]
        rib.face_normal_neg = face_neg_out[idx]
        rib.is_support_contact = bool(support_contact_arr[idx])
        if dz75_curve[idx] > 0.0:
            rib.depth_jump_rel = round(float(dz75_curve[idx]), 5)
        rib.albedo_contrast = round(float(cd50_curve[idx]), 4)

        p_draws[idx] = p_draw
        cat_counts[cat] += 1
        grade_counts[grade] += 1
        cross_tab[grade][cat] += 1

    cat_pcts = {k: round(100.0 * v / max(1, n_curves), 2) for k, v in cat_counts.items()}
    grade_pcts = {g: round(100.0 * v / max(1, n_curves), 2) for g, v in grade_counts.items()}
    return {
        "paper": "Where Do People Draw Lines? (Cole et al., SIGGRAPH 2008)",
        "total_curves": n_curves,
        "category_counts": cat_counts,
        "category_percentages": cat_pcts,
        "grade_counts": grade_counts,
        "grade_percentages": grade_pcts,
        "support_contact_curves": int(np.sum(support_contact_arr)),
        "specular_demoted_to_g5": specular_demoted_to_g5,
        "achromatic_speckle_demoted_to_g5": achromatic_speckle_demoted_to_g5,
        "micro_bump_demoted_from_g3": int(micro_bump_demoted_from_g3),
        "two_face_normal_curves": sum(1 for x in face_pos_out if x is not None),
        "proximity_suppressed_curves": int(np.sum(prox_pen >= 0.25)),
        "consensus_prob_quantiles": {
            "mean": round(float(np.mean(p_draws)), 4),
            "p10": round(float(np.percentile(p_draws, 10.0)), 4),
            "p25": round(float(np.percentile(p_draws, 25.0)), 4),
            "p50": round(float(np.percentile(p_draws, 50.0)), 4),
            "p75": round(float(np.percentile(p_draws, 75.0)), 4),
            "p90": round(float(np.percentile(p_draws, 90.0)), 4),
        },
        "cross_tab_grade_by_category": cross_tab,
    }
