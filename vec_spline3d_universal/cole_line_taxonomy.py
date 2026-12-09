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
    - `f_albedo`: View-stationary cross-edge RGB contrast weighted by `P25/P85` stationarity,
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

from .multimodal_data import MultiModalSceneBundle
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
    stride = max(1, n_pts // 6000)
    pts_sub = xyz_d[::stride]
    nrm_sub = nrm_d[::stride]
    w_sub = area_w[::stride]
    tot_w = max(float(np.sum(w_sub)), 1e-12)
    rng = np.random.default_rng(2008)
    cos_16 = math.cos(math.radians(16.0))
    planes: list[tuple[np.ndarray, np.ndarray]] = []
    avail = np.ones(len(pts_sub), dtype=bool)

    for _p_idx in range(2):
        cand_ids = np.flatnonzero(avail)
        if len(cand_ids) < 60:
            break
        probs = w_sub[cand_ids] / max(float(np.sum(w_sub[cand_ids])), 1e-12)
        picks = rng.choice(cand_ids, size=min(96, len(cand_ids)), replace=False, p=probs)
        best_score = 0.0
        best_plane: tuple[np.ndarray, np.ndarray] | None = None
        best_inliers: np.ndarray | None = None

        for pid in picks:
            n0 = nrm_sub[pid]
            p0 = pts_sub[pid]
            signed_h = (pts_sub - p0[None, :]) @ n0
            in_m = avail & (np.abs(signed_h) <= 3.0 * p_med) & ((nrm_sub @ n0) >= cos_16)
            in_w = float(np.sum(w_sub[in_m]))
            if in_w / tot_w < 0.13:
                continue
            above_w = float(np.sum(w_sub[signed_h > 8.0 * p_med]))
            if above_w / tot_w < 0.10:
                continue
            if in_w > best_score:
                best_score = in_w
                w_in = w_sub[in_m]
                o_ref = np.average(pts_sub[in_m], axis=0, weights=w_in)
                n_ref = np.average(nrm_sub[in_m], axis=0, weights=w_in)
                n_ref /= max(float(np.linalg.norm(n_ref)), 1e-9)
                best_plane = (o_ref, n_ref)
                best_inliers = in_m

        if best_plane is None or best_inliers is None:
            break
        planes.append(best_plane)
        avail[best_inliers] = False
    return planes


def _validate_training_only_views(bundle: MultiModalSceneBundle, ev: GPUViewFieldEvaluator) -> None:
    training_names = {vw.view_name for vw in bundle.train_views if vw.split == "train"}
    for vw in ev.views:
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
        _, pts, T_u, B_u, _ = c.evaluate_darboux_frame(num_samples=S)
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

    if tree is not None and xyz_d is not None and nrm_d is not None and area_w is not None:
        nrm_d = _orient_disk_normals_by_visible_rays(xyz_d, nrm_d, evaluator, p_med)
        support_planes = [] if is_isolated_void_scene else _detect_dominant_support_planes(xyz_d, nrm_d, area_w, p_med)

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

        dp, ip = tree.query(pts_cat + 3.2 * p_med * B_use, k=6, distance_upper_bound=4.5 * p_med, workers=-1)
        dm, im = tree.query(pts_cat - 3.2 * p_med * B_use, k=6, distance_upper_bound=4.5 * p_med, workers=-1)
        okp = np.isfinite(dp) & (ip < len(xyz_d))
        okm = np.isfinite(dm) & (im < len(xyz_d))
        sp_safe = np.where(okp, ip, 0)
        sm_safe = np.where(okm, im, 0)
        np_v = (np.where(okp, area_w[sp_safe], 0.0)[..., None] * nrm_d[sp_safe]).sum(axis=1)
        nm_v = (np.where(okm, area_w[sm_safe], 0.0)[..., None] * nrm_d[sm_safe]).sum(axis=1)
        lp, lm = np.linalg.norm(np_v, axis=1), np.linalg.norm(nm_v, axis=1)
        both_s = (lp > 1e-12) & (lm > 1e-12)
        np_u = np_v / np.maximum(lp[:, None], 1e-12)
        nm_u = nm_v / np.maximum(lm[:, None], 1e-12)
        cos_dih = np.clip(np.abs(np.sum(np_u * nm_u, axis=1)), 0.0, 1.0)
        dih_samples = np.where(both_s, np.degrees(np.arccos(cos_dih)), 0.0).reshape(n_curves, S)
        planar_dih_arr = np.percentile(dih_samples, 75.0, axis=1)
        one_side_3d = ((okp.sum(axis=1) >= 2) & (okm.sum(axis=1) == 0)) | (
            (okm.sum(axis=1) >= 2) & (okp.sum(axis=1) == 0)
        )
        open_boundary_3d_frac = one_side_3d.reshape(n_curves, S).mean(axis=1)

        both_mat = both_s.reshape(n_curves, S)
        np_mat = np_u.reshape(n_curves, S, 3)
        nm_mat = nm_u.reshape(n_curves, S, 3)
        cos_22_pl = math.cos(math.radians(22.0))
        cos_32_pl = math.cos(math.radians(32.0))

        for idx_c_f, cid_f in enumerate(cids):
            ok_f = both_mat[idx_c_f]
            if int(ok_f.sum()) >= 2 and planar_dih_arr[idx_c_f] >= 24.0:
                fp = np.median(np_mat[idx_c_f, ok_f], axis=0)
                fn = np.median(nm_mat[idx_c_f, ok_f], axis=0)
                lfp, lfn = float(np.linalg.norm(fp)), float(np.linalg.norm(fn))
                if lfp > 1e-8 and lfn > 1e-8:
                    fp_u = fp / lfp
                    fn_u = fn / lfn
                    face_pos_out[idx_c_f] = (float(fp_u[0]), float(fp_u[1]), float(fp_u[2]))
                    face_neg_out[idx_c_f] = (float(fn_u[0]), float(fn_u[1]), float(fn_u[2]))

                    c_obj = net.curves[cid_f]
                    if (
                        support_planes
                        and len_p_arr[idx_c_f] >= 6.0
                        and c_obj.role
                        not in ("CANONICAL_WINDOW_MUNTIN", "CANONICAL_RECTANGLE_EDGE", "CANONICAL_COAXIAL_ARC")
                    ):
                        pts_ci = pts_l[idx_c_f]
                        for o_pl, n_pl in support_planes:
                            h_pl = np.abs((pts_ci - o_pl[None, :]) @ n_pl)
                            if float(np.median(h_pl)) > 4.0 * p_med:
                                continue
                            d_pos = abs(float(np.dot(fp_u, n_pl)))
                            d_neg = abs(float(np.dot(fn_u, n_pl)))
                            if max(d_pos, d_neg) >= cos_22_pl and min(d_pos, d_neg) <= cos_32_pl:
                                d_up, _ = tree.query(pts_ci + 7.5 * p_med * n_pl[None, :], k=1, distance_upper_bound=8.0 * p_med)
                                if float(np.mean(np.isfinite(d_up))) >= 0.40:
                                    support_contact_arr[idx_c_f] = True
                                    break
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
        open_boundary_3d_frac = np.zeros(n_curves, dtype=np.float64)
        for idx_c_f, cid_f in enumerate(cids):
            rib_f = net.curves[cid_f].ribbon
            if rib_f is not None:
                face_pos_out[idx_c_f] = rib_f.face_normal_pos
                face_neg_out[idx_c_f] = rib_f.face_normal_neg
                support_contact_arr[idx_c_f] = bool(rib_f.is_support_contact)

    # 2) Multi-view RaDe-GS silhouette / occlusion depth jump, dichromatic stationarity & 2D RGB edge consensus
    edge_ev = detail_evaluator if (detail_evaluator is not None and detail_evaluator.num_views == evaluator.num_views) else evaluator
    rgb_list = []
    has_rgb_list = []
    for vw in bundle.train_views:
        if vw.rgb is not None:
            rgb_list.append(vw.rgb.transpose(2, 0, 1))
            has_rgb_list.append(True)
        else:
            rgb_list.append(np.zeros((3, evaluator.h, evaluator.w), dtype=np.float32))
            has_rgb_list.append(False)
    rgb_maps = torch.tensor(np.stack(rgb_list, axis=0), dtype=torch.float32, device=device)
    has_rgb_t = torch.tensor(has_rgb_list, dtype=torch.bool, device=device)
    has_mask_t = torch.tensor([vf >= 0.012 for vf in void_fracs_tr], dtype=torch.bool, device=device)

    n_tot = len(pts_cat)
    ext_frac_all = np.zeros(n_tot, dtype=np.float32)
    bevel_cliff_frac_all = np.zeros(n_tot, dtype=np.float32)
    dz_p75_all = np.zeros(n_tot, dtype=np.float32)
    cd_p50_all = np.zeros(n_tot, dtype=np.float32)
    stat_r_all = np.ones(n_tot, dtype=np.float32)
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

        rgb_p = F.grid_sample(rgb_maps, gp, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
        rgb_m = F.grid_sample(rgb_maps, gm, mode="bilinear", padding_mode="border", align_corners=True).squeeze(-1)
        cdiff = torch.linalg.norm(rgb_p - rgb_m, dim=1)

        bfg_np = both_fg.cpu().numpy()
        rdz_np = rel_dz.cpu().numpy()
        rgb_ok_np = (vis & has_rgb_t[:, None] & (~one_side_alpha)).cpu().numpy()
        cd_np = cdiff.cpu().numpy()
        vis_np = vis.cpu().numpy()
        estr_np = best_estr.cpu().numpy()

        for bi in range(e - s):
            dv_b = rdz_np[bfg_np[:, bi], bi]
            if len(dv_b) >= 2:
                dz_p75_all[s + bi] = float(np.percentile(dv_b, 75.0))
            cv_b = cd_np[rgb_ok_np[:, bi], bi]
            if len(cv_b) >= 2:
                p50 = float(np.percentile(cv_b, 50.0))
                p25 = float(np.percentile(cv_b, 25.0))
                p85 = max(float(np.percentile(cv_b, 85.0)), 1e-4)
                cd_p50_all[s + bi] = p50
                stat_r_all[s + bi] = p25 / p85
            es_b = estr_np[vis_np[:, bi], bi]
            if len(es_b) >= 1:
                edge_str_med_all[s + bi] = float(np.percentile(es_b, 65.0))

    # 3) Pass 1: Physical Feature Mechanism Classification (Cole et al. Section 4) & Raw Feature Strength
    cats_out: list[str] = []
    f_img_arr = np.zeros(n_curves, dtype=np.float64)
    f_geom_arr = np.zeros(n_curves, dtype=np.float64)
    f_albedo_arr = np.zeros(n_curves, dtype=np.float64)
    f_scale_arr = np.zeros(n_curves, dtype=np.float64)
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
        is_non_window = c.role not in ("CANONICAL_WINDOW_MUNTIN", "CANONICAL_RECTANGLE_EDGE", "CANONICAL_COAXIAL_ARC")
        if is_non_window and bevel_cf >= 0.24:
            dz75 = max(dz75, 0.026)
        cd50 = float(np.median(cd_p50_all[sl]))
        if cd50 <= 1e-6 and rib.albedo_contrast > 0.0:
            cd50 = float(rib.albedo_contrast)
        stat_r = float(np.clip(np.median(stat_r_all[sl]), 0.0, 1.0))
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
        elif rib.view_mode == "HORIZON_CONTOUR" or dih >= 15.0:
            cat = "RIDGE_VALLEY_SUGGESTIVE"
        elif cd50 >= 0.070 and stat_r >= 0.27 and len_p >= 2.6:
            cat = "MATERIAL_ALBEDO_EDGE"
        else:
            cat = "SHADING_DETAIL_LINE"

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
        rib.face_normal_pos = face_pos_out[idx]
        rib.face_normal_neg = face_neg_out[idx]
        rib.is_support_contact = bool(support_contact_arr[idx])
        if dz75_curve[idx] > 0.0:
            rib.depth_jump_rel = round(float(dz75_curve[idx]), 5)
        if cd50_curve[idx] > 0.0:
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
