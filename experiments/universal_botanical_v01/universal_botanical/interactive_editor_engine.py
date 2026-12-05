"""Stateful 3DGS Botanical Recognition, Spline Editing, Interactive Grafting & v02 NPR Engine.

Provides real-time 2D<->3D synchronized editing & artistic authoring over UniversalBotanicalModel:
- Multi-view (calibrated cameras) + free 3D orbit/zoom camera synthesis
- 6 inspection & rendering modes: SH3 Hybrid, Organ Instance IDs, QA Confidence Heatmap, Dual-Role Line Assets,
  Live Stochastic Breeze Test, and Live v02 Natural Botanical NPR (Joint Dir 1 3D AO/Sun/SSS + Dir 2 3D Brushstrokes!)
- Interactive Organ Grafting: point-and-click, stroke-sweep, or crown-sector organ selection -> graft Real 3D Donor
  Organs (`DONOR:<scene>`), 3D Morphological Archetypes (`palmate_maple_5lobe`, `ginkgo_biloba_fan`, `monstera_fenestrated`,
  etc.), or Arbitrary 2D Binary Silhouettes (`SILHOUETTE:<id>` including custom uploaded/hand-sketched PNGs!)
- Merge organs, 2D cut-polyline 3D split, 3D depth-gated brush reassignment, domain reclassification, and 24-pt B-spline/hinge drag
- Multi-step Undo / Redo stack + atomic checkpoint export (.npz, .ply, .json) strictly within WRITE_ALLOWED_ROOTS.
"""

from __future__ import annotations

import copy
import io
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from .adaptive_lamina_and_graph import (
    build_cov6_from_sq,
    eval_clamped_bspline,
    render_sh3_cloud,
    render_universal_spline_hybrid,
)
from .grafted_npr_v02 import (
    PAPER_GROUNDS_V02,
    SCION_PALETTE_LABELS,
    build_builtin_silhouette_library,
    compose_botanical_chimera_graft,
    encode_silhouette_icon_data_url,
    stylize_grafted_botanical_v02,
    validate_and_ingest_custom_silhouette_bytes,
)
from .gpu_accel_v02 import (
    GpuResidentCloud,
    GpuStochasticWindEngine,
    compute_3d_botanical_light_field_gpu,
    pack_webgl_splat_packet,
    render_gpu_resident_frame,
    render_universal_spline_hybrid_gpu,
    stylize_grafted_botanical_v02_gpu,
)
from .morphological_resynthesis import ARCHETYPE_ORDER, ARCHETYPE_TITLES
from .natural_npr_v02 import NATURAL_NPR_V02_PRESETS
from .organ_xenograft_and_silhouette import (
    CanonicalDonorOrgan3D,
    Silhouette3DTemplate,
    extract_real_donor_organ_bank,
    is_organ_leaf_graftable,
    load_binary_silhouette_png,
)
from .recognition_refiner import (
    LINE_ROLE_INTERNAL_VEIN,
    LINE_ROLE_OCCLUDING_RIM,
    LINE_ROLE_STEM_AXIS,
    RefinedBotanicalRecognition,
    build_stem_kdtree,
    compute_organ_qa_and_review_queue,
    load_cached_qa_and_midribs_v02,
    refine_universal_recognition_v02,
    refit_single_organ_patch,
)
from .schema_and_io import (
    CANONICAL_SCENES,
    LABEL_BASAL_SUPPORT,
    LABEL_STATIC_STAND_OR_TABLE,
    LABEL_STEM_SKELETON,
    AdaptiveOrganPatch,
    BasalSupportModel,
    CalibratedBuildOrEvalView,
    SceneGaussianCloud,
    StemSplineChain,
    UniversalBotanicalConfig,
    UniversalBotanicalModel,
    atomic_write_text,
    export_standard_sh3_ply,
    fit_clamped_bspline_3d,
    load_canonical_cameras_fast,
    load_canonical_scene,
    load_universal_model_npz,
    resolve_read_path,
    resolve_write_path,
    save_universal_model_npz,
)
from .stochastic_wind import (
    WIND_REGIME_PRESETS,
    build_stochastic_wind_rig,
    step_stochastic_turbulent_wind,
)

ALLOWED_SCENES = CANONICAL_SCENES
ALLOWED_VIEW_MODES = ("sh3_hybrid", "organ_ids", "qa_confidence", "line_assets", "breeze_preview", "npr_v02")
ALLOWED_DOMAINS = ("LAMINAR_BLADE", "VOLUMETRIC_CLUSTER", "STEM_SKELETON", "BASAL_SUPPORT", "STATIC_STAND")
ALLOWED_NPR_MODES = ("raw_sh3",) + tuple(NATURAL_NPR_V02_PRESETS)
ALLOWED_CROWN_SECTORS = (
    "UPPER_CROWN",
    "LOWER_CROWN",
    "LEFT_CROWN",
    "RIGHT_CROWN",
    "OUTER_HEROES",
    "ALL_GRAFTABLE",
    "GRAFTED_ONLY",
)

NPR_PRESET_LABELS_ZH: dict[str, str] = {
    "raw_sh3": "原始 3DGS 光照 (Raw SH3)",
    "oga_ghibli_gouache": "1. 男鹿和雄·吉卜力自然水粉 (Oga Ghibli)",
    "plein_air_impasto": "2. 印象派外光厚涂油画 (Plein-Air Oil)",
    "song_ink_celadon": "3. 宋画院体没骨水墨设色 (Song Ink & Rouge)",
    "curtis_botanical_watercolor": "4. 博物志透明植物水彩 (Curtis Watercolor)",
}

ARCHETYPE_LABELS_ZH: dict[str, str] = {
    "palmate_maple_5lobe": "🍁 五裂掌状霜枫 (5-Lobed Maple)",
    "ginkgo_biloba_fan": "🍂 二裂扇形银杏 (Bilobed Ginkgo)",
    "monstera_fenestrated": "🌿 三维穿孔龟背竹 (3D-Hole Monstera)",
    "pinnate_fern_compound": "🌱 九羽复合蕨叶 (9-Pinnae Fern)",
    "origami_lotus_pleated": "🪷 折纸V褶莲叶 (Origami Lotus)",
    "helical_corkscrew_360": "🌀 320°螺旋卷叶 (Helical Ribbon)",
    "dwarf_micro_04x": "🔬 0.42x 微缩盆景叶 (Dwarf Micro)",
    "giant_macro_20x": "🌴 2.05x 热带巨型阔叶 (Giant Macro)",
}


_SERVER_CACHE_ROOT = Path("/home/u00134/.gemini/antigravity/scratch/universal_botanical_v01")


def _find_cached_output(project_root: Path, rel_subpath: str) -> Path | None:
    for root in (project_root, _SERVER_CACHE_ROOT):
        cand = root / rel_subpath
        if cand.is_file():
            return cand
    return None


class BotanicalStudioAssetRegistry:
    """Shared cross-scene donor organ bank & 2D silhouette template registry (zero hardcoded scene names)."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.donor_banks: dict[str, list[CanonicalDonorOrgan3D]] = {}
        self.donor_labels: dict[str, str] = {}
        self.silhouettes: dict[str, dict[str, Any]] = {}
        self._loaded_donors = False
        self._init_silhouettes()

    def _init_silhouettes(self) -> None:
        builtin_dir = self.project_root / "outputs/editor_silhouettes_v02/builtin"
        builtin_lib = build_builtin_silhouette_library(builtin_dir)
        for sil_id, (zh_title, tmpl, png_p) in builtin_lib.items():
            self.silhouettes[sil_id] = {
                "sil_id": sil_id,
                "title": zh_title,
                "template": tmpl,
                "path": png_p,
                "icon_data_url": encode_silhouette_icon_data_url(tmpl, size=88),
                "is_custom": False,
            }

        # Load any previously ingested user custom silhouettes from safe sandbox upload dir
        upload_dir = self.project_root / "outputs/editor_silhouettes_v02/uploads"
        if upload_dir.is_dir():
            for up_p in sorted(upload_dir.glob("custom_*.png"))[:40]:
                try:
                    tmpl_u = load_binary_silhouette_png(up_p, apex_at_top_of_image=True)
                    sid = up_p.stem
                    self.silhouettes[sid] = {
                        "sil_id": sid,
                        "title": f"自定义剪影 ({sid[-6:]})",
                        "template": tmpl_u,
                        "path": up_p,
                        "icon_data_url": encode_silhouette_icon_data_url(tmpl_u, size=88),
                        "is_custom": True,
                    }
                except Exception:
                    continue

    def ensure_donor_banks_loaded(self) -> None:
        if self._loaded_donors:
            return
        self._loaded_donors = True
        for sc_name in ALLOWED_SCENES:
            cand_p = (
                _find_cached_output(self.project_root, f"outputs/universal_5scene_v02/{sc_name}/model_v02_cache.npz")
                or _find_cached_output(self.project_root, f"outputs/universal_5scene_v01/{sc_name}/model_cache.npz")
            )
            if cand_p is None:
                continue
            try:
                dm = load_universal_model_npz(cand_p)
                n_lam = sum(1 for o in dm.organs if o.organ_kind == "LAMINAR_BLADE")
                pref_lam = n_lam >= 0.40 * max(len(dm.organs), 1)
                bank = extract_real_donor_organ_bank(dm, top_k=12, prefer_laminar=pref_lam)
                if bank:
                    self.donor_banks[sc_name] = bank
                    kind_tag = "叶片供体簇" if pref_lam else "花团/树冠簇"
                    self.donor_labels[sc_name] = f"🌸 跨株真实 3D 供体: {sc_name.upper()} ({kind_tag}, {len(bank)} 组)"
            except Exception:
                continue

    def register_single_model_as_donor_if_needed(self, model: UniversalBotanicalModel) -> None:
        if model.scene_name not in self.donor_banks and len(model.organs) > 0:
            n_lam = sum(1 for o in model.organs if o.organ_kind == "LAMINAR_BLADE")
            pref_lam = n_lam >= 0.40 * max(len(model.organs), 1)
            bank = extract_real_donor_organ_bank(model, top_k=8, prefer_laminar=pref_lam)
            if bank:
                self.donor_banks[model.scene_name] = bank
                self.donor_labels[model.scene_name] = f"跨株真实 3D 供体: {model.scene_name.upper()}"

    def ingest_custom_silhouette(self, raw_bytes: bytes, filename_hint: str, custom_label: str | None = None) -> dict[str, Any]:
        upload_dir = self.project_root / "outputs/editor_silhouettes_v02/uploads"
        sil_id, clean_lbl, tmpl, saved_p = validate_and_ingest_custom_silhouette_bytes(
            raw_bytes=raw_bytes,
            filename_hint=filename_hint,
            upload_dir=upload_dir,
            custom_label=custom_label,
        )
        entry = {
            "sil_id": sil_id,
            "title": clean_lbl,
            "template": tmpl,
            "path": saved_p,
            "icon_data_url": encode_silhouette_icon_data_url(tmpl, size=88),
            "is_custom": True,
        }
        self.silhouettes[sil_id] = entry
        return {
            "sil_id": sil_id,
            "title": clean_lbl,
            "aspect_w_over_l": round(tmpl.aspect_w_over_l, 3),
            "icon_data_url": entry["icon_data_url"],
            "is_custom": True,
        }

    def silhouette_templates_map(self) -> dict[str, Silhouette3DTemplate]:
        return {k: v["template"] for k, v in self.silhouettes.items()}

    def catalog_payload(self) -> dict[str, Any]:
        self.ensure_donor_banks_loaded()
        return {
            "npr_presets": [
                {"id": k, "label": NPR_PRESET_LABELS_ZH.get(k, k)}
                for k in ALLOWED_NPR_MODES
            ],
            "donor_banks": [
                {"id": f"DONOR:{k}", "key": k, "label": self.donor_labels.get(k, k.upper()), "count": len(v)}
                for k, v in self.donor_banks.items()
            ],
            "morph_archetypes": [
                {"id": k, "label": ARCHETYPE_LABELS_ZH.get(k, ARCHETYPE_TITLES.get(k, k))}
                for k in ARCHETYPE_ORDER
            ],
            "silhouettes": [
                {
                    "id": f"SILHOUETTE:{v['sil_id']}",
                    "sil_id": v["sil_id"],
                    "title": v["title"],
                    "aspect_w_over_l": round(float(v["template"].aspect_w_over_l), 3),
                    "icon_data_url": v["icon_data_url"],
                    "is_custom": bool(v["is_custom"]),
                }
                for v in self.silhouettes.values()
            ],
            "palettes": [
                {"id": k, "label": lbl}
                for k, lbl in SCION_PALETTE_LABELS.items()
            ],
            "crown_sectors": list(ALLOWED_CROWN_SECTORS),
        }


@dataclass
class CameraState:
    """Active viewport camera parameters (calibrated view + optional user orbit/zoom offset)."""

    view_idx: int = 0
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    zoom: float = 1.0


@dataclass
class EditorSnapshot:
    """Undo/Redo state snapshot (includes grafted cutout IDs and organ graft tags)."""

    description: str
    timestamp: float
    cloud: SceneGaussianCloud
    kernel_labels: np.ndarray
    stem_owner: np.ndarray
    support: BasalSupportModel
    stem_chains: list[StemSplineChain]
    organs: list[AdaptiveOrganPatch]
    precision_cutout_oids: set[int]
    graft_tags: dict[int, str]


def _render_cloud_with_optional_paper(
    cloud: SceneGaussianCloud,
    view: CalibratedBuildOrEvalView,
    device: torch.device,
    preset: str,
    use_paper: bool,
) -> np.ndarray:
    rgb_w, al = render_sh3_cloud(cloud, view, device)
    if not use_paper or preset not in PAPER_GROUNDS_V02:
        return rgb_w
    paper_rgb = PAPER_GROUNDS_V02[preset]
    h, w = al.shape
    yy, xx = np.ogrid[:h, :w]
    grain = 0.009 * np.sin(xx * 1.7 + yy * 0.9) * np.cos(yy * 2.1 - xx * 0.6)
    bg = np.clip(np.asarray(paper_rgb, dtype=np.float32)[None, None, :] + grain[:, :, None], 0.0, 1.0)
    fg_premult = np.clip(rgb_w - (1.0 - al[:, :, None]), 0.0, 1.0)
    return np.clip(fg_premult + (1.0 - al[:, :, None]) * bg, 0.0, 1.0).astype(np.float32)


class BotanicalSceneEditorSession:
    """Holds one loaded plant scene with live 3DGS model, grafting state, v02 NPR cache, QA queue & Undo/Redo."""

    def __init__(
        self,
        scene_name: str,
        project_root: Path,
        device: torch.device,
        cfg: UniversalBotanicalConfig = UniversalBotanicalConfig(),
        registry: BotanicalStudioAssetRegistry | None = None,
    ) -> None:
        if scene_name not in ALLOWED_SCENES:
            raise ValueError(f"Unsupported scene: {scene_name}")
        self.scene_name = scene_name
        self.project_root = project_root
        self.device = device
        self.cfg = cfg
        self.registry = registry or BotanicalStudioAssetRegistry(project_root)

        v02_npz = _find_cached_output(project_root, f"outputs/universal_5scene_v02/{scene_name}/model_v02_cache.npz")
        if v02_npz is not None:
            tr_views, ev_views = load_canonical_cameras_fast(scene_name)
            self.all_views: list[CalibratedBuildOrEvalView] = tr_views + ev_views
            self.train_views = tr_views
            self.v05_raw_curves = np.zeros((0, 3), dtype=np.float64)

            base_model = load_universal_model_npz(v02_npz)
            line_npz = _find_cached_output(project_root, f"outputs/universal_5scene_v02/{scene_name}/line_and_midrib_v02.npz")
            midribs_cached = None
            if line_npz is not None:
                with np.load(resolve_read_path(line_npz), allow_pickle=False) as ld:
                    c_pts = ld["curve_pts"].astype(np.float32)
                    c_roles = ld["curve_roles"].astype(np.int32)
                    if "midribs" in ld:
                        midribs_cached = ld["midribs"].astype(np.float32)
            else:
                c_pts = np.zeros((0, 3), dtype=np.float32)
                c_roles = np.zeros(0, dtype=np.int32)

            qa_json = _find_cached_output(project_root, f"outputs/universal_5scene_v02/{scene_name}/recognition_qa_v02.json")
            qa_map = {}
            queue = []
            if qa_json is not None:
                qa_map, queue, _ = load_cached_qa_and_midribs_v02(qa_json, midribs_cached, base_model.organs)
            if len(qa_map) != len(base_model.organs):
                qa_map, queue = compute_organ_qa_and_review_queue(
                    base_model, self.train_views, c_pts.astype(np.float64), c_roles, fast_interactive=True
                )

            self.rec = RefinedBotanicalRecognition(
                model=base_model,
                curve_pts=c_pts,
                curve_roles=c_roles,
                organ_qa=qa_map,
                review_queue=queue,
                stats={"scene": scene_name, "source": "v02_fast_cache"},
            )
        else:
            _, tr_views, ev_views, _, _, v05_curves, _ = load_canonical_scene(scene_name)
            self.all_views = tr_views + ev_views
            self.train_views = tr_views
            self.v05_raw_curves = v05_curves
            v01_npz = _find_cached_output(project_root, f"outputs/universal_5scene_v01/{scene_name}/model_cache.npz")
            if v01_npz is None:
                raise FileNotFoundError(f"Model cache not found for scene '{scene_name}'.")
            m_v01 = load_universal_model_npz(v01_npz)
            self.rec = refine_universal_recognition_v02(m_v01, self.train_views, v05_curves, cfg=cfg)

        self.registry.register_single_model_as_donor_if_needed(self.rec.model)

        act_m = self.rec.model.cloud.opacities >= 0.03
        self.pivot_3d = np.median(self.rec.model.cloud.means[act_m].astype(np.float64), axis=0)

        self.precision_cutout_oids: set[int] = set()
        self.graft_tags: dict[int, str] = {}
        self.active_npr_preset: str = "raw_sh3"
        self.use_paper_ground: bool = True

        self._wind_rig_cache = None
        self._styled_v02_cache: dict[str, tuple[UniversalBotanicalModel, dict[str, Any]]] = {}
        self._styled_wind_rigs: dict[str, Any] = {}
        self._light_field_cache = None

        # VRAM-resident clouds, zero-copy wind engines, vectorized spline caches & WebGL packet cache
        self._gpu_raw_cloud: GpuResidentCloud | None = None
        self._gpu_styled_clouds: dict[str, GpuResidentCloud] = {}
        self._gpu_wind_raw: GpuStochasticWindEngine | None = None
        self._gpu_wind_styled: dict[str, GpuStochasticWindEngine] = {}
        self._gpu_organ_id_rgb_t: torch.Tensor | None = None
        self._gpu_qa_rgb_t: torch.Tensor | None = None
        self._cached_geom_overlays: dict[str, Any] | None = None
        self._webgl_packet_cache: dict[str, bytes] = {}
        self.last_render_ms: float = 0.0

        self._initial_snapshot = self._capture_snapshot("Initial v02 Recognition")
        self.undo_stack: list[EditorSnapshot] = []
        self.redo_stack: list[EditorSnapshot] = []
        self.edit_log: list[dict[str, Any]] = []

    @property
    def model(self) -> UniversalBotanicalModel:
        return self.rec.model

    def _invalidate_derived_caches(self) -> None:
        self._wind_rig_cache = None
        self._styled_v02_cache.clear()
        self._styled_wind_rigs.clear()
        self._light_field_cache = None
        self._gpu_raw_cloud = None
        self._gpu_styled_clouds.clear()
        self._gpu_wind_raw = None
        self._gpu_wind_styled.clear()
        self._gpu_organ_id_rgb_t = None
        self._gpu_qa_rgb_t = None
        self._cached_geom_overlays = None
        self._webgl_packet_cache.clear()

    def _get_gpu_raw_cloud(self) -> GpuResidentCloud:
        if self._gpu_raw_cloud is None:
            self._gpu_raw_cloud = GpuResidentCloud.from_model(self.rec.model, self.device)
        return self._gpu_raw_cloud

    def _get_gpu_styled_cloud(self, preset: str) -> GpuResidentCloud:
        if preset not in self._gpu_styled_clouds:
            st_m, _ = self.get_styled_v02_model(preset)
            self._gpu_styled_clouds[preset] = GpuResidentCloud.from_model(st_m, self.device)
        return self._gpu_styled_clouds[preset]

    def _get_geom_overlays(self) -> dict[str, Any]:
        if self._cached_geom_overlays is None:
            m = self.rec.model
            u24 = np.linspace(0.0, 1.0, 24)
            stem_polys = [eval_clamped_bspline(ch.ctrl_points, u24)[0] for ch in m.stem_chains]
            lam_loops_72 = (
                np.stack([o.eval_3d_boundary_loop(n_samples=72) for o in m.organs if o.organ_kind == "LAMINAR_BLADE"], axis=0)
                if any(o.organ_kind == "LAMINAR_BLADE" for o in m.organs)
                else np.zeros((0, 72, 3), dtype=np.float64)
            )
            all_loops_48 = (
                np.stack([o.eval_3d_boundary_loop(n_samples=48) for o in m.organs], axis=0)
                if m.organs
                else np.zeros((0, 48, 3), dtype=np.float64)
            )
            org_ids_arr = np.array([o.organ_id for o in m.organs], dtype=np.int32)
            is_lam_arr = np.array([o.organ_kind == "LAMINAR_BLADE" for o in m.organs], dtype=bool)
            self._cached_geom_overlays = {
                "stem_polys": stem_polys,
                "lam_loops_72": lam_loops_72,
                "all_loops_48": all_loops_48,
                "org_ids": org_ids_arr,
                "is_lam": is_lam_arr,
            }
        return self._cached_geom_overlays

    def get_styled_v02_model(self, preset: str) -> tuple[UniversalBotanicalModel, dict[str, Any]]:
        if preset not in NATURAL_NPR_V02_PRESETS:
            raise ValueError(f"Unsupported NPR v02 preset: {preset}")
        if preset not in self._styled_v02_cache:
            if self.device.type == "cuda":
                if self._light_field_cache is None:
                    self._light_field_cache = compute_3d_botanical_light_field_gpu(self.rec.model, device=self.device)
                st_m, st_info = stylize_grafted_botanical_v02_gpu(
                    self.rec.model,
                    preset=preset,
                    precision_cutout_oids=self.precision_cutout_oids,
                    lf=self._light_field_cache,
                    device=self.device,
                )
            else:
                from .natural_npr_v02 import compute_3d_botanical_light_field
                if self._light_field_cache is None:
                    self._light_field_cache = compute_3d_botanical_light_field(self.rec.model)
                st_m, st_info = stylize_grafted_botanical_v02(
                    self.rec.model,
                    preset=preset,
                    precision_cutout_oids=self.precision_cutout_oids,
                    lf=self._light_field_cache,
                )
            self._styled_v02_cache[preset] = (st_m, st_info)
        return self._styled_v02_cache[preset]

    def _capture_snapshot(self, desc: str) -> EditorSnapshot:
        m = self.rec.model
        return EditorSnapshot(
            description=desc,
            timestamp=time.time(),
            cloud=SceneGaussianCloud(
                means=m.cloud.means.copy(),
                scales=m.cloud.scales.copy(),
                quats_wxyz=m.cloud.quats_wxyz.copy(),
                cov6=m.cloud.cov6.copy(),
                surfel_normals=m.cloud.surfel_normals.copy(),
                opacities=m.cloud.opacities.copy(),
                rgb_dc=m.cloud.rgb_dc.copy(),
                shs=m.cloud.shs.copy(),
            ),
            kernel_labels=m.kernel_labels.copy(),
            stem_owner=m.stem_owner.copy(),
            support=copy.deepcopy(m.support),
            stem_chains=copy.deepcopy(m.stem_chains),
            organs=copy.deepcopy(m.organs),
            precision_cutout_oids=set(self.precision_cutout_oids),
            graft_tags=dict(self.graft_tags),
        )

    def _restore_snapshot(self, snap: EditorSnapshot) -> None:
        self.rec.model = UniversalBotanicalModel(
            scene_name=self.scene_name,
            p_med=self.rec.model.p_med,
            support=copy.deepcopy(snap.support),
            stem_chains=copy.deepcopy(snap.stem_chains),
            organs=copy.deepcopy(snap.organs),
            cloud=SceneGaussianCloud(
                means=snap.cloud.means.copy(),
                scales=snap.cloud.scales.copy(),
                quats_wxyz=snap.cloud.quats_wxyz.copy(),
                cov6=snap.cloud.cov6.copy(),
                surfel_normals=snap.cloud.surfel_normals.copy(),
                opacities=snap.cloud.opacities.copy(),
                rgb_dc=snap.cloud.rgb_dc.copy(),
                shs=snap.cloud.shs.copy(),
            ),
            kernel_labels=snap.kernel_labels.copy(),
            stem_owner=snap.stem_owner.copy(),
        )
        self.precision_cutout_oids = set(snap.precision_cutout_oids)
        self.graft_tags = dict(snap.graft_tags)
        self._invalidate_derived_caches()
        self._refresh_qa_fast()

    def _push_undo(self, desc: str) -> None:
        self.undo_stack.append(self._capture_snapshot(desc))
        if len(self.undo_stack) > 25:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.edit_log.append({"timestamp": round(time.time(), 3), "action": desc})
        self._invalidate_derived_caches()

    def _refresh_qa_fast(self) -> None:
        self._gpu_qa_rgb_t = None
        qa_map, queue = compute_organ_qa_and_review_queue(
            self.rec.model,
            self.train_views,
            self.rec.curve_pts.astype(np.float64),
            self.rec.curve_roles,
            fast_interactive=True,
        )
        self.rec.organ_qa = qa_map
        self.rec.review_queue = queue

    def synthesize_camera(self, cam: CameraState, max_dim: int = 760) -> CalibratedBuildOrEvalView:
        """Build a calibrated pinhole view incorporating optional orbit yaw/pitch & optical zoom."""
        idx = int(np.clip(cam.view_idx, 0, len(self.all_views) - 1))
        base = self.all_views[idx]

        scale_res = min(1.0, float(max_dim) / max(base.width, base.height))
        out_w = max(64, int(round(base.width * scale_res)))
        out_h = max(64, int(round(base.height * scale_res)))
        zoom = float(np.clip(cam.zoom, 0.55, 6.0))

        fx = base.fx * scale_res * zoom
        fy = base.fy * scale_res * zoom
        cx = out_w * 0.5 + (base.cx * scale_res - out_w * 0.5) * zoom
        cy = out_h * 0.5 + (base.cy * scale_res - out_h * 0.5) * zoom

        yaw_r = math.radians(float(np.clip(cam.yaw_offset_deg, -180.0, 180.0)))
        pitch_r = math.radians(float(np.clip(cam.pitch_offset_deg, -65.0, 65.0)))

        if abs(yaw_r) < 1e-5 and abs(pitch_r) < 1e-5:
            w2c = base.w2c.copy()
            c2w = base.c2w.copy()
            cam_ctr = base.cam_center.copy()
        else:
            Rz = Rotation.from_rotvec(np.array([0.0, 0.0, yaw_r])).as_matrix()
            right_ax = base.c2w[:3, 0]
            right_ax = Rz @ (right_ax / max(float(np.linalg.norm(right_ax)), 1e-9))
            Rp = Rotation.from_rotvec(pitch_r * right_ax).as_matrix()
            R_orb = Rp @ Rz

            cam_ctr = self.pivot_3d + R_orb @ (base.cam_center - self.pivot_3d)
            R_c2w = R_orb @ base.c2w[:3, :3]
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = R_c2w
            c2w[:3, 3] = cam_ctr
            w2c = np.linalg.inv(c2w)

        empty2d = np.zeros((1, 1), dtype=np.float32)
        return CalibratedBuildOrEvalView(
            view_name=base.view_name,
            split=base.split,
            width=out_w,
            height=out_h,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            w2c=w2c,
            c2w=c2w,
            cam_center=cam_ctr,
            rgb=np.ones((1, 1, 3), dtype=np.float32),
            alpha=empty2d,
            depth=empty2d,
            front_depth=empty2d,
            depth_jump=empty2d,
            darkness=empty2d,
            skeleton=np.zeros((1, 1), dtype=bool),
            edge_dt=empty2d,
        )

    def get_webgl_splat_packet(self, npr_preset: str | None = None, max_points: int = 46000) -> bytes:
        """Return compact 16-byte/splat binary buffer for 60 FPS client-side WebGL2 3D trackball navigation."""
        eff_npr = npr_preset if (npr_preset in ALLOWED_NPR_MODES) else self.active_npr_preset
        cache_key = f"{eff_npr}:{max_points}"
        if cache_key not in self._webgl_packet_cache:
            if eff_npr in NATURAL_NPR_V02_PRESETS:
                st_m, _ = self.get_styled_v02_model(eff_npr)
                src_cloud = st_m.cloud
            else:
                src_cloud = self.rec.model.cloud
            self._webgl_packet_cache[cache_key] = pack_webgl_splat_packet(src_cloud, self.pivot_3d, max_points=max_points)
        return self._webgl_packet_cache[cache_key]

    def render_viewport_frame(
        self,
        cam: CameraState,
        mode: str = "sh3_hybrid",
        selected_ids: list[int] | None = None,
        show_splines: bool = True,
        breeze_phase_deg: float = 0.0,
        npr_preset: str | None = None,
        paper_ground: bool | None = None,
        img_format: str = "png",
    ) -> tuple[bytes, int, int, float]:
        """VRAM-resident zero-copy 3DGS + vectorized B-spline viewport renderer returning (bytes, W, H, ms)."""
        t0 = time.perf_counter()
        if mode not in ALLOWED_VIEW_MODES:
            mode = "sh3_hybrid"
        sel_set = set(selected_ids or [])
        vw = self.synthesize_camera(cam)
        m = self.rec.model
        use_cuda_fast = self.device.type == "cuda"

        eff_npr = npr_preset if (npr_preset in ALLOWED_NPR_MODES) else self.active_npr_preset
        if mode == "npr_v02" and eff_npr == "raw_sh3":
            eff_npr = "oga_ghibli_gouache"
        use_paper = self.use_paper_ground if paper_ground is None else bool(paper_ground)

        if mode == "breeze_preview":
            ph = math.radians(breeze_phase_deg)
            if use_cuda_fast:
                if eff_npr in NATURAL_NPR_V02_PRESETS:
                    st_m, _ = self.get_styled_v02_model(eff_npr)
                    gc_s = self._get_gpu_styled_cloud(eff_npr)
                    if eff_npr not in self._gpu_wind_styled:
                        self._gpu_wind_styled[eff_npr] = GpuStochasticWindEngine(
                            st_m, gc_s, WIND_REGIME_PRESETS["lively_gusty_breeze"], seed=20261130
                        )
                    m_def_t, c_def_t = self._gpu_wind_styled[eff_npr].step_gpu(ph)
                    canvas = render_gpu_resident_frame(
                        gc_s, vw, means_override_t=m_def_t, cov6_override_t=c_def_t, paper_preset=eff_npr, use_paper=use_paper
                    )
                else:
                    gc_r = self._get_gpu_raw_cloud()
                    if self._gpu_wind_raw is None:
                        self._gpu_wind_raw = GpuStochasticWindEngine(
                            m, gc_r, WIND_REGIME_PRESETS["lively_gusty_breeze"], seed=20261130
                        )
                    m_def_t, c_def_t = self._gpu_wind_raw.step_gpu(ph)
                    canvas = render_gpu_resident_frame(gc_r, vw, means_override_t=m_def_t, cov6_override_t=c_def_t)
            else:
                if eff_npr in NATURAL_NPR_V02_PRESETS:
                    st_m, _ = self.get_styled_v02_model(eff_npr)
                    if eff_npr not in self._styled_wind_rigs:
                        self._styled_wind_rigs[eff_npr] = build_stochastic_wind_rig(
                            st_m, WIND_REGIME_PRESETS["lively_gusty_breeze"], seed=20261130
                        )
                    def_c, _, _ = step_stochastic_turbulent_wind(
                        st_m, self._styled_wind_rigs[eff_npr], phase_rad=ph, cfg=WIND_REGIME_PRESETS["lively_gusty_breeze"]
                    )
                    rgb_f = _render_cloud_with_optional_paper(def_c, vw, self.device, eff_npr, use_paper)
                else:
                    if self._wind_rig_cache is None:
                        self._wind_rig_cache = build_stochastic_wind_rig(m, WIND_REGIME_PRESETS["lively_gusty_breeze"], seed=20261130)
                    def_c, _, _ = step_stochastic_turbulent_wind(
                        m, self._wind_rig_cache, phase_rad=ph, cfg=WIND_REGIME_PRESETS["lively_gusty_breeze"]
                    )
                    rgb_f, _ = render_sh3_cloud(def_c, vw, self.device)
                canvas = np.ascontiguousarray((np.clip(rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        elif mode == "npr_v02" or (mode == "sh3_hybrid" and eff_npr in NATURAL_NPR_V02_PRESETS):
            if use_cuda_fast:
                gc_s = self._get_gpu_styled_cloud(eff_npr)
                canvas = render_gpu_resident_frame(gc_s, vw, paper_preset=eff_npr, use_paper=use_paper)
            else:
                st_m, _ = self.get_styled_v02_model(eff_npr)
                rgb_f = _render_cloud_with_optional_paper(st_m.cloud, vw, self.device, eff_npr, use_paper)
                canvas = np.ascontiguousarray((np.clip(rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        elif mode == "organ_ids":
            if use_cuda_fast:
                if self._gpu_organ_id_rgb_t is None:
                    lbl = m.kernel_labels
                    col = np.zeros((len(lbl), 3), dtype=np.float32)
                    col[lbl == LABEL_STATIC_STAND_OR_TABLE] = [0.22, 0.24, 0.28]
                    col[lbl == LABEL_BASAL_SUPPORT] = [0.33, 0.43, 0.55]
                    col[lbl == LABEL_STEM_SKELETON] = [0.76, 0.44, 0.16]
                    pos_m = lbl >= 0
                    if np.any(pos_m):
                        oids = lbl[pos_m]
                        hues = ((oids * 0.61803398875) % 1.0) * 180.0
                        sats = 175.0 + ((oids * 37) % 65)
                        vals = 195.0 + ((oids * 53) % 50)
                        hsv = np.stack([hues, sats, vals], axis=-1).astype(np.uint8).reshape(-1, 1, 3)
                        col[pos_m] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).reshape(-1, 3).astype(np.float32) / 255.0
                    self._gpu_organ_id_rgb_t = torch.as_tensor(col, dtype=torch.float32, device=self.device)
                canvas = render_gpu_resident_frame(self._get_gpu_raw_cloud(), vw, override_rgb_t=self._gpu_organ_id_rgb_t)
            else:
                lbl = m.kernel_labels
                col = np.zeros((len(lbl), 3), dtype=np.float32)
                col[lbl == LABEL_STATIC_STAND_OR_TABLE] = [0.22, 0.24, 0.28]
                col[lbl == LABEL_BASAL_SUPPORT] = [0.33, 0.43, 0.55]
                col[lbl == LABEL_STEM_SKELETON] = [0.76, 0.44, 0.16]
                pos_m = lbl >= 0
                if np.any(pos_m):
                    oids = lbl[pos_m]
                    hues = ((oids * 0.61803398875) % 1.0) * 180.0
                    sats = 175.0 + ((oids * 37) % 65)
                    vals = 195.0 + ((oids * 53) % 50)
                    hsv = np.stack([hues, sats, vals], axis=-1).astype(np.uint8).reshape(-1, 1, 3)
                    col[pos_m] = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).reshape(-1, 3).astype(np.float32) / 255.0
                rgb_f, _ = render_sh3_cloud(m.cloud, vw, self.device, override_rgb=col)
                canvas = np.ascontiguousarray((np.clip(rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        elif mode == "qa_confidence":
            if use_cuda_fast:
                if self._gpu_qa_rgb_t is None:
                    col = m.cloud.rgb_dc.copy() * 0.35 + 0.18
                    for org in m.organs:
                        qa = self.rec.organ_qa.get(org.organ_id)
                        cf = qa.confidence if qa is not None else 0.90
                        if qa is not None and qa.flags:
                            c_q = np.array([0.96, 0.28, 0.22], dtype=np.float32) if cf < 0.72 else np.array([0.96, 0.66, 0.16], dtype=np.float32)
                        else:
                            c_q = np.array([0.18, 0.76, 0.46], dtype=np.float32)
                        col[org.kernel_indices] = c_q[None, :]
                    self._gpu_qa_rgb_t = torch.as_tensor(col, dtype=torch.float32, device=self.device)
                canvas = render_gpu_resident_frame(self._get_gpu_raw_cloud(), vw, override_rgb_t=self._gpu_qa_rgb_t)
            else:
                col = m.cloud.rgb_dc.copy() * 0.35 + 0.18
                for org in m.organs:
                    qa = self.rec.organ_qa.get(org.organ_id)
                    cf = qa.confidence if qa is not None else 0.90
                    if qa is not None and qa.flags:
                        c_q = np.array([0.96, 0.28, 0.22], dtype=np.float32) if cf < 0.72 else np.array([0.96, 0.66, 0.16], dtype=np.float32)
                    else:
                        c_q = np.array([0.18, 0.76, 0.46], dtype=np.float32)
                    col[org.kernel_indices] = c_q[None, :]
                rgb_f, _ = render_sh3_cloud(m.cloud, vw, self.device, override_rgb=col)
                canvas = np.ascontiguousarray((np.clip(rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        else:
            if use_cuda_fast:
                ov = self._get_geom_overlays()
                canvas = render_universal_spline_hybrid_gpu(
                    self._get_gpu_raw_cloud(), ov["lam_loops_72"], vw, dim_for_lines=(mode == "line_assets")
                )
            else:
                rgb_f, _ = render_universal_spline_hybrid(m, vw, self.device)
                if mode == "line_assets":
                    rgb_f = 0.44 * rgb_f + 0.56
                canvas = np.ascontiguousarray((np.clip(rgb_f, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

        R, t = vw.w2c[:3, :3], vw.w2c[:3, 3]

        if mode == "line_assets" and len(self.rec.curve_pts) > 0:
            Xc = self.rec.curve_pts.astype(np.float64) @ R.T + t[None, :]
            zc = Xc[:, 2]
            u = np.rint(vw.fx * Xc[:, 0] / np.maximum(zc, 0.05) + vw.cx).astype(np.int32)
            v = np.rint(vw.fy * Xc[:, 1] / np.maximum(zc, 0.05) + vw.cy).astype(np.int32)
            inb = np.flatnonzero((zc > 0.15) & (u >= 0) & (u < vw.width) & (v >= 0) & (v < vw.height))
            for idx_c in inb.tolist():
                rl = int(self.rec.curve_roles[idx_c])
                if rl == LINE_ROLE_OCCLUDING_RIM:
                    cv2.circle(canvas, (int(u[idx_c]), int(v[idx_c])), 1, (22, 175, 85), -1, cv2.LINE_AA)
                elif rl == LINE_ROLE_INTERNAL_VEIN:
                    cv2.circle(canvas, (int(u[idx_c]), int(v[idx_c])), 1, (25, 130, 240), -1, cv2.LINE_AA)
                elif rl == LINE_ROLE_STEM_AXIS:
                    cv2.circle(canvas, (int(u[idx_c]), int(v[idx_c])), 2, (240, 115, 20), -1, cv2.LINE_AA)

        draw_all_splines = (show_splines and mode != "npr_v02") or (mode == "line_assets")
        if mode != "breeze_preview" and (draw_all_splines or sel_set):
            ov = self._get_geom_overlays()
            if draw_all_splines and ov["stem_polys"]:
                stem_uv_list = []
                for ps in ov["stem_polys"]:
                    Xs = ps @ R.T + t[None, :]
                    if np.all(Xs[:, 2] > 0.10):
                        stem_uv_list.append(
                            np.rint(np.column_stack([vw.fx * Xs[:, 0] / Xs[:, 2] + vw.cx, vw.fy * Xs[:, 1] / Xs[:, 2] + vw.cy])).astype(np.int32)
                        )
                if stem_uv_list:
                    cv2.polylines(canvas, stem_uv_list, False, (240, 120, 20), 2, cv2.LINE_AA)

            loops_48 = ov["all_loops_48"]
            if len(loops_48) > 0:
                Xl_all = loops_48 @ R.T + t[None, None, :]  # (L, 48, 3) single batched matmul!
                ok_l = np.all(Xl_all[:, :, 2] > 0.10, axis=1)
                oids_arr = ov["org_ids"]
                is_lam_arr = ov["is_lam"]
                sel_mask = np.isin(oids_arr, list(sel_set)) if sel_set else np.zeros(len(oids_arr), dtype=bool)

                if draw_all_splines:
                    green_idx = np.flatnonzero(ok_l & is_lam_arr & (~sel_mask))
                    if len(green_idx) > 0:
                        Xg = Xl_all[green_idx]
                        uvg = np.rint(np.stack([vw.fx * Xg[:, :, 0] / Xg[:, :, 2] + vw.cx, vw.fy * Xg[:, :, 1] / Xg[:, :, 2] + vw.cy], axis=-1)).astype(np.int32)
                        cv2.polylines(canvas, list(uvg), True, (24, 170, 88), 1, cv2.LINE_AA)

                sel_idx = np.flatnonzero(ok_l & sel_mask)
                if len(sel_idx) > 0:
                    Xs_sel = Xl_all[sel_idx]
                    uvs_sel = np.rint(np.stack([vw.fx * Xs_sel[:, :, 0] / Xs_sel[:, :, 2] + vw.cx, vw.fy * Xs_sel[:, :, 1] / Xs_sel[:, :, 2] + vw.cy], axis=-1)).astype(np.int32)
                    sel_polys = list(uvs_sel)
                    cv2.polylines(canvas, sel_polys, True, (255, 230, 0), 3, cv2.LINE_AA)
                    cv2.polylines(canvas, sel_polys, True, (15, 25, 35), 1, cv2.LINE_AA)

            if mode == "line_assets" or (sel_set and mode != "npr_v02"):
                target_orgs = m.organs if mode == "line_assets" else [o for o in m.organs if o.organ_id in sel_set]
                for org in target_orgs:
                    qa = self.rec.organ_qa.get(org.organ_id)
                    if qa is not None and len(qa.midrib_3d) >= 2:
                        Xm = qa.midrib_3d.astype(np.float64) @ R.T + t[None, :]
                        if np.all(Xm[:, 2] > 0.10):
                            is_s = org.organ_id in sel_set
                            uvm = np.rint(np.column_stack([vw.fx * Xm[:, 0] / Xm[:, 2] + vw.cx, vw.fy * Xm[:, 1] / Xm[:, 2] + vw.cy])).astype(np.int32)
                            cv2.polylines(canvas, [uvm], False, (0, 210, 255) if is_s else (30, 125, 240), 2 if is_s else 1, cv2.LINE_AA)

        bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        if img_format == "jpeg":
            ok_enc, enc_arr = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        else:
            ok_enc, enc_arr = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        if not ok_enc:
            buf = io.BytesIO()
            Image.fromarray(canvas).save(buf, format="PNG", compress_level=1)
            out_bytes = buf.getvalue()
        else:
            out_bytes = enc_arr.tobytes()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_render_ms = round(elapsed_ms, 2)
        return out_bytes, vw.width, vw.height, self.last_render_ms

    def render_viewport_png(
        self,
        cam: CameraState,
        mode: str = "sh3_hybrid",
        selected_ids: list[int] | None = None,
        show_splines: bool = True,
        breeze_phase_deg: float = 0.0,
        npr_preset: str | None = None,
        paper_ground: bool | None = None,
    ) -> tuple[bytes, int, int]:
        """Lossless PNG viewport wrapper (fast cv2 PNG level-1 encode + GPU-resident rasterizer)."""
        png_bytes, w, h, _ = self.render_viewport_frame(
            cam=cam,
            mode=mode,
            selected_ids=selected_ids,
            show_splines=show_splines,
            breeze_phase_deg=breeze_phase_deg,
            npr_preset=npr_preset,
            paper_ground=paper_ground,
            img_format="png",
        )
        return png_bytes, w, h

    def get_organ_projected_handles(self, organ_id: int, cam: CameraState) -> dict[str, Any] | None:
        """Project a selected organ's 24 periodic B-spline controls & p_base hinge into active viewport (u, v)."""
        org = next((o for o in self.rec.model.organs if o.organ_id == organ_id), None)
        if org is None:
            return None
        vw = self.synthesize_camera(cam)
        R, t = vw.w2c[:3, :3], vw.w2c[:3, 3]

        K = len(org.periodic_ctrl_r)
        thetas = np.linspace(-math.pi, math.pi, K, endpoint=False)
        a_h, b_h = 0.5 * org.length, 0.5 * org.width
        u_loc = a_h * org.periodic_ctrl_r * np.cos(thetas)
        v_loc = b_h * org.periodic_ctrl_r * np.sin(thetas)
        if org.organ_kind == "LAMINAR_BLADE":
            c = org.camber_coef8
            w_loc = (
                c[0] + c[1] * u_loc + c[2] * v_loc + c[3] * (u_loc ** 2)
                + c[4] * u_loc * v_loc + c[5] * (v_loc ** 2) + c[6] * (u_loc ** 3) + c[7] * u_loc * (v_loc ** 2)
            )
        else:
            w_loc = np.zeros_like(u_loc)

        pts3 = org.centroid[None, :] + u_loc[:, None] * org.e1[None, :] + v_loc[:, None] * org.e2[None, :] + w_loc[:, None] * org.e3[None, :]
        Xc = pts3 @ R.T + t[None, :]
        zc = np.maximum(Xc[:, 2], 0.05)
        ctrl_uv = np.column_stack([vw.fx * Xc[:, 0] / zc + vw.cx, vw.fy * Xc[:, 1] / zc + vw.cy]).round(2).tolist()

        lp3 = org.eval_3d_boundary_loop(n_samples=72)
        Xl = lp3 @ R.T + t[None, :]
        zl = np.maximum(Xl[:, 2], 0.05)
        loop_uv = np.column_stack([vw.fx * Xl[:, 0] / zl + vw.cx, vw.fy * Xl[:, 1] / zl + vw.cy]).round(2).tolist()

        Xb = org.p_base @ R.T + t
        zb = max(float(Xb[2]), 0.05)
        pbase_uv = [round(float(vw.fx * Xb[0] / zb + vw.cx), 2), round(float(vw.fy * Xb[1] / zb + vw.cy), 2)]

        qa = self.rec.organ_qa.get(organ_id)
        return {
            "organ_id": org.organ_id,
            "organ_kind": org.organ_kind,
            "visibility_tier": org.visibility_tier,
            "parent_chain_id": org.parent_chain_id,
            "kernel_count": int(len(org.kernel_indices)),
            "length_cm": round(org.length * 100.0, 2),
            "width_cm": round(org.width * 100.0, 2),
            "thickness_cm": round(org.thickness * 100.0, 2),
            "apex_cusp_gamma": round(float(org.apex_cusp_gamma), 3),
            "periodic_ctrl_r": [round(float(r), 4) for r in org.periodic_ctrl_r],
            "ctrl_uv": ctrl_uv,
            "loop_uv": loop_uv,
            "p_base_uv": pbase_uv,
            "confidence": qa.confidence if qa else 0.9,
            "flags": qa.flags if qa else [],
            "best_view_idx": qa.best_view_idx if qa else 0,
            "best_view_name": qa.best_view_name if qa else self.all_views[0].view_name,
            "graft_tag": self.graft_tags.get(organ_id, ""),
        }

    def pick_at_pixel(self, u_px: float, v_px: float, cam: CameraState) -> dict[str, Any]:
        """Depth-gated front-most 3D Gaussian & organ pick at viewport pixel (u_px, v_px)."""
        vw = self.synthesize_camera(cam)
        m = self.rec.model
        act = np.flatnonzero(m.cloud.opacities >= 0.03)
        pts = m.cloud.means[act].astype(np.float64)
        Xc = pts @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
        zc = Xc[:, 2]
        ok = zc > 0.12
        if not np.any(ok):
            return {"hit": False, "label": None}

        idx_ok = np.flatnonzero(ok)
        u_proj = vw.fx * Xc[idx_ok, 0] / zc[idx_ok] + vw.cx
        v_proj = vw.fy * Xc[idx_ok, 1] / zc[idx_ok] + vw.cy

        d2 = (u_proj - u_px) ** 2 + (v_proj - v_px) ** 2
        near = np.flatnonzero(d2 <= 12.0 ** 2)
        if len(near) == 0:
            return {"hit": False, "label": None}

        z_near = zc[idx_ok[near]]
        z_front = float(np.min(z_near))
        front_m = z_near <= z_front + 3.5 * m.p_med
        cand_local = near[front_m]
        cand_global = act[idx_ok[cand_local]]
        cand_lbls = m.kernel_labels[cand_global]
        vals, cnts = np.unique(cand_lbls, return_counts=True)
        picked_lbl = int(vals[int(np.argmax(cnts))])

        domain_name = (
            "ORGAN" if picked_lbl >= 0 else
            "BASAL_SUPPORT" if picked_lbl == LABEL_BASAL_SUPPORT else
            "STEM_SKELETON" if picked_lbl == LABEL_STEM_SKELETON else
            "STATIC_STAND"
        )
        res: dict[str, Any] = {
            "hit": True,
            "label": picked_lbl,
            "domain": domain_name,
        }
        if picked_lbl >= 0:
            res["organ"] = self.get_organ_projected_handles(picked_lbl, cam)
        return res

    # -----------------------------------------------------------------------
    # Interactive Organ Grafting, Crown Sector Selection & v02 NPR Style Controls
    # -----------------------------------------------------------------------

    def select_organs_by_crown_sector(self, sector: str) -> list[int]:
        """Select leaf/cluster-eligible organ IDs in a spatial crown sector (never pots/stands/trunks)."""
        if sector not in ALLOWED_CROWN_SECTORS:
            raise ValueError(f"Unsupported crown sector: {sector}")
        m = self.rec.model
        if sector == "GRAFTED_ONLY":
            return sorted(oid for oid in self.graft_tags if any(o.organ_id == oid for o in m.organs))

        non_sup = m.cloud.means[
            ~((m.kernel_labels == LABEL_BASAL_SUPPORT) | (m.kernel_labels == LABEL_STATIC_STAND_OR_TABLE))
        ]
        z_hi = float(np.percentile(non_sup[:, 2], 98.0)) if len(non_sup) > 10 else float(m.support.rim_z) + 1.0
        h_can = max(z_hi - float(m.support.rim_z), 0.15)

        elig = [o for o in m.organs if is_organ_leaf_graftable(o, m, h_can, allow_floral_clusters=True)]
        if not elig:
            return []

        ctrs = np.array([o.centroid for o in elig], dtype=np.float64)
        z_med = float(np.median(ctrs[:, 2]))
        x_med = float(np.median(ctrs[:, 0]))

        if sector == "ALL_GRAFTABLE":
            return [o.organ_id for o in elig]
        if sector == "UPPER_CROWN":
            return [o.organ_id for o in elig if float(o.centroid[2]) >= z_med]
        if sector == "LOWER_CROWN":
            return [o.organ_id for o in elig if float(o.centroid[2]) < z_med]
        if sector == "LEFT_CROWN":
            return [o.organ_id for o in elig if float(o.centroid[0]) <= x_med]
        if sector == "RIGHT_CROWN":
            return [o.organ_id for o in elig if float(o.centroid[0]) > x_med]
        if sector == "OUTER_HEROES":
            return [o.organ_id for o in elig if o.visibility_tier == "OUTER_ENCLOSED"]
        return []

    def pick_organs_along_stroke(
        self,
        stroke_uv: list[list[float]],
        radius_px: float,
        cam: CameraState,
    ) -> list[int]:
        """Sweep-select multiple foreground leaf/blossom organs along a 2D drag path in the active viewport."""
        if not stroke_uv:
            return []
        vw = self.synthesize_camera(cam)
        r_px = int(np.clip(round(radius_px), 6, 85))
        mask = np.zeros((vw.height, vw.width), dtype=np.uint8)
        pts_i = np.rint(np.asarray(stroke_uv, dtype=np.float64)).astype(np.int32)
        if len(pts_i) == 1:
            cv2.circle(mask, (int(pts_i[0, 0]), int(pts_i[0, 1])), r_px, 255, -1)
        else:
            for i in range(len(pts_i) - 1):
                cv2.line(mask, tuple(pts_i[i]), tuple(pts_i[i + 1]), 255, 2 * r_px, lineType=cv2.LINE_AA)

        m = self.rec.model
        pts = m.cloud.means.astype(np.float64)
        Xc = pts @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
        zc = Xc[:, 2]
        u = np.rint(vw.fx * Xc[:, 0] / np.maximum(zc, 0.05) + vw.cx).astype(np.int32)
        v = np.rint(vw.fy * Xc[:, 1] / np.maximum(zc, 0.05) + vw.cy).astype(np.int32)
        inb = np.flatnonzero((zc > 0.12) & (u >= 0) & (u < vw.width) & (v >= 0) & (v < vw.height) & (m.cloud.opacities >= 0.03) & (m.kernel_labels >= 0))
        if len(inb) == 0:
            return []

        hit = inb[mask[v[inb], u[inb]] > 0]
        if len(hit) == 0:
            return []
        z_front = float(np.percentile(zc[hit], 18.0))
        front_hit = hit[zc[hit] <= z_front + 8.0 * m.p_med]
        vals, cnts = np.unique(m.kernel_labels[front_hit if len(front_hit) > 0 else hit], return_counts=True)
        return [int(oid) for oid, c in zip(vals.tolist(), cnts.tolist()) if c >= 4]

    def set_npr_style(self, preset: str, use_paper_ground: bool = True) -> dict[str, Any]:
        """Set active NPR v02 artistic preset ('raw_sh3' or one of the 4 master natural presets) & warm GPU cache."""
        if preset not in ALLOWED_NPR_MODES:
            raise ValueError(f"Unsupported NPR preset: {preset}")
        self.active_npr_preset = preset
        self.use_paper_ground = bool(use_paper_ground)
        stats: dict[str, Any] = {"active_npr_preset": preset, "use_paper_ground": self.use_paper_ground}
        if preset in NATURAL_NPR_V02_PRESETS:
            _, st_info = self.get_styled_v02_model(preset)
            stats["stylize_stats"] = st_info
        return stats

    def graft_selected_organs(
        self,
        organ_ids: list[int],
        spec_mode: str,
        palette_name: str | None = None,
        size_multiplier: float = 1.05,
    ) -> dict[str, Any]:
        """Interactively graft selected organ_ids onto Real 3D Donors, 3D Archetypes, Arbitrary 2D Silhouettes, or Restore Native!"""
        existing_ids = {o.organ_id for o in self.rec.model.organs}
        valid_ids = sorted({int(x) for x in organ_ids if int(x) in existing_ids})
        if not valid_ids:
            raise ValueError("请先在视口或列表中选择至少 1 个目标器官。")

        sz_mult = float(np.clip(size_multiplier, 0.50, 2.00))
        pal = palette_name if (palette_name in SCION_PALETTE_LABELS) else None

        if spec_mode == "RESTORE_NATIVE":
            init_map = {o.organ_id: o for o in self._initial_snapshot.organs}
            restorable = [oid for oid in valid_ids if oid in init_map]
            if not restorable:
                raise ValueError("选中的器官为切分/新建器官，无法直接从初始快照局部还原；可使用撤销或全局重置。")
            self._push_undo(f"Restore {len(restorable)} organs to native host")
            self._restore_subset_from_initial(set(restorable))
            return {
                "restored_organs": len(restorable),
                "organ_ids": restorable,
                "active_npr_preset": self.active_npr_preset,
            }

        # Validate spec_mode against allow-listed Donor / Silhouette / 3D Archetype catalogs
        self.registry.ensure_donor_banks_loaded()
        is_donor = spec_mode.startswith("DONOR:") and (spec_mode.split(":", 1)[1] in self.registry.donor_banks)
        is_sil = spec_mode.startswith("SILHOUETTE:") and (spec_mode.split(":", 1)[1] in self.registry.silhouettes)
        is_arch = spec_mode in ARCHETYPE_ORDER
        if not (is_donor or is_sil or is_arch):
            raise ValueError(f"Unsupported graft specification: '{spec_mode}'.")

        self._push_undo(f"Graft {len(valid_ids)} organs -> {spec_mode}")
        spec_map: dict[int, tuple[str, str | None]] = {oid: (spec_mode, pal) for oid in valid_ids}
        grafted_m, new_cutouts, g_stats = compose_botanical_chimera_graft(
            self.rec.model,
            organ_spec_map=spec_map,
            donor_banks=self.registry.donor_banks,
            silhouette_templates=self.registry.silhouette_templates_map(),
            size_multiplier=sz_mult,
            bypass_eligibility_for_explicit_ids=True,
        )
        self.rec.model = grafted_m

        # Update cutout registry & human-readable graft tags
        for oid in valid_ids:
            if is_donor:
                self.precision_cutout_oids.discard(oid)
                d_key = spec_mode.split(":", 1)[1]
                self.graft_tags[oid] = f"供体:{d_key.upper()}"
            elif is_sil:
                self.precision_cutout_oids.add(oid)
                s_key = spec_mode.split(":", 1)[1]
                s_title = self.registry.silhouettes[s_key]["title"]
                self.graft_tags[oid] = f"剪影:{s_title[:8]}"
            else:
                self.precision_cutout_oids.add(oid)
                self.graft_tags[oid] = ARCHETYPE_TITLES.get(spec_mode, spec_mode)[:14]
        self.precision_cutout_oids |= new_cutouts

        self._invalidate_derived_caches()
        self._refresh_qa_fast()

        # Pre-warm active NPR v02 cache if currently viewing in NPR v02 mode!
        if self.active_npr_preset in NATURAL_NPR_V02_PRESETS:
            self.get_styled_v02_model(self.active_npr_preset)

        return {
            "grafted_organs": len(valid_ids),
            "organ_ids": valid_ids,
            "spec_mode": spec_mode,
            "palette": pal or "host_chlorophyll",
            "total_kernels": int(len(self.rec.model.cloud.means)),
            "graft_stats": g_stats,
        }

    def _restore_subset_from_initial(self, target_oids: set[int]) -> None:
        """Restore specific organ_ids from self._initial_snapshot while preserving all other organs."""
        cur_m = self.rec.model
        init_snap = self._initial_snapshot
        init_org_map = {o.organ_id: o for o in init_snap.organs}

        rigid_mask = cur_m.kernel_labels < 0
        means_p = [cur_m.cloud.means[rigid_mask].copy()]
        scales_p = [cur_m.cloud.scales[rigid_mask].copy()]
        quats_p = [cur_m.cloud.quats_wxyz[rigid_mask].copy()]
        cov6_p = [cur_m.cloud.cov6[rigid_mask].copy()]
        nrms_p = [cur_m.cloud.surfel_normals[rigid_mask].copy()]
        opac_p = [cur_m.cloud.opacities[rigid_mask].copy()]
        rgb_p = [cur_m.cloud.rgb_dc[rigid_mask].copy()]
        shs_p = [cur_m.cloud.shs[rigid_mask].copy()]
        lbl_p = [cur_m.kernel_labels[rigid_mask].copy()]
        stem_p = [cur_m.stem_owner[rigid_mask].copy()]

        cur_off = int(rigid_mask.sum())
        new_organs: list[AdaptiveOrganPatch] = []
        for o in cur_m.organs:
            if o.organ_id in target_oids and o.organ_id in init_org_map:
                src_o = init_org_map[o.organ_id]
                src_cloud = init_snap.cloud
                ki = src_o.kernel_indices
                self.precision_cutout_oids.discard(o.organ_id)
                self.graft_tags.pop(o.organ_id, None)
            else:
                src_o = o
                src_cloud = cur_m.cloud
                ki = o.kernel_indices

            mc = len(ki)
            n_ki = np.arange(cur_off, cur_off + mc, dtype=np.int32)
            cur_off += mc
            means_p.append(src_cloud.means[ki].copy())
            scales_p.append(src_cloud.scales[ki].copy())
            quats_p.append(src_cloud.quats_wxyz[ki].copy())
            cov6_p.append(src_cloud.cov6[ki].copy())
            nrms_p.append(src_cloud.surfel_normals[ki].copy())
            opac_p.append(src_cloud.opacities[ki].copy())
            rgb_p.append(src_cloud.rgb_dc[ki].copy())
            shs_p.append(src_cloud.shs[ki].copy())
            lbl_p.append(np.full(mc, o.organ_id, dtype=np.int32))
            stem_p.append(np.full(mc, -1, dtype=np.int32))
            new_organs.append(replace(src_o, kernel_indices=n_ki))

        lbl_all = np.concatenate(lbl_p).astype(np.int32)
        out_cloud = SceneGaussianCloud(
            means=np.vstack(means_p).astype(np.float32),
            scales=np.vstack(scales_p).astype(np.float32),
            quats_wxyz=np.vstack(quats_p).astype(np.float32),
            cov6=np.vstack(cov6_p).astype(np.float32),
            surfel_normals=np.vstack(nrms_p).astype(np.float32),
            opacities=np.concatenate(opac_p).astype(np.float32),
            rgb_dc=np.vstack(rgb_p).astype(np.float32),
            shs=np.concatenate(shs_p, axis=0).astype(np.float32),
        )
        out_sup = replace(
            cur_m.support,
            support_kernel_mask=(lbl_all == LABEL_BASAL_SUPPORT),
            stand_kernel_mask=(lbl_all == LABEL_STATIC_STAND_OR_TABLE),
        )
        self.rec.model = UniversalBotanicalModel(
            scene_name=self.scene_name,
            p_med=cur_m.p_med,
            support=out_sup,
            stem_chains=list(cur_m.stem_chains),
            organs=new_organs,
            cloud=out_cloud,
            kernel_labels=lbl_all,
            stem_owner=np.concatenate(stem_p).astype(np.int32),
        )
        self._invalidate_derived_caches()
        self._refresh_qa_fast()

    # -----------------------------------------------------------------------
    # Interactive Human-in-the-Loop 3DGS Recognition Editing Operations
    # -----------------------------------------------------------------------

    def merge_organs(self, organ_ids: list[int]) -> dict[str, Any]:
        """Merge 2 or more organs into one unified 3D organ with refitted B-spline & camber."""
        uniq = sorted({int(x) for x in organ_ids if int(x) >= 0})
        existing = {o.organ_id: o for o in self.rec.model.organs}
        valid = [oid for oid in uniq if oid in existing]
        if len(valid) < 2:
            raise ValueError("Select at least 2 valid organs to merge.")

        self._push_undo(f"Merge organs {valid}")
        target_id = valid[0]
        m = self.rec.model
        merged_mask = np.isin(m.kernel_labels, valid)
        m.kernel_labels[merged_mask] = target_id

        stem_tree, stem_cids = build_stem_kdtree(m.stem_chains)
        merged_k = np.flatnonzero(m.kernel_labels == target_id).astype(np.int32)
        any_lam = any(existing[oid].organ_kind == "LAMINAR_BLADE" for oid in valid)
        new_patch = refit_single_organ_patch(
            target_id, merged_k, m.cloud.means, m.cloud.scales, m.cloud.opacities, m.cloud.rgb_dc,
            m.support, stem_tree, stem_cids, m.p_med, self.cfg,
            forced_kind="LAMINAR_BLADE" if any_lam else None,
            forced_tier="OUTER_ENCLOSED",
        )

        drop_set = set(valid[1:])
        for d_oid in drop_set:
            self.precision_cutout_oids.discard(d_oid)
            self.graft_tags.pop(d_oid, None)
        m.organs = [new_patch if o.organ_id == target_id else o for o in m.organs if o.organ_id not in drop_set]
        self._refresh_qa_fast()
        return {"merged_organ_id": target_id, "kernel_count": int(len(merged_k)), "total_organs": len(m.organs)}

    def split_organ_by_polyline(
        self,
        organ_id: int,
        polyline_uv: list[list[float]],
        cam: CameraState,
    ) -> dict[str, Any]:
        """Split a 3D organ along a user-drawn 2D polyline in the active camera view (with SH3-preserving seam split!)."""
        if len(polyline_uv) < 2:
            raise ValueError("Draw at least 2 points for the split polyline.")
        org = next((o for o in self.rec.model.organs if o.organ_id == organ_id), None)
        if org is None:
            raise ValueError(f"Organ #{organ_id} not found.")

        vw = self.synthesize_camera(cam)
        poly = np.asarray(polyline_uv, dtype=np.float64)
        m = self.rec.model
        k_idx = np.flatnonzero(m.kernel_labels == organ_id).astype(np.int32)
        if len(k_idx) < 8:
            raise ValueError("Organ has too few Gaussians to split.")

        pts = m.cloud.means[k_idx].astype(np.float64)
        Xc = pts @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
        zc = np.maximum(Xc[:, 2], 0.05)
        uv = np.column_stack([vw.fx * Xc[:, 0] / zc + vw.cx, vw.fy * Xc[:, 1] / zc + vw.cy])

        best_dist = np.full(len(uv), np.inf, dtype=np.float64)
        signed_side = np.ones(len(uv), dtype=np.float64)
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            ab = b - a
            len2 = float(ab @ ab)
            if len2 < 1e-6:
                continue
            ap = uv - a[None, :]
            t_seg = np.clip((ap @ ab) / len2, 0.0, 1.0)
            proj = a[None, :] + t_seg[:, None] * ab[None, :]
            d_seg = np.linalg.norm(uv - proj, axis=1)
            cross_z = ab[0] * ap[:, 1] - ab[1] * ap[:, 0]
            upd = d_seg < best_dist
            best_dist[upd] = d_seg[upd]
            signed_side[upd] = np.where(cross_z[upd] >= 0.0, 1.0, -1.0)

        side_a = signed_side >= 0.0
        side_b = ~side_a
        if int(side_a.sum()) < 4 or int(side_b.sum()) < 4:
            raise ValueError("Cut line did not divide the organ into two non-empty parts; draw across the organ body.")

        self._push_undo(f"Split organ #{organ_id}")

        focal = math.sqrt(vw.fx * vw.fy)
        sc_px = m.cloud.scales[k_idx].max(axis=1) * focal / np.maximum(zc, 0.15)
        straddle_local = np.flatnonzero((best_dist <= np.maximum(3.5, 0.75 * sc_px)) & (sc_px >= 2.5))

        new_oid = max((o.organ_id for o in m.organs), default=0) + 1
        m.kernel_labels[k_idx[side_b]] = new_oid

        if len(straddle_local) > 0:
            sp_glob = k_idx[straddle_local]
            keep_m = np.ones(len(m.cloud.means), dtype=bool)
            keep_m[sp_glob] = False

            q_sp = m.cloud.quats_wxyz[sp_glob]
            q_sp = q_sp / np.maximum(np.linalg.norm(q_sp, axis=1, keepdims=True), 1e-12)
            Rm = Rotation.from_quat(np.column_stack([q_sp[:, 1], q_sp[:, 2], q_sp[:, 3], q_sp[:, 0]])).as_matrix()
            sc_sp = m.cloud.scales[sp_glob].copy()
            ax_max = np.argmax(sc_sp, axis=1)
            rows = np.arange(len(sp_glob))
            shift = 0.45 * sc_sp[rows, ax_max][:, None] * Rm[rows, :, ax_max]
            m_c1 = (m.cloud.means[sp_glob] - shift).astype(np.float32)
            m_c2 = (m.cloud.means[sp_glob] + shift).astype(np.float32)
            sc_ch = sc_sp.copy()
            sc_ch[rows, ax_max] *= 0.56
            op_ch = (1.0 - np.power(np.clip(1.0 - m.cloud.opacities[sp_glob], 1e-5, 1.0), 0.72)).astype(np.float32)

            def _side_of_pts3(p3: np.ndarray) -> np.ndarray:
                Xp = p3.astype(np.float64) @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
                zp = np.maximum(Xp[:, 2], 0.05)
                uvp = np.column_stack([vw.fx * Xp[:, 0] / zp + vw.cx, vw.fy * Xp[:, 1] / zp + vw.cy])
                ab0 = poly[-1] - poly[0]
                ap0 = uvp - poly[0][None, :]
                cz = ab0[0] * ap0[:, 1] - ab0[1] * ap0[:, 0]
                return np.where(cz >= 0.0, organ_id, new_oid).astype(np.int32)

            l_c1, l_c2 = _side_of_pts3(m_c1), _side_of_pts3(m_c2)
            cov_c = build_cov6_from_sq(np.vstack([sc_ch, sc_ch]), np.vstack([q_sp, q_sp]))

            m.cloud = SceneGaussianCloud(
                means=np.vstack([m.cloud.means[keep_m], m_c1, m_c2]).astype(np.float32),
                scales=np.vstack([m.cloud.scales[keep_m], sc_ch, sc_ch]).astype(np.float32),
                quats_wxyz=np.vstack([m.cloud.quats_wxyz[keep_m], q_sp, q_sp]).astype(np.float32),
                cov6=np.vstack([m.cloud.cov6[keep_m], cov_c]).astype(np.float32),
                surfel_normals=np.vstack([m.cloud.surfel_normals[keep_m], m.cloud.surfel_normals[sp_glob], m.cloud.surfel_normals[sp_glob]]).astype(np.float32),
                opacities=np.concatenate([m.cloud.opacities[keep_m], op_ch, op_ch]).astype(np.float32),
                rgb_dc=np.vstack([m.cloud.rgb_dc[keep_m], m.cloud.rgb_dc[sp_glob], m.cloud.rgb_dc[sp_glob]]).astype(np.float32),
                shs=np.concatenate([m.cloud.shs[keep_m], m.cloud.shs[sp_glob], m.cloud.shs[sp_glob]], axis=0).astype(np.float32),
            )
            m.kernel_labels = np.concatenate([m.kernel_labels[keep_m], l_c1, l_c2]).astype(np.int32)
            m.stem_owner = np.concatenate([m.stem_owner[keep_m], np.full(2 * len(sp_glob), -1, dtype=np.int32)])
            m.support.support_kernel_mask = m.kernel_labels == LABEL_BASAL_SUPPORT
            m.support.stand_kernel_mask = m.kernel_labels == LABEL_STATIC_STAND_OR_TABLE

        stem_tree, stem_cids = build_stem_kdtree(m.stem_chains)
        updated_organs: list[AdaptiveOrganPatch] = []
        for o in m.organs:
            ki_now = np.flatnonzero(m.kernel_labels == o.organ_id).astype(np.int32)
            if o.organ_id == organ_id:
                updated_organs.append(
                    refit_single_organ_patch(
                        organ_id, ki_now, m.cloud.means, m.cloud.scales, m.cloud.opacities, m.cloud.rgb_dc,
                        m.support, stem_tree, stem_cids, m.p_med, self.cfg, forced_tier=o.visibility_tier,
                    )
                )
            else:
                updated_organs.append(replace(o, kernel_indices=ki_now))

        ki_new = np.flatnonzero(m.kernel_labels == new_oid).astype(np.int32)
        patch_new = refit_single_organ_patch(
            new_oid, ki_new, m.cloud.means, m.cloud.scales, m.cloud.opacities, m.cloud.rgb_dc,
            m.support, stem_tree, stem_cids, m.p_med, self.cfg, forced_tier=org.visibility_tier,
        )
        updated_organs.append(patch_new)
        m.organs = updated_organs
        self._refresh_qa_fast()
        return {
            "organ_a": organ_id,
            "organ_b": new_oid,
            "kernels_a": int(np.sum(m.kernel_labels == organ_id)),
            "kernels_b": int(len(ki_new)),
        }

    def paint_brush_reassign(
        self,
        stroke_uv: list[list[float]],
        radius_px: float,
        target_mode: str,
        target_organ_id: int | None,
        cam: CameraState,
    ) -> dict[str, Any]:
        """Depth-gated 3D Gaussian brush reassignment along a 2D stroke in the active viewport."""
        if not stroke_uv:
            raise ValueError("Empty brush stroke.")
        vw = self.synthesize_camera(cam)
        r_px = int(np.clip(round(radius_px), 3, 85))

        mask = np.zeros((vw.height, vw.width), dtype=np.uint8)
        pts_i = np.rint(np.asarray(stroke_uv, dtype=np.float64)).astype(np.int32)
        if len(pts_i) == 1:
            cv2.circle(mask, (int(pts_i[0, 0]), int(pts_i[0, 1])), r_px, 255, -1)
        else:
            for i in range(len(pts_i) - 1):
                cv2.line(mask, tuple(pts_i[i]), tuple(pts_i[i + 1]), 255, 2 * r_px, lineType=cv2.LINE_AA)

        m = self.rec.model
        pts = m.cloud.means.astype(np.float64)
        Xc = pts @ vw.w2c[:3, :3].T + vw.w2c[:3, 3][None, :]
        zc = Xc[:, 2]
        u = np.rint(vw.fx * Xc[:, 0] / np.maximum(zc, 0.05) + vw.cx).astype(np.int32)
        v = np.rint(vw.fy * Xc[:, 1] / np.maximum(zc, 0.05) + vw.cy).astype(np.int32)
        inb = np.flatnonzero((zc > 0.12) & (u >= 0) & (u < vw.width) & (v >= 0) & (v < vw.height) & (m.cloud.opacities >= 0.02))
        if len(inb) == 0:
            raise ValueError("No Gaussians in view.")

        in_stroke = inb[mask[v[inb], u[inb]] > 0]
        if len(in_stroke) < 3:
            raise ValueError("No foreground Gaussians hit by brush stroke.")

        z_front_stroke = float(np.percentile(zc[in_stroke], 12.0))
        hit_k = in_stroke[zc[in_stroke] <= z_front_stroke + 5.0 * m.p_med]
        if len(hit_k) < 3:
            hit_k = in_stroke

        if target_mode == "NEW_ORGAN":
            dest_lbl = max((o.organ_id for o in m.organs), default=0) + 1
        elif target_mode == "EXISTING_ORGAN":
            if target_organ_id is None or not any(o.organ_id == int(target_organ_id) for o in m.organs):
                raise ValueError("Select a valid target organ first.")
            dest_lbl = int(target_organ_id)
        elif target_mode == "STEM_SKELETON":
            dest_lbl = LABEL_STEM_SKELETON
        elif target_mode == "BASAL_SUPPORT":
            dest_lbl = LABEL_BASAL_SUPPORT
        elif target_mode == "STATIC_STAND":
            dest_lbl = LABEL_STATIC_STAND_OR_TABLE
        else:
            raise ValueError(f"Unsupported brush target_mode: {target_mode}")

        self._push_undo(f"Brush {target_mode} ({len(hit_k)} kernels)")
        affected_prev = {int(l) for l in np.unique(m.kernel_labels[hit_k]) if int(l) >= 0}
        m.kernel_labels[hit_k] = dest_lbl
        if dest_lbl >= 0:
            affected_prev.add(dest_lbl)

        m.support.support_kernel_mask = m.kernel_labels == LABEL_BASAL_SUPPORT
        m.support.stand_kernel_mask = m.kernel_labels == LABEL_STATIC_STAND_OR_TABLE

        stem_tree, stem_cids = build_stem_kdtree(m.stem_chains)
        existing_map = {o.organ_id: o for o in m.organs}
        new_organs: list[AdaptiveOrganPatch] = []
        for o in m.organs:
            if o.organ_id in affected_prev:
                ki = np.flatnonzero(m.kernel_labels == o.organ_id).astype(np.int32)
                if len(ki) >= 4:
                    new_organs.append(
                        refit_single_organ_patch(
                            o.organ_id, ki, m.cloud.means, m.cloud.scales, m.cloud.opacities, m.cloud.rgb_dc,
                            m.support, stem_tree, stem_cids, m.p_med, self.cfg, forced_tier=o.visibility_tier,
                        )
                    )
                else:
                    m.kernel_labels[ki] = dest_lbl
            else:
                new_organs.append(o)

        if dest_lbl >= 0 and dest_lbl not in existing_map:
            ki_new = np.flatnonzero(m.kernel_labels == dest_lbl).astype(np.int32)
            if len(ki_new) >= 4:
                new_organs.append(
                    refit_single_organ_patch(
                        dest_lbl, ki_new, m.cloud.means, m.cloud.scales, m.cloud.opacities, m.cloud.rgb_dc,
                        m.support, stem_tree, stem_cids, m.p_med, self.cfg, forced_tier="OUTER_ENCLOSED",
                    )
                )
        m.organs = new_organs
        self._refresh_qa_fast()
        return {"reassigned_kernels": int(len(hit_k)), "destination_label": dest_lbl, "total_organs": len(m.organs)}

    def reclassify_organ_domain(self, organ_id: int, new_domain: str) -> dict[str, Any]:
        """Reclassify an organ between LAMINAR_BLADE, VOLUMETRIC_CLUSTER, STEM_SKELETON, BASAL_SUPPORT, STATIC_STAND."""
        if new_domain not in ALLOWED_DOMAINS:
            raise ValueError(f"Invalid domain: {new_domain}")
        org = next((o for o in self.rec.model.organs if o.organ_id == organ_id), None)
        if org is None:
            raise ValueError(f"Organ #{organ_id} not found.")

        self._push_undo(f"Reclassify organ #{organ_id} -> {new_domain}")
        m = self.rec.model
        ki = np.flatnonzero(m.kernel_labels == organ_id).astype(np.int32)

        if new_domain in ("LAMINAR_BLADE", "VOLUMETRIC_CLUSTER"):
            stem_tree, stem_cids = build_stem_kdtree(m.stem_chains)
            refit_o = refit_single_organ_patch(
                organ_id, ki, m.cloud.means, m.cloud.scales, m.cloud.opacities, m.cloud.rgb_dc,
                m.support, stem_tree, stem_cids, m.p_med, self.cfg,
                forced_kind=new_domain, forced_tier="OUTER_ENCLOSED" if new_domain == "LAMINAR_BLADE" else org.visibility_tier,
            )
            m.organs = [refit_o if o.organ_id == organ_id else o for o in m.organs]
        elif new_domain == "STEM_SKELETON":
            m.kernel_labels[ki] = LABEL_STEM_SKELETON
            pts_b = m.cloud.means[ki].astype(np.float64)
            u_p = (pts_b - org.p_base[None, :]) @ org.e1
            ub = np.linspace(float(u_p.min()), float(u_p.max()), 6)
            sp_b = [np.median(pts_b[(u_p >= ub[i]) & (u_p <= ub[i + 1])], axis=0) for i in range(5) if np.any((u_p >= ub[i]) & (u_p <= ub[i + 1]))]
            if len(sp_b) >= 4:
                cid = max((c.chain_id for c in m.stem_chains), default=-1) + 1
                ctrl_b = fit_clamped_bspline_3d(np.asarray(sp_b, dtype=np.float64), num_ctrl=4, reg=1.8e-2)
                m.stem_chains.append(
                    StemSplineChain(
                        chain_id=cid, level=1, parent_chain_id=org.parent_chain_id, parent_u=0.5,
                        ctrl_points=ctrl_b, radius_base=float(0.30 * org.width), radius_tip=float(0.18 * org.width),
                        supported_kernel_count=int(len(ki)), basal_anchored=False,
                    )
                )
                m.stem_owner[ki] = cid
            self.precision_cutout_oids.discard(organ_id)
            self.graft_tags.pop(organ_id, None)
            m.organs = [o for o in m.organs if o.organ_id != organ_id]
        else:
            lbl_dest = LABEL_BASAL_SUPPORT if new_domain == "BASAL_SUPPORT" else LABEL_STATIC_STAND_OR_TABLE
            m.kernel_labels[ki] = lbl_dest
            m.support.support_kernel_mask = m.kernel_labels == LABEL_BASAL_SUPPORT
            m.support.stand_kernel_mask = m.kernel_labels == LABEL_STATIC_STAND_OR_TABLE
            self.precision_cutout_oids.discard(organ_id)
            self.graft_tags.pop(organ_id, None)
            m.organs = [o for o in m.organs if o.organ_id != organ_id]

        self._refresh_qa_fast()
        return {"organ_id": organ_id, "new_domain": new_domain, "total_organs": len(m.organs), "total_stems": len(m.stem_chains)}

    def update_spline_and_hinge(
        self,
        organ_id: int,
        cam: CameraState,
        dragged_ctrl_idx: int | None = None,
        dragged_uv: list[float] | None = None,
        new_ctrl_r: list[float] | None = None,
        apex_cusp_gamma: float | None = None,
        p_base_uv: list[float] | None = None,
    ) -> dict[str, Any]:
        """Update an organ's 24-pt 3D B-spline boundary, apex cusp sharpness, or petiole hinge p_base via ray-plane intersection."""
        org = next((o for o in self.rec.model.organs if o.organ_id == organ_id), None)
        if org is None:
            raise ValueError(f"Organ #{organ_id} not found.")

        self._push_undo(f"Adjust spline/hinge on organ #{organ_id}")
        vw = self.synthesize_camera(cam)

        def _ray_plane_hit(u_s: float, v_s: float) -> np.ndarray | None:
            d_cam = np.array([(u_s - vw.cx) / vw.fx, (v_s - vw.cy) / vw.fy, 1.0], dtype=np.float64)
            d_world = vw.c2w[:3, :3] @ d_cam
            denom = float(d_world @ org.e3)
            if abs(denom) < 1e-5:
                return None
            t_hit = float((org.centroid - vw.cam_center) @ org.e3) / denom
            if t_hit <= 0.05:
                return None
            return vw.cam_center + t_hit * d_world

        ctrl_r = org.periodic_ctrl_r.copy()
        kind = org.organ_kind
        if new_ctrl_r is not None and len(new_ctrl_r) == len(ctrl_r):
            ctrl_r = np.clip(np.asarray(new_ctrl_r, dtype=np.float64), 0.18, 2.20)
            kind = "LAMINAR_BLADE"
        elif dragged_ctrl_idx is not None and dragged_uv is not None and len(dragged_uv) == 2:
            idx_c = int(dragged_ctrl_idx) % len(ctrl_r)
            hit3 = _ray_plane_hit(float(dragged_uv[0]), float(dragged_uv[1]))
            if hit3 is not None:
                rel = hit3 - org.centroid
                un = float(rel @ org.e1) / max(0.5 * org.length, 1e-4)
                vn = float(rel @ org.e2) / max(0.5 * org.width, 1e-4)
                r_new = float(np.clip(math.hypot(un, vn), 0.20, 2.20))
                ctrl_r[idx_c] = r_new
                k_len = len(ctrl_r)
                ctrl_r[(idx_c - 1) % k_len] = float(np.clip(0.75 * ctrl_r[(idx_c - 1) % k_len] + 0.25 * r_new, 0.20, 2.20))
                ctrl_r[(idx_c + 1) % k_len] = float(np.clip(0.75 * ctrl_r[(idx_c + 1) % k_len] + 0.25 * r_new, 0.20, 2.20))
                kind = "LAMINAR_BLADE"

        gamma = float(np.clip(apex_cusp_gamma, 0.0, 1.0)) if apex_cusp_gamma is not None else org.apex_cusp_gamma
        p_base_new = org.p_base.copy()
        if p_base_uv is not None and len(p_base_uv) == 2:
            hb = _ray_plane_hit(float(p_base_uv[0]), float(p_base_uv[1]))
            if hb is not None:
                p_base_new = hb

        updated_o = replace(org, organ_kind=kind, periodic_ctrl_r=ctrl_r, apex_cusp_gamma=gamma, p_base=p_base_new)
        self.rec.model.organs = [updated_o if o.organ_id == organ_id else o for o in self.rec.model.organs]
        self._refresh_qa_fast()
        return self.get_organ_projected_handles(organ_id, cam) or {}

    def undo(self) -> dict[str, Any]:
        if not self.undo_stack:
            return {"undone": False, "undo_depth": 0, "redo_depth": len(self.redo_stack)}
        self.redo_stack.append(self._capture_snapshot("Redo state"))
        snap = self.undo_stack.pop()
        self._restore_snapshot(snap)
        return {"undone": True, "restored_action": snap.description, "undo_depth": len(self.undo_stack), "redo_depth": len(self.redo_stack)}

    def redo(self) -> dict[str, Any]:
        if not self.redo_stack:
            return {"redone": False, "undo_depth": len(self.undo_stack), "redo_depth": 0}
        self.undo_stack.append(self._capture_snapshot("Undo state"))
        snap = self.redo_stack.pop()
        self._restore_snapshot(snap)
        return {"redone": True, "undo_depth": len(self.undo_stack), "redo_depth": len(self.redo_stack)}

    def reset_to_initial_v02(self) -> dict[str, Any]:
        self._push_undo("Reset to auto v02")
        self._restore_snapshot(self._initial_snapshot)
        return {"reset": True, "total_organs": len(self.rec.model.organs)}

    def save_checkpoint(self) -> dict[str, Any]:
        """Atomically persist the human-refined/grafted UniversalBotanicalModel + optional NPR v02 PLY + edit log."""
        out_dir = resolve_write_path(self.project_root / "outputs/editor_refined_v02" / self.scene_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_p = save_universal_model_npz(out_dir / "model_human_refined.npz", self.rec.model)
        ply_p = export_standard_sh3_ply(out_dir / "human_refined_sh3.ply", self.rec.model.cloud)

        styled_ply_str = ""
        if self.active_npr_preset in NATURAL_NPR_V02_PRESETS:
            st_m, _ = self.get_styled_v02_model(self.active_npr_preset)
            st_ply = export_standard_sh3_ply(out_dir / f"human_grafted_{self.active_npr_preset}_v02.ply", st_m.cloud)
            styled_ply_str = str(st_ply)

        log_doc = {
            "scene": self.scene_name,
            "saved_at_unix": round(time.time(), 3),
            "num_organs": len(self.rec.model.organs),
            "num_grafted_organs": len(self.graft_tags),
            "active_npr_preset": self.active_npr_preset,
            "graft_tags": {str(k): v for k, v in self.graft_tags.items()},
            "num_laminar_blades": sum(1 for o in self.rec.model.organs if o.organ_kind == "LAMINAR_BLADE"),
            "num_stem_chains": len(self.rec.model.stem_chains),
            "edit_history": self.edit_log,
        }
        log_p = atomic_write_text(out_dir / "human_edit_audit_log.json", json.dumps(log_doc, indent=2, ensure_ascii=False))
        return {
            "saved": True,
            "npz_path": str(npz_p),
            "ply_path": str(ply_p),
            "styled_ply_path": styled_ply_str,
            "log_path": str(log_p),
            "num_edits_saved": len(self.edit_log),
        }

    def summary_payload(self) -> dict[str, Any]:
        m = self.rec.model
        return {
            "scene": self.scene_name,
            "basal_regime": m.support.regime,
            "total_kernels": int(len(m.cloud.means)),
            "num_organs": len(m.organs),
            "num_grafted_organs": len(self.graft_tags),
            "active_npr_preset": self.active_npr_preset,
            "use_paper_ground": self.use_paper_ground,
            "num_laminar_blades": sum(1 for o in m.organs if o.organ_kind == "LAMINAR_BLADE"),
            "num_volumetric_clusters": sum(1 for o in m.organs if o.organ_kind == "VOLUMETRIC_CLUSTER"),
            "num_stem_chains": len(m.stem_chains),
            "mean_confidence": round(float(np.mean([q.confidence for q in self.rec.organ_qa.values()])), 3) if self.rec.organ_qa else 1.0,
            "undo_depth": len(self.undo_stack),
            "redo_depth": len(self.redo_stack),
            "pivot_3d": np.round(self.pivot_3d, 6).tolist(),
            "gpu_accel": self.device.type == "cuda",
            "studio_catalog": self.registry.catalog_payload(),
            "views": [
                {
                    "view_idx": i,
                    "view_name": v.view_name,
                    "split": v.split,
                    "width": int(v.width),
                    "height": int(v.height),
                    "fx": round(float(v.fx), 3),
                    "fy": round(float(v.fy), 3),
                    "cx": round(float(v.cx), 3),
                    "cy": round(float(v.cy), 3),
                    "c2w": np.round(v.c2w, 6).tolist(),
                    "cam_center": np.round(v.cam_center, 6).tolist(),
                }
                for i, v in enumerate(self.all_views)
            ],
            "review_queue": [
                {
                    "suggestion_id": s.suggestion_id,
                    "action_type": s.action_type,
                    "organ_ids": s.organ_ids,
                    "priority_score": s.priority_score,
                    "best_view_idx": s.best_view_idx,
                    "best_view_name": s.best_view_name,
                    "reason": s.reason,
                }
                for s in self.rec.review_queue
            ],
            "organs_brief": [
                {
                    "organ_id": o.organ_id,
                    "organ_kind": o.organ_kind,
                    "kernel_count": int(len(o.kernel_indices)),
                    "confidence": self.rec.organ_qa[o.organ_id].confidence if o.organ_id in self.rec.organ_qa else 0.9,
                    "flags": self.rec.organ_qa[o.organ_id].flags if o.organ_id in self.rec.organ_qa else [],
                    "best_view_idx": self.rec.organ_qa[o.organ_id].best_view_idx if o.organ_id in self.rec.organ_qa else 0,
                    "graft_tag": self.graft_tags.get(o.organ_id, ""),
                }
                for o in m.organs
            ],
        }
