"""Declarative multi-level NPR stroke grammar, 5 signature artistic presets,
6-channel layer mixer, and 1-shot 2D reference drawing style calibration.

Strictly decoupled from test-view ground truth: style presets and reference
calibration operate purely on declarative rules or user-supplied style exemplars.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from .schema import COLE_CATEGORIES, resolve_safe_path

ALLOWED_COLOR_MODES = frozenset(
    {
        "fixed_ink",
        "self_albedo",
        "cavity_shaded",
        "aerial_ink",
        "white_glint",
    }
)

ALLOWED_STROKE_MODES = frozenset(
    {
        "solid",
        "calligraphy",
        "dry_brush",
        "dashed",
        "stipple",
        "glint",
    }
)

ALLOWED_UNDERPAINT_MODES = frozenset(
    {
        "clean_white",
        "paper_grain",
        "watercolor_wash",
        "cel_3band",
        "blueprint_dark",
    }
)

ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
MAX_REFERENCE_IMAGE_BYTES = 32 * 1024 * 1024  # 32 MB DoS guard


def _clamp_rgb(rgb: tuple[float, float, float] | list[float] | np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(rgb, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite 3-tuple RGB in [0, 1], got {rgb!r}")
    c = np.clip(arr, 0.0, 1.0)
    return (float(c[0]), float(c[1]), float(c[2]))


@dataclass
class LevelStrokeRule:
    """Per-Cole-level programmable stroke rule."""

    enabled: bool = True
    min_salience: float = 0.0
    width_px: float = 1.40
    opacity: float = 0.94
    ink_rgb: tuple[float, float, float] = (0.09, 0.09, 0.11)
    color_mode: str = "fixed_ink"
    stroke_mode: str = "solid"
    taper_in_p: float = 6.0
    taper_out_p: float = 8.0
    taper_power: float = 0.75
    min_taper_frac: float = 0.18
    halo_width_px: float = 0.0
    overstroke_p: float = 0.0
    dry_brush_strength: float = 0.0
    tremor_amp_p: float = 0.0
    outward_shift_frac: float = 0.0
    dash_period_p: float = 10.0
    dash_duty: float = 0.58
    stipple_spacing_p: float = 2.8
    albedo_darken_factor: float = 0.48

    action: str = "KEEP_LINE"
    min_width_px: float | None = None
    max_width_px: float | None = None
    hole_width_scale: float = .65
    min_chain_length_px: float = 0.
    isolation_boost: float = 0.

    @property
    def draws_line(self):
        return self.enabled and self.action == "KEEP_LINE" and self.opacity > 0.

    def __post_init__(self) -> None:
        if self.action not in {"KEEP_LINE", "DROP", "CONVERT_TO_FILL_BOUNDARY",
                               "CONVERT_TO_TONE", "CONVERT_TO_HIGHLIGHT"}:
            raise ValueError("Unsupported stroke action")
        lo, hi = self.min_width_px, self.max_width_px
        if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (lo, hi)) or (
                lo is not None and hi is not None and lo > hi):
            raise ValueError("Invalid stroke width limits")
        if any(not np.isfinite(v) or v < 0 for v in (
                self.hole_width_scale, self.min_chain_length_px, self.isolation_boost)):
            raise ValueError("Invalid stroke modifier")
        if self.color_mode not in ALLOWED_COLOR_MODES:
            raise ValueError(f"Unsupported color_mode={self.color_mode!r}; allowed={sorted(ALLOWED_COLOR_MODES)}")
        if self.stroke_mode not in ALLOWED_STROKE_MODES:
            raise ValueError(f"Unsupported stroke_mode={self.stroke_mode!r}; allowed={sorted(ALLOWED_STROKE_MODES)}")
        self.ink_rgb = _clamp_rgb(self.ink_rgb)
        self.width_px = float(np.clip(self.width_px, 0.15, 12.0))
        self.opacity = float(np.clip(self.opacity, 0.0, 1.0))
        self.min_salience = float(np.clip(self.min_salience, 0.0, 1.0))
        self.taper_in_p = float(np.clip(self.taper_in_p, 0.0, 80.0))
        self.taper_out_p = float(np.clip(self.taper_out_p, 0.0, 80.0))
        self.taper_power = float(np.clip(self.taper_power, 0.2, 3.0))
        self.min_taper_frac = float(np.clip(self.min_taper_frac, 0.02, 1.0))
        self.halo_width_px = float(np.clip(self.halo_width_px, 0.0, 10.0))
        self.overstroke_p = float(np.clip(self.overstroke_p, 0.0, 12.0))
        self.dry_brush_strength = float(np.clip(self.dry_brush_strength, 0.0, 1.0))
        self.tremor_amp_p = float(np.clip(self.tremor_amp_p, 0.0, 2.5))
        self.outward_shift_frac = float(np.clip(self.outward_shift_frac, -1.0, 1.0))
        self.dash_period_p = float(np.clip(self.dash_period_p, 1.5, 80.0))
        self.dash_duty = float(np.clip(self.dash_duty, 0.10, 0.95))
        self.stipple_spacing_p = float(np.clip(self.stipple_spacing_p, 0.8, 25.0))
        self.albedo_darken_factor = float(np.clip(self.albedo_darken_factor, 0.10, 1.0))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "ink_rgb": list(self.ink_rgb)}

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> LevelStrokeRule:
        allowed_keys = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        for k, v in doc.items():
            if k not in allowed_keys:
                raise ValueError(f"Unexpected LevelStrokeRule key: {k!r}")
            kwargs[k] = _clamp_rgb(v) if k == "ink_rgb" else v
        return cls(**kwargs)


@dataclass
class PersonalizedNPRStyleSpec:
    """Complete declarative specification of a personalized multi-level 3D NPR line style."""

    name: str
    title_zh: str
    subtitle_en: str
    underpaint_mode: str = "paper_grain"
    paper_rgb: tuple[float, float, float] = (0.975, 0.968, 0.948)
    paper_grain_strength: float = 0.030
    wash_saturation: float = 0.44
    wash_opacity: float = 0.36
    wash_edge_granulation: float = 0.24
    cel_bands: int = 3
    cel_shadow_warmth: float = 0.08
    light_azimuth_deg: float = -38.0
    light_elevation_deg: float = 42.0
    light_weight_gain: float = 0.28
    cavity_ao_gain: float = 0.30
    gravity_weight_gain: float = 0.16
    curvature_weight_gain: float = 0.20
    persp_scale_exp: float = 0.30
    aerial_fade_strength: float = 0.18
    tremor_wavelength_p: float = 18.0
    hysteresis_gap_p: float = 8.5
    coaxial_silhouette_fade: bool = True
    xray_occluded_canonical: bool = False
    xray_ink_rgb: tuple[float, float, float] = (0.45, 0.76, 0.96)
    xray_opacity: float = 0.32
    xray_width_px: float = 0.70
    level_rules: dict[str, LevelStrokeRule] = field(default_factory=dict)
    role_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    g4_indication_sparsity: float = 0.0

    expressive_mode: bool = False
    exact_vector_width: bool = False
    width_bounds_px: tuple[float, float] = (.28, 7.5)
    detail_kind_rules: dict[str, LevelStrokeRule] = field(default_factory=dict)
    xray_h12_structural: bool = False
    xray_min_confidence: float = .55
    xray_min_length_p: float = 10.
    xray_categories: tuple[str, ...] = ("EXTERIOR_SILHOUETTE", "OCCLUDING_CONTOUR", "SHARP_CREASE")

    render_mode: str = "legacy_h12"
    surface_paint_mode: str = "none"
    light_space: str = "camera"
    riso_ink_a_rgb: tuple[float, float, float] = (.91, .22, .19)
    riso_ink_b_rgb: tuple[float, float, float] = (.10, .21, .50)
    riso_offset_px: tuple[float, float] = (2.2, -1.6)
    noir_shadow_target_frac: float = .38
    cel_palette_colors: int = 7

    def effective_detail_kind_rule(self, physical_kind: str, fallback_category: str) -> LevelStrokeRule:
        base = self.level_rules[fallback_category]
        return self.detail_kind_rules.get(physical_kind, base) if base.draws_line else base

    def width_limits(self, rule, scale):
        lo, hi = self.width_bounds_px
        return (scale * min(hi, max(lo, rule.min_width_px or lo)),
                scale * max(lo, min(hi, rule.max_width_px or hi)))

    def __post_init__(self) -> None:
        if self.render_mode not in {"legacy_h12", "vector_strict", "raster_enhanced"}:
            raise ValueError("Invalid rendering mode")
        if self.surface_paint_mode not in {"none", "noir_shadow_mass", "sumi_soft_wash",
                                           "cel_flat_islands", "comic_halftone", "risograph_duotone", "arch_wash_v2"}:
            raise ValueError("Invalid surface paint mode")
        if self.light_space not in {"camera", "world"}:
            raise ValueError("Invalid light space")
        self.riso_ink_a_rgb = _clamp_rgb(self.riso_ink_a_rgb)
        self.riso_ink_b_rgb = _clamp_rgb(self.riso_ink_b_rgb)
        self.riso_offset_px = tuple(map(float, self.riso_offset_px))
        if len(self.riso_offset_px) != 2 or not np.isfinite(self.riso_offset_px).all():
            raise ValueError("Invalid plate offset")
        if not 0 < self.noir_shadow_target_frac < 1 or not (
                isinstance(self.cel_palette_colors, int) and 1 <= self.cel_palette_colors <= 64):
            raise ValueError("Invalid surface palette or shadow fraction")
        if set(self.detail_kind_rules) - {"geom_ridge", "geom_valley", "photo_groove", "photo_step"}:
            raise ValueError("Unknown physical detail kind")
        self.width_bounds_px = tuple(map(float, self.width_bounds_px))
        lo, hi = self.width_bounds_px
        if not 0 < lo <= hi < float("inf"):
            raise ValueError("Invalid width bounds")
        self.xray_categories = tuple(self.xray_categories)
        if set(self.xray_categories) - set(COLE_CATEGORIES) or not 0 <= self.xray_min_confidence <= 1 or not (
                0 <= self.xray_min_length_p < float("inf")):
            raise ValueError("Invalid X-ray selection")
        self.g4_indication_sparsity = float(np.clip(self.g4_indication_sparsity, 0.0, 1.0))
        if self.underpaint_mode not in ALLOWED_UNDERPAINT_MODES:
            raise ValueError(
                f"Unsupported underpaint_mode={self.underpaint_mode!r}; allowed={sorted(ALLOWED_UNDERPAINT_MODES)}"
            )
        self.paper_rgb = _clamp_rgb(self.paper_rgb)
        self.xray_ink_rgb = _clamp_rgb(self.xray_ink_rgb)
        self.paper_grain_strength = float(np.clip(self.paper_grain_strength, 0.0, 0.25))
        self.wash_saturation = float(np.clip(self.wash_saturation, 0.0, 1.5))
        self.wash_opacity = float(np.clip(self.wash_opacity, 0.0, 1.0))
        self.wash_edge_granulation = float(np.clip(self.wash_edge_granulation, 0.0, 1.0))
        self.cel_bands = int(np.clip(self.cel_bands, 2, 6))
        self.persp_scale_exp = float(np.clip(self.persp_scale_exp, 0.0, 0.70))
        self.light_weight_gain = float(np.clip(self.light_weight_gain, 0.0, 1.2))
        self.cavity_ao_gain = float(np.clip(self.cavity_ao_gain, 0.0, 1.2))
        self.gravity_weight_gain = float(np.clip(self.gravity_weight_gain, 0.0, 0.8))
        self.curvature_weight_gain = float(np.clip(self.curvature_weight_gain, 0.0, 1.5))
        self.aerial_fade_strength = float(np.clip(self.aerial_fade_strength, 0.0, 0.85))
        self.tremor_wavelength_p = float(np.clip(self.tremor_wavelength_p, 4.0, 80.0))
        self.hysteresis_gap_p = float(np.clip(self.hysteresis_gap_p, 0.0, 30.0))

        for cat in COLE_CATEGORIES:
            if cat not in self.level_rules:
                self.level_rules[cat] = LevelStrokeRule()

    @property
    def depth_width_exponent(self) -> float:
        """Perspective width exponent shared by projected and image-space strokes."""
        return self.persp_scale_exp

    def effective_rule_for_curve(self, cole_category: str, role: str = "PRIMARY") -> LevelStrokeRule:
        """Resolve effective stroke rule by applying optional canonical role overrides on top of level rule."""
        base = self.level_rules.get(cole_category, self.level_rules["SHARP_CREASE"])
        if not role or role not in self.role_overrides:
            return base
        ov = self.role_overrides[role]
        merged = base.to_dict()
        for k, v in ov.items():
            if k in merged:
                merged[k] = _clamp_rgb(v) if k == "ink_rgb" else v
        return LevelStrokeRule.from_dict(merged)

    def with_pure_line_paper(self, paper_mode: str = "paper_grain") -> PersonalizedNPRStyleSpec:
        """Return a pure-line variant (no SH surface color wash) on textured or clean paper."""
        if paper_mode not in {"clean_white", "paper_grain", "blueprint_dark"}:
            raise ValueError(f"paper_mode must be clean_white, paper_grain, or blueprint_dark; got {paper_mode!r}")
        cloned = copy.deepcopy(self)
        cloned.name = f"{self.name}_pure_line"
        cloned.underpaint_mode = paper_mode
        cloned.wash_opacity = 0.0
        cloned.surface_paint_mode = "none"
        # If converting a dark/cel style with white glints onto light paper, switch C6 to subtle stipple
        if paper_mode != "blueprint_dark":
            if sum(cloned.paper_rgb) / 3.0 < 0.50:
                cloned.paper_rgb = (0.975, 0.968, 0.948)
            c6 = cloned.level_rules["SHADING_DETAIL_LINE"]
            if c6.enabled and c6.color_mode == "white_glint":
                cloned.level_rules["SHADING_DETAIL_LINE"] = replace(
                    c6,
                    color_mode="fixed_ink",
                    stroke_mode="stipple",
                    ink_rgb=(0.25, 0.26, 0.30),
                    width_px=0.75,
                    opacity=0.65,
                )
        return cloned

    def with_layer_mixer(
        self,
        channel_overrides: dict[str, dict[str, Any]] | None = None,
        role_overrides: dict[str, dict[str, Any]] | None = None,
        **global_kwargs: Any,
    ) -> PersonalizedNPRStyleSpec:
        """6-Channel Layer Mixer interface: adjust per-level knobs (`enable`, `width_scale`,
        `ink_darkness`, `taper_strength`, `halo_px`, `stroke_mode`, or any `LevelStrokeRule` field)
        without re-running 3D reconstruction.
        """
        cloned = copy.deepcopy(self)
        for gk, gv in global_kwargs.items():
            if not hasattr(cloned, gk):
                raise ValueError(f"Unknown global style attribute: {gk!r}")
            setattr(cloned, gk, gv)

        if channel_overrides:
            for cat, knobs in channel_overrides.items():
                if cat not in COLE_CATEGORIES:
                    raise ValueError(f"Unknown Cole category in mixer: {cat!r}")
                rule_d = cloned.level_rules[cat].to_dict()
                for kk, kv in knobs.items():
                    if kk == "enable":
                        rule_d["enabled"] = bool(kv)
                    elif kk == "width_scale":
                        rule_d["width_px"] = float(rule_d["width_px"]) * float(kv)
                    elif kk == "ink_darkness":
                        dark = float(np.clip(kv, 0.0, 1.0))
                        base_rgb = np.asarray(rule_d["ink_rgb"], dtype=np.float64)
                        paper = np.asarray(cloned.paper_rgb, dtype=np.float64)
                        mixed = paper + dark * (base_rgb - paper)
                        rule_d["ink_rgb"] = [float(x) for x in np.clip(mixed, 0.0, 1.0)]
                    elif kk == "taper_strength":
                        ts = float(np.clip(kv, 0.0, 3.0))
                        rule_d["taper_in_p"] = float(rule_d["taper_in_p"]) * ts
                        rule_d["taper_out_p"] = float(rule_d["taper_out_p"]) * ts
                    elif kk == "halo_px":
                        rule_d["halo_width_px"] = float(kv)
                    elif kk in rule_d:
                        rule_d[kk] = kv
                    else:
                        raise ValueError(f"Unknown mixer knob {kk!r} for category {cat!r}")
                cloned.level_rules[cat] = LevelStrokeRule.from_dict(rule_d)

        if role_overrides:
            for r_key, r_dict in role_overrides.items():
                cur = dict(cloned.role_overrides.get(r_key, {}))
                cur.update(r_dict)
                cloned.role_overrides[r_key] = cur

        cloned.__post_init__()
        return cloned

    def to_dict(self) -> dict[str, Any]:
        return {
            "render_mode": self.render_mode,
            "surface_paint_mode": self.surface_paint_mode,
            "light_space": self.light_space,
            "riso_ink_a_rgb": list(self.riso_ink_a_rgb),
            "riso_ink_b_rgb": list(self.riso_ink_b_rgb),
            "riso_offset_px": list(self.riso_offset_px),
            "noir_shadow_target_frac": self.noir_shadow_target_frac,
            "cel_palette_colors": self.cel_palette_colors,
            "expressive_mode": self.expressive_mode,
            "exact_vector_width": self.exact_vector_width,
            "width_bounds_px": list(self.width_bounds_px),
            "detail_kind_rules": {k: v.to_dict() for k, v in self.detail_kind_rules.items()},
            "xray_h12_structural": self.xray_h12_structural,
            "xray_min_confidence": self.xray_min_confidence,
            "xray_min_length_p": self.xray_min_length_p,
            "xray_categories": list(self.xray_categories),
            "schema": "vec_spline3d_universal/npr_style_v1",
            "name": self.name,
            "title_zh": self.title_zh,
            "subtitle_en": self.subtitle_en,
            "g4_indication_sparsity": self.g4_indication_sparsity,
            "underpaint_mode": self.underpaint_mode,
            "paper_rgb": [float(x) for x in self.paper_rgb],
            "paper_grain_strength": float(self.paper_grain_strength),
            "wash_saturation": float(self.wash_saturation),
            "wash_opacity": float(self.wash_opacity),
            "wash_edge_granulation": float(self.wash_edge_granulation),
            "cel_bands": int(self.cel_bands),
            "cel_shadow_warmth": float(self.cel_shadow_warmth),
            "light_azimuth_deg": float(self.light_azimuth_deg),
            "light_elevation_deg": float(self.light_elevation_deg),
            "light_weight_gain": float(self.light_weight_gain),
            "cavity_ao_gain": float(self.cavity_ao_gain),
            "gravity_weight_gain": float(self.gravity_weight_gain),
            "curvature_weight_gain": float(self.curvature_weight_gain),
            "persp_scale_exp": float(self.persp_scale_exp),
            "aerial_fade_strength": float(self.aerial_fade_strength),
            "tremor_wavelength_p": float(self.tremor_wavelength_p),
            "hysteresis_gap_p": float(self.hysteresis_gap_p),
            "coaxial_silhouette_fade": bool(self.coaxial_silhouette_fade),
            "xray_occluded_canonical": bool(self.xray_occluded_canonical),
            "xray_ink_rgb": [float(x) for x in self.xray_ink_rgb],
            "xray_opacity": float(self.xray_opacity),
            "xray_width_px": float(self.xray_width_px),
            "level_rules": {k: self.level_rules[k].to_dict() for k in COLE_CATEGORIES},
            "role_overrides": copy.deepcopy(self.role_overrides),
        }

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> PersonalizedNPRStyleSpec:
        rules_raw = doc.get("level_rules", {})
        if not isinstance(rules_raw, dict):
            raise ValueError("level_rules must be a dictionary")
        rules = {k: LevelStrokeRule.from_dict(v) for k, v in rules_raw.items() if k in COLE_CATEGORIES}
        return cls(
            render_mode=doc.get("render_mode", cls.render_mode),
            surface_paint_mode=doc.get("surface_paint_mode", cls.surface_paint_mode),
            light_space=doc.get("light_space", cls.light_space),
            riso_ink_a_rgb=doc.get("riso_ink_a_rgb", cls.riso_ink_a_rgb),
            riso_ink_b_rgb=doc.get("riso_ink_b_rgb", cls.riso_ink_b_rgb),
            riso_offset_px=doc.get("riso_offset_px", cls.riso_offset_px),
            noir_shadow_target_frac=doc.get("noir_shadow_target_frac", cls.noir_shadow_target_frac),
            cel_palette_colors=doc.get("cel_palette_colors", cls.cel_palette_colors),
            expressive_mode=bool(doc.get("expressive_mode", False)),
            exact_vector_width=bool(doc.get("exact_vector_width", False)),
            width_bounds_px=doc.get("width_bounds_px", cls.width_bounds_px),
            detail_kind_rules={k: LevelStrokeRule.from_dict(v) for k, v in doc.get("detail_kind_rules", {}).items()},
            xray_h12_structural=bool(doc.get("xray_h12_structural", False)),
            xray_min_confidence=float(doc.get("xray_min_confidence", .55)),
            xray_min_length_p=float(doc.get("xray_min_length_p", 10.)),
            xray_categories=doc.get("xray_categories", cls.xray_categories),
            name=str(doc["name"]),
            title_zh=str(doc.get("title_zh", doc["name"])),
            subtitle_en=str(doc.get("subtitle_en", doc["name"])),
            g4_indication_sparsity=float(doc.get("g4_indication_sparsity", 0.0)),
            underpaint_mode=str(doc.get("underpaint_mode", "paper_grain")),
            paper_rgb=_clamp_rgb(doc.get("paper_rgb", (0.975, 0.968, 0.948))),
            paper_grain_strength=float(doc.get("paper_grain_strength", 0.03)),
            wash_saturation=float(doc.get("wash_saturation", 0.44)),
            wash_opacity=float(doc.get("wash_opacity", 0.36)),
            wash_edge_granulation=float(doc.get("wash_edge_granulation", 0.24)),
            cel_bands=int(doc.get("cel_bands", 3)),
            cel_shadow_warmth=float(doc.get("cel_shadow_warmth", 0.08)),
            light_azimuth_deg=float(doc.get("light_azimuth_deg", -38.0)),
            light_elevation_deg=float(doc.get("light_elevation_deg", 42.0)),
            light_weight_gain=float(doc.get("light_weight_gain", 0.28)),
            cavity_ao_gain=float(doc.get("cavity_ao_gain", 0.30)),
            gravity_weight_gain=float(doc.get("gravity_weight_gain", 0.16)),
            curvature_weight_gain=float(doc.get("curvature_weight_gain", 0.20)),
            persp_scale_exp=float(doc.get("persp_scale_exp", 0.30)),
            aerial_fade_strength=float(doc.get("aerial_fade_strength", 0.18)),
            tremor_wavelength_p=float(doc.get("tremor_wavelength_p", 18.0)),
            hysteresis_gap_p=float(doc.get("hysteresis_gap_p", 8.5)),
            coaxial_silhouette_fade=bool(doc.get("coaxial_silhouette_fade", True)),
            xray_occluded_canonical=bool(doc.get("xray_occluded_canonical", False)),
            xray_ink_rgb=_clamp_rgb(doc.get("xray_ink_rgb", (0.45, 0.76, 0.96))),
            xray_opacity=float(doc.get("xray_opacity", 0.32)),
            xray_width_px=float(doc.get("xray_width_px", 0.70)),
            level_rules=rules,
            role_overrides=dict(doc.get("role_overrides", {})),
        )

    def save_json(self, path: str | Path, allowed_root: str | Path | None = None) -> Path:
        out_path = (
            resolve_safe_path(path, allowed_roots=(Path(allowed_root),))
            if allowed_root is not None
            else resolve_safe_path(path)
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(f"{out_path.name}.tmp-{os.getpid()}")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        return out_path

    @classmethod
    def load_json(cls, path: str | Path, allowed_root: str | Path | None = None) -> PersonalizedNPRStyleSpec:
        in_path = (
            resolve_safe_path(path, allowed_roots=(Path(allowed_root),))
            if allowed_root is not None
            else resolve_safe_path(path)
        )
        if in_path.stat().st_size > 2 * 1024 * 1024:
            raise ValueError(f"Style JSON exceeds 2 MB limit: {in_path}")
        doc = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("Style JSON root must be an object")
        return cls.from_dict(doc)


def build_signature_npr_presets() -> dict[str, PersonalizedNPRStyleSpec]:
    """Construct the 5 signature multi-level NPR style presets."""
    presets: dict[str, PersonalizedNPRStyleSpec] = {}

    # 1. Architectural Pen & Watercolor Wash
    presets["arch_pen_wash"] = PersonalizedNPRStyleSpec(
        name="arch_pen_wash",
        g4_indication_sparsity=0.42,
        title_zh="建筑钢笔淡彩速写",
        subtitle_en="Arch Pen & Wash",
        underpaint_mode="watercolor_wash",
        paper_rgb=(0.982, 0.970, 0.944),
        paper_grain_strength=0.030,
        wash_saturation=1.22,
        wash_opacity=0.45,
        wash_edge_granulation=0.28,
        light_weight_gain=0.30,
        cavity_ao_gain=0.34,
        gravity_weight_gain=0.18,
        curvature_weight_gain=0.14,
        persp_scale_exp=0.32,
        aerial_fade_strength=0.22,
        tremor_wavelength_p=18.0,
        level_rules={
            "EXTERIOR_SILHOUETTE": LevelStrokeRule(
                enabled=True,
                width_px=2.35,
                opacity=0.96,
                ink_rgb=(0.11, 0.09, 0.08),
                taper_in_p=6.5,
                taper_out_p=8.5,
                min_taper_frac=0.22,
                halo_width_px=1.6,
                tremor_amp_p=0.12,
                outward_shift_frac=0.35,
            ),
            "OCCLUDING_CONTOUR": LevelStrokeRule(
                enabled=True,
                width_px=1.65,
                opacity=0.92,
                ink_rgb=(0.14, 0.12, 0.11),
                color_mode="aerial_ink",
                taper_in_p=6.0,
                taper_out_p=7.5,
                min_taper_frac=0.20,
                halo_width_px=2.2,
                tremor_amp_p=0.12,
            ),
            "SHARP_CREASE": LevelStrokeRule(
                enabled=True,
                width_px=1.22,
                opacity=0.88,
                ink_rgb=(0.16, 0.13, 0.12),
                color_mode="cavity_shaded",
                taper_in_p=4.5,
                taper_out_p=5.5,
                min_taper_frac=0.28,
                overstroke_p=1.8,
                tremor_amp_p=0.18,
            ),
            "RIDGE_VALLEY_SUGGESTIVE": LevelStrokeRule(
                enabled=True,
                width_px=0.86,
                opacity=0.68,
                ink_rgb=(0.24, 0.20, 0.18),
                stroke_mode="dry_brush",
                dry_brush_strength=0.32,
                taper_in_p=10.0,
                taper_out_p=11.0,
                min_taper_frac=0.10,
            ),
            "MATERIAL_ALBEDO_EDGE": LevelStrokeRule(
                enabled=True,
                width_px=0.68,
                opacity=0.78,
                ink_rgb=(0.28, 0.22, 0.19),
                color_mode="self_albedo",
                albedo_darken_factor=0.46,
                taper_in_p=3.5,
                taper_out_p=3.5,
                min_taper_frac=0.35,
                overstroke_p=0.0,
            ),
            "SHADING_DETAIL_LINE": LevelStrokeRule(enabled=False),
        },
        role_overrides={
            "CANONICAL_RECTANGLE_EDGE": {"width_px": 1.30, "overstroke_p": 1.9, "tremor_amp_p": 0.15},
            "CANONICAL_WINDOW_MUNTIN": {
                "width_px": 0.62,
                "overstroke_p": 0.0,
                "tremor_amp_p": 0.05,
                "opacity": 0.76,
            },
        },
    )

    # 2. Eastern Baimiao & Orchid-Leaf Dry-Brush Ink
    presets["eastern_baimiao_ink"] = PersonalizedNPRStyleSpec(
        name="eastern_baimiao_ink",
        g4_indication_sparsity=0.55,
        title_zh="东方白描·兰叶铁线描",
        subtitle_en="Eastern Baimiao Ink",
        underpaint_mode="watercolor_wash",
        paper_rgb=(0.968, 0.946, 0.896),
        paper_grain_strength=0.040,
        wash_saturation=0.18,
        wash_opacity=0.15,
        wash_edge_granulation=0.18,
        light_weight_gain=0.34,
        cavity_ao_gain=0.28,
        gravity_weight_gain=0.22,
        curvature_weight_gain=0.65,
        persp_scale_exp=0.34,
        aerial_fade_strength=0.32,
        level_rules={
            "EXTERIOR_SILHOUETTE": LevelStrokeRule(
                enabled=True,
                width_px=2.50,
                opacity=0.97,
                ink_rgb=(0.07, 0.07, 0.08),
                stroke_mode="calligraphy",
                taper_in_p=11.0,
                taper_out_p=14.0,
                taper_power=0.85,
                min_taper_frac=0.10,
                halo_width_px=1.8,
                outward_shift_frac=0.35,
            ),
            "OCCLUDING_CONTOUR": LevelStrokeRule(
                enabled=True,
                width_px=1.72,
                opacity=0.92,
                ink_rgb=(0.10, 0.10, 0.12),
                color_mode="aerial_ink",
                stroke_mode="calligraphy",
                taper_in_p=9.0,
                taper_out_p=12.0,
                taper_power=0.85,
                min_taper_frac=0.12,
                halo_width_px=2.4,
            ),
            "SHARP_CREASE": LevelStrokeRule(
                enabled=True,
                width_px=1.25,
                opacity=0.88,
                ink_rgb=(0.13, 0.13, 0.14),
                color_mode="cavity_shaded",
                stroke_mode="calligraphy",
                taper_in_p=7.0,
                taper_out_p=9.0,
                min_taper_frac=0.15,
            ),
            "RIDGE_VALLEY_SUGGESTIVE": LevelStrokeRule(
                enabled=True,
                width_px=1.06,
                opacity=0.80,
                ink_rgb=(0.18, 0.17, 0.16),
                stroke_mode="dry_brush",
                dry_brush_strength=0.58,
                taper_in_p=12.0,
                taper_out_p=14.0,
                min_taper_frac=0.08,
            ),
            "MATERIAL_ALBEDO_EDGE": LevelStrokeRule(
                enabled=True,
                width_px=0.62,
                opacity=0.64,
                ink_rgb=(0.28, 0.26, 0.23),
                stroke_mode="calligraphy",
                taper_in_p=8.0,
                taper_out_p=8.0,
                min_taper_frac=0.14,
            ),
            "SHADING_DETAIL_LINE": LevelStrokeRule(enabled=False),
        },
        role_overrides={
            "CANONICAL_COAXIAL_ARC": {
                "stroke_mode": "dry_brush",
                "dry_brush_strength": 0.62,
                "width_px": 1.12,
                "opacity": 0.84,
            },
        },
    )

    # 3. European Ligne Claire & 3-Band Cel Illustration
    presets["ligne_claire_cel"] = PersonalizedNPRStyleSpec(
        name="ligne_claire_cel",
        g4_indication_sparsity=0.48,
        title_zh="欧式清线赛璐珞插画",
        subtitle_en="Ligne Claire & Cel",
        underpaint_mode="cel_3band",
        paper_rgb=(0.985, 0.982, 0.972),
        paper_grain_strength=0.008,
        cel_bands=3,
        cel_shadow_warmth=0.10,
        light_weight_gain=0.12,
        cavity_ao_gain=0.18,
        gravity_weight_gain=0.08,
        curvature_weight_gain=0.05,
        persp_scale_exp=0.22,
        aerial_fade_strength=0.06,
        level_rules={
            "EXTERIOR_SILHOUETTE": LevelStrokeRule(
                enabled=True,
                width_px=2.30,
                opacity=0.99,
                ink_rgb=(0.06, 0.07, 0.10),
                taper_in_p=3.0,
                taper_out_p=3.0,
                min_taper_frac=0.48,
                outward_shift_frac=0.35,
            ),
            "OCCLUDING_CONTOUR": LevelStrokeRule(
                enabled=True,
                width_px=1.58,
                opacity=0.98,
                ink_rgb=(0.08, 0.09, 0.13),
                taper_in_p=3.0,
                taper_out_p=3.0,
                min_taper_frac=0.45,
                halo_width_px=0.9,
            ),
            "SHARP_CREASE": LevelStrokeRule(
                enabled=True,
                width_px=1.18,
                opacity=0.95,
                ink_rgb=(0.10, 0.11, 0.15),
                color_mode="cavity_shaded",
                taper_in_p=2.5,
                taper_out_p=2.5,
                min_taper_frac=0.50,
            ),
            "RIDGE_VALLEY_SUGGESTIVE": LevelStrokeRule(
                enabled=True,
                min_salience=0.56,
                width_px=0.84,
                opacity=0.76,
                ink_rgb=(0.15, 0.16, 0.21),
                taper_in_p=7.0,
                taper_out_p=7.0,
                min_taper_frac=0.20,
            ),
            "MATERIAL_ALBEDO_EDGE": LevelStrokeRule(
                enabled=True,
                width_px=0.72,
                opacity=0.86,
                color_mode="self_albedo",
                albedo_darken_factor=0.42,
                taper_in_p=2.0,
                taper_out_p=2.0,
                min_taper_frac=0.55,
            ),
            "SHADING_DETAIL_LINE": LevelStrokeRule(
                enabled=True,
                width_px=1.10,
                opacity=0.86,
                ink_rgb=(0.99, 0.99, 1.00),
                color_mode="white_glint",
                stroke_mode="glint",
                taper_in_p=8.0,
                taper_out_p=8.0,
                min_taper_frac=0.12,
            ),
        },
    )

    # 4. Scientific Copperplate & 3D Stipple Engraving
    presets["scientific_stipple_engraving"] = PersonalizedNPRStyleSpec(
        name="scientific_stipple_engraving",
        g4_indication_sparsity=0.25,
        title_zh="科学博物志铜版点彩",
        subtitle_en="Copperplate & 3D Stipple",
        underpaint_mode="paper_grain",
        paper_rgb=(0.972, 0.966, 0.946),
        paper_grain_strength=0.024,
        light_weight_gain=0.26,
        cavity_ao_gain=0.32,
        gravity_weight_gain=0.14,
        curvature_weight_gain=0.08,
        persp_scale_exp=0.28,
        aerial_fade_strength=0.16,
        level_rules={
            "EXTERIOR_SILHOUETTE": LevelStrokeRule(
                enabled=True,
                width_px=2.12,
                opacity=0.97,
                ink_rgb=(0.10, 0.11, 0.14),
                taper_in_p=5.0,
                taper_out_p=6.0,
                min_taper_frac=0.25,
                halo_width_px=1.8,
                outward_shift_frac=0.35,
            ),
            "OCCLUDING_CONTOUR": LevelStrokeRule(
                enabled=True,
                width_px=1.45,
                opacity=0.94,
                ink_rgb=(0.13, 0.14, 0.18),
                color_mode="aerial_ink",
                taper_in_p=5.0,
                taper_out_p=6.0,
                min_taper_frac=0.22,
                halo_width_px=2.2,
            ),
            "SHARP_CREASE": LevelStrokeRule(
                enabled=True,
                width_px=1.05,
                opacity=0.90,
                ink_rgb=(0.16, 0.17, 0.21),
                color_mode="cavity_shaded",
                taper_in_p=4.0,
                taper_out_p=4.5,
                min_taper_frac=0.30,
            ),
            "RIDGE_VALLEY_SUGGESTIVE": LevelStrokeRule(
                enabled=True,
                width_px=0.78,
                opacity=0.80,
                ink_rgb=(0.22, 0.23, 0.27),
                taper_in_p=9.0,
                taper_out_p=9.0,
                min_taper_frac=0.14,
            ),
            "MATERIAL_ALBEDO_EDGE": LevelStrokeRule(
                enabled=True,
                width_px=0.58,
                opacity=0.78,
                color_mode="self_albedo",
                albedo_darken_factor=0.45,
                taper_in_p=3.5,
                taper_out_p=3.5,
                min_taper_frac=0.35,
            ),
            "SHADING_DETAIL_LINE": LevelStrokeRule(
                enabled=True,
                width_px=0.86,
                opacity=0.80,
                ink_rgb=(0.17, 0.18, 0.22),
                stroke_mode="stipple",
                stipple_spacing_p=2.7,
                taper_in_p=4.0,
                taper_out_p=4.0,
                min_taper_frac=0.40,
            ),
        },
    )

    # 5. Technical ISO CAD Blueprint & X-Ray Canonical Analysis
    def drop():
        return LevelStrokeRule(enabled=False, action="DROP")

    presets["minimal_graphic"] = PersonalizedNPRStyleSpec(
        name="minimal_graphic", title_zh="01 极简图形轮廓", subtitle_en="Minimal Graphic",
        render_mode="vector_strict", expressive_mode=True, exact_vector_width=True, width_bounds_px=(.35, 11.5),
        paper_rgb=(.988, .985, .978), paper_grain_strength=.008,
        light_weight_gain=.06, gravity_weight_gain=.03, curvature_weight_gain=.05,
        cavity_ao_gain=.08, persp_scale_exp=.10, aerial_fade_strength=0.,
        level_rules={
            "EXTERIOR_SILHOUETTE": LevelStrokeRule(
                width_px=7.4, min_width_px=2.2, max_width_px=10.5, opacity=.99,
                ink_rgb=(.05, .05, .06), outward_shift_frac=.72, hole_width_scale=.52),
            "OCCLUDING_CONTOUR": LevelStrokeRule(
                width_px=2., min_width_px=1.1, max_width_px=2.8, opacity=.94,
                ink_rgb=(.08, .08, .10), halo_width_px=1.8, min_chain_length_px=14.),
            "SHARP_CREASE": LevelStrokeRule(
                width_px=1.15, min_width_px=.65, max_width_px=1.75, opacity=.82,
                ink_rgb=(.14, .14, .16), min_salience=.72, min_chain_length_px=22., isolation_boost=.35),
            "RIDGE_VALLEY_SUGGESTIVE": drop(), "MATERIAL_ALBEDO_EDGE": drop(), "SHADING_DETAIL_LINE": drop(),
        },
        detail_kind_rules={
            "geom_valley": LevelStrokeRule(width_px=1.05, opacity=.74, min_salience=.74, min_chain_length_px=24.),
            "geom_ridge": LevelStrokeRule(width_px=1.12, opacity=.82, min_salience=.80, min_chain_length_px=26.),
            "photo_groove": drop(), "photo_step": drop(),
        },
    )
    presets["technical_cad_xray"] = PersonalizedNPRStyleSpec(
        name="technical_cad_xray", title_zh="07 工程蓝图透视", subtitle_en="ISO Blueprint & X-Ray",
        render_mode="vector_strict", expressive_mode=True, exact_vector_width=True, g4_indication_sparsity=.55,
        underpaint_mode="blueprint_dark", paper_rgb=(.055, .115, .215), paper_grain_strength=.012,
        light_weight_gain=0., cavity_ao_gain=0., gravity_weight_gain=0., curvature_weight_gain=0.,
        persp_scale_exp=.15, aerial_fade_strength=.08,
        xray_occluded_canonical=True, xray_h12_structural=True, xray_min_confidence=.52, xray_min_length_p=12.,
        xray_ink_rgb=(.44, .80, 1.), xray_opacity=.38, xray_width_px=.85,
        level_rules={
            "EXTERIOR_SILHOUETTE": LevelStrokeRule(
                width_px=2.35, opacity=.99, ink_rgb=(.94, .98, 1.), outward_shift_frac=.45, hole_width_scale=.72),
            "OCCLUDING_CONTOUR": LevelStrokeRule(width_px=1.35, ink_rgb=(.76, .92, 1.), halo_width_px=1.5),
            "SHARP_CREASE": LevelStrokeRule(width_px=.95, ink_rgb=(.58, .84, .99)),
            "RIDGE_VALLEY_SUGGESTIVE": LevelStrokeRule(
                width_px=.65, opacity=.68, min_salience=.50, ink_rgb=(.40, .72, .94)),
            "MATERIAL_ALBEDO_EDGE": LevelStrokeRule(
                width_px=.62, opacity=.76, min_salience=.45, ink_rgb=(.96, .83, .42)),
            "SHADING_DETAIL_LINE": drop(),
        },
        detail_kind_rules={
            "geom_ridge": LevelStrokeRule(width_px=.85, ink_rgb=(.60, .86, 1.), min_taper_frac=.65),
            "geom_valley": LevelStrokeRule(width_px=.85, ink_rgb=(.60, .86, 1.), min_taper_frac=.65),
            "photo_groove": LevelStrokeRule(width_px=.72, ink_rgb=(.46, .77, .95), min_taper_frac=.65),
            "photo_step": LevelStrokeRule(width_px=.55, ink_rgb=(.95, .82, .42), min_salience=.58, min_taper_frac=.70),
        },
        role_overrides={
            "CANONICAL_COAXIAL_ARC": {"ink_rgb": (1.00, 0.78, 0.32), "width_px": 0.94, "opacity": 0.92},
            "CANONICAL_CIRCLE_ARC": {"ink_rgb": (1.00, 0.78, 0.32), "width_px": 0.98, "opacity": 0.94},
            "CANONICAL_RECTANGLE_EDGE": {"ink_rgb": (0.58, 0.96, 0.78), "width_px": 1.12, "opacity": 0.95},
            "CANONICAL_WINDOW_MUNTIN": {"ink_rgb": (0.96, 0.84, 0.44), "width_px": 0.58, "opacity": 0.86},
        },
    )

    presets.update(_graphic_presets())
    return presets


def _graphic_presets():
    presets = {}

    def pen(width, ink, **kwargs):
        return LevelStrokeRule(width_px=width, ink_rgb=ink, **kwargs)

    def drop():
        return LevelStrokeRule(enabled=False, action="DROP")

    def register(name, zh, en, mode, paper, limits, rules, **kwargs):
        levels = dict(zip(COLE_CATEGORIES, [*rules, drop()]))
        details = dict(geom_valley=rules[2], geom_ridge=rules[2], photo_groove=rules[2], photo_step=rules[4])
        details.update(kwargs.pop("details", {}))
        presets[name] = PersonalizedNPRStyleSpec(
            name, zh, en, underpaint_mode="clean_white", paper_rgb=paper, paper_grain_strength=0.,
            render_mode="vector_strict", surface_paint_mode=mode, expressive_mode=True,
            exact_vector_width=True, width_bounds_px=limits, aerial_fade_strength=0.,
            level_rules=levels, detail_kind_rules={k: copy.deepcopy(v) for k, v in details.items()}, **kwargs)

    black = (.04, .04, .05)
    register("noir_ink", "02 黑白版画", "Noir Ink", "noir_shadow_mass",
             (.985, .980, .968), (.35, 9.5), [
                 pen(5.6, black, outward_shift_frac=.65, hole_width_scale=.55, opacity=1.),
                 pen(2.6, black, halo_width_px=1.8, min_chain_length_px=6.),
                 pen(2.2, black, min_chain_length_px=5.),
                 pen(1.2, black, min_salience=.68), drop()],
             light_azimuth_deg=-58., light_elevation_deg=26.,
             details=dict(geom_ridge=pen(1.45, black, action="CONVERT_TO_HIGHLIGHT"),
                          photo_groove=drop()))

    comic = (.06, .06, .08)
    register("american_comic_halftone", "03 美漫波点阴影", "American Comic Halftone", "comic_halftone",
             (.980, .970, .938), (.45, 7.2), [
                 pen(4.4, black, min_width_px=1.6, max_width_px=6.8, outward_shift_frac=.60,
                     hole_width_scale=.58, opacity=1.),
                 pen(2.2, (.05, .05, .06)),
                 pen(1.35, comic),
                 pen(1.15, comic, min_salience=.52, opacity=.86),
                 pen(.95, comic, min_salience=.44, opacity=.88)],
             cel_palette_colors=8, light_azimuth_deg=-48., light_elevation_deg=34.,
             light_weight_gain=.48, cavity_ao_gain=.42, curvature_weight_gain=.34,
             details=dict(geom_ridge=pen(1.05, comic, action="CONVERT_TO_HIGHLIGHT"),
                          photo_step=pen(.85, comic, min_salience=.46, opacity=.88)))

    def brush(width, **kwargs):
        return pen(width, black, stroke_mode="calligraphy", dry_brush_strength=.74, **kwargs)

    register("sumi_e_brush", "03 水墨写意", "Sumi-e Brush", "sumi_soft_wash",
             (.962, .942, .896), (.30, 8.8), [
                 brush(6.6, outward_shift_frac=.45, hole_width_scale=.55),
                 brush(4.2, min_chain_length_px=16.),
                 brush(2.4, min_chain_length_px=18.),
                 brush(1.9, opacity=.78, min_salience=.48, min_chain_length_px=20.),
                 brush(.95, opacity=.42, min_salience=.78, min_chain_length_px=24.)],
             details=dict(photo_step=drop(), photo_groove=brush(1.9, min_salience=.78, min_chain_length_px=24.)))

    def clear(width, **kwargs):
        return pen(width, (.09, .09, .12), taper_in_p=0., taper_out_p=0., min_taper_frac=1., **kwargs)

    register("ligne_claire_flat", "04 清线平涂", "Ligne Claire", "cel_flat_islands",
             (.984, .978, .960), (.55, 3.), [
                 clear(2.10, outward_shift_frac=.35), clear(1.65), clear(1.15),
                 clear(.85, min_salience=.62), clear(.85, min_salience=.42)],
             light_weight_gain=.04, curvature_weight_gain=.04, cavity_ao_gain=.04,
             gravity_weight_gain=.02, persp_scale_exp=0.)

    blue = PersonalizedNPRStyleSpec.riso_ink_b_rgb
    register("swiss_risograph", "06 双色丝网海报", "Swiss Risograph", "risograph_duotone",
             (.972, .954, .908), (.50, 6.2), [
                 pen(4.2, blue, outward_shift_frac=.58, hole_width_scale=.60),
                 pen(1.95, blue, min_chain_length_px=12.),
                 pen(1.30, blue, min_salience=.60, min_chain_length_px=16.), drop(),
                 pen(1., blue, action="CONVERT_TO_FILL_BOUNDARY")],
             details=dict(photo_groove=drop()))

    sepia = (.15, .11, .09)
    register("arch_pen_wash_v2", "08 建筑淡彩升级", "Arch Pen & Wash v2", "arch_wash_v2",
             (.975, .966, .942), (.38, 5.2), [
                 pen(3.4, sepia, outward_shift_frac=.50, hole_width_scale=.65),
                 pen(1.75, sepia), pen(1.10, sepia, overstroke_p=4.5),
                 pen(.78, sepia, min_salience=.55, opacity=.72),
                 pen(.68, (.24, .16, .10), min_salience=.46, color_mode="self_albedo")],
             wash_saturation=1.05, wash_opacity=.62, g4_indication_sparsity=.45)
    return presets


H13_PORTFOLIO_PRESET_ORDER = (
    "minimal_graphic", "noir_ink", "american_comic_halftone", "ligne_claire_flat",
    "swiss_risograph", "technical_cad_xray", "arch_pen_wash_v2",
)


SIGNATURE_NPR_PRESET_ORDER: tuple[str, ...] = (
    "arch_pen_wash",
    "eastern_baimiao_ink",
    "ligne_claire_cel",
    "scientific_stipple_engraving",
    "technical_cad_xray",
)

H13_SHOWCASE_PRESET_ORDER = ("minimal_graphic", "technical_cad_xray")

SIGNATURE_NPR_PRESETS: dict[str, PersonalizedNPRStyleSpec] = build_signature_npr_presets()


def get_npr_style_preset(name: str) -> PersonalizedNPRStyleSpec:
    """Return a deep copy of a named signature NPR preset."""
    name = {"engraving_stipple": "scientific_stipple_engraving", "blueprint_xray": "technical_cad_xray",
            "comic_halftone": "american_comic_halftone", "american_comic": "american_comic_halftone"}.get(name, name)
    if name not in SIGNATURE_NPR_PRESETS:
        raise KeyError(f"Unknown NPR preset {name!r}; choose from {SIGNATURE_NPR_PRESET_ORDER}")
    return copy.deepcopy(SIGNATURE_NPR_PRESETS[name])


def calibrate_style_from_reference_image(
    reference_input: str | Path | np.ndarray,
    *,
    base_preset: str = "arch_pen_wash",
    style_name: str = "calibrated_custom",
    allowed_root: str | Path | None = None,
) -> tuple[PersonalizedNPRStyleSpec, dict[str, Any]]:
    """1-Shot Style Calibration: invert stroke width quantiles, taper profile, ink chromaticity,
    and paper tone from any single 2D hand-drawn reference illustration.

    Zero test-view leakage: accepts only a user-supplied style exemplar (file or array).
    """
    if isinstance(reference_input, (str, Path)):
        ref_path = (
            resolve_safe_path(reference_input, allowed_roots=(Path(allowed_root),))
            if allowed_root is not None
            else resolve_safe_path(reference_input)
        )
        if ref_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported reference image extension: {ref_path.suffix!r}")
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference image does not exist: {ref_path}")
        if ref_path.stat().st_size > MAX_REFERENCE_IMAGE_BYTES:
            raise ValueError(f"Reference image exceeds {MAX_REFERENCE_IMAGE_BYTES} byte limit: {ref_path}")
        bgr = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode reference image: {ref_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    else:
        arr = np.asarray(reference_input)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB reference image array, got shape={arr.shape}")
        rgb = arr.astype(np.float64) / 255.0 if arr.dtype == np.uint8 else np.clip(arr.astype(np.float64), 0.0, 1.0)

    h, w, _ = rgb.shape
    if h < 16 or w < 16:
        raise ValueError(f"Reference image too small ({w}x{h}) for stroke calibration")

    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    med_lum = float(np.median(lum))
    dark_canvas = med_lum < 0.38

    # Extract background paper RGB & foreground ink contrast map
    if dark_canvas:
        bg_mask = lum <= float(np.percentile(lum, 25.0))
        paper_rgb = _clamp_rgb(np.median(rgb[bg_mask], axis=0))
        blur = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), sigmaX=7.0)
        contrast = np.maximum(0.0, lum - blur)
        thr = max(0.08, float(np.percentile(contrast, 90.0)) * 0.55)
        stroke_mask = (contrast >= thr) & (lum > med_lum + 0.12)
    else:
        bg_mask = lum >= float(np.percentile(lum, 75.0))
        paper_rgb = _clamp_rgb(np.median(rgb[bg_mask], axis=0))
        blur = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), sigmaX=7.0)
        contrast = np.maximum(0.0, blur - lum)
        thr = max(0.08, float(np.percentile(contrast, 90.0)) * 0.55)
        stroke_mask = (contrast >= thr) & (lum < med_lum - 0.10)

    if int(np.sum(stroke_mask)) < 24:
        # Fallback Otsu threshold if drawing is ultra-sparse
        u8 = np.clip(lum * 255.0, 0.0, 255.0).astype(np.uint8)
        _, otsu = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        stroke_mask = (otsu > 0) if dark_canvas else (otsu == 0)

    stroke_coverage = float(np.mean(stroke_mask))
    if np.any(stroke_mask):
        stroke_pixels = rgb[stroke_mask]
        stroke_lums = lum[stroke_mask]
        q_idx = stroke_lums >= np.percentile(stroke_lums, 75.0) if dark_canvas else stroke_lums <= np.percentile(stroke_lums, 25.0)
        ink_rgb = _clamp_rgb(np.median(stroke_pixels[q_idx], axis=0))
        edt = distance_transform_edt(stroke_mask)
        local_max = (edt > 0.45) & (edt >= maximum_filter(edt, size=3) - 1e-4)
        half_widths = edt[local_max] if np.any(local_max) else edt[stroke_mask]
        # Compensate for AA fringe (+0.85px) and normalize high-res (>800px) scans without inflating small crops
        ref_scale = min(1.0, 800.0 / max(float(max(h, w)), 1.0))
        full_widths = np.clip((2.0 * half_widths - 0.85) * ref_scale, 0.42, 3.40)
        w_p15, w_p35, w_p55, w_p75, w_p90 = [
            float(np.percentile(full_widths, q)) for q in (15.0, 35.0, 55.0, 75.0, 90.0)
        ]
        width_cv = float(np.std(full_widths) / max(float(np.mean(full_widths)), 1e-4))
    else:
        ink_rgb = (0.92, 0.96, 1.0) if dark_canvas else (0.10, 0.10, 0.12)
        w_p15, w_p35, w_p55, w_p75, w_p90 = 0.60, 0.85, 1.18, 1.60, 2.25
        width_cv = 0.25

    spec = get_npr_style_preset("technical_cad_xray" if dark_canvas else base_preset)
    spec.name = style_name
    spec.title_zh = f"参考图校准风格 ({style_name})"
    spec.subtitle_en = f"1-Shot Calibrated ({base_preset})"
    spec.paper_rgb = paper_rgb
    if dark_canvas:
        spec.underpaint_mode = "blueprint_dark"
    else:
        # Detect whether background has chromatic wash vs neutral paper
        bg_sat = float(np.max(rgb[bg_mask], axis=1).mean() - np.min(rgb[bg_mask], axis=1).mean()) if np.any(bg_mask) else 0.0
        spec.underpaint_mode = "watercolor_wash" if bg_sat > 0.085 else "paper_grain"

    calligraphic = width_cv > 0.42
    taper_base = float(np.clip(4.0 + 14.0 * width_cv, 2.5, 15.0))
    spec.curvature_weight_gain = float(np.clip(0.10 + 0.70 * max(0.0, width_cv - 0.20), 0.05, 0.75))

    level_widths = {
        "EXTERIOR_SILHOUETTE": max(w_p90, 1.15),
        "OCCLUDING_CONTOUR": max(w_p75, 0.90),
        "SHARP_CREASE": max(w_p55, 0.72),
        "RIDGE_VALLEY_SUGGESTIVE": max(w_p35, 0.55),
        "MATERIAL_ALBEDO_EDGE": min(max(w_p15, 0.45), 0.65 * max(w_p90, 1.15)),
    }
    for cat, w_val in level_widths.items():
        r = spec.level_rules[cat]
        new_mode = "calligraphy" if (calligraphic and r.stroke_mode == "solid") else r.stroke_mode
        spec.level_rules[cat] = replace(
            r,
            width_px=float(w_val),
            ink_rgb=ink_rgb if r.color_mode != "self_albedo" else r.ink_rgb,
            stroke_mode=new_mode,
            taper_in_p=taper_base if cat != "MATERIAL_ALBEDO_EDGE" else 0.5 * taper_base,
            taper_out_p=1.15 * taper_base if cat != "MATERIAL_ALBEDO_EDGE" else 0.5 * taper_base,
        )

    # Enable C6 stipple only if reference has high stroke density (> 9%)
    if not dark_canvas:
        spec.level_rules["SHADING_DETAIL_LINE"] = replace(
            spec.level_rules["SHADING_DETAIL_LINE"],
            enabled=bool(stroke_coverage > 0.09),
            stroke_mode="stipple",
            color_mode="fixed_ink",
            ink_rgb=ink_rgb,
            width_px=max(0.55, 0.75 * w_p15),
            opacity=0.72,
        )

    diagnostics = {
        "dark_canvas": bool(dark_canvas),
        "paper_rgb": list(paper_rgb),
        "ink_rgb": list(ink_rgb),
        "stroke_coverage": round(stroke_coverage, 5),
        "width_quantiles_px": {
            "p15": round(w_p15, 3),
            "p35": round(w_p35, 3),
            "p55": round(w_p55, 3),
            "p75": round(w_p75, 3),
            "p90": round(w_p90, 3),
        },
        "width_cv": round(width_cv, 4),
        "calligraphic_detected": bool(calligraphic),
    }
    return spec, diagnostics
