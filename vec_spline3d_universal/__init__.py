"""Universal scene-agnostic 3D parametric curve-network reconstruction package."""

from .radegs_backend import (
    IS_NATIVE_RADEGS,
    GaussianRasterizationSettings,
    GaussianRasterizer,
    RaDeGeometryBuffer,
    RaDeGSSurfaceModel,
)
from .cole_line_taxonomy import (
    ARTIST_STYLE_PRESETS,
    classify_cole_line_categories,
    resolve_artist_filter,
)
from .progressive_level_consolidator import (
    LEVEL_SPECS,
    consolidate_network_by_cole_levels,
)
from .npr_style_spec import (
    H13_SHOWCASE_PRESET_ORDER,
    SIGNATURE_NPR_PRESET_ORDER,
    H13_PORTFOLIO_PRESET_ORDER,
    SIGNATURE_NPR_PRESETS,
    LevelStrokeRule,
    PersonalizedNPRStyleSpec,
    calibrate_style_from_reference_image,
    get_npr_style_preset,
)
from .surface_paint_plan import NPRCompositionPlan, SurfacePaintPlan, VectorHalftoneSpec, VectorPolygonShape
from .npr_stroke_physics import (
    NetworkSurfaceCues,
    StippleDot2D,
    StrokeChain3D,
    ViewStrokePlan,
    VisibleStrokeRibbon,
    assemble_stroke_chains,
    compute_hysteresis_visibility,
    evaluate_view_stroke_plan,
    precompute_network_surface_cues,
)
from .npr_layered_renderer import (
    PersonalizedNPRSceneSession,
    export_layered_npr_svg,
    render_personalized_npr_from_plan,
    render_surface_underpainting,
)
from .schema import (
    COLE_CATEGORIES,
    COLE_CATEGORY_COLORS,
    CurveNetwork3D,
    GeometricCarrierSpec,
    JunctionNode,
    ParametricCurvePrimitive,
    RibbonGeometry,
    resolve_safe_path,
)

__all__ = [
    "IS_NATIVE_RADEGS",
    "GaussianRasterizationSettings",
    "GaussianRasterizer",
    "RaDeGeometryBuffer",
    "RaDeGSSurfaceModel",
    "ARTIST_STYLE_PRESETS",
    "COLE_CATEGORIES",
    "COLE_CATEGORY_COLORS",
    "classify_cole_line_categories",
    "resolve_artist_filter",
    "CurveNetwork3D",
    "GeometricCarrierSpec",
    "JunctionNode",
    "ParametricCurvePrimitive",
    "RibbonGeometry",
    "resolve_safe_path",
]
