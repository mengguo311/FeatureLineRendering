"""Curve-first B-Rep perception on calibrated Gaussian splats."""

from .schema_and_io import (
    BRepConfig,
    BRepUnifiedGraph,
    BranchingStemGraph,
    UnifiedAnchorBundle,
    PetioleAttachment,
    stabilize_ply_parameters,
    ARCHETYPES,
    GaussianCloud,
    CalibratedView,
    ObjectSpaceCurve,
    GeometricEntity,
    SharedCreaseEdge,
    BRepEntityGraph,
    save_brep_graph,
    load_brep_graph,
    load_gaussian_ply,
    save_gaussian_ply,
)
from .edge_roles import disentangle_object_space_edges
from .entity_perceiver import perceive_brep_entities
from .line_asset_refiner import (
    LineAsset,
    refine_3d_line_assets,
    synthesize_curves_from_entities,
    save_line_assets,
    load_line_assets,
)
