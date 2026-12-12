"""Refit a unified stem entity against quarantined source-frame training views."""

import numpy as np

from .scene_loader import StemView
from .schema_and_io import BranchingStemGraph, require_camera_split
from .stem.centerline_radius_opt import optimize_centerlines_and_radii
from .stem.geometry import limbs
from .stem.occlusion_bridger import bridge_occluded_stem_gaps, clear
from .stem.skeleton_consolidator import consolidate_coaxial_stem_graph, refresh_bindings


def fit_stem_forest(source, train_views, *, cloud=None, bridge_config=None):
    """Refit published evidence, or obtain missing physical samples from its bound cloud."""
    require_camera_split(train_views, "train")
    views = [StemView.from_source(v, source) for v in train_views]
    model = source.model()
    edges = model["edge_nodes"]
    model["edge_rest_xyz"] = source.node_xyz[edges]
    if "surface_xyz" not in model:
        if cloud is None:
            raise ValueError("Supply the source cloud to recover bound surface samples")
        model["surface_xyz"] = (
            (cloud.means[source.surface_ids] - source.source_origin)
            @ source.source_to_canonical_rotation.T
            * source.normalization_scale
        )
    if "edge_path_id" not in model:
        model.update(
            edge_path_id=np.empty(len(edges), int),
            edge_link_id=np.full(len(edges), -1),
            edge_vertex_index=np.empty(len(edges), int),
        )
        for i, (_, path) in enumerate(limbs(model)):
            model["edge_path_id"][path] = i
            model["edge_vertex_index"][path] = np.arange(len(path))
    refresh_bindings(model)
    consolidated = consolidate_coaxial_stem_graph(model)
    bridged, bridges = bridge_occluded_stem_gaps(consolidated, views, bridge_config)
    fitted, fit = optimize_centerlines_and_radii(bridged, views, {"source_graph": model})
    for idx in range(len(bridges["accepted"])):
        mask = fitted["edge_bridge_id"] == idx
        es = fitted["edge_nodes"][mask]
        ns = np.r_[es[:, 0], es[-1, 1]]
        radii = fitted["edge_radius"][mask]
        if not clear(
            fitted, ns[0], ns[-1], fitted["node_xyz"][ns], np.r_[radii[:, 0], radii[-1, 1]], mask
        ):
            fitted.update(
                node_xyz=bridged["node_xyz"],
                edge_radius=bridged["edge_radius"],
                node_xyz_v05=bridged["node_xyz"],
                edge_radius_v05=bridged["edge_radius"],
                edge_rest_xyz=bridged["edge_rest_xyz"],
            )
            fit["clearance_veto"] = True
            break
    refresh_bindings(fitted)
    return BranchingStemGraph.from_model(fitted), dict(bridging=bridges, fit=fit)
