"""Leaf-margin and sheet constraints for train-fitted botanical line assets."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .botanical_line_assets import LEAF_MARGIN_RIM, LEAF_MIDRIB_AND_VEIN
from .schema_and_io import PATCH, require_camera_split
from .unified_clamping import (
    ClampConfig,
    congruence_scales_rotation,
    build_clamped_edge_anchored_cloud,
    nearest_segments,
    refine_clamped_cloud_gpu,
    spread,
)


@dataclass(frozen=True)
class BotanicalClampConfig(ClampConfig):
    steps: int = 80
    role_differentiated: bool = True
    kappa_leaf: float = 0.36
    kappa_stem: float = 0.42
    lambda_crisp: float = 0.10


class LeafMargin:
    def __init__(self, entity, margin, veins, cloud, opaque_tree, opaque_owners, config):
        p = margin.points_3d
        if (
            margin.entity_id != entity.entity_id
            or margin.organ_role != LEAF_MARGIN_RIM
            or not margin.is_closed_margin
            or not np.array_equal(p[0], p[-1])
        ):
            raise ValueError("Expected a closed botanical margin belonging to this leaf")
        self.loop = (p[:-1].astype(float) - entity.local_origin) @ entity.local_axes[:2].T
        self.loop = self.loop[np.linalg.norm(self.loop - np.roll(self.loop, 1, axis=0), axis=1) > 0]
        self.entity_id = entity.entity_id
        self.scale = np.median(cloud.scales[entity.gaussian_indices])
        self.kappa = config.kappa_leaf
        self.tree, self.owners = opaque_tree, opaque_owners
        self.veins = None
        if veins:
            starts, ends, widths = zip(
                *[
                    (v.points_3d[:-1], v.points_3d[1:], np.full(len(v.points_3d) - 1, v.width_world))
                    for v in veins
                ]
            )
            self.veins = tuple(map(np.concatenate, (starts, ends, widths)))

    def available(self, xyz):
        if self.veins is None or not len(xyz):
            return np.ones(len(xyz), bool)
        starts, ends, widths = self.veins
        seg, _, dist = nearest_segments(xyz, starts, ends)
        return dist > widths[seg]

    def thickness(self, d):
        return np.maximum(0.50 * self.scale, 0.70 * np.maximum(d, 0))

    def apply_sheet(self, block, indices, rows, distance, normals):
        caps = self.thickness(distance[rows])
        over = spread(block, rows, normals[rows]) > caps
        changed = rows[over]
        if len(changed):
            rotations = Rotation.from_quat(block.quats_wxyz[changed][:, [1, 2, 3, 0]]).as_matrix()
            widths, axes = congruence_scales_rotation(
                block.scales[changed], rotations, normals[changed], 0.99995 * caps[over]
            )
            block.scales[changed] = widths
            block.quats_wxyz[changed] = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
        return (indices[rows], normals[rows], caps), changed

    def classify(self, cloud, src, data, raw, scale, floor):
        d = data[5]
        x, alpha = cloud.means[src], cloud.opacities[src]
        supported = self.available(x)
        band = supported & (d > 0) & (d < 3.5 * raw)
        clamp = band & (raw > self.kappa * d)
        center = supported & (d <= 0) & (d >= -0.75 * scale) & (alpha >= 0.65)
        halo = supported & (d < -0.08 * scale) & (d >= -3.5 * raw) & (alpha < 0.65)
        ids = np.flatnonzero(halo)
        for i, hits in zip(ids, self.tree.query_ball_point(x[ids], 0.85 * scale[ids])):
            halo[i] = not np.any(self.owners[hits] != self.entity_id)
        split = clamp & (raw > 1.45 * self.kappa * np.maximum(d, floor)) & (d < 1.35 * raw)
        return supported, band, clamp, center, halo, split


def build_botanical_dual_axis_clamped_cloud(
    cloud, graph, botanical_v07_bundle, train_views, config=BotanicalClampConfig()
):
    require_camera_split(train_views, "train")
    provenance = botanical_v07_bundle.stats.get("refinement", {}).get("train_views", [])
    if set(provenance) - {v.view_name for v in train_views}:
        raise ValueError("Botanical margin provenance includes an unknown camera")
    owners = graph.gaussian_entity_ids.copy()
    known, faint = np.flatnonzero(owners >= 0), np.flatnonzero(owners < 0)
    if len(known) and len(faint):
        owners[faint] = owners[known[cKDTree(cloud.means[known]).query(cloud.means[faint])[1]]]
    opaque = cloud.opacities >= 0.72
    tree = cKDTree(cloud.means[opaque])
    entities = {e.entity_id: e for e in graph.entities}
    leaves = {}
    curves = botanical_v07_bundle.curves
    veins = {}
    for curve in curves:
        if curve.organ_role == LEAF_MIDRIB_AND_VEIN:
            veins.setdefault(curve.entity_id, []).append(curve)
    for record in botanical_v07_bundle.leaf_records:
        eid = record["entity_id"]
        e = entities[eid]
        if eid in leaves:
            raise ValueError("Duplicate margin for a botanical leaf")
        leaves[eid] = LeafMargin(
            e, curves[record["margin_curve_id"]], veins.get(eid), cloud, tree, owners[opaque], config
        )
        entities[eid] = replace(
            e, gaussian_indices=np.r_[e.gaussian_indices, faint[owners[faint] == eid]]
        )
    if any(e.archetype == PATCH and e.entity_id not in leaves for e in graph.entities):
        raise ValueError("Patch missing botanical margin")
    fixed, bundle, stats = build_clamped_edge_anchored_cloud(
        cloud, replace(graph, entities=list(entities.values())), config, botanical_leaves=leaves
    )
    return preserve_botanical_bridges(cloud, fixed), bundle, stats


def refine_botanical_clamped_cloud_gpu(cloud, anchors, train_views, config=BotanicalClampConfig()):
    require_camera_split(train_views, "train")
    return refine_clamped_cloud_gpu(cloud, anchors, train_views, config, botanical=True)


def audit_botanical_dual_axis_cloud(cloud, bundle):
    a = bundle.anchors

    def violations(ids, normals, caps):
        return int(np.count_nonzero(~(spread(cloud, ids, normals) <= caps)))

    counts = {}
    # The sheet binding covers every eligible margin row and its M2 children.
    # Pot and other non-leaf constraints are checked separately by the general audit.
    margin = a.curve_anchored_mask & np.isin(a.indices, bundle.additional_constraints[0][0])
    for key, mask in (("margin", margin), ("stem", a.radial_mask)):
        counts[key] = violations(
            a.indices[mask], a.inward_normal_3d[mask], a.kappa_row[mask] * a.d_perp[mask]
        )
    counts["sheet"] = violations(*bundle.additional_constraints[0])
    counts["centerline"] = violations(*bundle.additional_constraints[1])
    return counts


def preserve_botanical_bridges(source, fixed):
    """Keep sparse paths through attenuated rows when clamping splits a surface.

    Contract the surviving active components. On the remaining original samples
    a minimum spanning forest favors short paths. Prune every inactive twig
    with no surviving material on its far side. No centers or scales change.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
    from .schema_and_io import BRepConfig

    threshold = BRepConfig().active_opacity_min
    active = fixed.opacities >= threshold
    weak = np.zeros(len(active), bool)
    weak[: len(source.means)] = source.opacities >= threshold
    weak &= ~active
    if not weak.any() or active.sum() < 2:
        return fixed
    x = fixed.means.astype(float)
    ids = np.flatnonzero(active)
    tree = cKDTree(x[ids])
    radius = 3.5 * np.median(tree.query(x[ids], k=2)[0][:, 1])
    i, j = tree.query_pairs(radius, output_type="ndarray").T
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(ids),) * 2)
    count, label = connected_components(graph, directed=False)
    idx = np.flatnonzero(weak)
    rows = np.r_[ids, idx]
    edge = cKDTree(x[idx]).sparse_distance_matrix(cKDTree(x[rows]), radius, output_type="coo_matrix")
    a = count + edge.row
    b = np.r_[label, count + np.arange(len(idx))][edge.col]
    size = count + len(idx)
    costs = csr_matrix((1 + edge.data / radius, (a, b)), shape=(size, size))
    forest = minimum_spanning_tree(costs).tocoo()
    a, b = forest.row, forest.col
    while len(a):
        degree = np.bincount(np.r_[a, b], minlength=size)
        keep = (degree[a] > 1) & ((b < count) | (degree[b] > 1))
        if keep.all():
            break
        a, b = a[keep], b[keep]
    nodes = np.unique(np.r_[a, b])
    protect = idx[nodes[nodes >= count] - count]
    opacity = fixed.opacities.copy()
    opacity[protect] = source.opacities[protect]
    return replace(fixed, opacities=opacity)
