"""Controlled perception and covariance alternatives."""

from dataclasses import replace

import numpy as np
from .entity_perceiver import perceive_brep_entities


from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.morphology import h_minima
from .entity_perceiver import grouped, surface_regions, frame, fit_boundary, Barriers
from .edge_roles import validate_training, project, pixels, unit
from .schema_and_io import GeometricEntity, GaussianCloud, STEM, PATCH
from .unified_clamping import chart, spread, refresh, congruence_scales_rotation, entity_creases


def all_barriers(cloud, graph, network, views, config):
    curves = [replace(c, is_barrier=True) for c in graph.curves]
    stem = next((e.stem_graph for e in graph.entities if e.archetype == STEM), None)
    return perceive_brep_entities(cloud, curves, network, views, config, stem)


def copy_cloud(source):
    return GaussianCloud(**{k: v.copy() for k, v in vars(source).items()})


def source_band(raw, graph, anchors):
    """Recover pre-M2 metric coordinates for every original verified band row."""
    a = anchors.anchors
    keep = a.constraint_mask & (a.indices == a.source_indices)
    rows = np.flatnonzero(keep)
    distance = a.d_perp[rows].copy()
    normal = a.inward_normal_3d[rows].copy()
    moved = np.flatnonzero(a.ribbon[rows])
    for group in grouped(a.entity_id[rows[moved]]):
        pos = moved[group]
        e = graph.entities[a.entity_id[rows[pos[0]]]]
        if e.archetype == STEM:
            continue
        seams = entity_creases(graph, e)
        for chunk in np.array_split(pos, max(1, int(np.ceil(len(pos) / 768)))):
            data = chart(e, raw.means[a.indices[rows[chunk]]], seams)
            distance[chunk], normal[chunk] = data[5], data[7]
    return a.indices[rows], distance, normal


def naive_uniform_shrink(raw, band, kappa):
    out = copy_cloud(raw)
    ids, d, n = band
    gamma = np.minimum(1, kappa * d / spread(raw, ids, n))
    out.scales[ids] *= gamma[:, None]
    refresh(out, ids)
    return out


def diagonal_clamp(scales, rotations, inward, cap, tangent, surface):
    axes = np.stack((tangent, inward, surface), axis=2)
    widths = np.linalg.norm((axes.transpose(0, 2, 1) @ rotations) * scales[:, None, :], axis=2)
    widths[:, 1] = np.minimum(widths[:, 1], cap)
    return widths, axes


def geodesic_regions(x, n, cfg):
    tree = cKDTree(x)
    spacing = max(1e-8, np.median(tree.query(x[:: max(1, len(x) // 30000)], k=2)[0][:, 1]))
    rr, cc = [], []
    for start in range(0, len(x), 8192):
        d, j = tree.query(x[start : start + 8192], k=min(len(x), cfg.k_neighbors + 1))
        local, k = np.where(
            d[:, 1:] < np.minimum(9 * spacing, 2.4 * d[:, min(4, d.shape[1] - 1)])[:, None]
        )
        src, dst = start + local, j[local, k + 1]
        smooth = abs((n[src] * n[dst]).sum(1)) > cfg.normal_cos_min
        rr.append(src[smooth])
        cc.append(dst[smooth])
    r, c = np.concatenate(rr), np.concatenate(cc)
    graph = coo_matrix((np.ones(len(r), bool), (r, c)), shape=(len(x), len(x))).tocsr()
    _, labels = connected_components(graph, directed=False)
    for ids in grouped(labels):
        yield from surface_regions(graph, ids, x, spacing, cfg)


def watershed_regions(x, views, cfg):
    """Assign each visible point to its best depth-consistent training observation."""
    validate_training(views)
    labels = np.full(len(x), -1)
    best = np.full(len(x), np.inf)
    offset = 0
    for view in views:
        depth = view.front_depth
        mask = (depth > 0) & (view.alpha > 0.4) & np.isfinite(depth)
        if not mask.any():
            continue
        # Relative log-depth gives the basin threshold consistent world-scale meaning.
        logz = np.log(np.where(mask, depth, np.median(depth[mask])))
        smooth = ndimage.gaussian_filter(logz, 1.2)
        relief = np.hypot(*np.gradient(smooth))
        markers = ndimage.label(h_minima(relief, 0.002) & mask)[0]
        basins = watershed(relief, markers, mask=mask)
        uv, z = project(x, view)
        ij = pixels(uv, view)
        error = abs(depth[ij] - z) / np.maximum(z, 1e-6)
        use = (
            (z > 0)
            & np.all((uv >= 0) & (uv < [view.width, view.height]), axis=1)
            & (basins[ij] > 0)
            & (error < 0.025)
            & (error < best)
        )
        labels[use] = offset + basins[ij][use]
        best[use] = error[use]
        offset += int(basins.max())
    for ids in grouped(labels):
        if labels[ids[0]] >= 0 and len(ids) >= cfg.min_patch_size:
            yield ids


def patch_baseline(raw, views, reference, band, cfg, clamp, method):
    validate_training(views)
    active = np.flatnonzero(raw.opacities >= cfg.active_opacity_min)
    x = raw.means[active]
    regions = (
        geodesic_regions(x, raw.surfel_normals[active], cfg)
        if method == "geodesic"
        else watershed_regions(x, views, cfg)
    )
    out = copy_cloud(raw)
    owners = np.full(len(raw.means), -1)
    hits = np.zeros(len(owners), bool)
    sizes = []
    for local in regions:
        ids = active[local]
        pts = x[local]
        center, axes, _ = frame(pts)
        e = GeometricEntity(len(sizes), PATCH, ids, [], [], center, axes)
        fit_boundary(e, pts, Barriers([]), 0)
        if e.periodic_ctrl_2d is None:
            continue
        owners[ids] = len(sizes)
        sizes.append(len(ids))
        tree = cKDTree(pts)
        for rows in np.array_split(ids, max(1, int(np.ceil(len(ids) / 768)))):
            _, _, _, _, _, d, t, n, _ = chart(e, raw.means[rows])
            # Moving least-squares tangent planes, weighted at each query point.
            dist, nn = tree.query(raw.means[rows], k=min(16, len(ids)))
            weights = np.exp(-((dist / np.maximum(dist[:, -1:], 1e-9)) ** 2))
            neighbors = pts[nn]
            q = (
                neighbors
                - (neighbors * weights[:, :, None]).sum(1)[:, None] / weights.sum(1)[:, None, None]
            )
            normal = np.linalg.eigh(q.transpose(0, 2, 1) @ (q * weights[:, :, None]))[1][:, :, 0]
            n = unit(np.cross(normal, t))
            width = spread(raw, rows, n)
            inside = (d > 0) & (d < 3 * width)
            hits[rows[inside]] = True
            use = inside & (width > clamp.clamp_kappa * d)
            j = rows[use]
            if len(j):
                rot = Rotation.from_quat(raw.quats_wxyz[j][:, [1, 2, 3, 0]]).as_matrix()
                out.scales[j], rot = congruence_scales_rotation(
                    raw.scales[j], rot, n[use], clamp.clamp_kappa * d[use]
                )
                out.quats_wxyz[j] = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
                refresh(out, j)
    coherence = []
    for e in sorted(
        (e for e in reference.entities if e.archetype == PATCH), key=lambda e: -len(e.gaussian_indices)
    )[:5]:
        labels = owners[e.gaussian_indices]
        counts = np.bincount(labels[labels >= 0])
        winner = counts.argmax() if len(counts) else None
        overlap = int(counts[winner]) if winner is not None else 0
        coherence.append(
            dict(
                ref=e.entity_id,
                fragments=int(np.count_nonzero(counts)),
                recall=overlap / len(labels),
                purity=overlap / sizes[winner] if overlap else 0,
            )
        )
    return out, dict(
        patches=len(sizes),
        planes=0,
        shells=0,
        creases=0,
        seam_constraint="uncoupled",
        assigned_pct=100 * sum(sizes) / len(active),
        top5_patch_pct=100 * sum(sorted(sizes)[-5:]) / len(active),
        common_band_recall=float(hits[band[0]].mean()),
        top5_reference_overlap=coherence,
    )


def benchmark_scene(bundle, config, clamp_config):
    """Compare the same original-row constraint band across perception and covariance alternatives."""
    from .edge_roles import disentangle_object_space_edges
    from .unified_clamping import build_clamped_edge_anchored_cloud

    views = bundle.train_views
    validate_training(views)
    raw, net = bundle.cloud, bundle.v05_network
    curves = disentangle_object_space_edges(raw, net, views, config)
    reference = perceive_brep_entities(raw, curves, net, views, config, bundle.stem_graph)
    clamped, anchors, summary = build_clamped_edge_anchored_cloud(raw, reference, clamp_config)
    ids, d, normal = band = source_band(raw, reference, anchors)

    def violations(candidate):
        return int(
            np.count_nonzero(spread(candidate, ids, normal) > clamp_config.clamp_kappa * d + 1e-5)
        )

    alternatives = {}
    for method in ("geodesic", "watershed"):
        candidate, stats = patch_baseline(raw, views, reference, band, config, clamp_config, method)
        alternatives[method] = dict(**stats, common_band_violations=violations(candidate))
    barrier_graph = all_barriers(raw, reference, net, views, config)
    summary.update(
        original_band_rows=len(ids),
        original_band_violations=violations(raw),
        uniform_shrink_violations=violations(naive_uniform_shrink(raw, band, clamp_config.clamp_kappa)),
        alternatives=alternatives,
        all_barrier_entities=len(barrier_graph.entities),
        attached_leaves=len(reference.petiole_attachments),
    )
    if bundle.stem_graph is not None:
        without = perceive_brep_entities(raw, curves, net, views, config)
        stem = next(e for e in reference.entities if e.archetype == STEM)
        labels = without.gaussian_entity_ids[stem.gaussian_indices]
        summary["without_stem_entities_covering_bark"] = len(np.unique(labels[labels >= 0]))
    return summary


def point_bound_leaf_pose(rest, entity_pose, graph, bundle, rig, commands):
    """Controlled baseline varying only the leaf-to-rig binding."""
    from dataclasses import replace
    from scipy.spatial.transform import Rotation
    from .stem.articulated_branch_rig import field
    from .unified_clamping import refresh

    result = replace(entity_pose, **{k: v.copy() for k, v in vars(entity_pose).items()})
    nodes = np.arange(len(rig.nodes))
    centers, rotations = field(rig, rig.nodes, nodes, commands, rigid_at=rig.nodes, derivative=True)
    leaves = [p.leaf_id for p in graph.petiole_attachments]
    ids = bundle.anchors.indices[np.isin(bundle.anchors.entity_id, leaves)]
    owner = rig.bind[ids]
    result.means[ids] = centers[owner] + np.einsum(
        'nij,nj->ni', rotations[owner], rest.means[ids] - rig.nodes[owner])
    q = Rotation.from_matrix(rotations[owner]) * Rotation.from_quat(rest.quats_wxyz[ids][:,[1,2,3,0]])
    result.quats_wxyz[ids] = q.as_quat()[:,[3,0,1,2]]
    refresh(result, ids)
    return result


def intra_leaf_strain(rest, posed, graph, bundle):
    """Every unordered intra-entity pair, accumulated in bounded-memory blocks."""
    from scipy.spatial.distance import cdist, pdist

    count, squared, peak = 0, 0., 0.
    for p in graph.petiole_attachments:
        ids = bundle.anchors.indices[bundle.anchors.entity_id == p.leaf_id]
        for i in range(0,len(ids),512):
            left = ids[i:i+512]
            for j in range(0,i+1,512):
                right = ids[j:j+512]
                def lengths(cloud):
                    return pdist(cloud.means[left]) if i==j else cdist(cloud.means[left],cloud.means[right])
                delta = lengths(posed) - lengths(rest)
                count += delta.size
                squared += np.sum(delta**2)
                peak = max(peak,float(np.max(abs(delta),initial=0)))
    return dict(pairs=count,intra_leaf_strain_rmse=float(np.sqrt(squared/max(count,1))),
                intra_leaf_max_split=peak)
