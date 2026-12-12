"""Geometry-derived frames, orbit references and stem seeds for raw botanical splats."""

from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from .scene_loader import SceneBundle, render_gaussian_cloud_gpu
from .schema_and_io import (
    BRepConfig,
    BranchingStemGraph,
    CalibratedView,
    load_gaussian_ply,
    require_camera_split,
)
from .stem.geometry import normalize
from .stem.skeleton_consolidator import project
from .stem_pipeline import fit_stem_forest


def _active(cloud):
    ids = np.flatnonzero(cloud.opacities.ravel() > BRepConfig().active_opacity_min)
    if len(ids) < 12:
        raise ValueError("Too few active Gaussian centers to estimate a botanical frame")
    return ids


def growth_axis(cloud):
    """Estimate growth from tubular stem terminals and the crown centroid."""
    ids = _active(cloud)
    x = cloud.means[ids].astype(float)
    center = np.median(x, axis=0)
    x -= center
    active = np.linalg.norm(x, axis=1) < np.quantile(np.linalg.norm(x, axis=1), 0.985)
    ids, x = ids[active], x[active]
    tree = cKDTree(x)
    _, neighbors = tree.query(x, k=min(64, len(x)))
    local = x[neighbors]
    local -= local.mean(1, keepdims=True)
    eig, axes = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
    normals = cloud.surfel_normals[ids[neighbors]]
    ne = np.linalg.eigvalsh(normals.transpose(0, 2, 1) @ normals / neighbors.shape[1])
    candidates = np.flatnonzero((eig[:, 1] < eig[:, 2] * 0.34) & (ne[:, 1] > 0.13))
    span = np.linalg.norm(np.quantile(x, 0.99, axis=0) - np.quantile(x, 0.01, axis=0))
    rng = np.random.default_rng(42)
    best, up = 0.0, None
    for idx in rng.choice(candidates, min(1600, len(candidates)), replace=False):
        origin = x[idx]
        axis = axes[idx, :, -1]
        rel = x[tree.query_ball_point(origin, 0.19 * span)] - origin
        h = rel @ axis
        aligned = np.linalg.norm(rel - h[:, None] * axis, axis=1) < 0.018 * span
        for sign in (-1, 1):
            height = h * sign
            inward = (height > 0) & (height < 0.15 * span)
            if inward.sum() < 12:
                continue
            extent = np.quantile(height[inward], 0.96) / span
            terminal = 1 / (1 + 12 * np.sum(height < -0.016 * span) / inward.sum())
            score = (
                extent * aligned[inward].mean() ** 2 * terminal * max(0, -origin @ (axis * sign) / span)
            )
            if score > best:
                best, up = score, normalize(0.65 * axis * sign - 0.35 * normalize(origin))
    if best < 0.002:
        # With an enclosed root, coarse support splats and finer crown geometry
        # provide independent basal/canopy centroids.
        sizes = np.median(cloud.scales[ids], axis=1)
        up = normalize(
            np.median(x[sizes <= np.median(sizes)], axis=0)
            - np.median(x[sizes >= np.quantile(sizes, 0.97)], axis=0)
        )
    if np.linalg.norm(up) < 0.5:
        axis = np.linalg.eigh(x.T @ x)[1][:, -1]
        heights = x @ axis
        transverse = x - heights[:, None] * axis

        def width(points):
            return np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1))

        low, high = np.quantile(heights, [0.15, 0.85])
        up = axis if width(transverse[heights <= low]) <= width(transverse[heights >= high]) else -axis
    return up


def _rotation(up):
    up = np.asarray(up, float)
    if up.shape != (3,) or not np.all(np.isfinite(up)) or np.linalg.norm(up) < 1e-12:
        raise ValueError("Expected a nonzero finite growth direction")
    up = normalize(up)
    right = normalize(np.cross(np.eye(3)[np.argmin(abs(up))], up))
    return np.stack((right, np.cross(up, right), up))


def _orbit_views(cloud, up, angles, split, size):
    rot = _rotation(up)
    xyz = cloud.means[_active(cloud)] @ rot.T
    lo, hi = np.quantile(xyz, [0.0005, 0.9995], axis=0)
    center = (lo + hi) / 2
    radius = np.quantile(np.linalg.norm(xyz - center, axis=1), 0.9995)
    views = []
    for i, (az, el) in enumerate(np.deg2rad(angles).reshape(-1, 2)):
        direction = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        eye = (center + 3.6 * radius * direction) @ rot
        forward = -direction @ rot
        right = normalize(np.cross(forward, up))
        w2c = np.eye(4)
        w2c[:3, :3] = [right, np.cross(forward, right), forward]
        w2c[:3, 3] = -w2c[:3, :3] @ eye
        view = CalibratedView(
            f"{split}_{i:03}",
            split,
            size,
            size,
            size * 1.45,
            size * 1.45,
            (size - 1) / 2,
            (size - 1) / 2,
            w2c,
            np.linalg.inv(w2c),
            eye,
            None,
            None,
            None,
            None,
            None,
        )
        view.rgb, view.alpha, view.depth = render_gaussian_cloud_gpu(cloud, view, return_depth=True)
        view.front_depth = np.where((view.alpha > 0.05) & np.isfinite(view.depth), view.depth, 0)
        view.depth_jump = (
            maximum_filter(view.front_depth, 3) - minimum_filter(view.front_depth, 3)
        ) / np.maximum(view.front_depth, 1e-4)
        views.append(view)
    return views


def extract_zeroshot_stem_graph(cloud, train_views, up_axis):
    """Link locally tubular slice clusters into a basal tree, then refit in training views."""
    require_camera_split(train_views, "train")
    ids = _active(cloud)
    origin = np.median(cloud.means[ids], axis=0)
    rot = _rotation(up_axis)
    xyz = (cloud.means[ids] - origin) @ rot.T
    lo, hi = np.quantile(xyz[:, 2], [0.005, 0.995])
    if hi <= lo:
        raise ValueError("No measurable height along the growth axis")
    scale = 1 / (hi - lo)
    xyz *= scale
    tree = cKDTree(xyz)
    graph = _slice_tree(cloud, ids, origin, rot, scale, lo, xyz, tree, neighbors=48)
    if graph is None or np.bincount(graph.edge_nodes.ravel()).max() < 3:
        # Dense side branches can look planar at the first neighborhood size.
        # Keep the fine-scale trunk unless the wider support resolves a fork.
        coarse = _slice_tree(cloud, ids, origin, rot, scale, lo, xyz, tree, neighbors=192)
        if coarse is not None and (graph is None or np.bincount(coarse.edge_nodes.ravel()).max() > 2):
            graph = coarse
    if graph is None:
        raise ValueError("No connected tubular track")
    return fit_stem_forest(graph, train_views, cloud=cloud)[0]


def _slice_tree(cloud, ids, origin, rot, scale, lo, xyz, tree, neighbors):
    d, idx = tree.query(xyz, k=min(neighbors, len(ids)))
    local = xyz[idx]
    local -= local.mean(axis=1, keepdims=True)
    eig = np.linalg.eigvalsh(local.transpose(0, 2, 1) @ local)
    linear = (eig[:, 2] - eig[:, 1]) / np.maximum(eig[:, 2], 1e-16)
    spacing = max(np.median(d[:, 1]), 0.0001)
    normals = cloud.surfel_normals[ids[idx]]
    angular = np.linalg.eigvalsh(normals.transpose(0, 2, 1) @ normals / idx.shape[1])
    # Tube normals wrap the centerline. A lamina typically has one normal
    # direction even where its Gaussian centers form a long thin stripe.
    tubular = (linear > 0.45) & (angular[:, 1] > 0.065)
    layers = np.floor((xyz[:, 2] - lo * scale) * 32).astype(int)
    stations = []
    for layer in range(32):
        sel = np.flatnonzero((layers == layer) & tubular)
        if len(sel) < 4:
            continue
        labels = DBSCAN(eps=max(0.011, 2.8 * spacing), min_samples=4).fit_predict(xyz[sel, :2])
        for label in range(labels.max() + 1):
            points = xyz[sel[labels == label]]
            center = np.median(points, axis=0)
            radius = max(spacing, np.quantile(np.linalg.norm(points[:, :2] - center[:2], axis=1), 0.75))
            if radius < 0.035:
                stations.append((layer, center, radius))
    if not stations:
        return None
    nodes = np.array([s[1] for s in stations])
    radii = np.array([s[2] for s in stations])
    levels = np.array([s[0] for s in stations])
    parent = np.full(len(nodes), -1)
    roots = np.arange(len(nodes))
    for i, p in enumerate(nodes):
        dh = levels[i] - levels[:i]
        candidates = np.flatnonzero((dh >= 1) & (dh <= 3))
        if len(candidates):
            dist = np.linalg.norm(nodes[candidates] - p, axis=1)
            j = dist.argmin()
            if dist[j] < 0.11:
                parent[i] = candidates[j]
                roots[i] = roots[parent[i]]
    root = max(
        np.unique(roots),
        key=lambda r: (np.ptp(levels[roots == r]) + 1)
        * np.sqrt(np.sum(roots == r))
        / (1 + levels[r] / 16),
    )
    keep = np.flatnonzero(roots == root)
    children = keep[keep != root]
    if not len(children):
        return None
    edges = np.searchsorted(keep, np.c_[parent[children], children])
    nodes, radii = nodes[keep], radii[keep]
    segments = nodes[edges]
    # Query local segment neighborhoods, resolving overlaps by exact line distance.
    distance = np.full(len(ids), np.inf)
    binding = np.zeros(len(ids), int)
    fraction = np.zeros(len(ids))
    for i, (a, b) in enumerate(segments):
        cap = 1.8 * radii[edges[i]].max() + spacing
        near = np.asarray(tree.query_ball_point((a + b) / 2, np.linalg.norm(b - a) / 2 + cap), int)
        t, dist = project(xyz[near], segments[i])
        use = (dist < cap) & (dist < distance[near])
        rows = near[use]
        binding[rows], fraction[rows], distance[rows] = i, t[use], dist[use]
    bound = np.isfinite(distance)
    return BranchingStemGraph(
        nodes,
        edges,
        radii[edges],
        np.zeros(len(edges), int),
        np.ones(len(edges), int),
        np.array([0]),
        spacing,
        rot,
        origin,
        scale,
        ids[bound],
        binding[bound],
        fraction[bound],
        np.ones(bound.sum()),
    )


def prepare_zeroshot_plant_bundle(ply_path, name, *, n_train=32, n_eval=5, image_size=800):
    if n_train < 1 or n_eval < 0 or image_size < 1:
        raise ValueError("Invalid orbit size")
    cloud = load_gaussian_ply(ply_path)
    up = growth_axis(cloud)
    train_angles = [
        (360 * i / k, e) for k, e in [((n_train + 1) // 2, 8), (n_train // 2, 32)] for i in range(k)
    ]
    eval_angles = [(19, 14), (87, 23), (153, 11), (228, 20), (303, 26)][:n_eval]
    eval_angles.extend(((19 + i * 137.507764) % 360, 18) for i in range(5, n_eval))
    train = _orbit_views(cloud, up, train_angles, "train", image_size)
    stem = extract_zeroshot_stem_graph(cloud, train, up)
    ev = _orbit_views(cloud, up, eval_angles, "eval", image_size)
    controls = np.empty((0, 3))
    return SceneBundle(
        name,
        cloud,
        train,
        ev,
        dict(scene=name, curves=[], control_points=controls),
        controls,
        "held-out raw Gaussian orbit render",
        stem,
        Path(ply_path),
    )


def run_zeroshot_botanical_full_pipeline(bundle, output_dir, *, showcase=None, on_static=None):
    """Fit once from training views, reload the assets and measure the registered poses."""
    from plyfile import PlyData
    from tempfile import TemporaryDirectory
    from .edge_roles import disentangle_object_space_edges
    from .entity_perceiver import perceive_brep_entities
    from .botanical_line_assets import build_botanical_line_assets, save_botanical_line_assets
    from .botanical_clamping import (
        build_botanical_dual_axis_clamped_cloud,
        refine_botanical_clamped_cloud_gpu,
        audit_botanical_dual_axis_cloud,
    )
    from .unified_clamping import load_anchor_bundle, save_anchor_bundle
    from .schema_and_io import save_gaussian_ply, resolve_write_path
    from .botanical_npr import BOTANICAL_NPR_PRESETS, stylize_botanical_cloud_npr
    from .cross_domain_npr import compute_voxel_light_field_gpu
    from .botanical_wind_audit import measure_wind, save

    b = bundle
    name = b.scene_name
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("Expected a single specimen name")
    out = resolve_write_path(output_dir)
    directory = out / "evidence" / name
    directory.mkdir(parents=True, exist_ok=True)
    require_camera_split(b.train_views, "train")
    require_camera_split(b.eval_views, "eval")
    if {v.view_name for v in b.train_views} & {v.view_name for v in b.eval_views}:
        raise ValueError("Overlapping train and evaluation camera names")
    if any(np.allclose(t.w2c, v.w2c) for t in b.train_views for v in b.eval_views):
        raise ValueError("Overlapping orbit poses")
    cfg = BRepConfig()
    curves = disentangle_object_space_edges(b.cloud, b.v05_network, b.train_views, cfg)
    stem = b.stem_graph
    if stem is None:
        stem = extract_zeroshot_stem_graph(b.cloud, b.train_views, growth_axis(b.cloud))
    graph = perceive_brep_entities(b.cloud, curves, b.v05_network, b.train_views, cfg, stem, botanical=True)
    lines = build_botanical_line_assets(b.cloud, graph, curves, b.v05_network, b.train_views, cfg)
    save_botanical_line_assets(out / "assets" / f"{name}_botanical_v07_lines.npz", lines)
    cloud, anchors, stats = build_botanical_dual_axis_clamped_cloud(b.cloud, graph, lines, b.train_views)
    cloud, loss = refine_botanical_clamped_cloud_gpu(cloud, anchors, b.train_views)
    ply = out / "clamped_plys" / f"{name}_botanical_v07_fixed.ply"
    anchor_path = out / "anchors" / f"{name}_botanical_v07_anchors.npz"
    a = anchors.anchors
    frozen = np.setdiff1d(np.arange(len(b.cloud.means)), a.indices[a.clamped | a.halo])
    with TemporaryDirectory(dir=directory) as temp:
        source = b.source_ply
        if source is None or "filter_3D" in PlyData.read(source)["vertex"].data.dtype.names:
            source = save_gaussian_ply(Path(temp) / "folded.ply", b.cloud)
        save_gaussian_ply(
            ply,
            cloud,
            frozen_source=source,
            frozen_rows=frozen,
            opacity_only_rows=a.indices[a.halo & ~a.clamped],
        )
        before = PlyData.read(source)["vertex"].data
        after = PlyData.read(ply)["vertex"].data
        for key in after.dtype.names:
            np.testing.assert_array_equal(before[key][frozen].view("u4"), after[key][frozen].view("u4"))
    save_anchor_bundle(anchor_path, anchors)
    cloud, anchors = load_gaussian_ply(ply), load_anchor_bundle(anchor_path)
    stats.update(
        frozen_pct=100 * len(frozen) / len(before),
        loss=loss,
        violations=audit_botanical_dual_axis_cloud(cloud, anchors),
    )
    view = b.eval_views[0]
    light = compute_voxel_light_field_gpu(cloud)
    styles = {}
    save(directory / "input.png", view.rgb)
    for key, preset in BOTANICAL_NPR_PRESETS.items():
        styled, counts = stylize_botanical_cloud_npr(
            cloud, graph, anchors, lines, key, light, view, return_counts=True
        )
        save(directory / f"{key}.png", render_gaussian_cloud_gpu(styled, view, preset.background)[0])
        styles[key] = dict(counts=counts, violations=audit_botanical_dual_axis_cloud(styled, anchors))
    if on_static is not None:
        on_static(b, graph, stem, lines, cloud, stats, directory)
    wind = measure_wind(name, cloud, graph, anchors, lines, view, directory, styles, showcase or {})
    return dict(clamping=stats, wind=wind)
