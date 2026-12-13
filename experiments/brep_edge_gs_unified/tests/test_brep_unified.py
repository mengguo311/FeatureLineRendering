"""Cross-domain contracts exercised on the same synthetic cloud and graph."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import trimesh

from brep_unified import botanical_boundary_certifier as boundary
from brep_unified import (
    ARCHETYPES,
    BRepConfig,
    BranchingStemGraph,
    GaussianCloud,
    disentangle_object_space_edges,
    load_brep_graph,
    load_gaussian_ply,
    perceive_brep_entities,
    save_brep_graph,
    save_gaussian_ply,
)
from brep_unified.compact_brep_exporter import export_compact_brep
from brep_unified.cross_domain_npr import stylize_brep_cloud_npr
from brep_unified.scene_loader import SCENES, render_gaussian_cloud_gpu
from brep_unified.schema_and_io import ROOT, WORK, PLANE, PATCH, SHELL, STEM, resolve_write_path
from brep_unified.stem.geometry import topology
from brep_unified.unified_clamping import (
    ClampConfig,
    audit,
    build_clamped_edge_anchored_cloud,
    load_anchor_bundle,
    refresh,
    refine_clamped_cloud_gpu,
    save_anchor_bundle,
    spread,
)
from brep_unified.unified_editor import bend_branch_and_canopy, deform_freeform_curve_and_cutout
from .test_surfaces import synthetic


def test_recursive_source_hygiene():
    from scripts.source_hygiene import source_audit

    assert source_audit()["core_files"] > 0


def test_upstream_isolation():
    for parent in (
        WORK.parent,
        *(
            ROOT.parent / s
            for s in [
                "brep_edge_gs_v01",
                "slice_stem_v05",
                "universal_botanical_v01",
                "vec_spline3d_v01",
            ]
        ),
    ):
        with pytest.raises(PermissionError):
            resolve_write_path(parent / "output.ply")
        with TemporaryDirectory(dir=ROOT) as tmp:
            link = Path(tmp) / "redirect"
            link.symlink_to(parent, target_is_directory=True)
            with pytest.raises(PermissionError):
                resolve_write_path(link / "new.ply")


@pytest.fixture(scope="module")
def scene():
    cloud, net, views, bounds = synthetic()
    nodes = np.array([[1.6, 0, -1.6], [1.6, 0, -0.7], [2.05, 0, 0.12], [1.05, 0, -0.18]])
    edges = np.array([[0, 1], [1, 2], [1, 3]])
    t = np.tile(np.linspace(0.05, 0.94, 16), 3)
    owner = np.repeat(np.arange(3), 16)
    a, b = nodes[edges[owner]].transpose(1, 0, 2)
    bark = (1 - t[:, None]) * a + t[:, None] * b + [0, 0.056, 0]
    rng = np.random.default_rng(8)
    volume = rng.normal(size=(500, 3)) * 0.08 + [0, -2, 1]
    added = np.vstack([bark, volume])
    raw = GaussianCloud(
        **{k: np.concatenate([v, np.repeat(v[:1], len(added), axis=0)]) for k, v in vars(cloud).items()}
    )
    raw.means[len(cloud.means) :] = added
    ids = len(cloud.means) + np.arange(len(bark))
    raw.scales[ids] = [0.035, 0.04, 0.02]
    refresh(raw, ids)
    stem = BranchingStemGraph(
        nodes,
        edges,
        np.full((3, 2), 0.06),
        np.zeros(3, int),
        np.ones(3, int),
        np.array([0]),
        0.02,
        np.eye(3),
        np.zeros(3),
        1.0,
        ids,
        owner,
        t,
        np.ones(len(t)),
    )
    cfg = BRepConfig()
    curves = disentangle_object_space_edges(raw, net, views, cfg)
    graph = perceive_brep_entities(raw, curves, net, views, cfg, stem)
    assert set(e.archetype for e in graph.entities) == set(ARCHETYPES)
    assert np.all(graph.gaussian_entity_ids[ids] == graph.entities[0].entity_id)
    return raw, graph, views, bounds


def test_unified_5archetype_joint_clamping_and_zero_violation(scene):
    raw, graph, views, _ = scene
    with TemporaryDirectory(dir=ROOT) as tmp:
        p = Path(tmp)
        graph = load_brep_graph(save_brep_graph(p / "forest.npz", graph))
        cfg = ClampConfig(steps=3)
        out, bundle, _ = build_clamped_edge_anchored_cloud(raw, graph, cfg)
        state = load_anchor_bundle(save_anchor_bundle(p / "anchors.npz", bundle))
        view = replace(views[0])
        view.rgb, view.alpha = render_gaussian_cloud_gpu(raw, view)
        with pytest.raises(ValueError):
            refine_clamped_cloud_gpu(out, state, [replace(view, split="eval")], cfg)
        out, losses = refine_clamped_cloud_gpu(out, state, [view], cfg)
        assert len(losses) == cfg.steps
        loaded = load_gaussian_ply(save_gaussian_ply(p / "combined.ply", out))
        a = state.anchors
        for group in (a.entity_id == 0, a.entity_id != 0):
            use = a.constraint_mask & group
            assert (a.clamped & use).any()
            assert np.all(
                spread(loaded, a.indices[use], a.inward_normal_3d[use]) <= state.kappa * a.d_perp[use]
            )
        assert audit(loaded, state) == 0
        np.testing.assert_allclose(
            state.stem_anchors.reconstruct(), loaded.means[state.stem_anchors.ids], atol=1e-7
        )


def test_unified_entity_level_leaf_bending_plus_cutout_and_npr(scene):
    raw, graph, views, bounds = scene
    cloud, bundle, _ = build_clamped_edge_anchored_cloud(raw, graph, ClampConfig())
    leaf = graph.entities[graph.gaussian_entity_ids[bounds[2] + 30]]
    attachment = next(p for p in graph.petiole_attachments if p.leaf_id == leaf.entity_id)
    assert attachment.node_id == 2 and leaf.archetype == PATCH
    bend = bend_branch_and_canopy(cloud, graph, bundle, [(1, [0, 1, 0], 28.0)])
    assert bend.fork_gap < 1e-10 and audit(bend.cloud, bend.bundle) == 0
    ids = bundle.anchors.indices[bundle.anchors.entity_id == leaf.entity_id]
    rot = bend.graph.entities[leaf.entity_id].local_axes.T @ leaf.local_axes
    before, after = cloud.means[ids], bend.cloud.means[ids]
    np.testing.assert_allclose(after - after[0], (before - before[0]) @ rot.T, atol=6e-7)
    assert np.linalg.norm(after.mean(0) - before.mean(0)) > 0.1
    cut = deform_freeform_curve_and_cutout(
        bend.cloud,
        bend.graph,
        bend.bundle,
        leaf.entity_id,
        sdf=lambda uv: np.minimum(
            np.linalg.norm(uv, axis=1) - 0.20, np.linalg.norm(uv - [0.48, 0], axis=1) - 0.14
        ),
    )
    assert cut.removed_rows > 10 and cut.rim_violations == 0
    from brep_unified.unified_editor import deform_revolution_shell

    shell = next(e for e in cut.graph.entities if e.archetype == SHELL)
    scaled = deform_revolution_shell(
        cut.cloud, cut.graph, cut.bundle, shell.entity_id, radius_scale=1.15
    )
    np.testing.assert_allclose(scaled.graph.entities[shell.entity_id].profile_r, 1.15 * shell.profile_r)
    oil = stylize_brep_cloud_npr(scaled.cloud, scaled.graph, scaled.bundle, "impasto_oil_tangential")
    assert audit(oil, scaled.bundle) == 0
    leaf = cut.graph.entities[leaf.entity_id]
    for dx in (0, 0.22):
        origin = leaf.local_origin
        axes = leaf.local_axes.copy()
        camera = origin - axes[2] * 2 + axes[0] * dx
        pose = np.eye(4)
        pose[:3, :3] = axes
        pose[:3, 3] = -axes @ camera
        view = replace(
            views[0],
            split="eval",
            width=100,
            height=100,
            fx=120.0,
            fy=120.0,
            cx=49.5,
            cy=49.5,
            w2c=pose,
            c2w=np.linalg.inv(pose),
            cam_center=camera,
        )
        pre = render_gaussian_cloud_gpu(bend.cloud, view)[1]
        post = render_gaussian_cloud_gpu(oil, view)[1]
        for offset in [0, 0.48]:
            p = origin + offset * axes[0]
            uv = pose[:3, :3] @ p + pose[:3, 3]
            col = round(49.5 + 120 * uv[0] / uv[2])
            assert pre[50, col] > 0.6 and post[50, col] < 0.01


def test_unified_5archetype_compact_mesh_export(scene):
    raw, graph, _, _ = scene
    with TemporaryDirectory(dir=ROOT) as tmp:
        p = Path(tmp)
        ply = save_gaussian_ply(p / "source.ply", raw)
        clamped, _, _ = build_clamped_edge_anchored_cloud(raw, graph, ClampConfig())
        mesh, _, stats = export_compact_brep(
            graph,
            clamped,
            p / "all.obj",
            ply,
            save_gaussian_ply(p / "clamped.ply", clamped),
            atlas_size=256,
        )
        assert set(mesh.kinds) == set(ARCHETYPES)
        assert {line for line in (p / "all.obj").read_text().splitlines() if line.startswith("g ")} == {
            "g planar_trimmed",
            "g revolution_shell",
            "g branching_stem",
            "g freeform_patch",
            "g volumetric_residual",
        }
        tri = mesh.faces[mesh.kinds == STEM]
        vertices, local = np.unique(tri, return_inverse=True)
        assert topology(mesh.vertices[vertices], local.reshape(-1, 3))["euler_characteristics"] == [2]
        assert stats["stem_audits"][0]["audit"]["crossing_pairs"] == 0
        assert sum(stats["bytes"].values()) < 4_500_000
        loaded = trimesh.load(p / "all.obj", force="mesh", process=False)
        assert loaded.visual.material.image and len(loaded.faces) == len(mesh.faces)


def test_curve_free_leaf_instances_and_petiole_ownership(scene):
    raw, graph, views, bounds = scene
    blade = np.arange(bounds[2], bounds[3])
    stem = graph.entities[0].stem_graph
    ix = np.r_[blade, blade, stem.surface_ids]
    cloud = GaussianCloud(**{k: value[ix].copy() for k, value in vars(raw).items()})
    cloud.means[len(blade) : 2 * len(blade), 1] += 1.4
    stem = replace(stem, surface_ids=2 * len(blade) + np.arange(len(stem.surface_ids)))
    result = perceive_brep_entities(cloud, [], {"curves": []}, views, BRepConfig(), stem)
    owners = []
    for group in np.array_split(result.gaussian_entity_ids[: 2 * len(blade)], 2):
        owner, count = np.unique(group, return_counts=True)
        best = owner[count.argmax()]
        assert count.max() / len(group) > 0.99
        assert result.entities[best].archetype == PATCH
        owners.append(best)
    assert len(set(owners)) == 2
    assert set(owners) <= {a.leaf_id for a in result.petiole_attachments}


def test_camera_quarantine_and_forest_validation(scene):
    from brep_unified.stem_pipeline import fit_stem_forest

    raw, graph, views, _ = scene
    stem = graph.entities[0].stem_graph
    disguised = replace(views[0], view_name="test_00", split="train")
    with pytest.raises(ValueError):
        fit_stem_forest(stem, [disguised])
    with pytest.raises(ValueError):
        perceive_brep_entities(raw, [], {}, [disguised], BRepConfig(), stem)
    with pytest.raises(ValueError):
        replace(stem, edge_nodes=np.array([[0, 1], [1, 2], [2, 0]]))


def test_leaf_pair_distances_vs_nearest_node_binding(scene):
    from brep_unified.unified_editor import prepare_branch_rig
    from brep_unified.baselines_and_ablations import intra_leaf_strain, point_bound_leaf_pose

    raw,graph,_,_ = scene
    rest,bundle,_ = build_clamped_edge_anchored_cloud(raw,graph,ClampConfig())
    # Place the test blade across the bisector of the two child twigs.
    leaf = max(graph.petiole_attachments, key=lambda p: len(graph.entities[p.leaf_id].gaussian_indices))
    ids = bundle.anchors.indices[bundle.anchors.entity_id == leaf.leaf_id]
    stem = graph.entities[0].stem_graph
    midpoint = stem.source_points(stem.node_xyz[[2,3]]).mean(0)
    rest.means[ids] += midpoint-rest.means[ids].mean(0)
    rig = prepare_branch_rig(rest,graph,bundle)
    commands = [(1,[0,1,0],28.)]
    pose = bend_branch_and_canopy(rest,graph,bundle,commands,rig=rig)
    split = point_bound_leaf_pose(rest,pose.cloud,graph,bundle,rig,commands)
    rigid = intra_leaf_strain(rest,pose.cloud,graph,bundle)
    knn = intra_leaf_strain(rest,split,graph,bundle)
    assert rigid['pairs'] == knn['pairs'] > 0
    assert round(rigid['intra_leaf_strain_rmse'],6) == 0.0
    assert knn['intra_leaf_strain_rmse'] > 1e-4


def test_cli_help_and_release_receipt():
    import json
    import os
    import subprocess
    import sys
    from hashlib import sha256

    cmd = [sys.executable, str(ROOT / "scripts/run_unified_pipeline.py")]
    help_text = subprocess.check_output(cmd + ["--help"], text=True)
    for command in ["perceive", "stems", "clamp", "edit-npr", "export-mesh", "verify-all"]:
        assert command in help_text
        subprocess.run(cmd + [command, "--help"], check=True, stdout=subprocess.DEVNULL)
    final = ROOT / "outputs/final"
    if "UNIFIED_TEST_AUDIT" in os.environ:
        audit = json.loads(Path(os.environ["UNIFIED_TEST_AUDIT"]).read_text())
    else:
        receipt = json.loads((final / "FINAL_VERIFICATION_RECEIPT.json").read_text())
        assert receipt["passed"] and "passed" in receipt["pytest"]["summary"]
        audit = receipt["artifacts"]
    assert audit["master_sha256"] == sha256((final / "UNIFIED_MASTER_REPORT.json").read_bytes()).hexdigest()
    assert len(audit["clamped_plys"]) == 10 and len(audit["mesh_bytes"]) == 7
    assert max(audit["mesh_bytes"].values()) <= 4_500_000
    assert audit["hero_pixels"] == [2400, 1100] and audit["gif_frames"] == 24


@pytest.fixture(scope="module")
def line_fixture():
    from brep_unified.schema_and_io import CalibratedView, ObjectSpaceCurve, CREASE, RIM
    from brep_unified.edge_roles import unit
    from brep_unified.line_asset_refiner import refine_3d_line_assets

    grid = np.linspace(-0.9, 0.9, 91)
    x, y = np.meshgrid(grid, grid)
    xyz = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 2.0)])
    cloud = GaussianCloud(xyz, None, None, None, None, np.ones(len(xyz)), None, None)
    views = []
    for offset, label, split in [
        (0.0, "train_a", "train"),
        (0.08, "train_b", "train"),
        (-0.11, "eval_c", "eval"),
    ]:
        w2c = np.eye(4)
        w2c[0, 3] = -offset
        y, x = np.indices((220, 220))
        wx, wy = (x - 110) / 100 + offset, (y - 110) / 100
        image = 0.18 + 0.45 * ((wy > 0) & (wx < 0.7)) + 0.22 * ((wx > 0) & (wy < 0))
        alpha = np.ones_like(image)
        views.append(
            CalibratedView(
                label,
                split,
                220,
                220,
                200.0,
                200.0,
                110.0,
                110.0,
                w2c,
                np.linalg.inv(w2c),
                np.array([offset, 0, 0]),
                np.repeat(image[..., None], 3, 2).astype("f"),
                alpha,
                2 * alpha,
                2 * alpha,
                0 * alpha,
            )
        )
    curves = []
    for i, (a, b) in enumerate(
        [
            ((-0.7, 0.010), (-0.38, 0.010)),
            ((-0.7, 0.022), (-0.38, 0.022)),
            ((-0.36, 0.010), (0.7, 0.010)),
            ((0.71, 0.016), (0.71, 0.6)),
            ((0.008, -0.5), (0.008, -0.002)),
        ]
    ):
        q = np.column_stack([np.linspace(a, b, 30), np.full(30, 2.0)])
        direction = unit(q[-1] - q[0])
        jitter = 0.006 * np.sin(np.linspace(0, 8 * np.pi, len(q)))
        q += jitter[:, None] * np.array([-direction[1], direction[0], 0])
        role = RIM if i == 0 else CREASE
        curves.append(
            ObjectSpaceCurve(
                i,
                "POLYLINE",
                q,
                unit(np.gradient(q, axis=0)),
                0.018,
                1.0,
                1.0,
                "",
                role,
                70.0,
                0.0,
                0.8,
                0.12,
                True,
                [],
            )
        )
    return cloud, curves, views, refine_3d_line_assets(cloud, curves, {}, views[:2], BRepConfig())


def test_line_asset_refiner_fuses_duplicates_chains_and_snaps_junctions(line_fixture):
    from collections import Counter
    from scipy.spatial import cKDTree
    from brep_unified.line_asset_refiner import refine_3d_line_assets
    from scripts.run_opt_iter1_line_assets import geometry, optical

    cloud, raw, views, (curves, junctions, stats) = line_fixture
    assert stats["duplicates_fused"] >= 1 and stats["links_chained"] >= 1
    degree = Counter(j for c in curves for j in c.junction_ids if j >= 0)
    assert len(curves) == 3 and sorted(degree.values()) == [1, 2]
    t_node = junctions[next(j for j, n in degree.items() if n == 1)]
    (parent,) = [c for c in curves if np.any(np.all(c.points_3d[1:-1] == t_node, axis=1))]
    assert np.ptp(parent.points_3d[:, 0]) > 1.2
    for c in curves:
        for p, j in zip(c.points_3d[[0, -1]], c.junction_ids):
            if j >= 0:
                assert np.linalg.norm(p - junctions[j]) == 0
        np.testing.assert_allclose(np.linalg.norm(c.tangents_3d, axis=1), 1, atol=1e-6)
    tree = cKDTree(cloud.means)
    new = geometry(curves, tree)
    assert new["collinear_pairs"] == 0
    assert new["curvature_jitter"] < geometry(raw, tree)["curvature_jitter"]
    chamfer = lambda lines: optical(lines, views[2:])[0]["heldout_reproj_chamfer_px"]["mean"]
    assert chamfer(curves) < chamfer(raw)
    with pytest.raises(ValueError, match="held-out"):
        refine_3d_line_assets(cloud, raw, {}, views, BRepConfig())


def test_line_asset_roundtrip_npz(line_fixture):
    from brep_unified.line_asset_refiner import load_line_assets, save_line_assets

    curves, junctions, stats = line_fixture[-1]
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = save_line_assets(Path(tmp) / "asset.npz", curves, junctions, stats)
        restored, j, meta = load_line_assets(path)
        with np.load(path, allow_pickle=False) as archive:
            assert all(not archive[k].dtype.hasobject for k in archive)
    np.testing.assert_array_equal(j, junctions)
    assert stats == meta and len(restored) == len(curves)
    for old, new in zip(curves, restored):
        for key, val in vars(old).items():
            np.testing.assert_equal(val, getattr(new, key))


@pytest.mark.parametrize(
    "module", sorted(p.name for p in (ROOT / "brep_unified").glob("*.py") if p.name != "scene_loader.py")
)
def test_line_module_source_hygiene(monkeypatch, module):
    from scripts import source_hygiene

    with TemporaryDirectory(dir=ROOT) as tmp:
        core = Path(tmp) / "brep_unified"
        core.mkdir()
        target = core / module
        original = (ROOT / "brep_unified" / target.name).read_text()
        monkeypatch.setattr(source_hygiene, "ROOT", Path(tmp))
        target.write_text(original)
        assert source_hygiene.source_audit()["python_files"] == 1
        for violation in (
            repr(SCENES[0]),
            repr("ruby_leaf"),
            "import open3d",
            "np.load(path)",
            "np.load(path, allow_pickle=True)",
        ):
            target.write_text(original + "\n" + violation)
            with pytest.raises(ValueError):
                source_hygiene.source_audit()


def test_line_refinement_requires_visible_bridge_and_preserves_anchored_dust(line_fixture):
    from brep_unified.line_asset_refiner import refine_3d_line_assets

    cloud, raw, views, _ = line_fixture
    hidden = replace(views[0], alpha=np.zeros_like(views[0].alpha))
    dust = replace(raw[0], points_3d=np.array([[0.0, 0.4, 2.0], [0.001, 0.4, 2.0]]), opacity=0.1)
    anchored = replace(dust, plane_id=1, points_3d=dust.points_3d + [0.5, 0.0, 0.0])
    curves, _, stats = refine_3d_line_assets(
        cloud, [raw[0], raw[2], dust, anchored], {}, [hidden], BRepConfig()
    )
    assert stats["dust_removed"] == 1 and stats["links_chained"] == 0
    assert any(c.plane_id == 1 for c in curves)


def test_second_fusion_absorbs_track_exposed_by_weighted_centerline(line_fixture):
    from brep_unified.line_asset_refiner import refine_3d_line_assets

    cloud, raw, views, _ = line_fixture
    tracks = []
    for i, offset in enumerate((0.0, 0.065, 0.035)):
        points = np.column_stack((np.linspace(-0.4, 0.4, 21), np.full(21, offset), np.full(21, 2.0)))
        tracks.append(replace(raw[0], curve_id=i, plane_id=0, points_3d=points))
    hidden = replace(views[0], alpha=np.zeros_like(views[0].alpha))
    curves, _, stats = refine_3d_line_assets(cloud, tracks, {}, [hidden], BRepConfig())
    assert [stage["fused"] for stage in stats["passes"]] == [2, 1]
    assert len(curves) == 1


def test_t_junction_uses_closest_segment_point(line_fixture):
    from brep_unified.line_asset_refiner import LineAsset, topology as snap

    base = line_fixture[1][0]
    parent = np.array([[-1.0, 0.0, 2.0], [1.0, 0.0, 2.0]])
    child = np.array([[0.137, 0.5, 2.0], [0.137, 0.003, 2.0]])
    curves = [LineAsset(**vars(replace(base, points_3d=path))) for path in (parent, child)]
    (host, branch), nodes = snap(curves, np.full(2, 0.015))
    assert host.junction_ids == (-1, -1)
    point = nodes[branch.junction_ids[1]]
    np.testing.assert_allclose(point, [0.137, 0, 2], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(branch.points_3d[-1], point)
    assert np.any((host.points_3d[1:-1] == point).all(1))


def test_turning_roughness_distinguishes_curvature_from_jitter(line_fixture):
    from scripts.run_opt_iter1_line_assets import geometry
    from scipy.spatial import cKDTree

    theta = np.linspace(0, 2 * np.pi, 231)
    circle = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    patch = replace(line_fixture[1][0], points_3d=circle)
    metrics = geometry([patch], cKDTree(circle))
    assert metrics["curvature_jitter"] > 10
    assert metrics["curvature_roughness_deg"] < 1e-9


def test_extended_gap_needs_edge_and_surface_support(line_fixture):
    from brep_unified.line_asset_refiner import LineAsset, chain
    from scipy.spatial import cKDTree

    cloud, raw, views, _ = line_fixture
    lines = []
    for lo, hi in [(-0.48, -0.04), (0.04, 0.48)]:
        path = np.column_stack((np.linspace(lo, hi, 9), np.zeros(9), np.full(9, 2.0)))
        lines.append(LineAsset(**vars(replace(raw[0], points_3d=path))))
    tree = cKDTree(cloud.means)
    good = np.zeros_like(views[0].alpha)
    bad = good.copy()
    # Only the center of the gap has an edge in the second camera.
    bad[:, :101] = bad[:, 103:] = 5.0
    maps = [(view, (good, None)) for view in views[:2]]
    spacing = np.full(2, 0.02)
    assert len(chain(lines, spacing, maps, tree)[0]) == 1
    assert len(chain(lines, spacing, [maps[0], (views[1], (bad, None))], tree)[0]) == 2
    assert len(chain(lines, spacing, maps, cKDTree(tree.data + [0.0, 0.0, 1.0]))[0]) == 2


def test_coaxial_fusion_respects_resolved_training_ridges(line_fixture):
    from brep_unified.line_asset_refiner import LineAsset, fuse

    _, raw, views, _ = line_fixture
    lines = []
    for y in (0.0, 0.04):
        path = np.column_stack((np.linspace(-0.3, 0.3, 9), np.full(9, y), np.full(9, 2.0)))
        lines.append(LineAsset(**vars(replace(raw[0], points_3d=path))))
    y = np.indices(views[0].alpha.shape)[0]
    dt = np.minimum(abs(y - 110), abs(y - 114)).astype("f")
    assert len(fuse(lines, np.full(2, 0.02), [(views[0], (dt, None))])[0]) == 2


def test_partial_fusion_keeps_protruding_tail(line_fixture):
    from brep_unified.line_asset_refiner import LineAsset, fuse

    base = line_fixture[1][0]
    paths = []
    for lo, hi in [(0.0, 1.0), (0.71, 1.21)]:
        q = np.column_stack((np.linspace(lo, hi, 30), np.zeros(30), np.full(30, 2.0)))
        paths.append(LineAsset(**vars(replace(base, points_3d=q))))
    counts = {}
    merged, _ = fuse(paths, np.full(2, 0.01), [], counts)
    assert counts == {"absorbed": 1, "unique_tails": 1}
    (tail,) = [c for c in merged if c.points_3d[-1, 0] == 1.21]
    assert 0.95 <= tail.points_3d[0, 0] <= 1.04


def test_role_driven_npr_role_toggles_and_taper(line_fixture):
    from types import SimpleNamespace
    from brep_unified.schema_and_io import ROLES, TEXTURE
    from brep_unified.role_driven_npr import ROLE_NPR_PRESETS, stylize_role_driven_npr

    _, _, views, (assets, _, _) = line_fixture
    p = np.array([[0.0, 0.0, 2.0], [0.18, 0.03, 2.0], [0.36, 0.1, 2.0]])
    j = p[:1]
    curves = [
        replace(assets[0], physical_role=r, points_3d=p, junction_ids=(0, -1), width_world=0.01)
        for r in ROLES
    ]
    raw, _, _, _ = synthetic()
    style = ROLE_NPR_PRESETS["botanical_scientific_plate"]
    for role in ROLES:
        result, counts = stylize_role_driven_npr(
            raw,
            curves,
            j,
            SimpleNamespace(entities=[]),
            None,
            style,
            shaded=raw,
            view=views[0],
            role_overrides={r: r == role for r in ROLES},
            return_counts=True,
        )
        assert counts[role] == len(result.means) - len(raw.means) > 2
        assert all(counts[r] == 0 for r in ROLES if r != role)
        width = result.scales[len(raw.means) :, 1]
        np.testing.assert_allclose(width[-1] / width[0], 0.28, rtol=1e-5)
        np.testing.assert_allclose(result.rgb_dc[-1], style.roles[role].color_rgb, atol=1e-6)
    _, counts = stylize_role_driven_npr(
        raw,
        curves,
        j,
        SimpleNamespace(entities=[]),
        None,
        "sumi_e_minimalist_ink",
        shaded=raw,
        view=views[0],
        return_counts=True,
    )
    assert counts[TEXTURE] == 0 and all(counts[r] > 0 for r in ROLES[:-1])


def test_boundary_clamped_impasto_zero_bleed(scene):
    from brep_unified.schema_and_io import CREASE, RIM
    from brep_unified.role_driven_npr import shade_role_surface

    raw, graph, _, _ = scene
    cloud, bundle, _ = build_clamped_edge_anchored_cloud(raw, graph, ClampConfig())
    # Two intersecting segments absent from the original anchor bundle.
    origin = cloud.means[0] + 0.001
    curves = [
        replace(graph.curves[0], physical_role=r, points_3d=origin + np.array([-d, d]))
        for r, d in [(RIM, np.array([1, 0, 0])), (CREASE, np.array([0, 1, 0]))]
    ]
    out = shade_role_surface(
        cloud,
        curves,
        bundle,
        "boundary_clamped_impasto",
        (np.ones(len(cloud.means)), np.zeros(len(cloud.means))),
    )
    assert np.any(out.scales > 1.01 * cloud.scales.max(1, keepdims=True))
    for c in curves:
        a, b = c.points_3d
        t = ((cloud.means - a) @ (b - a) / np.sum((b - a) ** 2)).clip(0, 1)
        offset = cloud.means - a - t[:, None] * (b - a)
        dist = np.linalg.norm(offset, axis=1)
        axis = offset / np.maximum(dist[:, None], 1e-12)
        ids = np.arange(len(dist))
        assert (spread(cloud, ids, axis) > bundle.kappa * dist).any()
        assert np.all(spread(out, ids, axis) <= bundle.kappa * dist + 1e-7)
    assert audit(out, bundle) == 0


def test_live_contour_rails_and_depth_step(line_fixture):
    from types import SimpleNamespace
    from brep_unified.role_driven_npr import build_dynamic_contour_splats, curved_samples

    cloud, _, views, _ = line_fixture
    v = views[0]
    nodes = np.array([[-0.4, 0, 2], [0.4, 0, 2]])
    stem = SimpleNamespace(
        node_xyz=nodes,
        source_points=np.asarray,
        edge_group=np.array([1]),
        edge_nodes=np.array([[0, 1]]),
        edge_radius=np.full((1, 2), 0.04),
        normalization_scale=1.0,
    )
    e = SimpleNamespace(stem_graph=stem, archetype=STEM)
    graph = SimpleNamespace(entities=[e])
    rails = build_dynamic_contour_splats(cloud, graph, "technical_pen_blueprint", v)
    assert len(rails) == 2
    for block in rails:
        np.testing.assert_allclose(abs(block.means[:, 1]), 0.04, atol=0.0003)
        assert np.max(np.linalg.norm(np.diff(block.means, axis=0), axis=1)) < 0.012
    np.testing.assert_allclose(rails[0].means[:, 1], -rails[1].means[:, 1])
    # A grazing sample needs both a near-side depth step and matching surface depth.
    center = np.linalg.norm(cloud.means - [0, 0, 2], axis=1).argmin()
    samples = np.array([center]), np.array([[1.0, 0.0, 0.0]])
    graph.entities = [SimpleNamespace(stem_graph=None, archetype=PLANE)]
    assert not len(curved_samples(cloud, graph)[0])
    graph.entities = []
    for expected, far in [(0, 2.0), (1, 3.0)]:
        depth = np.full((v.height, v.width), 2.0)
        depth[:, int(v.cx) + 1 :] = far
        blocks = build_dynamic_contour_splats(
            cloud, graph, "technical_pen_blueprint", v, samples=samples, surface_depth=depth
        )
        assert sum(len(block.means) for block in blocks) == expected
    assert not build_dynamic_contour_splats(
        cloud, graph, "technical_pen_blueprint", v, samples=samples, surface_depth=depth + 0.5
    )


def test_role_differentiated_clamping_caps_and_ply_roundtrip():
    from .test_surfaces import slab
    from brep_unified.schema_and_io import CREASE, RIM, TEXTURE, GENERATOR, SharedCreaseEdge
    from brep_unified.unified_clamping import certify_ply_constraints

    raw, graph, _ = slab()
    graph.stats["spacing"] = 0.025
    rim = graph.curves[0]

    def stroke(role, y, cid):
        points = rim.points_3d.copy()
        points[:, 1] = y
        return replace(
            rim, curve_id=cid, physical_role=role, points_3d=points, is_barrier=role in (RIM, CREASE)
        )

    seam = stroke(CREASE, 0, 4)
    graph.curves += [seam, stroke(TEXTURE, 0.46, 5), stroke(GENERATOR, -0.3, 6)]
    graph.shared_creases.append(
        SharedCreaseEdge(0, 0, 1, [4], seam.points_3d, seam.tangents_3d, 90.0, 1.0)
    )
    raw.means[:8, 0] = 0.0
    raw.means[:8, 1] = [0.494, 0.53, 0.01, -0.01, 0.46, -0.3, 0.24, 0.17]
    raw.opacities[[1, 3]] = 0.3
    out, bundle, _ = build_clamped_edge_anchored_cloud(raw, graph, ClampConfig(role_differentiated=True))
    a = bundle.anchors
    for index, k in [(0, 0.42), (2, 0.56), (3, 0.56)]:
        selected = a.source_indices == index
        assert selected.any() and a.clamped[selected].all()
        assert np.all(a.kappa_row[selected] == k)
    assert a.halo[a.indices == 1].item()
    assert not a.halo[a.source_indices == 3].any()
    assert out.opacities[1] == pytest.approx(0.14 * raw.opacities[1])
    for name, values in vars(raw).items():
        assert values[4:8].tobytes() == getattr(out, name)[4:8].tobytes()
    with TemporaryDirectory(dir=ROOT) as directory:
        path = Path(directory)
        certify_ply_constraints(out, bundle)
        loaded = load_gaussian_ply(save_gaussian_ply(path / "result.ply", out))
        saved = load_anchor_bundle(save_anchor_bundle(path / "result.npz", bundle))
        np.testing.assert_array_equal(saved.anchors.kappa_row, a.kappa_row)
        assert audit(loaded, saved) == 0
        mask = a.constraint_mask
        assert (
            spread(loaded, a.indices[mask], a.inward_normal_3d[mask])
            <= a.kappa_row[mask] * a.d_perp[mask]
        ).all()


def test_v06_interior_barrier_junction_retains_precision_in_graph():
    from .test_surfaces import slab
    from brep_unified.entity_perceiver import Barriers, fit_boundary
    from brep_unified.line_asset_refiner import LineAsset
    from brep_unified.unified_clamping import boundary, chart, reconstruct
    from brep_unified.schema_and_io import EntityKernelAnchor

    raw, graph, _ = slab()
    entity = graph.entities[0]
    theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    ring = np.c_[0.5 * np.cos(theta), 0.5 * np.sin(theta), np.full(len(theta), 2.0)]
    # The junction is inside a polyline and is deliberately not representable in float32.
    corner = ring[27] + [0.000000012345, 0, 0]
    points = np.vstack((ring[10], corner, ring[40]))
    curve = LineAsset(
        **(vars(graph.curves[0]) | dict(points_3d=points, tangents_3d=np.gradient(points, axis=0)))
    )
    graph.curves = [curve]
    fit_boundary(entity, ring, Barriers([curve], corner[None]), 0.006)
    with TemporaryDirectory(dir=ROOT) as tmp:
        saved = load_brep_graph(save_brep_graph(Path(tmp) / "graph.npz", graph))
    assert saved.curves[0].junction_ids == (-1, -1)
    e = saved.entities[0]
    assert (e.boundary_loops_3d[0] == corner).all(1).any()
    assert 48 < len(boundary(e)) <= 96
    ids = np.arange(len(raw.means))
    a = EntityKernelAnchor(
        ids, ids, np.zeros_like(ids), *chart(e, raw.means), np.ones(len(ids)), ids < 0, ids < 0
    )
    assert a.mvc.shape[1] == len(boundary(e))
    np.testing.assert_allclose(reconstruct(e, a), raw.means, atol=1e-6)


def test_botanical_organ_lines_watertight_petiole_midrib_and_zero_overshoot(scene):
    from dataclasses import asdict
    import cv2
    from shapely.geometry import Polygon, LineString
    from brep_unified.botanical_line_assets import (
        build_botanical_line_assets,
        load_botanical_line_assets,
        save_botanical_line_assets,
    )
    from brep_unified.edge_roles import project
    from brep_unified.schema_and_io import PetioleAttachment

    cloud, graph, views, bounds = scene
    idx = np.arange(bounds[2], bounds[3])
    u, v = cloud.means[idx, :2].T
    # Cut deep, periodic sinuses in a cambered blade while retaining its pointed tips.
    idx = idx[abs(v) < 0.49 - 0.23 * (0.5 + 0.5 * np.cos(7 * np.pi * (u - 3))) ** 4]
    stem = next(e for e in graph.entities if e.archetype == STEM)
    leaf = replace(
        next(e for e in graph.entities if e.archetype == PATCH),
        gaussian_indices=idx,
        local_origin=np.array([3.0, 0, 0]),
        local_axes=np.eye(3),
    )
    graph = replace(
        graph,
        entities=[stem, leaf],
        petiole_attachments=[PetioleAttachment(leaf.entity_id, stem.entity_id, 2)],
    )
    view = views[0]
    rgb = np.full_like(view.rgb, 0.3)
    for x in np.linspace(2.25, 3.55, 5):
        for sign in [-1, 1]:
            path = np.array(
                [[x, 0, 0.15 * (x - 3) ** 2], [x + 0.25, 0.30 * sign, 0.15 * (x + 0.25 - 3) ** 2]]
            )
            uv, _ = project(path, view)
            cv2.polylines(rgb, [uv.round().astype("i")], False, (0.95, 0.95, 0.95), 2)
    training = [replace(view, rgb=rgb)]
    result = build_botanical_line_assets(
        cloud, graph, graph.curves, synthetic()[1], training, BRepConfig()
    )
    (record,) = result.leaf_records
    rim = result.curves[record["margin_curve_id"]]
    mid = result.curves[record["midrib_curve_id"]]
    assert rim.is_closed_margin and rim.is_barrier
    assert mid.vein_order == 1 and mid.parent_node_id == 2
    junction = result.junctions_3d[record["petiole_junction_id"]]
    for p in [rim.points_3d[0], rim.points_3d[-1], mid.points_3d[0]]:
        np.testing.assert_array_equal(p, junction)
    polygon = Polygon(rim.points_3d[:, :2])
    assert polygon.is_valid and polygon.area < 0.94 * polygon.convex_hull.area
    assert record["lateral_vein_curve_ids"]
    for i in [mid.curve_id, *record["lateral_vein_curve_ids"]]:
        c = result.curves[i]
        assert not c.is_barrier and polygon.buffer(1e-10).covers(LineString(c.points_3d[:, :2]))
        if c.vein_order == 2:
            assert np.linalg.norm(mid.points_3d - c.points_3d[0], axis=1).min() < 1e-6
            np.testing.assert_array_equal(c.points_3d[0], result.junctions_3d[c.junction_ids[0]])
    assert len(result.stem_limbs) == 3
    for limb in result.stem_limbs:
        assert len(limb["contour_curve_ids"]) == 2
        for i in limb["contour_curve_ids"]:
            c = result.curves[i]
            np.testing.assert_allclose(c.radii_3d, 0.06)
            np.testing.assert_allclose(
                np.linalg.norm(c.points_3d - limb["spine_3d"], axis=1), c.radii_3d
            )
    with TemporaryDirectory(dir=ROOT) as directory:
        path = save_botanical_line_assets(Path(directory) / "assets.npz", result)
        with np.load(path, allow_pickle=False) as archive:
            assert all(not archive[k].dtype.hasobject for k in archive)
        np.testing.assert_equal(asdict(result), asdict(load_botanical_line_assets(path)))
    with pytest.raises(ValueError, match="held-out"):
        build_botanical_line_assets(cloud, graph, [], {}, [replace(view, split="eval")], BRepConfig())


def test_botanical_dual_axis_clamping_margin_sheet_halo_and_ply_roundtrip():
    from types import SimpleNamespace
    from brep_unified.botanical_line_assets import BotanicalLineAssetBundle
    from brep_unified.botanical_clamping import (
        build_botanical_dual_axis_clamped_cloud,
        audit_botanical_dual_axis_cloud,
    )
    from brep_unified.schema_and_io import PATCH, RIM, TEXTURE
    from .test_surfaces import slab

    raw, graph, _ = slab()
    e = graph.entities[0]
    e.archetype = PATCH
    e.periodic_ctrl_2d = e.boundary_loops_3d[0][:, :2]
    e.camber_coeffs = np.zeros(6)
    loop = np.array(
        [
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [0.1, 0.5],
            [0.1, 0],
            [-0.1, 0],
            [-0.1, 0.5],
            [-0.5, 0.5],
            [-0.5, -0.5],
        ]
    )
    lines = BotanicalLineAssetBundle()
    rim = lines.add(np.c_[loop, np.full(len(loop), 2)], RIM, 0, 0.002, is_closed_margin=True)
    lines.add(np.array([[-0.3, -0.4, 2], [-0.3, 0.499, 2]]), TEXTURE, 0, 0.005, vein_order=1)
    lines.leaf_records.append(dict(entity_id=0, margin_curve_id=rim))
    raw.means[:5, :2] = [[0.12, 0.2], [0.08, 0.2], [-0.3, -0.3], [-0.3, 0.49], [0.099, 0.2]]
    raw.opacities[1] = 0.4
    raw.opacities[4] = 0.85
    # An exterior splat next to a foreign opaque core is protected. A foreign
    # translucent neighbor at the first test point does not veto attenuation.
    from brep_unified.schema_and_io import RESIDUAL

    foreign = np.array([7, 8])
    graph.gaussian_entity_ids[foreign] = 1
    e.gaussian_indices = np.setdiff1d(e.gaussian_indices, foreign)
    graph.entities.append(replace(e, entity_id=1, archetype=RESIDUAL, gaussian_indices=foreign))
    raw.means[[5, 7], :2] = [[0.08, 0.37], [0.081, 0.37]]
    raw.means[8, :2] = raw.means[1, :2]
    raw.opacities[[5, 7, 8]] = [0.4, 0.75, 0.5]
    # A sheet-only violation falls inside the band with an already valid margin.
    raw.means[6, :2] = [0.18, 0.25]
    raw.scales[:, 2] = 0.11
    v = SimpleNamespace(view_name="train_fixture", split="train")
    with pytest.raises(ValueError):
        build_botanical_dual_axis_clamped_cloud(
            raw, graph, lines, [SimpleNamespace(view_name="test_fixture", split="eval")]
        )
    fixed, b, _ = build_botanical_dual_axis_clamped_cloud(raw, graph, lines, [v])
    a = b.anchors
    assert a.d_perp[a.indices == 1].item() == pytest.approx(-0.02)
    assert a.halo[a.indices == 1].item() and fixed.opacities[1] == pytest.approx(0.032)
    assert not a.halo[a.indices == 5].item()
    assert fixed.opacities[5] == raw.opacities[5]
    assert a.clamped[a.indices == 6].item() and not a.ribbon[a.indices == 6].item()
    assert fixed.scales[6].max() < raw.scales[6].max()
    assert a.edge_centerline[a.indices == 4].item()
    assert a.ribbon[a.indices == 0].item()
    for name, val in vars(raw).items():
        assert val[2:4].tobytes() == getattr(fixed, name)[2:4].tobytes()
    with TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp)
        fixed = load_gaussian_ply(save_gaussian_ply(root / "plant.ply", fixed))
        b = load_anchor_bundle(save_anchor_bundle(root / "plant.npz", b))
        assert audit(fixed, b) == 0
        assert not any(audit_botanical_dual_axis_cloud(fixed, b).values())
        ids, n, cap = b.additional_constraints[0]
        assert 0 in ids and np.all(spread(fixed, ids, n) <= cap)
        fixed.scales[0] *= 10
        assert audit_botanical_dual_axis_cloud(fixed, b)["sheet"] > 0


@pytest.fixture(scope="module")
def botanical_wind_fixture(scene):
    from brep_unified.botanical_line_assets import build_botanical_line_assets
    from brep_unified.botanical_clamping import build_botanical_dual_axis_clamped_cloud
    from brep_unified.botanical_aeroelastic_wind import build_botanical_wind_rig

    raw, graph, views, bounds = scene
    stem = next(e for e in graph.entities if e.archetype == STEM)
    radius = stem.stem_graph.edge_radius.copy()
    radius[0] *= 3
    entities = list(graph.entities)
    entities[stem.entity_id] = replace(stem, stem_graph=replace(stem.stem_graph, edge_radius=radius))
    leaf = next(e for e in graph.entities if e.archetype == PATCH)
    ids = leaf.gaussian_indices
    u, v = raw.means[ids, :2].T
    ids = ids[abs(v) < 0.51 - 0.21 * (0.5 + 0.5 * np.cos(7 * np.pi * u)) ** 4]
    entities[leaf.entity_id] = replace(leaf, gaussian_indices=ids)
    graph = replace(graph, entities=entities)
    lines = build_botanical_line_assets(raw, graph, graph.curves, synthetic()[1], views, BRepConfig())
    fixed, bundle, _ = build_botanical_dual_axis_clamped_cloud(raw, graph, lines, views)
    return build_botanical_wind_rig(fixed, graph, bundle, lines), views[0]


def test_botanical_wind_ei_r4_zero_detachment_and_anisotropic_flutter(botanical_wind_fixture):
    from brep_unified.botanical_aeroelastic_wind import step_botanical_aeroelastic_wind
    from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud

    rig, _ = botanical_wind_fixture
    np.testing.assert_allclose((rig.air.k * rig.air.d).sum(1), 0, atol=1e-12)
    first = step_botanical_aeroelastic_wind(rig, 0.0)
    np.testing.assert_array_equal(
        first.cloud.means, step_botanical_aeroelastic_wind(rig, 2 * np.pi).cloud.means
    )
    for phase in [0.0, 1.4, 3.1]:
        pose = step_botanical_aeroelastic_wind(rig, phase)
        m = pose.metrics
        assert m["petiole_stem_detachment_max"] == m["basal_support_drift_max"] == 0
        assert m["fork_collar_gap_max"] < 1e-12
        assert m["petiole_curve_closure_max"] < 1e-6
        assert m["line_to_leaf_detachment_max"] < 1e-6
        assert m["midrib_arc_length_drift_pct"] < 0.1
        assert m["margin_flutter"] > m["midrib_flutter"]
        assert pose.angles[1] > pose.angles[0]
        assert audit(pose.cloud, pose.bundle) == 0
        assert not any(audit_botanical_dual_axis_cloud(pose.cloud, pose.bundle).values())


def test_botanical_npr_radius_scaled_stems_hierarchical_veins_and_zero_bleed(botanical_wind_fixture):
    from brep_unified.botanical_line_assets import ORGAN
    from brep_unified.botanical_npr import (
        BOTANICAL_NPR_PRESETS,
        botanical_ribbons,
        stylize_botanical_cloud_npr,
    )
    from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud
    from brep_unified.schema_and_io import GENERATOR, TEXTURE

    rig, view = botanical_wind_fixture
    preset = BOTANICAL_NPR_PRESETS["herbarium_scientific_plate"]

    def widths(lines, key):
        ink = botanical_ribbons(lines, preset, view)
        return np.median(ink[key].scales[:, 1])

    # Reference radius uses the full forest, even when isolating a single rail.
    rails = [c for c in rig.lines.curves if c.stem_limb_id >= 0]
    branches = sorted(rails, key=lambda c: np.median(c.radii_3d))
    assert widths(replace(rig.lines, curves=[branches[-1]]), GENERATOR) > widths(
        replace(rig.lines, curves=[branches[0]]), GENERATOR
    )
    primary = next(c for c in rig.lines.curves if c.vein_order == 1)
    lateral = replace(primary, vein_order=2)
    assert widths(replace(rig.lines, curves=[primary]), TEXTURE) > widths(
        replace(rig.lines, curves=[lateral]), TEXTURE
    )
    single = replace(rig.lines, curves=[primary])
    empty_surface = botanical_ribbons(single, preset, view, surface_alpha=np.zeros_like(view.alpha))
    assert not empty_surface[TEXTURE].opacities.any()
    disconnected = replace(primary, disconnected_segments=list(range(len(primary.points_3d) - 1)))
    assert not botanical_ribbons(replace(single, curves=[disconnected]), preset, view)
    light = (np.ones(len(rig.cloud.means)), np.zeros(len(rig.cloud.means)))
    for style in ("sumi_e_botanical_minimal", "botanical_impasto_clamped"):
        cloud, counts = stylize_botanical_cloud_npr(
            rig.cloud, rig.graph, rig.bundle, rig.lines, style, light, view, return_counts=True
        )
        assert counts[ORGAN[TEXTURE]] == 0
        assert not any(audit_botanical_dual_axis_cloud(cloud, rig.bundle).values())


def test_botanical_blade_covariance_derivative(botanical_wind_fixture):
    from brep_unified.botanical_aeroelastic_wind import _blade, _material

    rig, _ = botanical_wind_fixture
    leaf = max(rig.leaves, key=lambda l: len(l.ids))
    m = leaf.material
    # Interior of a midrib segment, away from a projection endpoint.
    candidates = np.flatnonzero((m.t[: len(leaf.ids)] > 0.2) & (m.t[: len(leaf.ids)] < 0.8))
    idx = candidates[len(candidates) // 2]
    x = m.x[idx : idx + 1]
    veins = [c.points_3d for c in leaf.owned if c.vein_order == 2]

    def mapped(q):
        material = _material(q, leaf.spine, veins, leaf.width)
        return _blade(rig, leaf, 0.7, leaf.spine[0], np.eye(3), False, material=material)[0][0]

    eps = 1e-7 * leaf.width
    jac = _blade(rig, leaf, 0.7, leaf.spine[0], np.eye(3), False)[1][idx]
    numerical = np.column_stack([(mapped(x + h) - mapped(x - h)) / (2 * eps) for h in eps * np.eye(3)])
    np.testing.assert_allclose(jac, numerical, atol=2e-6)


def test_zeroshot_color_agnostic_stem_and_pipeline():
    from scipy.spatial.transform import Rotation
    from brep_unified.botanical_zeroshot import (
        prepare_zeroshot_plant_bundle,
        run_zeroshot_botanical_full_pipeline,
    )
    from brep_unified.stem.geometry import normalize, limbs
    from brep_unified.schema_and_io import cloud_from_rows, cloud_rows
    from scripts.run_botanical_iter1_lines import anatomy

    parts, normals = [], []
    for base, tip in (
        ([0, 0, 0], [0, 0, 1]),
        ([0, 0, 0.62], [0.22, 0, 0.82]),
        ([0, 0, 0.82], [-0.22, 0, 1.04]),
    ):
        axis = normalize(np.subtract(tip, base))
        side = normalize(np.cross(axis, [0, 1, 0]))
        t, phi = np.meshgrid(np.linspace(0, 1, 80), np.arange(8) * np.pi / 4)
        normal = np.cos(phi.ravel())[:, None] * side + np.sin(phi.ravel())[:, None] * np.cross(
            axis, side
        )
        parts.append(base + t.ravel()[:, None] * np.subtract(tip, base) + 0.012 * normal)
        normals.append(normal)
    for sign, h in ((1, 0.82), (-1, 1.04)):
        u, v = np.meshgrid(np.linspace(-1, 1, 45), np.linspace(-1, 1, 25))
        mask = u * u + v * v <= 1
        u, v = u[mask], v[mask]
        parts.append(
            np.c_[sign * (0.22 + 0.27 * (u + 1)), 0.16 * v, h + 0.10 * (1 - u * u) + 0.025 * v * v]
        )
        normals.append(normalize(np.c_[sign * 0.2 * u / 0.27, -0.05 * v / 0.16, np.ones(len(u))]))
    xyz, n = np.vstack(parts), np.vstack(normals)
    tangent = normalize(np.cross(n, np.eye(3)[abs(n).argmin(1)]))
    rot = Rotation.from_matrix(np.stack((tangent, np.cross(n, tangent), n), axis=2))
    raw = synthetic()[0]
    rows = np.repeat(cloud_rows(raw)[:1], len(xyz))
    for i, k in enumerate("xyz"):
        rows[k] = xyz[:, i]
    for i, c in enumerate([0.85, 0.12, 0.15]):
        rows[f"f_dc_{i}"] = (c - 0.5) / 0.28209479
        rows[f"scale_{i}"] = np.log([0.012, 0.012, 0.002][i])
    for i, q in enumerate(rot.as_quat()[:, [3, 0, 1, 2]].T):
        rows[f"rot_{i}"] = q
    for i in range(45):
        rows[f"f_rest_{i}"] = 0
    with TemporaryDirectory(dir=ROOT) as temp:
        path = save_gaussian_ply(Path(temp) / "plant.ply", cloud_from_rows(rows))
        bundle = prepare_zeroshot_plant_bundle(path, "test", n_train=4, n_eval=1, image_size=144)
        stem = bundle.stem_graph
        assert list(limbs(stem.model())) and len(stem.edge_nodes) == len(stem.node_xyz) - 1
        assert stem.edge_radius.min() > 0 and len(stem.surface_ids) > 0
        assert np.bincount(stem.edge_nodes.ravel()).max() >= 3
        assert stem.source_to_canonical_rotation[2, 2] > 0.5
        assert set(stem.surface_ids) <= set(range(len(bundle.cloud.means)))

        def inspect(b, g, stem, lines, c, stats, d):
            assert len(lines.leaf_records) >= 2
            assert anatomy(lines, g)["vein_margin_overshoot_pct"] == 0

        record = run_zeroshot_botanical_full_pipeline(bundle, temp, on_static=inspect)
        assert not any(record["clamping"]["violations"].values())
        for frame in record["wind"]["wind"]["coupled"]:
            assert frame["petiole_stem_detachment_max"] < 1e-12
            assert not any(frame["violations"].values())


def test_blade_margin_rejects_outlier_bridging_chord():
    from types import SimpleNamespace
    from brep_unified.botanical_line_assets import Blade, BotanicalLineAssetBundle, _leaf_assets

    x, y = np.meshgrid(np.arange(-12, 13), np.arange(-6, 7))
    inside = (x / 12) ** 2 + (y / 6) ** 2 <= 1
    body = np.c_[x[inside], y[inside], np.zeros(inside.sum())]
    points = np.vstack((body, [40, 0, 0]))
    entity = SimpleNamespace(local_origin=np.zeros(3), local_axes=np.eye(3), entity_id=1)
    blade = Blade(points, entity)
    cloud = SimpleNamespace(means=points, scales=np.ones_like(points))
    lines = BotanicalLineAssetBundle()
    _leaf_assets(lines, [], entity, cloud, np.arange(len(points)), 0, points[-1], [], [], blade)
    rec = lines.leaf_records[0]
    p = lines.curves[rec["margin_curve_id"]].points_3d
    assert np.max(np.linalg.norm(np.diff(p, axis=0), axis=1)) <= 8.0 * blade.spacing
    assert p[:, 0].max() <= 12
    np.testing.assert_array_equal(p[0], p[-1])
    np.testing.assert_array_equal(p[0], body[np.linalg.norm(body - points[-1], axis=1).argmin()])


def test_separate_supported_blades_keep_their_own_margins():
    from types import SimpleNamespace
    from brep_unified.botanical_line_assets import Blade

    x, y = np.meshgrid(np.arange(12), np.arange(7))
    sheet = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    points = np.vstack((sheet, sheet + [24, 0, 0]))
    entity = SimpleNamespace(local_origin=np.zeros(3), local_axes=np.eye(3))
    groups = Blade(points, entity).surface_groups(points, 45)
    assert len(groups) == 2
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(points)))
    for group in groups:
        assert np.ptp(points[group, 0]) == 11


def test_residual_blade_and_unowned_samples_follow_gaussians(botanical_wind_fixture):
    from brep_unified.botanical_aeroelastic_wind import build_botanical_wind_rig, step_botanical_aeroelastic_wind
    from brep_unified.schema_and_io import RESIDUAL

    rest, _ = botanical_wind_fixture
    leaf = next(leaf for leaf in rest.leaves if not leaf.grounded)
    eid = leaf.record["entity_id"]
    entities = list(rest.graph.entities)
    entities[eid] = replace(entities[eid], archetype=RESIDUAL)
    graph = replace(rest.graph, entities=entities)
    curves = list(rest.lines.curves)
    rim = leaf.record["margin_curve_id"]
    curves[rim] = replace(curves[rim], entity_id=-1)
    ids = entities[eid].gaussian_indices[::5]
    stem_ids = rest.bundle.stem_anchors.ids[::5]
    mixed_ids = np.r_[ids, stem_ids]
    for owner, samples in ((eid, ids), (-1, mixed_ids)):
        curves.append(replace(curves[rim], curve_id=len(curves), entity_id=owner,
                              is_closed_margin=False, points_3d=rest.cloud.means[samples].copy(),
                              junction_ids=(-1, -1)))
    lines = replace(rest.lines, curves=curves)
    rig = build_botanical_wind_rig(rest.cloud, graph, rest.bundle, lines, "swirling_squall")
    for phase in (0.7, 2.1, 4.3):
        pose = step_botanical_aeroelastic_wind(rig, phase)
        for curve, samples in zip(pose.lines.curves[-2:], (ids, mixed_ids)):
            error = np.linalg.norm(curve.points_3d - pose.cloud.means[samples], axis=1)
            assert error.max() < 1e-6
        assert len(ids) - 1 in pose.lines.curves[-1].disconnected_segments
        assert np.max(abs(pose.cloud.means[ids] - rest.cloud.means[ids])) > 1e-5
        assert pose.metrics["petiole_curve_closure_max"] < 1e-6


def test_basal_vessel_requires_closed_perimeter_at_root(scene):
    from brep_unified.entity_perceiver import basal_vessel

    stem = next(e.stem_graph for e in scene[1].entities if e.archetype == STEM)
    root = stem.source_points(stem.node_xyz[stem.anchor_node])[0]
    axes = stem.source_to_canonical_rotation
    theta = np.linspace(-np.pi, np.pi, 128, endpoint=False)
    ring = root + np.c_[np.cos(theta), np.sin(theta), np.zeros(len(theta))] @ axes
    points = np.vstack((ring, ring - 0.5 * axes[2], root + axes[2]))
    mask, _ = basal_vessel(ring, points, stem, 0.01)
    assert mask[:-1].all() and not mask[-1]
    assert basal_vessel(ring + axes[2], points, stem, 0.01) is None
    assert basal_vessel(ring[:60], points, stem, 0.01) is None


def test_wind_v3_damped_inertia_phase_lag_and_smooth_beam(botanical_wind_fixture):
    from copy import copy
    from types import SimpleNamespace
    from brep_unified import botanical_aeroelastic_wind as wind
    from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud

    # A straight, uniformly loaded beam isolates mechanical lag from wind advection.
    n = 12
    nodes = np.column_stack([np.zeros((n + 1, 2)), np.arange(n + 1)])
    tree = SimpleNamespace(
        nodes=nodes,
        parent=np.r_[0, np.arange(n)],
        depth=nodes[:, 2],
        child=np.arange(1, n + 1),
        primary=np.arange(n),
        edges=np.column_stack([np.arange(n), np.arange(1, n + 1)]),
        radii=np.ones((n, 2)),
        grounded_nodes=np.zeros(n + 1, bool),
    )
    air = SimpleNamespace(
        cfg=wind.BotanicalWindConfig(),
        sample=lambda x, t: (None, None, None, np.tile([1 + 0.4 * np.cos(t), 0, 0], (len(x), 1))),
    )
    beam = SimpleNamespace(
        tree=tree,
        centers=nodes[1:] - 0.5,
        leaves=[],
        air=air,
        moment=np.linspace(1.2, 0.8, n),
        compliance=np.ones(n),
    )
    wind._prepare_modes(beam, np.ones(n), np.ones(n), np.ones(n))
    phases = 2 * np.pi * np.arange(512) / 512
    angles = np.stack([wind._branch_load(beam, t)[2] for t in phases])
    lag = np.argmax(angles.sum(1)) * air.cfg.loop_seconds / len(phases)
    assert 0 < lag < 0.25
    assert 6 < np.rad2deg(angles.sum(1).max()) < 13
    assert np.max(angles / angles.mean(1, keepdims=True)) < 1.25

    rig, _ = botanical_wind_fixture
    leaf = copy(max(rig.leaves, key=lambda obj: obj.material.arc[-1]))
    leaf.modes = np.zeros_like(leaf.modes)
    leaf.modes[0, 2] = np.deg2rad(40) / leaf.soft
    d = np.diff(leaf.spine, axis=0)
    mid = leaf.spine[:-1] + 0.5 * d
    gauge = wind.unit(np.cross(wind.unit(d), leaf.sides)) * (1e-4 * leaf.width)
    sample = wind._material(np.vstack([leaf.spine, mid, mid + gauge]), leaf.spine, [], leaf.width)
    points = wind._blade(rig, leaf, 0, leaf.spine[0], np.eye(3), False, False, sample)[0]
    spine, a, b = np.split(points, [len(d) + 1, 2 * len(d) + 1])
    np.testing.assert_allclose(np.linalg.norm(a - b, axis=1), np.linalg.norm(gauge, axis=1), rtol=0.005)
    assert abs(wind.dot(wind.unit(b - a), wind.unit(np.diff(spine, axis=0)))).max() < 0.005

    audited = wind.step_botanical_aeroelastic_wind(rig, 0.7)
    fast = wind.step_botanical_aeroelastic_wind(rig, 0.7, diagnostics=False)
    for key in ("means", "quats_wxyz", "scales"):
        np.testing.assert_array_equal(getattr(audited.cloud, key), getattr(fast.cloud, key))
    with TemporaryDirectory(dir=ROOT) as directory:
        loaded = load_gaussian_ply(save_gaussian_ply(Path(directory) / "wind.ply", fast.cloud))
        assert not any(audit_botanical_dual_axis_cloud(loaded, fast.bundle).values())


def test_wind_modal_transfer_frequency_and_loop_period():
    from brep_unified.botanical_aeroelastic_wind import _evaluate, _response

    phases = 2 * np.pi * np.arange(64) / 64
    f0, damping, period = 1.6, 0.25, 3.0
    harmonic = 6
    force = (1 + np.cos(harmonic * phases))[:, None, None]
    modes = _response(force, f0, damping, period)
    ratio = harmonic / (f0 * period)
    expected = 1 / (1 - ratio**2 + 2j * damping * ratio)
    for t in (0.0, 0.37, 2.0, 2 * np.pi):
        np.testing.assert_allclose(_evaluate(modes, t), 1 + (expected * np.exp(1j * harmonic * t)).real)
    with pytest.raises(ValueError):
        _response(force, f0, damping, 0.0)


def test_wind_petiole_extension_meets_parent_pose(botanical_wind_fixture):
    from copy import copy
    from types import SimpleNamespace
    from brep_unified import botanical_aeroelastic_wind as wind

    rig, _ = botanical_wind_fixture
    leaf = copy(max(rig.leaves, key=lambda obj: obj.material.arc[-1]))
    base = leaf.spine[0]
    stalk = leaf.width * leaf.tangents[0]
    parent = base - stalk
    tree = SimpleNamespace(nodes=rig.tree.nodes.copy())
    tree.nodes[leaf.node] = parent
    fixture = SimpleNamespace(tree=tree, air=rig.air)
    leaf.modes = np.zeros_like(leaf.modes)
    leaf.modes[0, 0] = np.deg2rad(24) / leaf.soft
    points = np.array([parent, base - 0.35 * stalk, base])
    material = wind._material(points, leaf.spine, [], leaf.width)
    branch = wind.rotation(np.array([0.13, -0.22, 0.05]))
    anchor = base + np.array([0.08, 0.02, -0.01])
    posed = wind._blade(fixture, leaf, 0.7, anchor, branch, False, False, material)[0]
    np.testing.assert_allclose(posed[0], anchor - branch @ stalk, atol=1e-12)
    np.testing.assert_allclose(posed[-1], anchor, atol=1e-12)
    assert np.linalg.norm(posed[1] - (anchor - 0.35 * branch @ stalk)) > 0.001 * leaf.width


def test_sessile_physical_attachment_and_reload(botanical_wind_fixture, tmp_path):
    from brep_unified import botanical_aeroelastic_wind as wind
    from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud

    rest, _ = botanical_wind_fixture
    record = dict(rest.lines.leaf_records[0], parent_node_id=3)
    lines = replace(rest.lines, leaf_records=[record])
    rig = wind.build_botanical_wind_rig(rest.cloud, rest.graph, rest.bundle, lines)
    leaf = rig.leaves[0]
    r = rig.tree
    assert leaf.parent_kind == "stem" and leaf.node == 2 != record["parent_node_id"]
    assert (leaf.spine[0] - r.nodes[leaf.node]) @ leaf.tangents[0] <= 0
    phase = 0.0
    pose = wind.step_botanical_aeroelastic_wind(rig, phase)
    vec, radius, _ = wind._branch_load(rig, phase)
    frames = wind._collar_frames(r, vec, radius)
    rigid = wind._collars(r, leaf.spine[-1:], np.array([leaf.node]), frames, radius)[0][0]
    assert np.linalg.norm(pose.lines.leaf_records[0]["apex_3d"] - rigid) > 2 * r.surface.spacing
    assert len(leaf.interface) and pose.metrics["stem_leaf_interface_tear_max_sp"] < 0.25
    assert pose.metrics["min_det_j"] > 0
    loaded = load_gaussian_ply(save_gaussian_ply(tmp_path / "gust.ply", pose.cloud))
    assert not any(audit_botanical_dual_axis_cloud(loaded, pose.bundle).values())
    ids, normal, cap = pose.bundle.additional_constraints[-1]
    assert (spread(loaded, ids, normal) <= cap).all()


def test_chained_contact_and_curve_parity(botanical_wind_fixture):
    from brep_unified import botanical_aeroelastic_wind as wind

    rest, _ = botanical_wind_fixture
    # Duplicate a chart beyond the tip, pointing its metadata across air.
    rec = rest.lines.leaf_records[0]
    source = rest.graph.entities[rec["entity_id"]]
    ids = source.gaussian_indices
    shift = np.array([2.0, 0, 0])
    cloud = replace(rest.cloud, **{k: np.concatenate([v, v[ids]]) for k, v in vars(rest.cloud).items()})
    new_ids = len(rest.cloud.means) + np.arange(len(ids))
    cloud.means[new_ids] += shift
    eid = len(rest.graph.entities)
    child = replace(source, gaussian_indices=new_ids, entity_id=eid)
    graph = replace(
        rest.graph,
        entities=[*rest.graph.entities, child],
        gaussian_entity_ids=np.r_[rest.graph.gaussian_entity_ids, np.full(len(ids), eid)],
    )
    curves = list(rest.lines.curves)
    new = dict(rec, entity_id=eid, parent_node_id=3, lateral_vein_curve_ids=[])
    for key in ("margin_curve_id", "midrib_curve_id"):
        c = curves[rec[key]]
        new[key] = len(curves)
        curves.append(
            replace(
                c,
                points_3d=c.points_3d + shift,
                curve_id=len(curves),
                junction_ids=(-1, -1),
                entity_id=eid,
            )
        )
    lines = replace(rest.lines, curves=curves, leaf_records=[new, rec])
    rig = wind.build_botanical_wind_rig(cloud, graph, rest.bundle, lines)
    leaf = rig.leaves[0]
    assert leaf.parent_kind == "leaf" and leaf.parent_id == rec["entity_id"]
    assert rig.tree.order[-1] is leaf
    assert rig.tree.surface.groups["parent_child_interface"].any()
    full = wind.step_botanical_aeroelastic_wind(rig, 0.0)
    fast = wind.step_botanical_aeroelastic_wind(rig, 0.0, diagnostics=False)
    np.testing.assert_array_equal(full.cloud.means, fast.cloud.means)
    for a, b in zip(full.lines.curves, fast.lines.curves):
        np.testing.assert_array_equal(a.points_3d, b.points_3d)
    assert full.metrics["parent_child_interface_tear_max_sp"] < 0.25
    assert full.metrics["in_leaf_tear_max_sp"] < 1.5
    assert full.metrics["min_det_j"] > 0
    assert full.metrics["line_to_leaf_detachment_max"] < 1e-6


def test_drooping_aerial_leaf_keeps_its_stem(botanical_wind_fixture):
    from brep_unified import botanical_aeroelastic_wind as wind

    rest, _ = botanical_wind_fixture
    means = rest.cloud.means.copy()
    ids = rest.leaves[0].ids
    droop = ids[means[ids, 0] > 3.9]
    assert 0 < len(droop) < 0.05 * len(ids)
    means[droop, 2] -= 2
    rig = wind.build_botanical_wind_rig(
        replace(rest.cloud, means=means), rest.graph, rest.bundle, rest.lines
    )
    leaf = rig.leaves[0]
    assert not leaf.grounded and not rig.tree.support[leaf.ids].any()
    pose = wind.step_botanical_aeroelastic_wind(rig, 0.0)
    assert pose.metrics["stem_leaf_interface_tear_max_sp"] < 0.25
    assert np.linalg.norm(pose.cloud.means[droop] - means[droop]) > 0.01


def test_geodesic_binding_ignores_closer_disconnected_station():
    from brep_unified.botanical_contact import _propagate

    # Two parallel limbs. Row 3 is close to station 4 across the air gap.
    edges = np.array([[0, 1], [1, 2], [2, 3], [4, 5]])
    labels = np.array([7, -1, -1, -1, 19, -1])
    _propagate(edges, np.ones(len(edges)), labels, np.ones(len(labels), bool))
    np.testing.assert_array_equal(labels, [7, 7, 7, 7, 19, 19])


def test_halo_bridge_preserves_only_connecting_path():
    from types import SimpleNamespace
    from brep_unified.botanical_clamping import preserve_botanical_bridges

    x = np.arange(20.0)
    means = np.c_[x, x * 0, x * 0]
    source = SimpleNamespace(means=means, opacities=np.ones(len(x)))
    from dataclasses import make_dataclass

    block = make_dataclass("Block", ["means", "opacities"])(means, source.opacities.copy())
    block.opacities[[0, 7, 8, 9, 10]] = 0.0
    fixed = preserve_botanical_bridges(source, block)
    assert fixed.opacities[0] == 0
    active = np.flatnonzero(fixed.opacities)
    assert np.diff(active).max() < 3.5


def test_contact_probe_detects_split_without_a_skeleton_change(botanical_wind_fixture):
    from brep_unified.botanical_contact import attachment_gaps, measure

    rig, _ = botanical_wind_fixture
    r = rig.tree
    leaf = rig.leaves[0]
    points = r.points.copy()
    delta = np.array([12., 0., 0.]) * r.surface.spacing
    points[leaf.ids] += delta
    stats = measure(r.surface, points)
    assert stats["stem_leaf_interface_tear_max_sp"] > 5
    assert stats["stem_leaf_interface_over_3sp"] == len(leaf.interface)
    assert stats["in_leaf_tear_max_sp"] < 1e-10
    assert attachment_gaps(r, points)["petiole_stem_detachment_max"] > 4 * r.surface.spacing


# Whole-loop tests use explicit fixtures independent of benchmark generation.


def test_rank1_single_edge_counterexample():
    q = 1 / 0.36
    poly = np.array([[0, 0], [3, 0], [3, 3], [0, 3.0]])
    x = np.array([[0.30, 0.60]])
    S = np.diag([0.10**2, 0.30**2])[None]
    assert np.sqrt(S[0, 0, 0]) < 0.36 * 0.30
    hit = boundary.mahalanobis_clearance(x, S, poly)
    np.testing.assert_allclose(hit.point, [[0.30, 0]], atol=1e-15)
    assert hit.segment[0] == 0 and hit.rho[0] == pytest.approx(2)
    np.testing.assert_array_equal(boundary.project_logdet_whole_boundary(x, S, poly, 2), S)
    out = boundary.project_logdet_whole_boundary(x, S, poly, q)
    assert boundary.mahalanobis_clearance(x, out, poly).rho[0] >= q
    assert out[0, 0, 0] == S[0, 0, 0] > S[0, 0, 0] * (2 / q) ** 2
    assert out[0, 1, 1] == pytest.approx((0.9995 * 0.60 / q) ** 2)


def test_rank1_concave_bay():
    p = [[0, 0], [4, 0], [4, 4], [3, 4], [3, 1], [1, 1], [1, 4], [0, 4]]
    x = np.array([[0.5, 2.5], [0.89, 1.04]])
    s = np.array([np.eye(2) * 0.01, [[0.15, 0.06], [0.06, 0.15]]])
    out = boundary.project_logdet_whole_boundary(x, s, p)
    np.testing.assert_array_equal(out[0], s[0])
    assert np.all(boundary.mahalanobis_clearance(x, out, p).rho >= boundary.Q)
    with pytest.raises(ValueError, match="interior"):
        boundary.project_logdet_whole_boundary(np.array([[2.0, 2.0]]), s[:1], p)


def test_rank1_logdet_kkt_and_determinant():
    S = np.array([[[0.3, 0.12], [0.12, 0.16]]])
    n = np.array([1.0, 0.0])
    v = np.array([-0.12, 0.3])
    p = [[0, 0], [4, 0], [4, 4], [0, 4]]
    out = boundary.project_logdet_whole_boundary([[0.2, 2]], S, p, 2, safety=1)
    assert n @ out[0] @ n == pytest.approx(0.01)
    np.testing.assert_allclose(out[0] @ v, S[0] @ v, atol=1e-14)
    assert np.linalg.det(out[0]) == pytest.approx(0.01 / 0.3 * np.linalg.det(S[0]))
    out = boundary.project_logdet_whole_boundary([[0.2, 0.18]], S, p, 2)
    precision_delta = np.linalg.inv(out[0]) - np.linalg.inv(S[0])
    assert abs(precision_delta[0, 1]) < 1e-9 and min(precision_delta.diagonal()) > 0
    np.testing.assert_allclose(out[0].diagonal(), (0.9995 * np.array([0.1, 0.09])) ** 2, rtol=1e-8)


@pytest.mark.parametrize("d", [2, 3])
def test_rank1_affine_and_brute_force(d):
    rng = np.random.default_rng(157 + d)
    x = rng.normal(size=(140, d))
    f = rng.normal(size=(len(x), d, d))
    S = f @ f.transpose(0, 2, 1) + 0.1 * np.eye(d)
    p = rng.normal(size=(45, d))
    p[4] = p[3]
    hit = boundary.mahalanobis_clearance(x, S, p)
    for i, (m, cov) in enumerate(zip(x, S)):
        M = np.linalg.inv(cov)
        best = np.inf
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            e = b - a
            t = np.clip(e @ M @ (m - a) / (e @ M @ e), 0, 1) if np.any(e) else 0
            y = a + t * e
            r = np.sqrt((y - m) @ M @ (y - m))
            best = min(best, r)
        assert abs(best - hit.rho[i]) < 1e-12
        delta = hit.point[i] - m
        assert abs(np.sqrt(delta @ M @ delta) - best) < 1e-12
    unpruned = boundary.mahalanobis_clearance(x, S, p, prune=False)
    assert max(abs(unpruned.rho - hit.rho)) < 1e-12
    for _ in range(10):
        R = np.linalg.qr(rng.normal(size=(d, d)))[0]
        F = R @ (np.diag(np.linspace(0.6, 2, d)) + np.triu(rng.normal(size=(d, d)), 1))
        assert (
            boundary.verify_affine_boundary_invariance(x, S, p, np.c_[F, rng.normal(size=d)], 2)
            < 1e-12
        )


def _rank1_cloud(x):
    n = len(x)
    c = GaussianCloud(
        np.array(x, "f"),
        np.tile(np.array([0.08, 0.025, 0.003], "f"), (n, 1)),
        np.tile(np.array([1, 0, 0, 0], "f"), (n, 1)),
        np.empty((n, 6), "f"),
        np.empty((n, 3), "f"),
        np.full(n, 0.85, "f"),
        np.zeros((n, 3), "f"),
        np.zeros((n, 16, 3), "f"),
    )
    refresh(c, np.arange(n))
    return c


def test_rank1_nonlinear_twist_reload():
    from types import SimpleNamespace as NS
    from scipy.spatial.transform import Rotation

    # Bend the central line with terminal slope one and rotate the
    # transverse coordinate by 90 degrees. The tip projects edge-on.
    def twist(x):
        R = Rotation.from_rotvec(x[:, 0, None] * [np.pi / 2, 0, 0]).as_matrix()
        y = np.einsum("nij,nj->ni", R, x)
        R[:, 1, 0] = -np.pi * y[:, 2] / 2
        R[:, 2, 0] = x[:, 0] + np.pi * y[:, 1] / 2
        y[:, 2] += 0.5 * x[:, 0] ** 2
        return y, R

    t = np.linspace(0, 1, 31)
    p = np.column_stack((np.r_[t, t[::-1]], np.repeat([-0.4, 0.4], len(t)), np.zeros(62)))

    def lines(rim):
        return NS(
            leaf_records=[dict(entity_id=0, margin_curve_id=0)],
            curves=[NS(points_3d=np.vstack([rim, rim[0]]))],
        )

    rest = _rank1_cloud([[0.98, 0, 0], [0.5, 0, 0], [0.6, 0.43, 0]])
    ids = np.arange(3)
    graph = NS(entities=[NS(entity_id=0, gaussian_indices=ids, local_axes=np.eye(3))])
    bundle = NS(anchors=NS(indices=ids, entity_id=ids * 0, curve_anchored_mask=ids < 0))
    posed = boundary.subset(rest, ids)
    y, J = twist(rest.means.astype(float))
    posed.means[:] = y
    boundary._store(posed, ids, J @ boundary._factor(rest, ids))
    target = lines(twist(p)[0])
    kwargs = dict(rest=(rest, lines(p)), jacobian=J)
    atlas = boundary.blade_charts(posed, graph, bundle, target, **kwargs)
    # The transported sheet normal annihilates both tangent columns even under shear.
    np.testing.assert_allclose(
        np.einsum("ij,ijk->ik", atlas[0].sheet_normal, J[:, :, :2]), 0, atol=1e-14
    )
    before = boundary.audit_boundaries(posed, atlas)
    assert before["interior_only"]["whole_margin_3d"]["violations"] > 0
    fixed = boundary.recertify_deformed_leaf_boundaries(posed, graph, bundle, target, **kwargs)
    for key in vars(fixed):
        np.testing.assert_array_equal(getattr(fixed, key)[1], getattr(posed, key)[1])
    with TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp) / "twist.ply"
        loaded = boundary.recertify_deformed_leaf_boundaries(
            posed, graph, bundle, target, ply_path=dest, **kwargs
        )
        assert loaded.opacities[2] < 0.03 and loaded.shs.shape == (3, 16, 3)
        report = boundary.audit_boundaries(load_gaussian_ply(dest), atlas)
        assert report["valid_chart_coverage_pct"] == 100 and report["exterior_centers"] == 0
        for key in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
            assert report["all_active"][key]["covered"] == 2
            assert report["all_active"][key]["violations"] == 0


def test_rank1_split_budget_and_coverage():
    c = _rank1_cloud([[0.03, t, 0] for t in np.linspace(0.1, 0.9, 24)])
    p = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    atlas = [
        boundary.BladeChart(
            np.arange(24),
            c.means,
            c.means[:, :2],
            np.broadcast_to(np.eye(3)[:2], (24, 2, 3)),
            np.c_[p, np.zeros(4)],
            p,
            0.01,
        )
    ]
    scores = []
    with TemporaryDirectory(dir=ROOT) as tmp:
        for split in (False, True):
            out, charts, _ = boundary.repair_blades(c, atlas, split=split)
            path = Path(tmp) / "split.ply"
            save_gaussian_ply(path, out)
            reloaded = load_gaussian_ply(path)
            assert 24 <= len(out.means) <= 24 * 1.15
            assert (len(out.means) > 24) == split
            report = boundary.audit_boundaries(reloaded, charts)
            assert not report["exterior_centers"]
            for key in ("whole_margin_2d", "whole_margin_3d"):
                assert not report["all_active"][key]["violations"]
            xy = np.mgrid[0.001:0.3:0.002, 0.001:1:0.004].reshape(2, -1).T
            trans = np.ones(len(xy))
            for x, S, alpha in zip(
                reloaded.means,
                boundary.covariance(reloaded, np.arange(len(out.means))),
                reloaded.opacities,
            ):
                v = xy - x[:2]
                trans *= 1 - alpha * np.exp(
                    -0.5 * np.sum((v @ np.linalg.inv(S[:2, :2])) * v, axis=1)
                )
            scores.append((1 - trans).sum())
    assert scores[1] > scores[0]


@pytest.fixture(scope="module")
def vein_rig(botanical_wind_fixture):
    from brep_unified.botanical_aeroelastic_wind import build_botanical_wind_rig

    base, _ = botanical_wind_fixture
    record = dict(base.lines.leaf_records[0], parent_node_id=3)
    return build_botanical_wind_rig(
        base.cloud,
        base.graph,
        base.bundle,
        replace(base.lines, leaf_records=[record]),
        mechanics="M3",
    )


def test_rank2_parent_load_moment(vein_rig):
    rig = vein_rig
    r = rig.tree
    (leaf,) = rig.leaves
    k = leaf.contact_node
    assert k != leaf.record["parent_node_id"]
    area = leaf.width * np.linalg.norm(np.diff(leaf.spine, axis=0), axis=1).sum()
    child = r.child[r.primary]
    parent = r.parent[child]
    mass = np.zeros(len(r.nodes))
    first = np.zeros_like(r.nodes)
    wood = 2 * r.radii[r.primary].mean(1) * np.linalg.norm(r.nodes[child] - r.nodes[parent], axis=1)
    mass[child] = wood
    first[child] = wood[:, None] * (r.nodes[child] + r.nodes[parent]) / 2
    mass[k] += area
    first[k] += area * leaf.spine.mean(0)
    for node in child[np.argsort(-r.depth[child])]:
        mass[r.parent[node]] += mass[node]
        first[r.parent[node]] += first[node]
    np.testing.assert_allclose(r.mass, mass)
    np.testing.assert_allclose(
        rig.moment, np.linalg.norm(first[child] - mass[child, None] * r.nodes[parent], axis=1)
    )


@pytest.fixture
def rank2_bench(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_siggraph_rank2_benchmark

    return run_siggraph_rank2_benchmark


def test_rank2_independent_impulse(rank2_bench):
    b = rank2_bench
    for offset in (0.5, 5.5, 13.5):
        assert min(b.leakage(4, offset, "M1")) > 0.1
        for mode in ("M2", "M3"):
            assert b.leakage(4, offset, mode) == (0.0, 0.0)


def test_rank2_unilateral_transfer_and_release(rank2_bench):
    b = rank2_bench
    trace = b.collision()
    gap, a, c, va, vb, impulse = trace.T
    hit = np.flatnonzero(impulse)[0]
    assert gap.min() >= -1e-4 and abs(gap[hit]) < 1e-5
    assert np.all(impulse >= 0) and np.max(gap * impulse) < 1e-5
    assert np.all(c[:hit] == 0) and vb[hit] > 0 and vb[hit] > va[hit]
    assert gap[hit + 4] > 0 and gap[-1] > 0 and abs(c[-1]) < 0.05
    free = b.strips()
    for i in range(hit + 1):
        b.vein.step_causal_vein_dynamics(free, 1 / 240, 0, [840.0, 0] if i == 0 else 0, False)
    assert free.contact(0)[0] < 0 and free.velocity[1] == 0


def test_rank2_final_rod_and_sections(vein_rig, rank2_bench):
    b = rank2_bench
    r = vein_rig.tree
    (leaf,) = r.order
    b.gauges(r)
    rest = np.diff(leaf.spine, axis=0)
    for t in np.arange(8) * np.pi / 4:
        f = b.wind._step(vein_rig, t, False, False, mechanics_only=True)
        d = np.diff(f.paths[leaf.record["midrib_curve_id"]], axis=0)
        assert abs(b.norm(d) / b.norm(rest) - 1).max() < 0.03
        a, c, n = np.split(b.pose_gauge(vein_rig, f, t, leaf), 3)
        width = abs(b.norm(c - a) / (0.5 * leaf.width) - 1)
        axis = b.unit(np.cross(c - a, n - a))
        assert np.percentile(width, 95) < 0.01
        assert np.percentile(b.norm(np.cross(axis, b.unit(d))), 95) < np.sin(np.deg2rad(2))
        assert np.linalg.det(f.jacobian).min() > 0.65


def test_rank2_material_sweep(rank2_bench):
    results = [rank2_bench.material_test(k) for k in (0.25, 1.0, 4.0)]
    for key in ("tip", "flutter"):
        assert np.all(np.diff([r[key] for r in results]) < 0)
    assert np.ptp([r["rib_flutter"] for r in results]) < 1e-12
    for row in results:
        assert row["max_strain"] < 0.01
        assert row["frequency_hz"] == pytest.approx(row["expected_hz"], rel=0.01)


def test_rank2_joint_peak_gust(vein_rig, tmp_path):
    from brep_unified import botanical_aeroelastic_wind as wind
    from brep_unified.botanical_contact import strain, attachment_gaps

    rig = vein_rig
    phase = max(
        np.arange(48) * np.pi / 24, key=lambda p: rig.air.sample(rig.air.center[None], p)[0][0]
    )
    pose = wind.step_botanical_aeroelastic_wind(rig, phase)
    assert pose.metrics["line_to_leaf_detachment_max"] < 1e-6
    assert np.linalg.det(pose.jacobian).min() > 0.65
    charts = boundary.blade_charts(
        pose.cloud,
        pose.graph,
        pose.bundle,
        pose.lines,
        rest=(rig.cloud, rig.lines),
        jacobian=pose.jacobian,
    )
    fixed, atlas, _ = boundary.repair_blades(pose.cloud, charts)
    loaded, audit, _, _ = boundary.reload_certificate(
        tmp_path / "joint.ply", fixed, atlas, pose.bundle.stem_anchors
    )
    s = rig.tree.surface
    assert strain(s, loaded.means)[s.groups["permanent"]].max() < 1
    assert attachment_gaps(rig.tree, loaded.means)["petiole_stem_detachment_max"] == 0
    for key in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
        values = audit["all_active"][key]
        assert values["covered"] > 0 and values["violations"] == 0


def test_rank2_analytic_collar_derivative():
    from scipy.spatial.transform import Rotation
    from brep_unified.botanical_vein_mechanics import collar_jet

    weight = np.array([0.21, 0.58])
    grad = np.array([[0.12, 0.17, 0.08], [0.9, -3.0, 1.2]])
    delta = np.array([[0.1, 0.0, 0.15], [0.5, -0.1, 0.28]])
    parent = np.eye(3)
    blade = Rotation.from_rotvec([0.1, 0.15, -0.05]).as_matrix()

    def field(x):
        w, _ = collar_jet(weight, grad, delta, np.broadcast_to(x, grad.shape))
        return parent @ x + w[:, None] * (delta + (blade - parent) @ x)

    w, g = collar_jet(weight, grad, delta)
    J = parent + w[:, None, None] * (blade - parent) + delta[:, :, None] * g[:, None, :]
    h = 1e-8
    numeric = np.stack([(field(e) - field(-e)) / (2 * h) for e in np.eye(3) * h], axis=2)
    np.testing.assert_allclose(J, numeric, atol=4e-7)


def test_rank2_weld_cycle_is_local():
    from types import SimpleNamespace
    from brep_unified.botanical_vein_mechanics import reconcile

    # Four incompatible charts share a loop, a fifth overlaps in space
    # but has no welded material sites. Its displacement must survive.
    x = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.0, 0.0]]
    )
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    r = SimpleNamespace(
        points=x,
        weld_edges=edges,
        weld_ids=np.arange(4),
        island=np.zeros(4, int),
        weld_limit=np.ones(4) * 1.3,
        surface=SimpleNamespace(spacing=1.0),
    )
    y = x + np.array(
        [[0.0, 8.0, 0.0], [5.0, 0.0, 0.0], [0.0, -6.0, 0.0], [-4.0, 0.0, 0.0], [0.0, 9.0, 0.0]]
    )
    free = y[-1].copy()
    reconcile(r, y)
    assert np.linalg.norm(y[edges[:, 0]] - y[edges[:, 1]], axis=1).max() < 1.33
    np.testing.assert_array_equal(y[-1], free)


def test_rank2_material_overrides(botanical_wind_fixture):
    from brep_unified import botanical_aeroelastic_wind as wind
    from brep_unified.botanical_vein_mechanics import VeinMaterialConfig

    base, _ = botanical_wind_fixture
    eid = base.leaves[0].record["entity_id"]

    def build(k):
        v = VeinMaterialConfig(midrib_stiffness=k, petiole_stiffness=k)
        return wind.build_botanical_wind_rig(
            base.cloud, base.graph, base.bundle, base.lines, mechanics="M3", leaf_materials={eid: v}
        ).leaves[0]

    soft, stiff = build(0.25), build(4.0)
    np.testing.assert_array_equal(soft.loads, stiff.loads)
    assert abs(soft.modes[0, 2]) > 1e-5
    np.testing.assert_allclose(soft.modes[0, :3], 16 * stiff.modes[0, :3])
    np.testing.assert_allclose(soft.frequency[:3] * 4, stiff.frequency[:3])
    np.testing.assert_allclose(soft.modes[:, 3], stiff.modes[:, 3])


def test_sprint4_envelope_training_and_split(rank2_bench, tmp_path):
    from run_siggraph_rank1_benchmark import camera
    from run_siggraph_noncircular_eval import disjoint

    c = _rank1_cloud([[0.04, 0.2, 0], [0.45, 0.6, 0], [0.9, 0.8, 0], [-0.1, 0.4, 0]])
    rim = np.array([[0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [0.0, 1, 0]])
    chart = boundary.BladeChart(
        np.arange(4),
        c.means,
        c.means[:, :2],
        np.tile(np.eye(3)[:2], (4, 1, 1)),
        rim,
        rim[:, :2],
        0.01,
    )
    assert boundary.audit_boundaries(c, [chart])["exterior_centers"] == 1
    c, charts, _ = boundary.repair_blades(c, [chart])
    view = camera(rim, np.eye(3), 96)
    state = boundary.CertificateState(charts, path=tmp_path / "fit.ply")
    with pytest.raises(ValueError, match="held-out"):
        boundary.refine_certified_cloud_gpu(c, state, [replace(view, split="eval")])
    with pytest.raises(ValueError, match="extrinsics"):
        disjoint(dict(train=["train_0"], extrinsics=[view.w2c]), [view])
    reference = boundary.subset(c, slice(None))
    reference.shs[:, 0] = [0.7, -0.5, 0.35]
    reference.opacities[:3] = 0.55
    rgb, alpha = render_gaussian_cloud_gpu(reference, view)
    train = replace(view, view_name="train_0", split="train", rgb=rgb, alpha=alpha)
    fitted, info = boundary.refine_certified_cloud_gpu(c, state, [train], steps=42)
    assert info["final"] < 0.75 * info["initial"]
    assert fitted.opacities[-1] == 0 and np.linalg.norm(c.shs - fitted.shs) > 0.01
    reload = load_gaussian_ply(state.path)
    assert reload.opacities[-1] < 1e-10
    report = boundary.audit_boundaries(reload, charts)
    for key in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
        assert report["all_active"][key]["covered"] == 3
        assert report["all_active"][key]["violations"] == 0


def test_sprint4_chain_and_independent_weld():
    from types import SimpleNamespace
    from scipy.spatial.transform import Rotation
    from brep_unified.botanical_vein_mechanics import chain_frame, reconcile

    x = np.zeros((13, 3))
    x[:, 0] = np.arange(len(x))
    edges = np.stack([np.arange(11), np.arange(1, 12)], 1)
    rig = SimpleNamespace(
        points=x,
        weld_ids=np.arange(12),
        weld_edges=edges,
        weld_limit=np.full(11, 1.07),
        island=np.zeros(12, int),
        surface=SimpleNamespace(spacing=1.0),
    )
    y = x.copy()
    frame = np.eye(3)
    for i in range(1, 12):
        turn = Rotation.from_rotvec([0, 0, 0.23]).as_matrix() @ frame
        y[i], frame = chain_frame(y[i - 1] + turn[:, 0] + [0, 0.4, 0], turn, x[i], np.eye(3), 1.0)
        assert 0 < np.linalg.norm(y[i] - x[i]) < 0.04
        assert np.linalg.det(frame) == pytest.approx(1)
        assert Rotation.from_matrix(frame).magnitude() < 0.05
    y[6, 1] += 4
    reconcile(rig, y)
    assert np.linalg.norm(np.diff(y[:12], axis=0), axis=1).max() < 1.1
    np.testing.assert_array_equal(y[-1], x[-1])


def test_sprint4_analytic_observations(rank2_bench, tmp_path):
    from siggraph_specimen import specimen

    result = specimen(tmp_path / "analytic.ply")
    assert result["gap_sp"] == pytest.approx(6)
    assert result["attachment_max_sp"] < 0.5 and result["base_max_sp"] < 0.25
    assert result["f1_1px"] > 0.9 and result["f1_2px"] > 0.98 and result["chamfer_px"] < 1
    assert result["coverage_pct"] > 80 and result["bleed"] < 800
    for key in ("oracle", "audit"):
        report = result[key]
        assert report["exterior_centers"] == 0
        for field in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
            row = report["all_active"][field]
            assert row["covered"] > 5000 and row["violations"] == 0
    for mode in ("gust", "impulse"):
        rows = [r for r in result["dynamics"] if r["kind"] == mode]
        assert np.all(np.diff([r["peak_sp"] for r in rows]) < 0)
        for r in rows:
            assert r["R_cross"] == 0 and r["strain_max_pct"] < 1e-8 and r["tip_rmse_sp"] < 0.01


@pytest.fixture(scope="module")
def p2(vein_rig, botanical_wind_fixture):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for resident playback")
    from brep_unified import botanical_gpu_runtime as gpu

    return gpu.BotanicalGPURuntime(vein_rig), gpu.camera_gpu(botanical_wind_fixture[1])


def test_p2_mechanics(vein_rig, p2):
    from brep_unified import botanical_aeroelastic_wind as wind

    runtime, _ = p2
    tree = vein_rig.tree
    for phase in [0.32, 1.77]:
        ref = wind._step(vein_rig, phase, False, False, mechanics_only=True)
        runtime.step(phase)
        x = runtime.means.cpu().numpy()
        assert np.linalg.norm(x - ref.points, axis=1).max() < 0.01 * tree.surface.spacing
        curve = np.concatenate([ref.paths[c.curve_id] for c in vein_rig.lines.curves])
        assert (
            np.linalg.norm(curve - runtime.curves.cpu().numpy(), axis=1).max()
            < 0.01 * tree.surface.spacing
        )
        i, j = tree.weld_ids[tree.weld_edges].T
        assert np.all(
            np.linalg.norm(x[i] - x[j], axis=1)
            - np.linalg.norm(tree.points[i] - tree.points[j], axis=1)
            < 3 * tree.surface.spacing
        )
        # Compare the directly transported square root against the CPU jet
        # before the (deliberately non-isotropic) whole-boundary cuts.
        f = boundary._factor(vein_rig.cloud, slice(None))
        target = ref.jacobian @ f
        jet = runtime.pose[: len(x), 3:].cpu().numpy().reshape(-1, 3, 3)
        got = jet @ f
        np.testing.assert_allclose(
            got @ got.transpose(0, 2, 1), target @ target.transpose(0, 2, 1), rtol=1e-3, atol=2e-7
        )
        cov = runtime.cov3D_precomp.cpu().numpy()
        posed = runtime.factors.cpu().numpy()
        full = posed @ posed.transpose(0, 2, 1)
        np.testing.assert_allclose(cov, full[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]], atol=1e-8)


def test_p2_binary_cache(p2, tmp_path):
    import torch
    from brep_unified import botanical_gpu_runtime as gpu

    runtime, _ = p2
    path = tmp_path / "rig.npz"
    gpu.save_gpu_rig_cache(runtime, path)
    loaded = gpu.load_gpu_rig_cache(path)
    for key, value in runtime.archive.items():
        np.testing.assert_array_equal(value, loaded.archive[key])
    for key, value in vars(runtime.d).items():
        assert torch.equal(value, getattr(loaded.d, key)), key
    np.testing.assert_allclose(runtime.step(0.4)[0].cpu(), loaded.step(0.4)[0].cpu(), atol=1e-6)
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data["rest"][0, 0] += 1.0
    np.savez(path, **data)
    with pytest.raises(ValueError, match="checksum"):
        gpu.load_gpu_rig_cache(path)


def test_p2_resident_export(p2, tmp_path, monkeypatch):
    import torch
    from brep_unified.botanical_gpu_runtime import export_stock_sh3_ply

    runtime, view = p2

    def reject(*args, **kwargs):
        raise AssertionError("Host transfer during playback")

    with monkeypatch.context() as guard:
        for method in ("cpu", "numpy", "item", "tolist"):
            guard.setattr(torch.Tensor, method, reject)
        rgb, alpha = runtime.step_and_render_gpu(0.7, view)
    assert rgb.is_cuda and alpha.is_cuda
    assert rgb.shape == (view.height, view.width, 3)
    assert rgb.isfinite().all() and alpha.max() > 0
    path = tmp_path / "pose.ply"
    report = export_stock_sh3_ply(runtime, 0.7, path)
    assert len(load_gaussian_ply(path).means) == len(runtime.means)
    assert report["all_active"]["whole_margin_2d"]["covered"] > 0
    for k in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
        assert not report["all_active"][k]["violations"]
    assert not report["stem_tube_positive_clearance"]["violations"]


def test_p2_live_controls(p2):
    import torch
    from brep_unified.botanical_gpu_runtime import STYLES
    from brep_unified.botanical_vein_mechanics import VeinMaterialConfig

    r, v = p2
    address = r.d.rest.data_ptr()
    frames = [r.step_and_render_gpu(0.9, v, key)[0] for key in (None, *STYLES)]
    assert all(im.is_cuda and im.isfinite().all() for im in frames)
    assert all(not torch.equal(a, b) for i, a in enumerate(frames) for b in frames[:i])
    ref = r.curves.clone()
    try:
        r.set_material(VeinMaterialConfig(midrib_stiffness=4))
        r.step(0.9)
        assert r.d.rest.data_ptr() == address and (r.curves - ref).abs().max() > 1e-6
    finally:
        r.set_material(VeinMaterialConfig())


def test_p2_bridge_cut_preserves_nearest_parent_ties():
    from types import SimpleNamespace
    from brep_unified.botanical_contact import _BridgeGraph

    # Equal distances on two separate branches. Vertex 2 has a lower
    # free-row index, but vertex 3 is nearest to the first fixed row.
    x = np.zeros((4, 3))
    x[:, 0] = [0, 11, 10, 1]
    s = SimpleNamespace(owners=np.array([0, 0, 1, 2]), active=np.ones(4, bool))
    r = SimpleNamespace(surface=s, points=x, support=np.zeros(4, bool))
    attached, pending = {0: None}, {1: None, 2: None}
    bridges = _BridgeGraph(r, attached, pending)
    assert bridges.closest(attached, pending) == (3, 0)
    attached[2] = pending.pop(2)
    assert bridges.closest(attached, pending) == (2, 1)
