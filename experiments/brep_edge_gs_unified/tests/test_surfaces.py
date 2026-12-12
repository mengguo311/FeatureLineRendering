import ast
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from brep_unified.schema_and_io import *
from brep_unified.edge_roles import disentangle_object_space_edges, unit, project
from brep_unified.entity_perceiver import perceive_brep_entities


def test_write_boundary():
    with pytest.raises(PermissionError):
        resolve_write_path(ROOT / "../vec_spline3d_v01/model.npz")
    with TemporaryDirectory(dir=ROOT) as directory:
        link = Path(directory) / "redirect"
        link.symlink_to(ROOT.parent, target_is_directory=True)
        with pytest.raises(PermissionError):
            resolve_write_path(link / "outside")
        assert resolve_write_path(Path(directory) / "inside").parent == Path(directory)


def synthetic():
    # Separate sheets share the x-axis. A stripe crosses the full horizontal sheet.
    xx, yy = np.meshgrid(np.linspace(-1, 1, 61), np.linspace(0.015, 1, 31))
    flat = np.c_[xx.ravel(), yy.ravel(), 0 * xx.ravel()]
    wall = flat[:, [0, 2, 1]]
    u, v = np.meshgrid(np.linspace(-1, 1, 57), np.linspace(-0.55, 0.55, 33))
    mask = u * u + (v / 0.55) ** 2 <= 1
    u, v = u[mask], v[mask]
    blade = np.c_[u + 3, v, 0.15 * u * u + 0.1 * v * v]
    nr = unit(np.c_[-0.3 * u, -0.2 * v, np.ones(len(u))])
    axis = unit(np.array([0.3, 0.4, 0.86]))
    side = unit(np.cross(axis, [1, 0, 0]))
    h, theta = np.meshgrid(np.linspace(-0.65, 0.65, 36), np.linspace(0, 2 * np.pi, 80, endpoint=False))
    radial = np.cos(theta.ravel())[:, None] * side + np.sin(theta.ravel())[:, None] * np.cross(
        axis, side
    )
    origin = np.array([-3.0, 0, 0])
    cyl = origin + h.ravel()[:, None] * axis + 0.47 * radial
    x = np.vstack([flat, wall, blade, cyl])
    n = np.vstack([np.tile([0, 0, 1], (len(flat), 1)), np.tile([0, 1, 0], (len(wall), 1)), nr, radial])
    # Standard 3DGS local z is the minimum-scale axis.
    e1 = unit(np.cross(n, np.where(abs(n[:, :1]) > 0.8, [0, 1, 0], [1, 0, 0])))
    rot = np.stack([e1, np.cross(n, e1), n], axis=2)
    q = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    scales = np.tile([0.025, 0.025, 0.003], (len(x), 1))
    cov = (rot * scales[:, None, :] ** 2) @ rot.transpose(0, 2, 1)
    rgb = np.full(x.shape, 0.7)
    rgb[np.abs(x[:, 1] - 0.5) < 0.04] = 0.15
    rgb[(x[:, 0] > 1.5) & (abs(x[:, 1]) < 0.035)] = [0.1, 0.3, 0.12]
    sh = np.random.default_rng(2).normal(0, 0.05, (len(x), 16, 3))
    sh[:, 0] = (rgb - 0.5) / 0.28209479177387814
    cloud = GaussianCloud(
        *[
            np.asarray(a, "f")
            for a in (
                x,
                scales,
                q,
                cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]],
                n,
                np.full(len(x), 0.9),
                rgb,
                sh,
            )
        ]
    )
    ctrl = [
        [[-0.9, 0, 0], [0.9, 0, 0]],
        [[-0.95, 0.5, 0], [0.95, 0.5, 0]],
        [[-0.8, 1, 0], [0.8, 1, 0]],
        [[2.1, 0, 0.1215], [3, 0, -0.1215], [3.9, 0, 0.1215]],
        [origin - 0.6 * axis + 0.47 * side, origin + 0.6 * axis + 0.47 * side],
    ]
    curves = []
    start = 0
    for i, pts in enumerate(ctrl):
        curves.append(
            dict(
                curve_id=i,
                ctrl_slice=[start, start + len(pts)],
                primitive_type="LINE_3D" if len(pts) == 2 else "BSPLINE_3D",
                width_px=1,
                pixel_scale=0.01,
            )
        )
        start += len(pts)
    net = dict(
        scene="test",
        control_points=np.vstack(ctrl),
        curves=curves,
        planar_patches=[
            dict(plane_id=i, normal=normal, offset_d=0, member_curve_ids=[0, 1, 2] if i == 0 else [0])
            for i, normal in enumerate(([0, 0, 1], [0, 1, 0]))
        ],
        coaxial_families=[
            dict(
                family_id=0,
                axis_origin=origin,
                axis_dir=axis,
                ring_heights=[-0.65, 0.65],
                ring_radii=[0.47, 0.47],
                member_curve_ids=[4],
            )
        ],
        contour_generators=[
            dict(
                generator_id=0,
                generator_type="LATHE_ENVELOPE_3D",
                axis_origin=origin,
                axis_dir=axis,
                profile_h=[-0.65, 0.65],
                profile_r=[0.47, 0.47],
                member_curve_ids=[4],
            )
        ],
    )
    # Calibrated camera and finite visible surface depth from the benchmark cloud.
    import cv2

    camera = np.array([0.0, 5.0, 6.0])
    forward = unit(-camera)
    rot = np.stack([[1, 0, 0], np.cross(forward, [1, 0, 0]), forward])
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = rot, -rot @ camera
    blank = np.zeros((300, 540), "f")
    view = CalibratedView(
        "synthetic_train",
        "train",
        540,
        300,
        400,
        400,
        270,
        150,
        w2c,
        np.linalg.inv(w2c),
        camera,
        np.repeat(blank[..., None], 3, 2),
        blank,
        blank,
        blank,
        blank,
    )
    uv, depth = project(x, view)
    depthmap = np.full(blank.shape, np.inf, "f")
    px, py = np.rint(uv).astype(int).T
    np.minimum.at(depthmap, (py, px), depth)
    depthmap = cv2.erode(depthmap, np.ones((3, 3), "uint8"))
    view.front_depth = view.depth = np.where(np.isfinite(depthmap), depthmap, 0)
    view.alpha = (view.depth > 0).astype("f")
    return cloud, net, [view], np.cumsum([0, len(flat), len(wall), len(blade), len(cyl)])


def test_fold_texture_shell_leaf():
    cloud, net, views, bounds = synthetic()
    cfg = BRepConfig()
    curves = disentangle_object_space_edges(cloud, net, views, cfg)
    assert [c.physical_role for c in curves] == [CREASE, TEXTURE, RIM, TEXTURE, GENERATOR]
    graph = perceive_brep_entities(cloud, curves, net, views, cfg)
    major = []
    for a, b, kind in zip(bounds, bounds[1:], [PLANE, PLANE, PATCH, SHELL]):
        labels = graph.gaussian_entity_ids[a:b]
        best = np.bincount(labels).argmax()
        assert (labels == best).mean() > 0.95
        assert graph.entities[best].archetype == kind
        major.append(best)
    assert abs(graph.entities[major[3]].axis_dir @ net["coaxial_families"][0]["axis_dir"]) > 0.9999
    assert graph.entities[major[2]].periodic_ctrl_2d.shape == (24, 2)
    assert len(graph.shared_creases) == 1
    fold = graph.shared_creases[0]
    assert {fold.entity_a, fold.entity_b} == set(major[:2]) and fold.curve_ids == [0]
    np.testing.assert_allclose(fold.polyline_3d, curves[0].points_3d)
    assert abs(fold.mean_dihedral_deg - 90) < 5
    with TemporaryDirectory(dir=ROOT) as directory:
        restored = load_brep_graph(save_brep_graph(Path(directory) / "graph.npz", graph))
        np.testing.assert_array_equal(restored.gaussian_entity_ids, graph.gaussian_entity_ids)
        np.testing.assert_equal(restored.shared_creases[0].polyline_3d, fold.polyline_3d)
    with pytest.raises(ValueError):
        perceive_brep_entities(cloud, curves, net, [replace(views[0], split="eval")], cfg)
    with pytest.raises(ValueError):
        disentangle_object_space_edges(cloud, net, [replace(views[0], split="eval")], cfg)


def test_sh3_ply_roundtrip():
    cloud, *_ = synthetic()
    with TemporaryDirectory(dir=ROOT) as directory:
        restored = load_gaussian_ply(save_gaussian_ply(Path(directory) / "cloud.ply", cloud))
    for f in fields(cloud):
        np.testing.assert_allclose(getattr(restored, f.name), getattr(cloud, f.name), atol=2e-6)


def test_geometry_recovers_untraced_interface():
    cloud, net, views, _ = synthetic()
    cfg = BRepConfig()
    # Keep the two plane priors and omit the observed corner from the network.
    net["curves"] = net["curves"][1:]
    curves = disentangle_object_space_edges(cloud, net, views, cfg)
    g = perceive_brep_entities(cloud, curves, net, views, cfg)
    assert len(g.shared_creases) == 1
    fold = g.shared_creases[0]
    assert not fold.curve_ids and fold.length_world > 1.5
    assert fold.mean_dihedral_deg == pytest.approx(90)
    assert np.max(np.abs(fold.polyline_3d[:, 1:])) < 0.05


def test_surface_graph_depth_gap_and_hidden_jump():
    from brep_unified.entity_perceiver import Barriers, surface_graph

    # Two close sheets have a resolvable step in a training camera. Moving that
    # depth edge into the foreground removes its authority over the hidden sheets.
    u, v = np.meshgrid(np.arange(-6, 7), np.arange(-3, 4))
    x = np.c_[u.ravel() * 0.1, v.ravel() * 0.1, np.where(u.ravel() >= 0, 2.08, 2.0)]
    n = np.tile([0.0, 0.0, 1.0], (len(x), 1))
    depth = np.full((80, 110), 2.0, "f")
    depth[:, 49:] = 2.08
    jump = np.zeros_like(depth)
    jump[:, 45:52] = 0.04
    camera = CalibratedView(
        "cal",
        "train",
        110,
        80,
        100,
        100,
        50,
        40,
        np.eye(4),
        np.eye(4),
        np.zeros(3),
        np.zeros((*depth.shape, 3)),
        np.ones_like(depth),
        depth,
        depth,
        jump,
    )

    def links(view):
        graph = surface_graph(x, n, [view], BRepConfig(), Barriers([]), 0.1)
        i, j = graph.nonzero()
        return np.sum((x[i, 0] < 0) & (x[j, 0] >= 0))

    assert links(camera) == 0
    assert links(replace(camera, front_depth=0.5 * depth)) > 0


def test_single_tilted_ring_accepts_curved_cap_with_azimuthal_support():
    from brep_unified.entity_perceiver import shallow_shell

    axis = unit(np.array([0.3, 0.2, 1.0]))
    ex = unit(np.cross(axis, [0, 1, 0]))
    ey = np.cross(axis, ex)
    r, theta = np.meshgrid(np.linspace(0.02, 1.0, 41), np.linspace(0, 2 * np.pi, 48, endpoint=False))
    r, theta = r.ravel(), theta.ravel()
    radial = np.cos(theta[:, None]) * ex + np.sin(theta[:, None]) * ey
    h = 0.2 * (1 - r**2)
    normals = unit(axis + 0.4 * r[:, None] * radial)
    cap, profile, radii = shallow_shell(h, r, radial, normals, axis, 0, 1, 0.01)
    assert cap.mean() > 0.98 and np.ptp(profile) > 0.18 and radii[-1] == 1
    assert shallow_shell(0 * h, r, radial, normals, axis, 0, 1, 0.01) is None
    sliver = theta < 0.65
    assert (
        shallow_shell(h[sliver], r[sliver], radial[sliver], normals[sliver], axis, 0, 1, 0.01) is None
    )


def slab():
    from brep_unified.unified_clamping import ClampConfig

    h = np.linspace(-0.46, 0.46, 48, dtype="f")
    xyz = np.stack([h, np.full_like(h, 0.48), np.ones_like(h) * 2], axis=1)
    loop = np.array([[-0.5, -0.5, 2], [0.5, -0.5, 2], [0.5, 0.5, 2], [-0.5, 0.5, 2]], dtype="f")
    idx = np.arange(len(xyz))
    scales = np.tile([0.025, 0.09, 0.008], (len(idx), 1)).astype("f")
    sh = np.zeros((len(idx), 16, 3), "f")
    sh[:, 0] = [-0.8, -0.3, -0.9]
    sh[:, 1:] = 0.005
    cloud = GaussianCloud(
        xyz,
        scales,
        np.tile([1, 0, 0, 0], (len(idx), 1)).astype("f"),
        np.c_[scales[:, 0] ** 2, 0 * h, 0 * h, scales[:, 1] ** 2, 0 * h, scales[:, 2] ** 2],
        np.tile([0, 0, 1], (len(idx), 1)).astype("f"),
        np.full(len(idx), 0.65, "f"),
        0.5 + 0.28209479 * sh[:, 0],
        sh,
    )
    e = GeometricEntity(0, PLANE, idx, [], [loop], np.array([0.0, 0.0, 2.0]), np.eye(3), area_world=1.0)
    curve = ObjectSpaceCurve(
        3,
        "line",
        loop[2:4],
        np.array([[-1.0, 0.0, 0.0]]),
        0.005,
        1.0,
        1.0,
        "",
        RIM,
        0.0,
        0.0,
        0.0,
        0.0,
        True,
        [],
    )
    e.boundary_curve_ids = [3]
    return cloud, BRepEntityGraph("slab", [e], [curve], [], np.zeros(len(idx), int), {}), ClampConfig()


def test_boundary_intrinsic_roundtrip():
    from brep_unified.unified_clamping import chart, EntityKernelAnchor, reconstruct

    cloud, g, _ = slab()
    e = g.entities[0]
    shell = replace(
        e,
        archetype=SHELL,
        axis_origin=e.local_origin,
        axis_dir=unit(np.array([0.2, 0.3, 1.0])),
        profile_h=np.array([-0.4, 0.65]),
        profile_r=np.array([0.5, 0.6]),
    )
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    patch = replace(
        e,
        archetype=PATCH,
        periodic_ctrl_2d=np.c_[np.cos(t), 0.8 * np.sin(t)],
        camber_coeffs=np.array([0.1, 0.02, 0.1, 0.3, -0.1, 0.04]),
    )
    rng = np.random.default_rng(191)
    xyz = e.local_origin + rng.uniform(-0.8, 0.8, (200, 3))
    for ent in [e, shell, patch]:
        data = chart(ent, xyz)
        a = EntityKernelAnchor(
            np.arange(len(xyz)),
            np.arange(len(xyz)),
            np.zeros(len(xyz)),
            *data,
            np.ones(len(xyz)),
            np.zeros(len(xyz), bool),
            np.zeros(len(xyz), bool),
        )
        assert np.linalg.norm(reconstruct(ent, a) - xyz, axis=1).max() < 1e-4
        if ent.archetype == PLANE:
            inside = a.d_perp > 0
            assert inside.any() and (~inside).any()
            np.testing.assert_allclose(a.mvc[inside].sum(1), 1, atol=1e-6)
        frame = np.stack([a.edge_tangent_3d, a.inward_normal_3d, a.surface_normal_3d], 2)
        np.testing.assert_allclose(np.linalg.det(frame), 1, atol=1e-5)


def test_m2_split_and_hard_clamp_zero_violation():
    from brep_unified.unified_clamping import (
        build_clamped_edge_anchored_cloud,
        audit,
        load_anchor_bundle,
        save_anchor_bundle,
    )

    cloud, g, cfg = slab()
    out, anchors, stats = build_clamped_edge_anchored_cloud(cloud, g, cfg)
    assert stats["raw_violation_rate"] > 0.5
    assert len(cloud.means) < len(out.means) < 2 * len(cloud.means)
    assert stats["clamped_violation_rate"] == 0
    np.testing.assert_equal(
        out.shs[len(cloud.means) :], cloud.shs[anchors.anchors.ribbon[: len(cloud.means)]]
    )
    with TemporaryDirectory(dir=ROOT) as d:
        restored = load_gaussian_ply(save_gaussian_ply(Path(d) / "clamped.ply", out))
        state = load_anchor_bundle(save_anchor_bundle(Path(d) / "anchors.npz", anchors))
        assert audit(restored, state) == 0
        restored.scales *= 4
        assert audit(restored, state) > 0


def test_gpu_clamped_refinement_preserves_zero_violation():
    from brep_unified.unified_clamping import (
        build_clamped_edge_anchored_cloud,
        refine_clamped_cloud_gpu,
        audit,
    )
    from brep_unified.scene_loader import render_gaussian_cloud_gpu

    cloud, g, cfg = slab()
    out, bundle, _ = build_clamped_edge_anchored_cloud(cloud, g, cfg)
    blank = np.zeros((96, 96), "f")
    view = CalibratedView(
        "train_camera",
        "train",
        96,
        96,
        140.0,
        140.0,
        47.5,
        47.5,
        np.eye(4),
        np.eye(4),
        np.zeros(3),
        np.repeat(blank[:, :, None], 3, 2),
        blank,
        blank,
        blank,
        blank,
    )
    target = replace(out, shs=out.shs.copy())
    target.shs[:, 0] += 0.5
    view.rgb, view.alpha = render_gaussian_cloud_gpu(target, view)
    with pytest.raises(ValueError):
        refine_clamped_cloud_gpu(out, bundle, [replace(view, split="eval")], cfg)
    out, loss = refine_clamped_cloud_gpu(out, bundle, [view], replace(cfg, steps=15))
    assert len(loss) == 15 and loss[-1] < loss[0]
    with TemporaryDirectory(dir=ROOT) as d:
        restored = load_gaussian_ply(save_gaussian_ply(Path(d) / "refined.ply", out))
        assert audit(restored, bundle) == 0
        for before, after in zip(
            render_gaussian_cloud_gpu(out, view), render_gaussian_cloud_gpu(restored, view)
        ):
            np.testing.assert_array_equal(before, after)


def test_concave_trim_and_shared_crease_coordinates():
    from brep_unified.unified_clamping import chart, EntityKernelAnchor, reconstruct

    _, graph, _ = slab()
    polygon = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], float)
    entity = replace(
        graph.entities[0],
        local_origin=np.zeros(3),
        boundary_loops_3d=[np.c_[polygon, np.zeros(len(polygon))]],
    )
    xyz = np.array([[0.5, 1.5, 0.03], [1.5, 1.5, -0.04], [2, 1, 0.02], [0.48, 0.6, 0]])
    start = np.array([[0.5, 0, 0.0]])
    end = np.array([[0.5, 1.0, 0]])
    data = chart(entity, xyz, (start, end, np.array([17]), np.array([0])))
    a = EntityKernelAnchor(
        np.arange(4), np.arange(4), np.zeros(4), *data, np.ones(4), np.zeros(4, bool), np.zeros(4, bool)
    )
    np.testing.assert_allclose(reconstruct(entity, a), xyz, atol=1e-6)
    assert a.d_perp[1] == pytest.approx(-0.5)
    assert a.d_perp[2] == pytest.approx(0)
    assert a.d_perp[3] == pytest.approx(0.02)
    assert a.crease_id[3] == 17 and a.edge_t[3] == pytest.approx(0.6)
    np.testing.assert_allclose(a.inward_normal_3d[3], [-1, 0, 0], atol=1e-8)


def test_congruence_clamp_preserves_tangent_normal_subspace():
    from scipy.spatial.transform import Rotation
    from brep_unified.unified_clamping import congruence_scales_rotation

    rng = np.random.default_rng(725)
    rotations = Rotation.random(128, random_state=rng).as_matrix()
    frame = Rotation.random(128, random_state=rng).as_matrix()
    scales = np.exp(rng.normal(size=(128, 3)))

    def local_cov(s, r):
        factor = frame.transpose(0, 2, 1) @ (r * s[:, None, :])
        return factor @ factor.transpose(0, 2, 1)

    original = local_cov(scales, rotations)
    distance = np.sqrt(original[:, 1, 1]) * rng.uniform(0.05, 0.95, 128) / 0.48
    widths, axes = congruence_scales_rotation(scales, rotations, frame[:, :, 1], 0.48 * distance)
    actual = local_cov(widths, axes)
    np.testing.assert_allclose(np.linalg.det(axes), 1, atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.sqrt(actual[:, 1, 1]), 0.48 * distance, atol=1e-6, rtol=0)
    np.testing.assert_allclose(actual[:, ::2, ::2], original[:, ::2, ::2], atol=1e-7, rtol=0)


def test_refinement_freezes_interior_gaussians():
    from brep_unified.unified_clamping import (
        build_clamped_edge_anchored_cloud,
        refine_clamped_cloud_gpu,
    )

    cloud, graph, cfg = slab()
    cloud.means[:16, :2] = 0
    out, bundle, _ = build_clamped_edge_anchored_cloud(cloud, graph, cfg)
    assert not bundle.anchors.clamped[:16].any() and bundle.anchors.clamped.any()
    image = np.zeros((64, 64, 3), "f")
    mask = image[:, :, 0].copy()
    view = CalibratedView(
        "train",
        "train",
        64,
        64,
        80.0,
        80.0,
        31.5,
        31.5,
        np.eye(4),
        np.eye(4),
        np.zeros(3),
        image,
        mask,
        mask,
        mask,
        mask,
    )
    changed, _ = refine_clamped_cloud_gpu(out, bundle, [view], replace(cfg, steps=3))
    for key, value in vars(cloud).items():
        assert getattr(changed, key)[:16].tobytes() == value[:16].tobytes()


def test_exterior_attenuation_requires_open_rim_and_clearance():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud

    cloud, graph, cfg = slab()
    entity = graph.entities[0]
    # Four translucent exterior kernels along the same physical rim. The
    # second shares its position with an opaque row belonging to another entity.
    cloud.means[:4, 0] = [-0.3, -0.15, 0.0, 0.15]
    cloud.means[:4, 1] = [0.6, 0.6, 0.6, 0.51]
    cloud.opacities[:4] = [0.3, 0.3, 0.8, 0.3]
    cloud.means[-1] = cloud.means[1]
    graph.gaussian_entity_ids[-1] = 1
    entity.gaussian_indices = entity.gaussian_indices[:-1]
    points = np.array([[-0.5, 0.5, 2.0], [0.5, 0.5, 2.0]])
    curve = ObjectSpaceCurve(
        3,
        "line",
        points,
        np.array([[1.0, 0.0, 0.0]]),
        0.005,
        1.0,
        1.0,
        "",
        RIM,
        0.0,
        0.0,
        0.0,
        0.0,
        True,
        [],
    )
    graph.curves = [curve]
    entity.boundary_curve_ids = [3]
    for role in (RIM, CREASE):
        curve.physical_role = role
        out, bundle, _ = build_clamped_edge_anchored_cloud(cloud, graph, cfg)
        assert bool(bundle.anchors.halo[0]) == (role == RIM)
        assert not bundle.anchors.halo[1:4].any()
        assert out.opacities[0] == pytest.approx(0.075 if role == RIM else 0.3)
        np.testing.assert_array_equal(out.opacities[1:3], cloud.opacities[1:3])
        assert out.opacities[3] == cloud.opacities[3]
        assert bundle.anchors.d_perp[3] < 0
        np.testing.assert_array_equal(out.means[:4], cloud.means[:4])


def test_unsupported_chord_frozen_and_opaque_centerline_sharpened():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud, spread

    cloud, graph, cfg = slab()
    cloud.means[:3, 0] = 0
    cloud.means[:3, 1] = [-0.49, -0.51, 0.51]
    out, bundle, stats = build_clamped_edge_anchored_cloud(cloud, graph, cfg)
    a = bundle.anchors
    assert not a.verified_curve_supported[:2].any()
    for name, value in vars(cloud).items():
        np.testing.assert_array_equal(getattr(out, name)[:2], value[:2])
    assert a.edge_centerline[2] and not a.curve_anchored_mask[2]
    np.testing.assert_array_equal(out.means[2], cloud.means[2])
    assert spread(out, [2], a.inward_normal_3d[2:3])[0] == pytest.approx(0.65 * a.sigma_perp_raw[2])


def test_short_barrier_at_segment_endpoint_does_not_verify_chord():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud

    cloud, graph, cfg = slab()
    graph.curves[0].points_3d = np.array([[0.40, 0.5, 2], [0.49, 0.5, 2]])
    out, anchors, _ = build_clamped_edge_anchored_cloud(cloud, graph, cfg)
    assert not anchors.anchors.verified_curve_supported.any()
    for key, values in vars(cloud).items():
        np.testing.assert_array_equal(getattr(out, key), values)


def test_moderate_in_place_and_corner_fallback():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud, spread

    cloud, graph, cfg = slab()
    cloud.means[:2, :2] = [[0.0, 0.36], [0.473, 0.48]]
    out, state, _ = build_clamped_edge_anchored_cloud(cloud, graph, cfg)
    a = state.anchors
    assert (a.clamped[:2] & ~a.ribbon[:2]).all()
    assert np.count_nonzero(a.source_indices < 2) == 2
    np.testing.assert_array_equal(cloud.means[:2], out.means[:2])
    np.testing.assert_allclose(
        spread(out, [0, 1], a.inward_normal_3d[:2]), cfg.clamp_kappa * a.d_perp[:2]
    )


def _sheet_grid():
    cloud, g, cfg = slab()
    uv = np.linspace(-0.48, 0.48, 45)
    u, v = np.meshgrid(uv, uv)
    x = np.c_[u.ravel(), v.ravel(), np.full(u.size, 2.0)].astype("f")
    c = GaussianCloud(**{k: np.repeat(a[:1], len(x), axis=0) for k, a in vars(cloud).items()})
    c.means = x
    c.scales[:] = [0.022, 0.022, 0.004]
    from brep_unified.unified_clamping import refresh

    refresh(c, np.arange(len(x)))
    c.opacities[:] = 0.93
    g.entities[0].gaussian_indices = np.arange(len(x))
    g.gaussian_entity_ids = np.zeros(len(x), int)
    return c, g, cfg


def test_coupled_crease_edit_zero_3d_seam_gap_and_jacobian(monkeypatch):
    from brep_unified.unified_editor import (
        deform_shared_crease,
        deform_uncoupled_rigid_baseline,
        evaluate_seam_integrity,
    )
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud

    c, g, cfg = _sheet_grid()
    e = g.entities[0]
    axes = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    hinge = e.boundary_loops_3d[0][2:4].astype(float)

    def fold(x):
        return hinge[0] + (x - hinge[0]) @ axes

    wall = replace(
        e,
        entity_id=1,
        local_origin=fold(e.local_origin),
        local_axes=axes,
        boundary_loops_3d=[fold(e.boundary_loops_3d[0])],
        gaussian_indices=e.gaussian_indices + len(c.means),
    )
    n = len(c.means)
    c = GaussianCloud(**{k: np.concatenate([v, v]) for k, v in vars(c).items()})
    c.means[n:] = fold(c.means[n:])
    c.quats_wxyz[n:] = Rotation.from_matrix(axes.T).as_quat()[[3, 0, 1, 2]]
    g.entities.append(wall)
    g.gaussian_entity_ids = np.repeat([0, 1], n)
    g.shared_creases = [SharedCreaseEdge(0, 0, 1, [3], hinge, np.tile([-1, 0, 0], (2, 1)), 90.0, 1.0)]
    c, b, _ = build_clamped_edge_anchored_cloud(c, g, cfg)
    delta = lambda x: np.broadcast_to([0, 0.4, 0], x.shape)
    rigid = deform_uncoupled_rigid_baseline(c, g, b, 0, delta)
    coupled = deform_shared_crease(c, g, b, 0, delta)
    import torch

    if torch.cuda.is_available():
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda, "is_available", lambda: False)
            reference = deform_shared_crease(c, g, b, 0, delta)
        # Quaternion signs and principal-axis order are nonunique. Compare the
        # transported covariance itself, in addition to centers and frames.
        for name in ("means", "cov6"):
            np.testing.assert_allclose(
                getattr(coupled.cloud, name), getattr(reference.cloud, name), atol=1e-5, rtol=0
            )
        for name in ("inward_normal_3d", "edge_tangent_3d", "surface_normal_3d", "d_perp"):
            np.testing.assert_allclose(
                getattr(coupled.bundle.anchors, name),
                getattr(reference.bundle.anchors, name),
                atol=1e-5,
                rtol=0,
            )
    assert evaluate_seam_integrity(rigid)["seam_gap_3d_mean"] == pytest.approx(0.4)
    metrics = evaluate_seam_integrity(coupled)
    assert metrics["seam_gap_3d_max"] < 1e-6 and metrics["violations"] == 0
    for entity in coupled.graph.entities:
        np.testing.assert_allclose(entity.boundary_loops_3d[0][2:4], hinge + delta(hinge))
    cc = coupled.cloud
    assert (cc.scales > 0).all() and np.isfinite(cc.cov6).all()
    assert np.max(cc.cov6[:n, 3]) > 1.1 * np.max(c.cov6[:n, 3])
    np.testing.assert_allclose(
        np.linalg.det(Rotation.from_quat(cc.quats_wxyz[:, [1, 2, 3, 0]]).as_matrix()), 1, atol=1e-6
    )


def test_revolution_shell_parametric_edit_jacobian():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud
    from brep_unified.unified_editor import deform_revolution_shell

    c, g, cfg = _sheet_grid()
    theta = 20 * c.means[:, 0]
    c.means = np.c_[np.cos(theta), np.sin(theta), c.means[:, 1]].astype("f")
    e = replace(
        g.entities[0],
        archetype=SHELL,
        axis_origin=np.zeros(3),
        axis_dir=np.array([0.0, 0.0, 1.0]),
        profile_h=np.array([-0.5, 0.5]),
        profile_r=np.ones(2),
    )
    g.entities = [e]
    c, b, _ = build_clamped_edge_anchored_cloud(c, g, cfg)
    op = deform_revolution_shell(c, g, b, 0, 1.3, 1.1, 15)
    rot = Rotation.from_euler("x", 15, degrees=True).as_matrix()
    np.testing.assert_allclose(op.graph.entities[0].axis_dir, rot[:, 2])
    back = op.cloud.means @ rot
    np.testing.assert_allclose(np.linalg.norm(back[:, :2], axis=1), 1.3, atol=1e-6)
    np.testing.assert_allclose(back[:, 2], 1.1 * c.means[:, 2], atol=1e-6)
    assert np.isfinite(op.cloud.cov6).all() and op.cloud.scales.min() > 0
    idx = b.anchors.indices[~b.anchors.curve_anchored_mask]
    assert len(idx)
    jac = rot @ np.diag([1.3, 1.3, 1.1])
    r = Rotation.from_quat(c.quats_wxyz[idx][:, [1, 2, 3, 0]]).as_matrix()
    factor = jac @ (r * c.scales[idx, None, :])
    cov = factor @ factor.transpose(0, 2, 1)
    np.testing.assert_allclose(
        op.cloud.cov6[idx], cov[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]], atol=1e-9
    )


def test_object_space_cutout_no_2d_mask():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud, audit
    from brep_unified.unified_editor import deform_freeform_curve_and_cutout
    from brep_unified.scene_loader import render_gaussian_cloud_gpu

    c, g, cfg = _sheet_grid()
    c, b, _ = build_clamped_edge_anchored_cloud(c, g, cfg)
    op = deform_freeform_curve_and_cutout(c, g, b, 0, sdf=lambda uv: np.linalg.norm(uv, axis=1) - 0.19)
    assert op.removed_rows > 0 and op.rim_violations == 0 and audit(op.cloud, op.bundle) == 0
    blank = np.zeros((96, 96), "f")
    v = CalibratedView(
        "eye",
        "eval",
        96,
        96,
        140,
        140,
        47.5,
        47.5,
        np.eye(4),
        np.eye(4),
        np.zeros(3),
        None,
        blank,
        blank,
        blank,
        blank,
    )
    for shift in [0, 0.15]:
        pose = np.eye(4)
        pose[0, 3] = shift
        view = replace(v, c2w=pose, w2c=np.linalg.inv(pose), cam_center=pose[:3, 3])
        cx = int(47.5 - 70 * shift)
        assert render_gaussian_cloud_gpu(c, view)[1][48, cx] > 0.95
        alpha = render_gaussian_cloud_gpu(op.cloud, view)[1]
        assert alpha[48, cx] < 0.01 and alpha[48, cx + 22] > 0.95


def test_voxel_light_field_and_npr_boundary_clamp():
    from brep_unified.unified_clamping import build_clamped_edge_anchored_cloud, audit
    from brep_unified.cross_domain_npr import compute_voxel_light_field_gpu, stylize_brep_cloud_npr

    c, g, cfg = _sheet_grid()
    c, b, _ = build_clamped_edge_anchored_cloud(c, g, cfg)
    # Two probes at equal height, one underneath the opaque sheet.
    k = np.argmin(np.linalg.norm(c.means[:, :2], axis=1))
    xyz = np.array([[*c.means[k, :2], 1.94], [0.8, 0, 1.94]], "f")
    probes = GaussianCloud(**{k: np.concatenate([v, v[:2]]) for k, v in vars(c).items()})
    probes.means[-2:] = xyz
    probes.opacities[-2:] = 0.001
    vis, ao = compute_voxel_light_field_gpu(probes, sun_direction=(0, 0, 1))
    for values in (vis, ao):
        assert np.all((values >= 0) & (values <= 1))
    assert vis[-2] + 0.1 < vis[-1]
    oil = stylize_brep_cloud_npr(c, g, b, "impasto_oil_tangential", (vis[:-2], ao[:-2]))
    assert b.anchors.curve_anchored_mask.any() and audit(oil, b) == 0


def test_compact_brep_mesh_export_and_reload():
    import trimesh
    from brep_unified.compact_brep_exporter import export_compact_brep

    cloud, network, views, _ = synthetic()
    cfg = BRepConfig()
    curves = disentangle_object_space_edges(cloud, network, views, cfg)
    graph = perceive_brep_entities(cloud, curves, network, views, cfg)
    with TemporaryDirectory(dir=ROOT) as folder:
        obj = Path(folder) / "fold.obj"
        ply = save_gaussian_ply(obj.with_suffix(".ply"), cloud)
        mesh, atlas, stats = export_compact_brep(graph, cloud, obj, ply, ply)
        for path in (obj, obj.with_suffix(".mtl"), obj.parent / "atlas.png"):
            assert resolve_read_path(path).is_file()
        restored = trimesh.load(resolve_read_path(obj), force="mesh", process=False)
        assert len(restored.vertices) > 0 and len(restored.faces) == len(mesh.faces) > 0
        assert np.isfinite(restored.visual.uv).all() and atlas.shape == (1024, 1024, 3)
        assert set(mesh.kinds) == {PLANE, PATCH, SHELL}
        assert stats["compression_ratio"] > 1
        assert stats["point_to_mesh_p90_normalized"] < 0.002


def test_naive_shrink_vs_congruence_clamp_subspace():
    from brep_unified.baselines_and_ablations import naive_uniform_shrink
    from brep_unified.unified_clamping import spread, congruence_scales_rotation

    raw, _, cfg = slab()
    ids = np.arange(len(raw.means))
    axes = Rotation.random(len(ids), random_state=12).as_matrix()
    t, n, s = axes.transpose(2, 0, 1)
    before = spread(raw, ids, n)
    gamma = np.linspace(0.14, 0.94, len(ids))
    shrunk = naive_uniform_shrink(raw, (ids, before * gamma / cfg.clamp_kappa, n), cfg.clamp_kappa)
    scales, rot = congruence_scales_rotation(
        raw.scales, Rotation.from_quat(raw.quats_wxyz[:, [1, 2, 3, 0]]).as_matrix(), n, before * gamma
    )
    for direction in [t, s, unit(t + s)]:
        original = spread(raw, ids, direction)
        np.testing.assert_allclose(spread(shrunk, ids, direction), gamma * original, atol=1e-7)
        actual = np.linalg.norm(np.einsum("ni,nij->nj", direction, rot) * scales, axis=1)
        np.testing.assert_allclose(actual, original, atol=1e-6, rtol=0)


def test_ablation_all_barriers_fragments_veined_leaf():
    from brep_unified.baselines_and_ablations import all_barriers

    raw, network, views, bounds = synthetic()
    # The densely sampled vein crosses the entire lamina between grid rows.
    rows = np.arange(bounds[2], bounds[3])
    cloud = GaussianCloud(**{key: value[rows].copy() for key, value in vars(raw).items()})
    cfg = BRepConfig()
    base = disentangle_object_space_edges(raw, network, views, cfg)[3]
    assert base.physical_role == TEXTURE
    u = np.linspace(-1.03, 1.03, 501)
    y = 0.55 / 32
    xyz = np.c_[3 + u, np.full_like(u, y), 0.15 * u * u + 0.1 * y * y]
    curve = replace(base, points_3d=xyz, tangents_3d=unit(np.gradient(xyz, axis=0)))
    graph = perceive_brep_entities(cloud, [curve], {}, views, cfg)
    forced = all_barriers(cloud, graph, {}, views, cfg)

    def patches(g):
        return [e for e in g.entities if e.archetype == PATCH]

    assert len(patches(graph)) == 1
    assert len(patches(forced)) >= 2
    assert sorted(len(e.gaussian_indices) for e in patches(forced))[-2] > len(rows) // 4


def test_textured_mesh_camera_depth_uv_and_concave_trim():
    from brep_unified.compact_brep_exporter import Mesh, planar_chart, render_textured_mesh_exact_camera

    cloud, graph, _ = slab()
    polygon = np.array([[0, 0], [1, 0], [1, 0.4], [0.4, 0.4], [0.4, 1], [0, 1]])
    boundary = np.c_[polygon, np.full(len(polygon), 2.0)]
    xy, faces = planar_chart(replace(graph.entities[0], boundary_loops_3d=[boundary]))
    area = abs(np.cross(xy[faces[:, 1]] - xy[faces[:, 0]], xy[faces[:, 2]] - xy[faces[:, 0]])).sum() / 2
    assert abs(area - 0.64) < 1e-9
    _, _, views, _ = synthetic()
    v = replace(views[0], width=18, height=16, fx=11.0, fy=12.0, cx=5.0, cy=4.0)
    screen = np.array([[2, 2], [14, 2], [2, 14]])
    depth = np.array([1.0, 2.0, 3.0])
    camera = np.c_[(screen - [v.cx, v.cy]) / [v.fx, v.fy] * depth[:, None], depth]
    xyz = np.vstack((camera, camera * 2)) @ v.c2w[:3, :3].T + v.c2w[:3, 3]
    uv = np.array([[0.25, 0.75], [0.75, 0.75], [0.25, 0.25], [0.75, 0.25], [0.75, 0.25], [0.75, 0.25]])
    mesh = Mesh(xyz, np.array([[0, 1, 2], [3, 4, 5]]), uv, np.array([PLANE, PLANE]))
    atlas = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], np.uint8)
    rgb = render_textured_mesh_exact_camera(mesh, atlas, v, bg_val=0)
    np.testing.assert_array_equal(rgb[0, 0], 0)
    from_view = render_textured_mesh_exact_camera(mesh, atlas, replace(v, bg_val=0.2))
    np.testing.assert_array_equal(from_view[0, 0], [51, 51, 51])
    # At (5,5), screen barycentrics (.5,.25,.25) become (.706,.176,.118).
    b = np.array([0.5, 0.25, 0.25]) / depth
    _, tx, ty = b / b.sum()
    expected = (1 - ty) * ((1 - tx) * atlas[0, 0] + tx * atlas[0, 1]) + ty * (
        (1 - tx) * atlas[1, 0] + tx * atlas[1, 1]
    )
    np.testing.assert_allclose(rgb[5, 5], expected, atol=0.51)


def test_residual_isosurface_and_two_sided_atlas():
    from scipy.spatial import cKDTree
    from brep_unified.compact_brep_exporter import export_compact_brep, bake_colors

    c, g, _ = slab()
    ids = np.arange(len(c.means))
    # Two colored layers sampled at equal distance from the bake point.
    c.means[:] = 0
    c.means[::2, 2], c.means[1::2, 2] = 0.02, -0.02
    c.rgb_dc[::2], c.rgb_dc[1::2] = [1, 0, 0], [0, 0, 1]
    ids2 = ids[:2]
    point = np.zeros((2, 3))
    normals = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    colors = bake_colors(c, ids2, cKDTree(c.means[ids2]), point, normals)
    np.testing.assert_allclose(colors, [[255, 0, 0], [0, 0, 255]], atol=1)
    c.means[1] = c.means[0]
    c.surfel_normals[1] = [1, 0, 0]
    color = bake_colors(c, ids2, cKDTree(c.means[ids2]), point[:1], normals[:1])
    assert color[0, 0] > 20 * color[0, 2]
    c.means[:, :2] = np.repeat(
        np.random.default_rng(17).normal(size=(len(ids) // 2, 2)) * 0.02, 2, axis=0
    )
    g.entities = [replace(g.entities[0], archetype=RESIDUAL)]
    with TemporaryDirectory(dir=ROOT) as folder:
        obj = Path(folder) / "proxy.obj"
        ply = save_gaussian_ply(obj.with_suffix(".ply"), c)
        mesh, atlas, stats = export_compact_brep(g, c, obj, ply, ply, atlas_size=128)
        assert set(mesh.kinds) == {RESIDUAL} and 0 < len(mesh.faces) <= 8000
        assert "g volumetric_residual\nf " in obj.read_text()
        assert stats["surface_rows"] == len(ids)
        assert mesh.face_uv.shape == mesh.faces.shape
        assert np.all((mesh.uv >= 0) & (mesh.uv <= 1))
        assert atlas[:, :, 0].max() > 200 and atlas[:, :, 2].max() > 200


@pytest.mark.parametrize("kind", [PLANE, PATCH])
def test_cuda_crease_jacobian_matches_original_transport(kind):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA transport requires a CUDA device")
    from brep_unified._crease_cuda import surface_batch
    from brep_unified.unified_editor import _surface_map

    c, g, _ = slab()
    e = g.entities[0]
    loop = e.boundary_loops_3d[0].astype(float)
    e = replace(
        e,
        archetype=kind,
        periodic_ctrl_2d=loop[:, :2],
        camber_coeffs=np.array([0, 0.001, 0, 0.02, 0, -0.01]),
    )
    delta = lambda x: np.column_stack([0.05 * x[:, 0], 0.04 * x[:, 1], 0.1 + 0.02 * x[:, 0] ** 2])
    params = (e, loop[:1], loop[1:2], delta, 0.42)
    reference, fast = _surface_map(*params), surface_batch(*params)
    x = np.random.default_rng(42).uniform(-0.48, 0.48, (256, 3))
    x[:, 2] = 2 + x[:, 2] * 0.02
    eps = 1e-5
    original = np.stack(
        [(reference(x + h) - reference(x - h)) / (2 * eps) for h in eps * np.eye(3)], axis=2
    )
    plus, minus = np.split(
        fast(np.vstack([x + h for h in eps * np.eye(3)] + [x - h for h in eps * np.eye(3)])), 2
    )
    jac = ((plus - minus) / (2 * eps)).reshape(3, len(x), 3).transpose(1, 2, 0)
    np.testing.assert_allclose(jac, original, atol=1e-5, rtol=0)
    np.testing.assert_allclose(fast(x), reference(x), atol=1e-9, rtol=0)
