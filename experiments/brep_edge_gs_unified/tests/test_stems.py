import ast
import tempfile
import unittest
from pathlib import Path
import numpy as np
from brep_unified.schema_and_io import ROOT, WORK, STEM_ROOT, resolve_read_path, resolve_write_path

REFERENCE = WORK.parent
from brep_unified.scene_loader import StemView as View
from brep_unified.stem.centerline_radius_opt import optimize_centerlines_and_radii
from brep_unified.stem.manifold_tubes import build_manifold_stem_surface, radial_clearance
from brep_unified.stem.intersection_audit import calculate, crosses
from brep_unified.stem.profiles import observations


def fixture():
    nodes = []
    edges = []
    paths = []
    order = []

    def branch(points, head=None):
        ids = []
        for j, q in enumerate(points):
            if j == 0 and head is not None:
                ids.append(head)
            else:
                ids.append(len(nodes))
                nodes.append(q)
        path = len(set(paths))
        for i, (a, b) in enumerate(zip(ids, ids[1:])):
            edges.append((a, b))
            paths.append(path)
            order.append(i)
        return ids

    stem = branch(np.linspace([0, -0.78, 0], [0, 0.10, 0], 26))
    for sign in (-1, 1):
        branch(np.linspace([0, 0.10, 0], [sign * 0.85 * np.tan(np.deg2rad(11)), 0.95, 0], 24), stem[-1])
    branch(
        np.array(
            [
                [-1.2, -0.7, 0],
                [-1.2, -0.30, 0],
                [-1.2, 0, 0],
                [-1.18, 0.012, 0],
                [-0.96, -0.12, 0.01],
                [-0.81, -0.26, 0.02],
            ]
        )
    )
    for i in range(2):
        branch(
            np.linspace(
                [1.0 + 0.075 * i, -0.65 + 0.008 * i, 0.018 * i],
                [1.0 + 0.075 * i, 0.82 + 0.008 * i, 0.018 * i],
                29,
            )
        )
    x = np.array(nodes)
    e = np.array(edges)
    r = np.full((len(e), 2), 0.048)
    m = dict(
        node_xyz=x,
        edge_nodes=e,
        edge_rest_xyz=x[e],
        edge_radius=r,
        edge_group=np.ones(len(e), int),
        edge_kind=np.zeros(len(e), int),
        edge_path_id=np.array(paths),
        edge_link_id=np.full(len(e), -1),
        edge_vertex_index=np.array(order),
        p_med=np.array(0.01),
        anchor_node=np.array([stem[0]]),
    )
    return m, np.asarray(stem[4:-4])


def cameras(m):
    true = m["node_xyz"].copy() + np.array([0.0025, 0, 0.0018])
    views = []
    shape = (272, 336)
    py, px = np.indices(shape)
    for i, theta in enumerate(np.arange(16) * 2 * np.pi / 16):
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        w2c = np.eye(4)
        w2c[:3, :3] = rot
        w2c[2, 3] = 30
        xyz = true @ rot.T + w2c[:3, 3]
        uv = xyz[:, :2] / xyz[:, 2:] * 3000 + [168, 136]
        alpha = np.zeros(shape)
        depth = np.zeros(shape)
        for a, b in m["edge_nodes"]:
            lo = np.maximum(0, np.floor(np.minimum(uv[a], uv[b]) - 8).astype(int))
            hi = np.minimum(shape[::-1], np.ceil(np.maximum(uv[a], uv[b]) + 8).astype(int) + 1)
            sl = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
            dx = px[sl] - uv[a, 0]
            dy = py[sl] - uv[a, 1]
            u, v = uv[b] - uv[a]
            t = np.clip((dx * u + dy * v) / (u * u + v * v), 0, 1)
            z = (1 - t) * xyz[a, 2] + t * xyz[b, 2]
            r = 3000 * 0.052 / z
            coverage = np.clip(0.5 + (r - np.hypot(dx - t * u, dy - t * v)) / 1.7, 0, 1)
            depth[sl] = np.where((coverage > 0) & ((depth[sl] == 0) | (depth[sl] > z)), z, depth[sl])
            alpha[sl] = np.maximum(alpha[sl], coverage)
        views.append(
            View(f"train_{i:02d}", alpha, depth, w2c, np.array([3000, 3000]), np.array([168, 136]))
        )
    return views


class Tests(unittest.TestCase):
    def bark_fixture(self):
        from brep_unified.stem.stem_gaussian_clamping import build_anchors

        g = dict(
            node_xyz=np.array([[0.0, 0.0, 0.0], [0, 0, 1], [1, 0, 2], [-1, 0, 2]]),
            edge_nodes=np.array([[0, 1], [1, 2], [1, 3]]),
            edge_group=np.ones(3),
            edge_radius=np.full((3, 2), 0.12),
            anchor_node=np.array([0]),
            normalization_scale=1.0,
            source_to_canonical_rotation=np.eye(3),
            source_origin=np.zeros(3),
            surface_ids=np.array([0, 1, 2]),
            surface_edge=np.arange(3),
        )
        names = (
            list("xyz")
            + [
                f"{k}_{i}"
                for k, n in [("rot", 4), ("scale", 3), ("f_dc", 3), ("f_rest", 45)]
                for i in range(n)
            ]
            + ["opacity"]
        )
        rows = np.zeros(6, dtype=[(k, "<f4") for k in names])
        x = np.array(
            [
                [0, 0.09, 0.4],
                [0.51, 0.09, 1.5],
                [-0.4, 0.1, 1.4],
                [1.02, 0.4, 2.1],
                [1.025, 0.41, 2.11],
                [0, 0.4, -0.3],
            ]
        )
        for k, v in zip("xyz", x.T):
            rows[k] = v
        rows["rot_0"] = 0.9
        rows["rot_3"] = 0.4
        for i, v in enumerate([0.03, 0.07, 0.04]):
            rows[f"scale_{i}"] = np.log(v)
        return g, rows, build_anchors(rows, g)

    def test_cylindrical_stem_clamp_and_frozen_leaves(self):
        from brep_unified.stem import vanilla_sh3 as gs
        from brep_unified.stem.stem_gaussian_clamping import clamp, radial_sigma, covariance

        g, rows, a = self.bark_fixture()
        out, band, _ = clamp(rows, a)
        self.assertTrue(band.all())
        self.assertLess(a.roundtrip_error, 1e-5)
        # This bound row falls beyond the terminal plane. Its coordinates
        # must decode without a per-row residual or a displaced center.
        from brep_unified.stem.stem_gaussian_clamping import build_anchors

        caprows = rows.copy()
        caprows["x"][1] = 1.10
        caprows["z"][1] = 2.10
        cap = build_anchors(caprows, g)
        self.assertTrue((cap.edge_id >= len(g["edge_nodes"])).any())
        self.assertTrue(((cap.s_t >= 0) & (cap.s_t <= 1)).all())
        np.testing.assert_allclose(cap.reconstruct(), gs.xyz(caprows)[cap.ids], atol=1e-9)
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as d:
            p = Path(d) / "stem.ply"
            gs.write(p, out)
            re = gs.read(p)
            self.assertEqual(rows[3:].tobytes(), re[3:].tobytes())
            self.assertTrue((radial_sigma(re[a.ids], a.normal) <= 0.48 * a.clearance).all())
            proj = np.eye(3) - a.normal[:, :, None] * a.normal[:, None, :]
            self.assertLess(
                abs(proj @ (covariance(re[a.ids]) - covariance(rows[a.ids])) @ proj).max(), 1e-7
            )
            np.testing.assert_array_equal(gs.xyz(re), gs.xyz(rows))

    def test_articulated_branch_bend_zero_fork_gap_and_jacobian(self):
        from brep_unified.stem.articulated_branch_rig import (
            build_articulated_plant_rig,
            field,
            fork_gap,
            pose_articulated_plant,
            pose_uncoupled_rigid_baseline,
        )
        from brep_unified.stem.stem_gaussian_clamping import clamp, matrix
        from brep_unified.stem.vanilla_sh3 import xyz

        g, rows, a = self.bark_fixture()
        rest = clamp(rows, a)[0]
        r = build_articulated_plant_rig(rest, g, a)
        commands = [(1, [0, 1, 0], 30)]
        posed, viol = pose_articulated_plant(r, commands)
        cut, _ = pose_uncoupled_rigid_baseline(r, commands)
        self.assertEqual(viol, 0)
        self.assertLess(fork_gap(r, commands), 1e-12)
        self.assertGreater(fork_gap(r, commands, True), 0.05)
        self.assertEqual(posed[-1].tobytes(), rest[-1].tobytes())
        self.assertGreater(np.linalg.norm(xyz(posed)[3] - xyz(rest)[3]), 0.1)
        np.testing.assert_allclose(np.linalg.det(matrix(posed)), 1, atol=1e-7)
        expected = matrix(posed)[3] @ matrix(rest)[3].T
        np.testing.assert_allclose(
            xyz(posed)[4] - xyz(posed)[3], expected @ (xyz(rest)[4] - xyz(rest)[3]), atol=2e-7
        )
        p = np.array([[0.15, 0.06, 1.08]])
        J = field(r, p, np.array([2]), commands, derivative=True)[1][0]
        eps = 1e-6
        for i, u in enumerate(np.eye(3)):
            eval_at = lambda h: field(r, p + h * u, np.array([2]), commands)[0][0]
            np.testing.assert_allclose(J[:, i], (eval_at(eps) - eval_at(-eps)) / (2 * eps), atol=1e-6)

    def test_boundaries(self):
        for p in (
            REFERENCE,
            ROOT.parent / "brep_edge_gs_v01",
            ROOT.parent / "universal_botanical_v01",
            Path("/tmp"),
        ):
            with self.assertRaises(PermissionError):
                resolve_write_path(p / "model.npz")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache") as tmp:
            link = Path(tmp) / "link"
            link.symlink_to(REFERENCE, target_is_directory=True)
            with self.assertRaises(PermissionError):
                resolve_write_path(link / "model.npz")
        self.assertEqual(resolve_write_path(ROOT / "outputs"), ROOT / "outputs")
        with self.assertRaises(PermissionError):
            resolve_read_path("/etc/passwd")

    def test_occlusion_bridger_accepts_hidden_gap_and_vetoes_empty_sky(self):
        from brep_unified.stem.occlusion_bridger import (
            bridge_occluded_stem_gaps,
            audit_bridges_on_heldout,
        )

        xyz = np.array([[-0.5, 0.0, 3.0], [-0.15, 0.0, 3.0], [0.15, 0.0, 3.0], [0.5, 0.0, 3.0]])
        edges = np.array([[0, 1], [2, 3]])
        g = dict(
            node_xyz=xyz,
            edge_nodes=edges,
            edge_group=np.ones(2, int),
            edge_kind=np.zeros(2, int),
            edge_radius=np.full((2, 2), 0.04),
            edge_link_id=np.full(2, -1),
            p_med=0.01,
            anchor_node=[0],
        )
        views = []
        for i in range(2):
            w = np.eye(4)
            w[0, 3] = 0.1 * i
            views.append(
                View(
                    f"train_{i}",
                    np.ones((80, 80)),
                    np.ones((80, 80)),
                    w,
                    np.array([120, 120]),
                    np.array([40, 40]),
                )
            )
        m, stats = bridge_occluded_stem_gaps(g, views)
        self.assertEqual((stats["before"], stats["after"]), (2, 1))
        self.assertEqual(len(m["edge_nodes"]) - len(m["node_xyz"]) + 1, 0)
        self.assertTrue(np.all(m["edge_kind"][m["edge_bridge_id"] == 0] == 3))
        held = View(
            "test_0", views[0].alpha, views[0].depth, np.eye(4), views[0].focal, views[0].principal
        )
        self.assertEqual(audit_bridges_on_heldout(m, [held])["heldout_occluded_pct"], 100)
        with self.assertRaises(ValueError):
            bridge_occluded_stem_gaps(g, [held])
        views[0].alpha.fill(0)
        untouched, stats = bridge_occluded_stem_gaps(g, views)
        self.assertEqual(stats["after"], 2)
        self.assertFalse(np.any(untouched["edge_kind"] == 3))

    def test_7species_consolidator_and_mesher_preserves_manifold_chi2(self):
        from brep_unified.scene_loader import SCENES

        ALL_SCENES = SCENES[4:]
        from brep_unified.stem.geometry import topology

        for species in ALL_SCENES:
            with self.subTest(species=species):
                rows = (
                    (STEM_ROOT / "outputs/iter2/primary_meshes" / (species + ".obj"))
                    .read_text()
                    .splitlines()
                )
                v = np.array([r.split()[1:] for r in rows if r.startswith("v ")], float)
                f = np.array([r.split()[1:] for r in rows if r.startswith("f ")], int) - 1
                self.assertTrue(np.isfinite(v).all() and f.min() >= 0 and f.max() < len(v))
                topo = topology(v, f)
                self.assertEqual(topo["euler_characteristics"], [2] * topo["connected_surfaces"])
                for k in (
                    "boundary_edges",
                    "nonmanifold_edges",
                    "inconsistent_winding_edges",
                    "zero_area_triangles",
                ):
                    self.assertEqual(topo[k], 0)

    def test_coaxial_duplicate_consolidation_fuses_tracks_and_preserves_fork(self):
        from brep_unified.stem.skeleton_consolidator import (
            consolidate_coaxial_stem_graph,
            physical_coverage,
        )

        # Two aligned tracks with the shorter one tilted six degrees around its midpoint.
        y = np.linspace(-0.3, 0.3, 25)
        trunk = np.column_stack((0 * y, y, 0 * y))
        duplicate = np.column_stack((0.035 + np.tan(np.deg2rad(6)) * y, y, 0 * y))
        branch = duplicate[12] + np.arange(1, 17)[:, None] * np.array([0.023, 0.023, 0])
        x = np.vstack((trunk, duplicate, branch))
        paths = [np.arange(25), np.arange(25, 50), np.r_[37, np.arange(50, 66)]]
        e = np.concatenate([np.column_stack((ns[:-1], ns[1:])) for ns in paths])
        n = len(e)
        m = dict(
            node_xyz=x,
            edge_nodes=e,
            edge_rest_xyz=x[e],
            edge_radius=np.full((n, 2), 0.05),
            p_med=np.array(0.01),
            edge_group=np.ones(n, int),
            edge_kind=np.zeros(n, int),
            edge_path_id=np.repeat(np.arange(3), [24, 24, 16]),
            edge_link_id=np.full(n, -1),
            edge_vertex_index=np.concatenate([np.arange(len(ns) - 1) for ns in paths]),
            anchor_node=np.array([0]),
            edge_shell_count=np.ones(n, int),
            surface_ids=np.arange(n),
            surface_edge=np.arange(n),
            surface_xyz=x[e].mean(1) + [0, 0, 0.025],
            surface_weight=np.ones(n),
        )
        c = consolidate_coaxial_stem_graph(m)
        self.assertFalse(np.any(c["edge_path_id"] == 1))
        self.assertTrue(np.any(c["edge_path_id"] == 2))
        np.testing.assert_equal(c["node_xyz"][c["edge_nodes"][-1, 1]], branch[-1])
        for k in ("surface_ids", "surface_xyz", "surface_weight"):
            np.testing.assert_array_equal(m[k], c[k])
        seg = c["edge_rest_xyz"][c["surface_edge"]]
        t = c["surface_t"][:, None]
        np.testing.assert_allclose(
            np.linalg.norm(c["surface_xyz"] - (1 - t) * seg[:, 0] - t * seg[:, 1], axis=1),
            c["surface_distance"],
        )
        self.assertEqual(c["edge_shell_count"].sum(), n)
        self.assertEqual(len(c["edge_nodes"]) + 1, len(c["node_xyz"]))
        self.assertEqual(np.count_nonzero(np.bincount(c["edge_nodes"].ravel()) == 3), 1)
        self.assertEqual(physical_coverage(m, c)["tube_within_1r"], 1.0)
        stats = build_manifold_stem_surface(c)[3]
        self.assertEqual(stats["audit"]["crossing_pairs"], 0)
        self.assertEqual(stats["graph_components"], 1)

    def test_crossing_rooted_components_and_detached_evidence(self):
        from brep_unified.stem.skeleton_consolidator import consolidate_coaxial_stem_graph

        y = np.linspace(-1, 1, 21)
        x = np.vstack(
            [np.column_stack((s * 0.2 * y, y, 0 * y)) for s in (-1, 1)] + [[[2.0, 0, 0], [2.0, 1, 0]]]
        )
        e = np.vstack(
            [np.column_stack((np.arange(20), np.arange(1, 21))) + s for s in (0, 21)] + [[[42, 43]]]
        )
        n = len(e)
        model = dict(
            node_xyz=x,
            edge_nodes=e,
            edge_rest_xyz=x[e],
            edge_radius=np.full((n, 2), 0.05),
            p_med=np.array(0.015),
            edge_group=np.r_[np.ones(n - 1, int), 2],
            edge_kind=np.zeros(n, int),
            edge_path_id=np.repeat([0, 1, 2], [20, 20, 1]),
            edge_link_id=np.full(n, -1),
            edge_vertex_index=np.arange(n),
            anchor_node=np.array([0, 21]),
            edge_shell_count=np.ones(n, int),
            surface_edge=np.arange(n),
            surface_xyz=x[e].mean(1),
            surface_weight=np.ones(n),
            surface_ids=np.arange(n),
        )
        out = consolidate_coaxial_stem_graph(model)
        for key in ("edge_rest_xyz", "edge_group", "edge_radius", "anchor_node", "surface_edge"):
            np.testing.assert_array_equal(out[key], model[key])
        self.assertEqual(len(out["node_xyz"]) - len(out["edge_nodes"]), 3)

    def test_strict_interior(self):
        tri = np.array([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]] * 4)
        a = np.array([[0.2, 0.2, 1], [0, 0, 1], [0.5, 0.5, 1], [0.2, 0.2, 0]])
        b = a.copy()
        b[:, 2] = -1
        np.testing.assert_array_equal(crosses(a, b, tri), [True, False, False, False])

    def test_quarantine(self):
        m, _ = fixture()
        v = cameras(m)[0]
        v.name = "test_00"
        with self.assertRaises(ValueError):
            optimize_centerlines_and_radii(m, [v])

    def test_contact_clearance_keeps_exposed_bark(self):
        # A narrow neighbor clips the facing side of the wider stem.
        graph = dict(
            edge_nodes=np.array([[0, 1], [2, 3]]),
            p_med=0.01,
            node_xyz=np.array([[0.0, -1, 0], [0, 1, 0], [0.11, -1, 0], [0.11, 1, 0]]),
            edge_radius=np.array([[0.12, 0.12], [0.04, 0.04]]),
        )
        phi = 2 * np.pi * np.arange(12) / 12
        wall = 0.12 * np.stack((np.cos(phi), np.zeros_like(phi), np.sin(phi)), axis=1)
        scale = radial_clearance(np.zeros((1, 3)), wall[None], np.array([0]), graph)[0]
        distance = np.hypot(wall[:, 0] - 0.11, wall[:, 2])
        np.testing.assert_array_equal(scale[distance > 0.0402], 1.0)
        self.assertLess(scale[0], 1.0)
        self.assertGreaterEqual(scale.min(), 0.25)

    def test_composite(self):
        m, station = fixture()
        views = cameras(m)
        fitted, report = optimize_centerlines_and_radii(m, views)
        self.assertIsNotNone(report["selected"])
        delta = fitted["node_xyz"][station] - m["node_xyz"][station]
        err = np.linalg.norm(delta - [0.0025, 0, 0.0018], axis=1) * 100
        rad = fitted["edge_radius"][station[:-1]]
        self.assertLess(err.max(), 0.15)
        self.assertLess(abs(rad - 0.052).max() * 100, 0.15)
        np.testing.assert_array_equal(m["edge_nodes"], fitted["edge_nodes"])
        _, _, _, stats, _ = build_manifold_stem_surface(fitted)
        self.assertEqual(stats["graph_components"], 4)
        self.assertEqual(stats["topology"]["euler_characteristics"], [2] * 4)
        self.assertEqual(stats["audit"]["crossing_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
