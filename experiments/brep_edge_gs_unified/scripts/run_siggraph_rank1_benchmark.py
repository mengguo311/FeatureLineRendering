"""Run after sourcing scripts/environment.sh. Each scene can run independently."""

import argparse
import json
from hashlib import sha256
from time import perf_counter
from dataclasses import replace
import numpy as np

from brep_unified.schema_and_io import (
    ROOT,
    BRepConfig,
    save_gaussian_ply,
    load_gaussian_ply,
    save_brep_graph,
    load_brep_graph,
)
from brep_unified.botanical_line_assets import (
    load_botanical_line_assets,
    save_botanical_line_assets,
)
from brep_unified.unified_clamping import load_anchor_bundle
from brep_unified.scene_loader import load_scene_bundle, RAW_BOTANICAL_SOURCES
from generalization_figures import artifact_paths

from brep_unified import botanical_boundary_certifier as bc
from brep_unified.unified_editor import clamp_rows
from brep_unified.unified_clamping import nearest_segments


OUT = ROOT / "outputs/siggraph/rank1"
STRESS = ("ficus", "cotton_rose", "brassica", "green_pepper", "golden_pothos", "blueberry")
SCENES = (
    *STRESS,
    "bonsai",
    "flowers",
    "rubber_tree",
    *(s for s in RAW_BOTANICAL_SOURCES if s not in STRESS),
    "garden",
)
Q = 1 / 0.36


def released(scene):
    base = ROOT / "outputs/botanical"
    if scene in RAW_BOTANICAL_SOURCES or scene == "garden":
        line, ply, anchor = artifact_paths(base / "generalization", scene)
    else:
        line, _, _ = artifact_paths(base / "iter1", scene)
        _, ply, anchor = artifact_paths(base / "iter2", scene)
    return load_gaussian_ply(ply), load_anchor_bundle(anchor), load_botanical_line_assets(line)


def prepare(scene):
    from brep_unified.botanical_zeroshot import prepare_zeroshot_plant_bundle
    from brep_unified.edge_roles import disentangle_object_space_edges
    from brep_unified.entity_perceiver import perceive_brep_entities
    from brep_unified.botanical_aeroelastic_wind import (
        build_botanical_wind_rig,
        step_botanical_aeroelastic_wind,
    )
    from run_botanical_iter3_wind_and_npr import inputs

    d = OUT / scene
    d.mkdir(exist_ok=True, parents=True)
    if scene in RAW_BOTANICAL_SOURCES or scene == "garden":
        b = (
            prepare_zeroshot_plant_bundle(RAW_BOTANICAL_SOURCES[scene], scene)
            if scene in RAW_BOTANICAL_SOURCES
            else load_scene_bundle(scene, 32, 5)
        )
        cfg = BRepConfig()
        curves = disentangle_object_space_edges(b.cloud, b.v05_network, b.train_views, cfg)
        g = perceive_brep_entities(
            b.cloud, curves, b.v05_network, b.train_views, cfg, b.stem_graph, botanical=True
        )
    else:
        b, _, g, _, _ = inputs(scene)
    c, a, l = released(scene)
    save_gaussian_ply(d / "source.ply", b.cloud)
    save_brep_graph(d / "graph.npz", g)
    print(scene, len(l.leaf_records), len(c.means), flush=True)
    if scene in STRESS:
        rig = build_botanical_wind_rig(c, g, a, l)
        phases = np.arange(48) * np.pi / 24
        phase = max(phases, key=lambda p: rig.air.sample(rig.air.center[None], p)[0][0])
        pose = step_botanical_aeroelastic_wind(rig, phase, diagnostics=False)
        save_gaussian_ply(d / "wind.ply", pose.cloud)
        save_botanical_line_assets(d / "wind.npz", pose.lines)
        stem = pose.bundle.stem_anchors
        np.savez(
            d / "motion.npz",
            jac=pose.jacobian,
            phase=phase,
            clearance=stem.clearance,
            normal=stem.normal,
        )
    print(scene, "ready", flush=True)


def bend(points, origin, axes, length, degrees):
    """Axial twist plus parabolic bend. Unit determinant, apex slope tan(theta/2)."""
    x, y, z = ((points - origin) @ axes.T).T
    k = np.deg2rad(degrees) / length
    h = np.tan(np.deg2rad(degrees / 2)) / length
    c, s = np.cos(k * x), np.sin(k * x)
    v, w = c * y - s * z, s * y + c * z
    J = np.broadcast_to(np.eye(3), (len(x), 3, 3)).copy()
    J[:, 1] = np.column_stack((-k * w, c, -s))
    J[:, 2] = np.column_stack((k * v + h * x, s, c))
    return origin + np.column_stack((x, v, w + 0.5 * h * x * x)) @ axes, axes.T @ J @ axes


def direction_only(c, atlas):
    for ch in atlas:
        ids = ch.ids
        p = ch.material
        k, t, d = nearest_segments(ch.uv, p, np.roll(p, -1, axis=0))
        delta = ch.uv - p[k] - t[:, None] * (p[(k + 1) % len(p)] - p[k])
        n = bc._mv(bc._T(ch.pullback), delta)
        norm = np.linalg.norm(n, axis=1)
        ok = (d > 1e-12) & (norm > 0)
        clamp_rows(c, ids[ok], n[ok] / norm[ok, None], d[ok] ** 2 / (Q * norm[ok]))


def real_inputs(scene, pose):
    d = OUT / scene
    g = load_brep_graph(d / "graph.npz")
    base, b, l = released(scene)
    original = load_gaussian_ply(d / "source.ply")
    raw = bc.subset(original, slice(None))
    c = bc.subset(base, slice(None))
    J = np.broadcast_to(np.eye(3), (len(c.means), 3, 3)).copy()
    lines = replace(l, curves=list(l.curves))
    nr = len(raw.means)
    jr = J[:nr].copy()
    if pose == "wind":
        c = load_gaussian_ply(d / "wind.ply")
        lines = load_botanical_line_assets(d / "wind.npz")
        with np.load(d / "motion.npz", allow_pickle=False) as z:
            J = z["jac"]
            jr = J[:nr]
            b.stem_anchors.clearance = z["clearance"]
            b.stem_anchors.normal = z["normal"]
        raw.means[:] = c.means[:nr] + bc._mv(J[:nr], raw.means - base.means[:nr])
        bc._store(raw, np.arange(nr), J[:nr] @ bc._factor(raw, np.arange(nr)))
    elif pose != "rest":
        for r in l.leaf_records:
            eid, k = r["entity_id"], r["margin_curve_id"]
            curve = l.curves[k]
            p = curve.points_3d.astype(float)
            axes = np.linalg.qr(g.entities[eid].local_axes.astype(float).T)[0].T
            h = p @ axes[0]
            args = p[h.argmin()], axes, np.ptp(h), int(pose)
            lines.curves[k] = replace(curve, points_3d=bend(p, *args)[0])
            ids = b.anchors.indices[b.anchors.entity_id == eid]
            for obj, idx in ((c, ids), (raw, ids[ids < nr])):
                if len(idx):
                    obj.means[idx], j = bend(obj.means[idx], *args)
                    bc._store(obj, idx, j @ bc._factor(obj, idx))
                    if obj is c:
                        J[idx] = j
                    else:
                        jr[idx] = j
    atlas = bc.blade_charts(c, g, b, lines, rest=(base, l), jacobian=J)
    if pose not in ("wind", "rest"):
        direction_only(c, atlas)
    # Re-evaluate the raw rows in their own registered material coordinates.
    first = bc.blade_charts(raw, g, b, lines, rest=(original, l), jacobian=jr)
    for ch, reference in zip(first, atlas):
        ch.thickness = reference.thickness
    return raw, first, c, atlas, b.stem_anchors


def retention(c, charts, base, parents):
    metrics = []
    for ch in charts:
        i = np.flatnonzero(c.opacities[ch.ids] >= bc.ACTIVE)
        ids = ch.ids[i]
        if not len(ids):
            continue
        P = ch.pullback[i]
        g = P @ bc._factor(c, ids)
        ref = P @ bc._factor(base, parents[ids])
        area = bc._area(g) / bc._area(ref)
        major = (
            np.linalg.svd(g, compute_uv=False)[:, 0] / np.linalg.svd(ref, compute_uv=False)[:, 0]
        )
        metrics.append(np.column_stack((area, major)))
    area, major = np.concatenate(metrics).mean(0) * 100
    return dict(area_pct=area, major_pct=major)


def run_variants(scene, pose, inputs):
    raw, first, c, atlas, stem = inputs
    directory = OUT / scene / pose
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for v in range(5):
        start = perf_counter()
        if v in (0, 2):
            cloud, charts = (raw, first) if v == 0 else (c, atlas)
            if v == 2 and scene in ANALYTIC:
                cloud = bc.subset(c, slice(None))
                direction_only(cloud, charts)
            parents = np.arange(len(cloud.means))
        else:
            cloud, charts, parents = bc.repair_blades(c, atlas, isotropic=v == 1, split=v == 4)
        repair = perf_counter() - start
        path = directory / f"V{v}.ply"
        loaded, stats, corrected, audit_time = bc.reload_certificate(
            path, cloud, charts, stem, repair=v not in (0, 2)
        )
        if v == 4:
            np.savez(directory / "parents.npz", parents=parents)
        ref = raw if v == 0 else c
        result[f"V{v}"] = dict(
            stats,
            **retention(loaded, charts, ref, parents),
            primitives=len(loaded.means),
            delta_pct=100 * (len(loaded.means) / len(raw.means) - 1),
            split_rows=len(loaded.means) - len(ref.means),
            repair_ms=1000 * repair,
            audit_ms=1000 * audit_time,
            quantization_corrections=corrected,
            ms=1000 * (audit_time + repair),
        )
        print(scene, pose, v, len(loaded.means), round(audit_time + repair, 2), flush=True)
    (directory / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def poses(scene):
    return ("rest", "wind", "60", "90") if scene in STRESS else ("rest",)


def photograph():
    from PIL import Image
    from brep_unified.scene_loader import (
        synthetic_cameras,
        CalibratedView,
        render_gaussian_cloud_gpu,
    )
    from run_unified_iter2_fusion import quality

    test = synthetic_cameras("ficus", "test")
    models = {f"V{v}": load_gaussian_ply(OUT / "ficus/rest" / f"V{v}.ply") for v in range(5)}
    observations = {key: [] for key in models}
    for name, m in test.items():
        rgba = np.asarray(Image.open(m["image"]).convert("RGBA"), dtype="f") / 255
        mask = rgba[:, :, 3]
        target = rgba[:, :, :3] * mask[:, :, None] + 1 - mask[:, :, None]
        pose = np.linalg.inv(m["extrinsic"])
        view = CalibratedView(
            name,
            "test",
            800,
            800,
            m["fx"],
            m["fy"],
            m["cx"],
            m["cy"],
            m["extrinsic"],
            pose,
            pose[:3, 3],
            target,
            mask,
            None,
            None,
            None,
        )
        for key, cloud in models.items():
            rgb, a = render_gaussian_cloud_gpu(cloud, view)
            observations[key].append(
                dict(
                    view=name,
                    **quality(rgb, target),
                    bleed=float(np.sum(a * (1 - mask), dtype=float)),
                    coverage_pct=100 * np.sum(a * mask, dtype=float) / mask.sum(dtype=float),
                )
            )
    summary = {
        k: {field: np.mean([r[field] for r in rows]) for field in rows[0] if field != "view"}
        for k, rows in observations.items()
    }
    print(summary)
    (OUT / "heldout.json").write_text(
        json.dumps(dict(summary=summary, views=observations), indent=2)
    )


ANALYTIC = {
    "serrated": ["rest"],
    "lobed": ["rest"],
    "needle": ["rest"],
    "blade": ["rest", "affine", "60", "90"],
}


def analytic(scene, pose):
    """Piecewise linear ground truth specified independently of sampling."""
    import shapely
    from brep_unified.schema_and_io import GaussianCloud

    if scene == "lobed":
        upper = np.array(
            [[0, 0], [0.26, 0.29], [0.44, 0.31], [0.49, 0.045], [0.65, 0.29], [0.81, 0.22], [1, 0]]
        )
    elif scene == "needle":
        upper = np.array([[0, 0], [0.15, 0.10], [0.43, 0.11], [1, 0]])
    else:
        t = np.linspace(0, 1, 49 if scene == "serrated" else 97)
        width = 0.26 * 4 * t * (1 - t)
        if scene == "serrated":
            width[1::2] *= 0.78
        upper = np.column_stack((t, width))
    poly = np.vstack((upper, upper[-2:0:-1] * [1, -1]))
    rng = np.random.default_rng(180)
    x = np.mgrid[0.005:1:0.015, -0.32:0.32:0.015].reshape(2, -1).T
    x += rng.normal(0, 0.0025, x.shape)
    x = x[shapely.contains_xy(shapely.Polygon(poly), *x.T)]
    n = len(x)
    xyz = np.column_stack((x, np.zeros(n)))
    scales = rng.uniform([0.017, 0.006, 0.001], [0.034, 0.012, 0.0025], (n, 3))
    ang = rng.normal(0, 0.48, n)
    rot = bc.Rotation.from_rotvec(ang[:, None] * np.array([0, 0, 1])).as_matrix()
    rim = np.column_stack((poly, np.zeros(len(poly))))
    J = np.broadcast_to(np.eye(3), (n, 3, 3))
    if pose == "affine":
        A = np.array([[1.15, 0.35, 0.12], [0.12, 0.82, 0.1], [0.08, 0.15, 1]])
        xyz, rim, J = xyz @ A.T, rim @ A.T, np.broadcast_to(A, J.shape)
    elif pose != "rest":
        args = np.zeros(3), np.eye(3), 1, int(pose)
        xyz, J = bend(xyz, *args)
        rim = bend(rim, *args)[0]
    c = GaussianCloud(
        xyz.astype("f"),
        np.empty((n, 3), "f"),
        np.empty((n, 4), "f"),
        np.empty((n, 6), "f"),
        np.empty((n, 3), "f"),
        rng.uniform(0.65, 0.96, n).astype("f"),
        np.empty((n, 3), "f"),
        np.zeros((n, 16, 3), "f"),
    )
    bc._store(c, np.arange(n), J @ (rot * scales[:, None, :]))
    P = np.linalg.inv(J)[:, :2]
    atlas = [bc.BladeChart(np.arange(n), xyz, x, P, rim, poly, 0.003, np.linalg.inv(J)[:, 2])]
    return c, atlas, c, atlas, None


def analytic_suite():
    for scene, poses_ in ANALYTIC.items():
        for pose in poses_:
            run_variants(scene, pose, analytic(scene, pose))


def camera(points, axes, size, zoom=1, center=None):
    from brep_unified.scene_loader import CalibratedView

    basis = axes.copy()
    basis[2] = np.cross(*basis[:2])
    origin = points.mean(0)
    span = np.ptp((points - origin) @ basis[:2].T, axis=0).max()
    eye = origin - basis[2] * 8 * span
    w = np.eye(4)
    w[:3, :3] = basis
    w[:3, 3] = -basis @ eye
    f = size * 5.6 * zoom
    pp = np.full(2, (size - 1) / 2)
    if center is not None:
        u = basis @ (center - eye)
        pp -= f * u[:2] / u[2]
    return CalibratedView(
        "test_probe",
        "test",
        size,
        size,
        f,
        f,
        *pp,
        w,
        np.linalg.inv(w),
        eye,
        None,
        None,
        None,
        None,
        None,
    )


def screen(points, view):
    y = (points - view.cam_center) @ view.w2c[:3, :3].T
    return y[:, :2] * view.fx / y[:, 2:] + [view.cx, view.cy]


def silhouette(p, size, aa=4):
    """Even-odd scan conversion at aa x aa subpixel centers, no vertex rounding."""
    p = (p + 0.5) * aa
    a, b = p, np.roll(p, -1, axis=0)
    m = np.zeros((size * aa, size * aa), np.uint8)
    for row in range(len(m)):
        h = row + 0.5
        hit = (a[:, 1] > h) != (b[:, 1] > h)
        v = a[hit]
        d = b[hit] - v
        crossings = np.sort(v[:, 0] + (h - v[:, 1]) * d[:, 0] / d[:, 1])
        for i, j in np.ceil(crossings - 0.5).astype(int).clip(0, len(m)).reshape(-1, 2):
            m[row, i:j] = 1
    return m.reshape(size, aa, size, aa).mean((1, 3), dtype=np.float32)


def append_children(ch, parents, n):
    appended = np.flatnonzero(np.isin(parents[n:], ch.ids)) + n
    ref = np.r_[np.arange(len(ch.ids)), np.searchsorted(ch.ids, parents[appended])]
    return replace(
        ch,
        ids=np.r_[ch.ids, appended],
        xyz=ch.xyz[ref],
        uv=ch.uv[ref],
        pullback=ch.pullback[ref],
        sheet_normal=ch.sheet_normal[ref],
    )


def render_metrics(scene, pose, inputs):
    from PIL import Image
    from brep_unified.scene_loader import render_gaussian_cloud_gpu

    raw, first, c, atlas, _ = inputs
    folder = OUT / scene / pose
    stats = json.loads((folder / "audit.json").read_text())
    synthetic = scene in ANALYTIC
    k = max(range(len(atlas)), key=lambda j: len(atlas[j].ids))
    ch = atlas[k]
    # Consistent framing across variants. The camera does not enter certification.
    basis = np.linalg.svd(ch.rim - ch.rim.mean(0), full_matrices=False)[2]
    if synthetic:
        basis = (
            bc.Rotation.from_rotvec([-0.55, 0, 0]).as_matrix()
            if pose in ("60", "90")
            else np.eye(3)
        )
    size = 2048 if synthetic else 1024
    view = camera(ch.rim, basis, size)
    mask = silhouette(screen(ch.rim, view), size)
    if synthetic:
        Image.fromarray(np.rint(mask * 255).astype("uint8")).save(folder / "truth.png")
    with np.load(folder / "parents.npz", allow_pickle=False) as z:
        split = append_children(ch, z["parents"], len(c.means))
    for v, key in enumerate(stats):
        cloud = load_gaussian_ply(folder / f"{key}.ply")
        binding = first[k] if v == 0 else split if v == 4 else ch
        leaf = bc.subset(cloud, binding.ids)
        _, a = render_gaussian_cloud_gpu(leaf, view)
        if synthetic:
            Image.fromarray(np.rint(a.clip(0, 1) * 255).astype("uint8")).save(folder / f"{key}.png")
        interior = np.sum(a * mask, dtype=float)
        if not v:
            reference = interior
        stats[key].update(
            bleed=np.sum(a * (1 - mask), dtype=float),
            coverage_pct=100 * interior / mask.sum(dtype=float),
            retention_pct=100 * interior / reference,
            leaf_index=k,
            interior_alpha=interior,
        )
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    print(scene, pose, "rendered", flush=True)


def transport_study(scene):
    """Start with already certified rest kernels and isolate pose-induced violations."""
    d = OUT / scene
    g = load_brep_graph(d / "graph.npz")
    base, b, l = released(scene)
    rest = load_gaussian_ply(d / "rest/V3.ply")
    c = bc.subset(rest, slice(None))
    lines = replace(l, curves=list(l.curves))
    J = np.broadcast_to(np.eye(3), (len(c.means), 3, 3)).copy()
    for r in l.leaf_records:
        eid, k = r["entity_id"], r["margin_curve_id"]
        curve = l.curves[k]
        p = curve.points_3d.astype(float)
        axes = np.linalg.qr(g.entities[eid].local_axes.astype(float).T)[0].T
        h = p @ axes[0]
        args = p[h.argmin()], axes, np.ptp(h), 90
        lines.curves[k] = replace(curve, points_3d=bend(p, *args)[0])
        ids = b.anchors.indices[b.anchors.entity_id == eid]
        c.means[ids], J[ids] = bend(rest.means[ids], *args)
        bc._store(c, ids, J[ids] @ bc._factor(rest, ids))
    atlas = bc.blade_charts(c, g, b, lines, rest=(base, l), jacobian=J)
    before, ids, _ = bc.audit_boundaries(c, atlas, b.stem_anchors, return_failures=True)
    fixed, _, _ = bc.repair_blades(c, atlas)
    changed = np.flatnonzero(
        np.any(fixed.scales != c.scales, axis=1)
        | np.any(fixed.quats_wxyz != c.quats_wxyz, axis=1)
        | (fixed.opacities != c.opacities)
    )
    unexpected = len(np.setdiff1d(changed, ids))
    if unexpected:
        raise AssertionError((scene, unexpected))
    _, after, count, _ = bc.reload_certificate(
        d / "90/recertified.ply", fixed, atlas, b.stem_anchors
    )
    record = dict(
        before=before,
        after=after,
        violating_rows=len(ids),
        changed=len(changed),
        safe_rows_changed=unexpected,
        reload_corrections=count,
    )
    (d / "transport.json").write_text(json.dumps(record, indent=2))
    print(scene, len(ids), len(changed), unexpected, count)


def affine_probe():
    rng = np.random.default_rng(529)
    errors = {}
    for d in (2, 3):
        A = np.linalg.qr(rng.normal(size=(d, d)))[0] @ (
            np.diag(np.linspace(0.55, 1.6, d)) + np.triu(rng.normal(size=(d, d)), 1)
        )
        x = rng.normal(size=(512, d))
        f = rng.normal(size=(len(x), d, d))
        s = f @ bc._T(f) + 0.1 * np.eye(d)
        errors[str(d)] = bc.verify_affine_boundary_invariance(
            x, s, rng.normal(size=(53, d)), np.c_[A, rng.normal(size=d)], Q
        )
    if max(errors.values()) >= 1e-12:
        raise ArithmeticError(errors)
    return errors


def summary(cases):
    result = {}
    for v in ("V0", "V1", "V2", "V3", "V4"):
        rows = [case[v] for case in cases]
        totals = {}
        for level in (Q, 2.0, 1.5):
            hit = [r["all_active"]["punctures"][str(level)] for r in rows]
            n = sum(r["total"] for r in hit)
            totals[str(level)] = bc._rate(n, n, sum(r["violations"] for r in hit))
        result[v] = dict(
            punctures=totals,
            **{
                field: np.mean([r[field] for r in rows])
                for field in (
                    "bleed",
                    "coverage_pct",
                    "retention_pct",
                    "major_pct",
                    "area_pct",
                    "delta_pct",
                    "ms",
                )
            },
        )
    return result


def tables(report):
    lines = [
        "# Bound to Bloom",
        "",
        "\n\n".join(report["protocol"]),
        "",
        "Affine maximum absolute errors were "
        + ", ".join(f"{key}D {val:.3g}" for key, val in report["affine_max_abs"].items())
        + ".",
        "",
        "## Blender test split · 200 ficus views",
        "",
        "| Method | PSNR (dB) | SSIM | Exterior alpha | Interior (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, r in report["heldout"]["summary"].items():
        lines.append(
            f"| {key} | {r['psnr']:.6f} | {r['ssim']:.8f} | {r['bleed']:.3f} | {r['coverage_pct']:.3f} |"
        )
    scores = report["heldout"]["summary"]
    lines += ["", "V4 differences on the independent test split", ""]
    for key in ("V1", "V2", "V3"):
        lines.append(
            f"- Against {key}, {scores['V4']['psnr']-scores[key]['psnr']:+.4f} dB and {scores['V4']['ssim']-scores[key]['ssim']:+.7f} SSIM"
        )
    lines += [
        "",
        "Geometric certification leaves Gaussian tails and raster filter spill.",
        "",
        "## V0–V4 summary",
        "",
        "| Group | Method | Active | q (%) | 2σ (%) | 1.5σ (%) | Out | In (%) | Retained (%) | Area (%) | Major (%) | ΔN (%) | ms |",
        "|---|---|" + "---:|" * 11,
    ]
    for group, results in report["summaries"].items():
        for key, r in results.items():
            h = r["punctures"]
            rates = " | ".join(f"{h[str(t)]['violation_pct']:.4f}" for t in (Q, 2.0, 1.5))
            lines.append(
                f"| {group} | {key} | {h[str(Q)]['total']} | {rates} | {r['bleed']:.3f} | {r['coverage_pct']:.3f} | {r['retention_pct']:.3f} | {r['area_pct']:.3f} | {r['major_pct']:.3f} | {r['delta_pct']:.3f} | {r['ms']:.1f} |"
            )
    lines.append("")
    lines += [
        "## Transporting certified V3 through 90° twist and 45° bend",
        "",
        "| Plant | Before repair, any failure | Changed | Safe rows changed | Reload corrections | Final margin failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scene, r in report["transport"].items():
        lines.append(
            f"| {scene} | {r['violating_rows']} | {r['changed']} | {r['safe_rows_changed']} | {r['reload_corrections']} | {r['after']['all_active']['punctures'][str(Q)]['violations']} |"
        )
    lines.append("")
    for label, cases in report["groups"].items():
        lines += [
            f"## {label}",
            "",
            "| Case | Method | Active | q (%) | 2σ (%) | 1.5σ (%) | Out | In (%) | Retained (%) | Area (%) | Major (%) | N | ΔN (%) | Split | ms |",
            "|---|---|" + "---:|" * 13,
        ]
        for case in cases:
            for key, r in report["cases"][case].items():
                h = r["all_active"]["punctures"]
                rates = " | ".join(f"{h[str(t)]['violation_pct']:.4f}" for t in (Q, 2.0, 1.5))
                lines.append(
                    f"| {case} | {key} | {h[str(Q)]['total']} | {rates} | {r['bleed']:.3f} | {r['coverage_pct']:.3f} | {r['retention_pct']:.3f} | {r['area_pct']:.3f} | {r['major_pct']:.3f} | {r['primitives']} | {r['delta_pct']:.3f} | {r['split_rows']} | {r['ms']:.1f} |"
                )
        lines.append("")
    lines += [
        "## Coverage and reload audit",
        "",
        "Leaf failures count every active owner, including vein rows. Each family lists failures / covered. Stem coverage uses all active stem owners as its denominator.",
        "",
        "| Case | Method | Valid charts % | Outside | 2D | 3D | Sheet | Stem | Stem % | Nonpositive | Reload corrections |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, variants in report["cases"].items():
        for key, r in variants.items():
            a = r["all_active"]

            def ratio(c):
                return f"{c['violations']}/{c['covered']}"

            stem = r.get("stem_tube_positive_clearance")
            st = (
                f"{ratio(stem)} | {stem['coverage_pct']:.2f} | {r['stem_nonpositive_clearance_count']}"
                if stem
                else "— | — | —"
            )
            lines.append(
                f"| {case} | {key} | {r['valid_chart_coverage_pct']:.2f} | {r['exterior_centers']} | {ratio(a['whole_margin_2d'])} | {ratio(a['whole_margin_3d'])} | {ratio(a['sheet_thinness'])} | {st} | {r['quantization_corrections']} |"
            )
    return "\n".join(lines) + "\n"


def check_coverage(cases):
    """Recount the eligible population from ownership and SH3 logits, independently of chart creation."""
    from plyfile import PlyData
    from scipy.special import expit

    for scene in (*SCENES, *ANALYTIC):
        if scene in SCENES:
            _, bundle, lines = released(scene)
            a = bundle.anchors
            leaf = np.isin(a.entity_id, [r["entity_id"] for r in lines.leaf_records])
            owner = a.indices[leaf]
            off_band = a.indices[leaf & ~a.curve_anchored_mask]
        for pose in ANALYTIC.get(scene, poses(scene)):
            name = f"{scene}/{pose}"
            for key, r in cases[name].items():
                data = PlyData.read(OUT / name / f"{key}.ply")["vertex"].data
                if len(data) != r["primitives"] or "f_rest_44" not in data.dtype.names:
                    raise ValueError("Missing SH3 rows")
                active = expit(data["opacity"]) >= bc.ACTIVE
                if scene in ANALYTIC:
                    total = active.sum()
                else:
                    original = len(active) - r["split_rows"]
                    total = active[owner[owner < original]].sum() + active[original:].sum()
                    r["active_outside_curve_band"] = int(
                        active[off_band[off_band < original]].sum()
                    )
                r["eligible_leaf_rows"] = int(total)
                for family in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
                    if total != r["all_active"][family]["covered"]:
                        raise ValueError((name, key, family, "incomplete coverage", total))


def assemble():
    from rank1_figures import hero, pareto

    groups = {
        "Analytic blades": [f"{s}/{p}" for s in ANALYTIC for p in ANALYTIC[s]],
        "Real plants at rest": [f"{s}/rest" for s in SCENES],
        **{
            label: [f"{s}/{p}" for s in STRESS]
            for label, p in (
                ("Peak wind", "wind"),
                ("60° twist + 30° bend", "60"),
                ("90° twist + 45° bend", "90"),
            )
        },
    }
    cases = {
        name: json.loads((OUT / name / "metrics.json").read_text())
        for group in groups.values()
        for name in group
    }
    check_coverage(cases)
    for name, variants in cases.items():
        for key, r in variants.items():
            path = OUT / name / f"{key}.ply"
            with path.open("rb") as f:
                digest = sha256()
                for block in iter(lambda: f.read(2**20), b""):
                    digest.update(block)
            r["ply_sha256"] = digest.hexdigest()
            if key in ("V1", "V3", "V4"):
                reference = variants["V0" if name.split("/")[0] in ANALYTIC else "V2"]
                r["deactivated"] = (
                    reference["all_active"]["whole_margin_2d"]["total"]
                    + r["split_rows"]
                    - r["all_active"]["whole_margin_2d"]["total"]
                )
        for key in ("V1", "V3", "V4"):
            r = variants[key]
            if (
                r["valid_chart_coverage_pct"] != 100
                or r["exterior_centers"]
                or any(
                    r["all_active"][family]["violations"]
                    for family in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness")
                )
            ):
                raise ValueError((name, key))
        if (
            variants["V4"]["split_rows"]
            > 0.15 * variants["V3"]["all_active"]["whole_margin_2d"]["total"]
        ):
            raise ValueError("Split budget exceeded")
    summaries = {k: summary([cases[n] for n in names]) for k, names in groups.items()}
    hero()
    pareto(
        {
            "A    Analytic blades   /   7 cases": [cases[n] for n in groups["Analytic blades"]],
            "B    Six real plants   /   24 poses": [
                cases[f"{s}/{p}"] for s in STRESS for p in poses(s)
            ],
        }
    )
    protocol = [
        "V0 uses raw SH3. Real V2 uses the released 5e89243 cloud, with the wind rig or a transported nearest-edge clamp in pose. Real V1, V3 and V4 start from that V2 cloud. Analytic methods start from the same raw sample. V1 shrinks isotropically, V3 uses accumulated LogDet cuts, and V4 proposes two children for large losses.",
        "The target q is 1/0.36. A puncture means either material 2D or embedded 3D clearance falls below the level. All active leaf owners (opacity ≥ 0.03) enter each audit. Independent counts use the ownership sidecar, appended child IDs and reloaded opacity logits. The JSON includes active original rows outside the curve band. Repair attenuates outside and numerical rim centers to 1e−12. Sheet caps extend the v07 thickness rule to all owners. Stem rows are audited separately at κ = 0.42. Nonpositive clearance is unresolved.",
        "A registered atlas transports the rest polygon with inverse local Jacobians. The spatial query uses actual posed segments. The stress map combines axial twist with a parabolic bend. Peak wind maximizes the center gust over 48 phases. Raw wind uses the first-order map about V2. Child coordinates use the parent differential.",
        "A tangent cut is sufficient for separating a contacted segment. The convex subproblem uses dual coordinate ascent with up to 256 sweeps. Global optimality over all concave feasible ellipsoids is not implied. A conservative uniform contraction handles extreme conditioning or residual failures after eight passes. All audits follow stock float32 SH3 PLY reload, including any retries.",
        "Out sums alpha outside the mask. In averages alpha inside. Retained divides interior alpha by V0. Masks use even–odd scan conversion at 4 × 4 subpixel centers. Analytic masks come from the specified polygonal blades at 2048². Real masks are 1024² projected margin proxies for the largest leaf by owner count in each scene. They are not independent ground truth. Only ficus uses independent Blender images, white compositing and original test cameras.",
        "Area and major-axis retention average projected area and major standard deviation per surviving row relative to its input parent. ΔN compares total PLY count with V0. The 15% split budget uses active interior leaf rows before splitting. Times sum CPU repair and final audit milliseconds, excluding disk I/O, chart setup, prior fitting and rendering. Parallel workers shared the host. Aggregate rates pool rows. Other aggregates average cases.",
        'Rerun from the repository root with `source scripts/environment.sh && "$py" scripts/run_siggraph_rank1_benchmark.py`. Use `--assemble` to rebuild the report from local per-case outputs.',
    ]
    report = dict(
        protocol=protocol,
        q=Q,
        affine_max_abs=affine_probe(),
        groups=groups,
        summaries=summaries,
        transport={s: json.loads((OUT / s / "transport.json").read_text()) for s in STRESS},
        cases=cases,
        heldout=json.loads((OUT / "heldout.json").read_text()),
        crops={s: json.loads((OUT / s / "crops.json").read_text()) for s in STRESS[:3]},
    )
    from brep_unified.scene_loader import synthetic_cameras

    train = synthetic_cameras("ficus", "train")
    test = synthetic_cameras("ficus", "test")
    fit = released("ficus")[2].stats["refinement"]["train_views"]
    separation = min(
        np.linalg.norm(a["extrinsic"] - b["extrinsic"])
        for a in train.values()
        for b in test.values()
    )
    if (
        set(fit) - set(train)
        or separation < 1e-6
        or any(
            sorted(v["view"] for v in rows) != sorted(test)
            for rows in report["heldout"]["views"].values()
        )
    ):
        raise ValueError("Invalid held-out partition")
    report["heldout"].update(train_views=fit, minimum_extrinsic_distance=separation)
    (OUT / "SIGGRAPH_RANK1_REPORT.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    (OUT / "SIGGRAPH_RANK1_TABLES.md").write_text(tables(report))
    print(tables(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--scene", choices=SCENES)
    args = parser.parse_args()
    if not args.assemble:
        from rank1_figures import specimen

        for scene in [args.scene] if args.scene else SCENES:
            prepare(scene)
            for pose in poses(scene):
                inputs = real_inputs(scene, pose)
                run_variants(scene, pose, inputs)
                render_metrics(scene, pose, inputs)
            if scene in STRESS:
                transport_study(scene)
            if scene in STRESS[:3]:
                specimen(scene)
            if scene == "ficus":
                photograph()
        if args.scene:
            return
        analytic_suite()
        for scene in ANALYTIC:
            for pose in ANALYTIC[scene]:
                render_metrics(scene, pose, analytic(scene, pose))
    assemble()


if __name__ == "__main__":
    main()
