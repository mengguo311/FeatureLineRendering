"""Reproduce the 48-phase Gaussian contact audit on the botanical release assets."""

import json
import sys
import os
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from PIL import Image

import run_botanical_wind_v3_showcase as show
from brep_unified import botanical_contact as contact
from brep_unified.botanical_clamping import audit_botanical_dual_axis_cloud
from brep_unified.schema_and_io import ROOT, BRepConfig, save_brep_graph, load_brep_graph
from brep_unified.unified_clamping import spread
from run_botanical_iter3_wind_and_npr import paths, asset_path

CACHE = ROOT / ".cache/contact"
SCENES = (*show.SPECIES, "ficus", "white_flag_bush")
COMPARE = ("golden_pothos", "lucky_bamboo", "green_pepper", "cotton_rose")


def read(scene):
    if scene in show.RAW_BOTANICAL_SOURCES:
        line, cloud, bundle = show.artifact_paths(ROOT / "outputs/botanical/generalization", scene)
    else:
        line, (cloud, bundle) = asset_path(scene), paths(scene)
    return (
        show.load_gaussian_ply(cloud),
        load_brep_graph(CACHE / scene / "graph.npz"),
        show.load_anchor_bundle(bundle),
        show.load_botanical_line_assets(line),
    )


def load(path):
    return np.load(path, allow_pickle=False)


def rest_audit(directory, x, s):
    raw = load(directory / "raw.npy")
    a = np.flatnonzero(load(directory / "op.npy") >= BRepConfig().active_opacity_min)
    edges = a[cKDTree(raw[a]).query_pairs(3.5 * s.spacing, output_type="ndarray")]

    def components(n, pairs):
        g = csr_matrix((np.ones(len(pairs)), pairs.T), shape=(n, n))
        return connected_components(g, directed=False)[1]

    before = components(len(raw), edges)
    after = components(len(x), s.edges)
    shared = a[s.active[a]]
    # Count fragments of a formerly connected component among retained rows.
    pair, count = np.unique(
        np.stack([before[shared], after[shared]], axis=1), axis=0, return_counts=True
    )
    sizes = {}
    for (old, new), n in zip(pair, count):
        sizes.setdefault(old, []).append(int(n))
    fragments = [v for k in sizes.values() for v in sorted(k, reverse=True)[1:]]
    return dict(
        raw_active=len(a),
        fixed_active=int(s.active.sum()),
        largest_new_fragment=max(fragments, default=0),
        new_fragments_ge_10=sum(v >= 10 for v in fragments),
        active_components_ge_10=int((np.bincount(after[s.active]) >= 10).sum()),
    )


def masks(own, edges):
    a, b = own[edges].T
    return dict(
        stem_leaf=((a == -2) & (b >= 0)) | ((b == -2) & (a >= 0)),
        stem_stem=(a == -2) & (b == -2),
        support_moving=(a == -3) != (b == -3),
        leaf_leaf=(a >= 0) & (b >= 0) & (a != b),
        in_leaf=(a == b) & (a >= 0),
    )


def envelope(scene, version, s):
    directory = CACHE / scene
    own = load(directory / "own.npy")
    labels = masks(own, s.edges)
    groups = dict(s.groups)
    if version in ("before", "original_pairs"):
        groups.update(labels)
    peak = np.full(len(s.edges), -np.inf)
    tick = np.zeros(len(peak), int)
    for i in range(0, 144, 3):
        x = load(directory / (("" if version == "before" else "new") + f"{i}.npy"))
        delta = contact.strain(s, x)
        tick[delta > peak] = i
        np.maximum(peak, delta, out=peak)
    result = {}
    for k, mask in dict(groups, all=np.ones(len(peak), bool)).items():
        ids = np.flatnonzero(mask)
        v = peak[ids]
        if len(ids):
            row = ids[v.argmax()]
            result[k] = dict(
                pairs=len(ids),
                max=v.max(),
                p95=np.percentile(v, 95),
                p99=np.percentile(v, 99),
                over3=int((v > 3).sum()),
                worst=s.edges[row].tolist(),
                tick=int(tick[row]),
            )
        else:
            result[k] = dict(pairs=0, max=0, p95=0, p99=0, over3=0)
    return result


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=float) + "\n")


def audit(scene, version):
    directory = CACHE / scene
    assets = read(scene)
    rig = show.wind.build_botanical_wind_rig(*assets)
    s = rig.tree.surface
    if version == "before":
        rest = rest_audit(directory, rig.cloud.means, s)
        rest["spacing"] = s.spacing
        rest["attachments"] = [
            dict(
                entity=l.record["entity_id"],
                parent=l.parent_id,
                node=l.node,
                gap_sp=np.linalg.norm(np.diff(rig.tree.points[l.interface], axis=1), axis=2).min()
                / s.spacing,
            )
            for l in rig.tree.order
            if not l.grounded
        ]
        write(directory / "rest.json", rest)
    result = envelope(scene, version, s)
    write(directory / (version + ".json"), result)
    print(scene, {k: round(v["max"], 2) for k, v in result.items()})


def check_reload(directory, pose):
    path = directory / f"reload{os.getpid()}.ply"
    reloaded = show.load_gaussian_ply(show.save_gaussian_ply(path, pose.cloud))
    checks = audit_botanical_dual_axis_cloud(reloaded, pose.bundle)
    ids, normals, caps = pose.bundle.additional_constraints[-1]
    checks["posed_margin"] = int((spread(reloaded, ids, normals) > caps).sum())
    checks["general"] = int(show.audit(reloaded, pose.bundle))
    if any(checks.values()):
        raise ValueError(checks)
    path.unlink()
    return checks


def render(cloud, view, path, bg=None):
    rgb = show.raster(cloud, view, bg)[0]
    Image.fromarray(np.uint8(255 * np.clip(rgb, 0, 1) + 0.5)).save(path)


def after(scene, start=0, stride=1, *, cached=False):
    import cv2
    from brep_unified.botanical_clamping import preserve_botanical_bridges

    cv2.setNumThreads(1)
    d = CACHE / scene
    directory = show.CACHE / scene / "v3"
    directory.mkdir(exist_ok=True, parents=True)
    if cached:
        c, g, b, l = read(scene)
        source = SimpleNamespace(means=load(d / "raw.npy"), opacities=load(d / "op.npy"))
        if scene in show.SPECIES:
            with load(d / "view.npz") as data:
                view = SimpleNamespace(**{k: (v.item() if not v.ndim else v) for k, v in data.items()})
    elif scene in show.SPECIES:
        raw, c, g, b, l = show.assets(scene)
        view = raw.eval_views[0]
        source = raw.cloud
        np.savez(
            d / "view.npz",
            **{
                k: v
                for k, v in vars(view).items()
                if k
                in ("width", "height", "cx", "cy", "fx", "fy", "cam_center", "w2c", "c2w", "bg_val")
            },
        )
    else:
        c, g, b, l = read(scene)
        source = SimpleNamespace(means=load(d / "raw.npy"), opacities=load(d / "op.npy"))
    cloud = preserve_botanical_bridges(source, c)
    rig = show.wind.build_botanical_wind_rig(cloud, g, b, l)
    r = rig.tree
    if cached:
        with load(d / "final.npz") as data:
            r.seams.phases = np.arange(20) * (2 * np.pi / 20)
            r.seams.prepare(data["samples"], data["tips"])
    else:
        samples, tips = show.wind.prepare_periodic_contacts(rig)
        np.savez(d / "final.npz", samples=samples, tips=tips)
    s = r.surface
    rest = rest_audit(d, cloud.means, s)
    rest["restored_rows"] = int((cloud.opacities != c.opacities).sum())
    rest["spacing"] = s.spacing
    rest["attachments"] = [
        dict(
            entity=leaf.record["entity_id"],
            parent=leaf.parent_id,
            node=leaf.node,
            gap_sp=np.linalg.norm(np.diff(r.points[leaf.interface], axis=1), axis=2).min() / s.spacing,
        )
        for leaf in r.order
        if not leaf.grounded
    ]
    write(d / "fixed.json", rest)
    print(scene, "rest", rest["restored_rows"], rest["largest_new_fragment"], flush=True)
    child = r.child[r.primary]
    free = ~r.grounded_nodes[child]
    rad = r.radii[r.primary].mean(1)
    degree = np.array([len(adj) for adj in r.adj])
    tips = child[(degree[child] == 1) & free]
    forks = child[(degree[child] >= 3) & free]
    basal = child[(r.depth[child] == r.depth[child[free]].min()) & free]
    style = show.STYLES.get(scene)
    light = show.compute_voxel_light_field_gpu(cloud) if style else None
    video = scene in (*show.QUAD, *show.PAIR)
    rows = []
    coverage = {}
    ticks = [i for i in range(144) if i % 3 == 0 or (video and i % 2 == 0)]
    for tick in ticks[start::stride]:
        phase = tick * np.pi / 72
        row = {}
        if tick % 3 or tick % 12 == 0:
            clock = perf_counter()
            fast = show.wind.step_botanical_aeroelastic_wind(rig, phase, diagnostics=False)
            row["fast_step_ms"] = 1000 * (perf_counter() - clock)
            pose = fast
        if tick % 3 == 0:
            clock = perf_counter()
            pose = show.wind.step_botanical_aeroelastic_wind(rig, phase)
            row["step_ms"] = 1000 * (perf_counter() - clock)
            if tick % 12 == 0:
                for key, val in vars(fast.cloud).items():
                    np.testing.assert_array_equal(val, getattr(pose.cloud, key))
                for a, b in zip(fast.lines.curves, pose.lines.curves):
                    np.testing.assert_array_equal(a.points_3d, b.points_3d)
            row.update(pose.metrics)
            row["rho"] = show.spearmanr(rad[free], pose.angles[free]).statistic
            row["gust"] = rig.air.sample(rig.air.center[None], phase)[0][0]
            for key, ids in (("forks", forks), ("basal", basal), ("tips", tips)):
                row[key] = (pose.nodes - r.nodes)[ids].tolist()
            row["blades"] = [
                (rec["apex_3d"] - leaf.spine[-1]).tolist()
                for rec, leaf in zip(pose.lines.leaf_records, rig.leaves)
                if not leaf.grounded
            ]
            row["width_pct"], row["tilt_deg"] = show.cross_section(show.wind, rig, phase)
            np.save(d / f"new{tick}.npy", pose.cloud.means, allow_pickle=False)
            rows.append(row)
        coverage[tick] = check_reload(d, pose)
        row["violations"] = sum(coverage[tick].values())
        clock = perf_counter()
        if scene in show.SPECIES:
            render(pose.cloud, view, d / f"new{tick}.png")
        row["gpu_raster_ms"] = 1000 * (perf_counter() - clock)
        if video:
            if style:
                styled = show.stylize_botanical_cloud_npr(
                    pose.cloud, pose.graph, pose.bundle, pose.lines, style, light, view
                )
                render(
                    styled,
                    view,
                    directory / f"{tick:03}.png",
                    show.BOTANICAL_NPR_PRESETS[style].background,
                )
            else:
                (directory / f"{tick:03}.png").write_bytes((d / f"new{tick}.png").read_bytes())
        write(directory / f"{tick:03}.json", row)
        if tick % 12 == 0:
            print(
                scene,
                tick,
                r.seams.gain,
                row.get("min_det_j"),
                row.get("midrib_arc_length_drift_pct"),
                flush=True,
            )
    write(d / f"coverage_{start}.json", coverage)
    if stride > 1:
        return
    summarize(scene, rig, rows, coverage)


def summarize(scene, rig, rows, coverage):
    d = CACHE / scene
    s = rig.tree.surface
    write(d / "coverage.json", coverage)
    direction = np.array([np.cos(np.pi / 10), np.sin(np.pi / 10)]) @ rig.air.basis
    result = show.summarize(rows, show.beam_metrics(show.wind, rig), direction)
    result["fast_step_ms"] = np.median([row["fast_step_ms"] for row in rows if "fast_step_ms" in row])
    result["apex_rms"] = np.sqrt(np.var([r["blades"] for r in rows], axis=0).sum(axis=1).mean())
    write(d / "metrics.json", result)
    write(d / "after.json", envelope(scene, "after", s))
    print(scene, "done", result["apex_rms"], result["jerk_mean"])


def reference_energy(scene):
    old = show.reference_module("32bc3dd")
    rig = old.build_botanical_wind_rig(*read(scene))
    r = rig.tree
    rows = []
    forks = []
    child = r.child[r.primary]
    ids = child[(np.array([len(a) for a in r.adj])[child] >= 3) & ~r.grounded_nodes[child]]
    kink = 0.0
    for t in np.arange(48) * np.pi / 24:
        vec, radius, angles = old._branch_load(rig, t)
        frames = old._collar_frames(r, vec, radius)
        nodes, rot = old._collars(r, r.nodes, r.station_bind, frames, radius, True)
        forks.append(nodes[ids])
        kink = max(kink, np.rad2deg(angles.max()))
        blades = []
        for leaf in rig.leaves:
            if not leaf.grounded:
                n = leaf.node
                anchor = nodes[n] + rot[n] @ (leaf.spine[0] - r.nodes[n])
                points = old._blade(rig, leaf, t, anchor, rot[n], False, material=leaf.tracers)[0]
                k = next(
                    i
                    for i, c in enumerate(leaf.owned, 1)
                    if c.curve_id == leaf.record["midrib_curve_id"]
                )
                blades.append(points[leaf.offsets[k + 1] - len(leaf.ids) - 1])
        rows.append(blades)
    amp = np.sqrt(np.var(rows, axis=0).sum(axis=1))
    data = dict(apex_rms=np.sqrt(np.mean(amp**2)), kink_deg=kink, **show.beam_metrics(old, rig))
    jerk = []
    for p in (np.array(rows), np.array(forks)):
        if not p.size:
            continue
        p -= p.mean(0)
        amplitude = np.sqrt(np.mean(np.sum(p * p, axis=2), axis=0))
        keep = amplitude > max(1e-10, amplitude.max() * 1e-6)
        delta = np.roll(p, -2, 0) - 2 * np.roll(p, -1, 0) + 2 * np.roll(p, 1, 0) - np.roll(p, 2, 0)
        jerk.extend(
            (np.linalg.norm(delta[:, keep], axis=2) / amplitude[keep] / (2 * (np.pi / 24) ** 3)).ravel()
        )
    data["jerk_mean"] = np.mean(jerk)
    write(CACHE / scene / "baseline_apex.json", data)


def assemble(scene, stride):
    from brep_unified.botanical_clamping import preserve_botanical_bridges

    d = CACHE / scene
    c, g, b, l = read(scene)
    source = SimpleNamespace(means=load(d / "raw.npy"), opacities=load(d / "op.npy"))
    rig = show.wind.build_botanical_wind_rig(preserve_botanical_bridges(source, c), g, b, l)
    rows = [
        json.loads((show.CACHE / scene / "v3" / f"{i:03}.json").read_text()) for i in range(0, 144, 3)
    ]
    coverage = {}
    for start in range(stride):
        coverage.update(json.loads((d / f"coverage_{start}.json").read_text()))
    summarize(scene, rig, rows, coverage)


def camera(d):
    with load(d / "view.npz") as data:
        return SimpleNamespace(**{k: (v.item() if not v.ndim else v) for k, v in data.items()})


def junctions(scene):
    from copy import copy
    from dataclasses import replace
    from brep_unified.edge_roles import project
    from brep_unified.botanical_clamping import preserve_botanical_bridges

    d = CACHE / scene
    view = camera(d)
    c, g, b, l = read(scene)
    source = SimpleNamespace(means=load(d / "raw.npy"), opacities=load(d / "op.npy"))
    cloud = preserve_botanical_bridges(source, c)
    rec = json.loads((d / "before.json").read_text())["all"]
    tick = rec["tick"]
    pair = rec["worst"]
    old = show.reference_module("32bc3dd")
    first = old.build_botanical_wind_rig(c, g, b, l)
    rig = show.wind.build_botanical_wind_rig(cloud, g, b, l)
    r = rig.tree
    with load(d / "final.npz") as data:
        r.seams.phases = np.arange(20) * (2 * np.pi / 20)
        r.seams.prepare(data["samples"], data["tips"])
    phase = tick * np.pi / 72
    before = old.step_botanical_aeroelastic_wind(first, phase, diagnostics=False)
    after_pose = show.wind.step_botanical_aeroelastic_wind(rig, phase, diagnostics=False)
    check_reload(d, before)
    check_reload(d, after_pose)
    # Cut away unrelated foreground in rest space, keeping the same material IDs.
    center = c.means[pair].mean(0)
    size = project(center[None], view)[1][0] / view.fx
    delta = c.means - center
    depth = abs(delta @ view.w2c[2, :3])
    opacity = np.clip((65 * size - depth) / (20 * size), 0, 1)
    points = {}
    for name, model in [("rest", cloud), ("before", before.cloud), ("after", after_pose.cloud)]:
        uv = project(model.means[pair], view)[0]
        zoom = copy(view)
        zoom.width, zoom.height = 1280, 840
        zoom.fx *= 8
        zoom.fy *= 8
        zoom.cx, zoom.cy = (np.array([view.cx, view.cy]) - uv.mean(0)) * 8 + [640, 420]
        points[name] = dict(full=uv.tolist(), crop=project(model.means[pair], zoom)[0].tolist())
        render(replace(model, opacities=model.opacities * opacity), zoom, d / f"zoom_{name}.png")
    write(d / "points.json", points)


def details(scene, start, stride, cached=False):
    from copy import copy
    from dataclasses import replace
    from brep_unified.edge_roles import project
    from brep_unified.botanical_clamping import preserve_botanical_bridges

    d = CACHE / scene
    view = camera(d)
    c, g, b, l = read(scene)
    source = SimpleNamespace(means=load(d / "raw.npy"), opacities=load(d / "op.npy"))
    cloud = preserve_botanical_bridges(source, c)
    pair = json.loads((d / "before.json").read_text())["all"]["worst"]
    old = show.reference_module("32bc3dd")
    first = old.build_botanical_wind_rig(c, g, b, l)
    rig = show.wind.build_botanical_wind_rig(cloud, g, b, l)
    r = rig.tree
    if cached:
        with load(d / "final.npz") as data:
            r.seams.phases = np.arange(20) * (2 * np.pi / 20)
            r.seams.prepare(data["samples"], data["tips"])
    center = c.means[pair].mean(0)
    size = project(center[None], view)[1][0] / view.fx
    mask = np.clip((65 * size - abs((c.means - center) @ view.w2c[2, :3])) / (20 * size), 0, 1)
    ticks = [i for i in range(144) if i % 3 == 0 or i % 2 == 0]
    for i in ticks[start::stride]:
        for k, module, model in [("a", old, first), ("b", show.wind, rig)]:
            pose = module.step_botanical_aeroelastic_wind(model, i * np.pi / 72, diagnostics=False)
            check_reload(d, pose)
            uv = project(pose.cloud.means[pair], view)[0]
            zoom = copy(view)
            zoom.width, zoom.height = 760, 420
            zoom.fx *= 5
            zoom.fy *= 5
            zoom.cx, zoom.cy = (np.array([view.cx, view.cy]) - uv.mean(0)) * 5 + [380, 210]
            render(replace(pose.cloud, opacities=pose.cloud.opacities * mask), zoom, d / f"{k}{i}.png")


def paired(scene):
    rig = show.wind.build_botanical_wind_rig(*read(scene))
    write(CACHE / scene / "paired.json", envelope(scene, "original_pairs", rig.tree.surface))


def baseline(scene):
    d = CACHE / scene
    d.mkdir(exist_ok=True, parents=True)
    source, c, g, b, l = show.assets(scene)
    save_brep_graph(d / "graph.npz", g)
    np.save(d / "raw.npy", source.cloud.means, allow_pickle=False)
    np.save(d / "op.npy", source.cloud.opacities, allow_pickle=False)
    old = show.reference_module("32bc3dd")
    rig = old.build_botanical_wind_rig(c, g, b, l)
    r = rig.tree
    own = np.full(len(c.means), -1)
    for leaf in rig.leaves:
        own[leaf.ids] = leaf.record["entity_id"]
    own[np.r_[b.stem_anchors.ids, r.extra_stem]] = -2
    own[r.support] = -3
    np.save(d / "own.npy", own, allow_pickle=False)
    for i in range(144):
        if i % 3 and (i % 2 or scene not in COMPARE):
            continue
        pose = old.step_botanical_aeroelastic_wind(rig, i * np.pi / 72, diagnostics=False)
        if i % 3 == 0:
            np.save(d / f"{i}.npy", pose.cloud.means, allow_pickle=False)
        check_reload(d, pose)
        if scene in show.SPECIES:
            render(pose.cloud, source.eval_views[0], d / f"{i}.png")
    reference_energy(scene)
    audit(scene, "before")


def report():
    import subprocess

    path = "outputs/botanical/wind_v3/BOTANICAL_WIND_V3_REPORT.json"
    previous = json.loads(subprocess.check_output(["git", "show", "32bc3dd:" + path], cwd=ROOT))
    evidence = {}
    natural = {}
    body = [
        "# Botanical contact under wind",
        "",
        "Each cell compares 32bc3dd → coupled wind. Each pair contributes its largest increase in distance over 48 equally spaced phases. Percentiles run over those per-pair peaks. Units are median nearest-neighbor spacings among active splats. Counts cover distinct pairs with rest distance below 3.5 spacings.",
        "",
        "## Surface separation",
        "",
        "| Plant | Stem–leaf max | Stem–leaf p95 | Leaf–leaf max | Chain max | Stem–stem max | Support max | Within leaf max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        d = CACHE / scene

        def fetch(name):
            return json.loads((d / (name + ".json")).read_text())

        old, new, coverage = fetch("baseline_apex"), fetch("metrics"), fetch("coverage")
        expected = [
            i for i in range(144) if i % 3 == 0 or (scene in (*show.QUAD, *show.PAIR) and i % 2 == 0)
        ]
        assert sorted(map(int, coverage)) == expected
        after = fetch("after")
        record = dict(
            before=fetch("before"),
            after=after,
            after_on_original_pairs=fetch("paired"),
            rest_before=fetch("rest"),
            rest_after=fetch("fixed"),
            before_motion=old,
            after_motion=new,
            apex_retention_pct=100 * new["apex_rms"] / old["apex_rms"],
            reloaded_frames=len(coverage),
            reloaded_dual_axis_violations=sum(sum(v.values()) for v in coverage.values()),
            min_det_j=min(row["min_det_j"] for row in new["samples"]),
        )
        if scene in previous:
            natural[scene] = dict(v2=previous[scene]["v2"], v3=new)
            record["jerk_reduction_pct_vs_v2"] = 100 * (
                1 - new["jerk_mean"] / previous[scene]["v2"]["jerk_mean"]
            )
            old.update(
                {
                    k: previous[scene]["v3"][k]
                    for k in ("step_ms", "fast_step_ms", "tilt_deg", "width_pct", "violations")
                }
            )
        evidence[scene] = record

    def pair(key, stat="max", precision=3):
        return " → ".join(
            f"{r[v][key][stat]:.{precision}f}" if r[v][key]["pairs"] else "—"
            for v in ("before", "after")
        )

    def row(*values):
        body.append("| " + " | ".join([scene, *values]) + " |")

    for scene, r in evidence.items():
        row(
            pair("stem_leaf"),
            pair("stem_leaf", "p95", 5),
            pair("leaf_leaf"),
            pair("parent_child_interface"),
            pair("stem_stem"),
            pair("support_moving"),
            pair("in_leaf"),
        )
    body += [
        "",
        "Dashes denote empty boundaries. Each version uses its own material labels. The chain and primary columns use the inferred interfaces. The JSON also evaluates the coupled solution on the original pairs with original labels, including formerly frozen tips.",
        "",
        "| Plant | Primary max | Primary p95 | Primary >3 | All p95 | All p99 | All >3 | All max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, r in evidence.items():
        row(
            pair("stem_leaf_interface"),
            pair("stem_leaf_interface", "p95", 5),
            pair("stem_leaf_interface", "over3", 0),
            pair("all", "p95"),
            pair("all", "p99"),
            pair("all", "over3", 0),
            pair("all"),
        )
    body += [
        "",
        "The detachment gap measures how far the closest remaining pair on an original attachment lies outside the contact radius. A zero gap can coexist with finite pairwise strain. Support badges in the plate track the original boundary even after the formerly pinned tips begin moving.",
        "",
        "## Motion and reloads",
        "",
        "Apex retention compares the RMS displacement about each free apex’s loop mean, pooled across apices. Jerk uses normalized third differences of moving fork and apex trajectories. Beam angles and torque lag use the station modes. Section gauges isolate the quiet free blade before contact projection. The posed rib length and Gaussian strain probes use the final field. Median step times exclude initial preparation of the 20 periodic control samples and include concurrent worker load.",
        "",
        "| Plant | Apex RMS retained | Jerk | Lag ms | Peak station ° | Peak path ° | Width % | Tilt ° | Min det J | Fast / audited ms | Reload violations / frames |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, r in evidence.items():

        def metric(k):
            return " → ".join(f"{r[v][k]:.2f}" for v in ("before_motion", "after_motion"))

        m = r["after_motion"]
        row(
            f"{r['apex_retention_pct']:.2f}%",
            metric("jerk_mean"),
            metric("local_force_lag_ms"),
            metric("kink_deg"),
            metric("path_peak_deg"),
            f"{m['width_pct']:.2e}",
            f"{m['tilt_deg']:.2e}",
            f"{r['min_det_j']:.4f}",
            f"{m['fast_step_ms']:.0f} / {m['step_ms']:.0f}",
            f"{r['reloaded_dual_axis_violations']} / {r['reloaded_frames']}",
        )
    body += [
        "",
        'Reproduce the release with `source scripts/environment.sh` followed by `"$py" scripts/botanical_contact_release.py`. Set `FFMPEG` to a binary with libx264 if it is absent from PATH. Run with `--assemble` to rebuild the tables from existing contact samples.',
        "",
        "## Rest geometry",
        "",
        "The graph counts separations at the sampling threshold. A gap between centers need not be a visible hole in overlapping Gaussian footprints. The repair restores optical support along pruned spanning-forest paths. It leaves the source centers intact. For unconnected islands the solver records a virtual attachment across the nearest measured gap. These links do not enter the physical pair statistics.",
        "",
        "| Plant | Rows restored | Largest newly separated fragment before → after | Gaps 3.5–6 | Gaps >6 |",
        "|---|---:|---:|---:|---:|",
    ]
    for scene, r in evidence.items():
        gaps = np.array([a["gap_sp"] for a in r["rest_after"]["attachments"]])
        row(
            str(r["rest_after"]["restored_rows"]),
            f"{r['rest_before']['largest_new_fragment']} → {r['rest_after']['largest_new_fragment']}",
            str(np.sum((gaps >= 3.5) & (gaps <= 6))),
            str(np.sum(gaps > 6)),
        )
    total = dict(
        species=len(evidence),
        phase_count=48,
        reloaded_frames=sum(x["reloaded_frames"] for x in evidence.values()),
        reloaded_dual_axis_violations=sum(
            x["reloaded_dual_axis_violations"] for x in evidence.values()
        ),
        minimum_determinant=min(x["min_det_j"] for x in evidence.values()),
        **{
            v: dict(
                pairs=sum(r[v]["all"]["pairs"] for r in evidence.values()),
                over3=sum(r[v]["all"]["over3"] for r in evidence.values()),
                worst=max(r[v]["all"]["max"] for r in evidence.values()),
            )
            for v in ("before", "after")
        },
    )
    body += [
        "",
        f"Across {total['species']} plants, {total['before']['over3']:,} → {total['after']['over3']:,} pairs exceeded three spacings. The largest separation fell from {total['before']['worst']:.2f} to {total['after']['worst']:.2f}. The {total['reloaded_frames']} coupled PLY reloads had {total['reloaded_dual_axis_violations']} violations.",
        "",
    ]
    write(
        show.OUT / "BOTANICAL_STEM_LEAF_CONTINUITY_REPORT.json",
        dict(baseline="32bc3dd", summary=total, species=evidence),
    )
    (show.OUT / "BOTANICAL_STEM_LEAF_CONTINUITY_TABLES.md").write_text("\n".join(body))
    write(ROOT / path, natural)
    show.tables(natural)
    show.diagnostic(natural, evidence)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name in SCENES:
            baseline(name)
            after(name)
            paired(name)
            if name in show.SPECIES:
                junctions(name)
            if name in COMPARE:
                details(name, 0, 1, cached=True)
        show.videos()
        from botanical_contact_figures import movie, plate

        movie()
        plate()
    elif sys.argv[1:] != ["--assemble"]:
        raise SystemExit("Run without arguments for a full release or --assemble for cached reports.")
    report()
