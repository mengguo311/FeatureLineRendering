"""Reproduce Veins in the Wind from released assets and Rank 1 rest graphs.

Source scripts/environment.sh and set FFMPEG to a libx264-enabled executable
if neither ffmpeg nor imageio-ffmpeg is installed. Run with no arguments for
the complete experiment, or run analytic, plants and assemble in sequence.
Plant jobs accept --scene and --mode and write separate result files.
"""

import argparse
import json
from time import perf_counter
from dataclasses import replace
import numpy as np
from run_siggraph_rank1_benchmark import released, OUT as REST, load_brep_graph, bc
from brep_unified import botanical_aeroelastic_wind as wind
from brep_unified import botanical_vein_mechanics as vein
from brep_unified import botanical_contact as contact
from brep_unified.unified_clamping import unit, dot

OUT = REST.parent / "rank2"
SCENES = "cotton_rose rubber_tree brassica golden_pothos green_pepper lucky_bamboo ficus white_flag_bush".split()
MODES = ["M0", "M1", "M2", "M3"]
PHASES = np.arange(48) * np.pi / 24


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda v: v.tolist()))


def assets(scene):
    c, b, l = released(scene)
    return c, load_brep_graph(REST / scene / "graph.npz"), b, l


def gauges(r):
    probe = []
    labels = []
    for leaf in r.order:
        if leaf.grounded:
            continue
        d = np.diff(leaf.spine, axis=0)
        center = leaf.spine[:-1] + 0.5 * d
        side = unit(np.cross(leaf.normal, unit(d)))
        normal = unit(np.cross(unit(d), side))
        x = center + 0.25 * leaf.width * np.stack([-side, side, normal])
        labels.extend([leaf.record["entity_id"]] * len(d))
        probe.append(x)
        # Quiet material gauges at a fixed common axial station (v3 protocol).
        m = wind._material(np.tile(center, (3, 1)).astype(float), leaf.spine, [], leaf.width)
        m.x = x.reshape(-1, 3)
        leaf.gauge = m
    x = np.concatenate(probe, axis=1).reshape(-1, 3)
    if r.seams:
        return x, r.seams.probe(x, np.tile(labels, 3))


def pose_gauge(rig, frame, phase, leaf):
    posed, parent = frame.probes[leaf.record["entity_id"]]
    return vein.pose_blade(rig, posed, phase, parent, False, posed.gauge)[0]


def summarize(x, weights=None):
    x = np.ravel(x)
    if not len(x):
        return dict(p95=0, p99=0, max=0)
    if weights is None:
        a, b = np.percentile(x, [95, 99])
    else:
        idx = np.argsort(x)
        t = np.cumsum(np.broadcast_to(weights, (48, len(weights))).ravel()[idx])
        a, b = x[idx[np.searchsorted(t, t[-1] * np.array([0.95, 0.99]))]]
    return dict(p95=a, p99=b, max=x.max())


def audit_parenthood(r, parts):
    expected = np.zeros_like(r.mass)
    first = np.zeros_like(r.first)
    mismatch = 0
    lookup = {l.record["entity_id"]: l for l in parts}
    for l in parts:
        root = l
        while root.parent_kind == "leaf":
            root = lookup[root.parent_id]
        k = root.contact_node
        mismatch += int(k != l.mass_node)
        mass = l.width * norm(np.diff(l.spine, axis=0)).sum()
        expected[k] += mass
        first[k] += mass * l.spine.mean(0)
    np.testing.assert_allclose(expected, r.leaf_mass, rtol=1e-5)
    np.testing.assert_allclose(first, r.leaf_first, rtol=1e-5, atol=1e-8)
    return dict(mismatches=mismatch, moving=len(parts))


def study(scene, mode):
    directory = OUT / scene
    directory.mkdir(parents=True, exist_ok=True)
    args = assets(scene)
    t = perf_counter()
    rig = wind.build_botanical_wind_rig(*args, mechanics=mode)
    r = rig.tree
    wind.prepare_periodic_contacts(rig)
    cold = perf_counter() - t
    print(scene, mode, "cold", cold, flush=True)
    parts = [l for l in r.order if not l.grounded]
    s = r.surface
    result = dict(cold_s=cold, **audit_parenthood(r, parts))
    probe = gauges(r)
    rest = np.concatenate([norm(np.diff(l.spine.astype(float), axis=0)) for l in parts])
    width = np.repeat([l.width for l in parts], [len(l.spine) - 1 for l in parts])
    strain = []
    widths = []
    tilts = []
    tips = []
    timings = []
    det = []
    tears = {k: [] for k in ["permanent", "continuation", "weld", "stem_leaf_interface"]}
    all_stats = []
    for phase in PHASES:
        t = perf_counter()
        f = wind._step(rig, phase, False, False, mechanics_only=True)
        timings.append(1000 * (perf_counter() - t))
        det.append(np.linalg.det(f.jacobian).min())
        ribs = [f.paths[l.record["midrib_curve_id"]] for l in parts]
        tips.append([a[-1] for a in ribs])
        d = np.concatenate([np.diff(a, axis=0) for a in ribs])
        strain.append(abs(norm(d) / rest - 1) * 100)
        if r.seams:
            x, p = probe
            a, b, c = np.split(x + p @ f.control, 3)
        else:
            a, b, c = np.concatenate(
                [pose_gauge(rig, f, phase, l).reshape(3, -1, 3) for l in parts], axis=1
            )
        widths.append(abs(norm(b - a) / (0.5 * width) - 1) * 100)
        axis = unit(np.cross(b - a, c - (a + b) / 2))
        tilts.append(np.rad2deg(np.arctan2(norm(np.cross(axis, d)), abs(dot(axis, d)))))
        tear = contact.strain(s, f.points)
        all_stats.append([tear.max(), np.percentile(tear, 95), int((tear > 3).sum())])
        for name in tears:
            tears[name].append(tear[s.groups[name]])
    for name, values in tears.items():
        result[name] = dict(
            **summarize(values), pairs=len(values[0]), over3=int((np.asarray(values) > 3).sum())
        )
    result.update(
        warm_ms=np.median(timings),
        det=min(det),
        strain=summarize(strain),
        weighted=summarize(strain, rest),
        width=summarize(widths),
        tilt=summarize(tilts),
        all_max=np.max(all_stats, axis=0)[0],
        all_worst_p95=np.max(all_stats, axis=0)[1],
        all_over3=int(np.sum(all_stats, axis=0)[2]),
        apex_rms=np.sqrt(np.var(tips, axis=0).sum() / len(parts)),
    )
    print(scene, mode, result, flush=True)
    dump(directory / (mode + ".json"), result)
    if mode == "M3":
        joint(scene, rig)
    # Same single-organ intervention, holding all aerodynamic loads fixed.
    leaf = max(
        (l for l in parts if l.parent_kind == "stem"), key=lambda l: l.width * l.material.arc[-1]
    )
    traces = []
    for stiffness in (0.25, 4.0):
        leaf.moduli = replace(leaf.moduli, midrib_stiffness=stiffness)
        vein.set_modes(leaf, rig.air.cfg.loop_seconds)
        wind.prepare_periodic_contacts(rig)
        traces.append(
            [
                wind._step(rig, p, False, False, mechanics_only=True)
                .paths[leaf.record["midrib_curve_id"]][-1]
                .copy()
                for p in PHASES
            ]
        )
    if mode == "M3" and scene in ("ficus", "golden_pothos"):
        result["siblings"] = sibling_impulses(rig, 5 if scene == "ficus" else 2)
    result.update(
        entity=leaf.record["entity_id"], contrast=np.sqrt(np.mean(norm(np.subtract(*traces)) ** 2))
    )
    dump(directory / (mode + ".json"), result)
    print(scene, mode, "done", flush=True)


def joint(scene, rig):
    folder = OUT / scene
    phase = max(PHASES, key=lambda p: rig.air.sample(rig.air.center[None], p)[0][0])
    pose = wind.step_botanical_aeroelastic_wind(rig, phase)
    charts = bc.blade_charts(
        pose.cloud,
        pose.graph,
        pose.bundle,
        pose.lines,
        rest=(rig.cloud, rig.lines),
        jacobian=pose.jacobian,
    )
    data = dict(phase=phase, metrics=pose.metrics)
    r = rig.tree
    for v in [3, 4]:
        cloud, atlas, _ = bc.repair_blades(pose.cloud, charts, split=v == 4, pinned=r.weld_ids)
        loaded, stats, count, _ = bc.reload_certificate(
            folder / f"V{v}.ply", cloud, atlas, pose.bundle.stem_anchors
        )
        tear = contact.strain(r.surface, loaded.means)[r.surface.groups["permanent"]]
        data[f"V{v}"] = dict(
            audit=stats,
            reload_corrections=count,
            over3=int((tear > 3).sum()),
            max_tear=tear.max(),
            **contact.attachment_gaps(r, loaded.means),
        )
        dump(folder / "joint.json", data)
        print(scene, v, "reloaded", flush=True)


def sibling_impulses(rig, n):
    """Force one blade at a time with still air, measuring the other whole organ."""
    from itertools import combinations
    from scipy.spatial import cKDTree

    r = rig.tree
    candidates = [
        l for l in r.order if not l.grounded and l.parent_kind == "stem" and not l.virtual
    ]
    choices = []
    for a, b in combinations(candidates, 2):
        if vein.connectivity(r, a.record["entity_id"], b.record["entity_id"]) != "INDEPENDENT":
            continue
        choices.append((np.linalg.norm(a.spine.mean(0) - b.spine.mean(0)), a, b))
    rig.branch_modes *= 0
    rig.air.cfg = replace(rig.air.cfg, vortex_flutter_deg=0)
    for l in rig.leaves:
        l.modes *= 0

    def pose():
        return wind._step(rig, 0, False, False, mechanics_only=True).points

    zero = pose()
    rows = []
    for _, a, b in sorted(choices, key=lambda v: v[0]):
        gap = cKDTree(r.points[b.ids]).query(r.points[a.ids])[0].min()
        if gap < 3.5 * r.surface.spacing:
            continue
        a.modes[0, 2] = 0.04
        motion = pose() - zero
        a.modes[0, 2] = 0
        amp = norm(motion[a.ids]).max()
        if amp == 0:
            continue
        rows.append(
            dict(
                source=a.record["entity_id"],
                target=b.record["entity_id"],
                gap_sp=gap / r.surface.spacing,
                source_motion=amp,
                leakage=norm(motion[b.ids]).max() / amp,
            )
        )
        if len(rows) == n:
            break
    assert len(rows) == n
    return rows


def strips(gap=4, offset=0, stiffness=1):
    u = np.arange(81, dtype=float)
    rib = np.column_stack([u, u * 0, u * 0 + offset])
    return vein.CausalVeinState(
        np.stack([rib, rib + [0, 0, gap]]),
        [[0, -1, 0]] * 2,
        [(0, 1, [0, 0, 1])],
        frequency=1.1,
        stiffness=stiffness,
    )


def serration(x):
    return np.sin(x * np.pi / 80) ** 0.8 * (13 + 1.5 * np.cos(x * 1.6))


def impulse_fixture(gap, offset):
    from types import SimpleNamespace as NS

    state = strips(gap, offset)
    x, y = np.mgrid[0:81, -14:15]
    x, y = x[abs(y) <= serration(x)], y[abs(y) <= serration(x)]
    p = (state.spines[:, x] + np.column_stack([y * 0, y, y * 0])).reshape(-1, 3)
    s = NS(
        rest=np.empty(0),
        owners=np.repeat([0, 1], len(y)),
        spacing=1.0,
        active=np.ones(len(p), bool),
        edges=np.empty((0, 2), int),
        groups={"stem_stem": np.zeros(0, bool)},
    )
    r = NS(surface=s, points=p, support=~s.active, below_base=~s.active, order=[])
    for eid, ids in enumerate(np.split(np.arange(len(p)), 2)):
        r.order.append(
            NS(
                record={"entity_id": eid},
                grounded=False,
                ids=ids,
                interface=s.edges,
                material=NS(x=p[ids]),
            )
        )
    return state, r, x


def impulse_field(state, r, x, mode, field=None):
    from scipy.spatial.transform import Rotation

    if mode in ("M1", "M2") and field is None:
        field = contact.SeamField(r, r.order, separate=mode == "M2")
    moved = state.geometry()[0]
    disp = (moved - state.spines)[:, x].reshape(-1, 3)
    if field:
        angle = (state.q[:, None] * x / 80).ravel()
        jac = Rotation.from_rotvec(angle[:, None] * [0, -1, 0]).as_matrix()
        disp = field.splines[0] @ field.controls(r, r.points + disp, jac)
    return np.stack(np.split(disp, 2))


def leakage(gap, offset, mode):
    state, r, x = impulse_fixture(gap, offset)

    def ratio():
        a, b = impulse_field(state, r, x, mode)
        return np.linalg.norm(b) / np.linalg.norm(a)

    state.q[0] = -0.04
    static = ratio()
    state.q.fill(0.0)
    for i in range(50):
        vein.step_causal_vein_dynamics(state, 1 / 240, 0, [-240.0, 0] if i == 0 else 0)
    assert state.contact(0)[0] > 0
    return static, ratio()


def collision():
    s = strips()
    trace = []
    for i in range(720):
        vein.step_causal_vein_dynamics(s, 1 / 240, 0, [840.0, 0] if i == 0 else 0)
        trace.append([s.contact(0)[0], *s.q, *s.velocity, *s.impulses])
    return np.array(trace)


def material_test(k):
    from types import SimpleNamespace as NS

    s = strips(stiffness=k)
    motion = []
    for i in range(960):
        vein.step_causal_vein_dynamics(s, 1 / 240, 0, [480.0, 0.0] if i == 0 else 0.0, False)
        motion.append(s.q[0])
    crossings = np.where(np.diff(np.sign(motion)) > 0)[0]
    measured = 240 / np.diff(crossings).mean()
    s.q[0] = max(motion)
    pos = s.geometry()[0][0]
    rib = s.spines[0]
    x = rib[:, 0]
    # Same serrated outline, pressure, lateral vein paths and wave phase.
    veins = [
        np.array([[u, 0, 0], [u + 7, sign * serration(u + 7), 0]])
        for u in range(6, 72, 8)
        for sign in (-1, 1)
    ]
    margin = rib.copy()
    margin[:, 1] = serration(x)
    v = vein.VeinMaterialConfig(lateral_vein_stiffness=k)
    mat = wind._material(np.vstack([rib, margin]), rib, veins, 26.0, v)
    leaf = NS(
        spine=rib,
        material=mat,
        width=26.0,
        normal=np.array([0.0, 0.0, 1.0]),
        e2=np.array([0.0, 1.0, 0.0]),
        soft=1.0,
        phase=[0, 0, 0.2],
        modes=np.zeros((1, 4)),
        tangents=unit(np.diff(rib, axis=0)),
        moduli=v,
    )
    leaf.sides = unit(np.cross(leaf.normal, leaf.tangents))
    air = NS(
        cfg=wind.BotanicalWindConfig(),
        sample=lambda x, t: (1, leaf.normal[None], None, leaf.normal[None]),
    )

    def pose(t, flutter):
        return wind._blade(
            NS(air=air), leaf, t, rib[0], np.eye(3), False, flutter, mat, coupled=True
        )[0]

    delta = np.stack([pose(t, True) - pose(t, False) for t in PHASES])
    return dict(
        stiffness=k,
        tip=abs(pos[-1, 2]),
        frequency_hz=measured,
        expected_hz=1.1 * np.sqrt(k * (1 - 0.12**2)),
        max_strain=abs(norm(np.diff(pos, axis=0)) - 1).max(),
        flutter=np.sqrt(np.mean(norm(delta[:, len(rib) :]) ** 2)),
        rib_flutter=norm(delta[:, : len(rib)]).max(),
    )


def analytic_suite():
    gaps = {}
    for gap in (2, 4, 8, 12, 16, 24, 32, 48):
        gaps[gap] = {}
        for mode in MODES[1:]:
            samples = np.array([leakage(gap, t + 0.5, mode) for t in range(16)])
            gaps[gap][mode] = dict(
                static=np.median(samples[:, 0]),
                causal=np.median(samples[:, 1]),
                maximum=samples.max(),
                samples=samples,
            )
    trace = collision()
    np.savetxt(OUT / "collision.csv", trace, header="gap_sp,qA,qB,vA,vB,impulse", delimiter=",")
    hit = np.flatnonzero(trace[:, 5] > 0)
    result = dict(
        gaps=gaps,
        material=[material_test(k) for k in (0.25, 1.0, 4.0)],
        collision=dict(
            min_gap=trace[:, 0].min(),
            final_gap=trace[-1, 0],
            impact_steps=hit,
            impulses=trace[hit, 5],
            velocity_B=trace[hit, 4],
            rebound_gap=trace[hit[0] :, 0].max(),
        ),
    )
    dump(OUT / "analytic.json", result)
    return result


def tables(report):
    rows = [
        "# Veins in the Wind",
        "",
        "All eight plants use seed 20261129 and 48 phases of the same four-second wind field. One spacing (sp) is the median active nearest-neighbor distance. The measured numbers below use the corrected load hierarchy in all four modes. Historical Sprint 1 values used different station assignments.",
        "",
        "M0 uses free organs anchored to their stem station. M1 uses the global quadratic spline with a 20-sample periodic filter. M2 gives each organ its own spline, gain and translational attachment constraint. M3 samples the modal response at the requested phase and integrates rotated rest chords. Its compact collars stop at the midrib. The solver reduces the local angular response when a trial Jacobian approaches a fold.",
        "",
        "## Independent impulse",
        "",
        "The ratios compare the displacement norms of B and A across 16 offsets within a spline cell. The static probe bends A by −0.04 rad. The impulse probe measures the response at 50/240 seconds. Both probes apply the spatial projection directly, without a periodic playback filter. The two rods share no material sites.",
        "",
        "|Gap (sp)|M1 static median|M1 impulse median|M1 maximum|M2 maximum|M3 maximum|",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    analytic = report["analytic"]
    for gap, z in analytic["gaps"].items():
        v = z["M1"]
        rows.append(
            f"|{gap}|{v['static']:.4f}|{v['causal']:.4f}|{v['maximum']:.4f}|{z['M2']['maximum']:.4f}|{z['M3']['maximum']:.4f}|"
        )
    c = analytic["collision"]
    rows += [
        "",
        f"Two sliding contact strips started 4 sp apart. The first impact gave B an angular velocity of {c['velocity_B'][0]:.5f} rad/s. The minimum gap was {c['min_gap']:.4g} sp and the final gap was {c['final_gap']:.4f} sp after three seconds. See [the 240 Hz trace](collision.csv). Contact is a causal reduced-mode experiment. The random-access periodic plant sweeps have no collision history.",
        "",
        "## Independent stiffness sweeps",
        "",
        "The impulse test varies the midrib modulus alone. The flutter test varies lateral stiffness alone and measures RMS displacement from the quiet blade. The common midrib ripple is unchanged.",
        "",
        "|Modulus|Peak tip (sp)|Measured Hz|Analytic damped Hz|Max strain|Margin RMS (sp)|Rib ripple (sp)|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in analytic["material"]:
        rows.append("|" + "|".join(f"{x:.6g}" for x in v.values()) + "|")
    rows += [
        "",
        "## Final field",
        "",
        "Strain and width are absolute percentage errors. Each segment has equal weight unless marked weighted, which uses its rest length. The transverse probes use the v3 fixed-station quiet gauge, spanning half the leaf width. Tilt measures angular error against the final tangent. Off-grid spline queries extend missing cells with the nearest knot. Apex RMS is centered over time. Contrast measures the RMS change of the largest stem-attached blade’s tip between 0.25× and 4× midrib stiffness. Both ratios use M0 as the denominator. Values over 100% include motion inherited down chains and can indicate amplification.",
        "",
        "|Plant|Mode|Strain P95|P99|Max|Weighted P95|P99|Max|Width P95|Tilt P95 °|Apex %|Contrast %|Min det J|",
        "|---|---|" + 11 * "---:|",
    ]

    def cases():
        for s in SCENES:
            for mode in MODES:
                yield s, mode, report["plants"][s][mode]

    for s, m, d in cases():
        cols = [d[key][p] for key in ("strain", "weighted") for p in ("p95", "p99", "max")]
        cols.extend(
            [d["width"]["p95"], d["tilt"]["p95"], d["apex_pct"], d["contrast_pct"], d["det"]]
        )
        rows.append(f"|{s}|{m}|" + "|".join(f"{x:.5g}" for x in cols) + "|")
    rows += [
        "",
        "## Continuity",
        "",
        "Tear is the increase in chord length in sp. Counts are edge-frame observations over 48 phases. The all-pairs diagnostic includes every rest neighbor within 3.5 sp, including independent contacts and edges inside the same organ. Large whole-cloud separations remain, including at compact collar transitions. The permanent-interface bound does not bound internal strain away from the rod.",
        "",
        "|Plant|Mode|Permanent P95|Max|>3|Stem P95|Max|Weld max|Continuation max|All worst P95|All max|All >3|",
        "|---|---|" + 10 * "---:|",
    ]
    for s, m, d in cases():
        p = d["permanent"]
        t = d["stem_leaf_interface"]
        rows.append(
            f"|{s}|{m}|{p['p95']:.4f}|{p['max']:.4f}|{p['over3']}|{t['p95']:.4f}|{t['max']:.4f}|{d['weld']['max']:.4f}|{d['continuation']['max']:.4f}|{d['all_worst_p95']:.4f}|{d['all_max']:.3f}|{d['all_over3']}|"
        )
    rows += [
        "",
        "## Timing and attachment audit",
        "",
        "Cold time includes rig construction and any control bake. Warm time is the median mechanics step, including curve transport and excluding covariance repair, rendering and metric probes. CPU jobs ran concurrently. Speedup is M1 time divided by M3 time.",
        "",
        "|Plant|Mass mismatches|M0 s / ms|M1 s / ms|M2 s / ms|M3 s / ms|Cold ×|Warm ×|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in report["plants"].items():
        m = d["M3"]
        rows.append(
            f"|{s}|{m['mismatches']}/{m['moving']}|"
            + "|".join(f"{d[k]['cold_s']:.2f} / {d[k]['warm_ms']:.1f}" for k in MODES)
            + f"|{m['cold_speedup']:.2f}|{m['warm_speedup']:.2f}|"
        )
    rows += [
        "",
        "## Sibling isolation in still air",
        "",
        "|Plant|Driven ID|Probe ID|Rest gap (sp)|Leakage|",
        "|---|---:|---:|---:|---:|",
    ]
    for s, d in report["plants"].items():
        for p in d["M3"].get("siblings", []):
            rows.append(f"|{s}|{p['source']}|{p['target']}|{p['gap_sp']:.2f}|{p['leakage']:.4g}|")
    rows += [
        "",
        "## Peak-gust stock SH3 reloads",
        "",
        "The peak maximizes gust at the atmospheric center. V3 and V4 use registered rest charts, the posed Jacobian and the posed rim. The weld audit uses reloaded positions on the original contact graph.",
        "",
        "|Plant|Repair|Active rows|2D violations|3D violations|Sheet violations|Permanent >3|Attachment gap|Curve gap|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in report["joint"].items():
        for v in ("V3", "V4"):
            item = d[v]
            a = item["audit"]["all_active"]
            rows.append(
                f"|{s}|{v}|{a['whole_margin_2d']['total']}|{a['whole_margin_2d']['violations']}|{a['whole_margin_3d']['violations']}|{a['sheet_thinness']['violations']}|{item['over3']}|{item['petiole_stem_detachment_max']:.3g}|{d['metrics']['line_to_leaf_detachment_max']:.3g}|"
            )
    rows += [
        "",
        "## Local extremes in M3",
        "",
        "These maxima include gauges crossing narrow collars where the stem or parent field and the free blade field differ. A small P95 can coexist with substantial distortion here.",
        "",
        "|Plant|Width P99 %|Width max %|Tilt P99 °|Tilt max °|",
        "|---|---:|---:|---:|---:|",
    ]
    for s, d in report["plants"].items():
        w, t = d["M3"]["width"], d["M3"]["tilt"]
        rows.append(f"|{s}|{w['p99']:.4g}|{w['max']:.4g}|{t['p99']:.4g}|{t['max']:.4g}|")
    (OUT / "SIGGRAPH_RANK2_TABLES.md").write_text("\n".join(rows) + "\n")


def validate(report):
    """Check the saved observations independently of the solvers."""
    for gap in report["analytic"]["gaps"].values():
        assert gap["M2"]["maximum"] == gap["M3"]["maximum"] == 0
    collision = report["analytic"]["collision"]
    assert collision["min_gap"] >= -1e-4 and collision["final_gap"] > 0
    assert collision["velocity_B"][0] > 0
    for s, modes in report["plants"].items():
        d = modes["M3"]
        assert not d["mismatches"] and not d["permanent"]["over3"], s
        assert d["stem_leaf_interface"]["p95"] < 0.5 and d["stem_leaf_interface"]["max"] < 1, s
        assert d["strain"]["max"] < 3 and d["strain"]["p95"] < 1, s
        assert d["width"]["p95"] < 1 and d["tilt"]["p95"] < 2 and d["det"] > 0.65, s
        assert min(d["contrast_pct"], d["apex_pct"]) >= 90, s
        assert all(row["leakage"] < 1e-12 for row in d.get("siblings", [])), s
        joint_data = report["joint"][s]
        assert joint_data["metrics"]["line_to_leaf_detachment_max"] < 1e-6, s
        for v in ("V3", "V4"):
            item = joint_data[v]
            assert item["over3"] == item["petiole_stem_detachment_max"] == 0, s
            for key in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness"):
                m = item["audit"]["all_active"][key]
                assert m["total"] == m["covered"] > 0 and m["violations"] == 0, (s, v, key)


def assemble():
    from rank2_figures import media, figure

    def read(path):
        return json.loads((OUT / path).read_text())

    report = dict(phases=PHASES, seed=20261129, analytic=read("analytic.json"), plants={}, joint={})
    for s in SCENES:
        data = {m: read(f"{s}/{m}.json") for m in MODES}
        for d in data.values():
            d["apex_pct"] = 100 * d["apex_rms"] / data["M0"]["apex_rms"]
            d["contrast_pct"] = 100 * d["contrast"] / data["M0"]["contrast"]
        for metric, key in [("cold", "cold_s"), ("warm", "warm_ms")]:
            data["M3"][metric + "_speedup"] = data["M1"][key] / data["M3"][key]
        report["plants"][s] = data
        report["joint"][s] = read(f"{s}/joint.json")
    dump(OUT / "SIGGRAPH_RANK2_REPORT.json", report)
    tables(report)
    validate(report)
    figure(report, media())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["all", "analytic", "plants", "assemble"], nargs="?", default="all"
    )
    parser.add_argument("--scene", choices=SCENES, nargs="+", default=SCENES)
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.stage in ("all", "analytic"):
        analytic_suite()
    if args.stage in ("all", "plants"):
        for scene in args.scene:
            for mode in args.mode:
                study(scene, mode)
    if args.stage in ("all", "assemble"):
        assemble()
