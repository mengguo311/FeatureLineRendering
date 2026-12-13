"""Sprint 4. Source scripts/environment.sh from the repository root."""

from dataclasses import replace
import argparse
import json
import numpy as np
from PIL import Image
import run_siggraph_rank1_benchmark as rank1
import run_siggraph_rank2_benchmark as rank2
from brep_unified import botanical_boundary_certifier as bc
from brep_unified.scene_loader import (
    synthetic_cameras,
    load_scene_bundle,
    CalibratedView,
    render_gaussian_cloud_gpu,
)
from brep_unified.schema_and_io import load_gaussian_ply, require_camera_split

OUT = rank1.OUT.parent / "master"
SCENES = rank1.SCENES


def blender(name, m, split):
    pose = np.linalg.inv(m["extrinsic"])
    rgba = np.asarray(Image.open(m["image"]), dtype="f") / 255
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3] * alpha[:, :, None] + (1 - alpha[:, :, None])
    return CalibratedView(
        name,
        split,
        800,
        800,
        m["fx"],
        m["fy"],
        m["cx"],
        m["cy"],
        m["extrinsic"],
        pose,
        pose[:3, 3],
        rgb,
        alpha,
        None,
        None,
        None,
    )


def training(scene):
    if scene == "ficus":
        return [blender(name, m, "train") for name, m in synthetic_cameras(scene, "train").items()]
    if scene in rank1.RAW_BOTANICAL_SOURCES:
        from brep_unified.botanical_zeroshot import _orbit_views, growth_axis

        cloud = load_gaussian_ply(rank1.OUT / scene / "source.ply")
        return _orbit_views(
            cloud,
            growth_axis(cloud),
            [(i * 22.5, e) for e in (8, 32) for i in range(16)],
            "train",
            800,
        )
    return load_scene_bundle(scene, 32, 0).train_views


def refine(scene, mask_weight=0):
    d = OUT / scene
    d.mkdir(exist_ok=True, parents=True)
    base, g, b, l = rank2.assets(scene)
    folder = rank1.OUT / scene / "rest"
    with np.load(folder / "parents.npz", allow_pickle=False) as f:
        parents = f["parents"]
    ident = np.broadcast_to(np.eye(3), (len(base.means), 3, 3))
    charts = bc.blade_charts(base, g, b, l, rest=(base, l), jacobian=ident)
    atlas = [rank1.append_children(ch, parents, len(base.means)) for ch in charts]
    if mask_weight:
        d = d / "mask"
        d.mkdir(exist_ok=True)
    state = bc.CertificateState(atlas, b.stem_anchors, d / "refined.ply", mask_weight=mask_weight)
    views = training(scene)
    print(scene, len(views), flush=True)
    _, result = bc.refine_certified_cloud_gpu(
        load_gaussian_ply(folder / "V4.ply"),
        state,
        views,
        steps=3600 if mask_weight else (2400 if scene == "ficus" else 160),
    )
    if result["final"] >= result["initial"]:
        _, result = bc.refine_certified_cloud_gpu(
            load_gaussian_ply(folder / "V4.ply"),
            state,
            views,
            steps=160,
            lr_sh=0.001,
            lr_opacity=0.003,
            lr_scale=0.0005,
        )
        result["reduced_rates"] = True
    result.update(
        mask_weight=mask_weight,
        train=[v.view_name for v in views],
        extrinsics=[v.w2c for v in views],
    )
    rank2.dump(d / "train.json", result)
    print(scene, result["initial"], result["final"], flush=True)


import cv2
from siggraph_leaffit import Mesh, SHARED
from run_unified_iter2_fusion import quality

cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_text())


def disjoint(training, views):
    require_camera_split(views, "test")
    if set(training["train"]) & {v.view_name for v in views}:
        raise ValueError("Overlapping names")
    distances = np.linalg.norm(
        np.asarray(training["extrinsics"])[:, None] - np.array([v.w2c for v in views]),
        axis=(-1, -2),
    )
    if not np.isfinite(distances).all() or distances.min() < 1e-5:
        raise ValueError("Overlapping or invalid camera extrinsics")
    return distances.min()


def boundary(pred, gt):
    def dist(a, b):
        return cv2.distanceTransform((~b).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[a]

    a, b = dist(pred, gt), dist(gt, pred)
    d = dict(chamfer_px=(a.mean() + b.mean()) / 2)
    for k in (1, 2):
        p, r = (a <= k).mean(), (b <= k).mean()
        d[f"f1_{k}px"] = 2 * p * r / max(p + r, 1e-12)
    return d


def edge(mask):
    return mask & ~cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)


def metrics(v, rgb, a):
    fg = v.alpha > 0.5
    return dict(
        **quality(rgb, v.rgb),
        bleed=a[v.alpha < 0.05].sum(dtype=float),
        coverage_pct=100 * a[v.alpha > 0.95].mean(dtype=float),
        iou_pct=100 * ((a > 0.5) & fg).sum() / ((a > 0.5) | fg).sum(),
    )


def evaluate(scene):
    from brep_unified.botanical_zeroshot import _orbit_views, growth_axis

    d = OUT / scene
    raw = rank1.OUT / scene
    models = {"V4+Refined": load_gaussian_ply(d / "refined.ply")}
    if scene == "ficus":
        training_log = read(d / "mask/train.json")
        models["RGB + alpha"] = models.pop("V4+Refined")
        models["Mask loss"] = load_gaussian_ply(d / "mask/refined.ply")
        models["V4+Refined"] = load_gaussian_ply(d / "interior.ply")
        cameras = synthetic_cameras(scene, "test")
        views = [blender(n, m, "test") for n, m in cameras.items()]
        if len(views) != 200:
            raise ValueError("Incomplete test roster")
        models = {
            **{f"V{i}": load_gaussian_ply(raw / "rest" / f"V{i}.ply") for i in range(5)},
            **models,
        }
        lines = rank1.released(scene)[2]
    else:
        source = load_gaussian_ply(raw / "source.ply")
        views = _orbit_views(
            source,
            growth_axis(source),
            [(19, 14), (87, 23), (153, 11), (228, 20), (303, 26)],
            "eval",
            800,
        )
    minimum = disjoint(read(d / "train.json"), views)
    if scene == "ficus":
        disjoint(training_log, views)
    mesh = Mesh(scene)
    rows = {k: [] for k in [*models, "LeafFit"]}
    if scene == "ficus":
        rows["curves"] = []
    for v in views:
        if scene == "ficus":
            image = cameras[v.view_name]["image"]
            depth = cv2.imread(
                str(image.with_name(image.stem + "_depth_0136.png")), cv2.IMREAD_UNCHANGED
            )[:, :, 0]
            mask = v.alpha > 0.5
            if depth.shape != mask.shape or not depth.any():
                raise ValueError("Invalid depth")
            predicted = np.zeros(mask.shape, "uint8")
            for c in lines.curves:
                if c.organ_role in ("LEAF_MARGIN_RIM", "STEM_SILHOUETTE_CONTOUR"):
                    xy = np.rint(rank1.screen(c.points_3d, v)).astype("int32")
                    cv2.polylines(predicted, [xy], c.is_closed_margin, 1)
            rows["curves"].append(
                dict(
                    **boundary(predicted > 0, edge(mask)),
                    depth_foreground_iou=((depth > 0) & mask).sum() / ((depth > 0) | mask).sum(),
                )
            )
        for k, m in models.items():
            rows[k].append(metrics(v, *render_gaussian_cloud_gpu(m, v)))
        rows["LeafFit"].append(metrics(v, *mesh.render(v)))
    summary = {
        k: {key: np.mean([x[key] for x in vals]) for key in vals[0]} for k, vals in rows.items()
    }
    print(scene, summary, flush=True)
    rank2.dump(
        d / "views.json",
        dict(
            summary=summary,
            rows=rows,
            names=[v.view_name for v in views],
            min_camera_distance=minimum,
            mesh=read(d / "mesh.json"),
            ply_mib=(d / "refined.ply").stat().st_size / 2**20,
        ),
    )


def check(audit):
    a = audit["all_active"]
    values = [a[k] for k in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness")]
    if audit["exterior_centers"] or any(
        x["violations"] or x["coverage_pct"] != 100 for x in values
    ):
        raise ArithmeticError("Failed margin/sheet certificate")
    if "stem_tube_positive_clearance" in audit:
        tube = audit["stem_tube_positive_clearance"]
        if (
            tube["violations"]
            or tube["total"] != tube["covered"] + audit["stem_nonpositive_clearance_count"]
        ):
            raise ArithmeticError("Failed stem audit")


def reference(scene, mode):
    path = OUT / scene / (mode + ".json")
    return path if path.exists() else rank1.OUT.parent / "rank2" / scene / (mode + ".json")


def calibrate():
    """Target 99.5% training interior with minimal additional optical thickness."""
    s = "ficus"
    d = OUT / s
    views = training(s)
    require_camera_split(views, "train")
    folder = rank1.OUT / s / "rest"
    base, g, b, l = rank2.assets(s)
    c = load_gaussian_ply(d / "mask/refined.ply")
    active = c.opacities >= bc.ACTIVE

    def interior(cloud):
        return np.mean(
            [
                render_gaussian_cloud_gpu(cloud, v)[1][v.alpha > 0.95].mean(dtype=float)
                for v in views
            ]
        )

    control = interior(load_gaussian_ply(folder / "V2.ply"))

    # Do not activate any new row.
    def scale(gain):
        a = c.opacities.copy()
        a[active] = -np.expm1(gain * np.log1p(-a[active]))
        return replace(c, opacities=a.clip(1e-12, 1 - 1e-7))

    before = interior(c)
    print(control, before, flush=True)
    low, high = 1.0, 1.6
    for _ in range(6):
        mid = (low + high) / 2
        if interior(scale(mid)) < max(0.995, control):
            low = mid
        else:
            high = mid
    with np.load(folder / "parents.npz", allow_pickle=False) as f:
        parents = f["parents"]
    atlas = bc.blade_charts(
        base, g, b, l, rest=(base, l), jacobian=np.broadcast_to(np.eye(3), (len(base.means), 3, 3))
    )
    charts = [rank1.append_children(ch, parents, len(base.means)) for ch in atlas]
    loaded, audit, _, _ = bc.reload_certificate(
        d / "interior.ply", scale(high), charts, b.stem_anchors
    )
    check(audit)
    # Refit radiance after calibration without changing a single support
    # or opacity. Retain the entire appearance ablation for comparison.
    loaded, polish = bc.refine_certified_cloud_gpu(
        loaded,
        bc.CertificateState(charts, b.stem_anchors, d / "interior.ply"),
        views,
        steps=500,
        lr_opacity=0,
        lr_scale=0,
        lr_sh=0.003,
    )
    details = dict(
        polish=polish,
        train_control=control,
        train_before=before,
        train_after=interior(loaded),
        gain=high,
        audit=audit,
    )
    rank2.dump(d / "interior.json", details)
    print(details["train_after"], high, flush=True)


def twist(scene):
    """Deform every owned refined row, including children, with its exact local Jacobian."""
    d = OUT / scene
    base, g, b, l = rank2.assets(scene)
    folder = rank1.OUT / scene / "rest"
    c = load_gaussian_ply(d / ("interior.ply" if scene == "ficus" else "refined.ply"))
    with np.load(folder / "parents.npz", allow_pickle=False) as f:
        parents = f["parents"]
    charts = bc.blade_charts(
        base, g, b, l, rest=(base, l), jacobian=np.broadcast_to(np.eye(3), (len(base.means), 3, 3))
    )
    moved = []
    if len(charts) != len(l.leaf_records):
        raise ValueError("Missing charts")
    for ch, record in zip(charts, l.leaf_records):
        ch = rank1.append_children(ch, parents, len(base.means))
        idx = ch.ids
        uv = ch.coordinates(c.means[idx].astype(float), np.arange(len(idx)))
        axes = np.linalg.qr(g.entities[record["entity_id"]].local_axes.astype(float).T)[0].T
        h = ch.rim @ axes[0]
        args = ch.rim[h.argmin()], axes, np.ptp(h), 90
        x, j = rank1.bend(c.means[idx], *args)
        c.means[idx] = x
        bc._store(c, idx, j @ bc._factor(c, idx))
        inv = np.linalg.inv(j)
        moved.append(
            replace(
                ch,
                xyz=c.means[idx].astype(float),
                uv=uv,
                pullback=ch.pullback @ inv,
                sheet_normal=bc._mv(bc._T(inv), ch.sheet_normal),
                rim=rank1.bend(ch.rim, *args)[0],
            )
        )
    _, stats, fixes, _ = bc.reload_certificate(d / "twist.ply", c, moved, b.stem_anchors)
    check(stats)
    rank2.dump(d / "twist.json", dict(audit=stats, corrections=fixes))


def collect():
    from siggraph_master_frames import PANELS, TICKS

    analytic = read(OUT / "analytic/result.json")
    check(analytic["oracle"])
    check(analytic["audit"])
    suite = {}
    for s in SCENES:
        d = OUT / s
        p = OUT / "joint" / s
        m = read(p / "M3.json")
        free, field = [read(reference(s, mode)) for mode in ("M0", "M1")]
        pose = read(p / "joint.json")
        refined = read(d / "frames/peak.json")
        train = read((d / "mask" if s == "ficus" else d) / "train.json")
        for a in [pose["V4"]["audit"], refined["audit"], train["audit"]]:
            check(a)
        if (
            train["initial"] <= train["final"]
            or pose["V4"]["over3"]
            or refined["over3"]
            or m["permanent"]["over3"]
        ):
            raise ArithmeticError(s)
        entry = dict(
            M0=free,
            M1=field,
            M3=m,
            apex_pct=100 * m["apex_rms"] / free["apex_rms"],
            contrast_pct=100 * m["contrast"] / free["contrast"],
            speedup=field["cold_s"] / m["cold_s"],
            pose=pose,
            refined=refined,
            training=train,
        )
        if s in PANELS:
            frames = [read(d / "frames" / f"{i:03}.json") for i in TICKS]
            for f in frames:
                check(f["audit"])
            entry["showcase"] = dict(
                ticks=TICKS,
                max_tear=max(f["max_tear"] for f in frames),
                over3=sum(f["over3"] for f in frames),
                petiole_gap=max(f["petiole_stem_detachment_max"] for f in frames),
            )
        suite[s] = entry
    report = dict(
        analytic=analytic,
        suite=suite,
        external={s: read(OUT / s / "views.json") for s in SHARED},
        calibration=read(OUT / "ficus/interior.json"),
        refined_twists={s: read(OUT / s / "twist.json") for s in rank1.STRESS},
        ablation=read(OUT / "ficus/train.json"),
        rest=read(rank1.OUT / "ficus/rest/audit.json"),
        twists={s: read(rank1.OUT / s / "90/audit.json")["V4"] for s in rank1.STRESS},
    )
    check(report["calibration"]["polish"]["audit"])
    for result in report["refined_twists"].values():
        check(result["audit"])
    if len(report["external"]["ficus"]["names"]) != 200:
        raise ValueError("Incomplete evaluation")
    report["protocol"] = dict(
        alpha_interior="> 0.95",
        alpha_exterior="< 0.05",
        silhouette="> 0.5",
        bleed="sum of exterior opacity per view",
        units="spacing unless annotated",
        active_opacity=bc.ACTIVE,
        q=bc.Q,
        independent_photos=["ficus"],
        orbit_comparisons=[s for s in SHARED if s != "ficus"],
        split_check="disjoint names and minimum pairwise Frobenius norm of world-to-camera matrices > 1e-5",
    )
    rank2.dump(OUT / "SIGGRAPH_MASTER_NONCIRCULAR_REPORT.json", report)
    tables(report)


def tables(r):
    t = ["# Bound to Bloom · Veins in the Wind", ""]

    def table(header, rows):
        t.extend(["|" + header + "|", "|" + "---|" * (header.count("|") + 1)])
        for row in rows:
            t.append(
                "|" + "|".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "|"
            )
        t.append("")

    a = r["analytic"]
    t += [
        "## 1 · Analytic observation",
        "",
        "The four blades have known membership and scan direction. Column extrema estimate margins from jittered interior samples. The solver reserves one sampling interval for unresolved teeth. The oracle independently checks the reload against 2,048 intervals per side of each mathematical boundary. Attachments snap to observed stem samples. Lateral veins are inferred chords at three prescribed stations. The 4× supersampled silhouette includes the trunk and petioles.",
        "",
    ]
    keys = [
        "gap_sp",
        "chamfer_px",
        "f1_1px",
        "f1_2px",
        "base_max_sp",
        "attachment_max_sp",
        "rib_mean_sp",
        "lateral_mean_sp",
        "bleed",
        "coverage_pct",
    ]
    table("|".join(keys), [[a[k] for k in keys]])
    t += [
        f"Both reload audits cover {a['oracle']['all_active']['whole_margin_2d']['covered']:,} active blade kernels with zero violations. The independent trajectory reference solves a damped oscillator analytically and sums rotated chords. The time step is 1/960 s.",
        "",
    ]
    table(
        "Load|k|Peak sp|Tip RMSE sp|Max strain %|R_cross",
        [
            list(
                x[k]
                for k in [
                    "kind",
                    "stiffness",
                    "peak_sp",
                    "tip_rmse_sp",
                    "strain_max_pct",
                    "R_cross",
                ]
            )
            for x in a["dynamics"]
        ],
    )
    t += [
        "## 2 · Real assets",
        "",
        "These are internal geometric checks on recovered anatomy. Permanent edges include welds and continuations. Extensions use median active spacing. Section measurements use fixed-station quiet probes over 48 phases. Apex and stiffness contrast divide by M0. Cold initialization divides M1 time by M3 time. Timings are single measurements under shared load, including prior M1 runs for the original eight plants.",
        "",
    ]
    rows = []
    coverage = []
    loss = []
    for s, e in r["suite"].items():
        m = e["M3"]
        w = m["permanent"]
        v = e["pose"]["V4"]
        f = e["refined"]
        l = e["training"]
        rows.append(
            [
                s,
                w["max"],
                w["p95"],
                w["over3"],
                *[m[k][q] for k in ["strain", "width", "tilt"] for q in ["p95", "max"]],
                e["apex_pct"],
                m["det"],
                e["speedup"],
                e["contrast_pct"],
                v["max_tear"],
            ]
        )
        for label, z in [("V4", v), ("Refined", f)]:
            u = z["audit"]
            g = u["all_active"]
            h = u["stem_tube_positive_clearance"]
            coverage.append(
                [
                    s,
                    label,
                    u["valid_chart_coverage_pct"],
                    g["whole_margin_2d"]["covered"],
                    g["sheet_thinness"]["covered"],
                    h["covered"],
                    u["stem_nonpositive_clearance_count"],
                    h["coverage_pct"],
                    g["whole_margin_2d"]["violations"],
                    g["whole_margin_3d"]["violations"],
                    g["sheet_thinness"]["violations"],
                    h["violations"],
                    z["over3"],
                    z["petiole_stem_detachment_max"],
                ]
            )
        loss.append([s, len(l["train"]), l["steps"], l["initial"], l["final"]])
    t += [
        "A full parent affine jet compounded tip swings down leaf chains. M3 now limits inherited translation to 4% of child arc length and inherited angular displacement to at most one sixth relative to the stem. Independent collar blends previously moved opposite section samples by different amounts. Their corrections are now bounded by 1% of distance to the rod before the weld projection. V4 excludes weld sites from splitting at peak gust. For transported refined models, parent sites on welds stay fixed to the posed weld and children retain their rest offsets through the parent Jacobian.",
        "",
    ]
    table(
        "Plant|Max sp|P95 sp|>3|Strain P95 %|Max %|Width P95 %|Max %|Tilt P95 °|Max °|Apex %|Min det J|Cold ×|Control %|V4 reload max sp",
        rows,
    )
    t += [
        "### Peak-gust stock SH3 reload",
        "",
        "Every active leaf row is tested in both chart and world space. Tube constraints apply only to active stem rows with positive clearance. The remainder are explicitly counted. The JSON also records all-neighbor extensions, including independent contacts, and the active support counts. Certificates exclude opacity below 0.03. Zero opacity is represented in the PLY by the finite 1e−12 sentinel.",
        "",
    ]
    table(
        "Plant|Model|Chart %|Margin n|Sheet n|Stem +|Stem ≤0|Stem %|2D bad|3D bad|Sheet bad|Stem bad|>3 sp|Petiole gap",
        coverage,
    )
    t += [
        "### Training diagnostics",
        "",
        "Only Ficus uses Blender training observations. Other scenes use source-model orbits or cached references. Losses are averaged over each training roster. Blueberry uses the reduced-rate retry.",
        "",
    ]
    table("Plant|Train views|Steps|Initial objective|Final objective", loss)
    ext = r["external"]
    photo = ext["ficus"]
    curves = photo["summary"]["curves"]
    t += [
        "## 3 · Independent Blender observations",
        "",
        f"All {len(photo['names'])} RGBA and depth pairs. Minimum train/test extrinsic Frobenius distance {photo['min_camera_distance']:.6g}. RGB uses a white background. Mean bleed is summed opacity where GT alpha < 0.05. Interior is mean opacity where GT alpha > 0.95. IoU and inner silhouette edges threshold at 0.5. Depth support versus alpha IoU is {curves['depth_foreground_iou']:.6f}. Depth is a consistency check, never a training input.",
        "",
        "The first 2,400-step run used RGB and alpha loss. The 3,600-step refinement adds explicit training-mask penalties. The final stage uses bisection on optical thickness targeting 99.5% training interior coverage. All three results are shown because earlier aggregate test summaries informed subsequent experiments. Only train cameras and masks enter the optimizer and calibration.",
        "",
    ]

    def scores(m):
        return [m[k] for k in ("psnr", "ssim", "bleed", "coverage_pct", "iou_pct")]

    def violations(z):
        return [
            z["all_active"][k]["violations"]
            for k in ("whole_margin_2d", "whole_margin_3d", "sheet_thinness")
        ]

    audits = {
        **r["rest"],
        "RGB + alpha": r["ablation"]["audit"],
        "Mask loss": r["suite"]["ficus"]["training"]["audit"],
        "V4+Refined": r["calibration"]["audit"],
    }
    table(
        "Variant|PSNR dB|SSIM|Bleed px|Interior %|IoU %|2D bad|3D bad|Sheet bad",
        [[s, *scores(photo["summary"][s]), *violations(z)] for s, z in audits.items()],
    )
    ref = photo["summary"]["V4+Refined"]
    raw, near = [photo["summary"][key] for key in ["V0", "V2"]]
    cal = r["calibration"]
    t += [
        f"Optical thickness reached its {cal['gain']:.3g}× cap at {100*cal['train_after']:.4f}% training coverage. A further 500 SH-only steps held opacity and support fixed. Test bleed fell {100*(1-ref['bleed']/raw['bleed']):.2f}% from V0 and {100*(1-ref['bleed']/near['bleed']):.2f}% from V2. Interior coverage differs from V2 by {ref['coverage_pct']-near['coverage_pct']:+.4f} percentage points. V0 retains the highest PSNR. Photometric and silhouette results apply to the static model. The gust has no matching photographic ground truth.",
        "",
    ]
    t += [
        f"Projected v07 margins and stem contours include hidden and internal lines. Mean Chamfer {curves['chamfer_px']:.6f} px, F1@1 {curves['f1_1px']:.6f}, F1@2 {curves['f1_2px']:.6f}. These curves are shared across variants.",
        "",
        "### LeafFit reproduction",
        "",
        "The external adapter emitted an invalid subtraction warning on disconnected geodesic distances during segmentation. All resulting mesh arrays were checked for finite values before rendering. The local v02 adapter uses the released apex grouping, MLS denoising and transform code. We ran automatic segmentation on the same uncropped sources, a single template, 32 handles and 120 fitting steps. The mesh uses a two-sided 2× supersampled UV z-buffer with cylinders. These are reproduction scores, not numbers from the paper. Ficus includes a pot and is outside the eight distributed examples. The other four rows use five disjoint synthetic orbits of the source Gaussian model and measure representation fidelity only. Packed mesh sizes are adapter estimates. SH3 sizes use actual PLY bytes.",
        "",
    ]
    table(
        "Plant|Reference|Method|PSNR dB|SSIM|Bleed px|Interior %|IoU %|MiB|Fit leaves",
        [
            [
                s,
                "Blender" if s == "ficus" else "Orbit",
                k,
                *scores(d["summary"][k]),
                d["mesh"]["stats"]["asset_size_mb"] if k == "LeafFit" else d["ply_mib"],
                d["mesh"]["seg"]["segmented_leaves"] if k == "LeafFit" else "—",
            ]
            for s, d in ext.items()
            for k in ("LeafFit", "V4+Refined")
        ],
    )
    table(
        "Property|LeafFit reproduction|Ours",
        [
            ["Native SH3", "Mesh + texture", "Stock PLY, 0 active margin and sheet failures"],
            ["90° twist", "Unmeasured", "V4 and refined, 6 stress cases each, 0 failures"],
            ["Wind", "Unmeasured", "14 peak reloads per variant, 0 failures"],
            ["Sibling impulse", "Unmeasured", "0 leakage in 7 real probes and analytic pair"],
            ["Midrib control", "Unmeasured", "0.25× to 4× sweep"],
            ["Stem continuity", "Cylinder geometry, no weld test", "0 permanent tears above 3 sp"],
        ],
    )
    table(
        "90° stress case|Refined active blades (rows)|2D failures|3D failures|Sheet failures|Stem failures",
        [
            [
                s,
                v["audit"]["all_active"]["whole_margin_2d"]["total"],
                *violations(v["audit"]),
                v["audit"]["stem_tube_positive_clearance"]["violations"],
            ]
            for s, v in r["refined_twists"].items()
        ],
    )
    t += [
        "### Reproduction",
        "",
        'Source `scripts/environment.sh` and run `"$py" scripts/run_siggraph_noncircular_eval.py all` with the released Rank 1 rest files, Rank 2 controls, local LeafFit adapter and a C++17 compiler available. Set FFMPEG to an H.264-enabled binary if needed. The CLI also supports individual stages.',
        "",
    ]
    (OUT / "SIGGRAPH_MASTER_TABLES.md").write_text("\n".join(t))


def main():
    from siggraph_specimen import specimen
    from siggraph_leaffit import fit
    from siggraph_master_frames import worker

    stages = [
        "analytic",
        "mechanics",
        "refine",
        "twist",
        "mesh",
        "evaluate",
        "frames",
        "report",
        "media",
    ]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages + ["all"])
    parser.add_argument("--scene", choices=SCENES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for stage in stages if args.stage == "all" else [args.stage]:
        if stage == "analytic":
            (OUT / "analytic").mkdir(exist_ok=True)
            rank2.dump(OUT / "analytic/result.json", specimen(OUT / "analytic/specimen.ply"))
        elif stage == "report":
            collect()
        elif stage == "media":
            from siggraph_master_media import publish

            publish()
        else:
            for s in [args.scene] if args.scene else SCENES:
                if stage == "mechanics":
                    rank2.OUT = OUT
                    for mode in ("M0", "M1"):
                        if not reference(s, mode).exists():
                            rank2.study(s, mode)
                    rank2.OUT = OUT / "joint"
                    rank2.study(s, "M3")
                elif stage == "refine":
                    refine(s)
                    if s == "ficus":
                        refine(s, 2.0)
                        calibrate()
                elif stage == "twist" and s in rank1.STRESS:
                    twist(s)
                elif stage == "mesh" and s in SHARED:
                    fit(s)
                elif stage == "evaluate" and s in SHARED:
                    evaluate(s)
                elif stage == "frames":
                    worker(s, 0, 1)


if __name__ == "__main__":
    main()
