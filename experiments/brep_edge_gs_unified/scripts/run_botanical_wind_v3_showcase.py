"""Measure a four-second physical loop and render both delivery time grids.

Run from the repository root after sourcing scripts/environment.sh. The comparison
reads the v2 solver from Git commit 07aa346 and uses the released v07 assets for
both rigs. FFMPEG can point to an ffmpeg executable with the libx264 encoder.
With no arguments this generates the full release. For distributed rendering,
partition each scene/version with --start and --stride, then run --assemble.
"""

import argparse
import json
import os
import subprocess
import sys
import types
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.stats import spearmanr

from brep_unified import botanical_aeroelastic_wind as wind
from brep_unified.botanical_clamping import preserve_botanical_bridges
from brep_unified.botanical_npr import BOTANICAL_NPR_PRESETS, stylize_botanical_cloud_npr
from brep_unified.botanical_line_assets import load_botanical_line_assets
from brep_unified.botanical_zeroshot import prepare_zeroshot_plant_bundle
from brep_unified.cross_domain_npr import compute_voxel_light_field_gpu
from brep_unified.edge_roles import disentangle_object_space_edges
from brep_unified.entity_perceiver import perceive_brep_entities
from brep_unified.schema_and_io import BRepConfig, ROOT, load_gaussian_ply, save_gaussian_ply
from brep_unified.scene_loader import RAW_BOTANICAL_SOURCES, render_gaussian_cloud_gpu as raster
from brep_unified.unified_clamping import load_anchor_bundle, audit
from generalization_figures import artifact_paths
from iter3_evidence import font
from run_botanical_iter3_wind_and_npr import inputs, specimen_crop

SPECIES = ("cotton_rose", "rubber_tree", "brassica", "golden_pothos", "green_pepper", "lucky_bamboo")
QUAD = ("cotton_rose", "golden_pothos", "rubber_tree", "lucky_bamboo")
PAIR = ("cotton_rose", "green_pepper")
STYLES = dict(zip(QUAD[2:], list(BOTANICAL_NPR_PRESETS)[::2]))
OUT = ROOT / "outputs/botanical/wind_v3"
CACHE = ROOT / ".cache/botanical/wind_v3"
OLD = "07aa346"


def reference_module(revision):
    path = "brep_unified/botanical_aeroelastic_wind.py"
    source = subprocess.check_output(["git", "show", revision + ":" + path], cwd=ROOT)
    module = types.ModuleType("brep_unified._reference_wind_" + revision)
    sys.modules[module.__name__] = module
    exec(compile(source, revision + "/" + path, "exec"), module.__dict__)
    return module


def v2_module():
    return reference_module(OLD)


def assets(scene):
    if scene not in RAW_BOTANICAL_SOURCES:
        return inputs(scene)
    b = prepare_zeroshot_plant_bundle(RAW_BOTANICAL_SOURCES[scene], scene)
    cfg = BRepConfig()
    curves = disentangle_object_space_edges(b.cloud, b.v05_network, b.train_views, cfg)
    graph = perceive_brep_entities(
        b.cloud, curves, b.v05_network, b.train_views, cfg, b.stem_graph, botanical=True
    )
    line, ply, anchor = artifact_paths(ROOT / "outputs/botanical/generalization", scene)
    return (
        b,
        load_gaussian_ply(ply),
        graph,
        load_anchor_bundle(anchor),
        load_botanical_line_assets(line),
    )


def cross_section(module, rig, phase):
    """Artificial width gauges at common material s avoid nearest-neighbor pairing bias."""
    widths, tilts = [], []
    for leaf in rig.leaves:
        if leaf.grounded:
            continue
        if not hasattr(leaf, "section_probe"):
            delta = np.diff(leaf.spine, axis=0)
            tangent = wind.unit(delta)
            side = wind.unit(np.cross(leaf.normal, tangent))
            normal = wind.unit(np.cross(tangent, side))
            center = leaf.spine[:-1] + 0.5 * delta
            n = len(delta)
            # Fix the gauge's axial binding before moving its endpoints outward.
            # Reprojecting each wing independently could select an adjacent segment.
            probe = module._material(
                np.vstack([leaf.spine, center, center, center]), leaf.spine, [], leaf.width
            )
            probe.x[-3 * n : -2 * n] -= 0.25 * leaf.width * side
            probe.x[-2 * n : -n] += 0.25 * leaf.width * side
            probe.x[-n:] += 0.25 * leaf.width * normal
            leaf.section_probe = probe
        probe = leaf.section_probe
        p = module._blade(
            rig,
            leaf,
            phase,
            leaf.spine[0],
            np.eye(3),
            False,
            False,
            probe,
            **({"coupled": True} if module is wind else {}),
        )[0]
        spine = p[: len(leaf.spine)]
        left, right, raised = np.split(p[len(spine) :], 3)
        chord = right - left
        widths.extend(100 * abs(np.linalg.norm(chord, axis=1) / (0.5 * leaf.width) - 1))
        section_axis = wind.unit(np.cross(chord, raised - 0.5 * (left + right)))
        tangent = wind.unit(np.diff(spine, axis=0))
        tilts.extend(
            np.rad2deg(
                np.arctan2(
                    np.linalg.norm(np.cross(section_axis, tangent), axis=1),
                    abs(wind.dot(section_axis, tangent)),
                )
            )
        )
    return float(np.mean(widths)), float(np.mean(tilts))


def worker(scene, version, start, stride):
    import cv2

    cv2.setNumThreads(1)
    module = wind if version == "v3" else v2_module()
    b, cloud, graph, bounds, lines = assets(scene)
    if version == "v3":
        cloud = preserve_botanical_bridges(b.cloud, cloud)
    view = b.eval_views[0]
    rig = module.build_botanical_wind_rig(cloud, graph, bounds, lines)
    directory = CACHE / scene / version
    directory.mkdir(parents=True, exist_ok=True)
    style = STYLES.get(scene)
    light = compute_voxel_light_field_gpu(cloud) if style else None
    render = scene in PAIR or (version == "v3" and scene in QUAD)
    tree = rig.tree
    child = tree.child[tree.primary]
    free = ~tree.grounded_nodes[child]
    rad = tree.radii[tree.primary].mean(1)
    degree = np.array([len(adj) for adj in tree.adj])
    tips = child[(degree[child] == 1) & free]
    forks = child[(degree[child] >= 3) & free]
    basal = child[(tree.depth[child] == tree.depth[child[free]].min()) & free]
    ticks = [i for i in range(144) if i % 3 == 0 or (render and i % 2 == 0)]
    for tick in ticks[start::stride]:
        phase = 2 * np.pi * tick / 144
        row = {}
        clock = perf_counter()
        if version == "v3" and (tick % 3 or tick % 12 == 0):
            pose = module.step_botanical_aeroelastic_wind(rig, phase, diagnostics=False)
            row["fast_step_ms"] = 1000 * (perf_counter() - clock)
        if tick % 3 == 0 or version == "v2":
            clock = perf_counter()
            pose = module.step_botanical_aeroelastic_wind(rig, phase)
            row["step_ms"] = 1000 * (perf_counter() - clock)
        if tick % 3 == 0:
            row.update(pose.metrics)
            row["rho"] = spearmanr(rad[free], pose.angles[free]).statistic
            row["gust"] = rig.air.sample(rig.air.center[None], phase)[0][0]
            row["forks"] = (pose.nodes - tree.nodes)[forks].tolist()
            row["basal"] = (pose.nodes - tree.nodes)[basal].tolist()
            row["tips"] = (pose.nodes - tree.nodes)[tips].tolist()
            row["blades"] = [
                (pose.lines.leaf_records[k]["apex_3d"] - leaf.spine[-1]).tolist()
                for k, leaf in enumerate(rig.leaves)
                if not leaf.grounded
            ]
            path = directory / f"reload_{start}.ply"
            reloaded = load_gaussian_ply(save_gaussian_ply(path, pose.cloud))
            row["violations"] = audit(reloaded, pose.bundle)
            path.unlink()
        if render or tick % 3 == 0:
            styled = pose.cloud
            if style and render:
                styled = stylize_botanical_cloud_npr(
                    pose.cloud, pose.graph, pose.bundle, pose.lines, style, light, view
                )
            clock = perf_counter()
            rgb = raster(
                styled, view, BOTANICAL_NPR_PRESETS[style].background if style else view.bg_val
            )[0]
            row["gpu_raster_ms"] = 1000 * (perf_counter() - clock)
            if render:
                Image.fromarray(np.uint8(255 * np.clip(rgb, 0, 1) + 0.5)).save(
                    directory / f"{tick:03}.png"
                )
        (directory / f"{tick:03}.json").write_text(json.dumps(row, default=float, allow_nan=False))
        if tick % 12 == 0:
            print(scene, version, tick, flush=True)


def lag_ms(x, y):
    """Circular cross-correlation with quadratic sub-frame peak interpolation."""
    x = np.asarray(x) - np.mean(x, axis=0)
    y = np.asarray(y) - np.mean(y, axis=0)
    if min(np.linalg.norm(x), np.linalg.norm(y)) < 1e-14:
        return None
    corr = np.array([np.sum(x * np.roll(y, -j, axis=0)) for j in range(len(x))])
    k = corr.argmax()
    a, b, c = corr[(k - 1) % len(x)], corr[k], corr[(k + 1) % len(x)]
    shift = k + (a - c) / (2 * (a - 2 * b + c)) if a + c != 2 * b else float(k)
    return float(((shift + len(x) / 2) % len(x) - len(x) / 2) * 4000 / len(x))


def beam_metrics(module, rig):
    r = rig.tree
    child = r.child[r.primary]
    parent = r.parent[child]
    axis = wind.unit(r.nodes[child] - r.nodes[parent])
    responses, torques, concentration, peak = [], [], [], []
    free = ~r.grounded_nodes[child]
    groups = [edges[free[edges]] for _, edges in wind.limbs(dict(edge_nodes=r.edges[r.primary]))]
    for phase in 2 * np.pi * np.arange(48) / 48:
        vec, _, angle = module._branch_load(rig, phase)
        speed = rig.air.sample(rig.centers, phase)[3]
        if module is wind or hasattr(module, "_response"):
            perp = speed - wind.dot(speed, axis)[:, None] * axis
            torque = np.linalg.norm(perp, axis=1)[:, None] * np.cross(axis, perp)
        else:
            torque = np.cross(wind.unit(rig.centers - r.nodes[parent]), speed)
        torques.append(torque)
        responses.append(vec[child])
        concentration.append(
            max(
                (
                    angle[g].max() / angle[g].mean()
                    for g in groups
                    if len(g) > 1 and angle[g].mean() > 0
                ),
                default=1.0,
            )
        )
        sums = np.zeros(len(r.nodes))
        for j in np.argsort(r.depth[child]):
            sums[child[j]] = sums[parent[j]] + angle[j]
        peak.append(np.rad2deg(sums.max()))
    lags = [lag_ms(t, q) for t, q in zip(np.swapaxes(torques, 0, 1), np.swapaxes(responses, 0, 1))]
    return dict(
        local_force_lag_ms=np.median([x for x in lags if x is not None]),
        limb_concentration=max(concentration),
        path_peak_deg=max(peak),
    )


def summarize(rows, beam, direction):
    def series(name):
        return np.array([row[name] for row in rows])

    gust = series("gust")
    traces = dict(gust=gust.tolist())
    lags = {}
    jerks = []
    for organ in ("basal", "tips", "blades", "forks"):
        p = series(organ)
        if not p.size:
            continue
        # Track signed displacement along the mean downwind axis across all free organs.
        trace = (p @ direction).mean(1)
        traces[organ] = trace.tolist()
        lags[organ] = lag_ms(gust, trace)
        if organ in ("blades", "forks"):
            p -= p.mean(0)
            amp = np.sqrt(np.mean(np.sum(p * p, axis=2), axis=0))
            # Periodic centered third derivative with respect to phase = jerk / Omega^3.
            jerk = np.roll(p, -2, 0) - 2 * np.roll(p, -1, 0) + 2 * np.roll(p, 1, 0) - np.roll(p, 2, 0)
            jerk /= 2 * (2 * np.pi / 48) ** 3
            keep = amp > max(1e-10, amp.max() * 1e-6)
            jerks.extend((np.linalg.norm(jerk[:, keep], axis=2) / amp[keep]).ravel())
    return dict(
        beam,
        traces=traces,
        samples=[
            dict(
                phase_rad=2 * np.pi * i / 48,
                **{
                    k: v
                    for k, v in r.items()
                    if k not in ("basal", "tips", "blades", "forks", "concentration")
                },
            )
            for i, r in enumerate(rows)
        ],
        macro_lags_ms=lags,
        successive_lags_ms={
            f"{a}_to_{b}": lag_ms(traces[a], traces[b])
            for a, b in (("gust", "basal"), ("basal", "tips"), ("tips", "blades"))
        },
        jerk_mean=np.mean(jerks),
        jerk_p95=np.percentile(jerks, 95),
        kink_deg=series("station_angle_deg_max").max(),
        width_pct=series("width_pct").mean(),
        tilt_deg=series("tilt_deg").mean(),
        rho_max=series("rho").max(),
        rho_mean=series("rho").mean(),
        flutter_ratio=series("margin_flutter").mean() / series("midrib_flutter").mean(),
        violations=int(series("violations").sum()),
        step_ms=np.median(series("step_ms")),
        gpu_raster_ms=np.median(series("gpu_raster_ms")),
        fast_step_ms=(
            np.median([r["fast_step_ms"] for r in rows if "fast_step_ms" in r])
            if "fast_step_ms" in rows[0]
            else None
        ),
        **{
            k: series(k).max()
            for k in (
                "petiole_stem_detachment_max",
                "fork_collar_gap_max",
                "basal_support_drift_max",
                "midrib_arc_length_drift_pct",
            )
        },
    )


def summary_for(scene):
    b, *rest = assets(scene)
    result = {}
    for module, version in [(v2_module(), "v2"), (wind, "v3")]:
        if version == "v3":
            rest[0] = preserve_botanical_bridges(b.cloud, rest[0])
        rig = module.build_botanical_wind_rig(*rest)
        directory = CACHE / scene / version
        rows = [json.loads((directory / f"{i:03}.json").read_text()) for i in range(0, 144, 3)]
        for i, row in enumerate(rows):
            row["width_pct"], row["tilt_deg"] = cross_section(module, rig, 2 * np.pi * i / 48)
        direction = np.array([np.cos(np.pi / 10), np.sin(np.pi / 10)]) @ rig.air.basis
        result[version] = summarize(rows, beam_metrics(module, rig), direction)
    return result


def diagnostic(data, continuity=None):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(17, 8.5))
    rows = fig.add_gridspec(2, 1, left=0.055, right=0.985, bottom=0.13, top=0.89, hspace=0.40)
    top = rows[0].subgridspec(1, 4, wspace=0.24)
    bottom = rows[1].subgridspec(1, 5, wspace=0.32)
    colors = ["#b78346", "#147b78"]
    t = np.arange(49) / 12
    for i, (name, label) in enumerate(
        zip(
            ("gust", "basal", "tips", "blades"),
            ("Crown gust", "Basal displacement", "Branch tip", "Leaf tip"),
        )
    ):
        ax = fig.add_subplot(top[i])
        for color, version in zip(colors, ("v2", "v3")):
            trace = np.array(data["cotton_rose"][version]["traces"][name])
            trace -= trace.mean()
            trace /= max(abs(trace).max(), 1e-12)
            ax.plot(t, np.r_[trace, trace[0]], color=color, label=version, linewidth=2)
        ax.set(title=label, xlabel="Physical time (s)", xlim=(0, 4), ylim=(-1.15, 1.15))
        if i == 0:
            ax.legend(frameon=False)
            ax.set_ylabel("Centered, normalized amplitude")
    for i, (key, title) in enumerate(
        [
            ("jerk_mean", "Normalized jerk"),
            ("kink_deg", "Peak kink (°)"),
            ("tilt_deg", "Section tilt error (°)"),
            ("local_force_lag_ms", "Local force lag (ms)"),
            ("tear", "Stem–leaf peak (× spacing)")
            if continuity
            else ("violations", "Reload violations"),
        ]
    ):
        ax = fig.add_subplot(bottom[i])
        x = np.arange(len(data))
        for shift, color, version in zip((-0.2, 0.2), colors, ("v2", "v3")):
            if key == "tear":
                label = "before" if version == "v2" else "after"
                values = [continuity[s][label]["stem_leaf"]["max"] for s in data]
                ax.bar(
                    x + shift,
                    values,
                    width=0.38,
                    color=color,
                    label="32bc3dd" if label == "before" else "Coupled",
                )
                ax.set_yscale("log")
                ax.legend(frameon=False, fontsize=8, loc="upper right")
            else:
                ax.bar(x + shift, [data[s][version][key] for s in data], width=0.38, color=color)
        ax.set_title(title)
        ax.set_xticks(x, [s.replace("_", " ") for s in data], rotation=50, ha="right", fontsize=8)
        if key == "violations":
            for j, scene in enumerate(data):
                if data[scene]["v2"][key] == data[scene]["v3"][key] == 0:
                    ax.text(j, 0.02, "0", ha="center", color=colors[1], fontsize=9)
            ax.set_ylim(0, max(1, ax.get_ylim()[1]))
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle(
        "Botanical wind   /   Cotton rose trajectories and six-specimen measurements",
        x=0.02,
        ha="left",
        fontsize=19,
    )
    fig.savefig(OUT / "wind_v3_naturalness_diagnostics.png", dpi=155)
    plt.close(fig)


def tables(data):
    body = [
        "# Botanical wind v2 and v3",
        "",
        "48 equally spaced phases cover a four-second physical cycle. Each paired cell shows v2 → v3.",
        "",
        "| Specimen | Jerk mean | Jerk P95 | Peak kink ° | Limb concentration | Peak path ° | Width error % | Frame tilt ° |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pair(key, digits=2):
        return " → ".join(f"{v[key]:.{digits}f}" for v in row.values())

    for scene, row in data.items():
        body.append(
            "| "
            + " | ".join(
                [
                    scene,
                    *(
                        pair(k)
                        for k in (
                            "jerk_mean",
                            "jerk_p95",
                            "kink_deg",
                            "limb_concentration",
                            "path_peak_deg",
                        )
                    ),
                    pair("width_pct", 6),
                    pair("tilt_deg"),
                ]
            )
            + " |"
        )
    body += [
        "",
        "| Specimen | Local torque lag ms | Gust to basal ms | Gust to branch tip ms | Gust to leaf tip ms | Mean radius ρ | Flutter ratio | Reload violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, row in data.items():

        def lag(organ):
            return " → ".join(
                "unresolved"
                if v["macro_lags_ms"][organ] is None
                else f"{v['macro_lags_ms'][organ]:.0f}"
                for v in row.values()
            )

        body.append(
            "| "
            + " | ".join(
                [
                    scene,
                    pair("local_force_lag_ms", 1),
                    *(lag(k) for k in ("basal", "tips", "blades")),
                    pair("rho_mean"),
                    pair("flutter_ratio"),
                    pair("violations", 0),
                ]
            )
            + " |"
        )
    body += [
        "",
        "| Specimen | v3 lost-contact gap (world) | Collar gap | Basal drift | Arc drift % | Full step ms (v2 → v3) | v3 fast ms | GPU raster ms (v2 → v3) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, row in data.items():
        v = row["v3"]
        body.append(
            "| "
            + " | ".join(
                [
                    scene,
                    *(
                        f"{v[k]:.8f}"
                        for k in (
                            "petiole_stem_detachment_max",
                            "fork_collar_gap_max",
                            "basal_support_drift_max",
                            "midrib_arc_length_drift_pct",
                        )
                    ),
                    pair("step_ms", 0),
                    f"{v['fast_step_ms']:.0f}",
                    pair("gpu_raster_ms", 1),
                ]
            )
            + " |"
        )
    body += [
        "",
        "## Measurements",
        "",
        "Jerk uses circular centered differences divided by each moving fork or leaf apex’s RMS displacement and Ω³. "
        "Kink is the incremental bend at a station. Concentration is the largest peak-to-mean ratio within a multi-station limb. "
        "Path angle sums unsigned incremental bends along the largest root-to-tip path.",
        "",
        "Local lag is the median signed circular correlation delay between aerodynamic torque and station rotation. "
        "Crown-gust lags use downwind displacements averaged over the free organs. They include spatial advection, projection and cancellation. "
        "A spatially averaged trajectory may lead the gust at the crown center. Unresolved denotes a stationary trace.",
        "",
        "Width and tilt use quiet cross-section probes at mid-segment. Tilt measures loss of orthogonality with the bent tangent. "
        "A torsion-only section can preserve width while tilting incorrectly. Flutter is the ratio of cycle-mean margin and midrib displacements from the quiet control.",
        "",
        "Times are medians under concurrent offline rendering. MP4 plays one physical cycle in 3 seconds and GIF in 2.4 seconds.",
    ]
    (OUT / "BOTANICAL_WIND_V3_TABLES.md").write_text("\n".join(body) + "\n")


def videos():
    import shutil

    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Set FFMPEG to an ffmpeg executable with libx264")
    for paired in (False, True):
        panels = [(s, v) for s in PAIR for v in ("v2", "v3")] if paired else [(s, "v3") for s in QUAD]
        stem = "wind_v2_vs_v3_side_by_side" if paired else "wind_v3_natural_showcase"
        width, height = 600, 448
        section = 50
        crops = {}
        for s, v in panels:
            samples = [
                CACHE / s / k / f"{i:03}.png" for a, k in panels if a == s for i in range(0, 144, 12)
            ]
            crops[s] = specimen_crop(samples)

        def frame(tick):
            canvas = Image.new("RGB", (2 * width, 2 * (height + section)), "#fffefd")
            draw = ImageDraw.Draw(canvas)
            for idx, (s, v) in enumerate(panels):
                x, y = (idx % 2) * width, (idx // 2) * (height + section)
                with Image.open(CACHE / s / v / f"{tick:03}.png") as im:
                    bg = im.getpixel((0, 0))
                    tile = ImageOps.contain(
                        im.crop(crops[s]), (width, height), Image.Resampling.LANCZOS
                    )
                draw.rectangle((x, y, x + width - 1, y + height), fill=bg)
                canvas.paste(tile, (x + (width - tile.width) // 2, y + (height - tile.height) // 2))
                draw.rectangle((x, y + height, x + width, y + height + section), fill="#19382f")
                label = (
                    ("v2   Quasi-static" if v == "v2" else "v3   Damped beam")
                    if paired
                    else {"rubber_tree": "Herbarium", "lucky_bamboo": "Sumi-e"}.get(s, "Dual-axis v07")
                )
                draw.text(
                    (x + 16, y + height + 12),
                    s.replace("_", " ").title(),
                    font=font(22, "serif"),
                    fill="white",
                )
                draw.text(
                    (x + width - 14, y + height + 15), label, font=font(16), fill="#cfddd0", anchor="ra"
                )
            return canvas

        mp4 = OUT / (stem + "_24fps.mp4")
        args = [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{2 * width}x{2 * (height + section)}",
            "-framerate",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            for tick in range(0, 144, 2):
                encoder.stdin.write(frame(tick).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
        subprocess.run([ffmpeg, "-v", "error", "-i", str(mp4), "-f", "null", "-"], check=True)
        frames = [frame(i).resize((840, 698), Image.Resampling.LANCZOS) for i in range(0, 144, 3)]
        # One palette across the loop prevents quantization flicker.
        atlas = Image.new("RGB", (420, 349 * 8))
        for idx, im in enumerate(frames[::6]):
            atlas.paste(im.resize((420, 349)), (0, idx * 349))
        palette = atlas.quantize(256)
        frames = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
        gif = OUT / (stem + ("" if paired else "_20fps") + ".gif")
        frames[0].save(
            gif, save_all=True, append_images=frames[1:], duration=50, loop=0, optimize=False
        )
        with Image.open(gif) as im:
            assert im.n_frames == 48 and im.info["loop"] == 0
            for i in range(48):
                im.seek(i)
                assert im.info["duration"] == 50


def verify_wind_v3_release():
    """Verify the stored physical samples and decode both delivery formats."""
    import cv2

    data = json.loads((OUT / "BOTANICAL_WIND_V3_REPORT.json").read_text())
    if set(data) != set(SPECIES):
        raise ValueError("Incomplete wind v3 species roster")
    for scene, pair in data.items():
        old, new = pair["v2"], pair["v3"]
        for version in (old, new):
            phases = [r["phase_rad"] for r in version["samples"]]
            np.testing.assert_allclose(phases, np.arange(48) * np.pi / 24)
        if new["jerk_p95"] >= old["jerk_p95"] or new["kink_deg"] >= old["kink_deg"]:
            raise ValueError(f"Temporal or beam regression on {scene}")
        for frame in new["samples"]:
            ratio = frame["margin_flutter"] / frame["midrib_flutter"]
            if (
                frame["violations"]
                or frame["min_det_j"] <= 0
                or frame["stem_leaf_interface_tear_max_sp"] >= 1.5
                or frame["stem_leaf_interface_tear_p95_sp"] >= 0.5
                or frame["parent_child_interface_tear_max_sp"] >= 1.5
                or frame["leaf_leaf_tear_max_sp"] >= 1.5
                or frame["stem_stem_tear_max_sp"] >= 1
                or frame["support_moving_tear_max_sp"] >= 1
                or frame["in_leaf_tear_max_sp"] >= 2
                or frame["all_over_3sp"]
                or frame["rho"] >= 0
                or not 2.5 <= ratio <= 5
                or max(
                    frame[k]
                    for k in (
                        "fork_collar_gap_max",
                        "basal_support_drift_max",
                        "petiole_curve_closure_max",
                        "petiole_stem_detachment_max",
                        "midrib_arc_length_drift_pct",
                        "line_to_leaf_detachment_max",
                    )
                )
                >= 1e-6
            ):
                raise ValueError(f"Invalid wind frame on {scene} at {frame['phase_rad']}")
    evidence = json.loads((OUT / "BOTANICAL_STEM_LEAF_CONTINUITY_REPORT.json").read_text())
    for scene in SPECIES:
        record = evidence["species"][scene]
        if record["after"]["all"]["over3"] or record["reloaded_dual_axis_violations"]:
            raise ValueError(f"Contact or clamping failure on {scene}")
        if not 70 <= record["apex_retention_pct"] <= 115:
            raise ValueError(f"Motion budget regression on {scene}")
    for stem in ("wind_v3_natural_showcase", "wind_v2_vs_v3_side_by_side", "stem_leaf_before_after"):
        video = cv2.VideoCapture(str(OUT / (stem + "_24fps.mp4")))
        try:
            codec = int(video.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").lower()
            if codec not in (b"h264", b"avc1") or video.get(cv2.CAP_PROP_FPS) != 24:
                raise ValueError(f"Invalid video format for {stem}")
            if sum(1 for _ in iter(lambda: video.read()[0], False)) != 72:
                raise ValueError(f"Incomplete video for {stem}")
        finally:
            video.release()
        suffix = ".gif" if stem == "wind_v2_vs_v3_side_by_side" else "_20fps.gif"
        with Image.open(OUT / (stem + suffix)) as gif:
            if gif.n_frames != 48 or gif.info["loop"] != 0:
                raise ValueError(f"Incomplete GIF for {stem}")
            for i in range(48):
                gif.seek(i)
                gif.load()
                if gif.info["duration"] != 50:
                    raise ValueError(f"Invalid GIF cadence for {stem}")
    return dict(species=len(data), reloaded_v3_frames=len(data) * 48, mp4_frames=72, gif_frames=48)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SPECIES)
    parser.add_argument("--version", choices=("v2", "v3"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--assemble", action="store_true", help="Use previously rendered phase samples")
    args = parser.parse_args()
    if args.stride < 1 or not 0 <= args.start < args.stride:
        parser.error("The starting index must be in [0, stride).")
    if args.scene:
        worker(args.scene, args.version or "v3", args.start, args.stride)

    else:
        OUT.mkdir(parents=True, exist_ok=True)
        if not args.assemble:
            for scene in SPECIES:
                for version in ("v2", "v3"):
                    worker(scene, version, 0, 1)
        data = {s: summary_for(s) for s in SPECIES}
        (OUT / "BOTANICAL_WIND_V3_REPORT.json").write_text(
            json.dumps(data, indent=2, default=float, allow_nan=False)
        )
        tables(data)
        report = OUT / "BOTANICAL_STEM_LEAF_CONTINUITY_REPORT.json"
        diagnostic(data, json.loads(report.read_text())["species"] if report.exists() else None)
        videos()
