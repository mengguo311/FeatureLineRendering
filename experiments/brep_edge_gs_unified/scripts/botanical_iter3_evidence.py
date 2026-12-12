"""Assemble the six-species tables and registered botanical proof plates."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from iter3_evidence import font
from run_botanical_iter3_wind_and_npr import (
    CACHE,
    OUT,
    SPECIES,
    STYLES,
    ABLATION,
    matrix,
    specimen_crop,
    inputs,
    raster,
    save,
)
from brep_unified.botanical_line_assets import LEAF_MIDRIB_AND_VEIN
from brep_unified.schema_and_io import ROOT


def summarize(record):
    metrics = {}
    for method, frames in record["wind"].items():
        if len(frames) != 16:
            raise ValueError("Expected 16 measured wind frames")
        item = {}
        for key in frames[0]:
            if key == "violations":
                continue
            values = [f[key] for f in frames]
            item[key] = float(
                max(values) if key.endswith("_max") or key.endswith("_pct") else np.mean(values)
            )
        item["margin_to_midrib_flutter_ratio"] = item["margin_flutter"] / item["midrib_flutter"]
        item["wind_frame_boundary_violations"] = sum(sum(f["violations"].values()) for f in frames)
        metrics[method] = item
    if len(record["temporal"]) != 12:
        raise ValueError("Expected 12 cyclic frame pairs")
    for method in ("botanical", "canny"):
        metrics[method] = {
            k: float(np.mean([f[method][k] for f in record["temporal"]]))
            for k in record["temporal"][0][method]
        }
    return metrics


def tables(records, summaries):
    out = [
        "# Botanical wind and ink",
        "",
        "The wind table uses 16 evenly spaced phases of the lively breeze. "
        "Distances are in source world units. Attachment drift measures motion relative to the rest "
        "petiole offset transported by its recorded stem node. Absolute gap measures distance to that node. "
        "Violations sum reloaded Gaussian constraint failures across all measured frames.",
        "",
        "| Species | Rig | Attachment max | Attachment mean | Absolute gap max | Fork max | Support max | All / free radius–angle ρ | Arc drift max % | Flutter ratio | Violations | Line tracking max | Step ms | Raster ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sc, m in summaries.items():
        for method in ("legacy", "coupled"):
            f = m[method]
            out.append(
                f"| {sc} | {method} | {f['petiole_stem_detachment_max']:.6f} | {f['petiole_stem_detachment_mean']:.6f} | {f['absolute_node_gap_max']:.6f} | {f['fork_collar_gap_max']:.6f} | {f['basal_support_drift_max']:.6f} | {f['radius_stiffness_spearman_r']:.3f} / {f['free_radius_stiffness_spearman_r']:.3f} | {f['midrib_arc_length_drift_pct']:.5f} | {f['margin_to_midrib_flutter_ratio']:.2f} | {f['wind_frame_boundary_violations']} | {f['line_to_leaf_detachment_max']:.2g} | {f['wind_step_ms_per_frame']:.1f} | {f['gpu_raster_ms_per_frame']:.1f} |"
            )
    out.extend(
        [
            "",
            "Cyclic temporal means use 12 adjacent pairs, including the loop closure. "
            "Both methods share the herbarium wash and posed Gaussian correspondence flow. "
            "The Canny competitor draws per-frame edges from the photorealistic image. "
            "Foreground alpha must exceed 0.35 in both warped views.",
            "",
            "| Species | L1 3D / Canny ↓ | Ink IoU 3D / Canny ↑ | PSNR dB 3D / Canny ↑ | Herbarium / Gongbi vein splats | Sumi / oil vein splats | Impasto violations |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sc, m in summaries.items():
        style = records[sc]["styles"]
        scores = [
            f"{m['botanical'][k]:.4f} / {m['canny'][k]:.4f}"
            for k in ("warped_rgb_l1", "warped_ink_iou", "warped_psnr_db")
        ]
        veins = [style[n]["counts"][LEAF_MIDRIB_AND_VEIN] for n in STYLES]
        out.append(
            f"| {sc} | "
            + " | ".join(scores)
            + f" | {veins[0]} / {veins[1]} | {veins[2]} / {veins[3]} | {sum(style[STYLES[3]]['violations'].values())} |"
        )
    out.extend(
        [
            "",
            "Flutter is the mean material-point displacement when switching vortex shedding on and off at the same phase, averaged per organ rim or midrib before forming the ratio. Radius/angle is the mean frame-wise Spearman coefficient for the observed rotation of each posed edge relative to its parent frame, measured identically for both rigs. All-edge correlations include grounded support. Free-edge correlations use the same subset for both methods and exclude chains fixed by basal charts. Sub-picoradian angles are tied at zero. The JSON also records the coupled command-angle correlation. The step timing includes diagnostics, material tracers and covariance certification. GPU raster timing includes transfers. The species runs shared GPU 0.",
            "",
            "The baseline reconstructs PCA axes and seeded organ suppleness from the v07 geometry. "
            "Source skeleton-to-blade offsets remain present in both methods. "
            "Grounded support contributes to foreground temporal scores. The angular budgets apply "
            "to the branch controller; the fitted station spacing and smooth collars determine realized angles.",
        ]
    )
    (OUT / "BOTANICAL_ITER3_TABLES.md").write_text("\n".join(out) + "\n")


def showcase():
    scenes = ("cotton_rose", "rubber_tree", "bonsai", "brassica")
    labels = (
        "Cotton rose   /   Photorealistic",
        "Rubber tree   /   Herbarium",
        "Bonsai   /   Gongbi",
        "Brassica   /   Sumi-e",
    )
    crops = {s: specimen_crop([CACHE / s / f"frame_{i:02d}.png" for i in range(24)]) for s in scenes}
    frames = []
    for k in range(24):
        frame = Image.new("RGB", (896, 744), "#f5f3ed")
        draw = ImageDraw.Draw(frame)
        for i, (scene, label) in enumerate(zip(scenes, labels)):
            x, y = 448 * (i % 2), 372 * (i // 2)
            with Image.open(CACHE / scene / f"frame_{k:02d}.png") as im:
                region = ImageOps.contain(im.crop(crops[scene]), (440, 336), Image.Resampling.LANCZOS)
                frame.paste(region, (x + (448 - region.width) // 2, y + 32 + (336 - region.height) // 2))
            draw.text((x + 16, y + 5), label, font=font(17, "bold"), fill="#24473e")
        frames.append(frame)
    atlas = Image.new("RGB", (224 * 6, 186 * 4))
    for i, frame in enumerate(frames):
        atlas.paste(frame.resize((224, 186)), (224 * (i % 6), 186 * (i // 6)))
    palette = atlas.quantize(colors=256)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        OUT / "botanical_iter3_wind_and_npr_showcase.gif",
        save_all=True,
        append_images=indexed[1:],
        duration=100,
        loop=0,
        optimize=False,
        disposal=1,
    )


def trails(scene):
    from dataclasses import replace
    from brep_unified.botanical_aeroelastic_wind import (
        build_botanical_wind_rig,
        step_botanical_aeroelastic_wind,
        step_legacy_global_pca_wind_baseline,
    )
    from brep_unified.role_driven_npr import _join
    from brep_unified.edge_roles import project
    from iter2_evidence import optical_camera

    b, c, g, a, lines = inputs(scene)
    rig = build_botanical_wind_rig(c, g, a, lines)
    phases = 2 * np.pi * np.arange(16) / 16
    k = np.argmax([np.linalg.norm(rig.air.sample(rig.centers, p)[3], axis=1).mean() for p in phases])
    poses = [
        fn(rig, 2 * np.pi * k / 16)
        for fn in (step_legacy_global_pca_wind_baseline, step_botanical_aeroelastic_wind)
    ]
    view = b.eval_views[0]
    # Keep both posed petioles inside a registered 64-pixel-wide source crop.
    uv = np.stack(
        [project(np.array([l["petiole_3d"] for l in p.lines.leaf_records]), view)[0] for p in poses]
    )
    distance = np.linalg.norm(np.diff(uv, axis=0)[0], axis=1)
    separation = np.array(
        [np.linalg.norm(leaf.spine[0] - rig.tree.nodes[leaf.node]) for leaf in rig.leaves]
    )
    score = separation / rig.air.span + np.maximum(distance - 40, 0) / 40
    # Select a visible contact in both images. The color-ID splats only select
    # the camera center; the published magnification is a fresh SH3 render.
    colors = np.zeros_like(c.means)
    colors[a.stem_anchors.ids, 1] = 1
    for leaf in rig.leaves:
        if not leaf.grounded:
            colors[leaf.ids, 0] = 1
    center = uv.mean(0)
    coverage = np.ones(len(center))
    for pose in poses:
        role_rgb = raster(pose.cloud, view, 0, colors)[0]
        for i, (x, y) in enumerate(np.rint(center).astype(int)):
            patch = role_rgb[max(0, y - 24) : max(0, y + 25), max(0, x - 24) : max(0, x + 25), :2]
            fill = patch.mean(axis=(0, 1)).min() if patch.size else 0.0
            coverage[i] = min(coverage[i], fill)
    active = np.array([not leaf.grounded for leaf in rig.leaves])
    score -= 2 * np.sqrt(coverage)
    camera = optical_camera(view, *center[np.argmin(np.where(active, score, np.inf))])
    ghost = replace(c, opacities=0.22 * c.opacities, shs=np.zeros_like(c.shs))
    ghost.shs[:, 0] = (np.array([0.72, 0.43, 0.20]) - 0.5) / 0.28209479
    for tag, pose in zip(("legacy", "coupled"), poses):
        rgb = raster(_join([ghost, pose.cloud]), view)[0]
        save(CACHE / scene / f"{tag}_trail.png", rgb)
        save(CACHE / scene / f"{tag}_contact.png", raster(pose.cloud, camera)[0])


def comparison(summaries):
    scenes = ("cotton_rose", "rubber_tree", "ficus", "bonsai")
    for scene in scenes:
        trails(scene)
    fig = plt.figure(figsize=(19, 12), facecolor="#f5f3ed")
    grid = fig.add_gridspec(
        3,
        4,
        top=0.89,
        bottom=0.28,
        left=0.04,
        right=0.98,
        hspace=0.08,
        wspace=0.06,
        height_ratios=[0.12, 1, 1],
    )
    fig.text(0.04, 0.945, "Wind under load", family="serif", fontsize=34, color="#193e36")
    fig.text(
        0.04,
        0.908,
        "Amber ghosts show rest geometry. Insets show the same 8× optical crop in both poses.",
        fontsize=13,
    )
    for col, scene in enumerate(scenes):
        title = fig.add_subplot(grid[0, col])
        title.axis("off")
        title.text(0.02, 0.15, scene.replace("_", " ").title(), fontsize=16)
        for row, tag in enumerate(("legacy", "coupled")):
            ax = fig.add_subplot(grid[row + 1, col])
            ax.axis("off")
            ax.imshow(Image.open(CACHE / scene / f"{tag}_trail.png"))
            ax.text(0.02, 0.98, tag.title(), transform=ax.transAxes, va="top", fontsize=10)
            inset = ax.inset_axes([0.65, 0.02, 0.33, 0.33])
            inset.imshow(Image.open(CACHE / scene / f"{tag}_contact.png"))
            inset.set_xticks([])
            inset.set_yticks([])
    metrics = (
        ("petiole_stem_detachment_max", "Attachment drift"),
        ("wind_frame_boundary_violations", "Constraint violations"),
        ("radius_stiffness_spearman_r", "Radius/angle ρ"),
        ("margin_to_midrib_flutter_ratio", "Rim/midrib flutter"),
        ("warped_ink_iou", "Warped ink IoU"),
    )
    for col, (key, label) in enumerate(metrics):
        ax = fig.add_axes([0.045 + 0.193 * col, 0.10, 0.155, 0.115])
        methods = ("legacy", "coupled") if col < 4 else ("canny", "botanical")
        for i, (method, color) in enumerate(zip(methods, ("#ba855e", "#397e6a"))):
            ax.bar(
                np.arange(6) + (i - 0.5) * 0.37,
                [summaries[s][method][key] for s in SPECIES],
                0.37,
                color=color,
            )
        ax.set_title(label, fontsize=12)
        ax.set_xticks(range(6), ["Fi", "Br", "Cr", "Rt", "Bo", "Fl"])
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.045,
        0.045,
        "Ochre  Legacy / Canny     •     Green  Coupled / 3D ink        |        Fi  Ficus     Br  Brassica     Cr  Cotton rose     Rt  Rubber tree     Bo  Bonsai     Fl  Flowers",
        fontsize=12,
    )
    fig.savefig(OUT / "botanical_iter3_wind_legacy_vs_stem_vein.png", dpi=115)
    plt.close(fig)


def measure_station_angles(scene, record):
    """Measure both methods with the same parent-relative posed edge observable."""
    from scipy.stats import spearmanr
    from brep_unified.botanical_aeroelastic_wind import (
        build_botanical_wind_rig,
        _branch_load,
        _collars,
        _global,
        apply,
        unit,
        dot,
    )

    from hashlib import sha256
    from run_botanical_iter2_clamping import paths, asset_path

    source, *rest = inputs(scene)
    rig = build_botanical_wind_rig(*rest)
    record["inputs"] = {
        "evaluation_camera": source.eval_views[0].view_name,
        "gaussian_rows": len(rig.cloud.means),
        "leaf_records": len(rig.leaves),
        "primary_edges": len(rig.tree.primary),
        "basal_support_rows": int(rig.tree.support.sum()),
        "grounded_material_charts": sum(leaf.grounded for leaf in rig.leaves),
        "sha256": {
            p.name: sha256(p.read_bytes()).hexdigest() for p in (*paths(scene), asset_path(scene))
        },
    }
    tree = rig.tree
    child = tree.child[tree.primary]
    parent = tree.parent[child]
    original = unit(tree.nodes[child] - tree.nodes[parent])
    radii = tree.radii[tree.primary].mean(1)
    for frame, phase in enumerate(2 * np.pi * np.arange(16) / 16):
        vec, radius, angle = _branch_load(rig, phase)
        for method in ("legacy", "coupled"):
            if method == "coupled":
                nodes, rot = _collars(tree, tree.nodes, tree.station_bind, vec, radius, True)
            else:
                nodes, rot = _global(rig, tree.nodes, phase)
            axis = apply(rot[parent], original)
            moved = unit(nodes[child] - nodes[parent])
            realized = np.arctan2(np.linalg.norm(np.cross(axis, moved), axis=1), dot(axis, moved))
            # Bindings along a grounded chain have zero physical relative angle.
            # Collapse roundoff before ranking the tied observations.
            realized[realized < 1e-12] = 0
            free = ~tree.grounded_nodes[child]
            row = record["wind"][method][frame]
            row["free_radius_stiffness_spearman_r"] = float(
                spearmanr(radii[free], realized[free]).statistic
            )
            if method == "coupled":
                row["radius_command_spearman_r"] = float(spearmanr(radii, angle).statistic)
            row["radius_stiffness_spearman_r"] = float(spearmanr(radii, realized).statistic)
            row["realized_station_angle_deg_max"] = float(np.rad2deg(realized).max())


def report():
    records = {s: json.loads((CACHE / s / "wind.json").read_text()) for s in SPECIES}
    for s in SPECIES:
        measure_station_angles(s, records[s])
        records[s]["styles"] = json.loads((CACHE / s / "styles.json").read_text())
    summaries = {s: summarize(record) for s, record in records.items()}
    (OUT / "BOTANICAL_ITER3_REPORT.json").write_text(
        json.dumps(
            dict(
                preset="lively_gusty_breeze",
                seed=20261129,
                physics_frames=16,
                physics_phases_rad=(2 * np.pi * np.arange(16) / 16).tolist(),
                temporal_phases_rad=(2 * np.pi * np.arange(12) / 12).tolist(),
                temporal_pairs=12,
                summary=summaries,
                scenes=records,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    tables(records, summaries)
    showcase()
    comparison(summaries)
    hero()


def hero():
    from iter2_evidence import optical_camera

    reference = json.loads((ROOT / "outputs/botanical/iter2/BOTANICAL_ITER2_REPORT.json").read_text())
    for scene in ABLATION:
        d = CACHE / scene
        source, cloud, _, _, _ = inputs(scene)
        view = source.eval_views[0]
        crop = reference[scene]["optical"]["blade"]
        if view.view_name != crop["view"]:
            raise ValueError("Unexpected optical reference camera")
        save(d / "fixed_full.png", raster(cloud, view)[0])
        save(d / "leaf_8x.png", raster(cloud, optical_camera(view, *crop["center"]))[0])
        with Image.open(d / "fixed_full.png") as whole, Image.open(d / "leaf_8x.png") as zoom:
            panel = Image.new("RGB", (540, 420), "white")
            plant = ImageOps.contain(
                whole.crop(specimen_crop([d / "input.png"])), (360, 402), Image.Resampling.LANCZOS
            )
            panel.paste(plant, (6, (420 - plant.height) // 2))
            inset = ImageOps.expand(zoom.resize((176, 176), Image.Resampling.LANCZOS), 2, "#31594b")
            panel.paste(inset, (354, 220))
            ImageDraw.Draw(panel).text((357, 192), "8×", font=font(20, "bold"), fill="#31594b")
            panel.save(d / "fixed_inset.png")
    matrix(
        "botanical_specialist_hero_teaser.png",
        "The botanical specimen in motion",
        "Source radiance, fitted organ lines, 8× optical leaf detail and wind-driven pigment.",
        ABLATION,
        ("Raw plant 3DGS", "Organ-aware lines", "Dual-axis leaf detail · 8×", "Wind and botanical ink"),
        lambda s: [
            CACHE / s / "input.png",
            CACHE / s / "lines.png",
            CACHE / s / "fixed_inset.png",
            CACHE / s / "hero_pose.png",
        ],
    )


def verify_botanical_release():
    from hashlib import sha256
    from run_botanical_iter2_clamping import paths, asset_path

    path = OUT / "BOTANICAL_ITER3_REPORT.json"
    record = json.loads(path.read_text())
    if set(record["scenes"]) != set(SPECIES) or record["preset"] != "lively_gusty_breeze":
        raise ValueError("Unexpected botanical benchmark roster or regime")
    for scene, measurements in record["scenes"].items():
        hashes = measurements["inputs"]["sha256"]
        for asset in (*paths(scene), asset_path(scene)):
            if sha256(asset.read_bytes()).hexdigest() != hashes[asset.name]:
                raise ValueError(f"Changed botanical input: {asset.name}")
        summary = summarize(measurements)
        if summary != record["summary"][scene]:
            raise ValueError(f"{scene} summary differs from frame measurements")
        coupled = summary["coupled"]
        zeros = (
            "wind_frame_boundary_violations",
            "basal_support_drift_max",
        )
        if (
            any(coupled[k] for k in zeros)
            or max(coupled["fork_collar_gap_max"], coupled["petiole_stem_detachment_max"]) >= 1e-12
        ):
            raise ValueError(f"{scene} fails a transported attachment or covariance bound")
        if (
            coupled["line_to_leaf_detachment_max"] >= 1e-5
            or coupled["midrib_arc_length_drift_pct"] >= 0.15
        ):
            raise ValueError(f"{scene} fails a leaf material constraint")
        if coupled["root_drift_max"] != 0:
            raise ValueError(f"{scene} has a moving root")
        if (
            coupled["margin_to_midrib_flutter_ratio"] < 2
            or coupled["free_radius_stiffness_spearman_r"] >= 0
        ):
            raise ValueError(f"{scene} fails the measured stiffness or flutter target")
        styles = measurements["styles"]
        if any(styles[s]["counts"][LEAF_MIDRIB_AND_VEIN] for s in STYLES[-2:]):
            raise ValueError(f"{scene} emits ink for a disabled vein role")
        if any(styles[STYLES[-1]]["violations"].values()):
            raise ValueError(f"{scene} impasto exceeds a bound")
    with Image.open(OUT / "botanical_iter3_wind_and_npr_showcase.gif") as gif:
        if gif.n_frames != 24 or gif.info["loop"] != 0:
            raise ValueError("Invalid botanical showcase loop")
        for frame in range(gif.n_frames):
            gif.seek(frame)
            gif.load()
    return {
        "species": len(SPECIES),
        "physics_frames_per_rig": 16,
        "temporal_pairs_per_species": 12,
        "showcase_frames": 24,
    }
