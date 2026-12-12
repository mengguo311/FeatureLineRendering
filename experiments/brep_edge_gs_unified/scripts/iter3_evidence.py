"""Held-out Iteration 3 evidence using registered cameras and paired profiles."""

import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from brep_unified.schema_and_io import (
    PLANE,
    SHELL,
    RIM,
    CREASE,
    ROOT,
    load_gaussian_ply,
    save_gaussian_ply,
    load_brep_graph,
    require_camera_split,
)
from brep_unified.unified_clamping import certify_ply_constraints, load_anchor_bundle, audit
from brep_unified.scene_loader import render_gaussian_cloud_gpu as render, load_scene_bundle
from run_unified_iter2_fusion import quality, png, dump
from brep_unified.edge_roles import project
from brep_unified.unified_editor import (
    deform_shared_crease,
    evaluate_seam_integrity,
    bend_branch_and_canopy,
)
from brep_unified.baselines_and_ablations import intra_leaf_strain
from iter2_evidence import (
    optical_camera,
    zoom_metrics,
    target_boundary,
    subset,
    gap_mask,
    visible_trims,
    gradient,
)
from run_opt_iter3_brep_gaussians import OUT, CACHE, SCENES, paths, strict_counts

METHODS = ("raw", "v05", "v06")


def crop_targets(scene, bundle, graph, view, raw, depth):
    if bundle.stem_graph:
        # Repeat the exact Iteration 2 optical cameras and baseline entity sampling bands.
        old = json.loads((ROOT / "outputs/iter2/records" / f"{scene}_optical.json").read_text())
        rest = load_brep_graph(ROOT / ".cache/iter2" / f"{scene}.graph.npz")
        for tag, record in old.items():
            assert record["view"] == view.view_name
            target = subset(bundle.cloud, rest.entities[record["entity"]].gaussian_indices)
            yield tag, record["center"], lambda camera, z: target_boundary(target, camera, z)
        return
    role = CREASE if scene == "scan24" else RIM
    curves = [c for c in graph.curves if c.physical_role == role]
    if scene == "drums":
        # Restrict the optical target to a registered shell trim.
        from brep_unified.unified_clamping import shell_rings

        lines = [
            ring for e in graph.entities if e.archetype == SHELL for ring in shell_rings(e).values()
        ]
    else:
        lines = [c.points_3d for c in curves]
    edge = visible_trims(lines, view, depth)
    y, x = np.where(edge)
    interior = (x >= 32) & (x < view.width - 32) & (y >= 32) & (y < view.height - 32)
    x, y = x[interior], y[interior]
    if not len(x):
        raise ValueError(f"No visible {scene} trim")
    contrast = cv2.GaussianBlur(gradient(raw), (0, 0), 3)
    i = np.argmax(contrast[y, x])
    yield "crease" if role == CREASE else "rim", [int(x[i]), int(y[i])], lambda camera, z: visible_trims(
        lines, camera, z
    )


def edits(scene, b, g, c, a):
    if scene not in ("ficus", "cotton_rose", "rubber_tree", "scan24"):
        return None
    if scene == "scan24":
        candidates = [
            s
            for s in g.shared_creases
            if all(g.entities[i].archetype == PLANE for i in (s.entity_a, s.entity_b))
        ]
        train = b.train_views[0]

        def rank(s):
            uv, z = project(s.polyline_3d, train)
            x, y = uv.round().astype(int).T
            ok = (z > 0) & (x >= 0) & (y >= 0) & (x < train.width) & (y < train.height)
            return (
                s.length_world * (abs(z[ok] - train.front_depth[y[ok], x[ok]]) < 0.03 * z[ok]).mean()
                if ok.any()
                else 0.0
            )

        seam = max(candidates, key=rank)
        shift = -train.c2w[:3, 1] * 0.18 * seam.length_world
        op = deform_shared_crease(c, g, a, seam.crease_id, lambda x: np.broadcast_to(shift, x.shape))
    else:
        op = bend_branch_and_canopy(c, g, a, angle=28.0)
    certify_ply_constraints(op.cloud, op.bundle)
    op.cloud = load_gaussian_ply(save_gaussian_ply(CACHE / f"{scene}.edit.ply", op.cloud))
    result = dict(strict_violations=strict_counts(op.cloud, op.bundle), audit=audit(op.cloud, op.bundle))
    if scene == "scan24":
        owners = a.anchors.indices[np.isin(a.anchors.entity_id, [seam.entity_a, seam.entity_b])]
        result.update(evaluate_seam_integrity(op, c, b.eval_views, owners), crease_id=seam.crease_id)
    else:
        result.update(intra_leaf_strain(c, op.cloud, g, a), degrees=28, fork_gap=op.fork_gap)
    return result


def evaluate(scene):
    b = load_scene_bundle(scene, 1, 10000, original_train_rgb=True)
    require_camera_split(b.eval_views, "eval")
    data = json.loads((CACHE / f"{scene}.train.json").read_text())
    assert set(data["train"]).isdisjoint(v.view_name for v in b.eval_views)
    ply, anchor, graph = paths(scene)
    g, a = load_brep_graph(graph), load_anchor_bundle(anchor)
    raw_path = CACHE / f"{scene}.stock.ply" if data["folded_input_filter"] else b.source_ply
    data["raw_eval_ply"] = str(raw_path)
    clouds = [
        load_gaussian_ply(path)
        for path in (
            raw_path,
            ROOT / "outputs/iter2/clamped_plys" / f"{scene}_unified_clamped.ply",
            ply,
        )
    ]
    d = CACHE / scene
    d.mkdir(exist_ok=True)
    data["views"] = {}
    for v in b.eval_views:
        data["views"][v.view_name] = {
            key: quality(render(c, v)[0], v.rgb) for key, c in zip(METHODS, clouds)
        }
    data["quality"] = {
        key: {k: np.mean([m[key][k] for m in data["views"].values()]) for k in ("psnr", "ssim")}
        for key in METHODS
    }
    v = b.eval_views[0]
    raw, _, depth = render(clouds[0], v, return_depth=True)
    png(d / "raw.png", raw)
    png(d / "v06.png", render(clouds[2], v)[0])
    data["optical"] = {}
    for tag, center, boundary in crop_targets(scene, b, g, v, raw, depth):
        camera = optical_camera(v, *center)
        rgb, alpha, z = render(clouds[0], camera, return_depth=True)
        images = [(rgb, alpha)] + [render(c, camera) for c in clouds[1:]]
        values = zoom_metrics(images, bool(v.bg_val), boundary(camera, z))
        scores = {}
        for key, (im, al), m in zip(METHODS, images, values):
            png(d / f"{tag}_{key}.png", im)
            scores[key] = dict(m, gaps=int(gap_mask(alpha, al).sum()))
        delta = images[2][1] - images[1][1]
        # Symmetric color scale, neutral at zero. Cyan = less alpha, orange = more.
        bg = np.array([0.13, 0.16, 0.20])
        color = np.where(delta[..., None] < 0, [0.18, 0.86, 0.91], [1.0, 0.57, 0.20])
        png(d / f"{tag}_delta.png", bg + (color - bg) * np.minimum(abs(delta[..., None]) / 0.25, 1))
        data["optical"][tag] = dict(center=center, view=v.view_name, methods=scores)
    data["reference"] = b.reference_source
    data["edit"] = edits(scene, b, g, clouds[-1], a)
    dump(CACHE / f"{scene}.result.json", data)


def font(size, family="sans"):
    names = {
        "sans": "DejaVuSans",
        "bold": "DejaVuSans-Bold",
        "serif": "DejaVuSerif",
        "mono": "DejaVuSansMono",
    }
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + names[family] + ".ttf", size)


def plate(title, subtitle, headers, rows, width, height, left):
    paper = "#f5f3ed"
    image = Image.new(
        "RGB", (left + len(headers) * (width + 12) + 24, 158 + rows * (height + 12) + 24), paper
    )
    draw = ImageDraw.Draw(image)
    draw.text((30, 17), title, font=font(44, "serif"), fill="#142831")
    draw.text((32, 77), subtitle, font=font(17), fill="#46595e")
    draw.line((30, 111, image.width - 30, 111), fill="#a5b2af", width=1)
    for i, name in enumerate(headers):
        draw.text((left + i * (width + 12), 124), name, font=font(19, "bold"), fill="#173c43")
    return image, draw


def proof(records):
    targets = [
        ("scan24", "crease"),
        ("drums", "rim"),
        ("ficus", "bark"),
        ("ficus", "blade"),
        ("cotton_rose", "blade"),
        ("rubber_tree", "blade"),
    ]
    w, h, left = 343, 381, 156
    image, draw = plate(
        "Boundary profiles at 8× optical zoom",
        "Matched cameras and sampling bands   /   Cyan indicates lower v06 alpha, amber indicates higher alpha. Color saturates at |Δα| = 0.25.",
        [
            "Raw 3DGS",
            "v05-Fixed (main)",
            "v06-Fixed (role-differentiated)",
            "Alpha difference · v06 − v05",
        ],
        len(targets),
        w,
        h,
        left,
    )
    for row, (scene, tag) in enumerate(targets):
        y = 158 + row * (h + 12)
        values = records[scene]["optical"][tag]["methods"]
        draw.text((24, y + 10), scene.replace("_", " "), font=font(18, "bold"), fill="#162d32")
        draw.text((24, y + 38), tag, font=font(17), fill="#4b6368")
        draw.text(
            (24, y + 72), f"{values['raw']['paired_profiles']} profiles", font=font(15), fill="#4b6368"
        )
        for j, key in enumerate((*METHODS, "delta")):
            x = left + j * (w + 12)
            tile = Image.open(CACHE / scene / f"{tag}_{key}.png").resize(
                (w, w), Image.Resampling.LANCZOS
            )
            image.paste(tile, (x, y))
            if key != "delta":
                m = values[key]
                grad = m["superzoom8x_edge_grad_p90"]
                halo = 100 * m["soft_alpha_halo_fraction"]
                badge = (
                    f"P90 {grad:.3f}  {fmt(m['w_10_90_px'])} px  {halo:.1f}% halo  {m['gaps']} gaps"
                )
                draw.text((x, y + w + 6), badge, font=font(14, "mono"), fill="#173c43")
    image.save(OUT / "iter3_v05_vs_v06_brep_gaussians_8x_proof.png")


def hero(records):
    from run_opt_iter1_line_assets import line_panel

    scenes = ["scan24", "drums", "brassica", "cotton_rose"]
    w, h, left = 398, 315, 155
    image, draw = plate(
        "From physical curves to editable radiance",
        "Four registered scenes   /   Object-space line roles drive the NPR strokes and bound the Gaussian covariance at verified edges.",
        [
            "Input 3DGS",
            "Refined v06 line assets",
            "4-role object-space NPR",
            "v06 B-Rep-fixed 3DGS · 8× inset",
        ],
        len(scenes),
        w,
        h,
        left,
    )
    for row, scene in enumerate(scenes):
        d = CACHE / scene
        y = 158 + row * (h + 12)
        tag = next(iter(records[scene]["optical"])) if scene in ("scan24", "drums") else "blade"
        draw.text((24, y + 12), scene.replace("_", " "), font=font(19, "bold"), fill="#172f35")
        draw.text((24, y + 43), tag + " detail", font=font(15), fill="#56666a")
        with np.load(ROOT / ".cache/line_opt_iter1" / f"{scene}.npz", allow_pickle=False) as z:
            lines = Image.fromarray(line_panel(z["rgb"], z["refined"]))
        style = 1 if scene in ("brassica", "cotton_rose") else 0
        tiles = [
            Image.open(d / "raw.png"),
            lines,
            Image.open(ROOT / ".cache/role_npr" / scene / f"style{style}.png"),
            Image.open(d / "v06.png"),
        ]
        for j, tile in enumerate(tiles):
            x = left + j * (w + 12)
            original = tile.size
            tile = ImageOps.contain(tile, (w, h), method=Image.Resampling.LANCZOS)
            ox, oy = x + (w - tile.width) // 2, y + (h - tile.height) // 2
            image.paste(tile, (ox, oy))
            if j == 3:
                cx, cy = records[scene]["optical"][tag]["center"]
                sx, sy = tile.width / original[0], tile.height / original[1]
                draw.rectangle(
                    (ox + (cx - 32) * sx, oy + (cy - 32) * sy, ox + (cx + 32) * sx, oy + (cy + 32) * sy),
                    outline="#13aeab",
                    width=2,
                )
                inset = Image.open(d / f"{tag}_v06.png").resize((108, 108), Image.Resampling.LANCZOS)
                image.paste(ImageOps.expand(inset, 2, "#13aeab"), (x + w - 112, y + h - 112))
    from run_opt_iter1_line_assets import COLORS

    image = ImageOps.expand(image, border=(0, 0, 0, 36), fill="#f5f3ed")
    legend = ImageDraw.Draw(image)
    for j, (color, label) in enumerate(
        zip(COLORS, ("Open trim rim", "Sharp crease", "Contour generator", "In-surface texture / vein"))
    ):
        x, y = left + j * (w + 12), image.height - 32
        legend.rectangle((x, y + 5, x + 22, y + 11), fill=color)
        legend.text((x + 32, y), label, fill="#173c43", font=font(16))
    image.save(OUT / "line_npr_brep_gs_hero_teaser.png")


def fmt(value, places=2):
    return "—" if value is None else f"{value:.{places}f}"


def report():
    import hashlib
    from dataclasses import asdict
    from run_opt_iter3_brep_gaussians import CFG

    records = {s: json.loads((CACHE / f"{s}.result.json").read_text()) for s in SCENES}
    lines = [
        "# Iteration 3 · v06 B-Rep-fixed Gaussians",
        "",
        "Scores are means over the full registered held-out roster. Cotton rose and rubber tree use orbit references. Brassica uses canonical source-model renders.",
        "",
        "## Held-out quality",
        "",
        "| Scene | Views | Raw dB | v05 dB | v06 dB | Δ vs v05 | Δ vs raw | Raw SSIM | v05 SSIM | v06 SSIM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in records.items():
        p = [d["quality"][k]["psnr"] for k in METHODS]
        ss = [d["quality"][k]["ssim"] for k in METHODS]
        d["delta_psnr_db"] = dict(vs_raw=p[2]-p[0], vs_v05=p[2]-p[1])
        lines.append(
            "| "
            + " | ".join(
                [
                    s,
                    str(len(d["views"])),
                    *map(fmt, p),
                    f"{p[2]-p[1]:+.2f}",
                    f"{p[2]-p[0]:+.2f}",
                    *[fmt(v, 5) for v in ss],
                ]
            )
            + " |"
        )
    lines += [
        "",
        "## Row ownership and reload audit",
        "",
        "Frozen fractions use original row counts. For inputs with a filter_3D field, the comparison uses its equivalent stock SH3 encoding. Clamped counts include split children.",
        "",
        "| Scene | Frozen % | Rim | Crease | Stem | Halo attenuated | Curve violations | Tube violations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in records.items():
        from brep_unified.line_asset_refiner import load_line_assets

        ply, anchor, graph = paths(s)
        result_file = CACHE / f"{s}.result.json"
        if any(p.stat().st_mtime > result_file.stat().st_mtime for p in (ply, anchor, graph)):
            raise ValueError(f"Rerun held-out evaluation for the updated {s} assets")
        asset = OUT.parent / "iter1/assets" / f"{s}_v06_lines.npz"
        curves, junctions, metadata = load_line_assets(asset)
        assert set(metadata["train_views"]) <= set(d["train"])
        assert all(set(c.supporting_views) <= set(d["train"]) for c in curves)
        g = load_brep_graph(graph)
        known = set(map(tuple, junctions))
        snapped = {
            tuple(p)
            for e in g.entities
            if e.refined_boundary
            for p in e.boundary_loops_3d[0][:-1]
            if tuple(p) in known
        }
        d["boundary_fit"] = dict(
            exact_distinct_junctions=len(snapped),
            refined_entities=sum(e.refined_boundary for e in g.entities),
        )
        d["asset_train"] = metadata["train_views"]
        d["baseline_sha256"] = hashlib.sha256(
            (ROOT / "outputs/iter2/clamped_plys" / f"{s}_unified_clamped.ply").read_bytes()
        ).hexdigest()
        d["asset_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
        from plyfile import PlyData

        source = PlyData.read(d["raw_eval_ply"])["vertex"].data
        exported = PlyData.read(ply)["vertex"].data[: len(source)]
        identical = np.ones(len(source), bool)
        for field in exported.dtype.names:
            identical &= exported[field].view("u4") == source[field].view("u4")
        assert identical.sum() >= d["frozen"]
        d["byte_exact_rows"] = int(identical.sum())
        d["frozen_pct"] = float(100 * identical.mean())
        state = load_anchor_bundle(anchor).anchors
        d["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ply, anchor)}
        d["constrained"] = dict(
            curve=int(state.curve_anchored_mask.sum()), stem=int(state.radial_mask.sum())
        )
        assert not any(d["violations"].values())
        d["violation_pct"] = {key: 100*count/max(1,d["constrained"][key]) for key,count in d["violations"].items()}
        lines.append(
            f"| {s} | {d['frozen_pct']:.2f} | {d['rim']:,} | {d['crease']:,} | {d['stem']:,} | {d['clamping']['halo_attenuated_rows']:,} | 0 / {d['constrained']['curve']:,} | 0 / {d['constrained']['stem']:,} |"
        )
    lines += [
        "",
        "## Optical 8× profiles",
        "",
        "Each triplet is raw / v05 / v06. Widths use the common valid profiles across all three renders. Gaps count pixels below α = 0.15 in the eroded raw core.",
        "",
        "| Scene | Target | P90 gradient | Width (px) | Halo (%) | Gaps | Profiles |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s, d in records.items():
        for tag, o in d["optical"].items():
            ms = list(o["methods"].values())

            def triple(key, n, factor=1):
                return " / ".join(fmt(m[key] * factor if m[key] is not None else None, n) for m in ms)

            lines.append(
                f"| {s} | {tag} | {triple('superzoom8x_edge_grad_p90',4)} | {triple('w_10_90_px',2)} | {triple('soft_alpha_halo_fraction',2,100)} | {triple('gaps',0)} | {ms[0]['paired_profiles']} |"
            )
    lines += [
        "",
        "## Reloaded edit verification",
        "",
        "| Scene | Edit | Seam or fork gap | Crack pixels | Intra-leaf RMSE | Violations |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s, d in records.items():
        e = d["edit"]
        if e:
            gap = e.get("fork_gap", e.get("seam_gap_3d_max"))
            lines.append(
                f"| {s} | {'Facade lift' if s=='scan24' else '28° canopy bend'} | {gap:.5f} | {e.get('seam_crack_pixels_2d','—')} | {fmt(e.get('intra_leaf_strain_rmse'),6)} | {e['audit']} |"
            )
    dump(OUT / "ITER3_BREP_GAUSSIANS_REPORT.json", dict(config=asdict(CFG), scenes=records))
    (OUT / "ITER3_SUMMARY_TABLES.md").write_text("\n".join(lines) + "\n")
    proof(records)
    hero(records)
