"""Reproduce the calibrated GPU gallery, held-out role audit and paired orbit benchmark."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
import torch

from brep_unified.role_driven_npr import (
    ROLE_NPR_PRESETS,
    barrier_geometry,
    barrier_excess,
    build_dynamic_contour_splats,
    calibrate_texture_gate,
    curved_samples,
    shade_role_surface,
    stylize_role_driven_npr,
    compute_voxel_light_field_gpu,
)
from brep_unified.schema_and_io import ROOT, ROLES, load_brep_graph, load_gaussian_ply
from brep_unified.scene_loader import load_scene_bundle, rasterizer_for_view
from brep_unified.unified_clamping import load_anchor_bundle, spread
from brep_unified.edge_roles import project
from brep_unified.line_asset_refiner import load_line_assets
from scripts.run_opt_iter1_line_assets import SCENES, asset_path

OUT = ROOT / "outputs/line_opt/iter2"
CACHE = ROOT / ".cache/role_npr"
STYLES = list(ROLE_NPR_PRESETS)
AUDIT = ["scan24", "drums", "brassica", "rubber_tree"]
MOVIE = {"scan24": 0, "scan65": 2, "brassica": 1, "cotton_rose": 1}


@torch.no_grad()
def render(cloud, v, bg):
    def gpu(x):
        return torch.as_tensor(np.ascontiguousarray(x), device="cuda", dtype=torch.float32)

    raster = rasterizer_for_view(v, bg)
    xyz = gpu(cloud.means)
    args = dict(
        means3D=xyz,
        means2D=torch.zeros_like(xyz),
        shs=gpu(cloud.shs),
        opacities=gpu(cloud.opacities.reshape(-1, 1)),
        scales=gpu(cloud.scales),
        rotations=gpu(cloud.quats_wxyz),
    )
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    out = raster(**args)
    end.record()
    end.synchronize()
    return (
        out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy(),
        out[4][0].cpu().numpy(),
        out[3][0].cpu().numpy(),
        start.elapsed_time(end),
    )


def image(rgb):
    return Image.fromarray(np.uint8(np.clip(rgb * 255 + 0.5, 0, 255)))


def orbit(view, phase, distance):
    # A closed local orbit stays within the observed arc of forward-facing captures.
    target = view.cam_center + distance * view.c2w[:3, 2]
    yaw = Rotation.from_rotvec(view.c2w[:3, 1] * np.deg2rad(12) * np.sin(phase))
    pitch = Rotation.from_rotvec(view.c2w[:3, 0] * np.deg2rad(3) * (1 - np.cos(phase)))
    rot = (yaw * pitch).as_matrix()
    pose = view.c2w.copy()
    pose[:3, :3] = rot @ view.c2w[:3, :3]
    pose[:3, 3] = target + rot @ (view.cam_center - target)
    return replace(view, c2w=pose, w2c=np.linalg.inv(pose), cam_center=pose[:3, 3])


def turntable_axis(views):
    # The common vertical is perpendicular to camera-right at every azimuth.
    rights = np.stack([v.c2w[:3, 0] for v in views])
    up = np.linalg.svd(rights)[2][-1]
    directions = np.stack([v.c2w[:3, 2] for v in views])
    projectors = np.eye(3) - directions[:, :, None] * directions[:, None, :]
    rays = np.einsum("nij,nj->ni", projectors, [v.cam_center for v in views])
    pivot = np.linalg.lstsq(projectors.reshape(-1, 3), rays.ravel(), rcond=None)[0]
    return pivot, up


def turntable(view, phase, pivot, up):
    rotation = Rotation.from_rotvec(up * phase).as_matrix()
    pose = view.c2w.copy()
    pose[:3, :3] = rotation @ view.c2w[:3, :3]
    pose[:3, 3] = pivot + rotation @ (view.cam_center - pivot)
    return replace(view, c2w=pose, w2c=np.linalg.inv(pose), cam_center=pose[:3, 3])


def canny(base, valid, ink, object_rgb):
    """Choose a Canny threshold and rank its distance bands for exact coverage."""
    target = int(ink.sum())
    gray = cv2.cvtColor(np.uint8(base * 255), cv2.COLOR_RGB2GRAY)
    lo, hi = 0, 1020
    while hi - lo > 1:
        cut = (lo + hi) // 2
        edges = cv2.Canny(gray, cut * 0.4, cut, L2gradient=True) > 0
        if (edges & valid).sum() > target:
            lo = cut
        else:
            hi = cut
    edges = cv2.Canny(gray, lo * 0.4, lo, L2gradient=True)
    distance = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 5)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    rank = distance - 0.2 * grad / (1 + grad)
    ids = np.flatnonzero(valid)
    mask = np.zeros(valid.shape, bool)
    if target:
        mask.flat[ids[np.argpartition(rank.flat[ids], target - 1)[:target]]] = True
    rgb = base.copy()
    pigment = np.array(ROLE_NPR_PRESETS[STYLES[0]].roles[ROLES[0]].color_rgb)
    # Transfer the marginal ink contrast only. Canny independently places every pixel.
    positions = np.flatnonzero(mask)
    order = positions[np.argsort(rank.flat[positions], kind="stable")]
    contrast = np.sort((base[ink] - object_rgb[ink]).mean(1))[::-1]
    values = base.reshape(-1, 3)[order]
    strength = np.clip(contrast / np.maximum((values - pigment).mean(1), 1e-6), 0, 1)
    rgb.reshape(-1, 3)[order] = values + strength[:, None] * (pigment - values)
    return rgb, mask


def warp(a, b):
    va, da, valid, methods = a
    vb, db, vbmask, targets = b
    y, x = np.nonzero(valid)
    pos = np.stack([(x - va.cx) / va.fx, (y - va.cy) / va.fy, np.ones(len(x))], 1) * da[y, x, None]
    uv, z = project(pos @ va.c2w[:3, :3].T + va.cam_center, vb)
    ix, iy = np.rint(uv).astype(int).T
    keep = (z > 0) & (ix >= 0) & (iy >= 0) & (ix < vb.width) & (iy < vb.height)
    x, y, ix, iy, z = [v[keep] for v in (x, y, ix, iy, z)]
    keep = vbmask[iy, ix] & (abs(db[iy, ix] - z) < 0.015 * z)
    x, y, ix, iy = [v[keep] for v in (x, y, ix, iy)]
    scores = {}
    for method, (rgb, mask) in methods.items():
        ref, ink = targets[method]
        diff = rgb[y, x] - ref[iy, ix]
        a, b = mask[y, x], ink[iy, ix]
        scores[method] = dict(
            l1=float(abs(diff).sum(dtype=float)),
            sse=float((diff**2).sum(dtype=float)),
            intersection=int((a & b).sum()),
            union=int((a | b).sum()),
            pixels=len(x),
        )
    return scores


def scores(pairs):
    result = {}
    for method in pairs[0]:
        s = {k: sum(p[method][k] for p in pairs) for k in pairs[0][method]}
        n = 3 * s["pixels"]
        result[method] = dict(
            warped_rgb_l1=s["l1"] / n,
            warped_psnr_db=-10 * np.log10(s["sse"] / n),
            warped_ink_iou=s["intersection"] / max(1, s["union"]),
            **s,
        )
    return result


def bleed(cloud, curves, bundle):
    geom = barrier_geometry(cloud, curves)
    a = bundle.anchors
    mask = a.radial_mask

    def record(excess):
        return dict(
            rows=len(excess),
            violations=int((excess > 1e-7).sum()),
            percent=100 * int((excess > 1e-7).sum()) / max(1, len(excess)),
            max_excess=float(excess.max(initial=0)),
        )

    return dict(
        barrier_curves=sum(c.physical_role in ROLES[:2] for c in curves),
        barriers=record(
            barrier_excess(cloud, geom, bundle.kappa)[0] if geom is not None else np.empty(0)
        ),
        stem=record(
            spread(cloud, a.indices[mask], a.inward_normal_3d[mask]) - bundle.kappa * a.d_perp[mask]
        ),
    )


def evaluate(scene):
    d = CACHE / scene
    d.mkdir(parents=True, exist_ok=True)
    b = load_scene_bundle(scene, 8, 1)
    v = b.eval_views[0]
    g = load_brep_graph(ROOT / ".cache/iter2" / f"{scene}.graph.npz")
    bundle = load_anchor_bundle(ROOT / ".cache/iter2" / f"{scene}.anchors.npz")
    c = load_gaussian_ply(ROOT / "outputs/iter2/clamped_plys" / f"{scene}_unified_clamped.ply")
    curves, j, _ = load_line_assets(asset_path(scene))
    light = compute_voxel_light_field_gpu(c)
    samples = curved_samples(c, g)
    record = dict(camera=v.view_name, base_splat_count=len(c.means), curved_samples=len(samples[0]))
    rgb, _, _, _ = render(b.cloud, v, v.bg_val)
    image(rgb).save(d / "input.png")

    def styled(base, style, view, overrides=None):
        full, counts = stylize_role_driven_npr(
            c,
            curves,
            j,
            g,
            bundle,
            calibrated,
            light,
            view,
            role_overrides=overrides,
            samples=samples,
            surface_depth=view.front_depth,
            shaded=base,
            return_counts=True,
        )
        return render(full, view, ROLE_NPR_PRESETS[style].background), counts

    for i, style in enumerate(STYLES):
        print(scene, style, flush=True)
        base = shade_role_surface(c, curves, bundle, style, light)
        if i == 3:
            record["impasto"] = bleed(base, curves, bundle)
        paper = ROLE_NPR_PRESETS[style].background
        raw, alpha, depth, _ = render(base, v, paper)
        view = replace(v, front_depth=np.where(alpha > 0.4, depth, 0))
        live = build_dynamic_contour_splats(base, g, style, view, samples, view.front_depth)
        reserve = sum(len(block.means) for block in live)
        calibrated = calibrate_texture_gate(curves, style, v, budget=min(73000, 74750 - reserve))
        record.setdefault("texture_min_arc_ratio", {})[style] = calibrated.roles[
            ROLES[-1]
        ].min_arc_ratio
        (rgb, _, _, _), counts = styled(base, style, view)
        image(rgb).save(d / f"style{i}.png")
        record.setdefault("style_counts", {})[style] = counts

        def mask_ink(rgb, base):
            return (base - rgb).mean(2) > 0.075

        if i == 0 and scene in AUDIT:
            image(raw).save(d / "stage0.png")
            prev = np.zeros(alpha.shape, bool)
            record["ablation"] = {}
            for k in range(1, 5):
                toggles = {r: n < k for n, r in enumerate(ROLES)}
                (layer, _, _, _), cnt = styled(base, style, view, toggles)
                mask = mask_ink(layer, raw)
                record["ablation"][ROLES[k - 1]] = dict(
                    added_splats=cnt[ROLES[k - 1]],
                    newly_inked_pixels=int((mask & ~prev).sum()),
                    lost_pixels=int((prev & ~mask).sum()),
                    total_inked_pixels=int(mask.sum()),
                    frame_pixels=mask.size,
                )
                image(layer).save(d / f"stage{k}.png")
                prev = mask
        benchmark = i == 0
        movie = MOVIE.get(scene) == i
        if not (benchmark or movie):
            continue
        depth_zone = depth[(alpha > 0.7) & (depth > 0) & np.isfinite(depth)]
        dist = np.median(depth_zone)
        pairs, times, nink = [], [], []
        frames = 24 if movie else 12
        circuit = movie and style == "botanical_scientific_plate"
        if circuit:
            pivot, up = turntable_axis(b.train_views)
        for t in range(frames):
            phase = t * 2 * np.pi / frames
            pose = turntable(v, phase, pivot, up) if circuit else orbit(v, phase, dist)
            raw, alpha, depth, _ = render(base, pose, paper)
            valid = (alpha > 0.7) & (depth > 0) & np.isfinite(depth)
            pose = replace(pose, front_depth=np.where(alpha > 0.4, depth, 0))
            (rgb, _, _, ms), cnt = styled(base, style, pose)
            if movie:
                image(rgb).save(d / f"frame{t:02}.png")
            if benchmark and t % (frames // 12) == 0:
                ink = mask_ink(rgb, raw) & valid
                baseline, mask = canny(raw, valid, ink, rgb)
                current = pose, depth, valid, {"object_space": (rgb, ink), "canny": (baseline, mask)}
                if times:
                    pairs.append(warp(prev_frame, current))
                else:
                    first = current
                prev_frame = current
                times.append(ms)
                nink.append(sum(cnt.values()))
        if benchmark:
            pairs.append(warp(prev_frame, first))
            record.update(
                temporal=scores(pairs),
                raster_ms_per_frame=float(np.mean(times)),
                raster_times_ms=times,
                fps=1000 / np.mean(times),
                orbit_ink_counts=nink,
                ink_splat_count=sum(counts.values()),
            )
    (d / "record.json").write_text(json.dumps(record, indent=2, allow_nan=False))


def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
    )


def board(scenes, files, headers, title, name, legend=False):
    w, h = 520, 424
    canvas = Image.new(
        "RGB",
        (155 + len(files) * (w + 8), 125 + len(scenes) * (h + 10) + (60 if legend else 0)),
        "#faf9f5",
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((23, 18), title, font=font(36, True), fill="#202a32")
    for col, label in enumerate(headers):
        draw.text((155 + col * (w + 8), 78), label, font=font(19, True), fill="#36454f")
    for row, scene in enumerate(scenes):
        y = 120 + row * (h + 10)
        draw.text(
            (16, y + h // 2), scene.replace("_", " ").title(), font=font(18, True), fill="#384650"
        )
        for col, file in enumerate(files):
            im = Image.open(CACHE / scene / file)
            im.thumbnail((w, h), Image.Resampling.LANCZOS)
            canvas.paste(im, (155 + col * (w + 8) + (w - im.width) // 2, y + (h - im.height) // 2))
    if legend:
        for i, (color, label) in enumerate(
            zip(
                ("#182033", "#354d78", "#3d424f", "#777f88"),
                ("Open trim rim", "Sharp crease edge", "Contour generator", "Surface vein"),
            )
        ):
            x, y = 160 + 470 * i, canvas.height - 42
            draw.line((x, y + 14, x + 64, y + 14), fill=color, width=6 - i)
            draw.text((x + 76, y), label, font=font(20), fill=color)
    canvas.save(OUT / name)


def figures():
    OUT.mkdir(parents=True, exist_ok=True)
    board(
        SCENES,
        ["input.png"] + [f"style{i}.png" for i in range(4)],
        [
            "Input 3DGS",
            "Technical pen",
            "Botanical plate",
            "Sumi-e  ·  0% veins",
            "Boundary-clamped impasto",
        ],
        "Object-space ink and pigment",
        "iter2_8scene_4style_role_npr_gallery.png",
    )
    board(
        AUDIT,
        ["input.png", "stage0.png", "stage1.png", "stage3.png", "stage4.png"],
        ["Input 3DGS", "Base shading", "+ Open trim rim", "+ Crease and contour", "+ Surface vein"],
        "Anatomy of the technical pen",
        "iter2_role_ablation_npr_matrix.png",
        True,
    )
    frames = []
    for t in range(24):
        grid = Image.new("RGB", (800, 790), "#f8f7f3")
        draw = ImageDraw.Draw(grid)
        for idx, (scene, style) in enumerate(MOVIE.items()):
            im = Image.open(CACHE / scene / f"frame{t:02}.png")
            im.thumbnail((396, 358), Image.Resampling.LANCZOS)
            x, y = 400 * (idx % 2), 395 * (idx // 2)
            grid.paste(im, (x + (400 - im.width) // 2, y + (358 - im.height) // 2))
            draw.text(
                (x + 10, y + 364),
                scene.replace("_", " ").title()
                + "   /   "
                + ["Technical pen", "Botanical plate", "Sumi-e"][style],
                fill="#35434a",
                font=font(17),
            )
        frames.append(grid)
    palette = Image.fromarray(np.vstack([np.asarray(f.resize((200, 198))) for f in frames])).quantize(
        colors=256
    )
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(
        OUT / "iter2_role_npr_turntable.gif",
        save_all=True,
        append_images=frames[1:],
        duration=90,
        loop=0,
    )
    report = dict(
        method=dict(
            orbit="12 equally spaced phases of a closed local 12-degree yaw / 6-degree pitch orbit; includes closing pair",
            turntable="24 frames. Full calibrated circuits for the two botanical captures and local orbits for the forward-facing scans.",
            reprojection="Common base median GS depth, alpha > 0.7, positive z, nearest pixel, relative depth agreement < 1.5%; pooled RGB in [0,1]",
            ink="Mean RGB darkening > 0.075 relative to the shared cel base. Canny distance bands ranked to identical foreground pixel count and assigned the same ranked contrast distribution, clipped at the rim pigment.",
            clamp="Directional sigma <= kappa times distance along the shortest displacement to every barrier segment, with a principal-radius broad phase; radial sigma <= kappa times positive tube clearance. Absolute tolerance 1e-7.",
            timing="CUDA event time around the full object-space Gaussian raster call. Excludes CPU stylization and upload.",
        ),
        scenes={s: json.loads((CACHE / s / "record.json").read_text()) for s in SCENES},
    )
    metrics = {"warped_rgb_l1": -1, "warped_ink_iou": 1, "warped_psnr_db": 1}
    wins = dict.fromkeys(metrics, 0)
    for scene, row in report["scenes"].items():
        row["line_asset_sha256"] = sha256(asset_path(scene).read_bytes()).hexdigest()
        measured = row["temporal"]
        row["object_space_wins"] = {
            metric: sign * (measured["object_space"][metric] - measured["canny"][metric]) > 0
            for metric, sign in metrics.items()
        }
        for metric in metrics:
            wins[metric] += row["object_space_wins"][metric]
        for stage in row.get("ablation", {}).values():
            stage["net_coverage_percentage_points"] = (
                100 * (stage["newly_inked_pixels"] - stage["lost_pixels"]) / stage["frame_pixels"]
            )
    report["wins_out_of_eight"] = wins
    report["gpu"] = torch.cuda.get_device_name(0)
    (OUT / "ITER2_ROLE_NPR_REPORT.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not args.figures_only:
        for scene in [args.scene] if args.scene else SCENES:
            evaluate(scene)
    if not args.scene:
        figures()
