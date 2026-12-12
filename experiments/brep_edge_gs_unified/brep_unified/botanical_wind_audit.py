"""Stock Gaussian wind renders and paired temporal measurements."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from .botanical_clamping import audit_botanical_dual_axis_cloud
from .botanical_npr import BOTANICAL_NPR_PRESETS, stylize_botanical_cloud_npr
from .cross_domain_npr import compute_voxel_light_field_gpu
from .schema_and_io import save_gaussian_ply, load_gaussian_ply, RIM, resolve_write_path
from .scene_loader import render_gaussian_cloud_gpu as raster
from .unified_clamping import spread

STYLES = tuple(BOTANICAL_NPR_PRESETS)


def save(path, rgb):
    Image.fromarray(np.uint8(np.clip(rgb, 0, 1) * 255 + 0.5)).save(path)


def temporal_frame(pose, view, light):
    import cv2
    from brep_unified.botanical_npr import _wash, botanical_ribbons
    from brep_unified.role_driven_npr import _join

    preset = BOTANICAL_NPR_PRESETS[STYLES[0]]
    base = _wash(pose.cloud, pose.bundle, preset, light)
    wash, alpha = raster(base, view, preset.background)
    ink = botanical_ribbons(pose.lines, preset, view, surface_alpha=alpha)
    styled = _join([base, *ink.values()])
    rgb = raster(styled, view, preset.background)[0]
    colors = np.ones_like(styled.means)
    colors[: len(base.means)] = 0
    mask = raster(styled, view, 0, colors)[0][:, :, 0] > 0.15
    photo = raster(pose.cloud, view)[0]
    gray = cv2.cvtColor(np.uint8(photo * 255), cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 60, 140) > 0
    baseline = wash.copy()
    baseline[canny] = preset.roles[RIM].color_rgb
    return (rgb, mask, baseline, canny, alpha, pose.cloud.means.copy())


def temporal_pair(prev, cur, pose, view):
    """Inverse-warp using foreground-normalized, visibility-weighted Gaussian flow."""
    import cv2
    from brep_unified.edge_roles import project

    uv0, z0 = project(prev[-1], view)
    uv1, z1 = project(cur[-1], view)
    disp = np.c_[uv0 - uv1, z0 - z1]
    scale = np.maximum(abs(disp).max(0), 1)
    image, alpha = raster(pose.cloud, view, 0, 0.5 + 0.5 * disp / scale)
    flow = (2 * image / np.maximum(alpha[:, :, None], 1e-5) - 1) * scale
    yy, xx = np.indices(alpha.shape)
    xy = (np.stack([xx, yy], axis=-1) + flow[:, :, :2]).astype("f")

    def warp(a):
        return cv2.remap(a.astype("f"), xy, None, cv2.INTER_LINEAR)

    keep = (alpha > 0.35) & (warp(prev[4]) > 0.35)
    results = {}
    for name, idx in (("botanical", 0), ("canny", 2)):
        error = (warp(prev[idx]) - cur[idx])[keep]
        ink = warp(prev[idx + 1]) > 0.5
        target = cur[idx + 1]
        results[name] = dict(
            warped_rgb_l1=float(abs(error).mean()),
            warped_psnr_db=float(-10 * np.log10(np.maximum((error**2).mean(), 1e-15))),
            warped_ink_iou=float((ink & target & keep).sum() / max(1, ((ink | target) & keep).sum())),
        )
    return results


def measure_wind(scene, cloud, graph, bundle, lines, view, directory, styles, showcase, hero=False):
    from time import perf_counter
    from scipy.stats import spearmanr
    from brep_unified.botanical_aeroelastic_wind import (
        build_botanical_wind_rig,
        step_botanical_aeroelastic_wind,
        step_legacy_global_pca_wind_baseline,
    )

    d = resolve_write_path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rig = build_botanical_wind_rig(cloud, graph, bundle, lines, "lively_gusty_breeze")
    light = compute_voxel_light_field_gpu(cloud)
    data = dict(wind={"legacy": [], "coupled": []}, temporal=[], styles=styles)
    prev = None
    radii = rig.tree.radii[rig.tree.primary].mean(1)
    ticks = set(range(0, 48, 3)) | set(range(0, 48, 4))
    if scene in showcase:
        ticks.update(range(0, 48, 2))
    for tick in sorted(ticks):
        phase = 2 * np.pi * tick / 48
        for method, fn in (
            ("legacy", step_legacy_global_pca_wind_baseline),
            ("coupled", step_botanical_aeroelastic_wind),
        ):
            if method == "legacy" and tick % 3:
                continue
            t = perf_counter()
            pose = fn(rig, phase)
            ms = (perf_counter() - t) * 1000
            if tick % 3 == 0:
                t = perf_counter()
                raster(pose.cloud, view)
                raster_ms = (perf_counter() - t) * 1000
                with TemporaryDirectory(dir=d) as temp:
                    reloaded = load_gaussian_ply(save_gaussian_ply(Path(temp) / "frame.ply", pose.cloud))
                    violations = audit_botanical_dual_axis_cloud(reloaded, pose.bundle)
                    ids, normal, cap = pose.bundle.additional_constraints[-1]
                    violations["posed_margin"] = int((spread(reloaded, ids, normal) > cap).sum())
                data["wind"][method].append(
                    dict(
                        pose.metrics,
                        wind_step_ms_per_frame=ms,
                        gpu_raster_ms_per_frame=raster_ms,
                        radius_stiffness_spearman_r=float(spearmanr(radii, pose.angles).statistic),
                        violations=violations,
                    )
                )
            if method == "coupled" and tick % 4 == 0:
                cur = temporal_frame(pose, view, light)
                if prev is not None:
                    data["temporal"].append(temporal_pair(prev, cur, pose, view))
                else:
                    first = cur
                prev = cur
                if tick == 44:
                    # Close the loop using the first pose as target.
                    from copy import copy

                    first_pose = copy(pose)
                    first_pose.cloud = initial_cloud
                    data["temporal"].append(temporal_pair(cur, first, first_pose, view))
                if tick == 0:
                    initial_cloud = pose.cloud
            if method == "coupled" and scene in showcase and tick % 2 == 0:
                name = showcase[scene]
                if name is None:
                    im = raster(pose.cloud, view)[0]
                else:
                    styled = stylize_botanical_cloud_npr(
                        pose.cloud, pose.graph, pose.bundle, pose.lines, name, light, view
                    )
                    im = raster(styled, view, BOTANICAL_NPR_PRESETS[name].background)[0]
                save(d / f"frame_{tick//2:02d}.png", im)
                if hero and tick == 12:
                    name = STYLES[1] if name is None else name
                    styled = stylize_botanical_cloud_npr(
                        pose.cloud, pose.graph, pose.bundle, pose.lines, name, light, view
                    )
                    save(
                        d / "hero_pose.png",
                        raster(styled, view, BOTANICAL_NPR_PRESETS[name].background)[0],
                    )
        if tick % 12 == 0:
            print(scene, tick, flush=True)
    (d / "wind.json").write_text(json.dumps(data, indent=2, allow_nan=False, default=float))
    return data
