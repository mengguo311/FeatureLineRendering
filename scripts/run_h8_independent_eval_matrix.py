#!/usr/bin/env python3
"""H8 paired study. Freeze calibration-only predictions for every scene before scoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_hybrid_3d_image_space_experiment import SCENES, METRICS, _predictions, _u8
from scripts.run_personalized_npr_showcase import (
    _build_equal_width_baseline_spec, _build_orbital_turntable_views,
)
from scripts.run_three_directions_experiment import UNSEEN_SCENE_CONFIGS
from vec_spline3d_universal import image_space_line_layer as layer, npr_layered_renderer as renderer
from vec_spline3d_universal.direct_radegs_builder import select_coverage_aware_build_views
from vec_spline3d_universal.multimodal_data import DEFAULT_RADEGS_CACHE_ROOT
from vec_spline3d_universal.npr_style_spec import get_npr_style_preset
from vec_spline3d_universal.render_eval import score_projected_edges, CHAMFER_CAP_PX
from vec_spline3d_universal.schema import (
    COLE_GRADES, CurveNetwork3D, _atomic_output, _atomic_save_npz, resolve_safe_path,
)

OUT = ROOT / "outputs/h8_independent_eval"
ART = Path("/home/u00134/.gemini/antigravity/brain/879bd51a-3371-416f-9545-fc0432c7b4ee/h8_eval")
DATA = Path("/mnt/hdd1/u00134/radegs_paper_reproduction_v01")
REG = DATA / "c2l50_multiview05_v01"
NERF = Path("/home/u00134/cglib/data/full")
REGISTERED = ("ficus", "scan24", "scan65")
ORBIT = ("lego", "scan24", "scan65")
AUDIT = (*ORBIT, "drums")
RAW, GATED, H7 = "raw_2d_c2l50_rgb", "fg_gated_soft_ink_only", "hybrid_h7_full"
VARIANTS = ("full_3d_p0_p3", "backbone_g1_g2_only", RAW, GATED, "hybrid_discrete_no_soft",
            H7, "hybrid_h8a_competitive", "hybrid_h8a_verified")
TEMP = (RAW, "fg_gated_soft_ink_notemp", "fg_gated_soft_ink_warped", H7)
TEST = ("test_r_1", "test_r_79", "test_r_14", "test_r_99", "test_r_7")


def output(name):
    return resolve_safe_path(OUT / name, [OUT])


def read_json(path):
    return json.loads(resolve_safe_path(path).read_text())


def write_json(name, obj):
    with _atomic_output(output(name)) as f:
        f.write(json.dumps(obj, allow_nan=False, indent=2).encode())


def save_image(name, array):
    with _atomic_output(output(name)) as f:
        Image.fromarray(array).save(f, format="PNG")


@dataclass(frozen=True)
class CalibrationOnly:
    view_name: str
    split: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    w2c: np.ndarray
    c2w: np.ndarray
    cam_center: np.ndarray

    @classmethod
    def from_pose(cls, v):
        return cls(v.view_name, "orbit", v.width, v.height, v.fx, v.fy, v.cx, v.cy,
                   v.w2c, v.c2w, v.cam_center)


def nerf_cameras(sc, split):
    tf = read_json(NERF / sc / ("transforms_" + split + ".json"))
    fx = 400. / math.tan(.5 * tf["camera_angle_x"])
    cameras = {}
    for frame in tf["frames"]:
        name = split + "_" + Path(frame["file_path"]).name
        pose = np.array(frame["transform_matrix"], float)
        pose[:3, 1:3] *= -1
        cameras[name] = dict(extrinsic=np.linalg.inv(pose), width=800, height=800,
                             fx=fx, fy=fx, cx=399.5, cy=399.5)
    return cameras


def calibration(sc, *, train_only=False):
    """Mirror direct_radegs_builder splits using metadata only. Never open an eval cache."""
    held = ("0012", "0036") if sc.startswith("scan") else TEST
    if sc in REGISTERED:
        reg = read_json(REG / "REGISTRY.json")["scenes"][sc]
        ply = reg["model"]
        held = tuple(reg["eval_views"])
        lookup = {c["view"]: c for c in reg["cameras"]}
    else:
        cfg = UNSEEN_SCENE_CONFIGS[sc]
        ply = cfg["ply"]
        if sc.startswith("scan"):
            lookup = {}
            for c in read_json(cfg["cameras_json"]):
                if c["img_name"].startswith("._"):
                    continue
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = c["rotation"], c["position"]
                w, h = c["width"] // 2, c["height"] // 2
                lookup[f"{int(c['img_name']):04d}"] = dict(
                    extrinsic=np.linalg.inv(pose), width=w, height=h, fx=c["fx"]/2,
                    fy=c["fy"]/2, cx=(w-1)/2, cy=(h-1)/2)
        else:
            lookup = nerf_cameras(sc, "train")
    train = select_coverage_aware_build_views(lookup, set(held), 32 if sc.startswith("scan") else 36)
    if not train_only and not sc.startswith("scan"):
        test = nerf_cameras(sc, "test")
        if sc == "ficus":
            # Registry 'test' labels are the original validation poses.
            val = nerf_cameras(sc, "val")
            for k in held:
                np.testing.assert_allclose(lookup[k]["extrinsic"], val[k.replace("test_", "val_")]["extrinsic"],
                                           atol=1e-7)
                lookup["extra_" + k] = test[k]
        else:
            lookup.update(test)

    def camera(k, split):
        c = lookup[k]
        mat = np.asarray(c["extrinsic"], float)
        inv = np.linalg.inv(mat)
        return CalibrationOnly(k, split, c["width"], c["height"], c["fx"], c["fy"],
                               c["cx"], c["cy"], mat, inv, inv[:3, 3].copy())

    if train_only:
        return resolve_safe_path(ply), [camera(k, "train") for k in train]
    extra = tuple("extra_" + k for k in held) if sc == "ficus" else ()
    return (resolve_safe_path(ply), [camera(k, "train") for k in train],
            [camera(k, "test") for k in held + extra])


def setup(sc, device):
    cv2.setNumThreads(2)
    torch.cuda.set_device(device)
    resolve_safe_path(OUT).mkdir(parents=True, exist_ok=True)
    ply, train, cams = calibration(sc)
    net = CurveNetwork3D.load_package(resolve_safe_path(ROOT / f"outputs/cole_2008_graded_{sc}/graded_network"))
    cfg = layer.ImageSpaceLineConfig()
    if hasattr(cfg, "selection_mode"):  # absent from the archived H7 dataclass
        cfg = replace(cfg, selection_mode="h7")
    sess = renderer.PersonalizedNPRSceneSession(
        net, ply, train, device, hybrid_image_space=True,
        image_space_config=cfg)
    return net, sess, train, cams


def soft_gate(res, geom):
    return cv2.GaussianBlur((res.fg_core_mask & (geom.alpha > .48)).astype(np.float32), (0, 0), .7)


def freeze_orbit(sc, device):
    _, sess, train, cams = setup(sc, device)
    views = [CalibrationOnly.from_pose(v) for v in
             _build_orbital_turntable_views(cams[0], train, sess.net, 36, 36.)]
    spec = _build_equal_width_baseline_spec()
    static = {c.chain_id for c in sess.chains}
    sess.enable_temporal_stabilization(True)
    alphas = []
    for i, cam in enumerate(views[-4:] + views, -4):
        print(sc, "orbit", i, flush=True)
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        # Capture the raw detector output before EMA, gating or backbone attenuation.
        raw = []
        original = layer._surface_ink

        def capture(*args):
            result = original(*args)
            raw.append(result[0])
            return result

        with patch.object(layer, "_surface_ink", capture):
            image, plan = sess.render_view(cam, spec, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
        if i < 0:
            continue
        res = sess.get_image_space_layer(cam, geom, rgb)
        gate = soft_gate(res, geom)
        # H7 stores the blended response before applying any coverage suppression.
        soft = [raw[0], raw[0] * gate, sess._temporal_state.prev_soft_ink * gate]
        masks = np.stack([*(s >= .24 for s in soft), _predictions(res)["hybrid_all_layers"]])
        gray = np.stack([*(_u8(1.-s) for s in soft), _u8(image.mean(axis=2))])
        samples = defaultdict(list)
        for ribs in plan.ribbons_by_category.values():
            for r in ribs:
                if r.chain_id in static and not r.role.startswith("IMAGE_SPACE_"):
                    samples[str(r.chain_id)].append(r.alpha)
        alphas.append({k: float(np.concatenate(v).mean()) for k, v in samples.items()})
        with _atomic_output(output(f"{sc}_orbit_{i}.npz")) as f:
            np.savez(f, masks=masks, gray=gray, depth=geom.depth, core=res.fg_core_mask,
                     w2c=cam.w2c, intrinsics=[cam.fx, cam.fy, cam.cx, cam.cy])
    write_json(sc + "_chains.json", alphas)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def freeze_clean(sc, device):
    """Run only in a separate Python process importing the archived ec8b3db sources."""
    if hasattr(layer.ImageSpaceLineConfig(), "selection_mode"):
        raise RuntimeError("Expected pristine H7 imports")
    _, sess, _, cams = setup(sc, device)
    hashes = {}
    for cam in cams:
        if cam.view_name.startswith("extra_"):
            continue
        print("ec8b3db", sc, cam.view_name, flush=True)
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        res = sess.get_image_space_layer(cam, geom, rgb)
        hashes[cam.view_name] = {k: digest(m) for k, m in _predictions(res).items()}
    write_json(sc + "_ec8b3db.json", hashes)


def clean_process(scenes, device):
    import subprocess
    import tempfile
    # Isolate the baseline without checking out or modifying any working-tree file.
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", "ec8b3db", "scripts", "vec_spline3d_universal"],
            cwd=ROOT, text=True)
        for rel in files.splitlines():
            if rel.endswith(".py"):
                dest = resolve_safe_path(Path(tmp) / rel, [Path(tmp)])
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(subprocess.check_output(["git", "show", "ec8b3db:" + rel], cwd=ROOT))
        code = ("import sys,runpy;sys.path[:0]=sys.argv[1:3];"
                "m=runpy.run_path(sys.argv[3]);"
                "[m['freeze_clean'](s,m['torch'].device(sys.argv[4])) for s in sys.argv[5:]]")
        subprocess.run([sys.executable, "-c", code, tmp, str(ROOT), str(Path(__file__).resolve()),
                        str(device), *scenes], check=True)


def drums_sources(sess, cam, geom, res):
    """Replay static projection by grade. Keep dynamic horizons from the original joint pass."""
    shape = geom.depth.shape
    sources = {}
    for i, grade in enumerate(COLE_GRADES[:2], 1):
        bank = sess._drawable_backbone
        selected = replace(bank, curves={k: v for k, v in bank.curves.items()
                                         if k not in sess._hidden_creases and layer._grade(v) == grade})
        with patch.object(sess.hr, "extract_dynamic_horizon_gaussians", return_value=(None, [])):
            lines = layer.project_3d_backbone_polylines(
                sess.net, sess.hr, cam, geom, sess.device, sess.image_space_config, selected_backbone=selected)
        sources[f"static_g{i}"] = layer._raster_depth(lines, shape)[0]
    lines = []
    for prim in sess._is_horizons:
        uv, z, inside = layer._project_curve(prim, cam, sess.hr.p_med)
        lines.extend((uv[r], z[r]) for r in layer._runs(inside))
    sources["dynamic_horizon"] = layer._raster_depth(lines, shape)[0]
    np.testing.assert_array_equal(np.logical_or.reduce(list(sources.values())), res.backbone_cov_mask)
    for cat in ("IS_DEPTH_GEOM", "IS_FLOW_APPEARANCE", "IS_SPECULAR_ACCENT"):
        sources[cat.lower()] = layer.rasterize_image_space_strokes_mask(
            [s for s in res.strokes if s.layer == cat], *shape)
    sources["soft_detail_ink"] = res.soft_detail_ink >= .24
    np.testing.assert_array_equal(np.logical_or.reduce(list(sources.values())),
                                  _predictions(res)["hybrid_all_layers"])
    return sources


def export_pair(sc, cam, sess, geom, rgb):
    for spec in (get_npr_style_preset("arch_pen_wash"), _build_equal_width_baseline_spec()):
        prefix = sc + "_" + spec.name
        image, plan = sess.render_view(cam, spec, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
        save_image(prefix + ".png", _u8(image))
        white = renderer.render_personalized_npr_from_plan(np.ones_like(image), plan, sess.cues.p_med,
                                                          supersample=2)
        save_image(prefix + "_ink.png", _u8(white))
        renderer.export_layered_npr_svg(output(prefix + ".svg"), plan, spec, allowed_root=OUT)
        ribs = [r for group in plan.ribbons_by_category.values() for r in group] + plan.glint_ribbons
        hidden = defaultdict(int)
        for r in ribs:
            if not r.rasterize and len(r.uv) >= 2:
                hidden[r.role] += 1
        write_json(prefix + "_hidden.json", hidden)


def freeze_stills(sc, device):
    net, sess, train, cams = setup(sc, device)
    full_hr = copy(sess.hr)
    full_hr.bind_network(net)
    hashes = {}
    for i, cam in enumerate(cams):
        print("matrix", sc, cam.view_name, flush=True)
        sess.image_space_config = layer.ImageSpaceLineConfig(selection_mode="h7")
        geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
        shape = geom.depth.shape
        lines = layer.project_3d_backbone_polylines(
            net, full_hr, cam, geom, device, sess.image_space_config, selected_backbone=net)
        masks = {VARIANTS[0]: layer._raster_depth(lines, shape)[0]}
        v, u = np.indices(shape, dtype=np.float32)
        boundary = layer._get_c2l50_boundary(sess.image_space_config.c2l_code_dir)
        # Detector depends only on SH RGB. Reuse these identical fields in each mode.
        fields = layer._surface_ink(boundary, np.clip(rgb, 0., 1.).astype(np.float32), u, v)
        masks[RAW] = fields[0] >= .24
        with patch.object(layer, "_surface_ink", lambda *_: fields):
            res = sess.get_image_space_layer(cam, geom, rgb)
            h7 = _predictions(res)
            hashes[cam.view_name] = {k: digest(m) for k, m in h7.items()}
            masks[H7] = h7["hybrid_all_layers"]
            masks[VARIANTS[1]] = res.backbone_cov_mask
            masks[GATED] = fields[0] * soft_gate(res, geom) >= .24
            masks[VARIANTS[4]] = res.backbone_cov_mask | layer.rasterize_image_space_strokes_mask(
                res.strokes, *shape)
            sources = drums_sources(sess, cam, geom, res) if sc == "drums" else {}
            if i == 0 and sc in AUDIT:
                export_pair(sc, cam, sess, geom, rgb)
            for mode in ("competitive", "verified"):
                sess.image_space_config = replace(sess.image_space_config, selection_mode=mode)
                alt = sess.get_image_space_layer(cam, geom, rgb)
                np.testing.assert_array_equal(alt.fg_core_mask, res.fg_core_mask)
                masks["hybrid_h8a_" + mode] = _predictions(alt)["hybrid_all_layers"]
        _atomic_save_npz(output(f"{sc}_{cam.view_name}.npz"), core=res.fg_core_mask, **masks, **sources)
    write_json(sc + "_hashes.json", hashes)


def profile(sc, device, repeats=3):
    """Inclusive synchronized timings. Keep detector work and residual wait separate."""
    _, sess, _, cams = setup(sc, device)
    cam = cams[0]
    spec = get_npr_style_preset("arch_pen_wash")
    rows = []
    for iteration in range(repeats + 1):
        print(sc, "latency", iteration, flush=True)
        row = defaultdict(float)

        def tick():
            torch.cuda.synchronize(device)
            return time.perf_counter()

        def timed(key, fn):
            def call(*args, **kwargs):
                t = tick()
                result = fn(*args, **kwargs)
                row[key] += 1000. * (tick() - t)
                return result
            return call

        submit = layer._DETAIL_WORKER.submit

        def measured_submit(*args, **kwargs):
            future = submit(*args, **kwargs)
            future.result = timed("surface_ink_wait", future.result)
            return future

        with ExitStack() as stack:
            for module, names in (
                (sess, ("prepare_view_buffers", "_view_weights")),
                (renderer, ("project_3d_backbone_polylines", "extract_depth_coupled_image_space_lines", "background_creases_in_view",
                            "evaluate_view_stroke_plan", "render_personalized_npr_from_plan",
                            "render_surface_underpainting", "export_layered_npr_svg")),
                (layer, ("_core", "_joint_bilateral", "_appearance_response", "_chains",
                         "fuse_image_space_endpoints_to_3d_backbone", "_surface_ink")),
            ):
                for name in names:
                    row[name] = 0.
                    stack.enter_context(patch.object(module, name, timed(name, getattr(module, name))))
            stack.enter_context(patch.object(layer._DETAIL_WORKER, "submit", measured_submit))
            t = tick()
            geom, rgb = sess.prepare_view_buffers(cam, bg_val=.97)
            image, plan = sess.render_view(cam, spec, geom_buf=geom, sh_rgb_buf=rgb, supersample=2)
            row["through_png_array"] = (tick() - t) * 1000
            renderer.export_layered_npr_svg(output(sc + "_profile.svg"), plan, spec, allowed_root=OUT)
            row["end_to_end"] = (tick() - t) * 1000
        v, u = np.indices(geom.depth.shape, dtype=np.float32)
        boundary = layer._get_c2l50_boundary(sess.image_space_config.c2l_code_dir)
        timed("surface_ink_standalone", layer._surface_ink)(boundary, np.clip(rgb, 0., 1.), u, v)
        if iteration:
            rows.append(dict(row))
    write_json(sc + "_profile.json", dict(
        runs_ms=rows, median_ms={k: float(np.median([r[k] for r in rows])) for k in rows[0]},
        gpu=torch.cuda.get_device_name(device), opencv_threads=cv2.getNumThreads(),
        torch_threads=torch.get_num_threads()))


def agreement(pred, ref):
    """1.5 px on a square pixel grid is precisely the 3x3 neighborhood."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    kernel = np.ones((3, 3), np.uint8)

    def hit(a, b):
        return int((a & cv2.dilate(b.astype(np.uint8), kernel).astype(bool)).sum())

    n, m = int(pred.sum()), int(ref.sum())
    p, r = hit(pred, ref) / max(n, 1), hit(ref, pred) / max(m, 1)
    f = 2*p*r / (p+r) if p+r else 0.
    return dict(predicted=n, reference=m, precision=p, recall=r, f1=f, iou=f/(2-f),
                exact_iou=float((pred & ref).sum()) / max(1, int((pred | ref).sum())))


def warped_consistency(prev, curr, old_depth, depth, old_cam, cam, return_diff=False):
    """Inverse sample previous mask in current coordinates on mutually visible surfaces."""
    v, u = np.indices(depth.shape, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > .15)
    src = np.where(np.isfinite(old_depth), old_depth, 0.).astype(np.float32)
    state = layer.TemporalImageSpaceState()
    state.prev_view, state.prev_depth = old_cam, src
    keep, x, y = layer._warp_previous(state, cam, np.where(valid, depth, 0.).astype(np.float32), valid, u, v)
    old = cv2.remap(prev.astype(np.uint8), x, y, cv2.INTER_NEAREST).astype(bool) & keep
    now = curr & keep
    row = agreement(now, old)
    row["valid_pixels"] = int(keep.sum())
    row["total_current_edges"] = int(curr.sum())
    if return_diff:
        diff = np.full((*depth.shape, 3), 247, np.uint8)
        diff[now & old] = (158, 172, 179)
        diff[now & ~old] = (214, 47, 34)
        diff[old & ~now] = (17, 100, 189)
        return row, diff
    return row


def orbit_frame(sc, i):
    with np.load(output(f"{sc}_orbit_{i}.npz"), allow_pickle=False) as f:
        depth, w2c = f["depth"], f["w2c"]
        inv = np.linalg.inv(w2c)
        cam = CalibrationOnly(str(i), "orbit", *depth.shape[::-1], *f["intrinsics"], w2c, inv, inv[:3, 3])
        return cam, depth, f["masks"], f["gray"], f["core"]


def temporal(sc):
    chains = read_json(output(sc + "_chains.json"))
    prev = orbit_frame(sc, 35)
    result, panels = {}, []
    rows = {k: [] for k in TEMP}
    for i in range(36):
        current = orbit_frame(sc, i)
        cam, depth, masks, gray, core = current
        far = distance_transform_edt(~core) > 4
        for j, key in enumerate(TEMP):
            row, diff = warped_consistency(prev[2][j], masks[j], prev[1], depth, prev[0], cam, True)
            row["rgb_diff"] = float(cv2.absdiff(gray[j], prev[3][j]).mean()/255.)
            row["binary_diff"] = float((masks[j] ^ prev[2][j]).mean())
            row["distant"] = int((masks[j] & far).sum())
            if key == H7:
                a, b = chains[i-1], chains[i]
                union = a.keys() | b.keys()
                row["3d_chain_jaccard"] = len(a.keys() & b.keys()) / len(union) if union else 1.
                row["3d_static_pops_per_frame"] = sum(abs(a.get(k, 0.)-b.get(k, 0.)) > .25 for k in union)
            rows[key].append(row)
            if i == 0 and j != 2:
                panels.append((gray[j], diff))
        prev = current
    for key, series in rows.items():
        result[key] = {"mean_" + k: float(np.mean([r[k] for r in series])) for k in series[0]}
        result[key]["mean_frame_rgb_diff"] = result[key].pop("mean_rgb_diff")
        result[key].update(transitions_ending_at_frame=series, loop_seam_rgb_diff=series[0]["rgb_diff"],
                           interior_median_rgb_diff=float(np.median([r["rgb_diff"] for r in series[1:]])))
    return result, panels


def svg_points(d):
    """Flatten the exporter's absolute M Q ... L Z outlines or simple M L paths."""
    import re
    tokens = re.findall(r"[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d)
    points = []
    i = 0
    while i < len(tokens):
        cmd = tokens[i]
        i += 1
        if cmd == "Z":
            break
        if cmd not in ("M", "L", "Q"):
            raise ValueError("Unsupported SVG command " + cmd)
        x, y = float(tokens[i]), float(tokens[i+1])
        i += 2
        if cmd == "Q":
            a, b = points[-1]
            c, e = float(tokens[i]), float(tokens[i+1])
            i += 2
            steps = max(2, math.ceil(math.sqrt(8 * math.hypot(a+c-2*x, b+e-2*y))))
            for j in range(1, steps):
                t = j / steps
                points.append(((1-t)**2*a + 2*t*(1-t)*x + t*t*c, (1-t)**2*b + 2*t*(1-t)*y + t*t*e))
            x, y = c, e
        points.append((x, y))
    return np.array(points)


def rasterize_svg(data, shape):
    """Rasterize our generated subset on white, with 12x local coverage sampling."""
    from PIL.ImageColor import getrgb
    root = ET.fromstring(data)
    h, w = shape
    if (int(root.get("height")), int(root.get("width"))) != shape:
        raise ValueError("SVG grid mismatch")
    canvas = np.full((h, w, 3), 255., np.float32)
    ss = 12
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag in ("svg", "rect", "g"):
            continue
        stroke = el.get("stroke", "none") != "none"
        mode = "stroke" if stroke else "fill"
        color = np.array(getrgb(el.get(mode, "black")), np.float32)
        opacity = float(el.get(mode+"-opacity", 1)) * float(el.get("opacity", 1))
        radius = float(el.get("r", 0))
        width = float(el.get("stroke-width", 1))
        if tag == "circle":
            pts = np.array([[float(el.get("cx")), float(el.get("cy"))]])
        elif tag == "path":
            pts = svg_points(el.get("d"))
        else:
            raise ValueError("Unsupported SVG element " + tag)
        margin = radius + width + 1
        x, y = np.maximum(0, np.floor(pts.min(0) - margin).astype(int))
        x1, y1 = np.minimum([w, h], np.ceil(pts.max(0) + margin).astype(int))
        if x >= x1 or y >= y1:
            continue
        coverage = np.zeros(((y1-y)*ss, (x1-x)*ss), np.uint8)
        p = np.rint((pts - [x, y])*ss - .5).astype(np.int32)
        if tag == "circle":
            cv2.circle(coverage, tuple(p[0]), round(radius*ss), 255, -1)
        elif stroke:
            cv2.polylines(coverage, [p], el.get("d").endswith("Z"), 255, max(1, round(width*ss)-1))
        else:
            cv2.fillPoly(coverage, [p], 255)
        a = cv2.resize(coverage, (x1-x, y1-y), interpolation=cv2.INTER_AREA)[..., None] * (opacity / 255.)
        tile = canvas[y:y1, x:x1]
        tile += a * (color - tile)
    return np.rint(canvas).astype(np.uint8)


def parity(sc, mask):
    import re
    results, panels = {}, []
    for style in ("arch_pen_wash", "baseline_equal_width"):
        prefix = sc + "_" + style
        data = output(prefix + ".svg").read_bytes()
        svg = rasterize_svg(data, mask.shape)
        save_image(prefix + "_svg.png", svg)
        with Image.open(output(prefix + "_ink.png")) as im:
            png = np.asarray(im.convert("RGB"))
        a, b = (im.mean(axis=2) <= 255 * .76 for im in (png, svg))
        groups = {}
        for g in re.finditer(rb'<g id="([^"]+)"(?: />|>.*?</g>)', data, re.S):
            groups[g[1].decode()] = dict(bytes=len(g[0]), paths=g[0].count(b"<path "),
                                         circles=g[0].count(b"<circle "))
        hidden = read_json(output(prefix + "_hidden.json"))
        results[style] = dict(png_vs_svg=agreement(a, b), png_vs_prediction=agreement(a, mask),
                              svg_vs_prediction=agreement(b, mask), svg_bytes=len(data), layers=groups,
                              other_bytes=len(data)-sum(g["bytes"] for g in groups.values()),
                              hidden_paths=sum(hidden.values()), hidden_by_role=hidden)
        diff = np.full_like(png, 255)
        diff[a & b], diff[a & ~b], diff[b & ~a] = (66, 77, 83), (223, 54, 35), (11, 90, 217)
        panels.append((png, svg, diff))
    return results, panels


DTU = DATA / "data/raw/dtu_original/DTU"
A, B, C, D = ("cached_c2l50", "orig_photo_c2l50", "orig_photo_non_c2l50_canny", "outer_silhouette_only")
ALPHA = "supplemental_photo_alpha_silhouette"
ORIGINS = ("static_g1", "static_g2", "dynamic_horizon", "is_depth_geom", "is_flow_appearance",
           "is_specular_accent", "soft_detail_ink")


def independent_canny(rgb):
    """Multi-scale hysteresis on the strongest Scharr vector among Lab and Rec.709 Y."""
    image = _u8(rgb)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2Lab)
    y = np.rint(image @ np.array([.2126, .7152, .0722])).astype(np.uint8)
    channels = np.dstack((lab, y))
    edges = np.zeros(y.shape, bool)
    for sigma in (.9, 1.8, 3.6):
        smooth = cv2.GaussianBlur(channels, (0, 0), sigma)
        dx, dy = [cv2.Scharr(smooth, cv2.CV_16S, i, 1-i) for i in (1, 0)]
        mag = np.hypot(dx.astype(np.float32), dy.astype(np.float32))
        idx = mag.argmax(2)[..., None]
        gx, gy = [np.take_along_axis(g, idx, 2)[..., 0].copy() for g in (dx, dy)]
        peak = mag.max(2)
        active = peak[peak >= 32]
        if active.size:
            high = max(64., .95 * float(np.percentile(active, 85)))
            edges |= cv2.Canny(gx, gy, .4*high, high, L2gradient=True) != 0
    return skeletonize(edges)


def outer(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, 1).astype(bool)


def photo(sc, cam):
    dtu = sc.startswith("scan")
    if dtu:
        path = DTU / sc / "images" / (cam.view_name + ".png")
    else:
        split = "val" if sc == "ficus" and not cam.view_name.startswith("extra_") else "test"
        path = NERF / sc / split / (cam.view_name.split("test_")[1] + ".png")
    with Image.open(resolve_safe_path(path)) as img:
        if "A" not in img.getbands():
            raise ValueError(f"Missing alpha in {path}")
        size = cam.width, cam.height
        if dtu:
            if img.size != (2*size[0], 2*size[1]):
                raise ValueError(f"Unexpected DTU grid {img.size}")
            rgb = np.asarray(img.convert("RGB").resize(size, Image.Resampling.BICUBIC), np.float32)/255.
            alpha = np.asarray(img.getchannel("A").resize(size, Image.Resampling.BOX)) >= 128
        else:
            if img.size != size:
                raise ValueError(f"Unexpected NeRF grid {img.size}")
            rgba = np.asarray(img.convert("RGBA"), np.float32)/255.
            a = rgba[..., 3:]
            rgb = np.rint(255. * (rgba[..., :3] * a + (1.-a))) / 255.
            alpha = a[..., 0] >= .5
    return rgb, alpha, str(path)


def cached(sc, name):
    if sc in REGISTERED:
        path = REG / "scenes" / sc / "detector" / (name + ".npz")
    else:
        path = DEFAULT_RADEGS_CACHE_ROOT / f"cache_{sc}_radegs_v1/eval_{name}_radegs_v2.npz"
    with np.load(resolve_safe_path(path), allow_pickle=False) as data:
        darkness = data["darkness"].astype(np.float32)
        return data["skeleton"].astype(bool) | (data["marked"].astype(bool) & (darkness > .22))


def original_detector(rgb):
    det = layer._get_c2l50_boundary(layer.ImageSpaceLineConfig().c2l_code_dir)
    fields = det.analyze(rgb, dict(scales=[1.4, 2.8, 5.6]))
    soft = np.maximum(fields["structural"], .5*fields["detail"])
    darkness = 1. - det.ink(soft, gain=1., sigma=.5)[..., 0]
    return skeletonize(darkness > .2) | (darkness > .22)


def split_counts(mask, alpha):
    return dict(total=int(mask.sum()), foreground=int((mask & alpha).sum()), empty=int((mask & ~alpha).sum()))


def drums_audit(masks, distant, alpha):
    bits = np.zeros_like(alpha, dtype=np.uint8)
    for i, name in enumerate(ORIGINS):
        bits |= ((masks[name] & distant).astype(np.uint8) << i)
    np.testing.assert_array_equal(bits > 0, distant & masks[H7])
    combinations = {}
    for b in np.unique(bits[bits > 0]):
        names = [s for i, s in enumerate(ORIGINS) if b & (1 << i)]
        combinations["+".join(names)] = split_counts(bits == b, alpha)
    return dict(union=split_counts(bits > 0, alpha), disjoint_combinations=combinations,
                inclusive={s: split_counts(masks[s] & distant, alpha) for s in ORIGINS})


def score_view(sc, cam):
    name = cam.view_name
    with np.load(output(f"{sc}_{name}.npz"), allow_pickle=False) as f:
        masks = dict(f)
    core = masks["core"]
    far = distance_transform_edt(~core) > 4.
    rgb, alpha, path = photo(sc, cam)
    refs = {B: original_detector(rgb), C: independent_canny(rgb),
            D: outer(core if sc.startswith("scan") else alpha), ALPHA: outer(alpha)}
    if not name.startswith("extra_"):
        refs[A] = cached(sc, name)
    scores = {}
    for tag, ref in refs.items():
        for roi in ((False, True) if tag in (B, C) else (False,)):
            target = ref & ~far if roi else ref
            dt = distance_transform_edt(~target)
            if tag == A:
                dt = dt.astype(np.float32)
            scores[tag + ("_roi" if roi else "")] = {
                k: score_projected_edges(masks[k] & ~far if roi else masks[k], target, dt)
                for k in VARIANTS}
    row = dict(photo=path, photo_sha256=digest(rgb), grid_hw=list(core.shape),
               foreground_alpha_pixels=int(alpha.sum()), core_pixels=int(core.sum()), scores=scores,
               distant={k: split_counts(masks[k] & far, alpha) for k in VARIANTS})
    if sc == "drums":
        row["audit"] = drums_audit(masks, far, alpha)
    return row


def inventory(sc, ply, train, cams):
    """Count additional calibrated files, distinguishing build exclusions from GS holdouts."""
    used = {v.view_name for v in train}
    primary = {v.view_name for v in cams if not v.view_name.startswith("extra_")}
    info = dict(ply=str(ply), training_cameras=sorted(used), primary=[v.view_name for v in cams
                if v.view_name in primary], cached_rgb="rendered, excluded from original-photo scoring")
    if sc.startswith("scan"):
        model = ply.parents[2]
        args = resolve_safe_path(model / "cfg_args").read_text()
        available = {f"{int(c['img_name']):04d}" for c in read_json(model / "cameras.json")
                     if c["img_name"].isdigit()}
        files = {p.stem for p in resolve_safe_path(DTU / sc / "images").glob("[0-9]*.png")}
        info.update(calibrated_files=len(files & available), checkpoint_eval_false="eval=False" in args,
                    additional_outside_build_and_primary=sorted((files & available) - used - primary),
                    gs_holdout="No confirmed GS holdout. DTU exclusion is from curve construction only.")
    else:
        available = set(nerf_cameras(sc, "test"))
        files = {"test_"+p.stem for p in resolve_safe_path(NERF / sc / "test").glob("r_*.png")}
        extra = (available & files) - (primary if sc != "ficus" else set())
        info.update(official_test_files=len(available & files), additional_test_count=len(extra),
                    additional_test=sorted(extra), primary_split="val" if sc == "ficus" else "test")
    return info


def verify_freeze():
    """Global barrier. Check required artifacts and baseline before any reference IO."""
    manifest = {}
    for sc in SCENES:
        _, _, cams = calibration(sc)
        hashes = read_json(output(sc + "_hashes.json"))
        clean = read_json(output(sc + "_ec8b3db.json"))
        for cam in cams:
            name = cam.view_name
            if not name.startswith("extra_") and hashes[name] != clean[name]:
                raise RuntimeError(f"H7 differs from ec8b3db for {sc}/{name}")
            path = output(f"{sc}_{name}.npz")
            with np.load(path, allow_pickle=False) as f:
                for key in VARIANTS:
                    if f[key].dtype != bool or f[key].shape != (cam.height, cam.width):
                        raise ValueError(path)
                if digest(f[H7]) != hashes[name]["hybrid_all_layers"]:
                    raise RuntimeError(f"Modified frozen prediction {path}")
            manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if sc in ORBIT:
            if len(read_json(output(sc + "_chains.json"))) != 36:
                raise ValueError(sc)
            for i in range(36):
                path = output(f"{sc}_orbit_{i}.npz")
                manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


def alpha_background(scenes):
    """Independent of _core. Give silhouettes 4 px of slack for alignment and AA."""
    totals = {group: {k: 0 for k in VARIANTS} for group in ("all", "DTU", "NeRF")}
    for sc, scene in scenes.items():
        for name, row in scene["views"].items():
            h, w = row["grid_hw"]
            with Image.open(resolve_safe_path(row["photo"])) as im:
                alpha = np.asarray(im.getchannel("A").resize((w, h), Image.Resampling.BOX)) >= 128
            if int(alpha.sum()) != row["foreground_alpha_pixels"]:
                raise ValueError("Reference alpha changed")
            outside = distance_transform_edt(~alpha) > 4
            with np.load(output(f"{sc}_{name}.npz"), allow_pickle=False) as f:
                counts = {k: int((outside & f[k]).sum()) for k in VARIANTS}
            row["beyond_photo_alpha_4px"] = counts
            for group in ("all", "DTU" if sc.startswith("scan") else "NeRF"):
                for k in VARIANTS:
                    totals[group][k] += counts[k]
    return totals


def average(rows):
    result = {}
    for ref in rows[0]["scores"]:
        result[ref] = {}
        for method in VARIANTS:
            data = [r["scores"][ref][method] for r in rows]
            data = [r for r in data if r["edge_status"] != "both_empty"]
            if not data:
                raise ValueError(f"No scores for {ref} {method}")
            result[ref][method] = {k: float(np.mean([r[k] for r in data])) for k in METRICS}
    return result


def differences(means):
    return {ref: {base: {k: row[H7][k]-row[base][k] for k in METRICS} for base in (RAW, GATED)}
            for ref, row in means.items()}


def aggregate(scenes):
    rows = [v for sc in scenes.values() for v in sc["views"].values()]
    counts = np.array([len(sc["views"]) for sc in scenes.values()])
    n = len(scenes)
    indices = np.random.default_rng(808).integers(n, size=(10000, n))
    means = average(rows)
    intervals = {}
    scene_means = {}
    for ref in means:
        arr = np.array([[[sc["means"][ref][method][k] for k in METRICS]
                         for method in VARIANTS] for sc in scenes.values()])
        scene_means[ref] = {v: dict(zip(METRICS, x.tolist())) for v, x in zip(VARIANTS, arr.mean(0))}
        intervals[ref] = {}
        for base in (RAW, GATED):
            delta = arr[:, VARIANTS.index(H7)] - arr[:, VARIANTS.index(base)]
            sampled = (delta * counts[:, None])[indices].sum(1) / counts[indices].sum(1)[:, None]
            intervals[ref][base] = {k: ci.tolist() for k, ci in zip(
                METRICS, np.percentile(sampled, [2.5, 97.5], axis=0).T)}
    return dict(n_views=len(rows), means=means, scene_balanced=scene_means,
                h7_minus=differences(means), paired_cluster_ci95=intervals,
                distant={m: {k: sum(v["distant"][m][k] for v in rows)
                             for k in ("total", "foreground", "empty")} for m in VARIANTS})


def score_scene(sc):
    print("reference scoring", sc, flush=True)
    ply, train, cams = calibration(sc)
    views, extra = {}, {}
    for cam in cams:
        group = extra if cam.view_name.startswith("extra_") else views
        group[cam.view_name] = score_view(sc, cam)
    means = average(list(views.values()))
    archived = read_json(ROOT / "outputs/HYBRID_3D_IMAGE_SPACE_SUMMARY.json")["scenes"][sc]
    drift = {k: means[A][H7][k] - archived["held_eval"]["hybrid_all_layers"][k] for k in METRICS}
    result = dict(inventory=inventory(sc, ply, train, cams), views=views, means=means,
                  h7_minus=differences(means), archived_h7_difference=drift)
    if extra:
        result["supplemental_official_test"] = dict(views=extra, means=average(list(extra.values())))
    write_json(sc + "_scores.json", result)
    return result


def score_all():
    from concurrent.futures import ThreadPoolExecutor
    manifest = verify_freeze()
    write_json("frozen_sha256.json", manifest)
    layer._get_c2l50_boundary(layer.ImageSpaceLineConfig().c2l_code_dir)
    with ThreadPoolExecutor(max_workers=5) as pool:
        scenes = dict(zip(SCENES, pool.map(score_scene, SCENES)))
    if manifest != verify_freeze():
        raise RuntimeError("Predictions changed during scoring")
    if sum(len(s["views"]) for s in scenes.values()) != 32:
        raise ValueError("Incomplete canonical split")
    write_json("paired.json", {group: aggregate({s: v for s, v in scenes.items()
               if group == "all" or s.startswith("scan") == (group == "DTU")})
               for group in ("all", "DTU", "NeRF")})


INK = "#172f42"
TEAL = "#006d68"
LABELS = ("Full 3D", "G1 + G2", "Raw 2D", "Gated ink", "No soft ink", "H7", "Competitive", "Verified")
PLATES = ("h8_variant_comparison_plate.png", "h8_temporal_and_bg_shootout.png",
          "h8_svg_vs_png_parity.png", "h8_drums_distant_pixel_audit.png")


def plate(index, title, note, headings, rows, w=560, h=510):
    """One caption per tile, native aspect ratios and consistent column scales."""
    gap, margin, row_height = 14, 33, h + 78
    width = 2*margin + len(headings)*(w+gap) - gap
    page = Image.new("RGB", (width, 196 + row_height*len(rows)), "#e8eef1")
    draw = ImageDraw.Draw(page)

    def text(x, y, msg, size, color, bold=True):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
        if draw.textlength(msg, font=font) > width-x:
            raise ValueError("Plate title overflow")
        draw.text((x, y), msg, font=font, fill=color)

    draw.rectangle((0, 0, width, 115), fill=INK)
    text(margin, 16, f"H8   /   {index+1:02d}      {title}", 38, "white")
    text(margin, 70, note, 23, "#c2e6e3", False)
    for j, label in enumerate(headings):
        text(margin+j*(w+gap), 131, label, 27, TEAL)
    for i, row in enumerate(rows):
        for j, (arr, caption) in enumerate(row):
            x, y = margin+j*(w+gap), 178+i*row_height
            img = Image.fromarray(arr)
            scale = min(w/img.width, h/img.height)
            img = img.resize((round(img.width*scale), round(img.height*scale)), Image.Resampling.LANCZOS)
            draw.rectangle((x, y, x+w-1, y+h+48), fill="white")
            page.paste(img, (x+(w-img.width)//2, y+(h-img.height)//2))
            text(x+12, y+h+8, caption, 21, INK)
    name = PLATES[index]
    resolve_safe_path(ART).mkdir(parents=True, exist_ok=True)
    save_image(name, np.asarray(page))
    with _atomic_output(resolve_safe_path(ART / name, [ART])) as f:
        f.write(output(name).read_bytes())


def variant_plate(scenes):
    rows = []
    for sc in ("drums", "chair", "ficus", "lego", *sorted(k for k in SCENES if k.startswith("scan"))):
        name, row = next(iter(scenes[sc]["views"].items()))
        with np.load(output(f"{sc}_{name}.npz"), allow_pickle=False) as masks:
            rows.append([(255*(~masks[k]).astype(np.uint8),
                          f"{sc}     {row['scores'][C][k][METRICS[2]]:.1f}%    /    {row['distant'][k]['total']:,} px")
                         for k in VARIANTS])
    plate(0, "Eight methods on the same camera grid",
          "Primary view of each scene     /     Full-frame F1 against photo Scharr–Canny at 2.5 px     /     Edge pixels more than 4 px outside the core",
          LABELS, rows, 448, 418)


def orbit_plate(results, panels):
    centers = ((420, 445), (459, 375), (390, 285))
    rows = []
    for sc, (x, y) in zip(ORBIT, centers):
        row = []
        for key, (gray, diff) in zip((RAW, TEMP[1], H7), panels[sc]):
            stats = results[sc][key]
            full = Image.fromarray(gray).convert("RGB")
            crop = (x-108, y-108, x+108, y+108)
            zoom = full.crop(crop).resize((384, 384), Image.Resampling.LANCZOS)
            delta = Image.fromarray(diff).crop(crop).resize((384, 384), Image.Resampling.NEAREST)
            ImageDraw.Draw(full).rectangle(crop, outline=TEAL, width=2)
            tile = Image.new("RGB", (780, 1200), "white")
            tile.paste(full, ((780-full.width)//2, (800-full.height)//2))
            tile.paste(zoom, (0, 812))
            tile.paste(delta, (396, 812))
            row.append((np.asarray(tile), f"{sc}     F1  {stats['mean_f1']:.2%}     /     {stats['mean_distant']:,.1f} distant px per frame"))
        rows.append(row)
    plate(1, "Motion and background rejection across 36 frames",
          "Frame 00, detail and depth-warped seam difference (35 → 00)     /     Red gained, blue lost, gray shared     /     Mean F1 uses 1.5 px tolerance",
          ["Raw 2D", "Gated ink without EMA", "H7 with EMA"], rows, 780, 1200)


def svg_plate(results, panels):
    rows = []
    for sc in ("lego", "scan65"):
        for (style, stats), (png, svg, diff) in zip(results[sc].items(), panels[sc]):
            m = stats["png_vs_svg"]
            label = "Arch pen" if style == "arch_pen_wash" else "Equal width"
            rows.append([(png, f"{sc}   /   {label}    ·    {m['predicted']:,} px"),
                         (svg, f"{m['reference']:,} px    ·    {stats['hidden_paths']:,} paths hidden in PNG"),
                         (diff, f"Exact IoU  {m['exact_iou']:.2%}    /    F1  {m['f1']:.2%}")])
    plate(2, "Does the SVG preserve the rendered ink?",
          "White canvas     /     Darkness ≥ 24%     /     Red PNG only, blue SVG only, gray shared     /     F1 at 1.5 px",
          ["PNG ink", "Exported SVG", "Pixel disagreement"], rows, 800, 730)


def drum_totals(views):
    audits = [v["audit"] for v in views.values()]

    def total(counts):
        result = {k: sum(c.get(k, 0) for c in counts) for k in ("total", "foreground", "empty")}
        if result["total"]:
            result.update({k+"_pct": 100*result[k]/result["total"] for k in ("foreground", "empty")})
        return result

    summary = {"union": total([a["union"] for a in audits])}
    for tag in ("inclusive", "disjoint_combinations"):
        summary[tag] = {s: total([a[tag].get(s, {}) for a in audits])
                        for s in sorted(set().union(*(a[tag] for a in audits)))}
    return summary


def drums_plate(views, totals):
    rows = []
    for cam in calibration("drums")[2]:
        name = cam.view_name
        rgb, alpha, _ = photo("drums", cam)
        with np.load(output(f"drums_{name}.npz"), allow_pickle=False) as f:
            far = f[H7] & (distance_transform_edt(~f["core"]) > 4)
        overlay = np.full_like(rgb, 255, dtype=np.uint8)
        overlay[alpha] = (79, 99, 114)
        overlay[far] = (255, 0, 177)
        save_image("drums_" + name + "_overlay.png", overlay)
        split = np.full_like(overlay, 246)
        split[alpha] = (222, 229, 232)
        split[far & alpha], split[far & ~alpha] = (0, 112, 127), (237, 56, 19)
        s = views[name]["audit"]["union"]
        rows.append([(_u8(rgb), f"drums   /   {name}"), (overlay, f"{s['total']:,} distant pixels"),
                     (split, f"{s['foreground']:,} on object    /    {s['empty']:,} on empty background")])
    t = totals["union"]
    plate(3, f"Drums    /    {t['foreground_pct']:.1f}% of distant ink falls on the object",
          f"{t['total']:,} pixels beyond 4 px     /     Magenta marks all distant ink     /     Teal on foreground, red on background     /     Alpha cutoff 0.5",
          ["Original photo", "Alpha mask and distant ink", "Foreground or background"], rows, 800, 800)


def diagnostics(scenes):
    cv2.setNumThreads(2)
    variant_plate(scenes)
    drums = scenes["drums"]["views"]
    totals = drum_totals(drums)
    drums_plate(drums, totals)
    motion, panels = {}, {}
    for sc in ORBIT:
        print("temporal audit", sc, flush=True)
        motion[sc], panels[sc] = temporal(sc)
    orbit_plate(motion, panels)
    exports, panels = {}, {}
    for sc in AUDIT:
        print("SVG audit", sc, flush=True)
        name = next(iter(scenes[sc]["views"]))
        with np.load(output(f"{sc}_{name}.npz"), allow_pickle=False) as masks:
            exports[sc], panels[sc] = parity(sc, masks[H7])
    svg_plate(exports, panels)
    write_json("diagnostics.json", dict(temporal=motion, parity=exports, drums=totals))


def report(summary):
    """Compact human-readable counterpart to per-view scores and full transition records."""
    lines = ["# H8 paired evaluation", "",
             "All 32 primary H7 masks match ec8b3db pixel for pixel. Scores average views equally. "
             "The JSON also gives each scene equal weight in a separate table.",
             "", "## Reading the results", "",
             "DTU cameras were excluded from curve construction. All six frozen Gaussian checkpoints "
             "have eval=False, so the photos may have contributed to Gaussian training. "
             "The five ficus registry poses match official validation images. "
             "The five same-named official test cameras appear separately below.",
             "", "Use photo Scharr–Canny to check detector dependence. The foreground ROI clips both masks "
             "to the same 4 px expansion of the model core. It favors methods using that core. "
             "The primary DTU silhouette uses the model core. The additional alpha contour uses dataset masks. "
             "Silhouette precision penalizes every internal stroke. Read it alongside recall.",
             "", "F1 differences use H7 minus each baseline in percentage points. "
             "Brackets give paired 95% intervals from 10,000 scene resamples. "
             "With only ten scenes and no multiplicity correction these are exploratory estimates."]
    add = lines.append

    def table(headers):
        lines.extend(["", "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])

    def row(*cells):
        add("| " + " | ".join(map(str, cells)) + " |")

    refs = {A: "Cache", B: "Photo C2L50", B+"_roi": "C2L50 ROI", C: "Photo Canny",
            C+"_roi": "Canny ROI", D: "Outline", ALPHA: "Alpha outline"}
    f1 = METRICS[2]
    lines.extend(["", "## Background independent of the model core", "",
                  "These counts use all edges more than 4 px outside the photo alpha mask. "
                  "In the F1 tables below, distant pixels instead use distance from the model core. "
                  "The last column there counts the subset of distant pixels with alpha below 0.5."])
    table(["Method", "All 32", "DTU", "NeRF"])
    for method, label in zip(VARIANTS, LABELS):
        row(label, *(summary["beyond_photo_alpha_4px"][g][method] for g in ("all", "DTU", "NeRF")))
    for group, stats in summary["paired"].items():
        lines.extend(["", f"## {'All scenes' if group == 'all' else group} · {stats['n_views']} views"])
        table(["F1 (%)", *refs.values(), "Distant px", "On background"])
        for method, label in zip(VARIANTS, LABELS):
            counts = stats["distant"][method]
            row(label, *(f"{stats['means'][r][method][f1]:.2f}" for r in refs), counts["total"], counts["empty"])
        table(["H7 difference", "vs raw", "vs gated"])
        for r, title in refs.items():
            cells = []
            for base in (RAW, GATED):
                lo, hi = stats["paired_cluster_ci95"][r][base][f1]
                cells.append(f"{stats['h7_minus'][r][base][f1]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            row(title, *cells)
    for r, title in refs.items():
        lines.extend(["", f"## {title} by scene"])
        table(["32-view mean", "Precision (%)", "Recall (%)", "F1 (%)", "Capped Chamfer (px)"])
        for method, label in zip(VARIANTS, LABELS):
            scores = summary["paired"]["all"]["means"][r][method]
            row(label, *(f"{scores[k]:.3f}" for k in METRICS))
        table(["F1 (%)", *LABELS, "H7 − raw", "H7 − gated"])
        for sc, data in summary["scenes"].items():
            row(sc, *(f"{data['means'][r][m][f1]:.2f}" for m in VARIANTS),
                *(f"{data['h7_minus'][r][b][f1]:+.2f}" for b in (RAW, GATED)))
        if r != A:
            extra = summary["scenes"]["ficus"]["supplemental_official_test"]["means"][r]
            row("ficus test (extra)", *(f"{extra[m][f1]:.2f}" for m in VARIANTS),
                *(f"{extra[H7][f1]-extra[b][f1]:+.2f}" for b in (RAW, GATED)))
    lines.extend(["", "## Motion", "",
                  "Each row covers all 36 transitions including the seam. Warp scores use mutually visible pixels. "
                  "Distant counts use the core as a proxy. More ink can increase tolerant matches. "
                  "RGB changes include camera motion and stroke contrast. Binary change uses the same mask rendering for all methods."])
    table(["Scene", "Method", "Warp F1", "Warp IoU", "Exact IoU", "RGB change", "Seam", "Interior median",
           "Binary change", "Edges/frame", "Distant/frame"])
    for sc, methods in summary["temporal"].items():
        for key, values in methods.items():
            row(sc, key, *(f"{values[k]:.4f}" for k in ("mean_f1", "mean_iou", "mean_exact_iou",
                "mean_frame_rgb_diff", "loop_seam_rgb_diff", "interior_median_rgb_diff", "mean_binary_diff",
                "mean_total_current_edges", "mean_distant")))
    table(["H7", "Static chain Jaccard", "Static pops/frame"])
    for sc, methods in summary["temporal"].items():
        row(sc, f"{methods[H7]['mean_3d_chain_jaccard']:.4f}", f"{methods[H7]['mean_3d_static_pops_per_frame']:.3f}")
    lines.extend(["", "## Ink parity", "", "Both ink layers use a white canvas and 24% darkness cutoff. "
                  "SVG paths use 12× local sampling. Exact IoU compares the resulting pixel sets."])
    table(["Scene", "Style", "PNG vs SVG IoU", "F1", "PNG vs eval IoU", "SVG vs eval IoU", "Hidden paths", "SVG bytes"])
    for sc, styles in summary["parity"].items():
        for style, m in styles.items():
            row(sc, style, f"{m['png_vs_svg']['exact_iou']:.4f}", f"{m['png_vs_svg']['f1']:.4f}",
                f"{m['png_vs_prediction']['exact_iou']:.4f}", f"{m['svg_vs_prediction']['exact_iou']:.4f}",
                m["hidden_paths"], m["svg_bytes"])
    lines.extend(["", "## Drums · disjoint pixel origins", "",
                  "Pixels from multiple sources occupy their own row. Image-space strokes and soft ink "
                  "contributed no distant pixels across the five views."])
    table(["Source", "All", "On foreground", "On background"])
    for k, v in {**summary["drums"]["disjoint_combinations"], "Total": summary["drums"]["union"]}.items():
        row(k, v["total"], v["foreground"], v["empty"])
    lines.extend(["", "## Warm latency in milliseconds", "",
                  "Median of three synchronized runs after one warmup. Timings include nested and concurrent work. "
                  "End to end includes SVG export and excludes model loading and PNG encoding."])
    table(["Stage", *ORBIT])
    for k in summary["latency"][ORBIT[0]]["median_ms"]:
        row(k, *(f"{summary['latency'][sc]['median_ms'][k]:.3f}" for sc in ORBIT))
    with _atomic_output(output("H8_REPORT.md")) as f:
        f.write(("\n".join(lines)+"\n").encode())


def finish():
    manifest = read_json(output("frozen_sha256.json"))
    if verify_freeze() != manifest:
        raise RuntimeError("Prediction manifest mismatch")
    summary = dict(
        protocol=dict(
            baseline="ec8b3db", clean_mask_matches=32, prediction_inputs="CalibrationOnly, frozen PLY and training network",
            h7_hashes={s: read_json(output(s+"_ec8b3db.json")) for s in SCENES},
            frozen_sha256=manifest, variants=VARIANTS, background=.97, threshold=.24,
            score="score_projected_edges at 2.5 px, view means, P/R/F1 in percent", chamfer_cap_px=CHAMFER_CAP_PX,
            bootstrap="10000 paired scene clusters, seed 808, resample scenes with replacement retaining all views, percentile 95%, unadjusted",
            roi="Clip both masks to EDT <= 4 px from H7 core and recompute distances",
            reference_A="Registered detector NPZ or cached RaDe-GS eval NPZ. Reconstruct edge_mask and float32 edge_dt as in direct_radegs_builder.",
            reference_B="Raw DTU RGB bicubic 2x downsample, alpha ignored. NeRF composited on white. Original detector scales 1.4/2.8/5.6, gain 1, sigma 0.5.",
            reference_C="Lab and luminance strongest Scharr vector, sigmas 0.9/1.8/3.6, high=max(64,0.95*p85 of magnitudes >=32), low=0.4*high, OpenCV L2 Canny union skeletonized.",
            reference_D="One-pixel external contours of NeRF alpha >= 0.5 or DTU model core. Supplemental alpha uses dataset alpha for both, DTU box downsample.",
            independence="Canonical ficus uses official val by verified pose. Additional test views excluded from primary. DTU eval=False for all six checkpoints. Curve holdout only.",
            temporal="36 degree pendulum, four warmup frames, transition index 0 is 35 to 00. Inverse depth warp via H7 _warp_previous, 2.8% z tolerance, nearest mask on common visible grid. EMA uses pre-gate H7 soft response, before thresholding. Discrete H7 responses blend before NMS.",
            agreement="Fractions, 1.5 px symmetric hits, tolerant IoU = F1/(2-F1), exact IoU separately. Gray RGB absolute change on [0,1], raw/gated continuous ink vs equal-width H7 at 2x. Binary change also reported. Chain pops use alpha jump >0.25.",
            parity="PNG plan over white vs SVG on white with paper rect removed, 12x local OpenCV coverage, absolute quadratic outlines, mean RGB darkness >=0.24. Exact overlaps depend on rasterizer. Hidden counts are emitted main ribbons with rasterize=False.",
            latency="CUDA synchronized inclusive perf_counter ms, arch_pen_wash at 2x, one warmup and three timed runs. Nested and concurrent components are not additive. Standalone detector outside total."),
        scenes={sc: read_json(output(sc+"_scores.json")) for sc in SCENES},
        paired=read_json(output("paired.json")), **read_json(output("diagnostics.json")),
        latency={sc: read_json(output(sc+"_profile.json")) for sc in ORBIT},
        plates=[str(ART / p) for p in PLATES])
    summary["beyond_photo_alpha_4px"] = alpha_background(summary["scenes"])
    report(summary)
    write_json("H8_INDEPENDENT_EVAL_SUMMARY.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--phase", choices=("all", "freeze", "score"), default="all",
                        help="Score requires the complete set of frozen scenes.")
    args = parser.parse_args()
    resolve_safe_path(OUT).mkdir(parents=True, exist_ok=True)
    if args.phase != "score":
        device = torch.device(args.device)
        clean_process(SCENES, device)
        for sc in SCENES:
            freeze_stills(sc, device)
            if sc in ORBIT:
                freeze_orbit(sc, device)
                profile(sc, device)
    if args.phase != "freeze":
        score_all()
        diagnostics({sc: read_json(output(sc+"_scores.json")) for sc in SCENES})
        finish()


if __name__ == "__main__":
    main()
