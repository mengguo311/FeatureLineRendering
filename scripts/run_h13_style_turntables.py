#!/usr/bin/env python3
"""Render disjoint scene lists on each GPU, then recheck the merged summary with --summary-only."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import cv2
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_h8_independent_eval_matrix import calibration
from scripts.run_three_directions_experiment import _atomic_merge_summary_json
from vec_spline3d_universal.multiview_detail_field import MultiviewDetailField
from vec_spline3d_universal.npr_layered_renderer import PersonalizedNPRSceneSession, ImageSpaceLineConfig
from vec_spline3d_universal.schema import resolve_safe_path, CurveNetwork3D
from vec_spline3d_universal.turntable_showcase import (
    LABELS, build_showcase_orbit_views, calibrate_surface_temporal_lock, frame_metrics,
    output_pose, render_showcase_frames, verify_gif, verify_mp4, write_filmstrip, write_gif, write_mp4,
)

SCENES = ("scan24", "lego", "drums", "chair", "scan65", "ficus", "scan37", "scan40", "scan55", "scan63")
BASE = ROOT/"outputs"
OUT = BASE/"h13_turntables"


def paths(out, scene):
    stem = scene+"_npr_styles_turntable"
    return tuple(resolve_safe_path(out/name, [out]) for name in (
        stem+".mp4", stem+".gif", f"filmstrips/{scene}_turntable_filmstrip.png"))


def verify(out, scene, row):
    if row["orbit_mode"] == "orbital_sweep" and (row["focal_scale"], row["vertical_shift"]) != (1., 0.):
        raise ValueError(f"Uncalibrated sweep lens for {scene}")
    mp4, gif, strip = paths(out, scene)
    n, fps, w, h = (row[k] for k in ("frames", "fps", "width", "height"))
    verify_mp4(mp4, n, (w, h), fps)
    verify_gif(gif, (n+1)//2, (384, round(384*h/w)), 10*max(1, round(200/fps)))
    with Image.open(strip) as im:
        if im.size != (len(LABELS)*w, 2*h) or im.format != "PNG":
            raise ValueError(f"Invalid filmstrip: {strip}")
        im.load()
    for file in (mp4, gif):
        if file.stat().st_size/1e6 != row[file.suffix[1:]+"_mb"]:
            raise ValueError(f"File size changed: {file}")


def render(scene, device, out, args):
    start = time.monotonic()
    def report(message):
        print(f"{scene} [{time.monotonic()-start:.1f}s] {message}", flush=True)

    ply, train = calibration(scene, train_only=True)
    root = resolve_safe_path(BASE/f"cole_2008_graded_{scene}", [BASE])
    net = CurveNetwork3D.load_package(resolve_safe_path(root/"graded_network", [root]))
    field = MultiviewDetailField.load(resolve_safe_path(root/"detail_field", [root]))
    views, mode = build_showcase_orbit_views(None, train, net, len(LABELS)*args.frames_per_style)
    views = [output_pose(v, args.width) for v in views]
    # Front-facing captures have no supervision beyond the calibrated sensor.
    focal_scale, vertical_shift = (1., 0.) if mode == "orbital_sweep" else (args.focal_scale, args.vertical_shift)
    views = [replace(v, fx=v.fx*focal_scale, fy=v.fy*focal_scale,
                     cy=v.cy+v.height*vertical_shift) for v in views]
    sess = PersonalizedNPRSceneSession(net, ply, train, device, hybrid_image_space=True,
                                       image_space_config=ImageSpaceLineConfig.h12(), detail_field=field)
    report(mode+" calibrating")
    lock = calibrate_surface_temporal_lock(sess, views)
    report("priming")
    frames = []
    for frame in render_showcase_frames(sess, views, lock, args.frames_per_style):
        frames.append(frame)
        if len(frames) == 1 or len(frames) % 9 == 0:
            report(f"{len(frames)}/{len(views)}")
    mp4, gif, strip = paths(out, scene)
    write_mp4(mp4, frames, args.fps)
    write_gif(gif, frames, args.fps)
    write_filmstrip(strip, frames, args.frames_per_style)
    row = dict(orbit_mode=mode, frames=len(frames), fps=args.fps, width=args.width, height=views[0].height,
               focal_scale=focal_scale, vertical_shift=vertical_shift,
               mp4_mb=mp4.stat().st_size/1e6, gif_mb=gif.stat().st_size/1e6, verified=True,
               **frame_metrics(frames, args.frames_per_style), render_seconds=time.monotonic()-start)
    report(row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", type=Path, default=OUT)
    parser.add_argument("--frames-per-style", type=int, default=18)
    parser.add_argument("--fps", type=int, default=18)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--focal-scale", type=float, default=1., help="Full orbits only: uniform lens scale for additional margin")
    parser.add_argument("--vertical-shift", type=float, default=0., help="Full orbits only: principal point offset in frame heights")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if args.frames_per_style < 3 or args.fps <= 0 or args.width < 64 or args.width % 2:
        parser.error("Use at least three frames per style, positive fps and even width >= 64")
    if not (0. < args.focal_scale <= 1. and abs(args.vertical_shift) < .5):
        parser.error("Use focal scale in (0, 1] and absolute vertical shift below half a frame")
    if OUT.is_symlink():
        parser.error("The turntable output root cannot be a symbolic link")
    out = resolve_safe_path(args.out_dir, [OUT])
    summary = resolve_safe_path(out/"h13_turntable_summary.json", [out])
    resolve_safe_path(summary.with_name(summary.name+".lock"), [out])
    cv2.setNumThreads(1)
    if args.summary_only:
        rows = json.loads(summary.read_text())["scenes"]
        for scene in args.scenes:
            row = rows[scene]
            if (row["frames"], row["fps"], row["width"]) != (len(LABELS)*args.frames_per_style, args.fps, args.width):
                raise ValueError(f"Summary does not match requested schedule or width for {scene}")
            verify(out, scene, row)
            print(scene, rows[scene])
        return
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    for scene in args.scenes:
        row = render(scene, device, out, args)
        _atomic_merge_summary_json(summary, scene, row)


if __name__ == "__main__":
    main()
