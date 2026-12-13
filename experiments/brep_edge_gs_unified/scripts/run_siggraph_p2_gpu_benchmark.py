"""Resident playback, independent CPU references and stock-file audit."""

import argparse
from dataclasses import replace
import json
from time import perf_counter
import subprocess
import numpy as np
import torch
from brep_unified import botanical_gpu_runtime as gpu
from siggraph_master_frames import (
    rank1,
    rank2,
    OUT as MASTER,
    load_gaussian_ply,
    transport,
    view_for,
    render_gaussian_cloud_gpu,
)

OUT = MASTER.parent / "p2_gpu"
OUT.mkdir(exist_ok=True)
wind = rank2.wind
SCENES = ["ficus", "brassica", *(s for s in rank2.SCENES if s not in ("ficus", "brassica"))]
STAGES = ["stem", "blade_curve", "cov_cert", "npr_ribbon", "raster"]


def inputs(scene):
    d = MASTER / scene
    path = d / "interior.ply"
    rest = load_gaussian_ply(path if path.exists() else d / "refined.ply")
    with np.load(rank1.OUT / scene / "rest/parents.npz", allow_pickle=False) as f:
        return rank2.assets(scene), rest, f["parents"]


def peak(rig):
    return float(max(rank2.PHASES, key=lambda p: rig.air.sample(rig.air.center[None], p)[0][0]))


def cpu(scene):
    args, rest, parents = inputs(scene)
    out = {}
    v = view_for(scene)
    for mode in ["M3", "M1"]:
        t = perf_counter()
        r = wind.build_botanical_wind_rig(*args, mechanics=mode)
        wind.prepare_periodic_contacts(r)
        cold = perf_counter() - t
        p = peak(r)
        t = perf_counter()
        pose = wind.step_botanical_aeroelastic_wind(r, p, diagnostics=False)
        step = (perf_counter() - t) * 1000
        out[mode] = dict(cold_s=cold, step_ms=step, phase=p)
        print(scene, mode, out[mode], flush=True)
        if mode == "M3":
            cloud, _, _ = transport(r, pose, rest, parents, None)
            rgb = render_gaussian_cloud_gpu(cloud, v)[0]
            np.savez(
                OUT / (scene + "_ref.npz"),
                rgb=rgb,
                x=cloud.means,
                curves=np.concatenate([c.points_3d for c in pose.lines.curves]),
                cov=cloud.cov6,
            )
        rank2.dump(OUT / (scene + "_cpu.json"), out)


LABELS = ["Photo", "Herbarium", "Gongbi", "Sumi-e", "Impasto"]


def read(path):
    return json.loads(path.read_text())


def measure(runtime, v, style):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    samples = []
    for i in range(-30, 120):
        torch.cuda.synchronize()
        t = perf_counter()
        rgb, alpha = runtime.step_and_render_gpu(i * (2 * np.pi / 120), v, style, events=events)
        torch.cuda.synchronize()
        dt = (perf_counter() - t) * 1000
        if not (rgb.is_cuda and alpha.is_cuda):
            raise RuntimeError("Host frame")
        if i >= 0:
            samples.append([*(a.elapsed_time(b) for a, b in zip(events, events[1:])), dt])
    if runtime.overflow.item() or not torch.isfinite(rgb).all():
        raise RuntimeError("Raster overflow or invalid frame")
    t = np.array(samples)
    med, p95 = np.percentile(t, [50, 95], axis=0)
    return dict(
        median_ms=med[-1],
        p95_ms=p95[-1],
        fps=1000 / med[-1],
        p95_fps=1000 / p95[-1],
        throughput_fps=1000 / t[:, -1].mean(),
        stage_median_ms=dict(zip(STAGES, med)),
        stage_p95_ms=dict(zip(STAGES, p95)),
        raw_ms=samples,
    )


def matrix(scene):
    runtime = gpu.load_gpu_rig_cache(OUT / (scene + ".npz"))
    camera = view_for(scene)
    path = OUT / (scene + "_timings.json")
    report = {}
    for w, h in [(800, 800), (1920, 1080)]:
        view = gpu.camera_gpu(
            replace(
                camera,
                width=w,
                height=h,
                cx=(w - 1) / 2,
                cy=(h - 1) / 2,
                fx=camera.fx * h / 800,
                fy=camera.fy * h / 800,
            )
        )
        for name, style in zip(LABELS, (None, *gpu.STYLES)):
            key = str(w) + " " + name
            result = measure(runtime, view, style)
            report[key] = result
            print(scene, key, result["median_ms"], result["p95_ms"], flush=True)
            rank2.dump(path, report)


def startup(scene):
    assets, rest, parent = inputs(scene)
    gpu.kernels()
    torch.cuda.synchronize()
    t = perf_counter()
    r = gpu.BotanicalGPURuntime.build(assets, rest, parent)
    cold = perf_counter() - t
    path = OUT / (scene + ".npz")
    gpu.save_gpu_rig_cache(r, path)
    t = perf_counter()
    loaded = gpu.load_gpu_rig_cache(path)
    cached = perf_counter() - t
    report = dict(
        uncached_s=cold,
        cached_s=cached,
        bytes=path.stat().st_size,
        gaussians=len(rest.means),
        curve_points=len(r.curves),
    )
    print(scene, report, flush=True)
    rank2.dump(OUT / (scene + "_startup.json"), report)


def parity(scene):
    from brep_unified.scene_loader import rasterizer_for_view

    path = OUT / (scene + ".npz")
    runtime = gpu.load_gpu_rig_cache(path)
    camera = view_for(scene)
    v = gpu.camera_gpu(camera)
    p = read(OUT / (scene + "_cpu.json"))["M3"]["phase"]
    with np.load(OUT / (scene + "_ref.npz"), allow_pickle=False) as f:
        ref = dict(f)
    rgb, alpha = runtime.step_and_render_gpu(p, v)

    def compare(x, y):
        delta = x.astype(float) - y
        mse = np.mean(delta**2)
        return dict(
            psnr_db=float(-10 * np.log10(mse)) if mse else None,
            mae=float(abs(delta).mean()),
            max=float(abs(delta).max()),
        )

    def distance(x, y):
        e = np.linalg.norm(x - y, axis=1) / runtime.sp
        return dict(p99_sp=float(np.percentile(e, 99)), max_sp=float(e.max()), rows=len(x))

    active = runtime.d.opacity.cpu().numpy() >= gpu.bc.ACTIVE
    result = dict(
        phase=p,
        spacing=runtime.sp,
        active=distance(runtime.means.cpu().numpy()[active], ref["x"][active]),
        curves=distance(runtime.curves.cpu().numpy(), ref["curves"]),
        render=compare(rgb.cpu().numpy(), ref["rgb"]),
    )
    np.savez(OUT / (scene + "_parity.npz"), cpu=ref["rgb"], gpu=rgb.cpu().numpy())
    # Stock covariance vs scale/rotation inputs on exactly the same rest cloud.
    root = MASTER / scene
    rest = load_gaussian_ply(
        root / ("interior.ply" if (root / "interior.ply").exists() else "refined.ply")
    )
    d = runtime.d
    rast = rasterizer_for_view(camera)
    args = dict(
        means3D=d.rest_centers,
        means2D=torch.zeros_like(d.rest_centers),
        opacities=d.opacity[:, None],
        shs=d.shs,
    )
    aa = rast(**args, scales=gpu.gpu(rest.scales), rotations=gpu.gpu(rest.quats_wxyz))
    exact = gpu.reference_covariance(
        v, d.rest_centers, gpu.gpu(rest.scales), gpu.gpu(rest.quats_wxyz), d.opacity, d.shs
    )
    matched = rast(**args, cov3D_precomp=exact)
    result["stock_matched_covariance_exact"] = bool(
        torch.equal(aa[0], matched[0]) and torch.equal(aa[4], matched[4])
    )
    bb = rast(**args, cov3D_precomp=d.cov3d_rest)
    result["stock_covariance"] = compare(aa[0].cpu().numpy(), bb[0].cpu().numpy())
    result["stock_covariance_alpha"] = compare(aa[4].cpu().numpy(), bb[4].cpu().numpy())
    native = runtime.raster(v, v.bg, d.rest_centers, d.cov3d_rest, d.opacity)
    result["resident_vs_stock_covariance"] = compare(
        native[0].cpu().numpy(), bb[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    )
    runtime.step_and_render_gpu(p, v, gpu.STYLES[0])
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        for key in (None, *gpu.STYLES):
            im, a = runtime.step_and_render_gpu(p, v, key)
            assert im.is_cuda and a.is_cuda
        torch.cuda.synchronize()
    transfers = [
        e.name
        for e in prof.events()
        if any(s in e.name.lower() for s in ("htod", "dtoh", "_local_scalar_dense", "h2d", "d2h"))
    ]
    result["transfer_events"] = transfers
    result["cuda_events"] = sum(
        e.device_type == torch.autograd.DeviceType.CUDA for e in prof.events()
    )
    assert not transfers and result["cuda_events"] and not runtime.overflow.item(), result
    print(scene, result, flush=True)
    t = perf_counter()
    result["reload"] = gpu.export_stock_sh3_ply(runtime, p, OUT / (scene + ".ply"))
    result["snapshot_reload_s"] = perf_counter() - t
    rank2.dump(OUT / (scene + "_audit.json"), result)


def table(report):
    plants = report["plants"]
    lines = [
        "# Resident botanical playback",
        "",
        "The RTX A6000 was shared with other CUDA workloads. Each row covers 30 warmup and 120 measured phases at a fixed camera, with a device synchronization on both sides of each wall-clock interval. The full wind cycle is sampled once per case. FPS is the reciprocal of median latency. The JSON also includes throughput, per-stage P95 and all raw samples.",
        "",
        "The NVIDIA forward kernels consume packed covariance. Device-side scan and radix sort replace the training wrapper’s host count read. NPR time includes a surface pass for alpha gating, ribbon generation and assembly. Raster time covers the joint depth-sorted render. CUDA events and synchronized wall time have different boundaries, so stage medians need not sum to the end-to-end median.",
        "",
        "## Playback latency in milliseconds",
        "",
        "| Specimen | Size | Style | Stem | Blade + curves | Bounds | NPR | Raster | Median | P95 | FPS | FPS at P95 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in plants.items():
        for key, v in d["timings"].items():
            w, name = key.split()
            size = "800×800" if w == "800" else "1920×1080"
            values = [
                *v["stage_median_ms"].values(),
                v["median_ms"],
                v["p95_ms"],
                v["fps"],
                v["p95_fps"],
            ]
            lines.append(
                f"| {s} | {size} | {name} | " + " | ".join(f"{x:.2f}" for x in values) + " |"
            )
    lines += [
        "",
        "## Rig startup in seconds",
        "",
        "Cold starts begin with decoded input assets. M1 includes the periodic contact bake. The CPU numbers came from the reference pass after bridge optimization. Later graph and packing optimizations are included in the P2 build. CUDA context creation and compiling the shared library are outside all four measurements. A cached start includes reading the uncompressed NPZ, checking SHA-256, pinning, uploading and synchronizing. Cache writes are separate.",
        "",
        "| Specimen | Splats | M1 | M3 | P2 uncached | P2 cached | M3 / cached |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in plants.items():
        a, b = d["cpu"], d["startup"]
        lines.append(
            f"| {s} | {b['gaussians']:,} | {a['M1']['cold_s']:.3f} | {a['M3']['cold_s']:.3f} | {b['uncached_s']:.3f} | {b['cached_s']:.3f} | {a['M3']['cold_s']/b['cached_s']:.1f}× |"
        )
    lines += [
        "",
        "## Peak gust and stock SH3 reload",
        "",
        "The position columns give P99 and maximum Euclidean error in units of the active surface spacing. The reference uses CPU M3 and the registered refined-child transport. Both render the same 800² held-out camera. The five count columns cover violations on the reloaded float32 file. The last column counts profiler transfer events across one photo and four NPR calls.",
        "",
        "| Specimen | Centers P99 / max | Curves P99 / max | PSNR dB | MAE | 2D | 3D | Sheet | Stem | Weld >3 sp | Transfers |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, d in plants.items():
        a = d["audit"]
        r = a["reload"]
        v = r["all_active"]

        def pair(key):
            return f"{a[key]['p99_sp']:.7f} / {a[key]['max_sp']:.7f}"

        numbers = [
            v[k]["violations"] for k in ["whole_margin_2d", "whole_margin_3d", "sheet_thinness"]
        ] + [
            r["stem_tube_positive_clearance"]["violations"],
            r["weld_over_3sp"],
            len(a["transfer_events"]),
        ]
        lines.append(
            f"| {s} | {pair('active')} | {pair('curves')} | {a['render']['psnr_db']:.3f} | {a['render']['mae']:.8f} | "
            + " | ".join(map(str, numbers))
            + " |"
        )
    lines += [
        "",
        "## Snapshot cost and certification corrections",
        "",
        "Each entry times a separate on-demand export including posing, factor decomposition, serialization, reload and CPU certification. The CPU audit uses the full-precision registered parent charts. Float32 child centers can shift across a bound on disk. The export path contracts affected rows and audits the file again. Playback parity uses the uncorrected GPU frame.",
        "",
        "| Specimen | Snapshot seconds | Active leaf rows | Leaf corrections | Stem corrections | Max weld extension (sp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, d in plants.items():
        a = d["audit"]
        r = a["reload"]
        lines.append(
            f"| {s} | {a['snapshot_reload_s']:.3f} | {r['all_active']['whole_margin_2d']['total']} | {r['leaf_reload_repairs']} | {r['stem_roundoff_repairs']} | {r['weld_max_sp']:.6f} |"
        )
    lines += [
        "",
        "## Scope and reproducibility",
        "",
        "The camera moves during the two-specimen capture. Its readout measures the combined synchronized playback of both plants, including both styles during crossfades. The movie and GIF have fixed presentation rates. Frame downloads, overlays, disk writes and video encoding are excluded. The JSON records each capture interval and its separate RGB download.",
        "",
        "The geometry implementation uses PyTorch CUDA storage and custom CUDA kernels, including a single-block depth sweep, one serial chord integration per leaf in parallel, fused tier kernels, and sparse atomic Jacobi corrections. These kernels use the installed RaDe-GS forward ABI and default CUDA stream. A bounded tile buffer exposes an overflow flag checked by the benchmark. Extreme camera zooms can require a larger budget.",
        "",
        "The material atlas travels by inverse transpose. The nearest rest segment seeds a full posed segment scan with conservative box rejection. A square-root rank-one update preserves thin directions. The stock audit reconstructs the posed charts and tube on the CPU and runs the independent reload certifier. It certifies the peak frame only.",
        "",
        "The raster input audit compares the installed scales and rotations path against the exact GPU-packed covariance and also records the difference from the CPU PLY loader’s float32 covariance. Identical images have zero MAE and a null PSNR in JSON.",
        "",
        "Run from the repository root with the released rank 1 and master assets, CUDA toolkit, the matching RaDe-GS extension and FFmpeg available.",
        "",
        "```bash",
        "source scripts/environment.sh",
        '"$py" scripts/run_siggraph_p2_gpu_benchmark.py',
        "```",
        "",
    ]
    capture = report["capture_summary"]
    photo = [d["timings"]["800 Photo"]["p95_ms"] for d in plants.values()]
    art = [d["timings"]["800 " + style]["p95_ms"] for d in plants.values() for style in LABELS[1:]]
    lines[2:2] = [
        f"At 800², {sum(t<=33.3 for t in photo)} of {len(photo)} photo cases and {sum(t<=33.3 for t in art)} of {len(art)} NPR cases met the 33.3 ms P95 gate. Ficus and Brassica measured {photo[0]:.2f} and {photo[1]:.2f} ms for photo playback. Their largest NPR costs were the coverage and joint rendering passes.",
        "",
        f"The two-plant orbit measured {capture['playback_median_ms']:.2f} ms median and {capture['playback_p95_ms']:.2f} ms P95 including style transitions. Downloading the combined RGB frame took another {capture['download_median_ms']:.2f} ms median and {capture['download_p95_ms']:.2f} ms P95. The 60 FPS video is a presentation rate.",
        "",
    ]
    (OUT / "SIGGRAPH_P2_GPU_TABLES.md").write_text("\n".join(lines))


def assemble():
    from siggraph_p2_media import figure

    info = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    report = dict(
        device=info,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        capability=torch.cuda.get_device_capability(),
        sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
        shared_gpu=True,
        protocol=dict(
            warmup=30,
            frames=120,
            raw_columns_ms=STAGES + ["total"],
            timer="CUDA stage events and synchronized perf_counter wall time",
            fps="1000 / median_ms",
            photometric="RGB output clipped to [0,1], unit range PSNR",
            camera="master held-out camera, fixed vertical field of view",
            cpu_step="single peak CPU pose, excludes render",
            profiler="one warmed five-style sweep per plant, outside timers",
            orbit="Both plants including simultaneous crossfade passes, download and encoding excluded",
        ),
        plants={},
        capture=read(OUT / "capture.json")["frames"],
    )
    for s in SCENES:
        data = {k: read(OUT / f"{s}_{k}.json") for k in ("cpu", "startup", "audit", "timings")}
        report["plants"][s] = data
        a = data["audit"]
        assert not a["transfer_events"] and a["stock_matched_covariance_exact"]
        assert len(data["timings"]) == 10
        for key, v in data["timings"].items():
            assert np.shape(v["raw_ms"]) == (120, 6)
            v["p95_at_most_33_3_ms"] = bool(v["p95_ms"] <= 33.3)
            v["p95_below_16_7_ms"] = bool(v["p95_ms"] < 16.7)
    assert len(report["capture"]) == 180
    duration = np.array([x["ms"] for x in report["capture"]])
    download = np.array([x["download_ms"] for x in report["capture"]])
    report["capture_summary"] = dict(
        playback_median_ms=float(np.median(duration)),
        playback_p95_ms=float(np.percentile(duration, 95)),
        playback_fps=1000 / float(np.median(duration)),
        download_median_ms=float(np.median(download)),
        download_p95_ms=float(np.percentile(download, 95)),
        encoded_fps=60,
    )
    rank2.dump(OUT / "SIGGRAPH_P2_GPU_REPORT.json", report)
    table(report)
    figure(report)


def main():
    import os

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Source scripts/environment.sh to benchmark GPU 0")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["all", "cpu", "startup", "parity", "matrix", "capture", "assemble"],
    )
    p.add_argument("--scene", choices=SCENES)
    args = p.parse_args()
    for stage, fn in [("cpu", cpu), ("startup", startup), ("parity", parity), ("matrix", matrix)]:
        if args.stage in ("all", stage):
            for s in [args.scene] if args.scene else SCENES:
                fn(s)
    if args.stage in ("all", "capture") and not args.scene:
        from siggraph_p2_media import capture

        capture()
    if args.stage in ("all", "assemble") and not args.scene:
        assemble()


if __name__ == "__main__":
    main()
