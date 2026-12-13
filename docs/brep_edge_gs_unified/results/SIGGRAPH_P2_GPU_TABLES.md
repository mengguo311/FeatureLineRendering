# Resident botanical playback

At 800², 8 of 8 photo cases and 22 of 32 NPR cases met the 33.3 ms P95 gate. Ficus and Brassica measured 32.22 and 31.65 ms for photo playback. Their largest NPR costs were the coverage and joint rendering passes.

The two-plant orbit measured 87.10 ms median and 173.83 ms P95 including style transitions. Downloading the combined RGB frame took another 3.10 ms median and 3.34 ms P95. The 60 FPS video is a presentation rate.

The RTX A6000 was shared with other CUDA workloads. Each row covers 30 warmup and 120 measured phases at a fixed camera, with a device synchronization on both sides of each wall-clock interval. The full wind cycle is sampled once per case. FPS is the reciprocal of median latency. The JSON also includes throughput, per-stage P95 and all raw samples.

The NVIDIA forward kernels consume packed covariance. Device-side scan and radix sort replace the training wrapper’s host count read. NPR time includes a surface pass for alpha gating, ribbon generation and assembly. Raster time covers the joint depth-sorted render. CUDA events and synchronized wall time have different boundaries, so stage medians need not sum to the end-to-end median.

## Playback latency in milliseconds

| Specimen | Size | Style | Stem | Blade + curves | Bounds | NPR | Raster | Median | P95 | FPS | FPS at P95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ficus | 800×800 | Photo | 0.24 | 0.57 | 0.40 | 0.00 | 19.24 | 26.59 | 32.22 | 37.60 | 31.03 |
| ficus | 800×800 | Herbarium | 0.24 | 0.57 | 0.40 | 25.95 | 19.60 | 53.58 | 63.01 | 18.66 | 15.87 |
| ficus | 800×800 | Gongbi | 0.24 | 0.58 | 0.40 | 26.30 | 20.16 | 54.65 | 66.40 | 18.30 | 15.06 |
| ficus | 800×800 | Sumi-e | 0.24 | 0.58 | 0.41 | 25.85 | 19.16 | 52.94 | 60.79 | 18.89 | 16.45 |
| ficus | 800×800 | Impasto | 0.24 | 0.58 | 0.41 | 25.75 | 19.17 | 53.67 | 59.03 | 18.63 | 16.94 |
| ficus | 1920×1080 | Photo | 0.24 | 0.58 | 0.41 | 0.00 | 23.07 | 30.74 | 41.64 | 32.53 | 24.01 |
| ficus | 1920×1080 | Herbarium | 0.24 | 0.58 | 0.41 | 22.46 | 22.72 | 51.31 | 73.47 | 19.49 | 13.61 |
| ficus | 1920×1080 | Gongbi | 0.24 | 0.58 | 0.41 | 21.70 | 21.43 | 50.10 | 60.12 | 19.96 | 16.63 |
| ficus | 1920×1080 | Sumi-e | 0.24 | 0.58 | 0.41 | 21.48 | 20.90 | 48.50 | 59.79 | 20.62 | 16.73 |
| ficus | 1920×1080 | Impasto | 0.24 | 0.58 | 0.41 | 26.18 | 25.79 | 59.35 | 70.25 | 16.85 | 14.23 |
| brassica | 800×800 | Photo | 0.31 | 0.70 | 0.32 | 0.00 | 14.65 | 24.91 | 31.65 | 40.15 | 31.60 |
| brassica | 800×800 | Herbarium | 0.31 | 0.70 | 0.32 | 18.04 | 17.67 | 45.20 | 53.76 | 22.12 | 18.60 |
| brassica | 800×800 | Gongbi | 0.31 | 0.69 | 0.32 | 16.91 | 17.36 | 42.26 | 54.25 | 23.66 | 18.43 |
| brassica | 800×800 | Sumi-e | 0.31 | 0.69 | 0.32 | 16.51 | 17.07 | 43.58 | 53.00 | 22.95 | 18.87 |
| brassica | 800×800 | Impasto | 0.31 | 0.70 | 0.32 | 16.43 | 16.82 | 42.13 | 54.56 | 23.73 | 18.33 |
| brassica | 1920×1080 | Photo | 0.31 | 0.69 | 0.32 | 0.00 | 14.88 | 24.99 | 32.41 | 40.02 | 30.85 |
| brassica | 1920×1080 | Herbarium | 0.31 | 0.69 | 0.32 | 18.09 | 17.89 | 45.73 | 58.18 | 21.87 | 17.19 |
| brassica | 1920×1080 | Gongbi | 0.31 | 0.69 | 0.32 | 18.62 | 18.49 | 46.43 | 57.30 | 21.54 | 17.45 |
| brassica | 1920×1080 | Sumi-e | 0.31 | 0.69 | 0.32 | 18.26 | 17.52 | 45.21 | 54.95 | 22.12 | 18.20 |
| brassica | 1920×1080 | Impasto | 0.31 | 0.69 | 0.32 | 15.08 | 14.93 | 37.19 | 51.34 | 26.89 | 19.48 |
| cotton_rose | 800×800 | Photo | 0.24 | 0.42 | 0.27 | 0.00 | 6.33 | 12.08 | 16.38 | 82.77 | 61.04 |
| cotton_rose | 800×800 | Herbarium | 0.24 | 0.42 | 0.27 | 7.35 | 6.97 | 19.61 | 25.75 | 51.00 | 38.84 |
| cotton_rose | 800×800 | Gongbi | 0.24 | 0.42 | 0.27 | 7.71 | 6.88 | 19.99 | 25.81 | 50.03 | 38.74 |
| cotton_rose | 800×800 | Sumi-e | 0.24 | 0.42 | 0.27 | 7.30 | 6.80 | 20.25 | 25.70 | 49.38 | 38.92 |
| cotton_rose | 800×800 | Impasto | 0.24 | 0.42 | 0.27 | 8.09 | 7.38 | 22.46 | 30.99 | 44.52 | 32.27 |
| cotton_rose | 1920×1080 | Photo | 0.24 | 0.42 | 0.27 | 0.00 | 9.00 | 16.93 | 20.99 | 59.08 | 47.64 |
| cotton_rose | 1920×1080 | Herbarium | 0.24 | 0.42 | 0.27 | 9.88 | 9.68 | 28.02 | 33.41 | 35.68 | 29.93 |
| cotton_rose | 1920×1080 | Gongbi | 0.24 | 0.42 | 0.27 | 10.01 | 10.21 | 28.02 | 35.10 | 35.69 | 28.49 |
| cotton_rose | 1920×1080 | Sumi-e | 0.24 | 0.42 | 0.26 | 9.99 | 10.04 | 29.05 | 33.66 | 34.42 | 29.71 |
| cotton_rose | 1920×1080 | Impasto | 0.24 | 0.42 | 0.27 | 10.30 | 10.09 | 29.15 | 35.69 | 34.30 | 28.02 |
| rubber_tree | 800×800 | Photo | 0.35 | 0.42 | 0.35 | 0.00 | 7.39 | 14.62 | 17.12 | 68.40 | 58.41 |
| rubber_tree | 800×800 | Herbarium | 0.34 | 0.42 | 0.35 | 8.00 | 7.68 | 22.45 | 26.79 | 44.53 | 37.32 |
| rubber_tree | 800×800 | Gongbi | 0.34 | 0.42 | 0.35 | 8.01 | 7.63 | 22.20 | 26.86 | 45.04 | 37.23 |
| rubber_tree | 800×800 | Sumi-e | 0.34 | 0.42 | 0.35 | 8.42 | 8.06 | 23.56 | 28.09 | 42.44 | 35.61 |
| rubber_tree | 800×800 | Impasto | 0.34 | 0.42 | 0.35 | 8.38 | 7.89 | 23.19 | 27.54 | 43.11 | 36.31 |
| rubber_tree | 1920×1080 | Photo | 0.34 | 0.42 | 0.35 | 0.00 | 7.50 | 14.86 | 17.95 | 67.29 | 55.70 |
| rubber_tree | 1920×1080 | Herbarium | 0.34 | 0.42 | 0.35 | 8.13 | 7.77 | 23.25 | 27.51 | 43.01 | 36.35 |
| rubber_tree | 1920×1080 | Gongbi | 0.34 | 0.42 | 0.35 | 7.97 | 7.76 | 22.49 | 26.75 | 44.46 | 37.39 |
| rubber_tree | 1920×1080 | Sumi-e | 0.35 | 0.42 | 0.35 | 8.21 | 7.78 | 22.75 | 27.29 | 43.96 | 36.64 |
| rubber_tree | 1920×1080 | Impasto | 0.34 | 0.42 | 0.35 | 7.98 | 7.52 | 22.04 | 26.97 | 45.36 | 37.08 |
| golden_pothos | 800×800 | Photo | 0.06 | 0.33 | 0.21 | 0.00 | 5.17 | 10.33 | 11.91 | 96.84 | 83.96 |
| golden_pothos | 800×800 | Herbarium | 0.06 | 0.33 | 0.21 | 7.07 | 6.61 | 17.86 | 19.61 | 55.98 | 50.98 |
| golden_pothos | 800×800 | Gongbi | 0.06 | 0.33 | 0.21 | 7.11 | 6.57 | 17.77 | 19.82 | 56.26 | 50.45 |
| golden_pothos | 800×800 | Sumi-e | 0.06 | 0.34 | 0.21 | 7.81 | 7.35 | 21.36 | 25.81 | 46.82 | 38.74 |
| golden_pothos | 800×800 | Impasto | 0.06 | 0.33 | 0.21 | 7.86 | 7.38 | 21.61 | 25.87 | 46.28 | 38.65 |
| golden_pothos | 1920×1080 | Photo | 0.06 | 0.34 | 0.21 | 0.00 | 7.65 | 13.73 | 16.56 | 72.82 | 60.40 |
| golden_pothos | 1920×1080 | Herbarium | 0.06 | 0.34 | 0.21 | 8.31 | 8.11 | 22.45 | 27.38 | 44.55 | 36.52 |
| golden_pothos | 1920×1080 | Gongbi | 0.06 | 0.33 | 0.21 | 8.43 | 8.23 | 22.42 | 27.91 | 44.61 | 35.82 |
| golden_pothos | 1920×1080 | Sumi-e | 0.06 | 0.34 | 0.21 | 8.26 | 8.06 | 22.78 | 27.17 | 43.91 | 36.80 |
| golden_pothos | 1920×1080 | Impasto | 0.06 | 0.33 | 0.21 | 8.40 | 8.38 | 22.92 | 27.50 | 43.63 | 36.36 |
| green_pepper | 800×800 | Photo | 0.05 | 0.33 | 0.22 | 0.00 | 1.18 | 9.40 | 11.21 | 106.33 | 89.25 |
| green_pepper | 800×800 | Herbarium | 0.05 | 0.32 | 0.22 | 9.84 | 1.41 | 20.60 | 29.81 | 48.54 | 33.55 |
| green_pepper | 800×800 | Gongbi | 0.05 | 0.32 | 0.22 | 9.92 | 1.39 | 20.83 | 30.67 | 48.01 | 32.60 |
| green_pepper | 800×800 | Sumi-e | 0.05 | 0.32 | 0.22 | 10.54 | 1.34 | 20.61 | 30.67 | 48.51 | 32.60 |
| green_pepper | 800×800 | Impasto | 0.05 | 0.32 | 0.22 | 9.99 | 1.35 | 20.73 | 29.19 | 48.24 | 34.25 |
| green_pepper | 1920×1080 | Photo | 0.05 | 0.32 | 0.22 | 0.00 | 1.37 | 9.78 | 18.30 | 102.26 | 54.64 |
| green_pepper | 1920×1080 | Herbarium | 0.05 | 0.33 | 0.22 | 9.72 | 8.97 | 26.67 | 32.45 | 37.50 | 30.81 |
| green_pepper | 1920×1080 | Gongbi | 0.05 | 0.33 | 0.22 | 9.85 | 9.36 | 27.08 | 32.45 | 36.93 | 30.82 |
| green_pepper | 1920×1080 | Sumi-e | 0.05 | 0.33 | 0.22 | 9.84 | 9.45 | 27.60 | 32.43 | 36.23 | 30.84 |
| green_pepper | 1920×1080 | Impasto | 0.05 | 0.33 | 0.22 | 9.86 | 9.00 | 26.96 | 32.15 | 37.09 | 31.10 |
| lucky_bamboo | 800×800 | Photo | 0.06 | 0.35 | 0.19 | 0.00 | 8.22 | 16.28 | 21.97 | 61.41 | 45.52 |
| lucky_bamboo | 800×800 | Herbarium | 0.06 | 0.35 | 0.19 | 10.06 | 9.64 | 28.33 | 33.72 | 35.29 | 29.65 |
| lucky_bamboo | 800×800 | Gongbi | 0.06 | 0.35 | 0.19 | 9.89 | 9.57 | 28.09 | 32.55 | 35.60 | 30.72 |
| lucky_bamboo | 800×800 | Sumi-e | 0.06 | 0.36 | 0.19 | 9.82 | 9.19 | 27.11 | 32.37 | 36.88 | 30.89 |
| lucky_bamboo | 800×800 | Impasto | 0.06 | 0.35 | 0.19 | 9.83 | 9.17 | 27.20 | 32.26 | 36.77 | 31.00 |
| lucky_bamboo | 1920×1080 | Photo | 0.06 | 0.36 | 0.19 | 0.00 | 9.50 | 17.53 | 20.78 | 57.05 | 48.13 |
| lucky_bamboo | 1920×1080 | Herbarium | 0.06 | 0.35 | 0.19 | 10.00 | 9.90 | 28.50 | 32.80 | 35.08 | 30.49 |
| lucky_bamboo | 1920×1080 | Gongbi | 0.06 | 0.36 | 0.19 | 9.89 | 9.94 | 27.71 | 32.96 | 36.08 | 30.34 |
| lucky_bamboo | 1920×1080 | Sumi-e | 0.06 | 0.36 | 0.19 | 10.06 | 9.62 | 27.02 | 33.32 | 37.01 | 30.02 |
| lucky_bamboo | 1920×1080 | Impasto | 0.06 | 0.35 | 0.19 | 9.94 | 9.64 | 27.64 | 32.85 | 36.18 | 30.44 |
| white_flag_bush | 800×800 | Photo | 0.07 | 0.93 | 0.21 | 0.00 | 8.97 | 16.90 | 20.95 | 59.17 | 47.73 |
| white_flag_bush | 800×800 | Herbarium | 0.07 | 0.92 | 0.21 | 9.70 | 9.44 | 28.12 | 32.49 | 35.56 | 30.77 |
| white_flag_bush | 800×800 | Gongbi | 0.07 | 0.93 | 0.21 | 9.85 | 9.46 | 28.27 | 32.78 | 35.37 | 30.51 |
| white_flag_bush | 800×800 | Sumi-e | 0.07 | 0.92 | 0.21 | 9.98 | 9.52 | 27.82 | 33.52 | 35.94 | 29.83 |
| white_flag_bush | 800×800 | Impasto | 0.07 | 0.92 | 0.21 | 9.83 | 9.20 | 28.23 | 33.05 | 35.43 | 30.26 |
| white_flag_bush | 1920×1080 | Photo | 0.07 | 0.93 | 0.21 | 0.00 | 9.12 | 17.78 | 20.56 | 56.24 | 48.64 |
| white_flag_bush | 1920×1080 | Herbarium | 0.07 | 0.93 | 0.21 | 10.18 | 9.56 | 29.11 | 34.46 | 34.35 | 29.02 |
| white_flag_bush | 1920×1080 | Gongbi | 0.07 | 0.92 | 0.21 | 10.36 | 9.66 | 29.54 | 36.72 | 33.86 | 27.24 |
| white_flag_bush | 1920×1080 | Sumi-e | 0.07 | 0.92 | 0.20 | 11.03 | 9.90 | 30.11 | 40.51 | 33.21 | 24.69 |
| white_flag_bush | 1920×1080 | Impasto | 0.07 | 0.96 | 0.21 | 11.44 | 10.02 | 30.36 | 35.42 | 32.93 | 28.23 |

## Rig startup in seconds

Cold starts begin with decoded input assets. M1 includes the periodic contact bake. The CPU numbers came from the reference pass after bridge optimization. Later graph and packing optimizations are included in the P2 build. CUDA context creation and compiling the shared library are outside all four measurements. A cached start includes reading the uncompressed NPZ, checking SHA-256, pinning, uploading and synchronizing. Cache writes are separate.

| Specimen | Splats | M1 | M3 | P2 uncached | P2 cached | M3 / cached |
|---|---:|---:|---:|---:|---:|---:|
| ficus | 335,638 | 97.425 | 7.204 | 4.718 | 0.723 | 10.0× |
| brassica | 242,754 | 55.594 | 6.348 | 4.468 | 0.494 | 12.8× |
| cotton_rose | 110,081 | 11.472 | 1.589 | 1.282 | 0.239 | 6.6× |
| rubber_tree | 127,002 | 14.946 | 1.888 | 1.603 | 0.269 | 7.0× |
| golden_pothos | 62,193 | 11.685 | 0.750 | 0.463 | 0.126 | 6.0× |
| green_pepper | 56,879 | 13.326 | 1.061 | 0.495 | 0.122 | 8.7× |
| lucky_bamboo | 87,751 | 9.975 | 1.005 | 0.606 | 0.186 | 5.4× |
| white_flag_bush | 110,165 | 51.113 | 1.490 | 0.865 | 0.242 | 6.2× |

## Peak gust and stock SH3 reload

The position columns give P99 and maximum Euclidean error in units of the active surface spacing. The reference uses CPU M3 and the registered refined-child transport. Both render the same 800² held-out camera. The five count columns cover violations on the reloaded float32 file. The last column counts profiler transfer events across one photo and four NPR calls.

| Specimen | Centers P99 / max | Curves P99 / max | PSNR dB | MAE | 2D | 3D | Sheet | Stem | Weld >3 sp | Transfers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ficus | 0.0004413 / 0.0005521 | 0.0004433 / 0.0005618 | 51.735 | 0.00022649 | 0 | 0 | 0 | 0 | 0 | 0 |
| brassica | 0.0001028 / 0.0027109 | 0.0001045 / 0.0001448 | 61.068 | 0.00006457 | 0 | 0 | 0 | 0 | 0 | 0 |
| cotton_rose | 0.0003102 / 0.0060342 | 0.0003041 / 0.0003371 | 58.289 | 0.00008041 | 0 | 0 | 0 | 0 | 0 | 0 |
| rubber_tree | 0.0001681 / 0.0069423 | 0.0001656 / 0.0001935 | 56.168 | 0.00006954 | 0 | 0 | 0 | 0 | 0 | 0 |
| golden_pothos | 0.0001209 / 0.0001818 | 0.0001153 / 0.0001676 | 64.562 | 0.00003854 | 0 | 0 | 0 | 0 | 0 | 0 |
| green_pepper | 0.0001851 / 0.0003036 | 0.0001669 / 0.0002173 | 62.755 | 0.00004271 | 0 | 0 | 0 | 0 | 0 | 0 |
| lucky_bamboo | 0.0001318 / 0.0001387 | 0.0001305 / 0.0001465 | 61.147 | 0.00008609 | 0 | 0 | 0 | 0 | 0 | 0 |
| white_flag_bush | 0.0001102 / 0.0001999 | 0.0001424 / 0.0001811 | 60.986 | 0.00004417 | 0 | 0 | 0 | 0 | 0 | 0 |

## Snapshot cost and certification corrections

Each entry times a separate on-demand export including posing, factor decomposition, serialization, reload and CPU certification. The CPU audit uses the full-precision registered parent charts. Float32 child centers can shift across a bound on disk. The export path contracts affected rows and audits the file again. Playback parity uses the uncorrected GPU frame.

| Specimen | Snapshot seconds | Active leaf rows | Leaf corrections | Stem corrections | Max weld extension (sp) |
|---|---:|---:|---:|---:|---:|
| ficus | 8.568 | 153124 | 6 | 0 | 0.073096 |
| brassica | 5.601 | 108683 | 1 | 0 | 0.088817 |
| cotton_rose | 1.877 | 59488 | 0 | 0 | 0.082044 |
| rubber_tree | 4.840 | 92186 | 1 | 0 | 0.080743 |
| golden_pothos | 2.768 | 35717 | 3 | 0 | 0.071988 |
| green_pepper | 2.535 | 34696 | 1 | 0 | 0.070289 |
| lucky_bamboo | 1.387 | 40834 | 0 | 0 | 0.070527 |
| white_flag_bush | 2.921 | 61301 | 4 | 0 | 0.076567 |

## Scope and reproducibility

The camera moves during the two-specimen capture. Its readout measures the combined synchronized playback of both plants, including both styles during crossfades. The movie and GIF have fixed presentation rates. Frame downloads, overlays, disk writes and video encoding are excluded. The JSON records each capture interval and its separate RGB download.

The geometry implementation uses PyTorch CUDA storage and custom CUDA kernels, including a single-block depth sweep, one serial chord integration per leaf in parallel, fused tier kernels, and sparse atomic Jacobi corrections. These kernels use the installed RaDe-GS forward ABI and default CUDA stream. A bounded tile buffer exposes an overflow flag checked by the benchmark. Extreme camera zooms can require a larger budget.

The material atlas travels by inverse transpose. The nearest rest segment seeds a full posed segment scan with conservative box rejection. A square-root rank-one update preserves thin directions. The stock audit reconstructs the posed charts and tube on the CPU and runs the independent reload certifier. It certifies the peak frame only.

The raster input audit compares the installed scales and rotations path against the exact GPU-packed covariance and also records the difference from the CPU PLY loader’s float32 covariance. Identical images have zero MAE and a null PSNR in JSON.

Run from the repository root with the released rank 1 and master assets, CUDA toolkit, the matching RaDe-GS extension and FFmpeg available.

```bash
source scripts/environment.sh
"$py" scripts/run_siggraph_p2_gpu_benchmark.py
```
