# SIGGRAPH v08 GitHub Push & P2 GPU-Resident Botanical Runtime Audit Report

> [!IMPORTANT]
> **Two Milestones Completed & Independently Verified (`2026-12-13`)**:
> 1. **GitHub Push of SIGGRAPH v08 (`8c4634d`)**: Published cleanly to `git@github.com:mengguo311/FeatureLineRendering.git` on new feature branch [`siggraph-bound-to-bloom-veins-v08`](https://github.com/mengguo311/FeatureLineRendering/tree/siggraph-bound-to-bloom-veins-v08) (commit [`51f4fd96`](https://github.com/mengguo311/FeatureLineRendering/commit/51f4fd961dc85399613dd8f60098adebeee255bf), `0` broken links, `0` local path leaks, `0` prohibited `.ply/.npz/.mp4`, `132/132` SHA-256 manifest checks passed).
> 2. **P2 GPU-Resident Real-Time Botanical Playback (`859f5bc`)**: Implemented by `gpt-6.3-astra` on local branch `siggraph/bound-veins-v08` with custom CUDA kernels ([botanical_playback.cu](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_playback.cu), [botanical_gpu_runtime.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_gpu_runtime.py)), audited across `8` pure botanical species × `9,600` synchronized GPU frames (`0` host transfers), `0` reloaded stock SH3 violations, and independently verified with **`127/127` passing pytest tests** (`0` `SyntaxWarning`).

---

## 1. Part A — Verified GitHub Push Receipt (SIGGRAPH v08)

| Audit Item | Result |
|---|---|
| Target Repository | `git@github.com:mengguo311/FeatureLineRendering.git` |
| Published Branch | [`siggraph-bound-to-bloom-veins-v08`](https://github.com/mengguo311/FeatureLineRendering/tree/siggraph-bound-to-bloom-veins-v08) |
| Remote Commit SHA (`git ls-remote` verified) | [`51f4fd961dc85399613dd8f60098adebeee255bf`](https://github.com/mengguo311/FeatureLineRendering/commit/51f4fd961dc85399613dd8f60098adebeee255bf) |
| Source Workspace Commit | `8c4634d` (`siggraph/bound-veins-v08`, SIGGRAPH Sprints 1–4) |
| Publication Footprint | `34` files changed (`+12.31 MB`), `133` total publication files (`52.17 MB`) |
| Markdown & Link Audit | `17` Markdown files / `124` links → **`0` broken links**, **`0` local path leaks** |
| Binary Hygiene & Integrity | **`0` tracked `.ply/.npz/.mp4`**, **`132/132` SHA-256 manifest checksums verified**, `729` server-only binaries indexed in `ASSETS_SERVER_ONLY.json` |
| Gallery / README Entry | [`docs/brep_edge_gs_unified`](https://github.com/mengguo311/FeatureLineRendering/tree/siggraph-bound-to-bloom-veins-v08/docs/brep_edge_gs_unified) |

---

## 2. Part B — P2 GPU-Resident Botanical Runtime Architecture (`859f5bc`)

Committed locally on `siggraph/bound-veins-v08` as `859f5bcbb51c1af48ed527c40d9b02b33ba0cb06` (`16` files changed, zero modifications to `main`, `opt/line-npr-brep-gs`, `opt/botanical-specialist`, or any of the 7 read-only upstream repositories).

```mermaid
flowchart LR
    A["Cached Rig NPZ<br/>(0.12-0.72 s incl. SHA-256 + upload)"] --> B["CUDA M3 Stem Sweep<br/>(0.05-0.35 ms)"]
    B --> C["Parallel Leaf Chord + Curves<br/>+ Atomic Jacobi Weld<br/>(0.32-0.93 ms)"]
    C --> D["GPU Whole-Boundary LogDet Bounds<br/>+ Packed cov3D_precomp<br/>(0.19-0.41 ms)"]
    D --> E{"Render Mode"}
    E -->|Photo SH3| F["Device-Side Scan/Radix Sort<br/>+ RaDe-GS Forward (0 Host Sync)<br/>(1.2-23.1 ms)"]
    E -->|Botanical NPR| G["Surface Alpha Pass + Ribbon Assembly<br/>+ Joint Depth-Sorted Render<br/>(14.0-46.5 ms)"]
    D -.->|On-Demand Export| H["Stock float32 SH3 .ply<br/>+ Independent CPU Certifier<br/>(0 Violations)"]
```

### Core Technical Implementations
1. **Resident CUDA Geometry & Mechanics ([botanical_playback.cu](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_playback.cu), 616 LOC)**:
   - Single-block depth-ordered `M3` stem tree sweep;
   - Parallel per-leaf chord integration & co-rotational curve vertex transport;
   - Fused tier collar interpolation and sparse atomic Jacobi weld reconciliation;
   - GPU-resident whole-boundary Mahalanobis / LogDet contraction with conservative bounding-box segment rejection and square-root rank-one covariance updates preserving thin leaf directions;
   - Exact GPU `cov3D_precomp` packing (`J Σ0 Jᵀ`), giving bit-for-bit raster parity with `scales + rotations` without CPU eigendecomposition on playback frames;
   - Device-side prefix scan and CUB radix sort calling the installed RaDe-GS forward CUDA kernels directly with a bounded tile buffer and overflow flag, eliminating the training wrapper's hidden synchronous host tile-count readback (`0` host transfers across all `9,600` benchmarked frames).
2. **Resident Runtime & Verified Rig Cache ([botanical_gpu_runtime.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_gpu_runtime.py), 1,059 LOC)**:
   - Pre-baked GPU rig buffers cached as uncompressed `.npz` (`allow_pickle=False`) with SHA-256 integrity verification and pinned host-to-device upload;
   - Bridge/graph optimizations also accelerated uncached startup (`ficus`: `24.5 s` original `M3` → `7.204 s` post-bridge-opt CPU `M3` → `4.718 s` uncached P2 → **`0.723 s` cached P2**).

---

## 3. P2 Benchmark Results (NVIDIA RTX A6000, Shared GPU, 9,600 Frames)

![P2 GPU-Resident Botanical Playback Benchmark](../figures/p2_gpu_realtime_benchmark.png)

> [!NOTE]
> **Strict Honest Measurement Protocol**: Measured on shared RTX A6000 (`CUDA_VISIBLE_DEVICES=0`). Every cell runs `30` warmup frames + `120` timed phases across a full wind cycle with `torch.cuda.synchronize()` bracketing every single wall-clock frame interval. FPS is the reciprocal of median synchronized frame time; stage medians come from CUDA events. Frame downloads, overlays, and encoding are excluded from runtime latency and logged separately (`3.10 ms` median RGB download for the two-plant showcase). Full raw data: [SIGGRAPH_P2_GPU_TABLES.md](../results/SIGGRAPH_P2_GPU_TABLES.md) and [SIGGRAPH_P2_GPU_REPORT.json](../ASSETS_SERVER_ONLY.json) (server-only archive).

### 3.1 Real-Time Playback Matrix (`8` Pure Botanical Species)

| Specimen | Splats | `M3`+Curves+Bounds (ms) | `800²` Photo Med / P95 (ms) | `800²` Photo FPS | `1080p` Photo FPS | `800²` 4-Style NPR FPS Range | `800²` Photo ≤ 33.3 ms P95 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `green_pepper` | 56,879 | **0.60** | 9.40 / 11.21 | **106.3** | **102.3** | 48.0 – 48.5 | PASS |
| `golden_pothos` | 62,193 | **0.60** | 10.33 / 11.91 | **96.8** | **72.8** | 46.3 – 56.3 | PASS |
| `cotton_rose` | 110,081 | **0.93** | 12.08 / 16.38 | **82.8** | **59.1** | 44.5 – 51.0 | PASS |
| `rubber_tree` | 127,002 | **1.12** | 14.62 / 17.12 | **68.4** | **67.3** | 42.4 – 45.0 | PASS |
| `lucky_bamboo` | 87,751 | **0.60** | 16.28 / 21.97 | **61.4** | **57.0** | 35.3 – 36.9 | PASS |
| `white_flag_bush` | 110,165 | **1.21** | 16.90 / 20.95 | **59.2** | **56.2** | 35.4 – 35.9 | PASS |
| `brassica` | 242,754 | **1.33** | 24.91 / 31.65 | **40.1** | **40.0** | 22.1 – 23.7 | PASS |
| `ficus` | 335,638 | **1.21** | 26.59 / 32.22 | **37.6** | **32.5** | 18.3 – 18.9 | PASS |

- **Physics + Curve Transport + Whole-Boundary LogDet Bounds** run in **`0.60 – 1.33 ms`** across all `8` species (`ficus`: **`1.21 ms`** vs CPU `M3` **`3,182.26 ms`** — **`2,630×` speedup**!).
- **8/8 Photo cases** at `800×800` pass the `≤ 33.3 ms` P95 (30 FPS) real-time gate; **5/8 species exceed 60 FPS** median (`green_pepper` `106.3 FPS`, `golden_pothos` `96.8 FPS`, `cotton_rose` `82.8 FPS`, `rubber_tree` `68.4 FPS`, `lucky_bamboo` `61.4 FPS`).
- **22/32 NPR cases** at `800×800` pass `≤ 33.3 ms` P95 (`35.3 – 56.3 FPS` across all 6 medium plants in `Herbarium`, `Gongbi`, `Sumi-e`, and `Impasto`).

### 3.2 Startup Acceleration (`M1` → `M3` → P2 Uncached → P2 Cached)

| Specimen | Splats | `M1` Cold (s) | CPU `M3` (s) | P2 Uncached (s) | P2 Cached (s) | Speedup (`M3` / Cached) |
|---|---:|---:|---:|---:|---:|---:|
| `ficus` | 335,638 | 97.425 | 7.204 | 4.718 | **0.723** | **10.0×** (`33.9×` vs pre-opt `24.5 s`) |
| `brassica` | 242,754 | 55.594 | 6.348 | 4.468 | **0.494** | **12.8×** |
| `cotton_rose` | 110,081 | 11.472 | 1.589 | 1.282 | **0.239** | **6.6×** |
| `rubber_tree` | 127,002 | 14.946 | 1.888 | 1.603 | **0.269** | **7.0×** |
| `golden_pothos` | 62,193 | 11.685 | 0.750 | 0.463 | **0.126** | **6.0×** |
| `green_pepper` | 56,879 | 13.326 | 1.061 | 0.495 | **0.122** | **8.7×** |
| `lucky_bamboo` | 87,751 | 9.975 | 1.005 | 0.606 | **0.186** | **5.4×** |
| `white_flag_bush` | 110,165 | 51.113 | 1.490 | 0.865 | **0.242** | **6.2×** |

All `8/8` specimens beat both the `< 5 s` uncached gate (`0.463 – 4.718 s`) and the `< 1 s` cached gate (`0.122 – 0.723 s`, including SHA-256 check, pinned transfer, and CUDA sync).

### 3.3 GPU-vs-CPU Peak-Gust Parity & Independent Stock SH3 Reload Certification

| Specimen | Max Center Error (sp) | Max Curve Error (sp) | Render Parity PSNR (dB) | RGB MAE | Reload Violations (`2D / 3D / Sheet / Stem / Weld > 3 sp`) | Max Weld (sp) | Host Transfers |
|---|---:|---:|---:|---:|:---:|---:|---:|
| `ficus` | 0.000552 | 0.000562 | **51.74** | 0.000226 | `0 / 0 / 0 / 0 / 0` | 0.0731 | **0** |
| `brassica` | 0.002711 | 0.000145 | **61.07** | 0.000065 | `0 / 0 / 0 / 0 / 0` | 0.0888 | **0** |
| `cotton_rose` | 0.006034 | 0.000337 | **58.29** | 0.000080 | `0 / 0 / 0 / 0 / 0` | 0.0820 | **0** |
| `rubber_tree` | 0.006942 | 0.000194 | **56.17** | 0.000070 | `0 / 0 / 0 / 0 / 0` | 0.0807 | **0** |
| `golden_pothos` | 0.000182 | 0.000168 | **64.56** | 0.000039 | `0 / 0 / 0 / 0 / 0` | 0.0720 | **0** |
| `green_pepper` | 0.000304 | 0.000217 | **62.76** | 0.000043 | `0 / 0 / 0 / 0 / 0` | 0.0703 | **0** |
| `lucky_bamboo` | 0.000139 | 0.000147 | **61.15** | 0.000086 | `0 / 0 / 0 / 0 / 0` | 0.0705 | **0** |
| `white_flag_bush` | 0.000200 | 0.000181 | **60.99** | 0.000044 | `0 / 0 / 0 / 0 / 0` | 0.0766 | **0** |

- All `8/8` species pass `< 0.01 sp` max Euclidean position error (`0.000139 – 0.006942 sp`) and `> 51 dB` GPU-vs-CPU peak-gust render parity (`51.74 – 64.56 dB`).
- During on-demand float32 stock SH3 `.ply` snapshot export (`1.39 – 8.57 s`), `16` total leaf rows across all 8 plants (`0 – 6` per plant) shifted infinitesimally across a float32 disk-quantization boundary and were automatically contracted before final write, yielding **`0` violations across every single reloaded `.ply` audit metric**.

---

## 4. Visual Media & Independent Verification Audit

### P2 Deliverables
- **Benchmark & Error-Map Figure**: [p2_gpu_realtime_benchmark.png](../figures/p2_gpu_realtime_benchmark.png) (`426 KB`)
- **Two-Plant Live 360° Orbit + Wind + Style-Switch Video**: [p2_realtime_orbit_wind_npr_60fps.mp4](../ASSETS_SERVER_ONLY.json) (server-only archive) (`1600×900`, `180` frames, `60.00 FPS` encoded presentation rate, `4.5 MB`)
- **Animated Preview GIF**: [p2_realtime_orbit_wind_npr_20fps.gif](../figures/p2_realtime_orbit_wind_npr_20fps.gif) (`960×540`, `60` frames, `20.0 FPS`, `4.3 MB`)

### Independent Verification Receipts
- **Independent Test Suite**: Executed `"$py" -m pytest -W error::SyntaxWarning tests/` → **`127 passed in 69.72s`** (`0` failures, `0` `SyntaxWarning`; +6 new P2 CUDA/cache/parity/reload tests in [test_brep_unified.py](../../../experiments/brep_edge_gs_unified/tests/test_brep_unified.py)).
- **Visual & Stream Checks**: Directly inspected [p2_gpu_realtime_benchmark.png](../figures/p2_gpu_realtime_benchmark.png) and extracted keyframes (`f00`, `f15`, `f30`, `f45`) of the simultaneous `Ficus` + `Cotton Rose` 360° orbit showing live `SH3 → Gongbi → Sumi-e → Herbarium` transitions with clean HUD telemetry and near-black `10×` GPU-vs-CPU error maps.
- **Isolation & Repo Hygiene**: Verified `0` modified files across all 7 read-only upstream directories, protected branches (`main` @ `3f442e0`, `opt/line-npr-brep-gs` @ `bcdadcb`, `opt/botanical-specialist` @ `5e89243`) untouched, `0` tracked `.ply/.npz` in `859f5bc`, and [FINAL_VERIFICATION_RECEIPT.json](../results/FINAL_VERIFICATION_RECEIPT.json) updated (`"passed": true`).

---

## 5. Honest Remaining Limitations & Next Options

> [!WARNING]
> **Disclosed Performance & Scope Boundaries**:
> 1. **Dense-Crown Rasterizer Bottleneck**: While deformation + curves + bounds take only **`1.21–1.33 ms`** on dense crowns (`ficus` 335k, `brassica` 242k), their `800²` Photo P95 (`32.22 / 31.65 ms`) and `800²` NPR (`18.3–23.7 FPS`) are bounded by the two-pass surface alpha-coverage render + joint depth-sorted RaDe-GS rasterizer rather than our physics/bounds kernels.
> 2. **Dual-Plant Crossfade Video Rate**: The simultaneous two-plant showcase (`Ficus` + `Cotton Rose` with live style crossfades) measured `87.10 ms` median (`11.48 FPS` combined crossfade playback; `~26 FPS` during dual-plant SH3); `60 FPS` on the MP4 is an encoded presentation rate, explicitly disclosed in `SIGGRAPH_P2_GPU_TABLES.md` and the HUD.
> 3. **CUDA Forward ABI**: The custom device-side scan/sort raster wrapper targets the installed RaDe-GS forward ABI with a bounded tile buffer (overflow flag checked per frame).
> 4. **Source revision** — The P2 results correspond to `859f5bc` on `siggraph/bound-veins-v08`. The [publication manifest](../PUBLICATION_MANIFEST.json) records the source SHA and checksums for the GitHub copy.
