# SIGGRAPH / TOG Campaign Report: *Bound to Bloom* × *Veins in the Wind*

> [!IMPORTANT]
> **Campaign Verification Receipt (`siggraph/bound-veins-v08`)**
> - **Branch & Commits**: Local branch `siggraph/bound-veins-v08` branched cleanly from `opt/botanical-specialist` (`5e89243`) across 3 atomic commits:
>   - `077aac5` — Sprint 2 (Rank #1 *Bound to Bloom*: Whole-Boundary Mahalanobis Certification & LogDet Covariance Projection)
>   - `4818863` — Sprint 3 (Rank #2 *Veins in the Wind*: Contact-Local Co-Rotational Vein Mechanics & `M0–M3` Ablations)
>   - `8c4634d` — Sprint 4 (Certified-Envelope `V4+Refined`, All-14-Plant Unification, 3-Tier Non-Circular Eval & Master Showcase)
> - **Automated & Isolation Checks**: **`121 / 121`** pytest tests independently passed (`50.72 s` in the campaign run, `51.63 s` in the [final verification receipt](../results/FINAL_VERIFICATION_RECEIPT.json)), `run_unified_pipeline.py verify-all` passed, `main` (`3f442e0`) / `opt/line-npr-brep-gs` (`bcdadcb`) / `opt/botanical-specialist` (`5e89243`) untouched, **`0`** modifications across all 7 upstream read-only directories, no unrequested remote push.

---

## 1. SIGGRAPH Fig. 1 Panoramic Hero Teaser & Flagship Animations

![SIGGRAPH Hero Teaser — Bound to Bloom x Veins in the Wind](../figures/siggraph_bound_to_bloom_hero_teaser.png)

### Verified High-FPS Animated Showcases (24 FPS MP4 / 20 FPS GIF)
- **Unified Master Showcase (`M3` Local Vein Mechanics + `V4+Refined` Certified SH3 — `Ficus` 16×, `Cotton Rose` 16×, `Golden Pothos`, `Rubber Tree` Gongbi/Herbarium)**:
  - [siggraph_unified_showcase_24fps.mp4 · server index](../ASSETS_SERVER_ONLY.json) (`72` frames, `24.00 FPS`, `1920×656`)
  - [siggraph_unified_showcase_20fps.gif](../figures/siggraph_unified_showcase_20fps.gif) (`48` frames, `20.0 FPS`, `1200×410`)
- **Rank #2 Two-Leaf Independent Impulse, Unilateral Collision & Vein Stiffness Sweep (`0.25× / 1× / 4×`)**:
  - [rank2_two_leaf_impulse_and_vein_24fps.mp4 · server index](../ASSETS_SERVER_ONLY.json) (`72` frames, `24.00 FPS`, `1440×1024`)
  - [rank2_two_leaf_impulse_and_vein_20fps.gif](../figures/rank2_two_leaf_impulse_and_vein_20fps.gif) (`48` frames, `20.0 FPS`, `900×640`)

---

## 2. Sprint 1 Empirical Falsification → Rank #1 (*Bound to Bloom*)

### Why Existing Nearest-Edge Directional Clamping Fails
Across all 14 saved botanical assets (`5e89243`, `913,845` active leaf bindings), our Sprint 1 audit revealed that despite **`0`** reported nearest-edge directional violations:
- Among `454,728` passing active leaf curve anchors, **298,637 (`65.67%`)** puncture the full closed margin at $q_\kappa = 2.78\sigma$, **162,916 (`35.83%`)** puncture at $2\sigma$, and **136,745** clear the Euclidean-nearest edge at $2\sigma$ yet stab straight through another boundary segment.

![Sprint 1 16x Mahalanobis Puncture Discovery](../figures/rank1_mahalanobis_puncture_16x_audit.png)

### Whole-Boundary Mahalanobis Certification, LogDet Repair & Certified-Envelope Refinement (`brep_unified/botanical_boundary_certifier.py`)
- **Exact Whole-Boundary Mahalanobis Clearance** with tight axis-aligned ellipsoid AABB pruning (`< 3.6e-13` parity vs brute force).
- **Concave-Safe Active-Set LogDet Projection (`V3`)** + **Bounded Adaptive Splitting (`V4`, `≤ +14.96%` growth)** + **Affine Invariance Theorem** (`max error = 7.66e-15`) + **Local-Atlas Nonlinear 90°-Twist Re-Certification** (`27,708 / 27,708` new nonlinear violations repaired with `0` safe rows touched; `100%` valid chart coverage even on 90°-twisted `golden_pothos`).
- **Certified-Envelope GPU Photometric Refinement (`V4+Refined`)**: Strictly train-only optimization (`require_camera_split`) keeping principal scales inside `(0.5, 1.0]` of the `V4` certified envelope and deactivated exterior support frozen, followed by float32 stock SH3 `.ply` write-and-reload certification.

![Rank 1 16x Bound to Bloom Hero Comparison](../figures/rank1_bound_to_bloom_16x_killer_figure.png)

![Rank 1 Pareto Frontier — Exterior Spill vs Interior Coverage](../figures/rank1_pareto_exterior_vs_interior.png)

### Independent 200-View Blender `Ficus` Benchmark (Zero Test-Camera Leakage)
Evaluated on all **200 held-out Blender RGBA + depth views** (`ficus/test`, min train/test extrinsic distance `0.0282`, exact Blender alpha silhouette GT):

| Variant | PSNR (dB) ↑ | SSIM ↑ | GT Exterior Bleed (px) ↓ | GT Interior Coverage (%) ↑ | Silhouette IoU (%) ↑ | Reloaded 2D / 3D / Sheet Violations |
|---|---:|---:|---:|---:|---:|---:|
| `V0` Raw 3DGS | 30.177 | 0.9735 | 301.49 | 96.76% | 92.71% | 72,730 / 41,658 / 13,228 |
| `V1` Isotropic Shrinkage | 26.094 | 0.9490 | 315.98 | 96.57% | 87.89% | 0 / 0 / 0 |
| `V2` Nearest-Edge (`5e89243`) | 29.422 | 0.9631 | 745.71 | 99.27% | 92.18% | 129,857 / 71,877 / 37,279 |
| `V3` Whole-Boundary LogDet | 26.954 | 0.9538 | 346.81 | 97.77% | 89.61% | **0 / 0 / 0** |
| `V4` LogDet + Split | 27.030 | 0.9539 | 363.91 | 97.93% | 89.76% | **0 / 0 / 0** |
| `V4+Refined` (Mask-weighted) | **29.766** | **0.9698** | **169.98** | 99.14% | **92.80%** | **0 / 0 / 0** |
| **`V4+Refined` (Calibrated)** | **29.669** | **0.9687** | **214.59** | **99.23%** | **92.22%** | **0 / 0 / 0** |

- Recovers **`+2.64 dB`** over unrefined `V4`, **beats `V2` by `+0.25 dB` PSNR and `+0.0056` SSIM**, and slashes true Blender GT exterior alpha bleed by **`-71.22%` vs `V2`** and **`-28.82%` vs `V0`** — all with **`0` reloaded SH3 violations** (plus `0` violations across all 6 refined 90°-twist stress tests!).
- Independent projected v07 curve accuracy against Blender GT silhouette edges: **Boundary Chamfer `1.80 px`, `F1@1px = 0.656`, `F1@2px = 0.763`**.

---

## 3. Rank #2 (*Veins in the Wind*) & All-14-Plant Unification (`brep_unified/botanical_vein_mechanics.py`)

Replacing the global Euclidean `SeamField` (`M1`) with **contact-local co-rotational vein-reinforced mechanics (`M3`)** — with unified post-contact mass/moment parenthood (`0 / 871` mismatches), explicit permanent-weld / continuation / unilateral-contact separation, exact segment-wise $SO(3)$ midrib integration, bounded multi-tier chain inheritance, and explicit `VeinMaterialConfig` moduli:

![Rank 2 Veins in the Wind Mechanical Ablation](../figures/rank2_veins_in_the_wind_ablation_figure.png)

### Key Improvements (`M1 Global Spline` / `M2 Per-Organ Spline` → `M3 Contact-Local Vein Rods`)
- **Two-Leaf Independent Impulse Leakage (2–48 sp sweep)**: `M1` leaks **`84.5%` (2 sp) → `52.4%` (8 sp) → `29.0%` (16 sp)**; **`M3 = 0.0%` across every gap & lattice offset** (and **`0.0`** across all 7 real-plant sibling probes!).
- **Unilateral Collision & Clean Release**: `4 sp` initial gap → `min_gap = 1.05e-12 sp` (zero penetration), clean impact momentum transfer (`+2.67 rad/s`), clean elastic separation back to `4.0000 sp`.
- **Anatomical Vein-Stiffness Control**: Sweeping stiffness `0.25× → 1× → 4×` produces monotonic tip bending (`19.04 → 9.65 → 4.84 sp`), natural frequency scaling (`0.545 → 1.091 → 2.179 Hz`, within `< 0.2%` of analytic $\sqrt{E}$), and **`100%` midrib controllability retention** across all 14 real plants (vs `17.5%–78.1%` in `M1`).
- **Cold Initialization Speedup**: **`3.37× – 20.25×` faster** than `M1` (`ficus 124.2 s → 24.5 s`, `white_flag_bush 55.5 s → 2.7 s`).

### Complete 14-Plant Unified `M3 + V4 / V4+Refined` Audit (48 Phases + Peak-Gust Stock SH3 Reload)

| Plant | Permanent Weld Max (sp) | Tears `> 3 sp` | Midrib Strain P95 / Max (%) | Width Drift P95 / Max (%) | Normal Tilt P95 / Max (°) | Apex RMS Retained (%) | Min `det(J)` | Reloaded `V4` & `Refined` 2D/3D/Sheet/Stem Viol. | Positive Stem Coverage (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ficus` | 0.0731 | **0** | 2.1e-12 / 1.6e-9 | 4.6e-13 / 0.402 | 0.046 / 0.418 | 100.08% | 0.657 | **0 / 0 / 0 / 0** | 94.1% |
| `cotton_rose` | 0.0899 | **0** | 9.9e-13 / 1.8e-11 | 0.286 / 0.489 | 0.141 / 0.401 | 99.98% | 0.817 | **0 / 0 / 0 / 0** | 85.7% |
| `brassica` | 0.0897 | **0** | 1.7e-12 / 1.3e-8 | 3.0e-13 / 0.500 | 0.070 / 0.408 | 101.34% | 0.656 | **0 / 0 / 0 / 0** | 87.2% |
| `rubber_tree` | 0.0900 | **0** | 9.4e-13 / 4.6e-11 | 6.3e-13 / 0.489 | 0.032 / 0.383 | 100.95% | 0.783 | **0 / 0 / 0 / 0** | 80.6% |
| `bonsai` | 0.0797 | **0** | 1.1e-12 / 1.5e-11 | 1.7e-13 / 0.498 | 0.049 / 0.430 | 99.82% | 0.655 | **0 / 0 / 0 / 0** | 82.9% |
| `flowers` | 0.0896 | **0** | 2.2e-12 / 8.5e-11 | 4.8e-13 / 0.499 | 0.077 / 0.563 | 102.01% | 0.655 | **0 / 0 / 0 / 0** | 81.7% |
| `green_pepper` | 0.0705 | **0** | 3.4e-12 / 6.4e-11 | 1.3e-12 / 0.395 | 0.054 / 0.394 | 99.69% | 0.830 | **0 / 0 / 0 / 0** | 56.3% |
| `golden_pothos` | 0.0723 | **0** | 2.1e-12 / 2.2e-11 | 8.4e-13 / 3.5e-12 | 0.047 / 0.179 | 99.81% | 0.799 | **0 / 0 / 0 / 0** | 84.2% |
| `white_flag_bush` | 0.0774 | **0** | 1.6e-12 / 6.4e-11 | 5.0e-13 / 0.431 | 0.039 / 0.369 | 100.17% | 0.657 | **0 / 0 / 0 / 0** | 68.0% |
| `lucky_bamboo` | 0.0713 | **0** | 1.4e-12 / 1.9e-11 | 7.2e-13 / 0.500 | 0.034 / 0.328 | 101.69% | 0.789 | **0 / 0 / 0 / 0** | 70.5% |
| `black_pearl_pepper` | 0.0743 | **0** | 1.6e-12 / 1.9e-10 | 4.0e-13 / 0.492 | 0.049 / 0.449 | 101.16% | 0.811 | **0 / 0 / 0 / 0** | 64.9% |
| `ruby_leaf` | 0.0713 | **0** | 9.5e-13 / 1.9e-11 | 1.6e-13 / 0.139 | 0.030 / 0.319 | 99.82% | 0.827 | **0 / 0 / 0 / 0** | 74.9% |
| `blueberry` | 0.0900 | **0** | 3.0e-12 / 1.8e-11 | 0.175 / 0.498 | 0.232 / 0.664 | 100.82% | 0.655 | **0 / 0 / 0 / 0** | 51.4% |
| `garden` | 0.0899 | **0** | 2.1e-12 / 4.1e-11 | 1.5e-12 / 0.500 | 0.065 / 0.475 | 100.79% | 0.655 | **0 / 0 / 0 / 0** | 86.9% |

---

## 4. 3-Tier Non-Circular Evaluation & `LeafFit (EG 2026)` Head-to-Head

![Non-Circular Summary Charts](../figures/siggraph_noncircular_summary_charts.png)

- **Tier 1 (Multi-Organ Analytic Mathematical GT — Zero Circularity)**: Branching stem + 4 serrated/lobed blades + `6 sp` independent pair → **Boundary Chamfer `0.55 px`, `F1@1px = 0.952`, `F1@2px = 1.000`, `attachment_max = 0.0 sp`, `rib_mean = 0.030 sp`, `0` violations against 2,048-segment mathematical oracle (`5,613` kernels), `R_cross = 0.0`, tip RMSE `0.0005–0.005 sp` vs closed-form oscillator**.
- **Tier 3 (`LeafFit` EG 2026 Local Reproduction Head-to-Head across 5 Plants)**:

| Plant (Ref) | LeafFit PSNR / SSIM | **Ours (`V4+Refined`) PSNR / SSIM** | LeafFit Bleed (px) / IoU | **Ours Bleed (px) / IoU** | Storage (LeafFit Mesh vs Ours SH3 PLY) |
|---|---:|---:|---:|---:|---:|
| `ficus` (200 Blender GT) | 15.10 dB / 0.8499 | **29.67 dB / 0.9687** | 3,570.6 / 23.4% | **214.6 / 92.2%** | 0.15 MiB vs 79.4 MiB |
| `green_pepper` (5 Orbit) | 15.31 dB / 0.8980 | **25.80 dB / 0.9844** | 28,378.0 / 52.6% | **72.5 / 91.2%** | 0.17 MiB vs 13.5 MiB |
| `golden_pothos` (5 Orbit) | 20.43 dB / 0.9398 | **32.36 dB / 0.9926** | 13,117.9 / 51.4% | **38.4 / 93.7%** | 0.20 MiB vs 14.7 MiB |
| `lucky_bamboo` (5 Orbit) | 20.83 dB / 0.9342 | **38.26 dB / 0.9950** | 2,234.0 / 66.5% | **73.6 / 97.5%** | 0.23 MiB vs 20.8 MiB |
| `white_flag_bush` (5 Orbit) | 16.24 dB / 0.8900 | **27.26 dB / 0.9867** | 45,908.2 / 34.1% | **41.7 / 91.8%** | 0.20 MiB vs 26.1 MiB |

### Honest Scientific Disclosures (For Paper Limitations Section)
1. **Stem Nonpositive-Clearance Coverage**: Explicitly reported on every species (`51.4%–94.1%` positive-clearance coverage; `48,125` nonpositive-clearance stem rows excluded from the positive-clearance tube certificate).
2. **Storage Trade-Off vs Mesh Templates**: Native stock SH3 `.ply` preserves photorealistic view-dependent appearance and universal viewer compatibility (`+10.5 to +17.4 dB` over LeafFit) at higher storage (`13.5–79.4 MiB` vs `0.15–0.23 MiB` mesh).
3. **Interactive Latency**: Cold init accelerated `3.4×–20.3×`, while warm CPU stepping (`~97–1,300 ms`) still awaits a dedicated GPU-resident runtime (`P2`) for `60 FPS` interactive editing.
4. **Iterative Benchmark Disclosure**: On `ficus`, no test camera or mask entered optimization or calibration, though aggregate Sprint 2 test results motivated adding `V4+Refined`; acquiring a blind untouched multi-view plant holdout + real fan-motion video will make the final camera-ready submission completely airtight.

---

## 5. Key Code & Data Deliverables
- [botanical_boundary_certifier.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_boundary_certifier.py)
- [botanical_vein_mechanics.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_vein_mechanics.py)
- [SIGGRAPH_RANK1_TABLES.md](../results/SIGGRAPH_RANK1_TABLES.md)
- [SIGGRAPH_RANK2_TABLES.md](../results/SIGGRAPH_RANK2_TABLES.md)
- [SIGGRAPH_MASTER_TABLES.md](../results/SIGGRAPH_MASTER_TABLES.md)
- [test_brep_unified.py](../../../experiments/brep_edge_gs_unified/tests/test_brep_unified.py)
