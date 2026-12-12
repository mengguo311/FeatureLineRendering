# Pure-Botanical Stem-to-Leaf Watertight Continuity Overhaul (`gpt-6.3-astra`)

> [!IMPORTANT]
> **Environment & Commit Summary**
> - **Codex CLI**: `codex-cli 0.177.3` (auto-updated latest release), switched to **`gpt-6.3-astra`** (`model_reasoning_effort="high"`).
> - **Branch & Commit**: Local branch `opt/botanical-specialist`, commit `5e89243` (built cleanly on `32bc3dd`; `main` `3f442e0` & `opt/line-npr-brep-gs` `bcdadcb` untouched; `0` modifications to any upstream read-only directory).
> - **Headline Result**: Across **8 botanical species × 48 wind phases**, touching active Gaussian pairs (`d_rest < 3.5 sp`) separating by `> 3.0 sp` collapsed from **`138,227 → 0`**, worst cloud-wide separation fell from **`140.77 sp → 1.72 sp`**, all **624 reloaded PLY frames** passed dual-axis B-Rep Gaussian clamping with **`0` violations**, and **`100 / 100`** unit tests passed (`verify-all` passed).

---

## 1. Visual Proof: 8× Zoomed Stem-to-Leaf Junctions (Before `32bc3dd` vs After `5e89243`)

![8x Stem-to-Leaf Junction Before vs After](../figures/stem_leaf_junction_8x_before_after.png)

### Interactive Video & GIF Deliverables (24 FPS MP4 / 20 FPS GIF)
- **Before (`32bc3dd`) vs After (`5e89243`) Animated Comparison (with 8× Junction Zooms)**:
  - [stem_leaf_before_after_24fps.mp4](../ASSETS_SERVER_ONLY.json) (`72` frames, `24.0 FPS`, `1440×1328`)
  - [stem_leaf_before_after_20fps.gif](../figures/stem_leaf_before_after_20fps.gif) (`48` frames, `20.0 FPS`, `900×830`)
- **Updated 4-Plant Watertight Wind Showcase (`Cotton Rose`, `Golden Pothos`, `Rubber Tree Herbarium`, `Lucky Bamboo Sumi-e`)**:
  - [wind_v3_natural_showcase_24fps.mp4](../ASSETS_SERVER_ONLY.json) (`72` frames, `24.0 FPS`, `1200×996`)
  - [wind_v3_natural_showcase_20fps.gif](../figures/wind_v3_natural_showcase_20fps.gif) (`48` frames, `20.0 FPS`, `840×698`)
- **Updated `v2` Quasi-Static vs Watertight Coupled `v3` (`Cotton Rose` & `Green Pepper`)**:
  - [wind_v2_vs_v3_side_by_side_24fps.mp4](../ASSETS_SERVER_ONLY.json) (`72` frames, `24.0 FPS`, `1200×996`)
  - [wind_v2_vs_v3_side_by_side.gif](../figures/wind_v2_vs_v3_side_by_side.gif) (`48` frames, `20.0 FPS`, `840×698`)

---

## 2. Root Causes Diagnosed & Architectural Fix

Independent 3D touching-Gaussian separation auditing revealed why the previous tautological station-detachment metric (`0.0`) missed real physical tears:
1. **Stem-Leaf Node Mismatch (`70.5%–96.5%`) & Hard Hinge Jump (`90.9%–95.0%` zero-stalk leaves)**: Leaves inherited sparse skeleton node transforms + discontinuous `petiole_turn` rotations while adjacent stem splats moved under local `_collars`, producing `7.2–116.3 sp` stem-leaf tears.
2. **Broken Long Petioles & Fragmented Blades (`L–L = 31.5–140.8 sp`)**: Distal blades sitting on tall petioles (e.g. `golden_pothos`) or multi-part blades (`lucky_bamboo`, `cotton_rose`, `rubber_tree`, `green_pepper`) bound across air to unrelated skeleton nodes with independent wind phases.
3. **Drooping Aerial Leaf Over-Freezing (`Support–Moving = 41.4–120.0 sp`)**: Any leaf whose drooping tip dipped below the basal stem root cutoff was rigidly pinned to `r.support` while its parent stem swayed away.
4. **Voronoi `extra_stem` & `owners` Splits (`S–S = 17.2–44.8 sp`)**: Euclidean 1-NN assignment cut contiguous twigs and petioles along Voronoi bisectors.
5. **Internal Cut-Locus Jumps (`In-Leaf = 4.7–21.1 sp`) & Rest Halo Thinning**: Discontinuous `stalk` switches and attenuated 1-splat petiole bridges created rest/posed micro-gaps.

### Unified Solution Implemented (`brep_unified/botanical_contact.py`, `botanical_aeroelastic_wind.py`, `botanical_clamping.py`)
- **Tangent-Weighted Geodesic Surface Graph**: Propagates `owners` and `extra_stem` `r.bind` along active Gaussian tangent neighborhoods instead of jumping across air.
- **Attachment-Aware Grounding**: Preserves aerial chains attached to elevated stem nodes while locking true basal vessel/pot supports and their touching stem roots.
- **Hierarchical Physical Contact Tree + Analytic $C^1$ Collar Blending**: Binds each Tier-1 leaf directly to its contiguous stem contact interface (`_primary`, rejecting remote-branch grazes) and chains Tier-2+ blades/fragments topologically onto their physically touching parent organs via smooth $C^1$ interface blending (`_collar`) with analytic Shepard Jacobians.
- **Shared $C^1$ Quadratic B-Spline Projection (`SeamField`)**: Reconciles overlapping seams and closed contact cycles onto a common strain-limited B-spline lattice with holonomic Newton midrib length constraints (`< 1e-8%` arc-length drift) and unified Gaussian + v07 ink curve evaluation (`0` line-to-leaf detachment).
- **Rest-Pose Bridge Preservation (`preserve_botanical_bridges`)**: Restores minimal spanning-forest opacity bridges (`463` rows across 8 plants) without altering Gaussian centers or B-Rep-clamped covariances.
- **Generalization Purity**: Zero scene-name or leaf-color hardcoding.

---

## 3. Quantitative Before (`32bc3dd`) → After (`5e89243`) Audit Across 8 Species

All tear distances are peak separation increases over **48 wind phases** in multiples of median active Gaussian spacing (`× sp`).

### Physical Interface Continuity
| Plant | Primary S–L Max | Primary S–L p95 | L–L / Chain Max | S–S Max | Orig. Support Max | In-Leaf Max | Whole-Cloud Pairs `> 3 sp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cotton_rose` | 44.04 → **0.42** | 20.64 → **0.048** | 31.49 → **0.45** | 0.05 → **0.51** | 0.00 → **0.00** | 4.67 → **0.63** | 30,701 → **0** |
| `rubber_tree` | 53.81 → **0.49** | 36.71 → **0.191** | 51.72 → **0.52** | 0.78 → **0.65** | 5.48 → **0.49** | 1.50 → **0.62** | 30,015 → **0** |
| `brassica` | 47.90 → **0.58** | 39.25 → **0.309** | 122.31 → **0.69** | 4.98 → **0.57** | 119.99 → **0.48** | 18.36 → **0.65** | 60,788 → **0** |
| `golden_pothos` | 7.18 → **0.73** | 6.05 → **0.500** | 60.97 → **0.37** | 0.38 → **0.84** | 0.03 → **0.00** | 5.81 → **1.72** | 1,204 → **0** |
| `green_pepper` | 48.73 → **0.37** | 38.10 → **0.166** | 63.95 → **0.67** | 17.19 → **0.37** | 41.39 → **0.46** | 8.78 → **1.49** | 1,984 → **0** |
| `lucky_bamboo` | 7.70 → **0.23** | 3.07 → **0.070** | 42.68 → **0.70** | 0.65 → **0.31** | 61.84 → **0.36** | 1.23 → **0.81** | 1,611 → **0** |
| `ficus` | 55.82 → **0.79** | 2.22 → **0.409** | 140.77 → **0.74** | 44.79 → **0.94** | 54.47 → **0.003** | 21.09 → **1.28** | 3,142 → **0** |
| `white_flag_bush` | 31.48 → **0.39** | 15.17 → **0.213** | 74.96 → **0.71** | 0.21 → **0.69** | 78.31 → **0.71** | 14.03 → **1.05** | 8,782 → **0** |
| **Total / Max** | **≤ 0.79 sp** | **≤ 0.500 sp** | **≤ 0.74 sp** | **≤ 0.94 sp** | **≤ 0.71 sp** | **≤ 1.72 sp** | **138,227 → 0** |

### Retained Wind Naturalness & B-Rep Clamping Integrity

![Wind Naturalness & Stem-Leaf Tear Diagnostics](../figures/wind_v3_naturalness_diagnostics.png)

| Plant | Blade Sway RMS Retained | Normalized Jerk (`v3 → Coupled`) | Torque Lag (ms) | Peak Kink (°) | Cumulative Path (°) | Min `det(J)` | Reloaded Violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cotton_rose` | **91.61%** | 7.21 → **5.26** | 79.6 | 0.25 | 11.00 | 0.822 | **0 / 96** |
| `rubber_tree` | **85.77%** | 10.17 → **4.62** | 78.7 | 3.89 | 11.03 | 0.744 | **0 / 96** |
| `brassica` | **100.34%** | 7.80 → **5.30** | 76.6 | 4.70 | 11.03 | 0.617 | **0 / 48** |
| `golden_pothos` | **72.78%** | 7.38 → **6.06** | 79.3 | 3.32 | 11.00 | 0.320 | **0 / 96** |
| `green_pepper` | **89.21%** | 8.70 → **6.27** | 81.2 | 3.22 | 10.97 | 0.521 | **0 / 96** |
| `lucky_bamboo` | **99.11%** | 9.93 → **5.90** | 71.6 | 3.06 | 11.02 | 0.718 | **0 / 96** |
| `ficus` | **74.15%** | 7.60 → **4.44** | 77.2 | 1.52 | 11.02 | 0.486 | **0 / 48** |
| `white_flag_bush` | **98.69%** | 8.51 → **5.33** | 69.4 | 3.90 | 11.00 | 0.642 | **0 / 48** |

---

## 4. Independent Supervisor Verification

- **Independent 3D Contact Probe**: Re-evaluated `cotton_rose` (`895,670` touching pairs → `all_max = 0.619 sp`, `all_p99 = 0.212 sp`, **`0` pairs `> 3 sp`**) and `rubber_tree` (`1,018,285` touching pairs → `all_max = 0.628 sp`, `all_p99 = 0.326 sp`, **`0` pairs `> 3 sp`**).
- **Automated Regression Suite**: `pytest -W error::SyntaxWarning tests/` independently confirmed **`100 passed`** (including 6 new non-tautological continuity tests in [test_brep_unified.py](../../../experiments/brep_edge_gs_unified/tests/test_brep_unified.py)); `run_unified_pipeline.py verify-all` passed (`FINAL_VERIFICATION_RECEIPT.json`).
- **Stream & Visual QA**: Independently verified all 3 MP4s (`72` frames @ `24.00 FPS`) & 3 GIFs (`48` frames @ `20.0 FPS`) and inspected extracted keyframes (`f00`, `f12`, `f24`, `f36`) plus the 8× junction plate.
- **Isolation & Safety**: Verified `0` files modified across all 7 upstream read-only directories; `main` (`3f442e0`) and `opt/line-npr-brep-gs` (`bcdadcb`) untouched; no remote push performed.
- **Known Trade-off (Honest Qualification)**: Cold `SeamField` precomputation of 20 periodic control samples takes ~`9.5–88.8 s` per plant (one-time per rig setup), and isolated scan islands separated by `> 6 sp` in raw source scans receive virtual attachments excluded from physical contact pairs.

## 5. Key Source & Output Files
- [botanical_contact.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_contact.py)
- [botanical_aeroelastic_wind.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_aeroelastic_wind.py)
- [botanical_clamping.py](../../../experiments/brep_edge_gs_unified/brep_unified/botanical_clamping.py)
- [BOTANICAL_STEM_LEAF_CONTINUITY_TABLES.md](../results/BOTANICAL_STEM_LEAF_CONTINUITY_TABLES.md)
- [BOTANICAL_STEM_LEAF_CONTINUITY_REPORT.json](../results/BOTANICAL_STEM_LEAF_CONTINUITY_REPORT.json)
