# BRepEdgeGS

BRepEdgeGS attaches surface curves, shared creases, branching stems and petioles to a vanilla SH3 Gaussian cloud. Across ten flagship scenes, every reloaded constrained row satisfied its curve or stem-tube bound. Held-out PSNR exceeded the best available prior single-line export on six scenes.

[SIGGRAPH v08 · Bound to Bloom × Veins in the Wind, figures and reproduction guide](../../docs/brep_edge_gs_unified/README.md)

Legacy output paths below refer to files generated on the dataset host. Supply the local input registry separately.

`outputs/final/UNIFIED_MASTER_REPORT.json` · [Verification receipt](../../docs/brep_edge_gs_unified/results/FINAL_VERIFICATION_RECEIPT.json) · `outputs/iter2/iter2_unified_composable_showcase.gif`

## Reproduce the release

Run from the repository root on the registered dataset host. The supplied environment selects GPU 0 and the RADE-GS Python environment, reads the supplemental dependency cache, and puts runtime caches inside this checkout. The loader expects the dataset roots in the `brep_unified/input_roots.json` and neighboring v05 reconstruction workspaces.

```bash
source scripts/environment.sh
"$py" scripts/run_unified_pipeline.py verify-all
"$py" scripts/run_unified_pipeline.py --help
"$py" scripts/run_unified_pipeline.py perceive garden chair
"$py" scripts/run_unified_pipeline.py stems ficus
"$py" scripts/run_unified_pipeline.py clamp ficus chair scan24 drums
"$py" scripts/run_unified_pipeline.py edit-npr ficus scan24 drums
"$py" scripts/run_unified_pipeline.py export-mesh chair scan24
```

Omit scene arguments to run a stage's full roster. Perception supports all eleven registered scenes. The stem command refits the registered forest using training views and writes a model, a source-frame OBJ and a fit report under `outputs/stems/<scene>/`. The release experiments use the checksum-verified published v05 forest. Clamping rebuilds the perception graph and writes the SH3 PLY plus local graph and anchor checkpoints. Edit and mesh stages read those checkpoints.

The repo tracks compact meshes, reports and figures. Large PLYs and intermediate NPZs stay local. On a new checkout with the registered inputs, regenerate the original experiment and release plates with the commands below, then run the three-pillar workflow at the end of this README before running the release audit.

```bash
source scripts/environment.sh
"$py" scripts/run_unified_iter2_fusion.py
"$py" scripts/render_unified_hero.py
"$py" scripts/build_master_report.py
```

## Architecture

| Stage | Representation and operation |
|---|---|
| [Registration](brep_unified/scene_loader.py) | Loads source-frame cameras, verifies row identity and stem assets, and quarantines held-out views. |
| [Perception](brep_unified/entity_perceiver.py) | Classifies four physical curve roles and partitions the cloud into trimmed planes, swept shells, branching forests, freeform patches and volumetric residuals. |
| [Stem fitting](brep_unified/stem_pipeline.py) | Consolidates coaxial tracks, bridges occluded gaps, fits centerlines and radii, and constructs closed fork tubes with Euler characteristic 2 per component. |
| [Clamping](brep_unified/unified_clamping.py) | Uses surface and stem-frame anchors to bound covariance. Split rows retain source and entity IDs. GPU refinement freezes interior rows. |
| [Editing](brep_unified/unified_editor.py) | Couples adjacent surfaces along creases, deforms shell profiles and carries whole attached entities with the posed forest. Object-space cutouts compose with [96³ voxel styles](brep_unified/cross_domain_npr.py). |
| [Mesh export](brep_unified/compact_brep_exporter.py) | Triangulates charts and residual isosurfaces, preserves published stem vertices and faces, and packs a diffuse atlas with the OBJ and MTL. |

## Ten-scene evaluation

Perception used three training views per scene and the published bridged forest where available. Refinement used the registered training roster for 60 optimizer steps. RGB scores are per-view means across the entire held-out roster. The prior column uses the best available single-line PLY rendered under the same loader, cameras, and references.

| Scene | Plane / shell / stem / patch / residual | Petioles / creases | Refine / eval views | PSNR raw → unified | Prior dB | SSIM raw → unified | Curve / tube violations |
|---|---|---:|---:|---:|---:|---:|---:|
| scan24 | 71/0/0/115/62 | 0 / 742 | 47 / 2 | 35.89 → 35.12 | 35.02 | 0.97144 → 0.96791 | 0/75350 · — |
| drums | 9/3/0/102/20 | 0 / 83 | 28 / 5 | 21.93 → 22.31 | 22.35 | 0.90317 → 0.90740 | 0/27355 · — |
| chair | 50/0/0/40/2 | 0 / 412 | 24 / 5 | 25.00 → 26.57 | 25.87 | 0.94293 → 0.94929 | 0/25692 · — |
| scan65 | 34/0/0/72/37 | 0 / 335 | 24 / 2 | 35.06 → 34.32 | 34.41 | 0.94312 → 0.93595 | 0/42839 · — |
| ficus | 0/3/1/207/12 | 207 / 40 | 39 / 5 | 29.86 → 30.54 | 30.33 | 0.97382 → 0.97530 | 0/26710 · 0/16183 |
| cotton_rose | 0/0/1/19/6 | 19 / 38 | 32 / 5 | 121.50 → 53.16 | 47.80 | 1.00000 → 0.99986 | 0/2182 · 0/23846 |
| rubber_tree | 0/0/1/17/5 | 17 / 78 | 32 / 5 | 116.50 → 51.84 | 48.22 | 1.00000 → 0.99977 | 0/5245 · 0/13683 |
| brassica | 0/0/1/201/1 | 201 / 122 | 32 / 5 | 54.04 → 44.03 | 44.04 | 0.99992 → 0.99852 | 0/23337 · 0/9885 |
| bonsai | 0/0/1/30/1 | 30 / 9 | 32 / 5 | 66.11 → 48.63 | 48.76 | 0.99996 → 0.99925 | 0/6861 · 0/1702 |
| flowers | 0/0/1/155/3 | 155 / 77 | 32 / 5 | 52.23 → 45.18 | 44.92 | 0.99952 → 0.99859 | 0/19689 · 0/1934 |

The reference is original held-out RGB for the two scans, drums, chair and ficus. Cotton rose and rubber tree use held-out orbit RGB. Brassica, bonsai and flowers use canonical source-model reference renders.

## Optical 8× edge measurements

Each pair uses the same full-scene optical camera and baseline-selected visible target boundary. Halo is the fraction of band pixels with alpha between 0.05 and 0.85. Core gaps count alpha below 0.15 inside the eroded raw opaque core.

| Scene | Target | Gradient P90 raw → unified | Width in px raw → unified | Halo % raw → unified | Paired profiles | Core gaps |
|---|---|---:|---:|---:|---:|---:|
| ficus | bark | 0.05102 → 0.04848 | 11.43 → 9.57 | 67.93 → 46.63 | 62 | 0 |
| ficus | blade | 0.04626 → 0.04653 | 9.43 → 9.54 | 66.89 → 66.40 | 226 | 0 |
| cotton_rose | bark | 0.07708 → 0.07791 | 4.43 → 4.22 | 26.02 → 25.96 | 165 | 0 |
| cotton_rose | blade | 0.08195 → 0.08207 | 6.01 → 6.01 | 33.14 → 32.99 | 65 | 0 |
| rubber_tree | bark | 0.04220 → 0.04375 | 8.28 → 7.89 | 18.28 → 18.53 | 77 | 0 |
| rubber_tree | blade | 0.05578 → 0.05633 | 9.85 → 9.98 | 36.42 → 37.09 | 58 | 0 |
| brassica | bark | 0.07041 → 0.07263 | 8.12 → 7.94 | 43.82 → 43.94 | 149 | 0 |
| brassica | blade | 0.06745 → 0.06880 | 8.78 → 8.82 | 48.26 → 48.42 | 66 | 0 |

## Branch bending at 28°

| Scene | Within-entity pairs | kNN RMSE / max | Entity RMSE / max | Fork gap | Violations | Pose ms |
|---|---:|---:|---:|---:|---:|---:|
| ficus | 82,527,022 | 0.0483 / 0.466 | 3.95e-09 / 6.44e-08 | 0.00000 | 0 | 229.3 |
| cotton_rose | 141,027,719 | 0.00734 / 0.103 | 9.21e-09 / 1.19e-07 | 0.00000 | 0 | 129.7 |
| rubber_tree | 335,377,217 | 0.113 / 0.753 | 2.43e-08 / 1.39e-07 | 0.00000 | 0 | 280.3 |

Distances use source units. The timed pose starts from a prepared rig. Cotton rose uses the branch that bisects the most within-entity pairs in rest geometry. Its default-command control is included in JSON.

## Compact mesh round trips

| Scene | Package bytes | Raw bytes / package | Active coverage % | All-active mean / P90 (% diagonal) | Stem components at χ=2 | Crossing faces % |
|---|---:|---:|---:|---:|---:|---:|
| scan24 | 3,342,062 | 44.976× | 98.242 | 0.0698 / 0.1333 | — | — |
| drums | 3,053,028 | 29.245× | 99.325 | 0.2238 / 0.4860 | — | — |
| chair | 2,894,281 | 21.995× | 99.975 | 0.4728 / 1.0802 | — | — |
| ficus | 4,325,971 | 16.334× | 99.635 | 0.2535 / 0.6071 | 5 | 0.00000 |
| cotton_rose | 3,412,401 | 7.847× | 99.370 | 0.1176 / 0.2502 | 1 | 0.09673 |
| rubber_tree | 3,358,109 | 9.197× | 99.949 | 0.1440 / 0.3180 | 2 | 0.33199 |
| brassica | 4,487,262 | 11.866× | 99.867 | 0.4159 / 1.0612 | 11 | 0.94727 |

Each OBJ reloaded with its MTL and diffuse atlas. Stem triangles and source-space vertices match the verified upstream manifold mesh exactly. Coverage counts active source Gaussians represented by a meshed entity. Point distances use an exact nearest-triangle query over every active source mean.

## Composable edits

| Scene | Geometry | NPR | Reloaded pose / NPR violations |
|---|---|---|---:|
| ficus | 25° bend, stationary shells, two blade holes | watercolor botanical studio | 0 / 0 |
| scan24 | Coupled shared-crease facade lift | architectural ink wash | 0 / 0 |
| drums | 1.30× cymbal flare and 20° tilt | impasto oil tangential | 0 / 0 |

The facade lift took 716 ms. The incident pair had a maximum seam gap of 0.00000 and 0 tracked crack pixels. The 24-frame GIF loops at 11.11 fps and occupies 2,769,903 bytes.

`outputs/iter2/iter2_joint_stem_leaf_8x_clamping.png` · `outputs/iter2/iter2_entity_vs_knn_bending_and_composable_edit.png` · `outputs/iter2/iter2_7scene_5archetype_compact_meshes.png` · `outputs/iter2/brep_meshes`

## Interpretation and limits

- Cotton rose and rubber tree use synthetic held-out orbit reference RGB. Their high raw PSNR measures agreement with those renders. The master report records each scene’s reference source and per-view scores.
- On rubber tree, the attached leaf entities stay intact under bending. Scattered non-leaf residual splats remain visible in the full-scene pose. The pair-distance metric covers within-entity pairs. Independent leaf-instance labels would be needed to measure biological instance accuracy.
- The brassica stem silhouette benchmark has nine clean held-out profiles, with OBJ edge MAE of 5.825 px. Flowers and garden have zero eligible silhouette profiles. Garden contributes loader and stem topology checks only.
- Mesh coverage counts active Gaussians owned by meshed entities. Geometric fidelity is reported separately as mean and 90th-percentile point-to-triangle distance. The compact chair uses all 24 registered training views, outward-normal weighting and separate front and back chart textures. Fine upholstery and trim remain approximate.

## Three-pillar line workflow

On `opt/line-npr-brep-gs`, the first stage consolidates object-space strokes and snaps their junctions. The NPR stage shades the four physical roles. The B-Rep stage fits surface boundaries to the v06 barriers and applies separate inward covariance caps to open rims (0.42), shared creases (0.56), and stem tubes (0.45). Training cameras drive the 80-step refinement. The benchmark reloads the stock SH3 PLYs for full-roster RGB evaluation, paired optical 8× profiles, and edit verification.

```bash
source scripts/environment.sh
"$py" scripts/run_opt_iter1_line_assets.py
"$py" scripts/run_opt_iter2_role_npr.py
"$py" scripts/run_opt_iter3_brep_gaussians.py
"$py" -W error::SyntaxWarning -m pytest tests/
"$py" scripts/run_unified_pipeline.py verify-all
```

The benchmark reads the released v05 PLYs and local Iteration 2 graph checkpoints. Use `--phase build`, `train`, or `evaluate` followed by a scene name to repeat one stage, and `--phase report` to assemble the eight-scene tables and figures. The exported PLYs and companion anchors are under `outputs/line_opt/iter3/`. `outputs/line_opt/iter3/ITER3_SUMMARY_TABLES.md`

## Botanical Specialist Pipeline (`opt/botanical-specialist`)

The botanical pipeline covers ficus, brassica, cotton rose, rubber tree, bonsai and flowers. The first stage fits closed leaf margins, petiole-anchored midribs, lateral veins and radius-calibrated stem limbs. The second stage reloads dual-axis clamped Gaussian PLYs. The third stage uses those PLYs for the paired wind benchmark and four object-space ink and pigment styles. All specimen images, moving ink and optical crops use the stock Gaussian rasterizer.

```bash
source scripts/environment.sh
"$py" scripts/run_botanical_iter1_lines.py
"$py" scripts/run_botanical_iter2_clamping.py
"$py" scripts/run_botanical_iter3_wind_and_npr.py
"$py" -W error::SyntaxWarning -m pytest tests/
"$py" scripts/run_unified_pipeline.py verify-all
```

With the fitted lines, clamped PLYs and anchors available, run the Iteration 3 script directly. Its `--phase static` and `--phase wind` stages accept `--species` followed by one or more roster names. Run `--phase report` after all six species finish to assemble the figures and tables.

The reference and coupled rigs share seeded wind samples and rest geometry. The coupled rig integrates the rotated segments of each curved midrib and transports covariance through the local derivative. A rigid offset carries each recorded petiole on its assigned stem node. The stored margins begin at the blade base, which can be some distance from the skeleton centerline. The report gives both the absolute distance and the additional slip under wind. Material charts that intersect the basal support stay fixed along with their attachment chains. This also locks planter surfaces classified as sheets.

All 96 coupled physics frames passed the PLY reload audit for the material margin, posed rim, sheet, centerline and tube bounds. Measured midrib arc drift stayed below 5.2 × 10⁻¹³ percent. Margin flutter was 3.82–6.46 times midrib flutter. Across the 12 cyclic pairs per species, object-space ink improved warped ink IoU by 0.120–0.323 over per-frame Canny. Sumi-e and impasto emitted zero vein splats for every species. The impasto covariance audit covers the bound paint Gaussians, with structural ink centered on its 3D curves. Radius and realized bend angle were negatively correlated on free edges in all six species. Including grounded chains reversed the sign for bonsai and flowers.

[Wind and ink measurements](../../docs/brep_edge_gs_unified/results/BOTANICAL_ITER3_TABLES.md) · [Per-frame data](../../docs/brep_edge_gs_unified/results/BOTANICAL_ITER3_REPORT.json) · [Four-style gallery](../../docs/brep_edge_gs_unified/figures/botanical_iter3_6species_4style_npr_gallery.png) · [Organ ablation](../../docs/brep_edge_gs_unified/figures/botanical_iter3_organ_npr_ablation.png) · [Wind comparison](../../docs/brep_edge_gs_unified/figures/botanical_iter3_wind_legacy_vs_stem_vein.png) · [Animated showcase](../../docs/brep_edge_gs_unified/figures/botanical_iter3_wind_and_npr_showcase.gif) · [Campaign plate](../../docs/brep_edge_gs_unified/figures/botanical_specialist_hero_teaser.png)

## Zero-Shot Unseen Plant Generalization (8 OOD Species)

Seven raw SH3 plant reconstructions enter through a geometry-only growth-frame estimator and a train-view-fitted stem graph. Garden uses its registered stem graph and cameras. Each model uses the same botanical perception, v07 line construction, 80-step dual-axis refinement, 16-phase wind comparison, four NPR styles and 12-pair temporal benchmark. The seven raw inputs use 32 training orbits and five held-out poses. Their references are source-model renders. Garden's registered reconstruction shows the isolated pot on white.

All eight reloaded clouds and coupled wind sequences passed their geometric boundary checks. Blade halo fell in all eight crown-region 8× crops. Blade width fell in seven, with Garden widening from 6.65 to 6.98 px. The original unrestricted selector included pot edges in Blueberry and Garden. Both sets of measurements are recorded. The seven raw models emitted no fold/crease curves. Blueberry had the lowest held-out F1@2 (0.542), and its reconstructed pot rim also acquired a leaf-like contour.

The shared orientation estimator was revised after visual inspection of these inputs. The results measure transfer without per-species settings. Perceived leaves are geometric patches and the audit measures attachment and containment in the inferred model. The [per-model tables](../../docs/brep_edge_gs_unified/results/BOTANICAL_GENERALIZATION_TABLES.md) include both blade and bark profiles, all four constraint counts and the wind baselines.

```bash
source scripts/environment.sh
"$py" scripts/run_botanical_zeroshot_generalization.py
"$py" scripts/run_unified_pipeline.py verify-all
```
