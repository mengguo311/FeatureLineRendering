# Universal Scene-Agnostic Botanical 3DGS Pipeline (`universal_botanical_v01`)

Generalizable, **zero-manual-annotation, zero-scene-hardcoding** 3D Gaussian Splatting decomposition, adaptive multi-family support discovery, vein-immune curved-lamina organ partitioning, and silhouette-preserving spline hybrid representation tested across **5 diverse plant species & support regimes**:

1. **`Ficus`** (NeRF-Synthetic): Axisymmetric ribbed ceramic pot + 5 woody trunks + narrow acuminate green leaflets.
2. **`Brassica`** (sPlant / Canola): Potless herbaceous plant + green cylindrical stalks + broad, veined, ruffled cabbage/canola blades.
3. **`Bonsai`** (Mip-NeRF 360): Slatted wooden stand + black rectangular planting tray + gnarled trunk + pink ornamental blossom clusters.
4. **`Garden`** (Mip-NeRF 360): Glossy tabletop apron + non-axisymmetric clay vessel + dried tan palm fronds & seed pods.
5. **`Flowers`** (Mip-NeRF 360): Open outdoor flowerbed carpet + upright bronze/burgundy broad Canna blades & orange flower stalks.

## Quick Commands

```bash
PY=/mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/env/bin/python

# 1. Run unit tests (write-isolation, periodic B-spline, 3-family support, 0.0000 wind-leak invariant)
CUDA_VISIBLE_DEVICES=1 $PY -W error::SyntaxWarning -m unittest discover -s tests -v

# 2. Run full 5-scene zero-annotation reconstruction, held-out benchmark & visual panels
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_universal_5scene_benchmark.py

# 3. Run cross-species 6-preset stylization, same-plant mosaic, 3D manifold deformation, pruning & sprouting showcase
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_cross_species_editing_showcase.py

# 4. Run 12-style avant-garde 3DGS-native NPR anthology (all 12 styles on ONE plant across all 5 scenes)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_12style_npr_anthology.py

# 5. Run radical 3D leaf morphological re-synthesis, 0.42x-2.05x scale remodeling & 6-species grafted chimera
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_morphological_transmutation_showcase.py

# 6. Run cross-plant real 3D organ xenografting & arbitrary 2D binary PNG silhouette -> 3D foliage converter
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_xenograft_and_silhouette_showcase.py

# 7. Run 4-scale stochastic turbulent wind, Kraichnan eddies & Karman vortex-flutter simulations
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_stochastic_breeze_showcase.py

# 8. Run v02 recognition refiner (dual-role line assets, V-fold consolidation, twig/stalk promotion & QA queue)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_v02_recognition_benchmark.py

# 9. Run automated human-in-the-loop 3DGS repair verification & launch localhost Web Studio (http://127.0.0.1:18790)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_editor_workflow_showcase.py
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_organ_editor_server.py --host 127.0.0.1 --port 18790 --scene ficus

# 10. Run Natural Botanical NPR v02 (Direction 1: 3D Canopy AO/Sun/SSS + Direction 2: 3D Flow Brushstroke Primitives)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_natural_npr_v02_showcase.py

# 11. Run Updated v02 Natural NPR (Dir 1+2) on Cross-Species Xenografts, Partial-Crown Symbiosis & 4-Season Chimeras
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_grafted_npr_v02_showcase.py

# 12. Run Arbitrary Custom 2D Silhouette Grafting (Butterfly/Dove/Hand-Sketch PNG) + Interactive Web Studio v02 Showcase
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_silhouette_v02_and_studio_showcase.py

# 13. Run Plan 4 CUDA Speed Optimization & CPU-vs-CUDA Visual Parity Benchmark (5 Scenes + Grafted Chimera)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_speed_optimization_v02_benchmark.py

# 14. Render 5 Flagship Project Showcase Bundles (.webm / .mp4 / .gif / _poster.png)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_project_flagship_showcases.py

# 15. Run Bidirectional Head-to-Head Benchmark vs. LeafFit (Eurographics 2026)
CUDA_VISIBLE_DEVICES=1 $PY scripts/run_leaffit_vs_ours_benchmark.py --leaffit-repo-dir /path/to/leaf_fit
```
