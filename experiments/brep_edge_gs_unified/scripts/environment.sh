# Source from the repository root. Keep dependency, CUDA and temporary writes local.
mkdir -p "$PWD/.cache/tmp"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/mpl" TMPDIR="$PWD/.cache/tmp" CUDA_CACHE_PATH="$PWD/.cache/cuda"
py=/mnt/hdd1/u00134/radegs_paper_reproduction_v01/official_code_fix_v01/env/bin/python
export PYTHONPATH="$PWD:$PWD/../brep_edge_gs_v01/.cache/deps"
export TRITON_CACHE_DIR="$PWD/.cache/triton"
