#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

# Switch seed 32 from bdgl back to bgj1 + gpu_triple after d=122 checkpoint:
# - 1.8x-2.5x faster wall-clock (2.6x-3.3x fewer iterations to saturation)
# - Preserves 3-sieve triple reductions under 300M db_limit oversieve at d=130..132
# - Uses direct per-pump driver + dh_min=120, dh_dim=24, dh_vecs=32, dh_d4f=33
python -u "${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py" \
    --basis "${WORK_ROOT}/checkpoints/gpu_seed32_bdgl/gpu_dim161_seed32_basis.txt" \
    --orig-hnf "${WORK_ROOT}/data/svpchallengedim161seed32.txt" \
    --seed 32 \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed32_bgj1_124" \
    --threads 32 \
    --streams 2 \
    --bucketer bgj1 \
    --gpu-triple \
    --multi-bucket 2 \
    --max-nr-buckets 0 \
    --db-limit 300000000 \
    --db-size-factor 2.77 \
    --sat-ratio 0.375 \
    --dh-min 120 \
    --dh-dim 24 \
    --dh-vecs 32 \
    --dh-d4f 33 \
    --prefer-left-insert 1.2 \
    --bkz-blocks "" \
    --d4f-stages "29" \
    --dim4free-dec 2 \
    --start-n 124 \
    --repeat-final 2 \
    --down-sieve \
    --target-norm-sq 11178992 \
    --hof-exact-norm-sq 11179576 \
    --rng-seed 2027 \
    --rerand-loops 1
