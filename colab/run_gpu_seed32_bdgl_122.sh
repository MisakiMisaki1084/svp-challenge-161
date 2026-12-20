#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

# BDGL continuation on seed 32 after 120_161.mat checkpoint:
# - Uses direct per-pump driver with 3-state exact HNF verification
# - Switches to 2-block BDGL (12,015 > 8,192 buckets at d=122) with dh_min=120, dh_d4f=33
python -u "${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py" \
    --basis "${WORK_ROOT}/checkpoints/gpu_seed32/gpu_dim161_seed32_pump_l1_f29_120_161.mat" \
    --orig-hnf "${WORK_ROOT}/data/svpchallengedim161seed32.txt" \
    --seed 32 \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed32_bdgl" \
    --threads 32 \
    --streams 2 \
    --bucketer bdgl \
    --no-gpu-triple \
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
    --start-n 122 \
    --repeat-final 2 \
    --down-sieve \
    --target-norm-sq 11178992 \
    --hof-exact-norm-sq 11179576 \
    --rng-seed 2026 \
    --rerand-loops 1
