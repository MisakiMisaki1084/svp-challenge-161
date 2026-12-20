#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

# Full-run BDGL + early index-0 dual-hash config for dim-161 seed 20 (GH=3191.7783)
python -u "${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py" \
    --basis "${WORK_ROOT}/checkpoints/seed_scan/bases_dim161/basis_dim161_seed20_bkz50.txt" \
    --orig-hnf "${WORK_ROOT}/data/svpchallengedim161seed20.txt" \
    --seed 20 \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed20_bdgl" \
    --threads 32 \
    --streams 2 \
    --bucketer bdgl \
    --no-gpu-triple \
    --multi-bucket 2 \
    --max-nr-buckets 0 \
    --db-limit 300000000 \
    --db-size-factor 2.77 \
    --sat-ratio 0.375 \
    --dh-min 118 \
    --dh-dim 24 \
    --dh-vecs 32 \
    --dh-d4f 35 \
    --prefer-left-insert 1.2 \
    --bkz-blocks "" \
    --d4f-stages "29" \
    --dim4free-dec 2 \
    --start-n 60 \
    --repeat-final 2 \
    --down-sieve \
    --target-norm-sq 11178992 \
    --hof-exact-norm-sq 11179576 \
    --rng-seed 2020 \
    --rerand-loops 1
