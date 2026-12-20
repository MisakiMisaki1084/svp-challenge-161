#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

# Direct runchal2.sh-style GPU workout from BKZ-50 reduced basis:
# - Skips slow low-dim GPU pnj-BKZ (--bkz-blocks "")
# - Single d4f=29 workout ramps d_sieve = 60, 62, ..., 128, 130, 132
#   saving a .mat basis checkpoint after EVERY pump and stopping immediately on goal_r0!
#   (Avoids G6K workout.py's `if goal_r0: fs += 9999*[dim4free_min]` infinite loop on intermediate stages.)
python -u "${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py" \
    --basis "${WORK_ROOT}/checkpoints/seed_scan/bases_dim161/basis_dim161_seed32_bkz50.txt" \
    --orig-hnf "${WORK_ROOT}/data/svpchallengedim161seed32.txt" \
    --seed 32 \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed32" \
    --threads 32 \
    --streams 2 \
    --bucketer bgj1 \
    --gpu-triple \
    --multi-bucket 2 \
    --max-nr-buckets 0 \
    --db-limit 300000000 \
    --db-size-factor 2.77 \
    --sat-ratio 0.375 \
    --dh-min 121 \
    --dh-dim 24 \
    --dh-vecs 32 \
    --dh-d4f 31 \
    --prefer-left-insert 1.2 \
    --bkz-blocks "" \
    --d4f-stages "29" \
    --dim4free-dec 2 \
    --start-n 60 \
    --down-sieve \
    --target-norm-sq 11178992 \
    --hof-exact-norm-sq 11179576 \
    --rng-seed 1337 \
    --rerand-loops 1
