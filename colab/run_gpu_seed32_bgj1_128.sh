#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

SCRIPT="${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py"
ORIG_HNF="${WORK_ROOT}/data/svpchallengedim161seed32.txt"

COMMON_ARGS=(
    --orig-hnf "${ORIG_HNF}"
    --seed 32
    --threads 32
    --streams 2
    --bucketer bgj1
    --gpu-triple
    --multi-bucket 2
    --max-nr-buckets 0
    --db-limit 300000000
    --db-size-factor 2.77
    --sat-ratio 0.375
    --dh-min 120
    --dh-dim 28
    --dh-vecs 32
    --dh-d4f 33
    --prefer-left-insert 1.2
    --bkz-blocks ""
    --dim4free-dec 2
    --target-norm-sq 11178992
    --hof-exact-norm-sq 11179576
    --rerand-loops 1
)

check_done() {
    local ckpt="$1"
    if [ -f "${ckpt}" ]; then
        if python -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get('beats_hof_rounded') else 1)" "${ckpt}"; then
            echo "=== [run_gpu_seed32_bgj1_128] STRICT ROUNDED RECORD BROKEN in ${ckpt} — STOPPING CHAIN! ==="
            return 0
        fi
    fi
    return 1
}

echo "=== [Phase A] 0B Full Shaping d=128, 130, 132 (dh_dim=28, down_sieve=True) ==="
python -u "${SCRIPT}" \
    --basis "${WORK_ROOT}/checkpoints/gpu_seed32_bgj1_124/gpu_dim161_seed32_basis.txt" \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed32_128A" \
    "${COMMON_ARGS[@]}" \
    --start-n 128 \
    --d4f-stages "29" \
    --repeat-final 0 \
    --down-sieve \
    --rng-seed 3201

if check_done "${WORK_ROOT}/checkpoints/gpu_seed32_128A/gpu_dim161_seed32_ckpt.json"; then
    exit 0
fi

echo "=== [Phase B] Fast Repeats at d=132 (dh_dim=28, down_sieve=False) ==="
python -u "${SCRIPT}" \
    --basis "${WORK_ROOT}/checkpoints/gpu_seed32_128A/gpu_dim161_seed32_basis.txt" \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed32_132B" \
    "${COMMON_ARGS[@]}" \
    --start-n 132 \
    --d4f-stages "29" \
    --repeat-final 1 \
    --no-down-sieve \
    --rng-seed 3202

if check_done "${WORK_ROOT}/checkpoints/gpu_seed32_132B/gpu_dim161_seed32_ckpt.json"; then
    exit 0
fi

echo "=== [Phase C] d=134 Finisher (dh_dim=28, down_sieve=True, repeat_final=2) ==="
python -u "${SCRIPT}" \
    --basis "${WORK_ROOT}/checkpoints/gpu_seed32_132B/gpu_dim161_seed32_basis.txt" \
    --out-dir "${WORK_ROOT}/checkpoints/gpu_seed32_134C" \
    "${COMMON_ARGS[@]}" \
    --start-n 134 \
    --d4f-stages "27" \
    --repeat-final 2 \
    --down-sieve \
    --rng-seed 3203

echo "=== [run_gpu_seed32_bgj1_128] CHAIN COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
