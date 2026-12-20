#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

# Follow-up ratcheting d=130 -> d=132 loop:
# Ensures goal_r0 = NEXT_TARGET_SQ - 2000 tracks the exact next rounded-beat threshold
# (starting at 10,913,112 -> goal_r0=10,911,112 = 3303.20^2) so pump.py scoring_goal_r0
# immediately captures EVERY < 3303.20 OTF lift into B[0], archives each beat without
# overwriting, ratchets tighter (up to 2 attempts per stage), and always advances d=130 -> d=132!

SCRIPT="${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py"
ORIG_HNF="${WORK_ROOT}/data/svpchallengedim161seed32.txt"
DEFEND_ROOT="${WORK_ROOT}/checkpoints/gpu_seed32_defend"
mkdir -p "${DEFEND_ROOT}"

CUR_BASIS="${WORK_ROOT}/data/seed32_d128_winner_basis.txt"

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
    --repeat-final 0
    --down-sieve
    --rerand-loops 1
)

compute_targets() {
    python - "$1" <<'PY'
import math, sys
txt = open(sys.argv[1]).read()
rows = []
for line in txt.splitlines():
    s = line.strip().lstrip("[").rstrip("]").strip()
    if s:
        rows.append([int(x) for x in s.split()])
nsq = min(sum(x * x for x in r) for r in rows if any(r))
r = math.isqrt(nsq)
cur_round = r + (1 if 4 * nsq >= (2 * r + 1) ** 2 else 0)
next_target_sq = ((2 * cur_round - 1) ** 2) // 4
print(f"{nsq} {cur_round} {next_target_sq}")
PY
}

SEED_COUNTER=4530
for STAGE_SPEC in "130:31" "132:29"; do
    STAGE_D="${STAGE_SPEC%%:*}"
    STAGE_D4F="${STAGE_SPEC##*:}"

    for ATTEMPT in 1 2; do
        read -r CUR_NSQ CUR_ROUND NEXT_TARGET_SQ < <(compute_targets "${CUR_BASIS}")
        echo "=== [Crown Defense] stage=d${STAGE_D}(f=${STAGE_D4F}) attempt=${ATTEMPT}/2 | cur_nsq=${CUR_NSQ} (round=${CUR_ROUND}) -> target_nsq=${NEXT_TARGET_SQ} (goal_r0=$((NEXT_TARGET_SQ - 2000))) ==="
        if [ "${CUR_ROUND}" -le 3192 ]; then
            echo "=== [Crown Defense] Reached GH floor (round=${CUR_ROUND} <= 3192) — STOPPING RATCHET! ==="
            exit 0
        fi

        SEED_COUNTER=$((SEED_COUNTER + 1))
        STAGE_OUT="${DEFEND_ROOT}/d${STAGE_D}_a${ATTEMPT}"
        mkdir -p "${STAGE_OUT}"

        python -u "${SCRIPT}" \
            --basis "${CUR_BASIS}" \
            --out-dir "${STAGE_OUT}" \
            "${COMMON_ARGS[@]}" \
            --start-n "${STAGE_D}" \
            --d4f-stages "${STAGE_D4F}" \
            --target-norm-sq "${NEXT_TARGET_SQ}" \
            --hof-exact-norm-sq "${CUR_NSQ}" \
            --rng-seed "${SEED_COUNTER}"

        if [ -f "${STAGE_OUT}/gpu_dim161_seed32_basis.txt" ]; then
            CUR_BASIS="${STAGE_OUT}/gpu_dim161_seed32_basis.txt"
        fi

        CKPT="${STAGE_OUT}/gpu_dim161_seed32_ckpt.json"
        if [ -f "${CKPT}" ]; then
            read -r NEW_NSQ BEAT_ROUNDED < <(python - "${CKPT}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("best_norm_sq", 0), "1" if d.get("beats_hof_rounded") else "0")
PY
            )
            if [ -f "${STAGE_OUT}/solution_candidate_dim161_seed32.json" ]; then
                ARCHIVED="${DEFEND_ROOT}/solution_candidate_dim161_seed32_d${STAGE_D}_a${ATTEMPT}_${NEW_NSQ}.json"
                cp "${STAGE_OUT}/solution_candidate_dim161_seed32.json" "${ARCHIVED}"
                echo "*** [Crown Defense] PRESERVED NEW RECORD CANDIDATE: ${ARCHIVED} (nsq=${NEW_NSQ}) ***"
            fi
            if [ "${BEAT_ROUNDED}" = "1" ]; then
                echo "=== [Crown Defense] Ratchet triggered on d=${STAGE_D} attempt=${ATTEMPT} (new_nsq=${NEW_NSQ})! ==="
                continue
            fi
        fi
        # Full pump completed without early rounded-beat exit -> advance to next stage
        break
    done
done

echo "=== [Crown Defense] d=130 -> d=132 RATCHET COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
