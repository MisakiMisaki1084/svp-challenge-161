#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${SRC_DIR}"

# Final follow-up stage — d=134 (f=27) ratcheting runner:
# - Resumes from the best saved d=132 basis (auto-detects d132_a2 -> d132_a1 -> d130_a2 -> d130_a1 -> winner)
# - Computes exact next rounded-beat target_nsq & goal_r0 via pure-integer compute_targets
# - Runs 1 full pass at d=134 (f=27); runs attempt 2 ONLY if attempt 1 early-exits on a mid-pump
#   rounded-beat improvement (beats_hof_rounded == 1), stopping unconditionally after d=134 (NO d=136!).
# - Note: siever.pyx:1291 auto-clamps k = min(dh_dim=28, l-ll=27) = 27 cleanly at d=134.

SCRIPT="${WORK_ROOT}/cuda/g6k_gpu_patch/gpu_workout_161.py"
ORIG_HNF="${WORK_ROOT}/data/svpchallengedim161seed32.txt"
DEFEND_ROOT="${WORK_ROOT}/checkpoints/gpu_seed32_defend"
mkdir -p "${DEFEND_ROOT}"

pick_best_basis() {
    python - "${DEFEND_ROOT}" "${WORK_ROOT}/data/seed32_d128_winner_basis.txt" <<'PY'
import os, sys
root, fallback = sys.argv[1], sys.argv[2]
candidates = [
    os.path.join(root, "d132_a2", "gpu_dim161_seed32_basis.txt"),
    os.path.join(root, "d132_a1", "gpu_dim161_seed32_basis.txt"),
    os.path.join(root, "d130_a2", "gpu_dim161_seed32_basis.txt"),
    os.path.join(root, "d130_a1", "gpu_dim161_seed32_basis.txt"),
    fallback,
]
best_path, best_nsq = None, None
for p in candidates:
    if not os.path.isfile(p):
        continue
    rows = []
    for line in open(p).read().splitlines():
        s = line.strip().lstrip("[").rstrip("]").strip()
        if s:
            rows.append([int(x) for x in s.split()])
    if not rows:
        continue
    nsq = min(sum(x * x for x in r) for r in rows if any(r))
    if best_nsq is None or nsq < best_nsq:
        best_nsq = nsq
        best_path = p
print(best_path)
PY
}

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

CUR_BASIS="${1:-$(pick_best_basis)}"
echo "=== [Crown Defense d=134] Starting from best basis: ${CUR_BASIS} ==="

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

SEED_COUNTER=4540
for ATTEMPT in 1 2; do
    read -r CUR_NSQ CUR_ROUND NEXT_TARGET_SQ < <(compute_targets "${CUR_BASIS}")
    echo "=== [Crown Defense] stage=d134(f=27) attempt=${ATTEMPT}/2 | cur_nsq=${CUR_NSQ} (round=${CUR_ROUND}) -> target_nsq=${NEXT_TARGET_SQ} (goal_r0=$((NEXT_TARGET_SQ - 2000))) ==="
    if [ "${CUR_ROUND}" -le 3192 ]; then
        echo "=== [Crown Defense] Reached GH floor (round=${CUR_ROUND} <= 3192) — STOPPING! ==="
        exit 0
    fi

    SEED_COUNTER=$((SEED_COUNTER + 1))
    STAGE_OUT="${DEFEND_ROOT}/d134_a${ATTEMPT}"
    mkdir -p "${STAGE_OUT}"

    python -u "${SCRIPT}" \
        --basis "${CUR_BASIS}" \
        --out-dir "${STAGE_OUT}" \
        "${COMMON_ARGS[@]}" \
        --start-n 134 \
        --d4f-stages "27" \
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
            ARCHIVED="${DEFEND_ROOT}/solution_candidate_dim161_seed32_d134_a${ATTEMPT}_${NEW_NSQ}.json"
            cp "${STAGE_OUT}/solution_candidate_dim161_seed32.json" "${ARCHIVED}"
            echo "*** [Crown Defense] PRESERVED NEW RECORD CANDIDATE: ${ARCHIVED} (nsq=${NEW_NSQ}) ***"
        fi
        if [ "${BEAT_ROUNDED}" = "1" ]; then
            echo "=== [Crown Defense] Ratchet triggered on d=134 attempt=${ATTEMPT} (new_nsq=${NEW_NSQ})! ==="
            continue
        fi
    fi
    # Full d=134 pump completed naturally -> STOP unconditionally (NO d=136!)
    break
done

echo "=== [Crown Defense] FINAL d=134 STAGE COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
