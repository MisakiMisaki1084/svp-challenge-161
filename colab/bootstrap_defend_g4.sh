#!/usr/bin/env bash
# Fast ~3.5-min G4 Crown Defense bootstrap:
# 1. Installs system build deps + micromamba + Python 3.10 conda-forge SVP env
# 2. Builds Blackwell sm_120 G6K-GPU-Tensor (-y NOYR=1, MAX_DIM=144, GPUVECNUM=131072, PTX_MMA=1)
# 3. Immediately launches Crown Defense d=130 -> d=132 on verified 3303.7343 d=128 seed 32 basis
set -euo pipefail

WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
MAMBA_BIN="${WORK_ROOT}/bin/micromamba"
PATCH_DIR="${WORK_ROOT}/cuda/g6k_gpu_patch"

mkdir -p "${WORK_ROOT}/bin" "${WORK_ROOT}/logs" "${WORK_ROOT}/checkpoints" "${WORK_ROOT}/data" "${WORK_ROOT}/src"
echo "=== [bootstrap_defend_g4] START UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq autoconf automake libtool pkg-config ninja-build git curl bzip2

if [ ! -x "${MAMBA_BIN}" ]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${WORK_ROOT}/bin" --strip-components=1 bin/micromamba
    chmod +x "${MAMBA_BIN}"
fi

if [ ! -x "${ENV_DIR}/bin/python" ]; then
    "${MAMBA_BIN}" create -y -p "${ENV_DIR}" -c conda-forge \
        python=3.10 \
        fplll fpylll cysignals \
        "cython>=0.29.36,<3.0" \
        six numpy scipy setuptools wheel pip \
        gmp mpfr qd pkg-config
fi

echo "--- Building Blackwell sm_120 G6K-GPU-Tensor (NOYR=1, MAX_DIM=144, GPUVECNUM=131072, PTX_MMA=1) ---"
bash "${PATCH_DIR}/apply_and_build.sh" \
    --noyr \
    --max-dim 144 \
    --gpuvecnum 131072 \
    --ptx-mma 1 \
    --jobs 32 \
    --no-smoke

echo "=== [bootstrap_defend_g4] BUILD DONE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) — LAUNCHING UNIFIED CROWN DEFENSE d=130 -> 132 -> 134 ==="
bash "${WORK_ROOT}/run_gpu_seed32_defend_130.sh"
echo "=== [bootstrap_defend_g4] d=130 -> 132 COMPLETE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) — CHAINING INTO FINAL d=134 ==="
exec bash "${WORK_ROOT}/run_gpu_seed32_defend_134.sh"
