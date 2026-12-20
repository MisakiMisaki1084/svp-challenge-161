#!/usr/bin/env bash
# Reproducible, idempotent Blackwell sm_120 (CUDA 13.0 + GCC 13.3 + Python 3.10)
# patch + build + smoke-test script for WvanWoerden/G6K-GPU-Tensor.
#
# Builds IN-PLACE at /content/svp_work/src/G6K-GPU-Tensor without clobbering
# the installed CPU fplll/g6k in /content/svp_work/envs/svp.
# Defaults tuned for 161-dim SVP on 96GB RTX PRO 6000 + 176GB RAM (runchal2.sh):
#   -y (NOYR=1 POPCOUNT=0: 4.1x RAM savings, ~328 B/vec + GPU extend/recompute)
#   MAX_DIM=144, GPUVECNUM=131072, PTX_MMA=1 (838 TFLOPS on sm_120)
#
# To use GPU G6K in any Python script:
#   PYTHONPATH=/content/svp_work/src/G6K-GPU-Tensor /content/svp_work/envs/svp/bin/python ...
set -euo pipefail

WORK_ROOT="${WORK_ROOT:-/content/svp_work}"
ENV_DIR="${ENV_DIR:-${WORK_ROOT}/envs/svp}"
SRC_DIR="${SRC_DIR:-${WORK_ROOT}/src/G6K-GPU-Tensor}"
PATCH_DIR="${PATCH_DIR:-${WORK_ROOT}/cuda/g6k_gpu_patch}"
MAX_DIM="${MAX_DIM:-144}"
GPUVECNUM="${GPUVECNUM:-131072}"
PTX_MMA="${PTX_MMA:-1}"
NOYR="${NOYR:-1}"
NO_CLEAN="${NO_CLEAN:-0}"
JOBS="${JOBS:-24}"
RUN_SMOKE="${RUN_SMOKE:-1}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --max-dim)   MAX_DIM="$2"; shift 2 ;;
        --gpuvecnum) GPUVECNUM="$2"; shift 2 ;;
        --ptx-mma)   PTX_MMA="$2"; shift 2 ;;
        --noyr)      NOYR=1; shift ;;
        --with-yr)   NOYR=0; shift ;;
        --no-clean)  NO_CLEAN=1; shift ;;
        --jobs)      JOBS="$2"; shift 2 ;;
        --no-smoke)  RUN_SMOKE=0; shift ;;
        *)           echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

echo "=== [G6K-GPU-Tensor Blackwell Build] START UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "SRC_DIR=${SRC_DIR} MAX_DIM=${MAX_DIM} GPUVECNUM=${GPUVECNUM} PTX_MMA=${PTX_MMA} NOYR=${NOYR} NO_CLEAN=${NO_CLEAN} JOBS=${JOBS}"

# 1. Activate conda-forge Python 3.10 SVP env (fplll, fpylll, cysignals, cython<3, gmp, mpfr, qd)
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export PKG_CONFIG_PATH="${ENV_DIR}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export CPATH="${ENV_DIR}/include:${CPATH:-}"
export LIBRARY_PATH="${ENV_DIR}/lib:${LIBRARY_PATH:-}"

python --version
nvcc --version | tail -n 2
g++ --version | head -n 1

# 2. Auto-detect GPU SM architecture (sm_120 on RTX PRO 6000 Blackwell, sm_89 on L4, etc.)
if [ -z "${SMS:-}" ]; then
    CC_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')
    SMS="${CC_RAW:-120}"
fi
echo "Target GPU SMS=${SMS}"

# 3. Optional fast WMMA/PTX layout check if test_wmma_layout.cu is present
if [ -f "${PATCH_DIR}/test_wmma_layout.cu" ] && [ ! -x "${PATCH_DIR}/test_wmma_layout" ]; then
    echo "--- Running sm_${SMS} WMMA/PTX diagnostic ---"
    nvcc -O3 -std=c++17 -gencode "arch=compute_${SMS},code=sm_${SMS}" \
        "${PATCH_DIR}/test_wmma_layout.cu" -o "${PATCH_DIR}/test_wmma_layout"
    "${PATCH_DIR}/test_wmma_layout"
fi

# 4. Clone G6K-GPU-Tensor if missing
if [ ! -d "${SRC_DIR}" ]; then
    mkdir -p "$(dirname "${SRC_DIR}")"
    git clone --depth 1 https://github.com/WvanWoerden/G6K-GPU-Tensor.git "${SRC_DIR}"
fi

# 5. Apply Blackwell + CUDA 13 + GCC 13 + Python 3.10 patches (idempotent)
echo "--- Applying Blackwell patches ---"
python "${PATCH_DIR}/patch_g6k_blackwell.py" "${SRC_DIR}"

# 6. Build kernel/libG6K.so and Cython extensions IN-PLACE
cd "${SRC_DIR}"
if [ ! -d "parallel-hashmap" ]; then
    git clone --depth 1 https://github.com/cr-marcstevens/parallel-hashmap
fi

NOYR_FLAG=""
if [ "${NOYR}" = "1" ]; then
    NOYR_FLAG="-y"
fi

if [ "${NO_CLEAN}" = "1" ] && [ -f "Makefile.local" ] && [ -f "cuda/GPUStreamGeneral.o" ]; then
    echo "--- Incremental link + Cython build (--no-clean) ---"
    make -C kernel -j "${JOBS}"
    python setup.py build_ext --inplace -j "${JOBS}" || python setup.py build_ext --inplace
else
    echo "--- Full build G6K-GPU-Tensor (SMS=${SMS}, MAX_SIEVING_DIM=${MAX_DIM}, GPUVECNUM=${GPUVECNUM}, PTX_MMA=${PTX_MMA}, NOYR=${NOYR}) ---"
    chmod +x rebuild.sh
    SMS="${SMS}" ./rebuild.sh \
        -f \
        ${NOYR_FLAG} \
        -m "${MAX_DIM}" \
        --gpuvecnum "${GPUVECNUM}" \
        --ptx-mma "${PTX_MMA}" \
        --sms "${SMS}" \
        --with-cuda /usr/local/cuda \
        -j "${JOBS}"
fi

# Verify shared libraries and linkage (ensure NO stubs/libcuda.so!)
echo "--- Verifying shared library linkage ---"
ls -lh kernel/libG6K.so g6k/siever*.so g6k/siever_params*.so
ldd kernel/libG6K.so | grep -E "cuda|cublas|curand|gmp|not found" || true
if ldd kernel/libG6K.so | grep -q "stubs/libcuda"; then
    echo "ERROR: libG6K.so linked against stubs/libcuda!" >&2
    exit 1
fi

# 7. Quick Python import check (isolated via PYTHONPATH so CPU g6k in site-packages is untouched)
PYTHONPATH="${SRC_DIR}" python -c '
import g6k
from g6k import Siever, SieverParams
from g6k.algorithms.pump import pump
from g6k.algorithms.workout import workout
sp = SieverParams(gpus=1, gpu_bucketer="bgj1", gpu_triple=True)
print("GPU G6K IMPORT OK!", g6k.__file__, "bucketer=", sp.gpu_bucketer, "triple=", sp.gpu_triple)
'

# 8. Run GPU dim-100 smoke test if enabled
if [ "${RUN_SMOKE}" = "1" ] && [ -f "${PATCH_DIR}/smoke_gpu_sieve.py" ]; then
    echo "--- Running GPU G6K smoke test ---"
    BASIS_100="${WORK_ROOT}/data/svpchallengedim100seed0.txt"
    if [ -f "${BASIS_100}" ]; then
        PYTHONPATH="${SRC_DIR}" python "${PATCH_DIR}/smoke_gpu_sieve.py" \
            --basis "${BASIS_100}" \
            --threads 16 \
            --ckpt "${WORK_ROOT}/checkpoints/smoke_gpu_dim100_ckpt.json"
    else
        PYTHONPATH="${SRC_DIR}" python "${PATCH_DIR}/smoke_gpu_sieve.py" \
            --random-dim 80 \
            --threads 16 \
            --ckpt "${WORK_ROOT}/checkpoints/smoke_gpu_dim80_ckpt.json"
    fi
fi

echo "=== [G6K-GPU-Tensor Blackwell Build] DONE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
