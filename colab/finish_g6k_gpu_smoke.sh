#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT="/content/svp_work"
ENV_DIR="${WORK_ROOT}/envs/svp"
SRC_DIR="${WORK_ROOT}/src/G6K-GPU-Tensor"
export PATH="${ENV_DIR}/bin:/usr/local/cuda/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export PKG_CONFIG_PATH="${ENV_DIR}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:/usr/local/cuda/lib64:${SRC_DIR}/kernel:${LD_LIBRARY_PATH:-}"
export CPATH="${ENV_DIR}/include:${CPATH:-}"
export LIBRARY_PATH="${ENV_DIR}/lib:${LIBRARY_PATH:-}"

cd "${SRC_DIR}"
sed -i 's/0\.0\.1-blackwell/0.0.1+blackwell/g' setup.py
python setup.py build_ext --inplace -j 16

echo "--- Verifying shared library linkage ---"
ls -lh kernel/libG6K.so g6k/siever*.so g6k/siever_params*.so
ldd kernel/libG6K.so | grep -E 'cuda|cublas|curand|gmp|not found' || true
if ldd kernel/libG6K.so | grep -q "stubs/libcuda"; then
    echo "ERROR: libG6K.so linked against stubs/libcuda!" >&2
    exit 1
fi

echo "--- Quick GPU G6K import check ---"
PYTHONPATH="${SRC_DIR}" python -c '
import g6k
from g6k import Siever, SieverParams
sp = SieverParams(gpus=1, gpu_bucketer="bgj1", gpu_triple=True)
print("GPU G6K IMPORT OK!", g6k.__file__, "bucketer=", sp.gpu_bucketer, "triple=", sp.gpu_triple)
'

echo "--- Running dim-100 GPU G6K smoke test ---"
PYTHONPATH="${SRC_DIR}" python "${WORK_ROOT}/cuda/g6k_gpu_patch/smoke_gpu_sieve.py" \
    --basis "${WORK_ROOT}/data/svpchallengedim100seed0.txt" \
    --threads 16 \
    --ckpt "${WORK_ROOT}/checkpoints/smoke_gpu_dim100_ckpt.json"

echo "=== DONE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
