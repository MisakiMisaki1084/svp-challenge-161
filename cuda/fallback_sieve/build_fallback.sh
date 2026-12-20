#!/usr/bin/env bash
# Fast 3-second build + smoke test for cuda/fallback_sieve/libsieve_tc.so
# and PyTorch GPU Tensor-Core BGJ1 sieve (gpu_tensor_sieve.py).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -z "${SMS:-}" ]; then
    CC_RAW=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)
    SMS="${CC_RAW:-120}"
fi

echo "=== Building libsieve_tc.so for sm_${SMS} ==="
nvcc -O3 -std=c++17 \
    -gencode "arch=compute_${SMS},code=sm_${SMS}" \
    -gencode "arch=compute_${SMS},code=compute_${SMS}" \
    --shared -Xcompiler -fPIC \
    "${SCRIPT_DIR}/sieve_kernel.cu" \
    -lcublas \
    -o "${SCRIPT_DIR}/libsieve_tc.so"
ls -lh "${SCRIPT_DIR}/libsieve_tc.so"

echo "=== Smoke-testing libsieve_tc.so via ctypes ==="
python3 - "${SCRIPT_DIR}/libsieve_tc.so" <<'PY'
import ctypes, sys, numpy as np

lib = ctypes.CDLL(sys.argv[1])
lib.tc_bucket_pairs_f16.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_float,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_uint32,
]
lib.tc_bucket_pairs_f16.restype = ctypes.c_int

rng = np.random.default_rng(42)
M, D = 512, 128
Y = rng.standard_normal((M, D)).astype(np.float16)
# Make row 1 very close to row 0 so pair (0, 1) MUST be detected!
Y[1] = Y[0] + (rng.standard_normal(D) * 0.05).astype(np.float16)
lens = np.sum(Y.astype(np.float32) ** 2, axis=1).astype(np.float32)
max_p = 4096
oi = np.zeros(max_p, dtype=np.int32)
oj = np.zeros(max_p, dtype=np.int32)
osgn = np.zeros(max_p, dtype=np.int8)

cnt = lib.tc_bucket_pairs_f16(
    Y.ctypes.data, lens.ctypes.data, M, D, ctypes.c_float(5.0),
    oi.ctypes.data, oj.ctypes.data, osgn.ctypes.data, max_p
)
assert cnt >= 1, f"Expected >= 1 reducing pair, got {cnt}"
pairs = [(int(oi[k]), int(oj[k]), int(osgn[k])) for k in range(cnt)]
assert (0, 1, -1) in pairs, f"Expected planted pair (0, 1, -1) in {pairs[:10]}"
print(f"libsieve_tc.so tc_bucket_pairs_f16 PASS! found={cnt}, planted (0,1,-1) verified.")
PY

echo "=== Running gpu_tensor_sieve.py --selftest ==="
python3 "${SCRIPT_DIR}/gpu_tensor_sieve.py" --selftest
echo "=== Fallback sieve suite READY ==="
