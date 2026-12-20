#!/usr/bin/env bash
# Idempotent Colab G4 toolchain setup + dim-100 smoke test.
# Uses micromamba + Python 3.10 conda-forge env (/content/svp_work/envs/svp) to avoid
# Python 3.13 / Cython 3.0 incompatibilities with fpylll/g6k/G6K-GPU-Tensor,
# while leaving system Python 3.13 (torch 2.14+cu130, cupy 14.0.1) intact.
set -euo pipefail

WORK_ROOT="/content/svp_work"
SRC_DIR="${WORK_ROOT}/src"
ENV_DIR="${WORK_ROOT}/envs/svp"
MAMBA_BIN="${WORK_ROOT}/bin/micromamba"
JOBS="$(nproc)"

mkdir -p "${WORK_ROOT}/bin" "${WORK_ROOT}/logs" "${WORK_ROOT}/checkpoints" "${WORK_ROOT}/data" "${SRC_DIR}"
echo "=== [setup_toolchain] START UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) JOBS=${JOBS} ==="

echo "--- 1. Install system autotools / build helpers ---"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq autoconf automake libtool pkg-config ninja-build git curl bzip2

echo "--- 2. Install micromamba ---"
if [ ! -x "${MAMBA_BIN}" ]; then
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${WORK_ROOT}/bin" --strip-components=1 bin/micromamba
    chmod +x "${MAMBA_BIN}"
fi
"${MAMBA_BIN}" --version

echo "--- 3. Create Python 3.10 SVP env with fplll + fpylll + cysignals + cython<3 ---"
if [ ! -x "${ENV_DIR}/bin/python" ]; then
    "${MAMBA_BIN}" create -y -p "${ENV_DIR}" -c conda-forge \
        python=3.10 \
        fplll fpylll cysignals \
        "cython>=0.29.36,<3.0" \
        six numpy scipy pytest setuptools wheel pip \
        gmp mpfr qd pkg-config
fi

export PATH="${ENV_DIR}/bin:${PATH}"
export CONDA_PREFIX="${ENV_DIR}"
export PKG_CONFIG_PATH="${ENV_DIR}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="${ENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
export CPATH="${ENV_DIR}/include:${CPATH:-}"
export LIBRARY_PATH="${ENV_DIR}/lib:${LIBRARY_PATH:-}"

python -c "import fpylll, cysignals, numpy, scipy; print('ENV OK: fpylll=', fpylll.__version__, 'py=', __import__('sys').version.split()[0])"

echo "--- 4. Clone & build CPU fplll/g6k (with AVX2/AVX-512 native flags on 48-core EPYC) ---"
if [ ! -d "${SRC_DIR}/g6k" ]; then
    git clone --depth 1 https://github.com/fplll/g6k.git "${SRC_DIR}/g6k"
fi

if ! python -c "import g6k" 2>/dev/null; then
    cd "${SRC_DIR}/g6k"
    ls -la
    if [ -f "kernel/configure.ac" ]; then
        pushd kernel
        autoreconf -i
        ./configure \
            --prefix="${ENV_DIR}" \
            CPPFLAGS="-I${ENV_DIR}/include" \
            LDFLAGS="-L${ENV_DIR}/lib -Wl,-rpath,${ENV_DIR}/lib" \
            CXXFLAGS="-O3 -march=native"
        make -j"${JOBS}"
        popd
    elif [ -f "configure.ac" ]; then
        autoreconf -i
        ./configure \
            --prefix="${ENV_DIR}" \
            CPPFLAGS="-I${ENV_DIR}/include" \
            LDFLAGS="-L${ENV_DIR}/lib -Wl,-rpath,${ENV_DIR}/lib" \
            CXXFLAGS="-O3 -march=native"
        make -j"${JOBS}"
    fi
    # Build Cython extensions
    CFLAGS="-I${ENV_DIR}/include -O3" \
    CXXFLAGS="-I${ENV_DIR}/include -O3 -march=native" \
    LDFLAGS="-L${ENV_DIR}/lib -Wl,-rpath,${ENV_DIR}/lib" \
        python setup.py build_ext --inplace -j "${JOBS}"
    python -m pip install --no-build-isolation --no-deps -e .
fi

python -c "import g6k; from g6k import Siever; print('CPU g6k IMPORT OK!')"

echo "--- 5. Pre-clone G6K-GPU-Tensor (ready for Blackwell sm_120 patch) ---"
if [ ! -d "${SRC_DIR}/G6K-GPU-Tensor" ]; then
    git clone --depth 1 https://github.com/WvanWoerden/G6K-GPU-Tensor.git "${SRC_DIR}/G6K-GPU-Tensor" || true
fi
if [ -d "${SRC_DIR}/G6K-GPU-Tensor" ]; then
    ls -la "${SRC_DIR}/G6K-GPU-Tensor" | head -n 30
fi

echo "--- 6. Record setup summary ---"
python - <<'PY'
import json, sys, os
from datetime import datetime, timezone
res = {
    "utc": datetime.now(timezone.utc).isoformat(),
    "env_python": sys.version,
    "env_prefix": sys.prefix,
}
for mod in ["fpylll", "cysignals", "g6k", "numpy", "scipy", "Cython"]:
    try:
        m = __import__(mod)
        res[mod] = getattr(m, "__version__", "OK")
    except Exception as e:
        res[mod] = f"FAIL: {e}"
print(json.dumps(res, indent=2))
with open("/content/svp_work/setup_summary.json", "w") as f:
    json.dump(res, f, indent=2)
PY

echo "--- 7. Run dim-100 Darmstadt SVP smoke test if basis file is present ---"
if [ -f "${WORK_ROOT}/data/svpchallengedim100seed0.txt" ] && [ -f "${WORK_ROOT}/smoke_dim100.py" ]; then
    python "${WORK_ROOT}/smoke_dim100.py" \
        --basis "${WORK_ROOT}/data/svpchallengedim100seed0.txt" \
        --seed 0 \
        --threads 24 \
        --sieve-dim 68 \
        --ckpt "${WORK_ROOT}/checkpoints/smoke_dim100_ckpt.json"
fi

echo "=== [setup_toolchain] DONE UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
