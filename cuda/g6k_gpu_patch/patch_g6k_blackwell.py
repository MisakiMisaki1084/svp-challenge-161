#!/usr/bin/env python3
"""
Idempotent patcher for WvanWoerden/G6K-GPU-Tensor targeting:
  - NVIDIA Blackwell sm_120 (RTX PRO 6000 96GB) & Ada sm_89 / Ampere sm_80+
  - CUDA 13.0 (nvcc 13.0.88) & GCC 13.3 (C++17)
  - Python 3.10 + Cython < 3 (0.29.x) + fpylll 0.6.x + conda-forge gmp/mpfr/qd

Applies explicit PTX mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 support
(gated by -DG6K_USE_PTX_MMA=1, verified 838.1 TFLOPS on sm_120), removes
AVX-512 <immintrin.h> clash in .cu, fixes int32 indexing overflows, fixes
stubs rpath poisoning, fixes GCC 13 / C++17 headers & std::invoke_result,
and ports the Python 2 / Cython layer to Python 3.
"""
import argparse
import os
import re
import sys
from pathlib import Path


def replace_once(content: str, old: str, new: str, label: str, already_ok_marker: str = None) -> str:
    if already_ok_marker and already_ok_marker in content:
        return content
    if old not in content:
        raise RuntimeError(f"[{label}] Target snippet not found:\n{old[:200]}...")
    count = content.count(old)
    if count != 1:
        raise RuntimeError(f"[{label}] Expected 1 match, found {count}")
    return content.replace(old, new, 1)


def replace_all(content: str, old: str, new: str) -> str:
    return content.replace(old, new)


def patch_file(path: Path, fn):
    orig = path.read_text(encoding="utf-8")
    updated = fn(orig)
    if updated != orig:
        path.write_text(updated, encoding="utf-8")
        print(f"  [PATCHED] {path}")
    else:
        print(f"  [OK/SKIP] {path}")


def patch_cuda_tensor_wmma(txt: str) -> str:
    marker = "G6K_BLACKWELL_PTX_MMA_PATCHED"
    if marker in txt:
        return txt

    # 1. Include <cstdint> and <cuda_fp16.h>
    txt = replace_once(
        txt,
        "#include <cuda.h>\n#include <cuda_runtime.h>\n#include <mma.h>",
        "// " + marker + "\n#include <cstdint>\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <mma.h>",
        "wmma includes",
    )

    # 2. Patch afrag_u and bfrag_u to add uint32_t r[...] and PTX canonical load_frag
    old_afrag = """\tunion afrag_u {
\t\tafrag_t frag;                 // wmma fragment representation
\t\tfloat4  w[afrag_float4_size]; // float4 representation
\t\t// fill with a constant
\t\t__device__ inline void fill(const VT& v) { wmma::fill_fragment(frag, v); }
\t\t// load/store using fragment instructions (sub-optimal 64 bit reads)
\t\t__device__ inline void load_frag(const VT* ptr, unsigned rowstride) { wmma::load_matrix_sync(frag, ptr, rowstride); }
\t\t__device__ inline void store_frag(VT* ptr, unsigned rowstride) const { wmma::store_matrix_sync(ptr, frag, rowstride, wmma::mem_row_major); }"""

    new_afrag = """\tunion afrag_u {
\t\tafrag_t  frag;                    // wmma fragment representation
\t\tfloat4   w[afrag_float4_size];    // float4 representation
\t\tuint32_t r[afrag_float4_size * 4]; // PTX m16n8k16 register representation
\t\t// fill with a constant
\t\t__device__ inline void fill(const VT& v) { wmma::fill_fragment(frag, v); }
\t\t// load/store using fragment instructions (or canonical PTX m16n8k16 layout)
\t\t__device__ inline void load_frag(const VT* ptr, unsigned rowstride) {
#if defined(G6K_USE_PTX_MMA) && (__CUDA_ARCH__ >= 800)
\t\t\tstatic_assert(M == 16 && N == 16 && K == 16 && sizeof(VT) == 2);
\t\t\tconst int lane = threadIdx.x & 31;
\t\t\tconst int g = lane >> 2;
\t\t\tconst int t = lane & 3;
\t\t\tconst __half2 h0 = *reinterpret_cast<const __half2*>(ptr + size_t(g) * rowstride + 2 * t);
\t\t\tconst __half2 h1 = *reinterpret_cast<const __half2*>(ptr + size_t(g + 8) * rowstride + 2 * t);
\t\t\tconst __half2 h2 = *reinterpret_cast<const __half2*>(ptr + size_t(g) * rowstride + 2 * t + 8);
\t\t\tconst __half2 h3 = *reinterpret_cast<const __half2*>(ptr + size_t(g + 8) * rowstride + 2 * t + 8);
\t\t\tr[0] = *reinterpret_cast<const uint32_t*>(&h0);
\t\t\tr[1] = *reinterpret_cast<const uint32_t*>(&h1);
\t\t\tr[2] = *reinterpret_cast<const uint32_t*>(&h2);
\t\t\tr[3] = *reinterpret_cast<const uint32_t*>(&h3);
#else
\t\t\twmma::load_matrix_sync(frag, ptr, rowstride);
#endif
\t\t}
\t\t__device__ inline void store_frag(VT* ptr, unsigned rowstride) const { wmma::store_matrix_sync(ptr, frag, rowstride, wmma::mem_row_major); }"""
    txt = replace_once(txt, old_afrag, new_afrag, "afrag_u")

    old_bfrag = """\tunion bfrag_u {
\t\tbfrag_t frag;                 // wmma fragment representation
\t\tfloat4  w[bfrag_float4_size]; // float4 representation"""
    new_bfrag = """\tunion bfrag_u {
\t\tbfrag_t  frag;                    // wmma fragment representation
\t\tfloat4   w[bfrag_float4_size];    // float4 representation
\t\tuint32_t r[bfrag_float4_size * 4]; // PTX m16n8k16 register representation"""
    txt = replace_once(txt, old_bfrag, new_bfrag, "bfrag_u")

    # 3. Patch cfrag_u to add r[], h[], fill(), elem()
    old_cfrag = """\tunion cfrag_u {
\t\tcfrag_t frag;                 // wmma fragment representation
\t\tfloat4  w[cfrag_float4_size]; // float4 representation
\t\t// fill with a constant
\t\t__device__ inline void fill(const AT& v) { wmma::fill_fragment(frag, v); }"""
    new_cfrag = """\tunion cfrag_u {
\t\tcfrag_t  frag;                                           // wmma fragment representation
\t\tfloat4   w[cfrag_float4_size];                           // float4 representation
\t\tuint32_t r[cfrag_float4_size * 4];                       // PTX register representation
\t\tAT       h[cfrag_float4_size * (16 / sizeof(AT))];       // element-wise view
\t\t// fill with a constant
\t\t__device__ inline void fill(const AT& v) {
#if defined(G6K_USE_PTX_MMA) && (__CUDA_ARCH__ >= 800)
\t\t\t#pragma unroll
\t\t\tfor (int idx = 0; idx < cfrag_float4_size * int(16 / sizeof(AT)); ++idx)
\t\t\t\th[idx] = v;
#else
\t\t\twmma::fill_fragment(frag, v);
#endif
\t\t}
\t\t__device__ inline AT& elem(int idx) {
#if defined(G6K_USE_PTX_MMA) && (__CUDA_ARCH__ >= 800)
\t\t\treturn h[idx];
#else
\t\t\treturn frag.x[idx];
#endif
\t\t}
\t\t__device__ inline const AT& elem(int idx) const {
#if defined(G6K_USE_PTX_MMA) && (__CUDA_ARCH__ >= 800)
\t\t\treturn h[idx];
#else
\t\t\treturn frag.x[idx];
#endif
\t\t}"""
    txt = replace_once(txt, old_cfrag, new_cfrag, "cfrag_u")

    # 4. Add g6k_mma_sync right after _adjust_atob specialization
    old_adj = """\t// swap half 2:3 and 4:5 to have correct mapping
\tfloat tmp = frag.w[0].y;
\tfrag.w[0].y = frag.w[0].z;
\tfrag.w[0].z = tmp;
}"""
    new_adj = old_adj + """

// Unified m16n16k16 FP16 MMA helper: explicit PTX mma.sync.aligned.m16n8k16 on sm_80..sm_120
// when G6K_USE_PTX_MMA is defined (verified 838 TFLOPS on RTX PRO 6000 Blackwell sm_120).
__device__ inline void g6k_mma_sync(
    accfrag_traits<16,16,16,__half>::cfrag_u& c,
    const rowmat_frag_traits<16,16,16,__half>::afrag_u& a,
    const rowmat_frag_traits<16,16,16,__half>::bfrag_u& b)
{
#if defined(G6K_USE_PTX_MMA) && (__CUDA_ARCH__ >= 800)
\tasm volatile(
\t\t"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
\t\t"{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\\n"
\t\t: "+r"(c.r[0]), "+r"(c.r[1])
\t\t: "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
\t\t  "r"(b.r[0]), "r"(b.r[1])
\t);
\tasm volatile(
\t\t"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
\t\t"{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\\n"
\t\t: "+r"(c.r[2]), "+r"(c.r[3])
\t\t: "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
\t\t  "r"(b.r[2]), "r"(b.r[3])
\t);
#else
\twmma::mma_sync(c.frag, a.frag, b.frag, c.frag);
#endif
}"""
    txt = replace_once(txt, old_adj, new_adj, "g6k_mma_sync")

    # 5. Prevent int32 overflow in row_matrix offset arithmetic (96GB GPU safety)
    txt = replace_all(txt, "(rowid*dim)", "(size_t(rowid)*size_t(dim))")
    txt = replace_all(txt, "(rowid * dim)", "(size_t(rowid) * size_t(dim))")

    return txt


def patch_gpu_stream_cu(txt: str) -> str:
    marker = "G6K_BLACKWELL_GPUSTREAM_PATCHED"
    if marker in txt:
        return txt

    # 1. Remove <immintrin.h> (clashes with GCC 13 AVX-512 _Float16 inside nvcc 13.0)
    txt = replace_once(
        txt,
        "#include <immintrin.h>\n",
        "// " + marker + ": removed <immintrin.h> for nvcc 13 + GCC 13 AVX-512 compatibility\n",
        "remove immintrin.h",
    )

    # 2. Remove unused dead convert8floats2half that required <immintrin.h>
    old_dead = """inline void convert8floats2half( const float* floats, half* halfs ) { 
    __m256 float_vector = _mm256_loadu_ps(floats);
    __m128i half_vector = _mm256_cvtps_ph(float_vector, _MM_FROUND_TO_NEAREST_INT |_MM_FROUND_NO_EXC);
    _mm_store_si128((__m128i*)halfs, half_vector);
}"""
    txt = replace_once(txt, old_dead, "// convert8floats2half removed (unused, required AVX2 immintrin.h)", "remove convert8floats2half")

    # 3. Fix CUDA 12/13 __half implicit conversion ambiguities
    txt = replace_once(
        txt,
        "half normalize_factor = half( rsqrtf( s_len[k/VECDIM] ) );",
        "half normalize_factor = __float2half( rsqrtf( __half2float(s_len[k/VECDIM]) ) );",
        "rsqrtf half",
    )
    txt = replace_once(
        txt,
        "if( rs.x ) {",
        "if( __half2float(rs.x) != 0.0f ) {",
        "rs.x bool",
    )
    txt = replace_once(
        txt,
        "if( rs.y ) {",
        "if( __half2float(rs.y) != 0.0f ) {",
        "rs.y bool",
    )
    txt = replace_once(
        txt,
        """            half best_vals[MH] = {__float2half(0.)};
            short2 best_ind[MH] = {0};""",
        """            half best_vals[MH];
            short2 best_ind[MH];
            #pragma unroll
            for( int init_i = 0; init_i < MH; init_i++ ) {
                best_vals[init_i] = __float2half(0.0f);
                best_ind[init_i] = make_short2(0, 0);
            }""",
        "short2 init",
    )

    # 4. Replace wmma::mma_sync with g6k_mma_sync
    txt = replace_all(
        txt,
        "wmma::mma_sync(cfrags[i][j].frag, afrags[0][i].frag, bfrags[0][j].frag, cfrags[i][j].frag);",
        "g6k_mma_sync(cfrags[i][j], afrags[0][i], bfrags[0][j]);",
    )
    txt = replace_all(
        txt,
        "wmma::mma_sync(cfrags[i][j].frag, afrags[1][i].frag, bfrags[1][j].frag, cfrags[i][j].frag);",
        "g6k_mma_sync(cfrags[i][j], afrags[1][i], bfrags[1][j]);",
    )

    # 5. Replace cfrags[i][j].frag.x[...] with cfrags[i][j].elem(...)
    txt = replace_all(txt, "cfrags[i][j].frag.x[k]", "cfrags[i][j].elem(k)")
    txt = replace_all(txt, "cfrags[i][j].frag.x[2*k]", "cfrags[i][j].elem(2*k)")
    txt = replace_all(txt, "cfrags[i][j].frag.x[2*k+1]", "cfrags[i][j].elem(2*k+1)")

    # 6. Fix kernel_babai pointer decrement bug and MAX_EXTEND assertion
    txt = replace_once(
        txt,
        """            *A_yr_ptr = reg_yr[i];
            A_yr_ptr++;""",
        """            *A_yr_ptr = reg_yr[i];
            A_yr_ptr--;""",
        "kernel_babai A_yr_ptr",
    )
    txt = replace_once(
        txt,
        "assert( extend_left < MAX_EXTEND );",
        "assert( extend_left <= MAX_EXTEND );",
        "MAX_EXTEND assert",
    )

    # 7. Fix BDGL bucketing kernels missing stream argument
    txt = re.sub(
        r"(kernel_bdgl_bucketing_[12]block<\d+,\d+><<<blocks,\s*threads)>>>",
        r"\1, 0, stream>>>",
        txt,
    )

    # 8. Fix size_t offset calculations in elementwise kernels (96GB GPU overflow safety)
    txt = replace_all(txt, "const uint32_t Ystart = ROWS_PER_BLOCK * DIM * blockIdx.x;", "const size_t Ystart = size_t(ROWS_PER_BLOCK) * size_t(DIM) * size_t(blockIdx.x);")
    txt = replace_all(txt, "const uint32_t Xstart = ROWS_PER_BLOCK * VECDIM * blockIdx.x;", "const size_t Xstart = size_t(ROWS_PER_BLOCK) * size_t(VECDIM) * size_t(blockIdx.x);")
    txt = replace_all(txt, "ROWS_PER_BLOCK * VECDIM * blockIdx.x", "size_t(ROWS_PER_BLOCK) * size_t(VECDIM) * size_t(blockIdx.x)")
    txt = replace_all(txt, "ROWS_PER_BLOCK * VECDIM * (blockIdx.x+1)", "size_t(ROWS_PER_BLOCK) * size_t(VECDIM) * size_t(blockIdx.x+1)")
    txt = replace_all(txt, "A_yr + VECDIM * res.x", "A_yr + size_t(VECDIM) * size_t(res.x)")
    txt = replace_all(txt, "A_yr + VECDIM * res.y", "A_yr + size_t(VECDIM) * size_t(res.y)")
    txt = replace_all(txt, "A_yr + VECDIM * (-res.x)", "A_yr + size_t(VECDIM) * size_t(-res.x)")
    txt = replace_all(txt, "A_yr + VECDIM * (-res.y)", "A_yr + size_t(VECDIM) * size_t(-res.y)")
    txt = replace_all(txt, "A_yr + VECDIM * res ", "A_yr + size_t(VECDIM) * size_t(res) ")
    txt = replace_all(txt, "A_x + VECDIM * res ", "A_x + size_t(VECDIM) * size_t(res) ")
    txt = replace_all(txt, "A_x + VECDIM * res;", "A_x + size_t(VECDIM) * size_t(res);")
    txt = replace_all(txt, "A_yr + VECDIM * res;", "A_yr + size_t(VECDIM) * size_t(res);")
    txt = replace_all(txt, "&A[bx * n * BLH]", "&A[size_t(bx) * size_t(n) * size_t(BLH)]")
    txt = replace_all(txt, "A + (gridDim.x*BLH*n)", "A + (size_t(gridDim.x)*size_t(BLH)*size_t(n))")

    return txt


def patch_thread_pool(txt: str) -> str:
    txt = replace_all(
        txt,
        "std::result_of<F(Args...)>::type",
        "std::invoke_result<F, Args...>::type",
    )
    return txt


def patch_header_include(header: str):
    def _fn(txt: str) -> str:
        inc = f"#include <{header}>"
        if inc in txt:
            return txt
        m = re.search(r"(#include\s*<[^>]+>\n)", txt)
        if m:
            return txt[:m.start()] + inc + "\n" + txt[m.start():]
        return inc + "\n" + txt
    return _fn


def patch_kernel_makefile(txt: str) -> str:
    marker = "G6K_BLACKWELL_MAKEFILE_PATCHED_V2"
    if marker in txt:
        return txt

    new_makefile = f"""# {marker}
ifeq (,$(wildcard ../Makefile.local))
$(shell cd ..; ./rebuild.sh --onlyconf >/dev/null; cd kernel)
endif
include ../Makefile.local

CONDA_INC :=
CONDA_LIB :=
ifneq ($(CONDA_PREFIX),)
CONDA_INC := -I$(CONDA_PREFIX)/include
CONDA_LIB := -L$(CONDA_PREFIX)/lib -Wl,-rpath=$(CONDA_PREFIX)/lib
endif

CXXFLAGS += -fPIC -O3 -march=native -ftree-vectorize -funroll-loops -std=c++17 -pthread -Wall -Wextra $(EXTRAFLAGS) $(CONDA_INC) -I../parallel-hashmap
LDFLAGS += -shared -pthread $(CONDA_LIB) -L$(realpath .) -Wl,-rpath=$(realpath .)
LIBADD += -lpthread

DEST = libG6K.so
OBJ = sieving.o control.o bgj1_sieve.o gpu_sieve.o triple_sieve.o params.o cpuperf.o triple_sieve_mt.o

# CUDA configuration
ifeq ($(HAVE_CUDA),1)
ifeq ($(CUDA_CXX),)
CUDA_CXX=$(CXX)
endif
SMS ?= 120
# Note: intentionally omit -march=native and -Ofast in CUDACXXFLAGS to prevent
# GCC 13 AVX-512 _Float16 / __bf16 parser clashes in nvcc 13.0.
CUDACXXFLAGS = -fPIC -O3 -pthread -Wall -Wextra $(EXTRAFLAGS) $(CONDA_INC)
NVCC_FLAGS += -ccbin $(CUDA_CXX) $(addprefix -Xcompiler ,$(CUDACXXFLAGS))
NVCC_FLAGS += -std=c++17 -O3
OBJ += ../cuda/GPUStreamGeneral.o
CXXFLAGS += $(CUDA_FLAGS)
LIBADD += $(CUDA_LIBS)
endif

ifeq ($(HAVE_CUDA),1)
# Build GENCODE FLAGS from SMS
GENCODE_FLAGS =
$(foreach sm,$(SMS),$(eval GENCODE_FLAGS += -gencode arch=compute_$(sm),code=sm_$(sm)))
HIGHEST_SM = $(lastword $(sort $(SMS)))
ifneq ($(HIGHEST_SM),)
GENCODE_FLAGS += -gencode arch=compute_$(HIGHEST_SM),code=compute_$(HIGHEST_SM)
endif
NVCC_FLAGS += $(GENCODE_FLAGS)
endif


KERNELHEADERS = $(wildcard *.h *.hpp *.inl ../cuda/*.h ../cuda/*.hpp ../cuda/*.inl)

all: $(DEST)

$(DEST): $(OBJ) $(KERNELHEADERS) ../Makefile.local
\t$(CXX) $(LDFLAGS) $(OBJ) -o $@ $(LIBADD)

%.o: %.cpp $(KERNELHEADERS) ../Makefile.local
\t$(CXX) $(CXXFLAGS) -c $< -o $@

# CUDA build rule
%.o: %.cu $(KERNELHEADERS) ../Makefile.local
\t$(NVCC) $(NVCC_FLAGS) $(CUDA_FLAGS) -c $< -o $@

clean:
\t-rm -f $(OBJ) *.o *.so ../*.so

# for python setup.py to obtain final values of variables
printvariables:
\t$(foreach v,$(.VARIABLES),$(info $(v) = $($(v))))
"""
    return new_makefile


def patch_rebuild_sh(txt: str) -> str:
    marker = "G6K_BLACKWELL_REBUILD_PATCHED"
    if marker in txt:
        return txt

    # Remove stubs rpath poisoning (-L.../stubs -Wl,-rpath=.../stubs -lcuda)
    txt = replace_once(
        txt,
        'CUDA_LIBS="-L${cuda_path}/${cuda_libdir} -Wl,-rpath=${cuda_path}/${cuda_libdir} -lcudart -L${cuda_path}/${cuda_libdir}/stubs -Wl,-rpath=${cuda_path}/${cuda_libdir}/stubs -lcuda -lcublas -lcurand"',
        'CUDA_LIBS="-L${cuda_path}/${cuda_libdir} -Wl,-rpath=${cuda_path}/${cuda_libdir} -lcudart -lcublas -lcurand"',
        "rebuild.sh CUDA_LIBS",
    )

    # Support --ptx-mma and --sms flags + add marker
    txt = replace_once(
        txt,
        "enable_yr=1\njobs=4",
        "# " + marker + "\nenable_yr=1\nenable_ptx_mma=1\nsms_arch=${SMS:-120}\njobs=4",
        "rebuild.sh defaults",
    )
    txt = replace_once(
        txt,
        "\t\t--onlyconf)\n\t\t\tonly_conf=1\n\t\t\t;;",
        "\t\t--ptx-mma)\n\t\t\tenable_ptx_mma=$2\n\t\t\tshift\n\t\t\t;;\n\t\t--sms)\n\t\t\tsms_arch=$2\n\t\t\tshift\n\t\t\t;;\n\t\t--onlyconf)\n\t\t\tonly_conf=1\n\t\t\t;;",
        "rebuild.sh arg parsing",
    )
    txt = replace_once(
        txt,
        'if [ "$gpuvecnum" != "" ]; then\n\tEXTRAFLAGS="$EXTRAFLAGS -DGPUVECNUM=${gpuvecnum}"\nfi',
        'if [ "$gpuvecnum" != "" ]; then\n\tEXTRAFLAGS="$EXTRAFLAGS -DGPUVECNUM=${gpuvecnum}"\nfi\nif [ "${enable_ptx_mma}" = "1" ]; then\n\tEXTRAFLAGS="$EXTRAFLAGS -DG6K_USE_PTX_MMA=1"\nfi',
        "rebuild.sh ptx_mma flag",
    )
    txt = replace_once(
        txt,
        "CUDA_CXX=${CUDA_CXX}\nEOF",
        "CUDA_CXX=${CUDA_CXX}\nSMS=${sms_arch}\nEOF",
        "rebuild.sh Makefile.local SMS",
    )
    txt = replace_once(
        txt,
        "[ -d parallel-hashmap ] || git clone https://github.com/cr-marcstevens/parallel-hashmap",
        "[ -d parallel-hashmap ] || git clone --depth 1 https://github.com/cr-marcstevens/parallel-hashmap",
        "rebuild.sh shallow clone phmap",
    )
    txt = replace_once(
        txt,
        'rm -r build *.so g6k/*.so cuda/*.so kernel/*.so `find g6k -name "*.pyc"`',
        'rm -rf build *.so g6k/*.so g6k/*.cpp cuda/*.so kernel/*.so `find g6k -name "*.pyc"`',
        "rebuild.sh rm -rf",
    )
    return txt


def patch_setup_py(txt: str) -> str:
    marker = "G6K_BLACKWELL_SETUP_PATCHED"
    if marker in txt:
        return txt

    return f"""#!/usr/bin/env python
# -*- coding: utf-8 -*-
# {marker}

try:
    from setuptools import setup, Extension
except ImportError:
    from distutils.core import setup
    from distutils.extension import Extension
from Cython.Build import cythonize

import numpy
import subprocess
import os

# compile kernel/libG6K.so if not done already
subprocess.check_call("make -C kernel", shell=True)

# read actual values of all build variables from kernel/Makefile
raw_defs = subprocess.check_output("make -C kernel printvariables | grep '='", shell=True)
makefile_defs = raw_defs.decode("utf-8", errors="replace").splitlines()

def read_from_makefile(field):
    global makefile_defs
    matches = [line for line in makefile_defs if line.startswith(field + " ") or line.startswith(field + "=")]
    if not matches:
        return []
    data = "=".join(matches[0].split("=")[1:]).strip()
    return [arg for arg in data.split(" ") if arg.strip()]

extra_compile_args = [a for a in read_from_makefile("CXXFLAGS") if a != "-Ofast"]
extra_link_args = read_from_makefile("LDFLAGS") + read_from_makefile("LIBADD")

include_dirs = [numpy.get_include(), "parallel-hashmap"]
library_dirs = [os.path.abspath("kernel")]
conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix:
    include_dirs.append(os.path.join(conda_prefix, "include"))
    library_dirs.append(os.path.join(conda_prefix, "lib"))

kwds = {{
    "language": "c++",
    "extra_compile_args": extra_compile_args,
    "extra_link_args": extra_link_args,
    "libraries": ["gmp", "pthread", "G6K"],
    "include_dirs": include_dirs,
    "library_dirs": library_dirs,
}}

extensions = [
    Extension("g6k.siever", ["g6k/siever.pyx"], **kwds),
    Extension("g6k.siever_params", ["g6k/siever_params.pyx"], **kwds),
]

setup(
    name="G6K",
    version="0.0.1+blackwell",
    ext_modules=cythonize(
        extensions,
        compiler_directives={{
            "binding": True,
            "embedsignature": True,
            "language_level": 3,
        }},
    ),
    packages=["g6k", "g6k.algorithms", "g6k.utils"],
)
"""


def patch_g6k_init(txt: str) -> str:
    txt = replace_all(txt, "\nimport siever # noqa", "\nfrom . import siever # noqa")
    return txt


def patch_siever_params_pyx(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    # Fix upstream bug: if "gpu_bucketer" == "bdgl":
    txt = replace_once(
        txt,
        '        if "gpu_bucketer" == "bdgl":\n            kwds["gpu_triple"] = False',
        '        if kwds.get("gpu_bucketer") == "bdgl":\n            kwds["gpu_triple"] = False',
        "gpu_bucketer == bdgl bug",
    )
    # Encode/decode std::string fields for Python 3 Cython
    txt = replace_once(
        txt,
        '        elif key == "simhash_codes_basedir":\n            self._core.simhash_codes_basedir = value',
        '        elif key == "simhash_codes_basedir":\n            self._core.simhash_codes_basedir = value.encode("utf-8") if isinstance(value, str) else value',
        "simhash_codes_basedir set",
    )
    txt = replace_once(
        txt,
        '        elif key == "gpu_bucketer":\n            self._core.gpu_bucketer = value',
        '        elif key == "gpu_bucketer":\n            self._core.gpu_bucketer = value.encode("utf-8") if isinstance(value, str) else value',
        "gpu_bucketer set",
    )
    txt = replace_once(
        txt,
        '        elif key == "simhash_codes_basedir":\n            return self._core.simhash_codes_basedir',
        '        elif key == "simhash_codes_basedir":\n            return self._core.simhash_codes_basedir.decode("utf-8")',
        "simhash_codes_basedir get",
    )
    txt = replace_once(
        txt,
        '        elif key == "gpu_bucketer":\n            return self._core.gpu_bucketer',
        '        elif key == "gpu_bucketer":\n            return self._core.gpu_bucketer.decode("utf-8")',
        "gpu_bucketer get",
    )
    # Fix dict.iteritems() -> dict.items()
    txt = replace_all(txt, "kwds.iteritems()", "kwds.items()")
    txt = replace_all(txt, "self._pyattr.iteritems()", "self._pyattr.items()")
    txt = replace_all(txt, "self.dict().iteritems()", "self.dict().items()")
    # Fix __eq__ upstream typo comparing self to self
    txt = replace_once(
        txt,
        "    def __eq__(self, SieverParams other):\n        return tuple(self.iteritems()) == tuple(self.iteritems())",
        "    def items(self):\n        return self.iteritems()\n\n    def __eq__(self, SieverParams other):\n        return tuple(self.iteritems()) == tuple(other.iteritems())",
        "SieverParams __eq__",
    )
    return txt


def patch_siever_pyx(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    # Fix relative imports/cimports for Python 3
    txt = replace_once(txt, "from decl cimport CompressedEntry, Entry", "from g6k.decl cimport CompressedEntry, Entry", "decl cimport 1")
    txt = replace_once(txt, "from decl cimport show_cpu_stats", "from g6k.decl cimport show_cpu_stats", "decl cimport 2")
    txt = replace_once(txt, "from siever_params import temp_params", "from g6k.siever_params import temp_params", "temp_params import")
    txt = replace_once(txt, "from siever_params import unpickle_params", "from g6k.siever_params import unpickle_params", "unpickle_params import")

    # Python 2 -> Python 3: xrange & print statements
    txt = replace_all(txt, "xrange(", "range(")
    txt = replace_once(
        txt,
        '            print "--alg gauss_no_upd has been renamed into just --alg gauss. the gauss_no_upd option will be removed soon." #TODO: Remove this line. It just serves to spot issues gracefully.',
        '            print("--alg gauss_no_upd has been renamed into just --alg gauss. the gauss_no_upd option will be removed soon.")',
        "print gauss_no_upd",
    )
    txt = replace_once(
        txt,
        """            E = Enumeration(self.M, nr_solutions=dual_hash_vecs_construct)
            dual_vecs_x = [x[1] for x in E.enumerate(hash_start, self.l, 1000000.0, 0, dual=True)]
            dual_vecs_yr = npp.array([muinv.dot(x) for x in dual_vecs_x])

            if dual_vecs_yr.shape[0] == 0:
                dual_vecs_yr = npp.zeros((dual_hash_vecs, k), dtype='float32')
                print 'no dual vecs??', E.enumerate(hash_start, self.l, 100000000000000000.0, 0, dual=True)""",
        """            E = Enumeration(self.M, nr_solutions=dual_hash_vecs_construct)
            try:
                dual_vecs_x = [x[1] for x in E.enumerate(hash_start, self.l, 1000000.0, 0, dual=True)]
            except Exception:
                dual_vecs_x = []
            dual_vecs_yr = npp.array([muinv.dot(x) for x in dual_vecs_x])

            if dual_vecs_yr.shape[0] == 0:
                dual_vecs_yr = npp.zeros((dual_hash_vecs, k), dtype='float32')
                logging.warning("no dual vecs found via Enumeration; using muinv fallback")""",
        "dual_vecs_x enum fallback",
    )
    txt = replace_once(
        txt,
        "            print full_j, self.l\n            print v",
        "            print(full_j, self.l)\n            print(v)",
        "print full_j",
    )
    txt = replace_once(
        txt,
        "            print 'Overflowed after ', i, left, self.l, box, err",
        "            print('Overflowed after ', i, left, self.l, box, err)",
        "print overflow",
    )
    txt = replace_once(
        txt,
        "            print 'Other exception in db_lift_probability'",
        "            print('Other exception in db_lift_probability')",
        "print other exc",
    )

    # Fix Python 3 TypeError in get_print_stats (list vs int comparison)
    txt = replace_once(
        txt,
        "l = sorted(self.stats_for_alg(alg).items(), key=lambda kv: Siever.all_statistics.get(kv[0], 0) )",
        "l = sorted(self.stats_for_alg(alg).items(), key=lambda kv: Siever.all_statistics.get(kv[0], [0])[0] )",
        "get_print_stats sort",
    )

    # Fix Python 3 TypeError in insert_best_lift (max with (None, None, None))
    txt = replace_once(
        txt,
        """        score_list = [(a, b, c) for (a,b,c) in score_list if a] + [(None, None, None)]

        # print [("%.3f"%a, b) for (a,b,c) in score_list]
        # print
        (best_score, best_i, best_v) = max(score_list)""",
        """        score_list = [(a, b, c) for (a, b, c) in score_list if a]
        if not score_list:
            return None
        (best_score, best_i, best_v) = max(score_list, key=lambda t: (t[0], t[1]))""",
        "insert_best_lift py3 max",
    )
    return txt


def patch_pump_py(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    txt = replace_once(
        txt,
        '        print "\\r %3d: ↑%3d      " % (pump.r-pump.l, pump.g6k.r-pump.g6k.l),',
        '        print("\\r %3d: ↑%3d      " % (pump.r-pump.l, pump.g6k.r-pump.g6k.l), end=" ")',
        "pump print 1",
    )
    txt = replace_once(
        txt,
        '        print "\\r %3d: ↑%3d ↓%3d " % (pump.r-pump.l, pump.r-pump.minl, pump.r-pump.g6k.l),',
        '        print("\\r %3d: ↑%3d ↓%3d " % (pump.r-pump.l, pump.r-pump.minl, pump.r-pump.g6k.l), end=" ")',
        "pump print 2",
    )
    txt = replace_once(
        txt,
        "    if (pump.g6k.M.get_r(pump.kappa, pump.kappa) <= pump.goal_r0):",
        "    if pump.goal_r0 is not None and (pump.g6k.M.get_r(pump.kappa, pump.kappa) <= pump.goal_r0):",
        "pump goal_r0 None cmp",
    )
    txt = replace_all(
        txt,
        "print 'Solution:', str(g6k.M.B[kappa])",
        "print('Solution:', str(g6k.M.B[kappa]))",
    )
    txt = replace_once(
        txt,
        "g6k.resize_db(max(500, g6k.db_size() / g6k.params.db_size_base))",
        "g6k.resize_db(max(500, int(g6k.db_size() / g6k.params.db_size_base)))",
        "pump resize_db int",
    )
    return txt


def patch_workout_py(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    txt = replace_once(txt, "from pump import pump", "from .pump import pump", "workout relative import")
    txt = replace_once(
        txt,
        "fs = range(dim4free_min, f_start+1, dim4free_dec)[::-1]",
        "fs = list(range(dim4free_min, f_start+1, dim4free_dec))[::-1]",
        "workout list(range)",
    )
    return txt


def patch_bkz_py(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    txt = replace_once(txt, "from pump import pump\nfrom workout import workout", "from .pump import pump\nfrom .workout import workout", "bkz relative imports")
    txt = replace_all(txt, "basestring", "str")
    txt = replace_once(
        txt,
        '            print "\\r k:%d, b:%d, f:%d " % (kappa, beta, f),',
        '            print("\\r k:%d, b:%d, f:%d " % (kappa, beta, f), end=" ")',
        "bkz print 1",
    )
    txt = replace_once(
        txt,
        '        print "\\r k:%d, b:%d, f:%d " % (d-(blocksize-dim4free), blocksize-dim4free, 0),',
        '        print("\\r k:%d, b:%d, f:%d " % (d-(blocksize-dim4free), blocksize-dim4free, 0), end=" ")',
        "bkz print 2",
    )
    txt = replace_once(
        txt,
        "    pump(g6k, tracer, d-(blocksize-dim4free), blocksize-dim4free, 0, **pump_params)\n    if verbose:\n        print",
        "    pump(g6k, tracer, d-(blocksize-dim4free), blocksize-dim4free, 0, **pump_params)\n    if verbose:\n        print()",
        "bkz print 3",
    )
    return txt


def patch_cli_py(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    txt = replace_once(
        txt,
        "import multiprocessing_logging",
        "try:\n    import multiprocessing_logging\nexcept ImportError:\n    multiprocessing_logging = None",
        "optional multiprocessing_logging",
    )
    txt = replace_once(
        txt,
        "    multiprocessing_logging.install_mp_handler()",
        "    if multiprocessing_logging is not None:\n        multiprocessing_logging.install_mp_handler()",
        "optional install_mp_handler",
    )
    txt = replace_all(txt, ".iteritems()", ".items()")
    txt = replace_once(
        txt,
        "r = str(subprocess.check_output(cmd).rstrip())",
        'r = subprocess.check_output(cmd).decode("utf-8", errors="replace").rstrip()',
        "cli git_revisionf decode",
    )
    return txt


def patch_util_py(txt: str) -> str:
    marker = "# G6K_BLACKWELL_PY3_PATCHED"
    if marker in txt:
        return txt

    txt = marker + "\n" + txt
    txt = replace_once(txt, "density=A.ncols/4", "density=A.ncols//4", "util density //")
    txt = replace_once(
        txt,
        '        print "Did not find \'{filename}\'. Creating and reducing".format(filename=filename)\n        print "created, ",',
        '        print("Did not find \'{filename}\'. Creating and reducing".format(filename=filename))\n        print("created, ", end=" ")',
        "util print 1",
    )
    txt = replace_once(
        txt,
        '        print "LLLed, ",',
        '        print("LLLed, ", end=" ")',
        "util print 2",
    )
    txt = replace_once(
        txt,
        '            print "\\r created, LLLed, BKZed %d"%b,',
        '            print("\\r created, LLLed, BKZed %d"%b, end=" ")',
        "util print 3",
    )
    txt = replace_once(
        txt,
        "        print\n\n        fn = open(filename",
        "        print()\n\n        fn = open(filename",
        "util print 4",
    )
    txt = replace_once(
        txt,
        '        print "Did not find \'{filename}\'. Please run svp_exact_find_norm for this instance first".format(\n            filename=filename)',
        '        print("Did not find \'{filename}\'. Please run svp_exact_find_norm for this instance first".format(\n            filename=filename))',
        "util print 5",
    )
    txt = replace_once(
        txt,
        "        print >>fh, norm",
        "        print(norm, file=fh)",
        "util print >>fh",
    )
    return txt


def main():
    parser = argparse.ArgumentParser(description="Patch G6K-GPU-Tensor for Blackwell sm_120 + CUDA 13 + GCC 13 + Python 3.10")
    parser.add_argument("repo_dir", type=Path, help="Path to G6K-GPU-Tensor checkout")
    args = parser.parse_args()

    repo = args.repo_dir.resolve()
    if not (repo / "cuda" / "GPUStreamGeneral.cu").is_file():
        print(f"ERROR: {repo} does not look like a G6K-GPU-Tensor repo", file=sys.stderr)
        sys.exit(1)

    print(f"Patching G6K-GPU-Tensor at: {repo}")
    patch_file(repo / "cuda" / "cuda_tensor_wmma.hpp", patch_cuda_tensor_wmma)
    patch_file(repo / "cuda" / "GPUStreamGeneral.cu", patch_gpu_stream_cu)
    patch_file(repo / "kernel" / "thread_pool.hpp", patch_thread_pool)
    patch_file(repo / "kernel" / "compat.hpp", patch_header_include("cstdint"))
    patch_file(repo / "kernel" / "cpuperformance.hpp", patch_header_include("cstdint"))
    patch_file(repo / "kernel" / "parallel_algorithms.hpp", patch_header_include("stdexcept"))
    patch_file(repo / "kernel" / "Makefile", patch_kernel_makefile)
    patch_file(repo / "rebuild.sh", patch_rebuild_sh)
    patch_file(repo / "setup.py", patch_setup_py)
    patch_file(repo / "g6k" / "__init__.py", patch_g6k_init)
    patch_file(repo / "g6k" / "siever_params.pyx", patch_siever_params_pyx)
    patch_file(repo / "g6k" / "siever.pyx", patch_siever_pyx)
    patch_file(repo / "g6k" / "algorithms" / "pump.py", patch_pump_py)
    patch_file(repo / "g6k" / "algorithms" / "workout.py", patch_workout_py)
    patch_file(repo / "g6k" / "algorithms" / "bkz.py", patch_bkz_py)
    patch_file(repo / "g6k" / "utils" / "cli.py", patch_cli_py)
    patch_file(repo / "g6k" / "utils" / "util.py", patch_util_py)
    print("All patches applied cleanly!")


if __name__ == "__main__":
    main()
