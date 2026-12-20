// Standalone WMMA & PTX mma.sync diagnostic for G6K-GPU-Tensor on Ada (sm_89) / Blackwell (sm_100/sm_120)
// Compile on Colab G4 (Blackwell sm_120, CUDA 13.0):
//   nvcc -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 test_wmma_layout.cu -o test_wmma_layout
// Or on L4 (Ada sm_89):
//   nvcc -O3 -std=c++17 -gencode arch=compute_89,code=sm_89 test_wmma_layout.cu -o test_wmma_layout

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

struct frag_u_a {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag;
    float4 w[1];
};

union u_afrag {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag;
    float4 w[1];
    uint32_t r[4];
};

union u_bfrag {
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> frag;
    float4 w[1];
    uint32_t r[4];
};

union u_cfrag {
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> frag;
    float4 w[1];
    uint32_t r[4];
    __half h[8];
};

__device__ inline void adjust_atob_orig(u_bfrag& b) {
    float tmp = b.w[0].y;
    b.w[0].y = b.w[0].z;
    b.w[0].z = tmp;
}

// Explicit PTX mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 (guaranteed identical on sm_80..sm_120)
__device__ inline void ptx_mma_m16n16k16_f16(u_cfrag& c, const u_afrag& a, const u_bfrag& b) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c.r[0]), "+r"(c.r[1])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
          "r"(b.r[0]), "r"(b.r[1])
    );
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c.r[2]), "+r"(c.r[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
          "r"(b.r[2]), "r"(b.r[3])
    );
#else
    wmma::mma_sync(c.frag, a.frag, b.frag, c.frag);
#endif
}

// Reorder a 16 x K row-major tile into G6K packed float4 layout using wmma::load_matrix_sync
__global__ void kernel_pack_wmma(const __half* src, float4* dst, int K) {
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x; // 0 .. K/16 - 1
    u_afrag af;
    wmma::load_matrix_sync(af.frag, src + tile * 16, K);
    dst[tile * 32 + lane] = af.w[0];
}

// Reorder a 16 x K row-major tile into canonical PTX m16n8k16 layout (zero reliance on wmma::fragment internals)
__global__ void kernel_pack_ptx(const __half* src, float4* dst, int K) {
    int lane = threadIdx.x & 31;
    int tile = blockIdx.x; // 0 .. K/16 - 1
    int g = lane / 4;      // 0..7
    int t = lane % 4;      // 0..3
    const __half* base = src + tile * 16;
    u_afrag af;
    __half2 h0 = *reinterpret_cast<const __half2*>(base + g * K + 2 * t);
    __half2 h1 = *reinterpret_cast<const __half2*>(base + (g + 8) * K + 2 * t);
    __half2 h2 = *reinterpret_cast<const __half2*>(base + g * K + 2 * t + 8);
    __half2 h3 = *reinterpret_cast<const __half2*>(base + (g + 8) * K + 2 * t + 8);
    af.r[0] = *reinterpret_cast<uint32_t*>(&h0);
    af.r[1] = *reinterpret_cast<uint32_t*>(&h1);
    af.r[2] = *reinterpret_cast<uint32_t*>(&h2);
    af.r[3] = *reinterpret_cast<uint32_t*>(&h3);
    dst[tile * 32 + lane] = af.w[0];
}

// Compute 16x16 C = A * B^T using Mode 0 (original G6K WMMA) or Mode 1 (PTX m16n8k16)
// and scatter C using G6K's hardcoded cfrag.x[k] mapping.
template<int MODE>
__global__ void kernel_test_matmul(const float4* A_pack, const float4* B_pack, float* C_out, int K) {
    int lane = threadIdx.x & 31;
    u_cfrag cf;
    if (MODE == 0) {
        wmma::fill_fragment(cf.frag, __float2half(0.0f));
    } else {
        cf.r[0] = 0; cf.r[1] = 0; cf.r[2] = 0; cf.r[3] = 0;
    }

    int tiles = K / 16;
    for (int t = 0; t < tiles; ++t) {
        u_afrag af;
        u_bfrag bf;
        af.w[0] = A_pack[t * 32 + lane];
        bf.w[0] = B_pack[t * 32 + lane];
        adjust_atob_orig(bf);
        if (MODE == 0) {
            wmma::mma_sync(cf.frag, af.frag, bf.frag, cf.frag);
        } else {
            ptx_mma_m16n16k16_f16(cf, af, bf);
        }
    }

    // Extract using G6K-GPU-Tensor's EXACT hardcoded cfrag.x[k] coordinate formula
    // (GPUStreamGeneral.cu lines 1298 & 1378):
    //   row = (lane / 4) + 8 * ((k % 4) >= 2)
    //   col = 2 * (lane % 4) + (k % 2) + 8 * (k >= 4)
    for (int k = 0; k < 8; ++k) {
        int row = (lane / 4) + 8 * ((k % 4) >= 2);
        int col = 2 * (lane % 4) + (k % 2) + 8 * (k >= 4);
        __half val = (MODE == 0) ? cf.frag.x[k] : cf.h[k];
        C_out[row * 16 + col] = __half2float(val);
    }
}

// Micro-benchmark: 1024 repeated m16n16k16 FMA ops per warp across 1024 blocks x 8 warps
template<int MODE>
__global__ void kernel_bench_mma(float* sink, int iters) {
    u_afrag af;
    u_bfrag bf;
    u_cfrag cf;
    af.r[0] = 0x3c003c00u; af.r[1] = 0x3c003c00u; af.r[2] = 0x3c003c00u; af.r[3] = 0x3c003c00u;
    bf.r[0] = 0x3c003c00u; bf.r[1] = 0x3c003c00u; bf.r[2] = 0x3c003c00u; bf.r[3] = 0x3c003c00u;
    cf.r[0] = 0; cf.r[1] = 0; cf.r[2] = 0; cf.r[3] = 0;
    for (int i = 0; i < iters; ++i) {
        if (MODE == 0) {
            wmma::mma_sync(cf.frag, af.frag, bf.frag, cf.frag);
        } else {
            ptx_mma_m16n16k16_f16(cf, af, bf);
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sink[0] = __half2float(cf.h[0]);
    }
}

int main() {
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s\n", prop.name);
    printf("Compute Capability: %d.%d (sm_%d%d)\n", prop.major, prop.minor, prop.major, prop.minor);
    printf("VRAM: %.2f GiB, SMs: %d\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.multiProcessorCount);
    printf("sizeof(afrag_t)=%zu (num_elements=%d), sizeof(bfrag_t)=%zu (num_elements=%d), sizeof(cfrag_t)=%zu (num_elements=%d)\n",
           sizeof(wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>),
           wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>::num_elements,
           sizeof(wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>),
           wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>::num_elements,
           sizeof(wmma::fragment<wmma::accumulator, 16, 16, 16, __half>),
           wmma::fragment<wmma::accumulator, 16, 16, 16, __half>::num_elements);

    const int dims[] = {64, 96, 128, 160};
    bool wmma_orig_ok = true;
    bool ptx_mma_ok = true;

    for (int K : dims) {
        std::vector<__half> hA(16 * K), hB(16 * K);
        std::vector<float> refC(16 * 16, 0.0f);
        srand(42 + K);
        for (int i = 0; i < 16 * K; ++i) {
            float va = ((rand() % 2001) - 1000) / 1000.0f;
            float vb = ((rand() % 2001) - 1000) / 1000.0f;
            hA[i] = __float2half(va);
            hB[i] = __float2half(vb);
        }
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += __half2float(hA[r * K + k]) * __half2float(hB[c * K + k]);
                }
                refC[r * 16 + c] = acc;
            }
        }

        __half *dA, *dB;
        float4 *dAp, *dBp;
        float *dC;
        CUDA_CHECK(cudaMalloc(&dA, 16 * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dB, 16 * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dAp, (K / 16) * 32 * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&dBp, (K / 16) * 32 * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&dC, 16 * 16 * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), 16 * K * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), 16 * K * sizeof(__half), cudaMemcpyHostToDevice));

        std::vector<float> hC(16 * 16);

        // Mode 0: Original G6K WMMA (pack via wmma::load_matrix_sync + _adjust_atob + wmma::mma_sync + cfrag.x[k])
        kernel_pack_wmma<<<K / 16, 32>>>(dA, dAp, K);
        kernel_pack_wmma<<<K / 16, 32>>>(dB, dBp, K);
        kernel_test_matmul<0><<<1, 32>>>(dAp, dBp, dC, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, 16 * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err_0 = 0.0f;
        for (int i = 0; i < 256; ++i) max_err_0 = fmaxf(max_err_0, fabsf(hC[i] - refC[i]));
        bool pass0 = (max_err_0 < 0.25f); // FP16 accumulation tolerance for K <= 160
        wmma_orig_ok = wmma_orig_ok && pass0;

        // Mode 1: Canonical PTX mma.sync.aligned.m16n8k16 (pack explicitly + _adjust_atob + PTX mma + cfrag.h[k])
        kernel_pack_ptx<<<K / 16, 32>>>(dA, dAp, K);
        kernel_pack_ptx<<<K / 16, 32>>>(dB, dBp, K);
        kernel_test_matmul<1><<<1, 32>>>(dAp, dBp, dC, K);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, 16 * 16 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err_1 = 0.0f;
        for (int i = 0; i < 256; ++i) max_err_1 = fmaxf(max_err_1, fabsf(hC[i] - refC[i]));
        bool pass1 = (max_err_1 < 0.25f);
        ptx_mma_ok = ptx_mma_ok && pass1;

        printf("VECDIM=%3d | WMMA_ORIG max_err=%.5f [%s] | PTX_MMA max_err=%.5f [%s]\n",
               K, max_err_0, pass0 ? "PASS" : "FAIL", max_err_1, pass1 ? "PASS" : "FAIL");

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dAp));
        CUDA_CHECK(cudaFree(dBp));
        CUDA_CHECK(cudaFree(dC));
    }

    // Quick throughput microbenchmark
    float* dSink;
    CUDA_CHECK(cudaMalloc(&dSink, sizeof(float)));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    int blocks = prop.multiProcessorCount * 8;
    int threads = 256; // 8 warps/block
    int iters = 2000;
    double ops = double(blocks) * (threads / 32) * double(iters) * (2.0 * 16.0 * 16.0 * 16.0);

    CUDA_CHECK(cudaEventRecord(ev0));
    kernel_bench_mma<0><<<blocks, threads>>>(dSink, iters);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms0 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms0, ev0, ev1));

    CUDA_CHECK(cudaEventRecord(ev0));
    kernel_bench_mma<1><<<blocks, threads>>>(dSink, iters);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms1 = 0; CUDA_CHECK(cudaEventElapsedTime(&ms1, ev0, ev1));

    printf("Throughput (FP16 m16n16k16): WMMA_ORIG=%.1f TFLOPS (%.2f ms) | PTX_MMA=%.1f TFLOPS (%.2f ms)\n",
           ops / (ms0 * 1e9), ms0, ops / (ms1 * 1e9), ms1);

    CUDA_CHECK(cudaFree(dSink));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    if (ptx_mma_ok && !wmma_orig_ok) {
        printf("WMMA_MODE=PTX_MMA\n");
        printf("RECOMMENDED_FLAG=-DG6K_USE_PTX_MMA=1\n");
        return 0;
    } else if (wmma_orig_ok && ptx_mma_ok) {
        printf("WMMA_MODE=BOTH_OK\n");
        // Prefer PTX_MMA if faster or safer on sm_120, otherwise WMMA_ORIG works out-of-the-box too
        printf("RECOMMENDED_FLAG=-DG6K_USE_PTX_MMA=1\n");
        return 0;
    } else if (wmma_orig_ok) {
        printf("WMMA_MODE=WMMA_ORIG\n");
        printf("RECOMMENDED_FLAG=\n");
        return 0;
    } else {
        printf("WMMA_MODE=FAILED\n");
        printf("RECOMMENDED_FLAG=FALLBACK_SIEVE\n");
        return 2;
    }
}
