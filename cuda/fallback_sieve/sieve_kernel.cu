// Standalone Blackwell sm_120 CUDA Tensor-Core Pair-Filter & Batch Babai Lift Library
// Zero external dependencies beyond CUDA Runtime + cuBLAS.
// Callable from BOTH Python 3.10 (/content/svp_work/envs/svp with fpylll/g6k)
// and Python 3.13 via ctypes!
//
// Build on Colab G4 (sm_120, CUDA 13.0):
//   nvcc -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 \
//        --shared -Xcompiler -fPIC sieve_kernel.cu -lcublas -o libsieve_tc.so

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define CHECK_CUDA_RET(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "[libsieve_tc] CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return -int(err); \
    } \
} while (0)

#define CHECK_CUBLAS_RET(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[libsieve_tc] cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, int(st)); \
        return -1000 - int(st); \
    } \
} while (0)

// Scan upper triangle of Gram matrix G (M x M, float32) computed via cuBLAS FP16 Tensor Cores,
// emitting all pairs (i < j) where len[i] + len[j] - 2*|G[i,j]| < lenbound.
__global__ void kernel_scan_gram_pairs(
    const float* __restrict__ G,
    const float* __restrict__ lens,
    int M,
    float lenbound,
    int32_t* __restrict__ out_i,
    int32_t* __restrict__ out_j,
    int8_t* __restrict__ out_sign,
    uint32_t* __restrict__ out_count,
    uint32_t max_pairs)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= M || row >= col) return;

    float g = G[size_t(row) * size_t(M) + size_t(col)];
    float lsum = lens[row] + lens[col];
    float abs_g = fabsf(g);
    float d2 = lsum - 2.0f * abs_g;
    if (d2 < lenbound && d2 > 1e-4f) {
        uint32_t idx = atomicAdd(out_count, 1u);
        if (idx < max_pairs) {
            out_i[idx] = row;
            out_j[idx] = col;
            // If g > 0, x_i - x_j is shorter (sign = -1); if g < 0, x_i + x_j is shorter (sign = +1)
            out_sign[idx] = (g >= 0.0f) ? int8_t(-1) : int8_t(1);
        }
    }
}

// Batched GPU Babai nearest-plane lifter (float64 precision per vector, one thread per vector).
// Given K projected integer vectors X_proj (K x n, int16) on window [l, r),
// lifts each vector over prefix [0, l) using mu (r x r, row-major float64) and rr (r, float64),
// writing out_len_sq[k] and out_x_prefix[k * l + j] (int32).
__global__ void kernel_babai_lift_f64(
    const int16_t* __restrict__ X_proj,
    const double* __restrict__ mu,
    const double* __restrict__ rr,
    int K,
    int l,
    int r,
    int32_t* __restrict__ out_x_prefix,
    double* __restrict__ out_len_sq)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;

    const int n = r - l;
    const int16_t* x_p = X_proj + size_t(k) * size_t(n);
    int32_t* x_pre = out_x_prefix + size_t(k) * size_t(l);

    // Local buffer for prefix targets (supports l <= 128)
    double t[128];
    for (int j = 0; j < l; ++j) {
        double acc = 0.0;
        for (int m = 0; m < n; ++m) {
            int16_t xm = x_p[m];
            if (xm != 0) {
                acc += double(xm) * mu[size_t(l + m) * size_t(r) + size_t(j)];
            }
        }
        t[j] = acc;
    }

    // Babai nearest-plane from l-1 down to 0
    double norm_sq = 0.0;
    for (int j = l - 1; j >= 0; --j) {
        double cj = -rint(t[j]);
        x_pre[j] = int32_t(cj);
        double rem = t[j] + cj;
        norm_sq += rem * rem * rr[j];
        if (cj != 0.0) {
            const double* mu_row = mu + size_t(j) * size_t(r);
            for (int i = 0; i < j; ++i) {
                t[i] += cj * mu_row[i];
            }
        }
    }

    // Add projected block contribution [l, r)
    for (int j = l; j < r; ++j) {
        double acc = double(x_p[j - l]);
        for (int m = j - l + 1; m < n; ++m) {
            int16_t xm = x_p[m];
            if (xm != 0) {
                acc += double(xm) * mu[size_t(l + m) * size_t(r) + size_t(j)];
            }
        }
        norm_sq += acc * acc * rr[j];
    }

    out_len_sq[k] = norm_sq;
}

extern "C" {

// Compute all reducing pairs inside a single bucket of M vectors (dim D, fp16 row-major)
// using cuBLAS FP16 Tensor Cores + fused threshold scan.
// Returns number of pairs written (<= max_pairs), or negative on CUDA/cuBLAS error.
int tc_bucket_pairs_f16(
    const uint16_t* h_Y_f16,   // M x D row-major IEEE fp16
    const float* h_lens,       // M float32 squared lengths
    int M,
    int D,
    float lenbound,
    int32_t* h_out_i,
    int32_t* h_out_j,
    int8_t* h_out_sign,
    uint32_t max_pairs)
{
    if (M <= 1 || D <= 0) return 0;

    static cublasHandle_t handle = nullptr;
    if (!handle) {
        CHECK_CUBLAS_RET(cublasCreate(&handle));
        CHECK_CUBLAS_RET(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));
    }

    __half* d_Y = nullptr;
    float* d_G = nullptr;
    float* d_lens = nullptr;
    int32_t* d_i = nullptr;
    int32_t* d_j = nullptr;
    int8_t* d_s = nullptr;
    uint32_t* d_cnt = nullptr;

    CHECK_CUDA_RET(cudaMalloc(&d_Y, size_t(M) * size_t(D) * sizeof(__half)));
    CHECK_CUDA_RET(cudaMalloc(&d_G, size_t(M) * size_t(M) * sizeof(float)));
    CHECK_CUDA_RET(cudaMalloc(&d_lens, size_t(M) * sizeof(float)));
    CHECK_CUDA_RET(cudaMalloc(&d_i, size_t(max_pairs) * sizeof(int32_t)));
    CHECK_CUDA_RET(cudaMalloc(&d_j, size_t(max_pairs) * sizeof(int32_t)));
    CHECK_CUDA_RET(cudaMalloc(&d_s, size_t(max_pairs) * sizeof(int8_t)));
    CHECK_CUDA_RET(cudaMalloc(&d_cnt, sizeof(uint32_t)));

    CHECK_CUDA_RET(cudaMemcpy(d_Y, h_Y_f16, size_t(M) * size_t(D) * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_RET(cudaMemcpy(d_lens, h_lens, size_t(M) * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_RET(cudaMemset(d_cnt, 0, sizeof(uint32_t)));

    // Row-major Y (M x D) => Col-major Y^T (D x M).
    // Want row-major G = Y * Y^T (M x M), which is symmetric (col-major G = Y * Y^T).
    // In cuBLAS (col-major): op(A)=T on Y^T(D x M) gives Y(M x D); op(B)=N on Y^T(D x M) gives Y^T(D x M).
    float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS_RET(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        M, M, D,
        &alpha,
        d_Y, CUDA_R_16F, D,
        d_Y, CUDA_R_16F, D,
        &beta,
        d_G, CUDA_R_32F, M,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    dim3 block(16, 16);
    dim3 grid((M + 15) / 16, (M + 15) / 16);
    kernel_scan_gram_pairs<<<grid, block>>>(d_G, d_lens, M, lenbound, d_i, d_j, d_s, d_cnt, max_pairs);
    CHECK_CUDA_RET(cudaGetLastError());
    CHECK_CUDA_RET(cudaDeviceSynchronize());

    uint32_t count = 0;
    CHECK_CUDA_RET(cudaMemcpy(&count, d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    uint32_t to_copy = (count < max_pairs) ? count : max_pairs;
    if (to_copy > 0) {
        CHECK_CUDA_RET(cudaMemcpy(h_out_i, d_i, size_t(to_copy) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA_RET(cudaMemcpy(h_out_j, d_j, size_t(to_copy) * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA_RET(cudaMemcpy(h_out_sign, d_s, size_t(to_copy) * sizeof(int8_t), cudaMemcpyDeviceToHost));
    }

    cudaFree(d_Y); cudaFree(d_G); cudaFree(d_lens);
    cudaFree(d_i); cudaFree(d_j); cudaFree(d_s); cudaFree(d_cnt);
    return int(to_copy);
}

// Batched GPU Babai lift callable from Python 3.10 (fpylll/g6k) or Python 3.13!
int gpu_babai_lift_f64(
    const int16_t* h_X_proj,   // K x (r-l) row-major int16
    const double* h_mu,        // r x r row-major float64
    const double* h_rr,        // r float64
    int K,
    int l,
    int r,
    int32_t* h_out_x_prefix,   // K x l row-major int32
    double* h_out_len_sq)      // K float64
{
    if (K <= 0 || l < 0 || l >= r || l > 128) return -1;
    const int n = r - l;

    int16_t* d_X = nullptr;
    double* d_mu = nullptr;
    double* d_rr = nullptr;
    int32_t* d_pre = nullptr;
    double* d_len = nullptr;

    CHECK_CUDA_RET(cudaMalloc(&d_X, size_t(K) * size_t(n) * sizeof(int16_t)));
    CHECK_CUDA_RET(cudaMalloc(&d_mu, size_t(r) * size_t(r) * sizeof(double)));
    CHECK_CUDA_RET(cudaMalloc(&d_rr, size_t(r) * sizeof(double)));
    CHECK_CUDA_RET(cudaMalloc(&d_pre, size_t(K) * size_t(l > 0 ? l : 1) * sizeof(int32_t)));
    CHECK_CUDA_RET(cudaMalloc(&d_len, size_t(K) * sizeof(double)));

    CHECK_CUDA_RET(cudaMemcpy(d_X, h_X_proj, size_t(K) * size_t(n) * sizeof(int16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_RET(cudaMemcpy(d_mu, h_mu, size_t(r) * size_t(r) * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_RET(cudaMemcpy(d_rr, h_rr, size_t(r) * sizeof(double), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (K + threads - 1) / threads;
    kernel_babai_lift_f64<<<blocks, threads>>>(d_X, d_mu, d_rr, K, l, r, d_pre, d_len);
    CHECK_CUDA_RET(cudaGetLastError());
    CHECK_CUDA_RET(cudaDeviceSynchronize());

    if (l > 0) {
        CHECK_CUDA_RET(cudaMemcpy(h_out_x_prefix, d_pre, size_t(K) * size_t(l) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    CHECK_CUDA_RET(cudaMemcpy(h_out_len_sq, d_len, size_t(K) * sizeof(double), cudaMemcpyDeviceToHost));

    cudaFree(d_X); cudaFree(d_mu); cudaFree(d_rr); cudaFree(d_pre); cudaFree(d_len);
    return 0;
}

} // extern "C"
