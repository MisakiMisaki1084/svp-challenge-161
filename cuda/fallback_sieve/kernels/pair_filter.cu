// pair_filter.cu — fused reducing-pair extraction kernel (CUDA 12/13, C++17).
//
// Scans the Gram matrix G = V @ V.T (computed on Tensor Cores by torch.matmul)
// against the per-vector squared norms and compacts reducing (i, j, sign)
// tuples directly into a compact output buffer — *no* dense B x B boolean mask
// is ever materialised on device.
//
//   A pair (i, j), i > j, "reduces" with sign s in {+1, -1} when
//       ||v_i + s*v_j||^2  =  norms[i] + norms[j] + 2*s*G[i][j]
//       <  min(norms[i], norms[j]) - eps
//   (the sum is strictly shorter than both members, so it can replace the
//   longer DB entry).
//
// Compaction uses __ballot_sync (warp ballot) for the intra-warp prefix count
// and a single atomicAdd per active warp for cross-warp slot reservation — the
// "warp ballot + atomic block counter" pattern.  Targets sm_75 .. sm_120 with no
// legacy WMMA; only standard CUDA intrinsics are used.
//
// Tuple encoding (64-bit):  (i << 32) | (j << 1) | signbit,
// where signbit == 1 means +1 and 0 means -1.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

#define WARP 32u

__device__ __forceinline__ void rank_to_ij(long long r, int* i, int* j) {
    // rank r in [0, n(n-1)/2) -> (i, j) with i > j.
    int ii = (int)((1.0 + sqrt((double)(8.0 * (double)r + 1.0))) * 0.5);
    *i = ii;
    *j = (int)(r - (long long)ii * (ii - 1) / 2);
}

__global__ void pair_filter_kernel(
    const float* __restrict__ G,       // (n, n) row-major, symmetric
    const float* __restrict__ norms,   // (n,) squared norms
    int n,
    float eps,
    unsigned long long* __restrict__ out,  // compact tuples
    int* __restrict__ out_count,           // global slot counter
    int max_out)
{
    const long long total = (long long)n * (long long)(n - 1) / 2;
    const long long gtid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gtid >= total) return;

    int i, j;
    rank_to_ij(gtid, &i, &j);

    const float g = G[(long long)i * n + j];
    const float ni = norms[i];
    const float nj = norms[j];
    const float bound = fminf(ni, nj) - eps;
    const float vp = ni + nj + 2.0f * g;   // sign +1
    const float vm = ni + nj - 2.0f * g;   // sign -1

    const bool fp = (vp < bound);
    const bool fm = (vm < bound);

    const unsigned long long tup = ((unsigned long long)i << 32) |
                                   ((unsigned long long)j << 1);

    const int lane = threadIdx.x & (WARP - 1);
    const unsigned lane_bit = 1u << lane;

    // sign +1
    {
        const unsigned mask = __ballot_sync(0xffffffffu, fp ? 1u : 0u);
        if (fp) {
            const int off = __popc(mask & (lane_bit - 1));
            const int leader = __ffs(mask) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(out_count, (int)__popc(mask));
            base = __shfl_sync(0xffffffffu, base, leader);
            const int slot = base + off;
            if (slot < max_out) out[slot] = tup | 1ull;
        }
    }
    // sign -1
    {
        const unsigned mask = __ballot_sync(0xffffffffu, fm ? 1u : 0u);
        if (fm) {
            const int off = __popc(mask & (lane_bit - 1));
            const int leader = __ffs(mask) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(out_count, (int)__popc(mask));
            base = __shfl_sync(0xffffffffu, base, leader);
            const int slot = base + off;
            if (slot < max_out) out[slot] = tup;
        }
    }
}

// Torch binding:  pair_filter(G, norms, eps, max_out, counter) -> out (int64).
// G: (n,n) float32 CUDA, norms: (n,) float32 CUDA, counter: (1,) int32 CUDA.
at::Tensor pair_filter(at::Tensor G, at::Tensor norms, double eps, int64_t max_out,
                       at::Tensor counter) {
    TORCH_CHECK(G.is_cuda() && norms.is_cuda() && counter.is_cuda(),
                "pair_filter: tensors must be CUDA");
    TORCH_CHECK(G.scalar_type() == at::kFloat, "pair_filter: G must be float32");
    TORCH_CHECK(norms.scalar_type() == at::kFloat, "pair_filter: norms must be float32");
    TORCH_CHECK(G.dim() == 2 && G.size(0) == G.size(1), "pair_filter: G must be square");
    const int n = (int)G.size(0);

    auto out = torch::empty({max_out}, G.options().dtype(at::kLong));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaMemsetAsync(counter.data_ptr<int>(), 0, sizeof(int), stream);

    const long long total = (long long)n * (long long)(n - 1) / 2;
    const int block = 256;
    const int grid = (int)((total + block - 1) / block);
    if (grid > 0) {
        pair_filter_kernel<<<grid, block, 0, stream>>>(
            G.data_ptr<float>(), norms.data_ptr<float>(), n, (float)eps,
            reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()),
            counter.data_ptr<int>(), (int)max_out);
    }
    return out;
}
