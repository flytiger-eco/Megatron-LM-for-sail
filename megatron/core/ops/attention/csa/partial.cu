// DSv4.1 sparse indexer loss backward. One hit per (query, physical key).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
namespace m = nvcuda::wmma;
using B = __nv_bfloat16;
using ARow = m::fragment<m::matrix_a, 16, 16, 16, B, m::row_major>;
using ACol = m::fragment<m::matrix_a, 16, 16, 16, B, m::col_major>;
using BRow = m::fragment<m::matrix_b, 16, 16, 16, B, m::row_major>;
using BCol = m::fragment<m::matrix_b, 16, 16, 16, B, m::col_major>;
using C = m::fragment<m::accumulator, 16, 16, 16, float>;
constexpr int H = 32, D = 128, L = 512, LD = 136;
using Slot = uint16_t;

// A block owns a query and finishes dQ and dW across all 512 slots.
// Input IDs are batch-relative, with -1 padding. visible[row] is a count.
// Unique valid Top-K positions let each edge write an exclusive reverse slot.
__global__ void partial_kernel(const B* __restrict__ q, const B* __restrict__ k,
                               const B* __restrict__ w, const int* __restrict__ ids,
                               const int* __restrict__ starts, const int* __restrict__ vis,
                               const float* __restrict__ ds, float* __restrict__ dq,
                               float* __restrict__ dw, float* __restrict__ tmp,
                               Slot* __restrict__ slots, int t, int n) {
  constexpr int J = 32, P = 40, NS = 128, Terms = 3;
  __shared__ __align__(32) B qs[H * LD], ks[J * LD], dp[Terms * H * P];
  __shared__ __align__(32) float scores[H * P];
  __shared__ float grad[J];
  __shared__ int key[J];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid / 32, h = tid / 4, u = tid % 4;
  const int off = starts[r], length = vis[r];
  const float weight = __bfloat162float(w[r * H + h]) * (1.0f / 64);
#pragma unroll
  for (int j = tid; j < H * D / 8; j += NS)
    *reinterpret_cast<int4*>(qs + (j / 16) * LD + (j % 16) * 8) =
        reinterpret_cast<const int4*>(q + r * H * D)[j];

  C qc[2][2];
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 2; b++) m::fill_fragment(qc[a][b], 0.0f);
  float wsum = 0;
#pragma unroll 1
  for (int i = 0; i < L; i += J) {
    if (tid < J) {
      int slot = i + tid, j = ids[r * L + slot];
      int dst = (j >= 0 && j < length && j + off < n) ? j + off : -1;
      key[tid] = dst;
      grad[tid] = (dst >= 0) ? ds[r * L + slot] : 0.f;
      // Zero is reserved for a missing edge.
      if (dst >= 0) slots[dst * t + r] = Slot(slot + 1);
    }
    __syncthreads();
#pragma unroll
    for (int j = tid; j < J * D / 8; j += NS) {
      int p = key[j / 16];
      int4 v = make_int4(0, 0, 0, 0);
      if (p >= 0) v = reinterpret_cast<const int4*>(k + p * D)[j % 16];
      *reinterpret_cast<int4*>(ks + (j / 16) * LD + (j % 16) * 8) = v;
    }
    __syncthreads();
    // Recompute the ReLU mask from Q K^T with FP32 accumulation.
    C prod;
    m::fill_fragment(prod, 0.f);
#pragma unroll
    for (int d = 0; d < D; d += 16) {
      ARow a;
      BCol b;
      m::load_matrix_sync(a, qs + (warp / 2) * 16 * LD + d, LD);
      m::load_matrix_sync(b, ks + (warp % 2) * 16 * LD + d, LD);
      m::mma_sync(prod, a, b, prod);
    }
    m::store_matrix_sync(scores + (warp / 2) * 16 * P + (warp % 2) * 16, prod, P, m::mem_row_major);
    __syncthreads();
#pragma unroll
    for (int j = u; j < J; j += 4) {
      float dot = scores[h * P + j], g = grad[j];
      wsum += fmaxf(dot, 0.f) * g;
      // Split dP into three BF16 residuals. Consume the smallest terms first.
      float dd = dot > 0 ? weight * g : 0.f;
#pragma unroll
      for (int s = 0; s < Terms; s++) {
        B b = __float2bfloat16_rn(dd);
        dp[(s * H + h) * P + j] = b;
        dd -= __bfloat162float(b);
      }
    }
    __syncthreads();
// dQ = dP K. Each warp owns 32 consecutive D columns.
#pragma unroll
    for (int a = 0; a < 2; a++) {
      // Keep each 32-key subtotal local. Feeding a large running dQ back to
      // every MMA would round off most of the low residuals.
      C kc[2], local_q[2];
      m::fill_fragment(kc[0], 0.f);
      m::fill_fragment(kc[1], 0.f);
      m::fill_fragment(local_q[0], 0.f);
      m::fill_fragment(local_q[1], 0.f);
#pragma unroll
      for (int s = Terms - 1; s >= 0; s--) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          ARow pq;
          ACol pk;
          const B* pp = dp + s * H * P;
          m::load_matrix_sync(pq, pp + a * 16 * P + j * 16, P);
          m::load_matrix_sync(pk, pp + j * 16 * P + a * 16, P);
#pragma unroll
          for (int b = 0; b < 2; b++) {
            BRow bv, bq;
            int col = warp * 32 + b * 16;
            m::load_matrix_sync(bv, ks + j * 16 * LD + col, LD);
            m::load_matrix_sync(bq, qs + j * 16 * LD + col, LD);
            m::mma_sync(local_q[b], pq, bv, local_q[b]);
            m::mma_sync(kc[b], pk, bq, kc[b]);
          }
        }
      }
#pragma unroll
      for (int b = 0; b < 2; b++) {
#pragma unroll
        for (int e = 0; e < C::num_elements; e++) qc[a][b].x[e] += local_q[b].x[e];
        // Store dP^T Q by (query, slot) so no other block writes this partial.
        m::store_matrix_sync(tmp + (r * L + i + a * 16) * D + warp * 32 + b * 16, kc[b], D,
                             m::mem_row_major);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 2; a++)
#pragma unroll
    for (int b = 0; b < 2; b++)
      m::store_matrix_sync(dq + (r * H + a * 16) * D + warp * 32 + b * 16, qc[a][b], D,
                           m::mem_row_major);
  wsum += __shfl_xor_sync(0xffffffffu, wsum, 2);
  wsum += __shfl_xor_sync(0xffffffffu, wsum, 1);
  if (u == 0) dw[r * H + h] = wsum * (1.0f / 64);
}

__device__ __forceinline__ void ax(float4& a, float4 b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}
// A warp coalesces 128 floats from each edge. A block owns one K gradient.
template <int Warps>
__global__ void reduce_kernel(const float4* __restrict__ tmp, const Slot* __restrict__ map,
                              float4* __restrict__ dk, int t) {
  int k = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x % 32;
  __shared__ float4 sm[Warps][32];
  float4 sum = make_float4(0, 0, 0, 0);
  for (int row = w * 32; row < t; row += Warps * 32) {
    int slot = row + lane < t ? map[k * t + row + lane] : 0;
    unsigned live = __ballot_sync(0xffffffffu, slot != 0);
    while (live) {
      int idx = __ffs(live) - 1;
      int j = __shfl_sync(0xffffffffu, slot, idx) - 1;
      ax(sum, tmp[((row + idx) * L + j) * 32 + lane]);
      live &= live - 1;
    }
  }
  sm[w][lane] = sum;
  __syncthreads();
  if (w == 0) {
#pragma unroll
    for (int j = 1; j < Warps; j++) ax(sum, sm[j][lane]);
    dk[k * 32 + lane] = sum;
  }
}

extern "C" int dsv41_score_backward(int t, int n, const B* q, const B* k, const B* w,
                                    const int* ids, const int* starts, const int* vis,
                                    const float* ds, float* dq, float* dk, float* dw, float* tmp,
                                    Slot* slots, cudaStream_t stream) {
  if (t < 1 || n < 1 || t > 8192 || n > 8192) return -1;
  auto err = cudaMemsetAsync(slots, 0, size_t(n) * t * sizeof(Slot), stream);
  if (err != cudaSuccess) return int(err);
  partial_kernel<<<t, 128, 0, stream>>>(q, k, w, ids, starts, vis, ds, dq, dw, tmp, slots, t, n);
  err = cudaGetLastError();
  if (err != cudaSuccess) return int(err);
  reduce_kernel<8><<<n, 256, 0, stream>>>(reinterpret_cast<const float4*>(tmp), slots,
                                          reinterpret_cast<float4*>(dk), t);
  return int(cudaGetLastError());
}
