// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// Shared KDA/GDN Pre-GDR Causal Conv1d (W=4) + SiLU + QK L2Norm (D=32/64/128) backward.
//
// Eliminates the intermediate d_silu_conv buffer (604 MB/layer at Kimi-K3 shape)
// and silu_qk_save forward/backward traffic (403 MB/layer) by recomputing
// conv1d + SiLU in registers during a single forward time pass per tile.
//
// Micro-architecture (tuned for ZW-V900P sm_90):
//   - A warp owns 128 channels: one, two or four independent heads.
//   - 64 threads per CTA; no shared memory or block barriers.
//   - QK L2Norm reductions use warp butterfly shuffles (__shfl_xor_sync), with
//     paired 6-shuffle reduction for D=128 across both KDA and GDN.
//   - Pure-RF 4-way unrolled register rotation with wrap-around software prefetch
//     (PF3 for repeat=1, raw burst PF2 for repeat=2/4, raw burst PF1 for repeat=8
//     so grouped head loads issue back-to-back without serialized vldcnt(0) stalls).
//   - Separate specialized QK and V kernels executed concurrently via side stream,
//     supporting independent QK/V time tiling (nt_qk, nt_v) for asymmetric GDN.
//   - Wave-aligned time tiling with deterministic 2-stage FP32 d_weight reduction
//     (direct write when B == 1 && nt == 1).

#if defined(__has_include)
#if __has_include(<hggc_runtime.h>)
#include <hggc_runtime.h>
#elif __has_include(<hgrt/hggc_extend_device_functions.h>)
#include <hgrt/hggc_extend_device_functions.h>
#endif
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

namespace {

constexpr int kKernelWidth = 4;
constexpr int kThreadsPerCta = 64;

__device__ __forceinline__ float hw_sigmoidf(float x) {
#if defined(__HGGC__) || defined(__HGGCC__) || defined(__PPU__) || defined(USE_HGGC)
    return __ppu_sgmdf(x);
#else
    return __fdividef(1.f, 1.f + __expf(-x));
#endif
}

__device__ __forceinline__ float2 bf2_to_f2(unsigned int raw) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
}

__device__ __forceinline__ unsigned int f2_to_bf2(float a, float b) {
    __nv_bfloat162 p = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const unsigned int*>(&p);
}

__device__ __forceinline__ float4 u2_to_f4(uint2 r) {
    float2 a = bf2_to_f2(r.x);
    float2 b = bf2_to_f2(r.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint2 f4_to_u2(float4 v) {
    return make_uint2(f2_to_bf2(v.x, v.y), f2_to_bf2(v.z, v.w));
}

__device__ __forceinline__ float4 bf16_rt4(float4 v) {
    return u2_to_f4(f4_to_u2(v));
}

__device__ __forceinline__ float4 f4_fma(float4 a, float4 b, float4 c) {
    return make_float4(
        fmaf(a.x, b.x, c.x),
        fmaf(a.y, b.y, c.y),
        fmaf(a.z, b.z, c.z),
        fmaf(a.w, b.w, c.w));
}

__device__ __forceinline__ float4 f4_mul(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ void load_w4(
    const __nv_bfloat16* __restrict__ w_ptr, int64_t c,
    float& w0, float& w1, float& w2, float& w3) {
    uint2 raw = *reinterpret_cast<const uint2*>(w_ptr + c * kKernelWidth);
    float2 f0 = bf2_to_f2(raw.x);
    float2 f1 = bf2_to_f2(raw.y);
    w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
}

__device__ __forceinline__ void load_w4(
    const float* __restrict__ w_ptr, int64_t c,
    float& w0, float& w1, float& w2, float& w3) {
    float4 f = *reinterpret_cast<const float4*>(w_ptr + c * kKernelWidth);
    w0 = f.x; w1 = f.y; w2 = f.z; w3 = f.w;
}

__device__ __forceinline__ void store_w4(
    __nv_bfloat16* __restrict__ w_ptr, int64_t c,
    float w0, float w1, float w2, float w3) {
    *reinterpret_cast<uint2*>(w_ptr + c * kKernelWidth) =
        make_uint2(f2_to_bf2(w0, w1), f2_to_bf2(w2, w3));
}

__device__ __forceinline__ void store_w4(
    float* __restrict__ w_ptr, int64_t c,
    float w0, float w1, float w2, float w3) {
    *reinterpret_cast<float4*>(w_ptr + c * kKernelWidth) = make_float4(w0, w1, w2, w3);
}

template <int R>
struct GroupedHeads {
    static constexpr int repeat = R;
    int count;
    int channels;
};

// Raw packed BF16x4 gradient bundle for burst prefetching across repeated GDN heads.
// Separating raw issue from FP32 unpack/accumulate eliminates serialized s.wait vldcnt(0) stalls.
template <int R>
struct RawGrad {
    uint2 v[R];
};

template <bool IS_QK, typename WType, int kHeadDim, typename Layout, bool Pair = false>
__global__ void fused_conv_silu_l2_ppu_bwd_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const WType* __restrict__ weight,
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ dk,
    const __nv_bfloat16* __restrict__ dv,
    __nv_bfloat16* __restrict__ d_qkv,
    float* __restrict__ partial_dw,
    WType* __restrict__ dw_direct,
    int B,
    int T,
    Layout layout,
    int tile_t,
    int nt,
    int64_t dw_c_pitch,
    int64_t dw_c_offset,
    int64_t s_qkv_t,
    int64_t s_qkv_b,
    int64_t s_dq_b,
    int64_t s_dq_t,
    int64_t s_dq_h,
    int64_t s_dk_b,
    int64_t s_dk_t,
    int64_t s_dk_h,
    int64_t s_dv_b,
    int64_t s_dv_t,
    int64_t s_dv_h,
    int64_t s_dqkv_t,
    int64_t s_dqkv_b,
    float eps) {
    constexpr int repeat = [] {
        if constexpr (std::is_same_v<Layout, int>) return 1;
        else return Layout::repeat;
    }();
    int H, channels;
    if constexpr (std::is_same_v<Layout, int>) {
        H = layout;
        channels = 3 * H * kHeadDim;
    } else {
        H = layout.count;
        channels = layout.channels;
    }
    const int b = IS_QK ? blockIdx.z / 2 : blockIdx.z;
    constexpr int lanes = kHeadDim / 4;
    constexpr int kHeadsPerCta = kThreadsPerCta / lanes;
    const int local_head = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int d_off = lane * 4;

    const int group = IS_QK ? (blockIdx.z & 1) : 2;
    const int h = blockIdx.x * kHeadsPerCta + local_head;
    if (h >= H) return;
    const int head_global = group * H + h;
    const unsigned mask = lanes == 32 ? 0xffffffffu : __activemask();
    int64_t c_base;
    if constexpr (std::is_same_v<Layout, int> || IS_QK) {
        c_base = int64_t(head_global) * kHeadDim + d_off;
    } else {
        c_base = int64_t(channels) - int64_t(H - h) * kHeadDim + d_off;
    }
    const int t_tile = blockIdx.y;
    const int t_start = t_tile * tile_t;
    if (t_start >= T) return;
    const int t_end = (t_start + tile_t < T) ? (t_start + tile_t) : T;
    const int t_stop = (t_end + 3 < T) ? (t_end + 3) : T;

    float wt0[4], wt1[4], wt2[4], wt3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        load_w4(weight, c_base + i, wt0[i], wt1[i], wt2[i], wt3[i]);
    }
    const float4 rw0 = make_float4(wt0[0], wt0[1], wt0[2], wt0[3]);
    const float4 rw1 = make_float4(wt1[0], wt1[1], wt1[2], wt1[3]);
    const float4 rw2 = make_float4(wt2[0], wt2[1], wt2[2], wt2[3]);
    const float4 rw3 = make_float4(wt3[0], wt3[1], wt3[2], wt3[3]);

    const __nv_bfloat16* qb = qkv + int64_t(b) * s_qkv_b + c_base + int64_t(t_start) * s_qkv_t;
    __nv_bfloat16* dqb = d_qkv + int64_t(b) * s_dqkv_b + c_base + int64_t(t_start) * s_dqkv_t;
    const __nv_bfloat16* gb;
    int64_t s_g_t;
    int64_t s_g_h = 0;
    if constexpr (IS_QK) {
        if (group == 0) {
            gb = dq + int64_t(b) * s_dq_b + int64_t(t_start) * s_dq_t + int64_t(h) * repeat * s_dq_h + d_off;
            s_g_t = s_dq_t;
            s_g_h = s_dq_h;
        } else {
            gb = dk + int64_t(b) * s_dk_b + int64_t(t_start) * s_dk_t + int64_t(h) * repeat * s_dk_h + d_off;
            s_g_t = s_dk_t;
            s_g_h = s_dk_h;
        }
    } else {
        gb = dv + int64_t(b) * s_dv_b + int64_t(t_start) * s_dv_t + int64_t(h) * s_dv_h + d_off;
        s_g_t = s_dv_t;
        s_g_h = s_dv_h;
    }

    auto ld_u2 = [](const __nv_bfloat16* p) -> uint2 {
        return *reinterpret_cast<const uint2*>(p);
    };
    // Issue raw BF16x4 loads in a single burst; unpack and sum only inside step().
    auto load_grad = [&](const __nv_bfloat16* p) {
        if constexpr (repeat == 1) {
            return ld_u2(p);
        } else {
            RawGrad<repeat> raw;
            #pragma unroll
            for (int i = 0; i < repeat; ++i) {
                raw.v[i] = ld_u2(p + int64_t(i) * s_g_h);
            }
            return raw;
        }
    };
    auto unpack_grad = [](const auto& grad) -> float4 {
        if constexpr (repeat == 1) {
            return u2_to_f4(grad);
        } else {
            float4 sum = u2_to_f4(grad.v[0]);
            #pragma unroll
            for (int i = 1; i < repeat; ++i) {
                float4 v = u2_to_f4(grad.v[i]);
                sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            return sum;
        }
    };
    auto st_u2 = [](__nv_bfloat16* p, float4 v) {
        *reinterpret_cast<uint2*>(p) = f4_to_u2(v);
    };

    float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r3 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t_start >= 3) {
        r0 = u2_to_f4(ld_u2(qb - 3 * s_qkv_t));
        r1 = u2_to_f4(ld_u2(qb - 2 * s_qkv_t));
        r2 = u2_to_f4(ld_u2(qb - 1 * s_qkv_t));
    } else if (t_start >= 2) {
        r1 = u2_to_f4(ld_u2(qb - 2 * s_qkv_t));
        r2 = u2_to_f4(ld_u2(qb - 1 * s_qkv_t));
    } else if (t_start >= 1) {
        r2 = u2_to_f4(ld_u2(qb - 1 * s_qkv_t));
    }

    float4 dxm3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dxm2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dxm1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dw2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 dw3 = make_float4(0.f, 0.f, 0.f, 0.f);

    auto step = [&](uint2 x0_p, const auto& g0_p,
                    const float4& x3, const float4& x2, const float4& x1, float4& x0_out,
                    __nv_bfloat16* store_ptr, auto do_dw_tag, auto do_st_tag) {
        constexpr bool DO_DW = decltype(do_dw_tag)::value;
        constexpr bool DO_ST = decltype(do_st_tag)::value;
        float4 x0 = u2_to_f4(x0_p);
        x0_out = x0;
        float4 u = f4_fma(rw0, x3, f4_fma(rw1, x2, f4_fma(rw2, x1, f4_mul(rw3, x0))));
        float4 du;
        if constexpr (IS_QK) {
            float sig0 = hw_sigmoidf(u.x);
            float sig1 = hw_sigmoidf(u.y);
            float sig2 = hw_sigmoidf(u.z);
            float sig3 = hw_sigmoidf(u.w);
            float4 sg = make_float4(
                fmaf(u.x * sig0, 1.f - sig0, sig0),
                fmaf(u.y * sig1, 1.f - sig1, sig1),
                fmaf(u.z * sig2, 1.f - sig2, sig2),
                fmaf(u.w * sig3, 1.f - sig3, sig3));
            // Recreate forward's two BF16 round-trips (conv -> BF16 -> SiLU -> BF16)
            // for the L2Norm Jacobian while keeping the SiLU derivative unrounded.
            float4 ub = bf16_rt4(u);
            float4 s = bf16_rt4(make_float4(
                ub.x * hw_sigmoidf(ub.x),
                ub.y * hw_sigmoidf(ub.y),
                ub.z * hw_sigmoidf(ub.z),
                ub.w * hw_sigmoidf(ub.w)));
            float4 g0 = unpack_grad(g0_p);
            float lns = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, s.w * s.w)));
            float ldot = fmaf(g0.x, s.x, fmaf(g0.y, s.y, fmaf(g0.z, s.z, g0.w * s.w)));
            if constexpr (Pair) {
                static_assert(lanes == 32);
                const bool upper = lane >= 16;
                const float send = upper ? lns : ldot;
                float sum = (upper ? ldot : lns) + __shfl_xor_sync(mask, send, 16);
                #pragma unroll
                for (int d = 8; d >= 1; d >>= 1) {
                    sum += __shfl_xor_sync(mask, sum, d);
                }
                const float other = __shfl_xor_sync(mask, sum, 16);
                lns = upper ? other : sum;
                ldot = upper ? sum : other;
            } else {
                #pragma unroll
                for (int d = lanes / 2; d >= 1; d >>= 1) {
                    lns += __shfl_xor_sync(mask, lns, d);
                    ldot += __shfl_xor_sync(mask, ldot, d);
                }
            }
            float rstd = rsqrtf(lns + eps);
            float coeff = rstd * rstd * ldot;
            du = make_float4(
                (rstd * fmaf(-coeff, s.x, g0.x)) * sg.x,
                (rstd * fmaf(-coeff, s.y, g0.y)) * sg.y,
                (rstd * fmaf(-coeff, s.z, g0.z)) * sg.z,
                (rstd * fmaf(-coeff, s.w, g0.w)) * sg.w);
        } else {
            float4 g0 = unpack_grad(g0_p);
            float sig0 = hw_sigmoidf(u.x); du.x = g0.x * fmaf(u.x * sig0, 1.f - sig0, sig0);
            float sig1 = hw_sigmoidf(u.y); du.y = g0.y * fmaf(u.y * sig1, 1.f - sig1, sig1);
            float sig2 = hw_sigmoidf(u.z); du.z = g0.z * fmaf(u.z * sig2, 1.f - sig2, sig2);
            float sig3 = hw_sigmoidf(u.w); du.w = g0.w * fmaf(u.w * sig3, 1.f - sig3, sig3);
        }
        if constexpr (DO_DW) {
            dw0 = f4_fma(du, x3, dw0);
            dw1 = f4_fma(du, x2, dw1);
            dw2 = f4_fma(du, x1, dw2);
            dw3 = f4_fma(du, x0, dw3);
        }
        float4 out = f4_fma(rw0, du, dxm3);
        dxm3 = f4_fma(rw1, du, dxm2);
        dxm2 = f4_fma(rw2, du, dxm1);
        dxm1 = f4_mul(rw3, du);
        if constexpr (DO_ST) {
            st_u2(store_ptr, out);
        }
    };

    const __nv_bfloat16* qp = qb;
    const __nv_bfloat16* gp = gb;
    __nv_bfloat16* dqp = dqb - 3 * s_dqkv_t;
    int t = t_start;

    // 1. Prologue: fill 3-token dx pipeline (DO_DW=true, DO_ST=false)
    const int pro_end = (t_start + 3 < t_end) ? (t_start + 3) : t_end;
    for (; t < pro_end; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::true_type{}, std::false_type{});
        r0 = r1; r1 = r2; r2 = r3;
    }

    // 2. Branch-free 4-way rotated main loop with repeat-adaptive prefetch depth
    if constexpr (repeat == 1) {
        // PF3: 3-step wrap-around prefetch (optimal for KDA / repeat=1)
        if (t + 6 < t_end) {
            uint2 p0x = ld_u2(qp + 0 * s_qkv_t); auto p0g = load_grad(gp + 0 * s_g_t);
            uint2 p1x = ld_u2(qp + 1 * s_qkv_t); auto p1g = load_grad(gp + 1 * s_g_t);
            uint2 p2x = ld_u2(qp + 2 * s_qkv_t); auto p2g = load_grad(gp + 2 * s_g_t);
            const __nv_bfloat16* lqp = qp + 3 * s_qkv_t;
            const __nv_bfloat16* lgp = gp + 3 * s_g_t;
            #pragma unroll 1
            for (; t + 6 < t_end; t += 4) {
                uint2 p3x = ld_u2(lqp + 0 * s_qkv_t); auto p3g = load_grad(lgp + 0 * s_g_t);
                step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
                p0x = ld_u2(lqp + 1 * s_qkv_t); p0g = load_grad(lgp + 1 * s_g_t);
                step(p1x, p1g, r1, r2, r3, r0, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
                p1x = ld_u2(lqp + 2 * s_qkv_t); p1g = load_grad(lgp + 2 * s_g_t);
                step(p2x, p2g, r2, r3, r0, r1, dqp + 2 * s_dqkv_t, std::true_type{}, std::true_type{});
                p2x = ld_u2(lqp + 3 * s_qkv_t); p2g = load_grad(lgp + 3 * s_g_t);
                step(p3x, p3g, r3, r0, r1, r2, dqp + 3 * s_dqkv_t, std::true_type{}, std::true_type{});
                lqp += 4 * s_qkv_t; lgp += 4 * s_g_t;
                qp += 4 * s_qkv_t; gp += 4 * s_g_t; dqp += 4 * s_dqkv_t;
            }
            step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
            r0 = r1; r1 = r2; r2 = r3;
            step(p1x, p1g, r0, r1, r2, r3, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
            r0 = r1; r1 = r2; r2 = r3;
            step(p2x, p2g, r0, r1, r2, r3, dqp + 2 * s_dqkv_t, std::true_type{}, std::true_type{});
            r0 = r1; r1 = r2; r2 = r3;
            t += 3;
            qp += 3 * s_qkv_t; gp += 3 * s_g_t; dqp += 3 * s_dqkv_t;
        }
    } else if constexpr (repeat <= 4) {
        // PF2: 2-step raw burst prefetch (VRegs <= 122 for r=2/4, zero vldcnt(0) stalls)
        if (t + 5 < t_end) {
            uint2 p0x = ld_u2(qp + 0 * s_qkv_t); auto p0g = load_grad(gp + 0 * s_g_t);
            uint2 p1x = ld_u2(qp + 1 * s_qkv_t); auto p1g = load_grad(gp + 1 * s_g_t);
            const __nv_bfloat16* lqp = qp + 2 * s_qkv_t;
            const __nv_bfloat16* lgp = gp + 2 * s_g_t;
            #pragma unroll 1
            for (; t + 5 < t_end; t += 4) {
                uint2 p2x = ld_u2(lqp + 0 * s_qkv_t); auto p2g = load_grad(lgp + 0 * s_g_t);
                step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
                p0x = ld_u2(lqp + 1 * s_qkv_t); p0g = load_grad(lgp + 1 * s_g_t);
                step(p1x, p1g, r1, r2, r3, r0, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
                p1x = ld_u2(lqp + 2 * s_qkv_t); p1g = load_grad(lgp + 2 * s_g_t);
                step(p2x, p2g, r2, r3, r0, r1, dqp + 2 * s_dqkv_t, std::true_type{}, std::true_type{});
                p2x = ld_u2(lqp + 3 * s_qkv_t); p2g = load_grad(lgp + 3 * s_g_t);
                step(p0x, p0g, r3, r0, r1, r2, dqp + 3 * s_dqkv_t, std::true_type{}, std::true_type{});
                p0x = p1x; p0g = p1g;
                p1x = p2x; p1g = p2g;
                lqp += 4 * s_qkv_t; lgp += 4 * s_g_t;
                qp += 4 * s_qkv_t; gp += 4 * s_g_t; dqp += 4 * s_dqkv_t;
            }
            step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
            r0 = r1; r1 = r2; r2 = r3;
            step(p1x, p1g, r0, r1, r2, r3, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
            r0 = r1; r1 = r2; r2 = r3;
            t += 2;
            qp += 2 * s_qkv_t; gp += 2 * s_g_t; dqp += 2 * s_dqkv_t;
        }
    } else {
        // PF1: 1-step raw burst prefetch for r=8 (all 8 head loads in flight, VRegs <= 128)
        if (t + 4 < t_end) {
            uint2 p0x = ld_u2(qp + 0 * s_qkv_t); auto p0g = load_grad(gp + 0 * s_g_t);
            const __nv_bfloat16* lqp = qp + 1 * s_qkv_t;
            const __nv_bfloat16* lgp = gp + 1 * s_g_t;
            #pragma unroll 1
            for (; t + 4 < t_end; t += 4) {
                uint2 p1x = ld_u2(lqp + 0 * s_qkv_t); auto p1g = load_grad(lgp + 0 * s_g_t);
                step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
                p0x = ld_u2(lqp + 1 * s_qkv_t); p0g = load_grad(lgp + 1 * s_g_t);
                step(p1x, p1g, r1, r2, r3, r0, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
                p1x = ld_u2(lqp + 2 * s_qkv_t); p1g = load_grad(lgp + 2 * s_g_t);
                step(p0x, p0g, r2, r3, r0, r1, dqp + 2 * s_dqkv_t, std::true_type{}, std::true_type{});
                p0x = ld_u2(lqp + 3 * s_qkv_t); p0g = load_grad(lgp + 3 * s_g_t);
                step(p1x, p1g, r3, r0, r1, r2, dqp + 3 * s_dqkv_t, std::true_type{}, std::true_type{});
                lqp += 4 * s_qkv_t; lgp += 4 * s_g_t;
                qp += 4 * s_qkv_t; gp += 4 * s_g_t; dqp += 4 * s_dqkv_t;
            }
            step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
            r0 = r1; r1 = r2; r2 = r3;
            t += 1;
            qp += 1 * s_qkv_t; gp += 1 * s_g_t; dqp += 1 * s_dqkv_t;
        }
    }

    // 3. Remaining valid interior tokens
    for (; t < t_end; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::true_type{}, std::true_type{});
        r0 = r1; r1 = r2; r2 = r3;
    }

    // 4. Right halo (DO_DW=false, emit dx for tokens [t_end-3 .. t_end-1])
    for (; t < t_stop; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        if (t >= t_start + 3) {
            step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::false_type{}, std::true_type{});
        } else {
            step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::false_type{}, std::false_type{});
        }
        r0 = r1; r1 = r2; r2 = r3;
    }

    // 5. Boundary tail flush (when t_stop < t_end + 3, i.e., final tile of sequence)
    if (t_stop - 3 >= t_start && t_stop - 3 < t_end) {
        st_u2(dqb + int64_t(t_stop - 3 - t_start) * s_dqkv_t, dxm3);
    }
    if (t_stop - 2 >= t_start && t_stop - 2 < t_end) {
        st_u2(dqb + int64_t(t_stop - 2 - t_start) * s_dqkv_t, dxm2);
    }
    if (t_stop - 1 >= t_start && t_stop - 1 < t_end) {
        st_u2(dqb + int64_t(t_stop - 1 - t_start) * s_dqkv_t, dxm1);
    }

    // 6. Emit d_weight (direct when single partial, else deterministic partial buffer)
    if (B == 1 && nt == 1) {
        store_w4(dw_direct, c_base + 0, dw0.x, dw1.x, dw2.x, dw3.x);
        store_w4(dw_direct, c_base + 1, dw0.y, dw1.y, dw2.y, dw3.y);
        store_w4(dw_direct, c_base + 2, dw0.z, dw1.z, dw2.z, dw3.z);
        store_w4(dw_direct, c_base + 3, dw0.w, dw1.w, dw2.w, dw3.w);
    } else {
        const int64_t tile_idx = int64_t(b) * nt + t_tile;
        float* base = partial_dw + (tile_idx * dw_c_pitch + (c_base - dw_c_offset)) * kKernelWidth;
        *reinterpret_cast<float4*>(base + 0) = make_float4(dw0.x, dw1.x, dw2.x, dw3.x);
        *reinterpret_cast<float4*>(base + 4) = make_float4(dw0.y, dw1.y, dw2.y, dw3.y);
        *reinterpret_cast<float4*>(base + 8) = make_float4(dw0.z, dw1.z, dw2.z, dw3.z);
        *reinterpret_cast<float4*>(base + 12) = make_float4(dw0.w, dw1.w, dw2.w, dw3.w);
    }
}

template <typename WType>
__global__ void fused_conv_silu_l2_ppu_reduce_dw_kernel(
    const float* __restrict__ partial_dw,
    WType* __restrict__ dw_out,
    int total_c,
    int num_partials) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= total_c) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    #pragma unroll 8
    for (int p = 0; p < num_partials; ++p) {
        float4 v = *reinterpret_cast<const float4*>(
            partial_dw + (int64_t(p) * total_c + c) * kKernelWidth);
        s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    store_w4(dw_out, c, s0, s1, s2, s3);
}

}  // namespace

void fused_conv_silu_l2_ppu_bwd_launch(
    torch::Tensor qkv,
    torch::Tensor weight,
    torch::Tensor dq,
    torch::Tensor dk,
    torch::Tensor dv,
    torch::Tensor d_qkv,
    std::optional<torch::Tensor> partial_dw,
    torch::Tensor d_weight,
    int tile_t,
    int nt,
    double eps,
    bool is_qk) {
    c10::cuda::CUDAGuard guard(qkv.device());
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(
        prop->major == 9 && prop->minor == 0 && std::strstr(prop->name, "V900P") != nullptr,
        "fused_conv_silu_l2_ppu only supports sm_90 V900P devices, got ",
        prop->name,
        " (sm_",
        prop->major,
        prop->minor,
        ")");

    const int T = static_cast<int>(qkv.size(0));
    const int B = static_cast<int>(qkv.size(1));
    const int channels = static_cast<int>(weight.size(0));
    const int hv = static_cast<int>(dv.size(2));
    const int dv_dim = static_cast<int>(dv.size(3));
    const int dk_dim = static_cast<int>(dq.size(3));
    const int hk = (channels - hv * dv_dim) / (2 * dk_dim);
    TORCH_CHECK(hk > 0 && hv % hk == 0 && channels == 2 * hk * dk_dim + hv * dv_dim,
                "Invalid grouped convolution layout");
    const int H = is_qk ? hk : hv;
    const int repeat = hv / hk;
    if (T == 0 || B == 0) return;

    float* partial_dw_ptr = partial_dw.has_value() ? partial_dw->data_ptr<float>() : nullptr;
    const int64_t dw_c_pitch = partial_dw.has_value() ? partial_dw->size(1) : int64_t(channels);
    const int64_t dw_c_offset = (!is_qk && dw_c_pitch != channels) ? int64_t(channels - hv * dv_dim) : 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto* w_ptr, auto* dw_ptr, auto width) {
        constexpr int dim = decltype(width)::value;
        constexpr int heads_per_cta = kThreadsPerCta * 4 / dim;
        const int hb = (H + heads_per_cta - 1) / heads_per_cta;
        const dim3 grid(hb, nt, is_qk ? 2 * B : B);
        using WType = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        auto run = [&](auto qk, auto layout, auto paired) {
            fused_conv_silu_l2_ppu_bwd_kernel<decltype(qk)::value, WType, dim, decltype(layout), decltype(paired)::value>
                <<<grid, kThreadsPerCta, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                    w_ptr,
                    reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(dv.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv.data_ptr()),
                    partial_dw_ptr,
                    dw_ptr,
                    B, T, layout, tile_t, nt,
                    dw_c_pitch, dw_c_offset,
                    qkv.stride(0), qkv.stride(1),
                    dq.stride(0), dq.stride(1), dq.stride(2),
                    dk.stride(0), dk.stride(1), dk.stride(2),
                    dv.stride(0), dv.stride(1), dv.stride(2),
                    d_qkv.stride(0), d_qkv.stride(1),
                    static_cast<float>(eps));
        };
        const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
        const bool use_pair = (dim == 128) && is_qk && (int64_t(2) * B * H * nt >= 8LL * sms);
        if (repeat == 1 && dk_dim == dv_dim) {
            if constexpr (dim == 128) {
                if (use_pair) return run(std::true_type{}, H, std::true_type{});
            }
            if (is_qk) run(std::true_type{}, H, std::false_type{});
            else run(std::false_type{}, H, std::false_type{});
        } else if (!is_qk) {
            run(std::false_type{}, GroupedHeads<1>{H, channels}, std::false_type{});
        } else {
            auto run_grouped = [&](auto layout) {
                if constexpr (dim == 128) {
                    if (use_pair) return run(std::true_type{}, layout, std::true_type{});
                }
                return run(std::true_type{}, layout, std::false_type{});
            };
            switch (repeat) {
                case 1: return run_grouped(GroupedHeads<1>{H, channels});
                case 2: return run_grouped(GroupedHeads<2>{H, channels});
                case 4: return run_grouped(GroupedHeads<4>{H, channels});
                case 8: return run_grouped(GroupedHeads<8>{H, channels});
                default: TORCH_CHECK(false, "Unsupported QK repeat factor");
            }
        }
    };

    auto dispatch = [&](auto* w_ptr, auto* dw_ptr) {
        switch (is_qk ? dk_dim : dv_dim) {
            case 128: return launch(w_ptr, dw_ptr, std::integral_constant<int, 128>{});
            case 64: return launch(w_ptr, dw_ptr, std::integral_constant<int, 64>{});
            case 32: return launch(w_ptr, dw_ptr, std::integral_constant<int, 32>{});
            default: TORCH_CHECK(false, "Unsupported KDA/GDN head dimension");
        }
    };
    if (weight.scalar_type() == torch::kBFloat16) {
        dispatch(
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(d_weight.data_ptr()));
    } else {
        dispatch(weight.data_ptr<float>(), d_weight.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_conv_silu_l2_ppu_reduce_dw_launch(
    torch::Tensor partial_dw,
    torch::Tensor d_weight) {
    c10::cuda::CUDAGuard guard(partial_dw.device());
    const int num_partials = static_cast<int>(partial_dw.size(0));
    const int total_c = static_cast<int>(partial_dw.size(1));
    if (total_c == 0 || num_partials == 0) return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 64;
    const int rblocks = (total_c + threads - 1) / threads;
    if (d_weight.scalar_type() == torch::kBFloat16) {
        fused_conv_silu_l2_ppu_reduce_dw_kernel<__nv_bfloat16><<<rblocks, threads, 0, stream>>>(
            partial_dw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_weight.data_ptr()),
            total_c,
            num_partials);
    } else {
        fused_conv_silu_l2_ppu_reduce_dw_kernel<float><<<rblocks, threads, 0, stream>>>(
            partial_dw.data_ptr<float>(),
            d_weight.data_ptr<float>(),
            total_c,
            num_partials);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
