// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// Shared KDA/GDN Pre-GDR Causal Conv1d (W=4) + SiLU + QK L2Norm (D=32/64/128) forward.
//
// Reads qkv once per token in a pure-register 4-way rotated shift pipeline with
// 3-step wrap-around HBM prefetch (eliminating Triton's 4x conv tap reloads).
// Performs the exact BF16 round-trips matching the unfused F.conv1d / F.silu
// reference before SiLU and QK L2Norm.
//
// Fast paths (tuned for ZW-V900P sm_90):
//   - V8 128-bit path (uint4 load/store, 16 lanes/head, 4 butterfly shuffles)
//     for 16-byte aligned D=128 inputs: ~3,831 GB/s (315 us at Kimi-K3 shape).
//   - V4 64-bit path (uint2 load/store, D/4 lanes/head, 64 VRegs / 100% occ)
//     for general D/V in {32, 64, 128} and 8-byte aligned slices: ~3,706 GB/s.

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
#include <cstdint>
#include <cstring>
#include <type_traits>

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

// MODE: 0 = V-only, 1 = QK-only, 2 = unified Q+K+V (requires Hk == Hv and D == V)
template <int MODE, typename WType, int kHeadDim, int R>
__global__ void fused_conv_silu_l2_ppu_fwd_v4_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const WType* __restrict__ weight,
    __nv_bfloat16* __restrict__ qk_out,
    __nv_bfloat16* __restrict__ v_out,
    int B,
    int T,
    int H,
    int channels,
    int tile_t,
    int64_t s_qkv_t,
    int64_t s_qkv_b,
    float eps) {
    constexpr int lanes = kHeadDim / 4;
    constexpr int kHeadsPerCta = kThreadsPerCta / lanes;
    const int local_head = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int d_off = lane * 4;

    int b, group;
    if constexpr (MODE == 2) {
        b = blockIdx.z / 3;
        group = blockIdx.z - b * 3;
    } else if constexpr (MODE == 1) {
        b = blockIdx.z >> 1;
        group = blockIdx.z & 1;
    } else {
        b = blockIdx.z;
        group = 2;
    }
    const int t_start = blockIdx.y * tile_t;
    if (t_start >= T) return;
    const int h = blockIdx.x * kHeadsPerCta + local_head;
    const unsigned mask = (lanes == 32) ? 0xffffffffu : __ballot_sync(0xffffffffu, h < H);
    if (h >= H) return;
    const int t_end = (t_start + tile_t < T) ? (t_start + tile_t) : T;

    int64_t c_base;
    if constexpr (MODE == 0) {
        c_base = int64_t(channels) - int64_t(H - h) * kHeadDim + d_off;
    } else {
        c_base = int64_t(group * H + h) * kHeadDim + d_off;
    }

    float wt0[4], wt1[4], wt2[4], wt3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        load_w4(weight, c_base + i, wt0[i], wt1[i], wt2[i], wt3[i]);
    }
    const float4 rw0 = make_float4(wt0[0], wt0[1], wt0[2], wt0[3]);
    const float4 rw1 = make_float4(wt1[0], wt1[1], wt1[2], wt1[3]);
    const float4 rw2 = make_float4(wt2[0], wt2[1], wt2[2], wt2[3]);
    const float4 rw3 = make_float4(wt3[0], wt3[1], wt3[2], wt3[3]);

    const __nv_bfloat16* qp = qkv + int64_t(b) * s_qkv_b + int64_t(t_start) * s_qkv_t + c_base;
    const int Hv = (MODE == 1) ? (H * R) : H;
    const int64_t s_out_t = int64_t(Hv) * kHeadDim;
    const int64_t s_out_b = int64_t(T) * s_out_t;
    __nv_bfloat16* op;
    if constexpr (MODE == 0) {
        op = v_out + int64_t(b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * kHeadDim + d_off;
    } else if constexpr (MODE == 1) {
        op = qk_out + (int64_t(group) * B + b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * R * kHeadDim + d_off;
    } else {
        if (group < 2) {
            op = qk_out + (int64_t(group) * B + b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * kHeadDim + d_off;
        } else {
            op = v_out + int64_t(b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * kHeadDim + d_off;
        }
    }

    auto ld = [](const __nv_bfloat16* p) -> uint2 { return *reinterpret_cast<const uint2*>(p); };
    auto st = [](__nv_bfloat16* p, float4 v) {
        uint2 u = f4_to_u2(v);
        if constexpr (MODE == 1 && R > 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                *reinterpret_cast<uint2*>(p + int64_t(r) * kHeadDim) = u;
            }
        } else {
            *reinterpret_cast<uint2*>(p) = u;
        }
    };

    float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r1 = r0, r2 = r0, r3 = r0;
    if (t_start >= 3) {
        r0 = u2_to_f4(ld(qp - 3 * s_qkv_t));
        r1 = u2_to_f4(ld(qp - 2 * s_qkv_t));
        r2 = u2_to_f4(ld(qp - 1 * s_qkv_t));
    } else if (t_start >= 2) {
        r1 = u2_to_f4(ld(qp - 2 * s_qkv_t));
        r2 = u2_to_f4(ld(qp - 1 * s_qkv_t));
    } else if (t_start >= 1) {
        r2 = u2_to_f4(ld(qp - 1 * s_qkv_t));
    }

    const bool is_qk = (MODE == 1) || (MODE == 2 && group < 2);
    auto step = [&](uint2 x0_p, const float4& x3, const float4& x2, const float4& x1, float4& x0_out, __nv_bfloat16* dst) {
        float4 x0 = u2_to_f4(x0_p);
        x0_out = x0;
        float4 u = f4_fma(rw0, x3, f4_fma(rw1, x2, f4_fma(rw2, x1, f4_mul(rw3, x0))));
        u = bf16_rt4(u);
        float4 s = make_float4(u.x * hw_sigmoidf(u.x), u.y * hw_sigmoidf(u.y), u.z * hw_sigmoidf(u.z), u.w * hw_sigmoidf(u.w));
        if (is_qk) {
            s = bf16_rt4(s);
            float lns = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, s.w * s.w)));
            #pragma unroll
            for (int d = lanes / 2; d >= 1; d >>= 1) {
                lns += __shfl_xor_sync(mask, lns, d);
            }
            float rstd = rsqrtf(lns + eps);
            s = make_float4(s.x * rstd, s.y * rstd, s.z * rstd, s.w * rstd);
        }
        st(dst, s);
    };

    int t = t_start;
    if (t + 6 < t_end) {
        uint2 p0 = ld(qp + 0 * s_qkv_t);
        uint2 p1 = ld(qp + 1 * s_qkv_t);
        uint2 p2 = ld(qp + 2 * s_qkv_t);
        const __nv_bfloat16* lqp = qp + 3 * s_qkv_t;
        #pragma unroll 1
        for (; t + 6 < t_end; t += 4) {
            uint2 p3 = ld(lqp + 0 * s_qkv_t);
            step(p0, r0, r1, r2, r3, op + 0 * s_out_t);
            p0 = ld(lqp + 1 * s_qkv_t);
            step(p1, r1, r2, r3, r0, op + 1 * s_out_t);
            p1 = ld(lqp + 2 * s_qkv_t);
            step(p2, r2, r3, r0, r1, op + 2 * s_out_t);
            p2 = ld(lqp + 3 * s_qkv_t);
            step(p3, r3, r0, r1, r2, op + 3 * s_out_t);
            lqp += 4 * s_qkv_t; qp += 4 * s_qkv_t; op += 4 * s_out_t;
        }
        step(p0, r0, r1, r2, r3, op + 0 * s_out_t); r0 = r1; r1 = r2; r2 = r3;
        step(p1, r0, r1, r2, r3, op + 1 * s_out_t); r0 = r1; r1 = r2; r2 = r3;
        step(p2, r0, r1, r2, r3, op + 2 * s_out_t); r0 = r1; r1 = r2; r2 = r3;
        t += 3; qp += 3 * s_qkv_t; op += 3 * s_out_t;
    }
    for (; t < t_end; ++t, qp += s_qkv_t, op += s_out_t) {
        step(ld(qp), r0, r1, r2, r3, op);
        r0 = r1; r1 = r2; r2 = r3;
    }
}

// 128-bit vectorized V8 fast path (D=128, 16-byte aligned qkv, 16 lanes/head, 4 shuffles)
template <int MODE, typename WType, int R>
__global__ void fused_conv_silu_l2_ppu_fwd_v8_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const WType* __restrict__ weight,
    __nv_bfloat16* __restrict__ qk_out,
    __nv_bfloat16* __restrict__ v_out,
    int B,
    int T,
    int H,
    int channels,
    int tile_t,
    int64_t s_qkv_t,
    int64_t s_qkv_b,
    float eps) {
    constexpr int kHeadDim = 128;
    constexpr int kHeadsPerCta = kThreadsPerCta / 16;  // 4 heads/CTA
    const int local_head = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int d_off = lane * 8;

    int b, group;
    if constexpr (MODE == 2) {
        b = blockIdx.z / 3;
        group = blockIdx.z - b * 3;
    } else if constexpr (MODE == 1) {
        b = blockIdx.z >> 1;
        group = blockIdx.z & 1;
    } else {
        b = blockIdx.z;
        group = 2;
    }
    const int t_start = blockIdx.y * tile_t;
    if (t_start >= T) return;
    const int h = blockIdx.x * kHeadsPerCta + local_head;
    const unsigned mask = __ballot_sync(0xffffffffu, h < H);
    if (h >= H) return;
    const int t_end = (t_start + tile_t < T) ? (t_start + tile_t) : T;

    int64_t c_base;
    if constexpr (MODE == 0) {
        c_base = int64_t(channels) - int64_t(H - h) * kHeadDim + d_off;
    } else {
        c_base = int64_t(group * H + h) * kHeadDim + d_off;
    }

    float wt0[8], wt1[8], wt2[8], wt3[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        load_w4(weight, c_base + i, wt0[i], wt1[i], wt2[i], wt3[i]);
    }
    const float4 rw0a = make_float4(wt0[0], wt0[1], wt0[2], wt0[3]);
    const float4 rw0b = make_float4(wt0[4], wt0[5], wt0[6], wt0[7]);
    const float4 rw1a = make_float4(wt1[0], wt1[1], wt1[2], wt1[3]);
    const float4 rw1b = make_float4(wt1[4], wt1[5], wt1[6], wt1[7]);
    const float4 rw2a = make_float4(wt2[0], wt2[1], wt2[2], wt2[3]);
    const float4 rw2b = make_float4(wt2[4], wt2[5], wt2[6], wt2[7]);
    const float4 rw3a = make_float4(wt3[0], wt3[1], wt3[2], wt3[3]);
    const float4 rw3b = make_float4(wt3[4], wt3[5], wt3[6], wt3[7]);

    const __nv_bfloat16* qp = qkv + int64_t(b) * s_qkv_b + int64_t(t_start) * s_qkv_t + c_base;
    const int Hv = (MODE == 1) ? (H * R) : H;
    const int64_t s_out_t = int64_t(Hv) * kHeadDim;
    const int64_t s_out_b = int64_t(T) * s_out_t;
    __nv_bfloat16* op;
    if constexpr (MODE == 0) {
        op = v_out + int64_t(b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * kHeadDim + d_off;
    } else if constexpr (MODE == 1) {
        op = qk_out + (int64_t(group) * B + b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * R * kHeadDim + d_off;
    } else {
        if (group < 2) {
            op = qk_out + (int64_t(group) * B + b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * kHeadDim + d_off;
        } else {
            op = v_out + int64_t(b) * s_out_b + int64_t(t_start) * s_out_t + int64_t(h) * kHeadDim + d_off;
        }
    }

    auto ld = [](const __nv_bfloat16* p) -> uint4 { return *reinterpret_cast<const uint4*>(p); };
    auto unpack8 = [](uint4 u, float4& a, float4& b) {
        a = u2_to_f4(make_uint2(u.x, u.y));
        b = u2_to_f4(make_uint2(u.z, u.w));
    };
    auto st = [](__nv_bfloat16* p, float4 a, float4 b) {
        uint2 ua = f4_to_u2(a), ub = f4_to_u2(b);
        uint4 u = make_uint4(ua.x, ua.y, ub.x, ub.y);
        if constexpr (MODE == 1 && R > 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                *reinterpret_cast<uint4*>(p + int64_t(r) * kHeadDim) = u;
            }
        } else {
            *reinterpret_cast<uint4*>(p) = u;
        }
    };

    float4 r0a = make_float4(0.f, 0.f, 0.f, 0.f), r0b = r0a;
    float4 r1a = r0a, r1b = r0a, r2a = r0a, r2b = r0a, r3a = r0a, r3b = r0a;
    if (t_start >= 3) {
        unpack8(ld(qp - 3 * s_qkv_t), r0a, r0b);
        unpack8(ld(qp - 2 * s_qkv_t), r1a, r1b);
        unpack8(ld(qp - 1 * s_qkv_t), r2a, r2b);
    } else if (t_start >= 2) {
        unpack8(ld(qp - 2 * s_qkv_t), r1a, r1b);
        unpack8(ld(qp - 1 * s_qkv_t), r2a, r2b);
    } else if (t_start >= 1) {
        unpack8(ld(qp - 1 * s_qkv_t), r2a, r2b);
    }

    const bool is_qk = (MODE == 1) || (MODE == 2 && group < 2);
    auto step = [&](uint4 xp, const float4& x3a, const float4& x3b,
                    const float4& x2a, const float4& x2b,
                    const float4& x1a, const float4& x1b,
                    float4& x0a, float4& x0b, __nv_bfloat16* dst) {
        unpack8(xp, x0a, x0b);
        float4 ua = f4_fma(rw0a, x3a, f4_fma(rw1a, x2a, f4_fma(rw2a, x1a, f4_mul(rw3a, x0a))));
        float4 ub = f4_fma(rw0b, x3b, f4_fma(rw1b, x2b, f4_fma(rw2b, x1b, f4_mul(rw3b, x0b))));
        ua = bf16_rt4(ua);
        ub = bf16_rt4(ub);
        float4 sa = make_float4(ua.x * hw_sigmoidf(ua.x), ua.y * hw_sigmoidf(ua.y), ua.z * hw_sigmoidf(ua.z), ua.w * hw_sigmoidf(ua.w));
        float4 sb = make_float4(ub.x * hw_sigmoidf(ub.x), ub.y * hw_sigmoidf(ub.y), ub.z * hw_sigmoidf(ub.z), ub.w * hw_sigmoidf(ub.w));
        if (is_qk) {
            sa = bf16_rt4(sa);
            sb = bf16_rt4(sb);
            float lns = fmaf(sa.x, sa.x, fmaf(sa.y, sa.y, fmaf(sa.z, sa.z, sa.w * sa.w)))
                      + fmaf(sb.x, sb.x, fmaf(sb.y, sb.y, fmaf(sb.z, sb.z, sb.w * sb.w)));
            #pragma unroll
            for (int d = 8; d >= 1; d >>= 1) {
                lns += __shfl_xor_sync(mask, lns, d);
            }
            float rstd = rsqrtf(lns + eps);
            sa = make_float4(sa.x * rstd, sa.y * rstd, sa.z * rstd, sa.w * rstd);
            sb = make_float4(sb.x * rstd, sb.y * rstd, sb.z * rstd, sb.w * rstd);
        }
        st(dst, sa, sb);
    };

    int t = t_start;
    if (t + 6 < t_end) {
        uint4 p0 = ld(qp + 0 * s_qkv_t);
        uint4 p1 = ld(qp + 1 * s_qkv_t);
        uint4 p2 = ld(qp + 2 * s_qkv_t);
        const __nv_bfloat16* lqp = qp + 3 * s_qkv_t;
        #pragma unroll 1
        for (; t + 6 < t_end; t += 4) {
            uint4 p3 = ld(lqp + 0 * s_qkv_t);
            step(p0, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, op + 0 * s_out_t);
            p0 = ld(lqp + 1 * s_qkv_t);
            step(p1, r1a, r1b, r2a, r2b, r3a, r3b, r0a, r0b, op + 1 * s_out_t);
            p1 = ld(lqp + 2 * s_qkv_t);
            step(p2, r2a, r2b, r3a, r3b, r0a, r0b, r1a, r1b, op + 2 * s_out_t);
            p2 = ld(lqp + 3 * s_qkv_t);
            step(p3, r3a, r3b, r0a, r0b, r1a, r1b, r2a, r2b, op + 3 * s_out_t);
            lqp += 4 * s_qkv_t; qp += 4 * s_qkv_t; op += 4 * s_out_t;
        }
        step(p0, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, op + 0 * s_out_t);
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
        step(p1, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, op + 1 * s_out_t);
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
        step(p2, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, op + 2 * s_out_t);
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
        t += 3; qp += 3 * s_qkv_t; op += 3 * s_out_t;
    }
    for (; t < t_end; ++t, qp += s_qkv_t, op += s_out_t) {
        step(ld(qp), r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, op);
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
    }
}

}  // namespace

void fused_conv_silu_l2_ppu_fwd_launch(
    torch::Tensor qkv,
    torch::Tensor weight,
    torch::Tensor qk_out,
    torch::Tensor v_out,
    int num_key_heads,
    int tile_t,
    int nt,
    double eps,
    bool use_v8,
    int mode) {
    // mode: 0 = V-only, 1 = QK-only, 2 = unified Q+K+V
    c10::cuda::CUDAGuard guard(qkv.device());
    const auto* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(
        prop->major == 9 && prop->minor == 0 && std::strstr(prop->name, "900") != nullptr,
        "fused_conv_silu_l2_ppu only supports sm_90 900-series PPU devices, got ",
        prop->name,
        " (sm_",
        prop->major,
        prop->minor,
        ")");

    const int T = static_cast<int>(qkv.size(0));
    const int B = static_cast<int>(qkv.size(1));
    if (T == 0 || B == 0) return;
    const int channels = static_cast<int>(weight.size(0));
    const int hv = static_cast<int>(v_out.size(2));
    const int dv_dim = static_cast<int>(v_out.size(3));
    const int dk_dim = static_cast<int>(qk_out.size(4));
    const int hk = num_key_heads;
    TORCH_CHECK(hk > 0 && hv % hk == 0 && channels == 2 * hk * dk_dim + hv * dv_dim,
                "Invalid forward convolution layout");
    const int repeat = hv / hk;
    const int H = (mode == 0) ? hv : hk;
    const int dim = (mode == 0) ? dv_dim : dk_dim;

    auto qkv_p = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
    auto qk_p = reinterpret_cast<__nv_bfloat16*>(qk_out.data_ptr());
    auto v_p = reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr());
    const int64_t sqt = qkv.stride(0);
    const int64_t sqb = qkv.stride(1);
    const float feps = static_cast<float>(eps);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch_v8 = [&](auto* w_ptr) {
        using WType = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        constexpr int heads_per_cta = kThreadsPerCta / 16;
        const int hb = (H + heads_per_cta - 1) / heads_per_cta;
        const int gz = (mode == 2) ? (3 * B) : (mode == 1 ? (2 * B) : B);
        const dim3 grid(hb, nt, gz);
        if (mode == 2) {
            fused_conv_silu_l2_ppu_fwd_v8_d128_kernel<2, WType, 1><<<grid, kThreadsPerCta, 0, stream>>>(
                qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps);
        } else if (mode == 0) {
            fused_conv_silu_l2_ppu_fwd_v8_d128_kernel<0, WType, 1><<<grid, kThreadsPerCta, 0, stream>>>(
                qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps);
        } else {
            switch (repeat) {
                case 1: fused_conv_silu_l2_ppu_fwd_v8_d128_kernel<1, WType, 1><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                case 2: fused_conv_silu_l2_ppu_fwd_v8_d128_kernel<1, WType, 2><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                case 4: fused_conv_silu_l2_ppu_fwd_v8_d128_kernel<1, WType, 4><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                case 8: fused_conv_silu_l2_ppu_fwd_v8_d128_kernel<1, WType, 8><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                default: TORCH_CHECK(false, "Unsupported forward QK repeat factor");
            }
        }
    };

    auto launch_v4_dim = [&](auto* w_ptr, auto width) {
        constexpr int D = decltype(width)::value;
        using WType = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        constexpr int heads_per_cta = kThreadsPerCta * 4 / D;
        const int hb = (H + heads_per_cta - 1) / heads_per_cta;
        const int gz = (mode == 2) ? (3 * B) : (mode == 1 ? (2 * B) : B);
        const dim3 grid(hb, nt, gz);
        if (mode == 2) {
            fused_conv_silu_l2_ppu_fwd_v4_kernel<2, WType, D, 1><<<grid, kThreadsPerCta, 0, stream>>>(
                qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps);
        } else if (mode == 0) {
            fused_conv_silu_l2_ppu_fwd_v4_kernel<0, WType, D, 1><<<grid, kThreadsPerCta, 0, stream>>>(
                qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps);
        } else {
            switch (repeat) {
                case 1: fused_conv_silu_l2_ppu_fwd_v4_kernel<1, WType, D, 1><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                case 2: fused_conv_silu_l2_ppu_fwd_v4_kernel<1, WType, D, 2><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                case 4: fused_conv_silu_l2_ppu_fwd_v4_kernel<1, WType, D, 4><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                case 8: fused_conv_silu_l2_ppu_fwd_v4_kernel<1, WType, D, 8><<<grid, kThreadsPerCta, 0, stream>>>(qkv_p, w_ptr, qk_p, v_p, B, T, H, channels, tile_t, sqt, sqb, feps); break;
                default: TORCH_CHECK(false, "Unsupported forward QK repeat factor");
            }
        }
    };

    auto dispatch = [&](auto* w_ptr) {
        if (use_v8 && dim == 128) {
            return launch_v8(w_ptr);
        }
        switch (dim) {
            case 128: return launch_v4_dim(w_ptr, std::integral_constant<int, 128>{});
            case 64:  return launch_v4_dim(w_ptr, std::integral_constant<int, 64>{});
            case 32:  return launch_v4_dim(w_ptr, std::integral_constant<int, 32>{});
            default: TORCH_CHECK(false, "Unsupported forward head dimension");
        }
    };

    if (weight.scalar_type() == torch::kBFloat16) {
        dispatch(reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()));
    } else {
        dispatch(weight.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
