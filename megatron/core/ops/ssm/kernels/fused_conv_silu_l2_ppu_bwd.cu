// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
//
// Shared KDA/GDN Pre-GDR Causal Conv1d (W=4) + SiLU + QK L2Norm (D=32/64/128) backward.
//
// Eliminates the intermediate d_silu_conv buffer (604 MB/layer at Kimi-K3 shape)
// and silu_qk_save forward/backward traffic (403 MB/layer) by recomputing
// conv1d + SiLU in registers during a single forward time pass per tile,
// matching forward's two BF16 round-trips (conv -> BF16 -> SiLU -> BF16).
//
// Micro-architecture (tuned for ZW-V900P sm_90):
//   - V8 128-bit QK fast path (uint4 load/store, 16 lanes/head, 4 heads/CTA,
//     paired 5-shuffle reduction, 2-step software prefetch, CTA-uniform scalar
//     base pointers, <=96 SRegs / 0 stack spill) for 16-byte aligned D=128
//     repeat=1 contiguous-head inputs.
//   - Dedicated V4 V kernel (uint2 load/store, CTA-uniform scalar base pointers,
//     <=104 VRegs / <=96 SRegs / 0 stack spill) achieving ~3.88 TB/s on V900P.
//   - General V4 QK kernel (uint2 load/store, D/4 lanes/head, paired 6-shuffle
//     reduction for D=128, repeat-adaptive PF3/PF2/PF1) for D=32/64, grouped
//     GDN (repeat=1/2/4/8), and 8-byte aligned slices.
//   - Separate QK and V kernels executed concurrently via side stream,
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

__device__ __forceinline__ void unpack8(uint4 r, float4& lo, float4& hi) {
    lo = u2_to_f4(make_uint2(r.x, r.y));
    hi = u2_to_f4(make_uint2(r.z, r.w));
}

__device__ __forceinline__ uint4 pack8(float4 lo, float4 hi) {
    uint2 a = f4_to_u2(lo);
    uint2 b = f4_to_u2(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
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

// Raw packed BF16x4 gradient bundle for burst prefetching across repeated GDN heads.
// Separating raw issue from FP32 unpack/accumulate eliminates serialized s.wait vldcnt(0) stalls.
template <int R>
struct RawGrad {
    uint2 v[R];
};

// ============================================================================
// 1. V8 128-bit QK backward fast path (D=128, repeat=1, H%4==0, 16B-aligned,
//    dq/dk contiguous along heads: s_dq_h == s_dk_h == 128).
//    DirectDw template avoids holding both partial_dw and dw_direct in SRegs,
//    keeping sreg_number <= 96 and STACK SIZE = 0 on V900P.
// ============================================================================
template <typename WType, bool DirectDw>
__global__ void fused_conv_silu_l2_ppu_bwd_v8_qk_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const WType* __restrict__ weight,
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ dk,
    __nv_bfloat16* __restrict__ d_qkv,
    std::conditional_t<DirectDw, WType*, float*> dw_out,
    int T,
    int H,
    int tile_t,
    int nt,
    int dw_c_pitch,
    int64_t s_qkv_t,
    int64_t s_qkv_b,
    int64_t s_dq_b,
    int64_t s_dq_t,
    int64_t s_dk_b,
    int64_t s_dk_t,
    int64_t s_dqkv_t,
    int64_t s_dqkv_b,
    float eps) {
    constexpr int kHeadDim = 128;
    const int tid = threadIdx.x;
    const int head_in_cta = tid >> 4;
    const int lane16 = tid & 15;
    const int h_cta = blockIdx.x * 4;
    if (h_cta + head_in_cta >= H) return;
    const int t_start = blockIdx.y * tile_t;
    if (t_start >= T) return;
    const int t_end = (t_start + tile_t < T) ? (t_start + tile_t) : T;
    const int t_stop = (t_end + 3 < T) ? (t_end + 3) : T;

    const int b = blockIdx.z >> 1;
    const int group = blockIdx.z & 1;
    const int v_off = (head_in_cta << 7) + (lane16 << 3);
    const int64_t c_cta = int64_t(group * H + h_cta) * kHeadDim;

    float4 rw0a, rw1a, rw2a, rw3a, rw0b, rw1b, rw2b, rw3b;
    {
        const int64_t c_w = c_cta + v_off;
        float w0[8], w1[8], w2[8], w3[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            load_w4(weight, c_w + i, w0[i], w1[i], w2[i], w3[i]);
        }
        rw0a = make_float4(w0[0], w0[1], w0[2], w0[3]);
        rw0b = make_float4(w0[4], w0[5], w0[6], w0[7]);
        rw1a = make_float4(w1[0], w1[1], w1[2], w1[3]);
        rw1b = make_float4(w1[4], w1[5], w1[6], w1[7]);
        rw2a = make_float4(w2[0], w2[1], w2[2], w2[3]);
        rw2b = make_float4(w2[4], w2[5], w2[6], w2[7]);
        rw3a = make_float4(w3[0], w3[1], w3[2], w3[3]);
        rw3b = make_float4(w3[4], w3[5], w3[6], w3[7]);
    }

    const __nv_bfloat16* qb = qkv + int64_t(b) * s_qkv_b + c_cta + int64_t(t_start) * s_qkv_t;
    __nv_bfloat16* dqb = d_qkv + int64_t(b) * s_dqkv_b + c_cta + int64_t(t_start) * s_dqkv_t;
    const __nv_bfloat16* gb;
    int64_t s_g_t;
    if (group == 0) {
        gb = dq + int64_t(b) * s_dq_b + int64_t(t_start) * s_dq_t + int64_t(h_cta) * kHeadDim;
        s_g_t = s_dq_t;
    } else {
        gb = dk + int64_t(b) * s_dk_b + int64_t(t_start) * s_dk_t + int64_t(h_cta) * kHeadDim;
        s_g_t = s_dk_t;
    }

    auto ld_u4 = [&](const __nv_bfloat16* p) -> uint4 {
        return *reinterpret_cast<const uint4*>(p + v_off);
    };
    auto st_u4 = [&](__nv_bfloat16* p, float4 lo, float4 hi) {
        *reinterpret_cast<uint4*>(p + v_off) = pack8(lo, hi);
    };

    float4 r0a = make_float4(0.f, 0.f, 0.f, 0.f), r0b = r0a;
    float4 r1a = r0a, r1b = r0a, r2a = r0a, r2b = r0a, r3a = r0a, r3b = r0a;
    if (t_start >= 3) {
        unpack8(ld_u4(qb - 3 * s_qkv_t), r0a, r0b);
        unpack8(ld_u4(qb - 2 * s_qkv_t), r1a, r1b);
        unpack8(ld_u4(qb - 1 * s_qkv_t), r2a, r2b);
    } else if (t_start >= 2) {
        unpack8(ld_u4(qb - 2 * s_qkv_t), r1a, r1b);
        unpack8(ld_u4(qb - 1 * s_qkv_t), r2a, r2b);
    } else if (t_start >= 1) {
        unpack8(ld_u4(qb - 1 * s_qkv_t), r2a, r2b);
    }

    float4 dxm3a = make_float4(0.f, 0.f, 0.f, 0.f), dxm3b = dxm3a;
    float4 dxm2a = dxm3a, dxm2b = dxm3a, dxm1a = dxm3a, dxm1b = dxm3a;
    float4 dw0a = dxm3a, dw0b = dxm3a, dw1a = dxm3a, dw1b = dxm3a;
    float4 dw2a = dxm3a, dw2b = dxm3a, dw3a = dxm3a, dw3b = dxm3a;
    const unsigned int mask = 0xffffffffu;
    const bool upper8 = lane16 >= 8;

    auto step = [&](uint4 xp, uint4 gp_raw,
                    const float4& x3a, const float4& x3b,
                    const float4& x2a, const float4& x2b,
                    const float4& x1a, const float4& x1b,
                    float4& x0a, float4& x0b,
                    __nv_bfloat16* store_ptr, auto do_dw_tag, auto do_st_tag) {
        constexpr bool DO_DW = decltype(do_dw_tag)::value;
        constexpr bool DO_ST = decltype(do_st_tag)::value;
        unpack8(xp, x0a, x0b);
        // Capture gp_raw early so pending prefetch loads complete under vldcnt(2/3)
        // without draining the full HBM load queue mid-step.
        uint4 g_reg = gp_raw;
        float4 sga, sgb;
        uint2 s_bfa, s_bfb;
        float lns_a, ldot_a, lns_b, ldot_b;
        {
            // Recreate forward's two BF16 round-trips (conv -> BF16 -> SiLU -> BF16)
            // using a single hardware sigmoid on the BF16-rounded pre-activation.
            float4 ua = bf16_rt4(
                f4_fma(rw0a, x3a, f4_fma(rw1a, x2a, f4_fma(rw2a, x1a, f4_mul(rw3a, x0a)))));
            float sa0 = hw_sigmoidf(ua.x), sa1 = hw_sigmoidf(ua.y);
            float sa2 = hw_sigmoidf(ua.z), sa3 = hw_sigmoidf(ua.w);
            float4 sra = make_float4(ua.x * sa0, ua.y * sa1, ua.z * sa2, ua.w * sa3);
            sga = make_float4(
                fmaf(sra.x, 1.f - sa0, sa0), fmaf(sra.y, 1.f - sa1, sa1),
                fmaf(sra.z, 1.f - sa2, sa2), fmaf(sra.w, 1.f - sa3, sa3));
            s_bfa = f4_to_u2(sra);
            float4 sa = u2_to_f4(s_bfa);
            float4 ga = u2_to_f4(make_uint2(g_reg.x, g_reg.y));
            lns_a = fmaf(sa.x, sa.x, fmaf(sa.y, sa.y, fmaf(sa.z, sa.z, sa.w * sa.w)));
            ldot_a = fmaf(ga.x, sa.x, fmaf(ga.y, sa.y, fmaf(ga.z, sa.z, ga.w * sa.w)));
        }
        {
            float4 ub = bf16_rt4(
                f4_fma(rw0b, x3b, f4_fma(rw1b, x2b, f4_fma(rw2b, x1b, f4_mul(rw3b, x0b)))));
            float sb0 = hw_sigmoidf(ub.x), sb1 = hw_sigmoidf(ub.y);
            float sb2 = hw_sigmoidf(ub.z), sb3 = hw_sigmoidf(ub.w);
            float4 srb = make_float4(ub.x * sb0, ub.y * sb1, ub.z * sb2, ub.w * sb3);
            sgb = make_float4(
                fmaf(srb.x, 1.f - sb0, sb0), fmaf(srb.y, 1.f - sb1, sb1),
                fmaf(srb.z, 1.f - sb2, sb2), fmaf(srb.w, 1.f - sb3, sb3));
            s_bfb = f4_to_u2(srb);
            float4 sb = u2_to_f4(s_bfb);
            float4 gb_f = u2_to_f4(make_uint2(g_reg.z, g_reg.w));
            lns_b = fmaf(sb.x, sb.x, fmaf(sb.y, sb.y, fmaf(sb.z, sb.z, sb.w * sb.w)));
            ldot_b = fmaf(gb_f.x, sb.x, fmaf(gb_f.y, sb.y, fmaf(gb_f.z, sb.z, gb_f.w * sb.w)));
        }
        float lns = lns_a + lns_b;
        float ldot = ldot_a + ldot_b;
        const float send = upper8 ? lns : ldot;
        float sum = (upper8 ? ldot : lns) + __shfl_xor_sync(mask, send, 8);
        sum += __shfl_xor_sync(mask, sum, 4);
        sum += __shfl_xor_sync(mask, sum, 2);
        sum += __shfl_xor_sync(mask, sum, 1);
        const float other = __shfl_xor_sync(mask, sum, 8);
        lns = upper8 ? other : sum;
        ldot = upper8 ? sum : other;

        float rstd = rsqrtf(lns + eps);
        float coeff = rstd * rstd * ldot;
        float4 dua, dub;
        {
            float4 sa = u2_to_f4(s_bfa);
            float4 ga = u2_to_f4(make_uint2(g_reg.x, g_reg.y));
            dua = make_float4(
                fmaf(-coeff, sa.x, ga.x) * (rstd * sga.x),
                fmaf(-coeff, sa.y, ga.y) * (rstd * sga.y),
                fmaf(-coeff, sa.z, ga.z) * (rstd * sga.z),
                fmaf(-coeff, sa.w, ga.w) * (rstd * sga.w));
        }
        {
            float4 sb = u2_to_f4(s_bfb);
            float4 gb_f = u2_to_f4(make_uint2(g_reg.z, g_reg.w));
            dub = make_float4(
                fmaf(-coeff, sb.x, gb_f.x) * (rstd * sgb.x),
                fmaf(-coeff, sb.y, gb_f.y) * (rstd * sgb.y),
                fmaf(-coeff, sb.z, gb_f.z) * (rstd * sgb.z),
                fmaf(-coeff, sb.w, gb_f.w) * (rstd * sgb.w));
        }
        if constexpr (DO_DW) {
            dw0a = f4_fma(dua, x3a, dw0a); dw0b = f4_fma(dub, x3b, dw0b);
            dw1a = f4_fma(dua, x2a, dw1a); dw1b = f4_fma(dub, x2b, dw1b);
            dw2a = f4_fma(dua, x1a, dw2a); dw2b = f4_fma(dub, x1b, dw2b);
            dw3a = f4_fma(dua, x0a, dw3a); dw3b = f4_fma(dub, x0b, dw3b);
        }
        float4 outa = f4_fma(rw0a, dua, dxm3a), outb = f4_fma(rw0b, dub, dxm3b);
        dxm3a = f4_fma(rw1a, dua, dxm2a); dxm3b = f4_fma(rw1b, dub, dxm2b);
        dxm2a = f4_fma(rw2a, dua, dxm1a); dxm2b = f4_fma(rw2b, dub, dxm1b);
        dxm1a = f4_mul(rw3a, dua);        dxm1b = f4_mul(rw3b, dub);
        if constexpr (DO_ST) {
            st_u4(store_ptr, outa, outb);
        }
    };

    const __nv_bfloat16* qp = qb;
    const __nv_bfloat16* gp = gb;
    __nv_bfloat16* dqp = dqb - 3 * s_dqkv_t;
    int t = t_start;

    // 1. Prologue: fill 3-token dx pipeline (DO_DW=true, DO_ST=false)
    const int pro_end = (t_start + 3 < t_end) ? (t_start + 3) : t_end;
    for (; t < pro_end; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        step(ld_u4(qp), ld_u4(gp), r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp,
             std::true_type{}, std::false_type{});
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
    }

    // 2. Branch-free 4-way rotated main loop with 2-step software prefetch (PF2)
    if (t + 5 < t_end) {
        uint4 p0x = ld_u4(qp + 0 * s_qkv_t), p0g = ld_u4(gp + 0 * s_g_t);
        uint4 p1x = ld_u4(qp + 1 * s_qkv_t), p1g = ld_u4(gp + 1 * s_g_t);
        const __nv_bfloat16* lqp = qp + 2 * s_qkv_t;
        const __nv_bfloat16* lgp = gp + 2 * s_g_t;
        #pragma unroll 1
        for (; t + 5 < t_end; t += 4) {
            uint4 p2x = ld_u4(lqp + 0 * s_qkv_t), p2g = ld_u4(lgp + 0 * s_g_t);
            step(p0x, p0g, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp + 0 * s_dqkv_t,
                 std::true_type{}, std::true_type{});
            p0x = ld_u4(lqp + 1 * s_qkv_t); p0g = ld_u4(lgp + 1 * s_g_t);
            step(p1x, p1g, r1a, r1b, r2a, r2b, r3a, r3b, r0a, r0b, dqp + 1 * s_dqkv_t,
                 std::true_type{}, std::true_type{});
            p1x = ld_u4(lqp + 2 * s_qkv_t); p1g = ld_u4(lgp + 2 * s_g_t);
            step(p2x, p2g, r2a, r2b, r3a, r3b, r0a, r0b, r1a, r1b, dqp + 2 * s_dqkv_t,
                 std::true_type{}, std::true_type{});
            p2x = ld_u4(lqp + 3 * s_qkv_t); p2g = ld_u4(lgp + 3 * s_g_t);
            step(p0x, p0g, r3a, r3b, r0a, r0b, r1a, r1b, r2a, r2b, dqp + 3 * s_dqkv_t,
                 std::true_type{}, std::true_type{});
            p0x = p1x; p0g = p1g; p1x = p2x; p1g = p2g;
            lqp += 4 * s_qkv_t; lgp += 4 * s_g_t;
            qp += 4 * s_qkv_t; gp += 4 * s_g_t; dqp += 4 * s_dqkv_t;
        }
        step(p0x, p0g, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp + 0 * s_dqkv_t,
             std::true_type{}, std::true_type{});
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
        step(p1x, p1g, r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp + 1 * s_dqkv_t,
             std::true_type{}, std::true_type{});
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
        t += 2;
        qp += 2 * s_qkv_t; gp += 2 * s_g_t; dqp += 2 * s_dqkv_t;
    }

    // 3. Remaining valid interior tokens
    for (; t < t_end; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        step(ld_u4(qp), ld_u4(gp), r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp,
             std::true_type{}, std::true_type{});
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
    }

    // 4. Right halo (DO_DW=false, emit dx for tokens [t_end-3 .. t_end-1])
    for (; t < t_stop; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        if (t >= t_start + 3) {
            step(ld_u4(qp), ld_u4(gp), r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp,
                 std::false_type{}, std::true_type{});
        } else {
            step(ld_u4(qp), ld_u4(gp), r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b, dqp,
                 std::false_type{}, std::false_type{});
        }
        r0a = r1a; r0b = r1b; r1a = r2a; r1b = r2b; r2a = r3a; r2b = r3b;
    }

    // 5. Boundary tail flush (final tile of sequence)
    if (t_stop - 3 >= t_start && t_stop - 3 < t_end) {
        st_u4(dqb + int64_t(t_stop - 3 - t_start) * s_dqkv_t, dxm3a, dxm3b);
    }
    if (t_stop - 2 >= t_start && t_stop - 2 < t_end) {
        st_u4(dqb + int64_t(t_stop - 2 - t_start) * s_dqkv_t, dxm2a, dxm2b);
    }
    if (t_stop - 1 >= t_start && t_stop - 1 < t_end) {
        st_u4(dqb + int64_t(t_stop - 1 - t_start) * s_dqkv_t, dxm1a, dxm1b);
    }

    // 6. Emit d_weight (recompute channel index in epilogue to save VRegs in main loop)
    const int64_t c_out = int64_t((blockIdx.z & 1) * H + blockIdx.x * 4) * kHeadDim + v_off;
    if constexpr (DirectDw) {
        store_w4(dw_out, c_out + 0, dw0a.x, dw1a.x, dw2a.x, dw3a.x);
        store_w4(dw_out, c_out + 1, dw0a.y, dw1a.y, dw2a.y, dw3a.y);
        store_w4(dw_out, c_out + 2, dw0a.z, dw1a.z, dw2a.z, dw3a.z);
        store_w4(dw_out, c_out + 3, dw0a.w, dw1a.w, dw2a.w, dw3a.w);
        store_w4(dw_out, c_out + 4, dw0b.x, dw1b.x, dw2b.x, dw3b.x);
        store_w4(dw_out, c_out + 5, dw0b.y, dw1b.y, dw2b.y, dw3b.y);
        store_w4(dw_out, c_out + 6, dw0b.z, dw1b.z, dw2b.z, dw3b.z);
        store_w4(dw_out, c_out + 7, dw0b.w, dw1b.w, dw2b.w, dw3b.w);
    } else {
        const int64_t tile_idx = int64_t(blockIdx.z >> 1) * nt + blockIdx.y;
        float* base = dw_out + (tile_idx * int64_t(dw_c_pitch) + c_out) * kKernelWidth;
        *reinterpret_cast<float4*>(base + 0)  = make_float4(dw0a.x, dw1a.x, dw2a.x, dw3a.x);
        *reinterpret_cast<float4*>(base + 4)  = make_float4(dw0a.y, dw1a.y, dw2a.y, dw3a.y);
        *reinterpret_cast<float4*>(base + 8)  = make_float4(dw0a.z, dw1a.z, dw2a.z, dw3a.z);
        *reinterpret_cast<float4*>(base + 12) = make_float4(dw0a.w, dw1a.w, dw2a.w, dw3a.w);
        *reinterpret_cast<float4*>(base + 16) = make_float4(dw0b.x, dw1b.x, dw2b.x, dw3b.x);
        *reinterpret_cast<float4*>(base + 20) = make_float4(dw0b.y, dw1b.y, dw2b.y, dw3b.y);
        *reinterpret_cast<float4*>(base + 24) = make_float4(dw0b.z, dw1b.z, dw2b.z, dw3b.z);
        *reinterpret_cast<float4*>(base + 28) = make_float4(dw0b.w, dw1b.w, dw2b.w, dw3b.w);
    }
}

// ============================================================================
// 2. Dedicated V4 V backward kernel (shared across KDA & GDN, D=32/64/128).
//    CTA-uniform scalar base pointers with zero unused QK parameters keep
//    vreg_number <= 104, sreg_number <= 96, and STACK SIZE = 0 (~3.88 TB/s).
// ============================================================================
template <typename WType, int kHeadDim, bool ContigG, bool DirectDw>
__global__ void fused_conv_silu_l2_ppu_bwd_v4_v_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const WType* __restrict__ weight,
    const __nv_bfloat16* __restrict__ dv,
    __nv_bfloat16* __restrict__ d_qkv,
    std::conditional_t<DirectDw, WType*, float*> dw_out,
    int T,
    int H,
    int v_c_start,
    int tile_t,
    int nt,
    int dw_c_pitch,
    int dw_c_start,
    int64_t s_qkv_t,
    int64_t s_qkv_b,
    int64_t s_dv_b,
    int64_t s_dv_t,
    int64_t s_dv_h,
    int64_t s_dqkv_t,
    int64_t s_dqkv_b) {
    constexpr int lanes = kHeadDim / 4;
    constexpr int kHeadsPerCta = kThreadsPerCta / lanes;
    const int local_head = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int d_off = lane * 4;
    const int h_cta = blockIdx.x * kHeadsPerCta;
    if (h_cta + local_head >= H) return;
    const int t_start = blockIdx.y * tile_t;
    if (t_start >= T) return;
    const int t_end = (t_start + tile_t < T) ? (t_start + tile_t) : T;
    const int t_stop = (t_end + 3 < T) ? (t_end + 3) : T;
    const int b = blockIdx.z;

    const int v_off_q = local_head * kHeadDim + d_off;
    const int64_t c_cta = int64_t(v_c_start) + int64_t(h_cta) * kHeadDim;

    float wt0[4], wt1[4], wt2[4], wt3[4];
    {
        const int64_t c_w = c_cta + v_off_q;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            load_w4(weight, c_w + i, wt0[i], wt1[i], wt2[i], wt3[i]);
        }
    }
    const float4 rw0 = make_float4(wt0[0], wt0[1], wt0[2], wt0[3]);
    const float4 rw1 = make_float4(wt1[0], wt1[1], wt1[2], wt1[3]);
    const float4 rw2 = make_float4(wt2[0], wt2[1], wt2[2], wt2[3]);
    const float4 rw3 = make_float4(wt3[0], wt3[1], wt3[2], wt3[3]);

    const __nv_bfloat16* qb;
    __nv_bfloat16* dqb;
    const __nv_bfloat16* gb;
    if constexpr (ContigG) {
        qb = qkv + int64_t(b) * s_qkv_b + c_cta + int64_t(t_start) * s_qkv_t;
        dqb = d_qkv + int64_t(b) * s_dqkv_b + c_cta + int64_t(t_start) * s_dqkv_t;
        gb = dv + int64_t(b) * s_dv_b + int64_t(t_start) * s_dv_t + int64_t(h_cta) * kHeadDim;
    } else {
        const int64_t c_base = c_cta + v_off_q;
        qb = qkv + int64_t(b) * s_qkv_b + c_base + int64_t(t_start) * s_qkv_t;
        dqb = d_qkv + int64_t(b) * s_dqkv_b + c_base + int64_t(t_start) * s_dqkv_t;
        gb = dv + int64_t(b) * s_dv_b + int64_t(t_start) * s_dv_t
           + int64_t(h_cta + local_head) * s_dv_h + d_off;
    }

    auto ld_q = [&](const __nv_bfloat16* p) -> uint2 {
        if constexpr (ContigG) return *reinterpret_cast<const uint2*>(p + v_off_q);
        else return *reinterpret_cast<const uint2*>(p);
    };
    auto ld_g = [&](const __nv_bfloat16* p) -> uint2 {
        if constexpr (ContigG) return *reinterpret_cast<const uint2*>(p + v_off_q);
        else return *reinterpret_cast<const uint2*>(p);
    };
    auto st_q = [&](__nv_bfloat16* p, float4 v) {
        if constexpr (ContigG) *reinterpret_cast<uint2*>(p + v_off_q) = f4_to_u2(v);
        else *reinterpret_cast<uint2*>(p) = f4_to_u2(v);
    };

    float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r1 = r0, r2 = r0, r3 = r0;
    if (t_start >= 3) {
        r0 = u2_to_f4(ld_q(qb - 3 * s_qkv_t));
        r1 = u2_to_f4(ld_q(qb - 2 * s_qkv_t));
        r2 = u2_to_f4(ld_q(qb - 1 * s_qkv_t));
    } else if (t_start >= 2) {
        r1 = u2_to_f4(ld_q(qb - 2 * s_qkv_t));
        r2 = u2_to_f4(ld_q(qb - 1 * s_qkv_t));
    } else if (t_start >= 1) {
        r2 = u2_to_f4(ld_q(qb - 1 * s_qkv_t));
    }

    float4 dxm3 = make_float4(0.f, 0.f, 0.f, 0.f), dxm2 = dxm3, dxm1 = dxm3;
    float4 dw0 = dxm3, dw1 = dxm3, dw2 = dxm3, dw3 = dxm3;

    auto step = [&](uint2 x0_p, uint2 g0_p,
                    const float4& x3, const float4& x2, const float4& x1, float4& x0_out,
                    __nv_bfloat16* store_ptr, auto do_dw_tag, auto do_st_tag) {
        float4 x0 = u2_to_f4(x0_p);
        x0_out = x0;
        float4 g0 = u2_to_f4(g0_p);
        float4 u = bf16_rt4(f4_fma(rw0, x3, f4_fma(rw1, x2, f4_fma(rw2, x1, f4_mul(rw3, x0)))));
        float4 du;
        float sig0 = hw_sigmoidf(u.x); du.x = g0.x * fmaf(u.x * sig0, 1.f - sig0, sig0);
        float sig1 = hw_sigmoidf(u.y); du.y = g0.y * fmaf(u.y * sig1, 1.f - sig1, sig1);
        float sig2 = hw_sigmoidf(u.z); du.z = g0.z * fmaf(u.z * sig2, 1.f - sig2, sig2);
        float sig3 = hw_sigmoidf(u.w); du.w = g0.w * fmaf(u.w * sig3, 1.f - sig3, sig3);
        if constexpr (decltype(do_dw_tag)::value) {
            dw0 = f4_fma(du, x3, dw0);
            dw1 = f4_fma(du, x2, dw1);
            dw2 = f4_fma(du, x1, dw2);
            dw3 = f4_fma(du, x0, dw3);
        }
        float4 out = f4_fma(rw0, du, dxm3);
        dxm3 = f4_fma(rw1, du, dxm2);
        dxm2 = f4_fma(rw2, du, dxm1);
        dxm1 = f4_mul(rw3, du);
        if constexpr (decltype(do_st_tag)::value) {
            st_q(store_ptr, out);
        }
    };

    const __nv_bfloat16* qp = qb;
    const __nv_bfloat16* gp = gb;
    __nv_bfloat16* dqp = dqb - 3 * s_dqkv_t;
    int t = t_start;

    const int pro_end = (t_start + 3 < t_end) ? (t_start + 3) : t_end;
    for (; t < pro_end; ++t, qp += s_qkv_t, gp += s_dv_t, dqp += s_dqkv_t) {
        step(ld_q(qp), ld_g(gp), r0, r1, r2, r3, dqp, std::true_type{}, std::false_type{});
        r0 = r1; r1 = r2; r2 = r3;
    }

    if (t + 6 < t_end) {
        uint2 p0x = ld_q(qp + 0 * s_qkv_t), p0g = ld_g(gp + 0 * s_dv_t);
        uint2 p1x = ld_q(qp + 1 * s_qkv_t), p1g = ld_g(gp + 1 * s_dv_t);
        uint2 p2x = ld_q(qp + 2 * s_qkv_t), p2g = ld_g(gp + 2 * s_dv_t);
        const __nv_bfloat16* lqp = qp + 3 * s_qkv_t;
        const __nv_bfloat16* lgp = gp + 3 * s_dv_t;
        #pragma unroll 1
        for (; t + 6 < t_end; t += 4) {
            uint2 p3x = ld_q(lqp + 0 * s_qkv_t), p3g = ld_g(lgp + 0 * s_dv_t);
            step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
            p0x = ld_q(lqp + 1 * s_qkv_t); p0g = ld_g(lgp + 1 * s_dv_t);
            step(p1x, p1g, r1, r2, r3, r0, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
            p1x = ld_q(lqp + 2 * s_qkv_t); p1g = ld_g(lgp + 2 * s_dv_t);
            step(p2x, p2g, r2, r3, r0, r1, dqp + 2 * s_dqkv_t, std::true_type{}, std::true_type{});
            p2x = ld_q(lqp + 3 * s_qkv_t); p2g = ld_g(lgp + 3 * s_dv_t);
            step(p3x, p3g, r3, r0, r1, r2, dqp + 3 * s_dqkv_t, std::true_type{}, std::true_type{});
            lqp += 4 * s_qkv_t; lgp += 4 * s_dv_t;
            qp += 4 * s_qkv_t; gp += 4 * s_dv_t; dqp += 4 * s_dqkv_t;
        }
        step(p0x, p0g, r0, r1, r2, r3, dqp + 0 * s_dqkv_t, std::true_type{}, std::true_type{});
        r0 = r1; r1 = r2; r2 = r3;
        step(p1x, p1g, r0, r1, r2, r3, dqp + 1 * s_dqkv_t, std::true_type{}, std::true_type{});
        r0 = r1; r1 = r2; r2 = r3;
        step(p2x, p2g, r0, r1, r2, r3, dqp + 2 * s_dqkv_t, std::true_type{}, std::true_type{});
        r0 = r1; r1 = r2; r2 = r3;
        t += 3;
        qp += 3 * s_qkv_t; gp += 3 * s_dv_t; dqp += 3 * s_dqkv_t;
    }

    for (; t < t_end; ++t, qp += s_qkv_t, gp += s_dv_t, dqp += s_dqkv_t) {
        step(ld_q(qp), ld_g(gp), r0, r1, r2, r3, dqp, std::true_type{}, std::true_type{});
        r0 = r1; r1 = r2; r2 = r3;
    }
    for (; t < t_stop; ++t, qp += s_qkv_t, gp += s_dv_t, dqp += s_dqkv_t) {
        if (t >= t_start + 3) {
            step(ld_q(qp), ld_g(gp), r0, r1, r2, r3, dqp, std::false_type{}, std::true_type{});
        } else {
            step(ld_q(qp), ld_g(gp), r0, r1, r2, r3, dqp, std::false_type{}, std::false_type{});
        }
        r0 = r1; r1 = r2; r2 = r3;
    }

    if (t_stop - 3 >= t_start && t_stop - 3 < t_end) {
        st_q(dqb + int64_t(t_stop - 3 - t_start) * s_dqkv_t, dxm3);
    }
    if (t_stop - 2 >= t_start && t_stop - 2 < t_end) {
        st_q(dqb + int64_t(t_stop - 2 - t_start) * s_dqkv_t, dxm2);
    }
    if (t_stop - 1 >= t_start && t_stop - 1 < t_end) {
        st_q(dqb + int64_t(t_stop - 1 - t_start) * s_dqkv_t, dxm1);
    }

    if constexpr (DirectDw) {
        const int64_t c_out = int64_t(v_c_start) + int64_t(blockIdx.x * kHeadsPerCta) * kHeadDim + v_off_q;
        store_w4(dw_out, c_out + 0, dw0.x, dw1.x, dw2.x, dw3.x);
        store_w4(dw_out, c_out + 1, dw0.y, dw1.y, dw2.y, dw3.y);
        store_w4(dw_out, c_out + 2, dw0.z, dw1.z, dw2.z, dw3.z);
        store_w4(dw_out, c_out + 3, dw0.w, dw1.w, dw2.w, dw3.w);
    } else {
        const int64_t tile_idx = int64_t(blockIdx.z) * nt + blockIdx.y;
        const int64_t c_out = int64_t(dw_c_start) + int64_t(blockIdx.x * kHeadsPerCta) * kHeadDim + v_off_q;
        float* base = dw_out + (tile_idx * int64_t(dw_c_pitch) + c_out) * kKernelWidth;
        *reinterpret_cast<float4*>(base + 0) = make_float4(dw0.x, dw1.x, dw2.x, dw3.x);
        *reinterpret_cast<float4*>(base + 4) = make_float4(dw0.y, dw1.y, dw2.y, dw3.y);
        *reinterpret_cast<float4*>(base + 8) = make_float4(dw0.z, dw1.z, dw2.z, dw3.z);
        *reinterpret_cast<float4*>(base + 12) = make_float4(dw0.w, dw1.w, dw2.w, dw3.w);
    }
}

// ============================================================================
// 3. General V4 QK backward kernel (D=32/64/128, repeat=1/2/4/8, 8B-aligned).
//    Drops unused V parameters so SRegs stay <= 96 with zero stack spills.
// ============================================================================
template <typename WType, int kHeadDim, int Repeat, bool Pair = false>
__global__ void fused_conv_silu_l2_ppu_bwd_v4_qk_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const WType* __restrict__ weight,
    const __nv_bfloat16* __restrict__ dq,
    const __nv_bfloat16* __restrict__ dk,
    __nv_bfloat16* __restrict__ d_qkv,
    float* __restrict__ partial_dw,
    WType* __restrict__ dw_direct,
    int B,
    int T,
    int H,
    int tile_t,
    int nt,
    int dw_c_pitch,
    int64_t s_qkv_t,
    int64_t s_qkv_b,
    int64_t s_dq_b,
    int64_t s_dq_t,
    int64_t s_dq_h,
    int64_t s_dk_b,
    int64_t s_dk_t,
    int64_t s_dk_h,
    int64_t s_dqkv_t,
    int64_t s_dqkv_b,
    float eps) {
    const int b = blockIdx.z >> 1;
    const int group = blockIdx.z & 1;
    constexpr int lanes = kHeadDim / 4;
    constexpr int kHeadsPerCta = kThreadsPerCta / lanes;
    const int local_head = threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const int d_off = lane * 4;

    const int t_tile = blockIdx.y;
    const int t_start = t_tile * tile_t;
    if (t_start >= T) return;
    const int h = blockIdx.x * kHeadsPerCta + local_head;
    const unsigned mask = (lanes == 32) ? 0xffffffffu : __ballot_sync(0xffffffffu, h < H);
    if (h >= H) return;
    const int64_t c_base = int64_t(group * H + h) * kHeadDim + d_off;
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
    int64_t s_g_h;
    if (group == 0) {
        gb = dq + int64_t(b) * s_dq_b + int64_t(t_start) * s_dq_t + int64_t(h) * Repeat * s_dq_h + d_off;
        s_g_t = s_dq_t;
        s_g_h = s_dq_h;
    } else {
        gb = dk + int64_t(b) * s_dk_b + int64_t(t_start) * s_dk_t + int64_t(h) * Repeat * s_dk_h + d_off;
        s_g_t = s_dk_t;
        s_g_h = s_dk_h;
    }

    auto ld_u2 = [](const __nv_bfloat16* p) -> uint2 {
        return *reinterpret_cast<const uint2*>(p);
    };
    auto load_grad = [&](const __nv_bfloat16* p) {
        if constexpr (Repeat == 1) {
            return ld_u2(p);
        } else {
            RawGrad<Repeat> raw;
            #pragma unroll
            for (int i = 0; i < Repeat; ++i) {
                raw.v[i] = ld_u2(p + int64_t(i) * s_g_h);
            }
            return raw;
        }
    };
    auto unpack_grad = [](const auto& grad) -> float4 {
        if constexpr (Repeat == 1) {
            return u2_to_f4(grad);
        } else {
            float4 sum = u2_to_f4(grad.v[0]);
            #pragma unroll
            for (int i = 1; i < Repeat; ++i) {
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
    float4 r1 = r0, r2 = r0, r3 = r0;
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

    float4 dxm3 = make_float4(0.f, 0.f, 0.f, 0.f), dxm2 = dxm3, dxm1 = dxm3;
    float4 dw0 = dxm3, dw1 = dxm3, dw2 = dxm3, dw3 = dxm3;

    auto step = [&](uint2 x0_p, const auto& g0_p,
                    const float4& x3, const float4& x2, const float4& x1, float4& x0_out,
                    __nv_bfloat16* store_ptr, auto do_dw_tag, auto do_st_tag) {
        constexpr bool DO_DW = decltype(do_dw_tag)::value;
        constexpr bool DO_ST = decltype(do_st_tag)::value;
        float4 x0 = u2_to_f4(x0_p);
        x0_out = x0;
        float4 u = f4_fma(rw0, x3, f4_fma(rw1, x2, f4_fma(rw2, x1, f4_mul(rw3, x0))));
        // Recreate forward's two BF16 round-trips (conv -> BF16 -> SiLU -> BF16)
        // using a single hardware sigmoid on the BF16-rounded pre-activation.
        float4 ub = bf16_rt4(u);
        float sig0 = hw_sigmoidf(ub.x);
        float sig1 = hw_sigmoidf(ub.y);
        float sig2 = hw_sigmoidf(ub.z);
        float sig3 = hw_sigmoidf(ub.w);
        float4 s_raw = make_float4(ub.x * sig0, ub.y * sig1, ub.z * sig2, ub.w * sig3);
        float4 sg = make_float4(
            fmaf(s_raw.x, 1.f - sig0, sig0),
            fmaf(s_raw.y, 1.f - sig1, sig1),
            fmaf(s_raw.z, 1.f - sig2, sig2),
            fmaf(s_raw.w, 1.f - sig3, sig3));
        float4 s = bf16_rt4(s_raw);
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
        float4 rsg = make_float4(rstd * sg.x, rstd * sg.y, rstd * sg.z, rstd * sg.w);
        float4 du = make_float4(
            fmaf(-coeff, s.x, g0.x) * rsg.x,
            fmaf(-coeff, s.y, g0.y) * rsg.y,
            fmaf(-coeff, s.z, g0.z) * rsg.z,
            fmaf(-coeff, s.w, g0.w) * rsg.w);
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

    const int pro_end = (t_start + 3 < t_end) ? (t_start + 3) : t_end;
    for (; t < pro_end; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::true_type{}, std::false_type{});
        r0 = r1; r1 = r2; r2 = r3;
    }

    if constexpr (Repeat == 1) {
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
    } else if constexpr (Repeat <= 4) {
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

    for (; t < t_end; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::true_type{}, std::true_type{});
        r0 = r1; r1 = r2; r2 = r3;
    }
    for (; t < t_stop; ++t, qp += s_qkv_t, gp += s_g_t, dqp += s_dqkv_t) {
        if (t >= t_start + 3) {
            step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::false_type{}, std::true_type{});
        } else {
            step(ld_u2(qp), load_grad(gp), r0, r1, r2, r3, dqp, std::false_type{}, std::false_type{});
        }
        r0 = r1; r1 = r2; r2 = r3;
    }

    if (t_stop - 3 >= t_start && t_stop - 3 < t_end) {
        st_u2(dqb + int64_t(t_stop - 3 - t_start) * s_dqkv_t, dxm3);
    }
    if (t_stop - 2 >= t_start && t_stop - 2 < t_end) {
        st_u2(dqb + int64_t(t_stop - 2 - t_start) * s_dqkv_t, dxm2);
    }
    if (t_stop - 1 >= t_start && t_stop - 1 < t_end) {
        st_u2(dqb + int64_t(t_stop - 1 - t_start) * s_dqkv_t, dxm1);
    }

    if (B == 1 && nt == 1) {
        store_w4(dw_direct, c_base + 0, dw0.x, dw1.x, dw2.x, dw3.x);
        store_w4(dw_direct, c_base + 1, dw0.y, dw1.y, dw2.y, dw3.y);
        store_w4(dw_direct, c_base + 2, dw0.z, dw1.z, dw2.z, dw3.z);
        store_w4(dw_direct, c_base + 3, dw0.w, dw1.w, dw2.w, dw3.w);
    } else {
        const int64_t tile_idx = int64_t(b) * nt + t_tile;
        float* base = partial_dw + (tile_idx * int64_t(dw_c_pitch) + c_base) * kKernelWidth;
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

inline bool is_aligned16_bf16_3d(const torch::Tensor& t) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0) &&
           (t.stride(0) % 8 == 0) && (t.stride(1) % 8 == 0);
}

inline bool is_aligned16_bf16_4d_contig_h(const torch::Tensor& t, int dim) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0) &&
           (t.stride(0) % 8 == 0) && (t.stride(1) % 8 == 0) &&
           (t.stride(2) == dim);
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
        prop->major == 9 && prop->minor == 0 && std::strstr(prop->name, "900") != nullptr,
        "fused_conv_silu_l2_ppu only supports sm_90 900-series PPU devices, got ",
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
    const int dw_c_pitch = static_cast<int>(partial_dw.has_value() ? partial_dw->size(1) : int64_t(channels));
    const int v_c_start = channels - hv * dv_dim;
    const int v_dw_c_start = (dw_c_pitch == channels) ? v_c_start : 0;
    const bool direct_dw = (B == 1 && nt == 1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool use_v8_qk =
        is_qk && dk_dim == 128 && repeat == 1 && (H % 4 == 0) &&
        is_aligned16_bf16_3d(qkv) && is_aligned16_bf16_3d(d_qkv) &&
        is_aligned16_bf16_4d_contig_h(dq, 128) && is_aligned16_bf16_4d_contig_h(dk, 128);

    auto launch_v8_qk = [&](auto* w_ptr, auto* dw_ptr) {
        using WType = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        const dim3 grid(H / 4, nt, 2 * B);
        if (direct_dw) {
            fused_conv_silu_l2_ppu_bwd_v8_qk_d128_kernel<WType, true><<<grid, kThreadsPerCta, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                w_ptr,
                reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(d_qkv.data_ptr()),
                dw_ptr,
                T, H, tile_t, nt, dw_c_pitch,
                qkv.stride(0), qkv.stride(1),
                dq.stride(0), dq.stride(1),
                dk.stride(0), dk.stride(1),
                d_qkv.stride(0), d_qkv.stride(1),
                static_cast<float>(eps));
        } else {
            fused_conv_silu_l2_ppu_bwd_v8_qk_d128_kernel<WType, false><<<grid, kThreadsPerCta, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                w_ptr,
                reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(d_qkv.data_ptr()),
                partial_dw_ptr,
                T, H, tile_t, nt, dw_c_pitch,
                qkv.stride(0), qkv.stride(1),
                dq.stride(0), dq.stride(1),
                dk.stride(0), dk.stride(1),
                d_qkv.stride(0), d_qkv.stride(1),
                static_cast<float>(eps));
        }
    };

    auto launch_v4_v = [&](auto* w_ptr, auto* dw_ptr, auto width) {
        constexpr int dim = decltype(width)::value;
        constexpr int heads_per_cta = kThreadsPerCta * 4 / dim;
        const int hb = (H + heads_per_cta - 1) / heads_per_cta;
        const dim3 grid(hb, nt, B);
        using WType = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        auto run = [&](auto contig_g, auto direct_tag, auto* out_dw) {
            fused_conv_silu_l2_ppu_bwd_v4_v_kernel<
                WType, dim, decltype(contig_g)::value, decltype(direct_tag)::value>
                <<<grid, kThreadsPerCta, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                    w_ptr,
                    reinterpret_cast<const __nv_bfloat16*>(dv.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv.data_ptr()),
                    out_dw,
                    T, H, v_c_start, tile_t, nt,
                    dw_c_pitch, v_dw_c_start,
                    qkv.stride(0), qkv.stride(1),
                    dv.stride(0), dv.stride(1), dv.stride(2),
                    d_qkv.stride(0), d_qkv.stride(1));
        };
        auto run_dir = [&](auto contig_g) {
            if (direct_dw) run(contig_g, std::true_type{}, dw_ptr);
            else run(contig_g, std::false_type{}, partial_dw_ptr);
        };
        if (dv.stride(2) == dim) run_dir(std::true_type{});
        else run_dir(std::false_type{});
    };

    auto launch_v4_qk = [&](auto* w_ptr, auto* dw_ptr, auto width) {
        constexpr int dim = decltype(width)::value;
        constexpr int heads_per_cta = kThreadsPerCta * 4 / dim;
        const int hb = (H + heads_per_cta - 1) / heads_per_cta;
        const dim3 grid(hb, nt, 2 * B);
        using WType = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        const int sms = prop->multiProcessorCount;
        const bool use_pair = (dim == 128) && (int64_t(2) * B * H * nt >= 8LL * sms);
        auto run = [&](auto rep_tag, auto paired) {
            fused_conv_silu_l2_ppu_bwd_v4_qk_kernel<
                WType, dim, decltype(rep_tag)::value, decltype(paired)::value>
                <<<grid, kThreadsPerCta, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
                    w_ptr,
                    reinterpret_cast<const __nv_bfloat16*>(dq.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(dk.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(d_qkv.data_ptr()),
                    partial_dw_ptr,
                    dw_ptr,
                    B, T, H, tile_t, nt,
                    dw_c_pitch,
                    qkv.stride(0), qkv.stride(1),
                    dq.stride(0), dq.stride(1), dq.stride(2),
                    dk.stride(0), dk.stride(1), dk.stride(2),
                    d_qkv.stride(0), d_qkv.stride(1),
                    static_cast<float>(eps));
        };
        auto run_rep = [&](auto rep_tag) {
            if constexpr (dim == 128) {
                if (use_pair) return run(rep_tag, std::true_type{});
            }
            return run(rep_tag, std::false_type{});
        };
        switch (repeat) {
            case 1: return run_rep(std::integral_constant<int, 1>{});
            case 2: return run_rep(std::integral_constant<int, 2>{});
            case 4: return run_rep(std::integral_constant<int, 4>{});
            case 8: return run_rep(std::integral_constant<int, 8>{});
            default: TORCH_CHECK(false, "Unsupported QK repeat factor");
        }
    };

    auto dispatch = [&](auto* w_ptr, auto* dw_ptr) {
        if (use_v8_qk) {
            return launch_v8_qk(w_ptr, dw_ptr);
        }
        if (!is_qk) {
            switch (dv_dim) {
                case 128: return launch_v4_v(w_ptr, dw_ptr, std::integral_constant<int, 128>{});
                case 64: return launch_v4_v(w_ptr, dw_ptr, std::integral_constant<int, 64>{});
                case 32: return launch_v4_v(w_ptr, dw_ptr, std::integral_constant<int, 32>{});
                default: TORCH_CHECK(false, "Unsupported KDA/GDN value head dimension");
            }
        }
        switch (dk_dim) {
            case 128: return launch_v4_qk(w_ptr, dw_ptr, std::integral_constant<int, 128>{});
            case 64: return launch_v4_qk(w_ptr, dw_ptr, std::integral_constant<int, 64>{});
            case 32: return launch_v4_qk(w_ptr, dw_ptr, std::integral_constant<int, 32>{});
            default: TORCH_CHECK(false, "Unsupported KDA/GDN key head dimension");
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
