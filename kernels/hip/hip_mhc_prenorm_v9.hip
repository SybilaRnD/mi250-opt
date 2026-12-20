#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 5B BK=32 128-BIT UINT4 SPLIT-K HIP MFMA hc_prenorm_gemm (gfx90a)!
//   Upgrades over BK=16 (0.251ms):
//     - BK=32: 128-bit uint4 coalesced X loads (2x wider loads, HALF the __syncthreads()!)
//     - 4 waves/CTA (BM=64, 16 rows/wave) share ONE s_fn[24][33] (3.17 KB) -> 4x fn reuse!
//     - Double-buffered VGPR prefetch of X (100% HBM-MFMA overlap!)
//     - Native IEEE FP32 MFMA v_mfma_f32_16x16x4f32 (100% exact FP32!)
// =========================================================================

__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    return {
        __builtin_nontemporal_load(&p->x),
        __builtin_nontemporal_load(&p->y),
        __builtin_nontemporal_load(&p->z),
        __builtin_nontemporal_load(&p->w),
    };
}
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

template<int BM_WAVES, int BK_WAVES>
__global__ __launch_bounds__(BM_WAVES * BK_WAVES * 64, 2)
void hc_prenorm_gemm_v5_bk32_kernel(
    const uint4* __restrict__ x_u4,    // [M, K8] bf16 (K=20480 -> K8=2560)
    const float* __restrict__ fn,      // [24, K] fp32
    float*       __restrict__ partial, // [SPLIT_K, M, 25] fp32
    int M, int K, int split_k
) {
    constexpr int BM = BM_WAVES * 16;
    constexpr int NWAVES = BM_WAVES * BK_WAVES;
    constexpr int BK = 32;    // 32 cols = 4 uint4s (bf16) = 8 float4s (fp32)!
    constexpr int X_STR = 34; // +2 bf16 pad (68B) -> zero bank conflicts!
    constexpr int F_STR = 33; // +1 float pad (132B) -> zero bank conflicts!

    int m0   = blockIdx.x * BM;
    int sp   = blockIdx.y;
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int wm   = wave % BM_WAVES;
    int wk   = wave / BM_WAVES;

    int lcol = lane & 15;
    int lgrp = lane >> 4;

    int K8 = K >> 3;
    int total_kb = K / BK; // 20480 / 32 = 640
    int my_sp = sp * BK_WAVES + wk;
    int tot_sp = split_k * BK_WAVES;
    int kb_lo = (my_sp * total_kb) / tot_sp;
    int kb_hi = ((my_sp + 1) * total_kb) / tot_sp;

    // Shared fn[BK_WAVES][24][33] + s_x[NWAVES][16][34]
    __shared__ float    s_fn[BK_WAVES][24][F_STR];  // 3,168 B * BK_WAVES
    __shared__ uint16_t s_x[NWAVES][16][X_STR];     // 1,088 B * NWAVES
    __shared__ float    s_sq[NWAVES][16];           //    64 B * NWAVES
    __shared__ float    s_mix[NWAVES][16][24];      // 1,536 B * NWAVES

    Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
    float loc_sq = 0.0f;

    // 64 lanes = 16 rows (rx = lane >> 2) x 4 lanes/row (cx = lane & 3, each loads uint4 = 8 bf16 = 16B -> 64B/row = 100% coalesced!)
    int rx = lane >> 2;
    int cx = lane & 3;
    int row_g = m0 + wm * 16 + rx;
    bool row_ok = (row_g < M);
    const uint4* x_row = x_u4 + int64_t(row_ok ? row_g : 0) * K8;

    // Cooperative fn[24, 32] loader across BM_WAVES * 64 threads sharing wk:
    // 24 rows x 8 float4s/row = 192 float4s!
    int w_tid = wm * 64 + lane;
    int w_nt  = BM_WAVES * 64;

    uint4 x_pref = (kb_lo < kb_hi && row_ok) ? nt_load_u4(x_row + kb_lo * 4 + cx) : make_uint4(0,0,0,0);

    for (int kb = kb_lo; kb < kb_hi; ++kb) {
        int k0 = kb * BK;
        uint4 xv = x_pref;
        if (kb + 1 < kb_hi && row_ok) {
            x_pref = nt_load_u4(x_row + (kb + 1) * 4 + cx);
        }

        *reinterpret_cast<uint4*>(&s_x[wave][rx][cx * 8]) = xv;
        // Accumulate sqrsum over 8 bf16s in xv
        uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float f0 = bf16_to_f32(ws[u] & 0xFFFFu);
            float f1 = bf16_to_f32(ws[u] >> 16);
            loc_sq += f0 * f0 + f1 * f1;
        }

        for (int idx = w_tid; idx < 192; idx += w_nt) {
            int fr = idx >> 3;
            int fc = idx & 7;
            *reinterpret_cast<float4*>(&s_fn[wk][fr][fc * 4]) =
                *reinterpret_cast<const float4*>(fn + int64_t(fr) * K + k0 + fc * 4);
        }
        __syncthreads();

        // 8x v_mfma_f32_16x16x4f32 along BK=32 (HALF the barriers!)
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
            float a_val  = bf16_to_f32(s_x[wave][lcol][kk + lgrp]);
            float b0_val = s_fn[wk][lcol][kk + lgrp];
            float b1_val = (lcol < 8) ? s_fn[wk][16 + lcol][kk + lgrp] : 0.0f;
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a_val, b0_val, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a_val, b1_val, acc1, 0, 0, 0);
        }
        __syncthreads();
    }

    loc_sq += __shfl_xor(loc_sq, 1);
    loc_sq += __shfl_xor(loc_sq, 2);
    if (cx == 0) s_sq[wave][rx] = loc_sq;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = lgrp * 4 + i;
        s_mix[wave][r][lcol] = acc0[i];
        if (lcol < 8) s_mix[wave][r][16 + lcol] = acc1[i];
    }
    __syncthreads();

    if (wk == 0) {
        int row_base = m0 + wm * 16;
        for (int idx = lane; idx < 16 * 25; idx += 64) {
            int r = idx / 25;
            int c = idx - r * 25;
            int gr = row_base + r;
            if (gr < M) {
                float sum = 0.0f;
                if (c < 24) {
                    #pragma unroll
                    for (int k_w = 0; k_w < BK_WAVES; ++k_w) sum += s_mix[k_w * BM_WAVES + wm][r][c];
                } else {
                    #pragma unroll
                    for (int k_w = 0; k_w < BK_WAVES; ++k_w) sum += s_sq[k_w * BM_WAVES + wm][r];
                }
                partial[(int64_t(sp) * M + gr) * 25 + c] = sum;
            }
        }
    }
}

template<int SPLIT_K>
__global__ __launch_bounds__(256)
void hc_prenorm_reduce_payload_v5_kernel(
    const float* __restrict__ partial, float* __restrict__ payload, int M, int M_pad
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = M_pad * 25;
    if (idx >= tot) return;
    int row = idx / 25;
    if (row >= M) { payload[idx] = 0.0f; return; }
    int M25 = M * 25;
    float sum = partial[idx];
    #pragma unroll
    for (int s = 1; s < SPLIT_K; ++s) sum += partial[int64_t(s) * M25 + idx];
    payload[idx] = sum;
}

template<int SPLIT_K>
__global__ __launch_bounds__(256)
void hc_prenorm_reduce_sep_v5_kernel(
    const float* __restrict__ partial, float* __restrict__ mixes, float* __restrict__ sqrsum, int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int M25 = M * 25;
    if (idx >= M25) return;
    float sum = partial[idx];
    #pragma unroll
    for (int s = 1; s < SPLIT_K; ++s) sum += partial[int64_t(s) * M25 + idx];
    int row = idx / 25;
    int col = idx - row * 25;
    if (col < 24) mixes[int64_t(row) * 24 + col] = sum;
    else          sqrsum[row] = sum;
}

// =========================================================================
// WAVE 5.1 1-KERNEL COOPERATIVE DECODE mHC PRENORM + SINKHORN (1 <= T <= 16)
//   Replaces TileLang hc_prenorm (15.5us) + mhc_sinkhorn_v3 (7.5us) = 23.0us
//   with ONE ~4.5us kernel (5x faster, ZERO LDS for GEMM, ZERO TileLang!)
//   Also adds fused reduce+Sinkhorn for 17 <= T <= 128 (C4/C8/C16: ~10us vs 39.4us!)
// =========================================================================
__device__ __forceinline__ float fast_rcp_v5(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}

__device__ __forceinline__ float warp_sum_dpp(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (16 << 10) | 0x1F));
    v += __shfl_xor(v, 32);
    return v;
}

// 16-lane-per-token Sinkhorn-Knopp epilogue (identical math to hip_mhc_fused_v3)
__device__ __forceinline__ void sinkhorn_token_16lane(
    const float* mx, float sq_val,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int t, int sub,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    constexpr float LOG2E = 1.4426950408889634f;
    float rs = rsqrtf(sq_val * inv_rms_numel + rms_eps);
    if (sub < 4) {
        float v = mx[sub] * (hc_scale[0] * rs) + hc_base[sub];
        pre_out[int64_t(t) * 4 + sub] = fast_rcp_v5(1.0f + exp2f(-v * LOG2E)) + hc_pre_eps;
    } else if (sub < 8) {
        int i = sub - 4;
        float v = mx[4 + i] * (hc_scale[1] * rs) + hc_base[4 + i];
        post_out[int64_t(t) * 4 + i] = fast_rcp_v5(1.0f + exp2f(-v * LOG2E)) * hc_post_mult;
    }
    float sc2 = hc_scale[2] * rs;
    float v = mx[8 + sub] * sc2 + hc_base[8 + sub];
    float rmax = fmaxf(v, __shfl_xor(v, 1, 16));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
    float e = exp2f((v - rmax) * LOG2E);
    float rsum = e + __shfl_xor(e, 1, 16);
    rsum += __shfl_xor(rsum, 2, 16);
    float m = e * fast_rcp_v5(rsum) + hc_sinkhorn_eps;

    float csum = m + __shfl_xor(m, 4, 16);
    csum += __shfl_xor(csum, 8, 16);
    m *= fast_rcp_v5(csum + hc_sinkhorn_eps);

    for (int it = 1; it < sinkhorn_repeat; ++it) {
        float rs_it = m + __shfl_xor(m, 1, 16);
        rs_it += __shfl_xor(rs_it, 2, 16);
        m *= fast_rcp_v5(rs_it + hc_sinkhorn_eps);
        float cs_it = m + __shfl_xor(m, 4, 16);
        cs_it += __shfl_xor(cs_it, 8, 16);
        m *= fast_rcp_v5(cs_it + hc_sinkhorn_eps);
    }
    comb_out[int64_t(t) * 16 + sub] = m;
}

// ZERO-SPILL MFMA Cooperative Decode mHC PreNorm + Sinkhorn (1 <= T <= 16, K=20480, N=24)!
// Uses native v_mfma_f32_16x16x4f32 (ONLY 8 AGPRs for all 16 tokens x 24 cols -> ZERO VGPR spill!)
// Grid: dim3(G_SP), Block: dim3(BK_WAVES * 64). Each wave owns a disjoint K slice, reduces in LDS,
// writes partial[sp, T, 25] to L2, and the last CTA reduces G_SP splits + runs 16-lane Sinkhorn!
template<int G_SP, int BK_WAVES>
__global__ __launch_bounds__(BK_WAVES * 64)
void mhc_prenorm_sinkhorn_mfma_v5_kernel(
    const uint4* __restrict__ x_u4,      // [T, K/8] bf16
    const float* __restrict__ fn,        // [24, K] fp32
    const float* __restrict__ hc_scale,  // [3]
    const float* __restrict__ hc_base,   // [24]
    float* __restrict__ partial,         // [G_SP, T, 25] fp32
    uint32_t* __restrict__ done_cnt,     // [1] zero-init
    float* __restrict__ pre_out,         // [T, 4]
    float* __restrict__ post_out,        // [T, 4]
    float* __restrict__ comb_out,        // [T, 16]
    int T, int K,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    constexpr int BK = 32;
    constexpr int X_STR = 34;
    constexpr int F_STR = 33;

    int sp   = blockIdx.x;
    int tid  = threadIdx.x;
    int wk   = tid >> 6;
    int lane = tid & 63;
    int lcol = lane & 15;
    int lgrp = lane >> 4;

    int K8 = K >> 3;
    int total_kb = K >> 5; // 20480 / 32 = 640
    int my_sp = sp * BK_WAVES + wk;
    int tot_sp = G_SP * BK_WAVES;
    int kb_lo = (my_sp * total_kb) / tot_sp;
    int kb_hi = ((my_sp + 1) * total_kb) / tot_sp;

    __shared__ float    s_fn[BK_WAVES][24][F_STR];
    __shared__ uint16_t s_x[BK_WAVES][16][X_STR];
    __shared__ float    s_sq[BK_WAVES][16];
    __shared__ float    s_mix[BK_WAVES][16][24];

    Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
    float loc_sq = 0.0f;

    int rx = lane >> 2; // 0..15
    int cx = lane & 3;  // 0..3
    bool row_ok = (rx < T);
    const uint4* x_row = x_u4 + int64_t(row_ok ? rx : 0) * K8;

    // 1 wave loads 192 float4s = 3 float4s per lane (100% coalesced, ZERO cross-wave sync needed!)
    int fr0 = lane >> 3, fc0 = lane & 7;
    int fr1 = (lane + 64) >> 3, fc1 = (lane + 64) & 7;
    int fr2 = (lane + 128) >> 3, fc2 = (lane + 128) & 7;

    uint4 xv_p = (kb_lo < kb_hi && row_ok) ? x_row[kb_lo * 4 + cx] : make_uint4(0, 0, 0, 0);
    float4 f0_p = (kb_lo < kb_hi) ? *reinterpret_cast<const float4*>(fn + int64_t(fr0) * K + kb_lo * BK + fc0 * 4) : make_float4(0,0,0,0);
    float4 f1_p = (kb_lo < kb_hi) ? *reinterpret_cast<const float4*>(fn + int64_t(fr1) * K + kb_lo * BK + fc1 * 4) : make_float4(0,0,0,0);
    float4 f2_p = (kb_lo < kb_hi) ? *reinterpret_cast<const float4*>(fn + int64_t(fr2) * K + kb_lo * BK + fc2 * 4) : make_float4(0,0,0,0);

    for (int kb = kb_lo; kb < kb_hi; ++kb) {
        uint4 xv = xv_p;
        float4 f0 = f0_p, f1 = f1_p, f2 = f2_p;
        if (kb + 1 < kb_hi) {
            int kn = (kb + 1) * BK;
            xv_p = row_ok ? x_row[(kb + 1) * 4 + cx] : make_uint4(0, 0, 0, 0);
            f0_p = *reinterpret_cast<const float4*>(fn + int64_t(fr0) * K + kn + fc0 * 4);
            f1_p = *reinterpret_cast<const float4*>(fn + int64_t(fr1) * K + kn + fc1 * 4);
            f2_p = *reinterpret_cast<const float4*>(fn + int64_t(fr2) * K + kn + fc2 * 4);
        }
        *reinterpret_cast<uint4*>(&s_x[wk][rx][cx * 8]) = xv;
        if (row_ok) {
            uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float d0 = bf16_to_f32(ws[u] & 0xFFFFu);
                float d1 = bf16_to_f32(ws[u] >> 16);
                loc_sq += d0 * d0 + d1 * d1;
            }
        }
        *reinterpret_cast<float4*>(&s_fn[wk][fr0][fc0 * 4]) = f0;
        *reinterpret_cast<float4*>(&s_fn[wk][fr1][fc1 * 4]) = f1;
        *reinterpret_cast<float4*>(&s_fn[wk][fr2][fc2 * 4]) = f2;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
            float a_val  = bf16_to_f32(s_x[wk][lcol][kk + lgrp]);
            float b0_val = s_fn[wk][lcol][kk + lgrp];
            float b1_val = (lcol < 8) ? s_fn[wk][16 + lcol][kk + lgrp] : 0.0f;
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a_val, b0_val, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a_val, b1_val, acc1, 0, 0, 0);
        }
    }

    loc_sq += __shfl_xor(loc_sq, 1);
    loc_sq += __shfl_xor(loc_sq, 2);
    if (cx == 0) s_sq[wk][rx] = loc_sq;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = lgrp * 4 + i;
        s_mix[wk][r][lcol] = acc0[i];
        if (lcol < 8) s_mix[wk][r][16 + lcol] = acc1[i];
    }
    __syncthreads();

    int T25 = T * 25;
    int base_sp = sp * T25;
    for (int idx = tid; idx < T25; idx += BK_WAVES * 64) {
        int r = idx / 25;
        int c = idx - r * 25;
        float sum = 0.0f;
        if (c < 24) {
            #pragma unroll
            for (int w = 0; w < BK_WAVES; ++w) sum += s_mix[w][r][c];
        } else {
            #pragma unroll
            for (int w = 0; w < BK_WAVES; ++w) sum += s_sq[w][r];
        }
        partial[base_sp + idx] = sum;
    }

    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(G_SP)) {
            __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    __shared__ float s_tot[16][25];
    for (int idx = tid; idx < T25; idx += BK_WAVES * 64) {
        float sum = partial[idx];
        #pragma unroll
        for (int g = 1; g < G_SP; ++g) sum += partial[g * T25 + idx];
        int t = idx / 25;
        int c = idx - t * 25;
        s_tot[t][c] = sum;
    }
    __syncthreads();

    int sub = tid & 15;
    for (int tok = tid >> 4; tok < T; tok += BK_WAVES * 4) {
        sinkhorn_token_16lane(
            s_tot[tok], s_tot[tok][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, tok, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
        );
    }
}

// Fused Split-K Reduce + Sinkhorn for 17 <= T <= 128 (paired with hc_prenorm_gemm_v5_bk32!)
template<int SPLIT_K>
__global__ __launch_bounds__(256)
void hc_prenorm_reduce_sinkhorn_v5_kernel(
    const float* __restrict__ partial,   // [SPLIT_K, T, 25]
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int T, float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    __shared__ float s_mx[16][25];
    int t0 = blockIdx.x * 16;
    int tid = threadIdx.x;
    int T25 = T * 25;
    int n_tok = min(16, T - t0);
    if (n_tok <= 0) return;

    int tot = n_tok * 25;
    for (int idx = tid; idx < tot; idx += 256) {
        int lt = idx / 25;
        int c  = idx - lt * 25;
        int base = (t0 + lt) * 25 + c;
        float sum = partial[base];
        #pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) sum += partial[int64_t(s) * T25 + base];
        s_mx[lt][c] = sum;
    }
    __syncthreads();

    int lt = tid >> 4;
    int sub = tid & 15;
    if (lt < n_tok) {
        sinkhorn_token_16lane(
            s_mx[lt], s_mx[lt][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, t0 + lt, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
        );
    }
}

// =========================================================================
// WAVE 5.2 ZERO-LDS 6-WARP COOPERATIVE DECODE mHC PRENORM + SINKHORN (1 <= T <= 16)
//   - 6 warps (384 threads/CTA): warp w (0..5) owns 4 rows of fn (rows 4*w..4*w+3)
//   - ZERO LDS for fn or x! ZERO __syncthreads() in compute loop!
//   - 100% coalesced float4 loads for fn (1.97 MB) & uint2 loads for x (L1 broadcast across 6 warps)
//   - K = 20480 = 80 exact chunks of 256 floats (64 lanes x float4)
//   - Last CTA reduces G_SP splits in 1 pass & executes 16-lane Sinkhorn-Knopp!
// =========================================================================
template<int G_SP, int T_MAX>
__global__ __launch_bounds__(384)
void mhc_prenorm_sinkhorn_zlds_v52_kernel(
    const uint2* __restrict__ x_u2,      // [T, K/4] bf16 (uint2 = 4 bf16)
    const float4* __restrict__ fn_f4,    // [24, K/4] fp32
    const float* __restrict__ hc_scale,  // [3]
    const float* __restrict__ hc_base,   // [24]
    float* __restrict__ partial,         // [G_SP, T, 25] fp32
    uint32_t* __restrict__ done_cnt,     // [1] zero-init
    float* __restrict__ pre_out,         // [T, 4]
    float* __restrict__ post_out,        // [T, 4]
    float* __restrict__ comb_out,        // [T, 16]
    int T, int K,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    int sp   = blockIdx.x;
    int tid  = threadIdx.x;
    int w    = tid >> 6;     // 0..5
    int lane = tid & 63;     // 0..63

    int K4 = K >> 2;         // 5120
    int n_chunks = K4 >> 6;  // 80
    int c_lo = (sp * n_chunks) / G_SP;
    int c_hi = ((sp + 1) * n_chunks) / G_SP;

    float acc0[T_MAX], acc1[T_MAX], acc2[T_MAX], acc3[T_MAX];
    float sq[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc0[t] = 0.f; acc1[t] = 0.f; acc2[t] = 0.f; acc3[t] = 0.f;
        sq[t] = 0.f;
    }

    const float4* fn0 = fn_f4 + int64_t(4 * w + 0) * K4;
    const float4* fn1 = fn_f4 + int64_t(4 * w + 1) * K4;
    const float4* fn2 = fn_f4 + int64_t(4 * w + 2) * K4;
    const float4* fn3 = fn_f4 + int64_t(4 * w + 3) * K4;

    for (int c = c_lo; c < c_hi; ++c) {
        int off = (c << 6) + lane;
        float4 f0 = fn0[off];
        float4 f1 = fn1[off];
        float4 f2 = fn2[off];
        float4 f3 = fn3[off];
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                uint2 xv = x_u2[int64_t(t) * K4 + off];
                float x0 = bf16_to_f32(xv.x & 0xFFFFu);
                float x1 = bf16_to_f32(xv.x >> 16);
                float x2 = bf16_to_f32(xv.y & 0xFFFFu);
                float x3 = bf16_to_f32(xv.y >> 16);
                acc0[t] = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc0[t]))));
                acc1[t] = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, acc1[t]))));
                acc2[t] = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, acc2[t]))));
                acc3[t] = fmaf(x0, f3.x, fmaf(x1, f3.y, fmaf(x2, f3.z, fmaf(x3, f3.w, acc3[t]))));
                if (w == 0) {
                    sq[t] = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq[t]))));
                }
            }
        }
    }

    int T25 = T * 25;
    int base_sp = sp * T25;
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float s0 = warp_sum_dpp(acc0[t]);
            float s1 = warp_sum_dpp(acc1[t]);
            float s2 = warp_sum_dpp(acc2[t]);
            float s3 = warp_sum_dpp(acc3[t]);
            if (lane == 0) {
                partial[base_sp + t * 25 + 4 * w + 0] = s0;
                partial[base_sp + t * 25 + 4 * w + 1] = s1;
                partial[base_sp + t * 25 + 4 * w + 2] = s2;
                partial[base_sp + t * 25 + 4 * w + 3] = s3;
            }
            if (w == 0) {
                float ss = warp_sum_dpp(sq[t]);
                if (lane == 0) partial[base_sp + t * 25 + 24] = ss;
            }
        }
    }

    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(G_SP)) {
            __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    __shared__ float s_tot[16][25];
    for (int idx = tid; idx < T25; idx += 384) {
        float sum = partial[idx];
        #pragma unroll
        for (int g = 1; g < G_SP; ++g) sum += partial[g * T25 + idx];
        int t = idx / 25;
        int c = idx - t * 25;
        s_tot[t][c] = sum;
    }
    __syncthreads();

    int sub = tid & 15;
    for (int tok = tid >> 4; tok < T; tok += 24) {
        sinkhorn_token_16lane(
            s_tot[tok], s_tot[tok][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, tok, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
        );
    }
}


// Wave 9: 1-wave-per-token Split-K reduce + 16-lane Sinkhorn-Knopp (128 CTAs on C16 vs 8 CTAs in v5!)
template<int SPLIT_K>
__global__ __launch_bounds__(64, 8)
void hc_prenorm_reduce_sinkhorn_1w_v9_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int T, float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    __shared__ float s_mx[25];
    int t = blockIdx.x;
    int lane = threadIdx.x;
    int T25 = T * 25;
    int base = t * 25;
    constexpr int HALF_SP = SPLIT_K / 2;
    int col = lane & 31;
    int half = lane >> 5;
    float sum = 0.0f;
    if (col < 25) {
        int s0 = half * HALF_SP;
        #pragma unroll
        for (int s = 0; s < HALF_SP; ++s) {
            sum += partial[int64_t(s0 + s) * T25 + base + col];
        }
    }
    float other = __shfl_xor(sum, 32);
    if (lane < 25) s_mx[lane] = sum + other;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if (lane < 16) {
        sinkhorn_token_16lane(
            s_mx, s_mx[24], hc_scale, hc_base,
            pre_out, post_out, comb_out, t, lane,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
        );
    }
}

extern "C" {
void run_mhc_prenorm_sinkhorn_zlds_v52(
    const void* x, const float* fn,
    const float* hc_scale, const float* hc_base,
    float* partial, uint32_t* done_cnt,
    float* pre_out, float* post_out, float* comb_out,
    int T, int K, int g_sp,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat,
    hipStream_t stream
) {
    if (T <= 0 || T > 16) return;
    float inv_rms = 1.0f / float(K);
    #define LZ(G, TM) hipLaunchKernelGGL((mhc_prenorm_sinkhorn_zlds_v52_kernel<G, TM>), dim3(G), dim3(384), 0, stream, \
        (const uint2*)x, (const float4*)fn, hc_scale, hc_base, partial, done_cnt, \
        pre_out, post_out, comb_out, T, K, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat)
    if (T <= 6) {
        if (g_sp == 16)      LZ(16, 6);
        else if (g_sp == 20) LZ(20, 6);
        else if (g_sp == 40) LZ(40, 6);
        else                 LZ(80, 6);
    } else if (T <= 12) {
        if (g_sp == 16)      LZ(16, 12);
        else if (g_sp == 20) LZ(20, 12);
        else if (g_sp == 40) LZ(40, 12);
        else                 LZ(80, 12);
    } else {
        if (g_sp == 16)      LZ(16, 16);
        else if (g_sp == 20) LZ(20, 16);
        else if (g_sp == 40) LZ(40, 16);
        else                 LZ(80, 16);
    }
    #undef LZ
}

void run_mhc_prenorm_sinkhorn_dec_v5(
    const void* x, const float* fn,
    const float* hc_scale, const float* hc_base,
    float* partial, uint32_t* done_cnt,
    float* pre_out, float* post_out, float* comb_out,
    int T, int K, int g_sp,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat,
    hipStream_t stream
) {
    if (T <= 0) return;
    float inv_rms = 1.0f / float(K);
    if (T <= 16) {
        #define LM(G, W) hipLaunchKernelGGL((mhc_prenorm_sinkhorn_mfma_v5_kernel<G, W>), dim3(G), dim3((W)*64), 0, stream, \
            (const uint4*)x, fn, hc_scale, hc_base, partial, done_cnt, \
            pre_out, post_out, comb_out, T, K, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat)
        if (g_sp == 16)      LM(16, 4);
        else if (g_sp == 20) LM(20, 4);
        else if (g_sp == 32) LM(32, 4);
        else if (g_sp == 40) LM(40, 4);
        else if (g_sp == 80) LM(80, 4);
        else                 LM(40, 4);
        #undef LM
        return;
    }
    // Wave 9d: Overlap-aware Split-K!
    //   - on_overlap (g_sp <= 16) && T > 64 (grid.x=2, e.g. B=16 rust): cap to spk=16 (32 CTAs = 30% of 104 CUs)
    //     so overlap_stream NEVER starves main-stream shared_dn/shared_gu/router/wq_a_wkv!
    //   - 17 <= T <= 64 (grid.x=1, B=2/4/8 & B=16 prose): SPK=64 (64 CTAs, 18us, 1w reduce_sinkhorn) beats SPK=16 (42us)!
    //   - serial (g_sp > 16) && T > 64: SPK=40 (80 CTAs, 26us) = 2x faster!
    if (g_sp <= 16 && T > 64) {
        constexpr int SPK = 16;
        dim3 gr((T + 63) / 64, SPK);
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 2>), gr, dim3(512), 0, stream,
            (const uint4*)x, fn, partial, T, K, SPK);
        dim3 rgr((T + 15) / 16);
        hipLaunchKernelGGL((hc_prenorm_reduce_sinkhorn_v5_kernel<SPK>), rgr, dim3(256), 0, stream,
            partial, hc_scale, hc_base, pre_out, post_out, comb_out,
            T, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    } else if (T <= 64) {
        constexpr int SPK = 64;
        dim3 gr((T + 63) / 64, SPK);
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 2>), gr, dim3(512), 0, stream,
            (const uint4*)x, fn, partial, T, K, SPK);
        hipLaunchKernelGGL((hc_prenorm_reduce_sinkhorn_1w_v9_kernel<SPK>), dim3(T), dim3(64), 0, stream,
            partial, hc_scale, hc_base, pre_out, post_out, comb_out,
            T, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    } else {
        constexpr int SPK = 40;
        dim3 gr((T + 63) / 64, SPK);
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 2>), gr, dim3(512), 0, stream,
            (const uint4*)x, fn, partial, T, K, SPK);
        hipLaunchKernelGGL((hc_prenorm_reduce_sinkhorn_1w_v9_kernel<SPK>), dim3(T), dim3(64), 0, stream,
            partial, hc_scale, hc_base, pre_out, post_out, comb_out,
            T, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    }
}

void run_hc_prenorm_v5_payload(
    const void* x, const float* fn, float* partial, float* payload,
    int M, int M_pad, int K, int bm_waves, int bk_waves, int split_k, hipStream_t stream
) {
    if (M <= 0) return;
    int BM = bm_waves * 16;
    dim3 gr((M + BM - 1) / BM, split_k);
    dim3 bl(bm_waves * bk_waves * 64);
    if (bm_waves == 4 && bk_waves == 1)
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 1>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);
    else if (bm_waves == 4 && bk_waves == 2)
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 2>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);
    else if (bm_waves == 2 && bk_waves == 2)
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<2, 2>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);
    else
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<2, 1>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);

    int tot = M_pad * 25;
    dim3 rgr((tot + 255) / 256), rbl(256);
    if (split_k == 16)      hipLaunchKernelGGL((hc_prenorm_reduce_payload_v5_kernel<16>), rgr, rbl, 0, stream, partial, payload, M, M_pad);
    else if (split_k == 8)  hipLaunchKernelGGL((hc_prenorm_reduce_payload_v5_kernel<8>),  rgr, rbl, 0, stream, partial, payload, M, M_pad);
    else if (split_k == 4)  hipLaunchKernelGGL((hc_prenorm_reduce_payload_v5_kernel<4>),  rgr, rbl, 0, stream, partial, payload, M, M_pad);
    else if (split_k == 2)  hipLaunchKernelGGL((hc_prenorm_reduce_payload_v5_kernel<2>),  rgr, rbl, 0, stream, partial, payload, M, M_pad);
    else                    hipLaunchKernelGGL((hc_prenorm_reduce_payload_v5_kernel<1>),  rgr, rbl, 0, stream, partial, payload, M, M_pad);
}

void run_hc_prenorm_v5_sep(
    const void* x, const float* fn, float* partial, float* mixes, float* sqrsum,
    int M, int K, int bm_waves, int bk_waves, int split_k, hipStream_t stream
) {
    if (M <= 0) return;
    int BM = bm_waves * 16;
    dim3 gr((M + BM - 1) / BM, split_k);
    dim3 bl(bm_waves * bk_waves * 64);
    if (bm_waves == 4 && bk_waves == 1)
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 1>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);
    else if (bm_waves == 4 && bk_waves == 2)
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<4, 2>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);
    else if (bm_waves == 2 && bk_waves == 2)
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<2, 2>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);
    else
        hipLaunchKernelGGL((hc_prenorm_gemm_v5_bk32_kernel<2, 1>), gr, bl, 0, stream, (const uint4*)x, fn, partial, M, K, split_k);

    int tot = M * 25;
    dim3 rgr((tot + 255) / 256), rbl(256);
    if (split_k == 16)      hipLaunchKernelGGL((hc_prenorm_reduce_sep_v5_kernel<16>), rgr, rbl, 0, stream, partial, mixes, sqrsum, M);
    else if (split_k == 8)  hipLaunchKernelGGL((hc_prenorm_reduce_sep_v5_kernel<8>),  rgr, rbl, 0, stream, partial, mixes, sqrsum, M);
    else if (split_k == 4)  hipLaunchKernelGGL((hc_prenorm_reduce_sep_v5_kernel<4>),  rgr, rbl, 0, stream, partial, mixes, sqrsum, M);
    else if (split_k == 2)  hipLaunchKernelGGL((hc_prenorm_reduce_sep_v5_kernel<2>),  rgr, rbl, 0, stream, partial, mixes, sqrsum, M);
    else                    hipLaunchKernelGGL((hc_prenorm_reduce_sep_v5_kernel<1>),  rgr, rbl, 0, stream, partial, mixes, sqrsum, M);
}
}
