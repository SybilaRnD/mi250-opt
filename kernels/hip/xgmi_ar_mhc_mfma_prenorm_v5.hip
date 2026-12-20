#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 5.4 MFMA SUPER-KERNEL:
//   xgmi_ar_mhc_mfma_prenorm_v5_kernel<F32_ADD_MODE, FN_CTAS>
//   FUSES INTO ONE SINGLE LAUNCH (~25us vs 34us sep vs 35us+contention overlap!):
//     1. (Optional f32->bf16+zero+shared_add) + 3-hop 128-bit xGMI BF16 AllReduce
//     2. mHC post + collapse + RMSNorm (AR-CTAs 0..T-1)
//     3. LDS-PRELOADED fn[24,20480] during 21us xGMI wait (0us critical path!)
//        + v_mfma_f32_16x16x4f32 mHC prenorm + Sinkhorn-Knopp (FN-CTAs T..T+FN_CTAS-1)
//   Processes ALL T <= 16 tokens simultaneously via MFMA -> flat ~25-26us for T=6..16!
// =========================================================================

namespace v5_mfma_ar {

constexpr int MAX_CTAS = 32;
constexpr int NSLOTS   = 8;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __builtin_bit_cast(uint32_t, a);
    uint32_t ub = __builtin_bit_cast(uint32_t, b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}
__device__ __forceinline__ uint4 add_bf16x8(uint4 a, uint4 b) {
    uint32_t ax[4] = {a.x, a.y, a.z, a.w};
    uint32_t bx[4] = {b.x, b.y, b.z, b.w};
    uint32_t ox[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float f0 = bf16_to_f32(ax[k] & 0xFFFFu) + bf16_to_f32(bx[k] & 0xFFFFu);
        float f1 = bf16_to_f32(ax[k] >> 16)     + bf16_to_f32(bx[k] >> 16);
        ox[k] = f32x2_to_bf16x2_rne(f0, f1);
    }
    return {ox[0], ox[1], ox[2], ox[3]};
}
__device__ __forceinline__ float fast_rcp(float x) {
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
__device__ __forceinline__ void sinkhorn_16lane(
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
        pre_out[int64_t(t) * 4 + sub] = fast_rcp(1.0f + exp2f(-v * LOG2E)) + hc_pre_eps;
    } else if (sub < 8) {
        int i = sub - 4;
        float v = mx[4 + i] * (hc_scale[1] * rs) + hc_base[4 + i];
        post_out[int64_t(t) * 4 + i] = fast_rcp(1.0f + exp2f(-v * LOG2E)) * hc_post_mult;
    }
    float sc2 = hc_scale[2] * rs;
    float v = mx[8 + sub] * sc2 + hc_base[8 + sub];
    float rmax = fmaxf(v, __shfl_xor(v, 1, 16));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
    float e = exp2f((v - rmax) * LOG2E);
    float rsum = e + __shfl_xor(e, 1, 16);
    rsum += __shfl_xor(rsum, 2, 16);
    float m = e * fast_rcp(rsum) + hc_sinkhorn_eps;

    float csum = m + __shfl_xor(m, 4, 16);
    csum += __shfl_xor(csum, 8, 16);
    m *= fast_rcp(csum + hc_sinkhorn_eps);

    for (int it = 1; it < sinkhorn_repeat; ++it) {
        float rs_it = m + __shfl_xor(m, 1, 16);
        rs_it += __shfl_xor(rs_it, 2, 16);
        m *= fast_rcp(rs_it + hc_sinkhorn_eps);
        float cs_it = m + __shfl_xor(m, 4, 16);
        cs_it += __shfl_xor(cs_it, 8, 16);
        m *= fast_rcp(cs_it + hc_sinkhorn_eps);
    }
    comb_out[int64_t(t) * 16 + sub] = m;
}

template<int F32_ADD_MODE, int FN_CTAS>
__global__ __launch_bounds__(256, 1)
void xgmi_ar_mhc_mfma_prenorm_v5_kernel(
    const uint4* __restrict__ in_bf16,
    float4*      __restrict__ in_f32_zero,
    uint4*       __restrict__ local_b0,
    uint4*       __restrict__ local_b1,
    uint4*       __restrict__ local_b2,
    uint4*       __restrict__ peer0_b0,
    uint4*       __restrict__ peer1_b1,
    uint4*       __restrict__ peer2_b2,
    uint32_t*    __restrict__ local_flags,
    uint32_t*    __restrict__ peer0_flags,
    uint32_t*    __restrict__ peer1_flags,
    uint32_t*    __restrict__ peer2_flags,
    uint32_t*    __restrict__ cta_seq,
    int max_n8,
    const uint4* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight,
    uint4*       __restrict__ residual_out,
    uint4*       __restrict__ out,
    const float* __restrict__ fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float*       __restrict__ partial,
    uint32_t*    __restrict__ fn_seq,
    uint32_t*    __restrict__ sync_buf,
    float*       __restrict__ next_pre_out,
    float*       __restrict__ next_post_out,
    float*       __restrict__ next_comb_out,
    int T, float inv_H, float norm_eps,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    constexpr int H8 = 640;
    constexpr int K  = 20480;
    constexpr int K8 = K / 8;         // 2560
    constexpr int BK_WAVES = 4;
    constexpr int TOTAL_KB = K / 32;  // 640
    constexpr int KBS_PER_WAVE = TOTAL_KB / (FN_CTAS * BK_WAVES); // 2 for 80, 4 for 40
    constexpr int COLS_PER_WAVE = KBS_PER_WAVE * 32;              // 64 for 80, 128 for 40
    constexpr int F_STR = COLS_PER_WAVE + 1;                      // 65 or 129 (zero bank conflict!)
    constexpr int X_STR = 34;

    int cta  = blockIdx.x;
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;

    // Shared memory union: AR uses only 32B; FN preloads ALL fn into s_fn during xGMI wait!
    __shared__ union {
        struct {
            float    s_fn[BK_WAVES][24][F_STR];
            uint16_t s_x[BK_WAVES][16][X_STR];
        } comp;
        struct {
            float s_mix[BK_WAVES][16][24];
            float s_sq[BK_WAVES][16];
            float s_tot[16][25];
        } red;
    } smem;

    if (cta < T) {
        // =================================================================
        // ROLE A: AR + mHC POST + COLLAPSE + RMSNORM CTA
        // =================================================================
        int t = cta;
        __shared__ uint32_t s_seq;
        if (tid == 0) {
            s_seq = cta_seq[t] + 1;
            cta_seq[t] = s_seq;
        }
        __syncthreads();
        uint32_t seq = s_seq;
        int slot = seq & (NSLOTS - 1);
        int off_slot = slot * max_n8;
        int base_e = t * H8;
        int f_off0 = (slot * 3 + 0) * MAX_CTAS + t;
        int f_off1 = (slot * 3 + 1) * MAX_CTAS + t;
        int f_off2 = (slot * 3 + 2) * MAX_CTAS + t;

        uint4 v[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                int eidx = base_e + c8;
                if constexpr (F32_ADD_MODE == 0) {
                    v[j] = in_bf16[eidx];
                } else {
                    int fidx = eidx * 2;
                    float4 f0 = in_f32_zero[fidx];
                    float4 f1 = in_f32_zero[fidx + 1];
                    in_f32_zero[fidx]     = {0.f, 0.f, 0.f, 0.f};
                    in_f32_zero[fidx + 1] = {0.f, 0.f, 0.f, 0.f};
                    uint4 cv = {
                        f32x2_to_bf16x2_rne(f0.x, f0.y),
                        f32x2_to_bf16x2_rne(f0.z, f0.w),
                        f32x2_to_bf16x2_rne(f1.x, f1.y),
                        f32x2_to_bf16x2_rne(f1.z, f1.w),
                    };
                    if (in_bf16 != nullptr) cv = add_bf16x8(cv, in_bf16[eidx]);
                    v[j] = cv;
                }
                peer0_b0[off_slot + eidx] = v[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                int eidx = base_e + c8;
                v[j] = add_bf16x8(v[j], local_b0[off_slot + eidx]);
                peer1_b1[off_slot + eidx] = v[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                int eidx = base_e + c8;
                v[j] = add_bf16x8(v[j], local_b1[off_slot + eidx]);
                peer2_b2[off_slot + eidx] = v[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }

        const float* pm = post_mix + int64_t(t) * 4;
        const float* cm = comb_mix + int64_t(t) * 16;
        const float* pr = pre_mix  + int64_t(t) * 4;
        float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
        float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
        float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
        float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
        float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
        float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];
        uint4 wv[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) wv[j] = norm_weight[c8];
        }
        if (tid == 0) {
            while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        const uint4* r_base = residual     + int64_t(t) * 4 * H8;
        uint4*       o_base = residual_out + int64_t(t) * 4 * H8;
        float x1_saved[3][8];
        float local_sq = 0.0f;

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                uint4 xv = add_bf16x8(v[j], local_b2[off_slot + base_e + c8]);
                uint4 r0 = r_base[0 * H8 + c8];
                uint4 r1 = r_base[1 * H8 + c8];
                uint4 r2 = r_base[2 * H8 + c8];
                uint4 r3 = r_base[3 * H8 + c8];
                const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&r0);
                const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&r1);
                const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&r2);
                const uint16_t* a3 = reinterpret_cast<const uint16_t*>(&r3);
                const uint16_t* ax = reinterpret_cast<const uint16_t*>(&xv);
                uint16_t g0[8], g1[8], g2[8], g3[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float f0 = bf16_to_f32(a0[k]), f1 = bf16_to_f32(a1[k]);
                    float f2 = bf16_to_f32(a2[k]), f3 = bf16_to_f32(a3[k]);
                    float xt = bf16_to_f32(ax[k]);
                    uint16_t b0 = f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
                    uint16_t b1 = f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
                    uint16_t b2 = f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
                    uint16_t b3 = f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
                    g0[k] = b0; g1[k] = b1; g2[k] = b2; g3[k] = b3;
                    float col = pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1) + pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3);
                    float col_f = bf16_to_f32(f32_to_bf16_rne(col));
                    x1_saved[j][k] = col_f;
                    local_sq += col_f * col_f;
                }
                o_base[0 * H8 + c8] = *reinterpret_cast<const uint4*>(g0);
                o_base[1 * H8 + c8] = *reinterpret_cast<const uint4*>(g1);
                o_base[2 * H8 + c8] = *reinterpret_cast<const uint4*>(g2);
                o_base[3 * H8 + c8] = *reinterpret_cast<const uint4*>(g3);
            }
        }

        // Flush residual_out to L2 and wake FN-CTAs IMMEDIATELY!
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            uint32_t prev = __hip_atomic_fetch_add(&sync_buf[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(T)) {
                __hip_atomic_store(&sync_buf[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(&sync_buf[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        float wsum = warp_sum_dpp(local_sq);
        __shared__ float s_sq4[4];
        if (lane == 0) s_sq4[wave] = wsum;
        __syncthreads();
        float tot_sq = s_sq4[0] + s_sq4[1] + s_sq4[2] + s_sq4[3];
        float rstd = rsqrtf(tot_sq * inv_H + norm_eps);

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                const uint16_t* aw = reinterpret_cast<const uint16_t*>(&wv[j]);
                uint32_t out_w[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float v0 = (x1_saved[j][2 * k]     * rstd) * bf16_to_f32(aw[2 * k]);
                    float v1 = (x1_saved[j][2 * k + 1] * rstd) * bf16_to_f32(aw[2 * k + 1]);
                    out_w[k] = f32x2_to_bf16x2_rne(v0, v1);
                }
                out[base_e + c8] = { out_w[0], out_w[1], out_w[2], out_w[3] };
            }
        }
        return;
    }

    // =====================================================================
    // ROLE B: LDS-PRELOADED MFMA mHC PRENORM + SINKHORN CTA!
    // =====================================================================
    int sp = cta - T;
    int wk = wave;
    int my_sp = sp * BK_WAVES + wk;
    int kb_lo = my_sp * KBS_PER_WAVE;
    int k0_wave = kb_lo * 32;

    __shared__ uint32_t s_my_seq;
    if (tid == 0) {
        s_my_seq = fn_seq[sp] + 1;
        fn_seq[sp] = s_my_seq;
    }

    // PRELOAD ALL 24 x COLS_PER_WAVE floats of fn directly into LDS during the 21us xGMI wait!
    // 100% coalesced float4 loads: 24 * (COLS_PER_WAVE/4) float4s per wave!
    constexpr int F4_PER_ROW = COLS_PER_WAVE / 4; // 16 for 80, 32 for 40
    constexpr int TOT_F4 = 24 * F4_PER_ROW;       // 384 for 80 (6/lane), 768 for 40 (12/lane)
    #pragma unroll
    for (int idx = lane; idx < TOT_F4; idx += 64) {
        int fr = idx / F4_PER_ROW;
        int fc4 = idx - fr * F4_PER_ROW;
        *reinterpret_cast<float4*>(&smem.comp.s_fn[wk][fr][fc4 * 4]) =
            *reinterpret_cast<const float4*>(fn + int64_t(fr) * K + k0_wave + fc4 * 4);
    }

    __syncthreads();
    uint32_t my_seq = s_my_seq;
    if (tid == 0) {
        while (__hip_atomic_load(&sync_buf[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < my_seq) {}
    }
    __syncthreads();
    asm volatile("buffer_wbinvl1_vol" ::: "memory");

    // Fast MFMA loop over ONLY KBS_PER_WAVE (2 or 4!) K-blocks with fn ALREADY IN LDS!
    int rx = lane >> 2; // 0..15
    int cx = lane & 3;  // 0..3
    int lcol = lane & 15;
    int lgrp = lane >> 4;
    bool row_ok = (rx < T);
    const uint4* x_row = residual_out + int64_t(row_ok ? rx : 0) * K8;

    Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
    float loc_sq = 0.0f;

    #pragma unroll
    for (int ki = 0; ki < KBS_PER_WAVE; ++ki) {
        int kb = kb_lo + ki;
        uint4 xv = row_ok ? x_row[kb * 4 + cx] : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&smem.comp.s_x[wk][rx][cx * 8]) = xv;
        uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float f0 = bf16_to_f32(ws[u] & 0xFFFFu);
            float f1 = bf16_to_f32(ws[u] >> 16);
            loc_sq = fmaf(f0, f0, fmaf(f1, f1, loc_sq));
        }
        // Wave-local LDS write -> read within same wave (zero __syncthreads needed across waves! Just wave fence)
        __builtin_amdgcn_s_waitcnt(0);
        int f_off = ki * 32;
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 4) {
            float a_val  = bf16_to_f32(smem.comp.s_x[wk][lcol][kk + lgrp]);
            float b0_val = smem.comp.s_fn[wk][lcol][f_off + kk + lgrp];
            float b1_val = (lcol < 8) ? smem.comp.s_fn[wk][16 + lcol][f_off + kk + lgrp] : 0.0f;
            acc0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a_val, b0_val, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a_val, b1_val, acc1, 0, 0, 0);
        }
    }

    loc_sq += __shfl_xor(loc_sq, 1);
    loc_sq += __shfl_xor(loc_sq, 2);

    // Barrier before reusing smem union for reduction!
    __syncthreads();
    if (cx == 0) smem.red.s_sq[wk][rx] = loc_sq;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = lgrp * 4 + i;
        smem.red.s_mix[wk][r][lcol] = acc0[i];
        if (lcol < 8) smem.red.s_mix[wk][r][16 + lcol] = acc1[i];
    }
    __syncthreads();

    int T25 = T * 25;
    int p_base = sp * T25;
    for (int idx = tid; idx < T25; idx += 256) {
        int t = idx / 25;
        int c = idx - t * 25;
        float s = 0.0f;
        if (c < 24) {
            s = smem.red.s_mix[0][t][c] + smem.red.s_mix[1][t][c] + smem.red.s_mix[2][t][c] + smem.red.s_mix[3][t][c];
        } else {
            s = smem.red.s_sq[0][t] + smem.red.s_sq[1][t] + smem.red.s_sq[2][t] + smem.red.s_sq[3][t];
        }
        partial[p_base + idx] = s;
    }

    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(&sync_buf[2], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(FN_CTAS)) {
            __hip_atomic_store(&sync_buf[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    for (int idx = tid; idx < T25; idx += 256) {
        float sum = partial[idx];
        #pragma unroll
        for (int g = 1; g < FN_CTAS; ++g) sum += partial[g * T25 + idx];
        int t = idx / 25;
        int c = idx - t * 25;
        smem.red.s_tot[t][c] = sum;
    }
    __syncthreads();

    int tok = tid >> 4;
    int sub = tid & 15;
    if (tok < T) {
        sinkhorn_16lane(
            smem.red.s_tot[tok], smem.red.s_tot[tok][24], hc_scale, hc_base,
            next_pre_out, next_post_out, next_comb_out, tok, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
        );
    }
}

} // namespace v5_mfma_ar

extern "C" {
void run_xgmi_ar_mhc_mfma_prenorm_v5(
    const void* in_bf16, void* in_f32_zero, int f32_add_mode,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int max_elems,
    const void* residual, const float* post_mix, const float* comb_mix, const float* pre_mix,
    const void* norm_weight, void* residual_out, void* out,
    const float* fn, const float* hc_scale, const float* hc_base,
    float* partial, uint32_t* fn_seq, uint32_t* sync_buf,
    float* next_pre_out, float* next_post_out, float* next_comb_out,
    int T, int H, int fn_ctas, float norm_eps,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat,
    hipStream_t stream
) {
    if (T <= 0 || T > 16 || H != 5120) return;
    int max_n8 = max_elems / 8;
    float inv_H = 1.0f / float(H);
    float inv_rms = 1.0f / 20480.0f;
    #define LM(FM, FC) \
        hipLaunchKernelGGL((v5_mfma_ar::xgmi_ar_mhc_mfma_prenorm_v5_kernel<FM, FC>), dim3(T + FC), dim3(256), 0, stream, \
            (const uint4*)in_bf16, (float4*)in_f32_zero, \
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2, \
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2, \
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags, \
            (uint32_t*)cta_seq, max_n8, \
            (const uint4*)residual, post_mix, comb_mix, pre_mix, \
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, \
            fn, hc_scale, hc_base, partial, fn_seq, sync_buf, \
            next_pre_out, next_post_out, next_comb_out, \
            T, inv_H, norm_eps, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat)
    if (f32_add_mode) {
        if (fn_ctas <= 40) LM(1, 40);
        else               LM(1, 80);
    } else {
        if (fn_ctas <= 40) LM(0, 40);
        else               LM(0, 80);
    }
    #undef LM
}
}
