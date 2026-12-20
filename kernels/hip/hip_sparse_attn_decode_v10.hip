#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 10C v3: 1x GLOBAL LOAD + 1x ds_write_b128 + 8-WAVE CDNA2 MFMA SPARSE DECODE ATTN!
//   - Each wave loads 2 keys (8 waves = 16 keys/block) with ONLY 1 vector load per key:
//       * lanes 0..55 (7 groups x 8 lanes): 1x uint2 (8 FP8 bytes) -> v_pk_mul_f32 -> 1x uint4 ds_write_b128!
//       * lanes 56..63 (8 lanes):           1x uint4 (8 BF16 RoPE) -> 1x uint4 ds_write_b128!
//   - ZERO compute_valid_mask 16-load loop (reuses pk.ok via LDS bitmask!)
//   - Q @ K^T: 4x v_mfma_f32_16x16x16bf16_1k per wave (64 cycles!)
//   - Softmax: 1 head per wave (8 waves = 8 heads, 16-lane DPP!)
//   - P @ V:   4x v_mfma_f32_16x16x16bf16_1k per wave (64 cycles!)
// =========================================================================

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
__device__ __forceinline__ float hw_exp2(float x) {
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
__device__ __forceinline__ float fast_rcp(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}
// Vectorized 4x FP8 E4M3 * E8M0 scale -> 4x BF16 (2x uint32) via v_pk_mul_f32 + v_perm_b32!
__device__ __forceinline__ uint2 decode4_fp8_scaled_pkmul(uint32_t w, float sc_2p120) {
    uint32_t b0 = w & 0xFFu;
    uint32_t b1 = (w >> 8) & 0xFFu;
    uint32_t b2 = (w >> 16) & 0xFFu;
    uint32_t b3 = w >> 24;
    uint32_t f0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : (((b0 & 0x80u) << 24) | ((b0 & 0x7Fu) << 20));
    uint32_t f1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : (((b1 & 0x80u) << 24) | ((b1 & 0x7Fu) << 20));
    uint32_t f2 = ((b2 & 0x7Fu) == 0x7Fu) ? 0u : (((b2 & 0x80u) << 24) | ((b2 & 0x7Fu) << 20));
    uint32_t f3 = ((b3 & 0x7Fu) == 0x7Fu) ? 0u : (((b3 & 0x80u) << 24) | ((b3 & 0x7Fu) << 20));
    Float2 v01 = { __builtin_bit_cast(float, f0), __builtin_bit_cast(float, f1) };
    Float2 v23 = { __builtin_bit_cast(float, f2), __builtin_bit_cast(float, f3) };
    Float2 s2  = { sc_2p120, sc_2p120 };
    v01 *= s2;
    v23 *= s2;
    uint2 u01 = __builtin_bit_cast(uint2, v01);
    uint2 u23 = __builtin_bit_cast(uint2, v23);
    return { __builtin_amdgcn_perm(u01.y, u01.x, 0x07060302u),
             __builtin_amdgcn_perm(u23.y, u23.x, 0x07060302u) };
}
__device__ __forceinline__ float grp16_max(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true)));
    vi = __builtin_bit_cast(uint32_t, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true)));
    vi = __builtin_bit_cast(uint32_t, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F)));
    vi = __builtin_bit_cast(uint32_t, v);
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F)));
    return v;
}
__device__ __forceinline__ float grp16_sum(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F));
    return v;
}

struct Prefetched2KeysVec {
    uint4    raw[2];   // lanes 0..55 use .x,.y (8 FP8 bytes); lanes 56..63 use .x,.y,.z,.w (8 BF16 RoPE)
    uint8_t  eb[2];    // single E8M0 scale byte for this lane's group g = lane>>3!
    uint8_t  ok[2];
};

__device__ __forceinline__ void prefetch_2_keys_vec(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    int seg_start, int ks, int seg_hi, int wave, int lane,
    Prefetched2KeysVec& pk
) {
    bool is_rope = (lane >= 56);
    int g = lane >> 3;
    int fp8_off  = lane * 8;                    // 0..440 (56 lanes x 8B = 448B!)
    int rope_off = 448 + (lane - 56) * 16;      // 448..560 (8 lanes x 16B = 128B!)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int k_pos = ks + wave * 2 + j;
        int slot = (k_pos < seg_hi) ? indices[seg_start + k_pos] : -1;
        bool ok = (k_pos < seg_hi && slot >= 0 && slot < num_rows);
        pk.ok[j] = ok ? 1 : 0;
        if (ok) {
            int blk = (block_size == 64) ? (slot >> 6) : (slot / block_size);
            int pos = (block_size == 64) ? (slot & 63) : (slot - blk * block_size);
            const uint8_t* blk_ptr  = cache + int64_t(blk) * cache_stride0;
            const uint8_t* tok_data = blk_ptr + pos * 576;
            if (!is_rope) {
                uint2 u = *reinterpret_cast<const uint2*>(tok_data + fp8_off);
                pk.raw[j] = {u.x, u.y, 0u, 0u};
                pk.eb[j]  = blk_ptr[block_size * 576 + pos * 8 + g];
            } else {
                pk.raw[j] = *reinterpret_cast<const uint4*>(tok_data + rope_off);
                pk.eb[j]  = 0;
            }
        }
    }
}

__device__ __forceinline__ void decode_2_keys_vec_to_lds(
    const Prefetched2KeysVec& pk, uint16_t s_kv[16][520], uint8_t s_ok[16], int wave, int lane
) {
    constexpr float F_2P120 = 1.3292279957849158729038070602803e36f;
    bool is_rope = (lane >= 56);
    int d_off = lane * 8; // 0..504 (64 lanes x 8 BF16s = 512 dims, 16-byte aligned!)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int k_idx = wave * 2 + j;
        if (lane == 0) s_ok[k_idx] = pk.ok[j];
        uint4 out_u4 = {0u, 0u, 0u, 0u};
        if (pk.ok[j]) {
            if (!is_rope) {
                uint8_t eb = pk.eb[j];
                float sc = (eb == 0) ? 0.0f : (__builtin_bit_cast(float, uint32_t(eb) << 23) * F_2P120);
                uint2 lo = decode4_fp8_scaled_pkmul(pk.raw[j].x, sc);
                uint2 hi = decode4_fp8_scaled_pkmul(pk.raw[j].y, sc);
                out_u4 = {lo.x, lo.y, hi.x, hi.y};
            } else {
                uint4 rv = pk.raw[j];
                auto fix2 = [](uint32_t u) -> uint32_t {
                    uint32_t lo = u & 0xFFFFu;
                    uint32_t hi = u >> 16;
                    if ((lo & 0x7FFFu) > 0x7F80u) lo = 0u;
                    if ((hi & 0x7FFFu) > 0x7F80u) hi = 0u;
                    return lo | (hi << 16);
                };
                out_u4 = { fix2(rv.x), fix2(rv.y), fix2(rv.z), fix2(rv.w) };
            }
        }
        *reinterpret_cast<uint4*>(&s_kv[k_idx][d_off]) = out_u4;
    }
}

__device__ __forceinline__ void process_16_keys_8w_mfma(
    const uint16_t s_kv[16][520],
    const uint8_t  s_ok[16],
    float s_qk[8][8][16],
    uint16_t s_p[8][20],
    float s_ml[8][3],
    const Bf16x4 q_reg[4],
    float scale_log2e,
    int wave, int lane,
    Float4 acc[4]
) {
    constexpr float NEG_INF = -3.4028234663852886e38f;
    int lcol = lane & 15;
    int lgrp = lane >> 4;
    int d_base = wave * 64;

    // 1. Q @ K^T: ONLY 4 MFMAs per wave (64 cycles)!
    Float4 qk = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        Bf16x4 k_reg = *reinterpret_cast<const Bf16x4*>(&s_kv[lcol][d_base + ks * 16 + lgrp * 4]);
        qk = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[ks], k_reg, qk, 0, 0, 0);
    }
    if (lgrp < 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_qk[wave][lgrp * 4 + i][lcol] = qk[i];
        }
    }
    __syncthreads();

    // 2. Softmax: 1 head per wave (wave == h)! Lanes 0..15 process keys 0..15!
    if (lane < 16) {
        int h = wave;
        int k = lane;
        bool ok = (s_ok[k] != 0);
        float dot = NEG_INF;
        if (ok) {
            float sum = s_qk[0][h][k] + s_qk[1][h][k] + s_qk[2][h][k] + s_qk[3][h][k]
                      + s_qk[4][h][k] + s_qk[5][h][k] + s_qk[6][h][k] + s_qk[7][h][k];
            dot = sum * scale_log2e;
        }
        float m_blk = grp16_max(dot);
        float m_old = s_ml[h][0];
        float m_new = fmaxf(m_old, m_blk);
        float alpha = (m_blk == NEG_INF) ? 1.0f : ((m_old == NEG_INF) ? 0.0f : hw_exp2(m_old - m_new));
        float pval  = (m_blk == NEG_INF || !ok) ? 0.0f : hw_exp2(dot - m_new);
        float l_blk = grp16_sum(pval);
        s_p[h][k] = f32_to_bf16_rne(pval);
        if (k == 0) {
            s_ml[h][0] = m_new;
            s_ml[h][1] = s_ml[h][1] * alpha + l_blk;
            s_ml[h][2] = alpha;
        }
    }
    __syncthreads();

    // 3. Rescale acc[0..3]
    if (lgrp < 2) {
        float a0 = s_ml[lgrp * 4 + 0][2];
        float a1 = s_ml[lgrp * 4 + 1][2];
        float a2 = s_ml[lgrp * 4 + 2][2];
        float a3 = s_ml[lgrp * 4 + 3][2];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt][0] *= a0;
            acc[dt][1] *= a1;
            acc[dt][2] *= a2;
            acc[dt][3] *= a3;
        }
    }

    // 4. P @ V: ONLY 4 MFMAs per wave (64 cycles)!
    Bf16x4 p_reg = {0, 0, 0, 0};
    if (lcol < 8) {
        p_reg = *reinterpret_cast<const Bf16x4*>(&s_p[lcol][lgrp * 4]);
    }
    int k0 = lgrp * 4;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        int d = d_base + dt * 16 + lcol;
        Bf16x4 v_reg = {
            (short)s_kv[k0 + 0][d],
            (short)s_kv[k0 + 1][d],
            (short)s_kv[k0 + 2][d],
            (short)s_kv[k0 + 3][d],
        };
        acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_reg, v_reg, acc[dt], 0, 0, 0);
    }
}

template<bool FUSE_INV_ROPE>
__device__ __forceinline__ void finalize_8w_store(
    const Float4 acc[4], const float s_inv_l[8],
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cos_sin_ptr, int64_t cs_stride,
    uint32_t* __restrict__ out_u32,
    int64_t out_stride0_u32, int64_t out_stride1_u32,
    int q_idx, int wave, int lane
) {
    int lcol = lane & 15;
    int lgrp = lane >> 4;
    if (lgrp >= 2) return;

    int d_base = wave * 64;
    int64_t pos = (FUSE_INV_ROPE && wave == 7) ? pos_ptr[q_idx] : 0;
    const float* cs_row = (FUSE_INV_ROPE && wave == 7) ? (cos_sin_ptr + pos * cs_stride) : nullptr;
    bool is_even = (lcol & 1) == 0;

    float il[4] = { s_inv_l[lgrp*4+0], s_inv_l[lgrp*4+1], s_inv_l[lgrp*4+2], s_inv_l[lgrp*4+3] };

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        int d = d_base + dt * 16 + lcol;
        int d2 = d >> 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int h = lgrp * 4 + i;
            float val = acc[dt][i] * il[i];
            uint32_t vi = __builtin_bit_cast(uint32_t, val);
            float nbr = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true));
            if (is_even) {
                float e = val;
                float o = nbr;
                if constexpr (FUSE_INV_ROPE) {
                    if (wave == 7) {
                        int pair = (d - 448) >> 1;
                        float c = cs_row[pair];
                        float s = cs_row[32 + pair];
                        float e_rot = e * c + o * s;
                        float o_rot = o * c - e * s;
                        e = e_rot;
                        o = o_rot;
                    }
                }
                out_u32[int64_t(q_idx) * out_stride0_u32 + int64_t(h) * out_stride1_u32 + d2] = f32x2_to_bf16x2_rne(e, o);
            }
        }
    }
}

template<int NUM_SPLITS, bool HAS_EXTRA, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512, 2)
void sparse_attn_decode_mfma_8w_coop_v10_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t*  __restrict__ main_cache,
    const int32_t*  __restrict__ main_indices,
    const int32_t*  __restrict__ main_indptr,
    const uint8_t*  __restrict__ extra_cache,
    const int32_t*  __restrict__ extra_indices,
    const int32_t*  __restrict__ extra_indptr,
    const float*    __restrict__ attn_sink,
    const int64_t*  __restrict__ pos_ptr,
    const float*    __restrict__ cos_sin_ptr,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    float*          __restrict__ part_acc,
    uint32_t*       __restrict__ done_cnt,
    uint32_t*       __restrict__ out_u32,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int64_t out_stride0_u32, int64_t out_stride1_u32, int64_t cs_stride,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale, int has_sink
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    constexpr float NEG_INF = -3.4028234663852886e38f;

    int q_idx = blockIdx.x;
    int sp    = blockIdx.y;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;
    int lcol  = lane & 15;
    int lgrp  = lane >> 4;
    int d_base = wave * 64;

    __shared__ alignas(16) uint16_t s_kv[16][520]; // stride 520 bf16 = 1040B (16B aligned + 0 bank conflict!)
    __shared__ uint8_t  s_ok[16];
    __shared__ float    s_qk[8][8][16];
    __shared__ uint16_t s_p[8][20];
    __shared__ float    s_ml[8][3];
    __shared__ float    s_inv_l[8];

    if (tid < 8) {
        s_ml[tid][0] = NEG_INF;
        s_ml[tid][1] = 0.0f;
        s_ml[tid][2] = 1.0f;
    }

    Bf16x4 q_reg[4];
    if (lcol < 8) {
        const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride0 + int64_t(lcol) * q_stride1 + d_base;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            q_reg[ks] = *reinterpret_cast<const Bf16x4*>(q_row + ks * 16 + lgrp * 4);
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) q_reg[ks] = {0, 0, 0, 0};
    }

    Float4 acc[4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    float scale_log2e = scale * LOG2E;
    __syncthreads();

    int m_start = main_indptr[q_idx];
    int m_end   = main_indptr[q_idx + 1];
    int m_len   = m_end - m_start;
    int m_lo    = (NUM_SPLITS == 1) ? 0 : ((sp * m_len) / NUM_SPLITS);
    int m_hi    = (NUM_SPLITS == 1) ? m_len : (((sp + 1) * m_len) / NUM_SPLITS);

    if (m_lo < m_hi) {
        Prefetched2KeysVec pk;
        prefetch_2_keys_vec(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                            main_indices, m_start, m_lo, m_hi, wave, lane, pk);
        for (int ks = m_lo; ks < m_hi; ks += 16) {
            decode_2_keys_vec_to_lds(pk, s_kv, s_ok, wave, lane);
            __syncthreads();
            if (ks + 16 < m_hi) {
                prefetch_2_keys_vec(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                                    main_indices, m_start, ks + 16, m_hi, wave, lane, pk);
            }
            process_16_keys_8w_mfma(s_kv, s_ok, s_qk, s_p, s_ml, q_reg, scale_log2e, wave, lane, acc);
            __syncthreads();
        }
    }

    if constexpr (HAS_EXTRA) {
        int e_start = extra_indptr[q_idx];
        int e_end   = extra_indptr[q_idx + 1];
        int e_len   = e_end - e_start;
        int e_lo    = (NUM_SPLITS == 1) ? 0 : ((sp * e_len) / NUM_SPLITS);
        int e_hi    = (NUM_SPLITS == 1) ? e_len : (((sp + 1) * e_len) / NUM_SPLITS);
        if (e_lo < e_hi) {
            Prefetched2KeysVec pk;
            prefetch_2_keys_vec(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                extra_indices, e_start, e_lo, e_hi, wave, lane, pk);
            for (int ks = e_lo; ks < e_hi; ks += 16) {
                decode_2_keys_vec_to_lds(pk, s_kv, s_ok, wave, lane);
                __syncthreads();
                if (ks + 16 < e_hi) {
                    prefetch_2_keys_vec(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                        extra_indices, e_start, ks + 16, e_hi, wave, lane, pk);
                }
                process_16_keys_8w_mfma(s_kv, s_ok, s_qk, s_p, s_ml, q_reg, scale_log2e, wave, lane, acc);
                __syncthreads();
            }
        }
    }

    if constexpr (NUM_SPLITS == 1) {
        if (tid < 8) {
            float m_nat = (s_ml[tid][1] > 0.0f) ? (s_ml[tid][0] * LN2) : NEG_INF;
            float sink_v = has_sink ? attn_sink[tid] : NEG_INF;
            float m_max = has_sink ? fmaxf(m_nat, sink_v) : m_nat;
            float w_main = (s_ml[tid][1] > 0.0f) ? hw_exp2((m_nat - m_max) * LOG2E) : 0.0f;
            float l_tot  = s_ml[tid][1] * w_main + (has_sink ? hw_exp2((sink_v - m_max) * LOG2E) : 0.0f);
            s_inv_l[tid] = (l_tot > 0.0f) ? (w_main * fast_rcp(fmaxf(l_tot, 1.0e-30f))) : 0.0f;
        }
        __syncthreads();
        finalize_8w_store<FUSE_INV_ROPE>(
            acc, s_inv_l, pos_ptr, cos_sin_ptr, cs_stride,
            out_u32, out_stride0_u32, out_stride1_u32, q_idx, wave, lane
        );
        return;
    }

    if (tid < 8) {
        int pm_idx = (q_idx * 8 + tid) * NUM_SPLITS + sp;
        part_m[pm_idx] = (s_ml[tid][1] > 0.0f) ? (s_ml[tid][0] * LN2) : NEG_INF;
        part_l[pm_idx] = s_ml[tid][1];
    }
    if (lgrp < 2) {
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int d = d_base + dt * 16 + lcol;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int h = lgrp * 4 + i;
                int pm_idx = (q_idx * 8 + h) * NUM_SPLITS + sp;
                part_acc[int64_t(pm_idx) * 512 + d] = acc[dt][i];
            }
        }
    }

    __syncthreads();
    __threadfence();
    int* s_is_last = reinterpret_cast<int*>(s_kv);
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(&done_cnt[q_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(NUM_SPLITS)) {
            __hip_atomic_store(&done_cnt[q_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last[0] = 1;
        } else {
            s_is_last[0] = 0;
        }
    }
    __syncthreads();
    if (!s_is_last[0]) return;

    asm volatile("buffer_wbinvl1_vol" ::: "memory");

    if (lane == 0) {
        int h = wave;
        int base_sp = (q_idx * 8 + h) * NUM_SPLITS;
        float m_max = has_sink ? attn_sink[h] : NEG_INF;
        float pm[NUM_SPLITS], pl[NUM_SPLITS];
        #pragma unroll
        for (int s = 0; s < NUM_SPLITS; ++s) {
            pm[s] = part_m[base_sp + s];
            pl[s] = part_l[base_sp + s];
            if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
        }
        float l_sum = has_sink ? hw_exp2((attn_sink[h] - m_max) * LOG2E) : 0.0f;
        #pragma unroll
        for (int s = 0; s < NUM_SPLITS; ++s) {
            float ws = (pl[s] > 0.0f) ? hw_exp2((pm[s] - m_max) * LOG2E) : 0.0f;
            s_qk[0][h][s] = ws;
            l_sum += pl[s] * ws;
        }
        s_inv_l[h] = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;
    }
    __syncthreads();

    Float4 tot[4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
    if (lgrp < 2) {
        #pragma unroll
        for (int s = 0; s < NUM_SPLITS; ++s) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int h = lgrp * 4 + i;
                float ws = s_qk[0][h][s];
                if (ws != 0.0f) {
                    const float* ps = part_acc + int64_t((q_idx * 8 + h) * NUM_SPLITS + s) * 512 + d_base;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        tot[dt][i] += ps[dt * 16 + lcol] * ws;
                    }
                }
            }
        }
    }

    finalize_8w_store<FUSE_INV_ROPE>(
        tot, s_inv_l, pos_ptr, cos_sin_ptr, cs_stride,
        out_u32, out_stride0_u32, out_stride1_u32, q_idx, wave, lane
    );
}

extern "C" {
void run_sparse_attn_decode_mfma_coop_v10(
    const void* q_ptr,
    const void* main_cache, const void* main_indices, const void* main_indptr,
    const void* extra_cache, const void* extra_indices, const void* extra_indptr,
    const void* attn_sink, const void* pos_ptr, const void* cos_sin_ptr,
    void* part_m, void* part_l, void* part_acc, void* done_cnt, void* out_ptr,
    int num_q, int num_splits,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int64_t out_stride0_bf16, int64_t out_stride1_bf16, int64_t cs_stride,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale, int has_extra, int has_sink, int fuse_inv_rope,
    hipStream_t stream
) {
    if (num_q <= 0) return;
    dim3 gr(num_q, num_splits);
    int64_t os0 = out_stride0_bf16 >> 1;
    int64_t os1 = out_stride1_bf16 >> 1;

    #define LA(SP, HE, FR) hipLaunchKernelGGL((sparse_attn_decode_mfma_8w_coop_v10_kernel<SP, HE, FR>), gr, dim3(512), 0, stream, \
        (const uint16_t*)q_ptr, \
        (const uint8_t*)main_cache, (const int32_t*)main_indices, (const int32_t*)main_indptr, \
        (const uint8_t*)extra_cache, (const int32_t*)extra_indices, (const int32_t*)extra_indptr, \
        (const float*)attn_sink, (const int64_t*)pos_ptr, (const float*)cos_sin_ptr, \
        (float*)part_m, (float*)part_l, (float*)part_acc, (uint32_t*)done_cnt, (uint32_t*)out_ptr, \
        q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, os0, os1, cs_stride, \
        main_num_rows, extra_num_rows, main_block_size, extra_block_size, scale, has_sink)

    #define DISP_SP(SP) do { \
        if (has_extra) { if (fuse_inv_rope) LA(SP, true, true); else LA(SP, true, false); } \
        else           { if (fuse_inv_rope) LA(SP, false, true); else LA(SP, false, false); } \
    } while (0)

    if (num_splits == 1)      DISP_SP(1);
    else if (num_splits == 2) DISP_SP(2);
    else if (num_splits == 4) DISP_SP(4);
    else if (num_splits == 8) DISP_SP(8);
    else                      DISP_SP(16);

    #undef DISP_SP
    #undef LA
}
}
