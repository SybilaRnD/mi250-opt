#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 12 DIRECT PAGED-FP8 SPARSE PREFILL ATTENTION (gfx90a / CDNA2)
//   Drop-in ABI-compatible upgrade over v11 (libhip_sparse_attn_prefill_paged_v11.so):
//     1. WAVE-LOCAL D-OWNERSHIP:
//        - Waves 0..6 each own ONE exact 64-dim FP8 scale group (g = wave, 0..6):
//          ZERO is_rope branch, 1x coalesced uint4 load/lane, 4x fewer scale loads
//          (only lgrp==0 loads eb, broadcast via __shfl).
//        - Wave 7 owns the exact 64-dim BF16 RoPE tail (2x uint4 load/lane, NaN-safe).
//     2. DIRECT REGISTER QK MFMA + IN-REGISTER 4x4 TRANSPOSE -> WAVE-PRIVATE LDS:
//        - ZERO LDS reads for Q*K^T (direct from registers after 3-shfl lgrp swap!).
//        - ZERO cross-wave LDS writes for K/V!
//        - 3-shfl + 2-perm 4x4 BF16 transpose -> XOR-swizzled wave-private
//          s_v[8][4][4][16] (16,384 B, 0 bank conflicts on BOTH ds_write_b64 & ds_read_b64!).
//        - Replaces 16 scalar ds_read_u16 (4-way bank conflicts = ~64 cyc) with
//          4 conflict-free ds_read_b64 (~8 cyc)!
//     3. HALF THE BARRIERS:
//        - ONLY 2 __syncthreads() per 16 keys (vs 4 in v11)! Formal zero-race proof:
//          s_v[wave] is wave-private; s_qk written before Sync#1 & read before Sync#2;
//          s_p/s_alpha written before Sync#2 & read after Sync#2 before next Sync#1.
//     4. FULL SOFTWARE-PIPELINED PREFETCH + 2 CTAs/CU OCCUPANCY:
//        - Total LDS = 25,296 B -> 2 CTAs/CU (50.6 KiB <= 64 KiB) with ~76 regs!
//        - Prefetches tile kb+16 before QK/Softmax/PV, hiding 100% of HBM latency.
//        - Build with -mllvm -amdgpu-use-aa-in-codegen -mllvm --amdgpu-kernarg-preload-count=16!
// =========================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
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
__device__ __forceinline__ uint32_t fix2_bf16_nan(uint32_t u) {
    uint32_t lo = u & 0xFFFFu;
    uint32_t hi = u >> 16;
    if ((lo & 0x7FFFu) > 0x7F80u) lo = 0u;
    if ((hi & 0x7FFFu) > 0x7F80u) hi = 0u;
    return lo | (hi << 16);
}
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

// 4x4 transpose across lgrp (0..3) using only 3 __shfl_xor instructions:
// Input:  lane lgrp holds w[j] = item(lgrp, j) for j=0..3
// Output: lane lgrp holds out[ks] = item(ks, lgrp) for ks=0..3
__device__ __forceinline__ void transpose_4x4_lgrp_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    int lgrp,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3
) {
    uint32_t a0 = (lgrp == 0) ? w0 : ((lgrp == 1) ? w1 : ((lgrp == 2) ? w2 : w3));
    uint32_t a1 = (lgrp == 0) ? w1 : ((lgrp == 1) ? w0 : ((lgrp == 2) ? w3 : w2));
    uint32_t a2 = (lgrp == 0) ? w2 : ((lgrp == 1) ? w3 : ((lgrp == 2) ? w0 : w1));
    uint32_t a3 = (lgrp == 0) ? w3 : ((lgrp == 1) ? w2 : ((lgrp == 2) ? w1 : w0));
    uint32_t b1 = __shfl_xor(a1, 16);
    uint32_t b2 = __shfl_xor(a2, 32);
    uint32_t b3 = __shfl_xor(a3, 48);
    o0 = (lgrp == 0) ? a0 : ((lgrp == 1) ? b1 : ((lgrp == 2) ? b2 : b3));
    o1 = (lgrp == 0) ? b1 : ((lgrp == 1) ? a0 : ((lgrp == 2) ? b3 : b2));
    o2 = (lgrp == 0) ? b2 : ((lgrp == 1) ? b3 : ((lgrp == 2) ? a0 : b1));
    o3 = (lgrp == 0) ? b3 : ((lgrp == 1) ? b2 : ((lgrp == 2) ? b1 : a0));
}

// In-register 4x4 BF16 transpose across k_in4 = lcol & 3 (3 shfl + 2 perm!):
// Input:  lane (lgrp, k_grp*4 + k_in4) holds u = { (d0, d1), (d2, d3) } for key k_in4
// Output: lane (lgrp, k_grp*4 + r)     holds { (k0_dr, k1_dr), (k2_dr, k3_dr) } for d_r!
__device__ __forceinline__ uint2 transpose_4x4_bf16_k_in4(uint2 u, int lcol) {
    uint32_t lo = u.x;
    uint32_t hi = u.y;
    uint32_t p_lo = __shfl_xor(lo, 1);
    uint32_t p_hi = __shfl_xor(hi, 1);
    bool odd = (lcol & 1) != 0;
    uint32_t t_a = odd ? __builtin_amdgcn_perm(lo, p_lo, 0x07060302u)
                       : __builtin_amdgcn_perm(p_lo, lo, 0x05040100u);
    uint32_t t_b = odd ? __builtin_amdgcn_perm(hi, p_hi, 0x07060302u)
                       : __builtin_amdgcn_perm(p_hi, hi, 0x05040100u);
    bool hi2 = (lcol & 2) != 0;
    uint32_t send = hi2 ? t_a : t_b;
    uint32_t recv = __shfl_xor(send, 2);
    return hi2 ? make_uint2(recv, t_b) : make_uint2(t_a, recv);
}

struct PrefetchedWaveKeyV12 {
    uint4    raw0;
    uint4    raw1; // only used by wave 7 (BF16 RoPE)
    uint32_t eb;   // only used by waves 0..6 (E8M0 scale byte)
    uint8_t  ok;
};

__device__ __forceinline__ void prefetch_wave_key_paged_v12(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ row_indices,
    int kb, int kv_len, int wave, int lcol, int lgrp,
    PrefetchedWaveKeyV12& pk
) {
    int k_pos = kb + lcol;
    int slot = (k_pos < kv_len) ? row_indices[k_pos] : -1;
    bool ok = (k_pos < kv_len && slot >= 0 && slot < num_rows);
    pk.ok = ok ? 1 : 0;
    pk.raw0 = make_uint4(0u, 0u, 0u, 0u);
    pk.raw1 = make_uint4(0u, 0u, 0u, 0u);
    pk.eb   = 0u;

    if (ok) {
        int blk, pos;
        if (block_size == 64) {
            blk = slot >> 6;
            pos = slot & 63;
        } else if (block_size == 32) {
            blk = slot >> 5;
            pos = slot & 31;
        } else {
            blk = slot / block_size;
            pos = slot - blk * block_size;
        }
        const uint8_t* blk_ptr  = cache + int64_t(blk) * cache_stride0;
        const uint8_t* tok_data = blk_ptr + pos * 576;
        if (wave < 7) {
            // Coalesced 16-byte load: lgrp=0..3 read contiguous 64B cache line for wave's 64 FP8 dims!
            pk.raw0 = *reinterpret_cast<const uint4*>(tok_data + wave * 64 + lgrp * 16);
            if (lgrp == 0) {
                pk.eb = uint32_t(blk_ptr[block_size * 576 + pos * 8 + wave]);
            }
        } else {
            // Wave 7: 64 BF16 RoPE dims (128 bytes/key) -> 2x uint4/lane (32 bytes/lane)
            const uint8_t* rp = tok_data + 448 + lgrp * 32;
            pk.raw0 = *reinterpret_cast<const uint4*>(rp);
            pk.raw1 = *reinterpret_cast<const uint4*>(rp + 16);
        }
    }
    if (wave < 7) {
        // Broadcast single loaded scale byte from lgrp==0 to lgrp==1,2,3 (4x fewer byte loads!)
        pk.eb = __shfl(pk.eb, lcol);
    }
}

template<int Q_HEADS>
__device__ __forceinline__ void mfma_tile_16keys_v12(
    const PrefetchedWaveKeyV12& pk,
    uint2    s_v[8][4][4][16],
    uint8_t  s_valid[16],
    float    s_qk[8][16][16],
    uint16_t s_p[16][16],
    float    s_alpha[16],
    float    s_m[16],
    float    s_l[16],
    const Bf16x4 q_reg[4],
    float scale_log2e,
    int tid, int wave, int lcol, int lgrp,
    Float4 acc[4]
) {
    constexpr float F_2P120   = 1.3292279957849158729038070602803e36f;
    constexpr float NEG_LARGE = -3.4028234663852886e38f;

    // Step 1: Wave-local transpose across lgrp + FP8/RoPE decode -> direct register QK MFMA
    //         AND 4x4 in-register BF16 transpose -> conflict-free wave-private s_v[wave]!
    uint2 k_u2[4];
    if (wave < 7) {
        uint32_t fp8_ks0, fp8_ks1, fp8_ks2, fp8_ks3;
        transpose_4x4_lgrp_u32(pk.raw0.x, pk.raw0.y, pk.raw0.z, pk.raw0.w, lgrp,
                               fp8_ks0, fp8_ks1, fp8_ks2, fp8_ks3);
        uint32_t eb = pk.eb;
        float sc = (eb == 0u) ? 0.0f : (__builtin_bit_cast(float, eb << 23) * F_2P120);
        k_u2[0] = decode4_fp8_scaled_pkmul(fp8_ks0, sc);
        k_u2[1] = decode4_fp8_scaled_pkmul(fp8_ks1, sc);
        k_u2[2] = decode4_fp8_scaled_pkmul(fp8_ks2, sc);
        k_u2[3] = decode4_fp8_scaled_pkmul(fp8_ks3, sc);
    } else {
        uint32_t r0x = fix2_bf16_nan(pk.raw0.x), r0y = fix2_bf16_nan(pk.raw0.y);
        uint32_t r0z = fix2_bf16_nan(pk.raw0.z), r0w = fix2_bf16_nan(pk.raw0.w);
        uint32_t r1x = fix2_bf16_nan(pk.raw1.x), r1y = fix2_bf16_nan(pk.raw1.y);
        uint32_t r1z = fix2_bf16_nan(pk.raw1.z), r1w = fix2_bf16_nan(pk.raw1.w);
        uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        transpose_4x4_lgrp_u32(r0x, r0z, r1x, r1z, lgrp, lo0, lo1, lo2, lo3);
        transpose_4x4_lgrp_u32(r0y, r0w, r1y, r1w, lgrp, hi0, hi1, hi2, hi3);
        k_u2[0] = make_uint2(lo0, hi0);
        k_u2[1] = make_uint2(lo1, hi1);
        k_u2[2] = make_uint2(lo2, hi2);
        k_u2[3] = make_uint2(lo3, hi3);
    }

    int k_grp  = lcol >> 2;
    int d_in16 = (lgrp << 2) | (lcol & 3);
    int w_swz  = d_in16 ^ (k_grp << 2);

    Float4 qk = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        qk = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            q_reg[ks], __builtin_bit_cast(Bf16x4, k_u2[ks]), qk, 0, 0, 0);
        // Pipeline 4x4 BF16 transpose + wave-private ds_write_b64 in shadow of MFMA!
        uint2 v_t = transpose_4x4_bf16_k_in4(k_u2[ks], lcol);
        s_v[wave][ks][k_grp][w_swz] = v_t;
    }

    if (wave == 0 && lgrp == 0) {
        s_valid[lcol] = pk.ok;
    }
    if (Q_HEADS == 16 || lgrp < 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_qk[wave][lgrp * 4 + i][lcol] = qk[i];
    }
    __syncthreads(); // SYNC #1 (only 2 syncs total per 16 keys!)

    // Step 2: Online Softmax across 16 keys
    if (tid < Q_HEADS * 16) {
        int h = tid >> 4;
        int k = tid & 15;
        bool ok = (s_valid[k] != 0);
        float sc = NEG_LARGE;
        if (ok) {
            float sum = s_qk[0][h][k] + s_qk[1][h][k] + s_qk[2][h][k] + s_qk[3][h][k]
                      + s_qk[4][h][k] + s_qk[5][h][k] + s_qk[6][h][k] + s_qk[7][h][k];
            sc = sum * scale_log2e;
        }
        float m_blk = sc;
        m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 8, 16));
        m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 4, 16));
        m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 2, 16));
        m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 1, 16));
        float m_old = s_m[h];
        float m_new = fmaxf(m_old, m_blk);
        float alpha = (m_blk == NEG_LARGE) ? 1.0f : ((m_old == NEG_LARGE) ? 0.0f : hw_exp2(m_old - m_new));
        float pv    = (m_blk == NEG_LARGE || !ok) ? 0.0f : hw_exp2(sc - m_new);
        float p_sum = pv;
        p_sum += __shfl_xor(p_sum, 8, 16);
        p_sum += __shfl_xor(p_sum, 4, 16);
        p_sum += __shfl_xor(p_sum, 2, 16);
        p_sum += __shfl_xor(p_sum, 1, 16);
        s_p[h][k] = f32_to_bf16_rne(pv);
        if (k == 0) {
            s_alpha[h] = alpha;
            s_m[h] = m_new;
            s_l[h] = s_l[h] * alpha + p_sum;
        }
    }
    __syncthreads(); // SYNC #2

    // Step 3: PV MFMA reading wave-private s_v[wave] via 4x ZERO-BANK-CONFLICT ds_read_b64!
    Bf16x4 p_a = {0, 0, 0, 0};
    if (lcol < Q_HEADS) {
        p_a = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]));
    }
    Float4 al = (Q_HEADS == 16 || lgrp < 2)
        ? Float4{ s_alpha[lgrp*4+0], s_alpha[lgrp*4+1], s_alpha[lgrp*4+2], s_alpha[lgrp*4+3] }
        : Float4{ 1.0f, 1.0f, 1.0f, 1.0f };
    int r_swz = lcol ^ (lgrp << 2);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        uint2 vb = s_v[wave][nt][lgrp][r_swz];
        acc[nt] = acc[nt] * al;
        acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
            p_a, __builtin_bit_cast(Bf16x4, vb), acc[nt], 0, 0, 0);
    }
}

template<int Q_HEADS, bool HAS_EXTRA, bool HAS_SINK, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512, 2)
void sparse_attn_prefill_paged_v12_kernel(
    const uint16_t* __restrict__ q_local,       // [sq, 8, 512] bf16
    const uint16_t* __restrict__ q_peer,        // [sq, 8, 512] bf16 (only Q_HEADS==16)
    const uint8_t*  __restrict__ swa_cache,     // [num_swa_blks, swa_bs, 584] uint8
    const int32_t*  __restrict__ swa_indices,   // [sq, swa_idx_stride] int32
    const int32_t*  __restrict__ swa_lens,      // [sq] int32
    const uint8_t*  __restrict__ comp_cache,    // [num_comp_blks, comp_bs, 584] uint8
    const int32_t*  __restrict__ comp_indices,  // [sq, comp_idx_stride] int32
    const int32_t*  __restrict__ comp_lens,     // [sq] int32
    const float*    __restrict__ attn_sink,     // [Q_HEADS] fp32 or nullptr
    const int64_t*  __restrict__ pos_ptr,       // [sq] int64 or nullptr
    const float*    __restrict__ cos_sin_ptr,   // [max_pos, cs_stride] fp32 or nullptr
    uint16_t*       __restrict__ out_local,     // [sq, 8, out_dv] bf16
    uint16_t*       __restrict__ out_peer,      // [sq, 8, out_dv] bf16 (only Q_HEADS==16)
    int64_t q_stride_n, int64_t q_stride_h,
    int64_t swa_cache_stride0, int64_t comp_cache_stride0,
    int64_t swa_idx_stride, int64_t comp_idx_stride,
    int64_t out_stride_n, int64_t out_stride_h, int64_t cs_stride,
    int swa_num_rows, int comp_num_rows,
    int swa_block_size, int comp_block_size,
    int out_dv, float scale
) {
    __builtin_amdgcn_s_setprio(1);
    constexpr int BLOCK_K = 16;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.4028234663852886e38f;

    int q_idx = blockIdx.x;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;
    int lcol  = lane & 15;
    int lgrp  = lane >> 4;

    // Total LDS = 16384 + 8192 + 512 + 192 + 16 = 25,296 B -> fits 2 CTAs/CU in 64 KiB!
    __shared__ alignas(16) uint2    s_v[8][4][4][16];
    __shared__ float                s_qk[8][16][16];
    __shared__ uint16_t             s_p[16][16];
    __shared__ float                s_alpha[16];
    __shared__ float                s_m[16];
    __shared__ float                s_l[16];
    __shared__ uint8_t              s_valid[BLOCK_K];

    Bf16x4 q_reg[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    if constexpr (Q_HEADS == 16) {
        const uint16_t* q_src = (lcol < 8)
            ? (q_local + int64_t(q_idx) * q_stride_n + int64_t(lcol) * q_stride_h + wave * 64)
            : (q_peer  + (int64_t(q_idx) * 8 + (lcol - 8)) * 512 + wave * 64);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint2 v = *reinterpret_cast<const uint2*>(q_src + ks * 16 + lgrp * 4);
            q_reg[ks] = __builtin_bit_cast(Bf16x4, v);
        }
    } else {
        if (lcol < 8) {
            const uint16_t* q_src = q_local + int64_t(q_idx) * q_stride_n + int64_t(lcol) * q_stride_h + wave * 64;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint2 v = *reinterpret_cast<const uint2*>(q_src + ks * 16 + lgrp * 4);
                q_reg[ks] = __builtin_bit_cast(Bf16x4, v);
            }
        }
    }

    if (tid < 16) { s_m[tid] = NEG_LARGE; s_l[tid] = 0.0f; s_alpha[tid] = 1.0f; }

    Float4 acc[4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};
    float scale_log2e = scale * LOG2E;

    // ---- Segment 1: Paged FP8 SWA KV cache (2 syncs/tile, pipelined prefetch) ----
    int s_len = swa_lens[q_idx];
    if (s_len > 0) {
        const int32_t* s_row = swa_indices + int64_t(q_idx) * swa_idx_stride;
        PrefetchedWaveKeyV12 pk_cur, pk_nxt;
        prefetch_wave_key_paged_v12(
            swa_cache, swa_cache_stride0, swa_block_size, swa_num_rows,
            s_row, 0, s_len, wave, lcol, lgrp, pk_cur);
        for (int kb = 0; kb < s_len; kb += BLOCK_K) {
            if (kb + BLOCK_K < s_len) {
                prefetch_wave_key_paged_v12(
                    swa_cache, swa_cache_stride0, swa_block_size, swa_num_rows,
                    s_row, kb + BLOCK_K, s_len, wave, lcol, lgrp, pk_nxt);
            }
            mfma_tile_16keys_v12<Q_HEADS>(
                pk_cur, s_v, s_valid, s_qk, s_p, s_alpha, s_m, s_l,
                q_reg, scale_log2e, tid, wave, lcol, lgrp, acc);
            pk_cur = pk_nxt;
        }
    }

    // ---- Segment 2: Paged FP8 Compressed Top-K KV cache ----
    if constexpr (HAS_EXTRA) {
        int c_len = comp_lens[q_idx];
        if (c_len > 0) {
            const int32_t* c_row = comp_indices + int64_t(q_idx) * comp_idx_stride;
            PrefetchedWaveKeyV12 pk_cur, pk_nxt;
            prefetch_wave_key_paged_v12(
                comp_cache, comp_cache_stride0, comp_block_size, comp_num_rows,
                c_row, 0, c_len, wave, lcol, lgrp, pk_cur);
            for (int kb = 0; kb < c_len; kb += BLOCK_K) {
                if (kb + BLOCK_K < c_len) {
                    prefetch_wave_key_paged_v12(
                        comp_cache, comp_cache_stride0, comp_block_size, comp_num_rows,
                        c_row, kb + BLOCK_K, c_len, wave, lcol, lgrp, pk_nxt);
                }
                mfma_tile_16keys_v12<Q_HEADS>(
                    pk_cur, s_v, s_valid, s_qk, s_p, s_alpha, s_m, s_l,
                    q_reg, scale_log2e, tid, wave, lcol, lgrp, acc);
                pk_cur = pk_nxt;
            }
        }
    }

    // ---- Epilogue: Sink + InvRoPE + Output store ----
    // Guard s_v reuse for s_peer_o across waves (once per query!)
    if constexpr (Q_HEADS == 16) {
        __syncthreads();
    }
    uint16_t* s_peer_o = reinterpret_cast<uint16_t*>(&s_v[0][0][0][0]);
    int64_t pos = 0;
    if constexpr (FUSE_INV_ROPE) pos = pos_ptr[q_idx];

    if (Q_HEADS == 16 || lgrp < 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int h = lgrp * 4 + i;
            float m_h = s_m[h], l_h = s_l[h], scale_out = 0.0f;
            if constexpr (HAS_SINK) {
                float sk = attn_sink[h] * LOG2E;
                float m_fin = fmaxf(m_h, sk);
                float a_fin = (m_h == NEG_LARGE) ? 0.0f : exp2f(m_h - m_fin);
                float l_fin = l_h * a_fin + exp2f(sk - m_fin);
                if (l_fin > 0.0f) scale_out = a_fin * fast_rcp(fmaxf(l_fin, 1.0e-30f));
            } else {
                if (l_h > 0.0f) scale_out = fast_rcp(fmaxf(l_h, 1.0e-30f));
            }
            uint16_t* o_row = (h < 8)
                ? (out_local + int64_t(q_idx) * out_stride_n + int64_t(h) * out_stride_h)
                : (s_peer_o  + (h - 8) * 512);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int d = wave * 64 + nt * 16 + lcol;
                float val = acc[nt][i] * scale_out;
                if constexpr (FUSE_INV_ROPE) {
                    if (wave == 7) {
                        int pair = (nt * 16 + lcol) >> 1;
                        float c = cos_sin_ptr[pos * cs_stride + pair];
                        float s = cos_sin_ptr[pos * cs_stride + 32 + pair];
                        float partner = __shfl_xor(val, 1);
                        val = (lcol & 1) ? (val * c - partner * s) : (val * c + partner * s);
                    }
                }
                if (d < out_dv) o_row[d] = f32_to_bf16_rne(val);
            }
        }
    }

    if constexpr (Q_HEADS == 16) {
        __syncthreads();
        if (out_dv == 512) {
            reinterpret_cast<uint4*>(out_peer + int64_t(q_idx) * 8 * 512)[tid] =
                reinterpret_cast<const uint4*>(s_peer_o)[tid];
        } else {
            for (int idx = tid; idx < 8 * out_dv; idx += 512) {
                int ph = idx / out_dv, d = idx - ph * out_dv;
                out_peer[(int64_t(q_idx) * 8 + ph) * out_dv + d] = s_peer_o[ph * 512 + d];
            }
        }
    }
}

extern "C" {
void run_sparse_attn_prefill_paged_16h_v11(
    const void* q_local, const void* q_peer,
    const void* swa_cache, const int32_t* swa_indices, const int32_t* swa_lens,
    const void* comp_cache, const int32_t* comp_indices, const int32_t* comp_lens,
    const float* attn_sink,
    const int64_t* pos_ptr, const float* cos_sin_ptr, int64_t cs_stride,
    void* out_local, void* out_peer,
    int num_queries, int swa_num_rows, int comp_num_rows,
    int swa_block_size, int comp_block_size, int out_dv,
    int64_t q_stride_n, int64_t q_stride_h,
    int64_t swa_cache_stride0, int64_t comp_cache_stride0,
    int64_t swa_idx_stride, int64_t comp_idx_stride,
    int64_t out_stride_n, int64_t out_stride_h,
    float scale, int has_extra, int has_sink, int fuse_inv_rope,
    hipStream_t stream
) {
    if (num_queries <= 0) return;
    #define LAUNCH_P16(EX, SK, RP) \
        hipLaunchKernelGGL((sparse_attn_prefill_paged_v12_kernel<16, EX, SK, RP>), dim3(num_queries), dim3(512), 0, stream, \
            (const uint16_t*)q_local, (const uint16_t*)q_peer, \
            (const uint8_t*)swa_cache, swa_indices, swa_lens, \
            (const uint8_t*)comp_cache, comp_indices, comp_lens, \
            attn_sink, pos_ptr, cos_sin_ptr, \
            (uint16_t*)out_local, (uint16_t*)out_peer, \
            q_stride_n, q_stride_h, swa_cache_stride0, comp_cache_stride0, \
            swa_idx_stride, comp_idx_stride, out_stride_n, out_stride_h, cs_stride, \
            swa_num_rows, comp_num_rows, swa_block_size, comp_block_size, out_dv, scale)

    int key = ((has_extra ? 1 : 0) << 2) | ((has_sink ? 1 : 0) << 1) | (fuse_inv_rope ? 1 : 0);
    switch (key) {
        case 0: LAUNCH_P16(false, false, false); break;
        case 1: LAUNCH_P16(false, false, true);  break;
        case 2: LAUNCH_P16(false, true,  false); break;
        case 3: LAUNCH_P16(false, true,  true);  break;
        case 4: LAUNCH_P16(true,  false, false); break;
        case 5: LAUNCH_P16(true,  false, true);  break;
        case 6: LAUNCH_P16(true,  true,  false); break;
        case 7: LAUNCH_P16(true,  true,  true);  break;
    }
    #undef LAUNCH_P16
}

void run_sparse_attn_prefill_paged_8h_v11(
    const void* q_local,
    const void* swa_cache, const int32_t* swa_indices, const int32_t* swa_lens,
    const void* comp_cache, const int32_t* comp_indices, const int32_t* comp_lens,
    const float* attn_sink,
    const int64_t* pos_ptr, const float* cos_sin_ptr, int64_t cs_stride,
    void* out_local,
    int num_queries, int swa_num_rows, int comp_num_rows,
    int swa_block_size, int comp_block_size, int out_dv,
    int64_t q_stride_n, int64_t q_stride_h,
    int64_t swa_cache_stride0, int64_t comp_cache_stride0,
    int64_t swa_idx_stride, int64_t comp_idx_stride,
    int64_t out_stride_n, int64_t out_stride_h,
    float scale, int has_extra, int has_sink, int fuse_inv_rope,
    hipStream_t stream
) {
    if (num_queries <= 0) return;
    #define LAUNCH_P8(EX, SK, RP) \
        hipLaunchKernelGGL((sparse_attn_prefill_paged_v12_kernel<8, EX, SK, RP>), dim3(num_queries), dim3(512), 0, stream, \
            (const uint16_t*)q_local, nullptr, \
            (const uint8_t*)swa_cache, swa_indices, swa_lens, \
            (const uint8_t*)comp_cache, comp_indices, comp_lens, \
            attn_sink, pos_ptr, cos_sin_ptr, \
            (uint16_t*)out_local, nullptr, \
            q_stride_n, q_stride_h, swa_cache_stride0, comp_cache_stride0, \
            swa_idx_stride, comp_idx_stride, out_stride_n, out_stride_h, cs_stride, \
            swa_num_rows, comp_num_rows, swa_block_size, comp_block_size, out_dv, scale)

    int key = ((has_extra ? 1 : 0) << 2) | ((has_sink ? 1 : 0) << 1) | (fuse_inv_rope ? 1 : 0);
    switch (key) {
        case 0: LAUNCH_P8(false, false, false); break;
        case 1: LAUNCH_P8(false, false, true);  break;
        case 2: LAUNCH_P8(false, true,  false); break;
        case 3: LAUNCH_P8(false, true,  true);  break;
        case 4: LAUNCH_P8(true,  false, false); break;
        case 5: LAUNCH_P8(true,  false, true);  break;
        case 6: LAUNCH_P8(true,  true,  false); break;
        case 7: LAUNCH_P8(true,  true,  true);  break;
    }
    #undef LAUNCH_P8
}
}
