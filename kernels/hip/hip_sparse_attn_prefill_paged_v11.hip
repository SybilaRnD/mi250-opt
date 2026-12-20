#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 11 DIRECT PAGED-FP8 SPARSE PREFILL ATTENTION (gfx90a / CDNA2)!
//   Eliminates:
//     - 4.36 GiB BF16 prefill KV workspace at 1M context (ZERO workspace!)
//     - ~1.3 TB of quadratic dequantize_and_gather_k_cache during 1M prefill!
//   Combines:
//     - Wave 10C lossless vectorized FP8 E4M3 x E8M0 -> BF16 (1x uint2 + 1x ds_write_b128)
//     - Double-buffered prefetch + 8-wave MFMA 16x16x16bf16_1k
//     - BOTH 16-head xGMI pair-swap (zero-copy split Q/O) AND 8-head unpaired
//     - Fused attn_sink + Fused InvRoPE on wave 7
//     - Full 64-bit addressing for 1,048,576-token KV caches!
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

struct Prefetched2KeysPaged {
    uint4   raw[2];
    uint8_t eb[2];
    uint8_t ok[2];
};

__device__ __forceinline__ void prefetch_2_keys_paged(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ row_indices,
    int ks, int kv_len, int wave, int lane,
    Prefetched2KeysPaged& pk
) {
    bool is_rope = (lane >= 56);
    int g = lane >> 3;
    int fp8_off  = lane * 8;
    int rope_off = 448 + (lane - 56) * 16;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int k_pos = ks + wave * 2 + j;
        int slot = (k_pos < kv_len) ? row_indices[k_pos] : -1;
        bool ok = (k_pos < kv_len && slot >= 0 && slot < num_rows);
        pk.ok[j] = ok ? 1 : 0;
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

__device__ __forceinline__ void decode_2_keys_paged_to_lds(
    const Prefetched2KeysPaged& pk, uint16_t s_kv[16][520], uint8_t s_valid[16], int wave, int lane
) {
    constexpr float F_2P120 = 1.3292279957849158729038070602803e36f;
    bool is_rope = (lane >= 56);
    int d_off = lane * 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int k_idx = wave * 2 + j;
        if (lane == 0) s_valid[k_idx] = pk.ok[j];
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

template<int Q_HEADS>
__device__ __forceinline__ void mfma_tile_16keys(
    const uint16_t s_kv[16][520],
    const uint8_t  s_valid[16],
    float s_qk[8][16][16],
    uint16_t s_p[16][16],
    float s_alpha[16],
    float s_m[16],
    float s_l[16],
    const Bf16x4 q_reg[4],
    float scale_log2e,
    int tid, int wave, int lcol, int lgrp,
    Float4 acc[4]
) {
    constexpr float NEG_LARGE = -3.4028234663852886e38f;

    Float4 qk = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint2 kv2 = *reinterpret_cast<const uint2*>(&s_kv[lcol][wave * 64 + ks * 16 + lgrp * 4]);
        qk = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[ks], __builtin_bit_cast(Bf16x4, kv2), qk, 0, 0, 0);
    }
    if (Q_HEADS == 16 || lgrp < 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_qk[wave][lgrp * 4 + i][lcol] = qk[i];
    }
    __syncthreads();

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
    __syncthreads();

    Bf16x4 p_a = {0, 0, 0, 0};
    if (lcol < Q_HEADS) {
        p_a = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]));
    }
    Float4 al = (Q_HEADS == 16 || lgrp < 2)
        ? Float4{ s_alpha[lgrp*4+0], s_alpha[lgrp*4+1], s_alpha[lgrp*4+2], s_alpha[lgrp*4+3] }
        : Float4{ 1.0f, 1.0f, 1.0f, 1.0f };
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int d_col = wave * 64 + nt * 16 + lcol;
        Bf16x4 v_b = {
            int16_t(s_kv[lgrp * 4 + 0][d_col]),
            int16_t(s_kv[lgrp * 4 + 1][d_col]),
            int16_t(s_kv[lgrp * 4 + 2][d_col]),
            int16_t(s_kv[lgrp * 4 + 3][d_col])
        };
        acc[nt] = acc[nt] * al;
        acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_a, v_b, acc[nt], 0, 0, 0);
    }
}

template<int Q_HEADS, bool HAS_EXTRA, bool HAS_SINK, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512, 2)
void sparse_attn_prefill_paged_v11_kernel(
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

    __shared__ alignas(16) uint16_t s_kv[BLOCK_K][520];
    __shared__ float    s_qk[8][16][16];
    __shared__ uint16_t s_p[16][16];
    __shared__ float    s_alpha[16];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ uint8_t  s_valid[BLOCK_K];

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

    // ---- Segment 1: Paged FP8 SWA KV cache ----
    int s_len = swa_lens[q_idx];
    if (s_len > 0) {
        const int32_t* s_row = swa_indices + int64_t(q_idx) * swa_idx_stride;
        Prefetched2KeysPaged pk;
        prefetch_2_keys_paged(swa_cache, swa_cache_stride0, swa_block_size, swa_num_rows, s_row, 0, s_len, wave, lane, pk);
        for (int kb = 0; kb < s_len; kb += BLOCK_K) {
            decode_2_keys_paged_to_lds(pk, s_kv, s_valid, wave, lane);
            __syncthreads();
            if (kb + BLOCK_K < s_len) {
                prefetch_2_keys_paged(swa_cache, swa_cache_stride0, swa_block_size, swa_num_rows, s_row, kb + BLOCK_K, s_len, wave, lane, pk);
            }
            mfma_tile_16keys<Q_HEADS>(s_kv, s_valid, s_qk, s_p, s_alpha, s_m, s_l, q_reg, scale_log2e, tid, wave, lcol, lgrp, acc);
            __syncthreads();
        }
    }

    // ---- Segment 2: Paged FP8 Compressed Top-K KV cache ----
    if constexpr (HAS_EXTRA) {
        int c_len = comp_lens[q_idx];
        if (c_len > 0) {
            const int32_t* c_row = comp_indices + int64_t(q_idx) * comp_idx_stride;
            Prefetched2KeysPaged pk;
            prefetch_2_keys_paged(comp_cache, comp_cache_stride0, comp_block_size, comp_num_rows, c_row, 0, c_len, wave, lane, pk);
            for (int kb = 0; kb < c_len; kb += BLOCK_K) {
                decode_2_keys_paged_to_lds(pk, s_kv, s_valid, wave, lane);
                __syncthreads();
                if (kb + BLOCK_K < c_len) {
                    prefetch_2_keys_paged(comp_cache, comp_cache_stride0, comp_block_size, comp_num_rows, c_row, kb + BLOCK_K, c_len, wave, lane, pk);
                }
                mfma_tile_16keys<Q_HEADS>(s_kv, s_valid, s_qk, s_p, s_alpha, s_m, s_l, q_reg, scale_log2e, tid, wave, lcol, lgrp, acc);
                __syncthreads();
            }
        }
    }

    // ---- Epilogue: Sink + InvRoPE + Output store ----
    uint16_t* s_peer_o = &s_kv[0][0]; // 16.6KB s_kv free at epilogue -> stage [8][512] peer O!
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
        hipLaunchKernelGGL((sparse_attn_prefill_paged_v11_kernel<16, EX, SK, RP>), dim3(num_queries), dim3(512), 0, stream, \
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
        hipLaunchKernelGGL((sparse_attn_prefill_paged_v11_kernel<8, EX, SK, RP>), dim3(num_queries), dim3(512), 0, stream, \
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
