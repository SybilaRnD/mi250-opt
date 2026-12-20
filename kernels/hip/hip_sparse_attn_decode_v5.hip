#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 5.5 CDNA2 (gfx90a) L2-CACHED BLOCK-8 PREFETCHED DECODE ATTENTION V5!
// Key Silicon Discoveries Applied:
//   1. REGULAR L2-CACHED KV LOADS (NO __builtin_nontemporal_load!):
//      In speculative decode (DSpark5/6/7), all 6-8 queries of a request
//      share the EXACT SAME 128 SWA + 512 sparse KV tokens (~368 KiB/req,
//      fitting 100% inside MI250's 8 MiB L2 cache -> 7x L2 hit rate!).
//   2. Fast power-of-2 shift for block_size == 64 (zero integer division!).
//   3. Register 1-ahead KV prefetch (PrefetchedKey) + uint2 scale load +
//      Block-8 online softmax (8x fewer acc rescalings, hw v_exp_f32, DPP sum!).
//   4. Exports BOTH:
//      - run_sparse_attn_decode_v5: 2-kernel (partial_v5 + 56-CTA coalesced
//        reduce_v5 with ZERO atomic barrier & ZERO L1 invalidate -> optimal C1/C2!)
//      - run_sparse_attn_decode_coop_v5: 1-kernel L2-cached cooperative ->
//        optimal C4/C8/C16!
// =========================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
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
__device__ __forceinline__ float fp8_e4m3fn_to_f32_pkmul(uint8_t u) {
    constexpr float F_2P120 = 1.3292279957849158729038070602803e36f;
    uint32_t abs_u = uint32_t(u) & 0x7Fu;
    uint32_t f_bits = ((uint32_t(u) & 0x80u) << 24) | (abs_u << 20);
    return (abs_u == 0x7Fu) ? 0.0f : (__builtin_bit_cast(float, f_bits) * F_2P120);
}

struct PrefetchedKeyV5 {
    uint8_t  fp8[7];
    uint16_t rope;
    uint2    sc2;
    uint8_t  ok;
};

__device__ __forceinline__ void prefetch_1_key_cached(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    int seg_start, int k_pos, int seg_hi,
    int lane, PrefetchedKeyV5& pk
) {
    int slot = (k_pos < seg_hi) ? indices[seg_start + k_pos] : -1;
    bool ok = (k_pos < seg_hi && slot >= 0 && slot < num_rows);
    pk.ok = ok ? 1 : 0;
    if (ok) {
        int blk, pos;
        if (block_size == 64) {
            blk = slot >> 6;
            pos = slot & 63;
        } else {
            blk = slot / block_size;
            pos = slot - blk * block_size;
        }
        const uint8_t* blk_ptr  = cache + int64_t(blk) * cache_stride0;
        const uint8_t* tok_data = blk_ptr + pos * 576;
        const uint32_t* tok_sc  = reinterpret_cast<const uint32_t*>(blk_ptr + block_size * 576 + pos * 8);
        pk.sc2.x = tok_sc[0];
        pk.sc2.y = tok_sc[1];
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            pk.fp8[g] = tok_data[g * 64 + lane];
        }
        const uint16_t* rope_p = reinterpret_cast<const uint16_t*>(tok_data + 448);
        pk.rope = rope_p[lane];
    }
}

__device__ __forceinline__ uint32_t compute_valid_mask_8_v5(
    const int32_t* __restrict__ indices,
    int seg_start, int ks, int seg_hi, int num_rows
) {
    uint32_t mask = 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int kp = ks + k;
        if (kp < seg_hi) {
            int slot = indices[seg_start + kp];
            if (slot >= 0 && slot < num_rows) mask |= (1u << k);
        }
    }
    return mask;
}

__device__ __forceinline__ void decode_key_to_lds_v5(
    const PrefetchedKeyV5& pk, float s_kv[8][512], int wave, int lane
) {
    if (pk.ok) {
        uint32_t s_lo = pk.sc2.x, s_hi = pk.sc2.y;
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            uint8_t eb = (g < 4) ? uint8_t((s_lo >> (g * 8)) & 0xFFu)
                                 : uint8_t((s_hi >> ((g - 4) * 8)) & 0xFFu);
            float sc = (eb == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(eb) << 23);
            float v = fp8_e4m3fn_to_f32_pkmul(pk.fp8[g]) * sc;
            s_kv[wave][g * 64 + lane] = (v == v) ? v : 0.0f;
        }
        float rv = bf16_to_f32(pk.rope);
        s_kv[wave][448 + lane] = (rv == rv) ? rv : 0.0f;
    }
}

__device__ __forceinline__ void process_8_keys_block_v5(
    const float s_kv[8][512], uint32_t valid_mask,
    const Float2 qv[4], float scale_log2e, int lane,
    Float2 acc[4], float& m_i, float& l_i
) {
    constexpr float NEG_INF = -3.4028234663852886e38f;
    float dots[8];
    float m_blk = NEG_INF;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (valid_mask & (1u << k)) {
            const float* kv = s_kv[k];
            Float2 k0 = { kv[0 * 64 + lane], kv[1 * 64 + lane] };
            Float2 k1 = { kv[2 * 64 + lane], kv[3 * 64 + lane] };
            Float2 k2 = { kv[4 * 64 + lane], kv[5 * 64 + lane] };
            Float2 k3 = { kv[6 * 64 + lane], kv[7 * 64 + lane] };
            Float2 d = qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3;
            float dot = warp_sum_dpp(d[0] + d[1]) * scale_log2e;
            dots[k] = dot;
            m_blk = fmaxf(m_blk, dot);
        } else {
            dots[k] = NEG_INF;
        }
    }

    if (m_blk == NEG_INF) return;

    float m_new = fmaxf(m_i, m_blk);
    float alpha = (m_i == NEG_INF) ? 0.0f : hw_exp2(m_i - m_new);
    Float2 a2 = { alpha, alpha };
    acc[0] *= a2;
    acc[1] *= a2;
    acc[2] *= a2;
    acc[3] *= a2;
    l_i *= alpha;
    m_i = m_new;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (valid_mask & (1u << k)) {
            float pval = hw_exp2(dots[k] - m_new);
            l_i += pval;
            Float2 p2 = { pval, pval };
            const float* kv = s_kv[k];
            Float2 k0 = { kv[0 * 64 + lane], kv[1 * 64 + lane] };
            Float2 k1 = { kv[2 * 64 + lane], kv[3 * 64 + lane] };
            Float2 k2 = { kv[4 * 64 + lane], kv[5 * 64 + lane] };
            Float2 k3 = { kv[6 * 64 + lane], kv[7 * 64 + lane] };
            acc[0] += k0 * p2;
            acc[1] += k1 * p2;
            acc[2] += k2 * p2;
            acc[3] += k3 * p2;
        }
    }
}

// =========================================================================
// KERNEL A (2-KERNEL V5): L2-Cached Prefetched Partial + 56-CTA Reduce!
//   Zero atomic barrier, zero buffer_wbinvl1_vol, zero xGMI skew!
// =========================================================================
template<int NUM_SPLITS, bool HAS_EXTRA>
__global__ __launch_bounds__(512)
void sparse_attn_decode_partial_v5(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t*  __restrict__ main_cache,
    const int32_t*  __restrict__ main_indices,
    const int32_t*  __restrict__ main_indptr,
    const uint8_t*  __restrict__ extra_cache,
    const int32_t*  __restrict__ extra_indices,
    const int32_t*  __restrict__ extra_indptr,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    float*          __restrict__ part_acc,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    constexpr float NEG_INF = -3.4028234663852886e38f;
    int q_idx = blockIdx.x;
    int sp    = blockIdx.y;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;

    __shared__ float   s_kv[8][512];

    const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride0 + int64_t(wave) * q_stride1;
    Float2 qv[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        qv[p] = { bf16_to_f32(q_row[(p * 2) * 64 + lane]),
                  bf16_to_f32(q_row[(p * 2 + 1) * 64 + lane]) };
    }

    Float2 acc[4] = {{0.f,0.f}, {0.f,0.f}, {0.f,0.f}, {0.f,0.f}};
    float m_i = NEG_INF;
    float l_i = 0.0f;
    float scale_log2e = scale * LOG2E;

    int m_start = main_indptr[q_idx];
    int m_end   = main_indptr[q_idx + 1];
    int m_len   = m_end - m_start;
    int m_lo    = (sp * m_len) / NUM_SPLITS;
    int m_hi    = ((sp + 1) * m_len) / NUM_SPLITS;

    if (m_lo < m_hi) {
        PrefetchedKeyV5 pk;
        prefetch_1_key_cached(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                              main_indices, m_start, m_lo + wave, m_hi, lane, pk);
        for (int ks = m_lo; ks < m_hi; ks += 8) {
            decode_key_to_lds_v5(pk, s_kv, wave, lane);
            uint32_t valid_mask = compute_valid_mask_8_v5(main_indices, m_start, ks, m_hi, main_num_rows);
            __syncthreads();
            if (ks + 8 < m_hi) {
                prefetch_1_key_cached(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                                      main_indices, m_start, ks + 8 + wave, m_hi, lane, pk);
            }
            process_8_keys_block_v5(s_kv, valid_mask, qv, scale_log2e, lane, acc, m_i, l_i);
            __syncthreads();
        }
    }

    if constexpr (HAS_EXTRA) {
        int e_start = extra_indptr[q_idx];
        int e_end   = extra_indptr[q_idx + 1];
        int e_len   = e_end - e_start;
        int e_lo    = (sp * e_len) / NUM_SPLITS;
        int e_hi    = ((sp + 1) * e_len) / NUM_SPLITS;
        if (e_lo < e_hi) {
            PrefetchedKeyV5 pk;
            prefetch_1_key_cached(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                  extra_indices, e_start, e_lo + wave, e_hi, lane, pk);
            for (int ks = e_lo; ks < e_hi; ks += 8) {
                decode_key_to_lds_v5(pk, s_kv, wave, lane);
                uint32_t valid_mask = compute_valid_mask_8_v5(extra_indices, e_start, ks, e_hi, extra_num_rows);
                __syncthreads();
                if (ks + 8 < e_hi) {
                    prefetch_1_key_cached(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                          extra_indices, e_start, ks + 8 + wave, e_hi, lane, pk);
                }
                process_8_keys_block_v5(s_kv, valid_mask, qv, scale_log2e, lane, acc, m_i, l_i);
                __syncthreads();
            }
        }
    }

    int pm_idx = (q_idx * 8 + wave) * NUM_SPLITS + sp;
    if (lane == 0) {
        part_m[pm_idx] = (l_i > 0.0f) ? (m_i * LN2) : NEG_INF;
        part_l[pm_idx] = l_i;
    }
    float* pa = part_acc + int64_t(pm_idx) * 512;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        pa[(p * 2) * 64 + lane]     = acc[p][0];
        pa[(p * 2 + 1) * 64 + lane] = acc[p][1];
    }
}

template<int NUM_SPLITS, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(256)
void sparse_attn_decode_reduce_v5(
    const float*  __restrict__ part_m,
    const float*  __restrict__ part_l,
    const float2* __restrict__ part_acc2,
    const float*  __restrict__ attn_sink,
    const int64_t* __restrict__ pos_ptr,
    const float*  __restrict__ cos_sin_ptr,
    uint32_t*     __restrict__ out_u32,
    int64_t out_stride0_u32, int64_t out_stride1_u32, int64_t cs_stride, int has_sink
) {
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_INF = -3.4028234663852886e38f;
    int q_idx = blockIdx.x;
    int head  = blockIdx.y;
    int tid   = threadIdx.x;

    int base_sp = (q_idx * 8 + head) * NUM_SPLITS;
    float m_max = has_sink ? attn_sink[head] : NEG_INF;
    float pm[NUM_SPLITS], pl[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        pm[s] = part_m[base_sp + s];
        pl[s] = part_l[base_sp + s];
        if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
    }

    float l_sum = has_sink ? hw_exp2((attn_sink[head] - m_max) * LOG2E) : 0.0f;
    float w[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        float ws = (pl[s] > 0.0f) ? hw_exp2((pm[s] - m_max) * LOG2E) : 0.0f;
        w[s] = ws;
        l_sum += pl[s] * ws;
    }
    float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;

    const float2* pa = part_acc2 + int64_t(base_sp) * 256 + tid;
    Float2 acc = {0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        float2 v = pa[s * 256];
        Float2 v2 = {v.x, v.y};
        Float2 w2 = {w[s], w[s]};
        acc += v2 * w2;
    }
    float e = acc[0] * inv_l;
    float o = acc[1] * inv_l;

    if constexpr (FUSE_INV_ROPE) {
        if (tid >= 224) {
            int pair = tid - 224;
            int64_t pos = pos_ptr[q_idx];
            float c = cos_sin_ptr[pos * cs_stride + pair];
            float s = cos_sin_ptr[pos * cs_stride + 32 + pair];
            float e_rot = e * c + o * s;
            float o_rot = o * c - e * s;
            e = e_rot;
            o = o_rot;
        }
    }

    out_u32[int64_t(q_idx) * out_stride0_u32 + int64_t(head) * out_stride1_u32 + tid] = f32x2_to_bf16x2_rne(e, o);
}

// =========================================================================
// KERNEL B (1-KERNEL COOP V5): L2-Cached Cooperative for Large Batch (C4/C8/C16)!
// =========================================================================
template<bool FUSE_INV_ROPE>
__device__ __forceinline__ void finalize_head_store_u32_v5(
    const Float2 acc[4], float inv_l,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cos_sin_ptr,
    int64_t cs_stride,
    uint32_t* __restrict__ out_u32,
    int64_t out_stride0_u32, int64_t out_stride1_u32,
    int q_idx, int head, int lane
) {
    uint32_t* o_row = out_u32 + int64_t(q_idx) * out_stride0_u32 + int64_t(head) * out_stride1_u32;
    int64_t pos = FUSE_INV_ROPE ? pos_ptr[q_idx] : 0;
    const float* cs_row = FUSE_INV_ROPE ? (cos_sin_ptr + pos * cs_stride) : nullptr;
    int pair_lane = lane >> 1;

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        float val = acc[g >> 1][g & 1] * inv_l;
        uint32_t vi = __builtin_bit_cast(uint32_t, val);
        float nbr = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true));
        if ((lane & 1) == 0) {
            float e = val;
            float o = nbr;
            if constexpr (FUSE_INV_ROPE) {
                if (g == 7) {
                    float c = cs_row[pair_lane];
                    float s = cs_row[32 + pair_lane];
                    float e_rot = e * c + o * s;
                    float o_rot = o * c - e * s;
                    e = e_rot;
                    o = o_rot;
                }
            }
            o_row[g * 32 + pair_lane] = f32x2_to_bf16x2_rne(e, o);
        }
    }
}

template<int NUM_SPLITS, bool HAS_EXTRA, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512)
void sparse_attn_decode_coop_v5_kernel(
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

    __shared__ float   s_kv[8][512];

    const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride0 + int64_t(wave) * q_stride1;
    Float2 qv[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        qv[p] = { bf16_to_f32(q_row[(p * 2) * 64 + lane]),
                  bf16_to_f32(q_row[(p * 2 + 1) * 64 + lane]) };
    }

    Float2 acc[4] = {{0.f,0.f}, {0.f,0.f}, {0.f,0.f}, {0.f,0.f}};
    float m_i = NEG_INF;
    float l_i = 0.0f;
    float scale_log2e = scale * LOG2E;

    int m_start = main_indptr[q_idx];
    int m_end   = main_indptr[q_idx + 1];
    int m_len   = m_end - m_start;
    int m_lo    = (NUM_SPLITS == 1) ? 0 : ((sp * m_len) / NUM_SPLITS);
    int m_hi    = (NUM_SPLITS == 1) ? m_len : (((sp + 1) * m_len) / NUM_SPLITS);

    if (m_lo < m_hi) {
        PrefetchedKeyV5 pk;
        prefetch_1_key_cached(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                              main_indices, m_start, m_lo + wave, m_hi, lane, pk);
        for (int ks = m_lo; ks < m_hi; ks += 8) {
            decode_key_to_lds_v5(pk, s_kv, wave, lane);
            uint32_t valid_mask = compute_valid_mask_8_v5(main_indices, m_start, ks, m_hi, main_num_rows);
            __syncthreads();
            if (ks + 8 < m_hi) {
                prefetch_1_key_cached(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                                      main_indices, m_start, ks + 8 + wave, m_hi, lane, pk);
            }
            process_8_keys_block_v5(s_kv, valid_mask, qv, scale_log2e, lane, acc, m_i, l_i);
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
            PrefetchedKeyV5 pk;
            prefetch_1_key_cached(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                  extra_indices, e_start, e_lo + wave, e_hi, lane, pk);
            for (int ks = e_lo; ks < e_hi; ks += 8) {
                decode_key_to_lds_v5(pk, s_kv, wave, lane);
                uint32_t valid_mask = compute_valid_mask_8_v5(extra_indices, e_start, ks, e_hi, extra_num_rows);
                __syncthreads();
                if (ks + 8 < e_hi) {
                    prefetch_1_key_cached(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                          extra_indices, e_start, ks + 8 + wave, e_hi, lane, pk);
                }
                process_8_keys_block_v5(s_kv, valid_mask, qv, scale_log2e, lane, acc, m_i, l_i);
                __syncthreads();
            }
        }
    }

    if constexpr (NUM_SPLITS == 1) {
        float m_nat = (l_i > 0.0f) ? (m_i * LN2) : NEG_INF;
        float sink_v = has_sink ? attn_sink[wave] : NEG_INF;
        float m_max = has_sink ? fmaxf(m_nat, sink_v) : m_nat;
        float w_main = (l_i > 0.0f) ? hw_exp2((m_nat - m_max) * LOG2E) : 0.0f;
        float l_tot  = l_i * w_main + (has_sink ? hw_exp2((sink_v - m_max) * LOG2E) : 0.0f);
        float inv_l  = (l_tot > 0.0f) ? (w_main * fast_rcp(fmaxf(l_tot, 1.0e-30f))) : 0.0f;
        finalize_head_store_u32_v5<FUSE_INV_ROPE>(
            acc, inv_l, pos_ptr, cos_sin_ptr, cs_stride,
            out_u32, out_stride0_u32, out_stride1_u32, q_idx, wave, lane
        );
        return;
    }

    int base_sp = (q_idx * 8 + wave) * NUM_SPLITS;
    int pm_idx  = base_sp + sp;
    if (lane == 0) {
        part_m[pm_idx] = (l_i > 0.0f) ? (m_i * LN2) : NEG_INF;
        part_l[pm_idx] = l_i;
    }
    float* pa = part_acc + int64_t(pm_idx) * 512;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        pa[(p * 2) * 64 + lane]     = acc[p][0];
        pa[(p * 2 + 1) * 64 + lane] = acc[p][1];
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

    float m_max = has_sink ? attn_sink[wave] : NEG_INF;
    float pm[NUM_SPLITS], pl[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        pm[s] = part_m[base_sp + s];
        pl[s] = part_l[base_sp + s];
        if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
    }

    float l_sum = has_sink ? hw_exp2((attn_sink[wave] - m_max) * LOG2E) : 0.0f;
    float w[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        float ws = (pl[s] > 0.0f) ? hw_exp2((pm[s] - m_max) * LOG2E) : 0.0f;
        w[s] = ws;
        l_sum += pl[s] * ws;
    }
    float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;

    Float2 tot[4] = {{0.f,0.f}, {0.f,0.f}, {0.f,0.f}, {0.f,0.f}};
    const float* pa_base = part_acc + int64_t(base_sp) * 512 + lane;
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        float ws = w[s];
        if (ws != 0.0f) {
            Float2 w2 = { ws, ws };
            const float* ps = pa_base + int64_t(s) * 512;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                Float2 v2 = { ps[(p * 2) * 64], ps[(p * 2 + 1) * 64] };
                tot[p] += v2 * w2;
            }
        }
    }

    finalize_head_store_u32_v5<FUSE_INV_ROPE>(
        tot, inv_l, pos_ptr, cos_sin_ptr, cs_stride,
        out_u32, out_stride0_u32, out_stride1_u32, q_idx, wave, lane
    );
}

extern "C" {
void run_sparse_attn_decode_v5(
    const void* q,
    const void* main_cache, const int32_t* main_indices, const int32_t* main_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink,
    const int64_t* pos_ptr, const float* cos_sin_ptr, int64_t cs_stride, int fuse_inv_rope,
    float* part_m, float* part_l, float* part_acc, void* out_bf16,
    int num_queries,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int64_t out_stride0, int64_t out_stride1,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale, int has_extra, int has_sink, int num_splits, hipStream_t stream
) {
    if (num_queries <= 0) return;
    #define LAUNCH_V5(SP) do { \
        if (has_extra) { \
            hipLaunchKernelGGL((sparse_attn_decode_partial_v5<SP, true>), dim3(num_queries, SP), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
                (const uint8_t*)extra_cache, extra_indices, extra_indptr, \
                part_m, part_l, part_acc, q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
                main_num_rows, extra_num_rows, main_block_size, extra_block_size, scale); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_decode_partial_v5<SP, false>), dim3(num_queries, SP), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
                nullptr, nullptr, nullptr, \
                part_m, part_l, part_acc, q_stride0, q_stride1, main_cache_stride0, 0, \
                main_num_rows, 0, main_block_size, 1, scale); \
        } \
        if (fuse_inv_rope) { \
            hipLaunchKernelGGL((sparse_attn_decode_reduce_v5<SP, true>), dim3(num_queries, 8), dim3(256), 0, stream, \
                part_m, part_l, (const float2*)part_acc, attn_sink, pos_ptr, cos_sin_ptr, \
                (uint32_t*)out_bf16, out_stride0 / 2, out_stride1 / 2, cs_stride, has_sink); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_decode_reduce_v5<SP, false>), dim3(num_queries, 8), dim3(256), 0, stream, \
                part_m, part_l, (const float2*)part_acc, attn_sink, nullptr, nullptr, \
                (uint32_t*)out_bf16, out_stride0 / 2, out_stride1 / 2, 0, has_sink); \
        } \
    } while(0)

    if (num_splits >= 32)      { LAUNCH_V5(32); }
    else if (num_splits >= 16) { LAUNCH_V5(16); }
    else if (num_splits >= 8)  { LAUNCH_V5(8);  }
    else                       { LAUNCH_V5(4);  }
    #undef LAUNCH_V5
}

void run_sparse_attn_decode_coop_v5(
    const void* q,
    const void* main_cache, const int32_t* main_indices, const int32_t* main_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink,
    const int64_t* pos_ptr, const float* cos_sin_ptr, int64_t cs_stride, int fuse_inv_rope,
    float* part_m, float* part_l, float* part_acc, uint32_t* done_cnt, void* out_bf16,
    int num_queries,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int64_t out_stride0, int64_t out_stride1,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale, int has_extra, int has_sink, int num_splits, hipStream_t stream
) {
    if (num_queries <= 0) return;
    #define LAUNCH_CV5(SP, HE, FR) \
        hipLaunchKernelGGL((sparse_attn_decode_coop_v5_kernel<SP, HE, FR>), dim3(num_queries, SP), dim3(512), 0, stream, \
            (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
            (const uint8_t*)extra_cache, extra_indices, extra_indptr, \
            attn_sink, pos_ptr, cos_sin_ptr, \
            part_m, part_l, part_acc, done_cnt, (uint32_t*)out_bf16, \
            q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
            out_stride0 / 2, out_stride1 / 2, cs_stride, \
            main_num_rows, extra_num_rows, main_block_size, extra_block_size, scale, has_sink)

    #define DISP_CV5(SP) do { \
        if (has_extra) { \
            if (fuse_inv_rope) LAUNCH_CV5(SP, true,  true); \
            else               LAUNCH_CV5(SP, true,  false); \
        } else { \
            if (fuse_inv_rope) LAUNCH_CV5(SP, false, true); \
            else               LAUNCH_CV5(SP, false, false); \
        } \
    } while(0)

    if (num_splits <= 1)       { DISP_CV5(1);  }
    else if (num_splits <= 4)  { DISP_CV5(4);  }
    else if (num_splits <= 8)  { DISP_CV5(8);  }
    else if (num_splits <= 16) { DISP_CV5(16); }
    else                       { DISP_CV5(32); }

    #undef DISP_CV5
    #undef LAUNCH_CV5
}
}
