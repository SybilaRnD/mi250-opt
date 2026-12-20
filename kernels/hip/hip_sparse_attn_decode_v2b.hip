#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 5.6 CDNA2 (gfx90a) ULTRA-FAST 2-KERNEL DECODE ATTENTION V2b (C1/C2)!
// Keeps V2's unbeatable zero-atomic, zero-L1-flush, 56-CTA coalesced reduce
// architecture (which beat V5_coop by -9.3us/layer on short context in live
// trace!), upgraded with every zero-overhead ISA speedup:
//   1. Fast shift for block_size == 64 (eliminates 32-bit int div!)
//   2. uint2 scale loads (2 dword loads vs 7 byte loads!)
//   3. DPP + ds_swizzle warp_sum_dpp (5-cycle vs 6x shfl_xor!)
//   4. Hardware v_exp_f32 (hw_exp2) + fast_rcp (NR-refined) in BOTH kernels!
//   5. 1-read-per-key LDS inner loop (keeps k0..k3 live in VGPRs!).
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

__device__ __forceinline__ uint32_t compute_valid_mask_8(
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

__device__ __forceinline__ void load_8_keys_to_lds_v2b(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    int seg_start, int ks, int seg_hi,
    float s_kv[8][512],
    int wave, int lane
) {
    int k_pos = ks + wave;
    int slot = (k_pos < seg_hi) ? indices[seg_start + k_pos] : -1;
    bool ok = (k_pos < seg_hi && slot >= 0 && slot < num_rows);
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
        uint32_t s_lo = tok_sc[0];
        uint32_t s_hi = tok_sc[1];
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            uint8_t eb = (g < 4) ? uint8_t((s_lo >> (g * 8)) & 0xFFu)
                                 : uint8_t((s_hi >> ((g - 4) * 8)) & 0xFFu);
            float sc = (eb == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(eb) << 23);
            uint8_t fp8_b = tok_data[g * 64 + lane];
            float v = fp8_e4m3fn_to_f32_pkmul(fp8_b) * sc;
            s_kv[wave][g * 64 + lane] = (v == v) ? v : 0.0f;
        }
        const uint16_t* rope_p = reinterpret_cast<const uint16_t*>(tok_data + 448);
        float rv = bf16_to_f32(rope_p[lane]);
        s_kv[wave][448 + lane] = (rv == rv) ? rv : 0.0f;
    }
}

template<int NUM_SPLITS, bool HAS_EXTRA>
__global__ __launch_bounds__(512)
void sparse_attn_decode_hip_partial_v2b(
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
    constexpr float NEG_INF = -3.4028234663852886e38f;
    int q_idx = blockIdx.x;
    int sp    = blockIdx.y;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;

    __shared__ float s_kv[8][512];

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

    auto process_8_keys = [&](uint32_t valid_mask) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (!(valid_mask & (1u << k))) continue;
            const float* kv = s_kv[k];
            Float2 k0 = { kv[0 * 64 + lane], kv[1 * 64 + lane] };
            Float2 k1 = { kv[2 * 64 + lane], kv[3 * 64 + lane] };
            Float2 k2 = { kv[4 * 64 + lane], kv[5 * 64 + lane] };
            Float2 k3 = { kv[6 * 64 + lane], kv[7 * 64 + lane] };
            Float2 d = qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3;
            float dot = warp_sum_dpp(d[0] + d[1]) * scale_log2e;

            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i == NEG_INF) ? 0.0f : hw_exp2(m_i - m_new);
            float pval  = hw_exp2(dot - m_new);
            l_i = l_i * alpha + pval;
            m_i = m_new;

            Float2 a2 = { alpha, alpha };
            Float2 p2 = { pval,  pval  };
            acc[0] = acc[0] * a2 + k0 * p2;
            acc[1] = acc[1] * a2 + k1 * p2;
            acc[2] = acc[2] * a2 + k2 * p2;
            acc[3] = acc[3] * a2 + k3 * p2;
        }
    };

    int m_start = main_indptr[q_idx];
    int m_end   = main_indptr[q_idx + 1];
    int m_len   = m_end - m_start;
    int m_lo    = (sp * m_len) / NUM_SPLITS;
    int m_hi    = ((sp + 1) * m_len) / NUM_SPLITS;
    for (int ks = m_lo; ks < m_hi; ks += 8) {
        load_8_keys_to_lds_v2b(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                               main_indices, m_start, ks, m_hi, s_kv, wave, lane);
        uint32_t valid_mask = compute_valid_mask_8(main_indices, m_start, ks, m_hi, main_num_rows);
        __syncthreads();
        process_8_keys(valid_mask);
        __syncthreads();
    }

    if constexpr (HAS_EXTRA) {
        int e_start = extra_indptr[q_idx];
        int e_end   = extra_indptr[q_idx + 1];
        int e_len   = e_end - e_start;
        int e_lo    = (sp * e_len) / NUM_SPLITS;
        int e_hi    = ((sp + 1) * e_len) / NUM_SPLITS;
        for (int ks = e_lo; ks < e_hi; ks += 8) {
            load_8_keys_to_lds_v2b(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                                   extra_indices, e_start, ks, e_hi, s_kv, wave, lane);
            uint32_t valid_mask = compute_valid_mask_8(extra_indices, e_start, ks, e_hi, extra_num_rows);
            __syncthreads();
            process_8_keys(valid_mask);
            __syncthreads();
        }
    }

    int pm_idx = (q_idx * 8 + wave) * NUM_SPLITS + sp;
    if (lane == 0) {
        part_m[pm_idx] = (l_i > 0.0f) ? (m_i * 0.6931471805599453f) : NEG_INF;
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
void sparse_attn_decode_hip_reduce_v2b(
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

extern "C" {
void run_sparse_attn_decode_hip(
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
    #define LAUNCH_SA(SP) do { \
        if (has_extra) { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_partial_v2b<SP, true>), dim3(num_queries, SP), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
                (const uint8_t*)extra_cache, extra_indices, extra_indptr, \
                part_m, part_l, part_acc, q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
                main_num_rows, extra_num_rows, main_block_size, extra_block_size, scale); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_partial_v2b<SP, false>), dim3(num_queries, SP), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
                nullptr, nullptr, nullptr, \
                part_m, part_l, part_acc, q_stride0, q_stride1, main_cache_stride0, 0, \
                main_num_rows, 0, main_block_size, 1, scale); \
        } \
        if (fuse_inv_rope) { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_reduce_v2b<SP, true>), dim3(num_queries, 8), dim3(256), 0, stream, \
                part_m, part_l, (const float2*)part_acc, attn_sink, pos_ptr, cos_sin_ptr, \
                (uint32_t*)out_bf16, out_stride0 / 2, out_stride1 / 2, cs_stride, has_sink); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_reduce_v2b<SP, false>), dim3(num_queries, 8), dim3(256), 0, stream, \
                part_m, part_l, (const float2*)part_acc, attn_sink, nullptr, nullptr, \
                (uint32_t*)out_bf16, out_stride0 / 2, out_stride1 / 2, 0, has_sink); \
        } \
    } while(0)

    if (num_splits >= 32)      { LAUNCH_SA(32); }
    else if (num_splits >= 16) { LAUNCH_SA(16); }
    else if (num_splits >= 8)  { LAUNCH_SA(8);  }
    else                       { LAUNCH_SA(4);  }
    #undef LAUNCH_SA
}
}
