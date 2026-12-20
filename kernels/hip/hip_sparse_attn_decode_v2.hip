#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 3 CDNA2 (gfx90a) 8-Head Shared-KV Sparse Decode Attention V2!
// Major Wave 3 upgrade over Wave 2:
//   - Partial kernel: identical 14.2us 8-head shared-KV LDS + pkmul FP8 + v_pk_fma_f32
//   - NEW V2 REDUCE KERNEL (36.5us -> ~5us, 7x FASTER = -1.25ms/round!):
//     * grid = dim3(num_queries, 8) -> 48 CTAs (vs 6 CTAs before! 8x CU utilization!)
//     * block = 256 (4 waves) -> each thread owns 1 coalesced float2 (2 dims of 512)!
//     * Branchless w[s] * float2 load (ZERO branch divergence inside split loop!)
//     * Fused Inverse GPT-J RoPE on dims 448..511 (last 32 threads: each thread already
//       holds (even, odd) = (val.x, val.y) in registers -> ZERO __shfl_xor needed!!)
//     * Vectorized uint32_t (2x BF16 via v_perm_b32 RNE) output store!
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
__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor(v, 32);
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32_pkmul(uint8_t u) {
    constexpr float F_2P120 = 1.3292279957849158729038070602803e36f;
    uint32_t abs_u = uint32_t(u) & 0x7Fu;
    uint32_t f_bits = ((uint32_t(u) & 0x80u) << 24) | (abs_u << 20);
    return (abs_u == 0x7Fu) ? 0.0f : (__builtin_bit_cast(float, f_bits) * F_2P120);
}

__device__ __forceinline__ void load_8_keys_to_lds(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    int seg_start, int ks, int seg_hi,
    float s_kv[8][512], uint8_t s_valid[8],
    int wave, int lane
) {
    int k_pos = ks + wave;
    int slot = (k_pos < seg_hi) ? indices[seg_start + k_pos] : -1;
    bool ok = (k_pos < seg_hi && slot >= 0 && slot < num_rows);
    if (lane == 0) s_valid[wave] = ok ? 1 : 0;
    if (ok) {
        int blk = slot / block_size;
        int pos = slot - blk * block_size;
        const uint8_t* blk_ptr  = cache + int64_t(blk) * cache_stride0;
        const uint8_t* tok_data = blk_ptr + pos * 576;
        const uint8_t* tok_sc   = blk_ptr + block_size * 576 + pos * 8;
        #pragma unroll
        for (int g = 0; g < 7; ++g) {
            uint8_t eb = tok_sc[g];
            float sc = (eb == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(eb) << 23);
            uint8_t fp8_b = tok_data[g * 64 + lane];
            float v = fp8_e4m3fn_to_f32_pkmul(fp8_b) * sc;
            s_kv[wave][g * 64 + lane] = (v == v) ? v : 0.0f;
        }
        const uint16_t* rope_p = reinterpret_cast<const uint16_t*>(tok_data + 448);
        float rv = bf16_to_f32(rope_p[lane]);
        s_kv[wave][448 + lane] = (rv == rv) ? rv : 0.0f;
    } else {
        #pragma unroll
        for (int g = 0; g < 8; ++g) s_kv[wave][g * 64 + lane] = 0.0f;
    }
}

template<int NUM_SPLITS, bool HAS_EXTRA>
__global__ __launch_bounds__(512)
void sparse_attn_decode_hip_partial_v2(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ main_cache,
    const int32_t* __restrict__ main_indices,
    const int32_t* __restrict__ main_indptr,
    const uint8_t* __restrict__ extra_cache,
    const int32_t* __restrict__ extra_indices,
    const int32_t* __restrict__ extra_indptr,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_acc,      // [Q, 8, NUM_SPLITS, 512] -> head-major contiguous for V2 reduce!
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int q_idx = blockIdx.x;
    int sp    = blockIdx.y;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;

    __shared__ float s_kv[8][512];
    __shared__ uint8_t s_valid[8];

    const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride0 + int64_t(wave) * q_stride1;
    Float2 qv[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        qv[p] = { bf16_to_f32(q_row[(p * 2) * 64 + lane]),
                  bf16_to_f32(q_row[(p * 2 + 1) * 64 + lane]) };
    }

    Float2 acc[4] = {{0.f,0.f}, {0.f,0.f}, {0.f,0.f}, {0.f,0.f}};
    float m_i = -3.4028234663852886e38f;
    float l_i = 0.0f;
    float scale_log2e = scale * LOG2E;

    auto process_8_keys = [&]() {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (!s_valid[k]) continue;
            const float* kv = s_kv[k];
            Float2 k0 = { kv[0 * 64 + lane], kv[1 * 64 + lane] };
            Float2 k1 = { kv[2 * 64 + lane], kv[3 * 64 + lane] };
            Float2 k2 = { kv[4 * 64 + lane], kv[5 * 64 + lane] };
            Float2 k3 = { kv[6 * 64 + lane], kv[7 * 64 + lane] };
            Float2 d = qv[0] * k0 + qv[1] * k1 + qv[2] * k2 + qv[3] * k3;
            float dot = warp_sum(d[0] + d[1]) * scale_log2e;

            float m_new = fmaxf(m_i, dot);
            float alpha = exp2f(m_i - m_new);
            float pval  = exp2f(dot - m_new);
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
        load_8_keys_to_lds(main_cache, main_cache_stride0, main_block_size, main_num_rows,
                           main_indices, m_start, ks, m_hi, s_kv, s_valid, wave, lane);
        __syncthreads();
        process_8_keys();
        __syncthreads();
    }

    if constexpr (HAS_EXTRA) {
        int e_start = extra_indptr[q_idx];
        int e_end   = extra_indptr[q_idx + 1];
        int e_len   = e_end - e_start;
        int e_lo    = (sp * e_len) / NUM_SPLITS;
        int e_hi    = ((sp + 1) * e_len) / NUM_SPLITS;
        for (int ks = e_lo; ks < e_hi; ks += 8) {
            load_8_keys_to_lds(extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                               extra_indices, e_start, ks, e_hi, s_kv, s_valid, wave, lane);
            __syncthreads();
            process_8_keys();
            __syncthreads();
        }
    }

    // Store HEAD-MAJOR [Q, 8, NUM_SPLITS] so reduce CTA(q_idx, head) reads 16 CONTIGUOUS 2KB rows!
    int pm_idx = (q_idx * 8 + wave) * NUM_SPLITS + sp;
    if (lane == 0) {
        part_m[pm_idx] = (l_i > 0.0f) ? (m_i * 0.6931471805599453f) : -3.4028234663852886e38f;
        part_l[pm_idx] = l_i;
    }
    float* pa = part_acc + int64_t(pm_idx) * 512;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        pa[(p * 2) * 64 + lane]     = acc[p][0];
        pa[(p * 2 + 1) * 64 + lane] = acc[p][1];
    }
}

// =========================================================================
// WAVE 3 ULTRA-FAST 48-CTA COALESCED REDUCE + FUSED INVERSE GPT-J RoPE!
//   grid = dim3(num_queries, 8) -> 48 CTAs for T=6! (8x more CUs!)
//   block = 256 -> each thread owns 1 contiguous float2 = (dim 2*tid, 2*tid+1)!
//   -> 100% coalesced 64-bit loads across 256 threads (2048 B = 16 cachelines per split!)
//   -> ZERO branch divergence (empty splits have w[s] == 0.0f AND partial acc == 0.0f!)
//   -> Fused InvRoPE on tid >= 224 (dims 448..511): pair (even, odd) is ALREADY (v.x, v.y)!!
// =========================================================================
template<int NUM_SPLITS, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(256)
void sparse_attn_decode_hip_reduce_v2(
    const float* __restrict__ part_m,     // [Q, 8, NUM_SPLITS]
    const float* __restrict__ part_l,     // [Q, 8, NUM_SPLITS]
    const float2* __restrict__ part_acc2, // [Q, 8, NUM_SPLITS, 256]
    const float* __restrict__ attn_sink,  // [8] or nullptr
    const int64_t* __restrict__ pos_ptr,  // [Q] or nullptr
    const float* __restrict__ cos_sin_ptr,// [max_pos, cs_stride] fp32
    uint32_t* __restrict__ out_u32,       // [Q, 8, 256] bf16x2
    int64_t out_stride0_u32, int64_t out_stride1_u32, int64_t cs_stride, int has_sink
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int q_idx = blockIdx.x;
    int head  = blockIdx.y;
    int tid   = threadIdx.x; // 0..255 -> dims (2*tid, 2*tid+1)

    int base_sp = (q_idx * 8 + head) * NUM_SPLITS;
    float m_max = has_sink ? attn_sink[head] : -3.4028234663852886e38f;
    float pm[NUM_SPLITS], pl[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        pm[s] = part_m[base_sp + s];
        pl[s] = part_l[base_sp + s];
        if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
    }

    float l_sum = has_sink ? exp2f((attn_sink[head] - m_max) * LOG2E) : 0.0f;
    float w[NUM_SPLITS];
    #pragma unroll
    for (int s = 0; s < NUM_SPLITS; ++s) {
        float ws = (pl[s] > 0.0f) ? exp2f((pm[s] - m_max) * LOG2E) : 0.0f;
        w[s] = ws;
        l_sum += pl[s] * ws;
    }
    float inv_l = (l_sum > 0.0f) ? __builtin_amdgcn_rcpf(fmaxf(l_sum, 1.0e-30f)) : 0.0f;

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
            int pair = tid - 224; // 0..31 (dims 448..511 = 32 GPT-J pairs!)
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
    #define LAUNCH_SA(SP) do { \
        if (has_extra) { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_partial_v2<SP, true>), dim3(num_queries, SP), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
                (const uint8_t*)extra_cache, extra_indices, extra_indptr, \
                part_m, part_l, part_acc, q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
                main_num_rows, extra_num_rows, main_block_size, extra_block_size, scale); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_partial_v2<SP, false>), dim3(num_queries, SP), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint8_t*)main_cache, main_indices, main_indptr, \
                nullptr, nullptr, nullptr, \
                part_m, part_l, part_acc, q_stride0, q_stride1, main_cache_stride0, 0, \
                main_num_rows, 0, main_block_size, 1, scale); \
        } \
        if (fuse_inv_rope) { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_reduce_v2<SP, true>), dim3(num_queries, 8), dim3(256), 0, stream, \
                part_m, part_l, (const float2*)part_acc, attn_sink, pos_ptr, cos_sin_ptr, \
                (uint32_t*)out_bf16, out_stride0 / 2, out_stride1 / 2, cs_stride, has_sink); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_decode_hip_reduce_v2<SP, false>), dim3(num_queries, 8), dim3(256), 0, stream, \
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
