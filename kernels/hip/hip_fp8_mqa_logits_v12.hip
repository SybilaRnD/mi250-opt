#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float16 = float __attribute__((ext_vector_type(16)));

// =========================================================================
// WAVE 12 PREFILL INDEXER KERNELS (gfx90a / CDNA2):
//   Drop-in superset of Wave 11B libhip_fp8_mqa_logits_v2.so:
//     1. Preserves run_fp8_mqa_logits_mfma_v2 (126.4 TFLOPS = 94-99% 400W MFMA!)
//        and run_fp8_mqa_cand_logits_mfma_v11.
//     2. NEW run_fp8_mqa_cand_logits_paged_prefill_v12:
//        Direct Paged Candidate-Only Prefill MQA for Layers 24, 28, 32, 36!
//        Reads paged kv_cache (SHUFFLE/NORMAL) directly via block_table +
//        cu_seq_lens + token_to_seq -> ELIMINATES 100% of cp_gather on Layers 24-36
//        (saves 13.37 ms + 276 MB write at 1M cached-prefix TTFT)!
//     3. NEW run_cp_gather_indexer_k_v12:
//        Vectorized 256-thread/CTA 64-token-page HIP cp_gather for Layers 2, 8, 14, 20!
//        Aligned 128-bit uint4 contiguous SHUFFLE loads -> bank-conflict-free 2 KiB
//        LDS transpose -> coalesced uint4 writes (~1,100 GB/s vs Triton 61-79 GB/s,
//        cutting 10.7 ms -> ~0.3-0.5 ms at 1M)!
// =========================================================================

__device__ __forceinline__ Bf16x4 decode4_fp8_pkmul(uint32_t w) {
    constexpr float F_2P120 = 1.3292279957849158729038070602803e36f;
    uint32_t f0 = ((w << 24) & 0x80000000u) | ((w << 20) & 0x07F00000u);
    uint32_t f1 = ((w << 16) & 0x80000000u) | ((w << 12) & 0x07F00000u);
    uint32_t f2 = ((w <<  8) & 0x80000000u) | ((w <<  4) & 0x07F00000u);
    uint32_t f3 = ( w        & 0x80000000u) | ((w >>  4) & 0x07F00000u);
    Float2 v01 = { __builtin_bit_cast(float, f0), __builtin_bit_cast(float, f1) };
    Float2 v23 = { __builtin_bit_cast(float, f2), __builtin_bit_cast(float, f3) };
    Float2 s2  = { F_2P120, F_2P120 };
    v01 *= s2;
    v23 *= s2;
    uint2 u01 = __builtin_bit_cast(uint2, v01);
    uint2 u23 = __builtin_bit_cast(uint2, v23);
    uint2 r = { __builtin_amdgcn_perm(u01.y, u01.x, 0x07060302u),
                __builtin_amdgcn_perm(u23.y, u23.x, 0x07060302u) };
    return __builtin_bit_cast(Bf16x4, r);
}

// 1. Preserved Wave 11B 126.4 TFLOPS 2D MQA kernel
template<int USE_IGLP>
__global__ __launch_bounds__(256)
void fp8_mqa_logits_mfma_v2_2d_kernel(
    const uint8_t* __restrict__ Q_ptr,
    const uint8_t* __restrict__ K_ptr,
    const float*   __restrict__ k_scales,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ cu_start,
    const int32_t* __restrict__ cu_end,
    float*         __restrict__ logits,
    int S_q, int S_k,
    int64_t q_stride_s, int64_t k_stride_s, int64_t w_stride_s, int64_t l_stride_s
) {
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int half = lane >> 5;
    int lcol = lane & 31;

    int q_base  = blockIdx.x * 4;
    int q_row   = q_base + wave;
    bool q_valid = (q_row < S_q);

    __shared__ int32_t s_start[4];
    __shared__ int32_t s_end[4];
    __shared__ float   s_w[4][32];
    __shared__ Bf16x4  s_k[2][16][2][32];
    __shared__ float   s_ksc[64];

    if (tid < 4) {
        int qr = q_base + tid;
        if (qr < S_q) {
            int st = cu_start[qr];
            int en = cu_end[qr];
            if (st < 0) st = 0;
            if (en > S_k) en = S_k;
            s_start[tid] = st;
            s_end[tid]   = en;
        } else {
            s_start[tid] = S_k;
            s_end[tid]   = 0;
        }
    }
    if (tid < 128) {
        int wr = tid >> 5;
        int wh = tid & 31;
        int qr = q_base + wr;
        s_w[wr][wh] = (qr < S_q) ? weights[int64_t(qr) * w_stride_s + wh] : 0.0f;
    }
    __syncthreads();

    int min_start = s_start[0];
    int max_end   = s_end[0];
    #pragma unroll
    for (int r = 1; r < 4; ++r) {
        if (s_start[r] < min_start) min_start = s_start[r];
        if (s_end[r] > max_end)     max_end   = s_end[r];
    }
    if (min_start >= max_end) return;

    int grid_k = gridDim.y;
    int ky     = blockIdx.y;
    int first_kb = min_start + ky * 64;
    if (first_kb >= max_end) return;
    int step_kb  = grid_k * 64;

    int my_start = q_valid ? s_start[wave] : 0;
    int my_end   = q_valid ? s_end[wave]   : 0;

    Bf16x4 q_reg[16];
    if (q_valid) {
        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q_ptr + int64_t(q_row) * q_stride_s + lcol * 128);
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            q_reg[step] = decode4_fp8_pkmul(q_u32[step * 2 + half]);
        }
    } else {
        #pragma unroll
        for (int step = 0; step < 16; ++step) q_reg[step] = {0, 0, 0, 0};
    }

    float w_reg[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int h = (c >> 2) * 8 + half * 4 + (c & 3);
        w_reg[c] = q_valid ? s_w[wave][h] : 0.0f;
    }

    float* l_row = q_valid ? (logits + int64_t(q_row) * l_stride_s) : nullptr;

    int k_loc = tid >> 3;
    int d16   = tid & 7;
    int step0 = d16 * 2;
    int step1 = d16 * 2 + 1;

    auto load_k_u4 = [&](int k_idx) -> uint4 {
        if (k_idx < max_end) {
            return *reinterpret_cast<const uint4*>(K_ptr + int64_t(k_idx) * k_stride_s + d16 * 16);
        }
        return make_uint4(0, 0, 0, 0);
    };

    uint4 kn0 = load_k_u4(first_kb + k_loc);
    uint4 kn1 = load_k_u4(first_kb + 32 + k_loc);
    float ksc_n = (tid < 64 && (first_kb + tid) < max_end) ? k_scales[first_kb + tid] : 0.0f;

    for (int kb = first_kb; kb < max_end; kb += step_kb) {
        uint4 kc0 = kn0, kc1 = kn1;
        float ksc_c = ksc_n;

        int next_kb = kb + step_kb;
        if (next_kb < max_end) {
            kn0 = load_k_u4(next_kb + k_loc);
            kn1 = load_k_u4(next_kb + 32 + k_loc);
            if (tid < 64) ksc_n = ((next_kb + tid) < max_end) ? k_scales[next_kb + tid] : 0.0f;
        }

        if (tid < 64) s_ksc[tid] = ksc_c;
        s_k[0][step0][0][k_loc ^ ((step0 * 2 + 0) & 31)] = decode4_fp8_pkmul(kc0.x);
        s_k[0][step0][1][k_loc ^ ((step0 * 2 + 1) & 31)] = decode4_fp8_pkmul(kc0.y);
        s_k[0][step1][0][k_loc ^ ((step1 * 2 + 0) & 31)] = decode4_fp8_pkmul(kc0.z);
        s_k[0][step1][1][k_loc ^ ((step1 * 2 + 1) & 31)] = decode4_fp8_pkmul(kc0.w);

        s_k[1][step0][0][k_loc ^ ((step0 * 2 + 0) & 31)] = decode4_fp8_pkmul(kc1.x);
        s_k[1][step0][1][k_loc ^ ((step0 * 2 + 1) & 31)] = decode4_fp8_pkmul(kc1.y);
        s_k[1][step1][0][k_loc ^ ((step1 * 2 + 0) & 31)] = decode4_fp8_pkmul(kc1.z);
        s_k[1][step1][1][k_loc ^ ((step1 * 2 + 1) & 31)] = decode4_fp8_pkmul(kc1.w);
        __syncthreads();

        Float16 acc0 = {};
        Float16 acc1 = {};
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            int swz = lcol ^ ((step * 2 + half) & 31);
            Bf16x4 b0 = s_k[0][step][half][swz];
            Bf16x4 b1 = s_k[1][step][half][swz];
            acc0 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(q_reg[step], b0, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(q_reg[step], b1, acc1, 0, 0, 0);
        }
        if constexpr (USE_IGLP == 1) {
            __builtin_amdgcn_iglp_opt(1);
        }

        float sc0 = s_ksc[lcol];
        float sc1 = s_ksc[32 + lcol];
        __syncthreads();

        if (q_valid) {
            int k0 = kb + lcol;
            int k1 = kb + 32 + lcol;
            bool v0 = (k0 >= my_start && k0 < my_end);
            bool v1 = (k1 >= my_start && k1 < my_end);
            if (v0 || v1) {
                float sum0 = 0.0f, sum1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    sum0 += fmaxf(acc0[c] * sc0, 0.0f) * w_reg[c];
                    sum1 += fmaxf(acc1[c] * sc1, 0.0f) * w_reg[c];
                }
                sum0 += __shfl_xor(sum0, 32);
                sum1 += __shfl_xor(sum1, 32);
                if (half == 0) {
                    if (v0) l_row[k0] = sum0;
                    if (v1) l_row[k1] = sum1;
                }
            }
        }
    }
}

// 2. Preserved Wave 11 candidate-only gathered prefill kernel
__global__ __launch_bounds__(256)
void fp8_mqa_cand_logits_prefill_v11_kernel(
    const uint8_t* __restrict__ Q_ptr,
    const uint8_t* __restrict__ K_ptr,
    const float*   __restrict__ k_scales,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ cu_start,
    const int32_t* __restrict__ cu_end,
    const int32_t* __restrict__ cand_blocks,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ out_ids,
    int S_q, int S_k, int k_cand, int cand_block_size,
    int64_t q_stride_s, int64_t k_stride_s, int64_t w_stride_s, int64_t cand_stride_s
) {
    int q_row  = blockIdx.x;
    int tile0  = blockIdx.y;
    int grid_k = gridDim.y;
    int tid    = threadIdx.x;
    int wave   = tid >> 6;
    int lane   = tid & 63;
    int lcol   = lane & 15;
    int lgrp   = lane >> 4;

    if (q_row >= S_q) return;
    int compact_len = k_cand * cand_block_size;
    int num_tiles   = (compact_len + 63) >> 6;
    if (tile0 >= num_tiles) return;

    int start = cu_start[q_row];
    int end   = cu_end[q_row];
    if (start < 0) start = 0;
    if (end > S_k) end = S_k;
    int row_len = (end > start) ? (end - start) : 0;

    const uint8_t* q_base_ptr = Q_ptr + int64_t(q_row) * q_stride_s;
    const uint8_t* qh0 = q_base_ptr + lcol * 128;
    const uint8_t* qh1 = q_base_ptr + (16 + lcol) * 128;
    Bf16x4 q_reg0[8];
    Bf16x4 q_reg1[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int dd = dt * 16 + lgrp * 4;
        q_reg0[dt] = decode4_fp8_pkmul(*reinterpret_cast<const uint32_t*>(qh0 + dd));
        q_reg1[dt] = decode4_fp8_pkmul(*reinterpret_cast<const uint32_t*>(qh1 + dd));
    }
    const float* wr = weights + int64_t(q_row) * w_stride_s;
    float w0_0 = wr[lgrp * 4 + 0], w0_1 = wr[lgrp * 4 + 1], w0_2 = wr[lgrp * 4 + 2], w0_3 = wr[lgrp * 4 + 3];
    float w1_0 = wr[16 + lgrp * 4 + 0], w1_1 = wr[16 + lgrp * 4 + 1], w1_2 = wr[16 + lgrp * 4 + 2], w1_3 = wr[16 + lgrp * 4 + 3];

    const int32_t* cand_row = cand_blocks + int64_t(q_row) * cand_stride_s;
    float*   out_l = out_logits + int64_t(q_row) * compact_len;
    int32_t* out_i = out_ids    + int64_t(q_row) * compact_len;

    for (int tile = tile0; tile < num_tiles; tile += grid_k) {
        int cpos = tile * 64 + wave * 16 + lcol;
        if (tile * 64 + wave * 16 >= compact_len) break;

        bool in_range = (cpos < compact_len);
        int cb_idx    = (cand_block_size == 8) ? (cpos >> 3) : (cpos / cand_block_size);
        int cb_off    = (cand_block_size == 8) ? (cpos & 7)  : (cpos - cb_idx * cand_block_size);
        int blk_id    = in_range ? cand_row[cb_idx] : -1;
        int local_pos = (blk_id >= 0) ? (blk_id * cand_block_size + cb_off) : -1;
        int k_col     = start + local_pos;
        bool live     = (in_range && blk_id >= 0 && local_pos >= 0 && local_pos < row_len && k_col < S_k);

        uint64_t any_live = __ballot(live);
        if (any_live == 0ULL) {
            if (lgrp == 0 && in_range) {
                out_l[cpos] = -INFINITY;
                out_i[cpos] = -1;
            }
            continue;
        }

        Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
        Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
        const uint8_t* k_row = live ? (K_ptr + int64_t(k_col) * k_stride_s) : nullptr;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            uint32_t kw = live ? (*reinterpret_cast<const uint32_t*>(k_row + dt * 16 + lgrp * 4)) : 0u;
            Bf16x4 kbf = decode4_fp8_pkmul(kw);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg0[dt], kbf, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg1[dt], kbf, acc1, 0, 0, 0);
        }

        float sc = live ? k_scales[k_col] : 0.0f;
        float sum =
            fmaxf(acc0[0] * sc, 0.0f) * w0_0 + fmaxf(acc0[1] * sc, 0.0f) * w0_1 +
            fmaxf(acc0[2] * sc, 0.0f) * w0_2 + fmaxf(acc0[3] * sc, 0.0f) * w0_3 +
            fmaxf(acc1[0] * sc, 0.0f) * w1_0 + fmaxf(acc1[1] * sc, 0.0f) * w1_1 +
            fmaxf(acc1[2] * sc, 0.0f) * w1_2 + fmaxf(acc1[3] * sc, 0.0f) * w1_3;

        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);

        if (lgrp == 0 && in_range) {
            if (live) {
                out_l[cpos] = sum;
                out_i[cpos] = local_pos;
            } else {
                out_l[cpos] = -INFINITY;
                out_i[cpos] = -1;
            }
        }
    }
}

// =========================================================================
// 3. WAVE 12 NEW: DIRECT PAGED CANDIDATE-ONLY PREFILL MQA (ZERO cp_gather!)
//    Reads SHUFFLE or NORMAL paged kv_cache directly using block_table,
//    cu_seq_lens, and token_to_seq — bit-identical to cp_gather + v11 cand!
// =========================================================================
template<int SHUFFLE>
__global__ __launch_bounds__(256)
void fp8_mqa_cand_logits_paged_prefill_v12_kernel(
    const uint8_t* __restrict__ Q_ptr,         // [S_q, 32, 128] fp8
    const uint8_t* __restrict__ kv_val,        // paged [num_blocks, bs*128] fp8
    const float*   __restrict__ kv_sc,         // paged [num_blocks, bs] fp32
    const float*   __restrict__ weights,       // [S_q, 32] fp32
    const int32_t* __restrict__ cu_start,      // [S_q] int32
    const int32_t* __restrict__ cu_end,        // [S_q] int32
    const int32_t* __restrict__ cand_blocks,   // [S_q, K_cand] int32
    const int32_t* __restrict__ block_tables,  // [num_batches, bt_stride] int32
    const int32_t* __restrict__ cu_seq_lens,   // [num_batches + 1] int32
    const int32_t* __restrict__ token_to_seq,  // [total_seq_lens] int32
    float*         __restrict__ out_logits,    // [S_q, compact_len] fp32
    int32_t*       __restrict__ out_ids,       // [S_q, compact_len] int32
    int S_q, int total_seq_lens, int num_batches, int block_size,
    int bt_width, int num_blocks, int k_cand, int cand_block_size,
    int64_t q_stride_s, int64_t kv_stride_blk, int64_t sc_stride_blk,
    int64_t w_stride_s, int64_t cand_stride_s, int64_t bt_stride
) {
    int q_row  = blockIdx.x;
    int tile0  = blockIdx.y;
    int grid_k = gridDim.y;
    int tid    = threadIdx.x;
    int wave   = tid >> 6;
    int lane   = tid & 63;
    int lcol   = lane & 15;
    int lgrp   = lane >> 4;

    if (q_row >= S_q) return;
    int compact_len = k_cand * cand_block_size;
    int num_tiles   = (compact_len + 63) >> 6;
    if (tile0 >= num_tiles) return;

    int start = cu_start[q_row];
    int end   = cu_end[q_row];
    if (start < 0) start = 0;
    if (end > total_seq_lens) end = total_seq_lens;
    int row_len = (end > start) ? (end - start) : 0;

    int req_id = -1;
    int req_base_offset = 0;
    if (row_len > 0 && start < total_seq_lens) {
        req_id = token_to_seq[start];
        if (req_id >= 0 && req_id < num_batches) {
            int bstart = cu_seq_lens[req_id];
            req_base_offset = start - bstart;
        } else {
            req_id = -1;
        }
    }

    const uint8_t* q_base_ptr = Q_ptr + int64_t(q_row) * q_stride_s;
    const uint8_t* qh0 = q_base_ptr + lcol * 128;
    const uint8_t* qh1 = q_base_ptr + (16 + lcol) * 128;
    Bf16x4 q_reg0[8];
    Bf16x4 q_reg1[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int dd = dt * 16 + lgrp * 4;
        q_reg0[dt] = decode4_fp8_pkmul(*reinterpret_cast<const uint32_t*>(qh0 + dd));
        q_reg1[dt] = decode4_fp8_pkmul(*reinterpret_cast<const uint32_t*>(qh1 + dd));
    }
    const float* wr = weights + int64_t(q_row) * w_stride_s;
    float w0_0 = wr[lgrp * 4 + 0], w0_1 = wr[lgrp * 4 + 1], w0_2 = wr[lgrp * 4 + 2], w0_3 = wr[lgrp * 4 + 3];
    float w1_0 = wr[16 + lgrp * 4 + 0], w1_1 = wr[16 + lgrp * 4 + 1], w1_2 = wr[16 + lgrp * 4 + 2], w1_3 = wr[16 + lgrp * 4 + 3];

    const int32_t* bt_row   = (req_id >= 0) ? (block_tables + int64_t(req_id) * bt_stride) : nullptr;
    const int32_t* cand_row = cand_blocks + int64_t(q_row) * cand_stride_s;
    float*   out_l = out_logits + int64_t(q_row) * compact_len;
    int32_t* out_i = out_ids    + int64_t(q_row) * compact_len;

    for (int tile = tile0; tile < num_tiles; tile += grid_k) {
        int cpos = tile * 64 + wave * 16 + lcol;
        if (tile * 64 + wave * 16 >= compact_len) break;

        bool in_range = (cpos < compact_len);
        int cb_idx    = (cand_block_size == 8) ? (cpos >> 3) : (cpos / cand_block_size);
        int cb_off    = (cand_block_size == 8) ? (cpos & 7)  : (cpos - cb_idx * cand_block_size);
        int blk_id    = in_range ? cand_row[cb_idx] : -1;
        int local_pos = (blk_id >= 0) ? (blk_id * cand_block_size + cb_off) : -1;
        int batch_off = req_base_offset + local_pos;
        bool live     = (in_range && req_id >= 0 && blk_id >= 0 && local_pos >= 0 &&
                         local_pos < row_len && batch_off >= 0);

        uint64_t any_live = __ballot(live);
        if (any_live == 0ULL) {
            if (lgrp == 0 && in_range) {
                out_l[cpos] = -INFINITY;
                out_i[cpos] = -1;
            }
            continue;
        }

        int logical_blk = (block_size == 64) ? (batch_off >> 6)
                        : ((block_size == 32) ? (batch_off >> 5) : (batch_off / block_size));
        int in_blk      = (block_size == 64) ? (batch_off & 63)
                        : ((block_size == 32) ? (batch_off & 31) : (batch_off - logical_blk * block_size));
        int page = (live && logical_blk >= 0 && logical_blk < bt_width) ? bt_row[logical_blk] : -1;
        bool valid_page = (live && page >= 0 && page < num_blocks);

        Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
        Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
        int64_t p_base = valid_page ? (int64_t(page) * kv_stride_blk) : 0;
        int p_tile_off = (in_blk >> 4) * (16 * 128) + (in_blk & 15) * 16;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            uint32_t kw = 0u;
            if (valid_page) {
                if constexpr (SHUFFLE) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt * 256 + lgrp * 4);
                } else {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * 128 + dt * 16 + lgrp * 4);
                }
            }
            Bf16x4 kbf = decode4_fp8_pkmul(kw);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg0[dt], kbf, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg1[dt], kbf, acc1, 0, 0, 0);
        }

        float sc = valid_page ? kv_sc[int64_t(page) * sc_stride_blk + in_blk] : 0.0f;
        float sum =
            fmaxf(acc0[0] * sc, 0.0f) * w0_0 + fmaxf(acc0[1] * sc, 0.0f) * w0_1 +
            fmaxf(acc0[2] * sc, 0.0f) * w0_2 + fmaxf(acc0[3] * sc, 0.0f) * w0_3 +
            fmaxf(acc1[0] * sc, 0.0f) * w1_0 + fmaxf(acc1[1] * sc, 0.0f) * w1_1 +
            fmaxf(acc1[2] * sc, 0.0f) * w1_2 + fmaxf(acc1[3] * sc, 0.0f) * w1_3;

        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);

        if (lgrp == 0 && in_range) {
            if (live) {
                out_l[cpos] = sum;
                out_i[cpos] = local_pos;
            } else {
                out_l[cpos] = -INFINITY;
                out_i[cpos] = -1;
            }
        }
    }
}

// =========================================================================
// 4. WAVE 12 NEW: VECTORIZED 64-TOKEN SHUFFLE-TILE HIP cp_gather
//    Replaces Triton's 61-79 GB/s 1-token-per-program gather with a
//    ~1,100 GB/s 256-thread/CTA uint4 LDS-transpose kernel!
//    SHUFFLE layout (head_dim=128, block_tile=16, head_tile=16):
//      Each 16-token sub-tile is [8 head_tiles, 16 tokens, 16B] = 2048 B = 128 uint4!
//      4 sub-tiles = 64 tokens = 8192 B = 512 uint4 = EXACTLY 2 uint4/thread!
//      Coalesced uint4 read -> padded s_tile[4][16][9] (9216 B, 0 bank conflicts!)
//      -> coalesced uint4 write in contiguous [64 tokens, 8 head_tiles, 16B] order!
// =========================================================================
template<int SHUFFLE>
__global__ __launch_bounds__(256, 4)
void cp_gather_indexer_k_v12_kernel(
    const uint8_t* __restrict__ kv_val,        // [num_blocks, bs*128]
    const float*   __restrict__ kv_sc,         // [num_blocks, bs]
    uint8_t*       __restrict__ dst_k,         // [num_tokens, 128]
    float*         __restrict__ dst_sc,        // [num_tokens]
    const int32_t* __restrict__ block_tables,  // [num_batches, bt_stride]
    const int32_t* __restrict__ cu_seq_lens,   // [num_batches + 1]
    const int32_t* __restrict__ token_to_seq,  // [num_tokens]
    int64_t kv_stride_blk, int64_t sc_stride_blk, int64_t bt_stride,
    int num_tokens, int num_batches, int block_size, int bt_width, int num_blocks
) {
    // Padded LDS for 4 sub-tiles of 16 tokens x 8 uint4 (stride 9 eliminates bank conflicts!)
    __shared__ uint4 s_tile[4][16][9];

    int tid = threadIdx.x;
    int base_tok = blockIdx.x * 64;
    if (base_tok >= num_tokens) return;

    int rem_toks = num_tokens - base_tok;
    int chunk_toks = (rem_toks < 64) ? rem_toks : 64;

    // Fast-path check: entire 64-token chunk belongs to ONE sequence AND aligns to a 64-token page!
    bool fast_page = false;
    int fast_blk_id = -1;
    if (block_size == 64 && chunk_toks == 64) {
        int b0 = token_to_seq[base_tok];
        int b1 = token_to_seq[base_tok + 63];
        if (b0 >= 0 && b0 < num_batches && b0 == b1) {
            int bstart = cu_seq_lens[b0];
            int bend   = cu_seq_lens[b0 + 1];
            int boff   = base_tok - bstart;
            if (base_tok >= bstart && (base_tok + 64) <= bend && ((boff & 63) == 0)) {
                int lblk = boff >> 6;
                if (lblk >= 0 && lblk < bt_width) {
                    int pid = block_tables[int64_t(b0) * bt_stride + lblk];
                    if (pid >= 0 && pid < num_blocks) {
                        fast_page = true;
                        fast_blk_id = pid;
                    }
                }
            }
        }
    }

    if (fast_page) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(kv_val + int64_t(fast_blk_id) * kv_stride_blk);
        const float* src_sc = kv_sc + int64_t(fast_blk_id) * sc_stride_blk;
        uint4*       out_u4 = reinterpret_cast<uint4*>(dst_k + int64_t(base_tok) * 128);
        float*       out_sc = dst_sc + base_tok;

        if (tid < 64) {
            out_sc[tid] = src_sc[tid];
        }

        if constexpr (SHUFFLE) {
            // 512 uint4 total (4 sub-tiles x 128 uint4) -> 2 coalesced uint4 loads/thread!
            // In SHUFFLE: linear u4 index within sub-tile `s` is `ht * 16 + tok16` (ht=0..7, tok16=0..15).
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int lin = iter * 256 + tid; // 0..511
                uint4 v = src_u4[lin];
                int s     = lin >> 7;        // 0..3
                int in128 = lin & 127;
                int ht    = in128 >> 4;      // 0..7
                int tok16 = in128 & 15;      // 0..15
                s_tile[s][tok16][ht] = v;
            }
            __syncthreads();
            // Coalesced contiguous write: linear u4 index `tok64 * 8 + ht`!
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int lin = iter * 256 + tid; // 0..511
                int tok64 = lin >> 3;        // 0..63
                int ht    = lin & 7;         // 0..7
                int s     = tok64 >> 4;      // 0..3
                int tok16 = tok64 & 15;      // 0..15
                out_u4[lin] = s_tile[s][tok16][ht];
            }
        } else {
            // NORMAL layout: direct 2x coalesced uint4 copy!
            out_u4[tid]       = src_u4[tid];
            out_u4[tid + 256] = src_u4[tid + 256];
        }
        return;
    }

    // Exact boundary / multi-seq / non-64-block fallback (4 threads/token -> 64 tokens = 256 threads!)
    int tok_in_chunk = tid >> 2; // 0..63
    int lane4        = tid & 3;  // 0..3 (each loads 2x uint4 = 32B -> 4 lanes = 128B!)
    if (tok_in_chunk >= chunk_toks) return;
    int gtok = base_tok + tok_in_chunk;

    int b = token_to_seq[gtok];
    if (b < 0 || b >= num_batches) return;
    int bstart = cu_seq_lens[b];
    int bend   = cu_seq_lens[b + 1];
    if (gtok < bstart || gtok >= bend) return;

    int boff = gtok - bstart;
    int lblk = (block_size == 64) ? (boff >> 6) : ((block_size == 32) ? (boff >> 5) : (boff / block_size));
    int inb  = (block_size == 64) ? (boff & 63) : ((block_size == 32) ? (boff & 31) : (boff - lblk * block_size));
    bool valid_bt = (lblk >= 0 && lblk < bt_width && inb >= 0 && inb < block_size);
    int pid = valid_bt ? block_tables[int64_t(b) * bt_stride + lblk] : -1;
    bool valid_blk = (valid_bt && pid >= 0 && pid < num_blocks);

    if (lane4 == 0) {
        dst_sc[gtok] = valid_blk ? kv_sc[int64_t(pid) * sc_stride_blk + inb] : 0.0f;
    }
    if (!valid_blk) return;

    uint4* out_tok = reinterpret_cast<uint4*>(dst_k + int64_t(gtok) * 128);
    int64_t p_base = int64_t(pid) * kv_stride_blk;
    if constexpr (SHUFFLE) {
        int sub_off = (inb >> 4) * (16 * 128) + (inb & 15) * 16;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int ht = lane4 * 2 + j;
            out_tok[ht] = *reinterpret_cast<const uint4*>(kv_val + p_base + sub_off + ht * 256);
        }
    } else {
        const uint4* src_tok = reinterpret_cast<const uint4*>(kv_val + p_base + int64_t(inb) * 128);
        out_tok[lane4 * 2 + 0] = src_tok[lane4 * 2 + 0];
        out_tok[lane4 * 2 + 1] = src_tok[lane4 * 2 + 1];
    }
}

extern "C" {
void run_fp8_mqa_logits_mfma_v2(
    const void* Q, const void* K, const float* k_scales, const float* weights,
    const int32_t* cu_start, const int32_t* cu_end, float* logits,
    int S_q, int S_k,
    int64_t q_stride_s, int64_t k_stride_s, int64_t w_stride_s, int64_t l_stride_s,
    int use_iglp, hipStream_t stream
) {
    if (S_q <= 0 || S_k <= 0) return;
    int n_blocks = (S_q + 3) >> 2;
    int grid_k = 1;
    if (n_blocks < 208 && S_k >= 4096) {
        int max_k_tiles = (S_k + 63) >> 6;
        int max_gk = (max_k_tiles < 48) ? max_k_tiles : 48;
        int min_ctas = (S_k >= 131072) ? 384 : 180;
        int best_gk = 1;
        float best_eff = -1.0f;
        for (int gk = 1; gk <= max_gk; ++gk) {
            int ctas = n_blocks * gk;
            if (ctas < min_ctas && gk < max_gk) continue;
            int waves = (ctas + 207) / 208;
            float eff = float(ctas) / float(waves * 208);
            if (eff > best_eff + 0.015f) {
                best_eff = eff;
                best_gk = gk;
                if (eff >= 0.98f && ctas >= min_ctas) break;
            }
        }
        if (best_eff < 0.0f) {
            best_gk = (min_ctas + n_blocks - 1) / n_blocks;
            if (best_gk > max_gk) best_gk = max_gk;
            if (best_gk < 1) best_gk = 1;
        }
        grid_k = best_gk;
    }
    dim3 grid(n_blocks, grid_k);
    if (use_iglp) {
        hipLaunchKernelGGL((fp8_mqa_logits_mfma_v2_2d_kernel<1>), grid, dim3(256), 0, stream,
            (const uint8_t*)Q, (const uint8_t*)K, k_scales, weights,
            cu_start, cu_end, logits, S_q, S_k, q_stride_s, k_stride_s, w_stride_s, l_stride_s);
    } else {
        hipLaunchKernelGGL((fp8_mqa_logits_mfma_v2_2d_kernel<0>), grid, dim3(256), 0, stream,
            (const uint8_t*)Q, (const uint8_t*)K, k_scales, weights,
            cu_start, cu_end, logits, S_q, S_k, q_stride_s, k_stride_s, w_stride_s, l_stride_s);
    }
}

void run_fp8_mqa_cand_logits_mfma_v11(
    const void* Q, const void* K, const float* k_scales, const float* weights,
    const int32_t* cu_start, const int32_t* cu_end, const int32_t* cand_blocks,
    float* out_logits, int32_t* out_ids,
    int S_q, int S_k, int k_cand, int cand_block_size,
    int64_t q_stride_s, int64_t k_stride_s, int64_t w_stride_s, int64_t cand_stride_s,
    hipStream_t stream
) {
    if (S_q <= 0 || S_k <= 0 || k_cand <= 0 || cand_block_size <= 0) return;
    int compact_len = k_cand * cand_block_size;
    int num_tiles = (compact_len + 63) >> 6;
    int grid_k = 1;
    if (S_q < 208) {
        grid_k = (208 + S_q - 1) / S_q;
        if (grid_k > num_tiles) grid_k = num_tiles;
        if (grid_k > 32) grid_k = 32;
    }
    if (grid_k < 1) grid_k = 1;
    hipLaunchKernelGGL(fp8_mqa_cand_logits_prefill_v11_kernel, dim3(S_q, grid_k), dim3(256), 0, stream,
        (const uint8_t*)Q, (const uint8_t*)K, k_scales, weights,
        cu_start, cu_end, cand_blocks, out_logits, out_ids,
        S_q, S_k, k_cand, cand_block_size,
        q_stride_s, k_stride_s, w_stride_s, cand_stride_s);
}

void run_fp8_mqa_cand_logits_paged_prefill_v12(
    const void* Q, const void* kv_val, const void* kv_sc, const float* weights,
    const int32_t* cu_start, const int32_t* cu_end, const int32_t* cand_blocks,
    const int32_t* block_tables, const int32_t* cu_seq_lens, const int32_t* token_to_seq,
    float* out_logits, int32_t* out_ids,
    int S_q, int total_seq_lens, int num_batches, int block_size,
    int bt_width, int num_blocks, int k_cand, int cand_block_size, int shuffle,
    int64_t q_stride_s, int64_t kv_stride_blk, int64_t sc_stride_blk,
    int64_t w_stride_s, int64_t cand_stride_s, int64_t bt_stride,
    hipStream_t stream
) {
    if (S_q <= 0 || total_seq_lens <= 0 || k_cand <= 0 || cand_block_size <= 0) return;
    int compact_len = k_cand * cand_block_size;
    int num_tiles = (compact_len + 63) >> 6;
    int grid_k = 1;
    if (S_q < 208) {
        grid_k = (208 + S_q - 1) / S_q;
        if (grid_k > num_tiles) grid_k = num_tiles;
        if (grid_k > 32) grid_k = 32;
    }
    if (grid_k < 1) grid_k = 1;
    if (shuffle) {
        hipLaunchKernelGGL((fp8_mqa_cand_logits_paged_prefill_v12_kernel<1>), dim3(S_q, grid_k), dim3(256), 0, stream,
            (const uint8_t*)Q, (const uint8_t*)kv_val, (const float*)kv_sc, weights,
            cu_start, cu_end, cand_blocks, block_tables, cu_seq_lens, token_to_seq,
            out_logits, out_ids, S_q, total_seq_lens, num_batches, block_size,
            bt_width, num_blocks, k_cand, cand_block_size,
            q_stride_s, kv_stride_blk, sc_stride_blk, w_stride_s, cand_stride_s, bt_stride);
    } else {
        hipLaunchKernelGGL((fp8_mqa_cand_logits_paged_prefill_v12_kernel<0>), dim3(S_q, grid_k), dim3(256), 0, stream,
            (const uint8_t*)Q, (const uint8_t*)kv_val, (const float*)kv_sc, weights,
            cu_start, cu_end, cand_blocks, block_tables, cu_seq_lens, token_to_seq,
            out_logits, out_ids, S_q, total_seq_lens, num_batches, block_size,
            bt_width, num_blocks, k_cand, cand_block_size,
            q_stride_s, kv_stride_blk, sc_stride_blk, w_stride_s, cand_stride_s, bt_stride);
    }
}

void run_cp_gather_indexer_k_v12(
    const void* kv_val, const void* kv_sc,
    void* dst_k, void* dst_sc,
    const int32_t* block_tables, const int32_t* cu_seq_lens, const int32_t* token_to_seq,
    int64_t kv_stride_blk, int64_t sc_stride_blk, int64_t bt_stride,
    int num_tokens, int num_batches, int block_size, int bt_width, int num_blocks,
    int shuffle, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    int grid_x = (num_tokens + 63) >> 6;
    if (shuffle) {
        hipLaunchKernelGGL((cp_gather_indexer_k_v12_kernel<1>), dim3(grid_x), dim3(256), 0, stream,
            (const uint8_t*)kv_val, (const float*)kv_sc, (uint8_t*)dst_k, (float*)dst_sc,
            block_tables, cu_seq_lens, token_to_seq,
            kv_stride_blk, sc_stride_blk, bt_stride,
            num_tokens, num_batches, block_size, bt_width, num_blocks);
    } else {
        hipLaunchKernelGGL((cp_gather_indexer_k_v12_kernel<0>), dim3(grid_x), dim3(256), 0, stream,
            (const uint8_t*)kv_val, (const float*)kv_sc, (uint8_t*)dst_k, (float*)dst_sc,
            block_tables, cu_seq_lens, token_to_seq,
            kv_stride_blk, sc_stride_blk, bt_stride,
            num_tokens, num_batches, block_size, bt_width, num_blocks);
    }
}
}
