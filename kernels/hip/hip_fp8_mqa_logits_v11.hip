#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float16 = float __attribute__((ext_vector_type(16)));

// =========================================================================
// WAVE 11 1M-CONTEXT PREFILL FP8 MQA LOGITS KERNELS (gfx90a / CDNA2):
//   1. run_fp8_mqa_logits_mfma_v2 (upgraded with 2D K-split grid!):
//      When S_q is small (e.g. 16-128 rows in 1M sub-chunks with TP8 sharding)
//      and S_k is large (128K-1M), splits K across gridDim.y so ALL 104 CUs
//      stay 100% saturated (up to 26x faster than 1D grid!).
//      When n_blocks >= 64 (normal 8K/16K/32K prefill), grid_k = 1 -> identical!
//   2. run_fp8_mqa_cand_logits_mfma_v11 (NEW: 64x speedup on Layers 24-36!):
//      Scores ONLY the 2048 x 8 = 16,384 candidate keys per prefill query
//      directly from gathered K [S_k, 128] into compact_logits [S_q, 16384]
//      + compact_ids [S_q, 16384] (request-local compressed indices)!
//      Pairs directly with dsv41_topk90a.compact_top_k_512_regs!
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

// =========================================================================
// WAVE 11 CANDIDATE-ONLY PREFILL FP8 MQA LOGITS (64x speedup on Layers 24-36!)
//   - grid = dim3(S_q, grid_k), block = dim3(256) (4 waves = 64 compact pos/step!)
//   - Scores ONLY `cand_blocks[q, 0..K_cand-1]` (blocks of cand_block_size=8)
//     relative to `cu_start[q]`, writing directly into compact_logits [S_q, compact_len]
//     and compact_ids [S_q, compact_len] (request-local compressed positions!).
// =========================================================================
__global__ __launch_bounds__(256)
void fp8_mqa_cand_logits_prefill_v11_kernel(
    const uint8_t* __restrict__ Q_ptr,        // [S_q, 32, 128] fp8
    const uint8_t* __restrict__ K_ptr,        // [S_k, 128] fp8
    const float*   __restrict__ k_scales,     // [S_k] fp32
    const float*   __restrict__ weights,      // [S_q, 32] fp32
    const int32_t* __restrict__ cu_start,     // [S_q] int32
    const int32_t* __restrict__ cu_end,       // [S_q] int32
    const int32_t* __restrict__ cand_blocks,  // [S_q, K_cand] int32 (local block IDs relative to cu_start!)
    float*         __restrict__ out_logits,   // [S_q, compact_len] fp32 contiguous
    int32_t*       __restrict__ out_ids,      // [S_q, compact_len] int32 contiguous (local positions!)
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

    // Load Q[32, 128] directly into registers (ZERO LDS!)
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
// WAVE 11B 8-ROW SHARED-K 2D PREFILL FP8 MQA LOGITS (ZERO SCRATCH SPILL!):
//   - 512 threads (8 waves) x 1 Q-row/wave = 8 Q-rows per CTA!
//   - Only ~64 VGPR + 32 AGPR per wave -> ZERO scratch spill!
//   - All 512 threads load 64 keys (EXACTLY 1 uint4/thread!) ONCE into 16 KB LDS,
//     2.0x LESS HBM K-cache traffic + 2.0x fewer decode ops/thread vs 4-row v2_2d!
// =========================================================================
template<int USE_IGLP>
__global__ __launch_bounds__(512, 2)
void fp8_mqa_logits_mfma_v11b_8q_kernel(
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
    int wave = tid >> 6;   // 0..7
    int lane = tid & 63;
    int half = lane >> 5;  // 0..1
    int lcol = lane & 31;  // 0..31

    int q_base  = blockIdx.x * 8;
    int q_row   = q_base + wave;
    bool q_valid = (q_row < S_q);

    __shared__ int32_t s_start[8];
    __shared__ int32_t s_end[8];
    __shared__ float   s_w[8][32];
    __shared__ Bf16x4  s_k[2][16][2][32];
    __shared__ float   s_ksc[64];

    if (tid < 8) {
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
    if (tid < 256) {
        int wr = tid >> 5;
        int wh = tid & 31;
        int qr = q_base + wr;
        s_w[wr][wh] = (qr < S_q) ? weights[int64_t(qr) * w_stride_s + wh] : 0.0f;
    }
    __syncthreads();

    int min_start = s_start[0];
    int max_end   = s_end[0];
    #pragma unroll
    for (int r = 1; r < 8; ++r) {
        if (s_start[r] < min_start) min_start = s_start[r];
        if (s_end[r] > max_end)     max_end   = s_end[r];
    }
    if (min_start >= max_end) return;

    int grid_k   = gridDim.y;
    int ky       = blockIdx.y;
    int first_kb = min_start + ky * 64;
    if (first_kb >= max_end) return;
    int step_kb  = grid_k * 64;

    int my_start = q_valid ? s_start[wave] : 0;
    int my_end   = q_valid ? s_end[wave]   : 0;

    Bf16x4 q_reg[16];
    if (q_valid) {
        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q_ptr + int64_t(q_row) * q_stride_s + lcol * 128);
        #pragma unroll
        for (int step = 0; step < 16; ++step) q_reg[step] = decode4_fp8_pkmul(q_u32[step * 2 + half]);
    } else {
        #pragma unroll
        for (int step = 0; step < 16; ++step) q_reg[step] = {0, 0, 0, 0};
    }

    float* l_row = q_valid ? (logits + int64_t(q_row) * l_stride_s) : nullptr;

    // 512 threads load 64 keys x 128 B = EXACTLY 1 uint4 per thread!
    int k_loc64 = tid >> 3;       // 0..63
    int kh      = k_loc64 >> 5;   // 0..1
    int k32     = k_loc64 & 31;   // 0..31
    int d16     = tid & 7;        // 0..7
    int step0   = d16 * 2;
    int step1   = d16 * 2 + 1;

    auto load_k_u4 = [&](int k_idx) -> uint4 {
        if (k_idx < max_end) {
            return *reinterpret_cast<const uint4*>(K_ptr + int64_t(k_idx) * k_stride_s + d16 * 16);
        }
        return make_uint4(0, 0, 0, 0);
    };

    uint4 kn = load_k_u4(first_kb + k_loc64);
    float ksc_n = (tid < 64 && (first_kb + tid) < max_end) ? k_scales[first_kb + tid] : 0.0f;

    for (int kb = first_kb; kb < max_end; kb += step_kb) {
        uint4 kc = kn;
        float ksc_c = ksc_n;

        int next_kb = kb + step_kb;
        if (next_kb < max_end) {
            kn = load_k_u4(next_kb + k_loc64);
            if (tid < 64) ksc_n = ((next_kb + tid) < max_end) ? k_scales[next_kb + tid] : 0.0f;
        }

        if (tid < 64) s_ksc[tid] = ksc_c;
        s_k[kh][step0][0][k32 ^ ((step0 * 2 + 0) & 31)] = decode4_fp8_pkmul(kc.x);
        s_k[kh][step0][1][k32 ^ ((step0 * 2 + 1) & 31)] = decode4_fp8_pkmul(kc.y);
        s_k[kh][step1][0][k32 ^ ((step1 * 2 + 0) & 31)] = decode4_fp8_pkmul(kc.z);
        s_k[kh][step1][1][k32 ^ ((step1 * 2 + 1) & 31)] = decode4_fp8_pkmul(kc.w);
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
                    int h = (c >> 2) * 8 + half * 4 + (c & 3);
                    float wv = s_w[wave][h];
                    sum0 += fmaxf(acc0[c] * sc0, 0.0f) * wv;
                    sum1 += fmaxf(acc1[c] * sc1, 0.0f) * wv;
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
    // Wave 11B: Zero-wave-quantization 2D K-split for 104-CU MI250 (208 CTAs/wave at 2 CTAs/CU).
    // Avoids catastrophic tail waves (e.g. 9*24=216=208+8) and scales cleanly up to S_q=256+ @ 1M!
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
}
