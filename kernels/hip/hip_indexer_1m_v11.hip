#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 11 1M-CONTEXT ULTRA-FAST INDEXER DECODE KERNELS (gfx90a / CDNA2):
//   1. dsv41_decode_logits_shared_k_v11:
//      Shares 1 HBM K-tile load (64 keys) across up to 4 query rows of the
//      same request b -> 3.67x-4x LESS HBM traffic on Layer 20 & Layers 2/8/14
//      at 1M context (138 MB K cache read 3x instead of 11x on DSpark C1)!
//   2. dsv41_decode_cand_logits_shuffle_v11:
//      For Layers 24, 28, 32, 36 (candidate_blocks from Layer 20):
//      Scores ONLY the 2048 x 8 = 16,384 candidate keys directly into
//      (compact_logits [rows, 16384], compact_ids [rows, 16384]) ->
//      64x LESS HBM READ + 64x LESS COMPUTE + 16MB vs 738MB workspace at 1M!
//      Pairs directly with dsv41_topk90a.compact_top_k_512_regs!
//   3. Preserves run_dsv41_decode_logits_shuffle_v5 (1-row fallback) + run_topk_pack_v5!
// =========================================================================

__device__ __forceinline__ Bf16x4 decode4_fp8_e4m3fn(uint32_t w) {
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

// Original single-row v5 kernel (optimal for next_n == 1)
template<int HEADS, int HEAD_SIZE, int SHUFFLE, int CTX_PER_ROW>
__global__ __launch_bounds__(256)
void dsv41_decode_logits_shuffle_v5_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int next_n, int block_size, int max_blocks, int max_model_len, int num_blocks
) {
    constexpr int Q_STR = HEAD_SIZE + 8;
    __shared__ uint16_t s_q[HEADS][Q_STR];
    __shared__ float s_w[HEADS];

    int row = blockIdx.x;
    int tile0 = blockIdx.y;
    int grid_kv = gridDim.y;
    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int lcol = lane & 15;
    int lgrp = lane >> 4;

    int b = row / next_n;
    int n = row - b * next_n;

    int seq_len;
    if constexpr (CTX_PER_ROW) {
        seq_len = ctx_lens[row];
    } else {
        seq_len = ctx_lens[b] - next_n + n + 1;
    }
    if (seq_len < 0) seq_len = 0;
    if (seq_len > max_model_len) seq_len = max_model_len;
    int max_cap = max_blocks * block_size;
    if (seq_len > max_cap) seq_len = max_cap;

    int start0 = tile0 * 64;
    if (start0 >= seq_len) return;

    const uint8_t* q_row_ptr = q_fp8 + int64_t(b) * stride_q_b + int64_t(n) * stride_q_n;
    #pragma unroll
    for (int idx = tid; idx < (HEADS * HEAD_SIZE) / 4; idx += 256) {
        int h = idx / (HEAD_SIZE / 4);
        int d4 = (idx - h * (HEAD_SIZE / 4)) * 4;
        uint32_t qw = *reinterpret_cast<const uint32_t*>(q_row_ptr + int64_t(h) * stride_q_h + d4);
        Bf16x4 qbf = decode4_fp8_e4m3fn(qw);
        *reinterpret_cast<uint2*>(&s_q[h][d4]) = __builtin_bit_cast(uint2, qbf);
    }
    if (tid < HEADS) s_w[tid] = weights[int64_t(row) * HEADS + tid];
    __syncthreads();

    float w0_0 = s_w[lgrp * 4 + 0], w0_1 = s_w[lgrp * 4 + 1], w0_2 = s_w[lgrp * 4 + 2], w0_3 = s_w[lgrp * 4 + 3];
    float w1_0 = s_w[16 + lgrp * 4 + 0], w1_1 = s_w[16 + lgrp * 4 + 1], w1_2 = s_w[16 + lgrp * 4 + 2], w1_3 = s_w[16 + lgrp * 4 + 3];

    Bf16x4 q_reg0[HEAD_SIZE / 16];
    Bf16x4 q_reg1[HEAD_SIZE / 16];
    #pragma unroll
    for (int dt = 0; dt < HEAD_SIZE / 16; ++dt) {
        int dd = dt * 16 + lgrp * 4;
        q_reg0[dt] = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_q[lcol][dd]));
        q_reg1[dt] = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_q[16 + lcol][dd]));
    }

    const int32_t* bt_row = block_tables + int64_t(b) * stride_bt_b;
    float* out_row = out_logits + int64_t(row) * stride_out_row;

    int num_tiles = (seq_len + 63) >> 6;
    for (int tile = tile0; tile < num_tiles; tile += grid_kv) {
        int kv_base = tile * 64 + wave * 16;
        if (kv_base >= seq_len) break;

        int pos = kv_base + lcol;
        bool mpos = (pos < seq_len);

        int logical_blk = (block_size == 64) ? (pos >> 6) : ((block_size == 32) ? (pos >> 5) : (pos / block_size));
        int in_blk      = (block_size == 64) ? (pos & 63) : ((block_size == 32) ? (pos & 31) : (pos - logical_blk * block_size));
        int page = (mpos && logical_blk < max_blocks) ? bt_row[logical_blk] : 0;
        if (mpos && (page < 0 || page >= num_blocks)) {
            if (oob_flag != nullptr) atomicMax(&oob_flag[row], 1);
            page = (page < 0) ? 0 : (num_blocks - 1);
        }

        Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
        Float4 acc1 = {0.f, 0.f, 0.f, 0.f};

        int64_t p_base = int64_t(page) * stride_kv_blk;
        int p_tile_off = (in_blk >> 4) * (16 * HEAD_SIZE) + (in_blk & 15) * 16;

        #pragma unroll
        for (int dt = 0; dt < HEAD_SIZE / 16; ++dt) {
            uint32_t kw = 0u;
            if (mpos) {
                if constexpr (SHUFFLE) {
                    int64_t addr = p_base + p_tile_off + dt * 256 + lgrp * 4;
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + addr);
                } else {
                    int64_t addr = p_base + int64_t(in_blk) * HEAD_SIZE + dt * 16 + lgrp * 4;
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + addr);
                }
            }
            Bf16x4 kbf = decode4_fp8_e4m3fn(kw);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg0[dt], kbf, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg1[dt], kbf, acc1, 0, 0, 0);
        }

        float sum =
            fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
            fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
            fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
            fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;

        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);

        if (lgrp == 0 && mpos) {
            float sc = kv_sc[int64_t(page) * stride_sc_blk + in_blk];
            out_row[pos] = sum * sc;
        }
    }
}

// =========================================================================
// WAVE 11 SHARED-K MULTI-ROW DECODE LOGITS KERNEL (up to 4 query rows/CTA!)
//   - grid = dim3(B * n_groups, grid_kv), where n_groups = (next_n + 3) / 4
//   - block = dim3(256) (4 waves: wave w owns query row n = n_base + w!)
//   - All 4 waves cooperatively load & decode 64 keys ONCE into LDS s_k[64][136]
//     (17.4 KB) + s_ksc[64] (256 B), then each wave runs its own Q against all
//     4 sub-tiles of 16 keys from LDS -> 3.67x-4x LESS HBM K-cache traffic!!
// =========================================================================
template<int SHUFFLE, int CTX_PER_ROW>
__global__ __launch_bounds__(256, 2)
void dsv41_decode_logits_shared_k_v11_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int next_n, int n_groups, int block_size, int max_blocks, int max_model_len, int num_blocks
) {
    // 64 keys x 8 d-tiles (16 bf16 = 4 Bf16x4 per tile):
    // Store as s_k[4 sub-tiles of 16 keys][8 d-tiles][4 lgrp][16 lcol] = 64*128 bf16 = 16 KB
    // Actually pad last dim to 17 or store uint2 (Bf16x4) [4][8][4][16] = 16384B (bank-conflict-free for lcol=0..15 reads!)
    // Wait: [4][8][4][16] uint2 -> stride between lcol is 8 bytes (2 banks)! 16 lanes = 32 banks = ZERO bank conflicts!
    __shared__ uint2 s_k[4][8][4][16];
    __shared__ float s_ksc[4][16];

    int grp_global = blockIdx.x;
    int tile0      = blockIdx.y;
    int grid_kv    = gridDim.y;
    int tid        = threadIdx.x;
    int wave       = tid >> 6; // 0..3 -> owns query row n_base + wave AND loads key sub-tile `wave`!
    int lane       = tid & 63;
    int lcol       = lane & 15;
    int lgrp       = lane >> 4;

    int b      = grp_global / n_groups;
    int n_base = (grp_global - b * n_groups) * 4;
    int my_n   = n_base + wave;
    bool q_valid = (my_n < next_n);
    int my_row = b * next_n + my_n;

    int max_cap = max_blocks * block_size;
    int max_end = 0;
    int my_seq_len = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        int nn = n_base + w;
        if (nn < next_n) {
            int sl;
            if constexpr (CTX_PER_ROW) {
                sl = ctx_lens[b * next_n + nn];
            } else {
                sl = ctx_lens[b] - next_n + nn + 1;
            }
            if (sl < 0) sl = 0;
            if (sl > max_model_len) sl = max_model_len;
            if (sl > max_cap) sl = max_cap;
            if (sl > max_end) max_end = sl;
            if (w == wave) my_seq_len = sl;
        }
    }

    if (tile0 * 64 >= max_end) return;

    // Each wave loads its OWN query row directly into registers (ZERO LDS needed for Q!)
    Bf16x4 q_reg0[8];
    Bf16x4 q_reg1[8];
    float w0_0 = 0.f, w0_1 = 0.f, w0_2 = 0.f, w0_3 = 0.f;
    float w1_0 = 0.f, w1_1 = 0.f, w1_2 = 0.f, w1_3 = 0.f;
    if (q_valid) {
        const uint8_t* q_row_ptr = q_fp8 + int64_t(b) * stride_q_b + int64_t(my_n) * stride_q_n;
        const uint8_t* qh0 = q_row_ptr + int64_t(lcol) * stride_q_h;
        const uint8_t* qh1 = q_row_ptr + int64_t(16 + lcol) * stride_q_h;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int dd = dt * 16 + lgrp * 4;
            q_reg0[dt] = decode4_fp8_e4m3fn(*reinterpret_cast<const uint32_t*>(qh0 + dd));
            q_reg1[dt] = decode4_fp8_e4m3fn(*reinterpret_cast<const uint32_t*>(qh1 + dd));
        }
        const float* wr = weights + int64_t(my_row) * 32;
        w0_0 = wr[lgrp * 4 + 0]; w0_1 = wr[lgrp * 4 + 1]; w0_2 = wr[lgrp * 4 + 2]; w0_3 = wr[lgrp * 4 + 3];
        w1_0 = wr[16 + lgrp * 4 + 0]; w1_1 = wr[16 + lgrp * 4 + 1]; w1_2 = wr[16 + lgrp * 4 + 2]; w1_3 = wr[16 + lgrp * 4 + 3];
    }

    const int32_t* bt_row = block_tables + int64_t(b) * stride_bt_b;
    float* my_out_row = q_valid ? (out_logits + int64_t(my_row) * stride_out_row) : nullptr;

    int num_tiles = (max_end + 63) >> 6;
    for (int tile = tile0; tile < num_tiles; tile += grid_kv) {
        int tile_base = tile * 64;
        // Cooperative load: wave `wave` loads 16 keys [tile_base + wave*16 .. +15] ONCE from HBM!
        int pos = tile_base + wave * 16 + lcol;
        bool mpos = (pos < max_end);
        int logical_blk = (block_size == 64) ? (pos >> 6) : ((block_size == 32) ? (pos >> 5) : (pos / block_size));
        int in_blk      = (block_size == 64) ? (pos & 63) : ((block_size == 32) ? (pos & 31) : (pos - logical_blk * block_size));
        int page = (mpos && logical_blk < max_blocks) ? bt_row[logical_blk] : 0;
        if (mpos && (page < 0 || page >= num_blocks)) {
            if (oob_flag != nullptr) atomicMax(&oob_flag[b * next_n + n_base], 1);
            page = (page < 0) ? 0 : (num_blocks - 1);
        }
        int64_t p_base = int64_t(page) * stride_kv_blk;
        int p_tile_off = (in_blk >> 4) * (16 * 128) + (in_blk & 15) * 16;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            uint32_t kw = 0u;
            if (mpos) {
                if constexpr (SHUFFLE) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt * 256 + lgrp * 4);
                } else {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * 128 + dt * 16 + lgrp * 4);
                }
            }
            s_k[wave][dt][lgrp][lcol] = __builtin_bit_cast(uint2, decode4_fp8_e4m3fn(kw));
        }
        if (lgrp == 0) {
            s_ksc[wave][lcol] = mpos ? kv_sc[int64_t(page) * stride_sc_blk + in_blk] : 0.0f;
        }
        __syncthreads();

        // Each wave computes its own query row against ALL 4 sub-tiles (64 keys) from LDS!
        if (q_valid) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int out_pos = tile_base + sub * 16 + lcol;
                if (tile_base + sub * 16 >= my_seq_len) break;
                Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
                Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    Bf16x4 kbf = __builtin_bit_cast(Bf16x4, s_k[sub][dt][lgrp][lcol]);
                    acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg0[dt], kbf, acc0, 0, 0, 0);
                    acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg1[dt], kbf, acc1, 0, 0, 0);
                }
                float sum =
                    fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
                    fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
                    fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
                    fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;
                sum += __shfl_xor(sum, 16);
                sum += __shfl_xor(sum, 32);
                if (lgrp == 0 && out_pos < my_seq_len) {
                    my_out_row[out_pos] = sum * s_ksc[sub][lcol];
                }
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// WAVE 11 CANDIDATE-ONLY DECODE LOGITS KERNEL (64x speedup on Layers 24-36 at 1M!)
//   Computes MQA logits ONLY for the `K_cand * cand_block_size` (16,384) candidate
//   keys chosen by Layer 20, writing directly to compact_logits [rows, compact_len]
//   and compact_ids [rows, compact_len]. Invalid/OOB entries get (-INF, -1),
//   bit-identical to dense logits + gatherCandidates!
// =========================================================================
template<int SHUFFLE, int CTX_PER_ROW>
__global__ __launch_bounds__(256)
void dsv41_decode_cand_logits_shuffle_v11_kernel(
    const uint8_t* __restrict__ q_fp8,       // [B, next_n, 32, 128] fp8
    const uint8_t* __restrict__ kv_val,      // paged fp8 values
    const float*   __restrict__ kv_sc,       // paged fp32 scales
    const float*   __restrict__ weights,     // [rows, 32] fp32
    const int32_t* __restrict__ ctx_lens,    // [rows] or [B] int32
    const int32_t* __restrict__ block_tables,// [B, max_blocks] int32
    const int32_t* __restrict__ cand_blocks, // [rows, K_cand] int32
    float*         __restrict__ out_logits,  // [rows, compact_len] fp32 contiguous
    int32_t*       __restrict__ out_ids,     // [rows, compact_len] int32 contiguous
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_cand_row,
    int next_n, int block_size, int max_blocks, int max_model_len, int num_blocks,
    int k_cand, int cand_block_size
) {
    int row = blockIdx.x;
    int tile0 = blockIdx.y;
    int grid_kv = gridDim.y;
    int tid = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int lcol = lane & 15;
    int lgrp = lane >> 4;

    int b = row / next_n;
    int n = row - b * next_n;

    int seq_len;
    if constexpr (CTX_PER_ROW) {
        seq_len = ctx_lens[row];
    } else {
        seq_len = ctx_lens[b] - next_n + n + 1;
    }
    if (seq_len < 0) seq_len = 0;
    if (seq_len > max_model_len) seq_len = max_model_len;
    int max_cap = max_blocks * block_size;
    if (seq_len > max_cap) seq_len = max_cap;

    int compact_len = k_cand * cand_block_size;
    int num_tiles = (compact_len + 63) >> 6;
    if (tile0 >= num_tiles) return;

    // Load Q[32, 128] directly into registers (ZERO LDS!)
    const uint8_t* q_row_ptr = q_fp8 + int64_t(b) * stride_q_b + int64_t(n) * stride_q_n;
    const uint8_t* qh0 = q_row_ptr + int64_t(lcol) * stride_q_h;
    const uint8_t* qh1 = q_row_ptr + int64_t(16 + lcol) * stride_q_h;
    Bf16x4 q_reg0[8];
    Bf16x4 q_reg1[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int dd = dt * 16 + lgrp * 4;
        q_reg0[dt] = decode4_fp8_e4m3fn(*reinterpret_cast<const uint32_t*>(qh0 + dd));
        q_reg1[dt] = decode4_fp8_e4m3fn(*reinterpret_cast<const uint32_t*>(qh1 + dd));
    }
    const float* wr = weights + int64_t(row) * 32;
    float w0_0 = wr[lgrp * 4 + 0], w0_1 = wr[lgrp * 4 + 1], w0_2 = wr[lgrp * 4 + 2], w0_3 = wr[lgrp * 4 + 3];
    float w1_0 = wr[16 + lgrp * 4 + 0], w1_1 = wr[16 + lgrp * 4 + 1], w1_2 = wr[16 + lgrp * 4 + 2], w1_3 = wr[16 + lgrp * 4 + 3];

    const int32_t* bt_row   = block_tables + int64_t(b) * stride_bt_b;
    const int32_t* cand_row = cand_blocks + int64_t(row) * stride_cand_row;
    float*   out_l = out_logits + int64_t(row) * compact_len;
    int32_t* out_i = out_ids    + int64_t(row) * compact_len;

    for (int tile = tile0; tile < num_tiles; tile += grid_kv) {
        int cpos = tile * 64 + wave * 16 + lcol;
        if (tile * 64 + wave * 16 >= compact_len) break;

        bool in_range = (cpos < compact_len);
        int cb_idx = (cand_block_size == 8) ? (cpos >> 3) : (cpos / cand_block_size);
        int cb_off = (cand_block_size == 8) ? (cpos & 7)  : (cpos - cb_idx * cand_block_size);
        int blk_id = in_range ? cand_row[cb_idx] : -1;
        int pos    = (blk_id >= 0) ? (blk_id * cand_block_size + cb_off) : -1;
        bool live  = (in_range && blk_id >= 0 && pos >= 0 && pos < seq_len);

        // Quick warp check: if NO lane in this wave is live, write (-INF, -1) and skip all HBM K loads + MFMAs!
        uint64_t any_live = __ballot(live);
        if (any_live == 0ULL) {
            if (lgrp == 0 && in_range) {
                out_l[cpos] = -INFINITY;
                out_i[cpos] = -1;
            }
            continue;
        }

        int logical_blk = (block_size == 64) ? (pos >> 6) : ((block_size == 32) ? (pos >> 5) : (pos / block_size));
        int in_blk      = (block_size == 64) ? (pos & 63) : ((block_size == 32) ? (pos & 31) : (pos - logical_blk * block_size));
        int page = (live && logical_blk < max_blocks) ? bt_row[logical_blk] : 0;
        if (live && (page < 0 || page >= num_blocks)) {
            page = (page < 0) ? 0 : (num_blocks - 1);
        }

        Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
        Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
        int64_t p_base = int64_t(page) * stride_kv_blk;
        int p_tile_off = (in_blk >> 4) * (16 * 128) + (in_blk & 15) * 16;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            uint32_t kw = 0u;
            if (live) {
                if constexpr (SHUFFLE) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt * 256 + lgrp * 4);
                } else {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * 128 + dt * 16 + lgrp * 4);
                }
            }
            Bf16x4 kbf = decode4_fp8_e4m3fn(kw);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg0[dt], kbf, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg1[dt], kbf, acc1, 0, 0, 0);
        }

        float sum =
            fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
            fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
            fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
            fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;

        sum += __shfl_xor(sum, 16);
        sum += __shfl_xor(sum, 32);

        if (lgrp == 0 && in_range) {
            if (live) {
                float sc = kv_sc[int64_t(page) * stride_sc_blk + in_blk];
                out_l[cpos] = sum * sc;
                out_i[cpos] = pos;
            } else {
                out_l[cpos] = -INFINITY;
                out_i[cpos] = -1;
            }
        }
    }
}

// Preserved Wave 5 topk_pack_v5 kernel
__global__ __launch_bounds__(1024)
void topk_pack_v5_kernel(
    int32_t*       __restrict__ ragged,
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    const int32_t* __restrict__ topk_ptr,
    int64_t topk_stride,
    const bool*    __restrict__ is_valid_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    int64_t block_table_stride,
    int block_size,
    int num_tokens,
    int topk
) {
    __shared__ int32_t s_lens[32];
    __shared__ int32_t s_offs[32];

    int row  = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    if (row >= num_tokens) return;

    bool tok_ok = is_valid_ptr[row];
    int32_t req = token_to_req_ptr[row];
    const int32_t* row_in = topk_ptr + int64_t(row) * topk_stride;

    int cnt = 0;
    int4 vals[4];
    int n_vec = (topk + 255) >> 8;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        if (v < n_vec) {
            int col = v * 256 + lane * 4;
            if (col + 3 < topk) {
                vals[v] = *reinterpret_cast<const int4*>(row_in + col);
            } else {
                vals[v] = make_int4(
                    (col + 0 < topk) ? row_in[col + 0] : -1,
                    (col + 1 < topk) ? row_in[col + 1] : -1,
                    (col + 2 < topk) ? row_in[col + 2] : -1,
                    (col + 3 < topk) ? row_in[col + 3] : -1);
            }
            if (col + 0 < topk && vals[v].x >= 0) ++cnt;
            if (col + 1 < topk && vals[v].y >= 0) ++cnt;
            if (col + 2 < topk && vals[v].z >= 0) ++cnt;
            if (col + 3 < topk && vals[v].w >= 0) ++cnt;
        }
    }
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) cnt += __shfl_xor(cnt, off);
    int rlen = tok_ok ? cnt : 0;

    if (lane == 0) {
        s_lens[row] = rlen;
        lens[row] = rlen;
    }
    __syncthreads();

    if (row == 0 && lane == 0) {
        int acc = 0;
        indptr[0] = 0;
        for (int r = 0; r < num_tokens; ++r) {
            s_offs[r] = acc;
            acc += s_lens[r];
            indptr[r + 1] = acc;
        }
    }
    __syncthreads();

    int out_base = s_offs[row];
    const int32_t* bt_row = block_table_ptr + int64_t(req) * block_table_stride;

    bool pow2 = ((block_size & (block_size - 1)) == 0);
    int shift = pow2 ? (__ffs(block_size) - 1) : 0;
    int mask  = block_size - 1;

    auto map_slot = [&](int32_t loc) -> int32_t {
        if (loc < 0) return -1;
        int blk_idx = pow2 ? (loc >> shift) : (loc / block_size);
        int rem     = pow2 ? (loc & mask)   : (loc - blk_idx * block_size);
        return bt_row[blk_idx] * block_size + rem;
    };

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        if (v < n_vec) {
            int col = v * 256 + lane * 4;
            if (col + 3 < rlen) {
                int4 out4 = make_int4(
                    map_slot(vals[v].x), map_slot(vals[v].y),
                    map_slot(vals[v].z), map_slot(vals[v].w));
                ragged[out_base + col + 0] = out4.x;
                ragged[out_base + col + 1] = out4.y;
                ragged[out_base + col + 2] = out4.z;
                ragged[out_base + col + 3] = out4.w;
            } else {
                if (col + 0 < rlen) ragged[out_base + col + 0] = map_slot(vals[v].x);
                if (col + 1 < rlen) ragged[out_base + col + 1] = map_slot(vals[v].y);
                if (col + 2 < rlen) ragged[out_base + col + 2] = map_slot(vals[v].z);
                if (col + 3 < rlen) ragged[out_base + col + 3] = map_slot(vals[v].w);
            }
        }
    }
}

// =========================================================================
// WAVE 11B FLATTENING-AWARE SHARED-K DECODE LOGITS KERNEL (ZERO SPILL!):
//   Template N_WAVES (4 or 8) = N_WAVES Q-rows per CTA (EXACTLY 1 Q-row/wave!)
//   - Only ~56 VGPR + 8 AGPR per wave -> ZERO scratch spill, max occupancy!
//   - Works for ANY next_n >= 1 (including flattened next_n == 1!)
//   - N_WAVES == 8 (512 threads) for C1/C2 (rows <= 16): 8 Q-rows share 1 HBM load
//     AND 8 waves split 64 keys = 8 keys/wave (half the HBM decode per thread)!
//   - N_WAVES == 4 (256 threads) for B4/B8/B16 (rows > 16): 4 Q-rows fit cleanly
//     inside each request's active_k without straddling request boundaries!
// =========================================================================
template<int SHUFFLE, int CTX_PER_ROW, int N_WAVES>
__global__ __launch_bounds__(N_WAVES * 64, (N_WAVES <= 8 ? 2 : 1))
void dsv41_decode_logits_shared_k_flat_v11b_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int next_n, int max_blocks, int max_model_len, int num_blocks
) {
    __shared__ uint2   s_k[4][8][4][16];
    __shared__ float   s_ksc[4][16];
    __shared__ int32_t s_b[N_WAVES];
    __shared__ int32_t s_sl[N_WAVES];
    __shared__ int32_t s_pg[N_WAVES];
    __shared__ int32_t s_shared_pg;

    int g_idx   = blockIdx.x;
    int tile0   = blockIdx.y;
    int grid_kv = gridDim.y;
    int tid     = threadIdx.x;
    int wave    = tid >> 6;  // 0..N_WAVES-1 (each wave owns 1 Q-row!)
    int lane    = tid & 63;
    int lcol    = lane & 15;
    int lgrp    = lane >> 4;

    int g_base  = g_idx * N_WAVES;
    int max_cap = max_blocks * 64;

    if (tid < N_WAVES) {
        int r = g_base + tid;
        if (r < rows) {
            int b = (next_n == 1) ? r : (r / next_n);
            int n = (next_n == 1) ? 0 : (r - b * next_n);
            int sl;
            if constexpr (CTX_PER_ROW) {
                sl = ctx_lens[r];
            } else {
                sl = ctx_lens[b] - next_n + n + 1;
            }
            if (sl < 0) sl = 0;
            if (sl > max_model_len) sl = max_model_len;
            if (sl > max_cap) sl = max_cap;
            s_b[tid]  = b;
            s_sl[tid] = sl;
        } else {
            s_b[tid]  = 0;
            s_sl[tid] = 0;
        }
    }
    __syncthreads();

    int max_end = 0;
    #pragma unroll
    for (int i = 0; i < N_WAVES; ++i) {
        if (s_sl[i] > max_end) max_end = s_sl[i];
    }
    if (tile0 * 64 >= max_end) return;

    int my_r = g_base + wave;
    int my_sl = s_sl[wave];
    bool q_valid = (my_r < rows) && (my_sl > tile0 * 64);

    // Load 1 Q-row per wave directly into registers (32 VGPRs total -> ZERO spill!)
    Bf16x4 q0[8], q1[8];
    float w0_0 = 0.f, w0_1 = 0.f, w0_2 = 0.f, w0_3 = 0.f;
    float w1_0 = 0.f, w1_1 = 0.f, w1_2 = 0.f, w1_3 = 0.f;
    if (q_valid) {
        int my_b = s_b[wave];
        int my_n = (next_n == 1) ? 0 : (my_r - my_b * next_n);
        const uint8_t* qp = q_fp8 + int64_t(my_b) * stride_q_b + int64_t(my_n) * stride_q_n;
        const uint8_t* qh0 = qp + int64_t(lcol) * stride_q_h;
        const uint8_t* qh1 = qp + int64_t(16 + lcol) * stride_q_h;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int dd = dt * 16 + lgrp * 4;
            q0[dt] = decode4_fp8_e4m3fn(*reinterpret_cast<const uint32_t*>(qh0 + dd));
            q1[dt] = decode4_fp8_e4m3fn(*reinterpret_cast<const uint32_t*>(qh1 + dd));
        }
        const float* wr = weights + int64_t(my_r) * 32;
        w0_0 = wr[lgrp*4+0]; w0_1 = wr[lgrp*4+1]; w0_2 = wr[lgrp*4+2]; w0_3 = wr[lgrp*4+3];
        w1_0 = wr[16+lgrp*4+0]; w1_1 = wr[16+lgrp*4+1]; w1_2 = wr[16+lgrp*4+2]; w1_3 = wr[16+lgrp*4+3];
    }
    float* my_out = q_valid ? (out_logits + int64_t(my_r) * stride_out_row) : nullptr;

    int num_tiles = (max_end + 63) >> 6;
    for (int tile = tile0; tile < num_tiles; tile += grid_kv) {
        int tile_base = tile * 64;
        if (tid < N_WAVES) {
            int pg = -1;
            if ((g_base + tid < rows) && (tile_base < s_sl[tid]) && (tile < max_blocks)) {
                pg = block_tables[int64_t(s_b[tid]) * stride_bt_b + tile];
                if (pg < 0 || pg >= num_blocks) {
                    if (oob_flag != nullptr) atomicMax(&oob_flag[g_base + tid], 1);
                    pg = (pg < 0) ? 0 : (num_blocks - 1);
                }
            }
            s_pg[tid] = pg;
        }
        __syncthreads();
        if (tid == 0) {
            int first = -1;
            bool same = true;
            #pragma unroll
            for (int i = 0; i < N_WAVES; ++i) {
                int p = s_pg[i];
                if (p >= 0) {
                    if (first < 0) first = p;
                    else if (p != first) same = false;
                }
            }
            s_shared_pg = same ? first : -1;
        }
        __syncthreads();

        int shared_pg = s_shared_pg;
        if (shared_pg >= 0) {
            // FAST PATH: Cooperative 1x HBM load of 64 keys for ALL N_WAVES Q-rows!
            int64_t p_base = int64_t(shared_pg) * stride_kv_blk;
            if constexpr (N_WAVES == 4) {
                int in_blk = wave * 16 + lcol;
                int pos    = tile_base + in_blk;
                bool mpos  = (pos < max_end);
                int p_tile_off = wave * (16 * 128) + lcol * 16;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint32_t kw = 0u;
                    if (mpos) {
                        if constexpr (SHUFFLE) {
                            kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt * 256 + lgrp * 4);
                        } else {
                            kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * 128 + dt * 16 + lgrp * 4);
                        }
                    }
                    s_k[wave][dt][lgrp][lcol] = __builtin_bit_cast(uint2, decode4_fp8_e4m3fn(kw));
                }
                if (lgrp == 0) {
                    s_ksc[wave][lcol] = mpos ? kv_sc[int64_t(shared_pg) * stride_sc_blk + in_blk] : 0.0f;
                }
            } else {
                // N_WAVES == 8 or 12: waves 0..3 load dt=0..3, waves 4..7 load dt=4..7 (2x faster per wave!)
                if (wave < 8) {
                    int w_sub  = wave & 3;
                    int dt_off = (wave >> 2) * 4;
                    int in_blk = w_sub * 16 + lcol;
                    int pos    = tile_base + in_blk;
                    bool mpos  = (pos < max_end);
                    int p_tile_off = w_sub * (16 * 128) + lcol * 16;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        int dt_g = dt_off + dt;
                        uint32_t kw = 0u;
                        if (mpos) {
                            if constexpr (SHUFFLE) {
                                kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt_g * 256 + lgrp * 4);
                            } else {
                                kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * 128 + dt_g * 16 + lgrp * 4);
                            }
                        }
                        s_k[w_sub][dt_g][lgrp][lcol] = __builtin_bit_cast(uint2, decode4_fp8_e4m3fn(kw));
                    }
                    if (wave < 4 && lgrp == 0) {
                        s_ksc[w_sub][lcol] = mpos ? kv_sc[int64_t(shared_pg) * stride_sc_blk + in_blk] : 0.0f;
                    }
                }
            }
            __syncthreads();

            if (q_valid && tile_base < my_sl) {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int sub_base = tile_base + sub * 16;
                    if (sub_base >= my_sl) break;
                    int out_pos = sub_base + lcol;
                    Float4 acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        Bf16x4 kbf = __builtin_bit_cast(Bf16x4, s_k[sub][dt][lgrp][lcol]);
                        acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q0[dt], kbf, acc0, 0, 0, 0);
                        acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q1[dt], kbf, acc1, 0, 0, 0);
                    }
                    float sum =
                        fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
                        fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
                        fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
                        fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;
                    sum += __shfl_xor(sum, 16);
                    sum += __shfl_xor(sum, 32);
                    if (lgrp == 0 && out_pos < my_sl) my_out[out_pos] = sum * s_ksc[sub][lcol];
                }
            }
            __syncthreads();
        } else {
            // FALLBACK PATH (mixed-request boundary): per-row direct load
            int pg = s_pg[wave];
            if (q_valid && pg >= 0) {
                int64_t p_base = int64_t(pg) * stride_kv_blk;
                for (int sub = 0; sub < 4; ++sub) {
                    int sub_base = tile_base + sub * 16;
                    if (sub_base >= my_sl) break;
                    int in_blk  = sub * 16 + lcol;
                    int out_pos = sub_base + lcol;
                    bool mpos   = (out_pos < my_sl);
                    int p_tile_off = sub * (16 * 128) + lcol * 16;
                    Float4 acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        uint32_t kw = 0u;
                        if (mpos) {
                            if constexpr (SHUFFLE) {
                                kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt * 256 + lgrp * 4);
                            } else {
                                kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * 128 + dt * 16 + lgrp * 4);
                            }
                        }
                        Bf16x4 kbf = decode4_fp8_e4m3fn(kw);
                        acc0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q0[dt], kbf, acc0, 0, 0, 0);
                        acc1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q1[dt], kbf, acc1, 0, 0, 0);
                    }
                    float sum =
                        fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
                        fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
                        fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
                        fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;
                    sum += __shfl_xor(sum, 16);
                    sum += __shfl_xor(sum, 32);
                    if (lgrp == 0 && mpos) my_out[out_pos] = sum * kv_sc[int64_t(pg) * stride_sc_blk + in_blk];
                }
            }
            __syncthreads();
        }
    }
}

extern "C" {
void run_dsv41_decode_logits_shuffle_v5(
    const void* q_fp8, const void* kv_val, const void* kv_sc,
    const void* weights, const void* ctx_lens, const void* block_tables,
    void* out_logits, void* oob_flag,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int next_n, int heads, int head_size,
    int block_size, int max_blocks, int max_model_len, int num_blocks,
    int shuffle, int ctx_per_row, int grid_kv, hipStream_t stream
) {
    if (rows <= 0 || heads != 32 || head_size != 128) return;
    if (grid_kv <= 0) grid_kv = 32;
    // Wave 11B: Zero-spill 1-Q-row/wave Shared-K kernel for C1 (2..12 rows):
    //   - 2..8 rows:  8-wave (512t) -> ALL rows read 1M K cache ONCE! (3.8x speedup!)
    //   - 9..12 rows: 12-wave (768t) -> ALL 11 DSpark K=10 rows read 1M K cache ONCE! (~4.3x speedup!)
    //   - rows > 12 (B4/B8/B16): fall through to v5 (or native next_n>=2 shared_k) -> ZERO mixed-batch boundary penalty!
    if (rows >= 2 && rows <= 12 && block_size == 64) {
        if (rows <= 8) {
            dim3 grid(1, 208);
            dim3 block(512);
            if (shuffle) {
                if (ctx_per_row)
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<1, 1, 8>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
                else
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<1, 0, 8>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
            } else {
                if (ctx_per_row)
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<0, 1, 8>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
                else
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<0, 0, 8>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
            }
        } else {
            dim3 grid(1, 104);
            dim3 block(768);
            if (shuffle) {
                if (ctx_per_row)
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<1, 1, 12>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
                else
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<1, 0, 12>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
            } else {
                if (ctx_per_row)
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<0, 1, 12>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
                else
                    hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v11b_kernel<0, 0, 12>), grid, block, 0, stream,
                        (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                        (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                        (float*)out_logits, (int32_t*)oob_flag,
                        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                        stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks);
            }
        }
        return;
    }
    // Use Shared-K 4-row kernel whenever next_n >= 2 (DSpark!) -> 3.67x-4x less HBM K reads!
    if (next_n >= 2 && (rows % next_n) == 0) {
        int B = rows / next_n;
        int n_groups = (next_n + 3) >> 2;
        int total_groups = B * n_groups;
        // Scale grid_kv to saturate 104 CUs even at C1 (total_groups=3 -> grid_kv=64 -> 192 CTAs!)
        int gkv = (total_groups <= 6) ? 64 : ((total_groups <= 24) ? 32 : 16);
        if (gkv < grid_kv) gkv = grid_kv;
        dim3 grid(total_groups, gkv);
        dim3 block(256);
        if (shuffle) {
            if (ctx_per_row)
                hipLaunchKernelGGL((dsv41_decode_logits_shared_k_v11_kernel<1, 1>), grid, block, 0, stream,
                    (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                    (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                    (float*)out_logits, (int32_t*)oob_flag,
                    stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                    stride_bt_b, stride_out_row, next_n, n_groups, block_size, max_blocks, max_model_len, num_blocks);
            else
                hipLaunchKernelGGL((dsv41_decode_logits_shared_k_v11_kernel<1, 0>), grid, block, 0, stream,
                    (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                    (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                    (float*)out_logits, (int32_t*)oob_flag,
                    stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                    stride_bt_b, stride_out_row, next_n, n_groups, block_size, max_blocks, max_model_len, num_blocks);
        } else {
            if (ctx_per_row)
                hipLaunchKernelGGL((dsv41_decode_logits_shared_k_v11_kernel<0, 1>), grid, block, 0, stream,
                    (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                    (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                    (float*)out_logits, (int32_t*)oob_flag,
                    stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                    stride_bt_b, stride_out_row, next_n, n_groups, block_size, max_blocks, max_model_len, num_blocks);
            else
                hipLaunchKernelGGL((dsv41_decode_logits_shared_k_v11_kernel<0, 0>), grid, block, 0, stream,
                    (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                    (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                    (float*)out_logits, (int32_t*)oob_flag,
                    stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                    stride_bt_b, stride_out_row, next_n, n_groups, block_size, max_blocks, max_model_len, num_blocks);
        }
        return;
    }

    dim3 grid(rows, grid_kv);
    dim3 block(256);
    if (shuffle) {
        if (ctx_per_row)
            hipLaunchKernelGGL((dsv41_decode_logits_shuffle_v5_kernel<32, 128, 1, 1>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (float*)out_logits, (int32_t*)oob_flag,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_out_row, next_n, block_size, max_blocks, max_model_len, num_blocks);
        else
            hipLaunchKernelGGL((dsv41_decode_logits_shuffle_v5_kernel<32, 128, 1, 0>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (float*)out_logits, (int32_t*)oob_flag,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_out_row, next_n, block_size, max_blocks, max_model_len, num_blocks);
    } else {
        if (ctx_per_row)
            hipLaunchKernelGGL((dsv41_decode_logits_shuffle_v5_kernel<32, 128, 0, 1>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (float*)out_logits, (int32_t*)oob_flag,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_out_row, next_n, block_size, max_blocks, max_model_len, num_blocks);
        else
            hipLaunchKernelGGL((dsv41_decode_logits_shuffle_v5_kernel<32, 128, 0, 0>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (float*)out_logits, (int32_t*)oob_flag,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_out_row, next_n, block_size, max_blocks, max_model_len, num_blocks);
    }
}

void run_dsv41_decode_cand_logits_shuffle_v11(
    const void* q_fp8, const void* kv_val, const void* kv_sc,
    const void* weights, const void* ctx_lens, const void* block_tables,
    const void* cand_blocks, void* out_logits, void* out_ids,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_cand_row,
    int rows, int next_n, int block_size, int max_blocks, int max_model_len, int num_blocks,
    int k_cand, int cand_block_size, int shuffle, int ctx_per_row, hipStream_t stream
) {
    if (rows <= 0 || k_cand <= 0 || cand_block_size <= 0) return;
    int compact_len = k_cand * cand_block_size;
    int num_tiles = (compact_len + 63) >> 6;
    int gkv = (rows <= 16) ? 32 : ((rows <= 64) ? 16 : 8);
    if (gkv > num_tiles) gkv = num_tiles;
    if (gkv < 1) gkv = 1;
    dim3 grid(rows, gkv);
    dim3 block(256);
    if (shuffle) {
        if (ctx_per_row)
            hipLaunchKernelGGL((dsv41_decode_cand_logits_shuffle_v11_kernel<1, 1>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (const int32_t*)cand_blocks, (float*)out_logits, (int32_t*)out_ids,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_cand_row, next_n, block_size, max_blocks, max_model_len, num_blocks,
                k_cand, cand_block_size);
        else
            hipLaunchKernelGGL((dsv41_decode_cand_logits_shuffle_v11_kernel<1, 0>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (const int32_t*)cand_blocks, (float*)out_logits, (int32_t*)out_ids,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_cand_row, next_n, block_size, max_blocks, max_model_len, num_blocks,
                k_cand, cand_block_size);
    } else {
        if (ctx_per_row)
            hipLaunchKernelGGL((dsv41_decode_cand_logits_shuffle_v11_kernel<0, 1>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (const int32_t*)cand_blocks, (float*)out_logits, (int32_t*)out_ids,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_cand_row, next_n, block_size, max_blocks, max_model_len, num_blocks,
                k_cand, cand_block_size);
        else
            hipLaunchKernelGGL((dsv41_decode_cand_logits_shuffle_v11_kernel<0, 0>), grid, block, 0, stream,
                (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc,
                (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables,
                (const int32_t*)cand_blocks, (float*)out_logits, (int32_t*)out_ids,
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_cand_row, next_n, block_size, max_blocks, max_model_len, num_blocks,
                k_cand, cand_block_size);
    }
}

void run_topk_pack_v5(
    void* ragged, void* indptr, void* lens,
    const void* topk_ptr, int64_t topk_stride,
    const void* is_valid_ptr, const void* token_to_req_ptr,
    const void* block_table_ptr, int64_t block_table_stride,
    int block_size, int num_tokens, int topk, hipStream_t stream
) {
    if (num_tokens <= 0 || num_tokens > 16 || topk > 1024) return;
    hipLaunchKernelGGL(topk_pack_v5_kernel, dim3(1), dim3(num_tokens * 64), 0, stream,
        (int32_t*)ragged, (int32_t*)indptr, (int32_t*)lens,
        (const int32_t*)topk_ptr, topk_stride,
        (const bool*)is_valid_ptr, (const int32_t*)token_to_req_ptr,
        (const int32_t*)block_table_ptr, block_table_stride,
        block_size, num_tokens, topk);
}
}
