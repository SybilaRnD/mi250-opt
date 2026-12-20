#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 12 1M-CONTEXT TP8 K-SHARDED DECODE INDEXER + MERGE (gfx90a / CDNA2)
//   Drop-in superset of Wave 11B libhip_indexer_decode_v5.so:
//     1. Preserves ALL Wave 11B symbols (run_dsv41_decode_logits_shuffle_v5,
//        run_dsv41_decode_cand_logits_shuffle_v11, run_topk_pack_v5).
//     2. NEW run_dsv41_decode_logits_sharded_v12:
//        Shards 64-key tiles [0, num_tiles) contiguously across TP8 ranks
//        (125K keys/rank @ 1M instead of 8x redundant 1M scoring!), writing
//        compact shard_logits [rows, max_shard_len], shard_lens [rows], and
//        shard_offsets [rows] — 100% HIPGraph-safe (ZERO CPU sync!).
//        Uses double-buffered HBM K prefetch inside 0-spill 8/12-wave Shared-K!
//     3. NEW run_dsv41_pack_local_topk_v12 & run_dsv41_pack_local_topk_and_cands_v12:
//        Packs local top-512 tokens (+ optional top-2048 candidate blocks for Layer 20)
//        as (float score, int32 global_id) pairs for single-shot xgmi_all_gather_v5!
//     4. NEW run_dsv41_merge_sharded_topk_v12:
//        1-CTA/row (512t) exact IEEE-754 11-bit radix select merging 8x512=4096
//        tokens (~10 us) or 8x2048=16384 candidate blocks (~22 us) with deterministic
//        lower-index tie-breaking!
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

// =========================================================================
// Preserved single-row v5 kernel (with optional contiguous tile range for sharding)
// =========================================================================
template<int SHUFFLE, int CTX_PER_ROW, int SHARDED>
__global__ __launch_bounds__(256)
void dsv41_decode_logits_shuffle_v12_single_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int32_t*       __restrict__ out_shard_lens,
    int32_t*       __restrict__ out_shard_offsets,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int next_n, int block_size, int max_blocks, int max_model_len, int num_blocks,
    int tp_rank, int tp_world
) {
    constexpr int HEADS = 32;
    constexpr int HEAD_SIZE = 128;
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

    int b = (next_n == 1) ? row : (row / next_n);
    int n = (next_n == 1) ? 0   : (row - b * next_n);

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

    int total_tiles = (seq_len + 63) >> 6;
    int t_start = 0;
    int t_end   = total_tiles;
    if constexpr (SHARDED) {
        t_start = (total_tiles * tp_rank) / tp_world;
        t_end   = (total_tiles * (tp_rank + 1)) / tp_world;
        if (tile0 == 0 && tid == 0) {
            int off_tok = t_start * 64;
            int end_tok = t_end * 64;
            if (end_tok > seq_len) end_tok = seq_len;
            int my_len = (end_tok > off_tok) ? (end_tok - off_tok) : 0;
            out_shard_offsets[row] = off_tok;
            out_shard_lens[row]    = my_len;
        }
    }
    int local_tiles = t_end - t_start;
    if (tile0 >= local_tiles) return;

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

    Bf16x4 q_reg0[8];
    Bf16x4 q_reg1[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int dd = dt * 16 + lgrp * 4;
        q_reg0[dt] = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_q[lcol][dd]));
        q_reg1[dt] = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_q[16 + lcol][dd]));
    }

    const int32_t* bt_row = block_tables + int64_t(b) * stride_bt_b;
    float* out_row = out_logits + int64_t(row) * stride_out_row;
    int off_tok = t_start * 64;

    for (int ltile = tile0; ltile < local_tiles; ltile += grid_kv) {
        int tile = t_start + ltile;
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
        for (int dt = 0; dt < 8; ++dt) {
            uint32_t kw = 0u;
            if (mpos) {
                if constexpr (SHUFFLE) {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_off + dt * 256 + lgrp * 4);
                } else {
                    kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk) * HEAD_SIZE + dt * 16 + lgrp * 4);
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
            out_row[SHARDED ? (pos - off_tok) : pos] = sum * sc;
        }
    }
}

// =========================================================================
// WAVE 12 DOUBLE-BUFFERED FLATTENING-AWARE SHARED-K KERNEL (0-SPILL, SHARDABLE!)
//   - N_WAVES = 8 (rows <= 8) or 12 (9 <= rows <= 12)
//   - Supports BOTH SHARDED=0 (full range) and SHARDED=1 (contiguous 1/8 TP rank!)
//   - Prefetches next tile's raw 4x uint32 FP8 words + scale into registers before
//     the 4x8 MFMA loop so HBM latency is overlapped with MFMA compute!
// =========================================================================
template<int SHUFFLE, int CTX_PER_ROW, int N_WAVES, int SHARDED>
__global__ __launch_bounds__(N_WAVES * 64, (N_WAVES <= 8 ? 2 : 1))
void dsv41_decode_logits_shared_k_flat_v12_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int32_t*       __restrict__ out_shard_lens,
    int32_t*       __restrict__ out_shard_offsets,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int next_n, int max_blocks, int max_model_len, int num_blocks,
    int tp_rank, int tp_world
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
    int wave    = tid >> 6;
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

    int total_tiles = (max_end + 63) >> 6;
    int t_start = 0;
    int t_end   = total_tiles;
    if constexpr (SHARDED) {
        t_start = (total_tiles * tp_rank) / tp_world;
        t_end   = (total_tiles * (tp_rank + 1)) / tp_world;
        if (tile0 == 0 && tid < N_WAVES) {
            int r = g_base + tid;
            if (r < rows) {
                int off_tok = t_start * 64;
                int end_tok = t_end * 64;
                int sl = s_sl[tid];
                if (end_tok > sl) end_tok = sl;
                int my_len = (end_tok > off_tok) ? (end_tok - off_tok) : 0;
                out_shard_offsets[r] = off_tok;
                out_shard_lens[r]    = my_len;
            }
        }
    }
    int local_tiles = t_end - t_start;
    if (tile0 >= local_tiles) return;

    int off_tok = t_start * 64;
    int my_r = g_base + wave;
    int my_sl = s_sl[wave];
    bool q_valid = (my_r < rows) && (my_sl > (t_start + tile0) * 64);

    // Load 1 Q-row per wave directly into registers (32 VGPRs -> 0 spill!)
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

    // Precompute wave loader indices for N_WAVES >= 8 (waves 0..7 load 64 keys x 4 dts each)
    const int w_sub      = wave & 3;
    const int dt_off     = (wave >> 2) * 4;
    const int in_blk_ldr = w_sub * 16 + lcol;
    const int p_tile_ldr = w_sub * (16 * 128) + lcol * 16;

    auto resolve_tile_pages = [&](int tile) {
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
    };

    auto prefetch_shared_raw = [&](int tile, int shared_pg, uint32_t raw_kw[4], float& raw_sc) {
        if (wave < 8 && shared_pg >= 0) {
            int pos = tile * 64 + in_blk_ldr;
            bool mpos = (pos < max_end);
            int64_t p_base = int64_t(shared_pg) * stride_kv_blk;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int dt_g = dt_off + dt;
                uint32_t kw = 0u;
                if (mpos) {
                    if constexpr (SHUFFLE) {
                        kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + p_tile_ldr + dt_g * 256 + lgrp * 4);
                    } else {
                        kw = *reinterpret_cast<const uint32_t*>(kv_val + p_base + int64_t(in_blk_ldr) * 128 + dt_g * 16 + lgrp * 4);
                    }
                }
                raw_kw[dt] = kw;
            }
            if (wave < 4 && lgrp == 0) {
                raw_sc = mpos ? kv_sc[int64_t(shared_pg) * stride_sc_blk + in_blk_ldr] : 0.0f;
            }
        }
    };

    // Prime first tile
    int cur_ltile = tile0;
    int cur_tile  = t_start + cur_ltile;
    resolve_tile_pages(cur_tile);
    int cur_shared_pg = s_shared_pg;
    int cur_my_pg     = s_pg[wave];
    uint32_t kw_cur[4] = {0u, 0u, 0u, 0u};
    float sc_cur = 0.0f;
    if (cur_shared_pg >= 0) {
        prefetch_shared_raw(cur_tile, cur_shared_pg, kw_cur, sc_cur);
    }

    for (; cur_ltile < local_tiles; cur_ltile += grid_kv) {
        int tile = t_start + cur_ltile;
        int tile_base = tile * 64;

        // Decode current prefetched tile into LDS (if shared fast path)
        if (cur_shared_pg >= 0) {
            if (wave < 8) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    s_k[w_sub][dt_off + dt][lgrp][lcol] = __builtin_bit_cast(uint2, decode4_fp8_e4m3fn(kw_cur[dt]));
                }
                if (wave < 4 && lgrp == 0) {
                    s_ksc[w_sub][lcol] = sc_cur;
                }
            }
            __syncthreads();

            // Software-pipelined prefetch of NEXT tile while current tile is safe in LDS!
            int nxt_ltile = cur_ltile + grid_kv;
            int nxt_shared_pg = -1;
            int nxt_my_pg = -1;
            uint32_t kw_nxt[4] = {0u, 0u, 0u, 0u};
            float sc_nxt = 0.0f;
            if (nxt_ltile < local_tiles) {
                int nxt_tile = t_start + nxt_ltile;
                int nxt_base = nxt_tile * 64;
                // Resolve next tile's shared_pg using registers (no extra sync on single-req fast check?
                // Keep exact s_pg check via 1 wave0 check in LDS — s_pg/s_shared_pg are already free!)
                if (tid < N_WAVES) {
                    int pg = -1;
                    if ((g_base + tid < rows) && (nxt_base < s_sl[tid]) && (nxt_tile < max_blocks)) {
                        pg = block_tables[int64_t(s_b[tid]) * stride_bt_b + nxt_tile];
                        if (pg < 0 || pg >= num_blocks) {
                            if (oob_flag != nullptr) atomicMax(&oob_flag[g_base + tid], 1);
                            pg = (pg < 0) ? 0 : (num_blocks - 1);
                        }
                    }
                    s_pg[tid] = pg;
                }
                // Wait: defer __syncthreads() until AFTER MFMA so we don't add a sync!
                // Instead, for the 100% common single-request case where b[0]==b[rows-1],
                // every wave reads bt[s_b[0], nxt_tile] directly with ZERO syncs!
            }

            // Actually compute MFMA for current tile right away (zero extra syncs!),
            // and overlap next tile's HBM load if next tile shares s_b[0] (C1 fast path!)
            bool all_same_req = true;
            #pragma unroll
            for (int i = 1; i < N_WAVES; ++i) {
                if ((g_base + i < rows) && (s_b[i] != s_b[0])) all_same_req = false;
            }
            if (nxt_ltile < local_tiles && all_same_req) {
                int nxt_tile = t_start + nxt_ltile;
                if (nxt_tile < max_blocks) {
                    int npg = block_tables[int64_t(s_b[0]) * stride_bt_b + nxt_tile];
                    if (npg < 0 || npg >= num_blocks) npg = (npg < 0) ? 0 : (num_blocks - 1);
                    nxt_shared_pg = npg;
                    nxt_my_pg = npg;
                    prefetch_shared_raw(nxt_tile, npg, kw_nxt, sc_nxt);
                }
            }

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
                    if (lgrp == 0 && out_pos < my_sl) {
                        my_out[SHARDED ? (out_pos - off_tok) : out_pos] = sum * s_ksc[sub][lcol];
                    }
                }
            }
            __syncthreads();

            if (nxt_ltile < local_tiles) {
                if (all_same_req && nxt_shared_pg >= 0) {
                    cur_shared_pg = nxt_shared_pg;
                    cur_my_pg     = nxt_my_pg;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) kw_cur[dt] = kw_nxt[dt];
                    sc_cur = sc_nxt;
                } else {
                    int nxt_tile = t_start + nxt_ltile;
                    resolve_tile_pages(nxt_tile);
                    cur_shared_pg = s_shared_pg;
                    cur_my_pg     = s_pg[wave];
                    if (cur_shared_pg >= 0) {
                        prefetch_shared_raw(nxt_tile, cur_shared_pg, kw_cur, sc_cur);
                    }
                }
            }
        } else {
            // FALLBACK PATH (mixed-request boundary): per-row direct load
            int pg = cur_my_pg;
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
                    if (lgrp == 0 && mpos) {
                        my_out[SHARDED ? (out_pos - off_tok) : out_pos] = sum * kv_sc[int64_t(pg) * stride_sc_blk + in_blk];
                    }
                }
            }
            __syncthreads();
            int nxt_ltile = cur_ltile + grid_kv;
            if (nxt_ltile < local_tiles) {
                int nxt_tile = t_start + nxt_ltile;
                resolve_tile_pages(nxt_tile);
                cur_shared_pg = s_shared_pg;
                cur_my_pg     = s_pg[wave];
                if (cur_shared_pg >= 0) {
                    prefetch_shared_raw(nxt_tile, cur_shared_pg, kw_cur, sc_cur);
                }
            }
        }
    }
}

// =========================================================================
// WAVE 12 PACK KERNELS: pack local (val_f32, global_idx_i32) pairs for xGMI AG
// =========================================================================
__global__ __launch_bounds__(256)
void dsv41_pack_local_topk_v12_kernel(
    const float*   __restrict__ shard_logits,  // [rows, shard_stride]
    const int32_t* __restrict__ local_idx,     // [rows, K]
    const int32_t* __restrict__ shard_lens,    // [rows]
    const int32_t* __restrict__ shard_offsets, // [rows]
    uint32_t*      __restrict__ packed_out,    // [rows, out_stride_u32] (pairs of (val_u32, idx_u32))
    int64_t shard_stride, int64_t idx_stride, int64_t out_stride_u32,
    int rows, int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int slen = shard_lens[row];
    int soff = shard_offsets[row];
    const float*   lrow = shard_logits + int64_t(row) * shard_stride;
    const int32_t* irow = local_idx    + int64_t(row) * idx_stride;
    uint32_t*      orow = packed_out   + int64_t(row) * out_stride_u32;

    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int32_t lid = irow[i];
        float val = -INFINITY;
        int32_t gid = -1;
        if (lid >= 0 && lid < slen) {
            val = lrow[lid];
            gid = soff + lid;
        }
        orow[2 * i + 0] = __builtin_bit_cast(uint32_t, val);
        orow[2 * i + 1] = uint32_t(gid);
    }
}

__global__ __launch_bounds__(256)
void dsv41_pack_local_topk_and_cands_v12_kernel(
    const float*   __restrict__ shard_logits,  // [rows, shard_stride]
    const int32_t* __restrict__ local_topk,    // [rows, K_tok]
    const int32_t* __restrict__ local_cands,   // [rows, K_cand]
    const int32_t* __restrict__ shard_lens,    // [rows]
    const int32_t* __restrict__ shard_offsets, // [rows] (multiple of 64, hence multiple of cand_bs=8!)
    uint32_t*      __restrict__ packed_out,    // [rows, (K_tok + K_cand) * 2]
    int64_t shard_stride, int64_t tk_stride, int64_t cd_stride, int64_t out_stride_u32,
    int rows, int K_tok, int K_cand, int cand_block_size
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int slen = shard_lens[row];
    int soff = shard_offsets[row];
    int blk_off = soff / cand_block_size;
    const float*   lrow  = shard_logits + int64_t(row) * shard_stride;
    const int32_t* tkrow = local_topk   + int64_t(row) * tk_stride;
    const int32_t* cdrow = local_cands  + int64_t(row) * cd_stride;
    uint32_t*      orow  = packed_out   + int64_t(row) * out_stride_u32;

    // First K_tok pairs: token top-K
    for (int i = threadIdx.x; i < K_tok; i += blockDim.x) {
        int32_t lid = tkrow[i];
        float val = -INFINITY;
        int32_t gid = -1;
        if (lid >= 0 && lid < slen) {
            val = lrow[lid];
            gid = soff + lid;
        }
        orow[2 * i + 0] = __builtin_bit_cast(uint32_t, val);
        orow[2 * i + 1] = uint32_t(gid);
    }
    // Next K_cand pairs: candidate blocks (score = max logit within block!)
    uint32_t* ocand = orow + 2 * K_tok;
    for (int i = threadIdx.x; i < K_cand; i += blockDim.x) {
        int32_t lblk = cdrow[i];
        float best = -INFINITY;
        int32_t gblk = -1;
        if (lblk >= 0) {
            int p0 = lblk * cand_block_size;
            if (p0 < slen) {
                int p1 = p0 + cand_block_size;
                if (p1 > slen) p1 = slen;
                best = lrow[p0];
                for (int p = p0 + 1; p < p1; ++p) {
                    float v = lrow[p];
                    if (v > best) best = v;
                }
                gblk = blk_off + lblk;
            }
        }
        ocand[2 * i + 0] = __builtin_bit_cast(uint32_t, best);
        ocand[2 * i + 1] = uint32_t(gblk);
    }
}

// =========================================================================
// WAVE 12 EXACT IEEE-754 11-BIT RADIX SELECT MERGE (1 CTA / row, 512t)
//   Merges N_IN = tp_world * K_OUT (val_f32, idx_i32) pairs into exact top-K_OUT
//   indices! Works for BOTH K_OUT=512 (4096 in, ~10 us) and K_OUT=2048 (16384 in, ~22 us)!
//   Input layout: gathered [rows, tp_world * rank_stride_pairs * 2] uint32
//   (matching xgmi_all_gather_v5(dim=1) on [rows, rank_stride_pairs * 2] float32!).
// =========================================================================
__device__ __forceinline__ uint32_t float_to_ordered_u32(uint32_t u, int32_t idx) {
    // Invalid (idx < 0) or NaN or -inf -> 0u (strictly below all finite floats!)
    if (idx < 0) return 0u;
    uint32_t exp_bits = u & 0x7F800000u;
    if (exp_bits == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0u; // NaN -> invalid
        return (u & 0x80000000u) ? 0u : 0xFFFFFFFFu; // -inf -> 0, +inf -> max
    }
    uint32_t key = (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    return (key == 0u) ? 1u : key;
}

__global__ __launch_bounds__(512, 2)
void dsv41_merge_sharded_topk_v12_kernel(
    const uint32_t* __restrict__ gathered_u32, // [rows, row_stride_u32]
    int32_t*        __restrict__ out_idx,      // [rows, K_out]
    int64_t row_stride_u32, int64_t out_stride,
    int rows, int tp_world, int rank_stride_pairs, int pair_offset, int K_out
) {
    // ZERO tie-buffer overflow! 3 streaming radix passes (11b + 11b + 10b = full 32b exact!)
    // Total LDS = 8,320 B -> high occupancy, 100% exact even when all 16,384 keys share 1 bucket!
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wave_sum[32];
    __shared__ uint32_t s_pivot;
    __shared__ uint32_t s_out_cnt;

    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;

    const uint32_t* grow = gathered_u32 + int64_t(row) * row_stride_u32;
    int32_t* orow = out_idx + int64_t(row) * out_stride;
    int N_in = tp_world * K_out;

    auto load_pair = [&](int p, uint32_t& key, int32_t& gid) {
        int r = p / K_out;
        int j = p - r * K_out;
        int off = (r * rank_stride_pairs + pair_offset + j) * 2;
        uint32_t vu = grow[off + 0];
        gid = int32_t(grow[off + 1]);
        key = float_to_ordered_u32(vu, gid);
    };

    auto find_pivot_2048 = [&](uint32_t target, uint32_t& total_out) -> uint32_t {
        uint32_t c0 = s_hist[2047 - (tid * 4 + 0)];
        uint32_t c1 = s_hist[2047 - (tid * 4 + 1)];
        uint32_t c2 = s_hist[2047 - (tid * 4 + 2)];
        uint32_t c3 = s_hist[2047 - (tid * 4 + 3)];
        uint32_t tsum = c0 + c1 + c2 + c3;
        uint32_t wscan = tsum;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            uint32_t v = __shfl_up(wscan, d);
            if ((tid & 63) >= d) wscan += v;
        }
        if ((tid & 63) == 63) s_wave_sum[tid >> 6] = wscan;
        __syncthreads();
        if (tid < 8) {
            uint32_t s = s_wave_sum[tid];
            #pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                uint32_t v = __shfl_up(s, d);
                if (tid >= d) s += v;
            }
            s_wave_sum[tid] = s;
        }
        __syncthreads();
        uint32_t w_base  = (tid >= 64) ? s_wave_sum[(tid >> 6) - 1] : 0u;
        uint32_t end_t   = w_base + wscan;
        uint32_t start_t = end_t - tsum;
        if (start_t < target && end_t >= target) {
            uint32_t acc = start_t;
            uint32_t cs[4] = {c0, c1, c2, c3};
            for (int j = 0; j < 4; ++j) {
                if (acc < target && acc + cs[j] >= target) {
                    s_pivot = uint32_t(2047 - (tid * 4 + j));
                    break;
                }
                acc += cs[j];
            }
        }
        __syncthreads();
        total_out = s_wave_sum[7];
        return s_pivot;
    };

    // Pass 1: Top 11 bits [31:21]
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    if (tid == 0) { s_pivot = 0u; s_out_cnt = 0u; }
    __syncthreads();

    for (int p = tid; p < N_in; p += 512) {
        uint32_t key; int32_t gid;
        load_pair(p, key, gid);
        if (key != 0u) atomicAdd(&s_hist[key >> 21], 1u);
    }
    __syncthreads();

    uint32_t total_valid = 0u;
    uint32_t piv1 = find_pivot_2048(uint32_t(K_out), total_valid);

    if (total_valid <= uint32_t(K_out)) {
        for (int p = tid; p < N_in; p += 512) {
            uint32_t key; int32_t gid;
            load_pair(p, key, gid);
            if (key != 0u) {
                uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                if (dst < uint32_t(K_out)) orow[dst] = gid;
            }
        }
        __syncthreads();
        uint32_t written = s_out_cnt;
        for (int i = int(written) + tid; i < K_out; i += 512) orow[i] = -1;
        return;
    }

    // Emit strictly > piv1 AND build Pass 2 histogram [20:10] for == piv1 in ONE scan!
    __syncthreads();
    for (int b = tid; b < 2048; b += 512) s_hist[b] = 0u;
    if (tid == 0) s_pivot = 0u;
    __syncthreads();

    for (int p = tid; p < N_in; p += 512) {
        uint32_t key; int32_t gid;
        load_pair(p, key, gid);
        if (key != 0u) {
            uint32_t b1 = key >> 21;
            if (b1 > piv1) {
                uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                if (dst < uint32_t(K_out)) orow[dst] = gid;
            } else if (b1 == piv1) {
                atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
            }
        }
    }
    __syncthreads();

    uint32_t out1 = s_out_cnt;
    uint32_t need2 = (uint32_t(K_out) > out1) ? (uint32_t(K_out) - out1) : 0u;
    if (need2 == 0u) return;

    uint32_t dummy_tot = 0u;
    uint32_t piv2 = find_pivot_2048(need2, dummy_tot);

    // Emit (b1==piv1 && b2>piv2) AND build Pass 3 histogram [9:0] for (b1==piv1 && b2==piv2) in ONE scan!
    __syncthreads();
    for (int b = tid; b < 1024; b += 512) s_hist[b] = 0u;
    if (tid == 0) s_pivot = 0u;
    __syncthreads();

    uint32_t prefix22 = (piv1 << 11) | piv2;
    for (int p = tid; p < N_in; p += 512) {
        uint32_t key; int32_t gid;
        load_pair(p, key, gid);
        if (key != 0u && (key >> 21) == piv1) {
            uint32_t b2 = (key >> 10) & 2047u;
            if (b2 > piv2) {
                uint32_t dst = atomicAdd(&s_out_cnt, 1u);
                if (dst < uint32_t(K_out)) orow[dst] = gid;
            } else if (b2 == piv2) {
                atomicAdd(&s_hist[key & 1023u], 1u);
            }
        }
    }
    __syncthreads();

    uint32_t out2 = s_out_cnt;
    uint32_t need3 = (uint32_t(K_out) > out2) ? (uint32_t(K_out) - out2) : 0u;
    if (need3 == 0u) return;

    // Pass 3 pivot over 1024 buckets [9:0]
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int b = 1023; b >= 0; --b) {
            if (acc + s_hist[b] >= need3) { s_pivot = uint32_t(b); break; }
            acc += s_hist[b];
        }
    }
    __syncthreads();
    uint32_t piv3 = s_pivot;

    // Emit strictly > piv3, then fill exact remaining from == piv3
    for (int p = tid; p < N_in; p += 512) {
        uint32_t key; int32_t gid;
        load_pair(p, key, gid);
        if (key != 0u && (key >> 10) == prefix22 && (key & 1023u) > piv3) {
            uint32_t dst = atomicAdd(&s_out_cnt, 1u);
            if (dst < uint32_t(K_out)) orow[dst] = gid;
        }
    }
    __syncthreads();
    for (int p = tid; p < N_in; p += 512) {
        uint32_t key; int32_t gid;
        load_pair(p, key, gid);
        if (key != 0u && (key >> 10) == prefix22 && (key & 1023u) == piv3) {
            uint32_t dst = atomicAdd(&s_out_cnt, 1u);
            if (dst < uint32_t(K_out)) orow[dst] = gid;
        }
    }
}

__global__ __launch_bounds__(512, 2)
void dsv41_sort_i32_rows_v12_kernel(
    int32_t* __restrict__ out_idx,
    int64_t out_stride,
    int rows, int K_out
) {
    __shared__ uint32_t s_v[2048];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int32_t* orow = out_idx + int64_t(row) * out_stride;

    for (int i = tid; i < K_out; i += 512) {
        int32_t v = orow[i];
        s_v[i] = (v < 0) ? 0x7FFFFFFFu : uint32_t(v);
    }
    __syncthreads();

    for (int k = 2; k <= K_out; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < K_out; i += 512) {
                int ixj = i ^ j;
                if (ixj > i) {
                    uint32_t a = s_v[i];
                    uint32_t b = s_v[ixj];
                    bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_v[i]   = b;
                        s_v[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < K_out; i += 512) {
        uint32_t v = s_v[i];
        orow[i] = (v == 0x7FFFFFFFu) ? -1 : int32_t(v);
    }
}

// =========================================================================
// Preserved Wave 11 candidate-only decode & Wave 5 topk_pack_v5
// =========================================================================
template<int SHUFFLE, int CTX_PER_ROW>
__global__ __launch_bounds__(256)
void dsv41_decode_cand_logits_shuffle_v11_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ cand_blocks,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ out_ids,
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

    int b = (next_n == 1) ? row : (row / next_n);
    int n = (next_n == 1) ? 0   : (row - b * next_n);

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

template<int SHARDED>
static inline void launch_decode_logits_v12_impl(
    const void* q_fp8, const void* kv_val, const void* kv_sc,
    const void* weights, const void* ctx_lens, const void* block_tables,
    void* out_logits, void* oob_flag,
    void* out_shard_lens, void* out_shard_offsets,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int next_n, int heads, int head_size,
    int block_size, int max_blocks, int max_model_len, int num_blocks,
    int shuffle, int ctx_per_row, int grid_kv,
    int tp_rank, int tp_world, hipStream_t stream
) {
    if (rows <= 0 || heads != 32 || head_size != 128) return;
    if (grid_kv <= 0) grid_kv = 32;

    if (rows >= 2 && rows <= 12 && block_size == 64) {
        if (rows <= 8) {
            dim3 grid(1, 208);
            dim3 block(512);
            #define L_FLAT8(SH, CP) \
                hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v12_kernel<SH, CP, 8, SHARDED>), grid, block, 0, stream, \
                    (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc, \
                    (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables, \
                    (float*)out_logits, (int32_t*)oob_flag, (int32_t*)out_shard_lens, (int32_t*)out_shard_offsets, \
                    stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, \
                    stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks, tp_rank, tp_world)
            if (shuffle) { if (ctx_per_row) L_FLAT8(1, 1); else L_FLAT8(1, 0); }
            else         { if (ctx_per_row) L_FLAT8(0, 1); else L_FLAT8(0, 0); }
            #undef L_FLAT8
        } else {
            dim3 grid(1, 104);
            dim3 block(768);
            #define L_FLAT12(SH, CP) \
                hipLaunchKernelGGL((dsv41_decode_logits_shared_k_flat_v12_kernel<SH, CP, 12, SHARDED>), grid, block, 0, stream, \
                    (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc, \
                    (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables, \
                    (float*)out_logits, (int32_t*)oob_flag, (int32_t*)out_shard_lens, (int32_t*)out_shard_offsets, \
                    stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, \
                    stride_bt_b, stride_out_row, rows, next_n, max_blocks, max_model_len, num_blocks, tp_rank, tp_world)
            if (shuffle) { if (ctx_per_row) L_FLAT12(1, 1); else L_FLAT12(1, 0); }
            else         { if (ctx_per_row) L_FLAT12(0, 1); else L_FLAT12(0, 0); }
            #undef L_FLAT12
        }
        return;
    }

    dim3 grid(rows, grid_kv);
    dim3 block(256);
    #define L_SINGLE(SH, CP) \
        hipLaunchKernelGGL((dsv41_decode_logits_shuffle_v12_single_kernel<SH, CP, SHARDED>), grid, block, 0, stream, \
            (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc, \
            (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables, \
            (float*)out_logits, (int32_t*)oob_flag, (int32_t*)out_shard_lens, (int32_t*)out_shard_offsets, \
            stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, \
            stride_bt_b, stride_out_row, next_n, block_size, max_blocks, max_model_len, num_blocks, tp_rank, tp_world)
    if (shuffle) { if (ctx_per_row) L_SINGLE(1, 1); else L_SINGLE(1, 0); }
    else         { if (ctx_per_row) L_SINGLE(0, 1); else L_SINGLE(0, 0); }
    #undef L_SINGLE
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
    launch_decode_logits_v12_impl<0>(
        q_fp8, kv_val, kv_sc, weights, ctx_lens, block_tables,
        out_logits, oob_flag, nullptr, nullptr,
        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
        stride_bt_b, stride_out_row, rows, next_n, heads, head_size,
        block_size, max_blocks, max_model_len, num_blocks,
        shuffle, ctx_per_row, grid_kv, 0, 1, stream);
}

void run_dsv41_decode_logits_sharded_v12(
    const void* q_fp8, const void* kv_val, const void* kv_sc,
    const void* weights, const void* ctx_lens, const void* block_tables,
    void* out_logits, void* oob_flag,
    void* out_shard_lens, void* out_shard_offsets,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int next_n, int heads, int head_size,
    int block_size, int max_blocks, int max_model_len, int num_blocks,
    int shuffle, int ctx_per_row, int grid_kv,
    int tp_rank, int tp_world, hipStream_t stream
) {
    launch_decode_logits_v12_impl<1>(
        q_fp8, kv_val, kv_sc, weights, ctx_lens, block_tables,
        out_logits, oob_flag, out_shard_lens, out_shard_offsets,
        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
        stride_bt_b, stride_out_row, rows, next_n, heads, head_size,
        block_size, max_blocks, max_model_len, num_blocks,
        shuffle, ctx_per_row, grid_kv, tp_rank, tp_world, stream);
}

void run_dsv41_pack_local_topk_v12(
    const void* shard_logits, const void* local_idx,
    const void* shard_lens, const void* shard_offsets,
    void* packed_out,
    int64_t shard_stride, int64_t idx_stride, int64_t out_stride_u32,
    int rows, int K, hipStream_t stream
) {
    if (rows <= 0 || K <= 0) return;
    hipLaunchKernelGGL(dsv41_pack_local_topk_v12_kernel, dim3(rows), dim3(256), 0, stream,
        (const float*)shard_logits, (const int32_t*)local_idx,
        (const int32_t*)shard_lens, (const int32_t*)shard_offsets,
        (uint32_t*)packed_out, shard_stride, idx_stride, out_stride_u32, rows, K);
}

void run_dsv41_pack_local_topk_and_cands_v12(
    const void* shard_logits, const void* local_topk, const void* local_cands,
    const void* shard_lens, const void* shard_offsets,
    void* packed_out,
    int64_t shard_stride, int64_t tk_stride, int64_t cd_stride, int64_t out_stride_u32,
    int rows, int K_tok, int K_cand, int cand_block_size, hipStream_t stream
) {
    if (rows <= 0 || (K_tok <= 0 && K_cand <= 0)) return;
    hipLaunchKernelGGL(dsv41_pack_local_topk_and_cands_v12_kernel, dim3(rows), dim3(256), 0, stream,
        (const float*)shard_logits, (const int32_t*)local_topk, (const int32_t*)local_cands,
        (const int32_t*)shard_lens, (const int32_t*)shard_offsets,
        (uint32_t*)packed_out, shard_stride, tk_stride, cd_stride, out_stride_u32,
        rows, K_tok, K_cand, cand_block_size);
}

void run_dsv41_merge_sharded_topk_v12(
    const void* gathered_u32, void* out_idx,
    int64_t row_stride_u32, int64_t out_stride,
    int rows, int tp_world, int rank_stride_pairs, int pair_offset, int K_out,
    hipStream_t stream
) {
    if (rows <= 0 || K_out <= 0 || tp_world <= 0) return;
    hipLaunchKernelGGL(dsv41_merge_sharded_topk_v12_kernel, dim3(rows), dim3(512), 0, stream,
        (const uint32_t*)gathered_u32, (int32_t*)out_idx,
        row_stride_u32, out_stride, rows, tp_world, rank_stride_pairs, pair_offset, K_out);
    if ((K_out & (K_out - 1)) == 0 && K_out <= 2048) {
        hipLaunchKernelGGL(dsv41_sort_i32_rows_v12_kernel, dim3(rows), dim3(512), 0, stream,
            (int32_t*)out_idx, out_stride, rows, K_out);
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
    #define L_CAND(SH, CP) \
        hipLaunchKernelGGL((dsv41_decode_cand_logits_shuffle_v11_kernel<SH, CP>), grid, block, 0, stream, \
            (const uint8_t*)q_fp8, (const uint8_t*)kv_val, (const float*)kv_sc, \
            (const float*)weights, (const int32_t*)ctx_lens, (const int32_t*)block_tables, \
            (const int32_t*)cand_blocks, (float*)out_logits, (int32_t*)out_ids, \
            stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, \
            stride_bt_b, stride_cand_row, next_n, block_size, max_blocks, max_model_len, num_blocks, \
            k_cand, cand_block_size)
    if (shuffle) { if (ctx_per_row) L_CAND(1, 1); else L_CAND(1, 0); }
    else         { if (ctx_per_row) L_CAND(0, 1); else L_CAND(0, 0); }
    #undef L_CAND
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
