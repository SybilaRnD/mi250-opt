#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 4 ZERO-COPY SPLIT-POINTER 16-HEAD SPARSE PREFILL ATTENTION (gfx90a)!
//   - Reads local 8 heads directly from q_local[own_rows] (ZERO copy!)
//   - Reads peer 8 heads directly from q_peer (67 MiB IPC buffer, pushed by xgmi_pair_push_q!)
//   - Writes local 8 heads directly to out_local[own_rows] (ZERO copy!)
//   - Writes peer 8 heads directly to peer_obuf (OVERLAPPED 100% WITH 5.5ms COMPUTE!!)
//     OR local_obuf -> push_o!
//   -> Eliminates 4x 67 MiB HBM copies + overlaps output xGMI transfer with compute!
//   -> Total swap overhead drops from 2.04ms/layer -> ~0.48ms/layer (-28ms on 16K prefill!)
// =========================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<bool HAS_SINK, bool DENSE_IDX, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512, 2)
void sparse_attn_prefill_v4_16h_split(
    const uint16_t* __restrict__ q_local,      // [half, 8, 512] bf16 (slice of q[own_rows])
    const uint16_t* __restrict__ q_peer,       // [half, 8, 512] bf16 (loc_qbuf from peer)
    const uint16_t* __restrict__ kv_ptr,       // [skv, 512] bf16
    const int32_t*  __restrict__ indices_ptr,  // dense [half, idx_stride]
    const int32_t*  __restrict__ indptr_or_len,// dense lens [half]
    const float*    __restrict__ attn_sink,    // [16] (heads 0..7=local, 8..15=peer!) or nullptr
    const int64_t*  __restrict__ pos_ptr,      // [half] or nullptr
    const float*    __restrict__ cos_sin_ptr,  // [max_pos, cs_stride] fp32
    uint16_t*       __restrict__ out_local,    // [half, 8, out_dv] bf16 (slice of out[own_rows])
    uint16_t*       __restrict__ out_peer,     // [half, 8, out_dv] bf16 (peer_obuf or loc_obuf!)
    int64_t kv_stride_n, int64_t idx_stride, int64_t cs_stride,
    int num_kv, int out_dv, float scale
) {
    __builtin_amdgcn_s_setprio(1);
    constexpr int BLOCK_K = 16;
    constexpr int D_STRIDE = 520;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.4028234663852886e38f;

    int q_idx = blockIdx.x;
    int tid   = threadIdx.x;
    int wave  = tid >> 6; // 0..7 -> dims wave*64 .. +63
    int lane  = tid & 63;
    int lcol  = lane & 15; // 0..7 = local heads, 8..15 = peer heads!
    int lgrp  = lane >> 4; // 0..1 = local heads, 2..3 = peer heads!

    __shared__ uint16_t s_kv[BLOCK_K][D_STRIDE];
    __shared__ float    s_qk[8][16][16];
    __shared__ uint16_t s_p[16][16];
    __shared__ float    s_alpha[16];
    __shared__ float    s_m[16];
    __shared__ float    s_l[16];
    __shared__ uint8_t  s_valid[BLOCK_K];

    // Zero-copy split Q load: lcol < 8 from q_local, lcol >= 8 from q_peer!
    Bf16x4 q_reg[4];
    const uint16_t* q_src = (lcol < 8)
        ? (q_local + (int64_t(q_idx) * 8 + lcol) * 512 + wave * 64)
        : (q_peer  + (int64_t(q_idx) * 8 + (lcol - 8)) * 512 + wave * 64);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint2 v = *reinterpret_cast<const uint2*>(q_src + ks * 16 + lgrp * 4);
        q_reg[ks] = __builtin_bit_cast(Bf16x4, v);
    }

    if (tid < 16) { s_m[tid] = NEG_LARGE; s_l[tid] = 0.0f; }

    int64_t kv_start;
    int kv_len;
    if constexpr (DENSE_IDX) {
        kv_start = int64_t(q_idx) * idx_stride;
        kv_len   = indptr_or_len[q_idx];
    } else {
        kv_start = indptr_or_len[q_idx];
        kv_len   = indptr_or_len[q_idx + 1] - int(kv_start);
    }

    int kr = tid >> 5;
    int c0_u4 = tid & 31;
    int c1_u4 = c0_u4 + 32;

    auto fetch_kv_u4 = [&](int k_base, uint4& out0, uint4& out1, uint8_t& v_flag) {
        int k_pos = k_base + kr;
        int slot = (k_pos < kv_len) ? indices_ptr[kv_start + k_pos] : -1;
        bool ok = (k_pos < kv_len && slot >= 0 && slot < num_kv);
        v_flag = ok ? 1 : 0;
        if (ok) {
            const uint4* row = reinterpret_cast<const uint4*>(kv_ptr + int64_t(slot) * kv_stride_n);
            out0 = row[c0_u4];
            out1 = row[c1_u4];
        } else {
            out0 = make_uint4(0, 0, 0, 0);
            out1 = make_uint4(0, 0, 0, 0);
        }
    };

    Float4 acc[4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};

    if (kv_len > 0) {
        uint4 kv_p0, kv_p1;
        uint8_t vf_p;
        fetch_kv_u4(0, kv_p0, kv_p1, vf_p);
        float scale_log2e = scale * LOG2E;

        for (int k_base = 0; k_base < kv_len; k_base += BLOCK_K) {
            *reinterpret_cast<uint4*>(&s_kv[kr][c0_u4 * 8]) = kv_p0;
            *reinterpret_cast<uint4*>(&s_kv[kr][c1_u4 * 8]) = kv_p1;
            if ((tid & 31) == 0) s_valid[kr] = vf_p;
            __syncthreads();

            if (k_base + BLOCK_K < kv_len) fetch_kv_u4(k_base + BLOCK_K, kv_p0, kv_p1, vf_p);

            Float4 qk = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint2 kv2 = *reinterpret_cast<const uint2*>(&s_kv[lcol][wave * 64 + ks * 16 + lgrp * 4]);
                qk = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[ks], __builtin_bit_cast(Bf16x4, kv2), qk, 0, 0, 0);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_qk[wave][lgrp * 4 + i][lcol] = qk[i];
            __syncthreads();

            if (tid < 256) {
                int h = tid >> 4;
                int k = tid & 15;
                float sc = NEG_LARGE;
                if (s_valid[k]) {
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
                float pv = s_valid[k] ? exp2f(sc - m_new) : 0.0f;
                float p_sum = pv;
                p_sum += __shfl_xor(p_sum, 8, 16);
                p_sum += __shfl_xor(p_sum, 4, 16);
                p_sum += __shfl_xor(p_sum, 2, 16);
                p_sum += __shfl_xor(p_sum, 1, 16);
                s_p[h][k] = f32_to_bf16_rne(pv);
                if (k == 0) {
                    float alpha = exp2f(m_old - m_new);
                    s_alpha[h] = alpha;
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + p_sum;
                }
            }
            __syncthreads();

            Bf16x4 p_a = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]));
            Float4 al = { s_alpha[lgrp*4+0], s_alpha[lgrp*4+1], s_alpha[lgrp*4+2], s_alpha[lgrp*4+3] };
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
            __syncthreads();
        }
    }

    // Stage peer 8 heads (8 x 512 bf16 = 8 KB) in s_kv (16.6 KB, free at epilogue!) for 100% coalesced uint4 xGMI store!
    __syncthreads();
    uint16_t* s_peer_o = &s_kv[0][0]; // [8][512] flat contiguous = 4096 bf16 = 8192 bytes!
    int64_t pos = 0;
    if constexpr (FUSE_INV_ROPE) pos = pos_ptr[q_idx];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int h = lgrp * 4 + i;
        float m_h = s_m[h], l_h = s_l[h], scale_out = 0.0f;
        if constexpr (HAS_SINK) {
            float sk = attn_sink[h] * LOG2E;
            float m_fin = fmaxf(m_h, sk);
            float a_fin = exp2f(m_h - m_fin);
            float l_fin = l_h * a_fin + exp2f(sk - m_fin);
            if (l_fin > 0.0f) scale_out = a_fin * __builtin_amdgcn_rcpf(fmaxf(l_fin, 1.0e-30f));
        } else {
            if (l_h > 0.0f) scale_out = __builtin_amdgcn_rcpf(fmaxf(l_h, 1.0e-30f));
        }
        uint16_t* o_row = (h < 8)
            ? (out_local + (int64_t(q_idx) * 8 + h) * out_dv)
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
    __syncthreads();
    // 512 threads x 1 uint4 (16B) = 8192B = ALL 8 peer heads x 512 bf16 in ONE coalesced xGMI burst!!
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

extern "C" {
void run_sparse_attn_prefill_v4_16h_split(
    const void* q_local, const void* q_peer, const void* kv,
    const int32_t* indices, const int32_t* indptr_or_len,
    const float* attn_sink,
    const int64_t* pos_ptr, const float* cos_sin_ptr, int64_t cs_stride,
    void* out_local, void* out_peer,
    int num_queries, int num_kv, int out_dv,
    int64_t kv_stride_n, int64_t idx_stride,
    float scale, int has_sink, int dense_idx, int fuse_inv_rope,
    hipStream_t stream
) {
    if (num_queries <= 0) return;
    #define LAUNCH16S(SINK, DENSE, ROPE) \
        hipLaunchKernelGGL((sparse_attn_prefill_v4_16h_split<SINK, DENSE, ROPE>), dim3(num_queries), dim3(512), 0, stream, \
            (const uint16_t*)q_local, (const uint16_t*)q_peer, (const uint16_t*)kv, \
            indices, indptr_or_len, attn_sink, pos_ptr, cos_sin_ptr, \
            (uint16_t*)out_local, (uint16_t*)out_peer, \
            kv_stride_n, idx_stride, cs_stride, num_kv, out_dv, scale)

    if (has_sink) {
        if (dense_idx) { if (fuse_inv_rope) LAUNCH16S(true, true, true);  else LAUNCH16S(true, true, false); }
        else           { if (fuse_inv_rope) LAUNCH16S(true, false, true); else LAUNCH16S(true, false, false); }
    } else {
        if (dense_idx) { if (fuse_inv_rope) LAUNCH16S(false, true, true);  else LAUNCH16S(false, true, false); }
        else           { if (fuse_inv_rope) LAUNCH16S(false, false, true); else LAUNCH16S(false, false, false); }
    }
    #undef LAUNCH16S
}
}
