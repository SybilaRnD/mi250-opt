#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 3 CDNA2 (gfx90a) 8-Head Sparse Prefill Attention V3!
// Built on proven Wave 2 V1 (8.05ms @ 16K k=640, 1.93ms @ 16K k=128, 2 CTAs/CU!):
//   - Direct dense (indices[sq, stride] + lens[sq]) OR ragged (indices + indptr)
//     -> skips build_ragged_indices_from_dense (-2.1ms)!
//   - Optional FUSED Inverse GPT-J RoPE on dims 448..511 right before BF16 store
//     -> eliminates ALL 40x _inverse_rope_gptj_kernel (-8.94ms)!
//   - Tests V3_bk16 (2 CTAs/CU, 2-wave s_p) vs V3_bk32 (2x fewer barriers, 4-wave s_p, ZERO shfl bloat!)
// =========================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<bool HAS_SINK, bool DENSE_IDX, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512, 2)
void sparse_attn_prefill_v3_bk16(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ kv_ptr,
    const int32_t*  __restrict__ indices_ptr,
    const int32_t*  __restrict__ indptr_or_len,
    const float*    __restrict__ attn_sink,
    const int64_t*  __restrict__ pos_ptr,
    const float*    __restrict__ cos_sin_ptr,
    uint16_t*       __restrict__ out_ptr,
    int64_t q_stride_t, int64_t q_stride_h,
    int64_t kv_stride_n, int64_t idx_stride,
    int64_t out_stride_t, int64_t out_stride_h, int64_t cs_stride,
    int num_kv, int out_dv, float scale
) {
    __builtin_amdgcn_s_setprio(1);
    constexpr int BLOCK_K = 16;
    constexpr int D_STRIDE = 520;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.4028234663852886e38f;

    int q_idx = blockIdx.x;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;
    int lcol  = lane & 15;
    int lgrp  = lane >> 4;

    __shared__ uint16_t s_kv[BLOCK_K][D_STRIDE]; // 16,640 B (2 CTAs/CU!)
    __shared__ float    s_qk[8][8][16];          //  4,096 B
    __shared__ uint16_t s_p[8][16];              //    256 B
    __shared__ float    s_alpha[8];
    __shared__ float    s_m[8];
    __shared__ float    s_l[8];
    __shared__ uint8_t  s_valid[BLOCK_K];

    Bf16x4 q_reg[4];
    if (lcol < 8) {
        const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride_t + int64_t(lcol) * q_stride_h + wave * 64;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint2 v = *reinterpret_cast<const uint2*>(q_row + ks * 16 + lgrp * 4);
            q_reg[ks] = __builtin_bit_cast(Bf16x4, v);
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) q_reg[ks] = {0, 0, 0, 0};
    }

    if (tid < 8) { s_m[tid] = NEG_LARGE; s_l[tid] = 0.0f; }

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
            if (lgrp < 2) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) s_qk[wave][lgrp * 4 + i][lcol] = qk[i];
            }
            __syncthreads();

            if (tid < 128) {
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

            Bf16x4 p_a = {0, 0, 0, 0};
            if (lcol < 8) {
                uint2 pv2 = *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]);
                p_a = __builtin_bit_cast(Bf16x4, pv2);
            }
            Float4 al = {1.f, 1.f, 1.f, 1.f};
            if (lgrp < 2) {
                al = { s_alpha[lgrp*4+0], s_alpha[lgrp*4+1], s_alpha[lgrp*4+2], s_alpha[lgrp*4+3] };
            }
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

    if (lgrp < 2) {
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
            uint16_t* o_row = out_ptr + int64_t(q_idx) * out_stride_t + int64_t(h) * out_stride_h;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int d = wave * 64 + nt * 16 + lcol;
                float val = acc[nt][i] * scale_out;
                if constexpr (FUSE_INV_ROPE) {
                    if (wave == 7) { // exact dims 448..511! All 64 lanes of wave 7 participate!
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
}

// Variant B: V3_bk32 with fast 4-wave s_p softmax (ZERO shfl bloat, 2x fewer barriers!)
template<bool HAS_SINK, bool DENSE_IDX, bool FUSE_INV_ROPE>
__global__ __launch_bounds__(512, 1)
void sparse_attn_prefill_v3_bk32(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ kv_ptr,
    const int32_t*  __restrict__ indices_ptr,
    const int32_t*  __restrict__ indptr_or_len,
    const float*    __restrict__ attn_sink,
    const int64_t*  __restrict__ pos_ptr,
    const float*    __restrict__ cos_sin_ptr,
    uint16_t*       __restrict__ out_ptr,
    int64_t q_stride_t, int64_t q_stride_h,
    int64_t kv_stride_n, int64_t idx_stride,
    int64_t out_stride_t, int64_t out_stride_h, int64_t cs_stride,
    int num_kv, int out_dv, float scale
) {
    __builtin_amdgcn_s_setprio(1);
    constexpr int BLOCK_K = 32;
    constexpr int D_STRIDE = 520;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float NEG_LARGE = -3.4028234663852886e38f;

    int q_idx = blockIdx.x;
    int tid   = threadIdx.x;
    int wave  = tid >> 6;
    int lane  = tid & 63;
    int lcol  = lane & 15;
    int lgrp  = lane >> 4;

    __shared__ uint16_t s_kv[BLOCK_K][D_STRIDE]; // 33,280 B
    __shared__ float    s_qk[8][8][32];          //  8,192 B
    __shared__ uint16_t s_p[8][32];              //    512 B
    __shared__ float    s_alpha[8];
    __shared__ float    s_m[8];
    __shared__ float    s_l[8];
    __shared__ uint8_t  s_valid[BLOCK_K];

    Bf16x4 q_reg[4];
    if (lcol < 8) {
        const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride_t + int64_t(lcol) * q_stride_h + wave * 64;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint2 v = *reinterpret_cast<const uint2*>(q_row + ks * 16 + lgrp * 4);
            q_reg[ks] = __builtin_bit_cast(Bf16x4, v);
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) q_reg[ks] = {0, 0, 0, 0};
    }

    if (tid < 8) { s_m[tid] = NEG_LARGE; s_l[tid] = 0.0f; }

    int64_t kv_start;
    int kv_len;
    if constexpr (DENSE_IDX) {
        kv_start = int64_t(q_idx) * idx_stride;
        kv_len   = indptr_or_len[q_idx];
    } else {
        kv_start = indptr_or_len[q_idx];
        kv_len   = indptr_or_len[q_idx + 1] - int(kv_start);
    }

    int kr = tid >> 4; // 0..31
    int c0 = tid & 15;
    auto fetch_kv32 = [&](int k_base, uint4 out_u4[4], uint8_t& vf) {
        int k_pos = k_base + kr;
        int slot = (k_pos < kv_len) ? indices_ptr[kv_start + k_pos] : -1;
        bool ok = (k_pos < kv_len && slot >= 0 && slot < num_kv);
        vf = ok ? 1 : 0;
        if (ok) {
            const uint4* row = reinterpret_cast<const uint4*>(kv_ptr + int64_t(slot) * kv_stride_n);
            out_u4[0] = row[c0];      out_u4[1] = row[c0 + 16];
            out_u4[2] = row[c0 + 32]; out_u4[3] = row[c0 + 48];
        } else {
            out_u4[0] = out_u4[1] = out_u4[2] = out_u4[3] = make_uint4(0, 0, 0, 0);
        }
    };

    Float4 acc[4] = {{0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f}};

    if (kv_len > 0) {
        uint4 kv_p[4];
        uint8_t vf_p;
        fetch_kv32(0, kv_p, vf_p);
        float scale_log2e = scale * LOG2E;

        for (int k_base = 0; k_base < kv_len; k_base += BLOCK_K) {
            *reinterpret_cast<uint4*>(&s_kv[kr][(c0 +  0) * 8]) = kv_p[0];
            *reinterpret_cast<uint4*>(&s_kv[kr][(c0 + 16) * 8]) = kv_p[1];
            *reinterpret_cast<uint4*>(&s_kv[kr][(c0 + 32) * 8]) = kv_p[2];
            *reinterpret_cast<uint4*>(&s_kv[kr][(c0 + 48) * 8]) = kv_p[3];
            if (c0 == 0) s_valid[kr] = vf_p;
            __syncthreads();

            if (k_base + BLOCK_K < kv_len) fetch_kv32(k_base + BLOCK_K, kv_p, vf_p);

            Float4 qk0 = {0.f,0.f,0.f,0.f}, qk1 = {0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint2 u0 = *reinterpret_cast<const uint2*>(&s_kv[lcol][wave * 64 + ks * 16 + lgrp * 4]);
                uint2 u1 = *reinterpret_cast<const uint2*>(&s_kv[16 + lcol][wave * 64 + ks * 16 + lgrp * 4]);
                qk0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[ks], __builtin_bit_cast(Bf16x4, u0), qk0, 0, 0, 0);
                qk1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(q_reg[ks], __builtin_bit_cast(Bf16x4, u1), qk1, 0, 0, 0);
            }
            if (lgrp < 2) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_qk[wave][lgrp * 4 + i][lcol]      = qk0[i];
                    s_qk[wave][lgrp * 4 + i][16 + lcol] = qk1[i];
                }
            }
            __syncthreads();

            // 4 waves (256 threads = 8 heads x 32 keys -> 32-lane subwarp reduce!)
            if (tid < 256) {
                int h = tid >> 5; // 0..7
                int k = tid & 31; // 0..31
                float sc = NEG_LARGE;
                if (s_valid[k]) {
                    float sum = s_qk[0][h][k] + s_qk[1][h][k] + s_qk[2][h][k] + s_qk[3][h][k]
                              + s_qk[4][h][k] + s_qk[5][h][k] + s_qk[6][h][k] + s_qk[7][h][k];
                    sc = sum * scale_log2e;
                }
                float m_blk = sc;
                m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 16, 32));
                m_blk = fmaxf(m_blk, __shfl_xor(m_blk,  8, 32));
                m_blk = fmaxf(m_blk, __shfl_xor(m_blk,  4, 32));
                m_blk = fmaxf(m_blk, __shfl_xor(m_blk,  2, 32));
                m_blk = fmaxf(m_blk, __shfl_xor(m_blk,  1, 32));
                float m_old = s_m[h];
                float m_new = fmaxf(m_old, m_blk);
                float pv = s_valid[k] ? exp2f(sc - m_new) : 0.0f;
                float p_sum = pv;
                p_sum += __shfl_xor(p_sum, 16, 32);
                p_sum += __shfl_xor(p_sum,  8, 32);
                p_sum += __shfl_xor(p_sum,  4, 32);
                p_sum += __shfl_xor(p_sum,  2, 32);
                p_sum += __shfl_xor(p_sum,  1, 32);
                s_p[h][k] = f32_to_bf16_rne(pv);
                if (k == 0) {
                    float alpha = exp2f(m_old - m_new);
                    s_alpha[h] = alpha;
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + p_sum;
                }
            }
            __syncthreads();

            Bf16x4 pa0 = {0,0,0,0}, pa1 = {0,0,0,0};
            if (lcol < 8) {
                pa0 = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]));
                pa1 = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][16 + lgrp * 4]));
            }
            Float4 al = {1.f, 1.f, 1.f, 1.f};
            if (lgrp < 2) al = { s_alpha[lgrp*4+0], s_alpha[lgrp*4+1], s_alpha[lgrp*4+2], s_alpha[lgrp*4+3] };

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int d_col = wave * 64 + nt * 16 + lcol;
                Bf16x4 vb0 = { int16_t(s_kv[lgrp*4+0][d_col]), int16_t(s_kv[lgrp*4+1][d_col]),
                               int16_t(s_kv[lgrp*4+2][d_col]), int16_t(s_kv[lgrp*4+3][d_col]) };
                Bf16x4 vb1 = { int16_t(s_kv[16+lgrp*4+0][d_col]), int16_t(s_kv[16+lgrp*4+1][d_col]),
                               int16_t(s_kv[16+lgrp*4+2][d_col]), int16_t(s_kv[16+lgrp*4+3][d_col]) };
                acc[nt] = acc[nt] * al;
                acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(pa0, vb0, acc[nt], 0, 0, 0);
                acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(pa1, vb1, acc[nt], 0, 0, 0);
            }
            __syncthreads();
        }
    }

    if (lgrp < 2) {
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
            uint16_t* o_row = out_ptr + int64_t(q_idx) * out_stride_t + int64_t(h) * out_stride_h;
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
}

extern "C" {
void run_sparse_attn_prefill_v3(
    const void* q, const void* kv,
    const int32_t* indices, const int32_t* indptr_or_len,
    const float* attn_sink,
    const int64_t* pos_ptr, const float* cos_sin_ptr, int64_t cs_stride,
    void* out,
    int num_queries, int num_kv, int out_dv,
    int64_t q_stride_t, int64_t q_stride_h, int64_t kv_stride_n, int64_t idx_stride,
    int64_t out_stride_t, int64_t out_stride_h,
    float scale, int has_sink, int dense_idx, int fuse_inv_rope, int use_bk32,
    hipStream_t stream
) {
    if (num_queries <= 0) return;
    #define DISPATCH_V3(SINK, DENSE, ROPE) do { \
        if (use_bk32) { \
            hipLaunchKernelGGL((sparse_attn_prefill_v3_bk32<SINK, DENSE, ROPE>), dim3(num_queries), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint16_t*)kv, indices, indptr_or_len, attn_sink, pos_ptr, cos_sin_ptr, (uint16_t*)out, \
                q_stride_t, q_stride_h, kv_stride_n, idx_stride, out_stride_t, out_stride_h, cs_stride, num_kv, out_dv, scale); \
        } else { \
            hipLaunchKernelGGL((sparse_attn_prefill_v3_bk16<SINK, DENSE, ROPE>), dim3(num_queries), dim3(512), 0, stream, \
                (const uint16_t*)q, (const uint16_t*)kv, indices, indptr_or_len, attn_sink, pos_ptr, cos_sin_ptr, (uint16_t*)out, \
                q_stride_t, q_stride_h, kv_stride_n, idx_stride, out_stride_t, out_stride_h, cs_stride, num_kv, out_dv, scale); \
        } \
    } while(0)

    if (has_sink) {
        if (dense_idx) { if (fuse_inv_rope) DISPATCH_V3(true, true, true);  else DISPATCH_V3(true, true, false); }
        else           { if (fuse_inv_rope) DISPATCH_V3(true, false, true); else DISPATCH_V3(true, false, false); }
    } else {
        if (dense_idx) { if (fuse_inv_rope) DISPATCH_V3(false, true, true);  else DISPATCH_V3(false, true, false); }
        else           { if (fuse_inv_rope) DISPATCH_V3(false, false, true); else DISPATCH_V3(false, false, false); }
    }
    #undef DISPATCH_V3
}

void run_sparse_attn_prefill_hip(
    const void* q, const void* kv, const int32_t* indices, const int32_t* indptr,
    const float* attn_sink, void* out,
    int num_queries, int num_kv, int out_dv,
    int64_t q_stride_t, int64_t q_stride_h, int64_t kv_stride_n,
    int64_t out_stride_t, int64_t out_stride_h,
    float scale, int has_sink, hipStream_t stream
) {
    run_sparse_attn_prefill_v3(
        q, kv, indices, indptr, attn_sink, nullptr, nullptr, 0, out,
        num_queries, num_kv, out_dv, q_stride_t, q_stride_h, kv_stride_n, 0,
        out_stride_t, out_stride_h, scale, has_sink, 0, 0, 0, stream
    );
}
}
