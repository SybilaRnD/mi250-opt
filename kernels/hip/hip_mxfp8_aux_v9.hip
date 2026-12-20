#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 9 MXFP8 AUX + MEDIUM-M (17 <= M <= 128) MFMA KERNELS (gfx90a / CDNA2):
//   - Reuses EXISTING prepack_mxfp8_nt2 layout ([N/32, K/32, 64] uint4 +
//     [N/32, K/32, 16] uint16) -> ZERO extra VRAM!
//   - 1-byte FP8 weights (2x less HBM bandwidth than BF16 rocBLAS!)
//   - Direct VGPR weight loads (ZERO LDS for B, 100% coalesced 1024B/wave!)
//   - Hardware v_mfma_f32_16x16x16bf16_1k + v_pk_mul_f32 denorm-exact FP8 decode
//   - Supports direct BF16 output (SPLIT_K=1) OR FP32 partial (SPLIT_K=2,4,8)
//     feeding fused Q/KV RMSNorm (wq_a_wkv) and fused SwiGLU (shared_gu)!
//   - Vectorized float4 reduce_splitk_swiglu_v5 (also speeds up C1!)
// =========================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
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
__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    return {
        __builtin_nontemporal_load(&p->x),
        __builtin_nontemporal_load(&p->y),
        __builtin_nontemporal_load(&p->z),
        __builtin_nontemporal_load(&p->w),
    };
}
__device__ __forceinline__ float e8m0_to_f32(uint32_t sb) {
    uint32_t bits = (sb == 0u) ? 0x00400000u : ((sb == 255u) ? 0x7FC00000u : (sb << 23));
    return __builtin_bit_cast(float, bits);
}
__device__ __forceinline__ Float4 fma_f32x4_pk(Float4 acc, Float4 blk, float sc) {
    Float2 a0 = {acc[0], acc[1]};
    Float2 a1 = {acc[2], acc[3]};
    Float2 b0 = {blk[0], blk[1]};
    Float2 b1 = {blk[2], blk[3]};
    Float2 s2 = {sc, sc};
    a0 += b0 * s2;
    a1 += b1 * s2;
    return {a0[0], a0[1], a1[0], a1[1]};
}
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

// =========================================================================
// 1. Prepack [N, K] u8 + [N, K/32] u8 -> NT=2 128-bit coalesced layout
// =========================================================================
__global__ __launch_bounds__(64)
void prepack_mxfp8_nt2_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint4*         __restrict__ w_out,
    uint16_t*      __restrict__ s_out,
    int N, int K
) {
    int kb   = blockIdx.x;
    int ng32 = blockIdx.y;
    int lane = threadIdx.x;
    int lcol = lane & 15;
    int lgrp = lane >> 4;
    int kb_total = K >> 5;

    int n0 = ng32 * 32 + lcol;
    int n1 = n0 + 16;
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_in + int64_t(n0) * K + kb * 32);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_in + int64_t(n1) * K + kb * 32);

    uint4 packed;
    packed.x = p0[lgrp];
    packed.y = p0[4 + lgrp];
    packed.z = p1[lgrp];
    packed.w = p1[4 + lgrp];

    int64_t blk = int64_t(ng32) * kb_total + kb;
    w_out[blk * 64 + lane] = packed;
    if (lgrp == 0) {
        uint8_t s0 = s_in[int64_t(n0) * kb_total + kb];
        uint8_t s1 = s_in[int64_t(n1) * kb_total + kb];
        s_out[blk * 16 + lcol] = uint16_t(s0) | (uint16_t(s1) << 8);
    }
}

// =========================================================================
// 2. Wave 9 Medium-M MXFP8 NT=2 MFMA GEMM (17 <= M <= 128, ZERO extra VRAM!)
//    Grid: (N / (32 * BN_WAVES), (M + BM - 1) / BM, SPLIT_K)
//    Block: (BN_WAVES * 64)
//    Each wave handles 1 ng32 (32 N-cols = 2x 16x16 tiles) x BM_TILES M-tiles.
//    s_a[BM][36] bf16 (stride 36 = 18 dwords -> ZERO LDS bank conflicts on ds_read_b64!).
//    If OUT_F32 == false: direct BF16 RNE store to out_ptr [M, N] (SPLIT_K==1).
//    If OUT_F32 == true:  FP32 partial store to out_ptr [SPLIT_K, M, N].
// =========================================================================
template<int BM_TILES, int BN_WAVES, bool OUT_F32, bool USE_NT_W>
__global__ __launch_bounds__(BN_WAVES * 64, 4)
void mxfp8_medm_nt2_v9_kernel(
    const uint4*    __restrict__ x_u4,    // [M, K/8] bf16
    const uint4*    __restrict__ w_p,     // [N/32, K/32, 64] uint4
    const uint16_t* __restrict__ s_p,     // [N/32, K/32, 16] uint16
    void*           __restrict__ out_ptr, // [M, N] bf16 or [SPLIT_K, M, N] fp32
    int M, int N, int K, int split_k
) {
    constexpr int BM = BM_TILES * 16;
    constexpr int NT = BN_WAVES * 64;
    constexpr int A_STR = 36; // 36 bf16 = 72 B = 18 dwords -> 0 bank conflicts on uint2 loads!

    int ng_base = blockIdx.x * BN_WAVES;
    int m_base  = blockIdx.y * BM;
    int sp      = blockIdx.z;

    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int lcol = lane & 15;
    int lgrp = lane >> 4;

    int ng32 = ng_base + wave;
    int kb_total = K >> 5;
    int K8 = K >> 3;
    int kb_lo = (sp * kb_total) / split_k;
    int kb_hi = ((sp + 1) * kb_total) / split_k;

    // Double-buffered LDS for A tile: 2 * BM * 36 * 2 bytes (4.6 KB for BM=32, 9.2 KB for BM=64)
    __shared__ uint16_t s_a[2][BM][A_STR];

    // Weight pointers for this wave's ng32
    int64_t w_base = int64_t(ng32) * kb_total;
    const uint4*    w_wave = w_p + (w_base + kb_lo) * 64 + lane;
    const uint16_t* s_wave = s_p + (w_base + kb_lo) * 16 + lcol;

    // Cooperative A loader: BM rows x 4 uint4s/row = BM*4 uint4s total.
    // NT = BN_WAVES * 64 threads; number of uint4s per thread = (BM * 4) / NT.
    constexpr int A_U4_TOT = BM * 4;
    static_assert(A_U4_TOT % NT == 0 || NT % A_U4_TOT == 0, "A load divisibility");
    constexpr int A_ITERS = (A_U4_TOT >= NT) ? (A_U4_TOT / NT) : 1;

    Float4 acc0[BM_TILES];
    Float4 acc1[BM_TILES];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc0[mt] = {0.f, 0.f, 0.f, 0.f};
        acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }

    if (kb_lo >= kb_hi) return;

    // Prologue: load first K=32 block of A into s_a[0] and first W/S into registers
    #pragma unroll
    for (int it = 0; it < A_ITERS; ++it) {
        int idx = tid + it * NT;
        if (A_U4_TOT >= NT || idx < A_U4_TOT) {
            int r = idx >> 2;
            int c4 = idx & 3;
            int gr = m_base + r;
            uint4 xv = (gr < M) ? x_u4[int64_t(gr) * K8 + kb_lo * 4 + c4] : make_uint4(0, 0, 0, 0);
            uint2* dst = reinterpret_cast<uint2*>(&s_a[0][r][c4 * 8]);
            dst[0] = {xv.x, xv.y};
            dst[1] = {xv.z, xv.w};
        }
    }
    uint4    w_cur = USE_NT_W ? nt_load_u4(w_wave) : *w_wave;
    uint16_t s_cur = *s_wave;
    __syncthreads();

    int cur_buf = 0;
    for (int kb = kb_lo; kb < kb_hi; ++kb) {
        int nxt_buf = cur_buf ^ 1;
        uint4 a_pref[A_ITERS];
        uint4 w_nxt;
        uint16_t s_nxt;

        // Issue async HBM loads for kb + 1 BEFORE heavy MFMA work!
        if (kb + 1 < kb_hi) {
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = tid + it * NT;
                if (A_U4_TOT >= NT || idx < A_U4_TOT) {
                    int r = idx >> 2;
                    int c4 = idx & 3;
                    int gr = m_base + r;
                    a_pref[it] = (gr < M) ? x_u4[int64_t(gr) * K8 + (kb + 1) * 4 + c4] : make_uint4(0, 0, 0, 0);
                }
            }
            const uint4* w_np = w_wave + int64_t(kb + 1 - kb_lo) * 64;
            w_nxt = USE_NT_W ? nt_load_u4(w_np) : *w_np;
            s_nxt = *(s_wave + int64_t(kb + 1 - kb_lo) * 16);
        }

        // Decode 16 FP8 weights -> 4x Bf16x4 + 2x E8M0 scales
        Bf16x4 b0_lo = decode4_fp8_pkmul(w_cur.x);
        Bf16x4 b0_hi = decode4_fp8_pkmul(w_cur.y);
        Bf16x4 b1_lo = decode4_fp8_pkmul(w_cur.z);
        Bf16x4 b1_hi = decode4_fp8_pkmul(w_cur.w);
        float sc0 = e8m0_to_f32(uint32_t(s_cur) & 0xFFu);
        float sc1 = e8m0_to_f32(uint32_t(s_cur) >> 8);

        // Load A from LDS and execute BM_TILES x 2 x 2 MFMAs (interleaved for zero hazard!)
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int r = mt * 16 + lcol;
            Bf16x4 a_lo = *reinterpret_cast<const Bf16x4*>(&s_a[cur_buf][r][lgrp * 4]);
            Bf16x4 a_hi = *reinterpret_cast<const Bf16x4*>(&s_a[cur_buf][r][16 + lgrp * 4]);
            Float4 blk0 = {0.f, 0.f, 0.f, 0.f};
            Float4 blk1 = {0.f, 0.f, 0.f, 0.f};
            blk0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_lo, b0_lo, blk0, 0, 0, 0);
            blk1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_lo, b1_lo, blk1, 0, 0, 0);
            blk0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_hi, b0_hi, blk0, 0, 0, 0);
            blk1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_hi, b1_hi, blk1, 0, 0, 0);
            acc0[mt] = fma_f32x4_pk(acc0[mt], blk0, sc0);
            acc1[mt] = fma_f32x4_pk(acc1[mt], blk1, sc1);
        }

        if (kb + 1 < kb_hi) {
            #pragma unroll
            for (int it = 0; it < A_ITERS; ++it) {
                int idx = tid + it * NT;
                if (A_U4_TOT >= NT || idx < A_U4_TOT) {
                    int r = idx >> 2;
                    int c4 = idx & 3;
                    uint2* dst = reinterpret_cast<uint2*>(&s_a[nxt_buf][r][c4 * 8]);
                    dst[0] = {a_pref[it].x, a_pref[it].y};
                    dst[1] = {a_pref[it].z, a_pref[it].w};
                }
            }
            w_cur = w_nxt;
            s_cur = s_nxt;
            __syncthreads();
            cur_buf = nxt_buf;
        }
    }

    // Epilogue: lane owns D[m_base + mt*16 + lgrp*4 + i, ng32*32 + lcol (+16)]
    int col0 = ng32 * 32 + lcol;
    int col1 = col0 + 16;
    if constexpr (OUT_F32) {
        float* dst = reinterpret_cast<float*>(out_ptr) + int64_t(sp) * M * N;
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int r0 = m_base + mt * 16 + lgrp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = r0 + i;
                if (gr < M) {
                    dst[int64_t(gr) * N + col0] = acc0[mt][i];
                    dst[int64_t(gr) * N + col1] = acc1[mt][i];
                }
            }
        }
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr);
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int r0 = m_base + mt * 16 + lgrp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = r0 + i;
                if (gr < M) {
                    dst[int64_t(gr) * N + col0] = f32_to_bf16_rne(acc0[mt][i]);
                    dst[int64_t(gr) * N + col1] = f32_to_bf16_rne(acc1[mt][i]);
                }
            }
        }
    }
}

// =========================================================================
// 3. Vectorized Split-K BF16 Reduce
// =========================================================================
template<int SPLITS>
__global__ __launch_bounds__(256)
void reduce_splitk_bf16_v5_kernel(const float4* __restrict__ part, uint2* __restrict__ out, int M, int N4) {
    int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    int row  = blockIdx.y;
    if (col4 >= N4 || row >= M) return;
    float4 acc = part[int64_t(row) * N4 + col4];
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        float4 v = part[(int64_t(s) * M + row) * N4 + col4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    out[int64_t(row) * N4 + col4] = {
        f32x2_to_bf16x2_rne(acc.x, acc.y),
        f32x2_to_bf16x2_rne(acc.z, acc.w)
    };
}

// =========================================================================
// 4. Vectorized float4 Fused Split-K Reduce + SwiGLU (half_N % 4 == 0, e.g. 288 -> 72 float4s!)
//    1 CTA of 128 threads per row (vs 2 CTAs of 256 scalar in v5 -> 4x wider loads!)
// =========================================================================
template<int SPLITS>
__global__ __launch_bounds__(128)
void reduce_splitk_swiglu_v5_kernel(const float4* __restrict__ part, uint2* __restrict__ out, int M, int half_N4) {
    int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    int row  = blockIdx.y;
    if (col4 >= half_N4 || row >= M) return;
    int N4 = half_N4 * 2;
    float4 g = part[int64_t(row) * N4 + col4];
    float4 u = part[int64_t(row) * N4 + half_N4 + col4];
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        int64_t base = (int64_t(s) * M + row) * N4;
        float4 gs = part[base + col4];
        float4 us = part[base + half_N4 + col4];
        g.x += gs.x; g.y += gs.y; g.z += gs.z; g.w += gs.w;
        u.x += us.x; u.y += us.y; u.z += us.z; u.w += us.w;
    }
    constexpr float NEG_LOG2E = -1.4426950408889634f;
    float r0 = g.x * __builtin_amdgcn_rcpf(1.0f + exp2f(NEG_LOG2E * g.x)) * u.x;
    float r1 = g.y * __builtin_amdgcn_rcpf(1.0f + exp2f(NEG_LOG2E * g.y)) * u.y;
    float r2 = g.z * __builtin_amdgcn_rcpf(1.0f + exp2f(NEG_LOG2E * g.z)) * u.z;
    float r3 = g.w * __builtin_amdgcn_rcpf(1.0f + exp2f(NEG_LOG2E * g.w)) * u.w;
    out[int64_t(row) * half_N4 + col4] = {
        f32x2_to_bf16x2_rne(r0, r1),
        f32x2_to_bf16x2_rne(r2, r3)
    };
}

// =========================================================================
// 5. FUSED Split-K Reduce + Split[Q=1280 | KV=512] + Q/KV RMSNorm (SPLITS=2,4,5,8,10!)
// =========================================================================
template<int SPLITS>
__global__ __launch_bounds__(256)
void reduce_splitk_wq_a_qkv_rmsnorm_v5_kernel(
    const float*    __restrict__ partial,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ kv_weight,
    uint16_t*       __restrict__ q_out,
    uint16_t*       __restrict__ kv_out,
    int M, float q_eps, float kv_eps
) {
    constexpr int TOTAL_N = 1792;
    constexpr int Q_DIM   = 1280;
    constexpr int KV_DIM  = 512;
    int row  = blockIdx.x;
    int kind = blockIdx.y;
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;

    __shared__ float s_sum[4];

    if (kind == 0) {
        float vals[5];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            int c = u * 256 + tid;
            float acc = partial[int64_t(row) * TOTAL_N + c];
            #pragma unroll
            for (int s = 1; s < SPLITS; ++s) {
                acc += partial[(int64_t(s) * M + row) * TOTAL_N + c];
            }
            float v_bf = bf16_to_f32(f32_to_bf16_rne(acc));
            vals[u] = v_bf;
            sq += v_bf * v_bf;
        }
        float ws = warp_sum(sq);
        if (lane == 0) s_sum[wave] = ws;
        __syncthreads();
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float rstd = rsqrtf(tot * (1.0f / float(Q_DIM)) + q_eps);
        uint16_t* dst = q_out + int64_t(row) * Q_DIM;
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            int c = u * 256 + tid;
            dst[c] = f32_to_bf16_rne((vals[u] * rstd) * bf16_to_f32(q_weight[c]));
        }
    } else {
        float v0, v1;
        {
            int c0 = tid;
            int c1 = 256 + tid;
            float a0 = partial[int64_t(row) * TOTAL_N + Q_DIM + c0];
            float a1 = partial[int64_t(row) * TOTAL_N + Q_DIM + c1];
            #pragma unroll
            for (int s = 1; s < SPLITS; ++s) {
                int64_t base = (int64_t(s) * M + row) * TOTAL_N + Q_DIM;
                a0 += partial[base + c0];
                a1 += partial[base + c1];
            }
            v0 = bf16_to_f32(f32_to_bf16_rne(a0));
            v1 = bf16_to_f32(f32_to_bf16_rne(a1));
        }
        float sq = v0 * v0 + v1 * v1;
        float ws = warp_sum(sq);
        if (lane == 0) s_sum[wave] = ws;
        __syncthreads();
        float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        float rstd = rsqrtf(tot * (1.0f / float(KV_DIM)) + kv_eps);
        uint16_t* dst = kv_out + int64_t(row) * KV_DIM;
        dst[tid]       = f32_to_bf16_rne((v0 * rstd) * bf16_to_f32(kv_weight[tid]));
        dst[256 + tid] = f32_to_bf16_rne((v1 * rstd) * bf16_to_f32(kv_weight[256 + tid]));
    }
}

extern "C" {
void prepack_mxfp8_nt2(const void* w_in, const void* s_in, void* w_out, void* s_out,
                       int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(prepack_mxfp8_nt2_kernel, dim3(K / 32, N / 32), dim3(64), 0, stream,
        (const uint8_t*)w_in, (const uint8_t*)s_in, (uint4*)w_out, (uint16_t*)s_out, N, K);
}

void run_mxfp8_medm_nt2_v9(
    const void* x, const void* w_p, const void* s_p, void* out_ptr,
    int M, int N, int K, int bm_tiles, int bn_waves, int split_k,
    int out_f32, int use_nt_w, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    int BM = bm_tiles * 16;
    int BN = bn_waves * 32;
    dim3 gr(N / BN, (M + BM - 1) / BM, split_k);
    dim3 bl(bn_waves * 64);
    #define LM9(BMT, BNW, OF, NTW) \
        hipLaunchKernelGGL((mxfp8_medm_nt2_v9_kernel<BMT, BNW, OF, NTW>), gr, bl, 0, stream, \
            (const uint4*)x, (const uint4*)w_p, (const uint16_t*)s_p, out_ptr, M, N, K, split_k)
    #define DISPATCH_OF_NT(BMT, BNW) \
        if (out_f32) { if (use_nt_w) LM9(BMT, BNW, true, true); else LM9(BMT, BNW, true, false); } \
        else         { if (use_nt_w) LM9(BMT, BNW, false, true); else LM9(BMT, BNW, false, false); }
    if (bm_tiles == 2 && bn_waves == 1)      { DISPATCH_OF_NT(2, 1); }
    else if (bm_tiles == 2 && bn_waves == 2) { DISPATCH_OF_NT(2, 2); }
    else if (bm_tiles == 2 && bn_waves == 4) { DISPATCH_OF_NT(2, 4); }
    else if (bm_tiles == 4 && bn_waves == 1) { DISPATCH_OF_NT(4, 1); }
    else if (bm_tiles == 4 && bn_waves == 2) { DISPATCH_OF_NT(4, 2); }
    else                                     { DISPATCH_OF_NT(4, 4); }
    #undef DISPATCH_OF_NT
    #undef LM9
}

void run_reduce_splitk_bf16_v5(const void* part, void* out, int M, int N, int splits, hipStream_t stream) {
    int N4 = N >> 2;
    dim3 gr((N4 + 255) / 256, M), bl(256);
    if (splits == 10)      hipLaunchKernelGGL((reduce_splitk_bf16_v5_kernel<10>), gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, N4);
    else if (splits == 8)  hipLaunchKernelGGL((reduce_splitk_bf16_v5_kernel<8>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, N4);
    else if (splits == 16) hipLaunchKernelGGL((reduce_splitk_bf16_v5_kernel<16>), gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, N4);
    else if (splits == 5)  hipLaunchKernelGGL((reduce_splitk_bf16_v5_kernel<5>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, N4);
    else if (splits == 4)  hipLaunchKernelGGL((reduce_splitk_bf16_v5_kernel<4>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, N4);
    else                   hipLaunchKernelGGL((reduce_splitk_bf16_v5_kernel<2>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, N4);
}

void run_reduce_splitk_swiglu_v5(const void* part, void* out, int M, int half_N, int splits, hipStream_t stream) {
    int half_N4 = half_N >> 2;
    dim3 gr((half_N4 + 127) / 128, M), bl(128);
    if (splits == 10)      hipLaunchKernelGGL((reduce_splitk_swiglu_v5_kernel<10>), gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, half_N4);
    else if (splits == 8)  hipLaunchKernelGGL((reduce_splitk_swiglu_v5_kernel<8>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, half_N4);
    else if (splits == 16) hipLaunchKernelGGL((reduce_splitk_swiglu_v5_kernel<16>), gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, half_N4);
    else if (splits == 5)  hipLaunchKernelGGL((reduce_splitk_swiglu_v5_kernel<5>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, half_N4);
    else if (splits == 4)  hipLaunchKernelGGL((reduce_splitk_swiglu_v5_kernel<4>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, half_N4);
    else                   hipLaunchKernelGGL((reduce_splitk_swiglu_v5_kernel<2>),  gr, bl, 0, stream, (const float4*)part, (uint2*)out, M, half_N4);
}

void run_reduce_splitk_wq_a_qkv_rmsnorm_v5(
    const void* partial, const void* q_weight, const void* kv_weight,
    void* q_out, void* kv_out, int M, int splits, float q_eps, float kv_eps, hipStream_t stream
) {
    dim3 gr(M, 2), bl(256);
    #define LRQ(SP) hipLaunchKernelGGL((reduce_splitk_wq_a_qkv_rmsnorm_v5_kernel<SP>), gr, bl, 0, stream, \
        (const float*)partial, (const uint16_t*)q_weight, (const uint16_t*)kv_weight, \
        (uint16_t*)q_out, (uint16_t*)kv_out, M, q_eps, kv_eps)
    if (splits == 10)     LRQ(10);
    else if (splits == 8) LRQ(8);
    else if (splits == 5) LRQ(5);
    else if (splits == 4) LRQ(4);
    else if (splits == 2) LRQ(2);
    else                  LRQ(1);
    #undef LRQ
}
}
