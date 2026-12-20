#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));

// =========================================================================
// WAVE 10B MEDIUM-M (17 <= M <= 128) SPLIT-K MFMA BF16 GEMM (gfx90a / CDNA2)
//   - Works directly on standard row-major A[M, K] bf16 & B[N, K] bf16 (ZERO extra VRAM!)
//   - Double-buffered BK=64 LDS (stride 68 bf16 -> ZERO bank conflicts!)
//   - Hardware v_mfma_f32_16x16x16bf16_1k (191 TFLOPS) + Split-K (1,2,4,8)
//   - Targets:
//       * router (384x5120 -> FP32 partial -> fused topk_softplus_sqrt!)
//       * draft_router (128x5120 -> FP32 partial -> fused topk_softplus_sqrt!)
//       * wo_a (1024x4096 -> BF16 via SPLIT_K=1 or FP32 partial + reduce_splitk_bf16!)
//       * compressor (1024x5120 / 512x5120 -> FP32)
//       * lm_head (16160x5120 -> BF16)
// =========================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    return {
        __builtin_nontemporal_load(&p->x),
        __builtin_nontemporal_load(&p->y),
        __builtin_nontemporal_load(&p->z),
        __builtin_nontemporal_load(&p->w),
    };
}

// Each CTA computes BM x BN tile over K-slice [k_lo, k_hi), BK = 64.
// Wave grid inside CTA: WAVES_M x WAVES_N (total threads = WAVES_M * WAVES_N * 64).
// Each wave computes WT_M x WT_N tiles of 16x16 (BM = WAVES_M * WT_M * 16, BN = WAVES_N * WT_N * 16).
template<int WAVES_M, int WAVES_N, int WT_M, int WT_N, bool OUT_F32, bool USE_NT_B>
__global__ __launch_bounds__(WAVES_M * WAVES_N * 64, 2)
void bf16_medm_v10_kernel(
    const uint4* __restrict__ A_u4,    // [M, K/8] bf16
    const uint4* __restrict__ B_u4,    // [N, K/8] bf16
    void*        __restrict__ out_ptr, // [M, N] bf16/fp32 or [SPLIT_K, M, N] fp32
    int M, int N, int K, int split_k
) {
    constexpr int BM = WAVES_M * WT_M * 16;
    constexpr int BN = WAVES_N * WT_N * 16;
    constexpr int BK = 64;
    constexpr int STR = 68; // 68 bf16 = 34 dwords -> 0 bank conflicts on uint2!
    constexpr int NT = WAVES_M * WAVES_N * 64;

    int n_base = blockIdx.x * BN;
    int m_base = blockIdx.y * BM;
    int sp     = blockIdx.z;

    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    int lcol = lane & 15;
    int lgrp = lane >> 4;

    int wm = wave / WAVES_N;
    int wn = wave % WAVES_N;

    int K8 = K >> 3;
    int k_blocks = K >> 6; // K / 64
    int kb_lo = (sp * k_blocks) / split_k;
    int kb_hi = ((sp + 1) * k_blocks) / split_k;
    if (kb_lo >= kb_hi) return;

    __shared__ uint16_t s_a[2][BM][STR];
    __shared__ uint16_t s_b[2][BN][STR];

    constexpr int A_U4 = BM * 8; // BM rows x (64/8=8) uint4s
    constexpr int B_U4 = BN * 8;
    constexpr int A_IT = (A_U4 + NT - 1) / NT;
    constexpr int B_IT = (B_U4 + NT - 1) / NT;

    Float4 acc[WT_M][WT_N];
    #pragma unroll
    for (int mt = 0; mt < WT_M; ++mt)
        #pragma unroll
        for (int nt = 0; nt < WT_N; ++nt)
            acc[mt][nt] = {0.f, 0.f, 0.f, 0.f};

    // Prologue: load kb_lo into s_a[0], s_b[0]
    #pragma unroll
    for (int it = 0; it < A_IT; ++it) {
        int idx = tid + it * NT;
        if (idx < A_U4) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int gr = m_base + r;
            uint4 v = (gr < M) ? A_u4[int64_t(gr) * K8 + kb_lo * 8 + c8] : make_uint4(0,0,0,0);
            uint2* dst = reinterpret_cast<uint2*>(&s_a[0][r][c8 * 8]);
            dst[0] = {v.x, v.y};
            dst[1] = {v.z, v.w};
        }
    }
    #pragma unroll
    for (int it = 0; it < B_IT; ++it) {
        int idx = tid + it * NT;
        if (idx < B_U4) {
            int r = idx >> 3;
            int c8 = idx & 7;
            int gn = n_base + r;
            const uint4* bp = B_u4 + int64_t(gn) * K8 + kb_lo * 8 + c8;
            uint4 v = (gn < N) ? (USE_NT_B ? nt_load_u4(bp) : *bp) : make_uint4(0,0,0,0);
            uint2* dst = reinterpret_cast<uint2*>(&s_b[0][r][c8 * 8]);
            dst[0] = {v.x, v.y};
            dst[1] = {v.z, v.w};
        }
    }
    __syncthreads();

    int cur = 0;
    for (int kb = kb_lo; kb < kb_hi; ++kb) {
        int nxt = cur ^ 1;
        uint4 a_pref[A_IT];
        uint4 b_pref[B_IT];

        if (kb + 1 < kb_hi) {
            int k8_off = (kb + 1) * 8;
            #pragma unroll
            for (int it = 0; it < A_IT; ++it) {
                int idx = tid + it * NT;
                if (idx < A_U4) {
                    int r = idx >> 3;
                    int c8 = idx & 7;
                    int gr = m_base + r;
                    a_pref[it] = (gr < M) ? A_u4[int64_t(gr) * K8 + k8_off + c8] : make_uint4(0,0,0,0);
                }
            }
            #pragma unroll
            for (int it = 0; it < B_IT; ++it) {
                int idx = tid + it * NT;
                if (idx < B_U4) {
                    int r = idx >> 3;
                    int c8 = idx & 7;
                    int gn = n_base + r;
                    const uint4* bp = B_u4 + int64_t(gn) * K8 + k8_off + c8;
                    b_pref[it] = (gn < N) ? (USE_NT_B ? nt_load_u4(bp) : *bp) : make_uint4(0,0,0,0);
                }
            }
        }

        // 4 x K=16 MFMA steps per BK=64 block
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_off = ks * 16 + lgrp * 4;
            Bf16x4 a_reg[WT_M];
            Bf16x4 b_reg[WT_N];
            #pragma unroll
            for (int mt = 0; mt < WT_M; ++mt) {
                int ar = (wm * WT_M + mt) * 16 + lcol;
                a_reg[mt] = *reinterpret_cast<const Bf16x4*>(&s_a[cur][ar][k_off]);
            }
            #pragma unroll
            for (int nt = 0; nt < WT_N; ++nt) {
                int br = (wn * WT_N + nt) * 16 + lcol;
                b_reg[nt] = *reinterpret_cast<const Bf16x4*>(&s_b[cur][br][k_off]);
            }
            #pragma unroll
            for (int mt = 0; mt < WT_M; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < WT_N; ++nt) {
                    acc[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        a_reg[mt], b_reg[nt], acc[mt][nt], 0, 0, 0
                    );
                }
            }
        }

        if (kb + 1 < kb_hi) {
            #pragma unroll
            for (int it = 0; it < A_IT; ++it) {
                int idx = tid + it * NT;
                if (idx < A_U4) {
                    int r = idx >> 3;
                    int c8 = idx & 7;
                    uint2* dst = reinterpret_cast<uint2*>(&s_a[nxt][r][c8 * 8]);
                    dst[0] = {a_pref[it].x, a_pref[it].y};
                    dst[1] = {a_pref[it].z, a_pref[it].w};
                }
            }
            #pragma unroll
            for (int it = 0; it < B_IT; ++it) {
                int idx = tid + it * NT;
                if (idx < B_U4) {
                    int r = idx >> 3;
                    int c8 = idx & 7;
                    uint2* dst = reinterpret_cast<uint2*>(&s_b[nxt][r][c8 * 8]);
                    dst[0] = {b_pref[it].x, b_pref[it].y};
                    dst[1] = {b_pref[it].z, b_pref[it].w};
                }
            }
            __syncthreads();
            cur = nxt;
        }
    }

    // Epilogue: lane holds D[m_base + (wm*WT_M+mt)*16 + lgrp*4 + i, n_base + (wn*WT_N+nt)*16 + lcol]
    if constexpr (OUT_F32) {
        float* dst = reinterpret_cast<float*>(out_ptr) + int64_t(sp) * M * N;
        #pragma unroll
        for (int mt = 0; mt < WT_M; ++mt) {
            int r0 = m_base + (wm * WT_M + mt) * 16 + lgrp * 4;
            #pragma unroll
            for (int nt = 0; nt < WT_N; ++nt) {
                int gc = n_base + (wn * WT_N + nt) * 16 + lcol;
                if (gc < N) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int gr = r0 + i;
                        if (gr < M) dst[int64_t(gr) * N + gc] = acc[mt][nt][i];
                    }
                }
            }
        }
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(out_ptr);
        #pragma unroll
        for (int mt = 0; mt < WT_M; ++mt) {
            int r0 = m_base + (wm * WT_M + mt) * 16 + lgrp * 4;
            #pragma unroll
            for (int nt = 0; nt < WT_N; ++nt) {
                int gc = n_base + (wn * WT_N + nt) * 16 + lcol;
                if (gc < N) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int gr = r0 + i;
                        if (gr < M) dst[int64_t(gr) * N + gc] = f32_to_bf16_rne(acc[mt][nt][i]);
                    }
                }
            }
        }
    }
}

template<int SPLITS>
__global__ __launch_bounds__(256)
void reduce_splitk_fp32_v10_kernel(const float4* __restrict__ part, float4* __restrict__ out, int M, int N4) {
    int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    int row  = blockIdx.y;
    if (col4 >= N4 || row >= M) return;
    float4 acc = part[int64_t(row) * N4 + col4];
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        float4 v = part[(int64_t(s) * M + row) * N4 + col4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    out[int64_t(row) * N4 + col4] = acc;
}

extern "C" {
// cfg_id:
//   0: BM=16, BN=64  (1x4 waves, WT=1x1, 256 thr)
//   1: BM=32, BN=64  (2x2 waves, WT=1x2, 256 thr)
//   2: BM=64, BN=64  (2x2 waves, WT=2x2, 256 thr)
//   3: BM=32, BN=128 (1x4 waves, WT=2x2, 256 thr)
//   4: BM=64, BN=128 (2x4 waves, WT=2x2, 512 thr)
void run_bf16_medm_v10(
    const void* A, const void* B, void* out,
    int M, int N, int K, int cfg_id, int split_k, int out_f32, int use_nt_b,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (split_k < 1) split_k = 1;

    #define LAUNCH(WM, WN, WTM, WTN, OF, NT) do { \
        constexpr int BM = (WM) * (WTM) * 16; \
        constexpr int BN = (WN) * (WTN) * 16; \
        dim3 gr((N + BN - 1) / BN, (M + BM - 1) / BM, split_k); \
        hipLaunchKernelGGL((bf16_medm_v10_kernel<WM, WN, WTM, WTN, OF, NT>), gr, dim3((WM)*(WN)*64), 0, stream, \
            (const uint4*)A, (const uint4*)B, out, M, N, K, split_k); \
    } while (0)

    #define DISP(WM, WN, WTM, WTN) do { \
        if (out_f32) { \
            if (use_nt_b) LAUNCH(WM, WN, WTM, WTN, true, true); \
            else          LAUNCH(WM, WN, WTM, WTN, true, false); \
        } else { \
            if (use_nt_b) LAUNCH(WM, WN, WTM, WTN, false, true); \
            else          LAUNCH(WM, WN, WTM, WTN, false, false); \
        } \
    } while (0)

    if (cfg_id == 0)      DISP(1, 4, 1, 1);
    else if (cfg_id == 1) DISP(2, 2, 1, 2);
    else if (cfg_id == 2) DISP(2, 2, 2, 2);
    else if (cfg_id == 3) DISP(1, 4, 2, 2);
    else                  DISP(2, 4, 2, 2);

    #undef DISP
    #undef LAUNCH
}

void run_reduce_splitk_fp32_v10(
    const void* partial, void* out, int M, int N, int splits, hipStream_t stream
) {
    int N4 = N >> 2;
    dim3 gr((N4 + 255) / 256, M);
    if (splits == 2)      hipLaunchKernelGGL((reduce_splitk_fp32_v10_kernel<2>),  gr, dim3(256), 0, stream, (const float4*)partial, (float4*)out, M, N4);
    else if (splits == 4) hipLaunchKernelGGL((reduce_splitk_fp32_v10_kernel<4>),  gr, dim3(256), 0, stream, (const float4*)partial, (float4*)out, M, N4);
    else if (splits == 5) hipLaunchKernelGGL((reduce_splitk_fp32_v10_kernel<5>),  gr, dim3(256), 0, stream, (const float4*)partial, (float4*)out, M, N4);
    else if (splits == 8) hipLaunchKernelGGL((reduce_splitk_fp32_v10_kernel<8>),  gr, dim3(256), 0, stream, (const float4*)partial, (float4*)out, M, N4);
    else if (splits == 10) hipLaunchKernelGGL((reduce_splitk_fp32_v10_kernel<10>), gr, dim3(256), 0, stream, (const float4*)partial, (float4*)out, M, N4);
}
}
