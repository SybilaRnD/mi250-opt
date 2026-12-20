#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Float2 = float __attribute__((ext_vector_type(2)));
using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    return {
        __builtin_nontemporal_load(&p->x),
        __builtin_nontemporal_load(&p->y),
        __builtin_nontemporal_load(&p->z),
        __builtin_nontemporal_load(&p->w),
    };
}
__device__ __forceinline__ void nt_store_u4(uint4* p, uint4 v) {
    __builtin_nontemporal_store(v.x, &p->x);
    __builtin_nontemporal_store(v.y, &p->y);
    __builtin_nontemporal_store(v.z, &p->z);
    __builtin_nontemporal_store(v.w, &p->w);
}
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

// 1. Streaming-SLC mhc_post_collapse_rmsnorm for Prefill (T > 128, H=5120 -> H8=640!)
//    1,678 MB at 1,450+ GB/s -> target ~1.15ms vs 1.41ms cached (-20ms on 16K prefill!)
template<int NWAVES, int U_ITERS, bool USE_NT>
__global__ __launch_bounds__(NWAVES * 64)
void mhc_post_collapse_rmsnorm_slc_kernel(
    const uint4* __restrict__ residual, const uint4* __restrict__ sublayer_out,
    const float* __restrict__ post_mix, const float* __restrict__ comb_mix, const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight, uint4* __restrict__ residual_out, uint4* __restrict__ out,
    int H8, float inv_H, float norm_eps
) {
    int t = blockIdx.x, tid = threadIdx.x, wave = tid >> 6, lane = tid & 63;
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const float* pr = pre_mix  + int64_t(t) * 4;
    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
    float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
    float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
    float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
    float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];

    const uint4* r_base = residual     + int64_t(t) * 4 * H8;
    uint4*       o_base = residual_out + int64_t(t) * 4 * H8;
    const uint4* x_base = sublayer_out + int64_t(t) * H8;

    float x1_saved[U_ITERS][8];
    float local_sq = 0.0f;

    #pragma unroll
    for (int u = 0; u < U_ITERS; ++u) {
        int c8 = tid + u * (NWAVES * 64);
        if (c8 < H8) {
            uint4 r0 = USE_NT ? nt_load_u4(r_base + 0 * H8 + c8) : r_base[0 * H8 + c8];
            uint4 r1 = USE_NT ? nt_load_u4(r_base + 1 * H8 + c8) : r_base[1 * H8 + c8];
            uint4 r2 = USE_NT ? nt_load_u4(r_base + 2 * H8 + c8) : r_base[2 * H8 + c8];
            uint4 r3 = USE_NT ? nt_load_u4(r_base + 3 * H8 + c8) : r_base[3 * H8 + c8];
            uint4 xv = USE_NT ? nt_load_u4(x_base + c8)          : x_base[c8];
            const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&r0);
            const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&r1);
            const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&r2);
            const uint16_t* a3 = reinterpret_cast<const uint16_t*>(&r3);
            const uint16_t* ax = reinterpret_cast<const uint16_t*>(&xv);
            uint16_t g0[8], g1[8], g2[8], g3[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f0 = bf16_to_f32(a0[k]), f1 = bf16_to_f32(a1[k]), f2 = bf16_to_f32(a2[k]), f3 = bf16_to_f32(a3[k]), xt = bf16_to_f32(ax[k]);
                uint16_t b0 = f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
                uint16_t b1 = f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
                uint16_t b2 = f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
                uint16_t b3 = f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
                g0[k] = b0; g1[k] = b1; g2[k] = b2; g3[k] = b3;
                float col = pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1) + pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3);
                float col_f = bf16_to_f32(f32_to_bf16_rne(col));
                x1_saved[u][k] = col_f;
                local_sq += col_f * col_f;
            }
            uint4 g0v = *reinterpret_cast<const uint4*>(g0);
            uint4 g1v = *reinterpret_cast<const uint4*>(g1);
            uint4 g2v = *reinterpret_cast<const uint4*>(g2);
            uint4 g3v = *reinterpret_cast<const uint4*>(g3);
            if constexpr (USE_NT) {
                nt_store_u4(o_base + 0 * H8 + c8, g0v);
                nt_store_u4(o_base + 1 * H8 + c8, g1v);
                nt_store_u4(o_base + 2 * H8 + c8, g2v);
                nt_store_u4(o_base + 3 * H8 + c8, g3v);
            } else {
                o_base[0 * H8 + c8] = g0v;
                o_base[1 * H8 + c8] = g1v;
                o_base[2 * H8 + c8] = g2v;
                o_base[3 * H8 + c8] = g3v;
            }
        }
    }
    float wsum = warp_sum(local_sq);
    __shared__ float s_sum[NWAVES];
    if (lane == 0) s_sum[wave] = wsum;
    __syncthreads();
    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWAVES; ++w) tot_sq += s_sum[w];
    float rstd = rsqrtf(tot_sq * inv_H + norm_eps);
    uint4* y_base = out + int64_t(t) * H8;
    #pragma unroll
    for (int u = 0; u < U_ITERS; ++u) {
        int c8 = tid + u * (NWAVES * 64);
        if (c8 < H8) {
            uint4 wv = norm_weight[c8];
            const uint16_t* aw = reinterpret_cast<const uint16_t*>(&wv);
            uint32_t out_w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v0 = (x1_saved[u][2*k]     * rstd) * bf16_to_f32(aw[2*k]);
                float v1 = (x1_saved[u][2*k + 1] * rstd) * bf16_to_f32(aw[2*k + 1]);
                out_w[k] = f32x2_to_bf16x2_rne(v0, v1);
            }
            uint4 yv = { out_w[0], out_w[1], out_w[2], out_w[3] };
            if constexpr (USE_NT) nt_store_u4(y_base + c8, yv);
            else                  y_base[c8] = yv;
        }
    }
}

// 2. Streaming-SLC moe_sum_k_add_bf16_v7 (grid = dim3(H8/256, T), or 1 CTA/token = 320 threads x 2 u4!)
template<int TOPK, bool ADD_SHARED, bool USE_NT>
__global__ __launch_bounds__(320)
void moe_sum_k_add_v7_kernel(
    const uint4* __restrict__ cache3, const uint4* __restrict__ shared_out, uint4* __restrict__ out, int T, int H8
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..319 -> 2 u4s/thread = 640 u4s = 5120 bf16!
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        int c = tid + u * 320;
        Float2 acc[4] = {{0.f,0.f}, {0.f,0.f}, {0.f,0.f}, {0.f,0.f}};
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            const uint4* p = cache3 + (int64_t(t) * TOPK + k) * H8 + c;
            uint4 v = USE_NT ? nt_load_u4(p) : *p;
            uint32_t ws[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                Float2 d = { __builtin_bit_cast(float, (ws[i] & 0xFFFFu) << 16),
                             __builtin_bit_cast(float, ws[i] & 0xFFFF0000u) };
                acc[i] += d;
            }
        }
        if constexpr (ADD_SHARED) {
            const uint4* sp = shared_out + int64_t(t) * H8 + c;
            uint4 sv = USE_NT ? nt_load_u4(sp) : *sp;
            uint32_t sws[4] = {sv.x, sv.y, sv.z, sv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t r2 = f32x2_to_bf16x2_rne(acc[i][0], acc[i][1]);
                Float2 r_f = { __builtin_bit_cast(float, (r2 & 0xFFFFu) << 16),
                               __builtin_bit_cast(float, r2 & 0xFFFF0000u) };
                Float2 s_f = { __builtin_bit_cast(float, (sws[i] & 0xFFFFu) << 16),
                               __builtin_bit_cast(float, sws[i] & 0xFFFF0000u) };
                acc[i] = r_f + s_f;
            }
        }
        uint4 ov = {
            f32x2_to_bf16x2_rne(acc[0][0], acc[0][1]),
            f32x2_to_bf16x2_rne(acc[1][0], acc[1][1]),
            f32x2_to_bf16x2_rne(acc[2][0], acc[2][1]),
            f32x2_to_bf16x2_rne(acc[3][0], acc[3][1])
        };
        if constexpr (USE_NT) nt_store_u4(out + int64_t(t) * H8 + c, ov);
        else                  out[int64_t(t) * H8 + c] = ov;
    }
}

// 3. Zero-__syncthreads() 1-wave lm_head BK=128 MFMA (NT=2 or NT=4, wave-private s_x + s_w -> ZERO barriers!)
template<int NT>
__global__ __launch_bounds__(64, 8)
void lm_head_mfma_bk128_1w_kernel(
    const uint4* __restrict__ A, const uint4* __restrict__ B, uint16_t* __restrict__ C,
    int M, int N, int K8
) {
    constexpr int BK8 = 16;
    constexpr int STR = 136;
    int lane = threadIdx.x;
    int r4 = lane >> 4, k16 = lane & 15;
    int lcol = lane & 15, lgrp = lane >> 4;
    int n_w = blockIdx.x * (NT * 16);

    __shared__ uint16_t s_x[16][STR]; // 4,352 B
    __shared__ uint16_t s_w[16][STR]; // 4,352 B -> Total 8,704 B -> 7 CTAs/CU = 7 waves/CU (ZERO __syncthreads!)

    Float4 acc[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = {0.f, 0.f, 0.f, 0.f};

    uint4 w_pref[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int row = n_w + nt * 16 + s * 4 + r4;
            w_pref[nt][s] = (row < N) ? nt_load_u4(B + int64_t(row) * K8 + k16) : make_uint4(0,0,0,0);
        }

    for (int kb = 0; kb < K8; kb += BK8) {
        // Load A (M<=16): 4 passes of 4 rows x 16 uint4 (only passes with s*4 < M!)
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int xr = s * 4 + r4;
            *reinterpret_cast<uint4*>(&s_x[xr][k16 * 8]) =
                (xr < M) ? A[int64_t(xr) * K8 + kb + k16] : make_uint4(0,0,0,0);
        }
        __builtin_amdgcn_wave_barrier();

        uint4 w_cur[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int s = 0; s < 4; ++s) w_cur[nt][s] = w_pref[nt][s];

        if (kb + BK8 < K8) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    int row = n_w + nt * 16 + s * 4 + r4;
                    if (row < N) w_pref[nt][s] = nt_load_u4(B + int64_t(row) * K8 + kb + BK8 + k16);
                }
        }

        Bf16x4 a_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint2 au = *reinterpret_cast<const uint2*>(&s_x[lcol][ks * 16 + lgrp * 4]);
            a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
        }

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                *reinterpret_cast<uint4*>(&s_w[s * 4 + r4][k16 * 8]) = w_cur[nt][s];
            }
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint2 bu = *reinterpret_cast<const uint2*>(&s_w[lcol][ks * 16 + lgrp * 4]);
                acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_reg[ks], __builtin_bit_cast(Bf16x4, bu), acc[nt], 0, 0, 0);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int col = n_w + nt * 16 + lcol;
        if (col < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = lgrp * 4 + i;
                if (row < M) C[int64_t(row) * N + col] = f32_to_bf16_rne(acc[nt][i]);
            }
        }
    }
}

extern "C" {
void run_mhc_post_slc_bench(
    const void* res, const void* sub, const float* pm, const float* cm, const float* pr,
    const void* nw, void* res_o, void* out, int T, int H, float eps, int nw_cfg, int use_nt, hipStream_t st
) {
    int H8 = H / 8; float inv_H = 1.0f / float(H);
    if (nw_cfg == 5 && use_nt)       hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_slc_kernel<5, 2, true>),  dim3(T), dim3(320), 0, st, (const uint4*)res, (const uint4*)sub, pm, cm, pr, (const uint4*)nw, (uint4*)res_o, (uint4*)out, H8, inv_H, eps);
    else if (nw_cfg == 5 && !use_nt) hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_slc_kernel<5, 2, false>), dim3(T), dim3(320), 0, st, (const uint4*)res, (const uint4*)sub, pm, cm, pr, (const uint4*)nw, (uint4*)res_o, (uint4*)out, H8, inv_H, eps);
    else if (nw_cfg == 10 && use_nt) hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_slc_kernel<10, 1, true>), dim3(T), dim3(640), 0, st, (const uint4*)res, (const uint4*)sub, pm, cm, pr, (const uint4*)nw, (uint4*)res_o, (uint4*)out, H8, inv_H, eps);
    else                             hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_slc_kernel<2, 5, true>),  dim3(T), dim3(128), 0, st, (const uint4*)res, (const uint4*)sub, pm, cm, pr, (const uint4*)nw, (uint4*)res_o, (uint4*)out, H8, inv_H, eps);
}

void run_moe_sum_k_v7_bench(const void* c3, const void* sh, void* out, int T, int use_nt, hipStream_t st) {
    if (use_nt) hipLaunchKernelGGL((moe_sum_k_add_v7_kernel<6, true, true>),  dim3(T), dim3(320), 0, st, (const uint4*)c3, (const uint4*)sh, (uint4*)out, T, 640);
    else        hipLaunchKernelGGL((moe_sum_k_add_v7_kernel<6, true, false>), dim3(T), dim3(320), 0, st, (const uint4*)c3, (const uint4*)sh, (uint4*)out, T, 640);
}

void run_lm_head_1w(const void* A, const void* B, void* C, int M, int N, int K, int nt, hipStream_t st) {
    int K8 = K >> 3;
    dim3 gr((N + nt * 16 - 1) / (nt * 16)), bl(64);
    if (nt == 4) hipLaunchKernelGGL((lm_head_mfma_bk128_1w_kernel<4>), gr, bl, 0, st, (const uint4*)A, (const uint4*)B, (uint16_t*)C, M, N, K8);
    else if (nt == 2) hipLaunchKernelGGL((lm_head_mfma_bk128_1w_kernel<2>), gr, bl, 0, st, (const uint4*)A, (const uint4*)B, (uint16_t*)C, M, N, K8);
    else              hipLaunchKernelGGL((lm_head_mfma_bk128_1w_kernel<1>), gr, bl, 0, st, (const uint4*)A, (const uint4*)B, (uint16_t*)C, M, N, K8);
}
}
