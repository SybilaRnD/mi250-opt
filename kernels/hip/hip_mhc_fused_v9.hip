#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 9 mHC Sinkhorn + Post-Collapse-RMSNorm (gfx90a / CDNA2):
//   - Preserves exact Wave 3 mhc_sinkhorn_from_sqrsum_v3_kernel
//   - Upgrades run_mhc_post_collapse_rmsnorm based on silicon profiling:
//     * 96 <= T <= 128 (C16): <10, 1, NT_LS=true> = 12.2us vs 16.3us (-25%!)
//     * T > 128 (Prefill):    <10, 1, NT_LS=false> = 1314us vs 1376us (-4.5%!)
//     * 32 < T < 96 (C4/C8):  <5, 2, NT_LS=false>  = 9.6us
//     * T <= 32 (C1/C2):      <10, 1, NT_LS=false>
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
__device__ __forceinline__ float fast_rcp(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}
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

__global__ __launch_bounds__(64)
void mhc_sinkhorn_from_sqrsum_v3_kernel(
    const float* __restrict__ mixes,
    const float* __restrict__ sqrsum,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int T, float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    constexpr float LOG2E = 1.4426950408889634f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int t   = tid >> 4;
    int sub = tid & 15;
    if (t >= T) return;

    float rs = rsqrtf(sqrsum[t] * inv_rms_numel + rms_eps);
    const float* mx = mixes + int64_t(t) * 24;

    if (sub < 4) {
        float v = mx[sub] * (hc_scale[0] * rs) + hc_base[sub];
        pre_out[int64_t(t) * 4 + sub] = fast_rcp(1.0f + exp2f(-v * LOG2E)) + hc_pre_eps;
    } else if (sub < 8) {
        int i = sub - 4;
        float v = mx[4 + i] * (hc_scale[1] * rs) + hc_base[4 + i];
        post_out[int64_t(t) * 4 + i] = fast_rcp(1.0f + exp2f(-v * LOG2E)) * hc_post_mult;
    }

    float sc2 = hc_scale[2] * rs;
    float v = mx[8 + sub] * sc2 + hc_base[8 + sub];
    float rmax = fmaxf(v, __shfl_xor(v, 1, 16));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
    float e = exp2f((v - rmax) * LOG2E);
    float rsum = e + __shfl_xor(e, 1, 16);
    rsum += __shfl_xor(rsum, 2, 16);
    float m = e * fast_rcp(rsum) + hc_sinkhorn_eps;

    float csum = m + __shfl_xor(m, 4, 16);
    csum += __shfl_xor(csum, 8, 16);
    m *= fast_rcp(csum + hc_sinkhorn_eps);

    for (int it = 1; it < sinkhorn_repeat; ++it) {
        float rs_it = m + __shfl_xor(m, 1, 16);
        rs_it += __shfl_xor(rs_it, 2, 16);
        m *= fast_rcp(rs_it + hc_sinkhorn_eps);

        float cs_it = m + __shfl_xor(m, 4, 16);
        cs_it += __shfl_xor(cs_it, 8, 16);
        m *= fast_rcp(cs_it + hc_sinkhorn_eps);
    }
    comb_out[int64_t(t) * 16 + sub] = m;
}

template<int NWAVES, int ELEMS_PER_THREAD_U4, bool NT_LS>
__global__ __launch_bounds__(NWAVES * 64)
void mhc_post_collapse_rmsnorm_hip_kernel(
    const uint4* __restrict__ residual,
    const uint4* __restrict__ sublayer_out,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight,
    uint4*       __restrict__ residual_out,
    uint4*       __restrict__ out,
    int H8, float inv_H, float norm_eps
) {
    int t    = blockIdx.x;
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;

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

    float x1_saved[ELEMS_PER_THREAD_U4][8];
    float local_sq = 0.0f;

    #pragma unroll
    for (int u = 0; u < ELEMS_PER_THREAD_U4; ++u) {
        int c8 = tid + u * (NWAVES * 64);
        if (c8 < H8) {
            uint4 r0 = NT_LS ? nt_load_u4(r_base + 0 * H8 + c8) : r_base[0 * H8 + c8];
            uint4 r1 = NT_LS ? nt_load_u4(r_base + 1 * H8 + c8) : r_base[1 * H8 + c8];
            uint4 r2 = NT_LS ? nt_load_u4(r_base + 2 * H8 + c8) : r_base[2 * H8 + c8];
            uint4 r3 = NT_LS ? nt_load_u4(r_base + 3 * H8 + c8) : r_base[3 * H8 + c8];
            uint4 xv = NT_LS ? nt_load_u4(x_base + c8)          : x_base[c8];

            const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&r0);
            const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&r1);
            const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&r2);
            const uint16_t* a3 = reinterpret_cast<const uint16_t*>(&r3);
            const uint16_t* ax = reinterpret_cast<const uint16_t*>(&xv);

            uint16_t g0[8], g1[8], g2[8], g3[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f0 = bf16_to_f32(a0[k]);
                float f1 = bf16_to_f32(a1[k]);
                float f2 = bf16_to_f32(a2[k]);
                float f3 = bf16_to_f32(a3[k]);
                float xt = bf16_to_f32(ax[k]);

                uint16_t b0 = f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
                uint16_t b1 = f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
                uint16_t b2 = f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
                uint16_t b3 = f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
                g0[k] = b0; g1[k] = b1; g2[k] = b2; g3[k] = b3;

                float col = pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1)
                          + pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3);
                uint16_t col_b = f32_to_bf16_rne(col);
                float col_f = bf16_to_f32(col_b);
                x1_saved[u][k] = col_f;
                local_sq += col_f * col_f;
            }
            uint4 o0 = *reinterpret_cast<const uint4*>(g0);
            uint4 o1 = *reinterpret_cast<const uint4*>(g1);
            uint4 o2 = *reinterpret_cast<const uint4*>(g2);
            uint4 o3 = *reinterpret_cast<const uint4*>(g3);
            if constexpr (NT_LS) {
                nt_store_u4(o_base + 0 * H8 + c8, o0);
                nt_store_u4(o_base + 1 * H8 + c8, o1);
                nt_store_u4(o_base + 2 * H8 + c8, o2);
                nt_store_u4(o_base + 3 * H8 + c8, o3);
            } else {
                o_base[0 * H8 + c8] = o0;
                o_base[1 * H8 + c8] = o1;
                o_base[2 * H8 + c8] = o2;
                o_base[3 * H8 + c8] = o3;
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
    for (int u = 0; u < ELEMS_PER_THREAD_U4; ++u) {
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
            if constexpr (NT_LS) nt_store_u4(y_base + c8, yv);
            else                 y_base[c8] = yv;
        }
    }
}

extern "C" {
void run_mhc_sinkhorn_from_sqrsum(
    const float* mixes, const float* sqrsum,
    const float* hc_scale, const float* hc_base,
    float* pre_out, float* post_out, float* comb_out,
    int T, int rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat,
    hipStream_t stream
) {
    if (T <= 0) return;
    hipLaunchKernelGGL(mhc_sinkhorn_from_sqrsum_v3_kernel, dim3((T * 16 + 63) / 64), dim3(64), 0, stream,
        mixes, sqrsum, hc_scale, hc_base, pre_out, post_out, comb_out,
        T, 1.0f / float(rms_numel), rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
}

void run_mhc_post_collapse_rmsnorm(
    const void* residual, const void* sublayer_out,
    const float* post_mix, const float* comb_mix, const float* pre_mix,
    const void* norm_weight, void* residual_out, void* out,
    int T, int H, float norm_eps, hipStream_t stream
) {
    if (T <= 0) return;
    int H8 = H / 8;
    float inv_H = 1.0f / float(H);
    if (H8 <= 640) {
        if (T >= 96 && T <= 128) {
            hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_hip_kernel<10, 1, true>), dim3(T), dim3(640), 0, stream,
                (const uint4*)residual, (const uint4*)sublayer_out, post_mix, comb_mix, pre_mix,
                (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, H8, inv_H, norm_eps);
        } else if (T > 32 && T < 96) {
            hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_hip_kernel<5, 2, false>), dim3(T), dim3(320), 0, stream,
                (const uint4*)residual, (const uint4*)sublayer_out, post_mix, comb_mix, pre_mix,
                (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, H8, inv_H, norm_eps);
        } else {
            // T <= 32 (C1/C2) and T > 128 (Prefill: 1314us vs 1376us for <5,2>!)
            hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_hip_kernel<10, 1, false>), dim3(T), dim3(640), 0, stream,
                (const uint4*)residual, (const uint4*)sublayer_out, post_mix, comb_mix, pre_mix,
                (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, H8, inv_H, norm_eps);
        }
    } else {
        hipLaunchKernelGGL((mhc_post_collapse_rmsnorm_hip_kernel<8, 4, false>), dim3(T), dim3(512), 0, stream,
            (const uint4*)residual, (const uint4*)sublayer_out, post_mix, comb_mix, pre_mix,
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, H8, inv_H, norm_eps);
    }
}
}
