// Wave 14: Fused HIP Kernels for DeepSeek-V4.1 Vision Tower (ViT + Aligner) on AMD MI250 (gfx90a).
// 1. vit_rmsnorm_bf16:            1-pass vectorized BF16 RMSNorm (FP32 weight & accum) for D=1024.
// 2. vit_fused_add_rmsnorm_bf16:  1-pass fused residual add (x += delta) + BF16 RMSNorm.
// 3. vit_qkv_rope_split_bf16:     1-pass fused QKV split + 2D half-rotated FP32 RoPE -> contiguous Q,K,V.
// 4. vit_aligner_merge_bf16:      1-pass fused spatial-merge gather + mask + channel-major transpose.
//
// All kernels are 100% HIP-graph capturable (zero host sync, pure device pointers).

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>

static __device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    uint32_t f = (uint32_t)u << 16;
    return __uint_as_float(f);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);  // preserve NaN
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ float wave_reduce_sum(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

// ============================================================================
// 1. Standalone RMSNorm (D divisible by 8; supports BOTH BF16 and FP32 weight!)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void vit_rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const void*     __restrict__ w_ptr,
    uint16_t*       __restrict__ out,
    int N,
    int D,
    float eps,
    int w_is_bf16
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;  // 0..127
    int vec_per_row = D >> 3;

    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    uint4* o4 = reinterpret_cast<uint4*>(out + (size_t)row * D);

    __shared__ float s_wave[2];

    if (D == 1024) {
        uint4 v = x4[tid];
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
        float vals[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float f = bf16_to_f32(vp[i]);
            vals[i] = f;
            sum += f * f;
        }
        sum = wave_reduce_sum(sum);
        int wid = tid >> 6;
        if ((tid & 63) == 0) s_wave[wid] = sum;
        __syncthreads();
        float total = s_wave[0] + s_wave[1];
        float inv_rms = rsqrtf(total * (1.0f / 1024.0f) + eps);

        float wf[8];
        if (w_is_bf16) {
            uint4 wv = reinterpret_cast<const uint4*>(w_ptr)[tid];
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wf[i] = bf16_to_f32(wp[i]);
        } else {
            const float4* wf4 = reinterpret_cast<const float4*>(w_ptr);
            float4 w0 = wf4[tid * 2];
            float4 w1 = wf4[tid * 2 + 1];
            wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
            wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
        }

        uint16_t ob[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ob[i] = f32_to_bf16_rne(vals[i] * inv_rms * wf[i]);
        }
        o4[tid] = *reinterpret_cast<const uint4*>(ob);
        return;
    }

    float sum = 0.0f;
    for (int idx = tid; idx < vec_per_row; idx += 128) {
        uint4 v = x4[idx];
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float f = bf16_to_f32(vp[i]);
            sum += f * f;
        }
    }
    sum = wave_reduce_sum(sum);
    if ((tid & 63) == 0) s_wave[tid >> 6] = sum;
    __syncthreads();
    float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) / (float)D + eps);
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_ptr);
    const float* wf_all = reinterpret_cast<const float*>(w_ptr);
    for (int idx = tid; idx < vec_per_row; idx += 128) {
        uint4 v = x4[idx];
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&v);
        uint16_t ob[8];
        int base = idx * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float wi = w_is_bf16 ? bf16_to_f32(wb[base + i]) : wf_all[base + i];
            ob[i] = f32_to_bf16_rne(bf16_to_f32(vp[i]) * inv_rms * wi);
        }
        o4[idx] = *reinterpret_cast<const uint4*>(ob);
    }
}

// ============================================================================
// 2. Fused Residual Add (x_inout += delta) + RMSNorm -> out_norm (BF16 or FP32 weight!)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void vit_fused_add_rmsnorm_bf16_kernel(
    uint16_t*       __restrict__ x_inout,
    const uint16_t* __restrict__ delta,
    const void*     __restrict__ w_ptr,
    uint16_t*       __restrict__ out_norm,
    int N,
    int D,
    float eps,
    int w_is_bf16
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    int vec_per_row = D >> 3;

    uint4* x4 = reinterpret_cast<uint4*>(x_inout + (size_t)row * D);
    const uint4* d4 = reinterpret_cast<const uint4*>(delta + (size_t)row * D);
    uint4* o4 = reinterpret_cast<uint4*>(out_norm + (size_t)row * D);

    __shared__ float s_wave[2];

    if (D == 1024) {
        uint4 xv = x4[tid];
        uint4 dv = d4[tid];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        const uint16_t* dp = reinterpret_cast<const uint16_t*>(&dv);
        uint16_t rb[8];
        float vals[8];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float r = bf16_to_f32(xp[i]) + bf16_to_f32(dp[i]);
            uint16_t r_bf16 = f32_to_bf16_rne(r);
            rb[i] = r_bf16;
            float rf = bf16_to_f32(r_bf16);
            vals[i] = rf;
            sum += rf * rf;
        }
        x4[tid] = *reinterpret_cast<const uint4*>(rb);

        sum = wave_reduce_sum(sum);
        if ((tid & 63) == 0) s_wave[tid >> 6] = sum;
        __syncthreads();
        float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) * (1.0f / 1024.0f) + eps);

        float wf[8];
        if (w_is_bf16) {
            uint4 wv = reinterpret_cast<const uint4*>(w_ptr)[tid];
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wf[i] = bf16_to_f32(wp[i]);
        } else {
            const float4* wf4 = reinterpret_cast<const float4*>(w_ptr);
            float4 w0 = wf4[tid * 2];
            float4 w1 = wf4[tid * 2 + 1];
            wf[0] = w0.x; wf[1] = w0.y; wf[2] = w0.z; wf[3] = w0.w;
            wf[4] = w1.x; wf[5] = w1.y; wf[6] = w1.z; wf[7] = w1.w;
        }

        uint16_t ob[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ob[i] = f32_to_bf16_rne(vals[i] * inv_rms * wf[i]);
        }
        o4[tid] = *reinterpret_cast<const uint4*>(ob);
        return;
    }

    float sum = 0.0f;
    for (int idx = tid; idx < vec_per_row; idx += 128) {
        uint4 xv = x4[idx];
        uint4 dv = d4[idx];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        const uint16_t* dp = reinterpret_cast<const uint16_t*>(&dv);
        uint16_t rb[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint16_t r_bf16 = f32_to_bf16_rne(bf16_to_f32(xp[i]) + bf16_to_f32(dp[i]));
            rb[i] = r_bf16;
            float rf = bf16_to_f32(r_bf16);
            sum += rf * rf;
        }
        x4[idx] = *reinterpret_cast<const uint4*>(rb);
    }
    sum = wave_reduce_sum(sum);
    if ((tid & 63) == 0) s_wave[tid >> 6] = sum;
    __syncthreads();
    float inv_rms = rsqrtf((s_wave[0] + s_wave[1]) / (float)D + eps);
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_ptr);
    const float* wf_all = reinterpret_cast<const float*>(w_ptr);
    for (int idx = tid; idx < vec_per_row; idx += 128) {
        uint4 xv = x4[idx];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        uint16_t ob[8];
        int base = idx * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float wi = w_is_bf16 ? bf16_to_f32(wb[base + i]) : wf_all[base + i];
            ob[i] = f32_to_bf16_rne(bf16_to_f32(xp[i]) * inv_rms * wi);
        }
        o4[idx] = *reinterpret_cast<const uint4*>(ob);
    }
}

// ============================================================================
// 3. Fused QKV Split + 2D Half-Rotated FP32 RoPE -> Contiguous Q, K, V [N, nh, 64]
//    qkv: [N, 3 * nh * 64] bf16 (Q = [0..H), K = [H..2H), V = [2H..3H), H = nh*64)
//    cos, sin: [N, 32] fp32
//    1 CTA = 256 threads handles 1 token; cos/sin loaded once into 256B LDS!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vit_qkv_rope_split_bf16_kernel(
    const uint16_t* __restrict__ qkv,
    const float*    __restrict__ cos_tbl,
    const float*    __restrict__ sin_tbl,
    uint16_t*       __restrict__ q_out,
    uint16_t*       __restrict__ k_out,
    uint16_t*       __restrict__ v_out,
    int N,
    int nh
) {
    int tok = blockIdx.x;
    if (tok >= N) return;
    int tid = threadIdx.x;  // 0..255

    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    if (tid < 32) {
        s_cos[tid] = cos_tbl[(size_t)tok * 32 + tid];
        s_sin[tid] = sin_tbl[(size_t)tok * 32 + tid];
    }
    __syncthreads();

    int H = nh * 64;
    const uint16_t* q_in = qkv + (size_t)tok * (3 * H);
    const uint16_t* k_in = q_in + H;
    const uint16_t* v_in = k_in + H;

    uint16_t* qo = q_out + (size_t)tok * H;
    uint16_t* ko = k_out + (size_t)tok * H;
    uint16_t* vo = v_out + (size_t)tok * H;

    // Each (h, d) pair processes (d, d+32) for Q and K; total pairs = nh * 32 (512 for nh=16 -> 2 iters/thread)
    int total_pairs = nh * 32;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        int h = idx >> 5;
        int d = idx & 31;
        int off0 = h * 64 + d;
        int off1 = off0 + 32;
        float c = s_cos[d];
        float s = s_sin[d];

        // Q RoPE
        float q1 = bf16_to_f32(q_in[off0]);
        float q2 = bf16_to_f32(q_in[off1]);
        qo[off0] = f32_to_bf16_rne(q1 * c - q2 * s);
        qo[off1] = f32_to_bf16_rne(q2 * c + q1 * s);

        // K RoPE
        float k1 = bf16_to_f32(k_in[off0]);
        float k2 = bf16_to_f32(k_in[off1]);
        ko[off0] = f32_to_bf16_rne(k1 * c - k2 * s);
        ko[off1] = f32_to_bf16_rne(k2 * c + k1 * s);
    }

    // Vectorized copy for V (H bf16 = H/8 uint4 = 128 uint4 for H=1024)
    int v_vecs = H >> 3;
    const uint4* vi4 = reinterpret_cast<const uint4*>(v_in);
    uint4* vo4 = reinterpret_cast<uint4*>(vo);
    for (int idx = tid; idx < v_vecs; idx += 256) {
        vo4[idx] = vi4[idx];
    }
}

// ============================================================================
// 4. Fused Aligner Spatial-Merge Gather + Mask + Channel-Major Transpose (Coalesced LDS!)
//    x:          [N_vit, D] bf16
//    merge_idx:  [M, r2] int64
//    merge_mask: [M, r2] bf16 (0 or 1)
//    out:        [M, D * r2] bf16   where out[m, d * r2 + k] = x[merge_idx[m, k], d] * mask[m, k]
//    Tiles D in 256-col chunks via 4.5 KiB LDS -> 100% coalesced reads AND 100% coalesced writes!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void vit_aligner_merge_bf16_kernel(
    const uint16_t* __restrict__ x,
    const int64_t*  __restrict__ merge_idx,
    const uint16_t* __restrict__ merge_mask,
    uint16_t*       __restrict__ out,
    int M,
    int D,
    int r2
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;  // 0..255

    __shared__ int64_t s_idx[16];
    __shared__ uint16_t s_msk[16];
    // Tile 256 channels x 9 sub-patches = 2304 uint16 = 4608 bytes (padded stride 257 -> zero bank conflict)
    __shared__ uint16_t s_tile[16][257];

    if (tid < r2 && r2 <= 16) {
        s_idx[tid] = merge_idx[(size_t)m * r2 + tid];
        s_msk[tid] = merge_mask[(size_t)m * r2 + tid];
    }
    __syncthreads();

    uint16_t* o_row = out + (size_t)m * (D * r2);

    for (int d0 = 0; d0 < D; d0 += 256) {
        int chunk = (D - d0 < 256) ? (D - d0) : 256;
        // Phase 1: 100% coalesced reads along D from x[s_idx[k], d0 + tid]
        if (tid < chunk) {
            for (int k = 0; k < r2; ++k) {
                uint16_t mk = s_msk[k];
                if ((mk & 0x7fffu) == 0) {
                    s_tile[k][tid] = 0;
                } else {
                    uint16_t xv = x[(size_t)s_idx[k] * D + (d0 + tid)];
                    s_tile[k][tid] = (mk == 0x3f80u)
                        ? xv
                        : f32_to_bf16_rne(bf16_to_f32(xv) * bf16_to_f32(mk));
                }
            }
        }
        __syncthreads();

        // Phase 2: 100% coalesced contiguous writes along out[m, d0*r2 + i]
        int total_out = chunk * r2;
        uint16_t* dst = o_row + (size_t)d0 * r2;
        if (r2 == 9) {
            // Fast integer divmod by 9 using magic multiplier (for i < 2304: q = (i * 7282) >> 16)
            for (int i = tid; i < total_out; i += 256) {
                int d_loc = (i * 7282) >> 16;
                int k = i - d_loc * 9;
                dst[i] = s_tile[k][d_loc];
            }
        } else {
            for (int i = tid; i < total_out; i += 256) {
                int d_loc = i / r2;
                int k = i - d_loc * r2;
                dst[i] = s_tile[k][d_loc];
            }
        }
        __syncthreads();
    }
}

extern "C" {

void run_vit_rmsnorm_bf16(
    const void* x, const void* w, void* out,
    int N, int D, float eps, int w_is_bf16, hipStream_t stream
) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        vit_rmsnorm_bf16_kernel, dim3(N), dim3(128), 0, stream,
        (const uint16_t*)x, w, (uint16_t*)out, N, D, eps, w_is_bf16
    );
}

void run_vit_fused_add_rmsnorm_bf16(
    void* x_inout, const void* delta, const void* w, void* out_norm,
    int N, int D, float eps, int w_is_bf16, hipStream_t stream
) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        vit_fused_add_rmsnorm_bf16_kernel, dim3(N), dim3(128), 0, stream,
        (uint16_t*)x_inout, (const uint16_t*)delta, w, (uint16_t*)out_norm, N, D, eps, w_is_bf16
    );
}

void run_vit_qkv_rope_split_bf16(
    const void* qkv, const void* cos_tbl, const void* sin_tbl,
    void* q_out, void* k_out, void* v_out,
    int N, int nh, hipStream_t stream
) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        vit_qkv_rope_split_bf16_kernel, dim3(N), dim3(256), 0, stream,
        (const uint16_t*)qkv, (const float*)cos_tbl, (const float*)sin_tbl,
        (uint16_t*)q_out, (uint16_t*)k_out, (uint16_t*)v_out, N, nh
    );
}

void run_vit_aligner_merge_bf16(
    const void* x, const void* merge_idx, const void* merge_mask, void* out,
    int M, int D, int r2, hipStream_t stream
) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        vit_aligner_merge_bf16_kernel, dim3(M), dim3(256), 0, stream,
        (const uint16_t*)x, (const int64_t*)merge_idx, (const uint16_t*)merge_mask,
        (uint16_t*)out, M, D, r2
    );
}

}  // extern "C"
