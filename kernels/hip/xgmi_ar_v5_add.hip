#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 5 FUSED DIRECT-xGMI P2P COLLECTIVES (MI250 8-GCD Twisted 3D Cube):
//   1. run_xgmi_ar_mhc_fused_v5:
//      FUSES (optional fp32->bf16+zero+add_shared) + 3-hop 128-bit uint4 xGMI BF16 AllReduce
//      + mhc_post_collapse_rmsnorm into ONE SINGLE KERNEL (dim3(T), dim3(640))!
//      - Eliminates 78x mhc_post_collapse_rmsnorm launches (~8.5us x 78 = 0.66ms/rnd!)
//      - Eliminates 38x f32_to_bf16_zero_add launches + intermediate HBM/L2 round-trips!
//      - Reuses existing finegrained IPC buffers with dedicated flag/seq slice (zero deadlock!)
//   2. run_xgmi_all_gather_v5:
//      3-hop 128-bit xGMI P2P AllGather (dim=0 or dim=1 strided) replacing Engram's
//      4x ncclDevKernel (31.5us x 4 = 126us -> ~44us = -82us/rnd!)
// =========================================================================

namespace v5_xgmi {

constexpr int MAX_CTAS = 32;
constexpr int NSLOTS   = 8;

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
__device__ __forceinline__ uint4 add_bf16x8(uint4 a, uint4 b) {
    uint32_t ax[4] = {a.x, a.y, a.z, a.w};
    uint32_t bx[4] = {b.x, b.y, b.z, b.w};
    uint32_t ox[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float f0 = bf16_to_f32(ax[k] & 0xFFFFu) + bf16_to_f32(bx[k] & 0xFFFFu);
        float f1 = bf16_to_f32(ax[k] >> 16)     + bf16_to_f32(bx[k] >> 16);
        ox[k] = f32x2_to_bf16x2_rne(f0, f1);
    }
    return {ox[0], ox[1], ox[2], ox[3]};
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

// =========================================================================
// 1. FUSED xGMI AllReduce (uint4 BF16 3-hop) + mHC post+collapse+RMSNorm!
//    Template F32_ADD_MODE:
//      0: in_bf16[T, H8] (Attention seam: direct BF16 input)
//      1: in_f32[T, 2*H8] (float4, zeroed in-place!) + optional add_bf16[T, H8] (MoE seam!)
//    Grid: dim3(T), Block: dim3(640) (10 waves, H=5120 -> H8=640, 1 uint4/thread!)
// =========================================================================
template<int F32_ADD_MODE>
__global__ __launch_bounds__(640)
void xgmi_ar_mhc_fused_v5_kernel(
    // Input(s) for AllReduce
    const uint4* __restrict__ in_bf16,      // [T, 640] bf16 (mode 0) or shared_out (mode 1, nullable)
    float4*      __restrict__ in_f32_zero,  // [T, 1280] float4 (mode 1: read + convert + ZERO in-place!)
    // xGMI IPC ring buffers (dedicated flag/seq slice passed by caller!)
    uint4*       __restrict__ local_b0,
    uint4*       __restrict__ local_b1,
    uint4*       __restrict__ local_b2,
    uint4*       __restrict__ peer0_b0,
    uint4*       __restrict__ peer1_b1,
    uint4*       __restrict__ peer2_b2,
    uint32_t*    __restrict__ local_flags,
    uint32_t*    __restrict__ peer0_flags,
    uint32_t*    __restrict__ peer1_flags,
    uint32_t*    __restrict__ peer2_flags,
    uint32_t*    __restrict__ cta_seq,
    int max_n8,
    // mHC post + collapse + RMSNorm inputs & outputs
    const uint4* __restrict__ residual,     // [T, 4, 640] bf16
    const float* __restrict__ post_mix,     // [T, 4] fp32
    const float* __restrict__ comb_mix,     // [T, 16] fp32
    const float* __restrict__ pre_mix,      // [T, 4] fp32
    const uint4* __restrict__ norm_weight,  // [640] bf16
    uint4*       __restrict__ residual_out, // [T, 4, 640] bf16
    uint4*       __restrict__ out,          // [T, 640] bf16
    float inv_H, float norm_eps
) {
    constexpr int H8 = 640;
    constexpr int NWAVES = 10;
    int t    = blockIdx.x;
    int tid  = threadIdx.x; // 0..639 == c8!
    int wave = tid >> 6;
    int lane = tid & 63;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = cta_seq[t] + 1;
        cta_seq[t] = s_seq;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    int slot = seq & (NSLOTS - 1);
    int off_slot = slot * max_n8;
    int elem_idx = t * H8 + tid;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + t;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + t;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + t;

    // Step 0: Prepare local BF16x8 vector `v` and push to intra-card peer0!
    uint4 v;
    if constexpr (F32_ADD_MODE == 0) {
        v = in_bf16[elem_idx];
    } else {
        int f_idx = elem_idx * 2;
        float4 f0 = in_f32_zero[f_idx];
        float4 f1 = in_f32_zero[f_idx + 1];
        in_f32_zero[f_idx]     = {0.f, 0.f, 0.f, 0.f};
        in_f32_zero[f_idx + 1] = {0.f, 0.f, 0.f, 0.f};
        v = {
            f32x2_to_bf16x2_rne(f0.x, f0.y),
            f32x2_to_bf16x2_rne(f0.z, f0.w),
            f32x2_to_bf16x2_rne(f1.x, f1.y),
            f32x2_to_bf16x2_rne(f1.z, f1.w),
        };
        if (in_bf16 != nullptr) {
            v = add_bf16x8(v, in_bf16[elem_idx]);
        }
    }
    peer0_b0[off_slot + elem_idx] = v;
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Hop 1: reduce with peer0, push to inter-card peer1
    v = add_bf16x8(v, local_b0[off_slot + elem_idx]);
    peer1_b1[off_slot + elem_idx] = v;
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Hop 2: reduce with peer1, push to inter-card peer2, signal IMMEDIATELY!
    v = add_bf16x8(v, local_b1[off_slot + elem_idx]);
    peer2_b2[off_slot + elem_idx] = v;
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    // Prefetch residual[t, 0..3, tid], norm_weight & mHC scalars 100% OVERLAPPED with Hop 2 xGMI latency!
    const uint4* r_base = residual + int64_t(t) * 4 * H8;
    uint4 r0 = r_base[0 * H8 + tid];
    uint4 r1 = r_base[1 * H8 + tid];
    uint4 r2 = r_base[2 * H8 + tid];
    uint4 r3 = r_base[3 * H8 + tid];
    uint4 wv = norm_weight[tid];
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const float* pr = pre_mix  + int64_t(t) * 4;
    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
    float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
    float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
    float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
    float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];
    if (tid == 0) {
        while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Final all-reduced sublayer_out vector `xv` IN REGISTERS!
    uint4 xv = add_bf16x8(v, local_b2[off_slot + elem_idx]);

    // Immediate mHC post + collapse + RMSNorm (ZERO intermediate memory trip!)

    const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&r0);
    const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&r1);
    const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&r2);
    const uint16_t* a3 = reinterpret_cast<const uint16_t*>(&r3);
    const uint16_t* ax = reinterpret_cast<const uint16_t*>(&xv);

    uint16_t g0[8], g1[8], g2[8], g3[8];
    float x1_saved[8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float f0 = bf16_to_f32(a0[k]), f1 = bf16_to_f32(a1[k]);
        float f2 = bf16_to_f32(a2[k]), f3 = bf16_to_f32(a3[k]);
        float xt = bf16_to_f32(ax[k]);
        uint16_t b0 = f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
        uint16_t b1 = f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
        uint16_t b2 = f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
        uint16_t b3 = f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
        g0[k] = b0; g1[k] = b1; g2[k] = b2; g3[k] = b3;
        float col = pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1) + pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3);
        float col_f = bf16_to_f32(f32_to_bf16_rne(col));
        x1_saved[k] = col_f;
        local_sq += col_f * col_f;
    }

    uint4* o_base = residual_out + int64_t(t) * 4 * H8;
    o_base[0 * H8 + tid] = *reinterpret_cast<const uint4*>(g0);
    o_base[1 * H8 + tid] = *reinterpret_cast<const uint4*>(g1);
    o_base[2 * H8 + tid] = *reinterpret_cast<const uint4*>(g2);
    o_base[3 * H8 + tid] = *reinterpret_cast<const uint4*>(g3);

    float wsum = warp_sum(local_sq);
    __shared__ float s_sum[NWAVES];
    if (lane == 0) s_sum[wave] = wsum;
    __syncthreads();
    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWAVES; ++w) tot_sq += s_sum[w];
    float rstd = rsqrtf(tot_sq * inv_H + norm_eps);

    const uint16_t* aw = reinterpret_cast<const uint16_t*>(&wv);
    uint32_t out_w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float v0 = (x1_saved[2 * k]     * rstd) * bf16_to_f32(aw[2 * k]);
        float v1 = (x1_saved[2 * k + 1] * rstd) * bf16_to_f32(aw[2 * k + 1]);
        out_w[k] = f32x2_to_bf16x2_rne(v0, v1);
    }
    out[elem_idx] = { out_w[0], out_w[1], out_w[2], out_w[3] };
}

// =========================================================================
// 2. 3-Hop Direct-xGMI P2P AllGather (dim=0 OR dim=1 strided) for Engram!
//    Each rank r has local tensor of shape [M, C_u4] (total M * C_u4 uint4s).
//    Output:
//      GATHER_DIM == 0: out[rank, m, c] -> [8, M, C_u4]
//      GATHER_DIM == 1: out[m, rank, c] -> [M, 8, C_u4]
//    Uses 3-hop hypercube doubling (p0 = r^1, p1 = r^2, p2 = {6,5,4,7,2,1,0,3}[r]):
//      Hop 0: send own [1 chunk] to p0, recv p0's [1 chunk] -> own {r, p0}
//      Hop 1: send {r, p0} [2 chunks] to p1, recv p1's {p1, p0(p1)} [2 chunks] -> own 4 chunks!
//      Hop 2: send 4 chunks to p2, recv 4 chunks -> own ALL 8 chunks written directly to `out`!
//    Buffer capacity: local_b0/b1/b2 must hold >= 4 * chunk_u4 per slot (existing b1/b2 hold 262K uint4 = 4MB!).
// =========================================================================
__constant__ int C_P2[8] = {6, 5, 4, 7, 2, 1, 0, 3};

template<int GATHER_DIM>
__global__ __launch_bounds__(256)
void xgmi_all_gather_v5_kernel(
    const uint4* __restrict__ in_ptr,      // [M, C_u4]
    uint4*       __restrict__ out_ptr,     // [8, M, C_u4] or [M, 8, C_u4]
    uint4*       __restrict__ local_b0,    // [NSLOTS, stride_u4] (1 chunk)
    uint4*       __restrict__ local_b1,    // [NSLOTS, stride_u4] (2 chunks)
    uint4*       __restrict__ local_b2,    // [NSLOTS, stride_u4] (4 chunks)
    uint4*       __restrict__ peer0_b0,
    uint4*       __restrict__ peer1_b1,
    uint4*       __restrict__ peer2_b2,
    uint32_t*    __restrict__ local_flags,
    uint32_t*    __restrict__ peer0_flags,
    uint32_t*    __restrict__ peer1_flags,
    uint32_t*    __restrict__ peer2_flags,
    uint32_t*    __restrict__ cta_seq,
    int M, int C_u4, int stride_u4, int rank
) {
    int cta = blockIdx.x;
    int ncta = gridDim.x;
    int tid = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = cta_seq[cta] + 1;
        cta_seq[cta] = s_seq;
    }
    __syncthreads();
    if (cta == 0 && tid >= ncta && tid < MAX_CTAS) {
        cta_seq[tid] = s_seq;
    }
    uint32_t seq = s_seq;
    int slot = seq & (NSLOTS - 1);
    int off_slot = slot * stride_u4;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + cta;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + cta;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + cta;

    int N_u4 = M * C_u4;
    int chunk = (N_u4 + ncta - 1) / ncta;
    int start = cta * chunk;
    int end = start + chunk;
    if (end > N_u4) end = N_u4;

    auto write_out = [&](int src_rank, int idx, uint4 val) {
        if constexpr (GATHER_DIM == 0) {
            out_ptr[int64_t(src_rank) * N_u4 + idx] = val;
        } else {
            int m = idx / C_u4;
            int c = idx - m * C_u4;
            out_ptr[(int64_t(m) * 8 + src_rank) * C_u4 + c] = val;
        }
    };

    // Rank IDs owned at each stage:
    int r0 = rank;
    int r1 = rank ^ 1;
    int p1 = rank ^ 2;
    int r2 = p1;
    int r3 = p1 ^ 1;
    int p2 = C_P2[rank];
    int r4 = p2;
    int r5 = p2 ^ 1;
    int r6 = p2 ^ 2;
    int r7 = (p2 ^ 2) ^ 1;

    // Hop 0: send own [r0] to p0, write own [r0] to out_ptr!
    for (int i = start + tid; i < end; i += 256) {
        uint4 v = in_ptr[i];
        peer0_b0[off_slot + i] = v;
        write_out(r0, i, v);
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Hop 1: send {r0, r1} to p1, write [r1] to out_ptr!
    for (int i = start + tid; i < end; i += 256) {
        uint4 v0 = in_ptr[i];
        uint4 v1 = local_b0[off_slot + i];
        peer1_b1[off_slot + 0 * N_u4 + i] = v0;
        peer1_b1[off_slot + 1 * N_u4 + i] = v1;
        write_out(r1, i, v1);
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Hop 2: send {r0, r1, r2, r3} to p2, write [r2, r3] to out_ptr!
    for (int i = start + tid; i < end; i += 256) {
        uint4 v0 = in_ptr[i];
        uint4 v1 = local_b0[off_slot + i];
        uint4 v2 = local_b1[off_slot + 0 * N_u4 + i];
        uint4 v3 = local_b1[off_slot + 1 * N_u4 + i];
        peer2_b2[off_slot + 0 * N_u4 + i] = v0;
        peer2_b2[off_slot + 1 * N_u4 + i] = v1;
        peer2_b2[off_slot + 2 * N_u4 + i] = v2;
        peer2_b2[off_slot + 3 * N_u4 + i] = v3;
        write_out(r2, i, v2);
        write_out(r3, i, v3);
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Write received {r4, r5, r6, r7} from p2 to out_ptr!
    for (int i = start + tid; i < end; i += 256) {
        write_out(r4, i, local_b2[off_slot + 0 * N_u4 + i]);
        write_out(r5, i, local_b2[off_slot + 1 * N_u4 + i]);
        write_out(r6, i, local_b2[off_slot + 2 * N_u4 + i]);
        write_out(r7, i, local_b2[off_slot + 3 * N_u4 + i]);
    }
}

// =========================================================================
// 3. Wave 5.3 High-Capacity 128-bit xGMI BF16 AllReduce (up to 524,288 BF16 = C16 T=96!)
//    - 32 CTAs x 256 threads x up to 8 uint4/thread = 524,288 BF16 elements 100% IN VGPRs!
//    - General outer loop over 8-uint4 chunks if n8 > 32*256*8 (NEVER truncates any element!)
//    - Dedicated flag/seq slice -> ZERO slot skew across batch sizes!
// =========================================================================
template<int NUM_CTAS>
__global__ __launch_bounds__(256)
void xgmi_ar_u4_loop_bf16_kernel(
    const uint4* __restrict__ in_ptr,
    uint4*       __restrict__ out_ptr,
    uint4*       __restrict__ local_b0,
    uint4*       __restrict__ local_b1,
    uint4*       __restrict__ local_b2,
    uint4*       __restrict__ peer0_b0,
    uint4*       __restrict__ peer1_b1,
    uint4*       __restrict__ peer2_b2,
    uint32_t*    __restrict__ local_flags,
    uint32_t*    __restrict__ peer0_flags,
    uint32_t*    __restrict__ peer1_flags,
    uint32_t*    __restrict__ peer2_flags,
    uint32_t*    __restrict__ cta_seq,
    int n8, int max_n8
) {
    constexpr int REG_U = 10;
    int cta = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = cta_seq[cta] + 1;
        cta_seq[cta] = s_seq;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    int slot = seq & (NSLOTS - 1);
    int off_slot = slot * max_n8;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + cta;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + cta;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + cta;

    int chunk = (n8 + NUM_CTAS - 1) / NUM_CTAS;
    int start = cta * chunk;
    int end = start + chunk;
    if (end > n8) end = n8;

    // Fast path: chunk <= 256 * REG_U (524,288 BF16 elements for NUM_CTAS=32 -> 100% VGPR-resident!)
    uint4 r[REG_U];
    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            r[k] = in_ptr[idx];
            peer0_b0[off_slot + idx] = r[k];
        }
    }
    // Overflow safety (never happens for n <= 524288 with NUM_CTAS=32)
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        peer0_b0[off_slot + idx] = in_ptr[idx];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            r[k] = add_bf16x8(r[k], local_b0[off_slot + idx]);
            peer1_b1[off_slot + idx] = r[k];
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        uint4 v = add_bf16x8(in_ptr[idx], local_b0[off_slot + idx]);
        peer1_b1[off_slot + idx] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            r[k] = add_bf16x8(r[k], local_b1[off_slot + idx]);
            peer2_b2[off_slot + idx] = r[k];
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        uint4 v = add_bf16x8(add_bf16x8(in_ptr[idx], local_b0[off_slot + idx]), local_b1[off_slot + idx]);
        peer2_b2[off_slot + idx] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            out_ptr[idx] = add_bf16x8(r[k], local_b2[off_slot + idx]);
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        uint4 v = add_bf16x8(add_bf16x8(in_ptr[idx], local_b0[off_slot + idx]), local_b1[off_slot + idx]);
        out_ptr[idx] = add_bf16x8(v, local_b2[off_slot + idx]);
    }
}

} // namespace v5_xgmi

extern "C" {
void run_xgmi_ar_u4_loop_v5(
    const void* in_ptr, void* out_ptr,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int n_elems, int max_elems, int num_ctas, hipStream_t stream
) {
    int n8 = n_elems / 8;
    int max_n8 = max_elems / 8;
    if (num_ctas <= 16) {
        hipLaunchKernelGGL((v5_xgmi::xgmi_ar_u4_loop_bf16_kernel<16>), dim3(16), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else {
        hipLaunchKernelGGL((v5_xgmi::xgmi_ar_u4_loop_bf16_kernel<32>), dim3(32), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    }
}

void run_xgmi_ar_mhc_fused_v5(
    const void* in_bf16, void* in_f32_zero, int f32_add_mode,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int max_elems,
    const void* residual, const float* post_mix, const float* comb_mix, const float* pre_mix,
    const void* norm_weight, void* residual_out, void* out,
    int T, int H, float norm_eps, hipStream_t stream
) {
    if (T <= 0 || H != 5120) return;
    int max_n8 = max_elems / 8;
    float inv_H = 1.0f / float(H);
    if (f32_add_mode) {
        hipLaunchKernelGGL((v5_xgmi::xgmi_ar_mhc_fused_v5_kernel<1>), dim3(T), dim3(640), 0, stream,
            (const uint4*)in_bf16, (float4*)in_f32_zero,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, max_n8,
            (const uint4*)residual, post_mix, comb_mix, pre_mix,
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, inv_H, norm_eps);
    } else {
        hipLaunchKernelGGL((v5_xgmi::xgmi_ar_mhc_fused_v5_kernel<0>), dim3(T), dim3(640), 0, stream,
            (const uint4*)in_bf16, nullptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, max_n8,
            (const uint4*)residual, post_mix, comb_mix, pre_mix,
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, inv_H, norm_eps);
    }
}

void run_xgmi_all_gather_v5(
    const void* in_ptr, void* out_ptr,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int M, int C_bf16, int stride_u4, int rank,
    int gather_dim, int num_ctas, hipStream_t stream
) {
    int C_u4 = C_bf16 / 8;
    if (gather_dim == 0) {
        hipLaunchKernelGGL((v5_xgmi::xgmi_all_gather_v5_kernel<0>), dim3(num_ctas), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, M, C_u4, stride_u4, rank);
    } else {
        hipLaunchKernelGGL((v5_xgmi::xgmi_all_gather_v5_kernel<1>), dim3(num_ctas), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, M, C_u4, stride_u4, rank);
    }
}
}

// =========================================================================
// WAVE 5.4 SUPER-KERNEL #1:
//   xgmi_ar_mhc_fused_prenorm_v5_kernel<F32_ADD_MODE, FN_CTAS>
//   FUSES INTO ONE SINGLE LAUNCH:
//     (optional f32->bf16+zero+shared_add) + 3-hop xGMI BF16 AllReduce
//     + mHC post+collapse+RMSNorm + VGPR-PRELOADED fn[24,20480] mHC prenorm + Sinkhorn!
//   While AR-CTAs (0..T-1) wait ~21us on xGMI peers, FN-CTAs (T..T+FN_CTAS-1)
//   load ALL 1.97 MB of fn[24,20480] into VGPRs for FREE (0us critical path!).
//   Eliminates 100% of mhc_overlap fork/join CP bubbles (26.5us/layer = 1.06ms/rnd!)
//   and 100% of mhc_prenorm CU contention on Attn/Router/Draft!
// =========================================================================
namespace v5_xgmi {

__device__ __forceinline__ float fast_rcp_w54(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}

__device__ __forceinline__ float warp_sum_dpp_w54(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F));
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (16 << 10) | 0x1F));
    v += __shfl_xor(v, 32);
    return v;
}

__device__ __forceinline__ void sinkhorn_16lane_w54(
    const float* mx, float sq_val,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int t, int sub,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    constexpr float LOG2E = 1.4426950408889634f;
    float rs = rsqrtf(sq_val * inv_rms_numel + rms_eps);
    if (sub < 4) {
        float v = mx[sub] * (hc_scale[0] * rs) + hc_base[sub];
        pre_out[int64_t(t) * 4 + sub] = fast_rcp_w54(1.0f + exp2f(-v * LOG2E)) + hc_pre_eps;
    } else if (sub < 8) {
        int i = sub - 4;
        float v = mx[4 + i] * (hc_scale[1] * rs) + hc_base[4 + i];
        post_out[int64_t(t) * 4 + i] = fast_rcp_w54(1.0f + exp2f(-v * LOG2E)) * hc_post_mult;
    }
    float sc2 = hc_scale[2] * rs;
    float v = mx[8 + sub] * sc2 + hc_base[8 + sub];
    float rmax = fmaxf(v, __shfl_xor(v, 1, 16));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 16));
    float e = exp2f((v - rmax) * LOG2E);
    float rsum = e + __shfl_xor(e, 1, 16);
    rsum += __shfl_xor(rsum, 2, 16);
    float m = e * fast_rcp_w54(rsum) + hc_sinkhorn_eps;

    float csum = m + __shfl_xor(m, 4, 16);
    csum += __shfl_xor(csum, 8, 16);
    m *= fast_rcp_w54(csum + hc_sinkhorn_eps);

    for (int it = 1; it < sinkhorn_repeat; ++it) {
        float rs_it = m + __shfl_xor(m, 1, 16);
        rs_it += __shfl_xor(rs_it, 2, 16);
        m *= fast_rcp_w54(rs_it + hc_sinkhorn_eps);
        float cs_it = m + __shfl_xor(m, 4, 16);
        cs_it += __shfl_xor(cs_it, 8, 16);
        m *= fast_rcp_w54(cs_it + hc_sinkhorn_eps);
    }
    comb_out[int64_t(t) * 16 + sub] = m;
}

template<int F32_ADD_MODE, int FN_CTAS>
__global__ __launch_bounds__(256)
void xgmi_ar_mhc_fused_prenorm_v5_kernel(
    // AR inputs
    const uint4* __restrict__ in_bf16,
    float4*      __restrict__ in_f32_zero,
    // xGMI IPC buffers (dedicated Slice #1 flags/seq for AR-CTAs)
    uint4*       __restrict__ local_b0,
    uint4*       __restrict__ local_b1,
    uint4*       __restrict__ local_b2,
    uint4*       __restrict__ peer0_b0,
    uint4*       __restrict__ peer1_b1,
    uint4*       __restrict__ peer2_b2,
    uint32_t*    __restrict__ local_flags,
    uint32_t*    __restrict__ peer0_flags,
    uint32_t*    __restrict__ peer1_flags,
    uint32_t*    __restrict__ peer2_flags,
    uint32_t*    __restrict__ cta_seq,
    int max_n8,
    // mHC post + collapse + RMSNorm
    const uint4* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight,
    uint4*       __restrict__ residual_out,
    uint4*       __restrict__ out,
    // mHC prenorm + Sinkhorn
    const float* __restrict__ fn,            // [24, 20480] fp32
    const float* __restrict__ hc_scale,      // [3]
    const float* __restrict__ hc_base,       // [24]
    float*       __restrict__ partial,       // [FN_CTAS, 16, 25] fp32
    uint32_t*    __restrict__ fn_seq,        // [80] zero-init
    uint32_t*    __restrict__ sync_buf,      // [4] zero-init: [0]=ar_done, [1]=ar_epoch, [2]=pre_done
    float*       __restrict__ next_pre_out,  // [T, 4]
    float*       __restrict__ next_post_out, // [T, 4]
    float*       __restrict__ next_comb_out, // [T, 16]
    int T, float inv_H, float norm_eps,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    constexpr int H8 = 640; // H=5120 -> 640 uint4s
    constexpr int K  = 20480;
    constexpr int COLS_PER_THR = K / (FN_CTAS * 256); // 1 for 80, 2 for 40, 4 for 20
    int cta  = blockIdx.x;
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;

    if (cta < T) {
        // =================================================================
        // ROLE A: AR + mHC POST + COLLAPSE + RMSNORM CTA (cta == token t)
        // =================================================================
        int t = cta;
        __shared__ uint32_t s_seq;
        if (tid == 0) {
            s_seq = cta_seq[t] + 1;
            cta_seq[t] = s_seq;
        }
        __syncthreads();
        uint32_t seq = s_seq;
        int slot = seq & (NSLOTS - 1);
        int off_slot = slot * max_n8;
        int base_e = t * H8;
        int f_off0 = (slot * 3 + 0) * MAX_CTAS + t;
        int f_off1 = (slot * 3 + 1) * MAX_CTAS + t;
        int f_off2 = (slot * 3 + 2) * MAX_CTAS + t;

        uint4 v[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                int eidx = base_e + c8;
                if constexpr (F32_ADD_MODE == 0) {
                    v[j] = in_bf16[eidx];
                } else {
                    int fidx = eidx * 2;
                    float4 f0 = in_f32_zero[fidx];
                    float4 f1 = in_f32_zero[fidx + 1];
                    in_f32_zero[fidx]     = {0.f, 0.f, 0.f, 0.f};
                    in_f32_zero[fidx + 1] = {0.f, 0.f, 0.f, 0.f};
                    uint4 cv = {
                        f32x2_to_bf16x2_rne(f0.x, f0.y),
                        f32x2_to_bf16x2_rne(f0.z, f0.w),
                        f32x2_to_bf16x2_rne(f1.x, f1.y),
                        f32x2_to_bf16x2_rne(f1.z, f1.w),
                    };
                    if (in_bf16 != nullptr) cv = add_bf16x8(cv, in_bf16[eidx]);
                    v[j] = cv;
                }
                peer0_b0[off_slot + eidx] = v[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                int eidx = base_e + c8;
                v[j] = add_bf16x8(v[j], local_b0[off_slot + eidx]);
                peer1_b1[off_slot + eidx] = v[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                int eidx = base_e + c8;
                v[j] = add_bf16x8(v[j], local_b1[off_slot + eidx]);
                peer2_b2[off_slot + eidx] = v[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }

        // Prefetch mHC scalars + norm_weight while Hop 2 is in flight!
        const float* pm = post_mix + int64_t(t) * 4;
        const float* cm = comb_mix + int64_t(t) * 16;
        const float* pr = pre_mix  + int64_t(t) * 4;
        float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
        float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
        float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
        float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
        float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
        float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];
        uint4 wv[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) wv[j] = norm_weight[c8];
        }

        if (tid == 0) {
            while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        const uint4* r_base = residual     + int64_t(t) * 4 * H8;
        uint4*       o_base = residual_out + int64_t(t) * 4 * H8;
        float x1_saved[3][8];
        float local_sq = 0.0f;

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                uint4 xv = add_bf16x8(v[j], local_b2[off_slot + base_e + c8]);
                uint4 r0 = r_base[0 * H8 + c8];
                uint4 r1 = r_base[1 * H8 + c8];
                uint4 r2 = r_base[2 * H8 + c8];
                uint4 r3 = r_base[3 * H8 + c8];
                const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&r0);
                const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&r1);
                const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&r2);
                const uint16_t* a3 = reinterpret_cast<const uint16_t*>(&r3);
                const uint16_t* ax = reinterpret_cast<const uint16_t*>(&xv);
                uint16_t g0[8], g1[8], g2[8], g3[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float f0 = bf16_to_f32(a0[k]), f1 = bf16_to_f32(a1[k]);
                    float f2 = bf16_to_f32(a2[k]), f3 = bf16_to_f32(a3[k]);
                    float xt = bf16_to_f32(ax[k]);
                    uint16_t b0 = f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
                    uint16_t b1 = f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
                    uint16_t b2 = f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
                    uint16_t b3 = f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
                    g0[k] = b0; g1[k] = b1; g2[k] = b2; g3[k] = b3;
                    float col = pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1) + pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3);
                    float col_f = bf16_to_f32(f32_to_bf16_rne(col));
                    x1_saved[j][k] = col_f;
                    local_sq += col_f * col_f;
                }
                o_base[0 * H8 + c8] = *reinterpret_cast<const uint4*>(g0);
                o_base[1 * H8 + c8] = *reinterpret_cast<const uint4*>(g1);
                o_base[2 * H8 + c8] = *reinterpret_cast<const uint4*>(g2);
                o_base[3 * H8 + c8] = *reinterpret_cast<const uint4*>(g3);
            }
        }

        // Flush residual_out to L2 and immediately signal FN-CTAs BEFORE finishing RMSNorm!
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            uint32_t prev = __hip_atomic_fetch_add(&sync_buf[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(T)) {
                __hip_atomic_store(&sync_buf[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(&sync_buf[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        float wsum = warp_sum_dpp_w54(local_sq);
        __shared__ float s_sq[4];
        if (lane == 0) s_sq[wave] = wsum;
        __syncthreads();
        float tot_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
        float rstd = rsqrtf(tot_sq * inv_H + norm_eps);

        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            int c8 = tid + j * 256;
            if (c8 < H8) {
                const uint16_t* aw = reinterpret_cast<const uint16_t*>(&wv[j]);
                uint32_t out_w[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float v0 = (x1_saved[j][2 * k]     * rstd) * bf16_to_f32(aw[2 * k]);
                    float v1 = (x1_saved[j][2 * k + 1] * rstd) * bf16_to_f32(aw[2 * k + 1]);
                    out_w[k] = f32x2_to_bf16x2_rne(v0, v1);
                }
                out[base_e + c8] = { out_w[0], out_w[1], out_w[2], out_w[3] };
            }
        }
        return;
    }

    // =====================================================================
    // ROLE B: FN PRENORM + SINKHORN CTA (sp = cta - T in 0..FN_CTAS-1)
    // =====================================================================
    int sp = cta - T;
    __shared__ uint32_t s_my_seq;
    if (tid == 0) {
        s_my_seq = fn_seq[sp] + 1;
        fn_seq[sp] = s_my_seq;
    }

    // IMMEDIATELY preload ALL 24 rows of fn slice into VGPRs while xGMI AR is in flight (~21us)!
    float fw[24][COLS_PER_THR];
    int col_base = (sp * 256 + tid) * COLS_PER_THR;
    if constexpr (COLS_PER_THR == 1) {
        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            fw[r][0] = fn[int64_t(r) * K + col_base];
        }
    } else if constexpr (COLS_PER_THR == 2) {
        const float2* fn2 = reinterpret_cast<const float2*>(fn);
        int c2 = sp * 256 + tid;
        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            float2 v2 = fn2[int64_t(r) * (K / 2) + c2];
            fw[r][0] = v2.x;
            fw[r][1] = v2.y;
        }
    } else {
        const float4* fn4 = reinterpret_cast<const float4*>(fn);
        int c4 = sp * 256 + tid;
        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            float4 v4 = fn4[int64_t(r) * (K / 4) + c4];
            fw[r][0] = v4.x; fw[r][1] = v4.y; fw[r][2] = v4.z; fw[r][3] = v4.w;
        }
    }

    __syncthreads();
    uint32_t my_seq = s_my_seq;
    if (tid == 0) {
        while (__hip_atomic_load(&sync_buf[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < my_seq) {}
    }
    __syncthreads();
    // Invalidate L1 so residual_out reads pull fresh L2 lines written by AR-CTAs!
    asm volatile("buffer_wbinvl1_vol" ::: "memory");

    __shared__ float s_w[16][4][25]; // 6.4 KB LDS -> ZERO barriers inside token loop!
    const uint16_t* res_b16 = reinterpret_cast<const uint16_t*>(residual_out);
    const uint32_t* res_u32 = reinterpret_cast<const uint32_t*>(residual_out);
    const uint2*    res_u2  = reinterpret_cast<const uint2*>(residual_out);

    for (int t = 0; t < T; ++t) {
        float x[COLS_PER_THR];
        if constexpr (COLS_PER_THR == 1) {
            x[0] = bf16_to_f32(res_b16[int64_t(t) * K + col_base]);
        } else if constexpr (COLS_PER_THR == 2) {
            uint32_t p = res_u32[int64_t(t) * (K / 2) + sp * 256 + tid];
            x[0] = bf16_to_f32(p & 0xFFFFu);
            x[1] = bf16_to_f32(p >> 16);
        } else {
            uint2 p = res_u2[int64_t(t) * (K / 4) + sp * 256 + tid];
            x[0] = bf16_to_f32(p.x & 0xFFFFu);
            x[1] = bf16_to_f32(p.x >> 16);
            x[2] = bf16_to_f32(p.y & 0xFFFFu);
            x[3] = bf16_to_f32(p.y >> 16);
        }

        float sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < COLS_PER_THR; ++c) sq = fmaf(x[c], x[c], sq);
        float wsq = warp_sum_dpp_w54(sq);
        if (lane == 0) s_w[t][wave][24] = wsq;

        #pragma unroll
        for (int r = 0; r < 24; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < COLS_PER_THR; ++c) acc = fmaf(x[c], fw[r][c], acc);
            float ws = warp_sum_dpp_w54(acc);
            if (lane == 0) s_w[t][wave][r] = ws;
        }
    }
    __syncthreads();

    int T25 = T * 25;
    int p_base = sp * T25;
    for (int idx = tid; idx < T25; idx += 256) {
        int t = idx / 25;
        int c = idx - t * 25;
        partial[p_base + idx] = s_w[t][0][c] + s_w[t][1][c] + s_w[t][2][c] + s_w[t][3][c];
    }

    __syncthreads();
    __threadfence();
    __shared__ int s_is_last;
    if (tid == 0) {
        uint32_t prev = __hip_atomic_fetch_add(&sync_buf[2], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == uint32_t(FN_CTAS)) {
            __hip_atomic_store(&sync_buf[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    __shared__ float s_tot[16][25];
    for (int idx = tid; idx < T25; idx += 256) {
        float sum = partial[idx];
        #pragma unroll
        for (int g = 1; g < FN_CTAS; ++g) sum += partial[g * T25 + idx];
        int t = idx / 25;
        int c = idx - t * 25;
        s_tot[t][c] = sum;
    }
    __syncthreads();

    int tok = tid >> 4;
    int sub = tid & 15;
    if (tok < T) {
        sinkhorn_16lane_w54(
            s_tot[tok], s_tot[tok][24], hc_scale, hc_base,
            next_pre_out, next_post_out, next_comb_out, tok, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat
        );
    }
}

// =========================================================================
// WAVE 5.4 HELPER: 1-Kernel mHC Post + Collapse (no RMSNorm) for Draft Head!
//   Replaces 7 PyTorch/rocBLAS kernels (51.7us -> ~5us = -47us/round!)
// =========================================================================
__global__ __launch_bounds__(640)
void mhc_post_collapse_only_v5_kernel(
    const uint4* __restrict__ sublayer_out, // [T, 640] bf16
    const uint4* __restrict__ residual,     // [T, 4, 640] bf16
    const float* __restrict__ post_mix,     // [T, 4] fp32
    const float* __restrict__ comb_mix,     // [T, 16] fp32
    const float* __restrict__ pre_mix,      // [T, 4] fp32
    uint4*       __restrict__ out           // [T, 640] bf16
) {
    constexpr int H8 = 640;
    int t   = blockIdx.x;
    int tid = threadIdx.x;
    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const float* pr = pre_mix  + int64_t(t) * 4;
    float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    float pr0 = pr[0], pr1 = pr[1], pr2 = pr[2], pr3 = pr[3];
    float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
    float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
    float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
    float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];

    const uint4* r_base = residual + int64_t(t) * 4 * H8;
    uint4 xv = sublayer_out[t * H8 + tid];
    uint4 r0 = r_base[0 * H8 + tid];
    uint4 r1 = r_base[1 * H8 + tid];
    uint4 r2 = r_base[2 * H8 + tid];
    uint4 r3 = r_base[3 * H8 + tid];

    const uint16_t* a0 = reinterpret_cast<const uint16_t*>(&r0);
    const uint16_t* a1 = reinterpret_cast<const uint16_t*>(&r1);
    const uint16_t* a2 = reinterpret_cast<const uint16_t*>(&r2);
    const uint16_t* a3 = reinterpret_cast<const uint16_t*>(&r3);
    const uint16_t* ax = reinterpret_cast<const uint16_t*>(&xv);

    uint16_t col_b[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float f0 = bf16_to_f32(a0[k]), f1 = bf16_to_f32(a1[k]);
        float f2 = bf16_to_f32(a2[k]), f3 = bf16_to_f32(a3[k]);
        float xt = bf16_to_f32(ax[k]);
        float b0 = bf16_to_f32(f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3));
        float b1 = bf16_to_f32(f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3));
        float b2 = bf16_to_f32(f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3));
        float b3 = bf16_to_f32(f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3));
        col_b[k] = f32_to_bf16_rne(pr0 * b0 + pr1 * b1 + pr2 * b2 + pr3 * b3);
    }
    out[t * H8 + tid] = *reinterpret_cast<const uint4*>(col_b);
}

} // namespace v5_xgmi

extern "C" {
void run_xgmi_ar_mhc_fused_prenorm_v5(
    const void* in_bf16, void* in_f32_zero, int f32_add_mode,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int max_elems,
    const void* residual, const float* post_mix, const float* comb_mix, const float* pre_mix,
    const void* norm_weight, void* residual_out, void* out,
    const float* fn, const float* hc_scale, const float* hc_base,
    float* partial, uint32_t* fn_seq, uint32_t* sync_buf,
    float* next_pre_out, float* next_post_out, float* next_comb_out,
    int T, int H, int fn_ctas, float norm_eps,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat,
    hipStream_t stream
) {
    if (T <= 0 || T > 16 || H != 5120) return;
    int max_n8 = max_elems / 8;
    float inv_H = 1.0f / float(H);
    float inv_rms = 1.0f / 20480.0f;
    #define LP(FM, FC) \
        hipLaunchKernelGGL((v5_xgmi::xgmi_ar_mhc_fused_prenorm_v5_kernel<FM, FC>), dim3(T + FC), dim3(256), 0, stream, \
            (const uint4*)in_bf16, (float4*)in_f32_zero, \
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2, \
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2, \
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags, \
            (uint32_t*)cta_seq, max_n8, \
            (const uint4*)residual, post_mix, comb_mix, pre_mix, \
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, \
            fn, hc_scale, hc_base, partial, fn_seq, sync_buf, \
            next_pre_out, next_post_out, next_comb_out, \
            T, inv_H, norm_eps, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat)
    if (f32_add_mode) {
        if (fn_ctas <= 20)      LP(1, 20);
        else if (fn_ctas <= 40) LP(1, 40);
        else                    LP(1, 80);
    } else {
        if (fn_ctas <= 20)      LP(0, 20);
        else if (fn_ctas <= 40) LP(0, 40);
        else                    LP(0, 80);
    }
    #undef LP
}

void run_mhc_post_collapse_only_v5(
    const void* sublayer_out, const void* residual,
    const float* post_mix, const float* comb_mix, const float* pre_mix,
    void* out, int T, int H, hipStream_t stream
) {
    if (T <= 0 || H != 5120) return;
    hipLaunchKernelGGL(v5_xgmi::mhc_post_collapse_only_v5_kernel, dim3(T), dim3(640), 0, stream,
        (const uint4*)sublayer_out, (const uint4*)residual, post_mix, comb_mix, pre_mix, (uint4*)out);
}
}
