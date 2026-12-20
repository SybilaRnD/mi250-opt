#include <hip/hip_runtime.h>
#include <cstdint>

// =========================================================================
// WAVE 8 DUAL-LINK TWISTED-HYPERCUBE xGMI ALLREDUCE (MI250 8-GCD)
//   Exploits BOTH inter-package xGMI links (p1 = r^2, p2 = {6,5,4,7,2,1,0,3}[r])
//   SIMULTANEOUSLY + Rabenseifner Reduce-Scatter / All-Gather (2.67x less inter-pkg bytes!)
//   1. xgmi_ar_duallink_v8_kernel<NUM_CTAS>:
//      3-hop Dual-Link Recursive Doubling (Tree A: p0->p1->p2, Tree B: p0->p2->p1).
//      ZERO extra barriers, 2x inter-package bandwidth!
//   2. xgmi_ar_rabenseifner_v8_kernel<NUM_CTAS>:
//      6-hop Dual-Link Rabenseifner RS+AG on the exact 2x2 inter-pkg torus
//      (b0=r&1, y=(r>>2)&1, x={0,0,1,1,1,0,0,1}[r]):
//      2.67x less inter-pkg bytes x 2x dual-link concurrency = up to 5.3x inter-pkg BW!
// =========================================================================

namespace v8_xgmi {

constexpr int MAX_CTAS = 32;
constexpr int NSLOTS_3 = 8; // 8 slots x 3 hops = 24
constexpr int NSLOTS_6 = 4; // 4 slots x 6 hops = 24 (EXACT SAME flag region size!)

__constant__ int C_X[8] = {0, 0, 1, 1, 1, 0, 0, 1}; // flipped by p1, preserved by p2
__constant__ int C_Y[8] = {0, 0, 0, 0, 1, 1, 1, 1}; // flipped by p2, preserved by p1

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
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

// =========================================================================
// 1. 3-Hop Dual-Link Recursive Doubling (Tree A: p0->p1->p2, Tree B: p0->p2->p1)
// =========================================================================
template<int NUM_CTAS>
__global__ __launch_bounds__(256)
void xgmi_ar_duallink_v8_kernel(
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
    constexpr int HALF = NUM_CTAS / 2;
    constexpr int REG_U = 12;
    int cta = blockIdx.x;
    int tid = threadIdx.x;
    bool tree_b = (cta >= HALF);

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = cta_seq[cta] + 1;
        cta_seq[cta] = s_seq;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    int slot = seq & (NSLOTS_3 - 1);
    int off_slot = slot * max_n8;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + cta;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + cta;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + cta;

    int chunk = (n8 + NUM_CTAS - 1) / NUM_CTAS;
    int start = cta * chunk;
    int end = start + chunk;
    if (end > n8) end = n8;

    // Select hop1 / hop2 peer pointers based on Tree A vs Tree B!
    uint4*    h1_peer_b  = tree_b ? peer2_b2    : peer1_b1;
    uint4*    h1_loc_b   = tree_b ? local_b2    : local_b1;
    uint32_t* h1_peer_fl = tree_b ? peer2_flags : peer1_flags;
    uint4*    h2_peer_b  = tree_b ? peer1_b1    : peer2_b2;
    uint4*    h2_loc_b   = tree_b ? local_b1    : local_b2;
    uint32_t* h2_peer_fl = tree_b ? peer1_flags : peer2_flags;

    // Hop 0: intra-package p0 (200 GB/s)
    uint4 r[REG_U];
    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            r[k] = in_ptr[idx];
            peer0_b0[off_slot + idx] = r[k];
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        peer0_b0[off_slot + idx] = in_ptr[idx];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Hop 1: Tree A pushes p1 while Tree B pushes p2 simultaneously!
    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            r[k] = add_bf16x8(r[k], local_b0[off_slot + idx]);
            h1_peer_b[off_slot + idx] = r[k];
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        uint4 v = add_bf16x8(in_ptr[idx], local_b0[off_slot + idx]);
        h1_peer_b[off_slot + idx] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h1_peer_fl[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Hop 2: Tree A pushes p2 while Tree B pushes p1 simultaneously!
    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            r[k] = add_bf16x8(r[k], h1_loc_b[off_slot + idx]);
            h2_peer_b[off_slot + idx] = r[k];
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        uint4 v = add_bf16x8(add_bf16x8(in_ptr[idx], local_b0[off_slot + idx]), h1_loc_b[off_slot + idx]);
        h2_peer_b[off_slot + idx] = v;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h2_peer_fl[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < REG_U; ++k) {
        int idx = start + k * 256 + tid;
        if (idx < end) {
            out_ptr[idx] = add_bf16x8(r[k], h2_loc_b[off_slot + idx]);
        }
    }
    for (int idx = start + REG_U * 256 + tid; idx < end; idx += 256) {
        uint4 v = add_bf16x8(add_bf16x8(in_ptr[idx], local_b0[off_slot + idx]), h1_loc_b[off_slot + idx]);
        out_ptr[idx] = add_bf16x8(v, h2_loc_b[off_slot + idx]);
    }
}

// =========================================================================
// 2. 6-Hop Dual-Link Twisted-Hypercube Rabenseifner (RS + AG)
//    Splits each CTA slice [start, end) into 8 equal sub-chunks q=(q_b0, q_y, q_x).
//    - Uses NSLOTS_6=4 slots x 6 hops = 24 flags/CTA (fits existing flag buffer!).
//    - local_b1 / local_b2 have 2*max_n8 uint4s/slot -> RS uses +0, AG uses +max_n8 (0 WAR!).
//    - local_b0 has max_n8 uint4s/slot -> RS Hop0 writes q_b0=(b0^1) (half), AG Hop5 writes q_b0=b0 (other half!) -> 0 WAR!
// =========================================================================
template<int NUM_CTAS>
__global__ __launch_bounds__(256)
void xgmi_ar_rabenseifner_v8_kernel(
    const uint4* __restrict__ in_ptr,
    uint4*       __restrict__ out_ptr,
    uint4*       __restrict__ local_b0,   // [4, max_n8] uint4 (uses first 4 slots of 8!)
    uint4*       __restrict__ local_b1,   // [4, 2*max_n8] uint4 (RS at +0, AG at +max_n8!)
    uint4*       __restrict__ local_b2,   // [4, 2*max_n8] uint4 (RS at +0, AG at +max_n8!)
    uint4*       __restrict__ peer0_b0,
    uint4*       __restrict__ peer1_b1,
    uint4*       __restrict__ peer2_b2,
    uint32_t*    __restrict__ local_flags,
    uint32_t*    __restrict__ peer0_flags,
    uint32_t*    __restrict__ peer1_flags,
    uint32_t*    __restrict__ peer2_flags,
    uint32_t*    __restrict__ cta_seq,
    int n8, int max_n8, int rank
) {
    constexpr int HALF = NUM_CTAS / 2;
    int cta = blockIdx.x;
    int tid = threadIdx.x;
    bool tree_b = (cta >= HALF);

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = cta_seq[cta] + 1;
        cta_seq[cta] = s_seq;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    int slot = seq & (NSLOTS_6 - 1);
    int off0 = slot * max_n8;
    int off12_rs = (slot * 2 + 0) * max_n8;
    int off12_ag = (slot * 2 + 1) * max_n8;

    int f0 = (slot * 6 + 0) * MAX_CTAS + cta;
    int f1 = (slot * 6 + 1) * MAX_CTAS + cta;
    int f2 = (slot * 6 + 2) * MAX_CTAS + cta;
    int f3 = (slot * 6 + 3) * MAX_CTAS + cta;
    int f4 = (slot * 6 + 4) * MAX_CTAS + cta;
    int f5 = (slot * 6 + 5) * MAX_CTAS + cta;

    int chunk = (n8 + NUM_CTAS - 1) / NUM_CTAS;
    int start = cta * chunk;
    int end = start + chunk;
    if (end > n8) end = n8;
    int len = end - start;
    if (len <= 0) return;

    // 8 sub-chunk boundaries inside [start, end):
    int bo[9];
    #pragma unroll
    for (int q = 0; q <= 8; ++q) {
        bo[q] = start + (len * q) / 8;
    }

    int b0 = rank & 1;
    int x  = C_X[rank];
    int y  = C_Y[rank];

    // Tree A: hop1=p1 (bit a=x), hop2=p2 (bit b=y)
    // Tree B: hop1=p2 (bit a=y), hop2=p1 (bit b=x)
    uint4*    h1_pb = tree_b ? peer2_b2    : peer1_b1;
    uint4*    h1_lb = tree_b ? local_b2    : local_b1;
    uint32_t* h1_pf = tree_b ? peer2_flags : peer1_flags;
    uint4*    h2_pb = tree_b ? peer1_b1    : peer2_b2;
    uint4*    h2_lb = tree_b ? local_b1    : local_b2;
    uint32_t* h2_pf = tree_b ? peer1_flags : peer2_flags;

    // Map (b0, a, b) -> sub-chunk index q in 0..7!
    // Tree A: q = (b0<<2) | (b<<1) | a  (where a=x, b=y)
    // Tree B: q = (b0<<2) | (a<<1) | b  (where a=y, b=x)
    auto q_id = [&](int qb0, int qa, int qb) -> int {
        return tree_b ? ((qb0 << 2) | (qa << 1) | qb)
                      : ((qb0 << 2) | (qb << 1) | qa);
    };
    int my_a = tree_b ? y : x;
    int my_b = tree_b ? x : y;

    // ---- RS HOP 0 (p0, intra-pkg 200 GB/s): send other half (b0^1) = 4 contiguous chunks! ----
    int s0_lo = bo[(b0 ^ 1) * 4];
    int s0_hi = bo[(b0 ^ 1) * 4 + 4];
    for (int i = s0_lo + tid; i < s0_hi; i += 256) {
        peer0_b0[off0 + i] = in_ptr[i];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // ---- RS HOP 1 (h1: p1 for Tree A, p2 for Tree B): send 2 chunks with (b0, my_a^1, {0,1})! ----
    // Also reduce & save our 2 kept chunks (b0, my_a, {0,1}) into local_b0[off0 + i] or scratch?
    // Even better: store our reduced 2 kept chunks in out_ptr[i] (free scratch until AG overwrites/keeps it!)
    for (int qb = 0; qb < 2; ++qb) {
        int qs = q_id(b0, my_a ^ 1, qb);
        for (int i = bo[qs] + tid; i < bo[qs + 1]; i += 256) {
            h1_pb[off12_rs + i] = add_bf16x8(in_ptr[i], local_b0[off0 + i]);
        }
    }
    // Signal h1 IMMEDIATELY before reducing our own kept chunks (overlaps h1 xGMI transfer!)
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h1_pf[f1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (int qb = 0; qb < 2; ++qb) {
        int qk = q_id(b0, my_a, qb);
        for (int i = bo[qk] + tid; i < bo[qk + 1]; i += 256) {
            out_ptr[i] = add_bf16x8(in_ptr[i], local_b0[off0 + i]);
        }
    }
    if (tid == 0) {
        while (__hip_atomic_load(&local_flags[f1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // ---- RS HOP 2 (h2: p2 for Tree A, p1 for Tree B): send 1 chunk (b0, my_a, my_b^1)! ----
    int qs2 = q_id(b0, my_a, my_b ^ 1);
    for (int i = bo[qs2] + tid; i < bo[qs2 + 1]; i += 256) {
        h2_pb[off12_rs + i] = add_bf16x8(out_ptr[i], h1_lb[off12_rs + i]);
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h2_pf[f2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    // Reduce our owned 1/8 chunk (b0, my_a, my_b) with h1_lb while h2 is in flight!
    int q_own = q_id(b0, my_a, my_b);
    for (int i = bo[q_own] + tid; i < bo[q_own + 1]; i += 256) {
        out_ptr[i] = add_bf16x8(out_ptr[i], h1_lb[off12_rs + i]);
    }
    if (tid == 0) {
        while (__hip_atomic_load(&local_flags[f2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // ---- AG HOP 3 (h2): finalize owned 1/8 chunk, write to out_ptr & push to h2_pb[off12_ag]! ----
    for (int i = bo[q_own] + tid; i < bo[q_own + 1]; i += 256) {
        uint4 fin = add_bf16x8(out_ptr[i], h2_lb[off12_rs + i]);
        out_ptr[i] = fin;
        h2_pb[off12_ag + i] = fin;
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h2_pf[f3], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f3], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // ---- AG HOP 4 (h1): copy received (b0, my_a, my_b^1) to out_ptr & push BOTH (2 chunks) to h1_pb[off12_ag]! ----
    for (int i = bo[qs2] + tid; i < bo[qs2 + 1]; i += 256) {
        uint4 v = h2_lb[off12_ag + i];
        out_ptr[i] = v;
        h1_pb[off12_ag + i] = v;
    }
    for (int i = bo[q_own] + tid; i < bo[q_own + 1]; i += 256) {
        h1_pb[off12_ag + i] = out_ptr[i];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h1_pf[f4], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f4], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // ---- AG HOP 5 (p0, intra-pkg 200 GB/s): copy 2 chunks from h1_lb[off12_ag] & push ALL 4 chunks (b0) to peer0_b0! ----
    // Safe: Hop 0 wrote to peer0_b0 at q_b0=(b0^1) (i.e. partner's b0), Hop 5 writes to peer0_b0 at q_b0=b0 (disjoint half!)
    for (int qb = 0; qb < 2; ++qb) {
        int qr = q_id(b0, my_a ^ 1, qb);
        for (int i = bo[qr] + tid; i < bo[qr + 1]; i += 256) {
            uint4 v = h1_lb[off12_ag + i];
            out_ptr[i] = v;
            peer0_b0[off0 + i] = v;
        }
    }
    for (int qb = 0; qb < 2; ++qb) {
        int qk = q_id(b0, my_a, qb);
        for (int i = bo[qk] + tid; i < bo[qk + 1]; i += 256) {
            peer0_b0[off0 + i] = out_ptr[i];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f5], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f5], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    // Final copy of partner's 4 chunks (b0^1) from local_b0 to out_ptr!
    for (int i = s0_lo + tid; i < s0_hi; i += 256) {
        out_ptr[i] = local_b0[off0 + i];
    }
}

} // namespace v8_xgmi

extern "C" {
void run_xgmi_ar_duallink_v8(
    const void* in_ptr, void* out_ptr,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int n_elems, int max_elems, int num_ctas, hipStream_t stream
) {
    int n8 = n_elems / 8;
    int max_n8 = max_elems / 8;
    if (num_ctas <= 8) {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_duallink_v8_kernel<8>), dim3(8), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else if (num_ctas <= 16) {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_duallink_v8_kernel<16>), dim3(16), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_duallink_v8_kernel<32>), dim3(32), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    }
}

void run_xgmi_ar_rabenseifner_v8(
    const void* in_ptr, void* out_ptr,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int n_elems, int max_elems, int rank, int num_ctas, hipStream_t stream
) {
    int n8 = n_elems / 8;
    int max_n8 = max_elems / 8;
    if (num_ctas <= 8) {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_rabenseifner_v8_kernel<8>), dim3(8), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8, rank);
    } else if (num_ctas <= 16) {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_rabenseifner_v8_kernel<16>), dim3(16), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8, rank);
    } else {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_rabenseifner_v8_kernel<32>), dim3(32), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8, rank);
    }
}
}

namespace v8_xgmi {
__device__ __forceinline__ uint16_t f32_to_bf16_rne_v8(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float warp_sum_v8(float v) {
    v += __shfl_xor(v, 32);
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

template<int F32_ADD_MODE>
__global__ __launch_bounds__(640)
void xgmi_ar_mhc_fused_duallink_v8_kernel(
    const uint4* __restrict__ in_bf16,
    float4*      __restrict__ in_f32_zero,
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
    const uint4* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ pre_mix,
    const uint4* __restrict__ norm_weight,
    uint4*       __restrict__ residual_out,
    uint4*       __restrict__ out,
    float inv_H, float norm_eps
) {
    constexpr int H8 = 640;
    constexpr int NWAVES = 10;
    int t    = blockIdx.x;
    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;
    bool tree_b = (t & 1) != 0;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = cta_seq[t] + 1;
        cta_seq[t] = s_seq;
    }
    __syncthreads();
    uint32_t seq = s_seq;
    int slot = seq & (NSLOTS_3 - 1);
    int off_slot = slot * max_n8;
    int elem_idx = t * H8 + tid;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + t;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + t;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + t;

    uint4*    h1_pb = tree_b ? peer2_b2    : peer1_b1;
    uint4*    h1_lb = tree_b ? local_b2    : local_b1;
    uint32_t* h1_pf = tree_b ? peer2_flags : peer1_flags;
    uint4*    h2_pb = tree_b ? peer1_b1    : peer2_b2;
    uint4*    h2_lb = tree_b ? local_b1    : local_b2;
    uint32_t* h2_pf = tree_b ? peer1_flags : peer2_flags;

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

    v = add_bf16x8(v, local_b0[off_slot + elem_idx]);
    h1_pb[off_slot + elem_idx] = v;
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h1_pf[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    v = add_bf16x8(v, h1_lb[off_slot + elem_idx]);
    h2_pb[off_slot + elem_idx] = v;
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&h2_pf[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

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

    uint4 xv = add_bf16x8(v, h2_lb[off_slot + elem_idx]);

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
        uint16_t b0 = f32_to_bf16_rne_v8(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
        uint16_t b1 = f32_to_bf16_rne_v8(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
        uint16_t b2 = f32_to_bf16_rne_v8(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
        uint16_t b3 = f32_to_bf16_rne_v8(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
        g0[k] = b0; g1[k] = b1; g2[k] = b2; g3[k] = b3;
        float col = pr0 * bf16_to_f32(b0) + pr1 * bf16_to_f32(b1) + pr2 * bf16_to_f32(b2) + pr3 * bf16_to_f32(b3);
        float col_f = bf16_to_f32(f32_to_bf16_rne_v8(col));
        x1_saved[k] = col_f;
        local_sq += col_f * col_f;
    }

    uint4* o_base = residual_out + int64_t(t) * 4 * H8;
    o_base[0 * H8 + tid] = *reinterpret_cast<const uint4*>(g0);
    o_base[1 * H8 + tid] = *reinterpret_cast<const uint4*>(g1);
    o_base[2 * H8 + tid] = *reinterpret_cast<const uint4*>(g2);
    o_base[3 * H8 + tid] = *reinterpret_cast<const uint4*>(g3);

    float wsum = warp_sum_v8(local_sq);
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
} // namespace v8_xgmi

extern "C" {
void run_xgmi_ar_mhc_fused_duallink_v8(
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
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_mhc_fused_duallink_v8_kernel<1>), dim3(T), dim3(640), 0, stream,
            (const uint4*)in_bf16, (float4*)in_f32_zero,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, max_n8,
            (const uint4*)residual, post_mix, comb_mix, pre_mix,
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, inv_H, norm_eps);
    } else {
        hipLaunchKernelGGL((v8_xgmi::xgmi_ar_mhc_fused_duallink_v8_kernel<0>), dim3(T), dim3(640), 0, stream,
            (const uint4*)in_bf16, nullptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, max_n8,
            (const uint4*)residual, post_mix, comb_mix, pre_mix,
            (const uint4*)norm_weight, (uint4*)residual_out, (uint4*)out, inv_H, norm_eps);
    }
}
}
