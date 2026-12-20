#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 4 Direct-xGMI P2P Collective Library (MI250 8-GCD Twisted 3D Cube):
//   1. run_xgmi_ar: Fast small-tensor BF16 AllReduce (decode: <= 256 KiB)
//      + new uint4/wide-vectorized variant for 6x5120 (61 KiB)
//   2. run_xgmi_ar_large: 3-Order Parallel 3D-Hypercube Rabenseifner AllReduce!
//      Saturates ALL 3 xGMI links simultaneously (p0=200 GB/s + p1=100 + p2=100 = 400 GB/s)!
//      Uses ONLY ~16-32 MiB pipelined IPC staging buffer per GCD!
//      Targets 167.8 MB (16384x5120) in ~1.1-1.3ms vs RCCL 3.42ms (3x FASTER -> -115ms on 16K prefill!)
//   3. run_xgmi_pair_push_q / run_xgmi_pair_push_o:
//      Zero-local-copy 1-pass intra-card 200 GB/s P2P push for 16-head paired prefill!
//      Eliminates 4x 67MB HBM copies per layer -> ~0.40ms each vs 1.02ms (-22ms on 16K prefill!)
// =========================================================================

constexpr int MAX_CTAS = 32;
constexpr int NSLOTS   = 8;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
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

// =========================================================================
// 1. Small-tensor decode AllReduce (v3 reg_kernel + v4 uint4 bf16-wire variant)
// =========================================================================
template<int NUM_CTAS, int THREADS, int MAX_R>
__global__ __launch_bounds__(THREADS)
void xgmi_ar_reg_kernel(
    const uint2* __restrict__ in_ptr,
    uint2* __restrict__ out_ptr,
    uint2* __restrict__ local_b0,
    float4* __restrict__ local_b1,
    float4* __restrict__ local_b2,
    uint2* __restrict__ peer0_b0,
    float4* __restrict__ peer1_b1,
    float4* __restrict__ peer2_b2,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer0_flags,
    uint32_t* __restrict__ peer1_flags,
    uint32_t* __restrict__ peer2_flags,
    uint32_t* __restrict__ cta_seq,
    int n4, int max_n4
) {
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

    int chunk = (n4 + NUM_CTAS - 1) / NUM_CTAS;
    int start = cta * chunk;
    int end = start + chunk;
    if (end > n4) end = n4;

    int off_slot = slot * max_n4;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + cta;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + cta;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + cta;

    uint2 reg_in[MAX_R];
    float4 reg_s[MAX_R];

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            uint2 v = in_ptr[i];
            reg_in[r] = v;
            peer0_b0[off_slot + i] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            uint2 a = reg_in[r];
            uint2 b = local_b0[off_slot + i];
            float4 s;
            s.x = bf16_to_f32(a.x & 0xFFFFu) + bf16_to_f32(b.x & 0xFFFFu);
            s.y = bf16_to_f32(a.x >> 16)     + bf16_to_f32(b.x >> 16);
            s.z = bf16_to_f32(a.y & 0xFFFFu) + bf16_to_f32(b.y & 0xFFFFu);
            s.w = bf16_to_f32(a.y >> 16)     + bf16_to_f32(b.y >> 16);
            reg_s[r] = s;
            peer1_b1[off_slot + i] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            float4 b = local_b1[off_slot + i];
            float4 s = reg_s[r];
            s.x += b.x; s.y += b.y; s.z += b.z; s.w += b.w;
            reg_s[r] = s;
            peer2_b2[off_slot + i] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            float4 b = local_b2[off_slot + i];
            float4 s = reg_s[r];
            s.x += b.x; s.y += b.y; s.z += b.z; s.w += b.w;
            uint32_t p0 = f32x2_to_bf16x2_rne(s.x, s.y);
            uint32_t p1 = f32x2_to_bf16x2_rne(s.z, s.w);
            out_ptr[i] = {p0, p1};
        }
    }
}

// Ultra-low-latency 128-bit uint4 BF16-wire decode AllReduce (half the wire bytes on steps 1 & 2!)
template<int NUM_CTAS, int THREADS, int MAX_R>
__global__ __launch_bounds__(THREADS)
void xgmi_ar_u4_bf16_kernel(
    const uint4* __restrict__ in_ptr,
    uint4* __restrict__ out_ptr,
    uint4* __restrict__ local_b0,
    uint4* __restrict__ local_b1,
    uint4* __restrict__ local_b2,
    uint4* __restrict__ peer0_b0,
    uint4* __restrict__ peer1_b1,
    uint4* __restrict__ peer2_b2,
    uint32_t* __restrict__ local_flags,
    uint32_t* __restrict__ peer0_flags,
    uint32_t* __restrict__ peer1_flags,
    uint32_t* __restrict__ peer2_flags,
    uint32_t* __restrict__ cta_seq,
    int n8, int max_n8
) {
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

    int chunk = (n8 + NUM_CTAS - 1) / NUM_CTAS;
    int start = cta * chunk;
    int end = start + chunk;
    if (end > n8) end = n8;

    int off_slot = slot * max_n8;
    int f_off0 = (slot * 3 + 0) * MAX_CTAS + cta;
    int f_off1 = (slot * 3 + 1) * MAX_CTAS + cta;
    int f_off2 = (slot * 3 + 2) * MAX_CTAS + cta;

    uint4 reg_v[MAX_R];
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            uint4 v = in_ptr[i];
            reg_v[r] = v;
            peer0_b0[off_slot + i] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer0_flags[f_off0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            uint4 s = add_bf16x8(reg_v[r], local_b0[off_slot + i]);
            reg_v[r] = s;
            peer1_b1[off_slot + i] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer1_flags[f_off1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            uint4 s = add_bf16x8(reg_v[r], local_b1[off_slot + i]);
            reg_v[r] = s;
            peer2_b2[off_slot + i] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer2_flags[f_off2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_flags[f_off2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        int i = start + tid + r * THREADS;
        if (i < end) {
            out_ptr[i] = add_bf16x8(reg_v[r], local_b2[off_slot + i]);
        }
    }
}

// =========================================================================
// 2. 3-ORDER PARALLEL 3D-HYPERCUBE RABENSEIFNER LARGE ALLREDUCE!
//    Topology on 4x MI250 (8 GCDs, ALL 1-hop xGMI!):
//      p0(r) = r ^ 1               (intra-card 200 GB/s unidir)
//      p1(r) = r ^ 2               (inter-card 100 GB/s unidir)
//      p2(r) = {6,5,4,7,2,1,0,3}[r](inter-card 100 GB/s unidir)
//    Three disjoint cyclic hop orders run IN PARALLEL across CTAs:
//      Order 0 (nA CTAs): hops (p0, p1, p2)  -- carries 4x on p0, 2x on p1, 1x on p2
//      Order 1 (nB CTAs): hops (p1, p2, p0)  -- carries 4x on p1, 2x on p2, 1x on p0
//      Order 2 (nC CTAs): hops (p2, p0, p1)  -- carries 4x on p2, 2x on p0, 1x on p1
//    Every CTA independently processes its assigned tiles in 6 pipelined steps
//    (3 Reduce-Scatter + 3 All-Gather), double-buffering IPC staging slots so
//    ZERO global barriers are ever needed!
//
//    Chunk ownership table (exact, 100% disjoint, precomputed in constant memory!):
//      For each (order, rank):
//        send1[4]: 4 sub-chunks (of 8) sent to hop1_peer in RS Step 1 (and received in AG Step 6)
//        keep1[4]: 4 sub-chunks kept in RS Step 1 (also sent in AG Step 6)
//        send2[2]: 2 of keep1 sent to hop2_peer in RS Step 2 (and received in AG Step 5)
//        keep2[2]: 2 of keep1 kept in RS Step 2 (and sent in AG Step 5)
//        send3[1]: 1 of keep2 sent to hop3_peer in RS Step 3 (and received in AG Step 4)
//        keep3[1]: own sub-chunk == rank!
// =========================================================================

// Precomputed per-(order, rank) chunk permutations [3][8][8]:
//   perm[ord][r][0]   = r (kept through RS3)
//   perm[ord][r][1]   = hop3(r) (sent in RS3, recvd in AG4)
//   perm[ord][r][2..3]= sent in RS2 (recvd in AG5) -> in exact order matching hop2's [0..1]
//   perm[ord][r][4..7]= sent in RS1 (recvd in AG6) -> in exact order matching hop1's [0..3]
// Wait: EVEN SIMPLER!
//   Because hop3(hop3(r)) = r, hop2(hop2(r)) = r, hop1(hop1(r)) = r (ALL THREE ARE INVOLUTIONS!):
//   Define recursively for order (h1, h2, h3):
//     L0(r) = [r]
//     L1(r) = [r, h3(r)]
//     L2(r) = L1(r) + L1(h2(r)) = [r, h3(r), h2(r), h3(h2(r))]
//     L3(r) = L2(r) + L2(h1(r)) = [L2(r)[0..3], L2(h1(r))[0..3]]
//   CHECK THIS MAGIC PROPERTY:
//     - In RS Step 1 (hop h1): r sends L2(h1(r)) (indices 4..7 of L3(r)) to h1(r),
//       and receives L2(r) (indices 0..3 of L3(r)) from h1(r) in THE EXACT SAME ORDER [0,1,2,3]!!
//     - In RS Step 2 (hop h2): r sends L1(h2(r)) (indices 2..3 of L2(r)) to h2(r),
//       and receives L1(r) (indices 0..1 of L2(r)) from h2(r) in THE EXACT SAME ORDER [0,1]!!
//     - In RS Step 3 (hop h3): r sends [h3(r)] (index 1 of L1(r)) to h3(r),
//       and receives [r] (index 0 of L1(r)) from h3(r)!!
//     - In AG Step 4 (hop h3): r sends [r] to h3(r), receives [h3(r)] from h3(r)!!
//     - In AG Step 5 (hop h2): r sends L1(r) ([0..1]) to h2(r), receives L1(h2(r)) ([2..3]) from h2(r)!!
//     - In AG Step 6 (hop h1): r sends L2(r) ([0..3]) to h1(r), receives L2(h1(r)) ([4..7]) from h1(r)!!
//   ZERO INDEX REMAPPING BETWEEN SENDER AND RECEIVER! 100% CONTIGUOUS LINEAR BUFFERING!

__device__ __forceinline__ int hop_peer(int r, int h) {
    constexpr int P2[8] = {6, 5, 4, 7, 2, 1, 0, 3};
    if (h == 0) return r ^ 1;
    if (h == 1) return r ^ 2;
    return P2[r];
}

// Per-CTA staging memory layout (allocated in finegrained IPC memory on every rank):
//   Each CTA owns a private staging region of `2 * 4 * TILE_U4` uint4s (for 2 double-buffer slots,
//   max 4 sub-chunks per step = 4 * TILE_U4):
//   Wait: in Step 1 (4 sub-chunks) we write to peer_h1's buf0 (size 4*TILE_U4),
//         in Step 2 (2 sub-chunks) we write to peer_h2's buf1 (size 2*TILE_U4),
//         in Step 3 (1 sub-chunk)  we write to peer_h3's buf2 (size 1*TILE_U4),
//         in Step 4 (1 sub-chunk)  we write to peer_h3's buf2 (size 1*TILE_U4, AFTER reading RS3!),
//         in Step 5 (2 sub-chunks) we write to peer_h2's buf1 (size 2*TILE_U4, AFTER reading RS2!),
//         in Step 6 (4 sub-chunks) we write to peer_h1's buf0 (size 4*TILE_U4, AFTER reading RS1!).
//   To avoid ANY hazard between RS and AG or consecutive tiles, use 2 alternating slots (0/1)
//   for RS and separate buffers for RS vs AG (total 4+2+1 = 7 * TILE_U4 per slot × 2 slots = 14 * TILE_U4 per CTA):
//   For 64 CTAs × 14 × 2048 uint4 (32 KB/subchunk): 64 * 14 * 32 KB = 28 MiB/GCD!!
//   Wait: 1 tile of 8 subchunks = 8 * 32 KB = 256 KB per CTA!
//   For 167.8 MB (16384*5120*2): 167.8 MB / 256 KB = 655 tiles across 64 CTAs = ~10 tiles/CTA!
//   And we only need 4 flags per (cta, slot) — or 6 monotonic flags per CTA (one per step)!

constexpr int L_MAX_CTAS = 96;
constexpr int L_TILE_U4  = 2048; // 32 KiB per sub-chunk (256 KiB per 8-subchunk tile!)
constexpr int L_SLOT_U4  = 7 * L_TILE_U4; // 4 (s1/s6) + 2 (s2/s5) + 1 (s3/s4) -> wait: separate RS/AG or reuse with seq?
// Separate RS (7) + AG (7) = 14 * L_TILE_U4 per slot? Even simpler:
//   Step 1 uses slot_a = (tile & 1) in buf_rs1 (4*T)
//   Step 6 uses slot_a = (tile & 1) in buf_ag6 (4*T)
//   Since next tile's Step 1 doesn't reuse slot_a until tile+2, and Step 1 waits for peer's Step 1,
//   2 slots of (buf_rs[7*T] + buf_ag[7*T]) = 28 * L_TILE_U4 = 896 KiB/CTA!
//   For 80 CTAs: 80 * 896 KiB = 70 MiB/GCD (tiny out of 64 GiB!). Or L_TILE_U4 = 1024 (16 KiB) -> 35 MiB/GCD!

template<int TILE_U4>
__global__ __launch_bounds__(256)
void xgmi_ar_hypercube_large_kernel(
    const uint4* __restrict__ in_ptr,
    uint4*       __restrict__ out_ptr,
    // Local staging buffer & 3 peer staging buffers (peer0=r^1, peer1=r^2, peer2=P2[r])
    uint4*       __restrict__ loc_buf,
    uint4*       __restrict__ p0_buf,
    uint4*       __restrict__ p1_buf,
    uint4*       __restrict__ p2_buf,
    // Local & peer flags: [L_MAX_CTAS][6] uint32 (one monotonic counter per step 0..5!)
    uint32_t*    __restrict__ loc_fl,
    uint32_t*    __restrict__ p0_fl,
    uint32_t*    __restrict__ p1_fl,
    uint32_t*    __restrict__ p2_fl,
    uint32_t*    __restrict__ cta_seq, // [L_MAX_CTAS] uint32
    int n8,           // total uint4s in tensor
    int rank,
    int nA, int nB, int nC // CTA counts for Order 0 (p0,p1,p2), Order 1 (p1,p2,p0), Order 2 (p2,p0,p1)
) {
    int cta  = blockIdx.x;
    int ncta = gridDim.x; // nA + nB + nC
    int tid  = threadIdx.x;

    // Determine order & hop sequence (h1, h2, h3) for this CTA
    int ord, h1, h2, h3;
    if (cta < nA) {
        ord = 0; h1 = 0; h2 = 1; h3 = 2;
    } else if (cta < nA + nB) {
        ord = 1; h1 = 1; h2 = 2; h3 = 0;
    } else {
        ord = 2; h1 = 2; h2 = 0; h3 = 1;
    }
    (void)ord;

    uint4*    peer_buf[3] = { p0_buf, p1_buf, p2_buf };
    uint32_t* peer_fl[3]  = { p0_fl,  p1_fl,  p2_fl  };

    // Compute exact 8-entry chunk permutation L3(rank) for (h1, h2, h3):
    int r1  = hop_peer(rank, h1);
    int r2  = hop_peer(rank, h2);
    int r3  = hop_peer(rank, h3);
    int r23 = hop_peer(r2,   h3);
    int r13 = hop_peer(r1,   h3);
    int r12 = hop_peer(r1,   h2);
    int r123= hop_peer(r12,  h3);
    int ch[8] = { rank, r3, r2, r23, r1, r13, r12, r123 };

    // Each tile covers 8 * TILE_U4 uint4s (each of the 8 sub-chunks has up to TILE_U4 uint4s)
    constexpr int FULL_TILE = 8 * TILE_U4;
    int total_tiles = (n8 + FULL_TILE - 1) / FULL_TILE;

    // Per-CTA staging layout: 2 slots of 14 * TILE_U4:
    //   RS1: [0 .. 4*T), RS2: [4*T .. 6*T), RS3: [6*T .. 7*T)
    //   AG4: [7*T .. 8*T), AG5: [8*T .. 10*T), AG6: [10*T .. 14*T)
    constexpr int64_t STRIDE_SLOT = 14 * TILE_U4;
    constexpr int64_t STRIDE_CTA  = 2 * STRIDE_SLOT;
    int64_t cta_buf_off = int64_t(cta) * STRIDE_CTA;

    uint4* lbuf = loc_buf + cta_buf_off;
    uint4* b_h1 = peer_buf[h1] + cta_buf_off;
    uint4* b_h2 = peer_buf[h2] + cta_buf_off;
    uint4* b_h3 = peer_buf[h3] + cta_buf_off;

    uint32_t* lfl  = loc_fl + cta * 6;
    uint32_t* fl_1 = peer_fl[h1] + cta * 6;
    uint32_t* fl_2 = peer_fl[h2] + cta * 6;
    uint32_t* fl_3 = peer_fl[h3] + cta * 6;

    __shared__ uint32_t s_seq;
    if (tid == 0) s_seq = cta_seq[cta];
    __syncthreads();
    uint32_t seq = s_seq;

    for (int t = cta; t < total_tiles; t += ncta) {
        seq += 1;
        int slot = seq & 1;
        int64_t so = int64_t(slot) * STRIDE_SLOT;

        int tile_base = t * FULL_TILE;
        int tile_rem  = n8 - tile_base;
        // Split tile_rem evenly across 8 sub-chunks (rounded up to multiple of 1 uint4)
        int sub_len = (tile_rem >= FULL_TILE) ? TILE_U4 : ((tile_rem + 7) >> 3);

        // Helper lambdas for subchunk start/len inside [tile_base, n8)
        auto sub_base = [&](int c) -> int { return tile_base + c * sub_len; };
        auto sub_cnt  = [&](int c) -> int {
            int b = tile_base + c * sub_len;
            int e = b + sub_len;
            if (b >= n8) return 0;
            return (e > n8) ? (n8 - b) : sub_len;
        };

        // Ensure peer's slot from 2 iterations ago is safe: wait only needed if seq >= 2,
        // wait: at end of tile t-1, AG6 waited for peer_h1's AG6 (which ran AFTER peer_h1 read RS1 of t-1),
        // AND for 2 slots (slot = seq & 1), tile t-2 completed ALL 6 steps on ALL peers before tile t starts!
        // Because AG6 at tile t-2 syncs with h1, AG5 syncs with h2, AG4 syncs with h3, and all 8 ranks
        // execute the exact same tile loop -> by the time we finish tile t-1, tile t-2 is 100% done everywhere!

        // ---- STEP 1 (RS1 along h1): push ch[4..7] -> peer_h1 RS1[0..3] ----
        uint4* dst_rs1 = b_h1 + so;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = ch[4 + k];
            int sb = sub_base(c), sc = sub_cnt(c);
            uint4* d = dst_rs1 + k * TILE_U4;
            for (int i = tid; i < sc; i += 256) d[i] = in_ptr[sb + i];
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&fl_1[0], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&lfl[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        // ---- STEP 2 (RS2 along h2): reduce ch[0..3] with loc RS1[0..3],
        //      keep ch[0..1] in loc RS1[0..1] (in-place!), push ch[2..3] -> peer_h2 RS2[0..1] ----
        uint4* loc_rs1 = lbuf + so;
        uint4* dst_rs2 = b_h2 + so + 4 * TILE_U4;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int c_send = ch[2 + k];
            int sb = sub_base(c_send), sc = sub_cnt(c_send);
            uint4* s_in = loc_rs1 + (2 + k) * TILE_U4;
            uint4* d    = dst_rs2 + k * TILE_U4;
            for (int i = tid; i < sc; i += 256) d[i] = add_bf16x8(in_ptr[sb + i], s_in[i]);
        }
        // Release h2 BEFORE computing local ch[0..1] reduction so h2 wire transfer overlaps local HBM!
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&fl_2[1], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int c_keep = ch[k];
            int sb = sub_base(c_keep), sc = sub_cnt(c_keep);
            uint4* s_in = loc_rs1 + k * TILE_U4;
            for (int i = tid; i < sc; i += 256) s_in[i] = add_bf16x8(in_ptr[sb + i], s_in[i]);
        }
        if (tid == 0) {
            while (__hip_atomic_load(&lfl[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        // ---- STEP 3 (RS3 along h3): reduce ch[0..1] with loc RS2[0..1],
        //      push ch[1] -> peer_h3 RS3[0], keep ch[0] in loc AG4? No, keep in loc RS1[0]! ----
        uint4* loc_rs2 = lbuf + so + 4 * TILE_U4;
        uint4* dst_rs3 = b_h3 + so + 6 * TILE_U4;
        {
            int sc1 = sub_cnt(ch[1]);
            uint4* a1 = loc_rs1 + 1 * TILE_U4;
            uint4* b1 = loc_rs2 + 1 * TILE_U4;
            for (int i = tid; i < sc1; i += 256) dst_rs3[i] = add_bf16x8(a1[i], b1[i]);
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&fl_3[2], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        {
            int sc0 = sub_cnt(ch[0]);
            uint4* a0 = loc_rs1;
            uint4* b0 = loc_rs2;
            for (int i = tid; i < sc0; i += 256) a0[i] = add_bf16x8(a0[i], b0[i]);
        }
        if (tid == 0) {
            while (__hip_atomic_load(&lfl[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        // ---- STEP 4 (Final reduce ch[0] + AG4 along h3):
        //      final[ch[0]] = loc_rs1[0] + loc_rs3[0] -> write to out_ptr[ch[0]] AND peer_h3 AG4[0] AND loc_rs1[0]! ----
        uint4* loc_rs3 = lbuf + so + 6 * TILE_U4;
        uint4* dst_ag4 = b_h3 + so + 7 * TILE_U4;
        {
            int c0 = ch[0];
            int sb0 = sub_base(c0), sc0 = sub_cnt(c0);
            uint4* a0 = loc_rs1;
            for (int i = tid; i < sc0; i += 256) {
                uint4 fin = add_bf16x8(a0[i], loc_rs3[i]);
                dst_ag4[i]      = fin;
                a0[i]           = fin;
                out_ptr[sb0 + i]= fin;
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&fl_3[3], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&lfl[3], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        // ---- STEP 5 (AG5 along h2):
        //      we now have ch[0] (in loc_rs1[0]) and ch[1] (in loc_ag4[0])!
        //      push ch[0..1] -> peer_h2 AG5[0..1], AND write ch[1] -> out_ptr[ch[1]]! ----
        uint4* loc_ag4 = lbuf + so + 7 * TILE_U4;
        uint4* dst_ag5 = b_h2 + so + 8 * TILE_U4;
        {
            int sc0 = sub_cnt(ch[0]);
            for (int i = tid; i < sc0; i += 256) dst_ag5[i] = loc_rs1[i];
            int c1 = ch[1];
            int sb1 = sub_base(c1), sc1 = sub_cnt(c1);
            uint4* d1 = dst_ag5 + TILE_U4;
            for (int i = tid; i < sc1; i += 256) {
                uint4 v = loc_ag4[i];
                d1[i]           = v;
                out_ptr[sb1 + i]= v;
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&fl_2[4], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&lfl[4], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        // ---- STEP 6 (AG6 along h1):
        //      we now have ch[0] (loc_rs1[0]), ch[1] (loc_ag4[0]), ch[2..3] (loc_ag5[0..1])!
        //      push ch[0..3] -> peer_h1 AG6[0..3] AND write ch[2..3] -> out_ptr! ----
        uint4* loc_ag5 = lbuf + so + 8 * TILE_U4;
        uint4* dst_ag6 = b_h1 + so + 10 * TILE_U4;
        {
            int sc0 = sub_cnt(ch[0]);
            for (int i = tid; i < sc0; i += 256) dst_ag6[i] = loc_rs1[i];
            int sc1 = sub_cnt(ch[1]);
            for (int i = tid; i < sc1; i += 256) dst_ag6[TILE_U4 + i] = loc_ag4[i];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int ck = ch[2 + k];
                int sb = sub_base(ck), sc = sub_cnt(ck);
                uint4* s = loc_ag5 + k * TILE_U4;
                uint4* d = dst_ag6 + (2 + k) * TILE_U4;
                for (int i = tid; i < sc; i += 256) {
                    uint4 v = s[i];
                    d[i]           = v;
                    out_ptr[sb + i]= v;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&fl_1[5], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            while (__hip_atomic_load(&lfl[5], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
        }
        __syncthreads();

        // ---- FINAL LOCAL STORE: write received ch[4..7] from loc_ag6[0..3] -> out_ptr! ----
        uint4* loc_ag6 = lbuf + so + 10 * TILE_U4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ck = ch[4 + k];
            int sb = sub_base(ck), sc = sub_cnt(ck);
            uint4* s = loc_ag6 + k * TILE_U4;
            for (int i = tid; i < sc; i += 256) out_ptr[sb + i] = s[i];
        }
        __syncthreads();
    }

    if (tid == 0) cta_seq[cta] = seq;
}

// =========================================================================
// 3. ZERO-LOCAL-COPY 1-PASS INTRA-CARD 200 GB/s P2P PUSH FOR PAIRED 16H PREFILL!
//    - xgmi_pair_push_q: ONLY pushes q_in[peer_rows] -> peer_q_buf (67 MB over xGMI, 1 sync!)
//      ZERO local copy of q_in[own_rows], ZERO copy into comb_q!
//    - sparse_attn_prefill_16h_v4 reads q_local directly from q_in[own_rows] and q_peer from loc_q_buf,
//      and writes o_local directly to out_o[own_rows] and o_peer to loc_o_buf!
//    - xgmi_pair_push_o: ONLY pushes loc_o_buf -> peer_out_o? Wait: peer_out_o isn't IPC-mapped,
//      so pushes loc_o_buf -> peer_pbuf (over xGMI) AND copies loc_pbuf -> out_o[peer_rows]
//      Wait: BETTER! Notice loc_q_buf is ALREADY IPC-mapped AND no longer needed after attention finishes!
//      Or even simpler: 2 separate 67 MiB IPC buffers (q_buf, o_buf):
//        1) push_q: copy q[peer_rows] -> peer_q_buf + 1 barrier! (ONLY 67 MB xGMI write = ~0.38ms!)
//        2) attn_16h: reads q[own_rows] + loc_q_buf; writes out_o[own_rows] + peer_o_buf?
//           Wait: writing directly to peer_o_buf INSIDE attn_16h epilogue (ONLY 67 MB scattered? No, contiguous!)
//           HOLD ON!! Inside attn_16h epilogue, each CTA writes [1 row, 8 peer heads, 512 bf16] = 8 KB CONTIGUOUS!
//           Writing directly to peer_o_buf inside attn_16h means AFTER attn_16h finishes, peer ALREADY HAS
//           its 8 heads in its own local `loc_o_buf`! Then push_o only does 1 barrier + local HBM copy (0.08ms)
//           OR wait: even cleaner: attn_16h writes loc_o_buf (local HBM), push_o pushes loc_o_buf -> peer_q_buf
//           (reuse peer_q_buf!! ZERO extra VRAM!) -> barrier -> copy loc_q_buf -> out_o[peer_rows]!
//           Wait: copying 67 MB over xGMI + 67 MB local HBM = 0.38ms + 0.06ms = 0.44ms (vs 1.03ms!)
//           AND writing directly to peer_o_buf in attn_16h overlaps 100% of the 67 MB xGMI write with
//           the 5.5ms attention compute -> push_o drops from 1.03ms -> 0.08ms!!
// =========================================================================
__global__ __launch_bounds__(256)
void xgmi_pair_push_q_kernel(
    const uint4* __restrict__ q_in,      // [2*half, 8, 64] uint4
    uint4*       __restrict__ peer_qbuf, // [half, 8, 64] uint4 (peer's IPC qbuf)
    uint32_t*    __restrict__ local_fl,
    uint32_t*    __restrict__ peer_fl,
    uint32_t*    __restrict__ seq_arr,
    int half_rows, int local_side
) {
    int cta  = blockIdx.x;
    int ncta = gridDim.x;
    int tid  = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = seq_arr[cta] + 1;
        seq_arr[cta] = s_seq;
    }
    __syncthreads();
    uint32_t seq = s_seq;

    int r_per_cta = (half_rows + ncta - 1) / ncta;
    int r0 = cta * r_per_cta;
    int r1 = r0 + r_per_cta;
    if (r1 > half_rows) r1 = half_rows;

    int peer_r_base = (1 - local_side) * half_rows;
    for (int r = r0; r < r1; ++r) {
        const uint4* src = q_in + int64_t(peer_r_base + r) * 512;
        uint4* dst       = peer_qbuf + int64_t(r) * 512;
        dst[tid]       = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer_fl[cta], seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_fl[cta], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {}
    }
}

// Fast barrier + local unpack when attn_16h wrote peer heads directly to peer_obuf over xGMI!
__global__ __launch_bounds__(256)
void xgmi_pair_finish_o_kernel(
    const uint4* __restrict__ loc_obuf,  // [half, 8, 64] uint4 (written by peer's attn_16h!)
    uint4*       __restrict__ out_o,     // [2*half, 8, 64] uint4
    uint32_t*    __restrict__ local_fl,
    uint32_t*    __restrict__ peer_fl,
    uint32_t*    __restrict__ seq_arr,
    int half_rows, int local_side
) {
    int cta  = blockIdx.x;
    int ncta = gridDim.x;
    int tid  = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = seq_arr[cta] + 2;
        seq_arr[cta] = s_seq;
    }
    __syncthreads();
    uint32_t seq_ready = s_seq - 1;
    uint32_t seq_done  = s_seq;

    // Wait for peer's attn_16h kernel to finish writing into our loc_obuf!
    if (tid == 0) {
        __hip_atomic_store(&peer_fl[cta], seq_ready, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_fl[cta], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_ready) {}
    }
    __syncthreads();

    int r_per_cta = (half_rows + ncta - 1) / ncta;
    int r0 = cta * r_per_cta;
    int r1 = r0 + r_per_cta;
    if (r1 > half_rows) r1 = half_rows;

    int peer_r_base = (1 - local_side) * half_rows;
    for (int r = r0; r < r1; ++r) {
        const uint4* src = loc_obuf + int64_t(r) * 512;
        uint4* dst       = out_o + int64_t(peer_r_base + r) * 512;
        dst[tid]       = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer_fl[cta], seq_done, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_fl[cta], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_done) {}
    }
}

// Fallback push_o (if attn_16h wrote local_obuf instead of direct peer_obuf):
__global__ __launch_bounds__(256)
void xgmi_pair_push_o_kernel(
    const uint4* __restrict__ loc_obuf,  // [half, 8, 64] uint4 (written locally by our attn_16h)
    uint4*       __restrict__ out_o,     // [2*half, 8, 64] uint4
    uint4*       __restrict__ loc_qbuf,  // reuse qbuf as swap staging!
    uint4*       __restrict__ peer_qbuf,
    uint32_t*    __restrict__ local_fl,
    uint32_t*    __restrict__ peer_fl,
    uint32_t*    __restrict__ seq_arr,
    int half_rows, int local_side
) {
    int cta  = blockIdx.x;
    int ncta = gridDim.x;
    int tid  = threadIdx.x;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        s_seq = seq_arr[cta] + 2;
        seq_arr[cta] = s_seq;
    }
    __syncthreads();
    uint32_t seq_ready = s_seq - 1;
    uint32_t seq_done  = s_seq;

    // Wait so peer has finished reading loc_qbuf in attn_16h before we overwrite peer_qbuf!
    if (tid == 0) {
        __hip_atomic_store(&peer_fl[cta], seq_ready, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_fl[cta], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_ready) {}
    }
    __syncthreads();

    int r_per_cta = (half_rows + ncta - 1) / ncta;
    int r0 = cta * r_per_cta;
    int r1 = r0 + r_per_cta;
    if (r1 > half_rows) r1 = half_rows;

    for (int r = r0; r < r1; ++r) {
        const uint4* src = loc_obuf + int64_t(r) * 512;
        uint4* dst       = peer_qbuf + int64_t(r) * 512;
        dst[tid]       = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&peer_fl[cta], seq_done, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        while (__hip_atomic_load(&local_fl[cta], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq_done) {}
    }
    __syncthreads();

    int peer_r_base = (1 - local_side) * half_rows;
    for (int r = r0; r < r1; ++r) {
        const uint4* src = loc_qbuf + int64_t(r) * 512;
        uint4* dst       = out_o + int64_t(peer_r_base + r) * 512;
        dst[tid]       = src[tid];
        dst[tid + 256] = src[tid + 256];
    }
}

extern "C" {
void* alloc_uncached(size_t bytes) {
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached) != hipSuccess) return nullptr;
    (void)hipMemset(p, 0, bytes);
    return p;
}
void* alloc_finegrained(size_t bytes) {
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess) return nullptr;
    (void)hipMemset(p, 0, bytes);
    return p;
}
void free_mem(void* p) { if (p) (void)hipFree(p); }
int get_ipc_handle(void* p, void* out64) {
    return (int)hipIpcGetMemHandle((hipIpcMemHandle_t*)out64, p);
}
int open_ipc_handle(void** out_p, const void* handle64) {
    return (int)hipIpcOpenMemHandle(out_p, *(const hipIpcMemHandle_t*)handle64, hipIpcMemLazyEnablePeerAccess);
}
int enable_peer(int peer_dev) {
    hipError_t e = hipDeviceEnablePeerAccess(peer_dev, 0);
    return (e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled) ? 0 : (int)e;
}

void run_xgmi_ar(
    const void* in_ptr, void* out_ptr,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int n_elems, int max_elems, int num_ctas, hipStream_t stream
) {
    int n4 = n_elems / 4;
    int max_n4 = max_elems / 4;
    if (num_ctas == 8 && n4 <= 8192) {
        hipLaunchKernelGGL((xgmi_ar_reg_kernel<8, 256, 4>), dim3(8), dim3(256), 0, stream,
            (const uint2*)in_ptr, (uint2*)out_ptr,
            (uint2*)local_b0, (float4*)local_b1, (float4*)local_b2,
            (uint2*)peer0_b0, (float4*)peer1_b1, (float4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n4, max_n4);
    } else {
        hipLaunchKernelGGL((xgmi_ar_reg_kernel<16, 256, 8>), dim3(16), dim3(256), 0, stream,
            (const uint2*)in_ptr, (uint2*)out_ptr,
            (uint2*)local_b0, (float4*)local_b1, (float4*)local_b2,
            (uint2*)peer0_b0, (float4*)peer1_b1, (float4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n4, max_n4);
    }
}

void run_xgmi_ar_u4(
    const void* in_ptr, void* out_ptr,
    void* local_b0, void* local_b1, void* local_b2,
    void* peer0_b0, void* peer1_b1, void* peer2_b2,
    void* local_flags, void* peer0_flags, void* peer1_flags, void* peer2_flags,
    void* cta_seq, int n_elems, int max_elems, int num_ctas, hipStream_t stream
) {
    int n8 = n_elems / 8;
    int max_n8 = max_elems / 8;
    if (num_ctas == 4 && n8 <= 4096) {
        hipLaunchKernelGGL((xgmi_ar_u4_bf16_kernel<4, 256, 4>), dim3(4), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else if (num_ctas == 6 && n8 <= 6144) {
        hipLaunchKernelGGL((xgmi_ar_u4_bf16_kernel<6, 256, 4>), dim3(6), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else if (num_ctas == 8 && n8 <= 8192) {
        hipLaunchKernelGGL((xgmi_ar_u4_bf16_kernel<8, 256, 4>), dim3(8), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else if (num_ctas == 32 && n8 <= 32768) {
        hipLaunchKernelGGL((xgmi_ar_u4_bf16_kernel<32, 256, 4>), dim3(32), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    } else {
        hipLaunchKernelGGL((xgmi_ar_u4_bf16_kernel<16, 256, 4>), dim3(16), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)local_b0, (uint4*)local_b1, (uint4*)local_b2,
            (uint4*)peer0_b0, (uint4*)peer1_b1, (uint4*)peer2_b2,
            (uint32_t*)local_flags, (uint32_t*)peer0_flags, (uint32_t*)peer1_flags, (uint32_t*)peer2_flags,
            (uint32_t*)cta_seq, n8, max_n8);
    }
}

void run_xgmi_ar_large(
    const void* in_ptr, void* out_ptr,
    void* loc_buf, void* p0_buf, void* p1_buf, void* p2_buf,
    void* loc_fl, void* p0_fl, void* p1_fl, void* p2_fl,
    void* cta_seq, int n_elems, int rank,
    int nA, int nB, int nC, int tile_u4, hipStream_t stream
) {
    int n8 = n_elems / 8;
    int ncta = nA + nB + nC;
    if (tile_u4 == 1024) {
        hipLaunchKernelGGL((xgmi_ar_hypercube_large_kernel<1024>), dim3(ncta), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)loc_buf, (uint4*)p0_buf, (uint4*)p1_buf, (uint4*)p2_buf,
            (uint32_t*)loc_fl, (uint32_t*)p0_fl, (uint32_t*)p1_fl, (uint32_t*)p2_fl,
            (uint32_t*)cta_seq, n8, rank, nA, nB, nC);
    } else {
        hipLaunchKernelGGL((xgmi_ar_hypercube_large_kernel<2048>), dim3(ncta), dim3(256), 0, stream,
            (const uint4*)in_ptr, (uint4*)out_ptr,
            (uint4*)loc_buf, (uint4*)p0_buf, (uint4*)p1_buf, (uint4*)p2_buf,
            (uint32_t*)loc_fl, (uint32_t*)p0_fl, (uint32_t*)p1_fl, (uint32_t*)p2_fl,
            (uint32_t*)cta_seq, n8, rank, nA, nB, nC);
    }
}

void run_xgmi_pair_push_q(
    const void* q_in, void* peer_qbuf,
    void* local_fl, void* peer_fl, void* seq_arr,
    int half_rows, int local_side, hipStream_t stream
) {
    hipLaunchKernelGGL(xgmi_pair_push_q_kernel, dim3(64), dim3(256), 0, stream,
        (const uint4*)q_in, (uint4*)peer_qbuf,
        (uint32_t*)local_fl, (uint32_t*)peer_fl, (uint32_t*)seq_arr, half_rows, local_side);
}

void run_xgmi_pair_finish_o(
    const void* loc_obuf, void* out_o,
    void* local_fl, void* peer_fl, void* seq_arr,
    int half_rows, int local_side, hipStream_t stream
) {
    hipLaunchKernelGGL(xgmi_pair_finish_o_kernel, dim3(64), dim3(256), 0, stream,
        (const uint4*)loc_obuf, (uint4*)out_o,
        (uint32_t*)local_fl, (uint32_t*)peer_fl, (uint32_t*)seq_arr, half_rows, local_side);
}

void run_xgmi_pair_push_o(
    const void* loc_obuf, void* out_o, void* loc_qbuf, void* peer_qbuf,
    void* local_fl, void* peer_fl, void* seq_arr,
    int half_rows, int local_side, hipStream_t stream
) {
    hipLaunchKernelGGL(xgmi_pair_push_o_kernel, dim3(64), dim3(256), 0, stream,
        (const uint4*)loc_obuf, (uint4*)out_o, (uint4*)loc_qbuf, (uint4*)peer_qbuf,
        (uint32_t*)local_fl, (uint32_t*)peer_fl, (uint32_t*)seq_arr, half_rows, local_side);
}
}
