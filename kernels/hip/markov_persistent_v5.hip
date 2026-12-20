#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 5.4 SUPER-KERNEL #2:
//   1-LAUNCH PERSISTENT VGPR-CACHED HIP + DIRECT-xGMI GREEDY MARKOV (RANK=256)
//   - Replaces 4 kernels/step x n_spec steps (24 launches = 204us DS6, 28 launches = 238us DS7)
//     with ONE SINGLE PERSISTENT KERNEL (~50us DS6, ~58us DS7 = -150..180us/round!)
//   - 101 CTAs x 256 threads (1 CTA/CU on 104-CU MI250 -> 100% co-resident!)
//   - ALL 8.27 MB of w2_shard[16160, 256] BF16 loaded ONCE at step 0 into VGPRs
//     (20 uint4 = 80 VGPRs/thread, 100% coalesced 512B/row reads) -> ZERO HBM/L2
//     weight traffic on steps 1..n_spec-1!!
//   - 32-lane half-warp DPP/ds_swizzle dot reduction (5 cycles, ZERO ds_bpermute!)
//   - Direct 3-hop xGMI hypercube max-reduce (128 bytes max for C1..C16) inside
//     the same persistent kernel! 100% BIT-EXACT tie-breaking, 100% HIP-Graph safe!
// =========================================================================

namespace v5_markov {

constexpr int NSLOTS = 8;
constexpr int NUM_CTAS = 101;     // 101 * 160 = 16,160 exact n_local for TP8 of 129,280!
constexpr int ROWS_PER_CTA = 160; // 20 passes x 8 rows/pass (4 warps x 2 rows/warp)
constexpr int PASSES = 20;
constexpr int MAX_REQS = 16;

struct alignas(8) ValIdx {
    float val;
    int32_t idx;
};

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float halfwarp_sum_dpp(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true)); // xor 1
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true)); // xor 2
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F));  // xor 4
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F));  // xor 8
    vi = __builtin_bit_cast(uint32_t, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(vi, (16 << 10) | 0x1F)); // xor 16
    return v;
}

__device__ __forceinline__ ValIdx max_vi(ValIdx a, ValIdx b) {
    bool a_nan = (a.val != a.val);
    bool b_nan = (b.val != b.val);
    if (a_nan) return b;
    if (b_nan) return a;
    if (a.val > b.val) return a;
    if (b.val > a.val) return b;
    return (a.idx <= b.idx) ? a : b;
}

__device__ __forceinline__ float dot8_u4_f(uint4 w, const float ef[8]) {
    float s = 0.0f;
    s = fmaf(bf16_to_f32(w.x & 0xFFFFu), ef[0], s);
    s = fmaf(bf16_to_f32(w.x >> 16),     ef[1], s);
    s = fmaf(bf16_to_f32(w.y & 0xFFFFu), ef[2], s);
    s = fmaf(bf16_to_f32(w.y >> 16),     ef[3], s);
    s = fmaf(bf16_to_f32(w.z & 0xFFFFu), ef[4], s);
    s = fmaf(bf16_to_f32(w.z >> 16),     ef[5], s);
    s = fmaf(bf16_to_f32(w.w & 0xFFFFu), ef[6], s);
    s = fmaf(bf16_to_f32(w.w >> 16),     ef[7], s);
    return s;
}

__global__ __launch_bounds__(256, 1)
void markov_greedy_persistent_256_v5_kernel(
    const uint4*    __restrict__ w1_u4,        // [vocab, 32] uint4 (RANK=256 bf16)
    const uint4*    __restrict__ w2_shard_u4,  // [n_local, 32] uint4
    const uint16_t* __restrict__ base_ptr,     // [num_reqs, n_spec, cols] bf16
    int64_t base_stride_r, int64_t base_stride_s,
    const void*     __restrict__ input_ids,
    const void*     __restrict__ anchor_idx,
    void*           __restrict__ tokens_ptr,   // [max_reqs, n_spec] int64 or int32
    int64_t tokens_stride,
    // Scratch buffers (local GPU)
    ValIdx*         __restrict__ blk_out,      // [MAX_REQS, NUM_CTAS]
    uint32_t*       __restrict__ cta_epoch,    // [NUM_CTAS] zero-init
    uint32_t*       __restrict__ sync_buf,     // [4] zero-init: [0]=blk_done, [1]=step_epoch, [2]=xgmi_seq
    // Direct-xGMI IPC tiny buffers (8 slots x 16 ValIdx = 1024 B each!) + Slice #5 flags
    ValIdx*         __restrict__ loc_mk0,
    ValIdx*         __restrict__ loc_mk1,
    ValIdx*         __restrict__ loc_mk2,
    ValIdx*         __restrict__ p0_mk0,
    ValIdx*         __restrict__ p1_mk1,
    ValIdx*         __restrict__ p2_mk2,
    uint32_t*       __restrict__ loc_flags,    // [NSLOTS * 3] (stride 32 or 1)
    uint32_t*       __restrict__ p0_flags,
    uint32_t*       __restrict__ p1_flags,
    uint32_t*       __restrict__ p2_flags,
    int num_reqs, int n_spec, int n_local, int vocab_start,
    int ids_is_i32, int anc_is_i32, int tok_is_i32
) {
    int cta  = blockIdx.x;
    int tid  = threadIdx.x;
    int warp = tid >> 6;     // 0..3
    int lane = tid & 63;     // 0..63
    int half = lane >> 5;    // 0..1
    int sub  = lane & 31;    // 0..31 (1 uint4 = 8 bf16 of RANK=256)

    // Load ALL 20 rows owned by this thread ONCE from HBM into VGPRs (80 VGPRs -> 0 HBM on steps 1..n_spec-1!)
    uint4 w2_reg[PASSES];
    int row_base = cta * ROWS_PER_CTA + warp * 2 + half;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        int v = row_base + p * 8;
        if (v < n_local) {
            w2_reg[p] = w2_shard_u4[int64_t(v) * 32 + sub];
        } else {
            w2_reg[p] = {0u, 0u, 0u, 0u};
        }
    }

    __shared__ uint32_t s_epoch0;
    if (tid == 0) {
        s_epoch0 = cta_epoch[cta];
        cta_epoch[cta] = s_epoch0 + uint32_t(n_spec);
    }
    __syncthreads();
    uint32_t base_epoch = s_epoch0;

    __shared__ ValIdx s_blk[8];
    __shared__ int64_t s_prev[MAX_REQS];

    for (int step = 0; step < n_spec; ++step) {
        // Load previous token IDs for all num_reqs requests
        if (tid < num_reqs) {
            int r = tid;
            int64_t prev_tok;
            if (step == 0) {
                int64_t aidx = anc_is_i32
                    ? int64_t(reinterpret_cast<const int32_t*>(anchor_idx)[r])
                    : reinterpret_cast<const int64_t*>(anchor_idx)[r];
                prev_tok = ids_is_i32
                    ? int64_t(reinterpret_cast<const int32_t*>(input_ids)[aidx])
                    : reinterpret_cast<const int64_t*>(input_ids)[aidx];
            } else {
                int64_t toff = int64_t(r) * tokens_stride + (step - 1);
                prev_tok = tok_is_i32
                    ? int64_t(reinterpret_cast<const int32_t*>(tokens_ptr)[toff])
                    : reinterpret_cast<const int64_t*>(tokens_ptr)[toff];
            }
            s_prev[r] = prev_tok;
        }
        __syncthreads();

        for (int r = 0; r < num_reqs; ++r) {
            int64_t prev_tok = s_prev[r];
            uint4 ev = w1_u4[prev_tok * 32 + sub];
            float ef[8] = {
                bf16_to_f32(ev.x & 0xFFFFu), bf16_to_f32(ev.x >> 16),
                bf16_to_f32(ev.y & 0xFFFFu), bf16_to_f32(ev.y >> 16),
                bf16_to_f32(ev.z & 0xFFFFu), bf16_to_f32(ev.z >> 16),
                bf16_to_f32(ev.w & 0xFFFFu), bf16_to_f32(ev.w >> 16),
            };

            const uint16_t* b_row = base_ptr + int64_t(r) * base_stride_r + int64_t(step) * base_stride_s;
            ValIdx best = { -3.4028234663852886e38f, 2147483647 };

            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                int v = row_base + p * 8;
                float d = dot8_u4_f(w2_reg[p], ef);
                d = halfwarp_sum_dpp(d);
                if (sub == 0 && v < n_local) {
                    float bias  = bf16_to_f32(f32_to_bf16_rne(d));
                    float bval  = bf16_to_f32(b_row[v]);
                    float logit = bf16_to_f32(f32_to_bf16_rne(bval + bias));
                    if (logit > best.val || (logit == best.val && v < best.idx)) {
                        best.val = logit;
                        best.idx = v;
                    }
                }
            }

            if (sub == 0) {
                s_blk[warp * 2 + half] = best;
            }
            __syncthreads();
            if (tid == 0) {
                ValIdx m = s_blk[0];
                #pragma unroll
                for (int k = 1; k < 8; ++k) m = max_vi(m, s_blk[k]);
                blk_out[r * NUM_CTAS + cta] = m;
            }
            __syncthreads();
        }

        // Flush blk_out to L2 and elect last CTA to perform 8-GPU xGMI argmax!
        __threadfence();
        __shared__ int s_is_last;
        if (tid == 0) {
            uint32_t prev = __hip_atomic_fetch_add(&sync_buf[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(NUM_CTAS)) {
                __hip_atomic_store(&sync_buf[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();

        uint32_t target_epoch = base_epoch + uint32_t(step + 1);
        if (s_is_last) {
            asm volatile("buffer_wbinvl1_vol" ::: "memory");
            // 16 threads per req (256 threads = 16 reqs x 16 threads!) reduce 101 CTAs in parallel!
            int r_id = tid >> 4;   // 0..15
            int r_sub = tid & 15;  // 0..15
            __shared__ ValIdx s_req_best[MAX_REQS];
            if (r_id < num_reqs) {
                ValIdx loc = { -3.4028234663852886e38f, 2147483647 };
                for (int b = r_sub; b < NUM_CTAS; b += 16) {
                    loc = max_vi(loc, blk_out[r_id * NUM_CTAS + b]);
                }
                // 16-lane reduction
                #pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    float ov = __shfl_xor(loc.val, off, 16);
                    int32_t oi = __shfl_xor(loc.idx, off, 16);
                    loc = max_vi(loc, {ov, oi});
                }
                if (r_sub == 0) {
                    if (loc.idx < n_local) {
                        loc.idx += vocab_start;
                    } else {
                        loc.val = __builtin_nanf("");
                        loc.idx = 2147483647;
                    }
                    s_req_best[r_id] = loc;
                }
            }
            __shared__ uint32_t s_xseq;
            if (tid == 0) {
                s_xseq = sync_buf[2] + 1u;
                sync_buf[2] = s_xseq;
            }
            __syncthreads();

            uint32_t xseq = s_xseq;
            int xslot = xseq & (NSLOTS - 1);
            int xoff  = xslot * MAX_REQS;
            int f0    = (xslot * 3 + 0) * 32; // stride 32 matches _FL_REGION_BYTES layout!
            int f1    = (xslot * 3 + 1) * 32;
            int f2    = (xslot * 3 + 2) * 32;

            // 3-hop xGMI hypercube max-reduce across 8 GPUs (threads 0..num_reqs-1)!
            ValIdx cur = (tid < num_reqs) ? s_req_best[tid] : ValIdx{0.f, 0};
            if (tid < num_reqs) p0_mk0[xoff + tid] = cur;
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&p0_flags[f0], xseq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                while (__hip_atomic_load(&loc_flags[f0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < xseq) {}
            }
            __syncthreads();

            if (tid < num_reqs) {
                cur = max_vi(cur, loc_mk0[xoff + tid]);
                p1_mk1[xoff + tid] = cur;
            }
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&p1_flags[f1], xseq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                while (__hip_atomic_load(&loc_flags[f1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < xseq) {}
            }
            __syncthreads();

            if (tid < num_reqs) {
                cur = max_vi(cur, loc_mk1[xoff + tid]);
                p2_mk2[xoff + tid] = cur;
            }
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&p2_flags[f2], xseq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                while (__hip_atomic_load(&loc_flags[f2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < xseq) {}
            }
            __syncthreads();

            if (tid < num_reqs) {
                cur = max_vi(cur, loc_mk2[xoff + tid]);
                int64_t toff = int64_t(tid) * tokens_stride + step;
                if (tok_is_i32) {
                    reinterpret_cast<int32_t*>(tokens_ptr)[toff] = cur.idx;
                } else {
                    reinterpret_cast<int64_t*>(tokens_ptr)[toff] = int64_t(cur.idx);
                }
            }
            __syncthreads();
            __threadfence();
            if (tid == 0) {
                __hip_atomic_store(&sync_buf[1], target_epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        if (step + 1 < n_spec) {
            if (!s_is_last) {
                if (tid == 0) {
                    while (__hip_atomic_load(&sync_buf[1], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target_epoch) {}
                }
                __syncthreads();
                asm volatile("buffer_wbinvl1_vol" ::: "memory");
            }
        }
    }
}

} // namespace v5_markov

extern "C" {
void run_markov_greedy_persistent_256_v5(
    const void* w1, const void* w2_shard, const void* base_ptr,
    int64_t base_stride_r, int64_t base_stride_s,
    const void* input_ids, const void* anchor_idx, void* tokens_ptr, int64_t tokens_stride,
    void* blk_out, void* cta_epoch, void* sync_buf,
    void* loc_mk0, void* loc_mk1, void* loc_mk2,
    void* p0_mk0, void* p1_mk1, void* p2_mk2,
    void* loc_flags, void* p0_flags, void* p1_flags, void* p2_flags,
    int num_reqs, int n_spec, int n_local, int vocab_start,
    int ids_is_i32, int anc_is_i32, int tok_is_i32, hipStream_t stream
) {
    if (num_reqs <= 0 || num_reqs > 16 || n_spec <= 0 || n_local > 16160) return;
    hipLaunchKernelGGL(
        v5_markov::markov_greedy_persistent_256_v5_kernel,
        dim3(v5_markov::NUM_CTAS), dim3(256), 0, stream,
        (const uint4*)w1, (const uint4*)w2_shard, (const uint16_t*)base_ptr,
        base_stride_r, base_stride_s,
        input_ids, anchor_idx, tokens_ptr, tokens_stride,
        (v5_markov::ValIdx*)blk_out, (uint32_t*)cta_epoch, (uint32_t*)sync_buf,
        (v5_markov::ValIdx*)loc_mk0, (v5_markov::ValIdx*)loc_mk1, (v5_markov::ValIdx*)loc_mk2,
        (v5_markov::ValIdx*)p0_mk0, (v5_markov::ValIdx*)p1_mk1, (v5_markov::ValIdx*)p2_mk2,
        (uint32_t*)loc_flags, (uint32_t*)p0_flags, (uint32_t*)p1_flags, (uint32_t*)p2_flags,
        num_reqs, n_spec, n_local, vocab_start, ids_is_i32, anc_is_i32, tok_is_i32
    );
}
}
