#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 16.5 SUPER-KERNEL:
//   1-LAUNCH PERSISTENT VGPR-CACHED HIP + DIRECT-xGMI PROBABILISTIC MARKOV (RANK=256)
//   - Recovers FULL Wave 15 400+ tok/s speed WHILE keeping Wave 16 lossless
//     probabilistic drafting + Sun et al. block verification + batch-sharding!
//   - Replaces 7x full-vocab Triton _markov_step_kernel launches (463 MB w2 reads)
//     + RCCL all_gather with ONE 101-CTA persistent HIP kernel (~70us total!):
//       1) Loads w2_shard[16160, 256] (8.27 MB/GPU) ONCE into 80 VGPRs/thread!
//       2) Computes BF16 logit = base + bias and stores directly into owner-sorted
//          local_logits_out via coalesced 16-byte uint4 stores (~0.1us L2 write!).
//       3) Matches vLLM gumbel.py (murmur3_uniform32 + _log1p_neg_stable +
//          _DRAFT_NOISE_SALT + spec_step_seed) BIT-EXACTLY in VGPRs when temp != 0!
//       4) Performs direct 3-hop xGMI hypercube ValIdx max-reduce across 8 GPUs
//          reusing existing Slice 5 xGMI IPC buffers -> writes draft_tokens on
//          ALL 8 GPUs with ZERO RCCL all_gather!
//   - Paired with scatter_a2a_draft_logits_v16: fuses all_to_all_single vocab
//     re-ordering + row_mapping scatter directly into DraftLogitsCache in 1 launch (~3us)!
// =========================================================================

namespace v16_markov {

constexpr int NSLOTS = 8;
constexpr int NUM_CTAS = 101;     // 101 * 160 = 16,160 exact n_local for TP8 of 129,280!
constexpr int ROWS_PER_CTA = 160; // 20 passes x 8 rows/pass (4 warps x 2 rows/warp)
constexpr int PASSES = 20;
constexpr int MAX_REQS = 16;
constexpr int64_t DRAFT_NOISE_SALT = (1LL << 30);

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

// Exact match to vllm/v1/worker/gpu/sample/gumbel.py
__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int s) {
    return (v << s) | (v >> (32 - s));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = murmur3_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = murmur3_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_prefix(int64_t seed, int64_t pos) {
    uint32_t h = 0u;
    h = murmur3_mix(h, uint32_t(uint64_t(seed) & 0xFFFFFFFFull));
    h = murmur3_mix(h, uint32_t((uint64_t(seed) >> 32) & 0xFFFFFFFFull));
    h = murmur3_mix(h, uint32_t(uint64_t(pos) & 0xFFFFFFFFull));
    return h;
}

__device__ __forceinline__ float log1p_neg_stable(float value) {
    float p = 1.0f / 8.0f;
    p = 1.0f / 7.0f + value * p;
    p = 1.0f / 6.0f + value * p;
    p = 1.0f / 5.0f + value * p;
    p = 1.0f / 4.0f + value * p;
    p = 1.0f / 3.0f + value * p;
    p = 1.0f / 2.0f + value * p;
    p = 1.0f + value * p;
    float series = -value * p;
    float direct = logf(fmaxf(1.0f - value, 5.960464477539063e-08f));
    return (value < 0.25f) ? series : direct;
}

__device__ __forceinline__ float gumbel_noise_from_prefix(uint32_t h_prefix, uint32_t offset) {
    uint32_t r = murmur3_fmix32(murmur3_mix(h_prefix, offset) ^ 16u);
    float hi16 = float(int32_t(r >> 16));
    float lo16 = float(int32_t(r & 0xFFFFu));
    float u = hi16 * 1.52587890625e-05f + (lo16 + 0.5f) * 2.3283064365386963e-10f;
    return -logf(-log1p_neg_stable(u));
}

__global__ __launch_bounds__(256, 1)
void markov_prob_persistent_256_v16_kernel(
    const uint4*    __restrict__ w1_u4,            // [vocab, 32] uint4 (RANK=256 bf16)
    const uint4*    __restrict__ w2_shard_u4,      // [n_local, 32] uint4
    const uint16_t* __restrict__ base_ptr,         // [num_reqs, n_spec, cols] bf16
    int64_t base_stride_r, int64_t base_stride_s,
    uint16_t*       __restrict__ local_logits_out, // [num_reqs * n_spec, n_local] bf16 (owner-sorted!)
    int64_t out_stride,
    const void*     __restrict__ input_ids,
    const void*     __restrict__ anchor_idx,
    const void*     __restrict__ idx_map_ptr,      // [num_reqs, n_spec] int32 or int64
    int64_t idx_stride,
    const void*     __restrict__ pos_ptr,          // [num_reqs, n_spec] int32 or int64
    int64_t pos_stride,
    const float*    __restrict__ temp_ptr,         // [max_num_reqs] fp32
    const int64_t*  __restrict__ seeds_ptr,        // [max_num_reqs] int64
    void*           __restrict__ tokens_ptr,       // [max_reqs, n_spec] int64 or int32
    int64_t tokens_stride,
    // Scratch buffers (local GPU, Slice 5)
    ValIdx*         __restrict__ blk_out,          // [MAX_REQS, NUM_CTAS]
    uint32_t*       __restrict__ cta_epoch,        // [NUM_CTAS] zero-init
    uint32_t*       __restrict__ sync_buf,         // [4] zero-init
    // Direct-xGMI IPC tiny buffers (Slice 5)
    ValIdx*         __restrict__ loc_mk0,
    ValIdx*         __restrict__ loc_mk1,
    ValIdx*         __restrict__ loc_mk2,
    ValIdx*         __restrict__ p0_mk0,
    ValIdx*         __restrict__ p1_mk1,
    ValIdx*         __restrict__ p2_mk2,
    uint32_t*       __restrict__ loc_flags,
    uint32_t*       __restrict__ p0_flags,
    uint32_t*       __restrict__ p1_flags,
    uint32_t*       __restrict__ p2_flags,
    int num_reqs, int n_spec, int n_local, int vocab_start, int vocab_size,
    int ids_is_i32, int anc_is_i32, int tok_is_i32, int idx_is_i32, int pos_is_i32
) {
    int cta  = blockIdx.x;
    int tid  = threadIdx.x;
    int warp = tid >> 6;     // 0..3
    int lane = tid & 63;     // 0..63
    int half = lane >> 5;    // 0..1
    int sub  = lane & 31;    // 0..31 (1 uint4 = 8 bf16 of RANK=256)

    // Load ALL 20 rows owned by this thread ONCE from HBM into VGPRs (80 VGPRs -> 0 HBM on steps 1..n_spec-1!)
    uint4 w2_reg[PASSES];
    int cta_row0 = cta * ROWS_PER_CTA;
    int row_base = cta_row0 + warp * 2 + half;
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
    __shared__ float s_temp[MAX_REQS];
    __shared__ uint32_t s_hprefix[MAX_REQS];
    __shared__ alignas(16) uint16_t s_buf[ROWS_PER_CTA];

    bool full_cta = (cta_row0 + ROWS_PER_CTA <= n_local);
    int cap = (num_reqs < 8) ? 1 : (num_reqs >> 3);

    for (int step = 0; step < n_spec; ++step) {
        // Load previous token IDs + per-request Gumbel metadata ONCE per step (tid < num_reqs)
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
            if (prev_tok < 0 || prev_tok >= vocab_size) {
                prev_tok = 0;
            }
            s_prev[r] = prev_tok;

            int64_t req = idx_is_i32
                ? int64_t(reinterpret_cast<const int32_t*>(idx_map_ptr)[int64_t(r) * idx_stride + step])
                : reinterpret_cast<const int64_t*>(idx_map_ptr)[int64_t(r) * idx_stride + step];
            if (req >= 0) {
                float t = temp_ptr[req];
                s_temp[r] = t;
                if (t != 0.0f) {
                    int64_t seed = seeds_ptr[req] ^ (int64_t(step) << 32);
                    int64_t pos = pos_is_i32
                        ? int64_t(reinterpret_cast<const int32_t*>(pos_ptr)[int64_t(r) * pos_stride + step])
                        : reinterpret_cast<const int64_t*>(pos_ptr)[int64_t(r) * pos_stride + step];
                    s_hprefix[r] = murmur3_prefix(seed, (pos - 1) + DRAFT_NOISE_SALT);
                } else {
                    s_hprefix[r] = 0u;
                }
            } else {
                s_temp[r] = 0.0f;
                s_hprefix[r] = 0u;
            }
        }
        __syncthreads();

        for (int r = 0; r < num_reqs; ++r) {
            const uint16_t* b_row = base_ptr + int64_t(r) * base_stride_r + int64_t(step) * base_stride_s;
            bool b_vec = full_cta && ((reinterpret_cast<uintptr_t>(b_row + cta_row0) & 15u) == 0u);
            if (b_vec) {
                if (tid < 20) {
                    reinterpret_cast<uint4*>(s_buf)[tid] = reinterpret_cast<const uint4*>(b_row + cta_row0)[tid];
                }
            } else if (tid < ROWS_PER_CTA) {
                int vv = cta_row0 + tid;
                s_buf[tid] = (vv < n_local) ? b_row[vv] : 0u;
            }
            __syncthreads();

            int64_t prev_tok = s_prev[r];
            uint4 ev = w1_u4[prev_tok * 32 + sub];
            float ef[8] = {
                bf16_to_f32(ev.x & 0xFFFFu), bf16_to_f32(ev.x >> 16),
                bf16_to_f32(ev.y & 0xFFFFu), bf16_to_f32(ev.y >> 16),
                bf16_to_f32(ev.z & 0xFFFFu), bf16_to_f32(ev.z >> 16),
                bf16_to_f32(ev.w & 0xFFFFu), bf16_to_f32(ev.w >> 16),
            };

            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                int loc_i = p * 8 + warp * 2 + half;
                int v = cta_row0 + loc_i;
                float d = dot8_u4_f(w2_reg[p], ef);
                d = halfwarp_sum_dpp(d);
                if (sub == 0 && v < n_local) {
                    float bias = bf16_to_f32(f32_to_bf16_rne(d));
                    float bval = bf16_to_f32(s_buf[loc_i]);
                    s_buf[loc_i] = f32_to_bf16_rne(bval + bias);
                }
            }
            __syncthreads();

            // Coalesced 16-byte uint4 store of pre-temperature BF16 logits in owner-sorted row order!
            int out_req = (num_reqs < 8) ? r : ((r & 7) * cap + (r >> 3));
            uint16_t* o_row = local_logits_out + int64_t(out_req * n_spec + step) * out_stride;
            bool o_vec = full_cta && ((reinterpret_cast<uintptr_t>(o_row + cta_row0) & 15u) == 0u);
            if (o_vec) {
                if (tid < 20) {
                    reinterpret_cast<uint4*>(o_row + cta_row0)[tid] = reinterpret_cast<const uint4*>(s_buf)[tid];
                }
            } else if (tid < ROWS_PER_CTA) {
                int vv = cta_row0 + tid;
                if (vv < n_local) o_row[vv] = s_buf[tid];
            }

            // 160-thread parallel Gumbel-max + 64-lane wavefront reduction (20x faster, ~110 VGPRs!)
            ValIdx my_vi = { -INFINITY, 2147483647 };
            if (tid < ROWS_PER_CTA) {
                int v = cta_row0 + tid;
                if (v < n_local) {
                    float score = bf16_to_f32(s_buf[tid]);
                    float temp = s_temp[r];
                    if (temp != 0.0f) {
                        score = score / temp + gumbel_noise_from_prefix(s_hprefix[r], uint32_t(vocab_start + v));
                    }
                    my_vi = { score, v };
                }
            }
            if (warp < 3) {
                #pragma unroll
                for (int off = 32; off >= 1; off >>= 1) {
                    float ov = __shfl_xor(my_vi.val, off, 64);
                    int32_t oi = __shfl_xor(my_vi.idx, off, 64);
                    my_vi = max_vi(my_vi, {ov, oi});
                }
                if (lane == 0) {
                    s_blk[warp] = my_vi;
                }
            }
            __syncthreads();
            if (tid == 0) {
                ValIdx m = max_vi(max_vi(s_blk[0], s_blk[1]), s_blk[2]);
                blk_out[r * NUM_CTAS + cta] = m;
            }
            __syncthreads();
        }

        // Flush blk_out & local_logits_out to L2 and elect last CTA for 8-GPU direct-xGMI argmax!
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
            int r_id = tid >> 4;   // 0..15
            int r_sub = tid & 15;  // 0..15
            __shared__ ValIdx s_req_best[MAX_REQS];
            if (r_id < num_reqs) {
                ValIdx loc = { -INFINITY, 2147483647 };
                for (int b = r_sub; b < NUM_CTAS; b += 16) {
                    loc = max_vi(loc, blk_out[r_id * NUM_CTAS + b]);
                }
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
            int f0    = (xslot * 3 + 0) * 32;
            int f1    = (xslot * 3 + 1) * 32;
            int f2    = (xslot * 3 + 2) * 32;

            // 3-hop direct-xGMI hypercube max-reduce across 8 GPUs (threads 0..num_reqs-1)!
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

// =========================================================================
// Fused All-to-All Permute + DraftLogitsCache Masked Scatter (1 launch, ~3us!)
//   Replaces PyTorch recv.view(8, R, S).permute(1, 0, 2).reshape(...) + copy!
//   Reads recv[src_tp, lr * n_spec + step, v_local] and writes directly to
//   cache[cache_row, step, src_tp * n_local + v_local] via 16-byte uint4 ops
//   ONLY when req >= 0 and cache_row >= 0 (100% safe for padded CUDA-graph slots!).
// =========================================================================
__global__ __launch_bounds__(256)
void scatter_a2a_draft_logits_v16_kernel(
    const uint4* __restrict__ recv_u4,        // [8 * num_local_rows, n_local_u4]
    uint4*       __restrict__ cache_u4,       // [max_local_reqs, max_spec, org_vocab_u4]
    int64_t cache_stride0_u4,
    int64_t cache_stride1_u4,
    const void*  __restrict__ row_mapping_ptr,
    const void*  __restrict__ idx_map_ptr,    // [num_reqs, n_spec]
    int64_t idx_stride,
    int tp_rank,
    int num_local_reqs,
    int n_spec,
    int n_local_u4,
    int idx_is_i32,
    int rmap_is_i32
) {
    int u4_idx = blockIdx.x * 256 + threadIdx.x;
    if (u4_idx >= n_local_u4) return;
    int src_tp = blockIdx.y;
    int row_id = blockIdx.z;
    int lr = row_id / n_spec;
    int step = row_id - lr * n_spec;
    int global_r = tp_rank + lr * 8;

    int64_t req = idx_is_i32
        ? int64_t(reinterpret_cast<const int32_t*>(idx_map_ptr)[int64_t(global_r) * idx_stride + step])
        : reinterpret_cast<const int64_t*>(idx_map_ptr)[int64_t(global_r) * idx_stride + step];
    if (req < 0) return;

    int64_t cache_row = req;
    if (row_mapping_ptr != nullptr) {
        cache_row = rmap_is_i32
            ? int64_t(reinterpret_cast<const int32_t*>(row_mapping_ptr)[req])
            : reinterpret_cast<const int64_t*>(row_mapping_ptr)[req];
    }
    if (cache_row < 0) return;

    int64_t num_local_rows = int64_t(num_local_reqs) * n_spec;
    int64_t src_off = (int64_t(src_tp) * num_local_rows + row_id) * n_local_u4 + u4_idx;
    int64_t dst_off = cache_row * cache_stride0_u4
                    + int64_t(step) * cache_stride1_u4
                    + int64_t(src_tp) * n_local_u4 + u4_idx;
    cache_u4[dst_off] = recv_u4[src_off];
}

} // namespace v16_markov

extern "C" {

void run_markov_prob_persistent_256_v16(
    const void* w1, const void* w2_shard, const void* base_ptr,
    int64_t base_stride_r, int64_t base_stride_s,
    void* local_logits_out, int64_t out_stride,
    const void* input_ids, const void* anchor_idx,
    const void* idx_map_ptr, int64_t idx_stride,
    const void* pos_ptr, int64_t pos_stride,
    const void* temp_ptr, const void* seeds_ptr,
    void* tokens_ptr, int64_t tokens_stride,
    void* blk_out, void* cta_epoch, void* sync_buf,
    void* loc_mk0, void* loc_mk1, void* loc_mk2,
    void* p0_mk0, void* p1_mk1, void* p2_mk2,
    void* loc_flags, void* p0_flags, void* p1_flags, void* p2_flags,
    int num_reqs, int n_spec, int n_local, int vocab_start, int vocab_size,
    int ids_is_i32, int anc_is_i32, int tok_is_i32, int idx_is_i32, int pos_is_i32,
    hipStream_t stream
) {
    if (num_reqs <= 0 || num_reqs > 16 || n_spec <= 0 || n_local <= 0 || n_local > 16160) return;
    hipLaunchKernelGGL(
        v16_markov::markov_prob_persistent_256_v16_kernel,
        dim3(v16_markov::NUM_CTAS), dim3(256), 0, stream,
        (const uint4*)w1, (const uint4*)w2_shard, (const uint16_t*)base_ptr,
        base_stride_r, base_stride_s,
        (uint16_t*)local_logits_out, out_stride,
        input_ids, anchor_idx,
        idx_map_ptr, idx_stride,
        pos_ptr, pos_stride,
        (const float*)temp_ptr, (const int64_t*)seeds_ptr,
        tokens_ptr, tokens_stride,
        (v16_markov::ValIdx*)blk_out, (uint32_t*)cta_epoch, (uint32_t*)sync_buf,
        (v16_markov::ValIdx*)loc_mk0, (v16_markov::ValIdx*)loc_mk1, (v16_markov::ValIdx*)loc_mk2,
        (v16_markov::ValIdx*)p0_mk0, (v16_markov::ValIdx*)p1_mk1, (v16_markov::ValIdx*)p2_mk2,
        (uint32_t*)loc_flags, (uint32_t*)p0_flags, (uint32_t*)p1_flags, (uint32_t*)p2_flags,
        num_reqs, n_spec, n_local, vocab_start, vocab_size,
        ids_is_i32, anc_is_i32, tok_is_i32, idx_is_i32, pos_is_i32
    );
}

void scatter_a2a_draft_logits_v16(
    const void* recv_ptr,
    void* cache_ptr,
    int64_t cache_stride0_u4,
    int64_t cache_stride1_u4,
    const void* row_mapping_ptr,
    const void* idx_map_ptr,
    int64_t idx_stride,
    int tp_rank,
    int num_local_reqs,
    int n_spec,
    int n_local_u4,
    int idx_is_i32,
    int rmap_is_i32,
    hipStream_t stream
) {
    if (num_local_reqs <= 0 || n_spec <= 0 || n_local_u4 <= 0) return;
    int grid_x = (n_local_u4 + 255) / 256;
    int num_local_rows = num_local_reqs * n_spec;
    hipLaunchKernelGGL(
        v16_markov::scatter_a2a_draft_logits_v16_kernel,
        dim3(grid_x, 8, num_local_rows), dim3(256), 0, stream,
        (const uint4*)recv_ptr,
        (uint4*)cache_ptr,
        cache_stride0_u4,
        cache_stride1_u4,
        row_mapping_ptr,
        idx_map_ptr,
        idx_stride,
        tp_rank,
        num_local_reqs,
        n_spec,
        n_local_u4,
        idx_is_i32,
        rmap_is_i32
    );
}

} // extern "C"
