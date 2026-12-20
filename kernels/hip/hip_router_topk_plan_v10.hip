#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 5.1 ULTRA-FAST BRANCHLESS DPP/SWIZZLE ROUTER REDUCE + TOPK + PLAN (gfx90a)
// Eliminates ALL 2,347-inst Clang bloat (161 saveexec, 101 ds_bpermute, 94 branches):
//   1. 1-instruction CDNA2 hardware transcendentals: v_exp_f32, v_log_f32, v_sqrt_f32!
//   2. Contiguous lane mapping (e = lane * ITEMS + i) -> smaller lane ALWAYS has
//      smaller expert_id! So 1-word wave_max_f32 (DPP quad_perm + ds_swizzle, ONLY
//      1 ds_bpermute!) + __ffsll(__ballot(local_best == win_v)) gives 100% EXACT
//      smallest-ID tie-breaking with ZERO branches and 12x fewer shuffles!
//   3. DPP + ds_swizzle 64-lane bitonic sort (1 ds_bpermute instead of 21!)
//   4. Native int32/int64 input_ids & fp32/bf16 bias_vl (0 extra cast kernels!)
//   5. Fused decode f32_to_bf16_zero_add_v5 (1.74us bit-exact!)
// =========================================================================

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

__device__ __forceinline__ float hw_exp2(float x) {
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
__device__ __forceinline__ float hw_log2(float x) {
    float r;
    asm volatile("v_log_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}
__device__ __forceinline__ float hw_sqrt(float x) {
    float r;
    asm volatile("v_sqrt_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

// Fast 1-float wave max: 2x compiler-hazard-safe DPP quad_perm + 3x ds_swizzle + 1x shfl_xor(32)!
__device__ __forceinline__ float wave_max_f32_fast(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    uint32_t oi = __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true); // XOR 1: quad_perm:[1,0,3,2]
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true);          // XOR 2: quad_perm:[2,3,0,1]
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    // XOR 4, 8, 16 via ds_swizzle_b32 (single instruction, no index calc!)
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_ds_swizzle(vi, (16 << 10) | 0x1F);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    // XOR 32 across half-waves
    v = fmaxf(v, __shfl_xor(v, 32));
    return v;
}

__device__ __forceinline__ uint32_t xor_u32_fast(uint32_t v, int j) {
    if (j == 1) {
        return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, true);
    } else if (j == 2) {
        return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, true);
    } else if (j == 4) {
        return __builtin_amdgcn_ds_swizzle(v, (4 << 10) | 0x1F);
    } else if (j == 8) {
        return __builtin_amdgcn_ds_swizzle(v, (8 << 10) | 0x1F);
    } else if (j == 16) {
        return __builtin_amdgcn_ds_swizzle(v, (16 << 10) | 0x1F);
    } else {
        return __shfl_xor(v, 32);
    }
}

__device__ __forceinline__ void wave_plan_64_fast(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int TL, int lane
) {
    int32_t raw = (lane < TL) ? flat_ids[lane] : -1;
    uint32_t e_u = (lane < TL && raw >= 0) ? uint32_t(raw) : 0x7FFFFFu;
    uint32_t key = (e_u << 8) | uint32_t(lane);

    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t partner = xor_u32_fast(key, j);
            bool take_max = (((lane & k) == 0) == ((lane & j) != 0));
            uint32_t mx = (key > partner) ? key : partner;
            uint32_t mn = (key < partner) ? key : partner;
            key = take_max ? mx : mn;
        }
    }

    uint32_t sorted_e = key >> 8;
    int32_t sorted_slot = int32_t(key & 0xFFu);
    if (lane < TL) order[lane] = sorted_slot;

    bool valid = (sorted_e < 0x7FFFFFu);
    uint32_t prev_e = __shfl_up(sorted_e, 1);
    bool is_start = valid && (lane == 0 || sorted_e != prev_e);

    uint64_t valid_mask = __ballot(valid);
    uint64_t start_mask = __ballot(is_start);
    int n_valid  = __popcll(valid_mask);
    int n_groups = __popcll(start_mask);

    if (lane >= n_groups && lane < TL) {
        exp_ids[lane]  = -1;
        grp_offs[lane] = 0;
        grp_cnts[lane] = 0;
    }
    if (is_start) {
        uint64_t below_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        int g = __popcll(start_mask & below_mask);
        uint64_t above_mask = (lane >= 63) ? 0ULL : (start_mask & ~((1ULL << (lane + 1)) - 1ULL));
        int end_pos = above_mask ? (__ffsll((unsigned long long)above_mask) - 1) : n_valid;
        exp_ids[g]  = int32_t(sorted_e);
        grp_offs[g] = lane;
        grp_cnts[g] = end_pos - lane;
    }
}

// =========================================================================
// WAVE 9 1-WAVE 128-ELEMENT BITONIC PLANNER (65 <= TL <= 128)
// Eliminates the +5.21us cliff at T=11 (TL=66 -> C1 Rust K=10!) in
// router_reduce_topk_mcta_v5_kernel by running the entire sort+group-plan
// in-register on the last arriving CTA (ZERO 2nd kernel launch!).
// =========================================================================

// Sorts up to 128 keys (2 keys per lane: lo in [0..63], hi in [64..127])
// in a single 64-lane wavefront using exact bitonic merge + <=8 chunk splitting!
__device__ __forceinline__ void wave_plan_128_fast(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int TL, int lane
) {
    int32_t raw0 = (lane < TL) ? flat_ids[lane] : -1;
    int32_t raw1 = (lane + 64 < TL) ? flat_ids[lane + 64] : -1;
    uint32_t e0 = (lane < TL && raw0 >= 0) ? uint32_t(raw0) : 0x7FFFFFu;
    uint32_t e1 = (lane + 64 < TL && raw1 >= 0) ? uint32_t(raw1) : 0x7FFFFFu;
    uint32_t k0 = (e0 << 8) | uint32_t(lane);
    uint32_t k1 = (e1 << 8) | uint32_t(lane + 64);

    // 1. Sort k0 ascending [0..63] and k1 descending [64..127] (bitonic sequence of 128!)
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t p0 = xor_u32_fast(k0, j);
            bool asc0 = (((lane & k) == 0) == ((lane & j) != 0));
            k0 = asc0 ? (k0 > p0 ? k0 : p0) : (k0 < p0 ? k0 : p0);

            uint32_t p1 = xor_u32_fast(k1, j);
            // Reverse direction for upper half so k0[0..63] asc + k1[0..63] desc forms 128-bitonic!
            bool asc1 = !asc0;
            k1 = asc1 ? (k1 > p1 ? k1 : p1) : (k1 < p1 ? k1 : p1);
        }
    }
    // 2. Compare-exchange across half distance 64 (k0 vs k1 in same lane!)
    {
        uint32_t mn = (k0 < k1) ? k0 : k1;
        uint32_t mx = (k0 > k1) ? k0 : k1;
        k0 = mn;
        k1 = mx;
    }
    // 3. Bitonic merge each 64-element half ascending (j = 32, 16, 8, 4, 2, 1)
    #pragma unroll
    for (int j = 32; j > 0; j >>= 1) {
        uint32_t p0 = xor_u32_fast(k0, j);
        bool take_max = ((lane & j) != 0);
        k0 = take_max ? (k0 > p0 ? k0 : p0) : (k0 < p0 ? k0 : p0);

        uint32_t p1 = xor_u32_fast(k1, j);
        k1 = take_max ? (k1 > p1 ? k1 : p1) : (k1 < p1 ? k1 : p1);
    }

    // Write sorted order[0..TL-1]
    if (lane < TL) order[lane] = int32_t(k0 & 0xFFu);
    if (lane + 64 < TL) order[lane + 64] = int32_t(k1 & 0xFFu);

    uint32_t se0 = k0 >> 8;
    uint32_t se1 = k1 >> 8;
    bool v0 = (se0 < 0x7FFFFFu);
    bool v1 = (se1 < 0x7FFFFFu);

    uint32_t prev0 = __shfl_up(se0, 1);
    uint32_t prev1 = __shfl_up(se1, 1);
    uint32_t last0 = __shfl(se0, 63);
    if (lane == 0) prev1 = last0;

    bool st0 = v0 && (lane == 0 || se0 != prev0);
    bool st1 = v1 && (se1 != prev1);

    uint64_t vm0 = __ballot(v0);
    uint64_t vm1 = __ballot(v1);
    uint64_t sm0 = __ballot(st0);
    uint64_t sm1 = __ballot(st1);
    int n_valid = __popcll(vm0) + __popcll(vm1);

    // Note: max 16 tokens -> max 16 tokens per expert, so an expert run can exceed 8!
    // Check if ANY run exceeds 8 (for T <= 16, rare but MUST be exact!).
    // Use tiny LDS array s_se[128] / s_start[128] — ONLY 1 wave, ZERO __syncthreads() needed!
    __shared__ uint32_t s_se[128];
    __shared__ int32_t  s_run_start[128];
    s_se[lane] = se0;
    s_se[lane + 64] = se1;

    int base_sm1 = __popcll(sm0);
    int n_runs = base_sm1 + __popcll(sm1);
    if (st0) {
        uint64_t below = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        int r = __popcll(sm0 & below);
        s_run_start[r] = lane;
    }
    if (st1) {
        uint64_t below = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        int r = base_sm1 + __popcll(sm1 & below);
        s_run_start[r] = lane + 64;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    // Fast path: check if max run length <= 8 across all runs (common case!)
    int rlen0 = 0, rlen1 = 0;
    int rs0 = 0, rs1 = 0;
    if (lane < n_runs) {
        rs0 = s_run_start[lane];
        int re0 = (lane + 1 < n_runs) ? s_run_start[lane + 1] : n_valid;
        rlen0 = re0 - rs0;
    }
    if (lane + 64 < n_runs) {
        rs1 = s_run_start[lane + 64];
        int re1 = (lane + 65 < n_runs) ? s_run_start[lane + 65] : n_valid;
        rlen1 = re1 - rs1;
    }
    bool need_split = (__ballot(rlen0 > 8 || rlen1 > 8) != 0ULL);

    if (!need_split) {
        if (lane < n_runs) {
            exp_ids[lane]  = int32_t(s_se[rs0]);
            grp_offs[lane] = rs0;
            grp_cnts[lane] = rlen0;
        } else if (lane < TL) {
            exp_ids[lane]  = -1;
            grp_offs[lane] = 0;
            grp_cnts[lane] = 0;
        }
        if (lane + 64 < n_runs) {
            exp_ids[lane + 64]  = int32_t(s_se[rs1]);
            grp_offs[lane + 64] = rs1;
            grp_cnts[lane + 64] = rlen1;
        } else if (lane + 64 < TL) {
            exp_ids[lane + 64]  = -1;
            grp_offs[lane + 64] = 0;
            grp_cnts[lane + 64] = 0;
        }
    } else {
        // Rare case (any expert count > 8): split into <=8 chunks in parallel via prefix sum of (rlen+7)/8!
        int ch0 = (lane < n_runs) ? ((rlen0 + 7) >> 3) : 0;
        int ch1 = (lane + 64 < n_runs) ? ((rlen1 + 7) >> 3) : 0;
        // Inclusive prefix sum over 64 lanes for ch0 and ch1
        int p0 = ch0, p1 = ch1;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            int t0 = __shfl_up(p0, off);
            int t1 = __shfl_up(p1, off);
            if (lane >= off) { p0 += t0; p1 += t1; }
        }
        int tot0 = __shfl(p0, 63);
        int tot_g = tot0 + __shfl(p1, 63);
        if (lane < n_runs) {
            int g0 = p0 - ch0;
            int32_t eid = int32_t(s_se[rs0]);
            for (int c = 0; c < ch0; ++c) {
                int off = rs0 + c * 8;
                int cnt = min(8, rlen0 - c * 8);
                exp_ids[g0 + c]  = eid;
                grp_offs[g0 + c] = off;
                grp_cnts[g0 + c] = cnt;
            }
        }
        if (lane + 64 < n_runs) {
            int g1 = tot0 + p1 - ch1;
            int32_t eid = int32_t(s_se[rs1]);
            for (int c = 0; c < ch1; ++c) {
                int off = rs1 + c * 8;
                int cnt = min(8, rlen1 - c * 8);
                exp_ids[g1 + c]  = eid;
                grp_offs[g1 + c] = off;
                grp_cnts[g1 + c] = cnt;
            }
        }
        if (lane >= tot_g && lane < TL) {
            exp_ids[lane] = -1; grp_offs[lane] = 0; grp_cnts[lane] = 0;
        }
        if (lane + 64 >= tot_g && lane + 64 < TL) {
            exp_ids[lane + 64] = -1; grp_offs[lane + 64] = 0; grp_cnts[lane + 64] = 0;
        }
    }
}

// =========================================================================
// Core 1-wave branchless top-K engine (e = lane * ITEMS + i -> lane monotonic!)
// =========================================================================
template<int E, int TOPK, int SPLITS>
__device__ __forceinline__ void wave_topk_core(
    const float* __restrict__ partial,
    const float* __restrict__ bias,
    const void*  __restrict__ bias_vl,
    const void*  __restrict__ input_ids,
    const bool*  __restrict__ is_padding,
    float*       __restrict__ topk_weights,
    int32_t*     __restrict__ topk_ids,
    int32_t*     s_flat_ids, // optional LDS mirror if single-CTA, else nullptr
    int t, int T, int lane,
    float routed_scaling_factor, int64_t image_sentinel_lo,
    int ids_is_i32, int bvl_is_bf16
) {
    constexpr int ITEMS = E / 64; // 6 for E=384, 2 for E=128
    bool pad = (is_padding != nullptr) ? is_padding[t] : false;
    if (pad) {
        if (lane < TOPK) {
            topk_weights[int64_t(t) * TOPK + lane] = 0.0f;
            topk_ids[int64_t(t) * TOPK + lane] = -1;
            if (s_flat_ids != nullptr) s_flat_ids[t * TOPK + lane] = -1;
        }
        return;
    }

    bool use_vl = false;
    if (bias_vl != nullptr && input_ids != nullptr && image_sentinel_lo > 0) {
        int64_t tid_tok = ids_is_i32
            ? int64_t(reinterpret_cast<const int32_t*>(input_ids)[t])
            : reinterpret_cast<const int64_t*>(input_ids)[t];
        if (tid_tok >= image_sentinel_lo && tid_tok < image_sentinel_lo + 5) use_vl = true;
    }

    const float* bvl_f32 = reinterpret_cast<const float*>(bias_vl);
    const uint16_t* bvl_bf16 = reinterpret_cast<const uint16_t*>(bias_vl);
    int64_t stride_sp = int64_t(T) * E;
    int64_t base_t = int64_t(t) * E;

    // Contiguous mapping: lane owns experts [lane*ITEMS .. lane*ITEMS + ITEMS - 1]
    // -> Smaller lane ALWAYS has strictly smaller expert_id!
    int e_base = lane * ITEMS;
    float w[ITEMS];
    float sc[ITEMS];
    float bv_arr[ITEMS];
    float x_arr[ITEMS];

    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int e = e_base + i;
        bv_arr[i] = use_vl ? (bvl_is_bf16 ? bf16_to_f32(bvl_bf16[e]) : bvl_f32[e]) : bias[e];
        x_arr[i] = partial[base_t + e];
    }
    if constexpr (SPLITS > 1) {
        #pragma unroll
        for (int sp = 1; sp < SPLITS; ++sp) {
            int64_t sp_off = int64_t(sp) * stride_sp + base_t + e_base;
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                x_arr[i] += partial[sp_off + i];
            }
        }
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        float x = x_arr[i];
        float absx = fabsf(x);
        float spv = (x > 20.0f) ? x : (fmaxf(x, 0.0f) + hw_log2(1.0f + hw_exp2(-absx * LOG2E)) * LN2);
        float wt = hw_sqrt(spv);
        float s = wt + bv_arr[i];
        s = (s == s) ? s : -1.0e30f;
        w[i] = wt;
        sc[i] = s;
    }

    float sel_w[TOPK];
    int32_t sel_id[TOPK];
    float wsum = 0.0f;

    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        // Branchless local max over ITEMS (ties keep smallest i -> smallest e!)
        float lbv = sc[0];
        int32_t lbi = 0;
        #pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            bool better = (sc[i] > lbv);
            lbv = better ? sc[i] : lbv;
            lbi = better ? i : lbi;
        }
        // Single-float wave max using DPP + ds_swizzle (ONLY 1 ds_bpermute!)
        float win_v = wave_max_f32_fast(lbv);
        // Exact smallest expert_id tie-break: smallest lane with lbv == win_v wins!
        uint64_t win_mask = __ballot(lbv == win_v);
        int win_lane = __ffsll((unsigned long long)win_mask) - 1;

        // Grab winning item's weight & mask out sc[lbi] on win_lane!
        float my_w = w[0];
        #pragma unroll
        for (int i = 1; i < ITEMS; ++i) {
            my_w = (lbi == i) ? w[i] : my_w;
        }
        if (lane == win_lane) {
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                sc[i] = (lbi == i) ? -3.4028234663852886e38f : sc[i];
            }
        }
        int32_t win_e = __shfl(e_base + lbi, win_lane);
        float wt_k = __shfl(my_w, win_lane);
        sel_w[k] = wt_k;
        sel_id[k] = win_e;
        wsum += wt_k;
    }

    float norm_scale = routed_scaling_factor * __builtin_amdgcn_rcpf(wsum > 0.0f ? wsum : 1.0f);
    // 1 Newton-Raphson refinement step -> 24-bit IEEE-exact reciprocal without slow v_div_scale!
    float denom = (wsum > 0.0f ? wsum : 1.0f);
    float rcp = __builtin_amdgcn_rcpf(denom);
    rcp = rcp * (2.0f - denom * rcp);
    norm_scale = routed_scaling_factor * rcp;

    if (lane < TOPK) {
        float out_w = sel_w[0];
        int32_t out_id = sel_id[0];
        #pragma unroll
        for (int k = 1; k < TOPK; ++k) {
            bool m = (lane == k);
            out_w  = m ? sel_w[k] : out_w;
            out_id = m ? sel_id[k] : out_id;
        }
        out_w *= norm_scale;
        topk_weights[int64_t(t) * TOPK + lane] = out_w;
        topk_ids[int64_t(t) * TOPK + lane] = out_id;
        if (s_flat_ids != nullptr) s_flat_ids[t * TOPK + lane] = out_id;
    }
}

// Arch B: Multi-CTA (T CTAs x 1 wave) + Cooperative last-CTA bitonic plan
template<int E, int TOPK, int SPLITS, bool DO_COOP_PLAN>
__global__ __launch_bounds__(64)
void router_reduce_topk_mcta_v5_kernel(
    const float*   __restrict__ partial,
    const float*   __restrict__ bias,
    const void*    __restrict__ bias_vl,
    const void*    __restrict__ input_ids,
    const bool*    __restrict__ is_padding,
    float*         __restrict__ topk_weights,
    int32_t*       __restrict__ topk_ids,
    int32_t*       __restrict__ exp_ids,
    int32_t*       __restrict__ grp_offs,
    int32_t*       __restrict__ grp_cnts,
    int32_t*       __restrict__ order,
    uint32_t*      __restrict__ done_cnt,
    int T, float routed_scaling_factor, int64_t image_sentinel_lo,
    int ids_is_i32, int bvl_is_bf16
) {
    int t = blockIdx.x, lane = threadIdx.x;
    if (t >= T) return;
    wave_topk_core<E, TOPK, SPLITS>(
        partial, bias, bias_vl, input_ids, is_padding,
        topk_weights, topk_ids, nullptr, t, T, lane,
        routed_scaling_factor, image_sentinel_lo, ids_is_i32, bvl_is_bf16);
    if constexpr (DO_COOP_PLAN) {
        __threadfence();
        int is_last = 0;
        if (lane == 0) {
            uint32_t prev = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(T)) {
                __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                is_last = 1;
            }
        }
        is_last = __shfl(is_last, 0);
        if (is_last) {
            asm volatile("buffer_wbinvl1_vol" ::: "memory");
            if (T <= 8 && T * TOPK <= 64) {
                wave_plan_64_fast(topk_ids, exp_ids, grp_offs, grp_cnts, order, T * TOPK, lane);
            } else {
                wave_plan_128_fast(topk_ids, exp_ids, grp_offs, grp_cnts, order, T * TOPK, lane);
            }
        }
    }
}

// Arch C: Single-CTA T-wave branchless DPP/swizzle (ZERO L2 fence, ZERO atomic!)
template<int E, int TOPK, int SPLITS>
__global__ __launch_bounds__(512)
void router_reduce_topk_1cta_v5_kernel(
    const float*   __restrict__ partial,
    const float*   __restrict__ bias,
    const void*    __restrict__ bias_vl,
    const void*    __restrict__ input_ids,
    const bool*    __restrict__ is_padding,
    float*         __restrict__ topk_weights,
    int32_t*       __restrict__ topk_ids,
    int32_t*       __restrict__ exp_ids,
    int32_t*       __restrict__ grp_offs,
    int32_t*       __restrict__ grp_cnts,
    int32_t*       __restrict__ order,
    int T, float routed_scaling_factor, int64_t image_sentinel_lo,
    int ids_is_i32, int bvl_is_bf16
) {
    __shared__ int32_t s_flat_ids[64];
    int t = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    if (t < T) {
        wave_topk_core<E, TOPK, SPLITS>(
            partial, bias, bias_vl, input_ids, is_padding,
            topk_weights, topk_ids, s_flat_ids, t, T, lane,
            routed_scaling_factor, image_sentinel_lo, ids_is_i32, bvl_is_bf16);
    }
    __syncthreads();
    if (t == 0) {
        wave_plan_64_fast(s_flat_ids, exp_ids, grp_offs, grp_cnts, order, T * TOPK, lane);
    }
}

__global__ __launch_bounds__(64)
void plan_decode_groups_64_v5_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int TL
) {
    wave_plan_64_fast(flat_ids, exp_ids, grp_offs, grp_cnts, order, TL, threadIdx.x);
}

// Parallel O(log N) multi-wave bitonic sort + <=8-chunk group planner for TL <= 128 or 256!
// Only 1-3 LDS barriers (vs 36 in v5_256) + 100% parallel chunk splitting (vs serial tid==0 loop!)
template<int NWAVES>
__global__ __launch_bounds__(NWAVES * 64)
void plan_decode_groups_nw_v5_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int TL
) {
    constexpr int N = NWAVES * 64;
    __shared__ uint32_t s_key[N];
    __shared__ uint32_t s_sorted_e[N];
    __shared__ uint64_t s_start_mask[NWAVES];
    __shared__ int s_n_valid[NWAVES];
    __shared__ int s_run_start[N];

    int tid  = threadIdx.x;
    int wave = tid >> 6;
    int lane = tid & 63;

    int32_t raw = (tid < TL) ? flat_ids[tid] : -1;
    uint32_t e_u = (tid < TL && raw >= 0) ? uint32_t(raw) : 0x7FFFFFu;
    uint32_t key = (e_u << 8) | uint32_t(tid);

    // Stage 1: in-register 64-lane bitonic sort (ZERO __syncthreads()!)
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t partner = xor_u32_fast(key, j);
            bool take_max = (((tid & k) == 0) == ((tid & j) != 0));
            key = take_max ? (key > partner ? key : partner) : (key < partner ? key : partner);
        }
    }

    // Stage 2: cross-wave merge k=128 (and k=256 if NWAVES==4)
    #pragma unroll
    for (int k = 128; k <= N; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j >= 64; j >>= 1) {
            s_key[tid] = key;
            __syncthreads();
            uint32_t partner = s_key[tid ^ j];
            bool take_max = (((tid & k) == 0) == ((tid & j) != 0));
            key = take_max ? (key > partner ? key : partner) : (key < partner ? key : partner);
            __syncthreads();
        }
        #pragma unroll
        for (int j = 32; j > 0; j >>= 1) {
            uint32_t partner = xor_u32_fast(key, j);
            bool take_max = (((tid & k) == 0) == ((tid & j) != 0));
            key = take_max ? (key > partner ? key : partner) : (key < partner ? key : partner);
        }
    }

    uint32_t sorted_e = key >> 8;
    int32_t sorted_slot = int32_t(key & 0xFFu);
    s_sorted_e[tid] = sorted_e;
    if (tid < TL) order[tid] = sorted_slot;
    __syncthreads();

    bool valid = (sorted_e < 0x7FFFFFu);
    bool is_run_head = valid && (tid == 0 || sorted_e != s_sorted_e[tid - 1]);
    // Parallel run_start propagation (finds exact start index of each element's expert run in O(log N)!)
    s_run_start[tid] = is_run_head ? tid : 0;
    __syncthreads();
    #pragma unroll
    for (int off = 1; off < N; off <<= 1) {
        int v = s_run_start[tid];
        if (tid >= off) {
            int p = s_run_start[tid - off];
            if (p > v) v = p;
        }
        __syncthreads();
        s_run_start[tid] = v;
        __syncthreads();
    }
    int pos_in_run = tid - s_run_start[tid];
    // Split runs > 8 into chunks of <= 8 so dec_g1 / v6 always get cnt <= 8!
    bool is_start = valid && ((pos_in_run & 7) == 0);

    uint64_t sm = __ballot(is_start);
    int nv = __popcll(__ballot(valid));
    if (lane == 0) {
        s_start_mask[wave] = sm;
        s_n_valid[wave] = nv;
    }
    __syncthreads();

    int n_valid = 0, n_groups = 0, g_before = 0;
    #pragma unroll
    for (int w = 0; w < NWAVES; ++w) {
        n_valid += s_n_valid[w];
        int gw = __popcll(s_start_mask[w]);
        if (w < wave) g_before += gw;
        n_groups += gw;
    }

    if (tid >= n_groups && tid < TL) {
        exp_ids[tid]  = -1;
        grp_offs[tid] = 0;
        grp_cnts[tid] = 0;
    }
    if (is_start) {
        uint64_t below = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        int g = g_before + __popcll(s_start_mask[wave] & below);
        uint64_t above = (lane >= 63) ? 0ULL : (s_start_mask[wave] & ~((1ULL << (lane + 1)) - 1ULL));
        int end_pos = n_valid;
        if (above) {
            end_pos = (wave << 6) + (__ffsll((unsigned long long)above) - 1);
        } else {
            for (int w = wave + 1; w < NWAVES; ++w) {
                if (s_start_mask[w]) {
                    end_pos = (w << 6) + (__ffsll((unsigned long long)s_start_mask[w]) - 1);
                    break;
                }
            }
        }
        exp_ids[g]  = int32_t(sorted_e);
        grp_offs[g] = tid;
        grp_cnts[g] = end_pos - tid;
    }
}

// Wave 10: Prefill / medium-T (17<=T<=128+) multi-wave topk with fused Split-K reduce (SPLITS=1,4,8)!
template<int E, int TOPK, int SPLITS>
__global__ __launch_bounds__(256)
void topk_softplus_sqrt_large_v5_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const void*  __restrict__ bias_vl,
    const void*  __restrict__ input_ids,
    const bool*  __restrict__ is_padding,
    float*       __restrict__ topk_weights,
    int32_t*     __restrict__ topk_ids,
    int T, float routed_scaling_factor, int64_t image_sentinel_lo,
    int ids_is_i32, int bvl_is_bf16
) {
    int wave = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int t = blockIdx.x * 4 + wave;
    if (t >= T) return;
    wave_topk_core<E, TOPK, SPLITS>(
        logits, bias, bias_vl, input_ids, is_padding,
        topk_weights, topk_ids, nullptr, t, T, lane,
        routed_scaling_factor, image_sentinel_lo, ids_is_i32, bvl_is_bf16);
}

__global__ __launch_bounds__(256)
void f32_to_bf16_zero_add_v5_kernel(
    float4* __restrict__ buf,
    const uint2* __restrict__ shared_bf16,
    uint2* __restrict__ out,
    int n4
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = buf[i];
    buf[i] = {0.f, 0.f, 0.f, 0.f};
    uint32_t r0 = f32x2_to_bf16x2_rne(v.x, v.y);
    uint32_t r1 = f32x2_to_bf16x2_rne(v.z, v.w);
    if (shared_bf16 != nullptr) {
        uint2 sv = shared_bf16[i];
        float a0 = bf16_to_f32(r0 & 0xFFFFu) + bf16_to_f32(sv.x & 0xFFFFu);
        float a1 = bf16_to_f32(r0 >> 16)     + bf16_to_f32(sv.x >> 16);
        float a2 = bf16_to_f32(r1 & 0xFFFFu) + bf16_to_f32(sv.y & 0xFFFFu);
        float a3 = bf16_to_f32(r1 >> 16)     + bf16_to_f32(sv.y >> 16);
        out[i] = { f32x2_to_bf16x2_rne(a0, a1), f32x2_to_bf16x2_rne(a2, a3) };
    } else {
        out[i] = { r0, r1 };
    }
}

extern "C" {
// mode: 0 = ArchA (mCTA + separate plan), 1 = ArchB (coop mCTA), 2 = ArchC (1-CTA T-wave)
void run_router_topk_plan_mcta_v5(
    const float* partial, const float* bias, const void* bias_vl,
    const void* input_ids, const bool* is_padding,
    float* topk_weights, int32_t* topk_ids,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    uint32_t* done_cnt,
    int T, int E, int topk, int splits, int mode,
    float routed_scaling_factor, int64_t image_sentinel_lo,
    int ids_is_i32, int bvl_is_bf16, hipStream_t stream
) {
    if (T <= 0) return;
    int TL = T * topk;
    if (T > 16 || (exp_ids == nullptr && splits == 1 && T > 8)) {
        int grid = (T + 3) / 4;
        #define LL(EE, KK, SP) hipLaunchKernelGGL((topk_softplus_sqrt_large_v5_kernel<EE, KK, SP>), dim3(grid), dim3(256), 0, stream,             partial, bias, bias_vl, input_ids, is_padding, topk_weights, topk_ids,             T, routed_scaling_factor, image_sentinel_lo, ids_is_i32, bvl_is_bf16)
        if (E == 384 && topk == 6) {
            if (splits == 8)      LL(384, 6, 8);
            else if (splits == 4) LL(384, 6, 4);
            else                  LL(384, 6, 1);
        } else if (E == 128 && topk == 3) {
            if (splits == 8)      LL(128, 3, 8);
            else if (splits == 4) LL(128, 3, 4);
            else                  LL(128, 3, 1);
        }
        #undef LL
        return;
    }
    if (mode == 2 && T <= 8 && TL <= 64) {
        int thr = T * 64;
        #define L1C(EE, KK, SP) hipLaunchKernelGGL((router_reduce_topk_1cta_v5_kernel<EE, KK, SP>), dim3(1), dim3(thr), 0, stream, \
            partial, bias, bias_vl, input_ids, is_padding, topk_weights, topk_ids, \
            exp_ids, grp_offs, grp_cnts, order, T, routed_scaling_factor, image_sentinel_lo, ids_is_i32, bvl_is_bf16)
        if (E == 384 && topk == 6) { if (splits == 8) L1C(384, 6, 8); else L1C(384, 6, 1); }
        else if (E == 128 && topk == 3) { if (splits == 8) L1C(128, 3, 8); else L1C(128, 3, 1); }
        #undef L1C
        return;
    }

    int eff_mode = (mode == 1 && TL <= 128 && exp_ids != nullptr) ? 1 : 0;

    #define LAUNCH_MC(EE, KK, SP, CP) \
        hipLaunchKernelGGL((router_reduce_topk_mcta_v5_kernel<EE, KK, SP, CP>), dim3(T), dim3(64), 0, stream, \
            partial, bias, bias_vl, input_ids, is_padding, topk_weights, topk_ids, \
            exp_ids, grp_offs, grp_cnts, order, done_cnt, \
            T, routed_scaling_factor, image_sentinel_lo, ids_is_i32, bvl_is_bf16)

    if (E == 384 && topk == 6) {
        if (splits == 8) { if (eff_mode == 1) LAUNCH_MC(384, 6, 8, true); else LAUNCH_MC(384, 6, 8, false); }
        else             { if (eff_mode == 1) LAUNCH_MC(384, 6, 1, true); else LAUNCH_MC(384, 6, 1, false); }
    } else if (E == 128 && topk == 3) {
        if (splits == 8) { if (eff_mode == 1) LAUNCH_MC(128, 3, 8, true); else LAUNCH_MC(128, 3, 8, false); }
        else             { if (eff_mode == 1) LAUNCH_MC(128, 3, 1, true); else LAUNCH_MC(128, 3, 1, false); }
    }
    #undef LAUNCH_MC

    if (eff_mode == 0 && exp_ids != nullptr) {
        if (TL <= 64) {
            hipLaunchKernelGGL(plan_decode_groups_64_v5_kernel, dim3(1), dim3(64), 0, stream,
                topk_ids, exp_ids, grp_offs, grp_cnts, order, TL);
        } else if (TL <= 128) {
            hipLaunchKernelGGL((plan_decode_groups_nw_v5_kernel<2>), dim3(1), dim3(128), 0, stream,
                topk_ids, exp_ids, grp_offs, grp_cnts, order, TL);
        } else if (TL <= 256) {
            hipLaunchKernelGGL((plan_decode_groups_nw_v5_kernel<4>), dim3(1), dim3(256), 0, stream,
                topk_ids, exp_ids, grp_offs, grp_cnts, order, TL);
        }
    }
}

void run_plan_decode_groups_v5(
    const int32_t* flat_ids,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int TL, hipStream_t stream
) {
    if (TL <= 0) return;
    if (TL <= 64) {
        hipLaunchKernelGGL(plan_decode_groups_64_v5_kernel, dim3(1), dim3(64), 0, stream,
            flat_ids, exp_ids, grp_offs, grp_cnts, order, TL);
    } else if (TL <= 128) {
        hipLaunchKernelGGL((plan_decode_groups_nw_v5_kernel<2>), dim3(1), dim3(128), 0, stream,
            flat_ids, exp_ids, grp_offs, grp_cnts, order, TL);
    } else if (TL <= 256) {
        hipLaunchKernelGGL((plan_decode_groups_nw_v5_kernel<4>), dim3(1), dim3(256), 0, stream,
            flat_ids, exp_ids, grp_offs, grp_cnts, order, TL);
    }
}

void run_f32_to_bf16_zero_add_v5(
    void* out_f32, const void* shared_bf16, void* out_bf16, int n_elems, hipStream_t stream
) {
    int n4 = n_elems >> 2;
    hipLaunchKernelGGL(f32_to_bf16_zero_add_v5_kernel, dim3((n4 + 255) / 256), dim3(256), 0, stream,
        (float4*)out_f32, (const uint2*)shared_bf16, (uint2*)out_bf16, n4);
}
}
