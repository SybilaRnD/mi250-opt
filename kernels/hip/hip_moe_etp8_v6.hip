#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

// =========================================================================
// WAVE 4 PRODUCTION ETP8 MXFP4 MoE LIBRARY (V6) for MI250 (gfx90a):
//   - Preserves all Wave 3 V5 symbols + adds:
//     1. skip_plan mode (for fused router_reduce + topk + plan -> -0.65ms/round!)
//     2. Zero-LDS v_perm_b32 GEMM2 (29.5us vs 31.6us V5 -> -84us/round!)
//     3. Draft GEMM1 SPLIT_K=2 (32.9us vs 35.0us V5!)
//     4. Fused prefill moe_sum_k_add_bf16_v6 (cache3 + shared_out -> -11ms on 16K prefill!)
// =========================================================================

__device__ __forceinline__ uint16_t f32_to_bf16_fast(float x) {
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
__device__ __forceinline__ float fast_swiglu(float g, float u, float limit) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    float sig = __builtin_amdgcn_rcpf(1.0f + exp2f(-g * 1.4426950408889634f));
    return (g * sig) * u;
}
__device__ __forceinline__ Float4 fma_f32x4_pk(Float4 acc, Float4 blk, float sc) {
    Float2 s2 = {sc, sc};
    Float2 a0 = {acc[0], acc[1]}; Float2 b0 = {blk[0], blk[1]}; a0 += b0 * s2;
    Float2 a1 = {acc[2], acc[3]}; Float2 b1 = {blk[2], blk[3]}; a1 += b1 * s2;
    return {a0[0], a0[1], a1[0], a1[1]};
}

#define E2M1_ROW(H) \
    ((H)<<16)|0x0000u, ((H)<<16)|0x3F00u, ((H)<<16)|0x3F80u, ((H)<<16)|0x3FC0u, \
    ((H)<<16)|0x4000u, ((H)<<16)|0x4040u, ((H)<<16)|0x4080u, ((H)<<16)|0x40C0u, \
    ((H)<<16)|0x8000u, ((H)<<16)|0xBF00u, ((H)<<16)|0xBF80u, ((H)<<16)|0xBFC0u, \
    ((H)<<16)|0xC000u, ((H)<<16)|0xC040u, ((H)<<16)|0xC080u, ((H)<<16)|0xC0C0u

__constant__ uint32_t C_E2M1_LUT[256] = {
    E2M1_ROW(0x0000u), E2M1_ROW(0x3F00u), E2M1_ROW(0x3F80u), E2M1_ROW(0x3FC0u),
    E2M1_ROW(0x4000u), E2M1_ROW(0x4040u), E2M1_ROW(0x4080u), E2M1_ROW(0x40C0u),
    E2M1_ROW(0x8000u), E2M1_ROW(0xBF00u), E2M1_ROW(0xBF80u), E2M1_ROW(0xBFC0u),
    E2M1_ROW(0xC000u), E2M1_ROW(0xC040u), E2M1_ROW(0xC080u), E2M1_ROW(0xC0C0u)
};
#undef E2M1_ROW

__device__ __forceinline__ Bf16x4 decode_4_lut(const uint32_t* s_lut, uint32_t w16) {
    uint2 p = { s_lut[w16 & 0xFFu], s_lut[(w16 >> 8) & 0xFFu] };
    return __builtin_bit_cast(Bf16x4, p);
}

__device__ __forceinline__ void decode_8_perm(uint32_t w32, Bf16x4& out_lo, Bf16x4& out_hi) {
    uint32_t e_nibs = w32 & 0x0F0F0F0Fu;
    uint32_t o_nibs = (w32 >> 4) & 0x0F0F0F0Fu;
    uint32_t sel_e = e_nibs & 0x07070707u;
    uint32_t sgn_e = (e_nibs & 0x08080808u) << 4;
    uint32_t hi_e  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_e) | sgn_e;
    uint32_t lo_e  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_e);
    uint32_t sel_o = o_nibs & 0x07070707u;
    uint32_t sgn_o = (o_nibs & 0x08080808u) << 4;
    uint32_t hi_o  = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, sel_o) | sgn_o;
    uint32_t lo_o  = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, sel_o);
    uint32_t hi0 = __builtin_amdgcn_perm(hi_o, hi_e, 0x05010400u);
    uint32_t lo0 = __builtin_amdgcn_perm(lo_o, lo_e, 0x05010400u);
    uint2 p0 = { __builtin_amdgcn_perm(hi0, lo0, 0x05010400u), __builtin_amdgcn_perm(hi0, lo0, 0x07030602u) };
    out_lo = __builtin_bit_cast(Bf16x4, p0);
    uint32_t hi1 = __builtin_amdgcn_perm(hi_o, hi_e, 0x07030602u);
    uint32_t lo1 = __builtin_amdgcn_perm(lo_o, lo_e, 0x07030602u);
    uint2 p1 = { __builtin_amdgcn_perm(hi1, lo1, 0x05010400u), __builtin_amdgcn_perm(hi1, lo1, 0x07030602u) };
    out_hi = __builtin_bit_cast(Bf16x4, p1);
}

__global__ void prepack_unified_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ s_in,
    uint2* __restrict__ w_out, uint8_t* __restrict__ s_out,
    int E, int N, int K
) {
    int e = blockIdx.z, ng = blockIdx.y, kb = blockIdx.x, col = threadIdx.x;
    int n = ng * 32 + col;
    int kb_total = K / 32, n_groups = N / 32;
    if (n >= N) return;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(
        w_in + (int64_t(e) * N + n) * (K / 2) + kb * 16);
    uint2 lo = { uint32_t(src[0]) | (uint32_t(src[2]) << 16), uint32_t(src[4]) | (uint32_t(src[6]) << 16) };
    uint2 hi = { uint32_t(src[1]) | (uint32_t(src[3]) << 16), uint32_t(src[5]) | (uint32_t(src[7]) << 16) };
    int64_t base = ((int64_t(e) * n_groups + ng) * kb_total + kb);
    w_out[base * 64 + col]      = lo;
    w_out[base * 64 + 32 + col] = hi;
    s_out[base * 32 + col]      = s_in[(int64_t(e) * N + n) * kb_total + kb];
}

__global__ __launch_bounds__(64)
void plan_decode_groups_v5_64_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids, int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts, int32_t* __restrict__ order, int TL
) {
    int lane = threadIdx.x;
    int32_t raw = (lane < TL) ? flat_ids[lane] : -1;
    uint32_t e_u = (lane < TL && raw >= 0) ? uint32_t(raw) : 0x7FFFFFu;
    uint32_t key = (e_u << 8) | uint32_t(lane);
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t partner = __shfl_xor(key, j);
            bool asc = ((lane & k) == 0);
            bool is_upper = ((lane & j) != 0);
            bool take_max = (asc == is_upper);
            key = take_max ? (key > partner ? key : partner) : (key < partner ? key : partner);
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
    if (lane >= n_groups && lane < TL) { exp_ids[lane] = -1; grp_offs[lane] = 0; grp_cnts[lane] = 0; }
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

__global__ __launch_bounds__(256)
void plan_decode_groups_v5_256_kernel(
    const int32_t* __restrict__ flat_ids,
    int32_t* __restrict__ exp_ids, int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts, int32_t* __restrict__ order, int TL
) {
    __shared__ int32_t s_id[256], s_slot[256];
    int tid = threadIdx.x;
    s_id[tid] = (tid < TL) ? flat_ids[tid] : 0x7fffffff;
    s_slot[tid] = tid;
    __syncthreads();
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0);
                int a = s_id[tid], b = s_id[ixj], sa = s_slot[tid], sb = s_slot[ixj];
                if (asc ? (a > b || (a == b && sa > sb)) : (a < b || (a == b && sa < sb))) {
                    s_id[tid] = b; s_id[ixj] = a; s_slot[tid] = sb; s_slot[ixj] = sa;
                }
            }
            __syncthreads();
        }
    }
    if (tid < TL) { order[tid] = s_slot[tid]; exp_ids[tid] = -1; grp_offs[tid] = 0; grp_cnts[tid] = 0; }
    __syncthreads();
    if (tid == 0) {
        int g = 0, i = 0;
        while (i < TL) {
            int e = s_id[i];
            if (e < 0 || e == 0x7fffffff) { ++i; continue; }
            int j = i + 1;
            while (j < TL && s_id[j] == e) ++j;
            for (int off = i; off < j; off += 8) {
                exp_ids[g] = e; grp_offs[g] = off;
                grp_cnts[g] = (j - off < 8) ? (j - off) : 8;
                ++g;
            }
            i = j;
        }
    }
}

__global__ void count_experts_kernel(const int32_t* __restrict__ flat_ids, int32_t* __restrict__ cnt, int TL, int E) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TL) { int e = flat_ids[i]; if (e >= 0 && e < E) atomicAdd(&cnt[e], 1); }
}

__global__ __launch_bounds__(512)
void build_prefill_tiles_kernel(
    const int32_t* __restrict__ cnt, int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_off, int32_t* __restrict__ tile_cnt,
    int E, int BM, int max_tiles
) {
    __shared__ int32_t s_cnt[512], s_off[512], s_ntiles[512], s_tbase[512];
    int tid = threadIdx.x;
    int c = (tid < E) ? cnt[tid] : 0;
    s_cnt[tid] = c; s_ntiles[tid] = (c + BM - 1) / BM;
    __syncthreads();
    if (tid == 0) {
        int off = 0, tb = 0;
        for (int e = 0; e < E; ++e) { s_off[e] = off; s_tbase[e] = tb; off += s_cnt[e]; tb += s_ntiles[e]; }
        s_tbase[E] = tb;
    }
    __syncthreads();
    int total_tiles = s_tbase[E];
    if (tid < E) {
        int tb = s_tbase[tid], nt = s_ntiles[tid], base_off = s_off[tid], rem = s_cnt[tid];
        for (int t = 0; t < nt; ++t) {
            int take = (rem > BM) ? BM : rem;
            tile_exp[tb + t] = tid; tile_off[tb + t] = base_off + t * BM; tile_cnt[tb + t] = take;
            rem -= take;
        }
    }
    for (int t = total_tiles + tid; t < max_tiles; t += blockDim.x) {
        tile_exp[t] = -1; tile_off[t] = 0; tile_cnt[t] = 0;
    }
}

template<int K_DIM, int I_DIM, int WAVES, int GRID_SP>
__global__ __launch_bounds__(WAVES * 64)
void mxfp4_dec_gemm1_lut_v6(
    const uint4* __restrict__ x_u4, const uint2* __restrict__ w_u, const uint8_t* __restrict__ s_u,
    const int32_t* __restrict__ exp_ids, const int32_t* __restrict__ grp_offs,
    const int32_t* __restrict__ grp_cnts, const int32_t* __restrict__ order,
    void* __restrict__ out_ptr, int TL, int topk, float limit
) {
    int ng_g = blockIdx.x, gid = blockIdx.y, gsp = (GRID_SP > 1) ? blockIdx.z : 0;
    int e = exp_ids[gid];
    if (e < 0) return;
    int cnt = grp_cnts[gid];
    if (cnt <= 0) return;
    int row0 = grp_offs[gid];

    int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, half = lane >> 5, lcol = lane & 31;
    __shared__ uint32_t s_lut[256];
    __shared__ float s_red[WAVES][8][64];
    if (tid < 256) s_lut[tid] = C_E2M1_LUT[tid];
    __syncthreads();

    constexpr int KB_TOTAL = K_DIM / 32, I_GROUPS = I_DIM / 32, N_GROUPS32 = 2 * I_GROUPS;
    int ng32 = half ? (I_GROUPS + ng_g) : ng_g;
    int total_w = GRID_SP * WAVES, my_w = gsp * WAVES + wave;
    int kb_start = (my_w * KB_TOTAL) / total_w, kb_end = ((my_w + 1) * KB_TOTAL) / total_w;

    int tok0 = 0, valid0 = (lane < 4 && lane < cnt) ? 1 : 0;
    if (valid0) tok0 = order[row0 + lane] / topk;
    int64_t x0_base = int64_t(tok0) * (K_DIM / 8);
    int64_t w_base  = (int64_t(e) * N_GROUPS32 + ng32) * KB_TOTAL;

    uint2 wlo_n = w_u[(w_base + kb_start) * 64 + lcol];
    uint2 whi_n = w_u[(w_base + kb_start) * 64 + 32 + lcol];
    uint8_t sb_n = s_u[(w_base + kb_start) * 32 + lcol];
    Float4 res0 = {0.f,0.f,0.f,0.f}, res1 = {0.f,0.f,0.f,0.f};

    if (cnt <= 4) {
        for (int kb = kb_start; kb < kb_end; ++kb) {
            uint2 wlo = wlo_n, whi = whi_n;
            float sc = (sb_n == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(sb_n) << 23);
            if (kb + 1 < kb_end) {
                wlo_n = w_u[(w_base + kb + 1) * 64 + lcol];
                whi_n = w_u[(w_base + kb + 1) * 64 + 32 + lcol];
                sb_n  = s_u[(w_base + kb + 1) * 32 + lcol];
            }
            int k8 = kb * 4;
            uint4 xv0 = valid0 ? x_u4[x0_base + k8 + 0] : make_uint4(0,0,0,0);
            uint4 xv1 = valid0 ? x_u4[x0_base + k8 + 1] : make_uint4(0,0,0,0);
            uint4 xv2 = valid0 ? x_u4[x0_base + k8 + 2] : make_uint4(0,0,0,0);
            uint4 xv3 = valid0 ? x_u4[x0_base + k8 + 3] : make_uint4(0,0,0,0);
            Float4 blk = {0.f,0.f,0.f,0.f};
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv0.x, xv0.y)), decode_4_lut(s_lut, wlo.x & 0xFFFFu), blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv0.z, xv0.w)), decode_4_lut(s_lut, whi.x & 0xFFFFu), blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv1.x, xv1.y)), decode_4_lut(s_lut, wlo.x >> 16),      blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv1.z, xv1.w)), decode_4_lut(s_lut, whi.x >> 16),      blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv2.x, xv2.y)), decode_4_lut(s_lut, wlo.y & 0xFFFFu), blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv2.z, xv2.w)), decode_4_lut(s_lut, whi.y & 0xFFFFu), blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv3.x, xv3.y)), decode_4_lut(s_lut, wlo.y >> 16),      blk, 4, 0, 0);
            blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xv3.z, xv3.w)), decode_4_lut(s_lut, whi.y >> 16),      blk, 4, 0, 0);
            res0 = fma_f32x4_pk(res0, blk, sc);
            __builtin_amdgcn_iglp_opt(1);
        }
    } else {
        int tok1 = 0, valid1 = (lane < 4 && lane + 4 < cnt) ? 1 : 0;
        if (valid1) tok1 = order[row0 + lane + 4] / topk;
        int64_t x1_base = int64_t(tok1) * (K_DIM / 8);
        for (int kb = kb_start; kb < kb_end; ++kb) {
            uint2 wlo = wlo_n, whi = whi_n;
            float sc = (sb_n == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(sb_n) << 23);
            if (kb + 1 < kb_end) {
                wlo_n = w_u[(w_base + kb + 1) * 64 + lcol];
                whi_n = w_u[(w_base + kb + 1) * 64 + 32 + lcol];
                sb_n  = s_u[(w_base + kb + 1) * 32 + lcol];
            }
            int k8 = kb * 4;
            uint32_t ws[8] = {wlo.x & 0xFFFFu, whi.x & 0xFFFFu, wlo.x >> 16, whi.x >> 16,
                              wlo.y & 0xFFFFu, whi.y & 0xFFFFu, wlo.y >> 16, whi.y >> 16};
            Float4 blk0 = {0.f,0.f,0.f,0.f}, blk1 = {0.f,0.f,0.f,0.f};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint4 xa = valid0 ? x_u4[x0_base + k8 + g] : make_uint4(0,0,0,0);
                uint4 xb = valid1 ? x_u4[x1_base + k8 + g] : make_uint4(0,0,0,0);
                Bf16x4 b0 = decode_4_lut(s_lut, ws[g * 2]), b1 = decode_4_lut(s_lut, ws[g * 2 + 1]);
                blk0 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xa.x, xa.y)), b0, blk0, 4, 0, 0);
                blk1 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xb.x, xb.y)), b0, blk1, 4, 0, 0);
                blk0 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xa.z, xa.w)), b1, blk0, 4, 0, 0);
                blk1 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xb.z, xb.w)), b1, blk1, 4, 0, 0);
            }
            res0 = fma_f32x4_pk(res0, blk0, sc);
            res1 = fma_f32x4_pk(res1, blk1, sc);
            __builtin_amdgcn_iglp_opt(1);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) s_red[wave][i][lane] = res0[i];
    if (cnt > 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_red[wave][4 + i][lane] = res1[i];
    }
    __syncthreads();
    if (wave != 0) return;

    int out_col = ng_g * 32 + lcol;
    if constexpr (GRID_SP == 1) {
        uint16_t* inter = reinterpret_cast<uint16_t*>(out_ptr);
        for (int i = 0; i < cnt; ++i) {
            float v = s_red[0][i][lane];
            #pragma unroll
            for (int w = 1; w < WAVES; ++w) v += s_red[w][i][lane];
            float u = __shfl_xor(v, 32);
            if (half == 0) inter[int64_t(row0 + i) * I_DIM + out_col] = f32_to_bf16_fast(fast_swiglu(v, u, limit));
        }
    } else {
        float* part = reinterpret_cast<float*>(out_ptr);
        int64_t sp_stride = int64_t(TL) * (2 * I_DIM);
        int pcol = half * I_DIM + out_col;
        for (int i = 0; i < cnt; ++i) {
            float v = s_red[0][i][lane];
            #pragma unroll
            for (int w = 1; w < WAVES; ++w) v += s_red[w][i][lane];
            part[int64_t(gsp) * sp_stride + int64_t(row0 + i) * (2 * I_DIM) + pcol] = v;
        }
    }
}

template<int I_DIM, int GRID_SP>
__global__ __launch_bounds__(256)
void swiglu_splitk_reduce_v6(const float* __restrict__ part, uint16_t* __restrict__ inter, int TL, float limit) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= TL * I_DIM) return;
    int row = idx / I_DIM, col = idx - row * I_DIM;
    int64_t sp_stride = int64_t(TL) * (2 * I_DIM), g_off = int64_t(row) * (2 * I_DIM) + col;
    float g = part[g_off], u = part[g_off + I_DIM];
    #pragma unroll
    for (int s = 1; s < GRID_SP; ++s) {
        g += part[int64_t(s) * sp_stride + g_off];
        u += part[int64_t(s) * sp_stride + g_off + I_DIM];
    }
    inter[idx] = f32_to_bf16_fast(fast_swiglu(g, u, limit));
}

// Silicon-winning ZERO-LDS v_perm_b32 GEMM2 (npw=1: 29.54us vs 31.57us V5!)
template<int K_DIM, int N_DIM, int N_PER_WAVE, int USE_PERM>
__global__ __launch_bounds__(256)
void mxfp4_dec_gemm2_v6(
    const uint4* __restrict__ inter_u4, const uint2* __restrict__ w_u, const uint8_t* __restrict__ s_u,
    const int32_t* __restrict__ exp_ids, const int32_t* __restrict__ grp_offs,
    const int32_t* __restrict__ grp_cnts, const int32_t* __restrict__ order,
    const float* __restrict__ slot_w, float* __restrict__ out_f32, int topk
) {
    int cta_n = blockIdx.x, gid = blockIdx.y;
    int e = exp_ids[gid]; if (e < 0) return;
    int cnt = grp_cnts[gid]; if (cnt <= 0) return;
    int row0 = grp_offs[gid];

    int tid = threadIdx.x, wave = tid >> 6, lane = tid & 63, half = lane >> 5, lcol = lane & 31;
    __shared__ uint32_t s_lut[USE_PERM ? 1 : 256];
    if constexpr (!USE_PERM) { s_lut[tid] = C_E2M1_LUT[tid]; __syncthreads(); }

    constexpr int KB_TOTAL = K_DIM / 32, N_GROUPS32 = N_DIM / 32;
    int valid0 = (lane < 4 && lane < cnt) ? 1 : 0;
    int64_t a0_base = int64_t(row0 + (valid0 ? lane : 0)) * (K_DIM / 8);

    int ng64_base = (cta_n * 4 + wave) * N_PER_WAVE;
    int64_t w_base[N_PER_WAVE];
    uint2 wlo_n[N_PER_WAVE], whi_n[N_PER_WAVE];
    uint8_t sb_n[N_PER_WAVE];
    #pragma unroll
    for (int np = 0; np < N_PER_WAVE; ++np) {
        int ng32 = (ng64_base + np) * 2 + half;
        w_base[np] = (int64_t(e) * N_GROUPS32 + ng32) * KB_TOTAL;
        wlo_n[np] = w_u[w_base[np] * 64 + lcol];
        whi_n[np] = w_u[w_base[np] * 64 + 32 + lcol];
        sb_n[np]  = s_u[w_base[np] * 32 + lcol];
    }
    Float4 res0[N_PER_WAVE];
    #pragma unroll
    for (int np = 0; np < N_PER_WAVE; ++np) res0[np] = {0.f,0.f,0.f,0.f};

    if (cnt <= 4) {
        #pragma unroll 1
        for (int kb = 0; kb < KB_TOTAL; ++kb) {
            uint2 wlo[N_PER_WAVE], whi[N_PER_WAVE];
            float sc[N_PER_WAVE];
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) {
                wlo[np] = wlo_n[np]; whi[np] = whi_n[np];
                sc[np] = (sb_n[np] == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(sb_n[np]) << 23);
                if (kb + 1 < KB_TOTAL) {
                    wlo_n[np] = w_u[(w_base[np] + kb + 1) * 64 + lcol];
                    whi_n[np] = w_u[(w_base[np] + kb + 1) * 64 + 32 + lcol];
                    sb_n[np]  = s_u[(w_base[np] + kb + 1) * 32 + lcol];
                }
            }
            int k8 = kb * 4;
            uint4 xv0 = valid0 ? inter_u4[a0_base + k8 + 0] : make_uint4(0,0,0,0);
            uint4 xv1 = valid0 ? inter_u4[a0_base + k8 + 1] : make_uint4(0,0,0,0);
            uint4 xv2 = valid0 ? inter_u4[a0_base + k8 + 2] : make_uint4(0,0,0,0);
            uint4 xv3 = valid0 ? inter_u4[a0_base + k8 + 3] : make_uint4(0,0,0,0);
            Bf16x4 a0 = __builtin_bit_cast(Bf16x4, make_uint2(xv0.x, xv0.y));
            Bf16x4 a1 = __builtin_bit_cast(Bf16x4, make_uint2(xv0.z, xv0.w));
            Bf16x4 a2 = __builtin_bit_cast(Bf16x4, make_uint2(xv1.x, xv1.y));
            Bf16x4 a3 = __builtin_bit_cast(Bf16x4, make_uint2(xv1.z, xv1.w));
            Bf16x4 a4 = __builtin_bit_cast(Bf16x4, make_uint2(xv2.x, xv2.y));
            Bf16x4 a5 = __builtin_bit_cast(Bf16x4, make_uint2(xv2.z, xv2.w));
            Bf16x4 a6 = __builtin_bit_cast(Bf16x4, make_uint2(xv3.x, xv3.y));
            Bf16x4 a7 = __builtin_bit_cast(Bf16x4, make_uint2(xv3.z, xv3.w));
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) {
                Float4 blk = {0.f,0.f,0.f,0.f};
                if constexpr (USE_PERM) {
                    Bf16x4 b0, b2, b1, b3, b4, b6, b5, b7;
                    decode_8_perm(wlo[np].x, b0, b2); decode_8_perm(whi[np].x, b1, b3);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a0, b0, blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a1, b1, blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a2, b2, blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a3, b3, blk, 4, 0, 0);
                    decode_8_perm(wlo[np].y, b4, b6); decode_8_perm(whi[np].y, b5, b7);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a4, b4, blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a5, b5, blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a6, b6, blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a7, b7, blk, 4, 0, 0);
                } else {
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a0, decode_4_lut(s_lut, wlo[np].x & 0xFFFFu), blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a1, decode_4_lut(s_lut, whi[np].x & 0xFFFFu), blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a2, decode_4_lut(s_lut, wlo[np].x >> 16),      blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a3, decode_4_lut(s_lut, whi[np].x >> 16),      blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a4, decode_4_lut(s_lut, wlo[np].y & 0xFFFFu), blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a5, decode_4_lut(s_lut, whi[np].y & 0xFFFFu), blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a6, decode_4_lut(s_lut, wlo[np].y >> 16),      blk, 4, 0, 0);
                    blk = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a7, decode_4_lut(s_lut, whi[np].y >> 16),      blk, 4, 0, 0);
                }
                res0[np] = fma_f32x4_pk(res0[np], blk, sc[np]);
            }
            __builtin_amdgcn_iglp_opt(1);
        }
        for (int i = 0; i < cnt; ++i) {
            int slot = order[row0 + i]; float sw = slot_w[slot]; int tok_base = (slot / topk) * N_DIM;
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) {
                atomicAdd(&out_f32[tok_base + (ng64_base + np) * 64 + lane], res0[np][i] * sw);
            }
        }
    } else {
        int valid1 = (lane < 4 && lane + 4 < cnt) ? 1 : 0;
        int64_t a1_base = int64_t(row0 + (valid1 ? lane + 4 : 0)) * (K_DIM / 8);
        Float4 res1[N_PER_WAVE];
        #pragma unroll
        for (int np = 0; np < N_PER_WAVE; ++np) res1[np] = {0.f,0.f,0.f,0.f};
        #pragma unroll 1
        for (int kb = 0; kb < KB_TOTAL; ++kb) {
            uint2 wlo[N_PER_WAVE], whi[N_PER_WAVE]; float sc[N_PER_WAVE];
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) {
                wlo[np] = wlo_n[np]; whi[np] = whi_n[np];
                sc[np] = (sb_n[np] == 0) ? 0.0f : __builtin_bit_cast(float, uint32_t(sb_n[np]) << 23);
                if (kb + 1 < KB_TOTAL) {
                    wlo_n[np] = w_u[(w_base[np] + kb + 1) * 64 + lcol];
                    whi_n[np] = w_u[(w_base[np] + kb + 1) * 64 + 32 + lcol];
                    sb_n[np]  = s_u[(w_base[np] + kb + 1) * 32 + lcol];
                }
            }
            int k8 = kb * 4;
            uint4 xa[4], xb[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                xa[g] = valid0 ? inter_u4[a0_base + k8 + g] : make_uint4(0,0,0,0);
                xb[g] = valid1 ? inter_u4[a1_base + k8 + g] : make_uint4(0,0,0,0);
            }
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) {
                Bf16x4 bs[8];
                if constexpr (USE_PERM) {
                    decode_8_perm(wlo[np].x, bs[0], bs[2]); decode_8_perm(whi[np].x, bs[1], bs[3]);
                    decode_8_perm(wlo[np].y, bs[4], bs[6]); decode_8_perm(whi[np].y, bs[5], bs[7]);
                } else {
                    bs[0] = decode_4_lut(s_lut, wlo[np].x & 0xFFFFu); bs[1] = decode_4_lut(s_lut, whi[np].x & 0xFFFFu);
                    bs[2] = decode_4_lut(s_lut, wlo[np].x >> 16);      bs[3] = decode_4_lut(s_lut, whi[np].x >> 16);
                    bs[4] = decode_4_lut(s_lut, wlo[np].y & 0xFFFFu); bs[5] = decode_4_lut(s_lut, whi[np].y & 0xFFFFu);
                    bs[6] = decode_4_lut(s_lut, wlo[np].y >> 16);      bs[7] = decode_4_lut(s_lut, whi[np].y >> 16);
                }
                Float4 blk0 = {0.f,0.f,0.f,0.f}, blk1 = {0.f,0.f,0.f,0.f};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    blk0 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xa[g].x, xa[g].y)), bs[g * 2], blk0, 4, 0, 0);
                    blk1 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xb[g].x, xb[g].y)), bs[g * 2], blk1, 4, 0, 0);
                    blk0 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xa[g].z, xa[g].w)), bs[g * 2 + 1], blk0, 4, 0, 0);
                    blk1 = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(__builtin_bit_cast(Bf16x4, make_uint2(xb[g].z, xb[g].w)), bs[g * 2 + 1], blk1, 4, 0, 0);
                }
                res0[np] = fma_f32x4_pk(res0[np], blk0, sc[np]);
                res1[np] = fma_f32x4_pk(res1[np], blk1, sc[np]);
            }
            __builtin_amdgcn_iglp_opt(1);
        }
        for (int i = 0; i < 4; ++i) {
            int slot = order[row0 + i]; float sw = slot_w[slot]; int tok_base = (slot / topk) * N_DIM;
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) atomicAdd(&out_f32[tok_base + (ng64_base + np) * 64 + lane], res0[np][i] * sw);
        }
        for (int i = 4; i < cnt && i < 8; ++i) {
            int slot = order[row0 + i]; float sw = slot_w[slot]; int tok_base = (slot / topk) * N_DIM;
            #pragma unroll
            for (int np = 0; np < N_PER_WAVE; ++np) atomicAdd(&out_f32[tok_base + (ng64_base + np) * 64 + lane], res1[np][i - 4] * sw);
        }
    }
}

__global__ void f32_to_bf16_zero_v4(float4* __restrict__ buf, uint2* __restrict__ out, int n4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = buf[i];
        out[i] = { f32x2_to_bf16x2_rne(v.x, v.y), f32x2_to_bf16x2_rne(v.z, v.w) };
        buf[i] = {0.f, 0.f, 0.f, 0.f};
    }
}

template<int TOPK, bool ADD_SHARED>
__global__ void moe_sum_k_add_bf16_v6(
    const uint4* __restrict__ cache3, const uint4* __restrict__ shared_out, uint4* __restrict__ out, int T, int H8
) {
    int t = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H8) return;
    Float2 acc[4] = {{0.f,0.f}, {0.f,0.f}, {0.f,0.f}, {0.f,0.f}};
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        uint4 v = cache3[(int64_t(t) * TOPK + k) * H8 + c];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            Float2 d = { __builtin_bit_cast(float, (ws[i] & 0xFFFFu) << 16),
                         __builtin_bit_cast(float, ws[i] & 0xFFFF0000u) };
            acc[i] += d;
        }
    }
    if constexpr (ADD_SHARED) {
        uint4 sv = shared_out[int64_t(t) * H8 + c];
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
    out[int64_t(t) * H8 + c] = {
        f32x2_to_bf16x2_rne(acc[0][0], acc[0][1]),
        f32x2_to_bf16x2_rne(acc[1][0], acc[1][1]),
        f32x2_to_bf16x2_rne(acc[2][0], acc[2][1]),
        f32x2_to_bf16x2_rne(acc[3][0], acc[3][1])
    };
}

extern "C" {
void prepack_unified(const void* w_in, const void* s_in, void* w_out, void* s_out,
                     int E, int N, int K, hipStream_t stream) {
    hipLaunchKernelGGL(prepack_unified_kernel, dim3(K/32, N/32, E), dim3(32), 0, stream,
        (const uint8_t*)w_in, (const uint8_t*)s_in, (uint2*)w_out, (uint8_t*)s_out, E, N, K);
}

void run_etp8_decode_v6_cfg(
    const void* x, const void* w13_u, const void* s13_u,
    const void* w2_u, const void* s2_u,
    const int32_t* flat_ids, const float* slot_w,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    void* inter, float* part_g1, float* out_f32, void* out_bf16,
    int T, int topk, float limit, int waves, int g1_sp, int g2_npw, int g2_perm, int skip_plan,
    hipStream_t stream
) {
    int TL = T * topk;
    if (!skip_plan) {
        if (TL <= 64 && T <= 8) {
            hipLaunchKernelGGL(plan_decode_groups_v5_64_kernel, dim3(1), dim3(64), 0, stream,
                flat_ids, exp_ids, grp_offs, grp_cnts, order, TL);
        } else {
            hipLaunchKernelGGL(plan_decode_groups_v5_256_kernel, dim3(1), dim3(256), 0, stream,
                flat_ids, exp_ids, grp_offs, grp_cnts, order, TL);
        }
    }
    constexpr int H = 5120, I = 288;
    if (g1_sp == 2 && waves == 4) {
        hipLaunchKernelGGL((mxfp4_dec_gemm1_lut_v6<H, I, 4, 2>), dim3(I/32, TL, 2), dim3(256), 0, stream,
            (const uint4*)x, (const uint2*)w13_u, (const uint8_t*)s13_u, exp_ids, grp_offs, grp_cnts, order, part_g1, TL, topk, limit);
        int tot = TL * I;
        hipLaunchKernelGGL((swiglu_splitk_reduce_v6<I, 2>), dim3((tot+255)/256), dim3(256), 0, stream, part_g1, (uint16_t*)inter, TL, limit);
    } else if (waves == 8) {
        hipLaunchKernelGGL((mxfp4_dec_gemm1_lut_v6<H, I, 8, 1>), dim3(I/32, TL, 1), dim3(512), 0, stream,
            (const uint4*)x, (const uint2*)w13_u, (const uint8_t*)s13_u, exp_ids, grp_offs, grp_cnts, order, inter, TL, topk, limit);
    } else {
        hipLaunchKernelGGL((mxfp4_dec_gemm1_lut_v6<H, I, 4, 1>), dim3(I/32, TL, 1), dim3(256), 0, stream,
            (const uint4*)x, (const uint2*)w13_u, (const uint8_t*)s13_u, exp_ids, grp_offs, grp_cnts, order, inter, TL, topk, limit);
    }

    if (g2_npw == 1 && g2_perm) {
        hipLaunchKernelGGL((mxfp4_dec_gemm2_v6<I, H, 1, 1>), dim3(H/256, TL), dim3(256), 0, stream,
            (const uint4*)inter, (const uint2*)w2_u, (const uint8_t*)s2_u, exp_ids, grp_offs, grp_cnts, order, slot_w, out_f32, topk);
    } else if (g2_npw == 1) {
        hipLaunchKernelGGL((mxfp4_dec_gemm2_v6<I, H, 1, 0>), dim3(H/256, TL), dim3(256), 0, stream,
            (const uint4*)inter, (const uint2*)w2_u, (const uint8_t*)s2_u, exp_ids, grp_offs, grp_cnts, order, slot_w, out_f32, topk);
    } else {
        hipLaunchKernelGGL((mxfp4_dec_gemm2_v6<I, H, 2, 0>), dim3(H/512, TL), dim3(256), 0, stream,
            (const uint4*)inter, (const uint2*)w2_u, (const uint8_t*)s2_u, exp_ids, grp_offs, grp_cnts, order, slot_w, out_f32, topk);
    }

    int n4 = (T * H) / 4;
    hipLaunchKernelGGL(f32_to_bf16_zero_v4, dim3((n4+255)/256), dim3(256), 0, stream, (float4*)out_f32, (uint2*)out_bf16, n4);
}

void run_etp8_prefill_plan_v4(
    const int32_t* flat_ids, int32_t* cnt_buf,
    int32_t* tile_exp, int32_t* tile_off, int32_t* tile_cnt,
    int T, int E, int topk, int bm, hipStream_t stream
) {
    int TL = T * topk;
    int max_tiles = (TL + bm - 1) / bm + E;
    (void)hipMemsetAsync(cnt_buf, 0, E * sizeof(int32_t), stream);
    hipLaunchKernelGGL(count_experts_kernel, dim3((TL + 255) / 256), dim3(256), 0, stream, flat_ids, cnt_buf, TL, E);
    hipLaunchKernelGGL(build_prefill_tiles_kernel, dim3(1), dim3(512), 0, stream, cnt_buf, tile_exp, tile_off, tile_cnt, E, bm, max_tiles);
}

void run_moe_sum_k_v4(const void* cache3, void* out_bf16, int T, int topk, hipStream_t stream) {
    int H8 = 5120 / 8;
    if (topk == 6) {
        hipLaunchKernelGGL((moe_sum_k_add_bf16_v6<6, false>), dim3((H8 + 255) / 256, T), dim3(256), 0, stream,
            (const uint4*)cache3, nullptr, (uint4*)out_bf16, T, H8);
    } else {
        hipLaunchKernelGGL((moe_sum_k_add_bf16_v6<3, false>), dim3((H8 + 255) / 256, T), dim3(256), 0, stream,
            (const uint4*)cache3, nullptr, (uint4*)out_bf16, T, H8);
    }
}

void run_moe_sum_k_add_v6(const void* cache3, const void* shared_out, void* out_bf16, int T, int topk, hipStream_t stream) {
    int H8 = 5120 / 8;
    if (topk == 6) {
        hipLaunchKernelGGL((moe_sum_k_add_bf16_v6<6, true>), dim3((H8 + 255) / 256, T), dim3(256), 0, stream,
            (const uint4*)cache3, (const uint4*)shared_out, (uint4*)out_bf16, T, H8);
    } else {
        hipLaunchKernelGGL((moe_sum_k_add_bf16_v6<3, true>), dim3((H8 + 255) / 256, T), dim3(256), 0, stream,
            (const uint4*)cache3, (const uint4*)shared_out, (uint4*)out_bf16, T, H8);
    }
}
}
