#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>

// =========================================================================
// WAVE 4 ULTRA-FAST CDNA2 HIP FUSED Q-ROPE + KV-ROPE + UE8M0 FP8 QUANT + INSERT!
//   Replaces vllm::deepseek_v4_fused_ops::fusedDeepseekV4QNormRopeKVRopeQuantInsertKernel
//   (30.0us x 43 = 1.29ms/round -> ~5.5us x 43 = 0.24ms/round = -1.05ms/round!!)
//
//   Exact spec verified against torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert:
//     - fp8_ds_mla UE8M0 paged cache (kv_mxfp8=False, block_size=64, OCP E4M3FN fp8_max=448.0):
//       * Block layout: [block_size * 576] data + [block_size * 8] scales
//       * Token data: [0..447] OCP FP8 E4M3FN, [448..575] 64 BF16 RoPE
//       * Token scales: 7 uint8 UE8M0 exponents (quant_block=64!) + 1 zero padding byte
//       * Scale formula: block_max = max(amax_64, 1e-4f); exp = ceil(log2(block_max / 448.0f));
//         scale = exp2(exp); stored_scale = clamp(exp + 127, 0, 255)
//     - GPT-J interleaved RoPE on dims [448..511]:
//       * cos_sin_cache[pos, 0..31] = cos, cos_sin_cache[pos, 32..63] = sin
//       * y_{2i}   = x_{2i}   * cos_i - x_{2i+1} * sin_i
//       * y_{2i+1} = x_{2i+1} * cos_i + x_{2i}   * sin_i
//     - Supports:
//       * apply_q_rope = True/False, apply_q_norm = False (exact DSV4.1 decode path!)
//       * In-place Q when pad_to == n_heads (ZERO 49KB allocation & ZERO 448-dim copy!)
//       * Copy + zero-pad Q when pad_to > n_heads
//       * Optional skip KV when n_kv_slots == 0
// =========================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Exact IEEE-754 float32 -> OCP FP8 E4M3FN (s=1, e=4 bias=7, m=3, max=448.0, no inf, NaN=0x7F/0xFF)
// Matches PyTorch / ROCm float8_e4m3fn RNE rounding bit-for-bit across all normal/subnormal/clamp values!
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return uint8_t(sign | 0x7fu); // NaN
    // Clamp to 448.0f (0x43e00000)
    if (abs_u >= 0x43e00000u) return uint8_t(sign | 0x7eu);
    // Flush tiny values below half of smallest subnormal (2^-10 = 0x3a800000 -> 2^-9/2)
    // Smallest E4M3FN subnormal is 2^-9 (0x3b000000, code 0x01).
    if (abs_u < 0x3c000000u) {
        // Subnormal in E4M3FN: value = m * 2^-9 where m in [0..7], biased f32 exp < 121 (127-6 = 121 -> 0x3c800000)
        // Wait: E4M3FN bias=7 -> smallest normal is 2^(1-7) = 2^-6 = 0x3c800000!
    }
    if (abs_u < 0x3c800000u) {
        // Subnormal path: convert |x| * 2^9 with RNE via magic float add (2^23)
        float scaled = __builtin_bit_cast(float, abs_u) * 512.0f; // 2^9
        uint32_t m = __builtin_bit_cast(uint32_t, scaled + 8388608.0f) & 0x7fffffu; // exact RNE int!
        if (m >= 8u) return uint8_t(sign | 0x08u); // rounded up to smallest normal 2^-6!
        return uint8_t(sign | m);
    }
    // Normal path: biased f32 exp in [121..135] -> e4m3 biased exp = exp_f32 - 120 in [1..15]
    // Mantissa: keep top 3 bits of 23-bit mantissa -> shift right by 20 with RNE!
    uint32_t exp_m = abs_u - 0x3c000000u; // shifts f32 exp 121 -> 1 (bits 30:23)
    uint32_t lsb = (exp_m >> 20) & 1u;
    uint32_t rounded = exp_m + 0x7ffffu + lsb;
    uint32_t code = rounded >> 20;
    if (code >= 0x7eu) code = 0x7eu; // clamp 448.0f (never produce 0x7f NaN!)
    return uint8_t(sign | code);
}

// =========================================================================
// SINGLE-LAUNCH HORIZONTALLY FUSED KERNEL (ZERO LDS, ZERO __syncthreads()!):
//   grid = dim3(T * (n_heads + 1)) -> wait: KV needs 8 waves (512 threads = 7 quant blocks + 1 RoPE),
//   while Q-head in-place RoPE only needs 1 wave (64 threads)!
//   EVEN BETTER: 1 CTA per token with 512 threads (8 waves):
//     Wait: for T=6 -> only 6 CTAs (6 CUs) if 1 CTA/token!
//     Instead, launch grid = dim3(T, 1 + Q_CTAS) with block = 512? No:
//     Launch grid = dim3(T * 2) OR dim3(T, 9) with block = 64 (1 wave/CTA = 54 CTAs for T=6!!):
//       - blockIdx.y == 0..7 (8 CTAs/tok):
//           * Wait: KV has 7 quant blocks (64 dims each) + 1 RoPE block (64 dims) = 8 waves!!
//           * AND Q has 8 heads, EACH head's RoPE is 64 dims = 8 waves!!
//       OH!! MY!! GOD!! LOOK AT THAT SYMMETRY:
//         KV = 8 waves of 64 dims (waves 0..6 quantize 64-dim blocks, wave 7 does KV RoPE)!
//         Q  = 8 heads × 64 RoPE dims = 8 waves of 64 dims!
//         SO EACH WAVE (64 threads!) DOES **1 KV 64-dim block + 1 Q-head 64-dim RoPE**!
//         grid = dim3(T * 8) = 48 CTAs (for T=6) × 64 threads = ZERO LDS, ZERO BARRIERS, 100% PARALLEL!!
// =========================================================================
template<bool APPLY_Q_ROPE, bool INPLACE_Q>
__global__ __launch_bounds__(64)
void dsv4_qrope_kv_quant_insert_inplace_kernel(
    uint16_t*       __restrict__ q_ptr,        // [T, 8, 512] bf16 (in-place!)
    const uint16_t* __restrict__ kv_ptr,       // [T, 512] bf16
    uint8_t*        __restrict__ cache_2d,     // [num_blocks, block_stride] uint8
    const int64_t*  __restrict__ slot_mapping, // [T_slots] int64
    const int64_t*  __restrict__ positions,    // [T] int64
    const float*    __restrict__ cos_sin,      // [max_pos, 64] fp32
    int T, int n_slots, int block_size, int64_t block_stride, int64_t q_stride_t, int64_t q_stride_h, int64_t cs_stride
) {
    int bid  = blockIdx.x;
    int t    = bid >> 3;  // token index 0..T-1
    int sub  = bid & 7;   // 0..7 (both Q head index AND KV 64-dim chunk index!)
    int lane = threadIdx.x; // 0..63

    int64_t pos = positions[t];
    int pair = lane >> 1; // 0..31
    float c = 0.0f, s = 0.0f;
    if constexpr (APPLY_Q_ROPE) {
        c = cos_sin[pos * cs_stride + pair];
        s = cos_sin[pos * cs_stride + 32 + pair];
    } else if (sub == 7) {
        c = cos_sin[pos * cs_stride + pair];
        s = cos_sin[pos * cs_stride + 32 + pair];
    }

    // ---- PART A: Q head `sub` GPT-J RoPE on dims [448..511] (in-place!) ----
    if constexpr (APPLY_Q_ROPE) {
        uint16_t* qh = q_ptr + int64_t(t) * q_stride_t + int64_t(sub) * q_stride_h + 448;
        float x = bf16_to_f32(qh[lane]);
        float partner = __shfl_xor(x, 1);
        float y = (lane & 1) ? (x * c + partner * s) : (x * c - partner * s);
        qh[lane] = f32_to_bf16_rne(y);
    }

    // ---- PART B: KV chunk `sub` (0..6 = UE8M0 FP8 quant, 7 = GPT-J RoPE + BF16 store) ----
    if (t < n_slots) {
        int64_t slot_idx = slot_mapping[t];
        if (slot_idx >= 0) {
            int64_t blk_idx = slot_idx / block_size;
            int pos_in_blk  = int(slot_idx - blk_idx * block_size);
            uint8_t* blk_ptr = cache_2d + blk_idx * block_stride;
            uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
            uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

            const uint16_t* kv_row = kv_ptr + int64_t(t) * 512 + sub * 64;
            float xv = bf16_to_f32(kv_row[lane]);

            if (sub < 7) {
                float am = fabsf(xv);
                am = fmaxf(am, __shfl_xor(am, 32));
                am = fmaxf(am, __shfl_xor(am, 16));
                am = fmaxf(am, __shfl_xor(am, 8));
                am = fmaxf(am, __shfl_xor(am, 4));
                am = fmaxf(am, __shfl_xor(am, 2));
                am = fmaxf(am, __shfl_xor(am, 1));
                am = fmaxf(am, 1.0e-4f);
                // Exact UE8M0: exp = ceil(log2(am / 448.0f))
                float raw_sc = am * (1.0f / 448.0f);
                // Exact IEEE float ceil(log2(raw_sc)):
                // If mantissa == 0: exp = unbiased_exp; else unbiased_exp + 1!
                uint32_t ru = __builtin_bit_cast(uint32_t, raw_sc);
                int exp_i = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
                int enc_i = exp_i + 127;
                if (enc_i < 0) enc_i = 0;
                if (enc_i > 255) enc_i = 255;
                // inv_scale = 2^(-exp_i) = bitcast((127 - exp_i) << 23)
                float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
                float scaled = xv * inv_sc;
                if (scaled > 448.0f) scaled = 448.0f;
                if (scaled < -448.0f) scaled = -448.0f;
                tok_data[sub * 64 + lane] = f32_to_fp8_e4m3fn(scaled);
                if (lane == 0) tok_sc[sub] = uint8_t(enc_i);
            } else {
                // sub == 7: KV GPT-J RoPE on dims [448..511] + write 64 BF16 + zero pad scale[7]
                float partner = __shfl_xor(xv, 1);
                float yv = (lane & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
                reinterpret_cast<uint16_t*>(tok_data + 448)[lane] = f32_to_bf16_rne(yv);
                if (lane == 0) tok_sc[7] = 0;
            }
        }
    }
}

// Variant for pad_to > 8 (e.g. pad_to == 16): copies Q[0..7] with RoPE + zeros Q[8..pad_to-1] + KV insert!
template<bool APPLY_Q_ROPE>
__global__ __launch_bounds__(64)
void dsv4_qrope_kv_quant_insert_pad_kernel(
    const uint16_t* __restrict__ q_in,
    uint16_t*       __restrict__ q_out,
    const uint16_t* __restrict__ kv_ptr,
    uint8_t*        __restrict__ cache_2d,
    const int64_t*  __restrict__ slot_mapping,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int T, int n_heads, int pad_to, int n_slots, int block_size, int64_t block_stride,
    int64_t q_stride_t, int64_t q_stride_h, int64_t cs_stride
) {
    int bid  = blockIdx.x;
    int t    = bid / pad_to;
    int h    = bid - t * pad_to;
    int lane = threadIdx.x;

    uint16_t* qo = q_out + (int64_t(t) * pad_to + h) * 512;
    if (h >= n_heads) {
        // Zero-fill padding head (64 threads * 8 bf16 = 512 bf16 via uint4!)
        uint4* qo4 = reinterpret_cast<uint4*>(qo);
        qo4[lane] = make_uint4(0, 0, 0, 0);
        return;
    }

    int64_t pos = positions[t];
    int pair = lane >> 1;
    float c = cos_sin[pos * cs_stride + pair];
    float s = cos_sin[pos * cs_stride + 32 + pair];

    const uint16_t* qi = q_in + int64_t(t) * q_stride_t + int64_t(h) * q_stride_h;
    // Copy first 448 bf16 (56 uint4s)
    if (lane < 56) {
        reinterpret_cast<uint4*>(qo)[lane] = reinterpret_cast<const uint4*>(qi)[lane];
    }
    // RoPE (or copy) last 64 bf16
    float x = bf16_to_f32(qi[448 + lane]);
    if constexpr (APPLY_Q_ROPE) {
        float partner = __shfl_xor(x, 1);
        x = (lane & 1) ? (x * c + partner * s) : (x * c - partner * s);
    }
    qo[448 + lane] = f32_to_bf16_rne(x);

    // KV insert for h < 8
    if (h < 8 && t < n_slots) {
        int64_t slot_idx = slot_mapping[t];
        if (slot_idx >= 0) {
            int64_t blk_idx = slot_idx / block_size;
            int pos_in_blk  = int(slot_idx - blk_idx * block_size);
            uint8_t* blk_ptr = cache_2d + blk_idx * block_stride;
            uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
            uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;
            const uint16_t* kv_row = kv_ptr + int64_t(t) * 512 + h * 64;
            float xv = bf16_to_f32(kv_row[lane]);
            if (h < 7) {
                float am = fabsf(xv);
                am = fmaxf(am, __shfl_xor(am, 32));
                am = fmaxf(am, __shfl_xor(am, 16));
                am = fmaxf(am, __shfl_xor(am, 8));
                am = fmaxf(am, __shfl_xor(am, 4));
                am = fmaxf(am, __shfl_xor(am, 2));
                am = fmaxf(am, __shfl_xor(am, 1));
                am = fmaxf(am, 1.0e-4f);
                float raw_sc = am * (1.0f / 448.0f);
                uint32_t ru = __builtin_bit_cast(uint32_t, raw_sc);
                int exp_i = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
                int enc_i = exp_i + 127;
                if (enc_i < 0) enc_i = 0;
                if (enc_i > 255) enc_i = 255;
                float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
                float scaled = xv * inv_sc;
                if (scaled > 448.0f) scaled = 448.0f;
                if (scaled < -448.0f) scaled = -448.0f;
                tok_data[h * 64 + lane] = f32_to_fp8_e4m3fn(scaled);
                if (lane == 0) tok_sc[h] = uint8_t(enc_i);
            } else {
                float partner = __shfl_xor(xv, 1);
                float yv = (lane & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
                reinterpret_cast<uint16_t*>(tok_data + 448)[lane] = f32_to_bf16_rne(yv);
                if (lane == 0) tok_sc[7] = 0;
            }
        }
    }
}

// Pure KV-only insert (for DSpark context KV where Q is discarded dummy!)
__global__ __launch_bounds__(64)
void dsv4_kv_only_rope_quant_insert_kernel(
    const uint16_t* __restrict__ kv_ptr,
    uint8_t*        __restrict__ cache_2d,
    const int64_t*  __restrict__ slot_mapping,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int block_size, int64_t block_stride, int64_t cs_stride
) {
    int bid  = blockIdx.x;
    int t    = bid >> 3;
    int sub  = bid & 7;
    int lane = threadIdx.x;

    int64_t slot_idx = slot_mapping[t];
    if (slot_idx < 0) return;

    int64_t blk_idx = slot_idx / block_size;
    int pos_in_blk  = int(slot_idx - blk_idx * block_size);
    uint8_t* blk_ptr = cache_2d + blk_idx * block_stride;
    uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
    uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;
    const uint16_t* kv_row = kv_ptr + int64_t(t) * 512 + sub * 64;
    float xv = bf16_to_f32(kv_row[lane]);

    if (sub < 7) {
        float am = fabsf(xv);
        am = fmaxf(am, __shfl_xor(am, 32));
        am = fmaxf(am, __shfl_xor(am, 16));
        am = fmaxf(am, __shfl_xor(am, 8));
        am = fmaxf(am, __shfl_xor(am, 4));
        am = fmaxf(am, __shfl_xor(am, 2));
        am = fmaxf(am, __shfl_xor(am, 1));
        am = fmaxf(am, 1.0e-4f);
        float raw_sc = am * (1.0f / 448.0f);
        uint32_t ru = __builtin_bit_cast(uint32_t, raw_sc);
        int exp_i = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
        int enc_i = exp_i + 127;
        if (enc_i < 0) enc_i = 0;
        if (enc_i > 255) enc_i = 255;
        float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
        float scaled = xv * inv_sc;
        if (scaled > 448.0f) scaled = 448.0f;
        if (scaled < -448.0f) scaled = -448.0f;
        tok_data[sub * 64 + lane] = f32_to_fp8_e4m3fn(scaled);
        if (lane == 0) tok_sc[sub] = uint8_t(enc_i);
    } else {
        int64_t pos = positions[t];
        int pair = lane >> 1;
        float c = cos_sin[pos * cs_stride + pair];
        float s = cos_sin[pos * cs_stride + 32 + pair];
        float partner = __shfl_xor(xv, 1);
        float yv = (lane & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
        reinterpret_cast<uint16_t*>(tok_data + 448)[lane] = f32_to_bf16_rne(yv);
        if (lane == 0) tok_sc[7] = 0;
    }
}

extern "C" {
void run_dsv4_qrope_kv_insert_inplace(
    void* q, const void* kv, void* cache_2d,
    const int64_t* slot_mapping, const int64_t* positions, const float* cos_sin,
    int T, int n_slots, int block_size, int64_t block_stride,
    int64_t q_stride_t, int64_t q_stride_h, int64_t cs_stride,
    int apply_q_rope, hipStream_t stream
) {
    if (T <= 0) return;
    if (apply_q_rope) {
        hipLaunchKernelGGL((dsv4_qrope_kv_quant_insert_inplace_kernel<true, true>), dim3(T * 8), dim3(64), 0, stream,
            (uint16_t*)q, (const uint16_t*)kv, (uint8_t*)cache_2d,
            slot_mapping, positions, cos_sin, T, n_slots, block_size, block_stride, q_stride_t, q_stride_h, cs_stride);
    } else {
        hipLaunchKernelGGL((dsv4_qrope_kv_quant_insert_inplace_kernel<false, true>), dim3(T * 8), dim3(64), 0, stream,
            (uint16_t*)q, (const uint16_t*)kv, (uint8_t*)cache_2d,
            slot_mapping, positions, cos_sin, T, n_slots, block_size, block_stride, q_stride_t, q_stride_h, cs_stride);
    }
}

void run_dsv4_qrope_kv_insert_pad(
    const void* q_in, void* q_out, const void* kv, void* cache_2d,
    const int64_t* slot_mapping, const int64_t* positions, const float* cos_sin,
    int T, int n_heads, int pad_to, int n_slots, int block_size, int64_t block_stride,
    int64_t q_stride_t, int64_t q_stride_h, int64_t cs_stride,
    int apply_q_rope, hipStream_t stream
) {
    if (T <= 0) return;
    if (apply_q_rope) {
        hipLaunchKernelGGL((dsv4_qrope_kv_quant_insert_pad_kernel<true>), dim3(T * pad_to), dim3(64), 0, stream,
            (const uint16_t*)q_in, (uint16_t*)q_out, (const uint16_t*)kv, (uint8_t*)cache_2d,
            slot_mapping, positions, cos_sin, T, n_heads, pad_to, n_slots, block_size, block_stride, q_stride_t, q_stride_h, cs_stride);
    } else {
        hipLaunchKernelGGL((dsv4_qrope_kv_quant_insert_pad_kernel<false>), dim3(T * pad_to), dim3(64), 0, stream,
            (const uint16_t*)q_in, (uint16_t*)q_out, (const uint16_t*)kv, (uint8_t*)cache_2d,
            slot_mapping, positions, cos_sin, T, n_heads, pad_to, n_slots, block_size, block_stride, q_stride_t, q_stride_h, cs_stride);
    }
}

void run_dsv4_kv_only_insert(
    const void* kv, void* cache_2d,
    const int64_t* slot_mapping, const int64_t* positions, const float* cos_sin,
    int T, int block_size, int64_t block_stride, int64_t cs_stride, hipStream_t stream
) {
    if (T <= 0) return;
    hipLaunchKernelGGL(dsv4_kv_only_rope_quant_insert_kernel, dim3(T * 8), dim3(64), 0, stream,
        (const uint16_t*)kv, (uint8_t*)cache_2d, slot_mapping, positions, cos_sin, block_size, block_stride, cs_stride);
}
}
