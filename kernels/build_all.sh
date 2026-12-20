#!/usr/bin/env bash
# Reproducible one-command build of ALL 22 active .so libraries + 36 Level-3 AMDGCN .hsaco
# kernels for DeepSeek-V4.1-Flash (Waves 0 -> 16.5, 1M context, ViT, VGPR-Markov, CPU KV)
# on AMD Instinct MI250 (gfx90a / ROCm 10.0.0 / LLVM 23).
#
# Recommended usage from repo root:
#   ./mi250-opt.sh build
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HIP_DIR="${SCRIPT_DIR}/hip"
ASM_DIR="${SCRIPT_DIR}/asm_gen"
OUT_DIR="${1:-${SCRIPT_DIR}/../build/opt_v5}"
HSACO_DIR="${OUT_DIR}/hsaco"

HIPCC="/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/bin/hipcc"
if [[ ! -x "$HIPCC" ]]; then
    HIPCC="$(command -v hipcc)"
fi

mkdir -p "$OUT_DIR" "$HSACO_DIR"

# Verified safe LLVM-23 gfx90a flags:
# DO NOT add -fgpu-flush-denormals-to-zero, -ffast-math, -ffp-contract=fast, or :xnack-
# on multi-GPU collectives / FP8 subnormal kernels (empirically verified stability boundary).
FLAGS=(-O3 -std=c++17 -shared -fPIC --offload-arch=gfx90a -mllvm --amdgpu-kernarg-preload-count=16)

echo "=== Building 18 HIP .so libraries (Wave 12) from ${HIP_DIR} -> ${OUT_DIR} ==="
echo "Compiler: $("$HIPCC" --version | head -n 1)"

# 1. Wave 8 5-TU xGMI AR + Fused AR+mHC + Dual-Link + Rabenseifner + Persistent Markov
"$HIPCC" "${FLAGS[@]}" \
    "${HIP_DIR}/xgmi_ar_v4.hip" \
    "${HIP_DIR}/xgmi_ar_v5_add.hip" \
    "${HIP_DIR}/xgmi_ar_mhc_mfma_prenorm_v5.hip" \
    "${HIP_DIR}/markov_persistent_v5.hip" \
    "${HIP_DIR}/xgmi_ar_v8_add.hip" \
    -o "${OUT_DIR}/libxgmi_ar_v5.so"

# 2. Wave 8 ETP8 MXFP4 MoE V6 + 1-CTA Counting-Sort Planner V8
TMP_MOE="$(mktemp /tmp/hip_moe_etp8_v8_XXXXXX.hip)"
cat "${HIP_DIR}/hip_moe_etp8_v6.hip" "${HIP_DIR}/plan_v8_add.hip" > "$TMP_MOE"
"$HIPCC" "${FLAGS[@]}" "$TMP_MOE" -o "${OUT_DIR}/libhip_moe_etp8_v6.so"
rm -f "$TMP_MOE"

# 3. Wave 9 MXFP8 Aux + Medium-M NT2 MFMA
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_mxfp8_aux_v9.hip" -o "${OUT_DIR}/libhip_mxfp8_aux_v5.so"

# 4. Wave 9 Streaming NT mHC Post-Collapse RMSNorm + Sinkhorn
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_mhc_fused_v9.hip" -o "${OUT_DIR}/libhip_mhc_fused_v3.so"

# 5. Wave 9d Overlap-Aware Split-K mHC PreNorm + 1-Wave Reduce-Sinkhorn
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_mhc_prenorm_v9.hip" -o "${OUT_DIR}/libhip_mhc_prenorm_v5.so"

# 6. Wave 10 Fused Split-K Router TopK + 128-lane Wave Planner
"$HIPCC" "${FLAGS[@]}" -I"${HIP_DIR}" "${HIP_DIR}/hip_router_topk_plan_v10.hip" -o "${OUT_DIR}/libhip_router_topk_plan_v5.so"

# 7. Wave 10 Medium-M Split-K MFMA BF16 (router / wo_a / compressor)
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_bf16_medm_v10.hip" -o "${OUT_DIR}/libhip_bf16_medm_v10.so"

# 8. Wave 10 8-Wave MFMA 16x16x16bf16 Sparse Decode Attention
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_decode_v10.hip" -o "${OUT_DIR}/libhip_sparse_attn_decode_mfma_v10.so"

# 9. Wave 12 Patch #1: Wave-local 2-sync zero-bank-conflict Direct Paged-FP8 Prefill Attention (ZERO BF16 workspace!)
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_prefill_paged_v12.hip" -o "${OUT_DIR}/libhip_sparse_attn_prefill_paged_v11.so"

# 10. Wave 12 Patch #2: TP8 K-sharded + Double-Buffered Shared-K + 64x Candidate-Only Decode Indexer
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_indexer_1m_v12.hip" -o "${OUT_DIR}/libhip_indexer_decode_v5.so"

# 11. Wave 12 Patch #4: Direct Paged L24-36 Candidate Prefill + Vectorized uint4 HIP SHUFFLE cp_gather + 2D MQA
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_fp8_mqa_logits_v12.hip" -o "${OUT_DIR}/libhip_fp8_mqa_logits_v2.so"

# 12-13. Wave 7 Decode Sparse Attention V2b & V5 (16384 B LDS cliff fix)
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_decode_v2b.hip" -o "${OUT_DIR}/libhip_sparse_attn_decode_v2b.so"
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_decode_v5.hip" -o "${OUT_DIR}/libhip_sparse_attn_decode_v5.so"

# 14. Wave 5/7 Zero-Barrier BK128 LM Head / Prefill SLC
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_prefill_slc_v5.hip" -o "${OUT_DIR}/libhip_prefill_slc_v5.so"

# 15. Wave 4/7 Zero-Alloc In-Place Q-RoPE + FP8 KV Insert
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_qnorm_rope_kv_insert.hip" -o "${OUT_DIR}/libhip_qnorm_rope_kv_insert.so"

# 16-18. Fallback libraries (Prefill 16h v4, Prefill v3, BF16 v3, Decode v2)
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_prefill_16h_v4.hip" -o "${OUT_DIR}/libhip_sparse_attn_prefill_16h_v4.so"
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_prefill_v3.hip" -o "${OUT_DIR}/libhip_sparse_attn_prefill_v3.so"
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_bf16_gemm_v3.hip" -o "${OUT_DIR}/libhip_bf16_gemm_v3.so"
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_sparse_attn_decode_v2.hip" -o "${OUT_DIR}/libhip_sparse_attn_decode_v2.so"

# 19. Wave 14 Fused Vision Tower HIP kernels (up to 22x over PyTorch, DP8-ready)
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/hip_vit_v14.hip" -o "${OUT_DIR}/libhip_vit_v14.so"

# 20. Wave 16.5 1-Launch Persistent 101-CTA VGPR-Cached Probabilistic xGMI Markov
"$HIPCC" "${FLAGS[@]}" "${HIP_DIR}/markov_prob_v16.hip" -o "${OUT_DIR}/libmarkov_prob_v16.so"

# 21. Wave 16B GIL-free C scatter for 128 GiB /dev/shm CPU KV Bounce Buffer
gcc -O3 -shared -fPIC "${HIP_DIR}/shm_scatter.c" -o "${OUT_DIR}/libshm_scatter.so"

# 22. Wave 4.1 PyTorch C++ extension dsv41_topk90a.so (from vLLM's topk512_gfx942.cu)
TOPK_SRC="${SCRIPT_DIR}/vllm_patches/topk512_gfx942.cu"
if [[ ! -f "$TOPK_SRC" ]]; then
    TOPK_SRC="/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/amd/ops/topk512_gfx942.cu"
fi
if [[ -f "$TOPK_SRC" ]]; then
    echo "=== Building dsv41_topk90a.so from ${TOPK_SRC} ==="
    PYTORCH_ROCM_ARCH=gfx90a python3 - "$TOPK_SRC" "${OUT_DIR}/dsv41_topk90a.so" << 'PY'
import os, shutil, sys, tempfile
from torch.utils.cpp_extension import load
src, dst = sys.argv[1], sys.argv[2]
with tempfile.TemporaryDirectory() as bd:
    mod = load(name="dsv41_topk90a", sources=[src], build_directory=bd, extra_cuda_cflags=["-O3"], verbose=False)
    shutil.copy2(mod.__file__, dst)
    print(f"Built {dst}")
PY
else
    echo "WARNING: topk512_gfx942.cu not found; build inside a vLLM DeepSeek-V4.1 ROCm image." >&2
fi

echo "=== Building all 36 Level-3 AMDGCN .hsaco binaries -> ${HSACO_DIR} ==="
python3 "${ASM_DIR}/build_all_36_hsacos.py" "${HSACO_DIR}"

echo "=== Build Complete ==="
ls -lh "${OUT_DIR}"/*.so
echo "HSACOs built: $(ls -1 "${HSACO_DIR}"/*.hsaco | wc -l)"
