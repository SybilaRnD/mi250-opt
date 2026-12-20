#!/usr/bin/env python3
"""Build ALL 36 active Level-3 AMDGCN ASM .hsaco kernels for Wave 12+13 (gfx90a / MI250).

Usage (inside rocm-vllm-aiter-gfx90a:v2final-ornith container):
  python3 build_all_36_hsacos.py /path/to/out/hsaco          # Wave 13 prefill MoE ASM (default)
  python3 build_all_36_hsacos.py /path/to/out/hsaco --w11b   # Wave 11B prefill MoE ASM
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amdgcn_builder import assemble_hsaco
from bf16_decode_asm import emit_bf16_mfma_16x16x64_asm
from mxfp4_decode_asm import emit_mxfp4_dec_gemm1_asm, emit_mxfp4_dec_gemm2_asm
from mxfp4_prefill_gemm1_v4_asm import emit_m2_p1_v4_overlap
from mxfp4_prefill_gemm2_asm import emit_mxfp4_gemm2_asm
from mxfp4_prefill_v13_asm import assemble_hsaco_v13, emit_g1_v13, emit_g2_v13
from mxfp8_decode_asm_v2 import emit_mxfp8_dec_nt2_asm

USE_W11B = "--w11b" in sys.argv[1:]
POS_ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT_DIR = POS_ARGS[0] if POS_ARGS else "/experiment/opt_v5/hsaco"
os.makedirs(OUT_DIR, exist_ok=True)


def build_one(stem: str, asm_src: str, v13: bool = False) -> None:
    hsaco_path = os.path.join(OUT_DIR, f"{stem}.hsaco")
    s_path = os.path.join(OUT_DIR, f"{stem}.s")
    if v13:
        assemble_hsaco_v13(asm_src, hsaco_path, s_path)
    else:
        assemble_hsaco(asm_src, hsaco_path, s_path)
    print(f"  [OK] {stem}.hsaco{' (W13 VGPR-direct)' if v13 else ''}", flush=True)


def main() -> None:
    built = 0
    if USE_W11B:
        print("=== 1/4 Prefill MXFP4 MoE — Wave 11B (4 HSACOs) ===", flush=True)
        for topk in (6, 3):
            stem1 = f"mxfp4_g1_l2swiz_k{topk}"
            build_one(stem1, emit_m2_p1_v4_overlap(stem1, topk=topk, swap_xy=True))
            stem2 = f"mxfp4_g2_w8_l2swiz_k{topk}"
            build_one(stem2, emit_mxfp4_gemm2_asm(stem2, n_waves=8, use_atomic=False, topk=topk, swap_xy=True, slc_store=False))
            built += 2
    else:
        print("=== 1/4 Prefill MXFP4 MoE — Wave 13 VGPR-Direct ASM (4 HSACOs) ===", flush=True)
        for topk in (6, 3):
            stem1 = f"mxfp4_g1_l2swiz_k{topk}"
            build_one(stem1, emit_g1_v13(stem1, topk=topk, swap_xy=True, wide_w9=False, decode="lut"), v13=True)
            stem2 = f"mxfp4_g2_w8_l2swiz_k{topk}"
            build_one(stem2, emit_g2_v13(stem2, n_waves=8, use_atomic=False, topk=topk, swap_xy=True, slc_store=False, decode="perm"), v13=True)
            built += 2

    print("=== 2/4 Decode MXFP4 MoE (6 HSACOs) ===", flush=True)
    for topk in (6, 3):
        stem_g1 = f"dec_g1_x9_w8_lut_s1_k{topk}_v2"
        build_one(stem_g1, emit_mxfp4_dec_gemm1_asm(stem_g1, waves=8, grid_sp=1, topk=topk, decode="lut", use_slc=True))
        stem_g2_p2 = f"dec_g2_w2_lut_s1_p2_k{topk}_v2"
        build_one(stem_g2_p2, emit_mxfp4_dec_gemm2_asm(stem_g2_p2, waves=2, npw=2, topk=topk, decode="lut", use_slc=True, pref2=True))
        built += 2
    build_one("dec_g2_w2_perm_s1_p1_k6_v2", emit_mxfp4_dec_gemm2_asm("dec_g2_w2_perm_s1_p1_k6_v2", waves=2, npw=2, topk=6, decode="perm", use_slc=True, pref2=False))
    build_one("dec_g2_w2_np1_perm_s1_p1_k3_v3", emit_mxfp4_dec_gemm2_asm("dec_g2_w2_np1_perm_s1_p1_k3_v3", waves=2, npw=1, topk=3, decode="perm", use_slc=True, pref2=False))
    built += 2

    print("=== 3/4 Decode MXFP8 Dense NT=2 (12 HSACOs) ===", flush=True)
    mxfp8_specs = [
        (1792, 5120, 4, 10),
        (4096, 1280, 4, 1),
        (5120, 1024, 4, 1),
        (576,  5120, 4, 10),
        (5120,  288, 3, 1),
        (3200, 6144, 8, 1),
    ]
    for N, K, w_cta, gsp in mxfp8_specs:
        for m_max in (8, 16):
            stem = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m{m_max}"
            build_one(stem, emit_mxfp8_dec_nt2_asm(stem, N, K, w_cta, gsp, m_max))
            built += 1

    print("=== 4/4 Decode BF16 Dense MFMA 16x16x64 (14 HSACOs) ===", flush=True)
    bf16_specs = [
        ("bf16_nt1_1024x4096_wk4_wn1_g1",  1024,  4096, 4, 1, 1, False, "b"),
        ("bf16_nt1_384x5120_wk2_wn2_g8",    384,  5120, 2, 2, 8, True,  "f"),
        ("bf16_nt1_128x5120_wk2_wn1_g8",    128,  5120, 2, 1, 8, True,  "f"),
        ("bf16_nt1_128x512_wk4_wn1_g1",     128,   512, 4, 1, 1, False, "b"),
        ("bf16_nt1_1024x5120_wk8_wn1_g1",  1024,  5120, 8, 1, 1, True,  "f"),
        ("bf16_nt1_640x15360_wk4_wn1_g2",   640, 15360, 4, 1, 2, False, "b"),
        ("bf16_32x5120_wk8_wn1_g1",          32,  5120, 8, 1, 1, True,  "f"),
    ]
    for prefix, N, K, wk, wn, gsp, out_fp32, suf in bf16_specs:
        for m_max in (8, 16):
            stem = f"{prefix}_m{m_max}_{suf}"
            build_one(stem, emit_bf16_mfma_16x16x64_asm(stem, N, K, wk, wn, gsp, m_max, out_fp32=out_fp32))
            built += 1

    print(f"\nBuilt all {built} production Level-3 AMDGCN .hsaco kernels into {OUT_DIR}!", flush=True)


if __name__ == "__main__":
    main()
