"""Build all production Level 3 gfx90a AMDGCN .hsaco binaries into /experiment/opt_v2/hsaco/."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amdgcn_builder import assemble_hsaco
from mxfp4_prefill_gemm1_v4_asm import emit_m2_p1_v4_overlap
from mxfp4_prefill_gemm2_asm import emit_mxfp4_gemm2_asm

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "/experiment/opt_v2/hsaco"
os.makedirs(OUT_DIR, exist_ok=True)

for topk in (6, 3):
    g1_name = f"mxfp4_g1_l2swiz_k{topk}"
    src1 = emit_m2_p1_v4_overlap(g1_name, topk=topk, swap_xy=True)
    p1 = assemble_hsaco(src1, os.path.join(OUT_DIR, f"{g1_name}.hsaco"), os.path.join(OUT_DIR, f"{g1_name}.s"))
    print(f"Built {p1}", flush=True)

    g2_name = f"mxfp4_g2_w8_l2swiz_k{topk}"
    src2 = emit_mxfp4_gemm2_asm(g2_name, n_waves=8, use_atomic=False, topk=topk, swap_xy=True, slc_store=False)
    p2 = assemble_hsaco(src2, os.path.join(OUT_DIR, f"{g2_name}.hsaco"), os.path.join(OUT_DIR, f"{g2_name}.s"))
    print(f"Built {p2}", flush=True)
