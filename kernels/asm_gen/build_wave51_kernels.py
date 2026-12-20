"""Wave 5.1 Silicon Build, Parity Verification & HIP-Graph Autotuner (gfx90a):
  1. 1-kernel Fused Decode mHC PreNorm + Sinkhorn (T=6, 12, 24, 48, 96)
  2. Parallel O(log N) <=8-chunk MoE Planner (TL=36, 72, 96, 144, 192, 240 + adversarial cnt>8!)
  3. 4 New Level 3 ASM Kernels:
     - engram_wkv MXFP8 (3200x6144)
     - indexer_wk BF16 (128x512 -> bf16)
     - compressor_wkv_wgate BF16 (1024x5120 -> fp32)
     - dspark_main_proj_shard BF16 (640x15360 -> bf16)
  4. C4/C8 MXFP8 multi-slice (M=24, 48) vs rocBLAS BF16 microbench!
"""
import ctypes, os, struct, sys, torch

sys.path.insert(0, "/work/asm_gen")
from amdgcn_builder import assemble_hsaco, HsacoKernel
from mxfp8_decode_asm_v2 import emit_mxfp8_dec_nt2_asm
from bf16_decode_asm import emit_bf16_mfma_16x16x64_asm

dev = torch.device("cuda:0")
out_m8 = "/work/hsaco_w51"
os.makedirs(out_m8, exist_ok=True)

def cur_st():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

def bench_graph_us(fn, reps=30, iters=15):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    torch.cuda.synchronize()
    for _ in range(3): g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / (iters * reps)

# =========================================================================
# 1. VERIFY & BENCHMARK FUSED DECODE mHC PRENORM + SINKHORN
# =========================================================================
print("\n=== [1] FUSED DECODE mHC PRENORM + SINKHORN ===")
lib_mhc5 = ctypes.CDLL("/work/libhip_mhc_prenorm_v5.so")
lib_mhc3 = ctypes.CDLL("/experiment/opt_v4/libhip_mhc_fused_v3.so")
part_m = torch.empty(80 * 128 * 25, dtype=torch.float32, device=dev)
dc_m = torch.zeros(1, dtype=torch.int32, device=dev)
fn = torch.randn((24, 20480), dtype=torch.float32, device=dev) * 0.05
hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
hc_base = torch.randn(24, dtype=torch.float32, device=dev) * 0.1

for T in [6, 12, 24, 48, 96]:
    x = torch.randn((T, 20480), dtype=torch.bfloat16, device=dev) * 0.5
    xf = x.float()
    ref_mx = xf @ fn.T
    ref_sq = (xf * xf).sum(dim=1)
    pr_ref, po_ref, co_ref = [torch.empty((T, k), dtype=torch.float32, device=dev) for k in (4, 4, 16)]
    lib_mhc3.run_mhc_sinkhorn_from_sqrsum(
        ctypes.c_void_p(ref_mx.data_ptr()), ctypes.c_void_p(ref_sq.data_ptr()),
        ctypes.c_void_p(hc_scale.data_ptr()), ctypes.c_void_p(hc_base.data_ptr()),
        ctypes.c_void_p(pr_ref.data_ptr()), ctypes.c_void_p(po_ref.data_ptr()), ctypes.c_void_p(co_ref.data_ptr()),
        T, 20480, ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(2.0), 20, cur_st()
    )
    torch.cuda.synchronize()
    g_list = [40, 80] if T <= 16 else [16]
    for g_sp in g_list:
        pr, po, co = [torch.empty((T, k), dtype=torch.float32, device=dev) for k in (4, 4, 16)]
        def run_it(g_sp=g_sp):
            lib_mhc5.run_mhc_prenorm_sinkhorn_dec_v5(
                ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(fn.data_ptr()),
                ctypes.c_void_p(hc_scale.data_ptr()), ctypes.c_void_p(hc_base.data_ptr()),
                ctypes.c_void_p(part_m.data_ptr()), ctypes.c_void_p(dc_m.data_ptr()),
                ctypes.c_void_p(pr.data_ptr()), ctypes.c_void_p(po.data_ptr()), ctypes.c_void_p(co.data_ptr()),
                T, 20480, g_sp,
                ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(2.0), 20, cur_st()
            )
        run_it(); torch.cuda.synchronize()
        e_pr = (pr - pr_ref).abs().max().item()
        e_po = (po - po_ref).abs().max().item()
        e_co = (co - co_ref).abs().max().item()
        assert max(e_pr, e_po, e_co) < 1e-4, f"mHC parity fail T={T} g={g_sp}: {e_pr} {e_po} {e_co}"
        us = bench_graph_us(run_it)
        print(f"  T={T:3d} g_sp={g_sp:2d}: {us:6.2f} us  (max_err pre={e_pr:.2e} post={e_po:.2e} comb={e_co:.2e})")

# =========================================================================
# 2. VERIFY & BENCHMARK PARALLEL <=8-CHUNK PLANNER (TL=36..240 + ADVERSARIAL!)
# =========================================================================
print("\n=== [2] PARALLEL <=8-CHUNK MoE PLANNER (TL=36..240) ===")
lib_rt5 = ctypes.CDLL("/work/libhip_router_topk_plan_v5.so")
for TL, mode_desc in [(36, "C1"), (72, "C2"), (96, "T16"), (144, "C4"), (192, "T32"), (240, "C40"), (72, "C2_adv15"), (144, "C4_adv21")]:
    if "adv15" in mode_desc:
        flat = torch.randint(0, 384, (TL,), dtype=torch.int32, device=dev)
        flat[:15] = 42  # 15 tokens pick expert 42 -> must split into 8 + 7!
        flat[20:31] = 7 # 11 tokens pick expert 7 -> must split into 8 + 3!
        flat[40:44] = -1 # padding!
    elif "adv21" in mode_desc:
        flat = torch.randint(0, 384, (TL,), dtype=torch.int32, device=dev)
        flat[:21] = 100 # 21 tokens -> 8 + 8 + 5!
        flat[50:66] = 5 # 16 tokens -> 8 + 8!
        flat[-6:] = -1
    else:
        flat = torch.randint(0, 384, (TL,), dtype=torch.int32, device=dev)
    ei, go, gc, od = [torch.full((TL,), -99, dtype=torch.int32, device=dev) for _ in range(4)]
    def run_p():
        lib_rt5.run_plan_decode_groups_v5(
            ctypes.c_void_p(flat.data_ptr()), ctypes.c_void_p(ei.data_ptr()),
            ctypes.c_void_p(go.data_ptr()), ctypes.c_void_p(gc.data_ptr()),
            ctypes.c_void_p(od.data_ptr()), TL, cur_st()
        )
    run_p(); torch.cuda.synchronize()
    # Reference <=8 chunk plan
    fl = flat.cpu().tolist()
    pairs = sorted((fl[i] if fl[i] >= 0 else 0x7FFFFF, i) for i in range(TL))
    assert od.cpu().tolist() == [p[1] for p in pairs], f"order mismatch {mode_desc}"
    ref_e, ref_o, ref_c = [], [], []
    pos = 0
    while pos < TL:
        e = pairs[pos][0]
        if e == 0x7FFFFF: break
        end = pos
        while end < TL and pairs[end][0] == e: end += 1
        for off in range(pos, end, 8):
            ref_e.append(e); ref_o.append(off); ref_c.append(min(8, end - off))
        pos = end
    ng = len(ref_e)
    assert ei[:ng].cpu().tolist() == ref_e, f"exp_ids mismatch {mode_desc}"
    assert go[:ng].cpu().tolist() == ref_o, f"grp_offs mismatch {mode_desc}"
    assert gc[:ng].cpu().tolist() == ref_c, f"grp_cnts mismatch {mode_desc}"
    assert all(x == -1 for x in ei[ng:].cpu().tolist()), f"tail exp_ids mismatch {mode_desc}"
    assert all(x == 0 for x in gc[ng:].cpu().tolist()), f"tail grp_cnts mismatch {mode_desc}"
    us = bench_graph_us(run_p)
    print(f"  {mode_desc:10s} TL={TL:3d} groups={ng:3d} max_cnt={max(ref_c)}: {us:5.2f} us  PASS!")

# =========================================================================
# 3. BUILD & AUTOTUNE 4 NEW LEVEL 3 ASM KERNELS
# =========================================================================
lib_aux = ctypes.CDLL("/work/libhip_mxfp8_aux_v5.so")
partial = torch.empty(16 * 16 * 8192, dtype=torch.float32, device=dev)

print("\n=== [3A] LEVEL 3 ASM MXFP8: engram_wkv (3200 x 6144) ===")
N, K = 3200, 6144
torch.manual_seed(7)
w_u8 = torch.randint(0, 256, (N, K), dtype=torch.uint8, device=dev)
w_u8 = torch.where((w_u8 & 0x7F) == 0x7F, torch.zeros_like(w_u8), w_u8)
s_u8 = torch.randint(123, 128, (N, K // 32), dtype=torch.uint8, device=dev)
w_p, s_p = torch.empty_like(w_u8), torch.empty_like(s_u8)
lib_aux.prepack_mxfp8_nt2(ctypes.c_void_p(w_u8.data_ptr()), ctypes.c_void_p(s_u8.data_ptr()),
                          ctypes.c_void_p(w_p.data_ptr()), ctypes.c_void_p(s_p.data_ptr()), N, K, cur_st())
# Reference BF16 weight for parity + rocBLAS baseline!
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import dequant_mxfp8_to_bf16
w_bf16 = dequant_mxfp8_to_bf16(w_u8.view(torch.float8_e4m3fn), s_u8).contiguous()
for M, m_max in [(6, 8), (12, 16)]:
    x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.2
    ref = torch.nn.functional.linear(x, w_bf16)
    us_rb = bench_graph_us(lambda: torch.nn.functional.linear(x, w_bf16))
    best = (1e9, None)
    for w_cta, gsp in [(8, 1)]:
        if (K // 32) % (w_cta * gsp) != 0: continue
        stem = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m{m_max}"
        asm = emit_mxfp8_dec_nt2_asm(stem, N, K, w_cta, gsp, m_max)
        hp = os.path.join(out_m8, f"{stem}.hsaco")
        assemble_hsaco(asm, hp)
        kern = HsacoKernel(hp, stem)
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        def run_k(kern=kern, gsp=gsp, w_cta=w_cta, out=out):
            st_i = torch.cuda.current_stream().cuda_stream
            if gsp == 1:
                p = struct.pack("<QQQQi", x.data_ptr(), w_p.data_ptr(), s_p.data_ptr(), out.data_ptr(), M)
                kern.launch((N // 32, 1, 1), (w_cta * 64, 1, 1), p, st_i)
            else:
                p = struct.pack("<QQQQi", x.data_ptr(), w_p.data_ptr(), s_p.data_ptr(), partial.data_ptr(), M)
                kern.launch((N // 32, gsp, 1), (w_cta * 64, 1, 1), p, st_i)
                lib_aux.run_reduce_splitk_bf16_v5(ctypes.c_void_p(partial.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                                                  M, N, gsp, ctypes.c_void_p(st_i))
        run_k(); torch.cuda.synchronize()
        rel = (out.float() - ref.float()).norm() / ref.float().norm()
        assert rel < 5e-3, f"engram_wkv parity fail {stem}: rel={rel}"
        us = bench_graph_us(run_k)
        if us < best[0]: best = (us, stem, w_cta, gsp, float(rel))
        print(f"  M={M:2d} {stem}: {us:6.2f} us (vs rocBLAS {us_rb:.2f} us = {us_rb/us:.2f}x, rel={rel:.2e})")
    print(f"  >>> WINNER engram_wkv M={M}: {best[1]} = {best[0]:.2f} us (vs {us_rb:.2f} us rocBLAS = {us_rb/best[0]:.2f}x!)")

print("\n=== [3B] LEVEL 3 ASM BF16: indexer_wk (128x512), compressor (1024x5120), dspark_main_proj (640x15360) ===")
bf16_jobs = [
    ("indexer_wk",       128,   512, 0, [(4,1,1)]),
    ("compressor_kvg",  1024,  5120, 1, [(8,1,1)]),
    ("dspark_main_sh",   640, 15360, 0, [(4,1,1), (8,1,1), (4,1,2), (4,1,4), (4,1,8), (2,2,4), (2,2,8), (4,2,2), (4,2,4)]),
]
for label, N, K, out_fp32, cfgs in bf16_jobs:
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.1
    for M, m_max in [(6, 8), (12, 16)]:
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.2
        ref = torch.mm(x, w.T, out_dtype=(torch.float32 if out_fp32 else torch.bfloat16))
        us_rb = bench_graph_us(lambda: torch.mm(x, w.T, out_dtype=(torch.float32 if out_fp32 else torch.bfloat16)))
        best = (1e9, None)
        for wk, wn, gsp in cfgs:
            if (N // 16) % wn != 0: continue
            if (K // 64) % (wk * gsp) != 0: continue
            if ((K // 64) // (wk * gsp)) % 2 != 0: continue
            if wk * wn not in (1, 2, 4, 8): continue
            suf = "f" if out_fp32 else "b"
            stem = f"bf16_nt1_{N}x{K}_wk{wk}_wn{wn}_g{gsp}_m{m_max}_{suf}"
            asm = emit_bf16_mfma_16x16x64_asm(stem, N, K, wk, wn, gsp, m_max, out_fp32=bool(out_fp32))
            hp = os.path.join(out_m8, f"{stem}.hsaco")
            assemble_hsaco(asm, hp)
            kern = HsacoKernel(hp, stem)
            out = torch.empty((M, N), dtype=(torch.float32 if out_fp32 else torch.bfloat16), device=dev)
            gx = (N // 16) // wn
            blk = wk * wn * 64
            def run_b(kern=kern, gx=gx, gsp=gsp, blk=blk, out=out, out_fp32=out_fp32):
                st_i = torch.cuda.current_stream().cuda_stream
                if gsp == 1:
                    p = struct.pack("<QQQi", x.data_ptr(), w.data_ptr(), out.data_ptr(), M)
                    kern.launch((gx, 1, 1), (blk, 1, 1), p, st_i)
                else:
                    p = struct.pack("<QQQi", x.data_ptr(), w.data_ptr(), partial.data_ptr(), M)
                    kern.launch((gx, gsp, 1), (blk, 1, 1), p, st_i)
                    if out_fp32:
                        # simple fp32 reduce test
                        out.copy_(partial[:gsp*M*N].view(gsp, M, N).sum(dim=0))
                    else:
                        lib_aux.run_reduce_splitk_bf16_v5(ctypes.c_void_p(partial.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                                                          M, N, gsp, ctypes.c_void_p(st_i))
            run_b(); torch.cuda.synchronize()
            rel = (out.float() - ref.float()).norm() / ref.float().norm()
            assert rel < 5e-3, f"{label} parity fail {stem}: rel={rel}"
            us = bench_graph_us(run_b)
            if us < best[0]: best = (us, stem, wk, wn, gsp, float(rel))
        print(f"  >>> WINNER {label:15s} M={M:2d}: {best[1]} = {best[0]:6.2f} us (vs rocBLAS {us_rb:6.2f} us = {us_rb/best[0]:.2f}x, rel={best[5]:.2e})")

# =========================================================================
# 4. CHECK C4/C8 (M=24, 48): 2x/3x m16 MXFP8 ASM vs rocBLAS BF16!
# =========================================================================
print("\n=== [4] C4/C8 MXFP8 MULTI-SLICE m16 vs rocBLAS BF16 ===")
for sname, N, K, w_cta, gsp in [("wq_a_wkv", 1792, 5120, 4, 10), ("wq_b", 4096, 1280, 4, 1), ("wo_b", 5120, 1024, 4, 1), ("shared_gu", 576, 5120, 4, 10)]:
    stem = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m16"
    hp = f"/work/hsaco_mxfp8_v2_hiocc/{stem}.hsaco"
    kern = HsacoKernel(hp, stem)
    w_u8 = torch.randint(0, 120, (N, K), dtype=torch.uint8, device=dev)
    s_u8 = torch.randint(123, 128, (N, K // 32), dtype=torch.uint8, device=dev)
    w_p, s_p = torch.empty_like(w_u8), torch.empty_like(s_u8)
    lib_aux.prepack_mxfp8_nt2(ctypes.c_void_p(w_u8.data_ptr()), ctypes.c_void_p(s_u8.data_ptr()),
                              ctypes.c_void_p(w_p.data_ptr()), ctypes.c_void_p(s_p.data_ptr()), N, K, cur_st())
    w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.1
    for M in [24, 48]:
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.2
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        us_rb = bench_graph_us(lambda: torch.nn.functional.linear(x, w_bf16))
        def run_sl(kern=kern, M=M, N=N, K=K, w_cta=w_cta, gsp=gsp):
            st_i = torch.cuda.current_stream().cuda_stream
            for m0 in range(0, M, 16):
                mc = min(16, M - m0)
                xp = x.data_ptr() + m0 * K * 2
                op = out.data_ptr() + m0 * N * 2
                if gsp == 1:
                    p = struct.pack("<QQQQi", xp, w_p.data_ptr(), s_p.data_ptr(), op, mc)
                    kern.launch((N // 32, 1, 1), (w_cta * 64, 1, 1), p, st_i)
                else:
                    p = struct.pack("<QQQQi", xp, w_p.data_ptr(), s_p.data_ptr(), partial.data_ptr(), mc)
                    kern.launch((N // 32, gsp, 1), (w_cta * 64, 1, 1), p, st_i)
                    lib_aux.run_reduce_splitk_bf16_v5(ctypes.c_void_p(partial.data_ptr()), ctypes.c_void_p(op),
                                                      mc, N, gsp, ctypes.c_void_p(st_i))
        us_asm = bench_graph_us(run_sl)
        print(f"  {sname:10s} M={M:2d}: sliced_m16_ASM={us_asm:6.2f} us  vs  rocBLAS_BF16={us_rb:6.2f} us  ({us_rb/us_asm:.2f}x)")
