"""Wave 5.4 Level 3 AMDGCN ASM Decode MXFP4 MoE V3 Sweep (T=6, 7, 8, 14, 16).
Upgrades over Wave 5.2 (dec_g1_x9_w8_lut_s1 = 66.4us live at T=7, dec_g2_w2_perm_s1_p1 = 31.8us):
  1. Fully-unrolled 3-ring (2-stage vmcnt(6)!) weight prefetch in dec_g1_x9 (ZERO extra VGPRs -> 8 waves/SIMD!)
  2. Sweeps slc=True/False (L2 reuse for multi-hit experts!), waves=4/8, x9/x18, lut/perm, pref2=True/False
  3. Sweeps dec_g2 with p1/p2, slc=True/False, w1/w2/w4, npw=1/2, lut/perm specifically at T=7, 8, 14!
"""
import ctypes
import os
import struct
import sys
import torch

sys.path.insert(0, "/experiment/wave5")
from mxfp4_decode_asm import (
    AsmBuilder,
    HsacoKernel,
    _emit_decode8_lut,
    _emit_decode8_perm,
    assemble_hsaco,
    build_e2m1_lut_tensor,
    emit_mxfp4_dec_gemm1_asm,
    emit_mxfp4_dec_gemm1_x18_asm,
    emit_mxfp4_dec_gemm2_asm,
)


def emit_mxfp4_dec_gemm1_unroll_pref2_asm(
    name: str,
    waves: int = 8,
    topk: int = 6,
    decode: str = "lut",
    use_slc: bool = True,
    k_dim: int = 5120,
    i_dim: int = 288,
) -> str:
    """Fully unrolled 3-ring (2-stage vmcnt(6)!) Level 3 ASM Decode GEMM1 + SwiGLU!
    Uses existing free VGPRs v[38:41]+v21 for buffer 2 -> STILL 56 VGPRs + 8 AGPRs = 8 WAVES/SIMD!
    """
    assert waves in (4, 8)
    assert decode in ("perm", "lut")
    assert topk in (3, 6)
    slc_mod = " slc" if use_slc else ""
    kb_total = k_dim // 32       # 160
    i_groups = i_dim // 32       # 9
    n_groups32 = 2 * i_groups    # 18
    iters = kb_total // waves    # 20 for w8, 40 for w4

    LDS_RED = 0
    LDS_LUT = waves * 256
    LDS_SIZE = LDS_LUT + (1024 if decode == "lut" else 0)
    num_vgpr = 56
    num_agpr = 8
    num_sgpr = 96

    args = [
        ("x",        8, "global_buffer"),
        ("w_u",      8, "global_buffer"),
        ("s_u",      8, "global_buffer"),
        ("exp_ids",  8, "global_buffer"),
        ("grp_offs", 8, "global_buffer"),
        ("grp_cnts", 8, "global_buffer"),
        ("order",    8, "global_buffer"),
        ("out_ptr",  8, "global_buffer"),
        ("lut_ptr",  8, "global_buffer"),
        ("TL",       4, "by_value"),
        ("limit",    4, "by_value"),
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, waves * 64, args, wg_id_x=1, wg_id_y=1)
    E = ab.emit

    E("s_mov_b32 s32, s6")
    E("s_mov_b32 s33, s7")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")
    E("s_waitcnt lgkmcnt(0)")

    E("s_lshl_b32 s35, s33, 2")
    E("s_load_dword s36, s[14:15], s35")
    E("s_load_dword s37, s[16:17], s35")
    E("s_load_dword s38, s[18:19], s35")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v49, 63, v0")
    E("v_lshrrev_b32_e32 v51, 6, v0")
    E("v_readfirstlane_b32 s39, v51")
    E("v_lshrrev_b32_e32 v50, 5, v49")
    E("v_and_b32_e32 v48, 31, v49")
    E("v_lshlrev_b32_e32 v47, 3, v48")

    if decode == "lut":
        if waves == 8:
            E("v_cmp_gt_u32_e32 vcc, 256, v0")
            E("s_and_saveexec_b64 s[44:45], vcc")
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E("s_mov_b64 exec, s[44:45]")
        else:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")

    E(f"s_mul_i32 s41, s39, {iters}")
    E(f"s_mul_i32 s42, s36, {n_groups32}")
    E("s_add_u32 s42, s42, s32")
    E(f"s_mul_i32 s42, s42, {kb_total}")
    E("s_add_u32 s42, s42, s41")
    E(f"v_mov_b32_e32 v2, {i_groups * kb_total}")
    E("v_mad_u32_u24 v1, v50, v2, s42")
    E("v_mov_b32_e32 v2, 512")
    E("v_mad_u64_u32 v[52:53], s[44:45], v1, v2, s[10:11]")
    E("v_add_co_u32_e32 v52, vcc, v52, v47")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_mov_b32_e32 v2, 32")
    E("v_mad_u64_u32 v[54:55], s[44:45], v1, v2, s[12:13]")
    E("v_add_co_u32_e32 v54, vcc, v54, v48")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")

    c_regs = {
        "07": "s47", "08": "s48",
        "hi1": "s49", "v_hi0": "v42", "lo1": "s51", "v_lo0": "v43",
        "p0": "s53", "p1": "s54", "3fc": "s55",
    }
    if decode == "perm":
        E("s_mov_b32 s47, 0x07070707"); E("s_mov_b32 s48, 0x08080808")
        E("s_mov_b32 s49, 0x40404040"); E("v_mov_b32_e32 v42, 0x3F3F3F00")
        E("s_mov_b32 s51, 0xC0804000"); E("v_mov_b32_e32 v43, 0xC0800000")
        E("s_mov_b32 s53, 0x05010400"); E("s_mov_b32 s54, 0x07030602")
    else:
        E("s_mov_b32 s55, 0x000003FC")

    E("v_mov_b32_e32 v20, 0"); E("v_mov_b32_e32 v21, 0")
    E("v_mov_b32_e32 v22, 0"); E("v_mov_b32_e32 v23, 0")

    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lcnt_gt1")

    # =====================================================================
    # FAST PATH: cnt == 1 FULLY UNROLLED 3-RING (2-STAGE vmcnt(6)!) PREFETCH
    # =====================================================================
    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s43, s[20:21], s42")
    E("s_waitcnt lgkmcnt(0)")
    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s43, s43, s44")
    E(f"s_mul_i32 s44, s43, {k_dim * 2}")
    E("s_lshl_b32 s45, s41, 6")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")

    # 3-ring weight buffers: (wlo, whi, sb)
    w_bufs = [(0, 2, 44), (4, 6, 45), (38, 40, 21)]
    # Prime kb=0 and kb=1 upfront (2 full K-blocks in flight!)
    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
    E(f"global_load_dwordx2 v[0:1], v[52:53], off offset:0{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off offset:0{slc_mod}")
    E(f"global_load_dwordx2 v[4:5], v[52:53], off offset:512{slc_mod}")
    E(f"global_load_dwordx2 v[6:7], v[52:53], off offset:768{slc_mod}")
    E(f"global_load_ubyte v45, v[54:55], off offset:32{slc_mod}")

    E("v_accvgpr_write_b32 a4, v20")
    E("v_mov_b32_e32 v22, 0")
    cur_base_kb = 0

    for kb in range(iters):
        wlo_r, whi_r, sb_r = w_bufs[kb % 3]
        even = (kb % 2 == 0)
        xs = 64 if even else 80
        xs_n = 80 if even else 64
        acc_cur = "a[0:3]" if even else "a[4:7]"
        acc_prev_a = "a4" if even else "a0"
        pref_kb = kb + 2
        has_wpref = (pref_kb < iters)
        has_xpref = (kb + 1 < iters)

        if has_wpref:
            wlo_n, whi_n, sb_n = w_bufs[pref_kb % 3]
            if (pref_kb - cur_base_kb) * 512 + 256 > 4095:
                shift_kbs = pref_kb - cur_base_kb
                E(f"v_add_co_u32_e32 v52, vcc, {shift_kbs * 512}, v52")
                E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
                E(f"v_add_co_u32_e32 v54, vcc, {shift_kbs * 32}, v54")
                E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
                cur_base_kb = pref_kb
            w_off = (pref_kb - cur_base_kb) * 512
            s_off = (pref_kb - cur_base_kb) * 32
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off}{slc_mod}")

        rem_vm = 3 * min(2, iters - 1 - kb)
        if has_xpref and decode == "perm":
            E(f"s_load_dwordx16 s[{xs_n}:{xs_n+15}], s[56:57], {(kb + 1) * 64}")
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(1)")
        else:
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb_r}")
        pairs = [
            (f"v{wlo_r}",     xs + 0,  xs + 4,  True),
            (f"v{whi_r}",     xs + 2,  xs + 6,  False),
            (f"v{wlo_r + 1}", xs + 8,  xs + 12, False),
            (f"v{whi_r + 1}", xs + 10, xs + 14, False),
        ]
        if decode == "perm":
            for idx, (w_reg, sx_lo, sx_hi, is_first) in enumerate(pairs):
                _emit_decode8_perm(E, w_reg, 8, 10, 14, c_regs)
                if idx == 0 and kb > 0:
                    E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                    E("v_fma_f32 v20, v14, v22, v20")
                E(f"v_mov_b32_e32 v12, s{sx_lo}"); E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}"); E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], {'0' if is_first else acc_cur}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[10:11], {acc_cur}")
        else:
            dsts = [(8, 10), (26, 28), (30, 32), (34, 36)]
            for (w_reg, _, _, _), (d_lo, d_hi) in zip(pairs, dsts):
                _emit_decode8_lut(E, w_reg, d_lo, d_hi, 14, LDS_LUT, c_regs["3fc"])
            if kb > 0:
                E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                E("v_fma_f32 v20, v14, v22, v20")
            for idx, ((_, sx_lo, sx_hi, is_first), (d_lo, d_hi)) in enumerate(zip(pairs, dsts)):
                E(f"s_waitcnt lgkmcnt({12 - idx * 4})")
                if idx == 3 and has_xpref:
                    E(f"s_load_dwordx16 s[{xs_n}:{xs_n+15}], s[56:57], {(kb + 1) * 64}")
                E(f"v_mov_b32_e32 v12, s{sx_lo}"); E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}"); E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[{d_lo}:{d_lo+1}], {'0' if is_first else acc_cur}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[{d_hi}:{d_hi+1}], {acc_cur}")
        E("v_mov_b32_e32 v22, v46")

    E("s_nop 5")
    E(f"v_accvgpr_read_b32 v14, {'a0' if ((iters - 1) % 2 == 0) else 'a4'}")
    E("v_fma_f32 v20, v14, v22, v20")

    # Re-use exact tail from emit_mxfp4_dec_gemm1_asm (cnt==1 reduce + SwiGLU + cnt>1 path)
    # Grab lines from reference emit_mxfp4_dec_gemm1_asm starting at `.Lcnt_gt1`!
    ref_src = emit_mxfp4_dec_gemm1_asm(name, waves=waves, grid_sp=1, topk=topk, decode=decode, use_slc=use_slc)
    # Extract wave reduce + SwiGLU epilogue (between v_lshlrev_b32_e32 v1, 8, v51 and .Lexit)
    marker = "v_lshlrev_b32_e32 v1, 8, v51"
    idx_m = ref_src.index(marker)
    idx_e = ref_src.index("s_endpgm") + len("s_endpgm")
    tail_lines = ref_src[idx_m:idx_e].splitlines()
    for ln in tail_lines:
        s = ln.strip()
        if s and not s.startswith(";"):
            ab.lines.append(ln)
    return ab.build()


def bench_graph_us(fn, reps=20, iters=15):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / (iters * reps)


def main():
    out_dir = "/experiment/wave5/hsaco_dec_v3"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    lib_v6 = ctypes.CDLL("/experiment/opt_v5/libhip_moe_etp8_v6.so")
    lib_r5 = ctypes.CDLL("/experiment/opt_v5/libhip_router_topk_plan_v5.so")

    def cur_st():
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    E_n, H, I = 384, 5120, 288
    torch.manual_seed(42)
    w13_raw = torch.randint(0, 256, (E_n, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13_raw = torch.randint(123, 127, (E_n, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w13_u, s13_u = torch.empty_like(w13_raw), torch.empty_like(s13_raw)
    lib_v6.prepack_unified(ctypes.c_void_p(w13_raw.data_ptr()), ctypes.c_void_p(s13_raw.data_ptr()),
                           ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()), E_n, 2 * I, H, cur_st())
    del w13_raw, s13_raw
    w2_raw = torch.randint(0, 256, (E_n, H, I // 2), dtype=torch.uint8, device=dev)
    s2_raw = torch.randint(123, 127, (E_n, H, I // 32), dtype=torch.uint8, device=dev)
    w2_u, s2_u = torch.empty_like(w2_raw), torch.empty_like(s2_raw)
    lib_v6.prepack_unified(ctypes.c_void_p(w2_raw.data_ptr()), ctypes.c_void_p(s2_raw.data_ptr()),
                           ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()), E_n, H, I, cur_st())
    del w2_raw, s2_raw
    lut_t = build_e2m1_lut_tensor(dev)
    torch.cuda.synchronize()

    for label, T, K in [
        ("C1_DS5_T6",  6, 6),
        ("C1_DS6_T7",  7, 6),
        ("C1_DS7_T8",  8, 6),
        ("C2_DS6_T14", 14, 6),
        ("C2_DS7_T16", 16, 6),
        ("Draft_T7",   7, 3),
    ]:
        TL = T * K
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.2
        flat_ids = torch.randint(0, 128 if K == 3 else E_n, (TL,), dtype=torch.int32, device=dev)
        slot_w = torch.rand((TL,), dtype=torch.float32, device=dev) * 0.3 + 0.05
        exp_ids, grp_offs, grp_cnts, order = [torch.empty((TL,), dtype=torch.int32, device=dev) for _ in range(4)]
        inter_ref = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
        inter_asm = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
        part_g1 = torch.empty((2, TL, 2 * I), dtype=torch.float32, device=dev)
        out_f32 = torch.zeros((T, H), dtype=torch.float32, device=dev)
        out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        out_asm = torch.empty((T, H), dtype=torch.bfloat16, device=dev)

        lib_v6.run_etp8_decode_v6_cfg(
            ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()),
            ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()),
            ctypes.c_void_p(flat_ids.data_ptr()), ctypes.c_void_p(slot_w.data_ptr()),
            ctypes.c_void_p(exp_ids.data_ptr()), ctypes.c_void_p(grp_offs.data_ptr()),
            ctypes.c_void_p(grp_cnts.data_ptr()), ctypes.c_void_p(order.data_ptr()),
            ctypes.c_void_p(inter_ref.data_ptr()), ctypes.c_void_p(part_g1.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(out_ref.data_ptr()),
            T, K, ctypes.c_float(7.0), 4, 1, 2, 0, 0, cur_st()
        )
        torch.cuda.synchronize()
        n_uniq = int((exp_ids >= 0).sum().item())
        print(f"\n=== {label} (T={T}, K={K}, TL={TL}, active_grps={n_uniq}) ===", flush=True)

        p_g1 = struct.pack("<QQQQQQQQQif",
            x.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
            exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
            order.data_ptr(), inter_asm.data_ptr(), lut_t.data_ptr(), TL, 7.0)
        g1_cfgs = [
            ("v2_x9",   8, "lut",  True),   # current baseline!
            ("v2_x9",   8, "lut",  False),
            ("p2_x9",   8, "lut",  True),   # NEW 3-ring pref2 unrolled!
            ("p2_x9",   8, "lut",  False),
            ("p2_x9",   8, "perm", True),
            ("p2_x9",   4, "lut",  True),
            ("p2_x9",   4, "lut",  False),
            ("v2_x18",  4, "lut",  True),
            ("v2_x18",  4, "lut",  False),
            ("v2_x18",  8, "lut",  True),
        ]
        for mode, wv, dec, slc in g1_cfgs:
            kn = f"dec_g1_{mode}_w{wv}_{dec}_s{int(slc)}_k{K}_v3"
            hs = os.path.join(out_dir, f"{kn}.hsaco")
            if not os.path.exists(hs):
                if mode == "v2_x9":
                    src = emit_mxfp4_dec_gemm1_asm(kn, waves=wv, grid_sp=1, topk=K, decode=dec, use_slc=slc)
                elif mode == "p2_x9":
                    src = emit_mxfp4_dec_gemm1_unroll_pref2_asm(kn, waves=wv, topk=K, decode=dec, use_slc=slc)
                else:
                    src = emit_mxfp4_dec_gemm1_x18_asm(kn, waves=wv, topk=K, decode=dec, use_slc=slc)
                assemble_hsaco(src, hs, os.path.join(out_dir, f"{kn}.s"))
            kern = HsacoKernel(hs, kn)
            gx = 18 if "x18" in mode else 9
            inter_asm.zero_()
            kern.launch((gx, TL, 1), (wv * 64, 1, 1), p_g1, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            rel = (inter_asm.float() - inter_ref.float()).norm() / (inter_ref.float().norm() + 1e-12)
            assert rel.item() < 1e-2, f"G1 parity FAIL {kn}: rel={rel.item()}"
            us = bench_graph_us(lambda k=kern, gx=gx, wv=wv: k.launch((gx, TL, 1), (wv * 64, 1, 1), p_g1, torch.cuda.current_stream().cuda_stream))
            print(f"  G1 {kn:32s}: {us:5.2f} us (rel={rel.item():.1e})", flush=True)

        p_g2 = struct.pack("<QQQQQQQQQQ",
            inter_ref.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
            exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
            order.data_ptr(), slot_w.data_ptr(), out_f32.data_ptr(), lut_t.data_ptr())
        g2_cfgs = [
            (2, 1, "perm", True,  False),  # current C1 baseline!
            (2, 1, "perm", True,  True),
            (2, 1, "perm", False, True),
            (2, 1, "lut",  True,  True),   # current C2 baseline!
            (2, 1, "lut",  False, True),
            (1, 1, "perm", True,  True),
            (1, 1, "perm", False, True),
            (1, 1, "lut",  True,  True),
            (4, 1, "lut",  True,  True),
            (4, 1, "perm", True,  True),
        ]
        for wv, npw, dec, slc, p2 in g2_cfgs:
            kn = f"dec_g2_w{wv}_np{npw}_{dec}_s{int(slc)}_p{int(p2)+1}_k{K}_v3"
            hs = os.path.join(out_dir, f"{kn}.hsaco")
            if not os.path.exists(hs):
                src = emit_mxfp4_dec_gemm2_asm(kn, waves=wv, npw=npw, topk=K, decode=dec, use_slc=slc, pref2=p2)
                assemble_hsaco(src, hs, os.path.join(out_dir, f"{kn}.s"))
            kern = HsacoKernel(hs, kn)
            gx = H // (wv * 64 * npw)
            out_f32.zero_()
            kern.launch((gx, TL, 1), (wv * 64, 1, 1), p_g2, torch.cuda.current_stream().cuda_stream)
            lib_r5.run_f32_to_bf16_zero_add_v5(ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(out_asm.data_ptr()), T * H, cur_st())
            torch.cuda.synchronize()
            rel = (out_asm.float() - out_ref.float()).norm() / (out_ref.float().norm() + 1e-12)
            assert rel.item() < 1e-2, f"G2 parity FAIL {kn}: rel={rel.item()}"
            us = bench_graph_us(lambda k=kern, gx=gx, wv=wv: k.launch((gx, TL, 1), (wv * 64, 1, 1), p_g2, torch.cuda.current_stream().cuda_stream))
            print(f"  G2 {kn:32s}: {us:5.2f} us (rel={rel.item():.1e})", flush=True)


if __name__ == "__main__":
    main()
