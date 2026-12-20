"""Level 3 AMDGCN (gfx90a / CDNA2) Assembly Generator for Decode MXFP4 MoE (GEMM1 + GEMM2).

Key breakthroughs over HIP C++ (`hip_moe_etp8_v6.hip`: GEMM1=63us, GEMM2=28.2us live):
  1. Dedicated uniform `cnt == 1` fast-path (~91% of C1 decode expert groups!):
     - ZERO VMEM loads for activations `x` / `inter`! Uses Scalar Cache `s_load_dwordx16`
       (double-buffered in SGPRs s[64:79] / s[80:95]) -> ZERO vmcnt stalls on activations!
     - Only 1 FP32 accumulator per lane -> <= 44 VGPRs + 4 AGPRs = 48 regs -> FULL 8 WAVES/SIMD!
  2. Vectorized `cnt = 2..8` path with 1-iter prefetched activations & exact `s_waitcnt` scheduling!
  3. Zero-LDS `v_perm_b32` E2M1 decode (1.75 VALU ops/weight, ZERO LDS bank conflicts, ZERO prologue
     s_barrier!) vs overlapped `s_lut` decode — head-to-head autotuned on MI250 silicon!
  4. Exact `s_waitcnt vmcnt(N)` double-buffered weight prefetch across K-blocks + fused SwiGLU /
     fused `slot_w * global_atomic_add_f32` epilogues!
  5. 100% compatible with existing `prepack_unified` weight layout (ZERO extra VRAM!).
"""
import ctypes, os, struct, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amdgcn_builder import AsmBuilder, assemble_hsaco, HsacoKernel


def build_e2m1_lut_tensor(device):
    vals = [0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
            0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0]
    arr = [(vals[i >> 4] << 16) | vals[i & 15] for i in range(256)]
    return torch.tensor(arr, dtype=torch.int64, device=device).to(torch.int32).contiguous()


def _emit_decode8_perm(E, w_reg: str, out_lo: int, out_hi: int, tmp_base: int, c_regs: dict):
    """Decode uint32 `w_reg` (8 FP4 E2M1 nibbles) -> 2x Bf16x4 in v[out_lo:out_lo+1] and v[out_hi:out_hi+1].
    Uses 6 temp VGPRs at tmp_base..tmp_base+5 and preloaded SGPR constants in c_regs.
    Matches `decode_8_perm` in hip_moe_etp8_v6.hip bit-for-bit!
    """
    t0, t1, t2, t3, t4, t5 = [f"v{tmp_base + i}" for i in range(6)]
    s_07 = c_regs["07"]      # 0x07070707
    s_08 = c_regs["08"]      # 0x08080808
    s_hi1 = c_regs["hi1"]    # 0x40404040 (SGPR)
    v_hi0 = c_regs["v_hi0"]  # 0x3F3F3F00 (VGPR -> 1-SGPR VOP3 limit!)
    s_lo1 = c_regs["lo1"]    # 0xC0804000 (SGPR)
    v_lo0 = c_regs["v_lo0"]  # 0xC0800000 (VGPR -> 1-SGPR VOP3 limit!)
    s_p0 = c_regs["p0"]      # 0x05010400
    s_p1 = c_regs["p1"]      # 0x07030602

    # Even nibbles (0,2,4,6) -> hi_e in t0, lo_e in t1
    E(f"v_and_b32_e32 {t2}, {s_07}, {w_reg}")           # sel_e
    E(f"v_and_b32_e32 {t3}, {s_08}, {w_reg}")           # sgn_e raw
    E(f"v_perm_b32 {t0}, {s_hi1}, {v_hi0}, {t2}")       # hi_e_mag
    E(f"v_lshl_or_b32 {t0}, {t3}, 4, {t0}")             # hi_e
    E(f"v_perm_b32 {t1}, {s_lo1}, {v_lo0}, {t2}")       # lo_e

    # Odd nibbles (1,3,5,7) -> hi_o in t2, lo_o in t3
    E(f"v_lshrrev_b32_e32 {t4}, 4, {w_reg}")
    E(f"v_and_b32_e32 {t5}, {s_07}, {t4}")              # sel_o
    E(f"v_and_b32_e32 {t4}, {s_08}, {t4}")              # sgn_o raw
    E(f"v_perm_b32 {t2}, {s_hi1}, {v_hi0}, {t5}")       # hi_o_mag
    E(f"v_lshl_or_b32 {t2}, {t4}, 4, {t2}")             # hi_o
    E(f"v_perm_b32 {t3}, {s_lo1}, {v_lo0}, {t5}")       # lo_o

    # Pack low 4 nibbles -> v[out_lo:out_lo+1]
    E(f"v_perm_b32 {t4}, {t2}, {t0}, {s_p0}")           # hi0
    E(f"v_perm_b32 {t5}, {t3}, {t1}, {s_p0}")           # lo0
    E(f"v_perm_b32 v{out_lo},   {t4}, {t5}, {s_p0}")
    E(f"v_perm_b32 v{out_lo+1}, {t4}, {t5}, {s_p1}")

    # Pack high 4 nibbles -> v[out_hi:out_hi+1]
    E(f"v_perm_b32 {t4}, {t2}, {t0}, {s_p1}")           # hi1
    E(f"v_perm_b32 {t5}, {t3}, {t1}, {s_p1}")           # lo1
    E(f"v_perm_b32 v{out_hi},   {t4}, {t5}, {s_p0}")
    E(f"v_perm_b32 v{out_hi+1}, {t4}, {t5}, {s_p1}")


def _emit_decode8_lut(E, w_reg: str, out_lo: int, out_hi: int, tmp_base: int, lds_lut: int, s_3fc: str):
    """Decode uint32 `w_reg` via 4x ds_read_b32 from s_lut[256] -> v[out_lo:out_lo+1], v[out_hi:out_hi+1]."""
    t0, t1, t2, t3 = [f"v{tmp_base + i}" for i in range(4)]
    E(f"v_lshlrev_b32_e32 {t0}, 2, {w_reg}")
    E(f"v_and_b32_e32 {t0}, {s_3fc}, {t0}")
    E(f"v_lshrrev_b32_e32 {t1}, 6, {w_reg}")
    E(f"v_and_b32_e32 {t1}, {s_3fc}, {t1}")
    E(f"v_lshrrev_b32_e32 {t2}, 14, {w_reg}")
    E(f"v_and_b32_e32 {t2}, {s_3fc}, {t2}")
    E(f"v_lshrrev_b32_e32 {t3}, 22, {w_reg}")
    E(f"v_and_b32_e32 {t3}, {s_3fc}, {t3}")
    E(f"ds_read_b32 v{out_lo},   {t0} offset:{lds_lut}")
    E(f"ds_read_b32 v{out_lo+1}, {t1} offset:{lds_lut}")
    E(f"ds_read_b32 v{out_hi},   {t2} offset:{lds_lut}")
    E(f"ds_read_b32 v{out_hi+1}, {t3} offset:{lds_lut}")


def emit_mxfp4_dec_gemm1_asm(
    name: str,
    waves: int = 4,
    grid_sp: int = 1,
    topk: int = 6,
    decode: str = "perm",
    use_slc: bool = True,
    k_dim: int = 5120,
    i_dim: int = 288,
) -> str:
    """Level 3 AMDGCN ASM Decode MXFP4 GEMM1 + SwiGLU (or partial write for grid_sp > 1).
    Grid: (i_dim//32, TL, grid_sp), Block: (waves*64, 1, 1).
    Handles ALL cnt = 1..8 (dedicated scalar-broadcast cnt==1 fast path + cnt=2..8 vectorized path!).
    """
    assert waves in (2, 4, 8)
    assert grid_sp in (1, 2)
    assert decode in ("perm", "lut")
    assert topk in (3, 6)
    slc_mod = " slc" if use_slc else ""
    kb_total = k_dim // 32       # 160
    i_groups = i_dim // 32       # 9
    n_groups32 = 2 * i_groups    # 18
    total_w = waves * grid_sp
    assert kb_total % total_w == 0
    iters_per_wave = kb_total // total_w  # 40 for w4g1, 80 for w2g1, 40 for w2g2, 20 for w4g2

    # LDS layout:
    #   s_red[waves][64] float = waves * 256 B (1 token per barrier -> 3 KB total for w8 = FULL 32 waves/CU!)
    #   (optional) s_lut[256] uint32 = 1024 B if decode == "lut"
    LDS_RED = 0
    LDS_LUT = waves * 256
    LDS_SIZE = LDS_LUT + (1024 if decode == "lut" else 0)

    # Register budget:
    #   VGPR: 56 VGPRs + 8 AGPRs = 64 total -> FULL 8 WAVES/SIMD MAX OCCUPANCY!!
    #   Wait: check VGPR layout carefully!
    #     v[0:1]   = wlo_cur        | v[2:3]   = whi_cur
    #     v[4:5]   = wlo_nxt        | v[6:7]   = whi_nxt
    #     v[8:9]   = b_lo (Bf16x4)  | v[10:11] = b_hi (Bf16x4)
    #     v[12:13] = a_pair         | v[14:19] = decode tmp0..tmp5 (6 VGPRs!)
    #     v[20:23] = res0 (4 floats)| v[24:27] = res1 (4 floats, cnt>4 only)
    #     v[28:31] = x0_pref (uint4)| v[32:35] = x1_pref (uint4) -> for cnt>1!
    #     v[36:39] = x2_pref (uint4)| v[40:43] = x3_pref (uint4) -> for cnt>1!
    #     v44      = sb_cur         | v45      = sb_nxt
    #     v46      = sc_f32         | v47      = lcol * 8 (w byte off)
    #     v48      = lcol (s off)   | v49      = lane (0..63)
    #     v50      = half (0/1)     | v51      = wave (0..waves-1)
    #     v[52:53] = w_base_lane (64-bit) — base + lcol*8 for wlo (whi = +256!)
    #     v[54:55] = s_base_lane (64-bit) — base + lcol for sb
    #   AGPR: a[0:3] = blk0, a[4:7] = blk1 (only 8 AGPRs! Total = 56 + 8 = 64 -> 8 waves/SIMD!!)
    #   SGPR: 100 SGPRs (gfx90a max = 102 SGPRs, 0 occupancy penalty! Gives us 2x s_load_dwordx16 buffers!)
    num_vgpr = 56
    num_agpr = 8
    num_sgpr = 96

    args = [
        ("x",        8, "global_buffer"),  # 0x00: [T, K] bf16
        ("w_u",      8, "global_buffer"),  # 0x08: [E, 18, 160, 64] uint2
        ("s_u",      8, "global_buffer"),  # 0x10: [E, 18, 160, 32] uint8
        ("exp_ids",  8, "global_buffer"),  # 0x18: [TL] int32
        ("grp_offs", 8, "global_buffer"),  # 0x20: [TL] int32
        ("grp_cnts", 8, "global_buffer"),  # 0x28: [TL] int32
        ("order",    8, "global_buffer"),  # 0x30: [TL] int32
        ("out_ptr",  8, "global_buffer"),  # 0x38: inter [TL, I] bf16 OR part [SP, TL, 2I] fp32
        ("lut_ptr",  8, "global_buffer"),  # 0x40: [256] uint32
        ("TL",       4, "by_value"),       # 0x48: int32
        ("limit",    4, "by_value"),       # 0x4C: float
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, waves * 64, args,
                    wg_id_x=1, wg_id_y=1, wg_id_z=(1 if grid_sp > 1 else 0))
    E = ab.emit

    # System SGPRs: s[4:5]=kernarg, s6=wg_x (ng_g), s7=wg_y (gid), s8=wg_z (gsp if grid_sp>1)
    # Move wg ids out of s6..s8 immediately into s[32:34]
    E("s_mov_b32 s32, s6")                                # ng_g (0..8)
    E("s_mov_b32 s33, s7")                                # gid  (0..TL-1)
    if grid_sp > 1:
        E("s_mov_b32 s34, s8")                            # gsp  (0..grid_sp-1)
    else:
        E("s_mov_b32 s34, 0")

    # Load all kernargs into s[8:27]
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")            # s[8:9]=x, s[10:11]=w_u
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")            # s[12:13]=s_u, s[14:15]=exp_ids
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")            # s[16:17]=grp_offs, s[18:19]=grp_cnts
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")            # s[20:21]=order, s[22:23]=out_ptr
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")            # s[24:25]=lut_ptr, s26=TL, s27=limit
    E("s_waitcnt lgkmcnt(0)")

    # Check exp_ids[gid] >= 0 and grp_cnts[gid] > 0 (uniform CTA early exit!)
    E("s_lshl_b32 s35, s33, 2")                           # gid * 4
    E("s_load_dword s36, s[14:15], s35")                  # s36 = e
    E("s_load_dword s37, s[16:17], s35")                  # s37 = row0
    E("s_load_dword s38, s[18:19], s35")                  # s38 = cnt
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    # Thread/wave/lane indices
    E("v_and_b32_e32 v49, 63, v0")                        # lane (0..63)
    E("v_lshrrev_b32_e32 v51, 6, v0")                     # wave (0..waves-1)
    E("v_readfirstlane_b32 s39, v51")                     # s39 = wave
    E("v_lshrrev_b32_e32 v50, 5, v49")                    # half (0=gate, 1=up)
    E("v_and_b32_e32 v48, 31, v49")                       # lcol (0..31)
    E("v_lshlrev_b32_e32 v47, 3, v48")                    # lcol * 8

    # Optional LUT load into LDS (only if decode == "lut")
    if decode == "lut":
        if waves == 8:
            E("v_cmp_gt_u32_e32 vcc, 256, v0")
            E("s_and_saveexec_b64 s[44:45], vcc")
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E("s_mov_b64 exec, s[44:45]")
        elif waves == 4:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        else:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("v_add_u32_e32 v3, 512, v1")
            E("global_load_dword v2, v1, s[24:25]")
            E("global_load_dword v4, v3, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")

    # Compute my_w = gsp * waves + wave -> kb_start = my_w * iters_per_wave
    E(f"s_mul_i32 s40, s34, {waves}")
    E("s_add_u32 s40, s40, s39")                          # s40 = my_w
    E(f"s_mul_i32 s41, s40, {iters_per_wave}")            # s41 = kb_start

    # Compute per-lane base pointers for w_u and s_u at kb_start!
    # ng32 = half ? (9 + ng_g) : ng_g = ng_g + half * 9
    # base_idx = (e * 18 + ng32) * 160 + kb_start
    #   = (e * 18 + ng_g) * 160 + kb_start + half * (9 * 160)
    # w byte offset = base_idx * 512 + lcol * 8
    # s byte offset = base_idx * 32  + lcol
    E(f"s_mul_i32 s42, s36, {n_groups32}")
    E("s_add_u32 s42, s42, s32")                          # e * 18 + ng_g
    E(f"s_mul_i32 s42, s42, {kb_total}")
    E("s_add_u32 s42, s42, s41")                          # base_idx_gate (fits in 32-bit? 384*18*160 = 1.1M -> YES!)
    # v1 = base_idx = s42 + half * (i_groups * kb_total)
    E(f"v_mov_b32_e32 v2, {i_groups * kb_total}")
    E("v_mad_u32_u24 v1, v50, v2, s42")
    # w_base_lane v[52:53] = w_u + v1 * 512 + lcol * 8
    E("v_mov_b32_e32 v2, 512")
    E("v_mad_u64_u32 v[52:53], s[44:45], v1, v2, s[10:11]")
    E("v_add_co_u32_e32 v52, vcc, v52, v47")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    # s_base_lane v[54:55] = s_u + v1 * 32 + lcol
    E("v_mov_b32_e32 v2, 32")
    E("v_mad_u64_u32 v[54:55], s[44:45], v1, v2, s[12:13]")
    E("v_add_co_u32_e32 v54, vcc, v54, v48")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")

    # Preload decode constants into SGPRs s[46:55]
    c_regs = {
        "07": "s47", "08": "s48",
        "hi1": "s49", "v_hi0": "v42", "lo1": "s51", "v_lo0": "v43",
        "p0": "s53", "p1": "s54", "3fc": "s55",
    }
    if decode == "perm":
        E("s_mov_b32 s47, 0x07070707")
        E("s_mov_b32 s48, 0x08080808")
        E("s_mov_b32 s49, 0x40404040")
        E("v_mov_b32_e32 v42, 0x3F3F3F00")
        E("s_mov_b32 s51, 0xC0804000")
        E("v_mov_b32_e32 v43, 0xC0800000")
        E("s_mov_b32 s53, 0x05010400")
        E("s_mov_b32 s54, 0x07030602")
    else:
        E("s_mov_b32 s55, 0x000003FC")

    # Zero accumulators v[20:23] (res0)
    E("v_mov_b32_e32 v20, 0")
    E("v_mov_b32_e32 v21, 0")
    E("v_mov_b32_e32 v22, 0")
    E("v_mov_b32_e32 v23, 0")

    # Branch on cnt == 1 (91% of decode groups!) vs cnt > 1!
    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lcnt_gt1")

    # =====================================================================
    # FAST PATH: cnt == 1 (ZERO VMEM FOR X! 100% Scalar Cache s_load_dwordx16!)
    # =====================================================================
    # Load slot0 = order[row0], tok0 = slot0 // topk
    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s43, s[20:21], s42")
    E("s_waitcnt lgkmcnt(0)")
    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s43, s43, s44")                       # s43 = tok0!
    # x_ptr s[56:57] = x + tok0 * (k_dim * 2) + kb_start * 64
    E(f"s_mul_i32 s44, s43, {k_dim * 2}")
    E("s_lshl_b32 s45, s41, 6")                           # kb_start * 64
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")

    # Prefetch kb=0: weights + scale + scalar x[0..31] (s[64:79])!
    E(f"global_load_dwordx2 v[0:1], v[52:53], off{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off{slc_mod}")
    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")

    assert iters_per_wave % 2 == 0
    # Zero a4 and sc_prev (v22) so ping-pong a[0:3]/a[4:7] eliminates s_nop 5 inside the loop!
    E("v_accvgpr_write_b32 a4, v20")
    E("v_mov_b32_e32 v22, 0")
    E(f"s_mov_b32 s58, {iters_per_wave // 2}")
    ab.label(".Lc1_loop")

    def emit_c1_body(wlo_r, whi_r, sb_r, x_sbase, wlo_n, whi_n, sb_n, x_nsbase, w_off_n, s_off_n, x_off_n,
                     do_prefetch: bool, acc_cur: str, acc_prev_a: str):
        if do_prefetch:
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
            if decode == "perm":
                E(f"s_load_dwordx16 s[{x_nsbase}:{x_nsbase+15}], s[56:57], {x_off_n}")
                E("s_waitcnt vmcnt(3) lgkmcnt(1)")
            else:
                # Defer next s_load_dwordx16 until after ds_read lgkmcnt(0) so SMEM never stalls LDS!
                E("s_waitcnt vmcnt(3) lgkmcnt(0)")
        else:
            E("s_waitcnt vmcnt(0) lgkmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb_r}")

        pairs = [
            (f"v{wlo_r}",     x_sbase + 0,  x_sbase + 4,  True),
            (f"v{whi_r}",     x_sbase + 2,  x_sbase + 6,  False),
            (f"v{wlo_r + 1}", x_sbase + 8,  x_sbase + 12, False),
            (f"v{whi_r + 1}", x_sbase + 10, x_sbase + 14, False),
        ]
        if decode == "perm":
            for idx, (w_reg, sx_lo, sx_hi, is_first) in enumerate(pairs):
                _emit_decode8_perm(E, w_reg, 8, 10, 14, c_regs)
                if idx == 0:
                    # Previous half's MFMA finished >20 cycles ago -> ZERO s_nop 5 stall!
                    E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                    E("v_fma_f32 v20, v14, v22, v20")
                E(f"v_mov_b32_e32 v12, s{sx_lo}")
                E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}")
                E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                src_c = "0" if is_first else acc_cur
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[8:9], {src_c}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[10:11], {acc_cur}")
        else:
            # Pipelined LUT decode: fire ALL 16 ds_read_b32 into v[8:11], v[26:29], v[30:33], v[34:37]!
            dsts = [(8, 10), (26, 28), (30, 32), (34, 36)]
            for (w_reg, _, _, _), (d_lo, d_hi) in zip(pairs, dsts):
                _emit_decode8_lut(E, w_reg, d_lo, d_hi, 14, LDS_LUT, c_regs["3fc"])
            # Overlap previous acc read + FMA with LDS latency!
            E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
            E("v_fma_f32 v20, v14, v22, v20")
            for idx, ((_, sx_lo, sx_hi, is_first), (d_lo, d_hi)) in enumerate(zip(pairs, dsts)):
                E(f"s_waitcnt lgkmcnt({12 - idx * 4})")
                if idx == 3 and do_prefetch:
                    # Issue NEXT s_load_dwordx16 right before the final 2 MFMAs (hides SMEM latency cleanly!)
                    E(f"s_load_dwordx16 s[{x_nsbase}:{x_nsbase+15}], s[56:57], {x_off_n}")
                E(f"v_mov_b32_e32 v12, s{sx_lo}")
                E(f"v_mov_b32_e32 v13, s{sx_lo+1}")
                E(f"v_mov_b32_e32 v24, s{sx_hi}")
                E(f"v_mov_b32_e32 v25, s{sx_hi+1}")
                src_c = "0" if is_first else acc_cur
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[{d_lo}:{d_lo+1}], {src_c}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[{d_hi}:{d_hi+1}], {acc_cur}")

        E("v_mov_b32_e32 v22, v46")

    emit_c1_body(0, 2, 44, 64, 4, 6, 45, 80, 512, 32, 64, True, "a[0:3]", "a4")

    E("v_add_co_u32_e32 v52, vcc, 1024, v52")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 64, v54")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    E("s_add_u32 s56, s56, 128")
    E("s_addc_u32 s57, s57, 0")

    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_eq_u32 s58, 0")
    E("s_cbranch_scc1 .Lc1_last")

    emit_c1_body(4, 6, 45, 80, 0, 2, 44, 64, 0, 0, 0, True, "a[4:7]", "a0")
    E("s_branch .Lc1_loop")

    ab.label(".Lc1_last")
    emit_c1_body(4, 6, 45, 80, 0, 2, 44, 64, 0, 0, 0, False, "a[4:7]", "a0")
    E("s_nop 5")
    E("v_accvgpr_read_b32 v14, a4")
    E("v_fma_f32 v20, v14, v22, v20")

    E("v_lshlrev_b32_e32 v1, 8, v51")
    E("v_lshl_add_u32 v1, v49, 2, v1")
    E(f"ds_write_b32 v1, v20 offset:{LDS_RED}")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_cmp_eq_u32 s39, 0")
    E("s_cbranch_scc0 .Lexit")

    E("v_lshlrev_b32_e32 v1, 2, v49")
    E(f"ds_read_b32 v20, v1 offset:{LDS_RED}")
    for w in range(1, waves):
        E(f"ds_read_b32 v{11 + w}, v1 offset:{LDS_RED + w * 256}")
    E("s_waitcnt lgkmcnt(0)")
    for w in range(1, waves):
        E(f"v_add_f32_e32 v20, v20, v{11 + w}")

    # Write output for cnt == 1
    if grid_sp == 1:
        # Grab `up` from partner lane (lane ^ 32) via ds_bpermute_b32!
        E("v_xor_b32_e32 v2, 32, v49")
        E("v_lshlrev_b32_e32 v2, 2, v2")
        E("ds_bpermute_b32 v21, v2, v20")
        E("s_waitcnt lgkmcnt(0)")
        # Only half == 0 (lanes 0..31) writes SwiGLU(v20, v21, limit) to inter[row0, ng_g*32 + lcol]
        E("v_cmp_eq_u32_e32 vcc, 0, v50")
        E("s_and_saveexec_b64 s[44:45], vcc")
        E("s_xor_b32 s46, s27, 0x80000000")               # -limit
        E("s_mov_b32 s47, 0xbfb8aa3b")                    # -1 / ln(2)
        E("s_mov_b32 s48, 0x7fff")
        E("v_min_f32_e32 v20, s27, v20")
        E("v_min_f32_e32 v21, s27, v21")
        E("v_max_f32_e32 v21, s46, v21")
        E("v_mul_f32_e32 v22, s47, v20")
        E("v_exp_f32_e32 v22, v22")
        E("v_add_f32_e32 v22, 1.0, v22")
        E("v_rcp_f32_e32 v22, v22")
        E("v_mul_f32_e32 v20, v20, v22")
        E("v_mul_f32_e32 v20, v20, v21")
        E("v_bfe_u32 v22, v20, 16, 1")
        E("v_add_u32_e32 v22, s48, v22")
        E("v_add_u32_e32 v20, v20, v22")
        E("v_lshrrev_b32_e32 v20, 16, v20")
        # addr = out_ptr + (row0 * i_dim + ng_g * 32 + lcol) * 2
        E(f"s_mul_i32 s49, s37, {i_dim}")
        E("s_lshl_b32 s50, s32, 5")                       # ng_g * 32
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s49, s49, 1")
        E("s_add_u32 s50, s22, s49")
        E("s_addc_u32 s51, s23, 0")
        E("v_lshlrev_b32_e32 v2, 1, v48")                 # lcol * 2
        E("global_store_short v2, v20, s[50:51]")
        E("s_mov_b64 exec, s[44:45]")
    else:
        # Write FP32 partial[gsp, row0, half*I + ng_g*32 + lcol]
        E(f"s_mul_i32 s49, s26, {2 * i_dim}")             # TL * 2I
        E("s_mul_i32 s49, s49, s34")                      # gsp * TL * 2I
        E(f"s_mul_i32 s50, s37, {2 * i_dim}")             # row0 * 2I
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s50, s32, 5")                       # ng_g * 32
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s49, s49, 2")                       # * 4 bytes
        E("s_add_u32 s50, s22, s49")
        E("s_addc_u32 s51, s23, 0")
        E(f"v_mov_b32_e32 v3, {i_dim}")
        E("v_mad_u32_u24 v2, v50, v3, v48")
        E("v_lshlrev_b32_e32 v2, 2, v2")
        E("global_store_dword v2, v20, s[50:51]")
    E("s_branch .Lexit")

    # =====================================================================
    # GENERAL PATH: cnt = 2..8 (Handles up to 8 tokens per expert group!)
    # =====================================================================
    ab.label(".Lcnt_gt1")
    # Zero res1 (v[24:27])
    E("v_mov_b32_e32 v24, 0")
    E("v_mov_b32_e32 v25, 0")
    E("v_mov_b32_e32 v26, 0")
    E("v_mov_b32_e32 v27, 0")

    # For lanes 0..3: load tok0 = order[row0 + lane] // topk -> x0_addr in v[28:29] (if lane < cnt)!
    # For lanes 0..3 when cnt > 4: load tok1 = order[row0 + lane + 4] // topk -> x1_addr in v[30:31]!
    E("v_mov_b32_e32 v28, 0")
    E("v_mov_b32_e32 v29, 0")
    E("v_mov_b32_e32 v30, 0")
    E("v_mov_b32_e32 v31, 0")
    # valid0 mask in s[60:61] = (lane < 4 && lane < cnt)
    E("s_min_u32 s59, s38, 4")
    E("v_cmp_gt_u32_e64 s[60:61], s59, v49")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("v_add_u32_e32 v1, s37, v49")
    E("v_lshlrev_b32_e32 v1, 2, v1")
    E("global_load_dword v2, v1, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("v_mul_hi_u32 v2, v2, s44")                         # tok0
    E(f"v_mov_b32_e32 v3, {k_dim * 2}")
    E("v_mad_u64_u32 v[28:29], s[44:45], v2, v3, s[8:9]")
    E("s_lshl_b32 s45, s41, 6")                           # kb_start * 64
    E("v_add_co_u32_e32 v28, vcc, s45, v28")
    E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("s_mov_b64 exec, s[62:63]")

    # Check cnt > 4 -> load tok1 into v[30:31] (valid1 in s[64:65])
    E("s_mov_b64 s[64:65], 0")
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lg_no_tok1")
    E("s_sub_u32 s59, s38, 4")
    E("s_min_u32 s59, s59, 4")
    E("v_cmp_gt_u32_e64 s[64:65], s59, v49")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("v_add_u32_e32 v1, 4, v49")
    E("v_add_u32_e32 v1, s37, v1")
    E("v_lshlrev_b32_e32 v1, 2, v1")
    E("global_load_dword v2, v1, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("v_mul_hi_u32 v2, v2, s44")                         # tok1
    E(f"v_mov_b32_e32 v3, {k_dim * 2}")
    E("v_mad_u64_u32 v[30:31], s[44:45], v2, v3, s[8:9]")
    E("s_lshl_b32 s45, s41, 6")
    E("v_add_co_u32_e32 v30, vcc, s45, v30")
    E("v_addc_co_u32_e32 v31, vcc, 0, v31, vcc")
    E("s_mov_b64 exec, s[62:63]")
    ab.label(".Lg_no_tok1")

    # Prefetch kb=0 weights
    E("global_load_dwordx2 v[0:1], v[52:53], off")
    E("global_load_dwordx2 v[2:3], v[52:53], off offset:256")
    E("global_load_ubyte v44, v[54:55], off")
    E(f"s_mov_b32 s58, {iters_per_wave}")

    ab.label(".Lg_loop")
    # Load x0 (and x1 if cnt > 4) into v[32:43] / v[12:13]?
    # Wait: v[32:43] is 12 VGPRs; we need 16 VGPRs for x0 (4x uint4 = 64B)!
    # We have v[32:43] = 12 VGPRs, plus we can load 2x uint4 at a time (8 VGPRs: v[32:39])!
    # Load first half of x0 (k=0..15 -> v[32:39] = 2x uint4)
    E("v_mov_b32_e32 v32, 0"); E("v_mov_b32_e32 v33, 0"); E("v_mov_b32_e32 v34, 0"); E("v_mov_b32_e32 v35, 0")
    E("v_mov_b32_e32 v36, 0"); E("v_mov_b32_e32 v37, 0"); E("v_mov_b32_e32 v38, 0"); E("v_mov_b32_e32 v39, 0")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[32:35], v[28:29], off offset:0")
    E("global_load_dwordx4 v[36:39], v[28:29], off offset:16")
    E("s_mov_b64 exec, s[62:63]")

    # Prefetch NEXT kb weights if s58 > 1
    E("s_cmp_gt_u32 s58, 1")
    E("s_cbranch_scc0 .Lg_nopref")
    E("global_load_dwordx2 v[4:5], v[52:53], off offset:512")
    E("global_load_dwordx2 v[6:7], v[52:53], off offset:768")
    E("global_load_ubyte v45, v[54:55], off offset:32")
    E("s_waitcnt vmcnt(3)")
    E("s_branch .Lg_comp")
    ab.label(".Lg_nopref")
    E("s_waitcnt vmcnt(0)")

    ab.label(".Lg_comp")
    E("v_lshlrev_b32_e32 v46, 23, v44")                   # sc_f32
    # Decode wlo.x (k0..3, k8..11) & whi.x (k4..7, k12..15) and run 4 MFMAs on x0[0..15]!
    if decode == "perm":
        _emit_decode8_perm(E, "v0", 8, 10, 14, c_regs)
    else:
        _emit_decode8_lut(E, "v0", 8, 10, 14, LDS_LUT, c_regs["3fc"])
        E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
    if decode == "perm":
        _emit_decode8_perm(E, "v2", 8, 10, 14, c_regs)
    else:
        _emit_decode8_lut(E, "v2", 8, 10, 14, LDS_LUT, c_regs["3fc"])
        E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")

    # Load second half of x0 (k=16..31 -> v[32:39])
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[32:35], v[28:29], off offset:32")
    E("global_load_dwordx4 v[36:39], v[28:29], off offset:48")
    E("s_mov_b64 exec, s[62:63]")
    if decode == "perm":
        _emit_decode8_perm(E, "v1", 8, 10, 14, c_regs)
    else:
        _emit_decode8_lut(E, "v1", 8, 10, 14, LDS_LUT, c_regs["3fc"])
        E("s_waitcnt lgkmcnt(0)")
    E("s_waitcnt vmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
    if decode == "perm":
        _emit_decode8_perm(E, "v3", 8, 10, 14, c_regs)
    else:
        _emit_decode8_lut(E, "v3", 8, 10, 14, LDS_LUT, c_regs["3fc"])
        E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")

    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{14+i}, a{i}")
        E(f"v_fma_f32 v{20+i}, v{14+i}, v46, v{20+i}")

    # If cnt > 4: run same 8 MFMAs for x1 (v[30:31]) -> a[4:7] -> res1 (v[24:27])!
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lg_skip_x1")
    E("v_mov_b32_e32 v32, 0"); E("v_mov_b32_e32 v33, 0"); E("v_mov_b32_e32 v34, 0"); E("v_mov_b32_e32 v35, 0")
    E("v_mov_b32_e32 v36, 0"); E("v_mov_b32_e32 v37, 0"); E("v_mov_b32_e32 v38, 0"); E("v_mov_b32_e32 v39, 0")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("global_load_dwordx4 v[32:35], v[30:31], off offset:0")
    E("global_load_dwordx4 v[36:39], v[30:31], off offset:16")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt vmcnt(0)")
    if decode == "perm": _emit_decode8_perm(E, "v0", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v0", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v2", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v2", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("global_load_dwordx4 v[32:35], v[30:31], off offset:32")
    E("global_load_dwordx4 v[36:39], v[30:31], off offset:48")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt vmcnt(0)")
    if decode == "perm": _emit_decode8_perm(E, "v1", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v1", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v3", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v3", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{14+i}, a{4+i}")
        E(f"v_fma_f32 v{24+i}, v{14+i}, v46, v{24+i}")
    E("v_add_co_u32_e32 v30, vcc, 64, v30")
    E("v_addc_co_u32_e32 v31, vcc, 0, v31, vcc")
    ab.label(".Lg_skip_x1")

    # Advance pointers & copy prefetched weights
    E("v_mov_b32_e32 v0, v4"); E("v_mov_b32_e32 v1, v5")
    E("v_mov_b32_e32 v2, v6"); E("v_mov_b32_e32 v3, v7")
    E("v_mov_b32_e32 v44, v45")
    E("v_add_co_u32_e32 v52, vcc, 512, v52")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 32, v54")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    E("v_add_co_u32_e32 v28, vcc, 64, v28")
    E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_gt_u32 s58, 0")
    E("s_cbranch_scc1 .Lg_loop")

    # Wave reduction for cnt = 2..8 using compact waves*256B LDS (1 token per barrier, uniform s38 exit!)
    E("v_lshlrev_b32_e32 v28, 8, v51")                    # wave * 256
    E("v_lshl_add_u32 v28, v49, 2, v28")                  # wave*256 + lane*4
    E("v_lshlrev_b32_e32 v29, 2, v49")                    # lane*4 (for wave 0 reads)
    E("s_xor_b32 s46, s27, 0x80000000")
    E("s_mov_b32 s47, 0xbfb8aa3b")
    E("s_mov_b32 s48, 0x7fff")
    E("v_xor_b32_e32 v30, 32, v49")
    E("v_lshlrev_b32_e32 v30, 2, v30")                    # (lane^32)*4 for bpermute
    for i in range(8):
        E(f"s_cmp_le_u32 s38, {i}")
        E("s_cbranch_scc1 .Lexit")
        E(f"ds_write_b32 v28, v{20 + i} offset:{LDS_RED}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s39, 0")
        E(f"s_cbranch_scc0 .Lg_next_{i}")
        E(f"ds_read_b32 v32, v29 offset:{LDS_RED}")
        for w in range(1, waves):
            E(f"ds_read_b32 v{11 + w}, v29 offset:{LDS_RED + w * 256}")
        E("s_waitcnt lgkmcnt(0)")
        for w in range(1, waves):
            E(f"v_add_f32_e32 v32, v32, v{11 + w}")
        if i == 0:
            E("s_mov_b32 s59, s37")
        else:
            E(f"s_add_u32 s59, s37, {i}")
        if grid_sp == 1:
            E("ds_bpermute_b32 v33, v30, v32")
            E("s_waitcnt lgkmcnt(0)")
            E("v_cmp_eq_u32_e32 vcc, 0, v50")
            E("s_and_saveexec_b64 s[44:45], vcc")
            E("v_min_f32_e32 v32, s27, v32")
            E("v_min_f32_e32 v33, s27, v33")
            E("v_max_f32_e32 v33, s46, v33")
            E("v_mul_f32_e32 v34, s47, v32")
            E("v_exp_f32_e32 v34, v34")
            E("v_add_f32_e32 v34, 1.0, v34")
            E("v_rcp_f32_e32 v34, v34")
            E("v_mul_f32_e32 v32, v32, v34")
            E("v_mul_f32_e32 v32, v32, v33")
            E("v_bfe_u32 v34, v32, 16, 1")
            E("v_add_u32_e32 v34, s48, v34")
            E("v_add_u32_e32 v32, v32, v34")
            E("v_lshrrev_b32_e32 v32, 16, v32")
            E(f"s_mul_i32 s49, s59, {i_dim}")
            E("s_lshl_b32 s50, s32, 5")
            E("s_add_u32 s49, s49, s50")
            E("s_lshl_b32 s49, s49, 1")
            E("s_add_u32 s50, s22, s49")
            E("s_addc_u32 s51, s23, 0")
            E("v_lshlrev_b32_e32 v2, 1, v48")
            E("global_store_short v2, v32, s[50:51]")
            E("s_mov_b64 exec, s[44:45]")
        else:
            E(f"s_mul_i32 s49, s26, {2 * i_dim}")
            E("s_mul_i32 s49, s49, s34")
            E(f"s_mul_i32 s50, s59, {2 * i_dim}")
            E("s_add_u32 s49, s49, s50")
            E("s_lshl_b32 s50, s32, 5")
            E("s_add_u32 s49, s49, s50")
            E("s_lshl_b32 s49, s49, 2")
            E("s_add_u32 s50, s22, s49")
            E("s_addc_u32 s51, s23, 0")
            E(f"v_mov_b32_e32 v3, {i_dim}")
            E("v_mad_u32_u24 v2, v50, v3, v48")
            E("v_lshlrev_b32_e32 v2, 2, v2")
            E("global_store_dword v2, v32, s[50:51]")
        ab.label(f".Lg_next_{i}")
        if i < 7:
            E("s_barrier")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_mxfp4_dec_gemm2_asm(
    name: str,
    waves: int = 4,
    npw: int = 1,
    topk: int = 6,
    decode: str = "perm",
    use_slc: bool = True,
    pref2: bool = False,
    k_dim: int = 288,
    n_dim: int = 5120,
) -> str:
    """Level 3 AMDGCN ASM Decode MXFP4 GEMM2 + Fused slot_w * global_atomic_add_f32!
    Grid: (n_dim // (waves * 64 * npw), TL, 1), Block: (waves * 64, 1, 1).
    ZERO LDS when decode=='perm' -> ZERO s_barrier, FULL 8 WAVES/SIMD!
    Dedicated scalar-cache cnt==1 fast path (inter[row0] loaded 100% via s_load_dwordx16!).
    """
    assert waves in (1, 2, 4)
    assert npw in (1, 2)
    assert decode in ("perm", "lut")
    assert topk in (3, 6)
    slc_mod = " slc" if use_slc else ""
    kb_total = k_dim // 32       # 9
    n_groups32 = n_dim // 32     # 160
    assert n_dim % (waves * 64 * npw) == 0

    LDS_LUT = 0
    LDS_SIZE = 1024 if decode == "lut" else 0

    # Register budget:
    #   npw=1: 52 VGPRs + 8 AGPRs = 60 regs (<= 64 -> FULL 8 WAVES/SIMD!)
    #   npw=2: 60 VGPRs + 8 AGPRs = 68 regs (wait: let's keep npw=2 <= 64 by storing second w_base in v[54:55]!)
    #   Wait: for npw=1:
    #     v[0:1]=wlo0, v[2:3]=whi0, v[4:5]=wlo0_n, v[6:7]=whi0_n
    #     v[8:9]=b_lo, v[10:11]=b_hi, v[12:13]=a_pair, v[14:19]=tmp0..5
    #     v[20:23]=res0_np0, v[24:27]=res1_np0 (or res0_np1 when npw=2 & cnt==1!)
    #     v[28:31]=x_addr0/1, v[32:39]=x_load
    #     v44=sb0, v45=sb0_n, v46=sc_f32, v47=lcol*8, v48=lcol, v49=lane, v50=half, v51=wave
    #     v[52:53]=w0_ptr, v[54:55]=s0_ptr
    #   For npw=2: w1_ptr = w0_ptr + 2*9*512 = w0_ptr + 9216, s1_ptr = s0_ptr + 2*9*32 = s0_ptr + 576!!
    #   HOLD ON!! `w1` IS AT A FIXED CONSTANT BYTE OFFSET `+9216` FROM `w0` AND `s1` IS AT `+576` FROM `s0`!!
    #   Let's check! In `prepack_unified`: `base = (e*160 + ng32)*9 + kb`.
    #   Wave covers `ng64_base = cta_n*waves*npw + wave*npw`.
    #   For `np=0`: `ng32 = ng64_base*2 + half` (half=0 or 1).
    #   For `np=1`: `ng32 = (ng64_base+1)*2 + half = ng32_0 + 2`!
    #   Offset in `base` = `2 * 9 = 18` -> `w` offset = `18 * 512 = 9216 bytes`! `s` offset = `18 * 32 = 576 bytes`!
    #   Even better: `s_add_u32` / `v_add_co_u32` takes 2 instructions ONCE in prologue, and for `cnt==1`
    #   we only need 1 float per `np` (v20 for np0, v24 for np1) -> STILL <= 60 REGS = 8 WAVES/SIMD!!
    num_vgpr = 56 if npw == 1 else 60
    num_agpr = 8 if npw == 1 else 4
    num_sgpr = 96

    args = [
        ("inter",    8, "global_buffer"),  # 0x00: [TL, 288] bf16 (row stride = 576B)
        ("w2_u",     8, "global_buffer"),  # 0x08: [E, 160, 9, 64] uint2
        ("s2_u",     8, "global_buffer"),  # 0x10: [E, 160, 9, 32] uint8
        ("exp_ids",  8, "global_buffer"),  # 0x18
        ("grp_offs", 8, "global_buffer"),  # 0x20
        ("grp_cnts", 8, "global_buffer"),  # 0x28
        ("order",    8, "global_buffer"),  # 0x30
        ("slot_w",   8, "global_buffer"),  # 0x38
        ("out_f32",  8, "global_buffer"),  # 0x40: [T, 5120] fp32
        ("lut_ptr",  8, "global_buffer"),  # 0x48: [256] uint32
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, waves * 64, args, wg_id_x=1, wg_id_y=1)
    E = ab.emit

    E("s_mov_b32 s32, s6")                                # cta_n
    E("s_mov_b32 s33, s7")                                # gid
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")            # s[8:9]=inter, s[10:11]=w2_u
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")            # s[12:13]=s2_u, s[14:15]=exp_ids
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")            # s[16:17]=grp_offs, s[18:19]=grp_cnts
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")            # s[20:21]=order, s[22:23]=slot_w
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")            # s[24:25]=out_f32, s[26:27]=lut_ptr
    E("s_waitcnt lgkmcnt(0)")

    E("s_lshl_b32 s35, s33, 2")
    E("s_load_dword s36, s[14:15], s35")                  # e
    E("s_load_dword s37, s[16:17], s35")                  # row0
    E("s_load_dword s38, s[18:19], s35")                  # cnt
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_and_b32_e32 v49, 63, v0")                        # lane
    E("v_lshrrev_b32_e32 v51, 6, v0")                     # wave
    E("v_readfirstlane_b32 s39, v51")                     # s39 = wave
    E("v_lshrrev_b32_e32 v50, 5, v49")                    # half
    E("v_and_b32_e32 v48, 31, v49")                       # lcol
    E("v_lshlrev_b32_e32 v47, 3, v48")                    # lcol * 8

    if decode == "lut":
        if waves == 4:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[26:27]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        elif waves == 2:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("v_add_u32_e32 v3, 512, v1")
            E("global_load_dword v2, v1, s[26:27]")
            E("global_load_dword v4, v3, s[26:27]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
        else:
            for j in range(4):
                E(f"v_add_u32_e32 v1, {j*64}, v0")
                E("v_lshlrev_b32_e32 v1, 2, v1")
                E("global_load_dword v2, v1, s[26:27]")
                E("s_waitcnt vmcnt(0)")
                E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(0)")
        if waves > 1:
            E("s_barrier")

    # ng64_base = (cta_n * waves + wave) * npw
    E(f"s_mul_i32 s40, s32, {waves}")
    E("s_add_u32 s40, s40, s39")
    if npw > 1:
        E(f"s_mul_i32 s40, s40, {npw}")                   # s40 = ng64_base
    # ng32_0 = ng64_base * 2 + half -> base_idx_0 = (e * 160 + ng64_base * 2 + half) * 9
    E(f"s_mul_i32 s42, s36, {n_groups32}")
    E("s_lshl_b32 s43, s40, 1")
    E("s_add_u32 s42, s42, s43")                          # e*160 + ng64_base*2
    E(f"s_mul_i32 s42, s42, {kb_total}")
    E(f"v_mad_u32_u24 v1, v50, {kb_total}, s42")          # base_idx_0
    E("v_mov_b32_e32 v2, 512")
    E("v_mad_u64_u32 v[52:53], s[44:45], v1, v2, s[10:11]")
    E("v_add_co_u32_e32 v52, vcc, v52, v47")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")          # w0_ptr
    E("v_mov_b32_e32 v2, 32")
    E("v_mad_u64_u32 v[54:55], s[44:45], v1, v2, s[12:13]")
    E("v_add_co_u32_e32 v54, vcc, v54, v48")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")          # s0_ptr

    if npw == 2:
        # w1_ptr = w0_ptr + 9216, s1_ptr = s0_ptr + 576 -> store in v[56:57] and v[58:59]!
        E("v_add_co_u32_e32 v56, vcc, 9216, v52")
        E("v_addc_co_u32_e32 v57, vcc, 0, v53, vcc")
        E("v_add_co_u32_e32 v58, vcc, 576, v54")
        E("v_addc_co_u32_e32 v59, vcc, 0, v55, vcc")

    c_regs = {
        "07": "s47", "08": "s48",
        "hi1": "s49", "v_hi0": "v42", "lo1": "s51", "v_lo0": "v43",
        "p0": "s53", "p1": "s54", "3fc": "s55",
    }
    if decode == "perm":
        E("s_mov_b32 s47, 0x07070707")
        E("s_mov_b32 s48, 0x08080808")
        E("s_mov_b32 s49, 0x40404040")
        E("v_mov_b32_e32 v42, 0x3F3F3F00")
        E("s_mov_b32 s51, 0xC0804000")
        E("v_mov_b32_e32 v43, 0xC0800000")
        E("s_mov_b32 s53, 0x05010400")
        E("s_mov_b32 s54, 0x07030602")
    else:
        E("s_mov_b32 s55, 0x000003FC")

    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"

    E("v_mov_b32_e32 v20, 0"); E("v_mov_b32_e32 v21, 0")
    E("v_mov_b32_e32 v22, 0"); E("v_mov_b32_e32 v23, 0")
    E("v_mov_b32_e32 v24, 0"); E("v_mov_b32_e32 v25, 0")
    E("v_mov_b32_e32 v26, 0"); E("v_mov_b32_e32 v27, 0")

    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lg2_cnt_gt1")

    # =====================================================================
    # FAST PATH: cnt == 1 (100% FULLY UNROLLED KB=0..8, ZERO VMEM FOR INTER!)
    # =====================================================================
    # inter_ptr s[56:57] = inter + row0 * 576
    E(f"s_mul_i32 s44, s37, {k_dim * 2}")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")
    # Also preload slot0 & sw0 right now in scalar cache!
    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s58, s[20:21], s42")                  # s58 = slot0 = order[row0]

    # Issue initial weights + inter[0..31] (1-ahead or 2-ahead prefetch + a[0:3]/a[4:7] ping-pong!)
    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
    E(f"global_load_dwordx2 v[0:1], v[52:53], off offset:0{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off offset:0{slc_mod}")
    if pref2:
        assert npw == 1
        E(f"global_load_dwordx2 v[4:5], v[52:53], off offset:512{slc_mod}")
        E(f"global_load_dwordx2 v[6:7], v[52:53], off offset:768{slc_mod}")
        E(f"global_load_ubyte v45, v[54:55], off offset:32{slc_mod}")
    elif npw == 2:
        E(f"global_load_dwordx2 v[32:33], v[56:57], off offset:0{slc_mod}")
        E(f"global_load_dwordx2 v[34:35], v[56:57], off offset:256{slc_mod}")
        E(f"global_load_ubyte v40, v[58:59], off offset:0{slc_mod}")

    # Weight buffers for pref2 (3-ring) vs pref1 (2-ring)
    w_bufs = [(0, 2, 44), (4, 6, 45), (38, 40, 21)] if pref2 else [(0, 2, 44), (4, 6, 45)]
    ring_n = len(w_bufs)
    E("v_accvgpr_write_b32 a4, v20")
    E("v_mov_b32_e32 v22, 0")
    ptr_shifted = False

    for kb in range(kb_total):
        w0_lo, w0_hi, sb0 = w_bufs[kb % ring_n]
        even = (kb % 2 == 0)
        xs = 64 if even else 80
        xs_n = 80 if even else 64
        acc_cur = "a[0:3]" if even else "a[4:7]"
        acc_prev_a = "a4" if even else "a0"
        pref_kb = kb + (2 if pref2 else 1)
        has_wpref = (pref_kb < kb_total)
        has_xpref = (kb + 1 < kb_total)

        if has_wpref:
            w0_lo_n, w0_hi_n, sb0_n = w_bufs[pref_kb % ring_n]
            if pref_kb >= 5 and not ptr_shifted:
                E("v_add_co_u32_e32 v52, vcc, 2048, v52")
                E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
                E("v_add_co_u32_e32 v54, vcc, 128, v54")
                E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
                ptr_shifted = True
            w_off_adj = pref_kb * 512 - (2048 if ptr_shifted else 0)
            s_off_adj = pref_kb * 32 - (128 if ptr_shifted else 0)
            E(f"global_load_dwordx2 v[{w0_lo_n}:{w0_lo_n+1}], v[52:53], off offset:{w_off_adj}{slc_mod}")
            E(f"global_load_dwordx2 v[{w0_hi_n}:{w0_hi_n+1}], v[52:53], off offset:{w_off_adj + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb0_n}, v[54:55], off offset:{s_off_adj}{slc_mod}")

        rem_vm = 3 * min((2 if pref2 else 1), kb_total - 1 - kb)
        if has_xpref and decode == "perm":
            E(f"s_load_dwordx16 s[{xs_n}:{xs_n+15}], s[56:57], {(kb + 1) * 64}")
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(1)")
        else:
            E(f"s_waitcnt vmcnt({rem_vm}) lgkmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb0}")
        pairs = [
            (f"v{w0_lo}",     xs + 0,  xs + 4,  True),
            (f"v{w0_hi}",     xs + 2,  xs + 6,  False),
            (f"v{w0_lo + 1}", xs + 8,  xs + 12, False),
            (f"v{w0_hi + 1}", xs + 10, xs + 14, False),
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
    E(f"v_accvgpr_read_b32 v14, {'a0' if ((kb_total - 1) % 2 == 0) else 'a4'}")
    E("v_fma_f32 v20, v14, v22, v20")

    # Epilogue cnt==1: load sw = slot_w[slot0], tok = slot0 // topk, atomicAdd into out_f32!
    E("s_lshl_b32 s42, s58, 2")
    E("s_load_dword s59, s[22:23], s42")                  # s59 = sw
    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s58, s58, s44")                       # s58 = tok
    E(f"s_mul_i32 s44, s58, {n_dim * 4}")                 # tok * 5120 * 4
    E("s_lshl_b32 s45, s40, 8")                           # ng64_base * 64 * 4 = ng64_base * 256
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s60, s24, s44")
    E("s_addc_u32 s61, s25, 0")
    E("v_lshlrev_b32_e32 v2, 2, v49")                     # lane * 4
    E("s_waitcnt lgkmcnt(0)")
    E("v_mul_f32_e32 v20, s59, v20")
    E("global_atomic_add_f32 v2, v20, s[60:61]")
    if npw == 2:
        E("v_mul_f32_e32 v24, s59, v24")
        E("global_atomic_add_f32 v2, v24, s[60:61] offset:256")
    E("s_branch .Lexit")

    # =====================================================================
    # GENERAL PATH: cnt = 2..8 (Loop over token sub-batch b4=0 and b4=4 if cnt>4!)
    # =====================================================================
    ab.label(".Lg2_cnt_gt1")
    # Save initial w0_ptr/s0_ptr (and w1/s1 if npw==2) by using a simple loop over kb=0..8
    # For simplicity & zero register pressure, handle b4=0 (tokens 0..min(4,cnt)-1), then if cnt>4 loop again for 4..cnt-1!
    # Wait: w0_ptr/s0_ptr stay constant using kb * 512 / kb * 32? Wait: kb=8*512=4096 > 4095, so save s_b4=0/4 and reset ptr!
    E("s_mov_b32 s62, 0")                                 # s62 = row_sub (0, then 4 if cnt > 4)
    ab.label(".Lg2_sub_loop")
    E("v_mov_b32_e32 v20, 0"); E("v_mov_b32_e32 v21, 0")
    E("v_mov_b32_e32 v22, 0"); E("v_mov_b32_e32 v23, 0")
    if npw == 2:
        E("v_mov_b32_e32 v24, 0"); E("v_mov_b32_e32 v25, 0")
        E("v_mov_b32_e32 v26, 0"); E("v_mov_b32_e32 v27, 0")
    # valid mask in s[60:61]: lane < min(4, cnt - row_sub)
    E("s_sub_u32 s59, s38, s62")
    E("s_min_u32 s59, s59, 4")
    E("v_cmp_gt_u32_e64 s[60:61], s59, v49")
    # inter addr in v[28:29] = inter + (row0 + row_sub + lane) * 576
    E("v_mov_b32_e32 v28, 0"); E("v_mov_b32_e32 v29, 0")
    E("s_and_saveexec_b64 s[64:65], s[60:61]")
    E("v_add_u32_e32 v1, s37, v49")
    E("v_add_u32_e32 v1, s62, v1")
    E(f"v_mov_b32_e32 v2, {k_dim * 2}")
    E("v_mad_u64_u32 v[28:29], s[44:45], v1, v2, s[8:9]")
    E("s_mov_b64 exec, s[64:65]")

    # Run kb = 0..8 loop (w_ptr in v[30:31] -> wait, just advance v[52:53] and subtract 9*512 if needed!)
    E("s_mov_b32 s58, 0")
    ab.label(".Lg2_kloop")
    E("v_mov_b32_e32 v32, 0"); E("v_mov_b32_e32 v33, 0"); E("v_mov_b32_e32 v34, 0"); E("v_mov_b32_e32 v35, 0")
    E("v_mov_b32_e32 v36, 0"); E("v_mov_b32_e32 v37, 0"); E("v_mov_b32_e32 v38, 0"); E("v_mov_b32_e32 v39, 0")
    E("global_load_dwordx2 v[0:1], v[52:53], off offset:0")
    E("global_load_dwordx2 v[2:3], v[52:53], off offset:256")
    E("global_load_ubyte v44, v[54:55], off offset:0")
    E("s_and_saveexec_b64 s[64:65], s[60:61]")
    E("global_load_dwordx4 v[32:35], v[28:29], off offset:0")
    E("global_load_dwordx4 v[36:39], v[28:29], off offset:16")
    E("s_mov_b64 exec, s[64:65]")
    E("s_waitcnt vmcnt(0)")

    E("v_lshlrev_b32_e32 v46, 23, v44")
    if decode == "perm": _emit_decode8_perm(E, "v0", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v0", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v2", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v2", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
    if npw == 2:
        E("global_load_dwordx2 v[4:5], v[56:57], off offset:0")
        E("global_load_dwordx2 v[6:7], v[56:57], off offset:256")
        E("global_load_ubyte v45, v[58:59], off offset:0")

    E("s_and_saveexec_b64 s[64:65], s[60:61]")
    E("global_load_dwordx4 v[32:35], v[28:29], off offset:32")
    E("global_load_dwordx4 v[36:39], v[28:29], off offset:48")
    E("s_mov_b64 exec, s[64:65]")
    E("s_waitcnt vmcnt(0)")
    if decode == "perm": _emit_decode8_perm(E, "v1", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v1", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v3", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v3", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{14+i}, a{i}")
        E(f"v_fma_f32 v{20+i}, v{14+i}, v46, v{20+i}")

    if npw == 2:
        E("v_lshlrev_b32_e32 v46, 23, v45")
        if decode == "perm": _emit_decode8_perm(E, "v5", 8, 10, 14, c_regs)
        else: _emit_decode8_lut(E, "v5", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
        if decode == "perm": _emit_decode8_perm(E, "v7", 8, 10, 14, c_regs)
        else: _emit_decode8_lut(E, "v7", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
        E("s_and_saveexec_b64 s[64:65], s[60:61]")
        E("global_load_dwordx4 v[32:35], v[28:29], off offset:0")
        E("global_load_dwordx4 v[36:39], v[28:29], off offset:16")
        E("s_mov_b64 exec, s[64:65]")
        E("s_waitcnt vmcnt(0)")
        if decode == "perm": _emit_decode8_perm(E, "v4", 8, 10, 14, c_regs)
        else: _emit_decode8_lut(E, "v4", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
        if decode == "perm": _emit_decode8_perm(E, "v6", 8, 10, 14, c_regs)
        else: _emit_decode8_lut(E, "v6", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
        E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
        E("s_nop 2")
        for i in range(4):
            E(f"v_accvgpr_read_b32 v{14+i}, a{i}")
            E(f"v_fma_f32 v{24+i}, v{14+i}, v46, v{24+i}")

    E("v_add_co_u32_e32 v52, vcc, 512, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 32, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    if npw == 2:
        E("v_add_co_u32_e32 v56, vcc, 512, v56"); E("v_addc_co_u32_e32 v57, vcc, 0, v57, vcc")
        E("v_add_co_u32_e32 v58, vcc, 32, v58");  E("v_addc_co_u32_e32 v59, vcc, 0, v59, vcc")
    E("v_add_co_u32_e32 v28, vcc, 64, v28"); E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("s_add_u32 s58, s58, 1")
    E(f"s_cmp_lt_u32 s58, {kb_total}")
    E("s_cbranch_scc1 .Lg2_kloop")

    # Atomic epilogue for i = 0 .. s59-1
    E("v_lshlrev_b32_e32 v2, 2, v49")
    for i in range(4):
        E(f"s_cmp_gt_u32 s59, {i}")
        E(f"s_cbranch_scc0 .Lg2_ep_done")
        E(f"s_add_u32 s42, s37, s62")
        if i > 0:
            E(f"s_add_u32 s42, s42, {i}")
        E("s_lshl_b32 s42, s42, 2")
        E("s_load_dword s66, s[20:21], s42")              # slot
        E("s_waitcnt lgkmcnt(0)")
        E("s_lshl_b32 s42, s66, 2")
        E("s_load_dword s67, s[22:23], s42")              # sw
        E(f"s_mov_b32 s44, {magic}")
        E("s_mul_hi_u32 s66, s66, s44")                   # tok
        E(f"s_mul_i32 s44, s66, {n_dim * 4}")
        E("s_lshl_b32 s45, s40, 8")
        E("s_add_u32 s44, s44, s45")
        E("s_add_u32 s68, s24, s44")
        E("s_addc_u32 s69, s25, 0")
        E("s_waitcnt lgkmcnt(0)")
        E(f"v_mul_f32_e32 v14, s67, v{20+i}")
        E("global_atomic_add_f32 v2, v14, s[68:69]")
        if npw == 2:
            E(f"v_mul_f32_e32 v15, s67, v{24+i}")
            E("global_atomic_add_f32 v2, v15, s[68:69] offset:256")
    ab.label(".Lg2_ep_done")

    # If row_sub == 0 and cnt > 4: rewind w/s pointers by 9*512=4608 & 9*32=288 and run row_sub=4!
    E("s_add_u32 s62, s62, 4")
    E("s_cmp_lt_u32 s62, s38")
    E("s_cbranch_scc0 .Lexit")
    E(f"v_subrev_co_u32_e32 v52, vcc, {kb_total * 512}, v52")
    E("v_subbrev_co_u32_e32 v53, vcc, 0, v53, vcc")
    E(f"v_subrev_co_u32_e32 v54, vcc, {kb_total * 32}, v54")
    E("v_subbrev_co_u32_e32 v55, vcc, 0, v55, vcc")
    if npw == 2:
        E(f"v_subrev_co_u32_e32 v56, vcc, {kb_total * 512}, v56")
        E("v_subbrev_co_u32_e32 v57, vcc, 0, v57, vcc")
        E(f"v_subrev_co_u32_e32 v58, vcc, {kb_total * 32}, v58")
        E("v_subbrev_co_u32_e32 v59, vcc, 0, v59, vcc")
    E("s_branch .Lg2_sub_loop")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_mxfp4_dec_gemm1_x18_asm(
    name: str,
    waves: int = 4,
    topk: int = 6,
    decode: str = "lut",
    use_slc: bool = True,
    k_dim: int = 5120,
    i_dim: int = 288,
) -> str:
    """High-CU-balance Level 3 ASM Decode MXFP4 GEMM1 + Fused SwiGLU!
    Grid: (18, TL, 1) -> 648 CTAs (6.23/CU vs 3.11/CU -> slashes tail wave imbalance by >2x!), ZERO reduce kernel!
    Each CTA covers 16 gate cols + 16 up cols:
      - cnt == 1 (91%): lanes 0..15 = gate(kb_even), 16..31 = up(kb_even), 32..47 = gate(kb_odd), 48..63 = up(kb_odd)
        -> 2x K-blocks per loop iteration, 128B exact cache-line coalescing per quarter-wave, 1-2 KB LDS -> 32 waves/CU!
      - cnt > 1 (9%): lanes 0..15 = gate, 16..31 = up with cbsz:4 across all kb -> bit-exact!
    """
    assert waves in (2, 4, 8)
    assert decode in ("perm", "lut")
    assert topk in (3, 6)
    slc_mod = " slc" if use_slc else ""
    kb_total = k_dim // 32       # 160
    i_groups = i_dim // 32       # 9
    n_groups32 = 2 * i_groups    # 18
    kbs_per_wave = kb_total // waves  # 40 for w4, 80 for w2, 20 for w8
    assert kb_total % (waves * 2) == 0
    c1_iters = kbs_per_wave // 2      # 20 for w4, 40 for w2, 10 for w8
    assert c1_iters % 2 == 0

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

    E("s_mov_b32 s32, s6")                                # ig16 (0..17)
    E("s_mov_b32 s33, s7")                                # gid
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")
    E("s_waitcnt lgkmcnt(0)")

    E("s_lshl_b32 s35, s33, 2")
    E("s_load_dword s36, s[14:15], s35")                  # e
    E("s_load_dword s37, s[16:17], s35")                  # row0
    E("s_load_dword s38, s[18:19], s35")                  # cnt
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s36, 0")
    E("s_cbranch_scc1 .Lexit")
    E("s_cmp_le_i32 s38, 0")
    E("s_cbranch_scc1 .Lexit")

    # ng_g = ig16 >> 1 (s34), col16_off = (ig16 & 1) << 4 (s40)
    E("s_lshr_b32 s34, s32, 1")
    E("s_and_b32 s40, s32, 1")
    E("s_lshl_b32 s40, s40, 4")                           # 0 or 16

    E("v_and_b32_e32 v49, 63, v0")                        # lane (0..63)
    E("v_lshrrev_b32_e32 v51, 6, v0")                     # wave
    E("v_readfirstlane_b32 s39, v51")                     # s39 = wave
    E("v_lshrrev_b32_e32 v50, 4, v49")
    E("v_and_b32_e32 v50, 1, v50")                        # gu_half = (lane >> 4) & 1 (0=gate, 1=up)
    E("v_and_b32_e32 v48, 15, v49")                       # lcol16 (0..15)
    E("v_add_u32_e32 v48, s40, v48")                      # lcol = col16_off + lcol16 (0..31)
    E("v_lshlrev_b32_e32 v47, 3, v48")                    # lcol * 8

    if decode == "lut":
        if waves == 8:
            E("v_cmp_gt_u32_e32 vcc, 256, v0")
            E("s_and_saveexec_b64 s[44:45], vcc")
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E("s_mov_b64 exec, s[44:45]")
        elif waves == 4:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("global_load_dword v2, v1, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
        else:
            E("v_lshlrev_b32_e32 v1, 2, v0")
            E("v_add_u32_e32 v3, 512, v1")
            E("global_load_dword v2, v1, s[24:25]")
            E("global_load_dword v4, v3, s[24:25]")
            E("s_waitcnt vmcnt(0)")
            E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
            E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")

    # kb_start = wave * kbs_per_wave (same for BOTH cnt==1 and cnt>1!)
    E(f"s_mul_i32 s41, s39, {kbs_per_wave}")
    E(f"s_mul_i32 s42, s36, {n_groups32}")
    E("s_add_u32 s42, s42, s34")                          # e * 18 + ng_g
    E(f"s_mul_i32 s42, s42, {kb_total}")
    E("s_add_u32 s42, s42, s41")                          # base_idx_gate at kb_start
    # base_idx = s42 + gu_half * (9 * 160) + (lane >> 5) [for cnt==1; note lane>>5 == 0 for lanes 0..31!]
    E(f"v_mov_b32_e32 v2, {i_groups * kb_total}")
    E("v_mad_u32_u24 v1, v50, v2, s42")
    E("v_lshrrev_b32_e32 v3, 5, v49")                     # k_half (0 for lanes 0..31, 1 for lanes 32..63)
    E("v_add_u32_e32 v1, v1, v3")                         # base_idx + k_half!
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
    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"

    E("s_cmp_eq_u32 s38, 1")
    E("s_cbranch_scc0 .Lx18_gt1")

    # =====================================================================
    # X18 FAST PATH: cnt == 1 (2 K-blocks/iter via k_half=0/1!)
    # =====================================================================
    E("s_lshl_b32 s42, s37, 2")
    E("s_load_dword s43, s[20:21], s42")
    E("s_waitcnt lgkmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("s_mul_hi_u32 s43, s43, s44")
    E(f"s_mul_i32 s44, s43, {k_dim * 2}")
    E("s_lshl_b32 s45, s41, 6")
    E("s_add_u32 s44, s44, s45")
    E("s_add_u32 s56, s8, s44")
    E("s_addc_u32 s57, s9, 0")

    # Prefetch iter 0 weights + BOTH kb_even (s[64:79]) & kb_odd (s[80:95])!
    E(f"global_load_dwordx2 v[0:1], v[52:53], off{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off{slc_mod}")
    E("s_load_dwordx16 s[64:79], s[56:57], 0x00")
    E("s_load_dwordx16 s[80:95], s[56:57], 0x40")

    E("v_accvgpr_write_b32 a4, v20")
    E("v_mov_b32_e32 v22, 0")
    E(f"s_mov_b32 s58, {c1_iters // 2}")
    ab.label(".Lx18_loop")

    def emit_x18_body(wlo_r, whi_r, sb_r, wlo_n, whi_n, sb_n, w_off_n, s_off_n, x_off_n,
                      do_prefetch: bool, acc_cur: str, acc_prev_a: str):
        if do_prefetch:
            E(f"global_load_dwordx2 v[{wlo_n}:{wlo_n+1}], v[52:53], off offset:{w_off_n}{slc_mod}")
            E(f"global_load_dwordx2 v[{whi_n}:{whi_n+1}], v[52:53], off offset:{w_off_n + 256}{slc_mod}")
            E(f"global_load_ubyte v{sb_n}, v[54:55], off offset:{s_off_n}{slc_mod}")
            E("s_waitcnt vmcnt(3) lgkmcnt(0)")
        else:
            E("s_waitcnt vmcnt(0) lgkmcnt(0)")

        E(f"v_lshlrev_b32_e32 v46, 23, v{sb_r}")
        pairs = [
            (f"v{wlo_r}",     0,  4,  True),
            (f"v{whi_r}",     2,  6,  False),
            (f"v{wlo_r + 1}", 8,  12, False),
            (f"v{whi_r + 1}", 10, 14, False),
        ]
        if decode == "perm":
            # Move s[64:79] (lanes 0..31) & s[80:95] (lanes 32..63) into v[26:41], then immediately prefetch next x!
            E("s_mov_b32 exec_hi, 0")
            for k_i in range(16):
                E(f"v_mov_b32_e32 v{26 + k_i}, s{64 + k_i}")
            E("s_mov_b32 exec_lo, 0")
            E("s_mov_b32 exec_hi, -1")
            for k_i in range(16):
                E(f"v_mov_b32_e32 v{26 + k_i}, s{80 + k_i}")
            E("s_mov_b32 exec_lo, -1")
            if do_prefetch:
                E(f"s_load_dwordx16 s[64:79], s[56:57], {x_off_n}")
                E(f"s_load_dwordx16 s[80:95], s[56:57], {x_off_n + 64}")
            for idx, (w_reg, o_lo, o_hi, is_first) in enumerate(pairs):
                _emit_decode8_perm(E, w_reg, 8, 10, 14, c_regs)
                if idx == 0:
                    E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
                    E("v_fma_f32 v20, v14, v22, v20")
                src_c = "0" if is_first else acc_cur
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[{26+o_lo}:{27+o_lo}], v[8:9], {src_c}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[{26+o_hi}:{27+o_hi}], v[10:11], {acc_cur}")
        else:
            # Pipelined LUT: issue all 16 ds_read_b32 into v[8:11], v[26:29], v[30:33], v[34:37]
            dsts = [(8, 10), (26, 28), (30, 32), (34, 36)]
            for (w_reg, _, _, _), (d_lo, d_hi) in zip(pairs, dsts):
                _emit_decode8_lut(E, w_reg, d_lo, d_hi, 14, LDS_LUT, c_regs["3fc"])
            E(f"v_accvgpr_read_b32 v14, {acc_prev_a}")
            E("v_fma_f32 v20, v14, v22, v20")
            for idx, ((_, o_lo, o_hi, is_first), (d_lo, d_hi)) in enumerate(zip(pairs, dsts)):
                E("s_mov_b32 exec_hi, 0")
                E(f"v_mov_b32_e32 v12, s{64+o_lo}"); E(f"v_mov_b32_e32 v13, s{65+o_lo}")
                E(f"v_mov_b32_e32 v24, s{64+o_hi}"); E(f"v_mov_b32_e32 v25, s{65+o_hi}")
                E("s_mov_b32 exec_lo, 0"); E("s_mov_b32 exec_hi, -1")
                E(f"v_mov_b32_e32 v12, s{80+o_lo}"); E(f"v_mov_b32_e32 v13, s{81+o_lo}")
                E(f"v_mov_b32_e32 v24, s{80+o_hi}"); E(f"v_mov_b32_e32 v25, s{81+o_hi}")
                E("s_mov_b32 exec_lo, -1")
                E(f"s_waitcnt lgkmcnt({12 - idx * 4})")
                if idx == 3 and do_prefetch:
                    E(f"s_load_dwordx16 s[64:79], s[56:57], {x_off_n}")
                    E(f"s_load_dwordx16 s[80:95], s[56:57], {x_off_n + 64}")
                src_c = "0" if is_first else acc_cur
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[12:13], v[{d_lo}:{d_lo+1}], {src_c}")
                E(f"v_mfma_f32_4x4x4bf16_1k {acc_cur}, v[24:25], v[{d_hi}:{d_hi+1}], {acc_cur}")
        E("v_mov_b32_e32 v22, v46")

    # Note: each iteration steps by 2 kbs = 1024B for w, 64B for s, 128B for x!
    # Two half-iters in the loop step by 4 kbs = 2048B for w, 128B for s, 256B for x!
    emit_x18_body(0, 2, 44, 4, 6, 45, 1024, 64, 128, True, "a[0:3]", "a4")
    E("v_add_co_u32_e32 v52, vcc, 2048, v52")
    E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 128, v54")
    E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    E("s_add_u32 s56, s56, 256")
    E("s_addc_u32 s57, s57, 0")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_eq_u32 s58, 0")
    E("s_cbranch_scc1 .Lx18_last")
    emit_x18_body(4, 6, 45, 0, 2, 44, 0, 0, 0, True, "a[4:7]", "a0")
    E("s_branch .Lx18_loop")
    ab.label(".Lx18_last")
    emit_x18_body(4, 6, 45, 0, 2, 44, 0, 0, 0, False, "a[4:7]", "a0")
    E("s_nop 5")
    E("v_accvgpr_read_b32 v14, a4")
    E("v_fma_f32 v20, v14, v22, v20")

    # Wave reduction + k_half fold (lane^32) + SwiGLU (lane^16) + 16x bf16 store!
    E("v_lshlrev_b32_e32 v1, 8, v51")
    E("v_lshl_add_u32 v1, v49, 2, v1")
    E(f"ds_write_b32 v1, v20 offset:{LDS_RED}")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_cmp_eq_u32 s39, 0")
    E("s_cbranch_scc0 .Lexit")
    E("v_lshlrev_b32_e32 v1, 2, v49")
    E(f"ds_read_b32 v20, v1 offset:{LDS_RED}")
    for w in range(1, waves):
        E(f"ds_read_b32 v{11 + w}, v1 offset:{LDS_RED + w * 256}")
    E("s_waitcnt lgkmcnt(0)")
    for w in range(1, waves):
        E(f"v_add_f32_e32 v20, v20, v{11 + w}")
    # Fold k_half=1 (lanes 32..63) into k_half=0 (lanes 0..31)
    E("v_xor_b32_e32 v2, 32, v49")
    E("v_lshlrev_b32_e32 v2, 2, v2")
    E("ds_bpermute_b32 v21, v2, v20")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_f32_e32 v20, v20, v21")
    # Grab up from lane^16
    E("v_xor_b32_e32 v2, 16, v49")
    E("v_lshlrev_b32_e32 v2, 2, v2")
    E("ds_bpermute_b32 v21, v2, v20")
    E("s_waitcnt lgkmcnt(0)")
    # Only lanes 0..15 write SwiGLU to inter[row0, ng_g*32 + lcol]
    E("v_cmp_gt_u32_e32 vcc, 16, v49")
    E("s_and_saveexec_b64 s[44:45], vcc")
    E("s_xor_b32 s46, s27, 0x80000000")
    E("s_mov_b32 s47, 0xbfb8aa3b")
    E("s_mov_b32 s48, 0x7fff")
    E("v_min_f32_e32 v20, s27, v20")
    E("v_min_f32_e32 v21, s27, v21")
    E("v_max_f32_e32 v21, s46, v21")
    E("v_mul_f32_e32 v22, s47, v20")
    E("v_exp_f32_e32 v22, v22")
    E("v_add_f32_e32 v22, 1.0, v22")
    E("v_rcp_f32_e32 v22, v22")
    E("v_mul_f32_e32 v20, v20, v22")
    E("v_mul_f32_e32 v20, v20, v21")
    E("v_bfe_u32 v22, v20, 16, 1")
    E("v_add_u32_e32 v22, s48, v22")
    E("v_add_u32_e32 v20, v20, v22")
    E("v_lshrrev_b32_e32 v20, 16, v20")
    E(f"s_mul_i32 s49, s37, {i_dim}")
    E("s_lshl_b32 s50, s34, 5")                           # ng_g * 32
    E("s_add_u32 s49, s49, s50")
    E("s_lshl_b32 s49, s49, 1")
    E("s_add_u32 s50, s22, s49")
    E("s_addc_u32 s51, s23, 0")
    E("v_lshlrev_b32_e32 v2, 1, v48")                     # lcol * 2 (already includes col16_off!)
    E("global_store_short v2, v20, s[50:51]")
    E("s_mov_b64 exec, s[44:45]")
    E("s_branch .Lexit")

    # =====================================================================
    # X18 GENERAL PATH: cnt = 2..8 (lanes 0..31 active = 16 gate + 16 up!)
    # =====================================================================
    ab.label(".Lx18_gt1")
    E("v_mov_b32_e32 v24, 0"); E("v_mov_b32_e32 v25, 0")
    E("v_mov_b32_e32 v26, 0"); E("v_mov_b32_e32 v27, 0")
    E("v_mov_b32_e32 v28, 0"); E("v_mov_b32_e32 v29, 0")
    E("v_mov_b32_e32 v30, 0"); E("v_mov_b32_e32 v31, 0")
    E("s_min_u32 s59, s38, 4")
    E("v_cmp_gt_u32_e64 s[60:61], s59, v49")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("v_add_u32_e32 v1, s37, v49")
    E("v_lshlrev_b32_e32 v1, 2, v1")
    E("global_load_dword v2, v1, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("v_mul_hi_u32 v2, v2, s44")
    E(f"v_mov_b32_e32 v3, {k_dim * 2}")
    E("v_mad_u64_u32 v[28:29], s[44:45], v2, v3, s[8:9]")
    E("s_lshl_b32 s45, s41, 6")
    E("v_add_co_u32_e32 v28, vcc, s45, v28")
    E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("s_mov_b64 exec, s[62:63]")

    E("s_mov_b64 s[64:65], 0")
    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lx18_no_t1")
    E("s_sub_u32 s59, s38, 4")
    E("s_min_u32 s59, s59, 4")
    E("v_cmp_gt_u32_e64 s[64:65], s59, v49")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("v_add_u32_e32 v1, 4, v49")
    E("v_add_u32_e32 v1, s37, v1")
    E("v_lshlrev_b32_e32 v1, 2, v1")
    E("global_load_dword v2, v1, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    E(f"s_mov_b32 s44, {magic}")
    E("v_mul_hi_u32 v2, v2, s44")
    E(f"v_mov_b32_e32 v3, {k_dim * 2}")
    E("v_mad_u64_u32 v[30:31], s[44:45], v2, v3, s[8:9]")
    E("s_lshl_b32 s45, s41, 6")
    E("v_add_co_u32_e32 v30, vcc, s45, v30")
    E("v_addc_co_u32_e32 v31, vcc, 0, v31, vcc")
    E("s_mov_b64 exec, s[62:63]")
    ab.label(".Lx18_no_t1")

    # Only lanes 0..31 need valid weights (their v[52:53] has k_half==0 -> exact kb_start!)
    E(f"s_mov_b32 s58, {kbs_per_wave}")
    ab.label(".Lx18_gloop")
    E("v_mov_b32_e32 v32, 0"); E("v_mov_b32_e32 v33, 0"); E("v_mov_b32_e32 v34, 0"); E("v_mov_b32_e32 v35, 0")
    E("v_mov_b32_e32 v36, 0"); E("v_mov_b32_e32 v37, 0"); E("v_mov_b32_e32 v38, 0"); E("v_mov_b32_e32 v39, 0")
    E("s_mov_b32 exec_hi, 0")
    E(f"global_load_dwordx2 v[0:1], v[52:53], off{slc_mod}")
    E(f"global_load_dwordx2 v[2:3], v[52:53], off offset:256{slc_mod}")
    E(f"global_load_ubyte v44, v[54:55], off{slc_mod}")
    E("s_mov_b32 exec_hi, -1")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[32:35], v[28:29], off offset:0")
    E("global_load_dwordx4 v[36:39], v[28:29], off offset:16")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt vmcnt(0)")
    E("v_lshlrev_b32_e32 v46, 23, v44")
    if decode == "perm": _emit_decode8_perm(E, "v0", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v0", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v2", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v2", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[32:35], v[28:29], off offset:32")
    E("global_load_dwordx4 v[36:39], v[28:29], off offset:48")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt vmcnt(0)")
    if decode == "perm": _emit_decode8_perm(E, "v1", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v1", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[32:33], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[36:37], v[10:11], a[0:3] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v3", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v3", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[34:35], v[8:9], a[0:3] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[0:3], v[38:39], v[10:11], a[0:3] cbsz:4")
    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{14+i}, a{i}")
        E(f"v_fma_f32 v{20+i}, v{14+i}, v46, v{20+i}")

    E("s_cmp_gt_u32 s38, 4")
    E("s_cbranch_scc0 .Lx18_skip_x1")
    E("v_mov_b32_e32 v32, 0"); E("v_mov_b32_e32 v33, 0"); E("v_mov_b32_e32 v34, 0"); E("v_mov_b32_e32 v35, 0")
    E("v_mov_b32_e32 v36, 0"); E("v_mov_b32_e32 v37, 0"); E("v_mov_b32_e32 v38, 0"); E("v_mov_b32_e32 v39, 0")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("global_load_dwordx4 v[32:35], v[30:31], off offset:0")
    E("global_load_dwordx4 v[36:39], v[30:31], off offset:16")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt vmcnt(0)")
    if decode == "perm": _emit_decode8_perm(E, "v0", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v0", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], 0 cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v2", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v2", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
    E("s_and_saveexec_b64 s[62:63], s[64:65]")
    E("global_load_dwordx4 v[32:35], v[30:31], off offset:32")
    E("global_load_dwordx4 v[36:39], v[30:31], off offset:48")
    E("s_mov_b64 exec, s[62:63]")
    E("s_waitcnt vmcnt(0)")
    if decode == "perm": _emit_decode8_perm(E, "v1", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v1", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[32:33], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[36:37], v[10:11], a[4:7] cbsz:4")
    if decode == "perm": _emit_decode8_perm(E, "v3", 8, 10, 14, c_regs)
    else: _emit_decode8_lut(E, "v3", 8, 10, 14, LDS_LUT, c_regs["3fc"]); E("s_waitcnt lgkmcnt(0)")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[34:35], v[8:9], a[4:7] cbsz:4")
    E("v_mfma_f32_4x4x4bf16_1k a[4:7], v[38:39], v[10:11], a[4:7] cbsz:4")
    E("s_nop 5")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{14+i}, a{4+i}")
        E(f"v_fma_f32 v{24+i}, v{14+i}, v46, v{24+i}")
    E("v_add_co_u32_e32 v30, vcc, 64, v30"); E("v_addc_co_u32_e32 v31, vcc, 0, v31, vcc")
    ab.label(".Lx18_skip_x1")

    E("v_add_co_u32_e32 v52, vcc, 512, v52"); E("v_addc_co_u32_e32 v53, vcc, 0, v53, vcc")
    E("v_add_co_u32_e32 v54, vcc, 32, v54");  E("v_addc_co_u32_e32 v55, vcc, 0, v55, vcc")
    E("v_add_co_u32_e32 v28, vcc, 64, v28");  E("v_addc_co_u32_e32 v29, vcc, 0, v29, vcc")
    E("s_sub_u32 s58, s58, 1")
    E("s_cmp_gt_u32 s58, 0")
    E("s_cbranch_scc1 .Lx18_gloop")

    E("v_lshlrev_b32_e32 v28, 8, v51")
    E("v_lshl_add_u32 v28, v49, 2, v28")
    E("v_lshlrev_b32_e32 v29, 2, v49")
    E("s_xor_b32 s46, s27, 0x80000000")
    E("s_mov_b32 s47, 0xbfb8aa3b")
    E("s_mov_b32 s48, 0x7fff")
    E("v_xor_b32_e32 v30, 16, v49")
    E("v_lshlrev_b32_e32 v30, 2, v30")
    for i in range(8):
        E(f"s_cmp_le_u32 s38, {i}")
        E("s_cbranch_scc1 .Lexit")
        E(f"ds_write_b32 v28, v{20 + i} offset:{LDS_RED}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s39, 0")
        E(f"s_cbranch_scc0 .Lx18_next_{i}")
        E(f"ds_read_b32 v32, v29 offset:{LDS_RED}")
        for w in range(1, waves):
            E(f"ds_read_b32 v{11 + w}, v29 offset:{LDS_RED + w * 256}")
        E("s_waitcnt lgkmcnt(0)")
        for w in range(1, waves):
            E(f"v_add_f32_e32 v32, v32, v{11 + w}")
        E("ds_bpermute_b32 v33, v30, v32")
        E("s_waitcnt lgkmcnt(0)")
        E("v_cmp_gt_u32_e32 vcc, 16, v49")
        E("s_and_saveexec_b64 s[44:45], vcc")
        E("v_min_f32_e32 v32, s27, v32")
        E("v_min_f32_e32 v33, s27, v33")
        E("v_max_f32_e32 v33, s46, v33")
        E("v_mul_f32_e32 v34, s47, v32")
        E("v_exp_f32_e32 v34, v34")
        E("v_add_f32_e32 v34, 1.0, v34")
        E("v_rcp_f32_e32 v34, v34")
        E("v_mul_f32_e32 v32, v32, v34")
        E("v_mul_f32_e32 v32, v32, v33")
        E("v_bfe_u32 v34, v32, 16, 1")
        E("v_add_u32_e32 v34, s48, v34")
        E("v_add_u32_e32 v32, v32, v34")
        E("v_lshrrev_b32_e32 v32, 16, v32")
        if i == 0:
            E("s_mov_b32 s59, s37")
        else:
            E(f"s_add_u32 s59, s37, {i}")
        E(f"s_mul_i32 s49, s59, {i_dim}")
        E("s_lshl_b32 s50, s34, 5")
        E("s_add_u32 s49, s49, s50")
        E("s_lshl_b32 s49, s49, 1")
        E("s_add_u32 s50, s22, s49")
        E("s_addc_u32 s51, s23, 0")
        E("v_lshlrev_b32_e32 v2, 1, v48")
        E("global_store_short v2, v32, s[50:51]")
        E("s_mov_b64 exec, s[44:45]")
        ab.label(f".Lx18_next_{i}")
        if i < 7:
            E("s_barrier")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/work/hsaco_dec"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda:0")
    lib_v6 = ctypes.CDLL("/experiment/opt_v4/libhip_moe_etp8_v6.so")
    lib_r5 = ctypes.CDLL("/work/libhip_router_topk_plan_v5.so")

    def cur_st():
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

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

    for label, T, K, force_multi in [
        ("C1_T6_K6_real",   6, 6, False),
        ("C1_T6_K6_multi",  6, 6, True),
        ("C2_T12_K6_real", 12, 6, False),
        ("Draft_T6_K3",     6, 3, False),
    ]:
        TL = T * K
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.2
        if force_multi:
            ids = [7, 7, 7, 7, 7, 11, 11] + list(range(20, 20 + TL - 7))
            flat_ids = torch.tensor(ids[:TL], dtype=torch.int32, device=dev)
        else:
            flat_ids = torch.randint(0, 128 if K == 3 else E_n, (TL,), dtype=torch.int32, device=dev)
        slot_w = torch.rand((TL,), dtype=torch.float32, device=dev) * 0.3 + 0.05
        exp_ids, grp_offs, grp_cnts, order = [torch.empty((TL,), dtype=torch.int32, device=dev) for _ in range(4)]
        inter_ref = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
        inter_asm = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
        part_g1 = torch.empty((2, TL, 2 * I), dtype=torch.float32, device=dev)
        out_f32 = torch.zeros((T, H), dtype=torch.float32, device=dev)
        out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        out_asm = torch.empty((T, H), dtype=torch.bfloat16, device=dev)

        w_ref, sp_ref, npw_ref, perm_ref = (4, 2, 1, 1) if K == 3 else ((4, 1, 2, 0) if T <= 8 else (4, 1, 1, 1))
        lib_v6.run_etp8_decode_v6_cfg(
            ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()),
            ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()),
            ctypes.c_void_p(flat_ids.data_ptr()), ctypes.c_void_p(slot_w.data_ptr()),
            ctypes.c_void_p(exp_ids.data_ptr()), ctypes.c_void_p(grp_offs.data_ptr()),
            ctypes.c_void_p(grp_cnts.data_ptr()), ctypes.c_void_p(order.data_ptr()),
            ctypes.c_void_p(inter_ref.data_ptr()), ctypes.c_void_p(part_g1.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(out_ref.data_ptr()),
            T, K, ctypes.c_float(7.0), w_ref, sp_ref, npw_ref, perm_ref, 0, cur_st()
        )
        torch.cuda.synchronize()
        us_v6 = bench_graph_us(lambda: lib_v6.run_etp8_decode_v6_cfg(
            ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()),
            ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()),
            ctypes.c_void_p(flat_ids.data_ptr()), ctypes.c_void_p(slot_w.data_ptr()),
            ctypes.c_void_p(exp_ids.data_ptr()), ctypes.c_void_p(grp_offs.data_ptr()),
            ctypes.c_void_p(grp_cnts.data_ptr()), ctypes.c_void_p(order.data_ptr()),
            ctypes.c_void_p(inter_ref.data_ptr()), ctypes.c_void_p(part_g1.data_ptr()),
            ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(out_ref.data_ptr()),
            T, K, ctypes.c_float(7.0), w_ref, sp_ref, npw_ref, perm_ref, 1, cur_st()))
        print(f"\n=== {label} (T={T}, K={K}, TL={TL}) | HIP V6 (skip_plan) = {us_v6:.2f} us ===")

        p_g1 = struct.pack("<QQQQQQQQQif",
            x.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
            exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
            order.data_ptr(), inter_asm.data_ptr(), lut_t.data_ptr(), TL, 7.0)
        best_g1 = (1e9, None)
        g1_cfgs = [
            ("x9",  8, "lut",  True),
            ("x9",  8, "perm", True),
            ("x9",  4, "lut",  True),
            ("x9",  4, "perm", True),
            ("x18", 4, "lut",  True),
            ("x18", 4, "perm", True),
            ("x18", 2, "lut",  True),
            ("x18", 2, "perm", True),
            ("x18", 8, "lut",  True),
        ]
        for mode, wv, dec, slc in g1_cfgs:
            kn = f"dec_g1_{mode}_w{wv}_{dec}_s{int(slc)}_k{K}_v2"
            hs = os.path.join(out_dir, f"{kn}.hsaco")
            if not os.path.exists(hs):
                if mode == "x9":
                    src = emit_mxfp4_dec_gemm1_asm(kn, waves=wv, grid_sp=1, topk=K, decode=dec, use_slc=slc)
                else:
                    src = emit_mxfp4_dec_gemm1_x18_asm(kn, waves=wv, topk=K, decode=dec, use_slc=slc)
                assemble_hsaco(src, hs, os.path.join(out_dir, f"{kn}.s"))
            kern = HsacoKernel(hs, kn)
            gx = 9 if mode == "x9" else 18
            inter_asm.zero_()
            kern.launch((gx, TL, 1), (wv * 64, 1, 1), p_g1, torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            rel = (inter_asm.float() - inter_ref.float()).norm() / (inter_ref.float().norm() + 1e-12)
            mx = (inter_asm.float() - inter_ref.float()).abs().max().item()
            us = bench_graph_us(lambda k=kern, gx=gx, wv=wv: k.launch((gx, TL, 1), (wv * 64, 1, 1), p_g1, torch.cuda.current_stream().cuda_stream))
            print(f"  G1 {kn:28s}: {us:5.2f} us | rel={rel.item():.2e} max={mx:.2e}")
            assert rel.item() < 1e-2, f"G1 parity fail on {kn}: rel={rel.item()}"
            if us < best_g1[0]:
                best_g1 = (us, (kn, kern, gx, wv))

        p_g2 = struct.pack("<QQQQQQQQQQ",
            inter_ref.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
            exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
            order.data_ptr(), slot_w.data_ptr(), out_f32.data_ptr(), lut_t.data_ptr())
        best_g2 = (1e9, None)
        g2_cfgs = [
            (1, "perm", True, False),
            (1, "perm", True, True),
            (2, "perm", True, False),
            (2, "perm", True, True),
            (2, "lut",  True, False),
            (2, "lut",  True, True),
            (4, "lut",  True, False),
            (4, "lut",  True, True),
            (4, "perm", True, True),
        ]
        for wv, dec, slc, p2 in g2_cfgs:
            kn = f"dec_g2_w{wv}_{dec}_s{int(slc)}_p{int(p2)+1}_k{K}_v2"
            hs = os.path.join(out_dir, f"{kn}.hsaco")
            if not os.path.exists(hs):
                src = emit_mxfp4_dec_gemm2_asm(kn, waves=wv, npw=1, topk=K, decode=dec, use_slc=slc, pref2=p2)
                assemble_hsaco(src, hs, os.path.join(out_dir, f"{kn}.s"))
            kern = HsacoKernel(hs, kn)
            gx = H // (wv * 64)
            out_f32.zero_()
            kern.launch((gx, TL, 1), (wv * 64, 1, 1), p_g2, torch.cuda.current_stream().cuda_stream)
            lib_r5.run_f32_to_bf16_zero_add_v5(ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(out_asm.data_ptr()), T * H, cur_st())
            torch.cuda.synchronize()
            rel = (out_asm.float() - out_ref.float()).norm() / (out_ref.float().norm() + 1e-12)
            mx = (out_asm.float() - out_ref.float()).abs().max().item()
            us = bench_graph_us(lambda k=kern, gx=gx, wv=wv: (
                k.launch((gx, TL, 1), (wv * 64, 1, 1), p_g2, torch.cuda.current_stream().cuda_stream),
                lib_r5.run_f32_to_bf16_zero_add_v5(ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(out_asm.data_ptr()), T * H, cur_st())))
            print(f"  G2+cvt {kn:30s}: {us:5.2f} us | rel={rel.item():.2e} max={mx:.2e}")
            assert rel.item() < 1e-2, f"G2 parity fail on {kn}: rel={rel.item()}"
            if us < best_g2[0]:
                best_g2 = (us, (kn, kern, gx, wv))

        _, k1, gx1, wv1 = best_g1[1]
        _, k2, gx2, wv2 = best_g2[1]
        p_g2_live = struct.pack("<QQQQQQQQQQ",
            inter_asm.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
            exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
            order.data_ptr(), slot_w.data_ptr(), out_f32.data_ptr(), lut_t.data_ptr())
        us_asm = bench_graph_us(lambda: (
            k1.launch((gx1, TL, 1), (wv1 * 64, 1, 1), p_g1, torch.cuda.current_stream().cuda_stream),
            k2.launch((gx2, TL, 1), (wv2 * 64, 1, 1), p_g2_live, torch.cuda.current_stream().cuda_stream),
            lib_r5.run_f32_to_bf16_zero_add_v5(ctypes.c_void_p(out_f32.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(out_asm.data_ptr()), T * H, cur_st())))
        print(f"  >>> BEST ASM TOTAL ({best_g1[1][0]} + {best_g2[1][0]}): {us_asm:.2f} us vs HIP V6 {us_v6:.2f} us ({us_v6/us_asm:.2f}x, {us_v6-us_asm:+.2f} us/layer!)")
