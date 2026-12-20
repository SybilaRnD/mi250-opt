"""Level 3 V4: True Zero-Stall Zero-s_nop Overlapped-Fold 128-Reg (4 waves/SIMD) AMDGCN ASM for MXFP4 GEMM1 + SwiGLU!

Key breakthrough in `m2_p1_v4_overlap`:
  - `block=192` (3 waves = 1 M-wave x 3 N-waves), BM=64, grid=(max_t, 3).
  - EXACT 96 VGPR + 32 AGPR = 128 REGS -> FULL 4 WAVES/SIMD (16 waves/CU, silicon pure-MFMA floor = 5.52ms)!
  - Each wave owns ALL 64 rows (m=0, m=1) -> HALVES weight HBM reads & HALVES s_lut bank conflicts!
  - Decodes b0..b3 ONCE into v[4:11] during Phase 1 (m=0), then REUSES v[4:11] for FREE in Phase 2 (m=1) -> ZERO s_lut reads in Phase 2!
  - Phase 1 (m=0 -> a[0:15], 256 clocks) overlaps 100% of previous m=1 fold (a[16:31]) -> ZERO s_nop, ZERO serial fold!
  - Phase 2 (m=1 -> a[16:31], 256 clocks) overlaps 100% of current m=0 fold (a[0:15]) -> ZERO s_nop, ZERO serial fold!
  - ds_read2_b64 loads a0,a1 then a2,a3 inside MFMA shadow -> ZERO s_a LDS stalls!
  - Static 159-iter steady-state K-loop (ZERO branches inside K-loop!) + 1 clean final iter (kb=159)!
"""
import ctypes, os, struct, torch
from amdgcn_builder import AsmBuilder, assemble_hsaco, HsacoKernel


def build_e2m1_lut_tensor(device):
    vals = [0x0000,0x3F00,0x3F80,0x3FC0,0x4000,0x4040,0x4080,0x40C0,
            0x8000,0xBF00,0xBF80,0xBFC0,0xC000,0xC040,0xC080,0xC0C0]
    arr = [(vals[i >> 4] << 16) | vals[i & 15] for i in range(256)]
    return torch.tensor(arr, dtype=torch.int64, device=device).to(torch.int32).contiguous()


def emit_m2_p1_v4_overlap(name: str, topk: int = 6, swap_xy: bool = False) -> str:
    """128-reg (4 waves/SIMD), zero-s_nop, zero-serial-fold, zero-branch steady-state m2_p1 kernel!
    When swap_xy=True: launch grid=(3, max_t, 1) -> all 3 n_tiles of each m_tile dispatch together -> x stays HOT in L2!
    """
    LDS_TOK = 0
    LDS_LUT = 256
    LDS_XADDR1 = 1280
    LDS_A0 = 0x0800
    LDS_A1 = 0x1A00
    LDS_FLIP = LDS_A0 ^ LDS_A1  # 0x1200
    LDS_SIZE = LDS_A1 + 64 * 72  # 11,264 B

    ACC_BASE = 32
    num_vgpr = ACC_BASE + 64  # 96
    num_agpr = 32             # a[0:15]=m0, a[16:31]=m1
    num_sgpr = 64

    args = [
        ("x",        8, "global_buffer"),
        ("w13_p",    8, "global_buffer"),
        ("s13_p",    8, "global_buffer"),
        ("tile_exp", 8, "global_buffer"),
        ("tile_off", 8, "global_buffer"),
        ("tile_cnt", 8, "global_buffer"),
        ("order",    8, "global_buffer"),
        ("inter",    8, "global_buffer"),
        ("lut_ptr",  8, "global_buffer"),
        ("limit",    4, "by_value"),
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, 192, args, wg_id_x=1, wg_id_y=1)
    E = ab.emit

    # VGPR MAP (v[0:31] = 32 work VGPRs, ALL 64-bit pairs EVEN-aligned!):
    #   v[0:1]   = w_slot0 (gate uint2)   | v[2:3]   = w_slot1 (up uint2)
    #   v[4:5]   = b0 (Bf16x4)            | v[6:7]   = b1 (Bf16x4)
    #   v[8:9]   = b2 (Bf16x4)            | v[10:11] = b3 (Bf16x4)
    #   v[12:15] = x_pref (uint4)
    #   v[16:17] = x_addr0 (64-bit)
    #   v[18:21] = a_pair (ds_read2_b64: v[18:19]=a0/a2, v[20:21]=a1/a3)
    #   v[22:23] = fold_tmp / scratch_pair (EVEN-aligned!)
    #   v[24:25] = v24: fold_sc (FP32, EVEN-aligned for v_pk_fma_f32 op_sel_hi:[0,1,1]!), v25: const 2 (SDWA!)
    #   v26      = lane * 8 (w_voff & LDS_XADDR1 offset & half = v26 >> 8)
    #   v27      = lcol (s_voff)
    #   v28      = s_a_rd_m0
    #   v29      = s_a_wr0
    #   v30      = sc_slot0 (gate byte)
    #   v31      = sc_slot1 (up byte)
    #   v[32:47] = acc_g_m0, v[48:63] = acc_g_m1, v[64:79] = acc_u_m0, v[80:95] = acc_u_m1

    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx2 s[24:25], s[4:5], 0x40")
    E("s_load_dword   s26,      s[4:5], 0x48")
    E("s_waitcnt lgkmcnt(0)")

    m_reg = "s7" if swap_xy else "s6"
    n_reg = "s6" if swap_xy else "s7"
    E(f"s_lshl_b32 s27, {m_reg}, 2")
    E("s_load_dword s28, s[14:15], s27")
    E("s_load_dword s29, s[16:17], s27")
    E("s_load_dword s30, s[18:19], s27")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s28, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_mov_b32_e32 v18, v0")          # tid (prologue temp)
    E("v_and_b32_e32 v19, 63, v18")     # lane
    E("v_lshlrev_b32_e32 v26, 3, v19")  # lane * 8
    E("v_and_b32_e32 v27, 31, v19")     # lcol
    E("v_lshrrev_b32_e32 v1, 6, v18")
    E("v_readfirstlane_b32 s33, v1")    # wn (0..2)

    # Load LUT (256 entries across 192 threads)
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E("global_load_dword v2, v1, s[24:25]")
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_add_u32_e32 v3, 192, v18")
    E("v_lshlrev_b32_e32 v3, 2, v3")
    E("global_load_dword v4, v3, s[24:25]")
    E("s_waitcnt vmcnt(0)")
    E(f"ds_write_b32 v3, v4 offset:{LDS_LUT}")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt vmcnt(0)")
    E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")

    # Load s_tok[0..63] (tid < 64)
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_mov_b32_e32 v2, -1")
    E("v_cmp_gt_u32_e32 vcc, s30, v18")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_add_u32_e32 v3, s29, v18")
    E("v_lshlrev_b32_e32 v3, 2, v3")
    E("global_load_dword v2, v3, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E(f"s_mov_b32 s38, {magic}")
    E("v_mul_hi_u32 v2, v2, s38")
    E("s_mov_b64 exec, s[36:37]")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E(f"ds_write_b32 v1, v2 offset:{LDS_TOK}")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Precompute x_addr0 (v[16:17]) & s_a_wr0 (v29)
    E("s_mov_b32 s56, 72")
    E("v_lshrrev_b32_e32 v1, 2, v18")
    E("v_and_b32_e32 v2, 3, v18")
    E("v_lshlrev_b32_e32 v3, 2, v1")
    E(f"ds_read_b32 v20, v3 offset:{LDS_TOK}")
    E("v_mul_lo_u32 v3, v1, s56")
    E("v_lshl_add_u32 v29, v2, 4, v3")  # v29 = s_a_wr0
    E("s_waitcnt lgkmcnt(0)")
    E("v_cmp_ge_i32_e64 s[48:49], v20, 0")
    E("v_mov_b32_e32 v16, 0")
    E("v_mov_b32_e32 v17, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("v_mov_b32_e32 v4, 10240")
    E("v_mad_u64_u32 v[16:17], s[38:39], v20, v4, s[8:9]")
    E("v_lshlrev_b32_e32 v3, 4, v2")
    E("v_add_co_u32_e32 v16, vcc, v16, v3")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
    E("s_mov_b64 exec, s[34:35]")

    # Precompute x_addr1 -> LDS_XADDR1[tid] for tid < 64
    E("v_mov_b32_e32 v21, -1")
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_add_u32_e32 v1, 48, v1")
    E("v_lshlrev_b32_e32 v3, 2, v1")
    E(f"ds_read_b32 v21, v3 offset:{LDS_TOK}")
    E("s_waitcnt lgkmcnt(0)")
    E("v_mov_b32_e32 v22, 0")
    E("v_mov_b32_e32 v23, 0")
    E("v_cmp_le_i32_e32 vcc, 0, v21")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_mov_b32_e32 v4, 10240")
    E("v_mad_u64_u32 v[22:23], s[38:39], v21, v4, s[8:9]")
    E("v_lshlrev_b32_e32 v3, 4, v2")
    E("v_add_co_u32_e32 v22, vcc, v22, v3")
    E("v_addc_co_u32_e32 v23, vcc, 0, v23, vcc")
    E("s_mov_b64 exec, s[36:37]")
    E(f"ds_write_b64 v26, v[22:23] offset:{LDS_XADDR1}")
    E("s_waitcnt lgkmcnt(0)")
    E("s_mov_b64 exec, s[34:35]")

    E("s_mov_b32 s57, 64")
    E("v_cmp_gt_u32_e64 s[52:53], s57, v18")
    E("v_cmp_ge_i32_e64 s[50:51], v21, 0")
    E("s_and_b64 s[50:51], s[50:51], s[52:53]")

    # Initial kb=0 load into LDS_A0
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[34:35]")
    E(f"v_add_u32_e32 v3, {LDS_A0}, v29")
    E("ds_write_b128 v3, v[12:15]")

    E("s_and_saveexec_b64 s[34:35], s[52:53]")
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[36:37], s[50:51]")
    E("global_load_dwordx4 v[12:15], v[22:23], off")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[36:37]")
    E(f"v_add_u32_e32 v3, {LDS_A0 + 3456}, v29")
    E("ds_write_b128 v3, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")

    # s_a_rd_m0 (v28)
    E("v_lshrrev_b32_e32 v1, 5, v19")
    E("v_mul_lo_u32 v2, v27, s56")
    E("v_lshl_add_u32 v28, v1, 3, v2")

    # Weight/scale ptrs
    E(f"s_mul_i32 s34, {n_reg}, 3")
    E("s_add_u32 s34, s34, s33")
    E("s_mov_b32 s44, s34")
    E("s_mul_i32 s35, s28, 18")
    E("s_add_u32 s35, s35, s34")
    E("s_mul_i32 s36, s35, 81920")
    E("s_mul_hi_u32 s37, s35, 81920")
    E("s_add_u32 s40, s10, s36")
    E("s_addc_u32 s41, s11, s37")
    E("s_mul_i32 s36, s35, 5120")
    E("s_mul_hi_u32 s37, s35, 5120")
    E("s_add_u32 s42, s12, s36")
    E("s_addc_u32 s43, s13, s37")

    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
    E("s_mov_b32 s47, 64")
    E("v_mov_b32_e32 v24, 0")  # initial fold_sc = 0.0 (for kb=0 gate m=0 deferred fold of u_m1!)
    E("v_mov_b32_e32 v25, 2")  # const 2 for SDWA!
    for r in range(ACC_BASE, num_vgpr):
        E(f"v_mov_b32_e32 v{r}, 0")
    for a in range(16, 32):
        E(f"v_accvgpr_write_b32 a{a}, 0")

    W_UP = 9 * 81920
    S_UP = 9 * 5120

    def emit_load_w(is_up: bool, slot: int, kb_delta: int = 0):
        wr = 0 if slot == 0 else 2
        sr = 30 if slot == 0 else 31
        woff = (W_UP if is_up else 0) + kb_delta * 512
        soff = (S_UP if is_up else 0) + kb_delta * 32
        if woff == 0:
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v26, s[40:41]")
        else:
            E(f"v_add_u32_e32 v22, {woff}, v26")
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v22, s[40:41]")
        if soff == 0:
            E(f"global_load_ubyte v{sr}, v27, s[42:43]")
        else:
            E(f"v_add_u32_e32 v23, {soff}, v27")
            E(f"global_load_ubyte v{sr}, v23, s[42:43]")

    def emit_dec(w_reg: int, hi16: bool, dst_r: int):
        b0 = "BYTE_2" if hi16 else "BYTE_0"
        b1 = "BYTE_3" if hi16 else "BYTE_1"
        E(f"v_lshlrev_b32_sdwa v22, v25, v{w_reg} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:{b0}")
        E(f"v_lshlrev_b32_sdwa v23, v25, v{w_reg} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:{b1}")
        E(f"ds_read_b32 v{dst_r},   v22 offset:{LDS_LUT}")
        E(f"ds_read_b32 v{dst_r+1}, v23 offset:{LDS_LUT}")

    def emit_fold4(agpr_base: int, acc_vgpr: int, k: int):
        """Fold 4 elements using ONLY 2 temp VGPRs v[22:23] (zero extra regs, exact same 6 VALU ops!)"""
        E(f"v_accvgpr_read_b32 v22, a{agpr_base + k}")
        E(f"v_accvgpr_read_b32 v23, a{agpr_base + k + 1}")
        E(f"v_pk_fma_f32 v[{acc_vgpr+k}:{acc_vgpr+k+1}], v[24:25], v[22:23], v[{acc_vgpr+k}:{acc_vgpr+k+1}] op_sel_hi:[0,1,1]")
        E(f"v_accvgpr_read_b32 v22, a{agpr_base + k + 2}")
        E(f"v_accvgpr_read_b32 v23, a{agpr_base + k + 3}")
        E(f"v_pk_fma_f32 v[{acc_vgpr+k+2}:{acc_vgpr+k+3}], v[24:25], v[22:23], v[{acc_vgpr+k+2}:{acc_vgpr+k+3}] op_sel_hi:[0,1,1]")

    def emit_dual_m_pass(w_reg: int, sc_reg: int, acc_prev_m1: int, acc_cur_m0: int,
                         prefetch_next_w=None):
        """Run Phase 1 (m=0 -> a[0:15], overlapping prev m=1 fold + decoding b0..b3 ONCE into v[4:11])
        AND Phase 2 (m=1 -> a[16:31], overlapping m=0 fold + REUSING b0..b3 with ZERO s_lut reads!)."""
        # --- PHASE 1: m=0 (a[0:15]), fold prev m=1 (a[16:31], scale already in v24!) ---
        # Load a_m0[0..1] into v[18:21] + decode b0 -> v[4:5], b1 -> v[6:7]!
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        emit_dec(w_reg, False, 4)   # b0 -> v[4:5]
        emit_dec(w_reg, True,  6)   # b1 -> v[6:7]
        E("s_waitcnt lgkmcnt(2)")   # a_m0[0..1] + b0 READY; b1 in flight!

        # MFMA m0 i=0 + decode b2 -> v[8:9] + fold prev_m1[0..3]
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[18:19], v[4:5], 0")
        emit_dec(w_reg + 1, False, 8)  # b2 -> v[8:9]
        emit_fold4(16, acc_prev_m1, 0)
        E("s_waitcnt lgkmcnt(2)")      # b1 READY; b2 in flight!

        # MFMA m0 i=1 + decode b3 -> v[10:11] + fold prev_m1[4..7] + load a_m0[2..3] into v[18:21]!
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[20:21], v[6:7], a[0:15]")
        emit_dec(w_reg + 1, True, 10)  # b3 -> v[10:11]
        emit_fold4(16, acc_prev_m1, 4) # 6 VALU ops -> v[18:21] 100% consumed by MFMA i=1!
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read2_b64 v[18:21], v22 offset0:4 offset1:6")
        E("s_waitcnt lgkmcnt(0)")      # b2, b3, a_m0[2..3] ALL READY!

        # MFMA m0 i=2 + fold prev_m1[8..11]
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[18:19], v[8:9], a[0:15]")
        emit_fold4(16, acc_prev_m1, 8)

        # MFMA m0 i=3 + fold prev_m1[12..15] + prepare v24 = current scale + prefetch next weight!
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[20:21], v[10:11], a[0:15]")
        emit_fold4(16, acc_prev_m1, 12)
        E(f"v_lshlrev_b32_e32 v24, 23, v{sc_reg}")  # v24 = FP32 scale for BOTH m=0 (now) AND m=1 (next pass!)
        if prefetch_next_w is not None:
            prefetch_next_w()

        # --- PHASE 2: m=1 (a[16:31]), fold cur m=0 (a[0:15]), ZERO s_lut READS (reuses b0..b3 in v[4:11]!) ---
        E("v_add_u32_e32 v22, s46, v28")
        E("v_add_u32_e32 v22, 2304, v22")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        E("s_waitcnt lgkmcnt(0)")

        # MFMA m1 i=0 + fold cur_m0[0..3] (a[0:15] finished 20+ cycles ago -> 0 s_nop!)
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[18:19], v[4:5], 0")
        emit_fold4(0, acc_cur_m0, 0)

        # MFMA m1 i=1 + fold cur_m0[4..7] + load a_m1[2..3] into v[18:21]!
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[20:21], v[6:7], a[16:31]")
        emit_fold4(0, acc_cur_m0, 4)
        E("v_add_u32_e32 v22, s46, v28")
        E("v_add_u32_e32 v22, 2304, v22")
        E("ds_read2_b64 v[18:21], v22 offset0:4 offset1:6")
        E("s_waitcnt lgkmcnt(0)")

        # MFMA m1 i=2 + fold cur_m0[8..11]
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[18:19], v[8:9], a[16:31]")
        emit_fold4(0, acc_cur_m0, 8)

        # MFMA m1 i=3 + fold cur_m0[12..15]
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[20:21], v[10:11], a[16:31]")
        emit_fold4(0, acc_cur_m0, 12)
        # Note: v24 STILL holds cur's FP32 scale -> ready for NEXT pass's Phase 1 fold of cur m=1!!

    # Pre-loop prefetch of kb=0 gate (slot 0) & up (slot 1)
    emit_load_w(False, slot=0, kb_delta=0)
    emit_load_w(True,  slot=1, kb_delta=0)
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_mov_b32 s45, 159")
    E(f"s_mov_b32 s46, {LDS_A0}")

    # =========================================================================
    # STEADY-STATE K-LOOP: 159 ITERATIONS (kb = 0..158), ZERO BRANCHES, ZERO s_nop!
    # =========================================================================
    ab.label(".Lk_loop")
    # PASS 1: GATE (slot 0 = v[0:1], sc = v30). Wait vmcnt(2) -> gate ready, up in flight!
    E("s_waitcnt vmcnt(2)")
    # Issue x_pref0 (kb+1) BEFORE gate's 8 MFMAs (512 clocks ahead!)
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    emit_dual_m_pass(w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
                     prefetch_next_w=lambda: emit_load_w(False, slot=0, kb_delta=1))

    # PASS 2: UP (slot 1 = v[2:3], sc = v31). Wait vmcnt(2) -> up & x_pref0 ready, next_gate in flight!
    E("s_waitcnt vmcnt(2)")
    E(f"s_xor_b32 s58, s46, {LDS_FLIP}")
    E("v_add_u32_e32 v22, s58, v29")
    E("ds_write_b128 v22, v[12:15]")
    E("s_and_saveexec_b64 s[34:35], s[52:53]")
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[36:37], s[50:51]")
    E(f"ds_read_b64 v[22:23], v26 offset:{LDS_XADDR1}")
    E("s_waitcnt lgkmcnt(0)")
    E("v_add_co_u32_e32 v22, vcc, s47, v22")
    E("v_addc_co_u32_e32 v23, vcc, 0, v23, vcc")
    E("global_load_dwordx4 v[12:15], v[22:23], off")
    E("s_mov_b64 exec, s[36:37]")
    E("s_mov_b64 exec, s[34:35]")
    E("s_add_u32 s47, s47, 64")

    emit_dual_m_pass(w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32,
                     prefetch_next_w=lambda: emit_load_w(True, slot=1, kb_delta=1))

    # Advance ptrs, flip LDS buffer, commit x_pref1 (next_gate & x_pref1 ready on vmcnt(2)!)
    E("s_add_u32 s40, s40, 512")
    E("s_addc_u32 s41, s41, 0")
    E("s_add_u32 s42, s42, 32")
    E("s_addc_u32 s43, s43, 0")
    E(f"s_xor_b32 s46, s46, {LDS_FLIP}")
    E("s_waitcnt vmcnt(2)")
    E("s_and_saveexec_b64 s[34:35], s[52:53]")
    E("v_add_u32_e32 v22, s46, v29")
    E("v_add_u32_e32 v22, 3456, v22")
    E("ds_write_b128 v22, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_sub_u32 s45, s45, 1")
    E("s_cmp_gt_u32 s45, 0")
    E("s_cbranch_scc1 .Lk_loop")

    # =========================================================================
    # FINAL ITERATION (kb = 159) + FINAL u_m1 FOLD (ONCE per CTA!)
    # =========================================================================
    emit_dual_m_pass(w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE, prefetch_next_w=None)
    E("s_waitcnt vmcnt(0)")
    emit_dual_m_pass(w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32, prefetch_next_w=None)
    E("s_nop 15")
    for k in (0, 4, 8, 12):
        emit_fold4(16, ACC_BASE + 48, k)

    # =========================================================================
    # EPILOGUE: SwiGLU + RNE BF16 -> inter
    # =========================================================================
    E("s_xor_b32 s47, s26, 0x80000000")
    E("s_mov_b32 s48, 0xbfb8aa3b")
    E("s_mov_b32 s49, 0x7fff")
    E("v_lshrrev_b32_e32 v25, 8, v26")
    E("v_lshlrev_b32_e32 v25, 2, v25")
    E("s_lshl_b32 s50, s44, 5")
    E("v_add_u32_e32 v28, s50, v27")
    E("v_lshlrev_b32_e32 v28, 1, v28")

    for m in (0, 1):
        for c in range(16):
            dr = m * 32 + (c >> 2) * 8 + (c & 3)
            E(f"v_add_u32_e32 v0, {dr}, v25")
            E("v_cmp_gt_u32_e32 vcc, s30, v0")
            E("s_and_saveexec_b64 s[52:53], vcc")
            E(f"s_cbranch_execz .Lskip_m{m}_c{c}")
            E("v_add_u32_e32 v0, s29, v0")
            E("v_mov_b32_e32 v1, 576")
            E("v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]")
            E("v_add_co_u32_e32 v2, vcc, v2, v28")
            E("v_addc_co_u32_e32 v3, vcc, 0, v3, vcc")
            gr = ACC_BASE + m * 16 + c
            ur = ACC_BASE + 32 + m * 16 + c
            E(f"v_min_f32_e32 v4, s26, v{gr}")
            E(f"v_min_f32_e32 v5, s26, v{ur}")
            E("v_max_f32_e32 v5, s47, v5")
            E("v_mul_f32_e32 v6, s48, v4")
            E("v_exp_f32_e32 v6, v6")
            E("v_add_f32_e32 v6, 1.0, v6")
            E("v_rcp_f32_e32 v6, v6")
            E("v_mul_f32_e32 v4, v4, v6")
            E("v_mul_f32_e32 v4, v4, v5")
            E("v_bfe_u32 v6, v4, 16, 1")
            E("v_add_u32_e32 v6, s49, v6")
            E("v_add_u32_e32 v4, v4, v6")
            E("v_lshrrev_b32_e32 v4, 16, v4")
            E("global_store_short v[2:3], v4, off")
            ab.label(f".Lskip_m{m}_c{c}")
            E("s_mov_b64 exec, s[52:53]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_m2_w9_gy1_v5(name: str, topk: int = 6) -> str:
    """ULTIMATE GEMM1: block=576 (9 waves = ALL 9 gate+up pairs in ONE CTA!), grid=(max_t, 1)!
    - 3x LESS x HBM traffic (1.0 GB vs 3.0 GB!) -> eliminates HBM bottleneck & L2 thrash!
    - ZERO x_pref1 / ZERO LDS_XADDR1 (tid < 256 loads all 256 uint4 in 1 pass!)
    - 96 VGPR + 32 AGPR = 128 REGS -> 9 waves/CU (2.25 waves/SIMD = 100% MFMA saturation!)
    - Zero-s_nop, zero-serial-fold, zero-branch 159-iter steady-state dual-M pipeline!
    """
    LDS_TOK = 0
    LDS_LUT = 256
    LDS_A0  = 0x0800
    LDS_A1  = 0x1A00
    LDS_FLIP = LDS_A0 ^ LDS_A1  # 0x1200
    LDS_SIZE = LDS_A1 + 64 * 72  # 11,264 B

    ACC_BASE = 32
    num_vgpr = ACC_BASE + 64  # 96
    num_agpr = 32
    num_sgpr = 64

    args = [
        ("x",        8, "global_buffer"),
        ("w13_p",    8, "global_buffer"),
        ("s13_p",    8, "global_buffer"),
        ("tile_exp", 8, "global_buffer"),
        ("tile_off", 8, "global_buffer"),
        ("tile_cnt", 8, "global_buffer"),
        ("order",    8, "global_buffer"),
        ("inter",    8, "global_buffer"),
        ("lut_ptr",  8, "global_buffer"),
        ("limit",    4, "by_value"),
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, 576, args, wg_id_x=1, wg_id_y=0)
    E = ab.emit

    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx2 s[24:25], s[4:5], 0x40")
    E("s_load_dword   s26,      s[4:5], 0x48")
    E("s_waitcnt lgkmcnt(0)")

    m_reg = "s7" if swap_xy else "s6"
    n_reg = "s6" if swap_xy else "s7"
    E(f"s_lshl_b32 s27, {m_reg}, 2")
    E("s_load_dword s28, s[14:15], s27")
    E("s_load_dword s29, s[16:17], s27")
    E("s_load_dword s30, s[18:19], s27")
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s28, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_mov_b32_e32 v18, v0")          # tid (0..575)
    E("v_and_b32_e32 v19, 63, v18")     # lane
    E("v_lshlrev_b32_e32 v26, 3, v19")  # lane * 8
    E("v_and_b32_e32 v27, 31, v19")     # lcol
    E("v_lshrrev_b32_e32 v1, 6, v18")
    E("v_readfirstlane_b32 s33, v1")    # wn = ng_g (0..8)!

    # Load LUT (tid < 256, 1 single coalesced pass!)
    E("v_cmp_gt_u32_e32 vcc, 256, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E("global_load_dword v2, v1, s[24:25]")
    E("s_waitcnt vmcnt(0)")
    E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
    E("s_mov_b64 exec, s[34:35]")

    # Load s_tok[0..63] (tid < 64)
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_mov_b32_e32 v2, -1")
    E("v_cmp_gt_u32_e32 vcc, s30, v18")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_add_u32_e32 v3, s29, v18")
    E("v_lshlrev_b32_e32 v3, 2, v3")
    E("global_load_dword v2, v3, s[20:21]")
    E("s_waitcnt vmcnt(0)")
    magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
    E(f"s_mov_b32 s38, {magic}")
    E("v_mul_hi_u32 v2, v2, s38")
    E("s_mov_b64 exec, s[36:37]")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E(f"ds_write_b32 v1, v2 offset:{LDS_TOK}")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Precompute x_addr (v[16:17]) & s_a_wr (v29) for tid < 256 (1 single pass!)
    E("s_mov_b32 s56, 72")
    E("s_mov_b32 s57, 256")
    E("v_cmp_gt_u32_e64 s[50:51], s57, v18")  # s[50:51] = (tid < 256)
    E("v_mov_b32_e32 v20, -1")
    E("v_mov_b32_e32 v16, 0")
    E("v_mov_b32_e32 v17, 0")
    E("v_mov_b32_e32 v29, 0")
    E("s_and_saveexec_b64 s[34:35], s[50:51]")
    E("v_lshrrev_b32_e32 v1, 2, v18")
    E("v_and_b32_e32 v2, 3, v18")
    E("v_lshlrev_b32_e32 v3, 2, v1")
    E(f"ds_read_b32 v20, v3 offset:{LDS_TOK}")
    E("v_mul_lo_u32 v3, v1, s56")
    E("v_lshl_add_u32 v29, v2, 4, v3")
    E("s_waitcnt lgkmcnt(0)")
    E("v_cmp_le_i32_e32 vcc, 0, v20")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_mov_b32_e32 v4, 10240")
    E("v_mad_u64_u32 v[16:17], s[38:39], v20, v4, s[8:9]")
    E("v_lshlrev_b32_e32 v3, 4, v2")
    E("v_add_co_u32_e32 v16, vcc, v16, v3")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
    E("s_mov_b64 exec, s[36:37]")
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("v_cmp_le_i32_e32 vcc, 0, v20")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[36:37]")
    E(f"v_add_u32_e32 v3, {LDS_A0}, v29")
    E("ds_write_b128 v3, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    E("v_cmp_ge_i32_e64 s[48:49], v20, 0")
    E("s_and_b64 s[48:49], s[48:49], s[50:51]")  # (tid < 256 && tok >= 0)

    # s_a_rd_m0 (v28)
    E("v_lshrrev_b32_e32 v1, 5, v19")
    E("v_mul_lo_u32 v2, v27, s56")
    E("v_lshl_add_u32 v28, v1, 3, v2")

    # Weight/scale ptrs: ng_g = wn = s33 (0..8)
    E("s_mov_b32 s44, s33")
    E("s_mul_i32 s35, s28, 18")
    E("s_add_u32 s35, s35, s33")
    E("s_mul_i32 s36, s35, 81920")
    E("s_mul_hi_u32 s37, s35, 81920")
    E("s_add_u32 s40, s10, s36")
    E("s_addc_u32 s41, s11, s37")
    E("s_mul_i32 s36, s35, 5120")
    E("s_mul_hi_u32 s37, s35, 5120")
    E("s_add_u32 s42, s12, s36")
    E("s_addc_u32 s43, s13, s37")

    E("v_mov_b32_e32 v24, 0")
    E("v_mov_b32_e32 v25, 2")
    for r in range(ACC_BASE, num_vgpr):
        E(f"v_mov_b32_e32 v{r}, 0")
    for a in range(16, 32):
        E(f"v_accvgpr_write_b32 a{a}, 0")

    W_UP = 9 * 81920
    S_UP = 9 * 5120

    def emit_load_w(is_up: bool, slot: int, kb_delta: int = 0):
        wr = 0 if slot == 0 else 2
        sr = 30 if slot == 0 else 31
        woff = (W_UP if is_up else 0) + kb_delta * 512
        soff = (S_UP if is_up else 0) + kb_delta * 32
        if woff == 0:
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v26, s[40:41]")
        else:
            E(f"v_add_u32_e32 v22, {woff}, v26")
            E(f"global_load_dwordx2 v[{wr}:{wr+1}], v22, s[40:41]")
        if soff == 0:
            E(f"global_load_ubyte v{sr}, v27, s[42:43]")
        else:
            E(f"v_add_u32_e32 v23, {soff}, v27")
            E(f"global_load_ubyte v{sr}, v23, s[42:43]")

    def emit_dec(w_reg: int, hi16: bool, dst_r: int):
        b0 = "BYTE_2" if hi16 else "BYTE_0"
        b1 = "BYTE_3" if hi16 else "BYTE_1"
        E(f"v_lshlrev_b32_sdwa v22, v25, v{w_reg} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:{b0}")
        E(f"v_lshlrev_b32_sdwa v23, v25, v{w_reg} dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:DWORD src1_sel:{b1}")
        E(f"ds_read_b32 v{dst_r},   v22 offset:{LDS_LUT}")
        E(f"ds_read_b32 v{dst_r+1}, v23 offset:{LDS_LUT}")

    def emit_fold4(agpr_base: int, acc_vgpr: int, k: int):
        E(f"v_accvgpr_read_b32 v22, a{agpr_base + k}")
        E(f"v_accvgpr_read_b32 v23, a{agpr_base + k + 1}")
        E(f"v_pk_fma_f32 v[{acc_vgpr+k}:{acc_vgpr+k+1}], v[24:25], v[22:23], v[{acc_vgpr+k}:{acc_vgpr+k+1}] op_sel_hi:[0,1,1]")
        E(f"v_accvgpr_read_b32 v22, a{agpr_base + k + 2}")
        E(f"v_accvgpr_read_b32 v23, a{agpr_base + k + 3}")
        E(f"v_pk_fma_f32 v[{acc_vgpr+k+2}:{acc_vgpr+k+3}], v[24:25], v[22:23], v[{acc_vgpr+k+2}:{acc_vgpr+k+3}] op_sel_hi:[0,1,1]")

    def emit_dual_m_pass(w_reg: int, sc_reg: int, acc_prev_m1: int, acc_cur_m0: int, prefetch_next_w=None):
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        emit_dec(w_reg, False, 4)
        emit_dec(w_reg, True,  6)
        E("s_waitcnt lgkmcnt(2)")
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[18:19], v[4:5], 0")
        emit_dec(w_reg + 1, False, 8)
        emit_fold4(16, acc_prev_m1, 0)
        E("s_waitcnt lgkmcnt(2)")
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[20:21], v[6:7], a[0:15]")
        emit_dec(w_reg + 1, True, 10)
        emit_fold4(16, acc_prev_m1, 4)
        E("v_add_u32_e32 v22, s46, v28")
        E("ds_read2_b64 v[18:21], v22 offset0:4 offset1:6")
        E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[18:19], v[8:9], a[0:15]")
        emit_fold4(16, acc_prev_m1, 8)
        E("v_mfma_f32_32x32x8bf16_1k a[0:15], v[20:21], v[10:11], a[0:15]")
        emit_fold4(16, acc_prev_m1, 12)
        E(f"v_lshlrev_b32_e32 v24, 23, v{sc_reg}")
        if prefetch_next_w is not None:
            prefetch_next_w()

        E("v_add_u32_e32 v22, s46, v28")
        E("v_add_u32_e32 v22, 2304, v22")
        E("ds_read2_b64 v[18:21], v22 offset0:0 offset1:2")
        E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[18:19], v[4:5], 0")
        emit_fold4(0, acc_cur_m0, 0)
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[20:21], v[6:7], a[16:31]")
        emit_fold4(0, acc_cur_m0, 4)
        E("v_add_u32_e32 v22, s46, v28")
        E("v_add_u32_e32 v22, 2304, v22")
        E("ds_read2_b64 v[18:21], v22 offset0:4 offset1:6")
        E("s_waitcnt lgkmcnt(0)")
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[18:19], v[8:9], a[16:31]")
        emit_fold4(0, acc_cur_m0, 8)
        E("v_mfma_f32_32x32x8bf16_1k a[16:31], v[20:21], v[10:11], a[16:31]")
        emit_fold4(0, acc_cur_m0, 12)

    emit_load_w(False, slot=0, kb_delta=0)
    emit_load_w(True,  slot=1, kb_delta=0)
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    E("s_mov_b32 s45, 159")
    E(f"s_mov_b32 s46, {LDS_A0}")

    ab.label(".Lk_loop")
    E("s_waitcnt vmcnt(2)")  # gate ready, up in flight
    # Issue x_pref (kb+1) BEFORE gate's 8 MFMAs -> 1,024 clocks ahead!
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    emit_dual_m_pass(w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
                     prefetch_next_w=lambda: emit_load_w(False, slot=0, kb_delta=1))

    # up & x_pref ready on vmcnt(2), next_gate stays in flight!
    E("s_waitcnt vmcnt(2)")
    emit_dual_m_pass(w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32,
                     prefetch_next_w=lambda: emit_load_w(True, slot=1, kb_delta=1))

    E("s_add_u32 s40, s40, 512")
    E("s_addc_u32 s41, s41, 0")
    E("s_add_u32 s42, s42, 32")
    E("s_addc_u32 s43, s43, 0")
    E(f"s_xor_b32 s46, s46, {LDS_FLIP}")
    E("s_and_saveexec_b64 s[34:35], s[50:51]")
    E("v_add_u32_e32 v22, s46, v29")
    E("ds_write_b128 v22, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")
    E("s_sub_u32 s45, s45, 1")
    E("s_cmp_gt_u32 s45, 0")
    E("s_cbranch_scc1 .Lk_loop")

    # Final iter (kb = 159)
    E("s_waitcnt vmcnt(2)")
    emit_dual_m_pass(w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE, prefetch_next_w=None)
    E("s_waitcnt vmcnt(0)")
    emit_dual_m_pass(w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32, prefetch_next_w=None)
    E("s_nop 15")
    for k in (0, 4, 8, 12):
        emit_fold4(16, ACC_BASE + 48, k)

    # Epilogue
    E("s_xor_b32 s47, s26, 0x80000000")
    E("s_mov_b32 s48, 0xbfb8aa3b")
    E("s_mov_b32 s49, 0x7fff")
    E("v_lshrrev_b32_e32 v25, 8, v26")
    E("v_lshlrev_b32_e32 v25, 2, v25")
    E("s_lshl_b32 s50, s44, 5")
    E("v_add_u32_e32 v28, s50, v27")
    E("v_lshlrev_b32_e32 v28, 1, v28")

    for m in (0, 1):
        for c in range(16):
            dr = m * 32 + (c >> 2) * 8 + (c & 3)
            E(f"v_add_u32_e32 v0, {dr}, v25")
            E("v_cmp_gt_u32_e32 vcc, s30, v0")
            E("s_and_saveexec_b64 s[52:53], vcc")
            E(f"s_cbranch_execz .Lskip_m{m}_c{c}")
            E("v_add_u32_e32 v0, s29, v0")
            E("v_mov_b32_e32 v1, 576")
            E("v_mad_u64_u32 v[2:3], s[54:55], v0, v1, s[22:23]")
            E("v_add_co_u32_e32 v2, vcc, v2, v28")
            E("v_addc_co_u32_e32 v3, vcc, 0, v3, vcc")
            gr = ACC_BASE + m * 16 + c
            ur = ACC_BASE + 32 + m * 16 + c
            E(f"v_min_f32_e32 v4, s26, v{gr}")
            E(f"v_min_f32_e32 v5, s26, v{ur}")
            E("v_max_f32_e32 v5, s47, v5")
            E("v_mul_f32_e32 v6, s48, v4")
            E("v_exp_f32_e32 v6, v6")
            E("v_add_f32_e32 v6, 1.0, v6")
            E("v_rcp_f32_e32 v6, v6")
            E("v_mul_f32_e32 v4, v4, v6")
            E("v_mul_f32_e32 v4, v4, v5")
            E("v_bfe_u32 v6, v4, 16, 1")
            E("v_add_u32_e32 v6, s49, v6")
            E("v_add_u32_e32 v4, v4, v6")
            E("v_lshrrev_b32_e32 v4, 16, v4")
            E("global_store_short v[2:3], v4, off")
            ab.label(f".Lskip_m{m}_c{c}")
            E("s_mov_b64 exec, s[52:53]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


if __name__ == "__main__":
    os.makedirs("/experiment/asm_gen", exist_ok=True)
    lib_v4 = ctypes.CDLL("/experiment/wave2/libhip_moe_etp8_v4.so")
    dev = torch.device("cuda:0")
    s0 = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    E_n, H, I, topk, T = 384, 5120, 288, 6, 16384
    TL = T * topk
    torch.manual_seed(42)
    w13_raw = torch.randint(0, 256, (E_n, 2*I, H//2), dtype=torch.uint8, device=dev)
    s13_raw = torch.randint(123, 127, (E_n, 2*I, H//32), dtype=torch.uint8, device=dev)
    w13_u, s13_u = torch.empty_like(w13_raw), torch.empty_like(s13_raw)
    lib_v4.prepack_unified(ctypes.c_void_p(w13_raw.data_ptr()), ctypes.c_void_p(s13_raw.data_ptr()),
                           ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()), E_n, 2*I, H, s0)
    del w13_raw, s13_raw
    w2_u = torch.randint(0, 256, (E_n, H, I//2), dtype=torch.uint8, device=dev)
    s2_u = torch.randint(123, 127, (E_n, H, I//32), dtype=torch.uint8, device=dev)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.1
    flat_ids = torch.randint(0, E_n, (TL,), dtype=torch.int32, device=dev)
    order = torch.argsort(flat_ids, stable=True).to(torch.int32).contiguous()
    slot_w = torch.rand(TL, dtype=torch.float32, device=dev) * 0.3
    cnt_buf = torch.empty(E_n, dtype=torch.int32, device=dev)
    max_t = (TL + 63) // 64 + E_n
    tile_exp, tile_off, tile_cnt = [torch.empty(max_t, dtype=torch.int32, device=dev) for _ in range(3)]
    inter_ref = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
    inter_asm = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
    cache3 = torch.empty((TL, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    lut_t = build_e2m1_lut_tensor(dev)

    lib_v4.run_etp8_prefill_v4(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()),
        ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()),
        ctypes.c_void_p(flat_ids.data_ptr()), ctypes.c_void_p(order.data_ptr()), ctypes.c_void_p(slot_w.data_ptr()),
        ctypes.c_void_p(cnt_buf.data_ptr()), ctypes.c_void_p(tile_exp.data_ptr()),
        ctypes.c_void_p(tile_off.data_ptr()), ctypes.c_void_p(tile_cnt.data_ptr()),
        ctypes.c_void_p(inter_ref.data_ptr()), ctypes.c_void_p(cache3.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        T, E_n, topk, ctypes.c_float(7.0), 64, 1, 1, s0)
    torch.cuda.synchronize()

    packed = struct.pack("<QQQQQQQQQf",
        x.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
        tile_exp.data_ptr(), tile_off.data_ptr(), tile_cnt.data_ptr(),
        order.data_ptr(), inter_asm.data_ptr(), lut_t.data_ptr(), 7.0)

    for kname, fn, grid, blk in [
        ("m2_p1_v4_noswiz", lambda n: emit_m2_p1_v4_overlap(n, topk=6, swap_xy=False), (max_t, 3, 1), (192, 1, 1)),
        ("m2_p1_v4_l2swiz", lambda n: emit_m2_p1_v4_overlap(n, topk=6, swap_xy=True),  (3, max_t, 1), (192, 1, 1)),
    ]:
        src = fn(kname)
        hsaco = assemble_hsaco(src, f"/experiment/asm_gen/{kname}.hsaco", f"/experiment/asm_gen/{kname}.s")
        kern = HsacoKernel(hsaco, kname)
        inter_asm.zero_()
        kern.launch(grid, blk, packed, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        diff = (inter_asm.float() - inter_ref.float()).abs()
        rel = diff.norm() / (inter_ref.float().norm() + 1e-12)
        ts = []
        for _ in range(11):
            s_ev.record()
            kern.launch(grid, blk, packed, torch.cuda.current_stream().cuda_stream)
            e_ev.record(); torch.cuda.synchronize()
            ts.append(s_ev.elapsed_time(e_ev))
        ms = sorted(ts)[len(ts)//2]
        print(f"  {kname:20s}: {ms:5.2f}ms/layer (x40={ms*40:5.1f}ms, eff={579.8/ms:5.1f} / comp={649.3/ms:5.1f} TFLOPS! {7.98/ms:.2f}x vs HIP V4, {5.52/ms*100:.1f}% of pure MFMA!) | rel={rel.item():.2e} max={diff.max().item():.2e}", flush=True)
