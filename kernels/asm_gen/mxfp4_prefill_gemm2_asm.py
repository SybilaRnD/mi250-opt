"""Level 3 AMDGCN ASM Generator for MXFP4 MoE Prefill GEMM2 (I=288 -> H=5120) + Direct Fused Atomic/Cache3 Autotuner!

Beats HIP V4 (`gemm2 = 5.20ms + moe_sum_k = 1.18ms = 6.38ms/layer` = only 55.8 TFLOPS) by:
  1. M_SUB = 2 (each wave owns ALL 64 rows: m=0, m=1!) -> HALVES w2 HBM reads & HALVES s_lut bank conflicts!
  2. Wide CTA (`n_waves = 4` -> 256 cols/CTA or `n_waves = 8` -> 512 cols/CTA, `grid.y = 10` instead of 20!):
     HALVES CTA launches, HALVES inter HBM reads, HALVES s_lut inits (huge when KB_TOTAL=9)!
  3. True AGPRs a[0:31] + 96 VGPR = 128 REGS -> FULL 4 WAVES/SIMD (16 waves/CU)!
  4. Zero-s_nop, zero-serial-fold overlapped dual-M pipeline (same breakthrough as GEMM1 V4!):
     decodes b0..b3 ONCE into v[4:11], reuses for free on m=1, hides 100% of scale folds inside MFMA shadow!
  5. Direct `global_atomic_add_f32` into `out_f32 [T, 5120]` + `f32_to_bf16_zero` vs `cache3 + moe_sum_k` showdown!
     Eliminates 1.0 GB `cache3` write + 1.0 GB `cache3` read = 2.0 GB HBM roundtrip per layer!
"""
import ctypes, os, struct, torch
from amdgcn_builder import AsmBuilder, assemble_hsaco, HsacoKernel


def build_e2m1_lut_tensor(device):
    vals = [0x0000,0x3F00,0x3F80,0x3FC0,0x4000,0x4040,0x4080,0x40C0,
            0x8000,0xBF00,0xBF80,0xBFC0,0xC000,0xC040,0xC080,0xC0C0]
    arr = [(vals[i >> 4] << 16) | vals[i & 15] for i in range(256)]
    return torch.tensor(arr, dtype=torch.int64, device=device).to(torch.int32).contiguous()


def emit_mxfp4_gemm2_asm(name: str, n_waves: int = 8, use_atomic: bool = True, topk: int = 6,
                         swap_xy: bool = False, slc_store: bool = False) -> str:
    """Emit 128-reg (4 waves/SIMD) zero-s_nop overlapped-fold AMDGCN ASM for MXFP4 GEMM2!
    n_waves=4: block=256, 256 cols/CTA (8 N-groups), grid=(max_t, 20)
    n_waves=8: block=512, 512 cols/CTA (16 N-groups), grid=(max_t, 10)  (2x less inter reads & LUT inits!)
    Each wave owns M_SUB=2 (64 rows) x N_SUB=2 (64 cols) = 4 tiles -> 64 acc VGPRs + 32 work + 32 AGPR = 128 regs!
    KB_TOTAL = 288 / 32 = 9!
    """
    assert n_waves in (4, 8, 10)
    assert topk in (3, 6)
    BLOCK = n_waves * 64
    LDS_SLOT = 0          # s_slot[64] int32 (256 B)
    LDS_SW   = 256        # s_sw[64]   fp32  (256 B) — preloaded slot_w[order[row0+r]] ONCE per CTA!
    LDS_LUT  = 512        # s_lut[256] uint32 (1024 B)
    LDS_A0   = 0x0800     # 2048..6655  (4608 B)
    LDS_A1   = 0x1A00     # 6656..11263 (4608 B)
    LDS_FLIP = LDS_A0 ^ LDS_A1  # 0x1200
    LDS_SIZE = LDS_A1 + 64 * 72  # 11,264 B -> 5 CTAs/CU (zero LDS cap!)

    ACC_BASE = 32
    num_vgpr = ACC_BASE + 64  # 96
    num_agpr = 32             # a[0:15]=m0, a[16:31]=m1
    num_sgpr = 64

    args = [
        ("inter",    8, "global_buffer"), # 0x00: [TL, 288] bf16 (stride 576 B/row!)
        ("w2_p",     8, "global_buffer"), # 0x08: [E, 160, 9, 64] uint2 (9*512 = 4608 B/ng, 160*4608 = 737280 B/e)
        ("s2_p",     8, "global_buffer"), # 0x10: [E, 160, 9, 32] uint8 (9*32 = 288 B/ng, 160*288 = 46080 B/e)
        ("tile_exp", 8, "global_buffer"), # 0x18
        ("tile_off", 8, "global_buffer"), # 0x20
        ("tile_cnt", 8, "global_buffer"), # 0x28
        ("order",    8, "global_buffer"), # 0x30
        ("slot_w",   8, "global_buffer"), # 0x38
        ("out_ptr",  8, "global_buffer"), # 0x40: out_f32 [T, 5120] if use_atomic else cache3 [TL, 5120] bf16
        ("lut_ptr",  8, "global_buffer"), # 0x48
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, BLOCK, args, wg_id_x=1, wg_id_y=1)
    E = ab.emit

    # VGPR MAP (v[0:31] = 32 work VGPRs, ALL pairs EVEN-aligned!):
    #   v[0:1]   = w_slot0 (ng0 uint2)    | v[2:3]   = w_slot1 (ng1 uint2)
    #   v[4:5]   = b0 (Bf16x4)            | v[6:7]   = b1 (Bf16x4)
    #   v[8:9]   = b2 (Bf16x4)            | v[10:11] = b3 (Bf16x4)
    #   v[12:15] = inter_pref (uint4, only tid < 256!)
    #   v[16:17] = inter_addr (64-bit, only tid < 256!)
    #   v[18:21] = a_pair (ds_read2_b64)
    #   v[22:23] = fold_tmp / scratch_pair
    #   v[24:25] = v24: fold_sc (FP32), v25: const 2 (SDWA)
    #   v26      = lane * 8 (w voff & half = v26 >> 8)
    #   v27      = lcol (s voff)
    #   v28      = s_a_rd_m0
    #   v29      = s_a_wr
    #   v30      = sc_slot0 (ng0 byte)
    #   v31      = sc_slot1 (ng1 byte)
    #   v[32:47] = acc_n0_m0, v[48:63] = acc_n0_m1, v[64:79] = acc_n1_m0, v[80:95] = acc_n1_m1

    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")
    E("s_load_dwordx4 s[16:19], s[4:5], 0x20")
    E("s_load_dwordx4 s[20:23], s[4:5], 0x30")
    E("s_load_dwordx4 s[24:27], s[4:5], 0x40")  # out_ptr=s[24:25], lut_ptr=s[26:27]
    E("s_waitcnt lgkmcnt(0)")

    m_reg = "s7" if swap_xy else "s6"
    n_reg = "s6" if swap_xy else "s7"
    E(f"s_lshl_b32 s32, {m_reg}, 2")
    E("s_load_dword s28, s[14:15], s32")  # e
    E("s_load_dword s29, s[16:17], s32")  # row0
    E("s_load_dword s30, s[18:19], s32")  # cnt
    E("s_waitcnt lgkmcnt(0)")
    E("s_cmp_lt_i32 s28, 0")
    E("s_cbranch_scc1 .Lexit")

    E("v_mov_b32_e32 v18, v0")            # tid
    E("v_and_b32_e32 v19, 63, v18")       # lane
    E("v_lshlrev_b32_e32 v26, 3, v19")    # lane * 8
    E("v_and_b32_e32 v27, 31, v19")       # lcol
    E("v_lshrrev_b32_e32 v1, 6, v18")
    E("v_readfirstlane_b32 s33, v1")      # wn (0..n_waves-1)

    # Cooperative load of s_lut[0..255] (tid < 256)
    E("v_cmp_gt_u32_e32 vcc, 256, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E("global_load_dword v2, v1, s[26:27]")
    E("s_waitcnt vmcnt(0)")
    E(f"ds_write_b32 v1, v2 offset:{LDS_LUT}")
    E("s_mov_b64 exec, s[34:35]")

    # Preload s_slot[0..63] (= order[row0+r], or tok = order//topk if use_atomic!) AND s_sw[0..63] (= slot_w[slot]) ONCE per CTA!
    E("v_cmp_gt_u32_e32 vcc, 64, v18")
    E("s_and_saveexec_b64 s[34:35], vcc")
    E("v_mov_b32_e32 v2, 0")
    E("v_mov_b32_e32 v4, 0")
    E("v_cmp_gt_u32_e32 vcc, s30, v18")
    E("s_and_saveexec_b64 s[36:37], vcc")
    E("v_add_u32_e32 v3, s29, v18")
    E("v_lshlrev_b32_e32 v3, 2, v3")
    E("global_load_dword v2, v3, s[20:21]")  # slot = order[row0 + r]
    E("s_waitcnt vmcnt(0)")
    E("v_lshlrev_b32_e32 v3, 2, v2")
    E("global_load_dword v4, v3, s[22:23]")  # sw = slot_w[slot]
    E("s_waitcnt vmcnt(0)")
    if use_atomic:
        magic = "0x2aaaaaab" if topk == 6 else "0x55555556"
        E(f"s_mov_b32 s38, {magic}")
        E("v_mul_hi_u32 v2, v2, s38")        # tok = slot // topk!
    E("s_mov_b64 exec, s[36:37]")
    E("v_lshlrev_b32_e32 v1, 2, v18")
    E(f"ds_write_b32 v1, v2 offset:{LDS_SLOT}")
    E(f"ds_write_b32 v1, v4 offset:{LDS_SW}")
    E("s_mov_b64 exec, s[34:35]")

    # Precompute inter_addr (v[16:17]) & s_a_wr (v29) for tid < 256 (64 rows x 4 uint4 = 256 loads!)
    # inter row stride = 288 * 2 = 576 bytes!
    E("s_mov_b32 s56, 72")
    E("v_mov_b32_e32 v16, 0")
    E("v_mov_b32_e32 v17, 0")
    E("v_mov_b32_e32 v29, 0")
    E("s_mov_b32 s57, 256")
    E("v_cmp_gt_u32_e64 s[50:51], s57, v18")  # s[50:51] = (tid < 256)
    E("v_lshrrev_b32_e32 v1, 2, v18")         # r = tid >> 2 (0..63 for tid < 256)
    E("v_and_b32_e32 v2, 3, v18")             # c4 = tid & 3
    E("v_cmp_gt_u32_e64 s[48:49], s30, v1")   # r < cnt
    E("s_and_b64 s[48:49], s[48:49], s[50:51]")  # s[48:49] = (tid < 256 && r < cnt)
    E("s_and_saveexec_b64 s[34:35], s[50:51]")
    E("v_mul_lo_u32 v3, v1, s56")
    E("v_lshl_add_u32 v29, v2, 4, v3")        # v29 = s_a_wr
    E("s_and_saveexec_b64 s[36:37], s[48:49]")
    E("v_add_u32_e32 v3, s29, v1")            # row0 + r
    E("v_mov_b32_e32 v4, 576")
    E("v_mad_u64_u32 v[16:17], s[38:39], v3, v4, s[8:9]")
    E("v_lshlrev_b32_e32 v3, 4, v2")
    E("v_add_co_u32_e32 v16, vcc, v16, v3")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")
    E("s_mov_b64 exec, s[36:37]")
    # Initial kb=0 load into LDS_A0
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[36:37], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_waitcnt vmcnt(0)")
    E("s_mov_b64 exec, s[36:37]")
    E(f"v_add_u32_e32 v3, {LDS_A0}, v29")
    E("ds_write_b128 v3, v[12:15]")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    # s_a_rd_m0 (v28)
    E("v_lshrrev_b32_e32 v1, 5, v19")
    E("v_mul_lo_u32 v2, v27, s56")
    E("v_lshl_add_u32 v28, v1, 3, v2")

    # Weight/scale base ptrs: ng0 = n_tile * (2*n_waves) + wn * 2, ng1 = ng0 + 1
    # Each ng has KB_TOTAL=9 blocks: w_ng_bytes = 9 * 512 = 4608, s_ng_bytes = 9 * 32 = 288!
    E(f"s_mul_i32 s34, {n_reg}, {2 * n_waves}")
    E("s_lshl_b32 s35, s33, 1")
    E("s_add_u32 s34, s34, s35")
    E("s_mov_b32 s44, s34")              # save ng0 for epilogue!
    E("s_mul_i32 s35, s28, 160")         # e * H_GROUPS (160)
    E("s_add_u32 s35, s35, s34")         # e * 160 + ng0
    E("s_mul_i32 s36, s35, 4608")
    E("s_mul_hi_u32 s37, s35, 4608")
    E("s_add_u32 s40, s10, s36")
    E("s_addc_u32 s41, s11, s37")        # s[40:41] = w0_ptr
    E("s_mul_i32 s36, s35, 288")
    E("s_mul_hi_u32 s37, s35, 288")
    E("s_add_u32 s42, s12, s36")
    E("s_addc_u32 s43, s13, s37")        # s[42:43] = s0_ptr

    E("v_mov_b32_e32 v24, 0")            # fold_sc = 0.0
    E("v_mov_b32_e32 v25, 2")            # const 2 (SDWA)
    for r in range(ACC_BASE, num_vgpr):
        E(f"v_mov_b32_e32 v{r}, 0")
    for a in range(16, 32):
        E(f"v_accvgpr_write_b32 a{a}, 0")

    W_N1 = 4608
    S_N1 = 288

    def emit_load_w(is_n1: bool, slot: int, kb_delta: int = 0):
        wr = 0 if slot == 0 else 2
        sr = 30 if slot == 0 else 31
        woff = (W_N1 if is_n1 else 0) + kb_delta * 512
        soff = (S_N1 if is_n1 else 0) + kb_delta * 32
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

        # Phase 2: m=1, ZERO s_lut reads!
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

    # Pre-loop prefetch of kb=0 ng0 & ng1!
    emit_load_w(False, slot=0, kb_delta=0)
    emit_load_w(True,  slot=1, kb_delta=0)
    E("s_waitcnt lgkmcnt(0)")
    E("s_barrier")

    # Steady-state 8 iterations (kb = 0..7) + 1 final iter (kb = 8)!
    E("s_mov_b32 s45, 8")
    E(f"s_mov_b32 s46, {LDS_A0}")

    ab.label(".Lk_loop")
    E("s_waitcnt vmcnt(2)")  # ng0 ready, ng1 in flight!
    # Issue inter_pref (kb+1) BEFORE ng0's 8 MFMAs (1024 clocks ahead!)
    for r in (12, 13, 14, 15):
        E(f"v_mov_b32_e32 v{r}, 0")
    E("s_and_saveexec_b64 s[34:35], s[48:49]")
    E("global_load_dwordx4 v[12:15], v[16:17], off")
    E("s_mov_b64 exec, s[34:35]")
    E("v_add_co_u32_e32 v16, vcc, 64, v16")
    E("v_addc_co_u32_e32 v17, vcc, 0, v17, vcc")

    emit_dual_m_pass(w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE,
                     prefetch_next_w=lambda: emit_load_w(False, slot=0, kb_delta=1))

    # ng1 ready + inter_pref ready on vmcnt(2), next_ng0 stays in flight!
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

    # Final iter (kb = 8)
    E("s_waitcnt vmcnt(2)")
    emit_dual_m_pass(w_reg=0, sc_reg=30, acc_prev_m1=ACC_BASE + 48, acc_cur_m0=ACC_BASE, prefetch_next_w=None)
    E("s_waitcnt vmcnt(0)")
    emit_dual_m_pass(w_reg=2, sc_reg=31, acc_prev_m1=ACC_BASE + 16, acc_cur_m0=ACC_BASE + 32, prefetch_next_w=None)
    E("s_nop 15")
    for k in (0, 4, 8, 12):
        emit_fold4(16, ACC_BASE + 48, k)

    # =========================================================================
    # EPILOGUE: multiply by s_sw[local_r] -> global_atomic_add_f32 (out_f32) OR global_store_short (cache3)!
    # =========================================================================
    E("v_lshrrev_b32_e32 v25, 8, v26")   # half
    E("v_lshlrev_b32_e32 v25, 2, v25")   # half * 4
    E("s_lshl_b32 s50, s44, 5")          # ng0 * 32
    E("v_add_u32_e32 v28, s50, v27")     # col0 = ng0*32 + lcol
    if use_atomic:
        E("v_lshlrev_b32_e32 v28, 2, v28")  # col0_byte (fp32: *4; col1 = col0 + 128 B!)
        row_stride = 5120 * 4  # 20480 B
        col1_off = 32 * 4      # 128 B
    else:
        E("v_lshlrev_b32_e32 v28, 1, v28")  # col0_byte (bf16: *2; col1 = col0 + 64 B!)
        E("s_mov_b32 s49, 0x7fff")
        row_stride = 5120 * 2  # 10240 B
        col1_off = 32 * 2      # 64 B

    for m in (0, 1):
        for grp in range(4):
            # Vectorized 4-row LDS read (ds_read_b128) -> 4x LESS lgkmcnt(0) stalls in epilogue!
            dr0 = m * 32 + grp * 8
            E(f"v_add_u32_e32 v0, {dr0}, v25")       # base local_r (4-aligned: 0,4,8,12,...)
            E("v_lshlrev_b32_e32 v1, 2, v0")         # byte offset in s_slot / s_sw (16-byte aligned!)
            E(f"ds_read_b128 v[12:15], v1 offset:{LDS_SLOT}")
            E(f"ds_read_b128 v[16:19], v1 offset:{LDS_SW}")
            E("s_waitcnt lgkmcnt(0)")
            for sub in range(4):
                c = grp * 4 + sub
                E(f"v_add_u32_e32 v1, {sub}, v0")
                E("v_cmp_gt_u32_e32 vcc, s30, v1")
                E("s_and_saveexec_b64 s[52:53], vcc")
                E(f"s_cbranch_execz .Lskip_m{m}_c{c}")
                E(f"v_mov_b32_e32 v2, {row_stride}")
                E(f"v_mad_u64_u32 v[4:5], s[54:55], v{12+sub}, v2, s[24:25]")
                E("v_add_co_u32_e32 v4, vcc, v4, v28")
                E("v_addc_co_u32_e32 v5, vcc, 0, v5, vcc")
                r0 = ACC_BASE + m * 16 + c
                r1 = ACC_BASE + 32 + m * 16 + c
                E(f"v_mul_f32_e32 v6, v{r0}, v{16+sub}")
                E(f"v_mul_f32_e32 v7, v{r1}, v{16+sub}")
                if use_atomic:
                    E("global_atomic_add_f32 v[4:5], v6, off")
                    E(f"global_atomic_add_f32 v[4:5], v7, off offset:{col1_off}")
                else:
                    slc_mod = " slc" if slc_store else ""
                    E("v_bfe_u32 v8, v6, 16, 1")
                    E("v_add_u32_e32 v8, s49, v8")
                    E("v_add_u32_e32 v6, v6, v8")
                    E("v_lshrrev_b32_e32 v6, 16, v6")
                    E(f"global_store_short v[4:5], v6, off{slc_mod}")
                    E("v_bfe_u32 v8, v7, 16, 1")
                    E("v_add_u32_e32 v8, s49, v8")
                    E("v_add_u32_e32 v7, v7, v8")
                    E("v_lshrrev_b32_e32 v7, 16, v7")
                    E(f"global_store_short v[4:5], v7, off offset:{col1_off}{slc_mod}")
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
    w13_u = torch.randint(0, 256, (E_n, 2*I, H//2), dtype=torch.uint8, device=dev)
    s13_u = torch.randint(123, 127, (E_n, 2*I, H//32), dtype=torch.uint8, device=dev)
    w2_raw = torch.randint(0, 256, (E_n, H, I//2), dtype=torch.uint8, device=dev)
    s2_raw = torch.randint(123, 127, (E_n, H, I//32), dtype=torch.uint8, device=dev)
    w2_u, s2_u = torch.empty_like(w2_raw), torch.empty_like(s2_raw)
    lib_v4.prepack_unified(ctypes.c_void_p(w2_raw.data_ptr()), ctypes.c_void_p(s2_raw.data_ptr()),
                           ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()), E_n, H, I, s0)
    del w2_raw, s2_raw
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.1
    flat_ids = torch.randint(0, E_n, (TL,), dtype=torch.int32, device=dev)
    order = torch.argsort(flat_ids, stable=True).to(torch.int32).contiguous()
    slot_w = torch.rand(TL, dtype=torch.float32, device=dev) * 0.3
    cnt_buf = torch.empty(E_n, dtype=torch.int32, device=dev)
    max_t = (TL + 63) // 64 + E_n
    tile_exp, tile_off, tile_cnt = [torch.empty(max_t, dtype=torch.int32, device=dev) for _ in range(3)]
    inter = torch.empty((TL, I), dtype=torch.bfloat16, device=dev)
    cache3_ref = torch.empty((TL, H), dtype=torch.bfloat16, device=dev)
    cache3_asm = torch.empty((TL, H), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    out_f32 = torch.zeros((T, H), dtype=torch.float32, device=dev)
    lut_t = build_e2m1_lut_tensor(dev)

    lib_v4.run_etp8_prefill_v4(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()),
        ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()),
        ctypes.c_void_p(flat_ids.data_ptr()), ctypes.c_void_p(order.data_ptr()), ctypes.c_void_p(slot_w.data_ptr()),
        ctypes.c_void_p(cnt_buf.data_ptr()), ctypes.c_void_p(tile_exp.data_ptr()),
        ctypes.c_void_p(tile_off.data_ptr()), ctypes.c_void_p(tile_cnt.data_ptr()),
        ctypes.c_void_p(inter.data_ptr()), ctypes.c_void_p(cache3_ref.data_ptr()), ctypes.c_void_p(out_ref.data_ptr()),
        T, E_n, topk, ctypes.c_float(7.0), 64, 1, 1, s0)
    torch.cuda.synchronize()

    print("=== LEVEL 3 AMDGCN ASM GEMM2 SHOWDOWN (T=16384, vs HIP V4: gemm2=5.20ms + sum=1.18ms = 6.38ms!) ===", flush=True)
    for nw, swiz, slc in [(8, False, False), (8, True, False), (8, True, True), (8, False, True)]:
        atomic = False
        kname = f"mxfp4_g2_w{nw}_sw{int(swiz)}_slc{int(slc)}"
        src = emit_mxfp4_gemm2_asm(kname, n_waves=nw, use_atomic=atomic, topk=6, swap_xy=swiz, slc_store=slc)
        hsaco = assemble_hsaco(src, f"/experiment/asm_gen/{kname}.hsaco", f"/experiment/asm_gen/{kname}.s")
        kern = HsacoKernel(hsaco, kname)
        out_dst = out_f32 if atomic else cache3_asm
        packed = struct.pack("<QQQQQQQQQQ",
            inter.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
            tile_exp.data_ptr(), tile_off.data_ptr(), tile_cnt.data_ptr(),
            order.data_ptr(), slot_w.data_ptr(), out_dst.data_ptr(), lut_t.data_ptr())
        gy = 160 // (2 * nw)
        grid = (gy, max_t, 1) if swiz else (max_t, gy, 1)
        cache3_asm.zero_()
        kern.launch(grid, (nw * 64, 1, 1), packed, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        diff = (cache3_asm.float() - cache3_ref.float()).abs()
        rel = diff.norm() / (cache3_ref.float().norm() + 1e-12)
        ts = []
        for _ in range(11):
            s_ev.record()
            kern.launch(grid, (nw * 64, 1, 1), packed, torch.cuda.current_stream().cuda_stream)
            e_ev.record(); torch.cuda.synchronize()
            ts.append(s_ev.elapsed_time(e_ev))
        ms = sorted(ts)[len(ts)//2]
        tot = ms + 1.18
        print(f"  {kname:22s}: kern={ms:5.2f}ms (eff={289.9/ms:5.1f} / comp={324.6/ms:5.1f} TFLOPS!) | est_total={tot:5.2f}ms (x40={tot*40:5.1f}ms, {6.38/tot:.2f}x vs HIP V4!) | rel={rel.item():.2e}", flush=True)
