"""Level 3 AMDGCN (gfx90a / CDNA2) Assembly Generator for HBM2e-Roofline BF16 Small-M GEMM (M <= 16).

Targets ALL hot decode BF16 projections with ZERO weight prepack (standard row-major W[N, K] BF16!):
  - lm_head      (16160 x 5120, 165.5 MB, floor=110.5 us) -> target ~118-125 us!
  - wo_a         ( 1024 x 4096,   8.4 MB, floor=  5.6 us) -> target ~7-8 us (vs 21.8 us live)!
  - router       (  384 x 5120,   3.9 MB, floor=  2.6 us) -> target ~4-5 us (emits [sp,M,N] directly to topk_v5)!
  - engram_wkv   ( 3200 x 1024,   6.6 MB, floor=  4.4 us) -> target ~6 us (vs 71.7 us live)!
  - indexer_wk/p (  128 / 32 x 5120)                      -> target ~3.5-5 us (vs 20-31 us live)!

Architecture (16x16x64 MFMA Wave Tile, 100% coalesced 128-bit `global_load_dwordx4 ... slc`!):
  - Each wave owns 16 output columns (n0..n0+15) and strides K by BK=64 BF16 (128 bytes/row!):
    * 64 lanes = 8 rows (r_ld = lane >> 3) x 8 lanes/row (k_ld = lane & 7, each loads 16B = 8 BF16 -> 128B/row!)
    * 2x `global_load_dwordx4 ... slc` loads ALL 16 rows x 64 BF16 of W (2,048 B = 100% coalesced 128B bursts!)
    * 1x `global_load_dwordx4` (M<=8) or 2x (M=9..16) loads ALL M rows x 64 BF16 of X (L1/L2 hot!)
    * Stages W (2,048 B + pad -> 2,176 B) and X (1,024 B + pad -> 1,088 B for M<=8, or 2,176 B for M<=16)
      into WAVE-PRIVATE LDS (ZERO s_barrier inside K-loop! Only 3.3 KB/wave -> 24-32 waves/CU!)
    * Runs 4x `v_mfma_f32_16x16x16bf16_1k` directly into a[0:3] -> ZERO VALU unpacking, ZERO FP32 casts,
      EXACT same speed for M=1..8 and M=9..16!!
"""
import ctypes, os, struct, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amdgcn_builder import AsmBuilder, assemble_hsaco, HsacoKernel


def emit_bf16_mfma_16x16x64_asm(
    name: str,
    N: int,
    K: int,
    waves_k: int = 1,
    waves_n: int = 4,
    grid_sp: int = 1,
    m_max: int = 8,
    out_fp32: bool = False,
    use_slc: bool = True,
) -> str:
    """Level 3 ASM BF16 16x16x64 MFMA GEMM (ZERO weight prepack!).
    Grid: (N // (waves_n * 16), grid_sp, 1), Block: (waves_n * waves_k * 64, 1, 1).
    Each wave covers 16 N-cols and (K / (64 * waves_k * grid_sp)) K-steps of BK=64!
    Output: [M, N] bf16/fp32 if grid_sp==1, else [grid_sp, M, N] fp32 partial.
    """
    assert N % (waves_n * 16) == 0, f"N={N} not div by {waves_n * 16}"
    assert K % (64 * waves_k * grid_sp) == 0, f"K={K} not div by {64 * waves_k * grid_sp}"
    total_waves = waves_n * waves_k
    assert total_waves in (1, 2, 4, 8)
    assert m_max in (8, 16)
    slc_mod = " slc" if use_slc else ""
    k_blocks_total = K // 64
    iters = k_blocks_total // (waves_k * grid_sp)

    # Wave-private LDS layout (ZERO s_barrier inside K-loop! ZERO bank conflicts with +8B stride padding!):
    #   Row width = 64 bf16 = 128 B; padded row stride = 136 B (34 dwords -> gcd(34,32)=2 -> 0 conflicts on ds_read_b64!)
    #   Wait: 136 B is 8-byte aligned (good for ds_read_b64), NOT 16-byte aligned for ds_write_b128!
    #   Use padded row stride = 144 B (36 dwords = 16-byte aligned! 36 % 32 = 4 banks -> ZERO bank conflicts on BOTH ds_write_b128 AND ds_read_b64!!):
    #     s_w[16][144B] = 2,304 B/wave
    #     s_x[8][144B]  = 1,152 B/wave (m_max=8) or s_x[16][144B] = 2,304 B/wave (m_max=16)
    #   Wait: if waves_n > 1 and waves_k == 1, ALL waves_n waves in the CTA share the EXACT SAME X!
    #   For simplicity & ZERO s_barrier inside K-loop: wave-private s_w + s_x = 3,456 B/wave (m_max=8) -> 4 waves = 13.8 KB (4 CTAs/CU = 16-32 waves/CU!)
    #   Even smaller: reuse s_w for wave_k reduction at epilogue! (s_red needs waves_k * 1024 B <= 2,304 * waves_k!)
    ROW_STR = 144
    W_BYTES = 16 * ROW_STR                                # 2,304 B
    X_BYTES = (8 if m_max == 8 else 16) * ROW_STR         # 1,152 B or 2,304 B
    WAVE_LDS = W_BYTES + X_BYTES                          # 3,456 B or 4,608 B
    LDS_SIZE = total_waves * WAVE_LDS
    # Check reduction fits inside WAVE_LDS * waves_k (1024 B/wave <= 3456 B/wave -> ALWAYS fits!)

    # Register budget: 52 VGPRs + 4 AGPRs = 56 regs (<= 64 -> FULL 8 WAVES/SIMD = 32 WAVES/CU!)
    #   v[0:3]   = w0_cur (rows 0..7)    | v[4:7]   = w1_cur (rows 8..15)
    #   v[8:11]  = w0_nxt                | v[12:15] = w1_nxt
    #   v[16:19] = x0_cur (rows 0..7)    | v[20:23] = x0_nxt (rows 0..7)
    #   v[24:25] = a0, v[26:27] = b0     | v[28:29] = a1, v[30:31] = b1 (double-buffered LDS->MFMA!)
    #   v[32:35] = lane, wave, lcol, lgrp
    #   v[36:37] = w0_ptr, v[38:39] = w1_ptr
    #   v[40:41] = x0_ptr
    #   v42      = lds_wr_w0, v43 = lds_wr_x0
    #   v44      = lds_rd_w,  v45 = lds_rd_x
    #   (if m_max == 16: v[46:49] = x1_cur, v[50:51] = x1_ptr -> 52 VGPRs + 4 AGPRs = 56 regs!!)
    num_vgpr = 48 if m_max == 8 else 52
    num_agpr = 4
    num_sgpr = 72

    args = [
        ("A",       8, "global_buffer"),  # 0x00: [M, K] bf16
        ("B",       8, "global_buffer"),  # 0x08: [N, K] bf16
        ("C",       8, "global_buffer"),  # 0x10: [M, N] bf16/fp32 OR [grid_sp, M, N] fp32
        ("M",       4, "by_value"),       # 0x18: int32 (1..m_max)
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, total_waves * 64, args,
                    wg_id_x=1, wg_id_y=(1 if grid_sp > 1 else 0))
    E = ab.emit

    E("s_mov_b32 s32, s6")                                # cta_n
    E("s_mov_b32 s33, s7" if grid_sp > 1 else "s_mov_b32 s33, 0")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")            # s[8:9]=A, s[10:11]=B
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")            # s[12:13]=C, s14=M
    E("s_waitcnt lgkmcnt(0)")

    E("v_and_b32_e32 v32, 63, v0")                        # lane
    E("v_lshrrev_b32_e32 v33, 6, v0")                     # wave (0..total_waves-1)
    E("v_readfirstlane_b32 s34, v33")                     # s34 = wave
    E("v_and_b32_e32 v34, 15, v32")                       # lcol (0..15)
    E("v_lshrrev_b32_e32 v35, 4, v32")                    # lgrp (0..3)

    # Split wave into wn (0..waves_n-1) and wk (0..waves_k-1): wave = wn * waves_k + wk
    if waves_k == 1:
        E("s_mov_b32 s35, s34")                           # wn
        E("s_mov_b32 s36, 0")                             # wk
    else:
        assert waves_k in (2, 4, 8)
        wk_shift = {2: 1, 4: 2, 8: 3}[waves_k]
        E(f"s_lshr_b32 s35, s34, {wk_shift}")             # wn
        E(f"s_and_b32 s36, s34, {waves_k - 1}")           # wk

    # n_tile = cta_n * waves_n + wn -> n0 = n_tile * 16
    E(f"s_mul_i32 s37, s32, {waves_n}")
    E("s_add_u32 s37, s37, s35")                          # n_tile
    E("s_lshl_b32 s38, s37, 4")                           # n0 = n_tile * 16

    # my_wk = gsp * waves_k + wk -> k0_bytes = my_wk * iters * 128
    E(f"s_mul_i32 s39, s33, {waves_k}")
    E("s_add_u32 s39, s39, s36")
    E(f"s_mul_i32 s40, s39, {iters * 128}")               # k0_bytes

    # Coalesced loader coordinates: r_ld = lane >> 3 (0..7), k_ld = lane & 7 (0..7, each 16B = 8 bf16!)
    E("v_lshrrev_b32_e32 v1, 3, v32")                     # r_ld (0..7)
    E("v_and_b32_e32 v2, 7, v32")                         # k_ld (0..7)

    # w0_ptr = B + (n0 + r_ld) * (K * 2) + k0_bytes + k_ld * 16
    # Use 64-bit multiply for B offset (16160 * 5120 * 2 = 165 MB < 2^32 -> 32-bit unsigned safe up to 4GB!)
    E(f"s_mul_i32 s42, s38, {K * 2}")                     # n0 * K * 2 (max 16160*10240 = 165M < 2^31!)
    E("s_add_u32 s42, s42, s40")                          # + k0_bytes
    E("s_add_u32 s44, s10, s42")
    E("s_addc_u32 s45, s11, 0")
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v4, v1, v3, 0")                      # r_ld * K * 2 (<= 7*10240 = 71680)
    E("v_lshl_add_u32 v4, v2, 4, v4")                     # + k_ld * 16
    E("v_mov_b32_e32 v37, s45")
    E("v_add_co_u32_e32 v36, vcc, s44, v4")
    E("v_addc_co_u32_e32 v37, vcc, 0, v37, vcc")
    # w1_ptr = w0_ptr + 8 * K * 2 (rows n0+8 .. n0+15)
    E(f"v_add_co_u32_e32 v38, vcc, {8 * K * 2}, v36")
    E("v_addc_co_u32_e32 v39, vcc, 0, v37, vcc")

    # x0_ptr = A + r_ld * (K * 2) + k0_bytes + k_ld * 16
    E("s_add_u32 s44, s8, s40")
    E("s_addc_u32 s45, s9, 0")
    E("v_mov_b32_e32 v41, s45")
    E("v_add_co_u32_e32 v40, vcc, s44, v4")
    E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")

    # Valid masks for X loads: s[60:61] = (r_ld < M)
    E("v_cmp_gt_u32_e64 s[60:61], s14, v1")
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s14, v5")
        E(f"v_add_co_u32_e32 v50, vcc, {8 * K * 2}, v40")
        E("v_addc_co_u32_e32 v51, vcc, 0, v41, vcc")

    # Wave-private LDS offsets:
    #   wave_base = wave * WAVE_LDS
    #   lds_wr_w0 = wave_base + r_ld * ROW_STR + k_ld * 16
    #   lds_wr_x0 = lds_wr_w0 + W_BYTES
    #   lds_rd_w  = wave_base + lcol * ROW_STR + lgrp * 8
    #   lds_rd_x  = wave_base + W_BYTES + (lcol % 8 or lcol) * ROW_STR + lgrp * 8
    E(f"s_mul_i32 s46, s34, {WAVE_LDS}")                  # wave_base
    E(f"v_mov_b32_e32 v3, {ROW_STR}")
    E("v_mad_u32_u24 v42, v1, v3, s46")
    E("v_lshl_add_u32 v42, v2, 4, v42")                   # lds_wr_w0 (w1 = +8*ROW_STR = +1152!)
    E(f"v_add_u32_e32 v43, {W_BYTES}, v42")               # lds_wr_x0 (x1 = +8*ROW_STR = +1152!)
    E("v_mad_u32_u24 v44, v34, v3, s46")
    E("v_lshl_add_u32 v44, v35, 3, v44")                  # lds_rd_w
    if m_max == 8:
        # For m_max==8, lanes with lcol >= 8 must read 0.0! Clamp lcol&7 or zero after read via v_cndmask!
        E("v_and_b32_e32 v5, 7, v34")
        E("v_mad_u32_u24 v45, v5, v3, s46")
        E(f"v_add_u32_e32 v45, {W_BYTES}, v45")
        E("v_lshl_add_u32 v45, v35, 3, v45")              # lds_rd_x
        E("v_cmp_gt_u32_e64 s[56:57], s14, v34")          # lcol < M (zero out lcol >= M!)
    else:
        E(f"v_add_u32_e32 v45, {W_BYTES}, v44")           # lds_rd_x (all 16 rows in s_x!)
        E("v_cmp_gt_u32_e64 s[56:57], s14, v34")

    # Zero x buffers & MFMA accumulator a[0:3]
    z_regs = [16, 17, 18, 19, 20, 21, 22, 23] + ([46, 47, 48, 49] if m_max == 16 else [])
    for r in z_regs:
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(4):
        E(f"v_accvgpr_write_b32 a{ai}, v16")

    # Prefetch iter 0: 2x dwordx4 slc (W) + 1x dwordx4 (X0) (+ optional X1)
    E(f"global_load_dwordx4 v[0:3], v[36:37], off{slc_mod}")
    E(f"global_load_dwordx4 v[4:7], v[38:39], off{slc_mod}")
    E("s_and_saveexec_b64 s[62:63], s[60:61]")
    E("global_load_dwordx4 v[16:19], v[40:41], off offset:0")
    E("s_mov_b64 exec, s[62:63]")
    if m_max == 16:
        E("s_and_saveexec_b64 s[62:63], s[64:65]")
        E("global_load_dwordx4 v[46:49], v[50:51], off offset:0")
        E("s_mov_b64 exec, s[62:63]")

    def emit_k64_step(w0_r, w1_r, x0_r, w0_n, w1_n, x0_n, k_off_n: int, do_pref: bool):
        # Wait for current W + X BEFORE issuing next prefetch? No — issue NEXT prefetch FIRST so HBM overlaps LDS + 4 MFMAs!
        if do_pref and m_max == 8:
            E(f"global_load_dwordx4 v[{w0_n}:{w0_n+3}], v[36:37], off offset:{k_off_n}{slc_mod}")
            E(f"global_load_dwordx4 v[{w1_n}:{w1_n+3}], v[38:39], off offset:{k_off_n}{slc_mod}")
            E("s_and_saveexec_b64 s[62:63], s[60:61]")
            E(f"global_load_dwordx4 v[{x0_n}:{x0_n+3}], v[40:41], off offset:{k_off_n}")
            E("s_mov_b64 exec, s[62:63]")
            E("s_waitcnt vmcnt(3)")
        else:
            E("s_waitcnt vmcnt(0)")

        # Write W (2x ds_write_b128) + X (1 or 2x ds_write_b128) into wave-private LDS (ZERO s_barrier!)
        E(f"ds_write_b128 v42, v[{w0_r}:{w0_r+3}] offset:0")
        E(f"ds_write_b128 v42, v[{w1_r}:{w1_r+3}] offset:{8 * ROW_STR}")
        E(f"ds_write_b128 v43, v[{x0_r}:{x0_r+3}] offset:0")
        if m_max == 16:
            E(f"ds_write_b128 v43, v[46:49] offset:{8 * ROW_STR}")
            if do_pref:
                # Prefetch next W + X0 + X1 now that v[46:49] is written to LDS!
                E(f"global_load_dwordx4 v[{w0_n}:{w0_n+3}], v[36:37], off offset:{k_off_n}{slc_mod}")
                E(f"global_load_dwordx4 v[{w1_n}:{w1_n+3}], v[38:39], off offset:{k_off_n}{slc_mod}")
                E("s_and_saveexec_b64 s[62:63], s[60:61]")
                E(f"global_load_dwordx4 v[{x0_n}:{x0_n+3}], v[40:41], off offset:{k_off_n}")
                E("s_mov_b64 exec, s[62:63]")
                E("s_and_saveexec_b64 s[62:63], s[64:65]")
                E(f"global_load_dwordx4 v[46:49], v[50:51], off offset:{k_off_n}")
                E("s_mov_b64 exec, s[62:63]")

        E("s_waitcnt lgkmcnt(0)")
        # Pipelined 4x (ds_read_b64 A + ds_read_b64 B -> v_mfma_f32_16x16x16bf16_1k) over k = 0, 16, 32, 48!
        # Double-buffer LDS reads in (v[24:25], v[26:27]) and (v[28:29], v[30:31]) -> ZERO LDS stalls!
        E("ds_read_b64 v[24:25], v45 offset:0")
        E("ds_read_b64 v[26:27], v44 offset:0")
        for kk in range(4):
            a_r, b_r = (24, 26) if (kk % 2 == 0) else (28, 30)
            a_n, b_n = (28, 30) if (kk % 2 == 0) else (24, 26)
            if kk + 1 < 4:
                off_b = (kk + 1) * 32                     # 16 bf16 = 32 bytes!
                E(f"ds_read_b64 v[{a_n}:{a_n+1}], v45 offset:{off_b}")
                E(f"ds_read_b64 v[{b_n}:{b_n+1}], v44 offset:{off_b}")
                E("s_waitcnt lgkmcnt(2)")
            else:
                E("s_waitcnt lgkmcnt(0)")
            if m_max == 8:
                # Zero out lcol >= M lanes on a_r (v_mov 0 takes 2 cycles -> also hides any hazard!)
                E("s_andn2_b64 s[68:69], exec, s[56:57]")
                E("s_and_saveexec_b64 s[62:63], s[68:69]")
                E(f"v_mov_b32_e32 v{a_r}, 0")
                E(f"v_mov_b32_e32 v{a_r+1}, 0")
                E("s_mov_b64 exec, s[62:63]")
                E("s_nop 1")
            else:
                # s_x already has 0 for rows >= M because x0/x1 were zeroed in prologue!
                pass
            E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[{a_r}:{a_r+1}], v[{b_r}:{b_r+1}], a[0:3]")
            if kk < 3:
                # Ensure >= 4-cycle spacing between consecutive same-dest 16x16x16 MFMAs (ds_read + waitcnt/zero covers most!)
                if m_max == 16:
                    E("s_nop 3")

    if iters <= 10:
        for k_i in range(iters):
            even = (k_i % 2 == 0)
            w0_r, w1_r, x0_r = (0, 4, 16) if even else (8, 12, 20)
            w0_n, w1_n, x0_n = (8, 12, 20) if even else (0, 4, 16)
            emit_k64_step(w0_r, w1_r, x0_r, w0_n, w1_n, x0_n, (k_i + 1) * 128, (k_i + 1 < iters))
    else:
        assert iters % 2 == 0
        E(f"s_mov_b32 s58, {iters // 2}")
        ab.label(".Lk64_loop")
        emit_k64_step(0, 4, 16, 8, 12, 20, 128, True)
        E("v_add_co_u32_e32 v36, vcc, 256, v36"); E("v_addc_co_u32_e32 v37, vcc, 0, v37, vcc")
        E("v_add_co_u32_e32 v38, vcc, 256, v38"); E("v_addc_co_u32_e32 v39, vcc, 0, v39, vcc")
        E("v_add_co_u32_e32 v40, vcc, 256, v40"); E("v_addc_co_u32_e32 v41, vcc, 0, v41, vcc")
        if m_max == 16:
            E("v_add_co_u32_e32 v50, vcc, 256, v50"); E("v_addc_co_u32_e32 v51, vcc, 0, v51, vcc")
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc1 .Lk64_last")
        emit_k64_step(8, 12, 20, 0, 4, 16, 0, True)
        E("s_branch .Lk64_loop")
        ab.label(".Lk64_last")
        emit_k64_step(8, 12, 20, 0, 4, 16, 0, False)

    # Drain final a[0:3] -> v[20:23] (19 wait states for 4-pass 16x16x16 MFMA!)
    E("s_nop 15"); E("s_nop 3")
    for i in range(4):
        E(f"v_accvgpr_read_b32 v{20+i}, a{i}")

    # Optional wave_k reduction in LDS (reuse wave_base = wn * waves_k * 1024 B!)
    if waves_k > 1:
        E("s_barrier")                                    # ensure all waves finished reading their s_w/s_x!
        E("v_lshlrev_b32_e32 v1, 10, v33")                # wave * 1024
        E("v_lshl_add_u32 v1, v32, 2, v1")                # + lane * 4
        for i in range(4):
            E(f"ds_write_b32 v1, v{20+i} offset:{i * 256}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s36, 0")                          # only wk == 0 reduces!
        E("s_cbranch_scc0 .Lexit")
        E(f"s_mul_i32 s46, s35, {waves_k * 1024}")        # wn * waves_k * 1024
        E("v_lshl_add_u32 v1, v32, 2, s46")
        for i in range(4):
            for w in range(1, waves_k):
                E(f"ds_read_b32 v{11 + w}, v1 offset:{w * 1024 + i * 256}")
            E("s_waitcnt lgkmcnt(0)")
            for w in range(1, waves_k):
                E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{11 + w}")

    # Store output: D[row = lgrp*4 + i, col = n0 + lcol] for i = 0..3!
    E("v_lshlrev_b32_e32 v2, 2, v35")                     # lgrp * 4
    if grid_sp == 1 and not out_fp32:
        E("s_mov_b32 s48, 0x7fff")
        E("s_lshl_b32 s40, s38, 1")                       # n0 * 2 bytes
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 1, v34")                 # lcol * 2
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s14, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_bfe_u32 v5, v{20+i}, 16, 1")
            E("v_add_u32_e32 v5, s48, v5")
            E(f"v_add_u32_e32 v5, v{20+i}, v5")
            E("v_lshrrev_b32_e32 v5, 16, v5")
            E(f"v_mov_b32_e32 v6, {N * 2}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E("global_store_short v6, v5, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")
    else:
        # FP32 output ([M, N] if grid_sp==1, else [grid_sp, M, N])
        E(f"s_mul_i32 s39, s14, {N}")
        E("s_mul_i32 s39, s39, s33")                      # gsp * M * N
        E("s_add_u32 s39, s39, s38")                      # + n0
        E("s_lshl_b32 s39, s39, 2")                       # * 4 bytes
        E("s_add_u32 s40, s12, s39")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 2, v34")                 # lcol * 4
        for i in range(4):
            E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
            E("v_cmp_gt_u32_e32 vcc, s14, v4")
            E("s_and_saveexec_b64 s[62:63], vcc")
            E(f"v_mov_b32_e32 v6, {N * 4}")
            E("v_mad_u32_u24 v6, v4, v6, v3")
            E(f"global_store_dword v6, v{20+i}, s[40:41]")
            E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


def emit_bf16_mfma_nt2_asm(
    name: str,
    N: int,
    K: int,
    waves_k: int = 2,
    waves_n: int = 1,
    grid_sp: int = 1,
    m_max: int = 8,
    out_fp32: bool = False,
    use_slc: bool = True,
) -> str:
    """Level 3 ASM BF16 32x16x64 (NT=2) MFMA GEMM (ZERO weight prepack, SADDR scalar K-inc!).
    - 32 output columns/wave (2x MFMA a[0:3] + a[4:7]) -> 2x fewer X loads, 2x more W in-flight (4 KB/wave)!
    - 9-row zero-padded s_x (m_max=8) or 16-row s_x (m_max=16) -> ZERO exec-mask stalls & ZERO s_nop in K-loop!
    - Single-buffered VGPRs (48 VGPR + 8 AGPR = 56 regs <= 64 -> FULL 8 waves/SIMD!), next HBM loads issued right
      after lgkmcnt(0) so ALL 12 ds_read_b64 + 8 MFMA execute 100% overlapped with next HBM loads!
    Grid: (N // (waves_n * 32), grid_sp, 1), Block: (waves_n * waves_k * 64, 1, 1).
    """
    assert N % (waves_n * 32) == 0, f"N={N} not div by {waves_n * 32}"
    assert K % (64 * waves_k * grid_sp) == 0, f"K={K} not div by {64 * waves_k * grid_sp}"
    total_waves = waves_n * waves_k
    assert total_waves in (1, 2, 4, 8)
    assert m_max in (8, 16)
    slc_mod = " slc" if use_slc else ""
    k_blocks_total = K // 64
    iters = k_blocks_total // (waves_k * grid_sp)

    ROW_STR = 144
    W_BYTES = 32 * ROW_STR                                # 4,608 B/wave (tile 0: +0, tile 1: +2304)
    X_ROWS = 9 if m_max == 8 else 16                      # row 8 = permanent zero for m_max=8!
    X_BYTES = X_ROWS * ROW_STR                            # 1,296 B or 2,304 B/wave
    WAVE_LDS = W_BYTES + X_BYTES                          # 5,904 B or 6,912 B/wave
    LDS_SIZE = total_waves * WAVE_LDS

    # Register plan (48 VGPR + 8 AGPR = 56 regs <= 64 -> FULL 8 WAVES/SIMD!):
    #   v[0:15]  = W (4x dwordx4: rows 0..7, 8..15, 16..23, 24..31)
    #   v[16:19] = X0 (rows 0..7)
    #   v[20:23] = X1 (rows 8..15, only m_max=16; reused for output drain!)
    #   v[24:29] = a_e, b0_e, b1_e  |  v[30:35] = a_o, b0_o, b1_o (double-buffered LDS->MFMA!)
    #   v[36:39] = v_w0, v_w1, v_w2, v_w3 (32-bit unsigned byte offsets from s[44:45]!)
    #   v[40:43] = lds_wr_w, lds_wr_x, lds_rd_w, lds_rd_x
    #   v44      = tid_saved (v0)
    #   v[45:47] = scratch
    num_vgpr = 48
    num_agpr = 8
    num_sgpr = 72

    args = [
        ("A", 8, "global_buffer"),
        ("B", 8, "global_buffer"),
        ("C", 8, "global_buffer"),
        ("M", 4, "by_value"),
    ]
    ab = AsmBuilder(name, num_vgpr, num_agpr, num_sgpr, LDS_SIZE, total_waves * 64, args,
                    wg_id_x=1, wg_id_y=(1 if grid_sp > 1 else 0))
    E = ab.emit

    E("s_mov_b32 s32, s6")                                # cta_n
    E("s_mov_b32 s33, s7" if grid_sp > 1 else "s_mov_b32 s33, 0")
    E("s_load_dwordx4 s[8:11],  s[4:5], 0x00")            # s[8:9]=A, s[10:11]=B
    E("s_load_dwordx4 s[12:15], s[4:5], 0x10")            # s[12:13]=C, s14=M
    E("s_waitcnt lgkmcnt(0)")

    E("v_mov_b32_e32 v44, v0")                            # save tid!
    E("v_and_b32_e32 v45, 63, v44")                       # lane
    E("v_lshrrev_b32_e32 v46, 6, v44")                    # wave
    E("v_readfirstlane_b32 s34, v46")                     # s34 = wave
    E("v_and_b32_e32 v46, 15, v45")                       # lcol (0..15)
    E("v_lshrrev_b32_e32 v47, 4, v45")                    # lgrp (0..3)

    if waves_k == 1:
        E("s_mov_b32 s35, s34")                           # wn
        E("s_mov_b32 s36, 0")                             # wk
    else:
        wk_shift = {2: 1, 4: 2, 8: 3}[waves_k]
        E(f"s_lshr_b32 s35, s34, {wk_shift}")
        E(f"s_and_b32 s36, s34, {waves_k - 1}")

    # n0 = (cta_n * waves_n + wn) * 32
    E(f"s_mul_i32 s37, s32, {waves_n}")
    E("s_add_u32 s37, s37, s35")
    E("s_lshl_b32 s38, s37, 5")                           # n0 = n_tile * 32

    # k0_bytes = (gsp * waves_k + wk) * iters * 128
    E(f"s_mul_i32 s39, s33, {waves_k}")
    E("s_add_u32 s39, s39, s36")
    E(f"s_mul_i32 s40, s39, {iters * 128}")

    # SADDR bases: s[44:45] = B + n0*(K*2) + k0_bytes, s[48:49] = A + k0_bytes
    E(f"s_mul_i32 s42, s38, {K * 2}")
    E("s_add_u32 s42, s42, s40")
    E("s_add_u32 s44, s10, s42")
    E("s_addc_u32 s45, s11, 0")
    E("s_add_u32 s48, s8, s40")
    E("s_addc_u32 s49, s9, 0")

    # Coalesced loader offsets: r_ld = lane >> 3 (0..7), k_ld = lane & 7 (0..7)
    E("v_lshrrev_b32_e32 v1, 3, v45")                     # r_ld
    E("v_and_b32_e32 v2, 7, v45")                         # k_ld
    E(f"v_mov_b32_e32 v3, {K * 2}")
    E("v_mad_u32_u24 v36, v1, v3, 0")
    E("v_lshl_add_u32 v36, v2, 4, v36")                   # v_w0 = r_ld*K*2 + k_ld*16 (also v_x0!)
    E(f"v_add_u32_e32 v37, {8 * K * 2}, v36")             # v_w1 (also v_x1!)
    E(f"v_add_u32_e32 v38, {16 * K * 2}, v36")            # v_w2
    E(f"v_add_u32_e32 v39, {24 * K * 2}, v36")            # v_w3

    # Valid masks for X loads
    E("v_cmp_gt_u32_e64 s[60:61], s14, v1")               # r_ld < M
    if m_max == 16:
        E("v_add_u32_e32 v5, 8, v1")
        E("v_cmp_gt_u32_e64 s[64:65], s14, v5")           # r_ld + 8 < M

    # Wave-private LDS offsets
    E(f"s_mul_i32 s46, s34, {WAVE_LDS}")                  # wave_base
    E(f"v_mov_b32_e32 v3, {ROW_STR}")
    E("v_mad_u32_u24 v40, v1, v3, s46")
    E("v_lshl_add_u32 v40, v2, 4, v40")                   # lds_wr_w
    E(f"v_add_u32_e32 v41, {W_BYTES}, v40")               # lds_wr_x
    E("v_mad_u32_u24 v42, v46, v3, s46")
    E("v_lshl_add_u32 v42, v47, 3, v42")                  # lds_rd_w (tile 0; tile 1 = +2304!)
    if m_max == 8:
        # Row 8 in s_x is permanent ZERO; clamp lcol to min(lcol, 8) -> ZERO exec-mask stalls in K-loop!
        E("v_min_u32_e32 v5, 8, v46")
        E("v_mad_u32_u24 v43, v5, v3, s46")
        E(f"v_add_u32_e32 v43, {W_BYTES}, v43")
        E("v_lshl_add_u32 v43, v47, 3, v43")              # lds_rd_x
    else:
        E(f"v_add_u32_e32 v43, {W_BYTES}, v42")           # lds_rd_x

    # Zero X buffers + row 8 of s_x (if m_max=8) + AGPRs a[0:7]
    for r in range(16, 24):
        E(f"v_mov_b32_e32 v{r}, 0")
    for ai in range(8):
        E(f"v_accvgpr_write_b32 a{ai}, v16")
    if m_max == 8:
        # Write 0 to row 8 of s_x (r_ld == 0 -> offset 8 * ROW_STR = 1152 from lds_wr_x!)
        E("v_cmp_eq_u32_e32 vcc, 0, v1")
        E("s_and_saveexec_b64 s[62:63], vcc")
        E(f"ds_write_b128 v41, v[16:19] offset:{8 * ROW_STR}")
        E("s_mov_b64 exec, s[62:63]")
        E("s_waitcnt lgkmcnt(0)")

    def emit_issue_loads():
        E(f"global_load_dwordx4 v[0:3],   v36, s[44:45]{slc_mod}")
        E(f"global_load_dwordx4 v[4:7],   v37, s[44:45]{slc_mod}")
        E(f"global_load_dwordx4 v[8:11],  v38, s[44:45]{slc_mod}")
        E(f"global_load_dwordx4 v[12:15], v39, s[44:45]{slc_mod}")
        E("s_and_saveexec_b64 s[62:63], s[60:61]")
        E("global_load_dwordx4 v[16:19], v36, s[48:49]")
        E("s_mov_b64 exec, s[62:63]")
        if m_max == 16:
            E("s_and_saveexec_b64 s[62:63], s[64:65]")
            E("global_load_dwordx4 v[20:23], v37, s[48:49]")
            E("s_mov_b64 exec, s[62:63]")

    def emit_compute_step(do_pref: bool):
        E("s_waitcnt vmcnt(0)")
        E("ds_write_b128 v40, v[0:3]   offset:0")
        E(f"ds_write_b128 v40, v[4:7]   offset:{8 * ROW_STR}")
        E(f"ds_write_b128 v40, v[8:11]  offset:{16 * ROW_STR}")
        E(f"ds_write_b128 v40, v[12:15] offset:{24 * ROW_STR}")
        E("ds_write_b128 v41, v[16:19] offset:0")
        if m_max == 16:
            E(f"ds_write_b128 v41, v[20:23] offset:{8 * ROW_STR}")
        E("s_waitcnt lgkmcnt(0)")
        if do_pref:
            E("s_add_u32 s44, s44, 128")
            E("s_addc_u32 s45, s45, 0")
            E("s_add_u32 s48, s48, 128")
            E("s_addc_u32 s49, s49, 0")
            emit_issue_loads()
        # Pipelined 4x (3 ds_read_b64 -> 2x MFMA a[0:3] & a[4:7], ZERO s_nop!)
        E("ds_read_b64 v[24:25], v43 offset:0")
        E("ds_read_b64 v[26:27], v42 offset:0")
        E(f"ds_read_b64 v[28:29], v42 offset:{16 * ROW_STR}")
        for kk in range(4):
            a_r, b0_r, b1_r = (24, 26, 28) if (kk % 2 == 0) else (30, 32, 34)
            a_n, b0_n, b1_n = (30, 32, 34) if (kk % 2 == 0) else (24, 26, 28)
            if kk + 1 < 4:
                off_b = (kk + 1) * 32
                E(f"ds_read_b64 v[{a_n}:{a_n+1}], v43 offset:{off_b}")
                E(f"ds_read_b64 v[{b0_n}:{b0_n+1}], v42 offset:{off_b}")
                E(f"ds_read_b64 v[{b1_n}:{b1_n+1}], v42 offset:{16 * ROW_STR + off_b}")
                E("s_waitcnt lgkmcnt(3)")
            else:
                E("s_waitcnt lgkmcnt(0)")
            E(f"v_mfma_f32_16x16x16bf16_1k a[0:3], v[{a_r}:{a_r+1}], v[{b0_r}:{b0_r+1}], a[0:3]")
            E(f"v_mfma_f32_16x16x16bf16_1k a[4:7], v[{a_r}:{a_r+1}], v[{b1_r}:{b1_r+1}], a[4:7]")

    # Prologue load + loop
    emit_issue_loads()
    if iters <= 10:
        for k_i in range(iters):
            emit_compute_step(k_i + 1 < iters)
    else:
        E(f"s_mov_b32 s58, {iters - 1}")
        ab.label(".Lnt2_loop")
        emit_compute_step(True)
        E("s_sub_u32 s58, s58, 1")
        E("s_cmp_eq_u32 s58, 0")
        E("s_cbranch_scc0 .Lnt2_loop")
        emit_compute_step(False)

    # Drain a[0:7] -> v[20:27] (19 wait states)
    E("s_nop 15"); E("s_nop 3")
    for i in range(8):
        E(f"v_accvgpr_read_b32 v{20+i}, a{i}")

    # Restore lane, wave, lcol, lgrp from v44
    E("v_and_b32_e32 v32, 63, v44")                       # lane
    E("v_lshrrev_b32_e32 v33, 6, v44")                    # wave
    E("v_and_b32_e32 v34, 15, v32")                       # lcol
    E("v_lshrrev_b32_e32 v35, 4, v32")                    # lgrp

    if waves_k > 1:
        E("s_barrier")
        E("v_lshlrev_b32_e32 v1, 11, v33")                # wave * 2048
        E("v_lshl_add_u32 v1, v32, 2, v1")                # + lane * 4
        for i in range(8):
            E(f"ds_write_b32 v1, v{20+i} offset:{i * 256}")
        E("s_waitcnt lgkmcnt(0)")
        E("s_barrier")
        E("s_cmp_eq_u32 s36, 0")
        E("s_cbranch_scc0 .Lexit")
        E(f"s_mul_i32 s46, s35, {waves_k * 2048}")
        E("v_lshl_add_u32 v1, v32, 2, s46")
        for i in range(8):
            for w in range(1, waves_k):
                E(f"ds_read_b32 v{11 + w}, v1 offset:{w * 2048 + i * 256}")
            E("s_waitcnt lgkmcnt(0)")
            for w in range(1, waves_k):
                E(f"v_add_f32_e32 v{20+i}, v{20+i}, v{11 + w}")

    # Store output: tile 0 (n0 + lcol) from v[20:23], tile 1 (n0 + 16 + lcol) from v[24:27]!
    E("v_lshlrev_b32_e32 v2, 2, v35")                     # lgrp * 4
    if grid_sp == 1 and not out_fp32:
        E("s_mov_b32 s48, 0x7fff")
        E("s_lshl_b32 s40, s38, 1")                       # n0 * 2
        E("s_add_u32 s40, s12, s40")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 1, v34")                 # lcol * 2
        for nt in range(2):
            off_c = nt * 32                               # 16 bf16 = 32 bytes
            for i in range(4):
                vr = 20 + nt * 4 + i
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s14, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_bfe_u32 v5, v{vr}, 16, 1")
                E("v_add_u32_e32 v5, s48, v5")
                E(f"v_add_u32_e32 v5, v{vr}, v5")
                E("v_lshrrev_b32_e32 v5, 16, v5")
                E(f"v_mov_b32_e32 v6, {N * 2}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                E(f"global_store_short v6, v5, s[40:41] offset:{off_c}")
                E("s_mov_b64 exec, s[62:63]")
    else:
        E(f"s_mul_i32 s39, s14, {N}")
        E("s_mul_i32 s39, s39, s33")
        E("s_add_u32 s39, s39, s38")
        E("s_lshl_b32 s39, s39, 2")
        E("s_add_u32 s40, s12, s39")
        E("s_addc_u32 s41, s13, 0")
        E("v_lshlrev_b32_e32 v3, 2, v34")
        for nt in range(2):
            off_c = nt * 64                               # 16 fp32 = 64 bytes
            for i in range(4):
                vr = 20 + nt * 4 + i
                E("v_mov_b32_e32 v4, v2" if i == 0 else f"v_add_u32_e32 v4, {i}, v2")
                E("v_cmp_gt_u32_e32 vcc, s14, v4")
                E("s_and_saveexec_b64 s[62:63], vcc")
                E(f"v_mov_b32_e32 v6, {N * 4}")
                E("v_mad_u32_u24 v6, v4, v6, v3")
                E(f"global_store_dword v6, v{vr}, s[40:41] offset:{off_c}")
                E("s_mov_b64 exec, s[62:63]")

    ab.label(".Lexit")
    E("s_endpgm")
    return ab.build()


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/work/hsaco_bf16"
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cuda:0")

    def bench(fn, reps=25, iters=15):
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

    part = torch.empty(16 * 16 * 16384, dtype=torch.float32, device=dev)
    # Each cfg = (nt, wk, wn, gsp)
    shapes = [
        ("lm_head",     16160, 5120, False, [(2, 1, 1, 1), (2, 2, 1, 1), (2, 4, 1, 1), (2, 8, 1, 1), (2, 1, 1, 2), (2, 2, 1, 2)]),
        ("wo_a",         1024, 4096, False, [(1, 4, 1, 1), (2, 4, 1, 1), (2, 2, 1, 2), (2, 4, 1, 2), (2, 2, 1, 4)]),
        ("router_part",   384, 5120, True,  [(1, 2, 2, 8), (2, 2, 1, 8), (2, 1, 1, 8), (2, 4, 1, 8), (2, 1, 2, 8)]),
        ("engram_wkv",   3200, 1024, False, [(1, 2, 2, 1), (2, 1, 1, 1), (2, 2, 1, 1), (2, 4, 1, 1), (2, 2, 2, 1)]),
        ("indexer_wk",    128, 5120, False, [(1, 2, 1, 8), (2, 2, 1, 8), (2, 4, 1, 4), (2, 8, 1, 1)]),
        ("indexer_wp",     32, 5120, True,  [(1, 2, 1, 8), (2, 2, 1, 8), (2, 4, 1, 8), (2, 8, 1, 5)]),
        ("draft_router",  128, 5120, True,  [(1, 2, 1, 8), (2, 2, 1, 8), (2, 4, 1, 8), (2, 1, 1, 8)]),
    ]

    for M, m_max in [(6, 8), (12, 16)]:
        print(f"\n==================== LEVEL 3 ASM BF16 NT=2/NT=1 MFMA SLC (M={M}) ====================")
        for sname, N, K, out_fp32, cfgs in shapes:
            torch.manual_seed(7)
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.2
            w = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.2
            ref = (x.float() @ w.float().T) if out_fp32 else (x.float() @ w.float().T).to(torch.bfloat16)
            out = torch.empty((M, N), dtype=(torch.float32 if out_fp32 else torch.bfloat16), device=dev)
            us_blas = bench(lambda: torch.nn.functional.linear(x, w))
            mb = N * K * 2 / 1e6
            floor_us = mb / 1.497
            is_router = sname in ("router_part", "draft_router")
            print(f"\n--- {sname:12s} ({N:5d}x{K:4d}, {mb:5.2f}MB, floor={floor_us:5.2f}us) | rocBLAS={us_blas:6.2f} us ---")
            best = (1e9, "")
            for nt, wk, wn, gsp in cfgs:
                if N % (wn * nt * 16) != 0 or K % (64 * wk * gsp) != 0:
                    continue
                kn = f"bf16_nt{nt}_{N}x{K}_wk{wk}_wn{wn}_g{gsp}_m{m_max}_{'f' if out_fp32 else 'b'}"
                hs = os.path.join(out_dir, f"{kn}.hsaco")
                if nt == 2:
                    src = emit_bf16_mfma_nt2_asm(kn, N, K, waves_k=wk, waves_n=wn, grid_sp=gsp, m_max=m_max, out_fp32=out_fp32, use_slc=True)
                else:
                    src = emit_bf16_mfma_16x16x64_asm(kn, N, K, waves_k=wk, waves_n=wn, grid_sp=gsp, m_max=m_max, out_fp32=out_fp32, use_slc=True)
                assemble_hsaco(src, hs, os.path.join(out_dir, f"{kn}.s"))
                kern = HsacoKernel(hs, kn)
                dst_ptr = part.data_ptr() if gsp > 1 else out.data_ptr()
                params = struct.pack("<QQQi", x.data_ptr(), w.data_ptr(), dst_ptr, M)
                out.zero_()
                gx = N // (wn * nt * 16)
                kern.launch((gx, gsp, 1), (wk * wn * 64, 1, 1), params, torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
                chk = part[: gsp * M * N].view(gsp, M, N).sum(dim=0) if gsp > 1 else out
                if not out_fp32 and gsp > 1:
                    chk = chk.to(torch.bfloat16)
                rel = (chk.float() - ref.float()).norm() / (ref.float().norm() + 1e-12)
                us = bench(lambda k=kern, gx=gx, wk=wk, wn=wn, gsp=gsp, p=params: k.launch(
                    (gx, gsp, 1), (wk * wn * 64, 1, 1), p, torch.cuda.current_stream().cuda_stream))
                eff_us = us + (0.0 if (gsp == 1 or is_router) else 2.2)
                bw = (N * K * 2) / (us * 1e3)
                print(f"  {kn:42s}: {us:6.2f} us (eff {eff_us:6.2f} us, {bw:6.0f} GB/s) | rel={rel.item():.2e}")
                assert rel.item() < 5e-3, f"FAIL {kn}: rel={rel.item()}"
                if eff_us < best[0]:
                    best = (eff_us, kn)
            print(f"  >>> WINNER {sname} M={M}: {best[1]} = {best[0]:.2f} us vs rocBLAS {us_blas:.2f} us ({us_blas/best[0]:.2f}x!)")
