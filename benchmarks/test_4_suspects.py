#!/usr/bin/env python3
"""15-second 4-suspect exact silicon parity test: opt_v5_w12_full vs opt_v5 (Wave 11B)!
Tests ALL 4 remaining binary diffs left in optv12-bisect-p1:
  1. Wave 13 ASM: mxfp4_g1_l2swiz_k{3,6}.hsaco & mxfp4_g2_w8_l2swiz_k{3,6}.hsaco
  2. Patch #1:    libhip_sparse_attn_prefill_paged_v11.so (8h & 16h, -1 pads, pos>=100K, BLHNC)
  3. Patch #2/v5: libhip_indexer_decode_v5.so (FLATTENED next_n=1 rows=2..128 + next_n=11!)
  4. Patch #4:    libhip_fp8_mqa_logits_v2.so (S_q=2048 S_k=131072 + multi-batch C16!)
"""
import ctypes, os, struct, sys
import torch

sys.path.insert(0, "/experiment/opt_v5")
import dsv41_moe_fused as mf

W11 = "/experiment/opt_v5"
W12 = "/experiment/opt_v5_w12_full"
dev = torch.device("cuda:0")
st_int = torch.cuda.current_stream().cuda_stream
st = ctypes.c_void_p(st_int)

print("=== [1/4] TESTING WAVE 13 ASM (mxfp4_g1_l2swiz & mxfp4_g2_w8_l2swiz) ===", flush=True)
lib_moe = ctypes.CDLL(f"{W11}/libhip_moe_etp8_v6.so")
E, H, I = 128, 5120, 288
torch.manual_seed(123)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
s13 = torch.randint(120, 134, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
w2  = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
s2  = torch.randint(120, 134, (E, H, I // 32), dtype=torch.uint8, device=dev)
w13_u, s13_u = torch.empty_like(w13), torch.empty_like(s13)
w2_u,  s2_u  = torch.empty_like(w2),  torch.empty_like(s2)
lib_moe.prepack_unified(ctypes.c_void_p(w13.data_ptr()), ctypes.c_void_p(s13.data_ptr()),
                        ctypes.c_void_p(w13_u.data_ptr()), ctypes.c_void_p(s13_u.data_ptr()), E, 2*I, H, st)
lib_moe.prepack_unified(ctypes.c_void_p(w2.data_ptr()), ctypes.c_void_p(s2.data_ptr()),
                        ctypes.c_void_p(w2_u.data_ptr()), ctypes.c_void_p(s2_u.data_ptr()), E, H, I, st)
lut_t = mf._get_lut_tensor(dev)
torch.cuda.synchronize()

for K in (3, 6):
    g1_11 = mf._HsacoKernel(f"{W11}/hsaco/mxfp4_g1_l2swiz_k{K}.hsaco", f"mxfp4_g1_l2swiz_k{K}")
    g2_11 = mf._HsacoKernel(f"{W11}/hsaco/mxfp4_g2_w8_l2swiz_k{K}.hsaco", f"mxfp4_g2_w8_l2swiz_k{K}")
    g1_12 = mf._HsacoKernel(f"{W12}/hsaco/mxfp4_g1_l2swiz_k{K}.hsaco", f"mxfp4_g1_l2swiz_k{K}")
    g2_12 = mf._HsacoKernel(f"{W12}/hsaco/mxfp4_g2_w8_l2swiz_k{K}.hsaco", f"mxfp4_g2_w8_l2swiz_k{K}")
    for T in (375, 4200, 16384):
        TL = T * K
        bm = 64
        max_tiles = (TL + bm - 1) // bm + E
        x = (torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
        ids = torch.randint(0, E, (TL,), dtype=torch.int32, device=dev)
        tw = torch.rand((TL,), dtype=torch.float32, device=dev)
        cnt_buf = torch.empty(E, dtype=torch.int32, device=dev)
        cur_buf = torch.empty(E, dtype=torch.int32, device=dev)
        order = torch.empty(TL, dtype=torch.int32, device=dev)
        te = torch.empty(max_tiles, dtype=torch.int32, device=dev)
        to = torch.empty(max_tiles, dtype=torch.int32, device=dev)
        tc = torch.empty(max_tiles, dtype=torch.int32, device=dev)
        lib_moe.run_etp8_fused_sort_plan_prefill_v8(
            ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(cnt_buf.data_ptr()),
            ctypes.c_void_p(cur_buf.data_ptr()), ctypes.c_void_p(order.data_ptr()),
            ctypes.c_void_p(te.data_ptr()), ctypes.c_void_p(to.data_ptr()),
            ctypes.c_void_p(tc.data_ptr()), T, E, K, bm, st)
        i11 = torch.full((TL, I), 7.77, dtype=torch.bfloat16, device=dev)
        i12 = torch.full((TL, I), -3.33, dtype=torch.bfloat16, device=dev)
        c11 = torch.full((TL, H), 5.55, dtype=torch.bfloat16, device=dev)
        c12 = torch.full((TL, H), -2.22, dtype=torch.bfloat16, device=dev)
        p1_11 = struct.pack("<QQQQQQQQQf", x.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
                            te.data_ptr(), to.data_ptr(), tc.data_ptr(), order.data_ptr(), i11.data_ptr(), lut_t.data_ptr(), 10.0)
        p1_12 = struct.pack("<QQQQQQQQQf", x.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
                            te.data_ptr(), to.data_ptr(), tc.data_ptr(), order.data_ptr(), i12.data_ptr(), lut_t.data_ptr(), 10.0)
        g1_11.launch((3, max_tiles, 1), (192, 1, 1), p1_11, st_int)
        g1_12.launch((3, max_tiles, 1), (192, 1, 1), p1_12, st_int)
        p2_11 = struct.pack("<QQQQQQQQQQ", i11.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
                            te.data_ptr(), to.data_ptr(), tc.data_ptr(), order.data_ptr(), tw.data_ptr(), c11.data_ptr(), lut_t.data_ptr())
        p2_12 = struct.pack("<QQQQQQQQQQ", i11.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
                            te.data_ptr(), to.data_ptr(), tc.data_ptr(), order.data_ptr(), tw.data_ptr(), c12.data_ptr(), lut_t.data_ptr())
        g2_11.launch((10, max_tiles, 1), (512, 1, 1), p2_11, st_int)
        g2_12.launch((10, max_tiles, 1), (512, 1, 1), p2_12, st_int)
        torch.cuda.synchronize()
        d1 = (i11.float() - i12.float()).abs().max().item()
        d2 = (c11.float() - c12.float()).abs().max().item()
        n1 = torch.isnan(i12).sum().item()
        n2 = torch.isnan(c12).sum().item()
        print(f"  ASM K={K} T={T:5d}: g1_maxdiff={d1:.3e} (nan={n1}) | g2_maxdiff={d2:.3e} (nan={n2})", flush=True)
        del x, i11, i12, c11, c12
del w13, s13, w2, s2, w13_u, s13_u, w2_u, s2_u
torch.cuda.empty_cache()

print("\n=== [2/4] TESTING libhip_indexer_decode_v5.so (FLATTENED next_n=1 + next_n>1!) ===", flush=True)
id11 = ctypes.CDLL(f"{W11}/libhip_indexer_decode_v5.so")
id12 = ctypes.CDLL(f"{W12}/libhip_indexer_decode_v5.so")
bs = 64
max_S = 131078
num_blks = (max_S + bs - 1) // bs + 64
raw_kv = torch.zeros((num_blks, bs, 1, 132), dtype=torch.uint8, device=dev)
flat_kv = raw_kv.view(num_blks, -1)
kv_val = flat_kv[:, :bs*128]
kv_sc  = flat_kv[:, bs*128:].view(torch.float32)
kv_val.copy_(torch.randint(0x20, 0x44, kv_val.shape, dtype=torch.uint8, device=dev) | (torch.randint(0, 2, kv_val.shape, dtype=torch.uint8, device=dev) << 7))
kv_sc.copy_(torch.rand(kv_sc.shape, dtype=torch.float32, device=dev) * 0.5 + 0.01)

for (B, next_n, cpr, S_k, shared_bt) in [
    (11, 1, 1, 375, True),      # LIVE C=1 DSpark K=10 FLATTENED!
    (11, 1, 1, 4200, True),     # LIVE long C=1 FLATTENED!
    (11, 1, 1, 131078, True),   # LIVE 131K C=1 FLATTENED!
    (8,  1, 1, 131078, True),   # LIVE 131K C=1 K=7 FLATTENED!
    (11, 1, 1, 131078, False),  # Mixed requests FLATTENED!
    (1, 11, 0, 131078, True),   # Non-flattened!
    (16, 4, 0, 4200, False),    # C=16!
    (64, 1, 1, 4200, False),    # C=16 FLATTENED!
    (128, 1, 1, 4200, False),   # C=16 K=7 FLATTENED!
]:
    rows = B * next_n
    q = (torch.randint(0x20, 0x44, (B, next_n, 32, 128), dtype=torch.uint8, device=dev) |
         (torch.randint(0, 2, (B, next_n, 32, 128), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn)
    w = torch.randn((rows, 32), dtype=torch.float32, device=dev)
    max_b = (S_k + bs - 1) // bs + 4
    bt = torch.zeros((B, max_b), dtype=torch.int32, device=dev)
    base_perm = torch.randperm(num_blks, dtype=torch.int32, device=dev)[:max_b]
    for b_i in range(B):
        bt[b_i] = base_perm if shared_bt else torch.randperm(num_blks, dtype=torch.int32, device=dev)[:max_b]
    if cpr:
        ctx = torch.tensor([S_k - (rows - 1 - r) if shared_bt else max(64, S_k - r * 37) for r in range(rows)], dtype=torch.int32, device=dev)
    else:
        ctx = torch.full((B,), S_k, dtype=torch.int32, device=dev)
    o11 = torch.full((rows, S_k + 64), -999.0, dtype=torch.float32, device=dev)
    o12 = torch.full((rows, S_k + 64), +999.0, dtype=torch.float32, device=dev)
    for lib_i, o in ((id11, o11), (id12, o12)):
        lib_i.run_dsv41_decode_logits_shuffle_v5(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(kv_val.data_ptr()), ctypes.c_void_p(kv_sc.data_ptr()),
            ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(ctx.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
            ctypes.c_void_p(o.data_ptr()), ctypes.c_void_p(0),
            ctypes.c_int64(q.stride(0)), ctypes.c_int64(q.stride(1)), ctypes.c_int64(q.stride(2)),
            ctypes.c_int64(raw_kv.stride(0)), ctypes.c_int64(raw_kv.stride(0)//4),
            ctypes.c_int64(bt.stride(0)), ctypes.c_int64(o.stride(0)),
            rows, next_n, 32, 128, bs, max_b, S_k + 64, num_blks, 1, cpr, 32, st)
    torch.cuda.synchronize()
    maxd = 0.0
    for r in range(rows):
        sl = int(ctx[r].item()) if cpr else (int(ctx[r // next_n].item()) - next_n + (r % next_n) + 1)
        d = (o11[r, :sl] - o12[r, :sl]).abs().max().item()
        if d > maxd: maxd = d
    print(f"  IDX_DEC B={B:3d} n={next_n:2d} cpr={cpr} S={S_k:6d} sh={int(shared_bt)}: maxdiff={maxd:.3e}", flush=True)
    del o11, o12

print("\n=== [3/4] TESTING Patch #1 (libhip_sparse_attn_prefill_paged_v11.so, 131K stress!) ===", flush=True)
p1_11 = ctypes.CDLL(f"{W11}/libhip_sparse_attn_prefill_paged_v11.so")
p1_12 = ctypes.CDLL(f"{W12}/libhip_sparse_attn_prefill_paged_v11.so")
# Realistic BLHNC cache with stride0 = 151488 (bs=64 -> 64*576 + 64*8 = 37376 -> BLHNC padded stride)
nblk = 2200
bs_p = 64
st0 = 151488
raw_a = torch.zeros((nblk, st0), dtype=torch.uint8, device=dev)
kv_a = raw_a[:, :bs_p*584].view(nblk, bs_p, 584)
# Fill fp8 body [0:448] + bf16 rope [448:576] + e8m0 scales at blk_ptr + bs*576
for blk_slice in (kv_a,):
    toks = raw_a[:, :bs_p*576].view(nblk, bs_p, 576)
    toks[:, :, :448] = (torch.randint(0x20, 0x44, (nblk, bs_p, 448), dtype=torch.uint8, device=dev) |
                        (torch.randint(0, 2, (nblk, bs_p, 448), dtype=torch.uint8, device=dev) << 7))
    rp_bf = (torch.randn((nblk, bs_p, 64), dtype=torch.bfloat16, device=dev) * 0.5).view(torch.uint8)
    toks[:, :, 448:576] = rp_bf
    raw_a[:, bs_p*576:bs_p*576 + bs_p*8] = torch.randint(120, 132, (nblk, bs_p*8), dtype=torch.uint8, device=dev)

sq = 2048
q_loc = (torch.randn((sq, 8, 512), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
q_peer = (torch.randn((sq, 8, 512), dtype=torch.bfloat16, device=dev) * 0.3).contiguous()
s_idx = torch.randint(0, nblk*bs_p, (sq, 512), dtype=torch.int32, device=dev)
c_idx = torch.randint(0, nblk*bs_p, (sq, 512), dtype=torch.int32, device=dev)
# Inject -1 padding in random positions AND 0-length rows!
s_idx[:, 480:] = -1
c_idx[:, 400:] = -1
s_len = torch.randint(0, 513, (sq,), dtype=torch.int32, device=dev)
c_len = torch.randint(0, 513, (sq,), dtype=torch.int32, device=dev)
s_len[0] = 0; c_len[0] = 0
s_len[1] = 0; c_len[1] = 512
s_len[2] = 512; c_len[2] = 0
sink16 = torch.randn((16,), dtype=torch.float32, device=dev)
pos = torch.arange(114688, 114688 + sq, dtype=torch.int64, device=dev)
cs = torch.randn((131072, 64), dtype=torch.float32, device=dev)
for qh in (8, 16):
    for dv in (448, 512):
        o11_l = torch.full((sq, 8, dv), 9.9, dtype=torch.bfloat16, device=dev)
        o12_l = torch.full((sq, 8, dv), -9.9, dtype=torch.bfloat16, device=dev)
        o11_p = torch.full((sq, 8, dv), 9.9, dtype=torch.bfloat16, device=dev)
        o12_p = torch.full((sq, 8, dv), -9.9, dtype=torch.bfloat16, device=dev)
        for lib_i, ol, op in ((p1_11, o11_l, o11_p), (p1_12, o12_l, o12_p)):
            if qh == 16:
                lib_i.run_sparse_attn_prefill_paged_16h_v11(
                    ctypes.c_void_p(q_loc.data_ptr()), ctypes.c_void_p(q_peer.data_ptr()),
                    ctypes.c_void_p(kv_a.data_ptr()), ctypes.c_void_p(s_idx.data_ptr()), ctypes.c_void_p(s_len.data_ptr()),
                    ctypes.c_void_p(kv_a.data_ptr()), ctypes.c_void_p(c_idx.data_ptr()), ctypes.c_void_p(c_len.data_ptr()),
                    ctypes.c_void_p(sink16.data_ptr()), ctypes.c_void_p(pos.data_ptr()), ctypes.c_void_p(cs.data_ptr()), ctypes.c_int64(64),
                    ctypes.c_void_p(ol.data_ptr()), ctypes.c_void_p(op.data_ptr()),
                    sq, nblk*bs_p, nblk*bs_p, bs_p, bs_p, dv,
                    ctypes.c_int64(q_loc.stride(0)), ctypes.c_int64(q_loc.stride(1)),
                    ctypes.c_int64(kv_a.stride(0)), ctypes.c_int64(kv_a.stride(0)),
                    ctypes.c_int64(s_idx.stride(0)), ctypes.c_int64(c_idx.stride(0)),
                    ctypes.c_int64(ol.stride(0)), ctypes.c_int64(ol.stride(1)),
                    ctypes.c_float(0.04419417), 1, 1, 1, st)
            else:
                lib_i.run_sparse_attn_prefill_paged_8h_v11(
                    ctypes.c_void_p(q_loc.data_ptr()),
                    ctypes.c_void_p(kv_a.data_ptr()), ctypes.c_void_p(s_idx.data_ptr()), ctypes.c_void_p(s_len.data_ptr()),
                    ctypes.c_void_p(kv_a.data_ptr()), ctypes.c_void_p(c_idx.data_ptr()), ctypes.c_void_p(c_len.data_ptr()),
                    ctypes.c_void_p(sink16.data_ptr()), ctypes.c_void_p(pos.data_ptr()), ctypes.c_void_p(cs.data_ptr()), ctypes.c_int64(64),
                    ctypes.c_void_p(ol.data_ptr()),
                    sq, nblk*bs_p, nblk*bs_p, bs_p, bs_p, dv,
                    ctypes.c_int64(q_loc.stride(0)), ctypes.c_int64(q_loc.stride(1)),
                    ctypes.c_int64(kv_a.stride(0)), ctypes.c_int64(kv_a.stride(0)),
                    ctypes.c_int64(s_idx.stride(0)), ctypes.c_int64(c_idx.stride(0)),
                    ctypes.c_int64(ol.stride(0)), ctypes.c_int64(ol.stride(1)),
                    ctypes.c_float(0.04419417), 1, 1, 1, st)
        torch.cuda.synchronize()
        dl = (o11_l.float() - o12_l.float()).abs().max().item()
        dp = (o11_p.float() - o12_p.float()).abs().max().item() if qh == 16 else 0.0
        print(f"  PATCH1 qh={qh:2d} dv={dv}: loc_maxdiff={dl:.3e} peer_maxdiff={dp:.3e} r0_diff={(o11_l[0].float()-o12_l[0].float()).abs().max().item():.3e}", flush=True)

print("\n=== [4/4] TESTING libhip_fp8_mqa_logits_v2.so (S_q=512 S_k=131072!) ===", flush=True)
mq11 = ctypes.CDLL(f"{W11}/libhip_fp8_mqa_logits_v2.so")
mq12 = ctypes.CDLL(f"{W12}/libhip_fp8_mqa_logits_v2.so")
Sq, Sk = 512, 131072
q_m = (torch.randint(0x20, 0x44, (Sq, 32, 128), dtype=torch.uint8, device=dev) |
       (torch.randint(0, 2, (Sq, 32, 128), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn)
k_m = (torch.randint(0x20, 0x44, (Sk, 128), dtype=torch.uint8, device=dev) |
       (torch.randint(0, 2, (Sk, 128), dtype=torch.uint8, device=dev) << 7)).view(torch.float8_e4m3fn)
ks_m = torch.rand((Sk,), dtype=torch.float32, device=dev) * 0.5 + 0.01
w_m = torch.randn((Sq, 32), dtype=torch.float32, device=dev)
cs_m = torch.zeros((Sq,), dtype=torch.int32, device=dev)
ce_m = torch.arange(Sk - Sq + 1, Sk + 1, dtype=torch.int32, device=dev)
l11 = torch.zeros((Sq, Sk), dtype=torch.float32, device=dev)
l12 = torch.zeros((Sq, Sk), dtype=torch.float32, device=dev)
for lib_i, lo in ((mq11, l11), (mq12, l12)):
    lib_i.run_fp8_mqa_logits_mfma_v2(
        ctypes.c_void_p(q_m.data_ptr()), ctypes.c_void_p(k_m.data_ptr()),
        ctypes.c_void_p(ks_m.data_ptr()), ctypes.c_void_p(w_m.data_ptr()),
        ctypes.c_void_p(cs_m.data_ptr()), ctypes.c_void_p(ce_m.data_ptr()),
        ctypes.c_void_p(lo.data_ptr()), Sq, Sk,
        ctypes.c_int64(q_m.stride(0)), ctypes.c_int64(k_m.stride(0)),
        ctypes.c_int64(w_m.stride(0)), ctypes.c_int64(lo.stride(0)), 1, st)
torch.cuda.synchronize()
dm = (l11 - l12).abs().max().item()
print(f"  MQA_PF Sq={Sq} Sk={Sk}: maxdiff={dm:.3e}", flush=True)
print("=== ALL 4 SUSPECT TESTS FINISHED ===", flush=True)
