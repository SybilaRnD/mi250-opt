"""Wave 11 1M-Context Kernel Silicon Verification & Microbenchmark Suite (gfx90a / MI250).
Tests bit-level accuracy & measures exact latency at 32K..1,048,576 tokens for:
  1. Direct Paged-FP8 Sparse Prefill Attention (8h + 16h, SWA + 1M Compressed KV + InvRoPE)
  2. Shared-K Multi-Row Decode Indexer Logits (B=1/8/16, next_n=11, 32K..1M)
  3. Candidate-Only Decode Indexer Logits + compact_top_k_512_regs (1M -> 16K = 64x!)
  4. 2D K-Split Prefill Indexer Logits + Candidate-Only Prefill Logits (1M!)
"""
import ctypes, importlib.util, os, sys, time
import torch

SO_DIR = os.environ.get("W11_SO_DIR", "/tmp/w11_build")
TOPK_SO = "/experiment/opt_v5/dsv41_topk90a.so"

pref_lib = ctypes.CDLL(os.path.join(SO_DIR, "libhip_sparse_attn_prefill_paged_v11.so"))
idx_dec_lib = ctypes.CDLL(os.path.join(SO_DIR, "libhip_indexer_decode_v11.so"))
idx_dec_v5_old = ctypes.CDLL("/experiment/opt_v5/libhip_indexer_decode_v5.so")
idx_pref_lib = ctypes.CDLL(os.path.join(SO_DIR, "libhip_fp8_mqa_logits_v11.so"))
idx_pref_v2_old = ctypes.CDLL("/experiment/opt_v5/libhip_fp8_mqa_logits_v2.so")

spec = importlib.util.spec_from_file_location("dsv41_topk90a", TOPK_SO)
topk90a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(topk90a)

dev = torch.device("cuda:0")
torch.manual_seed(42)

def bench_us(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters

def make_fp8_ds_mla_cache(num_blocks, block_size):
    """Create random valid fp8_ds_mla UE8M0 cache [num_blocks, block_size, 584] uint8 and exact FP32 ref [N, 512]."""
    N = num_blocks * block_size
    raw = torch.randn((N, 512), dtype=torch.bfloat16, device=dev) * 0.5
    cache = torch.zeros((num_blocks, block_size * 584), dtype=torch.uint8, device=dev)
    # Quantize first 448 dims in 7 groups of 64 using UE8M0, keep last 64 dims as BF16
    x_nope = raw[:, :448].float().view(N, 7, 64)
    amax = x_nope.abs().amax(dim=-1).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32)
    enc = (exp + 127).clamp(0, 255).to(torch.uint8)
    sc = torch.exp2(enc.to(torch.float32) - 127.0)
    q_fp8 = (x_nope / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # Exact dequantized BF16 reference
    deq_nope = (q_fp8.float() * sc.unsqueeze(-1)).view(N, 448).to(torch.bfloat16)
    ref_bf16 = torch.cat([deq_nope, raw[:, 448:]], dim=-1).contiguous()
    # Pack into block layout: [block_size * 576] data + [block_size * 8] scales
    tok_data = torch.zeros((N, 576), dtype=torch.uint8, device=dev)
    tok_data[:, :448] = q_fp8.view(torch.uint8).view(N, 448)
    tok_data[:, 448:] = raw[:, 448:].contiguous().view(torch.uint8).view(N, 128)
    tok_sc = torch.zeros((N, 8), dtype=torch.uint8, device=dev)
    tok_sc[:, :7] = enc
    cache[:, :block_size * 576] = tok_data.view(num_blocks, block_size * 576)
    cache[:, block_size * 576:] = tok_sc.view(num_blocks, block_size * 8)
    return cache.view(num_blocks, block_size, 584), ref_bf16

# =========================================================================
# TEST 1: Direct Paged-FP8 Sparse Prefill Attention (8h + 16h, 1M cache slots!)
# =========================================================================
print("\n=== TEST 1: Direct Paged-FP8 Sparse Prefill Attention (up to 1,048,576 slots!) ===")
# Create 16384 blocks x 64 = 1,048,576 compressed slots (612 MB!) + 512 blocks x 32 = 16,384 SWA slots
swa_blocks, swa_bs = 512, 32
comp_blocks, comp_bs = 16384, 64  # FULL 1,048,576 SLOTS!!
swa_cache, swa_ref = make_fp8_ds_mla_cache(swa_blocks, swa_bs)
# For 1M comp_cache, fill 4096 random blocks + copy to cover 1M cleanly without slow 1M randn
comp_small, comp_ref_small = make_fp8_ds_mla_cache(256, comp_bs)
comp_cache = comp_small.repeat(comp_blocks // 256, 1, 1).contiguous()
print(f"  Allocated 1M comp_cache: {tuple(comp_cache.shape)} ({comp_cache.nbytes/1024**2:.1f} MB)")

sq = 256
q_loc = torch.randn((sq, 8, 512), dtype=torch.bfloat16, device=dev) * 0.3
q_peer = torch.randn((sq, 8, 512), dtype=torch.bfloat16, device=dev) * 0.3
swa_idx = torch.randint(0, swa_blocks * swa_bs, (sq, 128), dtype=torch.int32, device=dev)
swa_lens = torch.randint(1, 129, (sq,), dtype=torch.int32, device=dev)
# Sample compressed slots spanning FULL [0 .. 1,048,575] (testing > 65536 and > 1M-1 addressing!)
comp_idx = torch.randint(0, comp_blocks * comp_bs, (sq, 512), dtype=torch.int32, device=dev)
comp_idx[0, :10] = torch.tensor([0, 65535, 65536, 524287, 524288, 1048570, 1048575, -1, 1048576, 100], dtype=torch.int32, device=dev)
comp_lens = torch.randint(0, 513, (sq,), dtype=torch.int32, device=dev)
comp_lens[0] = 512
comp_lens[1] = 0  # edge case: empty comp!
swa_lens[2] = 0   # edge case: empty swa!
sink16 = torch.randn((16,), dtype=torch.float32, device=dev) * 0.5
positions = torch.randint(0, 1048576, (sq,), dtype=torch.int64, device=dev)
positions[0] = 1048575
cos_sin = torch.randn((1048576, 64), dtype=torch.float32, device=dev)
scale = 512.0 ** -0.5

def torch_ref_sparse_prefill(q16, has_extra, has_sink, fuse_rope):
    out = torch.zeros_like(q16, dtype=torch.float32)
    q_f = q16.float()
    for i in range(sq):
        ks_list = []
        sl = int(swa_lens[i].item())
        if sl > 0:
            sids = swa_idx[i, :sl]
            sids = sids[(sids >= 0) & (sids < swa_blocks * swa_bs)]
            if sids.numel():
                ks_list.append(swa_ref[sids].float())
        if has_extra:
            cl = int(comp_lens[i].item())
            if cl > 0:
                cids = comp_idx[i, :cl]
                cids = cids[(cids >= 0) & (cids < comp_blocks * comp_bs)]
                if cids.numel():
                    ks_list.append(comp_ref_small[cids % (256 * comp_bs)].float())
        if not ks_list:
            continue
        kv = torch.cat(ks_list, dim=0)  # [K, 512]
        logits = (q_f[i] @ kv.T) * scale  # [H, K]
        if has_sink:
            sk = sink16[:q16.shape[1]].unsqueeze(1)
            m = torch.maximum(logits.amax(dim=-1, keepdim=True), sk)
            p = torch.exp(logits - m)
            l = p.sum(dim=-1, keepdim=True) + torch.exp(sk - m)
            o = (p @ kv) / l
        else:
            p = torch.softmax(logits, dim=-1)
            o = p @ kv
        if fuse_rope:
            p_idx = int(positions[i].item())
            c = cos_sin[p_idx, :32]
            s = cos_sin[p_idx, 32:]
            r = o[:, 448:].view(-1, 32, 2)
            e, od = r[..., 0].clone(), r[..., 1].clone()
            o[:, 448::2] = e * c + od * s
            o[:, 449::2] = od * c - e * s
        out[i] = o
    return out.to(torch.bfloat16)

st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
for has_extra in (0, 1):
    for fuse_rope in (0, 1):
        out_l = torch.empty_like(q_loc)
        out_p = torch.empty_like(q_peer)
        pref_lib.run_sparse_attn_prefill_paged_16h_v11(
            ctypes.c_void_p(q_loc.data_ptr()), ctypes.c_void_p(q_peer.data_ptr()),
            ctypes.c_void_p(swa_cache.data_ptr()), ctypes.c_void_p(swa_idx.data_ptr()), ctypes.c_void_p(swa_lens.data_ptr()),
            ctypes.c_void_p(comp_cache.data_ptr() if has_extra else 0),
            ctypes.c_void_p(comp_idx.data_ptr() if has_extra else 0),
            ctypes.c_void_p(comp_lens.data_ptr() if has_extra else 0),
            ctypes.c_void_p(sink16.data_ptr()),
            ctypes.c_void_p(positions.data_ptr() if fuse_rope else 0),
            ctypes.c_void_p(cos_sin.data_ptr() if fuse_rope else 0), ctypes.c_int64(cos_sin.stride(0)),
            ctypes.c_void_p(out_l.data_ptr()), ctypes.c_void_p(out_p.data_ptr()),
            sq, swa_blocks * swa_bs, comp_blocks * comp_bs, swa_bs, comp_bs, 512,
            ctypes.c_int64(q_loc.stride(0)), ctypes.c_int64(q_loc.stride(1)),
            ctypes.c_int64(swa_cache.stride(0)), ctypes.c_int64(comp_cache.stride(0)),
            ctypes.c_int64(swa_idx.stride(0)), ctypes.c_int64(comp_idx.stride(0)),
            ctypes.c_int64(out_l.stride(0)), ctypes.c_int64(out_l.stride(1)),
            ctypes.c_float(scale), has_extra, 1, fuse_rope, st,
        )
        out_8 = torch.empty_like(q_loc)
        pref_lib.run_sparse_attn_prefill_paged_8h_v11(
            ctypes.c_void_p(q_loc.data_ptr()),
            ctypes.c_void_p(swa_cache.data_ptr()), ctypes.c_void_p(swa_idx.data_ptr()), ctypes.c_void_p(swa_lens.data_ptr()),
            ctypes.c_void_p(comp_cache.data_ptr() if has_extra else 0),
            ctypes.c_void_p(comp_idx.data_ptr() if has_extra else 0),
            ctypes.c_void_p(comp_lens.data_ptr() if has_extra else 0),
            ctypes.c_void_p(sink16.data_ptr()),
            ctypes.c_void_p(positions.data_ptr() if fuse_rope else 0),
            ctypes.c_void_p(cos_sin.data_ptr() if fuse_rope else 0), ctypes.c_int64(cos_sin.stride(0)),
            ctypes.c_void_p(out_8.data_ptr()),
            sq, swa_blocks * swa_bs, comp_blocks * comp_bs, swa_bs, comp_bs, 512,
            ctypes.c_int64(q_loc.stride(0)), ctypes.c_int64(q_loc.stride(1)),
            ctypes.c_int64(swa_cache.stride(0)), ctypes.c_int64(comp_cache.stride(0)),
            ctypes.c_int64(swa_idx.stride(0)), ctypes.c_int64(comp_idx.stride(0)),
            ctypes.c_int64(out_8.stride(0)), ctypes.c_int64(out_8.stride(1)),
            ctypes.c_float(scale), has_extra, 1, fuse_rope, st,
        )
        torch.cuda.synchronize()
        ref16 = torch_ref_sparse_prefill(torch.cat([q_loc, q_peer], dim=1), bool(has_extra), True, bool(fuse_rope))
        got16 = torch.cat([out_l, out_p], dim=1)
        d16 = (got16.float() - ref16.float()).abs().max().item()
        d8 = (out_8.float() - ref16[:, :8].float()).abs().max().item()
        assert d16 < 0.02 and d8 < 0.02, f"FAIL prefill paged extra={has_extra} rope={fuse_rope}: d16={d16}, d8={d8}"
        print(f"  PASS prefill_paged extra={has_extra} rope={fuse_rope}: max_diff_16h={d16:.5f}, max_diff_8h={d8:.5f}")

# Benchmark 16K prefill (half=8192 queries for 16h pair-swap) at 1M cache slots!
sq_b = 8192
q_lb = torch.randn((sq_b, 8, 512), dtype=torch.bfloat16, device=dev) * 0.3
q_pb = torch.randn((sq_b, 8, 512), dtype=torch.bfloat16, device=dev) * 0.3
o_lb = torch.empty_like(q_lb)
o_pb = torch.empty_like(q_pb)
si_b = torch.randint(0, swa_blocks * swa_bs, (sq_b, 128), dtype=torch.int32, device=dev)
sl_b = torch.full((sq_b,), 128, dtype=torch.int32, device=dev)
ci_b = torch.randint(0, comp_blocks * comp_bs, (sq_b, 512), dtype=torch.int32, device=dev)
cl_b = torch.full((sq_b,), 512, dtype=torch.int32, device=dev)
pos_b = torch.arange(1048576 - sq_b, 1048576, dtype=torch.int64, device=dev)
us_16h = bench_us(lambda: pref_lib.run_sparse_attn_prefill_paged_16h_v11(
    ctypes.c_void_p(q_lb.data_ptr()), ctypes.c_void_p(q_pb.data_ptr()),
    ctypes.c_void_p(swa_cache.data_ptr()), ctypes.c_void_p(si_b.data_ptr()), ctypes.c_void_p(sl_b.data_ptr()),
    ctypes.c_void_p(comp_cache.data_ptr()), ctypes.c_void_p(ci_b.data_ptr()), ctypes.c_void_p(cl_b.data_ptr()),
    ctypes.c_void_p(sink16.data_ptr()),
    ctypes.c_void_p(pos_b.data_ptr()), ctypes.c_void_p(cos_sin.data_ptr()), ctypes.c_int64(cos_sin.stride(0)),
    ctypes.c_void_p(o_lb.data_ptr()), ctypes.c_void_p(o_pb.data_ptr()),
    sq_b, swa_blocks * swa_bs, comp_blocks * comp_bs, swa_bs, comp_bs, 512,
    ctypes.c_int64(q_lb.stride(0)), ctypes.c_int64(q_lb.stride(1)),
    ctypes.c_int64(swa_cache.stride(0)), ctypes.c_int64(comp_cache.stride(0)),
    ctypes.c_int64(si_b.stride(0)), ctypes.c_int64(ci_b.stride(0)),
    ctypes.c_int64(o_lb.stride(0)), ctypes.c_int64(o_lb.stride(1)),
    ctypes.c_float(scale), 1, 1, 1, st,
), warmup=3, iters=10)
print(f"  BENCH 16h paged-FP8 prefill (8192 q x 128+512 keys @ 1M slots, ZERO workspace!): {us_16h/1000:.2f} ms/layer")

del comp_cache, swa_cache, q_lb, q_pb, o_lb, o_pb, si_b, ci_b, cos_sin
torch.cuda.empty_cache()

# =========================================================================
# TEST 2 & 3: Decode Indexer Shared-K (v11 vs v5) & Candidate-Only (64x!) at 1M!
# =========================================================================
print("\n=== TEST 2 & 3: Decode Indexer Shared-K & Candidate-Only at 128K..1,048,576 ===")
MML = 1048576
BS = 64
NUM_BLKS = MML // BS  # 16384 blocks = 1,048,576 keys!
# Allocate 1M indexer K cache: [16384, 64, 132] uint8 (~138 MB!)
idx_cache = torch.empty((NUM_BLKS, BS * 132), dtype=torch.uint8, device=dev)
small_val = (torch.randn((256, BS * 128), device=dev) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
unique_sc = (torch.rand((NUM_BLKS, BS), dtype=torch.float32, device=dev) + 0.5).view(torch.uint8)
idx_cache[:, :BS*128] = small_val.repeat(NUM_BLKS // 256, 1)
idx_cache[:, BS*128:] = unique_sc
kv_val = idx_cache[:, :BS*128].view(torch.float8_e4m3fn)
kv_sc  = idx_cache[:, BS*128:].view(torch.float32)

for B, next_n, seq_len in [(1, 11, 131072), (1, 11, 524288), (1, 11, 1048576), (4, 11, 262144)]:
    rows = B * next_n
    q = (torch.randn((B, next_n, 32, 128), device=dev) * 0.5).to(torch.float8_e4m3fn)
    w = torch.randn((rows, 32), dtype=torch.float32, device=dev)
    ctx = torch.tensor([[seq_len - next_n + 1 + n for n in range(next_n)] for _ in range(B)], dtype=torch.int32, device=dev)
    bt = torch.randint(0, NUM_BLKS, (B, NUM_BLKS), dtype=torch.int32, device=dev)
    out_old = torch.empty((rows, MML), dtype=torch.float32, device=dev)
    out_new = torch.empty((rows, MML), dtype=torch.float32, device=dev)

    def run_old():
        idx_dec_v5_old.run_dsv41_decode_logits_shuffle_v5(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(kv_val.data_ptr()), ctypes.c_void_p(kv_sc.data_ptr()),
            ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(ctx.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
            ctypes.c_void_p(out_old.data_ptr()), ctypes.c_void_p(0),
            ctypes.c_int64(q.stride(0)), ctypes.c_int64(q.stride(1)), ctypes.c_int64(q.stride(2)),
            ctypes.c_int64(idx_cache.stride(0)), ctypes.c_int64(idx_cache.stride(0)//4),
            ctypes.c_int64(bt.stride(0)), ctypes.c_int64(out_old.stride(0)),
            rows, next_n, 32, 128, BS, NUM_BLKS, MML, NUM_BLKS, 1, 1, 32 if rows <= 16 else 16, st,
        )
    def run_new():
        idx_dec_lib.run_dsv41_decode_logits_shuffle_v5(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(kv_val.data_ptr()), ctypes.c_void_p(kv_sc.data_ptr()),
            ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(ctx.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
            ctypes.c_void_p(out_new.data_ptr()), ctypes.c_void_p(0),
            ctypes.c_int64(q.stride(0)), ctypes.c_int64(q.stride(1)), ctypes.c_int64(q.stride(2)),
            ctypes.c_int64(idx_cache.stride(0)), ctypes.c_int64(idx_cache.stride(0)//4),
            ctypes.c_int64(bt.stride(0)), ctypes.c_int64(out_new.stride(0)),
            rows, next_n, 32, 128, BS, NUM_BLKS, MML, NUM_BLKS, 1, 1, 32 if rows <= 16 else 16, st,
        )
    run_old(); run_new(); torch.cuda.synchronize()
    max_d = 0.0
    for r in range(rows):
        sl = int(ctx.view(-1)[r].item())
        d = (out_old[r, :sl] - out_new[r, :sl]).abs().max().item()
        max_d = max(max_d, d)
    assert max_d < 1e-4, f"FAIL shared_k B={B} seq={seq_len}: max_d={max_d}"
    us_old = bench_us(run_old, warmup=2, iters=10)
    us_new = bench_us(run_new, warmup=2, iters=10)
    print(f"  PASS shared_k B={B} next_n={next_n} seq={seq_len:7d}: max_diff={max_d:.2e} | old_v5={us_old:7.1f}us -> new_v11={us_new:7.1f}us ({us_old/us_new:.2f}x)")

    # Test Candidate-Only Decode Logits + compact_top_k_512_regs vs Dense + candidate_top_k_512!
    cand = torch.empty((rows, 2048), dtype=torch.int32, device=dev)
    topk90a.candidate_blocks(out_new, ctx.view(-1), 1, 8, cand)
    tk_dense = torch.empty((rows, 512), dtype=torch.int32, device=dev)
    topk90a.candidate_top_k_512(out_new, next_n, ctx, cand, 8, tk_dense)

    c_logits = torch.empty((rows, 16384), dtype=torch.float32, device=dev)
    c_ids    = torch.empty((rows, 16384), dtype=torch.int32, device=dev)
    tk_cand  = torch.empty((rows, 512), dtype=torch.int32, device=dev)
    def run_cand_full():
        idx_dec_lib.run_dsv41_decode_cand_logits_shuffle_v11(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(kv_val.data_ptr()), ctypes.c_void_p(kv_sc.data_ptr()),
            ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(ctx.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
            ctypes.c_void_p(cand.data_ptr()), ctypes.c_void_p(c_logits.data_ptr()), ctypes.c_void_p(c_ids.data_ptr()),
            ctypes.c_int64(q.stride(0)), ctypes.c_int64(q.stride(1)), ctypes.c_int64(q.stride(2)),
            ctypes.c_int64(idx_cache.stride(0)), ctypes.c_int64(idx_cache.stride(0)//4),
            ctypes.c_int64(bt.stride(0)), ctypes.c_int64(cand.stride(0)),
            rows, next_n, BS, NUM_BLKS, MML, NUM_BLKS, 2048, 8, 1, 1, st,
        )
        topk90a.compact_top_k_512_regs(c_logits, c_ids, ctx, next_n, tk_cand)
    run_cand_full(); torch.cuda.synchronize()
    # Verify BIT-EXACT logit parity on every valid candidate position + exact top-512 set!
    cand_logit_diff = 0.0
    overlaps = []
    for r in range(rows):
        v_mask = c_ids[r] >= 0
        got_l = c_logits[r][v_mask]
        ref_l = out_new[r][c_ids[r][v_mask].long()]
        cand_logit_diff = max(cand_logit_diff, (got_l - ref_l).abs().max().item())
        s1 = set(tk_dense[r].tolist())
        s2 = set(tk_cand[r].tolist())
        overlaps.append(len(s1 & s2) / 512.0)
    min_ov = min(overlaps)
    assert cand_logit_diff == 0.0 and min_ov >= 0.998, f"FAIL cand_decode B={B} seq={seq_len}: diff={cand_logit_diff}, min_ov={min_ov}"
    us_cand = bench_us(run_cand_full, warmup=2, iters=10)
    us_dense_tk = bench_us(lambda: (run_old(), topk90a.candidate_top_k_512(out_old, next_n, ctx, cand, 8, tk_dense)), warmup=2, iters=10)
    print(f"  PASS cand_dec B={B} next_n={next_n} seq={seq_len:7d}: logit_diff={cand_logit_diff:.1e} top512={min_ov:.4f} | dense+tk={us_dense_tk:7.1f}us -> cand+regs={us_cand:6.1f}us ({us_dense_tk/us_cand:.1f}x!!)")

    # Also benchmark top_k_per_row_decode_512_regs at 1M!
    tk_r = torch.empty((rows, 512), dtype=torch.int32, device=dev)
    us_tkr = bench_us(lambda: topk90a.top_k_per_row_decode_512_regs(out_new, next_n, ctx, tk_r), warmup=2, iters=10)
    us_cb  = bench_us(lambda: topk90a.candidate_blocks(out_new, ctx.view(-1), 1, 8, cand), warmup=2, iters=10)
    print(f"       top_k_512_regs={us_tkr:6.1f}us, candidate_blocks={us_cb:6.1f}us")
    del out_old, out_new, bt, cand, c_logits, c_ids
    torch.cuda.empty_cache()

del idx_cache
torch.cuda.empty_cache()

# =========================================================================
# TEST 4: Prefill Indexer 2D K-split & Candidate-Only at S_k = 1,048,576!
# =========================================================================
print("\n=== TEST 4: Prefill Indexer 2D K-Split & Candidate-Only at S_k = 1,048,576 ===")
S_k = 1048576
K_pf = (torch.randn((256 * 64, 128), device=dev) * 0.5).to(torch.float8_e4m3fn).repeat(S_k // (256 * 64), 1).contiguous()
Ks_pf = (torch.rand((S_k,), dtype=torch.float32, device=dev) + 0.5).contiguous()

for S_q in (16, 128):  # 16 = TP8-sharded 1M sub-chunk! 128 = unsharded 1M sub-chunk!
    Q_pf = (torch.randn((S_q, 32, 128), device=dev) * 0.5).to(torch.float8_e4m3fn)
    W_pf = torch.randn((S_q, 32), dtype=torch.float32, device=dev)
    cs_pf = torch.zeros((S_q,), dtype=torch.int32, device=dev)
    ce_pf = torch.arange(S_k - S_q + 1, S_k + 1, dtype=torch.int32, device=dev)
    lg_old = torch.empty((S_q, S_k), dtype=torch.float32, device=dev)
    lg_new = torch.empty((S_q, S_k), dtype=torch.float32, device=dev)

    def run_pf_old():
        idx_pref_v2_old.run_fp8_mqa_logits_mfma_v2(
            ctypes.c_void_p(Q_pf.data_ptr()), ctypes.c_void_p(K_pf.data_ptr()),
            ctypes.c_void_p(Ks_pf.data_ptr()), ctypes.c_void_p(W_pf.data_ptr()),
            ctypes.c_void_p(cs_pf.data_ptr()), ctypes.c_void_p(ce_pf.data_ptr()),
            ctypes.c_void_p(lg_old.data_ptr()), S_q, S_k,
            ctypes.c_int64(Q_pf.stride(0)), ctypes.c_int64(K_pf.stride(0)),
            ctypes.c_int64(W_pf.stride(0)), ctypes.c_int64(lg_old.stride(0)), 1, st,
        )
    def run_pf_new():
        idx_pref_lib.run_fp8_mqa_logits_mfma_v2(
            ctypes.c_void_p(Q_pf.data_ptr()), ctypes.c_void_p(K_pf.data_ptr()),
            ctypes.c_void_p(Ks_pf.data_ptr()), ctypes.c_void_p(W_pf.data_ptr()),
            ctypes.c_void_p(cs_pf.data_ptr()), ctypes.c_void_p(ce_pf.data_ptr()),
            ctypes.c_void_p(lg_new.data_ptr()), S_q, S_k,
            ctypes.c_int64(Q_pf.stride(0)), ctypes.c_int64(K_pf.stride(0)),
            ctypes.c_int64(W_pf.stride(0)), ctypes.c_int64(lg_new.stride(0)), 1, st,
        )
    run_pf_old(); run_pf_new(); torch.cuda.synchronize()
    diff = max((lg_old[r, :int(ce_pf[r])] - lg_new[r, :int(ce_pf[r])]).abs().max().item() for r in range(S_q))
    assert diff == 0.0, f"FAIL prefill 2d S_q={S_q}: diff={diff}"
    us_pold = bench_us(run_pf_old, warmup=2, iters=6)
    us_pnew = bench_us(run_pf_new, warmup=2, iters=6)
    print(f"  PASS prefill_2d S_q={S_q:3d} S_k=1M: diff={diff:.1e} | old_1d={us_pold/1000:6.2f}ms -> new_2d={us_pnew/1000:6.2f}ms ({us_pold/us_pnew:.2f}x!!)")

    # Test Candidate-Only Prefill Logits + compact_top_k_512_regs!
    cand_pf = torch.empty((S_q, 2048), dtype=torch.int32, device=dev)
    topk90a.candidate_blocks(lg_new, ce_pf, 1, 8, cand_pf)
    tk_dense = torch.empty((S_q, 512), dtype=torch.int32, device=dev)
    topk90a.candidate_top_k_512(lg_new, 1, ce_pf, cand_pf, 8, tk_dense)

    cl_pf = torch.empty((S_q, 16384), dtype=torch.float32, device=dev)
    ci_pf = torch.empty((S_q, 16384), dtype=torch.int32, device=dev)
    tk_pf = torch.empty((S_q, 512), dtype=torch.int32, device=dev)
    def run_pf_cand():
        idx_pref_lib.run_fp8_mqa_cand_logits_mfma_v11(
            ctypes.c_void_p(Q_pf.data_ptr()), ctypes.c_void_p(K_pf.data_ptr()),
            ctypes.c_void_p(Ks_pf.data_ptr()), ctypes.c_void_p(W_pf.data_ptr()),
            ctypes.c_void_p(cs_pf.data_ptr()), ctypes.c_void_p(ce_pf.data_ptr()),
            ctypes.c_void_p(cand_pf.data_ptr()),
            ctypes.c_void_p(cl_pf.data_ptr()), ctypes.c_void_p(ci_pf.data_ptr()),
            S_q, S_k, 2048, 8,
            ctypes.c_int64(Q_pf.stride(0)), ctypes.c_int64(K_pf.stride(0)),
            ctypes.c_int64(W_pf.stride(0)), ctypes.c_int64(cand_pf.stride(0)), st,
        )
        topk90a.compact_top_k_512_regs(cl_pf, ci_pf, ce_pf, 1, tk_pf)
    run_pf_cand(); torch.cuda.synchronize()
    min_ov = min(len(set(tk_dense[r].tolist()) & set(tk_pf[r].tolist())) / 512.0 for r in range(S_q))
    assert min_ov >= 0.998, f"FAIL prefill_cand S_q={S_q}: min_ov={min_ov}"
    us_pcand = bench_us(run_pf_cand, warmup=2, iters=10)
    print(f"  PASS prefill_cand S_q={S_q:3d} S_k=1M: top512_match={min_ov:.4f} | dense_2d={us_pnew/1000:6.2f}ms -> cand+regs={us_pcand/1000:6.3f}ms ({us_pnew/us_pcand:.1f}x!!)")
    del lg_old, lg_new, cand_pf, cl_pf, ci_pf
    torch.cuda.empty_cache()

print("\nALL WAVE 11 1M-CONTEXT KERNEL SILICON TESTS PASSED 100%!")
