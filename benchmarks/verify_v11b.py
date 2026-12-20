#!/usr/bin/env python3
"""Silicon verification + speed benchmark for Wave 11B kernels on MI250 (gfx90a):
  1. Flattening-aware 8-row Shared-K decode indexer (next_n=1 AND next_n>1, mixed B8/B16 + C1 1M!)
  2. 16-row Shared-K 2D prefill FP8 MQA logits (S_q=34, 128, 136, 256 at S_k=500K & 1M!)
  3. dsv41_topk90a.top_k_per_row_decode_512_regs vs _C.top_k_per_row_prefill (with pad rows & non-div4 S_k!)
"""
import ctypes, importlib.util, time, torch
import vllm._custom_ops as vllm_ops  # registers torch.ops._C.top_k_per_row_prefill

def bench_us(fn, warmup=3, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters

def load_topk90a():
    spec = importlib.util.spec_from_file_location("dsv41_topk90a", "/experiment/opt_v5/dsv41_topk90a.so")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_decode_shared_k_flat():
    print("\n=== 1. DECODE SHARED-K FLAT V11B (8 Q-rows/CTA, next_n=1 flattened!) ===")
    lib_old = ctypes.CDLL("/experiment/opt_v5/libhip_indexer_decode_v5.so")
    lib_new = ctypes.CDLL("/tmp/w11b_build/libhip_indexer_decode_v11b.so")
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    bs = 64
    num_blocks = 16384 + 512  # > 1M tokens!
    max_model_len = 1048576
    kv_cache = torch.randint(0, 255, (num_blocks, bs, 1, 132), dtype=torch.uint8, device="cuda")
    # Make scales realistic positive floats (unique per token)
    vals = kv_cache[:, :, 0, :128]
    scs = kv_cache[:, :, 0, 128:132].view(torch.float32)
    scs.copy_(torch.rand_like(scs) * 0.5 + 0.1)

    # Test cases:
    # A) Flattened C1 active_k=5 (rows=5, next_n=1, same block_table for all 5 rows, S_k=1M)
    # B) Flattened C1 active_k=11 (rows=11, next_n=1, same block_table for all 11 rows, S_k=1M)
    # C) Flattened MIXED B4 (rows=21: req0=5, req1=7, req2=3, req3=6 with DIFFERENT block_tables + shared prefix!)
    # D) Non-flattened B1 next_n=11 (rows=11, next_n=11)
    cases = [
        ("C1_flat_k5_1M",   5,  1, [5],            [999900]),
        ("C1_flat_k11_1M", 11,  1, [11],           [1040000]),
        ("C1_flat_k11_500K",11, 1, [11],           [500000]),
        ("B4_mixed_flat",  21,  1, [5, 7, 3, 6],   [262144, 131072, 200000, 65536]),
        ("B8_flat_k6_128K",48,  1, [6]*8,          [131072]*8),
        ("C1_native_n11",  11, 11, [11],           [1000000]),
    ]
    for name, rows, next_n, req_lens, req_seqlens in cases:
        B = rows // next_n
        q_fp8 = torch.randn((B, next_n, 32, 128), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
        w = torch.randn((rows, 32), device="cuda", dtype=torch.float32)
        max_blks = max_model_len // bs
        bt = torch.zeros((B, max_blks), dtype=torch.int32, device="cuda")
        ctx = torch.zeros((rows,), dtype=torch.int32, device="cuda")
        if next_n == 1:
            row_idx = 0
            for ri, (rk, rsl) in enumerate(zip(req_lens, req_seqlens)):
                # Random permutation of pages for this request (with shared first 16 blocks to test prefix cache!)
                req_bt = torch.randint(0, num_blocks, (max_blks,), dtype=torch.int32, device="cuda")
                req_bt[:16] = torch.arange(16, dtype=torch.int32, device="cuda")
                for k in range(rk):
                    bt[row_idx].copy_(req_bt)
                    ctx[row_idx] = rsl - rk + k + 1
                    row_idx += 1
        else:
            req_bt = torch.randint(0, num_blocks, (max_blks,), dtype=torch.int32, device="cuda")
            bt[0].copy_(req_bt)
            for k in range(next_n):
                ctx[k] = req_seqlens[0] - next_n + k + 1

        out_ref = torch.full((rows, max_model_len), -1e9, dtype=torch.float32, device="cuda")
        out_new = torch.full((rows, max_model_len), -1e9, dtype=torch.float32, device="cuda")
        gkv = 32 if rows <= 16 else 16

        def call(lib, out):
            lib.run_dsv41_decode_logits_shuffle_v5(
                ctypes.c_void_p(q_fp8.data_ptr()), ctypes.c_void_p(vals.data_ptr()),
                ctypes.c_void_p(scs.data_ptr()), ctypes.c_void_p(w.data_ptr()),
                ctypes.c_void_p(ctx.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
                ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(0),
                ctypes.c_int64(q_fp8.stride(0)), ctypes.c_int64(q_fp8.stride(1)), ctypes.c_int64(q_fp8.stride(2)),
                ctypes.c_int64(kv_cache.stride(0)), ctypes.c_int64(kv_cache.stride(0) // 4),
                ctypes.c_int64(bt.stride(0)), ctypes.c_int64(out.stride(0)),
                int(rows), int(next_n), 32, 128, int(bs), int(bt.shape[1]), int(max_model_len), int(num_blocks),
                1, 1, int(gkv), st,
            )

        call(lib_old, out_ref)
        call(lib_new, out_new)
        torch.cuda.synchronize()

        max_diff = 0.0
        for r in range(rows):
            sl = int(ctx[r].item())
            d = (out_ref[r, :sl] - out_new[r, :sl]).abs().max().item()
            if d > max_diff:
                max_diff = d
        us_old = bench_us(lambda: call(lib_old, out_ref), warmup=2, iters=8)
        us_new = bench_us(lambda: call(lib_new, out_new), warmup=2, iters=8)
        ok = max_diff == 0.0
        print(f"  {name:18s}: diff={max_diff:.2e} [{'PASS' if ok else 'FAIL'}] | old={us_old:7.1f} us -> new={us_new:7.1f} us ({us_old/us_new:.2f}x!)")
        assert ok, f"Mismatch on {name}: {max_diff}"

def test_prefill_mqa_16q_and_topk():
    print("\n=== 2. PREFILL MQA 16-ROW SHARED-K V11B + TOPK90A ===")
    lib_old = ctypes.CDLL("/experiment/opt_v5/libhip_fp8_mqa_logits_v2.so")
    lib_new = ctypes.CDLL("/tmp/w11b_build/libhip_fp8_mqa_logits_v11b.so")
    topk90a = load_topk90a()
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    for S_q, S_k in [(34, 497891), (136, 497891), (128, 995781), (256, 497891), (16, 497891), (2048, 8192)]:
        Q = torch.randn((S_q, 32, 128), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
        K = torch.randn((S_k, 128), device="cuda", dtype=torch.float16).to(torch.float8_e4m3fn)
        ksc = torch.rand((S_k,), device="cuda", dtype=torch.float32) * 0.5 + 0.1
        W = torch.randn((S_q, 32), device="cuda", dtype=torch.float32)
        cs = torch.zeros((S_q,), dtype=torch.int32, device="cuda")
        # Causal ends near S_k, plus last 2 rows = 0 (padding test!)
        ce = torch.arange(S_k - S_q + 1, S_k + 1, dtype=torch.int32, device="cuda").clamp(max=S_k)
        if S_q >= 34:
            ce[-2:] = 0

        S_k_pad = (S_k + 3) & ~3
        out_ref_buf = torch.full((S_q, S_k_pad), float("-inf"), dtype=torch.float32, device="cuda")
        out_new_buf = torch.full((S_q, S_k_pad), float("-inf"), dtype=torch.float32, device="cuda")
        out_ref = out_ref_buf[:, :S_k]
        out_new = out_new_buf[:, :S_k]

        def call(lib, out):
            lib.run_fp8_mqa_logits_mfma_v2(
                ctypes.c_void_p(Q.data_ptr()), ctypes.c_void_p(K.data_ptr()),
                ctypes.c_void_p(ksc.data_ptr()), ctypes.c_void_p(W.data_ptr()),
                ctypes.c_void_p(cs.data_ptr()), ctypes.c_void_p(ce.data_ptr()),
                ctypes.c_void_p(out.data_ptr()), int(S_q), int(S_k),
                ctypes.c_int64(Q.stride(0)), ctypes.c_int64(K.stride(0)),
                ctypes.c_int64(W.stride(0)), ctypes.c_int64(out.stride(0)), 1, st,
            )

        call(lib_old, out_ref)
        call(lib_new, out_new)
        torch.cuda.synchronize()

        max_diff = 0.0
        for r in range(S_q):
            en = int(ce[r].item())
            if en > 0:
                d = (out_ref[r, :en] - out_new[r, :en]).abs().max().item()
                if d > max_diff:
                    max_diff = d
        us_old = bench_us(lambda: call(lib_old, out_ref), warmup=2, iters=8)
        us_new = bench_us(lambda: call(lib_new, out_new), warmup=2, iters=8)
        ok = max_diff < 1e-4
        print(f"  S_q={S_q:4d}, S_k={S_k:7d}: diff={max_diff:.2e} [{'PASS' if ok else 'FAIL'}] | old={us_old:8.1f} us -> new={us_new:8.1f} us ({us_old/us_new:.2f}x!)")
        assert ok, f"MQA mismatch on {(S_q, S_k)}: {max_diff}"

        # Also verify top_k_per_row_decode_512_regs vs _C.top_k_per_row_prefill on padded S_k!
        if S_k <= 1048576 and S_q in (34, 136, 128):
            tk_ref = torch.full((S_q, 512), -1, dtype=torch.int32, device="cuda")
            tk_new = torch.full((S_q, 512), -1, dtype=torch.int32, device="cuda")
            torch.ops._C.top_k_per_row_prefill(out_new, cs, ce, tk_ref, S_q, out_new.stride(0), out_new.stride(1), 512)
            topk90a.top_k_per_row_decode_512_regs(out_new, 1, ce.unsqueeze(-1), tk_new)
            torch.cuda.synchronize()
            # Compare sets per row
            min_ov = 1.0
            for r in range(S_q):
                s1 = set(tk_ref[r].tolist())
                s2 = set(tk_new[r].tolist())
                if ce[r].item() == 0:
                    assert s1 == {-1} and s2 == {-1}, f"Zero-len row mismatch: {s1} vs {s2}"
                else:
                    ov = len(s1 & s2) / 512.0
                    min_ov = min(min_ov, ov)
            us_tk_old = bench_us(lambda: torch.ops._C.top_k_per_row_prefill(out_new, cs, ce, tk_ref, S_q, out_new.stride(0), out_new.stride(1), 512), warmup=2, iters=8)
            us_tk_new = bench_us(lambda: topk90a.top_k_per_row_decode_512_regs(out_new, 1, ce.unsqueeze(-1), tk_new), warmup=2, iters=8)
            print(f"    -> TopK512 (S_q={S_q}, S_k={S_k}): overlap={min_ov:.4f} | _C={us_tk_old:6.1f} us -> topk90a={us_tk_new:6.1f} us ({us_tk_old/us_tk_new:.2f}x!)")
            assert min_ov >= 0.996

if __name__ == "__main__":
    test_decode_shared_k_flat()
    test_prefill_mqa_16q_and_topk()
    print("\nALL WAVE 11B SILICON TESTS PASSED 100%!")
