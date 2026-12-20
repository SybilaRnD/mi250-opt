#!/usr/bin/env python3
"""20-second 8-GPU stress test of EVERY previously untested Wave 12 / 12B kernel:
  1. xgmi_pair_push_q + xgmi_pair_finish_o (used ONLY on even sq>=2048 -> 131K-1M!)
  2. xgmi_ar_duallink_v8 + xgmi_ar_rabenseifner_v8 (used at B4/B8/B16!)
  3. xgmi_ar_mhc_fused_v5 + xgmi_ar_mhc_fused_duallink_v8 (used every decode layer!)
  4. Patch #1 (16h paged prefill) + Patch #4a (cp_gather) + Patch #4b (paged cand)
     with REAL BLHNC packed non-contiguous stride(0)=151488 AND odd/non-aligned lengths!
"""
import ctypes
import os
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world, err_q):
    torch.cuda.set_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29611"
    dist.init_process_group("gloo", rank=rank, world_size=world)
    sys.path.insert(0, "/experiment/opt_v5_w12_full")
    os.environ["VLLM_DSV41_XGMI_AR_SO"] = "/experiment/opt_v5_w12_full/libxgmi_ar_v5.so"
    os.environ["VLLM_DSV41_HIP_PREFILL_PAGED_SO"] = "/experiment/opt_v5_w12_full/libhip_sparse_attn_prefill_paged_v11.so"
    os.environ["VLLM_DSV41_HIP_PREFILL_16H_SO"] = "/experiment/opt_v5_w12_full/libhip_sparse_attn_prefill_16h_v4.so"
    import xgmi_custom_ar as xca
    comm = xca.XgmiCustomAllreduce(dist.group.WORLD, torch.device(f"cuda:{rank}"))
    assert not comm.disabled and comm.pair_ready, f"rank {rank}: disabled={comm.disabled} pair={comm.pair_ready}"

    lib = comm._lib
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    # TEST 1: pair_prefill_16h_paged with REAL BLHNC stride(0)=151488 & sq=16384!
    p11 = ctypes.CDLL("/experiment/opt_v5/libhip_sparse_attn_prefill_paged_v11.so")
    p12 = ctypes.CDLL("/experiment/opt_v5_w12_full/libhip_sparse_attn_prefill_paged_v11.so")
    torch.manual_seed(777 + rank)
    sq = 4096
    n_blks = 256
    bs = 64
    # Simulate real BLHNC superpage stride=151488!
    super_buf = torch.randint(0, 120, (n_blks, 151488), dtype=torch.uint8, device="cuda")
    swa_kv = super_buf[:, : bs * 584].view(n_blks, bs, 584)
    comp_kv = super_buf[:, bs * 584 : 2 * bs * 584].view(n_blks, bs, 584)
    # Realistic E8M0 scales
    super_buf[:, bs * 576 : bs * 584] = torch.randint(122, 128, (n_blks, bs * 8), dtype=torch.uint8, device="cuda")
    super_buf[:, bs * 584 + bs * 576 : 2 * bs * 584] = torch.randint(122, 128, (n_blks, bs * 8), dtype=torch.uint8, device="cuda")

    # Shared KV/indices across pair (r, r^1)
    pair_seed = 900 + (rank // 2)
    g = torch.Generator(device="cuda").manual_seed(pair_seed)
    s_idx = torch.randint(0, n_blks * bs, (sq, 128), dtype=torch.int32, device="cuda", generator=g)
    s_len = torch.randint(1, 129, (sq,), dtype=torch.int32, device="cuda", generator=g)
    c_idx = torch.randint(0, n_blks * bs, (sq, 512), dtype=torch.int32, device="cuda", generator=g)
    c_len = torch.randint(0, 513, (sq,), dtype=torch.int32, device="cuda", generator=g)
    pos = torch.arange(100000, 100000 + sq, dtype=torch.int64, device="cuda")
    cs = torch.randn((100000 + sq + 16, 64), dtype=torch.float32, device="cuda", generator=g) * 0.5
    # Same KV content across pair
    g2 = torch.Generator(device="cuda").manual_seed(pair_seed + 10)
    super_buf.copy_(torch.randint(0, 120, (n_blks, 151488), dtype=torch.uint8, device="cuda", generator=g2))
    super_buf[:, bs * 576 : bs * 584] = 126
    super_buf[:, bs * 584 + bs * 576 : 2 * bs * 584] = 126

    pair_max_diff = 0.0
    for it in range(25):
        q = torch.randn((sq, 8, 512), dtype=torch.bfloat16, device="cuda") * 0.2
        sink = torch.randn((8,), dtype=torch.float32, device="cuda") * 0.1
        out_pair = torch.empty_like(q)
        ok, _ = comm.pair_prefill_16h_paged(
            q, swa_kv, s_idx, s_len, comp_kv, c_idx, c_len,
            sink, pos, cs, out_pair, 512.0 ** -0.5,
        )
        assert ok
        # Reference: Wave 11B 8h unpaired on THIS rank's exact q, sink!
        out_ref = torch.empty_like(q)
        p11.run_sparse_attn_prefill_paged_8h_v11(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(swa_kv.data_ptr()), ctypes.c_void_p(s_idx.data_ptr()), ctypes.c_void_p(s_len.data_ptr()),
            ctypes.c_void_p(comp_kv.data_ptr()), ctypes.c_void_p(c_idx.data_ptr()), ctypes.c_void_p(c_len.data_ptr()),
            ctypes.c_void_p(sink.data_ptr()), ctypes.c_void_p(pos.data_ptr()), ctypes.c_void_p(cs.data_ptr()),
            ctypes.c_int64(cs.stride(0)), ctypes.c_void_p(out_ref.data_ptr()),
            sq, n_blks * bs, n_blks * bs, bs, bs, 512,
            ctypes.c_int64(q.stride(0)), ctypes.c_int64(q.stride(1)),
            ctypes.c_int64(swa_kv.stride(0)), ctypes.c_int64(comp_kv.stride(0)),
            ctypes.c_int64(s_idx.stride(0)), ctypes.c_int64(c_idx.stride(0)),
            ctypes.c_int64(out_ref.stride(0)), ctypes.c_int64(out_ref.stride(1)),
            ctypes.c_float(512.0 ** -0.5), 1, 1, 1, st,
        )
        torch.cuda.synchronize()
        d = (out_pair.float() - out_ref.float()).abs().max().item()
        if d > pair_max_diff:
            pair_max_diff = d

    # TEST 2: Dual-link AR (T=32 -> n=163840) & Rabenseifner AR (T=96 -> n=491520) across 100 wraps!
    dl_errs = 0
    rb_errs = 0
    for it in range(100):
        # Dual-link
        x = torch.full((32, 5120), float((rank + 1) * ((it % 7) + 1)) * 0.125, dtype=torch.bfloat16, device="cuda")
        y = comm.all_reduce(x)
        exp_val = sum(float((r + 1) * ((it % 7) + 1)) * 0.125 for r in range(8))
        if (y.float() - exp_val).abs().max().item() > 0.05:
            dl_errs += 1
        # Rabenseifner
        x2 = torch.full((96, 5120), float((rank + 1) * ((it % 5) + 1)) * 0.125, dtype=torch.bfloat16, device="cuda")
        y2 = comm.all_reduce(x2)
        exp2 = sum(float((r + 1) * ((it % 5) + 1)) * 0.125 for r in range(8))
        if (y2.float() - exp2).abs().max().item() > 0.05:
            rb_errs += 1

    # TEST 3: Fused AR + mHC (mode 0 duallink & mode 1 v5/duallink) across 100 wraps!
    mhc_errs = 0
    for it in range(100):
        T = 11 if (it % 2 == 0) else 16
        in_bf = torch.full((T, 5120), float((rank + 1) * ((it % 5) + 1)) * 0.0625, dtype=torch.bfloat16, device="cuda")
        res = torch.ones((T, 4, 5120), dtype=torch.bfloat16, device="cuda") * 0.5
        pm = torch.full((T, 4), 0.25, dtype=torch.float32, device="cuda")
        cm = torch.full((T, 16), 0.25, dtype=torch.float32, device="cuda")
        pr = torch.full((T, 4), 0.25, dtype=torch.float32, device="cuda")
        nw = torch.ones((5120,), dtype=torch.bfloat16, device="cuda")
        ro, o = comm.all_reduce_mhc_fused(in_bf, res, pm, cm, pr, nw, 1e-6)
        torch.cuda.synchronize()
        exp_sum = sum(float((r + 1) * ((it % 5) + 1)) * 0.0625 for r in range(8))
        exp_res = 0.25 * exp_sum + 4 * 0.25 * 0.5
        if (ro.float() - exp_res).abs().max().item() > 0.05 or (o.float() - 1.0).abs().max().item() > 0.05:
            mhc_errs += 1

    # TEST 4: Non-contiguous BLHNC cp_gather + paged_cand_prefill (rank 0)
    cg_ok = True
    pc_diff = 0.0
    if rank == 0:
        lib_m12 = ctypes.CDLL("/experiment/opt_v5_w12_full/libhip_fp8_mqa_logits_v2.so")
        # BLHNC packed stride=151488, slice for indexer = 64*132 = 8448 bytes at offset 120000!
        idx_k = super_buf[:, 120000 : 120000 + 64 * 132].view(n_blks, 64, 132)
        k_flat = idx_k.view(n_blks, -1)
        kv_val = k_flat[:, : 64 * 128].view(torch.float8_e4m3fn)
        kv_sc = k_flat[:, 64 * 128 :].view(torch.float32)
        kv_sc.uniform_(0.1, 2.0)
        n_tok = n_blks * 64 - 19  # non-64-aligned!
        bt = torch.randperm(n_blks, dtype=torch.int32, device="cuda").unsqueeze(0).contiguous()
        cu = torch.tensor([0, n_tok], dtype=torch.int32, device="cuda")
        t2s = torch.zeros((n_tok,), dtype=torch.int32, device="cuda")
        dst_k_h = torch.empty((n_tok, 128), dtype=torch.float8_e4m3fn, device="cuda")
        dst_s_h = torch.empty((n_tok,), dtype=torch.float32, device="cuda")
        lib_m12.run_cp_gather_indexer_k_v12(
            ctypes.c_void_p(kv_val.data_ptr()), ctypes.c_void_p(kv_sc.data_ptr()),
            ctypes.c_void_p(dst_k_h.data_ptr()), ctypes.c_void_p(dst_s_h.data_ptr()),
            ctypes.c_void_p(bt.data_ptr()), ctypes.c_void_p(cu.data_ptr()), ctypes.c_void_p(t2s.data_ptr()),
            ctypes.c_int64(kv_val.stride(0)), ctypes.c_int64(kv_sc.stride(0)), ctypes.c_int64(bt.stride(0)),
            n_tok, 1, 64, n_blks, n_blks, 1, st,
        )
        # Reference via Triton
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import cp_gather_indexer_k_quant_cache_triton
        os.environ["VLLM_DSV41_HIP_CP_GATHER"] = "0"
        dst_k_t = torch.empty_like(dst_k_h)
        dst_s_t = torch.empty((n_tok, 4), dtype=torch.uint8, device="cuda")
        cp_gather_indexer_k_quant_cache_triton(idx_k, dst_k_t, dst_s_t, bt, cu, t2s)
        torch.cuda.synchronize()
        cg_ok = bool(torch.equal(dst_k_h.view(torch.uint8), dst_k_t.view(torch.uint8)) and
                     torch.equal(dst_s_h.view(torch.uint8).view(n_tok, 4), dst_s_t))

        # Test paged_cand_prefill with BLHNC stride=151488!
        q_pf = (torch.randn((32, 32, 128), dtype=torch.float32, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        w_pf = torch.randn((32, 32), dtype=torch.float32, device="cuda") * 0.2
        cs_pf = torch.zeros((32,), dtype=torch.int32, device="cuda")
        ce_pf = torch.full((32,), n_tok, dtype=torch.int32, device="cuda")
        cands_pf = torch.randint(0, n_tok // 8, (32, 512), dtype=torch.int32, device="cuda")
        cl_g = torch.empty((32, 4096), dtype=torch.float32, device="cuda")
        ci_g = torch.empty((32, 4096), dtype=torch.int32, device="cuda")
        cl_p = torch.empty_like(cl_g); ci_p = torch.empty_like(ci_g)
        lib_m12.run_fp8_mqa_cand_logits_mfma_v11(
            ctypes.c_void_p(q_pf.data_ptr()), ctypes.c_void_p(dst_k_t.data_ptr()),
            ctypes.c_void_p(dst_s_t.view(torch.float32).data_ptr()), ctypes.c_void_p(w_pf.data_ptr()),
            ctypes.c_void_p(cs_pf.data_ptr()), ctypes.c_void_p(ce_pf.data_ptr()), ctypes.c_void_p(cands_pf.data_ptr()),
            ctypes.c_void_p(cl_g.data_ptr()), ctypes.c_void_p(ci_g.data_ptr()),
            32, n_tok, 512, 8, ctypes.c_int64(q_pf.stride(0)), ctypes.c_int64(dst_k_t.stride(0)),
            ctypes.c_int64(w_pf.stride(0)), ctypes.c_int64(cands_pf.stride(0)), st,
        )
        lib_m12.run_fp8_mqa_cand_logits_paged_prefill_v12(
            ctypes.c_void_p(q_pf.data_ptr()), ctypes.c_void_p(kv_val.data_ptr()), ctypes.c_void_p(kv_sc.data_ptr()),
            ctypes.c_void_p(w_pf.data_ptr()), ctypes.c_void_p(cs_pf.data_ptr()), ctypes.c_void_p(ce_pf.data_ptr()),
            ctypes.c_void_p(cands_pf.data_ptr()), ctypes.c_void_p(bt.data_ptr()), ctypes.c_void_p(cu.data_ptr()),
            ctypes.c_void_p(t2s.data_ptr()), ctypes.c_void_p(cl_p.data_ptr()), ctypes.c_void_p(ci_p.data_ptr()),
            32, n_tok, 1, 64, n_blks, n_blks, 512, 8, 1,
            ctypes.c_int64(q_pf.stride(0)), ctypes.c_int64(kv_val.stride(0)), ctypes.c_int64(kv_sc.stride(0)),
            ctypes.c_int64(w_pf.stride(0)), ctypes.c_int64(cands_pf.stride(0)), ctypes.c_int64(bt.stride(0)), st,
        )
        torch.cuda.synchronize()
        pc_diff = (cl_g - cl_p).abs().max().item()
        if not torch.equal(ci_g, ci_p):
            pc_diff = 999.0

    err_q.put((rank, pair_max_diff, dl_errs, rb_errs, mhc_errs, cg_ok, pc_diff))
    dist.destroy_process_group()


def main():
    mp.set_start_method("spawn", force=True)
    q = mp.Queue()
    mp.spawn(worker, args=(8, q), nprocs=8, join=True)
    res = sorted([q.get() for _ in range(8)])
    for r, pm, dl, rb, mhc, cg, pc in res:
        print(f"rank={r}: pair_16h_blhnc_maxdiff={pm:.6f} dl_err={dl} rb_err={rb} mhc_err={mhc} blhnc_cg_ok={cg} blhnc_pc_diff={pc:.2e}")


if __name__ == "__main__":
    main()
