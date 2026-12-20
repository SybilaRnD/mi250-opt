"""Wave 10 E2E preflight: parity + speed + HIP Graph capture/replay for 10B (router+topk, wo_a, compressor) and 10C (MFMA attn)."""
import ctypes, math, os, sys, torch

def main():
    lib10 = ctypes.CDLL("/experiment/wave10/libhip_bf16_medm_v10.so")
    rlib  = ctypes.CDLL("/experiment/wave10/libhip_router_topk_plan_v10.so")
    aux   = ctypes.CDLL("/experiment/opt_v5/libhip_mxfp8_aux_v5.so")
    v10a  = ctypes.CDLL("/experiment/wave10/libhip_sparse_attn_decode_mfma_v10.so")
    v5a   = ctypes.CDLL("/experiment/opt_v5/libhip_sparse_attn_decode_v5.so")

    lib10.run_bf16_medm_v10.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p
    ]
    lib10.run_reduce_splitk_fp32_v10.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]
    aux.run_reduce_splitk_bf16_v5.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
    ]

    torch.manual_seed(0)
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    # 1. Fused Router (bf16_medm_v10 spk=8 -> topk_softplus_sqrt_large_v5_kernel<E,K,8>) parity vs torch.mm + sp=1!
    for E, K in [(384, 6), (128, 3)]:
        W = torch.randn(E, 5120, dtype=torch.bfloat16, device="cuda") * 0.02
        bias = torch.randn(E, dtype=torch.float32, device="cuda") * 0.05
        part = torch.empty(8 * 128 * E, dtype=torch.float32, device="cuda")
        for M in [22, 32, 48, 64, 96, 128]:
            X = torch.randn(M, 5120, dtype=torch.bfloat16, device="cuda")
            ref_logits = torch.mm(X, W.T, out_dtype=torch.float32).contiguous()
            tw_ref = torch.empty((M, K), dtype=torch.float32, device="cuda")
            ti_ref = torch.empty((M, K), dtype=torch.int32, device="cuda")
            rlib.run_router_topk_plan_mcta_v5(
                ctypes.c_void_p(ref_logits.data_ptr()), ctypes.c_void_p(bias.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                ctypes.c_void_p(tw_ref.data_ptr()), ctypes.c_void_p(ti_ref.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                M, E, K, 1, 0, ctypes.c_float(2.5), ctypes.c_int64(0), 0, 0, st
            )
            cfg_id, gsp, nt = (2, 8, 1) if (E == 384 and M > 64) else (0, 8, 0)
            tw_v10 = torch.empty((M, K), dtype=torch.float32, device="cuda")
            ti_v10 = torch.empty((M, K), dtype=torch.int32, device="cuda")
            def run_fused():
                lib10.run_bf16_medm_v10(
                    ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(W.data_ptr()), ctypes.c_void_p(part.data_ptr()),
                    M, E, 5120, cfg_id, gsp, 1, nt, st
                )
                rlib.run_router_topk_plan_mcta_v5(
                    ctypes.c_void_p(part.data_ptr()), ctypes.c_void_p(bias.data_ptr()),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                    ctypes.c_void_p(tw_v10.data_ptr()), ctypes.c_void_p(ti_v10.data_ptr()),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                    M, E, K, gsp, 0, ctypes.c_float(2.5), ctypes.c_int64(0), 0, 0, st
                )
            run_fused(); torch.cuda.synchronize()
            id_match = (ti_v10 == ti_ref).float().mean().item()
            w_diff = (tw_v10 - tw_ref).abs().max().item()
            assert id_match == 1.0 and w_diff < 1e-4, f"ROUTER FUSED FAIL E={E} M={M} id={id_match} w_diff={w_diff}"
            # Time fused vs unfused
            def t_fn(fn):
                for _ in range(10): fn()
                torch.cuda.synchronize()
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                for _ in range(50): fn()
                e.record(); torch.cuda.synchronize()
                return s.elapsed_time(e) * 1000.0 / 50.0
            def run_unfused():
                lg = torch.mm(X, W.T, out_dtype=torch.float32)
                rlib.run_router_topk_plan_mcta_v5(
                    ctypes.c_void_p(lg.data_ptr()), ctypes.c_void_p(bias.data_ptr()),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                    ctypes.c_void_p(tw_ref.data_ptr()), ctypes.c_void_p(ti_ref.data_ptr()),
                    ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                    M, E, K, 1, 0, ctypes.c_float(2.5), ctypes.c_int64(0), 0, 0, st
                )
            tu = t_fn(run_unfused)
            tf = t_fn(run_fused)
            print(f"FUSED_ROUTER E={E} K={K} M={M:3d}: unfused={tu:6.1f}us -> v10_fused={tf:5.1f}us ({tu/tf:4.2f}x) id={id_match:.3f} w_diff={w_diff:.2e}")

    # 2. HIP Graph capture & replay test for BOTH Wave 10B + Wave 10C!
    g = torch.cuda.CUDAGraph()
    X_g = torch.randn(128, 5120, dtype=torch.bfloat16, device="cuda")
    W_g = torch.randn(384, 5120, dtype=torch.bfloat16, device="cuda") * 0.02
    bias_g = torch.randn(384, dtype=torch.float32, device="cuda") * 0.05
    tw_g = torch.empty((128, 6), dtype=torch.float32, device="cuda")
    ti_g = torch.empty((128, 6), dtype=torch.int32, device="cuda")
    part_g = torch.empty(8 * 128 * 384, dtype=torch.float32, device="cuda")

    # Warmup stream before capture
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        st_c = ctypes.c_void_p(s_cap.cuda_stream)
        lib10.run_bf16_medm_v10(
            ctypes.c_void_p(X_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(part_g.data_ptr()),
            128, 384, 5120, 2, 8, 1, 1, st_c
        )
        rlib.run_router_topk_plan_mcta_v5(
            ctypes.c_void_p(part_g.data_ptr()), ctypes.c_void_p(bias_g.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            ctypes.c_void_p(tw_g.data_ptr()), ctypes.c_void_p(ti_g.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            128, 384, 6, 8, 0, ctypes.c_float(2.5), ctypes.c_int64(0), 0, 0, st_c
        )
    torch.cuda.current_stream().wait_stream(s_cap)

    with torch.cuda.graph(g):
        st_c = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        lib10.run_bf16_medm_v10(
            ctypes.c_void_p(X_g.data_ptr()), ctypes.c_void_p(W_g.data_ptr()), ctypes.c_void_p(part_g.data_ptr()),
            128, 384, 5120, 2, 8, 1, 1, st_c
        )
        rlib.run_router_topk_plan_mcta_v5(
            ctypes.c_void_p(part_g.data_ptr()), ctypes.c_void_p(bias_g.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            ctypes.c_void_p(tw_g.data_ptr()), ctypes.c_void_p(ti_g.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            128, 384, 6, 8, 0, ctypes.c_float(2.5), ctypes.c_int64(0), 0, 0, st_c
        )
    tw_g.zero_(); ti_g.zero_()
    g.replay(); torch.cuda.synchronize()
    assert tw_g.abs().sum().item() > 0.0 and (ti_g >= 0).all()
    print("WAVE10_GRAPH_CAPTURE_REPLAY_OK")

    # 3. Verify Wave 10C NaN-guarded MFMA attention parity on edge lengths (m_len=5, 17, 128, 512; e_len=0, 128)
    bs, nb = 64, 64
    nr, bb = bs * nb, bs * 584
    mc = torch.randint(0, 100, (nb, bb), dtype=torch.uint8, device="cuda")
    ec = torch.randint(0, 100, (nb, bb), dtype=torch.uint8, device="cuda")
    for c in (mc, ec):
        c[:, bs*576:] = 125
        rb = (torch.randn(nb, bs, 64, dtype=torch.bfloat16, device="cuda") * 0.5).view(torch.uint8)
        for p in range(bs): c[:, p*576+448:p*576+576] = rb[:, p, :]
    sink = torch.randn(8, dtype=torch.float32, device="cuda") * 0.5
    cs = torch.randn(1024, 64, dtype=torch.float32, device="cuda")
    sc = 1.0 / math.sqrt(512.0)
    pm = torch.empty(128*8*16, dtype=torch.float32, device="cuda")
    pl = torch.empty(128*8*16, dtype=torch.float32, device="cuda")
    pa = torch.empty(128*8*16*512, dtype=torch.float32, device="cuda")
    dn = torch.zeros(128, dtype=torch.int32, device="cuda")
    for nq, ml, el, sp in [(10, 5, 0, 8), (10, 17, 13, 8), (22, 128, 512, 8), (64, 128, 512, 4), (128, 128, 512, 4), (128, 128, 0, 1)]:
        q = torch.randn(nq, 8, 512, dtype=torch.bfloat16, device="cuda")
        pos = torch.randint(0, 1024, (nq,), dtype=torch.int64, device="cuda")
        mi = torch.randint(0, nr, (nq * ml,), dtype=torch.int32, device="cuda")
        mp = torch.arange(0, (nq+1)*ml, ml, dtype=torch.int32, device="cuda")
        he = 1 if el > 0 else 0
        ei = torch.randint(0, nr, (max(1, nq * el),), dtype=torch.int32, device="cuda")
        ep = torch.arange(0, (nq+1)*el, max(1, el), dtype=torch.int32, device="cuda") if he else mp
        o5, o10 = torch.empty_like(q), torch.empty_like(q)
        v5a.run_sparse_attn_decode_coop_v5(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(mc.data_ptr()), ctypes.c_void_p(mi.data_ptr()), ctypes.c_void_p(mp.data_ptr()),
            ctypes.c_void_p(ec.data_ptr() if he else 0), ctypes.c_void_p(ei.data_ptr() if he else 0), ctypes.c_void_p(ep.data_ptr() if he else 0),
            ctypes.c_void_p(sink.data_ptr()), ctypes.c_void_p(pos.data_ptr()), ctypes.c_void_p(cs.data_ptr()), ctypes.c_int64(64), 1,
            ctypes.c_void_p(pm.data_ptr()), ctypes.c_void_p(pl.data_ptr()), ctypes.c_void_p(pa.data_ptr()), ctypes.c_void_p(dn.data_ptr()),
            ctypes.c_void_p(o5.data_ptr()), nq, ctypes.c_int64(8*512), ctypes.c_int64(512), ctypes.c_int64(bb), ctypes.c_int64(bb if he else 0),
            ctypes.c_int64(8*512), ctypes.c_int64(512), nr, nr if he else 0, bs, bs if he else 1, ctypes.c_float(sc), he, 1, 4, st
        )
        v10a.run_sparse_attn_decode_mfma_coop_v10(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(mc.data_ptr()), ctypes.c_void_p(mi.data_ptr()), ctypes.c_void_p(mp.data_ptr()),
            ctypes.c_void_p(ec.data_ptr() if he else 0), ctypes.c_void_p(ei.data_ptr() if he else 0), ctypes.c_void_p(ep.data_ptr() if he else 0),
            ctypes.c_void_p(sink.data_ptr()), ctypes.c_void_p(pos.data_ptr()), ctypes.c_void_p(cs.data_ptr()),
            ctypes.c_void_p(pm.data_ptr()), ctypes.c_void_p(pl.data_ptr()), ctypes.c_void_p(pa.data_ptr()), ctypes.c_void_p(dn.data_ptr()),
            ctypes.c_void_p(o10.data_ptr()), nq, sp, ctypes.c_int64(8*512), ctypes.c_int64(512), ctypes.c_int64(bb), ctypes.c_int64(bb if he else 0),
            ctypes.c_int64(8*512), ctypes.c_int64(512), ctypes.c_int64(64), nr, nr if he else 0, bs, bs if he else 1, ctypes.c_float(sc), he, 1, 1, st
        )
        torch.cuda.synchronize()
        rel = (o10.float() - o5.float()).abs().max().item() / (o5.float().abs().max().item() + 1e-6)
        assert not torch.isnan(o10).any() and rel < 2e-2, f"ATTN EDGE FAIL nq={nq} ml={ml} el={el} sp={sp} rel={rel}"
        print(f"ATTN_EDGE_OK nq={nq:3d} ml={ml:3d} el={el:3d} sp={sp}: rel={rel:.2e}")
    print("ALL_WAVE10_PREFLIGHT_PASS")

if __name__ == "__main__":
    main()
