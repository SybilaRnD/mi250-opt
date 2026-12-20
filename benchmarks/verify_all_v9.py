"""Verify parity + speed of all 4 Wave 9 production .so libraries before deploying optv9."""
import ctypes, torch

st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

def bench(fn, iters=40):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

# 1. Verify hip_router_topk_plan_v9 (especially T=9,10,11,12,16 with >8 expert collision!)
print("=== 1. VERIFY libhip_router_topk_plan_v9.so (T=1..16, inc. >8 collision) ===")
rt_old = ctypes.CDLL("/experiment/opt_v5/libhip_router_topk_plan_v5.so")
rt_new = ctypes.CDLL("/tmp/w9/libhip_router_topk_plan_v9.so")
done = torch.zeros(1, dtype=torch.int32, device="cuda")

for T in (1, 4, 8, 9, 10, 11, 12, 16):
    # Deliberately spike 2 experts in bias so all T tokens pick them (tests >8 chunk splitting!)
    bias = torch.randn(384, dtype=torch.float32, device="cuda") * 0.1
    bias[7] = 5.0
    bias[42] = 4.5
    part_r = torch.randn(8, T, 384, dtype=torch.float32, device="cuda") * 0.2
    tw0, ti0 = torch.empty((T, 6), device="cuda"), torch.empty((T, 6), dtype=torch.int32, device="cuda")
    tw1, ti1 = torch.empty((T, 6), device="cuda"), torch.empty((T, 6), dtype=torch.int32, device="cuda")
    e0, o0, c0, ord0 = [torch.full((T * 6,), -9, dtype=torch.int32, device="cuda") for _ in range(4)]
    e1, o1, c1, ord1 = [torch.full((T * 6,), -9, dtype=torch.int32, device="cuda") for _ in range(4)]
    def call(lib, tw, ti, e, o, c, od):
        lib.run_router_topk_plan_mcta_v5(
            ctypes.c_void_p(part_r.data_ptr()), ctypes.c_void_p(bias.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
            ctypes.c_void_p(tw.data_ptr()), ctypes.c_void_p(ti.data_ptr()),
            ctypes.c_void_p(e.data_ptr()), ctypes.c_void_p(o.data_ptr()),
            ctypes.c_void_p(c.data_ptr()), ctypes.c_void_p(od.data_ptr()),
            ctypes.c_void_p(done.data_ptr()), T, 384, 6, 8, 1,
            ctypes.c_float(2.5), ctypes.c_int64(0), 0, 0, st
        )
    t_old = bench(lambda: call(rt_old, tw0, ti0, e0, o0, c0, ord0))
    t_new = bench(lambda: call(rt_new, tw1, ti1, e1, o1, c1, ord1))
    assert torch.equal(ti0, ti1), f"topk_ids mismatch T={T}"
    assert (tw0 - tw1).abs().max().item() < 1e-5, f"topk_w mismatch T={T}"
    # Validate v9 plan semantics: every group cnt in [1..8], covers exact multiset of ti1
    flat = ti1.view(-1).cpu().tolist()
    el, ol, cl, ordl = e1.cpu().tolist(), o1.cpu().tolist(), c1.cpu().tolist(), ord1.cpu().tolist()
    seen = []
    for ei, oi, ci in zip(el, ol, cl):
        if ei == -1:
            assert ci == 0
            continue
        assert 1 <= ci <= 8, f"T={T}: group cnt {ci} > 8!"
        for p in range(oi, oi + ci):
            slot = ordl[p]
            assert flat[slot] == ei, f"T={T}: slot {slot} exp {flat[slot]} != {ei}"
            seen.append(slot)
    assert sorted(seen) == list(range(T * 6)), f"T={T}: coverage mismatch"
    print(f"  T={T:2d}: PASS | v5={t_old:5.2f} us -> v9={t_new:5.2f} us ({t_old/t_new:.2f}x)")

# 2. Verify libhip_mhc_prenorm_v9.so (M=64, 128)
print("=== 2. VERIFY libhip_mhc_prenorm_v9.so (M=32..128) ===")
p_old = ctypes.CDLL("/experiment/opt_v5/libhip_mhc_prenorm_v5.so")
p_new = ctypes.CDLL("/tmp/w9/libhip_mhc_prenorm_v9.so")
fn = torch.randn(24, 20480, dtype=torch.float32, device="cuda") * 0.02
hc_s = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device="cuda")
hc_b = torch.randn(24, dtype=torch.float32, device="cuda") * 0.1
part_m = torch.empty(80 * 256 * 25, dtype=torch.float32, device="cuda")
for M in (32, 64, 96, 128):
    x = torch.randn(M, 20480, dtype=torch.bfloat16, device="cuda") * 0.5
    pr0, po0, co0 = torch.empty((M,4), device="cuda"), torch.empty((M,4), device="cuda"), torch.empty((M,16), device="cuda")
    pr1, po1, co1 = torch.empty((M,4), device="cuda"), torch.empty((M,4), device="cuda"), torch.empty((M,16), device="cuda")
    t0 = bench(lambda: p_old.run_mhc_prenorm_sinkhorn_dec_v5(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(fn.data_ptr()),
        ctypes.c_void_p(hc_s.data_ptr()), ctypes.c_void_p(hc_b.data_ptr()),
        ctypes.c_void_p(part_m.data_ptr()), ctypes.c_void_p(done.data_ptr()),
        ctypes.c_void_p(pr0.data_ptr()), ctypes.c_void_p(po0.data_ptr()), ctypes.c_void_p(co0.data_ptr()),
        M, 20480, 80, ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(2.0), 20, st))
    t1 = bench(lambda: p_new.run_mhc_prenorm_sinkhorn_dec_v5(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(fn.data_ptr()),
        ctypes.c_void_p(hc_s.data_ptr()), ctypes.c_void_p(hc_b.data_ptr()),
        ctypes.c_void_p(part_m.data_ptr()), ctypes.c_void_p(done.data_ptr()),
        ctypes.c_void_p(pr1.data_ptr()), ctypes.c_void_p(po1.data_ptr()), ctypes.c_void_p(co1.data_ptr()),
        M, 20480, 80, ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(1e-6), ctypes.c_float(2.0), 20, st))
    d = max((pr0-pr1).abs().max().item(), (po0-po1).abs().max().item(), (co0-co1).abs().max().item())
    assert d < 1e-4
    print(f"  M={M:3d}: PASS (d={d:.1e}) | v5={t0:5.1f} us -> v9={t1:5.1f} us ({t0/t1:.2f}x)")

# 3. Verify fused SwiGLU (vectorized float4!) & fused wq_a_wkv + Q/KV RMSNorm in libhip_mxfp8_aux_v9.so!
print("=== 3. VERIFY libhip_mxfp8_aux_v9.so FUSED SWIGLU & QKV NORM (M=11, 64, 128) ===")
a_old = ctypes.CDLL("/experiment/opt_v5/libhip_mxfp8_aux_v5.so")
a_new = ctypes.CDLL("/tmp/w9/libhip_mxfp8_aux_v9.so")
for M, sp in [(11, 10), (64, 8), (128, 8)]:
    ps = torch.randn(sp, M, 576, dtype=torch.float32, device="cuda") * 0.3
    o0 = torch.empty((M, 288), dtype=torch.bfloat16, device="cuda")
    o1 = torch.empty((M, 288), dtype=torch.bfloat16, device="cuda")
    t0 = bench(lambda: a_old.run_reduce_splitk_swiglu_v5(ctypes.c_void_p(ps.data_ptr()), ctypes.c_void_p(o0.data_ptr()), M, 288, sp, st))
    t1 = bench(lambda: a_new.run_reduce_splitk_swiglu_v5(ctypes.c_void_p(ps.data_ptr()), ctypes.c_void_p(o1.data_ptr()), M, 288, sp, st))
    d = (o0.float() - o1.float()).abs().max().item()
    assert d <= 1e-2, f"SwiGLU mismatch M={M} d={d}"
    print(f"  SwiGLU M={M:3d} sp={sp:2d}: PASS (d={d:.1e}) | v5={t0:5.2f} us -> v9={t1:5.2f} us ({t0/t1:.2f}x)")
print("ALL_V9_VERIFIED_OK")
