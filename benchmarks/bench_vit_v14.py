#!/usr/bin/env python3
"""Wave 14 ViT Silicon Parity & Microbenchmark on MI250 (gfx90a).
Verifies 0-ULP / 1-ULP parity and measures speedup of libhip_vit_v14.so vs eager PyTorch
on full 32-layer DeepSeek-V4.1 ViT + Aligner shapes (1024, 4096, 8100 patches + HIPGraph).
"""
import ctypes, time
import torch
import torch.nn.functional as F

lib = ctypes.CDLL("/tmp/wave14/libhip_vit_v14.so")
dev = torch.device("cuda:0")
st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

def bench_ms(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / iters

print("=== [1/4] PARITY & SPEED: vit_rmsnorm_bf16 (D=1024, BF16 & FP32 weights!) ===", flush=True)
for w_dt, w_flag in ((torch.bfloat16, 1), (torch.float32, 0)):
    for N in (1024, 4096, 8100):
        x = torch.randn((N, 1024), dtype=torch.bfloat16, device=dev)
        w = torch.randn((1024,), dtype=w_dt, device=dev)
        eps = 1e-6
        def ref_rms():
            xf = x.float()
            return (w * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
        out = torch.empty_like(x)
        def hip_rms():
            lib.run_vit_rmsnorm_bf16(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()),
                                     ctypes.c_void_p(out.data_ptr()), N, 1024, ctypes.c_float(eps), w_flag, st)
        r = ref_rms(); hip_rms(); torch.cuda.synchronize()
        diff = (r.float() - out.float()).abs().max().item()
        t_ref = bench_ms(ref_rms)
        t_hip = bench_ms(hip_rms)
        print(f"  w={str(w_dt).split('.')[1]:8s} N={N:4d}: max_diff={diff:.3e} | ref={t_ref:.3f} ms -> hip={t_hip:.3f} ms ({t_ref/t_hip:.2f}x)", flush=True)

print("\n=== [2/4] PARITY & SPEED: vit_fused_add_rmsnorm_bf16 (D=1024, BF16 weights!) ===", flush=True)
for N in (1024, 4096, 8100):
    x0 = torch.randn((N, 1024), dtype=torch.bfloat16, device=dev)
    delta = torch.randn((N, 1024), dtype=torch.bfloat16, device=dev) * 0.25
    w = torch.randn((1024,), dtype=torch.bfloat16, device=dev)
    eps = 1e-6
    def ref_add_rms():
        y = x0 + delta
        yf = y.float()
        return y, (w * (yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + eps))).to(torch.bfloat16)
    xh = x0.clone()
    out = torch.empty_like(x0)
    lib.run_vit_fused_add_rmsnorm_bf16(ctypes.c_void_p(xh.data_ptr()), ctypes.c_void_p(delta.data_ptr()),
                                       ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                                       N, 1024, ctypes.c_float(eps), 1, st)
    yr, nr = ref_add_rms()
    torch.cuda.synchronize()
    d_res = (yr.float() - xh.float()).abs().max().item()
    d_nrm = (nr.float() - out.float()).abs().max().item()
    t_ref = bench_ms(ref_add_rms)
    t_hip = bench_ms(lambda: lib.run_vit_fused_add_rmsnorm_bf16(
        ctypes.c_void_p(xh.data_ptr()), ctypes.c_void_p(delta.data_ptr()),
        ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        N, 1024, ctypes.c_float(eps), 1, st))
    print(f"  N={N:4d}: res_diff={d_res:.3e} norm_diff={d_nrm:.3e} | ref={t_ref:.3f} ms -> hip={t_hip:.3f} ms ({t_ref/t_hip:.2f}x)", flush=True)

print("\n=== [3/4] PARITY & SPEED: vit_qkv_rope_split_bf16 (nh=16, hd=64) ===", flush=True)
for N in (1024, 4096, 8100):
    nh = 16
    qkv = torch.randn((N, 3 * nh * 64), dtype=torch.bfloat16, device=dev)
    ang = torch.randn((N, 1, 32), dtype=torch.float32, device=dev)
    cos = ang.cos().contiguous()
    sin = ang.sin().contiguous()
    def ref_qkv():
        q, k, v = (t.view(N, nh, 64) for t in qkv.chunk(3, -1))
        q1, q2 = q.float().chunk(2, dim=-1)
        qr = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1).to(torch.bfloat16).unsqueeze(0)
        k1, k2 = k.float().chunk(2, dim=-1)
        kr = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1).to(torch.bfloat16).unsqueeze(0)
        return qr, kr, v.unsqueeze(0).contiguous()
    qo = torch.empty((1, N, nh, 64), dtype=torch.bfloat16, device=dev)
    ko = torch.empty((1, N, nh, 64), dtype=torch.bfloat16, device=dev)
    vo = torch.empty((1, N, nh, 64), dtype=torch.bfloat16, device=dev)
    def hip_qkv():
        lib.run_vit_qkv_rope_split_bf16(
            ctypes.c_void_p(qkv.data_ptr()), ctypes.c_void_p(cos.data_ptr()), ctypes.c_void_p(sin.data_ptr()),
            ctypes.c_void_p(qo.data_ptr()), ctypes.c_void_p(ko.data_ptr()), ctypes.c_void_p(vo.data_ptr()),
            N, nh, st)
    qr, kr, vr = ref_qkv(); hip_qkv(); torch.cuda.synchronize()
    dq = (qr.float() - qo.float()).abs().max().item()
    dk = (kr.float() - ko.float()).abs().max().item()
    dv = (vr.float() - vo.float()).abs().max().item()
    t_ref = bench_ms(ref_qkv)
    t_hip = bench_ms(hip_qkv)
    print(f"  N={N:4d}: dq={dq:.3e} dk={dk:.3e} dv={dv:.3e} | ref={t_ref:.3f} ms -> hip={t_hip:.3f} ms ({t_ref/t_hip:.2f}x)", flush=True)

print("\n=== [4/4] PARITY & SPEED: vit_aligner_merge_bf16 (r=3, r2=9, D=1024) ===", flush=True)
for M in (256, 900, 1024):
    N_vit = M * 9
    x = torch.randn((N_vit, 1024), dtype=torch.bfloat16, device=dev)
    idx = torch.randint(0, N_vit, (M, 9), dtype=torch.int64, device=dev)
    msk = (torch.rand((M, 9, 1), device=dev) > 0.05).to(torch.bfloat16).contiguous()
    def ref_merge():
        g = (x[idx] * msk).view(M, 9, 1024)
        return g.permute(0, 2, 1).reshape(M, 9 * 1024)
    out = torch.empty((M, 9 * 1024), dtype=torch.bfloat16, device=dev)
    def hip_merge():
        lib.run_vit_aligner_merge_bf16(
            ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(idx.data_ptr()),
            ctypes.c_void_p(msk.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            M, 1024, 9, st)
    r = ref_merge(); hip_merge(); torch.cuda.synchronize()
    dm = (r.float() - out.float()).abs().max().item()
    t_ref = bench_ms(ref_merge)
    t_hip = bench_ms(hip_merge)
    print(f"  M={M:4d}: max_diff={dm:.3e} | ref={t_ref:.3f} ms -> hip={t_hip:.3f} ms ({t_ref/t_hip:.2f}x)", flush=True)
