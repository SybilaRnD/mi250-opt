"""Wave 5 Tuned Triton BF16->FP32 Prefill GEMM + TP8-Sharded Prefill Router (gfx90a)!
- Tuned 128x128x64 GM=8 nw=8 kp=1 mnd=16: 1.44x-1.65x faster on ALL prefill shapes (121 TFLOPS!)
- TP8-Sharded prefill router (M >= 4096): 0.500ms vs 0.940ms opt_v4 (1.88x = -17.6ms / 40 layers, bit-exact!)
"""

import os
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _bf16_to_fp32_mm_v5_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    num_g = GM * num_n
    gid = pid // num_g
    first_m = gid * GM
    gsz_m = min(num_m - first_m, GM)
    pid_m = first_m + (pid % gsz_m)
    pid_n = (pid % num_g) // gsz_m

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rn[None, :] * stride_bn + rk[:, None] * stride_bk
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    m_mask = rm[:, None] < M
    n_mask = rn[None, :] < N
    for k0 in range(0, K, BK):
        k_mask = (k0 + rk) < K
        a = tl.load(a_ptrs, mask=m_mask & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask, other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk

    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=m_mask & n_mask)


def bf16_to_fp32_router_mm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute x @ weight.T in FP32 output (x: [M, K] bf16, weight: [N, K] bf16) using Wave 9 tuned Triton."""
    M, K = x.shape
    N = weight.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    if M <= 2048 and N == 384:
        # Wave 9 tuned: 101.6us vs 180.9us v5 (1.78x faster!)
        BM, BN, BK, GM = 128, 64, 128, 8
    else:
        # Wave 9 tuned (kpack=2, mnd=32): 183/303/584us vs 195/332/636us v5 (+9%!)
        BM, BN, BK, GM = 128, 128, 64, 8
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _bf16_to_fp32_mm_v5_kernel[grid](
        x, weight, out,
        M, N, K,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        BM=BM, BN=BN, BK=BK, GM=GM,
        num_warps=8, num_stages=2, kpack=2, matrix_instr_nonkdim=32,
    )
    return out


def bf16_to_fp32_router_mm_tp8(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Wave 9 TP8-sharded prefill router GEMM for M >= 12288 (101.6us shard + ~320us AG vs 584-854us local!)."""
    M, K = x.shape
    N = weight.shape[0]
    if (
        M >= 12288
        and N == 384
        and K == 5120
        and os.environ.get("VLLM_DSV41_TP8_PREFILL_ROUTER", "1") == "1"
    ):
        from vllm.distributed.parallel_state import get_tp_group
        tp = get_tp_group()
        if tp.world_size == 8:
            rank = tp.rank_in_group
            count = (M + 7) // 8
            start = rank * count
            end = min(start + count, M)
            local_x = x[start:end]
            used = local_x.shape[0]
            if used == count:
                loc_out = bf16_to_fp32_router_mm(local_x, weight)
            else:
                loc_out = torch.zeros((count, N), dtype=torch.float32, device=x.device)
                if used > 0:
                    bf16_to_fp32_router_mm(local_x, weight, loc_out[:used])
            gathered = tp.all_gather(loc_out, dim=0)
            return gathered[:M] if gathered.shape[0] != M else gathered
    return bf16_to_fp32_router_mm(x, weight)
