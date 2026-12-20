"""Small-row BF16 projections for gfx90a, with FP32 partial sums."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(a, b, partial, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr):
    split, tile = tl.program_id(0), tl.program_id(1)
    m = tl.program_id(2) * 16 + tl.arange(0, 16)
    n = tile * BN + tl.arange(0, BN)
    k = split * CHUNK + tl.arange(0, BK)
    acc = tl.zeros((16, BN), tl.float32)
    for dk in range(0, CHUNK, BK):
        kk = k + dk
        x = tl.load(a + m[:, None] * K + kk[None, :], (m[:, None] < M) & (kk[None, :] < K), 0.0)
        w = tl.load(b + n[:, None] * K + kk[None, :], (n[:, None] < N) & (kk[None, :] < K), 0.0)
        acc = tl.dot(x, w.T, acc)
    tl.store(partial + (split * M + m[:, None]) * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _reduce(partial, out, SIZE: tl.constexpr, SPLITS: tl.constexpr, B: tl.constexpr):
    s = tl.arange(0, SPLITS)
    col = tl.program_id(0) * B + tl.arange(0, B)
    values = tl.load(partial + s[:, None] * SIZE + col[None, :], col[None, :] < SIZE, 0.0)
    tl.store(out + col, tl.sum(values, axis=0), col < SIZE)


def project(x, weight, *, splits=8, bn=64, bk=64, warps=4, out_dtype=None):
    m, k = x.shape
    n = weight.shape[0]
    chunk = triton.cdiv(k, splits * bk) * bk
    partial = torch.empty((splits, m, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=out_dtype or x.dtype, device=x.device)
    _project[(splits, triton.cdiv(n, bn), triton.cdiv(m, 16))](
        x, weight, partial, m, n, k, bn, bk, chunk, num_warps=warps, num_stages=2,
    )
    _reduce[(triton.cdiv(m * n, 256),)](partial, out, m * n, splits, 256)
    return out
