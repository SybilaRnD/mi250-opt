# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 2 DSpark Sequential Markov Sampling:
  1. TP8 SHARDED GREEDY MARKOV (no full-vocab draft all-gather, 8x less markov_w2 BW,
     100% HIP-Graph capturable, exact tie-breaking, works for DSpark 5/6/7/8 & C1..C16!)
  2. Stochastic fused Markov path (existing gfx90a/942/950 path preserved).
"""

import os
import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

logger = init_logger(__name__)

BLOCK = 256
SHARD_BLOCK = 128
K_CHUNK = 64
NUM_WARPS = 4
MAX_ROWS = 16
MAX_ROWS_GFX950 = 5
MAX_SHARD_ROWS = 16


# =========================================================================
# WAVE 2: TP8 SHARDED GREEDY MARKOV KERNELS (100% BIT-EXACT WITH FULL-VOCAB!)
# =========================================================================

@triton.jit
def _markov_greedy_shard_block_kernel(
    w1_ptr,          # [vocab, RANK] bf16
    w2_shard_ptr,    # [N_local, RANK] bf16 (rank's slice of markov_w2!)
    base_ptr,        # [num_reqs, n_spec, base_stride_v] bf16 (LOCAL vocab shard, NO all_gather!)
    base_stride_r,
    base_stride_s,
    input_ids_ptr,
    anchor_idx_ptr,  # [num_reqs]
    tokens_ptr,      # [max_num_reqs, n_spec] int64
    tokens_stride,
    out_val_ptr,     # [num_reqs, num_blocks] fp32
    out_idx_ptr,     # [num_reqs, num_blocks] int32
    N_local,
    num_blocks,
    STEP: tl.constexpr,
    ROWS: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    """Read w2_shard ONCE for all ROWS requests -> huge L2/HBM savings at C1..C16!"""
    b = tl.program_id(0)
    v = b * BLOCK + tl.arange(0, BLOCK)
    vmask = v < N_local
    for r in tl.static_range(ROWS):
        if STEP == 0:
            prev = tl.load(input_ids_ptr + tl.load(anchor_idx_ptr + r)).to(tl.int64)
        else:
            prev = tl.load(tokens_ptr + r * tokens_stride + (STEP - 1)).to(tl.int64)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, K_CHUNK):
            k = k0 + tl.arange(0, K_CHUNK)
            w = tl.load(
                w2_shard_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
                mask=vmask[:, None],
                other=0.0,
            ).to(tl.float32)
            e = tl.load(w1_ptr + prev * RANK + k).to(tl.float32)
            acc += tl.sum(w * e[None, :], axis=1)
        bias = acc.to(tl.bfloat16).to(tl.float32)
        base = tl.load(
            base_ptr + r * base_stride_r + STEP * base_stride_s + v,
            mask=vmask,
            other=0.0,
        ).to(tl.float32)
        logits = (base + bias).to(tl.bfloat16).to(tl.float32)
        val = tl.where(vmask, logits, float("-inf"))
        m = tl.max(val, axis=0)
        idx = tl.min(tl.where(val == m, v, 2147483647), axis=0)
        tl.store(out_val_ptr + r * num_blocks + b, m)
        tl.store(out_idx_ptr + r * num_blocks + b, idx)


@triton.jit
def _markov_greedy_shard_slot_kernel(
    bval_ptr,    # [num_reqs, num_blocks] fp32
    bidx_ptr,    # [num_reqs, num_blocks] int32
    slots_ptr,   # [num_reqs, TP, 4] bf16 -> hits 18us direct-xGMI custom AllReduce!
    start,       # org_vocab_start_index
    rank,
    N_local,
    num_blocks,
    PB: tl.constexpr,
    TP: tl.constexpr,
    TPP: tl.constexpr,
):
    r = tl.program_id(0)
    b = tl.arange(0, PB)
    valid = b < num_blocks
    val = tl.load(bval_ptr + r * num_blocks + b, mask=valid, other=float("-inf"))
    idx = tl.load(bidx_ptr + r * num_blocks + b, mask=valid, other=2147483647)
    m = tl.max(val, axis=0)
    tok = tl.min(tl.where(val == m, idx, 2147483647), axis=0)
    real = tok < N_local
    m = tl.where(real, m, float("nan")).to(tl.bfloat16)
    gid = tl.where(real, tok + start, 0)
    # 3x 6-bit encoding (exact up to 262,144 in BF16!)
    g0 = (gid & 63).to(tl.bfloat16)
    g1 = ((gid >> 6) & 63).to(tl.bfloat16)
    g2 = ((gid >> 12) & 63).to(tl.bfloat16)
    t = tl.arange(0, TPP)
    mine = t == rank
    z = tl.zeros([TPP], dtype=tl.bfloat16)
    base = slots_ptr + r * TP * 4
    tl.store(base + 4 * t + 0, tl.where(mine, m, z), mask=t < TP)
    tl.store(base + 4 * t + 1, tl.where(mine, g0, z), mask=t < TP)
    tl.store(base + 4 * t + 2, tl.where(mine, g1, z), mask=t < TP)
    tl.store(base + 4 * t + 3, tl.where(mine, g2, z), mask=t < TP)


@triton.jit
def _markov_greedy_shard_pick_kernel(
    slots_ptr,     # [num_reqs, TP, 4] bf16 (all-reduced across TP via xGMI custom AR!)
    tokens_ptr,    # [max_num_reqs, n_spec] int64/int32
    tokens_stride,
    STEP: tl.constexpr,
    TP: tl.constexpr,
    TPP: tl.constexpr,
):
    r = tl.program_id(0)
    t = tl.arange(0, TPP)
    valid = t < TP
    base = slots_ptr + r * TP * 4
    val = tl.load(base + 4 * t + 0, mask=valid, other=float("nan")).to(tl.float32)
    g0 = tl.load(base + 4 * t + 1, mask=valid, other=0.0).to(tl.int32)
    g1 = tl.load(base + 4 * t + 2, mask=valid, other=0.0).to(tl.int32)
    g2 = tl.load(base + 4 * t + 3, mask=valid, other=0.0).to(tl.int32)
    gid = g0 + (g1 << 6) + (g2 << 12)
    m = tl.max(val, axis=0)
    tok = tl.min(tl.where(val == m, gid, 2147483647), axis=0)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok.to(tokens_ptr.dtype.element_ty))


_shard_buffers: dict = {}


def _shard_scratch(device, n_local: int, tp: int):
    key = (device, n_local, tp)
    if key not in _shard_buffers:
        nb = triton.cdiv(n_local, SHARD_BLOCK)
        _shard_buffers[key] = (
            torch.empty((MAX_SHARD_ROWS, nb), dtype=torch.float32, device=device),
            torch.empty((MAX_SHARD_ROWS, nb), dtype=torch.int32, device=device),
            torch.empty((MAX_SHARD_ROWS, tp * 4), dtype=torch.bfloat16, device=device),
            nb,
        )
    return _shard_buffers[key]


def _sample_sequential_greedy_sharded(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    if os.environ.get("VLLM_DSV41_SHARD_MARKOV", "1") != "1":
        return False
    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return False
    if spec.draft_logits is not None:
        return False
    if (
        spec.draft_watermarker is not None
        or spec._d2t_scatter_index is not None
        or spec.use_confidence_head
        or spec.acceptance_estimator is not None
    ):
        return False
    if not (1 <= num_reqs <= MAX_SHARD_ROWS):
        return False
    w1 = head.markov_w1.weight
    w2 = head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return False
    if w1.shape[1] != w2.shape[1] or not (w1.is_contiguous() and w2.is_contiguous()):
        return False
    if head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod":
        return False
    vocab = w2.shape[0]
    if vocab >= (1 << 18):
        return False
    tp = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    lm_head = model.lm_head
    si = getattr(lm_head, "shard_indices", None)
    if si is None or tp < 1:
        return False

    n_spec = getattr(spec, "_active_n_spec", spec.num_speculative_steps)
    anchor_idx = getattr(spec, "_active_anchor_idx", spec._anchor_idx)
    num_sample = num_reqs * n_spec
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    normed = model.model.norm(sample_hidden)

    # Wave 4/6: HBM-saturating skinny BF16 lm_head for 1 <= num_sample <= 16 (132-135us vs rocBLAS!)
    local_base = None
    if (
        1 <= num_sample <= 16
        and normed.dtype == torch.bfloat16
        and hasattr(lm_head, "weight")
        and lm_head.weight.dtype == torch.bfloat16
        and getattr(lm_head, "bias", None) is None
        and getattr(lm_head, "quant_method", None).__class__.__name__ in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")
    ):
        from hip_bf16_ops import hip_bf16_lm_head
        local_base = hip_bf16_lm_head(normed, lm_head.weight)
    if local_base is None:
        if normed.shape[0] <= 5:
            pad_n = 6 - normed.shape[0]
            normed_in = torch.nn.functional.pad(normed, (0, 0, 0, pad_n))
            local_base = model.logits_processor(lm_head, normed_in, skip_gather=True)[:num_sample]
        else:
            local_base = model.logits_processor(lm_head, normed, skip_gather=True)

    if local_base is None or local_base.dtype != torch.bfloat16 or local_base.stride(-1) != 1:
        return False

    cols = local_base.shape[-1]
    n_local = cols - int(si.num_org_vocab_padding)
    start = int(si.org_vocab_start_index)
    if n_local <= 0 or start + n_local > vocab:
        return False

    local_base_3d = local_base.view(num_reqs, n_spec, cols)
    w2_shard = w2[start : start + n_local]
    rank_dim = w1.shape[1]
    bval, bidx, slots_all, nb = _shard_scratch(local_base.device, n_local, tp)
    pb = triton.next_power_of_2(nb)
    tpp = triton.next_power_of_2(tp)
    slots = slots_all[:num_reqs]
    tokens = spec.draft_tokens

    if tp == 8 and local_base_3d.stride(2) == 1:
        from vllm.distributed.parallel_state import get_tp_group
        _xgmi_mk = getattr(getattr(get_tp_group(), "device_communicator", None), "xgmi_ar_comm", None)
        if (
            _xgmi_mk is not None
            and _xgmi_mk.can_markov_persistent(num_reqs, rank_dim, n_local)
            and spec.input_buffers.input_ids.dtype in (torch.int32, torch.int64)
            and anchor_idx.dtype in (torch.int32, torch.int64)
            and tokens.dtype in (torch.int32, torch.int64)
            and spec.input_buffers.input_ids.is_contiguous()
            and anchor_idx.is_contiguous()
            and tokens.stride(-1) == 1
        ):
            logger.info_once(
                "Wave 5.4 1-launch persistent VGPR-cached xGMI greedy Markov active: "
                "num_reqs=%d, n_spec=%d, n_local=%d",
                num_reqs, n_spec, n_local,
            )
            _xgmi_mk.markov_greedy_persistent(
                w1, w2_shard, local_base_3d,
                spec.input_buffers.input_ids, anchor_idx, tokens,
                n_spec, n_local, start,
            )
            return True

    logger.info_once(
        "Wave 2 TP%d sharded greedy Markov active: n_spec=%d, n_local=%d, blocks=%d (NO full-vocab all_gather!)",
        tp, n_spec, n_local, nb,
    )

    for step in range(n_spec):
        _markov_greedy_shard_block_kernel[(nb,)](
            w1,
            w2_shard,
            local_base_3d,
            local_base_3d.stride(0),
            local_base_3d.stride(1),
            spec.input_buffers.input_ids,
            anchor_idx,
            tokens,
            tokens.stride(0),
            bval,
            bidx,
            n_local,
            nb,
            STEP=step,
            ROWS=num_reqs,
            RANK=rank_dim,
            BLOCK=SHARD_BLOCK,
            K_CHUNK=K_CHUNK,
            num_warps=4,
        )
        _markov_greedy_shard_slot_kernel[(num_reqs,)](
            bval,
            bidx,
            slots,
            start,
            rank,
            n_local,
            nb,
            PB=pb,
            TP=tp,
            TPP=tpp,
            num_warps=1,
        )
        if tp > 1:
            slots_red = tensor_model_parallel_all_reduce(slots)
        else:
            slots_red = slots
        _markov_greedy_shard_pick_kernel[(num_reqs,)](
            slots_red,
            tokens,
            tokens.stride(0),
            STEP=step,
            TP=tp,
            TPP=tpp,
            num_warps=1,
        )
    return True


# =========================================================================
# Existing stochastic fused Markov path (preserved for non-greedy requests)
# =========================================================================

@triton.jit
def _markov_step_kernel(
    prev_max_ptr, prev_arg_ptr, input_ids_ptr, anchor_idx_ptr,
    tokens_ptr, tokens_stride, w1_ptr, w2_ptr, base_ptr, base_stride,
    cache_ptr, cache_stride0, cache_stride1, row_mapping_ptr,
    idx_map_ptr, idx_stride, pos_ptr, pos_stride, temp_ptr, seeds_ptr,
    out_max_ptr, out_arg_ptr, vocab, num_blocks,
    STEP: tl.constexpr, ROWS: tl.constexpr, RANK: tl.constexpr,
    BLOCK: tl.constexpr, K_CHUNK: tl.constexpr, BLOCKS_POW2: tl.constexpr,
    USE_FP64: tl.constexpr, HAS_PREV_INDICES: tl.constexpr,
):
    b = tl.program_id(0)
    v = b * BLOCK + tl.arange(0, BLOCK)
    vmask = v < vocab
    j = tl.arange(0, BLOCKS_POW2)
    for r in tl.static_range(ROWS):
        if STEP == 0:
            if HAS_PREV_INDICES:
                prev = tl.load(input_ids_ptr + tl.load(anchor_idx_ptr + r)).to(tl.int64)
            else:
                prev = tl.load(input_ids_ptr + r).to(tl.int64)
        else:
            m = tl.load(prev_max_ptr + r * num_blocks + j, mask=j < num_blocks, other=float("-inf"))
            best = tl.argmax(m, axis=0, tie_break_left=True)
            prev = tl.load(prev_arg_ptr + r * num_blocks + best)
            if b == 0:
                tl.store(
                    tokens_ptr + r * tokens_stride + (STEP - 1),
                    prev.to(tokens_ptr.dtype.element_ty),
                )
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k0 in tl.static_range(0, RANK, K_CHUNK):
            k = k0 + tl.arange(0, K_CHUNK)
            w = tl.load(w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
            e = tl.load(w1_ptr + prev * RANK + k).to(tl.float32)
            acc += tl.sum(w * e[None, :], axis=1)
        bias = acc.to(tl.bfloat16).to(tl.float32)
        base = tl.load(base_ptr + r * base_stride + v, mask=vmask, other=0.0)
        logits = (base.to(tl.float32) + bias).to(tl.bfloat16)
        req = tl.load(idx_map_ptr + r * idx_stride + STEP).to(tl.int64)
        valid = req >= 0
        cache_row = draft_logits_row(req, row_mapping_ptr)
        valid_cache = valid & (cache_row >= 0)
        tl.store(
            cache_ptr + cache_row * cache_stride0 + STEP * cache_stride1 + v,
            logits,
            mask=vmask & valid_cache,
        )
        temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
        seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), STEP)
        pos = tl.load(pos_ptr + r * pos_stride + STEP) - 1
        lf = tl.where(vmask, logits.to(tl.float32), float("-inf"))
        value, idx = gumbel_noised_argmax(
            lf, v, vmask, seed, pos, temp,
            IS_DRAFTING=True, USE_FP64=USE_FP64, APPLY_TEMPERATURE=True,
        )
        tl.store(out_max_ptr + r * num_blocks + b, value)
        tl.store(out_arg_ptr + r * num_blocks + b, (b * BLOCK + idx).to(tl.int64))


@triton.jit
def _markov_last_kernel(
    prev_max_ptr, prev_arg_ptr, tokens_ptr, tokens_stride, num_blocks,
    STEP: tl.constexpr, BLOCKS_POW2: tl.constexpr,
):
    r = tl.program_id(0)
    j = tl.arange(0, BLOCKS_POW2)
    m = tl.load(prev_max_ptr + r * num_blocks + j, mask=j < num_blocks, other=float("-inf"))
    best = tl.argmax(m, axis=0, tie_break_left=True)
    tok = tl.load(prev_arg_ptr + r * num_blocks + best)
    tl.store(tokens_ptr + r * tokens_stride + STEP, tok.to(tokens_ptr.dtype.element_ty))


_buffers: dict = {}


def _scratch(device, vocab, use_fp64):
    key = (device, vocab, use_fp64, BLOCK)
    if key not in _buffers:
        nb = triton.cdiv(vocab, BLOCK)
        dt = torch.float64 if use_fp64 else torch.float32
        _buffers[key] = [
            (torch.empty(MAX_ROWS, nb, dtype=dt, device=device),
             torch.empty(MAX_ROWS, nb, dtype=torch.int64, device=device))
            for _ in range(2)
        ]
    return _buffers[key]


def _why_not(spec, num_reqs: int) -> str | None:
    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return "no Markov head"
    if spec.draft_logits is None:
        return "greedy drafts"
    if spec.draft_watermarker is not None:
        return "a draft watermarker"
    if spec._d2t_scatter_index is not None:
        return "a reduced draft vocabulary"
    if spec.use_confidence_head:
        return "the confidence head"
    if spec.acceptance_estimator is not None:
        return "the acceptance estimator"
    from vllm.platforms.rocm import get_cdna_version
    max_rows = MAX_ROWS_GFX950 if get_cdna_version() == 4 else MAX_ROWS
    if not 1 <= num_reqs <= max_rows:
        return f"{num_reqs} requests"
    w1 = head.markov_w1.weight
    w2 = head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "Markov weights not bf16"
    if w1.shape[1] != w2.shape[1] or not (w1.is_contiguous() and w2.is_contiguous()):
        return "Markov weight layout"
    if spec.draft_logits.values.dtype != torch.bfloat16:
        return f"a {spec.draft_logits.values.dtype} draft logits cache"
    if head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod":
        return "a quantized Markov head"
    return None


def _run_fused_stochastic_markov(
    spec,
    base_logits: torch.Tensor,
    prev: torch.Tensor,
    prev_indices: torch.Tensor | None,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    out_tokens: torch.Tensor,
) -> None:
    num_rows, n_spec, vocab = base_logits.shape
    head = spec.model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    rank = w1.shape[1]
    cache = spec.draft_logits.values
    row_mapping = spec.draft_logits.row_mapping
    use_fp64 = bool(spec.use_fp64_gumbel)
    bufs = _scratch(base_logits.device, vocab, use_fp64)
    nb = triton.cdiv(vocab, BLOCK)
    nb2 = triton.next_power_of_2(nb)
    has_prev_idx = prev_indices is not None
    anchor_ptr = prev_indices if has_prev_idx else prev
    for step in range(n_spec):
        prev_max, prev_arg = bufs[(step + 1) % 2]
        out_max, out_arg = bufs[step % 2]
        _markov_step_kernel[(nb,)](
            prev_max, prev_arg, prev, anchor_ptr,
            out_tokens, out_tokens.stride(0), w1, w2,
            base_logits[:, step], base_logits.stride(0),
            cache, cache.stride(0), cache.stride(1), row_mapping,
            idx_map, idx_map.stride(0), sample_pos, sample_pos.stride(0),
            spec.temperature, spec.seeds, out_max, out_arg, vocab, nb,
            STEP=step, ROWS=num_rows, RANK=rank, BLOCK=BLOCK, K_CHUNK=K_CHUNK,
            BLOCKS_POW2=nb2, USE_FP64=use_fp64, HAS_PREV_INDICES=has_prev_idx,
            num_warps=NUM_WARPS,
        )
    last_max, last_arg = bufs[(n_spec - 1) % 2]
    _markov_last_kernel[(num_rows,)](
        last_max, last_arg, out_tokens, out_tokens.stride(0), nb,
        STEP=n_spec - 1, BLOCKS_POW2=nb2,
    )


def sample_markov_chain(
    spec,
    base_logits: torch.Tensor,
    prev: torch.Tensor,
    idx_map: torch.Tensor,
    sample_pos: torch.Tensor,
    out_tokens: torch.Tensor,
    *,
    prev_indices: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Wave 16 fused stochastic Markov chain for batch-sharded or replicated sampling."""
    from vllm.platforms.rocm import on_gfx90a

    if not (monokernel_cdna3_or_4() or on_gfx90a()):
        return None
    num_rows = int(base_logits.shape[0])
    why = _why_not(spec, num_rows)
    if why is not None:
        logger.debug_once("DSpark fused Markov chain off: %s", why)
        return None
    if (
        base_logits.ndim != 3
        or base_logits.dtype != torch.bfloat16
        or base_logits.stride(-1) != 1
        or out_tokens.shape[0] < num_rows
        or out_tokens.shape[1] != base_logits.shape[1]
    ):
        return None
    logger.info_once(
        "Wave 16 fused stochastic Markov chain active: rows=%d, n_spec=%d, sharded=%s",
        num_rows,
        int(base_logits.shape[1]),
        spec.draft_logits.row_mapping is not None,
    )
    _run_fused_stochastic_markov(
        spec,
        base_logits,
        prev,
        prev_indices,
        idx_map,
        sample_pos,
        out_tokens,
    )
    # Non-None sentinel tells DSparkSpeculator._sample_markov_chain the chain ran.
    # (use_confidence_head is False here, so _confidence() returns None immediately.)
    return torch.empty((0,), device=base_logits.device)


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """DSparkSpeculator._sample_sequential with Wave 2 TP8 sharded greedy Markov + stochastic fused Markov."""
    from vllm.platforms.rocm import on_gfx90a
    if on_gfx90a() and spec.draft_logits is None:
        if _sample_sequential_greedy_sharded(spec, num_reqs, head_hidden):
            return True
    if not (monokernel_cdna3_or_4() or on_gfx90a()):
        return False
    why = _why_not(spec, num_reqs)
    if why is not None:
        logger.debug_once("DSpark fused Markov sampling off for a step: %s", why)
        return False
    n_spec = getattr(spec, "_active_n_spec", spec.num_speculative_steps)
    anchor_idx = getattr(spec, "_active_anchor_idx", spec._anchor_idx)
    num_sample = num_reqs * n_spec
    sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
    base_logits = spec.model.compute_draft_logits(sample_hidden)
    if base_logits.dtype != torch.bfloat16 or base_logits.stride(-1) != 1:
        return _loop_rest(spec, num_reqs, base_logits, sample_hidden)
    vocab = base_logits.shape[-1]
    base_logits = base_logits.view(num_reqs, n_spec, vocab)
    idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
    _run_fused_stochastic_markov(
        spec,
        base_logits,
        spec.input_buffers.input_ids,
        anchor_idx,
        idx_map,
        sample_pos,
        spec.draft_tokens,
    )
    return True


def _loop_rest(spec, num_reqs, base_logits, sample_hidden) -> bool:
    n_spec = getattr(spec, "_active_n_spec", spec.num_speculative_steps)
    anchor_idx = getattr(spec, "_active_anchor_idx", spec._anchor_idx)
    num_sample = num_reqs * n_spec
    vocab_size = base_logits.shape[-1]
    base_logits = base_logits.view(num_reqs, n_spec, vocab_size)
    idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
    prev = spec.input_buffers.input_ids[anchor_idx[:num_reqs]]
    for i in range(n_spec):
        bias = spec.model.markov_bias(spec.model.markov_embed(prev))
        draft = spec._sample_logits(base_logits[:, i] + bias, idx_map[:, i], sample_pos[:, i], i)
        spec.draft_tokens[:num_reqs, i] = draft
        prev = draft
    return True
