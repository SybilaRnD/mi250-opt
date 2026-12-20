"""Wave 4 TP8 Sharded Greedy Target Verification (ZERO full-vocab all_gather, ZERO gatherTopK, ZERO radixSort!).

Mirrors the proven Wave 2 TP8 sharded greedy Markov 3x6-bit BF16 encoding over our 16.8us xgmi_ar_u4(8)!
  - Eliminates ncclDevKernel all_gather([M, 129280]) (83us C1 / ~900us C16!)
  - Eliminates gatherTopK (97us) + radixSortKVInPlace (37us) + elementwise (17us) + local_logits_stats (10us)
  - 100% bit-exact tie-breaking (smallest global vocab ID wins!)
  - Strictly gated to pure greedy (temperature == 0), no logprobs, no penalties/bias/grammar/watermark/nans
"""

import os
import numpy as np
import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

logger = init_logger(__name__)

_BLOCK = 256
_MAX_LOGITS = 128
_SCRATCH: dict = {}


@triton.jit
def _target_greedy_shard_block_kernel(
    logits_ptr,      # [num_logits, cols] bf16
    logits_stride,
    out_val_ptr,     # [num_logits, num_blocks] fp32
    out_idx_ptr,     # [num_logits, num_blocks] int32
    N_local,
    num_blocks,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.program_id(1)
    v = b * BLOCK + tl.arange(0, BLOCK)
    vmask = v < N_local
    val = tl.load(logits_ptr + row * logits_stride + v, mask=vmask, other=float("-inf")).to(tl.float32)
    m = tl.max(val, axis=0)
    idx = tl.min(tl.where(val == m, v, 2147483647), axis=0)
    tl.store(out_val_ptr + row * num_blocks + b, m)
    tl.store(out_idx_ptr + row * num_blocks + b, idx)


@triton.jit
def _target_greedy_shard_slot_kernel(
    bval_ptr,        # [num_logits, num_blocks] fp32
    bidx_ptr,        # [num_logits, num_blocks] int32
    slots_ptr,       # [num_logits, TP * 4] bf16 -> hits 16.8us xgmi_ar_u4!
    start,
    rank,
    N_local,
    num_blocks,
    PB: tl.constexpr,
    TP: tl.constexpr,
    TPP: tl.constexpr,
):
    row = tl.program_id(0)
    b = tl.arange(0, PB)
    valid = b < num_blocks
    val = tl.load(bval_ptr + row * num_blocks + b, mask=valid, other=float("-inf"))
    idx = tl.load(bidx_ptr + row * num_blocks + b, mask=valid, other=2147483647)
    m = tl.max(val, axis=0)
    tok = tl.min(tl.where(val == m, idx, 2147483647), axis=0)
    real = tok < N_local
    m = tl.where(real, m, float("nan")).to(tl.bfloat16)
    gid = tl.where(real, tok + start, 0)
    g0 = (gid & 63).to(tl.bfloat16)
    g1 = ((gid >> 6) & 63).to(tl.bfloat16)
    g2 = ((gid >> 12) & 63).to(tl.bfloat16)
    t = tl.arange(0, TPP)
    mine = t == rank
    z = tl.zeros([TPP], dtype=tl.bfloat16)
    base = slots_ptr + row * TP * 4
    tl.store(base + 4 * t + 0, tl.where(mine, m, z), mask=t < TP)
    tl.store(base + 4 * t + 1, tl.where(mine, g0, z), mask=t < TP)
    tl.store(base + 4 * t + 2, tl.where(mine, g1, z), mask=t < TP)
    tl.store(base + 4 * t + 3, tl.where(mine, g2, z), mask=t < TP)


@triton.jit
def _target_greedy_pick_reject_kernel(
    slots_ptr,          # [num_logits, TP * 4] bf16 (after xgmi_ar!)
    draft_sampled_ptr,  # [num_logits] int32/int64
    cu_num_logits_ptr,  # [num_reqs + 1] int32
    sampled_ptr,        # [num_reqs, max_spec + 1] int64
    sampled_stride,
    num_sampled_ptr,    # [num_reqs] int32
    TP: tl.constexpr,
    TPP: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    if end_idx <= start_idx:
        tl.store(num_sampled_ptr + req_idx, tl.zeros((), dtype=tl.int32))
        return
    num_draft = end_idx - start_idx - 1
    t = tl.arange(0, TPP)
    valid = t < TP

    verifying = True
    accepted = tl.zeros((), dtype=tl.int32)
    for i in range(num_draft):
        if verifying:
            logit_idx = start_idx + i
            base = slots_ptr + logit_idx * TP * 4
            val = tl.load(base + 4 * t + 0, mask=valid, other=float("nan")).to(tl.float32)
            g0 = tl.load(base + 4 * t + 1, mask=valid, other=0.0).to(tl.int32)
            g1 = tl.load(base + 4 * t + 2, mask=valid, other=0.0).to(tl.int32)
            g2 = tl.load(base + 4 * t + 3, mask=valid, other=0.0).to(tl.int32)
            gid = g0 + (g1 << 6) + (g2 << 12)
            m = tl.max(val, axis=0)
            target_tok = tl.min(tl.where(val == m, gid, 2147483647), axis=0)
            tl.store(sampled_ptr + req_idx * sampled_stride + i, target_tok.to(tl.int64))
            draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1).to(tl.int32)
            if draft_tok >= 0 and target_tok == draft_tok:
                accepted += 1
            else:
                verifying = False

    if verifying:
        # All draft tokens accepted (or num_draft == 0) -> pick bonus token at start_idx + num_draft
        logit_idx = start_idx + num_draft
        base = slots_ptr + logit_idx * TP * 4
        val = tl.load(base + 4 * t + 0, mask=valid, other=float("nan")).to(tl.float32)
        g0 = tl.load(base + 4 * t + 1, mask=valid, other=0.0).to(tl.int32)
        g1 = tl.load(base + 4 * t + 2, mask=valid, other=0.0).to(tl.int32)
        g2 = tl.load(base + 4 * t + 3, mask=valid, other=0.0).to(tl.int32)
        gid = g0 + (g1 << 6) + (g2 << 12)
        m = tl.max(val, axis=0)
        bonus_tok = tl.min(tl.where(val == m, gid, 2147483647), axis=0)
        tl.store(sampled_ptr + req_idx * sampled_stride + num_draft, bonus_tok.to(tl.int64))
    tl.store(num_sampled_ptr + req_idx, accepted + 1)


def _get_scratch(device, n_local: int, tp: int):
    key = (device, n_local, tp)
    buf = _SCRATCH.get(key)
    if buf is None:
        nb = triton.cdiv(n_local, _BLOCK)
        buf = (
            torch.empty((_MAX_LOGITS, nb), dtype=torch.float32, device=device),
            torch.empty((_MAX_LOGITS, nb), dtype=torch.int32, device=device),
            torch.empty((_MAX_LOGITS, tp * 4), dtype=torch.bfloat16, device=device),
            nb,
        )
        _SCRATCH[key] = buf
    return buf


def try_sharded_greedy_verify(
    runner,
    hidden_states: torch.Tensor,
    input_batch,
    grammar_output,
) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor] | None:
    if os.environ.get("VLLM_DSV41_SHARD_VERIFY", "1") != "1":
        return None
    if grammar_output is not None:
        return None
    if input_batch.num_reqs <= 0 or input_batch.num_draft_tokens <= 0:
        return None
    rs = runner.rejection_sampler
    sm = runner.sampler
    if rs is None or sm is None:
        return None
    if (
        sm.compute_nans
        or sm.return_sampling_mask
        or sm.trace_replay_state is not None
        or getattr(rs, "synthetic_conditional_rates", None) is not None
        or getattr(rs, "fly_window_size", 0) != 0
        or getattr(rs, "watermarker", None) is not None
        or getattr(rs, "enable_adaptive_verification", False)
    ):
        return None
    idx_np = input_batch.idx_mapping_np
    if sm.get_logprobs_dims(idx_np) is not None:
        return None
    if np.any(sm.needs_logits_processing[idx_np]):
        return None
    if not bool(np.all(sm.sampling_states.temperature.np[idx_np] == 0.0)):
        return None
    num_logits = int(input_batch.logits_indices.shape[0])
    if not (1 <= num_logits <= _MAX_LOGITS):
        return None
    _m = getattr(runner.model, "language_model", runner.model)
    lm_head = getattr(_m, "lm_head", None)
    lp = getattr(_m, "logits_processor", None)
    if lm_head is None or lp is None:
        return None
    si = getattr(lm_head, "shard_indices", None)
    tp = get_tensor_model_parallel_world_size()
    rank = get_tensor_model_parallel_rank()
    if si is None or tp <= 1 or runner.vocab_size >= (1 << 18):
        return None
    if getattr(lp, "soft_cap", None) is not None or getattr(lp, "scale", 1.0) != 1.0:
        return None

    sample_hidden = hidden_states[input_batch.logits_indices]
    # Fast Wave 4 HBM-saturating skinny BF16 lm_head for M <= 8 (166us vs 195us rocBLAS!)
    local_logits = None
    if (
        sample_hidden.shape[0] <= 16
        and sample_hidden.dtype == torch.bfloat16
        and hasattr(lm_head, "weight")
        and lm_head.weight.dtype == torch.bfloat16
        and getattr(lm_head, "bias", None) is None
        and getattr(lm_head, "quant_method", None).__class__.__name__ in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod")
    ):
        from hip_bf16_ops import hip_bf16_lm_head
        local_logits = hip_bf16_lm_head(sample_hidden, lm_head.weight)
    if local_logits is None:
        local_logits = lp(lm_head, sample_hidden, skip_gather=True)
    if local_logits is None or local_logits.dtype != torch.bfloat16 or local_logits.stride(-1) != 1:
        return None

    cols = int(local_logits.shape[-1])
    n_local = cols - int(si.num_org_vocab_padding)
    start = int(si.org_vocab_start_index)
    if n_local <= 0 or start + n_local > runner.vocab_size:
        return None

    bval, bidx, slots_all, nb = _get_scratch(local_logits.device, n_local, tp)
    pb = triton.next_power_of_2(nb)
    tpp = triton.next_power_of_2(tp)
    slots = slots_all[:num_logits]

    _target_greedy_shard_block_kernel[(num_logits, nb)](
        local_logits,
        local_logits.stride(0),
        bval,
        bidx,
        n_local,
        nb,
        BLOCK=_BLOCK,
        num_warps=4,
    )
    _target_greedy_shard_slot_kernel[(num_logits,)](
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
        num_warps=2,
    )
    slots_reduced = tensor_model_parallel_all_reduce(slots)

    draft_sampled, _ = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        sm.req_states.prefill_len.gpu,
    )
    num_reqs = int(input_batch.num_reqs)
    sampled = torch.empty(
        (num_reqs, rs.num_speculative_steps + 1),
        dtype=torch.int64,
        device=local_logits.device,
    )
    num_sampled = torch.empty(num_reqs, dtype=torch.int32, device=local_logits.device)
    _target_greedy_pick_reject_kernel[(num_reqs,)](
        slots_reduced,
        draft_sampled,
        input_batch.cu_num_logits,
        sampled,
        sampled.stride(0),
        num_sampled,
        TP=tp,
        TPP=tpp,
        num_warps=1,
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        sm.req_states.prefill_len.gpu,
    )
    logger.info_once(
        "Wave 4 TP%d Sharded Greedy Target Verify active (NO full-vocab all_gather, NO gatherTopK/radixSort!)",
        tp,
    )
    out = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
    return out, out.num_sampled, out.num_rejected
