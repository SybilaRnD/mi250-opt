"""Wave 16.5: 1-Launch Persistent VGPR-Cached Probabilistic xGMI Markov Wrapper.

Reuses existing XgmiCustomAllreduce Slice 5 IPC buffers with zero new IPC setup,
eliminates 7x full-vocab w2 Triton launches (463 MB HBM reads) and RCCL all_gather,
and fuses all_to_all_single vocab permute + row_mapping scatter into DraftLogitsCache.
"""

from __future__ import annotations

import ctypes
import os
import torch

from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.v1.worker.gpu.sample.batch_shard import get_tp_pynccl_comm

logger = init_logger("vllm." + __name__)

_LIB = None
_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_MAX_REQS = 16
_MAX_SPEC = 16


def _get_lib():
    global _LIB
    if _LIB is False:
        return None
    if _LIB is None:
        if os.environ.get("VLLM_DSV41_MARKOV_PROB_V16", "1") != "1":
            _LIB = False
            return None
        path = os.environ.get(
            "VLLM_DSV41_MARKOV_PROB_V16_SO",
            "/experiment/opt_v5_w16/libmarkov_prob_v16.so",
        )
        if not os.path.exists(path):
            logger.warning_once("Wave 16.5 libmarkov_prob_v16.so not found at %s", path)
            _LIB = False
            return None
        try:
            lib = ctypes.CDLL(path)
            lib.run_markov_prob_persistent_256_v16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.run_markov_prob_persistent_256_v16.restype = None

            lib.scatter_a2a_draft_logits_v16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p,
            ]
            lib.scatter_a2a_draft_logits_v16.restype = None
            _LIB = lib
        except Exception as exc:
            logger.warning_once("Failed to load libmarkov_prob_v16.so: %s", exc)
            _LIB = False
            return None
    return _LIB


def _get_scratch(device: torch.device, n_local: int, max_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, n_local)
    pair = _SCRATCH.get(key)
    cap_rows = max(max_rows, _MAX_REQS * _MAX_SPEC)
    if pair is None or pair[0].shape[0] < cap_rows:
        out_buf = torch.empty((cap_rows, n_local), dtype=torch.bfloat16, device=device)
        recv_buf = torch.empty((cap_rows, n_local), dtype=torch.bfloat16, device=device)
        pair = (out_buf, recv_buf)
        _SCRATCH[key] = pair
    return pair


def try_markov_prob_persistent_sharded(
    spec,
    num_reqs: int,
    head_hidden: torch.Tensor,
) -> bool:
    """Wave 16.5 1-launch persistent VGPR-cached probabilistic xGMI Markov sampling.

    Handles all TP8 batch-sharded decode buckets (B in {1..8, 16}) with exact
    vLLM gumbel.py noise + owner-sorted DraftLogitsCache update and ZERO RCCL all_gather.
    Returns True if handled, False to fall back to existing _sample_sequential_sharded.
    """
    lib = _get_lib()
    if lib is None:
        return False

    tp_group = get_tp_group()
    tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
    if tp_size != 8:
        return False
    if not (1 <= num_reqs <= _MAX_REQS):
        return False
    if num_reqs > 8 and (num_reqs % 8) != 0:
        return False

    if (
        spec.draft_logits is None
        or spec.use_confidence_head
        or spec.use_fp64_gumbel
        or spec.draft_watermarker is not None
        or spec._d2t_scatter_index is not None
        or spec.acceptance_estimator is not None
        or hasattr(spec.model, "apply_output_logit_transform")
    ):
        return False

    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return False
    w1 = head.markov_w1.weight
    w2 = head.markov_w2.weight
    if (
        w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or w1.shape[1] != 256
        or w2.shape[1] != 256
        or not (w1.is_contiguous() and w2.is_contiguous())
        or head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod"
    ):
        return False

    lm_head = model.lm_head
    si = getattr(lm_head, "shard_indices", None)
    if si is None or int(si.num_org_vocab_padding) != 0:
        return False

    cache = spec.draft_logits.values
    row_mapping = spec.draft_logits.row_mapping
    if cache.dtype != torch.bfloat16 or cache.ndim != 3 or cache.stride(-1) != 1:
        return False
    if (cache.stride(0) & 7) != 0 or (cache.stride(1) & 7) != 0:
        return False

    xgmi = getattr(getattr(tp_group, "device_communicator", None), "xgmi_ar_comm", None)
    if xgmi is None or xgmi.disabled or not hasattr(xgmi, "_c_mk_blk"):
        return False

    n_spec = getattr(spec, "_active_n_spec", spec.num_speculative_steps)
    anchor_idx = getattr(spec, "_active_anchor_idx", spec._anchor_idx)
    org_vocab_size = int(model.logits_processor.org_vocab_size)
    vocab_size = int(w2.shape[0])
    start = int(si.org_vocab_start_index)

    input_ids = spec.input_buffers.input_ids
    tokens = spec.draft_tokens
    num_sample = num_reqs * n_spec
    idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
    temp = spec.temperature
    seeds = spec.seeds

    if (
        input_ids.dtype not in (torch.int32, torch.int64)
        or anchor_idx.dtype not in (torch.int32, torch.int64)
        or tokens.dtype not in (torch.int32, torch.int64)
        or idx_map.dtype not in (torch.int32, torch.int64)
        or sample_pos.dtype not in (torch.int32, torch.int64)
        or temp.dtype != torch.float32
        or seeds.dtype != torch.int64
        or not (input_ids.is_contiguous() and anchor_idx.is_contiguous())
        or not (temp.is_contiguous() and seeds.is_contiguous())
        or tokens.stride(-1) != 1
        or idx_map.stride(-1) != 1
        or sample_pos.stride(-1) != 1
    ):
        return False
    if row_mapping is not None and (
        row_mapping.dtype not in (torch.int32, torch.int64) or not row_mapping.is_contiguous()
    ):
        return False

    # Step 1: Vocab-sharded draft base logits in natural batch order (ZERO pre-gather!).
    # Hits 135us hip_bf16_lm_head for num_sample <= 16 (B=1 K<=10, B=2 K<=7).
    send_hidden = head_hidden[spec.sample_indices[:num_sample]]
    local_base = model.compute_draft_logits_local(send_hidden)
    if (
        local_base is None
        or local_base.dtype != torch.bfloat16
        or local_base.stride(-1) != 1
    ):
        return False

    n_local = int(local_base.shape[-1])
    if (
        n_local <= 0
        or n_local > 16160
        or (n_local & 7) != 0
        or n_local * 8 != org_vocab_size
        or start + n_local > vocab_size
        or cache.shape[-1] < org_vocab_size
    ):
        return False

    local_base_3d = local_base.view(num_reqs, n_spec, n_local)
    w2_shard = w2[start : start + n_local]

    if num_reqs < 8:
        num_local_reqs = 1 if tp_rank < num_reqs else 0
        send_splits = [n_spec if o < num_reqs else 0 for o in range(8)]
    else:
        num_local_reqs = num_reqs >> 3
        send_splits = [num_local_reqs * n_spec] * 8

    num_local_rows = num_local_reqs * n_spec
    out_scratch, recv_scratch = _get_scratch(local_base.device, n_local, max(num_sample, 8 * num_local_rows))
    local_logits_out = out_scratch[:num_sample]

    logger.info_once(
        "Wave 16.5 1-launch persistent VGPR-cached probabilistic xGMI Markov active: "
        "num_reqs=%d, n_spec=%d, n_local=%d (ZERO w2 re-reads, ZERO all_gather!)",
        num_reqs, n_spec, n_local,
    )

    # Step 2: 1-launch persistent VGPR-cached probabilistic xGMI Markov!
    # Writes draft_tokens[:num_reqs, :n_spec] on ALL 8 ranks AND writes owner-sorted
    # pre-temperature BF16 logits into local_logits_out.
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.run_markov_prob_persistent_256_v16(
        ctypes.c_void_p(w1.data_ptr()),
        ctypes.c_void_p(w2_shard.data_ptr()),
        ctypes.c_void_p(local_base_3d.data_ptr()),
        ctypes.c_int64(int(local_base_3d.stride(0))),
        ctypes.c_int64(int(local_base_3d.stride(1))),
        ctypes.c_void_p(local_logits_out.data_ptr()),
        ctypes.c_int64(int(local_logits_out.stride(0))),
        ctypes.c_void_p(input_ids.data_ptr()),
        ctypes.c_void_p(anchor_idx.data_ptr()),
        ctypes.c_void_p(idx_map.data_ptr()),
        ctypes.c_int64(int(idx_map.stride(0))),
        ctypes.c_void_p(sample_pos.data_ptr()),
        ctypes.c_int64(int(sample_pos.stride(0))),
        ctypes.c_void_p(temp.data_ptr()),
        ctypes.c_void_p(seeds.data_ptr()),
        ctypes.c_void_p(tokens.data_ptr()),
        ctypes.c_int64(int(tokens.stride(0))),
        xgmi._c_mk_blk, xgmi._c_mk_ep, xgmi._c_mk_sync,
        xgmi._c_loc_mk0, xgmi._c_loc_mk1, xgmi._c_loc_mk2,
        xgmi._c_p0_mk0, xgmi._c_p1_mk1, xgmi._c_p2_mk2,
        xgmi._c_loc_fl5, xgmi._c_p0_fl5, xgmi._c_p1_fl5, xgmi._c_p2_fl5,
        int(num_reqs), int(n_spec), int(n_local), int(start), int(vocab_size),
        1 if input_ids.dtype == torch.int32 else 0,
        1 if anchor_idx.dtype == torch.int32 else 0,
        1 if tokens.dtype == torch.int32 else 0,
        1 if idx_map.dtype == torch.int32 else 0,
        1 if sample_pos.dtype == torch.int32 else 0,
        stream,
    )

    # Step 3 & 4: PyNCCL all_to_all_single (~35us at B=1, sends only to owner ranks!)
    # beats broadcast AllGather (~160us) on MI250 by -0.14ms/step; optional xGMI AG toggle kept.
    use_xgmi_ag = (
        1 <= num_reqs <= 4
        and os.environ.get("VLLM_DSV41_MARKOV_PROB_XGMI_AG", "0") == "1"
        and xgmi.should_use_all_gather(local_logits_out[:n_spec], dim=0)
    )
    if use_xgmi_ag:
        logger.info_once(
            "Wave 16.5 persistent prob xGMI Markov + direct-xGMI AllGather active: "
            "num_reqs=%d, n_spec=%d (ZERO RCCL all_to_all, ZERO all_gather!)",
            num_reqs, n_spec,
        )
        rmap_ptr = ctypes.c_void_p(row_mapping.data_ptr()) if row_mapping is not None else ctypes.c_void_p(0)
        rmap_i32 = 1 if (row_mapping is not None and row_mapping.dtype == torch.int32) else 0
        for r in range(num_reqs):
            req_slice = local_logits_out[r * n_spec : (r + 1) * n_spec]
            recv_r = xgmi.all_gather(req_slice, dim=0)
            if tp_rank == r:
                lib.scatter_a2a_draft_logits_v16(
                    ctypes.c_void_p(recv_r.data_ptr()),
                    ctypes.c_void_p(cache.data_ptr()),
                    ctypes.c_int64(int(cache.stride(0)) // 8),
                    ctypes.c_int64(int(cache.stride(1)) // 8),
                    rmap_ptr,
                    ctypes.c_void_p(idx_map.data_ptr()),
                    ctypes.c_int64(int(idx_map.stride(0))),
                    int(r),
                    1,
                    int(n_spec),
                    int(n_local // 8),
                    1 if idx_map.dtype == torch.int32 else 0,
                    rmap_i32,
                    stream,
                )
        return True

    # B=8, 16 or K>8: single PyNCCL all-to-all vocab exchange + fused scatter (~11us)
    recv = recv_scratch[: 8 * num_local_rows]
    recv_splits = [num_local_rows] * 8
    pynccl_comm = get_tp_pynccl_comm()
    if pynccl_comm is not None:
        pynccl_comm.all_to_all_single(recv, local_logits_out, recv_splits, send_splits)
    else:
        torch.distributed.all_to_all_single(
            recv,
            local_logits_out,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=tp_group.device_group,
        )

    if num_local_reqs > 0:
        rmap_ptr = ctypes.c_void_p(row_mapping.data_ptr()) if row_mapping is not None else ctypes.c_void_p(0)
        rmap_i32 = 1 if (row_mapping is not None and row_mapping.dtype == torch.int32) else 0
        lib.scatter_a2a_draft_logits_v16(
            ctypes.c_void_p(recv.data_ptr()),
            ctypes.c_void_p(cache.data_ptr()),
            ctypes.c_int64(int(cache.stride(0)) // 8),
            ctypes.c_int64(int(cache.stride(1)) // 8),
            rmap_ptr,
            ctypes.c_void_p(idx_map.data_ptr()),
            ctypes.c_int64(int(idx_map.stride(0))),
            int(tp_rank),
            int(num_local_reqs),
            int(n_spec),
            int(n_local // 8),
            1 if idx_map.dtype == torch.int32 else 0,
            rmap_i32,
            stream,
        )

    return True
