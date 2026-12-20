"""Distribute replicated DeepSeek V4.1 prefill indexer rows over TP ranks (any row count).
Wave 12: Supports ALL 8 indexer layers at up to 1M context:
  - select_owned_rows: Layers 2, 8, 14 (no candidates)
  - select_owned_rows_with_candidates: Layer 20 (writes candidate_blocks + topk_indices)
  - select_owned_cand_rows: Layers 24, 28, 32, 36 (gathered K fallback)
  - select_owned_cand_rows_paged (NEW Wave 12!): Layers 24, 28, 32, 36 reading DIRECTLY
    from paged kv_cache (ZERO cp_gather on Layers 24-36 -> saves 13.37 ms at 1M!)
"""

import ctypes
import torch
import torch.nn.functional as F


def select_indices(score, q, kv, weights, starts, ends, output, topk90a=None, single_req=False):
    logits = score(q, kv, weights, starts, ends)
    rows, topk = output.shape
    if (
        single_req
        and topk90a is not None
        and topk == 512
        and rows <= 64
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and (logits.stride(0) % 4) == 0
        and (logits.data_ptr() % 16) == 0
        and logits.shape[1] <= 64 * 16384
    ):
        topk90a.top_k_per_row_decode_512_regs(
            logits, 1, ends.to(torch.int32).contiguous().unsqueeze(-1), output
        )
        return
    torch.ops._C.top_k_per_row_prefill(
        logits, starts, ends, output, q.shape[0], logits.stride(0), logits.stride(1),
        output.shape[1],
    )


def _pad_rows(size, q, weights, starts, ends, extra=None):
    rows = q.shape[0]
    rem = rows % size
    pad = (size - rem) if rem else 0
    padded_rows = rows + pad
    if pad:
        q_use = F.pad(q, (0, 0, 0, 0, 0, pad))
        w_use = F.pad(weights, (0, 0, 0, pad))
        s_use = F.pad(starts, (0, pad), value=0)
        e_use = F.pad(ends, (0, pad), value=0)
        ex_use = F.pad(extra, (0, 0, 0, pad), value=-1) if extra is not None else None
    else:
        q_use, w_use, s_use, e_use, ex_use = q, weights, starts, ends, extra
    return padded_rows, q_use, w_use, s_use, e_use, ex_use


def select_owned_rows(score, q, kv, weights, starts, ends, output, group, topk90a=None, single_req=False):
    size = group.world_size
    rows, topk = output.shape
    padded_rows, q_use, w_use, s_use, e_use, _ = _pad_rows(size, q, weights, starts, ends)

    owner = slice(group.rank_in_group, None, size)
    per_rank = padded_rows // size
    mine = output.new_full((per_rank, topk), -1)
    select_indices(
        score,
        q_use[owner].contiguous(),
        kv,
        w_use[owner].contiguous(),
        s_use[owner].contiguous(),
        e_use[owner].contiguous(),
        mine,
        topk90a=topk90a,
        single_req=single_req,
    )
    gathered = group.all_gather(mine, dim=0)
    unstrided = gathered.view(size, per_rank, topk).transpose(0, 1).reshape(padded_rows, topk)
    output.copy_(unstrided[:rows])


def select_owned_rows_with_candidates(
    score, q, kv, weights, starts, ends, output, candidates_out,
    candidate_block_size, select_cand_fn, group, topk90a=None, single_req=False,
):
    """TP8-sharded Layer 20 prefill indexer: computes dense MQA logits, candidate_blocks,
    and top-512 on 1/8 of rows per rank, then all-gathers both topk_indices and candidates."""
    size = group.world_size
    rows, topk = output.shape
    k_cand = candidates_out.shape[1]
    padded_rows, q_use, w_use, s_use, e_use, _ = _pad_rows(size, q, weights, starts, ends)

    owner = slice(group.rank_in_group, None, size)
    per_rank = padded_rows // size
    q_m = q_use[owner].contiguous()
    w_m = w_use[owner].contiguous()
    s_m = s_use[owner].contiguous()
    e_m = e_use[owner].contiguous()

    logits = score(q_m, kv, w_m, s_m, e_m)
    mine_cand = candidates_out.new_full((per_rank, k_cand), -1)
    if (
        single_req
        and topk90a is not None
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and candidate_block_size >= 1
    ):
        topk90a.candidate_blocks(
            logits, e_m.to(torch.int32).contiguous(), 1, int(candidate_block_size), mine_cand
        )
    else:
        select_cand_fn(
            logits, s_m, e_m, k_cand, candidate_block_size, mine_cand,
        )
    mine_tk = output.new_full((per_rank, topk), -1)
    if (
        single_req
        and topk90a is not None
        and topk == 512
        and per_rank <= 64
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and (logits.stride(0) % 4) == 0
        and (logits.data_ptr() % 16) == 0
        and logits.shape[1] <= 64 * 16384
    ):
        topk90a.top_k_per_row_decode_512_regs(
            logits, 1, e_m.to(torch.int32).contiguous().unsqueeze(-1), mine_tk
        )
    else:
        torch.ops._C.top_k_per_row_prefill(
            logits, s_m, e_m, mine_tk, per_rank, logits.stride(0), logits.stride(1), topk,
        )
    del logits

    mine_both = torch.cat([mine_tk, mine_cand], dim=1).contiguous()
    gathered = group.all_gather(mine_both, dim=0)
    unstrided = gathered.view(size, per_rank, topk + k_cand).transpose(0, 1).reshape(padded_rows, topk + k_cand)
    output.copy_(unstrided[:rows, :topk])
    candidates_out.copy_(unstrided[:rows, topk:])


def select_owned_cand_rows(
    hip_idx_lib, topk90a, q, kv, weights, starts, ends, candidates_in,
    candidate_block_size, output, group,
):
    """TP8-sharded Layers 24/28/32/36 prefill indexer (gathered K fallback)."""
    size = group.world_size
    rows, topk = output.shape
    k_cand = candidates_in.shape[1]
    compact_len = k_cand * candidate_block_size
    padded_rows, q_use, w_use, s_use, e_use, c_use = _pad_rows(
        size, q, weights, starts, ends, extra=candidates_in
    )

    owner = slice(group.rank_in_group, None, size)
    per_rank = padded_rows // size
    q_m = q_use[owner].contiguous()
    w_m = w_use[owner].float().contiguous()
    s_m = s_use[owner].to(torch.int32).contiguous()
    e_m = e_use[owner].to(torch.int32).contiguous()
    c_m = c_use[owner].to(torch.int32).contiguous()

    k_fp8, k_scale = kv
    k_c = k_fp8 if k_fp8.is_contiguous() else k_fp8.contiguous()
    ks_c = k_scale.reshape(-1).float().contiguous()

    c_logits = torch.empty((per_rank, compact_len), dtype=torch.float32, device=q_m.device)
    c_ids = torch.empty((per_rank, compact_len), dtype=torch.int32, device=q_m.device)
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    hip_idx_lib.run_fp8_mqa_cand_logits_mfma_v11(
        ctypes.c_void_p(q_m.data_ptr()),
        ctypes.c_void_p(k_c.data_ptr()),
        ctypes.c_void_p(ks_c.data_ptr()),
        ctypes.c_void_p(w_m.data_ptr()),
        ctypes.c_void_p(s_m.data_ptr()),
        ctypes.c_void_p(e_m.data_ptr()),
        ctypes.c_void_p(c_m.data_ptr()),
        ctypes.c_void_p(c_logits.data_ptr()),
        ctypes.c_void_p(c_ids.data_ptr()),
        int(per_rank), int(k_c.shape[0]), int(k_cand), int(candidate_block_size),
        ctypes.c_int64(q_m.stride(0)), ctypes.c_int64(k_c.stride(0)),
        ctypes.c_int64(w_m.stride(0)), ctypes.c_int64(c_m.stride(0)), st,
    )
    row_lens = (e_m - s_m).clamp_(min=0).contiguous()
    mine = output.new_full((per_rank, topk), -1)
    topk90a.compact_top_k_512_regs(c_logits, c_ids, row_lens, 1, mine)
    gathered = group.all_gather(mine, dim=0)
    unstrided = gathered.view(size, per_rank, topk).transpose(0, 1).reshape(padded_rows, topk)
    output.copy_(unstrided[:rows])


def select_owned_cand_rows_paged(
    hip_idx_lib, topk90a, q, kv_val, kv_sc, kv_stride_blk, sc_stride_blk,
    block_size, num_blocks, shuffle,
    block_table, cu_seq_lens, token_to_seq, total_seq_lens,
    weights, starts, ends, candidates_in,
    candidate_block_size, output, group,
):
    """Wave 12: Direct Paged TP8-sharded Layers 24/28/32/36 prefill indexer (ZERO cp_gather!)."""
    size = group.world_size
    rows, topk = output.shape
    k_cand = candidates_in.shape[1]
    compact_len = k_cand * candidate_block_size
    padded_rows, q_use, w_use, s_use, e_use, c_use = _pad_rows(
        size, q, weights, starts, ends, extra=candidates_in
    )

    owner = slice(group.rank_in_group, None, size)
    per_rank = padded_rows // size
    q_m = q_use[owner].contiguous()
    w_m = w_use[owner].float().contiguous()
    s_m = s_use[owner].to(torch.int32).contiguous()
    e_m = e_use[owner].to(torch.int32).contiguous()
    c_m = c_use[owner].to(torch.int32).contiguous()

    bt_c = block_table if (block_table.dtype == torch.int32 and block_table.is_contiguous()) else block_table.to(torch.int32).contiguous()
    cu_c = cu_seq_lens if (cu_seq_lens.dtype == torch.int32 and cu_seq_lens.is_contiguous()) else cu_seq_lens.to(torch.int32).contiguous()
    t2s_c = token_to_seq if (token_to_seq.dtype == torch.int32 and token_to_seq.is_contiguous()) else token_to_seq.to(torch.int32).contiguous()
    num_batches = int(cu_c.shape[0] - 1)

    c_logits = torch.empty((per_rank, compact_len), dtype=torch.float32, device=q_m.device)
    c_ids = torch.empty((per_rank, compact_len), dtype=torch.int32, device=q_m.device)
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    hip_idx_lib.run_fp8_mqa_cand_logits_paged_prefill_v12(
        ctypes.c_void_p(q_m.data_ptr()),
        ctypes.c_void_p(kv_val.data_ptr()),
        ctypes.c_void_p(kv_sc.data_ptr()),
        ctypes.c_void_p(w_m.data_ptr()),
        ctypes.c_void_p(s_m.data_ptr()),
        ctypes.c_void_p(e_m.data_ptr()),
        ctypes.c_void_p(c_m.data_ptr()),
        ctypes.c_void_p(bt_c.data_ptr()),
        ctypes.c_void_p(cu_c.data_ptr()),
        ctypes.c_void_p(t2s_c.data_ptr()),
        ctypes.c_void_p(c_logits.data_ptr()),
        ctypes.c_void_p(c_ids.data_ptr()),
        int(per_rank), int(total_seq_lens), int(num_batches), int(block_size),
        int(bt_c.shape[1]), int(num_blocks), int(k_cand), int(candidate_block_size),
        int(1 if shuffle else 0),
        ctypes.c_int64(q_m.stride(0)), ctypes.c_int64(kv_stride_blk), ctypes.c_int64(sc_stride_blk),
        ctypes.c_int64(w_m.stride(0)), ctypes.c_int64(c_m.stride(0)), ctypes.c_int64(bt_c.stride(0)),
        st,
    )
    row_lens = (e_m - s_m).clamp_(min=0).contiguous()
    mine = output.new_full((per_rank, topk), -1)
    topk90a.compact_top_k_512_regs(c_logits, c_ids, row_lens, 1, mine)
    gathered = group.all_gather(mine, dim=0)
    unstrided = gathered.view(size, per_rank, topk).transpose(0, 1).reshape(padded_rows, topk)
    output.copy_(unstrided[:rows])
