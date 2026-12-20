# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
from dataclasses import dataclass
from typing import Any, cast

import torch

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.kv_transfer.kv_connector.utils import (
    kv_connector_may_load_foreign_kv,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import (
    RocmSparseAttnIndexer,
    RocmSparseMQAIndexer,
)
from vllm.models.deepseek_v41.amd.ops.sparse_indexer import Gfx942SparseAttnIndexer
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Attention,
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
    _replace_layer_index,
)
from vllm.models.deepseek_v41.common.ops import (
    combine_topk_swa_indices,
    dequantize_and_gather_k_cache,
)
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLABackend,
    DeepseekV4SparseMLAMetadataBuilder,
    DeepseekV41SparseSWAMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.rocm import _ON_GFX950
from vllm.triton_utils import tl, triton
from vllm.utils.multi_stream_utils import execute_in_parallel
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_swa import (
    DeepseekSparseSWABackend,
    DeepseekSparseSWAMetadata,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    build_prefill_topk_dense_slots,
    build_prefill_topk_ragged_indices,
    build_ragged_indices_from_dense,
    rocm_inv_rope_einsum,
    rocm_inverse_rope_mxfp8_rows,
    rocm_inverse_rope_rows_,
    rocm_mxfp8_wo_a_bmm,
    rocm_sparse_attn_decode,
    rocm_sparse_attn_prefill,
    try_hip_sparse_attn_prefill_paged_8h,
)
from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
    rocm_mxfp4_indexer_k_store,
    rocm_mxfp4_indexer_q_quant,
)
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)


def _trust_dsv4_extra_cache_nan_free(
    kv_cache_dtype: str,
    has_foreign_kv_writer: bool,
    has_extra_cache: bool,
) -> bool:
    return (
        _ON_GFX950
        and kv_cache_dtype == "fp8_ds_mla"
        and not has_foreign_kv_writer
        and has_extra_cache
    )


def _aiter_sparse_mla_enabled(has_foreign_kv_writer: bool) -> bool:
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_triton_sparse_mla_enabled():
        return False
    # The aiter kernel does not scrub NaNs, so like the trust check above it
    # needs a cache only the canonical writer has touched.
    if has_foreign_kv_writer:
        logger.warning_once(
            "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA is ignored with a KV "
            "connector that may load non-canonical KV; DeepSeek V4 keeps the "
            "Triton sparse attention."
        )
        return False
    return True


def _build_indptr_from_lengths(lengths: torch.Tensor) -> torch.Tensor:
    lengths = lengths.to(dtype=torch.int32).contiguous()
    indptr = torch.zeros(lengths.shape[0] + 1, dtype=torch.int32, device=lengths.device)
    torch.cumsum(lengths, dim=0, out=indptr[1:])
    return indptr


def apply_pre_quantized_block_scaled_mm(
    linear: torch.nn.Module,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
) -> torch.Tensor:
    """Block-scaled fp8 GEMM on pre-quantized activations.

    The fused q/kv norm kernel writes fp8 qr + per-1x128 scales; this
    drives the linear's block-scaled GEMM directly with them, bypassing
    apply_weights which would re-quantize the fp8 input. Only valid for
    the wq_b-style column/replicated linears: their output is the local
    TP shard, so no all-reduce is needed.
    """
    from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
        FP8BlockParams,
    )

    params = FP8BlockParams.from_layer(linear)
    weight_scale = (
        params.weight_scale
        if params.weight_scale_inv is None
        else params.weight_scale_inv
    )
    kernel = linear.quant_method.fp8_linear
    out = kernel.apply_block_scaled_mm(
        A=x_fp8, B=params.weight, As=x_scale, Bs=weight_scale
    )
    return out.to(dtype=kernel.config.out_dtype)


@triton.jit
def _compute_topk_lens_kernel(
    topk_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    topk,
    is_valid_token_ptr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    is_valid_token = tl.load(is_valid_token_ptr + token_idx)

    count = tl.zeros((), dtype=tl.int32)
    for i in range(0, topk, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        mask = offset < topk
        local_idx = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + offset,
            mask=mask,
            other=-1,
        )
        count += tl.sum((local_idx >= 0).to(tl.int32), axis=0)

    tl.store(topk_lens_ptr + token_idx, tl.where(is_valid_token, count, 0))


@triton.jit
def _pack_global_topk_ragged_kernel(
    global_topk_ragged_ptr,
    topk_indptr_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    token_to_req_indices_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    topk,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    offset = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    out_start = tl.load(topk_indptr_ptr + token_idx)
    out_end = tl.load(topk_indptr_ptr + token_idx + 1)
    out_len = out_end - out_start
    if block_idx * BLOCK_SIZE >= out_len:
        return

    req_idx = tl.load(token_to_req_indices_ptr + token_idx)
    mask = (offset < out_len) & (offset < topk)
    local_idx = tl.load(
        topk_indices_ptr + token_idx * topk_indices_stride + offset,
        mask=mask,
        other=-1,
    )
    valid = mask & (local_idx >= 0)
    block_indices = local_idx // block_size
    block_numbers = tl.load(
        block_table_ptr + req_idx * block_table_stride + block_indices,
        mask=valid,
        other=0,
    )
    block_offsets = local_idx % block_size
    slot_ids = tl.where(valid, block_numbers * block_size + block_offsets, -1)
    tl.store(global_topk_ragged_ptr + out_start + offset, slot_ids, mask=mask)



def _dsv41_aux_parallel_enabled() -> bool:
    """dsv41 round 5 kill switch for the csa2 side-stream fork."""
    import os as _os

    return not (
        _os.environ.get("VLLM_DSV41_NO_AUX_PARALLEL", "0") == "1"
        or _os.path.exists("/data/prof/nopar")
    )


# ---- round-6 op-level bitwise diagnostics (env VLLM_DSV41_OPS_DIAG=<prefix>) --
import hashlib as _ops_hashlib
import json as _ops_json
import os as _ops_os

_OPS_DIAG = _ops_os.environ.get("VLLM_DSV41_OPS_DIAG")
_OPS_CUR: dict = {}


def _ops_capturing() -> bool:
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _ops_enabled() -> bool:
    return bool(_OPS_DIAG) and not _ops_os.path.exists("/data/prof/ops_off")


def _ops_prefix(module) -> str:
    for attr in ("prefix", "layer_name"):
        v = getattr(module, attr, None)
        if isinstance(v, str) and v:
            return v
    return f"{type(module).__name__}#{id(module) % 100000}"


def _ops_begin(module) -> None:
    if not _ops_enabled():
        return
    p = _ops_prefix(module)
    _OPS_CUR[p] = _OPS_CUR.get(p, -1) + 1


def _ops_i(v, default=0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _ops_fp(t):
    """Bitwise fingerprint of a tensor (or QuantizedActivation)."""
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        if hasattr(t, "data") and hasattr(t, "scale"):
            return {"q": _ops_fp(t.data), "s": _ops_fp(t.scale)}
        return {"type": type(t).__name__}
    try:
        b = t.detach()
        f = b.float()
        raw = b.reshape(-1).contiguous()
        if raw.dtype != torch.uint8:
            raw = raw.view(torch.uint8)
        u8 = raw.cpu().numpy().tobytes()
        rec = {
            "h": _ops_hashlib.sha1(u8).hexdigest()[:16],
            "absmax": round(float(f.abs().max()), 7) if f.numel() else 0.0,
            "rms": round(float(f.pow(2).mean().sqrt()), 9) if f.numel() else 0.0,
            "shape": [int(x) for x in t.shape],
            "dtype": str(t.dtype).replace("torch.", ""),
        }
        # round 7: small integer tensors (top-k index rows) keep their values,
        # so the decode selection can be compared position by position with
        # the fresh prefill's selection, not just by hash.
        try:
            if t.dtype in (
                torch.int32, torch.int64, torch.int16, torch.int8,
                torch.uint8, torch.bool,
            ) and t.numel() <= 1024:
                rec["vals"] = [int(x) for x in t.detach().reshape(-1).tolist()]
        except Exception:
            pass
        # round 7: per-row stats so a prefill row can be compared with the
        # decode row at the same position (whole-tensor sha1 only matches when
        # the batch size is identical, which decode vs prefill never is).
        try:
            g = f.reshape(f.shape[0], -1) if f.dim() >= 1 else f.reshape(1, -1)
            rec["rows"] = int(g.shape[0])
            rec["last_rms"] = round(float(g[-1].pow(2).mean().sqrt()), 7)
            rec["last_fp"] = round(float(g[-1][:8].sum()), 6)
            rec["last_absmax"] = round(float(g[-1].abs().max()), 7)
            if g.shape[0] <= 8:
                rec["rows_rms"] = [round(float(x.pow(2).mean().sqrt()), 7) for x in g]
                rec["rows_fp"] = [round(float(x[:8].sum()), 6) for x in g]
                rec["rows_absmax"] = [round(float(x.abs().max()), 7) for x in g]
        except Exception:
            pass
        return rec
    except Exception as e:  # pragma: no cover
        return {"err": repr(e)}


def _ops_write(rec) -> None:
    """Append one record; a diag failure must never take the model down."""
    try:
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_initialized()
            else 0
        )
        with open(f"{_OPS_DIAG}.rank{rank}.jsonl", "a") as f:
            f.write(_ops_json.dumps(rec) + "\n")
    except Exception:
        pass


def _ops_op(module, tag: str, t) -> None:
    if not _ops_enabled() or _ops_capturing():
        return
    if isinstance(t, torch.Tensor) and t.numel() > 8_000_000:
        return  # warmup-sized batch; not what we are comparing
    try:
        p = _ops_prefix(module)
        rec = {"p": p, "c": _OPS_CUR.get(p, -1), "tag": tag, "t": _ops_fp(t)}
    except Exception:
        return
    _ops_write(rec)
    # round 7: last-row fingerprint. Decode rows are [1, ...] while a fresh
    # prefill of the same prefix is [T, ...]; whole-tensor hashes are not
    # comparable, but the last row must be bitwise identical at the same
    # position. This is what pinpoints the first op that really differs.
    try:
        if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] >= 2:
            row = t[-1:]
            if row.numel() <= 1_000_000:
                _ops_write({"p": p, "c": _OPS_CUR.get(p, -1),
                            "tag": tag + "_L", "t": _ops_fp(row)})
    except Exception:
        pass


def _ops_req_meta(module, tag: str, **kw) -> None:
    if not _ops_enabled() or _ops_capturing():
        return
    try:
        p = _ops_prefix(module)
        rec = {"p": p, "c": _OPS_CUR.get(p, -1), "tag": tag}
        for k, v in kw.items():
            if isinstance(v, torch.Tensor):
                v = (
                    [int(x) for x in v.reshape(-1).tolist()]
                    if v.numel() <= 64
                    else f"tensor{tuple(v.shape)}"
                )
            elif isinstance(v, (list, tuple)):
                v = [
                    x if isinstance(x, (int, float, str, bool)) else _ops_i(x)
                    for x in v
                ]
            elif not isinstance(v, (int, float, str, bool)) and v is not None:
                v = str(v)
            rec[k] = v
    except Exception:
        return
    _ops_write(rec)


# ---- end round-6 ops diag --------------------------------------------------



def compute_global_topk_ragged_indices_and_indptr(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # On gfx942 with --monokernel, a decode batch of up to 16
    # rows is packed with one launch instead of 4 (topk_pack.py). Other
    # batches return None there and take the function below.
    from vllm.models.deepseek_v41.amd.ops import topk_pack

    fused = topk_pack.pack(
        topk_indices,
        token_to_req_indices,
        block_table,
        block_size,
        is_valid_token,
    )
    if fused is not None:
        return fused
    return _compute_global_topk_ragged_indices_and_indptr_old(
        topk_indices,
        token_to_req_indices,
        block_table,
        block_size,
        is_valid_token,
    )


def _compute_global_topk_ragged_indices_and_indptr_old(
    topk_indices: torch.Tensor,
    token_to_req_indices: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    is_valid_token: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    topk_indices = topk_indices.reshape(topk_indices.shape[0], -1).contiguous()
    num_tokens = topk_indices.shape[0]
    topk = topk_indices.shape[1]

    topk_lens = torch.empty(num_tokens, dtype=torch.int32, device=topk_indices.device)
    _compute_topk_lens_kernel[(num_tokens,)](
        topk_lens,
        topk_indices,
        topk_indices.stride(0),
        topk,
        is_valid_token,
        TRITON_BLOCK_SIZE=1024,
    )

    topk_indptr = _build_indptr_from_lengths(topk_lens)
    global_topk_ragged = torch.empty(
        num_tokens * topk,
        dtype=torch.int32,
        device=topk_indices.device,
    )
    if global_topk_ragged.numel() > 0:
        block = 128
        _pack_global_topk_ragged_kernel[(num_tokens, triton.cdiv(topk, block))](
            global_topk_ragged,
            topk_indptr,
            topk_indices,
            topk_indices.stride(0),
            token_to_req_indices,
            block_table,
            block_table.stride(0),
            block_size,
            topk,
            BLOCK_SIZE=block,
        )
    return global_topk_ragged, topk_indptr, topk_lens


def _copy_ragged_to_graph_buffers(
    ragged_indices: torch.Tensor,
    ragged_indptr: torch.Tensor,
    ragged_indices_buffer: torch.Tensor,
    ragged_indptr_buffer: torch.Tensor,
    num_rows: int,
    max_entries_per_row: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy dynamic ragged metadata into persistent CUDA graph buffers.

    FULL decode graphs capture kernel argument addresses. Keep the returned
    tensors backed by stable storage, while indptr continues to bound reads.
    """
    indptr_out = ragged_indptr_buffer[: num_rows + 1]
    indptr_out.copy_(ragged_indptr, non_blocking=True)

    max_entries = max(num_rows * max_entries_per_row, 1)
    ragged_out = ragged_indices_buffer[:max_entries]
    source_entries = ragged_indices.numel()
    if source_entries > 0:
        ragged_out[:source_entries].copy_(ragged_indices, non_blocking=True)
    if _ON_GFX950:
        # Preserve the graph-stable base pointer while exposing source capacity
        # to the sync-free split selector; indptr still carries the true NNZ.
        ragged_out = ragged_out[: max(source_entries, 1)]
    return ragged_out, indptr_out


# (ragged_indices, ragged_indptr, lens) as consumed by rocm_sparse_attn_decode.
_TopkRagged = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass
class DeepseekV41ROCMAiterSparseSWAMetadata(DeepseekSparseSWAMetadata):
    decode_swa_ragged_indices: torch.Tensor | None = None
    decode_swa_ragged_indptr: torch.Tensor | None = None
    # Built only for the aiter prefill, which reads the SWA cache in place.
    prefill_swa_ragged_indices: torch.Tensor | None = None
    prefill_swa_ragged_indptr: torch.Tensor | None = None


class DeepseekV41ROCMAiterMLASparseMetadataBuilder(DeepseekV4SparseMLAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            # Per-token request ownership and compressed slot mappings are built
            # from device query boundaries into persistent buffers.
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)


class DeepseekV41ROCMAiterSparseSWAMetadataBuilder(DeepseekV41SparseSWAMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        spec_config = vllm_config.speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            # SWA indices, lengths, and request ownership are built from device
            # query boundaries and copied into persistent ragged buffers.
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    # Keep fused multi-step decode disabled until update_draft_decode_metadata()
    # also refreshes the ROCm-specific ragged SWA indices and indptrs.
    supports_draft_decode_metadata_update = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        # The non-causal (DSpark draft) path widens each token's SWA index list
        # to ``noncausal_index_width`` (>= window_size), so size the persistent
        # ragged buffer to the wider bound to cover both causal and non-causal.
        swa_index_width = max(self.window_size, self.noncausal_index_width)
        self.decode_swa_ragged_indices_buffer = torch.empty(
            max_tokens * swa_index_width,
            dtype=torch.int32,
            device=self.device,
        )
        self.decode_swa_ragged_indptr_buffer = torch.empty(
            max_tokens + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self._use_aiter_sparse_mla = _aiter_sparse_mla_enabled(
            kv_connector_may_load_foreign_kv(self.vllm_config)
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        replay_start: torch.Tensor | None = None,
    ) -> DeepseekV41ROCMAiterSparseSWAMetadata:
        # On gfx942 and gfx950 with --monokernel, a decode batch gets this
        # metadata from one launch instead of 8 launches per SWA group
        # (swa_decode_meta.py). Other batches return None there and take
        # the build below.
        from vllm.models.deepseek_v41.amd.ops import swa_decode_meta

        fused = swa_decode_meta.build(
            self,
            common_prefix_len,
            common_attn_metadata,
            fast_build,
            replay_start,
            DeepseekV41ROCMAiterSparseSWAMetadata,
        )
        if fused is not None:
            return fused
        base = super().build(
            common_prefix_len=common_prefix_len,
            common_attn_metadata=common_attn_metadata,
            fast_build=fast_build,
            replay_start=replay_start,
        )

        prefill_ragged_indices = None
        prefill_ragged_indptr = None
        if (
            self._use_aiter_sparse_mla
            and base.num_prefill_tokens > 0
            and base.prefill_swa_indices is not None
            and base.prefill_swa_lens is not None
        ):
            # Paged-coordinate rows, so every layer's prefill shares one build.
            prefill_ragged_indices, prefill_ragged_indptr = (
                build_ragged_indices_from_dense(
                    base.prefill_swa_indices.reshape(base.num_prefill_tokens, -1),
                    base.prefill_swa_lens,
                )
            )

        ragged_indices = None
        ragged_indptr = None
        if (
            base.num_decode_tokens > 0
            and base.decode_swa_indices is not None
            and base.decode_swa_lens is not None
        ):
            ragged_indices, ragged_indptr = build_ragged_indices_from_dense(
                base.decode_swa_indices.reshape(
                    base.num_decode_tokens, base.decode_swa_width
                ),
                base.decode_swa_lens,
            )
            ragged_indices, ragged_indptr = _copy_ragged_to_graph_buffers(
                ragged_indices,
                ragged_indptr,
                self.decode_swa_ragged_indices_buffer,
                self.decode_swa_ragged_indptr_buffer,
                base.num_decode_tokens,
                base.decode_swa_width,
            )

        return DeepseekV41ROCMAiterSparseSWAMetadata(
            **vars(base),
            decode_swa_ragged_indices=ragged_indices,
            decode_swa_ragged_indptr=ragged_indptr,
            prefill_swa_ragged_indices=prefill_ragged_indices,
            prefill_swa_ragged_indptr=prefill_ragged_indptr,
        )


class DeepseekV41RocmMxfp4Indexer(DeepseekV4Indexer):
    """The indexer on aiter's paged MXFP4 cache: its K store and Q quant write
    in the order aiter's MQA-logits kernel reads, and its layers score with it.
    `_produce_k` and `forward_q` mirror `DeepseekV4Indexer`'s except for
    those two calls."""

    mqa_cls = RocmSparseMQAIndexer
    attn_cls = RocmSparseAttnIndexer

    def _produce_k(
        self,
        latent: torch.Tensor | None,
        positions: torch.Tensor,
        rotary_emb: torch.nn.Module,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict) or latent is None:
            return
        assert self.owns_k
        indexer_metadata = cast(Any, attn_metadata[self.k_cache.prefix])
        k_pre = None
        if (
            latent.ndim >= 2
            and latent.shape[-1] == 512
            and 0 < (latent.numel() // 512) <= 16
            and latent.dtype == torch.bfloat16
            and hasattr(self.wk, "weight")
            and self.wk.weight.dtype == torch.bfloat16
            and getattr(self.wk, "bias", None) is None
            and tuple(self.wk.weight.shape) == (128, 512)
        ):
            from hip_bf16_ops import hip_bf16_to_bf16_smallm
            _lat2 = latent.reshape(-1, 512)
            _k2 = hip_bf16_to_bf16_smallm(_lat2, self.wk.weight)
            if _k2 is not None:
                k_pre = _k2.view(*latent.shape[:-1], 128)
        if k_pre is None:
            k_pre, _ = self.wk(latent)
        rocm_mxfp4_indexer_k_store(
            k_pre,
            positions,
            rotary_emb.cos_sin_cache,
            self.k_norm.weight,
            self.k_norm.variance_epsilon,
            self.k_cache.kv_cache,
            indexer_metadata.slot_mapping,
            self.compress_ratio,
            self.use_fp4_kv,
            num_heads=self.n_head,
        )

    def forward_q(
        self,
        qr: torch.Tensor | QuantizedActivation,
        qr_scale: torch.Tensor | None,
        indexer_weights: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: torch.nn.Module,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        q = self._wq_b_proj(qr, qr_scale).view(-1, self.n_head, self.head_dim)
        (q, q_scale), weights = rocm_mxfp4_indexer_q_quant(
            positions,
            q,
            rotary_emb.cos_sin_cache,
            indexer_weights,
            self.softmax_scale,
            self.n_head**-0.5,
            use_fp4=self.use_fp4_kv,
            weights_out_dtype=self.indexer_weights_dtype,
        )
        return q, q_scale, weights


class DeepseekV41Gfx942Indexer(DeepseekV4Indexer):
    """vLLM's FP8 indexer, whose layers run the gfx942 top-512 launches of
    ops/topk.py on decode steps (ops/sparse_indexer.py). The attention below
    takes it only with --monokernel on gfx942."""

    attn_cls = Gfx942SparseAttnIndexer


def _gfx942_monokernel() -> bool:
    """True with --monokernel on a gfx942 GPU, read from the config of the
    model that is being built. ops.enabled() cannot answer here, because the
    mono decode layers record the flag only after their attention is built."""
    from vllm.platforms.rocm import on_gfx942

    return bool(get_current_vllm_config().kernel_config.monokernel) and on_gfx942()


class DeepseekV41ROCMAiterMLASparseBackend(DeepseekV4SparseMLABackend):
    @staticmethod
    def get_name() -> str:
        return "ROCM_FLASHMLA_SPARSE_DSV41"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [64, 128]

    @staticmethod
    def get_builder_cls() -> type[DeepseekV41ROCMAiterMLASparseMetadataBuilder]:
        return DeepseekV41ROCMAiterMLASparseMetadataBuilder


class DeepseekV41ROCMAiterSparseSWABackend(DeepseekSparseSWABackend):
    @staticmethod
    def get_builder_cls() -> type["DeepseekV41ROCMAiterSparseSWAMetadataBuilder"]:
        return DeepseekV41ROCMAiterSparseSWAMetadataBuilder



import os as _wave4_os

_HIP_QROPE_KV_LIB_ROCM = None
_HIP_QROPE_CS32_ROCM: dict = {}


def _get_hip_qrope_kv_lib_rocm():
    global _HIP_QROPE_KV_LIB_ROCM
    if _HIP_QROPE_KV_LIB_ROCM is False:
        return None
    if _HIP_QROPE_KV_LIB_ROCM is None:
        import ctypes as _ct
        p = _wave4_os.environ.get("VLLM_DSV41_HIP_QROPE_KV_SO", "/experiment/opt_v5/libhip_qnorm_rope_kv_insert.so")
        if _wave4_os.path.exists(p):
            _HIP_QROPE_KV_LIB_ROCM = _ct.CDLL(p)
            logger.info_once("Loaded Wave 4 in-place HIP Q-RoPE+KV-insert library: %s", p)
        else:
            _HIP_QROPE_KV_LIB_ROCM = False
            return None
    return _HIP_QROPE_KV_LIB_ROCM

class DeepseekV41ROCMAiterMLAAttention(DeepseekV4Attention):
    """ROCm sparse MLA attention layer for DeepSeek V4.1."""

    backend_cls = DeepseekV41ROCMAiterMLASparseBackend
    swa_backend_cls = DeepseekV41ROCMAiterSparseSWABackend

    def _indexer_cls(
        self, k_cache: DeepseekV4IndexerCache | None
    ) -> type[DeepseekV4Indexer]:
        if k_cache is not None and k_cache.rocm_mxfp4:
            return DeepseekV41RocmMxfp4Indexer
        if _gfx942_monokernel():
            return DeepseekV41Gfx942Indexer
        return super()._indexer_cls(k_cache)

    def __init__(self, *args, **kwargs):
        vllm_config = args[0] if args else kwargs["vllm_config"]
        super().__init__(*args, **kwargs)
        # CUDA executes WO_A with a quantized grouped-BMM kernel.  ROCm's
        # correctness path below dequantizes WO_A once and uses torch.einsum,
        # so retain the ordinary MXFP8 linear kernel for post-load processing
        # instead of asking for the CUDA-only BMM kernel.
        self.wo_a.is_bmm = False
        # Connectors that restore only whole canonical blocks (e.g. UMBP) keep
        # the NaN-free and aiter sparse MLA fast paths on ROCm.
        self._has_foreign_kv_writer = kv_connector_may_load_foreign_kv(vllm_config)
        # Block scale for the preshuffled weight; None = not preshuffled.
        self._wqa_wkv_scale: torch.Tensor | None = None
        self._wo_b_scale: torch.Tensor | None = None
        self._fused_compressor_weight: torch.Tensor | None
        self.register_buffer("_fused_compressor_weight", None, persistent=False)
        self._fused_compressor_split_sizes: tuple[int, int] | None = None
        # Decode ragged topk metadata is a pure function of the indices its
        # index source published, so every consumer of a source rebuilds the
        # same thing. The source owns one cache per compress ratio, refreshed
        # when it runs; consumers below it read through.
        self._topk_ragged_cache: dict[int, _TopkRagged] = {}
        self._prefill_topk_ragged_cache: dict[
            str, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._prefill_topk_dense_cache: dict[
            str, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._index_source_prefix: str | None = None
        if self.compress_ratio > 0:
            assert self.index_source_layer_id is not None
            self._index_source_prefix = _replace_layer_index(
                self.prefix, self.index_source_layer_id
            )
            if self._index_source_prefix not in self._static_forward_context:
                raise NotImplementedError(
                    f"Index source {self._index_source_prefix} not found on "
                    "this rank; PP splits inside a v4.1 index-sharing group "
                    "are not supported."
                )
        self._use_aiter_sparse_mla = _aiter_sparse_mla_enabled(
            self._has_foreign_kv_writer
        )
        from vllm.platforms.rocm import get_cdna_version as _get_cdna_v
        self._use_hip_prefill_paged = (
            not self._use_aiter_sparse_mla
            and _get_cdna_v() == 2
            and self.kv_cache_dtype == "fp8_ds_mla"
            and __import__("os").environ.get("VLLM_DSV41_HIP_PREFILL_PAGED", "1") == "1"
            and __import__("os").path.exists(
                __import__("os").environ.get(
                    "VLLM_DSV41_HIP_PREFILL_PAGED_SO",
                    "/experiment/opt_v5/libhip_sparse_attn_prefill_paged_v11.so",
                )
            )
        )
        if self.compressor is None and self.indexer is None:
            # Dense layers have nothing to overlap; keep the base serial path.
            self.aux_stream_list = None
        if self.compressor is not None and hasattr(self.compressor, "fused_wkv_wgate"):
            _fww = self.compressor.fused_wkv_wgate
            _orig_fww_fwd = _fww.forward
            def _fast_fww_fwd(x, _m=_fww, _orig=_orig_fww_fwd):
                _w = _m.weight
                if x.ndim == 2 and x.dtype == torch.bfloat16 and _w.dtype == torch.bfloat16:
                    _M = x.shape[0]
                    if 0 < _M <= 128:
                        from hip_bf16_ops import hip_bf16_to_fp32_smallm
                        _out = hip_bf16_to_fp32_smallm(x, _w)
                        if _out is not None:
                            return _out
                    elif _M > 1024:
                        from router_gemm_triton import bf16_to_fp32_router_mm
                        return bf16_to_fp32_router_mm(x.contiguous(), _w.contiguous())
                    if _M > 128:
                        return torch.mm(x, _w.T, out_dtype=torch.float32)
                return _orig(x)
            _fww.forward = _fast_fww_fwd

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        return num_heads

    def prepare_attn_preshuffle(self) -> None:
        from vllm._aiter_ops import rocm_aiter_ops

        if not rocm_aiter_ops.is_enabled():
            return
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            _upcast_e8m0_to_fp32,
        )
        from vllm.model_executor.utils import replace_parameter

        def _prep(linear) -> torch.Tensor | None:
            w = getattr(linear, "weight", None)
            if w is None or w.dim() != 2:
                return None
            # K % 128 (group-128 quant) and N % 16 (shuffle_weight) must hold.
            if w.shape[-1] % 128 != 0 or w.shape[0] % 16 != 0:
                return None
            ws = getattr(linear, "weight_scale_inv", None)  # per-block scale
            if ws is None:
                return None
            if ws.dtype == torch.float8_e8m0fnu:
                ws = _upcast_e8m0_to_fp32(ws).contiguous()
            # Shuffle the weight in place (single weight, no unshuffled copy).
            replace_parameter(
                linear,
                "weight",
                rocm_aiter_ops.shuffle_weight(w.data, layout=(16, 16)),
            )
            return ws

        self._wqa_wkv_scale = _prep(self.fused_wqa_wkv)
        self._wo_b_scale = _prep(self.wo_b)

    def prepare_compressor_gemm_fusion(self) -> bool:
        # V4.1 derives index keys from the source compressor's emitted latent
        # and has no nested ``indexer.compressor``.  Keep the projections
        # separate and use the shared linear/PyTorch correctness path.
        return False

    def _bpre_attn_gemm(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        x: torch.Tensor,
        reduce_tp: bool,
    ) -> torch.Tensor:
        from vllm._aiter_ops import rocm_aiter_ops

        x_fp8, x_scale = rocm_aiter_ops.group_fp8_quant(x, transpose_scale=True)
        out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            x_fp8, weight, x_scale, scale, output_dtype=x.dtype
        )
        if reduce_tp and get_tensor_model_parallel_world_size() > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    def _fused_wqa_wkv_gemm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            self._wqa_wkv_scale is None
            and not self._wq_b_uses_aiter_block_scaled
            and self.q_lora_rank == 1280
            and self.head_dim == 512
            and hidden_states.dim() == 2
            and 0 < hidden_states.shape[0] <= 128
            and hasattr(self.fused_wqa_wkv, "_asm_mxfp8_w")
        ):
            from vllm.model_executor.kernels.linear.mxfp8.emulation import (
                emit_wqa_wkv_partial_marker,
            )
            _mk = emit_wqa_wkv_partial_marker(self.fused_wqa_wkv, hidden_states)
            if _mk is not None:
                return _mk
        if self._wqa_wkv_scale is not None and hidden_states.dim() == 2:
            out = self._bpre_attn_gemm(
                self.fused_wqa_wkv.weight, self._wqa_wkv_scale, hidden_states, False
            )
        else:
            out = super()._fused_wqa_wkv_gemm(hidden_states)
        _ops_op(self, "wqa_wkv_out", out)
        return out

    def _run_parallel_input_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self.indexer is not None and self.compressor is None:
            # Serial: qr must sit on the default stream before the q-side
            # fork below can consume it (ROCm).
            aux_streams = self.aux_stream_list
            self.aux_stream_list = None
            try:
                return super()._run_parallel_input_projections(hidden_states)
            finally:
                self.aux_stream_list = aux_streams
        return super()._run_parallel_input_projections(hidden_states)

    def _wq_b_proj(self, qr, qr_scale):
        out = super()._wq_b_proj(qr, qr_scale)
        _ops_op(self, "wq_b_out", out)
        return out

    def _fused_qnorm_rope_kv_insert(self, q, kv, positions, attn_metadata):
        _ops_op(self, "q_pre_rope", q)
        if (
            _wave4_os.environ.get("VLLM_DSV41_HIP_QROPE_KV", "1") == "1"
            and isinstance(attn_metadata, dict)
            and not self.use_pcp
            and not self.kv_mxfp8
            and not self.accepts_unnormed_unroped_query
            and self.n_local_heads == 8
            and self.padded_heads == 8
            and q.ndim == 3
            and 0 < q.shape[0] <= 16384
            and q.shape[1] == 8
            and q.shape[2] == 512
            and q.dtype == torch.bfloat16
            and q.stride(-1) == 1
            and kv.dtype == torch.bfloat16
            and kv.is_contiguous()
            and kv.shape == (q.shape[0], 512)
            and positions.dtype == torch.int64
            and positions.is_contiguous()
        ):
            _swa_meta = attn_metadata.get(self.swa_cache_layer.prefix)
            _swa_kv = self.swa_cache_layer.kv_cache
            if (
                _swa_meta is not None
                and _swa_kv.dtype == torch.uint8
                and _swa_meta.slot_mapping.dtype == torch.int64
                and _swa_meta.slot_mapping.is_contiguous()
            ):
                _qlib = _get_hip_qrope_kv_lib_rocm()
                if _qlib is not None:
                    import ctypes as _ct
                    _swa_2d = _swa_kv.view(_swa_kv.shape[0], -1)
                    _cs = self.rotary_emb.cos_sin_cache
                    if _cs.dtype == torch.float32 and _cs.stride(-1) == 1:
                        _cs32 = _cs
                    else:
                        _ck = (id(_cs), int(_cs.data_ptr()))
                        _cs32 = _HIP_QROPE_CS32_ROCM.get(_ck)
                        if _cs32 is None:
                            _cs32 = _cs.float().contiguous()
                            _HIP_QROPE_CS32_ROCM[_ck] = _cs32
                    _sm = _swa_meta.slot_mapping
                    _st = _ct.c_void_p(torch.cuda.current_stream().cuda_stream)
                    _qlib.run_dsv4_qrope_kv_insert_inplace(
                        _ct.c_void_p(q.data_ptr()),
                        _ct.c_void_p(kv.data_ptr()),
                        _ct.c_void_p(_swa_2d.data_ptr()),
                        _ct.c_void_p(_sm.data_ptr()),
                        _ct.c_void_p(positions.data_ptr()),
                        _ct.c_void_p(_cs32.data_ptr()),
                        int(q.shape[0]),
                        int(_sm.shape[0]),
                        int(_swa_meta.block_size),
                        _ct.c_int64(_swa_2d.stride(0)),
                        _ct.c_int64(q.stride(0)),
                        _ct.c_int64(q.stride(1)),
                        _ct.c_int64(_cs32.stride(0)),
                        1,
                        _st,
                    )
                    _ops_op(self, "q_rope", q)
                    _ops_op(self, "kv_inserted", kv)
                    return q
        out = super()._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)
        _ops_op(self, "q_rope", out)
        _ops_op(self, "kv_inserted", kv)
        return out

    def _sparse_indexer_and_attn(self, *args, **kwargs):
        out = super()._sparse_indexer_and_attn(*args, **kwargs)
        try:
            _ops_op(self, "attn_kernel_out", args[-1])
        except Exception:
            pass
        return out

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _fc_meta = get_forward_context().attn_metadata
        if _fc_meta is not None:
            _ops_begin(self)
            _ops_op(self, "attn_in", hidden_states)
        if self.indexer is None or not current_platform.enable_multi_stream_overlap(
            self.aux_stream_list, _fc_meta
        ):
            # Sequential fallback: no forks outside the capture region, where
            # HIP event sync is unreliable.
            aux_streams = self.aux_stream_list
            self.aux_stream_list = None
            try:
                return super().forward(positions, hidden_states, llama_4_scaling)
            finally:
                self.aux_stream_list = aux_streams

        attn_out = self._alloc_attn_out(hidden_states.shape[0], hidden_states)
        if self.compressor is not None:
            q, kv, index_q, index_q_scale, index_weights = self._forward_csa2_full(
                hidden_states, positions
            )
        else:
            q, kv, index_q, index_q_scale, index_weights = self._forward_csa2_reindex(
                hidden_states, positions
            )
        self._sparse_indexer_and_attn(
            hidden_states,
            index_q,
            index_q_scale,
            index_weights,
            q,
            kv,
            positions,
            attn_out,
        )
        return self._o_proj(attn_out, positions)

    def _forward_csa2_full(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """CSA layers: one fork replaces the base pipeline's three.

        Each fork/join is a HIP event pair per side stream on ROCm, so the
        base three-fork pipeline is expensive there; the compressor chain and
        the indexer weights projection run fully in parallel with the default
        chain. The indexer K write and q-side stay serial after the join:
        `wk` consumes the aux-0 latent and the q-side's wq_b consumes the
        default-stream qr.
        """
        attn_metadata = get_forward_context().attn_metadata
        compressor = self.compressor
        indexer = self.indexer
        assert compressor is not None and indexer is not None
        aux_streams = self.aux_stream_list
        assert aux_streams is not None and len(aux_streams) >= 2

        def default_chain():
            qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
            q = self._wq_b_proj(qr, qr_scale).view(
                -1, self.n_local_heads, self.head_dim
            )
            return (
                self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata),
                qr,
                qr_scale,
                kv,
            )

        def compressor_chain():
            _cw = compressor.fused_wkv_wgate.weight
            _M = hidden_states.shape[0]
            kv_score = None
            if _M <= 128 and hidden_states.dtype == torch.bfloat16 and _cw.dtype == torch.bfloat16:
                from hip_bf16_ops import hip_bf16_to_fp32_smallm
                kv_score = hip_bf16_to_fp32_smallm(hidden_states, _cw)
            elif _M > 1024 and hidden_states.dtype == torch.bfloat16 and _cw.dtype == torch.bfloat16:
                from router_gemm_triton import bf16_to_fp32_router_mm
                kv_score = bf16_to_fp32_router_mm(hidden_states.contiguous(), _cw.contiguous())
            if kv_score is None:
                kv_score = torch.mm(hidden_states, _cw.T, out_dtype=torch.float32)
            _ops_op(self, "comp_kv_score", kv_score)
            latent = compressor(kv_score, positions)
            _ops_op(self, "comp_latent", latent)
            compressor.insert_cache(latent, positions, self.rotary_emb)
            return latent

        def indexer_weights_chain():
            if (
                hidden_states.dim() == 2
                and 0 < hidden_states.shape[0] <= 16
                and hidden_states.dtype == torch.bfloat16
                and hasattr(indexer.weights_proj, "weight")
                and indexer.weights_proj.weight.dtype == torch.bfloat16
                and getattr(indexer.weights_proj, "bias", None) is None
                and tuple(indexer.weights_proj.weight.shape) == (32, 5120)
            ):
                from hip_bf16_ops import hip_bf16_to_fp32_smallm
                _w_asm = hip_bf16_to_fp32_smallm(hidden_states, indexer.weights_proj.weight)
                if _w_asm is not None:
                    _ops_op(self, "idx_weights", _w_asm)
                    return _w_asm
            weights, _ = indexer.weights_proj(hidden_states)
            _ops_op(self, "idx_weights", weights)
            return weights

        (q, qr, qr_scale, kv), (latent, indexer_weights) = execute_in_parallel(
            default_chain,
            [compressor_chain, indexer_weights_chain],
            self.ln_events[0],
            self.ln_events[1:3],
            aux_streams[:2],
            enable=_dsv41_aux_parallel_enabled(),
            default_first=True,
        )

        _ops_op(self, "idx_latent", latent)
        indexer._produce_k(latent, positions, self.indexer_rotary_emb)
        index_q, index_q_scale, index_weights_out = indexer.forward_q(
            qr, qr_scale, indexer_weights, positions, self.indexer_rotary_emb
        )
        _ops_op(self, "idx_q", index_q)
        _ops_op(self, "idx_q_scale", index_q_scale)
        _ops_op(self, "idx_weights_out", index_weights_out)
        return q, kv, index_q, index_q_scale, index_weights_out

    def _forward_csa2_reindex(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Indexer-only layers: the q-side overlaps the SWA q path.

        The input projections run serial first: the q-side consumes qr, so
        it can only overlap the SWA q projection and KV insert.
        """
        indexer = self.indexer
        assert indexer is not None
        attn_metadata = get_forward_context().attn_metadata
        # Wave 5: Fused wq_a_wkv ASM + Q/KV RMSNorm (14.04us) & ASM indexer.weights_proj (6.62us) on reindex layers too!
        _fused_qkv = None
        if (
            hidden_states.dim() == 2
            and 0 < hidden_states.shape[0] <= 128
            and self._wqa_wkv_scale is None
            and not self._wq_b_uses_aiter_block_scaled
            and self.q_lora_rank == 1280
            and self.head_dim == 512
            and hasattr(self.fused_wqa_wkv, "_asm_mxfp8_w")
        ):
            from vllm.model_executor.kernels.linear.mxfp8.emulation import (
                apply_wqa_wkv_fused_qkv_norm,
            )
            _fused_qkv = apply_wqa_wkv_fused_qkv_norm(
                self.fused_wqa_wkv,
                hidden_states,
                self.q_norm.weight.data,
                self.kv_norm.weight.data,
                self.eps,
            )
        if _fused_qkv is not None:
            qr, qr_scale, kv = _fused_qkv
            indexer_weights = None
            if (
                hidden_states.dtype == torch.bfloat16
                and hasattr(indexer.weights_proj, "weight")
                and indexer.weights_proj.weight.dtype == torch.bfloat16
                and getattr(indexer.weights_proj, "bias", None) is None
                and tuple(indexer.weights_proj.weight.shape) == (32, 5120)
            ):
                from hip_bf16_ops import hip_bf16_to_fp32_smallm
                indexer_weights = hip_bf16_to_fp32_smallm(hidden_states, indexer.weights_proj.weight)
            if indexer_weights is None:
                indexer_weights, _ = indexer.weights_proj(hidden_states)
        else:
            qr_kv, _, indexer_weights = self._run_parallel_input_projections(hidden_states)
            assert indexer_weights is not None
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)

        def swa_q_chain():
            q = self._wq_b_proj(qr, qr_scale).view(
                -1, self.n_local_heads, self.head_dim
            )
            return self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)

        def indexer_q_chain():
            return indexer.forward_q(
                qr, qr_scale, indexer_weights, positions, self.indexer_rotary_emb
            )

        aux_streams = self.aux_stream_list
        assert aux_streams is not None
        q, aux_results = execute_in_parallel(
            swa_q_chain,
            [indexer_q_chain],
            self.ln_events[0],
            self.ln_events[1:2],
            aux_streams[:1],
            enable=_dsv41_aux_parallel_enabled(),
            default_first=True,
        )
        index_q, index_q_scale, index_weights_out = aux_results[0]
        return q, kv, index_q, index_q_scale, index_weights_out

    @functools.cached_property
    def _wq_b_uses_aiter_block_scaled(self) -> bool:
        """True when both wq_b GEMMs run the aiter block-scaled fp8 kernel.

        Cached: the linear kernels and the aiter env gates are fixed once
        the model is built, so this is evaluated at the first forward
        only.

        The fused norm+quant path is only valid if the quant and GEMM it
        replaces are exactly the aiter ones; otherwise fall back to the
        shared path.
        """
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.kernels.linear.scaled_mm import (
            Fp8BlockScaledMMLinearKernel,
        )

        if not rocm_aiter_ops.is_linear_fp8_enabled():
            return False

        linears = [self.wq_b]
        if self.indexer is not None:
            linears.append(self.indexer.wq_b)
        for linear in linears:
            kernel = getattr(getattr(linear, "quant_method", None), "fp8_linear", None)
            if not isinstance(kernel, Fp8BlockScaledMMLinearKernel):
                return False
        return True

    def _split_qkv_and_norm(
        self, qr_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Fuse q/kv RMSNorm + per-1x128 fp8 q quant into one aiter kernel.

        The shared path norms q and kv in one triton kernel and the wq_b
        linears then re-read the bf16 qr to quantize it. The aiter kernel
        computes both RMSNorms (fp32 accumulate) and the fp8 group quant
        in a single pass, writing fp8 qr + group scales directly; both
        wq_b GEMMs (attention and indexer) then consume that pair and
        skip their own input quant. kv stays bf16: the fused insert
        kernel RoPE/quantizes it itself. Falls back to the shared path
        when the aiter linear path is not active.
        """
        from vllm.model_executor.kernels.linear.mxfp8.emulation import (
            pop_wqa_wkv_fused_qkv_norm,
        )
        _v5_res = pop_wqa_wkv_fused_qkv_norm(
            qr_kv, self.q_norm.weight.data, self.kv_norm.weight.data, self.eps
        )
        if _v5_res is not None:
            _ops_op(self, "split_qr", _v5_res[0])
            _ops_op(self, "split_qr_scale", _v5_res[1])
            _ops_op(self, "split_kv", _v5_res[2])
            return _v5_res
        qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
        if not (
            qr.dim() == 2
            and qr.shape[0] > 0
            and self.q_lora_rank % 128 == 0
            and self._wq_b_uses_aiter_block_scaled
        ):
            res = super()._split_qkv_and_norm(qr_kv)
            _ops_op(self, "split_qr", res[0])
            _ops_op(self, "split_qr_scale", res[1])
            _ops_op(self, "split_kv", res[2])
            return res

        from vllm._aiter_ops import rocm_aiter_ops

        res = rocm_aiter_ops.fused_qk_rmsnorm_group_quant(
            q=qr,
            q_weight=self.q_norm.weight.data,
            q_epsilon=self.eps,
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            kv_epsilon=self.eps,
            group_size=128,
            transpose_scale=False,
        )
        _ops_op(self, "split_qr", res[0])
        _ops_op(self, "split_qr_scale", res[1])
        _ops_op(self, "split_kv", res[2])
        return res

    def _alloc_attn_out(
        self, num_tokens: int, hidden_states: torch.Tensor
    ) -> torch.Tensor | QuantizedActivation:
        if not _ON_GFX950:
            return super()._alloc_attn_out(num_tokens, hidden_states)
        # wo_a's MXFP8 input: the decode reduce writes it directly, prefill
        # rows are rotated and quantized after their bf16 attention.
        width = self.n_local_heads * self.head_dim
        data = torch.empty(
            (num_tokens, width), dtype=torch.float8_e4m3fn, device=hidden_states.device
        )
        scale = torch.empty(
            (num_tokens, width // 32), dtype=torch.uint8, device=hidden_states.device
        )
        return QuantizedActivation(
            data=data,
            scale=scale,
            orig_dtype=hidden_states.dtype,
            orig_shape=data.shape,
            quant_key=kMxfp8Dynamic,
        )

    def _o_proj(
        self, attn_out: torch.Tensor | QuantizedActivation, positions: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(attn_out, QuantizedActivation):
            z = rocm_mxfp8_wo_a_bmm(
                attn_out.data,
                attn_out.scale,
                self.wo_a,
                self.n_local_groups,
                self.o_lora_rank,
            )
            _ops_op(self, "wo_a_out", z)
            out = self._wo_b_after_wo_a(z)
            _ops_op(self, "o_proj_out", out)
            return out
        o = attn_out[:, : self.n_local_heads, :]
        # ROCm BF16 reference wo_a path (inverse RoPE + einsum) + wo_b.
        z = rocm_inv_rope_einsum(
            self.rotary_emb,
            o,
            positions,
            self.rope_head_dim,
            self.n_local_groups,
            self.o_lora_rank,
            self.wo_a,
            inverse_rope=False,
        )
        _ops_op(self, "wo_a_out", z)
        out = self._wo_b_after_wo_a(z.flatten(1))
        _ops_op(self, "o_proj_out", out)
        return out

    def _wo_b_after_wo_a(self, zf: torch.Tensor) -> torch.Tensor:
        if getattr(self, "_v5_skip_ar_once", False):
            self._v5_skip_ar_once = False
            if (
                self._wo_b_scale is None
                and zf.dim() == 2
                and 0 < zf.shape[0] <= 16
                and self.wo_b.reduce_results
                and getattr(self.wo_b, "bias", None) is None
            ):
                _loc = self.wo_b.quant_method.apply(self.wo_b, zf, None)
                self._v5_did_skip_ar = True
                return _loc
        if self._wo_b_scale is not None and zf.dim() == 2:
            return self._bpre_attn_gemm(
                self.wo_b.weight, self._wo_b_scale, zf, self.wo_b.reduce_results
            )
        return self.wo_b(zf)

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor | QuantizedActivation,
    ) -> None:
        mxfp8_out = output if isinstance(output, QuantizedActivation) else None
        if mxfp8_out is None:
            assert isinstance(output, torch.Tensor)
            assert output.shape == q.shape, (
                f"output buffer shape {output.shape} must match q shape {q.shape}"
            )
            assert output.dtype == q.dtype, (
                f"output buffer dtype {output.dtype} must match q dtype {q.dtype}"
            )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata

        if attn_metadata is None:
            # Warmup dummy run: no real metadata. Reserve the workspace
            # _forward_prefill would; the dequantize / topk / sparse_fwd kernels
            # are skipped this step. The aiter prefill reads the caches in place
            # and needs none.
            swa_only = self.compress_ratio == 0
            N = (
                0
                if swa_only
                else (self.max_model_len + self.compress_ratio - 1)
                // self.compress_ratio
            )
            M = N + self.window_size + self.max_num_batched_tokens
            if not self._use_aiter_sparse_mla and not getattr(self, "_use_hip_prefill_paged", False):
                shapes = self._prefill_workspace_shapes(
                    M, self.max_num_batched_tokens, q
                )
                current_workspace_manager().get_simultaneous(*shapes)
            if mxfp8_out is None:
                output.zero_()
            else:
                mxfp8_out.data.zero_()
                mxfp8_out.scale.zero_()
            return

        assert isinstance(attn_metadata, dict)
        rocm_metadata = cast(
            DeepseekV4FlashMLAMetadata | None,
            attn_metadata.get(self.compressed_cache_prefix)
            if self.compressed_cache_prefix is not None
            else None,
        )
        swa_metadata = cast(
            DeepseekV41ROCMAiterSparseSWAMetadata | None,
            attn_metadata.get(self.swa_cache_layer.prefix),
        )
        assert swa_metadata is not None

        swa_only = self.compress_ratio == 0
        self_kv_cache = None if swa_only else self._compressed_kv_cache()
        swa_kv_cache = self.swa_cache_layer.kv_cache

        num_decodes = swa_metadata.num_decodes
        num_prefills = swa_metadata.num_prefills
        num_decode_tokens = swa_metadata.num_decode_tokens

        prefill_rotated = False
        if num_prefills > 0:
            prefill_rotated = bool(self._forward_prefill(
                q=q[num_decode_tokens:],
                positions=positions[num_decode_tokens:],
                compressed_k_cache=self_kv_cache,
                swa_k_cache=swa_kv_cache,
                output=(
                    output[num_decode_tokens:]
                    if isinstance(output, torch.Tensor)
                    else None
                ),
                attn_metadata=rocm_metadata,
                swa_metadata=swa_metadata,
                mxfp8_out=(
                    None
                    if mxfp8_out is None
                    else (
                        mxfp8_out.data[num_decode_tokens:],
                        mxfp8_out.scale[num_decode_tokens:],
                    )
                ),
            ))
        if mxfp8_out is not None:
            # The reduce epilogue rotates and quantizes every decode row and
            # the prefill path already did its own, so nothing is owed here.
            if num_decodes > 0:
                self._forward_decode(
                    q=q[:num_decode_tokens],
                    positions=positions[:num_decode_tokens],
                    kv_cache=self_kv_cache,
                    swa_metadata=swa_metadata,
                    attn_metadata=rocm_metadata,
                    swa_only=swa_only,
                    output=None,
                    output_mxfp8=(
                        mxfp8_out.data[:num_decode_tokens],
                        mxfp8_out.scale[:num_decode_tokens],
                    ),
                )
            return
        assert isinstance(output, torch.Tensor)
        rotated = 0
        if num_decodes > 0:
            rotated = self._forward_decode(
                q=q[:num_decode_tokens],
                positions=positions[:num_decode_tokens],
                kv_cache=self_kv_cache,
                swa_metadata=swa_metadata,
                attn_metadata=rocm_metadata,
                swa_only=swa_only,
                output=output[:num_decode_tokens],
            )
        # Rows [rotated, end) were not rotated in a kernel's store and owe the
        # standalone pass. Settle that here rather than in _o_proj: the split
        # is batch-dependent and _o_proj runs compiled, where such a value
        # freezes at its trace-time value.
        end = num_decode_tokens if (self._use_aiter_sparse_mla or prefill_rotated) else output.shape[0]
        if rotated < end:
            rocm_inverse_rope_rows_(
                output[rotated:end, : self.n_local_heads, :],
                positions[rotated:end],
                self.rotary_emb.cos_sin_cache,
                self.rope_head_dim,
            )

    def _decode_topk_ragged(
        self,
        swa_metadata: DeepseekV41ROCMAiterSparseSWAMetadata,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        num_decodes: int,
        num_decode_tokens: int,
    ) -> _TopkRagged:
        """Ragged form of the topk indices this layer's index source published.

        The packing depends only on the shared `topk_indices_buffer` and
        per-step metadata, apart from the layer's own compress ratio, so the
        source memoizes one result per ratio for all the layers below it.
        """
        assert attn_metadata is not None
        assert swa_metadata.is_valid_token is not None
        assert self.topk_indices_buffer is not None
        assert self._index_source_prefix is not None

        source = self._static_forward_context[self._index_source_prefix]
        if source is self:
            # Fresh indices as of this layer; drop what the last step cached.
            source._topk_ragged_cache = {}
            # round 7: the indexer's decode top-k as actually written, so the
            # 512-entry buffer can be checked against the visible compressed
            # count (min(512, (N+1)//ratio)) on a long-context decode step.
            _ops_op(self, "dec_topk_buffer", self.topk_indices_buffer[:num_decode_tokens])
        cached = source._topk_ragged_cache.get(self.compress_ratio)
        if cached is not None:
            return cached

        built = compute_global_topk_ragged_indices_and_indptr(
            self.topk_indices_buffer[:num_decode_tokens],
            swa_metadata.token_to_req_indices,
            attn_metadata.block_table[:num_decodes],
            attn_metadata.block_size // self.compress_ratio,
            swa_metadata.is_valid_token[:num_decode_tokens],
        )
        if source is self:
            _ops_op(self, "dec_topk_lens", built[2])
            _ops_op(self, "dec_topk_ragged", built[0])
        source._topk_ragged_cache[self.compress_ratio] = built
        return built

    def _forward_decode(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: DeepseekV41ROCMAiterSparseSWAMetadata,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor | None,
        output_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> int:
        """Returns how many leading rows the decode epilogue inverse-RoPE'd."""
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        topk_lens = None
        topk_ragged_indices = None
        topk_ragged_indptr = None
        if not swa_only:
            (
                topk_ragged_indices,
                topk_ragged_indptr,
                topk_lens,
            ) = self._decode_topk_ragged(
                swa_metadata=swa_metadata,
                attn_metadata=attn_metadata,
                num_decodes=num_decodes,
                num_decode_tokens=num_decode_tokens,
            )

        if self._use_aiter_sparse_mla:
            assert swa_metadata.decode_swa_ragged_indices is not None
            assert swa_metadata.decode_swa_ragged_indptr is not None
            # The kernel's store rotates (and for MXFP8, quantizes) every row.
            self._aiter_sparse_mla(
                q,
                output,
                self.swa_cache_layer.kv_cache,
                swa_metadata.decode_swa_ragged_indices,
                swa_metadata.decode_swa_ragged_indptr,
                kv_cache,
                topk_ragged_indices,
                topk_ragged_indptr,
                positions=positions,
                output_mxfp8=output_mxfp8,
            )
            return q.shape[0]

        return rocm_sparse_attn_decode(
            q=q,
            kv_cache=kv_cache,
            swa_k_cache=self.swa_cache_layer.kv_cache,
            swa_only=swa_only,
            topk_indices=None,
            topk_lens=topk_lens,
            swa_indices=swa_metadata.decode_swa_indices,
            swa_lens=swa_metadata.decode_swa_lens,
            swa_ragged_indices=swa_metadata.decode_swa_ragged_indices,
            swa_ragged_indptr=swa_metadata.decode_swa_ragged_indptr,
            topk_ragged_indices=topk_ragged_indices,
            topk_ragged_indptr=topk_ragged_indptr,
            attn_sink=self.attn_sink,
            scale=self.scale,
            head_dim=self.head_dim,
            nope_head_dim=self.nope_head_dim,
            rope_head_dim=self.rope_head_dim,
            output=output,
            output_mxfp8=output_mxfp8,
            inv_rope_positions=positions,
            inv_rope_cos_sin_cache=self.rotary_emb.cos_sin_cache,
            extra_cache_nan_free=_trust_dsv4_extra_cache_nan_free(
                self.kv_cache_dtype,
                self._has_foreign_kv_writer,
                not swa_only and kv_cache is not None,
            ),
        )

    def _forward_prefill(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor | None,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: DeepseekV41ROCMAiterSparseSWAMetadata,
        mxfp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Sparse prefill into bf16 `output`, or into `mxfp8_out`.

        With `mxfp8_out` the rows go to a bf16 workspace first and are then
        inverse-RoPE'd and quantized into it in one pass.
        """
        if self._use_aiter_sparse_mla:
            self._forward_prefill_aiter(
                q=q,
                positions=positions,
                compressed_k_cache=compressed_k_cache,
                swa_k_cache=swa_k_cache,
                output=output,
                attn_metadata=attn_metadata,
                swa_metadata=swa_metadata,
                mxfp8_out=mxfp8_out,
            )
            return True

        # Wave 11: Direct Paged-FP8 HIP Sparse Prefill (ZERO 4.36 GiB BF16 workspace,
        # ZERO quadratic dequantize_and_gather_k_cache at 1M context, 16h xGMI pair-swap + 8h!)
        if (
            getattr(self, "_use_hip_prefill_paged", False)
            and mxfp8_out is None
            and output is not None
            and swa_k_cache.dtype == torch.uint8
            and swa_metadata.prefill_swa_indices is not None
            and swa_metadata.prefill_swa_lens is not None
            and (attn_metadata is None or (compressed_k_cache is not None and compressed_k_cache.dtype == torch.uint8))
        ):
            num_prefill_tokens = swa_metadata.num_prefill_tokens
            swa_only_p = attn_metadata is None
            swa_idx_2d = swa_metadata.prefill_swa_indices[:num_prefill_tokens].reshape(num_prefill_tokens, -1)
            swa_lens_p = swa_metadata.prefill_swa_lens[:num_prefill_tokens]
            if not swa_only_p:
                assert compressed_k_cache is not None
                comp_idx_2d, comp_lens_p = self._prefill_topk_dense(
                    swa_metadata, attn_metadata, compressed_k_cache
                )
            else:
                comp_idx_2d, comp_lens_p = None, None
            _q_p = q[:num_prefill_tokens]
            _o_p = output[:num_prefill_tokens]
            _pos_p = positions[:num_prefill_tokens]
            _cs_p = self.rotary_emb.cos_sin_cache
            _did_p, _did_rot_p = False, False
            if not swa_only_p and num_prefill_tokens >= 2048 and (num_prefill_tokens & 1) == 0:
                from vllm.distributed.parallel_state import get_tp_group as _get_tp
                _xar = getattr(_get_tp().device_communicator, "xgmi_ar_comm", None)
                if _xar is not None and getattr(_xar, "pair_ready", False):
                    _did_p, _did_rot_p = _xar.pair_prefill_16h_paged(
                        _q_p, swa_k_cache, swa_idx_2d, swa_lens_p,
                        compressed_k_cache, comp_idx_2d, comp_lens_p,
                        self.attn_sink, _pos_p, _cs_p, _o_p, self.scale,
                    )
            if not _did_p:
                _did_p, _did_rot_p = try_hip_sparse_attn_prefill_paged_8h(
                    _q_p, swa_k_cache, swa_idx_2d, swa_lens_p,
                    compressed_k_cache if not swa_only_p else None,
                    comp_idx_2d, comp_lens_p,
                    self.attn_sink, _pos_p, _cs_p, _o_p, self.scale,
                )
            if _did_p:
                logger.info_once("Wave 11: Direct Paged-FP8 HIP Sparse Prefill active (ZERO BF16 gather workspace)")
                if not _did_rot_p:
                    rocm_inverse_rope_rows_(
                        _o_p[:, : self.n_local_heads, :],
                        _pos_p,
                        _cs_p,
                        self.rope_head_dim,
                    )
                return True

        swa_only = attn_metadata is None

        num_prefill_tokens = swa_metadata.num_prefill_tokens
        num_decodes = swa_metadata.num_decodes
        num_decode_tokens = swa_metadata.num_decode_tokens

        seq_lens = swa_metadata.prefill_seq_lens
        gather_lens = swa_metadata.prefill_gather_lens
        assert seq_lens is not None
        assert gather_lens is not None
        # CPU copy, so sizing the gather grid from it does not sync.
        seq_lens_cpu = swa_metadata.prefill_seq_lens_cpu
        assert seq_lens_cpu is not None

        query_start_loc_cpu = swa_metadata.query_start_loc_cpu
        query_start_loc = swa_metadata.query_start_loc
        assert query_start_loc_cpu is not None
        assert query_start_loc is not None
        prefill_token_base = query_start_loc_cpu[num_decodes]

        # Local indices filled by the index source; SWA-only layers pass
        # top_k=0 and never read them.
        assert self.topk_indices_buffer is not None
        topk_indices = self.topk_indices_buffer[num_decode_tokens:]
        topk_indices = topk_indices[:num_prefill_tokens]
        if not swa_only:
            top_k = topk_indices.shape[-1]
            N = (self.max_model_len + self.compress_ratio - 1) // self.compress_ratio
        else:
            top_k = 0
            N = 0

        _ops_op(self, "topk_indices", topk_indices)
        if not swa_only and topk_indices.shape[0] > 0:
            _ops_op(self, "pre_topk_last", topk_indices[-1:])
        _ops_req_meta(
            self,
            "prefill_meta",
            n_pref=num_prefill_tokens,
            n_dec=num_decodes,
            top_k=int(top_k),
            seq_lens=list(seq_lens_cpu),
        )
        M = N + self.window_size + self.max_num_batched_tokens
        chunk_plan = swa_metadata.get_prefill_chunk_plan(
            compress_ratio=self.compress_ratio,
            prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
            has_compressed=not swa_only,
        )
        assert chunk_plan, "prefill chunk plan must be non-empty when num_prefills > 0"

        workspace = current_workspace_manager().get_simultaneous(
            *self._prefill_workspace_shapes(M, num_prefill_tokens, q)
        )
        kv_rows = workspace[0].view(-1, q.shape[-1])
        if mxfp8_out is not None:
            output = workspace[1]
        assert output is not None
        for chunk_start, chunk_end, chunk_N, chunk_M in chunk_plan:
            chunk_size = chunk_end - chunk_start
            kv = kv_rows[: chunk_size * chunk_M].view(chunk_size, chunk_M, -1)
            if not swa_only:
                assert attn_metadata is not None
                assert compressed_k_cache is not None
                block_table = attn_metadata.block_table[num_decodes:]
                # compressed_k_cache is OCP on every platform (Triton encoder).
                dequantize_and_gather_k_cache(
                    kv[:chunk_size],
                    compressed_k_cache,
                    seq_lens=seq_lens[chunk_start:chunk_end] // self.compress_ratio,
                    gather_lens=None,
                    block_table=block_table[chunk_start:chunk_end],
                    block_size=attn_metadata.block_size // self.compress_ratio,
                    offset=0,
                    use_fnuz=False,
                    max_gather_len=int(seq_lens_cpu[chunk_start:chunk_end].max())
                    // self.compress_ratio,
                )

            swa_block_table = swa_metadata.block_table[num_decodes:]
            dequantize_and_gather_k_cache(
                kv[:chunk_size],
                swa_k_cache,
                seq_lens=seq_lens[chunk_start:chunk_end],
                gather_lens=gather_lens[chunk_start:chunk_end],
                block_table=swa_block_table[chunk_start:chunk_end],
                block_size=swa_metadata.block_size,
                offset=chunk_N,
                use_fnuz=current_platform.is_fp8_fnuz(),
            )

            query_start = (
                query_start_loc_cpu[num_decodes + chunk_start] - prefill_token_base
            )
            query_end = (
                query_start_loc_cpu[num_decodes + chunk_end] - prefill_token_base
            )

            combined_indices, combined_lens = combine_topk_swa_indices(
                topk_indices[query_start:query_end],
                query_start_loc[
                    num_decodes + chunk_start : num_decodes + chunk_end + 1
                ],
                seq_lens[chunk_start:chunk_end],
                gather_lens[chunk_start:chunk_end],
                self.window_size,
                self.compress_ratio,
                top_k,
                chunk_M,
                chunk_N,
            )
            try:
                _glen = min(
                    chunk_M, _ops_i(gather_lens[chunk_start:chunk_end].max())
                )
            except Exception:
                _glen = min(chunk_M, 8)
            _ops_op(self, "attn_kv_gathered", kv[:chunk_size, :_glen])
            _ops_op(self, "attn_indices", combined_indices)
            _ops_op(self, "attn_lens", combined_lens)
            _q_sl = q[query_start:query_end]
            _o_sl = output[query_start:query_end]
            _kv_2d = kv.view(-1, q.shape[-1])
            _pos_sl = positions[query_start:query_end] if mxfp8_out is None else None
            _cs_cache = self.rotary_emb.cos_sin_cache if mxfp8_out is None else None
            _did_hip = False
            _did_rot = False
            # Wave 3: Direct 200 GB/s intra-card xGMI Pair-Swap 16-head HIP V3 + Fused InvRoPE (2.00x faster, rel=0.00!)
            if top_k == 512 and _q_sl.shape[0] >= 2048 and (_q_sl.shape[0] & 1) == 0:
                from vllm.distributed.parallel_state import get_tp_group as _get_tp
                _xar = getattr(_get_tp().device_communicator, "xgmi_ar_comm", None)
                if _xar is not None and getattr(_xar, "pair_ready", False):
                    _did_hip, _did_rot = _xar.pair_prefill_16h(
                        _q_sl, _kv_2d, combined_indices, combined_lens,
                        self.attn_sink, _pos_sl, _cs_cache, _o_sl, self.scale,
                    )
            if not _did_hip:
                from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
                    try_hip_sparse_attn_prefill_v3_direct as _hip_pf_v3,
                )
                _did_hip, _did_rot = _hip_pf_v3(
                    _q_sl, _kv_2d, combined_indices, combined_lens,
                    self.attn_sink, _pos_sl, _cs_cache, _o_sl, self.scale,
                )
            if not _did_hip:
                rocm_sparse_attn_prefill(
                    q=_q_sl,
                    kv=kv.view(-1, 1, q.shape[-1]),
                    indices=combined_indices,
                    topk_length=combined_lens,
                    scale=self.scale,
                    head_dim=self.head_dim,
                    nope_head_dim=self.nope_head_dim,
                    rope_head_dim=self.rope_head_dim,
                    attn_sink=self.attn_sink,
                    output=_o_sl,
                )
            if mxfp8_out is None and not _did_rot:
                rocm_inverse_rope_rows_(
                    _o_sl[:, : self.n_local_heads, :],
                    positions[query_start:query_end],
                    self.rotary_emb.cos_sin_cache,
                    self.rope_head_dim,
                )
        if mxfp8_out is not None:
            rocm_inverse_rope_mxfp8_rows(
                output,
                positions[:num_prefill_tokens],
                self.rotary_emb.cos_sin_cache,
                self.rope_head_dim,
                mxfp8_out[0][:num_prefill_tokens],
                mxfp8_out[1][:num_prefill_tokens],
            )
            return True
        return True

    def _prefill_workspace_shapes(
        self, M: int, num_prefill_tokens: int, q: torch.Tensor
    ) -> list[tuple[tuple[int, ...], torch.dtype]]:
        """The prefill gather buffer, plus bf16 rows for the MXFP8 output.

        One `get_simultaneous` call: separate calls alias the same memory.
        """
        shapes: list[tuple[tuple[int, ...], torch.dtype]] = [
            ((self.PREFILL_CHUNK_SIZE, M, q.shape[-1]), torch.bfloat16)
        ]
        if _ON_GFX950:
            shapes.append(
                (
                    (num_prefill_tokens, self.n_local_heads, self.head_dim),
                    torch.bfloat16,
                )
            )
        return shapes

    def _prefill_topk_ragged(
        self,
        swa_metadata: DeepseekV41ROCMAiterSparseSWAMetadata,
        attn_metadata: DeepseekV4FlashMLAMetadata,
        compressed_k_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill counterpart of `_decode_topk_ragged`: layers that share an
        index source and a compressed cache reuse one build per step."""
        assert swa_metadata.token_to_req_indices is not None
        assert swa_metadata.query_start_loc is not None
        assert swa_metadata.seq_lens is not None
        assert swa_metadata.is_valid_token is not None
        assert self.topk_indices_buffer is not None
        assert self._index_source_prefix is not None
        assert self.compressed_cache_prefix is not None

        source = self._static_forward_context[self._index_source_prefix]
        if source is self:
            source._prefill_topk_ragged_cache = {}
        cached = source._prefill_topk_ragged_cache.get(self.compressed_cache_prefix)
        if cached is not None:
            return cached

        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        built = build_prefill_topk_ragged_indices(
            self.topk_indices_buffer[
                num_decode_tokens : num_decode_tokens + num_prefill_tokens
            ],
            swa_metadata.token_to_req_indices,
            swa_metadata.query_start_loc,
            swa_metadata.seq_lens,
            swa_metadata.is_valid_token,
            attn_metadata.block_table,
            block_size=attn_metadata.block_size // self.compress_ratio,
            compress_ratio=self.compress_ratio,
            num_compressed=(self.max_model_len + self.compress_ratio - 1)
            // self.compress_ratio,
            token_offset=num_decode_tokens,
            num_rows=compressed_k_cache.shape[0] * compressed_k_cache.shape[1],
        )
        source._prefill_topk_ragged_cache[self.compressed_cache_prefix] = built
        return built

    def _prefill_topk_dense(
        self,
        swa_metadata: DeepseekV41ROCMAiterSparseSWAMetadata,
        attn_metadata: DeepseekV4FlashMLAMetadata,
        compressed_k_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wave 11: Dense global compressed-cache slots for paged-FP8 prefill, cached per index source."""
        assert swa_metadata.token_to_req_indices is not None
        assert swa_metadata.query_start_loc is not None
        assert swa_metadata.seq_lens is not None
        assert swa_metadata.is_valid_token is not None
        assert self.topk_indices_buffer is not None
        assert self._index_source_prefix is not None
        assert self.compressed_cache_prefix is not None

        source = self._static_forward_context[self._index_source_prefix]
        if source is self:
            source._prefill_topk_dense_cache = {}
        cached = source._prefill_topk_dense_cache.get(self.compressed_cache_prefix)
        if cached is not None:
            return cached

        num_decode_tokens = swa_metadata.num_decode_tokens
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        built = build_prefill_topk_dense_slots(
            self.topk_indices_buffer[
                num_decode_tokens : num_decode_tokens + num_prefill_tokens
            ],
            swa_metadata.token_to_req_indices,
            swa_metadata.query_start_loc,
            swa_metadata.seq_lens,
            swa_metadata.is_valid_token,
            attn_metadata.block_table,
            block_size=attn_metadata.block_size // self.compress_ratio,
            compress_ratio=self.compress_ratio,
            num_compressed=(self.max_model_len + self.compress_ratio - 1)
            // self.compress_ratio,
            token_offset=num_decode_tokens,
        )
        source._prefill_topk_dense_cache[self.compressed_cache_prefix] = built
        return built

    def _forward_prefill_aiter(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        output: torch.Tensor | None,
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_metadata: DeepseekV41ROCMAiterSparseSWAMetadata,
        mxfp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Prefill straight off the paged caches, with no bf16 gather.

        The store applies the inverse RoPE, and quantizes into `mxfp8_out`.
        """
        num_prefill_tokens = swa_metadata.num_prefill_tokens
        assert swa_metadata.prefill_swa_ragged_indices is not None
        assert swa_metadata.prefill_swa_ragged_indptr is not None

        topk_indices = None
        topk_indptr = None
        if attn_metadata is None:
            compressed_k_cache = None
        else:
            assert compressed_k_cache is not None
            topk_indices, topk_indptr = self._prefill_topk_ragged(
                swa_metadata, attn_metadata, compressed_k_cache
            )

        self._aiter_sparse_mla(
            q[:num_prefill_tokens],
            None if output is None else output[:num_prefill_tokens],
            swa_k_cache,
            swa_metadata.prefill_swa_ragged_indices,
            swa_metadata.prefill_swa_ragged_indptr,
            compressed_k_cache,
            topk_indices,
            topk_indptr,
            positions=positions[:num_prefill_tokens],
            output_mxfp8=(
                None
                if mxfp8_out is None
                else (
                    mxfp8_out[0][:num_prefill_tokens],
                    mxfp8_out[1][:num_prefill_tokens],
                )
            ),
        )

    def _aiter_sparse_mla(
        self,
        q: torch.Tensor,
        output: torch.Tensor | None,
        swa_k_cache: torch.Tensor,
        swa_indices: torch.Tensor,
        swa_indptr: torch.Tensor,
        compressed_k_cache: torch.Tensor | None,
        topk_indices: torch.Tensor | None,
        topk_indptr: torch.Tensor | None,
        positions: torch.Tensor | None = None,
        output_mxfp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        from vllm._aiter_ops import rocm_aiter_ops

        assert (output is None) != (output_mxfp8 is None)
        # Both fp8 caches are read in place: the SWA window as the main segment,
        # the top-k compressed tokens as the extra one. With positions the
        # store applies the inverse RoPE; output_mxfp8 replaces output.
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            swa_k_cache,
            output,
            self.scale,
            swa_indptr,
            swa_indices,
            attn_sink=self.attn_sink[: q.shape[1]],
            extra_kv_buffer=compressed_k_cache,
            extra_kv_indptr=topk_indptr,
            extra_kv_indices=topk_indices,
            inv_rope_positions=positions,
            inv_rope_cos_sin_cache=(
                None if positions is None else self.rotary_emb.cos_sin_cache
            ),
            out_mxfp8=output_mxfp8,
        )


def _v54_install_base_indexer_wk_asm() -> None:
    from vllm.models.deepseek_v41.attention import indexer_k_norm_rope_store

    def _v54_produce_k(
        self,
        latent: torch.Tensor | None,
        positions: torch.Tensor,
        rotary_emb: torch.nn.Module,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict) or latent is None:
            return
        assert self.owns_k
        indexer_metadata = cast(Any, attn_metadata[self.k_cache.prefix])
        k_pre = None
        if (
            latent.ndim >= 2
            and latent.shape[-1] == 512
            and 0 < (latent.numel() // 512) <= 16
            and latent.dtype == torch.bfloat16
            and hasattr(self.wk, "weight")
            and self.wk.weight.dtype == torch.bfloat16
            and getattr(self.wk, "bias", None) is None
            and tuple(self.wk.weight.shape) == (128, 512)
        ):
            from hip_bf16_ops import hip_bf16_to_bf16_smallm
            _lat2 = latent.reshape(-1, 512)
            _k2 = hip_bf16_to_bf16_smallm(_lat2, self.wk.weight)
            if _k2 is not None:
                k_pre = _k2.view(*latent.shape[:-1], 128)
        if k_pre is None:
            k_pre, _ = self.wk(latent)
        indexer_k_norm_rope_store(
            k_pre,
            positions,
            rotary_emb.cos_sin_cache,
            self.k_norm.weight,
            self.k_norm.variance_epsilon,
            self.k_cache.kv_cache,
            indexer_metadata.slot_mapping,
            self.compress_ratio,
            self.use_fp4_kv,
        )

    DeepseekV4Indexer._produce_k = _v54_produce_k


_v54_install_base_indexer_wk_asm()
