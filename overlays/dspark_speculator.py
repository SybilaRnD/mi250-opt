# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of `num_speculative_tokens` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly `N =
    num_speculative_tokens` query tokens (anchor + N-1 noise), NOT `1 + N`.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and `sample_pos = query_pos + 1`
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the `sample_from_anchor` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash `1 + N` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.

Under batch-sharded sampling, draft steps also shard the sequential sampling
across TP ranks: each rank runs the Markov loop only for the requests it owns
(the same owners as verification), see `_sample_sequential_sharded`.
"""

import os
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.batch_shard import (
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
    get_tp_pynccl_comm,
)
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    PAD_SLOT_ID,
    DFlashSpeculator,
    prepare_dflash_inputs,
)
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # Whether to sample from the anchor position. When True, uses anchor-as-first
        # (N slots, each position predicts the next token). When False, uses 1+N
        # fill-in block (anchor is a bonus token).
        self.sample_from_anchor = getattr(
            self.draft_model_config.hf_config, "sample_from_anchor", True
        )
        if self.sample_from_anchor:
            self.num_query_per_req = self.num_speculative_steps
        else:
            self.num_query_per_req = 1 + self.num_speculative_steps

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.use_confidence_head: bool = False

        # Set when the sequential sampling can be batch-sharded across TP.
        self._sharded_sequential_comm: PyNcclCommunicator | None = None

        # Whether the markov bias is fused into the Gumbel sample kernel.
        self._fuse_markov_bias: bool = False

        # Wave 6 Sliding-K: capture a ladder of FULL draft graphs (K in rungs)
        # and run exact active_k draft tokens per step with zero padding waste.
        self._sliding_k_enabled: bool = (
            os.environ.get("VLLM_DSV41_SLIDING_K", "0") == "1"
            and self.sample_from_anchor
            and self.num_speculative_steps > 1
        )
        self._anchor_idx_by_k: dict[int, torch.Tensor] = {}
        if self._sliding_k_enabled:
            base_reqs = torch.arange(
                self.max_num_reqs, dtype=torch.int64, device=device
            )
            for _k in range(1, self.num_speculative_steps + 1):
                self._anchor_idx_by_k[_k] = base_reqs * _k
        self._active_n_spec: int = self.num_speculative_steps
        self._active_anchor_idx: torch.Tensor = self._anchor_idx

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if not self._sliding_k_enabled:
            super().init_cudagraph_manager(cudagraph_mode)
            return
        wants_full = (
            cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not self.context_kv_only
        )
        supports_full = (
            self.attn_cg_support.min_cg_support.value
            >= AttentionCGSupport.UNIFORM_BATCH.value
        )
        if wants_full and not supports_full:
            logger.warning(
                "%s draft attention (%s) does not support full CUDA graphs; "
                "running the draft eagerly.",
                self._speculator_name,
                self.attn_cg_support.min_cg_attn_backend,
            )
        cg_mode = (
            CUDAGraphMode.FULL_DECODE_ONLY
            if (wants_full and supports_full)
            else CUDAGraphMode.NONE
        )
        from sliding_k import get_draft_decode_query_lens

        draft_qlens = get_draft_decode_query_lens(
            self.num_speculative_steps, self.max_num_reqs
        )
        logger.info(
            "Wave 6 DSpark multi-K draft cudagraphs: %s", draft_qlens
        )
        self.query_cudagraph_manager = DFlashCudaGraphManager(
            self.vllm_config,
            self.device,
            cg_mode,
            decode_query_lens=draft_qlens,
        )

    def _num_graph_context_tokens(
        self, num_reqs: int, active_k: int | None = None
    ) -> int:
        k = self.num_speculative_steps if active_k is None else active_k
        return min(num_reqs * (k + 1), self.max_num_tokens)

    def _prepare_graph_forward(
        self, num_reqs: int, attn_metadata: dict[str, Any] | None
    ) -> None:
        if not self._sliding_k_enabled:
            super()._prepare_graph_forward(num_reqs, attn_metadata)
            return
        active_k = self.num_speculative_steps
        if attn_metadata:
            first_meta = next(iter(attn_metadata.values()))
            nd = getattr(first_meta, "num_decode_tokens", 0)
            if nd > 0 and num_reqs > 0 and (nd % num_reqs) == 0:
                active_k = nd // num_reqs
        num_context = self._num_graph_context_tokens(num_reqs, active_k)
        if self._aux_staging is not None:
            self.hidden_states[:num_context].copy_(
                self.model.combine_hidden_states(self._aux_staging[:num_context])
            )
        self.prepare_context_anchor(
            num_reqs, self.target_input_buffers.query_start_loc, self._num_rejected
        )
        self._precompute_context_kv(0, num_context)
        if attn_metadata is not None and self.supports_decode_metadata_update:
            self._update_draft_decode_metadata(attn_metadata, num_reqs)

    def _prepare_graph_replay_k(
        self,
        input_batch: InputBatch,
        num_graph_reqs: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_rejected: torch.Tensor,
        dummy_run: bool,
        active_k: int,
    ) -> None:
        num_reqs = input_batch.num_reqs
        num_target_tokens = input_batch.num_tokens
        num_context = self._num_graph_context_tokens(num_graph_reqs, active_k)
        self._store_hidden_states(
            num_target_tokens, last_hidden_states, aux_hidden_states, num_context
        )
        if self._num_rejected is not None:
            self._num_rejected[:num_reqs].copy_(num_rejected[:num_reqs])
        if dummy_run:
            self._context_slot_mappings[:, :num_context].fill_(PAD_SLOT_ID)
        elif num_target_tokens <= num_context:
            self._context_slot_mappings[:, num_target_tokens:num_context].fill_(
                PAD_SLOT_ID
            )
        else:
            self._precompute_context_kv(num_context, num_target_tokens)

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        tp_size = get_tp_group().world_size
        if tp_size > 1 and batch_sharded_sampling_enabled(
            self.vllm_config, target_model
        ):
            self._try_enable_sharded_sequential_sampling()

        self._fuse_markov_bias = (
            self.draft_logits is not None
            and self._d2t_scatter_index is None
            and self.draft_watermarker is None
            and self.acceptance_estimator is None
            and not hasattr(self.model, "apply_output_logit_transform")
        )

    def _try_enable_sharded_sequential_sampling(self) -> None:
        tp_size = get_tp_group().world_size
        lm_head = getattr(self.model, "lm_head", None)
        pynccl_comm = get_tp_pynccl_comm()
        reason = None
        if self.draft_logits is not None and self.draft_logits.row_mapping is None:
            reason = "the draft logits cache is replicated"
        elif self.use_acceptance_estimator:
            reason = (
                "the online acceptance estimator fits on every request's "
                "draft logits on every rank"
            )
        elif self._draft_topk is not None:
            reason = "top-k Markov sampling is not supported"
        elif hasattr(self.model, "sample_sequential") and self.draft_logits is None:
            reason = "the draft model fuses its own sequential sampling"
        elif not hasattr(self.model, "compute_draft_logits_local") or (
            getattr(lm_head, "tp_size", None) != tp_size
        ):
            reason = "the draft model cannot compute vocab-sharded draft logits"
        elif pynccl_comm is None:
            reason = "PyNCCL is unavailable"

        if reason is not None:
            logger.info(
                "DSpark sequential sampling stays replicated across TP ranks: %s.",
                reason,
            )
            return

        self._sharded_sequential_comm = pynccl_comm
        logger.info(
            "DSpark sequential sampling is batch-sharded across %d TP ranks.",
            tp_size,
        )

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.use_draft_logits and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits_spec(self.vllm_config)[0],
                device=self.device,
            )
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )
        if self.use_confidence_head:
            # The acceptance estimator is not needed when a trained confidence head
            # is available.
            self.use_acceptance_estimator = False
        return model

    def supports_batch_sharded_draft_logits(self) -> bool:
        # Wave 16: models with compute_draft_logits_local run batch-sharded
        # sequential sampling and write via DraftLogitsCache.row_mapping.
        return hasattr(self.model, "compute_draft_logits_local") or not hasattr(
            self.model, "sample_sequential"
        )

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample draft ids from the logits. If `bias` is provided, the Gumbel
        kernel adds it."""
        self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = greedy_argmax(logits)
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        if self.draft_watermarker is not None:
            return self.draft_watermarker.sample(
                logits,
                idx_map,
                self.temperature,
                self.seeds,
                sample_pos - 1,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=self.draft_logits.values,
                logits_cache_col=self._step_cols[step],
                use_fp64=self.use_fp64_gumbel,
            )
        return gumbel_sample(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
            bias=bias,
        )

    def _markov_step(
        self,
        prev: torch.Tensor,
        draft_hidden: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Markov embedding of the previous token at one draft position.

        Recurrent heads also read the backbone hidden state and carry a state
        across the positions of one proposal, starting from None (zeros).
        """
        if getattr(self.model, "has_recurrent_markov_head", False):
            return self.model.markov_step(prev, draft_hidden, state)
        return self.model.markov_embed(prev), None

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if self._draft_topk is not None:
            self._sample_sequential_topk(num_reqs, head_hidden)
            return
        # A draft model can run the Markov steps below with its own kernels.
        # It returns False, having done nothing, for a step that the loop
        # below must run.
        sample_sequential = getattr(self.model, "sample_sequential", None)
        if sample_sequential is not None and sample_sequential(
            self, num_reqs, head_hidden
        ):
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = getattr(self, "_active_n_spec", self.num_speculative_steps)
        anchor_idx = getattr(self, "_active_anchor_idx", self._anchor_idx)
        num_sample = num_reqs * n_spec
        # Per-(req, position) head hidden, ordered (req, step).
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        confidence = self._sample_markov_chain(
            base_logits,
            sample_hidden,
            self.input_buffers.input_ids,
            self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
            self.sample_pos[:num_sample].view(num_reqs, n_spec),
            self.draft_tokens[:num_reqs, :n_spec],
            prev_indices=anchor_idx[:num_reqs],
        )
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = confidence

    def _sample_markov_chain(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the sequential Markov steps for a block of requests, writing the
        drafts to `out_tokens`.

        Returns:
            [num_rows, num_speculative_steps] draft confidences, or None
            without a confidence head.

        """
        fused_chain = getattr(self.model, "sample_markov_chain", None)
        if fused_chain is not None:
            # The per-step Markov embeddings, or None where it does not apply.
            fused_embeds = fused_chain(
                self,
                base_logits,
                prev,
                idx_map,
                sample_pos,
                out_tokens,
                prev_indices=prev_indices,
            )
            if fused_embeds is not None:
                return self._confidence(hidden, fused_embeds, out_tokens.shape)
        if prev_indices is not None:
            prev = prev[prev_indices]
        markov_embeds = []
        hidden_by_step = hidden.view(*out_tokens.shape, -1)
        state: torch.Tensor | None = None
        for i in range(out_tokens.shape[1]):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                markov_embeds.append(markov_embed)
            bias = self.model.markov_bias(markov_embed)
            logits_i = base_logits[:, i]
            # The kernel rounds the sum to the logits dtype, as `logits + bias`
            # does only when the dtypes match.
            if not self._fuse_markov_bias or bias.dtype != logits_i.dtype:
                logits_i = logits_i + bias
                if hasattr(self.model, "apply_output_logit_transform"):
                    logits_i = self.model.apply_output_logit_transform(logits_i)
                bias = None
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i, bias
            )
            out_tokens[:, i] = draft_sampled_i
            prev = draft_sampled_i

        if not self.use_confidence_head:
            return None
        return self._confidence(
            hidden, torch.stack(markov_embeds, dim=1), out_tokens.shape
        )

    def _confidence(
        self,
        hidden: torch.Tensor,
        markov_embeds: torch.Tensor,
        shape: torch.Size,
    ) -> torch.Tensor | None:
        """Draft confidences from `[num_rows, num_steps, rank]` Markov
        embeddings, or None without a confidence head."""
        if not self.use_confidence_head:
            return None
        confidence = self.model.compute_confidence(hidden, markov_embeds.flatten(0, 1))
        return confidence.view(shape)

    def _sample_sequential_sharded(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> None:
        """Wave 16 Sliding-K & zero-padding batch-sharded sequential sampling.

        Request i is owned by rank shard_owner(i) = i % tp_size, at row i // tp_size
        of that rank's sharded DraftLogitsCache.
        - For num_reqs < tp_size (B=1, 2, 4): only real rows are passed to lm_head
          and all-to-all (avoiding 2-7x wasted compute/comm), and only owner ranks
          run the fused Markov kernel.
        - For num_reqs >= tp_size (B=8, 16): all TP ranks own cdiv(num_reqs, tp_size)
          requests in parallel (1 row/rank at B=8, 2 rows/rank at B=16).
        All shapes depend only on (num_reqs, active_k, tp_rank), so every bucket is
        100% HIPGraph capturable.
        """
        assert self._sharded_sequential_comm is not None
        # Wave 16.5: 1-launch persistent VGPR-cached probabilistic xGMI Markov!
        # Replaces 7x full-vocab w2 Triton reads (463 MB) & RCCL all_gather with
        # 1 persistent HIP launch + 1 all_to_all + 1 fused scatter (~95us vs 1.44ms).
        from markov_prob_persistent import try_markov_prob_persistent_sharded

        if try_markov_prob_persistent_sharded(self, num_reqs, head_hidden):
            return

        tp_group = get_tp_group()
        tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
        n_spec = getattr(self, "_active_n_spec", self.num_speculative_steps)
        anchor_idx = getattr(self, "_active_anchor_idx", self._anchor_idx)
        step_cols = self._step_cols[:n_spec]
        org_vocab_size = self.model.logits_processor.org_vocab_size

        if num_reqs < tp_size:
            # Zero-padding fastpath for B < TP (B=1, 2, 4):
            # Request r (0 <= r < num_reqs) is owned by rank r -> natural batch order
            # is already owner-sorted!
            num_sample = num_reqs * n_spec
            send_hidden = head_hidden[self.sample_indices[:num_sample]]
            local_logits = self.model.compute_draft_logits_local(send_hidden)
            send_splits = [n_spec if r < num_reqs else 0 for r in range(tp_size)]
            owns_req = tp_rank < num_reqs
            num_local_rows = n_spec if owns_req else 0
            gathered_logits = all_to_all_vocab_shards(
                local_logits, send_splits, num_local_rows
            )
            local_tokens = self.draft_tokens.new_zeros((1, n_spec))
            confidence: torch.Tensor | None = None
            if owns_req:
                base_logits = gathered_logits.view(1, n_spec, -1)[..., :org_vocab_size]
                row_start = tp_rank * n_spec
                row_end = row_start + n_spec
                local_hidden = send_hidden[row_start:row_end]
                confidence = self._sample_markov_chain(
                    base_logits,
                    local_hidden,
                    self.input_buffers.input_ids[anchor_idx[tp_rank : tp_rank + 1]],
                    self.sample_idx_mapping[row_start:row_end].view(1, n_spec),
                    self.sample_pos[row_start:row_end].view(1, n_spec),
                    local_tokens,
                )
            elif self.use_confidence_head:
                confidence = torch.zeros(
                    (1, n_spec), dtype=torch.float32, device=self.device
                )

            packed = local_tokens
            if confidence is not None:
                packed = torch.cat(
                    [local_tokens, confidence.float().view(torch.int32).long()], dim=1
                )
            gathered = packed.new_empty(tp_size, packed.shape[1])
            self._sharded_sequential_comm.all_gather(gathered, packed.contiguous())
            self.draft_tokens[:num_reqs, :n_spec] = gathered[:num_reqs, :n_spec]
            if confidence is not None:
                self.draft_token_confidence_probs[:num_reqs, :n_spec] = (
                    gathered[:num_reqs, n_spec:].int().view(torch.float32)
                )
            return

        capacity = cdiv(num_reqs, tp_size)
        # Rank r owns requests r, r + tp_size, r + 2 * tp_size, ...
        send_reqs = torch.arange(capacity, device=self.device) * tp_size + torch.arange(
            tp_size, device=self.device
        ).unsqueeze(-1)
        # Mark padding slots with -1.
        send_reqs = torch.where(send_reqs < num_reqs, send_reqs, -1)
        req_idxs = torch.arange(num_reqs, device=self.device)
        # Inverse of send_reqs (ignoring padding), used for restoring the
        # all-gathered drafts/confidences into the original request order.
        gathered_src_idxs = (req_idxs % tp_size) * capacity + req_idxs // tp_size

        # Re-shard the draft logits from the vocab dimension to the batch dimension.
        send_rows = send_reqs.clamp(min=0).unsqueeze(-1) * n_spec + step_cols
        send_hidden = head_hidden[self.sample_indices[send_rows.flatten()]]
        local_logits = self.model.compute_draft_logits_local(send_hidden)
        num_local_rows = capacity * n_spec
        base_logits = all_to_all_vocab_shards(
            local_logits, [num_local_rows] * tp_size, num_local_rows
        ).view(capacity, n_spec, -1)[..., :org_vocab_size]

        # Sample draft tokens for the locally assigned requests.
        local_reqs = send_reqs[tp_rank]
        local_rows = send_rows[tp_rank]
        local_tokens = self.draft_tokens.new_empty(capacity, n_spec)
        local_hidden = send_hidden.view(tp_size, capacity * n_spec, -1)[tp_rank]
        confidence = self._sample_markov_chain(
            base_logits,
            local_hidden,
            self.input_buffers.input_ids[anchor_idx[local_reqs.clamp(min=0)]],
            # Empty slots are inert: no draft logits cache writes.
            torch.where(
                local_reqs.view(-1, 1) >= 0, self.sample_idx_mapping[local_rows], -1
            ),
            self.sample_pos[local_rows],
            local_tokens,
        )

        # Gather the draft tokens and confidences sampled by each rank.
        packed = local_tokens
        if confidence is not None:
            packed = torch.cat(
                [local_tokens, confidence.float().view(torch.int32).long()], dim=1
            )
        gathered = packed.new_empty(tp_size * capacity, packed.shape[1])
        self._sharded_sequential_comm.all_gather(gathered, packed.contiguous())

        # Write the output draft tokens and confidences.
        packed = gathered[gathered_src_idxs]
        self.draft_tokens[:num_reqs, :n_spec] = packed[:, :n_spec]
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs, :n_spec] = (
                packed[:, n_spec:].int().view(torch.float32)
            )

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. At each
        sequential step, the selected logits are corrected in place and every
        other entry is set to `-inf`. The normal dense sampling and rejection
        paths then consume that truncated distribution unchanged.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, n_spec, -1)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        # Reuse the dense backbone output as the normal sampler's input. Fill
        # once for all positions, then scatter only the corrected candidates
        # during the sequential loop.
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
        state: torch.Tensor | None = None

        for i in range(n_spec):
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.apply_markov_bias_gathered(
                markov_embed,
                base_logits[:, i],
                base_values[:, i],
                draft_indices[:, i],
            )
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        if (
            self._sliding_k_enabled
            and num_reqs > 0
            and (num_tokens_padded % num_reqs) == 0
        ):
            active_k = num_tokens_padded // num_reqs
        else:
            active_k = self.num_speculative_steps
        self._active_n_spec = active_k
        self._active_anchor_idx = self._anchor_idx_by_k.get(active_k, self._anchor_idx)
        try:
            head_hidden = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            if self._sharded_sequential_comm is not None:
                self._sample_sequential_sharded(num_reqs, head_hidden)
            else:
                self._sample_sequential(num_reqs, head_hidden)
        finally:
            self._active_n_spec = self.num_speculative_steps
            self._active_anchor_idx = self._anchor_idx

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        if (
            not self._sliding_k_enabled
            or self.context_kv_only
            or (dummy_run and skip_attn_for_dummy_run)
            or num_speculative_tokens == 0
        ):
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )

        active_k = (
            int(num_speculative_tokens)
            if (
                num_speculative_tokens is not None
                and 0 < int(num_speculative_tokens) <= self.num_speculative_steps
            )
            else self.num_speculative_steps
        )
        num_reqs = input_batch.num_reqs
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
        num_target_tokens = input_batch.num_tokens
        num_query_tokens = num_reqs * active_k
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(max_seq_len + active_k, self.max_model_len)

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

        assert self.draft_kv_cache_group_id >= 0
        for i, gid in enumerate(self.draft_kv_cache_group_ids):
            prepare_dflash_inputs(
                self.input_buffers,
                self.block_tables.slot_mappings[gid],
                self.context_positions,
                self._context_slot_mappings[i],
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                input_batch,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                self.block_tables.input_block_tables[gid],
                self.block_tables.block_sizes[gid],
                self.block_tables.cp_rank,
                self.dcp_size,
                self.block_tables.cp_interleave,
                self.parallel_drafting_token_id,
                active_k,
                active_k,
                self.max_num_reqs,
                self.max_num_tokens,
                self.max_model_len,
                self.sample_from_anchor,
                num_reqs,
            )

        batch_sync, num_batch_tokens = (
            self._build_uniform_batch_dp_sync(
                dp_sync_state,
                num_reqs,
                active_k,
            )
            if dp_sync_state is not None
            else (None, num_query_tokens)
        )
        batch_desc, batch_sync = dispatch_cg_and_sync_dp(
            self.query_cudagraph_manager,
            num_reqs,
            num_batch_tokens,
            uniform_token_count=active_k,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            need_eager=is_profile,
            dp_sync_state=batch_sync,
            parallel_config=self.vllm_config.parallel_config,
        )
        num_tokens_padded = batch_desc.num_tokens
        for gid in self.draft_kv_cache_group_ids:
            for group in self.attn_groups[gid]:
                group.map_to_kernel_slot_mapping(
                    self.block_tables.slot_mappings[gid, :num_tokens_padded]
                )
        num_tokens_across_dp = (
            batch_sync.num_tokens_across_dp if batch_sync is not None else None
        )

        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert batch_desc.num_reqs is not None
            self._prepare_graph_replay_k(
                input_batch,
                batch_desc.num_reqs,
                last_hidden_states,
                aux_hidden_states,
                num_rejected,
                dummy_run,
                active_k,
            )
        else:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self.prepare_context_anchor(
                num_reqs, input_batch.query_start_loc, num_rejected
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)

        is_full_cudagraph = batch_desc.cg_mode == CUDAGraphMode.FULL
        if not (is_full_cudagraph and self.supports_decode_metadata_update):
            draft_attn_metadata = self._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=active_k,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=active_k,
                causal=self._group_causal,
            )
        else:
            self._map_kernel_block_tables()

        self._prepare_eplb_forward(num_query_tokens)

        if is_full_cudagraph:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
        else:
            draft_slot_mappings_by_layer = build_slot_mappings_by_layer(
                self.block_tables.slot_mappings[:, :num_tokens_padded],
                self.kv_cache_config,
                self.attn_groups,
            )
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                draft_slot_mappings_by_layer,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )

        return self.draft_tokens[:num_reqs]
