# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import torch

import vllm._custom_ops as ops
import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.config import (
    RoutingMethodType,
    get_routing_method_type,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    BaseRouter,
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.dsv4_topk import (
    can_use_dsv4_topk,
    dsv4_topk,
)

# AITER instantiates biased_grouped_topk only for these NUM_GRP values, with at
# most this many experts per group.
AITER_SUPPORTED_NUM_GRP = (1, 2, 4, 8)
AITER_MAX_EXPERTS_PER_GROUP = 32


def vllm_topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    ops.topk_softmax(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize,
        e_score_correction_bias,
        is_padding=get_moe_padding_mask(topk_indices.shape[0]),
    )

    return topk_weights, topk_indices


def vllm_topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    e_score_correction_bias: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, ...]:
    ops.topk_sigmoid(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize,
        e_score_correction_bias,
        routed_scaling_factor,
        is_padding=get_moe_padding_mask(topk_indices.shape[0]),
    )

    return topk_weights, topk_indices


_HIP_TOPK_V5_LIB = None
_HIP_TOPK_DONE_CNT: dict = {}


def _get_hip_topk_v5_lib():
    global _HIP_TOPK_V5_LIB
    if _HIP_TOPK_V5_LIB is False:
        return None
    if _HIP_TOPK_V5_LIB is None:
        import ctypes as _ct, os as _os
        if _os.environ.get("VLLM_DSV41_HIP_TOPK", "1") != "1":
            _HIP_TOPK_V5_LIB = False
            return None
        _p = _os.environ.get("VLLM_DSV41_HIP_TOPK_SO", "/experiment/opt_v5/libhip_router_topk_plan_v5.so")
        if _os.path.exists(_p):
            _HIP_TOPK_V5_LIB = _ct.CDLL(_p)
        else:
            _HIP_TOPK_V5_LIB = False
            return None
    return _HIP_TOPK_V5_LIB


def _get_done_cnt(device):
    buf = _HIP_TOPK_DONE_CNT.get(device)
    if buf is None:
        buf = torch.zeros(1, dtype=torch.int32, device=device)
        _HIP_TOPK_DONE_CNT[device] = buf
    return buf


def vllm_topk_softplus_sqrt(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    e_score_correction_bias: torch.Tensor | None = None,
    input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, ...]:
    import ctypes as _ct, os as _os
    from hip_bf16_ops import pop_pending_router_part, reduce_router_part_fallback

    _pend = pop_pending_router_part(gating_output)
    _T = int(gating_output.shape[0])
    _E = int(gating_output.shape[-1])
    _K = int(topk_indices.shape[-1])
    _lib = _get_hip_topk_v5_lib()
    _eligible = (
        _lib is not None
        and _T > 0
        and renormalize
        and hash_indices_table is None
        and gating_output.dtype == torch.float32
        and e_score_correction_bias is not None
        and e_score_correction_bias.dtype == torch.float32
        and topk_weights.dtype == torch.float32
        and topk_weights.is_contiguous()
        and topk_indices.dtype == torch.int32
        and topk_indices.is_contiguous()
        and ((_E == 384 and _K == 6) or (_E == 128 and _K == 3))
    )
    if _eligible:
        _pad = get_moe_padding_mask(_T)
        if _pad is not None and (_pad.dtype != torch.bool or not _pad.is_contiguous()):
            _pad = _pad.to(torch.bool).contiguous()
        _bias_c = e_score_correction_bias if e_score_correction_bias.is_contiguous() else e_score_correction_bias.contiguous()
        _has_vl = bias_vl is not None and input_tokens is not None and image_sentinel_lo > 0
        _ids_is_i32 = 0
        _bvl_is_bf16 = 0
        if _has_vl:
            # Wave 5: Native int32/int64 input_tokens & bf16/fp32 bias_vl -> ZERO cast elementwise kernels!
            if bias_vl.dtype == torch.bfloat16:
                _bvl_c = bias_vl if bias_vl.is_contiguous() else bias_vl.contiguous()
                _bvl_is_bf16 = 1
            elif bias_vl.dtype == torch.float32:
                _bvl_c = bias_vl if bias_vl.is_contiguous() else bias_vl.contiguous()
            else:
                _bvl_c = bias_vl.float().contiguous()
            if input_tokens.dtype == torch.int32:
                _tok_c = input_tokens if input_tokens.is_contiguous() else input_tokens.contiguous()
                _ids_is_i32 = 1
            elif input_tokens.dtype == torch.int64:
                _tok_c = input_tokens if input_tokens.is_contiguous() else input_tokens.contiguous()
            else:
                _tok_c = input_tokens.to(torch.int64).contiguous()
            _bvl_p = _ct.c_void_p(_bvl_c.data_ptr())
            _tok_p = _ct.c_void_p(_tok_c.data_ptr())
        else:
            _bvl_p = _ct.c_void_p(0)
            _tok_p = _ct.c_void_p(0)
        _pad_p = _ct.c_void_p(_pad.data_ptr()) if _pad is not None else _ct.c_void_p(0)
        _st = _ct.c_void_p(torch.cuda.current_stream().cuda_stream)

        if _T <= 16 and _os.environ.get("VLLM_DSV41_FUSED_ROUTER_TOPK", "1") == "1":
            # Wave 5: ArchB coop mCTA (T<=10) / mCTA+128-lane plan (T=11..16) on sp=8 ASM router partial!
            from vllm.model_executor.layers.dsv41_moe_fused import (
                get_decode_plan_bufs,
                set_pending_moe_plan,
            )
            if _pend is not None:
                _in_ptr, _sp = _pend[0].data_ptr(), int(_pend[1])
            else:
                _lg_c = gating_output if gating_output.is_contiguous() else gating_output.contiguous()
                _in_ptr, _sp = _lg_c.data_ptr(), 1
            _exp_ids, _grp_offs, _grp_cnts, _order = get_decode_plan_bufs(_T * _K, gating_output.device)
            _done = _get_done_cnt(gating_output.device)
            _lib.run_router_topk_plan_mcta_v5(
                _ct.c_void_p(_in_ptr),
                _ct.c_void_p(_bias_c.data_ptr()),
                _bvl_p,
                _tok_p,
                _pad_p,
                _ct.c_void_p(topk_weights.data_ptr()),
                _ct.c_void_p(topk_indices.data_ptr()),
                _ct.c_void_p(_exp_ids.data_ptr()),
                _ct.c_void_p(_grp_offs.data_ptr()),
                _ct.c_void_p(_grp_cnts.data_ptr()),
                _ct.c_void_p(_order.data_ptr()),
                _ct.c_void_p(_done.data_ptr()),
                int(_T), int(_E), int(_K), _sp, 1,
                _ct.c_float(float(routed_scaling_factor)),
                _ct.c_int64(int(image_sentinel_lo)),
                int(_ids_is_i32), int(_bvl_is_bf16), _st,
            )
            set_pending_moe_plan(topk_indices, _T, _K, (_exp_ids, _grp_offs, _grp_cnts, _order))
            return topk_weights, topk_indices

        if _pend is not None and int(_pend[1]) in (4, 8):
            _in_ptr, _sp = _pend[0].data_ptr(), int(_pend[1])
        else:
            if _pend is not None:
                gating_output = reduce_router_part_fallback(_pend[0], _pend[1], _T, _E)
            _lg_c = gating_output if gating_output.is_contiguous() else gating_output.contiguous()
            _in_ptr, _sp = _lg_c.data_ptr(), 1
        _lib.run_router_topk_plan_mcta_v5(
            _ct.c_void_p(_in_ptr),
            _ct.c_void_p(_bias_c.data_ptr()),
            _bvl_p,
            _tok_p,
            _pad_p,
            _ct.c_void_p(topk_weights.data_ptr()),
            _ct.c_void_p(topk_indices.data_ptr()),
            _ct.c_void_p(0), _ct.c_void_p(0), _ct.c_void_p(0), _ct.c_void_p(0), _ct.c_void_p(0),
            int(_T), int(_E), int(_K), _sp, 0,
            _ct.c_float(float(routed_scaling_factor)),
            _ct.c_int64(int(image_sentinel_lo)),
            int(_ids_is_i32), int(_bvl_is_bf16), _st,
        )
        return topk_weights, topk_indices

    if _pend is not None:
        gating_output = reduce_router_part_fallback(_pend[0], _pend[1], _T, _E)

    ops.topk_hash_softplus_sqrt(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize,
        routed_scaling_factor,
        e_score_correction_bias,
        input_tokens,
        hash_indices_table,
        is_padding=get_moe_padding_mask(topk_indices.shape[0]),
        bias_vl=bias_vl,
        image_sentinel_lo=image_sentinel_lo,
    )

    return topk_weights, topk_indices


@functools.lru_cache(maxsize=8)
def _aiter_get_num_expert_group(num_experts: int) -> int:
    g = max(1, -(-num_experts // AITER_MAX_EXPERTS_PER_GROUP))
    while num_experts % g != 0:
        g += 1
    assert num_experts % g == 0, f"{num_experts=} not divisible by {g=}"
    # Grouping is a no-op here (topk_group == num_expert_group), so any divisor
    # within the limit routes identically and we are free to pick one AITER has
    # a kernel for. If none fits, the unsupported value is returned as-is --
    # callers must gate on _aiter_can_use_biased_grouped_topk.
    if g not in AITER_SUPPORTED_NUM_GRP:
        g = next(
            (
                c
                for c in sorted(AITER_SUPPORTED_NUM_GRP, reverse=True)
                if num_experts % c == 0
                and num_experts // c <= AITER_MAX_EXPERTS_PER_GROUP
            ),
            g,
        )
    assert num_experts // g <= AITER_MAX_EXPERTS_PER_GROUP, (
        f"group size {num_experts // g} exceeds limit {AITER_MAX_EXPERTS_PER_GROUP}"
    )
    return g


def _aiter_can_use_biased_grouped_topk(num_experts: int, topk: int) -> bool:
    """Whether AITER has an instantiated kernel for this routing shape.

    Both checks are needed: an unsupported group count can still be small
    enough to satisfy `topk >= g` (num_experts=33 gives g=3).
    """
    g = _aiter_get_num_expert_group(num_experts)
    return topk >= g and g in AITER_SUPPORTED_NUM_GRP


def fused_topk_bias(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    scoring_func: str,
    e_score_correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
    indices_type: torch.dtype | None = None,
    input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
):
    if (
        input_tokens is not None
        and hash_indices_table is not None
        and input_tokens.dtype != hash_indices_table.dtype
    ):
        input_tokens = input_tokens.to(dtype=hash_indices_table.dtype)

    if bias_vl is not None:
        # Image tokens carry five consecutive in-vocab sentinel ids starting
        # at image_sentinel_lo and select experts with bias_vl instead of the
        # regular routing path. image_sentinel_lo == 0 disables this.
        assert input_tokens is not None, "bias_vl routing requires input_tokens"

    if not rocm_aiter_ops.is_fused_moe_enabled():
        assert hidden_states.size(0) == gating_output.size(0), (
            "Number of tokens mismatch"
        )

        output_indices_dtype = torch.int32 if indices_type is None else indices_type
        padding_mask = get_moe_padding_mask(gating_output.shape[0])
        if (
            scoring_func == "sqrtsoftplus"
            and hash_indices_table is None
            and can_use_dsv4_topk(
                gating_output,
                e_score_correction_bias,
                topk,
                renormalize,
                output_indices_dtype,
            )
        ):
            assert e_score_correction_bias is not None
            return dsv4_topk(
                gating_output,
                e_score_correction_bias,
                output_indices_dtype,
                routed_scaling_factor,
                is_padding=padding_mask,
                input_ids=input_tokens,
                bias_vl=bias_vl,
                image_sentinel_lo=image_sentinel_lo,
            )

        M, _ = hidden_states.size()

        topk_weights = torch.empty(
            M, topk, dtype=torch.float32, device=hidden_states.device
        )
        topk_ids = torch.empty(
            M,
            topk,
            dtype=torch.int32 if indices_type is None else indices_type,
            device=hidden_states.device,
        )
        token_expert_indices = torch.empty(
            M, topk, dtype=torch.int32, device=hidden_states.device
        )

        if scoring_func == "softmax":
            topk_weights, topk_ids = vllm_topk_softmax(
                topk_weights,
                topk_ids,
                token_expert_indices,
                gating_output,
                renormalize,
                e_score_correction_bias,
            )
            if routed_scaling_factor != 1.0:
                topk_weights *= routed_scaling_factor
            return topk_weights, topk_ids
        elif scoring_func == "sigmoid":
            topk_weights, topk_ids = vllm_topk_sigmoid(
                topk_weights,
                topk_ids,
                token_expert_indices,
                gating_output,
                renormalize,
                e_score_correction_bias,
                routed_scaling_factor,
            )
            return topk_weights, topk_ids
        elif scoring_func == "sqrtsoftplus":
            return vllm_topk_softplus_sqrt(
                topk_weights,
                topk_ids,
                token_expert_indices,
                gating_output,
                renormalize,
                e_score_correction_bias,
                input_tokens,
                hash_indices_table,
                routed_scaling_factor,
                bias_vl=bias_vl,
                image_sentinel_lo=image_sentinel_lo,
            )
        else:
            raise ValueError(f"Unsupported scoring function: {scoring_func}")

    elif rocm_aiter_ops.is_fused_moe_enabled() and scoring_func == "sigmoid":
        M = hidden_states.size(0)
        num_experts = gating_output.shape[-1]
        num_expert_group = _aiter_get_num_expert_group(num_experts)
        if _aiter_can_use_biased_grouped_topk(num_experts, topk):
            topk_weights = torch.empty(
                M, topk, dtype=torch.float32, device=hidden_states.device
            )
            topk_ids = torch.empty(
                M,
                topk,
                dtype=torch.int32 if indices_type is None else indices_type,
                device=hidden_states.device,
            )
            rocm_aiter_ops.biased_grouped_topk(
                gating_output,
                e_score_correction_bias,
                topk_weights,
                topk_ids,
                num_expert_group=num_expert_group,
                topk_group=num_expert_group,
                need_renorm=renormalize,
            )
            if routed_scaling_factor != 1.0:
                topk_weights *= routed_scaling_factor
            return topk_weights, topk_ids

    if scoring_func == "sqrtsoftplus":
        M = hidden_states.size(0)
        topk_weights = torch.empty(
            M, topk, dtype=torch.float32, device=hidden_states.device
        )
        topk_ids = torch.empty(
            M,
            topk,
            dtype=torch.int32 if indices_type is None else indices_type,
            device=hidden_states.device,
        )
        token_expert_indices = torch.empty(
            M, topk, dtype=torch.int32, device=hidden_states.device
        )
        return vllm_topk_softplus_sqrt(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            renormalize,
            e_score_correction_bias,
            input_tokens,
            hash_indices_table,
            routed_scaling_factor,
            bias_vl=bias_vl,
            image_sentinel_lo=image_sentinel_lo,
        )

    n_routed_experts = gating_output.shape[-1]
    if scoring_func == "softmax":
        scores = gating_output.softmax(dim=-1)
    elif scoring_func == "sigmoid":
        scores = gating_output.sigmoid()
    else:
        raise ValueError(f"Unsupported scoring function: {scoring_func}")
    if e_score_correction_bias is not None:
        scores_for_choice = scores.view(
            -1, n_routed_experts
        ) + e_score_correction_bias.unsqueeze(0)
    else:
        scores_for_choice = scores.view(-1, n_routed_experts)
    image_mask = None
    if bias_vl is not None and image_sentinel_lo > 0:
        # Image tokens (five consecutive sentinel ids starting at
        # image_sentinel_lo) select experts with bias_vl instead of
        # e_score_correction_bias / the hash table. Ids above the sentinel
        # block are regular special tokens and must not match.
        assert input_tokens is not None, "bias_vl routing requires input_tokens"
        image_mask = (
            (input_tokens >= image_sentinel_lo) & (input_tokens < image_sentinel_lo + 5)
        ).unsqueeze(-1)
        text_bias = (
            e_score_correction_bias
            if e_score_correction_bias is not None
            else torch.zeros_like(bias_vl)
        )
        row_bias = torch.where(image_mask, bias_vl, text_bias)
        scores_for_choice = scores.view(-1, n_routed_experts) + row_bias
    # For batch invariance, use sorted=True to ensure deterministic expert selection
    if hash_indices_table is not None:
        assert input_tokens is not None
        if image_mask is None:
            topk_indices = hash_indices_table[input_tokens]
        else:
            # Clamp sentinel rows (overwritten below) to keep the table
            # lookup well-defined.
            safe_ids = torch.where(image_mask.squeeze(-1), 0, input_tokens).to(
                hash_indices_table.dtype
            )
            topk_indices = hash_indices_table[safe_ids]
            vl_indices = torch.topk(scores_for_choice, k=topk, dim=-1)[1]
            topk_indices = torch.where(
                image_mask, vl_indices.to(topk_indices.dtype), topk_indices
            )
    else:
        use_sorted = envs.VLLM_BATCH_INVARIANT
        topk_indices = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=use_sorted)[
            1
        ]
    topk_weights = scores.gather(1, topk_indices)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = topk_weights.to(torch.float32)
    if routed_scaling_factor != 1.0:
        topk_weights *= routed_scaling_factor
    return topk_weights, topk_indices.to(
        torch.int32 if indices_type is None else indices_type
    )


class FusedTopKBiasRouter(BaseRouter):
    """Router using fused top-k with e_score_correction_bias."""

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        e_score_correction_bias: torch.Tensor | None = None,
        renormalize: bool = True,
        routed_scaling_factor: float = 1.0,
        eplb_state: EplbLayerState | None = None,
        *,
        scoring_func: str = "sigmoid",
        hash_indices_table: torch.Tensor | None = None,
        num_fused_shared_experts: int = 0,
        shared_expert_weight: float = 1.0,
        bias_vl: torch.Tensor | None = None,
        image_sentinel_lo: int = 0,
    ):
        super().__init__(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
        )
        self.e_score_correction_bias = e_score_correction_bias
        self.renormalize = renormalize
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self.scoring_func = scoring_func
        self._hash_indices_table = hash_indices_table
        # Vision bias: image sentinel tokens (five consecutive in-vocab ids
        # starting at image_sentinel_lo) select experts with bias_vl instead
        # of e_score_correction_bias / the hash table.
        self.bias_vl = bias_vl
        self.image_sentinel_lo = image_sentinel_lo
        # Fused shared experts: append constant slots (ids immediately after
        # the routed experts, [global, global+n)) routed to by every token at
        # ``shared_expert_weight``, AFTER the routed top-k is renormalized.
        self.num_fused_shared_experts = num_fused_shared_experts
        self.shared_expert_weight = shared_expert_weight

    @property
    def masks_padding(self) -> bool:
        return not rocm_aiter_ops.is_fused_moe_enabled()

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return get_routing_method_type(
            scoring_func=self.scoring_func,
            top_k=self.top_k,
            renormalize=self.renormalize,
            num_expert_group=None,
            has_e_score_bias=True,
        )

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute routing using fused top-k with bias."""
        topk_weights, topk_ids = fused_topk_bias(
            hidden_states=hidden_states,
            gating_output=router_logits,
            scoring_func=self.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias.data
            if self.e_score_correction_bias is not None
            else None,
            topk=self.top_k,
            renormalize=self.renormalize,
            indices_type=indices_type,
            input_tokens=input_ids,
            hash_indices_table=self._hash_indices_table,
            routed_scaling_factor=self.routed_scaling_factor,
            bias_vl=self.bias_vl.data if self.bias_vl is not None else None,
            image_sentinel_lo=self.image_sentinel_lo,
        )

        if self.num_fused_shared_experts > 0:
            m = topk_ids.shape[0]
            n = self.num_fused_shared_experts
            # global_num_experts counts only the routed experts; the fused
            # shared experts occupy the slots immediately after them, i.e. ids
            # [global_num_experts, global_num_experts + n).
            base = self.global_num_experts
            shared_ids = torch.arange(
                base, base + n, dtype=topk_ids.dtype, device=topk_ids.device
            ).expand(m, n)
            shared_w = torch.full(
                (m, n),
                self.shared_expert_weight,
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            topk_ids = torch.cat([topk_ids, shared_ids], dim=-1)
            topk_weights = torch.cat([topk_weights, shared_w], dim=-1)

        return topk_weights, topk_ids
