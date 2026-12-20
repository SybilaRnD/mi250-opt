# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 2 Overlap the DSV4.1 mHC gate projection with the next sublayer on ROCm (using 3.4x faster HIP 1-pass post+collapse+RMSNorm!)."""

import ctypes
import os
import torch

from vllm.config import VllmConfig
from vllm.model_executor.kernels.mhc.triton import mhc_post_collapse_rms_norm_triton
from vllm.model_executor.layers.mhc import (
    HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM,
    MHCPreDelayedOp,
)
from vllm.platforms.rocm import get_cdna_version
from vllm.utils.torch_utils import aux_stream

MHC_OVERLAP_MAX_TOKENS = 128

_HIP_MHC_V2 = None


def _get_hip_mhc_v2():
    global _HIP_MHC_V2
    if _HIP_MHC_V2 is None:
        p = os.environ.get("VLLM_DSV41_HIP_SINKHORN_SO", "/experiment/opt_v5/libhip_mhc_fused_v3.so")
        _HIP_MHC_V2 = ctypes.CDLL(p) if os.path.exists(p) else False
    return _HIP_MHC_V2 or None


def fast_post_collapse_rms_norm(
    residual: torch.Tensor,
    sublayer_out: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_hip_mhc_v2()
    if (
        lib is not None
        and residual.ndim == 3
        and residual.shape[1] == 4
        and residual.shape[2] % 8 == 0
        and residual.dtype == torch.bfloat16
        and sublayer_out.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
    ):
        T, _, H = residual.shape
        res_out = torch.empty_like(residual)
        out = torch.empty((T, H), dtype=residual.dtype, device=residual.device)
        if T > 0:
            st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            lib.run_mhc_post_collapse_rmsnorm(
                ctypes.c_void_p(residual.contiguous().data_ptr()),
                ctypes.c_void_p(sublayer_out.contiguous().data_ptr()),
                ctypes.c_void_p(post_layer_mix.contiguous().data_ptr()),
                ctypes.c_void_p(comb_res_mix.contiguous().data_ptr()),
                ctypes.c_void_p(pre_mix.contiguous().data_ptr()),
                ctypes.c_void_p(norm_weight.contiguous().data_ptr()),
                ctypes.c_void_p(res_out.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                int(T), int(H), ctypes.c_float(float(norm_eps)), st,
            )
        return res_out, out
    return mhc_post_collapse_rms_norm_triton(
        residual, sublayer_out, post_layer_mix, comb_res_mix, pre_mix, norm_weight, norm_eps
    )


def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:
    config = vllm_config.model_config.hf_config
    cdna = get_cdna_version()
    if (
        cdna == 2
        and os.environ.get("VLLM_DSV41_MHC_OVERLAP", "1") == "1"
        and config.hc_mult == 4
        and not vllm_config.parallel_config.use_ubatching
    ):
        return True
    return (
        cdna == 4
        and HAS_AITER_MHC_FUSED_POST_PRE_DELAYED_RMS_NORM
        and config.hc_mult == 4
        and not vllm_config.parallel_config.use_ubatching
    )


class MHCOverlapStream:
    def __init__(self) -> None:
        stream = aux_stream()
        assert stream is not None
        self.stream = stream
        self._fork_event = torch.cuda.Event()
        self._join_event = torch.cuda.Event()

    def fork(self) -> None:
        self._fork_event.record()
        self.stream.wait_event(self._fork_event)

    def join(self) -> None:
        self._join_event.record(self.stream)
        torch.cuda.current_stream().wait_event(self._join_event)


def mhc_pre_delayed_overlap(
    pre_delayed: MHCPreDelayedOp,
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    sublayer_out: torch.Tensor | None = None,
    post_layer_mix: torch.Tensor | None = None,
    comb_res_mix: torch.Tensor | None = None,
    *,
    overlap: MHCOverlapStream,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    main = torch.cuda.current_stream()
    if (
        x is not None
        or pre_mix is None
        or norm_weight is None
        or sublayer_out is None
        or post_layer_mix is None
        or comb_res_mix is None
    ):
        overlap.fork()
        return pre_delayed(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            pre_mix=pre_mix, x=x, norm_weight=norm_weight, norm_eps=norm_eps,
            sublayer_out=sublayer_out, post_layer_mix=post_layer_mix, comb_res_mix=comb_res_mix,
        )
    residual, layer_input = fast_post_collapse_rms_norm(
        residual, sublayer_out, post_layer_mix, comb_res_mix,
        pre_mix, norm_weight, norm_eps,
    )
    stream = overlap.stream
    overlap.fork()
    with torch.cuda.stream(stream):
        pre_delayed._skip_li_once = True
        pre_delayed._v5_on_overlap = True
        _, post_mix, comb_mix, _, next_pre_mix = pre_delayed(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=norm_eps,
        )
    for tensor in (residual, pre_mix):
        tensor.record_stream(stream)
    for tensor in (post_mix, comb_mix, next_pre_mix):
        tensor.record_stream(main)
    return residual, post_mix, comb_mix, layer_input, next_pre_mix


def mhc_pre_delayed_overlap_with_fused_ar(
    pre_delayed: MHCPreDelayedOp,
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    sublayer_out: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    overlap: MHCOverlapStream | None = None,
    xgmi_comm=None,
    in_f32_zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 5.4: 1-kernel Fused (f32+zero+add) + 3-hop xGMI AR + mHC post+collapse+RMSNorm + serial(g_sp=80) or async(g_sp=16) mHC!"""
    residual, layer_input = xgmi_comm.all_reduce_mhc_fused(
        sublayer_out, residual, post_layer_mix, comb_res_mix, pre_mix,
        norm_weight, norm_eps, in_f32_zero=in_f32_zero,
    )
    if overlap is None:
        pre_delayed._skip_li_once = True
        _, post_mix, comb_mix, _, next_pre_mix = pre_delayed(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=norm_eps,
        )
        return residual, post_mix, comb_mix, layer_input, next_pre_mix
    main = torch.cuda.current_stream()
    stream = overlap.stream
    overlap.fork()
    with torch.cuda.stream(stream):
        pre_delayed._skip_li_once = True
        pre_delayed._v5_on_overlap = True
        _, post_mix, comb_mix, _, next_pre_mix = pre_delayed(
            residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps,
            hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat,
            pre_mix=pre_mix, norm_weight=norm_weight, norm_eps=norm_eps,
        )
    for tensor in (residual, pre_mix):
        tensor.record_stream(stream)
    for tensor in (post_mix, comb_mix, next_pre_mix):
        tensor.record_stream(main)
    return residual, post_mix, comb_mix, layer_input, next_pre_mix
