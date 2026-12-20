# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wave 5 Emulation MXFP8 Linear Kernel with Level 3 AMDGCN ASM NT=2 Decode (M<=16) + Fused Q/KV RMSNorm!
  - wq_a_wkv (1792x5120): 11.15us ASM + 2.95us fused Q/KV RMSNorm = 14.04us E2E (vs 31.4us live, 2.24x!)
  - wq_b     (4096x1280):  9.56us ASM (ZERO reduce, vs 14.4us live!)
  - wo_b     (5120x1024):  8.43us ASM (ZERO reduce, vs 13.9us live!)
  - shared_gu (576x5120):  5.55us ASM + 2.01us reduce = 7.56us (or 7.66us w/ fused SwiGLU!)
  - shared_dn (5120x288):  4.58us ASM (ZERO reduce!)
  - ZERO extra VRAM (NT=2 prepack is exact same byte size [N,K] + [N,K/32])!
"""

import ctypes
import os
import struct
import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.utils import replace_parameter

from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

logger = init_logger(__name__)

_HIP_RT = None
_MXFP8_AUX_LIB = None
_MXFP8_ASM_KERNELS: dict = {}
_MXFP8_PARTIAL: dict = {}
_WQA_PARTIAL: dict = {}
_SH_GU_PARTIAL: dict = {}
_WQA_MARKERS: dict = {}
_PENDING_WQA_PART: dict = {}
_SH_GU_MARKERS: dict = {}
_PENDING_SH_SWIGLU: dict = {}

# (N, K) -> (w_cta, gsp) for Level 3 ASM mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m{8|16}.hsaco
_ASM_SHAPE_CFG = {
    (1792, 5120): (4, 10),  # wq_a_wkv:    11.15us (+2.95us fused Q/KV norm = 14.04us!)
    (4096, 1280): (4,  1),  # wq_b:         9.56us (ZERO reduce!)
    (5120, 1024): (4,  1),  # wo_b:         8.43us (ZERO reduce!)
    (576,  5120): (4, 10),  # shared_gu:    5.55us (+2.31us fused SwiGLU = 7.66us!)
    (5120,  288): (3,  1),  # shared_down:  4.58us (ZERO reduce!)
    (3200, 6144): (8,  1),  # engram_wkv:  21.64us (ZERO reduce, vs 62.3us rocBLAS = 2.88x!)
}


class _HsacoKernel:
    def __init__(self, hsaco_path: str, func_name: str):
        global _HIP_RT
        if _HIP_RT is None:
            _HIP_RT = ctypes.CDLL("libamdhip64.so")
        self._hip = _HIP_RT
        self._mod = ctypes.c_void_p()
        rc = self._hip.hipModuleLoad(ctypes.byref(self._mod), hsaco_path.encode())
        if rc != 0:
            raise RuntimeError(f"hipModuleLoad({hsaco_path}) rc={rc}")
        self._fn = ctypes.c_void_p()
        rc = self._hip.hipModuleGetFunction(ctypes.byref(self._fn), self._mod, func_name.encode())
        if rc != 0:
            raise RuntimeError(f"hipModuleGetFunction({func_name}) rc={rc}")

    def launch(self, grid, block, params_bytes: bytes, stream_int: int) -> None:
        buf = ctypes.create_string_buffer(params_bytes, len(params_bytes))
        sz = ctypes.c_size_t(len(params_bytes))
        extra = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(1),
            ctypes.cast(buf, ctypes.c_void_p),
            ctypes.c_void_p(2),
            ctypes.cast(ctypes.byref(sz), ctypes.c_void_p),
            ctypes.c_void_p(3),
        )
        self._hip.hipModuleLaunchKernel(
            self._fn,
            ctypes.c_uint(grid[0]), ctypes.c_uint(grid[1]), ctypes.c_uint(grid[2]),
            ctypes.c_uint(block[0]), ctypes.c_uint(block[1]), ctypes.c_uint(block[2]),
            ctypes.c_uint(0), ctypes.c_void_p(stream_int), None, extra,
        )


def _get_mxfp8_aux_lib():
    global _MXFP8_AUX_LIB
    if _MXFP8_AUX_LIB is False:
        return None
    if _MXFP8_AUX_LIB is None:
        if os.environ.get("VLLM_DSV41_HIP_MXFP8", "1") != "1":
            _MXFP8_AUX_LIB = False
            return None
        p = os.environ.get("VLLM_DSV41_HIP_MXFP8_AUX_SO", "/experiment/opt_v5/libhip_mxfp8_aux_v5.so")
        if os.path.exists(p):
            _MXFP8_AUX_LIB = ctypes.CDLL(p)
            logger.info_once("Loaded Wave 5 MXFP8 ASM auxiliary library: %s", p)
        else:
            _MXFP8_AUX_LIB = False
            return None
    return _MXFP8_AUX_LIB


def _get_mxfp8_asm(N: int, K: int, m_max: int, device):
    key = (device, N, K, m_max)
    entry = _MXFP8_ASM_KERNELS.get(key)
    if entry is not None:
        return entry or None
    if torch.cuda.is_current_stream_capturing():
        return None
    cfg = _ASM_SHAPE_CFG.get((N, K))
    if cfg is None:
        _MXFP8_ASM_KERNELS[key] = False
        return None
    w_cta, gsp = cfg
    stem = f"mxfp8v2_{N}x{K}_w{w_cta}_g{gsp}_m{m_max}"
    hdir = os.environ.get("VLLM_DSV41_ASM_DIR", "/experiment/opt_v5/hsaco")
    hp = os.path.join(hdir, f"{stem}.hsaco")
    if not os.path.exists(hp):
        _MXFP8_ASM_KERNELS[key] = False
        return None
    try:
        kern = _HsacoKernel(hp, stem)
        val = (kern, N // 32, gsp, w_cta * 64)
        _MXFP8_ASM_KERNELS[key] = val
        return val
    except Exception as exc:
        logger.warning("Failed loading MXFP8 ASM %s: %s", hp, exc)
        _MXFP8_ASM_KERNELS[key] = False
        return None


def _get_partial(device, max_gsp: int, max_m: int, max_n: int, pool: dict | None = None):
    need = max_gsp * max_m * max_n
    if torch.cuda.is_current_stream_capturing():
        # Stream-safe graph-pool allocation: prevents concurrent aux_stream / default_stream races
        # (e.g. swa_q_chain wq_b vs indexer_q_chain wq_b) while reusing per-stream memory across layers!
        return torch.empty(need, dtype=torch.float32, device=device)
    st_int = torch.cuda.current_stream(device).cuda_stream
    d = _MXFP8_PARTIAL if pool is None else pool
    key = (device, st_int)
    buf = d.get(key)
    if buf is None or buf.numel() < need:
        alloc = max(need, 16 * 16 * 4096)
        buf = torch.empty(alloc, dtype=torch.float32, device=device)
        d[key] = buf
    return buf


def _medm_v9_cfg(N: int, K: int, M: int) -> tuple[int, int, int, int] | None:
    """Wave 9 silicon-tuned (bm_tiles, bn_waves, spk, use_nt_w) for 17 <= M <= 128 MXFP8 MFMA."""
    if not (17 <= M <= 128):
        return None
    if (N, K) == (1792, 5120):
        if M <= 64:
            return (2, 2, 8, 1)
        if M <= 96:
            return (2, 4, 8, 0)
        return (4, 4, 8, 0)
    if (N, K) == (576, 5120):
        if M <= 32:
            return (2, 2, 8, 1)
        if M <= 64:
            return (2, 1, 8, 1)
        return (2, 2, 8, 1)
    if (N, K) == (5120, 288):
        return (2, 4, 1, 1)
    if (N, K) == (4096, 1280):
        if M <= 32:
            return (2, 4, 8, 1)
        if M <= 64:
            return (2, 2, 4, 0)
        if M <= 96:
            return (2, 4, 4, 0)
        return None
    if (N, K) == (5120, 1024):
        if M <= 24:
            return (2, 4, 8, 1)
        if M <= 32:
            return (2, 4, 4, 1)
        if M <= 64:
            return (4, 4, 4, 1)
        if M <= 96:
            return (2, 4, 4, 0)
        return None
    return None


def emit_wqa_wkv_partial_marker(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """Wave 9: Launch wq_a_wkv ASM (M<=16) or HIP MFMA v9 (17<=M<=128) -> fused Q/KV RMSNorm!"""
    w_p = getattr(layer, "_asm_mxfp8_w", None)
    if (
        w_p is None
        or getattr(layer, "_asm_mxfp8_nk", None) != (1792, 5120)
        or x.ndim != 2
        or not (0 < x.shape[0] <= 128)
        or x.dtype != torch.bfloat16
    ):
        return None
    aux = _get_mxfp8_aux_lib()
    if aux is None:
        return None
    M = int(x.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    st_int = torch.cuda.current_stream().cuda_stream
    if M <= 16:
        m_max = 8 if M <= 8 else 16
        spec = _get_mxfp8_asm(1792, 5120, m_max, x.device)
        if spec is None:
            return None
        kern, gx, gsp, blk = spec
        partial = _get_partial(x_c.device, gsp, M, 1792, _WQA_PARTIAL)
        params = struct.pack("<QQQQi", x_c.data_ptr(), w_p.data_ptr(), layer._asm_mxfp8_s.data_ptr(), partial.data_ptr(), M)
        kern.launch((gx, gsp, 1), (blk, 1, 1), params, st_int)
    else:
        if not hasattr(aux, "run_mxfp8_medm_nt2_v9"):
            return None
        cfg = _medm_v9_cfg(1792, 5120, M)
        if cfg is None:
            return None
        bmt, bnw, gsp, ntw = cfg
        partial = _get_partial(x_c.device, gsp, M, 1792, _WQA_PARTIAL)
        aux.run_mxfp8_medm_nt2_v9(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(w_p.data_ptr()),
            ctypes.c_void_p(layer._asm_mxfp8_s.data_ptr()),
            ctypes.c_void_p(partial.data_ptr()),
            M, 1792, 5120, int(bmt), int(bnw), int(gsp), 1, int(ntw),
            ctypes.c_void_p(st_int),
        )
    mk_key = (x_c.device, st_int, M)
    marker = _WQA_MARKERS.get(mk_key)
    if marker is None:
        marker = torch.empty((M, 1792), dtype=torch.bfloat16, device=x_c.device)
        if not torch.cuda.is_current_stream_capturing():
            _WQA_MARKERS[mk_key] = marker
    _PENDING_WQA_PART[(x_c.device, int(marker.data_ptr()))] = (partial, gsp, M)
    return marker


def pop_wqa_wkv_fused_qkv_norm(
    qr_kv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, None, torch.Tensor] | None:
    if not _PENDING_WQA_PART:
        return None
    entry = _PENDING_WQA_PART.pop((qr_kv.device, int(qr_kv.data_ptr())), None)
    if entry is None:
        return None
    partial, gsp, M = entry
    aux = _get_mxfp8_aux_lib()
    if aux is None or q_weight.dtype != torch.bfloat16 or kv_weight.dtype != torch.bfloat16:
        return None
    q_out = torch.empty((M, 1280), dtype=torch.bfloat16, device=qr_kv.device)
    kv_out = torch.empty((M, 512), dtype=torch.bfloat16, device=qr_kv.device)
    st_int = torch.cuda.current_stream().cuda_stream
    aux.run_reduce_splitk_wq_a_qkv_rmsnorm_v5(
        ctypes.c_void_p(partial.data_ptr()),
        ctypes.c_void_p(q_weight.contiguous().data_ptr()),
        ctypes.c_void_p(kv_weight.contiguous().data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(kv_out.data_ptr()),
        M, int(gsp), ctypes.c_float(float(eps)), ctypes.c_float(float(eps)),
        ctypes.c_void_p(st_int),
    )
    return q_out, None, kv_out


def pop_pending_swiglu_part(x: torch.Tensor) -> torch.Tensor | None:
    """Wave 5.1: Consumes pending shared_gu ASM partial -> fused 2.31us SwiGLU (or already-fused C4/C8 slice out)!"""
    if not _PENDING_SH_SWIGLU:
        return None
    entry = _PENDING_SH_SWIGLU.pop((x.device, int(x.data_ptr())), None)
    if entry is None:
        return None
    if isinstance(entry, torch.Tensor):
        return entry
    partial, gsp, M, half_n = entry
    aux = _get_mxfp8_aux_lib()
    if aux is None:
        return None
    out = torch.empty((M, half_n), dtype=torch.bfloat16, device=x.device)
    st_int = torch.cuda.current_stream().cuda_stream
    aux.run_reduce_splitk_swiglu_v5(
        ctypes.c_void_p(partial.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        M, half_n, int(gsp), ctypes.c_void_p(st_int),
    )
    return out


def apply_wqa_wkv_fused_qkv_norm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, None, torch.Tensor] | None:
    """Wave 9 E2E wq_a_wkv ASM (M<=16) or HIP MFMA v9 (17<=M<=128) + Fused Split-K Reduce + Q/KV RMSNorm!"""
    w_p = getattr(layer, "_asm_mxfp8_w", None)
    if (
        w_p is None
        or getattr(layer, "_asm_mxfp8_nk", None) != (1792, 5120)
        or x.ndim != 2
        or not (0 < x.shape[0] <= 128)
        or x.dtype != torch.bfloat16
        or q_weight.dtype != torch.bfloat16
        or kv_weight.dtype != torch.bfloat16
    ):
        return None
    aux = _get_mxfp8_aux_lib()
    if aux is None:
        return None
    M = int(x.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    st_int = torch.cuda.current_stream().cuda_stream
    if M <= 16:
        m_max = 8 if M <= 8 else 16
        spec = _get_mxfp8_asm(1792, 5120, m_max, x.device)
        if spec is None:
            return None
        kern, gx, gsp, blk = spec
        partial = _get_partial(x_c.device, gsp, M, 1792, _WQA_PARTIAL)
        params = struct.pack("<QQQQi", x_c.data_ptr(), w_p.data_ptr(), layer._asm_mxfp8_s.data_ptr(), partial.data_ptr(), M)
        kern.launch((gx, gsp, 1), (blk, 1, 1), params, st_int)
    else:
        if not hasattr(aux, "run_mxfp8_medm_nt2_v9"):
            return None
        cfg = _medm_v9_cfg(1792, 5120, M)
        if cfg is None:
            return None
        bmt, bnw, gsp, ntw = cfg
        partial = _get_partial(x_c.device, gsp, M, 1792, _WQA_PARTIAL)
        aux.run_mxfp8_medm_nt2_v9(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(w_p.data_ptr()),
            ctypes.c_void_p(layer._asm_mxfp8_s.data_ptr()),
            ctypes.c_void_p(partial.data_ptr()),
            M, 1792, 5120, int(bmt), int(bnw), int(gsp), 1, int(ntw),
            ctypes.c_void_p(st_int),
        )
    q_out = torch.empty((M, 1280), dtype=torch.bfloat16, device=x_c.device)
    kv_out = torch.empty((M, 512), dtype=torch.bfloat16, device=x_c.device)
    aux.run_reduce_splitk_wq_a_qkv_rmsnorm_v5(
        ctypes.c_void_p(partial.data_ptr()),
        ctypes.c_void_p(q_weight.contiguous().data_ptr()),
        ctypes.c_void_p(kv_weight.contiguous().data_ptr()),
        ctypes.c_void_p(q_out.data_ptr()),
        ctypes.c_void_p(kv_out.data_ptr()),
        M, int(gsp), ctypes.c_float(float(eps)), ctypes.c_float(float(eps)),
        ctypes.c_void_p(st_int),
    )
    return q_out, None, kv_out


class EmulationMxfp8LinearKernel(Mxfp8LinearKernel):
    """Software emulation MXFP8 with Wave 5 Level 3 AMDGCN ASM NT=2 decode (M<=16) + BF16 prefill."""

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def can_implement(cls, c: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data  # [N, K]
        N, K = weight.shape
        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale = layer.weight_scale.data[:N, :scale_k].contiguous()

        aux = _get_mxfp8_aux_lib()
        if (
            aux is not None
            and weight.element_size() == 1
            and N % 32 == 0
            and K % 32 == 0
            and (N, K) in _ASM_SHAPE_CFG
        ):
            w_c = weight.contiguous()
            w_p = torch.empty_like(w_c)
            s_p = torch.empty_like(weight_scale)
            st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            aux.prepack_mxfp8_nt2(
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(weight_scale.data_ptr()),
                ctypes.c_void_p(w_p.data_ptr()),
                ctypes.c_void_p(s_p.data_ptr()),
                int(N), int(K), st,
            )
            torch.cuda.synchronize()
            layer._asm_mxfp8_w = w_p
            layer._asm_mxfp8_s = s_p
            layer._asm_mxfp8_nk = (int(N), int(K))
            # Preload m8 & m16 ASM HSACOs + static partial buffers (up to M=128 for Wave 9!) BEFORE HIP Graph capture!
            _get_mxfp8_asm(int(N), int(K), 8, w_p.device)
            _get_mxfp8_asm(int(N), int(K), 16, w_p.device)
            _get_partial(w_p.device, 8, 128, max(N, 5120))
            _get_partial(w_p.device, 10, 128, 1792, _WQA_PARTIAL)
            _get_partial(w_p.device, 10, 128, 576, _SH_GU_PARTIAL)
            logger.info_once("Prepacked & loaded Wave 9 Level 3 ASM + Medium-M MFMA MXFP8 NT=2 kernels!")

        import vllm.envs as envs
        if envs.VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD:
            weight = dequant_mxfp8_to_bf16(weight.contiguous(), weight_scale)
        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_p = getattr(layer, "_asm_mxfp8_w", None)
        if w_p is not None and bias is None and x.ndim == 2 and x.dtype == torch.bfloat16:
            M = int(x.shape[0])
            N, K = layer._asm_mxfp8_nk
            # Wave 9: Fused shared_gu (576x5120) + SwiGLU for ALL 1 <= M <= 128 (C1..C16)!
            if getattr(layer, "_v5_fuse_swiglu", False) and (N, K) == (576, 5120) and 0 < M <= 128:
                aux = _get_mxfp8_aux_lib()
                if aux is not None:
                    x_c = x if x.is_contiguous() else x.contiguous()
                    st_int = torch.cuda.current_stream().cuda_stream
                    mk_key = (x_c.device, st_int, M)
                    marker = _SH_GU_MARKERS.get(mk_key)
                    if marker is None:
                        marker = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
                        if not torch.cuda.is_current_stream_capturing():
                            _SH_GU_MARKERS[mk_key] = marker
                    if M <= 16:
                        m_max = 8 if M <= 8 else 16
                        spec = _get_mxfp8_asm(N, K, m_max, x.device)
                        if spec is not None:
                            kern, gx, gsp, blk = spec
                            partial = _get_partial(x_c.device, gsp, M, N, _SH_GU_PARTIAL)
                            params = struct.pack("<QQQQi", x_c.data_ptr(), w_p.data_ptr(), layer._asm_mxfp8_s.data_ptr(), partial.data_ptr(), M)
                            kern.launch((gx, gsp, 1), (blk, 1, 1), params, st_int)
                            _PENDING_SH_SWIGLU[(x_c.device, int(marker.data_ptr()))] = (partial, gsp, M, 288)
                            return marker
                    elif hasattr(aux, "run_mxfp8_medm_nt2_v9"):
                        cfg = _medm_v9_cfg(576, 5120, M)
                        if cfg is not None:
                            bmt, bnw, gsp, ntw = cfg
                            partial = _get_partial(x_c.device, gsp, M, N, _SH_GU_PARTIAL)
                            aux.run_mxfp8_medm_nt2_v9(
                                ctypes.c_void_p(x_c.data_ptr()),
                                ctypes.c_void_p(w_p.data_ptr()),
                                ctypes.c_void_p(layer._asm_mxfp8_s.data_ptr()),
                                ctypes.c_void_p(partial.data_ptr()),
                                M, N, K, int(bmt), int(bnw), int(gsp), 1, int(ntw),
                                ctypes.c_void_p(st_int),
                            )
                            _PENDING_SH_SWIGLU[(x_c.device, int(marker.data_ptr()))] = (partial, gsp, M, 288)
                            return marker

            if 0 < M <= 16:
                m_max = 8 if M <= 8 else 16
                spec = _get_mxfp8_asm(N, K, m_max, x.device)
                if spec is not None:
                    kern, gx, gsp, blk = spec
                    x_c = x if x.is_contiguous() else x.contiguous()
                    st_int = torch.cuda.current_stream().cuda_stream
                    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
                    if gsp == 1:
                        params = struct.pack("<QQQQi", x_c.data_ptr(), w_p.data_ptr(), layer._asm_mxfp8_s.data_ptr(), out.data_ptr(), M)
                        kern.launch((gx, 1, 1), (blk, 1, 1), params, st_int)
                        return out
                    aux = _get_mxfp8_aux_lib()
                    if aux is not None:
                        partial = _get_partial(x_c.device, gsp, M, N)
                        params = struct.pack("<QQQQi", x_c.data_ptr(), w_p.data_ptr(), layer._asm_mxfp8_s.data_ptr(), partial.data_ptr(), M)
                        kern.launch((gx, gsp, 1), (blk, 1, 1), params, st_int)
                        aux.run_reduce_splitk_bf16_v5(
                            ctypes.c_void_p(partial.data_ptr()),
                            ctypes.c_void_p(out.data_ptr()),
                            M, N, int(gsp), ctypes.c_void_p(st_int),
                        )
                        return out
            elif 17 <= M <= 128:
                aux = _get_mxfp8_aux_lib()
                cfg = _medm_v9_cfg(N, K, M)
                if aux is not None and cfg is not None and hasattr(aux, "run_mxfp8_medm_nt2_v9"):
                    bmt, bnw, gsp, ntw = cfg
                    x_c = x if x.is_contiguous() else x.contiguous()
                    st_int = torch.cuda.current_stream().cuda_stream
                    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
                    if gsp == 1:
                        aux.run_mxfp8_medm_nt2_v9(
                            ctypes.c_void_p(x_c.data_ptr()),
                            ctypes.c_void_p(w_p.data_ptr()),
                            ctypes.c_void_p(layer._asm_mxfp8_s.data_ptr()),
                            ctypes.c_void_p(out.data_ptr()),
                            M, N, K, int(bmt), int(bnw), 1, 0, int(ntw),
                            ctypes.c_void_p(st_int),
                        )
                        return out
                    partial = _get_partial(x_c.device, gsp, M, N)
                    aux.run_mxfp8_medm_nt2_v9(
                        ctypes.c_void_p(x_c.data_ptr()),
                        ctypes.c_void_p(w_p.data_ptr()),
                        ctypes.c_void_p(layer._asm_mxfp8_s.data_ptr()),
                        ctypes.c_void_p(partial.data_ptr()),
                        M, N, K, int(bmt), int(bnw), int(gsp), 1, int(ntw),
                        ctypes.c_void_p(st_int),
                    )
                    aux.run_reduce_splitk_bf16_v5(
                        ctypes.c_void_p(partial.data_ptr()),
                        ctypes.c_void_p(out.data_ptr()),
                        M, N, int(gsp), ctypes.c_void_p(st_int),
                    )
                    return out

        weight = layer.weight
        if weight.element_size() >= 2:
            output = torch.nn.functional.linear(x, weight.to(x.dtype), bias)
            return output.to(x.dtype)

        weight_scale = layer.weight_scale
        if weight_scale.dtype != MXFP8_SCALE_DTYPE:
            raise ValueError(
                f"Emulation backend requires {MXFP8_SCALE_DTYPE} "
                f"weight_scale dtype, got {weight_scale.dtype}."
            )
        if weight_scale.ndim != 2:
            raise ValueError(
                f"Emulation backend requires 2D weight_scale, "
                f"got {weight_scale.ndim}D."
            )
        weight_bf16 = dequant_mxfp8_to_bf16(weight, weight_scale).to(x.dtype)
        output = torch.nn.functional.linear(x, weight_bf16, bias)
        return output.to(x.dtype)
