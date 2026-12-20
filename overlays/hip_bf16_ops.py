"""Wave 5 Level 3 AMDGCN ASM + Zero-Barrier BK=128 MFMA BF16 Small-M GEMM Dispatcher (gfx90a)!
  - lm_head (16160x5120):   132.34us M=6 / 134.63us M=12 (1,250 GB/s vs 179.5us rocBLAS!)
  - wo_a (1024x4096):         8.65us M=6 /  10.83us M=12 (3.58x vs rocBLAS!)
  - router_part (384x5120):   3.89us M=6 /   4.37us M=12 -> feeds router_reduce_topk_mcta_v5 (6.31us)!
  - draft_router (128x5120):  3.29us M=6 /   3.60us M=12 -> feeds router_reduce_topk_mcta_v5!
  - engram_wkv (3200x1024):   5.54us M=6 /   6.61us M=12 (2.04x vs rocBLAS!)
  - indexer_wk (128x5120):    3.30 + 2.01 = 5.31us vs 8.66us rocBLAS!
  - indexer_wp (32x5120):     6.62us 1-kernel vs 8.43us rocBLAS!
"""

import ctypes
import os
import struct
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_HIP_RT = None
_LIB_V3 = None
_LIB_LM = None
_LIB_AUX = None
_LIB_MEDM_V10 = None
_ASM_KERNELS: dict = {}
_PARTIAL: dict = {}
_PARTIAL_ROUTER: dict = {}
_ROUTER_MARKERS: dict = {}
_PENDING_ROUTER_PART: dict = {}

_CFG_FP32 = {
    (1024, 5120): (4, 1, 8),
    (512,  5120): (4, 1, 8),
    (384,  5120): (4, 1, 8),
    (128,  5120): (4, 1, 8),
}
_CFG_BF16 = {
    (1024,  4096): (4, 1, 4),
    (5120, 15360): (4, 1, 4),
}

# (N, K, out_fp32, m_max) -> (hsaco_stem, gx, gy, block_threads, gsp)
_ASM_BF16_SPECS = {
    (1024, 4096, 0,  8): ("bf16_nt1_1024x4096_wk4_wn1_g1_m8_b",   64, 1, 256, 1),
    (1024, 4096, 0, 16): ("bf16_nt1_1024x4096_wk4_wn1_g1_m16_b",  64, 1, 256, 1),
    (384,  5120, 1,  8): ("bf16_nt1_384x5120_wk2_wn2_g8_m8_f",    12, 8, 256, 8),
    (384,  5120, 1, 16): ("bf16_nt1_384x5120_wk2_wn2_g8_m16_f",   12, 8, 256, 8),
    (128,  5120, 1,  8): ("bf16_nt1_128x5120_wk2_wn1_g8_m8_f",     8, 8, 128, 8),
    (128,  5120, 1, 16): ("bf16_nt1_128x5120_wk2_wn1_g8_m16_f",    8, 8, 128, 8),
    (128,   512, 0,  8): ("bf16_nt1_128x512_wk4_wn1_g1_m8_b",      8, 1, 256, 1),
    (128,   512, 0, 16): ("bf16_nt1_128x512_wk4_wn1_g1_m16_b",     8, 1, 256, 1),
    (1024, 5120, 1,  8): ("bf16_nt1_1024x5120_wk8_wn1_g1_m8_f",   64, 1, 512, 1),
    (1024, 5120, 1, 16): ("bf16_nt1_1024x5120_wk8_wn1_g1_m16_f",  64, 1, 512, 1),
    (640, 15360, 0,  8): ("bf16_nt1_640x15360_wk4_wn1_g2_m8_b",   40, 2, 256, 2),
    (640, 15360, 0, 16): ("bf16_nt1_640x15360_wk4_wn1_g2_m16_b",  40, 2, 256, 2),
    (32,   5120, 1,  8): ("bf16_32x5120_wk8_wn1_g1_m8_f",          2, 1, 512, 1),
    (32,   5120, 1, 16): ("bf16_32x5120_wk8_wn1_g1_m16_f",         2, 1, 512, 1),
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


def _get_asm_bf16(N: int, K: int, out_fp32: int, m_max: int, device):
    if os.environ.get("VLLM_DSV41_ASM_BF16", "1") != "1":
        return None
    key = (device, N, K, out_fp32, m_max)
    entry = _ASM_KERNELS.get(key)
    if entry is not None:
        return entry or None
    if torch.cuda.is_current_stream_capturing():
        return None
    spec = _ASM_BF16_SPECS.get((N, K, out_fp32, m_max))
    if spec is None:
        _ASM_KERNELS[key] = False
        return None
    stem, gx, gy, blk, gsp = spec
    hdir = os.environ.get("VLLM_DSV41_ASM_DIR", "/experiment/opt_v5/hsaco")
    hp = os.path.join(hdir, f"{stem}.hsaco")
    if not os.path.exists(hp):
        _ASM_KERNELS[key] = False
        return None
    try:
        kern = _HsacoKernel(hp, stem)
        val = (kern, gx, gy, blk, gsp)
        _ASM_KERNELS[key] = val
        return val
    except Exception as exc:
        logger.warning("Failed loading BF16 ASM %s: %s", hp, exc)
        _ASM_KERNELS[key] = False
        return None


def preload_bf16_asm_kernels(device) -> None:
    """Load ALL Level 3 ASM BF16 kernels BEFORE any HIP Graph capture!"""
    if os.environ.get("VLLM_DSV41_ASM_BF16", "1") != "1":
        return
    loaded = 0
    for (N, K, ofp, mm) in _ASM_BF16_SPECS:
        if _get_asm_bf16(N, K, ofp, mm, device) is not None:
            loaded += 1
    _get_lib_lm()
    _get_lib_aux()
    _get_lib_medm_v10()
    _get_partial(device, 8, 16, 5120)
    _get_router_partial(device, 8, 16, 384)
    if loaded > 0:
        logger.info_once("Preloaded %d Wave 5 Level 3 ASM BF16 decode kernels!", loaded)


def _get_lib_v3():
    global _LIB_V3
    if _LIB_V3 is False:
        return None
    if _LIB_V3 is None:
        if os.environ.get("VLLM_DSV41_HIP_BF16_MM", "1") != "1":
            _LIB_V3 = False
            return None
        p = os.environ.get("VLLM_DSV41_HIP_BF16_MM_SO", "/experiment/opt_v5/libhip_bf16_gemm_v3.so")
        _LIB_V3 = ctypes.CDLL(p) if os.path.exists(p) else False
    return _LIB_V3 or None


def _get_lib_lm():
    global _LIB_LM
    if _LIB_LM is False:
        return None
    if _LIB_LM is None:
        if os.environ.get("VLLM_DSV41_HIP_BF16_MM", "1") != "1":
            _LIB_LM = False
            return None
        p = os.environ.get("VLLM_DSV41_HIP_LM_HEAD_SO", "/experiment/opt_v5/libhip_prefill_slc_v5.so")
        if os.path.exists(p):
            _LIB_LM = ctypes.CDLL(p)
            logger.info_once("Loaded Wave 5 zero-barrier BK=128 lm_head library: %s", p)
        else:
            _LIB_LM = False
    return _LIB_LM or None


def _get_lib_aux():
    global _LIB_AUX
    if _LIB_AUX is False:
        return None
    if _LIB_AUX is None:
        p = os.environ.get("VLLM_DSV41_HIP_MXFP8_AUX_SO", "/experiment/opt_v5/libhip_mxfp8_aux_v5.so")
        _LIB_AUX = ctypes.CDLL(p) if os.path.exists(p) else False
    return _LIB_AUX or None


def _get_lib_medm_v10():
    global _LIB_MEDM_V10
    if _LIB_MEDM_V10 is False:
        return None
    if _LIB_MEDM_V10 is None:
        if os.environ.get("VLLM_DSV41_HIP_BF16_MEDM_V10", "1") != "1":
            _LIB_MEDM_V10 = False
            return None
        p = os.environ.get("VLLM_DSV41_HIP_BF16_MEDM_V10_SO", "/experiment/opt_v5/libhip_bf16_medm_v10.so")
        if os.path.exists(p):
            _LIB_MEDM_V10 = ctypes.CDLL(p)
            logger.info_once("Loaded Wave 10B Medium-M Split-K MFMA BF16 library: %s", p)
        else:
            _LIB_MEDM_V10 = False
    return _LIB_MEDM_V10 or None


def _get_partial(device, gsp: int, M: int, N: int) -> torch.Tensor:
    need = gsp * M * N
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(need, dtype=torch.float32, device=device)
    st_int = torch.cuda.current_stream(device).cuda_stream
    key = (device, st_int)
    buf = _PARTIAL.get(key)
    if buf is None or buf.numel() < need:
        alloc = max(need, 8 * 128 * 1024)
        buf = torch.empty(alloc, dtype=torch.float32, device=device)
        _PARTIAL[key] = buf
    return buf


def _get_router_partial(device, gsp: int, M: int, N: int) -> torch.Tensor:
    need = gsp * M * N
    if torch.cuda.is_current_stream_capturing():
        return torch.empty(need, dtype=torch.float32, device=device)
    st_int = torch.cuda.current_stream(device).cuda_stream
    key = (device, st_int)
    buf = _PARTIAL_ROUTER.get(key)
    if buf is None or buf.numel() < need:
        alloc = max(need, 8 * 128 * 384)
        buf = torch.empty(alloc, dtype=torch.float32, device=device)
        _PARTIAL_ROUTER[key] = buf
    return buf


def hip_bf16_lm_head(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Wave 5 zero-barrier 1-wave BK=128 MFMA lm_head for M <= 16 (132.34us M=6 / 134.63us M=12, 1250 GB/s!)."""
    lib = _get_lib_lm()
    if lib is None or x.ndim != 2 or weight.ndim != 2:
        return None
    M, K = x.shape
    N, Kw = weight.shape
    if not (1 <= M <= 16 and K == Kw and (K & 127) == 0 and (N & 31) == 0 and N >= 4096):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
    st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    lib.run_lm_head_1w(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(M), int(N), int(K), 2, st,
    )
    return out


def hip_bf16_router_partial(x: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Wave 5 ASM (M<=16) + Wave 10B Split-K MFMA (17<=M<=128) router partial -> fused topk_softplus_sqrt!"""
    if x.ndim != 2 or weight.ndim != 2:
        return None
    M, K = x.shape
    N, Kw = weight.shape
    if not (1 <= M <= 128 and N in (384, 128) and K == 5120 and Kw == 5120):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    st_int = torch.cuda.current_stream().cuda_stream
    if M <= 16:
        m_max = 8 if M <= 8 else 16
        spec = _get_asm_bf16(N, K, 1, m_max, x.device)
        if spec is None:
            return None
        kern, gx, gy, blk, gsp = spec
        part = _get_router_partial(x_c.device, gsp, M, N)
        params = struct.pack("<QQQi", x_c.data_ptr(), w_c.data_ptr(), part.data_ptr(), int(M))
        kern.launch((gx, gy, 1), (blk, 1, 1), params, st_int)
        return part, gsp
    lib10 = _get_lib_medm_v10()
    if lib10 is None:
        return None
    # Silicon-tuned Wave 10B configs:
    #   router (384x5120): M<=64 -> cfg=0,spk=8,nt=0 (10.6-12.4us, 3.25-11.2x!); M>64 -> cfg=2,spk=8,nt=1 (13.6-14.3us, 2.8x!)
    #   draft_router (128x5120): M<=128 -> cfg=0,spk=8,nt=0 (9.4-10.3us, 3.9-12.5x!)
    cfg_id, gsp, nt = (2, 8, 1) if (N == 384 and M > 64) else (0, 8, 0)
    part = _get_router_partial(x_c.device, gsp, M, N)
    lib10.run_bf16_medm_v10(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        ctypes.c_void_p(part.data_ptr()),
        int(M), int(N), int(K), int(cfg_id), int(gsp), 1, int(nt),
        ctypes.c_void_p(st_int),
    )
    return part, gsp


def emit_router_partial_marker(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    res = hip_bf16_router_partial(x, weight)
    if res is None:
        return None
    part, splits = res
    M = int(x.shape[0])
    N = int(weight.shape[0])
    dev = x.device
    st_int = torch.cuda.current_stream().cuda_stream
    if torch.cuda.is_current_stream_capturing():
        marker = torch.empty((M, N), dtype=torch.float32, device=dev)
    else:
        mk_key = (dev, st_int, M, N)
        marker = _ROUTER_MARKERS.get(mk_key)
        if marker is None:
            marker = torch.empty((M, N), dtype=torch.float32, device=dev)
            _ROUTER_MARKERS[mk_key] = marker
    _PENDING_ROUTER_PART[(dev, int(marker.data_ptr()))] = (part, splits, M, N)
    return marker


def pop_pending_router_part(gating_output: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    if not _PENDING_ROUTER_PART:
        return None
    entry = _PENDING_ROUTER_PART.pop((gating_output.device, int(gating_output.data_ptr())), None)
    if entry is None:
        return None
    part, splits, M, N = entry
    if int(gating_output.shape[0]) != M or int(gating_output.shape[1]) != N:
        return None
    return part, splits


def reduce_router_part_fallback(part: torch.Tensor, splits: int, M: int, N: int) -> torch.Tensor:
    return part[: splits * M * N].view(splits, M, N).sum(dim=0)


def hip_bf16_to_fp32_smallm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Compute x @ weight.T -> fp32: ASM (M<=16) + Wave 10B MFMA (17<=M<=128 for compressor/router) + HIP V3."""
    if x.ndim != 2 or weight.ndim != 2:
        return None
    M, K = x.shape
    N, Kw = weight.shape
    if not (0 < M <= 128 and K == Kw and (K & 31) == 0 and (N & 3) == 0):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    st_int = torch.cuda.current_stream().cuda_stream

    # Fast Level 3 ASM single-kernel path (e.g. indexer_wp 32x5120 -> 6.62us!)
    if M <= 16:
        m_max = 8 if M <= 8 else 16
        spec = _get_asm_bf16(N, K, 1, m_max, x_c.device)
        if spec is not None and spec[4] == 1:
            kern, gx, gy, blk, _ = spec
            out = torch.empty((M, N), dtype=torch.float32, device=x_c.device)
            params = struct.pack("<QQQi", x_c.data_ptr(), w_c.data_ptr(), out.data_ptr(), int(M))
            kern.launch((gx, gy, 1), (blk, 1, 1), params, st_int)
            return out

    # Wave 10B Medium-M Split-K MFMA BF16->FP32 (17 <= M <= 128, K%64==0, N%64==0):
    #   compressor (1024, 5120): 18.1-35.6us vs 40-237us rocBLAS (1.45x-13.1x!)
    #   router (384, 5120) / draft_router (128, 5120) fallback if unfused
    if 17 <= M <= 128 and (K & 63) == 0 and (N & 63) == 0 and (N, K) in ((1024, 5120), (512, 5120), (384, 5120), (128, 5120)):
        lib10 = _get_lib_medm_v10()
        if lib10 is not None:
            if (N, K) == (1024, 5120):
                cfg_id, gsp, nt = (4, 8, 1) if M <= 64 else ((1, 4, 1) if M <= 96 else (4, 4, 1))
            elif (N, K) == (384, 5120):
                cfg_id, gsp, nt = (0, 8, 0) if M <= 64 else (2, 8, 1)
            else:
                cfg_id, gsp, nt = (0, 8, 0) if M <= 64 else (1, 4, 1)
            part = _get_partial(x_c.device, gsp, M, N)
            out = torch.empty((M, N), dtype=torch.float32, device=x_c.device)
            st = ctypes.c_void_p(st_int)
            lib10.run_bf16_medm_v10(
                ctypes.c_void_p(x_c.data_ptr()),
                ctypes.c_void_p(w_c.data_ptr()),
                ctypes.c_void_p(part.data_ptr()),
                int(M), int(N), int(K), int(cfg_id), int(gsp), 1, int(nt), st,
            )
            lib10.run_reduce_splitk_fp32_v10(
                ctypes.c_void_p(part.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                int(M), int(N), int(gsp), st,
            )
            return out

    if M > 48:
        return None
    lib = _get_lib_v3()
    if lib is None:
        return None
    wk, nt, gsp = _CFG_FP32.get((N, K), (4, 1, 4))
    if M > 16 and gsp > 4:
        gsp = 4
    partial = _get_partial(x_c.device, gsp, M, N)
    out = torch.empty((M, N), dtype=torch.float32, device=x_c.device)
    st = ctypes.c_void_p(st_int)
    lib.run_bf16_smallm_cfg(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        ctypes.c_void_p(partial.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(M), int(N), int(K), 1, int(wk), int(nt), int(gsp), st,
    )
    return out


def hip_bf16_to_bf16_smallm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Compute x @ weight.T -> bf16: ASM (M<=16) + Wave 10B MFMA (17<=M<=128 for wo_a 1024x4096: 1.32-2.39x!)."""
    if x.ndim != 2 or weight.ndim != 2:
        return None
    M, K = x.shape
    N, Kw = weight.shape
    if not (0 < M <= 128 and K == Kw and (K & 31) == 0 and (N & 3) == 0):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    st_int = torch.cuda.current_stream().cuda_stream

    if M > 16:
        if (N, K) == (1024, 4096):
            lib10 = _get_lib_medm_v10()
            aux = _get_lib_aux()
            if lib10 is not None and aux is not None:
                cfg_id, gsp, nt = (4, 8, 1) if M <= 64 else (4, 4, 1)
                part = _get_partial(x_c.device, gsp, M, N)
                out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
                st = ctypes.c_void_p(st_int)
                lib10.run_bf16_medm_v10(
                    ctypes.c_void_p(x_c.data_ptr()),
                    ctypes.c_void_p(w_c.data_ptr()),
                    ctypes.c_void_p(part.data_ptr()),
                    int(M), int(N), int(K), int(cfg_id), int(gsp), 1, int(nt), st,
                )
                aux.run_reduce_splitk_bf16_v5(
                    ctypes.c_void_p(part.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    int(M), int(N), int(gsp), st,
                )
                return out
        return None

    m_max = 8 if M <= 8 else 16
    spec = _get_asm_bf16(N, K, 0, m_max, x_c.device)
    if spec is not None:
        kern, gx, gy, blk, gsp = spec
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
        if gsp == 1:
            params = struct.pack("<QQQi", x_c.data_ptr(), w_c.data_ptr(), out.data_ptr(), int(M))
            kern.launch((gx, gy, 1), (blk, 1, 1), params, st_int)
            return out
        aux = _get_lib_aux()
        if aux is not None:
            part = _get_partial(x_c.device, gsp, M, N)
            params = struct.pack("<QQQi", x_c.data_ptr(), w_c.data_ptr(), part.data_ptr(), int(M))
            kern.launch((gx, gy, 1), (blk, 1, 1), params, st_int)
            aux.run_reduce_splitk_bf16_v5(
                ctypes.c_void_p(part.data_ptr()),
                ctypes.c_void_p(out.data_ptr()),
                int(M), int(N), int(gsp), ctypes.c_void_p(st_int),
            )
            return out

    lib = _get_lib_v3()
    if lib is None:
        return None
    cfg = _CFG_BF16.get((N, K))
    if cfg is None:
        return None
    wk, nt, gsp = cfg
    partial = _get_partial(x_c.device, gsp, M, N)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x_c.device)
    st = ctypes.c_void_p(st_int)
    lib.run_bf16_smallm_cfg(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        ctypes.c_void_p(partial.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(M), int(N), int(K), 0, int(wk), int(nt), int(gsp), st,
    )
    return out
