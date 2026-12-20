"""Wave 2 ETP8 Unpadded + HIP V4 Decode + Level 3 AMDGCN ASM (.hsaco) Prefill MXFP4 MoE for MI250 (gfx90a)."""

import ctypes
import os
import struct
import torch

from vllm.logger import init_logger
from vllm.model_executor.utils import replace_parameter

logger = init_logger(__name__)

_HIP_LIB = None
_ASM_KERNELS: dict = {}
_LUT_CACHE: dict = {}
_HIP_BUFS: dict = {}
_HIP_PREFILL_SCRATCH: dict = {}
_HIP_RUNTIME = None
_PENDING_MOE_PLAN: dict = {}
_DEC_ASM_CACHE: dict = {}
_R5_AUX_LIB = None
_V5_ALLOW_DEFER_MOE_F32 = False
_PENDING_MOE_F32: dict = {}


def set_v5_defer_moe_f32(allow: bool) -> None:
    global _V5_ALLOW_DEFER_MOE_F32
    _V5_ALLOW_DEFER_MOE_F32 = bool(allow)


def pop_pending_moe_f32(tensor: torch.Tensor) -> torch.Tensor | None:
    if not _PENDING_MOE_F32:
        return None
    return _PENDING_MOE_F32.pop((tensor.device, int(tensor.data_ptr())), None)


def _get_r5_aux_lib():
    global _R5_AUX_LIB
    if _R5_AUX_LIB is False:
        return None
    if _R5_AUX_LIB is None:
        p = os.environ.get("VLLM_DSV41_HIP_TOPK_SO", "/experiment/opt_v5/libhip_router_topk_plan_v5.so")
        _R5_AUX_LIB = ctypes.CDLL(p) if os.path.exists(p) else False
    return _R5_AUX_LIB or None


def _get_dec_asm_kernels(topk: int, dev):
    if os.environ.get("VLLM_DSV41_ASM_DEC_MOE", "1") != "1":
        return None
    key = (int(topk), dev)
    val = _DEC_ASM_CACHE.get(key)
    if val is not None:
        return val or None
    if torch.cuda.is_current_stream_capturing():
        return None
    hdir = os.environ.get("VLLM_DSV41_ASM_DIR", "/experiment/opt_v5/hsaco")
    g1_name = f"dec_g1_x9_w8_lut_s1_k{topk}_v2"
    g2_c1_name = "dec_g2_w2_perm_s1_p1_k6_v2" if topk == 6 else "dec_g2_w2_np1_perm_s1_p1_k3_v3"
    g2_c2_name = f"dec_g2_w2_lut_s1_p2_k{topk}_v2"
    p_g1 = os.path.join(hdir, f"{g1_name}.hsaco")
    p_g2_1 = os.path.join(hdir, f"{g2_c1_name}.hsaco")
    p_g2_2 = os.path.join(hdir, f"{g2_c2_name}.hsaco")
    if not os.path.exists(p_g2_1) and os.path.exists(p_g2_2):
        p_g2_1, g2_c1_name = p_g2_2, g2_c2_name
    if not (os.path.exists(p_g1) and os.path.exists(p_g2_1) and os.path.exists(p_g2_2)):
        _DEC_ASM_CACHE[key] = False
        return None
    try:
        k_g1 = _HsacoKernel(p_g1, g1_name)
        k_g2_1 = _HsacoKernel(p_g2_1, g2_c1_name)
        k_g2_2 = k_g2_1 if p_g2_2 == p_g2_1 else _HsacoKernel(p_g2_2, g2_c2_name)
        _DEC_ASM_CACHE[key] = (k_g1, k_g2_1, k_g2_2)
        logger.info_once("Loaded Wave 5.4 Level 3 ASM decode MXFP4 MoE kernels (K=%d: %s + %s/%s)", topk, g1_name, g2_c1_name, g2_c2_name)
        return _DEC_ASM_CACHE[key]
    except Exception as exc:
        logger.warning("Decode ASM MoE load failed: %s", exc)
        _DEC_ASM_CACHE[key] = False
        return None


def get_decode_plan_bufs(TL: int, dev):
    return (
        _hbuf("dec_exp", (TL,), torch.int32, dev),
        _hbuf("dec_off", (TL,), torch.int32, dev),
        _hbuf("dec_cnt", (TL,), torch.int32, dev),
        _hbuf("dec_ord", (TL,), torch.int32, dev),
    )


def set_pending_moe_plan(topk_ids: torch.Tensor, T: int, K: int, bufs) -> None:
    _PENDING_MOE_PLAN[(topk_ids.device, int(topk_ids.data_ptr()))] = (int(T), int(K), bufs)


def pop_pending_moe_plan(topk_ids: torch.Tensor, T: int, K: int):
    if not _PENDING_MOE_PLAN:
        return None
    entry = _PENDING_MOE_PLAN.pop((topk_ids.device, int(topk_ids.data_ptr())), None)
    if entry is None:
        return None
    et, ek, bufs = entry
    if et != int(T) or ek != int(K):
        return None
    return bufs


class _HsacoKernel:
    def __init__(self, hsaco_path: str, func_name: str):
        global _HIP_RUNTIME
        if _HIP_RUNTIME is None:
            _HIP_RUNTIME = ctypes.CDLL("libamdhip64.so")
        self.mod = ctypes.c_void_p()
        self.fn = ctypes.c_void_p()
        rc = _HIP_RUNTIME.hipModuleLoad(ctypes.byref(self.mod), hsaco_path.encode())
        assert rc == 0, f"hipModuleLoad failed rc={rc} on {hsaco_path}"
        rc = _HIP_RUNTIME.hipModuleGetFunction(ctypes.byref(self.fn), self.mod, func_name.encode())
        assert rc == 0, f"hipModuleGetFunction failed rc={rc} for {func_name}"

    def launch(self, grid, block, packed_args: bytes, stream_ptr: int):
        buf = ctypes.create_string_buffer(packed_args)
        sz = ctypes.c_size_t(len(packed_args))
        cfg = (ctypes.c_void_p * 5)(
            ctypes.c_void_p(1), ctypes.cast(buf, ctypes.c_void_p),
            ctypes.c_void_p(2), ctypes.cast(ctypes.byref(sz), ctypes.c_void_p),
            ctypes.c_void_p(3),
        )
        rc = _HIP_RUNTIME.hipModuleLaunchKernel(
            self.fn,
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            0, ctypes.c_void_p(stream_ptr), None, cfg,
        )
        assert rc == 0, f"hipModuleLaunchKernel failed rc={rc}"


def _get_hip_lib():
    global _HIP_LIB
    if _HIP_LIB is False:
        return None
    if _HIP_LIB is None:
        if os.environ.get("VLLM_DSV41_HIP_MOE", "1") != "1":
            _HIP_LIB = False
            return None
        so_path = os.environ.get(
            "VLLM_DSV41_HIP_MOE_SO", "/experiment/opt_v5/libhip_moe_etp8_v6.so"
        )
        if os.path.exists(so_path):
            _HIP_LIB = ctypes.CDLL(so_path)
            logger.info_once("Loaded Wave 4 HIP V6 MXFP4 MoE library: %s", so_path)
        else:
            logger.warning("HIP MoE library %s not found, falling back to Triton", so_path)
            _HIP_LIB = False
            return None
    return _HIP_LIB


def _get_lut_tensor(device):
    t = _LUT_CACHE.get(device)
    if t is None:
        vals = [0x0000,0x3F00,0x3F80,0x3FC0,0x4000,0x4040,0x4080,0x40C0,
                0x8000,0xBF00,0xBF80,0xBFC0,0xC000,0xC040,0xC080,0xC0C0]
        arr = [(vals[i >> 4] << 16) | vals[i & 15] for i in range(256)]
        t = torch.tensor(arr, dtype=torch.int64, device=device).to(torch.int32).contiguous()
        _LUT_CACHE[device] = t
    return t


def _get_asm_pair(topk: int, device):
    if os.environ.get("VLLM_DSV41_ASM_MOE", "1") != "1":
        return None
    key = (topk, device)
    pair = _ASM_KERNELS.get(key)
    if pair is False:
        return None
    if pair is None:
        hdir = os.environ.get("VLLM_DSV41_ASM_HSACO_DIR", "/experiment/opt_v5/hsaco")
        g1_name = f"mxfp4_g1_l2swiz_k{topk}"
        g2_name = f"mxfp4_g2_w8_l2swiz_k{topk}"
        p1 = os.path.join(hdir, f"{g1_name}.hsaco")
        p2 = os.path.join(hdir, f"{g2_name}.hsaco")
        if os.path.exists(p1) and os.path.exists(p2):
            with torch.cuda.device(device):
                pair = (_HsacoKernel(p1, g1_name), _HsacoKernel(p2, g2_name))
                _get_lut_tensor(device)
            _ASM_KERNELS[key] = pair
            logger.info_once("Loaded Level 3 AMDGCN ASM MoE HSACOs (topk=%d): %s, %s", topk, p1, p2)
        else:
            _ASM_KERNELS[key] = False
            return None
    return pair


def _hbuf(key, shape, dtype, device, zero=False):
    k = (key, shape, dtype, device)
    t = _HIP_BUFS.get(k)
    if t is None:
        t = torch.zeros(shape, dtype=dtype, device=device) if zero else torch.empty(shape, dtype=dtype, device=device)
        _HIP_BUFS[k] = t
    return t


def _pf_scratch(name, need_elems, dtype, device):
    k = (name, dtype, device)
    t = _HIP_PREFILL_SCRATCH.get(k)
    if t is None or t.numel() < need_elems:
        t = torch.empty(need_elems, dtype=dtype, device=device)
        _HIP_PREFILL_SCRATCH[k] = t
    return t


def _enabled() -> bool:
    return os.environ.get("VLLM_DSV41_FUSED_MOE", "0") == "1"


def _hip_moe_forward(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w13_u: torch.Tensor,
    s13_u: torch.Tensor,
    w2_u: torch.Tensor,
    s2_u: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    limit: float,
    shared_experts=None,
) -> torch.Tensor:
    lib = _get_hip_lib()
    T, H = hidden_states.shape
    K = topk_ids.shape[1]
    E = w13_u.shape[0]
    I = 288
    TL = T * K
    dev = hidden_states.device

    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    flat_ids = topk_ids.reshape(-1)
    if flat_ids.dtype != torch.int32 or not flat_ids.is_contiguous():
        flat_ids = flat_ids.to(torch.int32).contiguous()
    tw = topk_weights.reshape(-1)
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.float().contiguous()

    stream_int = torch.cuda.current_stream().cuda_stream
    stream = ctypes.c_void_p(stream_int)

    _dec_tl_cap = 1024 if (hasattr(lib, "run_plan_decode_groups_v8") and E <= 512) else 256
    if TL <= _dec_tl_cap:
        # Wave 4/8 HIP V6/V8: skip_plan (TL<=256) or 1-CTA counting-sort group planner (256<TL<=1024, 10.5us vs 142us!)
        # + Level 3 AMDGCN ASM Decode MXFP4 MoE for ALL C1..C16 (T<=128: 1.88x-2.62x faster than prefill ASM!)
        _max_g = TL if TL <= 256 else min(TL, E + (TL // 8))
        _plan = pop_pending_moe_plan(topk_ids, T, K) if TL <= 256 else None
        if _plan is not None:
            exp_ids, grp_offs, grp_cnts, order = _plan
            skip_plan = 1
        elif TL <= 256:
            exp_ids, grp_offs, grp_cnts, order = get_decode_plan_bufs(TL, dev)
            skip_plan = 0
        else:
            exp_ids = _hbuf("dec_exp_v8", (_max_g,), torch.int32, dev)
            grp_offs = _hbuf("dec_off_v8", (_max_g,), torch.int32, dev)
            grp_cnts = _hbuf("dec_cnt_v8", (_max_g,), torch.int32, dev)
            order = _hbuf("dec_ord_v8", (TL,), torch.int32, dev)
            skip_plan = 0
        inter = _hbuf("dec_inter", (TL, I), torch.bfloat16, dev)
        out_f32 = _hbuf("dec_out_f32", (T, H), torch.float32, dev, zero=True)
        if T <= 12 and K == 3:
            waves, g1_sp, g2_npw, g2_perm = 4, 2, 1, 1   # draft: 50.09us vs 55.75us V5!
        elif T <= 8 and K == 6:
            waves, g1_sp, g2_npw, g2_perm = 4, 1, 2, 0   # target C1: 101.87us vs 102.92us V5!
        else:
            waves, g1_sp, g2_npw, g2_perm = 4, 1, 1, 1   # C2/C4/C8/C16 winner!
        _dec_asm = _get_dec_asm_kernels(K, dev) if (TL <= _dec_tl_cap and K in (3, 6)) else None
        _r5_aux = _get_r5_aux_lib() if _dec_asm is not None else None
        if _dec_asm is not None and _r5_aux is not None:
            _can_run_asm = (skip_plan == 1)
            if not _can_run_asm and TL <= 256 and hasattr(_r5_aux, "run_plan_decode_groups_v5"):
                _r5_aux.run_plan_decode_groups_v5(
                    ctypes.c_void_p(flat_ids.data_ptr()),
                    ctypes.c_void_p(exp_ids.data_ptr()),
                    ctypes.c_void_p(grp_offs.data_ptr()),
                    ctypes.c_void_p(grp_cnts.data_ptr()),
                    ctypes.c_void_p(order.data_ptr()),
                    int(TL), stream,
                )
                _can_run_asm = True
            elif not _can_run_asm and TL <= _dec_tl_cap and hasattr(lib, "run_plan_decode_groups_v8"):
                lib.run_plan_decode_groups_v8(
                    ctypes.c_void_p(flat_ids.data_ptr()),
                    ctypes.c_void_p(exp_ids.data_ptr()),
                    ctypes.c_void_p(grp_offs.data_ptr()),
                    ctypes.c_void_p(grp_cnts.data_ptr()),
                    ctypes.c_void_p(order.data_ptr()),
                    int(TL), int(E), int(_max_g), stream,
                )
                _can_run_asm = True
            if _can_run_asm:
                k_g1, k_g2_1, k_g2_2 = _dec_asm
                k_g2 = k_g2_1 if (K == 3 and T <= 12) or (K == 6 and T <= 6) else k_g2_2
                lut_t = _get_lut_tensor(dev)
                p_g1 = struct.pack(
                    "<QQQQQQQQQif",
                    x_c.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
                    exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
                    order.data_ptr(), inter.data_ptr(), lut_t.data_ptr(),
                    int(TL), float(limit),
                )
                k_g1.launch((9, _max_g, 1), (512, 1, 1), p_g1, stream_int)
                p_g2 = struct.pack(
                    "<QQQQQQQQQQ",
                    inter.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
                    exp_ids.data_ptr(), grp_offs.data_ptr(), grp_cnts.data_ptr(),
                    order.data_ptr(), tw.data_ptr(), out_f32.data_ptr(), lut_t.data_ptr(),
                )
                k_g2.launch((40, _max_g, 1), (128, 1, 1), p_g2, stream_int)

                # Check shared_experts fusion (either defer out_f32 to fused xGMI AR+mHC OR fuse into 1.74us cvt+zero+add!)
                _sh_out = None
                if (
                    shared_experts is not None
                    and os.environ.get("VLLM_DSV41_FUSE_MOE_SHARED_ADD", "1") == "1"
                    and getattr(shared_experts, "_wave4_can_fuse", False)
                    and hasattr(shared_experts, "_output")
                ):
                    if getattr(shared_experts, "_wave4_overlapping", False):
                        shared_experts.wait()
                        shared_experts._wave4_waited = True
                    _cand = shared_experts._output[shared_experts._output_idx]
                    if (
                        _cand is not None
                        and _cand.shape == output.shape
                        and _cand.dtype == output.dtype
                        and _cand.is_contiguous()
                    ):
                        _sh_out = _cand

                if _V5_ALLOW_DEFER_MOE_F32 and _sh_out is not None and H == 5120:
                    # Wave 5 ULTIMATE SEAM FUSION: skip cvt+zero+add AND skip AR -> next layer's 1-kernel xGMI AR+mHC!
                    shared_experts._wave4_added_into = _sh_out.data_ptr()
                    shared_experts._v5_deferred_ar_ptr = _sh_out.data_ptr()
                    _PENDING_MOE_F32[(dev, int(_sh_out.data_ptr()))] = out_f32
                    return _sh_out

                _sh_ptr = _sh_out.data_ptr() if _sh_out is not None else 0
                _r5_aux.run_f32_to_bf16_zero_add_v5(
                    ctypes.c_void_p(out_f32.data_ptr()),
                    ctypes.c_void_p(_sh_ptr),
                    ctypes.c_void_p(output.data_ptr()),
                    int(T * H), stream,
                )
                if _sh_out is not None:
                    shared_experts._wave4_added_into = output.data_ptr()
                return output

        if not skip_plan and TL <= 256:
            _r5_p = _get_r5_aux_lib()
            if _r5_p is not None and hasattr(_r5_p, "run_plan_decode_groups_v5"):
                _r5_p.run_plan_decode_groups_v5(
                    ctypes.c_void_p(flat_ids.data_ptr()),
                    ctypes.c_void_p(exp_ids.data_ptr()),
                    ctypes.c_void_p(grp_offs.data_ptr()),
                    ctypes.c_void_p(grp_cnts.data_ptr()),
                    ctypes.c_void_p(order.data_ptr()),
                    int(TL), stream,
                )
                skip_plan = 1

        part_ptr = (
            _hbuf("dec_part_g1", (2, TL, 2 * I), torch.float32, dev).data_ptr()
            if g1_sp == 2
            else 0
        )
        lib.run_etp8_decode_v6_cfg(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(w13_u.data_ptr()),
            ctypes.c_void_p(s13_u.data_ptr()),
            ctypes.c_void_p(w2_u.data_ptr()),
            ctypes.c_void_p(s2_u.data_ptr()),
            ctypes.c_void_p(flat_ids.data_ptr()),
            ctypes.c_void_p(tw.data_ptr()),
            ctypes.c_void_p(exp_ids.data_ptr()),
            ctypes.c_void_p(grp_offs.data_ptr()),
            ctypes.c_void_p(grp_cnts.data_ptr()),
            ctypes.c_void_p(order.data_ptr()),
            ctypes.c_void_p(inter.data_ptr()),
            ctypes.c_void_p(part_ptr),
            ctypes.c_void_p(out_f32.data_ptr()),
            ctypes.c_void_p(output.data_ptr()),
            int(T), int(K), ctypes.c_float(limit),
            int(waves), int(g1_sp), int(g2_npw), int(g2_perm), int(skip_plan),
            stream,
        )
        return output

    # Prefill & huge batches (TL > _dec_tl_cap, e.g. prefill 2K..16K+):
    bm = 64
    max_tiles = (TL + bm - 1) // bm + E
    _use_v8_pf_plan = hasattr(lib, "run_etp8_fused_sort_plan_prefill_v8") and E <= 512

    capturing = torch.cuda.is_current_stream_capturing()
    if capturing or T <= 128:
        cnt_buf = _hbuf(("pf_cnt", E), (E,), torch.int32, dev)
        cur_buf = _hbuf(("pf_cur", E), (E,), torch.int32, dev) if _use_v8_pf_plan else None
        order = _hbuf(("pf_ord", TL), (TL,), torch.int32, dev) if _use_v8_pf_plan else None
        tile_exp = _hbuf(("pf_te", max_tiles), (max_tiles,), torch.int32, dev)
        tile_off = _hbuf(("pf_to", max_tiles), (max_tiles,), torch.int32, dev)
        tile_cnt = _hbuf(("pf_tc", max_tiles), (max_tiles,), torch.int32, dev)
        inter = _hbuf(("pf_inter", TL, I), (TL, I), torch.bfloat16, dev)
        cache3 = _hbuf(("pf_c3", TL, H), (TL, H), torch.bfloat16, dev)
    else:
        cnt_buf = _pf_scratch("cnt", E, torch.int32, dev)
        cur_buf = _pf_scratch("cur", E, torch.int32, dev) if _use_v8_pf_plan else None
        order = _pf_scratch("ord", TL, torch.int32, dev) if _use_v8_pf_plan else None
        tile_exp = _pf_scratch("te", max_tiles, torch.int32, dev)
        tile_off = _pf_scratch("to", max_tiles, torch.int32, dev)
        tile_cnt = _pf_scratch("tc", max_tiles, torch.int32, dev)
        inter = _pf_scratch("inter", TL * I, torch.bfloat16, dev)
        cache3 = _pf_scratch("c3", TL * H, torch.bfloat16, dev)

    if not _use_v8_pf_plan:
        key = torch.where(flat_ids >= 0, flat_ids, torch.full_like(flat_ids, E))
        order = torch.argsort(key, stable=True).to(torch.int32).contiguous()

    asm_pair = _get_asm_pair(K, dev)
    if asm_pair is not None:
        k_g1, k_g2 = asm_pair
        lut_t = _get_lut_tensor(dev)
        if _use_v8_pf_plan:
            lib.run_etp8_fused_sort_plan_prefill_v8(
                ctypes.c_void_p(flat_ids.data_ptr()),
                ctypes.c_void_p(cnt_buf.data_ptr()),
                ctypes.c_void_p(cur_buf.data_ptr()),
                ctypes.c_void_p(order.data_ptr()),
                ctypes.c_void_p(tile_exp.data_ptr()),
                ctypes.c_void_p(tile_off.data_ptr()),
                ctypes.c_void_p(tile_cnt.data_ptr()),
                int(T), int(E), int(K), int(bm), stream,
            )
        else:
            lib.run_etp8_prefill_plan_v4(
                ctypes.c_void_p(flat_ids.data_ptr()),
                ctypes.c_void_p(cnt_buf.data_ptr()),
                ctypes.c_void_p(tile_exp.data_ptr()),
                ctypes.c_void_p(tile_off.data_ptr()),
                ctypes.c_void_p(tile_cnt.data_ptr()),
                int(T), int(E), int(K), int(bm), stream,
            )
        p_g1 = struct.pack(
            "<QQQQQQQQQf",
            x_c.data_ptr(), w13_u.data_ptr(), s13_u.data_ptr(),
            tile_exp.data_ptr(), tile_off.data_ptr(), tile_cnt.data_ptr(),
            order.data_ptr(), inter.data_ptr(), lut_t.data_ptr(), float(limit),
        )
        k_g1.launch((3, max_tiles, 1), (192, 1, 1), p_g1, stream_int)

        p_g2 = struct.pack(
            "<QQQQQQQQQQ",
            inter.data_ptr(), w2_u.data_ptr(), s2_u.data_ptr(),
            tile_exp.data_ptr(), tile_off.data_ptr(), tile_cnt.data_ptr(),
            order.data_ptr(), tw.data_ptr(), cache3.data_ptr(), lut_t.data_ptr(),
        )
        k_g2.launch((10, max_tiles, 1), (512, 1, 1), p_g2, stream_int)

        # Wave 4: Fuse shared_experts.output addition directly inside moe_sum_k (-10..11ms on 16K prefill!)
        _sh_out = None
        if (
            shared_experts is not None
            and os.environ.get("VLLM_DSV41_FUSE_MOE_SHARED_ADD", "1") == "1"
            and getattr(shared_experts, "_wave4_can_fuse", False)
            and hasattr(shared_experts, "_output")
        ):
            if getattr(shared_experts, "_wave4_overlapping", False):
                shared_experts.wait()
                shared_experts._wave4_waited = True
            _cand = shared_experts._output[shared_experts._output_idx]
            if (
                _cand is not None
                and _cand.shape == output.shape
                and _cand.dtype == output.dtype
                and _cand.is_contiguous()
            ):
                _sh_out = _cand
        if _sh_out is not None:
            lib.run_moe_sum_k_add_v6(
                ctypes.c_void_p(cache3.data_ptr()),
                ctypes.c_void_p(_sh_out.data_ptr()),
                ctypes.c_void_p(output.data_ptr()),
                int(T), int(K), stream,
            )
            shared_experts._wave4_added_into = output.data_ptr()
        else:
            lib.run_moe_sum_k_v4(
                ctypes.c_void_p(cache3.data_ptr()),
                ctypes.c_void_p(output.data_ptr()),
                int(T), int(K), stream,
            )
        return output

    lib.run_etp8_prefill_v4(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(w13_u.data_ptr()),
        ctypes.c_void_p(s13_u.data_ptr()),
        ctypes.c_void_p(w2_u.data_ptr()),
        ctypes.c_void_p(s2_u.data_ptr()),
        ctypes.c_void_p(flat_ids.data_ptr()),
        ctypes.c_void_p(order.data_ptr()),
        ctypes.c_void_p(tw.data_ptr()),
        ctypes.c_void_p(cnt_buf.data_ptr()),
        ctypes.c_void_p(tile_exp.data_ptr()),
        ctypes.c_void_p(tile_off.data_ptr()),
        ctypes.c_void_p(tile_cnt.data_ptr()),
        ctypes.c_void_p(inter.data_ptr()),
        ctypes.c_void_p(cache3.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        int(T), int(E), int(K), ctypes.c_float(limit), int(bm), 1, 1, stream,
    )
    return output


def install_fused_moe(method_cls) -> None:
    """Monkeypatch Mxfp4MoEMethod for unpadded ETP8 + Wave 2 HIP V4 + Level 3 ASM MXFP4 MoE."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend

    orig_roundup = method_cls.maybe_roundup_sizes
    orig_pwal = method_cls.process_weights_after_loading
    orig_apply = method_cls.apply
    orig_qc = method_cls.get_fused_moe_quant_config

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config,
    ) -> tuple[int, int]:
        if _enabled():
            h = ((hidden_size + 31) // 32) * 32
            i = ((intermediate_size_per_partition + 31) // 32) * 32
            return h, i
        return orig_roundup(
            self, hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )

    def get_fused_moe_quant_config(self, layer):
        if not _enabled() or not getattr(layer, "_dsv41_fused_moe", False):
            return orig_qc(self, layer)
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            mxfp4_w4a16_moe_quant_config,
        )
        return mxfp4_w4a16_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w1_bias=getattr(layer, "w13_bias", None),
            w2_bias=getattr(layer, "w2_bias", None),
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )

    def process_weights_after_loading(self, layer):
        if not _enabled():
            return orig_pwal(self, layer)
        if self.mxfp4_backend == Mxfp4MoeBackend.NONE:
            return orig_pwal(self, layer)
        layer._dsv41_fused_moe = True
        layer._dsv41_hip_prepacked = False

        lib = _get_hip_lib()
        w13 = layer.w13_weight.data
        s13 = layer.w13_weight_scale.data
        w2 = layer.w2_weight.data
        s2 = layer.w2_weight_scale.data
        E = w13.shape[0]
        I = w2.shape[2] * 2
        H = w2.shape[1]
        if (
            lib is not None
            and layer.expert_map is None
            and not layer.apply_router_weight_on_input
            and H == 5120
            and I == 288
            and E <= 512
        ):
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            w13_u = torch.empty_like(w13)
            s13_u = torch.empty_like(s13)
            lib.prepack_unified(
                ctypes.c_void_p(w13.contiguous().data_ptr()),
                ctypes.c_void_p(s13.contiguous().data_ptr()),
                ctypes.c_void_p(w13_u.data_ptr()),
                ctypes.c_void_p(s13_u.data_ptr()),
                int(E), int(2 * I), int(H), stream,
            )
            replace_parameter(layer, "w13_weight", w13_u)
            replace_parameter(layer, "w13_weight_scale", s13_u)
            del w13, s13

            w2_u = torch.empty_like(w2)
            s2_u = torch.empty_like(s2)
            lib.prepack_unified(
                ctypes.c_void_p(w2.contiguous().data_ptr()),
                ctypes.c_void_p(s2.contiguous().data_ptr()),
                ctypes.c_void_p(w2_u.data_ptr()),
                ctypes.c_void_p(s2_u.data_ptr()),
                int(E), int(H), int(I), stream,
            )
            replace_parameter(layer, "w2_weight", w2_u)
            replace_parameter(layer, "w2_weight_scale", s2_u)
            del w2, s2
            torch.cuda.synchronize()
            # Preload Level 3 ASM HSACOs + LUT tensor BEFORE any HIP Graph capture!
            _get_asm_pair(6, w2_u.device)
            _get_asm_pair(3, w2_u.device)
            _get_dec_asm_kernels(6, w2_u.device)
            _get_dec_asm_kernels(3, w2_u.device)
            _get_r5_aux_lib()
            from hip_bf16_ops import preload_bf16_asm_kernels
            preload_bf16_asm_kernels(w2_u.device)
            layer._dsv41_hip_prepacked = True
            logger.info_once(
                "Prepacked ETP8 MXFP4 weights for Wave 2 HIP V4 + Level 3 ASM (E=%d, H=%d, I=%d)",
                E, H, I,
            )

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts,
              shared_experts_input):
        if not _enabled() or not getattr(layer, "_dsv41_fused_moe", False):
            return orig_apply(self, layer, x, topk_weights, topk_ids,
                              shared_experts, shared_experts_input)
        limit = getattr(layer, "swiglu_limit", None)
        limit_f = 10.0 if limit is None else float(limit)
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if getattr(layer, "_dsv41_hip_prepacked", False) and topk_ids.shape[1] in (3, 6):
            return _hip_moe_forward(
                out, x,
                layer.w13_weight, layer.w13_weight_scale,
                layer.w2_weight, layer.w2_weight_scale,
                topk_weights, topk_ids, limit_f,
                shared_experts=shared_experts,
            )
        import sys
        if "/experiment/ep8mhcfull16" not in sys.path:
            sys.path.insert(0, "/experiment/ep8mhcfull16")
        from dsv41_moe_fused import fused_moe_mxfp4 as triton_fused_moe
        return triton_fused_moe(
            out, x,
            layer.w13_weight, layer.w13_weight_scale,
            layer.w2_weight, layer.w2_weight_scale,
            topk_weights, topk_ids,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            alpha=1.0, beta=0.0, limit=limit_f,
        )

    method_cls.maybe_roundup_sizes = maybe_roundup_sizes
    method_cls.process_weights_after_loading = process_weights_after_loading
    method_cls.apply = apply
    method_cls.get_fused_moe_quant_config = get_fused_moe_quant_config
