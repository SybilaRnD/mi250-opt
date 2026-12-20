"""Wave 5 Direct-xGMI P2P Collective Library (8x MI250 GCDs Twisted 3D Cube):
  1. run_xgmi_ar_mhc_fused_v5:
     - Mode 0 (Attn seam): 1-kernel xGMI BF16 AllReduce + mHC post+collapse+RMSNorm (16.41us vs 25.3us live!)
     - Mode 1 (MoE seam): 1-kernel f32->bf16+zero + add_shared + xGMI AR + mHC (17.96us vs 27+us!)
  2. run_xgmi_all_gather_v5:
     - 3-hop 128-bit xGMI P2P AllGather (dim=0 or dim=1), BIT-EXACT:
       * Engram rows_dim1: 8.67us vs 19.03us RCCL (2.20x!)
       * Engram wkv_dim1: 17.23us vs 26.40us RCCL (1.53x!)
       * Prefill mHC owner [2048, 28] FP32: ~25us vs 140us RCCL (5.6x!)
  3. Preserves Wave 4 xgmi_ar_u4 (16.80us) and Zero-Copy Paired 16h Prefill Attention!
"""

import ctypes
import os
import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)

_P2_MAP = (6, 5, 4, 7, 2, 1, 0, 3)
_NSLOTS = 8
_MAX_CTAS = 32
_MAX_ELEMS = 655360  # Wave 5.3: covers up to C16 DSpark7 (T=128 -> 655,360 bf16) via xgmi_ar_u4_loop_v5!
_AG_STRIDE_U4 = 65536
_AG_MAX_BYTES = 262144  # Wave 12: full 256 KiB/rank (matches 65536 uint4 IPC slots!) for sharded top-K & Layer 20 cands!
_PAIR_MAX_HALF = 8192
_FL_REGION_BYTES = _NSLOTS * 3 * _MAX_CTAS * 4
_SEQ_REGION_BYTES = _MAX_CTAS * 4


class XgmiCustomAllreduce:
    def __init__(self, cpu_group: dist.ProcessGroup, device: torch.device):
        self.disabled = True
        self.pair_ready = False
        self.cpu_group = cpu_group
        self.device = device
        self.rank = dist.get_rank(group=cpu_group)
        self.world_size = dist.get_world_size(group=cpu_group)
        if self.world_size != 8:
            return
        so_path = os.environ.get(
            "VLLM_DSV41_XGMI_AR_SO", "/experiment/opt_v5/libxgmi_ar_v5.so"
        )
        if not os.path.exists(so_path):
            logger.warning("XgmiCustomAllreduce V5: %s not found, disabled", so_path)
            return

        lib = ctypes.CDLL(so_path)
        lib.alloc_uncached.restype = ctypes.c_void_p
        lib.alloc_uncached.argtypes = [ctypes.c_size_t]
        lib.alloc_finegrained.restype = ctypes.c_void_p
        lib.alloc_finegrained.argtypes = [ctypes.c_size_t]
        self._lib = lib

        p0 = self.rank ^ 1
        p1 = self.rank ^ 2
        p2 = _P2_MAP[self.rank]
        self._peer0 = p0
        self._local_side = self.rank & 1
        torch.cuda.set_device(device)
        for p in (p0, p1, p2):
            if lib.enable_peer(int(p)) != 0:
                return

        # Dedicated AR buffers + 8 isolated flag/seq slices:
        # 0=ar_u4, 1=ar_mhc_fused, 2=all_gather, 3=ar_u4_loop, 4=ar_tiny, 5=markov_persist,
        # 6=duallink16 (Wave 8), 7=rabenseifner16 (Wave 8)
        self._loc_b0 = lib.alloc_finegrained(_NSLOTS * _MAX_ELEMS * 2)
        self._loc_b1 = lib.alloc_finegrained(_NSLOTS * _MAX_ELEMS * 4)
        self._loc_b2 = lib.alloc_finegrained(_NSLOTS * _MAX_ELEMS * 4)
        self._loc_fl = lib.alloc_uncached(8 * _FL_REGION_BYTES)
        self._cta_seq = lib.alloc_uncached(8 * _SEQ_REGION_BYTES)

        # Dedicated 1 MiB/slot AllGather IPC buffers (8 slots x 65536 uint4 = 8 MiB each; holds up to 256 KiB/rank!)
        ag_bytes = _NSLOTS * _AG_STRIDE_U4 * 16
        self._ag_b0 = lib.alloc_finegrained(ag_bytes)
        self._ag_b1 = lib.alloc_finegrained(ag_bytes)
        self._ag_b2 = lib.alloc_finegrained(ag_bytes)

        # Wave 5.4: Dedicated 4 KiB IPC buffers for 1-launch persistent VGPR-cached xGMI greedy Markov!
        self._loc_mk0 = lib.alloc_finegrained(4096)
        self._loc_mk1 = lib.alloc_finegrained(4096)
        self._loc_mk2 = lib.alloc_finegrained(4096)

        if not all((self._loc_b0, self._loc_b1, self._loc_b2, self._loc_fl, self._cta_seq,
                    self._ag_b0, self._ag_b1, self._ag_b2,
                    self._loc_mk0, self._loc_mk1, self._loc_mk2)):
            return

        def _exchange(ptr: int) -> list[bytes]:
            h = (ctypes.c_ubyte * 64)()
            if lib.get_ipc_handle(ctypes.c_void_p(ptr), h) != 0:
                raise RuntimeError("hipIpcGetMemHandle failed")
            gathered: list[bytes | None] = [None] * self.world_size
            dist.all_gather_object(gathered, bytes(h), group=cpu_group)
            return gathered  # type: ignore[return-value]

        def _open(hb: bytes) -> int:
            out = ctypes.c_void_p()
            if lib.open_ipc_handle(ctypes.byref(out), ctypes.create_string_buffer(hb, 64)) != 0:
                raise RuntimeError("hipIpcOpenMemHandle failed")
            return int(out.value)

        try:
            h_b0 = _exchange(self._loc_b0)
            h_b1 = _exchange(self._loc_b1)
            h_b2 = _exchange(self._loc_b2)
            h_fl = _exchange(self._loc_fl)
            self._p0_b0 = _open(h_b0[p0])
            self._p1_b1 = _open(h_b1[p1])
            self._p2_b2 = _open(h_b2[p2])
            self._p0_fl = _open(h_fl[p0])
            self._p1_fl = _open(h_fl[p1])
            self._p2_fl = _open(h_fl[p2])

            h_ag0 = _exchange(self._ag_b0)
            h_ag1 = _exchange(self._ag_b1)
            h_ag2 = _exchange(self._ag_b2)
            self._p0_ag0 = _open(h_ag0[p0])
            self._p1_ag1 = _open(h_ag1[p1])
            self._p2_ag2 = _open(h_ag2[p2])

            h_mk0 = _exchange(self._loc_mk0)
            h_mk1 = _exchange(self._loc_mk1)
            h_mk2 = _exchange(self._loc_mk2)
            self._p0_mk0 = _open(h_mk0[p0])
            self._p1_mk1 = _open(h_mk1[p1])
            self._p2_mk2 = _open(h_mk2[p2])

            if os.environ.get("VLLM_DSV41_XGMI_PAIR_PREFILL", "1") == "1":
                p16_so = os.environ.get(
                    "VLLM_DSV41_HIP_PREFILL_16H_SO",
                    "/experiment/opt_v5/libhip_sparse_attn_prefill_16h_v4.so",
                )
                if os.path.exists(p16_so):
                    self._p16_lib = ctypes.CDLL(p16_so)
                    p16_paged_so = os.environ.get(
                        "VLLM_DSV41_HIP_PREFILL_PAGED_SO",
                        "/experiment/opt_v5/libhip_sparse_attn_prefill_paged_v11.so",
                    )
                    self._p16_paged_lib = (
                        ctypes.CDLL(p16_paged_so) if os.path.exists(p16_paged_so) else None
                    )
                    p_bytes = _PAIR_MAX_HALF * 8 * 512 * 2
                    self._qbuf = lib.alloc_finegrained(p_bytes)
                    self._obuf = lib.alloc_finegrained(p_bytes)
                    self._pfl = lib.alloc_uncached(64 * 4)
                    self._pseq = lib.alloc_uncached(64 * 4)
                    if self._qbuf and self._obuf and self._pfl and self._pseq:
                        h_qb = _exchange(self._qbuf)
                        h_ob = _exchange(self._obuf)
                        h_pf = _exchange(self._pfl)
                        self._peer_qbuf = _open(h_qb[p0])
                        self._peer_obuf = _open(h_ob[p0])
                        self._peer_pfl = _open(h_pf[p0])
                        self._c_qbuf = ctypes.c_void_p(self._qbuf)
                        self._c_obuf = ctypes.c_void_p(self._obuf)
                        self._c_peer_qbuf = ctypes.c_void_p(self._peer_qbuf)
                        self._c_peer_obuf = ctypes.c_void_p(self._peer_obuf)
                        self._c_pfl = ctypes.c_void_p(self._pfl)
                        self._c_peer_pfl = ctypes.c_void_p(self._peer_pfl)
                        self._c_pseq = ctypes.c_void_p(self._pseq)
                        self._sink_cache: dict = {}
                        self._cs_cache: dict = {}
                        self.pair_ready = True
            dist.barrier(group=cpu_group)
        except Exception as exc:
            logger.warning("XgmiCustomAllreduce V5 init failed: %s", exc)
            return

        # Pre-wrapped ctypes pointers (slice 0: ar_u4, slice 1: fused AR+mHC, slice 2: all_gather)
        self._c_loc_b0 = ctypes.c_void_p(self._loc_b0)
        self._c_loc_b1 = ctypes.c_void_p(self._loc_b1)
        self._c_loc_b2 = ctypes.c_void_p(self._loc_b2)
        self._c_p0_b0 = ctypes.c_void_p(self._p0_b0)
        self._c_p1_b1 = ctypes.c_void_p(self._p1_b1)
        self._c_p2_b2 = ctypes.c_void_p(self._p2_b2)
        self._c_loc_fl = ctypes.c_void_p(self._loc_fl)
        self._c_p0_fl = ctypes.c_void_p(self._p0_fl)
        self._c_p1_fl = ctypes.c_void_p(self._p1_fl)
        self._c_p2_fl = ctypes.c_void_p(self._p2_fl)
        self._c_seq = ctypes.c_void_p(self._cta_seq)

        self._c_loc_fl1 = ctypes.c_void_p(self._loc_fl + _FL_REGION_BYTES)
        self._c_p0_fl1 = ctypes.c_void_p(self._p0_fl + _FL_REGION_BYTES)
        self._c_p1_fl1 = ctypes.c_void_p(self._p1_fl + _FL_REGION_BYTES)
        self._c_p2_fl1 = ctypes.c_void_p(self._p2_fl + _FL_REGION_BYTES)
        self._c_seq1 = ctypes.c_void_p(self._cta_seq + _SEQ_REGION_BYTES)

        self._c_ag_b0 = ctypes.c_void_p(self._ag_b0)
        self._c_ag_b1 = ctypes.c_void_p(self._ag_b1)
        self._c_ag_b2 = ctypes.c_void_p(self._ag_b2)
        self._c_p0_ag0 = ctypes.c_void_p(self._p0_ag0)
        self._c_p1_ag1 = ctypes.c_void_p(self._p1_ag1)
        self._c_p2_ag2 = ctypes.c_void_p(self._p2_ag2)
        self._c_loc_fl2 = ctypes.c_void_p(self._loc_fl + 2 * _FL_REGION_BYTES)
        self._c_p0_fl2 = ctypes.c_void_p(self._p0_fl + 2 * _FL_REGION_BYTES)
        self._c_p1_fl2 = ctypes.c_void_p(self._p1_fl + 2 * _FL_REGION_BYTES)
        self._c_p2_fl2 = ctypes.c_void_p(self._p2_fl + 2 * _FL_REGION_BYTES)
        self._c_seq2 = ctypes.c_void_p(self._cta_seq + 2 * _SEQ_REGION_BYTES)

        # Slice 3: run_xgmi_ar_u4_loop_v5 (nc=32 for 65536 < n <= 524288 -> C4/C8/C16, zero slot skew!)
        self._c_loc_fl3 = ctypes.c_void_p(self._loc_fl + 3 * _FL_REGION_BYTES)
        self._c_p0_fl3 = ctypes.c_void_p(self._p0_fl + 3 * _FL_REGION_BYTES)
        self._c_p1_fl3 = ctypes.c_void_p(self._p1_fl + 3 * _FL_REGION_BYTES)
        self._c_p2_fl3 = ctypes.c_void_p(self._p2_fl + 3 * _FL_REGION_BYTES)
        self._c_seq3 = ctypes.c_void_p(self._cta_seq + 3 * _SEQ_REGION_BYTES)

        # Slice 4: run_xgmi_ar_u4 tiny (nc=4 for n <= 4096 markov, zero slot skew!)
        self._c_loc_fl4 = ctypes.c_void_p(self._loc_fl + 4 * _FL_REGION_BYTES)
        self._c_p0_fl4 = ctypes.c_void_p(self._p0_fl + 4 * _FL_REGION_BYTES)
        self._c_p1_fl4 = ctypes.c_void_p(self._p1_fl + 4 * _FL_REGION_BYTES)
        self._c_p2_fl4 = ctypes.c_void_p(self._p2_fl + 4 * _FL_REGION_BYTES)
        self._c_seq4 = ctypes.c_void_p(self._cta_seq + 4 * _SEQ_REGION_BYTES)

        # Slice 5: Wave 5.4 1-launch persistent VGPR-cached greedy Markov!
        self._c_loc_fl5 = ctypes.c_void_p(self._loc_fl + 5 * _FL_REGION_BYTES)
        self._c_p0_fl5 = ctypes.c_void_p(self._p0_fl + 5 * _FL_REGION_BYTES)
        self._c_p1_fl5 = ctypes.c_void_p(self._p1_fl + 5 * _FL_REGION_BYTES)
        self._c_p2_fl5 = ctypes.c_void_p(self._p2_fl + 5 * _FL_REGION_BYTES)
        self._c_loc_mk0 = ctypes.c_void_p(self._loc_mk0)
        self._c_loc_mk1 = ctypes.c_void_p(self._loc_mk1)
        self._c_loc_mk2 = ctypes.c_void_p(self._loc_mk2)
        self._c_p0_mk0 = ctypes.c_void_p(self._p0_mk0)
        self._c_p1_mk1 = ctypes.c_void_p(self._p1_mk1)
        self._c_p2_mk2 = ctypes.c_void_p(self._p2_mk2)
        self._mk_blk = torch.empty(101 * 16 * 2, dtype=torch.int32, device=device)
        self._mk_ep = torch.zeros(101, dtype=torch.int32, device=device)
        self._mk_sync = torch.zeros(4, dtype=torch.int32, device=device)
        self._c_mk_blk = ctypes.c_void_p(self._mk_blk.data_ptr())
        self._c_mk_ep = ctypes.c_void_p(self._mk_ep.data_ptr())
        self._c_mk_sync = ctypes.c_void_p(self._mk_sync.data_ptr())
        self._use_markov_persist = (
            os.environ.get("VLLM_DSV41_MARKOV_PERSIST", "1") == "1"
            and hasattr(lib, "run_markov_greedy_persistent_256_v5")
        )
        self._markov_persist_max_reqs = int(
            os.environ.get("VLLM_DSV41_MARKOV_PERSIST_MAX_REQS", "4")
        )

        # Slice 6: Wave 8 Dual-Link 16-CTA AR (13 <= T <= 72, 20-23% faster!)
        self._c_loc_fl6 = ctypes.c_void_p(self._loc_fl + 6 * _FL_REGION_BYTES)
        self._c_p0_fl6 = ctypes.c_void_p(self._p0_fl + 6 * _FL_REGION_BYTES)
        self._c_p1_fl6 = ctypes.c_void_p(self._p1_fl + 6 * _FL_REGION_BYTES)
        self._c_p2_fl6 = ctypes.c_void_p(self._p2_fl + 6 * _FL_REGION_BYTES)
        self._c_seq6 = ctypes.c_void_p(self._cta_seq + 6 * _SEQ_REGION_BYTES)

        # Slice 7: Wave 8 Dual-Link Twisted-Hypercube Rabenseifner 16-CTA AR (73 <= T <= 128, 33-47% faster!)
        self._c_loc_fl7 = ctypes.c_void_p(self._loc_fl + 7 * _FL_REGION_BYTES)
        self._c_p0_fl7 = ctypes.c_void_p(self._p0_fl + 7 * _FL_REGION_BYTES)
        self._c_p1_fl7 = ctypes.c_void_p(self._p1_fl + 7 * _FL_REGION_BYTES)
        self._c_p2_fl7 = ctypes.c_void_p(self._p2_fl + 7 * _FL_REGION_BYTES)
        self._c_seq7 = ctypes.c_void_p(self._cta_seq + 7 * _SEQ_REGION_BYTES)

        self._use_u4 = os.environ.get("VLLM_DSV41_XGMI_AR_U4", "1") == "1"
        self._use_fused_mhc = os.environ.get("VLLM_DSV41_FUSED_AR_MHC", "1") == "1"
        self._use_ag = os.environ.get("VLLM_DSV41_XGMI_AG", "1") == "1"
        self._use_duallink = (
            os.environ.get("VLLM_DSV41_DUALLINK_AR", "1") == "1"
            and hasattr(lib, "run_xgmi_ar_duallink_v8")
            and hasattr(lib, "run_xgmi_ar_rabenseifner_v8")
        )
        self._use_duallink_mhc = (
            self._use_duallink
            and hasattr(lib, "run_xgmi_ar_mhc_fused_duallink_v8")
        )
        self.disabled = False
        if self.rank == 0:
            logger.info(
                "Wave 8 XgmiCustomAllreduce ENABLED on 8 MI250 GCDs "
                "(u4=%s, fused_ar_mhc=%s, duallink=%s, duallink_mhc=%s, xgmi_ag=%s, markov_persist=%s(<=%d), pair_16h=%s)",
                self._use_u4, self._use_fused_mhc, self._use_duallink, self._use_duallink_mhc, self._use_ag,
                self._use_markov_persist, self._markov_persist_max_reqs, self.pair_ready,
            )

    def should_use(self, input_: torch.Tensor) -> bool:
        if self.disabled:
            return False
        n = input_.numel()
        return (
            input_.dtype == torch.bfloat16
            and input_.is_contiguous()
            and 0 < n <= _MAX_ELEMS
            and (n & 3) == 0
        )

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        n = input_.numel()
        out = torch.empty_like(input_)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if self._use_u4 and (n & 7) == 0 and n <= _MAX_ELEMS:
            # Wave 5.3: 3 isolated CTA-count slices -> ZERO slot skew, ZERO truncation up to C16 (524,288 BF16)!
            if n <= 4096:
                self._lib.run_xgmi_ar_u4(
                    ctypes.c_void_p(input_.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
                    self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
                    self._c_loc_fl4, self._c_p0_fl4, self._c_p1_fl4, self._c_p2_fl4,
                    self._c_seq4,
                    int(n), int(_MAX_ELEMS), 4, stream,
                )
            elif n <= 65536:
                self._lib.run_xgmi_ar_u4(
                    ctypes.c_void_p(input_.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
                    self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
                    self._c_loc_fl, self._c_p0_fl, self._c_p1_fl, self._c_p2_fl,
                    self._c_seq,
                    int(n), int(_MAX_ELEMS), 8, stream,
                )
            elif self._use_duallink and n <= 368640:
                self._lib.run_xgmi_ar_duallink_v8(
                    ctypes.c_void_p(input_.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
                    self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
                    self._c_loc_fl6, self._c_p0_fl6, self._c_p1_fl6, self._c_p2_fl6,
                    self._c_seq6,
                    int(n), int(_MAX_ELEMS), 16, stream,
                )
            elif self._use_duallink:
                self._lib.run_xgmi_ar_rabenseifner_v8(
                    ctypes.c_void_p(input_.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
                    self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
                    self._c_loc_fl7, self._c_p0_fl7, self._c_p1_fl7, self._c_p2_fl7,
                    self._c_seq7,
                    int(n), int(_MAX_ELEMS), int(self.rank), 16, stream,
                )
            else:
                self._lib.run_xgmi_ar_u4_loop_v5(
                    ctypes.c_void_p(input_.data_ptr()),
                    ctypes.c_void_p(out.data_ptr()),
                    self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
                    self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
                    self._c_loc_fl3, self._c_p0_fl3, self._c_p1_fl3, self._c_p2_fl3,
                    self._c_seq3,
                    int(n), int(_MAX_ELEMS), 32, stream,
                )
            return out
        num_ctas = 8 if n <= 16384 else 16
        self._lib.run_xgmi_ar(
            ctypes.c_void_p(input_.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
            self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
            self._c_loc_fl, self._c_p0_fl, self._c_p1_fl, self._c_p2_fl,
            self._c_seq,
            int(n), int(_MAX_ELEMS), int(num_ctas), stream,
        )
        return out

    def can_fuse_mhc(self, T: int, H: int) -> bool:
        return not self.disabled and self._use_fused_mhc and 0 < T <= 16 and H == 5120

    def all_reduce_mhc_fused(
        self,
        in_bf16: torch.Tensor | None,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        in_f32_zero: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, _, H = residual.shape
        res_out = torch.empty_like(residual)
        out = torch.empty((T, H), dtype=torch.bfloat16, device=residual.device)
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        f32_mode = 1 if in_f32_zero is not None else 0
        bf_ptr = ctypes.c_void_p(in_bf16.contiguous().data_ptr()) if in_bf16 is not None else ctypes.c_void_p(0)
        f32_ptr = ctypes.c_void_p(in_f32_zero.data_ptr()) if in_f32_zero is not None else ctypes.c_void_p(0)
        # Wave 9: Dual-Link fused AR+mHC beats v5 on Attn seam (mode=0: 47.2 vs 50.8us = -0.15ms/rd!)
        # and at T>=16; on MoE seam (mode=1) for T<16, v5 avoids inter-rank skew (29.5 vs 36.0us!).
        _fused_fn = (
            self._lib.run_xgmi_ar_mhc_fused_duallink_v8
            if (self._use_duallink_mhc and ((f32_mode == 0 and T >= 2) or T >= 16))
            else self._lib.run_xgmi_ar_mhc_fused_v5
        )
        _fused_fn(
            bf_ptr, f32_ptr, int(f32_mode),
            self._c_loc_b0, self._c_loc_b1, self._c_loc_b2,
            self._c_p0_b0, self._c_p1_b1, self._c_p2_b2,
            self._c_loc_fl1, self._c_p0_fl1, self._c_p1_fl1, self._c_p2_fl1,
            self._c_seq1, int(_MAX_ELEMS),
            ctypes.c_void_p(residual.contiguous().data_ptr()),
            ctypes.c_void_p(post_mix.contiguous().data_ptr()),
            ctypes.c_void_p(comb_mix.contiguous().data_ptr()),
            ctypes.c_void_p(pre_mix.contiguous().data_ptr()),
            ctypes.c_void_p(norm_weight.contiguous().data_ptr()),
            ctypes.c_void_p(res_out.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(T), int(H), ctypes.c_float(float(norm_eps)), st,
        )
        return res_out, out

    def can_markov_persistent(self, num_reqs: int, rank_dim: int, n_local: int) -> bool:
        return (
            not self.disabled
            and self._use_markov_persist
            and 1 <= num_reqs <= self._markov_persist_max_reqs
            and rank_dim == 256
            and 0 < n_local <= 16160
        )

    def markov_greedy_persistent(
        self,
        w1: torch.Tensor,
        w2_shard: torch.Tensor,
        local_base_3d: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        tokens: torch.Tensor,
        n_spec: int,
        n_local: int,
        vocab_start: int,
    ) -> None:
        num_reqs = int(local_base_3d.shape[0])
        ids_is_i32 = 1 if input_ids.dtype == torch.int32 else 0
        anc_is_i32 = 1 if anchor_idx.dtype == torch.int32 else 0
        tok_is_i32 = 1 if tokens.dtype == torch.int32 else 0
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._lib.run_markov_greedy_persistent_256_v5(
            ctypes.c_void_p(w1.data_ptr()),
            ctypes.c_void_p(w2_shard.data_ptr()),
            ctypes.c_void_p(local_base_3d.data_ptr()),
            ctypes.c_int64(int(local_base_3d.stride(0))),
            ctypes.c_int64(int(local_base_3d.stride(1))),
            ctypes.c_void_p(input_ids.data_ptr()),
            ctypes.c_void_p(anchor_idx.data_ptr()),
            ctypes.c_void_p(tokens.data_ptr()),
            ctypes.c_int64(int(tokens.stride(0))),
            self._c_mk_blk, self._c_mk_ep, self._c_mk_sync,
            self._c_loc_mk0, self._c_loc_mk1, self._c_loc_mk2,
            self._c_p0_mk0, self._c_p1_mk1, self._c_p2_mk2,
            self._c_loc_fl5, self._c_p0_fl5, self._c_p1_fl5, self._c_p2_fl5,
            num_reqs, int(n_spec), int(n_local), int(vocab_start),
            ids_is_i32, anc_is_i32, tok_is_i32, st,
        )

    def should_use_all_gather(self, input_: torch.Tensor, dim: int) -> bool:
        if self.disabled or not self._use_ag or not input_.is_contiguous():
            return False
        if input_.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False
        if dim < 0:
            dim += input_.ndim
        if dim not in (0, 1) or input_.ndim < 2:
            return False
        nbytes = input_.numel() * input_.element_size()
        if nbytes <= 0 or (nbytes & 15) != 0 or nbytes > _AG_MAX_BYTES:
            return False
        if (nbytes // 16) * 4 > _AG_STRIDE_U4:
            return False
        # Both dim=0 and dim=1 pass C_bf16 = inner_bytes // 2 -> C_u4 = C_bf16 // 8,
        # so inner_bytes MUST be 16-byte aligned (otherwise e.g. [2048, 25] fp32 truncates!).
        inner_bytes = int(input_.numel() // input_.shape[0]) * input_.element_size()
        if (inner_bytes & 15) != 0:
            return False
        return True

    def all_gather(self, input_: torch.Tensor, dim: int) -> torch.Tensor:
        if dim < 0:
            dim += input_.ndim
        in_shape = list(input_.shape)
        out_shape = list(in_shape)
        out_shape[dim] *= 8
        out = torch.empty(out_shape, dtype=input_.dtype, device=input_.device)
        M = int(in_shape[0])
        inner_bytes = (int(input_.numel()) // M) * input_.element_size()
        C_bf16 = inner_bytes // 2  # C_u4 = C_bf16 / 8 = inner_bytes / 16
        N_u4 = M * (C_bf16 // 8)
        if N_u4 <= 256:
            ncta = 1
        elif N_u4 <= 2048:
            ncta = 8
        else:
            ncta = 32
        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._lib.run_xgmi_all_gather_v5(
            ctypes.c_void_p(input_.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            self._c_ag_b0, self._c_ag_b1, self._c_ag_b2,
            self._c_p0_ag0, self._c_p1_ag1, self._c_p2_ag2,
            self._c_loc_fl2, self._c_p0_fl2, self._c_p1_fl2, self._c_p2_fl2,
            self._c_seq2,
            int(M), int(C_bf16), int(_AG_STRIDE_U4), int(self.rank),
            int(dim), int(ncta), st,
        )
        return out

    def _get_paired_sink(self, sink: torch.Tensor) -> torch.Tensor:
        key = (id(sink), int(sink.data_ptr()))
        cached = self._sink_cache.get(key)
        if cached is not None:
            return cached
        s_loc = sink[:8].float().contiguous()
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, s_loc.cpu(), group=self.cpu_group)
        comb = torch.cat([s_loc, gathered[self._peer0].to(sink.device)]).contiguous()
        self._sink_cache[key] = comb
        return comb

    def pair_prefill_16h(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices_2d: torch.Tensor,
        lens: torch.Tensor,
        attn_sink: torch.Tensor | None,
        positions: torch.Tensor | None,
        cos_sin_cache: torch.Tensor | None,
        output: torch.Tensor,
        scale: float,
    ) -> tuple[bool, bool]:
        if not self.pair_ready:
            return False, False
        sq, h, d = q.shape
        if (
            sq < 2048
            or sq > _PAIR_MAX_HALF * 2
            or (sq & 1) != 0
            or h != 8
            or d != 512
            or q.dtype != torch.bfloat16
            or kv.dtype != torch.bfloat16
            or output.dtype != torch.bfloat16
            or not q.is_contiguous()
            or not output.is_contiguous()
            or kv.stride(-1) != 1
        ):
            return False, False

        half = sq // 2
        ls = self._local_side
        idx2 = indices_2d.reshape(sq, -1)
        if idx2.dtype != torch.int32 or not idx2.is_contiguous():
            idx2 = idx2.to(torch.int32).contiguous()
        lens_c = lens if (lens.dtype == torch.int32 and lens.is_contiguous()) else lens.to(torch.int32).contiguous()

        own_q = q[ls * half : (ls + 1) * half]
        own_o = output[ls * half : (ls + 1) * half]
        own_idx = idx2[ls * half : (ls + 1) * half]
        own_len = lens_c[ls * half : (ls + 1) * half]

        has_sink = 1 if attn_sink is not None else 0
        comb_sink_p = self._get_paired_sink(attn_sink).data_ptr() if has_sink else 0

        fuse_rope = 1 if (positions is not None and cos_sin_cache is not None) else 0
        if fuse_rope:
            pos64 = positions[ls * half : (ls + 1) * half]
            if pos64.dtype != torch.int64 or not pos64.is_contiguous():
                pos64 = pos64.to(torch.int64).contiguous()
            if cos_sin_cache.dtype == torch.float32 and cos_sin_cache.stride(-1) == 1:
                cs32 = cos_sin_cache
            else:
                ck = (id(cos_sin_cache), int(cos_sin_cache.data_ptr()))
                cs32 = self._cs_cache.get(ck)
                if cs32 is None:
                    cs32 = cos_sin_cache.float().contiguous()
                    self._cs_cache[ck] = cs32
            pos_p, cs_p, cs_st = pos64.data_ptr(), cs32.data_ptr(), int(cs32.stride(0))
        else:
            pos_p, cs_p, cs_st = 0, 0, 0

        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._lib.run_xgmi_pair_push_q(
            ctypes.c_void_p(q.data_ptr()),
            self._c_peer_qbuf,
            self._c_pfl, self._c_peer_pfl, self._c_pseq,
            int(half), int(ls), st,
        )
        self._p16_lib.run_sparse_attn_prefill_v4_16h_split(
            ctypes.c_void_p(own_q.data_ptr()),
            self._c_qbuf,
            ctypes.c_void_p(kv.data_ptr()),
            ctypes.c_void_p(own_idx.data_ptr()),
            ctypes.c_void_p(own_len.data_ptr()),
            ctypes.c_void_p(comb_sink_p),
            ctypes.c_void_p(pos_p), ctypes.c_void_p(cs_p), ctypes.c_int64(cs_st),
            ctypes.c_void_p(own_o.data_ptr()),
            self._c_peer_obuf,
            int(half), int(kv.shape[0]), int(output.shape[-1]),
            ctypes.c_int64(kv.stride(0)), ctypes.c_int64(own_idx.stride(0)),
            ctypes.c_float(float(scale)), int(has_sink), 1, int(fuse_rope), st,
        )
        self._lib.run_xgmi_pair_finish_o(
            self._c_obuf,
            ctypes.c_void_p(output.data_ptr()),
            self._c_pfl, self._c_peer_pfl, self._c_pseq,
            int(half), int(ls), st,
        )
        return True, bool(fuse_rope)

    def pair_prefill_16h_paged(
        self,
        q: torch.Tensor,
        swa_cache: torch.Tensor,
        swa_indices_2d: torch.Tensor,
        swa_lens: torch.Tensor,
        comp_cache: torch.Tensor | None,
        comp_indices_2d: torch.Tensor | None,
        comp_lens: torch.Tensor | None,
        attn_sink: torch.Tensor | None,
        positions: torch.Tensor | None,
        cos_sin_cache: torch.Tensor | None,
        output: torch.Tensor,
        scale: float,
    ) -> tuple[bool, bool]:
        """Wave 11: Zero-workspace direct paged-FP8 16-head xGMI pair-swap prefill!"""
        plib = getattr(self, "_p16_paged_lib", None)
        if not self.pair_ready or plib is None:
            return False, False
        sq, h, d = q.shape
        if (
            sq < 2048
            or sq > _PAIR_MAX_HALF * 2
            or (sq & 1) != 0
            or h != 8
            or d != 512
            or q.dtype != torch.bfloat16
            or output.dtype != torch.bfloat16
            or swa_cache.dtype != torch.uint8
            or swa_cache.ndim != 3
            or swa_cache.stride(2) != 1
            or not q.is_contiguous()
            or not output.is_contiguous()
        ):
            return False, False

        has_extra = 1 if (comp_cache is not None and comp_indices_2d is not None and comp_lens is not None) else 0
        if has_extra and (comp_cache.dtype != torch.uint8 or comp_cache.ndim != 3 or comp_cache.stride(2) != 1):
            return False, False

        half = sq // 2
        ls = self._local_side
        s_idx = swa_indices_2d.reshape(sq, -1)
        if s_idx.dtype != torch.int32 or not s_idx.is_contiguous():
            s_idx = s_idx.to(torch.int32).contiguous()
        s_len = swa_lens if (swa_lens.dtype == torch.int32 and swa_lens.is_contiguous()) else swa_lens.to(torch.int32).contiguous()

        own_q = q[ls * half : (ls + 1) * half]
        own_o = output[ls * half : (ls + 1) * half]
        own_sidx = s_idx[ls * half : (ls + 1) * half]
        own_slen = s_len[ls * half : (ls + 1) * half]

        if has_extra:
            c_idx = comp_indices_2d.reshape(sq, -1)
            if c_idx.dtype != torch.int32 or not c_idx.is_contiguous():
                c_idx = c_idx.to(torch.int32).contiguous()
            c_len = comp_lens if (comp_lens.dtype == torch.int32 and comp_lens.is_contiguous()) else comp_lens.to(torch.int32).contiguous()
            own_cidx = c_idx[ls * half : (ls + 1) * half]
            own_clen = c_len[ls * half : (ls + 1) * half]
            cc_p = comp_cache.data_ptr()
            ci_p = own_cidx.data_ptr()
            cl_p = own_clen.data_ptr()
            cc_st0 = int(comp_cache.stride(0))
            ci_st0 = int(own_cidx.stride(0))
            c_rows = int(comp_cache.shape[0] * comp_cache.shape[1])
            c_bs = int(comp_cache.shape[1])
        else:
            cc_p = ci_p = cl_p = cc_st0 = ci_st0 = c_rows = 0
            c_bs = 1

        has_sink = 1 if attn_sink is not None else 0
        comb_sink_p = self._get_paired_sink(attn_sink).data_ptr() if has_sink else 0

        fuse_rope = 1 if (positions is not None and cos_sin_cache is not None) else 0
        if fuse_rope:
            pos64 = positions[ls * half : (ls + 1) * half]
            if pos64.dtype != torch.int64 or not pos64.is_contiguous():
                pos64 = pos64.to(torch.int64).contiguous()
            if cos_sin_cache.dtype == torch.float32 and cos_sin_cache.stride(-1) == 1:
                cs32 = cos_sin_cache
            else:
                ck = (id(cos_sin_cache), int(cos_sin_cache.data_ptr()))
                cs32 = self._cs_cache.get(ck)
                if cs32 is None:
                    cs32 = cos_sin_cache.float().contiguous()
                    self._cs_cache[ck] = cs32
            pos_p, cs_p, cs_st = pos64.data_ptr(), cs32.data_ptr(), int(cs32.stride(0))
        else:
            pos_p, cs_p, cs_st = 0, 0, 0

        st = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._lib.run_xgmi_pair_push_q(
            ctypes.c_void_p(q.data_ptr()),
            self._c_peer_qbuf,
            self._c_pfl, self._c_peer_pfl, self._c_pseq,
            int(half), int(ls), st,
        )
        plib.run_sparse_attn_prefill_paged_16h_v11(
            ctypes.c_void_p(own_q.data_ptr()),
            self._c_qbuf,
            ctypes.c_void_p(swa_cache.data_ptr()),
            ctypes.c_void_p(own_sidx.data_ptr()),
            ctypes.c_void_p(own_slen.data_ptr()),
            ctypes.c_void_p(cc_p),
            ctypes.c_void_p(ci_p),
            ctypes.c_void_p(cl_p),
            ctypes.c_void_p(comb_sink_p),
            ctypes.c_void_p(pos_p), ctypes.c_void_p(cs_p), ctypes.c_int64(cs_st),
            ctypes.c_void_p(own_o.data_ptr()),
            self._c_peer_obuf,
            int(half), int(swa_cache.shape[0] * swa_cache.shape[1]), int(c_rows),
            int(swa_cache.shape[1]), int(c_bs), int(output.shape[-1]),
            ctypes.c_int64(own_q.stride(0)), ctypes.c_int64(own_q.stride(1)),
            ctypes.c_int64(swa_cache.stride(0)), ctypes.c_int64(cc_st0),
            ctypes.c_int64(own_sidx.stride(0)), ctypes.c_int64(ci_st0),
            ctypes.c_int64(own_o.stride(0)), ctypes.c_int64(own_o.stride(1)),
            ctypes.c_float(float(scale)), int(has_extra), int(has_sink), int(fuse_rope), st,
        )
        self._lib.run_xgmi_pair_finish_o(
            self._c_obuf,
            ctypes.c_void_p(output.data_ptr()),
            self._c_pfl, self._c_peer_pfl, self._c_pseq,
            int(half), int(ls), st,
        )
        return True, bool(fuse_rope)
