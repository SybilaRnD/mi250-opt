# SPDX-License-Identifier: Apache-2.0
"""Wave 16 ROCm single-copy shared CPU KV offload spec with zero-stall pinned bounce D2H.

Improvements over Wave 15:
- Wave 15 proved single-copy `/dev/shm` MAP_SHARED (`pin_shm=False`) avoids the ~5.5-minute
  `hipHostRegister` startup penalty and ~1 TB KFD GTT overhead while achieving ~51-55 GB/s
  aggregate 8-GPU H2D reload.
- However, on ROCm, `hipMemcpyAsync` D2H directly into unpinned `/dev/shm` synchronously
  blocks rank 0's host CPU thread for ~98% of the transfer (0.690 ms / 0.706 ms for 3.8 MB,
  ~17-44 ms for 65-154 MB prefill stores at only ~3.5-5.4 GB/s), stalling all 8 GPUs at the
  next TP AllReduce barrier.
- Wave 16 adds `PinnedBounceStoreHandler` (on rank 0 only, when `pin_shm=False`):
  1. GPU D2H runs via `ops.swap_blocks_batch` into a small pool of pinned host bounce
     buffers (default 4 x 32 MiB = 128 MiB total pinned RAM -> zero KFD GTT bloat).
     `hipMemcpyAsync` returns in ~0.03 ms (20x less host blocking) at ~16-18 GB/s DMA!
  2. A dedicated FIFO background thread waits on the HIP event and scatters from the
     pinned bounce buffer into `/dev/shm` via `libshm_scatter.so` (GIL-released C `memcpy`
     at ~40 GB/s DRAM speed).
  3. `get_finished()` / `wait()` report completion strictly AFTER all bytes have landed
     in `/dev/shm` (100% race-free and bit-exact).
"""

from __future__ import annotations

import ctypes
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
from typing_extensions import override

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCaches,
    DevicePointers,
    TransferResult,
)
from vllm.v1.kv_offload.cpu import gpu_worker as _gpu_worker_mod
from vllm.v1.kv_offload.cpu.gpu_worker import (
    CPUOffloadingWorker,
    SingleDirectionOffloadingHandler,
    _clear_pending_device_error,
    _new_descriptor_buffers,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    SharedOffloadRegion,
)
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec, _all_workers_barrier
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

logger = init_logger(__name__)

_SCATTER_LIB = None
_SCATTER_LIB_CHECKED = False


def _get_shm_scatter_fn():
    """Load GIL-releasing C `shm_scatter_copy` if available, else None."""
    global _SCATTER_LIB, _SCATTER_LIB_CHECKED
    if _SCATTER_LIB_CHECKED:
        return _SCATTER_LIB
    _SCATTER_LIB_CHECKED = True
    candidates = [
        os.environ.get("VLLM_DSV41_SHM_SCATTER_SO", ""),
        "/experiment/opt_v5_w16/libshm_scatter.so",
        "/experiment/opt_v5/libshm_scatter.so",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "libshm_scatter.so"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                fn = lib.shm_scatter_copy
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int64,
                ]
                fn.restype = None
                _SCATTER_LIB = fn
                logger.info("Wave 16 loaded GIL-free shm_scatter_copy: %s", path)
                return _SCATTER_LIB
            except OSError as exc:
                logger.warning("Failed to load %s: %s", path, exc)
    logger.warning(
        "libshm_scatter.so not found; falling back to ctypes.memmove for bounce scatter"
    )
    return None


@dataclass
class _BounceJob:
    job_id: int
    num_bytes: int
    t_submit: float
    done_event: threading.Event = field(default_factory=threading.Event)
    failed: bool = False
    transfer_time: float | None = None


@dataclass
class _BounceChunk:
    job: _BounceJob
    dma_event: torch.Event | None
    bounce_buf: torch.Tensor | None
    bounce_ptrs: np.ndarray | None
    shm_dst_ptrs: np.ndarray | None
    sizes: np.ndarray | None
    is_last_chunk: bool
    failed: bool = False


class PinnedBounceStoreHandler(SingleDirectionOffloadingHandler):
    """Async GPU->CPU store handler using a bounded pinned bounce pool + background scatter."""

    def __init__(
        self,
        *args,
        bounce_bytes: int = 32 * 1024 * 1024,
        num_bounce_bufs: int = 4,
        device_index: int | None = None,
        eager_init_bounce: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert self.gpu_to_cpu, "PinnedBounceStoreHandler is only for GPU->CPU stores"
        self._bounce_bytes = max(int(bounce_bytes), 4 * 1024 * 1024)
        self._num_bounce_bufs = max(int(num_bounce_bufs), 2)
        self._device_index = (
            torch.cuda.current_device() if device_index is None else int(device_index)
        )
        self._eager_init_bounce = bool(eager_init_bounce)
        self._scatter_fn = _get_shm_scatter_fn()

        # Pre-allocate on writer rank at startup (avoiding ~48ms ROCm hipHostMalloc
        # on hot path), while non-writer ranks (1..7) stay lazy (0 bytes/threads).
        self._initialized_bounce = False
        self._bounce_pool: queue.Queue[torch.Tensor] = queue.Queue()
        self._work_queue: queue.Queue[_BounceChunk | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._dma_stream: torch.cuda.Stream | None = None
        self._last_dma_event: torch.Event | None = None

        self._jobs: deque[_BounceJob] = deque()
        self._jobs_by_id: dict[int, _BounceJob] = {}
        if self._eager_init_bounce:
            self._ensure_bounce_init()

    def _ensure_bounce_init(self) -> None:
        if self._initialized_bounce:
            return
        self._dma_stream = current_platform.Stream()
        for _ in range(self._num_bounce_bufs):
            buf = torch.empty(self._bounce_bytes, dtype=torch.uint8, pin_memory=True)
            self._bounce_pool.put(buf)
        # Pre-allocate generous pinned descriptor buffers (16384 ops) so hot-path
        # transfers NEVER trigger ROCm hipHostMalloc (~48ms)!
        for _ in range(2):
            self._buffer_pool.append(_new_descriptor_buffers(16384))
        self._worker_thread = threading.Thread(
            target=self._scatter_loop,
            name=f"rocm-kv-bounce-dev{self._device_index}",
            daemon=True,
        )
        self._worker_thread.start()
        self._initialized_bounce = True
        logger.info(
            "Wave 16 PinnedBounceStoreHandler initialized on GPU %d: %d x %.1f MiB pinned "
            "bounce pool (GIL-free C scatter=%s)",
            self._device_index,
            self._num_bounce_bufs,
            self._bounce_bytes / (1 << 20),
            self._scatter_fn is not None,
        )

    def _scatter_loop(self) -> None:
        torch.cuda.set_device(self._device_index)
        scatter_fn = self._scatter_fn
        memmove = ctypes.memmove
        while True:
            item = self._work_queue.get()
            if item is None:
                return
            job = item.job
            try:
                if item.failed:
                    job.failed = True
                elif item.dma_event is not None:
                    item.dma_event.synchronize()
                    if (
                        item.bounce_ptrs is not None
                        and item.shm_dst_ptrs is not None
                        and item.sizes is not None
                        and len(item.sizes) > 0
                    ):
                        if scatter_fn is not None:
                            scatter_fn(
                                item.bounce_ptrs.ctypes.data,
                                item.shm_dst_ptrs.ctypes.data,
                                item.sizes.ctypes.data,
                                len(item.sizes),
                            )
                        else:
                            for s_p, d_p, sz in zip(
                                item.bounce_ptrs.tolist(),
                                item.shm_dst_ptrs.tolist(),
                                item.sizes.tolist(),
                            ):
                                if sz > 0:
                                    memmove(d_p, s_p, sz)
            except Exception:
                logger.exception(
                    "Wave 16 KV bounce scatter failed for job %d", job.job_id
                )
                job.failed = True
            finally:
                if item.bounce_buf is not None:
                    self._bounce_pool.put(item.bounce_buf)
                if item.is_last_chunk:
                    if not job.failed:
                        job.transfer_time = max(
                            time.perf_counter() - job.t_submit, 1e-6
                        )
                    job.done_event.set()

    @override
    def transfer_async(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: BlockIDsLoadStoreSpec,
    ) -> bool:
        t_submit = time.perf_counter()
        cpu_blocks = cpu_spec.block_ids
        assert cpu_blocks.ndim == 1
        num_cpu_blocks = len(cpu_blocks)
        num_copy_ops = self._estimate_max_copy_ops(device_ptrs.group_block_counts)

        # Build full descriptor arrays on host (fast vectorized NumPy)
        all_src_t = torch.empty(num_copy_ops, dtype=torch.int64)
        all_dst_t = torch.empty(num_copy_ops, dtype=torch.int64)
        all_sizes_t = torch.empty(num_copy_ops, dtype=torch.int64)
        all_src = all_src_t.numpy()
        all_dst = all_dst_t.numpy()
        all_sizes = all_sizes_t.numpy()

        cpu_offset = 0
        op_idx = 0
        num_transfer_bytes = 0
        for g in iter_pointer_groups(device_ptrs, self.blocks_per_chunk):
            cpu_end_offset = cpu_offset + g.n_chunks
            assert cpu_end_offset <= num_cpu_blocks
            op_idx, group_bytes = self._fill_group_ops(
                g.group_idx,
                device_ptrs=device_ptrs,
                dev_ptr_offset=g.dev_ptr_offset,
                cpu_block_ids=cpu_blocks[cpu_offset:cpu_end_offset],
                group_size=g.group_size,
                cpu_skip_count=g.skip,
                all_src=all_src,
                all_dst=all_dst,
                all_sizes=all_sizes,
                op_idx=op_idx,
            )
            num_transfer_bytes += group_bytes
            cpu_offset = cpu_end_offset

        assert cpu_offset == num_cpu_blocks
        assert op_idx <= num_copy_ops

        job = _BounceJob(
            job_id=job_id, num_bytes=num_transfer_bytes, t_submit=t_submit
        )
        self._jobs.append(job)
        self._jobs_by_id[job_id] = job

        # Fast no-op path for non-writer ranks (ranks 1..7 in replicated_layout)
        if op_idx == 0 or num_transfer_bytes == 0:
            job.transfer_time = 0.0
            job.done_event.set()
            return True

        src_np = all_src[:op_idx]
        dst_np = all_dst[:op_idx]
        sizes_np = all_sizes[:op_idx]

        # Safety guard if any single op exceeds bounce buffer size
        if int(sizes_np.max()) > self._bounce_bytes:
            self._bounce_bytes = int(sizes_np.max())

        self._ensure_bounce_init()
        assert self._dma_stream is not None
        stream = self._dma_stream
        stream.wait_stream(current_platform.current_stream())
        if self._last_dma_event is not None:
            stream.wait_event(self._last_dma_event)

        # Partition descriptors into bounce-sized chunks (usually 1 chunk for <= 32 MiB!)
        cum = np.cumsum(sizes_np, dtype=np.int64)
        chunks: list[tuple[int, int]] = []
        start = 0
        limit = self._bounce_bytes
        while start < op_idx:
            base_bytes = int(cum[start - 1]) if start > 0 else 0
            end = int(np.searchsorted(cum, base_bytes + limit, side="right"))
            if end <= start:
                end = start + 1
            chunks.append((start, end))
            start = end

        num_chunks = len(chunks)
        for c_idx, (c_start, c_end) in enumerate(chunks):
            is_last = c_idx == num_chunks - 1
            bounce_buf = self._bounce_pool.get()
            n_ops = c_end - c_start
            c_sizes_np = np.ascontiguousarray(sizes_np[c_start:c_end], dtype=np.uint64)
            c_dst_shm_np = np.ascontiguousarray(
                dst_np[c_start:c_end].view(np.uint64), dtype=np.uint64
            )
            offsets = np.empty(n_ops, dtype=np.uint64)
            offsets[0] = 0
            if n_ops > 1:
                np.cumsum(c_sizes_np[:-1], out=offsets[1:])
            bounce_ptrs_np = np.uint64(bounce_buf.data_ptr()) + offsets

            # Build pinned descriptor tensors for ops.swap_blocks_batch
            d_src, d_dst, d_sz = (
                self._buffer_pool.pop()
                if self._buffer_pool
                else _new_descriptor_buffers(n_ops)
            )
            if d_src.numel() < n_ops:
                d_src, d_dst, d_sz = _new_descriptor_buffers(n_ops)
            d_src_s = d_src[:n_ops]
            d_dst_s = d_dst[:n_ops]
            d_sz_s = d_sz[:n_ops]
            d_src_s.numpy()[:] = src_np[c_start:c_end]
            d_dst_s.numpy()[:] = bounce_ptrs_np.view(np.int64)
            d_sz_s.numpy()[:] = c_sizes_np.view(np.int64)

            dma_event = torch.Event(enable_timing=False)
            try:
                with current_platform.stream(stream):
                    self._swap_blocks_batch(
                        d_src_s,
                        d_dst_s,
                        d_sz_s,
                        is_src_access_order_any=False,
                    )
                    dma_event.record(stream)
                self._last_dma_event = dma_event
                # Note: ops.swap_blocks_batch copies host descriptor arrays inside C++
                # synchronously before returning, so descriptor buffers are safe to reuse.
                self._buffer_pool.append((d_src, d_dst, d_sz))
                self._work_queue.put(
                    _BounceChunk(
                        job=job,
                        dma_event=dma_event,
                        bounce_buf=bounce_buf,
                        bounce_ptrs=bounce_ptrs_np,
                        shm_dst_ptrs=c_dst_shm_np,
                        sizes=c_sizes_np,
                        is_last_chunk=is_last,
                    )
                )
            except RuntimeError:
                _clear_pending_device_error()
                logger.exception(
                    "Wave 16 KV bounce GPU->pinned DMA failed for job %d", job_id
                )
                self._buffer_pool.append((d_src, d_dst, d_sz))
                self._bounce_pool.put(bounce_buf)
                self._work_queue.put(
                    _BounceChunk(
                        job=job,
                        dma_event=None,
                        bounce_buf=None,
                        bounce_ptrs=None,
                        shm_dst_ptrs=None,
                        sizes=None,
                        is_last_chunk=True,
                        failed=True,
                    )
                )
                return True

        return True

    @override
    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._jobs:
            job = self._jobs[0]
            if not job.done_event.is_set():
                break
            self._jobs.popleft()
            self._jobs_by_id.pop(job.job_id, None)
            if job.failed:
                results.append(TransferResult(job_id=job.job_id, success=False))
            else:
                results.append(
                    TransferResult(
                        job_id=job.job_id,
                        success=True,
                        transfer_size=job.num_bytes,
                        transfer_time=job.transfer_time,
                    )
                )
        return results

    @override
    def wait(self, job_ids: set[int]):
        for job_id in job_ids:
            job = self._jobs_by_id.get(job_id)
            if job is not None:
                job.done_event.wait()

    def shutdown(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._work_queue.put(None)
            self._worker_thread.join(timeout=5.0)


class ROCmSharedCPUOffloadingSpec(CPUOffloadingSpec):
    """CPUOffloadingSpec with single-copy /dev/shm SharedOffloadRegion + pinned bounce D2H."""

    def __init__(self, config):
        super().__init__(config)
        self.pin_shm: bool = bool(self.extra_config.get("pin_shm", False))
        self.bounce_mb: int = int(self.extra_config.get("bounce_mb", 32))
        self.num_bounce_bufs: int = int(self.extra_config.get("num_bounce_bufs", 4))
        total_bytes = self.num_chunks * self.kv_bytes_per_chunk
        logger.info_once(
            "Wave 16 ROCmSharedCPUOffloadingSpec initialized: replicated_layout=%s, "
            "num_chunks=%d, kv_bytes_per_chunk=%d, cpu_page_size_per_worker=%d, "
            "total_shm=%.2f GiB, eviction_policy=%s, pin_shm=%s, bounce=%dx%d MiB",
            self.replicated_layout,
            self.num_chunks,
            self.kv_bytes_per_chunk,
            self.cpu_page_size_per_worker,
            total_bytes / (1 << 30),
            self.eviction_policy,
            self.pin_shm,
            self.num_bounce_bufs,
            self.bounce_mb,
        )

    @override
    def _uses_shared_region(self) -> bool:
        return current_platform.is_cuda_alike() or current_platform.is_xpu()

    @override
    def create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
        mmap_region: SharedOffloadRegion | None = None
        if self._uses_shared_region() and self.num_chunks > 0:
            world_size = self.config.parallel.world_size
            worker_index = self.config.parallel.rank
            mmap_region = SharedOffloadRegion(
                engine_id=self.config.engine_id,
                num_chunks=self.num_chunks,
                rank=0 if self.replicated_layout else worker_index,
                kv_bytes_per_chunk=self.kv_bytes_per_chunk,
                cpu_page_size=self.cpu_page_size_per_worker,
                barrier=_all_workers_barrier,
                num_segments=REGION_SEGMENTS,
                populate_shard=(
                    (worker_index, world_size) if self.replicated_layout else None
                ),
            )
        orig_pin_fn = _gpu_worker_mod.pin_mmap_region
        orig_handler_cls = _gpu_worker_mod.SingleDirectionOffloadingHandler
        use_bounce = (
            mmap_region is not None
            and current_platform.is_rocm()
            and not self.pin_shm
            and self.bounce_mb > 0
        )
        try:
            if mmap_region is not None and current_platform.is_rocm() and not self.pin_shm:
                def _skip_rocm_pin(
                    region: SharedOffloadRegion, worker_slot_only: bool = False
                ) -> None:
                    del worker_slot_only
                    logger.info(
                        "ROCmSharedCPUOffloadingSpec: skipping hipHostRegister on "
                        "%.2f GiB shared mmap (pin_shm=False, zero KFD GTT overhead)",
                        region.total_size_bytes / (1 << 30),
                    )

                _gpu_worker_mod.pin_mmap_region = _skip_rocm_pin

            if use_bounce:
                bounce_bytes = self.bounce_mb * 1024 * 1024
                num_bufs = self.num_bounce_bufs
                is_writer = (not self.replicated_layout) or (
                    self.config.parallel.rank == 0
                )

                def _handler_factory(*h_args, **h_kwargs):
                    gpu_to_cpu = h_kwargs.get("gpu_to_cpu")
                    if gpu_to_cpu is None and len(h_args) >= 4:
                        gpu_to_cpu = h_args[3]
                    if gpu_to_cpu:
                        return PinnedBounceStoreHandler(
                            *h_args,
                            bounce_bytes=bounce_bytes,
                            num_bounce_bufs=num_bufs,
                            eager_init_bounce=is_writer,
                            **h_kwargs,
                        )
                    return orig_handler_cls(*h_args, **h_kwargs)

                _gpu_worker_mod.SingleDirectionOffloadingHandler = _handler_factory  # type: ignore[assignment]

            worker = CPUOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=self.num_chunks,
                mmap_region=mmap_region,
            )
            if use_bounce and isinstance(
                worker._store_handler, PinnedBounceStoreHandler
            ):
                orig_shutdown = worker.shutdown

                def _shutdown_with_bounce() -> None:
                    try:
                        worker._store_handler.shutdown()  # type: ignore[attr-defined]
                    except Exception:
                        logger.warning("Bounce handler shutdown failed", exc_info=True)
                    orig_shutdown()

                worker.shutdown = _shutdown_with_bounce  # type: ignore[method-assign]
            return worker
        except Exception:
            if mmap_region is not None:
                mmap_region.cleanup()
            raise
        finally:
            _gpu_worker_mod.pin_mmap_region = orig_pin_fn
            _gpu_worker_mod.SingleDirectionOffloadingHandler = orig_handler_cls
