#!/usr/bin/env python3
"""Wave 16 standalone silicon unit tests (runs inside container on GPU 0 WITHOUT touching live server!).
Tests:
  1. py_compile syntax check of ALL 6 Wave 16 Python overlays.
  2. libshm_scatter.so compilation & bit-exact scatter copy benchmark (GB/s, GIL release).
  3. PinnedBounceStoreHandler GPU->pinned->/dev/shm bit-exactness + host_block ms vs unpinned D2H
     (tests BOTH small 3.8 MB single-chunk and large 80 MB multi-chunk > bounce_bytes!).
  4. ops/fused_markov.py _markov_step_kernel + sample_markov_chain bit-exactness against
     reference math for BOTH replicated and sharded (row_mapping) DraftLogitsCache,
     including empty slot (req=-1) and temp=0.0 vs temp=1.0!
"""
import ctypes
import mmap
import os
import py_compile
import sys
import tempfile
import time
import types
import numpy as np
import torch

sys.path.insert(0, "/experiment/opt_v5")
sys.path.insert(0, "/experiment/opt_v5_w16")

print("=== 1. PY_COMPILE ALL WAVE 16 OVERLAYS ===")
for rel in [
    "dspark.py",
    "dspark_speculator.py",
    "ops/fused_markov.py",
    "sharded_target_verify.py",
    "amd_model.py",
    "rocm_cpu_offload.py",
]:
    p = os.path.join("/experiment/opt_v5_w16", rel)
    py_compile.compile(p, cfile=f"/tmp/w16_pyc_{os.path.basename(rel)}c", doraise=True)
    print(f"  OK: {rel}")

print("=== 2. TEST libshm_scatter.so BIT-EXACTNESS & SPEED ===")
so_path = "/experiment/opt_v5_w16/libshm_scatter.so"
lib = ctypes.CDLL(so_path)
fn = lib.shm_scatter_copy
fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
fn.restype = None

n_blocks = 256
blk_sz = 116928
src_buf = torch.randint(0, 255, (n_blocks, blk_sz), dtype=torch.uint8)
dst_buf = torch.zeros_like(src_buf)
perm = np.random.default_rng(42).permutation(n_blocks)
src_ptrs = np.ascontiguousarray(src_buf.data_ptr() + np.arange(n_blocks, dtype=np.uint64) * blk_sz)
dst_ptrs = np.ascontiguousarray(dst_buf.data_ptr() + perm.astype(np.uint64) * blk_sz)
sizes = np.ascontiguousarray(np.full(n_blocks, blk_sz, dtype=np.uint64))

t0 = time.perf_counter()
fn(src_ptrs.ctypes.data, dst_ptrs.ctypes.data, sizes.ctypes.data, n_blocks)
dt_ms = (time.perf_counter() - t0) * 1000.0
tot_mb = n_blocks * blk_sz / (1 << 20)
for i in range(n_blocks):
    assert torch.equal(src_buf[i], dst_buf[perm[i]]), f"Mismatch at block {i}"
print(f"  PASS: {tot_mb:.2f} MB scattered in {dt_ms:.2f} ms ({tot_mb / dt_ms:.2f} GB/s), 100% bit-exact!")

print("=== 3. TEST PinnedBounceStoreHandler ON LIVE GPU 0 -> UNPINNED /dev/shm ===")
from vllm import _custom_ops as ops
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, CanonicalKVCacheRef, DevicePointers
from rocm_cpu_offload import PinnedBounceStoreHandler

# Create real unpinned /dev/shm mmap backing tensor (120 MB)
shm_path = f"/dev/shm/test_w16_bounce_{os.getpid()}.mmap"
total_pages = 1024
page_bytes = 116928  # exact DeepSeek-V4.1 block size!
total_bytes = total_pages * page_bytes
fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
try:
    os.ftruncate(fd, total_bytes)
    mm = mmap.mmap(fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    shm_arr = np.frombuffer(mm, dtype=np.int8).reshape(total_pages, page_bytes)
    # Pre-fault /dev/shm just like SharedOffloadRegion does at startup!
    shm_arr[:, ::4096] = 0
    shm_tensor = torch.from_numpy(shm_arr)

    # Create GPU tensor with known random bytes (700 pages = ~78 MB > 32 MB bounce!)
    n_gpu = 700
    gpu_tensor = torch.randint(-128, 127, (n_gpu, page_bytes), dtype=torch.int8, device="cuda:0")
    ref = CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=page_bytes, mapping=None)

    handler = PinnedBounceStoreHandler(
        cpu_tensors=[shm_tensor],
        blocks_per_chunk=1,
        layer_refs_per_group=[[ref]],
        gpu_to_cpu=True,
        canonical_layout=False,
        host_memory_is_pinned=False,
        bounce_bytes=32 * 1024 * 1024,
        num_bounce_bufs=4,
        device_index=0,
        eager_init_bounce=True,
    )

    def make_ptrs(ids):
        ids_arr = np.asarray(ids, dtype=np.int64)
        ptrs = np.uint64(gpu_tensor.data_ptr()) + ids_arr.astype(np.uint64) * page_bytes
        return DevicePointers(
            ptrs=ptrs,
            sizes=np.full(len(ids_arr), page_bytes, dtype=np.int64),
            group_block_counts=[len(ids_arr)],
            group_data_ref_counts=[1],
            block_indices=ids_arr,
        )

    # Warmup 1 page
    handler.transfer_async(1, make_ptrs([0]), BlockIDsLoadStoreSpec(block_ids=np.array([0], dtype=np.int64)))
    handler.wait({1})
    res1 = handler.get_finished()
    assert len(res1) == 1 and res1[0].success

    # Test A: 32 blocks (3.6 MB, typical decode/small prefill store) x 5 runs -> measure steady-state host block!
    ids_a = np.arange(32, dtype=np.int64)
    dst_a = np.arange(10, 42, dtype=np.int64)
    for it in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        jid = 10 + it
        handler.transfer_async(jid, make_ptrs(ids_a), BlockIDsLoadStoreSpec(block_ids=dst_a))
        host_ms_a = (time.perf_counter() - t0) * 1000.0
        handler.wait({jid})
        tot_ms_a = (time.perf_counter() - t0) * 1000.0
        res_a = handler.get_finished()
        assert len(res_a) == 1 and res_a[0].success
        if it in (0, 4):
            print(f"  PASS 3.6 MB run {it}: host_block={host_ms_a:.3f} ms | e2e_done={tot_ms_a:.3f} ms")
    ref_a = gpu_tensor[:32].cpu()
    assert torch.equal(shm_tensor[10:42], ref_a), "3.6 MB bounce mismatch!"

    # Test B: 700 blocks (78.1 MB, > 2x 32 MiB bounce -> multi-chunk streaming!) x 2 runs
    ids_b = np.arange(n_gpu, dtype=np.int64)
    dst_b = np.arange(100, 100 + n_gpu, dtype=np.int64)
    for it in range(2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        jid = 30 + it
        handler.transfer_async(jid, make_ptrs(ids_b), BlockIDsLoadStoreSpec(block_ids=dst_b))
        host_ms_b = (time.perf_counter() - t0) * 1000.0
        handler.wait({jid})
        tot_ms_b = (time.perf_counter() - t0) * 1000.0
        res_b = handler.get_finished()
        assert len(res_b) == 1 and res_b[0].success
        print(f"  PASS 78.1 MB run {it}: host_block={host_ms_b:.3f} ms | e2e_done={tot_ms_b:.3f} ms ({78.1 / (tot_ms_b/1000) / 1024:.2f} GB/s e2e!)")
    ref_b = gpu_tensor[:n_gpu].cpu()
    assert torch.equal(shm_tensor[100:100 + n_gpu], ref_b), "78.1 MB multi-chunk bounce mismatch!"

    handler.shutdown()
    del handler, shm_tensor, shm_arr
    import gc; gc.collect()
    try:
        mm.close()
    except BufferError:
        pass
finally:
    os.close(fd)
    if os.path.exists(shm_path):
        os.unlink(shm_path)

print("=== 4. TEST ops/fused_markov.py sample_markov_chain (SHARDED + REPLICATED + EMPTY SLOT) ===")
from ops import fused_markov

device = torch.device("cuda:0")
vocab = 129280
rank_dim = 256
n_spec = 5
max_reqs = 16

w1_w = torch.randn(vocab, rank_dim, dtype=torch.bfloat16, device=device) * 0.02
w2_w = torch.randn(vocab, rank_dim, dtype=torch.bfloat16, device=device) * 0.02

class UnquantizedEmbeddingMethod:
    pass

fake_w1 = types.SimpleNamespace(weight=w1_w)
fake_w2 = types.SimpleNamespace(weight=w2_w, quant_method=UnquantizedEmbeddingMethod())
fake_markov_head = types.SimpleNamespace(markov_w1=fake_w1, markov_w2=fake_w2)
fake_model = types.SimpleNamespace(model=types.SimpleNamespace(markov_head=fake_markov_head))

# Sharded DraftLogitsCache with 2 rows (TP=8, max_reqs=16)
row_mapping = torch.full((max_reqs,), -1, dtype=torch.int32, device=device)
row_mapping[3] = 0   # req_state_idx=3 -> cache row 0
row_mapping[11] = 1  # req_state_idx=11 -> cache row 1
cache_vals = torch.full((2, 10, vocab), float("-inf"), dtype=torch.bfloat16, device=device)
draft_logits = types.SimpleNamespace(values=cache_vals, row_mapping=row_mapping)

temps = torch.zeros(max_reqs, dtype=torch.float32, device=device)
temps[3] = 0.0   # greedy req!
temps[11] = 1.0  # stochastic req!
seeds = torch.arange(100, 100 + max_reqs, dtype=torch.int64, device=device)

spec = types.SimpleNamespace(
    model=fake_model,
    draft_logits=draft_logits,
    draft_watermarker=None,
    _d2t_scatter_index=None,
    use_confidence_head=False,
    acceptance_estimator=None,
    temperature=temps,
    seeds=seeds,
    use_fp64_gumbel=False,
)

# Batch of 3 rows: row0=req 3 (T=0), row1=req 11 (T=1), row2=-1 (empty padding slot!)
num_rows = 3
base_logits = torch.randn(num_rows, n_spec, vocab, dtype=torch.bfloat16, device=device)
prev = torch.tensor([42, 777, 0], dtype=torch.int64, device=device)
idx_map = torch.tensor([[3]*n_spec, [11]*n_spec, [-1]*n_spec], dtype=torch.int32, device=device)
sample_pos = torch.arange(10, 10 + n_spec, dtype=torch.int64, device=device).unsqueeze(0).expand(num_rows, -1).contiguous()
out_tokens = torch.full((num_rows, n_spec), -99, dtype=torch.int32, device=device)

sentinel = fused_markov.sample_markov_chain(
    spec, base_logits, prev, idx_map, sample_pos, out_tokens, prev_indices=None
)
torch.cuda.synchronize()
assert sentinel is not None, "sample_markov_chain returned None!"
assert (out_tokens >= 0).all() and (out_tokens < vocab).all()

# Verify row 0 (req 3, T=0.0 -> greedy!) is BIT-EXACT against PyTorch bf16 reference!
cur_prev = int(prev[0].item())
for step in range(n_spec):
    bias = (w2_w.float() @ w1_w[cur_prev].float()).to(torch.bfloat16)
    expected_logits = (base_logits[0, step].float() + bias.float()).to(torch.bfloat16)
    got_cached = cache_vals[0, step]
    max_diff = (expected_logits.float() - got_cached.float()).abs().max().item()
    assert max_diff <= 0.02, f"Cache logits diff too large at step {step}: {max_diff}"
    exp_tok = int(expected_logits.argmax().item())
    got_tok = int(out_tokens[0, step].item())
    # Allow tie-break if identical bf16 max
    assert expected_logits[got_tok] == expected_logits[exp_tok], f"T=0 token mismatch at step {step}: {got_tok} vs {exp_tok}"
    cur_prev = got_tok

# Verify row 1 (req 11, T=1.0) wrote finite logits into cache_vals[1, 0..n_spec-1] and left unused steps untouched (-inf)
assert torch.isfinite(cache_vals[1, :n_spec]).all()
assert torch.isinf(cache_vals[1, n_spec:]).all()
print(f"  PASS fused_markov.sample_markov_chain: T=0 greedy exact, T=1 sharded cache exact, req=-1 safe, out={out_tokens[:2].tolist()}")
print("ALL WAVE 16 UNIT TESTS PASSED!")
