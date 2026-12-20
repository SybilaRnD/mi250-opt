#!/usr/bin/env python3
"""Wave 15 E2E Verification: True GPU Eviction -> Shared CPU RAM -> Reload NIAH Test.

Runs directly on rack against 127.0.0.1:18141 so it can read both OpenAI API
and Prometheus /metrics (`vllm:kv_offload_*`, `vllm:external_prefix_cache_*`)
to prove real GPU->CPU offload and CPU->GPU reload hits with 100% NIAH accuracy.
"""
import json
import os
import subprocess
import time
import urllib.request

BASE = "http://127.0.0.1:18141"


def get_text(path: str) -> str:
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_metrics() -> dict[str, float]:
    txt = get_text("/metrics")
    out: dict[str, float] = {}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        if any(k in line for k in ("kv_offload", "prefix_cache", "kv_cache_usage")):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


def get_transfer_metric(m: dict[str, float], name: str, transfer_type: str) -> float:
    total = 0.0
    for k, v in m.items():
        if k.startswith(name + "{") and f'transfer_type="{transfer_type}"' in k:
            total += v
    return total


def get_simple_metric(m: dict[str, float], name: str) -> float:
    total = 0.0
    for k, v in m.items():
        if k.startswith(name + "{") or k == name:
            total += v
    return total


def make_haystack(salt: str, needle: str, approx_tokens: int) -> str:
    # ~30 tokens per line for this template
    n_lines = max(200, approx_tokens // 30)
    mid = n_lines // 2
    lines = []
    for i in range(n_lines):
        if i == mid:
            lines.append(
                f"CRITICAL ARCHIVE RECORD [{salt}]: The verified project authorization token is {needle}."
            )
        else:
            lines.append(
                f"Log entry {i:06d} for cluster {salt}: telemetry nominal, thermal steady, checksum {(i*7919 + 13) % 99991:05d}."
            )
    return "\n".join(lines)


def stream_chat(prompt: str, max_tokens: int = 64) -> dict:
    body = json.dumps({
        "model": "dsv41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(txt)
    total = time.perf_counter() - t0
    return {
        "ttft": ttft if ttft is not None else total,
        "total": total,
        "text": "".join(chunks),
        "usage": usage or {},
    }


def snapshot(label: str) -> dict[str, float]:
    m = parse_metrics()
    sb = get_transfer_metric(m, "vllm:kv_offload_total_bytes_total", "GPU_to_CPU")
    st = get_transfer_metric(m, "vllm:kv_offload_total_time_total", "GPU_to_CPU")
    lb = get_transfer_metric(m, "vllm:kv_offload_total_bytes_total", "CPU_to_GPU")
    lt = get_transfer_metric(m, "vllm:kv_offload_total_time_total", "CPU_to_GPU")
    eh = get_simple_metric(m, "vllm:external_prefix_cache_hits_total")
    eq = get_simple_metric(m, "vllm:external_prefix_cache_queries_total")
    lh = get_simple_metric(m, "vllm:prefix_cache_hits_total")
    print(
        f"  [{label}] GPU->CPU={sb/1e6:.1f}MB ({st:.3f}s, {sb/max(st,1e-9)/1e9:.2f}GB/s) | "
        f"CPU->GPU={lb/1e6:.1f}MB ({lt:.3f}s, {lb/max(lt,1e-9)/1e9:.2f}GB/s) | "
        f"ext_hits={eh:.0f}/{eq:.0f} | gpu_hits={lh:.0f}",
        flush=True,
    )
    return {"sb": sb, "st": st, "lb": lb, "lt": lt, "eh": eh, "eq": eq, "lh": lh}


def main():
    print("=== 0. INITIAL SNAPSHOT ===", flush=True)
    s0 = snapshot("init")

    salt_a = f"WAVE15-A-{int(time.time())}"
    needle_a = "COBALT-9142"
    doc_a = make_haystack(salt_a, needle_a, 131_000)
    prompt_a1 = (
        doc_a
        + f"\n\nQuestion: What is the verified project authorization token for {salt_a}? Output ONLY the token."
    )
    prompt_a2 = (
        doc_a
        + f"\n\nPlease state ONLY the exact verified project authorization token for {salt_a}."
    )

    print("\n=== 1. COLD PREFILL PROMPT A (~131K tokens) ===", flush=True)
    r_cold = stream_chat(prompt_a1, max_tokens=64)
    p_toks = r_cold["usage"].get("prompt_tokens", 0)
    pass_cold = needle_a in r_cold["text"]
    print(
        f"  prompt_tokens={p_toks}, cold_TTFT={r_cold['ttft']:.3f}s "
        f"({p_toks/r_cold['ttft']:.0f} tok/s), PASS={pass_cold}, out={r_cold['text']!r}",
        flush=True,
    )
    assert pass_cold, f"Cold NIAH A failed: {r_cold['text']!r}"

    time.sleep(2.0)
    s1 = snapshot("after_prompt_A")
    delta_store_a = s1["sb"] - s0["sb"]
    print(f"  Prompt A stored to CPU RAM: {delta_store_a/1e6:.1f} MB", flush=True)
    assert delta_store_a > 100e6, f"Expected >100MB stored to CPU for Prompt A, got {delta_store_a}"

    print("\n=== 2. FLOOD GPU HBM2e (>2.55M unique tokens) TO FORCE EVICTION OF PROMPT A ===", flush=True)
    flooded_tokens = 0
    for i in range(12):
        salt_f = f"FLOOD-{int(time.time())}-{i}"
        doc_f = make_haystack(salt_f, f"DUMMY-{i:04d}", 270_000) + "\nReply OK."
        rf = stream_chat(doc_f, max_tokens=2)
        ft = rf["usage"].get("prompt_tokens", 0)
        flooded_tokens += ft
        print(
            f"  Flood {i+1}: {ft} toks in {rf['ttft']:.2f}s ({ft/rf['ttft']:.0f} tok/s), "
            f"total_flooded={flooded_tokens}",
            flush=True,
        )
        if flooded_tokens >= 2_550_000:
            break

    time.sleep(2.0)
    s2 = snapshot("after_flood")

    print("\n=== 3. RELOAD PROMPT A FROM SHARED CPU RAM (100% EVICTED FROM GPU!) ===", flush=True)
    r_reload = stream_chat(prompt_a2, max_tokens=64)
    p_toks2 = r_reload["usage"].get("prompt_tokens", 0)
    pass_reload = needle_a in r_reload["text"]
    speedup = r_cold["ttft"] / max(r_reload["ttft"], 1e-6)
    print(
        f"  prompt_tokens={p_toks2}, CPU_RELOAD_TTFT={r_reload['ttft']:.3f}s "
        f"(speedup={speedup:.1f}x vs cold {r_cold['ttft']:.3f}s!), "
        f"PASS={pass_reload}, out={r_reload['text']!r}",
        flush=True,
    )

    time.sleep(1.0)
    s3 = snapshot("after_reload_A")
    delta_load = s3["lb"] - s2["lb"]
    delta_load_t = s3["lt"] - s2["lt"]
    delta_ext_hits = s3["eh"] - s2["eh"]
    print(
        f"  Delta CPU->GPU load: {delta_load/1e6:.1f} MB in {delta_load_t*1e3:.1f} ms "
        f"({delta_load/max(delta_load_t,1e-9)/1e9:.2f} GB/s), "
        f"external_prefix_cache_hits=+{delta_ext_hits:.0f} tokens!",
        flush=True,
    )

    print("\n=== 4. POST-TEST HOST RAM & PER-GPU VRAM ===", flush=True)
    print(subprocess.check_output(["free", "-h"], text=True).strip(), flush=True)
    vrams = []
    for m in range(128, 136):
        b = int(open(f"/sys/class/drm/renderD{m}/device/mem_info_vram_used").read().strip())
        vrams.append(b / (1 << 30))
    print(f"  Per-GPU VRAM (GiB): {[round(v, 2) for v in vrams]} | max={max(vrams):.2f} / 63.98 GiB", flush=True)
    if os.path.exists("/run/mi250_afterburner_status.json"):
        print("  Afterburner:", open("/run/mi250_afterburner_status.json").read().strip(), flush=True)

    assert pass_reload, f"CPU-reloaded NIAH A FAILED: {r_reload['text']!r}"
    assert delta_load > 100e6, f"Expected >100MB loaded from CPU RAM, got {delta_load}"
    assert delta_ext_hits > 100_000, f"Expected >100K external cache hit tokens, got {delta_ext_hits}"
    print("\n=== ALL WAVE 15 CPU OFFLOAD E2E CHECKS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
