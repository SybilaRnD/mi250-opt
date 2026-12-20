#!/usr/bin/env python3
"""Exact apples-to-apples Wave 16.5 vs Wave 15 (bench_sliding_k_rust.py) 1200-tok benchmark!"""
import concurrent.futures
import json
import re
import time
import urllib.request

BASE = "http://127.0.0.1:18141"

PROMPT_TEMPLATE = """[Session {salt}]
Спроектируй и напиши полноценный CLI/JSON таск-трекер на Rust (std + serde).
1. Коротко на русском опиши архитектуру (Task/Status/Priority, атомарное хранилище, фильтры, ошибки).
2. Напиши чистый компилируемый код Rust (`Cargo.toml`, `src/model.rs`, `src/storage.rs`, `src/main.rs`) с командами add/list/done/delete/search и 3 unit-тестами.
3. Кратко опиши узкие места на 100k задач и как их оптимизировать."""


def read_metrics():
    with urllib.request.urlopen(f"{BASE}/metrics", timeout=10) as r:
        txt = r.read().decode("utf-8", "replace")
    out = {}
    for line in txt.splitlines():
        if line and not line.startswith("#"):
            m = re.match(r'^([a-zA-Z0-9_:]+(?:\{[^}]*\})?)\s+([0-9eE.+\-]+)$', line)
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def gm(d, p):
    for k, v in d.items():
        if k.startswith(p):
            return v
    return 0.0


def stream_one(salt, temp, top_p, max_tokens, seed=None):
    body = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(salt=salt)}],
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    ctok = 0
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            obj = json.loads(p)
            if obj.get("usage"):
                ctok = int(obj["usage"].get("completion_tokens", ctok))
            ch = obj.get("choices") or []
            if ch and ttft is None:
                d = ch[0].get("delta") or {}
                if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                    ttft = time.perf_counter() - t0
    e2e = time.perf_counter() - t0
    return {"ctok": ctok, "ttft": ttft or e2e, "e2e": e2e, "dec_t": max(e2e - (ttft or 0.0), 1e-6)}


def run_case(label, batch, temp, top_p, max_tokens, seed):
    m0 = read_metrics()
    ts = int(time.time() * 1000) % 1000000
    t0 = time.perf_counter()
    if batch == 1:
        runs = [stream_one(f"{label}-{ts}", temp, top_p, max_tokens, seed)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as ex:
            futs = [
                ex.submit(stream_one, f"{label}-b{b}-{ts}", temp, top_p, max_tokens, (seed + b) if seed else None)
                for b in range(batch)
            ]
            runs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    m1 = read_metrics()
    drafts = max(1.0, gm(m1, "vllm:spec_decode_num_drafts_total") - gm(m0, "vllm:spec_decode_num_drafts_total"))
    dtoks = max(1.0, gm(m1, "vllm:spec_decode_num_draft_tokens_total") - gm(m0, "vllm:spec_decode_num_draft_tokens_total"))
    acc = gm(m1, "vllm:spec_decode_num_accepted_tokens_total") - gm(m0, "vllm:spec_decode_num_accepted_tokens_total")
    itl_s = gm(m1, "vllm:inter_token_latency_seconds_sum") - gm(m0, "vllm:inter_token_latency_seconds_sum")
    itl_c = gm(m1, "vllm:inter_token_latency_seconds_count") - gm(m0, "vllm:inter_token_latency_seconds_count")
    step_ms = (itl_s / itl_c * 1000.0) if itl_c > 0 else 0.0
    total_ctok = sum(r["ctok"] for r in runs)
    avg_ttft = sum(r["ttft"] for r in runs) / len(runs)
    if batch == 1:
        agg = (total_ctok - 1) / runs[0]["dec_t"]
        per_req = agg
    else:
        agg = max(0, total_ctok - batch) / max(wall - avg_ttft, 1e-6)
        per_req = agg / batch
    print(
        f"{label:28s} | agg={agg:7.1f} tok/s (per={per_req:5.1f}) | step={step_ms:5.2f}ms | "
        f"K={dtoks/drafts:4.2f} | acc={100*acc/dtoks:4.1f}% ({1+acc/drafts:4.2f} t/st) | TTFT={avg_ttft*1000:4.0f}ms",
        flush=True,
    )


def main():
    print("=== WAVE 16.5 APPLES-TO-APPLES RUST TRACKER (EXACT bench_sliding_k_rust.py!) ===", flush=True)
    stream_one("warm", 0.0, 1.0, 32, 1)
    run_case("B1 T=0.0 1200t (r1)", 1, 0.0, 1.0, 1200, 42)
    run_case("B1 T=0.0 1200t (r2)", 1, 0.0, 1.0, 1200, 42)
    run_case("B1 T=1.0 p=1.0 1200t", 1, 1.0, 1.0, 1200, 101)
    run_case("B1 T=1.0 p=0.95 1200t", 1, 1.0, 0.95, 1200, 101)
    run_case("B4 T=1.0 p=0.95 900t", 4, 1.0, 0.95, 900, 303)
    run_case("B8 T=1.0 p=0.95 700t", 8, 1.0, 0.95, 700, 404)


if __name__ == "__main__":
    main()
