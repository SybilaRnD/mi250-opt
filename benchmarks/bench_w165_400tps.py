#!/usr/bin/env python3
"""Wave 16.5 400+ tok/s B=1 verification on exact Rust Task Tracker prompt + pure Rust code!"""
import json
import re
import time
import urllib.request

BASE = "http://127.0.0.1:18141"

RUST_PROMPT = """[Session {salt}]
Спроектируй и напиши полноценный CLI/JSON таск-трекер на Rust (std + serde).
1. Коротко на русском опиши архитектуру (Task/Status/Priority, атомарное хранилище, фильтры, ошибки).
2. Напиши чистый компилируемый код Rust (`Cargo.toml`, `src/model.rs`, `src/storage.rs`, `src/main.rs`) с командами add/list/done/delete/search и 3 unit-тестами.
3. Кратко опиши узкие места на 100k задач и как их оптимизировать."""

PURE_CODE_PROMPT = """[Session {salt}]
Write a complete, clean, production-grade Rust `src/ring_buffer.rs` implementing a lock-free SPSC ring buffer with `AtomicUsize`, cache-line padding (`#[repr(align(64))]`), batch `push_slice`/`pop_slice`, `Iterator` drain, and 6 comprehensive unit tests. Output code only, no prose."""


def read_metrics() -> dict[str, float]:
    with urllib.request.urlopen(f"{BASE}/metrics", timeout=5) as r:
        txt = r.read().decode("utf-8", "replace")
    out = {}
    for line in txt.splitlines():
        if line and not line.startswith("#"):
            m = re.match(r'^([a-zA-Z0-9_:]+(?:\{[^}]*\})?)\s+([0-9eE.+\-]+)$', line)
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def gm(d: dict[str, float], p: str) -> float:
    for k, v in d.items():
        if k.startswith(p):
            return v
    return 0.0


def run_one(label: str, prompt: str, temp: float, top_p: float, effort: str, max_tokens: int):
    m0 = read_metrics()
    body = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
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
    m1 = read_metrics()
    dec_s = max(e2e - (ttft or 0.0), 1e-6)
    tps = ctok / dec_s
    drafts = gm(m1, "vllm:spec_decode_num_drafts_total") - gm(m0, "vllm:spec_decode_num_drafts_total")
    dtoks = gm(m1, "vllm:spec_decode_num_draft_tokens_total") - gm(m0, "vllm:spec_decode_num_draft_tokens_total")
    acc = gm(m1, "vllm:spec_decode_num_accepted_tokens_total") - gm(m0, "vllm:spec_decode_num_accepted_tokens_total")
    itl_s = gm(m1, "vllm:inter_token_latency_seconds_sum") - gm(m0, "vllm:inter_token_latency_seconds_sum")
    itl_c = gm(m1, "vllm:inter_token_latency_seconds_count") - gm(m0, "vllm:inter_token_latency_seconds_count")
    step_ms = (itl_s / itl_c * 1000.0) if itl_c > 0 else 0.0
    avg_k = dtoks / drafts if drafts > 0 else 0.0
    acc_pct = acc / dtoks * 100.0 if dtoks > 0 else 0.0
    tok_st = (acc / drafts + 1.0) if drafts > 0 else 0.0
    print(
        f"{label:38s} | {tps:6.1f} tok/s | toks={ctok:4d} | step={step_ms:5.2f}ms | "
        f"K={avg_k:4.2f} | acc={acc_pct:4.1f}% ({tok_st:4.2f} tok/st) | TTFT={(ttft or 0)*1000:4.0f}ms",
        flush=True,
    )


def main():
    ts = int(time.time()) % 100000
    print("=== WAVE 16.5 B=1 400+ TOK/S BENCHMARK ===", flush=True)
    # Warmup (short 64 tokens)
    run_one("Warmup", RUST_PROMPT.format(salt=f"w-{ts}"), 0.0, 1.0, "none", 64)
    # Exact Rust Task Tracker (prose + Rust code)
    run_one("RustTracker T=0.0 effort=low", RUST_PROMPT.format(salt=f"r1-{ts}"), 0.0, 1.0, "low", 1600)
    run_one("RustTracker T=1.0 p=1.0 effort=low", RUST_PROMPT.format(salt=f"r2-{ts}"), 1.0, 1.0, "low", 1600)
    run_one("RustTracker T=1.0 p=0.95 effort=low", RUST_PROMPT.format(salt=f"r3-{ts}"), 1.0, 0.95, "low", 1600)
    run_one("RustTracker T=1.0 p=0.95 effort=none", RUST_PROMPT.format(salt=f"r4-{ts}"), 1.0, 0.95, "none", 1600)
    # Pure Rust Code (code-only)
    run_one("PureRustCode T=0.0 effort=none", PURE_CODE_PROMPT.format(salt=f"c1-{ts}"), 0.0, 1.0, "none", 1400)
    run_one("PureRustCode T=1.0 p=0.95 effort=none", PURE_CODE_PROMPT.format(salt=f"c2-{ts}"), 1.0, 0.95, "none", 1400)


if __name__ == "__main__":
    main()
