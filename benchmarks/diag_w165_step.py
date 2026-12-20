#!/usr/bin/env python3
"""Exact isolated per-K step_ms probe for Wave 16.5 (B=1, fixed K=2,3,5,7, T=0.0 vs T=1.0)."""
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:18141"
CFG_PATH = Path(os.environ.get("SLIDING_K_CFG", "./sliding_k_cfg.json"))

PROMPT = """[Probe {salt}]
Спроектируй и напиши полноценный CLI/JSON таск-трекер на Rust (std + serde).
1. Коротко на русском опиши архитектуру (Task/Status/Priority, атомарное хранилище, фильтры, ошибки).
2. Напиши чистый компилируемый код Rust (`Cargo.toml`, `src/model.rs`, `src/storage.rs`, `src/main.rs`) с командами add/list/done/delete/search и 3 unit-тестами.
3. Кратко опиши узкие места на 100k задач и как их оптимизировать."""


def read_metrics():
    with urllib.request.urlopen(f"{BASE}/metrics", timeout=5) as r:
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


def set_cfg(cfg):
    tmp = CFG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.replace(tmp, CFG_PATH)
    time.sleep(0.35)


def probe(label, temp, top_p, max_tok, salt, effort="low"):
    m0 = read_metrics()
    running0 = gm(m0, "vllm:num_requests_running")
    body = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": PROMPT.format(salt=salt)}],
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": max_tok,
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
    with urllib.request.urlopen(req, timeout=180) as resp:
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
    # Compute true wall-clock step_ms = dec_s / drafts!
    wall_step_ms = (dec_s / drafts * 1000.0) if drafts > 0 else 0.0
    print(
        f"{label:26s} | {tps:6.1f} tok/s | toks={ctok:4d} | itl_step={step_ms:5.2f}ms | wall_step={wall_step_ms:5.2f}ms | "
        f"K={avg_k:4.2f} | acc={acc_pct:4.1f}% ({tok_st:4.2f} t/st) | run0={int(running0)}",
        flush=True,
    )


def main():
    print("=== POWER & CLOCKS ===", flush=True)
    out = subprocess.check_output(
        ["rocm-smi", "--showmaxpower", "--showpower", "--showclocks"], text=True, stderr=subprocess.DEVNULL
    )
    for ln in out.splitlines():
        if any(k in ln for k in ("GPU[0]", "GPU[1]", "Max Graphics", "Average Graphics", "sclk", "mclk")):
            print(ln, flush=True)

    orig_raw = CFG_PATH.read_text(encoding="utf-8")
    orig = json.loads(orig_raw)
    ts = int(time.time()) % 100000
    try:
        print("\n=== FIXED-K ISOLATED STEP TIMINGS (B=1, 450 tokens each) ===", flush=True)
        for k in (2, 3, 5, 7):
            cfg = dict(orig)
            cfg["mode"] = "fixed"
            cfg["fixed_k"] = k
            set_cfg(cfg)
            probe(f"Fixed K={k} T=0.0", 0.0, 1.0, 450, f"fk{k}g-{ts}")
            if k in (5, 7):
                probe(f"Fixed K={k} T=1.0 p=0.95", 1.0, 0.95, 450, f"fk{k}p-{ts}")

        print("\n=== ADAPTIVE FULL 1600-TOK RUST TRACKER (B=1) ===", flush=True)
        set_cfg(orig)
        probe("Adapt T=0.0 effort=low", 0.0, 1.0, 1600, f"adg-{ts}", "low")
        probe("Adapt T=1.0 p=0.95 low", 1.0, 0.95, 1600, f"adp-{ts}", "low")
    finally:
        tmp = CFG_PATH.with_suffix(".json.tmp")
        tmp.write_text(orig_raw, encoding="utf-8")
        os.replace(tmp, CFG_PATH)
        print("Restored sliding_k_cfg.json", flush=True)


if __name__ == "__main__":
    main()
