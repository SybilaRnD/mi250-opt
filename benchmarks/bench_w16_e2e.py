#!/usr/bin/env python3
"""Wave 16 A/B & Production E2E Benchmark on 127.0.0.1:18141 (mirrors Wave 15 deep_hunt measurements!)."""
import concurrent.futures
import http.client
import json
import re
import time
import urllib.request

HOST, PORT = "127.0.0.1", 18141

SHORT_PROMPT = (
    "Write a concise Rust tokio task scheduler module with priority queue and SQLite storage. "
    "Explain briefly then output clean Rust code."
)

RUST_PROMPT = (
    "Напиши подробный дизайн и рабочий код асинхронного task tracker на Rust с Tokio, "
    "SQLite (sqlx), приоритетными очередями, ретраями и CLI на clap. "
    "Сначала объясни архитектуру на русском языке, затем приведи полный код модулей."
)


def read_metrics() -> dict[str, float]:
    with urllib.request.urlopen(f"http://{HOST}:{PORT}/metrics", timeout=5) as r:
        txt = r.read().decode("utf-8", "replace")
    out = {}
    for line in txt.splitlines():
        if line and not line.startswith("#"):
            m = re.match(r'^([a-zA-Z0-9_:]+(?:\{[^}]*\})?)\s+([0-9eE.+\-]+)$', line)
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def gm(d: dict[str, float], p: str, c: str = "") -> float:
    for k, v in d.items():
        if k.startswith(p) and (not c or c in k):
            return v
    return 0.0


def one_req(idx: int, prompt: str, max_tokens: int, temp: float, top_p: float, seed: int):
    body = json.dumps({
        "model": "dsv41",
        "messages": [
            {"role": "system", "content": f"Session {idx}-{seed}. Be concise and accurate."},
            {"role": "user", "content": f"{prompt} (v{idx}-{seed})"},
        ],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    t0 = time.perf_counter()
    first = None
    toks = 0
    conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8', 'ignore')[:300]}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            s = raw.decode("utf-8", "ignore").strip()
            if not s.startswith("data: "):
                continue
            d = s[6:]
            if d == "[DONE]":
                break
            o = json.loads(d)
            if first is None and o.get("choices"):
                dl = o["choices"][0].get("delta", {})
                if dl.get("content") or dl.get("reasoning") or dl.get("reasoning_content"):
                    first = time.perf_counter()
            if o.get("usage"):
                toks = o["usage"].get("completion_tokens", toks)
    finally:
        conn.close()
    t1 = time.perf_counter()
    return {
        "ttft_ms": ((first or t1) - t0) * 1000.0,
        "dec_s": max(t1 - (first or t0), 1e-6),
        "toks": toks,
    }


def run_case(label: str, bs: int, prompt: str, max_tokens: int, temp: float, top_p: float, seed: int):
    m0 = read_metrics()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        res = [f.result() for f in [
            ex.submit(one_req, i, prompt, max_tokens, temp, top_p, seed) for i in range(bs)
        ]]
    m1 = read_metrics()
    drafts = gm(m1, "vllm:spec_decode_num_drafts_total") - gm(m0, "vllm:spec_decode_num_drafts_total")
    dtoks = gm(m1, "vllm:spec_decode_num_draft_tokens_total") - gm(m0, "vllm:spec_decode_num_draft_tokens_total")
    acc = gm(m1, "vllm:spec_decode_num_accepted_tokens_total") - gm(m0, "vllm:spec_decode_num_accepted_tokens_total")
    itl_s = gm(m1, "vllm:inter_token_latency_seconds_sum") - gm(m0, "vllm:inter_token_latency_seconds_sum")
    itl_c = gm(m1, "vllm:inter_token_latency_seconds_count") - gm(m0, "vllm:inter_token_latency_seconds_count")
    off_c = gm(m1, "vllm:kv_offload_size_count", "GPU_to_CPU") - gm(m0, "vllm:kv_offload_size_count", "GPU_to_CPU")
    off_ms = (gm(m1, "vllm:kv_offload_total_time_total", "GPU_to_CPU") - gm(m0, "vllm:kv_offload_total_time_total", "GPU_to_CPU")) * 1000.0
    step_ms = (itl_s / itl_c * 1000.0) if itl_c > 0 else 0.0
    avg_dec = sum(r["dec_s"] for r in res) / len(res)
    avg_ttft = sum(r["ttft_ms"] for r in res) / len(res)
    agg_tps = sum(r["toks"] for r in res) / avg_dec
    avg_k = dtoks / drafts if drafts > 0 else 0.0
    acc_pct = acc / dtoks * 100.0 if dtoks > 0 else 0.0
    tok_per_step = (acc / drafts + 1.0) if drafts > 0 else 0.0
    print(
        f"{label:28s} | B={bs:2d} | agg={agg_tps:6.1f} tok/s | per_req={agg_tps/bs:5.1f} | "
        f"step={step_ms:5.2f}ms | K={avg_k:4.2f} | acc={acc_pct:4.1f}% ({tok_per_step:4.2f} tok/st) | "
        f"TTFT={avg_ttft:4.0f}ms | off={int(off_c)}({off_ms:.1f}ms)",
        flush=True,
    )


def main():
    seed = int(time.time()) % 10000
    run_case("WARMUP", 1, SHORT_PROMPT, 32, 0.0, 1.0, seed); seed += 1
    print("=" * 145, flush=True)
    print("PART A: APPLE-TO-APPLE SHORT RUST PROMPT (B=1, 4, 8, 16; T=0.0 vs T=1.0 p=1.0 vs p=0.95)", flush=True)
    print("=" * 145, flush=True)
    for bs, mtok in [(1, 256), (4, 220), (8, 220), (16, 180)]:
        run_case(f"B{bs} T=0.0 (greedy)", bs, SHORT_PROMPT, mtok, 0.0, 1.0, seed); seed += 1
        run_case(f"B{bs} T=1.0 p=1.0", bs, SHORT_PROMPT, mtok, 1.0, 1.0, seed); seed += 1
        run_case(f"B{bs} T=1.0 p=0.95", bs, SHORT_PROMPT, mtok, 1.0, 0.95, seed); seed += 1
        print("-" * 145, flush=True)

    print("PART B: MIXED RUSSIAN PROSE + RUST TASK TRACKER (512 tokens)", flush=True)
    print("=" * 145, flush=True)
    run_case("RustMix B1 T=0.0", 1, RUST_PROMPT, 512, 0.0, 1.0, seed); seed += 1
    run_case("RustMix B1 T=1.0 p=0.95", 1, RUST_PROMPT, 512, 1.0, 0.95, seed); seed += 1
    run_case("RustMix B4 T=1.0 p=0.95", 4, RUST_PROMPT, 512, 1.0, 0.95, seed); seed += 1
    run_case("RustMix B8 T=1.0 p=0.95", 8, RUST_PROMPT, 512, 1.0, 0.95, seed); seed += 1
    print("BENCHMARK COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
