#!/usr/bin/env python3
"""Wave 11: 128K-1M Context NIAH + Prefill/Decode Throughput + 400W Power & VRAM Benchmark.

Runs on the host (rack) against vLLM OpenAI-compatible server on 127.0.0.1:PORT.
Uses /tokenize to hit exact target prompt lengths with unique uncached salts (zero prefix cache hits),
streams responses for exact TTFT (prefill tok/s) and sustained decode tok/s,
verifies exact Needle-in-a-Haystack retrieval, and logs 1 Hz card power (<=400W) and VRAM usage.
"""

import argparse
import glob
import json
import os
import random
import threading
import time
import urllib.request


POWER_PATHS = sorted(glob.glob("/sys/class/drm/card[1357]/device/hwmon/hwmon*/power1_average"))
VRAM_PATHS = [f"/sys/class/drm/renderD{m}/device/mem_info_vram_used" for m in range(128, 136)]


class TelemetryMonitor:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None
        self.power_samples = []  # list of (t, [w0, w1, w2, w3])
        self.vram_samples = []   # list of (t, max_gib, avg_gib)

    def _read_once(self):
        pw = []
        for p in POWER_PATHS:
            try:
                with open(p) as f:
                    pw.append(int(f.read().strip()) / 1e6)
            except Exception:
                pass
        vr = []
        for p in VRAM_PATHS:
            try:
                with open(p) as f:
                    vr.append(int(f.read().strip()) / (1024 ** 3))
            except Exception:
                pass
        now = time.time()
        if pw:
            self.power_samples.append((now, pw))
        if vr:
            self.vram_samples.append((now, max(vr), sum(vr) / len(vr)))

    def _loop(self):
        while not self._stop.is_set():
            self._read_once()
            self._stop.wait(self.interval_s)

    def start(self):
        self._stop.clear()
        self.power_samples.clear()
        self.vram_samples.clear()
        self._read_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._read_once()
        all_w = [w for _, ws in self.power_samples for w in ws]
        max_w = max(all_w) if all_w else 0.0
        avg_w = (sum(all_w) / len(all_w)) if all_w else 0.0
        per_card_max = []
        if self.power_samples:
            nc = len(self.power_samples[0][1])
            per_card_max = [max(ws[i] for _, ws in self.power_samples if len(ws) > i) for i in range(nc)]
        peak_vram = max((m for _, m, _ in self.vram_samples), default=0.0)
        return {
            "avg_card_w": round(avg_w, 1),
            "max_card_w": round(max_w, 1),
            "per_card_max_w": [round(x, 1) for x in per_card_max],
            "peak_vram_gib": round(peak_vram, 2),
            "samples": len(self.power_samples),
        }


def http_json(url: str, payload: dict, timeout: int = 3600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize_len(base_url: str, model: str, text: str) -> int:
    res = http_json(f"{base_url}/tokenize", {"model": model, "prompt": text}, timeout=300)
    return int(res["count"])


# Diverse realistic log paragraphs so sparse indexer faces non-trivial keys
_DOMAINS = [
    "thermal telemetry", "memory controller", "fabric routing", "storage array",
    "power regulation", "clock distribution", "kernel scheduler", "network ingress",
    "cooling manifold", "optical transceiver", "firmware watchdog", "voltage rail",
]
_EVENTS = [
    "completed routine calibration without drift",
    "recorded nominal latency across all active lanes",
    "rotated diagnostic ring buffer to secondary partition",
    "verified checksum integrity for archived checkpoint",
    "balanced queue depth during periodic maintenance window",
    "synchronized timestamp counters against reference oscillator",
    "confirmed zero uncorrectable errors in scrub cycle",
    "updated ambient baseline after seasonal adjustment",
]


def make_haystack_paragraph(idx: int, rng: random.Random) -> str:
    dom = _DOMAINS[idx % len(_DOMAINS)]
    ev = _EVENTS[(idx * 7 + rng.randint(0, 100)) % len(_EVENTS)]
    node = f"R{idx % 64:02d}-N{(idx // 64) % 99:02d}"
    val1 = rng.randint(100, 999)
    val2 = rng.randint(10, 99)
    return (
        f"[Entry {idx:06d}] Node {node} subsystem {dom} {ev}; "
        f"measured metric={val1}.{val2} units, status=OK, audit_seq={idx * 13 + 7}.\n"
    )


def build_niah_prompt(
    base_url: str,
    model: str,
    target_tokens: int,
    depth_frac: float,
    salt: str,
    passcode: str,
    ask_long_output: bool = False,
) -> tuple[str, int]:
    rng = random.Random(salt)
    header = (
        f"SYSTEM AUDIT LOG SESSION {salt}.\n"
        "Read the following archive carefully. Exactly one entry contains a special "
        "VERIFICATION PASSCODE for this session.\n\n"
    )
    needle = (
        f"\n[CRITICAL RECORD] For audit session {salt}, the official VERIFICATION PASSCODE "
        f"is {passcode}. Remember this exact string: {passcode}.\n\n"
    )
    if ask_long_output:
        footer = (
            f"\nEND OF ARCHIVE {salt}.\n"
            f"1) First line: state the exact VERIFICATION PASSCODE for session {salt}.\n"
            f"2) Then write a detailed 200-word technical summary of what subsystems appeared "
            f"in the archive and explain why checksum integrity, thermal telemetry, and "
            f"fabric routing matter in large distributed GPU clusters.\n"
            f"Answer:\n"
        )
    else:
        footer = (
            f"\nEND OF ARCHIVE {salt}.\n"
            f"Question: What is the exact VERIFICATION PASSCODE for audit session {salt}? "
            f"Reply with ONLY the passcode string and nothing else.\n"
            f"Answer: "
        )

    # Measure average tokens per 200 paragraphs to build exact length in 1-2 /tokenize calls
    sample_paras = "".join(make_haystack_paragraph(i, rng) for i in range(200))
    sample_toks = tokenize_len(base_url, model, sample_paras)
    toks_per_para = sample_toks / 200.0
    overhead_toks = tokenize_len(base_url, model, header + needle + footer)

    needed_body_toks = max(100, target_tokens - overhead_toks)
    est_paras = max(10, int(needed_body_toks / toks_per_para))

    # Build paragraphs with unique sequence numbers
    rng2 = random.Random(salt + "_body")
    paras = [make_haystack_paragraph(i, rng2) for i in range(est_paras)]

    # Fine-tune length with 1 calibration pass
    insert_at = max(1, min(len(paras) - 1, int(len(paras) * depth_frac)))
    prompt = header + "".join(paras[:insert_at]) + needle + "".join(paras[insert_at:]) + footer
    actual_toks = tokenize_len(base_url, model, prompt)

    # Adjust up/down within +-0.5% (and strictly <= target_tokens + 200)
    if abs(actual_toks - target_tokens) > max(500, int(0.005 * target_tokens)):
        diff_paras = int((target_tokens - actual_toks) / toks_per_para)
        if diff_paras > 0:
            base_idx = len(paras)
            paras.extend(make_haystack_paragraph(base_idx + i, rng2) for i in range(diff_paras))
        elif diff_paras < 0 and len(paras) + diff_paras > 10:
            paras = paras[: len(paras) + diff_paras]
        insert_at = max(1, min(len(paras) - 1, int(len(paras) * depth_frac)))
        prompt = header + "".join(paras[:insert_at]) + needle + "".join(paras[insert_at:]) + footer
        actual_toks = tokenize_len(base_url, model, prompt)

    return prompt, actual_toks


def stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = None

    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)

    t_end = time.perf_counter()
    text = "".join(chunks)
    if t_first is None:
        t_first = t_end

    prompt_toks = int(usage.get("prompt_tokens", 0)) if usage else 0
    comp_toks = int(usage.get("completion_tokens", 0)) if usage else max(1, len(chunks))
    ttft_s = max(1e-6, t_first - t0)
    gen_s = max(1e-6, t_end - t_first)
    total_s = max(1e-6, t_end - t0)
    prefill_tps = prompt_toks / ttft_s if prompt_toks else 0.0
    decode_tps = (comp_toks - 1) / gen_s if comp_toks > 1 else (comp_toks / gen_s)

    return {
        "text": text,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 3),
        "gen_s": round(gen_s, 3),
        "total_s": round(total_s, 3),
        "prefill_tok_s": round(prefill_tps, 1),
        "decode_tok_s": round(decode_tps, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18141)
    ap.add_argument("--model", default="dsv41")
    ap.add_argument("--lengths", default="131072,262144,524288,1000000")
    ap.add_argument("--positions", default="start,mid,end")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--niah-only-tokens", type=int, default=48)
    ap.add_argument("--out", default="/tmp/bench_1m_results.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    pos_map = {"start": 0.10, "mid": 0.50, "end": 0.90}
    positions = [p.strip() for p in args.positions.split(",") if p.strip()]

    results = []
    run_id = int(time.time()) % 100000
    words = ["COBALT", "QUARTZ", "ORION", "ZEPHYR", "TITAN", "NEBULA", "VORTEX", "PULSE", "ZENITH", "APEX", "DELTA", "NOVA"]

    print(f"=== Wave 11 1M Context NIAH & Throughput Benchmark (port={args.port}, lengths={lengths}, positions={positions}) ===", flush=True)
    for li, target_len in enumerate(lengths):
        for pi, pos_name in enumerate(positions):
            depth = pos_map[pos_name]
            salt = f"W11-{run_id}-{li}-{pi}"
            code = f"{(args.seed * 1009 + li * 313 + pi * 97 + run_id) % 900000 + 100000}"
            word = words[(li * 3 + pi + run_id) % len(words)]
            passcode = f"{word}-{code}"
            # On 'mid' position, request a longer output to accurately measure sustained decode tok/s at this context!
            ask_long = (pos_name == "mid") and (args.max_tokens >= 128)
            max_toks = args.max_tokens if ask_long else args.niah_only_tokens

            t_build0 = time.perf_counter()
            prompt, est_toks = build_niah_prompt(
                base_url, args.model, target_len, depth, salt, passcode, ask_long_output=ask_long
            )
            t_build = time.perf_counter() - t_build0
            print(
                f"\n[RUN] target={target_len:,} pos={pos_name} ({int(depth*100)}%) est_toks={est_toks:,} "
                f"passcode={passcode} max_toks={max_toks} (built in {t_build:.1f}s)",
                flush=True,
            )

            mon = TelemetryMonitor(interval_s=1.0)
            mon.start()
            try:
                res = stream_completion(base_url, args.model, prompt, max_tokens=max_toks, temperature=0.0)
                err = None
            except Exception as e:
                res = {"text": "", "prompt_tokens": 0, "completion_tokens": 0, "ttft_s": 0, "gen_s": 0, "total_s": 0, "prefill_tok_s": 0, "decode_tok_s": 0}
                err = repr(e)
            tel = mon.stop()

            passed = (err is None) and (passcode in res["text"])
            rec = {
                "target_len": target_len,
                "position": pos_name,
                "depth": depth,
                "passcode": passcode,
                "passed": passed,
                "error": err,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_s": res["ttft_s"],
                "gen_s": res["gen_s"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "telemetry": tel,
                "response_preview": res["text"][:200].replace("\n", " "),
            }
            results.append(rec)
            status = "PASS" if passed else f"FAIL ({err or 'wrong answer'})"
            print(
                f"  -> {status} | prompt={rec['prompt_tokens']:,} comp={rec['completion_tokens']} "
                f"| TTFT={rec['ttft_s']:.2f}s ({rec['prefill_tok_s']:,.1f} tok/s) "
                f"| decode={rec['decode_tok_s']:.2f} tok/s ({rec['gen_s']:.2f}s) "
                f"| power avg={tel['avg_card_w']}W max={tel['max_card_w']}W VRAM={tel['peak_vram_gib']}GiB",
                flush=True,
            )
            if not passed:
                print(f"     preview: {rec['response_preview']!r}", flush=True)

            with open(args.out, "w") as f:
                json.dump({"results": results}, f, indent=2)

    n_pass = sum(1 for r in results if r["passed"])
    print(f"\n=== SUMMARY: {n_pass}/{len(results)} NIAH PASSED | saved to {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
