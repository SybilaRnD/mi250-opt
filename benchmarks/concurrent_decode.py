"""Fixed-token, distinct-prompt C1–C16 waves with per-stream and server rates."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import re
import runpy
import statistics
import sys
import threading
from time import perf_counter
from urllib.request import urlopen

from bench import BASE, request, spec_totals, tokenize


TASKS = (
    "Write a complete Rust program merging sorted UTF-8 files with bounded memory. Include unit tests.",
    "Implement a half-open interval map in Python with typed updates and a short example.",
    "Write an incremental CSV reader in Python with validation, rolling aggregation and tests.",
    "Implement a Go handler that validates and stores webhook delivery receipts in SQLite.",
    "Implement a Rust LRU cache with expiration, monotonic timestamps and tests.",
    "Write JavaScript that streams JSON Lines with timeout, abort and invalid record handling.",
    "Write a Python streaming JSON Lines CLI including rate limiting and a unit test.",
    "Implement a small Go bounded worker pool with context cancellation and two unit tests.",
    "Implement a C# file deduplicator with incremental hashing, memory limits and tests.",
    "Write SQL for weekly user retention with rolling cohorts and a small test fixture.",
    "Write Swift code for a paginated API reader, with cancelable requests and decoding tests.",
    "Implement a Python parser for timestamped logs, maintaining per-category latency statistics.",
    "Write a Go implementation of a fast CSV join with duplicate-key handling and tests.",
    "Write Rust code to merge overlapping IP ranges without allocating all addresses.",
    "Implement a TypeScript decimal-money formatter with test cases in several locales.",
    "Write a Python route matcher with named segments, wildcard segments and edge case tests.",
)


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def run_wave(prompts, outputs, expect=None):
    counters = spec_totals() if expect is None else {}
    start_gate = threading.Barrier(len(prompts) + 1)
    done = threading.Event()
    occupancy = []

    def monitor():
        while not done.is_set():
            with urlopen(BASE + "/metrics", timeout=10) as response:
                for row in response.read().decode().splitlines():
                    if row.startswith("vllm:num_requests_running{"):
                        occupancy.append(int(float(row.rsplit(None, 1)[-1])))
            done.wait(0.3)

    def stream(prompt):
        start_gate.wait()
        started = perf_counter()
        payloads = []
        answer = []
        token_ids = []
        usage = None
        finished = None
        with request("/v1/completions", {"prompt": prompt, "max_tokens": outputs,
                     "ignore_eos": expect is None, "temperature": 0, "return_token_ids": True,
                     "stream": True, "stream_options": {"include_usage": True}}) as response:
            for line in response:
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                for choice in event.get("choices", ()):
                    new_ids = choice.get("token_ids") or []
                    if new_ids:
                        payloads.append((perf_counter(), len(new_ids)))
                        token_ids.extend(new_ids)
                    answer.append(choice.get("text", ""))
                if event.get("usage"):
                    usage = event["usage"]
                    finished = perf_counter()
        if not payloads or usage is None or finished is None:
            raise RuntimeError(f"Missing SSE tokens or usage: {usage}")
        return started, finished, payloads, usage, "".join(answer), token_ids

    with ThreadPoolExecutor(max_workers=len(prompts) + 1) as pool:
        watcher = pool.submit(monitor)
        futures = [pool.submit(stream, p) for p in prompts]
        start_gate.wait()
        try:
            records = [future.result() for future in futures]
        finally:
            done.set()
        watcher.result()

    if expect is not None:
        for expected, row in zip(expect, records, strict=True):
            if not re.search(expected, row[4]):
                raise ValueError(f"Batch correctness probe expected {expected}, received {row[4]!r}")
        return {"case": "batch_quality", "clients": len(prompts), "passed": len(prompts), "peak_running": max(occupancy, default=0)}

    throughputs, ttft, input_sizes, evidence = [], [], [], []
    for started, finished, payloads, usage, _, ids in records:
        first_time, first_size = payloads[0]
        produced = usage["completion_tokens"]
        if produced != outputs:
            raise ValueError(f"Expected {outputs} output tokens, got {produced}")
        ttft.append((first_time - started) * 1000)
        throughputs.append((produced - first_size) / (finished - first_time))
        input_sizes.append(usage["prompt_tokens"])
        evidence.append(hashlib.sha256(json.dumps(ids).encode()).hexdigest())

    shared_start = max(row[2][0][0] for row in records)
    shared_end = min(row[1] for row in records)
    overlapped = sum(count for row in records for stamp, count in row[2] if shared_start < stamp <= shared_end)
    duration = max(row[1] for row in records) - min(row[0] for row in records)
    speculative = {key.split("{", 1)[0]: value - counters.get(key, 0.0)
                   for key, value in spec_totals().items() if "per_pos" not in key}
    return {
        "clients": len(prompts), "peak_running": max(occupancy, default=0), "output_per_client": outputs,
        "input_min": min(input_sizes), "input_max": max(input_sizes),
        "request_decode_tps_p50": round(statistics.median(throughputs), 2),
        "request_decode_tps_p10": round(percentile(throughputs, 0.1), 2),
        "ttft_ms_p50": round(statistics.median(ttft), 1), "ttft_ms_p95": round(percentile(ttft, 0.95), 1),
        "server_e2e_tps": round(len(records) * outputs / duration, 2),
        "all_active_decode_tps": round(overlapped / (shared_end - shared_start), 2) if shared_end > shared_start else None,
        "all_active_seconds": round(max(0.0, shared_end - shared_start), 3),
        "per_client_decode_tps": [round(x, 2) for x in throughputs], "token_sequence_sha256": evidence,
        "speculative_counters": speculative,
    }


def main():
    encode = runpy.run_path("/model/encoding/encoding.py")["encode_messages"]

    def chat(content):
        return tokenize(encode([{"role": "user", "content": content}], thinking_mode="chat"))

    mode = sys.argv[1] if len(sys.argv) > 1 else "matrix"
    appendix = [
        "".join(f"# {i}: observed reading {i * (slot + 3)} in fixture {slot}, output is validated.\n" for i in range(20))
        + f"\nImplement this as task_{slot}. {task} Return source code only."
        for slot, task in enumerate(TASKS * 2)
    ]
    short = [chat(prompt) for prompt in appendix]
    if mode == "queued":
        print(json.dumps({"case": "baseline_queue", **run_wave(short[:4], 96)}), flush=True)
        return

    expected = [rf"\[\s*{i + 1}\s*,\s*{i + 3}\s*\]" for i in range(16)]
    checks = [chat(f"What does Python print? Reply only with the list. print([v+1 for v in [{i}, {i+2}]])")
              for i in range(16)]
    print(json.dumps(run_wave(checks, 24, expect=expected)), flush=True)
    for n in (1, 2, 4, 8, 16):
        run_wave(short[:n], 48)
        for iteration in (1, 2):
            print(json.dumps({"case": "short", "round": iteration, **run_wave(short[:n], 192)}), flush=True)

    longer = [chat("".join(f"# record {i}: expected {i*(slot+2)} after normalizing input in task {slot}\n"
                          for i in range(225)) + prompt) for slot, prompt in enumerate(appendix[:16])]
    for n in (1, 16):
        print(json.dumps({"case": "long", **run_wave(longer[:n], 96)}), flush=True)
    print(json.dumps({"case": "queue_short", **run_wave(short, 96)}), flush=True)


if __name__ == "__main__":
    main()
