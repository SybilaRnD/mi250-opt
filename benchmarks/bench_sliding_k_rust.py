#!/usr/bin/env python3
"""Wave 16 Live 4-Scenario Nonlinear Sliding-K Benchmark (B=1 T=0, B=1 T=1, B=4 T=1, B=8 T=1).

Runs cleanly on rack (safe under nohup) against 127.0.0.1:18141 using live hot-reload
of sliding_k_cfg.json. Tests mixed Russian prose + Rust Task Tracker code workload.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:18141"
CFG_PATH = Path(os.environ.get("SLIDING_K_CFG", "./sliding_k_cfg.json"))
OUT_JSON = Path("/tmp/w15/bench_sliding_k_v2_results.json")

PROMPT_TEMPLATE = """[Session {salt}]
Спроектируй и напиши полноценный CLI/JSON таск-трекер на Rust (std + serde).
1. Коротко на русском опиши архитектуру (Task/Status/Priority, атомарное хранилище, фильтры, ошибки).
2. Напиши чистый компилируемый код Rust (`Cargo.toml`, `src/model.rs`, `src/storage.rs`, `src/main.rs`) с командами add/list/done/delete/search и 3 unit-тестами.
3. Кратко опиши узкие места на 100k задач и как их оптимизировать."""

# Silicon-measured MI250 Wave 10/12 base cost tables (ms)
W12_COSTS = {
    "cost_b1": {"2": 12.85, "3": 13.61, "5": 15.05, "7": 16.15, "10": 17.85},
    "cost_b2": {"2": 14.10, "3": 15.20, "5": 17.60, "7": 19.85},
    "cost_b4": {"2": 17.40, "3": 18.80, "5": 21.70, "7": 24.60},
    "cost_b8": {"2": 20.50, "3": 22.00, "5": 24.95, "7": 27.89},
    "cost_b16": {"2": 38.00, "3": 43.20, "5": 52.40, "7": 61.51},
}

# Nonlinear knee cost table: keeps true shallow MI250 slope on K=2..7,
# adds nonlinear DSpark tail-collapse knee on K=10 and steeper B>=4 MoE saturation
NL_KNEE_COSTS = {
    "cost_b1": {"2": 12.85, "3": 13.61, "5": 15.05, "7": 16.15, "10": 19.80},
    "cost_b2": {"2": 14.10, "3": 15.20, "5": 17.60, "7": 20.40},
    "cost_b4": {"2": 17.40, "3": 18.90, "5": 22.20, "7": 26.20},
    "cost_b8": {"2": 20.50, "3": 22.40, "5": 26.50, "7": 31.80},
    "cost_b16": {"2": 38.00, "3": 43.80, "5": 54.50, "7": 66.00},
}


def write_cfg(cfg: dict) -> None:
    CFG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CFG_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg), encoding="utf-8")
    os.replace(tmp, CFG_PATH)
    time.sleep(0.35)


def get_spec_metrics() -> dict:
    with urllib.request.urlopen(BASE + "/metrics", timeout=15) as r:
        txt = r.read().decode("utf-8", errors="replace")
    drafts = draft_toks = acc_toks = running = waiting = 0.0
    per_pos = [0.0] * 10
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        if line.startswith("vllm:spec_decode_num_drafts_total{"):
            drafts += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:spec_decode_num_draft_tokens_total{"):
            draft_toks += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_total{"):
            acc_toks += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            idx = int(line.split('position="', 1)[1].split('"', 1)[0])
            if 0 <= idx < 10:
                per_pos[idx] += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:num_requests_running{"):
            running += float(line.rsplit(" ", 1)[1])
        elif line.startswith("vllm:num_requests_waiting{"):
            waiting += float(line.rsplit(" ", 1)[1])
    return {
        "drafts": drafts, "draft_toks": draft_toks, "acc_toks": acc_toks,
        "per_pos": per_pos, "running": running, "waiting": waiting,
    }


def get_k_hist() -> dict:
    try:
        raw = subprocess.check_output(
            ["docker", "exec", "mi250-dsv41-optv15-offload", "cat", "/tmp/sliding_k_stats.json"],
            text=True, timeout=5,
        )
        return json.loads(raw)
    except Exception:
        return {}


def stream_one(salt: str, temperature: float, max_tokens: int, seed: int | None) -> dict:
    body = {
        "model": "dsv41",
        "messages": [{"role": "user", "content": PROMPT_TEMPLATE.format(salt=salt)}],
        "temperature": temperature,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    usage = {}
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            obj = json.loads(p)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                if (d.get("content") or d.get("reasoning") or d.get("reasoning_content")) and ttft is None:
                    ttft = time.perf_counter() - t0
    e2e = time.perf_counter() - t0
    ctok = int(usage.get("completion_tokens", 0))
    dec_t = max(e2e - (ttft or 0.0), 1e-6)
    return {"ctok": ctok, "ttft": ttft or e2e, "e2e": e2e, "dec_t": dec_t}


class CalibratedNonlinearOnlineTuner:
    """Closed-loop nonlinear tuner anchored to real MI250 silicon costs.

    Uses live Prometheus `per_pos[0..9]` + `running/waiting` batch load to adapt:
    - `pos_decay`: nonlinear fit of observed hazard decay h(j) along pos 0..6
    - `rungs_b1`: enables K=10 ONLY when real tail survival at pos 5..6 justifies the +1.7ms jump
    - `cost_b4/b8/b16`: nonlinear load-aware slope scaling when B >= 4 or queue waiting > 0
    - `p_init` & `gamma`: smooth adaptation to observed p0 (distinguishes T=0 vs T=1 automatically!)
    """

    def __init__(self):
        self.stop_evt = threading.Event()
        self.thread: threading.Thread | None = None
        self.updates = 0

    def start(self) -> None:
        cfg = {
            "mode": "adaptive",
            "gamma": 0.76,
            "pos_decay": 0.960,
            "p_init": 0.78,
            "eps_fail_1": 0.52,
            "eps_fail_2": 0.10,
            "streak_boost": 0.015,
            "rungs_b1": [2, 3, 5, 7, 10],
            "rungs_b2": [2, 3, 5, 7],
            "rungs_b4p": [2, 3, 5, 7],
            **NL_KNEE_COSTS,
            "reset_stats": True,
        }
        write_cfg(cfg)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=3)

    def _loop(self) -> None:
        prev = get_spec_metrics()
        ema_p0 = 0.78
        ema_decay = 0.960
        while not self.stop_evt.wait(0.7):
            try:
                cur = get_spec_metrics()
                dd = cur["drafts"] - prev["drafts"]
                if dd < 15:
                    continue
                dpos = [cur["per_pos"][i] - prev["per_pos"][i] for i in range(10)]
                prev = cur
                p0 = max(0.30, min(0.96, dpos[0] / max(dd, 1.0)))
                ema_p0 = 0.55 * ema_p0 + 0.45 * p0

                # Estimate empirical per-step survival ratio from pos 0 -> pos 4
                ratios = []
                for j in range(1, 5):
                    if dpos[j - 1] >= 10:
                        r = max(0.35, min(0.99, dpos[j] / dpos[j - 1]))
                        ratios.append(r / max(p0, 0.35))
                if ratios:
                    # Geometric mean of relative decay per step
                    obs_decay = max(0.92, min(0.990, (sum(ratios) / len(ratios)) ** 0.35))
                    ema_decay = 0.60 * ema_decay + 0.40 * obs_decay

                # Nonlinear K=10 gate: only allow K=10 when pos5/pos0 survival is strong
                tail_ok = (dpos[4] / max(dpos[0], 1.0)) > 0.42 and ema_p0 > 0.78
                rungs_b1 = [2, 3, 5, 7, 10] if tail_ok else [2, 3, 5, 7]

                # Load-aware nonlinear scaling for B>=4 based on live running + waiting
                running = cur["running"]
                waiting = cur["waiting"]
                # Slightly sharpen slope when batch is congested with heterogeneous reqs
                slope_mult = 1.0 + 0.04 * max(0.0, running - 4.0) + 0.10 * min(4.0, waiting)

                def scale_slope(tbl: dict[str, float]) -> dict[str, float]:
                    base = tbl["2"]
                    return {k: round(base + (v - base) * slope_mult, 2) for k, v in tbl.items()}

                cfg = {
                    "mode": "adaptive",
                    "gamma": round(0.72 + 0.08 * ema_p0, 3),
                    "pos_decay": round(ema_decay, 3),
                    "p_init": round(max(0.62, min(0.86, ema_p0)), 3),
                    "eps_fail_1": 0.52,
                    "eps_fail_2": 0.10,
                    "streak_boost": 0.018 if tail_ok else 0.012,
                    "rungs_b1": rungs_b1,
                    "rungs_b2": [2, 3, 5, 7],
                    "rungs_b4p": [2, 3, 5, 7],
                    "cost_b1": NL_KNEE_COSTS["cost_b1"],
                    "cost_b2": NL_KNEE_COSTS["cost_b2"],
                    "cost_b4": scale_slope(NL_KNEE_COSTS["cost_b4"]),
                    "cost_b8": scale_slope(NL_KNEE_COSTS["cost_b8"]),
                    "cost_b16": scale_slope(NL_KNEE_COSTS["cost_b16"]),
                    "reset_stats": False,
                }
                write_cfg(cfg)
                self.updates += 1
            except Exception:
                pass


def build_cfgs() -> dict[str, dict]:
    cfgs = {}
    for k in (3, 5, 7):
        cfgs[f"fixed_k{k}"] = {
            "mode": "fixed", "fixed_k": k,
            "rungs_b1": [2, 3, 5, 7, 10], "rungs_b2": [2, 3, 5, 7], "rungs_b4p": [2, 3, 5, 7],
            **W12_COSTS, "reset_stats": True,
        }
    cfgs["w12_default"] = {
        "mode": "adaptive", "gamma": 0.78, "pos_decay": 0.985, "p_init": 0.85,
        "eps_fail_1": 0.55, "eps_fail_2": 0.10, "streak_boost": 0.02,
        "rungs_b1": [2, 3, 5, 7, 10], "rungs_b2": [2, 3, 5, 7], "rungs_b4p": [2, 3, 5, 7],
        **W12_COSTS, "reset_stats": True,
    }
    cfgs["nl_cap7"] = {
        "mode": "adaptive", "gamma": 0.74, "pos_decay": 0.965, "p_init": 0.76,
        "eps_fail_1": 0.55, "eps_fail_2": 0.10, "streak_boost": 0.015,
        "rungs_b1": [2, 3, 5, 7], "rungs_b2": [2, 3, 5, 7], "rungs_b4p": [2, 3, 5, 7],
        **W12_COSTS, "reset_stats": True,
    }
    cfgs["nl_knee_k10"] = {
        "mode": "adaptive", "gamma": 0.74, "pos_decay": 0.955, "p_init": 0.76,
        "eps_fail_1": 0.55, "eps_fail_2": 0.10, "streak_boost": 0.015,
        "rungs_b1": [2, 3, 5, 7, 10], "rungs_b2": [2, 3, 5, 7], "rungs_b4p": [2, 3, 5, 7],
        **NL_KNEE_COSTS, "reset_stats": True,
    }
    return cfgs


def run_eval(scenario: str, method: str, cfg: dict | None, batch_size: int, temperature: float, max_tokens: int, seeds: list[int | None]) -> dict:
    tuner = None
    if method == "nl_online_v2":
        tuner = CalibratedNonlinearOnlineTuner()
        tuner.start()
    else:
        assert cfg is not None
        write_cfg(cfg)

    m0 = get_spec_metrics()
    t0 = time.perf_counter()
    runs = []
    try:
        for rep, sd in enumerate(seeds):
            if batch_size == 1:
                runs.append(stream_one(f"{scenario}-{method}-r{rep}-{int(time.time()*1000)}", temperature, max_tokens, sd))
            else:
                ts = int(time.time() * 1000)
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
                    futs = [
                        ex.submit(stream_one, f"{scenario}-{method}-b{b}-{ts}", temperature, max_tokens, (sd + b) if sd is not None else None)
                        for b in range(batch_size)
                    ]
                    runs.extend(f.result() for f in futs)
    finally:
        if tuner is not None:
            tuner.stop()

    wall = time.perf_counter() - t0
    m1 = get_spec_metrics()
    kstat = get_k_hist()

    dd = max(1.0, m1["drafts"] - m0["drafts"])
    dt = max(1.0, m1["draft_toks"] - m0["draft_toks"])
    da = m1["acc_toks"] - m0["acc_toks"]
    mean_k = dt / dd
    acc_pct = 100.0 * da / dt
    tok_per_round = 1.0 + da / dd
    total_ctok = sum(r["ctok"] for r in runs)
    avg_ttft = sum(r["ttft"] for r in runs) / len(runs)
    if batch_size == 1:
        dec_tps = sum(r["ctok"] - 1 for r in runs) / max(sum(r["dec_t"] for r in runs), 1e-6)
        agg_tps = dec_tps
    else:
        dec_wall = max(wall - avg_ttft, 1e-6)
        agg_tps = max(0, total_ctok - batch_size) / dec_wall
        dec_tps = agg_tps / batch_size

    res = {
        "scenario": scenario, "method": method, "batch": batch_size, "temp": temperature,
        "ctok": total_ctok, "dec_tps": round(dec_tps, 1), "agg_tps": round(agg_tps, 1),
        "mean_k": round(mean_k, 2), "acc_pct": round(acc_pct, 1),
        "tok_per_round": round(tok_per_round, 2), "drafts": int(dd),
        "k_hist": kstat.get("k_hist", {}),
        "tuner_updates": tuner.updates if tuner else 0,
    }
    print(
        f"  [{scenario:8s}] {method:12s} | dec={res['dec_tps']:6.1f} | agg={res['agg_tps']:7.1f} tok/s | "
        f"meanK={res['mean_k']:4.2f} | acc={res['acc_pct']:4.1f}% | tok/rnd={res['tok_per_round']:4.2f} | hist={res['k_hist']}",
        flush=True,
    )
    return res


def main() -> None:
    cfgs = build_cfgs()
    methods = ("fixed_k3", "fixed_k5", "fixed_k7", "w12_default", "nl_cap7", "nl_knee_k10", "nl_online_v2")
    results = []

    stream_one(f"w-{int(time.time())}", 0.0, 24, 1)

    print("=== 1. B=1, T=0.0 (Greedy Rust Task Tracker, 1200 tok) ===", flush=True)
    for m in methods:
        results.append(run_eval("B1_T0.0", m, cfgs.get(m), 1, 0.0, 1200, [42]))

    print("\n=== 2. B=1, T=1.0 (Stochastic Team Rust Task Tracker, 2 seeds x 1200 tok) ===", flush=True)
    for m in methods:
        results.append(run_eval("B1_T1.0", m, cfgs.get(m), 1, 1.0, 1200, [101, 202]))

    print("\n=== 3. B=4, T=1.0 (4x Concurrent Rust Task Trackers, 4 x 900 tok) ===", flush=True)
    for m in methods:
        results.append(run_eval("B4_T1.0", m, cfgs.get(m), 4, 1.0, 900, [303]))

    print("\n=== 4. B=8, T=1.0 (8x Heavy Concurrent Rust Task Trackers, 8 x 700 tok) ===", flush=True)
    for m in methods:
        results.append(run_eval("B8_T1.0", m, cfgs.get(m), 8, 1.0, 700, [404]))

    print("\n=== WINNERS BY SCENARIO ===", flush=True)
    for sc in ("B1_T0.0", "B1_T1.0", "B4_T1.0", "B8_T1.0"):
        sub = [r for r in results if r["scenario"] == sc]
        best = max(sub, key=lambda x: x["agg_tps"])
        print(f"  {sc:8s}: {best['method']:12s} -> agg={best['agg_tps']} tok/s (per-req={best['dec_tps']}, meanK={best['mean_k']}, acc={best['acc_pct']}%)", flush=True)

    # Pick overall geometric-mean winner among static adaptive configs and leave it active
    candidates = ("w12_default", "nl_cap7", "nl_knee_k10")
    scores = {}
    for c in candidates:
        vals = [r["agg_tps"] for r in results if r["method"] == c]
        gmean = 1.0
        for v in vals:
            gmean *= max(v, 1.0)
        scores[c] = gmean ** (1.0 / max(len(vals), 1))
    winner = max(scores, key=lambda k: scores[k])
    cfg_win = dict(cfgs[winner])
    cfg_win["reset_stats"] = False
    write_cfg(cfg_win)
    print(f"\n  Adaptive geomean scores: { {k: round(v, 1) for k, v in scores.items()} } -> Left active: {winner}", flush=True)

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("BENCHMARK_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
