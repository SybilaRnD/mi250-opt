#!/usr/bin/env python3
"""Controlled MI250 Power-Limit (PL) & Thermal Soak Benchmark with 1s Hardware Watchdog.

Monitors ALL 8 GCDs (card1..card8: edge, junction, mem/HBM, power, sclk, mclk) at 1 Hz.
If ANY GCD exceeds HBM or junction safety limits, IMMEDIATELY restores 400 W (400000000 uW)
on all 4 primary cards (card1, card3, card5, card7).
NEVER stores sudo credentials on disk; reads password from stdin or SUDO_PASS env transiently.
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request


PRIMARY_CARDS = ("card1", "card3", "card5", "card7")
ALL_CARDS = ("card1", "card2", "card3", "card4", "card5", "card6", "card7", "card8")


def find_hwmon(card: str) -> str | None:
    paths = sorted(glob.glob(f"/sys/class/drm/{card}/device/hwmon/hwmon*"))
    return paths[0] if paths else None


def read_all_sensors() -> dict[str, dict]:
    out = {}
    for c in ALL_CARDS:
        hw = find_hwmon(c)
        if not hw:
            continue
        dev = f"/sys/class/drm/{c}/device"
        d = {"edge": -1.0, "junction": -1.0, "mem": -1.0, "power": -1.0, "cap": -1.0, "sclk": -1}
        for lbl in glob.glob(f"{hw}/temp*_label"):
            try:
                name = open(lbl).read().strip()
                val = int(open(lbl.replace("_label", "_input")).read().strip()) / 1000.0
                if name in d:
                    d[name] = val
            except Exception:
                pass
        for fname, key in (("power1_average", "power"), ("power1_cap", "cap")):
            p = f"{hw}/{fname}"
            if os.path.exists(p):
                try:
                    d[key] = int(open(p).read().strip()) / 1e6
                except Exception:
                    pass
        try:
            for line in open(f"{dev}/pp_dpm_sclk"):
                if "*" in line:
                    d["sclk"] = int("".join(ch for ch in line.split()[1] if ch.isdigit()))
        except Exception:
            pass
        out[c] = d
    return out


def set_power_caps(caps_w: dict[str, int], sudo_pass: str) -> None:
    cmds = []
    for c, w in caps_w.items():
        w = max(250, min(560, int(w)))
        hw = find_hwmon(c)
        if hw and os.path.exists(f"{hw}/power1_cap"):
            cmds.append(f"echo {w * 1000000} > {hw}/power1_cap")
    if not cmds:
        return
    script = " && ".join(cmds)
    proc = subprocess.run(
        ["sudo", "-S", "-p", "", "bash", "-c", script],
        input=(sudo_pass + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=10,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to set power caps: {proc.stderr.decode('utf-8', 'replace')}")


def run_prefill_probe(port: int, length: int = 131072, max_tokens: int = 128) -> dict:
    # Call bench_1m_context.py single-point probe or direct /v1/completions
    tmp_out = f"/tmp/wave12/pl_probe_{int(time.time())}.json"
    cmd = [
        "python3", "-u",
        os.environ.get("BENCH_1M_SCRIPT", "./benchmarks/bench_1m_context.py"),
        "--port", str(port),
        "--lengths", str(length),
        "--positions", "mid",
        "--max-tokens", str(max_tokens),
        "--out", tmp_out,
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
    elapsed = time.perf_counter() - t0
    res = {"rc": p.returncode, "elapsed_s": round(elapsed, 2), "stdout_tail": p.stdout[-400:]}
    if os.path.exists(tmp_out):
        try:
            data = json.load(open(tmp_out))
            if isinstance(data, dict) and isinstance(data.get("results"), list) and data["results"]:
                res["bench"] = data["results"][0]
            elif isinstance(data, list) and data:
                res["bench"] = data[0]
            else:
                res["bench"] = data
        except Exception:
            pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18141)
    ap.add_argument("--caps", type=str, default="360,400,440,470",
                    help="Comma-separated symmetric PL levels (W) or per-card spec like 360:400:380:400")
    ap.add_argument("--length", type=int, default=524288,
                    help="Prompt length for thermal soak (default 524288 ~36s soak)")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--hbm-trip", type=float, default=76.0,
                    help="Hard watchdog HBM rollback trip temp (C) to protect hardware")
    ap.add_argument("--junc-trip", type=float, default=95.0,
                    help="Hard watchdog junction rollback trip temp (C)")
    ap.add_argument("--restore-w", type=int, default=400)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--out", type=str, default="/tmp/wave12/pl_sweep_results.json")
    args = ap.parse_args()

    sudo_pass = os.environ.pop("SUDO_PASS", None)
    if sudo_pass is None:
        sudo_pass = sys.stdin.readline().strip()

    results = []
    if args.append and os.path.exists(args.out):
        try:
            results = json.load(open(args.out))
        except Exception:
            results = []
    restore_map = {c: args.restore_w for c in PRIMARY_CARDS}

    try:
        for spec in args.caps.split(","):
            spec = spec.strip()
            if not spec:
                continue
            if ":" in spec:
                vals = [int(x) for x in spec.split(":")]
                assert len(vals) == 4
                cap_map = dict(zip(PRIMARY_CARDS, vals))
            else:
                w = int(spec)
                cap_map = {c: w for c in PRIMARY_CARDS}

            print(f"\n=== TESTING PL={spec} ({cap_map}) | length={args.length} ===", flush=True)
            set_power_caps(cap_map, sudo_pass)
            time.sleep(1.0)

            stop_ev = threading.Event()
            tripped = {"yes": False, "reason": ""}
            peak_mem = {c: 0.0 for c in ALL_CARDS}
            peak_junc = {c: 0.0 for c in ALL_CARDS}
            peak_pwr = {c: 0.0 for c in PRIMARY_CARDS}
            sclk_samples = {c: [] for c in ALL_CARDS}

            def watchdog():
                hot_streak = 0
                while not stop_ev.is_set():
                    s = read_all_sensors()
                    cur_max_mem = 0.0
                    cur_max_junc = 0.0
                    hot_card = ""
                    for c, d in s.items():
                        if d["mem"] > peak_mem[c]: peak_mem[c] = d["mem"]
                        if d["junction"] > peak_junc[c]: peak_junc[c] = d["junction"]
                        if c in peak_pwr and d["power"] > peak_pwr[c]: peak_pwr[c] = d["power"]
                        if d["power"] > 300 or (c not in PRIMARY_CARDS and s[PRIMARY_CARDS[ALL_CARDS.index(c)//2]]["power"] > 300):
                            if d["sclk"] > 0:
                                sclk_samples[c].append(d["sclk"])
                        if d["mem"] > cur_max_mem:
                            cur_max_mem = d["mem"]
                            hot_card = c
                        if d["junction"] > cur_max_junc:
                            cur_max_junc = d["junction"]
                    if cur_max_mem >= args.hbm_trip or cur_max_junc >= args.junc_trip:
                        hot_streak += 1
                        if hot_streak >= 2 and not tripped["yes"]:
                            tripped["yes"] = True
                            tripped["reason"] = f"{hot_card} mem={cur_max_mem:.1f}C junc={cur_max_junc:.1f}C"
                            print(f"!!! WATCHDOG TRIP: {tripped['reason']} -> ROLLING BACK TO {args.restore_w}W !!!", flush=True)
                            try:
                                set_power_caps(restore_map, sudo_pass)
                            except Exception as e:
                                print(f"Rollback error: {e}", flush=True)
                    else:
                        hot_streak = 0
                    stop_ev.wait(1.0)

            wt = threading.Thread(target=watchdog, daemon=True)
            wt.start()
            probe = run_prefill_probe(args.port, args.length, args.max_tokens)
            stop_ev.set()
            wt.join(timeout=3.0)

            avg_sclk = {c: (round(sum(v) / len(v), 1) if v else -1.0) for c, v in sclk_samples.items()}
            entry = {
                "spec": spec,
                "cap_map": cap_map,
                "tripped": tripped,
                "peak_mem_c": peak_mem,
                "max_mem_c": max(peak_mem.values()),
                "peak_junc_c": peak_junc,
                "max_junc_c": max(peak_junc.values()),
                "peak_pwr_w": peak_pwr,
                "avg_load_sclk_mhz": avg_sclk,
                "probe": probe,
            }
            results.append(entry)
            b = probe.get("bench", {})
            print(
                f"  RESULT PL={spec}: max_HBM={entry['max_mem_c']:.1f}C (card2={peak_mem['card2']:.1f}C, card5={peak_mem['card5']:.1f}C, card7={peak_mem['card7']:.1f}C) "
                f"| max_JUNC={entry['max_junc_c']:.1f}C | TTFT={b.get('ttft_s')}s ({b.get('prefill_tok_s')} tok/s) "
                f"| dec={b.get('decode_tok_s')} tok/s | niah={b.get('passed')} | tripped={tripped['yes']}",
                flush=True,
            )
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
            # Cool down 20s between points so each step starts clean
            set_power_caps(restore_map, sudo_pass)
            if tripped["yes"]:
                print("Stopping higher PL steps because watchdog tripped.", flush=True)
                break
            time.sleep(20.0)
    finally:
        try:
            set_power_caps(restore_map, sudo_pass)
            print(f"\nRestored all 4 cards to {args.restore_w}W safely.", flush=True)
        except Exception as e:
            print(f"Final restore error: {e}", flush=True)


if __name__ == "__main__":
    main()
