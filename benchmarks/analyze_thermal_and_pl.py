#!/usr/bin/env python3
"""Analyze 1s 8-GCD MI250 thermal CSV (/tmp/wave12/thermal_400w.csv) and compute
safe Power Limit (PL) headroom keeping HBM <= 70 C and junction <= 95 C."""

import csv
import math
import statistics
import sys
from collections import defaultdict


def pct(vals, p):
    if not vals:
        return -1.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/wave12/thermal_400w.csv"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                rows.append({
                    "ts": int(row["ts_unix"]),
                    "iso": row["ts_iso"],
                    "card": row["card"],
                    "edge": float(row["edge_c"]),
                    "junc": float(row["junction_c"]),
                    "mem": float(row["mem_c"]),
                    "pwr": float(row["power_w"]),
                    "cap": float(row["cap_w"]),
                    "sclk": int(row["sclk_mhz"]) if row["sclk_mhz"].isdigit() else -1,
                    "mclk": int(row["mclk_mhz"]) if row["mclk_mhz"].isdigit() else -1,
                })
            except Exception:
                continue

    if not rows:
        print("NO ROWS")
        return

    t0, t1 = rows[0]["ts"], rows[-1]["ts"]
    print(f"Samples: {len(rows)} ({(t1 - t0) / 60.0:.1f} min, {rows[0]['iso']} -> {rows[-1]['iso']})")

    # Group by timestamp to identify load regimes (idle <160W, decode 180-365W, prefill/cap >=375W)
    by_ts = defaultdict(list)
    for x in rows:
        by_ts[x["ts"]].append(x)

    regimes = defaultdict(list)
    card_stats = defaultdict(lambda: {"edge": [], "junc": [], "mem": [], "pwr": [], "sclk": []})
    card_prefill = defaultdict(lambda: {"edge": [], "junc": [], "mem": [], "pwr": [], "sclk": []})
    card_decode = defaultdict(lambda: {"edge": [], "junc": [], "mem": [], "pwr": [], "sclk": []})
    card_idle = defaultdict(lambda: {"edge": [], "junc": [], "mem": [], "pwr": [], "sclk": []})

    for ts, items in sorted(by_ts.items()):
        pwrs = [x["pwr"] for x in items if x["pwr"] > 0]
        avg_pwr = statistics.mean(pwrs) if pwrs else 0.0
        if avg_pwr >= 375.0:
            reg = "prefill_cap"
        elif avg_pwr >= 180.0:
            reg = "decode_active"
        else:
            reg = "idle"
        regimes[reg].append((ts, avg_pwr, max(x["mem"] for x in items), max(x["junc"] for x in items)))
        for x in items:
            c = x["card"]
            for dst in (card_stats[c],
                        card_prefill[c] if reg == "prefill_cap" else
                        card_decode[c] if reg == "decode_active" else card_idle[c]):
                if x["edge"] >= 0: dst["edge"].append(x["edge"])
                if x["junc"] >= 0: dst["junc"].append(x["junc"])
                if x["mem"] >= 0: dst["mem"].append(x["mem"])
                if x["pwr"] > 0: dst["pwr"].append(x["pwr"])
                if x["sclk"] > 0: dst["sclk"].append(x["sclk"])

    print("\n=== REGIME SUMMARY ===")
    for reg in ("idle", "decode_active", "prefill_cap"):
        arr = regimes[reg]
        if not arr:
            print(f"  {reg:14s}: 0 s")
            continue
        pwrs = [a[1] for a in arr]
        mems = [a[2] for a in arr]
        juncs = [a[3] for a in arr]
        print(
            f"  {reg:14s}: {len(arr):4d}s | pwr mean={statistics.mean(pwrs):.1f}W max={max(pwrs):.1f}W "
            f"| max_HBM p95={pct(mems,95):.1f}C peak={max(mems):.1f}C "
            f"| max_JUNC p95={pct(juncs,95):.1f}C peak={max(juncs):.1f}C"
        )

    print("\n=== PER-GCD PEAK & P95 (OVERALL / PREFILL_CAP / IDLE) ===")
    print(f"{'card':6s} | {'idle_mem':8s} {'pk_mem':7s} {'pf_mem':7s} | {'idle_jnc':8s} {'pk_jnc':7s} {'pf_jnc':7s} | {'pf_pwr':7s} {'pf_sclk':7s}")
    hottest_mem_idle = 0.0
    hottest_mem_pk = 0.0
    hottest_jnc_idle = 0.0
    hottest_jnc_pk = 0.0
    hottest_card = ""
    for c in [f"card{i}" for i in range(1, 9)]:
        st = card_stats[c]
        pf = card_prefill[c]
        idl = card_idle[c]
        if not st["mem"]:
            continue
        im = statistics.mean(idl["mem"]) if idl["mem"] else min(st["mem"])
        pm = max(st["mem"])
        pfm = max(pf["mem"]) if pf["mem"] else pm
        ij = statistics.mean(idl["junc"]) if idl["junc"] else min(st["junc"])
        pj = max(st["junc"])
        pfj = max(pf["junc"]) if pf["junc"] else pj
        pfp = statistics.mean(pf["pwr"]) if pf["pwr"] else -1.0
        pfs = statistics.mean(pf["sclk"]) if pf["sclk"] else -1.0
        print(f"{c:6s} | {im:7.1f}C {pm:6.1f}C {pfm:6.1f}C | {ij:7.1f}C {pj:6.1f}C {pfj:6.1f}C | {pfp:6.1f}W {pfs:6.0f}M")
        if pm > hottest_mem_pk:
            hottest_mem_pk = pm
            hottest_mem_idle = im
            hottest_card = c
        if pj > hottest_jnc_pk:
            hottest_jnc_pk = pj
            hottest_jnc_idle = ij

    # Linear thermal resistance estimate from idle (~125W) -> 400W sustained prefill
    idle_pwrs = [a[1] for a in regimes["idle"]]
    pf_pwrs = [a[1] for a in regimes["prefill_cap"]]
    p_idle = statistics.mean(idle_pwrs) if idle_pwrs else 125.0
    p_pf = statistics.mean(pf_pwrs) if pf_pwrs else 399.0
    dp = max(50.0, p_pf - p_idle)
    dt_mem = max(1.0, hottest_mem_pk - hottest_mem_idle)
    dt_jnc = max(1.0, hottest_jnc_pk - hottest_jnc_idle)
    r_mem = dt_mem / dp       # C per W on hottest HBM stack
    r_jnc = dt_jnc / dp       # C per W on hottest junction

    print("\n=== THERMAL RESISTANCE & SAFE PL PROJECTION ===")
    print(f"Hottest HBM GCD: {hottest_card} (idle {hottest_mem_idle:.1f}C -> peak {hottest_mem_pk:.1f}C across dP={dp:.1f}W => R_th_mem ~ {r_mem:.4f} C/W)")
    print(f"Hottest Junction: idle {hottest_jnc_idle:.1f}C -> peak {hottest_jnc_pk:.1f}C => R_th_junc ~ {r_jnc:.4f} C/W")
    for target_mem in (66.0, 68.0, 70.0):
        pl_est = p_pf + (target_mem - hottest_mem_pk) / r_mem
        pl_clamped = min(560.0, max(350.0, pl_est))
        jnc_est = hottest_jnc_pk + (pl_clamped - p_pf) * r_jnc
        print(f"  Target HBM <= {target_mem:4.1f}C -> Est PL ~ {pl_clamped:5.0f}W (est peak junction ~ {jnc_est:.1f}C)")


if __name__ == "__main__":
    main()
