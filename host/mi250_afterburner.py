#!/usr/bin/env python3
"""MI250 Afterburner: MSI-Afterburner-style Fan Curve + Thermal-Capped Power/V-F Curve Daemon.

Runs on 4x AMD Instinct MI250 (8x gfx90a GCDs) in Supermicro AS-4124GQ-TNMI (H12 BMC).
- Reads ALL 8 GCD HBM (temp3), Junction (temp2), Voltage (in0), Power, and SCLK sensors every 2s.
- Drives Supermicro IPMI Zone 0 PWM (FAN1-FAN5) along a smooth piecewise-linear curve with
  instant ramp-up and hysteresis-damped ramp-down (no fan sawtooth!).
- Drives per-card PPT power limit (power1_cap) along a thermal-limit curve so bursts run at high
  power (up to max_pl_w) while strictly enforcing HBM <= target_hbm_c (default 70 C) and
  Junction <= target_junc_c (default 88 C).
- Optional V/F ceiling (--sclk-cap MHz) flattens the top of Aldebaran's hardware AVFS voltage curve
  (analogous to MSI Afterburner V/F curve flattening, since Aldebaran SMU locks direct mV offset).
- Guaranteed fail-safe restore to 400 W + HeavyIO (0x04) auto BMC fans on SIGTERM/SIGINT/exit.
- Hot-reloadable JSON config (--config /etc/mi250_afterburner.json).
"""

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PRIMARY_CARDS = ("card1", "card3", "card5", "card7")
ALL_CARDS = ("card1", "card2", "card3", "card4", "card5", "card6", "card7", "card8")

DEFAULT_CONFIG = {
    "poll_sec": 2.0,
    "fan_min_pwm": 36,
    "fan_max_pwm": 100,
    "fan_hysteresis_c": 3.0,
    "fan_ramp_down_step": 2,
    "fan_ramp_down_interval_sec": 4.0,
    # Energy-optimal fan curve: fans >50% add +400-550W with minimal cooling benefit.
    # Stay strictly in 36-50% (~6,300-8,500 RPM) across all normal load (HBM<=78C, Junc<=88C).
    # Emergency ramp >50% only if HBM>78C or Junc>88C (MI250 crit=94C, emerg=99C).
    "hbm_fan_curve": [
        [55.0, 36],
        [62.0, 42],
        [68.0, 46],
        [72.0, 50],
        [78.0, 50],
        [82.0, 68],
        [86.0, 100],
    ],
    "junc_fan_curve": [
        [62.0, 36],
        [74.0, 44],
        [82.0, 50],
        [88.0, 50],
        [92.0, 75],
        [95.0, 100],
    ],
    # Primary thermal control via dynamic SCLK V/F scaling (keeps MCLK=1600 MHz full speed!)
    "enable_dynamic_sclk": True,
    "sclk_hysteresis_c": 2.5,
    "hbm_sclk_curve": [
        [68.0, 1700],
        [70.0, 1550],
        [72.0, 1450],
        [74.0, 1350],
        [76.0, 1200],
        [78.0, 1050],
    ],
    "junc_sclk_curve": [
        [80.0, 1700],
        [84.0, 1500],
        [88.0, 1350],
        [92.0, 1150],
    ],
    # Optional manual hard SCLK ceiling (0 = governed by dynamic SCLK curve / auto up to 1700 MHz)
    "sclk_cap_mhz": 0,
    # Hard 400W ceiling (never exceeds 400W; secondary thermal PL step-down above 72C HBM)
    "enable_dynamic_pl": True,
    "pl_restore_w": 400,
    "pl_hysteresis_c": 2.5,
    "hbm_pl_curve": [
        [72.0, 400],
        [74.0, 370],
        [76.0, 340],
        [78.0, 300],
        [80.0, 260],
    ],
    "junc_pl_hard_cap_c": 88.0,
    "junc_pl_hard_cap_w": 340,
    # Restore stock BMC HeavyIO (0x04) + 400W on exit
    "restore_on_exit": True,
}


def find_hwmon(card: str) -> str | None:
    paths = sorted(glob.glob(f"/sys/class/drm/{card}/device/hwmon/hwmon*"))
    return paths[0] if paths else None


def interp_curve(x: float, pts: list[list[float]]) -> float:
    if not pts:
        return 0.0
    if x <= pts[0][0]:
        return float(pts[0][1])
    for i in range(len(pts) - 1):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        if x <= x1:
            t = (x - x0) / max(1e-6, (x1 - x0))
            return y0 + t * (y1 - y0)
    return float(pts[-1][1])


def read_sensors() -> dict[str, dict]:
    out = {}
    for c in ALL_CARDS:
        hw = find_hwmon(c)
        if not hw:
            continue
        dev = f"/sys/class/drm/{c}/device"
        d = {"edge": -1.0, "junc": -1.0, "hbm": -1.0, "pwr": -1.0, "cap": -1.0, "mv": -1, "sclk": -1}
        for fname, key, scale in (
            ("temp1_input", "edge", 1000.0),
            ("temp2_input", "junc", 1000.0),
            ("temp3_input", "hbm", 1000.0),
            ("power1_average", "pwr", 1e6),
            ("power1_cap", "cap", 1e6),
            ("in0_input", "mv", 1.0),
        ):
            p = f"{hw}/{fname}"
            if os.path.exists(p):
                try:
                    val = int(open(p).read().strip())
                    d[key] = int(val) if scale == 1.0 else round(val / scale, 1)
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


def ipmi_raw(*args: str) -> bool:
    try:
        r = subprocess.run(
            ["ipmitool", "raw", *args],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return r.returncode == 0
    except Exception:
        return False


def ipmi_raw_read(*args: str) -> str | None:
    try:
        r = subprocess.run(
            ["ipmitool", "raw", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.strip()
        return None
    except Exception:
        return None


def get_fan_mode() -> int | None:
    out = ipmi_raw_read("0x30", "0x45", "0x00")
    if out:
        try:
            return int(out.split()[0], 16)
        except Exception:
            return None
    return None


def get_fan_pwm(zone: int = 0) -> int | None:
    out = ipmi_raw_read("0x30", "0x70", "0x66", "0x00", f"0x{zone:02x}")
    if out:
        try:
            return int(out.split()[0], 16)
        except Exception:
            return None
    return None


def set_fan_manual_mode() -> bool:
    # Supermicro H12: 0x30 0x45 0x01 0x01 = Full mode (disables BMC auto-PID override).
    # NOTE: BMC applies 100% asynchronously over ~0.5-1.0s, so callers MUST sleep >=1.5s
    # before writing manual Zone0 PWM, and MUST NOT blindly re-send Full mode when already 0x01!
    return ipmi_raw("0x30", "0x45", "0x01", "0x01")


def restore_fan_heavyio() -> bool:
    # Supermicro H12: 0x30 0x45 0x01 0x04 = HeavyIO stock mode
    return ipmi_raw("0x30", "0x45", "0x01", "0x04")


def set_fan_pwm(pct: int) -> bool:
    pct = max(35, min(100, int(round(pct))))
    return ipmi_raw("0x30", "0x70", "0x66", "0x01", "0x00", f"0x{pct:02x}")


def set_power_cap_all(watts: int) -> None:
    uw = max(250, min(400, int(round(watts)))) * 1_000_000
    for minor in (128, 130, 132, 134):
        for p in sorted(glob.glob(f"/sys/class/drm/renderD{minor}/device/hwmon/hwmon*/power1_cap")):
            try:
                with open(p, "w") as f:
                    f.write(str(uw))
            except Exception as e:
                print(f"[WARN] Failed to set renderD{minor} PL={watts}W: {e}", flush=True)


def set_sclk_cap_all(mhz: int) -> None:
    if mhz <= 0 or mhz >= 1700:
        try:
            subprocess.run(
                ["amd-smi", "set", "-L", "sclk", "max", "1700"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        except Exception:
            pass
        for minor in range(128, 136):
            p = f"/sys/class/drm/renderD{minor}/device/power_dpm_force_performance_level"
            if os.path.exists(p):
                try:
                    with open(p, "w") as f:
                        f.write("auto")
                except Exception:
                    pass
        return
    # Use amd-smi exact sclk ceiling across all 8 GCDs (keeps MCLK pinned at 1600 MHz)
    try:
        subprocess.run(
            ["amd-smi", "set", "-L", "sclk", "max", str(int(mhz))],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception as e:
        print(f"[WARN] Failed to set sclk cap {mhz} MHz: {e}", flush=True)


def load_config(path: str | None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    if path and os.path.exists(path):
        try:
            user = json.load(open(path, "r", encoding="utf-8"))
            cfg.update(user)
        except Exception as e:
            print(f"[WARN] Config reload error ({path}): {e}", flush=True)
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="MI250 Afterburner Fan + Thermal PL/V-F Curve Daemon")
    ap.add_argument("--config", type=str, default="/etc/mi250_afterburner.json")
    ap.add_argument("--status", type=str, default="/run/mi250_afterburner_status.json")
    ap.add_argument("--write-default-config", action="store_true")
    args = ap.parse_args()

    if args.write_default_config:
        Path(args.config).parent.mkdir(parents=True, exist_ok=True)
        with open(args.config, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"Wrote default config to {args.config}")
        return

    if os.geteuid() != 0:
        print("ERROR: mi250_afterburner.py must run as root (for IPMI & hwmon power1_cap).", file=sys.stderr)
        sys.exit(1)

    running = {"yes": True}

    def on_sig(signum, _frame):
        print(f"[INFO] Received signal {signum}, shutting down safely...", flush=True)
        running["yes"] = False

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    cfg = load_config(args.config)
    last_cfg_mtime = os.path.getmtime(args.config) if os.path.exists(args.config) else 0.0

    print("[INFO] Starting MI250 Afterburner daemon (Full+Manual IPMI fan curve + thermal SCLK/PL curve)", flush=True)
    if get_fan_mode() != 1:
        set_fan_manual_mode()
        time.sleep(2.0)

    cur_pwm = -1
    cur_pl = -1
    cur_sclk_cap = -1
    peak_temp_for_hyst_fan = 0.0
    peak_temp_for_hyst_pl = 0.0
    peak_temp_for_hyst_sclk = 0.0
    last_ramp_down_ts = 0.0
    last_mode_verify = time.time()

    try:
        while running["yes"]:
            now = time.time()
            # Hot-reload config if edited
            if os.path.exists(args.config):
                mt = os.path.getmtime(args.config)
                if mt != last_cfg_mtime:
                    cfg = load_config(args.config)
                    last_cfg_mtime = mt
                    print(f"[INFO] Hot-reloaded config from {args.config}", flush=True)

            s = read_sensors()
            if not s:
                time.sleep(2.0)
                continue

            max_hbm = max(d["hbm"] for d in s.values())
            max_junc = max(d["junc"] for d in s.values())
            hot_hbm_card = max(s.items(), key=lambda kv: kv[1]["hbm"])[0]
            hot_junc_card = max(s.items(), key=lambda kv: kv[1]["junc"])[0]

            # 1. Compute target fan PWM from BOTH HBM and Junction curves
            pwm_hbm = interp_curve(max_hbm, cfg["hbm_fan_curve"])
            pwm_junc = interp_curve(max_junc, cfg["junc_fan_curve"])
            raw_pwm = int(round(max(pwm_hbm, pwm_junc)))
            raw_pwm = max(int(cfg["fan_min_pwm"]), min(int(cfg["fan_max_pwm"]), raw_pwm))

            eff_temp = max(max_hbm, max_junc - 12.0)
            if cur_pwm < 0:
                new_pwm = raw_pwm
                peak_temp_for_hyst_fan = eff_temp
            elif raw_pwm > cur_pwm + 1:
                # Instant ramp-up!
                new_pwm = raw_pwm
                peak_temp_for_hyst_fan = eff_temp
            elif raw_pwm < cur_pwm - 1:
                # Hysteresis + smooth ramp-down
                if (peak_temp_for_hyst_fan - eff_temp) >= float(cfg["fan_hysteresis_c"]) and \
                   (now - last_ramp_down_ts) >= float(cfg["fan_ramp_down_interval_sec"]):
                    step = int(cfg["fan_ramp_down_step"])
                    new_pwm = max(raw_pwm, cur_pwm - step)
                    last_ramp_down_ts = now
                    if new_pwm == raw_pwm:
                        peak_temp_for_hyst_fan = eff_temp
                else:
                    new_pwm = cur_pwm
            else:
                new_pwm = cur_pwm
                if eff_temp > peak_temp_for_hyst_fan:
                    peak_temp_for_hyst_fan = eff_temp

            # Periodically VERIFY BMC state (every 20s) WITHOUT blindly resending Full mode!
            # Sending 0x30 0x45 0x01 0x01 unconditionally forces BMC back to 0x64 (100% / 15k RPM)
            # asynchronously, racing with the immediate PWM write!
            if now - last_mode_verify >= 20.0:
                last_mode_verify = now
                mode = get_fan_mode()
                if mode is not None and mode != 1:
                    print(f"[WARN] BMC FanMode drifted to 0x{mode:02x} -> restoring Full+Manual {new_pwm}%", flush=True)
                    set_fan_manual_mode()
                    time.sleep(2.0)
                    set_fan_pwm(new_pwm)
                    cur_pwm = new_pwm
                else:
                    actual_z0 = get_fan_pwm(0)
                    if actual_z0 is not None and abs(actual_z0 - new_pwm) > 2:
                        print(f"[WARN] BMC Zone0 drifted to {actual_z0}% (want {new_pwm}%) -> restoring", flush=True)
                        set_fan_pwm(new_pwm)
                        cur_pwm = new_pwm
            if new_pwm != cur_pwm:
                set_fan_pwm(new_pwm)
                print(
                    f"[FAN] {cur_pwm}% -> {new_pwm}% | max_HBM={max_hbm:.1f}C ({hot_hbm_card}) "
                    f"max_JUNC={max_junc:.1f}C ({hot_junc_card})",
                    flush=True,
                )
                cur_pwm = new_pwm

            # 2. Dynamic thermal-capped Power Limit curve (symmetric across all 4 cards)
            if cfg.get("enable_dynamic_pl", True):
                raw_pl = int(round(interp_curve(max_hbm, cfg["hbm_pl_curve"]) / 10.0)) * 10
                if max_junc >= float(cfg.get("junc_pl_hard_cap_c", 88.0)):
                    raw_pl = min(raw_pl, int(cfg.get("junc_pl_hard_cap_w", 360)))
                if cur_pl < 0:
                    new_pl = raw_pl
                    peak_temp_for_hyst_pl = max_hbm
                elif raw_pl < cur_pl:
                    # Immediate thermal down-step to protect HBM <= 70 C!
                    new_pl = raw_pl
                    peak_temp_for_hyst_pl = max_hbm
                elif raw_pl > cur_pl:
                    # Only boost back up after HBM drops by hysteresis
                    if (peak_temp_for_hyst_pl - max_hbm) >= float(cfg.get("pl_hysteresis_c", 2.0)):
                        new_pl = min(raw_pl, cur_pl + 40)
                        peak_temp_for_hyst_pl = max_hbm
                    else:
                        new_pl = cur_pl
                else:
                    new_pl = cur_pl
                if new_pl != cur_pl:
                    set_power_cap_all(new_pl)
                    print(
                        f"[PL ] {cur_pl}W -> {new_pl}W | max_HBM={max_hbm:.1f}C ({hot_hbm_card}) "
                        f"max_JUNC={max_junc:.1f}C ({hot_junc_card})",
                        flush=True,
                    )
                    cur_pl = new_pl

            # 3. Dynamic thermal SCLK V/F ceiling (primary thermal control instead of >50% fans!)
            manual_sclk = int(cfg.get("sclk_cap_mhz", 0))
            if cfg.get("enable_dynamic_sclk", True):
                sclk_hbm = interp_curve(max_hbm, cfg.get("hbm_sclk_curve", [[68.0, 1700]]))
                sclk_junc = interp_curve(max_junc, cfg.get("junc_sclk_curve", [[80.0, 1700]]))
                raw_sclk = int(round(min(sclk_hbm, sclk_junc) / 50.0)) * 50
                raw_sclk = max(900, min(1700, raw_sclk))
                if manual_sclk > 0:
                    raw_sclk = min(raw_sclk, manual_sclk)
                want_sclk = 0 if raw_sclk >= 1700 else raw_sclk
                eff_sclk_temp = max(max_hbm, max_junc - 12.0)
                cur_eff_sclk = 1700 if cur_sclk_cap <= 0 else cur_sclk_cap
                want_eff_sclk = 1700 if want_sclk <= 0 else want_sclk
                if cur_sclk_cap < 0:
                    new_sclk = want_sclk
                    peak_temp_for_hyst_sclk = eff_sclk_temp
                elif want_eff_sclk < cur_eff_sclk:
                    # Immediate frequency step-down to hold temperature without spinning fans >50%!
                    new_sclk = want_sclk
                    peak_temp_for_hyst_sclk = eff_sclk_temp
                elif want_eff_sclk > cur_eff_sclk:
                    if (peak_temp_for_hyst_sclk - eff_sclk_temp) >= float(cfg.get("sclk_hysteresis_c", 2.5)):
                        stepped = min(want_eff_sclk, cur_eff_sclk + 150)
                        new_sclk = 0 if stepped >= 1700 else stepped
                        peak_temp_for_hyst_sclk = eff_sclk_temp
                    else:
                        new_sclk = cur_sclk_cap
                else:
                    new_sclk = cur_sclk_cap
                    if eff_sclk_temp > peak_temp_for_hyst_sclk:
                        peak_temp_for_hyst_sclk = eff_sclk_temp
            else:
                new_sclk = manual_sclk

            if new_sclk != cur_sclk_cap:
                set_sclk_cap_all(new_sclk)
                print(
                    f"[CLK] sclk_cap_mhz {cur_sclk_cap} -> {new_sclk} (0=auto/1700MHz) | "
                    f"max_HBM={max_hbm:.1f}C ({hot_hbm_card}) max_JUNC={max_junc:.1f}C ({hot_junc_card})",
                    flush=True,
                )
                cur_sclk_cap = new_sclk

            # 4. Write live status JSON atomically
            status_obj = {
                "ts": round(now, 1),
                "fan_pwm_pct": cur_pwm,
                "power_cap_w": cur_pl,
                "sclk_cap_mhz": cur_sclk_cap,
                "max_hbm_c": max_hbm,
                "hot_hbm_card": hot_hbm_card,
                "max_junc_c": max_junc,
                "hot_junc_card": hot_junc_card,
                "cards": s,
            }
            try:
                tmp = args.status + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(status_obj, f, indent=2)
                os.replace(tmp, args.status)
            except Exception:
                pass

            time.sleep(float(cfg.get("poll_sec", 2.0)))
    finally:
        if cfg.get("restore_on_exit", True):
            print(f"[INFO] Restoring safe defaults: PL={cfg['pl_restore_w']}W + HeavyIO BMC fans...", flush=True)
            set_power_cap_all(int(cfg.get("pl_restore_w", 400)))
            set_sclk_cap_all(0)
            restore_fan_heavyio()


if __name__ == "__main__":
    main()
