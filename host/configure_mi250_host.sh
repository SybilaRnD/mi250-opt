#!/usr/bin/env bash
# Reproducible host tuning for 4x AMD Instinct MI250 (8x gfx90a GCD) under strict 400 W/card cap.
# Does NOT touch power1_cap (strictly preserves hardware 400 W/card PPT limit).
set -euo pipefail

echo "=== 1. Verifying strict 400 W/card PPT cap (read-only check) ==="
for c in 1 3 5 7; do
    cap=$(cat /sys/class/drm/card${c}/device/hwmon/hwmon*/power1_cap)
    echo "  card${c} power1_cap = ${cap} uW ($((cap / 1000000)) W)"
done

echo "=== 2. Setting GPU DPM performance level to high (clocks: 1700/1600/1090 MHz under 400 W PPT) ==="
for c in /sys/class/drm/card{1..8}/device; do
    echo high | sudo tee "$c/power_dpm_force_performance_level" >/dev/null
done
grep -H '\*' /sys/class/drm/card1/device/pp_dpm_{socclk,sclk,mclk} || true

echo "=== 3. Setting CPU governor to performance (EPYC 7452 128 threads -> up to 3.35 GHz) ==="
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance | sudo tee "$g" >/dev/null
done

echo "=== 4. Enabling Transparent HugePages for /dev/shm (within_size) & low swappiness ==="
echo within_size | sudo tee /sys/kernel/mm/transparent_hugepage/shmem_enabled >/dev/null
sudo mount -o remount,huge=within_size /dev/shm || true
sudo sysctl -w vm.swappiness=1 >/dev/null

echo "=== 5. Final Verification ==="
echo "  shmem_enabled: $(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled)"
echo "  swappiness:    $(cat /proc/sys/vm/swappiness)"
echo "  cpu0 governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
echo "Done."
