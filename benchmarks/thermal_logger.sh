#!/usr/bin/env bash
set -euo pipefail
OUT="${1:-/tmp/wave12/thermal_400w.csv}"
INTERVAL="${2:-1}"
DURATION="${3:-7200}"

echo "ts_unix,ts_iso,card,edge_c,junction_c,mem_c,power_w,cap_w,sclk_mhz,mclk_mhz" > "$OUT"

end_ts=$(( $(date +%s) + DURATION ))
while [ "$(date +%s)" -lt "$end_ts" ]; do
  ts_unix=$(date +%s)
  ts_iso=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  for c in card1 card2 card3 card4 card5 card6 card7 card8; do
    dev="/sys/class/drm/$c/device"
    [ -d "$dev" ] || continue
    hw=$(ls -d "$dev"/hwmon/hwmon* 2>/dev/null | head -n 1)
    [ -n "$hw" ] || continue
    edge="" ; junc="" ; mem=""
    for lbl in "$hw"/temp*_label; do
      [ -f "$lbl" ] || continue
      name=$(cat "$lbl" 2>/dev/null || true)
      inp="${lbl%_label}_input"
      val=$(cat "$inp" 2>/dev/null || echo "")
      case "$name" in
        edge) edge="$val" ;;
        junction) junc="$val" ;;
        mem) mem="$val" ;;
      esac
    done
    pwr=$(cat "$hw/power1_average" 2>/dev/null || echo "")
    cap=$(cat "$hw/power1_cap" 2>/dev/null || echo "")
    sclk=$(grep '\*' "$dev/pp_dpm_sclk" 2>/dev/null | awk '{print $2}' | tr -dc '0-9' || true)
    mclk=$(grep '\*' "$dev/pp_dpm_mclk" 2>/dev/null | awk '{print $2}' | tr -dc '0-9' || true)
    awk -v tu="$ts_unix" -v ti="$ts_iso" -v c="$c" \
        -v e="$edge" -v j="$junc" -v m="$mem" \
        -v p="$pwr" -v cp="$cap" -v sc="$sclk" -v mc="$mclk" \
        'BEGIN {
          printf "%s,%s,%s,%.1f,%.1f,%.1f,%.1f,%.1f,%s,%s\n",
            tu, ti, c,
            (e==""?-1:e/1000.0),
            (j==""?-1:j/1000.0),
            (m==""?-1:m/1000.0),
            (p==""?-1:p/1000000.0),
            (cp==""?-1:cp/1000000.0),
            sc, mc
        }' >> "$OUT"
  done
  sleep "$INTERVAL"
done
