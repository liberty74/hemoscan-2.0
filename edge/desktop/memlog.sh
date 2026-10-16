#!/bin/bash
# Log memory once a second for N seconds to a file on the SD card, so the record survives a freeze.
OUT="$HOME/hemoscan/memlog.txt"
N="${1:-200}"
echo "time used_MB avail_MB swap_MB load1" > "$OUT"
for i in $(seq 1 "$N"); do
  read -r _ total used free shared buff avail < <(free -m | awk '/^Mem:/')
  swap=$(free -m | awk '/^Swap:/{print $3}')
  echo "$(date +%T) $used $avail $swap $(cut -d' ' -f1 /proc/loadavg)" >> "$OUT"
  sync
  sleep 1
done
