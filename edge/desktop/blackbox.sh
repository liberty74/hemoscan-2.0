#!/bin/bash
# Black box for the CyberDeck: one file per boot on the SD card, so the record survives a freeze.
# Every 2 s a HEALTH line (power flags, temperature, memory, load), plus system journal messages.
DIR="$HOME/hemoscan/blackbox"
mkdir -p "$DIR"
ls -1t "$DIR"/boot_*.log 2>/dev/null | tail -n +6 | xargs -r rm -f      # keep the last 5 boots
F="$DIR/boot_$(date +%Y%m%d_%H%M%S).log"
echo "BOOT $(date -Is) uptime=$(cut -d' ' -f1 /proc/uptime)s" >> "$F"
journalctl -f -n 30 -o short-iso >> "$F" 2>&1 &
while true; do
  echo "HEALTH $(date +%T) up=$(cut -d' ' -f1 /proc/uptime)s $(vcgencmd get_throttled) $(vcgencmd measure_temp)" \
       "$(free -m | awk '/^Mem:/{print "used="$3"MB avail="$7"MB"} /^Swap:/{print "swap="$3"MB"}' | tr '\n' ' ')" \
       "load=$(cut -d' ' -f1 /proc/loadavg)" >> "$F"
  sync
  sleep 2
done
