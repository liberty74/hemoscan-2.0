#!/bin/bash
# HemoScan CyberDeck: demo for presentations. The robot and the camera run in the
# simulator (the robot is not assembled yet); everything else is the real program.
cd "$HOME/hemoscan/edge" || exit 1
SPOOL="$HOME/hemoscan_demo_spool"
LOG=/tmp/hemoscan_scan.log
rm -rf "$SPOOL"
clear
echo "=================================================="
echo "   HemoScan CyberDeck  ·  Raspberry Pi 5"
echo "   Демо: робот и камера в режиме симулятора"
echo "=================================================="
echo
echo "1/2  Проверка точности столика: 10 циклов «ноль → точка → снимок»"
echo
python3 -m hemoscan_edge --sim --spool "$SPOOL" selftest --cycles 10
echo
echo "2/2  Скан мазка змейкой: автофокус на каждом поле, проверка кадра,"
echo "     остановка, когда лейкоцитов хватает для формулы ±10 %"
echo
python3 -u -m hemoscan_edge --sim --spool "$SPOOL" scan --fields 60 --area 3000 2000 --origin 4000 4000 --smart-stop 2>&1 | tee "$LOG"
DIR=$(ls -dt "$SPOOL"/SCAN-* 2>/dev/null | head -1)
if [ -n "$DIR" ]; then
  echo
  echo "Открываю снятые поля..."
  python3 "$HOME/hemoscan/show_scan.py" "$DIR" \
    "$(grep -m1 '^Скан ' "$LOG")" "$(grep -m1 '^Лейкоцитов' "$LOG")" >/dev/null 2>&1 &
fi
echo
read -r -p "Нажмите Enter, чтобы закрыть это окно"
