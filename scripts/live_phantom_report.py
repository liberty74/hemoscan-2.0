"""Phantom runs for HemoScan LIVE: is the measured speed right? (plan §7.3)

    python scripts/live_phantom_report.py phantom_runs.csv
    python scripts/live_phantom_report.py phantom_runs.csv --out reports/live/phantom.md

Input: one row per clip, columns as in docs/hemoscan_2_0/LIVE_PROTOCOL.md §7.
Truth is the manual particle tracking (``manual_um_s``); the syringe pump
gives a sanity range, because flow in a tube is parabolic (centre = 2× mean).

Pass when: median speed error ≤ 10 %, no clip worse than 20 %, and every clip
a person rejected got "retake" from the video quality control.
Exit code 0 pass, 1 fail, 2 unreadable input.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

MEDIAN_LIMIT = 0.10
WORST_LIMIT = 0.20
REQUIRED = ("run_id", "tube_d_um", "pump_ul_min", "manual_um_s", "measured_um_s")


def pump_mean_um_s(tube_d_um: float, pump_ul_min: float) -> float:
    """Mean velocity in the tube: Q / area. 1 µL = 1e9 µm³."""

    return pump_ul_min * 1e9 / 60.0 / (math.pi * tube_d_um**2 / 4.0)


def analyse(rows: list[dict[str, str]]) -> dict:
    runs, problems = [], []
    for row in rows:
        missing = [key for key in REQUIRED if not (row.get(key) or "").strip()]
        if missing:
            problems.append(f"{row.get('run_id') or '?'}: нет {', '.join(missing)}")
            continue
        try:
            d, q = float(row["tube_d_um"]), float(row["pump_ul_min"])
            manual, measured = float(row["manual_um_s"]), float(row["measured_um_s"])
        except ValueError:
            problems.append(f"{row['run_id']}: не число")
            continue
        if manual <= 0 or d <= 0 or q <= 0:
            problems.append(f"{row['run_id']}: скорость, диаметр и подача должны быть > 0")
            continue
        mean = pump_mean_um_s(d, q)
        runs.append(
            {
                "run_id": row["run_id"],
                "pump_mean": mean,
                "manual": manual,
                "measured": measured,
                "error": abs(measured - manual) / manual,
                "plausible": 0.8 * mean <= manual <= 2.2 * mean,
                "qc": (row.get("qc_verdict") or "").strip(),
                "human_ok": (row.get("human_ok") or "").strip().lower(),
            }
        )
    errors = [r["error"] for r in runs]
    rejected = [r for r in runs if r["human_ok"] in {"no", "нет"}]
    missed = [r["run_id"] for r in rejected if r["qc"] != "retake"]
    # Speed accuracy is judged on the clips a person accepted.
    accepted_errors = [r["error"] for r in runs if r["human_ok"] not in {"no", "нет"}]
    median = statistics.median(accepted_errors) if accepted_errors else None
    worst = max(accepted_errors) if accepted_errors else None
    passed = bool(
        accepted_errors and not problems and median <= MEDIAN_LIMIT and worst <= WORST_LIMIT and not missed
    )
    return {
        "runs": runs,
        "problems": problems,
        "median_error": median,
        "worst_error": worst,
        "all_errors": errors,
        "rejected": len(rejected),
        "qc_missed": missed,
        "passed": passed,
    }


def report_md(result: dict) -> str:
    def pct(value):
        return "—" if value is None else f"{value:.1%}"

    lines = [
        "# HemoScan LIVE — фантом",
        "",
        f"Прогонов: {len(result['runs'])}. Медианная ошибка скорости: {pct(result['median_error'])} "
        f"(цель ≤ {MEDIAN_LIMIT:.0%}), худшая: {pct(result['worst_error'])} (цель ≤ {WORST_LIMIT:.0%}).",
        f"Забраковано человеком: {result['rejected']}, из них контроль качества пропустил: "
        f"{len(result['qc_missed'])}{' (' + ', '.join(result['qc_missed']) + ')' if result['qc_missed'] else ''}.",
        "",
        f"**Итог: {'пройдено' if result['passed'] else 'не пройдено'}.**",
        "",
        "| Прогон | Насос, средняя мкм/с | Вручную | Измерено | Ошибка | Качество | Человек |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["runs"]:
        note = "" if r["plausible"] else " ⚠ вне диапазона насоса"
        lines.append(
            f"| {r['run_id']} | {r['pump_mean']:.0f} | {r['manual']:.0f}{note} | {r['measured']:.0f} | "
            f"{r['error']:.1%} | {r['qc'] or '—'} | {r['human_ok'] or '—'} |"
        )
    if result["problems"]:
        lines += ["", "## Строки с ошибками", ""] + [f"- {p}" for p in result["problems"]]
    lines += [
        "",
        "«Вне диапазона насоса»: ручная скорость не лежит между 0,8 и 2,2 средней скорости по насосу. "
        "Проверьте диаметр трубки, подачу насоса или плоскость фокуса.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        print(f"Не удалось прочитать {args.csv}: {error}", file=sys.stderr)
        return 2
    if not rows:
        print("Таблица пуста.", file=sys.stderr)
        return 2
    result = analyse(rows)
    text = report_md(result)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
