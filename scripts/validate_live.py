"""Validate the HemoScan LIVE analyser against simulated ground truth.

Sweeps flow speed, sensor noise and camera shake, runs the analyser on each
synthetic clip and records how far its answers are from the truth the
simulator knows exactly. Writes JSON and a Markdown table to
reports/live_validation/.

    python scripts/validate_live.py            # full grid
    python scripts/validate_live.py --quick    # a smaller grid for a smoke run

Synthetic validation shows the measurement method works when its
assumptions hold. It says nothing yet about real fingers, real cameras or
clinical meaning; those need the phantom and volunteer protocol in
docs/HEMOSCAN_2_0.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.live import CapillaryParams, analyze, simulate  # noqa: E402

OUTPUT_DIR = PROJECT_ROOT / "reports" / "live_validation"


def run(quick: bool) -> dict:
    velocities = [3.0, 6.0, 9.0] if quick else [3.0, 5.0, 7.0, 9.0, 11.0]
    noises = [3.0, 8.0] if quick else [2.0, 5.0, 8.0, 12.0]
    jitters = [0.0, 2.0]
    seeds = [1] if quick else [1, 2]
    rows = []
    started = time.time()
    for v, noise, jitter, seed in itertools.product(velocities, noises, jitters, seeds):
        params = CapillaryParams(
            frames=180,
            arterial_velocity_px=v,
            noise_sigma=noise,
            jitter_px=jitter,
            seed=seed,
        )
        frames, truth = simulate(params)
        t0 = time.time()
        result = analyze(frames, fps=params.fps, um_per_px=params.um_per_px)
        elapsed = time.time() - t0
        report = result.report
        true_v = truth.mean_velocity_px()
        measured = report["velocity"]["px_per_frame"]
        rows.append(
            {
                "arterial_velocity_px": v,
                "noise_sigma": noise,
                "jitter_px": jitter,
                "seed": seed,
                "true_mean_velocity_px": true_v,
                "measured_velocity_px": measured,
                "velocity_rel_error": abs(measured - true_v) / true_v,
                "true_events": truth.events_through_gate(),
                "measured_events": report["events"]["count"],
                "event_error": report["events"]["count"] - truth.events_through_gate(),
                "reliable": report["quality"]["reliable"],
                "sharpness": report["quality"]["flow_signal_sharpness"],
                "seconds": elapsed,
            }
        )
        print(
            f"v={v:4.1f} noise={noise:4.1f} jitter={jitter:3.1f} seed={seed} "
            f"-> v_err={rows[-1]['velocity_rel_error']*100:5.1f}% "
            f"events {rows[-1]['measured_events']}/{rows[-1]['true_events']} "
            f"reliable={rows[-1]['reliable']} ({elapsed:.1f}s)",
            flush=True,
        )

    errors = [row["velocity_rel_error"] for row in rows]
    event_abs = [abs(row["event_error"]) for row in rows]
    summary = {
        "runs": len(rows),
        "velocity_median_rel_error": statistics.median(errors),
        "velocity_p90_rel_error": sorted(errors)[int(0.9 * (len(errors) - 1))],
        "velocity_within_10_percent": sum(e <= 0.10 for e in errors) / len(errors),
        "events_exact": sum(e == 0 for e in event_abs) / len(event_abs),
        "events_within_one": sum(e <= 1 for e in event_abs) / len(event_abs),
        "flagged_reliable": sum(row["reliable"] for row in rows) / len(rows),
        "mean_seconds_per_clip": statistics.mean(row["seconds"] for row in rows),
        "wall_seconds": time.time() - started,
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "grid": {
            "arterial_velocity_px": velocities,
            "noise_sigma": noises,
            "jitter_px": jitters,
            "seeds": seeds,
            "frames": 180,
            "fps": 30.0,
        },
        "summary": summary,
        "rows": rows,
        "scope": (
            "Synthetic ground truth only. Demonstrates the measurement method, "
            "not performance on real capillaries or any clinical meaning."
        ),
    }


def write_markdown(result: dict, path: Path) -> None:
    s = result["summary"]
    lines = [
        "# HemoScan LIVE — валидация на синтетической истине",
        "",
        f"Сгенерировано: {result['generated_at']}. Прогонов: {s['runs']}.",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Медианная ошибка скорости | {s['velocity_median_rel_error']*100:.1f} % |",
        f"| 90-й перцентиль ошибки скорости | {s['velocity_p90_rel_error']*100:.1f} % |",
        f"| Доля прогонов с ошибкой скорости ≤ 10 % | {s['velocity_within_10_percent']*100:.0f} % |",
        f"| События посчитаны точно | {s['events_exact']*100:.0f} % |",
        f"| События с точностью ±1 | {s['events_within_one']*100:.0f} % |",
        f"| Анализатор пометил результат надёжным | {s['flagged_reliable']*100:.0f} % |",
        f"| Среднее время на клип (180 кадров) | {s['mean_seconds_per_clip']:.1f} с |",
        "",
        "| Скорость, px/кадр | Шум σ | Дрожание, px | Ошибка скорости | События (изм./ист.) | Надёжно |",
        "|---|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        lines.append(
            f"| {row['arterial_velocity_px']:.0f} | {row['noise_sigma']:.0f} | {row['jitter_px']:.0f} "
            f"| {row['velocity_rel_error']*100:.1f} % | {row['measured_events']}/{row['true_events']} "
            f"| {'да' if row['reliable'] else 'нет'} |"
        )
    lines += [
        "",
        "Синтетическая валидация показывает, что метод измерения работает, когда выполнены его",
        "допущения. Она ничего не говорит о реальных пальцах, реальных камерах и клиническом смысле —",
        "для этого нужен фантом и протокол с добровольцами (docs/HEMOSCAN_2_0.md).",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.quick)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = "validation_quick" if args.quick else "validation"
    (OUTPUT_DIR / f"{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(result, OUTPUT_DIR / f"{name}.md")
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
