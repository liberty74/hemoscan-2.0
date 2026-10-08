"""Red-cell shape models on Elsafty slides they never saw, cut like the product.

    python scripts/evaluate_rbc_shapes.py [--candidate path/to/best.pt] [--keras-candidate path/to/best.keras]

Cells: data/processed/rbc_elsafty/test (5 of 25 slides, scripts/prepare_rbc_shapes_elsafty.py).
Normal and abnormal cells there come from the same slides, so a model cannot
win by recognising where a picture came from (audit D02).

oval (#2, #10, candidates): rounded against ovalocyte — sensitivity, specificity,
  balanced accuracy with patient-free bootstrap intervals; and how often every
  other shape is called oval.
sickle (#1, #9): Elsafty has no sickle cells, so every sickle call is a false
  alarm; reported per shape.

A flag is P(positive) >= 0.5, the product's threshold.
Writes reports/evaluation_rbc/<label>.json and .md (default label rbc_shapes).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_wbc_crops import predict  # noqa: E402

DATA = ROOT / "data" / "processed" / "rbc_elsafty" / "test"
OUT = ROOT / "reports" / "evaluation_rbc"
SHAPES = ["rounded", "ovalocyte", "borderline_ovalocyte", "teardrop", "fragmented", "burr", "angled",
          "two_overlapping", "three_overlapping"]
REGISTERED = {
    "oval": {"#2 PyTorch": ("pt", ROOT / "models/checkpoints/2 (Детектор шаров и овалов)/best.pt"),
             "#10 Keras": ("keras", ROOT / "models/checkpoints_keras/10_oval_mobilenetv3_large/best.keras")},
    "sickle": {"#1 PyTorch": ("pt", ROOT / "models/checkpoints/1 (Детектор серповидных клеток)/best.pt"),
               "#9 Keras": ("keras", ROOT / "models/checkpoints_keras/9_sickle_mobilenetv3_large/best.keras")},
}
NAMES_RU = {"rounded": "круглые (норма)", "ovalocyte": "овалоциты", "borderline_ovalocyte": "пограничные овалоциты",
            "teardrop": "каплевидные", "fragmented": "фрагменты", "burr": "эхиноциты (burr)", "angled": "угловатые",
            "two_overlapping": "две наложенные", "three_overlapping": "три наложенные"}


def flags(kind: str, path: Path, positive: str) -> dict[str, np.ndarray]:
    out = {}
    for shape in SHAPES:
        files = sorted((DATA / shape).glob("*.jpg"))
        if files:
            names, probs = predict(kind, path, files)
            out[shape] = probs[:, names.index(positive)]
    return out


def oval_scores(p: dict[str, np.ndarray]) -> dict:
    sens_v, spec_v = p["ovalocyte"] >= 0.5, p["rounded"] < 0.5
    rng = np.random.default_rng(0)
    boot = [0.5 * (rng.choice(sens_v, len(sens_v)).mean() + rng.choice(spec_v, len(spec_v)).mean()) for _ in range(500)]
    return {"sensitivity_oval": round(float(sens_v.mean()), 4), "specificity_rounded": round(float(spec_v.mean()), 4),
            "balanced_accuracy": round(float(0.5 * (sens_v.mean() + spec_v.mean())), 4),
            "balanced_accuracy_ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            "called_oval": {s: round(float(np.mean(v >= 0.5)), 4) for s, v in p.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", type=Path, action="append", default=[])
    ap.add_argument("--keras-candidate", type=Path, action="append", default=[])
    ap.add_argument("--label", default="rbc_shapes", help="report file name")
    args = ap.parse_args(argv)
    oval_models = dict(REGISTERED["oval"])
    for path in args.candidate:
        oval_models[f"кандидат {path.parent.name}"] = ("pt", path.resolve())
    for path in args.keras_candidate:
        oval_models[f"кандидат {path.parent.name}"] = ("keras", path.resolve())
    results = {"oval": {}, "sickle": {}}
    for label, (kind, path) in oval_models.items():
        results["oval"][label] = oval_scores(flags(kind, path, "oval"))
        print(label, json.dumps(results["oval"][label]), flush=True)
    for label, (kind, path) in REGISTERED["sickle"].items():
        p = flags(kind, path, "sickle")
        results["sickle"][label] = {s: round(float(np.mean(v >= 0.5)), 4) for s, v in p.items()}
        print(label, json.dumps(results["sickle"][label]), flush=True)

    counts = {s: len(list((DATA / s).glob("*.jpg"))) for s in SHAPES}
    manifest = json.loads((DATA.parent / "dataset_manifest.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "test_slides": manifest["slides"]["test"],
        "cells": counts, "models": {k: v[1].resolve().relative_to(ROOT).as_posix() for k, v in {**oval_models, **REGISTERED["sickle"]}.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    labels = list(results["oval"])
    lines = ["# Формы эритроцитов на мазках Elsafty, которых не было в обучении", "",
             f"Мазки {', '.join(manifest['slides']['test'])} из 25; норма и патология из одних и тех же мазков. "
             "Вырезка как в продукте (рамка клетки + 8 %, 128 px). Флаг — P ≥ 0,5.", "",
             "## Овальные: круглые против овалоцитов", "",
             "| Модель | Овалоциты найдены | Круглые не тронуты | Сбаланс. точность (95 %) |", "|---|---|---|---|"]
    for m in labels:
        r = results["oval"][m]
        lines.append(f"| {m} | {r['sensitivity_oval']:.1%} | {r['specificity_rounded']:.1%} | "
                     f"{r['balanced_accuracy']:.3f} ({r['balanced_accuracy_ci95'][0]:.3f}–{r['balanced_accuracy_ci95'][1]:.3f}) |")
    lines += ["", "Как часто модель называет клетку овальной:", "", "| Форма | n | " + " | ".join(labels) + " |",
              "|---|---|" + "---|" * len(labels)]
    for s in SHAPES:
        lines.append(f"| {NAMES_RU[s]} | {counts[s]} | " + " | ".join(f"{results['oval'][m]['called_oval'][s]:.1%}" for m in labels) + " |")
    sl = list(results["sickle"])
    lines += ["", "## Серповидные: ложные флаги (серповидных клеток в Elsafty нет)", "",
              "| Форма | " + " | ".join(sl) + " |", "|---|" + "---|" * len(sl)]
    for s in SHAPES:
        lines.append(f"| {NAMES_RU[s]} | " + " | ".join(f"{results['sickle'][m][s]:.1%}" for m in sl) + " |")
    (OUT / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
