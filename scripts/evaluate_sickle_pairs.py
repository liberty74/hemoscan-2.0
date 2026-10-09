"""Sickle pair options as the product uses them: a cell is flagged if either brain flags it.

    python scripts/evaluate_sickle_pairs.py

For the owner's decision after the pre-registered pair rule failed (docs/
hemoscan_2_0/RETRAINING_GATES.md, sickle): the PyTorch candidate passed every
gate, neither Keras candidate did. Same cells and the same measures as
scripts/evaluate_sickle.py, for each pair in the Twin Brain's safety union.
Writes reports/evaluation_rbc/sickle_pair_options.json and .md.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_sickle import ELSAFTY, OUT, UGANDA, wilson, sickle_probability  # noqa: E402

MODELS = {
    "#1 сейчас": ("pt", ROOT / "models/checkpoints/1 (Детектор серповидных клеток)/best.pt"),
    "#1 кандидат": ("pt", ROOT / "models/checkpoints/candidates/1_sickle_uganda/best.pt"),
    "#9 сейчас": ("keras", ROOT / "models/checkpoints_keras/9_sickle_mobilenetv3_large/best.keras"),
    "#9 кандидат 1": ("keras", ROOT / "models/checkpoints_keras/candidates/9_sickle_uganda/best.keras"),
    "#9 кандидат 2": ("keras", ROOT / "models/checkpoints_keras/candidates/9_sickle_uganda_v2/best.keras"),
}
PAIRS = [("#1 сейчас", "#9 сейчас"), ("#1 кандидат", "#9 сейчас"), ("#1 кандидат", "#9 кандидат 1"),
         ("#1 кандидат", "#9 кандидат 2")]


def main() -> int:
    rows = [r for r in csv.DictReader((UGANDA / "crops.csv").open(encoding="utf-8")) if r["split"] == "test"]
    files = [UGANDA / r["file"] for r in rows]
    kinds = np.array([r["kind"] for r in rows])
    elsafty = sorted(f for d in ELSAFTY.iterdir() if d.is_dir() for f in d.glob("*.jpg"))
    flags = {}
    for name, (kind, path) in MODELS.items():
        flags[name] = (sickle_probability(kind, path, files) >= 0.5, sickle_probability(kind, path, elsafty) >= 0.5)
        print(name, "done", flush=True)
    results = {}
    for a, b in PAIRS:
        uganda = flags[a][0] | flags[b][0]
        other = flags[a][1] | flags[b][1]
        entry = {}
        for kind_name in ("sickle", "negative"):
            mask = kinds == kind_name
            k, n = int(uganda[mask].sum()), int(mask.sum())
            entry[kind_name] = {"rate": round(k / n, 4), "ci95": wilson(k, n), "n": n}
        k, n = int(other.sum()), len(other)
        entry["elsafty"] = {"rate": round(k / n, 4), "ci95": wilson(k, n), "n": n}
        results[f"{a} + {b}"] = entry
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sickle_pair_options.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "rule": "cell flagged if either brain has P(sickle) >= 0.5",
        "models": {k: v[1].relative_to(ROOT).as_posix() for k, v in MODELS.items()}, "results": results},
        ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Серповидные: варианты пары, как в продукте (клетка отмечена, если её отметил любой стек)", "",
             "| Пара | Серповидные найдены (Уганда, n=57) | Ложные флаги, снимки без серповидных | Elsafty, ложные флаги |",
             "|---|---|---|---|"]
    for name, e in results.items():
        cell = lambda r: f"{r['rate']:.1%} ({r['ci95'][0]:.1%}–{r['ci95'][1]:.1%})"  # noqa: E731
        lines.append(f"| {name} | {cell(e['sickle'])} | {cell(e['negative'])} | {cell(e['elsafty'])} |")
    (OUT / "sickle_pair_options.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
