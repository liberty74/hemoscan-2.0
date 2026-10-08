"""Anemia models on AneRBC-I people they were not trained on, tiles cut like the product.

    python scripts/evaluate_anemia.py [--candidate path/best.pt] [--keras-candidate path/best.keras] [--label anemia]

Test people: data/processed/anemia_tiles/test (scripts/prepare_anemia_tiles.py).
For each model:

  tile balanced accuracy   P(Anemic) >= 0.5 per tile against the person's label
  person AUC               mean P(Anemic) over a person's tiles against the label
  Spearman with HGB        person score against haemoglobin from the blood count
                           (negative is the right direction: lower Hb, higher score)

95 % intervals by resampling people. The registered #3/#11 were trained on
segmented AneRBC-II crops whose split is unknown; they may have seen these
people in another form, so their numbers lean optimistic.
Writes reports/evaluation_anemia/<label>.json and .md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_wbc_crops import predict  # noqa: E402

DATA = ROOT / "data" / "processed" / "anemia_tiles"
OUT = ROOT / "reports" / "evaluation_anemia"
REGISTERED = {"#3 PyTorch": ("pt", ROOT / "models/checkpoints/3anemia_mobilenetv3/best.pt"),
              "#11 Keras": ("keras", ROOT / "models/checkpoints_keras/11_anemia_keras/best.keras")}


def auc(y: np.ndarray, s: np.ndarray) -> float | None:
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0
    # average ranks for ties
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        idx = allv == v
        if idx.sum() > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 5:
        return None
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate(kind: str, path: Path, tiles: list[Path], people: dict) -> dict:
    names, probs = predict(kind, path, tiles)
    p = probs[:, names.index("Anemic")]
    person_of = [t.stem.rsplit("_r", 1)[0] for t in tiles]
    y_tile = np.array([1 if people[q]["label"] == "Anemic" else 0 for q in person_of])
    flag = p >= 0.5
    tile_bacc = 0.5 * (flag[y_tile == 1].mean() + (~flag[y_tile == 0]).mean())
    by_person = defaultdict(list)
    for q, v in zip(person_of, p):
        by_person[q].append(v)
    ids = sorted(by_person)
    score = np.array([np.mean(by_person[q]) for q in ids])
    y = np.array([1 if people[q]["label"] == "Anemic" else 0 for q in ids])
    hgb = np.array([people[q]["HGB"] if people[q]["HGB"] is not None else np.nan for q in ids], dtype=float)
    rng = np.random.default_rng(0)
    boot_auc, boot_rho = [], []
    for _ in range(500):
        k = rng.integers(0, len(ids), len(ids))
        a = auc(y[k], score[k])
        r = spearman(score[k], hgb[k])
        if a is not None:
            boot_auc.append(a)
        if r is not None:
            boot_rho.append(r)
    return {
        "tiles": len(tiles), "people": len(ids),
        "tile_balanced_accuracy": round(float(tile_bacc), 4),
        "person_auc": round(auc(y, score), 4),
        "person_auc_ci95": [round(float(np.percentile(boot_auc, 2.5)), 4), round(float(np.percentile(boot_auc, 97.5)), 4)],
        "spearman_with_hgb": round(spearman(score, hgb), 4),
        "spearman_ci95": [round(float(np.percentile(boot_rho, 2.5)), 4), round(float(np.percentile(boot_rho, 97.5)), 4)],
        "person_balanced_accuracy_at_0_5": round(float(0.5 * ((score[y == 1] >= 0.5).mean() + (score[y == 0] < 0.5).mean())), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", type=Path, action="append", default=[])
    ap.add_argument("--keras-candidate", type=Path, action="append", default=[])
    ap.add_argument("--label", default="anemia")
    args = ap.parse_args(argv)
    with (DATA / "people.csv").open(encoding="utf-8") as fh:
        people = {}
        for row in csv.DictReader(fh):
            row["HGB"] = float(row["HGB"]) if row["HGB"] not in ("", "None") else None
            people[row["person"]] = row
    tiles = sorted((DATA / "test").glob("*/*.png"))
    models = dict(REGISTERED)
    for path in args.candidate:
        models[f"кандидат {path.parent.name}"] = ("pt", path.resolve())
    for path in args.keras_candidate:
        models[f"кандидат {path.parent.name}"] = ("keras", path.resolve())
    results = {}
    for label, (kind, path) in models.items():
        results[label] = evaluate(kind, path, tiles, people)
        print(label, json.dumps(results[label]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {k: v[1].relative_to(ROOT).as_posix() for k, v in models.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Анемический паттерн на людях AneRBC-I, которых не было в обучении", "",
             "Квадраты 128 × 128 px из обычного кадра, как в продукте. Оценка человека — средняя вероятность «анемия» "
             "по его квадратам. Спирмен с гемоглобином должен быть отрицательным (ниже Hb — выше оценка). "
             "В скобках 95 % интервал по людям.", "",
             "| Модель | Квадраты: сбаланс. точность | Люди: AUC | Люди: сбаланс. точность при 0,5 | Спирмен с HGB |",
             "|---|---|---|---|---|"]
    for label, r in results.items():
        lines.append(f"| {label} | {r['tile_balanced_accuracy']:.3f} | {r['person_auc']:.3f} ({r['person_auc_ci95'][0]:.3f}–"
                     f"{r['person_auc_ci95'][1]:.3f}) | {r['person_balanced_accuracy_at_0_5']:.3f} | {r['spearman_with_hgb']:.3f} "
                     f"({r['spearman_ci95'][0]:.3f}–{r['spearman_ci95'][1]:.3f}) |")
    first = next(iter(results.values()))
    lines += ["", f"Тест: {first['people']} человек, {first['tiles']} квадратов.", ""]
    (OUT / f"{args.label}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
