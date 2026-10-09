"""Sickle gate (#1/#9): Uganda test pictures, cut like the product, and Elsafty slides of another lab.

    python scripts/evaluate_sickle.py [--candidate path/best.pt] [--keras-candidate path/best.keras] [--label sickle]

Uganda (scripts/prepare_sickle_uganda.py, test split):
  sickle      crops matching the authors' boxes: share found (P >= 0.5)
  negative    red cells of pictures without sickle cells: share flagged, and the
              share of those pictures whose flagged fraction reaches the
              product's Yellow line (>= 5 % of red cells)
  unboxed     red cells of positive pictures clear of every box: share flagged
              (report only — the authors may not have boxed every sickle cell)
Elsafty (data/processed/rbc_elsafty/test, no sickle cells): share of all cells
called sickle, and per shape.
Gate: docs/hemoscan_2_0/RETRAINING_GATES.md, sickle section (Uganda set).
Writes reports/evaluation_rbc/<label>.json and .md.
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

UGANDA = ROOT / "data" / "processed" / "sickle_uganda"
ELSAFTY = ROOT / "data" / "processed" / "rbc_elsafty" / "test"
OUT = ROOT / "reports" / "evaluation_rbc"
YELLOW = 0.05          # pipeline_supervisor rbc_warning_percent
REGISTERED = {"#1 PyTorch": ("pt", ROOT / "models/checkpoints/1 (Детектор серповидных клеток)/best.pt"),
              "#9 Keras": ("keras", ROOT / "models/checkpoints_keras/9_sickle_mobilenetv3_large/best.keras")}


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def sickle_probability(kind: str, path: Path, files: list[Path]) -> np.ndarray:
    names, probs = predict(kind, path, files)
    return probs[:, names.index("sickle")]


def evaluate(kind: str, path: Path) -> dict:
    rows = [r for r in csv.DictReader((UGANDA / "crops.csv").open(encoding="utf-8")) if r["split"] == "test"]
    files = [UGANDA / r["file"] for r in rows]
    flagged = sickle_probability(kind, path, files) >= 0.5
    out: dict = {}
    for kind_name in ("sickle", "negative", "unboxed"):
        mask = np.array([r["kind"] == kind_name for r in rows])
        k, n = int(flagged[mask].sum()), int(mask.sum())
        out[kind_name] = {"n": n, "flagged": k, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}
    per_picture: dict[str, list[bool]] = defaultdict(list)
    for r, f in zip(rows, flagged):
        if r["kind"] == "negative":
            per_picture[r["picture"]].append(bool(f))
    yellow = [np.mean(v) >= YELLOW for v in per_picture.values()]
    out["negative_pictures_yellow"] = {"n": len(yellow), "yellow": int(sum(yellow)),
                                       "rate": round(float(np.mean(yellow)), 4) if yellow else None}
    elsafty = {}
    total_k = total_n = 0
    for shape_dir in sorted(p for p in ELSAFTY.iterdir() if p.is_dir()):
        shape_files = sorted(shape_dir.glob("*.jpg"))
        if not shape_files:
            continue
        f = sickle_probability(kind, path, shape_files) >= 0.5
        elsafty[shape_dir.name] = round(float(f.mean()), 4)
        total_k += int(f.sum())
        total_n += len(f)
    out["elsafty"] = {"n": total_n, "rate": round(total_k / total_n, 4), "ci95": wilson(total_k, total_n), "per_shape": elsafty}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidate", type=Path, action="append", default=[])
    ap.add_argument("--keras-candidate", type=Path, action="append", default=[])
    ap.add_argument("--label", default="sickle")
    args = ap.parse_args(argv)
    models = dict(REGISTERED)
    for p in args.candidate:
        models[f"кандидат {p.parent.name}"] = ("pt", p.resolve())
    for p in args.keras_candidate:
        models[f"кандидат {p.parent.name}"] = ("keras", p.resolve())
    results = {}
    for label, (kind, path) in models.items():
        results[label] = evaluate(kind, path)
        print(label, json.dumps(results[label], ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((UGANDA / "dataset_manifest.json").read_text(encoding="utf-8"))
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "uganda_manifest_counts": manifest["counts"],
        "models": {k: v[1].relative_to(ROOT).as_posix() for k, v in models.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    labels = list(results)
    first = results[labels[0]]
    lines = ["# Серповидные: снимки из Уганды (тест) и мазки Elsafty", "",
             "Вырезка как в продукте (рамка детектора + 8 %, 128 px). Флаг — P(серповидная) ≥ 0,5. "
             "В скобках — 95 % интервал Уилсона.", "",
             "| Показатель | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]

    def cell(r: dict) -> str:
        return f"{r['rate']:.1%} ({r['ci95'][0]:.1%}–{r['ci95'][1]:.1%})"

    lines.append(f"| Серповидные найдены, n={first['sickle']['n']} | " + " | ".join(cell(results[m]['sickle']) for m in labels) + " |")
    lines.append(f"| Ложные флаги, снимки без серповидных, n={first['negative']['n']} | "
                 + " | ".join(cell(results[m]['negative']) for m in labels) + " |")
    lines.append(f"| Снимки без серповидных с жёлтым флагом (≥ 5 %), n={first['negative_pictures_yellow']['n']} | "
                 + " | ".join(f"{results[m]['negative_pictures_yellow']['rate']:.1%}" for m in labels) + " |")
    lines.append(f"| Флаги на не обведённых клетках, n={first['unboxed']['n']} (справочно) | "
                 + " | ".join(cell(results[m]['unboxed']) for m in labels) + " |")
    lines.append(f"| Elsafty, все формы, n={first['elsafty']['n']} | " + " | ".join(cell(results[m]['elsafty']) for m in labels) + " |")
    for shape in first["elsafty"]["per_shape"]:
        lines.append(f"| Elsafty, {shape} | " + " | ".join(f"{results[m]['elsafty']['per_shape'][shape]:.1%}" for m in labels) + " |")
    (OUT / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
