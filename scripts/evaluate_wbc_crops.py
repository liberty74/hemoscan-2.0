"""White-cell models on product-path crops: the registered pair against a candidate, same cells.

    python scripts/evaluate_wbc_crops.py formula [--candidate models/checkpoints/candidates/X/best.pt]
    python scripts/evaluate_wbc_crops.py blast   [--candidate models/checkpoints/candidates/Y/best.pt]

Cells come from scripts/build_product_crops.py — cut by detector #0 with the
product's margin, so a model sees here exactly what it sees in use:

  KU-Optofil test split   patients no model was trained on
  PBC (Barcelona)         another laboratory and microscope; healthy donors

formula: five-class accuracy and macro-F1 of #5 (PyTorch), #13 (Keras) and the
candidate on both sets, with 95 % bootstrap intervals.

blast: the product calls a case Red when any white cell is flagged. For #4 and
#12 the flag is P(all) >= 0.5, for a blast candidate P(blast) >= 0.5. Reports
the share of blasts flagged (KU, unseen patients), the share of every other
cell type flagged (false alarms) and the chance that a healthy smear of 100
white cells comes out Red.

Writes reports/evaluation_crops/<task>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "data" / "processed" / "wbc_crops"
OUT = ROOT / "reports" / "evaluation_crops"
FIVE = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
OTHERS = ["Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil", "ReactiveLymphocyte",
          "ImmatureGranulocyte", "Erythroblast"]
ZENODO = ["Granulocyte", "Monocyte", "Lymphocyte"]
HEALTHY_FORMULA = {"Neutrophil": 0.60, "Lymphocyte": 0.30, "Monocyte": 0.06, "Eosinophil": 0.03, "Basophil": 0.01}
REGISTERED = {
    "formula": {"#5 PyTorch": ("pt", ROOT / "models/checkpoints/5 wbc_formula_mobilenetv3/best.pt"),
                "#13 Keras": ("keras", ROOT / "models/checkpoints_keras/13_wbc_formula_mobilenetv3_large/best.keras")},
    "blast": {"#4 PyTorch": ("pt", ROOT / "models/checkpoints/4 leukemia_mobilenetv3/best.pt"),
              "#12 Keras": ("keras", ROOT / "models/checkpoints_keras/12_leukemia_densenet121/best.keras")},
}
POSITIVE = ("all", "blast")      # the class whose probability raises the flag


def cells(source: str, split: str, classes: list[str]) -> tuple[list[Path], list[str]]:
    paths, labels = [], []
    for cls in classes:
        for p in sorted((CROPS / source / split / cls).glob("*.jpg")):
            paths.append(p)
            labels.append(cls)
    return paths, labels


def predict(kind: str, checkpoint: Path, paths: list[Path]) -> tuple[list[str], np.ndarray]:
    """Class names and probabilities, preprocessing as the product's supervisor does it."""
    from PIL import Image

    if kind == "pt":
        import torch
        from torch import nn
        from torchvision import models, transforms

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        names = list(ck["class_names"])
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(names))
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        norm = ck.get("normalization", {})
        size = int(ck.get("image_size", 128))
        tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                 transforms.Normalize(norm.get("mean", (0.485, 0.456, 0.406)),
                                                      norm.get("std", (0.229, 0.224, 0.225)))])
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), 128):
                batch = []
                for p in paths[i:i + 128]:
                    with Image.open(p) as im:
                        batch.append(tf(im.convert("RGB")))
                out.append(torch.softmax(model(torch.stack(batch)), 1).numpy())
        return names, np.concatenate(out)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    meta = json.loads((checkpoint.parent / "metadata.json").read_text(encoding="utf-8"))
    names = list(meta["class_names"])
    top = float(meta["architecture"]["preprocessing"]["input_range"][1])
    size = int(meta.get("image_size", 128))
    model = tf.keras.models.load_model(str(checkpoint), compile=False)
    out = []
    for i in range(0, len(paths), 64):
        batch = []
        for p in paths[i:i + 64]:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)
            batch.append(arr if top == 255.0 else arr / 255.0)
        out.append(np.asarray(model(np.stack(batch), training=False)))
    return names, np.concatenate(out)


def bootstrap(fn, n: int, rounds: int = 500, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(rounds)]
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def formula_scores(labels: list[str], names: list[str], probs: np.ndarray) -> dict:
    idx = [names.index(c) for c in FIVE]
    pred = np.array(FIVE)[probs[:, idx].argmax(1)]
    y = np.array(labels)

    def macro_f1(sel) -> float:
        f1s = []
        for c in FIVE:
            tp = np.sum((pred[sel] == c) & (y[sel] == c))
            fp = np.sum((pred[sel] == c) & (y[sel] != c))
            fn = np.sum((pred[sel] != c) & (y[sel] == c))
            if tp + fn:
                f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        return float(np.mean(f1s))

    every = np.arange(len(y))
    recall = {c: round(float(np.mean(pred[y == c] == c)), 4) for c in FIVE if np.any(y == c)}
    return {"n": len(y), "accuracy": round(float(np.mean(pred == y)), 4),
            "macro_f1": round(macro_f1(every), 4), "macro_f1_ci95": bootstrap(macro_f1, len(y)),
            "recall": recall}


def blast_scores(rows: dict[str, dict[str, np.ndarray]]) -> dict:
    """rows[set][class] = flag probabilities."""
    out: dict = {}
    for name, by_class in rows.items():
        out[name] = {c: {"n": int(len(p)), "flagged": round(float(np.mean(p >= 0.5)), 4)}
                     for c, p in by_class.items() if len(p)}
    pbc = out.get("pbc", {})
    rate = sum(HEALTHY_FORMULA[c] * pbc[c]["flagged"] for c in HEALTHY_FORMULA if c in pbc)
    out["healthy_smear_100_wbc"] = {"expected_flagged_cells": round(100 * rate, 2),
                                    "probability_red": round(1 - (1 - rate) ** 100, 4)}
    if "zenodo" in rows:
        flags = np.concatenate(list(rows["zenodo"].values())) >= 0.5
        out["zenodo_all_white_cells"] = {"n": int(flags.size), "flagged": round(float(flags.mean()), 4),
                                         "ci95": wilson(int(flags.sum()), int(flags.size))}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(max(0.0, centre - half)), 4), round(float(min(1.0, centre + half)), 4)]


def evaluate(task: str, models: dict[str, tuple[str, Path]]) -> dict:
    results = {}
    if task == "formula":
        sets = {"ku_test": cells("ku", "test", FIVE), "pbc": cells("pbc", "external", FIVE)}
        for label, (kind, path) in models.items():
            results[label] = {}
            for set_name, (paths, labels) in sets.items():
                names, probs = predict(kind, path, paths)
                results[label][set_name] = formula_scores(labels, names, probs)
            print(label, json.dumps(results[label]), flush=True)
        return results
    sets = {"ku_test": cells("ku", "test", ["Blast", *OTHERS]), "pbc": cells("pbc", "external", OTHERS),
            "zenodo": cells("zenodo", "external", ZENODO)}
    for label, (kind, path) in models.items():
        rows = {}
        for set_name, (paths, labels) in sets.items():
            names, probs = predict(kind, path, paths)
            pos = next(names.index(c) for c in POSITIVE if c in names)
            y = np.array(labels)
            rows[set_name] = {c: probs[y == c, pos] for c in dict.fromkeys(labels)}
        results[label] = blast_scores(rows)
        print(label, json.dumps(results[label]), flush=True)
    return results


NAMES_RU = {"Blast": "бласты", "Neutrophil": "нейтрофилы", "Lymphocyte": "лимфоциты", "Monocyte": "моноциты",
            "Eosinophil": "эозинофилы", "Basophil": "базофилы", "ReactiveLymphocyte": "реактивные лимфоциты",
            "ImmatureGranulocyte": "незрелые гранулоциты", "Erythroblast": "эритробласты",
            "Granulocyte": "гранулоциты"}


def markdown(task: str, results: dict) -> str:
    labels = list(results)
    if task == "formula":
        lines = ["# Лейкоцитарная формула на вырезках как в продукте", "",
                 "Детектор №0 → вырезка с полем 8 % → модель. KU — пациенты, которых не было в обучении; "
                 "PBC — другая лаборатория. В скобках 95 % интервал.", "",
                 "| Модель | KU: точность | KU: macro-F1 | PBC: точность | PBC: macro-F1 |", "|---|---|---|---|---|"]
        for m in labels:
            k, p = results[m]["ku_test"], results[m]["pbc"]
            lines.append(f"| {m} | {k['accuracy']:.3f} | {k['macro_f1']:.3f} ({k['macro_f1_ci95'][0]:.3f}–{k['macro_f1_ci95'][1]:.3f}) | "
                         f"{p['accuracy']:.3f} | {p['macro_f1']:.3f} ({p['macro_f1_ci95'][0]:.3f}–{p['macro_f1_ci95'][1]:.3f}) |")
        lines += ["", "Recall по классам, PBC:", "", "| Модель | " + " | ".join(FIVE) + " |", "|---|" + "---|" * len(FIVE)]
        for m in labels:
            r = results[m]["pbc"]["recall"]
            lines.append(f"| {m} | " + " | ".join(f"{r.get(c, 0):.2f}" for c in FIVE) + " |")
        return "\n".join(lines) + "\n"
    lines = ["# Сигнал «бласт / ALL-подобная клетка» на вырезках как в продукте", "",
             "Флаг — вероятность положительного класса ≥ 0,5 (в продукте это Red). "
             "KU — пациенты, которых не было в обучении; PBC — здоровые доноры другой лаборатории.", "",
             "| Клетки | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    rows = [("ku_test", "Blast", "KU: бласты (нужно найти)")]
    rows += [("ku_test", c, f"KU: {NAMES_RU[c]}") for c in OTHERS]
    rows += [("pbc", c, f"PBC: {NAMES_RU[c]}") for c in OTHERS]
    rows += [("zenodo", c, f"Zenodo (третья лаборатория): {NAMES_RU[c]}") for c in ZENODO]
    for set_name, cls, title in rows:
        vals = []
        for m in labels:
            cell = results[m].get(set_name, {}).get(cls)
            vals.append(f"{cell['flagged']:.1%} (n={cell['n']})" if cell else "—")
        lines.append(f"| {title} | " + " | ".join(vals) + " |")
    lines += ["", "| Здоровый мазок, 100 лейкоцитов | " + " | ".join(
        f"{results[m]['healthy_smear_100_wbc']['expected_flagged_cells']} клеток, Red {results[m]['healthy_smear_100_wbc']['probability_red']:.0%}"
        for m in labels) + " |"]
    if all("zenodo_all_white_cells" in results[m] for m in labels):
        lines.append("| Zenodo, все лейкоциты: доля флагов (95 %) | " + " | ".join(
            f"{results[m]['zenodo_all_white_cells']['flagged']:.1%} ({results[m]['zenodo_all_white_cells']['ci95'][0]:.1%}–"
            f"{results[m]['zenodo_all_white_cells']['ci95'][1]:.1%})" for m in labels) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=("formula", "blast"))
    ap.add_argument("--candidate", type=Path, action="append", default=[])
    ap.add_argument("--keras-candidate", type=Path, action="append", default=[])
    ap.add_argument("--no-keras", action="store_true", help="skip the registered Keras model")
    ap.add_argument("--label", default=None, help="file name for the report (default: the task)")
    args = ap.parse_args(argv)
    models = dict(REGISTERED[args.task])
    if args.no_keras:
        models = {k: v for k, v in models.items() if v[0] != "keras"}
    for path in args.candidate:
        models[f"кандидат {path.parent.name}"] = ("pt", path.resolve())
    for path in args.keras_candidate:
        models[f"кандидат {path.parent.name}"] = ("keras", path.resolve())
    results = evaluate(args.task, models)
    OUT.mkdir(parents=True, exist_ok=True)
    name = args.label or args.task
    (OUT / f"{name}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "task": args.task,
        "crops_manifest": json.loads((CROPS / "manifest.json").read_text(encoding="utf-8"))["recipe"],
        "models": {k: {"kind": v[0], "path": v[1].resolve().relative_to(ROOT).as_posix()} for k, v in models.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"{name}.md").write_text(markdown(args.task, results), encoding="utf-8")
    print((OUT / f"{name}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
