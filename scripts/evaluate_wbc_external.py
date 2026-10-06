"""WBC formula models on another laboratory's cells (external test, plan §3).

    python scripts/evaluate_wbc_external.py                      # registered #5 and #13 on PBC
    python scripts/evaluate_wbc_external.py --pt path/best.pt --label candidate

PBC (Acevedo et al. 2020, Hospital Clinic of Barcelona, CellaVision DM96)
was never used to train #5 or #13, so it shows how the formula transfers to
a different microscope, stain and lab. Only the five classes both share are
scored. PBC has no patient IDs, so the 95 % intervals resample cells and are
optimistic; say so wherever they are shown.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
DEFAULT_FOLDER = PROJECT_ROOT / "data" / "raw" / "pbc"
OUT = PROJECT_ROOT / "reports" / "evaluation_external"
CLASSES = ("Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil")
FOLDERS = {"basophil": "Basophil", "eosinophil": "Eosinophil", "lymphocyte": "Lymphocyte",
           "monocyte": "Monocyte", "neutrophil": "Neutrophil"}


def collect(folder: Path, per_class: int | None, seed: int = 0) -> tuple[list[Path], np.ndarray]:
    rng = np.random.default_rng(seed)
    paths, labels = [], []
    for sub, name in FOLDERS.items():
        files = sorted(p for p in (folder / sub).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and not p.name.startswith("._"))
        if per_class and len(files) > per_class:
            files = [files[i] for i in sorted(rng.choice(len(files), per_class, replace=False))]
        paths += files
        labels += [CLASSES.index(name)] * len(files)
    return paths, np.array(labels)


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per = {}
    f1s = []
    for i, name in enumerate(CLASSES):
        tp = cm[i, i]
        fp, fn = cm[:, i].sum() - tp, cm[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per[name] = {"precision": round(float(precision), 4), "recall": round(float(recall), 4), "f1": round(float(f1), 4),
                     "support": int(cm[i, :].sum())}
    return {"accuracy": float(np.trace(cm) / cm.sum()), "macro_f1": float(np.mean(f1s)), "per_class": per,
            "confusion": cm.tolist()}


def bootstrap(y, pred, rounds=500, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = [scores(y[idx], pred[idx])["macro_f1"] for idx in (rng.integers(0, len(y), len(y)) for _ in range(rounds))]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def predict_pytorch(checkpoint: Path, paths: list[Path]) -> np.ndarray:
    import torch
    from PIL import Image

    from export_pytorch_test_predictions import evaluation_transform, load_checkpoint

    model, ck = load_checkpoint(checkpoint)
    order = [list(ck["class_names"]).index(c) for c in CLASSES]
    tf = evaluation_transform(ck)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            batch = []
            for p in paths[i:i + 64]:
                with Image.open(p) as im:
                    batch.append(tf(im.convert("RGB")))
            out.append(torch.softmax(model(torch.stack(batch)), 1)[:, order].numpy())
    return np.concatenate(out)


def predict_keras(checkpoint: Path, paths: list[Path], size: int = 128) -> np.ndarray:
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    model = tf.keras.models.load_model(checkpoint, compile=False)
    meta = json.loads((checkpoint.parent / "metadata.json").read_text(encoding="utf-8")) if (checkpoint.parent / "metadata.json").exists() else {}
    names = meta.get("class_names") or list(CLASSES)
    order = [names.index(c) for c in CLASSES]
    out = []
    for i in range(0, len(paths), 32):
        imgs = []
        for p in paths[i:i + 32]:
            im = tf.io.decode_image(tf.io.read_file(str(p)), channels=3, expand_animations=False)
            im = tf.image.resize(im, (size, size), method="bilinear", antialias=True)
            imgs.append(tf.cast(tf.clip_by_value(tf.round(im), 0.0, 255.0), tf.float32))
        out.append(model.predict(tf.stack(imgs), verbose=0)[:, order])
    return np.concatenate(out)


def evaluate(label: str, kind: str, checkpoint: Path, folder: Path, per_class: int | None) -> dict:
    paths, y = collect(folder, per_class)
    probs = predict_pytorch(checkpoint, paths) if kind == "pytorch" else predict_keras(checkpoint, paths)
    pred = probs.argmax(1)
    result = {
        "label": label, "stack": kind,
        "checkpoint": checkpoint.relative_to(PROJECT_ROOT).as_posix() if checkpoint.is_relative_to(PROJECT_ROOT) else str(checkpoint),
        "test_set": "PBC (Acevedo et al. 2020), 5 shared classes",
        "cells": int(len(y)), "evaluated_at": datetime.now(timezone.utc).isoformat(),
        **scores(y, pred), "macro_f1_95ci_cells": bootstrap(y, pred),
        "note": "No patient IDs in PBC: intervals resample cells and are optimistic.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def table() -> str:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))]
    rows = [r for r in rows if "macro_f1_95ci_cells" in r]   # five-class reports only
    lines = ["# Формула лейкоцитов на чужих клетках (PBC, Барселона)", "",
             "Внешний тест: эти клетки модели не видели. Интервалы по клеткам (пациентов в PBC нет) — оптимистичные.", "",
             "| Модель | Клеток | Macro-F1 | Точность | " + " | ".join(f"Recall {c}" for c in CLASSES) + " |",
             "|---|---|---|---|" + "---|" * len(CLASSES)]
    for r in rows:
        ci = r["macro_f1_95ci_cells"]
        lines.append(f"| {r['label']} | {r['cells']} | {r['macro_f1']:.3f} ({ci[0]:.2f}–{ci[1]:.2f}) | {r['accuracy']:.3f} | "
                     + " | ".join(f"{r['per_class'][c]['recall']:.2f}" for c in CLASSES) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--per-class", type=int, default=None, help="cap cells per class (faster)")
    parser.add_argument("--pt", type=Path)
    parser.add_argument("--keras", type=Path)
    parser.add_argument("--label")
    args = parser.parse_args(argv)
    jobs = []
    if args.pt:
        jobs.append((args.label or "pytorch_candidate", "pytorch", args.pt))
    if args.keras:
        jobs.append((args.label or "keras_candidate", "keras", args.keras))
    if not jobs:
        registry = json.loads((PROJECT_ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))
        for m in registry["models"]:
            if m["model_number"] == 5:
                jobs.append(("registered_5_pytorch", "pytorch", PROJECT_ROOT / m["checkpoint_path"]))
            if m["model_number"] == 13:
                jobs.append(("registered_13_keras", "keras", PROJECT_ROOT / m["checkpoint_path"]))
    for label, kind, ck in jobs:
        r = evaluate(label, kind, ck, args.folder, args.per_class)
        print(f"{label}: macro-F1 {r['macro_f1']:.3f}, accuracy {r['accuracy']:.3f} on {r['cells']} cells")
    (OUT / "README.md").write_text(table(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
