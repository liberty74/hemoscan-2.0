"""ALL-vs-HEM models on patients they have never seen (audit D01, plan §3.3).

    python scripts/evaluate_leukemia_unseen.py                       # registered #4 and #12
    python scripts/evaluate_leukemia_unseen.py --pt models/candidates/4_leukemia/best.pt --label candidate

Default test folder: the C-NMC preliminary test set (28 subjects that are not
in the C-NMC training data; scripts/fetch_cnmc_hf.py prelim). The old split
mixed one patient's cells across train and test, so the registered scores
describe memorised patients. This is the honest number.

Metrics treat ALL as positive at the registered 0.5 threshold. 95 % intervals
come from resampling *patients* (cells of one patient are not independent).
Writes reports/evaluation_unseen/<label>.json and a combined Markdown table.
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
DEFAULT_FOLDER = PROJECT_ROOT / "data" / "raw" / "c_nmc_prelim_test"
OUT = PROJECT_ROOT / "reports" / "evaluation_unseen"
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png"}


def excluded_subjects(folder: Path) -> set[str]:
    """Subjects whose cells also appear in the training data (found by
    prepare_leukemia_dataset.pixel_near_duplicate_pairs): the same person under
    another ID. They are dropped whole — they are not unseen."""

    leaked = folder / "LEAKED_INTO_TRAIN.json"
    if not leaked.exists():
        return set()
    return {Path(name).stem.split("_")[1] for name in json.loads(leaked.read_text(encoding="utf-8"))}


def collect(folder: Path) -> tuple[list[Path], np.ndarray, list[str]]:
    skip = excluded_subjects(folder)
    paths, labels, subjects = [], [], []
    for label, name in ((1, "all"), (0, "hem")):
        for path in sorted((folder / name).rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                parts = path.stem.split("_")
                subject = parts[1] if len(parts) > 1 else path.stem
                if subject in skip:
                    continue
                paths.append(path)
                labels.append(label)
                subjects.append(subject)
    if not paths:
        raise SystemExit(f"no images under {folder}/all or {folder}/hem")
    return paths, np.array(labels), subjects


def auc(y: np.ndarray, score: np.ndarray) -> float | None:
    pos, neg = score[y == 1], score[y == 0]
    if not len(pos) or not len(neg):
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    values = np.concatenate([pos, neg])
    for v in np.unique(values):
        tie = values == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(y: np.ndarray, p_all: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p_all >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    prec_all = tp / (tp + fp) if tp + fp else 0.0
    prec_hem = tn / (tn + fn) if tn + fn else 0.0
    f1_all = 2 * prec_all * (sens or 0) / (prec_all + (sens or 0)) if prec_all + (sens or 0) else 0.0
    f1_hem = 2 * prec_hem * (spec or 0) / (prec_hem + (spec or 0)) if prec_hem + (spec or 0) else 0.0
    return {
        "cells": int(len(y)),
        "accuracy": (tp + tn) / len(y),
        "sensitivity_all": sens,
        "specificity_hem": spec,
        "balanced_accuracy": (sens + spec) / 2 if sens is not None and spec is not None else None,
        "macro_f1": (f1_all + f1_hem) / 2,
        "auc": auc(y, p_all),
        "confusion": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
    }


def patient_bootstrap(y, p_all, subjects, *, rounds: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ids = sorted(set(subjects))
    index = {s: np.flatnonzero(np.array(subjects) == s) for s in ids}
    draws = {"balanced_accuracy": [], "auc": [], "sensitivity_all": [], "specificity_hem": []}
    for _ in range(rounds):
        chosen = np.concatenate([index[s] for s in rng.choice(ids, size=len(ids), replace=True)])
        m = metrics(y[chosen], p_all[chosen])
        for key in draws:
            if m[key] is not None:
                draws[key].append(m[key])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items() if v}


def predict_pytorch(checkpoint: Path, paths: list[Path]) -> np.ndarray:
    import torch

    from export_pytorch_test_predictions import evaluation_transform, load_checkpoint

    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))
    model, ck = load_checkpoint(checkpoint)
    index_all = list(ck["class_names"]).index("all")
    tf = evaluation_transform(ck)
    from PIL import Image

    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            batch = []
            for path in paths[i:i + 64]:
                with Image.open(path) as image:
                    batch.append(tf(image.convert("RGB")))
            out.append(torch.softmax(model(torch.stack(batch)), dim=1)[:, index_all].numpy())
    return np.concatenate(out)


def predict_keras(checkpoint: Path, paths: list[Path], class_names=("all", "hem"), size: int = 128) -> np.ndarray:
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    model = tf.keras.models.load_model(checkpoint, compile=False)
    index_all = list(class_names).index("all")
    out = []
    for i in range(0, len(paths), 32):
        images = []
        for path in paths[i:i + 32]:
            image = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
            image = tf.image.resize(image, (size, size), method="bilinear", antialias=True)
            images.append(tf.cast(tf.clip_by_value(tf.round(image), 0.0, 255.0), tf.float32))
        out.append(model.predict(tf.stack(images), verbose=0)[:, index_all])
    return np.concatenate(out)


def evaluate(label: str, kind: str, checkpoint: Path, folder: Path) -> dict:
    paths, y, subjects = collect(folder)
    p_all = predict_pytorch(checkpoint, paths) if kind == "pytorch" else predict_keras(checkpoint, paths)
    result = {
        "label": label,
        "stack": kind,
        "checkpoint": checkpoint.relative_to(PROJECT_ROOT).as_posix() if checkpoint.is_relative_to(PROJECT_ROOT) else str(checkpoint),
        "test_folder": folder.relative_to(PROJECT_ROOT).as_posix() if folder.is_relative_to(PROJECT_ROOT) else str(folder),
        "subjects": len(set(subjects)),
        "excluded_subjects": sorted(excluded_subjects(folder)),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "threshold": 0.5,
        **metrics(y, p_all),
        "patient_bootstrap_95ci": patient_bootstrap(y, p_all, subjects),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def table() -> str:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))]
    lines = [
        "# ALL против HEM на незнакомых пациентах",
        "",
        "Предварительный тест C-NMC: пациенты, которых нет в обучающих данных. Пациент 55 исключён: его клетки есть "
        "в обучении под номером 51 (тот же человек). 95 % интервал — по пациентам.",
        "",
        "| Модель | Пациентов / клеток | Чувствительность ALL | Специфичность | Сбаланс. точность | AUC |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        ci = r["patient_bootstrap_95ci"]

        def cell(key):
            value = r.get(key)
            if value is None:
                return "—"
            band = ci.get(key)
            return f"{value:.3f}" + (f" ({band[0]:.2f}–{band[1]:.2f})" if band else "")

        lines.append(
            f"| {r['label']} | {r['subjects']} / {r['cells']} | {cell('sensitivity_all')} | {cell('specificity_hem')} | "
            f"{cell('balanced_accuracy')} | {cell('auc')} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--pt", type=Path, help="a PyTorch checkpoint to evaluate instead of the registered ones")
    parser.add_argument("--keras", type=Path, help="a Keras checkpoint to evaluate instead of the registered ones")
    parser.add_argument("--label", default=None)
    args = parser.parse_args(argv)

    jobs = []
    if args.pt:
        jobs.append((args.label or "pytorch_candidate", "pytorch", args.pt))
    if args.keras:
        jobs.append((args.label or "keras_candidate", "keras", args.keras))
    if not jobs:
        registry = json.loads((PROJECT_ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))
        for model in registry["models"]:
            if model["model_number"] == 4:
                jobs.append(("registered_4_pytorch", "pytorch", PROJECT_ROOT / model["checkpoint_path"]))
            if model["model_number"] == 12:
                jobs.append(("registered_12_keras", "keras", PROJECT_ROOT / model["checkpoint_path"]))
    for label, kind, checkpoint in jobs:
        r = evaluate(label, kind, checkpoint, args.folder)
        print(f"{label}: balanced acc {r['balanced_accuracy']:.3f}, AUC {r['auc']:.3f}, "
              f"sens {r['sensitivity_all']:.3f}, spec {r['specificity_hem']:.3f} ({r['subjects']} patients)")
    (OUT / "README.md").write_text(table(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
