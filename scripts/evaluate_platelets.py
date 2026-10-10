"""Platelet outlier models on normal platelets of three labs and on red-cell fragments.

    python scripts/evaluate_platelets.py [--pt-candidate path/best.pt] [--keras-candidate dir] [--label platelets]

Sets (scripts/prepare_platelet_crops.py, product crops at 64 px):
  BCCD test, Zenodo test    held-out normal platelets of the training labs
  PBC                       healthy donors of a third lab, never trained on
  schistocytes              red-cell fragments: not a normal platelet
An outlier is a reconstruction MSE above the model's own threshold. On the
normal sets every outlier is a false alarm (Yellow in the product); on the
schistocytes a high share means the model reacts to something foreign.
Writes reports/evaluation_platelets/<label>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

DATA = ROOT / "data" / "processed" / "platelet_crops"
OUT = ROOT / "reports" / "evaluation_platelets"


def sets_for(data: Path) -> dict:
    """The evaluation sets of a prepared folder (platelet_crops or platelet_crops_v3)."""
    if (data / "external" / "raabin").exists():          # third candidate: PBC is in the reference
        return {
            "bccd_test": sorted((data / "test" / "reference").glob("bccd_*.png")),
            "zenodo_test": sorted((data / "test" / "reference").glob("zen_*.png")),
            "pbc_test": sorted((data / "test" / "reference").glob("pbc_*.png")),
            "raabin_unseen": sorted((data / "external" / "raabin").glob("*.png")),
            "schistocytes": sorted((data / "probe" / "schistocyte").glob("*.png")),
            "ku_giant": sorted((data / "probe" / "ku_giant").glob("*.png")),
            "ku_cluster": sorted((data / "probe" / "ku_cluster").glob("*.png")),
            "pbc_centre": sorted((data / "probe" / "pbc_centre").glob("*.png")),
        }
    return {
        "bccd_test": sorted((data / "test" / "reference").glob("bccd_*.png")),
        "zenodo_test": sorted((data / "test" / "reference").glob("zen_*.png")),
        "pbc_third_lab": sorted((data / "external" / "pbc").glob("*.png")),
        "schistocytes": sorted((data / "probe" / "schistocyte").glob("*.png")),
    }


NAMES_RU = {"bccd_test": "BCCD, отложенные (норма)", "zenodo_test": "Zenodo, отложенные (норма)",
            "pbc_third_lab": "PBC, третья лаборатория (норма)", "schistocytes": "Шизоциты (не тромбоцит)",
            "pbc_test": "PBC, отложенные (норма, рамки TXL-PBC)", "raabin_unseen": "Raabin, четвёртая лаборатория (норма)",
            "ku_giant": "KU, гигантские тромбоциты (аномалия)", "ku_cluster": "KU, скопления тромбоцитов (аномалия)",
            "pbc_centre": "PBC, центральные квадраты (как у второго кандидата)"}


def pt_scorer(path: Path):
    model = ps.PlateletAnomalyModel(path, torch.device("cpu"))
    return (lambda crops: np.array(model.score(crops, 128))), model.threshold


def keras_scorer(folder: Path):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import keras_supervisor_pipeline as ks

    threshold = json.loads((folder / "threshold.json").read_text(encoding="utf-8"))
    model = ks.KerasPlateletAutoencoder(tf, folder / "best.keras", threshold, "/CPU:0", ps.sha256_file(folder / "best.keras"))
    return (lambda crops: np.array(model.score(crops, 128))), model.threshold


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pt-candidate", type=Path, action="append", default=[])
    ap.add_argument("--keras-candidate", type=Path, action="append", default=[], help="folder with best.keras and threshold.json")
    ap.add_argument("--label", default="platelets")
    ap.add_argument("--data", type=Path, default=DATA, help="prepared crops (platelet_crops or platelet_crops_v3)")
    args = ap.parse_args(argv)
    sets = {k: v for k, v in sets_for(args.data.resolve()).items() if v}
    models = {"#6 PyTorch": ("pt", ROOT / "models/checkpoints/6 platelets_nn/best.pt"),
              "#14 Keras": ("keras", ROOT / "models/checkpoints_keras/14_platelet_autoencoder")}
    for p in args.pt_candidate:
        models[f"кандидат {p.parent.name}"] = ("pt", p.resolve())
    for p in args.keras_candidate:
        models[f"кандидат {p.name}"] = ("keras", p.resolve())
    crops = {name: [cv2.imread(str(f)) for f in files] for name, files in sets.items()}
    results = {}
    for label, (kind, path) in models.items():
        score, threshold = pt_scorer(path) if kind == "pt" else keras_scorer(path)
        results[label] = {"threshold": float(threshold)}
        for name, images in crops.items():
            s = score(images)
            results[label][name] = {"n": len(images), "outlier_rate": round(float(np.mean(s > threshold)), 4),
                                    "median_mse": float(np.median(s))}
        print(label, json.dumps(results[label]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {k: v[1].relative_to(ROOT).as_posix() for k, v in models.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    labels = list(results)
    lines = ["# Модели тромбоцитов: доля «выбросов»", "",
             "Вырезки как в продукте (рамка + 25 %, 64 px). На нормальных тромбоцитах любой выброс — ложная тревога; "
             "на шизоцитах высокая доля значит, что модель замечает чужое.", "",
             "| Набор | n | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
    for name in sets:
        n = results[labels[0]][name]["n"]
        lines.append(f"| {NAMES_RU[name]} | {n} | " + " | ".join(f"{results[m][name]['outlier_rate']:.1%}" for m in labels) + " |")
    (OUT / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
