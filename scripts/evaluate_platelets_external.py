"""Platelet outlier models (#6, #14) on healthy donors' platelets from another laboratory.

    python scripts/evaluate_platelets_external.py [--n 500]

The thresholds of #6 and #14 were set on 38 BCCD platelet crops. PBC
(Barcelona) has a platelet class from healthy donors: every outlier call
there is a false alarm, and in the product an outlier makes the case Yellow.
Product path: detector #0 finds the platelet nearest the centre of each
picture, the crop gets the product's 25 % margin, both autoencoders score it
against their own registered threshold.

Writes reports/evaluation_external/platelets_pbc.json and .md.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

PBC = ROOT / "data" / "raw" / "pbc" / "platelet"
OUT = ROOT / "reports" / "evaluation_external"
PADDING = 0.25


def central_platelet(result, width: int, height: int):
    if result.boxes is None:
        return None
    best, best_d = None, None
    for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)):
        if result.names[int(cls)] != "Platelets":
            continue
        d = ((box[0] + box[2]) / 2 - width / 2) ** 2 + ((box[1] + box[3]) / 2 - height / 2) ** 2
        if best_d is None or d < best_d:
            best, best_d = tuple(int(round(v)) for v in box), d
    return best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    import keras_supervisor_pipeline as ks

    detector = YOLO(str(ps.resolve_checkpoint(None, ps.DETECTOR_CANDIDATES, "detector")))
    pt = ps.PlateletAnomalyModel(ps.resolve_checkpoint(None, ps.PLATELET_CANDIDATES, "platelets"), torch.device("cpu"))
    k_dir = ROOT / "models" / "checkpoints_keras" / "14_platelet_autoencoder"
    threshold = json.loads((k_dir / "threshold.json").read_text(encoding="utf-8"))
    keras = ks.KerasPlateletAutoencoder(tf, k_dir / "best.keras", threshold, "/CPU:0", ps.sha256_file(k_dir / "best.keras"))

    files = sorted(PBC.glob("*.jpg"))
    files = random.Random(0).sample(files, min(args.n, len(files)))
    crops_pt, crops_k, missed = [], [], 0
    for path in files:
        image = ps.imread_unicode(path)
        result = detector.predict(source=image, conf=0.25, device="cpu", verbose=False)[0]
        box = central_platelet(result, image.shape[1], image.shape[0])
        if box is None:
            missed += 1
            continue
        crops_pt.append(ps.crop_detection(image, box, PADDING, pt.image_size))
        h, w = image.shape[:2]
        pad = max(2, round(max(box[2] - box[0], box[3] - box[1]) * PADDING))
        crops_k.append(image[max(0, box[1] - pad):min(h, box[3] + pad), max(0, box[0] - pad):min(w, box[2] + pad)])
    s_pt = np.array(pt.score(crops_pt, 64))
    s_k = np.array(keras.score(crops_k, 64))
    out = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "PBC platelet class (healthy donors), Acevedo et al. 2020, CC BY 4.0",
        "pictures": len(files), "platelet_found": len(crops_pt), "no_platelet_found": missed,
        "pytorch_6": {"threshold": pt.threshold, "outlier_rate": round(float(np.mean(s_pt > pt.threshold)), 4),
                      "median_mse": float(np.median(s_pt)), "p95_mse": float(np.percentile(s_pt, 95))},
        "keras_14": {"threshold": keras.threshold, "outlier_rate": round(float(np.mean(s_k > keras.threshold)), 4),
                     "median_mse": float(np.median(s_k)), "p95_mse": float(np.percentile(s_k, 95))},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "platelets_pbc.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    lines = ["# Тромбоциты №6 и №14 на здоровых тромбоцитах другой лаборатории", "",
             f"PBC (Барселона, здоровые доноры): {len(files)} снимков, тромбоцит найден детектором на {len(crops_pt)}. "
             "Любой «выброс» здесь — ложная тревога (в продукте это Yellow).", "",
             "| Модель | Порог (MSE) | Медиана MSE | 95-й процентиль | Доля «выбросов» |", "|---|---|---|---|---|"]
    for label, key in (("№6 PyTorch", "pytorch_6"), ("№14 Keras", "keras_14")):
        r = out[key]
        lines.append(f"| {label} | {r['threshold']:.5f} | {r['median_mse']:.5f} | {r['p95_mse']:.5f} | {r['outlier_rate']:.1%} |")
    lines += ["", "Пороги поставлены по 38 тромбоцитам BCCD. Если доля «выбросов» на здоровых клетках другой "
              "лаборатории высока, порог нужно калибровать на своих снимках.", ""]
    (OUT / "platelets_pbc.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
