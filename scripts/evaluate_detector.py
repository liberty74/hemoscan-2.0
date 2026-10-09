"""Detector gate (#0/#8): mAP50 on the BCCD official test and held-out Zenodo fields.

    python scripts/evaluate_detector.py [--model LABEL=PATH ...] [--label detector]

PATH is a YOLO .pt file or an Ultralytics TensorFlow SavedModel directory. All models
run with the same square 640 letterbox, batch 1 (rect=False).
Default models: registered #0 and #8. Both tests run at imgsz 640, as in the
product (data/processed/detector_mix/test_bccd.yaml, test_zenodo.yaml from
scripts/prepare_detector_data.py). Writes reports/evaluation_detector/<label>.json and .md.
Gate: docs/hemoscan_2_0/RETRAINING_GATES.md, detector section.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIX = ROOT / "data" / "processed" / "detector_mix"
OUT = ROOT / "reports" / "evaluation_detector"
TESTS = {"bccd_test": MIX / "test_bccd.yaml", "zenodo_test": MIX / "test_zenodo.yaml"}
NAMES_RU = {"bccd_test": "BCCD, официальный тест", "zenodo_test": "Zenodo, отложенные кадры"}
REGISTERED = {
    "#0 PyTorch": ROOT / "models/checkpoints/bccd_yolov8n_baseline/weights/best.pt",
    "#8 TensorFlow": ROOT / "models/checkpoints_keras/8_yolo_detector/saved_model",
}


def evaluate(path: Path, data: Path) -> dict:
    from ultralytics import YOLO

    if path.is_dir() and not path.name.endswith("_saved_model"):
        # Ultralytics recognises a SavedModel by the folder suffix; the slot folder is "saved_model"
        staged = Path(tempfile.mkdtemp()) / "best_saved_model"
        shutil.copytree(path, staged)
        path = staged
    model = YOLO(str(path), task="detect")
    # one protocol for every format: square 640 letterbox (exported models cannot run rectangular batches)
    m = model.val(data=str(data), split="val", imgsz=640, batch=1, rect=False, device="cpu",
                  plots=False, verbose=False, workers=0)
    names = m.names
    return {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4),
            "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
            "per_class_map50": {names[int(c)]: round(float(v), 4) for c, v in zip(m.box.ap_class_index, m.box.ap50)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", default=[], help="LABEL=PATH; replaces the registered pair when given")
    ap.add_argument("--label", default="detector")
    args = ap.parse_args(argv)
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    models = dict(REGISTERED)
    if args.model:
        models = {}
        for item in args.model:
            label, _, path = item.partition("=")
            models[label] = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path)
    results = {}
    for label, path in models.items():
        results[label] = {name: evaluate(path, data) for name, data in TESTS.items()}
        print(label, json.dumps(results[label]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "imgsz": 640,
        "models": {k: v.relative_to(ROOT).as_posix() for k, v in models.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    labels = list(results)
    lines = ["# Детектор: mAP50 на отложенных кадрах (imgsz 640)", "",
             "| Набор | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for name in TESTS:
        lines.append(f"| {NAMES_RU[name]} | " + " | ".join(f"{results[m][name]['map50']:.3f}" for m in labels) + " |")
    for cls in ("RBC", "WBC", "Platelets"):
        for name in TESTS:
            lines.append(f"| {cls}, {NAMES_RU[name]} | "
                         + " | ".join(f"{results[m][name]['per_class_map50'].get(cls, float('nan')):.3f}" for m in labels) + " |")
    (OUT / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
