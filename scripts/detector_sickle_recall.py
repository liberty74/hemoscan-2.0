"""How many of the authors' boxed sickle cells a detector finds (audit D11).

    python scripts/detector_sickle_recall.py [--model LABEL=PATH ...] [--label detector_sickle]

On the Uganda pictures (scripts/prepare_sickle_uganda.py) every sickle cell
the authors boxed is looked for among the detector's RBC boxes: found if a box
has its centre inside the authors' box and IoU >= 0.2 (the match the crop
dataset uses), "touched" if any RBC box has its centre inside. A cell the
detector does not find never reaches the sickle classifier, so this bounds the
product's sensitivity whatever the classifier does. imgsz 1600 as in the data
preparation (at the product's 640 these photographs are too small).
Writes reports/evaluation_detector/<label>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402
import prepare_sickle_uganda as prep  # noqa: E402

OUT = ROOT / "reports" / "evaluation_detector"


def recall(path: Path, split: str = "all") -> dict:
    from ultralytics import YOLO

    detector = YOLO(str(path))
    raw = prep.RAW / "Positive"
    pictures = sorted((raw / "Labelled").glob("*.jpg"), key=lambda p: int(p.stem))
    if split != "all":
        # the blocks of scripts/prepare_sickle_uganda.py
        split_of = prep.split_blocks([int(p.stem) for p in pictures])
        pictures = [p for p in pictures if split_of[int(p.stem)] == split]
    found = touched = total = 0
    for labelled_path in pictures:
        labelled = ps.imread_unicode(labelled_path)
        clean = ps.imread_unicode(raw / "Unlabelled" / labelled_path.name)
        if clean.shape != labelled.shape:
            clean = cv2.resize(clean, (labelled.shape[1], labelled.shape[0]), interpolation=cv2.INTER_AREA)
        drawn = prep.drawn_boxes(labelled, clean)
        boxes = prep.rbc_boxes(detector, clean)
        for d in drawn:
            inside = [b for b in boxes if d[0] <= (b[0] + b[2]) / 2 <= d[2] and d[1] <= (b[1] + b[3]) / 2 <= d[3]]
            total += 1
            touched += bool(inside)
            found += any(prep.iou(b, d) >= prep.MATCH_IOU for b in inside)
    return {"split": split, "pictures": len(pictures), "boxed_sickle_cells": total, "found": found, "found_rate": round(found / total, 4),
            "touched": touched, "touched_rate": round(touched / total, 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", default=[], help="LABEL=PATH (.pt)")
    ap.add_argument("--label", default="detector_sickle")
    ap.add_argument("--split", choices=("all", "train", "val", "test"), default="all",
                    help="only pictures of this split of the sickle data (the D11 gate uses test)")
    args = ap.parse_args(argv)
    models = {"#0 (реестр)": ROOT / "models/checkpoints/bccd_yolov8n_baseline/weights/best.pt"}
    for item in args.model:
        label, _, path = item.partition("=")
        models[label] = (ROOT / path).resolve()
    results = {}
    for label, path in models.items():
        results[label] = recall(path, args.split)
        print(label, json.dumps(results[label]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "imgsz": prep.IMGSZ,
        "models": {k: v.relative_to(ROOT).as_posix() for k, v in models.items()}, "results": results},
        ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# Детектор и серповидные клетки (снимки из Уганды, рамки авторов)", "",
             "Найдена — рамка RBC с центром внутри рамки авторов и IoU ≥ 0,2; задета — есть хоть одна рамка RBC с центром внутри.", "",
             "| Модель | Рамок авторов | Найдено | Задето |", "|---|---|---|---|"]
    for label, r in results.items():
        lines.append(f"| {label} | {r['boxed_sickle_cells']} | {r['found_rate']:.1%} | {r['touched_rate']:.1%} |")
    (OUT / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
