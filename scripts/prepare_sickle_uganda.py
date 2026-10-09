"""Sickle-cell crops from the Uganda smear photographs, cut like the product (models #1/#9).

    python scripts/prepare_sickle_uganda.py

Source: Kaggle "Sickle Cell Disease Dataset" (Tushabe F. et al., Soroti
University; Kumi Hospital and Soroti Regional Referral Hospital, Uganda;
140 patients, Field and Leishman stains; ODbL 1.0 / DbCL), unpacked into
data/raw/sickle_uganda/{Negative/Clear, Positive/Labelled, Positive/Unlabelled}.

Positive pictures come twice: with black boxes drawn round the sickle cells
the authors saw (Labelled) and without (Unlabelled). The boxes are recovered
as the difference of the two (the Unlabelled copy is resized to the Labelled
one when the authors stored it at full camera resolution). Every crop then
comes from detector #0 run on the clean picture (imgsz 1600: at the product's
640 these photographs show red cells of about 20 px and the detector finds
almost none), cut with the product's red-cell crop (box + 8 %, square, 128 px):
  sickle      the detector box that best matches a drawn box
  unboxed     red cells of positive pictures clear of every drawn box (the
              authors may not have boxed every sickle cell: noisy "not sickle")
  negative    red cells of negative pictures
Detector boxes near a drawn box that are not its match are left out.

Split: pictures are numbered in shooting order and neighbours repeat one smear,
so pictures go in blocks of 10 consecutive numbers; blocks are split 70/15/15
(seed 2026) separately for positive and negative pictures. No patient numbers
are published, so one patient may still fall on both sides.

Writes data/processed/sickle_uganda/{train,val,test}/{sickle,unboxed,negative}/*.png,
crops.csv (picture, block, box, kind) and dataset_manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

RAW = ROOT / "data" / "raw" / "sickle_uganda"
ARCHIVE = ROOT / "data" / "interim" / "sickle_uganda_kaggle.zip"
OUT = ROOT / "data" / "processed" / "sickle_uganda"
DETECTOR = ROOT / "models" / "checkpoints" / "bccd_yolov8n_baseline" / "weights" / "best.pt"
IMGSZ = 1600
CONFIDENCE = 0.25          # the product's detector_confidence
PADDING = 0.08             # the product's rbc_crop_padding
SIZE = 128
BLOCK = 10
SEED = 2026
MATCH_IOU = 0.2


def drawn_boxes(labelled: np.ndarray, clean: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Black rectangles present in the Labelled copy and absent from the clean one."""
    diff = np.abs(labelled.astype(np.int16) - clean.astype(np.int16)).sum(axis=2)
    mask = ((diff > 90) & (labelled.max(axis=2) < 80)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for x, y, w, h, area in stats[1:]:
        # a drawn box is a thin outline: large extent, few pixels
        if w >= 10 and h >= 10 and area < 0.6 * w * h:
            out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def iou(a: tuple, b: tuple) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def near(box: tuple, drawn: tuple, margin: float = 0.2) -> bool:
    w, h = drawn[2] - drawn[0], drawn[3] - drawn[1]
    grown = (drawn[0] - margin * w, drawn[1] - margin * h, drawn[2] + margin * w, drawn[3] + margin * h)
    return iou(box, grown) > 0.0


def rbc_boxes(detector, image: np.ndarray) -> list[tuple[int, int, int, int]]:
    result = detector.predict(source=image, conf=CONFIDENCE, imgsz=IMGSZ, device="cpu", verbose=False)[0]
    boxes = []
    for xyxy, cls in zip(result.boxes.xyxy.numpy(), result.boxes.cls.numpy()):
        if result.names[int(cls)] == "RBC":
            boxes.append(tuple(int(round(v)) for v in xyxy))
    return boxes


def split_blocks(ids: list[int]) -> dict[int, str]:
    blocks = sorted({i // BLOCK for i in ids})
    random.Random(SEED).shuffle(blocks)
    n = len(blocks)
    split_of_block = {b: ("train" if k < 0.7 * n else "val" if k < 0.85 * n else "test") for k, b in enumerate(blocks)}
    return {i: split_of_block[i // BLOCK] for i in ids}


def main() -> int:
    from ultralytics import YOLO

    detector = YOLO(str(DETECTOR))
    if OUT.exists():
        shutil.rmtree(OUT)
    counts: Counter = Counter()
    rows = []

    def save(image: np.ndarray, box: tuple, split: str, kind: str, picture: str, k: int) -> None:
        crop = ps.crop_detection(image, box, PADDING, SIZE)
        if crop is None:
            return
        target = OUT / split / kind / f"{picture}_{k}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), crop)
        counts[f"{split}/{kind}"] += 1
        rows.append({"split": split, "kind": kind, "picture": picture, "block": picture.split("_")[0] + str(int(picture.split("_")[1]) // BLOCK),
                     "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "file": target.relative_to(OUT).as_posix()})

    positives = sorted(int(p.stem) for p in (RAW / "Positive" / "Labelled").glob("*.jpg"))
    pos_split = split_blocks(positives)
    for i in positives:
        labelled = ps.imread_unicode(RAW / "Positive" / "Labelled" / f"{i}.jpg")
        clean = ps.imread_unicode(RAW / "Positive" / "Unlabelled" / f"{i}.jpg")
        if clean.shape != labelled.shape:
            clean = cv2.resize(clean, (labelled.shape[1], labelled.shape[0]), interpolation=cv2.INTER_AREA)
        drawn = drawn_boxes(labelled, clean)
        boxes = rbc_boxes(detector, clean)
        counts["drawn_boxes"] += len(drawn)
        matched: set[int] = set()
        for d in drawn:
            scores = [(iou(b, d), k) for k, b in enumerate(boxes)
                      if d[0] <= (b[0] + b[2]) / 2 <= d[2] and d[1] <= (b[1] + b[3]) / 2 <= d[3]]
            best = max(scores, default=(0.0, -1))
            if best[0] >= MATCH_IOU and best[1] not in matched:
                matched.add(best[1])
            else:
                counts["drawn_boxes_without_detector_match"] += 1
        picture = f"pos_{i}"
        for k, b in enumerate(boxes):
            if k in matched:
                save(clean, b, pos_split[i], "sickle", picture, k)
            elif any(near(b, d) for d in drawn):
                counts["excluded_near_drawn_box"] += 1
            else:
                save(clean, b, pos_split[i], "unboxed", picture, k)
        counts[f"pictures/{pos_split[i]}/positive"] += 1

    negatives = sorted(int(p.stem) for p in (RAW / "Negative" / "Clear").glob("*.jpg"))
    neg_split = split_blocks(negatives)
    for i in negatives:
        image = ps.imread_unicode(RAW / "Negative" / "Clear" / f"{i}.jpg")
        for k, b in enumerate(rbc_boxes(detector, image)):
            save(image, b, neg_split[i], "negative", f"neg_{i}", k)
        counts[f"pictures/{neg_split[i]}/negative"] += 1

    with (OUT / "crops.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Kaggle florencetushabe/sickle-cell-disease-dataset (Tushabe F. et al., Uganda; ODbL 1.0 / DbCL 1.0)",
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() if ARCHIVE.exists() else None,
        "detector": {"path": DETECTOR.relative_to(ROOT).as_posix(), "sha256": ps.sha256_file(DETECTOR),
                     "imgsz": IMGSZ, "confidence": CONFIDENCE},
        "crop": {"padding": PADDING, "size": SIZE, "same_as": "pipeline_supervisor.crop_detection (red-cell crop)"},
        "labels": "sickle = detector box matching a drawn box (centre inside, IoU >= 0.2); unboxed = clear of every drawn box (+20 %); negative = negative pictures",
        "split": f"blocks of {BLOCK} consecutive picture numbers, 70/15/15, seed {SEED}, positive and negative separately",
        "counts": dict(sorted(counts.items())),
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
