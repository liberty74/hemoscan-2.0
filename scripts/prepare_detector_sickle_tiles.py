"""Detector data with elongated cells (audit D11): Uganda pictures as 640 px tiles.

    python scripts/prepare_detector_sickle_tiles.py

Gate: docs/hemoscan_2_0/RETRAINING_GATES.md, "Детектор и вытянутые клетки (D11)".
Pictures are split exactly as the sickle classifier's data (blocks of 10
consecutive numbers, scripts/prepare_sickle_uganda.py): train and val tiles
are written, test pictures are left for the gate. Labels:
  - sickle cells: the authors' drawn boxes, class RBC;
  - every other cell: the registered detector's boxes at imgsz 1600 (pseudo-
    labels), except boxes whose centre lies inside an authors' box.
Each picture is enlarged 1.6x (the scale imgsz 1600 gives at evaluation) and
cut into 640 px tiles (stride 480); a box is kept in a tile when at least
60 % of it is inside, clipped. Positive pictures keep every tile with a
sickle box and one other tile; negative pictures keep two tiles.
Writes data/processed/detector_sickle/{images,labels}/{train,val}/ugd_*.jpg|txt,
data.yaml (detector_mix + these tiles) and dataset_manifest.json.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402
import prepare_sickle_uganda as prep  # noqa: E402

OUT = ROOT / "data" / "processed" / "detector_sickle"
MIX = ROOT / "data" / "processed" / "detector_mix"
DETECTOR = ROOT / "models" / "checkpoints" / "bccd_yolov8n_baseline" / "weights" / "best.pt"
SCALE = 1.6
TILE = 640
STRIDE = 480
KEEP_FRACTION = 0.6
SEED = 2026


def all_boxes(detector, image) -> list[tuple[int, tuple[float, float, float, float]]]:
    result = detector.predict(source=image, conf=prep.CONFIDENCE, imgsz=prep.IMGSZ, device="cpu", verbose=False)[0]
    return [(int(c), tuple(float(v) for v in xyxy)) for xyxy, c in zip(result.boxes.xyxy.numpy(), result.boxes.cls.numpy())]


def tiles(width: int, height: int) -> list[tuple[int, int]]:
    xs = list(range(0, max(1, width - TILE) + 1, STRIDE))
    ys = list(range(0, max(1, height - TILE) + 1, STRIDE))
    if xs[-1] + TILE < width:
        xs.append(width - TILE)
    if ys[-1] + TILE < height:
        ys.append(height - TILE)
    return [(x, y) for y in ys for x in xs]


def in_tile(box, x0: int, y0: int):
    x1, y1, x2, y2 = box
    cx1, cy1, cx2, cy2 = max(x1, x0), max(y1, y0), min(x2, x0 + TILE), min(y2, y0 + TILE)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    if (cx2 - cx1) * (cy2 - cy1) < KEEP_FRACTION * (x2 - x1) * (y2 - y1):
        return None
    return cx1 - x0, cy1 - y0, cx2 - x0, cy2 - y0


def main() -> int:
    from ultralytics import YOLO

    detector = YOLO(str(DETECTOR))
    if OUT.exists():
        shutil.rmtree(OUT)
    rng = random.Random(SEED)
    counts: Counter = Counter()
    raw = prep.RAW

    jobs = []
    positives = sorted(int(p.stem) for p in (raw / "Positive" / "Labelled").glob("*.jpg"))
    for i, split in prep.split_blocks(positives).items():
        jobs.append(("pos", i, split))
    negatives = sorted(int(p.stem) for p in (raw / "Negative" / "Clear").glob("*.jpg"))
    for i, split in prep.split_blocks(negatives).items():
        jobs.append(("neg", i, split))

    for kind, i, split in jobs:
        if split == "test":
            counts[f"pictures_left_for_test/{kind}"] += 1
            continue
        if kind == "pos":
            labelled = ps.imread_unicode(raw / "Positive" / "Labelled" / f"{i}.jpg")
            image = ps.imread_unicode(raw / "Positive" / "Unlabelled" / f"{i}.jpg")
            if image.shape != labelled.shape:
                image = cv2.resize(image, (labelled.shape[1], labelled.shape[0]), interpolation=cv2.INTER_AREA)
            drawn = prep.drawn_boxes(labelled, image)
        else:
            image = ps.imread_unicode(raw / "Negative" / "Clear" / f"{i}.jpg")
            drawn = []
        found = all_boxes(detector, image)
        kept = [(c, b) for c, b in found
                if not any(d[0] <= (b[0] + b[2]) / 2 <= d[2] and d[1] <= (b[1] + b[3]) / 2 <= d[3] for d in drawn)]
        labels = [(c, b, False) for c, b in kept] + [(0, tuple(float(v) for v in d), True) for d in drawn]
        counts[f"{split}/pseudo_boxes"] += len(kept)
        counts[f"{split}/sickle_boxes"] += len(drawn)

        big = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        scaled = [(c, tuple(v * SCALE for v in b), s) for c, b, s in labels]
        h, w = big.shape[:2]
        candidates = []
        for x0, y0 in tiles(w, h):
            rows, sickle = [], 0
            for c, b, s in scaled:
                clipped = in_tile(b, x0, y0)
                if clipped is None:
                    continue
                bx1, by1, bx2, by2 = clipped
                rows.append(f"{c} {(bx1 + bx2) / 2 / TILE:.6f} {(by1 + by2) / 2 / TILE:.6f} "
                            f"{(bx2 - bx1) / TILE:.6f} {(by2 - by1) / TILE:.6f}")
                sickle += s
            candidates.append((x0, y0, rows, sickle))
        if kind == "pos":
            chosen = [t for t in candidates if t[3] > 0]
            rest = [t for t in candidates if t[3] == 0 and t[2]]
            if rest:
                chosen.append(rng.choice(rest))
        else:
            with_cells = [t for t in candidates if t[2]]
            chosen = rng.sample(with_cells, min(2, len(with_cells)))
        for x0, y0, rows, sickle in chosen:
            stem = f"ugd_{kind}{i}_{x0}_{y0}"
            (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / "images" / split / f"{stem}.jpg"), big[y0:y0 + TILE, x0:x0 + TILE],
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
            counts[f"{split}/tiles"] += 1
            counts[f"{split}/tiles_with_sickle"] += sickle > 0

    (OUT / "data.yaml").write_text(
        f"path: {ROOT.as_posix()}\n"
        f"train:\n  - {(MIX / 'images' / 'train').as_posix()}\n  - {(OUT / 'images' / 'train').as_posix()}\n"
        f"val:\n  - {(MIX / 'images' / 'val').as_posix()}\n  - {(OUT / 'images' / 'val').as_posix()}\n"
        "names:\n  0: RBC\n  1: WBC\n  2: Platelets\n", encoding="utf-8")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Uganda sickle-cell pictures (Kaggle florencetushabe/sickle-cell-disease-dataset, ODbL) + detector_mix",
        "pseudo_labels": {"detector": DETECTOR.relative_to(ROOT).as_posix(), "sha256": ps.sha256_file(DETECTOR),
                          "imgsz": prep.IMGSZ, "confidence": prep.CONFIDENCE},
        "sickle_labels": "authors' drawn boxes (Labelled minus Unlabelled), class RBC",
        "tiles": {"scale": SCALE, "size": TILE, "stride": STRIDE, "keep_fraction": KEEP_FRACTION, "seed": SEED},
        "split": "same blocks as scripts/prepare_sickle_uganda.py; test pictures excluded",
        "counts": dict(sorted(counts.items())),
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
