"""Objects that are not white cells, cut the way the product cuts a white cell (HemoAtlas gate, sets O1-O4).

    python scripts/build_hemoatlas_probes.py

The unknown-object flag is useful when the detector hands the white-cell path
something that is not a white cell. These sets are that something, each cut
with the white-cell recipe (box + 8 %, squared, 128 px) by the registered
detector #0:

  O1 rbc         red-cell boxes on the held-out Zenodo fields
  O2 platelet    platelet boxes on the same fields
  O3 background  squares of empty smear (touching no box of any class), as large
                 as the median white-cell box of those fields, from a grid with
                 a quarter-side step; neighbouring squares overlap
  O4 ku_platelet KU-Optofil giant platelets and platelet clusters (classes the
                 formula data leave out), prepared like the KU white cells
                 (128 px, x3) and cut from the detector box nearest the centre,
                 whatever its class; without a box, a centre square (counted)

At most 600 per set (seed 0). Gate: docs/hemoscan_2_0/RETRAINING_GATES.md, HemoAtlas (DinoBloom section).
Writes data/processed/hemoatlas_probes/<set>/*.jpg and dataset_manifest.json.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

DETECTOR = ROOT / "models/checkpoints/bccd_yolov8n_baseline/weights/best.pt"
ZENODO_TEST = ROOT / "data/processed/detector_mix/test_zen.txt"
KU_ZIP = ROOT / "data/interim/ku_optofil.zip"
OUT = ROOT / "data/processed/hemoatlas_probes"
PADDING, SIZE, KU_SIDE, KU_UPSCALE, PER_SET = 0.08, 128, 128, 3, 600


def boxes_of(result) -> list[tuple[str, tuple[int, int, int, int]]]:
    return [(result.names[int(c)], tuple(int(round(v)) for v in xyxy))
            for xyxy, c in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy())]


def overlaps(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def main() -> int:
    from ultralytics import YOLO

    if OUT.exists():
        shutil.rmtree(OUT)
    rng = random.Random(0)
    detector = YOLO(str(DETECTOR))
    counts: Counter = Counter()
    candidates: dict[str, list[tuple[str, np.ndarray]]] = {"rbc": [], "platelet": [], "background": []}

    fields = [Path(line.strip()) for line in ZENODO_TEST.read_text(encoding="utf-8").splitlines() if line.strip()]
    detections = []
    for path in fields:
        image = ps.imread_unicode(path)
        result = detector.predict(source=image, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
        detections.append((path, image, boxes_of(result)))
    wbc_sides = [max(b[2] - b[0], b[3] - b[1]) for _, _, boxes in detections for n, b in boxes if n == "WBC"]
    side = int(np.median(wbc_sides)) if wbc_sides else 96
    for path, image, boxes in detections:
        h, w = image.shape[:2]
        for k, (name, box) in enumerate(boxes):
            key = {"RBC": "rbc", "Platelets": "platelet"}.get(name)
            if key:
                crop = ps.crop_detection(image, box, PADDING, SIZE)
                if crop is not None:
                    candidates[key].append((f"{path.stem}_{k}", crop))
        step = max(8, side // 4)     # empty squares: every grid position that touches no box
        for y in range(0, max(1, h - side), step):
            for x in range(0, max(1, w - side), step):
                square = (x, y, x + side, y + side)
                if not any(overlaps(square, b) for _, b in boxes):
                    crop = ps.crop_detection(image, square, PADDING, SIZE)
                    if crop is not None:
                        candidates["background"].append((f"{path.stem}_bg{x}_{y}", crop))

    ku = []
    with zipfile.ZipFile(KU_ZIP) as zf:
        for name in zf.namelist():
            if name.endswith("/") or not name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            if "/Giant Platelet/" in name or "/Platelet Cluster/" in name:
                ku.append(name)
        clusters = [n for n in ku if "/Platelet Cluster/" in n]
        giants = [n for n in ku if "/Giant Platelet/" in n]
        chosen = clusters[:PER_SET] + rng.sample(giants, max(0, min(len(giants), PER_SET - len(clusters))))
        ku_crops = []
        for name in sorted(chosen):
            raw = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            if raw is None:
                continue
            small = cv2.resize(raw, (KU_SIDE, KU_SIDE), interpolation=cv2.INTER_AREA)
            image = cv2.resize(small, (KU_SIDE * KU_UPSCALE, KU_SIDE * KU_UPSCALE), interpolation=cv2.INTER_CUBIC)
            h, w = image.shape[:2]
            result = detector.predict(source=image, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
            boxes = boxes_of(result)
            if boxes:
                kind, box = min(boxes, key=lambda nb: ((nb[1][0] + nb[1][2]) / 2 - w / 2) ** 2 + ((nb[1][1] + nb[1][3]) / 2 - h / 2) ** 2)
                counts[f"ku_platelet/central_box_{kind}"] += 1
            else:
                half = w // 6
                box = (w // 2 - half, h // 2 - half, w // 2 + half, h // 2 + half)
                counts["ku_platelet/centre_square_fallback"] += 1
            crop = ps.crop_detection(image, box, PADDING, SIZE)
            if crop is not None:
                tag = "cluster" if "/Platelet Cluster/" in name else "giant"
                ku_crops.append((f"{tag}_{Path(name).stem}", crop))
    candidates["ku_platelet"] = ku_crops

    for key, items in candidates.items():
        picked = items if len(items) <= PER_SET else rng.sample(items, PER_SET)
        target = OUT / key
        target.mkdir(parents=True, exist_ok=True)
        for stem, crop in picked:
            cv2.imwrite(str(target / f"{stem}.jpg"), crop)
        counts[key] = len(picked)
        counts[f"{key}/available"] = len(items)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detector": str(DETECTOR.relative_to(ROOT)).replace("\\", "/"),
        "detector_sha256": ps.sha256_file(DETECTOR) if hasattr(ps, "sha256_file") else None,
        "crop": {"padding": PADDING, "size": SIZE, "same_as": "white-cell crop of pipeline_supervisor"},
        "zenodo_fields": len(fields),
        "background_side_px": side,
        "sources": {"zenodo": "Zenodo 15676241 held-out fields (detector_mix test_zen)",
                    "ku_optofil": "zenodo.org/records/17333317 (CC BY 4.0)"},
        "counts": dict(sorted(counts.items())),
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
