"""Normal platelets from three laboratories, cut like the product, for the outlier models (#6/#14).

    python scripts/prepare_platelet_crops.py

Training reference (two labs, product crop = box + 25 % margin, squared, 64 px):
  BCCD Platelets boxes        official train/val/test split
  Zenodo 15676241 PLT boxes   the field split of data/processed/detector_mix
Third laboratory, test only:
  PBC platelet class (healthy donors): the centre square of each picture,
  where the platelet is (the detector misses PBC platelets)
Probe of "something that is not a normal platelet":
  Zenodo Schistocyte boxes (red-cell fragments), every split

Writes data/processed/platelet_crops/{train,val,test}/reference/*.png,
external/pbc/*.png, probe/schistocyte/*.png and dataset_manifest.json.
"""

from __future__ import annotations

import io
import json
import random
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

MIX = ROOT / "data" / "processed" / "detector_mix"
ZENODO_ZIP = ROOT / "data" / "interim" / "blood_smear_cell_zenodo.zip"
PBC = ROOT / "data" / "raw" / "pbc" / "platelet"
OUT = ROOT / "data" / "processed" / "platelet_crops"
PADDING = 0.25        # the product's platelet_crop_padding
SIZE = 64
PLATELET = 2
PBC_N = 600
PBC_BOX = 50


def boxes(label_path: Path, w: int, h: int, cls: int) -> list[tuple[int, int, int, int]]:
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 5 and int(p[0]) == cls:
            cx, cy, bw, bh = (float(v) for v in p[1:5])
            out.append((int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)))
    return out


def save(crop: np.ndarray | None, target: Path, counts: Counter, key: str) -> None:
    if crop is None:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), crop)
    counts[key] += 1


def main() -> int:
    counts: Counter = Counter()
    for split in ("train", "val", "test"):
        for label in sorted((MIX / "labels" / split).glob("*.txt")):
            image = ps.imread_unicode(MIX / "images" / split / f"{label.stem}.jpg")
            h, w = image.shape[:2]
            for k, box in enumerate(boxes(label, w, h, PLATELET)):
                crop = ps.crop_detection(image, box, PADDING, SIZE)
                save(crop, OUT / split / "reference" / f"{label.stem}_{k}.png", counts, f"{split}/{label.stem.split('_')[0]}")

    # schistocytes: class 1 in the original Zenodo labels (merged into RBC in detector_mix)
    with zipfile.ZipFile(ZENODO_ZIP) as zf:
        for name in sorted(n for n in zf.namelist() if n.startswith("dataset/labels/") and n.endswith(".txt")):
            stem = Path(name).stem
            rows = [r.split() for r in zf.read(name).decode().splitlines()]
            rows = [r for r in rows if len(r) >= 5 and r[0] == "1"]
            if not rows:
                continue
            image = cv2.imdecode(np.frombuffer(zf.read(f"dataset/images/{stem}.png"), np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            for k, r in enumerate(rows):
                cx, cy, bw, bh = (float(v) for v in r[1:5])
                box = (int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))
                save(ps.crop_detection(image, box, PADDING, SIZE), OUT / "probe" / "schistocyte" / f"zen_{stem}_{k}.png",
                     counts, "probe/schistocyte")

    # PBC platelets (third laboratory): each picture is centred on the platelet;
    # detector #0 finds them on 2 of 600 pictures even at 2x, so the box is the
    # centre square of PBC_BOX px (a platelet there spans about 40-60 px).
    files = random.Random(0).sample(sorted(PBC.glob("*.jpg")), PBC_N)
    for path in files:
        image = ps.imread_unicode(path)
        h, w = image.shape[:2]
        half = PBC_BOX // 2
        box = (w // 2 - half, h // 2 - half, w // 2 + half, h // 2 + half)
        save(ps.crop_detection(image, box, PADDING, SIZE), OUT / "external" / "pbc" / f"{path.stem}.png", counts, "external/pbc")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "crop": {"padding": PADDING, "size": SIZE, "same_as": "pipeline_supervisor.crop_detection (platelet crop)"},
        "reference": "BCCD (MIT, official split) + Zenodo 15676241 (CC BY 4.0, detector_mix field split)",
        "external": f"PBC platelet class (CC BY 4.0), {PBC_N} pictures, centre box {PBC_BOX} px",
        "probe": "Zenodo schistocytes (red-cell fragments)",
        "counts": dict(sorted(counts.items())),
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
