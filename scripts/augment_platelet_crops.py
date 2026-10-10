"""Second platelet candidate: reference crops with scale, colour and sharpness variation.

    python scripts/augment_platelet_crops.py [--source data/processed/platelet_crops_v3 --out data/processed/platelet_crops_v3_aug]

Reads data/processed/platelet_crops (scripts/prepare_platelet_crops.py) and
writes data/processed/platelet_crops_aug:
  train/reference   originals + 4 distorted copies of each
  val/reference     originals + 2 distorted copies (the outlier threshold is set here)
  test/reference    originals only (held-out gate sets stay unchanged)
Distortions (docs/hemoscan_2_0/RETRAINING_GATES.md, second candidate):
zoom x0.7-2.0 about the centre (reflect padding when zooming out, as the
product's square crop does), hue +-12 degrees, saturation x0.7-1.6, value
x0.75-1.15, then either a Gaussian blur, an unsharp mask or nothing, then a
random 90-degree rotation and flip. A copy blown out to a blank square
(pixel std < 3) is dropped.
"""

from __future__ import annotations

import argparse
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
SOURCE = ROOT / "data" / "processed" / "platelet_crops"
OUT = ROOT / "data" / "processed" / "platelet_crops_aug"
COPIES = {"train": 4, "val": 2, "test": 0}
SEED = 2026
SIZE = 64


def zoom(image: np.ndarray, factor: float) -> np.ndarray:
    h, w = image.shape[:2]
    if factor >= 1.0:
        side = max(8, round(w / factor))
        y0, x0 = (h - side) // 2, (w - side) // 2
        part = image[y0:y0 + side, x0:x0 + side]
        return cv2.resize(part, (w, h), interpolation=cv2.INTER_CUBIC)
    side = round(w / factor)
    pad = (side - w) // 2
    padded = cv2.copyMakeBorder(image, pad, side - w - pad, pad, side - w - pad, cv2.BORDER_REFLECT_101)
    return cv2.resize(padded, (w, h), interpolation=cv2.INTER_AREA)


def colour(image: np.ndarray, rng: random.Random) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180          # OpenCV hue: 2 degrees per unit
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.7, 1.6), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.75, 1.15), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def sharpness(image: np.ndarray, rng: random.Random) -> np.ndarray:
    pick = rng.random()
    if pick < 1 / 3:
        return cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.2))
    if pick < 2 / 3:
        soft = cv2.GaussianBlur(image, (0, 0), 1.0)
        return cv2.addWeighted(image, 1 + rng.uniform(0.5, 1.5), soft, -rng.uniform(0.5, 1.5), 0)
    return image


def distort(image: np.ndarray, rng: random.Random) -> np.ndarray:
    out = zoom(image, rng.uniform(0.7, 2.0))
    out = colour(out, rng)
    out = sharpness(out, rng)
    out = np.rot90(out, rng.randrange(4))
    return np.ascontiguousarray(out[:, ::-1] if rng.random() < 0.5 else out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--balance", action="store_true",
                    help="give laboratories with fewer crops (file prefix bccd_/zen_/pbc_) more copies, up to 5x the base")
    args = ap.parse_args(argv)
    source, out = args.source.resolve(), args.out.resolve()
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(SEED)
    counts: Counter = Counter()
    for split, copies in COPIES.items():
        target = out / split / "reference"
        target.mkdir(parents=True)
        files = sorted((source / split / "reference").glob("*.png"))
        per_lab = Counter(f.name.split("_")[0] for f in files)
        largest = max(per_lab.values()) if per_lab else 0
        for path in files:
            image = cv2.imread(str(path))
            cv2.imwrite(str(target / path.name), image)
            counts[f"{split}/original"] += 1
            lab_copies = copies
            if args.balance and copies:
                # each laboratory contributes about as much as the largest one, within 5x the base copies
                lab_copies = min(5 * copies, max(copies, round(copies * largest / per_lab[path.name.split("_")[0]])))
            for k in range(lab_copies):
                copy = distort(image, rng)
                if copy.std() < 3:      # blown out to a blank square: no platelet left
                    counts[f"{split}/dropped_blank"] += 1
                    continue
                cv2.imwrite(str(target / f"{path.stem}_aug{k}.png"), copy)
                counts[f"{split}/distorted"] += 1
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source.relative_to(ROOT).as_posix(),
        "seed": SEED,
        "copies": COPIES,
        "balanced_by_laboratory": bool(args.balance),
        "distortions": {"zoom": [0.7, 2.0], "hue_degrees": [-12, 12], "saturation": [0.7, 1.6],
                        "value": [0.75, 1.15], "sharpness": "blur sigma 0.5-1.2 | unsharp 0.5-1.5 | none",
                        "geometry": "rot90 + horizontal flip"},
        "counts": dict(sorted(counts.items())),
    }
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
