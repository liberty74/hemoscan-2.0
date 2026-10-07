"""Red-cell shapes from Elsafty_RBCs_for_Classification, split by slide, cut like the product.

    python scripts/prepare_rbc_shapes_elsafty.py [--zip data/interim/elsafty_classification.zip]

Source: Elsafty A., Soliman A., Ahmed Y. "1 Million Segmented Red Blood Cells
With 240K Classified in 9 Shapes and 47K Patches of 25 Manual Blood Smears",
Scientific Data 11 (2024) 722; figshare 10.6084/m9.figshare.c.7220115, CC BY 4.0.

Why this set: every shape class was collected from every one of the 25 slides,
so normal and abnormal cells share a microscope, a stain and patients. The
registered oval models (#2/#10) were trained on normal cells from one source
and oval cells from another (audit D02); here the source cannot give the
answer away. Split by slide (patient): 17 train, 3 val, 5 test.

The archive holds one zip per class ("Cropped images/CROPPED - Class N -
<name>.zip"); each picture is an 80 x 80 window centred on the cell, and the
file name "Slide S (patch,x1,y1,x2,y2).png" gives the cell's box. The product
classifies the detector box with an 8 % margin, squared by reflection and
scaled to 128 px (pipeline_supervisor.crop_detection); this script cuts the
same crop out of the window. One class zip at a time is unpacked to disk and
deleted, so memory stays small.

Writes data/processed/rbc_elsafty/<split>/<class>/S<slide>_<patch>_<x1>_<y1>.jpg
(at most --train / --val / --test per class and split) and dataset_manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from pipeline_supervisor import crop_detection  # noqa: E402

ZIP = ROOT / "data" / "interim" / "elsafty_classification.zip"
OUT = ROOT / "data" / "processed" / "rbc_elsafty"
CLASSES = {
    "Rounded RBCs": "rounded", "Ovalocytes": "ovalocyte", "Borderline Ovalocytes": "borderline_ovalocyte",
    "Teardrops": "teardrop", "Burr Cells": "burr", "Fragmented RBCs": "fragmented",
    "Two Overlapping RBCs": "two_overlapping", "Three Overlapping RBCs": "three_overlapping",
    "Angled Cells": "angled",
}
NAME = re.compile(r"Slide\s*(\d+)\s*\((\d+),(\d+),(\d+),(\d+),(\d+)\)\.png$", re.I)
SPLIT_SEED = 2024
N_VAL, N_TEST = 3, 5
WINDOW = 80
SIZE = 128
PADDING = 0.08        # the product's rbc_crop_padding


def class_zip_name(member: str) -> str | None:
    match = re.search(r"Class\s*\d+\s*-\s*(.+?)\.zip$", member, re.I)
    return CLASSES.get(match.group(1).strip()) if match else None


def product_crop(png: bytes, x1: int, y1: int, x2: int, y2: int) -> np.ndarray | None:
    window = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if window is None:
        return None
    h, w = window.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    left, top = round(w / 2 - bw / 2), round(h / 2 - bh / 2)
    return crop_detection(window, (left, top, left + bw, top + bh), PADDING, SIZE)


def split_slides(slides: list[str]) -> dict[str, str]:
    order = sorted(slides, key=int)
    random.Random(SPLIT_SEED).shuffle(order)
    split = {s: "test" for s in order[:N_TEST]}
    split.update({s: "val" for s in order[N_TEST:N_TEST + N_VAL]})
    split.update({s: "train" for s in order[N_TEST + N_VAL:]})
    return split


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--test", type=int, default=1500)
    args = ap.parse_args(argv)
    caps = {"train": args.train, "val": args.val, "test": args.test}
    split_of = split_slides([str(n) for n in range(1, 26)])
    rng = random.Random(SPLIT_SEED)
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    available: dict[str, dict[str, int]] = defaultdict(dict)
    unreadable = 0
    scratch = ROOT / "data" / "interim" / "_elsafty_class.zip"
    with zipfile.ZipFile(args.zip) as outer:
        class_zips = [i.filename for i in outer.infolist()
                      if "cropped" in i.filename.lower() and i.filename.lower().endswith(".zip")]
        for member in sorted(class_zips):
            code = class_zip_name(member)
            if code is None:
                raise SystemExit(f"unrecognised class archive: {member}")
            with outer.open(member) as src, scratch.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            with zipfile.ZipFile(scratch) as inner:
                by_split: dict[str, list] = defaultdict(list)
                for name in inner.namelist():
                    match = NAME.search(PurePosixPath(name).name)
                    if match:
                        slide, patch, x1, y1, x2, y2 = match.groups()
                        by_split[split_of[slide]].append((name, slide, patch, int(x1), int(y1), int(x2), int(y2)))
                for split, items in sorted(by_split.items()):
                    available[split][code] = len(items)
                    items.sort()
                    rng.shuffle(items)
                    target = OUT / split / code
                    target.mkdir(parents=True, exist_ok=True)
                    written = 0
                    for name, slide, patch, x1, y1, x2, y2 in items:
                        if written >= caps[split]:
                            break
                        crop = product_crop(inner.read(name), x1, y1, x2, y2)
                        if crop is None:
                            unreadable += 1
                            continue
                        cv2.imwrite(str(target / f"S{slide}_{patch}_{x1}_{y1}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        written += 1
                    counts[split][code] = written
            scratch.unlink()
            print(code, {s: counts[s].get(code) for s in counts}, flush=True)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Elsafty_RBCs_for_Classification, figshare article 25599981 "
                  "(collection 10.6084/m9.figshare.c.7220115), CC BY 4.0",
        "citation": "Elsafty A., Soliman A., Ahmed Y. Scientific Data 11, 722 (2024)",
        "archive_md5": md5(args.zip),
        "split": f"by slide (patient), seed {SPLIT_SEED}",
        "slides": {s: sorted((k for k, v in split_of.items() if v == s), key=int) for s in ("train", "val", "test")},
        "crop": {"window": WINDOW, "box": "from the file name, centred in the window", "padding": PADDING,
                 "size": SIZE, "same_as": "pipeline_supervisor.crop_detection (product RBC crop)"},
        "caps_per_class": caps,
        "counts": {s: dict(sorted(c.items())) for s, c in counts.items()},
        "available": {s: dict(sorted(c.items())) for s, c in available.items()},
        "unreadable": unreadable,
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["slides"]), json.dumps(manifest["counts"]))
    return 0


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
