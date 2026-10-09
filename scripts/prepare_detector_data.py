"""Detector training data: BCCD (official split) + Zenodo 15676241 fields, YOLO format.

    python scripts/prepare_detector_data.py

BCCD (Shenggan/BCCD_Dataset, MIT): 364 fields, Pascal VOC boxes for RBC,
WBC and Platelets; the repository's ImageSets/Main train/val/test split is
kept. Zenodo 15676241 (Chen R., CC BY 4.0): 615 fields at another
magnification (red cell about 32 px); classes are mapped onto the detector's
three (RBC + Schistocyte -> RBC, GRAN/MONO/LYM -> WBC, PLT -> Platelets) and
fields are split 70/15/15 with a fixed seed (no slide numbers are given, so
fields of one slide may fall on both sides).

Writes data/processed/detector_mix/{images,labels}/{train,val,test}/<source>_<name>
and data.yaml (train/val over both sources), test_bccd.yaml, test_zenodo.yaml,
dataset_manifest.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BCCD_ZIP = ROOT / "data" / "interim" / "bccd.zip"
ZENODO_ZIP = ROOT / "data" / "interim" / "blood_smear_cell_zenodo.zip"
OUT = ROOT / "data" / "processed" / "detector_mix"
NAMES = ["RBC", "WBC", "Platelets"]
ZENODO_MAP = {0: 0, 1: 0, 2: 2, 3: 1, 4: 1, 5: 1}
SEED = 2026


def write(split: str, stem: str, image: Image.Image, rows: list[str], counts: Counter) -> None:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(OUT / "images" / split / f"{stem}.jpg", quality=95)
    (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    counts[(stem.split("_")[0], split)] += 1


def bccd(counts: Counter) -> None:
    with zipfile.ZipFile(BCCD_ZIP) as zf:
        base = "BCCD_Dataset-master/BCCD/"
        split_of = {}
        for split in ("train", "val", "test"):
            for name in zf.read(f"{base}ImageSets/Main/{split}.txt").decode().split():
                split_of[name.strip()] = split
        for name, split in sorted(split_of.items()):
            image = Image.open(io.BytesIO(zf.read(f"{base}JPEGImages/{name}.jpg")))
            w, h = image.size
            root = ET.fromstring(zf.read(f"{base}Annotations/{name}.xml"))
            rows = []
            for obj in root.iter("object"):
                cls = obj.findtext("name").strip()
                if cls not in NAMES:
                    continue
                box = obj.find("bndbox")
                x1, y1, x2, y2 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                rows.append(f"{NAMES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            write(split, f"bccd_{name}", image, rows, counts)


def zenodo(counts: Counter) -> None:
    with zipfile.ZipFile(ZENODO_ZIP) as zf:
        stems = sorted(n.split("/")[-1][:-4] for n in zf.namelist() if n.startswith("dataset/images/") and n.endswith(".png"))
        order = stems[:]
        random.Random(SEED).shuffle(order)
        n = len(order)
        split_of = {s: ("train" if i < 0.7 * n else "val" if i < 0.85 * n else "test") for i, s in enumerate(order)}
        for stem in stems:
            image = Image.open(io.BytesIO(zf.read(f"dataset/images/{stem}.png")))
            rows = []
            for line in zf.read(f"dataset/labels/{stem}.txt").decode().splitlines():
                parts = line.split()
                if len(parts) >= 5 and int(parts[0]) in ZENODO_MAP:
                    rows.append(" ".join([str(ZENODO_MAP[int(parts[0])]), *parts[1:5]]))
            write(split_of[stem], f"zen_{stem}", image, rows, counts)


def yaml(name: str, train: str, val: str) -> None:
    (OUT / name).write_text(f"path: {OUT.as_posix()}\ntrain: {train}\nval: {val}\nnames:\n"
                            + "".join(f"  {i}: {c}\n" for i, c in enumerate(NAMES)), encoding="utf-8")


def main() -> int:
    counts: Counter = Counter()
    bccd(counts)
    zenodo(counts)
    # per-source test lists
    for source in ("bccd", "zen"):
        files = sorted((OUT / "images" / "test").glob(f"{source}_*.jpg"))
        (OUT / f"test_{source}.txt").write_text("\n".join(f.as_posix() for f in files) + "\n", encoding="utf-8")
    yaml("data.yaml", "images/train", "images/val")
    yaml("test_bccd.yaml", "images/train", "test_bccd.txt")
    yaml("test_zenodo.yaml", "images/train", "test_zen.txt")
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "bccd": {"zip_sha256": hashlib.sha256(BCCD_ZIP.read_bytes()).hexdigest(),
                     "origin": "https://github.com/Shenggan/BCCD_Dataset (MIT)", "split": "ImageSets/Main train/val/test"},
            "zenodo": {"zip_md5": hashlib.md5(ZENODO_ZIP.read_bytes()).hexdigest(),
                       "origin": "Zenodo 15676241, CC BY 4.0", "split": f"fields 70/15/15, seed {SEED}",
                       "class_mapping": "RBC+Schistocyte->RBC, GRAN+MONO+LYM->WBC, PLT->Platelets"},
        },
        "counts": {f"{s}/{sp}": c for (s, sp), c in sorted(counts.items())},
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
