"""White-cell crops cut the way the product cuts them, for training and testing.

    python scripts/build_product_crops.py            # KU-Optofil (all splits) + PBC -> data/processed/wbc_crops

The product never shows a classifier a whole cell picture: YOLO detector #0
finds the white cell, the crop gets an 8 % margin and is squared to 128 px
(scripts/pipeline_supervisor.py). Models trained on whole pictures meet a
different image in use. This script runs every source picture through that
exact path and keeps the crop:

  data/processed/wbc_crops/ku/<train|val|test>/<Class>/<name>.jpg   patient split of KU-Optofil
  data/processed/wbc_crops/pbc/external/<Class>/<name>.jpg           Barcelona, external test only (600 per class)
  data/processed/wbc_crops/pbc/dev/<Class>/<name>.jpg                --pbc-dev N: other PBC pictures, never the external ones
  data/processed/wbc_crops/zenodo/external/<Class>/<name>.jpg        --zenodo ZIP: third laboratory, annotators' boxes

KU pictures are 128 px; they are scaled x3 first, so the cell is as large as
in PBC's 360 px fields. Pictures where the detector finds no white cell are
listed in the manifest and left out. Class names follow the nine-class
KU scheme; PBC's ig/erythroblast map onto it, platelets are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

KU = ROOT / "data" / "processed" / "wbc_formula_v2"
PBC = ROOT / "data" / "raw" / "pbc"
OUT = ROOT / "data" / "processed" / "wbc_crops"
PBC_CLASSES = {"basophil": "Basophil", "eosinophil": "Eosinophil", "lymphocyte": "Lymphocyte",
               "monocyte": "Monocyte", "neutrophil": "Neutrophil", "ig": "ImmatureGranulocyte",
               "erythroblast": "Erythroblast"}
KU_UPSCALE = 3
CROP_SIZE = 128
PADDING = 0.08
BATCH = 32
PBC_PER_CLASS = 600     # external test only: a fixed random sample per class is enough


def jobs(pbc_dev: int = 0) -> list[tuple[Path, Path, int]]:
    """(source picture, crop target, upscale)."""
    out = []
    for path in sorted(KU.glob("*/*/*.jpg")):
        split, cls = path.parent.parent.name, path.parent.name
        out.append((path, OUT / "ku" / split / cls / path.name, KU_UPSCALE))
    rng = random.Random(0)
    for folder, cls in PBC_CLASSES.items():
        files = sorted((PBC / folder).glob("*.jpg"))
        external = set(rng.sample(files, min(PBC_PER_CLASS, len(files))))
        for path in sorted(external):
            out.append((path, OUT / "pbc" / "external" / cls / path.name, 1))
        # Training negatives from PBC: only pictures that are not in the external sample.
        rest = [f for f in files if f not in external]
        for path in sorted(random.Random(1).sample(rest, min(pbc_dev, len(rest)))):
            out.append((path, OUT / "pbc" / "dev" / cls / path.name, 1))
    return out


def central_wbc(result, width: int, height: int) -> tuple[int, int, int, int] | None:
    if result.boxes is None:
        return None
    best, best_d = None, None
    for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)):
        if result.names[int(cls)] != "WBC":
            continue
        d = ((box[0] + box[2]) / 2 - width / 2) ** 2 + ((box[1] + box[3]) / 2 - height / 2) ** 2
        if best_d is None or d < best_d:
            best, best_d = tuple(int(round(v)) for v in box), d
    return best


def build(limit: int | None = None, pbc_dev: int = 0) -> dict:
    from ultralytics import YOLO

    detector_path = ps.resolve_checkpoint(None, ps.DETECTOR_CANDIDATES, "YOLO detector")
    detector = YOLO(str(detector_path))
    todo = [j for j in jobs(pbc_dev) if not j[1].exists()][:limit]
    missed: list[str] = []
    for start in range(0, len(todo), BATCH):
        chunk = todo[start:start + BATCH]
        images = []
        for source, _, scale in chunk:
            image = ps.imread_unicode(source)
            if image is not None and scale != 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            images.append(image)
        ready = [(job, im) for job, im in zip(chunk, images) if im is not None]
        results = detector.predict(source=[im for _, im in ready], conf=0.25, device="cpu", verbose=False)
        for ((source, target, _), image), result in zip(ready, results):
            box = central_wbc(result, image.shape[1], image.shape[0])
            crop = ps.crop_detection(image, box, PADDING, CROP_SIZE) if box else None
            if crop is None:
                missed.append(source.relative_to(ROOT).as_posix())
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if start % (BATCH * 25) == 0:
            print(f"{start + len(chunk)} / {len(todo)}", flush=True)
    counts = Counter(f"{p.parts[-4]}/{p.parts[-3]}/{p.parts[-2]}" for p in OUT.glob("*/*/*/*.jpg"))
    manifest_path = OUT / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "recipe": {"detector": detector_path.relative_to(ROOT).as_posix(), "detector_sha256": ps.sha256_file(detector_path),
                   "detector_confidence": 0.25, "padding": PADDING, "size": CROP_SIZE, "ku_upscale": KU_UPSCALE,
                   "box": "white cell nearest the picture centre", "pbc_per_class": PBC_PER_CLASS},
        "sources": {"ku": "KU-Optofil PBC, Zenodo 17333317, CC BY 4.0 (patient split of wbc_formula_v2)",
                    "pbc": "Acevedo et al. 2020, doi:10.17632/snkd93bnjr.1, CC BY 4.0 (external test only)"},
        "counts": dict(sorted(counts.items())),
        "no_white_cell_found": sorted(set(old.get("no_white_cell_found", [])) | set(missed)),
    }
    manifest["recipe_sha256"] = hashlib.sha256(json.dumps(manifest["recipe"], sort_keys=True).encode()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return {"crops": sum(counts.values()), "missed": len(manifest["no_white_cell_found"])}


ZENODO = ROOT / "data" / "interim" / "zenodo_det"
ZENODO_CLASSES = {"3": "Granulocyte", "4": "Monocyte", "5": "Lymphocyte"}


def build_zenodo(zip_path: Path) -> dict:
    """White cells of the Zenodo 15676241 fields (third laboratory), cut from the
    annotators' boxes with the product's margin: a false-alarm test for models
    that never saw this laboratory. Needs the original labels, so it reads the zip."""
    import io
    import zipfile

    import numpy as np

    counts: Counter = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(n for n in zf.namelist() if n.startswith("dataset/labels/") and n.endswith(".txt")):
            stem = Path(name).stem
            rows = [r.split() for r in zf.read(name).decode().splitlines()]
            rows = [r for r in rows if len(r) >= 5 and r[0] in ZENODO_CLASSES]
            if not rows:
                continue
            data = np.frombuffer(zf.read(f"dataset/images/{stem}.png"), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            for k, (cls, cx, cy, bw, bh) in enumerate(r[:5] for r in rows):
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
                crop = ps.crop_detection(image, box, PADDING, CROP_SIZE)
                if crop is None:
                    continue
                target = OUT / "zenodo" / "external" / ZENODO_CLASSES[cls] / f"{stem}_{k}.jpg"
                target.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                counts[ZENODO_CLASSES[cls]] += 1
    return dict(counts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="only this many pictures (smoke test)")
    parser.add_argument("--zenodo", type=Path, metavar="ZIP",
                        help="only cut the white cells of the Zenodo 15676241 fields (third-lab false-alarm test)")
    parser.add_argument("--pbc-dev", type=int, default=0,
                        help="also cut this many PBC pictures per class that are NOT in the external sample "
                             "(pbc/dev, for training negatives)")
    args = parser.parse_args(argv)
    print(build_zenodo(args.zenodo) if args.zenodo else build(args.limit, args.pbc_dev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
