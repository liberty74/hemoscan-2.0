"""Platelets of four laboratories plus abnormal platelets, for the third outlier candidate (#6/#14).

    python scripts/prepare_platelet_crops_v3.py

Gate: docs/hemoscan_2_0/RETRAINING_GATES.md, platelets, third candidate.
Reference (normal platelets, product crop = box + 25 %, squared, 64 px):
  BCCD and Zenodo 15676241   data/processed/platelet_crops (scripts/prepare_platelet_crops.py)
  PBC (Barcelona)            TXL-PBC boxes on PBC pictures, TXL-PBC train/val/test split
External, never trained on:
  Raabin-WBC                 TXL-PBC boxes on Raabin pictures, every split
Probes:
  schistocytes               red-cell fragments (from platelet_crops)
  KU-Optofil giant platelets and platelet clusters (Zenodo 17333317): each
  picture is centred on the object; cut from the registered detector's box
  nearest the centre (a cluster: union of central platelet boxes)
  pbc_centre                 the second candidate's PBC set (600 centre squares), for comparison
TXL-PBC: Gan & Li 2024, github.com/lugan113/TXL-PBC_Dataset, MIT; classes 0 WBC, 1 RBC, 2 Platelets.
Writes data/processed/platelet_crops_v3/... and dataset_manifest.json.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

V1 = ROOT / "data" / "processed" / "platelet_crops"
TXL = ROOT / "data" / "raw" / "txl_pbc" / "TXL-PBC_Dataset-master" / "TXL-PBC"
KU_ZIP = ROOT / "data" / "interim" / "ku_optofil.zip"
OUT = ROOT / "data" / "processed" / "platelet_crops_v3"
PADDING = 0.25
SIZE = 64
TXL_PLATELET = 2


def txl_sources() -> dict[str, str]:
    """New image stem -> source dataset, read from metadata_file.xlsx without a spreadsheet library."""
    z = zipfile.ZipFile(TXL / "metadata_file.xlsx")
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = ["".join(t.itertext()) for t in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    rows = []
    for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//m:row", ns):
        vals = []
        for c in r.findall("m:c", ns):
            v = c.find("m:v", ns)
            vals.append(shared[int(v.text)] if v is not None and c.get("t") == "s" else (v.text if v is not None else ""))
        rows.append(vals)
    header = rows[0]
    i_src, i_new = header.index("Source_Dataset"), header.index("New_Image_Name")
    return {Path(r[i_new]).stem: r[i_src] for r in rows[1:] if len(r) > max(i_src, i_new)}


def save(crop, target: Path, counts: Counter, key: str) -> None:
    if crop is None:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), crop)
    counts[key] += 1


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    counts: Counter = Counter()
    # BCCD + Zenodo reference and the probes, as they were
    for split in ("train", "val", "test"):
        for f in (V1 / split / "reference").glob("*.png"):
            target = OUT / split / "reference" / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            counts[f"{split}/{f.name.split('_')[0]}"] += 1
    for name, sub in (("schistocyte", "probe/schistocyte"), ("pbc_centre", "external/pbc")):
        for f in (V1 / sub).glob("*.png"):
            target = OUT / "probe" / name / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            counts[f"probe/{name}"] += 1

    # TXL-PBC: PBC platelets join the reference, Raabin platelets are the unseen laboratory
    source = txl_sources()
    for split in ("train", "val", "test"):
        for label in sorted((TXL / "labels" / split).glob("*.txt")):
            lab = source.get(label.stem, "")
            if lab not in ("PBC", "Raabin-WBC"):
                continue
            image_path = next((TXL / "images" / split).glob(label.stem + ".*"))
            image = ps.imread_unicode(image_path)
            h, w = image.shape[:2]
            k = 0
            for line in label.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) < 5 or int(p[0]) != TXL_PLATELET:
                    continue
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                box = (int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h))
                crop = ps.crop_detection(image, box, PADDING, SIZE)
                if lab == "PBC":
                    save(crop, OUT / split / "reference" / f"pbc_{label.stem[:12]}_{k}.png", counts, f"{split}/pbc")
                else:
                    save(crop, OUT / "external" / "raabin" / f"raabin_{label.stem[:12]}_{k}.png", counts, "external/raabin")
                k += 1

    # KU-Optofil abnormal platelets. Each 368 px picture is centred on the
    # object; the crop is cut the way the product cuts it, from a box of the
    # registered detector: for a giant platelet the box nearest the centre,
    # for a cluster the union of platelet boxes in the central half. Without
    # a box near the centre, a fixed centre square stands in (counted).
    if KU_ZIP.exists():
        from ultralytics import YOLO

        detector = YOLO(str(ROOT / "models/checkpoints/bccd_yolov8n_baseline/weights/best.pt"))
        with zipfile.ZipFile(KU_ZIP) as zf:
            for name in zf.namelist():
                if name.endswith("/") or not name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    continue
                kind = "ku_giant" if "/Giant Platelet/" in name else "ku_cluster" if "/Platelet Cluster/" in name else None
                if kind is None:
                    continue
                image = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                h, w = image.shape[:2]
                cx, cy = w / 2, h / 2
                result = detector.predict(source=image, conf=0.25, imgsz=640, device="cpu", verbose=False)[0]
                boxes = [(result.names[int(c)], tuple(float(v) for v in xyxy))
                         for xyxy, c in zip(result.boxes.xyxy.numpy(), result.boxes.cls.numpy())]
                box = None
                if kind == "ku_giant":
                    near = [(abs((b[0] + b[2]) / 2 - cx) + abs((b[1] + b[3]) / 2 - cy), b) for _, b in boxes]
                    near = [x for x in near if x[0] <= 60]
                    if near:
                        box = min(near)[1]
                else:
                    central = [b for n, b in boxes if n == "Platelets"
                               and w / 4 <= (b[0] + b[2]) / 2 <= 3 * w / 4 and h / 4 <= (b[1] + b[3]) / 2 <= 3 * h / 4]
                    if central:
                        box = (min(b[0] for b in central), min(b[1] for b in central),
                               max(b[2] for b in central), max(b[3] for b in central))
                if box is None:
                    half = 35 if kind == "ku_giant" else int(w / 4)
                    box = (cx - half, cy - half, cx + half, cy + half)
                    counts[f"probe/{kind}_centre_fallback"] += 1
                crop = ps.crop_detection(image, tuple(int(round(v)) for v in box), PADDING, SIZE)
                save(crop, OUT / "probe" / kind / f"{Path(name).stem}.png", counts, f"probe/{kind}")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "crop": {"padding": PADDING, "size": SIZE, "same_as": "pipeline_supervisor.crop_detection (platelet crop)"},
        "reference": "BCCD + Zenodo 15676241 (platelet_crops) + PBC platelets by TXL-PBC boxes (TXL split)",
        "external": "Raabin-WBC platelets by TXL-PBC boxes (all splits, never trained on)",
        "probes": "Zenodo schistocytes; KU-Optofil giant platelets and platelet clusters (detector box at the centre); PBC centre squares",
        "sources": {"txl_pbc": "github.com/lugan113/TXL-PBC_Dataset (MIT)",
                    "ku_optofil": "zenodo.org/records/17333317 (CC BY 4.0)"},
        "counts": dict(sorted(counts.items())),
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
