"""Nine-class WBC dataset from KU-Optofil PBC (plan §3.2: new white-cell classes).

    python scripts/prepare_wbc_formula_v2.py

Source: data/raw/ku_optofil (Zenodo 17333317, CC BY 4.0), 276 anonymised
patients. The split comes from metadata_with_patient_level_splits.csv, never
from the archive's folders: those folders mix patients across train and test.

Classes (v2 ontology). The five of the current formula plus four the plan asks for:

    Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil (segmented + band),
    ImmatureGranulocyte (myelocyte + metamyelocyte), Blast,
    ReactiveLymphocyte, Erythroblast

Platelet classes (giant platelet, platelet cluster) are not white cells and
stay out. To keep CPU training feasible the two huge train classes are capped
at --cap cells (deterministic); validation and test are kept whole, so their
numbers describe the real class mix. Images are resized once to --size px.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT_ROOT / "data" / "raw" / "ku_optofil"
DESTINATION = PROJECT_ROOT / "data" / "processed" / "wbc_formula_v2"
CLASS_OF = {
    "basophil": "Basophil",
    "eosinophil": "Eosinophil",
    "lymphocyte": "Lymphocyte",
    "monocyte": "Monocyte",
    "segmented_neutrophil": "Neutrophil",
    "band_neutrophil": "Neutrophil",
    "myelocyte": "ImmatureGranulocyte",
    "metamyelocyte": "ImmatureGranulocyte",
    "blast": "Blast",
    "reactive_lymphocyte": "ReactiveLymphocyte",
    "erythroblast": "Erythroblast",
}
CLASSES = sorted(set(CLASS_OF.values()))
SPLIT_OF = {"train": "train", "validation": "val", "test": "test"}


def build(source: Path = SOURCE, destination: Path = DESTINATION, *, cap: int = 3000, size: int = 128) -> dict:
    rows = list(csv.DictReader((source / "metadata_with_patient_level_splits.csv").open(encoding="utf-8-sig")))
    files = {p.name: p for p in (source / "dataset").rglob("*.jpg")}
    patient_splits: dict[str, set[str]] = defaultdict(set)
    chosen: dict[tuple[str, str], list[dict]] = defaultdict(list)
    skipped = Counter()
    for row in rows:
        patient_splits[row["patient_id"]].add(row["split"])
        cls = CLASS_OF.get(row["cell_type"])
        if cls is None:
            skipped[row["cell_type"]] += 1
            continue
        chosen[(SPLIT_OF[row["split"]], cls)].append(row)
    leaking = [p for p, s in patient_splits.items() if len(s) > 1]
    if leaking:
        raise SystemExit(f"{len(leaking)} patients appear in more than one split: {leaking[:5]}")

    if destination.exists():
        shutil.rmtree(destination)
    counts: dict[str, dict[str, int]] = {s: {} for s in ("train", "val", "test")}
    capped = {}
    for (split, cls), items in sorted(chosen.items()):
        items = sorted(items, key=lambda r: hashlib.sha256(r["image_name"].encode()).hexdigest())
        if split == "train" and len(items) > cap:
            capped[cls] = len(items)
            items = items[:cap]
        folder = destination / split / cls
        folder.mkdir(parents=True, exist_ok=True)
        for row in items:
            src = files[row["image_name"]]
            with Image.open(src) as image:
                image.convert("RGB").resize((size, size), Image.BICUBIC).save(
                    folder / f"{row['patient_id']}_{src.stem}.jpg", "JPEG", quality=95, subsampling=0)
        counts[split][cls] = len(items)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "KU-Optofil PBC, https://zenodo.org/records/17333317 (CC BY 4.0)",
        "split_policy": "official patient-level split from metadata_with_patient_level_splits.csv",
        "patients": len(patient_splits),
        "classes": CLASSES,
        "class_mapping": CLASS_OF,
        "excluded_cell_types": dict(skipped),
        "train_cap_per_class": cap,
        "train_classes_capped_from": capped,
        "image_size": size,
        "counts": counts,
    }
    (destination / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cap", type=int, default=3000)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args(argv)
    manifest = build(cap=args.cap, size=args.size)
    for split, c in manifest["counts"].items():
        print(split, sum(c.values()), c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
