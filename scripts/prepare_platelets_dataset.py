"""Extract BCCD platelet crops for one-class anomaly-model training.

BCCD annotates objects only as ``Platelets``; it does not distinguish normal,
aggregated, or otherwise abnormal platelets. Therefore the generated class is
named ``reference`` rather than ``normal``. Splits are made by source smear
image so crops from one field never leak across train/validation/test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "platelets_anomaly"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class PlateletRecord:
    group_id: str
    source_split: str
    source_path: Path
    source_relative_path: str
    xyxy: tuple[int, int, int, int]
    object_index: int
    record_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract BCCD Platelets boxes into one-cell crops.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", type=Path, help="BCCD root; defaults to configs/datasets.json.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--image-size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--padding-fraction", type=float, default=0.25)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def read_config(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset config {path}: {error}") from error


def resolve_source(config: dict[str, Any]) -> Path:
    entry = config.get("datasets", {}).get("bccd", {})
    for relative_path in entry.get("candidate_paths", []):
        candidate = PROJECT_ROOT / relative_path
        if candidate.is_dir():
            return candidate
    raise SystemExit("BCCD was not found from configs/datasets.json; use --source.")


def validate_args(args: argparse.Namespace) -> None:
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(value <= 0 for value in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise SystemExit("train/val/test ratios must be positive and sum to 1.")
    if not 0 <= args.padding_fraction <= 1:
        raise SystemExit("--padding-fraction must be between 0 and 1.")


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def imwrite_jpeg(path: Path, image: np.ndarray) -> bool:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def collect_records(
    source: Path,
) -> tuple[list[PlateletRecord], list[dict[str, Any]], Counter[str]]:
    records: list[PlateletRecord] = []
    fields: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for source_split in SPLITS:
        image_dir = source / source_split / "img"
        annotation_dir = source / source_split / "ann"
        if not image_dir.is_dir() or not annotation_dir.is_dir():
            raise SystemExit(f"Missing BCCD structure for split {source_split!r} under {source}")
        for annotation_path in sorted(annotation_dir.glob("*.json")):
            image_name = annotation_path.name.removesuffix(".json")
            image_path = image_dir / image_name
            if not image_path.is_file():
                skipped["missing_image"] += 1
                continue
            try:
                annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                skipped["invalid_json"] += 1
                continue
            width = int(annotation.get("size", {}).get("width", 0))
            height = int(annotation.get("size", {}).get("height", 0))
            if width <= 0 or height <= 0:
                image = imread_unicode(image_path)
                if image is None:
                    skipped["unreadable_image_for_size"] += 1
                    continue
                height, width = image.shape[:2]
            field_count = 0
            for object_index, object_data in enumerate(annotation.get("objects", [])):
                if object_data.get("classTitle") != "Platelets":
                    continue
                exterior = object_data.get("points", {}).get("exterior", [])
                if len(exterior) != 2:
                    skipped["invalid_box"] += 1
                    continue
                try:
                    (x1, y1), (x2, y2) = exterior
                    left = max(0, int(math.floor(min(x1, x2))))
                    top = max(0, int(math.floor(min(y1, y2))))
                    right = min(width, int(math.ceil(max(x1, x2))))
                    bottom = min(height, int(math.ceil(max(y1, y2))))
                except (TypeError, ValueError):
                    skipped["invalid_box"] += 1
                    continue
                if right <= left or bottom <= top:
                    skipped["zero_area_box"] += 1
                    continue
                digest = hashlib.sha1(
                    f"{source_split}:{image_name}:{object_index}".encode("utf-8")
                ).hexdigest()[:12]
                relative_path = image_path.relative_to(source).as_posix()
                records.append(
                    PlateletRecord(
                        group_id=f"{source_split}:{image_name}",
                        source_split=source_split,
                        source_path=image_path,
                        source_relative_path=relative_path,
                        xyxy=(left, top, right, bottom),
                        object_index=object_index,
                        record_id=f"platelet_{digest}_{object_index}",
                    )
                )
                field_count += 1
            fields.append(
                {
                    "source_split": source_split,
                    "source_relative_path": image_path.relative_to(source).as_posix(),
                    "width_px": width,
                    "height_px": height,
                    "area_px2": width * height,
                    "platelet_count": field_count,
                    "platelets_per_megapixel": field_count / (width * height / 1_000_000),
                }
            )
    return records, fields, skipped


def split_by_source_image(
    records: Iterable[PlateletRecord], args: argparse.Namespace
) -> dict[str, list[PlateletRecord]]:
    groups: defaultdict[str, list[PlateletRecord]] = defaultdict(list)
    for record in records:
        groups[record.group_id].append(record)
    if len(groups) < 3:
        raise SystemExit("Fewer than three source images contain Platelets; cannot make all splits.")
    items = sorted(groups.items())
    rng = random.Random(args.seed)
    rng.shuffle(items)
    total = sum(len(group_records) for _, group_records in items)
    targets = {
        "train": total * args.train_ratio,
        "val": total * args.val_ratio,
        "test": total * args.test_ratio,
    }
    assigned = Counter()
    result = {split: [] for split in SPLITS}
    for _, group_records in items:
        destination_split = max(SPLITS, key=lambda split: targets[split] - assigned[split])
        result[destination_split].extend(group_records)
        assigned[destination_split] += len(group_records)
    return result


def square_resize(crop: np.ndarray, image_size: int) -> np.ndarray | None:
    if crop.size == 0:
        return None
    height, width = crop.shape[:2]
    if min(height, width) < 3:
        return None
    side = max(height, width)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    padded = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    interpolation = cv2.INTER_AREA if side > image_size else cv2.INTER_CUBIC
    return cv2.resize(padded, (image_size, image_size), interpolation=interpolation)


def crop_record(record: PlateletRecord, image_size: int, padding_fraction: float) -> np.ndarray | None:
    image = imread_unicode(record.source_path)
    if image is None:
        return None
    left, top, right, bottom = record.xyxy
    padding = max(2, round(max(right - left, bottom - top) * padding_fraction))
    crop = image[
        max(0, top - padding) : min(image.shape[0], bottom + padding),
        max(0, left - padding) : min(image.shape[1], right + padding),
    ]
    return square_resize(crop, image_size)


def prepare_destination(destination: Path, overwrite: bool) -> Path:
    destination = destination.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not destination.is_relative_to(processed_root):
        raise SystemExit(f"Destination must be inside {processed_root}: {destination}")
    if destination.exists():
        if not overwrite:
            raise SystemExit(f"Destination exists: {destination}\nUse --overwrite to rebuild it.")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    return destination


def write_crops(
    split_records: dict[str, list[PlateletRecord]],
    destination: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, int], list[dict[str, Any]], Counter[str]]:
    counts: dict[str, int] = {}
    registry: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    seen_hashes: dict[str, str] = {}
    for split in SPLITS:
        output_dir = destination / split / "reference"
        output_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        for record in tqdm(
            sorted(split_records[split], key=lambda item: (item.source_relative_path, item.object_index)),
            desc=f"Writing {split}",
            unit="crop",
            disable=args.quiet,
        ):
            crop = crop_record(record, args.image_size, args.padding_fraction)
            if crop is None:
                skipped["unreadable_or_invalid_crop"] += 1
                continue
            pixel_hash = hashlib.sha256(crop.tobytes()).hexdigest()
            if pixel_hash in seen_hashes:
                skipped["exact_normalized_crop_duplicate"] += 1
                continue
            seen_hashes[pixel_hash] = split
            output_path = output_dir / f"{record.record_id}.jpg"
            if not imwrite_jpeg(output_path, crop):
                skipped["write_error"] += 1
                continue
            left, top, right, bottom = record.xyxy
            registry.append(
                {
                    "split": split,
                    "output_relative_path": output_path.relative_to(destination).as_posix(),
                    "source_split": record.source_split,
                    "source_relative_path": record.source_relative_path,
                    "source_group": record.group_id,
                    "object_index": record.object_index,
                    "x1": left,
                    "y1": top,
                    "x2": right,
                    "y2": bottom,
                    "normalized_pixel_sha256": pixel_hash,
                }
            )
            written += 1
        counts[split] = written
    return counts, registry, skipped


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_no_group_leakage(registry: list[dict[str, Any]]) -> int:
    locations: defaultdict[str, set[str]] = defaultdict(set)
    for row in registry:
        locations[str(row["source_group"])].add(str(row["split"]))
    return sum(len(splits) > 1 for splits in locations.values())


def main() -> int:
    args = parse_args()
    validate_args(args)
    config = read_config(args.config)
    source = args.source.resolve() if args.source else resolve_source(config)
    records, fields, collect_skips = collect_records(source)
    if not records:
        raise SystemExit("No valid BCCD Platelets boxes were found.")
    split_records = split_by_source_image(records, args)
    destination = prepare_destination(args.destination, args.overwrite)
    split_counts, registry, write_skips = write_crops(split_records, destination, args)
    leakage_count = validate_no_group_leakage(registry)
    if leakage_count:
        raise SystemExit(f"Source-image leakage detected in {leakage_count} groups.")
    if any(split_counts[split] == 0 for split in SPLITS):
        raise SystemExit(f"At least one generated split is empty: {split_counts}")
    write_csv(destination / "crop_registry.csv", registry)
    write_csv(destination / "field_density.csv", fields)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research-only one-class platelet appearance modelling",
        "source": str(source),
        "source_platelet_boxes": len(records),
        "image_size": args.image_size,
        "padding_fraction": args.padding_fraction,
        "split_counts": split_counts,
        "collect_skips": dict(sorted(collect_skips.items())),
        "write_skips": dict(sorted(write_skips.items())),
        "source_group_overlap_across_splits": leakage_count,
        "split_policy": "Deterministic 80/10/10 split by source smear image; all platelet crops from one field remain together.",
        "label_semantics": "BCCD supplies only the object label Platelets. The folder name reference does not assert that every crop is clinically normal and provides no aggregate label.",
        "density_definition": "platelets_per_megapixel = annotated_platelet_count / (image_width_px * image_height_px / 1e6). This image-space density is not a platelet count per microlitre.",
        "files": {"crop_registry": "crop_registry.csv", "field_density": "field_density.csv"},
        "clinical_note": "Research data only. Thrombocytopenia and bleeding risk require calibrated laboratory platelet counts, specimen metadata, and clinical validation.",
    }
    manifest_path = destination / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"BCCD Platelets boxes: {len(records)}")
    print(f"Prepared split counts: {split_counts}")
    print(f"Source-image leakage groups: {leakage_count}")
    print(f"Dataset: {destination}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
