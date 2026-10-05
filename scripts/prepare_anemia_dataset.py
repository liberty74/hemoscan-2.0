"""Prepare a leakage-aware AneRBC-II Anemic/Healthy patch dataset.

Each AneRBC-I source image was divided into twelve AneRBC-II patches named
``xxxx_yy_a.png`` or ``xxxx_yy_h.png``. The four-digit ``xxxx`` identifier is
therefore the split group: all twelve derivatives of one source image stay in
the same train/validation/test partition.

RGB_segmented images are multi-cell field patches, not isolated RBC crops.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEARCH_ROOT = PROJECT_ROOT / "Анемия для 3 иишки"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "anemia_classification"
CLASSES = ("Anemic", "Healthy")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
FILENAME_PATTERN = re.compile(r"^(?P<parent>\d{4})_(?P<tile>\d{2})_(?P<marker>[ah])$", re.IGNORECASE)


@dataclass(frozen=True)
class ImageRecord:
    label: str
    source_path: Path
    source_relative_path: str
    parent_image_id: str
    tile_id: str
    raw_sha256: str
    normalized_pixel_sha256: str
    source_width: int
    source_height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate, de-duplicate and group-split AneRBC-II RGB_segmented patches."
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Path to AneRBC-II; auto-discovered under 'Анемия для 3 иишки' by default.",
    )
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--image-size", type=int, choices=(128,), default=128)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def validate_ratios(args: argparse.Namespace) -> None:
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio <= 0 for ratio in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise SystemExit("train/val/test ratios must be positive and sum to 1.")


def discover_anerbc_ii(search_root: Path) -> Path:
    if not search_root.is_dir():
        raise SystemExit(f"AneRBC search root does not exist: {search_root}")
    candidates = sorted(
        path for path in search_root.rglob("*") if path.is_dir() and path.name.casefold() == "anerbc-ii"
    )
    if len(candidates) != 1:
        raise SystemExit(f"Expected exactly one AneRBC-II directory under {search_root}; found {candidates}")
    return candidates[0]


def normalized_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def resolve_rgb_class_directory(source: Path, label: str) -> Path:
    wanted_class = label.casefold()
    class_candidates = [
        child
        for child in source.iterdir()
        if child.is_dir() and wanted_class in child.name.casefold()
    ]
    if len(class_candidates) != 1:
        raise SystemExit(f"Expected one {label} class directory under {source}; found {class_candidates}")
    rgb_candidates = [
        child
        for child in class_candidates[0].iterdir()
        if child.is_dir() and normalized_name(child.name) == "rgbsegmented"
    ]
    if len(rgb_candidates) != 1:
        raise SystemExit(
            f"Expected one RGB_segmented directory under {class_candidates[0]}; found {rgb_candidates}"
        )
    return rgb_candidates[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_image(path: Path, image_size: int) -> tuple[Image.Image, tuple[int, int]]:
    with Image.open(path) as image:
        image.load()
        source_size = image.size
        rgb = image.convert("RGB")
        normalized = ImageOps.pad(
            rgb,
            (image_size, image_size),
            method=Image.Resampling.LANCZOS,
            color=(255, 255, 255),
            centering=(0.5, 0.5),
        )
        return normalized.copy(), source_size


def collect_records(
    source: Path, image_size: int, quiet: bool
) -> tuple[list[ImageRecord], list[dict[str, str]], dict[str, int]]:
    records: list[ImageRecord] = []
    broken: list[dict[str, str]] = []
    size_counts: Counter[str] = Counter()
    class_directories = {label: resolve_rgb_class_directory(source, label) for label in CLASSES}
    paths: list[tuple[str, Path]] = []
    for label, directory in class_directories.items():
        paths.extend(
            (label, path)
            for path in sorted(directory.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    for label, path in tqdm(paths, desc="Auditing AneRBC-II", unit="image", disable=quiet):
        match = FILENAME_PATTERN.fullmatch(path.stem)
        expected_marker = "a" if label == "Anemic" else "h"
        if match is None or match.group("marker").casefold() != expected_marker:
            broken.append({"path": str(path), "reason": "unexpected_filename_or_class_marker"})
            continue
        try:
            raw_hash = sha256_file(path)
            normalized, (width, height) = normalize_image(path, image_size)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            broken.append({"path": str(path), "reason": f"decode_or_read_error: {error}"})
            continue
        normalized_hash = hashlib.sha256(normalized.tobytes()).hexdigest()
        size_counts[f"{width}x{height}"] += 1
        parent = match.group("parent")
        records.append(
            ImageRecord(
                label=label,
                source_path=path,
                source_relative_path=path.relative_to(source).as_posix(),
                parent_image_id=f"{label}:{parent}",
                tile_id=match.group("tile"),
                raw_sha256=raw_hash,
                normalized_pixel_sha256=normalized_hash,
                source_width=width,
                source_height=height,
            )
        )
    return records, broken, dict(sorted(size_counts.items()))


def deduplicate_by(
    records: Iterable[ImageRecord],
    key: Callable[[ImageRecord], str],
    stage: str,
) -> tuple[list[ImageRecord], dict[str, Any]]:
    groups: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    retained: list[ImageRecord] = []
    duplicate_details: list[dict[str, Any]] = []
    conflicting_groups: list[dict[str, Any]] = []
    filtered_count = 0
    for digest, group in sorted(groups.items()):
        group = sorted(group, key=lambda item: item.source_relative_path)
        labels = sorted({item.label for item in group})
        if len(labels) > 1:
            conflicting_groups.append(
                {
                    "digest": digest,
                    "labels": labels,
                    "filtered": [item.source_relative_path for item in group],
                }
            )
            filtered_count += len(group)
            continue
        retained.append(group[0])
        if len(group) > 1:
            duplicate_details.append(
                {
                    "digest": digest,
                    "label": labels[0],
                    "kept": group[0].source_relative_path,
                    "filtered": [item.source_relative_path for item in group[1:]],
                }
            )
            filtered_count += len(group) - 1
    return retained, {
        "stage": stage,
        "duplicate_groups": len(duplicate_details),
        "conflicting_label_groups": len(conflicting_groups),
        "files_filtered": filtered_count,
        "duplicates": duplicate_details,
        "conflicts": conflicting_groups,
    }


def split_by_parent_image(
    records: Iterable[ImageRecord], args: argparse.Namespace
) -> tuple[dict[str, list[ImageRecord]], dict[str, dict[str, int]]]:
    by_label: defaultdict[str, defaultdict[str, list[ImageRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        by_label[record.label][record.parent_image_id].append(record)
    result = {split: [] for split in SPLITS}
    group_counts: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    for label in CLASSES:
        groups = sorted(by_label[label].items())
        if len(groups) < 3:
            raise SystemExit(f"Class {label!r} has fewer than three parent-image groups.")
        rng = random.Random(f"{args.seed}:{label}")
        rng.shuffle(groups)
        train_end = int(len(groups) * args.train_ratio)
        val_end = train_end + int(len(groups) * args.val_ratio)
        partitions = {
            "train": groups[:train_end],
            "val": groups[train_end:val_end],
            "test": groups[val_end:],
        }
        for split, group_items in partitions.items():
            group_counts[split][label] = len(group_items)
            for _, group_records in group_items:
                result[split].extend(group_records)
    return result, group_counts


def balance_splits(
    split_records: dict[str, list[ImageRecord]], seed: int
) -> tuple[dict[str, list[ImageRecord]], dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    balanced: dict[str, list[ImageRecord]] = {}
    before: dict[str, dict[str, int]] = {}
    discarded: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        by_label: defaultdict[str, list[ImageRecord]] = defaultdict(list)
        for record in split_records[split]:
            by_label[record.label].append(record)
        before[split] = {label: len(by_label[label]) for label in CLASSES}
        limit = min(before[split].values())
        if limit < 1:
            raise SystemExit(f"Split {split!r} has an empty class before balancing: {before[split]}")
        selected: list[ImageRecord] = []
        discarded[split] = {}
        for label in CLASSES:
            candidates = sorted(by_label[label], key=lambda item: item.source_relative_path)
            rng = random.Random(f"{seed}:balance:{split}:{label}")
            rng.shuffle(candidates)
            selected.extend(candidates[:limit])
            discarded[split][label] = len(candidates) - limit
        selected.sort(key=lambda item: (item.label, item.parent_image_id, item.tile_id))
        balanced[split] = selected
    return balanced, before, discarded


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


def write_dataset(
    split_records: dict[str, list[ImageRecord]],
    destination: Path,
    image_size: int,
    quiet: bool,
) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    counts: dict[str, dict[str, int]] = {}
    registry: list[dict[str, Any]] = []
    for split in SPLITS:
        split_counts: Counter[str] = Counter()
        for record in tqdm(split_records[split], desc=f"Writing {split}", unit="image", disable=quiet):
            output_dir = destination / split / record.label
            output_dir.mkdir(parents=True, exist_ok=True)
            parent = record.parent_image_id.split(":", 1)[1]
            output_path = output_dir / (
                f"{record.label.lower()}_{parent}_{record.tile_id}_{record.raw_sha256[:12]}.png"
            )
            try:
                normalized, _ = normalize_image(record.source_path, image_size)
                normalized.save(output_path, format="PNG", optimize=False)
            except (OSError, UnidentifiedImageError, ValueError) as error:
                raise SystemExit(f"Failed while writing {record.source_path}: {error}") from error
            split_counts[record.label] += 1
            registry.append(
                {
                    "split": split,
                    "label": record.label,
                    "parent_image_id": record.parent_image_id,
                    "tile_id": record.tile_id,
                    "raw_sha256": record.raw_sha256,
                    "normalized_pixel_sha256": record.normalized_pixel_sha256,
                    "source_relative_path": record.source_relative_path,
                    "output_relative_path": output_path.relative_to(destination).as_posix(),
                }
            )
        counts[split] = {label: split_counts[label] for label in CLASSES}
    return counts, registry


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def leakage_audit(registry: list[dict[str, Any]]) -> dict[str, int]:
    parent_locations: defaultdict[str, set[str]] = defaultdict(set)
    raw_locations: defaultdict[str, set[str]] = defaultdict(set)
    pixel_locations: defaultdict[str, set[str]] = defaultdict(set)
    for row in registry:
        parent_locations[str(row["parent_image_id"])].add(str(row["split"]))
        raw_locations[str(row["raw_sha256"])].add(str(row["split"]))
        pixel_locations[str(row["normalized_pixel_sha256"])].add(str(row["split"]))
    return {
        "parent_groups_across_splits": sum(len(value) > 1 for value in parent_locations.values()),
        "raw_sha256_across_splits": sum(len(value) > 1 for value in raw_locations.values()),
        "normalized_pixel_sha256_across_splits": sum(len(value) > 1 for value in pixel_locations.values()),
    }


def main() -> int:
    args = parse_args()
    validate_ratios(args)
    source = args.source.resolve() if args.source else discover_anerbc_ii(DEFAULT_SEARCH_ROOT)
    if not source.is_dir():
        raise SystemExit(f"AneRBC-II source does not exist: {source}")
    records, broken, source_sizes = collect_records(source, args.image_size, args.quiet)
    source_counts = Counter(record.label for record in records)
    raw_unique, raw_duplicate_report = deduplicate_by(
        records, lambda record: record.raw_sha256, "raw_file_sha256"
    )
    clean_records, normalized_duplicate_report = deduplicate_by(
        raw_unique, lambda record: record.normalized_pixel_sha256, "normalized_128x128_pixel_sha256"
    )
    split_records, group_counts = split_by_parent_image(clean_records, args)
    balanced_records, pre_balance_counts, balance_discarded = balance_splits(split_records, args.seed)
    destination = prepare_destination(args.destination, args.overwrite)
    split_counts, registry = write_dataset(
        balanced_records, destination, args.image_size, args.quiet
    )
    leakage = leakage_audit(registry)
    if any(leakage.values()):
        raise SystemExit(f"Leakage detected after writing: {leakage}")
    for split, counts in split_counts.items():
        if counts["Anemic"] != counts["Healthy"] or counts["Anemic"] < 1:
            raise SystemExit(f"Output split {split!r} is not balanced: {counts}")
    write_csv(destination / "records.csv", registry)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research-only AneRBC-II Anemic versus Healthy RGB patch classification",
        "source": str(source),
        "resolved_class_directories": {
            label: str(resolve_rgb_class_directory(source, label)) for label in CLASSES
        },
        "source_decoded_counts": {label: source_counts[label] for label in CLASSES},
        "broken_or_rejected_files": broken,
        "source_size_counts": source_sizes,
        "raw_sha256_deduplication": raw_duplicate_report,
        "normalized_pixel_deduplication": normalized_duplicate_report,
        "clean_records_before_split": len(clean_records),
        "parent_group_counts": group_counts,
        "pre_balance_split_counts": pre_balance_counts,
        "balance_discarded": balance_discarded,
        "split_counts": split_counts,
        "image_size": args.image_size,
        "resize_policy": "Preserve aspect ratio with white letterbox padding; Lanczos resampling to 128x128 RGB PNG.",
        "split_policy": "Label-stratified 80/10/10 split by class-specific four-digit AneRBC-I parent image ID. All 12 AneRBC-II tiles from one parent remain in one split.",
        "leakage_audit": leakage,
        "class_balance_policy": "Under-sample only after group split when needed, producing exactly equal Anemic and Healthy image counts within every split.",
        "sample_unit": "AneRBC-II RGB_segmented multi-cell field patch (306x320 before resizing), not an isolated individual RBC.",
        "registry": "records.csv",
        "clinical_note": "Image-level AneRBC labels do not establish a diagnosis from one RBC. External patient-level validation and paired laboratory indices are required.",
    }
    manifest_path = destination / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"AneRBC-II source: {source}")
    print(f"Decoded source counts: {dict(source_counts)}")
    print(f"Broken/rejected: {len(broken)}")
    print(
        "Duplicate files filtered: "
        f"raw={raw_duplicate_report['files_filtered']}, "
        f"normalized={normalized_duplicate_report['files_filtered']}"
    )
    print(f"Prepared balanced splits: {split_counts}")
    print(f"Leakage audit: {leakage}")
    print(f"Dataset: {destination}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
