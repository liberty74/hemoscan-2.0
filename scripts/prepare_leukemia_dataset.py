"""Create a de-duplicated, stratified C-NMC ALL/HEM classification dataset.

The raw C-NMC archive is never modified. Every image is SHA-256 hashed; one
deterministic representative of each exact-byte duplicate group is copied to
``data/processed/leukemia_classification``. New train/val/test splits are made
after de-duplication, stratified by ``all`` and ``hem`` labels.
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
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "leukemia_classification"
CLASSES = ("all", "hem")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ImageRecord:
    label: str
    source_path: Path
    source_relative_path: str
    source_fold: str | None
    sha256: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hash, de-duplicate and stratify C-NMC ALL/HEM cell images."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", type=Path, help="C-NMC root; defaults to configs/datasets.json.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def read_dataset_config(config_path: Path) -> dict[str, Any]:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset config {config_path}: {error}") from error


def resolve_source(config: dict[str, Any]) -> Path:
    entry = config.get("datasets", {}).get("c_nmc_leukemia", {})
    for candidate_path in entry.get("candidate_paths", []):
        candidate = PROJECT_ROOT / candidate_path
        if candidate.is_dir():
            return candidate
    raise SystemExit("C-NMC source was not found from configs/datasets.json; use --source.")


def validate_ratios(args: argparse.Namespace) -> None:
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio <= 0 for ratio in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise SystemExit("--train-ratio, --val-ratio and --test-ratio must be positive and sum to 1.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
    except OSError as error:
        raise RuntimeError(f"Cannot hash {path}: {error}") from error
    return digest.hexdigest()


def infer_label_and_fold(source_root: Path, image_path: Path) -> tuple[str, str | None]:
    relative_parts = image_path.relative_to(source_root).parts
    labels = [part.casefold() for part in relative_parts[:-1] if part.casefold() in CLASSES]
    if len(set(labels)) != 1:
        raise RuntimeError(
            f"Cannot determine exactly one ALL/HEM label from path {image_path.relative_to(source_root)}"
        )
    folds = [part for part in relative_parts[:-1] if part.casefold().startswith("fold_")]
    return labels[0], (folds[0] if folds else None)


def discover_and_hash_images(source_root: Path, quiet: bool) -> tuple[list[ImageRecord], list[str]]:
    image_paths = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise SystemExit(f"No images were found under {source_root}")
    records: list[ImageRecord] = []
    errors: list[str] = []
    for path in tqdm(image_paths, desc="Hashing C-NMC", unit="image", disable=quiet):
        try:
            label, fold = infer_label_and_fold(source_root, path)
            digest = sha256_file(path)
        except RuntimeError as error:
            errors.append(str(error))
            continue
        records.append(
            ImageRecord(
                label=label,
                source_path=path,
                source_relative_path=path.relative_to(source_root).as_posix(),
                source_fold=fold,
                sha256=digest,
            )
        )
    return records, errors


def deduplicate(records: Iterable[ImageRecord]) -> tuple[list[ImageRecord], dict[str, Any]]:
    by_hash: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record)
    canonical: list[ImageRecord] = []
    duplicate_groups: list[dict[str, Any]] = []
    for digest, group in sorted(by_hash.items()):
        group = sorted(group, key=lambda record: record.source_relative_path)
        labels = sorted({record.label for record in group})
        if len(labels) != 1:
            paths = [record.source_relative_path for record in group]
            raise SystemExit(
                f"Conflicting ALL/HEM labels share SHA-256 {digest}: {paths}. Dataset was not written."
            )
        canonical.append(group[0])
        if len(group) > 1:
            duplicate_groups.append(
                {
                    "sha256": digest,
                    "label": labels[0],
                    "kept": group[0].source_relative_path,
                    "filtered": [record.source_relative_path for record in group[1:]],
                    "folds": sorted({record.source_fold for record in group if record.source_fold}),
                }
            )
    report = {
        "duplicate_groups": len(duplicate_groups),
        "duplicate_files_filtered": sum(len(group["filtered"]) for group in duplicate_groups),
        "duplicate_groups_detail": duplicate_groups,
    }
    return canonical, report


def stratified_split(records: Iterable[ImageRecord], args: argparse.Namespace) -> dict[str, list[ImageRecord]]:
    """Preserve every class's distribution while producing deterministic 80/10/10 splits."""
    by_label: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_label[record.label].append(record)
    if set(by_label) != set(CLASSES):
        raise SystemExit(f"Expected classes {CLASSES}; found {sorted(by_label)}")
    result = {split: [] for split in SPLITS}
    for label in CLASSES:
        items = sorted(by_label[label], key=lambda record: record.sha256)
        rng = random.Random(f"{args.seed}:{label}")
        rng.shuffle(items)
        count = len(items)
        train_end = int(count * args.train_ratio)
        val_end = train_end + int(count * args.val_ratio)
        if train_end == 0 or val_end == train_end or val_end == count:
            raise SystemExit(f"Class {label!r} is too small for all requested splits.")
        result["train"].extend(items[:train_end])
        result["val"].extend(items[train_end:val_end])
        result["test"].extend(items[val_end:])
    for split in SPLITS:
        result[split].sort(key=lambda record: (record.label, record.sha256))
    return result


def prepare_destination(destination: Path, overwrite: bool) -> Path:
    destination = destination.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not destination.is_relative_to(processed_root):
        raise SystemExit(f"Destination must be inside {processed_root}: {destination}")
    if destination.exists():
        if not overwrite:
            raise SystemExit(f"Destination already exists: {destination}\nUse --overwrite to rebuild generated data.")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    return destination


def copy_split_records(
    split_records: dict[str, list[ImageRecord]], destination: Path, quiet: bool
) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
    counts: dict[str, dict[str, int]] = {}
    registry: list[dict[str, str]] = []
    for split in SPLITS:
        split_counts: Counter[str] = Counter()
        for record in tqdm(split_records[split], desc=f"Copying {split}", unit="image", disable=quiet):
            output_dir = destination / split / record.label
            output_dir.mkdir(parents=True, exist_ok=True)
            output_name = f"{record.sha256}{record.source_path.suffix.lower()}"
            output_path = output_dir / output_name
            try:
                shutil.copy2(record.source_path, output_path)
            except OSError as error:
                raise SystemExit(f"Could not copy {record.source_path} to {output_path}: {error}") from error
            split_counts[record.label] += 1
            registry.append(
                {
                    "split": split,
                    "label": record.label,
                    "sha256": record.sha256,
                    "source_fold": record.source_fold or "",
                    "source_relative_path": record.source_relative_path,
                    "output_relative_path": output_path.relative_to(destination).as_posix(),
                }
            )
        counts[split] = {label: split_counts[label] for label in CLASSES}
    return counts, registry


def write_registry(destination: Path, rows: list[dict[str, str]]) -> None:
    field_names = [
        "split",
        "label",
        "sha256",
        "source_fold",
        "source_relative_path",
        "output_relative_path",
    ]
    with (destination / "records.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(rows)


def validate_output_counts(counts: dict[str, dict[str, int]]) -> None:
    for split, class_counts in counts.items():
        if any(class_counts[label] < 1 for label in CLASSES):
            raise SystemExit(f"Output split {split!r} has an empty class: {class_counts}")


def main() -> int:
    args = parse_args()
    validate_ratios(args)
    config = read_dataset_config(args.config)
    source = args.source.resolve() if args.source else resolve_source(config)
    if not source.is_dir():
        raise SystemExit(f"Source directory does not exist: {source}")

    hashed_records, hash_errors = discover_and_hash_images(source, args.quiet)
    if hash_errors:
        examples = "\n".join(hash_errors[:10])
        raise SystemExit(f"Could not hash {len(hash_errors)} source files; no output was written:\n{examples}")
    clean_records, duplicate_report = deduplicate(hashed_records)
    split_records = stratified_split(clean_records, args)
    destination = prepare_destination(args.destination, args.overwrite)
    split_counts, registry = copy_split_records(split_records, destination, args.quiet)
    validate_output_counts(split_counts)
    write_registry(destination, registry)

    source_class_counts = Counter(record.label for record in hashed_records)
    clean_class_counts = Counter(record.label for record in clean_records)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research-only C-NMC ALL versus HEM cell classification",
        "source": str(source),
        "source_images_hashed": len(hashed_records),
        "source_class_counts": {label: source_class_counts[label] for label in CLASSES},
        "clean_images": len(clean_records),
        "clean_class_counts": {label: clean_class_counts[label] for label in CLASSES},
        "exact_sha256_duplicate_audit": duplicate_report,
        "split_ratios_requested": {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        "split_counts": split_counts,
        "split_policy": "New deterministic image-level, label-stratified split after SHA-256 de-duplication. Each retained SHA-256 hash appears in exactly one split.",
        "class_balance_policy": "All de-duplicated cells are retained. ALL/HEM proportions are stratified across splits; class-balanced sampling is applied only during model training.",
        "registry": "records.csv",
        "clinical_note": "C-NMC labels individual cells as ALL/HEM. This research dataset cannot by itself validate diagnosis of acute leukemia from a patient blood smear.",
    }
    manifest_path = destination / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Source images hashed: {len(hashed_records)}")
    print(f"Exact duplicate groups: {duplicate_report['duplicate_groups']}; files filtered: {duplicate_report['duplicate_files_filtered']}")
    print(f"Clean images: {len(clean_records)}")
    print(f"Split counts: {split_counts}")
    print(f"Dataset created: {destination}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
