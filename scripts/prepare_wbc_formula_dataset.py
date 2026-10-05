"""Prepare a patient-disjoint five-class WBC differential dataset.

The default source is the KU-Optofil PBC dataset.  Its official
``metadata_with_patient_level_splits.csv`` keeps every anonymized patient in
exactly one split.  The canonical five differential classes are selected:
Basophil, Eosinophil, Lymphocyte, Monocyte and Neutrophil.  KU-Optofil's
segmented and band neutrophil labels are merged into the last class.

Class imbalance is intentionally not "fixed" by deleting most cells.  The
script writes inverse-frequency training weights which are consumed by
``train_wbc_formula_classifier.py``.  Validation and test distributions remain
untouched, so reported metrics reflect the official patient-level split.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "raw" / "KU-Optofil PBC"
DEFAULT_METADATA_NAME = "metadata_with_patient_level_splits.csv"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "wbc_formula"
DATASET_URL = "https://zenodo.org/records/17333317"
CLASSES = ("Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
REQUIRED_METADATA_COLUMNS = {"patient_id", "image_name", "path", "cell_type", "split"}
SOURCE_CLASS_MAP = {
    "basophil": "Basophil",
    "eosinophil": "Eosinophil",
    "lymphocyte": "Lymphocyte",
    "monocyte": "Monocyte",
    "segmented_neutrophil": "Neutrophil",
    "band_neutrophil": "Neutrophil",
}
SPLIT_MAP = {"train": "train", "validation": "val", "val": "val", "test": "test"}


@dataclass(frozen=True)
class ImageRecord:
    label: str
    source_label: str
    source_path: Path
    source_relative_path: str
    patient_id: str
    split: str
    raw_sha256: str
    normalized_pixel_sha256: str
    source_width: int
    source_height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate KU-Optofil PBC, remove exact duplicates and materialize "
            "the official patient-level five-class WBC split."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--metadata",
        type=Path,
        help=(
            "Official patient-level CSV. Default: "
            "<source>/metadata_with_patient_level_splits.csv."
        ),
    )
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--image-size", type=int, choices=(128,), default=128)
    parser.add_argument(
        "--exclude-band-neutrophils",
        action="store_true",
        help=(
            "Exclude band_neutrophil instead of merging it into Neutrophil. "
            "The default merge matches a closed five-part differential model."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def normalize_token(value: str) -> str:
    value = value.strip().casefold().replace("-", " ").replace("/", " ")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_image(path: Path, image_size: int) -> tuple[Image.Image, tuple[int, int]]:
    with Image.open(path) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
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


def load_metadata(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(
            f"Patient-level metadata was not found: {path}\n"
            f"Download {DEFAULT_METADATA_NAME} from {DATASET_URL}."
        )
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_METADATA_COLUMNS - columns
        if missing:
            raise SystemExit(
                f"Metadata columns are incompatible; missing {sorted(missing)} in {path}."
            )
        return [
            {str(key): str(value or "").strip() for key, value in row.items()}
            for row in reader
        ]


def selected_class_map(exclude_band_neutrophils: bool) -> dict[str, str]:
    mapping = dict(SOURCE_CLASS_MAP)
    if exclude_band_neutrophils:
        mapping.pop("band_neutrophil")
    return mapping


def index_source_images(source: Path, quiet: bool) -> dict[str, list[Path]]:
    if not source.is_dir():
        raise SystemExit(
            f"WBC source directory does not exist: {source}\n"
            f"Download dataset.zip from {DATASET_URL} and extract it under this directory."
        )
    paths = [
        path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise SystemExit(
            f"No cell images were found under {source}.\n"
            f"Download dataset.zip from {DATASET_URL}, then extract it here."
        )
    by_name: defaultdict[str, list[Path]] = defaultdict(list)
    for path in tqdm(paths, desc="Indexing KU-Optofil images", unit="image", disable=quiet):
        by_name[path.name.casefold()].append(path)
    return dict(by_name)


def resolve_image_path(
    source: Path,
    row: dict[str, str],
    by_name: dict[str, list[Path]],
) -> tuple[Path | None, str | None]:
    image_name = Path(row["image_name"]).name
    # Split path components explicitly so both POSIX and Windows metadata work.
    metadata_parts = [part for part in re.split(r"[/\\]+", row["path"]) if part]
    direct_candidates = [
        source.joinpath(*metadata_parts, image_name),
        source.joinpath("dataset", *metadata_parts, image_name),
    ]
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate, None
    candidates = by_name.get(image_name.casefold(), [])
    if len(candidates) == 1:
        return candidates[0], None
    if len(candidates) > 1:
        suffix = "/".join([*metadata_parts, image_name]).casefold()
        matching = [
            path for path in candidates if path.as_posix().casefold().endswith(suffix)
        ]
        if len(matching) == 1:
            return matching[0], None
        return None, f"ambiguous_image_name:{len(candidates)}_matches"
    return None, "image_missing_from_extracted_archive"


def validate_patient_split_rows(
    rows: Iterable[dict[str, str]], class_map: dict[str, str]
) -> dict[str, str]:
    patient_splits: defaultdict[str, set[str]] = defaultdict(set)
    for row in rows:
        if normalize_token(row["cell_type"]) not in class_map:
            continue
        patient = row["patient_id"]
        source_split = normalize_token(row["split"])
        if not patient:
            raise SystemExit("Official metadata contains an empty patient_id.")
        if source_split not in SPLIT_MAP:
            raise SystemExit(f"Unsupported official split {row['split']!r}.")
        patient_splits[patient].add(SPLIT_MAP[source_split])
    leaks = {
        patient: sorted(splits)
        for patient, splits in patient_splits.items()
        if len(splits) > 1
    }
    if leaks:
        preview = dict(list(sorted(leaks.items()))[:10])
        raise SystemExit(f"Official metadata leaks patients across splits: {preview}")
    return {patient: next(iter(splits)) for patient, splits in patient_splits.items()}


def collect_records(
    source: Path,
    rows: list[dict[str, str]],
    class_map: dict[str, str],
    image_size: int,
    quiet: bool,
) -> tuple[list[ImageRecord], list[dict[str, str]], dict[str, int]]:
    by_name = index_source_images(source, quiet)
    selected_rows = [
        row for row in rows if normalize_token(row["cell_type"]) in class_map
    ]
    records: list[ImageRecord] = []
    rejected: list[dict[str, str]] = []
    source_sizes: Counter[str] = Counter()
    for row in tqdm(
        selected_rows, desc="Auditing WBC formula cells", unit="image", disable=quiet
    ):
        source_label = normalize_token(row["cell_type"])
        split_token = normalize_token(row["split"])
        image_path, resolution_error = resolve_image_path(source, row, by_name)
        if image_path is None:
            rejected.append(
                {
                    "image_name": row["image_name"],
                    "patient_id": row["patient_id"],
                    "reason": str(resolution_error),
                }
            )
            continue
        try:
            raw_hash = sha256_file(image_path)
            normalized, (width, height) = normalize_image(image_path, image_size)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            rejected.append(
                {
                    "image_name": row["image_name"],
                    "patient_id": row["patient_id"],
                    "reason": f"decode_or_read_error:{error}",
                }
            )
            continue
        pixel_hash = hashlib.sha256(normalized.tobytes()).hexdigest()
        source_sizes[f"{width}x{height}"] += 1
        records.append(
            ImageRecord(
                label=class_map[source_label],
                source_label=source_label,
                source_path=image_path,
                source_relative_path=image_path.relative_to(source).as_posix(),
                patient_id=row["patient_id"],
                split=SPLIT_MAP[split_token],
                raw_sha256=raw_hash,
                normalized_pixel_sha256=pixel_hash,
                source_width=width,
                source_height=height,
            )
        )
    return records, rejected, dict(sorted(source_sizes.items()))


def deduplicate_by(
    records: Iterable[ImageRecord],
    key: Callable[[ImageRecord], str],
    stage: str,
) -> tuple[list[ImageRecord], dict[str, Any]]:
    groups: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[key(record)].append(record)
    retained: list[ImageRecord] = []
    duplicates: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    for digest, group in sorted(groups.items()):
        group = sorted(
            group,
            key=lambda item: (
                item.split,
                item.label,
                item.patient_id,
                item.source_relative_path,
            ),
        )
        identities = {(item.label, item.patient_id, item.split) for item in group}
        if len(identities) > 1:
            quarantined.append(
                {
                    "digest": digest,
                    "identities": [list(value) for value in sorted(identities)],
                    "files": [item.source_relative_path for item in group],
                }
            )
            continue
        retained.append(group[0])
        if len(group) > 1:
            duplicates.append(
                {
                    "digest": digest,
                    "kept": group[0].source_relative_path,
                    "filtered": [item.source_relative_path for item in group[1:]],
                }
            )
    return retained, {
        "stage": stage,
        "duplicate_groups": len(duplicates),
        "quarantined_conflicting_groups": len(quarantined),
        "files_filtered_as_duplicates": sum(len(item["filtered"]) for item in duplicates),
        "files_quarantined": sum(len(item["files"]) for item in quarantined),
        "duplicates": duplicates,
        "quarantined": quarantined,
    }


def split_records(records: Iterable[ImageRecord]) -> dict[str, list[ImageRecord]]:
    result = {split: [] for split in SPLITS}
    for record in records:
        result[record.split].append(record)
    for split in SPLITS:
        result[split].sort(
            key=lambda item: (item.label, item.patient_id, item.source_relative_path)
        )
        counts = Counter(record.label for record in result[split])
        missing = [label for label in CLASSES if counts[label] < 1]
        if missing:
            raise SystemExit(f"Official split {split!r} has empty classes: {missing}.")
    return result


def inverse_frequency_weights(train_records: Iterable[ImageRecord]) -> dict[str, float]:
    counts = Counter(record.label for record in train_records)
    total = sum(counts.values())
    if any(counts[label] < 1 for label in CLASSES):
        raise SystemExit(f"Cannot compute class weights from train counts: {counts}")
    return {
        label: total / (len(CLASSES) * counts[label])
        for label in CLASSES
    }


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


def safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_")
    return cleaned or "unknown"


def write_dataset(
    by_split: dict[str, list[ImageRecord]],
    destination: Path,
    image_size: int,
    quiet: bool,
) -> tuple[dict[str, dict[str, int]], list[dict[str, Any]]]:
    counts: dict[str, dict[str, int]] = {}
    registry: list[dict[str, Any]] = []
    for split in SPLITS:
        split_counts: Counter[str] = Counter()
        for record in tqdm(
            by_split[split], desc=f"Writing {split}", unit="image", disable=quiet
        ):
            output_dir = destination / split / record.label
            output_dir.mkdir(parents=True, exist_ok=True)
            output_name = (
                f"{safe_component(record.patient_id)}_"
                f"{safe_component(record.source_path.stem)}_"
                f"{record.raw_sha256[:12]}.png"
            )
            output_path = output_dir / output_name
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
                    "source_label": record.source_label,
                    "patient_id": record.patient_id,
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


def leakage_audit(registry: Iterable[dict[str, Any]]) -> dict[str, int]:
    patient_locations: defaultdict[str, set[str]] = defaultdict(set)
    raw_locations: defaultdict[str, set[str]] = defaultdict(set)
    pixel_locations: defaultdict[str, set[str]] = defaultdict(set)
    for row in registry:
        patient_locations[str(row["patient_id"])].add(str(row["split"]))
        raw_locations[str(row["raw_sha256"])].add(str(row["split"]))
        pixel_locations[str(row["normalized_pixel_sha256"])].add(str(row["split"]))
    return {
        "patients_across_splits": sum(len(value) > 1 for value in patient_locations.values()),
        "raw_sha256_across_splits": sum(len(value) > 1 for value in raw_locations.values()),
        "normalized_pixel_sha256_across_splits": sum(
            len(value) > 1 for value in pixel_locations.values()
        ),
    }


def count_patients(by_split: dict[str, list[ImageRecord]]) -> dict[str, int]:
    return {
        split: len({record.patient_id for record in records})
        for split, records in by_split.items()
    }


def main() -> int:
    args = parse_args()
    source = args.source.expanduser().resolve()
    metadata_path = (
        args.metadata.expanduser().resolve()
        if args.metadata
        else source / DEFAULT_METADATA_NAME
    )
    rows = load_metadata(metadata_path)
    class_map = selected_class_map(args.exclude_band_neutrophils)
    official_patient_splits = validate_patient_split_rows(rows, class_map)
    records, rejected, source_sizes = collect_records(
        source, rows, class_map, args.image_size, args.quiet
    )
    decoded_counts = Counter(record.label for record in records)
    missing_decoded_classes = [label for label in CLASSES if decoded_counts[label] < 1]
    if missing_decoded_classes:
        raise SystemExit(f"No decodable images for classes: {missing_decoded_classes}")
    raw_unique, raw_duplicate_report = deduplicate_by(
        records, lambda record: record.raw_sha256, "raw_file_sha256"
    )
    clean_records, pixel_duplicate_report = deduplicate_by(
        raw_unique,
        lambda record: record.normalized_pixel_sha256,
        "normalized_128x128_rgb_pixel_sha256",
    )
    by_split = split_records(clean_records)
    class_weights = inverse_frequency_weights(by_split["train"])
    destination = prepare_destination(args.destination, args.overwrite)
    split_counts, registry = write_dataset(
        by_split, destination, args.image_size, args.quiet
    )
    leakage = leakage_audit(registry)
    if any(leakage.values()):
        raise SystemExit(f"Leakage detected after materialization: {leakage}")
    write_csv(destination / "records.csv", registry)
    (destination / "class_weights.json").write_text(
        json.dumps(class_weights, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total = sum(sum(counts.values()) for counts in split_counts.values())
    realized_split_ratios = {
        split: sum(split_counts[split].values()) / total for split in SPLITS
    }
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research-only five-class WBC differential classification",
        "source_dataset": "KU-Optofil Peripheral Blood Cell Dataset",
        "source_doi": "10.5281/zenodo.17333317",
        "source_url": DATASET_URL,
        "license": "CC BY 4.0",
        "source_root": str(source),
        "metadata": str(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "metadata_row_count": len(rows),
        "official_selected_patient_count": len(official_patient_splits),
        "selected_source_class_mapping": class_map,
        "class_names": list(CLASSES),
        "class_to_idx": {label: index for index, label in enumerate(CLASSES)},
        "decoded_before_deduplication": {
            label: decoded_counts[label] for label in CLASSES
        },
        "broken_missing_or_rejected": rejected,
        "source_size_counts": source_sizes,
        "raw_sha256_deduplication": raw_duplicate_report,
        "normalized_pixel_deduplication": pixel_duplicate_report,
        "clean_record_count": len(clean_records),
        "patient_counts": count_patients(by_split),
        "split_counts": split_counts,
        "realized_split_ratios": realized_split_ratios,
        "image_size": args.image_size,
        "resize_policy": "EXIF transpose; RGB; preserve aspect ratio with white letterbox; Lanczos to 128x128 PNG.",
        "split_policy": "Official KU-Optofil patient-level split from metadata_with_patient_level_splits.csv. Physical source folder names are ignored for assignment.",
        "balance_policy": "No validation/test deletion and no pre-split augmentation. Preserve all patient-disjoint cells; train with inverse-frequency weighted cross-entropy from class_weights.json.",
        "train_class_weights": class_weights,
        "leakage_audit": leakage,
        "sample_unit": "expert-annotated isolated WBC crop",
        "clinical_note": "Closed-set five-type WBC classifier for research. Patient-level internal performance does not validate formula percentages on BCCD YOLO crops or other microscopes.",
    }
    manifest_path = destination / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Source: {source}")
    print(f"Metadata: {metadata_path}")
    print(f"Decoded selected cells: {dict(decoded_counts)}")
    print(f"Rejected/broken/missing: {len(rejected)}")
    print(f"Prepared patient-level split counts: {split_counts}")
    print(f"Patient counts: {count_patients(by_split)}")
    print(f"Training class weights: {class_weights}")
    print(f"Leakage audit: {leakage}")
    print(f"Dataset: {destination}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
