"""Prepare a leakage-aware normal-vs-ovalocyte RBC classification dataset.

Normal cells are cropped from BCCD's expert RBC boxes. Ovalocytes are cropped
only from YOLO boxes labelled ``Elliptocytes`` in the Roboflow dataset. The
original Roboflow train/valid/test folders are audited but intentionally not
reused as model splits: they contain no Elliptocytes in valid and only two in
test. This script makes new deterministic splits at *source-image* level, so
two cells from one field cannot appear in different splits.

The result is a research dataset, not a clinically validated diagnostic set.
"""

from __future__ import annotations

import argparse
import ast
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
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "rbc_normal_oval_classification"
DEFAULT_OVAL_SOURCE = PROJECT_ROOT / "Erythrocytes Classification"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class CropRecord:
    """One labelled single-cell crop, grouped by its original microscopy image."""

    label: str
    group_id: str
    source_path: Path
    xyxy: tuple[int, int, int, int]
    record_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create balanced normal/oval RBC image crops from BCCD and Roboflow YOLO labels."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--normal-source", type=Path, help="BCCD root; defaults to configs/datasets.json.")
    parser.add_argument(
        "--oval-source",
        type=Path,
        default=DEFAULT_OVAL_SOURCE,
        help="Roboflow YOLO export root (default: Erythrocytes Classification).",
    )
    parser.add_argument(
        "--oval-class-name",
        default="Elliptocytes",
        help="Exact class name in the Roboflow data.yaml (default: Elliptocytes).",
    )
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--image-size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def read_manifest(config_path: Path) -> dict[str, Any]:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset manifest {config_path}: {error}") from error


def resolve_source(manifest: dict[str, Any], dataset_id: str) -> Path:
    entry = manifest.get("datasets", {}).get(dataset_id, {})
    for relative_path in entry.get("candidate_paths", []):
        candidate = PROJECT_ROOT / relative_path
        if candidate.is_dir():
            return candidate
    raise SystemExit(f"Dataset '{dataset_id}' was not found from configs/datasets.json.")


def imread_unicode(image_path: Path) -> np.ndarray | None:
    """Read paths with Cyrillic characters safely on Windows."""
    try:
        encoded = np.fromfile(str(image_path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def imwrite_jpeg(image_path: Path, image: np.ndarray) -> bool:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        return False
    try:
        encoded.tofile(str(image_path))
    except OSError:
        return False
    return True


def validate_ratios(args: argparse.Namespace) -> None:
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio <= 0 for ratio in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise SystemExit("--train-ratio, --val-ratio, and --test-ratio must be positive and sum to 1.")


def image_index(image_dir: Path) -> dict[str, Path]:
    """Map a stem to a source image; duplicate stems would make YOLO pairing unsafe."""
    index: dict[str, Path] = {}
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.stem in index:
            raise SystemExit(f"Ambiguous image stem {path.stem!r} in {image_dir}")
        index[path.stem] = path
    return index


def normal_bccd_records(source_root: Path) -> tuple[list[CropRecord], Counter[str]]:
    """Use expert BCCD RBC annotations as the normal source, not detector predictions."""
    records: list[CropRecord] = []
    skipped: Counter[str] = Counter()
    for split in SPLITS:
        image_dir = source_root / split / "img"
        annotation_dir = source_root / split / "ann"
        if not image_dir.is_dir() or not annotation_dir.is_dir():
            skipped["missing_bccd_structure"] += 1
            continue
        for annotation_path in sorted(annotation_dir.glob("*.json")):
            image_name = annotation_path.name.removesuffix(".json")
            image_path = image_dir / image_name
            if not image_path.is_file():
                skipped["missing_bccd_image"] += 1
                continue
            try:
                annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                skipped["invalid_bccd_json"] += 1
                continue
            for object_index, object_data in enumerate(annotation.get("objects", [])):
                if object_data.get("classTitle") != "RBC":
                    continue
                exterior = object_data.get("points", {}).get("exterior", [])
                if len(exterior) != 2:
                    skipped["invalid_bccd_box"] += 1
                    continue
                try:
                    (x1, y1), (x2, y2) = exterior
                    left, right = int(min(x1, x2)), int(max(x1, x2))
                    top, bottom = int(min(y1, y2)), int(max(y1, y2))
                except (TypeError, ValueError):
                    skipped["invalid_bccd_box"] += 1
                    continue
                if right <= left or bottom <= top:
                    skipped["zero_area_bccd_box"] += 1
                    continue
                records.append(
                    CropRecord(
                        label="normal",
                        group_id=f"bccd:{split}:{image_name}",
                        source_path=image_path,
                        xyxy=(left, top, right, bottom),
                        record_id=f"normal_{split}_{Path(image_name).stem}_{object_index}",
                    )
                )
    return records, skipped


def parse_class_names(data_yaml: Path) -> list[str]:
    try:
        payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise SystemExit(f"Cannot read Roboflow data.yaml {data_yaml}: {error}") from error
    names = payload.get("names") if isinstance(payload, dict) else None
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    if isinstance(names, dict):
        try:
            return [str(names[index]) for index in sorted(names, key=lambda value: int(value))]
        except (KeyError, TypeError, ValueError) as error:
            raise SystemExit(f"Unsupported names mapping in {data_yaml}: {names!r}") from error
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("names:"):
            try:
                candidate = ast.literal_eval(line.split(":", 1)[1].strip())
            except (SyntaxError, ValueError):
                break
            if isinstance(candidate, list) and all(isinstance(name, str) for name in candidate):
                return candidate
    raise SystemExit(f"No usable class names were found in {data_yaml}")


def find_class_id(names: list[str], requested_name: str) -> int:
    normalized = requested_name.casefold().strip()
    matches = [index for index, name in enumerate(names) if name.casefold().strip() == normalized]
    if len(matches) != 1:
        raise SystemExit(
            f"Could not resolve exactly one class named {requested_name!r}. "
            f"Available classes: {list(enumerate(names))}"
        )
    return matches[0]


def yolo_to_xyxy(values: list[str], image_width: int, image_height: int) -> tuple[int, int, int, int] | None:
    if len(values) != 5:
        return None
    try:
        _, center_x, center_y, box_width, box_height = (float(value) for value in values)
    except ValueError:
        return None
    if not (0 <= center_x <= 1 and 0 <= center_y <= 1 and 0 < box_width <= 1 and 0 < box_height <= 1):
        return None
    left = max(0, int(math.floor((center_x - box_width / 2) * image_width)))
    top = max(0, int(math.floor((center_y - box_height / 2) * image_height)))
    right = min(image_width, int(math.ceil((center_x + box_width / 2) * image_width)))
    bottom = min(image_height, int(math.ceil((center_y + box_height / 2) * image_height)))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def elliptocyte_records(source_root: Path, target_class_id: int) -> tuple[list[CropRecord], Counter[str], dict[str, dict[str, int]]]:
    """Read only Elliptocytes YOLO boxes, retaining original-image group IDs."""
    records: list[CropRecord] = []
    skipped: Counter[str] = Counter()
    annotation_counts: dict[str, dict[str, int]] = {}
    for source_split in ("train", "valid", "test"):
        image_dir = source_root / source_split / "images"
        label_dir = source_root / source_split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise SystemExit(f"Missing YOLO images/labels directories for split {source_split!r} in {source_root}")
        images = image_index(image_dir)
        split_counts: Counter[str] = Counter(images=len(images), label_files=0, target_boxes=0)
        for label_path in sorted(label_dir.glob("*.txt")):
            split_counts["label_files"] += 1
            image_path = images.get(label_path.stem)
            if image_path is None:
                skipped["missing_yolo_image"] += 1
                continue
            image = imread_unicode(image_path)
            if image is None:
                skipped["unreadable_yolo_image"] += 1
                continue
            height, width = image.shape[:2]
            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                skipped["unreadable_yolo_label"] += 1
                continue
            for object_index, line in enumerate(lines):
                values = line.split()
                if not values:
                    continue
                try:
                    class_id = int(values[0])
                except ValueError:
                    skipped["invalid_yolo_class"] += 1
                    continue
                if class_id != target_class_id:
                    continue
                xyxy = yolo_to_xyxy(values, width, height)
                if xyxy is None:
                    skipped["invalid_target_yolo_box"] += 1
                    continue
                digest = hashlib.sha1(f"{source_split}:{label_path.stem}:{object_index}".encode()).hexdigest()[:10]
                records.append(
                    CropRecord(
                        label="oval",
                        group_id=f"roboflow:{source_split}:{image_path.name}",
                        source_path=image_path,
                        xyxy=xyxy,
                        record_id=f"oval_{source_split}_{digest}_{object_index}",
                    )
                )
                split_counts["target_boxes"] += 1
        annotation_counts[source_split] = dict(split_counts)
    return records, skipped, annotation_counts


def split_grouped_records(records: Iterable[CropRecord], args: argparse.Namespace) -> dict[str, list[CropRecord]]:
    """Split each class by source image; individual cells never choose a split."""
    by_label: defaultdict[str, defaultdict[str, list[CropRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_label[record.label][record.group_id].append(record)
    ratios = {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio}
    result = {split: [] for split in SPLITS}
    for label, groups in sorted(by_label.items()):
        group_items = sorted(groups.items())
        if len(group_items) < 3:
            raise SystemExit(f"Class {label!r} has fewer than three source images; cannot make train/val/test.")
        rng = random.Random(f"{args.seed}:{label}")
        rng.shuffle(group_items)
        total_records = sum(len(group_records) for _, group_records in group_items)
        targets = {split: total_records * ratios[split] for split in SPLITS}
        assigned = Counter()
        for _, group_records in group_items:
            target_split = max(SPLITS, key=lambda split: targets[split] - assigned[split])
            result[target_split].extend(group_records)
            assigned[target_split] += len(group_records)
    return result


def balance_splits(split_records: dict[str, list[CropRecord]], seed: int) -> tuple[dict[str, list[CropRecord]], dict[str, dict[str, int]]]:
    """Under-sample normal RBCs inside each split to exactly match ovalocyte count."""
    balanced: dict[str, list[CropRecord]] = {}
    pre_balance: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        by_label: defaultdict[str, list[CropRecord]] = defaultdict(list)
        for record in split_records[split]:
            by_label[record.label].append(record)
        pre_balance[split] = {label: len(items) for label, items in sorted(by_label.items())}
        if set(by_label) != {"normal", "oval"} or not by_label["normal"] or not by_label["oval"]:
            raise SystemExit(f"Split {split!r} is missing a non-empty normal or oval class: {pre_balance[split]}")
        limit = min(len(by_label["normal"]), len(by_label["oval"]))
        rng = random.Random(f"{seed}:balance:{split}")
        selected: list[CropRecord] = []
        for label in ("normal", "oval"):
            candidates = list(by_label[label])
            rng.shuffle(candidates)
            selected.extend(candidates[:limit])
        rng.shuffle(selected)
        balanced[split] = selected
    return balanced, pre_balance


def square_resize(crop: np.ndarray, image_size: int) -> np.ndarray | None:
    if crop.size == 0:
        return None
    height, width = crop.shape[:2]
    if min(height, width) < 8:
        return None
    side = max(height, width)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    padded = cv2.copyMakeBorder(crop, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    interpolation = cv2.INTER_AREA if side > image_size else cv2.INTER_CUBIC
    return cv2.resize(padded, (image_size, image_size), interpolation=interpolation)


def read_crop(record: CropRecord) -> np.ndarray | None:
    image = imread_unicode(record.source_path)
    if image is None:
        return None
    left, top, right, bottom = record.xyxy
    padding = max(2, round(max(right - left, bottom - top) * 0.08))
    return image[max(0, top - padding): min(image.shape[0], bottom + padding), max(0, left - padding): min(image.shape[1], right + padding)]


def prepare_destination(destination: Path, overwrite: bool) -> Path:
    destination = destination.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not destination.is_relative_to(processed_root):
        raise SystemExit(f"Destination must be inside {processed_root}: {destination}")
    if destination.exists():
        if not overwrite:
            raise SystemExit(f"Destination exists: {destination}\nUse --overwrite to rebuild this generated data.")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    return destination


def write_dataset(split_records: dict[str, list[CropRecord]], destination: Path, image_size: int, quiet: bool) -> dict[str, Any]:
    """Write crops and reject exact duplicate pixels across every output split."""
    report: dict[str, Any] = {"splits": {}, "write_skips": Counter(), "hash_duplicates": 0}
    seen_hashes: dict[str, str] = {}
    for split in SPLITS:
        counts: Counter[str] = Counter()
        for record in tqdm(sorted(split_records[split], key=lambda item: (item.label, str(item.source_path), item.record_id)), desc=f"Writing {split}", unit="crop", disable=quiet):
            crop = read_crop(record)
            if crop is None:
                report["write_skips"]["unreadable_source"] += 1
                continue
            normalized = square_resize(crop, image_size)
            if normalized is None:
                report["write_skips"]["invalid_crop"] += 1
                continue
            content_hash = hashlib.sha256(normalized.tobytes()).hexdigest()
            previous_label = seen_hashes.get(content_hash)
            if previous_label is not None:
                key = "cross_class_hash_duplicate" if previous_label != record.label else "same_class_hash_duplicate"
                report["write_skips"][key] += 1
                report["hash_duplicates"] += 1
                continue
            seen_hashes[content_hash] = record.label
            output_dir = destination / split / record.label
            output_dir.mkdir(parents=True, exist_ok=True)
            if not imwrite_jpeg(output_dir / f"{record.record_id}.jpg", normalized):
                report["write_skips"]["write_error"] += 1
                continue
            counts[record.label] += 1
        report["splits"][split] = dict(sorted(counts.items()))
    report["write_skips"] = dict(sorted(report["write_skips"].items()))
    return report


def verify_balanced_output(write_report: dict[str, Any]) -> None:
    for split, counts in write_report["splits"].items():
        if counts.get("normal", 0) != counts.get("oval", 0) or not counts.get("normal", 0):
            raise SystemExit(f"Output split {split!r} is not a non-empty balanced normal/oval dataset: {counts}.")


def rebalance_written_dataset(destination: Path, seed: int) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Restore exact class balance after unreadable/duplicate output crops are skipped.

    This only removes surplus *generated* crops from the larger class in the
    same split. It never moves a crop between train, validation, and test.
    """
    final_counts: dict[str, dict[str, int]] = {}
    removed: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        files_by_label = {
            label: sorted((destination / split / label).glob("*.jpg"))
            for label in ("normal", "oval")
        }
        target_count = min(len(files_by_label["normal"]), len(files_by_label["oval"]))
        if target_count == 0:
            raise SystemExit(f"No usable normal/oval pair remains in output split {split!r}.")
        split_removed: dict[str, int] = {}
        for label, paths in files_by_label.items():
            surplus = len(paths) - target_count
            if surplus <= 0:
                continue
            rng = random.Random(f"{seed}:post-write:{split}:{label}")
            rng.shuffle(paths)
            for path in paths[:surplus]:
                path.unlink()
            split_removed[label] = surplus
        final_counts[split] = {
            label: len(list((destination / split / label).glob("*.jpg")))
            for label in ("normal", "oval")
        }
        removed[split] = split_removed
    return final_counts, removed


def group_overlap(split_records: dict[str, list[CropRecord]]) -> list[str]:
    locations: defaultdict[str, set[str]] = defaultdict(set)
    for split, records in split_records.items():
        for record in records:
            locations[record.group_id].add(split)
    return sorted(group_id for group_id, splits in locations.items() if len(splits) > 1)


def main() -> int:
    args = parse_args()
    validate_ratios(args)
    manifest = read_manifest(args.config)
    normal_source = args.normal_source.resolve() if args.normal_source else resolve_source(manifest, "bccd")
    oval_source = args.oval_source.resolve()
    if not normal_source.is_dir() or not oval_source.is_dir():
        raise SystemExit("Normal BCCD or ovalocyte source directory does not exist.")
    class_names = parse_class_names(oval_source / "data.yaml")
    elliptocyte_class_id = find_class_id(class_names, args.oval_class_name)
    normal, normal_skips = normal_bccd_records(normal_source)
    oval, oval_skips, source_split_counts = elliptocyte_records(oval_source, elliptocyte_class_id)
    if not normal or not oval:
        raise SystemExit(f"No usable labelled crops found: normal={len(normal)}, oval={len(oval)}")
    split_records = split_grouped_records(normal + oval, args)
    balanced_records, pre_balance = balance_splits(split_records, args.seed)
    overlaps = group_overlap(balanced_records)
    if overlaps:
        raise SystemExit(f"Source-image split leakage detected for {len(overlaps)} groups; dataset was not written.")
    destination = prepare_destination(args.destination, args.overwrite)
    write_report = write_dataset(balanced_records, destination, args.image_size, args.quiet)
    write_report["splits"], write_report["post_write_balance_removed"] = rebalance_written_dataset(
        destination, args.seed
    )
    verify_balanced_output(write_report)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research-only normal versus ovalocyte RBC classification",
        "image_size": args.image_size,
        "seed": args.seed,
        "sources": {"normal_bccd": str(normal_source), "oval_roboflow": str(oval_source)},
        "roboflow_annotation": {"data_yaml": str(oval_source / "data.yaml"), "class_names": class_names, "elliptocyte_class_id": elliptocyte_class_id, "source_folder_counts": source_split_counts},
        "source_records": {"normal_bccd": len(normal), "oval_elliptocytes": len(oval)},
        "source_skips": {"normal_bccd": dict(sorted(normal_skips.items())), "oval_roboflow": dict(sorted(oval_skips.items()))},
        "pre_balance_split_counts": pre_balance,
        "split_counts": write_report["splits"],
        "write_skips": write_report["write_skips"],
        "hash_duplicates_skipped": write_report["hash_duplicates"],
        "post_write_balance_removed": write_report["post_write_balance_removed"],
        "source_group_overlap_across_new_splits": len(overlaps),
        "split_policy": "New deterministic 70/15/15 group split. Every crop from a source microscopy image remains in one split; supplied Roboflow folders are not retained because Elliptocytes are absent from valid and rare in test.",
        "balancing_policy": "Under-sample BCCD normal crops independently within each already group-disjoint split to match Elliptocyte crop count exactly.",
        "domain_confounding_risk": "All normal crops come from BCCD and all oval crops from a separate Roboflow export. A high internal score can therefore reflect staining, background, resolution, or mask-rendering differences between sources rather than morphology alone.",
        "clinical_note": "Research dataset only. BCCD 'RBC' is an object class, not proof every cell is morphologically normal. Independent patient-level external validation is required before diagnostic use.",
    }
    report_path = destination / "dataset_manifest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Elliptocytes class ID: {elliptocyte_class_id}")
    print(f"Dataset created: {destination}")
    print(f"Balanced split counts: {write_report['splits']}")
    print(f"Manifest: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
