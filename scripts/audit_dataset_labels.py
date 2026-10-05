"""Audit dataset labels, split structure, and exact duplicate image files.

The script reports data integrity and class balance. It does not establish
clinical validity or prove that a split is free of patient-level leakage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
BCCD_SPLITS = ("train", "val", "test")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_audits"


@dataclass(frozen=True)
class ImageRecord:
    """An image plus the partition and class assigned by its source dataset."""

    path: Path
    dataset_id: str
    partition: str
    label: str | None


class IssueCollector:
    """Count all structural problems while retaining a bounded set of examples."""

    def __init__(self, max_examples: int) -> None:
        self.max_examples = max_examples
        self.count = 0
        self.examples: list[dict[str, str]] = []

    def add(self, code: str, path: Path | str, message: str) -> None:
        self.count += 1
        if len(self.examples) < self.max_examples:
            self.examples.append(
                {"code": code, "path": relative_path(path), "message": message}
            )

    def report(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "examples": self.examples,
            "examples_truncated": self.count > len(self.examples),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit HemoScan AI labels, class balance, and dataset splits."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to audit; may be specified more than once. Default: all.",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=DEFAULT_REPORT_DIR,
        help="Directory where the JSON report is stored.",
    )
    parser.add_argument(
        "--hash-images",
        action="store_true",
        help=(
            "Calculate SHA-256 hashes to find byte-identical images. This may take "
            "several minutes for large datasets."
        ),
    )
    parser.add_argument(
        "--max-issues", type=int, default=100,
        help="Maximum issue examples saved in the report (default: 100).",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide progress bars.")
    return parser.parse_args()


def relative_path(path: Path | str) -> str:
    path_object = Path(path)
    try:
        return str(path_object.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path_object)


def load_manifest(config_path: Path) -> dict[str, Any]:
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as error:
        raise SystemExit(f"Manifest not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"Invalid JSON in manifest {config_path}: {error}") from error

    datasets = payload.get("datasets")
    if not isinstance(datasets, dict):
        raise SystemExit("Manifest must contain a top-level 'datasets' object.")
    return datasets


def resolve_dataset_path(candidate_paths: Any) -> Path | None:
    if not isinstance(candidate_paths, list):
        return None
    for candidate_path in candidate_paths:
        if not isinstance(candidate_path, str):
            continue
        candidate = PROJECT_ROOT / candidate_path
        if candidate.is_dir():
            return candidate
    return None


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def count_balance(class_counts: Counter[str]) -> dict[str, Any]:
    total = sum(class_counts.values())
    result: dict[str, Any] = {
        "total_images": total,
        "class_counts": dict(sorted(class_counts.items())),
        "class_percentages": {
            label: round((count / total) * 100, 2) if total else 0.0
            for label, count in sorted(class_counts.items())
        },
    }
    nonzero_counts = [count for count in class_counts.values() if count > 0]
    if nonzero_counts:
        result["majority_to_minority_ratio"] = round(
            max(nonzero_counts) / min(nonzero_counts), 3
        )
    return result


def image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def valid_coordinate(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def audit_bccd(
    dataset_id: str, dataset_path: Path, max_issues: int
) -> tuple[dict[str, Any], list[ImageRecord]]:
    """Check BCCD image/JSON pairs and rectangle annotations for all three splits."""
    issues = IssueCollector(max_issues)
    records: list[ImageRecord] = []
    total_class_counts: Counter[str] = Counter()
    class_id_titles: defaultdict[str, set[str]] = defaultdict(set)
    split_reports: dict[str, Any] = {}

    for split in BCCD_SPLITS:
        split_path = dataset_path / split
        images_dir = split_path / "img"
        annotations_dir = split_path / "ann"
        if not images_dir.is_dir() or not annotations_dir.is_dir():
            issues.add(
                "missing_bccd_split_directory",
                split_path,
                "Expected both 'img' and 'ann' directories.",
            )
            split_reports[split] = {"status": "missing_directories"}
            continue

        images = image_files(images_dir)
        annotation_paths = sorted(annotations_dir.glob("*.json"))
        annotation_by_name = {path.name: path for path in annotation_paths}
        expected_annotation_names = {f"{image.name}.json" for image in images}
        missing_annotations = sorted(expected_annotation_names - set(annotation_by_name))
        orphan_annotations = sorted(set(annotation_by_name) - expected_annotation_names)
        for name in missing_annotations:
            issues.add(
                "missing_annotation", images_dir / name.removesuffix(".json"),
                "Image has no matching '<image-name>.json' annotation.",
            )
        for name in orphan_annotations:
            issues.add(
                "orphan_annotation", annotation_by_name[name],
                "Annotation has no matching image in this split.",
            )

        split_class_counts: Counter[str] = Counter()
        objects_total = 0
        images_without_objects = 0
        invalid_boxes = 0
        for image_path in images:
            records.append(ImageRecord(image_path, dataset_id, split, None))
            annotation_path = annotation_by_name.get(f"{image_path.name}.json")
            if annotation_path is None:
                continue

            try:
                with annotation_path.open("r", encoding="utf-8") as stream:
                    annotation = json.load(stream)
            except (OSError, json.JSONDecodeError) as error:
                issues.add("invalid_annotation_json", annotation_path, str(error))
                continue
            if not isinstance(annotation, dict):
                issues.add(
                    "invalid_annotation_schema", annotation_path,
                    "Top-level annotation value must be an object.",
                )
                continue

            try:
                actual_width, actual_height = image_size(image_path)
            except (OSError, UnidentifiedImageError) as error:
                issues.add("unreadable_image", image_path, str(error))
                continue

            declared_size = annotation.get("size")
            if not isinstance(declared_size, dict):
                issues.add("missing_annotation_size", annotation_path, "Missing 'size' object.")
            elif (
                declared_size.get("width") != actual_width
                or declared_size.get("height") != actual_height
            ):
                issues.add(
                    "annotation_image_size_mismatch",
                    annotation_path,
                    f"JSON size {declared_size} differs from image {actual_width}x{actual_height}.",
                )

            objects = annotation.get("objects")
            if not isinstance(objects, list):
                issues.add("invalid_objects_field", annotation_path, "'objects' must be a list.")
                continue
            if not objects:
                images_without_objects += 1
            for object_index, object_data in enumerate(objects):
                objects_total += 1
                if not isinstance(object_data, dict):
                    invalid_boxes += 1
                    issues.add(
                        "invalid_object", annotation_path,
                        f"Object #{object_index} is not an object.",
                    )
                    continue
                class_title = object_data.get("classTitle")
                class_id = object_data.get("classId")
                if not isinstance(class_title, str) or not class_title.strip():
                    invalid_boxes += 1
                    issues.add(
                        "missing_class_title", annotation_path,
                        f"Object #{object_index} has no usable classTitle.",
                    )
                else:
                    class_title = class_title.strip()
                    split_class_counts[class_title] += 1
                    total_class_counts[class_title] += 1
                    if class_id is not None:
                        class_id_titles[str(class_id)].add(class_title)

                if object_data.get("geometryType") != "rectangle":
                    invalid_boxes += 1
                    issues.add(
                        "unexpected_geometry_type", annotation_path,
                        f"Object #{object_index} is not a rectangle.",
                    )
                    continue
                points = object_data.get("points")
                exterior = points.get("exterior") if isinstance(points, dict) else None
                if (
                    not isinstance(exterior, list)
                    or len(exterior) != 2
                    or any(
                        not isinstance(point, list)
                        or len(point) != 2
                        or not all(valid_coordinate(coordinate) for coordinate in point)
                        for point in exterior
                    )
                ):
                    invalid_boxes += 1
                    issues.add(
                        "invalid_rectangle_points", annotation_path,
                        f"Object #{object_index} must have two numeric corner points.",
                    )
                    continue

                (x1, y1), (x2, y2) = exterior
                left, right = min(x1, x2), max(x1, x2)
                top, bottom = min(y1, y2), max(y1, y2)
                if left == right or top == bottom:
                    invalid_boxes += 1
                    issues.add(
                        "zero_area_box", annotation_path,
                        f"Object #{object_index} has zero area.",
                    )
                elif left < 0 or top < 0 or right > actual_width or bottom > actual_height:
                    invalid_boxes += 1
                    issues.add(
                        "box_outside_image", annotation_path,
                        f"Object #{object_index} is outside {actual_width}x{actual_height}.",
                    )

        split_reports[split] = {
            "images": len(images),
            "annotations": len(annotation_paths),
            "missing_annotations": len(missing_annotations),
            "orphan_annotations": len(orphan_annotations),
            "images_without_objects": images_without_objects,
            "objects": objects_total,
            "invalid_or_out_of_bounds_boxes": invalid_boxes,
            "class_counts": dict(sorted(split_class_counts.items())),
        }

    inconsistent_class_ids = {
        class_id: sorted(titles)
        for class_id, titles in class_id_titles.items()
        if len(titles) > 1
    }
    for class_id, titles in inconsistent_class_ids.items():
        issues.add(
            "inconsistent_class_id", dataset_path,
            f"classId {class_id} maps to multiple titles: {', '.join(titles)}.",
        )

    report = {
        "dataset_type": "bccd_detection",
        "path": relative_path(dataset_path),
        "splits": split_reports,
        "total_objects": sum(total_class_counts.values()),
        "class_counts": dict(sorted(total_class_counts.items())),
        "class_id_to_title": {
            class_id: sorted(titles) for class_id, titles in sorted(class_id_titles.items())
        },
        "inconsistent_class_ids": inconsistent_class_ids,
        "issues": issues.report(),
    }
    return report, records


def audit_c_nmc(
    dataset_id: str, dataset_path: Path, max_issues: int
) -> tuple[dict[str, Any], list[ImageRecord]]:
    """Count ALL/HEM images within each supplied C-NMC fold."""
    issues = IssueCollector(max_issues)
    records: list[ImageRecord] = []
    fold_reports: dict[str, Any] = {}
    total_class_counts: Counter[str] = Counter()
    fold_dirs = sorted(path for path in dataset_path.iterdir() if path.is_dir())
    if not fold_dirs:
        issues.add("missing_folds", dataset_path, "No fold directories were found.")

    for fold_dir in fold_dirs:
        content_dir = fold_dir / fold_dir.name
        if not content_dir.is_dir():
            content_dir = fold_dir
        class_dirs = sorted(path for path in content_dir.iterdir() if path.is_dir())
        if not class_dirs:
            issues.add("missing_classes", content_dir, "No class directories were found.")
            continue

        fold_counts: Counter[str] = Counter()
        for class_dir in class_dirs:
            files = image_files(class_dir)
            if not files:
                issues.add("empty_class_directory", class_dir, "Class contains no supported images.")
            fold_counts[class_dir.name] += len(files)
            total_class_counts[class_dir.name] += len(files)
            records.extend(
                ImageRecord(path, dataset_id, fold_dir.name, class_dir.name) for path in files
            )
        fold_reports[fold_dir.name] = count_balance(fold_counts)

    return (
        {
            "dataset_type": "c_nmc_cell_classification",
            "path": relative_path(dataset_path),
            "folds": fold_reports,
            "overall_balance": count_balance(total_class_counts),
            "issues": issues.report(),
        },
        records,
    )


def audit_sickle_cell(
    dataset_id: str, dataset_path: Path, max_issues: int
) -> tuple[dict[str, Any], list[ImageRecord]]:
    """Count image-level Positive/Negative classes, retaining subgroup counts."""
    issues = IssueCollector(max_issues)
    records: list[ImageRecord] = []
    class_counts: Counter[str] = Counter()
    subgroup_counts: dict[str, dict[str, int]] = {}
    class_dirs = sorted(path for path in dataset_path.iterdir() if path.is_dir())
    if not class_dirs:
        issues.add("missing_classes", dataset_path, "No class directories were found.")

    for class_dir in class_dirs:
        files = image_files(class_dir)
        if not files:
            issues.add("empty_class_directory", class_dir, "Class contains no supported images.")
        class_counts[class_dir.name] += len(files)
        subgroup_counter: Counter[str] = Counter()
        for file_path in files:
            parent = file_path.parent.relative_to(class_dir).as_posix()
            subgroup = parent if parent != "." else "(root)"
            subgroup_counter[subgroup] += 1
            records.append(ImageRecord(file_path, dataset_id, "unsplit", class_dir.name))
        subgroup_counts[class_dir.name] = dict(sorted(subgroup_counter.items()))

    return (
        {
            "dataset_type": "sickle_cell_classification",
            "path": relative_path(dataset_path),
            "overall_balance": count_balance(class_counts),
            "subgroup_counts": subgroup_counts,
            "issues": issues.report(),
        },
        records,
    )


def hash_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_exact_duplicates(
    records: Iterable[ImageRecord], quiet: bool
) -> dict[str, Any]:
    """Find byte-identical files; visual near-duplicates need a later, separate check."""
    groups: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    hash_errors: list[dict[str, str]] = []
    records_list = list(records)
    for record in tqdm(records_list, desc="SHA-256", unit="image", disable=quiet):
        try:
            groups[hash_file(record.path)].append(record)
        except OSError as error:
            hash_errors.append({"path": relative_path(record.path), "error": str(error)})

    duplicate_groups = [group for group in groups.values() if len(group) > 1]
    cross_dataset_groups = [
        group
        for group in duplicate_groups
        if len({record.dataset_id for record in group}) > 1
    ]
    within_dataset_cross_partition_groups = [
        group
        for group in duplicate_groups
        if any(
            len({record.partition for record in group if record.dataset_id == dataset_id}) > 1
            for dataset_id in {record.dataset_id for record in group}
        )
    ]
    within_single_partition_groups = [
        group
        for group in duplicate_groups
        if len({record.dataset_id for record in group}) == 1
        and len({record.partition for record in group}) == 1
    ]
    context_counts: Counter[str] = Counter()
    for group in duplicate_groups:
        context = " | ".join(
            sorted(
                {
                    f"{record.dataset_id}:{record.partition}:{record.label or '-'}"
                    for record in group
                }
            )
        )
        context_counts[context] += 1

    # Same-dataset cross-partition groups are the most actionable potential
    # leakage cases, so make them visible first in a bounded examples list.
    prioritized_groups = (
        within_dataset_cross_partition_groups
        + [
            group
            for group in duplicate_groups
            if group not in within_dataset_cross_partition_groups
        ]
    )
    examples = []
    for group in prioritized_groups[:100]:
        examples.append(
            [
                {
                    "path": relative_path(record.path),
                    "dataset": record.dataset_id,
                    "partition": record.partition,
                    "label": record.label,
                }
                for record in group
            ]
        )
    return {
        "method": "SHA-256 of file bytes",
        "images_hashed": len(records_list) - len(hash_errors),
        "hash_errors": hash_errors,
        "exact_duplicate_groups": len(duplicate_groups),
        "files_in_duplicate_groups": sum(len(group) for group in duplicate_groups),
        "cross_dataset_duplicate_groups": len(cross_dataset_groups),
        "within_dataset_cross_partition_groups": len(
            within_dataset_cross_partition_groups
        ),
        "within_single_partition_duplicate_groups": len(
            within_single_partition_groups
        ),
        "group_context_counts": dict(sorted(context_counts.items())),
        "examples": examples,
        "examples_truncated": len(duplicate_groups) > len(examples),
        "note": (
            "This detects only byte-identical files. It does not detect resized, "
            "re-encoded, or visually similar images."
        ),
    }


def audit_dataset(
    dataset_id: str, dataset_path: Path, max_issues: int
) -> tuple[dict[str, Any], list[ImageRecord]]:
    if dataset_id in {"bccd", "rbc_morphology"}:
        return audit_bccd(dataset_id, dataset_path, max_issues)
    if dataset_id == "c_nmc_leukemia":
        return audit_c_nmc(dataset_id, dataset_path, max_issues)
    if dataset_id == "sickle_cell":
        return audit_sickle_cell(dataset_id, dataset_path, max_issues)
    raise SystemExit(
        f"No audit adapter is defined for dataset '{dataset_id}'. "
        "Add an adapter before including it in the manifest."
    )


def main() -> int:
    args = parse_args()
    if args.max_issues < 1:
        raise SystemExit("--max-issues must be at least 1.")
    manifest = load_manifest(args.config)
    selected_ids = args.datasets or list(manifest)
    unknown_ids = sorted(set(selected_ids) - set(manifest))
    if unknown_ids:
        raise SystemExit(f"Unknown dataset ID(s): {', '.join(unknown_ids)}")

    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "datasets": {},
    }
    all_records: list[ImageRecord] = []
    missing_datasets: list[str] = []
    issues_total = 0

    for dataset_id in selected_ids:
        dataset_path = resolve_dataset_path(manifest[dataset_id].get("candidate_paths"))
        if dataset_path is None:
            missing_datasets.append(dataset_id)
            report["datasets"][dataset_id] = {"status": "missing"}
            print(f"[MISSING] {dataset_id}: no candidate folder found")
            continue
        dataset_report, records = audit_dataset(dataset_id, dataset_path, args.max_issues)
        report["datasets"][dataset_id] = dataset_report
        all_records.extend(records)
        issue_count = dataset_report["issues"]["count"]
        issues_total += issue_count
        print(
            f"[{dataset_id}] {len(records)} images; "
            f"structural issues: {issue_count}"
        )

    if args.hash_images:
        report["exact_duplicate_audit"] = audit_exact_duplicates(all_records, args.quiet)
        duplicate_groups = report["exact_duplicate_audit"]["exact_duplicate_groups"]
        print(f"[duplicates] exact duplicate groups: {duplicate_groups}")

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / (
        "label_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Report written to: {relative_path(report_path)}")

    return 1 if missing_datasets or issues_total else 0


if __name__ == "__main__":
    sys.exit(main())
