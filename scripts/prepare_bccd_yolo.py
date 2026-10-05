"""Convert BCCD JSON annotations into a self-contained Ultralytics YOLO dataset.

The source BCCD files are read-only inputs. Converted images, labels, data.yaml,
and a conversion report are written under data/processed/bccd_yolo by default.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "bccd_yolo"
BCCD_SPLITS = ("train", "val", "test")
CLASS_TO_ID = {"RBC": 0, "WBC": 1, "Platelets": 2}
CLASS_NAMES = {class_id: name for name, class_id in CLASS_TO_ID.items()}
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert BCCD JSON labels to a clean YOLO detection dataset."
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="BCCD source directory. Default: resolve the 'bccd' manifest entry.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and rebuild an existing destination dataset.",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide progress bars.")
    return parser.parse_args()


def load_bccd_source(config_path: Path) -> Path:
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset manifest {config_path}: {error}") from error

    entry = manifest.get("datasets", {}).get("bccd", {})
    for candidate_path in entry.get("candidate_paths", []):
        candidate = PROJECT_ROOT / candidate_path
        if candidate.is_dir():
            return candidate
    raise SystemExit("BCCD source folder was not found in configs/datasets.json.")


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        image.load()
        return image.size


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def to_yolo_line(
    object_data: Any, image_width: int, image_height: int
) -> tuple[str | None, str | None]:
    """Return a normalized YOLO line or a machine-readable skip reason."""
    if not isinstance(object_data, dict):
        return None, "invalid_object"
    if object_data.get("geometryType") != "rectangle":
        return None, "unsupported_geometry"
    class_title = object_data.get("classTitle")
    if class_title not in CLASS_TO_ID:
        return None, "unknown_class"

    points = object_data.get("points")
    exterior = points.get("exterior") if isinstance(points, dict) else None
    if (
        not isinstance(exterior, list)
        or len(exterior) != 2
        or any(
            not isinstance(point, list)
            or len(point) != 2
            or not all(is_number(value) for value in point)
            for point in exterior
        )
    ):
        return None, "invalid_points"

    (x1, y1), (x2, y2) = exterior
    left = max(0.0, min(float(x1), float(x2)))
    right = min(float(image_width), max(float(x1), float(x2)))
    top = max(0.0, min(float(y1), float(y2)))
    bottom = min(float(image_height), max(float(y1), float(y2)))
    if right <= left or bottom <= top:
        return None, "zero_area_or_outside_box"

    center_x = ((left + right) / 2) / image_width
    center_y = ((top + bottom) / 2) / image_height
    width = (right - left) / image_width
    height = (bottom - top) / image_height
    if not all(0 < value <= 1 for value in (center_x, center_y, width, height)):
        return None, "invalid_normalized_box"
    return (
        f"{CLASS_TO_ID[class_title]} {center_x:.6f} {center_y:.6f} "
        f"{width:.6f} {height:.6f}",
        None,
    )


def prepare_destination(destination: Path, overwrite: bool) -> None:
    destination = destination.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not destination.is_relative_to(processed_root):
        raise SystemExit(
            f"For safety, --destination must be inside {processed_root}. "
            f"Received: {destination}"
        )
    if destination.exists():
        if not overwrite:
            raise SystemExit(
                f"Destination already exists: {destination}\n"
                "Review it, or rerun with --overwrite to rebuild this generated dataset."
            )
        shutil.rmtree(destination)
    for split in BCCD_SPLITS:
        (destination / "images" / split).mkdir(parents=True, exist_ok=False)
        (destination / "labels" / split).mkdir(parents=True, exist_ok=False)


def write_data_yaml(destination: Path) -> Path:
    """Write a portable-to-Ultralytics descriptor with an absolute dataset root."""
    data_yaml = destination / "data.yaml"
    data_root = destination.resolve().as_posix()
    contents = f"""# Generated by scripts/prepare_bccd_yolo.py. Do not edit source labels here.
# Dataset: BCCD blood-cell detection (research use only)
path: {data_root}
train: images/train
val: images/val
test: images/test

names:
  0: RBC
  1: WBC
  2: Platelets
"""
    data_yaml.write_text(contents, encoding="utf-8")
    return data_yaml


def convert_split(
    source_root: Path,
    destination: Path,
    split: str,
    quiet: bool,
    report: dict[str, Any],
) -> None:
    images_dir = source_root / split / "img"
    annotations_dir = source_root / split / "ann"
    if not images_dir.is_dir() or not annotations_dir.is_dir():
        raise SystemExit(f"BCCD split '{split}' needs both img and ann directories.")

    images = image_files(images_dir)
    split_report = {
        "images": len(images),
        "labels_written": 0,
        "boxes_written": 0,
        "boxes_skipped": Counter(),
        "source_annotations_missing": [],
        "image_size_mismatches": [],
    }
    for image_path in tqdm(images, desc=f"Converting {split}", unit="image", disable=quiet):
        annotation_path = annotations_dir / f"{image_path.name}.json"
        if not annotation_path.is_file():
            split_report["source_annotations_missing"].append(image_path.name)
            continue
        try:
            with annotation_path.open("r", encoding="utf-8") as stream:
                annotation = json.load(stream)
            image_width, image_height = image_size(image_path)
        except (OSError, json.JSONDecodeError, UnidentifiedImageError) as error:
            raise SystemExit(f"Cannot read {image_path} or {annotation_path}: {error}") from error

        declared_size = annotation.get("size", {}) if isinstance(annotation, dict) else {}
        if (
            declared_size.get("width") != image_width
            or declared_size.get("height") != image_height
        ):
            split_report["image_size_mismatches"].append(image_path.name)
            continue
        objects = annotation.get("objects") if isinstance(annotation, dict) else None
        if not isinstance(objects, list):
            raise SystemExit(f"Invalid 'objects' list in {annotation_path}")

        yolo_lines: list[str] = []
        for object_data in objects:
            line, skip_reason = to_yolo_line(object_data, image_width, image_height)
            if line is None:
                split_report["boxes_skipped"][skip_reason or "unknown"] += 1
            else:
                yolo_lines.append(line)

        output_image = destination / "images" / split / image_path.name
        output_label = destination / "labels" / split / f"{image_path.stem}.txt"
        shutil.copy2(image_path, output_image)
        output_label.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        split_report["labels_written"] += 1
        split_report["boxes_written"] += len(yolo_lines)

    report["splits"][split] = {
        **split_report,
        "boxes_skipped": dict(sorted(split_report["boxes_skipped"].items())),
    }


def main() -> int:
    args = parse_args()
    source_root = (args.source.resolve() if args.source else load_bccd_source(args.config))
    if not source_root.is_dir():
        raise SystemExit(f"Source directory does not exist: {source_root}")
    destination = args.destination.resolve()
    prepare_destination(destination, args.overwrite)

    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source_root),
        "destination": str(destination),
        "class_map": {str(class_id): name for class_id, name in CLASS_NAMES.items()},
        "splits": {},
    }
    for split in BCCD_SPLITS:
        convert_split(source_root, destination, split, args.quiet, report)

    data_yaml = write_data_yaml(destination)
    report["data_yaml"] = str(data_yaml)
    report["totals"] = {
        "images": sum(split["images"] for split in report["splits"].values()),
        "labels_written": sum(
            split["labels_written"] for split in report["splits"].values()
        ),
        "boxes_written": sum(
            split["boxes_written"] for split in report["splits"].values()
        ),
        "boxes_skipped": dict(
            sum(
                (Counter(split["boxes_skipped"]) for split in report["splits"].values()),
                Counter(),
            )
        ),
    }
    report_path = destination / "conversion_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"YOLO dataset created: {destination}")
    print(f"data.yaml: {data_yaml}")
    print(
        f"Images: {report['totals']['images']}; "
        f"boxes written: {report['totals']['boxes_written']}; "
        f"boxes skipped: {sum(report['totals']['boxes_skipped'].values())}"
    )
    print(f"Conversion report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
