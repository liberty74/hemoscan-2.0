"""Fully decode every image in the configured HemoScan AI source datasets.

The audit validates file readability only. It does not assess annotation quality,
medical correctness, class balance, or model suitability.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


SUPPORTED_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_audits"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode each image in the configured HemoScan AI datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the JSON dataset manifest.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to check. May be supplied more than once; default is all.",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory where the JSON audit is written.",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=100,
        help="Maximum failed-image paths retained in the report (default: 100).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide progress bars.",
    )
    return parser.parse_args()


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


def resolve_dataset_path(candidate_paths: list[str]) -> Path | None:
    for relative_path in candidate_paths:
        candidate = PROJECT_ROOT / relative_path
        if candidate.is_dir():
            return candidate
    return None


def find_images(dataset_path: Path) -> list[Path]:
    return sorted(
        path
        for path in dataset_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def inspect_image(image_path: Path) -> tuple[str, tuple[int, int]]:
    """Verify metadata and then force a full pixel decode."""
    with Image.open(image_path) as image:
        image.verify()

    with Image.open(image_path) as image:
        image.load()
        return image.mode, image.size


def audit_dataset(
    dataset_id: str,
    dataset_path: Path,
    max_errors: int,
    quiet: bool,
) -> dict[str, Any]:
    images = find_images(dataset_path)
    failures: list[dict[str, str]] = []
    failure_count = 0
    formats: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []

    for image_path in tqdm(images, desc=dataset_id, unit="image", disable=quiet):
        try:
            mode, (width, height) = inspect_image(image_path)
            formats[image_path.suffix.lower()] += 1
            modes[mode] += 1
            widths.append(width)
            heights.append(height)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as error:
            failure_count += 1
            if len(failures) < max_errors:
                failures.append(
                    {
                        "path": str(image_path.relative_to(PROJECT_ROOT)),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

    result: dict[str, Any] = {
        "path": str(dataset_path.relative_to(PROJECT_ROOT)),
        "images_found": len(images),
        "images_readable": len(images) - failure_count,
        "images_unreadable": failure_count,
        "extensions": dict(sorted(formats.items())),
        "color_modes": dict(sorted(modes.items())),
        "failures": failures,
        "failures_truncated": failure_count > len(failures),
    }
    if widths and heights:
        result["dimensions_px"] = {
            "min_width": min(widths),
            "max_width": max(widths),
            "min_height": min(heights),
            "max_height": max(heights),
        }
    return result


def main() -> int:
    args = parse_args()
    if args.max_errors < 1:
        raise SystemExit("--max-errors must be at least 1.")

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
    missing_datasets: list[str] = []

    for dataset_id in selected_ids:
        entry = manifest[dataset_id]
        candidate_paths = entry.get("candidate_paths", [])
        if not isinstance(candidate_paths, list):
            raise SystemExit(f"{dataset_id}: candidate_paths must be a list.")

        dataset_path = resolve_dataset_path(candidate_paths)
        if dataset_path is None:
            missing_datasets.append(dataset_id)
            report["datasets"][dataset_id] = {
                "status": "missing",
                "candidate_paths": candidate_paths,
            }
            print(f"[MISSING] {dataset_id}: no candidate folder found")
            continue

        dataset_report = audit_dataset(
            dataset_id=dataset_id,
            dataset_path=dataset_path,
            max_errors=args.max_errors,
            quiet=args.quiet,
        )
        report["datasets"][dataset_id] = dataset_report
        print(
            f"[{dataset_id}] {dataset_report['images_readable']} / "
            f"{dataset_report['images_found']} images decoded; "
            f"failures: {dataset_report['images_unreadable']}"
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / (
        "image_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
    )
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Report written to: {report_path.relative_to(PROJECT_ROOT)}")

    failures_total = sum(
        dataset.get("images_unreadable", 0)
        for dataset in report["datasets"].values()
    )
    return 1 if missing_datasets or failures_total else 0


if __name__ == "__main__":
    sys.exit(main())
