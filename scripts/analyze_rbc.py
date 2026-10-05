"""Research-only RBC morphology and colour analysis using OpenCV.

This module measures image morphology. It does not diagnose disease and must
not be used for treatment or triage without clinical validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_REFERENCE = PROJECT_ROOT / "models" / "reference_profiles" / "rbc_normal.json"
DEFAULT_MODEL = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "bccd_yolov8n_baseline"
    / "weights"
    / "best.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "rbc_analysis"
RBC_CLASS_NAME = "RBC"
RBC_CLASS_ID = 0


@dataclass(frozen=True)
class RBCAnalysisConfig:
    """Image-space controls; calibrate separately for each microscope protocol."""

    crop_padding_px: int = 4
    min_contour_area_px: float = 80.0
    min_area_ratio: float = 0.08
    max_area_ratio: float = 0.92
    max_border_sides: int = 2
    morphology_kernel_px: int = 3
    center_distance_fraction: float = 0.45
    rim_distance_min_fraction: float = 0.12
    rim_distance_max_fraction: float = 0.38
    pale_luminance_delta: float = 8.0
    oval_aspect_ratio_threshold: float = 1.25
    round_circularity_threshold: float = 0.86
    robust_z_threshold: float = 2.5
    min_cells_for_smear_summary: int = 30
    suspicious_fraction_threshold: float = 0.20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research-only morphology and colour analysis for RBC image regions."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reference = subparsers.add_parser(
        "build-reference",
        help="Calibrate pixel-space reference ranges from BCCD RBC annotations.",
    )
    reference.add_argument("--source", type=Path, help="Normal BCCD-style source folder.")
    reference.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    reference.add_argument("--output", type=Path, default=DEFAULT_REFERENCE)
    reference.add_argument(
        "--max-cells", type=int, default=None, help="Optional cap for a faster calibration run."
    )
    reference.add_argument("--quiet", action="store_true")

    analyze = subparsers.add_parser(
        "analyze",
        help="Use YOLO to select RBC regions, then measure each selected cell with OpenCV.",
    )
    analyze.add_argument("--image", required=True, type=Path, help="Whole smear image to analyze.")
    analyze.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    analyze.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="YOLO detector weights; expected class 0 is RBC.",
    )
    analyze.add_argument("--confidence", type=float, default=0.25)
    analyze.add_argument("--device", default="auto", help="auto, cpu, or GPU ID such as 0.")
    analyze.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    analyze.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def resolve_normal_source(config_path: Path) -> Path:
    try:
        manifest = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset manifest {config_path}: {error}") from error
    entry = manifest.get("datasets", {}).get("rbc_morphology", {})
    for candidate_path in entry.get("candidate_paths", []):
        candidate = PROJECT_ROOT / candidate_path
        if candidate.is_dir():
            return candidate
    raise SystemExit("The rbc_morphology folder was not found in configs/datasets.json.")


def border_pixels(channel: np.ndarray, width: int = 3) -> np.ndarray:
    width = max(1, min(width, min(channel.shape) // 4))
    return np.concatenate(
        (
            channel[:width, :].ravel(),
            channel[-width:, :].ravel(),
            channel[:, :width].ravel(),
            channel[:, -width:].ravel(),
        )
    )


def imread_unicode(image_path: Path) -> np.ndarray | None:
    """Read Windows paths containing non-ASCII characters with OpenCV safely."""
    try:
        encoded = np.fromfile(str(image_path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def imwrite_unicode(image_path: Path, image: np.ndarray) -> bool:
    """Write an image safely even when the target path contains Cyrillic text."""
    extension = image_path.suffix or ".jpg"
    success, encoded = cv2.imencode(extension, image)
    if not success:
        return False
    try:
        encoded.tofile(str(image_path))
    except OSError:
        return False
    return True


def segment_rbc(crop_bgr: np.ndarray, config: RBCAnalysisConfig) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return a filled dominant RBC contour and mask within one detector crop.

    The detector crop is vital: colour thresholding alone cannot disentangle
    touching cells in a dense smear reliably.
    """
    if crop_bgr.size == 0 or min(crop_bgr.shape[:2]) < 8:
        return None, None

    blurred = cv2.GaussianBlur(crop_bgr, (3, 3), 0)
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0]
    a_channel = lab[:, :, 1]
    background_l = float(np.percentile(border_pixels(luminance), 75))
    background_a = float(np.median(border_pixels(a_channel)))

    # Otsu thresholds adapt to staining intensity; the background-relative gates
    # prevent broad illumination gradients from becoming a cell mask.
    _, dark_mask = cv2.threshold(
        luminance, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    chroma_distance = cv2.absdiff(a_channel, np.full_like(a_channel, int(background_a)))
    _, chroma_mask = cv2.threshold(
        chroma_distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    relative_dark = (luminance < background_l - 3).astype(np.uint8) * 255
    mask = cv2.bitwise_and(dark_mask, cv2.bitwise_or(chroma_mask, relative_dark))

    kernel_size = max(1, config.morphology_kernel_px)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    crop_center = np.array([crop_bgr.shape[1] / 2, crop_bgr.shape[0] / 2])

    def score(contour: np.ndarray) -> float:
        area = cv2.contourArea(contour)
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            return 0.0
        centroid = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])
        diagonal = math.hypot(*crop_center)
        distance_penalty = np.linalg.norm(centroid - crop_center) / max(diagonal, 1.0)
        return area * (1.25 - min(distance_penalty, 1.0))

    contour = max(contours, key=score)
    if cv2.contourArea(contour) < config.min_contour_area_px:
        return None, None
    filled_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(filled_mask, [contour], -1, 255, thickness=cv2.FILLED)
    return contour, filled_mask


def count_border_sides(contour: np.ndarray, shape: tuple[int, int]) -> int:
    x, y, width, height = cv2.boundingRect(contour)
    image_height, image_width = shape
    return sum((x <= 1, y <= 1, x + width >= image_width - 1, y + height >= image_height - 1))


def normalized_histogram(values: np.ndarray, bins: int = 16) -> list[float]:
    histogram, _ = np.histogram(values, bins=bins, range=(0, 256))
    total = histogram.sum()
    return (histogram / total if total else histogram).round(6).tolist()


def analyze_crop(
    crop_bgr: np.ndarray,
    config: RBCAnalysisConfig,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    contour, cell_mask = segment_rbc(crop_bgr, config)
    if contour is None or cell_mask is None:
        return None, None

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0
    equivalent_diameter = 2 * math.sqrt(area / math.pi)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area else 0.0
    x, y, width, height = cv2.boundingRect(contour)
    if len(contour) >= 5:
        _, (axis_a, axis_b), _ = cv2.fitEllipse(contour)
        major_axis, minor_axis = max(axis_a, axis_b), min(axis_a, axis_b)
    else:
        major_axis, minor_axis = max(width, height), min(width, height)
    aspect_ratio = major_axis / max(minor_axis, 1e-6)

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0]
    distance = cv2.distanceTransform(cell_mask, cv2.DIST_L2, 5)
    max_distance = float(distance.max())
    if max_distance == 0:
        return None, None
    normalized_distance = distance / max_distance
    center_zone = (normalized_distance >= config.center_distance_fraction) & (cell_mask > 0)
    rim_zone = (
        (normalized_distance >= config.rim_distance_min_fraction)
        & (normalized_distance <= config.rim_distance_max_fraction)
        & (cell_mask > 0)
    )
    if not center_zone.any() or not rim_zone.any():
        return None, None

    center_l = float(np.median(luminance[center_zone]))
    rim_l = float(np.median(luminance[rim_zone]))
    pallor_contrast_l = center_l - rim_l
    pallor_fraction = float(
        np.mean(luminance[center_zone] >= rim_l + config.pale_luminance_delta)
    )
    cell_pixels = cell_mask > 0
    crop_area = crop_bgr.shape[0] * crop_bgr.shape[1]
    area_ratio = area / crop_area
    border_sides = count_border_sides(contour, cell_mask.shape)
    quality_pass = (
        config.min_area_ratio <= area_ratio <= config.max_area_ratio
        and border_sides <= config.max_border_sides
    )

    return (
        {
            "area_px": round(area, 4),
            "perimeter_px": round(perimeter, 4),
            "equivalent_diameter_px": round(equivalent_diameter, 4),
            "circularity": round(circularity, 6),
            "aspect_ratio": round(aspect_ratio, 6),
            "solidity": round(solidity, 6),
            "area_ratio_in_crop": round(area_ratio, 6),
            "contour_border_sides": border_sides,
            "quality_pass": quality_pass,
            "lab_l_mean": round(float(np.mean(luminance[cell_pixels])), 4),
            "lab_a_mean": round(float(np.mean(lab[:, :, 1][cell_pixels])), 4),
            "lab_b_mean": round(float(np.mean(lab[:, :, 2][cell_pixels])), 4),
            "lab_l_histogram_16": normalized_histogram(luminance[cell_pixels]),
            "center_luminance": round(center_l, 4),
            "rim_luminance": round(rim_l, 4),
            "pallor_contrast_l": round(pallor_contrast_l, 4),
            "pallor_fraction": round(pallor_fraction, 6),
        },
        contour,
    )


def robust_statistics(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    scale = max(1.4826 * mad, 1e-6)
    return {"median": round(median, 6), "mad": round(mad, 6), "robust_scale": round(scale, 6)}


def robust_z(value: float, stats: dict[str, float]) -> float:
    return (value - stats["median"]) / stats["robust_scale"]


def load_reference(reference_path: Path) -> dict[str, Any]:
    try:
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SystemExit(
            f"Reference profile is missing: {reference_path}\n"
            "Run 'python scripts\\analyze_rbc.py build-reference' first."
        ) from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"Invalid reference JSON {reference_path}: {error}") from error
    if "feature_statistics" not in reference:
        raise SystemExit(f"Reference profile is incomplete: {reference_path}")
    return reference


def assign_flags(
    features: dict[str, Any], reference: dict[str, Any], config: RBCAnalysisConfig
) -> dict[str, Any]:
    statistics = reference["feature_statistics"]
    flags: list[str] = []
    z_scores = {
        feature: round(robust_z(float(features[feature]), statistics[feature]), 4)
        for feature in (
            "equivalent_diameter_px",
            "pallor_contrast_l",
            "pallor_fraction",
            "aspect_ratio",
            "circularity",
        )
    }
    if not features["quality_pass"]:
        flags.append("low_segmentation_quality")
        return {"flags": flags, "z_scores": z_scores}
    if (
        features["aspect_ratio"] >= config.oval_aspect_ratio_threshold
        and z_scores["aspect_ratio"] >= config.robust_z_threshold
    ):
        flags.append("oval_form_signal")
    if (
        features["circularity"] >= config.round_circularity_threshold
        and z_scores["pallor_contrast_l"] <= -config.robust_z_threshold
    ):
        flags.append("round_low_pallor_signal")
    if z_scores["equivalent_diameter_px"] <= -config.robust_z_threshold:
        flags.append("microcytosis_signal")
    if (
        z_scores["pallor_contrast_l"] >= config.robust_z_threshold
        or z_scores["pallor_fraction"] >= config.robust_z_threshold
    ):
        flags.append("hypochromia_signal")
    return {"flags": flags, "z_scores": z_scores}


def iter_bccd_rbc_crops(source_root: Path) -> Iterator[tuple[str, str, np.ndarray]]:
    """Yield labelled RBC crops from the BCCD-style normal reference copy."""
    for split in ("train", "val", "test"):
        image_dir = source_root / split / "img"
        annotation_dir = source_root / split / "ann"
        for annotation_path in sorted(annotation_dir.glob("*.json")):
            image_name = annotation_path.name.removesuffix(".json")
            image_path = image_dir / image_name
            image = imread_unicode(image_path)
            if image is None:
                continue
            try:
                annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            for object_data in annotation.get("objects", []):
                if object_data.get("classTitle") != RBC_CLASS_NAME:
                    continue
                points = object_data.get("points", {}).get("exterior", [])
                if len(points) != 2:
                    continue
                (x1, y1), (x2, y2) = points
                if not all(isinstance(value, (int, float)) for value in (x1, y1, x2, y2)):
                    continue
                left, right = int(min(x1, x2)), int(max(x1, x2))
                top, bottom = int(min(y1, y2)), int(max(y1, y2))
                if right <= left or bottom <= top:
                    continue
                crop = image[max(0, top) : min(image.shape[0], bottom), max(0, left) : min(image.shape[1], right)]
                if crop.size:
                    yield split, image_name, crop


def build_reference(args: argparse.Namespace, config: RBCAnalysisConfig) -> int:
    source_root = args.source.resolve() if args.source else resolve_normal_source(args.config)
    if not source_root.is_dir():
        raise SystemExit(f"Reference source directory does not exist: {source_root}")
    crops = list(iter_bccd_rbc_crops(source_root))
    if args.max_cells is not None:
        crops = crops[: args.max_cells]
    features: list[dict[str, Any]] = []
    rejected = Counter()
    for split, image_name, crop in tqdm(crops, desc="Calibrating RBC reference", unit="cell", disable=args.quiet):
        result, _ = analyze_crop(crop, config)
        if result is None:
            rejected["segmentation_failed"] += 1
            continue
        if not result["quality_pass"]:
            rejected["quality_gate"] += 1
            continue
        result["source_split"] = split
        result["source_image"] = image_name
        features.append(result)
    if len(features) < 30:
        raise SystemExit(
            f"Only {len(features)} quality RBC crops passed calibration; need at least 30. "
            "Review segmentation settings and reference imagery."
        )

    profile_features = (
        "equivalent_diameter_px",
        "pallor_contrast_l",
        "pallor_fraction",
        "circularity",
        "aspect_ratio",
        "lab_l_mean",
        "lab_a_mean",
    )
    profile = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research image-space reference; not clinical reference intervals",
        "source": str(source_root),
        "config": asdict(config),
        "accepted_cells": len(features),
        "rejected_cells": dict(sorted(rejected.items())),
        "feature_statistics": {
            feature: robust_statistics([float(row[feature]) for row in features])
            for feature in profile_features
        },
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Reference profile saved: {output_path}")
    print(f"Accepted reference cells: {len(features)} / {len(crops)}")
    return 0


def yolo_rbc_detections(
    image_path: Path, model_path: Path, confidence: float, device: str
) -> list[dict[str, Any]]:
    if not model_path.is_file():
        raise SystemExit(f"YOLO weights were not found: {model_path}")
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit("YOLO inference requires ultralytics and torch.") from error
    if not 0 < confidence < 1:
        raise SystemExit("--confidence must be between 0 and 1.")
    selected_device: int | str = device
    if device == "auto":
        selected_device = 0 if torch.cuda.is_available() else "cpu"
    elif device.isdigit():
        selected_device = int(device)
    model = YOLO(str(model_path))
    result = model.predict(
        source=str(image_path), classes=[RBC_CLASS_ID], conf=confidence, device=selected_device, verbose=False
    )[0]
    if result.boxes is None:
        return []
    names = result.names
    rbc_name = names.get(RBC_CLASS_ID) if isinstance(names, dict) else names[RBC_CLASS_ID]
    if rbc_name != RBC_CLASS_NAME:
        raise SystemExit(
            f"The detector's class 0 is {rbc_name!r}, but the RBC module expects 'RBC'."
        )
    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    return [
        {"xyxy": [float(value) for value in box], "detector_confidence": float(score)}
        for box, score in zip(boxes, confidences, strict=True)
    ]


def crop_box(image: np.ndarray, xyxy: list[float], padding: int) -> tuple[np.ndarray, tuple[int, int]]:
    x1, y1, x2, y2 = xyxy
    left = max(0, int(math.floor(x1)) - padding)
    top = max(0, int(math.floor(y1)) - padding)
    right = min(image.shape[1], int(math.ceil(x2)) + padding)
    bottom = min(image.shape[0], int(math.ceil(y2)) + padding)
    return image[top:bottom, left:right], (left, top)


def summarize_smear(cells: list[dict[str, Any]], config: RBCAnalysisConfig) -> dict[str, Any]:
    usable = [cell for cell in cells if cell["quality_pass"]]
    flag_counts = Counter(flag for cell in usable for flag in cell["flags"])
    total = len(usable)
    summary = {
        "detected_rbc": len(cells),
        "quality_usable_rbc": total,
        "flag_counts": dict(sorted(flag_counts.items())),
        "flag_fractions": {
            flag: round(count / total, 4) if total else 0.0
            for flag, count in sorted(flag_counts.items())
        },
        "research_pattern_flags": [],
        "clinical_note": (
            "Image-derived morphology is not a diagnosis. Correlate with CBC indices, "
            "iron studies, haemoglobin electrophoresis, and clinician review."
        ),
    }
    if total >= config.min_cells_for_smear_summary:
        micro_hypo = sum(
            "microcytosis_signal" in cell["flags"] and "hypochromia_signal" in cell["flags"]
            for cell in usable
        ) / total
        if micro_hypo >= config.suspicious_fraction_threshold:
            summary["research_pattern_flags"].append("microcytic_hypochromic_pattern")
    return summary


def write_analysis_outputs(
    image_path: Path,
    image: np.ndarray,
    cells: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    json_path = output_dir / f"{stem}_rbc_analysis.json"
    csv_path = output_dir / f"{stem}_rbc_cells.csv"
    overlay_path = output_dir / f"{stem}_rbc_overlay.jpg"
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "image": str(image_path.resolve()),
        "summary": summary,
        "cells": cells,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "cell_id", "detector_confidence", "equivalent_diameter_px", "circularity", "aspect_ratio",
        "solidity", "pallor_contrast_l", "pallor_fraction", "quality_pass", "flags", "z_scores",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        for cell in cells:
            writer.writerow(
                {
                    key: json.dumps(cell[key], ensure_ascii=False)
                    if isinstance(cell[key], (list, dict))
                    else cell[key]
                    for key in csv_fields
                }
            )

    overlay = image.copy()
    for cell in cells:
        x1, y1, x2, y2 = (int(round(value)) for value in cell["xyxy"])
        colour = (0, 180, 0) if cell["quality_pass"] and not cell["flags"] else (0, 165, 255)
        if "low_segmentation_quality" in cell["flags"]:
            colour = (0, 0, 255)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, 1)
        diameter = cell["equivalent_diameter_px"]
        diameter_text = f"{diameter:.1f}" if isinstance(diameter, (int, float)) else "n/a"
        text = f"RBC #{cell['cell_id']} d={diameter_text}"
        if cell["flags"]:
            text += " " + ",".join(cell["flags"])
        cv2.putText(overlay, text[:110], (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, colour, 1, cv2.LINE_AA)
    if not imwrite_unicode(overlay_path, overlay):
        raise SystemExit(f"OpenCV could not write overlay image: {overlay_path}")
    return json_path, csv_path, overlay_path


def analyze_image(args: argparse.Namespace, config: RBCAnalysisConfig) -> int:
    image_path = args.image.resolve()
    if not image_path.is_file():
        raise SystemExit(f"Image does not exist: {image_path}")
    image = imread_unicode(image_path)
    if image is None:
        raise SystemExit(f"OpenCV could not read: {image_path}")
    reference = load_reference(args.reference.resolve())
    detections = yolo_rbc_detections(image_path, args.model.resolve(), args.confidence, args.device)
    cells: list[dict[str, Any]] = []
    for cell_id, detection in enumerate(detections, start=1):
        crop, _ = crop_box(image, detection["xyxy"], config.crop_padding_px)
        features, _ = analyze_crop(crop, config)
        if features is None:
            cells.append(
                {
                    "cell_id": cell_id,
                    "xyxy": detection["xyxy"],
                    "detector_confidence": round(detection["detector_confidence"], 6),
                    "quality_pass": False,
                    "flags": ["segmentation_failed"],
                    "z_scores": {},
                    "equivalent_diameter_px": None,
                    "circularity": None,
                    "aspect_ratio": None,
                    "solidity": None,
                    "pallor_contrast_l": None,
                    "pallor_fraction": None,
                }
            )
            continue
        cells.append(
            {
                "cell_id": cell_id,
                "xyxy": detection["xyxy"],
                "detector_confidence": round(detection["detector_confidence"], 6),
                **features,
                **assign_flags(features, reference, config),
            }
        )
    summary = summarize_smear(cells, config)
    json_path, csv_path, overlay_path = write_analysis_outputs(
        image_path, image, cells, summary, args.output_dir.resolve()
    )
    print(f"Detected RBC regions: {summary['detected_rbc']}")
    print(f"Quality-usable RBC regions: {summary['quality_usable_rbc']}")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Overlay: {overlay_path}")
    return 0


def main() -> int:
    args = parse_args()
    config = RBCAnalysisConfig()
    if args.command == "build-reference":
        return build_reference(args, config)
    if args.command == "analyze":
        return analyze_image(args, config)
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
