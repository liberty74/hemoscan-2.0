"""Object-oriented TensorFlow/Keras supervisor for the HemoScan AI stack.

The module combines the TensorFlow SavedModel YOLO detector (#8) and Keras
expert models #9-#14.  It is a research decision-support pipeline, not a
diagnostic medical device.  Every model signal and every limitation is kept in
an auditable JSON report.

Important preprocessing rule
----------------------------
The pipeline follows the sidecar ``metadata.json`` files written at training
time.  The current classifiers #9-#13 have a fixed 128x128 input and expect
float32 RGB in [0, 255] because preprocessing is embedded in each model.  YOLO
#8 and platelet autoencoder #14 expect [0, 1].  Applying one generic 224x224,
[0, 1] transform to all seven checkpoints would be incompatible with the
trained archives and is therefore rejected by contract validation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


LOGGER = logging.getLogger("hemoscan.keras_supervisor")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.inference_contracts import (  # noqa: E402
    analysis_fingerprint,
    validate_keras_brain_report,
)
from hemoscan.model_registry import (  # noqa: E402
    ModelRegistryError,
    load_json,
    registered_model_identity,
    registry_sha256,
    require_valid_registry,
    sha256_artifact,
)

DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models" / "checkpoints_keras"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports" / "pipeline_keras"
DEFAULT_MODEL_REGISTRY = PROJECT_ROOT / "configs" / "model_registry.json"

DETECTOR_CLASSES = ("RBC", "WBC", "Platelets")
WBC_FORMULA_CLASSES = (
    "Basophil",
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
)
WBC_FORMULA_RU = {
    "Basophil": "Базофилы",
    "Eosinophil": "Эозинофилы",
    "Lymphocyte": "Лимфоциты",
    "Monocyte": "Моноциты",
    "Neutrophil": "Нейтрофилы",
}


class KerasPipelineError(RuntimeError):
    """Base class for expected, user-facing pipeline failures."""


class ModelInventoryError(KerasPipelineError):
    """Raised when one or more required model artifacts are absent or invalid."""


class ModelContractError(KerasPipelineError):
    """Raised when a checkpoint does not match its documented I/O contract."""


class ImageInputError(KerasPipelineError):
    """Raised when the input smear cannot be decoded safely."""


class InferenceError(KerasPipelineError):
    """Raised when a model returns malformed or non-finite output."""


@dataclass(frozen=True)
class KerasPipelineConfig:
    """Configuration for one full-smear analysis."""

    image_path: Path
    model_root: Path = DEFAULT_MODEL_ROOT
    model_registry_path: Path = DEFAULT_MODEL_REGISTRY
    output_root: Path = DEFAULT_OUTPUT_ROOT
    device: str = "cpu"
    detector_confidence: float = 0.25
    detector_iou: float = 0.70
    canonical_match_iou: float = 0.50
    max_detections: int = 300
    batch_size: int = 32
    rbc_crop_padding: float = 0.08
    wbc_crop_padding: float = 0.08
    platelet_crop_padding: float = 0.25
    sickle_probability_threshold: float = 0.50
    oval_probability_threshold: float = 0.50
    anemia_probability_threshold: float = 0.50
    leukemia_review_probability: float = 0.50
    leukemia_red_probability: float = 0.50
    leukemia_formula_gate_probability: float = 0.50
    wbc_formula_min_confidence: float = 0.50
    rbc_warning_percent: float = 5.0
    # Sickle cells are absent from a normal smear and, where present, are often
    # 2-4 % of red cells, so their Yellow line is lower than the other shapes'.
    # Chosen on the Uganda validation pictures for the owner-approved models
    # (docs/hemoscan_2_0/RETRAINING_GATES.md); with the 1.0.0 sickle models
    # this line flags 40 % of negative pictures, so it ships with them only.
    sickle_warning_percent: float = 1.0
    rbc_critical_percent: float = 30.0
    anemia_warning_percent: float = 30.0
    platelet_warning_percent: float = 10.0
    min_rbc_detections: int = 5
    min_wbc_detections: int = 1
    min_wbc_formula_cells: int = 5
    min_platelet_detections: int = 3
    min_anemia_patches: int = 4
    save_annotated_image: bool = True


@dataclass(frozen=True)
class ModelPaths:
    """Resolved locations of all seven Keras-stack artifacts."""

    detector_saved_model: Path
    detector_metadata: Path
    sickle_model: Path
    sickle_metadata: Path
    oval_model: Path
    oval_metadata: Path
    anemia_model: Path
    anemia_metadata: Path
    leukemia_model: Path
    leukemia_metadata: Path
    wbc_formula_model: Path
    wbc_formula_metadata: Path
    platelet_model: Path
    platelet_metadata: Path
    platelet_threshold: Path

    @classmethod
    def from_root(cls, root: Path) -> "ModelPaths":
        root = root.expanduser().resolve()

        def model_pair(folder: str) -> tuple[Path, Path]:
            directory = root / folder
            return directory / "best.keras", directory / "metadata.json"

        sickle_model, sickle_metadata = model_pair("9_sickle_mobilenetv3_large")
        oval_model, oval_metadata = model_pair("10_oval_mobilenetv3_large")
        anemia_model, anemia_metadata = model_pair("11_anemia_keras")
        leukemia_model, leukemia_metadata = model_pair("12_leukemia_densenet121")
        formula_model, formula_metadata = model_pair(
            "13_wbc_formula_mobilenetv3_large"
        )
        platelet_model, platelet_metadata = model_pair("14_platelet_autoencoder")
        return cls(
            detector_saved_model=root / "8_yolo_detector" / "saved_model",
            detector_metadata=root / "8_yolo_detector" / "metadata.json",
            sickle_model=sickle_model,
            sickle_metadata=sickle_metadata,
            oval_model=oval_model,
            oval_metadata=oval_metadata,
            anemia_model=anemia_model,
            anemia_metadata=anemia_metadata,
            leukemia_model=leukemia_model,
            leukemia_metadata=leukemia_metadata,
            wbc_formula_model=formula_model,
            wbc_formula_metadata=formula_metadata,
            platelet_model=platelet_model,
            platelet_metadata=platelet_metadata,
            platelet_threshold=platelet_model.parent / "threshold.json",
        )


@dataclass(frozen=True)
class Detection:
    """One post-NMS YOLO detection in original-image coordinates."""

    cell_id: str
    class_id: int
    class_name: str
    class_index: int
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


def _detection_iou(first: Detection, second: Detection) -> float:
    """Return IoU in original-image coordinates."""

    ax1, ay1, ax2, ay2 = first.bbox_xyxy
    bx1, by1, bx2, by2 = second.bbox_xyxy
    intersection_width = max(0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = float(intersection_width * intersection_height)
    first_area = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    second_area = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _merge_canonical_and_native_only(
    canonical_detections: Sequence[Detection],
    native_detections: Sequence[Detection],
    *,
    minimum_iou: float,
) -> tuple[list[Detection], dict[str, str]]:
    """Route shared canonical boxes plus native-only Keras evidence.

    A Keras detection is considered represented when a PyTorch canonical box
    of the same class overlaps it above ``minimum_iou``.  Every remaining
    Keras detection is retained and analysed by experts #9-#14 so a signal
    found by detector #8 cannot silently disappear from Twin Brain evidence.
    """

    routed = list(canonical_detections)
    used_ids = {detection.cell_id for detection in routed}
    class_counters = Counter(detection.class_name for detection in routed)
    native_id_by_routed_id: dict[str, str] = {}
    match_candidates: list[tuple[float, str, str, int, int]] = []
    for canonical_index, canonical in enumerate(canonical_detections):
        for native_index, native in enumerate(native_detections):
            if native.class_name != canonical.class_name:
                continue
            iou = _detection_iou(native, canonical)
            if iou >= minimum_iou:
                match_candidates.append(
                    (
                        iou,
                        canonical.cell_id,
                        native.cell_id,
                        canonical_index,
                        native_index,
                    )
                )
    match_candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    represented_canonical: set[int] = set()
    represented_native: set[int] = set()
    for _, _, _, canonical_index, native_index in match_candidates:
        if (
            canonical_index in represented_canonical
            or native_index in represented_native
        ):
            continue
        represented_canonical.add(canonical_index)
        represented_native.add(native_index)

    for native_index, native in enumerate(native_detections):
        if native_index in represented_native:
            continue
        class_counters[native.class_name] += 1
        prefix = re.sub(r"[^A-Za-z0-9]+", "_", native.class_name).upper()
        routed_id = f"KERAS_ONLY_{prefix}_{class_counters[native.class_name]:04d}"
        suffix = 1
        while routed_id in used_ids:
            suffix += 1
            routed_id = (
                f"KERAS_ONLY_{prefix}_{class_counters[native.class_name]:04d}_{suffix}"
            )
        used_ids.add(routed_id)
        native_id_by_routed_id[routed_id] = native.cell_id
        routed.append(
            Detection(
                cell_id=routed_id,
                class_id=native.class_id,
                class_name=native.class_name,
                class_index=class_counters[native.class_name],
                confidence=native.confidence,
                bbox_xyxy=native.bbox_xyxy,
            )
        )
    return routed, native_id_by_routed_id


@dataclass(frozen=True)
class LetterboxGeometry:
    """Geometry required to invert YOLO letterbox coordinates."""

    original_width: int
    original_height: int
    input_width: int
    input_height: int
    scale: float
    pad_left: int
    pad_top: int


@dataclass(frozen=True)
class PipelineResult:
    """Public result returned by :class:`KerasSupervisorPipeline`."""

    report: dict[str, Any]
    report_path: Path
    summary_path: Path
    annotated_image_path: Path | None


@dataclass
class _CellWorkItem:
    detection: Detection
    crop: np.ndarray | None
    row: dict[str, Any]


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelInventoryError(
            f"Не удалось прочитать {description} {path}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise ModelInventoryError(f"{description} должен содержать JSON-объект: {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentage(numerator: int, denominator: int) -> float | None:
    return 100.0 * numerator / denominator if denominator else None


def _safe_float(value: Any, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise InferenceError(f"Модель вернула NaN/Inf для {name}.")
    return result


def _imread_unicode(path: Path) -> np.ndarray | None:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if encoded.size == 0:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def _imwrite_jpeg(path: Path, image: np.ndarray) -> bool:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    try:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise KerasPipelineError(
            f"Отчёт содержит невалидное JSON-значение: {error}"
        ) from error
    _atomic_write_text(path, text + "\n")


def _square_resize_bgr(image: np.ndarray, width: int, height: int) -> np.ndarray:
    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Пустой либо некорректный RGB/BGR-кроп.")
    source_height, source_width = image.shape[:2]
    if source_height < 2 or source_width < 2:
        raise ValueError(f"Кроп слишком мал: {source_width}x{source_height}.")
    target_ratio = width / height
    source_ratio = source_width / source_height
    if source_ratio > target_ratio:
        padded_width = source_width
        padded_height = int(math.ceil(source_width / target_ratio))
    else:
        padded_height = source_height
        padded_width = int(math.ceil(source_height * target_ratio))
    top = (padded_height - source_height) // 2
    bottom = padded_height - source_height - top
    left = (padded_width - source_width) // 2
    right = padded_width - source_width - left
    padded = cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        borderType=cv2.BORDER_REFLECT_101,
    )
    interpolation = (
        cv2.INTER_AREA
        if padded_width > width or padded_height > height
        else cv2.INTER_CUBIC
    )
    return cv2.resize(padded, (width, height), interpolation=interpolation)


def _resize_bgr_for_policy(
    image: np.ndarray,
    width: int,
    height: int,
    policy: str,
) -> np.ndarray:
    """Repeat the spatial policy used to create each expert's training images."""

    if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Пустой либо некорректный RGB/BGR-кроп.")
    source_height, source_width = image.shape[:2]
    if source_height < 2 or source_width < 2:
        raise ValueError(f"Кроп слишком мал: {source_width}x{source_height}.")
    if policy == "reflect_letterbox":
        return _square_resize_bgr(image, width=width, height=height)
    if policy == "direct_bilinear":
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    if policy == "white_letterbox_lanczos":
        scale = min(width / source_width, height / source_height)
        resized_width = max(1, int(round(source_width * scale)))
        resized_height = max(1, int(round(source_height * scale)))
        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LANCZOS4,
        )
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        left = (width - resized_width) // 2
        top = (height - resized_height) // 2
        canvas[top : top + resized_height, left : left + resized_width] = resized
        return canvas
    raise ModelContractError(f"Неизвестная spatial preprocessing policy: {policy!r}.")


def _extract_crop(
    image: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    padding_fraction: float,
) -> np.ndarray | None:
    left, top, right, bottom = bbox_xyxy
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0:
        return None
    padding = max(2, int(round(max(width, height) * padding_fraction)))
    x1 = max(0, left - padding)
    y1 = max(0, top - padding)
    x2 = min(image.shape[1], right + padding)
    y2 = min(image.shape[0], bottom + padding)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return None
    return crop


def _nms_indices(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
    max_detections: int,
) -> list[int]:
    """Pure NumPy NMS used after one-class-per-anchor YOLO decoding."""

    if boxes_xyxy.size == 0:
        return []
    x1, y1, x2, y2 = boxes_xyxy.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores, kind="stable")[::-1]
    kept: list[int] = []
    while order.size and len(kept) < max_detections:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])
        intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[remaining] - intersection
        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection),
            where=union > 0,
        )
        order = remaining[iou <= iou_threshold]
    return kept


class KerasModelRegistry:
    """Fail-closed inventory and class-contract validator."""

    _EXPECTED_CLASS_ORDERS = {
        "sickle": ("normal", "sickle"),
        "oval": ("normal", "oval"),
        "anemia": ("Anemic", "Healthy"),
        "leukemia": ("all", "hem"),
        "wbc_formula": WBC_FORMULA_CLASSES,
    }

    def __init__(self, model_root: Path) -> None:
        self.paths = ModelPaths.from_root(model_root)
        self.metadata: dict[str, dict[str, Any]] = {}
        self.platelet_threshold_payload: dict[str, Any] = {}
        self.checkpoint_hashes: dict[str, str] = {}
        self.detector_inventory_verified: list[dict[str, Any]] = []

    def preflight(self) -> None:
        path_checks: list[tuple[str, Path, str]] = [
            ("ИИ №8 SavedModel", self.paths.detector_saved_model, "directory"),
            (
                "ИИ №8 saved_model.pb",
                self.paths.detector_saved_model / "saved_model.pb",
                "file",
            ),
            ("ИИ №8 metadata", self.paths.detector_metadata, "file"),
            ("ИИ №9", self.paths.sickle_model, "file"),
            ("ИИ №9 metadata", self.paths.sickle_metadata, "file"),
            ("ИИ №10", self.paths.oval_model, "file"),
            ("ИИ №10 metadata", self.paths.oval_metadata, "file"),
            ("ИИ №11", self.paths.anemia_model, "file"),
            ("ИИ №11 metadata", self.paths.anemia_metadata, "file"),
            ("ИИ №12", self.paths.leukemia_model, "file"),
            ("ИИ №12 metadata", self.paths.leukemia_metadata, "file"),
            ("ИИ №13", self.paths.wbc_formula_model, "file"),
            ("ИИ №13 metadata", self.paths.wbc_formula_metadata, "file"),
            ("ИИ №14", self.paths.platelet_model, "file"),
            ("ИИ №14 metadata", self.paths.platelet_metadata, "file"),
            ("ИИ №14 threshold", self.paths.platelet_threshold, "file"),
        ]
        problems: list[str] = []
        for description, path, expected_kind in path_checks:
            exists = path.is_dir() if expected_kind == "directory" else path.is_file()
            if not exists:
                problems.append(f"{description}: отсутствует {path}")
        if problems:
            raise ModelInventoryError(
                "Keras model preflight не пройден:\n  - " + "\n  - ".join(problems)
            )

        self.metadata = {
            "detector": _read_json(self.paths.detector_metadata, "metadata ИИ №8"),
            "sickle": _read_json(self.paths.sickle_metadata, "metadata ИИ №9"),
            "oval": _read_json(self.paths.oval_metadata, "metadata ИИ №10"),
            "anemia": _read_json(self.paths.anemia_metadata, "metadata ИИ №11"),
            "leukemia": _read_json(
                self.paths.leukemia_metadata, "metadata ИИ №12"
            ),
            "wbc_formula": _read_json(
                self.paths.wbc_formula_metadata, "metadata ИИ №13"
            ),
            "platelets": _read_json(
                self.paths.platelet_metadata, "metadata ИИ №14"
            ),
        }
        self.platelet_threshold_payload = _read_json(
            self.paths.platelet_threshold, "threshold ИИ №14"
        )

        detector_names_raw = self.metadata["detector"].get("class_names")
        if not isinstance(detector_names_raw, dict):
            problems.append("ИИ №8 metadata.class_names должен быть объектом.")
        else:
            try:
                detector_names = tuple(
                    str(detector_names_raw[str(index)])
                    for index in range(len(DETECTOR_CLASSES))
                )
            except KeyError:
                detector_names = ()
            if detector_names != DETECTOR_CLASSES:
                problems.append(
                    f"ИИ №8 классы {detector_names!r}, ожидалось {DETECTOR_CLASSES!r}."
                )

        for model_key, expected_classes in self._EXPECTED_CLASS_ORDERS.items():
            actual_classes = tuple(self.metadata[model_key].get("class_names", ()))
            if actual_classes != expected_classes:
                problems.append(
                    f"{model_key}: порядок классов {actual_classes!r}, "
                    f"ожидалось {expected_classes!r}."
                )
            class_to_index = self.metadata[model_key].get("class_to_index", {})
            expected_mapping = {
                name: index for index, name in enumerate(expected_classes)
            }
            if class_to_index != expected_mapping:
                problems.append(
                    f"{model_key}: class_to_index={class_to_index!r}, "
                    f"ожидалось {expected_mapping!r}."
                )

        checkpoint_paths = {
            "sickle": self.paths.sickle_model,
            "oval": self.paths.oval_model,
            "anemia": self.paths.anemia_model,
            "leukemia": self.paths.leukemia_model,
            "wbc_formula": self.paths.wbc_formula_model,
            "platelets": self.paths.platelet_model,
        }
        for model_key, checkpoint_path in checkpoint_paths.items():
            actual_digest = _sha256_file(checkpoint_path)
            self.checkpoint_hashes[model_key] = actual_digest
            expected_digest = (
                self.metadata[model_key].get("checkpoint", {}).get("sha256")
            )
            if not isinstance(expected_digest, str) or not expected_digest:
                problems.append(
                    f"{model_key}: metadata.checkpoint.sha256 отсутствует."
                )
            elif actual_digest.casefold() != expected_digest.casefold():
                problems.append(
                    f"{model_key}: SHA-256 архива не совпадает с sidecar metadata "
                    f"({actual_digest} != {expected_digest})."
                )

        inventory = self.metadata["detector"].get("files")
        if not isinstance(inventory, list) or not inventory:
            problems.append("ИИ №8 metadata.files отсутствует либо пуст.")
        else:
            saved_model_root = self.paths.detector_saved_model.resolve()
            for entry in inventory:
                if not isinstance(entry, dict):
                    problems.append("ИИ №8 metadata.files содержит не-объект.")
                    continue
                relative = entry.get("path")
                expected_digest = entry.get("sha256")
                if not isinstance(relative, str) or not isinstance(
                    expected_digest, str
                ):
                    problems.append(
                        f"ИИ №8 имеет некорректную inventory-запись: {entry!r}."
                    )
                    continue
                candidate = (saved_model_root / Path(relative)).resolve()
                if candidate != saved_model_root and saved_model_root not in candidate.parents:
                    problems.append(
                        f"ИИ №8 inventory path выходит за SavedModel: {relative!r}."
                    )
                    continue
                if not candidate.is_file():
                    problems.append(f"ИИ №8 inventory file отсутствует: {candidate}.")
                    continue
                actual_digest = _sha256_file(candidate)
                if actual_digest.casefold() != expected_digest.casefold():
                    problems.append(
                        f"ИИ №8 inventory SHA-256 mismatch для {relative}: "
                        f"{actual_digest} != {expected_digest}."
                    )
                    continue
                self.detector_inventory_verified.append(
                    {
                        "path": relative,
                        "sha256": actual_digest,
                        "bytes": candidate.stat().st_size,
                    }
                )

        threshold = self.platelet_threshold_payload.get("value")
        try:
            threshold_value = float(threshold)
        except (TypeError, ValueError):
            threshold_value = math.nan
        if not math.isfinite(threshold_value) or threshold_value <= 0:
            problems.append(f"ИИ №14 имеет некорректный MSE threshold: {threshold!r}.")
        if problems:
            raise ModelContractError(
                "Контракты Keras-моделей не прошли проверку:\n  - "
                + "\n  - ".join(problems)
            )


class TensorFlowYoloDetector:
    """YOLOv8 TensorFlow SavedModel loader, decoder and class-aware NMS."""

    def __init__(
        self,
        tf: Any,
        saved_model_dir: Path,
        metadata: Mapping[str, Any],
        device_name: str,
        confidence_threshold: float,
        iou_threshold: float,
        max_detections: int,
    ) -> None:
        self.tf = tf
        self.path = saved_model_dir
        self.device_name = device_name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        LOGGER.info("Загрузка ИИ №8 через tf.saved_model.load(): %s", saved_model_dir)
        try:
            with tf.device(device_name):
                self.module = tf.saved_model.load(str(saved_model_dir))
        except Exception as error:  # TensorFlow exposes several loader exception types.
            raise ModelContractError(
                f"Не удалось загрузить ИИ №8 как TensorFlow SavedModel: {error}"
            ) from error
        signatures = getattr(self.module, "signatures", {})
        if "serving_default" not in signatures:
            raise ModelContractError(
                "ИИ №8 не содержит обязательную сигнатуру serving_default."
            )
        self.signature = signatures["serving_default"]
        positional, keyword = self.signature.structured_input_signature
        positional_specs = [
            value for value in positional if isinstance(value, tf.TensorSpec)
        ]
        keyword_specs = {
            name: value
            for name, value in keyword.items()
            if isinstance(value, tf.TensorSpec)
        }
        if len(keyword_specs) == 1 and not positional_specs:
            self.input_name, input_spec = next(iter(keyword_specs.items()))
            self.keyword_input = True
        elif len(positional_specs) == 1 and not keyword_specs:
            self.input_name = None
            input_spec = positional_specs[0]
            self.keyword_input = False
        else:
            raise ModelContractError(
                "ИИ №8 должен иметь ровно один TensorSpec-вход; получено "
                f"{self.signature.structured_input_signature!r}."
            )
        shape = input_spec.shape.as_list()
        if len(shape) != 4 or shape[0] not in (1, None):
            raise ModelContractError(f"Некорректная форма входа ИИ №8: {shape}.")
        if shape[-1] == 3:
            self.layout = "BHWC"
            self.input_height = int(shape[1])
            self.input_width = int(shape[2])
        elif shape[1] == 3:
            self.layout = "BCHW"
            self.input_height = int(shape[2])
            self.input_width = int(shape[3])
        else:
            raise ModelContractError(
                f"Невозможно определить RGB-ось входа ИИ №8: {shape}."
            )
        if self.input_width <= 0 or self.input_height <= 0:
            raise ModelContractError(f"Динамический spatial input ИИ №8 не поддержан: {shape}.")
        self.input_dtype = input_spec.dtype
        structured_outputs = self.signature.structured_outputs
        if isinstance(structured_outputs, Mapping):
            if "output_0" in structured_outputs:
                output_spec = structured_outputs["output_0"]
            elif len(structured_outputs) == 1:
                output_spec = next(iter(structured_outputs.values()))
            else:
                raise ModelContractError(
                    f"Неоднозначная output signature ИИ №8: {structured_outputs!r}."
                )
        else:
            output_spec = structured_outputs
        if not isinstance(output_spec, tf.TensorSpec):
            raise ModelContractError(
                f"ИИ №8 output должен быть TensorSpec: {output_spec!r}."
            )
        self.raw_output_shape = tuple(output_spec.shape.as_list())
        if self.raw_output_shape != (1, 7, 8400):
            raise ModelContractError(
                "Этот экспорт ИИ №8 должен иметь подтверждённый raw output "
                f"(1,7,8400), получено {self.raw_output_shape}."
            )
        export_arguments = metadata.get("export_arguments", {})
        if bool(export_arguments.get("nms", False)):
            raise ModelContractError(
                "Этот Supervisor ожидает сырой YOLO output, но export metadata "
                "сообщает nms=true. Экспортируйте ИИ №8 с nms=false."
            )
        self.class_names = DETECTOR_CLASSES

    def _letterbox(self, image_bgr: np.ndarray) -> tuple[np.ndarray, LetterboxGeometry]:
        original_height, original_width = image_bgr.shape[:2]
        scale = min(
            self.input_width / original_width,
            self.input_height / original_height,
        )
        resized_width = max(1, int(round(original_width * scale)))
        resized_height = max(1, int(round(original_height * scale)))
        resized = cv2.resize(
            image_bgr,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        pad_width = self.input_width - resized_width
        pad_height = self.input_height - resized_height
        pad_left = pad_width // 2
        pad_top = pad_height // 2
        canvas = np.full(
            (self.input_height, self.input_width, 3),
            114,
            dtype=np.uint8,
        )
        canvas[
            pad_top : pad_top + resized_height,
            pad_left : pad_left + resized_width,
        ] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)
        if self.layout == "BCHW":
            tensor = np.transpose(tensor, (0, 3, 1, 2))
        geometry = LetterboxGeometry(
            original_width=original_width,
            original_height=original_height,
            input_width=self.input_width,
            input_height=self.input_height,
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
        )
        return tensor, geometry

    def _raw_inference(self, batch: np.ndarray) -> np.ndarray:
        try:
            input_tensor = self.tf.convert_to_tensor(batch, dtype=self.input_dtype)
            with self.tf.device(self.device_name):
                if self.keyword_input:
                    outputs = self.signature(**{str(self.input_name): input_tensor})
                else:
                    outputs = self.signature(input_tensor)
        except Exception as error:
            raise InferenceError(f"Ошибка инференса ИИ №8: {error}") from error
        if isinstance(outputs, Mapping):
            if "output_0" in outputs:
                tensor = outputs["output_0"]
            elif len(outputs) == 1:
                tensor = next(iter(outputs.values()))
            else:
                raise ModelContractError(
                    f"Неоднозначные выходы ИИ №8: {list(outputs)}."
                )
        else:
            tensor = outputs
        raw = np.asarray(tensor)
        expected_channels = 4 + len(DETECTOR_CLASSES)
        if tuple(raw.shape) != self.raw_output_shape:
            raise ModelContractError(
                f"Ожидался raw YOLO tensor {self.raw_output_shape}, получено {raw.shape}."
            )
        if raw.shape[1] == expected_channels:
            predictions = raw[0].T
        elif raw.shape[2] == expected_channels:
            predictions = raw[0]
        else:
            raise ModelContractError(
                "Raw YOLO tensor должен содержать ровно 4 координаты и 3 class "
                f"scores без objectness; получено {raw.shape}."
            )
        if predictions.shape[0] < 1 or not np.all(np.isfinite(predictions)):
            raise InferenceError("ИИ №8 вернул пустой tensor либо NaN/Inf.")
        return predictions.astype(np.float32, copy=False)

    def _postprocess(
        self,
        predictions: np.ndarray,
        geometry: LetterboxGeometry,
    ) -> list[tuple[int, float, tuple[int, int, int, int]]]:
        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]
        if class_scores.shape[1] != len(DETECTOR_CLASSES):
            raise ModelContractError(
                f"Неверное число class scores ИИ №8: {class_scores.shape}."
            )
        if np.any(class_scores < -1e-5) or np.any(class_scores > 1.00001):
            raise ModelContractError(
                "Class scores ИИ №8 находятся вне вероятностного диапазона [0,1]."
            )
        class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
        confidences = class_scores[
            np.arange(class_scores.shape[0]), class_ids
        ].astype(np.float32)
        selected = confidences >= self.confidence_threshold
        boxes_xywh = boxes_xywh[selected]
        class_ids = class_ids[selected]
        confidences = confidences[selected]
        if boxes_xywh.size == 0:
            return []

        centres_x, centres_y, widths, heights = boxes_xywh.T
        boxes = np.stack(
            (
                centres_x - widths / 2.0,
                centres_y - heights / 2.0,
                centres_x + widths / 2.0,
                centres_y + heights / 2.0,
            ),
            axis=1,
        )
        valid = (
            np.all(np.isfinite(boxes), axis=1)
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        boxes = boxes[valid]
        class_ids = class_ids[valid]
        confidences = confidences[valid]

        kept_global: list[int] = []
        for class_id in range(len(DETECTOR_CLASSES)):
            class_indices = np.flatnonzero(class_ids == class_id)
            local_kept = _nms_indices(
                boxes[class_indices],
                confidences[class_indices],
                self.iou_threshold,
                self.max_detections,
            )
            kept_global.extend(int(class_indices[index]) for index in local_kept)
        kept_global.sort(key=lambda index: float(confidences[index]), reverse=True)
        kept_global = kept_global[: self.max_detections]

        decoded: list[tuple[int, float, tuple[int, int, int, int]]] = []
        for index in kept_global:
            x1, y1, x2, y2 = boxes[index]
            x1 = (x1 - geometry.pad_left) / geometry.scale
            x2 = (x2 - geometry.pad_left) / geometry.scale
            y1 = (y1 - geometry.pad_top) / geometry.scale
            y2 = (y2 - geometry.pad_top) / geometry.scale
            x1 = float(np.clip(x1, 0, geometry.original_width))
            x2 = float(np.clip(x2, 0, geometry.original_width))
            y1 = float(np.clip(y1, 0, geometry.original_height))
            y2 = float(np.clip(y2, 0, geometry.original_height))
            integer_box = (
                max(0, int(math.floor(x1))),
                max(0, int(math.floor(y1))),
                min(geometry.original_width, int(math.ceil(x2))),
                min(geometry.original_height, int(math.ceil(y2))),
            )
            if integer_box[2] <= integer_box[0] or integer_box[3] <= integer_box[1]:
                continue
            decoded.append(
                (
                    int(class_ids[index]),
                    float(confidences[index]),
                    integer_box,
                )
            )
        return decoded

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        if image_bgr.size == 0:
            raise ImageInputError("Нельзя запускать YOLO на пустом изображении.")
        batch, geometry = self._letterbox(image_bgr)
        predictions = self._raw_inference(batch)
        decoded = self._postprocess(predictions, geometry)
        decoded.sort(key=lambda item: (item[2][1], item[2][0], item[0]))
        class_counters: Counter[str] = Counter()
        detections: list[Detection] = []
        for global_index, (class_id, confidence, bbox) in enumerate(decoded, start=1):
            class_name = self.class_names[class_id]
            class_counters[class_name] += 1
            detections.append(
                Detection(
                    cell_id=f"CELL_{global_index:04d}",
                    class_id=class_id,
                    class_name=class_name,
                    class_index=class_counters[class_name],
                    confidence=confidence,
                    bbox_xyxy=bbox,
                )
            )
        return detections

    def report_metadata(self) -> dict[str, Any]:
        return {
            "model_number": 8,
            "path": str(self.path),
            "loader": "tf.saved_model.load",
            "signature": "serving_default",
            "input": {
                "layout": self.layout,
                "shape": [1, self.input_height, self.input_width, 3]
                if self.layout == "BHWC"
                else [1, 3, self.input_height, self.input_width],
                "color_order": "RGB",
                "dtype": str(getattr(self.input_dtype, "name", self.input_dtype)),
                "range": [0.0, 1.0],
                "resize": "aspect-preserving letterbox; fill=114",
            },
            "output": {
                "shape": list(self.raw_output_shape),
                "semantics": "xywh + 3 class scores; no objectness",
            },
            "postprocessing": {
                "one_class_per_anchor": "argmax",
                "class_aware_nms": True,
                "confidence_threshold": self.confidence_threshold,
                "iou_threshold": self.iou_threshold,
                "max_detections": self.max_detections,
            },
            "classes": list(self.class_names),
            "saved_model_pb_sha256": _sha256_file(self.path / "saved_model.pb"),
        }


class KerasImageClassifier:
    """Strict wrapper around a native ``.keras`` classification archive."""

    def __init__(
        self,
        tf: Any,
        model_path: Path,
        metadata: Mapping[str, Any],
        expected_classes: Sequence[str],
        display_name: str,
        device_name: str,
        spatial_policy: str,
        checkpoint_sha256: str,
    ) -> None:
        self.tf = tf
        self.path = model_path
        self.display_name = display_name
        self.device_name = device_name
        self.spatial_policy = spatial_policy
        self.checkpoint_sha256 = checkpoint_sha256
        self.class_names = tuple(str(name) for name in metadata.get("class_names", ()))
        if self.class_names != tuple(expected_classes):
            raise ModelContractError(
                f"{display_name}: классы {self.class_names!r}, ожидалось "
                f"{tuple(expected_classes)!r}."
            )
        preprocessing = metadata.get("architecture", {}).get("preprocessing", {})
        input_range = preprocessing.get("input_range")
        if not isinstance(input_range, list) or len(input_range) != 2:
            raise ModelContractError(
                f"{display_name}: metadata не содержит input_range."
            )
        self.input_min = float(input_range[0])
        self.input_max = float(input_range[1])
        if (self.input_min, self.input_max) not in ((0.0, 1.0), (0.0, 255.0)):
            raise ModelContractError(
                f"{display_name}: неподдерживаемый input_range={input_range}."
            )
        output_contract = metadata.get("output_contract", {})
        try:
            self.declared_output_units = int(output_contract.get("units"))
        except (TypeError, ValueError) as error:
            raise ModelContractError(
                f"{display_name}: metadata.output_contract.units отсутствует."
            ) from error
        if self.declared_output_units != len(self.class_names):
            raise ModelContractError(
                f"{display_name}: только явный {len(self.class_names)}-class probability "
                f"output поддержан; metadata units={self.declared_output_units}."
            )
        LOGGER.info(
            "Загрузка %s через tf.keras.models.load_model(): %s",
            display_name,
            model_path,
        )
        try:
            with tf.device(device_name):
                self.model = tf.keras.models.load_model(str(model_path), compile=False)
        except Exception as error:
            raise ModelContractError(
                f"Не удалось загрузить {display_name}: {error}"
            ) from error
        input_shape = self.model.input_shape
        if isinstance(input_shape, list):
            if len(input_shape) != 1:
                raise ModelContractError(
                    f"{display_name}: ожидался один вход, получено {input_shape}."
                )
            input_shape = input_shape[0]
        if len(input_shape) != 4 or input_shape[-1] != 3:
            raise ModelContractError(
                f"{display_name}: ожидался NHWC RGB input, получено {input_shape}."
            )
        metadata_size = int(metadata.get("image_size", 0))
        self.input_height = int(input_shape[1] or metadata_size)
        self.input_width = int(input_shape[2] or metadata_size)
        if self.input_height <= 0 or self.input_width <= 0:
            raise ModelContractError(
                f"{display_name}: невозможно определить spatial input {input_shape}."
            )
        if metadata_size and (
            self.input_height != metadata_size or self.input_width != metadata_size
        ):
            raise ModelContractError(
                f"{display_name}: model.input_shape={input_shape} расходится с "
                f"metadata.image_size={metadata_size}."
            )
        output_shape = self.model.output_shape
        if isinstance(output_shape, list):
            if len(output_shape) != 1:
                raise ModelContractError(
                    f"{display_name}: ожидался один выход, получено {output_shape}."
                )
            output_shape = output_shape[0]
        if int(output_shape[-1]) != self.declared_output_units:
            raise ModelContractError(
                f"{display_name}: output units={output_shape[-1]}, "
                f"metadata units={self.declared_output_units}."
            )
        self.output_units = int(output_shape[-1])
        self.preprocessing_implementation = str(
            preprocessing.get("implementation", "checkpoint metadata")
        )
        LOGGER.info(
            "%s contract: %dx%d RGB float32 [%g,%g] (checkpoint-native)",
            display_name,
            self.input_width,
            self.input_height,
            self.input_min,
            self.input_max,
        )

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        resized = _resize_bgr_for_policy(
            crop_bgr,
            width=self.input_width,
            height=self.input_height,
            policy=self.spatial_policy,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        if self.input_max == 1.0:
            rgb /= 255.0
        return rgb

    def predict(
        self,
        crops_bgr: Sequence[np.ndarray],
        batch_size: int,
    ) -> list[dict[str, Any]]:
        if not crops_bgr:
            return []
        try:
            prepared = np.stack([self._preprocess(crop) for crop in crops_bgr])
        except (ValueError, cv2.error) as error:
            raise InferenceError(
                f"{self.display_name}: ошибка подготовки кропа: {error}"
            ) from error
        outputs: list[np.ndarray] = []
        try:
            for start in range(0, len(prepared), batch_size):
                batch = prepared[start : start + batch_size]
                with self.tf.device(self.device_name):
                    prediction = self.model(batch, training=False)
                outputs.append(np.asarray(prediction, dtype=np.float32))
        except Exception as error:
            raise InferenceError(
                f"Ошибка инференса {self.display_name}: {error}"
            ) from error
        values = np.concatenate(outputs, axis=0)
        if values.ndim != 2 or values.shape[0] != len(crops_bgr):
            raise ModelContractError(
                f"{self.display_name}: неверная форма выхода {values.shape}."
            )
        if values.shape[1] != len(self.class_names) or not np.all(np.isfinite(values)):
            raise InferenceError(
                f"{self.display_name}: невалидные вероятности {values.shape}."
            )
        if np.any(values < -1e-5) or np.any(values > 1.00001):
            raise ModelContractError(
                f"{self.display_name}: выход не является вероятностями [0,1]."
            )
        row_sums = values.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-3):
            raise ModelContractError(
                f"{self.display_name}: вероятности не суммируются к 1."
            )
        results: list[dict[str, Any]] = []
        for row in values:
            index = int(np.argmax(row))
            results.append(
                {
                    "predicted_class": self.class_names[index],
                    "predicted_probability": float(row[index]),
                    "probabilities": {
                        name: float(row[class_index])
                        for class_index, name in enumerate(self.class_names)
                    },
                }
            )
        return results

    def report_metadata(self, model_number: int) -> dict[str, Any]:
        return {
            "model_number": model_number,
            "path": str(self.path),
            "loader": "tf.keras.models.load_model(compile=False)",
            "checkpoint_sha256": self.checkpoint_sha256,
            "classes": list(self.class_names),
            "input": {
                "shape": [None, self.input_height, self.input_width, 3],
                "color_order": "RGB",
                "dtype": "float32",
                "range": [self.input_min, self.input_max],
                "implementation": self.preprocessing_implementation,
                "spatial_policy": self.spatial_policy,
            },
            "output": {
                "units": self.output_units,
                "semantics": "ordered class probabilities",
            },
        }


class KerasPlateletAutoencoder:
    """Keras reconstruction-MSE outlier scorer for platelet crops."""

    def __init__(
        self,
        tf: Any,
        model_path: Path,
        threshold_payload: Mapping[str, Any],
        device_name: str,
        checkpoint_sha256: str,
    ) -> None:
        self.tf = tf
        self.path = model_path
        self.device_name = device_name
        self.checkpoint_sha256 = checkpoint_sha256
        self.threshold = _safe_float(
            threshold_payload.get("value"), name="platelet threshold"
        )
        preprocessing = threshold_payload.get("preprocessing", {})
        metadata_size = int(preprocessing.get("image_size", 64))
        LOGGER.info(
            "Загрузка ИИ №14 через tf.keras.models.load_model(): %s", model_path
        )
        try:
            with tf.device(device_name):
                self.model = tf.keras.models.load_model(str(model_path), compile=False)
        except Exception as error:
            raise ModelContractError(f"Не удалось загрузить ИИ №14: {error}") from error
        input_shape = self.model.input_shape
        output_shape = self.model.output_shape
        if isinstance(input_shape, list) or isinstance(output_shape, list):
            raise ModelContractError("ИИ №14 должен иметь ровно один вход и один выход.")
        if (
            len(input_shape) != 4
            or input_shape[-1] != 3
            or len(output_shape) != 4
            or output_shape[-1] != 3
        ):
            raise ModelContractError(
                f"Некорректный контракт ИИ №14: input={input_shape}, output={output_shape}."
            )
        self.input_height = int(input_shape[1] or metadata_size)
        self.input_width = int(input_shape[2] or metadata_size)
        if (self.input_height, self.input_width) != (metadata_size, metadata_size):
            raise ModelContractError(
                f"ИИ №14 model shape {input_shape} расходится с threshold metadata "
                f"image_size={metadata_size}."
            )
        if tuple(output_shape[1:]) != tuple(input_shape[1:]):
            raise ModelContractError(
                f"ИИ №14 reconstruction shape {output_shape} != input {input_shape}."
            )
        LOGGER.info(
            "ИИ №14 contract: %dx%d RGB [0,1], MSE threshold=%.10f",
            self.input_width,
            self.input_height,
            self.threshold,
        )

    def _preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        resized = _square_resize_bgr(
            crop_bgr,
            width=self.input_width,
            height=self.input_height,
        )
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    def score(self, crops_bgr: Sequence[np.ndarray], batch_size: int) -> list[float]:
        if not crops_bgr:
            return []
        try:
            prepared = np.stack([self._preprocess(crop) for crop in crops_bgr])
        except (ValueError, cv2.error) as error:
            raise InferenceError(f"ИИ №14: ошибка подготовки кропа: {error}") from error
        reconstructions: list[np.ndarray] = []
        try:
            for start in range(0, len(prepared), batch_size):
                batch = prepared[start : start + batch_size]
                with self.tf.device(self.device_name):
                    reconstructed = self.model(batch, training=False)
                reconstructions.append(np.asarray(reconstructed, dtype=np.float32))
        except Exception as error:
            raise InferenceError(f"Ошибка инференса ИИ №14: {error}") from error
        reconstructed = np.concatenate(reconstructions, axis=0)
        if reconstructed.shape != prepared.shape or not np.all(np.isfinite(reconstructed)):
            raise InferenceError(
                f"ИИ №14 вернул невалидную реконструкцию {reconstructed.shape}."
            )
        errors = np.mean((reconstructed - prepared) ** 2, axis=(1, 2, 3))
        return [float(value) for value in errors]

    def report_metadata(self) -> dict[str, Any]:
        return {
            "model_number": 14,
            "path": str(self.path),
            "loader": "tf.keras.models.load_model(compile=False)",
            "checkpoint_sha256": self.checkpoint_sha256,
            "input": {
                "shape": [None, self.input_height, self.input_width, 3],
                "color_order": "RGB",
                "dtype": "float32",
                "range": [0.0, 1.0],
            },
            "score": "mean squared reconstruction error over H,W,C",
            "anomaly_threshold": self.threshold,
            "interpretation": "reference-distribution outlier score, not probability",
        }


class KerasSupervisorPipeline:
    """OOP supervisor that routes YOLO cells through all Keras experts."""

    def __init__(
        self,
        config: KerasPipelineConfig,
        *,
        tensorflow_module: Any | None = None,
    ) -> None:
        self.config = config
        self._validate_config()
        LOGGER.info("Шаг 1/5: проверка и инициализация семи Keras-моделей...")
        self.twin_registry = self._load_twin_registry(config.model_registry_path)
        self.registry = KerasModelRegistry(config.model_root)
        self.registry.preflight()
        self.tf = tensorflow_module or self._import_tensorflow()
        self.device_name, self.runtime = self._configure_device()
        metadata = self.registry.metadata
        paths = self.registry.paths
        self.detector = TensorFlowYoloDetector(
            self.tf,
            paths.detector_saved_model,
            metadata["detector"],
            self.device_name,
            config.detector_confidence,
            config.detector_iou,
            config.max_detections,
        )
        self.sickle_model = KerasImageClassifier(
            self.tf,
            paths.sickle_model,
            metadata["sickle"],
            ("normal", "sickle"),
            "ИИ №9 (серпы)",
            self.device_name,
            "reflect_letterbox",
            self.registry.checkpoint_hashes["sickle"],
        )
        self.oval_model = KerasImageClassifier(
            self.tf,
            paths.oval_model,
            metadata["oval"],
            ("normal", "oval"),
            "ИИ №10 (овалы)",
            self.device_name,
            "reflect_letterbox",
            self.registry.checkpoint_hashes["oval"],
        )
        self.anemia_model = KerasImageClassifier(
            self.tf,
            paths.anemia_model,
            metadata["anemia"],
            ("Anemic", "Healthy"),
            "ИИ №11 (анемия)",
            self.device_name,
            "direct_bilinear",
            self.registry.checkpoint_hashes["anemia"],
        )
        self.leukemia_model = KerasImageClassifier(
            self.tf,
            paths.leukemia_model,
            metadata["leukemia"],
            ("all", "hem"),
            "ИИ №12 (лейкемия)",
            self.device_name,
            "direct_bilinear",
            self.registry.checkpoint_hashes["leukemia"],
        )
        self.wbc_formula_model = KerasImageClassifier(
            self.tf,
            paths.wbc_formula_model,
            metadata["wbc_formula"],
            WBC_FORMULA_CLASSES,
            "ИИ №13 (лейкоцитарная формула)",
            self.device_name,
            "white_letterbox_lanczos",
            self.registry.checkpoint_hashes["wbc_formula"],
        )
        self.platelet_model = KerasPlateletAutoencoder(
            self.tf,
            paths.platelet_model,
            self.registry.platelet_threshold_payload,
            self.device_name,
            self.registry.checkpoint_hashes["platelets"],
        )
        LOGGER.info("Все 7 Keras-моделей загружены и прошли contract-check.")

    @staticmethod
    def _load_twin_registry(path: Path) -> dict[str, Any]:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise ModelInventoryError(
                f"Twin Brain Model Registry не найден: {resolved}. "
                "Запустите scripts/build_model_registry.py."
            )
        try:
            registry = load_json(resolved)
            require_valid_registry(
                registry,
                project_root=PROJECT_ROOT,
                verify_artifacts=True,
            )
        except ModelRegistryError as error:
            raise ModelInventoryError(f"Некорректный Model Registry: {error}") from error
        if registry.get("registry_sha256") != registry_sha256(registry):
            raise ModelInventoryError("Model Registry self-hash не совпадает.")
        if registry.get("decision_authority") != "twin_brain_consensus":
            raise ModelInventoryError(
                "Model Registry не разрешает Twin Brain consensus."
            )
        return registry

    def _validate_config(self) -> None:
        probability_values = {
            "detector_confidence": self.config.detector_confidence,
            "detector_iou": self.config.detector_iou,
            "canonical_match_iou": self.config.canonical_match_iou,
            "sickle_probability_threshold": self.config.sickle_probability_threshold,
            "oval_probability_threshold": self.config.oval_probability_threshold,
            "anemia_probability_threshold": self.config.anemia_probability_threshold,
            "leukemia_review_probability": self.config.leukemia_review_probability,
            "leukemia_red_probability": self.config.leukemia_red_probability,
            "leukemia_formula_gate_probability": self.config.leukemia_formula_gate_probability,
            "wbc_formula_min_confidence": self.config.wbc_formula_min_confidence,
        }
        invalid = {
            name: value
            for name, value in probability_values.items()
            if not 0.0 < value < 1.0
        }
        if invalid:
            raise KerasPipelineError(f"Пороги должны быть в (0,1): {invalid}")
        if self.config.leukemia_review_probability > self.config.leukemia_red_probability:
            raise KerasPipelineError("Leukemia review threshold не может быть выше Red.")
        if not math.isclose(
            self.config.leukemia_formula_gate_probability,
            self.config.leukemia_red_probability,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise KerasPipelineError(
                "Для логики «Red ALL-like либо WBC formula» leukemia formula gate "
                "должен точно совпадать с leukemia Red threshold."
            )
        if max(self.config.rbc_warning_percent, self.config.sickle_warning_percent) > self.config.rbc_critical_percent:
            raise KerasPipelineError("RBC warning percent не может быть выше critical.")
        percentage_values = (
            self.config.rbc_warning_percent,
            self.config.sickle_warning_percent,
            self.config.rbc_critical_percent,
            self.config.anemia_warning_percent,
            self.config.platelet_warning_percent,
        )
        if any(
            not math.isfinite(value) or value < 0 or value > 100
            for value in percentage_values
        ):
            raise KerasPipelineError("Процентные пороги должны быть в [0,100].")
        if self.config.batch_size < 1 or self.config.max_detections < 1:
            raise KerasPipelineError("batch_size и max_detections должны быть > 0.")
        if any(
            value < 0
            for value in (
                self.config.rbc_crop_padding,
                self.config.wbc_crop_padding,
                self.config.platelet_crop_padding,
            )
        ):
            raise KerasPipelineError("Crop padding не может быть отрицательным.")
        minimum_counts = (
            self.config.min_rbc_detections,
            self.config.min_wbc_detections,
            self.config.min_wbc_formula_cells,
            self.config.min_platelet_detections,
            self.config.min_anemia_patches,
        )
        if any(value < 0 for value in minimum_counts):
            raise KerasPipelineError("Минимальные adequacy counts не могут быть < 0.")
        if self.config.device not in ("cpu", "cuda:0", "gpu:0"):
            raise KerasPipelineError("device должен быть cpu, cuda:0 или gpu:0.")
        image_path = self.config.image_path.expanduser().resolve()
        if not image_path.is_file():
            raise ImageInputError(f"Снимок не найден: {image_path}")
        try:
            if image_path.stat().st_size <= 0:
                raise ImageInputError(f"Снимок пуст: {image_path}")
        except OSError as error:
            raise ImageInputError(f"Не удалось проверить снимок {image_path}: {error}") from error

    def _import_tensorflow(self) -> Any:
        if self.config.device == "cpu" and "tensorflow" not in sys.modules:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            return importlib.import_module("tensorflow")
        except (ImportError, OSError) as error:
            raise ModelInventoryError(
                "TensorFlow недоступен. Активируйте .venv-1 и установите совместимую "
                f"версию TensorFlow/Keras. Исходная ошибка: {error}"
            ) from error

    def _configure_device(self) -> tuple[str, dict[str, Any]]:
        tf = self.tf
        physical_gpus = list(tf.config.list_physical_devices("GPU"))
        requested = self.config.device
        if requested in ("cuda:0", "gpu:0"):
            if not physical_gpus:
                raise ModelInventoryError(
                    "Запрошен cuda:0, но TensorFlow не видит GPU. В native Windows "
                    "TensorFlow 2.11+ обычно выполняет этот стек на CPU; используйте "
                    "--device cpu либо WSL2 для GPU."
                )
            device_name = "/GPU:0"
        else:
            device_name = "/CPU:0"
            try:
                tf.config.set_visible_devices([], "GPU")
            except RuntimeError:
                LOGGER.warning(
                    "TensorFlow device context уже инициализирован; принудительно "
                    "используется tf.device('/CPU:0')."
                )
        runtime = {
            "tensorflow_version": str(tf.__version__),
            "keras_version": str(getattr(tf.keras, "__version__", "unknown")),
            "requested_device": requested,
            "selected_device": device_name,
            "physical_gpus": [str(device) for device in physical_gpus],
        }
        LOGGER.info("TensorFlow runtime: %s", runtime)
        return device_name, runtime

    @staticmethod
    def _base_cell_row(detection: Detection) -> dict[str, Any]:
        return {
            "cell_id": detection.cell_id,
            "yolo": {
                "type": detection.class_name,
                "class_id": detection.class_id,
                "type_index": detection.class_index,
                "confidence": detection.confidence,
                "bbox_xyxy": list(detection.bbox_xyxy),
            },
            "crop": {"readable": None, "error": None},
            "expert_predictions": {},
            "alerts": [],
            "final_status": "Pending",
        }

    def _make_work_items(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        row_lookup: Mapping[str, dict[str, Any]],
        padding: float,
    ) -> list[_CellWorkItem]:
        items: list[_CellWorkItem] = []
        for detection in detections:
            row = row_lookup[detection.cell_id]
            try:
                crop = _extract_crop(image, detection.bbox_xyxy, padding)
            except (ValueError, cv2.error) as error:
                crop = None
                row["crop"]["error"] = str(error)
            if crop is None or crop.size == 0:
                row["crop"]["readable"] = False
                row["crop"]["error"] = row["crop"]["error"] or "empty crop"
                row["alerts"].append("UNREADABLE_CROP")
                row["final_status"] = "Yellow"
            else:
                row["crop"].update(
                    {
                        "readable": True,
                        "width_px": int(crop.shape[1]),
                        "height_px": int(crop.shape[0]),
                    }
                )
            items.append(_CellWorkItem(detection=detection, crop=crop, row=row))
        return items

    def _build_anemia_grid(
        self,
        image: np.ndarray,
        rbc_detections: Sequence[Detection],
    ) -> list[dict[str, Any]]:
        patch_size = self.anemia_model.input_width
        if patch_size != self.anemia_model.input_height:
            raise ModelContractError("ИИ №11 должен принимать квадратные патчи.")
        if not rbc_detections:
            return []
        image_height, image_width = image.shape[:2]
        padded_height = int(math.ceil(image_height / patch_size) * patch_size)
        padded_width = int(math.ceil(image_width / patch_size) * patch_size)
        padded = np.full((padded_height, padded_width, 3), 255, dtype=np.uint8)
        padded[:image_height, :image_width] = image
        occupied: dict[tuple[int, int], list[str]] = {}
        for detection in rbc_detections:
            left, top, right, bottom = detection.bbox_xyxy
            centre_x = min(image_width - 1, max(0, (left + right) // 2))
            centre_y = min(image_height - 1, max(0, (top + bottom) // 2))
            key = (centre_y // patch_size, centre_x // patch_size)
            occupied.setdefault(key, []).append(detection.cell_id)
        patches: list[dict[str, Any]] = []
        for patch_index, ((row, column), cell_ids) in enumerate(
            sorted(occupied.items()), start=1
        ):
            x1 = column * patch_size
            y1 = row * patch_size
            patch = padded[y1 : y1 + patch_size, x1 : x1 + patch_size]
            if patch.size == 0:
                continue
            patches.append(
                {
                    "patch_id": f"ANEMIA_PATCH_{patch_index:04d}",
                    "bbox_xyxy": [
                        x1,
                        y1,
                        min(image_width, x1 + patch_size),
                        min(image_height, y1 + patch_size),
                    ],
                    "rbc_cell_ids": cell_ids,
                    "image": patch,
                }
            )
        return patches

    def _analyze_rbc(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        row_lookup: Mapping[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        items = self._make_work_items(
            image,
            detections,
            row_lookup,
            self.config.rbc_crop_padding,
        )
        readable = [item for item in items if item.crop is not None]
        crops = [item.crop for item in readable if item.crop is not None]
        sickle_predictions = self.sickle_model.predict(crops, self.config.batch_size)
        oval_predictions = self.oval_model.predict(crops, self.config.batch_size)
        for item, sickle, oval in zip(
            readable,
            sickle_predictions,
            oval_predictions,
            strict=True,
        ):
            sickle_probability = float(sickle["probabilities"]["sickle"])
            oval_probability = float(oval["probabilities"]["oval"])
            sickle_candidate = (
                sickle_probability >= self.config.sickle_probability_threshold
            )
            oval_candidate = oval_probability >= self.config.oval_probability_threshold
            item.row["expert_predictions"].update(
                {
                    "sickle_model_9": sickle
                    | {
                        "positive_class": "sickle",
                        "threshold": self.config.sickle_probability_threshold,
                        "candidate": sickle_candidate,
                    },
                    "oval_model_10": oval
                    | {
                        "positive_class": "oval",
                        "threshold": self.config.oval_probability_threshold,
                        "candidate": oval_candidate,
                    },
                }
            )
            if sickle_candidate:
                item.row["alerts"].append("SICKLE_LIKE_SIGNAL")
                item.row["final_status"] = "Red"
            elif oval_candidate:
                item.row["alerts"].append("OVAL_LIKE_SIGNAL")
                item.row["final_status"] = "Yellow"
            else:
                item.row["final_status"] = "Green"

        anemia_grid = self._build_anemia_grid(image, detections)
        anemia_predictions = self.anemia_model.predict(
            [patch["image"] for patch in anemia_grid], self.config.batch_size
        )
        anemia_rows: list[dict[str, Any]] = []
        for patch, prediction in zip(anemia_grid, anemia_predictions, strict=True):
            anemic_probability = float(prediction["probabilities"]["Anemic"])
            candidate = anemic_probability >= self.config.anemia_probability_threshold
            clean_patch = {key: value for key, value in patch.items() if key != "image"}
            clean_patch["prediction"] = prediction | {
                "positive_class": "Anemic",
                "threshold": self.config.anemia_probability_threshold,
                "candidate": candidate,
            }
            anemia_rows.append(clean_patch)
            for cell_id in patch["rbc_cell_ids"]:
                cell_row = row_lookup[cell_id]
                cell_row["expert_predictions"]["anemia_model_11"] = {
                    "patch_id": patch["patch_id"],
                    **clean_patch["prediction"],
                }
                if candidate and cell_row["final_status"] != "Red":
                    cell_row["alerts"].append("ANEMIC_PATCH_SIGNAL")
                    cell_row["final_status"] = "Yellow"

        shape_readable_rows = [
            item.row
            for item in readable
            if "sickle_model_9" in item.row["expert_predictions"]
        ]
        sickle_count = sum(
            bool(row["expert_predictions"]["sickle_model_9"]["candidate"])
            for row in shape_readable_rows
        )
        oval_count = sum(
            bool(row["expert_predictions"]["oval_model_10"]["candidate"])
            for row in shape_readable_rows
        )
        union_count = sum(
            bool(row["expert_predictions"]["sickle_model_9"]["candidate"])
            or bool(row["expert_predictions"]["oval_model_10"]["candidate"])
            for row in shape_readable_rows
        )
        rbc_sizes = [
            max(d.bbox_xyxy[2] - d.bbox_xyxy[0], d.bbox_xyxy[3] - d.bbox_xyxy[1]) for d in detections
        ]
        rbc_summary = {
            "detected_count": len(detections),
            "median_rbc_px": float(np.median(rbc_sizes)) if rbc_sizes else None,
            "readable_crop_count": len(readable),
            "unreadable_crop_count": len(detections) - len(readable),
            "sickle_candidate_count": sickle_count,
            "sickle_candidate_percent": _percentage(sickle_count, len(readable)),
            "oval_candidate_count": oval_count,
            "oval_candidate_percent": _percentage(oval_count, len(readable)),
            "shape_anomaly_union_count": union_count,
            "shape_anomaly_union_percent": _percentage(union_count, len(readable)),
        }
        anemia_count = sum(
            bool(row["prediction"]["candidate"]) for row in anemia_rows
        )
        anemia_summary = {
            "patch_size": self.anemia_model.input_width,
            "selection_rule": (
                "Non-overlapping checkpoint-native grid; retain patches containing "
                "at least one YOLO RBC centre; white-pad right/bottom."
            ),
            "selected_patch_count": len(anemia_rows),
            "anemic_candidate_count": anemia_count,
            "anemic_candidate_percent": _percentage(anemia_count, len(anemia_rows)),
            "mean_anemic_probability": (
                float(
                    np.mean(
                        [
                            row["prediction"]["probabilities"]["Anemic"]
                            for row in anemia_rows
                        ]
                    )
                )
                if anemia_rows
                else None
            ),
            "patches": anemia_rows,
        }
        return rbc_summary, anemia_summary

    def _analyze_wbc(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        row_lookup: Mapping[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        items = self._make_work_items(
            image,
            detections,
            row_lookup,
            self.config.wbc_crop_padding,
        )
        readable = [item for item in items if item.crop is not None]
        crops = [item.crop for item in readable if item.crop is not None]
        leukemia_predictions = self.leukemia_model.predict(
            crops, self.config.batch_size
        )
        formula_items: list[_CellWorkItem] = []
        for item, prediction in zip(readable, leukemia_predictions, strict=True):
            all_probability = float(prediction["probabilities"]["all"])
            red_candidate = all_probability >= self.config.leukemia_red_probability
            review_candidate = (
                self.config.leukemia_review_probability
                <= all_probability
                < self.config.leukemia_red_probability
            )
            eligible = all_probability < self.config.leukemia_formula_gate_probability
            leukemia_payload = prediction | {
                "positive_class": "all",
                "review_threshold": self.config.leukemia_review_probability,
                "red_threshold": self.config.leukemia_red_probability,
                "review_candidate": review_candidate,
                "red_candidate": red_candidate,
                "eligible_for_wbc_formula": eligible,
            }
            item.row["expert_predictions"]["leukemia_model_12"] = leukemia_payload
            if red_candidate:
                item.row["alerts"].append("ALL_LIKE_CRITICAL_SIGNAL")
                item.row["final_status"] = "Red"
            elif review_candidate:
                item.row["alerts"].append("ALL_LIKE_REVIEW_SIGNAL")
                item.row["final_status"] = "Yellow"
            else:
                item.row["final_status"] = "Green"
            if eligible:
                formula_items.append(item)
            else:
                item.row["expert_predictions"]["wbc_formula_model_13"] = {
                    "status": "excluded_all_like",
                    "gate_threshold": self.config.leukemia_formula_gate_probability,
                }

        formula_predictions = self.wbc_formula_model.predict(
            [item.crop for item in formula_items if item.crop is not None],
            self.config.batch_size,
        )
        accepted_counts = {name: 0 for name in WBC_FORMULA_CLASSES}
        low_confidence_count = 0
        for item, prediction in zip(
            formula_items, formula_predictions, strict=True
        ):
            confidence = float(prediction["predicted_probability"])
            accepted = confidence >= self.config.wbc_formula_min_confidence
            accepted_class = str(prediction["predicted_class"]) if accepted else None
            formula_payload = prediction | {
                "status": "classified" if accepted else "unclassified_low_confidence",
                "minimum_confidence": self.config.wbc_formula_min_confidence,
                "accepted_class": accepted_class,
            }
            item.row["expert_predictions"]["wbc_formula_model_13"] = formula_payload
            if accepted_class is not None:
                accepted_counts[accepted_class] += 1
            else:
                low_confidence_count += 1
                item.row["alerts"].append("WBC_FORMULA_LOW_CONFIDENCE")
                if item.row["final_status"] != "Red":
                    item.row["final_status"] = "Yellow"

        red_count = sum(
            bool(item.row["expert_predictions"]["leukemia_model_12"]["red_candidate"])
            for item in readable
        )
        review_count = sum(
            bool(
                item.row["expert_predictions"]["leukemia_model_12"][
                    "review_candidate"
                ]
            )
            for item in readable
        )
        excluded_count = len(readable) - len(formula_items)
        classified_count = sum(accepted_counts.values())
        leukemia_summary = {
            "detected_wbc_count": len(detections),
            "readable_wbc_count": len(readable),
            "unreadable_crop_count": len(detections) - len(readable),
            "review_candidate_count": review_count,
            "red_candidate_count": red_count,
            "max_all_probability": (
                max(
                    float(
                        item.row["expert_predictions"]["leukemia_model_12"][
                            "probabilities"
                        ]["all"]
                    )
                    for item in readable
                )
                if readable
                else None
            ),
        }
        formula_summary = {
            "classes": list(WBC_FORMULA_CLASSES),
            "leukemia_gate_probability_threshold": self.config.leukemia_formula_gate_probability,
            "minimum_classification_confidence": self.config.wbc_formula_min_confidence,
            "detected_wbc_count": len(detections),
            "blast_gate_excluded_count": excluded_count,
            "eligible_non_blast_count": len(formula_items),
            "classified_count": classified_count,
            "low_confidence_unclassified_count": low_confidence_count,
            "unreadable_formula_crop_count": len(detections) - len(readable),
            "coverage_percent": _percentage(classified_count, len(formula_items)),
            "class_counts": accepted_counts,
            "class_percentages": {
                name: _percentage(accepted_counts[name], classified_count)
                for name in WBC_FORMULA_CLASSES
            },
            "denominator_definition": (
                "Readable YOLO WBC crops below the ALL-like gate and above the "
                "formula confidence threshold."
            ),
        }
        return leukemia_summary, formula_summary

    def _analyze_platelets(
        self,
        image: np.ndarray,
        detections: Sequence[Detection],
        row_lookup: Mapping[str, dict[str, Any]],
    ) -> dict[str, Any]:
        items = self._make_work_items(
            image,
            detections,
            row_lookup,
            self.config.platelet_crop_padding,
        )
        readable = [item for item in items if item.crop is not None]
        scores = self.platelet_model.score(
            [item.crop for item in readable if item.crop is not None],
            self.config.batch_size,
        )
        anomaly_count = 0
        for item, score in zip(readable, scores, strict=True):
            candidate = score > self.platelet_model.threshold
            item.row["expert_predictions"]["platelet_autoencoder_14"] = {
                "reconstruction_mse": score,
                "threshold": self.platelet_model.threshold,
                "higher_is_more_outlying": True,
                "anomaly_candidate": candidate,
                "interpretation": "outlier score, not anomaly probability",
            }
            if candidate:
                anomaly_count += 1
                item.row["alerts"].append("PLATELET_RECONSTRUCTION_OUTLIER")
                item.row["final_status"] = "Yellow"
            else:
                item.row["final_status"] = "Green"
        image_area_megapixels = image.shape[0] * image.shape[1] / 1_000_000.0
        return {
            "detected_count": len(detections),
            "readable_crop_count": len(readable),
            "unreadable_crop_count": len(detections) - len(readable),
            "density_per_megapixel": (
                len(detections) / image_area_megapixels
                if image_area_megapixels > 0
                else None
            ),
            "density_definition": (
                "YOLO Platelets detections per image megapixel; not PLT/µL."
            ),
            "reconstruction_mse_threshold": self.platelet_model.threshold,
            "anomaly_candidate_count": anomaly_count,
            "anomaly_candidate_percent": _percentage(anomaly_count, len(readable)),
        }

    def _build_summary(
        self,
        detector_counts: Mapping[str, int],
        cells: Sequence[dict[str, Any]],
        rbc: Mapping[str, Any],
        anemia: Mapping[str, Any],
        leukemia: Mapping[str, Any],
        formula: Mapping[str, Any],
        platelets: Mapping[str, Any],
    ) -> dict[str, Any]:
        reasons: list[dict[str, str]] = []
        status_rank = 0  # 0 Green, 1 Yellow, 2 Red

        def add_reason(code: str, severity: str, message: str) -> None:
            nonlocal status_rank
            reasons.append({"code": code, "severity": severity, "message_ru": message})
            status_rank = max(status_rank, 2 if severity == "Red" else 1)

        if int(leukemia["red_candidate_count"]) > 0:
            add_reason(
                "ALL_LIKE_CELL",
                "Red",
                "Обнаружен критический ALL-подобный модельный сигнал в WBC-кропе; "
                "требуется срочная ручная проверка специалистом.",
            )
        elif int(leukemia["review_candidate_count"]) > 0:
            add_reason(
                "ALL_LIKE_REVIEW",
                "Yellow",
                "Есть ALL-подобный модельный сигнал в диапазоне ручной проверки.",
            )
        sickle_percent = rbc.get("sickle_candidate_percent")
        oval_percent = rbc.get("oval_candidate_percent")
        critical_shape_modules = [
            name
            for name, value in (("sickle", sickle_percent), ("oval", oval_percent))
            if value is not None and value >= self.config.rbc_critical_percent
        ]
        warning_shape_modules = [
            name
            for name, value, line in (
                ("sickle", sickle_percent, self.config.sickle_warning_percent),
                ("oval", oval_percent, self.config.rbc_warning_percent),
            )
            if value is not None and value >= line
        ]
        if critical_shape_modules:
            add_reason(
                "HIGH_RBC_SHAPE_SIGNAL",
                "Red",
                "Критический исследовательский порог отдельно превышен для RBC "
                "модулей: " + ", ".join(critical_shape_modules) + ".",
            )
        elif warning_shape_modules:
            add_reason(
                "RBC_SHAPE_REVIEW",
                "Yellow",
                "Порог ручной проверки отдельно превышен для RBC модулей: "
                + ", ".join(warning_shape_modules)
                + ".",
            )
        elif (
            int(rbc.get("sickle_candidate_count", 0)) > 0
            or int(rbc.get("oval_candidate_count", 0)) > 0
        ):
            add_reason(
                "ISOLATED_RBC_SHAPE_SIGNAL",
                "Yellow",
                "Есть единичный сигнал аномальной формы RBC ниже глобального порога.",
            )

        anemia_percent = anemia.get("anemic_candidate_percent")
        if (
            anemia_percent is not None
            and anemia_percent >= self.config.anemia_warning_percent
        ):
            add_reason(
                "ANEMIA_PATCH_REVIEW",
                "Yellow",
                "Доля Anemic-подобных патчей превышает порог ручной проверки.",
            )
        platelet_percent = platelets.get("anomaly_candidate_percent")
        if (
            platelet_percent is not None
            and platelet_percent >= self.config.platelet_warning_percent
        ):
            add_reason(
                "PLATELET_OUTLIER_REVIEW",
                "Yellow",
                "Повышена доля тромбоцитарных reconstruction-outlier сигналов.",
            )

        adequacy = {
            "rbc": int(rbc["readable_crop_count"]) >= self.config.min_rbc_detections,
            "wbc": int(leukemia["readable_wbc_count"])
            >= self.config.min_wbc_detections,
            "wbc_formula": int(formula["classified_count"])
            >= self.config.min_wbc_formula_cells,
            "platelets": int(platelets["readable_crop_count"])
            >= self.config.min_platelet_detections,
            "anemia_patches": int(anemia["selected_patch_count"])
            >= self.config.min_anemia_patches,
        }
        inadequate = [name for name, adequate in adequacy.items() if not adequate]
        if inadequate:
            add_reason(
                "INSUFFICIENT_EVIDENCE",
                "Yellow",
                "Недостаточно объектов для надёжной агрегации модулей: "
                + ", ".join(inadequate),
            )
        unreadable_count = sum(
            row.get("crop", {}).get("readable") is False for row in cells
        )
        if unreadable_count:
            add_reason(
                "UNREADABLE_CROPS",
                "Yellow",
                f"Пропущены нечитаемые кропы: {unreadable_count}.",
            )
        cell_level_review_count = sum(
            str(row.get("final_status")) in ("Yellow", "Red") for row in cells
        )
        if status_rank == 0 and cell_level_review_count:
            add_reason(
                "CELL_LEVEL_REVIEW_SIGNAL",
                "Yellow",
                "Есть отдельные клеточные модельные сигналы для ручной проверки, "
                "хотя агрегированные процентные пороги не превышены.",
            )

        status = ("Green", "Yellow", "Red")[status_rank]
        status_ru = {
            "Green": "Зелёный — критические модельные пороги не превышены",
            "Yellow": "Жёлтый — требуется ручная проверка",
            "Red": "Красный — критический модельный сигнал",
        }[status]
        if not reasons:
            reasons.append(
                {
                    "code": "NO_CONFIGURED_ALERTS",
                    "severity": "Green",
                    "message_ru": (
                        "Настроенные исследовательские пороги не превышены; это не "
                        "исключает заболевание."
                    ),
                }
            )
        formula_ru = {
            WBC_FORMULA_RU[name]: formula["class_percentages"][name]
            for name in WBC_FORMULA_CLASSES
        }
        return {
            "status": status,
            "status_ru": status_ru,
            "research_only": True,
            "detected_cells": {
                "total": sum(int(value) for value in detector_counts.values()),
                **{name: int(detector_counts.get(name, 0)) for name in DETECTOR_CLASSES},
            },
            "rbc_shape": dict(rbc),
            "anemia_patches": dict(anemia),
            "wbc_leukemia": dict(leukemia),
            "wbc_formula": dict(formula) | {"percentages_ru": formula_ru},
            "platelets": dict(platelets),
            "adequacy": adequacy,
            "reasons": reasons,
            "clinical_conclusion": (
                "Автоматизированная исследовательская сводка. Не является диагнозом; "
                "все Yellow/Red сигналы требуют проверки врачом и стандартными "
                "лабораторными методами."
            ),
        }

    def _model_metadata(self) -> dict[str, Any]:
        detector_metadata = self.detector.report_metadata()
        detector_metadata["verified_file_inventory"] = (
            self.registry.detector_inventory_verified
        )
        metadata = {
            "detector_8": detector_metadata,
            "sickle_9": self.sickle_model.report_metadata(9),
            "oval_10": self.oval_model.report_metadata(10),
            "anemia_11": self.anemia_model.report_metadata(11),
            "leukemia_12": self.leukemia_model.report_metadata(12),
            "wbc_formula_13": self.wbc_formula_model.report_metadata(13),
            "platelet_autoencoder_14": self.platelet_model.report_metadata(),
        }
        for role_name, model in metadata.items():
            artifact_path = Path(str(model["path"])).resolve()
            digest = sha256_artifact(artifact_path)
            try:
                identity = registered_model_identity(
                    self.twin_registry,
                    digest,
                    execution_role="production",
                )
            except ModelRegistryError as error:
                raise ModelInventoryError(
                    f"Keras-модель {role_name!r} не зарегистрирована: {error}"
                ) from error
            if identity.get("brain_id") != "keras_brain":
                raise ModelInventoryError(
                    f"Registry identity {role_name!r} не относится к keras_brain."
                )
            model["sha256"] = digest
            model.update(identity)
        return metadata

    @staticmethod
    def _safe_output_stem(image_path: Path) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9А-Яа-я_-]+", "_", image_path.stem).strip("_")
        return cleaned[:80] or "smear"

    @staticmethod
    def _draw_annotations(
        image: np.ndarray,
        detections: Sequence[Detection],
        row_lookup: Mapping[str, dict[str, Any]],
    ) -> np.ndarray:
        annotated = image.copy()
        colors = {
            "Green": (30, 180, 30),
            "Yellow": (0, 200, 255),
            "Red": (20, 20, 230),
            "Pending": (180, 180, 180),
        }
        for detection in detections:
            row = row_lookup[detection.cell_id]
            color = colors.get(str(row["final_status"]), (180, 180, 180))
            left, top, right, bottom = detection.bbox_xyxy
            cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
            label = f"{detection.cell_id} {detection.class_name}"
            font_scale = 0.43
            thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            label_top = max(0, top - text_height - baseline - 4)
            cv2.rectangle(
                annotated,
                (left, label_top),
                (min(annotated.shape[1] - 1, left + text_width + 5), top),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (left + 2, max(text_height + 1, top - baseline - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
        return annotated

    @staticmethod
    def _summary_text(report: Mapping[str, Any]) -> str:
        summary = report["summary"]
        formula = summary["wbc_formula"]
        lines = [
            "HemoScan AI — Keras Supervisor (research only)",
            "=" * 54,
            f"Статус: {summary['status_ru']}",
            "",
            "Обнаружено YOLO:",
            f"  RBC: {summary['detected_cells']['RBC']}",
            f"  WBC: {summary['detected_cells']['WBC']}",
            f"  Platelets: {summary['detected_cells']['Platelets']}",
            "",
            "Лейкоцитарная формула (модельная оценка):",
        ]
        for class_name in WBC_FORMULA_CLASSES:
            value = formula["class_percentages"][class_name]
            rendered = "н/д" if value is None else f"{value:.1f}%"
            lines.append(f"  {WBC_FORMULA_RU[class_name]}: {rendered}")
        lines.extend(["", "Причины статуса:"])
        for reason in summary["reasons"]:
            lines.append(f"  [{reason['severity']}] {reason['message_ru']}")
        lines.extend(
            [
                "",
                "Важно: результат не является диагнозом и требует проверки врачом.",
            ]
        )
        return "\n".join(lines) + "\n"

    def run(
        self,
        *,
        canonical_detections: Sequence[Detection] | None = None,
    ) -> PipelineResult:
        """Run all seven models and atomically write the JSON report.

        In Twin Brain mode, ``canonical_detections`` contains the registered
        PyTorch detector boxes. Keras YOLO still runs for parity evidence.
        Experts #9-#14 receive every PyTorch canonical box plus any Keras-native
        detection not represented by a same-class canonical match.
        """

        image_path = self.config.image_path.expanduser().resolve()
        if not image_path.is_file():
            raise ImageInputError(f"Снимок не найден: {image_path}")
        image = _imread_unicode(image_path)
        if image is None or image.size == 0:
            raise ImageInputError(f"OpenCV не смог декодировать снимок: {image_path}")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ImageInputError(
                f"Ожидалось цветное BGR-изображение HxWx3, получено {image.shape}."
            )

        LOGGER.info("Шаг 2/5: детекция и NMS на полном снимке %s...", image_path)
        native_detections = self.detector.detect(image)
        native_detector_counts = Counter(
            detection.class_name for detection in native_detections
        )
        if canonical_detections is None:
            detections = native_detections
            routing_source = "keras_native_detector"
            native_only_mapping: dict[str, str] = {}
            canonical_count = 0
        else:
            for detection in canonical_detections:
                if detection.class_name not in DETECTOR_CLASSES:
                    raise InferenceError(
                        f"Некорректный canonical class: {detection.class_name}"
                    )
            detections, native_only_mapping = _merge_canonical_and_native_only(
                canonical_detections,
                native_detections,
                minimum_iou=self.config.canonical_match_iou,
            )
            canonical_count = len(canonical_detections)
            routing_source = "pytorch_canonical_plus_keras_native_only"
        detector_counts = Counter(detection.class_name for detection in detections)
        LOGGER.info(
            "Keras YOLO parity: всего %d (RBC=%d, WBC=%d, Platelets=%d); "
            "expert routing=%s, объектов=%d.",
            len(native_detections),
            native_detector_counts["RBC"],
            native_detector_counts["WBC"],
            native_detector_counts["Platelets"],
            routing_source,
            len(detections),
        )
        cells_analysis = [self._base_cell_row(detection) for detection in detections]
        for row in cells_analysis:
            cell_id = str(row["cell_id"])
            if cell_id in native_only_mapping:
                row["yolo"]["routing_source"] = "keras_native_only"
                row["yolo"]["native_cell_id"] = native_only_mapping[cell_id]
            else:
                row["yolo"]["routing_source"] = (
                    "keras_native_detector"
                    if canonical_detections is None
                    else "pytorch_canonical_detector"
                )
        row_lookup = {row["cell_id"]: row for row in cells_analysis}
        by_class = {
            class_name: [
                detection
                for detection in detections
                if detection.class_name == class_name
            ]
            for class_name in DETECTOR_CLASSES
        }

        LOGGER.info("Шаг 3/5: детальный опрос Keras-экспертов №9–№14...")
        rbc_summary, anemia_summary = self._analyze_rbc(
            image, by_class["RBC"], row_lookup
        )
        leukemia_summary, formula_summary = self._analyze_wbc(
            image, by_class["WBC"], row_lookup
        )
        platelet_summary = self._analyze_platelets(
            image, by_class["Platelets"], row_lookup
        )
        for row in cells_analysis:
            if row["final_status"] == "Pending":
                row["final_status"] = "Yellow"
                row["alerts"].append("NO_EXPERT_RESULT")

        LOGGER.info("Шаг 4/5: агрегация WBC-формулы и клинических сигналов...")
        summary = self._build_summary(
            detector_counts,
            cells_analysis,
            rbc_summary,
            anemia_summary,
            leukemia_summary,
            formula_summary,
            platelet_summary,
        )
        summary["status_scope"] = "keras_brain_provisional"
        created_at = datetime.now(timezone.utc)
        timestamp = created_at.strftime("%Y%m%dT%H%M%S_%fZ")
        output_root = self.config.output_root.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        stem = self._safe_output_stem(image_path)
        report_path = output_root / f"{stem}_{timestamp}.json"
        summary_path = output_root / f"{stem}_{timestamp}_summary.txt"
        annotated_path = (
            output_root / f"{stem}_{timestamp}_annotated.jpg"
            if self.config.save_annotated_image
            else None
        )
        limitations = [
            "Research-only decision support; no output confirms or excludes disease.",
            "Checkpoint probabilities are not clinically calibrated for arbitrary microscopes or stains.",
            "Sickle/oval training domains differ from deployment YOLO crops and can contain domain shortcuts.",
            "AneRBC patch model internal test macro-F1 is limited and deployment tiles have domain shift.",
            "C-NMC ALL-like probability is not proof of a blast or leukemia.",
            "WBC formula is closed-set and percentages from one image are not a clinical CBC differential.",
            "Platelet MSE threshold was calibrated on only 38 reference validation crops and is not an aggregation probability.",
            "Platelet density per megapixel is not platelet concentration per microlitre.",
            "Green only means configured model thresholds were not exceeded; it never rules out disease.",
        ]
        report: dict[str, Any] = {
            "metadata": {
                "schema_version": "2.0.0",
                "created_at_utc": created_at.isoformat(),
                "system": "HemoScan AI KerasSupervisorPipeline",
                "research_only": True,
                "governance": {
                    "decision_authority": "twin_brain_consensus",
                    "brain_id": "keras_brain",
                    "report_role": "twin_brain_input",
                    "standalone_status_is_final": False,
                    "model_registry_path": str(
                        self.config.model_registry_path.expanduser().resolve()
                    ),
                    "model_registry_sha256": self.twin_registry[
                        "registry_sha256"
                    ],
                },
                "input": {
                    "path": str(image_path),
                    "sha256": _sha256_file(image_path),
                    "width_px": int(image.shape[1]),
                    "height_px": int(image.shape[0]),
                },
                "runtime": self.runtime,
                "models": self._model_metadata(),
                "thresholds": {
                    "detector_confidence": self.config.detector_confidence,
                    "detector_iou": self.config.detector_iou,
                    "sickle_probability": self.config.sickle_probability_threshold,
                    "oval_probability": self.config.oval_probability_threshold,
                    "anemia_probability": self.config.anemia_probability_threshold,
                    "leukemia_review_probability": self.config.leukemia_review_probability,
                    "leukemia_red_probability": self.config.leukemia_red_probability,
                    "leukemia_formula_gate_probability": self.config.leukemia_formula_gate_probability,
                    "wbc_formula_min_confidence": self.config.wbc_formula_min_confidence,
                    "platelet_reconstruction_mse": self.platelet_model.threshold,
                    "rbc_warning_percent": self.config.rbc_warning_percent,
                    "sickle_warning_percent": self.config.sickle_warning_percent,
                    "rbc_critical_percent": self.config.rbc_critical_percent,
                    "anemia_warning_percent": self.config.anemia_warning_percent,
                    "platelet_warning_percent": self.config.platelet_warning_percent,
                    "min_rbc_detections": self.config.min_rbc_detections,
                    "min_wbc_detections": self.config.min_wbc_detections,
                    "min_wbc_formula_cells": self.config.min_wbc_formula_cells,
                    "min_platelet_detections": self.config.min_platelet_detections,
                    "min_anemia_patches": self.config.min_anemia_patches,
                },
                "preprocessing_contract": {
                    "policy": "strict checkpoint-native preprocessing",
                    "classifiers_9_to_13": (
                        "fixed 128x128 RGB float32 [0,255]; preprocessing embedded "
                        "inside current trained models"
                    ),
                    "detector_8": "640x640 RGB float32 [0,1] letterbox",
                    "platelet_autoencoder_14": "64x64 RGB float32 [0,1]",
                    "safety_note": (
                        "A generic 224x224/[0,1] classifier transform is deliberately "
                        "not used because it contradicts the trained checkpoint metadata."
                    ),
                },
                "artifacts": {
                    "report_json": str(report_path),
                    "summary_txt": str(summary_path),
                    "annotated_image": str(annotated_path) if annotated_path else None,
                },
                "limitations": limitations,
            },
            "cells_analysis": cells_analysis,
            "native_detector": {
                "brain_id": "keras_brain",
                "relationship_to_pytorch_detector": (
                    "derived_saved_model_export_of_pytorch_yolo"
                ),
                "counts": {
                    name: int(native_detector_counts.get(name, 0))
                    for name in DETECTOR_CLASSES
                },
                "total_detections": len(native_detections),
                "cells": [
                    {
                        "cell_id": detection.cell_id,
                        "class_name": detection.class_name,
                        "confidence": detection.confidence,
                        "bbox_xyxy": list(detection.bbox_xyxy),
                    }
                    for detection in native_detections
                ],
            },
            "expert_routing": {
                "source": routing_source,
                "analyzed_cell_count": len(detections),
                "pytorch_canonical_cell_count": canonical_count,
                "keras_native_only_cell_count": len(native_only_mapping),
                "canonical_match_iou": self.config.canonical_match_iou,
                "pytorch_canonical_cells_share_exact_bboxes": (
                    canonical_detections is not None
                ),
                "same_bboxes_as_pytorch_experts": (
                    canonical_detections is not None
                    and not native_only_mapping
                ),
            },
            "summary": summary,
        }
        report["analysis_fingerprint_sha256"] = analysis_fingerprint(report)
        report_contract_errors = validate_keras_brain_report(report)
        if report_contract_errors:
            raise KerasPipelineError(
                "Keras brain report contract failed:\n- "
                + "\n- ".join(report_contract_errors)
            )

        LOGGER.info("Шаг 5/5: атомарное сохранение JSON-отчёта...")
        _atomic_write_text(summary_path, self._summary_text(report))
        if annotated_path is not None:
            annotated = self._draw_annotations(image, detections, row_lookup)
            if not _imwrite_jpeg(annotated_path, annotated):
                raise KerasPipelineError(
                    f"Не удалось сохранить размеченный снимок: {annotated_path}"
                )
        # Publish the authoritative JSON last so it never points to artifacts
        # that failed to materialize.
        _atomic_write_json(report_path, report)
        LOGGER.info("Финальный статус: %s", summary["status_ru"])
        LOGGER.info("JSON-отчёт: %s", report_path)
        return PipelineResult(
            report=report,
            report_path=report_path,
            summary_path=summary_path,
            annotated_image_path=annotated_path,
        )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the object-oriented HemoScan TensorFlow/Keras supervisor over "
            "one full blood-smear image."
        )
    )
    parser.add_argument("image", type=Path, help="Путь к полному снимку мазка.")
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument(
        "--model-registry",
        type=Path,
        default=DEFAULT_MODEL_REGISTRY,
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda:0", "gpu:0"), default="cpu")
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.70,
        help="Class-aware NMS IoU; 0.70 mirrors the Ultralytics baseline default.",
    )
    parser.add_argument(
        "--canonical-match-iou",
        type=float,
        default=0.50,
        help="Same-class IoU used to retain Keras-native-only Twin Brain cells.",
    )
    parser.add_argument("--max-detections", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sickle-threshold", type=float, default=0.50)
    parser.add_argument("--oval-threshold", type=float, default=0.50)
    parser.add_argument("--anemia-threshold", type=float, default=0.50)
    parser.add_argument("--leukemia-review-threshold", type=float, default=0.50)
    parser.add_argument("--leukemia-red-threshold", type=float, default=0.50)
    parser.add_argument("--leukemia-formula-gate", type=float, default=0.50)
    parser.add_argument("--wbc-formula-confidence", type=float, default=0.50)
    parser.add_argument(
        "--no-annotated-image",
        action="store_true",
        help="Не сохранять изображение с рамками и ID клеток.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> KerasPipelineConfig:
    return KerasPipelineConfig(
        image_path=args.image,
        model_root=args.model_root,
        model_registry_path=args.model_registry,
        output_root=args.output_root,
        device=args.device,
        detector_confidence=args.detector_confidence,
        detector_iou=args.nms_iou,
        canonical_match_iou=args.canonical_match_iou,
        max_detections=args.max_detections,
        batch_size=args.batch_size,
        sickle_probability_threshold=args.sickle_threshold,
        oval_probability_threshold=args.oval_threshold,
        anemia_probability_threshold=args.anemia_threshold,
        leukemia_review_probability=args.leukemia_review_threshold,
        leukemia_red_probability=args.leukemia_red_threshold,
        leukemia_formula_gate_probability=args.leukemia_formula_gate,
        wbc_formula_min_confidence=args.wbc_formula_confidence,
        save_annotated_image=not args.no_annotated_image,
    )


def main() -> int:
    args = build_argument_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        pipeline = KerasSupervisorPipeline(config_from_args(args))
        result = pipeline.run()
    except KerasPipelineError as error:
        LOGGER.error("Keras Supervisor остановлен: %s", error)
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("Анализ прерван пользователем.")
        return 130
    except Exception:
        LOGGER.exception("Непредвиденная ошибка Keras Supervisor.")
        return 3
    print(f"Финальный статус: {result.report['summary']['status_ru']}")
    print(f"JSON: {result.report_path}")
    print(f"Summary: {result.summary_path}")
    if result.annotated_image_path is not None:
        print(f"Annotated: {result.annotated_image_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
