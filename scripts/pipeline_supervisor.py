"""HemoScan AI research supervisor combining all analytical checkpoints.

The supervisor is an auditable rule-based decision-support layer. It does not
replace a clinician and does not convert model outputs into confirmed medical
diagnoses. Every per-cell probability, threshold, adequacy flag and limitation
is preserved in the JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from ultralytics import YOLO

from hemoscan.inference_contracts import (
    InferenceContractError,
    analysis_fingerprint,
    clip_bbox,
    decode_image,
    platelet_is_outlier,
    validate_class_mapping,
    validate_pytorch_brain_report,
    validate_probabilities,
)
from hemoscan.model_registry import (
    ModelRegistryError,
    load_json,
    registered_model_identity,
    registry_sha256,
    require_valid_registry,
)

try:
    from .train_platelets_nn import PlateletAutoencoder
except ImportError:  # Direct execution: python scripts/pipeline_supervisor.py
    from train_platelets_nn import PlateletAutoencoder


DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports" / "final_diagnostics"
MODEL_ROOT = PROJECT_ROOT / "models" / "checkpoints"
MODEL_REGISTRY_PATH = PROJECT_ROOT / "configs" / "model_registry.json"

DETECTOR_CANDIDATES = (
    MODEL_ROOT / "bccd_yolov8n_baseline" / "weights" / "best.pt",
)
SICKLE_CANDIDATES = (
    MODEL_ROOT / "1 (Детектор серповидных клеток)" / "best.pt",
    MODEL_ROOT / "Нейросеть №1 (Детектор серповидных клеток)" / "best.pt",
    MODEL_ROOT / "rbc_shape_mobilenetv3_small_normal_sickle_archive_20260713" / "best.pt",
)
OVAL_CANDIDATES = (
    MODEL_ROOT / "2 (Детектор шаров и овалов)" / "best.pt",
    MODEL_ROOT / "Нейросеть №2 (Детектор шаров и овалов)" / "best.pt",
    MODEL_ROOT / "rbc_shape_mobilenetv3_small" / "best.pt",
)
ANEMIA_CANDIDATES = (
    MODEL_ROOT / "3anemia_mobilenetv3" / "best.pt",
    MODEL_ROOT / "anemia_mobilenetv3" / "best.pt",
)
LEUKEMIA_CANDIDATES = (
    MODEL_ROOT / "4 leukemia_mobilenetv3" / "best.pt",
    MODEL_ROOT / "leukemia_mobilenetv3" / "best.pt",
)
WBC_FORMULA_CANDIDATES = (
    MODEL_ROOT / "5 wbc_formula_mobilenetv3" / "best.pt",
)
PLATELET_CANDIDATES = (
    MODEL_ROOT / "6 platelets_nn" / "best.pt",
    MODEL_ROOT / "platelets_nn" / "best.pt",
)

EXPECTED_DETECTOR_CLASS_NAMES = ("RBC", "WBC", "Platelets")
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
WBC_FORMULA_ABBREVIATIONS = {
    "Basophil": "Bas",
    "Eosinophil": "Eos",
    "Lymphocyte": "Lym",
    "Monocyte": "Mon",
    "Neutrophil": "Neu",
}


@dataclass
class PipelineConfig:
    image_path: Path
    output_root: Path = DEFAULT_OUTPUT_ROOT
    run_name: str | None = None
    device: str = "cuda:0"
    detector_path: Path | None = None
    sickle_path: Path | None = None
    oval_path: Path | None = None
    anemia_path: Path | None = None
    leukemia_path: Path | None = None
    wbc_formula_path: Path | None = None
    platelets_path: Path | None = None
    detector_confidence: float = 0.25
    batch_size: int = 64
    rbc_crop_padding: float = 0.08
    wbc_crop_padding: float = 0.08
    platelet_crop_padding: float = 0.25
    sickle_probability_threshold: float = 0.50
    oval_probability_threshold: float = 0.50
    anemia_patch_probability_threshold: float = 0.50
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
    anemia_critical_percent: float = 80.0
    platelet_warning_percent: float = 10.0
    platelet_critical_percent: float = 50.0
    min_rbc_detections: int = 5
    # Scale probe (audit D09): the detector learned red cells of about 64 px and
    # misses smaller ones. A second pass on the frame at 2x that finds many more
    # red cells means cells were missed at 1x: the frame is at too small a scale.
    scale_probe_ratio: float = 1.5
    scale_probe_min_extra: int = 10
    min_wbc_detections: int = 1
    min_wbc_formula_cells: int = 5
    min_platelet_detections: int = 3
    min_anemia_patches: int = 4
    overwrite: bool = False


@dataclass
class Detection:
    cell_id: str
    class_name: str
    detector_confidence: float
    bbox_xyxy: tuple[int, int, int, int]


def resolve_checkpoint(
    explicit: Path | None, candidates: Iterable[Path], model_name: str
) -> Path:
    if explicit is not None:
        resolved = explicit.resolve()
        if not resolved.is_file():
            raise SystemExit(f"{model_name} checkpoint was not found: {resolved}")
        return resolved
    checked = []
    for candidate in candidates:
        checked.append(str(candidate))
        if candidate.is_file():
            return candidate.resolve()
    raise SystemExit(f"{model_name} checkpoint was not found. Checked: {checked}")


def validate_config(config: PipelineConfig) -> None:
    probabilities = {
        "detector_confidence": config.detector_confidence,
        "sickle_probability_threshold": config.sickle_probability_threshold,
        "oval_probability_threshold": config.oval_probability_threshold,
        "anemia_patch_probability_threshold": config.anemia_patch_probability_threshold,
        "leukemia_review_probability": config.leukemia_review_probability,
        "leukemia_red_probability": config.leukemia_red_probability,
        "leukemia_formula_gate_probability": config.leukemia_formula_gate_probability,
        "wbc_formula_min_confidence": config.wbc_formula_min_confidence,
    }
    if any(not 0 < value < 1 for value in probabilities.values()):
        raise SystemExit(f"All probability/confidence thresholds must be in (0, 1): {probabilities}")
    if config.leukemia_review_probability > config.leukemia_red_probability:
        raise SystemExit("leukemia_review_probability cannot exceed leukemia_red_probability.")
    if config.leukemia_formula_gate_probability > config.leukemia_red_probability:
        raise SystemExit(
            "leukemia_formula_gate_probability cannot exceed leukemia_red_probability; "
            "a Red ALL-like cell must never enter the normal WBC formula."
        )
    percentages = {
        "rbc_warning_percent": config.rbc_warning_percent,
        "sickle_warning_percent": config.sickle_warning_percent,
        "rbc_critical_percent": config.rbc_critical_percent,
        "anemia_warning_percent": config.anemia_warning_percent,
        "anemia_critical_percent": config.anemia_critical_percent,
        "platelet_warning_percent": config.platelet_warning_percent,
        "platelet_critical_percent": config.platelet_critical_percent,
    }
    if any(not 0 <= value <= 100 for value in percentages.values()):
        raise SystemExit(f"All percentage thresholds must be in [0, 100]: {percentages}")
    if max(config.rbc_warning_percent, config.sickle_warning_percent) > config.rbc_critical_percent:
        raise SystemExit("rbc warning percent cannot exceed critical percent.")
    if config.anemia_warning_percent > config.anemia_critical_percent:
        raise SystemExit("anemia warning percent cannot exceed critical percent.")
    if config.platelet_warning_percent > config.platelet_critical_percent:
        raise SystemExit("platelet warning percent cannot exceed critical percent.")
    if config.batch_size < 1:
        raise SystemExit("batch_size must be positive.")
    if any(
        value < 0
        for value in (
            config.rbc_crop_padding,
            config.wbc_crop_padding,
            config.platelet_crop_padding,
        )
    ):
        raise SystemExit("Crop padding fractions cannot be negative.")
    if any(
        value < 0
        for value in (
            config.min_rbc_detections,
            config.min_wbc_detections,
            config.min_wbc_formula_cells,
            config.min_platelet_detections,
            config.min_anemia_patches,
        )
    ):
        raise SystemExit("Minimum adequacy counts cannot be negative.")


def select_device(requested: str) -> torch.device:
    if requested == "cuda:0":
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            raise SystemExit("cuda:0 was requested but CUDA is unavailable.")
        return torch.device("cuda:0")
    if requested == "cpu":
        return torch.device("cpu")
    raise SystemExit("--device must be cuda:0 or cpu.")


def imread_unicode(path: Path) -> np.ndarray | None:
    image = decode_image(path)
    return image if isinstance(image, np.ndarray) else None


def imwrite_jpeg(path: Path, image: np.ndarray) -> bool:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_production_registry(path: Path = MODEL_REGISTRY_PATH) -> dict[str, Any]:
    """Load the immutable registry before any production inference is accepted."""

    if not path.is_file():
        raise SystemExit(
            f"Model Registry was not found: {path}. "
            "Run scripts/build_model_registry.py first."
        )
    try:
        registry = load_json(path)
        require_valid_registry(registry)
    except ModelRegistryError as error:
        raise SystemExit(f"Invalid Model Registry: {error}") from error
    recorded_digest = registry.get("registry_sha256")
    actual_digest = registry_sha256(registry)
    if recorded_digest != actual_digest:
        raise SystemExit(
            "Model Registry self-hash mismatch. Rebuild it before inference: "
            f"recorded={recorded_digest}, calculated={actual_digest}"
        )
    if registry.get("decision_authority") != "twin_brain_consensus":
        raise SystemExit(
            "Model Registry must declare Twin Brain consensus as decision authority."
        )
    return registry


def attach_registered_identities(
    model_metadata: dict[str, dict[str, Any]],
    registry: dict[str, Any],
) -> None:
    """Require every loaded production checkpoint to match one registry entry."""

    for role_name, metadata in model_metadata.items():
        digest = metadata.get("sha256")
        if not isinstance(digest, str):
            raise SystemExit(f"Missing SHA-256 for loaded model role {role_name!r}")
        try:
            identity = registered_model_identity(
                registry,
                digest,
                execution_role="production",
            )
        except ModelRegistryError as error:
            raise SystemExit(
                f"Unregistered production checkpoint for role {role_name!r}: {error}"
            ) from error
        metadata.update(identity)
        if metadata.get("brain_id") != "pytorch_brain":
            raise SystemExit(
                f"Registered model for role {role_name!r} is not a PyTorch brain model."
            )


def class_mapping(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(name) for index, name in enumerate(names)}
    raise SystemExit(f"Unsupported class metadata: {names!r}")


def square_resize_bgr(image: np.ndarray, image_size: int) -> np.ndarray | None:
    if image.size == 0:
        return None
    height, width = image.shape[:2]
    if min(height, width) < 3:
        return None
    side = max(height, width)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    interpolation = cv2.INTER_AREA if side > image_size else cv2.INTER_CUBIC
    return cv2.resize(padded, (image_size, image_size), interpolation=interpolation)


def crop_detection(
    image: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    padding_fraction: float,
    image_size: int,
) -> np.ndarray | None:
    left, top, right, bottom = bbox_xyxy
    padding = max(2, round(max(right - left, bottom - top) * padding_fraction))
    crop = image[
        max(0, top - padding) : min(image.shape[0], bottom + padding),
        max(0, left - padding) : min(image.shape[1], right + padding),
    ]
    return square_resize_bgr(crop, image_size)


class MobileNetClassifier:
    def __init__(
        self,
        path: Path,
        expected_classes: set[str],
        device: torch.device,
        display_name: str,
    ) -> None:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint.get("architecture") != "mobilenet_v3_small":
            raise SystemExit(
                f"{display_name} has unsupported architecture {checkpoint.get('architecture')!r}"
            )
        class_names = [str(name) for name in checkpoint.get("class_names", [])]
        if set(class_names) != expected_classes or len(class_names) != len(expected_classes):
            raise SystemExit(
                f"{display_name} classes {class_names} do not match expected {sorted(expected_classes)}"
            )
        class_to_idx = checkpoint.get("class_to_idx") or {
            name: index for index, name in enumerate(class_names)
        }
        class_to_idx = {str(name): int(index) for name, index in class_to_idx.items()}
        if set(class_to_idx) != expected_classes or sorted(class_to_idx.values()) != list(
            range(len(class_names))
        ):
            raise SystemExit(f"{display_name} has invalid class_to_idx: {class_to_idx}")
        try:
            validate_class_mapping(class_names, class_to_idx)
        except InferenceContractError as error:
            raise SystemExit(f"{display_name} class order is invalid: {error}") from error
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device).eval()
        normalization = checkpoint.get("normalization", {})
        mean = tuple(float(value) for value in normalization.get("mean", (0.485, 0.456, 0.406)))
        std = tuple(float(value) for value in normalization.get("std", (0.229, 0.224, 0.225)))
        self.path = path
        self.checkpoint = checkpoint
        self.device = device
        self.display_name = display_name
        self.model = model
        self.class_names = class_names
        self.class_to_idx = class_to_idx
        self.index_to_class = {
            index: name for name, index in self.class_to_idx.items()
        }
        self.image_size = int(checkpoint.get("image_size", 128))
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def predict(self, images_bgr: list[np.ndarray], batch_size: int) -> list[dict[str, Any]]:
        if not images_bgr:
            return []
        tensors = [
            self.transform(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            for image in images_bgr
        ]
        predictions: list[dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(tensors), batch_size):
                inputs = torch.stack(tensors[start : start + batch_size]).to(self.device)
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=self.device.type == "cuda"
                ):
                    logits = self.model(inputs)
                    probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
                for row in probabilities:
                    try:
                        safe_probabilities = validate_probabilities(row.tolist())
                    except InferenceContractError as error:
                        raise SystemExit(
                            f"{self.display_name} produced invalid probabilities: {error}"
                        ) from error
                    predicted_index = int(np.argmax(row))
                    predictions.append(
                        {
                            "predicted_class": self.index_to_class[predicted_index],
                            "predicted_probability": float(row[predicted_index]),
                            "probabilities": {
                                name: safe_probabilities[index]
                                for name, index in sorted(
                                    self.class_to_idx.items(), key=lambda item: item[1]
                                )
                            },
                        }
                    )
        return predictions

    def metadata(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": sha256_file(self.path),
            "architecture": self.checkpoint.get("architecture"),
            "task": self.checkpoint.get("task"),
            "class_names": self.class_names,
            "class_to_idx": self.class_to_idx,
            "image_size": self.image_size,
            "training_best_validation_metric": self.checkpoint.get("best_val_macro_f1"),
        }


class PlateletAnomalyModel:
    def __init__(self, path: Path, device: torch.device) -> None:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        if checkpoint.get("architecture") != "platelet_conv_autoencoder_v1":
            raise SystemExit(
                f"Platelet model has unsupported architecture {checkpoint.get('architecture')!r}"
            )
        if "anomaly_threshold" not in checkpoint:
            raise SystemExit("Platelet checkpoint has no anomaly_threshold.")
        model = PlateletAutoencoder(int(checkpoint.get("base_channels", 16))).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        self.path = path
        self.device = device
        self.checkpoint = checkpoint
        self.model = model
        self.image_size = int(checkpoint.get("image_size", 64))
        self.threshold = float(checkpoint["anomaly_threshold"])

    def score(self, images_bgr: list[np.ndarray], batch_size: int) -> list[float]:
        if not images_bgr:
            return []
        tensors = [
            torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy())
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            for image in images_bgr
        ]
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(tensors), batch_size):
                inputs = torch.stack(tensors[start : start + batch_size]).to(self.device)
                with torch.amp.autocast(
                    device_type=self.device.type, enabled=self.device.type == "cuda"
                ):
                    outputs = self.model(inputs)
                    errors = torch.mean((outputs - inputs) ** 2, dim=(1, 2, 3))
                scores.extend(errors.detach().cpu().tolist())
        return scores

    def metadata(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": sha256_file(self.path),
            "architecture": self.checkpoint.get("architecture"),
            "task": self.checkpoint.get("task"),
            "image_size": self.image_size,
            "anomaly_threshold": self.threshold,
            "threshold_percentile": self.checkpoint.get("threshold_percentile"),
        }


def run_detector(
    detector_path: Path,
    image: np.ndarray,
    confidence: float,
    device: torch.device,
) -> tuple[list[Detection], dict[int, str]]:
    detector = YOLO(str(detector_path))
    result = detector.predict(
        source=image,
        conf=confidence,
        device=0 if device.type == "cuda" else "cpu",
        verbose=False,
    )[0]
    names = class_mapping(result.names)
    expected_names = {
        index: name for index, name in enumerate(EXPECTED_DETECTOR_CLASS_NAMES)
    }
    if names != expected_names:
        raise SystemExit(
            f"YOLO classes {names} do not match expected {expected_names}"
        )
    image_height, image_width = image.shape[:2]
    detections: list[Detection] = []
    counters: Counter[str] = Counter()
    if result.boxes is None:
        return detections, names
    boxes = result.boxes.xyxy.detach().cpu().numpy()
    class_ids = result.boxes.cls.detach().cpu().numpy().astype(int)
    confidences = result.boxes.conf.detach().cpu().numpy()
    for box, class_id, detector_confidence in zip(
        boxes, class_ids, confidences, strict=True
    ):
        class_name = names[int(class_id)]
        clipped_bbox = clip_bbox(
            box,
            image_width=image_width,
            image_height=image_height,
        )
        if clipped_bbox is None:
            continue
        try:
            safe_confidence = validate_probabilities(
                [float(detector_confidence)],
                require_sum_one=False,
            )[0]
        except InferenceContractError as error:
            raise SystemExit(f"YOLO produced invalid confidence: {error}") from error
        counters[class_name] += 1
        detections.append(
            Detection(
                cell_id=f"{class_name}_{counters[class_name]:04d}",
                class_name=class_name,
                detector_confidence=safe_confidence,
                bbox_xyxy=clipped_bbox,
            )
        )
    return detections, names


def count_rbc_at_scale(
    detector_path: Path,
    image: np.ndarray,
    confidence: float,
    device: torch.device,
    scale: int,
) -> int:
    """Red cells the detector finds when the frame is presented at ``scale`` x."""
    detector = YOLO(str(detector_path))
    result = detector.predict(
        source=image,
        conf=confidence,
        imgsz=640 * scale,
        device=0 if device.type == "cuda" else "cpu",
        verbose=False,
    )[0]
    if result.boxes is None:
        return 0
    return int(sum(result.names[int(c)] == "RBC" for c in result.boxes.cls.detach().cpu().numpy()))


def build_anemia_grid_patches(
    image: np.ndarray,
    rbc_detections: list[Detection],
    patch_size: int,
) -> list[dict[str, Any]]:
    image_height, image_width = image.shape[:2]
    padded_width = math.ceil(image_width / patch_size) * patch_size
    padded_height = math.ceil(image_height / patch_size) * patch_size
    padded = cv2.copyMakeBorder(
        image,
        0,
        padded_height - image_height,
        0,
        padded_width - image_width,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    patches: list[dict[str, Any]] = []
    for top in range(0, padded_height, patch_size):
        for left in range(0, padded_width, patch_size):
            right = left + patch_size
            bottom = top + patch_size
            contained_ids = []
            for detection in rbc_detections:
                x1, y1, x2, y2 = detection.bbox_xyxy
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                if left <= center_x < right and top <= center_y < bottom:
                    contained_ids.append(detection.cell_id)
            if not contained_ids:
                continue
            valid_right = min(right, image_width)
            valid_bottom = min(bottom, image_height)
            valid_area = max(0, valid_right - left) * max(0, valid_bottom - top)
            patch = padded[top:bottom, left:right].copy()
            patches.append(
                {
                    "patch_id": f"patch_r{top // patch_size:02d}_c{left // patch_size:02d}",
                    "grid_row": top // patch_size,
                    "grid_col": left // patch_size,
                    "bbox_xyxy": [left, top, valid_right, valid_bottom],
                    "valid_image_fraction": valid_area / (patch_size * patch_size),
                    "rbc_detection_ids": contained_ids,
                    "image": patch,
                }
            )
    return patches


def percentage(count: int, total: int) -> float | None:
    return 100.0 * count / total if total else None


def make_reason(code: str, severity: str, module: str, message_ru: str) -> dict[str, str]:
    return {
        "code": code,
        "severity": severity,
        "module": module,
        "message_ru": message_ru,
    }


def build_verdict(
    config: PipelineConfig,
    rbc_shape: dict[str, Any],
    anemia_patches: dict[str, Any],
    leukemia: dict[str, Any],
    wbc_formula: dict[str, Any],
    platelets: dict[str, Any],
) -> dict[str, Any]:
    red: list[dict[str, str]] = []
    yellow: list[dict[str, str]] = []
    probe = rbc_shape.get("scale_probe") or {}
    at_1x, at_2x = int(probe.get("rbc_detected_1x", 0)), int(probe.get("rbc_detected_2x", 0))
    if at_2x >= config.scale_probe_ratio * at_1x and at_2x - at_1x >= config.scale_probe_min_extra:
        yellow.append(
            make_reason(
                "frame_scale_too_small",
                "Yellow",
                "rbc_shape",
                f"Кадр в слишком мелком масштабе для детектора: при увеличении ×2 он находит {at_2x} "
                f"эритроцитов вместо {at_1x}. Часть клеток пропущена, счёт и формула занижены; "
                "нужна калибровка масштаба камеры (analysis_um_per_px).",
            )
        )
    if rbc_shape["rbc_count"] < config.min_rbc_detections:
        yellow.append(
            make_reason(
                "insufficient_rbc_detections",
                "Yellow",
                "rbc_shape",
                f"Найдено только {rbc_shape['rbc_count']} RBC; оценка формы недостаточна.",
            )
        )
    else:
        for name, label_ru in (("sickle", "серповидных"), ("oval", "овальных")):
            abnormal_percent = rbc_shape[name]["candidate_percent"] or 0.0
            if abnormal_percent >= config.rbc_critical_percent:
                red.append(
                    make_reason(
                        f"critical_{name}_rbc_fraction",
                        "Red",
                        "rbc_shape",
                        f"Критически высокая модельная доля {label_ru} RBC: {abnormal_percent:.1f}%.",
                    )
                )
            elif abnormal_percent >= (
                config.sickle_warning_percent if name == "sickle" else config.rbc_warning_percent
            ):
                yellow.append(
                    make_reason(
                        f"elevated_{name}_rbc_fraction",
                        "Yellow",
                        "rbc_shape",
                        f"Повышенная модельная доля {label_ru} RBC: {abnormal_percent:.1f}%.",
                    )
                )
    if anemia_patches["selected_patch_count"] < config.min_anemia_patches:
        yellow.append(
            make_reason(
                "insufficient_anemia_patches",
                "Yellow",
                "anemia_patches",
                "Недостаточно RBC-содержащих патчей для модели анемии.",
            )
        )
    else:
        anemic_percent = anemia_patches["anemic_candidate_percent"] or 0.0
        if anemic_percent >= config.anemia_critical_percent:
            yellow.append(
                make_reason(
                    "high_anemic_patch_fraction_unvalidated",
                    "Yellow",
                    "anemia_patches",
                    f"Очень высокая модельная доля Anemic-патчей: {anemic_percent:.1f}%; из-за domain shift модуль не может самостоятельно сформировать Red.",
                )
            )
        elif anemic_percent >= config.anemia_warning_percent:
            yellow.append(
                make_reason(
                    "elevated_anemic_patch_fraction",
                    "Yellow",
                    "anemia_patches",
                    f"Повышенная модельная доля Anemic-патчей: {anemic_percent:.1f}%.",
                )
            )
    if leukemia["wbc_count"] < config.min_wbc_detections:
        yellow.append(
            make_reason(
                "insufficient_wbc_detections",
                "Yellow",
                "wbc_leukemia",
                "WBC не найдены; онкологический модуль не может оценить этот кадр.",
            )
        )
    elif leukemia["red_candidate_count"] > 0:
        red.append(
            make_reason(
                "high_probability_all_like_wbc",
                "Red",
                "wbc_leukemia",
                f"Есть {leukemia['red_candidate_count']} WBC с высокой вероятностью ALL-like; требуется срочная ручная проверка.",
            )
        )
    elif leukemia["review_candidate_count"] > 0:
        yellow.append(
            make_reason(
                "review_probability_all_like_wbc",
                "Yellow",
                "wbc_leukemia",
                f"Есть {leukemia['review_candidate_count']} WBC-кандидат для ручной онкологической проверки.",
            )
        )
    if wbc_formula["classified_count"] < config.min_wbc_formula_cells:
        yellow.append(
            make_reason(
                "insufficient_wbc_formula_cells",
                "Yellow",
                "wbc_formula",
                f"Для модельной лейкоцитарной формулы уверенно классифицировано только {wbc_formula['classified_count']} WBC; требуется минимум {config.min_wbc_formula_cells}.",
            )
        )
    if platelets["analyzed_crop_count"] < config.min_platelet_detections:
        yellow.append(
            make_reason(
                "insufficient_platelet_detections",
                "Yellow",
                "platelets",
                f"Для автоэнкодера доступны только {platelets['analyzed_crop_count']} platelet-кропа; требуется минимум {config.min_platelet_detections}.",
            )
        )
    else:
        anomaly_percent = platelets["anomaly_candidate_percent"] or 0.0
        if anomaly_percent >= config.platelet_critical_percent:
            yellow.append(
                make_reason(
                    "high_platelet_outlier_fraction_unvalidated",
                    "Yellow",
                    "platelets",
                    f"Очень высокая доля platelet-outlier: {anomaly_percent:.1f}%; one-class автоэнкодер без аномальных меток не может самостоятельно сформировать Red.",
                )
            )
        elif anomaly_percent >= config.platelet_warning_percent:
            yellow.append(
                make_reason(
                    "elevated_platelet_anomaly_fraction",
                    "Yellow",
                    "platelets",
                    f"Повышенная доля platelet-outlier: {anomaly_percent:.1f}%.",
                )
            )
    if red:
        status = {
            "code": "Red",
            "title_ru": "Критическая модельная тревога — срочная ручная проверка",
            "autonomous_diagnosis": False,
        }
    elif yellow:
        status = {
            "code": "Yellow",
            "title_ru": "Требуется ручная проверка / недостаточно данных",
            "autonomous_diagnosis": False,
        }
    else:
        status = {
            "code": "Green",
            "title_ru": "Модельные пороги тревоги не превышены",
            "autonomous_diagnosis": False,
        }
    return {
        "status": status,
        "red_reasons": red,
        "yellow_reasons": yellow,
        "all_reasons": red + yellow,
        "interpretation": "Traffic-light status is a configurable research triage rule, not a diagnosis.",
    }


def create_summary(report: dict[str, Any]) -> str:
    verdict = report["verdict"]
    counts = report["detector"]["counts"]
    rbc = report["modules"]["rbc_shape"]
    anemia = report["modules"]["anemia_patches"]
    leukemia = report["modules"]["wbc_leukemia"]
    formula = report["modules"]["wbc_formula"]
    platelets = report["modules"]["platelets"]
    lines = [
        "=" * 72,
        "HEMOSCAN AI — SUPERVISOR / ИССЛЕДОВАТЕЛЬСКАЯ СВОДКА",
        "=" * 72,
        f"Статус: {verdict['status']['code'].upper()} — {verdict['status']['title_ru']}",
        f"Снимок: {report['input']['path']}",
        "",
        "YOLO-детекции:",
        f"  RBC: {counts.get('RBC', 0)} | WBC: {counts.get('WBC', 0)} | Platelets: {counts.get('Platelets', 0)}",
        "",
        "Эритроциты — форма:",
        f"  Sickle-кандидаты: {rbc['sickle']['candidate_count']}/{rbc['rbc_count']} ({format_percent(rbc['sickle']['candidate_percent'])})",
        f"  Oval-кандидаты:   {rbc['oval']['candidate_count']}/{rbc['rbc_count']} ({format_percent(rbc['oval']['candidate_percent'])})",
        "",
        "Анемия — 128x128 RBC-содержащие патчи:",
        f"  Anemic-кандидаты: {anemia['anemic_candidate_count']}/{anemia['selected_patch_count']} ({format_percent(anemia['anemic_candidate_percent'])})",
        f"  Средняя P(Anemic): {format_probability(anemia['mean_anemic_probability'])}",
        "",
        "Лейкоциты — C-NMC ALL-like сигнал:",
        f"  WBC проанализировано: {leukemia['wbc_count']}",
        f"  Review-кандидаты: {leukemia['review_candidate_count']} | Red-кандидаты: {leukemia['red_candidate_count']}",
        f"  Максимальная P(ALL): {format_probability(leukemia['max_all_probability'])}",
        "",
        "Лейкоцитарная формула — модельная оценка:",
        f"  Знаменатель: {formula['classified_count']} уверенно классифицированных non-ALL-like WBC",
        f"  Исключено ALL-like: {formula['blast_gate_excluded_count']} | low-confidence: {formula['low_confidence_unclassified_count']} | нечитаемых: {formula['unreadable_formula_crop_count']}",
        f"  Покрытие eligible WBC: {format_percent(formula['coverage_percent'])}",
        f"  Нейтрофилы:  {format_percent(formula['class_percentages']['Neutrophil'])} (n={formula['class_counts']['Neutrophil']})",
        f"  Лимфоциты:   {format_percent(formula['class_percentages']['Lymphocyte'])} (n={formula['class_counts']['Lymphocyte']})",
        f"  Моноциты:    {format_percent(formula['class_percentages']['Monocyte'])} (n={formula['class_counts']['Monocyte']})",
        f"  Эозинофилы:  {format_percent(formula['class_percentages']['Eosinophil'])} (n={formula['class_counts']['Eosinophil']})",
        f"  Базофилы:    {format_percent(formula['class_percentages']['Basophil'])} (n={formula['class_counts']['Basophil']})",
        "  Проценты относятся только к знаменателю выше и не являются клиническим CBC differential.",
        "",
        "Тромбоциты:",
        f"  YOLO-детекций: {platelets['platelet_count']} | проанализировано: {platelets['analyzed_crop_count']}",
        f"  Плотность: {platelets['density_per_megapixel']:.3f} детекций/Мпикс",
        f"  Anomaly-кандидаты: {platelets['anomaly_candidate_count']}/{platelets['analyzed_crop_count']} ({format_percent(platelets['anomaly_candidate_percent'])})",
    ]
    if verdict["all_reasons"]:
        lines.extend(["", "Причины статуса:"])
        lines.extend(f"  - [{reason['severity']}] {reason['message_ru']}" for reason in verdict["all_reasons"])
    else:
        lines.extend(["", "Причины статуса: модельные пороги тревоги не превышены."])
    lines.extend(
        [
            "",
            "ОБЯЗАТЕЛЬНОЕ ОГРАНИЧЕНИЕ:",
            "  Это исследовательский decision-support отчёт. Green не подтверждает здоровье,",
            "  Red не подтверждает диагноз. Все сигналы требуют проверки врачом и лабораторией.",
            "=" * 72,
        ]
    )
    return "\n".join(lines) + "\n"


def format_percent(value: float | None) -> str:
    return "н/д" if value is None else f"{value:.1f}%"


def format_probability(value: float | None) -> str:
    return "н/д" if value is None else f"{value:.4f}"


def safe_run_name(image_path: Path, requested: str | None) -> str:
    if requested:
        candidate = requested
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = f"{image_path.stem}_{timestamp}"
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._")
    if not sanitized:
        raise SystemExit("Run name becomes empty after sanitization.")
    return sanitized


def prepare_run_directory(output_root: Path, run_name: str, overwrite: bool) -> Path:
    output_root = output_root.resolve()
    reports_root = (PROJECT_ROOT / "reports").resolve()
    if not output_root.is_relative_to(reports_root):
        raise SystemExit(f"Output root must be inside {reports_root}: {output_root}")
    run_dir = output_root / run_name
    if run_dir.exists():
        if not overwrite:
            raise SystemExit(f"Run directory exists: {run_dir}\nUse --overwrite to replace it.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    return run_dir


def draw_annotations(
    image: np.ndarray,
    detections: list[Detection],
    rbc_cells: dict[str, dict[str, Any]],
    wbc_cells: dict[str, dict[str, Any]],
    platelet_cells: dict[str, dict[str, Any]],
    anemia_patch_rows: list[dict[str, Any]],
) -> np.ndarray:
    annotated = image.copy()
    for patch in anemia_patch_rows:
        left, top, right, bottom = patch["bbox_xyxy"]
        probability = patch["anemic_probability"]
        color = (0, 165, 255) if patch["anemic_candidate"] else (120, 120, 120)
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 1)
        cv2.putText(
            annotated,
            f"A:{probability:.2f}",
            (left + 2, min(image.shape[0] - 4, top + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
            cv2.LINE_AA,
        )
    for detection in detections:
        left, top, right, bottom = detection.bbox_xyxy
        if detection.class_name == "RBC":
            row = rbc_cells.get(detection.cell_id, {})
            alert = row.get("sickle_candidate", False) or row.get("oval_candidate", False)
            color = (0, 165, 255) if alert else (255, 160, 0)
            label = f"R S:{row.get('sickle_probability', 0):.2f} O:{row.get('oval_probability', 0):.2f}"
        elif detection.class_name == "WBC":
            row = wbc_cells.get(detection.cell_id, {})
            probability = row.get("all_probability", 0.0)
            formula_status = row.get("formula_status")
            if row.get("red_candidate", False):
                color = (0, 0, 255)
                label = f"W ALL:{probability:.2f} BLAST-LIKE"
            elif formula_status == "classified":
                accepted_class = str(row.get("accepted_class"))
                abbreviation = WBC_FORMULA_ABBREVIATIONS.get(
                    accepted_class, accepted_class[:3]
                )
                formula_probability = float(row.get("predicted_probability") or 0.0)
                color = (255, 190, 0)
                label = (
                    f"W {abbreviation}:{formula_probability:.2f} "
                    f"ALL:{probability:.2f}"
                )
            elif formula_status == "unclassified_low_confidence":
                formula_probability = float(row.get("predicted_probability") or 0.0)
                color = (0, 165, 255)
                label = f"W UNK:{formula_probability:.2f} ALL:{probability:.2f}"
            else:
                color = (255, 0, 255)
                label = f"W ALL:{probability:.2f} {formula_status or 'NO-FORMULA'}"
        else:
            row = platelet_cells.get(detection.cell_id, {})
            color = (0, 0, 255) if row.get("anomaly_candidate", False) else (0, 190, 0)
            label = f"P E:{row.get('reconstruction_mse', 0):.4f}"
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
        cv2.putText(
            annotated,
            label,
            (left, max(12, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def run_pipeline(config: PipelineConfig) -> tuple[dict[str, Any], dict[str, Path]]:
    validate_config(config)
    image_path = config.image_path.resolve()
    if not image_path.is_file():
        raise SystemExit(f"Input smear image was not found: {image_path}")
    image = imread_unicode(image_path)
    if image is None:
        raise SystemExit(f"OpenCV could not decode input image: {image_path}")
    device = select_device(config.device)
    detector_path = resolve_checkpoint(config.detector_path, DETECTOR_CANDIDATES, "YOLO detector")
    sickle_path = resolve_checkpoint(config.sickle_path, SICKLE_CANDIDATES, "Sickle classifier")
    oval_path = resolve_checkpoint(config.oval_path, OVAL_CANDIDATES, "Oval classifier")
    anemia_path = resolve_checkpoint(config.anemia_path, ANEMIA_CANDIDATES, "Anemia classifier")
    leukemia_path = resolve_checkpoint(config.leukemia_path, LEUKEMIA_CANDIDATES, "Leukemia classifier")
    wbc_formula_path = resolve_checkpoint(
        config.wbc_formula_path, WBC_FORMULA_CANDIDATES, "WBC formula classifier"
    )
    platelets_path = resolve_checkpoint(config.platelets_path, PLATELET_CANDIDATES, "Platelet anomaly model")
    model_registry = load_production_registry()

    sickle_model = MobileNetClassifier(
        sickle_path, {"normal", "sickle"}, device, "Sickle classifier"
    )
    oval_model = MobileNetClassifier(oval_path, {"normal", "oval"}, device, "Oval classifier")
    anemia_model = MobileNetClassifier(
        anemia_path, {"Anemic", "Healthy"}, device, "Anemia classifier"
    )
    leukemia_model = MobileNetClassifier(
        leukemia_path, {"all", "hem"}, device, "Leukemia classifier"
    )
    wbc_formula_model = MobileNetClassifier(
        wbc_formula_path,
        set(WBC_FORMULA_CLASSES),
        device,
        "WBC formula classifier",
    )
    platelet_model = PlateletAnomalyModel(platelets_path, device)
    detections, detector_names = run_detector(
        detector_path, image, config.detector_confidence, device
    )
    rbc_at_2x = count_rbc_at_scale(detector_path, image, config.detector_confidence, device, 2)
    by_class: defaultdict[str, list[Detection]] = defaultdict(list)
    for detection in detections:
        by_class[detection.class_name].append(detection)

    rbc_detections = by_class["RBC"]
    rbc_sickle_crops = [
        crop_detection(
            image,
            detection.bbox_xyxy,
            config.rbc_crop_padding,
            sickle_model.image_size,
        )
        for detection in rbc_detections
    ]
    rbc_oval_crops = [
        crop_detection(
            image,
            detection.bbox_xyxy,
            config.rbc_crop_padding,
            oval_model.image_size,
        )
        for detection in rbc_detections
    ]
    valid_rbc_indices = [
        index
        for index, (sickle_crop, oval_crop) in enumerate(zip(rbc_sickle_crops, rbc_oval_crops, strict=True))
        if sickle_crop is not None and oval_crop is not None
    ]
    valid_rbc_detections = [rbc_detections[index] for index in valid_rbc_indices]
    sickle_predictions = sickle_model.predict(
        [rbc_sickle_crops[index] for index in valid_rbc_indices], config.batch_size
    )
    oval_predictions = oval_model.predict(
        [rbc_oval_crops[index] for index in valid_rbc_indices], config.batch_size
    )
    rbc_rows: list[dict[str, Any]] = []
    for detection, sickle_prediction, oval_prediction in zip(
        valid_rbc_detections, sickle_predictions, oval_predictions, strict=True
    ):
        sickle_probability = float(sickle_prediction["probabilities"]["sickle"])
        oval_probability = float(oval_prediction["probabilities"]["oval"])
        rbc_rows.append(
            {
                "cell_id": detection.cell_id,
                "bbox_xyxy": list(detection.bbox_xyxy),
                "detector_confidence": detection.detector_confidence,
                "sickle_probability": sickle_probability,
                "sickle_predicted_class": sickle_prediction["predicted_class"],
                "sickle_candidate": sickle_probability >= config.sickle_probability_threshold,
                "oval_probability": oval_probability,
                "oval_predicted_class": oval_prediction["predicted_class"],
                "oval_candidate": oval_probability >= config.oval_probability_threshold,
            }
        )
    sickle_count = sum(bool(row["sickle_candidate"]) for row in rbc_rows)
    oval_count = sum(bool(row["oval_candidate"]) for row in rbc_rows)
    rbc_sizes = [max(d.bbox_xyxy[2] - d.bbox_xyxy[0], d.bbox_xyxy[3] - d.bbox_xyxy[1]) for d in rbc_detections]
    rbc_shape = {
        "rbc_count": len(rbc_rows),
        "median_rbc_px": float(np.median(rbc_sizes)) if rbc_sizes else None,
        "scale_probe": {"rbc_detected_1x": len(rbc_detections), "rbc_detected_2x": rbc_at_2x},
        "detected_but_unreadable_crop_count": len(rbc_detections) - len(rbc_rows),
        "sickle": {
            "probability_threshold": config.sickle_probability_threshold,
            "candidate_count": sickle_count,
            "candidate_percent": percentage(sickle_count, len(rbc_rows)),
        },
        "oval": {
            "probability_threshold": config.oval_probability_threshold,
            "candidate_count": oval_count,
            "candidate_percent": percentage(oval_count, len(rbc_rows)),
        },
        "cells": rbc_rows,
    }

    anemia_grid = build_anemia_grid_patches(image, rbc_detections, anemia_model.image_size)
    anemia_predictions = anemia_model.predict(
        [patch["image"] for patch in anemia_grid], config.batch_size
    )
    anemia_rows: list[dict[str, Any]] = []
    for patch, prediction in zip(anemia_grid, anemia_predictions, strict=True):
        anemic_probability = float(prediction["probabilities"]["Anemic"])
        anemia_rows.append(
            {
                key: value for key, value in patch.items() if key != "image"
            }
            | {
                "anemic_probability": anemic_probability,
                "predicted_class": prediction["predicted_class"],
                "anemic_candidate": anemic_probability
                >= config.anemia_patch_probability_threshold,
            }
        )
    anemic_count = sum(bool(row["anemic_candidate"]) for row in anemia_rows)
    anemia_patches = {
        "patch_size": anemia_model.image_size,
        "selection_rule": "Non-overlapping 128x128 grid after white right/bottom padding; select patches containing at least one YOLO RBC centre.",
        "selected_patch_count": len(anemia_rows),
        "anemic_probability_threshold": config.anemia_patch_probability_threshold,
        "anemic_candidate_count": anemic_count,
        "anemic_candidate_percent": percentage(anemic_count, len(anemia_rows)),
        "mean_anemic_probability": float(
            np.mean([row["anemic_probability"] for row in anemia_rows])
        )
        if anemia_rows
        else None,
        "patches": anemia_rows,
    }

    wbc_detections = by_class["WBC"]
    wbc_crops = [
        crop_detection(
            image,
            detection.bbox_xyxy,
            config.wbc_crop_padding,
            leukemia_model.image_size,
        )
        for detection in wbc_detections
    ]
    valid_wbc_indices = [index for index, crop in enumerate(wbc_crops) if crop is not None]
    valid_wbc_detections = [wbc_detections[index] for index in valid_wbc_indices]
    leukemia_predictions = leukemia_model.predict(
        [wbc_crops[index] for index in valid_wbc_indices], config.batch_size
    )
    wbc_rows: list[dict[str, Any]] = []
    for detection, prediction in zip(
        valid_wbc_detections, leukemia_predictions, strict=True
    ):
        all_probability = float(prediction["probabilities"]["all"])
        wbc_rows.append(
            {
                "cell_id": detection.cell_id,
                "bbox_xyxy": list(detection.bbox_xyxy),
                "detector_confidence": detection.detector_confidence,
                "all_probability": all_probability,
                "hem_probability": float(prediction["probabilities"]["hem"]),
                "predicted_class": prediction["predicted_class"],
                "review_candidate": config.leukemia_review_probability
                <= all_probability
                < config.leukemia_red_probability,
                "red_candidate": all_probability >= config.leukemia_red_probability,
            }
        )
    leukemia = {
        "wbc_count": len(wbc_rows),
        "detected_but_unreadable_crop_count": len(wbc_detections) - len(wbc_rows),
        "review_probability_threshold": config.leukemia_review_probability,
        "red_probability_threshold": config.leukemia_red_probability,
        "review_candidate_count": sum(bool(row["review_candidate"]) for row in wbc_rows),
        "red_candidate_count": sum(bool(row["red_candidate"]) for row in wbc_rows),
        "max_all_probability": max(
            (float(row["all_probability"]) for row in wbc_rows), default=None
        ),
        "cells": wbc_rows,
    }

    valid_wbc_by_id = {
        detection.cell_id: detection for detection in valid_wbc_detections
    }
    formula_rows: list[dict[str, Any]] = []
    formula_prediction_indices: list[int] = []
    formula_prediction_crops: list[np.ndarray] = []
    for leukemia_row in wbc_rows:
        cell_id = str(leukemia_row["cell_id"])
        all_probability = float(leukemia_row["all_probability"])
        formula_row: dict[str, Any] = {
            "cell_id": cell_id,
            "bbox_xyxy": list(leukemia_row["bbox_xyxy"]),
            "all_probability": all_probability,
            "eligible_after_leukemia_gate": all_probability
            < config.leukemia_formula_gate_probability,
            "formula_status": None,
            "predicted_class": None,
            "predicted_probability": None,
            "accepted_class": None,
            "probabilities": None,
        }
        if all_probability >= config.leukemia_formula_gate_probability:
            formula_row["formula_status"] = "excluded_all_like"
        else:
            detection = valid_wbc_by_id[cell_id]
            formula_crop = crop_detection(
                image,
                detection.bbox_xyxy,
                config.wbc_crop_padding,
                wbc_formula_model.image_size,
            )
            if formula_crop is None:
                formula_row["formula_status"] = "unreadable_formula_crop"
            else:
                formula_prediction_indices.append(len(formula_rows))
                formula_prediction_crops.append(formula_crop)
        formula_rows.append(formula_row)

    formula_predictions = wbc_formula_model.predict(
        formula_prediction_crops, config.batch_size
    )
    for row_index, prediction in zip(
        formula_prediction_indices, formula_predictions, strict=True
    ):
        top_class = str(prediction["predicted_class"])
        top_probability = float(prediction["predicted_probability"])
        accepted = top_probability >= config.wbc_formula_min_confidence
        formula_rows[row_index].update(
            {
                "formula_status": (
                    "classified" if accepted else "unclassified_low_confidence"
                ),
                "predicted_class": top_class,
                "predicted_probability": top_probability,
                "accepted_class": top_class if accepted else None,
                "probabilities": {
                    class_name: float(prediction["probabilities"][class_name])
                    for class_name in WBC_FORMULA_CLASSES
                },
            }
        )

    formula_class_counts = {
        class_name: sum(
            row["formula_status"] == "classified"
            and row["accepted_class"] == class_name
            for row in formula_rows
        )
        for class_name in WBC_FORMULA_CLASSES
    }
    formula_classified_count = sum(formula_class_counts.values())
    formula_eligible_count = sum(
        bool(row["eligible_after_leukemia_gate"]) for row in formula_rows
    )
    formula_blast_excluded_count = sum(
        row["formula_status"] == "excluded_all_like" for row in formula_rows
    )
    formula_low_confidence_count = sum(
        row["formula_status"] == "unclassified_low_confidence"
        for row in formula_rows
    )
    formula_unreadable_count = sum(
        row["formula_status"] == "unreadable_formula_crop" for row in formula_rows
    )
    if formula_blast_excluded_count + formula_eligible_count != len(wbc_rows):
        raise RuntimeError("WBC formula leukemia-gate partition invariant failed.")
    if (
        formula_classified_count
        + formula_low_confidence_count
        + formula_unreadable_count
        != formula_eligible_count
    ):
        raise RuntimeError("WBC formula classification partition invariant failed.")
    wbc_formula = {
        "classes": list(WBC_FORMULA_CLASSES),
        "leukemia_gate_probability_threshold": config.leukemia_formula_gate_probability,
        "minimum_classification_confidence": config.wbc_formula_min_confidence,
        "denominator_definition": "Confidently classified, readable YOLO WBC crops with P(ALL) below the leukemia gate.",
        "detected_wbc_count": len(wbc_detections),
        "leukemia_readable_wbc_count": len(wbc_rows),
        "blast_gate_excluded_count": formula_blast_excluded_count,
        "eligible_non_blast_count": formula_eligible_count,
        "formula_readable_crop_count": len(formula_predictions),
        "classified_count": formula_classified_count,
        "low_confidence_unclassified_count": formula_low_confidence_count,
        "unreadable_formula_crop_count": formula_unreadable_count,
        "coverage_percent": percentage(
            formula_classified_count, formula_eligible_count
        ),
        "minimum_adequate_classified_count": config.min_wbc_formula_cells,
        "adequate_cell_count": formula_classified_count
        >= config.min_wbc_formula_cells,
        "class_counts": formula_class_counts,
        "class_percentages": {
            class_name: percentage(
                formula_class_counts[class_name], formula_classified_count
            )
            for class_name in WBC_FORMULA_CLASSES
        },
        "cells": formula_rows,
    }

    platelet_detections = by_class["Platelets"]
    platelet_crops = [
        crop_detection(
            image,
            detection.bbox_xyxy,
            config.platelet_crop_padding,
            platelet_model.image_size,
        )
        for detection in platelet_detections
    ]
    valid_platelet_indices = [
        index for index, crop in enumerate(platelet_crops) if crop is not None
    ]
    valid_platelet_detections = [
        platelet_detections[index] for index in valid_platelet_indices
    ]
    platelet_scores = platelet_model.score(
        [platelet_crops[index] for index in valid_platelet_indices], config.batch_size
    )
    platelet_rows: list[dict[str, Any]] = []
    for detection, score in zip(
        valid_platelet_detections, platelet_scores, strict=True
    ):
        platelet_rows.append(
            {
                "cell_id": detection.cell_id,
                "bbox_xyxy": list(detection.bbox_xyxy),
                "detector_confidence": detection.detector_confidence,
                "reconstruction_mse": float(score),
                "anomaly_candidate": platelet_is_outlier(
                    float(score), platelet_model.threshold
                ),
            }
        )
    platelet_anomaly_count = sum(
        bool(row["anomaly_candidate"]) for row in platelet_rows
    )
    image_height, image_width = image.shape[:2]
    image_area = image_width * image_height
    platelets = {
        "platelet_count": len(platelet_detections),
        "analyzed_crop_count": len(platelet_rows),
        "detected_but_unreadable_crop_count": len(platelet_detections)
        - len(platelet_rows),
        "density_per_megapixel": len(platelet_detections) / (image_area / 1_000_000),
        "density_definition": "YOLO Platelets detections / (image pixel area / 1e6); not PLT per microlitre.",
        "anomaly_threshold": platelet_model.threshold,
        "anomaly_candidate_count": platelet_anomaly_count,
        "anomaly_candidate_percent": percentage(
            platelet_anomaly_count, len(platelet_rows)
        ),
        "cells": platelet_rows,
    }

    verdict = build_verdict(
        config, rbc_shape, anemia_patches, leukemia, wbc_formula, platelets
    )
    verdict["status_scope"] = "pytorch_brain_provisional"
    detector_counts = Counter(detection.class_name for detection in detections)
    model_metadata = {
        "detector": {
            "path": str(detector_path),
            "sha256": sha256_file(detector_path),
            "classes": detector_names,
        },
        "sickle": sickle_model.metadata(),
        "oval": oval_model.metadata(),
        "anemia": anemia_model.metadata(),
        "leukemia": leukemia_model.metadata(),
        "wbc_formula": wbc_formula_model.metadata(),
        "platelets": platelet_model.metadata(),
    }
    attach_registered_identities(model_metadata, model_registry)
    report: dict[str, Any] = {
        "schema_version": "2.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "system": "HemoScan AI research supervisor",
        "research_only": True,
        "governance": {
            "decision_authority": "twin_brain_consensus",
            "brain_id": "pytorch_brain",
            "report_role": "twin_brain_input",
            "standalone_status_is_final": False,
            "model_registry_path": str(MODEL_REGISTRY_PATH),
            "model_registry_sha256": model_registry["registry_sha256"],
        },
        "input": {
            "path": str(image_path),
            "sha256": sha256_file(image_path),
            "width_px": image_width,
            "height_px": image_height,
        },
        "runtime": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        },
        "models": model_metadata,
        "thresholds": {
            "detector_confidence": config.detector_confidence,
            "sickle_probability": config.sickle_probability_threshold,
            "oval_probability": config.oval_probability_threshold,
            "anemia_patch_probability": config.anemia_patch_probability_threshold,
            "leukemia_review_probability": config.leukemia_review_probability,
            "leukemia_red_probability": config.leukemia_red_probability,
            "leukemia_formula_gate_probability": config.leukemia_formula_gate_probability,
            "wbc_formula_min_confidence": config.wbc_formula_min_confidence,
            "rbc_warning_percent": config.rbc_warning_percent,
            "sickle_warning_percent": config.sickle_warning_percent,
            "rbc_critical_percent": config.rbc_critical_percent,
            "anemia_warning_percent": config.anemia_warning_percent,
            "anemia_critical_percent": config.anemia_critical_percent,
            "platelet_warning_percent": config.platelet_warning_percent,
            "platelet_critical_percent": config.platelet_critical_percent,
        },
        "detector": {
            "total_detections": len(detections),
            "counts": {
                class_name: detector_counts[class_name]
                for class_name in ("RBC", "WBC", "Platelets")
            },
            "cells": [
                {
                    "cell_id": detection.cell_id,
                    "class_name": detection.class_name,
                    "confidence": detection.detector_confidence,
                    "bbox_xyxy": list(detection.bbox_xyxy),
                }
                for detection in detections
            ],
        },
        "modules": {
            "rbc_shape": rbc_shape,
            "anemia_patches": anemia_patches,
            "wbc_leukemia": leukemia,
            "wbc_formula": wbc_formula,
            "platelets": platelets,
        },
        "verdict": verdict,
        "limitations": [
            "No output is a confirmed diagnosis; every alert requires clinician and laboratory review.",
            "Sickle and oval classifiers were trained on datasets that differ from deployment YOLO crops; probabilities are not clinically calibrated.",
            "AneRBC model was trained on AneRBC-II RGB_segmented multi-cell patches, while deployment patches are unsegmented BCCD image tiles; this is a substantial domain shift.",
            "C-NMC leukemia model was trained on isolated cells; BCCD YOLO WBC crops have a different acquisition and crop distribution. A high ALL probability means ALL-like model signal, not a confirmed blast.",
            "The WBC formula classifier was trained on isolated KU-Optofil/Sysmex DI-60 crops. BCCD YOLO WBC crops have different optics, staining, resolution and framing; 97.6% internal test macro-F1 is not deployment accuracy on BCCD.",
            "The WBC formula is closed-set. A softmax confidence threshold is not a validated out-of-distribution detector, and non-ALL-like does not prove that a crop belongs to one of the five normal differential classes.",
            "Formula percentages use only confidently classified non-ALL-like WBC crops in this single image. Small denominators and subtype-dependent YOLO sensitivity make them model-estimated proportions, not a clinical CBC differential.",
            "Platelet autoencoder has no abnormal/aggregate ground-truth labels. Its score is a reference-distribution outlier only.",
            "Platelet density per megapixel is not a calibrated platelet concentration per microlitre.",
            "Green means configured model thresholds were not exceeded and does not rule out disease.",
        ],
    }
    run_name = safe_run_name(image_path, config.run_name)
    run_dir = prepare_run_directory(config.output_root, run_name, config.overwrite)
    summary = create_summary(report)
    report_path = run_dir / "report.json"
    summary_path = run_dir / "summary.txt"
    annotated_path = run_dir / "annotated.jpg"
    report["artifacts"] = {
        "report_json": str(report_path),
        "summary_txt": str(summary_path),
        "annotated_image": str(annotated_path),
    }
    report["analysis_fingerprint_sha256"] = analysis_fingerprint(report)
    report_contract_errors = validate_pytorch_brain_report(report)
    if report_contract_errors:
        raise SystemExit(
            "PyTorch brain report contract failed:\n- "
            + "\n- ".join(report_contract_errors)
        )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_path.write_text(summary, encoding="utf-8")
    rbc_lookup = {row["cell_id"]: row for row in rbc_rows}
    wbc_lookup = {row["cell_id"]: dict(row) for row in wbc_rows}
    for formula_row in formula_rows:
        wbc_lookup.setdefault(str(formula_row["cell_id"]), {}).update(
            {
                "formula_status": formula_row["formula_status"],
                "accepted_class": formula_row["accepted_class"],
                "predicted_probability": formula_row["predicted_probability"],
            }
        )
    platelet_lookup = {row["cell_id"]: row for row in platelet_rows}
    annotated = draw_annotations(
        image, detections, rbc_lookup, wbc_lookup, platelet_lookup, anemia_rows
    )
    if not imwrite_jpeg(annotated_path, annotated):
        raise SystemExit(f"Could not write annotated output: {annotated_path}")
    artifacts = {
        "run_dir": run_dir,
        "report_json": report_path,
        "summary_txt": summary_path,
        "annotated_image": annotated_path,
    }
    return report, artifacts


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run all HemoScan analytical checkpoints on one full smear image."
    )
    parser.add_argument("image", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--sickle-model", type=Path)
    parser.add_argument("--oval-model", type=Path)
    parser.add_argument("--anemia-model", type=Path)
    parser.add_argument("--leukemia-model", type=Path)
    parser.add_argument("--wbc-formula-model", type=Path)
    parser.add_argument("--platelets-model", type=Path)
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sickle-threshold", type=float, default=0.50)
    parser.add_argument("--oval-threshold", type=float, default=0.50)
    parser.add_argument("--anemia-patch-threshold", type=float, default=0.50)
    parser.add_argument("--leukemia-review-threshold", type=float, default=0.50)
    parser.add_argument("--leukemia-red-threshold", type=float, default=0.50)
    parser.add_argument("--leukemia-formula-gate-threshold", type=float, default=0.50)
    parser.add_argument("--wbc-formula-confidence-threshold", type=float, default=0.50)
    parser.add_argument("--rbc-warning-percent", type=float, default=5.0)
    parser.add_argument("--sickle-warning-percent", type=float, default=1.0)
    parser.add_argument("--rbc-critical-percent", type=float, default=30.0)
    parser.add_argument("--anemia-warning-percent", type=float, default=30.0)
    parser.add_argument("--anemia-critical-percent", type=float, default=80.0)
    parser.add_argument("--platelet-warning-percent", type=float, default=10.0)
    parser.add_argument("--platelet-critical-percent", type=float, default=50.0)
    parser.add_argument("--min-rbc", type=int, default=5)
    parser.add_argument("--min-wbc", type=int, default=1)
    parser.add_argument("--min-formula-wbc", type=int, default=5)
    parser.add_argument("--min-platelets", type=int, default=3)
    parser.add_argument("--min-anemia-patches", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        image_path=args.image,
        output_root=args.output_root,
        run_name=args.run_name,
        device=args.device,
        detector_path=args.detector,
        sickle_path=args.sickle_model,
        oval_path=args.oval_model,
        anemia_path=args.anemia_model,
        leukemia_path=args.leukemia_model,
        wbc_formula_path=args.wbc_formula_model,
        platelets_path=args.platelets_model,
        detector_confidence=args.detector_confidence,
        batch_size=args.batch_size,
        sickle_probability_threshold=args.sickle_threshold,
        oval_probability_threshold=args.oval_threshold,
        anemia_patch_probability_threshold=args.anemia_patch_threshold,
        leukemia_review_probability=args.leukemia_review_threshold,
        leukemia_red_probability=args.leukemia_red_threshold,
        leukemia_formula_gate_probability=args.leukemia_formula_gate_threshold,
        wbc_formula_min_confidence=args.wbc_formula_confidence_threshold,
        rbc_warning_percent=args.rbc_warning_percent,
        sickle_warning_percent=args.sickle_warning_percent,
        rbc_critical_percent=args.rbc_critical_percent,
        anemia_warning_percent=args.anemia_warning_percent,
        anemia_critical_percent=args.anemia_critical_percent,
        platelet_warning_percent=args.platelet_warning_percent,
        platelet_critical_percent=args.platelet_critical_percent,
        min_rbc_detections=args.min_rbc,
        min_wbc_detections=args.min_wbc,
        min_wbc_formula_cells=args.min_formula_wbc,
        min_platelet_detections=args.min_platelets,
        min_anemia_patches=args.min_anemia_patches,
        overwrite=args.overwrite,
    )


def main() -> int:
    args = build_argument_parser().parse_args()
    report, artifacts = run_pipeline(config_from_args(args))
    print(artifacts["summary_txt"].read_text(encoding="utf-8"), end="")
    print(f"JSON: {artifacts['report_json']}")
    print(f"Annotated: {artifacts['annotated_image']}")
    print(f"Final status: {report['verdict']['status']['code']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
