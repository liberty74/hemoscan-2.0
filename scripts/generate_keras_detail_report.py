"""Generate a self-contained interactive HTML detail report for Keras runs.

The generator consumes an existing ``reports/pipeline_keras/*.json`` report and
the original smear image.  It does not load TensorFlow or run inference again.
Every crop and the annotated overview are embedded as base64 data URIs, so the
resulting HTML remains viewable after the source files are moved.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import logging
import math
import re
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


LOGGER = logging.getLogger("hemoscan.keras_html_report")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_ROOT = PROJECT_ROOT / "reports" / "pipeline_keras"
YOLO_CLASS_NAMES = {0: "RBC", 1: "WBC", 2: "Platelets"}
WBC_FORMULA_CLASSES = (
    "Basophil",
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
)
PLATELET_MSE_FALLBACK_THRESHOLD = 0.00629
WBC_FORMULA_RU = {
    "Basophil": "Базофилы",
    "Eosinophil": "Эозинофилы",
    "Lymphocyte": "Лимфоциты",
    "Monocyte": "Моноциты",
    "Neutrophil": "Нейтрофилы",
}


class KerasReportError(RuntimeError):
    """Expected report-generation failure with a user-facing message."""


@dataclass(frozen=True)
class CellRecord:
    """Validated view of one cell while retaining the original expert payload."""

    ordinal: int
    source_id: str
    display_id: str
    yolo_type: str
    class_id: int | None
    confidence: float | None
    bbox_xyxy: tuple[int, int, int, int] | None
    final_status: str
    alerts: tuple[str, ...]
    experts: Mapping[str, Any]
    raw: Mapping[str, Any]


@dataclass(frozen=True)
class CropAsset:
    """A base64 crop or a safe placeholder when an individual crop is invalid."""

    data_uri: str
    width: int
    height: int
    error: str | None = None


class KerasReportGenerator:
    """Object-oriented renderer for detailed Keras Supervisor HTML reports."""

    def __init__(
        self,
        report_path: Path,
        *,
        image_path: Path | None = None,
        output_path: Path | None = None,
        strict_image_hash: bool = True,
        jpeg_quality: int = 90,
        save_annotated_image: bool = True,
    ) -> None:
        self.report_path = report_path.expanduser().resolve()
        self.explicit_image_path = (
            image_path.expanduser().resolve() if image_path is not None else None
        )
        self.output_path = (
            output_path.expanduser().resolve()
            if output_path is not None
            else self.report_path.with_name(f"{self.report_path.stem}_detail.html")
        )
        if self.output_path.suffix.casefold() != ".html":
            raise KerasReportError("Выходной файл --output должен иметь расширение .html.")
        if self.output_path == self.report_path:
            raise KerasReportError("Выходной HTML не может совпадать с исходным JSON-отчётом.")
        if (
            self.explicit_image_path is not None
            and self.output_path == self.explicit_image_path
        ):
            raise KerasReportError("Выходной HTML не может совпадать с исходным снимком.")
        self.strict_image_hash = strict_image_hash
        self.jpeg_quality = jpeg_quality
        self.save_annotated_image = save_annotated_image
        self.warnings: list[str] = []
        self.report: dict[str, Any] = {}
        self.image_path: Path | None = None
        self.image_bgr: np.ndarray | None = None
        self.cells: list[CellRecord] = []
        self.crop_assets: dict[int, CropAsset] = {}

        if not 50 <= jpeg_quality <= 100:
            raise KerasReportError("jpeg_quality должен находиться в диапазоне [50,100].")

    @staticmethod
    def latest_report(report_root: Path = DEFAULT_REPORT_ROOT) -> Path:
        """Return the newest canonical Keras JSON report in ``report_root``."""

        root = report_root.expanduser().resolve()
        if not root.is_dir():
            raise KerasReportError(f"Папка Keras-отчётов не найдена: {root}")
        candidates = sorted(
            (
                path
                for path in root.glob("*.json")
                if not path.name.endswith("_detail.json")
            ),
            key=lambda path: (path.stat().st_mtime_ns, path.name.casefold()),
        )
        if not candidates:
            raise KerasReportError(f"В {root} нет JSON-отчётов Keras Supervisor.")
        return candidates[-1].resolve()

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise KerasReportError(f"JSON-отчёт не найден: {path}")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise KerasReportError(f"Не удалось прочитать JSON {path}: {error}") from error
        if not isinstance(value, dict):
            raise KerasReportError("Корень Keras-отчёта должен быть JSON-объектом.")
        required = {"metadata", "cells_analysis", "summary"}
        missing = sorted(required - set(value))
        if missing:
            raise KerasReportError(
                f"Keras-отчёт не содержит обязательные блоки: {missing}."
            )
        if not isinstance(value["metadata"], dict):
            raise KerasReportError("metadata должен быть JSON-объектом.")
        if not isinstance(value["cells_analysis"], list):
            raise KerasReportError("cells_analysis должен быть JSON-массивом.")
        if not isinstance(value["summary"], dict):
            raise KerasReportError("summary должен быть JSON-объектом.")
        return value

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _imread_unicode(path: Path) -> np.ndarray | None:
        try:
            encoded = np.fromfile(str(path), dtype=np.uint8)
        except OSError:
            return None
        if encoded.size == 0:
            return None
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    @staticmethod
    def _finite_float(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None

    @staticmethod
    def _integer(value: Any) -> int | None:
        numeric = KerasReportGenerator._finite_float(value)
        return int(numeric) if numeric is not None else None

    @staticmethod
    def _escaped(value: Any) -> str:
        return html.escape(str(value), quote=True)

    @staticmethod
    def _normalise_status(value: Any) -> str:
        token = str(value or "").strip().casefold()
        if token == "red":
            return "Red"
        if token == "yellow":
            return "Yellow"
        if token == "green":
            return "Green"
        return "Unknown"

    @staticmethod
    def _mapping(value: Any) -> Mapping[str, Any]:
        return value if isinstance(value, dict) else {}

    @classmethod
    def _probability(cls, model: Mapping[str, Any], class_name: str) -> float | None:
        probabilities = cls._mapping(model.get("probabilities"))
        return cls._finite_float(probabilities.get(class_name))

    def _resolve_image_path(self) -> Path:
        if self.explicit_image_path is not None:
            candidate = self.explicit_image_path
        else:
            metadata_input = self._mapping(self.report["metadata"].get("input"))
            raw_path = metadata_input.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise KerasReportError(
                    "metadata.input.path отсутствует; укажите оригинал через --image."
                )
            candidate = Path(raw_path).expanduser().resolve()
        if not candidate.is_file():
            raise KerasReportError(
                f"Оригинальный снимок не найден: {candidate}. Укажите --image."
            )
        if candidate == self.output_path:
            raise KerasReportError("Выходной HTML не может совпадать с исходным снимком.")
        return candidate

    def _validate_image_contract(self, path: Path, image: np.ndarray) -> None:
        metadata_input = self._mapping(self.report["metadata"].get("input"))
        expected_digest = metadata_input.get("sha256")
        if isinstance(expected_digest, str) and expected_digest:
            actual_digest = self._sha256_file(path)
            if actual_digest.casefold() != expected_digest.casefold():
                message = (
                    "SHA-256 оригинального изображения не совпадает с JSON; "
                    "координаты клеток могут относиться к другому снимку."
                )
                if self.strict_image_hash:
                    raise KerasReportError(message)
                self.warnings.append(message)
        expected_width = self._integer(metadata_input.get("width_px"))
        expected_height = self._integer(metadata_input.get("height_px"))
        actual_height, actual_width = image.shape[:2]
        if (
            expected_width is not None
            and expected_height is not None
            and (expected_width, expected_height) != (actual_width, actual_height)
        ):
            self.warnings.append(
                "Размер изображения расходится с metadata: "
                f"ожидалось {expected_width}x{expected_height}, "
                f"фактически {actual_width}x{actual_height}; bbox ограничены по факту."
            )

    def _parse_bbox(self, value: Any) -> tuple[int, int, int, int] | None:
        if isinstance(value, dict):
            value = [
                value.get("x1", value.get("left")),
                value.get("y1", value.get("top")),
                value.get("x2", value.get("right")),
                value.get("y2", value.get("bottom")),
            ]
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            return None
        numbers = [self._finite_float(item) for item in value]
        if any(item is None for item in numbers):
            return None
        left, top, right, bottom = (int(round(float(item))) for item in numbers)
        return left, top, right, bottom

    def _build_cells(self) -> list[CellRecord]:
        cells: list[CellRecord] = []
        source_ids: set[str] = set()
        for ordinal, raw_value in enumerate(self.report["cells_analysis"], start=1):
            if not isinstance(raw_value, dict):
                raw: Mapping[str, Any] = {}
                self.warnings.append(
                    f"Строка cells_analysis[{ordinal - 1}] не является объектом."
                )
            else:
                raw = raw_value
            source_id = str(raw.get("cell_id") or f"CELL_{ordinal:04d}")
            if source_id in source_ids:
                self.warnings.append(
                    f"Повторяющийся cell_id {source_id!r}; display ID назначен по порядку."
                )
            source_ids.add(source_id)
            yolo = self._mapping(raw.get("yolo"))
            class_id = self._integer(yolo.get("class_id", raw.get("yolo_class")))
            raw_type = yolo.get("type", raw.get("yolo_type"))
            if isinstance(raw_type, str) and raw_type.strip():
                yolo_type = raw_type.strip()
            elif class_id in YOLO_CLASS_NAMES:
                yolo_type = YOLO_CLASS_NAMES[int(class_id)]
            else:
                yolo_type = "Unknown"
            bbox = self._parse_bbox(yolo.get("bbox_xyxy", raw.get("box")))
            alerts_value = raw.get("alerts", [])
            alerts = (
                tuple(str(item) for item in alerts_value)
                if isinstance(alerts_value, list)
                else ()
            )
            experts = self._mapping(raw.get("expert_predictions"))
            cells.append(
                CellRecord(
                    ordinal=ordinal,
                    source_id=source_id,
                    display_id=f"#{ordinal:03d}",
                    yolo_type=yolo_type,
                    class_id=class_id,
                    confidence=self._finite_float(yolo.get("confidence")),
                    bbox_xyxy=bbox,
                    final_status=self._normalise_status(raw.get("final_status")),
                    alerts=alerts,
                    experts=experts,
                    raw=raw,
                )
            )
        return cells

    def _encode_bgr(self, image: np.ndarray, quality: int | None = None) -> str:
        if image.size == 0:
            raise ValueError("Нельзя кодировать пустое изображение.")
        encode_quality = self.jpeg_quality if quality is None else quality
        success, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, int(encode_quality)],
        )
        if not success or encoded.size == 0:
            raise ValueError("cv2.imencode не смог создать JPEG.")
        payload = base64.b64encode(encoded.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{payload}"

    def _placeholder_asset(self, message: str) -> CropAsset:
        canvas = np.full((112, 144, 3), (241, 245, 249), dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (143, 111), (203, 213, 225), 2)
        cv2.putText(
            canvas,
            "CROP",
            (44, 49),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (100, 116, 139),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "UNAVAILABLE",
            (20, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (100, 116, 139),
            1,
            cv2.LINE_AA,
        )
        try:
            uri = self._encode_bgr(canvas, quality=80)
        except Exception:
            # A valid 1x1 transparent GIF is the final no-OpenCV fallback.
            uri = "data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs="
        return CropAsset(uri, canvas.shape[1], canvas.shape[0], message)

    def _extract_crop_asset(self, cell: CellRecord) -> CropAsset:
        if self.image_bgr is None:
            return self._placeholder_asset("original image is unavailable")
        try:
            if cell.bbox_xyxy is None:
                raise ValueError("bbox отсутствует или повреждён")
            left, top, right, bottom = cell.bbox_xyxy
            height, width = self.image_bgr.shape[:2]
            x1 = min(width, max(0, left))
            y1 = min(height, max(0, top))
            x2 = min(width, max(0, right))
            y2 = min(height, max(0, bottom))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"bbox после clipping имеет нулевую площадь: {(x1, y1, x2, y2)}"
                )
            crop = self.image_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                raise ValueError("crop.size == 0")
            uri = self._encode_bgr(crop)
            return CropAsset(uri, int(crop.shape[1]), int(crop.shape[0]))
        except (ValueError, TypeError, OverflowError, cv2.error) as error:
            message = f"{cell.display_id}: не удалось создать кроп — {error}"
            self.warnings.append(message)
            return self._placeholder_asset(str(error))

    @staticmethod
    def _candidate_flag(model: Mapping[str, Any], fallback_probability: float | None) -> bool:
        value = model.get("candidate")
        if isinstance(value, bool):
            return value
        threshold = KerasReportGenerator._finite_float(model.get("threshold"))
        return (
            fallback_probability is not None
            and threshold is not None
            and fallback_probability >= threshold
        )

    def _leukemia_red_candidate(
        self, model: Mapping[str, Any], all_probability: float | None
    ) -> bool:
        """Respect the Supervisor decision, falling back to its recorded threshold."""

        candidate = model.get("red_candidate")
        if isinstance(candidate, bool):
            return candidate
        threshold = self._finite_float(model.get("red_threshold"))
        if threshold is None:
            metadata = self._mapping(self.report.get("metadata"))
            thresholds = self._mapping(metadata.get("thresholds"))
            threshold = self._finite_float(thresholds.get("leukemia_red_probability"))
        if threshold is None:
            threshold = 0.5
        return all_probability is not None and all_probability >= threshold

    def _platelet_threshold(self, model: Mapping[str, Any]) -> float:
        threshold = self._finite_float(model.get("threshold"))
        if threshold is None:
            metadata = self._mapping(self.report.get("metadata"))
            thresholds = self._mapping(metadata.get("thresholds"))
            threshold = self._finite_float(
                thresholds.get("platelet_reconstruction_mse")
            )
        return (
            threshold
            if threshold is not None
            else PLATELET_MSE_FALLBACK_THRESHOLD
        )

    def _cell_visual_severity(self, cell: CellRecord) -> str:
        sickle = self._mapping(cell.experts.get("sickle_model_9"))
        oval = self._mapping(cell.experts.get("oval_model_10"))
        anemia = self._mapping(cell.experts.get("anemia_model_11"))
        leukemia = self._mapping(cell.experts.get("leukemia_model_12"))
        platelet = self._mapping(cell.experts.get("platelet_autoencoder_14"))
        sickle_probability = self._probability(sickle, "sickle")
        oval_probability = self._probability(oval, "oval")
        anemic_probability = self._probability(anemia, "Anemic")
        all_probability = self._probability(leukemia, "all")
        if (
            cell.final_status == "Red"
            or self._candidate_flag(sickle, sickle_probability)
            or self._leukemia_red_candidate(leukemia, all_probability)
        ):
            return "red"
        mse = self._finite_float(platelet.get("reconstruction_mse"))
        platelet_threshold = self._platelet_threshold(platelet)
        platelet_outlier = platelet.get("anomaly_candidate")
        if not isinstance(platelet_outlier, bool):
            platelet_outlier = (
                mse is not None
                and mse > platelet_threshold
            )
        if platelet_outlier:
            return "orange"
        if (
            cell.final_status == "Yellow"
            or self._candidate_flag(oval, oval_probability)
            or self._candidate_flag(anemia, anemic_probability)
        ):
            return "yellow"
        if cell.final_status == "Green":
            return "green"
        return "unknown"

    @staticmethod
    def _rectangles_intersect(
        first: tuple[int, int, int, int], second: tuple[int, int, int, int]
    ) -> bool:
        return not (
            first[2] <= second[0]
            or second[2] <= first[0]
            or first[3] <= second[1]
            or second[3] <= first[1]
        )

    def _annotated_image(self) -> np.ndarray:
        if self.image_bgr is None:
            raise KerasReportError("Невозможно разметить отсутствующее изображение.")
        annotated = self.image_bgr.copy()
        image_height, image_width = annotated.shape[:2]
        thickness = max(2, int(round(max(image_width, image_height) / 900)))
        font_scale = max(0.42, min(0.85, max(image_width, image_height) / 1700))
        used_labels: list[tuple[int, int, int, int]] = []
        colors = {
            "red": (31, 41, 220),
            "yellow": (0, 190, 245),
            "orange": (0, 120, 245),
            "green": (34, 160, 65),
            "unknown": (120, 120, 120),
        }
        for cell in self.cells:
            try:
                if cell.bbox_xyxy is None:
                    continue
                left, top, right, bottom = cell.bbox_xyxy
                left = min(image_width - 1, max(0, left))
                top = min(image_height - 1, max(0, top))
                right = min(image_width - 1, max(0, right))
                bottom = min(image_height - 1, max(0, bottom))
                if right <= left or bottom <= top:
                    continue
                severity = self._cell_visual_severity(cell)
                color = colors[severity]
                cv2.rectangle(
                    annotated,
                    (left, top),
                    (right, bottom),
                    color,
                    thickness,
                )
                label = cell.display_id
                (text_width, text_height), baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    max(1, thickness - 1),
                )
                box_width = text_width + 8
                box_height = text_height + baseline + 7
                candidates = [
                    (left, top - box_height),
                    (left, bottom + 1),
                    (max(0, right - box_width), top - box_height),
                    (left + 2, top + 2),
                ]
                chosen: tuple[int, int, int, int] | None = None
                for candidate_x, candidate_y in candidates:
                    candidate_x = min(max(0, candidate_x), max(0, image_width - box_width))
                    candidate_y = min(max(0, candidate_y), max(0, image_height - box_height))
                    rectangle = (
                        candidate_x,
                        candidate_y,
                        candidate_x + box_width,
                        candidate_y + box_height,
                    )
                    if not any(
                        self._rectangles_intersect(rectangle, used)
                        for used in used_labels
                    ):
                        chosen = rectangle
                        break
                if chosen is None:
                    candidate_x, candidate_y = candidates[-1]
                    candidate_x = min(max(0, candidate_x), max(0, image_width - box_width))
                    candidate_y = min(max(0, candidate_y), max(0, image_height - box_height))
                    chosen = (
                        candidate_x,
                        candidate_y,
                        candidate_x + box_width,
                        candidate_y + box_height,
                    )
                used_labels.append(chosen)
                cv2.rectangle(
                    annotated,
                    (chosen[0], chosen[1]),
                    (chosen[2], chosen[3]),
                    color,
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (chosen[0] + 4, chosen[1] + text_height + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    max(1, thickness - 1),
                    cv2.LINE_AA,
                )
            except (ValueError, TypeError, cv2.error) as error:
                self.warnings.append(
                    f"{cell.display_id}: ошибка нанесения рамки — {error}"
                )
        return annotated

    def _save_annotated(self, image: np.ndarray) -> Path | None:
        if not self.save_annotated_image:
            return None
        path = self.output_path.with_name(f"{self.output_path.stem}_annotated.jpg")
        try:
            success, encoded = cv2.imencode(
                ".jpg",
                image,
                [cv2.IMWRITE_JPEG_QUALITY, 94],
            )
            if not success:
                raise ValueError("cv2.imencode returned false")
            path.parent.mkdir(parents=True, exist_ok=True)
            encoded.tofile(str(path))
            return path
        except (OSError, ValueError, cv2.error) as error:
            self.warnings.append(f"Не удалось сохранить annotated JPEG: {error}")
            return None

    @staticmethod
    def _status_badge(status: str) -> tuple[str, str]:
        if status == "Red":
            return "bg-red-100 text-red-800 ring-red-200", "RED"
        if status == "Yellow":
            return "bg-yellow-100 text-yellow-900 ring-yellow-200", "YELLOW"
        if status == "Green":
            return "bg-green-100 text-green-800 ring-green-200", "GREEN"
        return "bg-slate-100 text-slate-700 ring-slate-200", "N/A"

    @staticmethod
    def _probability_text(value: float | None) -> str:
        return "н/д" if value is None else f"{value:.4f} · {100.0 * value:.1f}%"

    @staticmethod
    def _percent_text(value: Any) -> str:
        numeric = KerasReportGenerator._finite_float(value)
        return "н/д" if numeric is None else f"{numeric:.1f}%"

    def _metric_chip(
        self,
        label: str,
        value: str,
        tone: str = "slate",
    ) -> str:
        tone_classes = {
            "red": "bg-red-50 text-red-800 ring-red-200",
            "yellow": "bg-yellow-50 text-yellow-900 ring-yellow-200",
            "orange": "bg-orange-50 text-orange-800 ring-orange-200",
            "green": "bg-green-50 text-green-800 ring-green-200",
            "blue": "bg-blue-50 text-blue-800 ring-blue-200",
            "slate": "bg-slate-50 text-slate-700 ring-slate-200",
        }
        return (
            f'<span class="metric-chip {tone_classes.get(tone, tone_classes["slate"])}">'
            f'<span class="metric-label">{self._escaped(label)}</span>'
            f'<span class="metric-value">{self._escaped(value)}</span></span>'
        )

    def _expert_html(self, cell: CellRecord) -> str:
        experts = cell.experts
        chips: list[str] = []
        details: list[tuple[str, str]] = []
        if cell.yolo_type.casefold() == "rbc":
            sickle = self._mapping(experts.get("sickle_model_9"))
            oval = self._mapping(experts.get("oval_model_10"))
            anemia = self._mapping(experts.get("anemia_model_11"))
            sickle_probability = self._probability(sickle, "sickle")
            oval_probability = self._probability(oval, "oval")
            anemic_probability = self._probability(anemia, "Anemic")
            chips.extend(
                [
                    self._metric_chip(
                        "ИИ №9 · P(sickle)",
                        self._probability_text(sickle_probability),
                        "red" if self._candidate_flag(sickle, sickle_probability) else "slate",
                    ),
                    self._metric_chip(
                        "ИИ №10 · P(oval)",
                        self._probability_text(oval_probability),
                        "yellow" if self._candidate_flag(oval, oval_probability) else "slate",
                    ),
                    self._metric_chip(
                        "ИИ №11 · P(Anemic)",
                        self._probability_text(anemic_probability),
                        "yellow" if self._candidate_flag(anemia, anemic_probability) else "blue",
                    ),
                ]
            )
            details.extend(
                [
                    ("ИИ №9 класс", str(sickle.get("predicted_class", "н/д"))),
                    ("ИИ №10 класс", str(oval.get("predicted_class", "н/д"))),
                    ("ИИ №11 класс", str(anemia.get("predicted_class", "н/д"))),
                    ("Anemia patch", str(anemia.get("patch_id", "н/д"))),
                ]
            )
        elif cell.yolo_type.casefold() == "wbc":
            leukemia = self._mapping(experts.get("leukemia_model_12"))
            formula = self._mapping(experts.get("wbc_formula_model_13"))
            all_probability = self._probability(leukemia, "all")
            hem_probability = self._probability(leukemia, "hem")
            red_candidate = self._leukemia_red_candidate(
                leukemia, all_probability
            )
            chips.extend(
                [
                    self._metric_chip(
                        "ИИ №12 · P(ALL-like)",
                        self._probability_text(all_probability),
                        "red" if red_candidate else "slate",
                    ),
                    self._metric_chip(
                        "ИИ №12 · P(HEM)",
                        self._probability_text(hem_probability),
                        "green" if not red_candidate else "slate",
                    ),
                ]
            )
            formula_status = str(formula.get("status", "нет результата"))
            accepted_class = formula.get("accepted_class")
            predicted_class = formula.get("predicted_class")
            predicted_probability = self._finite_float(
                formula.get("predicted_probability")
            )
            if formula_status == "classified" and accepted_class:
                formula_result = (
                    f"{accepted_class} · {self._probability_text(predicted_probability)}"
                )
            elif formula_status == "unclassified_low_confidence":
                top_one = (
                    f"; top-1: {predicted_class} · "
                    f"{self._probability_text(predicted_probability)}"
                    if predicted_class
                    else ""
                )
                formula_result = f"Не классифицировано (low confidence{top_one})"
            elif formula_status == "excluded_all_like":
                formula_result = "Исключено: ALL-like gate"
            else:
                formula_result = formula_status
            chips.append(
                self._metric_chip(
                    "ИИ №13 · WBC",
                    formula_result,
                    "blue" if formula_status == "classified" else "yellow",
                )
            )
            details.extend(
                [
                    ("Leukemia status", str(leukemia.get("predicted_class", "н/д"))),
                    ("Formula status", formula_status),
                ]
            )
            formula_probabilities = self._mapping(formula.get("probabilities"))
            for class_name in WBC_FORMULA_CLASSES:
                value = self._finite_float(formula_probabilities.get(class_name))
                if value is not None:
                    details.append(
                        (
                            f"P({WBC_FORMULA_RU[class_name]})",
                            self._probability_text(value),
                        )
                    )
        elif cell.yolo_type.casefold() in ("platelet", "platelets"):
            platelet = self._mapping(experts.get("platelet_autoencoder_14"))
            mse = self._finite_float(platelet.get("reconstruction_mse"))
            threshold = self._platelet_threshold(platelet)
            candidate = platelet.get("anomaly_candidate")
            if not isinstance(candidate, bool):
                candidate = mse is not None and mse > threshold
            mse_text = "н/д" if mse is None else f"{mse:.8f}"
            threshold_text = f"{threshold:.8f}"
            chips.append(
                self._metric_chip(
                    "ИИ №14 · reconstruction MSE",
                    mse_text,
                    "orange" if candidate else "green",
                )
            )
            details.extend(
                [
                    ("MSE threshold", threshold_text),
                    (
                        "Отношение MSE/threshold",
                        (
                            f"{mse / threshold:.2f}×"
                            if mse is not None and threshold not in (None, 0.0)
                            else "н/д"
                        ),
                    ),
                    ("Интерпретация", "outlier score, не вероятность"),
                ]
            )
        else:
            chips.append(self._metric_chip("Эксперты", "нет применимого результата"))

        if cell.alerts:
            details.append(("Alerts", ", ".join(cell.alerts)))
        details_html = "".join(
            f"<dt>{self._escaped(label)}</dt><dd>{self._escaped(value)}</dd>"
            for label, value in details
        )
        if not details_html:
            details_html = "<dt>Данные</dt><dd>Нет экспертных оценок</dd>"
        return (
            '<div class="metric-wrap">'
            + "".join(chips)
            + "</div>"
            '<details class="expert-details"><summary>Все оценки</summary>'
            f'<dl class="score-list">{details_html}</dl></details>'
        )

    def _status_for_banner(self) -> str:
        summary_status = self._normalise_status(self.report["summary"].get("status"))
        # Smear-level aggregation (critical percentages and minimum-count
        # safeguards) belongs to Supervisor. Per-cell severity only colors rows.
        if summary_status in {"Red", "Yellow", "Green"}:
            return summary_status
        severities = {self._cell_visual_severity(cell) for cell in self.cells}
        if "red" in severities:
            return "Red"
        if severities.intersection({"yellow", "orange"}):
            return "Yellow"
        if severities == {"green"}:
            return "Green"
        return "Yellow"

    def _banner_html(self, status: str) -> str:
        if status == "Red":
            title = "RED — Критическая модельная тревога — срочная ручная проверка"
            subtitle = (
                "Обнаружен критический ALL-like/бластный либо RBC shape-сигнал. "
                "Не интерпретировать как подтверждённый диагноз."
            )
            css = "status-banner status-red"
        elif status == "Yellow":
            title = "YELLOW — Требуется ручная проверка"
            subtitle = (
                "Выявлены модельные отклонения или недостаточный объём данных для "
                "надёжной агрегации."
            )
            css = "status-banner status-yellow"
        else:
            title = "GREEN — Критические модельные пороги не превышены"
            subtitle = "Green не исключает заболевание и не заменяет ручную микроскопию."
            css = "status-banner status-green"
        return (
            f'<section class="{css}" aria-label="Главный статус">'
            f'<div class="status-title">{self._escaped(title)}</div>'
            f'<div class="status-subtitle">{self._escaped(subtitle)}</div></section>'
        )

    def _cards_html(self) -> str:
        summary = self._mapping(self.report.get("summary"))
        detected = self._mapping(summary.get("detected_cells"))
        formula = self._mapping(summary.get("wbc_formula"))
        anemia = self._mapping(summary.get("anemia_patches"))
        total = self._integer(detected.get("total"))
        if total is None:
            total = len(self.cells)
        values = [
            ("Всего YOLO", str(total), "Все post-NMS детекции"),
            ("RBC", str(self._integer(detected.get("RBC")) or 0), "Эритроциты"),
            ("WBC", str(self._integer(detected.get("WBC")) or 0), "Лейкоциты"),
            (
                "Platelets",
                str(self._integer(detected.get("Platelets")) or 0),
                "Детекции, не PLT/µL",
            ),
            (
                "Формула: знаменатель",
                str(self._integer(formula.get("classified_count")) or 0),
                "Уверенно классифицированные non-ALL-like WBC",
            ),
        ]
        cards = "".join(
            '<article class="stat-card">'
            f'<div class="stat-label">{self._escaped(label)}</div>'
            f'<div class="stat-value">{self._escaped(value)}</div>'
            f'<div class="stat-help">{self._escaped(help_text)}</div>'
            "</article>"
            for label, value, help_text in values
        )
        anemia_percent = self._percent_text(anemia.get("anemic_candidate_percent"))
        selected = self._integer(anemia.get("selected_patch_count")) or 0
        return (
            f'<section class="stats-grid" aria-label="Счётчики">{cards}</section>'
            '<div class="submetric-line">'
            f'<span><strong>Анемия:</strong> Anemic-патчи {anemia_percent} '
            f'(n={selected})</span>'
            '<span><strong>Важно:</strong> это модельная patch-оценка, не CBC.</span>'
            "</div>"
        )

    def _reasons_html(self) -> str:
        summary = self._mapping(self.report.get("summary"))
        reasons = summary.get("reasons")
        if not isinstance(reasons, list) or not reasons:
            reasons = [
                {
                    "severity": summary.get("status", "Unknown"),
                    "message_ru": "Причины статуса отсутствуют в исходном JSON.",
                    "code": "NO_REASON_DATA",
                }
            ]
        rendered: list[str] = []
        for reason in reasons:
            reason_map = self._mapping(reason)
            severity = self._normalise_status(reason_map.get("severity"))
            color = {
                "Red": "reason-red",
                "Yellow": "reason-yellow",
                "Green": "reason-green",
            }.get(severity, "reason-gray")
            rendered.append(
                f'<li class="reason-item {color}"><span class="reason-dot"></span>'
                '<div><div class="reason-message">'
                f'{self._escaped(reason_map.get("message_ru", "н/д"))}</div>'
                f'<div class="reason-code">{self._escaped(reason_map.get("code", ""))}'
                "</div></div></li>"
            )
        conclusion = summary.get(
            "clinical_conclusion",
            "Исследовательская сводка; требуется проверка специалистом.",
        )
        return (
            '<section class="panel"><div class="section-heading">'
            '<div><h2>Итоговый вердикт и причины</h2>'
            '<p>Агрегация сигналов Keras Supervisor</p></div></div>'
            f'<ul class="reason-list">{"".join(rendered)}</ul>'
            f'<div class="clinical-note">{self._escaped(conclusion)}</div></section>'
        )

    def _formula_html(self) -> str:
        summary = self._mapping(self.report.get("summary"))
        formula = self._mapping(summary.get("wbc_formula"))
        percentages = self._mapping(formula.get("class_percentages"))
        classified = self._integer(formula.get("classified_count")) or 0
        rows: list[str] = []
        colors = {
            "Basophil": "#8b5cf6",
            "Eosinophil": "#ec4899",
            "Lymphocyte": "#3b82f6",
            "Monocyte": "#f59e0b",
            "Neutrophil": "#10b981",
        }
        for class_name in WBC_FORMULA_CLASSES:
            value = self._finite_float(percentages.get(class_name))
            width = min(100.0, max(0.0, value or 0.0))
            rendered = "н/д" if value is None else f"{value:.1f}%"
            rows.append(
                '<div class="formula-row">'
                f'<div class="formula-label">{self._escaped(WBC_FORMULA_RU[class_name])}</div>'
                '<div class="formula-track"><div class="formula-fill" '
                f'style="width:{width:.3f}%;background:{colors[class_name]}"></div></div>'
                f'<div class="formula-value">{self._escaped(rendered)}</div></div>'
            )
        excluded = self._integer(formula.get("blast_gate_excluded_count")) or 0
        low_conf = self._integer(formula.get("low_confidence_unclassified_count")) or 0
        return (
            '<details class="panel collapsible" open><summary>'
            '<span><strong>Лейкоцитарная формула</strong> '
            f'<small>знаменатель n={classified}</small></span><span>Показать / скрыть</span>'
            '</summary><div class="formula-grid">'
            f'{"".join(rows)}</div><div class="formula-foot">'
            f'Исключено ALL-like gate: {excluded} · Low confidence: {low_conf}. '
            'Проценты не являются клинической CBC-формулой.</div></details>'
        )

    def _warnings_html(self) -> str:
        if not self.warnings:
            return ""
        items = "".join(
            f"<li>{self._escaped(message)}</li>" for message in self.warnings
        )
        return (
            '<details class="warning-box"><summary>Технические предупреждения '
            f'({len(self.warnings)})</summary><ul>{items}</ul></details>'
        )

    def _table_rows_html(self) -> str:
        if not self.cells:
            return (
                '<tr class="empty-row"><td colspan="5">YOLO не обнаружила клеток; '
                "детальная таблица пуста.</td></tr>"
            )
        rows: list[str] = []
        for cell in self.cells:
            asset = self.crop_assets[cell.ordinal]
            severity = self._cell_visual_severity(cell)
            row_class = f"row-{severity}"
            status_classes, status_text = self._status_badge(cell.final_status)
            filter_status = {
                "red": "red",
                "yellow": "yellow",
                "orange": "yellow",
                "green": "green",
            }.get(severity, cell.final_status.casefold())
            yolo_confidence = (
                "н/д" if cell.confidence is None else f"{cell.confidence:.3f}"
            )
            bbox_text = (
                "н/д"
                if cell.bbox_xyxy is None
                else ", ".join(str(value) for value in cell.bbox_xyxy)
            )
            crop_note = (
                f'<div class="crop-error">{self._escaped(asset.error)}</div>'
                if asset.error
                else f'<div class="crop-size">{asset.width}×{asset.height}px</div>'
            )
            type_filter = cell.yolo_type.casefold()
            alert_filter = "1" if cell.alerts or severity in ("red", "yellow", "orange") else "0"
            search_text = " ".join(
                [
                    cell.display_id,
                    cell.source_id,
                    cell.yolo_type,
                    " ".join(cell.alerts),
                    json.dumps(cell.experts, ensure_ascii=False, default=str),
                ]
            ).casefold()
            rows.append(
                f'<tr class="cell-row {row_class}" data-status="{self._escaped(filter_status)}" '
                f'data-type="{self._escaped(type_filter)}" data-alert="{alert_filter}" '
                f'data-search="{self._escaped(search_text)}">'
                '<th scope="row"><div class="cell-id">'
                f'{self._escaped(cell.display_id)}</div><div class="source-id">'
                f'{self._escaped(cell.source_id)}</div></th>'
                '<td><button class="image-button js-open-image" type="button" '
                f'aria-label="Увеличить кроп {self._escaped(cell.display_id)}">'
                f'<img class="crop-thumb" src="{asset.data_uri}" '
                f'alt="Кроп {self._escaped(cell.display_id)}" loading="lazy"></button>'
                f'{crop_note}</td>'
                '<td><span class="type-badge">'
                f'{self._escaped(cell.yolo_type)}</span><dl class="mini-dl">'
                f'<dt>YOLO confidence</dt><dd>{self._escaped(yolo_confidence)}</dd>'
                f'<dt>class_id</dt><dd>{self._escaped(cell.class_id if cell.class_id is not None else "н/д")}</dd>'
                f'<dt>bbox</dt><dd>{self._escaped(bbox_text)}</dd></dl></td>'
                f'<td>{self._expert_html(cell)}</td>'
                '<td><span class="status-badge '
                f'{status_classes}">{status_text}</span>'
                f'<div class="alert-list">{self._escaped(", ".join(cell.alerts) or "Без alert-флагов")}</div></td>'
                "</tr>"
            )
        return "".join(rows)

    def _render_html(self, annotated_data_uri: str) -> str:
        metadata = self._mapping(self.report.get("metadata"))
        metadata_input = self._mapping(metadata.get("input"))
        status = self._status_for_banner()
        banner = self._banner_html(status)
        cards = self._cards_html()
        reasons = self._reasons_html()
        formula = self._formula_html()
        warnings = self._warnings_html()
        table_rows = self._table_rows_html()
        report_title = f"HemoScan AI · Детальный Keras-разбор · {self.report_path.stem}"
        created_at = metadata.get("created_at_utc", "н/д")
        image_name = Path(str(metadata_input.get("path", "smear"))).name
        nonce = secrets.token_urlsafe(18)

        template = r'''<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'nonce-__NONCE__'; base-uri 'none'; form-action 'none'; object-src 'none'">
  <title>__TITLE__</title>
  <style>
    /* Self-contained precompiled Tailwind CSS utility subset + report components. */
    :root{--bg:#f4f7fb;--panel:#fff;--border:#dce3ee;--ink:#172033;--muted:#64748b;--navy:#17243b;--shadow:0 8px 26px rgba(15,23,42,.07)}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}
    button,input,select{font:inherit}.container{max-width:1500px;margin:0 auto;padding:24px}.header{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;margin-bottom:18px}.header h1{font-size:clamp(1.45rem,2.8vw,2.2rem);margin:0}.header p{margin:.35rem 0 0;color:var(--muted)}.header-meta{text-align:right;color:var(--muted);font-size:.82rem;overflow-wrap:anywhere}
    .status-banner{border-radius:18px;padding:22px 25px;margin:0 0 16px;border:1px solid;box-shadow:var(--shadow)}.status-title{font-size:clamp(1.2rem,2.3vw,1.85rem);font-weight:850;letter-spacing:.01em}.status-subtitle{margin-top:5px;font-weight:550}.status-red{background:#fee2e2;border-color:#fca5a5;color:#7f1d1d}.status-yellow{background:#fef3c7;border-color:#fbbf24;color:#713f12}.status-green{background:#dcfce7;border-color:#86efac;color:#14532d}
    .disclaimer{background:#fff7ed;border:2px solid #fb923c;color:#7c2d12;border-radius:14px;padding:15px 18px;margin:16px 0;display:flex;gap:12px}.disclaimer strong{display:block}.disclaimer-icon{font-size:1.35rem}
    .stats-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:13px;margin:17px 0}.stat-card,.panel{background:var(--panel);border:1px solid var(--border);border-radius:14px;box-shadow:var(--shadow)}.stat-card{padding:17px}.stat-label{font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:750}.stat-value{font-size:1.8rem;font-weight:850;margin:.22rem 0}.stat-help{font-size:.76rem;color:var(--muted)}.submetric-line{display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;background:#eef6ff;border:1px solid #bfdbfe;color:#1e3a5f;border-radius:12px;padding:10px 14px;margin:-5px 0 17px;font-size:.88rem}
    .panel{padding:19px;margin:16px 0}.section-heading{display:flex;justify-content:space-between;align-items:center;gap:14px;margin-bottom:12px}.section-heading h2{margin:0;font-size:1.15rem}.section-heading p{margin:.2rem 0 0;color:var(--muted);font-size:.84rem}.reason-list{list-style:none;padding:0;margin:0;display:grid;gap:8px}.reason-item{display:flex;gap:10px;border:1px solid;border-radius:11px;padding:10px 12px}.reason-dot{width:10px;height:10px;border-radius:999px;margin-top:6px;flex:none}.reason-red{background:#fff1f2;border-color:#fecdd3}.reason-red .reason-dot{background:#dc2626}.reason-yellow{background:#fffbeb;border-color:#fde68a}.reason-yellow .reason-dot{background:#d97706}.reason-green{background:#f0fdf4;border-color:#bbf7d0}.reason-green .reason-dot{background:#16a34a}.reason-gray{background:#f8fafc;border-color:#e2e8f0}.reason-gray .reason-dot{background:#64748b}.reason-message{font-weight:650}.reason-code{font-size:.72rem;color:var(--muted);margin-top:2px}.clinical-note{margin-top:12px;padding:10px 12px;background:#f8fafc;border-left:4px solid #64748b;border-radius:8px;color:#475569}
    details.collapsible{padding:0}details.collapsible>summary{cursor:pointer;display:flex;justify-content:space-between;padding:17px 19px;list-style:none}details.collapsible>summary::-webkit-details-marker{display:none}details.collapsible>summary small{color:var(--muted);font-weight:500}.formula-grid{padding:0 19px 14px;display:grid;gap:9px}.formula-row{display:grid;grid-template-columns:130px 1fr 60px;gap:10px;align-items:center}.formula-label{font-size:.85rem}.formula-track{height:10px;background:#e2e8f0;border-radius:999px;overflow:hidden}.formula-fill{height:100%;border-radius:999px}.formula-value{text-align:right;font-variant-numeric:tabular-nums;font-weight:700;font-size:.84rem}.formula-foot{border-top:1px solid var(--border);padding:11px 19px;color:var(--muted);font-size:.8rem}
    .overview{background:var(--panel);border:1px solid var(--border);border-radius:14px;box-shadow:var(--shadow);padding:18px;margin:16px 0}.overview summary{cursor:pointer;font-weight:750}.overview-image-wrap{display:flex;justify-content:center;margin-top:14px;background:#0f172a;border-radius:12px;padding:10px}.overview-image-button{border:0;padding:0;background:transparent;cursor:zoom-in;max-width:100%}.overview-image{display:block;max-width:100%;max-height:78vh;border-radius:8px}
    .warning-box{background:#fff7ed;border:1px solid #fdba74;color:#7c2d12;border-radius:12px;padding:11px 14px;margin:15px 0}.warning-box summary{cursor:pointer;font-weight:750}.warning-box ul{margin:8px 0 0;padding-left:20px}
    .toolbar{position:sticky;top:0;z-index:20;background:rgba(244,247,251,.94);backdrop-filter:blur(10px);display:flex;gap:10px;align-items:center;flex-wrap:wrap;padding:10px 0}.search{min-width:230px;flex:1;border:1px solid #cbd5e1;border-radius:10px;padding:9px 11px;background:#fff}.select,.filter-button{border:1px solid #cbd5e1;border-radius:10px;padding:9px 11px;background:#fff;color:#334155}.filter-button{cursor:pointer;font-weight:650}.filter-button.active{background:#1e293b;color:#fff;border-color:#1e293b}.visible-counter{color:var(--muted);font-size:.84rem;margin-left:auto}
    .table-panel{background:#fff;border:1px solid var(--border);border-radius:14px;box-shadow:var(--shadow);overflow:hidden;margin:16px 0}.table-scroll{overflow:auto;max-height:78vh}.cell-table{border-collapse:separate;border-spacing:0;width:100%;min-width:1080px}.cell-table caption{text-align:left;padding:17px 18px;font-size:1.1rem;font-weight:800}.cell-table thead th{position:sticky;top:0;z-index:10;background:var(--navy);color:#fff;padding:12px;text-align:left;font-size:.78rem;letter-spacing:.025em}.cell-table th,.cell-table td{border-bottom:1px solid #e5eaf2;padding:12px;vertical-align:top}.cell-table tbody tr{transition:filter .15s,transform .15s}.cell-table tbody tr:hover{filter:brightness(.985)}.row-red{background:#fff1f2;box-shadow:inset 5px 0 #dc2626}.row-yellow{background:#fffbeb;box-shadow:inset 5px 0 #eab308}.row-orange{background:#fff7ed;box-shadow:inset 5px 0 #f97316}.row-green{background:#f8fff9;box-shadow:inset 5px 0 #22c55e}.row-unknown{background:#f8fafc;box-shadow:inset 5px 0 #94a3b8}.empty-row td{text-align:center;padding:34px;color:var(--muted)}.cell-id{font-size:1rem;font-weight:850}.source-id{font-size:.7rem;color:var(--muted);margin-top:3px;overflow-wrap:anywhere}.image-button{border:0;padding:0;background:transparent;cursor:zoom-in}.crop-thumb{width:112px;height:112px;object-fit:cover;border-radius:10px;border:1px solid #cbd5e1;background:#f1f5f9}.crop-size,.crop-error{font-size:.68rem;color:var(--muted);margin-top:4px;max-width:130px}.crop-error{color:#b45309}.type-badge,.status-badge{display:inline-flex;align-items:center;border-radius:999px;padding:4px 9px;font-size:.75rem;font-weight:800;box-shadow:0 0 0 1px currentColor inset}.type-badge{background:#e0f2fe;color:#075985}.mini-dl{display:grid;grid-template-columns:auto 1fr;gap:2px 7px;font-size:.7rem;margin:8px 0 0}.mini-dl dt{color:var(--muted)}.mini-dl dd{margin:0;overflow-wrap:anywhere}.metric-wrap{display:flex;flex-wrap:wrap;gap:5px}.metric-chip{display:inline-flex;flex-direction:column;border-radius:9px;padding:5px 7px;box-shadow:0 0 0 1px currentColor inset}.metric-label{font-size:.66rem;font-weight:750;opacity:.8}.metric-value{font-size:.73rem;font-weight:750;font-variant-numeric:tabular-nums}.expert-details{margin-top:7px}.expert-details summary{cursor:pointer;color:#334155;font-size:.77rem;font-weight:700}.score-list{display:grid;grid-template-columns:minmax(120px,auto) 1fr;gap:3px 8px;font-size:.72rem;margin:7px 0 0}.score-list dt{color:var(--muted)}.score-list dd{margin:0;overflow-wrap:anywhere}.alert-list{font-size:.68rem;color:var(--muted);margin-top:8px;max-width:155px;overflow-wrap:anywhere}
    .source-id,.crop-size,.crop-error{font-size:.75rem}.type-badge,.status-badge{font-size:.78rem}.mini-dl,.metric-label{font-size:.78rem}.metric-value{font-size:.82rem}.score-list{font-size:.8rem}.alert-list{font-size:.78rem;max-width:180px}
    .bg-red-100{background:#fee2e2}.text-red-800{color:#991b1b}.ring-red-200{box-shadow:0 0 0 1px #fecaca inset}.bg-yellow-100{background:#fef3c7}.text-yellow-900{color:#713f12}.ring-yellow-200{box-shadow:0 0 0 1px #fde68a inset}.bg-green-100{background:#dcfce7}.text-green-800{color:#166534}.ring-green-200{box-shadow:0 0 0 1px #bbf7d0 inset}.bg-slate-100{background:#f1f5f9}.text-slate-700{color:#334155}.ring-slate-200{box-shadow:0 0 0 1px #e2e8f0 inset}.bg-red-50{background:#fff1f2}.bg-yellow-50{background:#fffbeb}.bg-orange-50{background:#fff7ed}.text-orange-800{color:#9a3412}.ring-orange-200{box-shadow:0 0 0 1px #fed7aa inset}.bg-green-50{background:#f0fdf4}.bg-blue-50{background:#eff6ff}.text-blue-800{color:#1e40af}.ring-blue-200{box-shadow:0 0 0 1px #bfdbfe inset}.bg-slate-50{background:#f8fafc}
    .modal{position:fixed;inset:0;z-index:100;background:rgba(2,6,23,.9);display:none;align-items:center;justify-content:center;padding:28px}.modal.open{display:flex}.modal img{max-width:96vw;max-height:92vh;object-fit:contain;border-radius:10px}.modal-close{position:absolute;right:22px;top:18px;border:1px solid #64748b;background:#0f172a;color:#fff;border-radius:999px;width:42px;height:42px;cursor:pointer;font-size:1.25rem}.footer{margin:22px 0;color:var(--muted);font-size:.76rem;text-align:center}.hidden{display:none!important}:focus-visible{outline:3px solid #38bdf8;outline-offset:2px}
    @media(max-width:1050px){.stats-grid{grid-template-columns:repeat(3,minmax(0,1fr))}}@media(max-width:700px){.container{padding:12px}.header{display:block}.header-meta{text-align:left;margin-top:8px}.stats-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.formula-row{grid-template-columns:100px 1fr 48px}.toolbar{position:static}.visible-counter{width:100%;margin-left:0}.status-banner{padding:17px}.disclaimer{font-size:.86rem}}
    @media print{body{background:#fff}.container{max-width:none;padding:0}.toolbar,.modal{display:none!important}.panel,.stat-card,.table-panel,.overview{box-shadow:none}.table-scroll{overflow:visible;max-height:none}.cell-table{min-width:0;font-size:8pt}.cell-table thead th{position:static}.crop-thumb{width:70px;height:70px}.status-banner{break-inside:avoid}}
  </style>
</head>
<body>
<main class="container">
  <header class="header">
    <div><h1>__TITLE__</h1><p>Интерактивный автономный отчёт по моделям Keras №8–14</p></div>
    <div class="header-meta"><div>Снимок: __IMAGE_NAME__</div><div>Создан pipeline: __CREATED_AT__</div><div>Источник JSON: __REPORT_NAME__</div></div>
  </header>
  __BANNER__
  <aside class="disclaimer"><div class="disclaimer-icon">⚠</div><div><strong>Research use only.</strong> Отчёт содержит медицинские изображения и модельные оценки. Он не является диагнозом, не заменяет врача, ручную микроскопию, общий анализ крови, проточную цитометрию или иные подтверждающие исследования.</div></aside>
  __CARDS__
  __REASONS__
  __FORMULA__
  <details class="overview" open><summary>Глобальный размеченный снимок — ID совпадают с таблицей</summary><div class="overview-image-wrap"><button class="overview-image-button js-open-image" type="button" aria-label="Увеличить глобальный размеченный снимок"><img class="overview-image" src="__ANNOTATED_URI__" alt="Размеченный снимок мазка с глобальными ID клеток"></button></div></details>
  __WARNINGS__
  <section aria-labelledby="cells-title">
    <div class="toolbar" role="search" aria-label="Фильтры клеток">
      <input id="cell-search" class="search" type="search" placeholder="Поиск по ID, типу, alert или классу..." aria-label="Поиск клеток">
      <select id="type-filter" class="select" aria-label="Тип клетки"><option value="all">Все типы</option><option value="rbc">RBC</option><option value="wbc">WBC</option><option value="platelets">Platelets</option></select>
      <button class="filter-button active" data-status-filter="all" type="button" aria-pressed="true">Все</button><button class="filter-button" data-status-filter="red" type="button" aria-pressed="false">Red</button><button class="filter-button" data-status-filter="yellow" type="button" aria-pressed="false">Yellow</button><button class="filter-button" data-status-filter="green" type="button" aria-pressed="false">Green</button><button id="alerts-only" class="filter-button" type="button" aria-pressed="false">Только alerts</button>
      <span id="visible-counter" class="visible-counter" aria-live="polite"></span>
    </div>
    <div class="table-panel"><div class="table-scroll" role="region" aria-label="Детальная таблица клеток" tabindex="0"><table class="cell-table"><caption id="cells-title">Детальная таблица клеток</caption><thead><tr><th scope="col">ID клетки</th><th scope="col">Кроп</th><th scope="col">Тип по YOLO</th><th scope="col">Оценки экспертных ИИ (Keras)</th><th scope="col">Финальный статус</th></tr></thead><tbody id="cell-table-body">__TABLE_ROWS__</tbody></table></div></div>
  </section>
  <footer class="footer">HemoScan AI · Keras detailed report · Все изображения встроены в HTML как base64 · Файл автономен и не обращается к сети.</footer>
</main>
<div id="image-modal" class="modal" role="dialog" aria-modal="true" aria-label="Увеличенное изображение"><button id="modal-close" class="modal-close" type="button" aria-label="Закрыть">×</button><img id="modal-image" src="data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=" alt="Увеличенное медицинское изображение"></div>
<script nonce="__NONCE__">
(()=>{'use strict';const rows=[...document.querySelectorAll('.cell-row')],search=document.getElementById('cell-search'),type=document.getElementById('type-filter'),buttons=[...document.querySelectorAll('[data-status-filter]')],alerts=document.getElementById('alerts-only'),counter=document.getElementById('visible-counter');let status='all',alertsOnly=false;function apply(){const q=search.value.trim().toLocaleLowerCase('ru');let shown=0;rows.forEach(row=>{const okStatus=status==='all'||row.dataset.status===status,okType=type.value==='all'||row.dataset.type===type.value,okAlert=!alertsOnly||row.dataset.alert==='1',okSearch=!q||row.dataset.search.includes(q),visible=okStatus&&okType&&okAlert&&okSearch;row.classList.toggle('hidden',!visible);if(visible)shown++;});counter.textContent=`Показано ${shown} из ${rows.length}`;}buttons.forEach(button=>button.addEventListener('click',()=>{status=button.dataset.statusFilter;buttons.forEach(item=>{const selected=item===button;item.classList.toggle('active',selected);item.setAttribute('aria-pressed',String(selected));});apply();}));alerts.addEventListener('click',()=>{alertsOnly=!alertsOnly;alerts.setAttribute('aria-pressed',String(alertsOnly));alerts.classList.toggle('active',alertsOnly);apply();});search.addEventListener('input',apply);type.addEventListener('change',apply);const modal=document.getElementById('image-modal'),modalImage=document.getElementById('modal-image'),close=document.getElementById('modal-close');let modalOpener=null;document.querySelectorAll('.js-open-image').forEach(item=>item.addEventListener('click',()=>{const image=item.tagName==='IMG'?item:item.querySelector('img');if(!image)return;modalOpener=item;modalImage.src=image.src;modal.classList.add('open');close.focus();}));function closeModal(){if(!modal.classList.contains('open'))return;modal.classList.remove('open');modalImage.removeAttribute('src');if(modalOpener){modalOpener.focus();modalOpener=null;}}close.addEventListener('click',closeModal);modal.addEventListener('click',event=>{if(event.target===modal)closeModal();});document.addEventListener('keydown',event=>{if(event.key==='Escape')closeModal();if(event.key==='Tab'&&modal.classList.contains('open')){event.preventDefault();close.focus();}});apply();})();
</script>
</body></html>'''
        replacements = {
            "__NONCE__": nonce,
            "__TITLE__": self._escaped(report_title),
            "__IMAGE_NAME__": self._escaped(image_name),
            "__CREATED_AT__": self._escaped(created_at),
            "__REPORT_NAME__": self._escaped(self.report_path.name),
            "__BANNER__": banner,
            "__CARDS__": cards,
            "__REASONS__": reasons,
            "__FORMULA__": formula,
            "__ANNOTATED_URI__": annotated_data_uri,
            "__WARNINGS__": warnings,
            "__TABLE_ROWS__": table_rows,
        }
        for marker, value in replacements.items():
            template = template.replace(marker, value)
        return template

    def generate(self) -> Path:
        """Load, validate, render and atomically publish the HTML report."""

        LOGGER.info("Шаг 1/5: чтение Keras JSON %s", self.report_path)
        self.report = self._read_json(self.report_path)
        LOGGER.info("Шаг 2/5: загрузка и проверка оригинального снимка...")
        self.image_path = self._resolve_image_path()
        self.image_bgr = self._imread_unicode(self.image_path)
        if self.image_bgr is None or self.image_bgr.size == 0:
            raise KerasReportError(f"OpenCV не смог декодировать {self.image_path}")
        if self.image_bgr.ndim != 3 or self.image_bgr.shape[2] != 3:
            raise KerasReportError(
                f"Ожидалось цветное изображение HxWx3, получено {self.image_bgr.shape}."
            )
        self._validate_image_contract(self.image_path, self.image_bgr)
        self.cells = self._build_cells()

        LOGGER.info("Шаг 3/5: нарезка и base64-кодирование %d клеток...", len(self.cells))
        self.crop_assets = {
            cell.ordinal: self._extract_crop_asset(cell) for cell in self.cells
        }
        LOGGER.info("Шаг 4/5: генерация глобального annotated-снимка #001…")
        annotated = self._annotated_image()
        annotated_data_uri = self._encode_bgr(annotated, quality=92)
        annotated_path = self._save_annotated(annotated)

        LOGGER.info("Шаг 5/5: сборка автономного HTML...")
        rendered = self._render_html(annotated_data_uri)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output_path.with_name(f".{self.output_path.name}.tmp")
        try:
            temporary.write_text(rendered, encoding="utf-8")
            temporary.replace(self.output_path)
        except OSError as error:
            temporary.unlink(missing_ok=True)
            raise KerasReportError(
                f"Не удалось атомарно сохранить HTML {self.output_path}: {error}"
            ) from error
        LOGGER.info("HTML: %s", self.output_path)
        if annotated_path is not None:
            LOGGER.info("Annotated JPEG: %s", annotated_path)
        if self.warnings:
            LOGGER.warning("Отчёт создан с предупреждениями: %d", len(self.warnings))
        return self.output_path


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a self-contained interactive HTML detail report from an "
            "existing HemoScan Keras Supervisor JSON."
        )
    )
    parser.add_argument(
        "report",
        type=Path,
        nargs="?",
        help="JSON из reports/pipeline_keras; по умолчанию выбирается самый новый.",
    )
    parser.add_argument("--image", type=Path, help="Явный путь к оригинальному снимку.")
    parser.add_argument("--output", type=Path, help="Путь итогового .html.")
    parser.add_argument(
        "--allow-image-mismatch",
        action="store_true",
        help="Разрешить несовпадение SHA-256 оригинала с metadata (опасно для bbox).",
    )
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument(
        "--no-save-annotated",
        action="store_true",
        help="Не сохранять отдельный annotated JPEG; в HTML он всё равно встроен.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        report_path = args.report or KerasReportGenerator.latest_report()
        generator = KerasReportGenerator(
            report_path,
            image_path=args.image,
            output_path=args.output,
            strict_image_hash=not args.allow_image_mismatch,
            jpeg_quality=args.jpeg_quality,
            save_annotated_image=not args.no_save_annotated,
        )
        output = generator.generate()
    except KerasReportError as error:
        LOGGER.error("Генерация остановлена: %s", error)
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("Генерация прервана пользователем.")
        return 130
    except Exception:
        LOGGER.exception("Непредвиденная ошибка генератора HTML.")
        return 3
    print(f"HTML report: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
