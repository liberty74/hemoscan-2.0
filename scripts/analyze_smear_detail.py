"""Detailed, object-oriented inspection of one blood-smear image.

This module deliberately reuses :func:`pipeline_supervisor.run_pipeline` and
does not reimplement any neural network.  It adds a human-auditable export
layer: stable global cell IDs, model-input crops, an ID-only annotation and an
offline HTML report.
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np

try:
    from .pipeline_supervisor import (
        PROJECT_ROOT,
        PipelineConfig,
        crop_detection,
        imread_unicode,
        imwrite_jpeg,
        run_detector,
        run_pipeline,
        select_device,
    )
except ImportError:  # Direct execution: python scripts/analyze_smear_detail.py
    from pipeline_supervisor import (
        PROJECT_ROOT,
        PipelineConfig,
        crop_detection,
        imread_unicode,
        imwrite_jpeg,
        run_detector,
        run_pipeline,
        select_device,
    )


DEFAULT_DETAILED_ROOT = PROJECT_ROOT / "reports" / "detailed_runs"
WBC_FORMULA_ORDER = (
    "Neutrophil",
    "Lymphocyte",
    "Monocyte",
    "Eosinophil",
    "Basophil",
)
WBC_FORMULA_RU = {
    "Neutrophil": "Нейтрофилы",
    "Lymphocyte": "Лимфоциты",
    "Monocyte": "Моноциты",
    "Eosinophil": "Эозинофилы",
    "Basophil": "Базофилы",
}


@dataclass(frozen=True)
class InspectionDetection:
    source_cell_id: str
    yolo_class: str
    bbox_xyxy: tuple[int, int, int, int]
    detector_confidence: float


@dataclass
class CellDetail:
    display_id: str
    file_id: str
    source_cell_id: str
    yolo_type: str
    bbox_xyxy: tuple[int, int, int, int]
    detector_confidence: float
    filename: str
    expert_scores: list[tuple[str, str]]
    severity: str
    final_status: str
    crop_relative_path: str | None = None


@dataclass(frozen=True)
class DetailedRunArtifacts:
    run_dir: Path
    report_html: Path
    annotated_smear: Path
    extracted_crops: Path
    supervisor_json: Path
    supervisor_summary: Path


class SmearInspector:
    """Run and visualize the existing HemoScan supervisor for one image."""

    ANSI = {
        "Red": "\033[91m",
        "Yellow": "\033[93m",
        "Green": "\033[92m",
        "reset": "\033[0m",
    }
    STATUS_EMOJI = {"Red": "🔴", "Yellow": "🟡", "Green": "🟢"}
    BOX_COLORS = {
        "danger": (0, 0, 220),
        "warning": (0, 165, 255),
        "normal": (0, 175, 0),
        "unknown": (120, 120, 120),
    }
    CYRILLIC_TRANSLITERATION = {
        "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e",
        "ё": "yo", "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k",
        "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
        "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts",
        "ч": "ch", "ш": "sh", "щ": "shch", "ъ": "", "ы": "y", "ь": "",
        "э": "e", "ю": "yu", "я": "ya",
    }

    def __init__(
        self,
        image_path: Path,
        device: str = "cuda:0",
        output_root: Path = DEFAULT_DETAILED_ROOT,
        detector_confidence: float = 0.25,
        batch_size: int = 64,
        leukemia_threshold: float = 0.50,
        formula_confidence: float = 0.50,
        min_formula_wbc: int = 5,
        use_color: bool = True,
    ) -> None:
        self.image_path = image_path.expanduser().resolve()
        self.device = device
        self.output_root = output_root.expanduser().resolve()
        self.detector_confidence = detector_confidence
        self.batch_size = batch_size
        self.leukemia_threshold = leukemia_threshold
        self.formula_confidence = formula_confidence
        self.min_formula_wbc = min_formula_wbc
        self.use_color = use_color and sys.stdout.isatty()
        self.run_name = self._make_run_name()
        self.image: np.ndarray | None = None
        self.report: dict[str, Any] | None = None
        self.pipeline_artifacts: dict[str, Path] | None = None
        self.run_dir: Path | None = None
        self.crops_dir: Path | None = None
        self.details: list[CellDetail] = []
        self.rbc_lookup: dict[str, dict[str, Any]] = {}
        self.anemia_by_rbc: dict[str, dict[str, Any]] = {}
        self.leukemia_lookup: dict[str, dict[str, Any]] = {}
        self.formula_lookup: dict[str, dict[str, Any]] = {}
        self.platelet_lookup: dict[str, dict[str, Any]] = {}

    @staticmethod
    def build_argument_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Run the existing seven-model HemoScan pipeline and export a "
                "cell-by-cell HTML inspection report."
            )
        )
        parser.add_argument("image", type=Path, help="Path to a full smear image.")
        parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
        parser.add_argument("--output-root", type=Path, default=DEFAULT_DETAILED_ROOT)
        parser.add_argument("--detector-confidence", type=float, default=0.25)
        parser.add_argument("--batch-size", type=int, default=64)
        parser.add_argument("--leukemia-threshold", type=float, default=0.50)
        parser.add_argument("--formula-confidence", type=float, default=0.50)
        parser.add_argument("--min-formula-wbc", type=int, default=5)
        parser.add_argument("--no-color", action="store_true")
        return parser

    @classmethod
    def from_cli(cls, args: argparse.Namespace) -> "SmearInspector":
        return cls(
            image_path=args.image,
            device=args.device,
            output_root=args.output_root,
            detector_confidence=args.detector_confidence,
            batch_size=args.batch_size,
            leukemia_threshold=args.leukemia_threshold,
            formula_confidence=args.formula_confidence,
            min_formula_wbc=args.min_formula_wbc,
            use_color=not args.no_color,
        )

    def run(self) -> DetailedRunArtifacts:
        self._log("Шаг 1: Инициализация моделей и запуск Supervisor...")
        self._validate_input()
        self._run_supervisor()

        detections = self._collect_detections()
        counts = Counter(item.yolo_class for item in detections)
        self._log(
            "Шаг 2: YOLO обнаружила "
            f"{len(detections)} клеток "
            f"(RBC: {counts['RBC']}, WBC: {counts['WBC']}, "
            f"Platelets: {counts['Platelets']})..."
        )

        self._log("Шаг 3: Детальный опрос и сопоставление экспертных ИИ...")
        self._build_lookups()
        self._export_cell_crops(detections)

        self._log("Шаг 4: Расчет формулы WBC, вердикта и визуализаций...")
        annotated_path = self._write_id_annotation(detections)
        html_path = self._write_html_report(annotated_path)
        artifacts = self._artifacts(html_path, annotated_path)
        self._print_final_status(artifacts)
        return artifacts

    def _validate_input(self) -> None:
        if not self.image_path.is_file():
            raise SystemExit(f"Input smear image does not exist: {self.image_path}")
        self.image = imread_unicode(self.image_path)
        if self.image is None:
            raise SystemExit(f"OpenCV could not decode input image: {self.image_path}")
        if self.batch_size < 1 or self.min_formula_wbc < 0:
            raise SystemExit("batch-size must be positive; min-formula-wbc cannot be negative.")
        for name, value in (
            ("detector-confidence", self.detector_confidence),
            ("leukemia-threshold", self.leukemia_threshold),
            ("formula-confidence", self.formula_confidence),
        ):
            if not 0 < value < 1:
                raise SystemExit(f"--{name} must be in (0, 1), got {value}.")

    def _run_supervisor(self) -> None:
        config = PipelineConfig(
            image_path=self.image_path,
            output_root=self.output_root,
            run_name=self.run_name,
            device=self.device,
            detector_confidence=self.detector_confidence,
            batch_size=self.batch_size,
            leukemia_review_probability=self.leukemia_threshold,
            leukemia_red_probability=self.leukemia_threshold,
            leukemia_formula_gate_probability=self.leukemia_threshold,
            wbc_formula_min_confidence=self.formula_confidence,
            min_wbc_formula_cells=self.min_formula_wbc,
        )
        report, artifacts = run_pipeline(config)
        if len(report.get("models", {})) != 7:
            raise RuntimeError("Detailed inspection requires all seven model entries.")
        self.report = report
        self.pipeline_artifacts = artifacts
        self.run_dir = artifacts["run_dir"]
        self.crops_dir = self.run_dir / "extracted_crops"
        self.crops_dir.mkdir(parents=True, exist_ok=False)

    def _collect_detections(self) -> list[InspectionDetection]:
        report = self._require_report()
        modules = report["modules"]
        rows_by_class = {
            "RBC": modules["rbc_shape"]["cells"],
            "WBC": modules["wbc_leukemia"]["cells"],
            "Platelets": modules["platelets"]["cells"],
        }
        detections: list[InspectionDetection] = []
        for class_name, rows in rows_by_class.items():
            for row in rows:
                bbox = tuple(int(value) for value in row["bbox_xyxy"])
                if len(bbox) != 4:
                    raise RuntimeError(f"Invalid bbox for {row['cell_id']}: {bbox}")
                detections.append(
                    InspectionDetection(
                        source_cell_id=str(row["cell_id"]),
                        yolo_class=class_name,
                        bbox_xyxy=bbox,
                        detector_confidence=float(row["detector_confidence"]),
                    )
                )
        expected_total = int(report["detector"]["total_detections"])
        expected_counts = report["detector"]["counts"]
        actual_counts = Counter(item.yolo_class for item in detections)
        geometry_is_complete = len(detections) == expected_total and all(
            actual_counts[class_name] == int(expected_counts[class_name])
            for class_name in ("RBC", "WBC", "Platelets")
        )
        if not geometry_is_complete:
            self._log(
                "  Примечание: часть экспертных кропов нечитабельна; "
                "восстанавливаю полный список рамок дополнительным YOLO-проходом..."
            )
            detections = self._recover_full_detector_geometry(detections)
            actual_counts = Counter(item.yolo_class for item in detections)
        if len(detections) != expected_total or any(
            actual_counts[class_name] != int(expected_counts[class_name])
            for class_name in ("RBC", "WBC", "Platelets")
        ):
            raise RuntimeError(
                "A repeated YOLO pass did not reproduce the Supervisor detections: "
                f"expected total={expected_total}, recovered={len(detections)}."
            )
        detections.sort(
            key=lambda item: (
                item.bbox_xyxy[1],
                item.bbox_xyxy[0],
                item.bbox_xyxy[3],
                item.bbox_xyxy[2],
                item.yolo_class,
                item.source_cell_id,
            )
        )
        return detections

    def _recover_full_detector_geometry(
        self, readable_detections: list[InspectionDetection]
    ) -> list[InspectionDetection]:
        """Re-run YOLO and safely align readable cells by class and exact bbox."""
        if self.image is None:
            raise RuntimeError("Input image has not been loaded.")
        report = self._require_report()
        detector_path = Path(report["models"]["detector"]["path"])
        device = select_device(self.device)
        raw_recovered, _ = run_detector(
            detector_path,
            self.image,
            self.detector_confidence,
            device,
        )
        recovered = [
            InspectionDetection(
                source_cell_id=item.cell_id,
                yolo_class=item.class_name,
                bbox_xyxy=item.bbox_xyxy,
                detector_confidence=item.detector_confidence,
            )
            for item in raw_recovered
        ]
        used_indices: set[int] = set()
        aligned: list[InspectionDetection] = []
        for readable in readable_detections:
            matches = [
                index
                for index, candidate in enumerate(recovered)
                if index not in used_indices
                and candidate.yolo_class == readable.yolo_class
                and candidate.bbox_xyxy == readable.bbox_xyxy
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    "Repeated YOLO geometry cannot be unambiguously aligned with "
                    f"expert row {readable.source_cell_id}: matches={len(matches)}. "
                    "Failing closed to prevent attaching probabilities to another cell."
                )
            matched_index = matches[0]
            used_indices.add(matched_index)
            matched = recovered[matched_index]
            aligned.append(
                InspectionDetection(
                    source_cell_id=readable.source_cell_id,
                    yolo_class=matched.yolo_class,
                    bbox_xyxy=matched.bbox_xyxy,
                    detector_confidence=matched.detector_confidence,
                )
            )

        unreadable_counters: Counter[str] = Counter()
        for index, candidate in enumerate(recovered):
            if index in used_indices:
                continue
            unreadable_counters[candidate.yolo_class] += 1
            aligned.append(
                InspectionDetection(
                    source_cell_id=(
                        f"{candidate.yolo_class}_UNREADABLE_"
                        f"{unreadable_counters[candidate.yolo_class]:04d}"
                    ),
                    yolo_class=candidate.yolo_class,
                    bbox_xyxy=candidate.bbox_xyxy,
                    detector_confidence=candidate.detector_confidence,
                )
            )
        return aligned

    def _build_lookups(self) -> None:
        report = self._require_report()
        modules = report["modules"]
        self.rbc_lookup = {
            str(row["cell_id"]): row for row in modules["rbc_shape"]["cells"]
        }
        self.leukemia_lookup = {
            str(row["cell_id"]): row for row in modules["wbc_leukemia"]["cells"]
        }
        self.formula_lookup = {
            str(row["cell_id"]): row for row in modules["wbc_formula"]["cells"]
        }
        self.platelet_lookup = {
            str(row["cell_id"]): row for row in modules["platelets"]["cells"]
        }
        self.anemia_by_rbc = {}
        for patch in modules["anemia_patches"]["patches"]:
            for cell_id in patch.get("rbc_detection_ids", []):
                if str(cell_id) in self.anemia_by_rbc:
                    raise RuntimeError(f"RBC {cell_id} belongs to multiple anemia grid patches.")
                self.anemia_by_rbc[str(cell_id)] = patch
        wbc_ids = set(self.leukemia_lookup)
        if set(self.formula_lookup) != wbc_ids:
            raise RuntimeError("Leukemia and WBC-formula cell IDs are not aligned.")

    def _export_cell_crops(self, detections: list[InspectionDetection]) -> None:
        if self.image is None or self.crops_dir is None or self.run_dir is None:
            raise RuntimeError("Inspector session has not been initialized.")
        for index, detection in enumerate(detections, start=1):
            detail = self._detail_for_detection(index, detection)
            padding, size = self._crop_policy(detection.yolo_class)
            crop = crop_detection(
                self.image, detection.bbox_xyxy, padding, size
            )
            if crop is None:
                crop = self._fallback_crop(detection.bbox_xyxy, size)
            crop_path = (self.crops_dir / detail.filename).resolve()
            if not crop_path.is_relative_to(self.run_dir.resolve()):
                raise RuntimeError(f"Unsafe crop output path: {crop_path}")
            self._write_png(crop_path, crop)
            detail.crop_relative_path = crop_path.relative_to(self.run_dir).as_posix()
            self.details.append(detail)

    def _detail_for_detection(
        self, index: int, detection: InspectionDetection
    ) -> CellDetail:
        display_id = f"#{index:03d}"
        file_id = f"cell_{index:03d}"
        if detection.yolo_class == "RBC":
            return self._rbc_detail(display_id, file_id, detection)
        if detection.yolo_class == "WBC":
            return self._wbc_detail(display_id, file_id, detection)
        return self._platelet_detail(display_id, file_id, detection)

    def _rbc_detail(
        self, display_id: str, file_id: str, detection: InspectionDetection
    ) -> CellDetail:
        row = self.rbc_lookup.get(detection.source_cell_id)
        patch = self.anemia_by_rbc.get(detection.source_cell_id)
        if row is None:
            return self._unknown_detail(display_id, file_id, detection, "RBC expert output unavailable")
        sickle = float(row["sickle_probability"])
        oval = float(row["oval_probability"])
        patch_probability = (
            float(patch["anemic_probability"]) if patch is not None else None
        )
        scores = [
            ("YOLO confidence", self._prob(detection.detector_confidence)),
            ("P(sickle)", self._prob(sickle)),
            ("P(oval)", self._prob(oval)),
            (
                "P(Anemic context patch)",
                self._prob(patch_probability) if patch_probability is not None else "н/д",
            ),
        ]
        suffix_parts: list[str] = []
        if bool(row["sickle_candidate"]):
            severity = "danger"
            status = "RED — sickle-like candidate; urgent manual review"
            suffix_parts.append("ALERT_SICKLE")
        elif bool(row["oval_candidate"]):
            severity = "warning"
            status = "YELLOW — oval-cell candidate"
            suffix_parts.append("oval_REVIEW")
        elif patch is not None and bool(patch["anemic_candidate"]):
            severity = "warning"
            status = "YELLOW — cell lies in an Anemic-like 128×128 patch"
            suffix_parts.append("anemic_patch_REVIEW")
        else:
            severity = "normal"
            status = "No configured RBC alert"
            suffix_parts.append("no_alert")
        filename = self._safe_filename(
            f"{file_id}_RBC_sickle_{sickle:.2f}_oval_{oval:.2f}_{'_'.join(suffix_parts)}.png"
        )
        return CellDetail(
            display_id,
            file_id,
            detection.source_cell_id,
            "RBC",
            detection.bbox_xyxy,
            detection.detector_confidence,
            filename,
            scores,
            severity,
            status,
        )

    def _wbc_detail(
        self, display_id: str, file_id: str, detection: InspectionDetection
    ) -> CellDetail:
        leukemia = self.leukemia_lookup.get(detection.source_cell_id)
        formula = self.formula_lookup.get(detection.source_cell_id)
        if leukemia is None or formula is None:
            return self._unknown_detail(display_id, file_id, detection, "WBC expert output unavailable")
        all_probability = float(leukemia["all_probability"])
        hem_probability = float(leukemia["hem_probability"])
        formula_status = str(formula["formula_status"])
        predicted_probability = formula.get("predicted_probability")
        scores = [
            ("YOLO confidence", self._prob(detection.detector_confidence)),
            ("P(ALL-like)", self._prob(all_probability)),
            ("P(HEM-like)", self._prob(hem_probability)),
            ("Formula gate/status", formula_status),
        ]
        probabilities = formula.get("probabilities")
        if isinstance(probabilities, dict):
            for class_name in WBC_FORMULA_ORDER:
                scores.append(
                    (f"P({class_name})", self._prob(float(probabilities[class_name])))
                )
        if bool(leukemia["red_candidate"]) or formula_status == "excluded_all_like":
            severity = "danger"
            status = "RED — ALL-like / blast candidate; urgent hematology review"
            descriptor = f"BlastLike_{all_probability:.2f}_ALERT_LEUKEMIA"
        elif formula_status == "classified":
            accepted_class = str(formula["accepted_class"])
            top_probability = float(predicted_probability)
            severity = "warning" if bool(leukemia["review_candidate"]) else "normal"
            status = f"Model class: {accepted_class} (non-ALL-like gate)"
            descriptor = (
                f"{accepted_class}_{top_probability:.2f}_ALL_{all_probability:.2f}_classified"
            )
        elif formula_status == "unclassified_low_confidence":
            top_probability = float(predicted_probability)
            severity = "warning"
            status = "YELLOW — WBC formula confidence is below acceptance threshold"
            descriptor = f"Unclassified_{top_probability:.2f}_ALL_{all_probability:.2f}_REVIEW"
        else:
            severity = "warning"
            status = f"YELLOW — formula unavailable: {formula_status}"
            descriptor = f"Unclassified_ALL_{all_probability:.2f}_REVIEW"
        filename = self._safe_filename(f"{file_id}_WBC_{descriptor}.png")
        return CellDetail(
            display_id,
            file_id,
            detection.source_cell_id,
            "WBC",
            detection.bbox_xyxy,
            detection.detector_confidence,
            filename,
            scores,
            severity,
            status,
        )

    def _platelet_detail(
        self, display_id: str, file_id: str, detection: InspectionDetection
    ) -> CellDetail:
        row = self.platelet_lookup.get(detection.source_cell_id)
        if row is None:
            return self._unknown_detail(
                display_id, file_id, detection, "Platelet expert output unavailable"
            )
        report = self._require_report()
        score = float(row["reconstruction_mse"])
        threshold = float(report["modules"]["platelets"]["anomaly_threshold"])
        anomaly = bool(row["anomaly_candidate"])
        scores = [
            ("YOLO confidence", self._prob(detection.detector_confidence)),
            ("Reconstruction MSE", f"{score:.6f}"),
            ("Reference threshold", f"{threshold:.6f}"),
            ("Interpretation", "reference-distribution outlier" if anomaly else "reference-like"),
        ]
        if anomaly:
            severity = "warning"
            status = "YELLOW — platelet reconstruction outlier (not aggregation probability)"
            descriptor = f"anomaly_mse_{score:.6f}_REVIEW"
        else:
            severity = "normal"
            status = "Reference-like platelet crop by autoencoder"
            descriptor = f"reference_mse_{score:.6f}"
        filename = self._safe_filename(f"{file_id}_Platelet_{descriptor}.png")
        return CellDetail(
            display_id,
            file_id,
            detection.source_cell_id,
            "Platelet",
            detection.bbox_xyxy,
            detection.detector_confidence,
            filename,
            scores,
            severity,
            status,
        )

    def _unknown_detail(
        self,
        display_id: str,
        file_id: str,
        detection: InspectionDetection,
        reason: str,
    ) -> CellDetail:
        filename = self._safe_filename(
            f"{file_id}_{detection.yolo_class}_expert_output_unavailable.png"
        )
        return CellDetail(
            display_id,
            file_id,
            detection.source_cell_id,
            "Platelet" if detection.yolo_class == "Platelets" else detection.yolo_class,
            detection.bbox_xyxy,
            detection.detector_confidence,
            filename,
            [("YOLO confidence", self._prob(detection.detector_confidence))],
            "unknown",
            f"UNKNOWN — {reason}",
        )

    def _write_id_annotation(
        self, detections: list[InspectionDetection]
    ) -> Path:
        if self.image is None or self.run_dir is None:
            raise RuntimeError("Inspector session has not been initialized.")
        annotated = self.image.copy()
        details_by_source = {detail.source_cell_id: detail for detail in self.details}
        font_scale = min(0.80, max(0.48, annotated.shape[1] / 1300.0))
        thickness = 2
        occupied_labels: list[tuple[int, int, int, int]] = []
        for detection in detections:
            detail = details_by_source[detection.source_cell_id]
            left, top, right, bottom = detection.bbox_xyxy
            color = self.BOX_COLORS[detail.severity]
            cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
            label = detail.display_id
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            label_width = text_width + 8
            label_height = text_height + baseline + 6
            label_left, label_top = self._choose_label_position(
                bbox_xyxy=detection.bbox_xyxy,
                label_size=(label_width, label_height),
                image_size=(annotated.shape[1], annotated.shape[0]),
                occupied=occupied_labels,
            )
            occupied_labels.append(
                (
                    label_left,
                    label_top,
                    label_left + label_width,
                    label_top + label_height,
                )
            )
            cv2.rectangle(
                annotated,
                (label_left, label_top),
                (label_left + label_width, label_top + label_height),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (label_left + 4, label_top + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
        output_path = self.run_dir / "annotated_smear.jpg"
        if not imwrite_jpeg(output_path, annotated):
            raise RuntimeError(f"Could not write ID annotation: {output_path}")
        return output_path

    @staticmethod
    def _choose_label_position(
        bbox_xyxy: tuple[int, int, int, int],
        label_size: tuple[int, int],
        image_size: tuple[int, int],
        occupied: list[tuple[int, int, int, int]],
    ) -> tuple[int, int]:
        """Place a label near its box while avoiding previously drawn labels."""
        left, top, right, bottom = bbox_xyxy
        label_width, label_height = label_size
        image_width, image_height = image_size
        max_left = max(0, image_width - label_width - 1)
        max_top = max(0, image_height - label_height - 1)
        preferred_top = top - label_height - 3
        x_anchors = (left, right - label_width, left - label_width - 3, right + 3)
        y_anchors = [
            preferred_top,
            top + 3,
            bottom + 3,
            bottom - label_height - 3,
        ]
        for distance in range(1, 7):
            offset = distance * (label_height + 3)
            y_anchors.extend((preferred_top - offset, preferred_top + offset))

        candidates: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for raw_top in y_anchors:
            for raw_left in x_anchors:
                candidate = (
                    min(max(0, raw_left), max_left),
                    min(max(0, raw_top), max_top),
                )
                if candidate not in seen:
                    candidates.append(candidate)
                    seen.add(candidate)

        def overlap_area(
            first: tuple[int, int, int, int],
            second: tuple[int, int, int, int],
        ) -> int:
            overlap_width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
            overlap_height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
            return overlap_width * overlap_height

        def score(candidate: tuple[int, int]) -> tuple[int, int, int]:
            candidate_rect = (
                candidate[0],
                candidate[1],
                candidate[0] + label_width,
                candidate[1] + label_height,
            )
            overlaps = [overlap_area(candidate_rect, item) for item in occupied]
            overlap_count = sum(area > 0 for area in overlaps)
            total_overlap = sum(overlaps)
            anchor_distance = abs(candidate[0] - left) + abs(candidate[1] - preferred_top)
            return overlap_count, total_overlap, anchor_distance

        return min(candidates, key=score)

    def _write_html_report(self, annotated_path: Path) -> Path:
        if self.run_dir is None:
            raise RuntimeError("Inspector session has not been initialized.")
        report = self._require_report()
        status_code = str(report["verdict"]["status"]["code"])
        status_title = str(report["verdict"]["status"]["title_ru"])
        status_css = status_code.casefold()
        counts = report["detector"]["counts"]
        formula = report["modules"]["wbc_formula"]
        formula_lines = "".join(
            "<li><strong>"
            + self._h(WBC_FORMULA_RU[class_name])
            + ":</strong> "
            + self._h(self._percent(formula["class_percentages"][class_name]))
            + f" <small>(n={int(formula['class_counts'][class_name])})</small></li>"
            for class_name in WBC_FORMULA_ORDER
        )
        reason_lines = "".join(
            f"<li><strong>{self._h(reason['severity'])}:</strong> "
            f"{self._h(reason['message_ru'])}</li>"
            for reason in report["verdict"]["all_reasons"]
        ) or "<li>Модельные пороги тревоги не превышены.</li>"
        rows = "\n".join(self._html_row(detail) for detail in self.details)
        annotated_relative = quote(
            annotated_path.relative_to(self.run_dir).as_posix(), safe="/"
        )
        source_name = self._h(self.image_path.name)
        generated = self._h(str(report["created_at_utc"]))
        page = f"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data: file:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
  <title>HemoScan — {source_name}</title>
  <style>
    :root {{ color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; }}
    body {{ margin:0; background:#f4f7fb; color:#172033; }}
    main {{ max-width:1500px; margin:auto; padding:24px; }}
    h1 {{ margin:.1rem 0; }} h2 {{ margin-top:0; }}
    .muted, small {{ color:#5b6577; }}
    .notice {{ background:#fff7ed; border:1px solid #fdba74; border-left:5px solid #ea580c; padding:14px; border-radius:10px; margin:18px 0; }}
    .top-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin:18px 0; }}
    .card {{ background:white; border:1px solid #dce3ee; border-radius:12px; padding:14px; box-shadow:0 3px 12px #1720330d; }}
    .value {{ font-size:1.55rem; font-weight:750; margin-top:4px; }}
    .traffic {{ display:inline-block; padding:7px 12px; border-radius:999px; font-weight:750; }}
    .traffic.red {{ color:#991b1b; background:#ffe4e6; }}
    .traffic.yellow {{ color:#854d0e; background:#fef9c3; }}
    .traffic.green {{ color:#166534; background:#dcfce7; }}
    details.panel {{ background:white; border:1px solid #dce3ee; border-radius:12px; padding:12px 16px; margin:14px 0; }}
    details > summary {{ cursor:pointer; font-weight:700; }}
    .formula {{ columns:2; padding-left:20px; }}
    .preview {{ max-width:100%; height:auto; border-radius:12px; border:1px solid #cbd5e1; }}
    .table-wrap {{ overflow-x:auto; background:white; border:1px solid #dce3ee; border-radius:12px; box-shadow:0 3px 12px #1720330d; }}
    table {{ width:100%; min-width:980px; border-collapse:collapse; }}
    caption {{ text-align:left; padding:14px; font-weight:750; font-size:1.05rem; }}
    th, td {{ padding:11px; border-top:1px solid #e2e8f0; text-align:left; vertical-align:top; }}
    thead th {{ position:sticky; top:0; background:#172033; color:white; z-index:1; }}
    tbody tr:hover {{ filter:brightness(.98); }}
    .severity-danger {{ background:#fff1f2; border-left:6px solid #991b1b; }}
    .severity-warning {{ background:#fffbeb; border-left:6px solid #d97706; }}
    .severity-normal {{ background:#f0fdf4; border-left:6px solid #15803d; }}
    .severity-unknown {{ background:#f1f5f9; border-left:6px solid #64748b; }}
    .thumb {{ width:112px; height:112px; object-fit:cover; border-radius:9px; border:1px solid #94a3b8; background:white; }}
    .badge {{ display:inline-block; border-radius:999px; padding:4px 8px; font-weight:700; font-size:.84rem; }}
    .badge.danger {{ background:#fecdd3; color:#881337; }}
    .badge.warning {{ background:#fde68a; color:#78350f; }}
    .badge.normal {{ background:#bbf7d0; color:#14532d; }}
    .badge.unknown {{ background:#cbd5e1; color:#334155; }}
    dl {{ display:grid; grid-template-columns:minmax(145px,1fr) minmax(100px,1fr); gap:4px 12px; margin:9px 0 0; }}
    dt {{ color:#475569; }} dd {{ margin:0; font-variant-numeric:tabular-nums; }}
    a:focus-visible, summary:focus-visible, .table-wrap:focus-visible {{ outline:3px solid #2563eb; outline-offset:2px; }}
    footer {{ margin:20px 0; color:#64748b; }}
    @media(max-width:700px) {{ main {{ padding:12px; }} .formula {{ columns:1; }} th,td {{ padding:8px; }} }}
    @media print {{ body {{ background:white; }} details {{ break-inside:avoid; }} .table-wrap {{ overflow:visible; }} }}
  </style>
</head>
<body><main>
  <header>
    <p class="muted">HemoScan AI · detailed cell inspection · {generated}</p>
    <h1>Детальный разбор: {source_name}</h1>
    <p><span class="traffic {self._h(status_css)}">{self._h(self.STATUS_EMOJI.get(status_code, '⚪'))} {self._h(status_code.upper())} — {self._h(status_title)}</span></p>
  </header>
  <div class="notice"><strong>Research use only.</strong> Отчёт содержит медицинские изображения. Сигналы моделей не подтверждают диагноз; требуется проверка врачом и лабораторией.</div>
  <section class="top-grid">
    <div class="card"><span class="muted">Всего YOLO</span><div class="value">{int(report['detector']['total_detections'])}</div></div>
    <div class="card"><span class="muted">RBC</span><div class="value">{int(counts['RBC'])}</div></div>
    <div class="card"><span class="muted">WBC</span><div class="value">{int(counts['WBC'])}</div></div>
    <div class="card"><span class="muted">Platelets</span><div class="value">{int(counts['Platelets'])}</div></div>
    <div class="card"><span class="muted">Формула: знаменатель</span><div class="value">{int(formula['classified_count'])}</div></div>
  </section>
  <details class="panel" open><summary>Итоговый вердикт и причины</summary><ul>{reason_lines}</ul></details>
  <details class="panel" open><summary>Лейкоцитарная формула — модельная оценка</summary>
    <p>Знаменатель: <strong>{int(formula['classified_count'])}</strong>; покрытие eligible WBC: <strong>{self._h(self._percent(formula['coverage_percent']))}</strong>. ALL-like исключено: {int(formula['blast_gate_excluded_count'])}; low-confidence: {int(formula['low_confidence_unclassified_count'])}.</p>
    <ul class="formula">{formula_lines}</ul>
    <p class="muted">Проценты относятся только к уверенно классифицированным non-ALL-like кропам этого кадра и не являются клинической формулой крови.</p>
  </details>
  <details class="panel"><summary>Снимок с глобальными ID клеток</summary><p><a href="{self._h(annotated_relative)}"><img class="preview" src="{self._h(annotated_relative)}" alt="Снимок мазка с ID клеток"></a></p></details>
  <div class="table-wrap" role="region" aria-label="Детальная таблица клеток" tabindex="0">
    <table><caption>Клетки: глобальный ID совпадает с annotated_smear.jpg</caption>
      <thead><tr><th scope="col">ID клетки</th><th scope="col">Кроп</th><th scope="col">Тип по YOLO</th><th scope="col">Оценки экспертных ИИ</th><th scope="col">Финальный статус</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
  <footer>Дополнительные файлы: <a href="report.json">структурированный JSON Supervisor</a> · <a href="summary.txt">текстовая сводка</a> · <a href="annotated.jpg">полная модельная аннотация</a>.</footer>
</main></body></html>
"""
        output_path = self.run_dir / "report.html"
        output_path.write_text(page, encoding="utf-8")
        return output_path

    def _html_row(self, detail: CellDetail) -> str:
        crop_html = "<span class=\"muted\">кроп недоступен</span>"
        if detail.crop_relative_path is not None:
            relative_url = quote(detail.crop_relative_path, safe="/")
            safe_url = self._h(relative_url)
            crop_html = (
                f'<a href="{safe_url}"><img class="thumb" src="{safe_url}" '
                f'alt="Кроп клетки {self._h(detail.display_id)}, {self._h(detail.yolo_type)}" '
                'loading="lazy" width="112" height="112"></a>'
            )
        score_summary = " · ".join(
            f"{name}: {value}" for name, value in detail.expert_scores[:3]
        )
        score_rows = "".join(
            f"<dt>{self._h(name)}</dt><dd>{self._h(value)}</dd>"
            for name, value in detail.expert_scores
        )
        return (
            f'<tr class="severity-{self._h(detail.severity)}">'
            f'<th scope="row"><a id="{self._h(detail.file_id)}"></a>{self._h(detail.display_id)}'
            f'<br><small>{self._h(detail.source_cell_id)}</small></th>'
            f"<td>{crop_html}</td>"
            f'<td><span class="badge {self._h(detail.severity)}">{self._h(detail.yolo_type)}</span>'
            f'<br><small>YOLO {self._prob(detail.detector_confidence)}</small></td>'
            f'<td><details><summary>{self._h(score_summary)}</summary><dl>{score_rows}</dl></details></td>'
            f'<td><span class="badge {self._h(detail.severity)}">{self._h(detail.final_status)}</span></td>'
            "</tr>"
        )

    def _fallback_crop(
        self, bbox_xyxy: tuple[int, int, int, int], size: int
    ) -> np.ndarray:
        if self.image is None:
            raise RuntimeError("Input image has not been loaded.")
        left, top, right, bottom = bbox_xyxy
        crop = self.image[top:bottom, left:right]
        if crop.size == 0:
            raise RuntimeError(f"Empty crop for bbox {bbox_xyxy}")
        interpolation = cv2.INTER_AREA if max(crop.shape[:2]) > size else cv2.INTER_CUBIC
        return cv2.resize(crop, (size, size), interpolation=interpolation)

    @staticmethod
    def _crop_policy(yolo_class: str) -> tuple[float, int]:
        if yolo_class == "Platelets":
            return 0.25, 64
        return 0.08, 128

    @staticmethod
    def _write_png(path: Path, image: np.ndarray) -> None:
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise RuntimeError(f"OpenCV could not encode crop: {path}")
        path.write_bytes(encoded.tobytes())

    def _make_run_name(self) -> str:
        transliterated_parts: list[str] = []
        for character in self.image_path.stem:
            mapped = self.CYRILLIC_TRANSLITERATION.get(
                character.casefold(), character
            )
            if character.isupper() and mapped:
                mapped = mapped[0].upper() + mapped[1:]
            transliterated_parts.append(mapped)
        transliterated = "".join(transliterated_parts)
        ascii_stem = unicodedata.normalize("NFKD", transliterated).encode(
            "ascii", "ignore"
        ).decode("ascii")
        safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_stem).strip("_")
        if not safe_stem:
            encoded_prefix = self.image_path.stem.encode("utf-8").hex()[:16]
            safe_stem = f"smear_u{encoded_prefix or 'unnamed'}"
        safe_stem = (safe_stem or "smear")[:60]
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        return f"run_{safe_stem}_{timestamp}"

    @staticmethod
    def _safe_filename(value: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip(" ._")
        if not safe.lower().endswith(".png"):
            safe += ".png"
        # Preserve the extension even if a future descriptor becomes very long.
        return f"{safe[:-4][:216]}.png"

    @staticmethod
    def _prob(value: float) -> str:
        return f"{value:.4f}"

    @staticmethod
    def _percent(value: float | None) -> str:
        return "н/д" if value is None else f"{float(value):.1f}%"

    @staticmethod
    def _h(value: Any) -> str:
        return html.escape(str(value), quote=True)

    @staticmethod
    def _log(message: str) -> None:
        print(message, flush=True)

    def _require_report(self) -> dict[str, Any]:
        if self.report is None:
            raise RuntimeError("Supervisor report is not available.")
        return self.report

    def _artifacts(
        self, html_path: Path, annotated_path: Path
    ) -> DetailedRunArtifacts:
        if self.run_dir is None or self.crops_dir is None or self.pipeline_artifacts is None:
            raise RuntimeError("Inspector artifacts are incomplete.")
        return DetailedRunArtifacts(
            run_dir=self.run_dir,
            report_html=html_path,
            annotated_smear=annotated_path,
            extracted_crops=self.crops_dir,
            supervisor_json=self.pipeline_artifacts["report_json"],
            supervisor_summary=self.pipeline_artifacts["summary_txt"],
        )

    def _print_final_status(self, artifacts: DetailedRunArtifacts) -> None:
        report = self._require_report()
        status = str(report["verdict"]["status"]["code"])
        emoji = self.STATUS_EMOJI.get(status, "⚪")
        label = f"{emoji} {status.upper()} — {report['verdict']['status']['title_ru']}"
        if self.use_color and status in self.ANSI:
            label = f"{self.ANSI[status]}{label}{self.ANSI['reset']}"
        print(f"Финальный статус: {label}", flush=True)
        print(f"HTML: {artifacts.report_html}", flush=True)
        print(f"ID-аннотация: {artifacts.annotated_smear}", flush=True)
        print(f"Кропы: {artifacts.extracted_crops}", flush=True)


def main() -> int:
    parser = SmearInspector.build_argument_parser()
    inspector = SmearInspector.from_cli(parser.parse_args())
    inspector.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
