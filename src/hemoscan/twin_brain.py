"""Deterministic reconciliation of PyTorch and Keras HemoScan brain reports."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .inference_contracts import (
    InferenceContractError,
    STATUS_ORDER,
    apply_twin_brain_policy,
    crop_array,
    decode_image,
)


CELL_CLASSES = ("RBC", "WBC", "Platelets")
WBC_CLASSES = (
    "Basophil",
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
)


# Version of the consensus rules, i.e. of this module. Every case records it,
# so a status can be traced to the rules that produced it. When the module
# changes: run the scenario suite (configs/consensus_scenarios.json), raise the
# version and record it with `python scripts/consensus_rules.py --record "<what changed>"`;
# tests/test_consensus_rules.py fails until that is done.
CONSENSUS_RULES_VERSION = "2.1.0"


def consensus_rules_sha256() -> str:
    """SHA-256 of this module's source, line endings normalised."""
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(source).hexdigest()


def consensus_rules() -> dict[str, str]:
    return {"version": CONSENSUS_RULES_VERSION, "source_sha256": consensus_rules_sha256()}


@dataclass(frozen=True)
class TwinBrainConfig:
    detector_match_iou: float = 0.50
    minimum_detector_coverage: float = 0.90
    minimum_mean_iou: float = 0.85
    material_probability_delta: float = 0.35
    material_anemia_percent_delta: float = 20.0
    minimum_consensus_formula_cells: int = 5


def _status_from_pytorch(report: Mapping[str, Any]) -> str:
    try:
        status = str(report["verdict"]["status"]["code"])
    except (KeyError, TypeError) as error:
        raise InferenceContractError(
            "PyTorch brain report has no verdict.status.code"
        ) from error
    if status not in STATUS_ORDER:
        raise InferenceContractError(f"Invalid PyTorch brain status: {status}")
    return status


def _status_from_keras(report: Mapping[str, Any]) -> str:
    try:
        status = str(report["summary"]["status"])
    except (KeyError, TypeError) as error:
        raise InferenceContractError(
            "Keras brain report has no summary.status"
        ) from error
    if status not in STATUS_ORDER:
        raise InferenceContractError(f"Invalid Keras brain status: {status}")
    return status


def _bbox_iou(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != 4 or len(second) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(value) for value in first)
    bx1, by1, bx2, by2 = (float(value) for value in second)
    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _normalize_detection(raw: Mapping[str, Any], *, brain: str) -> dict[str, Any]:
    cell_id = str(raw.get("cell_id", "")).strip()
    class_name = str(raw.get("class_name", "")).strip()
    bbox = raw.get("bbox_xyxy")
    confidence = raw.get("confidence")
    if not cell_id or class_name not in CELL_CLASSES:
        raise InferenceContractError(f"Invalid {brain} detector cell: {raw}")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise InferenceContractError(f"Invalid {brain} bbox for {cell_id}")
    coordinates = [int(value) for value in bbox]
    if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
        raise InferenceContractError(f"Empty {brain} bbox for {cell_id}")
    score = float(confidence)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise InferenceContractError(f"Invalid {brain} confidence for {cell_id}")
    return {
        "cell_id": cell_id,
        "class_name": class_name,
        "bbox_xyxy": coordinates,
        "confidence": score,
    }


def _pytorch_detections(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    detector = report.get("detector")
    cells = detector.get("cells") if isinstance(detector, dict) else None
    if not isinstance(cells, list):
        raise InferenceContractError("PyTorch detector.cells must be an array")
    return [_normalize_detection(cell, brain="pytorch") for cell in cells]


def _keras_native_detections(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    detector = report.get("native_detector")
    cells = detector.get("cells") if isinstance(detector, dict) else None
    if not isinstance(cells, list):
        raise InferenceContractError("Keras native_detector.cells must be an array")
    return [_normalize_detection(cell, brain="keras") for cell in cells]


def reconcile_detections(
    pytorch_cells: Sequence[Mapping[str, Any]],
    keras_cells: Sequence[Mapping[str, Any]],
    *,
    minimum_iou: float,
) -> dict[str, Any]:
    """Greedy same-class IoU matching with deterministic tie-breaks."""

    candidates: list[tuple[float, str, str, int, int]] = []
    for pt_index, pt_cell in enumerate(pytorch_cells):
        for keras_index, keras_cell in enumerate(keras_cells):
            if pt_cell["class_name"] != keras_cell["class_name"]:
                continue
            iou = _bbox_iou(pt_cell["bbox_xyxy"], keras_cell["bbox_xyxy"])
            if iou >= minimum_iou:
                candidates.append(
                    (
                        iou,
                        str(pt_cell["cell_id"]),
                        str(keras_cell["cell_id"]),
                        pt_index,
                        keras_index,
                    )
                )
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    used_pt: set[int] = set()
    used_keras: set[int] = set()
    matches: list[dict[str, Any]] = []
    for iou, _, _, pt_index, keras_index in candidates:
        if pt_index in used_pt or keras_index in used_keras:
            continue
        used_pt.add(pt_index)
        used_keras.add(keras_index)
        pt_cell = pytorch_cells[pt_index]
        keras_cell = keras_cells[keras_index]
        matches.append(
            {
                "class_name": pt_cell["class_name"],
                "pytorch_cell_id": pt_cell["cell_id"],
                "keras_cell_id": keras_cell["cell_id"],
                "iou": iou,
                "pytorch_bbox_xyxy": list(pt_cell["bbox_xyxy"]),
                "keras_bbox_xyxy": list(keras_cell["bbox_xyxy"]),
                "confidence_delta": abs(
                    float(pt_cell["confidence"]) - float(keras_cell["confidence"])
                ),
            }
        )

    remaining_pt = [
        index for index in range(len(pytorch_cells)) if index not in used_pt
    ]
    remaining_keras = [
        index for index in range(len(keras_cells)) if index not in used_keras
    ]
    conflict_candidates: list[tuple[float, int, int]] = []
    for pt_index in remaining_pt:
        for keras_index in remaining_keras:
            if (
                pytorch_cells[pt_index]["class_name"]
                == keras_cells[keras_index]["class_name"]
            ):
                continue
            iou = _bbox_iou(
                pytorch_cells[pt_index]["bbox_xyxy"],
                keras_cells[keras_index]["bbox_xyxy"],
            )
            if iou >= minimum_iou:
                conflict_candidates.append((iou, pt_index, keras_index))
    conflict_candidates.sort(
        key=lambda row: (
            -row[0],
            str(pytorch_cells[row[1]]["cell_id"]),
            str(keras_cells[row[2]]["cell_id"]),
        )
    )
    conflicts: list[dict[str, Any]] = []
    for iou, pt_index, keras_index in conflict_candidates:
        if pt_index in used_pt or keras_index in used_keras:
            continue
        used_pt.add(pt_index)
        used_keras.add(keras_index)
        pt_cell = pytorch_cells[pt_index]
        keras_cell = keras_cells[keras_index]
        conflicts.append(
            {
                "pytorch_cell_id": pt_cell["cell_id"],
                "pytorch_class": pt_cell["class_name"],
                "keras_cell_id": keras_cell["cell_id"],
                "keras_class": keras_cell["class_name"],
                "iou": iou,
            }
        )

    pytorch_only = [
        dict(pytorch_cells[index])
        for index in range(len(pytorch_cells))
        if index not in used_pt
    ]
    keras_only = [
        dict(keras_cells[index])
        for index in range(len(keras_cells))
        if index not in used_keras
    ]
    matches.sort(key=lambda row: (CELL_CLASSES.index(row["class_name"]), row["pytorch_cell_id"]))
    matched_count = len(matches)
    pt_coverage = matched_count / len(pytorch_cells) if pytorch_cells else 1.0
    keras_coverage = matched_count / len(keras_cells) if keras_cells else 1.0
    mean_iou = (
        sum(float(match["iou"]) for match in matches) / matched_count
        if matched_count
        else None
    )
    return {
        "algorithm": "deterministic_greedy_highest_iou",
        "minimum_iou": minimum_iou,
        "matched_same_class_count": matched_count,
        "pytorch_detection_count": len(pytorch_cells),
        "keras_detection_count": len(keras_cells),
        "pytorch_coverage": pt_coverage,
        "keras_coverage": keras_coverage,
        "mean_iou": mean_iou,
        "class_conflict_count": len(conflicts),
        "pytorch_only_count": len(pytorch_only),
        "keras_only_count": len(keras_only),
        "matches": matches,
        "class_conflicts": conflicts,
        "pytorch_only": pytorch_only,
        "keras_only": keras_only,
    }


def _pixel_crop_sha256(image: Any, bbox: Sequence[int]) -> str | None:
    crop = crop_array(image, bbox)
    if crop is None:
        return None
    digest = hashlib.sha256()
    digest.update(str(tuple(int(value) for value in crop.shape)).encode("ascii"))
    digest.update(str(crop.dtype).encode("ascii"))
    digest.update(crop.tobytes(order="C"))
    return digest.hexdigest()


def _safe_probability(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _binary_comparison(
    *,
    role: str,
    positive_class: str,
    pytorch_probability: Any,
    pytorch_candidate: Any,
    keras_prediction: Mapping[str, Any] | None,
    material_delta: float,
    keras_candidate_field: str = "candidate",
) -> dict[str, Any]:
    pt_probability = _safe_probability(pytorch_probability)
    keras_probabilities = (
        keras_prediction.get("probabilities")
        if isinstance(keras_prediction, Mapping)
        else None
    )
    keras_probability = (
        _safe_probability(keras_probabilities.get(positive_class))
        if isinstance(keras_probabilities, Mapping)
        else None
    )
    pt_candidate = bool(pytorch_candidate) if pt_probability is not None else None
    keras_candidate_raw = (
        keras_prediction.get(keras_candidate_field)
        if isinstance(keras_prediction, Mapping)
        else None
    )
    keras_candidate = (
        bool(keras_candidate_raw) if keras_probability is not None else None
    )
    complete = pt_probability is not None and keras_probability is not None
    delta = (
        abs(pt_probability - keras_probability)
        if complete
        else None
    )
    threshold_split = complete and pt_candidate != keras_candidate
    score_gap = complete and delta is not None and delta >= material_delta
    disagreements: list[str] = []
    if not complete:
        disagreements.append("TB_MISSING_EXPERT_RESULT")
    if threshold_split:
        disagreements.append("TB_BINARY_THRESHOLD_SPLIT")
    if score_gap:
        disagreements.append("TB_BINARY_SCORE_GAP")
    return {
        "role": role,
        "positive_class": positive_class,
        "pytorch": {
            "probability": pt_probability,
            "candidate": pt_candidate,
        },
        "keras": {
            "probability": keras_probability,
            "candidate": keras_candidate,
        },
        "absolute_probability_delta": delta,
        "state": (
            "incomplete"
            if not complete
            else "threshold_disagreement"
            if threshold_split
            else "concordant_positive"
            if pt_candidate and keras_candidate
            else "concordant_negative"
        ),
        "safety_union_candidate": bool(pt_candidate or keras_candidate),
        "review_priority_score": (
            max(pt_probability, keras_probability) if complete else None
        ),
        "disagreement_codes": disagreements,
        "material_disagreement": bool(disagreements),
    }


def _pytorch_lookups(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    modules = report.get("modules", {})

    def rows(module_name: str) -> dict[str, Any]:
        module = modules.get(module_name, {}) if isinstance(modules, Mapping) else {}
        cells = module.get("cells", []) if isinstance(module, Mapping) else []
        return {
            str(cell["cell_id"]): dict(cell)
            for cell in cells
            if isinstance(cell, Mapping) and cell.get("cell_id")
        }

    return {
        "rbc": rows("rbc_shape"),
        "leukemia": rows("wbc_leukemia"),
        "formula": rows("wbc_formula"),
        "platelets": rows("platelets"),
    }


def _keras_cell_lookup(report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    cells = report.get("cells_analysis", [])
    if not isinstance(cells, list):
        return {}
    return {
        str(cell["cell_id"]): dict(cell)
        for cell in cells
        if isinstance(cell, Mapping) and cell.get("cell_id")
    }


class TwinBrainConsensusEngine:
    """Fuse two immutable brain reports into one auditable safety-union report."""

    def __init__(self, config: TwinBrainConfig | None = None) -> None:
        self.config = config or TwinBrainConfig()

    def reconcile(
        self,
        *,
        image_path: Path,
        pytorch_report: Mapping[str, Any] | None,
        keras_report: Mapping[str, Any] | None,
        pytorch_state: str = "completed",
        keras_state: str = "completed",
        reference_similarity: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """``reference_similarity``: HemoAtlas's comparison of the white cells
        with its atlas of confirmed cells (hemoscan.atlas.service), or None. It is read
        only: it adds hints for the reviewer and never changes a status."""
        if pytorch_state == "completed" and pytorch_report is None:
            raise InferenceContractError("PyTorch state is completed but report is missing")
        if keras_state == "completed" and keras_report is None:
            raise InferenceContractError("Keras state is completed but report is missing")
        if pytorch_report is None and keras_report is None:
            return {
                "consensus_config": asdict(self.config),
                "consensus_rules": consensus_rules(),
                "fusion": {
                    "status": "NoResult",
                    "decision_quality": "no_result",
                    "manual_review_required": True,
                    "immutable_by_llm": True,
                },
                "disagreements": [
                    {
                        "code": "TB_STACK_FAILURE",
                        "severity": "critical",
                        "scope": "case",
                        "message": "Both inference brains failed.",
                    }
                ],
            }

        pt_status = (
            _status_from_pytorch(pytorch_report)
            if pytorch_report is not None and pytorch_state == "completed"
            else None
        )
        keras_status = (
            _status_from_keras(keras_report)
            if keras_report is not None and keras_state == "completed"
            else None
        )
        image = decode_image(image_path)
        if image is None:
            raise InferenceContractError(f"Cannot decode Twin Brain image: {image_path}")

        disagreements: list[dict[str, Any]] = []
        detector_reconciliation: dict[str, Any] | None = None
        cells_analysis: list[dict[str, Any]] = []
        patches_analysis: list[dict[str, Any]] = []
        module_consensus: dict[str, Any] = {}
        material_disagreement = False

        if pytorch_report is not None and keras_report is not None:
            pt_input_hash = pytorch_report.get("input", {}).get("sha256")
            keras_input_hash = (
                keras_report.get("metadata", {}).get("input", {}).get("sha256")
            )
            if not pt_input_hash or pt_input_hash != keras_input_hash:
                raise InferenceContractError(
                    "Twin Brain reports do not refer to the same input SHA-256"
                )

            detector_reconciliation = reconcile_detections(
                _pytorch_detections(pytorch_report),
                _keras_native_detections(keras_report),
                minimum_iou=self.config.detector_match_iou,
            )
            mean_iou = detector_reconciliation["mean_iou"]
            detector_limited = bool(
                detector_reconciliation["pytorch_coverage"]
                < self.config.minimum_detector_coverage
                or detector_reconciliation["keras_coverage"]
                < self.config.minimum_detector_coverage
                or mean_iou is None
                or mean_iou < self.config.minimum_mean_iou
                or detector_reconciliation["class_conflict_count"] > 0
                or detector_reconciliation["pytorch_only_count"] > 0
                or detector_reconciliation["keras_only_count"] > 0
            )
            detector_reconciliation["adequacy"] = (
                "limited" if detector_limited else "adequate"
            )
            if detector_limited:
                material_disagreement = True
                disagreements.append(
                    {
                        "code": "TB_DETECTOR_DISAGREEMENT",
                        "severity": "warning",
                        "scope": "detector",
                        "message": (
                            "Detector parity coverage/localization did not meet "
                            "the configured Twin Brain gate."
                        ),
                    }
                )

            routing = keras_report.get("expert_routing", {})
            same_boxes = (
                isinstance(routing, Mapping)
                and (
                    routing.get(
                        "pytorch_canonical_cells_share_exact_bboxes"
                    )
                    is True
                    or routing.get("same_bboxes_as_pytorch_experts") is True
                )
            )
            if not same_boxes:
                material_disagreement = True
                disagreements.append(
                    {
                        "code": "TB_PREPROCESSING_CONTRACT_MISMATCH",
                        "severity": "warning",
                        "scope": "case",
                        "message": "Keras experts were not routed through PyTorch canonical boxes.",
                    }
                )

            pt_lookups = _pytorch_lookups(pytorch_report)
            keras_lookup = _keras_cell_lookup(keras_report)
            pt_detector_cells = _pytorch_detections(pytorch_report)
            detector_matches_by_pytorch_id = {
                str(row["pytorch_cell_id"]): row
                for row in detector_reconciliation["matches"]
            }
            detector_conflicts_by_pytorch_id = {
                str(row["pytorch_cell_id"]): row
                for row in detector_reconciliation["class_conflicts"]
            }
            detector_pytorch_only_ids = {
                str(row["cell_id"])
                for row in detector_reconciliation["pytorch_only"]
            }
            formula_counts = {name: 0 for name in WBC_CLASSES}
            formula_disagreements = 0
            all_like_union_count = 0
            reference_cells = (
                reference_similarity.get("cells", {})
                if isinstance(reference_similarity, Mapping)
                else {}
            )
            reference_assessed_count = 0
            reference_unknown_count = 0
            reference_differs_count = 0
            rbc_count = 0
            sickle_union_count = 0
            oval_union_count = 0
            sickle_split_count = 0
            oval_split_count = 0
            wbc_count = 0
            leukemia_split_count = 0
            platelet_count = 0
            platelet_union_count = 0
            platelet_split_count = 0
            keras_native_only_counts = {
                "RBC": 0,
                "WBC": 0,
                "Platelets": 0,
            }
            keras_native_only_sickle_count = 0
            keras_native_only_oval_count = 0
            keras_native_only_all_like_count = 0
            keras_native_only_platelet_outlier_count = 0
            for index, detection in enumerate(pt_detector_cells, start=1):
                cell_id = str(detection["cell_id"])
                class_name = str(detection["class_name"])
                detector_match = detector_matches_by_pytorch_id.get(cell_id)
                detector_conflict = detector_conflicts_by_pytorch_id.get(cell_id)
                if detector_match is not None:
                    detector_support = "dual_detector_match"
                    detector_provenance = {
                        "relationship": "matched_same_class",
                        "pytorch_native_cell_id": cell_id,
                        "keras_native_cell_id": detector_match["keras_cell_id"],
                        "match_iou": detector_match["iou"],
                        "confidence_delta": detector_match["confidence_delta"],
                        "keras_experts_routed_on_pytorch_bbox": True,
                    }
                elif detector_conflict is not None:
                    detector_support = "detector_class_conflict"
                    detector_provenance = {
                        "relationship": "class_conflict",
                        "pytorch_native_cell_id": cell_id,
                        "pytorch_class": detector_conflict["pytorch_class"],
                        "keras_native_cell_id": detector_conflict["keras_cell_id"],
                        "keras_class": detector_conflict["keras_class"],
                        "match_iou": detector_conflict["iou"],
                        "keras_experts_routed_on_pytorch_bbox": True,
                    }
                elif cell_id in detector_pytorch_only_ids:
                    detector_support = "pytorch_detector_only"
                    detector_provenance = {
                        "relationship": "pytorch_only",
                        "pytorch_native_cell_id": cell_id,
                        "keras_native_cell_id": None,
                        "match_iou": None,
                        "keras_experts_routed_on_pytorch_bbox": True,
                    }
                else:
                    raise InferenceContractError(
                        "PyTorch canonical cell is missing from detector "
                        f"reconciliation provenance: {cell_id}"
                    )
                keras_cell = keras_lookup.get(cell_id, {})
                experts = (
                    keras_cell.get("expert_predictions", {})
                    if isinstance(keras_cell, Mapping)
                    else {}
                )
                cell_disagreements: list[str] = []
                fused_status = "Green"
                expert_consensus: dict[str, Any] = {}

                if class_name == "RBC":
                    rbc_count += 1
                    pt_row = pt_lookups["rbc"].get(cell_id, {})
                    sickle = _binary_comparison(
                        role="sickle",
                        positive_class="sickle",
                        pytorch_probability=pt_row.get("sickle_probability"),
                        pytorch_candidate=pt_row.get("sickle_candidate"),
                        keras_prediction=(
                            experts.get("sickle_model_9")
                            if isinstance(experts, Mapping)
                            else None
                        ),
                        material_delta=self.config.material_probability_delta,
                    )
                    oval = _binary_comparison(
                        role="oval",
                        positive_class="oval",
                        pytorch_probability=pt_row.get("oval_probability"),
                        pytorch_candidate=pt_row.get("oval_candidate"),
                        keras_prediction=(
                            experts.get("oval_model_10")
                            if isinstance(experts, Mapping)
                            else None
                        ),
                        material_delta=self.config.material_probability_delta,
                    )
                    expert_consensus = {"sickle": sickle, "oval": oval}
                    sickle_union_count += int(sickle["safety_union_candidate"])
                    oval_union_count += int(oval["safety_union_candidate"])
                    sickle_split_count += int(
                        sickle["state"] == "threshold_disagreement"
                    )
                    oval_split_count += int(
                        oval["state"] == "threshold_disagreement"
                    )
                    for comparison in (sickle, oval):
                        cell_disagreements.extend(comparison["disagreement_codes"])
                        if comparison["safety_union_candidate"]:
                            fused_status = "Yellow"

                elif class_name == "WBC":
                    wbc_count += 1
                    pt_leukemia = pt_lookups["leukemia"].get(cell_id, {})
                    keras_leukemia = (
                        experts.get("leukemia_model_12")
                        if isinstance(experts, Mapping)
                        else None
                    )
                    leukemia = _binary_comparison(
                        role="leukemia",
                        positive_class="all",
                        pytorch_probability=pt_leukemia.get("all_probability"),
                        pytorch_candidate=pt_leukemia.get("red_candidate"),
                        keras_prediction=keras_leukemia,
                        material_delta=self.config.material_probability_delta,
                        keras_candidate_field="red_candidate",
                    )
                    if leukemia["safety_union_candidate"]:
                        all_like_union_count += 1
                        fused_status = "Red"
                    leukemia_split_count += int(
                        leukemia["state"] == "threshold_disagreement"
                    )
                    cell_disagreements.extend(leukemia["disagreement_codes"])

                    pt_formula = pt_lookups["formula"].get(cell_id, {})
                    keras_formula = (
                        experts.get("wbc_formula_model_13")
                        if isinstance(experts, Mapping)
                        else None
                    )
                    pt_accepted = pt_formula.get("accepted_class")
                    keras_accepted = (
                        keras_formula.get("accepted_class")
                        if isinstance(keras_formula, Mapping)
                        else None
                    )
                    if leukemia["safety_union_candidate"]:
                        formula_state = "excluded_all_like_safety_union"
                        consensus_class = None
                    elif (
                        pt_accepted in WBC_CLASSES
                        and keras_accepted in WBC_CLASSES
                        and pt_accepted == keras_accepted
                    ):
                        formula_state = "classified_consensus"
                        consensus_class = str(pt_accepted)
                        formula_counts[consensus_class] += 1
                    else:
                        formula_state = "unresolved_disagreement"
                        consensus_class = None
                        formula_disagreements += 1
                        cell_disagreements.append("TB_WBC_FORMULA_CLASS_SPLIT")
                        if fused_status != "Red":
                            fused_status = "Yellow"
                    expert_consensus = {
                        "leukemia": leukemia,
                        "wbc_formula": {
                            "pytorch_accepted_class": pt_accepted,
                            "keras_accepted_class": keras_accepted,
                            "state": formula_state,
                            "consensus_class": consensus_class,
                        },
                    }
                    reference = reference_cells.get(cell_id)
                    if isinstance(reference, Mapping):
                        reference = dict(reference)
                        if "atlas_class" in reference:
                            # A hint, not a vote: the formula and the status stay as the brains made them.
                            reference["second_opinion_differs"] = (
                                consensus_class is not None
                                and reference["atlas_class"] != consensus_class
                            )
                            reference_differs_count += int(reference["second_opinion_differs"])
                        reference_unknown_count += int(bool(reference.get("unknown_object")))
                        reference_assessed_count += 1
                        expert_consensus["reference_similarity"] = reference

                else:
                    platelet_count += 1
                    pt_platelet = pt_lookups["platelets"].get(cell_id, {})
                    keras_platelet = (
                        experts.get("platelet_autoencoder_14")
                        if isinstance(experts, Mapping)
                        else None
                    )
                    pt_score = pt_platelet.get("reconstruction_mse")
                    pt_threshold = (
                        pytorch_report.get("modules", {})
                        .get("platelets", {})
                        .get("anomaly_threshold")
                    )
                    keras_score = (
                        keras_platelet.get("reconstruction_mse")
                        if isinstance(keras_platelet, Mapping)
                        else None
                    )
                    keras_threshold = (
                        keras_platelet.get("threshold")
                        if isinstance(keras_platelet, Mapping)
                        else None
                    )
                    pt_outlier = pt_platelet.get("anomaly_candidate")
                    keras_outlier = (
                        keras_platelet.get("anomaly_candidate")
                        if isinstance(keras_platelet, Mapping)
                        else None
                    )
                    split = (
                        pt_outlier is not None
                        and keras_outlier is not None
                        and bool(pt_outlier) != bool(keras_outlier)
                    )
                    if split:
                        cell_disagreements.append("TB_PLATELET_OUTLIER_SPLIT")
                    union_outlier = bool(pt_outlier or keras_outlier)
                    platelet_union_count += int(union_outlier)
                    platelet_split_count += int(split)
                    if union_outlier or split:
                        fused_status = "Yellow"
                    expert_consensus = {
                        "platelet_outlier": {
                            "pytorch": {
                                "mse": pt_score,
                                "own_threshold": pt_threshold,
                                "outlier": pt_outlier,
                            },
                            "keras": {
                                "mse": keras_score,
                                "own_threshold": keras_threshold,
                                "outlier": keras_outlier,
                            },
                            "raw_mse_directly_comparable": False,
                            "safety_union_outlier": union_outlier,
                            "state": "split" if split else "concordant",
                        }
                    }

                if cell_disagreements:
                    material_disagreement = True
                    disagreements.append(
                        {
                            "code": "TB_CELL_EXPERT_DISAGREEMENT",
                            "severity": "critical" if fused_status == "Red" else "warning",
                            "scope": "cell",
                            "cell_id": cell_id,
                            "details": sorted(set(cell_disagreements)),
                        }
                    )
                cells_analysis.append(
                    {
                        "cell_id": cell_id,
                        "canonical_type": class_name,
                        "canonical_bbox_xyxy": list(detection["bbox_xyxy"]),
                        "crop_sha256": _pixel_crop_sha256(
                            image, detection["bbox_xyxy"]
                        ),
                        "detector_support": detector_support,
                        "detector_provenance": detector_provenance,
                        "experts": expert_consensus,
                        "fused_cell_status": fused_status,
                        "disagreement_codes": sorted(set(cell_disagreements)),
                    }
                )

            # Detector #8 may expose a cell that detector #0 did not retain.
            # Those cells are intentionally analysed by the Keras experts and
            # copied into the final Evidence Chain. They cannot participate in
            # strict dual-brain percentages, but a valid Red signal still
            # survives through the case-level maximum-severity rule.
            for keras_cell in sorted(
                keras_lookup.values(),
                key=lambda row: str(row.get("cell_id", "")),
            ):
                yolo = keras_cell.get("yolo", {})
                if (
                    not isinstance(yolo, Mapping)
                    or yolo.get("routing_source") != "keras_native_only"
                ):
                    continue
                cell_id = str(keras_cell.get("cell_id", ""))
                class_name = str(yolo.get("type", ""))
                bbox = yolo.get("bbox_xyxy", [])
                if (
                    not cell_id
                    or class_name not in CELL_CLASSES
                    or not isinstance(bbox, (list, tuple))
                    or len(bbox) != 4
                ):
                    continue
                bbox_xyxy = [int(value) for value in bbox]
                experts = keras_cell.get("expert_predictions", {})
                if not isinstance(experts, Mapping):
                    experts = {}
                cell_codes = [
                    "TB_DETECTOR_MISSING_OBJECT",
                    "TB_MISSING_EXPERT_RESULT",
                ]
                fused_status = (
                    "Red"
                    if keras_cell.get("final_status") == "Red"
                    else "Yellow"
                )
                expert_consensus: dict[str, Any]

                if class_name == "RBC":
                    sickle = _binary_comparison(
                        role="sickle",
                        positive_class="sickle",
                        pytorch_probability=None,
                        pytorch_candidate=None,
                        keras_prediction=experts.get("sickle_model_9"),
                        material_delta=self.config.material_probability_delta,
                    )
                    oval = _binary_comparison(
                        role="oval",
                        positive_class="oval",
                        pytorch_probability=None,
                        pytorch_candidate=None,
                        keras_prediction=experts.get("oval_model_10"),
                        material_delta=self.config.material_probability_delta,
                    )
                    keras_native_only_sickle_count += int(
                        sickle["safety_union_candidate"]
                    )
                    keras_native_only_oval_count += int(
                        oval["safety_union_candidate"]
                    )
                    expert_consensus = {"sickle": sickle, "oval": oval}
                elif class_name == "WBC":
                    leukemia = _binary_comparison(
                        role="leukemia",
                        positive_class="all",
                        pytorch_probability=None,
                        pytorch_candidate=None,
                        keras_prediction=experts.get("leukemia_model_12"),
                        material_delta=self.config.material_probability_delta,
                        keras_candidate_field="red_candidate",
                    )
                    if leukemia["safety_union_candidate"]:
                        keras_native_only_all_like_count += 1
                        all_like_union_count += 1
                        fused_status = "Red"
                    formula = experts.get("wbc_formula_model_13")
                    expert_consensus = {
                        "leukemia": leukemia,
                        "wbc_formula": {
                            "state": "keras_only_not_in_strict_consensus",
                            "pytorch_accepted_class": None,
                            "keras_accepted_class": (
                                formula.get("accepted_class")
                                if isinstance(formula, Mapping)
                                else None
                            ),
                            "consensus_class": None,
                        },
                    }
                else:
                    platelet = experts.get("platelet_autoencoder_14")
                    keras_mse = (
                        platelet.get("reconstruction_mse")
                        if isinstance(platelet, Mapping)
                        else None
                    )
                    keras_threshold = (
                        platelet.get("threshold")
                        if isinstance(platelet, Mapping)
                        else None
                    )
                    keras_outlier = (
                        bool(platelet.get("anomaly_candidate"))
                        if isinstance(platelet, Mapping)
                        and platelet.get("anomaly_candidate") is not None
                        else None
                    )
                    keras_native_only_platelet_outlier_count += int(
                        bool(keras_outlier)
                    )
                    expert_consensus = {
                        "platelet_outlier": {
                            "pytorch": {
                                "mse": None,
                                "own_threshold": None,
                                "outlier": None,
                            },
                            "keras": {
                                "mse": keras_mse,
                                "own_threshold": keras_threshold,
                                "outlier": keras_outlier,
                            },
                            "raw_mse_directly_comparable": False,
                            "safety_union_outlier": bool(keras_outlier),
                            "state": "keras_only",
                        }
                    }

                keras_native_only_counts[class_name] += 1
                material_disagreement = True
                disagreements.append(
                    {
                        "code": "TB_SINGLE_BRAIN_CELL_EVIDENCE",
                        "severity": (
                            "critical" if fused_status == "Red" else "warning"
                        ),
                        "scope": "cell",
                        "cell_id": cell_id,
                        "brain_id": "keras_brain",
                        "details": cell_codes,
                        "effect": (
                            "Red retained by no-veto fusion."
                            if fused_status == "Red"
                            else "Manual review required; excluded from strict consensus."
                        ),
                    }
                )
                cells_analysis.append(
                    {
                        "cell_id": cell_id,
                        "canonical_type": class_name,
                        "canonical_bbox_xyxy": bbox_xyxy,
                        "crop_sha256": _pixel_crop_sha256(image, bbox_xyxy),
                        "detector_support": "keras_native_only",
                        "native_keras_cell_id": yolo.get("native_cell_id"),
                        "experts": expert_consensus,
                        "fused_cell_status": fused_status,
                        "disagreement_codes": cell_codes,
                    }
                )

            module_consensus["rbc_shape"] = {
                "canonical_rbc_count": rbc_count,
                "keras_native_only_rbc_count": keras_native_only_counts["RBC"],
                "keras_native_only_sickle_candidate_count": (
                    keras_native_only_sickle_count
                ),
                "keras_native_only_oval_candidate_count": (
                    keras_native_only_oval_count
                ),
                "sickle_safety_union_count": sickle_union_count,
                "sickle_safety_union_percent": (
                    100.0 * sickle_union_count / rbc_count if rbc_count else None
                ),
                "sickle_threshold_split_count": sickle_split_count,
                "oval_safety_union_count": oval_union_count,
                "oval_safety_union_percent": (
                    100.0 * oval_union_count / rbc_count if rbc_count else None
                ),
                "oval_threshold_split_count": oval_split_count,
                "probabilities_averaged": False,
            }
            module_consensus["leukemia"] = {
                "canonical_wbc_count": wbc_count,
                "keras_native_only_wbc_count": keras_native_only_counts["WBC"],
                "keras_native_only_all_like_count": (
                    keras_native_only_all_like_count
                ),
                "all_like_safety_union_count": all_like_union_count,
                "leukemia_gate_split_count": leukemia_split_count,
                "red_rule": "any_valid_red",
                "probabilities_averaged": False,
            }
            module_consensus["platelets"] = {
                "canonical_platelet_count": platelet_count,
                "keras_native_only_platelet_count": (
                    keras_native_only_counts["Platelets"]
                ),
                "keras_native_only_outlier_count": (
                    keras_native_only_platelet_outlier_count
                ),
                "safety_union_outlier_count": platelet_union_count,
                "outlier_split_count": platelet_split_count,
                "raw_mse_directly_comparable": False,
            }
            formula_denominator = sum(formula_counts.values())
            formula_percentages = {
                name: (
                    100.0 * count / formula_denominator
                    if formula_denominator
                    else None
                )
                for name, count in formula_counts.items()
            }
            if isinstance(reference_similarity, Mapping):
                module_consensus["reference_similarity"] = {
                    "model_id": reference_similarity.get("model_id"),
                    "version": reference_similarity.get("version"),
                    "weights_sha256": reference_similarity.get("weights_sha256"),
                    "bank_sha256": reference_similarity.get("bank_sha256"),
                    "parts": reference_similarity.get("parts", {}),
                    "threshold": reference_similarity.get("threshold"),
                    "white_cells_assessed": reference_assessed_count,
                    "unknown_object_count": reference_unknown_count,
                    "second_opinion_differs_count": reference_differs_count,
                    "changes_status": False,
                }
            module_consensus["wbc_formula"] = {
                "classes": list(WBC_CLASSES),
                "strict_consensus_denominator": formula_denominator,
                "class_counts": formula_counts,
                "class_percentages": formula_percentages,
                "unresolved_disagreement_count": formula_disagreements,
                "all_like_safety_union_excluded_count": all_like_union_count,
                "adequate": (
                    formula_denominator
                    >= self.config.minimum_consensus_formula_cells
                ),
            }
            if (
                formula_denominator
                < self.config.minimum_consensus_formula_cells
            ):
                material_disagreement = True
                disagreements.append(
                    {
                        "code": "TB_INSUFFICIENT_SHARED_EVIDENCE",
                        "severity": "warning",
                        "scope": "wbc_formula",
                        "observed": formula_denominator,
                        "required": self.config.minimum_consensus_formula_cells,
                        "message": (
                            "Too few WBC received the same accepted subtype "
                            "from both brains."
                        ),
                    }
                )

            pt_anemia = (
                pytorch_report.get("modules", {}).get("anemia_patches", {})
            )
            keras_anemia = keras_report.get("summary", {}).get(
                "anemia_patches", {}
            )
            pt_patch_map = {
                tuple(int(value) for value in patch.get("bbox_xyxy", [])): patch
                for patch in pt_anemia.get("patches", [])
                if isinstance(patch, Mapping)
                and len(patch.get("bbox_xyxy", [])) == 4
            }
            keras_patch_map = {
                tuple(int(value) for value in patch.get("bbox_xyxy", [])): patch
                for patch in keras_anemia.get("patches", [])
                if isinstance(patch, Mapping)
                and len(patch.get("bbox_xyxy", [])) == 4
            }
            union_patch_candidates = 0
            patch_disagreement_count = 0
            for patch_index, bbox in enumerate(
                sorted(set(pt_patch_map) | set(keras_patch_map)),
                start=1,
            ):
                pt_patch = pt_patch_map.get(bbox)
                keras_patch = keras_patch_map.get(bbox)
                keras_prediction = (
                    keras_patch.get("prediction")
                    if isinstance(keras_patch, Mapping)
                    else None
                )
                keras_patch_probabilities = (
                    keras_prediction.get("probabilities")
                    if isinstance(keras_prediction, Mapping)
                    else None
                )
                pt_probability = (
                    _safe_probability(pt_patch.get("anemic_probability"))
                    if isinstance(pt_patch, Mapping)
                    else None
                )
                keras_probability = (
                    _safe_probability(keras_patch_probabilities.get("Anemic"))
                    if isinstance(keras_patch_probabilities, Mapping)
                    else None
                )
                pt_candidate = (
                    bool(pt_patch.get("anemic_candidate"))
                    if pt_probability is not None and isinstance(pt_patch, Mapping)
                    else None
                )
                keras_candidate = (
                    bool(keras_prediction.get("candidate"))
                    if keras_probability is not None
                    and isinstance(keras_prediction, Mapping)
                    else None
                )
                complete = pt_probability is not None and keras_probability is not None
                probability_delta = (
                    abs(pt_probability - keras_probability) if complete else None
                )
                patch_codes: list[str] = []
                if not complete:
                    patch_codes.append("TB_MISSING_EXPERT_RESULT")
                if complete and pt_candidate != keras_candidate:
                    patch_codes.append("TB_BINARY_THRESHOLD_SPLIT")
                if (
                    probability_delta is not None
                    and probability_delta >= self.config.material_probability_delta
                ):
                    patch_codes.append("TB_BINARY_SCORE_GAP")
                safety_union = bool(pt_candidate or keras_candidate)
                union_patch_candidates += int(safety_union)
                if patch_codes:
                    patch_disagreement_count += 1
                    material_disagreement = True
                patches_analysis.append(
                    {
                        "patch_id": f"ANEMIA_CONSENSUS_{patch_index:04d}",
                        "bbox_xyxy": list(bbox),
                        "crop_sha256": _pixel_crop_sha256(image, bbox),
                        "pytorch": {
                            "probability": pt_probability,
                            "candidate": pt_candidate,
                        },
                        "keras": {
                            "probability": keras_probability,
                            "candidate": keras_candidate,
                        },
                        "absolute_probability_delta": probability_delta,
                        "safety_union_candidate": safety_union,
                        "disagreement_codes": patch_codes,
                    }
                )
            if patch_disagreement_count:
                disagreements.append(
                    {
                        "code": "TB_ANEMIA_PATCH_SPLIT",
                        "severity": "warning",
                        "scope": "module",
                        "affected_patch_count": patch_disagreement_count,
                    }
                )
            pt_percent = _safe_probability(
                (
                    float(pt_anemia.get("anemic_candidate_percent")) / 100.0
                    if pt_anemia.get("anemic_candidate_percent") is not None
                    else None
                )
            )
            keras_percent = _safe_probability(
                (
                    float(keras_anemia.get("anemic_candidate_percent")) / 100.0
                    if keras_anemia.get("anemic_candidate_percent") is not None
                    else None
                )
            )
            anemia_delta_pp = (
                abs(pt_percent - keras_percent) * 100.0
                if pt_percent is not None and keras_percent is not None
                else None
            )
            anemia_material = bool(
                anemia_delta_pp is None
                or anemia_delta_pp >= self.config.material_anemia_percent_delta
            )
            if anemia_material:
                material_disagreement = True
                disagreements.append(
                    {
                        "code": "TB_ANEMIA_AGGREGATE_SPLIT",
                        "severity": "warning",
                        "scope": "module",
                        "absolute_percent_delta": anemia_delta_pp,
                    }
                )
            module_consensus["anemia"] = {
                "pytorch_candidate_percent": (
                    pt_percent * 100.0 if pt_percent is not None else None
                ),
                "keras_candidate_percent": (
                    keras_percent * 100.0 if keras_percent is not None else None
                ),
                "absolute_percent_delta": anemia_delta_pp,
                "matched_patch_count": len(
                    set(pt_patch_map) & set(keras_patch_map)
                ),
                "pytorch_only_patch_count": len(
                    set(pt_patch_map) - set(keras_patch_map)
                ),
                "keras_only_patch_count": len(
                    set(keras_patch_map) - set(pt_patch_map)
                ),
                "safety_union_candidate_count": union_patch_candidates,
                "safety_union_candidate_percent": (
                    100.0 * union_patch_candidates / len(patches_analysis)
                    if patches_analysis
                    else None
                ),
                "probabilities_averaged": False,
            }

        policy = apply_twin_brain_policy(
            pytorch_status=pt_status,
            keras_status=keras_status,
            pytorch_state=pytorch_state,
            keras_state=keras_state,
            material_cell_disagreement=material_disagreement,
        )
        final_status = policy["final_status"]

        # A brain's verdict must never be milder than its own cells. Both
        # stacks marking a WBC as ALL-like and still reporting Green is a
        # contradiction inside the reports; the cell evidence wins, as in the
        # rest of the no-veto fusion (scenarios LEUK-17/18, RBC-08, PLT-04).
        cell_floor = max(
            (str(cell["fused_cell_status"]) for cell in cells_analysis),
            key=STATUS_ORDER.__getitem__,
            default="Green",
        )
        if STATUS_ORDER[cell_floor] > STATUS_ORDER[final_status]:
            driving = [
                str(cell["cell_id"])
                for cell in cells_analysis
                if cell["fused_cell_status"] == cell_floor
            ]
            material_disagreement = True
            disagreements.append(
                {
                    "code": "TB_CELL_STATUS_ELEVATION",
                    "severity": "critical" if cell_floor == "Red" else "warning",
                    "scope": "case",
                    "cell_id": driving[0],
                    "cell_ids": driving,
                    "brain_status": final_status,
                    "cell_status": cell_floor,
                    "message": (
                        f"Brain verdicts gave {final_status}, but {len(driving)} "
                        f"cell(s) carry {cell_floor} evidence; the case follows the cells."
                    ),
                }
            )
            final_status = cell_floor

        if policy["degraded_consensus"]:
            disagreements.append(
                {
                    "code": "TB_STACK_FAILURE",
                    "severity": "warning",
                    "scope": "case",
                    "pytorch_state": pytorch_state,
                    "keras_state": keras_state,
                }
            )
        if policy["status_disagreement"]:
            disagreements.append(
                {
                    "code": "TB_STATUS_SPLIT",
                    "severity": "critical"
                    if final_status == "Red"
                    else "warning",
                    "scope": "case",
                    "pytorch_status": pt_status,
                    "keras_status": keras_status,
                }
            )

        decision_quality = (
            "full"
            if policy["both_brains_completed"] and not material_disagreement
            else "limited"
        )
        agreement_level = (
            "full"
            if not disagreements
            else "partial"
            if len(disagreements) <= 2
            else "discordant"
        )
        return {
            "consensus_config": asdict(self.config),
            "consensus_rules": consensus_rules(),
            "brain_statuses": {
                "pytorch": {"state": pytorch_state, "status": pt_status},
                "keras": {"state": keras_state, "status": keras_status},
            },
            "detector_reconciliation": detector_reconciliation,
            "cells_analysis": cells_analysis,
            "patches_analysis": patches_analysis,
            "module_consensus": module_consensus,
            "disagreements": disagreements,
            "fusion": {
                "status": final_status,
                "decision_quality": decision_quality,
                "technical_agreement": agreement_level,
                "manual_review_required": bool(
                    policy["manual_review_required"] or final_status != "Green"
                ),
                "fusion_rule": "safety_union_maximum_severity_no_veto",
                "probabilities_averaged": False,
                "immutable_by_llm": True,
                "both_brains_completed": policy["both_brains_completed"],
                "degraded_consensus": policy["degraded_consensus"],
            },
        }
