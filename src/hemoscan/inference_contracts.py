"""Pure safety contracts shared by inference, reports and future LLM agents."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


STATUS_ORDER = {"Green": 0, "Yellow": 1, "Red": 2}
REQUIRED_PYTORCH_BRAIN_REPORT_KEYS = {
    "schema_version",
    "governance",
    "input",
    "models",
    "thresholds",
    "detector",
    "modules",
    "verdict",
    "limitations",
}


class InferenceContractError(ValueError):
    """Raised for malformed model output or unsafe status transitions."""


def decode_image(path: Path) -> Any | None:
    """Decode an image from a Unicode-safe local path; return None on failure."""

    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        if not path.is_file():
            return None
        encoded = np.fromfile(str(path), dtype=np.uint8)
        if encoded.size == 0:
            return None
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None
    if image is None or not hasattr(image, "size") or int(image.size) == 0:
        return None
    return image


def validate_probabilities(
    values: Sequence[float],
    *,
    require_sum_one: bool = True,
    tolerance: float = 1e-5,
) -> tuple[float, ...]:
    """Validate a probability vector and return immutable finite floats."""

    if not values:
        raise InferenceContractError("Probability vector is empty")
    probabilities = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in probabilities):
        raise InferenceContractError("Probability vector contains non-finite values")
    if any(value < 0.0 or value > 1.0 for value in probabilities):
        raise InferenceContractError("Every probability must be in [0, 1]")
    if require_sum_one and not math.isclose(
        sum(probabilities), 1.0, rel_tol=0.0, abs_tol=tolerance
    ):
        raise InferenceContractError(
            f"Probability vector must sum to 1, got {sum(probabilities):.8f}"
        )
    return probabilities


def validate_class_mapping(
    class_names: Sequence[str], class_to_index: Mapping[str, int]
) -> None:
    expected = {name: index for index, name in enumerate(class_names)}
    actual = {str(name): int(index) for name, index in class_to_index.items()}
    if actual != expected:
        raise InferenceContractError(
            f"Class mapping mismatch: expected {expected}, got {actual}"
        )


def clip_bbox(
    bbox_xyxy: Sequence[float], *, image_width: int, image_height: int
) -> tuple[int, int, int, int] | None:
    """Clip xyxy to image bounds; return None for invalid/empty boxes."""

    if len(bbox_xyxy) != 4 or image_width < 1 or image_height < 1:
        return None
    values = [float(value) for value in bbox_xyxy]
    if any(not math.isfinite(value) for value in values):
        return None
    x1, y1, x2, y2 = values
    left = max(0, min(image_width, int(math.floor(x1))))
    top = max(0, min(image_height, int(math.floor(y1))))
    right = max(0, min(image_width, int(math.ceil(x2))))
    bottom = max(0, min(image_height, int(math.ceil(y2))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def crop_array(image: Any, bbox_xyxy: Sequence[float]) -> Any | None:
    """Safely crop an ndarray-like image; invalid crops do not crash a case."""

    if image is None or not hasattr(image, "shape") or len(image.shape) < 2:
        return None
    height, width = int(image.shape[0]), int(image.shape[1])
    clipped = clip_bbox(bbox_xyxy, image_width=width, image_height=height)
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped
    crop = image[y1:y2, x1:x2]
    if not hasattr(crop, "size") or int(crop.size) == 0:
        return None
    return crop


def platelet_is_outlier(mse: float, threshold: float) -> bool:
    score = float(mse)
    limit = float(threshold)
    if not math.isfinite(score) or not math.isfinite(limit) or limit < 0:
        raise InferenceContractError("MSE and threshold must be finite; threshold >= 0")
    return score > limit


def enforce_supervisor_status(
    supervisor_status: str, proposed_status: str
) -> str:
    """Agents may escalate a workflow flag but can never downgrade Supervisor."""

    if supervisor_status not in STATUS_ORDER or proposed_status not in STATUS_ORDER:
        raise InferenceContractError("Status must be Green, Yellow or Red")
    if STATUS_ORDER[proposed_status] < STATUS_ORDER[supervisor_status]:
        return supervisor_status
    return proposed_status


def apply_twin_brain_policy(
    *,
    pytorch_status: str | None,
    keras_status: str | None,
    pytorch_state: str = "completed",
    keras_state: str = "completed",
    material_cell_disagreement: bool = False,
) -> dict[str, Any]:
    """Fuse two production brains conservatively without averaging scores."""

    valid_states = {"completed", "failed", "unavailable"}
    if pytorch_state not in valid_states or keras_state not in valid_states:
        raise InferenceContractError("Brain state must be completed, failed or unavailable")
    if pytorch_state == "completed" and pytorch_status not in STATUS_ORDER:
        raise InferenceContractError("Completed PyTorch brain requires a valid status")
    if keras_state == "completed" and keras_status not in STATUS_ORDER:
        raise InferenceContractError("Completed Keras brain requires a valid status")

    available = [
        status
        for status, state in (
            (pytorch_status, pytorch_state),
            (keras_status, keras_state),
        )
        if state == "completed" and status in STATUS_ORDER
    ]
    if not available:
        raise InferenceContractError("No completed brain is available for consensus")

    both_completed = pytorch_state == "completed" and keras_state == "completed"
    status_disagreement = both_completed and pytorch_status != keras_status
    disagreement = bool(status_disagreement or material_cell_disagreement)
    fused_status = max(available, key=STATUS_ORDER.__getitem__)
    degraded = not both_completed
    if degraded and fused_status != "Red":
        fused_status = "Yellow"
    if disagreement and fused_status == "Green":
        fused_status = "Yellow"

    return {
        "decision_authority": "twin_brain_consensus",
        "final_status": fused_status,
        "pytorch_state": pytorch_state,
        "pytorch_status": pytorch_status if pytorch_state == "completed" else None,
        "keras_state": keras_state,
        "keras_status": keras_status if keras_state == "completed" else None,
        "both_brains_completed": both_completed,
        "degraded_consensus": degraded,
        "status_disagreement": bool(status_disagreement),
        "material_cell_disagreement": bool(material_cell_disagreement),
        "model_disagreement": bool(disagreement),
        "manual_review_required": bool(fused_status in {"Yellow", "Red"} or disagreement),
        "probabilities_averaged": False,
        "fusion_rule": "maximum_severity",
    }


def validate_pytorch_brain_report(report: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    missing = sorted(REQUIRED_PYTORCH_BRAIN_REPORT_KEYS - set(report))
    if missing:
        errors.append(f"Missing top-level report keys: {missing}")
    governance = report.get("governance")
    if not isinstance(governance, dict):
        errors.append("governance must be an object")
    else:
        if governance.get("decision_authority") != "twin_brain_consensus":
            errors.append(
                "governance.decision_authority must be twin_brain_consensus"
            )
        if governance.get("brain_id") != "pytorch_brain":
            errors.append("governance.brain_id must be pytorch_brain")
        if governance.get("standalone_status_is_final") is not False:
            errors.append("governance.standalone_status_is_final must be false")
        if not governance.get("model_registry_sha256"):
            errors.append("governance.model_registry_sha256 is required")
    models = report.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("models must be a non-empty object")
    else:
        for name, metadata in models.items():
            if not isinstance(metadata, dict):
                errors.append(f"models.{name} must be an object")
                continue
            for field in ("model_id", "version", "sha256"):
                if not metadata.get(field):
                    errors.append(f"models.{name}.{field} is required")
            if metadata.get("execution_role") != "production":
                errors.append(f"models.{name}.execution_role must be production")
            if metadata.get("brain_id") != "pytorch_brain":
                errors.append(f"models.{name}.brain_id must be pytorch_brain")
    verdict = report.get("verdict")
    status = verdict.get("status") if isinstance(verdict, dict) else None
    status_code = status.get("code") if isinstance(status, dict) else None
    if status_code not in STATUS_ORDER:
        errors.append("verdict.status.code must be Green, Yellow or Red")
    return errors


def validate_keras_brain_report(report: Mapping[str, Any]) -> list[str]:
    """Validate the Keras brain input before Twin Brain reconciliation."""

    errors: list[str] = []
    for field in ("metadata", "cells_analysis", "summary"):
        if field not in report:
            errors.append(f"{field} is required")
    metadata = report.get("metadata")
    if not isinstance(metadata, dict):
        return errors + ["metadata must be an object"]
    governance = metadata.get("governance")
    if not isinstance(governance, dict):
        errors.append("metadata.governance must be an object")
    else:
        if governance.get("decision_authority") != "twin_brain_consensus":
            errors.append(
                "metadata.governance.decision_authority must be "
                "twin_brain_consensus"
            )
        if governance.get("brain_id") != "keras_brain":
            errors.append("metadata.governance.brain_id must be keras_brain")
        if governance.get("standalone_status_is_final") is not False:
            errors.append(
                "metadata.governance.standalone_status_is_final must be false"
            )
        if not governance.get("model_registry_sha256"):
            errors.append(
                "metadata.governance.model_registry_sha256 is required"
            )
    models = metadata.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("metadata.models must be a non-empty object")
    else:
        for name, model in models.items():
            if not isinstance(model, dict):
                errors.append(f"metadata.models.{name} must be an object")
                continue
            for field in ("model_id", "version", "sha256"):
                if not model.get(field):
                    errors.append(f"metadata.models.{name}.{field} is required")
            if model.get("execution_role") != "production":
                errors.append(
                    f"metadata.models.{name}.execution_role must be production"
                )
            if model.get("brain_id") != "keras_brain":
                errors.append(
                    f"metadata.models.{name}.brain_id must be keras_brain"
                )
    summary = report.get("summary")
    status = summary.get("status") if isinstance(summary, dict) else None
    if status not in STATUS_ORDER:
        errors.append("summary.status must be Green, Yellow or Red")
    return errors


def validate_twin_brain_report(report: Mapping[str, Any]) -> list[str]:
    """Validate the final deterministic two-brain consensus artifact."""

    required = {
        "schema_version",
        "research_only",
        "metadata",
        "governance",
        "brain_runs",
        "detector_reconciliation",
        "cells_analysis",
        "module_consensus",
        "disagreements",
        "fusion",
        "limitations",
        "analysis_fingerprint_sha256",
    }
    errors: list[str] = []
    missing = sorted(required - set(report))
    if missing:
        errors.append(f"Missing Twin Brain report keys: {missing}")
    if report.get("schema_version") != "2.0.0":
        errors.append("Twin Brain schema_version must be 2.0.0")
    if report.get("research_only") is not True:
        errors.append("Twin Brain report must remain research_only")
    governance = report.get("governance")
    if not isinstance(governance, dict):
        errors.append("governance must be an object")
    else:
        if governance.get("architecture") != "twin_brain":
            errors.append("governance.architecture must be twin_brain")
        if governance.get("decision_authority") != "twin_brain_consensus":
            errors.append(
                "governance.decision_authority must be twin_brain_consensus"
            )
        if governance.get("llm_may_change_status") is not False:
            errors.append("governance.llm_may_change_status must be false")
    fusion = report.get("fusion")
    if not isinstance(fusion, dict):
        errors.append("fusion must be an object")
    else:
        status = fusion.get("status")
        if status not in {*STATUS_ORDER, "NoResult"}:
            errors.append("fusion.status must be Green, Yellow, Red or NoResult")
        if fusion.get("probabilities_averaged") is not False:
            errors.append("fusion.probabilities_averaged must be false")
        if fusion.get("immutable_by_llm") is not True:
            errors.append("fusion.immutable_by_llm must be true")
        brain_runs = report.get("brain_runs")
        if isinstance(brain_runs, dict):
            completed_statuses = [
                run.get("status")
                for run in brain_runs.values()
                if isinstance(run, dict) and run.get("state") == "completed"
            ]
            if "Red" in completed_statuses and status != "Red":
                errors.append("Any completed brain Red must make fusion Red")
            if (
                len(completed_statuses) < 2
                and completed_statuses
                and status not in {"Yellow", "Red"}
            ):
                errors.append(
                    "A degraded single-brain consensus cannot be Green"
                )
    return errors


def analysis_fingerprint(payload: Mapping[str, Any]) -> str:
    """Hash deterministic clinical content, excluding volatile runtime fields."""

    volatile = {
        "analysis_fingerprint_sha256",
        "artifacts",
        "case_id",
        "created_at",
        "created_at_utc",
        "completed_at",
        "duration_seconds",
        "report_path",
        "report_sha256",
        "summary_path",
        "annotated_image_path",
    }

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): clean(item)
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
                if str(key) not in volatile
            }
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, float):
            if not math.isfinite(value):
                raise InferenceContractError("Fingerprint payload contains non-finite float")
            return value
        return value

    encoded = json.dumps(
        clean(dict(payload)),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
