"""Safety and reproducibility contracts for Twin Brain inference."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.inference_contracts import (  # noqa: E402
    InferenceContractError,
    analysis_fingerprint,
    apply_twin_brain_policy,
    clip_bbox,
    crop_array,
    decode_image,
    enforce_supervisor_status,
    platelet_is_outlier,
    validate_class_mapping,
    validate_pytorch_brain_report,
    validate_probabilities,
)


def test_image_decoder_reads_unicode_path_and_rejects_corrupt_file(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "мазок_крови.png"
    image = np.full((12, 18, 3), 127, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    encoded.tofile(str(image_path))

    decoded = decode_image(image_path)

    assert decoded is not None
    assert decoded.shape == image.shape
    corrupt = tmp_path / "broken.jpg"
    corrupt.write_bytes(b"not an image")
    assert decode_image(corrupt) is None
    assert decode_image(tmp_path / "missing.jpg") is None


def test_bbox_is_clipped_and_empty_crop_never_crashes() -> None:
    image = np.zeros((10, 20, 3), dtype=np.uint8)

    assert clip_bbox(
        (-5.5, -4.0, 25.0, 12.0),
        image_width=20,
        image_height=10,
    ) == (0, 0, 20, 10)
    crop = crop_array(image, (-5.5, -4.0, 25.0, 12.0))
    assert crop is not None and crop.shape == image.shape
    assert crop_array(image, (5, 5, 5, 9)) is None
    assert crop_array(image, (30, 30, 40, 40)) is None
    assert crop_array(None, (0, 0, 1, 1)) is None


def test_class_mapping_must_match_checkpoint_order_exactly() -> None:
    validate_class_mapping(
        ["RBC", "WBC", "Platelets"],
        {"RBC": 0, "WBC": 1, "Platelets": 2},
    )
    with pytest.raises(InferenceContractError, match="Class mapping mismatch"):
        validate_class_mapping(
            ["RBC", "WBC", "Platelets"],
            {"RBC": 1, "WBC": 0, "Platelets": 2},
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        [],
        [-0.1, 1.1],
        [float("nan"), 0.5],
        [0.2, 0.2],
    ],
)
def test_invalid_probabilities_are_rejected(probabilities: list[float]) -> None:
    with pytest.raises(InferenceContractError):
        validate_probabilities(probabilities)


def test_valid_probabilities_remain_bounded() -> None:
    values = validate_probabilities([0.125, 0.875])
    assert values == pytest.approx((0.125, 0.875))
    assert all(0.0 <= value <= 1.0 for value in values)


def test_platelet_mse_threshold_is_strictly_greater_than() -> None:
    threshold = 0.0039094636682421

    assert platelet_is_outlier(threshold, threshold) is False
    assert platelet_is_outlier(threshold + 1e-12, threshold) is True
    with pytest.raises(InferenceContractError):
        platelet_is_outlier(float("nan"), threshold)


def test_llm_or_agent_can_never_downgrade_consensus_red() -> None:
    assert enforce_supervisor_status("Red", "Green") == "Red"
    assert enforce_supervisor_status("Red", "Yellow") == "Red"
    assert enforce_supervisor_status("Yellow", "Green") == "Yellow"
    assert enforce_supervisor_status("Green", "Red") == "Red"


@pytest.mark.parametrize(
    ("pytorch_status", "keras_status", "expected_status", "expected_disagreement"),
    [
        ("Red", "Green", "Red", True),
        ("Yellow", "Green", "Yellow", True),
        ("Green", "Red", "Red", True),
        ("Green", "Green", "Green", False),
    ],
)
def test_twin_brain_uses_maximum_severity_without_averaging(
    pytorch_status: str,
    keras_status: str,
    expected_status: str,
    expected_disagreement: bool,
) -> None:
    result = apply_twin_brain_policy(
        pytorch_status=pytorch_status,
        keras_status=keras_status,
    )

    assert result["final_status"] == expected_status
    assert result["decision_authority"] == "twin_brain_consensus"
    assert result["probabilities_averaged"] is False
    assert result["model_disagreement"] is expected_disagreement


def test_single_brain_failure_can_never_produce_green() -> None:
    result = apply_twin_brain_policy(
        pytorch_status="Green",
        keras_status=None,
        keras_state="failed",
    )

    assert result["final_status"] == "Yellow"
    assert result["degraded_consensus"] is True
    assert result["manual_review_required"] is True


def test_material_cell_disagreement_prevents_dual_green() -> None:
    result = apply_twin_brain_policy(
        pytorch_status="Green",
        keras_status="Green",
        material_cell_disagreement=True,
    )
    assert result["final_status"] == "Yellow"
    assert result["material_cell_disagreement"] is True


def _valid_report() -> dict[str, object]:
    return {
        "schema_version": "2.0.0",
        "governance": {
            "decision_authority": "twin_brain_consensus",
            "brain_id": "pytorch_brain",
            "standalone_status_is_final": False,
            "model_registry_sha256": "a" * 64,
        },
        "input": {"sha256": "b" * 64},
        "models": {
            "leukemia": {
                "model_id": "pt_4_leukemia_mobilenetv3_small",
                "version": "1.0.0",
                "sha256": "c" * 64,
                "execution_role": "production",
                "brain_id": "pytorch_brain",
            }
        },
        "thresholds": {"leukemia_red_probability": 0.5},
        "detector": {"total_detections": 1},
        "modules": {"wbc_leukemia": {"cells": []}},
        "verdict": {"status": {"code": "Red"}},
        "limitations": ["Research use only."],
    }


def test_pytorch_brain_report_requires_registry_identity_and_brain_role() -> None:
    report = _valid_report()
    assert validate_pytorch_brain_report(report) == []

    missing_version = copy.deepcopy(report)
    del missing_version["models"]["leukemia"]["version"]  # type: ignore[index]
    errors = validate_pytorch_brain_report(missing_version)
    assert any("models.leukemia.version" in error for error in errors)

    wrong_brain = copy.deepcopy(report)
    wrong_brain["models"]["leukemia"]["brain_id"] = "keras_brain"  # type: ignore[index]
    errors = validate_pytorch_brain_report(wrong_brain)
    assert any("brain_id must be pytorch_brain" in error for error in errors)


def test_repeated_analysis_has_stable_fingerprint_despite_runtime_fields() -> None:
    first = _valid_report()
    second = copy.deepcopy(first)
    first["created_at_utc"] = "2026-07-23T10:00:00+00:00"
    second["created_at_utc"] = "2026-07-23T10:00:01+00:00"
    first["duration_seconds"] = 1.2
    second["duration_seconds"] = 1.7

    assert analysis_fingerprint(first) == analysis_fingerprint(second)

    changed = copy.deepcopy(second)
    changed["verdict"]["status"]["code"] = "Yellow"  # type: ignore[index]
    assert analysis_fingerprint(first) != analysis_fingerprint(changed)
