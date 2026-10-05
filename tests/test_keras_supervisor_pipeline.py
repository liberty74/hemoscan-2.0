"""Fast contract tests for the Keras supervisor (no model inference required)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from keras_supervisor_pipeline import (  # noqa: E402
    DEFAULT_MODEL_ROOT,
    Detection,
    KerasPipelineConfig,
    KerasPipelineError,
    KerasModelRegistry,
    KerasSupervisorPipeline,
    LetterboxGeometry,
    ModelContractError,
    TensorFlowYoloDetector,
    _merge_canonical_and_native_only,
    _nms_indices,
)


def test_numpy_nms_keeps_highest_scoring_box() -> None:
    boxes = np.asarray(
        [
            [10.0, 10.0, 30.0, 30.0],
            [11.0, 11.0, 31.0, 31.0],
            [100.0, 100.0, 120.0, 120.0],
        ],
        dtype=np.float32,
    )
    scores = np.asarray([0.90, 0.80, 0.70], dtype=np.float32)

    assert _nms_indices(boxes, scores, 0.45, 10) == [0, 2]


def test_twin_routing_retains_only_unmatched_keras_native_cells() -> None:
    canonical = [
        Detection("RBC_0001", 0, "RBC", 1, 0.90, (0, 0, 20, 20)),
    ]
    native = [
        Detection("CELL_0001", 0, "RBC", 1, 0.88, (1, 1, 21, 21)),
        Detection("CELL_0002", 1, "WBC", 1, 0.80, (40, 40, 70, 70)),
    ]

    routed, native_mapping = _merge_canonical_and_native_only(
        canonical,
        native,
        minimum_iou=0.50,
    )

    assert [detection.cell_id for detection in routed] == [
        "RBC_0001",
        "KERAS_ONLY_WBC_0001",
    ]
    assert native_mapping == {"KERAS_ONLY_WBC_0001": "CELL_0002"}


def test_twin_routing_is_one_to_one_for_overlapping_native_cells() -> None:
    canonical = [
        Detection("RBC_0001", 0, "RBC", 1, 0.90, (0, 0, 20, 20)),
    ]
    native = [
        Detection("CELL_0001", 0, "RBC", 1, 0.88, (0, 0, 20, 20)),
        Detection("CELL_0002", 0, "RBC", 2, 0.81, (1, 1, 21, 21)),
    ]

    routed, native_mapping = _merge_canonical_and_native_only(
        canonical,
        native,
        minimum_iou=0.50,
    )

    assert len(routed) == 2
    assert routed[1].cell_id == "KERAS_ONLY_RBC_0002"
    assert native_mapping[routed[1].cell_id] == "CELL_0002"


def test_yolo_postprocess_is_class_aware_and_one_class_per_anchor() -> None:
    detector = object.__new__(TensorFlowYoloDetector)
    detector.confidence_threshold = 0.25
    detector.iou_threshold = 0.45
    detector.max_detections = 20
    predictions = np.asarray(
        [
            [100.0, 100.0, 50.0, 50.0, 0.90, 0.10, 0.05],
            [101.0, 101.0, 50.0, 50.0, 0.80, 0.15, 0.05],
            [100.0, 100.0, 50.0, 50.0, 0.10, 0.85, 0.05],
        ],
        dtype=np.float32,
    )
    geometry = LetterboxGeometry(
        original_width=640,
        original_height=640,
        input_width=640,
        input_height=640,
        scale=1.0,
        pad_left=0,
        pad_top=0,
    )

    decoded = detector._postprocess(predictions, geometry)

    assert len(decoded) == 2
    assert {row[0] for row in decoded} == {0, 1}
    assert max(row[1] for row in decoded) == pytest.approx(0.90)


def test_yolo_postprocess_rejects_non_probability_scores() -> None:
    detector = object.__new__(TensorFlowYoloDetector)
    detector.confidence_threshold = 0.25
    detector.iou_threshold = 0.45
    detector.max_detections = 20
    predictions = np.asarray(
        [[100.0, 100.0, 50.0, 50.0, 1.20, 0.10, 0.05]],
        dtype=np.float32,
    )
    geometry = LetterboxGeometry(640, 640, 640, 640, 1.0, 0, 0)

    with pytest.raises(ModelContractError):
        detector._postprocess(predictions, geometry)


def test_actual_model_inventory_and_class_order_pass_preflight() -> None:
    registry = KerasModelRegistry(DEFAULT_MODEL_ROOT)

    registry.preflight()

    assert tuple(registry.metadata["sickle"]["class_names"]) == (
        "normal",
        "sickle",
    )
    assert tuple(registry.metadata["anemia"]["class_names"]) == (
        "Anemic",
        "Healthy",
    )
    assert registry.platelet_threshold_payload["value"] > 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"leukemia_formula_gate_probability": 0.40},
        {"min_rbc_detections": -1},
        {"rbc_warning_percent": float("nan")},
    ],
)
def test_unsafe_config_is_rejected_before_tensorflow_load(
    tmp_path: Path,
    overrides: dict[str, object],
) -> None:
    image_path = tmp_path / "placeholder.jpg"
    image_path.write_bytes(b"not decoded during config validation")
    config = KerasPipelineConfig(image_path=image_path, **overrides)

    with pytest.raises(KerasPipelineError):
        KerasSupervisorPipeline(config)
