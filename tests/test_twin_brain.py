"""Deterministic tests for cell matching and Twin Brain safety fusion."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.twin_brain import (  # noqa: E402
    TwinBrainConfig,
    TwinBrainConsensusEngine,
    reconcile_detections,
)


def _det(
    cell_id: str,
    class_name: str,
    bbox: list[int],
    confidence: float = 0.9,
) -> dict:
    return {
        "cell_id": cell_id,
        "class_name": class_name,
        "bbox_xyxy": bbox,
        "confidence": confidence,
    }


def test_detector_matching_is_same_class_one_to_one_and_deterministic() -> None:
    pytorch = [
        _det("RBC_1", "RBC", [0, 0, 20, 20]),
        _det("WBC_1", "WBC", [30, 0, 50, 20]),
    ]
    keras = [
        _det("CELL_A", "RBC", [1, 1, 21, 21]),
        _det("CELL_B", "WBC", [31, 1, 51, 21]),
    ]

    first = reconcile_detections(pytorch, keras, minimum_iou=0.5)
    second = reconcile_detections(pytorch, keras, minimum_iou=0.5)

    assert first == second
    assert first["matched_same_class_count"] == 2
    assert first["pytorch_only_count"] == 0
    assert first["keras_only_count"] == 0
    assert first["class_conflict_count"] == 0


def _reports(image_sha: str, *, keras_all: float = 0.1) -> tuple[dict, dict]:
    pt_cells = [
        _det("RBC_0001", "RBC", [5, 5, 30, 30]),
        _det("WBC_0001", "WBC", [40, 5, 70, 35]),
        _det("Platelets_0001", "Platelets", [75, 5, 90, 20]),
    ]
    pt = {
        "input": {"sha256": image_sha},
        "verdict": {"status": {"code": "Green"}},
        "detector": {"cells": pt_cells},
        "modules": {
            "rbc_shape": {
                "cells": [
                    {
                        "cell_id": "RBC_0001",
                        "sickle_probability": 0.05,
                        "sickle_candidate": False,
                        "oval_probability": 0.05,
                        "oval_candidate": False,
                    }
                ]
            },
            "anemia_patches": {"anemic_candidate_percent": 0.0},
            "wbc_leukemia": {
                "cells": [
                    {
                        "cell_id": "WBC_0001",
                        "all_probability": 0.1,
                        "red_candidate": False,
                    }
                ]
            },
            "wbc_formula": {
                "cells": [
                    {
                        "cell_id": "WBC_0001",
                        "accepted_class": "Neutrophil",
                    }
                ]
            },
            "platelets": {
                "anomaly_threshold": 0.004,
                "cells": [
                    {
                        "cell_id": "Platelets_0001",
                        "reconstruction_mse": 0.001,
                        "anomaly_candidate": False,
                    }
                ],
            },
        },
    }
    keras_cells = [
        {
            "cell_id": "RBC_0001",
            "expert_predictions": {
                "sickle_model_9": {
                    "probabilities": {"normal": 0.94, "sickle": 0.06},
                    "candidate": False,
                },
                "oval_model_10": {
                    "probabilities": {"normal": 0.94, "oval": 0.06},
                    "candidate": False,
                },
            },
        },
        {
            "cell_id": "WBC_0001",
            "expert_predictions": {
                "leukemia_model_12": {
                    "probabilities": {"all": keras_all, "hem": 1.0 - keras_all},
                    "red_candidate": keras_all >= 0.5,
                },
                "wbc_formula_model_13": {
                    "accepted_class": "Neutrophil",
                    "status": "classified",
                },
            },
        },
        {
            "cell_id": "Platelets_0001",
            "expert_predictions": {
                "platelet_autoencoder_14": {
                    "reconstruction_mse": 0.002,
                    "threshold": 0.006,
                    "anomaly_candidate": False,
                }
            },
        },
    ]
    keras = {
        "metadata": {"input": {"sha256": image_sha}},
        "summary": {
            "status": "Red" if keras_all >= 0.5 else "Green",
            "anemia_patches": {"anemic_candidate_percent": 0.0},
        },
        "expert_routing": {"same_bboxes_as_pytorch_experts": True},
        "native_detector": {
            "cells": [
                _det("CELL_1", "RBC", [5, 5, 30, 30]),
                _det("CELL_2", "WBC", [40, 5, 70, 35]),
                _det("CELL_3", "Platelets", [75, 5, 90, 20]),
            ]
        },
        "cells_analysis": keras_cells,
    }
    return pt, keras


def _image(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "smear.png"
    image = np.full((100, 100, 3), 150, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)
    assert success
    encoded.tofile(str(path))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_dual_green_concordant_reports_can_remain_green(tmp_path: Path) -> None:
    image_path, image_sha = _image(tmp_path)
    pt, keras = _reports(image_sha)
    engine = TwinBrainConsensusEngine(
        TwinBrainConfig(minimum_consensus_formula_cells=1)
    )

    result = engine.reconcile(
        image_path=image_path,
        pytorch_report=pt,
        keras_report=keras,
    )

    assert result["fusion"]["status"] == "Green"
    assert result["fusion"]["probabilities_averaged"] is False
    assert result["fusion"]["technical_agreement"] == "full"
    assert result["module_consensus"]["wbc_formula"][
        "strict_consensus_denominator"
    ] == 1
    platelet = result["cells_analysis"][2]["experts"]["platelet_outlier"]
    assert platelet["raw_mse_directly_comparable"] is False
    assert {
        cell["detector_support"] for cell in result["cells_analysis"]
    } == {"dual_detector_match"}
    rbc = result["cells_analysis"][0]
    assert rbc["detector_provenance"] == {
        "relationship": "matched_same_class",
        "pytorch_native_cell_id": "RBC_0001",
        "keras_native_cell_id": "CELL_1",
        "match_iou": 1.0,
        "confidence_delta": 0.0,
        "keras_experts_routed_on_pytorch_bbox": True,
    }
    assert result["consensus_config"] == {
        "detector_match_iou": 0.5,
        "minimum_detector_coverage": 0.9,
        "minimum_mean_iou": 0.85,
        "material_probability_delta": 0.35,
        "material_anemia_percent_delta": 20.0,
        "minimum_consensus_formula_cells": 1,
    }


def test_detector_support_distinguishes_pytorch_only_and_class_conflict(
    tmp_path: Path,
) -> None:
    image_path, image_sha = _image(tmp_path)
    pt, keras = _reports(image_sha)
    keras["native_detector"]["cells"] = [
        _det("CELL_CONFLICT", "WBC", [5, 5, 30, 30]),
        _det("CELL_2", "WBC", [40, 5, 70, 35]),
    ]
    engine = TwinBrainConsensusEngine(
        TwinBrainConfig(minimum_consensus_formula_cells=1)
    )

    result = engine.reconcile(
        image_path=image_path,
        pytorch_report=pt,
        keras_report=keras,
    )

    by_id = {cell["cell_id"]: cell for cell in result["cells_analysis"]}
    conflict = by_id["RBC_0001"]
    assert conflict["detector_support"] == "detector_class_conflict"
    assert conflict["detector_provenance"] == {
        "relationship": "class_conflict",
        "pytorch_native_cell_id": "RBC_0001",
        "pytorch_class": "RBC",
        "keras_native_cell_id": "CELL_CONFLICT",
        "keras_class": "WBC",
        "match_iou": 1.0,
        "keras_experts_routed_on_pytorch_bbox": True,
    }
    pytorch_only = by_id["Platelets_0001"]
    assert pytorch_only["detector_support"] == "pytorch_detector_only"
    assert pytorch_only["detector_provenance"] == {
        "relationship": "pytorch_only",
        "pytorch_native_cell_id": "Platelets_0001",
        "keras_native_cell_id": None,
        "match_iou": None,
        "keras_experts_routed_on_pytorch_bbox": True,
    }


def test_any_valid_leukemia_red_survives_other_brain_green(
    tmp_path: Path,
) -> None:
    image_path, image_sha = _image(tmp_path)
    pt, keras = _reports(image_sha, keras_all=0.9)
    engine = TwinBrainConsensusEngine(
        TwinBrainConfig(minimum_consensus_formula_cells=1)
    )

    result = engine.reconcile(
        image_path=image_path,
        pytorch_report=pt,
        keras_report=keras,
    )

    assert result["fusion"]["status"] == "Red"
    wbc = next(
        cell for cell in result["cells_analysis"] if cell["canonical_type"] == "WBC"
    )
    assert wbc["experts"]["leukemia"]["safety_union_candidate"] is True
    assert (
        wbc["experts"]["wbc_formula"]["state"]
        == "excluded_all_like_safety_union"
    )


def test_keras_native_only_all_like_cell_is_kept_as_red_evidence(
    tmp_path: Path,
) -> None:
    image_path, image_sha = _image(tmp_path)
    pt, keras = _reports(image_sha)
    keras["summary"]["status"] = "Red"
    keras["expert_routing"] = {
        "source": "pytorch_canonical_plus_keras_native_only",
        "pytorch_canonical_cells_share_exact_bboxes": True,
        "keras_native_only_cell_count": 1,
    }
    keras["native_detector"]["cells"].append(
        _det("CELL_NATIVE_WBC", "WBC", [10, 50, 35, 80])
    )
    keras["cells_analysis"].append(
        {
            "cell_id": "KERAS_ONLY_WBC_0002",
            "yolo": {
                "type": "WBC",
                "bbox_xyxy": [10, 50, 35, 80],
                "routing_source": "keras_native_only",
                "native_cell_id": "CELL_NATIVE_WBC",
            },
            "final_status": "Red",
            "expert_predictions": {
                "leukemia_model_12": {
                    "probabilities": {"all": 0.91, "hem": 0.09},
                    "red_candidate": True,
                },
                "wbc_formula_model_13": {
                    "status": "excluded_all_like",
                    "accepted_class": None,
                },
            },
        }
    )
    engine = TwinBrainConsensusEngine(
        TwinBrainConfig(minimum_consensus_formula_cells=1)
    )

    result = engine.reconcile(
        image_path=image_path,
        pytorch_report=pt,
        keras_report=keras,
    )

    assert result["fusion"]["status"] == "Red"
    keras_only = next(
        cell
        for cell in result["cells_analysis"]
        if cell["cell_id"] == "KERAS_ONLY_WBC_0002"
    )
    assert keras_only["detector_support"] == "keras_native_only"
    assert keras_only["fused_cell_status"] == "Red"
    assert (
        result["module_consensus"]["leukemia"][
            "keras_native_only_all_like_count"
        ]
        == 1
    )
