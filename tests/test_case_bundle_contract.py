"""Self-contained contract tests for Canonical Case Bundle v1."""

from __future__ import annotations

import copy
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for import_root in (SRC_ROOT, SCRIPTS_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from build_case_bundle_schema import render_schema  # noqa: E402
from validate_case_bundle import main as validate_cli_main  # noqa: E402
from hemoscan.case_bundle.integrity import (  # noqa: E402
    append_audit_event,
    seal_case_bundle,
    verify_audit_chain,
    verify_case_bundle_integrity,
)
from hemoscan.case_bundle.models import (  # noqa: E402
    ActorRef,
    ModelEvidence,
    WBC_CLASSES,
    WBCFormulaSummary,
)
from hemoscan.case_bundle.validator import (  # noqa: E402
    CaseBundleValidationError,
    validate_case_bundle,
)


NOW = datetime(2026, 7, 23, 12, 0, tzinfo=timezone.utc)
SOURCE_SHA = "1" * 64
SOURCE_PIXEL_SHA = "2" * 64
PT_REPORT_SHA = "3" * 64
KERAS_REPORT_SHA = "4" * 64
TWIN_REPORT_SHA = "5" * 64
REGISTRY_SHA = "6" * 64
POLICY_SHA = "7" * 64
FINGERPRINT_SHA = "8" * 64
CROP_FILE_SHA = "9" * 64
CROP_PIXEL_SHA = "a" * 64
CHECKPOINT_SHA = "b" * 64

MODEL_ROLE_BY_NUMBER = {
    0: "detector",
    1: "sickle",
    2: "oval",
    3: "anemia",
    4: "leukemia",
    5: "wbc_formula",
    6: "platelets",
    8: "detector",
    9: "sickle",
    10: "oval",
    11: "anemia",
    12: "leukemia",
    13: "wbc_formula",
    14: "platelets",
}


def _artifact(
    artifact_id: str,
    *,
    kind: str,
    relative_path: str,
    sha256: str,
    media_type: str,
    image_metadata: dict[str, Any] | None = None,
    parent_artifact_id: str | None = None,
) -> dict[str, Any]:
    return {
        "artifact_id": artifact_id,
        "kind": kind,
        "relative_path": relative_path,
        "storage_uri": f"bundle://case-test/{relative_path}",
        "media_type": media_type,
        "sha256": sha256,
        "size_bytes": 1,
        "created_at": NOW,
        "created_by": {
            "actor_type": "service",
            "actor_id": "test-fixture",
        },
        "parent_artifact_id": parent_artifact_id,
        "image_metadata": image_metadata,
        "immutable": True,
    }


def _model_runs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, role in MODEL_ROLE_BY_NUMBER.items():
        is_pytorch = number <= 6
        brain_id = "pytorch_brain" if is_pytorch else "keras_brain"
        report_id = "ART-PT-REPORT" if is_pytorch else "ART-KERAS-REPORT"
        report_sha = PT_REPORT_SHA if is_pytorch else KERAS_REPORT_SHA
        rows.append(
            {
                "model_run_id": f"MR-TEST-{number:02d}",
                "analysis_id": "AN-TEST-01",
                "brain_id": brain_id,
                "expert_role": role,
                "model_id": f"test_model_{number}",
                "model_number": number,
                "model_version": "1.0.0",
                "framework": "pytorch" if is_pytorch else "tensorflow_keras",
                "checkpoint_sha256": CHECKPOINT_SHA,
                "registry_sha256": REGISTRY_SHA,
                "deployment_policy_sha256": POLICY_SHA,
                "clinical_role": f"Research role #{number}",
                "state": "completed",
                "execution_role": "production",
                "deployment_status": "research_twin_brain",
                "device": "cpu",
                "finished_at": NOW,
                "source_report_artifact_id": report_id,
                "source_report_sha256": report_sha,
                "analysis_fingerprint_sha256": FINGERPRINT_SHA,
                "training_dataset": "synthetic-contract-fixture",
                "dataset_version": "test",
                "classes": [],
                "input_size": [224, 224],
                "thresholds": {},
                "preprocessing": {"fixture": True},
                "registered_metrics": {},
                "limitations": ["Not a real model result."],
            }
        )
    return rows


def _sickle_evidence(
    *,
    evidence_id: str,
    model_run_id: str,
    brain_id: str,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "analysis_id": "AN-TEST-01",
        "model_run_id": model_run_id,
        "brain_id": brain_id,
        "expert_role": "sickle",
        "state": "completed",
        "score_kind": "positive_class_probability",
        "scores": {"sickle": 0.1},
        "scores_complete_distribution": False,
        "score_semantics": "P(sickle)",
        "predicted_label": "normal",
        "accepted_label": "normal",
        "positive_class": "sickle",
        "thresholds": {"candidate_threshold": 0.5},
        "candidate": False,
        "decision": "non_candidate",
        "eligible_for_downstream": True,
        "source_json_pointer": "/fixture/sickle",
        "technical_warnings": [],
    }


def _base_payload() -> dict[str, Any]:
    artifacts = [
        _artifact(
            "ART-SOURCE",
            kind="source_image",
            relative_path="artifacts/input/source.png",
            sha256=SOURCE_SHA,
            media_type="image/png",
            image_metadata={
                "width_px": 100,
                "height_px": 80,
                "channels": 3,
                "color_space": "BGR",
                "pixel_tensor_sha256": SOURCE_PIXEL_SHA,
            },
        ),
        _artifact(
            "ART-PT-REPORT",
            kind="pytorch_brain_report",
            relative_path="artifacts/reports/pytorch.json",
            sha256=PT_REPORT_SHA,
            media_type="application/json",
        ),
        _artifact(
            "ART-KERAS-REPORT",
            kind="keras_brain_report",
            relative_path="artifacts/reports/keras.json",
            sha256=KERAS_REPORT_SHA,
            media_type="application/json",
        ),
        _artifact(
            "ART-TWIN-REPORT",
            kind="twin_brain_report",
            relative_path="artifacts/reports/twin.json",
            sha256=TWIN_REPORT_SHA,
            media_type="application/json",
        ),
        _artifact(
            "ART-CROP-001",
            kind="cell_crop",
            relative_path="artifacts/crops/cell_001.png",
            sha256=CROP_FILE_SHA,
            media_type="image/png",
            parent_artifact_id="ART-SOURCE",
            image_metadata={
                "width_px": 20,
                "height_px": 20,
                "channels": 3,
                "color_space": "BGR",
                "pixel_tensor_sha256": CROP_PIXEL_SHA,
            },
        ),
    ]
    first_event = append_audit_event(
        [],
        timestamp=NOW,
        actor=ActorRef(actor_type="service", actor_id="contract-test"),
        action="case_bundle_created",
        target_refs=["CASE-TEST"],
        details={"fixture": True},
    )
    zero_formula = {class_name: 0 for class_name in WBC_CLASSES}
    null_percentages = {class_name: None for class_name in WBC_CLASSES}
    return {
        "schema_name": "hemoscan.case_bundle",
        "schema_version": "1.0.0",
        "bundle_id": "CB-TEST-01",
        "bundle_revision": 1,
        "case_id": "CASE-TEST",
        "sample_id": "SAMPLE-TEST",
        "patient_pseudonym": "PT-TEST",
        "tenant_id": "LAB-TEST",
        "analysis_id": "AN-TEST-01",
        "created_at": NOW,
        "updated_at": NOW,
        "lifecycle_status": "consensus_complete",
        "research_only": True,
        "privacy": {
            "data_classification": "pseudonymized_research",
            "direct_identifiers_present": False,
            "patient_reference_method": "random_token",
            "deidentification_profile": "hemoscan-research-v1",
            "metadata_sanitized": True,
            "external_llm_access_allowed": False,
            "retention_class": "test",
        },
        "input": {
            "source_image_artifact_id": "ART-SOURCE",
            "image_path": "artifacts/input/source.png",
            "image_sha256": SOURCE_SHA,
            "decoded_pixel_sha256": SOURCE_PIXEL_SHA,
            "original_filename": "source.png",
            "width_px": 100,
            "height_px": 80,
            "channels": 3,
            "color_space": "BGR",
            "bbox_convention": "xyxy_half_open_source_pixels",
            "microscope_id": "MIC-TEST",
            "magnification": None,
            "stain": None,
            "acquisition_time": NOW,
        },
        "clinical_context": {
            "cbc": {},
            "cbc_observations": [],
            "history_case_ids": [],
            "context_status": "not_provided",
        },
        "artifacts": artifacts,
        "analysis_cycles": [
            {
                "analysis_id": "AN-TEST-01",
                "consensus_run_id": "synthetic-run",
                "created_at": NOW,
                "source_image_sha256": SOURCE_SHA,
                "model_registry_sha256": REGISTRY_SHA,
                "deployment_policy_sha256": POLICY_SHA,
                "twin_report_artifact_id": "ART-TWIN-REPORT",
                "state": "completed",
                "status": "Yellow",
                "active": True,
            }
        ],
        "model_runs": _model_runs(),
        "detections": [
            {
                "detection_id": "DET-TEST-PT-01",
                "analysis_id": "AN-TEST-01",
                "model_run_id": "MR-TEST-00",
                "brain_id": "pytorch_brain",
                "native_cell_id": "RBC_0001",
                "class_name": "RBC",
                "class_index": 0,
                "confidence": 0.9,
                "bbox_xyxy": [10, 10, 30, 30],
                "bbox_space": "source_image_pixels",
                "bbox_convention": "xyxy_half_open",
                "was_clipped": False,
            },
            {
                "detection_id": "DET-TEST-KR-01",
                "analysis_id": "AN-TEST-01",
                "model_run_id": "MR-TEST-08",
                "brain_id": "keras_brain",
                "native_cell_id": "CELL_1",
                "class_name": "RBC",
                "class_index": 0,
                "confidence": 0.88,
                "bbox_xyxy": [10, 10, 30, 30],
                "bbox_space": "source_image_pixels",
                "bbox_convention": "xyxy_half_open",
                "was_clipped": False,
            },
        ],
        "cells_analysis": [
            {
                "cell_id": "CELL-TEST-001",
                "display_id": "#001",
                "analysis_id": "AN-TEST-01",
                "source_cell_ids": {
                    "pytorch": "RBC_0001",
                    "keras": "CELL_1",
                },
                "canonical_type": "RBC",
                "canonical_bbox_xyxy": [10, 10, 30, 30],
                "canonical_bbox_source": "pytorch",
                "crop_artifact_id": "ART-CROP-001",
                "canonical_pixel_tensor_sha256": CROP_PIXEL_SHA,
                "detector_evidence": {
                    "pytorch_detection_id": "DET-TEST-PT-01",
                    "keras_detection_id": "DET-TEST-KR-01",
                    "match_iou": 1.0,
                    "support": "dual_native_match",
                },
                "routing_provenance": {
                    "keras_expert_crop_source": "pytorch_canonical_bbox"
                },
                "expert_assessments": [
                    _sickle_evidence(
                        evidence_id="EVD-TEST-PT-01",
                        model_run_id="MR-TEST-01",
                        brain_id="pytorch_brain",
                    ),
                    _sickle_evidence(
                        evidence_id="EVD-TEST-KR-01",
                        model_run_id="MR-TEST-09",
                        brain_id="keras_brain",
                    ),
                ],
                "related_patch_ids": [],
                "fused_cell_status": "Green",
                "review_required": False,
                "reason_codes": [],
                "technical_warnings": [],
            }
        ],
        "patches_analysis": [],
        "supervisor_summary": {
            "analysis_id": "AN-TEST-01",
            "decision_authority": "twin_brain_consensus",
            "pytorch": {
                "brain_id": "pytorch_brain",
                "state": "completed",
                "provisional_status": "Green",
                "standalone_status_is_final": False,
                "source_report_artifact_id": "ART-PT-REPORT",
                "source_report_sha256": PT_REPORT_SHA,
                "analysis_fingerprint_sha256": FINGERPRINT_SHA,
                "detected_counts": {"RBC": 1, "WBC": 0, "Platelets": 0},
                "adequacy": {},
                "reasons": [],
            },
            "keras": {
                "brain_id": "keras_brain",
                "state": "completed",
                "provisional_status": "Green",
                "standalone_status_is_final": False,
                "source_report_artifact_id": "ART-KERAS-REPORT",
                "source_report_sha256": KERAS_REPORT_SHA,
                "analysis_fingerprint_sha256": FINGERPRINT_SHA,
                "detected_counts": {"RBC": 1, "WBC": 0, "Platelets": 0},
                "adequacy": {},
                "reasons": [],
            },
        },
        "consensus_summary": {
            "analysis_id": "AN-TEST-01",
            "source_schema": "twin_brain_report/2.0.0",
            "source_report_artifact_id": "ART-TWIN-REPORT",
            "source_report_sha256": TWIN_REPORT_SHA,
            "analysis_fingerprint_sha256": FINGERPRINT_SHA,
            "status": "Yellow",
            "decision_quality": "limited",
            "technical_agreement": "partial",
            "manual_review_required": True,
            "fusion_rule": "safety_union_maximum_severity_no_veto",
            "probabilities_averaged": False,
            "platelet_mse_directly_compared": False,
            "immutable_by_llm": True,
            "both_brains_completed": True,
            "degraded_consensus": False,
            "consensus_configuration": {"fixture": True},
            "wbc_formula": {
                "classes": list(WBC_CLASSES),
                "denominator": 0,
                "class_counts": zero_formula,
                "class_percentages": null_percentages,
                "excluded_all_like_count": 0,
                "unresolved_disagreement_count": 0,
                "adequate": False,
            },
            "module_summaries": {},
            "detector_reconciliation": {},
            "reasons": [],
            "technical_differences": [],
        },
        "quality_summary": {
            "analysis_id": "AN-TEST-01",
            "overall_quality": "limited",
            "input_readable": True,
            "analysis_completeness": "complete",
            "detector_adequacy": "adequate",
            "formula_adequacy": "insufficient",
            "cell_counts": {"total": 1, "RBC": 1, "WBC": 0, "Platelets": 0},
            "unreadable_crop_count": 0,
            "warnings": [],
            "focus_assessment_available": False,
            "stain_assessment_available": False,
            "exposure_assessment_available": False,
        },
        "agent_opinions": [],
        "human_reviews": [],
        "audit_log": [first_event.model_dump(mode="json")],
        "migrations": [],
        "extensions": {},
    }


def _sealed_bundle():
    return seal_case_bundle(_base_payload(), sealed_at=NOW)


def test_generated_schema_matches_committed_contract() -> None:
    schema_path = (
        PROJECT_ROOT / "configs" / "schemas" / "case_bundle_1_0_0.schema.json"
    )
    assert schema_path.read_text(encoding="utf-8") == render_schema()
    schema = json.loads(render_schema())
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["additionalProperties"] is False
    assert schema["properties"]["schema_version"]["const"] == "1.0.0"
    assert schema["properties"]["model_runs"]["minItems"] == 14
    assert schema["properties"]["model_runs"]["maxItems"] == 14


def test_synthetic_bundle_seals_and_validates_without_real_report() -> None:
    bundle = _sealed_bundle()
    validated = validate_case_bundle(bundle, verify_artifacts=False)
    assert validated.consensus_summary.status == "Yellow"
    assert len(validated.model_runs) == 14
    assert verify_case_bundle_integrity(validated) == []


def test_model_contract_rejects_wrong_brain_for_model_number() -> None:
    payload = _base_payload()
    keras_detector = next(
        row for row in payload["model_runs"] if row["model_number"] == 8
    )
    keras_detector["brain_id"] = "pytorch_brain"
    with pytest.raises((ValidationError, ValueError), match="Model #8"):
        seal_case_bundle(payload, sealed_at=NOW)


def test_bbox_outside_source_image_is_rejected() -> None:
    payload = _base_payload()
    payload["detections"][0]["bbox_xyxy"] = [10, 10, 101, 30]
    with pytest.raises((ValidationError, ValueError), match="bbox exceeds"):
        seal_case_bundle(payload, sealed_at=NOW)


def test_candidate_must_match_score_and_threshold() -> None:
    payload = _base_payload()
    payload["cells_analysis"][0]["expert_assessments"][0]["candidate"] = True
    bundle = seal_case_bundle(payload, sealed_at=NOW)
    with pytest.raises(
        CaseBundleValidationError,
        match="candidate does not match",
    ):
        validate_case_bundle(bundle, verify_artifacts=False)


def test_tampering_with_model_fact_breaks_integrity() -> None:
    payload = _sealed_bundle().model_dump(mode="json")
    payload["cells_analysis"][0]["fused_cell_status"] = "Red"
    errors = verify_case_bundle_integrity(payload)
    assert "Immutable sections SHA-256 mismatch" in errors
    assert "Bundle content SHA-256 mismatch" in errors


def test_audit_payload_tampering_is_detected() -> None:
    payload = _sealed_bundle().model_dump(mode="json")
    payload["audit_log"][0]["details"]["fixture"] = False
    errors = verify_case_bundle_integrity(payload)
    assert any("Audit payload hash mismatch" in error for error in errors)
    assert any("Audit event hash mismatch" in error for error in errors)


def test_audit_chain_rejects_backwards_timestamp() -> None:
    first = append_audit_event(
        [],
        timestamp=NOW,
        actor=ActorRef(actor_type="system", actor_id="test"),
        action="first",
    )
    second = append_audit_event(
        [first],
        timestamp=NOW - timedelta(seconds=1),
        actor=ActorRef(actor_type="system", actor_id="test"),
        action="second",
    )
    assert any(
        "timestamp moves backwards" in error
        for error in verify_audit_chain([first, second])
    )


def test_revision_after_one_requires_previous_bundle_hash() -> None:
    payload = _base_payload()
    payload["bundle_revision"] = 2
    with pytest.raises(ValueError, match="require previous bundle"):
        seal_case_bundle(payload, sealed_at=NOW)


def test_wbc_formula_percentages_must_match_counts() -> None:
    counts = {class_name: 0 for class_name in WBC_CLASSES}
    counts["Neutrophil"] = 1
    percentages = {class_name: 0.0 for class_name in WBC_CLASSES}
    percentages["Lymphocyte"] = 100.0
    with pytest.raises(ValidationError, match="must match class counts"):
        WBCFormulaSummary(
            classes=list(WBC_CLASSES),
            denominator=1,
            class_counts=counts,
            class_percentages=percentages,
            excluded_all_like_count=0,
            unresolved_disagreement_count=0,
            adequate=False,
        )


def test_model_evidence_rejects_non_probability() -> None:
    payload = _sickle_evidence(
        evidence_id="EVD-BAD-01",
        model_run_id="MR-TEST-01",
        brain_id="pytorch_brain",
    )
    payload["scores"] = {"sickle": 1.01}
    with pytest.raises(ValidationError, match=r"must be in \[0, 1\]"):
        ModelEvidence.model_validate(payload)


def test_validator_requires_materialized_artifacts_when_enabled(
    tmp_path: Path,
) -> None:
    bundle = _sealed_bundle()
    with pytest.raises(CaseBundleValidationError, match="artifact file is missing"):
        validate_case_bundle(
            bundle,
            bundle_root=tmp_path,
            verify_artifacts=True,
        )


def test_validation_cli_supports_manifest_only_mode(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_path = tmp_path / "case_bundle.json"
    bundle_path.write_text(
        _sealed_bundle().model_dump_json(indent=2),
        encoding="utf-8",
    )
    assert validate_cli_main([str(bundle_path), "--skip-artifacts", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["valid"] is True
    assert output["model_run_count"] == 14
    assert output["artifacts_verified"] is False
