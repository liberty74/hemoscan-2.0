"""Stage 9: governed Active Learning and isolated shadow candidates."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import (  # noqa: E402
    ConsensusStatus,
    FeedbackTargetTask,
    FeedbackValidationStatus,
    ModelCandidateStatus,
    ReviewDecision,
    ReviewReasonCode,
    UserRole,
)
from hemoscan_backend.db.models import (  # noqa: E402
    Case,
    CaseBundleRevision,
    FeedbackLabel,
    GoldenDatasetItem,
    GoldenDatasetVersion,
    ModelCandidate,
)


def _headers(sign_in, user) -> dict[str, str]:
    token = sign_in(user.email)["tokens"]["access_token"]
    return {"Authorization": f"Bearer {token}"}


def _submit_wbc_formula_correction(client, headers, case, analysis):
    return client.post(
        f"/api/cases/{case.case_id}/reviews",
        headers=headers,
        json={
            "analysis_id": str(analysis.id),
            "decision": ReviewDecision.NOT_CONFIRMED.value,
            "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
            "close_case": False,
            "cell_corrections": [
                {
                    "cell_id": "CELL-0002",
                    "target_task": FeedbackTargetTask.WBC_FORMULA.value,
                    "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                    "corrected_class": "Lymphocyte",
                    "comment": "Manual morphology review.",
                }
            ],
        },
    )


def _materialize_fixture_crop(
    session_factory, storage, *, case_pk, bundle_sha256
) -> bytes:
    payload = b"\x89PNG\r\n\x1a\nstage9-golden-crop"
    encoded_sha = hashlib.sha256(payload).hexdigest()
    with session_factory() as db:
        case = db.get(Case, case_pk)
        revision = (
            db.query(CaseBundleRevision)
            .filter(
                CaseBundleRevision.case_pk == case_pk,
                CaseBundleRevision.bundle_content_sha256 == bundle_sha256,
            )
            .one()
        )
        bundle = dict(revision.bundle_json)
        artifacts = [dict(item) for item in bundle["artifacts"]]
        for artifact in artifacts:
            if artifact["artifact_id"] == "ART-CROP-0002":
                artifact["sha256"] = encoded_sha
        bundle["artifacts"] = artifacts
        revision.bundle_json = bundle
        tenant_id = case.organization.tenant_id
        revision_number = revision.revision
        db.commit()
        storage.objects[
            f"tenants/{tenant_id}/cases/{case.case_id}/"
            f"revisions/{revision_number:04d}/artifacts/crops/0002.png"
        ] = payload
    return payload


def _accepted_label(
    client,
    make_user,
    sign_in,
    completed_case,
    session_factory,
    storage,
):
    case, analysis, revision = completed_case(ConsensusStatus.YELLOW)
    crop_payload = _materialize_fixture_crop(
        session_factory,
        storage,
        case_pk=case.id,
        bundle_sha256=revision.bundle_content_sha256,
    )
    doctor = make_user(UserRole.HEMATOLOGIST, email="stage9-doctor@lab.test")
    submitted = _submit_wbc_formula_correction(
        client, _headers(sign_in, doctor), case, analysis
    )
    assert submitted.status_code == 201, submitted.text

    with session_factory() as db:
        label_id = db.query(FeedbackLabel).one().id

    director = make_user(UserRole.LAB_DIRECTOR, email="stage9-director@lab.test")
    director_headers = _headers(sign_in, director)
    accepted = client.post(
        f"/api/feedback/{label_id}/validate",
        headers=director_headers,
        json={
            "validation_status": FeedbackValidationStatus.ACCEPTED.value,
            "note": "Second specialist confirmed the WBC subtype.",
        },
    )
    assert accepted.status_code == 200, accepted.text
    return case, label_id, director_headers, crop_payload


def _seal_dataset(client, headers):
    return client.post(
        "/api/feedback/datasets",
        headers=headers,
        json={
            "target_task": FeedbackTargetTask.WBC_FORMULA.value,
            "data_use_basis": "deidentified_with_permission",
            "license_reference": "LAB-TEST-RESEARCH-APPROVAL-001",
            "deidentified_attested": True,
            "data_use_attested": True,
            "note": "Stage 9 controlled test dataset.",
        },
    )


class TestCorrectionContract:
    def test_unknown_cell_is_rejected(
        self, client, auth_headers, completed_case, session_factory
    ):
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=auth_headers(
                UserRole.HEMATOLOGIST, email="unknown-cell@lab.test"
            ),
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.NOT_CONFIRMED.value,
                "reason_code": ReviewReasonCode.MODEL_FALSE_NEGATIVE.value,
                "close_case": False,
                "cell_corrections": [
                    {
                        "cell_id": "CELL-NOT-IN-BUNDLE",
                        "target_task": FeedbackTargetTask.WBC_FORMULA.value,
                        "reason_code": ReviewReasonCode.MODEL_FALSE_NEGATIVE.value,
                        "corrected_class": "Monocyte",
                    }
                ],
            },
        )
        assert response.status_code == 422
        with session_factory() as db:
            assert db.query(FeedbackLabel).count() == 0

    def test_wrong_task_for_cell_is_rejected(
        self, client, auth_headers, completed_case
    ):
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        response = client.post(
            f"/api/cases/{case.case_id}/reviews",
            headers=auth_headers(
                UserRole.HEMATOLOGIST, email="wrong-task@lab.test"
            ),
            json={
                "analysis_id": str(analysis.id),
                "decision": ReviewDecision.NOT_CONFIRMED.value,
                "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                "close_case": False,
                "cell_corrections": [
                    {
                        "cell_id": "CELL-0002",
                        "target_task": FeedbackTargetTask.RBC_OVAL.value,
                        "reason_code": ReviewReasonCode.MODEL_FALSE_POSITIVE.value,
                        "corrected_class": "oval",
                    }
                ],
            },
        )
        assert response.status_code == 422
        assert "accepts only" in response.json()["detail"]

    def test_adjudication_is_one_time_and_rejection_needs_note(
        self,
        client,
        make_user,
        sign_in,
        completed_case,
        session_factory,
    ):
        case, analysis, _ = completed_case(ConsensusStatus.YELLOW)
        doctor = make_user(UserRole.HEMATOLOGIST, email="one-time@lab.test")
        response = _submit_wbc_formula_correction(
            client, _headers(sign_in, doctor), case, analysis
        )
        assert response.status_code == 201
        with session_factory() as db:
            label_id = db.query(FeedbackLabel).one().id

        director = make_user(UserRole.LAB_DIRECTOR, email="one-time-senior@lab.test")
        senior_headers = _headers(sign_in, director)
        no_note = client.post(
            f"/api/feedback/{label_id}/validate",
            headers=senior_headers,
            json={"validation_status": FeedbackValidationStatus.REJECTED.value},
        )
        assert no_note.status_code == 422

        accepted = client.post(
            f"/api/feedback/{label_id}/validate",
            headers=senior_headers,
            json={"validation_status": FeedbackValidationStatus.ACCEPTED.value},
        )
        assert accepted.status_code == 200
        rewrite = client.post(
            f"/api/feedback/{label_id}/validate",
            headers=senior_headers,
            json={
                "validation_status": FeedbackValidationStatus.REJECTED.value,
                "note": "Changed my mind.",
            },
        )
        assert rewrite.status_code == 409
        assert "immutable" in rewrite.json()["detail"]


class TestGoldenDataset:
    def test_seals_hashed_groupwise_dataset_and_deterministic_package(
        self,
        client,
        make_user,
        sign_in,
        completed_case,
        session_factory,
        storage,
    ):
        case, label_id, director_headers, crop_payload = _accepted_label(
            client,
            make_user,
            sign_in,
            completed_case,
            session_factory,
            storage,
        )
        sealed = _seal_dataset(client, director_headers)
        assert sealed.status_code == 201, sealed.text
        result = sealed.json()
        assert result["dataset_id"] == "GDS-WBC-FORMULA-0001"
        assert result["item_count"] == 1
        assert result["class_counts"] == {"Lymphocyte": 1}
        assert "test" not in result["split_counts"]

        with session_factory() as db:
            version = db.query(GoldenDatasetVersion).one()
            item = db.query(GoldenDatasetItem).one()
            assert item.feedback_label_id == label_id
            assert item.split in {"train", "val"}
            assert item.crop_sha256 == hashlib.sha256(crop_payload).hexdigest()
            manifest = version.manifest_json
            content = {k: v for k, v in manifest.items() if k != "integrity"}
            canonical = json.dumps(
                content,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            assert hashlib.sha256(canonical).hexdigest() == version.manifest_sha256
            serialized_manifest = json.dumps(manifest)
            assert case.case_id not in serialized_manifest
            assert str(label_id) not in serialized_manifest
            assert "reviewer_user_id" not in serialized_manifest
            assert "validated_by_user_id" not in serialized_manifest
            version_id = version.id

        package_one = client.get(
            f"/api/feedback/datasets/{version_id}/package.zip",
            headers=director_headers,
        )
        package_two = client.get(
            f"/api/feedback/datasets/{version_id}/package.zip",
            headers=director_headers,
        )
        assert package_one.status_code == 200
        assert package_one.content == package_two.content
        with zipfile.ZipFile(io.BytesIO(package_one.content)) as archive:
            names = archive.namelist()
            assert names[0] == "manifest.json"
            assert any(
                "/Lymphocyte/" in name and name.endswith(".png")
                for name in names
            )

        unchanged = _seal_dataset(client, director_headers)
        assert unchanged.status_code == 409
        assert "already contains exactly" in unchanged.json()["detail"]

    def test_attestations_are_mandatory(self, client, auth_headers):
        response = client.post(
            "/api/feedback/datasets",
            headers=auth_headers(
                UserRole.LAB_DIRECTOR, email="attestation@lab.test"
            ),
            json={
                "target_task": FeedbackTargetTask.WBC_FORMULA.value,
                "data_use_basis": "deidentified_with_permission",
                "license_reference": "approval",
                "deidentified_attested": False,
                "data_use_attested": True,
            },
        )
        assert response.status_code == 422


class TestShadowCandidate:
    def test_candidate_lifecycle_never_mutates_consensus_or_registry(
        self,
        client,
        make_user,
        sign_in,
        completed_case,
        session_factory,
        storage,
    ):
        case, _, director_headers, _ = _accepted_label(
            client,
            make_user,
            sign_in,
            completed_case,
            session_factory,
            storage,
        )
        sealed = _seal_dataset(client, director_headers)
        assert sealed.status_code == 201
        dataset_version_id = sealed.json()["id"]

        registry_path = Path("configs/model_registry.json")
        registry_before = hashlib.sha256(registry_path.read_bytes()).hexdigest()

        engineer = make_user(UserRole.ML_ENGINEER, email="stage9-ml@lab.test")
        engineer_headers = _headers(sign_in, engineer)
        registered = client.post(
            "/api/feedback/candidates",
            headers=engineer_headers,
            json={
                "model_id": "pt_5_wbc_formula_mobilenetv3_small",
                "candidate_version": "1.1.0-candidate.1",
                "framework": "pytorch_torchvision",
                "stack": "pytorch",
                "dataset_version_id": dataset_version_id,
                "checkpoint_sha256": "3" * 64,
                "training_config_sha256": "4" * 64,
                "locked_test_set_sha256": "5" * 64,
                "training_metrics": {
                    "macro_f1": 0.98,
                    "sensitivity": 0.98,
                    "specificity": 0.97,
                },
                "independent_test_metrics": {
                    "macro_f1": 0.96,
                    "sensitivity": 0.95,
                    "specificity": 0.97,
                },
                "note": "Offline training completed; not deployed.",
            },
        )
        assert registered.status_code == 201, registered.text
        candidate_id = registered.json()["id"]

        transitions = [
            (
                ModelCandidateStatus.INDEPENDENT_TEST_PASSED,
                {"evidence_sha256": "6" * 64, "test_case_count": 100},
            ),
            (
                ModelCandidateStatus.SHADOW_RUNNING,
                {
                    "evidence_sha256": "7" * 64,
                    "shadow_run_id": "SHADOW-001",
                    "shadow_protocol_sha256": "8" * 64,
                },
            ),
            (
                ModelCandidateStatus.SHADOW_PASSED,
                {
                    "evidence_sha256": "9" * 64,
                    "shadow_case_count": 100,
                    "critical_false_negative_count": 0,
                    "disagreement_rate": 0.03,
                },
            ),
        ]
        for target, evidence in transitions:
            response = client.post(
                f"/api/feedback/candidates/{candidate_id}/transition",
                headers=engineer_headers,
                json={
                    "to_status": target.value,
                    "evidence": evidence,
                    "note": f"Recorded {target.value}.",
                },
            )
            assert response.status_code == 200, response.text

        forbidden = client.post(
            f"/api/feedback/candidates/{candidate_id}/transition",
            headers=engineer_headers,
            json={
                "to_status": ModelCandidateStatus.RELEASE_APPROVED.value,
                "evidence": {
                    "evidence_sha256": "a" * 64,
                    "change_ticket": "REL-TEST-001",
                },
                "note": "Attempted self release.",
            },
        )
        assert forbidden.status_code == 403

        approved = client.post(
            f"/api/feedback/candidates/{candidate_id}/transition",
            headers=director_headers,
            json={
                "to_status": ModelCandidateStatus.RELEASE_APPROVED.value,
                "evidence": {
                    "evidence_sha256": "a" * 64,
                    "change_ticket": "REL-TEST-001",
                },
                "note": "Director approved a separate controlled release process.",
            },
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == ModelCandidateStatus.RELEASE_APPROVED.value

        with session_factory() as db:
            assert db.query(ModelCandidate).one().status is ModelCandidateStatus.RELEASE_APPROVED
            assert db.get(Case, case.id).consensus_status is ConsensusStatus.YELLOW
        assert hashlib.sha256(registry_path.read_bytes()).hexdigest() == registry_before
