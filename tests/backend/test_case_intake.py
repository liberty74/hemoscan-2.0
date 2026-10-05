"""Upload path: validation, pseudonymity and queue dispatch."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import AnalysisState, CaseLifecycle, UserRole
from hemoscan_backend.services.identifiers import (
    IdentifierError,
    validate_contract_id,
    validate_pseudonym,
)
from hemoscan_backend.services.uploads import UploadRejected, validate_image
from hemoscan_backend.storage import case_object_key


def _upload(client, headers, image_bytes, **overrides):
    data = {
        "sample_id": "LAB-2026-00042",
        "patient_pseudonym": "PT-2D7A",
        "microscope_id": "MIC-01",
        **overrides,
    }
    return client.post(
        "/api/cases",
        headers=headers,
        data=data,
        files={"image": ("smear.png", io.BytesIO(image_bytes), "image/png")},
    )


class TestUpload:
    def test_successful_upload_creates_a_queued_analysis(
        self, client, auth_headers, smear_png, queue, storage
    ):
        response = _upload(client, auth_headers(UserRole.LAB_TECH), smear_png)
        assert response.status_code == 201, response.text

        payload = response.json()
        assert payload["case"]["case_id"] == "CASE-2026-000001"
        assert payload["case"]["lifecycle_status"] == CaseLifecycle.ANALYZING.value
        assert payload["analysis"]["state"] == AnalysisState.QUEUED.value
        # No colour exists until the Consensus Engine has run.
        assert payload["case"]["consensus_status"] is None
        assert payload["case"]["manual_review_required"] is True

        assert len(queue.enqueued) == 1
        assert list(storage.objects) == [
            "tenants/LAB-TEST/cases/CASE-2026-000001/artifacts/input/source.png"
        ]

    def test_object_keys_are_tenant_scoped_and_cannot_traverse(self):
        first = case_object_key(
            "CASE-2026-000001", "artifacts/crops/1.png", tenant_id="LAB-A"
        )
        second = case_object_key(
            "CASE-2026-000001", "artifacts/crops/1.png", tenant_id="LAB-B"
        )

        assert first != second
        assert first.startswith("tenants/LAB-A/cases/")
        newer = case_object_key(
            "CASE-2026-000001", "artifacts/crops/1.png",
            tenant_id="LAB-A", revision=2,
        )
        older = case_object_key(
            "CASE-2026-000001", "artifacts/crops/1.png",
            tenant_id="LAB-A", revision=1,
        )
        assert older != newer
        assert "/revisions/0002/" in newer
        with pytest.raises(ValueError, match="Unsafe bundle revision"):
            case_object_key(
                "CASE-2026-000001", "case_bundle.json",
                tenant_id="LAB-A", revision=0,
            )
        with pytest.raises(ValueError, match="Unsafe relative object path"):
            case_object_key(
                "CASE-2026-000001", "../other-lab/source.png", tenant_id="LAB-A"
            )
        with pytest.raises(ValueError, match="Unsafe relative object path"):
            case_object_key(
                "CASE-2026-000001", "C:/Windows/private.txt", tenant_id="LAB-A"
            )

    def test_case_ids_increment_within_an_organization(
        self, client, auth_headers, smear_png
    ):
        headers = auth_headers(UserRole.LAB_TECH)
        first = _upload(client, headers, smear_png)
        second = _upload(client, headers, smear_png, sample_id="LAB-2026-00043")
        assert first.json()["case"]["case_id"] == "CASE-2026-000001"
        assert second.json()["case"]["case_id"] == "CASE-2026-000002"

    def test_corrupt_file_is_rejected_at_intake(self, client, auth_headers, queue):
        response = _upload(client, auth_headers(UserRole.LAB_TECH), b"this is not an image")
        assert response.status_code == 422
        assert "could not be decoded" in response.json()["detail"]
        # Nothing was queued, so no worker time is spent on a dead case.
        assert queue.enqueued == []

    def test_auditor_cannot_upload(self, client, auth_headers, smear_png):
        response = _upload(client, auth_headers(UserRole.AUDITOR), smear_png)
        assert response.status_code == 403

    def test_storage_failure_does_not_leave_a_half_case(
        self, client, auth_headers, smear_png, storage, queue
    ):
        storage.fail = True
        response = _upload(client, auth_headers(UserRole.LAB_TECH), smear_png)
        assert response.status_code == 503

        storage.fail = False
        listing = client.get("/api/cases", headers=auth_headers(UserRole.HEMATOLOGIST))
        assert listing.json()["total"] == 0
        assert queue.enqueued == []

    def test_concurrent_analysis_is_refused(
        self, client, auth_headers, smear_png
    ):
        headers = auth_headers(UserRole.LAB_TECH)
        created = _upload(client, headers, smear_png)
        case_id = created.json()["case"]["case_id"]

        # The GPU runs one pass at a time; a second queued run would only
        # produce a duplicate revision.
        response = client.post(f"/api/cases/{case_id}/analyses", headers=headers)
        assert response.status_code == 409


class TestPseudonymity:
    @pytest.mark.parametrize(
        "value",
        ["Ivan Petrov", "PT 2D7A", "", "a", "1990-05-14 Ivanov", "x" * 65],
    )
    def test_identifying_values_are_refused(self, value):
        with pytest.raises(IdentifierError):
            validate_pseudonym(value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("PT-2D7A", "PT-2D7A"), ("pt-001", "PT-001"), ("A-1", "A-1")],
    )
    def test_tokens_are_accepted_and_normalised(self, value, expected):
        assert validate_pseudonym(value) == expected

    @pytest.mark.parametrize("value", ["pt_001", "A1", "PT2D7A"])
    def test_values_the_bundle_would_reject_are_refused(self, value):
        # These once passed intake and then failed inside the worker, after a
        # GPU run, because the Case Bundle contract requires an uppercase
        # hyphenated token. Intake has to refuse them up front.
        with pytest.raises(IdentifierError):
            validate_pseudonym(value)

    def test_intake_and_the_bundle_contract_agree(self):
        """The invariant that was missing when this class of bug shipped.

        Anything intake accepts must survive the builder's own check, or a
        case uploads cleanly and dies twenty seconds later with nothing to
        show for it.
        """
        from hemoscan.case_bundle.builder import _safe_contract_id

        for value in ("PT-2D7A", "lab-2026-00122", "MIC-01", "A-1"):
            accepted = validate_contract_id(value, "test")
            assert _safe_contract_id(accepted, "test") == accepted

    def test_upload_with_a_patient_name_is_refused(
        self, client, auth_headers, smear_png
    ):
        response = _upload(
            client,
            auth_headers(UserRole.LAB_TECH),
            smear_png,
            patient_pseudonym="Ivan Petrov",
        )
        assert response.status_code == 422

    @pytest.mark.parametrize("sample_id", ["123", "lab2026", "LAB_2026_001"])
    def test_upload_with_a_malformed_sample_id_is_refused(
        self, client, auth_headers, smear_png, sample_id, queue
    ):
        response = _upload(
            client, auth_headers(UserRole.LAB_TECH), smear_png, sample_id=sample_id
        )
        assert response.status_code == 422
        # Nothing queued: no GPU time is spent on a case that cannot publish.
        assert queue.enqueued == []


class TestImageValidation:
    def test_undersized_image_is_refused(self):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (64, 64)).save(buffer, format="PNG")
        with pytest.raises(UploadRejected, match="at least"):
            validate_image(buffer.getvalue())

    def test_empty_payload_is_refused(self):
        with pytest.raises(UploadRejected, match="empty"):
            validate_image(b"")

    def test_hash_is_stable(self, smear_png):
        assert validate_image(smear_png).sha256 == validate_image(smear_png).sha256
