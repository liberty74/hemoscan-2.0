"""Multi-field scans (plan §2, §6): each field is an ordinary case; the scan's
status follows the safety union over fields and is never stored."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import AnalysisState, CaseLifecycle, ConsensusStatus, UserRole  # noqa: E402
from hemoscan_backend.db.models import Analysis, Case, CaseBundleRevision  # noqa: E402
from hemoscan_backend.services.scans import FieldState, pooled_formula, verdict  # noqa: E402


def F(i, status=None, lifecycle="ready_for_review", formula=None, wbc=0):
    return FieldState(i, f"CASE-{i}", lifecycle, status,
                      wbc_formula=formula, cell_counts={"WBC": wbc} if formula else None)


class TestRules:
    def test_any_red_field_makes_the_scan_red_even_while_others_analyse(self):
        v = verdict([F(0, "Green"), F(1, "Red"), F(2, None, "analyzing")], closed=False)
        assert v.status == "Red" and v.final is False and "1 (CASE-1)" in v.reasons[0]

    def test_pending_fields_leave_only_a_provisional_status(self):
        v = verdict([F(0, "Green"), F(1, "Yellow"), F(2, None, "analyzing")], closed=True)
        assert v.status is None and v.provisional == "Yellow" and not v.final

    def test_a_failed_field_never_lets_the_scan_be_green(self):
        v = verdict([F(0, "Green"), F(1, None, "failed")], closed=True)
        assert v.status == "Yellow" and v.final

    def test_no_result_field_counts_as_failed(self):
        assert verdict([F(0, "Green"), F(1, "NoResult")], closed=True).status == "Yellow"

    def test_all_fields_without_result(self):
        assert verdict([F(0, None, "failed"), F(1, "NoResult")], closed=True).status == "NoResult"

    def test_green_only_when_every_field_is_green(self):
        assert verdict([F(0, "Green"), F(1, "Green")], closed=True).status == "Green"
        assert verdict([F(0, "Green"), F(1, "Yellow")], closed=True).status == "Yellow"

    def test_open_scan_is_never_final(self):
        v = verdict([F(0, "Green")], closed=False)
        assert v.status == "Green" and v.final is False and "предварительный" in v.reasons[-1]

    def test_empty_scan(self):
        assert verdict([], closed=False).status is None

    def test_formula_is_pooled_across_fields_with_intervals(self):
        classes = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]

        def formula(n, l):
            return {"classes": classes, "class_counts": {"Neutrophil": n, "Lymphocyte": l}, "denominator": n + l,
                    "excluded_all_like_count": 1}

        pooled = pooled_formula([F(0, "Green", formula=formula(30, 10), wbc=42), F(1, "Green", formula=formula(25, 15), wbc=41),
                                 F(2, None, "analyzing")])
        assert pooled["denominator"] == 80 and pooled["fields_pooled"] == 2 and pooled["excluded_all_like_count"] == 2
        neut = next(r for r in pooled["classes"] if r["class"] == "Neutrophil")
        assert neut["count"] == 55 and neut["interval"][0] < 55 / 80 < neut["interval"][1]
        assert pooled["wbc_per_field"] == 42


def _create(client, headers, **extra):
    body = {"sample_id": "LAB-2026-00077", "patient_pseudonym": "PT-SCAN", "microscope_id": "MIC-02", **extra}
    return client.post("/api/scans", headers=headers, json=body)


def _field(client, headers, scan_id, index, png, acquisition=None):
    data = {"field_index": str(index)}
    if acquisition is not None:
        data["acquisition"] = json.dumps(acquisition)
    return client.post(f"/api/scans/{scan_id}/fields", headers=headers, data=data,
                       files={"image": ("f.png", io.BytesIO(png), "image/png")})


def _finish(session_factory, case_id, status, *, neut=20, lymph=10):
    """What the worker would do: seal a bundle and mirror its colour onto the case."""

    with session_factory() as db:
        case = db.query(Case).filter(Case.case_id == case_id).one()
        analysis = db.query(Analysis).filter(Analysis.case_pk == case.id).one()
        analysis.state = AnalysisState.COMPLETED
        case.consensus_status = ConsensusStatus(status)
        case.lifecycle_status = CaseLifecycle.READY_FOR_REVIEW
        db.add(CaseBundleRevision(
            organization_id=case.organization_id, case_pk=case.id, analysis_pk=analysis.id, revision=1,
            consensus_status=ConsensusStatus(status), bundle_content_sha256="e" * 64, previous_bundle_sha256=None,
            bundle_local_path="/tmp/b.json", bundle_object_key=f"k/{case_id}",
            bundle_json={"consensus_summary": {"status": status, "wbc_formula": {
                "classes": ["Lymphocyte", "Neutrophil"], "class_counts": {"Neutrophil": neut, "Lymphocyte": lymph},
                "denominator": neut + lymph, "excluded_all_like_count": 0}},
                "quality_summary": {"cell_counts": {"WBC": neut + lymph + 2}}},
        ))
        db.commit()


@pytest.fixture
def tech(auth_headers):
    return auth_headers(UserRole.LAB_TECH)


class TestApi:
    def test_full_scan(self, client, tech, smear_png, queue, storage, session_factory):
        created = _create(client, tech, scan_id="SCAN-20261006-101500-AB12CD", device_id="deck-01")
        assert created.status_code == 201, created.text
        scan_id = created.json()["scan_id"]
        assert scan_id == "SCAN-20261006-101500-AB12CD" and created.json()["status"] is None

        case_ids = []
        for i in range(3):
            r = _field(client, tech, scan_id, i, smear_png)
            assert r.status_code == 201, r.text
            case_ids.append(r.json()["case"]["case_id"])
        assert len(set(case_ids)) == 3 and len(queue.enqueued) == 3      # three ordinary analyses

        _finish(session_factory, case_ids[0], "Green")
        _finish(session_factory, case_ids[1], "Red")
        body = client.get(f"/api/scans/{scan_id}", headers=tech).json()
        assert body["status"] == "Red" and body["status_final"] is False   # Red stands while field 2 analyses

        _finish(session_factory, case_ids[2], "Green")
        closed = client.post(f"/api/scans/{scan_id}/close", headers=tech).json()
        assert closed["status"] == "Red" and closed["status_final"] is True
        assert closed["pooled_wbc_formula"]["denominator"] == 90
        assert [f["field_index"] for f in closed["fields"]] == [0, 1, 2]

        detail = client.get(f"/api/cases/{case_ids[1]}", headers=tech).json()
        assert detail["scan_id"] == scan_id and detail["field_index"] == 1
        assert _field(client, tech, scan_id, 3, smear_png).status_code == 422   # closed

    def test_duplicate_field_and_foreign_passport_are_refused(self, client, tech, smear_png, queue, storage):
        scan_id = _create(client, tech).json()["scan_id"]
        assert _field(client, tech, scan_id, 0, smear_png).status_code == 201
        assert _field(client, tech, scan_id, 0, smear_png).status_code == 422
        import hashlib

        passport = {"schema_version": "hemoscan.acquisition/1", "device_id": "DECK-01",
                    "frame_sha256": hashlib.sha256(smear_png).hexdigest(), "sharpness": 10.0,
                    "field": {"row": 0, "col": 1, "stage_xyz_steps": [1, 2, 3]},
                    "calibration": {"um_per_px": 0.25, "steps_per_um_x": 2, "steps_per_um_y": 2},
                    "scan": {"scan_id": "SCAN-OTHER-1", "status": "complete", "fields_captured": 2, "fields_accepted": 2}}
        r = _field(client, tech, scan_id, 1, smear_png, passport)
        assert r.status_code == 422 and "SCAN-OTHER-1" in r.text

    def test_bad_identifiers(self, client, tech):
        assert _create(client, tech, scan_id="not a scan").status_code == 422
        assert _create(client, tech, patient_pseudonym="Иванов Иван").status_code == 422

    def test_scans_are_scoped_like_cases(self, client, auth_headers, make_user, sign_in, tech, smear_png, queue, storage):
        scan_id = _create(client, tech).json()["scan_id"]
        other = make_user(UserRole.LAB_TECH, email="other-tech@lab.test")
        other_headers = {"Authorization": f"Bearer {sign_in(other.email)['tokens']['access_token']}"}
        assert client.get(f"/api/scans/{scan_id}", headers=other_headers).status_code == 404
        doctor = auth_headers(UserRole.HEMATOLOGIST)
        assert client.get(f"/api/scans/{scan_id}", headers=doctor).status_code == 200
        assert any(s["scan_id"] == scan_id for s in client.get("/api/scans", headers=doctor).json()["items"])
