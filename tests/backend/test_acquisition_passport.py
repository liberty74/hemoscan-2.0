"""Acquisition passport (plan §2.2): the CyberDeck says how a field was taken,
the server checks it describes this very image and stores it with the case."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "src", ROOT / "edge"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hemoscan_backend.db.enums import AuditAction, UserRole  # noqa: E402
from hemoscan_backend.db.models import AuditLogEntry  # noqa: E402
from hemoscan_backend.services import acquisition  # noqa: E402


def _passport(image_bytes: bytes) -> dict:
    return {
        "schema_version": "hemoscan.acquisition/1",
        "device_id": "DECK-01",
        "captured_at": "2026-10-05T21:40:00+00:00",
        "frame_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "sharpness": 184.2,
        "focus_score": 191.0,
        "field": {"row": 2, "col": 3, "stage_xyz_steps": [4864, 4432, 3012]},
        "calibration": {"um_per_px": 0.25, "steps_per_um_x": 2.0, "steps_per_um_y": 2.0},
        "scan": {"scan_id": "SCAN-20261005-214435-6F87E4", "status": "complete",
                 "fields_captured": 28, "fields_accepted": 27, "wbc_counted": 93, "wbc_target": 93},
    }


def _upload(client, headers, image_bytes, passport):
    return client.post(
        "/api/cases",
        headers=headers,
        data={"sample_id": "LAB-2026-00042", "patient_pseudonym": "PT-2D7A", "microscope_id": "MIC-01",
              **({"acquisition": json.dumps(passport)} if passport is not None else {})},
        files={"image": ("field.png", io.BytesIO(image_bytes), "image/png")},
    )


class TestUpload:
    def test_passport_is_stored_and_returned(self, client, auth_headers, smear_png, queue, storage, session_factory):
        headers = auth_headers(UserRole.HEMATOLOGIST)
        response = _upload(client, headers, smear_png, _passport(smear_png))
        assert response.status_code == 201, response.text
        case_id = response.json()["case"]["case_id"]
        detail = client.get(f"/api/cases/{case_id}", headers=headers).json()
        assert detail["acquisition"]["device_id"] == "DECK-01"
        assert detail["acquisition"]["field"]["stage_xyz_steps"] == [4864, 4432, 3012]
        assert detail["acquisition"]["scan"]["wbc_counted"] == 93
        with session_factory() as db:
            created = db.query(AuditLogEntry).filter(AuditLogEntry.action == AuditAction.CASE_CREATED).one()
        assert created.payload["acquisition_device"] == "DECK-01"
        assert created.payload["scan_id"] == "SCAN-20261005-214435-6F87E4"

    def test_upload_without_passport_still_works(self, client, auth_headers, smear_png, queue, storage):
        headers = auth_headers(UserRole.LAB_TECH)
        response = _upload(client, headers, smear_png, None)
        assert response.status_code == 201
        detail = client.get(f"/api/cases/{response.json()['case']['case_id']}", headers=headers).json()
        assert detail["acquisition"] is None

    def test_passport_for_another_frame_is_refused(self, client, auth_headers, smear_png, queue, storage):
        passport = _passport(b"some other frame")
        response = _upload(client, auth_headers(UserRole.LAB_TECH), smear_png, passport)
        assert response.status_code == 422 and "другой кадр" in response.text

    def test_nowhere_to_put_a_name(self, client, auth_headers, smear_png, queue, storage):
        headers = auth_headers(UserRole.LAB_TECH)
        smuggled = _passport(smear_png)
        smuggled["patient_name"] = "Иванов Иван"
        assert _upload(client, headers, smear_png, smuggled).status_code == 422
        smuggled = _passport(smear_png)
        smuggled["device_id"] = "Иванов Иван"
        assert _upload(client, headers, smear_png, smuggled).status_code == 422


class TestParser:
    SHA = "a" * 64

    def _p(self):
        p = _passport(b"")
        p["frame_sha256"] = self.SHA
        return p

    def test_bad_inputs(self):
        import pytest

        for broken in (
            "not json",
            json.dumps({**self._p(), "schema_version": "hemoscan.acquisition/2"}),
            json.dumps({**self._p(), "sharpness": -1}),
            json.dumps({**self._p(), "field": {"row": 1, "col": 1, "stage_xyz_steps": [1, 2]}}),
            json.dumps({**self._p(), "scan": {**self._p()["scan"], "scan_id": "scan 1"}}),
            "x" * (acquisition.MAX_BYTES + 1),
        ):
            with pytest.raises(acquisition.AcquisitionError):
                acquisition.parse(broken, image_sha256=self.SHA)
        assert acquisition.parse("", image_sha256=self.SHA) is None
        assert acquisition.parse(json.dumps(self._p()), image_sha256=self.SHA)["device_id"] == "DECK-01"


def test_the_decks_passport_passes_the_servers_check(tmp_path):
    """Contract between edge/hemoscan_edge/uploader.py and services/acquisition.py."""

    from hemoscan_edge.robot import RobotClient
    from hemoscan_edge.scan import ScanConfig, Scanner, StageCalibration
    from hemoscan_edge.sim import SimCamera, SimRobot
    from hemoscan_edge.smart_stop import StopRule
    from hemoscan_edge.spool import Spool
    from hemoscan_edge.uploader import build_passport

    sim = SimRobot()
    spool = Spool(tmp_path)
    summary = Scanner(RobotClient(sim), SimCamera(sim), spool, StageCalibration()).run(
        ScanConfig(origin=(4000, 4000), area_um=(600, 400), max_fields=6), rule=StopRule(target_half_width=0.3, min_fields=2)
    )
    frame = max((f for f in spool.frames(summary.scan_id) if f["accepted"]), key=lambda f: f["sharpness"])
    passport = build_passport(spool, summary.scan_id, frame)
    image_sha = hashlib.sha256(spool.read_frame(frame)).hexdigest()
    parsed = acquisition.parse(json.dumps(passport), image_sha256=image_sha)
    assert parsed["scan"]["wbc_target"] == summary.wbc_target and parsed["scan"]["wbc_counted"] == summary.wbc_counted
    assert copy.deepcopy(parsed)["calibration"]["um_per_px"] == 0.25
    assert np.isfinite(parsed["sharpness"])
