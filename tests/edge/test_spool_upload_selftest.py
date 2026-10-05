"""Spool integrity, upload to the server's /api/cases, and the camera-measured self-test."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from hemoscan_edge.robot import RobotClient
from hemoscan_edge.selftest import phase_shift, repeatability
from hemoscan_edge.sim import SimCamera, SimRobot, synthetic_smear
from hemoscan_edge.spool import Spool
from hemoscan_edge.uploader import CaseUploader, UploadError


def _frame(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (48, 64, 3), dtype=np.uint8)


def test_spool_round_trip_and_tamper_detection(tmp_path):
    spool = Spool(tmp_path)
    sid = spool.start_scan("DECK-01", {"k": 1})
    spool.add_frame(sid, 0, 0, (1, 2, 3), _frame(1), 10.0, True)
    spool.add_frame(sid, 0, 1, (4, 5, 6), _frame(2), 20.0, False)
    rows = spool.frames(sid)
    assert [r["accepted"] for r in rows] == [1, 0]
    assert spool.read_frame(rows[0])[:8] == b"\x89PNG\r\n\x1a\n"
    (tmp_path / rows[0]["path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError):
        spool.read_frame(rows[0])


class _Capture(BaseHTTPRequestHandler):
    seen: dict = {}

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Capture.seen = {"path": self.path, "auth": self.headers.get("Authorization"),
                         "ctype": self.headers.get("Content-Type"), "body": body}
        out = json.dumps({"case": {"case_id": "CASE-2026-000123"}, "analysis": {}}).encode()
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_upload_sends_the_sharpest_accepted_field(tmp_path):
    spool = Spool(tmp_path)
    sid = spool.start_scan("DECK-01")
    spool.add_frame(sid, 0, 0, (1, 1, 1), _frame(1), 10.0, True)
    spool.add_frame(sid, 0, 1, (2, 2, 2), _frame(2), 99.0, False)   # sharper but rejected
    spool.add_frame(sid, 0, 2, (3, 3, 3), _frame(3), 30.0, True)    # this one goes
    spool.finish_scan(sid)
    best_png = spool.read_frame(spool.frames(sid)[2])

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Capture)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        up = CaseUploader(f"http://127.0.0.1:{server.server_port}", token="tok")
        case_id = up.upload_scan(spool, sid, "lab-2026-0001", "PT-7", "mic-01", stain="Romanowsky")
    finally:
        server.shutdown()
    seen = _Capture.seen
    assert case_id == "CASE-2026-000123"
    assert seen["path"] == "/api/cases" and seen["auth"] == "Bearer tok"
    assert seen["ctype"].startswith("multipart/form-data; boundary=")
    assert b'name="sample_id"\r\n\r\nLAB-2026-0001' in seen["body"]
    assert b'name="microscope_id"\r\n\r\nMIC-01' in seen["body"]
    assert best_png in seen["body"]
    assert spool.scan(sid)["status"] == "uploaded" and spool.scan(sid)["remote_case_id"] == case_id


def test_upload_rejects_bad_identifiers_before_the_network(tmp_path):
    spool = Spool(tmp_path)
    sid = spool.start_scan("DECK-01")
    spool.add_frame(sid, 0, 0, (1, 1, 1), _frame(1), 10.0, True)
    up = CaseUploader("http://127.0.0.1:9", token="tok")
    with pytest.raises(UploadError):
        up.upload_scan(spool, sid, "sample 1", "PT-7", "MIC-01")
    with pytest.raises(UploadError):
        up.upload_scan(spool, sid, "LAB-2026-0001", "Иванов Иван", "MIC-01")


def test_phase_shift_recovers_a_known_translation():
    img = synthetic_smear(400, 300, seed=3)
    moved = np.roll(np.roll(img, 7, axis=1), -4, axis=0)
    dx, dy = phase_shift(img, moved)
    assert (round(dx), round(dy)) == (7, -4)


def test_selftest_on_a_repeatable_stage_reports_no_drift():
    sim = SimRobot()
    rep = repeatability(RobotClient(sim), SimCamera(sim), (5000, 5000, 3000), cycles=5)
    assert rep.completed == 5 and not rep.failures
    assert rep.max_shift_px <= 1.0
    assert "ПРОЙДЕНО" in rep.text()


def test_upload_carries_the_acquisition_passport(tmp_path):
    import hashlib

    spool = Spool(tmp_path)
    sid = spool.start_scan("deck-01", {"calibration": {"um_per_px": 0.25, "steps_per_um_x": 2.0,
                                                       "steps_per_um_y": 2.0, "frame_px": [64, 48]}})
    spool.add_frame(sid, 1, 2, (10, 20, 30), _frame(4), 55.0, True, meta={"focus_score": 61.5})
    spool.finish_scan(sid)
    sent = spool.read_frame(spool.frames(sid)[0])

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Capture)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        CaseUploader(f"http://127.0.0.1:{server.server_port}", token="tok").upload_scan(
            spool, sid, "LAB-2026-0002", "PT-8", "MIC-01")
    finally:
        server.shutdown()
    body = _Capture.seen["body"]
    start = body.index(b'name="acquisition"\r\n\r\n') + len(b'name="acquisition"\r\n\r\n')
    passport = json.loads(body[start:body.index(b"\r\n", start)])
    assert passport["frame_sha256"] == hashlib.sha256(sent).hexdigest()
    assert passport["device_id"] == "DECK-01"
    assert passport["field"] == {"row": 1, "col": 2, "stage_xyz_steps": [10, 20, 30]}
    assert passport["focus_score"] == 61.5 and passport["scan"]["wbc_target"] is None
