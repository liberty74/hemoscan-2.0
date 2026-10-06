"""Uploading every accepted field as one server scan (/api/scans)."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from hemoscan_edge.spool import Spool
from hemoscan_edge.uploader import CaseUploader


def _frame(seed):
    return np.random.default_rng(seed).integers(0, 255, (48, 64, 3), dtype=np.uint8)


class _Server(BaseHTTPRequestHandler):
    calls: list = []
    existing_fields: list = []      # fields the server already has (simulates a repeat)

    def _reply(self, code, payload):
        out = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        _Server.calls.append(("POST", self.path, body))
        if self.path == "/api/scans":
            if _Server.existing_fields:
                return self._reply(422, {"detail": "Скан уже есть."})
            return self._reply(201, {"scan_id": json.loads(body)["scan_id"]})
        if self.path.endswith("/fields"):
            return self._reply(201, {"case": {"case_id": f"CASE-{len(_Server.calls):06d}"}, "analysis": {}})
        return self._reply(200, {"status": None})

    def do_GET(self):  # noqa: N802
        _Server.calls.append(("GET", self.path, b""))
        return self._reply(200, {"fields": [{"field_index": i} for i in _Server.existing_fields]})

    def log_message(self, *a):
        pass


def _spool(tmp_path):
    spool = Spool(tmp_path)
    sid = spool.start_scan("deck-01", {"calibration": {"um_per_px": 0.25, "steps_per_um_x": 2.0, "steps_per_um_y": 2.0}})
    spool.add_frame(sid, 0, 0, (10, 10, 3000), _frame(1), 40.0, True)
    spool.add_frame(sid, 0, 1, (20, 10, 3001), _frame(2), 10.0, False)     # rejected: never sent
    spool.add_frame(sid, 0, 2, (30, 10, 3002), _frame(3), 50.0, True)
    spool.add_frame(sid, 1, 2, (30, 20, 3003), _frame(4), 45.0, True)
    spool.finish_scan(sid)
    return spool, sid


def _run(spool, sid):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        return CaseUploader(f"http://127.0.0.1:{server.server_port}", token="tok").upload_all_fields(
            spool, sid, "lab-2026-0003", "PT-9", "mic-01")
    finally:
        server.shutdown()


def test_every_accepted_field_goes_once_then_the_scan_closes(tmp_path):
    _Server.calls, _Server.existing_fields = [], []
    spool, sid = _spool(tmp_path)
    assert _run(spool, sid) == sid
    paths = [(m, p) for m, p, _ in _Server.calls]
    assert paths == [("POST", "/api/scans"), ("POST", f"/api/scans/{sid}/fields"), ("POST", f"/api/scans/{sid}/fields"),
                     ("POST", f"/api/scans/{sid}/fields"), ("POST", f"/api/scans/{sid}/close")]
    created = json.loads(_Server.calls[0][2])
    assert created["scan_id"] == sid and created["sample_id"] == "LAB-2026-0003" and created["device_id"] == "deck-01"
    indices, passports = [], []
    for _, _, body in _Server.calls[1:4]:
        indices.append(int(re.search(rb'name="field_index"\r\n\r\n(\d+)', body).group(1)))
        start = body.index(b'name="acquisition"\r\n\r\n') + len(b'name="acquisition"\r\n\r\n')
        passports.append(json.loads(body[start:body.index(b"\r\n", start)]))
    assert indices == [0, 1, 2]
    assert all(p["scan"]["scan_id"] == sid for p in passports)
    assert [p["field"]["stage_xyz_steps"] for p in passports] == [[10, 10, 3000], [30, 10, 3002], [30, 20, 3003]]
    assert spool.scan(sid)["status"] == "uploaded" and spool.scan(sid)["remote_case_id"] == sid


def test_a_repeat_after_interruption_sends_only_the_missing_fields(tmp_path):
    _Server.calls, _Server.existing_fields = [], [0, 1]
    spool, sid = _spool(tmp_path)
    _run(spool, sid)
    field_posts = [p for m, p, _ in _Server.calls if p.endswith("/fields")]
    assert ("GET", f"/api/scans/{sid}") in [(m, p) for m, p, _ in _Server.calls]
    assert len(field_posts) == 1
    body = next(b for m, p, b in _Server.calls if p.endswith("/fields"))
    assert b'name="field_index"\r\n\r\n2' in body
