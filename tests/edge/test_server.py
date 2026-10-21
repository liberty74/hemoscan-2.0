"""CyberDeck HTTP API: key, CORS, scan lifecycle, frames, upload."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from hemoscan_edge.robot import RobotClient
from hemoscan_edge.scan import StageCalibration
from hemoscan_edge.server import DeckService, serve
from hemoscan_edge.sim import SimCamera, SimRobot
from hemoscan_edge.spool import Spool

KEY = "test-deck-key-123"
APP = "http://localhost:5173"


@pytest.fixture()
def deck(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration())
    httpd = serve(service, "127.0.0.1", 0, KEY, [APP])
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield service, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def call(base, path, method="GET", body=None, key=KEY, origin=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if key:
        req.add_header("X-Deck-Key", key)
    if data:
        req.add_header("Content-Type", "application/json")
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            return r.status, (json.loads(raw) if "json" in ctype else raw), dict(r.headers)
    except urllib.error.HTTPError as e:
        raw = e.read()
        return e.code, (json.loads(raw) if raw else None), dict(e.headers)


def test_key_is_required(deck):
    _, base = deck
    code, body, _ = call(base, "/api/deck/status", key=None)
    assert code == 401 and body["error"] == "deck_key_required"
    code, _, _ = call(base, "/api/deck/status", key="wrong-key-0000")
    assert code == 401


def test_short_keys_are_refused(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration())
    with pytest.raises(ValueError):
        serve(service, "127.0.0.1", 0, "short", [APP])


def test_cors_only_for_the_app_origin(deck):
    _, base = deck
    req = urllib.request.Request(base + "/api/deck/status", method="OPTIONS")
    req.add_header("Origin", APP)
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 204
        assert r.headers["Access-Control-Allow-Origin"] == APP
        assert "X-Deck-Key" in r.headers["Access-Control-Allow-Headers"]
        assert r.headers["Access-Control-Allow-Private-Network"] == "true"
    _, _, headers = call(base, "/api/deck/status", origin="http://evil.example")
    assert "Access-Control-Allow-Origin" not in headers


def test_scan_lifecycle_frames_and_traversal(deck):
    service, base = deck
    code, status, _ = call(base, "/api/deck/status")
    assert code == 200 and status["busy"] is False and status["robot"]["fault"] == "not_homed"

    code, body, _ = call(base, "/api/deck/scan", "POST", {"fields": 4, "origin": [4000, 4000], "area_um": [448, 336]})
    assert code == 202
    code, body, _ = call(base, "/api/deck/scan", "POST", {"fields": 4})
    assert code in (202, 409)          # 409 when the first scan is still running
    service.wait(30)
    code, status, _ = call(base, "/api/deck/status")
    assert status["busy"] is False and status["scan"]["status"] == "complete"
    scan_id = status["scan"]["scan_id"]

    code, scans, _ = call(base, "/api/deck/scans")
    assert scans[0]["scan_id"] == scan_id and scans[0]["frames"] == 4

    code, detail, _ = call(base, f"/api/deck/scans/{scan_id}")
    assert len(detail["frames"]) == 4 and all(f["accepted"] for f in detail["frames"])
    first = detail["frames"][0]["file"]
    code, png, headers = call(base, f"/api/deck/frames/{scan_id}/{first}")
    assert code == 200 and headers["Content-Type"] == "image/png" and png[:4] == b"\x89PNG"

    for bad in [f"/api/deck/frames/{scan_id}/..%2Fspool.sqlite3", "/api/deck/frames/../spool.sqlite3/x",
                f"/api/deck/frames/{scan_id}/field_r999_c999.png"]:
        code, _, _ = call(base, bad)
        assert code == 404


def test_stop_ends_the_scan_after_the_current_field(deck):
    service, base = deck
    service.robot.link.speed = 20000            # slow enough to stop mid-scan
    call(base, "/api/deck/scan", "POST", {"fields": 40, "origin": [4000, 4000], "area_um": [1500, 1200]})
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        _, st, _ = call(base, "/api/deck/status")
        if st["scan"] and st["scan"]["captured"] >= 1:
            break
        time.sleep(0.05)
    call(base, "/api/deck/stop", "POST", {})
    service.wait(30)
    _, st, _ = call(base, "/api/deck/status")
    assert st["scan"]["status"] == "stopped"
    assert 1 <= st["scan"]["captured"] < 40


class _Api(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        out = json.dumps({"case": {"case_id": "CASE-2026-000777"}}).encode()
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_upload_through_the_deck(deck):
    service, base = deck
    call(base, "/api/deck/scan", "POST", {"fields": 2, "origin": [4000, 4000]})
    service.wait(30)
    scan_id = service.current.scan_id
    api = ThreadingHTTPServer(("127.0.0.1", 0), _Api)
    threading.Thread(target=api.serve_forever, daemon=True).start()
    try:
        code, body, _ = call(base, f"/api/deck/scans/{scan_id}/upload", "POST", {
            "api_base": f"http://127.0.0.1:{api.server_port}", "token": "t",
            "sample_id": "LAB-2026-0002", "patient_pseudonym": "PT-9", "microscope_id": "MIC-01"})
    finally:
        api.shutdown()
    assert code == 201 and body["case_id"] == "CASE-2026-000777"
    code, body, _ = call(base, f"/api/deck/scans/{scan_id}/upload", "POST", {
        "api_base": "http://127.0.0.1:9", "token": "t", "sample_id": "bad id", "microscope_id": "MIC-01"})
    assert code == 422


def test_a_loopback_server_address_means_the_browsers_computer():
    from hemoscan_edge.server import reachable_api_base

    assert reachable_api_base("http://localhost:5173", "172.20.10.5") == "http://172.20.10.5:5173"
    assert reachable_api_base("http://127.0.0.1:8000/", "172.20.10.5") == "http://172.20.10.5:8000/"
    assert reachable_api_base("https://hemoscan.example.org", "172.20.10.5") == "https://hemoscan.example.org"
    assert reachable_api_base("http://192.168.1.20:8000", "172.20.10.5") == "http://192.168.1.20:8000"
