"""The bench around the CyberDeck: device key, sensor node, face, commands, analysis."""

import threading
import time

import pytest

from hemoscan_edge.bench import ONLINE_S, Bench
from hemoscan_edge.robot import RobotClient
from hemoscan_edge.scan import StageCalibration
from hemoscan_edge.server import DeckService, serve
from hemoscan_edge.sim import SimCamera, SimRobot
from hemoscan_edge.spool import Spool

from test_server import APP, KEY, call

DEVICE_KEY = "test-device-key-456"


class FakeAnalyzer:
    def __init__(self, fail: str = "", delay: float = 0.05) -> None:
        self.fail, self.delay, self.calls = fail, delay, []

    def camera_info(self) -> dict:
        return {"present": False, "kind": None, "where": ""}

    def run(self, source: str):
        self.calls.append(source)
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError(self.fail)
        return {"source": "sample", "file": "zen_100.jpg", "rbc": 253, "wbc": 3, "plt": 12,
                "seconds": 4.5, "tiles": 24, "rbc_px": 100}, b"\xff\xd8jpeg"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def bench_deck(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration(), simulated=True)
    bench = Bench(FakeAnalyzer())
    httpd = serve(service, "127.0.0.1", 0, KEY, [APP], bench, DEVICE_KEY)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield bench, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def device(base, body, key=DEVICE_KEY):
    import json
    import urllib.error
    import urllib.request

    req = urllib.request.Request(base + "/api/bench/device", data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("X-Device-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


SENSORS = {"device_id": "sensor-8266", "kind": "sensors", "fw": "1.0", "rssi": -55, "uptime_s": 12,
           "sensors": {"has_mpu": True, "has_pulse": True, "g": 1.02, "finger": False, "bpm": 0}}
FACE = {"device_id": "face-cyd", "kind": "face", "fw": "1.0", "rssi": -60, "uptime_s": 30}


def test_devices_need_their_own_key_and_it_cannot_drive_the_deck(bench_deck):
    _, base = bench_deck
    assert device(base, SENSORS, key="")[0] == 401
    assert device(base, SENSORS, key=KEY)[0] == 401          # the deck key is not a device key
    assert call(base, "/api/deck/status", key=DEVICE_KEY)[0] == 401
    assert call(base, "/api/bench", key=DEVICE_KEY)[0] == 401
    assert device(base, {"device_id": "x", "kind": "robot"})[0] == 400


def test_keys_must_be_long_and_different(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration())
    with pytest.raises(ValueError):
        serve(service, "127.0.0.1", 0, KEY, [APP], Bench(), "short")
    with pytest.raises(ValueError):
        serve(service, "127.0.0.1", 0, KEY, [APP], Bench(), KEY)


def test_sensor_node_shows_up_on_the_page_and_on_the_face(bench_deck):
    _, base = bench_deck
    code, reply = device(base, SENSORS)
    assert code == 200 and reply["commands"] == {}
    code, snap, _ = call(base, "/api/bench")
    assert code == 200
    assert snap["devices"][0]["device_id"] == "sensor-8266" and snap["devices"][0]["online"]
    assert snap["sensors"]["has_mpu"] and snap["sensors"]["online"]
    code, reply = device(base, FACE)
    assert reply["face"]["mood"] == "idle" and reply["face"]["line2"] == "SENSORS ONLINE"

    device(base, {**SENSORS, "sensors": {**SENSORS["sensors"], "shake": True}})
    face = device(base, FACE)[1]["face"]
    assert face["mood"] == "surprised" and face["reason"] == "shake" and face["sensors_online"]


def test_pulse_on_the_face_only_with_a_finger(bench_deck):
    bench, base = bench_deck
    device(base, {**SENSORS, "sensors": {**SENSORS["sensors"], "finger": True, "bpm": 72}})
    face = device(base, FACE)[1]["face"]
    assert face["mood"] == "pulse" and face["line2"] == "PULSE 72" and face["bpm"] == 72


def test_commands_reach_the_device_once(bench_deck):
    _, base = bench_deck
    assert call(base, "/api/bench/command", "POST", {"target": "sensors", "action": "beep"})[0] == 202
    assert call(base, "/api/bench/command", "POST", {"target": "sensors", "action": "fly"})[0] == 400
    assert device(base, SENSORS)[1]["commands"] == {"beep": 1}
    assert device(base, SENSORS)[1]["commands"] == {}

    assert call(base, "/api/bench/command", "POST", {"target": "face", "action": "surprise"})[0] == 202
    assert device(base, FACE)[1]["face"]["mood"] == "surprised"


def test_poking_the_face_beeps_the_sensor_node(bench_deck):
    _, base = bench_deck
    device(base, {**FACE, "events": ["poke"]})
    assert device(base, SENSORS)[1]["commands"] == {"beep": 1}


def test_analysis_from_the_page_and_from_the_face(bench_deck):
    bench, base = bench_deck
    assert call(base, "/api/bench/analysis.jpg")[0] == 404
    assert call(base, "/api/bench/analyze", "POST", {"source": "sample"})[0] == 202
    assert device(base, FACE)[1]["face"]["mood"] == "thinking"
    assert call(base, "/api/bench/analyze", "POST", {"source": "sample"})[0] == 409
    bench.wait_idle()
    snap = call(base, "/api/bench")[1]
    assert snap["analysis"]["state"] == "done" and snap["analysis"]["rbc"] == 253 and snap["analysis"]["has_image"]
    face = device(base, FACE)[1]["face"]
    assert face["mood"] == "happy" and face["line1"] == "RBC 253  WBC 3  PLT 12"
    assert (face["rbc"], face["wbc"], face["plt"], face["source"]) == (253, 3, 12, "sample")
    code, img, headers = call(base, "/api/bench/analysis.jpg")
    assert code == 200 and img.startswith(b"\xff\xd8") and headers["Content-Type"] == "image/jpeg"

    device(base, {**FACE, "events": ["analyze"]})
    bench.wait_idle()
    assert bench.analyzer.calls == ["sample", "auto"]
    assert call(base, "/api/bench/analyze", "POST", {"source": "x"})[0] == 400


def test_a_failed_analysis_is_reported_not_raised():
    bench = Bench(FakeAnalyzer(fail="camera_not_found"))
    bench.start_analysis("camera")
    bench.wait_idle()
    assert bench.analysis["state"] == "error" and bench.analysis["error"] == "camera_not_found"
    assert bench.face_state()["mood"] == "sad"


def test_no_analyzer_means_503(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration())
    httpd = serve(service, "127.0.0.1", 0, KEY, [APP], Bench(), DEVICE_KEY)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_port}"
        assert call(base, "/api/bench/analyze", "POST", {"source": "sample"})[0] == 503
        assert call(base, "/api/bench")[1]["analyzer"] is False
    finally:
        httpd.shutdown()


def test_devices_go_offline_when_silent():
    clock = Clock()
    bench = Bench(clock=clock)
    bench.device_post(SENSORS, "10.0.0.2")
    assert bench.snapshot()["devices"][0]["online"]
    clock.t += ONLINE_S + 0.1
    snap = bench.snapshot()
    assert not snap["devices"][0]["online"] and not snap["sensors"]["online"]
    assert bench.face_state()["line2"] == "SENSORS OFFLINE"


def test_status_says_when_the_robot_is_simulated(bench_deck):
    _, base = bench_deck
    assert call(base, "/api/deck/status")[1]["simulated"] is True


def test_the_face_can_beep_the_sensor_node_without_being_surprised(bench_deck):
    _, base = bench_deck
    assert device(base, {**FACE, "events": ["beep"]})[1]["face"]["mood"] == "idle"
    assert device(base, SENSORS)[1]["commands"] == {"beep": 1}


def test_listening_on_all_interfaces_serves_ipv4_with_plain_addresses(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration())
    bench = Bench(FakeAnalyzer())
    httpd = serve(service, "0.0.0.0", 0, KEY, [APP], bench, DEVICE_KEY)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert device(base, SENSORS)[0] == 200
        assert call(base, "/api/bench")[1]["devices"][0]["ip"] == "127.0.0.1"
    finally:
        httpd.shutdown()


def test_the_beacon_goes_out_from_every_address():
    from hemoscan_edge.bench import ipv4_addresses

    out = "\n".join([
        "1: lo    inet 127.0.0.1/8 scope host lo",
        "3: wlan0    inet 172.20.10.12/28 brd 172.20.10.15 scope global wlan0",
        "3: wlan0    inet 172.20.10.28/28 brd 172.20.10.31 scope global wlan0",
        "3: wlan0    inet 172.20.10.20/28 brd 172.20.10.31 scope global dynamic wlan0",
    ])
    assert ipv4_addresses(out) == ["172.20.10.12", "172.20.10.28", "172.20.10.20"]
