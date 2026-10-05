"""Smart stop (plan §2.3, §6): count WBC on the deck, stop at the Precision
Engine's target, never on too few fields."""

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from hemoscan_edge.cells import count_wbc
from hemoscan_edge.robot import RobotClient
from hemoscan_edge.scan import ScanConfig, Scanner, StageCalibration
from hemoscan_edge.server import DeckService, serve
from hemoscan_edge.sim import SimCamera, SimRobot, synthetic_smear
from hemoscan_edge.smart_stop import StopRule, detection_cells, required_cells
from hemoscan_edge.spool import Spool

ROOT = Path(__file__).resolve().parents[2]


class TestArithmetic:
    def test_same_numbers_as_the_precision_engine(self):
        sys.path.insert(0, str(ROOT / "src"))
        from hemoscan.precision.intervals import detection_sample_size, required_sample_size

        for p, t in [(0.5, 0.10), (0.5, 0.05), (0.1, 0.05), (0.02, 0.02), (0.7, 0.15)]:
            assert required_cells(p, t) == required_sample_size(p, t)
        assert detection_cells(0.01) == detection_sample_size(0.01) == 299

    def test_rule_targets(self):
        assert StopRule().wbc_target == 93
        assert StopRule(detect_prevalence=0.01).wbc_target == 299
        assert "299" in StopRule(detect_prevalence=0.01).describe()
        assert StopRule.from_params(None) is None and StopRule.from_params(True) == StopRule()
        assert StopRule.from_params({"target_half_width": 0.2, "junk": 1}).target_half_width == 0.2
        with pytest.raises(ValueError):
            StopRule(target_half_width=0.7)

    def test_never_before_min_fields(self):
        rule = StopRule(target_half_width=0.3, min_fields=5)
        assert not rule.reached(accepted_fields=4, wbc=500)
        assert rule.reached(accepted_fields=5, wbc=rule.wbc_target)


class TestCounter:
    def test_synthetic_smear(self):
        # the generator draws int(w*h/90000) = 13 white cells (3-lobed nuclei) and many platelets
        assert abs(count_wbc(synthetic_smear(1280, 960, seed=3), 0.34).wbc - 13) <= 1

    def test_real_bccd_field_has_one_wbc_and_the_platelet_is_not_counted(self):
        image = np.asarray(Image.open(ROOT / "frontend" / "public" / "demo" / "smear.jpg").convert("RGB"))
        assert count_wbc(image, 0.068).wbc == 1     # truth in frontend/public/demo/detections.json

    def test_fields_without_nuclei(self):
        blank = np.full((480, 640, 3), (236, 226, 229), np.uint8)
        assert count_wbc(blank, 0.25).wbc == 0
        img = Image.new("RGB", (640, 480), (236, 226, 229))
        d = ImageDraw.Draw(img)
        for x in range(30, 600, 40):
            d.ellipse((x, 200, x + 24, 224), fill=(208, 118, 128))       # red cells only
            d.ellipse((x, 300, x + 5, 305), fill=(120, 70, 160))         # platelets only
        assert count_wbc(np.asarray(img), 0.25).wbc == 0


def _scanner(tmp_path):
    sim = SimRobot()
    spool = Spool(tmp_path)
    return Scanner(RobotClient(sim), SimCamera(sim), spool, StageCalibration()), spool


class TestScan:
    def test_stops_when_the_target_is_reached(self, tmp_path):
        scanner, spool = _scanner(tmp_path)
        rule = StopRule(target_half_width=0.25, min_fields=3)
        s = scanner.run(ScanConfig(origin=(4000, 4000), area_um=(2000, 1500), max_fields=40), rule=rule)
        assert s.stop_reason == "target_reached" and s.status == "complete"
        assert s.captured < s.planned and s.wbc_counted >= rule.wbc_target == s.wbc_target
        counts = [json.loads(f["meta"])["wbc_count"] for f in spool.frames(s.scan_id)]
        assert sum(c or 0 for c in counts) == s.wbc_counted

    def test_min_fields_wins_over_an_easy_target(self, tmp_path):
        scanner, _ = _scanner(tmp_path)
        s = scanner.run(ScanConfig(origin=(4000, 4000), area_um=(2000, 1500), max_fields=40),
                        rule=StopRule(target_half_width=0.45, min_fields=6), counter=lambda img: 50)
        assert s.captured == 6 and s.stop_reason == "target_reached"

    def test_unreachable_target_uses_the_whole_plan_and_says_so(self, tmp_path):
        scanner, _ = _scanner(tmp_path)
        s = scanner.run(ScanConfig(origin=(4000, 4000), area_um=(500, 400), max_fields=4),
                        rule=StopRule(detect_prevalence=0.01))
        assert s.captured == s.planned and s.stop_reason == "plan_exhausted" and s.wbc_counted < 299

    def test_without_rule_nothing_is_counted(self, tmp_path):
        scanner, _ = _scanner(tmp_path)
        s = scanner.run(ScanConfig(origin=(4000, 4000), area_um=(400, 300), max_fields=3))
        assert s.wbc_target == 0 and s.wbc_counted == 0 and s.stop_reason == "plan_complete"


@pytest.fixture()
def deck(tmp_path):
    sim = SimRobot()
    service = DeckService(RobotClient(sim), SimCamera(sim), Spool(tmp_path), StageCalibration())
    httpd = serve(service, "127.0.0.1", 0, "test-deck-key-123", ["http://localhost:5173"])
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield service, f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def _post(base, path, body):
    import urllib.error
    import urllib.request

    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST")
    req.add_header("X-Deck-Key", "test-deck-key-123")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def test_deck_api_smart_stop(deck):
    service, base = deck
    code, body = _post(base, "/api/deck/scan", {"fields": 40, "area_um": [2000, 1500], "origin": [4000, 4000],
                                                "smart_stop": {"target_half_width": 0.3, "min_fields": 3}})
    assert code in (200, 202), body
    service.wait(60)
    status = service.status()
    assert status["scan"]["wbc_target"] == StopRule(target_half_width=0.3).wbc_target
    assert status["scan"]["stop_reason"] == "target_reached"
    code, body = _post(base, "/api/deck/scan", {"fields": 5, "smart_stop": {"target_half_width": 0.7}})
    assert code == 400 and body["error"] == "bad_parameters"
