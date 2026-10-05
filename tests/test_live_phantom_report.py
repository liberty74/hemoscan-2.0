"""Phantom report: pump physics, pass/fail rules, rejected clips (plan §7.3)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("live_phantom_report", ROOT / "scripts" / "live_phantom_report.py")
phantom = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = phantom
spec.loader.exec_module(phantom)

HEADER = "run_id,tube_d_um,pump_ul_min,fps_measured,um_per_px,focus_plane,manual_um_s,measured_um_s,qc_verdict,human_ok\n"


def _csv(tmp_path, rows):
    path = tmp_path / "runs.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_pump_mean_velocity_matches_the_protocol_example():
    # docs/hemoscan_2_0/LIVE_PROTOCOL.md §3.2: 300 µm tube, 1 µL/min ≈ 236 µm/s
    assert abs(phantom.pump_mean_um_s(300, 1.0) - 235.8) < 0.5


def test_good_runs_pass(tmp_path):
    path = _csv(tmp_path, [
        "P01,300,1.0,118,1.5,center,452,437,good,yes",
        "P02,300,2.0,118,1.5,center,900,948,good,yes",
        "P03,300,3.0,118,1.5,center,1350,1300,usable,yes",
    ])
    assert phantom.main([str(path), "--out", str(tmp_path / "r.md")]) == 0
    text = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "пройдено" in text and "не пройдено" not in text


def test_one_bad_clip_fails_the_worst_case_rule(tmp_path):
    path = _csv(tmp_path, [
        "P01,300,1.0,118,1.5,center,452,437,good,yes",
        "P02,300,2.0,118,1.5,center,900,890,good,yes",
        "P03,300,3.0,118,1.5,center,1350,1000,good,yes",   # 26 % off
    ])
    result = phantom.analyse(phantom.csv.DictReader(path.open(encoding="utf-8")))
    assert result["median_error"] < 0.10 and result["worst_error"] > 0.20 and not result["passed"]


def test_rejected_clip_must_get_retake(tmp_path):
    rows = [
        "P01,300,1.0,118,1.5,center,452,437,good,yes",
        "P02,300,2.0,118,1.5,center,900,300,usable,no",     # person rejected it, QC did not
    ]
    result = phantom.analyse(phantom.csv.DictReader(_csv(tmp_path, rows).open(encoding="utf-8")))
    assert result["qc_missed"] == ["P02"] and not result["passed"]
    # its speed error does not count against accuracy: the clip was rejected
    assert result["worst_error"] < 0.05


def test_implausible_manual_speed_is_flagged(tmp_path):
    rows = ["P01,300,1.0,118,1.5,center,2000,1990,good,yes"]   # 8x the pump mean
    result = phantom.analyse(phantom.csv.DictReader(_csv(tmp_path, rows).open(encoding="utf-8")))
    assert result["runs"][0]["plausible"] is False
    assert "вне диапазона насоса" in phantom.report_md(result)


def test_unreadable_input(tmp_path):
    assert phantom.main([str(tmp_path / "missing.csv")]) == 2
    empty = tmp_path / "empty.csv"
    empty.write_text(HEADER, encoding="utf-8")
    assert phantom.main([str(empty)]) == 2
    broken = _csv(tmp_path, ["P01,300,,118,1.5,center,452,437,good,yes"])
    assert phantom.main([str(broken), "--out", str(tmp_path / "x.md")]) == 1
