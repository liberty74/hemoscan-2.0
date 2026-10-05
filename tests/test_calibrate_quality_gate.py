"""Camera calibration of the Quality Gate: a softer camera whose good frames
the BCCD policy would send back for a retake gets a profile that accepts
them and still rejects really bad frames."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("calibrate_quality_gate", ROOT / "scripts" / "calibrate_quality_gate.py")
cal = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cal
spec.loader.exec_module(cal)


def _soft_camera_frames(folder: Path, n: int = 12, softness: float = 1.1) -> None:
    folder.mkdir(parents=True)
    smear = Image.open(ROOT / "frontend" / "public" / "demo" / "smear.jpg").convert("RGB")
    w, h = smear.size
    rng = np.random.default_rng(4)
    for i in range(n):
        x, y = int(rng.integers(0, w - 320)), int(rng.integers(0, h - 320))
        crop = smear.crop((x, y, x + 320, y + 320)).filter(ImageFilter.GaussianBlur(softness))  # inherently soft optics
        crop.save(folder / f"g{i:02d}.png")


def test_too_soft_optics_are_reported_not_hidden(tmp_path):
    # Crete's blur metric saturates: on optics this soft, extra defocus barely
    # moves it, so the tool must say the blur threshold cannot be trusted.
    root = tmp_path / "frames"
    _soft_camera_frames(root / "good", softness=1.25)
    cal.synthesize(root)
    samples = cal.measure(cal.collect(root), cal.load_policy())
    _, fits = cal.build_profile(cal.load_policy(), samples, "VERY-SOFT")
    assert "warning" in fits["blur"]
    assert "warning" not in fits["noise"]


def test_profile_fixes_a_soft_camera_and_still_catches_bad_frames(tmp_path):
    root = tmp_path / "frames"
    _soft_camera_frames(root / "good")
    assert cal.synthesize(root) == 12 * 6
    items = cal.collect(root)
    assert sum(1 for _, g, _ in items if g) == 12
    assert {r for _, g, r in items if not g} == {"blur", "noise", "dark", "bright"}

    policy = cal.load_policy()
    samples = cal.measure(items, policy)
    profile, fits = cal.build_profile(policy, samples, "SOFT-CAM-01")
    before, after = cal.agreement(samples, policy), cal.agreement(samples, profile)

    assert before["good_accepted"] < 0.5            # the BCCD policy distrusts this camera
    assert after["good_accepted"] >= 0.9
    assert after["bad_rejected"] >= 0.9
    assert after["agreement"] >= 0.9 > before["agreement"]
    # the warning moved up for the softer optics; the failure sits between this camera's good and bad frames
    assert fits["blur"]["new"][0] > fits["blur"]["old"][0]
    good_blur = max(s.metrics["crete_blur"] for s in samples if s.good)
    bad_blur = min(s.metrics["crete_blur"] for s in samples if s.reason == "blur")
    assert good_blur < fits["blur"]["new"][1] < bad_blur
    assert profile["camera_id"] == "SOFT-CAM-01" and profile["status"] == "camera_calibrated"
    assert profile["blur"]["warn_above"] <= profile["blur"]["fail_above"]


def test_cli_writes_profile_and_report(tmp_path):
    root = tmp_path / "frames"
    _soft_camera_frames(root / "good", n=8)
    out = tmp_path / "profiles"
    assert cal.main([str(root), "--camera", "ESP32-CAM-01", "--synthesize", "--out", str(out)]) == 0
    profile = json.loads((out / "esp32-cam-01.json").read_text(encoding="utf-8"))
    assert profile["policy_version"].endswith("+esp32-cam-01")
    report = (out / "esp32-cam-01_report.md").read_text(encoding="utf-8")
    assert "Совпадение с человеком" in report


def test_missing_good_folder_is_reported(tmp_path):
    assert cal.main([str(tmp_path), "--camera", "X-1"]) == 2


def test_fit_metric_without_bad_examples():
    good = np.array([0.50, 0.51, 0.52, 0.53, 0.55, 0.54])
    # good frames fit inside the shipped thresholds: nothing changes
    assert cal.fit_metric(good, np.array([]), "above", 0.60, 0.68)[:2] == (0.60, 0.68)
    # a softer camera breaks them: both move up, keeping their ratio
    warn, fail, stats = cal.fit_metric(good + 0.15, np.array([]), "above", 0.60, 0.68)
    assert warn > 0.70 and abs(fail / warn - 0.68 / 0.60) < 1e-9 and stats["good_pass"] == 1.0
    # "below" metrics (contrast) work mirrored
    assert cal.fit_metric(np.array([80.0, 90, 85, 95, 88]), np.array([]), "below", 60, 30)[:2] == (60, 30)


def test_fit_metric_puts_failure_in_the_middle_of_the_gap():
    good, bad = np.array([0.50, 0.52, 0.55]), np.array([0.70, 0.75])
    warn, fail, stats = cal.fit_metric(good, bad, "above", 0.60, 0.68)
    assert abs(fail - (0.55 + 0.70) / 2) < 1e-9
    assert abs(warn - (0.55 + 0.25 * (fail - 0.55))) < 1e-9
    assert stats["good_pass"] == 1.0 and stats["bad_caught"] == 1.0
