"""HemoScan LIVE video quality control (plan §7.4): each rig problem is caught
by its own check and comes with an instruction, on simulated clips."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.live import CapillaryParams, analyze, simulate  # noqa: E402
from hemoscan.live.video_quality import focus_ratio, load_policy  # noqa: E402

BASE = CapillaryParams(frames=220, seed=5)  # 2.2 s at 100 fps


def _video(frames, fps=100.0):
    return analyze(frames, fps=fps).report["quality"]["video"]


def _check(video, code):
    return next(c for c in video["checks"] if c["code"] == code)


def _blur(frames, radius):
    from hemoscan.live.video_quality import _box_blur

    out = np.empty_like(frames)
    for t in range(frames.shape[0]):
        for c in range(frames.shape[3]):
            plane = frames[t, :, :, c].astype(float)
            out[t, :, :, c] = np.clip(_box_blur(_box_blur(plane, radius), radius), 0, 255)
    return out


@pytest.fixture(scope="module")
def clean():
    return simulate(BASE)[0]


def test_clean_fast_clip_is_good(clean):
    video = _video(clean)
    assert video["verdict"] == "good", [c for c in video["checks"] if c["status"] != "ok"]
    assert video["policy_status"] == "simulator_only"
    assert {c["code"] for c in video["checks"]} == set(load_policy()["checks"])


def test_ordinary_30_fps_webcam_is_flagged(clean):
    video = _video(clean, fps=30.0)
    assert video["verdict"] == "usable"
    rate = _check(video, "frame_rate")
    assert rate["status"] == "warn" and "60 кадров/с" in rate["message"]


def test_very_low_frame_rate_means_retake(clean):
    assert _check(_video(clean, fps=15.0), "frame_rate")["status"] == "fail"


def test_defocus_is_caught_and_explained(clean):
    video = _video(_blur(clean, 2))
    focus = _check(video, "focus_ratio")
    assert focus["status"] == "fail" and "фокус" in focus["message"]
    assert video["verdict"] == "retake"


def test_focus_ratio_ignores_brightness_and_noise(clean):
    mean = clean[..., 1].astype(float).mean(axis=0)
    assert abs(focus_ratio(mean) - focus_ratio(mean * 0.3)) < 1e-9
    noisy = simulate(replace(BASE, noise_sigma=14))[0][..., 1].astype(float).mean(axis=0)
    assert abs(focus_ratio(noisy) - focus_ratio(mean)) < 0.05


def test_dark_clip(clean):
    video = _video((clean * 0.1).astype(np.uint8))
    assert _check(video, "mean_luma")["status"] == "fail"


def test_overexposed_clip(clean):
    video = _video(np.clip(clean.astype(int) * 2 + 60, 0, 255).astype(np.uint8))
    assert _check(video, "saturated_fraction")["status"] == "fail"
    assert video["verdict"] == "retake"


def test_wandering_finger(clean):
    # The simulator's shake is a slow wander: it shows as drift, not as jumps.
    drifting = _check(_video(simulate(replace(BASE, jitter_px=6))[0]), "drift_px")
    assert drifting["status"] == "warn" and "упор" in drifting["message"]
    # Beyond the stabiliser's reach the clip has to be retaken.
    lost = _video(simulate(replace(BASE, jitter_px=10))[0])
    assert _check(lost, "drift_px")["status"] == "fail" and lost["verdict"] == "retake"


def test_washed_out_vessel(clean):
    background = np.median(clean, axis=(0, 1, 2), keepdims=True)
    faint = (0.08 * clean + 0.92 * background).astype(np.uint8)
    video = _video(faint)
    assert _check(video, "vessel_contrast")["status"] in {"warn", "fail"}


def test_ok_checks_carry_no_advice(clean):
    for check in _video(clean)["checks"]:
        if check["status"] == "ok":
            assert ". " not in check["message"]
