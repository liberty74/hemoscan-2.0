"""HemoScan LIVE: the analyser is measured against simulated ground truth."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.live import (  # noqa: E402
    CapillaryParams,
    analyze,
    cold_test_schedule,
    kymograph_png,
    overlay_png,
    simulate,
)


@pytest.fixture(scope="module")
def steady():
    frames, truth = simulate(CapillaryParams(frames=180, seed=3))
    return frames, truth, analyze(frames, fps=30.0, um_per_px=1.5)


def test_simulator_conserves_flow(steady):
    _frames, truth, _result = steady
    v = truth.base_velocity_along_path
    w = truth.width_along_path
    # Q = v * w^2 is constant along the vessel.
    assert np.allclose(v * w**2, v[0] * w[0] ** 2)
    assert v[0] > v[-1]  # thin arterial limb flows faster than the venous one


def test_velocity_matches_ground_truth(steady):
    _frames, truth, result = steady
    measured = result.report["velocity"]["px_per_frame"]
    assert measured == pytest.approx(truth.mean_velocity_px(), rel=0.10)
    assert result.report["velocity"]["um_per_s"] == pytest.approx(measured * 30 * 1.5)
    assert result.report["quality"]["reliable"] is True


def test_segments_resolve_arterial_and_venous_limbs(steady):
    _frames, truth, result = steady
    speeds = [row["px_per_frame"] for row in result.report["velocity"]["segments"]]
    assert len(speeds) >= 3
    fastest, slowest = max(speeds), min(speeds)
    v = truth.base_velocity_along_path
    assert fastest == pytest.approx(v[: v.size // 3].mean(), rel=0.12)
    assert slowest == pytest.approx(v[-(v.size // 3) :].mean(), rel=0.12)


def test_gap_events_are_counted(steady):
    _frames, truth, result = steady
    assert abs(result.report["events"]["count"] - truth.events_through_gate()) <= 1


def test_automatic_centerline_follows_the_vessel(steady):
    _frames, truth, result = steady
    auto = result.centerline
    true = truth.centerline
    distances = np.min(
        np.hypot(auto[:, None, 0] - true[None, :, 0], auto[:, None, 1] - true[None, :, 1]),
        axis=1,
    )
    assert np.median(distances) < 2.0
    assert auto.shape[0] == pytest.approx(true.shape[0], rel=0.1)


def test_operator_drawn_centerline_is_used():
    frames, truth = simulate(CapillaryParams(frames=150, seed=5))
    result = analyze(frames, fps=30.0, centerline=truth.centerline[::6])
    assert result.report["centerline"]["source"] == "operator"
    assert result.report["velocity"]["px_per_frame"] == pytest.approx(
        truth.mean_velocity_px(), rel=0.12
    )
    assert result.report["velocity"]["direction_along_path"] == "forward"


def test_camera_shake_is_stabilised():
    frames, truth = simulate(CapillaryParams(frames=180, seed=8, jitter_px=2.0))
    result = analyze(frames, fps=30.0)
    assert result.report["quality"]["max_stabilisation_shift_px"] >= 1
    assert result.report["velocity"]["px_per_frame"] == pytest.approx(
        truth.mean_velocity_px(), rel=0.15
    )


def test_cold_exposure_drop_is_visible_in_the_timeline():
    frames_count = 270
    frames, truth = simulate(
        CapillaryParams(frames=frames_count, seed=11, flow_schedule=cold_test_schedule(frames_count))
    )
    timeline = analyze(frames, fps=30.0).report["velocity"]["timeline"]
    speeds = np.array([point["px_per_frame"] for point in timeline])
    assert speeds.min() < 0.55 * speeds.max()
    # Slowest in the middle of the clip, as scheduled.
    slowest_t = timeline[int(np.argmin(speeds))]["t_s"]
    assert frames_count / 30 * 0.33 < slowest_t < frames_count / 30 * 0.8


def test_static_scene_is_not_reported_as_flow():
    rng = np.random.default_rng(0)
    base = rng.integers(150, 200, size=(1, 120, 160), dtype=np.uint8)
    frames = np.repeat(base, 60, axis=0) + rng.normal(0, 2, (60, 120, 160))
    frames = np.clip(frames, 0, 255).astype(np.uint8)
    try:
        result = analyze(frames, fps=30.0)
    except ValueError:
        return  # refusing to find a vessel is a correct answer
    assert result.report["quality"]["reliable"] is False


def test_images_and_report_are_serialisable(steady):
    import json

    _frames, _truth, result = steady
    json.dumps(result.report)
    assert kymograph_png(result).startswith(b"\x89PNG")
    assert overlay_png(result).startswith(b"\x89PNG")
    assert any("не является" in item or "не подсчёт" in item for item in result.report["limitations"])


def test_rejects_too_short_clip():
    frames, _ = simulate(CapillaryParams(frames=8))
    with pytest.raises(ValueError):
        analyze(frames, fps=30.0)
