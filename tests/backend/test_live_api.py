"""HemoScan LIVE API: a real video file in, flow measurements out, nothing stored."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.live import CapillaryParams, simulate  # noqa: E402
from hemoscan_backend.db.enums import UserRole  # noqa: E402


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    frames, truth = simulate(CapillaryParams(frames=150, seed=21, noise_sigma=3.0))
    path = tmp_path_factory.mktemp("live") / "capillary.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (frames.shape[2], frames.shape[1])
    )
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return path.read_bytes(), truth


def test_video_is_analysed_and_nothing_is_stored(client, auth_headers, clip, storage, queue):
    data, truth = clip
    response = client.post(
        "/api/live/analyze",
        headers=auth_headers(UserRole.LAB_TECH),
        files={"video": ("capillary.avi", data, "video/x-msvideo")},
        data={"um_per_px": "1.5"},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["schema_version"] == "hemoscan.live/1.0.0"
    assert report["decoded"]["frames"] == 150
    assert report["decoded"]["fps_source"] == "container"
    assert report["velocity"]["px_per_frame"] == pytest.approx(truth.mean_velocity_px(), rel=0.15)
    assert abs(report["events"]["count"] - truth.events_through_gate()) <= 1
    assert base64.b64decode(report["images"]["kymograph_png_base64"]).startswith(b"\x89PNG")
    assert "Research" in report["research_only_notice"]
    assert storage.objects == {}
    assert queue.enqueued == []


def test_operator_centerline_in_source_pixels(client, auth_headers, clip):
    data, truth = clip
    response = client.post(
        "/api/live/analyze",
        headers=auth_headers(UserRole.HEMATOLOGIST),
        files={"video": ("capillary.avi", data, "video/x-msvideo")},
        data={"centerline": json.dumps(truth.centerline[::8].round(1).tolist()), "fps": "30"},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["centerline"]["source"] == "operator"
    assert report["decoded"]["fps_source"] == "request"


def test_rejects_non_video(client, auth_headers):
    response = client.post(
        "/api/live/analyze",
        headers=auth_headers(UserRole.LAB_TECH),
        files={"video": ("clip.mp4", b"not a video at all", "video/mp4")},
    )
    assert response.status_code == 422


def test_rejects_malformed_centerline(client, auth_headers, clip):
    data, _ = clip
    response = client.post(
        "/api/live/analyze",
        headers=auth_headers(UserRole.LAB_TECH),
        files={"video": ("capillary.avi", data, "video/x-msvideo")},
        data={"centerline": "[1, 2, 3]"},
    )
    assert response.status_code == 422


def test_requires_case_create(client, auth_headers, clip):
    data, _ = clip
    response = client.post(
        "/api/live/analyze",
        headers=auth_headers(UserRole.AUDITOR),
        files={"video": ("capillary.avi", data, "video/x-msvideo")},
    )
    assert response.status_code == 403
