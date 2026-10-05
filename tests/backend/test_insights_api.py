"""HemoScan 2.1 read-only insights: precision report, image passport, pre-flight gate."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from hemoscan_backend.api.routers import insights as insights_router
from hemoscan_backend.api.routers import quality as quality_router
from hemoscan_backend.db.enums import ConsensusStatus, UserRole
from hemoscan_backend.db.models import CaseBundleRevision
from hemoscan_backend.services.camera_capture import CameraCaptureError, CameraFrame


def _smear_jpeg(*, blur: float = 0.6) -> bytes:
    image = Image.new("RGB", (640, 480), (226, 221, 214))
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(5)
    for _ in range(55):
        x, y = int(rng.integers(20, 620)), int(rng.integers(20, 460))
        draw.ellipse((x - 20, y - 20, x + 20, y + 20), fill=(204, 138, 150))
        draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=(218, 170, 176))
    image = image.filter(ImageFilter.GaussianBlur(blur))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


@pytest.fixture
def insights_storage(storage, monkeypatch):
    monkeypatch.setattr(insights_router, "get_storage", lambda: storage)
    return storage


# ----------------------------------------------------------------- precision


def test_precision_report_is_derived_from_sealed_bundle(
    client, auth_headers, completed_case
):
    completed_case(ConsensusStatus.RED)
    response = client.get(
        "/api/cases/CASE-2026-000001/precision",
        headers=auth_headers(UserRole.HEMATOLOGIST),
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["schema_version"] == "hemoscan.precision/1.0.0"
    assert report["cell_counts"]["WBC"] == 1
    assert report["cell_counts"]["Platelets"] == 1
    assert report["bundle_revision"] == 1
    assert report["wbc_formula"]["status"] == "insufficient"
    assert any(item["code"] == "SAMPLING_ONLY" for item in report["limitations"])


def test_precision_report_cannot_change_the_consensus(
    client, auth_headers, completed_case, session_factory
):
    case, _analysis, _revision = completed_case(ConsensusStatus.RED)
    client.get(
        "/api/cases/CASE-2026-000001/precision",
        headers=auth_headers(UserRole.HEMATOLOGIST),
    )
    with session_factory() as db:
        revision = db.query(CaseBundleRevision).one()
        assert revision.consensus_status == ConsensusStatus.RED
        assert revision.bundle_json["consensus_summary"]["status"] == "Red"


def test_precision_requires_bundle_read(client, auth_headers, completed_case):
    completed_case()
    response = client.get(
        "/api/cases/CASE-2026-000001/precision",
        headers=auth_headers(UserRole.ADMIN),
    )
    assert response.status_code == 403


def test_precision_for_unknown_case_is_404(client, auth_headers):
    response = client.get(
        "/api/cases/CASE-2099-999999/precision",
        headers=auth_headers(UserRole.HEMATOLOGIST),
    )
    assert response.status_code == 404


def test_precision_validates_parameters(client, auth_headers, completed_case):
    completed_case()
    response = client.get(
        "/api/cases/CASE-2026-000001/precision?target_half_width=0.9",
        headers=auth_headers(UserRole.HEMATOLOGIST),
    )
    assert response.status_code == 422


# ------------------------------------------------------------ image passport


def test_image_passport_reads_only_sha_verified_source(
    client, auth_headers, completed_case, session_factory, insights_storage
):
    _case, _analysis, revision = completed_case()
    image = _smear_jpeg()
    digest = hashlib.sha256(image).hexdigest()
    key = (
        "tenants/LAB-TEST/cases/CASE-2026-000001/revisions/0001/"
        "artifacts/input/source_image.png"
    )
    insights_storage.objects[key] = image
    with session_factory() as db:
        row = db.get(CaseBundleRevision, revision.id)
        bundle = dict(row.bundle_json)
        bundle["artifacts"] = [dict(a) for a in bundle["artifacts"]]
        bundle["artifacts"][0]["sha256"] = digest
        row.bundle_json = bundle
        db.commit()

    response = client.get(
        "/api/cases/CASE-2026-000001/image-quality",
        headers=auth_headers(UserRole.HEMATOLOGIST),
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["verdict"] == "accept"
    assert report["source_image_sha256"] == digest


def test_image_passport_refuses_tampered_source(
    client, auth_headers, completed_case, insights_storage
):
    completed_case()
    key = (
        "tenants/LAB-TEST/cases/CASE-2026-000001/revisions/0001/"
        "artifacts/input/source_image.png"
    )
    insights_storage.objects[key] = _smear_jpeg()  # hash does not match the seal
    response = client.get(
        "/api/cases/CASE-2026-000001/image-quality",
        headers=auth_headers(UserRole.HEMATOLOGIST),
    )
    assert response.status_code == 503


# ------------------------------------------------------- pre-flight checks


def test_preflight_check_accepts_good_frame_and_stores_nothing(
    client, auth_headers, storage, queue
):
    response = client.post(
        "/api/quality/check",
        headers=auth_headers(UserRole.LAB_TECH),
        files={"image": ("frame.jpg", _smear_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["verdict"] == "accept"
    assert len(report["input_sha256"]) == 64
    assert storage.objects == {}
    assert queue.enqueued == []


def test_preflight_check_rejects_defocused_frame(client, auth_headers):
    response = client.post(
        "/api/quality/check",
        headers=auth_headers(UserRole.LAB_TECH),
        files={"image": ("frame.jpg", _smear_jpeg(blur=5.0), "image/jpeg")},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["verdict"] == "retake_required"
    assert any(f["code"] == "BLUR_SEVERE" for f in report["findings"])


def test_preflight_check_rejects_non_image(client, auth_headers):
    response = client.post(
        "/api/quality/check",
        headers=auth_headers(UserRole.LAB_TECH),
        files={"image": ("frame.jpg", b"not an image", "image/jpeg")},
    )
    assert response.status_code == 422


def test_preflight_check_requires_case_create(client, auth_headers):
    response = client.post(
        "/api/quality/check",
        headers=auth_headers(UserRole.AUDITOR),
        files={"image": ("frame.jpg", _smear_jpeg(), "image/jpeg")},
    )
    assert response.status_code == 403


def test_camera_preflight_uses_capture_and_stores_nothing(
    client, auth_headers, storage, monkeypatch
):
    frame = _smear_jpeg()
    monkeypatch.setattr(
        quality_router,
        "fetch_camera_frame",
        lambda **_: CameraFrame(data=frame, media_type="image/jpeg", source_url="x"),
    )
    response = client.post(
        "/api/quality/camera-check",
        headers=auth_headers(UserRole.LAB_TECH),
        data={"stream_url": "http://192.168.4.1:81/stream"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["verdict"] == "accept"
    assert storage.objects == {}


def test_camera_preflight_reports_unreachable_camera(client, auth_headers, monkeypatch):
    def unreachable(**_):
        raise CameraCaptureError("ESP32-CAM недоступна: timeout")

    monkeypatch.setattr(quality_router, "fetch_camera_frame", unreachable)
    response = client.post(
        "/api/quality/camera-check",
        headers=auth_headers(UserRole.LAB_TECH),
        data={"stream_url": "http://192.168.4.1:81/stream"},
    )
    assert response.status_code == 503
