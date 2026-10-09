"""ESP32-CAM frames go through the same intake as uploaded files."""

from __future__ import annotations

import pytest

from hemoscan_backend.api.routers import camera as camera_router
from hemoscan_backend.db.enums import AnalysisState, UserRole
from hemoscan_backend.services import camera_capture as camera_service
from hemoscan_backend.services.camera_capture import (
    CameraCaptureError,
    CameraFrame,
    fetch_camera_frame,
)


def _metadata() -> dict[str, str]:
    return {
        "sample_id": "LAB-2026-00042",
        "patient_pseudonym": "PT-2D7A",
        "microscope_id": "MIC-01",
        "magnification": "100x",
        "stream_url": "http://192.168.4.1:81/stream",
    }


def test_capture_creates_case_and_saves_frame(
    client, auth_headers, smear_png, queue, storage, monkeypatch
):
    captured: dict[str, object] = {}

    def fake_capture(**kwargs):
        captured.update(kwargs)
        return CameraFrame(
            data=smear_png,
            media_type="image/png",
            source_url="http://192.168.4.1:81/stream",
        )

    monkeypatch.setattr(
        camera_router,
        "fetch_camera_frame",
        fake_capture,
    )

    response = client.post(
        "/api/camera/capture",
        headers=auth_headers(UserRole.LAB_TECH),
        data=_metadata(),
    )

    assert response.status_code == 201, response.text
    assert response.json()["analysis"]["state"] == AnalysisState.QUEUED.value
    assert len(queue.enqueued) == 1
    assert any("source" in key for key in storage.objects)
    assert captured["capture_url"] == "http://192.168.4.1:81/stream"


def test_capture_rejects_non_image_payload(
    client, auth_headers, queue, monkeypatch
):
    monkeypatch.setattr(
        camera_router,
        "fetch_camera_frame",
        lambda **_kwargs: CameraFrame(
            data=b"not an image",
            media_type="image/jpeg",
            source_url="http://192.168.4.1/capture",
        ),
    )

    response = client.post(
        "/api/camera/capture",
        headers=auth_headers(UserRole.LAB_TECH),
        data=_metadata(),
    )

    assert response.status_code == 422
    assert queue.enqueued == []


def test_auditor_cannot_capture(client, auth_headers):
    response = client.post(
        "/api/camera/capture",
        headers=auth_headers(UserRole.AUDITOR),
        data=_metadata(),
    )
    assert response.status_code == 403


class _Headers:
    def __init__(self, content_type: str) -> None:
        self.content_type = content_type

    def get_content_type(self) -> str:
        return self.content_type


class _Response:
    def __init__(self, payload: bytes, content_type: str) -> None:
        self.payload = payload
        self.offset = 0
        self.headers = _Headers(content_type)

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self.payload) - self.offset
        chunk = self.payload[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk


def test_mjpeg_stream_yields_one_complete_jpeg(monkeypatch):
    first = b"\xff\xd8first-frame\xff\xd9"
    second = b"\xff\xd8second-frame\xff\xd9"
    stream = (
        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        + first
        + b"\r\n--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        + second
    )
    class FakeOpener:
        def open(self, *_args, **_kwargs):
            return _Response(stream, "multipart/x-mixed-replace")

    monkeypatch.setattr(camera_service, "build_opener", lambda *_args: FakeOpener())

    frame = fetch_camera_frame(
        capture_url="http://192.168.4.1:81/stream",
        timeout_seconds=2,
        max_bytes=1024,
    )

    assert frame.data == first
    assert frame.media_type == "image/jpeg"


def test_public_camera_url_is_rejected_without_requesting_it(monkeypatch):
    called = False

    def unexpected_request(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("public URL must not be requested")

    monkeypatch.setattr(camera_service, "build_opener", unexpected_request)

    with pytest.raises(CameraCaptureError, match="локальный IP камеры"):
        fetch_camera_frame(
            capture_url="https://example.com/stream",
            timeout_seconds=2,
            max_bytes=1024,
        )
    assert called is False


def test_camera_redirect_is_rejected():
    import io
    from urllib.request import Request

    handler = camera_service._RejectRedirects()
    with pytest.raises(CameraCaptureError, match="перенаправила"):
        handler.redirect_request(
            Request("http://192.168.4.1:81/stream"),
            io.BytesIO(),
            302,
            "Found",
            {"Location": "https://example.com/private"},
            "https://example.com/private",
        )


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://172.18.0.5:5432/", "вне разрешённых сетей"),      # Docker network: the database
        ("http://169.254.169.254/latest/meta-data/", "вне разрешённых сетей"),  # cloud metadata (link-local)
        ("http://172.17.0.1:81/stream", "вне разрешённых сетей"),
        ("http://192.168.1.20:6379/", "Порт 6379"),               # Redis on the lab network
        ("http://10.0.0.7:9000/", "Порт 9000"),                   # object storage
    ],
)
def test_infrastructure_and_metadata_addresses_are_refused(url, message):
    with pytest.raises(CameraCaptureError, match=message):
        camera_service._validated_local_camera_url(url)


def test_the_usual_camera_addresses_pass():
    for url in ("http://192.168.4.1:81/stream", "http://192.168.1.50/capture", "http://10.1.2.3:8080/jpg"):
        assert camera_service._validated_local_camera_url(url) == url


def test_a_deployment_can_allow_its_own_camera_network():
    url = "http://172.20.1.2:81/stream"
    assert camera_service._validated_local_camera_url(
        url, allowed_networks="172.20.1.0/24", allowed_ports="81"
    ) == url
