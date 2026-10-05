"""Pre-flight Quality Gate: judge a photograph before it becomes a case.

Nothing is stored and no case, analysis or audit-relevant clinical record is
created — the image is decoded, measured and discarded. This is what lets an
operator re-take a blurred frame *before* it enters the evidence chain, where
it could only ever be marked as poor after the fact.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from hemoscan.quality import QualityGateError, assess_image_bytes

from ...config import get_settings
from ...db.models import User
from ...security import Permission
from ...services import uploads
from ...services.camera_capture import CameraCaptureError, fetch_camera_frame
from ..deps import require

router = APIRouter(prefix="/api/quality", tags=["quality"])


def _assess(data: bytes, media_type: str | None) -> dict[str, Any]:
    try:
        validated = uploads.validate_image(data, declared_media_type=media_type)
    except uploads.UploadRejected as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error
    try:
        report = assess_image_bytes(validated.data)
    except QualityGateError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error
    report["input_sha256"] = validated.sha256
    return report


@router.post(
    "/check",
    summary="Quality Gate for an uploaded image; nothing is stored",
    response_model=dict,
)
def check_image(
    image: Annotated[UploadFile, File(description="Smear photograph to assess.")],
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> dict[str, Any]:
    return _assess(image.file.read(), image.content_type)


@router.post(
    "/camera-check",
    summary="Grab one ESP32-CAM frame and run the Quality Gate; nothing is stored",
    response_model=dict,
)
def check_camera_frame(
    stream_url: Annotated[str | None, Form(max_length=512)] = None,
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> dict[str, Any]:
    settings = get_settings()
    try:
        frame = fetch_camera_frame(
            capture_url=stream_url or settings.esp32_camera_capture_url,
            timeout_seconds=settings.esp32_camera_timeout_seconds,
            max_bytes=settings.max_upload_mb * 1024 * 1024,
        )
    except CameraCaptureError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    return _assess(frame.data, frame.media_type)
