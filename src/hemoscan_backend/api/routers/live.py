"""HemoScan LIVE: analyse a capillary video. Research only; nothing is stored.

The clip is decoded, measured and discarded in one request. It is not a
case, it creates no patient record and it produces no consensus status:
flow velocity and gap-event rate are research signals, not clinical values.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from hemoscan.live import analyze, kymograph_png, overlay_png

from ...config import get_settings
from ...db.models import User
from ...schemas import RESEARCH_ONLY_NOTICE
from ...security import Permission
from ..deps import require

router = APIRouter(prefix="/api/live", tags=["live"])

MAX_WIDTH_PX = 360
DEFAULT_MAX_FRAMES = 240


def _decode_video(data: bytes, *, max_frames: int) -> tuple[np.ndarray, float, float]:
    """Frames as RGB uint8, the container frame rate, and the downscale factor."""

    try:
        import cv2
    except ImportError as error:  # pragma: no cover - depends on deployment
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Видеодекодер (OpenCV) не установлен на сервере.",
        ) from error

    handle, path = tempfile.mkstemp(suffix=".video")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Файл не читается как видео. Поддерживаются MP4, AVI, MOV, WebM.",
            )
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames: list[np.ndarray] = []
        factor = 1.0
        while len(frames) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if width > MAX_WIDTH_PX:
                factor = MAX_WIDTH_PX / width
                frame = cv2.resize(
                    frame, (MAX_WIDTH_PX, max(1, round(height * factor))), interpolation=cv2.INTER_AREA
                )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        capture.release()
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if len(frames) < 12:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="В видео меньше 12 кадров — оценить поток нельзя.",
        )
    return np.stack(frames), fps, factor


@router.post("/analyze", summary="Measure flow in a capillary video (research only)", response_model=dict)
def analyze_video(
    video: Annotated[UploadFile, File(description="Short capillary video (MP4, AVI, MOV, WebM).")],
    fps: Annotated[float | None, Form(gt=0, le=1000)] = None,
    um_per_px: Annotated[float | None, Form(gt=0, le=100)] = None,
    centerline: Annotated[str | None, Form(max_length=20000)] = None,
    max_frames: Annotated[int, Form(ge=12, le=900)] = DEFAULT_MAX_FRAMES,
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> dict[str, Any]:
    settings = get_settings()
    data = video.file.read(settings.max_upload_bytes + 1)
    if not data:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Пустой файл.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Видео больше {settings.max_upload_mb} МБ.",
        )

    frames, container_fps, factor = _decode_video(data, max_frames=max_frames)
    frame_rate = fps or container_fps or 30.0

    path = None
    if centerline:
        try:
            points = json.loads(centerline)
            path = np.asarray(points, dtype=float) * factor
            if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] < 2:
                raise ValueError
        except (ValueError, TypeError) as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="centerline — это JSON-список точек [[x, y], ...] в пикселях исходного видео.",
            ) from error

    try:
        result = analyze(
            frames,
            fps=frame_rate,
            # Downscaled pixels cover more tissue.
            um_per_px=um_per_px / factor if um_per_px else None,
            centerline=path,
        )
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error

    report = result.report
    report["decoded"] = {
        "frames": int(frames.shape[0]),
        "width_px": int(frames.shape[2]),
        "height_px": int(frames.shape[1]),
        "downscale_factor": factor,
        "fps_source": "request" if fps else ("container" if container_fps else "default_30"),
    }
    report["images"] = {
        "kymograph_png_base64": base64.b64encode(kymograph_png(result)).decode("ascii"),
        "overlay_png_base64": base64.b64encode(overlay_png(result)).decode("ascii"),
    }
    report["research_only_notice"] = RESEARCH_ONLY_NOTICE
    return report
