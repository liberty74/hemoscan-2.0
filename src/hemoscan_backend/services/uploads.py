"""Smear image intake.

An unreadable image must fail here, at upload time, with a message the
laboratory technician can act on — not two minutes later inside the worker
where it looks like an inference failure.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ..config import get_settings


class UploadRejected(ValueError):
    """Raised when an uploaded file cannot be accepted as a smear image."""


@dataclass(frozen=True)
class ValidatedImage:
    data: bytes
    sha256: str
    media_type: str
    width_px: int
    height_px: int
    size_bytes: int
    suffix: str


_SUFFIX_BY_FORMAT = {
    "JPEG": ".jpeg",
    "PNG": ".png",
    "TIFF": ".tiff",
}

_MEDIA_TYPE_BY_FORMAT = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "TIFF": "image/tiff",
}

# Below this, a smear cannot contain enough cells for any percentage to mean
# anything; the Quality Gate would reject it downstream anyway.
MIN_DIMENSION_PX = 256


def validate_image(data: bytes, *, declared_media_type: str | None = None) -> ValidatedImage:
    settings = get_settings()

    if not data:
        raise UploadRejected("The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise UploadRejected(
            f"Image exceeds the {settings.max_upload_mb} MB limit "
            f"({len(data) / 1024 / 1024:.1f} MB received)."
        )

    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
            # `open` is lazy; force a full decode so a truncated file is
            # rejected now rather than accepted and stored as evidence.
            image.load()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise UploadRejected(
            "The file could not be decoded as an image. Upload an "
            "uncompressed or JPEG/PNG/TIFF capture straight from the "
            "microscope."
        ) from error

    if image_format not in _MEDIA_TYPE_BY_FORMAT:
        raise UploadRejected(
            f"Unsupported image format {image_format or 'unknown'!s}. "
            "Supported: JPEG, PNG, TIFF."
        )
    if width < MIN_DIMENSION_PX or height < MIN_DIMENSION_PX:
        raise UploadRejected(
            f"Image is {width}x{height} px. A smear must be at least "
            f"{MIN_DIMENSION_PX}x{MIN_DIMENSION_PX} px to be interpretable."
        )

    media_type = _MEDIA_TYPE_BY_FORMAT[image_format]
    if declared_media_type and declared_media_type not in (media_type, "application/octet-stream"):
        # Trust the decoded bytes, not the client's Content-Type header, but
        # surface the mismatch so a broken uploader is noticed.
        raise UploadRejected(
            f"Declared content type {declared_media_type!r} does not match the "
            f"decoded image format ({media_type})."
        )

    return ValidatedImage(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        media_type=media_type,
        width_px=width,
        height_px=height,
        size_bytes=len(data),
        suffix=_SUFFIX_BY_FORMAT[image_format],
    )


def local_image_path(*, tenant_id: str, case_id: str, suffix: str) -> Path:
    settings = get_settings()
    directory = settings.uploads_dir / tenant_id / case_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"source{suffix}"
