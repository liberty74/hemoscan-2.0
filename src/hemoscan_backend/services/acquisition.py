"""Acquisition passport: how a smear image was taken (PRODUCT_PLAN.md §2.2).

When the CyberDeck uploads a field it says which device took it, where the
stage was, how sharp the frame was, which calibration turned steps into
micrometres, and what the scan around it looked like. Stored with the case,
this is what lets Lab Radar tell a dying lamp from a hard sample, and lets a
reviewer see that a field came from an automated scan rather than a phone.

The schema is closed: every field is a number, an identifier with a fixed
pattern, or a hash. There is nowhere to put a name or free text, so the
passport cannot become a side door for patient data. The frame hash must be
the SHA-256 of the uploaded image — a passport describing a different frame
is refused, not stored.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_BYTES = 8192


class AcquisitionError(ValueError):
    """The passport is malformed or does not describe the uploaded image."""


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Calibration(_Closed):
    um_per_px: Annotated[float, Field(gt=0, le=10)]
    steps_per_um_x: Annotated[float, Field(gt=0, le=1000)]
    steps_per_um_y: Annotated[float, Field(gt=0, le=1000)]


class FieldPosition(_Closed):
    row: Annotated[int, Field(ge=0, le=10_000)]
    col: Annotated[int, Field(ge=0, le=10_000)]
    stage_xyz_steps: Annotated[list[int], Field(min_length=3, max_length=3)]


class ScanFacts(_Closed):
    scan_id: Annotated[str, Field(pattern=r"^SCAN-[A-Z0-9-]{1,48}$")]
    status: Literal["complete", "stopped", "aborted", "failed_focus", "scanning", "uploaded"]
    fields_captured: Annotated[int, Field(ge=0, le=10_000)]
    fields_accepted: Annotated[int, Field(ge=0, le=10_000)]
    wbc_counted: Annotated[int, Field(ge=0, le=1_000_000)] | None = None
    wbc_target: Annotated[int, Field(ge=0, le=1_000_000)] | None = None


class AcquisitionPassport(_Closed):
    schema_version: Literal["hemoscan.acquisition/1"]
    device_id: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*$", max_length=32)]
    captured_at: datetime | None = None
    frame_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    sharpness: Annotated[float, Field(ge=0)]
    focus_score: Annotated[float, Field(ge=0)] | None = None
    field: FieldPosition
    calibration: Calibration
    scan: ScanFacts


def parse(raw: str | None, *, image_sha256: str) -> dict | None:
    """Validated passport as plain JSON, or None when none was sent."""

    if raw is None or not raw.strip():
        return None
    if len(raw.encode("utf-8")) > MAX_BYTES:
        raise AcquisitionError("Паспорт съёмки больше 8 КБ.")
    try:
        passport = AcquisitionPassport.model_validate(json.loads(raw))
    except (ValueError, ValidationError) as error:
        first = error.errors()[0] if isinstance(error, ValidationError) else None
        where = ".".join(str(part) for part in first["loc"]) if first else "JSON"
        raise AcquisitionError(f"Паспорт съёмки не прошёл проверку: {where}.") from None
    if passport.frame_sha256 != image_sha256:
        raise AcquisitionError("Паспорт съёмки описывает другой кадр: SHA-256 не совпадает со снимком.")
    return passport.model_dump(mode="json")
