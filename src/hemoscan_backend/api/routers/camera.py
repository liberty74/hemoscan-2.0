"""Authenticated capture of a still frame from the configured ESP32-CAM."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from sqlalchemy.orm import Session

from ...config import get_settings
from ...db.base import get_session
from ...db.models import User
from ...schemas import AnalysisOut, CaseCreatedOut
from ...security import Permission
from ...services import identifiers, intake, uploads
from ...services.camera_capture import CameraCaptureError, fetch_camera_frame
from ..deps import client_ip, require
from .cases import _summary

router = APIRouter(prefix="/api/camera", tags=["camera"])


@router.post(
    "/capture",
    response_model=CaseCreatedOut,
    status_code=status.HTTP_201_CREATED,
    summary="Capture one ESP32-CAM frame and queue a Twin Brain analysis",
)
def capture_case(
    request: Request,
    sample_id: Annotated[str, Form(max_length=64)],
    patient_pseudonym: Annotated[str, Form(max_length=64)],
    microscope_id: Annotated[str, Form(max_length=64)],
    stream_url: Annotated[str | None, Form(max_length=512)] = None,
    stain: Annotated[str | None, Form(max_length=64)] = None,
    magnification: Annotated[str | None, Form(max_length=32)] = None,
    hb: Annotated[float | None, Form()] = None,
    mcv: Annotated[float | None, Form()] = None,
    mch: Annotated[float | None, Form()] = None,
    wbc: Annotated[float | None, Form()] = None,
    plt: Annotated[float | None, Form()] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> CaseCreatedOut:
    settings = get_settings()
    try:
        frame = fetch_camera_frame(
            capture_url=stream_url or settings.esp32_camera_capture_url,
            timeout_seconds=settings.esp32_camera_timeout_seconds,
            max_bytes=settings.max_upload_mb * 1024 * 1024,
            allowed_networks=settings.camera_allowed_networks,
            allowed_ports=settings.camera_allowed_ports,
        )
        case, analysis = intake.accept_smear(
            session,
            user=user,
            image_bytes=frame.data,
            declared_media_type=frame.media_type,
            context=intake.SmearContext(
                sample_id=sample_id,
                patient_pseudonym=patient_pseudonym,
                microscope_id=microscope_id,
                stain=stain,
                magnification=magnification,
                hb=hb,
                mcv=mcv,
                mch=mch,
                wbc=wbc,
                plt=plt,
            ),
            ip_address=client_ip(request),
        )
    except CameraCaptureError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    except (uploads.UploadRejected, identifiers.IdentifierError) as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error
    except intake.IntakeUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error

    return CaseCreatedOut(
        case=_summary(case), analysis=AnalysisOut.model_validate(analysis)
    )
