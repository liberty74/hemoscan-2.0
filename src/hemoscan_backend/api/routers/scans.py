"""Multi-field scans: create, add fields, close, read (services/scans.py)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.models import Scan, User
from ...schemas import AnalysisOut, CaseCreatedOut, ScanCreateRequest, ScanListOut, ScanOut
from ...security import Permission, can_read_every_case
from ...services import identifiers, intake, scans, uploads
from ...services.acquisition import AcquisitionError
from ..deps import client_ip, require
from .cases import _summary

router = APIRouter(prefix="/api/scans", tags=["scans"])


def _load(session: Session, user: User, scan_id: str) -> Scan:
    statement = select(Scan).where(Scan.organization_id == user.organization_id, Scan.scan_id == scan_id.strip().upper())
    if not can_read_every_case(user.role):
        statement = statement.where(Scan.created_by_user_id == user.id)
    scan = session.execute(statement).scalar_one_or_none()
    if scan is None:
        # Same as cases: another laboratory's scan does not exist for this user.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found.")
    return scan


@router.post("", response_model=ScanOut, status_code=status.HTTP_201_CREATED, summary="Start a multi-field scan")
def create_scan(
    payload: ScanCreateRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> ScanOut:
    try:
        scan = scans.create_scan(
            session,
            user=user,
            sample_id=payload.sample_id,
            patient_pseudonym=payload.patient_pseudonym,
            microscope_id=payload.microscope_id,
            scan_id=payload.scan_id,
            device_id=payload.device_id,
            stain=payload.stain,
            magnification=payload.magnification,
            ip_address=client_ip(request),
        )
    except (scans.ScanError, identifiers.IdentifierError) as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    return ScanOut.model_validate(scans.summary(session, scan))


@router.get("", response_model=ScanListOut, summary="Recent scans")
def list_scans(
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_READ)),
) -> ScanListOut:
    statement = select(Scan).where(Scan.organization_id == user.organization_id)
    if not can_read_every_case(user.role):
        statement = statement.where(Scan.created_by_user_id == user.id)
    rows = session.execute(statement.order_by(Scan.created_at.desc()).limit(50)).scalars().all()
    return ScanListOut(items=[ScanOut.model_validate(scans.summary(session, s)) for s in rows])


@router.get("/{scan_id}", response_model=ScanOut, summary="A scan with its fields and pooled formula")
def get_scan(
    scan_id: str,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_READ)),
) -> ScanOut:
    return ScanOut.model_validate(scans.summary(session, _load(session, user, scan_id)))


@router.post(
    "/{scan_id}/fields",
    response_model=CaseCreatedOut,
    status_code=status.HTTP_201_CREATED,
    summary="Add one field (an ordinary case) to a scan",
)
def add_field(
    scan_id: str,
    request: Request,
    image: Annotated[UploadFile, File(description="One field of the smear.")],
    field_index: Annotated[int, Form(ge=0, le=10_000)],
    acquisition: Annotated[str | None, Form(max_length=8192)] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> CaseCreatedOut:
    scan = _load(session, user, scan_id)
    try:
        case, analysis = scans.add_field(
            session,
            user=user,
            scan=scan,
            field_index=field_index,
            image_bytes=image.file.read(),
            declared_media_type=image.content_type,
            acquisition_json=acquisition,
            ip_address=client_ip(request),
        )
    except (scans.ScanError, uploads.UploadRejected, identifiers.IdentifierError, AcquisitionError) as error:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)) from error
    except intake.IntakeUnavailable as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    return CaseCreatedOut(case=_summary(case), analysis=AnalysisOut.model_validate(analysis))


@router.post("/{scan_id}/close", response_model=ScanOut, summary="No more fields: the status becomes final when all are analysed")
def close_scan(
    scan_id: str,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> ScanOut:
    scan = scans.close_scan(session, user=user, scan=_load(session, user, scan_id), ip_address=client_ip(request))
    return ScanOut.model_validate(scans.summary(session, scan))
