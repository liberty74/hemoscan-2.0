"""Case intake, listing, evidence access and re-analysis."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import Select, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from ...db.base import get_session
from ...db.enums import AnalysisState, AuditAction, CaseLifecycle, ConsensusStatus
from ...db.models import Analysis, Case, CaseBundleRevision, HumanReview, Patient, Scan, User
from ...queue import QueueError, get_queue
from ...schemas import (
    AnalysisOut,
    CaseCreatedOut,
    CaseDetail,
    CaseListOut,
    CaseSummary,
    CbcContext,
    ReviewOut,
)
from ...security import Permission, can_read_every_case
from ...services import audit, bundles, identifiers, intake, uploads
from ...services.acquisition import AcquisitionError
from ...storage import StorageError, case_object_key, get_storage
from ..deps import client_ip, require

router = APIRouter(prefix="/api/cases", tags=["cases"])

MAX_CASE_ID_ATTEMPTS = 5


def _visible_cases(user: User) -> Select[tuple[Case]]:
    """Base query honouring tenant isolation and per-role visibility."""

    statement = select(Case).where(Case.organization_id == user.organization_id)
    if not can_read_every_case(user.role):
        # A lab technician sees the cases they uploaded (steps.md Этап 4).
        statement = statement.where(Case.created_by_user_id == user.id)
    return statement


def _load_case(session: Session, user: User, case_id: str) -> Case:
    case = session.execute(
        _visible_cases(user)
        .where(Case.case_id == case_id)
        .options(selectinload(Case.patient))
    ).scalar_one_or_none()
    if case is None:
        # 404 rather than 403: an invisible case must not be distinguishable
        # from a nonexistent one.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Case not found."
        )
    return case


def _summary(case: Case) -> CaseSummary:
    return CaseSummary(
        id=case.id,
        case_id=case.case_id,
        sample_id=case.sample_id,
        patient_pseudonym=case.patient.pseudonym,
        microscope_id=case.microscope_id,
        lifecycle_status=case.lifecycle_status,
        consensus_status=case.consensus_status,
        # Green still requires human interpretation; only the other colours
        # additionally force the case into the review queue.
        manual_review_required=(
            case.consensus_status.requires_manual_review
            if case.consensus_status is not None
            else True
        ),
        retention_state=case.retention_state,
        created_at=case.created_at,
        updated_at=case.updated_at,
    )


def _queue_analysis(session: Session, analysis_id: uuid.UUID) -> None:
    """Publish a dispatch signal after the transaction is durable.

    Enqueuing before the commit would let the worker claim an analysis whose
    row is not visible yet and fail with a spurious "analysis not found".
    """

    session.commit()
    try:
        get_queue().enqueue(analysis_id)
    except QueueError:
        # The row stays `queued` in PostgreSQL, which is the source of truth;
        # the worker's orphan sweep will pick it up. Losing the fast path is
        # not a reason to fail the clinician's upload.
        pass


@router.post(
    "",
    response_model=CaseCreatedOut,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a smear and queue a Twin Brain analysis",
)
def create_case(
    request: Request,
    image: Annotated[UploadFile, File(description="Peripheral blood smear image.")],
    sample_id: Annotated[str, Form(max_length=64)],
    patient_pseudonym: Annotated[str, Form(max_length=64)],
    microscope_id: Annotated[str, Form(max_length=64)],
    stain: Annotated[str | None, Form(max_length=64)] = None,
    magnification: Annotated[str | None, Form(max_length=32)] = None,
    hb: Annotated[float | None, Form()] = None,
    mcv: Annotated[float | None, Form()] = None,
    mch: Annotated[float | None, Form()] = None,
    wbc: Annotated[float | None, Form()] = None,
    plt: Annotated[float | None, Form()] = None,
    acquisition: Annotated[
        str | None, Form(max_length=8192, description="CyberDeck acquisition passport (JSON).")
    ] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_CREATE)),
) -> CaseCreatedOut:
    # The whole intake lives in `services.intake` so that the watch-folder
    # worker cannot become a second, subtly different way to create a case.
    try:
        case, analysis = intake.accept_smear(
            session,
            user=user,
            image_bytes=image.file.read(),
            declared_media_type=image.content_type,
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
                acquisition_json=acquisition,
            ),
            ip_address=client_ip(request),
        )
    except (uploads.UploadRejected, identifiers.IdentifierError, AcquisitionError) as error:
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


@router.get("", response_model=CaseListOut, summary="List cases")
def list_cases(
    consensus_status: Annotated[ConsensusStatus | None, Query()] = None,
    lifecycle_status: Annotated[CaseLifecycle | None, Query()] = None,
    sample_id: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_READ)),
) -> CaseListOut:
    statement = _visible_cases(user)
    if consensus_status is not None:
        statement = statement.where(Case.consensus_status == consensus_status)
    if lifecycle_status is not None:
        statement = statement.where(Case.lifecycle_status == lifecycle_status)
    if sample_id:
        statement = statement.where(Case.sample_id == sample_id.strip())

    total = session.execute(
        select(func.count()).select_from(statement.subquery())
    ).scalar_one()

    rows = (
        session.execute(
            statement.options(selectinload(Case.patient))
            .order_by(Case.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return CaseListOut(
        items=[_summary(case) for case in rows],
        total=int(total),
        limit=limit,
        offset=offset,
    )


@router.get("/{case_id}", response_model=CaseDetail, summary="Case detail")
def get_case(
    case_id: str,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.CASE_READ)),
) -> CaseDetail:
    case = _load_case(session, user, case_id)

    analyses = (
        session.execute(
            select(Analysis)
            .where(Analysis.case_pk == case.id)
            .order_by(Analysis.created_at.desc())
        )
        .scalars()
        .all()
    )
    revisions = (
        session.execute(
            select(CaseBundleRevision)
            .where(CaseBundleRevision.case_pk == case.id)
            .order_by(CaseBundleRevision.revision.desc())
        )
        .scalars()
        .all()
    )
    reviews = (
        session.execute(
            select(HumanReview)
            .where(HumanReview.case_pk == case.id)
            .order_by(HumanReview.created_at.desc())
        )
        .scalars()
        .all()
    )

    audit.record(
        session,
        action=AuditAction.CASE_VIEWED,
        entity_type="case",
        entity_id=case.case_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        ip_address=client_ip(request),
    )
    session.commit()

    summary = _summary(case)
    return CaseDetail(
        **summary.model_dump(),
        stain=case.stain,
        magnification=case.magnification,
        source_image_sha256=case.source_image_sha256,
        acquisition=case.acquisition,
        scan_id=(session.get(Scan, case.scan_pk).scan_id if case.scan_pk else None),
        field_index=case.field_index,
        cbc=CbcContext(
            hb=case.cbc_hb,
            mcv=case.cbc_mcv,
            mch=case.cbc_mch,
            wbc=case.cbc_wbc,
            plt=case.cbc_plt,
        ),
        analyses=[AnalysisOut.model_validate(item) for item in analyses],
        bundle_revisions=[
            {
                "id": item.id,
                "revision": item.revision,
                "consensus_status": item.consensus_status,
                "bundle_content_sha256": item.bundle_content_sha256,
                "previous_bundle_sha256": item.previous_bundle_sha256,
                "created_at": item.created_at,
            }
            for item in revisions
        ],
        reviews=[ReviewOut.model_validate(item) for item in reviews],
    )


@router.post(
    "/{case_id}/analyses",
    response_model=AnalysisOut,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue a fresh Twin Brain run for this case",
)
def rerun_analysis(
    case_id: str,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.ANALYSIS_RUN)),
) -> AnalysisOut:
    case = _load_case(session, user, case_id)

    active = session.execute(
        select(Analysis).where(
            Analysis.case_pk == case.id,
            Analysis.state.in_(
                [
                    AnalysisState.QUEUED,
                    AnalysisState.RUNNING_INFERENCE,
                    AnalysisState.BUILDING_BUNDLE,
                ]
            ),
        )
    ).scalar_one_or_none()
    if active is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An analysis for this case is already in progress.",
        )

    analysis = Analysis(
        organization_id=user.organization_id,
        case_pk=case.id,
        requested_by_user_id=user.id,
        state=AnalysisState.QUEUED,
    )
    session.add(analysis)
    case.lifecycle_status = CaseLifecycle.ANALYZING
    session.flush()

    audit.record(
        session,
        action=AuditAction.ANALYSIS_QUEUED,
        entity_type="analysis",
        entity_id=str(analysis.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"case_id": case.case_id, "reason": "manual_rerun"},
        ip_address=client_ip(request),
    )
    _queue_analysis(session, analysis.id)
    return AnalysisOut.model_validate(analysis)


@router.get(
    "/{case_id}/bundle",
    summary="Latest sealed Canonical Case Bundle",
    response_model=dict,
)
def get_bundle(
    case_id: str,
    revision: Annotated[int | None, Query(ge=1)] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.BUNDLE_READ)),
) -> dict[str, Any]:
    case = _load_case(session, user, case_id)
    try:
        row = (
            bundles.get_revision(session, case_pk=case.id, revision=revision)
            if revision is not None
            else bundles.latest_revision(session, case_pk=case.id)
        )
    except bundles.BundleNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(error)
        ) from error
    return row.bundle_json


@router.get(
    "/{case_id}/artifacts/{artifact_id}",
    summary="Download one evidence artifact (image, crop or report)",
)
def get_artifact(
    case_id: str,
    artifact_id: str,
    revision: Annotated[int | None, Query(ge=1)] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.ARTIFACT_READ)),
) -> Response:
    case = _load_case(session, user, case_id)
    try:
        row = (
            bundles.get_revision(session, case_pk=case.id, revision=revision)
            if revision is not None
            else bundles.latest_revision(session, case_pk=case.id)
        )
        artifact = bundles.find_artifact(row.bundle_json, artifact_id)
    except bundles.BundleNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(error)
        ) from error

    relative_path = str(artifact.get("relative_path", ""))
    media_type = str(artifact.get("media_type") or "application/octet-stream")
    key = case_object_key(
        case.case_id,
        relative_path,
        tenant_id=case.organization.tenant_id,
        revision=row.revision,
    )

    try:
        payload = bundles.read_verified_artifact(
            get_storage(),
            key=key,
            local_path=Path(row.bundle_local_path).parent / relative_path,
            expected_sha256=str(artifact.get("sha256") or ""),
        )
    except (StorageError, OSError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Artifact is unavailable or failed integrity verification.",
        ) from None

    return Response(
        content=payload,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{artifact_id}"',
            # Artifacts are immutable once sealed into a revision.
            "Cache-Control": "private, max-age=86400, immutable",
            "X-HemoScan-Artifact-SHA256": str(artifact.get("sha256", "")),
        },
    )
