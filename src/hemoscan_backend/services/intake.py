"""Accepting a smear into HemoVault.

Extracted from the upload endpoint so that it is the *only* way a case is
created. The watch-folder worker (Stage 8) imports smears without an HTTP
request, and a second implementation of this would be a second set of
validation rules — which is how a folder becomes the route by which an
unvalidated sample id, an oversized image or a patient's name enters the
database.

Everything the endpoint used to do happens here: image validation, identifier
validation against the Case Bundle contract, case-id allocation with a retry
on collision, the local write, the HemoVault upload, both audit records, and
the queue dispatch. Callers differ only in how they obtained the bytes and who
they are acting as.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..db.enums import ActorType, AnalysisState, AuditAction, CaseLifecycle
from ..db.models import Analysis, Case, User
from ..queue import QueueError, get_queue
from ..storage import StorageError, case_object_key, get_storage
from . import acquisition, audit, identifiers, uploads

logger = logging.getLogger(__name__)

MAX_CASE_ID_ATTEMPTS = 5


class IntakeUnavailable(RuntimeError):
    """The case could not be accepted for an infrastructure reason.

    Distinct from a rejected upload: nothing about the sample was wrong, so the
    right response is to retry rather than to fix the file.
    """


@dataclass(frozen=True)
class SmearContext:
    """Everything about a sample that does not come from the image itself."""

    sample_id: str
    patient_pseudonym: str
    microscope_id: str
    stain: str | None = None
    magnification: str | None = None
    hb: float | None = None
    mcv: float | None = None
    mch: float | None = None
    wbc: float | None = None
    plt: float | None = None
    #: Raw JSON from the CyberDeck; validated in `accept_smear` against the image hash.
    acquisition_json: str | None = None
    #: Set by services/scans.py when the smear is one field of a scan.
    scan_pk: uuid.UUID | None = None
    field_index: int | None = None


def find_by_image_hash(
    session: Session, *, organization_id: uuid.UUID, sha256: str
) -> Case | None:
    """An existing case for these exact bytes, if there is one.

    The watcher uses this to recognise a file it has already imported. The
    column is indexed, so this stays cheap on a folder that is rescanned every
    few seconds.
    """
    from sqlalchemy import select

    return session.execute(
        select(Case).where(
            Case.organization_id == organization_id,
            Case.source_image_sha256 == sha256,
        )
    ).scalars().first()


def accept_smear(
    session: Session,
    *,
    user: User,
    image_bytes: bytes,
    declared_media_type: str | None,
    context: SmearContext,
    ip_address: str | None = None,
    actor_type: ActorType = ActorType.USER,
) -> tuple[Case, Analysis]:
    """Validate, store and queue one smear. Commits on success.

    Raises `uploads.UploadRejected` for an unusable image,
    `identifiers.IdentifierError` for an identifier the contract refuses, and
    `IntakeUnavailable` when storage or id allocation fails.
    """

    validated = uploads.validate_image(
        image_bytes, declared_media_type=declared_media_type
    )
    passport = acquisition.parse(context.acquisition_json, image_sha256=validated.sha256)

    # Every identifier is checked against the Case Bundle contract here, before
    # a GPU is committed. Deferring it to the worker means the upload succeeds,
    # inference runs for twenty seconds, and the case then dies with a
    # validation error the operator could have fixed in two seconds.
    sample_id = identifiers.validate_contract_id(context.sample_id, "Sample ID")
    microscope_id = identifiers.validate_contract_id(
        context.microscope_id, "Microscope ID"
    )
    patient = identifiers.get_or_create_patient(
        session,
        organization_id=user.organization_id,
        pseudonym=context.patient_pseudonym,
    )

    tenant_id = user.organization.tenant_id
    written_path: Path | None = None
    case: Case | None = None
    object_key = ""

    for attempt in range(MAX_CASE_ID_ATTEMPTS):
        case_id = identifiers.next_case_id(session, organization_id=user.organization_id)
        image_path = uploads.local_image_path(
            tenant_id=tenant_id, case_id=case_id, suffix=validated.suffix
        )
        object_key = case_object_key(
            case_id,
            f"artifacts/input/source{validated.suffix}",
            tenant_id=tenant_id,
        )

        case = Case(
            organization_id=user.organization_id,
            patient_id=patient.id,
            created_by_user_id=user.id,
            case_id=case_id,
            # Already normalised to the contract form above.
            sample_id=sample_id,
            microscope_id=microscope_id,
            stain=context.stain,
            magnification=context.magnification,
            lifecycle_status=CaseLifecycle.ANALYZING,
            source_image_key=object_key,
            source_image_sha256=validated.sha256,
            source_image_local_path=str(image_path),
            source_image_media_type=validated.media_type,
            source_image_bytes=validated.size_bytes,
            cbc_hb=context.hb,
            cbc_mcv=context.mcv,
            cbc_mch=context.mch,
            cbc_wbc=context.wbc,
            cbc_plt=context.plt,
            acquisition=passport,
            scan_pk=context.scan_pk,
            field_index=context.field_index,
        )
        session.add(case)
        try:
            session.flush()
        except IntegrityError:
            # Another upload took this case ID between the max() and the
            # insert. Roll back and take the next number.
            session.rollback()
            if attempt == MAX_CASE_ID_ATTEMPTS - 1:
                raise IntakeUnavailable(
                    "Не удалось выделить номер кейса. Повторите загрузку."
                ) from None
            patient = identifiers.get_or_create_patient(
                session,
                organization_id=user.organization_id,
                pseudonym=context.patient_pseudonym,
            )
            continue

        # The image lands on disk only once the case row is reserved, so a
        # lost race cannot leave an orphan file named after someone's case.
        image_path.write_bytes(validated.data)
        written_path = image_path
        break

    assert case is not None  # the loop either breaks with one or raises

    analysis = Analysis(
        organization_id=user.organization_id,
        case_pk=case.id,
        requested_by_user_id=user.id,
        state=AnalysisState.QUEUED,
    )
    session.add(analysis)
    session.flush()

    try:
        get_storage().put_file(
            object_key, written_path, content_type=validated.media_type
        )
    except StorageError as error:
        session.rollback()
        if written_path is not None:
            written_path.unlink(missing_ok=True)
        raise IntakeUnavailable(f"Хранилище HemoVault недоступно: {error}") from error

    audit.record(
        session,
        action=AuditAction.CASE_CREATED,
        entity_type="case",
        entity_id=case.case_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        actor_type=actor_type,
        payload={
            "sample_id": case.sample_id,
            "image_sha256": validated.sha256,
            "width_px": validated.width_px,
            "height_px": validated.height_px,
            "acquisition_device": passport["device_id"] if passport else None,
            "scan_id": passport["scan"]["scan_id"] if passport else None,
        },
        ip_address=ip_address,
    )
    audit.record(
        session,
        action=AuditAction.ANALYSIS_QUEUED,
        entity_type="analysis",
        entity_id=str(analysis.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        actor_type=actor_type,
        ip_address=ip_address,
    )

    _commit_and_queue(session, analysis.id)
    session.refresh(case)
    session.refresh(analysis)
    return case, analysis


def _commit_and_queue(session: Session, analysis_id: uuid.UUID) -> None:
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
        # not a reason to fail the operator's upload.
        logger.warning("Queue dispatch failed for analysis %s; row stays queued.", analysis_id)
