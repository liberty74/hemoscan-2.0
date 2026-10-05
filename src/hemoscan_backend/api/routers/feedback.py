"""Active Learning queue.

Corrections arrive here automatically when a clinician submits a review. This
router lets a senior specialist validate them and lets an ML engineer export
the accepted ones — it does not, and must not, retrain anything.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.enums import AuditAction, FeedbackTargetTask, FeedbackValidationStatus
from ...db.models import (
    Case,
    CaseBundleRevision,
    FeedbackLabel,
    GoldenDatasetVersion,
    ModelCandidate,
    ModelCandidateEvent,
    User,
)
from ...schemas import (
    CreateGoldenDatasetRequest,
    FeedbackExportOut,
    FeedbackLabelOut,
    FeedbackListOut,
    GoldenDatasetVersionListOut,
    GoldenDatasetVersionOut,
    ModelCandidateListOut,
    ModelCandidateOut,
    RegisterModelCandidateRequest,
    TransitionModelCandidateRequest,
    ValidateFeedbackRequest,
)
from ...security import Permission, has_permission
from ...services import active_learning, audit
from ...storage import StorageError, get_storage
from ..deps import client_ip, require

router = APIRouter(prefix="/api/feedback", tags=["active-learning"])


def _feedback_out(session: Session, label: FeedbackLabel) -> FeedbackLabelOut:
    """Add exact evidence pointers without duplicating them in the inbox row."""

    prediction = label.model_prediction if isinstance(label.model_prediction, dict) else {}
    case = session.get(Case, label.case_pk)
    revision = session.execute(
        select(CaseBundleRevision).where(
            CaseBundleRevision.case_pk == label.case_pk,
            CaseBundleRevision.bundle_content_sha256 == label.bundle_content_sha256,
        )
    ).scalar_one_or_none()
    return FeedbackLabelOut.model_validate(label).model_copy(
        update={
            "source_case_id": case.case_id if case is not None else None,
            "bundle_revision": revision.revision if revision is not None else None,
            "crop_artifact_id": prediction.get("crop_artifact_id"),
            "canonical_type": prediction.get("canonical_type"),
            "canonical_bbox_xyxy": prediction.get("canonical_bbox_xyxy"),
        }
    )


@router.get("", response_model=FeedbackListOut, summary="Correction queue")
def list_feedback(
    validation_status: Annotated[FeedbackValidationStatus | None, Query()] = None,
    case_pk: Annotated[uuid.UUID | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.FEEDBACK_READ)),
) -> FeedbackListOut:
    statement = select(FeedbackLabel).where(
        FeedbackLabel.organization_id == user.organization_id
    )
    if validation_status is not None:
        statement = statement.where(FeedbackLabel.validation_status == validation_status)
    if case_pk is not None:
        statement = statement.where(FeedbackLabel.case_pk == case_pk)

    total = session.execute(
        select(func.count()).select_from(statement.subquery())
    ).scalar_one()
    pending = session.execute(
        select(func.count()).select_from(
            select(FeedbackLabel)
            .where(
                FeedbackLabel.organization_id == user.organization_id,
                FeedbackLabel.validation_status
                == FeedbackValidationStatus.PENDING_VALIDATION,
            )
            .subquery()
        )
    ).scalar_one()

    rows = (
        session.execute(
            statement.order_by(FeedbackLabel.created_at.desc()).limit(limit).offset(offset)
        )
        .scalars()
        .all()
    )
    return FeedbackListOut(
        items=[_feedback_out(session, row) for row in rows],
        total=int(total),
        pending_validation=int(pending),
    )


@router.post(
    "/{label_id}/validate",
    response_model=FeedbackLabelOut,
    summary="Senior validation of one correction",
)
def validate_feedback(
    label_id: uuid.UUID,
    payload: ValidateFeedbackRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.FEEDBACK_VALIDATE)),
) -> FeedbackLabelOut:
    try:
        active_learning.lock_organization(session, user.organization_id)
    except active_learning.ActiveLearningError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(error)
        ) from error
    label = session.execute(
        select(FeedbackLabel)
        .where(
            FeedbackLabel.id == label_id,
            FeedbackLabel.organization_id == user.organization_id,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if label is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Feedback label not found."
        )
    if payload.validation_status is FeedbackValidationStatus.PENDING_VALIDATION:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Validation must accept or reject the correction.",
        )
    if label.validation_status is not FeedbackValidationStatus.PENDING_VALIDATION:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "This correction has already been adjudicated and is immutable. "
                f"Current status: {label.validation_status.value}."
            ),
        )
    # Second-pair-of-eyes rule: the specialist who recorded the correction is
    # not the one who clears it for training.
    if label.reviewer_user_id == user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="A correction must be validated by a different specialist.",
        )
    if (
        payload.validation_status is FeedbackValidationStatus.REJECTED
        and not (payload.note or "").strip()
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A rejection requires a validation note.",
        )
    if payload.validation_status is FeedbackValidationStatus.ACCEPTED:
        try:
            active_learning.ensure_no_accepted_conflict(session, label)
        except active_learning.ActiveLearningError as error:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(error)
            ) from error

    label.validation_status = payload.validation_status
    label.validated_by_user_id = user.id
    label.validated_at = datetime.now(timezone.utc)
    label.validation_note = payload.note

    audit.record(
        session,
        action=AuditAction.FEEDBACK_VALIDATED,
        entity_type="feedback_label",
        entity_id=str(label.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "validation_status": payload.validation_status.value,
            "cell_id": label.cell_id,
            "target_task": (
                label.target_task.value if label.target_task is not None else None
            ),
            "original_reviewer": str(label.reviewer_user_id),
        },
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(label)
    return _feedback_out(session, label)


@router.get(
    "/export",
    response_model=FeedbackExportOut,
    summary="Export validated corrections as golden-dataset candidates",
)
def export_feedback(
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.FEEDBACK_EXPORT)),
) -> FeedbackExportOut:
    rows = (
        session.execute(
            select(FeedbackLabel)
            .where(
                FeedbackLabel.organization_id == user.organization_id,
                FeedbackLabel.validation_status == FeedbackValidationStatus.ACCEPTED,
            )
            .order_by(FeedbackLabel.validated_at)
        )
        .scalars()
        .all()
    )

    audit.record(
        session,
        action=AuditAction.FEEDBACK_EXPORTED,
        entity_type="feedback_label",
        entity_id="export",
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"label_count": len(rows)},
        ip_address=client_ip(request),
    )
    session.commit()

    return FeedbackExportOut(
        exported_at=datetime.now(timezone.utc),
        accepted_label_count=len(rows),
        labels=[_feedback_out(session, row) for row in rows],
    )


@router.get(
    "/datasets",
    response_model=GoldenDatasetVersionListOut,
    summary="List immutable Golden Dataset versions",
)
def list_golden_datasets(
    target_task: Annotated[FeedbackTargetTask | None, Query()] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.GOLDEN_DATASET_READ)),
) -> GoldenDatasetVersionListOut:
    statement = select(GoldenDatasetVersion).where(
        GoldenDatasetVersion.organization_id == user.organization_id
    )
    if target_task is not None:
        statement = statement.where(
            GoldenDatasetVersion.target_task == target_task
        )
    rows = (
        session.execute(
            statement.order_by(GoldenDatasetVersion.created_at.desc())
        )
        .scalars()
        .all()
    )
    return GoldenDatasetVersionListOut(
        items=[GoldenDatasetVersionOut.model_validate(row) for row in rows],
        total=len(rows),
    )


@router.post(
    "/datasets",
    response_model=GoldenDatasetVersionOut,
    status_code=status.HTTP_201_CREATED,
    summary="Seal a cumulative Golden Dataset version",
)
def seal_golden_dataset(
    payload: CreateGoldenDatasetRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.GOLDEN_DATASET_SEAL)),
) -> GoldenDatasetVersionOut:
    try:
        version = active_learning.create_golden_dataset_version(
            session,
            organization_id=user.organization_id,
            created_by_user_id=user.id,
            target_task=payload.target_task,
            data_use_basis=payload.data_use_basis,
            license_reference=payload.license_reference,
            deidentified_attested=payload.deidentified_attested,
            data_use_attested=payload.data_use_attested,
            note=payload.note,
            storage=get_storage(),
        )
    except active_learning.ActiveLearningError as error:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(error)
        ) from error
    except StorageError as error:
        session.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"HemoVault could not seal the Golden Dataset: {error}",
        ) from error

    audit.record(
        session,
        action=AuditAction.GOLDEN_DATASET_SEALED,
        entity_type="golden_dataset_version",
        entity_id=version.dataset_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "target_task": version.target_task.value,
            "version_number": version.version_number,
            "item_count": version.item_count,
            "manifest_sha256": version.manifest_sha256,
        },
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(version)
    return GoldenDatasetVersionOut.model_validate(version)


def _load_dataset_version(
    session: Session, user: User, version_id: uuid.UUID
) -> GoldenDatasetVersion:
    version = session.get(GoldenDatasetVersion, version_id)
    if version is None or version.organization_id != user.organization_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Golden Dataset version not found.",
        )
    return version


@router.get(
    "/datasets/{version_id}/manifest.json",
    summary="Download one sealed Golden Dataset manifest",
)
def download_golden_manifest(
    version_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.GOLDEN_DATASET_EXPORT)),
) -> Response:
    version = _load_dataset_version(session, user, version_id)
    payload = active_learning._canonical_json(version.manifest_json)
    audit.record(
        session,
        action=AuditAction.GOLDEN_DATASET_EXPORTED,
        entity_type="golden_dataset_version",
        entity_id=version.dataset_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"format": "manifest.json", "manifest_sha256": version.manifest_sha256},
        ip_address=client_ip(request),
    )
    session.commit()
    return Response(
        content=payload,
        media_type="application/json",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{version.dataset_id}_manifest.json"'
            ),
            "X-HemoScan-Manifest-SHA256": version.manifest_sha256,
        },
    )


@router.get(
    "/datasets/{version_id}/package.zip",
    summary="Download one sealed Golden Dataset package",
)
def download_golden_package(
    version_id: uuid.UUID,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.GOLDEN_DATASET_EXPORT)),
) -> Response:
    version = _load_dataset_version(session, user, version_id)
    try:
        payload = active_learning.build_golden_dataset_package(
            session, version=version, storage=get_storage()
        )
    except active_learning.ActiveLearningError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(error)
        ) from error
    audit.record(
        session,
        action=AuditAction.GOLDEN_DATASET_EXPORTED,
        entity_type="golden_dataset_version",
        entity_id=version.dataset_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "format": "package.zip",
            "manifest_sha256": version.manifest_sha256,
            "package_sha256": active_learning._sha256(payload),
        },
        ip_address=client_ip(request),
    )
    session.commit()
    return Response(
        content=payload,
        media_type="application/zip",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{version.dataset_id}.zip"'
            ),
            "X-HemoScan-Manifest-SHA256": version.manifest_sha256,
        },
    )


@router.get(
    "/candidates",
    response_model=ModelCandidateListOut,
    summary="List isolated challenger/shadow candidates",
)
def list_model_candidates(
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.MODEL_CANDIDATE_READ)),
) -> ModelCandidateListOut:
    rows = (
        session.execute(
            select(ModelCandidate)
            .where(ModelCandidate.organization_id == user.organization_id)
            .order_by(ModelCandidate.created_at.desc())
        )
        .scalars()
        .all()
    )
    return ModelCandidateListOut(
        items=[ModelCandidateOut.model_validate(row) for row in rows],
        total=len(rows),
    )


@router.post(
    "/candidates",
    response_model=ModelCandidateOut,
    status_code=status.HTTP_201_CREATED,
    summary="Register an offline-trained challenger",
)
def register_model_candidate(
    payload: RegisterModelCandidateRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.MODEL_CANDIDATE_MANAGE)),
) -> ModelCandidateOut:
    try:
        active_learning.lock_organization(session, user.organization_id)
    except active_learning.ActiveLearningError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(error)
        ) from error
    dataset = _load_dataset_version(session, user, payload.dataset_version_id)
    try:
        base_contract = active_learning.validate_candidate_registration(
            target_task=dataset.target_task,
            model_id=payload.model_id,
            candidate_version=payload.candidate_version,
            framework=payload.framework,
            stack=payload.stack,
            checkpoint_sha256=payload.checkpoint_sha256,
            training_config_sha256=payload.training_config_sha256,
            locked_test_set_sha256=payload.locked_test_set_sha256,
            golden_manifest_sha256=dataset.manifest_sha256,
            training_metrics=payload.training_metrics,
            independent_test_metrics=payload.independent_test_metrics,
        )
    except active_learning.ActiveLearningError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    base_model = base_contract["model"]
    candidate = ModelCandidate(
        organization_id=user.organization_id,
        candidate_id=f"MC-{uuid.uuid4().hex[:12].upper()}",
        model_id=payload.model_id,
        base_model_version=str(base_model["version"]),
        base_checkpoint_sha256=str(base_model["checkpoint_sha256"]),
        base_registry_sha256=str(base_contract["registry_sha256"]),
        candidate_version=payload.candidate_version,
        framework=payload.framework,
        stack=payload.stack,
        dataset_version_pk=dataset.id,
        checkpoint_sha256=payload.checkpoint_sha256,
        training_config_sha256=payload.training_config_sha256,
        locked_test_set_sha256=payload.locked_test_set_sha256,
        training_metrics=payload.training_metrics,
        independent_test_metrics=payload.independent_test_metrics,
        note=payload.note,
        created_by_user_id=user.id,
        status_updated_by_user_id=user.id,
    )
    session.add(candidate)
    session.flush()
    session.add(
        ModelCandidateEvent(
            organization_id=user.organization_id,
            candidate_pk=candidate.id,
            from_status=None,
            to_status=candidate.status,
            evidence={
                "dataset_manifest_sha256": dataset.manifest_sha256,
                "base_model_version": candidate.base_model_version,
                "base_checkpoint_sha256": candidate.base_checkpoint_sha256,
                "base_registry_sha256": candidate.base_registry_sha256,
                "checkpoint_sha256": candidate.checkpoint_sha256,
                "training_config_sha256": candidate.training_config_sha256,
                "locked_test_set_sha256": candidate.locked_test_set_sha256,
            },
            note=payload.note or "Offline challenger registered.",
            actor_user_id=user.id,
        )
    )
    audit.record(
        session,
        action=AuditAction.MODEL_CANDIDATE_REGISTERED,
        entity_type="model_candidate",
        entity_id=candidate.candidate_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "model_id": candidate.model_id,
            "candidate_version": candidate.candidate_version,
            "dataset_id": dataset.dataset_id,
        },
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(candidate)
    return ModelCandidateOut.model_validate(candidate)


@router.post(
    "/candidates/{candidate_id}/transition",
    response_model=ModelCandidateOut,
    summary="Record one governed challenger lifecycle transition",
)
def transition_model_candidate(
    candidate_id: uuid.UUID,
    payload: TransitionModelCandidateRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.MODEL_CANDIDATE_MANAGE)),
) -> ModelCandidateOut:
    try:
        active_learning.lock_organization(session, user.organization_id)
    except active_learning.ActiveLearningError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(error)
        ) from error
    candidate = session.execute(
        select(ModelCandidate)
        .where(
            ModelCandidate.id == candidate_id,
            ModelCandidate.organization_id == user.organization_id,
        )
        .with_for_update()
    ).scalar_one_or_none()
    if candidate is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model candidate not found.",
        )
    if (
        payload.to_status.value == "release_approved"
        and not has_permission(user.role, Permission.MODEL_RELEASE_APPROVE)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only a laboratory director may approve a controlled release.",
        )
    previous = candidate.status
    try:
        active_learning.transition_model_candidate(
            session,
            candidate=candidate,
            to_status=payload.to_status,
            actor_user_id=user.id,
            evidence=payload.evidence,
            note=payload.note,
        )
    except active_learning.ActiveLearningError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(error)
        ) from error
    audit.record(
        session,
        action=AuditAction.MODEL_CANDIDATE_TRANSITIONED,
        entity_type="model_candidate",
        entity_id=candidate.candidate_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "from_status": previous.value,
            "to_status": candidate.status.value,
            "evidence": payload.evidence,
        },
        ip_address=client_ip(request),
    )
    session.commit()
    session.refresh(candidate)
    return ModelCandidateOut.model_validate(candidate)
