"""Human review submission.

This is the only place where a clinician's judgement enters the record, and it
is deliberately narrow:

* a review is appended, never edited or deleted;
* it snapshots the consensus colour and bundle hash it was written against;
* it cannot change that colour — `Case.consensus_status` is not writable here;
* a `Red` case cannot be closed by anyone who is not a clinician, and never
  without an explicit decision (intended_use.md §8.1).
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.enums import (
    AlertStatus,
    AnalysisState,
    AuditAction,
    CaseLifecycle,
    ConsensusStatus,
    FeedbackValidationStatus,
    ReviewDecision,
    TaskStatus,
)
from ...db.models import Alert, Analysis, Case, FeedbackLabel, HumanReview, Task, User
from ...schemas import ReviewOut, SubmitReviewRequest
from ...security import Permission, has_permission
from ...services import active_learning, audit, bundles
from ..deps import client_ip, require
from .cases import _load_case

router = APIRouter(prefix="/api/cases", tags=["reviews"])

# Dismissing a critical model signal is a clinical act. Only these outcomes
# may close a Red case, and only a clinician may record them.
_RED_CLOSING_DECISIONS = frozenset(
    {
        ReviewDecision.CONFIRMED_FOR_FURTHER_REVIEW,
        ReviewDecision.NOT_CONFIRMED,
        ReviewDecision.INSUFFICIENT_MATERIAL,
    }
)


@router.post(
    "/{case_id}/reviews",
    response_model=ReviewOut,
    status_code=status.HTTP_201_CREATED,
    summary="Append a human review to a case",
)
def submit_review(
    case_id: str,
    payload: SubmitReviewRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.REVIEW_SUBMIT)),
) -> ReviewOut:
    case = _load_case(session, user, case_id)

    analysis = session.get(Analysis, payload.analysis_id)
    if analysis is None or analysis.case_pk != case.id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis does not belong to this case.",
        )
    if analysis.state is not AnalysisState.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Only a completed analysis can be reviewed; this one is "
                f"'{analysis.state.value}'."
            ),
        )

    try:
        revision = bundles.latest_revision(session, case_pk=case.id)
    except bundles.BundleNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A review requires a published Case Bundle to point at.",
        ) from error

    consensus = revision.consensus_status

    if payload.close_case:
        if consensus is ConsensusStatus.RED and payload.decision not in _RED_CLOSING_DECISIONS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "A Red case requires an explicit decision: "
                    + ", ".join(sorted(item.value for item in _RED_CLOSING_DECISIONS))
                ),
            )
        if not has_permission(user.role, Permission.CASE_CLOSE):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role.value}' cannot close a case.",
            )

    if payload.cell_corrections:
        # Serializes the task/cell duplicate check below. The lock is held
        # only for this database transaction and never touches inference.
        try:
            active_learning.lock_organization(session, user.organization_id)
        except active_learning.ActiveLearningError as error:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=str(error)
            ) from error

    review = HumanReview(
        organization_id=user.organization_id,
        case_pk=case.id,
        analysis_pk=analysis.id,
        reviewer_user_id=user.id,
        reviewer_role=user.role,
        decision=payload.decision,
        reason_code=payload.reason_code,
        comment=payload.comment,
        reviewed_cell_ids=payload.reviewed_cell_ids,
        cell_corrections=(
            [item.model_dump(mode="json") for item in payload.cell_corrections]
            if payload.cell_corrections
            else None
        ),
        # Snapshot, so a later re-analysis cannot make this signed review look
        # like it addressed a different result.
        consensus_status_at_review=consensus,
        bundle_content_sha256=revision.bundle_content_sha256,
    )
    session.add(review)

    # Only the lifecycle moves. `case.consensus_status` is intentionally left
    # untouched: the Consensus Engine owns that value for the life of the case.
    if payload.close_case:
        case.lifecycle_status = CaseLifecycle.CLOSED
        case.closed_at = datetime.now(timezone.utc)
    else:
        case.lifecycle_status = CaseLifecycle.UNDER_REVIEW

    session.flush()

    # Per-cell corrections become Active Learning candidates. They are queued
    # for senior validation, never applied to a model (intended_use.md §13).
    cell_lookup = {
        str(cell.get("cell_id")): cell
        for cell in revision.bundle_json.get("cells_analysis", [])
        if isinstance(cell, dict)
    }
    feedback_rows: list[FeedbackLabel] = []
    request_keys: set[tuple[str, str]] = set()
    for correction in payload.cell_corrections or []:
        cell = cell_lookup.get(correction.cell_id)
        if cell is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Cell {correction.cell_id!r} does not exist in the sealed "
                    "Case Bundle being reviewed."
                ),
            )
        key = (correction.cell_id, correction.target_task.value)
        if key in request_keys:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    f"Only one correction per cell/task is allowed in a review: "
                    f"{correction.cell_id!r}, {correction.target_task.value!r}."
                ),
            )
        request_keys.add(key)

        try:
            corrected_class = active_learning.normalize_and_validate_correction(
                cell=cell,
                task=correction.target_task,
                reason_code=correction.reason_code,
                corrected_class=correction.corrected_class,
            )
        except active_learning.ActiveLearningError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(error),
            ) from error

        existing = (
            session.query(FeedbackLabel)
            .filter(
                FeedbackLabel.organization_id == user.organization_id,
                FeedbackLabel.bundle_content_sha256
                == revision.bundle_content_sha256,
                FeedbackLabel.cell_id == correction.cell_id,
                FeedbackLabel.target_task == correction.target_task,
                FeedbackLabel.validation_status.in_(
                    [
                        FeedbackValidationStatus.PENDING_VALIDATION,
                        FeedbackValidationStatus.ACCEPTED,
                    ]
                ),
            )
            .first()
        )
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "An active correction already exists for this cell and "
                    f"task ({existing.id})."
                ),
            )

        feedback = FeedbackLabel(
            organization_id=user.organization_id,
            case_pk=case.id,
            analysis_pk=analysis.id,
            review_pk=review.id,
            cell_id=correction.cell_id,
            target_task=correction.target_task,
            reason_code=correction.reason_code,
            corrected_class=corrected_class,
            comment=correction.comment,
            model_prediction=cell,
            bundle_content_sha256=revision.bundle_content_sha256,
            reviewer_user_id=user.id,
            reviewer_role=user.role,
        )
        session.add(feedback)
        feedback_rows.append(feedback)
    session.flush()
    for feedback in feedback_rows:
        audit.record(
            session,
            action=AuditAction.FEEDBACK_RECORDED,
            entity_type="feedback_label",
            entity_id=str(feedback.id),
            organization_id=user.organization_id,
            actor_id=str(user.id),
            payload={
                "case_id": case.case_id,
                "cell_id": feedback.cell_id,
                "target_task": (
                    feedback.target_task.value if feedback.target_task else None
                ),
                "bundle_content_sha256": feedback.bundle_content_sha256,
            },
            ip_address=client_ip(request),
        )

    # Closing a case resolves its open alerts and tasks, but only with a
    # pointer to the review that justified it.
    if payload.close_case:
        now = datetime.now(timezone.utc)
        open_alerts = (
            session.query(Alert)
            .filter(
                Alert.case_pk == case.id,
                Alert.status != AlertStatus.RESOLVED,
            )
            .all()
        )
        for alert in open_alerts:
            alert.status = AlertStatus.RESOLVED
            alert.resolved_by_user_id = user.id
            alert.resolved_at = now
            alert.resolving_review_pk = review.id
            audit.record(
                session,
                action=AuditAction.ALERT_RESOLVED,
                entity_type="alert",
                entity_id=str(alert.id),
                organization_id=user.organization_id,
                actor_id=str(user.id),
                payload={"review_id": str(review.id), "decision": payload.decision.value},
                ip_address=client_ip(request),
            )

        open_tasks = (
            session.query(Task)
            .filter(
                Task.case_pk == case.id,
                Task.status.in_([TaskStatus.OPEN, TaskStatus.IN_PROGRESS]),
            )
            .all()
        )
        for task in open_tasks:
            task.status = TaskStatus.DONE
            task.completed_at = now
            task.completed_by_user_id = user.id
            audit.record(
                session,
                action=AuditAction.TASK_COMPLETED,
                entity_type="task",
                entity_id=str(task.id),
                organization_id=user.organization_id,
                actor_id=str(user.id),
                payload={"review_id": str(review.id)},
                ip_address=client_ip(request),
            )

    audit.record(
        session,
        action=AuditAction.REVIEW_SUBMITTED,
        entity_type="human_review",
        entity_id=str(review.id),
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={
            "case_id": case.case_id,
            "analysis_id": str(analysis.id),
            "decision": payload.decision.value,
            "reason_code": payload.reason_code.value,
            "consensus_status_at_review": consensus.value,
            "bundle_content_sha256": revision.bundle_content_sha256,
            "corrected_cell_count": len(payload.cell_corrections or []),
        },
        ip_address=client_ip(request),
    )
    if payload.close_case:
        audit.record(
            session,
            action=AuditAction.CASE_CLOSED,
            entity_type="case",
            entity_id=case.case_id,
            organization_id=user.organization_id,
            actor_id=str(user.id),
            payload={"closing_review_id": str(review.id)},
            ip_address=client_ip(request),
        )

    session.commit()
    session.refresh(review)
    return ReviewOut.model_validate(review)
