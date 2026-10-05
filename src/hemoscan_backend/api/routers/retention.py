"""Retention policy administration.

Deleting patient material is irreversible, so the endpoint defaults to a dry
run and requires an explicit confirmation to actually purge.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.enums import RetentionState
from ...db.models import Case, Organization, User
from ...schemas import PurgeResultOut, RetentionPolicyOut, SetRetentionRequest
from ...security import Permission
from ...services import retention
from ..deps import require

router = APIRouter(prefix="/api/retention", tags=["retention"])


def _counts(session: Session, organization: Organization) -> tuple[int, int, int]:
    active = session.execute(
        select(func.count()).select_from(
            select(Case)
            .where(
                Case.organization_id == organization.id,
                Case.retention_state == RetentionState.ACTIVE,
            )
            .subquery()
        )
    ).scalar_one()
    purged = session.execute(
        select(func.count()).select_from(
            select(Case)
            .where(
                Case.organization_id == organization.id,
                Case.retention_state == RetentionState.PURGED,
            )
            .subquery()
        )
    ).scalar_one()
    eligible = len(retention.eligible_cases(session, organization=organization))
    return int(active), int(purged), eligible


@router.get("", response_model=RetentionPolicyOut, summary="Current retention policy")
def get_policy(
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.RETENTION_MANAGE)),
) -> RetentionPolicyOut:
    organization = session.get(Organization, user.organization_id)
    active, purged, eligible = _counts(session, organization)
    return RetentionPolicyOut(
        tenant_id=organization.tenant_id,
        retention_days=organization.retention_days,
        active_cases=active,
        purged_cases=purged,
        eligible_for_purge=eligible,
    )


@router.put("", response_model=RetentionPolicyOut, summary="Set the retention window")
def set_policy(
    payload: SetRetentionRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.RETENTION_MANAGE)),
) -> RetentionPolicyOut:
    organization = session.get(Organization, user.organization_id)
    organization.retention_days = payload.retention_days
    session.commit()

    active, purged, eligible = _counts(session, organization)
    return RetentionPolicyOut(
        tenant_id=organization.tenant_id,
        retention_days=organization.retention_days,
        active_cases=active,
        purged_cases=purged,
        eligible_for_purge=eligible,
    )


@router.post(
    "/purge",
    response_model=PurgeResultOut,
    summary="Purge patient material from cases past the retention window",
)
def purge(
    request: Request,
    confirm: Annotated[
        bool,
        Query(description="Must be true to delete. Defaults to a dry run."),
    ] = False,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.RETENTION_MANAGE)),
) -> PurgeResultOut:
    organization = session.get(Organization, user.organization_id)
    report = retention.apply_retention(
        session,
        organization=organization,
        actor_id=str(user.id),
        dry_run=not confirm,
    )
    return PurgeResultOut(
        purged_case_ids=report.purged_case_ids,
        purged_objects=report.purged_objects,
        dry_run=report.dry_run,
    )
