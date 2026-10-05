"""Run and read the virtual council.

Running one costs money and calls an external provider, so it is a separate
permission from reading the result and is never triggered automatically by
opening a case.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...config import get_settings
from ...council import CouncilUnavailable, run_council
from ...council import ask as ask_mod
from ...council.client import CouncilClient
from ...db.base import get_session
from ...db.enums import ActorType, AuditAction, CouncilStatus
from ...db.models import Case, CaseBundleRevision, CouncilRun, PriorStudy, User
from ...schemas import AskRequest, AskAnswerOut, CouncilRunOut
from ...security import Permission, can_read_every_case
from ...services import audit
from ..deps import client_ip, require

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/cases", tags=["council"])


def _missing_keys_detail(settings) -> str:
    """Name the keys actually missing for the configured providers.

    A message that always blames one vendor sends the reader to the wrong
    console when the other tier is the one unconfigured. Derived from the
    naming convention rather than a lookup table — the one time it was a table,
    a newly added provider surfaced here as the bare word "google".
    """
    if settings.deployment_mode == "production" and not settings.council_production_enabled:
        return (
            "Виртуальный консилиум отключён администратором для этого развёртывания. "
            "Остальная система работает без него."
        )
    missing = sorted(
        {
            f"HEMOSCAN_{provider.upper()}_API_KEY"
            for provider in settings.council_tier_providers
            if not settings.council_provider_ready(provider)
        }
    )
    return (
        "Виртуальный консилиум не настроен: не задан "
        + ", ".join(missing)
        + ". Остальная система работает без него."
    )


def _load_case(session: Session, user: User, case_id: str) -> Case:
    query = select(Case).where(
        Case.organization_id == user.organization_id, Case.case_id == case_id
    )
    if not can_read_every_case(user.role):
        query = query.where(Case.created_by_user_id == user.id)
    case = session.execute(query).scalar_one_or_none()
    if case is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Кейс не найден.")
    return case


def _latest_bundle(session: Session, case: Case) -> CaseBundleRevision:
    revision = session.execute(
        select(CaseBundleRevision)
        .where(CaseBundleRevision.case_pk == case.id)
        .order_by(CaseBundleRevision.revision.desc())
    ).scalars().first()
    if revision is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "По кейсу нет опубликованного Case Bundle. Консилиум читает "
                "запечатанные доказательства и без них не запускается."
            ),
        )
    return revision


def _to_out(run: CouncilRun, current_sha: str) -> CouncilRunOut:
    return CouncilRunOut(
        id=run.id,
        case_pk=run.case_pk,
        bundle_sha256=run.bundle_sha256,
        model=run.model,
        status=run.status,
        result=run.result,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        error_message=run.error_message,
        created_at=run.created_at,
        # An opinion about a superseded bundle is not wrong, but it is no
        # longer about the evidence on screen — the caller must be able to see
        # that without comparing hashes by eye.
        stale=run.bundle_sha256 != current_sha,
    )


@router.get(
    "/{case_id}/council",
    response_model=list[CouncilRunOut],
    summary="Council runs recorded for this case, newest first",
)
def list_council_runs(
    case_id: str,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.COUNCIL_READ)),
) -> list[CouncilRunOut]:
    case = _load_case(session, user, case_id)
    current = session.execute(
        select(CaseBundleRevision.bundle_content_sha256)
        .where(CaseBundleRevision.case_pk == case.id)
        .order_by(CaseBundleRevision.revision.desc())
    ).scalars().first() or ""

    runs = (
        session.execute(
            select(CouncilRun)
            .where(CouncilRun.case_pk == case.id)
            .order_by(CouncilRun.created_at.desc())
        )
        .scalars()
        .all()
    )
    return [_to_out(run, current) for run in runs]


@router.post(
    "/{case_id}/council",
    response_model=CouncilRunOut,
    status_code=status.HTTP_201_CREATED,
    summary="Run the virtual council over this case's sealed bundle",
)
def create_council_run(
    case_id: str,
    request: Request,
    force: Annotated[bool, Query(description="Run again even if a run for this exact bundle exists.")] = False,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.COUNCIL_RUN)),
) -> CouncilRunOut:
    settings = get_settings()
    if not settings.council_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_missing_keys_detail(settings),
        )

    case = _load_case(session, user, case_id)
    revision = _latest_bundle(session, case)

    # The same bundle produces the same evidence, so a second run buys a
    # differently-worded opinion at full price. Re-running is allowed, but it
    # has to be asked for.
    if not force:
        existing = session.execute(
            select(CouncilRun)
            .where(
                CouncilRun.case_pk == case.id,
                CouncilRun.bundle_sha256 == revision.bundle_content_sha256,
                CouncilRun.status == CouncilStatus.COMPLETED,
            )
            .order_by(CouncilRun.created_at.desc())
        ).scalars().first()
        if existing is not None:
            return _to_out(existing, revision.bundle_content_sha256)

    history = _patient_history(session, case)

    try:
        result = run_council(revision.bundle_json, history=history)
    except CouncilUnavailable as error:  # pragma: no cover - runner catches these
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error

    run = CouncilRun(
        organization_id=user.organization_id,
        case_pk=case.id,
        requested_by_user_id=user.id,
        bundle_sha256=result.bundle_sha256 or revision.bundle_content_sha256,
        # `council_model` became three tiers; the runner already composes the
        # label from all of them, and this fallback outlived the field it named.
        model=result.model or settings.council_critical_model,
        status=CouncilStatus(result.status),
        result=result.as_dict(),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        error_message=result.error,
    )
    session.add(run)
    session.flush()

    audit.record(
        session,
        action=(
            AuditAction.COUNCIL_BLOCKED
            if result.status == "blocked"
            else AuditAction.COUNCIL_RUN
        ),
        entity_type="case",
        entity_id=case.case_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        actor_type=ActorType.USER,
        ip_address=client_ip(request),
        payload={
            "council_run_id": str(run.id),
            "bundle_sha256": run.bundle_sha256,
            "model": run.model,
            "status": run.status.value,
            "agents": result.plan.get("plan"),
            "input_tokens": run.input_tokens,
            "output_tokens": run.output_tokens,
        },
    )
    session.commit()
    session.refresh(run)

    if result.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=result.error or "Консилиум не удалось выполнить.",
        )

    return _to_out(run, revision.bundle_content_sha256)


def _patient_history(session: Session, case: Case) -> list[dict]:
    """Everything measured for this patient before, oldest first.

    Two sources, and the History Agent is told which is which. Earlier cases
    carry a consensus status because a smear was examined; results imported
    from CSV (Stage 8) carry measured values and nothing else. Presenting an
    imported blood count as though HemoScan had analysed it would let the agent
    describe a trend in examinations that never took place.
    """
    rows = (
        session.execute(
            select(Case)
            .where(
                Case.organization_id == case.organization_id,
                Case.patient_id == case.patient_id,
                Case.id != case.id,
            )
            .order_by(Case.created_at)
        )
        .scalars()
        .all()
    )
    history: list[dict] = [
        {
            "case_id": prior.case_id,
            "kind": "case",
            "at": prior.created_at,
            "status": prior.consensus_status.value if prior.consensus_status else None,
            "hb": prior.cbc_hb,
            "mcv": prior.cbc_mcv,
            "wbc": prior.cbc_wbc,
            "plt": prior.cbc_plt,
            "oval_pct": None,
            "all_like": None,
        }
        for prior in rows
    ]

    history += [
        {
            "case_id": None,
            "kind": "prior_study",
            "at": study.collected_at,
            # No smear, so no colour. The fact sheet renders this as "не
            # измерено" rather than inventing a status.
            "status": None,
            "hb": study.cbc_hb,
            "mcv": study.cbc_mcv,
            "wbc": study.cbc_wbc,
            "plt": study.cbc_plt,
            "oval_pct": None,
            "all_like": None,
            "source": study.source or None,
        }
        for study in session.execute(
            select(PriorStudy)
            .where(PriorStudy.patient_id == case.patient_id)
            .order_by(PriorStudy.collected_at)
        )
        .scalars()
        .all()
    ]

    history.sort(key=lambda point: point["at"])
    return history


@router.post(
    "/{case_id}/ask",
    response_model=AskAnswerOut,
    summary="Ask one question about this case's sealed bundle",
)
def ask_your_smear(
    case_id: str,
    payload: AskRequest,
    request: Request,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.COUNCIL_RUN)),
) -> AskAnswerOut:
    """One question, answered only from the fact table.

    Gated on COUNCIL_RUN rather than COUNCIL_READ: this calls an external
    provider and spends money, which is a different act from reading an
    opinion someone else already paid for.
    """
    settings = get_settings()
    if not settings.council_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_missing_keys_detail(settings),
        )

    case = _load_case(session, user, case_id)
    revision = _latest_bundle(session, case)

    try:
        answer = ask_mod.ask(
            CouncilClient(),
            revision.bundle_json,
            payload.question,
            history=_patient_history(session, case),
            previous=[turn.model_dump() for turn in payload.previous],
        )
    except CouncilUnavailable as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error

    # Every question asked of a patient's evidence is recorded, including the
    # ones that were refused — an unlogged query against clinical data is
    # exactly what an auditor needs to not exist.
    audit.record(
        session,
        action=(
            AuditAction.COUNCIL_BLOCKED if answer.blocked else AuditAction.COUNCIL_RUN
        ),
        entity_type="case",
        entity_id=case.case_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        actor_type=ActorType.USER,
        ip_address=client_ip(request),
        payload={
            "kind": "ask",
            "question": payload.question,
            "bundle_sha256": revision.bundle_content_sha256,
            "model": answer.model,
            "blocked": answer.blocked,
            "answerable": answer.answerable,
            "input_tokens": answer.input_tokens,
            "output_tokens": answer.output_tokens,
        },
    )
    session.commit()

    return AskAnswerOut(**answer.as_dict())
