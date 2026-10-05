"""Alerts and tasks derived from a sealed consensus result.

Everything here is a *consequence* of what the Consensus Engine decided, never
an input to it. Alerts are raised by the worker from the sealed bundle; the
API can only acknowledge and resolve them.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy.orm import Session

from ..db.enums import (
    ActorType,
    AlertSeverity,
    AlertStatus,
    AuditAction,
    ConsensusStatus,
    TaskPriority,
    TaskStatus,
    TaskType,
)
from ..db.models import Alert, Task
from . import audit

# How long the laboratory has before a task is overdue. A critical ALL-like
# signal is a same-shift obligation; the rest can wait for the working day.
CRITICAL_REVIEW_DUE = timedelta(hours=4)
STANDARD_REVIEW_DUE = timedelta(hours=48)


def _red_alert_message(evidence: dict[str, Any]) -> str:
    # Wording is bound by the Claims Matrix (intended_use.md §11.3): a model
    # signal, never a diagnosis.
    reasons = evidence.get("reason_codes") or []
    if "TB_LEUKEMIA_RED_GATE" in reasons or evidence.get("all_like_count"):
        return (
            "Critical ALL-like model signal. Priority manual morphological "
            "review required. No automatic diagnosis is formed."
        )
    return (
        "Critical model signal from the deterministic Consensus Engine. "
        "Priority manual review required."
    )


def raise_alerts_for_analysis(
    session: Session,
    *,
    organization_id: uuid.UUID,
    case_pk: uuid.UUID,
    case_id: str,
    analysis_pk: uuid.UUID,
    consensus: ConsensusStatus,
    twin_report: dict[str, Any],
    actor_id: str,
) -> list[Alert]:
    """Create the alerts and tasks one completed analysis warrants.

    Green raises nothing: the case still needs human interpretation, but it
    does not need an alarm. Yellow and Red both open a task, because both
    require manual review under intended_use.md §9.
    """

    if consensus is ConsensusStatus.GREEN:
        return []

    disagreements = twin_report.get("disagreements") or []
    fusion = twin_report.get("fusion") or {}
    module_consensus = twin_report.get("module_consensus") or {}
    leukemia = module_consensus.get("leukemia") or {}

    evidence = {
        "reason_codes": sorted(
            {str(item.get("code")) for item in disagreements if isinstance(item, dict)}
        ),
        "decision_quality": fusion.get("decision_quality"),
        "technical_agreement": fusion.get("technical_agreement"),
        "all_like_count": leukemia.get("all_like_safety_union_count"),
        "disagreement_count": len(disagreements),
    }

    if consensus is ConsensusStatus.RED:
        severity = AlertSeverity.CRITICAL
        code = "CONSENSUS_RED"
        message = _red_alert_message(evidence)
        task_type = TaskType.CRITICAL_REVIEW
        priority = TaskPriority.URGENT
        due = datetime.now(timezone.utc) + CRITICAL_REVIEW_DUE
        title = f"Critical review required — {case_id}"
    elif consensus is ConsensusStatus.NO_RESULT:
        severity = AlertSeverity.CRITICAL
        code = "CONSENSUS_NO_RESULT"
        message = (
            "Both inference brains failed to produce a usable result. "
            "The smear must be re-analysed or re-acquired."
        )
        task_type = TaskType.REPEAT_SMEAR
        priority = TaskPriority.URGENT
        due = datetime.now(timezone.utc) + CRITICAL_REVIEW_DUE
        title = f"Analysis failed — {case_id}"
    else:
        severity = AlertSeverity.WARNING
        code = "CONSENSUS_YELLOW"
        message = (
            "Model signal or technical disagreement below the critical "
            "threshold. Manual review required before the case is closed."
        )
        task_type = TaskType.MANUAL_REVIEW
        priority = TaskPriority.NORMAL
        due = datetime.now(timezone.utc) + STANDARD_REVIEW_DUE
        title = f"Manual review — {case_id}"

    alert = Alert(
        organization_id=organization_id,
        case_pk=case_pk,
        analysis_pk=analysis_pk,
        severity=severity,
        code=code,
        message=message,
        consensus_status=consensus,
        evidence=evidence,
        status=AlertStatus.OPEN,
    )
    session.add(alert)
    session.flush()

    task = Task(
        organization_id=organization_id,
        case_pk=case_pk,
        alert_pk=alert.id,
        task_type=task_type,
        priority=priority,
        status=TaskStatus.OPEN,
        title=title,
        detail=message,
        # Left unassigned: the system does not know who is on shift, and
        # guessing an owner is worse than a visible shared queue.
        assigned_to_user_id=None,
        created_by=actor_id,
        due_at=due,
    )
    session.add(task)
    session.flush()

    audit.record(
        session,
        action=AuditAction.ALERT_RAISED,
        entity_type="alert",
        entity_id=str(alert.id),
        organization_id=organization_id,
        actor_id=actor_id,
        actor_type=ActorType.SERVICE,
        payload={
            "case_id": case_id,
            "severity": severity.value,
            "code": code,
            "consensus_status": consensus.value,
        },
    )
    audit.record(
        session,
        action=AuditAction.TASK_CREATED,
        entity_type="task",
        entity_id=str(task.id),
        organization_id=organization_id,
        actor_id=actor_id,
        actor_type=ActorType.SERVICE,
        payload={"case_id": case_id, "task_type": task_type.value, "priority": priority.value},
    )
    return [alert]
