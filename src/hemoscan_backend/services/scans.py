"""Multi-field scans: one slide, many field cases (PRODUCT_PLAN.md §2, §6).

A field is uploaded through exactly the same intake as any smear and becomes
an ordinary Case — its own Twin Brain run, sealed Case Bundle, alerts, review
and audit. Nothing about the single-image contract changes.

The scan groups those cases. Its status and pooled numbers are computed from
the fields' sealed results every time they are read, by these rules:

* **Red if any field is Red** — at once, even while other fields are still
  being analysed. The safety union of the Consensus Engine, one level up: no
  field can veto another.
* While a field is still analysing (and nothing is Red) the scan has no final
  status, only the provisional worst so far.
* A field whose analysis failed or gave No Result makes the scan at least
  Yellow — a missing field is never silently dropped into a Green.
* No Result only when no field produced a result. Green only when every field
  is Green.
* Until the scan is closed more fields may come, so the status is marked
  provisional.

White cells are pooled across the fields' strict-consensus formulas and the
Precision Engine's Wilson intervals are recomputed on the pooled counts: this
is what the plan means by precision over the whole smear.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.enums import ActorType, AuditAction, CaseLifecycle, ConsensusStatus
from ..db.models import Case, CaseBundleRevision, Scan, User
from . import audit, identifiers, intake

SCAN_ID = re.compile(r"^SCAN-[A-Z0-9-]{1,59}$")
SEVERITY = {"Green": 0, "Yellow": 1, "Red": 2}
PENDING = {CaseLifecycle.CREATED, CaseLifecycle.ANALYZING}


class ScanError(ValueError):
    """The request does not fit the scan (closed, duplicate field, wrong ID)."""


@dataclass(frozen=True)
class FieldState:
    field_index: int
    case_id: str
    lifecycle: str
    status: str | None                     # consensus colour, None while analysing or failed
    wbc_formula: dict | None = None         # consensus_summary.wbc_formula of the sealed bundle
    cell_counts: dict | None = None         # quality_summary.cell_counts
    stage_xyz: list[int] | None = None

    @property
    def pending(self) -> bool:
        return self.lifecycle in {lc.value for lc in PENDING}

    @property
    def failed(self) -> bool:
        return self.lifecycle == CaseLifecycle.FAILED.value or self.status == ConsensusStatus.NO_RESULT.value


@dataclass
class ScanVerdict:
    status: str | None
    final: bool
    provisional: str | None
    reasons: list[str] = field(default_factory=list)


def verdict(fields: list[FieldState], *, closed: bool) -> ScanVerdict:
    """The scan's status from its fields' sealed statuses (rules in the module docstring)."""

    if not fields:
        return ScanVerdict(None, False, None, ["Полей пока нет."])
    reds = [f for f in fields if f.status == "Red"]
    pending = [f for f in fields if f.pending]
    failed = [f for f in fields if f.failed]
    done = [f for f in fields if f.status in SEVERITY]
    worst_done = max((f.status for f in done), key=SEVERITY.__getitem__, default=None)
    reasons: list[str] = []

    if reds:
        reasons.append("Red в полях " + ", ".join(f"{f.field_index} ({f.case_id})" for f in reds) +
                       ": критический сигнал любого поля сохраняется для всего скана.")
        return ScanVerdict("Red", closed and not pending, "Red", reasons)
    if pending:
        reasons.append(f"Ещё анализируются поля: {', '.join(str(f.field_index) for f in pending)}.")
        return ScanVerdict(None, False, worst_done, reasons)
    if len(failed) == len(fields):
        reasons.append("Ни одно поле не дало результата.")
        return ScanVerdict("NoResult", closed, "NoResult", reasons)
    if failed:
        reasons.append("Без результата поля " + ", ".join(str(f.field_index) for f in failed) +
                       ": скан не может быть Green, пока их нет.")
    yellow = [f for f in fields if f.status == "Yellow"]
    if yellow:
        reasons.append("Yellow в полях " + ", ".join(str(f.field_index) for f in yellow) + ".")
    status = "Yellow" if (failed or yellow) else "Green"
    if status == "Green":
        reasons.append("Все поля Green.")
    if not closed:
        reasons.append("Скан не закрыт: могут прийти новые поля, статус предварительный.")
    return ScanVerdict(status, closed, status, reasons)


def pooled_formula(fields: list[FieldState]) -> dict[str, Any]:
    """Strict-consensus WBC formula summed over fields, with Wilson intervals."""

    from hemoscan.precision.report import _wbc_formula  # same arithmetic as the case screen

    classes: list[str] = []
    counts: dict[str, int] = {}
    denominator = excluded = wbc_seen = analysed = 0
    for f in fields:
        if not f.wbc_formula:
            continue
        analysed += 1
        for name in f.wbc_formula.get("classes") or []:
            if name not in classes:
                classes.append(str(name))
        for name, value in (f.wbc_formula.get("class_counts") or {}).items():
            counts[str(name)] = counts.get(str(name), 0) + int(value)
        denominator += int(f.wbc_formula.get("denominator") or 0)
        excluded += int(f.wbc_formula.get("excluded_all_like_count") or 0)
        wbc_seen += int((f.cell_counts or {}).get("WBC") or 0)
    per_field = round(wbc_seen / analysed) if analysed else 0
    report = _wbc_formula(
        {"classes": classes, "class_counts": counts, "denominator": denominator},
        wbc_seen=per_field,
        confidence=0.95,
        target=0.05,
    )
    report.update({
        "fields_pooled": analysed,
        "wbc_detected": wbc_seen,
        "excluded_all_like_count": excluded,
        "wbc_per_field": per_field,
    })
    return report


# --- persistence ----------------------------------------------------------


def create_scan(
    session: Session,
    *,
    user: User,
    sample_id: str,
    patient_pseudonym: str,
    microscope_id: str,
    scan_id: str | None = None,
    device_id: str | None = None,
    stain: str | None = None,
    magnification: str | None = None,
    ip_address: str | None = None,
) -> Scan:
    sample = identifiers.validate_contract_id(sample_id, "Sample ID")
    microscope = identifiers.validate_contract_id(microscope_id, "Microscope ID")
    patient = identifiers.get_or_create_patient(
        session, organization_id=user.organization_id, pseudonym=patient_pseudonym
    )
    public_id = (scan_id or "").strip().upper() or datetime.now(timezone.utc).strftime(
        "SCAN-%Y%m%d-%H%M%S-"
    ) + uuid.uuid4().hex[:6].upper()
    if not SCAN_ID.fullmatch(public_id):
        raise ScanError(f"Scan ID «{public_id}» не подходит: нужен вид SCAN-20261006-101500-AB12CD.")
    exists = session.execute(
        select(Scan.id).where(Scan.organization_id == user.organization_id, Scan.scan_id == public_id)
    ).first()
    if exists:
        raise ScanError(f"Скан {public_id} уже есть.")
    scan = Scan(
        organization_id=user.organization_id,
        scan_id=public_id,
        sample_id=sample,
        patient_id=patient.id,
        microscope_id=microscope,
        stain=stain,
        magnification=magnification,
        device_id=(device_id or "").strip().upper()[:32] or None,
        created_by_user_id=user.id,
    )
    session.add(scan)
    session.flush()
    audit.record(
        session,
        action=AuditAction.SCAN_CREATED,
        entity_type="scan",
        entity_id=public_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        payload={"sample_id": sample, "device_id": scan.device_id},
        ip_address=ip_address,
    )
    session.commit()
    session.refresh(scan)
    return scan


def add_field(
    session: Session,
    *,
    user: User,
    scan: Scan,
    field_index: int,
    image_bytes: bytes,
    declared_media_type: str | None,
    acquisition_json: str | None = None,
    ip_address: str | None = None,
):
    if scan.closed_at is not None:
        raise ScanError(f"Скан {scan.scan_id} закрыт: новые поля не принимаются.")
    if not 0 <= field_index <= 10_000:
        raise ScanError("Номер поля должен быть от 0 до 10000.")
    taken = session.execute(
        select(Case.id).where(Case.scan_pk == scan.id, Case.field_index == field_index)
    ).first()
    if taken:
        raise ScanError(f"Поле {field_index} уже загружено в скан {scan.scan_id}.")
    if acquisition_json:
        import json

        try:
            passport_scan = (json.loads(acquisition_json).get("scan") or {}).get("scan_id")
        except (ValueError, AttributeError):
            passport_scan = None  # the intake's own check reports a malformed passport
        if passport_scan and passport_scan != scan.scan_id:
            raise ScanError(f"Паспорт поля относится к скану {passport_scan}, а не к {scan.scan_id}.")
    return intake.accept_smear(
        session,
        user=user,
        image_bytes=image_bytes,
        declared_media_type=declared_media_type,
        context=intake.SmearContext(
            sample_id=scan.sample_id,
            patient_pseudonym=scan.patient.pseudonym,
            microscope_id=scan.microscope_id,
            stain=scan.stain,
            magnification=scan.magnification,
            acquisition_json=acquisition_json,
            scan_pk=scan.id,
            field_index=field_index,
        ),
        ip_address=ip_address,
    )


def close_scan(session: Session, *, user: User, scan: Scan, ip_address: str | None = None) -> Scan:
    if scan.closed_at is None:
        scan.closed_at = datetime.now(timezone.utc)
        audit.record(
            session,
            action=AuditAction.SCAN_CLOSED,
            entity_type="scan",
            entity_id=scan.scan_id,
            organization_id=user.organization_id,
            actor_id=str(user.id),
            ip_address=ip_address,
        )
        session.commit()
        session.refresh(scan)
    return scan


def field_states(session: Session, scan: Scan) -> list[FieldState]:
    cases = session.execute(
        select(Case).where(Case.scan_pk == scan.id).order_by(Case.field_index)
    ).scalars().all()
    latest: dict[uuid.UUID, dict] = {}
    if cases:
        for revision in session.execute(
            select(CaseBundleRevision)
            .where(CaseBundleRevision.case_pk.in_([c.id for c in cases]))
            .order_by(CaseBundleRevision.case_pk, CaseBundleRevision.revision)
        ).scalars():
            latest[revision.case_pk] = revision.bundle_json or {}
    states = []
    for case in cases:
        bundle = latest.get(case.id) or {}
        consensus = bundle.get("consensus_summary") or {}
        quality = bundle.get("quality_summary") or {}
        passport = case.acquisition or {}
        states.append(
            FieldState(
                field_index=int(case.field_index or 0),
                case_id=case.case_id,
                lifecycle=case.lifecycle_status.value,
                status=case.consensus_status.value if case.consensus_status else None,
                wbc_formula=consensus.get("wbc_formula") if bundle else None,
                cell_counts=quality.get("cell_counts") if bundle else None,
                stage_xyz=(passport.get("field") or {}).get("stage_xyz_steps"),
            )
        )
    return states


def summary(session: Session, scan: Scan) -> dict[str, Any]:
    states = field_states(session, scan)
    v = verdict(states, closed=scan.closed_at is not None)
    return {
        "scan_id": scan.scan_id,
        "sample_id": scan.sample_id,
        "patient_pseudonym": scan.patient.pseudonym,
        "microscope_id": scan.microscope_id,
        "device_id": scan.device_id,
        "created_at": scan.created_at,
        "closed_at": scan.closed_at,
        "status": v.status,
        "status_final": v.final,
        "provisional_status": v.provisional,
        "reasons": v.reasons,
        "fields": [
            {
                "field_index": s.field_index,
                "case_id": s.case_id,
                "lifecycle_status": s.lifecycle,
                "consensus_status": s.status,
                "cell_counts": s.cell_counts,
                "stage_xyz_steps": s.stage_xyz,
            }
            for s in states
        ],
        "pooled_wbc_formula": pooled_formula(states),
        "rules": "Red любого поля сохраняется для всего скана; поле без результата не даёт скану стать Green; "
                 "Green — только если все поля Green. Статус считается из запечатанных результатов полей при каждом чтении.",
    }
