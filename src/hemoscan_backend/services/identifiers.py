"""Human-readable identifier generation.

Case IDs are what a clinician quotes in a conversation or writes in a log
book, so they must stay short, ordered and unique per organization.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db.models import Case, Patient

CASE_ID_PATTERN = re.compile(r"^CASE-(\d{4})-(\d{6})$")

# Pseudonyms are laboratory-supplied tokens. The pattern blocks the obvious
# mistake of pasting a patient name or a full medical record number.
PSEUDONYM_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")

# The Canonical Case Bundle contract (`_safe_contract_id` in
# hemoscan/case_bundle/builder.py) accepts only uppercase hyphenated tokens.
# Intake has to enforce the same rule: accepting a value here that the builder
# will reject means the case uploads happily, occupies the GPU for twenty
# seconds, and only then dies in the worker with nothing to show for it.
CONTRACT_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+$")


class IdentifierError(ValueError):
    """Raised when a supplied identifier violates the pseudonymity contract."""


def validate_contract_id(value: str, label: str) -> str:
    """Normalise and check an identifier the Case Bundle will have to accept."""

    normalized = value.strip().upper()
    if not CONTRACT_ID_PATTERN.fullmatch(normalized):
        raise IdentifierError(
            f"{label} должен состоять из заглавных букв, цифр и дефисов и "
            f"содержать хотя бы один дефис — например LAB-2026-00122. "
            f"Получено: {value!r}"
        )
    return normalized


def validate_pseudonym(value: str) -> str:
    cleaned = value.strip()
    if not PSEUDONYM_PATTERN.fullmatch(cleaned):
        raise IdentifierError(
            "Псевдоним пациента: 2–64 символа из букв, цифр, '-' или '_'. "
            "Никогда не вводите имя, дату рождения или номер карты."
        )
    if " " in cleaned:
        raise IdentifierError("Псевдоним пациента не должен содержать пробелов.")
    # The bundle contract is stricter still, so a pseudonym that passes here
    # but not there would fail later in the worker.
    return validate_contract_id(cleaned, "Псевдоним пациента")


def next_case_id(session: Session, *, organization_id: uuid.UUID) -> str:
    """Allocate the next `CASE-<year>-<sequence>` for one organization.

    A concurrent upload can allocate the same value; the caller retries on the
    `uq_cases_org_case_id` violation rather than holding a lock across the
    whole upload, which would serialise image writes too.
    """

    year = datetime.now(timezone.utc).year
    prefix = f"CASE-{year}-"
    highest = session.execute(
        select(func.max(Case.case_id)).where(
            Case.organization_id == organization_id,
            Case.case_id.like(f"{prefix}%"),
        )
    ).scalar_one_or_none()

    sequence = 1
    if highest:
        match = CASE_ID_PATTERN.match(highest)
        if match:
            sequence = int(match.group(2)) + 1
    return f"{prefix}{sequence:06d}"


def get_or_create_patient(
    session: Session, *, organization_id: uuid.UUID, pseudonym: str
) -> Patient:
    """Resolve a pseudonym to a patient row, creating it on first sight."""

    cleaned = validate_pseudonym(pseudonym)
    patient = session.execute(
        select(Patient).where(
            Patient.organization_id == organization_id,
            Patient.pseudonym == cleaned,
        )
    ).scalar_one_or_none()
    if patient is not None:
        return patient
    patient = Patient(organization_id=organization_id, pseudonym=cleaned)
    session.add(patient)
    session.flush()
    return patient
