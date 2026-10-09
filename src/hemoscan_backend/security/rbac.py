"""Role-based access control.

The permission list is intentionally exhaustive and closed. Note what is
*absent*: there is no permission to edit a consensus status, a model score, a
threshold or a published bundle revision. Those are not restricted actions —
they are actions the system does not offer to anyone, including admins
(`docs/product/intended_use.md` §10.2).
"""

from __future__ import annotations

from enum import Enum

from ..db.enums import UserRole


class Permission(str, Enum):
    # Cases. CASE_READ grants access to the case endpoints at all; CASE_READ_ALL
    # widens the scope from "cases I uploaded" to "every case in the
    # organization". A role that can read anything therefore needs both.
    CASE_CREATE = "case:create"
    CASE_READ = "case:read"
    CASE_READ_ALL = "case:read_all"
    ANALYSIS_RUN = "analysis:run"

    # Evidence
    BUNDLE_READ = "bundle:read"
    ARTIFACT_READ = "artifact:read"

    # Clinical workflow — clinicians only
    REVIEW_SUBMIT = "review:submit"
    CASE_CLOSE = "case:close"

    # Alerts and tasks
    ALERT_READ = "alert:read"
    ALERT_ACKNOWLEDGE = "alert:acknowledge"
    TASK_READ = "task:read"
    TASK_CLAIM = "task:claim"
    TASK_ASSIGN = "task:assign"

    # Active Learning. Recording a correction is part of reviewing; deciding
    # it is fit for training is a separate, senior act.
    FEEDBACK_READ = "feedback:read"
    FEEDBACK_VALIDATE = "feedback:validate"
    FEEDBACK_EXPORT = "feedback:export"
    GOLDEN_DATASET_READ = "golden_dataset:read"
    GOLDEN_DATASET_SEAL = "golden_dataset:seal"
    GOLDEN_DATASET_EXPORT = "golden_dataset:export"
    MODEL_CANDIDATE_READ = "model_candidate:read"
    MODEL_CANDIDATE_MANAGE = "model_candidate:manage"
    MODEL_RELEASE_APPROVE = "model_release:approve"

    # Virtual council. Reading an opinion is part of reading the evidence;
    # spending money to generate one is a separate act, so it is a separate
    # permission rather than a free consequence of BUNDLE_READ.
    COUNCIL_READ = "council:read"
    COUNCIL_RUN = "council:run"

    # Laboratory data import (Stage 8). Writing blood counts onto existing
    # cases and loading a patient's prior results is laboratory work, not
    # administration — an admin manages accounts and never touches clinical
    # values.
    DATA_IMPORT = "data:import"

    # Oversight
    LAB_RADAR_READ = "lab_radar:read"
    ML_METRICS_READ = "ml_metrics:read"
    # Queue, run times, failures and disk of the installation (no case content).
    SYSTEM_METRICS_READ = "system_metrics:read"
    AUDIT_READ = "audit:read"
    # Academy: everyone trains; seeing colleagues' results is the director's.
    ACADEMY_TEAM_READ = "academy:team_read"

    # Administration
    USER_MANAGE = "user:manage"
    RETENTION_MANAGE = "retention:manage"


_LAB_TECH = frozenset(
    {
        Permission.CASE_CREATE,
        Permission.CASE_READ,
        # Reads the council but cannot start one: the short report is written
        # for the technician, and it is about a case they uploaded.
        Permission.COUNCIL_READ,
        Permission.ANALYSIS_RUN,
        Permission.BUNDLE_READ,
        Permission.ARTIFACT_READ,
        # Sees the queue and can pick up quality work, but cannot acknowledge
        # a clinical alert.
        Permission.ALERT_READ,
        Permission.TASK_READ,
        Permission.TASK_CLAIM,
        # Entering blood counts is the technician's own job — it is the same
        # act as typing them into the upload form, done in bulk.
        Permission.DATA_IMPORT,
    }
)

# Hematologists are the only role that may adjudicate a model signal, together
# with the laboratory director. A lab technician can flag quality but cannot
# confirm or dismiss an ALL-like alert.
_HEMATOLOGIST = frozenset(
    {
        Permission.CASE_CREATE,
        Permission.CASE_READ,
        Permission.CASE_READ_ALL,
        Permission.ANALYSIS_RUN,
        Permission.BUNDLE_READ,
        Permission.ARTIFACT_READ,
        Permission.REVIEW_SUBMIT,
        Permission.CASE_CLOSE,
        Permission.COUNCIL_READ,
        Permission.COUNCIL_RUN,
        Permission.ALERT_READ,
        Permission.ALERT_ACKNOWLEDGE,
        Permission.TASK_READ,
        Permission.TASK_CLAIM,
        Permission.TASK_ASSIGN,
        Permission.FEEDBACK_READ,
        Permission.FEEDBACK_VALIDATE,
        Permission.DATA_IMPORT,
    }
)

_LAB_DIRECTOR = frozenset(
    {
        Permission.CASE_CREATE,
        Permission.CASE_READ,
        Permission.CASE_READ_ALL,
        Permission.ANALYSIS_RUN,
        Permission.BUNDLE_READ,
        Permission.ARTIFACT_READ,
        Permission.REVIEW_SUBMIT,
        Permission.CASE_CLOSE,
        Permission.COUNCIL_READ,
        Permission.COUNCIL_RUN,
        Permission.LAB_RADAR_READ,
        Permission.ML_METRICS_READ,
        Permission.SYSTEM_METRICS_READ,
        Permission.ALERT_READ,
        Permission.ALERT_ACKNOWLEDGE,
        Permission.TASK_READ,
        Permission.TASK_CLAIM,
        Permission.TASK_ASSIGN,
        Permission.FEEDBACK_READ,
        Permission.FEEDBACK_VALIDATE,
        Permission.FEEDBACK_EXPORT,
        Permission.GOLDEN_DATASET_READ,
        Permission.GOLDEN_DATASET_SEAL,
        Permission.GOLDEN_DATASET_EXPORT,
        Permission.MODEL_CANDIDATE_READ,
        Permission.MODEL_CANDIDATE_MANAGE,
        Permission.MODEL_RELEASE_APPROVE,
        Permission.RETENTION_MANAGE,
        Permission.DATA_IMPORT,
        Permission.ACADEMY_TEAM_READ,
    }
)

# Technical metrics only. No clinical adjudication, no artefact access, so a
# model engineer never needs to look at identifiable case material.
_ML_ENGINEER = frozenset(
    {
        Permission.CASE_READ,
        Permission.CASE_READ_ALL,
        Permission.BUNDLE_READ,
        Permission.LAB_RADAR_READ,
        Permission.ML_METRICS_READ,
        Permission.SYSTEM_METRICS_READ,
        Permission.FEEDBACK_READ,
        Permission.FEEDBACK_EXPORT,
        Permission.GOLDEN_DATASET_READ,
        # This grants access only to the explicitly de-identified Golden
        # package, never to source case artefacts.
        Permission.GOLDEN_DATASET_EXPORT,
        Permission.MODEL_CANDIDATE_READ,
        Permission.MODEL_CANDIDATE_MANAGE,
    }
)

# Admins run the platform. They see the operational queue — denying that
# while granting CASE_READ_ALL would be incoherent — but hold no clinical
# permission: account administration must not carry the right to acknowledge
# an alert or sign off a Red case.
_ADMIN = frozenset(
    {
        Permission.USER_MANAGE,
        Permission.CASE_READ,
        Permission.CASE_READ_ALL,
        Permission.AUDIT_READ,
        Permission.LAB_RADAR_READ,
        Permission.SYSTEM_METRICS_READ,
        Permission.RETENTION_MANAGE,
        Permission.ALERT_READ,
        Permission.TASK_READ,
    }
)

# Read-only oversight, per steps.md: "Читает audit log, но не меняет
# медицинские данные".
_AUDITOR = frozenset(
    {
        Permission.CASE_READ,
        Permission.CASE_READ_ALL,
        Permission.BUNDLE_READ,
        Permission.COUNCIL_READ,
        Permission.AUDIT_READ,
        Permission.ALERT_READ,
        Permission.TASK_READ,
        Permission.FEEDBACK_READ,
        Permission.GOLDEN_DATASET_READ,
        Permission.MODEL_CANDIDATE_READ,
    }
)

ROLE_PERMISSIONS: dict[UserRole, frozenset[Permission]] = {
    UserRole.LAB_TECH: _LAB_TECH,
    UserRole.HEMATOLOGIST: _HEMATOLOGIST,
    UserRole.LAB_DIRECTOR: _LAB_DIRECTOR,
    UserRole.ML_ENGINEER: _ML_ENGINEER,
    UserRole.ADMIN: _ADMIN,
    UserRole.AUDITOR: _AUDITOR,
}


def permissions_for(role: UserRole) -> frozenset[Permission]:
    return ROLE_PERMISSIONS.get(role, frozenset())


def has_permission(role: UserRole, permission: Permission) -> bool:
    return permission in permissions_for(role)


def can_read_every_case(role: UserRole) -> bool:
    """Whether the role sees the whole organization or only its own uploads."""

    return has_permission(role, Permission.CASE_READ_ALL)
