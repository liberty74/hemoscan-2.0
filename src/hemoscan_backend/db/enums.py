"""Controlled vocabularies shared by the ORM, the API schemas and the worker.

Every value here is part of the product contract in
`docs/product/intended_use.md`. Adding a value is a product decision, not a
refactor: the intended-use document and the Claims Matrix must be updated in
the same change.
"""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    """Roles from `steps.md` Этап 4."""

    LAB_TECH = "lab_tech"
    HEMATOLOGIST = "hematologist"
    LAB_DIRECTOR = "lab_director"
    ML_ENGINEER = "ml_engineer"
    ADMIN = "admin"
    AUDITOR = "auditor"


class CaseLifecycle(str, Enum):
    """Where a case sits in the laboratory workflow.

    This is deliberately separate from `ConsensusStatus`: the colour is a
    deterministic model output that nobody may edit, while the lifecycle is
    the human process around it.
    """

    CREATED = "created"
    ANALYZING = "analyzing"
    READY_FOR_REVIEW = "ready_for_review"
    UNDER_REVIEW = "under_review"
    CLOSED = "closed"
    FAILED = "failed"


class AnalysisState(str, Enum):
    """Technical progress of one Twin Brain run."""

    QUEUED = "queued"
    RUNNING_INFERENCE = "running_inference"
    BUILDING_BUNDLE = "building_bundle"
    COMPLETED = "completed"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in (AnalysisState.COMPLETED, AnalysisState.FAILED)


class ConsensusStatus(str, Enum):
    """Final colour produced by the deterministic Consensus Engine.

    Written exactly once, by the worker, copied verbatim from the Twin Brain
    report. No API endpoint may set or change it — see intended_use.md §10.2.
    """

    GREEN = "Green"
    YELLOW = "Yellow"
    RED = "Red"
    NO_RESULT = "NoResult"

    @property
    def requires_manual_review(self) -> bool:
        """Green still needs human interpretation; the others additionally
        force the case into the review queue (intended_use.md §9)."""
        return self is not ConsensusStatus.GREEN


class ReviewDecision(str, Enum):
    """Approved outcomes of a human review (intended_use.md §8.1)."""

    CONFIRMED_FOR_FURTHER_REVIEW = "confirmed_for_further_review"
    NOT_CONFIRMED = "not_confirmed"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    TECHNICAL_FAILURE = "technical_failure"


class ReviewReasonCode(str, Enum):
    """Why a reviewer rejected or qualified a model signal.

    These feed the Active Learning Queue, so the vocabulary is closed: free
    text cannot be aggregated into a golden dataset.
    """

    CELL_OVERLAPPED = "cell_overlapped"
    POOR_CROP = "poor_crop"
    DETECTOR_FALSE_OBJECT = "detector_false_object"
    MODEL_FALSE_POSITIVE = "model_false_positive"
    MODEL_FALSE_NEGATIVE = "model_false_negative"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    STAINING_ARTEFACT = "staining_artefact"
    AGREES_WITH_MODEL = "agrees_with_model"
    OTHER = "other"


class AlertSeverity(str, Enum):
    """How urgently an alert must reach a human."""

    CRITICAL = "critical"
    WARNING = "warning"


class AlertStatus(str, Enum):
    """Lifecycle of one alert.

    There is no `auto_resolved`: an alert raised by a valid model signal is
    closed by a person or not at all (intended_use.md §8.1).
    """

    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


class TaskType(str, Enum):
    """Work the laboratory owes a case."""

    CRITICAL_REVIEW = "critical_review"
    MANUAL_REVIEW = "manual_review"
    REPEAT_SMEAR = "repeat_smear"
    QUALITY_CHECK = "quality_check"


class TaskStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    DONE = "done"
    CANCELLED = "cancelled"


class TaskPriority(str, Enum):
    URGENT = "urgent"
    NORMAL = "normal"
    LOW = "low"


class FeedbackValidationStatus(str, Enum):
    """Two-step gate before a correction may reach a training set.

    A single reviewer click is never enough: a senior specialist validates it
    first, and even then retraining is a separate controlled release
    (intended_use.md §13).
    """

    PENDING_VALIDATION = "pending_validation"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class FeedbackTargetTask(str, Enum):
    """The exact ML task a clinician correction is intended to inform.

    A cell can be evaluated by several experts (for example, one RBC crop is
    seen by both the sickle and oval classifiers).  A bare label such as
    ``normal`` is therefore ambiguous and cannot safely enter a dataset.
    """

    DETECTOR = "detector"
    RBC_SICKLE = "rbc_sickle"
    RBC_OVAL = "rbc_oval"
    WBC_LEUKEMIA = "wbc_leukemia"
    WBC_FORMULA = "wbc_formula"
    PLATELET_ADJUDICATION = "platelet_adjudication"


class ModelCandidateStatus(str, Enum):
    """Governed lifecycle of an offline-trained challenger model.

    None of these states changes the live Model Registry.  Even
    ``release_approved`` is only a recorded approval for a separate controlled
    deployment procedure.
    """

    REGISTERED = "registered"
    INDEPENDENT_TEST_PASSED = "independent_test_passed"
    SHADOW_RUNNING = "shadow_running"
    SHADOW_PASSED = "shadow_passed"
    RELEASE_APPROVED = "release_approved"
    REJECTED = "rejected"


class RetentionState(str, Enum):
    """Whether a case still holds patient material."""

    ACTIVE = "active"
    PURGED = "purged"


class ActorType(str, Enum):
    """Who performed an audited action."""

    USER = "user"
    SERVICE = "service"
    AGENT = "agent"


class AuditAction(str, Enum):
    """Audited events. Append-only; never removed once released."""

    USER_LOGIN = "user_login"
    USER_LOGIN_FAILED = "user_login_failed"
    USER_CREATED = "user_created"
    MFA_ENROLLED = "mfa_enrolled"
    MFA_VERIFIED = "mfa_verified"
    MFA_FAILED = "mfa_failed"
    MFA_RECOVERY_USED = "mfa_recovery_used"
    MFA_RESET = "mfa_reset"
    USER_LOGOUT = "user_logout"
    SESSION_REVOKED = "session_revoked"
    REFRESH_REUSE_DETECTED = "refresh_reuse_detected"
    CASE_CREATED = "case_created"
    ANALYSIS_QUEUED = "analysis_queued"
    ANALYSIS_STARTED = "analysis_started"
    ANALYSIS_COMPLETED = "analysis_completed"
    ANALYSIS_FAILED = "analysis_failed"
    BUNDLE_PUBLISHED = "bundle_published"
    CASE_VIEWED = "case_viewed"
    REVIEW_SUBMITTED = "review_submitted"
    CASE_CLOSED = "case_closed"
    ALERT_RAISED = "alert_raised"
    ALERT_ACKNOWLEDGED = "alert_acknowledged"
    ALERT_RESOLVED = "alert_resolved"
    ALERT_NOTIFIED = "alert_notified"
    SCAN_CREATED = "scan_created"
    SCAN_CLOSED = "scan_closed"
    TASK_CREATED = "task_created"
    TASK_ASSIGNED = "task_assigned"
    TASK_COMPLETED = "task_completed"
    FEEDBACK_RECORDED = "feedback_recorded"
    FEEDBACK_VALIDATED = "feedback_validated"
    FEEDBACK_EXPORTED = "feedback_exported"
    GOLDEN_DATASET_SEALED = "golden_dataset_sealed"
    GOLDEN_DATASET_EXPORTED = "golden_dataset_exported"
    MODEL_CANDIDATE_REGISTERED = "model_candidate_registered"
    MODEL_CANDIDATE_TRANSITIONED = "model_candidate_transitioned"
    AUDIT_READ = "audit_read"
    RETENTION_PURGED = "retention_purged"
    CBC_IMPORTED = "cbc_imported"
    PRIOR_STUDIES_IMPORTED = "prior_studies_imported"
    CASE_EXPORTED = "case_exported"
    COUNCIL_RUN = "council_run"
    COUNCIL_BLOCKED = "council_blocked"


class CouncilStatus(str, Enum):
    """Outcome of one council run over one sealed bundle."""

    #: Every agent passed validation and both reports were produced.
    COMPLETED = "completed"
    #: An opinion failed a safety check. Kept for review; no report published.
    BLOCKED = "blocked"
    #: The provider was unreachable, refused, or is not configured.
    FAILED = "failed"
