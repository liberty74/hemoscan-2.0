"""Pydantic request and response models.

Response models carry the research-only boundary with them: every case-level
payload repeats that the colour is a workflow priority, not a diagnosis, so a
frontend cannot render a status without also having the disclaimer available.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from enum import Enum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from .db.enums import (
    AlertSeverity,
    AlertStatus,
    AnalysisState,
    CaseLifecycle,
    ConsensusStatus,
    FeedbackTargetTask,
    FeedbackValidationStatus,
    ModelCandidateStatus,
    RetentionState,
    ReviewDecision,
    ReviewReasonCode,
    TaskPriority,
    TaskStatus,
    TaskType,
    UserRole,
)

RESEARCH_ONLY_NOTICE = (
    "Research / clinical decision support use only. The status is a workflow "
    "priority derived from model signals, not a diagnosis. Final "
    "interpretation remains with a qualified clinician."
)

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _normalize_email(value: str) -> str:
    """Validate and canonicalise a login address.

    Deliberately more permissive than `pydantic.EmailStr`, which rejects
    special-use domains. Laboratories are frequently on-premise behind
    internal names such as `hospital.local`, and an account system that
    refuses the site's own domain cannot be deployed there.
    """

    cleaned = value.strip().lower()
    if len(cleaned) > 320 or not _EMAIL_PATTERN.fullmatch(cleaned):
        raise ValueError("Enter a valid email address, for example user@lab.local")
    return cleaned


# Normalised at the edge, so every comparison downstream is case-insensitive.
LabEmail = Annotated[str, AfterValidator(_normalize_email)]


# --- Auth ---


class LoginRequest(BaseModel):
    email: LabEmail
    password: str = Field(min_length=1, max_length=256)


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class RefreshRequest(BaseModel):
    #: Optional: a browser sends the HttpOnly cookie instead.
    refresh_token: str | None = None


class SessionOut(BaseModel):
    """One signed-in session, as the user sees it in their session list."""

    id: uuid.UUID
    created_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime
    ip_address: str | None = None
    user_agent: str | None = None
    current: bool = False


class MfaChallenge(str, Enum):
    """What the client must do next after a correct password."""

    COMPLETE = "complete"
    CODE_REQUIRED = "code_required"
    ENROLLMENT_REQUIRED = "enrollment_required"


class LoginResponse(BaseModel):
    """Single shape for every login outcome.

    A password alone never yields working tokens for a role that carries
    clinical or administrative authority: `tokens` stays null until the second
    factor is satisfied.
    """

    mfa: MfaChallenge
    mfa_token: str | None = None
    tokens: TokenPair | None = None
    detail: str | None = None


class MfaEnrollRequest(BaseModel):
    mfa_token: str | None = Field(
        default=None,
        description="Challenge token from /login. Omit when using a Bearer access token.",
    )


class MfaEnrollResponse(BaseModel):
    secret: str
    provisioning_uri: str
    # Shown exactly once. They are stored hashed and cannot be displayed again.
    recovery_codes: list[str]
    detail: str
    # Set when the challenge has to change purpose mid-flow: a reset turns an
    # enrolled account back into an enrolling one, and the token the client is
    # holding is no longer the right kind. Null when nothing changed.
    mfa_token: str | None = None


class MfaActivateRequest(BaseModel):
    code: str = Field(min_length=6, max_length=10)
    mfa_token: str | None = None


class MfaVerifyRequest(BaseModel):
    mfa_token: str
    code: str | None = Field(default=None, max_length=10)
    recovery_code: str | None = Field(default=None, max_length=32)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    full_name: str
    role: UserRole
    organization_id: uuid.UUID
    is_active: bool
    permissions: list[str] = Field(default_factory=list)
    mfa_enabled: bool = False
    mfa_required: bool = False


class CreateUserRequest(BaseModel):
    email: LabEmail
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=12, max_length=256)
    role: UserRole


# --- Cases ---


class CbcContext(BaseModel):
    """Optional complete blood count. Context for the reviewer only.

    Never feeds back into the model status: no validated rule links these
    values to the consensus colour (intended_use.md §6.2).
    """

    hb: float | None = Field(default=None, ge=0, le=300, description="g/L")
    mcv: float | None = Field(default=None, ge=0, le=200, description="fL")
    mch: float | None = Field(default=None, ge=0, le=100, description="pg")
    wbc: float | None = Field(default=None, ge=0, le=1000, description="10^9/L")
    plt: float | None = Field(default=None, ge=0, le=5000, description="10^9/L")


class CaseSummary(BaseModel):
    """Row in the Command Center case list."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    case_id: str
    sample_id: str
    patient_pseudonym: str
    microscope_id: str
    lifecycle_status: CaseLifecycle
    consensus_status: ConsensusStatus | None
    manual_review_required: bool
    # A purged case keeps its colour and audit trail but no longer holds any
    # image, crop or bundle. The UI must not offer evidence that is gone.
    retention_state: RetentionState
    created_at: datetime
    updated_at: datetime


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    state: AnalysisState
    consensus_status: ConsensusStatus | None
    decision_quality: str | None
    technical_agreement: str | None
    manual_review_required: bool | None
    pytorch_state: str | None
    keras_state: str | None
    model_registry_sha256: str | None
    analysis_fingerprint_sha256: str | None
    attempts: int
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class BundleRevisionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    revision: int
    consensus_status: ConsensusStatus
    bundle_content_sha256: str
    previous_bundle_sha256: str | None
    created_at: datetime


class ReviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    reviewer_user_id: uuid.UUID
    reviewer_role: UserRole
    decision: ReviewDecision
    reason_code: ReviewReasonCode
    comment: str | None
    reviewed_cell_ids: list[str] | None
    consensus_status_at_review: ConsensusStatus
    bundle_content_sha256: str
    created_at: datetime


class CaseDetail(CaseSummary):
    stain: str | None
    magnification: str | None
    source_image_sha256: str
    #: CyberDeck acquisition passport, when the image came from a scan.
    acquisition: dict | None = None
    #: The multi-field scan this case is a field of, if any.
    scan_id: str | None = None
    field_index: int | None = None
    cbc: CbcContext
    analyses: list[AnalysisOut]
    bundle_revisions: list[BundleRevisionOut]
    reviews: list[ReviewOut]
    research_only_notice: str = RESEARCH_ONLY_NOTICE


class ScanCreateRequest(BaseModel):
    sample_id: str = Field(max_length=64)
    patient_pseudonym: str = Field(max_length=64)
    microscope_id: str = Field(max_length=64)
    #: The CyberDeck's own scan ID (SCAN-…), so its passports match; generated if absent.
    scan_id: str | None = Field(default=None, max_length=64)
    device_id: str | None = Field(default=None, max_length=32)
    stain: str | None = Field(default=None, max_length=64)
    magnification: str | None = Field(default=None, max_length=32)


class ScanFieldOut(BaseModel):
    field_index: int
    case_id: str
    lifecycle_status: str
    consensus_status: str | None
    cell_counts: dict | None
    stage_xyz_steps: list[int] | None


class ScanOut(BaseModel):
    """A scan and its derived status. Nothing here is stored: it is computed
    from the fields' sealed results on every read (services/scans.py)."""

    scan_id: str
    sample_id: str
    patient_pseudonym: str
    microscope_id: str
    device_id: str | None
    created_at: datetime
    closed_at: datetime | None
    status: str | None
    status_final: bool
    provisional_status: str | None
    reasons: list[str]
    fields: list[ScanFieldOut]
    pooled_wbc_formula: dict
    rules: str
    research_only_notice: str = RESEARCH_ONLY_NOTICE


class ScanListOut(BaseModel):
    items: list[ScanOut]


class CaseCreatedOut(BaseModel):
    case: CaseSummary
    analysis: AnalysisOut
    research_only_notice: str = RESEARCH_ONLY_NOTICE


class CaseListOut(BaseModel):
    items: list[CaseSummary]
    total: int
    limit: int
    offset: int


# --- Reviews ---


class CellCorrection(BaseModel):
    """A reviewer's per-cell correction, destined for Active Learning.

    Recorded as an opinion attached to a cell. It never overwrites the model
    prediction stored in the bundle and never triggers retraining
    (intended_use.md §13).
    """

    cell_id: str = Field(min_length=1, max_length=64)
    target_task: FeedbackTargetTask
    reason_code: ReviewReasonCode
    corrected_class: str | None = Field(default=None, max_length=64)
    comment: str | None = Field(default=None, max_length=2000)


class SubmitReviewRequest(BaseModel):
    analysis_id: uuid.UUID
    decision: ReviewDecision
    reason_code: ReviewReasonCode
    comment: str | None = Field(default=None, max_length=4000)
    reviewed_cell_ids: list[str] | None = Field(default=None, max_length=5000)
    cell_corrections: list[CellCorrection] | None = Field(default=None, max_length=5000)
    # Set by the reviewer when they consider the workflow finished. A Red case
    # additionally requires an explicit decision — enforced in the router.
    close_case: bool = False


# --- Alerts ---


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    case_pk: uuid.UUID
    analysis_pk: uuid.UUID
    severity: AlertSeverity
    code: str
    message: str
    consensus_status: ConsensusStatus
    status: AlertStatus
    evidence: dict | None
    acknowledged_by_user_id: uuid.UUID | None
    acknowledged_at: datetime | None
    resolved_by_user_id: uuid.UUID | None
    resolved_at: datetime | None
    created_at: datetime


class AlertListOut(BaseModel):
    items: list[AlertOut]
    total: int
    open_critical: int


class AcknowledgeAlertRequest(BaseModel):
    note: str | None = Field(default=None, max_length=2000)


class AlertTimelineEvent(BaseModel):
    at: datetime
    kind: Literal["raised", "notified", "notify_failed", "acknowledged", "resolved"]
    level: int | None = None
    channel: str | None = None
    recipient: str | None = None
    actor: str | None = None
    detail: str | None = None


class AlertTimelineOut(BaseModel):
    """Who was told, when, and how long until a person looked (plan §8)."""

    alert_id: uuid.UUID
    status: AlertStatus
    events: list[AlertTimelineEvent]
    minutes_to_first_notice: float | None
    minutes_to_acknowledge: float | None
    minutes_to_resolve: float | None


# --- Tasks ---


class TaskOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    case_pk: uuid.UUID
    alert_pk: uuid.UUID | None
    task_type: TaskType
    priority: TaskPriority
    status: TaskStatus
    title: str
    detail: str | None
    assigned_to_user_id: uuid.UUID | None
    due_at: datetime | None
    completed_at: datetime | None
    created_at: datetime


class TaskListOut(BaseModel):
    items: list[TaskOut]
    total: int


class AssignTaskRequest(BaseModel):
    assigned_to_user_id: uuid.UUID | None = Field(
        default=None, description="Omit to return the task to the shared queue."
    )


class UpdateTaskStatusRequest(BaseModel):
    status: TaskStatus
    note: str | None = Field(default=None, max_length=2000)


# --- Active Learning ---


class FeedbackLabelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    case_pk: uuid.UUID
    analysis_pk: uuid.UUID
    review_pk: uuid.UUID
    cell_id: str
    target_task: FeedbackTargetTask | None
    source_case_id: str | None = None
    bundle_revision: int | None = None
    crop_artifact_id: str | None = None
    canonical_type: str | None = None
    canonical_bbox_xyxy: list[int] | None = None
    reason_code: ReviewReasonCode
    corrected_class: str | None
    comment: str | None
    model_prediction: dict | None
    bundle_content_sha256: str
    reviewer_user_id: uuid.UUID
    reviewer_role: UserRole
    validation_status: FeedbackValidationStatus
    validated_by_user_id: uuid.UUID | None
    validated_at: datetime | None
    validation_note: str | None
    created_at: datetime


class FeedbackListOut(BaseModel):
    items: list[FeedbackLabelOut]
    total: int
    pending_validation: int


class ValidateFeedbackRequest(BaseModel):
    validation_status: FeedbackValidationStatus
    note: str | None = Field(default=None, max_length=2000)


class FeedbackExportOut(BaseModel):
    """Golden-dataset candidates.

    Exporting is not training. A new model version still requires a versioned
    dataset, an independent test set and a controlled release
    (intended_use.md §13).
    """

    exported_at: datetime
    accepted_label_count: int
    labels: list[FeedbackLabelOut]
    warning: str = (
        "These labels are candidates for a versioned dataset, not a training "
        "set. Retraining requires expert validation, dataset versioning, "
        "independent testing and a controlled release."
    )


class CreateGoldenDatasetRequest(BaseModel):
    """Explicit attestations required before clinical crops become ML data."""

    target_task: FeedbackTargetTask
    data_use_basis: Literal[
        "public_dataset",
        "synthetic",
        "deidentified_with_permission",
        "internal_research_approval",
    ]
    license_reference: str = Field(min_length=3, max_length=512)
    deidentified_attested: Literal[True]
    data_use_attested: Literal[True]
    note: str | None = Field(default=None, max_length=4000)


class GoldenDatasetVersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    dataset_id: str
    target_task: FeedbackTargetTask
    version_number: int
    parent_version_pk: uuid.UUID | None
    ontology_version: str
    item_count: int
    patient_group_count: int
    split_counts: dict[str, int]
    class_counts: dict[str, int]
    data_use_basis: str
    license_reference: str
    deidentified_attested: bool
    data_use_attested: bool
    note: str | None
    manifest_sha256: str
    created_by_user_id: uuid.UUID
    created_at: datetime


class GoldenDatasetVersionListOut(BaseModel):
    items: list[GoldenDatasetVersionOut]
    total: int


class RegisterModelCandidateRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    candidate_version: str = Field(min_length=1, max_length=64)
    framework: str = Field(min_length=1, max_length=64)
    stack: Literal["pytorch", "keras"]
    dataset_version_id: uuid.UUID
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    locked_test_set_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_metrics: dict[str, float | int | str | bool | None]
    independent_test_metrics: dict[str, float | int | str | bool | None]
    note: str | None = Field(default=None, max_length=4000)


class TransitionModelCandidateRequest(BaseModel):
    to_status: ModelCandidateStatus
    evidence: dict[str, float | int | str | bool | None] = Field(
        default_factory=dict
    )
    note: str = Field(min_length=3, max_length=4000)


class ModelCandidateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    candidate_id: str
    model_id: str
    base_model_version: str
    base_checkpoint_sha256: str
    base_registry_sha256: str
    candidate_version: str
    framework: str
    stack: str
    dataset_version_pk: uuid.UUID
    checkpoint_sha256: str
    training_config_sha256: str
    locked_test_set_sha256: str
    training_metrics: dict
    independent_test_metrics: dict
    note: str | None
    status: ModelCandidateStatus
    created_by_user_id: uuid.UUID
    status_updated_by_user_id: uuid.UUID
    created_at: datetime
    updated_at: datetime


class ModelCandidateListOut(BaseModel):
    items: list[ModelCandidateOut]
    total: int


# --- Audit ---


class AuditEntryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    actor_type: str
    actor_id: str
    action: str
    entity_type: str
    entity_id: str
    payload: dict | None
    ip_address: str | None
    created_at: datetime


class AuditListOut(BaseModel):
    items: list[AuditEntryOut]
    total: int
    limit: int
    offset: int


# --- Retention ---


class RetentionPolicyOut(BaseModel):
    tenant_id: str
    retention_days: int | None
    active_cases: int
    purged_cases: int
    eligible_for_purge: int


class SetRetentionRequest(BaseModel):
    retention_days: int | None = Field(
        default=None,
        ge=1,
        le=36500,
        description="Days after case closure before patient material is purged. "
        "Null keeps material until the organization decides.",
    )


class PurgeResultOut(BaseModel):
    purged_case_ids: list[str]
    purged_objects: int
    dry_run: bool


# --- Health ---


class HealthOut(BaseModel):
    status: str
    database: bool
    redis: bool
    object_storage: bool
    queue_depth: int | None = None
    version: str


# --- Operations panel (plan §14.3) ---


class OpsDuration(BaseModel):
    count: int
    median_seconds: float | None = None
    p95_seconds: float | None = None
    max_seconds: float | None = None


class OpsFailure(BaseModel):
    analysis_id: str
    case_id: str
    finished_at: datetime | None = None
    attempts: int
    error: str


class OpsDisk(BaseModel):
    total_gb: float
    free_gb: float
    free_fraction: float
    low: bool


class OpsMetricsOut(BaseModel):
    generated_at: datetime
    window_hours: int
    queue_ok: bool
    queue_depth: int | None = None
    analyses_by_state: dict[str, int]
    completed_in_window: int
    failed_in_window: int
    failure_rate: float | None = None
    run_time: OpsDuration
    queue_wait: OpsDuration
    stuck_running: int
    queued_over_30_min: int
    recent_failures: list[OpsFailure]
    disk: OpsDisk


# --- Analytics ---
#
# Every field here is derived from stored rows. Optional fields are null when
# the laboratory has not produced the underlying fact yet — a chart with a gap
# is honest, a chart with an invented value is not.


class MicroscopeRow(BaseModel):
    microscope: str
    cases: int
    unreadable_crops: int
    discordance_pct: float
    red_pct: float
    #: Cases with a sealed bundle, i.e. those the quality figures come from.
    graded_cases: int


class AgreementRow(BaseModel):
    """How physicians answered the system's signal for one consensus colour.

    `confirm_rate` is confirmed / (confirmed + not confirmed): reviews that
    found the material inadequate or the run broken say nothing about whether
    the signal was right, so they are counted but kept out of the rate.
    """

    status: ConsensusStatus
    reviewed: int
    confirmed: int
    not_confirmed: int
    insufficient_material: int
    technical_failure: int
    confirm_rate: float | None
    #: 95 % Wilson interval for confirm_rate, as fractions.
    confirm_interval: list[float] | None


class DriftAlarmRow(BaseModel):
    """A microscope or operator whose recent quality rate left its own baseline."""

    scope_type: Literal["microscope", "operator"]
    scope: str
    metric: Literal["no_result", "discordant", "unreadable"]
    recent_events: int
    recent_cases: int
    baseline_events: int
    baseline_cases: int
    recent_rate: float
    baseline_rate: float
    upper_limit: float
    message: str


class LabRadarOut(BaseModel):
    window_days: int
    total_cases: int
    graded_cases: int
    by_microscope: list[MicroscopeRow]
    daily: list[dict]
    review_latency: list[dict]
    #: Physician-vs-system agreement for the pilot (roadmap stage 10).
    review_agreement: list[AgreementRow] = []
    #: Why physicians did not confirm a signal, most frequent first.
    rejection_reasons: list[dict] = []
    #: Drift alarms: last 7 days against the 28 before, per microscope and operator (plan §11).
    drift: list[DriftAlarmRow] = []


class TimelinePoint(BaseModel):
    """One point on a patient's history.

    Two kinds share this shape, and telling them apart matters clinically. A
    `case` is a smear HemoScan analysed: it has a consensus colour and an
    evidence chain behind every figure. A `prior_study` is a laboratory result
    imported from CSV — measured numbers and nothing else. It carries no case
    id, no status and no cell counts, because no smear was ever examined.
    """

    #: Null for an imported result: there is no case to open.
    case_id: str | None = None
    kind: Literal["case", "prior_study"] = "case"
    date: datetime
    status: ConsensusStatus | None
    hb: float | None
    mcv: float | None
    wbc: float | None
    plt: float | None
    #: Share of red cells the oval expert flagged; null without a bundle.
    oval_pct: float | None
    all_like: int | None
    #: Where an imported result came from — an analyser, a LIS, an archive.
    source: str | None = None


class PatientTimelineOut(BaseModel):
    pseudonym: str | None
    available: list[str]
    points: list[TimelinePoint]


# --- Virtual council (Stage 6) ---


class CouncilRunOut(BaseModel):
    """One council pass over one sealed bundle.

    `result` carries the deterministic plan, each agent's opinion, the safety
    verdict and the two reports. It is stored verbatim as the runner produced
    it, so what a reviewer reads is what was validated.
    """

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    case_pk: uuid.UUID
    bundle_sha256: str
    model: str
    status: str
    result: dict
    input_tokens: int
    output_tokens: int
    error_message: str | None
    created_at: datetime
    #: True when the case has since been re-analysed and this opinion no
    #: longer describes the bundle currently on screen.
    stale: bool


class AskTurn(BaseModel):
    """One earlier exchange, sent back as context only.

    Never a source of facts: the model is told plainly that only the fact table
    counts, and every answer is re-grounded against it from scratch.
    """

    question: str = Field(max_length=2000)
    answer: str = Field(default="", max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    previous: list[AskTurn] = Field(default_factory=list, max_length=10)


class AskAnswerOut(BaseModel):
    question: str
    #: False when the bundle simply does not contain what was asked for —
    #: a correct answer, not a failure.
    answerable: bool
    answer: str
    cited_facts: list[str]
    #: One row per fact the answer rests on: id, label, value and the path into
    #: the Case Bundle. Built server-side from the fact sheet, so the figure
    #: shown is the one the Twin Brain produced.
    evidence: list[dict]
    limitations: list[str]
    #: True when a safety check rejected the answer; `answer` is then empty.
    blocked: bool
    findings: list[dict]
    model: str
    usage: dict
    research_only_notice: str


# --------------------------------------------------------------- academy


class AcademyLevelOut(BaseModel):
    level: int
    cells: list[str]
    items: int


class AcademySourceOut(BaseModel):
    title: str
    citation: str
    license: str


class AcademyLevelsOut(BaseModel):
    levels: list[AcademyLevelOut]
    sources: dict[str, AcademySourceOut]


class AcademyQuestionOut(BaseModel):
    """A cell to name. The label is not here: it comes back with the answer."""

    item_id: str
    level: int
    cells: list[str]


class AcademyAnswerRequest(BaseModel):
    item_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    level: int = Field(ge=1, le=3)
    answer: str = Field(min_length=1, max_length=32)


class AcademyAnswerOut(BaseModel):
    correct: bool
    cell: str
    answer: str
    #: What the source labelled more finely, e.g. "band" or "metamyelocyte".
    subtype: str | None
    source: str


class AcademyCellScoreOut(BaseModel):
    cell: str
    attempts: int
    correct: int


class AcademyConfusionOut(BaseModel):
    cell: str
    answer: str
    count: int


class AcademyStatsOut(BaseModel):
    attempts: int
    correct: int
    recent_attempts: int
    recent_correct: int
    by_cell: list[AcademyCellScoreOut]
    confusions: list[AcademyConfusionOut]


class AcademyPersonOut(BaseModel):
    user_id: str
    full_name: str
    role: str
    attempts: int
    correct: int
    last_at: datetime
    weakest_cell: str | None


class AcademyTeamOut(BaseModel):
    people: list[AcademyPersonOut]
    by_cell: list[AcademyCellScoreOut]
    confusions: list[AcademyConfusionOut]
