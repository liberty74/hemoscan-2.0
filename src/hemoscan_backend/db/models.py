"""HemoVault relational schema.

Design rule: the Canonical Case Bundle stays the source of truth for model
facts. PostgreSQL indexes cases so the Command Center can list, filter and
sort them, and stores the sealed bundle JSON for querying — but the worker
never derives a clinical conclusion from a database row, and no table here
lets a human overwrite what the Consensus Engine decided.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SAEnum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base
from .enums import (
    ActorType,
    AlertSeverity,
    AlertStatus,
    AnalysisState,
    AuditAction,
    CaseLifecycle,
    ConsensusStatus,
    CouncilStatus,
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

# JSONB on PostgreSQL, so Lab Radar can index into sealed bundles later;
# plain JSON elsewhere, so the safety test suite runs on in-memory SQLite
# without requiring a container.
JSONDocument = JSON().with_variant(JSONB(), "postgresql")


# Enum columns are stored as VARCHAR + CHECK rather than native PostgreSQL
# enums: adding a workflow state then costs a constraint update instead of a
# blocking ALTER TYPE on a live pilot database.
def _enum(python_enum: type, *, length: int = 48) -> SAEnum:
    return SAEnum(
        python_enum,
        native_enum=False,
        length=length,
        values_callable=lambda enum_cls: [member.value for member in enum_cls],
    )


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class Organization(Base, TimestampMixin):
    """A tenant. Every row below is scoped to exactly one organization."""

    __tablename__ = "organizations"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    tenant_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    # Days a closed case may retain patient material before it is purged.
    # NULL means "keep until the organization decides", which is a deliberate
    # choice rather than a default: a laboratory's retention period is set by
    # its own policy and local law, not by this software.
    retention_days: Mapped[int | None] = mapped_column(Integer, nullable=True)

    users: Mapped[list["User"]] = relationship(back_populates="organization")


class User(Base, TimestampMixin):
    """A professional user. HemoScan has no patient-facing accounts."""

    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("organization_id", "email", name="uq_users_org_email"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(_enum(UserRole), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # --- Multi-factor authentication ---
    # The shared TOTP secret. Held in plaintext because the server must
    # recompute the code; protecting it is the database's job (encrypted
    # volume, restricted access), not the application's.
    mfa_secret: Mapped[str | None] = mapped_column(String(64), nullable=True)
    mfa_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    mfa_enrolled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Argon2 hashes of single-use recovery codes; entries are removed as used.
    mfa_recovery_hashes: Mapped[list | None] = mapped_column(JSONDocument, nullable=True)
    # Last accepted TOTP counter, so a code cannot be replayed inside its own
    # 30-second window by someone who observed it.
    mfa_last_counter: Mapped[int | None] = mapped_column(Integer, nullable=True)

    organization: Mapped[Organization] = relationship(back_populates="users")


class AuthSession(Base):
    """One signed-in session (audit item S01).

    The refresh token rotates on every use: only `refresh_jti` is valid. A
    token that was already rotated away and is presented again means a copy
    exists somewhere else, so the whole session is revoked. Access tokens carry
    the session id too, so signing out ends them immediately rather than when
    they expire.
    """

    __tablename__ = "auth_sessions"
    __table_args__ = (Index("ix_auth_sessions_user_revoked", "user_id", "revoked_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    refresh_jti: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_jti: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_reason: Mapped[str | None] = mapped_column(String(48), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(255), nullable=True)


class Patient(Base, TimestampMixin):
    """Pseudonymous patient token.

    Deliberately has no name, birth date or medical record number. Re-identifi-
    cation stays in the laboratory's own system (intended_use.md §12).
    """

    __tablename__ = "patients"
    __table_args__ = (
        UniqueConstraint("organization_id", "pseudonym", name="uq_patients_org_pseudonym"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    pseudonym: Mapped[str] = mapped_column(String(64), nullable=False)

    cases: Mapped[list["Case"]] = relationship(back_populates="patient")


class Case(Base, TimestampMixin):
    """One laboratory case: a smear image plus everything derived from it."""

    __tablename__ = "cases"
    __table_args__ = (
        UniqueConstraint("organization_id", "case_id", name="uq_cases_org_case_id"),
        Index("ix_cases_org_lifecycle_created", "organization_id", "lifecycle_status", "created_at"),
        Index("ix_cases_org_consensus", "organization_id", "consensus_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    patient_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    created_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )

    case_id: Mapped[str] = mapped_column(String(64), nullable=False)
    sample_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    microscope_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stain: Mapped[str | None] = mapped_column(String(64), nullable=True)
    magnification: Mapped[str | None] = mapped_column(String(32), nullable=True)

    lifecycle_status: Mapped[CaseLifecycle] = mapped_column(
        _enum(CaseLifecycle), default=CaseLifecycle.CREATED, nullable=False
    )
    # Mirrored from the active analysis so the case list can filter without
    # loading bundles. Written only by the worker, never by an endpoint.
    consensus_status: Mapped[ConsensusStatus | None] = mapped_column(
        _enum(ConsensusStatus), nullable=True
    )

    # Source image
    source_image_key: Mapped[str] = mapped_column(String(512), nullable=False)
    source_image_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_image_local_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    source_image_media_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_image_bytes: Mapped[int] = mapped_column(Integer, nullable=False)

    # Optional CBC context. Never changes the model status on its own
    # (intended_use.md §6.2).
    cbc_hb: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_mcv: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_mch: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_wbc: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_plt: Mapped[float | None] = mapped_column(Float, nullable=True)

    #: How the image was taken (device, stage XYZ, focus, calibration, scan);
    #: closed schema, validated against the image hash — services/acquisition.py.
    acquisition: Mapped[dict | None] = mapped_column(JSONDocument, nullable=True)

    #: Set when this case is one field of a multi-field scan (services/scans.py).
    #: The case itself stays an ordinary case with its own sealed evidence.
    scan_pk: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("scans.id", ondelete="RESTRICT"), nullable=True, index=True
    )
    field_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # --- Retention ---
    # A purged case keeps its row, its consensus colour and its audit trail —
    # the fact that the analysis happened is itself a record the laboratory
    # must not lose — but no longer holds any patient material.
    retention_state: Mapped[RetentionState] = mapped_column(
        _enum(RetentionState), default=RetentionState.ACTIVE, nullable=False
    )
    purged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    patient: Mapped[Patient] = relationship(back_populates="cases")
    # The worker needs the tenant to lay out HemoVault paths, so the case has
    # to be able to reach its organization without a second query.
    organization: Mapped[Organization] = relationship()
    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="case", order_by="Analysis.created_at"
    )
    reviews: Mapped[list["HumanReview"]] = relationship(
        back_populates="case", order_by="HumanReview.created_at"
    )


class Analysis(Base, TimestampMixin):
    """One Twin Brain execution over one case.

    PostgreSQL is the source of truth for `state`; Redis only carries the
    dispatch signal. A queued analysis that Redis lost is still recoverable by
    scanning this table.
    """

    __tablename__ = "analyses"
    __table_args__ = (
        Index("ix_analyses_state_created", "state", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    requested_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )

    state: Mapped[AnalysisState] = mapped_column(
        _enum(AnalysisState), default=AnalysisState.QUEUED, nullable=False
    )
    # Copied verbatim from twin_brain_report.fusion.status. Immutable.
    consensus_status: Mapped[ConsensusStatus | None] = mapped_column(
        _enum(ConsensusStatus), nullable=True
    )
    decision_quality: Mapped[str | None] = mapped_column(String(32), nullable=True)
    technical_agreement: Mapped[str | None] = mapped_column(String(32), nullable=True)
    manual_review_required: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    pytorch_state: Mapped[str | None] = mapped_column(String(32), nullable=True)
    keras_state: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # Governance fingerprints, so a result can be reproduced years later.
    model_registry_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    deployment_policy_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    analysis_fingerprint_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    twin_report_local_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    twin_report_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Worker bookkeeping
    claimed_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    case: Mapped[Case] = relationship(back_populates="analyses")
    bundle_revisions: Mapped[list["CaseBundleRevision"]] = relationship(
        back_populates="analysis", order_by="CaseBundleRevision.revision"
    )


class CaseBundleRevision(Base):
    """An immutable, hash-sealed Canonical Case Bundle revision.

    Append-only: a correction creates revision N+1 chained to N by SHA-256.
    There is no UPDATE or DELETE path anywhere in the API.
    """

    __tablename__ = "case_bundle_revisions"
    __table_args__ = (
        UniqueConstraint("case_pk", "revision", name="uq_bundle_case_revision"),
        CheckConstraint("revision >= 1", name="ck_bundle_revision_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    analysis_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )

    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    consensus_status: Mapped[ConsensusStatus] = mapped_column(
        _enum(ConsensusStatus), nullable=False
    )
    bundle_content_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    previous_bundle_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    bundle_local_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    bundle_object_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # The sealed document, queryable for Lab Radar without unpacking files.
    bundle_json: Mapped[dict] = mapped_column(JSONDocument, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    analysis: Mapped[Analysis] = relationship(back_populates="bundle_revisions")


class HumanReview(Base):
    """A clinician's decision on a case. Append-only.

    Disagreeing with the model is an expected and valuable outcome
    (intended_use.md §9.1); a review never rewrites the consensus colour.
    """

    __tablename__ = "human_reviews"
    __table_args__ = (
        Index("ix_reviews_case_created", "case_pk", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    analysis_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    reviewer_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    reviewer_role: Mapped[UserRole] = mapped_column(_enum(UserRole), nullable=False)

    decision: Mapped[ReviewDecision] = mapped_column(_enum(ReviewDecision), nullable=False)
    reason_code: Mapped[ReviewReasonCode] = mapped_column(
        _enum(ReviewReasonCode), nullable=False
    )
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Which evidence the reviewer acted on. Cell IDs reference the bundle.
    reviewed_cell_ids: Mapped[list | None] = mapped_column(JSONDocument, nullable=True)
    # Per-cell corrections destined for the Active Learning Queue. Never
    # retrains a model directly (intended_use.md §13).
    cell_corrections: Mapped[list | None] = mapped_column(JSONDocument, nullable=True)

    # The consensus colour at review time, snapshotted so a later re-analysis
    # cannot make the signed review look like it addressed a different result.
    consensus_status_at_review: Mapped[ConsensusStatus] = mapped_column(
        _enum(ConsensusStatus), nullable=False
    )
    bundle_content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    case: Mapped[Case] = relationship(back_populates="reviews")


class Alert(Base):
    """A model signal that demands human attention.

    Raised by the worker from the sealed consensus result, never by a user.
    An alert can be acknowledged and resolved, but its `severity` and `code`
    are facts about the analysis and stay fixed for its lifetime.
    """

    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_org_status_created", "organization_id", "status", "created_at"),
        Index("ix_alerts_case", "case_pk"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    analysis_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )

    severity: Mapped[AlertSeverity] = mapped_column(_enum(AlertSeverity), nullable=False)
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    consensus_status: Mapped[ConsensusStatus] = mapped_column(
        _enum(ConsensusStatus), nullable=False
    )
    evidence: Mapped[dict | None] = mapped_column(JSONDocument, nullable=True)

    status: Mapped[AlertStatus] = mapped_column(
        _enum(AlertStatus), default=AlertStatus.OPEN, nullable=False
    )
    acknowledged_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # A resolution must point at the review that justified it, so an alert can
    # never be closed by an unexplained click.
    resolving_review_pk: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("human_reviews.id", ondelete="RESTRICT"), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class AlertNotification(Base):
    """One attempt to reach a person about an alert (Panic Room, plan §8).

    Append-only, like the audit log. Together with the alert's own
    acknowledgement and resolution it answers "who was told, when, through
    what, and how long until someone looked". A failed delivery is kept too:
    a message that silently never arrived is what this table exists to expose.
    """

    __tablename__ = "alert_notifications"
    __table_args__ = (
        Index("ix_alert_notifications_alert_level", "alert_pk", "level"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    alert_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("alerts.id", ondelete="CASCADE"), nullable=False
    )
    #: 0 = first notice to the shift, 1.. = escalation steps.
    level: Mapped[int] = mapped_column(Integer, nullable=False)
    channel: Mapped[str] = mapped_column(String(16), nullable=False)
    #: Masked for display (``tg:…4821``, ``a***@lab.kz``); the key below is
    #: what identifies the recipient across sweeps.
    recipient: Mapped[str] = mapped_column(String(128), nullable=False)
    recipient_key: Mapped[str] = mapped_column(String(64), nullable=False)
    delivered: Mapped[bool] = mapped_column(Boolean, nullable=False)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class Scan(Base):
    """One slide scanned as many fields (plan §2, §6).

    Every field is an ordinary Case with its own sealed Case Bundle, review
    and alerts. The scan only groups them; its status and pooled counts are
    computed from the fields' sealed results on every read and are never
    stored, so nothing here can drift from the evidence or be edited.
    """

    __tablename__ = "scans"
    __table_args__ = (
        UniqueConstraint("organization_id", "scan_id", name="uq_scans_org_scan_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    scan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    sample_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    patient_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False
    )
    microscope_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stain: Mapped[str | None] = mapped_column(String(64), nullable=True)
    magnification: Mapped[str | None] = mapped_column(String(32), nullable=True)
    device_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    #: No more fields after this; until then the scan status is provisional.
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    patient: Mapped["Patient"] = relationship()


class Task(Base):
    """Work assigned to a person for one case."""

    __tablename__ = "tasks"
    __table_args__ = (
        Index("ix_tasks_org_status_priority", "organization_id", "status", "priority"),
        Index("ix_tasks_assignee_status", "assigned_to_user_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    alert_pk: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("alerts.id", ondelete="CASCADE"), nullable=True
    )

    task_type: Mapped[TaskType] = mapped_column(_enum(TaskType), nullable=False)
    priority: Mapped[TaskPriority] = mapped_column(
        _enum(TaskPriority), default=TaskPriority.NORMAL, nullable=False
    )
    status: Mapped[TaskStatus] = mapped_column(
        _enum(TaskStatus), default=TaskStatus.OPEN, nullable=False
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)

    # NULL means the task sits in the shared queue for the next available
    # clinician; auto-created tasks start there rather than guessing an owner.
    assigned_to_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )
    assigned_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )
    created_by: Mapped[str] = mapped_column(String(128), nullable=False)

    due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class FeedbackLabel(Base):
    """One clinician correction, queued for possible future training.

    Extracted from a review at submission time so corrections are queryable
    without unpacking review JSON. Reaching a training set needs a senior
    specialist's validation *and* a separate controlled retraining release:
    this table is an inbox, not a label store (intended_use.md §13).
    """

    __tablename__ = "feedback_labels"
    __table_args__ = (
        Index("ix_feedback_org_validation", "organization_id", "validation_status"),
        Index("ix_feedback_case_cell", "case_pk", "cell_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False
    )
    analysis_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), nullable=False, index=True
    )
    review_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("human_reviews.id", ondelete="CASCADE"), nullable=False, index=True
    )

    cell_id: Mapped[str] = mapped_column(String(64), nullable=False)
    target_task: Mapped[FeedbackTargetTask | None] = mapped_column(
        _enum(FeedbackTargetTask), nullable=True
    )
    reason_code: Mapped[ReviewReasonCode] = mapped_column(
        _enum(ReviewReasonCode), nullable=False
    )
    corrected_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)

    # What the models said, copied from the sealed bundle so the correction
    # keeps its context even after a re-analysis changes the current result.
    model_prediction: Mapped[dict | None] = mapped_column(JSONDocument, nullable=True)
    bundle_content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    reviewer_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    reviewer_role: Mapped[UserRole] = mapped_column(_enum(UserRole), nullable=False)

    validation_status: Mapped[FeedbackValidationStatus] = mapped_column(
        _enum(FeedbackValidationStatus),
        default=FeedbackValidationStatus.PENDING_VALIDATION,
        nullable=False,
    )
    validated_by_user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=True
    )
    validated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    validation_note: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class GoldenDatasetVersion(Base):
    """One immutable, versioned snapshot of accepted cell corrections.

    A version is created atomically after every crop and provenance hash has
    been checked.  There is intentionally no update timestamp or editable
    status: changing membership means creating the next version.
    """

    __tablename__ = "golden_dataset_versions"
    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "target_task",
            "version_number",
            name="uq_golden_dataset_task_version",
        ),
        UniqueConstraint(
            "organization_id",
            "dataset_id",
            name="uq_golden_dataset_org_id",
        ),
        Index("ix_golden_dataset_org_task", "organization_id", "target_task"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    dataset_id: Mapped[str] = mapped_column(String(96), nullable=False)
    target_task: Mapped[FeedbackTargetTask] = mapped_column(
        _enum(FeedbackTargetTask), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_version_pk: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("golden_dataset_versions.id", ondelete="RESTRICT"), nullable=True
    )
    ontology_version: Mapped[str] = mapped_column(
        String(32), default="1.0.0", nullable=False
    )

    item_count: Mapped[int] = mapped_column(Integer, nullable=False)
    patient_group_count: Mapped[int] = mapped_column(Integer, nullable=False)
    split_counts: Mapped[dict] = mapped_column(JSONDocument, nullable=False)
    class_counts: Mapped[dict] = mapped_column(JSONDocument, nullable=False)

    data_use_basis: Mapped[str] = mapped_column(String(64), nullable=False)
    license_reference: Mapped[str] = mapped_column(String(512), nullable=False)
    deidentified_attested: Mapped[bool] = mapped_column(Boolean, nullable=False)
    data_use_attested: Mapped[bool] = mapped_column(Boolean, nullable=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)

    manifest_sha256: Mapped[str] = mapped_column(
        String(64), nullable=False, index=True
    )
    manifest_storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    manifest_json: Mapped[dict] = mapped_column(JSONDocument, nullable=False)

    created_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class GoldenDatasetItem(Base):
    """One correction frozen into a Golden Dataset version."""

    __tablename__ = "golden_dataset_items"
    __table_args__ = (
        UniqueConstraint(
            "dataset_version_pk",
            "feedback_label_id",
            name="uq_golden_dataset_version_feedback",
        ),
        UniqueConstraint(
            "dataset_version_pk",
            "ordinal",
            name="uq_golden_dataset_version_ordinal",
        ),
        Index(
            "ix_golden_dataset_split_group",
            "dataset_version_pk",
            "split",
            "source_group_sha256",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    dataset_version_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("golden_dataset_versions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    feedback_label_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("feedback_labels.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    split: Mapped[str] = mapped_column(String(16), nullable=False)
    source_group_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    corrected_class: Mapped[str] = mapped_column(String(64), nullable=False)
    crop_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    pixel_tensor_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    crop_storage_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    snapshot: Mapped[dict] = mapped_column(JSONDocument, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ModelCandidate(Base):
    """Offline challenger metadata, kept outside the live Model Registry."""

    __tablename__ = "model_candidates"
    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "candidate_id",
            name="uq_model_candidate_org_id",
        ),
        UniqueConstraint(
            "organization_id",
            "model_id",
            "candidate_version",
            name="uq_model_candidate_version",
        ),
        Index("ix_model_candidate_org_status", "organization_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    candidate_id: Mapped[str] = mapped_column(String(96), nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), nullable=False)
    base_model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    base_checkpoint_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    base_registry_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    candidate_version: Mapped[str] = mapped_column(String(64), nullable=False)
    framework: Mapped[str] = mapped_column(String(64), nullable=False)
    stack: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_version_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("golden_dataset_versions.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    checkpoint_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    training_config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    locked_test_set_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    training_metrics: Mapped[dict] = mapped_column(JSONDocument, nullable=False)
    independent_test_metrics: Mapped[dict] = mapped_column(
        JSONDocument, nullable=False
    )
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[ModelCandidateStatus] = mapped_column(
        _enum(ModelCandidateStatus),
        default=ModelCandidateStatus.REGISTERED,
        nullable=False,
    )
    created_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    status_updated_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class ModelCandidateEvent(Base):
    """Append-only evidence for every candidate lifecycle transition."""

    __tablename__ = "model_candidate_events"
    __table_args__ = (
        Index("ix_model_candidate_event_created", "candidate_pk", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    candidate_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("model_candidates.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    from_status: Mapped[ModelCandidateStatus | None] = mapped_column(
        _enum(ModelCandidateStatus), nullable=True
    )
    to_status: Mapped[ModelCandidateStatus] = mapped_column(
        _enum(ModelCandidateStatus), nullable=False
    )
    evidence: Mapped[dict] = mapped_column(JSONDocument, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    actor_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class AuditLogEntry(Base):
    """Append-only audit trail. Written by services, read by auditors."""

    __tablename__ = "audit_log"
    __table_args__ = (
        Index("ix_audit_org_created", "organization_id", "created_at"),
        Index("ix_audit_entity", "entity_type", "entity_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=True
    )
    actor_type: Mapped[ActorType] = mapped_column(_enum(ActorType), nullable=False)
    actor_id: Mapped[str] = mapped_column(String(128), nullable=False)
    action: Mapped[AuditAction] = mapped_column(_enum(AuditAction), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[dict | None] = mapped_column(JSONDocument, nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class CouncilRun(Base):
    """One virtual-council pass over one sealed Case Bundle.

    Stored beside the bundle rather than inside it. The bundle is the record
    of what the models measured, sealed by a hash chain and marked
    `immutable_by_llm`; generated prose placed in that document would become
    indistinguishable, in provenance terms, from a measurement. Binding a run
    to `bundle_sha256` keeps the same guarantee the contract wants — an
    opinion is provably about one exact revision — while letting the council
    be re-run without minting a revision of the evidence.
    """

    __tablename__ = "council_runs"
    __table_args__ = (
        Index("ix_council_case_created", "case_pk", "created_at"),
        Index("ix_council_org_status", "organization_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    case_pk: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cases.id", ondelete="CASCADE"), nullable=False, index=True
    )
    requested_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )

    #: The exact bundle these opinions describe. A later revision makes this
    #: run visibly stale instead of quietly wrong.
    bundle_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[CouncilStatus] = mapped_column(_enum(CouncilStatus), nullable=False)

    #: Deterministic plan, agent opinions, safety verdict and reports, exactly
    #: as returned by the runner.
    result: Mapped[dict] = mapped_column(JSONDocument, nullable=False)

    input_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class PriorStudy(Base, TimestampMixin):
    """A laboratory result from before HemoScan, imported from CSV.

    Deliberately not a `Case`. A case is a smear image and everything derived
    from it — every image column on that table is NOT NULL, and inventing a
    placeholder image to carry a blood count would put a row that has no
    evidence into the same table as rows that do. Within a week nobody could
    tell which cases HemoScan had actually analysed.

    So a prior study is exactly what it claims to be: measured numbers, a date,
    and where they came from. It has no consensus colour, no bundle and no
    evidence chain, and the Time Machine renders it as a separate series for
    that reason. It gives the History Agent something real to compare against
    without ever being mistakable for something this system examined.
    """

    __tablename__ = "prior_studies"
    __table_args__ = (
        # One result per patient per collection time per source. Re-importing
        # the same export is a routine mistake, and it must not silently double
        # every point on the patient's timeline.
        UniqueConstraint(
            "organization_id",
            "patient_id",
            "collected_at",
            "source",
            name="uq_prior_studies_patient_time_source",
        ),
        Index("ix_prior_studies_patient_time", "patient_id", "collected_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    patient_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("patients.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    imported_by_user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT"), nullable=False
    )

    #: When the sample was taken, not when the row was imported.
    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    cbc_hb: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_mcv: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_mch: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_wbc: Mapped[float | None] = mapped_column(Float, nullable=True)
    cbc_plt: Mapped[float | None] = mapped_column(Float, nullable=True)

    #: Where the numbers came from — an analyser, a LIS, a paper archive. Part
    #: of the uniqueness key, so the same date from two systems is two records
    #: rather than a collision.
    source: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    note: Mapped[str] = mapped_column(String(512), nullable=False, default="")

    patient: Mapped[Patient] = relationship()


class AcademyAttempt(Base):
    """One answer in the Academy quiz (plan §13).

    Training, not clinical data: the cells come from the open bank in
    academy_bank/, never from a case. Kept so a trainee sees their own typical
    mistakes and the laboratory director sees the team's.
    """

    __tablename__ = "academy_attempts"
    __table_args__ = (Index("ix_academy_attempts_user_time", "user_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"), nullable=False)
    item_id: Mapped[str] = mapped_column(String(32), nullable=False)
    level: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The bank's label and the trainee's answer, both bank cell codes.
    cell: Mapped[str] = mapped_column(String(32), nullable=False)
    answer: Mapped[str] = mapped_column(String(32), nullable=False)
    correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
