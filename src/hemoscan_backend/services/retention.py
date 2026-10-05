"""Data retention and purge.

Purging removes patient material — image, crops, bundle artifacts — while
keeping the case row, its consensus colour and its audit trail. The fact that
an analysis happened, and what it concluded, is itself a record a laboratory
must not lose; the pixels are what a retention policy is about.

This is deletion, not cryptographic shredding: objects are removed from
storage and from the database. If a backup predates the purge, the material
still exists there, which is why `scripts/backup_hemovault.py` documents a
retention period for backups too.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.enums import ActorType, AuditAction, CaseLifecycle, RetentionState
from ..db.models import Case, CaseBundleRevision, Organization
from ..storage import StorageError, case_object_key, get_storage
from . import audit


@dataclass
class PurgeReport:
    dry_run: bool
    purged_case_ids: list[str] = field(default_factory=list)
    purged_objects: int = 0
    errors: list[str] = field(default_factory=list)


def eligible_cases(
    session: Session, *, organization: Organization, now: datetime | None = None
) -> list[Case]:
    """Closed cases past the organization's retention window.

    Only closed cases qualify: an open case is still clinical work in
    progress, and a retention timer must never delete evidence a clinician
    has not yet seen.
    """

    if organization.retention_days is None:
        return []

    moment = now or datetime.now(timezone.utc)
    cutoff = moment - timedelta(days=organization.retention_days)
    return (
        session.execute(
            select(Case).where(
                Case.organization_id == organization.id,
                Case.retention_state == RetentionState.ACTIVE,
                Case.lifecycle_status == CaseLifecycle.CLOSED,
                Case.closed_at.is_not(None),
                Case.closed_at < cutoff,
            )
        )
        .scalars()
        .all()
    )


def purge_case(
    session: Session,
    *,
    case: Case,
    actor_id: str,
    actor_type: ActorType = ActorType.SERVICE,
    dry_run: bool = False,
) -> int:
    """Remove every artifact belonging to one case. Returns the object count."""

    storage = get_storage()
    revisions = (
        session.execute(
            select(CaseBundleRevision).where(CaseBundleRevision.case_pk == case.id)
        )
        .scalars()
        .all()
    )

    tenant_id = case.organization.tenant_id
    case_prefix = f"tenants/{tenant_id}/cases/{case.case_id}/"
    if not case.source_image_key.startswith(case_prefix):
        raise StorageError(
            "Legacy or foreign source-image key requires audited migration "
            "before retention can certify a complete purge."
        )
    keys: set[str] = {case.source_image_key}
    for revision in revisions:
        expected_bundle_key = case_object_key(
            case.case_id,
            "case_bundle.json",
            tenant_id=tenant_id,
            revision=revision.revision,
        )
        if revision.bundle_object_key != expected_bundle_key:
            raise StorageError(
                "Legacy or foreign bundle key requires audited migration "
                "before retention can certify a complete purge."
            )
        keys.add(expected_bundle_key)
        for artifact in revision.bundle_json.get("artifacts", []):
            if isinstance(artifact, dict) and artifact.get("relative_path"):
                keys.add(
                    case_object_key(
                        case.case_id,
                        str(artifact["relative_path"]),
                        tenant_id=tenant_id,
                        revision=revision.revision,
                    )
                )

    if dry_run:
        return len(keys)

    removed = 0
    deletion_errors: list[str] = []
    for key in sorted(keys):
        try:
            # A delete marker can hide old S3 versions from HEAD/exists.
            # Always ask the storage adapter to remove all versions.
            was_visible = storage.exists(key)
            storage.delete(key)
            if was_visible:
                removed += 1
        except StorageError as error:
            # Some keys may already be gone, which is safe and retryable.  The
            # database must stay ACTIVE until *all* durable patient material is
            # confirmed deleted; otherwise the next retention run skips a case
            # whose pixels still exist.
            deletion_errors.append(f"{key}: {error}")

    if deletion_errors:
        raise StorageError(
            "HemoVault purge was incomplete; the case remains active for retry: "
            + "; ".join(deletion_errors)
        )

    local_image = Path(case.source_image_local_path)
    if local_image.is_file():
        local_image.unlink(missing_ok=True)

    for revision in revisions:
        local_bundle = Path(revision.bundle_local_path)
        if local_bundle.is_file():
            _remove_tree(local_bundle.parent)
        # The sealed document is replaced by a tombstone that keeps the
        # integrity hashes, so the audit chain remains verifiable.
        revision.bundle_json = {
            "purged": True,
            "case_id": case.case_id,
            "schema_version": revision.bundle_json.get("schema_version"),
            "consensus_summary": {"status": revision.consensus_status.value},
            "bundle_content_sha256": revision.bundle_content_sha256,
            "previous_bundle_sha256": revision.previous_bundle_sha256,
            "artifacts": [],
            "note": "Patient material purged under the organization's retention policy.",
        }

    case.retention_state = RetentionState.PURGED
    case.purged_at = datetime.now(timezone.utc)

    audit.record(
        session,
        action=AuditAction.RETENTION_PURGED,
        entity_type="case",
        entity_id=case.case_id,
        organization_id=case.organization_id,
        actor_id=actor_id,
        actor_type=actor_type,
        payload={
            "objects_removed": removed,
            "revisions": len(revisions),
            "closed_at": case.closed_at.isoformat() if case.closed_at else None,
        },
    )
    return removed


def _remove_tree(directory: Path) -> None:
    import shutil

    if directory.is_dir():
        shutil.rmtree(directory)


def apply_retention(
    session: Session,
    *,
    organization: Organization,
    actor_id: str,
    dry_run: bool = False,
    now: datetime | None = None,
) -> PurgeReport:
    report = PurgeReport(dry_run=dry_run)
    for case in eligible_cases(session, organization=organization, now=now):
        try:
            with session.begin_nested():
                removed = purge_case(
                    session, case=case, actor_id=actor_id, dry_run=dry_run
                )
            report.purged_objects += removed
            report.purged_case_ids.append(case.case_id)
        except Exception as error:  # noqa: BLE001
            report.errors.append(f"{case.case_id}: {type(error).__name__}: {error}")
    if not dry_run:
        session.commit()
    return report
