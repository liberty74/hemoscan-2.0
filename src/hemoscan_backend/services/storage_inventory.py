"""Read-only inventory of pre-isolation HemoVault keys.

This is a migration planning tool. A key match does not prove that the bytes
belong to a case; copying or deleting legacy objects still requires checking
the sealed hashes, including older S3 versions when keys collided.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.enums import RetentionState
from ..db.models import Case, CaseBundleRevision, Organization
from ..storage import case_object_key


_SUFFIXES = {"image/jpeg": ".jpeg", "image/png": ".png", "image/tiff": ".tiff"}


def inventory_storage_keys(session: Session, *, tenant_id: str | None = None) -> dict[str, Any]:
    source_query = (
        select(
            Case.id, Case.case_id, Organization.tenant_id,
            Case.source_image_key, Case.source_image_media_type,
        )
        .join(Organization, Organization.id == Case.organization_id)
        .where(Case.retention_state == RetentionState.ACTIVE)
    )
    bundle_query = (
        select(
            Case.id, Case.case_id, Organization.tenant_id,
            CaseBundleRevision.revision, CaseBundleRevision.bundle_object_key,
        )
        .join(Organization, Organization.id == Case.organization_id)
        .join(CaseBundleRevision, CaseBundleRevision.case_pk == Case.id)
        .where(Case.retention_state == RetentionState.ACTIVE)
    )
    if tenant_id is not None:
        source_query = source_query.where(Organization.tenant_id == tenant_id)
        bundle_query = bundle_query.where(Organization.tenant_id == tenant_id)

    records: list[dict[str, Any]] = []
    for pk, case_id, tenant, key, media_type in session.execute(source_query):
        suffix = _SUFFIXES.get(media_type)
        expected = (
            case_object_key(case_id, f"artifacts/input/source{suffix}", tenant_id=tenant)
            if suffix else None
        )
        records.append({
            "case_pk": str(pk), "tenant_id": tenant, "case_id": case_id,
            "kind": "source", "revision": None,
            "current_key": key, "expected_key": expected,
        })
    for pk, case_id, tenant, revision, key in session.execute(bundle_query):
        records.append({
            "case_pk": str(pk), "tenant_id": tenant, "case_id": case_id,
            "kind": "bundle", "revision": revision,
            "current_key": key,
            "expected_key": case_object_key(
                case_id, "case_bundle.json", tenant_id=tenant, revision=revision,
            ),
        })

    owners: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = record["current_key"]
        if key:
            owners[key].append(record)
        record["status"] = (
            "missing_key" if not key else
            "unsupported_media_type" if record["expected_key"] is None else
            "scoped" if key == record["expected_key"] else
            "migration_required"
        )

    collisions = [
        {"current_key": key, "references": references}
        for key, references in sorted(owners.items())
        if len(references) > 1
    ]
    return {
        "read_only": True,
        "object_bytes_verified": False,
        "scope_tenant_id": tenant_id,
        "note": (
            "Metadata inventory only. Verify each sealed artifact hash before copying. "
            "Tenant filtering cannot detect collisions with excluded tenants. "
            "Legacy originals and versions must not be deleted from this report alone."
        ),
        "records_checked": len(records),
        "migration_records": sum(record["status"] != "scoped" for record in records),
        "colliding_keys": len(collisions),
        "records": sorted(records, key=lambda item: (
            item["tenant_id"], item["case_id"], item["revision"] or 0,
        )),
        "collisions": collisions,
    }
