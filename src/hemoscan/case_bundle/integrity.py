"""Canonical hashing, audit chaining and sealing for Case Bundle revisions."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from .models import ActorRef, AuditEvent, CanonicalCaseBundle


ZERO_SHA256 = "0" * 64
IMMUTABLE_SECTION_NAMES = (
    "schema_name",
    "schema_version",
    "bundle_id",
    "bundle_revision",
    "case_id",
    "sample_id",
    "patient_pseudonym",
    "tenant_id",
    "analysis_id",
    "privacy",
    "input",
    "clinical_context",
    "artifacts",
    "analysis_cycles",
    "model_runs",
    "detections",
    "cells_analysis",
    "patches_analysis",
    "supervisor_summary",
    "consensus_summary",
    "quality_summary",
)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Stable UTF-8 JSON used by the v1 integrity contract.

    This is deliberately named ``json_sort_keys_utf8_v1`` rather than RFC8785:
    Python's encoder provides a deterministic project-local canonicalization,
    but is not a full JSON Canonicalization Scheme implementation.
    """

    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _event_payload(
    *,
    event_id: str,
    sequence: int,
    timestamp: datetime,
    actor: ActorRef | Mapping[str, Any],
    action: str,
    target_refs: Sequence[str],
    details: Mapping[str, Any],
    previous_event_hash: str | None,
) -> dict[str, Any]:
    actor_payload = (
        actor.model_dump(mode="json")
        if isinstance(actor, ActorRef)
        else dict(actor)
    )
    details_payload = _jsonable(dict(details))
    payload_sha256 = canonical_sha256(details_payload)
    return {
        "event_id": event_id,
        "sequence": sequence,
        "timestamp": timestamp.isoformat(),
        "actor": actor_payload,
        "action": action,
        "target_refs": list(target_refs),
        "details": details_payload,
        "payload_sha256": payload_sha256,
        "previous_event_hash": previous_event_hash,
    }


def append_audit_event(
    events: Sequence[AuditEvent | Mapping[str, Any]],
    *,
    timestamp: datetime,
    actor: ActorRef | Mapping[str, Any],
    action: str,
    target_refs: Sequence[str] = (),
    details: Mapping[str, Any] | None = None,
) -> AuditEvent:
    """Create the next event without mutating earlier audit facts."""

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Audit timestamp must be timezone-aware")
    previous = events[-1] if events else None
    if isinstance(previous, AuditEvent):
        previous_hash = previous.event_hash
    elif isinstance(previous, Mapping):
        previous_hash = str(previous["event_hash"])
    else:
        previous_hash = None
    sequence = len(events) + 1
    event_id = f"EVT-{sequence:06d}"
    payload = _event_payload(
        event_id=event_id,
        sequence=sequence,
        timestamp=timestamp,
        actor=actor,
        action=action,
        target_refs=target_refs,
        details=details or {},
        previous_event_hash=previous_hash,
    )
    # Normalize datetimes and nested Pydantic values before hashing. Pydantic
    # serializes UTC as ``Z`` while ``datetime.isoformat()`` uses ``+00:00``;
    # hashing the pre-validation representation would therefore produce an
    # event that fails its own verification after model serialization.
    payload["event_hash"] = ZERO_SHA256
    normalized = AuditEvent.model_validate(payload).model_dump(mode="json")
    normalized.pop("event_hash")
    payload["event_hash"] = canonical_sha256(normalized)
    return AuditEvent.model_validate(payload)


def verify_audit_chain(
    events: Sequence[AuditEvent | Mapping[str, Any]],
) -> list[str]:
    errors: list[str] = []
    previous_hash: str | None = None
    previous_timestamp: datetime | None = None
    for expected_sequence, raw_event in enumerate(events, start=1):
        try:
            event = (
                raw_event
                if isinstance(raw_event, AuditEvent)
                else AuditEvent.model_validate(raw_event)
            )
        except Exception as error:  # Pydantic emits a rich validation error.
            errors.append(f"Audit event {expected_sequence} invalid: {error}")
            continue
        if event.sequence != expected_sequence:
            errors.append(
                f"Audit sequence gap: expected {expected_sequence}, got {event.sequence}"
            )
        if event.previous_event_hash != previous_hash:
            errors.append(
                f"Audit previous hash mismatch at sequence {expected_sequence}"
            )
        if previous_timestamp is not None and event.timestamp < previous_timestamp:
            errors.append(
                f"Audit timestamp moves backwards at sequence {expected_sequence}"
            )
        expected_payload_hash = canonical_sha256(event.details)
        if event.payload_sha256 != expected_payload_hash:
            errors.append(
                f"Audit payload hash mismatch at sequence {expected_sequence}"
            )
        event_payload = event.model_dump(mode="json")
        actual_hash = str(event_payload.pop("event_hash"))
        expected_event_hash = canonical_sha256(event_payload)
        if actual_hash != expected_event_hash:
            errors.append(
                f"Audit event hash mismatch at sequence {expected_sequence}"
            )
        previous_hash = actual_hash
        previous_timestamp = event.timestamp
    return errors


def artifact_manifest_sha256(payload: Mapping[str, Any]) -> str:
    artifacts = sorted(
        (_jsonable(item) for item in payload.get("artifacts", [])),
        key=lambda item: str(item.get("artifact_id", "")),
    )
    return canonical_sha256(artifacts)


def immutable_sections_sha256(payload: Mapping[str, Any]) -> str:
    frozen = {
        name: _jsonable(payload[name])
        for name in IMMUTABLE_SECTION_NAMES
        if name in payload
    }
    return canonical_sha256(frozen)


def bundle_content_sha256(payload: Mapping[str, Any]) -> str:
    neutralized = copy.deepcopy(_jsonable(payload))
    integrity = neutralized.setdefault("integrity", {})
    integrity["bundle_content_sha256"] = ZERO_SHA256
    return canonical_sha256(neutralized)


def seal_case_bundle(
    payload: Mapping[str, Any],
    *,
    sealed_at: datetime,
    previous_bundle_sha256: str | None = None,
) -> CanonicalCaseBundle:
    """Populate integrity fields, validate semantics and seal one revision."""

    if sealed_at.tzinfo is None or sealed_at.utcoffset() is None:
        raise ValueError("sealed_at must be timezone-aware")
    sealed = copy.deepcopy(_jsonable(payload))
    revision = int(sealed.get("bundle_revision", 0))
    if revision == 1 and previous_bundle_sha256 is not None:
        raise ValueError("Bundle revision 1 cannot have a previous bundle hash")
    if revision > 1 and previous_bundle_sha256 is None:
        raise ValueError("Bundle revisions after 1 require previous bundle SHA-256")
    audit_log = sealed.get("audit_log", [])
    if not audit_log:
        raise ValueError("A Case Bundle cannot be sealed without an audit log")
    audit_errors = verify_audit_chain(audit_log)
    if audit_errors:
        raise ValueError("Invalid audit chain: " + "; ".join(audit_errors))
    audit_head = str(audit_log[-1]["event_hash"])
    sealed["integrity"] = {
        "canonicalization": "json_sort_keys_utf8_v1",
        "hash_algorithm": "SHA-256",
        "artifact_manifest_sha256": ZERO_SHA256,
        "immutable_sections_sha256": ZERO_SHA256,
        "audit_chain_head_sha256": audit_head,
        "bundle_content_sha256": ZERO_SHA256,
        "previous_bundle_sha256": previous_bundle_sha256,
        "verification_status": "verified",
        "sealed_at": sealed_at.isoformat(),
        "signature": None,
    }
    # Validate and serialize once before hashing. Model defaults, tuples and
    # timezone-aware datetimes must be in their final JSON representation or
    # the sealed hashes would change immediately after Pydantic validation.
    normalized = CanonicalCaseBundle.model_validate(sealed).model_dump(mode="json")
    normalized["integrity"]["artifact_manifest_sha256"] = (
        artifact_manifest_sha256(normalized)
    )
    normalized["integrity"]["immutable_sections_sha256"] = (
        immutable_sections_sha256(normalized)
    )
    normalized["integrity"]["bundle_content_sha256"] = bundle_content_sha256(
        normalized
    )
    bundle = CanonicalCaseBundle.model_validate(normalized)
    errors = verify_case_bundle_integrity(bundle)
    if errors:
        raise ValueError("Case Bundle integrity failed: " + "; ".join(errors))
    return bundle


def verify_case_bundle_integrity(
    bundle: CanonicalCaseBundle | Mapping[str, Any],
) -> list[str]:
    payload = (
        bundle.model_dump(mode="json")
        if isinstance(bundle, CanonicalCaseBundle)
        else copy.deepcopy(_jsonable(bundle))
    )
    errors = verify_audit_chain(payload.get("audit_log", []))
    integrity = payload.get("integrity", {})
    revision = int(payload.get("bundle_revision", 0))
    previous_bundle_sha256 = integrity.get("previous_bundle_sha256")
    if revision == 1 and previous_bundle_sha256 is not None:
        errors.append("Bundle revision 1 cannot have a previous bundle hash")
    if revision > 1 and previous_bundle_sha256 is None:
        errors.append("Bundle revisions after 1 require previous bundle SHA-256")
    expected_artifacts = artifact_manifest_sha256(payload)
    if integrity.get("artifact_manifest_sha256") != expected_artifacts:
        errors.append("Artifact manifest SHA-256 mismatch")
    expected_immutable = immutable_sections_sha256(payload)
    if integrity.get("immutable_sections_sha256") != expected_immutable:
        errors.append("Immutable sections SHA-256 mismatch")
    audit_log = payload.get("audit_log", [])
    expected_head = audit_log[-1]["event_hash"] if audit_log else None
    if integrity.get("audit_chain_head_sha256") != expected_head:
        errors.append("Audit chain head SHA-256 mismatch")
    expected_bundle = bundle_content_sha256(payload)
    if integrity.get("bundle_content_sha256") != expected_bundle:
        errors.append("Bundle content SHA-256 mismatch")
    return errors
