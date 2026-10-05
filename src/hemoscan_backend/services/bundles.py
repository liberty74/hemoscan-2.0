"""Read access to published Case Bundles.

Bundles are read-only here by design. Publication happens only in the worker,
and a revision is never mutated after it is sealed.
"""

from __future__ import annotations

import uuid
import hashlib
import re
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import CaseBundleRevision
from ..storage import ObjectStorage, StorageError


_SHA256 = re.compile(r"[0-9a-f]{64}")


class BundleNotFound(LookupError):
    """Raised when a case has no published bundle revision."""


def latest_revision(session: Session, *, case_pk: uuid.UUID) -> CaseBundleRevision:
    revision = session.execute(
        select(CaseBundleRevision)
        .where(CaseBundleRevision.case_pk == case_pk)
        .order_by(CaseBundleRevision.revision.desc())
        .limit(1)
    ).scalar_one_or_none()
    if revision is None:
        raise BundleNotFound("This case has no published Case Bundle yet.")
    return revision


def get_revision(
    session: Session, *, case_pk: uuid.UUID, revision: int
) -> CaseBundleRevision:
    row = session.execute(
        select(CaseBundleRevision).where(
            CaseBundleRevision.case_pk == case_pk,
            CaseBundleRevision.revision == revision,
        )
    ).scalar_one_or_none()
    if row is None:
        raise BundleNotFound(f"Case Bundle revision {revision} does not exist.")
    return row


def find_artifact(bundle_json: dict[str, Any], artifact_id: str) -> dict[str, Any]:
    """Locate one artifact descriptor inside a sealed bundle."""

    for artifact in bundle_json.get("artifacts", []):
        if isinstance(artifact, dict) and artifact.get("artifact_id") == artifact_id:
            return artifact
    raise BundleNotFound(f"Artifact {artifact_id!r} is not part of this Case Bundle.")


def read_verified_artifact(
    storage: ObjectStorage, *, key: str, local_path: Path, expected_sha256: str
) -> bytes:
    """Return only bytes matching the hash sealed into the bundle.

    A stale, overwritten or corrupted remote object can be recovered from a
    matching local copy. Neither location is trusted without checking bytes.
    """

    if not _SHA256.fullmatch(expected_sha256):
        raise StorageError("Sealed artifact has no valid SHA-256 digest.")

    try:
        remote = storage.get_bytes(key)
        if hashlib.sha256(remote).hexdigest() == expected_sha256:
            return remote
    except StorageError:
        pass

    if local_path.is_file():
        local = local_path.read_bytes()
        if hashlib.sha256(local).hexdigest() == expected_sha256:
            return local

    raise StorageError("Sealed artifact is unavailable or failed SHA-256 verification.")
