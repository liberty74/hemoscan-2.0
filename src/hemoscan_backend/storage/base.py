"""Object storage interface.

Kept behind a Protocol so HemoVault can move from MinIO to S3, Azure Blob or
an on-premise store when a pilot laboratory requires it, without touching the
API or the worker.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol, runtime_checkable


class StorageError(Exception):
    """Raised when an object cannot be stored or retrieved."""


@runtime_checkable
class ObjectStorage(Protocol):
    """Versioned evidence store; integrity is checked against bundle hashes."""

    def put_file(self, key: str, path: Path, *, content_type: str) -> str:
        """Upload a local file and return its canonical storage URI."""

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> str:
        """Upload raw bytes and return the canonical storage URI."""

    def get_bytes(self, key: str) -> bytes:
        """Download an object."""

    def exists(self, key: str) -> bool:
        """Whether an object is present."""

    def delete(self, key: str) -> None:
        """Permanently remove an object, including retained versions.

        Used only by the retention policy. Nothing in the clinical workflow
        deletes evidence.
        """


_KEY_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def case_object_key(
    case_id: str, relative_path: str, *, tenant_id: str, revision: int | None = None
) -> str:
    """Build the bucket key for a case artifact.

    Case identifiers are unique only *inside* an organization.  The tenant is
    therefore part of every object key; without it, two laboratories can both
    create ``CASE-2026-000001`` and overwrite or read each other's evidence.

    ``relative_path`` mirrors the path recorded inside the Case Bundle.  It is
    validated as a relative object path so malformed metadata cannot escape
    the case prefix or alias a second artifact.
    """

    if not _KEY_SEGMENT.fullmatch(tenant_id):
        raise ValueError(f"Unsafe tenant id for object storage: {tenant_id!r}")
    if not _KEY_SEGMENT.fullmatch(case_id):
        raise ValueError(f"Unsafe case id for object storage: {case_id!r}")

    cleaned = relative_path.replace("\\", "/")
    parts = cleaned.split("/")
    if (
        not cleaned
        or cleaned.startswith("/")
        or any(not _KEY_SEGMENT.fullmatch(part) for part in parts)
    ):
        raise ValueError(f"Unsafe relative object path: {relative_path!r}")

    prefix = f"tenants/{tenant_id}/cases/{case_id}"
    if revision is not None:
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
            raise ValueError(f"Unsafe bundle revision: {revision!r}")
        prefix += f"/revisions/{revision:04d}"
    return f"{prefix}/{cleaned}"
