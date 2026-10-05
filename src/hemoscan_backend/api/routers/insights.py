"""Derived, read-only insights over a sealed Case Bundle.

Both endpoints recompute their answer from sealed evidence on every call and
store nothing: the precision report from the bundle JSON, the image passport
from the SHA-verified source image. Neither can change a model score, a
threshold or the consensus colour — there is no write path here at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from hemoscan.precision import (
    DEFAULT_CONFIDENCE,
    DEFAULT_TARGET_HALF_WIDTH,
    precision_report,
)
from hemoscan.quality import QualityGateError, assess_image_bytes

from ...db.base import get_session
from ...db.models import User
from ...security import Permission
from ...services import bundles
from ...storage import StorageError, case_object_key, get_storage
from ..deps import require
from .cases import _load_case

router = APIRouter(prefix="/api/cases", tags=["insights"])


def _revision(session: Session, case_pk, revision: int | None):
    try:
        return (
            bundles.get_revision(session, case_pk=case_pk, revision=revision)
            if revision is not None
            else bundles.latest_revision(session, case_pk=case_pk)
        )
    except bundles.BundleNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(error)
        ) from error


@router.get(
    "/{case_id}/precision",
    summary="Sampling precision of every share in the sealed bundle",
    response_model=dict,
)
def get_precision(
    case_id: str,
    revision: Annotated[int | None, Query(ge=1)] = None,
    confidence: Annotated[float, Query(gt=0.5, lt=0.999)] = DEFAULT_CONFIDENCE,
    target_half_width: Annotated[float, Query(ge=0.005, le=0.25)] = DEFAULT_TARGET_HALF_WIDTH,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.BUNDLE_READ)),
) -> dict[str, Any]:
    case = _load_case(session, user, case_id)
    row = _revision(session, case.id, revision)
    report = precision_report(
        row.bundle_json, confidence=confidence, target_half_width=target_half_width
    )
    report["bundle_revision"] = row.revision
    return report


@router.get(
    "/{case_id}/image-quality",
    summary="Quality Gate passport of the sealed source image",
    response_model=dict,
)
def get_image_quality(
    case_id: str,
    revision: Annotated[int | None, Query(ge=1)] = None,
    session: Session = Depends(get_session),
    # Reading the pixels is reading the artefact itself.
    user: User = Depends(require(Permission.ARTIFACT_READ)),
) -> dict[str, Any]:
    case = _load_case(session, user, case_id)
    row = _revision(session, case.id, revision)

    source = next(
        (
            artifact
            for artifact in row.bundle_json.get("artifacts", [])
            if isinstance(artifact, dict)
            and (
                artifact.get("kind") == "source_image"
                or artifact.get("artifact_id") == "ART-SOURCE-IMAGE"
            )
        ),
        None,
    )
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The sealed bundle declares no source image.",
        )

    relative_path = str(source.get("relative_path", ""))
    key = case_object_key(
        case.case_id,
        relative_path,
        tenant_id=case.organization.tenant_id,
        revision=row.revision,
    )
    try:
        payload = bundles.read_verified_artifact(
            get_storage(),
            key=key,
            local_path=Path(row.bundle_local_path).parent / relative_path,
            expected_sha256=str(source.get("sha256") or ""),
        )
    except (StorageError, OSError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Source image is unavailable or failed integrity verification.",
        ) from None

    try:
        report = assess_image_bytes(payload)
    except QualityGateError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error
    report["bundle_revision"] = row.revision
    report["source_image_sha256"] = source.get("sha256")
    return report
