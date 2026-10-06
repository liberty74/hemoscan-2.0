"""Downloading a case as a document (Stage 8).

Three formats from one sealed source. JSON is the Case Bundle itself; HTML is
an evidence report rendered from it; PDF is that same HTML printed by the
browser, which is why there is no PDF endpoint — a second layout engine on the
server would produce a document that differs from what the clinician saw.

Nothing here runs a model or calls the council. An export that could disagree
with the case screen would not be an archive of the case.

Every download is audited. A case leaving HemoVault as a file is exactly the
event an auditor needs recorded, and it is the one action here that cannot be
undone once the file exists.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ...db.base import get_session
from ...db.enums import ActorType, AuditAction
from ...db.models import Case, User
from ...security import Permission, can_read_every_case, has_permission
from ...services import audit, bundles, exporting, report_i18n
from ...storage import StorageError, case_object_key, get_storage
from ..deps import client_ip, require

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/cases", tags=["exports"])


def _load_case(session: Session, user: User, case_id: str) -> Case:
    query = (
        select(Case)
        .where(Case.organization_id == user.organization_id, Case.case_id == case_id)
        .options(selectinload(Case.patient))
    )
    if not can_read_every_case(user.role):
        query = query.where(Case.created_by_user_id == user.id)
    case = session.execute(query).scalar_one_or_none()
    if case is None:
        # 404 rather than 403: an invisible case must not be distinguishable
        # from a nonexistent one.
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Кейс не найден.")
    return case


def _revision(session: Session, case: Case, revision: int | None):
    try:
        return (
            bundles.get_revision(session, case_pk=case.id, revision=revision)
            if revision is not None
            else bundles.latest_revision(session, case_pk=case.id)
        )
    except bundles.BundleNotFound as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "По кейсу нет опубликованного Case Bundle — выгружать нечего. "
                "Дождитесь завершения анализа."
            ),
        ) from error


def _record(request: Request, session: Session, user: User, case: Case, row, fmt: str) -> None:
    audit.record(
        session,
        action=AuditAction.CASE_EXPORTED,
        entity_type="case",
        entity_id=case.case_id,
        organization_id=user.organization_id,
        actor_id=str(user.id),
        actor_type=ActorType.USER,
        ip_address=client_ip(request),
        payload={
            "format": fmt,
            "revision": row.revision,
            "bundle_sha256": row.bundle_content_sha256,
        },
    )
    session.commit()


@router.get(
    "/{case_id}/export/bundle.json",
    summary="Download the sealed Case Bundle as a file",
)
def export_bundle(
    case_id: str,
    request: Request,
    revision: Annotated[int | None, Query(ge=1)] = None,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.BUNDLE_READ)),
) -> Response:
    case = _load_case(session, user, case_id)
    row = _revision(session, case, revision)
    _record(request, session, user, case, row, "json")

    # Served verbatim, indented for a human opening it in an editor. Re-encoding
    # cannot change the content hash the bundle carries, but sorting keys would
    # make byte-for-byte comparison against HemoVault fail, so key order is left
    # exactly as sealed.
    payload = json.dumps(row.bundle_json, ensure_ascii=False, indent=2).encode("utf-8")
    return Response(
        content=payload,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{case.case_id}_r{row.revision}_bundle.json"'
            ),
            "X-HemoScan-Bundle-SHA256": row.bundle_content_sha256,
        },
    )


@router.get(
    "/{case_id}/export/report.html",
    summary="Download a self-contained evidence report",
)
def export_report(
    case_id: str,
    request: Request,
    revision: Annotated[int | None, Query(ge=1)] = None,
    lang: Annotated[Literal["ru", "kk"], Query(description="Report language")] = "ru",
    session: Session = Depends(get_session),
    # Embeds crops and the annotated smear, so it needs the artifact right as
    # well as the bundle right. A role that may not open an image must not
    # receive one wrapped in a document.
    user: User = Depends(require(Permission.BUNDLE_READ)),
) -> Response:
    if not has_permission(user.role, Permission.ARTIFACT_READ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Роль «{user.role.value}» не может читать артефакты, а отчёт "
                "содержит кропы и снимок мазка. Доступна выгрузка bundle.json."
            ),
        )

    case = _load_case(session, user, case_id)
    row = _revision(session, case, revision)
    storage = get_storage()
    local_root = Path(row.bundle_local_path).parent
    artifact_hashes = {
        str(item["relative_path"]): str(item.get("sha256") or "")
        for item in row.bundle_json.get("artifacts", [])
        if isinstance(item, dict) and item.get("relative_path")
    }

    def fetch(relative_path: str) -> tuple[bytes, str] | None:
        """Artifact bytes, or None when they cannot be reached.

        Falls back to the worker's local copy exactly as the artifact endpoint
        does, so a storage outage degrades the pictures rather than the report.
        """
        if not relative_path:
            return None
        try:
            return bundles.read_verified_artifact(
                storage,
                key=case_object_key(
                    case.case_id,
                    relative_path,
                    tenant_id=case.organization.tenant_id,
                    revision=row.revision,
                ),
                local_path=local_root / relative_path,
                expected_sha256=artifact_hashes.get(relative_path, ""),
            ), ""
        except (StorageError, OSError):
            logger.warning(
                "Artifact %s unavailable or unverified for export of %s",
                relative_path,
                case.case_id,
            )
            return None

    document = exporting.build_html_report(
        row.bundle_json,
        fetch_artifact=fetch,
        generated_by=f"{user.email} ({user.role.value})",
    )
    if lang == "kk":
        document = report_i18n.translate_html(document)
    _record(request, session, user, case, row, "html")

    return Response(
        content=document.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={
            # `inline` on purpose: the PDF is produced by opening this and
            # printing it, which an attachment disposition would prevent.
            "Content-Disposition": (
                f'inline; filename="{case.case_id}_r{row.revision}_report{"_kk" if lang == "kk" else ""}.html"'
            ),
            "X-HemoScan-Bundle-SHA256": row.bundle_content_sha256,
        },
    )
