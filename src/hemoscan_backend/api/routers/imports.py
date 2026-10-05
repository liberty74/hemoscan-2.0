"""Laboratory CSV imports (Stage 8).

Two files a laboratory already has: blood counts for samples HemoScan has
analysed, and the results that predate it.

Every endpoint here has a dry run, and the interface uses it first. An import
is one of the few operations in this system that writes clinical values in
bulk, and the cost of a wrong column mapping is a hundred patients with
somebody else's haemoglobin. Seeing what a file *would* do is cheap; undoing
what it did is not.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
from sqlalchemy.orm import Session

from ...db.base import get_session
from ...db.enums import ActorType, AuditAction
from ...db.models import User
from ...security import Permission
from ...services import audit, imports
from ..deps import client_ip, require

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/imports", tags=["imports"])

#: A laboratory export is a spreadsheet, not a data feed. Past a few thousand
#: rows this is almost certainly the wrong file, and reading it into memory to
#: find out is how an import endpoint becomes a denial of service.
MAX_IMPORT_BYTES = 4 * 1024 * 1024


def _read(upload: UploadFile) -> bytes:
    raw = upload.file.read(MAX_IMPORT_BYTES + 1)
    if len(raw) > MAX_IMPORT_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Файл больше {MAX_IMPORT_BYTES // (1024 * 1024)} МБ. "
                "Похоже, это не выгрузка ОАК — разделите файл или проверьте, тот ли он."
            ),
        )
    return raw


def _csv_response(body: str, filename: str) -> Response:
    # BOM on purpose: without it Excel opens a UTF-8 CSV as CP1251 and the
    # Cyrillic headers arrive as mojibake, which is exactly the confusion this
    # template exists to prevent.
    return Response(
        content=("﻿" + body).encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/templates/cbc", summary="Blank CBC import template")
def cbc_template(
    user: User = Depends(require(Permission.DATA_IMPORT)),
) -> Response:
    return _csv_response(imports.CBC_TEMPLATE, "hemoscan_cbc_template.csv")


@router.get("/templates/prior-studies", summary="Blank prior-studies template")
def prior_studies_template(
    user: User = Depends(require(Permission.DATA_IMPORT)),
) -> Response:
    return _csv_response(
        imports.PRIOR_STUDIES_TEMPLATE, "hemoscan_prior_studies_template.csv"
    )


@router.post("/cbc", summary="Import blood counts for existing cases")
def import_cbc(
    request: Request,
    file: Annotated[UploadFile, File(description="CSV export from the analyser or LIS.")],
    dry_run: Annotated[bool, Query(description="Validate and report without writing.")] = True,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.DATA_IMPORT)),
) -> dict:
    raw = _read(file)
    try:
        report = imports.apply_cbc(
            session,
            organization_id=user.organization_id,
            raw=raw,
            dry_run=dry_run,
        )
    except imports.ImportRejected as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error

    if report.applied:
        audit.record(
            session,
            action=AuditAction.CBC_IMPORTED,
            entity_type="organization",
            entity_id=str(user.organization_id),
            organization_id=user.organization_id,
            actor_id=str(user.id),
            actor_type=ActorType.USER,
            ip_address=client_ip(request),
            payload={
                "filename": file.filename,
                "rows": report.total_rows,
                "cases_updated": report.affected,
            },
        )
        session.commit()
    else:
        # A dry run must leave nothing behind, including the patient rows a
        # lookup might otherwise have created on the way.
        session.rollback()

    return report.as_dict()


@router.post("/prior-studies", summary="Import prior laboratory results")
def import_prior_studies(
    request: Request,
    file: Annotated[UploadFile, File(description="CSV of historical CBC results.")],
    dry_run: Annotated[bool, Query(description="Validate and report without writing.")] = True,
    session: Session = Depends(get_session),
    user: User = Depends(require(Permission.DATA_IMPORT)),
) -> dict:
    raw = _read(file)
    try:
        report = imports.apply_prior_studies(
            session,
            organization_id=user.organization_id,
            user_id=user.id,
            raw=raw,
            dry_run=dry_run,
        )
    except imports.ImportRejected as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
        ) from error

    if report.applied:
        audit.record(
            session,
            action=AuditAction.PRIOR_STUDIES_IMPORTED,
            entity_type="organization",
            entity_id=str(user.organization_id),
            organization_id=user.organization_id,
            actor_id=str(user.id),
            actor_type=ActorType.USER,
            ip_address=client_ip(request),
            payload={
                "filename": file.filename,
                "rows": report.total_rows,
                "studies_created": report.affected,
                "duplicates_skipped": report.duplicates,
            },
        )
        session.commit()
    else:
        session.rollback()

    return report.as_dict()
