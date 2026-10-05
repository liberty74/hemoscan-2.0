"""Liveness and dependency checks."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ... import __version__
from ...db.base import get_session
from ...queue import QueueError, get_queue
from ...schemas import HealthOut
from ...storage import StorageError, get_storage

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(response: Response, session: Session = Depends(get_session)) -> HealthOut:
    try:
        session.execute(text("SELECT 1"))
        database_ok = True
    except SQLAlchemyError:
        database_ok = False

    queue = get_queue()
    redis_ok = queue.ping()
    try:
        depth = queue.depth() if redis_ok else None
    except QueueError:
        depth = None

    try:
        storage_ok = get_storage().exists("__healthcheck__") or True
    except StorageError:
        storage_ok = False

    healthy = database_ok and redis_ok and storage_ok
    if not healthy:
        # A degraded backend must fail its probe, otherwise an orchestrator
        # keeps routing uploads that will be dropped.
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthOut(
        status="ok" if healthy else "degraded",
        database=database_ok,
        redis=redis_ok,
        object_storage=storage_ok,
        queue_depth=depth,
        version=__version__,
    )
