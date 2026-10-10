"""FastAPI application entry point.

    uvicorn hemoscan_backend.api.main:app --reload --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .. import __version__
from ..config import get_settings
from ..schemas import RESEARCH_ONLY_NOTICE
from ..storage import StorageError, get_storage
from .routers import (
    academy,
    analytics,
    audit,
    auth,
    camera,
    council,
    cases,
    exports,
    feedback,
    health,
    imports,
    insights,
    live,
    ops,
    quality,
    reference_cells,
    retention,
    reviews,
    scans,
    workflow,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    if settings.jwt_secret.startswith("change-me"):
        # Loud, but not fatal: local development must still work out of the box.
        logger.warning(
            "HEMOSCAN_JWT_SECRET is still the default development value. "
            "Generate a real secret before any shared or pilot deployment."
        )

    try:
        get_storage().ensure_bucket()
    except StorageError as error:
        logger.warning("HemoVault bucket is not reachable at startup: %s", error)

    yield


app = FastAPI(
    title="HemoScan LabOS API",
    version=__version__,
    summary="Research decision-support API for peripheral blood smear analysis.",
    description=(
        f"{RESEARCH_ONLY_NOTICE}\n\n"
        "The deterministic Consensus Engine owns the Green/Yellow/Red status. "
        "No endpoint in this API can change it, and no LLM agent or human "
        "review may override a valid Red signal. Human reviews and audit "
        "entries are append-only.\n\n"
        "See `docs/product/intended_use.md` for the full product boundary."
    ),
    lifespan=lifespan,
)

# The Command Center frontend is a separate origin during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(ops.router)
app.include_router(auth.router)
app.include_router(camera.router)
app.include_router(cases.router)
app.include_router(scans.router)
app.include_router(reviews.router)
app.include_router(workflow.router)
app.include_router(feedback.router)
app.include_router(audit.router)
app.include_router(retention.router)
app.include_router(analytics.router)
app.include_router(council.router)
app.include_router(imports.router)
app.include_router(exports.router)
# HemoScan 2.0: read-only insights, the pre-flight Quality Gate and LIVE flow analysis.
app.include_router(insights.router)
app.include_router(quality.router)
app.include_router(live.router)
app.include_router(academy.router)
# HemoAtlas reference cells next to a doubtful white cell (plan 15.1).
app.include_router(reference_cells.router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {
        "service": "HemoScan LabOS API",
        "version": __version__,
        "docs": "/docs",
        "notice": RESEARCH_ONLY_NOTICE,
    }
