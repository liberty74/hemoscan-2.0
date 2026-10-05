"""GPU inference worker.

Runs outside the web process on purpose: one Twin Brain pass occupies the GPU
for a long time, and a heavy model load inside uvicorn would stall every
request (steps.md Этап 3).

Concurrency is deliberately one. The pipeline runs PyTorch on `cuda:0`,
releases the CUDA cache, then runs Keras on CPU; a second concurrent pass
would put TensorFlow and PyTorch in contention over 4 GB of VRAM. Scaling out
means adding worker *hosts*, not threads.
"""

from __future__ import annotations

import logging
import hashlib
import os
import socket
import sys
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.base import SessionLocal
from ..db.enums import (
    ActorType,
    AnalysisState,
    AuditAction,
    CaseLifecycle,
    ConsensusStatus,
)
from ..db.models import Analysis, Case, CaseBundleRevision
from ..queue import QueueError, get_queue
from ..services import audit, workflow
from ..storage import StorageError, case_object_key, get_storage

logger = logging.getLogger(__name__)

# A crashed worker leaves an analysis mid-flight. After this long with no
# progress it is considered abandoned and retried.
STALE_CLAIM_TIMEOUT = timedelta(minutes=45)
# A Redis message can be lost; PostgreSQL is authoritative, so queued rows are
# swept back into the queue.
ORPHAN_QUEUE_DELAY = timedelta(minutes=2)
MAX_ATTEMPTS = 3


def _bootstrap_ml_imports() -> None:
    """Put the existing ML project on `sys.path`.

    `run_twin_brain_pipeline` imports its two supervisors as top-level modules
    from `scripts/`, so that directory has to be importable as well.
    """

    settings = get_settings()
    for root in (settings.project_root / "src", settings.project_root / "scripts"):
        resolved = str(root.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


class AnalysisWorker:
    def __init__(self, *, worker_id: str | None = None) -> None:
        self.settings = get_settings()
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}"
        self._stop = threading.Event()

    def request_stop(self) -> None:
        """Finish the current analysis, then exit."""

        self._stop.set()

    # --- main loop ---

    def run_forever(self) -> None:
        logger.info("Worker %s started. Concurrency: 1 (GPU-bound).", self.worker_id)
        queue = get_queue()
        last_sweep = datetime.min.replace(tzinfo=timezone.utc)

        while not self._stop.is_set():
            now = datetime.now(timezone.utc)
            if now - last_sweep > ORPHAN_QUEUE_DELAY:
                self._recover_orphans()
                last_sweep = now

            try:
                analysis_id = queue.dequeue(timeout_seconds=5)
            except QueueError as error:
                logger.warning("Queue unavailable (%s); falling back to database.", error)
                analysis_id = self.next_queued_analysis()
                if analysis_id is None:
                    self._stop.wait(self.settings.worker_poll_seconds)
                    continue

            if analysis_id is None:
                continue

            try:
                self.process(analysis_id)
            except Exception:
                # The loop must survive any single failure; the analysis row
                # already carries the error for the clinician to see.
                logger.exception("Unhandled failure while processing %s", analysis_id)

        logger.info("Worker %s stopped.", self.worker_id)

    # --- recovery ---

    def next_queued_analysis(self) -> uuid.UUID | None:
        with SessionLocal() as session:
            row = session.execute(
                select(Analysis.id)
                .where(Analysis.state == AnalysisState.QUEUED)
                .order_by(Analysis.created_at)
                .limit(1)
            ).scalar_one_or_none()
        return row

    def _recover_orphans(self) -> None:
        """Requeue work that Redis lost and reclaim abandoned in-flight runs."""

        now = datetime.now(timezone.utc)
        with SessionLocal() as session:
            stalled = (
                session.execute(
                    select(Analysis).where(
                        Analysis.state.in_(
                            [
                                AnalysisState.RUNNING_INFERENCE,
                                AnalysisState.BUILDING_BUNDLE,
                            ]
                        ),
                        Analysis.claimed_at < now - STALE_CLAIM_TIMEOUT,
                    )
                )
                .scalars()
                .all()
            )
            for analysis in stalled:
                if analysis.attempts >= MAX_ATTEMPTS:
                    self._fail(
                        session,
                        analysis,
                        f"Abandoned after {analysis.attempts} attempts "
                        "(worker did not finish).",
                    )
                else:
                    logger.warning("Reclaiming stalled analysis %s", analysis.id)
                    analysis.state = AnalysisState.QUEUED
                    analysis.claimed_by = None
                    analysis.claimed_at = None
            session.commit()

            orphaned = (
                session.execute(
                    select(Analysis.id).where(
                        Analysis.state == AnalysisState.QUEUED,
                        Analysis.created_at < now - ORPHAN_QUEUE_DELAY,
                        Analysis.claimed_at.is_(None),
                    )
                )
                .scalars()
                .all()
            )

        for analysis_id in orphaned:
            try:
                get_queue().enqueue(analysis_id)
            except QueueError:
                return

    # --- processing ---

    def process(self, analysis_id: uuid.UUID) -> None:
        with SessionLocal() as session:
            analysis = self._claim(session, analysis_id)
            if analysis is None:
                return
            case = session.get(Case, analysis.case_pk)
            if case is None:
                self._fail(session, analysis, "Case row is missing.")
                session.commit()
                return

            image_path = Path(case.source_image_local_path)
            case_id = case.case_id
            tenant_id = case.organization.tenant_id
            sample_id = case.sample_id
            pseudonym = case.patient.pseudonym
            microscope_id = case.microscope_id
            stain = case.stain
            magnification = case.magnification
            cbc = {
                "hb": case.cbc_hb,
                "mcv": case.cbc_mcv,
                "mch": case.cbc_mch,
                "wbc": case.cbc_wbc,
                "plt": case.cbc_plt,
            }
            organization_id = case.organization_id
            session.commit()

        if not image_path.is_file():
            with SessionLocal() as session:
                analysis = session.get(Analysis, analysis_id)
                self._fail(session, analysis, f"Source image is missing: {image_path}")
                session.commit()
            return

        logger.info("Analysis %s | case %s | Twin Brain start", analysis_id, case_id)
        try:
            report, artifacts = self._run_twin_brain(image_path)
        except Exception as error:
            with SessionLocal() as session:
                analysis = session.get(Analysis, analysis_id)
                self._fail(
                    session, analysis, f"Twin Brain failed: {type(error).__name__}: {error}"
                )
                session.commit()
            return

        # --- bundle ---
        with SessionLocal() as session:
            analysis = session.get(Analysis, analysis_id)
            analysis.state = AnalysisState.BUILDING_BUNDLE
            self._apply_report_facts(analysis, report, artifacts)
            session.commit()
            revision, previous_hash = self._next_revision(session, case_pk=analysis.case_pk)

        try:
            build = self._build_bundle(
                twin_report_path=Path(artifacts["report_json"]),
                case_id=case_id,
                sample_id=sample_id,
                pseudonym=pseudonym,
                microscope_id=microscope_id,
                tenant_id=tenant_id,
                revision=revision,
                previous_bundle_sha256=previous_hash,
                stain=stain,
                magnification=magnification,
                cbc=cbc,
            )
        except Exception as error:
            with SessionLocal() as session:
                analysis = session.get(Analysis, analysis_id)
                self._fail(
                    session,
                    analysis,
                    f"Case Bundle build failed: {type(error).__name__}: {error}",
                )
                session.commit()
            return

        bundle_json = self._read_bundle_json(build.bundle_json_path)
        try:
            object_key = self._publish_artifacts(
                tenant_id=tenant_id,
                case_id=case_id,
                revision=revision,
                bundle_dir=build.bundle_dir,
                bundle_json=bundle_json,
            )
        except (StorageError, OSError, ValueError) as error:
            with SessionLocal() as session:
                analysis = session.get(Analysis, analysis_id)
                self._fail(
                    session,
                    analysis,
                    "HemoVault publication failed; no completed result was "
                    f"published: {type(error).__name__}: {error}",
                )
                session.commit()
            return

        consensus = ConsensusStatus(build.bundle.consensus_summary.status)

        with SessionLocal() as session:
            analysis = session.get(Analysis, analysis_id)
            case = session.get(Case, analysis.case_pk)

            session.add(
                CaseBundleRevision(
                    organization_id=organization_id,
                    case_pk=case.id,
                    analysis_pk=analysis.id,
                    revision=revision,
                    consensus_status=consensus,
                    bundle_content_sha256=build.bundle.integrity.bundle_content_sha256,
                    previous_bundle_sha256=previous_hash,
                    bundle_local_path=str(build.bundle_json_path),
                    bundle_object_key=object_key,
                    bundle_json=bundle_json,
                )
            )

            analysis.state = AnalysisState.COMPLETED
            analysis.consensus_status = consensus
            analysis.finished_at = datetime.now(timezone.utc)
            analysis.error_message = None

            # The colour reaches the case only from here, copied from the
            # sealed bundle. No API path writes this field.
            case.consensus_status = consensus
            case.lifecycle_status = CaseLifecycle.READY_FOR_REVIEW

            audit.record(
                session,
                action=AuditAction.BUNDLE_PUBLISHED,
                entity_type="case_bundle_revision",
                entity_id=f"{case_id}#{revision}",
                organization_id=organization_id,
                actor_id=self.worker_id,
                actor_type=ActorType.SERVICE,
                payload={
                    "consensus_status": consensus.value,
                    "bundle_content_sha256": build.bundle.integrity.bundle_content_sha256,
                    "cells": len(build.bundle.cells_analysis),
                    "model_runs": len(build.bundle.model_runs),
                },
            )
            audit.record(
                session,
                action=AuditAction.ANALYSIS_COMPLETED,
                entity_type="analysis",
                entity_id=str(analysis.id),
                organization_id=organization_id,
                actor_id=self.worker_id,
                actor_type=ActorType.SERVICE,
                payload={"consensus_status": consensus.value},
            )

            # Alerts and tasks are consequences of the sealed result. Raised
            # here, inside the same transaction, so a Yellow or Red case can
            # never become visible without the work it obliges.
            alerts = workflow.raise_alerts_for_analysis(
                session,
                organization_id=organization_id,
                case_pk=case.id,
                case_id=case_id,
                analysis_pk=analysis.id,
                consensus=consensus,
                twin_report=report,
                actor_id=self.worker_id,
            )
            session.commit()

        if alerts:
            logger.warning(
                "Analysis %s | case %s | %s alert raised, manual review required",
                analysis_id,
                case_id,
                consensus.value,
            )

        logger.info(
            "Analysis %s | case %s | %s | revision %s published",
            analysis_id,
            case_id,
            consensus.value,
            revision,
        )

    # --- steps ---

    def _claim(self, session: Session, analysis_id: uuid.UUID) -> Analysis | None:
        """Atomically take ownership, or return None if someone else has it."""

        analysis = session.execute(
            select(Analysis)
            .where(Analysis.id == analysis_id, Analysis.state == AnalysisState.QUEUED)
            .with_for_update(skip_locked=True)
        ).scalar_one_or_none()
        if analysis is None:
            return None

        analysis.state = AnalysisState.RUNNING_INFERENCE
        analysis.claimed_by = self.worker_id
        analysis.claimed_at = datetime.now(timezone.utc)
        analysis.started_at = analysis.started_at or datetime.now(timezone.utc)
        analysis.attempts += 1

        audit.record(
            session,
            action=AuditAction.ANALYSIS_STARTED,
            entity_type="analysis",
            entity_id=str(analysis.id),
            organization_id=analysis.organization_id,
            actor_id=self.worker_id,
            actor_type=ActorType.SERVICE,
            payload={"attempt": analysis.attempts},
        )
        session.flush()
        return analysis

    def _run_twin_brain(self, image_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        # Imported lazily: pulling in torch and tensorflow costs tens of
        # seconds, which unit tests and the API must not pay.
        _bootstrap_ml_imports()
        from run_twin_brain_pipeline import run_twin_brain  # type: ignore[import-not-found]

        return run_twin_brain(
            image_path=image_path,
            output_root=self.settings.twin_brain_output_root,
            pytorch_device=self.settings.pytorch_device,
            keras_device=self.settings.keras_device,
            batch_size=self.settings.worker_batch_size,
            detector_confidence=self.settings.detector_confidence,
            match_iou=self.settings.match_iou,
            registry_path=self.settings.model_registry_path,
            policy_path=self.settings.deployment_policy_path,
        )

    def _build_bundle(
        self,
        *,
        twin_report_path: Path,
        case_id: str,
        sample_id: str,
        pseudonym: str,
        microscope_id: str,
        tenant_id: str,
        revision: int,
        previous_bundle_sha256: str | None,
        stain: str | None,
        magnification: str | None,
        cbc: dict[str, float | None],
    ):
        _bootstrap_ml_imports()
        from hemoscan.case_bundle import CaseBundleBuildConfig, CaseBundleBuilder

        return CaseBundleBuilder(
            CaseBundleBuildConfig(
                twin_report_path=twin_report_path,
                case_id=case_id,
                sample_id=sample_id,
                patient_pseudonym=pseudonym,
                microscope_id=microscope_id,
                # Scoped by tenant: case IDs are unique per organization, not
                # globally (uq_cases_org_case_id), so a flat layout would let
                # two laboratories' CASE-2026-000001 collide — and the builder
                # correctly refuses to overwrite a sealed revision, so the
                # second one would simply never publish. It also keeps live
                # output clear of the sample bundle committed to the repo.
                output_root=self.settings.case_bundle_output_root / tenant_id,
                tenant_id=tenant_id,
                bundle_revision=revision,
                previous_bundle_sha256=previous_bundle_sha256,
                magnification=magnification,
                stain=stain,
                hb=cbc.get("hb"),
                mcv=cbc.get("mcv"),
                mch=cbc.get("mch"),
                wbc=cbc.get("wbc"),
                plt=cbc.get("plt"),
            )
        ).build()

    @staticmethod
    def _read_bundle_json(path: Path) -> dict[str, Any]:
        import json

        return json.loads(path.read_text(encoding="utf-8"))

    def _next_revision(
        self, session: Session, *, case_pk: uuid.UUID
    ) -> tuple[int, str | None]:
        """Chain the new revision to the previous one by SHA-256."""

        previous = session.execute(
            select(CaseBundleRevision)
            .where(CaseBundleRevision.case_pk == case_pk)
            .order_by(CaseBundleRevision.revision.desc())
            .limit(1)
        ).scalar_one_or_none()
        if previous is None:
            return 1, None
        return previous.revision + 1, previous.bundle_content_sha256

    def _publish_artifacts(
        self,
        *,
        tenant_id: str,
        case_id: str,
        revision: int,
        bundle_dir: Path,
        bundle_json: dict[str, Any],
    ) -> str:
        """Mirror the complete sealed bundle and its evidence into HemoVault.

        A case is not allowed to become ``completed`` when its durable evidence
        is only partly present.  Uploads can be retried through a new analysis;
        silently publishing a green/yellow/red result without its evidence
        cannot be repaired or audited safely.
        """

        storage = get_storage()
        bundle_key = case_object_key(
            case_id, "case_bundle.json", tenant_id=tenant_id, revision=revision
        )

        for artifact in bundle_json.get("artifacts", []):
            if not isinstance(artifact, dict):
                raise StorageError("Malformed artifact declaration in Case Bundle.")
            relative_path = str(artifact.get("relative_path", ""))
            if not relative_path:
                raise StorageError("Artifact declaration has no relative path.")
            artifact_key = case_object_key(
                case_id,
                relative_path,
                tenant_id=tenant_id,
                revision=revision,
            )
            source = bundle_dir / relative_path
            if not source.is_file():
                raise StorageError(f"Artifact declared but missing on disk: {source}")
            if not source.resolve().is_relative_to(bundle_dir.resolve()):
                raise StorageError(f"Artifact resolves outside the sealed bundle: {source}")
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != artifact.get("sha256"):
                raise StorageError(f"Artifact failed sealed SHA-256 check: {source}")
            storage.put_file(
                artifact_key,
                source,
                content_type=str(artifact.get("media_type") or "application/octet-stream"),
            )

        # Publish the manifest last, once every declared artifact is durable.
        storage.put_file(
            bundle_key,
            bundle_dir / "case_bundle.json",
            content_type="application/json",
        )
        return bundle_key

    @staticmethod
    def _apply_report_facts(
        analysis: Analysis, report: dict[str, Any], artifacts: dict[str, Any]
    ) -> None:
        """Copy governance fingerprints from the immutable Twin Brain report."""

        metadata = report.get("metadata", {})
        fusion = report.get("fusion", {})
        runs = report.get("brain_runs", {})

        analysis.model_registry_sha256 = metadata.get("model_registry_sha256")
        analysis.deployment_policy_sha256 = metadata.get("deployment_policy_sha256")
        analysis.analysis_fingerprint_sha256 = report.get("analysis_fingerprint_sha256")
        analysis.decision_quality = fusion.get("decision_quality")
        analysis.technical_agreement = fusion.get("technical_agreement")
        analysis.manual_review_required = fusion.get("manual_review_required")
        analysis.pytorch_state = runs.get("pytorch", {}).get("state")
        analysis.keras_state = runs.get("keras", {}).get("state")
        analysis.twin_report_local_path = str(artifacts.get("report_json", ""))

    def _fail(self, session: Session, analysis: Analysis | None, message: str) -> None:
        if analysis is None:
            return
        logger.error("Analysis %s failed: %s", analysis.id, message)
        analysis.state = AnalysisState.FAILED
        analysis.error_message = message[:4000]
        analysis.finished_at = datetime.now(timezone.utc)

        case = session.get(Case, analysis.case_pk)
        if case is not None:
            # A failed run must never leave a stale colour looking current.
            case.lifecycle_status = CaseLifecycle.FAILED

        audit.record(
            session,
            action=AuditAction.ANALYSIS_FAILED,
            entity_type="analysis",
            entity_id=str(analysis.id),
            organization_id=analysis.organization_id,
            actor_id=self.worker_id,
            actor_type=ActorType.SERVICE,
            payload={"error": message[:1000], "attempt": analysis.attempts},
        )
