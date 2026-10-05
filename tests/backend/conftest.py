"""Fixtures for the backend safety tests.

The suite runs entirely in-process: SQLite in memory, a fake object store and
a fake queue. It exercises the workflow rules that protect the Consensus
Engine, so it must stay runnable without Docker, PostgreSQL or a GPU.
"""

from __future__ import annotations

import io
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.api import main as api_main  # noqa: E402
from hemoscan_backend.api.routers import cases as cases_router  # noqa: E402
from hemoscan_backend.api.routers import feedback as feedback_router  # noqa: E402
from hemoscan_backend.services import intake as intake_service  # noqa: E402
from hemoscan_backend.services import retention as retention_service  # noqa: E402
from hemoscan_backend.db.base import Base, get_session  # noqa: E402
from hemoscan_backend.db.enums import (  # noqa: E402
    AnalysisState,
    CaseLifecycle,
    ConsensusStatus,
    UserRole,
)
from hemoscan_backend.db.models import (  # noqa: E402
    Analysis,
    Case,
    CaseBundleRevision,
    Organization,
    Patient,
    User,
)
from hemoscan_backend.security import hash_password  # noqa: E402

from _credentials import TEST_PASSWORD  # noqa: E402,F401  re-exported for fixtures


class FakeStorage:
    """In-memory stand-in for MinIO."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail = False
        self.fail_delete_keys: set[str] = set()

    def put_file(self, key: str, path: Path, *, content_type: str) -> str:
        if self.fail:
            from hemoscan_backend.storage import StorageError

            raise StorageError("injected storage failure")
        self.objects[key] = Path(path).read_bytes()
        return f"hemovault://test/{key}"

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> str:
        self.objects[key] = data
        return f"hemovault://test/{key}"

    def get_bytes(self, key: str) -> bytes:
        from hemoscan_backend.storage import StorageError

        if key not in self.objects:
            raise StorageError(f"missing {key}")
        return self.objects[key]

    def exists(self, key: str) -> bool:
        return key in self.objects

    def delete(self, key: str) -> None:
        if key in self.fail_delete_keys:
            from hemoscan_backend.storage import StorageError

            raise StorageError("injected delete failure")
        self.objects.pop(key, None)

    def ensure_bucket(self) -> None:
        return None


class FakeQueue:
    def __init__(self) -> None:
        self.enqueued: list[uuid.UUID] = []

    def enqueue(self, analysis_id: uuid.UUID) -> None:
        self.enqueued.append(analysis_id)

    def depth(self) -> int:
        return len(self.enqueued)

    def ping(self) -> bool:
        return True


@pytest.fixture(autouse=True)
def reset_login_throttle():
    """Brute-force counters are process-wide; every test starts clean."""

    from hemoscan_backend.security.throttle import get_throttle

    get_throttle().reset()
    yield
    get_throttle().reset()


@pytest.fixture
def engine():
    # StaticPool keeps every connection pointed at the same in-memory database.
    db = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(db, "connect")
    def _enable_foreign_keys(dbapi_connection, _record):
        # SQLite ignores foreign keys unless asked, which would let a test
        # pass while violating a constraint PostgreSQL would reject.
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(db)
    yield db
    db.dispose()


@pytest.fixture
def session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@pytest.fixture
def storage(monkeypatch):
    fake = FakeStorage()
    # `services.intake` owns the upload path now — both the endpoint and the
    # watch-folder worker go through it — so the fake has to be installed
    # there as well, or a storage failure is injected somewhere nothing calls.
    monkeypatch.setattr(intake_service, "get_storage", lambda: fake)
    monkeypatch.setattr(retention_service, "get_storage", lambda: fake)
    monkeypatch.setattr(cases_router, "get_storage", lambda: fake)
    monkeypatch.setattr(feedback_router, "get_storage", lambda: fake)
    monkeypatch.setattr(api_main, "get_storage", lambda: fake)
    return fake


@pytest.fixture
def queue(monkeypatch):
    fake = FakeQueue()
    monkeypatch.setattr(intake_service, "get_queue", lambda: fake)
    monkeypatch.setattr(cases_router, "get_queue", lambda: fake)
    return fake


@pytest.fixture
def client(session_factory, storage, queue, tmp_path, monkeypatch):
    from hemoscan_backend.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(
        type(settings), "uploads_dir", property(lambda _self: tmp_path / "uploads")
    )

    def override_session():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    api_main.app.dependency_overrides[get_session] = override_session
    with TestClient(api_main.app) as test_client:
        yield test_client
    api_main.app.dependency_overrides.clear()


@pytest.fixture
def organization(session_factory) -> Organization:
    with session_factory() as db:
        org = Organization(tenant_id="LAB-TEST", display_name="Test Laboratory")
        db.add(org)
        db.commit()
        db.refresh(org)
        return org


@pytest.fixture
def make_user(session_factory, organization):
    def factory(role: UserRole, *, email: str | None = None, org: Organization | None = None):
        target_org = org or organization
        with session_factory() as db:
            user = User(
                organization_id=target_org.id,
                email=email or f"{role.value}@lab.test",
                full_name=role.value.replace("_", " ").title(),
                password_hash=hash_password(TEST_PASSWORD),
                role=role,
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            return user

    return factory


def _totp_code(secret: str) -> str:
    import pyotp

    return pyotp.TOTP(secret, interval=30).now()


@pytest.fixture
def sign_in(client):
    """Complete a login, transparently satisfying MFA when the role needs it."""

    def factory(email: str, password: str = TEST_PASSWORD) -> dict:
        response = client.post(
            "/api/auth/login", json={"email": email, "password": password}
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        if payload["mfa"] == "enrollment_required":
            enrolled = client.post(
                "/api/auth/mfa/enroll", json={"mfa_token": payload["mfa_token"]}
            )
            assert enrolled.status_code == 200, enrolled.text
            secret = enrolled.json()["secret"]
            activated = client.post(
                "/api/auth/mfa/activate",
                json={"mfa_token": payload["mfa_token"], "code": _totp_code(secret)},
            )
            assert activated.status_code == 200, activated.text
            payload = activated.json()
            payload["_secret"] = secret

        elif payload["mfa"] == "code_required":
            raise AssertionError(
                "This user already has MFA enabled; verify with the known secret."
            )

        assert payload["tokens"] is not None, payload
        return payload

    return factory


@pytest.fixture
def auth_headers(client, make_user, sign_in):
    def factory(role: UserRole, **kwargs) -> dict[str, str]:
        user = make_user(role, **kwargs)
        payload = sign_in(user.email)
        return {"Authorization": f"Bearer {payload['tokens']['access_token']}"}

    return factory


@pytest.fixture
def smear_png() -> bytes:
    """A minimal but validly sized smear image."""

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (640, 480), color=(200, 180, 190)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def completed_case(session_factory, organization, make_user):
    """A case with a finished analysis and one sealed Red bundle revision."""

    def factory(
        consensus: ConsensusStatus = ConsensusStatus.RED,
        *,
        owner: User | None = None,
    ):
        user = owner or make_user(UserRole.LAB_TECH, email="owner@lab.test")
        with session_factory() as db:
            patient = Patient(organization_id=organization.id, pseudonym="PT-TEST")
            db.add(patient)
            db.flush()

            case = Case(
                organization_id=organization.id,
                patient_id=patient.id,
                created_by_user_id=user.id,
                case_id="CASE-2026-000001",
                sample_id="LAB-2026-00001",
                microscope_id="MIC-01",
                lifecycle_status=CaseLifecycle.READY_FOR_REVIEW,
                consensus_status=consensus,
                source_image_key=(
                    "tenants/LAB-TEST/cases/CASE-2026-000001/"
                    "artifacts/input/source.png"
                ),
                source_image_sha256="0" * 64,
                source_image_local_path="/tmp/source.png",
                source_image_media_type="image/png",
                source_image_bytes=1024,
            )
            db.add(case)
            db.flush()

            analysis = Analysis(
                organization_id=organization.id,
                case_pk=case.id,
                requested_by_user_id=user.id,
                state=AnalysisState.COMPLETED,
                consensus_status=consensus,
                finished_at=datetime.now(timezone.utc),
            )
            db.add(analysis)
            db.flush()

            revision = CaseBundleRevision(
                organization_id=organization.id,
                case_pk=case.id,
                analysis_pk=analysis.id,
                revision=1,
                consensus_status=consensus,
                bundle_content_sha256="a" * 64,
                previous_bundle_sha256=None,
                bundle_local_path="/tmp/case_bundle.json",
                bundle_object_key=(
                    "tenants/LAB-TEST/cases/CASE-2026-000001/"
                    "revisions/0001/case_bundle.json"
                ),
                bundle_json={
                    "case_id": "CASE-2026-000001",
                    "schema_version": "1.0.0",
                    "consensus_summary": {"status": consensus.value},
                    "cells_analysis": [
                        {
                            "cell_id": "CELL-0001",
                            "display_id": "#001",
                            "canonical_type": "Platelets",
                            "canonical_bbox_xyxy": [10, 10, 30, 30],
                            "canonical_pixel_tensor_sha256": "1" * 64,
                            "crop_artifact_id": "ART-CROP-0001",
                            "expert_assessments": [],
                            "fused_cell_status": "Yellow",
                            "reason_codes": [],
                        },
                        {
                            "cell_id": "CELL-0002",
                            "display_id": "#002",
                            "canonical_type": "WBC",
                            "canonical_bbox_xyxy": [40, 40, 80, 80],
                            "canonical_pixel_tensor_sha256": "2" * 64,
                            "crop_artifact_id": "ART-CROP-0002",
                            "expert_assessments": [],
                            "fused_cell_status": "Yellow",
                            "reason_codes": [],
                        },
                    ],
                    "artifacts": [
                        {
                            "artifact_id": "ART-SOURCE-IMAGE",
                            "relative_path": "artifacts/input/source_image.png",
                            "media_type": "image/png",
                            "sha256": "b" * 64,
                        },
                        {
                            "artifact_id": "ART-CROP-0001",
                            "kind": "cell_crop",
                            "relative_path": "artifacts/crops/0001.png",
                            "media_type": "image/png",
                            "sha256": "c" * 64,
                            "image_metadata": {
                                "width_px": 20,
                                "height_px": 20,
                                "pixel_tensor_sha256": "1" * 64,
                            },
                        },
                        {
                            "artifact_id": "ART-CROP-0002",
                            "kind": "cell_crop",
                            "relative_path": "artifacts/crops/0002.png",
                            "media_type": "image/png",
                            "sha256": "d" * 64,
                            "image_metadata": {
                                "width_px": 40,
                                "height_px": 40,
                                "pixel_tensor_sha256": "2" * 64,
                            },
                        },
                    ],
                },
            )
            db.add(revision)
            db.commit()
            db.refresh(case)
            db.refresh(analysis)
            return case, analysis, revision

    return factory
