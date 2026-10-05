"""A failed artifact upload cannot publish the sealed manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from hemoscan_backend.storage import StorageError
from hemoscan_backend.worker import runner


class _RecordingStorage:
    def __init__(self, *, fail_on: str | None = None):
        self.keys: list[str] = []
        self.fail_on = fail_on

    def put_file(self, key: str, path: Path, *, content_type: str) -> str:
        if self.fail_on and key.endswith(self.fail_on):
            raise StorageError("injected artifact upload failure")
        self.keys.append(key)
        return f"hemovault://test/{key}"


def test_bundle_manifest_is_published_only_after_all_artifacts(
    tmp_path, monkeypatch
):
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "a.png").write_bytes(b"a")
    (artifacts_dir / "b.png").write_bytes(b"b")
    (tmp_path / "case_bundle.json").write_bytes(b"{}")
    bundle = {
        "artifacts": [
            {
                "relative_path": "artifacts/a.png", "media_type": "image/png",
                "sha256": hashlib.sha256(b"a").hexdigest(),
            },
            {
                "relative_path": "artifacts/b.png", "media_type": "image/png",
                "sha256": hashlib.sha256(b"b").hexdigest(),
            },
        ]
    }
    worker = runner.AnalysisWorker(worker_id="publication-test")

    failing = _RecordingStorage(fail_on="b.png")
    monkeypatch.setattr(runner, "get_storage", lambda: failing)
    with pytest.raises(StorageError, match="injected artifact upload failure"):
        worker._publish_artifacts(
            tenant_id="LAB-A", case_id="CASE-2026-000001", revision=2,
            bundle_dir=tmp_path, bundle_json=bundle,
        )
    assert failing.keys == [
        "tenants/LAB-A/cases/CASE-2026-000001/revisions/0002/artifacts/a.png"
    ]

    complete = _RecordingStorage()
    monkeypatch.setattr(runner, "get_storage", lambda: complete)
    manifest_key = worker._publish_artifacts(
        tenant_id="LAB-A", case_id="CASE-2026-000001", revision=2,
        bundle_dir=tmp_path, bundle_json=bundle,
    )
    assert complete.keys[-1] == manifest_key
    assert manifest_key.endswith("/revisions/0002/case_bundle.json")

    (artifacts_dir / "b.png").write_bytes(b"changed after sealing")
    with pytest.raises(StorageError, match="sealed SHA-256"):
        worker._publish_artifacts(
            tenant_id="LAB-A", case_id="CASE-2026-000001", revision=3,
            bundle_dir=tmp_path, bundle_json=bundle,
        )
