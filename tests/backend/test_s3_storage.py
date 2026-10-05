"""A retention purge must remove hidden versions, not just the current key."""

from __future__ import annotations

import pytest

from hemoscan_backend.storage import StorageError
from hemoscan_backend.storage.s3 import S3Storage


class _Paginator:
    def paginate(self, **_kwargs):
        yield {
            "Versions": [
                {"Key": "case/image.png", "VersionId": "v1"},
                {"Key": "case/image.png", "VersionId": "v2"},
                {"Key": "case/image.png.extra", "VersionId": "other"},
            ],
            "DeleteMarkers": [
                {"Key": "case/image.png", "VersionId": "marker"},
            ],
        }


class _Client:
    def __init__(self, *, fail: bool = False):
        self.deleted: list[dict] = []
        self.fail = fail

    def get_paginator(self, name):
        assert name == "list_object_versions"
        return _Paginator()

    def delete_objects(self, **kwargs):
        self.deleted.append(kwargs)
        return {"Errors": [{"Code": "AccessDenied"}]} if self.fail else {}


def _storage(client):
    store = S3Storage(
        endpoint_url="http://localhost:9000",
        access_key="test",
        secret_key="test",
        bucket="test",
        region="us-east-1",
    )
    store._local.s3_client = client
    return store


def test_delete_removes_every_exact_version_and_marker():
    client = _Client()
    _storage(client).delete("case/image.png")

    assert client.deleted[0]["Delete"]["Objects"] == [
        {"Key": "case/image.png", "VersionId": "v1"},
        {"Key": "case/image.png", "VersionId": "v2"},
        {"Key": "case/image.png", "VersionId": "marker"},
    ]


def test_delete_reports_partial_version_failure():
    with pytest.raises(StorageError, match="permanently delete all versions"):
        _storage(_Client(fail=True)).delete("case/image.png")
