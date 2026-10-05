"""S3-compatible object storage (MinIO in development)."""

from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from ..config import get_settings
from .base import StorageError

class S3Storage:
    """Implements `ObjectStorage` against any S3-compatible endpoint."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str,
        server_side_encryption: bool = True,
    ) -> None:
        self._endpoint_url = endpoint_url
        self._access_key = access_key
        self._secret_key = secret_key
        self._region = region
        self.bucket = bucket
        self.server_side_encryption = server_side_encryption
        self._local = threading.local()

    @property
    def _client(self):
        # botocore clients are not thread-safe, and FastAPI serves requests
        # from a thread pool, so each thread gets its own.
        client = getattr(self._local, "s3_client", None)
        if client is None:
            client = boto3.client(
                "s3",
                endpoint_url=self._endpoint_url,
                aws_access_key_id=self._access_key,
                aws_secret_access_key=self._secret_key,
                region_name=self._region,
                config=Config(
                    signature_version="s3v4",
                    # MinIO exposes a single host, so virtual-host addressing
                    # ("bucket.localhost") would not resolve.
                    s3={"addressing_style": "path"},
                    retries={"max_attempts": 3, "mode": "standard"},
                ),
            )
            self._local.s3_client = client
        return client

    def storage_uri(self, key: str) -> str:
        return f"hemovault://{self.bucket}/{key}"

    def _encryption_args(self) -> dict[str, str]:
        """Server-side encryption at rest.

        SSE-S3 means the store manages the key. That protects the disk, not
        the operator: a pilot handling real patient material should move to
        SSE-KMS with a customer-managed key, which is a deployment decision
        rather than a code change.
        """

        return {"ServerSideEncryption": "AES256"} if self.server_side_encryption else {}

    def put_file(self, key: str, path: Path, *, content_type: str) -> str:
        try:
            self._client.upload_file(
                Filename=str(path),
                Bucket=self.bucket,
                Key=key,
                ExtraArgs={"ContentType": content_type, **self._encryption_args()},
            )
        except Exception as error:  # noqa: BLE001 - boto wraps transfer errors
            raise StorageError(self._explain(key, error)) from error
        return self.storage_uri(key)

    def _explain(self, key: str, error: Exception) -> str:
        """Turn the store's own wording into something actionable.

        The encryption case is worth naming explicitly: MinIO answers a
        perfectly valid PutObject with "NotImplemented" when it has no KMS key,
        which reads like a client bug rather than missing configuration.
        """

        text = str(error)
        if "KMS" in text or "NotImplemented" in text:
            return (
                f"Cannot upload {key}: the object store rejected server-side "
                "encryption. MinIO needs MINIO_KMS_SECRET_KEY set (see "
                "deploy/docker-compose.yml). To store objects unencrypted "
                "instead, set HEMOSCAN_S3_SERVER_SIDE_ENCRYPTION=false — but "
                "that removes encryption at rest, so do not do it for a pilot."
            )
        return f"Cannot upload {key}: {text}"

    def put_bytes(self, key: str, data: bytes, *, content_type: str) -> str:
        try:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
                **self._encryption_args(),
            )
        except (ClientError, BotoCoreError) as error:
            raise StorageError(f"Cannot upload bytes to {key}: {error}") from error
        return self.storage_uri(key)

    def delete(self, key: str) -> None:
        """Permanently remove every version of one object.

        HemoVault enables bucket versioning for evidentiary recovery.  A plain
        ``delete_object`` would only add a delete marker and would therefore
        make a retention purge cosmetic: the patient image would still exist
        as an older version.  Retention is the sole caller of this method, so
        its contract is physical deletion of all versions and delete markers.
        """

        try:
            paginator = self._client.get_paginator("list_object_versions")
            versions: list[dict[str, str]] = []
            for page in paginator.paginate(Bucket=self.bucket, Prefix=key):
                for item in [
                    *page.get("Versions", []),
                    *page.get("DeleteMarkers", []),
                ]:
                    if item.get("Key") == key and item.get("VersionId") is not None:
                        versions.append(
                            {"Key": key, "VersionId": str(item["VersionId"])}
                        )

            if versions:
                for start in range(0, len(versions), 1000):
                    response = self._client.delete_objects(
                        Bucket=self.bucket,
                        Delete={"Objects": versions[start : start + 1000], "Quiet": True},
                    )
                    errors = response.get("Errors", [])
                    if errors:
                        raise StorageError(
                            f"Cannot permanently delete all versions of {key}: {errors}"
                        )
            else:
                # Unversioned stores do not return a version listing.
                self._client.delete_object(Bucket=self.bucket, Key=key)
        except (ClientError, BotoCoreError) as error:
            raise StorageError(f"Cannot delete {key}: {error}") from error

    def get_bytes(self, key: str) -> bytes:
        try:
            response = self._client.get_object(Bucket=self.bucket, Key=key)
            return response["Body"].read()
        except (ClientError, BotoCoreError) as error:
            raise StorageError(f"Cannot read {key}: {error}") from error

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise StorageError(f"Cannot stat {key}: {error}") from error
        except BotoCoreError as error:
            raise StorageError(f"Cannot stat {key}: {error}") from error
        return True

    def ensure_bucket(self) -> None:
        """Create the bucket when missing. Safe to call repeatedly."""

        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError:
            try:
                self._client.create_bucket(Bucket=self.bucket)
            except (ClientError, BotoCoreError) as error:
                raise StorageError(
                    f"Cannot create bucket {self.bucket}: {error}"
                ) from error


@lru_cache(maxsize=1)
def get_storage() -> S3Storage:
    settings = get_settings()
    return S3Storage(
        endpoint_url=settings.s3_endpoint_url,
        access_key=settings.s3_access_key,
        secret_key=settings.s3_secret_key,
        bucket=settings.s3_bucket,
        region=settings.s3_region,
        server_side_encryption=settings.s3_server_side_encryption,
    )
