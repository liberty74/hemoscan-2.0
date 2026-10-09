"""Live check of the production compose's MinIO policy and Redis password (audit S05).

    python deploy_backend/scripts/check_storage_policy.py

Needs Docker and the pinned MinIO, mc and Redis images. Refuses to run when a
real deploy_backend/.env.production exists.

Starts minio, minio-init and redis from deploy_backend/docker-compose.prod.yml
as a separate compose project with random throwaway secrets, then uses the
application account through the backend's own S3Storage. Cleans up after.
"""
import base64
import json
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy_backend"
ENV = DEPLOY / ".env.production"
OVERRIDE = Path(tempfile.gettempdir()) / "hemoscan_s05_override.yml"
PROJECT = "hs-s05-test"
assert not ENV.exists(), "a real .env.production exists; refusing to touch it"

secret = {
    "MINIO_ROOT_USER": "testroot",
    "MINIO_ROOT_PASSWORD": secrets.token_hex(16),
    "MINIO_KMS_SECRET_KEY": "hemoscan-test-key:" + base64.b64encode(secrets.token_bytes(32)).decode(),
    "HEMOVAULT_BUCKET": "hemovault",
    "HEMOVAULT_ACCESS_KEY": "hemoscan-app",
    "HEMOVAULT_SECRET_KEY": secrets.token_hex(16),
    "REDIS_PASSWORD": secrets.token_hex(16),
}
example = (DEPLOY / ".env.production.example").read_text(encoding="utf-8")
lines = []
for line in example.splitlines():
    key = line.split("=", 1)[0]
    lines.append(f"{key}={secret[key]}" if key in secret else line.replace("CHANGE_ME", "test" + secrets.token_hex(4)))
ENV.write_text("\n".join(lines) + "\n", encoding="utf-8")
OVERRIDE.write_text('services:\n  minio:\n    ports: ["19000:9000"]\n  redis:\n    ports: ["16379:6379"]\n', encoding="utf-8")
compose = ["docker", "compose", "-p", PROJECT, "-f", str(DEPLOY / "docker-compose.prod.yml"), "-f", str(OVERRIDE),
           "--env-file", str(ENV)]
results = {}
try:
    up = subprocess.run(compose + ["up", "-d", "minio", "redis"], capture_output=True, text=True)
    assert up.returncode == 0, up.stderr[-2000:]
    init = subprocess.run(compose + ["run", "--rm", "minio-init"], capture_output=True, text=True)
    results["minio_init"] = init.stdout.strip().splitlines()[-1:] if init.returncode == 0 else init.stderr[-1500:]
    assert init.returncode == 0, init.stderr[-2000:]

    sys.path.insert(0, str(ROOT / "src"))
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    from hemoscan_backend.storage.s3 import S3Storage

    app = S3Storage(endpoint_url="http://localhost:19000", access_key=secret["HEMOVAULT_ACCESS_KEY"],
                    secret_key=secret["HEMOVAULT_SECRET_KEY"], bucket="hemovault", region="us-east-1",
                    server_side_encryption=True)
    key = "tenants/LAB-TEST/cases/CASE-1/revisions/0001/case_bundle.json"
    app.put_bytes(key, b'{"ok": 1}', content_type="application/json")
    app.put_bytes(key, b'{"ok": 2}', content_type="application/json")  # a second version
    results["put_two_versions"] = True
    results["get"] = app.get_bytes(key) == b'{"ok": 2}'
    results["exists"] = app.exists(key)
    app.ensure_bucket()
    results["ensure_bucket_existing"] = True
    app.delete(key)  # every version and delete marker
    root = boto3.client("s3", endpoint_url="http://localhost:19000", aws_access_key_id="testroot",
                        aws_secret_access_key=secret["MINIO_ROOT_PASSWORD"], region_name="us-east-1",
                        config=Config(s3={"addressing_style": "path"}))
    left = root.list_object_versions(Bucket="hemovault", Prefix=key)
    results["delete_removes_all_versions"] = not left.get("Versions") and not left.get("DeleteMarkers")

    raw = boto3.client("s3", endpoint_url="http://localhost:19000", aws_access_key_id=secret["HEMOVAULT_ACCESS_KEY"],
                       aws_secret_access_key=secret["HEMOVAULT_SECRET_KEY"], region_name="us-east-1",
                       config=Config(s3={"addressing_style": "path"}))
    root.create_bucket(Bucket="other-bucket")
    root.put_object(Bucket="other-bucket", Key="x", Body=b"secret")

    def refused(call) -> bool:
        try:
            call()
            return False
        except ClientError as error:
            return error.response["Error"]["Code"] in ("AccessDenied", "403")

    results["app_cannot_create_bucket"] = refused(lambda: raw.create_bucket(Bucket="app-made"))
    results["app_cannot_read_other_bucket"] = refused(lambda: raw.get_object(Bucket="other-bucket", Key="x"))
    results["app_cannot_list_buckets_admin"] = refused(lambda: raw.delete_bucket(Bucket="hemovault"))

    import redis
    try:
        redis.Redis(host="localhost", port=16379).ping()
        results["redis_refuses_without_password"] = False
    except redis.exceptions.AuthenticationError:
        results["redis_refuses_without_password"] = True
    except redis.exceptions.ResponseError as error:
        results["redis_refuses_without_password"] = "NOAUTH" in str(error)
    results["redis_accepts_password"] = redis.Redis(host="localhost", port=16379, password=secret["REDIS_PASSWORD"]).ping()
finally:
    subprocess.run(compose + ["down", "-v"], capture_output=True, text=True)
    ENV.unlink(missing_ok=True)
    OVERRIDE.unlink(missing_ok=True)
print(json.dumps(results, indent=1, ensure_ascii=False))
