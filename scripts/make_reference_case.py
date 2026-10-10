"""Load the reference blast case into a local HemoScan (docs/hemoscan_2_0/reference_case).

    python scripts/make_reference_case.py [--api http://127.0.0.1:8000]

Uploads docs/hemoscan_2_0/reference_case/REF-BLAST-0001.jpg (KU-Optofil,
CC BY 4.0) as the local lab-technician account and prints the new case id.
Local development only: the account and its password come from RUNNING.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PICTURE = ROOT / "docs" / "hemoscan_2_0" / "reference_case" / "REF-BLAST-0001.jpg"


def request(api: str, method: str, path: str, body: bytes, ctype: str, token: str | None = None) -> dict:
    req = urllib.request.Request(api + path, data=body, method=method)
    req.add_header("Content-Type", ctype)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    password = re.search(r"Пароль у всех: `([^`]+)`", (ROOT / "RUNNING.md").read_text(encoding="utf-8")).group(1)
    login = request(args.api, "POST", "/api/auth/login",
                    json.dumps({"email": "lab_tech@hemoscan.local", "password": password}).encode(), "application/json")
    token = (login.get("tokens") or {}).get("access_token")
    if not token:
        raise SystemExit("login failed: run scripts/dev_accounts.py first")
    boundary = uuid.uuid4().hex
    fields = {"sample_id": "REF-BLAST-0001", "patient_pseudonym": "KU-OPTOFIL-1604360003", "microscope_id": "KU-OPTOFIL"}
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{PICTURE.name}"\r\n'
             "Content-Type: image/jpeg\r\n\r\n").encode() + PICTURE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    created = request(args.api, "POST", "/api/cases", body, f"multipart/form-data; boundary={boundary}", token)
    print(f"{created['case']['case_id']}: analysis {created['analysis']['state']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
