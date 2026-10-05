"""Hand a finished scan to the HemoScan server.

Today the server's ``POST /api/cases`` takes one image per case, so the deck
sends the sharpest accepted field and keeps every field in its spool. A
multi-field endpoint is the next server step (PRODUCT_PLAN.md, section 2).
Identifiers are checked here with the server's own rules so a case never
fails after upload because of a malformed ID.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
import uuid

from .spool import Spool

# Same rules as src/hemoscan_backend/services/identifiers.py
CONTRACT_ID = re.compile(r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+$")
PSEUDONYM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")


class UploadError(RuntimeError):
    pass


def _multipart(fields: dict[str, str], file_field: str, filename: str, data: bytes, ctype: str) -> tuple[bytes, str]:
    boundary = "----hemoscan" + uuid.uuid4().hex
    out = bytearray()
    for k, v in fields.items():
        out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    out += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode()
    out += data + f"\r\n--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


class CaseUploader:
    def __init__(self, api_base: str, token: str, timeout: float = 60.0) -> None:
        self.api_base = api_base.rstrip("/")
        self.token = token
        self.timeout = timeout

    def upload_scan(self, spool: Spool, scan_id: str, sample_id: str, patient_pseudonym: str,
                    microscope_id: str, stain: str | None = None, magnification: str | None = None) -> str:
        sample_id, microscope_id = sample_id.strip().upper(), microscope_id.strip().upper()
        if not CONTRACT_ID.fullmatch(sample_id):
            raise UploadError(f"sample_id «{sample_id}» не подходит: нужен вид LAB-2026-0001")
        if not CONTRACT_ID.fullmatch(microscope_id):
            raise UploadError(f"microscope_id «{microscope_id}» не подходит: нужен вид MIC-01")
        if patient_pseudonym and not PSEUDONYM.fullmatch(patient_pseudonym):
            raise UploadError("псевдоним пациента: только латиница, цифры, _ и -, без ФИО")
        frames = [f for f in spool.frames(scan_id) if f["accepted"]]
        if not frames:
            raise UploadError("в скане нет принятых полей")
        best = max(frames, key=lambda f: f["sharpness"])
        data = spool.read_frame(best)
        fields = {"sample_id": sample_id, "patient_pseudonym": patient_pseudonym, "microscope_id": microscope_id}
        if stain:
            fields["stain"] = stain
        if magnification:
            fields["magnification"] = magnification
        body, ctype = _multipart(fields, "image", f"{scan_id}.png", data, "image/png")
        req = urllib.request.Request(
            f"{self.api_base}/api/cases", data=body, method="POST",
            headers={"Content-Type": ctype, "Authorization": f"Bearer {self.token}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - configured server
                payload = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise UploadError(f"сервер ответил {e.code}: {e.read()[:300]!r}") from e
        except urllib.error.URLError as e:
            raise UploadError(f"сервер недоступен: {e.reason}") from e
        case_id = (payload.get("case") or {}).get("case_id")
        if not case_id:
            raise UploadError("ответ сервера без case_id")
        spool.mark_uploaded(scan_id, case_id)
        return case_id
