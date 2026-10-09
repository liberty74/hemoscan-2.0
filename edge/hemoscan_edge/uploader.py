"""Hand a finished scan to the HemoScan server.

Two ways: ``upload_scan`` sends the sharpest accepted field as one case;
``upload_all_fields`` sends every accepted field as one server scan
(``/api/scans``), where each field is an ordinary case and the scan's status
is the safety union over them (PRODUCT_PLAN.md, sections 2 and 6).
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


def build_passport(spool: Spool, scan_id: str, frame) -> dict | None:
    """Acquisition passport for one spooled frame (server: services/acquisition.py).

    Only numbers, identifiers and hashes — the server refuses anything else.
    None when the scan has no calibration recorded (nothing reliable to say).
    """

    scan = spool.scan(scan_id)
    meta = json.loads(scan["meta"] or "{}") if scan else {}
    calib = meta.get("calibration")
    if not scan or not calib:
        return None
    frames = spool.frames(scan_id)
    frame_meta = json.loads(frame["meta"] or "{}")
    smart = meta.get("smart_stop")
    counts = [json.loads(f["meta"] or "{}").get("wbc_count") for f in frames]
    return {
        "schema_version": "hemoscan.acquisition/1",
        "device_id": str(scan["device_id"]).upper(),
        "captured_at": frame["captured_at"],
        "frame_sha256": frame["sha256"],
        "sharpness": float(frame["sharpness"]),
        "focus_score": frame_meta.get("focus_score"),
        "field": {"row": frame["row"], "col": frame["col"],
                  "stage_xyz_steps": [frame["x"], frame["y"], frame["z"]]},
        # um_per_px of the spooled frame: after resampling to the analysis scale, not the camera's
        "calibration": {"um_per_px": float(calib.get("analysis_um_per_px") or calib["um_per_px"]),
                        "steps_per_um_x": float(calib["steps_per_um_x"]),
                        "steps_per_um_y": float(calib["steps_per_um_y"])},
        "scan": {
            "scan_id": scan_id,
            "status": scan["status"],
            "fields_captured": len(frames),
            "fields_accepted": sum(1 for f in frames if f["accepted"]),
            "wbc_counted": sum(c or 0 for c in counts) if smart else None,
            "wbc_target": smart.get("wbc_target") if smart else None,
        },
    }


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
        passport = build_passport(spool, scan_id, best)
        if passport:
            fields["acquisition"] = json.dumps(passport, separators=(",", ":"))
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

    # --- multi-field scans (server: api/routers/scans.py) -----------------

    def _request(self, method: str, path: str, body: bytes | None = None, ctype: str | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self.token}"}
        if ctype:
            headers["Content-Type"] = ctype
        req = urllib.request.Request(f"{self.api_base}{path}", data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # noqa: S310 - configured server
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            raise UploadError(f"сервер ответил {e.code}: {e.read()[:300]!r}") from e
        except urllib.error.URLError as e:
            raise UploadError(f"сервер недоступен: {e.reason}") from e

    def upload_all_fields(self, spool: Spool, scan_id: str, sample_id: str, patient_pseudonym: str,
                          microscope_id: str, stain: str | None = None, magnification: str | None = None) -> str:
        """Every accepted field becomes one case of one server scan with the deck's scan ID.

        Safe to repeat after an interruption: fields the server already has are skipped.
        """

        sample_id, microscope_id = sample_id.strip().upper(), microscope_id.strip().upper()
        if not CONTRACT_ID.fullmatch(sample_id):
            raise UploadError(f"sample_id «{sample_id}» не подходит: нужен вид LAB-2026-0001")
        if not CONTRACT_ID.fullmatch(microscope_id):
            raise UploadError(f"microscope_id «{microscope_id}» не подходит: нужен вид MIC-01")
        if not PSEUDONYM.fullmatch(patient_pseudonym or ""):
            raise UploadError("псевдоним пациента: только латиница, цифры, _ и -, без ФИО")
        frames = sorted((f for f in spool.frames(scan_id) if f["accepted"]), key=lambda f: f["frame_id"])
        if not frames:
            raise UploadError("в скане нет принятых полей")
        row = spool.scan(scan_id)
        spec = {"sample_id": sample_id, "patient_pseudonym": patient_pseudonym, "microscope_id": microscope_id,
                "scan_id": scan_id, "device_id": row["device_id"] if row else None,
                "stain": stain, "magnification": magnification}
        try:
            self._request("POST", "/api/scans", json.dumps(spec).encode(), "application/json")
            have: set[int] = set()
        except UploadError as error:
            if "422" not in str(error):
                raise
            existing = self._request("GET", f"/api/scans/{scan_id}")   # a repeat after an interruption
            have = {int(f["field_index"]) for f in existing.get("fields", [])}
        for index, frame in enumerate(frames):
            if index in have:
                continue
            fields = {"field_index": str(index)}
            passport = build_passport(spool, scan_id, frame)
            if passport:
                fields["acquisition"] = json.dumps(passport, separators=(",", ":"))
            body, ctype = _multipart(fields, "image", f"{scan_id}_{index:03d}.png", spool.read_frame(frame), "image/png")
            self._request("POST", f"/api/scans/{scan_id}/fields", body, ctype)
        self._request("POST", f"/api/scans/{scan_id}/close", b"", "application/json")
        spool.mark_uploaded(scan_id, scan_id)
        return scan_id
