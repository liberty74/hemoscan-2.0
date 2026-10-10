"""Pictures of the HemoAtlas reference cells a white cell is compared with (plan 15.1).

The bank's cells are KU-Optofil training crops (Zenodo 17333317, CC BY 4.0),
packed as small JPEGs in one archive next to the bank. The archive's SHA-256 is
checked against configs/hemoatlas.json once, before the first picture is
served. The web process only reads pictures; it never loads the model.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG = PROJECT_ROOT / "configs" / "hemoatlas.json"
REFERENCE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

_lock = threading.Lock()
_archive: zipfile.ZipFile | None = None
_source: dict[str, str] | None = None


class ReferenceUnavailable(RuntimeError):
    pass


def _open() -> zipfile.ZipFile:
    global _archive, _source
    with _lock:
        if _archive is not None:
            return _archive
        if not CONFIG.is_file():
            raise ReferenceUnavailable("HemoAtlas is not configured")
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        thumbs = config.get("thumbnails") or {}
        if not config.get("enabled") or not config.get("parts", {}).get("similar_cells") or not thumbs:
            raise ReferenceUnavailable("similar cells are switched off")
        path = PROJECT_ROOT / thumbs["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != thumbs["sha256"]:
            raise ReferenceUnavailable("reference pictures do not match their recorded SHA-256")
        _archive = zipfile.ZipFile(path)
        _source = {"dataset": str(thumbs.get("source", "")), "license": str(thumbs.get("license", ""))}
        return _archive


def picture(reference_id: str) -> bytes:
    if not REFERENCE_ID.match(reference_id):
        raise KeyError(reference_id)
    archive = _open()
    try:
        return archive.read(f"{reference_id}.jpg")
    except KeyError as error:
        raise KeyError(reference_id) from error


def source() -> dict[str, str]:
    _open()
    return dict(_source or {})
