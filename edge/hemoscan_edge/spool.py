"""Local spool: every captured field is written to disk and indexed in SQLite
before anything is sent, so a network drop or a reboot loses nothing.
Each frame carries its SHA-256 so the server can verify what it receives.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    scan_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    device_id TEXT NOT NULL,
    status TEXT NOT NULL,
    meta TEXT NOT NULL,
    remote_case_id TEXT
);
CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id TEXT NOT NULL REFERENCES scans(scan_id),
    row INTEGER NOT NULL,
    col INTEGER NOT NULL,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    z INTEGER NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    sharpness REAL NOT NULL,
    accepted INTEGER NOT NULL,
    meta TEXT NOT NULL,
    captured_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Spool:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "spool.sqlite3")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)

    def start_scan(self, device_id: str, meta: dict | None = None) -> str:
        scan_id = datetime.now(timezone.utc).strftime("SCAN-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6].upper()
        self.db.execute(
            "INSERT INTO scans (scan_id, started_at, device_id, status, meta) VALUES (?, ?, ?, 'scanning', ?)",
            (scan_id, _now(), device_id, json.dumps(meta or {})),
        )
        self.db.commit()
        (self.root / scan_id).mkdir(exist_ok=True)
        return scan_id

    def add_frame(self, scan_id: str, row: int, col: int, xyz: tuple[int, int, int], rgb: np.ndarray,
                  sharpness: float, accepted: bool, meta: dict | None = None) -> int:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        data = buf.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        rel = f"{scan_id}/field_r{row:03d}_c{col:03d}.png"
        (self.root / rel).write_bytes(data)
        cur = self.db.execute(
            "INSERT INTO frames (scan_id, row, col, x, y, z, path, sha256, sharpness, accepted, meta, captured_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (scan_id, row, col, *map(int, xyz), rel, digest, float(sharpness), int(accepted),
             json.dumps(meta or {}), _now()),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def finish_scan(self, scan_id: str, status: str = "complete") -> None:
        self.db.execute("UPDATE scans SET finished_at = ?, status = ? WHERE scan_id = ?", (_now(), status, scan_id))
        self.db.commit()

    def mark_uploaded(self, scan_id: str, remote_case_id: str) -> None:
        self.db.execute("UPDATE scans SET status = 'uploaded', remote_case_id = ? WHERE scan_id = ?",
                        (remote_case_id, scan_id))
        self.db.commit()

    def frames(self, scan_id: str) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM frames WHERE scan_id = ? ORDER BY frame_id", (scan_id,)))

    def scan(self, scan_id: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM scans WHERE scan_id = ?", (scan_id,)).fetchone()

    def pending_scans(self) -> list[sqlite3.Row]:
        return list(self.db.execute("SELECT * FROM scans WHERE status = 'complete' ORDER BY started_at"))

    def read_frame(self, row: sqlite3.Row) -> bytes:
        data = (self.root / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"spool frame {row['path']} does not match its recorded SHA-256")
        return data

    def close(self) -> None:
        self.db.close()
