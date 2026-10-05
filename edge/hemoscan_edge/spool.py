"""Local spool: every captured field is written to disk and indexed in SQLite
before anything is sent, so a network drop or a reboot loses nothing.
Each frame carries its SHA-256 so the server can verify what it receives.

One connection is shared by the scan thread and the deck's HTTP threads, so
every statement runs under a lock.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import threading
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
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.root / "spool.sqlite3", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(_SCHEMA)

    def _write(self, sql: str, params: tuple = ()) -> int:
        with self._lock:
            cur = self._db.execute(sql, params)
            self._db.commit()
            return int(cur.lastrowid or 0)

    def _all(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._db.execute(sql, params))

    def _one(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    # ---------------------------------------------------------------- scans
    def start_scan(self, device_id: str, meta: dict | None = None) -> str:
        scan_id = datetime.now(timezone.utc).strftime("SCAN-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6].upper()
        self._write(
            "INSERT INTO scans (scan_id, started_at, device_id, status, meta) VALUES (?, ?, ?, 'scanning', ?)",
            (scan_id, _now(), device_id, json.dumps(meta or {})),
        )
        (self.root / scan_id).mkdir(exist_ok=True)
        return scan_id

    def finish_scan(self, scan_id: str, status: str = "complete") -> None:
        self._write("UPDATE scans SET finished_at = ?, status = ? WHERE scan_id = ?", (_now(), status, scan_id))

    def mark_uploaded(self, scan_id: str, remote_case_id: str) -> None:
        self._write("UPDATE scans SET status = 'uploaded', remote_case_id = ? WHERE scan_id = ?",
                    (remote_case_id, scan_id))

    def scan(self, scan_id: str) -> sqlite3.Row | None:
        return self._one("SELECT * FROM scans WHERE scan_id = ?", (scan_id,))

    def recent_scans(self, limit: int = 50) -> list[sqlite3.Row]:
        return self._all("SELECT * FROM scans ORDER BY started_at DESC, rowid DESC LIMIT ?", (limit,))

    def pending_scans(self) -> list[sqlite3.Row]:
        return self._all("SELECT * FROM scans WHERE status = 'complete' ORDER BY started_at")

    # ---------------------------------------------------------------- frames
    def add_frame(self, scan_id: str, row: int, col: int, xyz: tuple[int, int, int], rgb: np.ndarray,
                  sharpness: float, accepted: bool, meta: dict | None = None) -> int:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        data = buf.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        rel = f"{scan_id}/field_r{row:03d}_c{col:03d}.png"
        (self.root / rel).write_bytes(data)
        return self._write(
            "INSERT INTO frames (scan_id, row, col, x, y, z, path, sha256, sharpness, accepted, meta, captured_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (scan_id, row, col, *map(int, xyz), rel, digest, float(sharpness), int(accepted),
             json.dumps(meta or {}), _now()),
        )

    def frames(self, scan_id: str) -> list[sqlite3.Row]:
        return self._all("SELECT * FROM frames WHERE scan_id = ? ORDER BY frame_id", (scan_id,))

    def read_frame(self, row: sqlite3.Row) -> bytes:
        data = (self.root / row["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"spool frame {row['path']} does not match its recorded SHA-256")
        return data

    def close(self) -> None:
        with self._lock:
            self._db.close()
