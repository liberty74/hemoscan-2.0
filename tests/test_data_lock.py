"""The data lock: the same bytes give the same digest, any change gives another."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import data_lock  # noqa: E402


def make(tmp: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return tmp


def test_same_bytes_same_digest_wherever_they_are(tmp_path: Path) -> None:
    a = make(tmp_path / "a", {"x/1.png": b"one", "2.png": b"two"})
    b = make(tmp_path / "b", {"2.png": b"two", "x/1.png": b"one"})
    fa, fb = data_lock.fingerprint(a, {}), data_lock.fingerprint(b, {})
    assert fa == fb
    assert fa["files"] == 2 and fa["bytes"] == 6


def test_changed_renamed_or_added_file_changes_the_digest(tmp_path: Path) -> None:
    base = data_lock.fingerprint(make(tmp_path / "base", {"1.png": b"one", "2.png": b"two"}), {})
    changed = data_lock.fingerprint(make(tmp_path / "changed", {"1.png": b"one", "2.png": b"TWO"}), {})
    renamed = data_lock.fingerprint(make(tmp_path / "renamed", {"1.png": b"one", "3.png": b"two"}), {})
    added = data_lock.fingerprint(make(tmp_path / "added", {"1.png": b"one", "2.png": b"two", "4.png": b""}), {})
    assert len({base["sha256"], changed["sha256"], renamed["sha256"], added["sha256"]}) == 4


def test_cache_is_used_only_while_size_and_time_match(tmp_path: Path) -> None:
    folder = make(tmp_path / "d", {"1.png": b"one"})
    cache: dict[str, list] = {}
    first = data_lock.fingerprint(folder, cache)
    assert len(cache) == 1
    (folder / "1.png").write_bytes(b"other bytes")
    assert data_lock.fingerprint(folder, cache)["sha256"] != first["sha256"]
