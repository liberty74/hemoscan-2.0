"""Versions of the datasets on this computer: a content lock, without a DVC server.

    python scripts/data_lock.py            # hash every dataset, write configs/data_lock.json
    python scripts/data_lock.py --check    # compare the disk with the lock; exit 1 on a difference

The datasets are too large for git and travel between computers separately
(.gitignore). The lock is what git keeps instead: for every dataset folder in
data/raw and data/processed, and every archive in data/interim, the number of
files, their size and one SHA-256 over the sorted list of (path, SHA-256 of the
file). Two copies with the same digest hold the same bytes. Each entry also
names the registered models trained on it (training_dataset_path in
configs/model_registry.json), so a changed dataset points at the models it
would change.

File digests are cached in .tools/data_lock_cache.json by (size, mtime), so a
second run reads only what changed. --check always compares against the lock
in git, never against the cache alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs" / "data_lock.json"
CACHE = ROOT / ".tools" / "data_lock_cache.json"
REGISTRY = ROOT / "configs" / "model_registry.json"
SKIP = {".gitkeep", "README.md"}


def datasets() -> list[Path]:
    found = []
    for area in ("raw", "processed"):
        base = ROOT / "data" / area
        if base.is_dir():
            found += sorted(p for p in base.iterdir() if p.is_dir())
    interim = ROOT / "data" / "interim"
    if interim.is_dir():
        found += sorted(p for p in interim.iterdir() if p.is_file() and p.name not in SKIP)
    return found


def file_sha256(path: Path, cache: dict[str, list]) -> str:
    stat = path.stat()
    key = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
    hit = cache.get(key)
    if hit and hit[0] == stat.st_size and hit[1] == stat.st_mtime_ns:
        return hit[2]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    cache[key] = [stat.st_size, stat.st_mtime_ns, digest.hexdigest()]
    return cache[key][2]


def fingerprint(target: Path, cache: dict[str, list]) -> dict:
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    listing = hashlib.sha256()
    size = 0
    for path in files:
        rel = path.name if target.is_file() else path.relative_to(target).as_posix()
        listing.update(f"{rel}\t{file_sha256(path, cache)}\n".encode("utf-8"))
        size += path.stat().st_size
    return {"files": len(files), "bytes": size, "sha256": listing.hexdigest()}


def models_by_dataset() -> dict[str, list[str]]:
    if not REGISTRY.is_file():
        return {}
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    used: dict[str, list[str]] = {}
    for model in registry.get("models", []):
        path = str(model.get("training_dataset_path") or "").replace("\\", "/").rstrip("/")
        if path:
            used.setdefault(path, []).append(f"#{model['model_number']} {model['model_id']} {model.get('version', '')}".strip())
    return used


def build(cache: dict[str, list]) -> dict:
    used = models_by_dataset()
    entries = {}
    for target in datasets():
        rel = target.relative_to(ROOT).as_posix()
        print(f"  {rel} ...", flush=True)
        entry = fingerprint(target, cache)
        if used.get(rel):
            entry["registered_models"] = sorted(used[rel])
        entries[rel] = entry
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with configs/data_lock.json, do not write it")
    args = ap.parse_args()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.is_file() else {}
    entries = build(cache)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")

    if args.check:
        if not LOCK.is_file():
            print("no configs/data_lock.json yet: run without --check first", file=sys.stderr)
            return 1
        locked = json.loads(LOCK.read_text(encoding="utf-8"))["datasets"]
        problems = []
        for name in sorted(set(locked) | set(entries)):
            old, new = locked.get(name), entries.get(name)
            if old is None:
                problems.append(f"new, not in the lock: {name}")
            elif new is None:
                problems.append(f"missing on this computer: {name} ({old['files']} files)")
            elif old["sha256"] != new["sha256"]:
                models = ", ".join(old.get("registered_models", [])) or "no registered model"
                problems.append(f"changed: {name} ({old['files']} -> {new['files']} files; trained on it: {models})")
        for line in problems:
            print(line)
        print(f"{len(entries)} datasets checked, {len(problems)} differences")
        return 1 if problems else 0

    LOCK.write_text(json.dumps({
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "digest": "sha256 over sorted lines '<path inside the dataset>\\t<sha256 of the file>\\n'",
        "datasets": entries,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(entries)} datasets locked -> {LOCK.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
