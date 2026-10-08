"""Download AneRBC-I (1 000 people, one smear field each, with blood counts).

    python scripts/fetch_anerbc.py            # -> data/raw/anerbc/{Anemic,Healthy}/{Original_images,CBC_reports}

Source: Shahzad M. et al. "AneRBC dataset: a benchmark dataset for
computer-aided anemia diagnosis using RBC images", Database (2024) baae120;
Mendeley Data hms3sjzt7f (version 1), CC BY 4.0.

Mendeley serves the files one by one; each is checked against the size the
API lists and skipped if already present, so an interrupted run resumes.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "anerbc"
API = "https://data.mendeley.com/public-api/datasets/hms3sjzt7f"
UA = {"User-Agent": "Mozilla/5.0"}
WANTED = {("AneRBC-I", group, kind) for group in ("Anemic_individuals", "Healthy_individuals")
          for kind in ("Original_images", "CBC_reports")}


def get_json(url: str):
    for attempt in range(5):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read())
        except OSError:
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"cannot read {url}")


def download(item: tuple[str, int, Path]) -> str:
    url, size, target = item
    if target.exists() and target.stat().st_size == size:
        return "skip"
    for attempt in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read()
            if len(data) != size:
                raise OSError(f"size {len(data)} != {size}")
            target.write_bytes(data)
            return "ok"
        except OSError:
            time.sleep(5 * (attempt + 1))
    return f"failed {target.name}"


def main() -> int:
    folders = get_json(f"{API}/folders/1")
    by_id = {f["id"]: f for f in folders}

    def path_of(f):
        parts = [f["name"]]
        while f.get("parent_id") in by_id:
            f = by_id[f["parent_id"]]
            parts.append(f["name"])
        return parts[::-1]

    jobs = []
    for folder in folders:
        parts = path_of(folder)
        if len(parts) != 4 or tuple(parts[1:]) not in WANTED:
            continue
        _, version, group, kind = parts
        target_dir = OUT / group.split("_")[0] / kind
        target_dir.mkdir(parents=True, exist_ok=True)
        for f in get_json(f"{API}/files?folder_id={folder['id']}&version=1"):
            jobs.append((f["content_details"]["download_url"], int(f["size"]), target_dir / f["filename"]))
    print(f"{len(jobs)} files", flush=True)
    done = failed = 0
    with ThreadPoolExecutor(8) as pool:
        for n, status in enumerate(pool.map(download, jobs), 1):
            failed += status.startswith("failed")
            done += 1
            if n % 200 == 0:
                print(f"{n}/{len(jobs)}", flush=True)
    (OUT / "PROVENANCE.json").write_text(json.dumps({
        "source": "Mendeley Data hms3sjzt7f version 1 (AneRBC dataset), CC BY 4.0",
        "citation": "Shahzad M. et al., Database (2024) baae120, doi:10.1093/database/baae120",
        "files": len(jobs), "failed": failed,
    }, indent=1), encoding="utf-8")
    print(f"done {done}, failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
