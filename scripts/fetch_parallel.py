"""Download one large file in parallel byte ranges (servers that throttle per connection).

    python scripts/fetch_parallel.py URL TARGET --md5 HEX [--workers 16] [--chunk-mb 8]

Each chunk is fetched with an HTTP Range request and retried on failure; the
file is checked against the publisher's MD5 at the end and deleted on a
mismatch. Used for Zenodo, which serves about 40 kB/s per connection.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = {"User-Agent": "curl/8.0"}


def size_of(url: str) -> int:
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:      # noqa: S310
        return int(r.headers["Content-Range"].split("/")[-1])


def fetch(url: str, target: Path, start: int, end: int) -> int:
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310
                data = r.read()
            if len(data) != end - start + 1:
                raise OSError(f"short chunk {len(data)}")
            with target.open("r+b") as fh:
                fh.seek(start)
                fh.write(data)
            return len(data)
        except (OSError, http.client.HTTPException):    # includes IncompleteRead on a dropped connection
            time.sleep(3 * (attempt + 1))
    raise SystemExit(f"chunk {start}-{end} failed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("target", type=Path)
    ap.add_argument("--md5", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args(argv)
    total = size_of(args.url)
    args.target.parent.mkdir(parents=True, exist_ok=True)
    with args.target.open("wb") as fh:
        fh.truncate(total)
    step = args.chunk_mb << 20
    ranges = [(s, min(s + step, total) - 1) for s in range(0, total, step)]
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for n, got in enumerate(pool.map(lambda r: fetch(args.url, args.target, *r), ranges), 1):
            done += got
            if n % 5 == 0:
                print(f"{done >> 20} / {total >> 20} MB", flush=True)
    digest = hashlib.md5(args.target.read_bytes()).hexdigest()
    if digest != args.md5:
        args.target.unlink()
        raise SystemExit(f"md5 mismatch {digest}, file deleted")
    print(f"ok {total} bytes, md5 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
