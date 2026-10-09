"""Download the open white-cell datasets again (they are deleted after use to save disk).

    python scripts/fetch_open_datasets.py pbc     # Barcelona PBC, 281 MB -> data/raw/pbc
    python scripts/fetch_open_datasets.py ku      # KU-Optofil PBC, 565 MB -> data/raw/ku_optofil
    python scripts/fetch_open_datasets.py elsafty # Elsafty RBC shapes, 3.8 GB archive kept in data/interim
    python scripts/fetch_open_datasets.py zenodo_smear  # Blood Smear Cell Dataset, 370 MB archive kept in data/interim

Each archive is checked against the checksum its publisher lists and deleted
after extraction, except the two read straight from their zip by
scripts/prepare_rbc_shapes_elsafty.py, scripts/evaluate_detector_external.py and
scripts/build_product_crops.py --zenodo. C-NMC has its own fetcher: scripts/fetch_cnmc_hf.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "pbc": {
        "url": "https://data.mendeley.com/public-files/datasets/snkd93bnjr/files/2fc38728-2ae7-4a62-a857-032af82334c3/file_downloaded",
        "algorithm": "sha256",
        "checksum": "6c50b82d1ab499b0b5a6beda0d0f75e6013df4a7233f116da354351ac10ca4f8",
        "out": ROOT / "data" / "raw" / "pbc",
        "citation": "Acevedo A. et al., Data in Brief 30 (2020) 105474, doi:10.17632/snkd93bnjr.1, CC BY 4.0",
        "user_agent": "Mozilla/5.0",      # Mendeley's file server wants a browser-like agent
        "flatten": True,     # <class>/<file>.jpg
    },
    "ku": {
        "url": "https://zenodo.org/records/17333317/files/dataset.zip?download=1",
        "algorithm": "md5",
        "checksum": "67d1d6bb2971c60c3443fc137e6f00d1",
        "out": ROOT / "data" / "raw" / "ku_optofil",
        "citation": "KU-Optofil PBC, https://zenodo.org/records/17333317, CC BY 4.0",
        "user_agent": "hemoscan-fetch/1.0",   # Zenodo answers 403 to browser-like agents without browser headers
        "flatten": False,
        "extra": {"metadata_with_patient_level_splits.csv":
                  "https://zenodo.org/records/17333317/files/metadata_with_patient_level_splits.csv?download=1"},
    },
    "elsafty": {
        "url": "https://ndownloader.figshare.com/files/45776637",
        "algorithm": "md5",
        "checksum": "88c9f7c37bc4afd3a92e4ec4a99a8b85",
        "archive": ROOT / "data" / "interim" / "elsafty_classification.zip",
        "citation": "Elsafty A., Soliman A., Ahmed Y. Scientific Data 11, 722 (2024); figshare 10.6084/m9.figshare.c.7220115, CC BY 4.0",
        "user_agent": "hemoscan-fetch/1.0",
    },
    "zenodo_smear": {
        "url": "https://zenodo.org/api/records/15676241/files/dataset.zip/content",
        "algorithm": "md5",
        "checksum": "3fff762999c5fe80a73299efe7ddea41",
        "archive": ROOT / "data" / "interim" / "blood_smear_cell_zenodo.zip",
        "citation": "Chen R., Blood Smear Cell Dataset, Zenodo 15676241 (2025), CC BY 4.0",
        "user_agent": "hemoscan-fetch/1.0",
    },
}


def _download(url: str, target: Path, user_agent: str, attempts: int = 4) -> None:
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers={"User-Agent": user_agent})
        try:
            with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as handle:  # noqa: S310
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, handle, 1 << 20)
            if expected and target.stat().st_size != int(expected):
                # a connection that drops quietly leaves a short file; treat it like an error
                raise OSError(f"short download: {target.stat().st_size} of {expected} bytes")
            return
        except (OSError, urllib.error.URLError) as error:      # a dropped connection leaves a short file; start over
            if attempt == attempts:
                raise
            print(f"download failed ({error}); retry {attempt}/{attempts - 1}", file=sys.stderr)
            time.sleep(5 * attempt)


def fetch(name: str) -> int:
    src = SOURCES[name]
    if "archive" in src:                 # kept as a zip; the preparation scripts read it directly
        archive: Path = src["archive"]
        archive.parent.mkdir(parents=True, exist_ok=True)
        _download(src["url"], archive, src["user_agent"])
        digest = hashlib.new(src["algorithm"], archive.read_bytes()).hexdigest()
        if digest != src["checksum"]:
            archive.unlink()
            raise SystemExit(f"{name}: {src['algorithm']} mismatch ({digest}), archive deleted")
        return 1
    out: Path = src["out"]
    out.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "data" / "interim" / f"{name}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    _download(src["url"], archive, src["user_agent"])
    digest = hashlib.new(src["algorithm"], archive.read_bytes()).hexdigest()
    if digest != src["checksum"]:
        archive.unlink()
        raise SystemExit(f"{name}: {src['algorithm']} mismatch ({digest}), archive deleted")
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            base = Path(member).name
            if member.endswith("/") or base.startswith(".") or "__MACOSX" in member:
                continue        # folders and macOS metadata (._x.jpg, .DS_...)
            target = out / Path(member).parent.name / base if src["flatten"] else out / member
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(member))
            count += 1
    archive.unlink()
    for filename, url in src.get("extra", {}).items():
        _download(url, out / filename, src["user_agent"])
    (out / "PROVENANCE.json").write_text(json.dumps({
        "source": src["url"], "citation": src["citation"], src["algorithm"]: src["checksum"], "files": count,
    }, indent=1), encoding="utf-8")
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(SOURCES))
    args = parser.parse_args(argv)
    n = fetch(args.dataset)
    print(f"{args.dataset}: {n} files -> {SOURCES[args.dataset].get('out') or SOURCES[args.dataset]['archive']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
