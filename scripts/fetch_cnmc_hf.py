"""Download C-NMC 2019 from its Hugging Face mirror, one parquet part at a time.

    python scripts/fetch_cnmc_hf.py train      # 10 661 cells, 73 subjects -> data/raw/c_nmc_leukemia
    python scripts/fetch_cnmc_hf.py prelim     # 1 867 cells, 28 other subjects -> data/raw/c_nmc_prelim_test

The official copy (TCIA, doi:10.7937/tcia.2019.dc64i46r, CC BY 3.0) is 10 GB
behind Aspera and a login. The mirror keeps what an honest split needs: the
subject of every cell. The preliminary test set has subjects that never
appear in the training set — the fairest test available for ALL-vs-HEM.

The machine has little free RAM and disk, so each ~90 MB part is downloaded,
streamed in small batches, written as JPEG (quality 95, no chroma
subsampling) and deleted before the next. A provenance file records every
part's SHA-256 and what was written. Requires pyarrow (installed into
.tools/pylib so the shared environment is untouched).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / ".tools" / "pylib"))

import pyarrow.parquet as pq  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

SOURCES = {
    "train": {
        "repo": "dwb2023/cnmc-leukemia-2019",
        "parts": [f"data/train-{i:05d}-of-00013.parquet" for i in range(13)],
        "out": PROJECT_ROOT / "data" / "raw" / "c_nmc_leukemia",
    },
    "prelim": {
        "repo": "dwb2023/cnmc-leukemia-2019-test",
        "parts": [f"data/test-{i:05d}-of-00003.parquet" for i in range(3)],
        "out": PROJECT_ROOT / "data" / "raw" / "c_nmc_prelim_test",
    },
}


def _download(url: str, target: Path) -> str:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as handle:  # noqa: S310
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
            handle.write(chunk)
    return digest.hexdigest()


def _label(row: dict) -> str:
    for key in ("class_label", "label"):
        value = str(row.get(key) or "").strip().lower()
        if value in {"all", "hem"}:
            return value
        if value in {"cancer", "1"}:
            return "all"
        if value in {"healthy", "normal", "0"}:
            return "hem"
    raise ValueError(f"no ALL/HEM label in {sorted(row)}")


def _name(row: dict, label: str) -> str:
    original = str(row.get("original_image_name") or "").strip()
    if original.startswith("UID_"):
        return Path(original).stem + ".jpg"
    # the preliminary test set has no UID_ file names: rebuild one from its subject
    subject = str(row.get("subject_id") or row.get("source_patient_id") or "X").strip()
    number = row.get("image_number") or row.get("source_new_names") or "0"
    cells = row.get("cell_count") or 1
    return f"UID_{subject}_{Path(str(number)).stem}_{cells}_{label}.jpg"


def fetch(which: str, *, quality: int = 95, first_part: int = 0) -> dict:
    source = SOURCES[which]
    out: Path = source["out"]
    out.mkdir(parents=True, exist_ok=True)
    scratch = PROJECT_ROOT / "data" / "interim"
    scratch.mkdir(parents=True, exist_ok=True)
    previous = out / "PROVENANCE.json"
    provenance = json.loads(previous.read_text(encoding="utf-8")) if first_part and previous.exists() else {
        "source": f"https://huggingface.co/datasets/{source['repo']}",
        "original": "C-NMC 2019, TCIA, doi:10.7937/tcia.2019.dc64i46r, CC BY 3.0",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "jpeg_quality": quality,
        "parts": [],
    }
    provenance.setdefault("unreadable", [])
    written = sum(p["images"] for p in provenance["parts"])
    for part in source["parts"][first_part:]:
        url = f"https://huggingface.co/datasets/{source['repo']}/resolve/main/{part}"
        local = scratch / Path(part).name
        sha = _download(url, local)
        count = 0
        with local.open("rb") as handle:   # closed before unlink: Windows locks open files
            parquet = pq.ParquetFile(handle)
            columns = [c for c in parquet.schema_arrow.names if c != "image"]
            for batch in parquet.iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    label = _label(row)
                    image = row["image"]
                    data = image["bytes"] if isinstance(image, dict) else image
                    fold = row.get("fold")
                    folder = out / (f"fold_{fold}" if fold is not None else "") / label
                    folder.mkdir(parents=True, exist_ok=True)
                    target = folder / _name(row, label)
                    # on resume the interrupted part is written again over itself
                    if target.exists() and part != source["parts"][first_part]:
                        raise ValueError(f"two cells map to one file name: {target.name}")
                    try:
                        with Image.open(io.BytesIO(data)) as decoded:
                            decoded.convert("RGB").save(target, "JPEG", quality=quality, subsampling=0)
                    except (UnidentifiedImageError, OSError) as error:
                        # kept out of the dataset and on record, never silently dropped
                        provenance["unreadable"].append({"part": part, "name": target.name, "error": type(error).__name__})
                        continue
                    count += 1
            del parquet
        local.unlink()
        written += count
        provenance["parts"].append({"part": part, "sha256": sha, "images": count, "columns": columns})
        provenance["images"] = written
        (out / "PROVENANCE.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{part}: {count} images (total {written})", flush=True)
    provenance["images"] = written
    (out / "PROVENANCE.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=1), encoding="utf-8")
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", choices=sorted(SOURCES))
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--from-part", type=int, default=0, help="resume: parts before this one are already on disk")
    args = parser.parse_args(argv)
    result = fetch(args.which, quality=args.quality, first_part=args.from_part)
    print(f"Done: {result['images']} images -> {SOURCES[args.which]['out']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
