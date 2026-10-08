"""AneRBC-I fields cut into the tiles the product feeds the anemia models, split by person.

    python scripts/prepare_anemia_tiles.py [--per-person 20]

The product cuts the smear field into a grid of 128 x 128 px tiles at native
resolution and classifies each tile (pipeline_supervisor.build_anemia_grid_patches);
the case score is the share of anemic-looking tiles. This script does the same
to AneRBC-I: each person is one field of 1224 x 960 px, so 9 x 7 = 63 whole
tiles, of which --per-person are kept (fixed random choice).

People (one field each) are split 70 / 15 / 15 into train / val / test with a
fixed seed, separately for anemic and healthy, so no person is on two sides.
The blood count of each person (HGB, MCV, MCH from CBC_reports) goes into
people.csv for the haemoglobin check.

Writes data/processed/anemia_tiles/<split>/<Anemic|Healthy>/<person>_rRcC.png,
people.csv and dataset_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "anerbc"
OUT = ROOT / "data" / "processed" / "anemia_tiles"
TILE = 128
SEED = 2026
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))
LABEL = {"Anemic": "Anemic", "Healthy": "Healthy"}


def blood_count(path: Path) -> dict[str, float | None]:
    values: dict[str, float | None] = {"HGB": None, "MCV": None, "MCH": None}
    if not path.exists():
        return values
    aliases = {"HGB": "HGB", "HB": "HGB", "HEMOGLOBIN": "HGB", "HAEMOGLOBIN": "HGB", "MCV": "MCV", "MCH": "MCH"}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        name = aliases.get(line.split(",")[0].strip().upper())
        if name in values and values[name] is None:
            match = re.search(r"(\d+(?:\.\d+)?)", line.split(",")[1] if "," in line else "")
            values[name] = float(match.group(1)) if match else None
    return values


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-person", type=int, default=20)
    args = ap.parse_args(argv)
    rng = random.Random(SEED)
    people = []
    for group in ("Anemic", "Healthy"):
        files = sorted((RAW / group / "Original_images").glob("*.png"))
        if not files:
            raise SystemExit(f"no images in {RAW / group / 'Original_images'}; run scripts/fetch_anerbc.py")
        order = files[:]
        rng.shuffle(order)
        n = len(order)
        cut1, cut2 = round(n * SPLITS[0][1]), round(n * (SPLITS[0][1] + SPLITS[1][1]))
        for i, path in enumerate(order):
            split = "train" if i < cut1 else ("val" if i < cut2 else "test")
            people.append((group, path, split))
    rows, counts = [], {}
    for group, path, split in sorted(people, key=lambda x: (x[0], x[1].name)):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        grid = [(r, c) for r in range(h // TILE) for c in range(w // TILE)]
        chosen = sorted(random.Random(f"{SEED}-{path.name}").sample(grid, min(args.per_person, len(grid))))
        target = OUT / split / LABEL[group]
        target.mkdir(parents=True, exist_ok=True)
        person = path.stem
        for r, c in chosen:
            tile = image[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
            cv2.imwrite(str(target / f"{person}_r{r}c{c}.png"), tile)
        counts.setdefault(split, {}).setdefault(LABEL[group], 0)
        counts[split][LABEL[group]] += len(chosen)
        cbc = blood_count(RAW / group / "CBC_reports" / f"{person}.txt")
        rows.append({"person": person, "label": LABEL[group], "split": split, "tiles": len(chosen), **cbc})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "people.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "AneRBC-I Original_images, Mendeley Data hms3sjzt7f v1, CC BY 4.0 (Shahzad et al., Database 2024)",
        "tile": TILE, "per_person": args.per_person, "seed": SEED,
        "split": "by person (one field per person), stratified by label, 70/15/15",
        "same_as": "pipeline_supervisor.build_anemia_grid_patches (whole tiles only)",
        "people": {s: {l: sum(1 for r in rows if r["split"] == s and r["label"] == l) for l in LABEL.values()} for s, _ in SPLITS},
        "tiles": counts,
        "people_csv_sha256": hashlib.sha256((OUT / "people.csv").read_bytes()).hexdigest(),
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["people"]), json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
