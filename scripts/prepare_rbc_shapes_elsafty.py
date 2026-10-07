"""Red-cell shapes from Elsafty_RBCs_for_Classification, split by slide (patient).

    python scripts/prepare_rbc_shapes_elsafty.py [--zip data/interim/elsafty_classification.zip]

Source: Elsafty A., Soliman A., Ahmed Y. "1 Million Segmented Red Blood Cells
With 240K Classified in 9 Shapes and 47K Patches of 25 Manual Blood Smears",
Scientific Data 11 (2024) 722; figshare 10.6084/m9.figshare.c.7220115, CC BY 4.0.

Why this set: every shape class was collected from every one of the 25 slides,
so normal and abnormal cells share a microscope, a stain and patients. The
registered oval models (#2/#10) were trained on normal cells from one source
and oval cells from another (audit D02); here the source cannot give the
answer away. File names start with the slide number, so the split is by
slide: no patient has cells on both sides.

Only the "Cropped images" are taken (not masks or segmented cells), at most
--train / --val / --test cells per class per split, written to
data/processed/rbc_elsafty/<split>/<class>/<file>.png with a manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "interim" / "elsafty_classification.zip"
OUT = ROOT / "data" / "processed" / "rbc_elsafty"
CLASSES = {
    "Rounded RBCs": "rounded", "Ovalocytes": "ovalocyte", "Borderline Ovalocytes": "borderline_ovalocyte",
    "Teardrops": "teardrop", "Burr Cells": "burr", "Fragmented RBCs": "fragmented",
    "Two Overlapping Cells": "two_overlapping", "Three Overlapping Cells": "three_overlapping",
    "Angled Cells": "angled",
}
# 25 slides: 17 to train, 3 to choose settings, 5 never touched until the test
SPLIT_SEED = 2024
N_VAL, N_TEST = 3, 5


def class_of(folder: str) -> str | None:
    """Map a folder name to a class code, tolerant of capitalisation and spacing."""
    key = re.sub(r"[^a-z]", "", folder.lower())
    for name, code in CLASSES.items():
        if re.sub(r"[^a-z]", "", name.lower()) in key or key in re.sub(r"[^a-z]", "", name.lower()):
            return code
    if "overlap" in key:
        return "three_overlapping" if "three" in key else "two_overlapping"
    return None


def slide_of(filename: str) -> str:
    match = re.match(r"\D*(\d+)", filename)
    if not match:
        raise ValueError(f"no slide number in {filename}")
    return match.group(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, default=ZIP)
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=600)
    ap.add_argument("--test", type=int, default=1500)
    args = ap.parse_args(argv)

    with zipfile.ZipFile(args.zip) as zf:
        members = defaultdict(list)          # class -> [(slide, member)]
        folders = Counter()
        for info in zf.infolist():
            path = PurePosixPath(info.filename)
            if info.is_dir() or path.suffix.lower() != ".png" or path.name.startswith("."):
                continue
            if not any("crop" in part.lower() for part in path.parts[:-1]):
                continue                     # masks and segmented images are not used
            folders[path.parent.name] += 1
            code = class_of(path.parent.name)
            if code is None:
                continue
            members[code].append((slide_of(path.name), info.filename))
        unknown = [f for f in folders if class_of(f) is None]
        if unknown:
            raise SystemExit(f"unrecognised class folders: {unknown}")
        slides = sorted({s for items in members.values() for s, _ in items}, key=int)
        rng = random.Random(SPLIT_SEED)
        order = slides[:]
        rng.shuffle(order)
        split_of = {s: "test" for s in order[:N_TEST]}
        split_of.update({s: "val" for s in order[N_TEST:N_TEST + N_VAL]})
        split_of.update({s: "train" for s in order[N_TEST + N_VAL:]})
        caps = {"train": args.train, "val": args.val, "test": args.test}
        counts: dict[str, Counter] = defaultdict(Counter)
        available: dict[str, Counter] = defaultdict(Counter)
        for code, items in sorted(members.items()):
            by_split = defaultdict(list)
            for slide, name in items:
                by_split[split_of[slide]].append(name)
            for split, names in by_split.items():
                available[split][code] = len(names)
                names.sort()
                rng.shuffle(names)
                target = OUT / split / code
                target.mkdir(parents=True, exist_ok=True)
                for name in names[:caps[split]]:
                    data = zf.read(name)
                    (target / PurePosixPath(name).name).write_bytes(data)
                    counts[split][code] += 1
            print(code, dict(counts_for(counts, code)), flush=True)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Elsafty_RBCs_for_Classification, figshare 25599981 (collection 10.6084/m9.figshare.c.7220115), CC BY 4.0",
        "citation": "Elsafty A., Soliman A., Ahmed Y. Scientific Data 11, 722 (2024)",
        "archive_md5": md5(args.zip),
        "class_folders": dict(folders),
        "split": "by slide (patient); seed %d" % SPLIT_SEED,
        "slides": {split: sorted([s for s, v in split_of.items() if v == split], key=int) for split in ("train", "val", "test")},
        "caps_per_class": caps,
        "counts": {split: dict(sorted(c.items())) for split, c in counts.items()},
        "available": {split: dict(sorted(c.items())) for split, c in available.items()},
    }
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["slides"]), json.dumps(manifest["counts"]))
    return 0


def counts_for(counts: dict[str, Counter], code: str) -> dict[str, int]:
    return {split: c[code] for split, c in counts.items() if c[code]}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
