"""Corrected CVAT export (COCO 1.0) -> YOLO detector dataset, DATA_PROTOCOL.md §5–7.

    python scripts/build_detector_dataset.py cvat_export/annotations/instances_default.json \
        --images cvat_export/images --groups cvat_batch_01/groups.csv \
        --sealed-test sealed_test_groups.txt --out data/processed/hemoscan_detector --version HSD-2026.11-1

Split rules, the ones that keep a test honest:

* The unit is the patient group from ``groups.csv`` (written by
  export_cvat_preannotations.py). A field without a group is refused: there is
  no safe way to guess which patient it belongs to.
* Near-duplicate fields (dHash within ``--near-dup-distance`` bits) are glued
  into one group, so a re-shot field cannot sit in both train and test.
* Groups listed in ``--sealed-test`` go to test, whole. Without that list the
  split is a deterministic hash of the group: 65 / 15 / 20 % train / val / test.

Boxes marked ``unsure`` and classes outside RBC / WBC / Platelets (for example
``not_object``) are dropped and counted. The manifest records every file's
SHA-256, its split and group, and the class counts per split.
Train with: python scripts/train_yolov8_detector.py --data <out>/data.yaml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

CLASSES = ("RBC", "WBC", "Platelets")
ALIASES = {"rbc": 0, "wbc": 1, "platelets": 2, "platelet": 2, "plt": 2}
SPLITS = ("train", "val", "test")


def _leukemia_helpers():
    path = Path(__file__).with_name("prepare_leukemia_dataset.py")
    spec = importlib.util.spec_from_file_location("prepare_leukemia_dataset", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module.dhash64, module.near_duplicate_pairs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unsure(annotation: dict) -> bool:
    value = (annotation.get("attributes") or {}).get("unsure", False)
    return value is True or str(value).strip().lower() in {"true", "1", "yes", "да"}


def hash_split(group: str, *, with_test: bool = True) -> str:
    """Deterministic 65/15/20 split by group; 65/15 when the test is sealed by hand."""

    bucket = int(hashlib.sha256(group.encode("utf-8")).hexdigest()[:8], 16) % (100 if with_test else 80)
    return "train" if bucket < 65 else "val" if bucket < 80 else "test"


def build(
    coco_path: Path,
    images_dir: Path,
    groups_path: Path,
    out: Path,
    *,
    sealed_test: set[str] | None = None,
    near_dup_distance: int = 4,
    version: str | None = None,
) -> dict:
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    with groups_path.open(encoding="utf-8", newline="") as handle:
        group_of = {row["file_name"]: row["group"] for row in csv.DictReader(handle)}

    images = sorted(coco.get("images", []), key=lambda image: image["file_name"])
    ungrouped = [image["file_name"] for image in images if image["file_name"] not in group_of]
    missing = [image["file_name"] for image in images if not (images_dir / image["file_name"]).is_file()]
    if ungrouped or missing:
        raise ValueError(
            (f"нет группы пациента у {len(ungrouped)} снимков: {ungrouped[:5]}. " if ungrouped else "")
            + (f"нет файлов: {missing[:5]}" if missing else "")
        )

    # Union-find over images: same patient group, or near-duplicate pixels.
    parent = list(range(len(images)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    first: dict[str, int] = {}
    for index, image in enumerate(images):
        group = group_of[image["file_name"]]
        if group in first:
            union(first[group], index)
        else:
            first[group] = index
    cross_group_duplicates = 0
    if near_dup_distance > 0 and len(images) > 1:
        dhash64, near_duplicate_pairs = _leukemia_helpers()
        hashes = [dhash64(images_dir / image["file_name"]) for image in images]
        for i, j in near_duplicate_pairs(hashes, near_dup_distance):
            if group_of[images[i]["file_name"]] != group_of[images[j]["file_name"]]:
                cross_group_duplicates += 1
            union(i, j)

    components: dict[int, list[int]] = defaultdict(list)
    for index in range(len(images)):
        components[find(index)].append(index)
    split_of: dict[int, str] = {}
    sealed_test = sealed_test or set()
    for root, members in components.items():
        member_groups = sorted({group_of[images[i]["file_name"]] for i in members})
        if sealed_test:
            split = "test" if sealed_test & set(member_groups) else hash_split(member_groups[0], with_test=False)
        else:
            split = hash_split(member_groups[0])
        for i in members:
            split_of[i] = split

    boxes: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        boxes[annotation["image_id"]].append(annotation)
    category_name = {c["id"]: str(c["name"]) for c in coco.get("categories", [])}

    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    counts = {split: Counter() for split in SPLITS}
    dropped = Counter()
    files = []
    for index, image in enumerate(images):
        split = split_of[index]
        source = images_dir / image["file_name"]
        w, h = float(image["width"]), float(image["height"])
        lines = []
        for annotation in boxes.get(image["id"], []):
            name = category_name.get(annotation["category_id"], "?")
            cls = ALIASES.get(name.strip().lower())
            if cls is None:
                dropped[f"class:{name}"] += 1
                continue
            if _unsure(annotation):
                dropped["unsure"] += 1
                continue
            x, y, bw, bh = (float(v) for v in annotation["bbox"])
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 - x1 < 1 or y2 - y1 < 1:
                dropped["empty_box"] += 1
                continue
            lines.append(
                f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
            )
            counts[split][CLASSES[cls]] += 1
        shutil.copyfile(source, out / "images" / split / source.name)
        (out / "labels" / split / f"{source.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        files.append(
            {"file": source.name, "split": split, "group": group_of[image["file_name"]], "sha256": _sha256(source), "boxes": len(lines)}
        )

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
        encoding="utf-8",
    )
    groups_per_split = {split: sorted({f["group"] for f in files if f["split"] == split}) for split in SPLITS}
    manifest = {
        "dataset_version": version or f"HSD-{datetime.now(timezone.utc):%Y.%m.%d}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_coco_sha256": _sha256(coco_path),
        "classes": list(CLASSES),
        "split_unit": "patient group, merged across near-duplicate fields",
        "sealed_test_groups": sorted(sealed_test),
        "near_dup_distance": near_dup_distance,
        "cross_group_near_duplicates": cross_group_duplicates,
        "groups_per_split": {split: len(groups) for split, groups in groups_per_split.items()},
        "class_counts": {split: dict(counts[split]) for split in SPLITS},
        "dropped": dict(dropped),
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("coco", type=Path)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sealed-test", type=Path, help="one patient group per line")
    parser.add_argument("--near-dup-distance", type=int, default=4)
    parser.add_argument("--version")
    args = parser.parse_args(argv)
    sealed = None
    if args.sealed_test:
        sealed = {line.strip() for line in args.sealed_test.read_text(encoding="utf-8").splitlines() if line.strip()}
    try:
        manifest = build(
            args.coco, args.images, args.groups, args.out,
            sealed_test=sealed, near_dup_distance=args.near_dup_distance, version=args.version,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"Набор не собран: {error}", file=sys.stderr)
        return 2
    sizes = {s: sum(1 for f in manifest["files"] if f["split"] == s) for s in SPLITS}
    print(f"{manifest['dataset_version']}: снимков train/val/test = {sizes['train']}/{sizes['val']}/{sizes['test']}, "
          f"отброшено {dict(manifest['dropped'])}. Обучение: --data {args.out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
