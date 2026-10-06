"""Create a de-duplicated, subject-wise C-NMC ALL/HEM classification dataset.

The raw C-NMC archive is never modified. Every image is SHA-256 hashed; one
deterministic representative of each exact-byte duplicate group is copied to
``data/processed/leukemia_classification``.

Splits are made per subject (audit item D01): C-NMC file names carry the
subject as the token after ``UID_`` (``UID_11_3_2_all.bmp`` -> subject ``11``,
``UID_H10_4_1_hem.bmp`` -> ``H10``), and an image-wise split put 72 of 73
subjects into more than one split. Now every subject lands in exactly one
split, and near-duplicate images (perceptual dHash within a few bits) are
glued into the same group so a re-saved copy cannot straddle train and test.
``--group-by image`` restores the old image-wise split for comparison only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from tqdm import tqdm
except ImportError:  # progress bars only; CI runs the split logic without tqdm
    def tqdm(iterable=None, **_kwargs):
        return iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "processed" / "leukemia_classification"
CLASSES = ("all", "hem")
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ImageRecord:
    label: str
    source_path: Path
    source_relative_path: str
    source_fold: str | None
    sha256: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hash, de-duplicate and stratify C-NMC ALL/HEM cell images."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", type=Path, help="C-NMC root; defaults to configs/datasets.json.")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-by", choices=("subject", "image"), default="subject",
        help="subject: every C-NMC UID in one split (default); image: old image-wise split, comparison only.",
    )
    parser.add_argument(
        "--near-dup", choices=("pixel", "dhash", "off"), default="pixel",
        help="pixel: thumbnail candidates confirmed on cell pixels (default); dhash: legacy 64-bit hash.",
    )
    parser.add_argument(
        "--near-dup-distance", type=int, default=4,
        help="dHash bits within which two images are glued (only with --near-dup dhash).",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def read_dataset_config(config_path: Path) -> dict[str, Any]:
    try:
        return json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset config {config_path}: {error}") from error


def resolve_source(config: dict[str, Any]) -> Path:
    entry = config.get("datasets", {}).get("c_nmc_leukemia", {})
    for candidate_path in entry.get("candidate_paths", []):
        candidate = PROJECT_ROOT / candidate_path
        if candidate.is_dir():
            return candidate
    raise SystemExit("C-NMC source was not found from configs/datasets.json; use --source.")


def validate_ratios(args: argparse.Namespace) -> None:
    ratios = (args.train_ratio, args.val_ratio, args.test_ratio)
    if any(ratio <= 0 for ratio in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        raise SystemExit("--train-ratio, --val-ratio and --test-ratio must be positive and sum to 1.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
    except OSError as error:
        raise RuntimeError(f"Cannot hash {path}: {error}") from error
    return digest.hexdigest()


def infer_label_and_fold(source_root: Path, image_path: Path) -> tuple[str, str | None]:
    relative_parts = image_path.relative_to(source_root).parts
    labels = [part.casefold() for part in relative_parts[:-1] if part.casefold() in CLASSES]
    if len(set(labels)) != 1:
        raise RuntimeError(
            f"Cannot determine exactly one ALL/HEM label from path {image_path.relative_to(source_root)}"
        )
    folds = [part for part in relative_parts[:-1] if part.casefold().startswith("fold_")]
    return labels[0], (folds[0] if folds else None)


def discover_and_hash_images(source_root: Path, quiet: bool) -> tuple[list[ImageRecord], list[str]]:
    image_paths = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise SystemExit(f"No images were found under {source_root}")
    records: list[ImageRecord] = []
    errors: list[str] = []
    for path in tqdm(image_paths, desc="Hashing C-NMC", unit="image", disable=quiet):
        try:
            label, fold = infer_label_and_fold(source_root, path)
            digest = sha256_file(path)
        except RuntimeError as error:
            errors.append(str(error))
            continue
        records.append(
            ImageRecord(
                label=label,
                source_path=path,
                source_relative_path=path.relative_to(source_root).as_posix(),
                source_fold=fold,
                sha256=digest,
            )
        )
    return records, errors


def deduplicate(records: Iterable[ImageRecord]) -> tuple[list[ImageRecord], dict[str, Any]]:
    by_hash: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record)
    canonical: list[ImageRecord] = []
    duplicate_groups: list[dict[str, Any]] = []
    for digest, group in sorted(by_hash.items()):
        group = sorted(group, key=lambda record: record.source_relative_path)
        labels = sorted({record.label for record in group})
        if len(labels) != 1:
            paths = [record.source_relative_path for record in group]
            raise SystemExit(
                f"Conflicting ALL/HEM labels share SHA-256 {digest}: {paths}. Dataset was not written."
            )
        canonical.append(group[0])
        if len(group) > 1:
            duplicate_groups.append(
                {
                    "sha256": digest,
                    "label": labels[0],
                    "kept": group[0].source_relative_path,
                    "filtered": [record.source_relative_path for record in group[1:]],
                    "folds": sorted({record.source_fold for record in group if record.source_fold}),
                }
            )
    report = {
        "duplicate_groups": len(duplicate_groups),
        "duplicate_files_filtered": sum(len(group["filtered"]) for group in duplicate_groups),
        "duplicate_groups_detail": duplicate_groups,
    }
    return canonical, report


def subject_of(relative_path: str) -> str | None:
    """Subject token after ``UID_`` in the file name, or None when absent."""

    name = Path(relative_path).name
    if not name.upper().startswith("UID_"):
        return None
    parts = name.split("_")
    return parts[1] if len(parts) > 1 and parts[1] else None


def dhash64(path: Path) -> int:
    """64-bit difference hash: robust to re-encoding, small brightness shifts and noise."""

    from PIL import Image

    with Image.open(path) as image:
        g = image.convert("L").resize((9, 8))
        px = list(g.getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | int(px[row * 9 + col] > px[row * 9 + col + 1])
    return value


def near_duplicate_pairs(hashes: list[int], max_distance: int) -> list[tuple[int, int]]:
    """Index pairs whose hashes differ in at most ``max_distance`` bits.

    Banding: split each hash into ``max_distance + 1`` bands; by pigeonhole two
    hashes within the distance share at least one band exactly, so only those
    candidates are compared."""

    if max_distance <= 0 or len(hashes) < 2:
        return []
    bands = max_distance + 1
    width = 64 // bands
    buckets: defaultdict[tuple[int, int], list[int]] = defaultdict(list)
    for i, h in enumerate(hashes):
        for b in range(bands):
            shift = b * width
            size = 64 - shift if b == bands - 1 else width
            buckets[(b, (h >> shift) & ((1 << size) - 1))].append(i)
    pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        for a in range(len(members)):
            for c in range(a + 1, len(members)):
                i, j = members[a], members[c]
                if bin(hashes[i] ^ hashes[j]).count("1") <= max_distance:
                    pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


THUMB_PX = 16
THUMB_COSINE = 0.999
MAX_CELL_DIFFERENCE = 8.0   # mean |difference| on cell pixels, 0-255 scale
FOREGROUND_SUM = 45         # R+G+B above this is cell, not black background


def _thumbnail(path: Path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        v = np.asarray(image.convert("L").resize((THUMB_PX, THUMB_PX), Image.BILINEAR), dtype=np.float32).ravel()
    v -= v.mean()
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 0 else v


def cell_difference(a: Path, b: Path) -> float:
    """Mean absolute RGB difference over pixels that are cell in either image."""

    import numpy as np
    from PIL import Image

    with Image.open(a) as ia, Image.open(b) as ib:
        pa = np.asarray(ia.convert("RGB"), dtype=np.float32)
        pb = np.asarray(ib.convert("RGB").resize(ia.size), dtype=np.float32)
    mask = (pa.sum(2) > FOREGROUND_SUM) | (pb.sum(2) > FOREGROUND_SUM)
    return float(np.abs(pa - pb)[mask].mean()) if mask.any() else 0.0


def pixel_near_duplicate_pairs(paths: list[Path], *, quiet: bool = True) -> list[tuple[int, int]]:
    """Re-saved copies of one cell, found in two stages.

    A 64-bit dHash cannot tell C-NMC cells apart: they are round, centred and
    on black, so unrelated cells differ by ~6 bits and union-find chains the
    whole class into one group. Measured on the data: normalised 16-px
    thumbnails propose candidates (cosine > 0.999), and the mean difference on
    cell pixels confirms them — true copies differ by at most ~12 grey levels,
    unrelated cells by at least 13, so the cut sits at 8.
    """

    import numpy as np

    if len(paths) < 2:
        return []
    thumbs = np.stack([_thumbnail(p) for p in tqdm(paths, desc="thumbnails", unit="image", disable=quiet)])
    candidates: list[tuple[int, int]] = []
    for start in range(0, len(thumbs), 1000):
        similarity = thumbs[start:start + 1000] @ thumbs.T
        rows, cols = np.nonzero(similarity > THUMB_COSINE)
        keep = cols > rows + start
        candidates += list(zip((rows[keep] + start).tolist(), cols[keep].tolist()))
    return sorted(
        (i, j) for i, j in tqdm(candidates, desc="confirm", unit="pair", disable=quiet)
        if cell_difference(paths[i], paths[j]) < MAX_CELL_DIFFERENCE
    )


def build_groups(records: list[ImageRecord], group_by: str,
                 near_pairs: list[tuple[int, int]]) -> tuple[list[str], dict[str, Any]]:
    """Group id per record: the subject (or the image itself), merged across
    near-duplicate links between images of the same label."""

    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    if group_by == "subject":
        missing = [r.source_relative_path for r in records if subject_of(r.source_relative_path) is None]
        if missing:
            raise SystemExit(
                f"{len(missing)} files have no UID_ subject token, so a subject-wise split is impossible; "
                f"examples: {missing[:5]}. Fix the names or run with --group-by image (not patient-wise)."
            )
        first_of: dict[tuple[str, str], int] = {}
        for i, record in enumerate(records):
            key = (record.label, subject_of(record.source_relative_path) or "")
            if key in first_of:
                union(i, first_of[key])
            else:
                first_of[key] = i
    merged_by_near = 0
    for i, j in near_pairs:
        if records[i].label == records[j].label and find(i) != find(j):
            union(i, j)
            merged_by_near += 1
    roots = [find(i) for i in range(len(records))]
    names: dict[int, str] = {}
    for root in roots:
        if root not in names:
            subject = subject_of(records[root].source_relative_path)
            if group_by == "subject" and subject:
                names[root] = f"{records[root].label}:{subject}"
            else:
                names[root] = records[root].sha256[:16]
    groups = [f"G-{names[root]}" for root in roots]
    conflicting = [(records[i].source_relative_path, records[j].source_relative_path)
                   for i, j in near_pairs if records[i].label != records[j].label]
    report = {
        "group_by": group_by,
        "groups": len(set(groups)),
        "near_duplicate_pairs": len(near_pairs),
        "near_duplicate_merges": merged_by_near,
        "near_duplicates_with_conflicting_labels": conflicting[:50],
    }
    return groups, report


def group_stratified_split(records: list[ImageRecord], groups: list[str],
                           args: argparse.Namespace) -> dict[str, list[ImageRecord]]:
    """Whole groups go to one split. Per label, every split first gets one
    small group, then groups are taken largest first and each goes to the
    split furthest below its target share."""

    ratios = {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio}
    result: dict[str, list[ImageRecord]] = {split: [] for split in SPLITS}
    for label in CLASSES:
        members: defaultdict[str, list[ImageRecord]] = defaultdict(list)
        for record, group in zip(records, groups):
            if record.label == label:
                members[group].append(record)
        if len(members) < len(SPLITS):
            raise SystemExit(f"Class {label!r} has only {len(members)} groups; need at least {len(SPLITS)}.")
        order = sorted(members)
        random.Random(f"{args.seed}:{label}:groups").shuffle(order)
        order.sort(key=lambda g: -len(members[g]))
        total = sum(len(v) for v in members.values())
        filled = {split: 0 for split in SPLITS}
        for split in sorted(SPLITS, key=lambda s: ratios[s]):
            group = order.pop()
            result[split].extend(members[group])
            filled[split] += len(members[group])
        for group in order:
            split = max(SPLITS, key=lambda s: ratios[s] * total - filled[s])
            result[split].extend(members[group])
            filled[split] += len(members[group])
    for split in SPLITS:
        result[split].sort(key=lambda record: (record.label, record.sha256))
    return result


def audit_group_leakage(split_records: dict[str, list[ImageRecord]], group_of: dict[str, str]) -> dict[str, Any]:
    seen: defaultdict[str, set[str]] = defaultdict(set)
    for split, items in split_records.items():
        for record in items:
            seen[group_of[record.sha256]].add(split)
    leaking = sorted(g for g, splits in seen.items() if len(splits) > 1)
    if leaking:
        raise SystemExit(f"Group leakage after split, nothing written: {leaking[:10]}")
    per_split = {split: len({group_of[r.sha256] for r in items}) for split, items in split_records.items()}
    return {"groups_per_split": per_split, "groups_in_more_than_one_split": 0}


def stratified_split(records: Iterable[ImageRecord], args: argparse.Namespace) -> dict[str, list[ImageRecord]]:
    """Preserve every class's distribution while producing deterministic 80/10/10 splits."""
    by_label: defaultdict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_label[record.label].append(record)
    if set(by_label) != set(CLASSES):
        raise SystemExit(f"Expected classes {CLASSES}; found {sorted(by_label)}")
    result = {split: [] for split in SPLITS}
    for label in CLASSES:
        items = sorted(by_label[label], key=lambda record: record.sha256)
        rng = random.Random(f"{args.seed}:{label}")
        rng.shuffle(items)
        count = len(items)
        train_end = int(count * args.train_ratio)
        val_end = train_end + int(count * args.val_ratio)
        if train_end == 0 or val_end == train_end or val_end == count:
            raise SystemExit(f"Class {label!r} is too small for all requested splits.")
        result["train"].extend(items[:train_end])
        result["val"].extend(items[train_end:val_end])
        result["test"].extend(items[val_end:])
    for split in SPLITS:
        result[split].sort(key=lambda record: (record.label, record.sha256))
    return result


def prepare_destination(destination: Path, overwrite: bool) -> Path:
    destination = destination.resolve()
    processed_root = (PROJECT_ROOT / "data" / "processed").resolve()
    if not destination.is_relative_to(processed_root):
        raise SystemExit(f"Destination must be inside {processed_root}: {destination}")
    if destination.exists():
        if not overwrite:
            raise SystemExit(f"Destination already exists: {destination}\nUse --overwrite to rebuild generated data.")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    return destination


def copy_split_records(
    split_records: dict[str, list[ImageRecord]], destination: Path, quiet: bool,
    group_of: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
    counts: dict[str, dict[str, int]] = {}
    registry: list[dict[str, str]] = []
    for split in SPLITS:
        split_counts: Counter[str] = Counter()
        for record in tqdm(split_records[split], desc=f"Copying {split}", unit="image", disable=quiet):
            output_dir = destination / split / record.label
            output_dir.mkdir(parents=True, exist_ok=True)
            output_name = f"{record.sha256}{record.source_path.suffix.lower()}"
            output_path = output_dir / output_name
            try:
                shutil.copy2(record.source_path, output_path)
            except OSError as error:
                raise SystemExit(f"Could not copy {record.source_path} to {output_path}: {error}") from error
            split_counts[record.label] += 1
            registry.append(
                {
                    "split": split,
                    "group": (group_of or {}).get(record.sha256, ""),
                    "label": record.label,
                    "sha256": record.sha256,
                    "source_fold": record.source_fold or "",
                    "source_relative_path": record.source_relative_path,
                    "output_relative_path": output_path.relative_to(destination).as_posix(),
                }
            )
        counts[split] = {label: split_counts[label] for label in CLASSES}
    return counts, registry


def write_registry(destination: Path, rows: list[dict[str, str]]) -> None:
    field_names = [
        "split",
        "group",
        "label",
        "sha256",
        "source_fold",
        "source_relative_path",
        "output_relative_path",
    ]
    with (destination / "records.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(rows)


def validate_output_counts(counts: dict[str, dict[str, int]]) -> None:
    for split, class_counts in counts.items():
        if any(class_counts[label] < 1 for label in CLASSES):
            raise SystemExit(f"Output split {split!r} has an empty class: {class_counts}")


def main() -> int:
    args = parse_args()
    validate_ratios(args)
    config = read_dataset_config(args.config)
    source = args.source.resolve() if args.source else resolve_source(config)
    if not source.is_dir():
        raise SystemExit(f"Source directory does not exist: {source}")

    hashed_records, hash_errors = discover_and_hash_images(source, args.quiet)
    if hash_errors:
        examples = "\n".join(hash_errors[:10])
        raise SystemExit(f"Could not hash {len(hash_errors)} source files; no output was written:\n{examples}")
    clean_records, duplicate_report = deduplicate(hashed_records)
    if args.near_dup == "pixel":
        near_pairs = pixel_near_duplicate_pairs([r.source_path for r in clean_records], quiet=args.quiet)
    elif args.near_dup == "dhash":
        hashes = [dhash64(r.source_path) for r in tqdm(clean_records, desc="dHash", unit="image", disable=args.quiet)]
        near_pairs = near_duplicate_pairs(hashes, args.near_dup_distance)
    else:
        near_pairs = []
    groups, group_report = build_groups(clean_records, args.group_by, near_pairs)
    group_report["near_duplicate_method"] = args.near_dup
    group_of = {record.sha256: group for record, group in zip(clean_records, groups)}
    if args.group_by == "subject":
        split_records = group_stratified_split(clean_records, groups, args)
        group_report.update(audit_group_leakage(split_records, group_of))
    else:
        split_records = stratified_split(clean_records, args)
    destination = prepare_destination(args.destination, args.overwrite)
    split_counts, registry = copy_split_records(split_records, destination, args.quiet, group_of)
    validate_output_counts(split_counts)
    write_registry(destination, registry)

    source_class_counts = Counter(record.label for record in hashed_records)
    clean_class_counts = Counter(record.label for record in clean_records)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "research-only C-NMC ALL versus HEM cell classification",
        "source": str(source),
        "source_images_hashed": len(hashed_records),
        "source_class_counts": {label: source_class_counts[label] for label in CLASSES},
        "clean_images": len(clean_records),
        "clean_class_counts": {label: clean_class_counts[label] for label in CLASSES},
        "exact_sha256_duplicate_audit": duplicate_report,
        "split_ratios_requested": {"train": args.train_ratio, "val": args.val_ratio, "test": args.test_ratio},
        "split_counts": split_counts,
        "split_policy": (
            "Subject-wise: every C-NMC UID subject, merged with its near-duplicate images, appears in exactly one "
            "split; label-stratified by greedy group assignment after SHA-256 de-duplication."
            if args.group_by == "subject" else
            "Image-wise, label-stratified split after SHA-256 de-duplication (comparison only: subjects cross splits)."
        ),
        "group_audit": group_report,
        "class_balance_policy": "All de-duplicated cells are retained. ALL/HEM proportions are stratified across splits; class-balanced sampling is applied only during model training.",
        "registry": "records.csv",
        "clinical_note": "C-NMC labels individual cells as ALL/HEM. This research dataset cannot by itself validate diagnosis of acute leukemia from a patient blood smear.",
    }
    manifest_path = destination / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Source images hashed: {len(hashed_records)}")
    print(f"Exact duplicate groups: {duplicate_report['duplicate_groups']}; files filtered: {duplicate_report['duplicate_files_filtered']}")
    print(f"Clean images: {len(clean_records)}")
    print(f"Split counts: {split_counts}")
    print(f"Dataset created: {destination}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
