"""Subject-wise C-NMC split (audit item D01): no subject and no near-duplicate
image may appear in more than one of train / val / test."""

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_leukemia_dataset.py"
spec = importlib.util.spec_from_file_location("prepare_leukemia_dataset", SCRIPT)
prep = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prep          # dataclasses look the module up while building the class
spec.loader.exec_module(prep)


def _args(**kw):
    base = dict(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
    base.update(kw)
    return argparse.Namespace(**base)


def _records(n_all=24, n_hem=12, seed=0):
    rng = random.Random(seed)
    recs = []
    for label, n, prefix in (("all", n_all, ""), ("hem", n_hem, "H")):
        for s in range(1, n + 1):
            for img in range(rng.randint(3, 40)):
                name = f"UID_{prefix}{s}_{img}_1_{label}.bmp"
                sha = f"{label}{s:03d}{img:04d}".ljust(64, "0")
                recs.append(prep.ImageRecord(label, Path(name), f"fold_0/{label}/{name}", "fold_0", sha))
    return recs


def test_subject_token():
    assert prep.subject_of("fold_0/all/UID_11_3_2_all.bmp") == "11"
    assert prep.subject_of("UID_H10_4_1_hem.bmp") == "H10"
    assert prep.subject_of("cell_001.bmp") is None


def test_no_subject_crosses_splits_and_classes_are_present():
    recs = _records()
    groups, report = prep.build_groups(recs, "subject", [])
    assert report["groups"] == 36
    split = prep.group_stratified_split(recs, groups, _args())
    group_of = {r.sha256: g for r, g in zip(recs, groups)}
    audit = prep.audit_group_leakage(split, group_of)
    assert audit["groups_in_more_than_one_split"] == 0
    for name in prep.SPLITS:
        labels = {r.label for r in split[name]}
        assert labels == {"all", "hem"}, name
    train_share = len(split["train"]) / len(recs)
    assert 0.65 <= train_share <= 0.9


def test_near_duplicates_of_different_subjects_end_up_together():
    recs = _records()
    a = next(i for i, r in enumerate(recs) if r.label == "all" and "UID_1_" in r.source_relative_path)
    b = next(i for i, r in enumerate(recs) if r.label == "all" and "UID_7_" in r.source_relative_path)
    groups, report = prep.build_groups(recs, "subject", [(a, b)])
    assert groups[a] == groups[b]
    assert report["near_duplicate_merges"] == 1
    split = prep.group_stratified_split(recs, groups, _args())
    where = {r.sha256: s for s, items in split.items() for r in items}
    assert where[recs[a].sha256] == where[recs[b].sha256]


def test_missing_uid_blocks_subject_split():
    recs = _records()
    recs.append(prep.ImageRecord("all", Path("cell.bmp"), "all/cell.bmp", None, "f" * 64))
    with pytest.raises(SystemExit):
        prep.build_groups(recs, "subject", [])
    groups, _ = prep.build_groups(recs, "image", [])
    assert len(set(groups)) == len(recs)


def test_leakage_audit_refuses_a_split_subject():
    recs = _records()
    groups, _ = prep.build_groups(recs, "subject", [])
    split = prep.group_stratified_split(recs, groups, _args())
    group_of = {r.sha256: g for r, g in zip(recs, groups)}
    moved = split["train"].pop(0)
    split["test"].append(moved)
    if any(group_of[r.sha256] == group_of[moved.sha256] for r in split["train"]):
        with pytest.raises(SystemExit):
            prep.audit_group_leakage(split, group_of)


def test_near_duplicate_pairs_banding():
    rng = np.random.default_rng(1)
    base = [int(rng.integers(0, 2**63)) for _ in range(200)]
    hashes = base + [base[5] ^ 0b1011, base[9] ^ ((1 << 40) - 1)]   # 3 bits off; 40 bits off
    pairs = prep.near_duplicate_pairs(hashes, 4)
    assert (5, 200) in pairs
    assert (9, 201) not in pairs


def test_dhash_survives_noise_but_not_a_different_image(tmp_path):
    rng = np.random.default_rng(2)
    img = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    img = np.asarray(Image.fromarray(img).resize((16, 16)).resize((128, 128)))  # smooth structure
    noisy = np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    other = np.asarray(Image.fromarray((rng.random((16, 16, 3)) * 255).astype(np.uint8)).resize((128, 128)))
    paths = []
    for name, arr in (("a.png", img), ("b.png", noisy), ("c.png", other)):
        Image.fromarray(arr).save(tmp_path / name)
        paths.append(tmp_path / name)
    ha, hb, hc = (prep.dhash64(p) for p in paths)
    assert bin(ha ^ hb).count("1") <= 4
    assert bin(ha ^ hc).count("1") > 8


def test_pixel_detector_links_resaved_cells_but_not_lookalikes(tmp_path):
    """Measured on C-NMC: centred round cells on black fool a 64-bit dHash, so
    unrelated cells chained into one group. The pixel detector links a
    re-saved copy and leaves a different cell of the same size alone."""

    import numpy as np
    from PIL import Image, ImageDraw

    def cell(seed: int) -> Image.Image:
        rng = np.random.default_rng(seed)
        img = Image.new("RGB", (120, 120), (0, 0, 0))
        ImageDraw.Draw(img).ellipse((25, 25, 95, 95), fill=(150, 90, 170))
        arr = np.asarray(img).astype(np.int16)
        texture = rng.normal(0, 25, (120, 120, 1))
        arr = np.where(arr.sum(2, keepdims=True) > 0, np.clip(arr + texture, 0, 255), 0)
        return Image.fromarray(arr.astype(np.uint8))

    a, b = tmp_path / "UID_1_1_1_all.png", tmp_path / "UID_9_4_1_all.jpg"
    other = tmp_path / "UID_2_1_1_all.png"
    cell(1).save(a)
    cell(1).save(b, quality=90)          # the same cell, re-encoded under another subject
    cell(2).save(other)                  # same shape and size, different cell
    assert prep.pixel_near_duplicate_pairs([a, b, other]) == [(0, 1)]
    assert prep.cell_difference(a, other) > prep.MAX_CELL_DIFFERENCE
