"""Own-dataset tooling (DATA_PROTOCOL.md): Case Bundle -> CVAT pre-annotation,
corrected CVAT export -> YOLO dataset split by patient without leakage."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cvat = _load("export_cvat_preannotations")
build = _load("build_detector_dataset")


def _bundle(folder: Path, *, case_id: str, sample_id: str, patient: str, seed: int, tamper: bool = False) -> Path:
    folder.mkdir(parents=True)
    image_path = folder / "artifacts" / "input" / "source_image.png"
    image_path.parent.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)).save(image_path)
    sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
    bundle = {
        "case_id": case_id,
        "sample_id": sample_id,
        "tenant_id": "LAB-TEST",
        "patient_pseudonym": patient,
        "input": {"source_image_artifact_id": "ART-SOURCE-IMAGE"},
        "artifacts": [
            {"artifact_id": "ART-SOURCE-IMAGE", "kind": "source_image", "relative_path": "artifacts/input/source_image.png",
             "sha256": "0" * 64 if tamper else sha, "image_metadata": {"width_px": 80, "height_px": 60}}
        ],
        "cells_analysis": [
            {"cell_id": "C1", "canonical_type": "RBC", "canonical_bbox_xyxy": [10, 10, 30, 26], "fused_cell_status": "Green"},
            {"cell_id": "C2", "canonical_type": "WBC", "canonical_bbox_xyxy": [40, 20, 60, 44], "fused_cell_status": "Red"},
        ],
    }
    (folder / "case_bundle.json").write_text(json.dumps(bundle), encoding="utf-8")
    return folder


class TestPreannotation:
    def test_boxes_names_and_privacy(self, tmp_path):
        b1 = _bundle(tmp_path / "b1", case_id="CASE-1", sample_id="SLD-0001", patient="PT-SECRET-A", seed=1)
        b2 = _bundle(tmp_path / "b2", case_id="CASE-2", sample_id="SLD-0002", patient="PT-SECRET-A", seed=2)
        out = tmp_path / "out"
        result = cvat.export([b1, b2], out)
        assert result == {"images": 2, "boxes": 4, "skipped": []}

        coco = json.loads((out / "annotations" / "instances_default.json").read_text(encoding="utf-8"))
        assert [c["name"] for c in coco["categories"]] == ["RBC", "WBC", "Platelets"]
        assert coco["images"][0]["file_name"] == "SLD-0001__CASE-1.png"
        wbc = next(a for a in coco["annotations"] if a["category_id"] == 2)
        assert wbc["bbox"] == [40.0, 20.0, 20.0, 24.0] and wbc["attributes"]["model_status"] == "Red"

        groups = list(csv.DictReader((out / "groups.csv").open(encoding="utf-8")))
        assert groups[0]["group"] == groups[1]["group"]          # same patient, same group
        everything = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.suffix in {".json", ".csv"})
        assert "PT-SECRET-A" not in everything                    # the pseudonym never leaves

    def test_tampered_image_is_refused(self, tmp_path):
        bad = _bundle(tmp_path / "bad", case_id="CASE-9", sample_id="SLD-0009", patient="P", seed=3, tamper=True)
        result = cvat.export([bad], tmp_path / "out")
        assert result["images"] == 0 and "SHA-256" in result["skipped"][0]
        assert cvat.main([str(bad), "--out", str(tmp_path / "out2")]) == 1


def _corrected_export(tmp_path: Path, patients: int = 12, fields: int = 3):
    """A CVAT export after correction: some boxes unsure, one not_object."""

    images_dir = tmp_path / "images"
    images_dir.mkdir()
    coco = {"categories": [{"id": 1, "name": "RBC"}, {"id": 2, "name": "WBC"}, {"id": 3, "name": "Platelets"},
                           {"id": 4, "name": "not_object"}], "images": [], "annotations": []}
    rows = []
    rng = np.random.default_rng(0)
    for p in range(patients):
        for f in range(fields):
            name = f"SLD-{p:04d}__F{f}.png"
            # every field gets its own random texture: no accidental near-duplicates
            Image.fromarray(rng.integers(0, 255, (50, 100, 3), dtype=np.uint8)).save(images_dir / name)
            image_id = len(coco["images"]) + 1
            coco["images"].append({"id": image_id, "file_name": name, "width": 100, "height": 50})
            for cat, bbox, attrs in ((1, [10, 5, 20, 10], {}), (2, [50, 20, 10, 10], {}),
                                     (3, [0, 0, 5, 5], {"unsure": True}), (4, [70, 30, 5, 5], {})):
                coco["annotations"].append({"id": len(coco["annotations"]) + 1, "image_id": image_id,
                                            "category_id": cat, "bbox": bbox, "attributes": attrs})
            rows.append((name, f"G{p:02d}"))
    coco_path = tmp_path / "instances_default.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    groups = tmp_path / "groups.csv"
    with groups.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([("file_name", "group"), *rows])
    return coco_path, images_dir, groups


class TestDetectorDataset:
    def test_patients_never_straddle_splits_and_labels_are_yolo(self, tmp_path):
        coco, images, groups = _corrected_export(tmp_path)
        manifest = build.build(coco, images, groups, tmp_path / "ds", near_dup_distance=0, version="HSD-TEST-1")
        split_by_group: dict[str, set[str]] = {}
        for f in manifest["files"]:
            split_by_group.setdefault(f["group"], set()).add(f["split"])
        assert all(len(s) == 1 for s in split_by_group.values())
        assert manifest["dropped"] == {"unsure": 36, "class:not_object": 36}

        first = manifest["files"][0]
        label = (tmp_path / "ds" / "labels" / first["split"] / Path(first["file"]).with_suffix(".txt").name).read_text()
        assert label.splitlines() == ["0 0.200000 0.200000 0.200000 0.200000", "1 0.550000 0.500000 0.100000 0.200000"]
        data = (tmp_path / "ds" / "data.yaml").read_text(encoding="utf-8")
        assert "train: images/train" in data and "2: Platelets" in data
        assert manifest["dataset_version"] == "HSD-TEST-1" and len(manifest["files"][0]["sha256"]) == 64

    def test_sealed_test_groups_go_to_test_whole(self, tmp_path):
        coco, images, groups = _corrected_export(tmp_path)
        manifest = build.build(coco, images, groups, tmp_path / "ds", sealed_test={"G03", "G07"}, near_dup_distance=0)
        test_groups = {f["group"] for f in manifest["files"] if f["split"] == "test"}
        assert test_groups == {"G03", "G07"}

    def test_reshot_field_is_glued_to_its_twin(self, tmp_path):
        coco_path, images, groups = _corrected_export(tmp_path, patients=6)
        # a field of patient G05 is the same picture as one of G00, saved again
        Image.open(images / "SLD-0000__F0.png").save(images / "SLD-0005__F0.png")
        manifest = build.build(coco_path, images, groups, tmp_path / "ds", sealed_test={"G00"}, near_dup_distance=4)
        assert manifest["cross_group_near_duplicates"] >= 1
        split = {f["file"]: f["split"] for f in manifest["files"]}
        assert split["SLD-0005__F0.png"] == split["SLD-0000__F0.png"] == "test"

    def test_field_without_patient_group_is_refused(self, tmp_path):
        coco, images, groups = _corrected_export(tmp_path, patients=2)
        groups.write_text("file_name,group\nSLD-0000__F0.png,G00\n", encoding="utf-8")
        with pytest.raises(ValueError, match="группы пациента"):
            build.build(coco, images, groups, tmp_path / "ds")
        assert build.main([str(coco), "--images", str(images), "--groups", str(groups), "--out", str(tmp_path / "x")]) == 2
