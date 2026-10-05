"""Case Bundles -> CVAT pre-annotation (COCO 1.0), DATA_PROTOCOL.md §5.2.

    python scripts/export_cvat_preannotations.py reports/case_bundles/CASE-2026-000001/revision_0001 ... --out cvat_batch_01

For every sealed bundle: the source image (checked against its SHA-256 in the
bundle) is copied as ``<sample_id>__<case_id>.<ext>`` and every detected cell
becomes a COCO box with the model's class, so annotators correct boxes
instead of drawing 150 per field. Import into CVAT as "COCO 1.0".

What leaves HemoVault: the image, boxes, the sample ID (a slide pseudonym) and
a one-way group token per patient for the split. Never the patient pseudonym.

Output:
    <out>/images/*.jpg|png
    <out>/annotations/instances_default.json
    <out>/groups.csv          file_name,group  (all fields of one patient share a group)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

CATEGORIES = ("RBC", "WBC", "Platelets")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_token(tenant_id: str, patient_pseudonym: str) -> str:
    return hashlib.sha256(f"{tenant_id}:{patient_pseudonym}".encode("utf-8")).hexdigest()[:16]


def _source_artifact(bundle: dict) -> dict:
    wanted = (bundle.get("input") or {}).get("source_image_artifact_id")
    for artifact in bundle.get("artifacts", []):
        if artifact.get("artifact_id") == wanted or (not wanted and artifact.get("kind") == "source_image"):
            return artifact
    raise ValueError("bundle declares no source image")


def export(bundle_dirs: list[Path], out: Path) -> dict:
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    coco = {
        "info": {"description": "HemoScan pre-annotation", "version": "1.0"},
        "licenses": [],
        "categories": [{"id": i + 1, "name": name, "supercategory": ""} for i, name in enumerate(CATEGORIES)],
        "images": [],
        "annotations": [],
    }
    groups: list[tuple[str, str]] = []
    skipped: list[str] = []
    for bundle_dir in bundle_dirs:
        bundle_path = bundle_dir / "case_bundle.json"
        try:
            bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
            artifact = _source_artifact(bundle)
        except (OSError, ValueError) as error:
            skipped.append(f"{bundle_dir}: {error}")
            continue
        source = bundle_dir / artifact["relative_path"]
        if not source.is_file():
            skipped.append(f"{bundle_dir}: нет файла {artifact['relative_path']}")
            continue
        if _sha256(source) != artifact.get("sha256"):
            skipped.append(f"{bundle_dir}: SHA-256 снимка не совпадает с пакетом")
            continue
        file_name = f"{bundle['sample_id']}__{bundle['case_id']}{source.suffix.lower()}"
        shutil.copyfile(source, images_dir / file_name)
        meta = artifact.get("image_metadata") or {}
        image_id = len(coco["images"]) + 1
        coco["images"].append(
            {"id": image_id, "file_name": file_name, "width": meta.get("width_px"), "height": meta.get("height_px")}
        )
        groups.append((file_name, group_token(bundle.get("tenant_id", ""), bundle.get("patient_pseudonym", ""))))
        for cell in bundle.get("cells_analysis", []):
            if cell.get("canonical_type") not in CATEGORIES:
                continue
            x1, y1, x2, y2 = (float(v) for v in cell["canonical_bbox_xyxy"])  # half-open source pixels
            coco["annotations"].append(
                {
                    "id": len(coco["annotations"]) + 1,
                    "image_id": image_id,
                    "category_id": CATEGORIES.index(cell["canonical_type"]) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                    "attributes": {
                        "source": "model",
                        "model_status": cell.get("fused_cell_status", ""),
                        "cell_id": cell.get("cell_id", ""),
                        "unsure": False,
                    },
                }
            )
    (out / "annotations" / "instances_default.json").write_text(
        json.dumps(coco, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with (out / "groups.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_name", "group"])
        writer.writerows(groups)
    return {"images": len(coco["images"]), "boxes": len(coco["annotations"]), "skipped": skipped}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", nargs="+", type=Path, help="bundle revision folders (with case_bundle.json)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = export(args.bundles, args.out)
    for line in result["skipped"]:
        print(f"пропущено: {line}", file=sys.stderr)
    print(f"Снимков: {result['images']}, рамок: {result['boxes']}. Импорт в CVAT: COCO 1.0, папка {args.out}")
    return 0 if result["images"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
