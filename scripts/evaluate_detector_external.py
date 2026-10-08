"""Detector #0 on whole smear fields from another laboratory (audit R01: no independent test).

    python scripts/evaluate_detector_external.py [--zip data/interim/blood_smear_cell_zenodo.zip]

Source: Chen R., "Blood Smear Cell Dataset", Zenodo 15676241 (2025), CC BY 4.0:
615 fields of 648 x 424 px with YOLO boxes for RBC, Schistocyte, PLT, GRAN,
MONO, LYM. The product detector knows RBC, WBC and Platelets, so the labels
are mapped: RBC and Schistocyte -> RBC, PLT -> Platelets, GRAN/MONO/LYM -> WBC.

The fields are unpacked into data/interim/zenodo_det/ (images as RGB PNG,
remapped labels) and scored with Ultralytics' own validator at the product's
detection settings (conf 0.25 for the counts; mAP over all confidences).
Also counted per field: how many white cells the detector finds against the
truth — the number the WBC formula and the blast signal depend on.

Writes reports/evaluation_external/detector_zenodo.json and .md.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

ZIP = ROOT / "data" / "interim" / "blood_smear_cell_zenodo.zip"
WORK = ROOT / "data" / "interim" / "zenodo_det"
OUT = ROOT / "reports" / "evaluation_external"
MAP = {0: 0, 1: 0, 2: 2, 3: 1, 4: 1, 5: 1}          # source class -> RBC 0, WBC 1, Platelets 2
NAMES = ["RBC", "WBC", "Platelets"]


def unpack(zip_path: Path) -> int:
    images, labels = WORK / "images" / "val", WORK / "labels" / "val"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not (name.startswith("dataset/images/") and name.endswith(".png")):
                continue
            stem = Path(name).stem
            target = images / f"{stem}.png"
            if not target.exists():
                Image.open(io.BytesIO(zf.read(name))).convert("RGB").save(target)
            rows = []
            for line in zf.read(f"dataset/labels/{stem}.txt").decode().splitlines():
                parts = line.split()
                if len(parts) >= 5 and int(parts[0]) in MAP:
                    rows.append(" ".join([str(MAP[int(parts[0])]), *parts[1:5]]))
            (labels / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
            n += 1
    (WORK / "data.yaml").write_text(
        f"path: {WORK.as_posix()}\ntrain: images/val\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(NAMES)), encoding="utf-8")
    return n


def white_cell_counts(detector) -> dict:
    found, truth = [], []
    for image_path in sorted((WORK / "images" / "val").glob("*.png")):
        label = (WORK / "labels" / "val" / f"{image_path.stem}.txt").read_text(encoding="utf-8").split("\n")
        truth.append(sum(1 for row in label if row.startswith("1 ")))
        result = detector.predict(source=str(image_path), conf=0.25, device="cpu", verbose=False)[0]
        found.append(int(sum(result.names[int(c)] == "WBC" for c in result.boxes.cls.cpu().numpy())) if result.boxes is not None else 0)
    found, truth = np.array(found), np.array(truth)
    with_wbc = truth > 0
    return {"fields": int(len(truth)), "fields_with_white_cells": int(with_wbc.sum()),
            "true_white_cells": int(truth.sum()), "detected_white_cells_conf_0_25": int(found.sum()),
            "fields_where_count_matches": round(float(np.mean(found[with_wbc] == truth[with_wbc])), 4) if with_wbc.any() else None,
            "false_white_cells_on_fields_without_any": int(found[~with_wbc].sum())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", type=Path, default=ZIP)
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    n = unpack(args.zip)
    weights = ps.resolve_checkpoint(None, ps.DETECTOR_CANDIDATES, "YOLO detector")
    detector = YOLO(str(weights))
    scaled = {}
    for scale in (1, 2):
        m = detector.val(data=str(WORK / "data.yaml"), split="val", device="cpu", conf=0.001, iou=0.6, imgsz=640 * scale,
                         verbose=False, plots=False, project=str(WORK / "runs"), name=f"val_x{scale}", exist_ok=True)
        rows = {}
        for i, name in enumerate(NAMES):
            p, r, ap50, ap = m.box.class_result(i)
            rows[name] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                          "map50": round(float(ap50), 4), "map50_95": round(float(ap), 4)}
        scaled[scale] = {"overall": {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4),
                                     "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4)},
                         "per_class": rows}
    metrics_overall, per_class = scaled[1]["overall"], scaled[1]["per_class"]
    counts = white_cell_counts(detector)
    bccd = {"precision": 0.8542, "recall": 0.8657, "map50": 0.9114, "map50_95": 0.6337}
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Chen R., Blood Smear Cell Dataset, Zenodo 15676241, CC BY 4.0",
        "fields": n, "class_mapping": "RBC+Schistocyte->RBC, PLT->Platelets, GRAN+MONO+LYM->WBC",
        "detector_sha256": ps.sha256_file(weights),
        "overall": metrics_overall, "per_class": per_class, "white_cells": counts,
        "scale_x2": scaled[2], "bccd_validation_for_comparison": bccd,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "detector_zenodo.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    o = metrics_overall
    lines = ["# Детектор №0 на снимках другой лаборатории", "",
             f"615 полей 648 × 424 px (Zenodo 15676241, CC BY 4.0). Классы сведены к классам детектора: "
             "эритроциты и шизоциты → RBC, тромбоциты → Platelets, гранулоциты, моноциты и лимфоциты → WBC.", "",
             "| | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|",
             f"| Все классы, этот набор | {o['precision']:.3f} | {o['recall']:.3f} | {o['map50']:.3f} | {o['map50_95']:.3f} |",
             f"| Для сравнения: валидация BCCD (своя) | {bccd['precision']:.3f} | {bccd['recall']:.3f} | {bccd['map50']:.3f} | {bccd['map50_95']:.3f} |"]
    for name, row in per_class.items():
        lines.append(f"| {name} | {row['precision']:.3f} | {row['recall']:.3f} | {row['map50']:.3f} | {row['map50_95']:.3f} |")
    s2 = scaled[2]
    lines += ["", "## Если увеличить кадр в 2 раза (эритроцит ≈ 64 px)", "",
              "| | Precision | Recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|",
              f"| Все классы | {s2['overall']['precision']:.3f} | {s2['overall']['recall']:.3f} | "
              f"{s2['overall']['map50']:.3f} | {s2['overall']['map50_95']:.3f} |"]
    for name, row in s2["per_class"].items():
        lines.append(f"| {name} | {row['precision']:.3f} | {row['recall']:.3f} | {row['map50']:.3f} | {row['map50_95']:.3f} |")
    lines += ["", "Детектор не ломается на чужой лаборатории — он ждёт клетки своего размера. Масштаб кадра должен "
              "задаваться калибровкой камеры (мкм на пиксель, план §1): кадр приводится к размеру, при котором "
              "эритроцит около 60–70 px.", ""]
    lines += ["", "## Лейкоциты по полям (уверенность ≥ 0,25, как в продукте, кадр как есть)", "",
              f"Истинных лейкоцитов: {counts['true_white_cells']} на {counts['fields_with_white_cells']} полях; "
              f"детектор нашёл {counts['detected_white_cells_conf_0_25']}. Число совпало на "
              f"{counts['fields_where_count_matches']:.0%} полей с лейкоцитами; на полях без лейкоцитов детектор "
              f"«нашёл» {counts['false_white_cells_on_fields_without_any']}.", "",
              "Масштаб другой: эритроцит здесь около 32 px, в BCCD — заметно крупнее. Это проверка переноса на "
              "другую камеру и увеличение, а не замена проверке на своих снимках.", ""]
    (OUT / "detector_zenodo.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
