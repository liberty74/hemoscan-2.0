"""Sickle cells end to end, as the product sees a picture: detector -> crop -> both sickle models.

    python scripts/evaluate_sickle_end_to_end.py

Uganda test pictures (scripts/prepare_sickle_uganda.py split). Per configuration:
  - of the cells the authors boxed as sickle, the share the product flags: the
    detector has a matching RBC box (centre inside, IoU >= 0.2) and either
    sickle model gives P >= 0.5 on its crop (box + 8 %, 128 px);
  - pictures with sickle cells whose flagged share reaches the product's Yellow
    line (>= 5 % of red cells);
  - red cells of negative pictures flagged, and negative pictures reaching Yellow.
Configurations: the registered models now, and the owner-approved replacements
(detector 2.1.0 candidate, PyTorch 1_sickle_uganda, Keras 9_sickle_uganda_v2).
Writes reports/evaluation_rbc/sickle_end_to_end.json and .md.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402
import prepare_sickle_uganda as prep  # noqa: E402
from evaluate_sickle import wilson  # noqa: E402
from evaluate_wbc_crops import predict  # noqa: E402

OUT = ROOT / "reports" / "evaluation_rbc"
YELLOW = 0.05
CONFIGS = {
    "сейчас (детектор 2.0.0, №1 и №9 1.0.0)": {
        "detector": ROOT / "models/checkpoints/bccd_yolov8n_baseline/weights/best.pt",
        "pt": ROOT / "models/checkpoints/1 (Детектор серповидных клеток)/best.pt",
        "keras": ROOT / "models/checkpoints_keras/9_sickle_mobilenetv3_large/best.keras",
    },
    "новое (детектор D11, 1_sickle_uganda, 9_sickle_uganda_v2)": {
        "detector": ROOT / "models/checkpoints/candidates/0_detector_sickle/weights/best.pt",
        "pt": ROOT / "models/checkpoints/candidates/1_sickle_uganda/best.pt",
        "keras": ROOT / "models/checkpoints_keras/candidates/9_sickle_uganda_v2/best.keras",
    },
}


def pictures(split: str = "test") -> list[tuple[str, int]]:
    raw = prep.RAW
    pos = sorted(int(p.stem) for p in (raw / "Positive" / "Labelled").glob("*.jpg"))
    neg = sorted(int(p.stem) for p in (raw / "Negative" / "Clear").glob("*.jpg"))
    return ([("pos", i) for i, s in prep.split_blocks(pos).items() if s == split]
            + [("neg", i) for i, s in prep.split_blocks(neg).items() if s == split])


def load(kind: str, i: int):
    raw = prep.RAW
    if kind == "neg":
        return ps.imread_unicode(raw / "Negative" / "Clear" / f"{i}.jpg"), []
    labelled = ps.imread_unicode(raw / "Positive" / "Labelled" / f"{i}.jpg")
    clean = ps.imread_unicode(raw / "Positive" / "Unlabelled" / f"{i}.jpg")
    if clean.shape != labelled.shape:
        clean = cv2.resize(clean, (labelled.shape[1], labelled.shape[0]), interpolation=cv2.INTER_AREA)
    return clean, prep.drawn_boxes(labelled, clean)


def run(config: dict, items: list) -> dict:
    from ultralytics import YOLO

    detector = YOLO(str(config["detector"]))
    with tempfile.TemporaryDirectory() as tmp:
        records = []          # (picture index, crop path)
        per_picture = []
        for n, (kind, i) in enumerate(items):
            image, drawn = load(kind, i)
            boxes = prep.rbc_boxes(detector, image)
            paths = []
            for k, box in enumerate(boxes):
                crop = ps.crop_detection(image, box, prep.PADDING, prep.SIZE)
                if crop is None:
                    continue
                path = Path(tmp) / f"{n}_{k}.png"
                cv2.imwrite(str(path), crop)
                paths.append((box, path))
            per_picture.append({"kind": kind, "drawn": drawn, "boxes": [b for b, _ in paths]})
            records += [(n, p) for _, p in paths]
        files = [p for _, p in records]
        names, probs = predict("pt", config["pt"], files)
        pt = probs[:, names.index("sickle")] >= 0.5
        names, probs = predict("keras", config["keras"], files)
        kr = probs[:, names.index("sickle")] >= 0.5
    flags = pt | kr
    cursor = 0
    found = boxed = neg_flagged = neg_cells = 0
    per = []
    pos_yellow = neg_yellow = pos_pictures = neg_pictures = 0
    for picture in per_picture:
        count = len(picture["boxes"])
        mine = flags[cursor:cursor + count]
        cursor += count
        share = float(mine.mean()) if count else 0.0
        per.append({"kind": picture["kind"], "red_cells": count, "flagged": int(mine.sum())})
        if picture["kind"] == "neg":
            neg_pictures += 1
            neg_cells += count
            neg_flagged += int(mine.sum())
            neg_yellow += share >= YELLOW
            continue
        pos_pictures += 1
        pos_yellow += share >= YELLOW
        for d in picture["drawn"]:
            boxed += 1
            best = max(((prep.iou(b, d), k) for k, b in enumerate(picture["boxes"])
                        if d[0] <= (b[0] + b[2]) / 2 <= d[2] and d[1] <= (b[1] + b[3]) / 2 <= d[3]), default=(0.0, -1))
            found += bool(best[0] >= prep.MATCH_IOU and mine[best[1]])
    return {
        "sickle_found_end_to_end": {"k": found, "n": boxed, "rate": round(found / boxed, 4), "ci95": wilson(found, boxed)},
        "positive_pictures_yellow": {"k": pos_yellow, "n": pos_pictures, "rate": round(pos_yellow / pos_pictures, 4)},
        "negative_cells_flagged": {"k": neg_flagged, "n": neg_cells, "rate": round(neg_flagged / neg_cells, 4),
                                   "ci95": wilson(neg_flagged, neg_cells)},
        "negative_pictures_yellow": {"k": neg_yellow, "n": neg_pictures, "rate": round(neg_yellow / neg_pictures, 4)},
        "pictures": per,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("train", "val", "test"), default="test")
    ap.add_argument("--only-new", action="store_true", help="only the owner-approved configuration")
    args = ap.parse_args(argv)
    items = pictures(args.split)
    configs = dict(list(CONFIGS.items())[1:]) if args.only_new else CONFIGS
    suffix = "" if args.split == "test" else f"_{args.split}"
    results = {}
    for label, config in configs.items():
        results[label] = run(config, items)
        print(label, json.dumps({k: v for k, v in results[label].items() if k != "pictures"}, ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sickle_end_to_end{suffix}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "split": args.split, "imgsz": prep.IMGSZ, "yellow_line": YELLOW,
        "configs": {k: {m: p.relative_to(ROOT).as_posix() for m, p in v.items()} for k, v in configs.items()},
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    pct = lambda r: f"{r['rate']:.1%} ({r['k']} из {r['n']})"  # noqa: E731
    lines = ["# Серповидные: путь продукта целиком (детектор → вырезка → обе модели)", "",
             "Тестовые снимки из Уганды. Клетка отмечена, если её нашёл детектор и её отметила хотя бы одна из двух моделей.", "",
             "| | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    rows = [("Серповидные клетки авторов, отмеченные продуктом", "sickle_found_end_to_end"),
            ("Снимки с серповидными, получившие жёлтый флаг (≥ 5 %)", "positive_pictures_yellow"),
            ("Эритроциты снимков без серповидных, отмеченные ложно", "negative_cells_flagged"),
            ("Снимки без серповидных с жёлтым флагом", "negative_pictures_yellow")]
    for title, key in rows:
        lines.append(f"| {title} | " + " | ".join(pct(results[c][key]) for c in results) + " |")
    (OUT / f"sickle_end_to_end{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
