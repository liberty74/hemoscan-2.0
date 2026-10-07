"""The ALL-like model (#4) on white cells from other laboratories, the way the product runs it.

    python scripts/evaluate_leukemia_external.py [--per-class 300]

The product sends every white cell the detector finds to the ALL model and
calls the case Red if any cell scores P(ALL) >= 0.5. The model was trained on
C-NMC: lymphoid cells only, cut out on black. Here it meets what a smear
really holds:

  * PBC (Barcelona): cells from healthy donors — every ALL-like call is a false alarm;
  * KU-Optofil: blasts (should be flagged) and the normal classes of patient smears.

Each picture goes the product's way: YOLO detector #0 finds the white cell
nearest the centre, the crop gets the product's 8 % margin, then #4 and the
five-class formula model #5 run on it. The formula's answer shows whether
"run #4 only on lymphoid-looking cells" would lose blasts.

Writes reports/evaluation_external/leukemia_on_other_labs.json and .md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

PBC = ROOT / "data" / "raw" / "pbc"
KU = ROOT / "data" / "processed" / "wbc_formula_v2"
OUT = ROOT / "reports" / "evaluation_external"
THRESHOLD = 0.5
PBC_WHITE = ["neutrophil", "eosinophil", "basophil", "lymphocyte", "monocyte", "ig", "erythroblast"]
KU_CLASSES = ["Blast", "ReactiveLymphocyte", "Lymphocyte", "Monocyte", "Neutrophil", "Eosinophil",
              "Basophil", "ImmatureGranulocyte", "Erythroblast"]
# KU cells are 128 px; scale them to the size the detector sees in PBC's 360 px fields
KU_UPSCALE = 3
# a healthy adult differential, for the "healthy smear of 100 white cells" estimate
HEALTHY_FORMULA = {"neutrophil": 0.60, "lymphocyte": 0.30, "monocyte": 0.06, "eosinophil": 0.03, "basophil": 0.01}


def samples(per_class: int, seed: int) -> list[tuple[str, str, Path]]:
    rng = random.Random(seed)
    out = []
    for cls in PBC_WHITE:
        files = sorted((PBC / cls).glob("*.jpg"))
        out += [("pbc", cls, p) for p in rng.sample(files, min(per_class, len(files)))]
    for cls in KU_CLASSES:
        # Blasts and reactive lymphocytes were never in #5's training: take every split.
        # The other classes only from the patient-held-out test split #5 never saw.
        splits = ("train", "val", "test") if cls in ("Blast", "ReactiveLymphocyte") else ("test",)
        files = sorted(p for s in splits for p in (KU / s / cls).glob("*.jpg"))
        out += [("ku", cls, p) for p in rng.sample(files, min(per_class, len(files)))]
    return out


def central_wbc(detector, image: np.ndarray) -> tuple[int, int, int, int] | None:
    result = detector.predict(source=image, conf=0.25, device="cpu", verbose=False)[0]
    if result.boxes is None:
        return None
    h, w = image.shape[:2]
    best, best_d = None, None
    for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)):
        if result.names[int(cls)] != "WBC":
            continue
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        d = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
        if best_d is None or d < best_d:
            best, best_d = tuple(int(round(v)) for v in box), d
    return best


def run(per_class: int, seed: int) -> dict:
    from ultralytics import YOLO

    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device("cpu")
    detector = YOLO(str(ps.resolve_checkpoint(None, ps.DETECTOR_CANDIDATES, "YOLO detector")))
    leukemia = ps.MobileNetClassifier(ps.resolve_checkpoint(None, ps.LEUKEMIA_CANDIDATES, "leukemia"),
                                      {"all", "hem"}, device, "#4")
    formula = ps.MobileNetClassifier(ps.resolve_checkpoint(None, ps.WBC_FORMULA_CANDIDATES, "formula"),
                                     {"Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"}, device, "#5")
    rows = []
    for n, (source, cls, path) in enumerate(samples(per_class, seed)):
        image = ps.imread_unicode(path)
        if image is None:
            continue
        if source == "ku":
            image = cv2.resize(image, None, fx=KU_UPSCALE, fy=KU_UPSCALE, interpolation=cv2.INTER_CUBIC)
        box = central_wbc(detector, image)
        row = {"source": source, "cell": cls, "file": path.name, "detected": box is not None}
        if box is not None:
            crop_l = ps.crop_detection(image, box, 0.08, leukemia.image_size)
            crop_f = ps.crop_detection(image, box, 0.08, formula.image_size)
            p_all = leukemia.predict([crop_l], 1)[0]["probabilities"]["all"]
            f = formula.predict([crop_f], 1)[0]
            row.update(p_all=round(float(p_all), 4), formula=f["predicted_class"],
                       formula_p=round(float(f["predicted_probability"]), 4))
        rows.append(row)
        if n % 200 == 0:
            print(f"{n} cells", flush=True)
    return {"rows": rows, "leukemia_checkpoint": leukemia.metadata()["sha256"],
            "formula_checkpoint": formula.metadata()["sha256"]}


def summarise(rows: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["source"], r["cell"])].append(r)
    table = []
    for (source, cell), items in groups.items():
        found = [r for r in items if r["detected"]]
        flagged = [r for r in found if r["p_all"] >= THRESHOLD]
        formula = Counter(r["formula"] for r in found)
        table.append({
            "source": source, "cell": cell, "n": len(items), "detected": len(found),
            "all_like": len(flagged),
            "all_like_rate": round(len(flagged) / len(found), 4) if found else None,
            "mean_p_all": round(float(np.mean([r["p_all"] for r in found])), 4) if found else None,
            "formula": dict(formula.most_common()),
            "lymphoid_by_formula": round((formula["Lymphocyte"] + formula["Monocyte"]) / len(found), 4) if found else None,
        })
    rate = {t["cell"]: t["all_like_rate"] for t in table if t["source"] == "pbc"}
    per_cell = sum(HEALTHY_FORMULA[c] * rate[c] for c in HEALTHY_FORMULA)
    # lineage gate: #4 only on cells the formula model calls Lymphocyte or Monocyte
    gated_rate = {}
    for t in table:
        if t["source"] != "pbc" or t["cell"] not in HEALTHY_FORMULA:
            continue
        found = [r for r in rows if r["source"] == "pbc" and r["cell"] == t["cell"] and r["detected"]]
        gated_rate[t["cell"]] = sum(r["p_all"] >= THRESHOLD and r["formula"] in ("Lymphocyte", "Monocyte") for r in found) / len(found)
    gated_per_cell = sum(HEALTHY_FORMULA[c] * gated_rate[c] for c in HEALTHY_FORMULA)
    blasts = [r for r in rows if r["cell"] == "Blast" and r["detected"]]
    return {
        "table": sorted(table, key=lambda t: (t["source"], t["cell"])),
        "healthy_smear_100_wbc": {
            "expected_all_like_cells": round(100 * per_cell, 2),
            "probability_red": round(1 - (1 - per_cell) ** 100, 4),
            "with_lineage_gate_expected": round(100 * gated_per_cell, 2),
            "with_lineage_gate_probability_red": round(1 - (1 - gated_per_cell) ** 100, 4),
        },
        "blasts_kept_by_lineage_gate": round(
            sum(r["formula"] in ("Lymphocyte", "Monocyte") for r in blasts) / len(blasts), 4) if blasts else None,
        "blasts_flagged_with_gate": round(
            sum(r["p_all"] >= THRESHOLD and r["formula"] in ("Lymphocyte", "Monocyte") for r in blasts) / len(blasts), 4)
        if blasts else None,
    }


NAMES = {"neutrophil": "нейтрофилы", "eosinophil": "эозинофилы", "basophil": "базофилы", "lymphocyte": "лимфоциты",
         "monocyte": "моноциты", "ig": "незрелые гранулоциты", "erythroblast": "эритробласты",
         "Blast": "бласты", "ReactiveLymphocyte": "реактивные лимфоциты", "Lymphocyte": "лимфоциты",
         "Monocyte": "моноциты", "Neutrophil": "нейтрофилы", "Eosinophil": "эозинофилы", "Basophil": "базофилы",
         "ImmatureGranulocyte": "незрелые гранулоциты", "Erythroblast": "эритробласты"}


def markdown(summary: dict) -> str:
    lines = ["# Модель ALL (№4) на клетках других лабораторий", "",
             "Путь как в продукте: детектор №0 → вырезка лейкоцита с полем 8 % → №4 и формула №5. "
             "ALL-подобная клетка — P(ALL) ≥ 0,5 (порог Red в продукте).", "",
             "| Источник | Клетки | Найдено детектором | ALL-подобных | Доля | №5 назвал лимфоцитом или моноцитом |",
             "|---|---|---|---|---|---|"]
    for t in summary["table"]:
        src = "PBC (здоровые доноры)" if t["source"] == "pbc" else "KU-Optofil"
        lines.append(f"| {src} | {NAMES.get(t['cell'], t['cell'])} | {t['detected']} / {t['n']} | {t['all_like']} | "
                     f"{t['all_like_rate']:.1%} | {t['lymphoid_by_formula']:.0%} |")
    h = summary["healthy_smear_100_wbc"]
    lines += ["", "## Что это значит для здорового мазка", "",
              f"Здоровый мазок, 100 лейкоцитов в обычной пропорции (60 % нейтрофилов, 30 % лимфоцитов, 6 % моноцитов, "
              f"3 % эозинофилов, 1 % базофилов): в среднем **{h['expected_all_like_cells']}** ALL-подобных клеток, "
              f"вероятность статуса Red **{h['probability_red']:.0%}**.", "",
              f"Если запускать №4 только на клетках, которые формула назвала лимфоцитом или моноцитом: "
              f"{h['with_lineage_gate_expected']} клеток, вероятность Red {h['with_lineage_gate_probability_red']:.0%}.",
              "", f"Бласты KU, которые такой фильтр пропустил бы к №4: {summary['blasts_kept_by_lineage_gate']:.1%}; "
              f"из них ALL-подобных: {summary['blasts_flagged_with_gate']:.1%} от всех бластов.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    result = run(args.per_class, args.seed)
    summary = summarise(result["rows"])
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "threshold": THRESHOLD,
               "per_class": args.per_class, "seed": args.seed, **summary,
               "checkpoints": {"leukemia_4": result["leukemia_checkpoint"], "formula_5": result["formula_checkpoint"]},
               "rows": result["rows"]}
    (OUT / "leukemia_on_other_labs.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "leukemia_on_other_labs.md").write_text(markdown(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
