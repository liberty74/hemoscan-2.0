"""The nine-class WBC candidate on another laboratory's cells (Barcelona PBC).

    python scripts/evaluate_wbc_v2_external.py models/checkpoints/candidates/5_wbc_formula_v2/best.pt

PBC shares seven of the candidate's nine classes (no blasts or reactive
lymphocytes; its "IG" folder holds promyelocytes, myelocytes and
metamyelocytes). Every PBC cell is scored against the candidate's full
output, so a neutrophil called "Blast" counts as a miss. The five formula
classes are reported the same way as for the registered #5/#13, so the
numbers line up. No patient IDs in PBC: intervals would be per cell, so none
are claimed here.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
PBC = PROJECT_ROOT / "data" / "raw" / "pbc"
OUT = PROJECT_ROOT / "reports" / "evaluation_external"
FOLDER_TO_CLASS = {
    "basophil": "Basophil", "eosinophil": "Eosinophil", "lymphocyte": "Lymphocyte", "monocyte": "Monocyte",
    "neutrophil": "Neutrophil", "ig": "ImmatureGranulocyte", "erythroblast": "Erythroblast",
}
FORMULA5 = ("Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    checkpoint = Path(argv[0]) if argv else PROJECT_ROOT / "models/checkpoints/candidates/5_wbc_formula_v2/best.pt"
    label = argv[1] if len(argv) > 1 else "candidate_5_wbc_formula_v2"

    import torch
    from PIL import Image

    from export_pytorch_test_predictions import evaluation_transform, load_checkpoint

    model, ck = load_checkpoint(checkpoint)
    classes = list(ck["class_names"])
    tf = evaluation_transform(ck)
    rows = []
    for folder, truth in FOLDER_TO_CLASS.items():
        files = sorted(p for p in (PBC / folder).glob("*.jpg") if not p.name.startswith("."))
        with torch.no_grad():
            for i in range(0, len(files), 64):
                batch = []
                for p in files[i:i + 64]:
                    with Image.open(p) as im:
                        batch.append(tf(im.convert("RGB")))
                pred = model(torch.stack(batch)).argmax(1).tolist()
                rows += [(truth, classes[k]) for k in pred]

    per_class = {}
    for truth in FOLDER_TO_CLASS.values():
        preds = [p for t, p in rows if t == truth]
        hits = sum(p == truth for p in preds)
        called = sum(p == truth for _, p in rows)
        per_class[truth] = {
            "support": len(preds),
            "recall": round(hits / len(preds), 4) if preds else None,
            "precision": round(hits / called, 4) if called else None,
            "most_confused_with": max(((c, preds.count(c)) for c in set(preds) if c != truth), key=lambda x: x[1], default=None),
        }
    f5 = [r for r in rows if r[0] in FORMULA5]
    five_acc = sum(t == p for t, p in f5) / len(f5)
    f1s = []
    for name in FORMULA5:
        pr, rc = per_class[name]["precision"] or 0.0, per_class[name]["recall"] or 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    result = {
        "label": label, "checkpoint": str(checkpoint), "classes": classes,
        "test_set": "PBC (Acevedo et al. 2020), seven shared classes", "cells": len(rows),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "formula5_accuracy": round(five_acc, 4), "formula5_macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "note": "No patient IDs in PBC; no intervals claimed. Blast and ReactiveLymphocyte are absent from PBC and cannot be tested here.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{label}: five-class accuracy {five_acc:.3f}, macro-F1 {np.mean(f1s):.3f} on {len(f5)} cells")
    for name, row in per_class.items():
        print(f"  {name:20s} recall {row['recall']}  precision {row['precision']}  n={row['support']}  confused with {row['most_confused_with']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
