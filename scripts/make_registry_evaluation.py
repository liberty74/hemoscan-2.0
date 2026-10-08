"""Test metrics of a candidate in the format the model registry reads.

    python scripts/make_registry_evaluation.py --kind pt \
        --checkpoint models/checkpoints/candidates/2_oval_elsafty/best.pt \
        --test data/processed/rbc_elsafty/test \
        --group normal=rounded,teardrop,fragmented,burr,angled,two_overlapping,three_overlapping --group oval=ovalocyte \
        --external reports/evaluation_rbc/rbc_shapes.json \
        --out reports/registry_evaluations/pt_2_oval.json

PyTorch slots read test.{accuracy, macro_f1, confusion_matrix, per_class};
Keras slots read test.classification.{...} (scripts/build_model_registry.py).
--rename FROM=TO maps the candidate's class names onto the slot contract
(blast=all, other=hem). The external report the release decision used is
referenced with its SHA-256, so the registry entry points at the evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_wbc_crops import predict  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kind", choices=("pt", "keras"), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True, help="folder of <class folder>/*.jpg")
    ap.add_argument("--classes")
    ap.add_argument("--group", action="append", default=[])
    ap.add_argument("--rest")
    ap.add_argument("--rename", action="append", default=[], metavar="FROM=TO")
    ap.add_argument("--external", type=Path, action="append", default=[])
    ap.add_argument("--note", default="Patient- or slide-held-out test, product-path crops. Research model.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    folders = sorted(p.name for p in args.test.iterdir() if p.is_dir())
    if args.classes:
        folders = args.classes.split(",")
    layout: dict[str, list[str]] = {}
    for spec in args.group:
        name, members = spec.split("=", 1)
        layout[name] = members.split(",")
    if args.rest:
        named = {c for m in layout.values() for c in m}
        layout[args.rest] = [c for c in folders if c not in named]
    layout = layout or {c: [c] for c in folders}

    paths, y = [], []
    for index, members in enumerate(layout.values()):
        for folder in members:
            files = sorted((args.test / folder).glob("*.jpg"))
            paths += files
            y += [index] * len(files)
    names, probs = predict(args.kind, args.checkpoint.resolve(), paths)
    model_order = [names.index(c) for c in layout]          # model output index for each layout class
    pred = probs[:, model_order].argmax(1)
    y = np.array(y)
    k = len(layout)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    per_class, recalls, f1s = [], [], []
    for i in range(k):
        tp, support = cm[i, i], cm[i].sum()
        precision = tp / max(cm[:, i].sum(), 1)
        recall = tp / max(support, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class.append({"precision": round(float(precision), 4), "recall": round(float(recall), 4),
                          "f1": round(float(f1), 4), "support": int(support)})
        recalls.append(recall)
        f1s.append(f1)
    rename = dict(r.split("=", 1) for r in args.rename)
    classes = [rename.get(c, c) for c in layout]
    test = {"accuracy": round(float(np.trace(cm) / cm.sum()), 4), "balanced_accuracy": round(float(np.mean(recalls)), 4),
            "macro_f1": round(float(np.mean(f1s)), 4), "confusion_matrix": cm.tolist(), "per_class": per_class}
    external = [{"path": p.resolve().relative_to(ROOT).as_posix(),
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in args.external]
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": args.checkpoint.resolve().relative_to(ROOT).as_posix(),
        "classes": classes, "class_folders": {rename.get(c, c): v for c, v in layout.items()},
        "test_folder": args.test.resolve().relative_to(ROOT).as_posix(),
        "test": {"classification": test} if args.kind == "keras" else test,
        "external_evaluations": external,
        "clinical_note": args.note,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(test))
    return 0


if __name__ == "__main__":
    sys.exit(main())
