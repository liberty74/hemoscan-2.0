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
    ap.add_argument("--trust-run", type=Path,
                    help="also write <dir>/evaluation.json and test_predictions.csv for scripts/build_trust_calibration.py")
    ap.add_argument("--model-number", type=int, help="registry slot, needed with --trust-run")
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
            files = sorted(p for p in (args.test / folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            paths += files
            y += [index] * len(files)
    names, probs = predict(args.kind, args.checkpoint.resolve(), paths)
    rename = dict(r.split("=", 1) for r in args.rename)
    # model output index for each layout class (a released model already carries the renamed classes)
    model_order = [names.index(c) if c in names else names.index(rename[c]) for c in layout]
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
    if args.trust_run:
        write_trust_run(args.trust_run, args.model_number, args.checkpoint.resolve(), classes, paths, y,
                        probs[:, model_order])
    print(json.dumps(test))
    return 0


def write_trust_run(run: Path, number: int | None, checkpoint: Path, classes: list[str], paths: list[Path],
                    y: np.ndarray, probs: np.ndarray) -> None:
    """The per-picture test probabilities the Trust Layer calibrates on, tied to the checkpoint by SHA-256."""
    import csv

    if number is None:
        raise SystemExit("--trust-run needs --model-number")
    run.mkdir(parents=True, exist_ok=True)
    (run / "evaluation.json").write_text(json.dumps({
        "model_number": number, "class_names": classes,
        "checkpoint": {"path": checkpoint.relative_to(ROOT).as_posix(),
                       "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_pictures": len(paths), "note": "product-path crops; written by scripts/make_registry_evaluation.py",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    with (run / "test_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "true_index", "true_class", "predicted_index", "predicted_class", "confidence",
                         *[f"p_{c}" for c in classes]])
        for path, t, row in zip(paths, y, probs):
            k = int(row.argmax())
            writer.writerow([path.resolve().relative_to(ROOT).as_posix(), int(t), classes[int(t)], k, classes[k],
                             float(row[k]), *[float(v) for v in row]])


if __name__ == "__main__":
    sys.exit(main())
