"""Save per-image test probabilities of the PyTorch classifiers (#1-#5).

The Trust Layer is calibrated from held-out probabilities, and until now only
the Keras evaluations had saved them. This script re-runs each registered
PyTorch checkpoint on its held-out split and writes, per model,

    reports/evaluation_pytorch/<n>_<task>_mobilenetv3_small/test_predictions.csv
    reports/evaluation_pytorch/<n>_<task>_mobilenetv3_small/evaluation.json

in the same format the Keras evaluations use, so
``python scripts/build_trust_calibration.py --stack pytorch`` can calibrate
the PyTorch brain too.

Checkpoints describe themselves (architecture, class names, image size,
normalization, the processed dataset they were trained on); the SHA-256 of
each checkpoint is checked against configs/model_registry.json. Datasets are
looked up as ``<data-root>/<dataset-name>/<split>/<class>/*``.

    python scripts/export_pytorch_test_predictions.py
    python scripts/export_pytorch_test_predictions.py --only 4 --data-root D:/hemoscan_data/processed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT_ROOT / "configs" / "model_registry.json"
OUT_ROOT = PROJECT_ROOT / "reports" / "evaluation_pytorch"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

# model_number -> role used by the Trust Layer
ROLES = {1: "sickle", 2: "oval", 3: "anemia", 4: "leukemia", 5: "wbc_formula"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model(architecture: str, class_count: int) -> nn.Module:
    if architecture != "mobilenet_v3_small":
        raise ValueError(f"unsupported architecture {architecture!r}")
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, class_count)
    return model


def load_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["architecture"], len(ck["class_names"]))
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model, ck


def dataset_name(ck: dict) -> str:
    return str(ck.get("training_data", "")).replace("\\", "/").rstrip("/").split("/")[-1]


def list_images(split_dir: Path, class_names: list[str]) -> list[tuple[Path, int]]:
    items = []
    for index, name in enumerate(class_names):
        folder = split_dir / name
        if not folder.is_dir():
            raise FileNotFoundError(f"class folder missing: {folder}")
        items += [(p, index) for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not items:
        raise FileNotFoundError(f"no images under {split_dir}")
    return items


def evaluation_transform(ck: dict) -> transforms.Compose:
    """Exactly the evaluation transform of the training scripts."""

    size = int(ck.get("image_size", 128))
    norm = ck.get("normalization") or {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(norm["mean"], norm["std"]),
    ])


def predict(model: nn.Module, ck: dict, items: list[tuple[Path, int]], batch: int = 64) -> np.ndarray:
    tf = evaluation_transform(ck)
    out = []
    with torch.no_grad():
        for i in range(0, len(items), batch):
            imgs = []
            for p, _ in items[i:i + batch]:
                with Image.open(p) as im:
                    imgs.append(tf(im.convert("RGB")))
            out.append(torch.softmax(model(torch.stack(imgs)), dim=1).numpy())
    return np.concatenate(out, axis=0)


def macro_f1(cm: np.ndarray) -> float:
    f1 = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp, fn = cm[:, k].sum() - tp, cm[k, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1))


def export_one(checkpoint: Path, split_dir: Path, out_dir: Path, model_number: int, split: str = "test") -> dict:
    model, ck = load_checkpoint(checkpoint)
    classes = list(ck["class_names"])
    items = list_images(split_dir, classes)
    probs = predict(model, ck, items)
    labels = np.array([y for _, y in items])
    pred = probs.argmax(1)
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "true_index", "true_class", "predicted_index", "predicted_class", "confidence",
                    *[f"p_{c}" for c in classes]])
        for (path, y), row, k in zip(items, probs, pred):
            w.writerow([path.as_posix(), y, classes[y], int(k), classes[int(k)], float(row[k]), *map(float, row)])
    evaluation = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stack": "pytorch",
        "model_number": model_number,
        "architecture": ck["architecture"],
        "class_names": classes,
        "split": split,
        "n": int(labels.size),
        "accuracy": round(float((pred == labels).mean()), 6),
        "macro_f1": round(macro_f1(cm), 6),
        "confusion_matrix": cm.tolist(),
        "checkpoint": {"path": checkpoint.as_posix(), "sha256": sha256_file(checkpoint)},
        "data": split_dir.as_posix(),
    }
    (out_dir / "evaluation.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evaluation


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "processed")
    ap.add_argument("--split", default="test")
    ap.add_argument("--only", type=int, nargs="*", help="model numbers, e.g. 4 5")
    args = ap.parse_args(argv)

    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = {m["model_number"]: m for m in registry["models"] if m.get("stack") == "pytorch"}
    done, missing = 0, []
    for number, role in ROLES.items():
        if args.only and number not in args.only:
            continue
        entry = entries[number]
        checkpoint = PROJECT_ROOT / entry["checkpoint_path"]
        if sha256_file(checkpoint) != entry["checkpoint_sha256"]:
            print(f"#{number}: checkpoint differs from the registry, skipped")
            continue
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        split_dir = args.data_root / dataset_name(ck) / args.split
        if not split_dir.is_dir():
            missing.append(f"#{number} {role}: {split_dir}")
            continue
        out_dir = OUT_ROOT / f"{number}_{role}_mobilenetv3_small"
        ev = export_one(checkpoint, split_dir, out_dir, number, args.split)
        print(f"#{number} {role}: n={ev['n']}, accuracy {ev['accuracy']:.4f}, macro-F1 {ev['macro_f1']:.4f} -> {out_dir}")
        done += 1
    if missing:
        print("Нет данных для:", *missing, sep="\n  ")
    return 0 if done else 2


if __name__ == "__main__":
    sys.exit(main())
