"""Train a single-cell classifier on CPU or GPU (MobileNetV3-small).

    python scripts/train_cell_classifier.py --data data/processed/wbc_formula_v2 \
        --out models/checkpoints/candidates/5_wbc_formula_v2 --epochs 12 --device cpu

<data>/{train,val,test}/<Class>/*.jpg. A class may be missing from val or
test (rare classes in a patient-level split); the class list comes from
train. Selection: --select last (default) trains a fixed cosine schedule and
keeps the final weights, so no split is used to choose the epoch; --select
val picks the best validation macro-F1 when validation covers every class.

Folders can be regrouped without copying files:
  --classes Basophil,Eosinophil,Lymphocyte,Monocyte,Neutrophil   only these folders
  --group blast=Blast --rest other                                blast against everything else
--augment strong adds blur, scale and stronger stain jitter, for cells from
other microscopes and stains; --augment shape does the same without
stretching either axis (red-cell shapes).

The checkpoint describes itself (architecture, class names, image size,
normalisation, data folder) exactly like the registered ones, so
scripts/export_pytorch_test_predictions.py and the evaluators can load it.
Writes <out>/best.pt, <out>/metrics.json (test per class, confusion).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class Cells(Dataset):
    def __init__(self, root: Path, layout: dict[str, list[str]], transform) -> None:
        self.items = [(p, i) for i, folders in enumerate(layout.values()) for c in folders if (root / c).is_dir()
                      for p in sorted((root / c).iterdir()) if p.suffix.lower() in EXTS]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, k):
        path, label = self.items[k]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


def metrics(targets: list[int], preds: list[int], classes: list[str]) -> dict:
    k = len(classes)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1
    per, f1s = {}, []
    for i, name in enumerate(classes):
        support = int(cm[i].sum())
        tp = cm[i, i]
        precision = tp / max(cm[:, i].sum(), 1)
        recall = tp / max(support, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per[name] = {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
                     "f1": round(float(f1), 4), "support": support}
        if support:
            f1s.append(f1)
    return {"accuracy": float(np.trace(cm) / max(cm.sum(), 1)), "macro_f1_present_classes": float(np.mean(f1s)),
            "per_class": per, "confusion": cm.tolist()}


def run(model, loader, device, optimizer=None, criterion=None):
    model.train(optimizer is not None)
    targets, preds, losses = [], [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            if optimizer is not None:
                loss = criterion(logits, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
            targets += y.tolist()
            preds += logits.argmax(1).tolist()
    return targets, preds, (float(np.mean(losses)) if losses else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--select", choices=("last", "val"), default="last")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", type=Path, help="start from this checkpoint (same architecture and classes) instead of ImageNet")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run in --out (state.pt, or the weights in best.pt)")
    ap.add_argument("--classes", help="comma-separated folders to use (default: every train folder)")
    ap.add_argument("--group", action="append", default=[], metavar="NAME=FOLDER[,FOLDER]",
                    help="one class made of these folders; repeatable")
    ap.add_argument("--rest", metavar="NAME", help="one class made of every folder not named in --group")
    ap.add_argument("--augment", choices=("standard", "strong", "shape"), default="standard")
    ap.add_argument("--workers", type=int, default=0, help="data-loading processes (decoding and augmentation)")
    ap.add_argument("--epoch-samples", type=int, default=0,
                    help="class-balanced draws per epoch (default: the training-set size); for a rare class "
                         "in a large set, a smaller epoch repeats the rare class less per pass")
    ap.add_argument("--extra-train", type=Path, action="append", default=[],
                    help="another folder of <class folder>/*.jpg added to the training split only")
    args = ap.parse_args(argv)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    folders = sorted(p.name for p in (args.data / "train").iterdir() if p.is_dir())
    if args.classes:
        folders = [c for c in args.classes.split(",") if c]
    layout: dict[str, list[str]] = {}
    for spec in args.group:
        name, members = spec.split("=", 1)
        layout[name] = members.split(",")
    if args.rest:
        named = {c for members in layout.values() for c in members}
        layout[args.rest] = [c for c in folders if c not in named]
    if not layout:
        layout = {c: [c] for c in folders}
    classes = list(layout)
    size = args.image_size
    strong = args.augment in ("strong", "shape")
    # "shape": stain and blur as strong, but never stretch one axis — for red-cell
    # shapes the aspect ratio is the answer (oval against round).
    if args.augment == "shape":
        scale, ratio = (0.85, 1.0), (1.0, 1.0)
    elif strong:
        scale, ratio = (0.7, 1.0), (0.9, 1.1)
    else:
        scale, ratio = (0.85, 1.0), (0.95, 1.05)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=scale, ratio=ratio),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomApply([transforms.RandomRotation(90)], p=0.5),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05) if strong
        else transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.02),
        *([transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3)] if strong else []),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train = Cells(args.data / "train", layout, train_tf)
    for extra in args.extra_train:
        train.items += Cells(extra, layout, train_tf).items
    val = Cells(args.data / "val", layout, eval_tf)
    test = Cells(args.data / "test", layout, eval_tf)
    counts = Counter(label for _, label in train.items)
    weights = [1.0 / counts[label] for _, label in train.items]
    extra = {"num_workers": args.workers, "persistent_workers": args.workers > 0}
    loaders = {
        "train": DataLoader(train, batch_size=args.batch_size,
                            sampler=WeightedRandomSampler(weights, args.epoch_samples or len(weights), replacement=True),
                            **extra),
        "val": DataLoader(val, batch_size=64, **extra),
        "test": DataLoader(test, batch_size=64, **extra),
    }
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    if args.init:
        start = torch.load(args.init, map_location="cpu", weights_only=False)
        if list(start["class_names"]) != classes:
            raise SystemExit(f"--init classes {start['class_names']} differ from {classes}")
        model.load_state_dict(start["model_state_dict"])
        print(f"initialised from {args.init}", flush=True)
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    first_epoch = 1
    if args.resume and (args.out / "state.pt").exists():
        state = torch.load(args.out / "state.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, first_epoch = state["history"], state["best"], state["epoch"] + 1
        print(f"resumed from state.pt after epoch {state['epoch']}", flush=True)
    elif args.resume and (args.out / "best.pt").exists():
        # A run from before state.pt existed: weights and epoch only; the
        # optimizer restarts and the cosine schedule is fast-forwarded.
        old = torch.load(args.out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(old["model_state_dict"])
        for _ in range(int(old["epoch"])):
            scheduler.step()
        first_epoch = int(old["epoch"]) + 1
        print(f"resumed from best.pt weights after epoch {old['epoch']} (optimizer restarted)", flush=True)

    def save(epoch: int, val_f1: float | None):
        torch.save({
            "architecture": "mobilenet_v3_small", "model_state_dict": model.state_dict(),
            "class_names": classes, "class_to_idx": {c: i for i, c in enumerate(classes)},
            "image_size": size, "normalization": {"mean": MEAN, "std": STD},
            "training_data": str(args.data.resolve()), "epoch": epoch, "selection": args.select,
            "val_macro_f1_present_classes": val_f1,
            "initialised_from": str(args.init) if args.init else "imagenet",
            "class_folders": layout, "augment": args.augment, "epochs": args.epochs,
            "extra_training_data": [str(p) for p in args.extra_train],
        }, args.out / "best.pt")

    print(f"classes {classes}\ntrain counts {dict(sorted((classes[k], v) for k, v in counts.items()))}", flush=True)
    for epoch in range(first_epoch, args.epochs + 1):
        _, _, loss = run(model, loaders["train"], device, optimizer, criterion)
        scheduler.step()
        t, p, _ = run(model, loaders["val"], device)
        val_f1 = metrics(t, p, classes)["macro_f1_present_classes"]
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1_present_classes": val_f1})
        print(f"epoch {epoch:02d}/{args.epochs} loss {loss:.4f} val macro-F1 {val_f1:.4f}", flush=True)
        if args.select == "last" or val_f1 > best:
            best = val_f1
            save(epoch, val_f1)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "history": history, "best": best},
                   args.out / "state.pt")

    ck = torch.load(args.out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    t, p, _ = run(model, loaders["test"], device)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": str(args.data), "classes": classes, "class_folders": layout, "augment": args.augment,
        "train_counts": {classes[k]: v for k, v in counts.items()},
        "selection": args.select, "epoch_kept": ck["epoch"], "history": history,
        "test": metrics(t, p, classes),
        "note": "Research model. Patient-level split; test patients never seen in training.",
    }
    (args.out / "metrics.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    m = report["test"]
    print(f"test accuracy {m['accuracy']:.4f}, macro-F1 (present classes) {m['macro_f1_present_classes']:.4f}")
    for name, row in m["per_class"].items():
        print(f"  {name:20s} recall {row['recall']:.3f} precision {row['precision']:.3f} n={row['support']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
