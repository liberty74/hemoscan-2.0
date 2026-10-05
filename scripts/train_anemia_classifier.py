"""Train MobileNetV3 Small on group-disjoint AneRBC-II RGB field patches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "anemia_classification"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "anemia_mobilenetv3"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation" / "anemia_mobilenetv3"
EXPECTED_CLASSES = ["Anemic", "Healthy"]
SPLITS = ("train", "val", "test")
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV3 Small for AneRBC-II Anemic versus Healthy patch classification."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--image-size", type=int, choices=(128,), default=128)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.workers < 0:
        raise SystemExit("epochs, batch-size and patience must be positive; workers must be non-negative.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_cuda_zero(requested: str) -> torch.device:
    if requested != "cuda:0":
        raise SystemExit("This training run requires --device cuda:0.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise SystemExit("CUDA cuda:0 is required but not available.")
    return torch.device("cuda:0")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_datasets(data_root: Path, image_size: int) -> dict[str, datasets.ImageFolder]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10, fill=(255, 255, 255)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )
    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )
    datasets_by_split = {
        "train": datasets.ImageFolder(data_root / "train", transform=train_transform),
        "val": datasets.ImageFolder(data_root / "val", transform=evaluation_transform),
        "test": datasets.ImageFolder(data_root / "test", transform=evaluation_transform),
    }
    for split, dataset in datasets_by_split.items():
        if not dataset.samples:
            raise SystemExit(f"Split {split!r} is empty.")
        if dataset.classes != EXPECTED_CLASSES:
            raise SystemExit(
                f"Unexpected class folders in {split}: {dataset.classes}; expected {EXPECTED_CLASSES}."
            )
        counts = Counter(dataset.targets)
        if counts[0] != counts[1]:
            raise SystemExit(f"Prepared split {split!r} is not class-balanced: {counts}")
    return datasets_by_split


def make_loaders(
    datasets_by_split: dict[str, datasets.ImageFolder], batch_size: int, workers: int
) -> dict[str, DataLoader]:
    return {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
        ),
        "val": DataLoader(
            datasets_by_split["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        ),
        "test": DataLoader(
            datasets_by_split["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        ),
    }


def build_model(class_count: int) -> nn.Module:
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, class_count)
    return model


def classification_metrics(
    targets: list[int], predictions: list[int], class_names: list[str]
) -> dict[str, Any]:
    matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[target, prediction] += 1
    per_class: dict[str, dict[str, float | int]] = {}
    for index, name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        false_positive = int(matrix[:, index].sum() - true_positive)
        false_negative = int(matrix[index, :].sum() - true_positive)
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(matrix[index, :].sum()),
        }
    return {
        "accuracy": float(np.trace(matrix) / max(matrix.sum(), 1)),
        "macro_f1": float(np.mean([metrics["f1"] for metrics in per_class.values()])),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    sample_count = 0
    targets: list[int] = []
    predictions: list[int] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=True):
            logits = model(images)
            loss = criterion(logits, labels)
        if training:
            if scaler is None:
                raise RuntimeError("CUDA training requires an AMP GradScaler.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        batch_size = labels.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        sample_count += batch_size
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
    metrics = classification_metrics(targets, predictions, class_names)
    metrics["loss"] = total_loss / max(sample_count, 1)
    return metrics


def prepare_output(path: Path, parent: Path, overwrite: bool) -> Path:
    path = path.resolve()
    parent = parent.resolve()
    if not path.is_relative_to(parent):
        raise SystemExit(f"Output must be inside {parent}: {path}")
    if path.exists():
        if not overwrite:
            raise SystemExit(f"Output exists: {path}\nUse --overwrite to replace this run.")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def write_confusion_csv(matrix: list[list[int]], classes: list[str], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *classes])
        for class_name, row in zip(classes, matrix, strict=True):
            writer.writerow([class_name, *row])


def main() -> int:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = require_cuda_zero(args.device)
    data_root = args.data.resolve()
    if not all((data_root / split).is_dir() for split in SPLITS):
        raise SystemExit(f"Prepared train/val/test folders were not found under {data_root}.")
    manifest_path = data_root / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Prepared dataset manifest was not found: {manifest_path}")
    checkpoint_dir = prepare_output(
        args.checkpoint_dir, PROJECT_ROOT / "models" / "checkpoints", args.overwrite
    )
    evaluation_dir = prepare_output(
        args.evaluation_dir, PROJECT_ROOT / "reports" / "evaluation", args.overwrite
    )
    datasets_by_split = make_datasets(data_root, args.image_size)
    loaders = make_loaders(datasets_by_split, args.batch_size, args.workers)
    class_names = datasets_by_split["train"].classes
    train_counts = Counter(datasets_by_split["train"].targets)
    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    best_path = checkpoint_dir / "best.pt"
    best_f1 = -1.0
    no_improvement = 0
    history: list[dict[str, float | int]] = []

    print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)
    print(f"Classes: {class_names}", flush=True)
    print(
        "Split sizes: "
        + ", ".join(f"{split}={len(dataset)}" for split, dataset in datasets_by_split.items()),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, loaders["train"], criterion, device, class_names, optimizer, scaler
        )
        with torch.no_grad():
            val_metrics = run_epoch(model, loaders["val"], criterion, device, class_names)
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train F1 {row['train_macro_f1']:.4f} | "
            f"val F1 {row['val_macro_f1']:.4f} | val acc {row['val_accuracy']:.4f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            no_improvement = 0
            torch.save(
                {
                    "architecture": "mobilenet_v3_small",
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": datasets_by_split["train"].class_to_idx,
                    "class_names": class_names,
                    "image_size": args.image_size,
                    "normalization": {"mean": IMAGE_MEAN, "std": IMAGE_STD},
                    "task": "anerbc_ii_anemic_vs_healthy_rgb_patch_classification",
                    "sample_unit": "multi_cell_rgb_segmented_field_patch",
                    "epoch": epoch,
                    "best_val_macro_f1": best_f1,
                    "training_data": str(data_root),
                    "dataset_manifest_sha256": sha256_file(manifest_path),
                },
                best_path,
            )
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print(
                    f"Early stopping at epoch {epoch}; no validation macro-F1 improvement for {args.patience} epochs.",
                    flush=True,
                )
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        test_metrics = run_epoch(model, loaders["test"], criterion, device, class_names)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": checkpoint["architecture"],
        "device": str(device),
        "classes": class_names,
        "class_to_idx": datasets_by_split["train"].class_to_idx,
        "split_sizes": {split: len(dataset) for split, dataset in datasets_by_split.items()},
        "train_class_counts": {
            name: train_counts[index] for index, name in enumerate(class_names)
        },
        "best_epoch": checkpoint["epoch"],
        "best_val_macro_f1": checkpoint["best_val_macro_f1"],
        "test": test_metrics,
        "history": history,
        "sample_unit": checkpoint["sample_unit"],
        "clinical_note": "Research model for AneRBC-II multi-cell RGB patches. It is not validated for individual YOLO RBC crops or autonomous anaemia diagnosis.",
    }
    metrics_path = evaluation_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_confusion_csv(
        test_metrics["confusion_matrix"], class_names, evaluation_dir / "test_confusion_matrix.csv"
    )
    with (evaluation_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (checkpoint_dir / "training_config.json").write_text(
        json.dumps(vars(args), default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best model: {best_path}", flush=True)
    print(
        f"Test macro F1: {test_metrics['macro_f1']:.4f}; accuracy: {test_metrics['accuracy']:.4f}",
        flush=True,
    )
    print(f"Evaluation: {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
