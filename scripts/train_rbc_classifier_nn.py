"""Train a MobileNetV3-small RBC image classifier on prepared cell crops."""

from __future__ import annotations

import argparse
import csv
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
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "rbc_normal_oval_classification"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "rbc_shape_mobilenetv3_small"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation" / "rbc_normal_oval_mobilenetv3_small"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a MobileNetV3 RBC classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--architecture", choices=("mobilenet_v3_small",), default="mobilenet_v3_small")
    parser.add_argument("--image-size", type=int, choices=(64, 128), default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument(
        "--expected-classes",
        nargs="+",
        default=["normal", "oval"],
        help="Safety check for class folders (default: normal oval).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested.isdigit():
        return torch.device(f"cuda:{requested}")
    return torch.device(requested)


def make_datasets(data_root: Path, image_size: int) -> dict[str, datasets.ImageFolder]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.90, 1.10)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )
    datasets_by_split = {
        "train": datasets.ImageFolder(data_root / "train", transform=train_transform),
        "val": datasets.ImageFolder(data_root / "val", transform=eval_transform),
        "test": datasets.ImageFolder(data_root / "test", transform=eval_transform),
    }
    class_to_idx = datasets_by_split["train"].class_to_idx
    if len(class_to_idx) < 2:
        raise SystemExit("At least two non-empty labelled classes are required for training.")
    for split, dataset in datasets_by_split.items():
        if not dataset.samples:
            raise SystemExit(f"Split '{split}' contains no images.")
        if dataset.class_to_idx != class_to_idx:
            raise SystemExit(f"Class folders differ in {split}; all splits must have identical non-empty classes.")

    return datasets_by_split


def make_loaders(
    datasets_by_split: dict[str, datasets.ImageFolder], batch_size: int, workers: int
) -> dict[str, DataLoader]:
    class_counts = Counter(datasets_by_split["train"].targets)
    sample_weights = [1.0 / class_counts[target] for target in datasets_by_split["train"].targets]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    return {
        "train": DataLoader(datasets_by_split["train"], batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=True),
        "val": DataLoader(datasets_by_split["val"], batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True),
        "test": DataLoader(datasets_by_split["test"], batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True),
    }


def build_model(class_count: int) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, class_count)
    return model


def classification_metrics(targets: list[int], predictions: list[int], class_count: int) -> dict[str, Any]:
    matrix = np.zeros((class_count, class_count), dtype=int)
    for target, prediction in zip(targets, predictions, strict=True):
        matrix[target, prediction] += 1
    per_class = []
    for class_index in range(class_count):
        true_positive = int(matrix[class_index, class_index])
        false_positive = int(matrix[:, class_index].sum() - true_positive)
        false_negative = int(matrix[class_index, :].sum() - true_positive)
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class.append({"precision": precision, "recall": recall, "f1": f1, "support": int(matrix[class_index, :].sum())})
    return {
        "accuracy": float(np.trace(matrix) / max(matrix.sum(), 1)),
        "macro_f1": float(np.mean([item["f1"] for item in per_class])),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    targets: list[int] = []
    predictions: list[int] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
    metrics = classification_metrics(targets, predictions, model.classifier[3].out_features)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def write_confusion_csv(matrix: list[list[int]], class_names: list[str], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *class_names])
        for name, row in zip(class_names, matrix, strict=True):
            writer.writerow([name, *row])


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise SystemExit("epochs and batch-size must be positive; workers must be non-negative.")
    set_seed(args.seed)
    data_root = args.data.resolve()
    if not all((data_root / split).is_dir() for split in ("train", "val", "test")):
        raise SystemExit(f"Prepared train/val/test folders were not found under {data_root}.")
    checkpoint_dir = args.checkpoint_dir.resolve()
    evaluation_dir = args.evaluation_dir.resolve()
    if checkpoint_dir.exists() and not args.overwrite:
        raise SystemExit(f"Checkpoint directory exists: {checkpoint_dir}\nUse --overwrite to replace this run.")
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    datasets_by_split = make_datasets(data_root, args.image_size)
    loaders = make_loaders(datasets_by_split, args.batch_size, args.workers)
    class_names = datasets_by_split["train"].classes
    if class_names != args.expected_classes:
        raise SystemExit(
            f"Unexpected class mapping {class_names}; expected {args.expected_classes}. "
            "Do not train a normal/oval model on a different prepared dataset."
        )
    class_counts = Counter(datasets_by_split["train"].targets)
    device = select_device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA device was requested but is not available.")
    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    print(f"Device: {device}")
    print(f"Classes: {class_names}")
    print(f"Train class counts: {[class_counts[index] for index in range(len(class_names))]}")
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    no_improvement = 0
    best_path = checkpoint_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        with torch.no_grad():
            val_metrics = run_epoch(model, loaders["val"], criterion, device)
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
            f"val F1 {row['val_macro_f1']:.4f} | val acc {row['val_accuracy']:.4f}"
        )
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            no_improvement = 0
            torch.save(
                {
                    "architecture": args.architecture,
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": datasets_by_split["train"].class_to_idx,
                    "class_names": class_names,
                    "image_size": args.image_size,
                    "normalization": {"mean": IMAGE_MEAN, "std": IMAGE_STD},
                    "best_val_macro_f1": best_f1,
                    "epoch": epoch,
                    "training_data": str(data_root),
                    "task": "normal_vs_ovalocyte_rbc_shape_classification",
                },
                best_path,
            )
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}; no macro-F1 improvement for {args.patience} epochs.")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        test_metrics = run_epoch(model, loaders["test"], criterion, device)
    metrics_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": args.architecture,
        "classes": class_names,
        "train_class_counts": {name: class_counts[index] for index, name in enumerate(class_names)},
        "best_val_macro_f1": best_f1,
        "test": test_metrics,
        "history": history,
        "clinical_note": "Research model only. No clinical diagnostic use without independent validation.",
    }
    metrics_path = evaluation_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_confusion_csv(test_metrics["confusion_matrix"], class_names, evaluation_dir / "test_confusion_matrix.csv")
    (checkpoint_dir / "training_config.json").write_text(
        json.dumps(vars(args), default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best model: {best_path}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}; accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Evaluation: {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
