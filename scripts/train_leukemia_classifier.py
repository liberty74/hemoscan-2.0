"""Train a GPU MobileNetV3 Small classifier for C-NMC ALL versus HEM cells."""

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
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "leukemia_classification"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "leukemia_mobilenetv3"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation" / "leukemia_mobilenetv3"
EXPECTED_CLASSES = ["all", "hem"]
SPLITS = ("train", "val", "test")
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV3 Small on cleaned C-NMC ALL/HEM cells.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--image-size", type=int, choices=(128, 224), default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32, help="Safe default for a 4 GB GTX 1650.")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda:0", help="cuda:0 (default) or cpu.")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default).")
    parser.add_argument(
        "--augment", choices=("standard", "strong"), default="standard",
        help="strong: wider colour/stain jitter and mild blur — patients differ mostly in staining.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_cuda_zero(requested_device: str) -> torch.device:
    if requested_device == "cpu":
        return torch.device("cpu")
    if requested_device != "cuda:0":
        raise SystemExit("Use --device cuda:0 or --device cpu.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this run but is not available.")
    if torch.cuda.device_count() < 1:
        raise SystemExit("cuda:0 was requested but no CUDA device is visible.")
    return torch.device("cuda:0")


def make_datasets(data_root: Path, image_size: int, augment: str = "standard") -> dict[str, datasets.ImageFolder]:
    colour = (
        [transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.06),
         transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.25)]
        if augment == "strong"
        else [transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)]
    )
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.90, 1.10)),
            *colour,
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
                f"Unexpected classes in {split}: {dataset.classes}; expected {EXPECTED_CLASSES}."
            )
    return datasets_by_split


def make_loaders(
    datasets_by_split: dict[str, datasets.ImageFolder], batch_size: int, workers: int, device: torch.device
) -> dict[str, DataLoader]:
    train_dataset = datasets_by_split["train"]
    class_counts = Counter(train_dataset.targets)
    weights = [1.0 / class_counts[target] for target in train_dataset.targets]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return {
        "train": DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=device.type == "cuda"),
        "val": DataLoader(datasets_by_split["val"], batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"),
        "test": DataLoader(datasets_by_split["test"], batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda"),
    }


def build_model(class_count: int) -> nn.Module:
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, class_count)
    return model


def classification_metrics(targets: list[int], predictions: list[int], class_names: list[str]) -> dict[str, Any]:
    class_count = len(class_names)
    matrix = np.zeros((class_count, class_count), dtype=int)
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
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int(matrix[index, :].sum())}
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
    losses: list[float] = []
    targets: list[int] = []
    predictions: list[int] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)
        if training:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:  # CPU: full precision, no scaler
                loss.backward()
                optimizer.step()
        losses.append(float(loss.detach().cpu()))
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
    metrics = classification_metrics(targets, predictions, class_names)
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def prepare_output_directory(path: Path, parent: Path, overwrite: bool) -> Path:
    path = path.resolve()
    parent = parent.resolve()
    if not path.is_relative_to(parent):
        raise SystemExit(f"Output must be inside {parent}: {path}")
    if path.exists():
        if not overwrite:
            raise SystemExit(f"Output exists: {path}\nUse --overwrite to replace this training run.")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def write_confusion_csv(matrix: list[list[int]], classes: list[str], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\predicted", *classes])
        for class_name, row in zip(classes, matrix, strict=True):
            writer.writerow([class_name, *row])


def main() -> int:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1 or args.workers < 0:
        raise SystemExit("epochs, batch-size and patience must be positive; workers must be non-negative.")
    set_seed(args.seed)
    device = require_cuda_zero(args.device)
    if device.type == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    data_root = args.data.resolve()
    if not all((data_root / split).is_dir() for split in SPLITS):
        raise SystemExit(f"Prepared train/val/test directories were not found under {data_root}.")
    checkpoint_dir = prepare_output_directory(
        args.checkpoint_dir, PROJECT_ROOT / "models" / "checkpoints", args.overwrite
    )
    evaluation_dir = prepare_output_directory(
        args.evaluation_dir, PROJECT_ROOT / "reports" / "evaluation", args.overwrite
    )
    datasets_by_split = make_datasets(data_root, args.image_size, args.augment)
    loaders = make_loaders(datasets_by_split, args.batch_size, args.workers, device)
    class_names = datasets_by_split["train"].classes
    train_class_counts = Counter(datasets_by_split["train"].targets)
    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if device.type == "cuda" else None
    best_path = checkpoint_dir / "best.pt"
    history: list[dict[str, Any]] = []
    best_f1 = -1.0
    no_improvement = 0

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else f", {torch.get_num_threads()} threads"))
    print(f"Classes: {class_names}")
    print(f"Train class counts: {[train_class_counts[index] for index in range(len(class_names))]}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, class_names, optimizer, scaler)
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
            f"val F1 {row['val_macro_f1']:.4f} | val acc {row['val_accuracy']:.4f}"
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
                    "task": "c_nmc_all_vs_hem_cell_classification",
                    "best_val_macro_f1": best_f1,
                    "epoch": epoch,
                    "training_data": str(data_root),
                },
                best_path,
            )
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}; no validation macro-F1 improvement for {args.patience} epochs.")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        test_metrics = run_epoch(model, loaders["test"], criterion, device, class_names)
    metrics_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": "mobilenet_v3_small",
        "device": str(device),
        "classes": class_names,
        "train_class_counts": {name: train_class_counts[index] for index, name in enumerate(class_names)},
        "best_val_macro_f1": best_f1,
        "test": test_metrics,
        "history": history,
        "clinical_note": "Research model only. This classifies C-NMC single-cell images and is not clinically validated to diagnose acute leukemia from a patient smear.",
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
