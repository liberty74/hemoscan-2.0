"""Train MobileNetV3 Small for a five-class WBC differential.

The prepared dataset preserves the official KU-Optofil patient-level split.
Severe class imbalance is handled only in the training loss; validation and
test cells are never under-sampled.  The best checkpoint is selected by
validation macro-F1 and the test split is evaluated once afterwards.
"""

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
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "wbc_formula"
DEFAULT_CHECKPOINT_DIR = (
    PROJECT_ROOT / "models" / "checkpoints" / "5 wbc_formula_mobilenetv3"
)
DEFAULT_EVALUATION_DIR = (
    PROJECT_ROOT / "reports" / "evaluation" / "5 wbc_formula_mobilenetv3"
)
EXPECTED_CLASSES = [
    "Basophil",
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
]
SPLITS = ("train", "val", "test")
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train five-class MobileNetV3 Small WBC formula model on cuda:0."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--image-size", type=int, choices=(128,), default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, choices=(0,), default=0)
    parser.add_argument("--device", choices=("cuda:0",), default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")
    if args.patience < 1:
        raise SystemExit("--patience must be positive.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise SystemExit("Learning rate must be positive and weight decay non-negative.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_cuda_zero() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise SystemExit("CUDA cuda:0 is required but not available.")
    return torch.device("cuda:0")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(data_root: Path) -> tuple[Path, dict[str, Any]]:
    path = data_root / "dataset_manifest.json"
    if not path.is_file():
        raise SystemExit(f"Prepared dataset manifest was not found: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read dataset manifest {path}: {error}") from error
    if manifest.get("class_names") != EXPECTED_CLASSES:
        raise SystemExit(
            f"Manifest classes {manifest.get('class_names')} do not match {EXPECTED_CLASSES}."
        )
    leakage = manifest.get("leakage_audit", {})
    if any(int(value) != 0 for value in leakage.values()):
        raise SystemExit(f"Prepared dataset manifest reports leakage: {leakage}")
    return path, manifest


def make_datasets(data_root: Path, image_size: int) -> dict[str, datasets.ImageFolder]:
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(12, fill=(255, 255, 255)),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.04, 0.04),
                scale=(0.95, 1.05),
                fill=(255, 255, 255),
            ),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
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
    expected_mapping = {name: index for index, name in enumerate(EXPECTED_CLASSES)}
    for split, dataset in datasets_by_split.items():
        if not dataset.samples:
            raise SystemExit(f"Split {split!r} is empty.")
        if dataset.classes != EXPECTED_CLASSES or dataset.class_to_idx != expected_mapping:
            raise SystemExit(
                f"Unexpected class mapping in {split}: {dataset.class_to_idx}; "
                f"expected {expected_mapping}."
            )
        counts = Counter(dataset.targets)
        missing = [name for index, name in enumerate(EXPECTED_CLASSES) if counts[index] < 1]
        if missing:
            raise SystemExit(f"Split {split!r} has empty classes: {missing}")
    return datasets_by_split


def make_loaders(
    datasets_by_split: dict[str, datasets.ImageFolder],
    batch_size: int,
    workers: int,
    seed: int,
) -> dict[str, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return {
        "train": DataLoader(
            datasets_by_split["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
            generator=generator,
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


def training_class_weights(
    dataset: datasets.ImageFolder, manifest: dict[str, Any]
) -> tuple[torch.Tensor, dict[str, float], dict[str, int]]:
    counts_by_index = Counter(dataset.targets)
    counts = {
        name: int(counts_by_index[index]) for index, name in enumerate(EXPECTED_CLASSES)
    }
    total = sum(counts.values())
    calculated = {
        name: total / (len(EXPECTED_CLASSES) * count) for name, count in counts.items()
    }
    manifest_weights = manifest.get("train_class_weights", {})
    if set(manifest_weights) != set(EXPECTED_CLASSES):
        raise SystemExit("Manifest does not contain all five training class weights.")
    for name in EXPECTED_CLASSES:
        if not np.isclose(float(manifest_weights[name]), calculated[name], rtol=1e-8):
            raise SystemExit(
                f"Train files no longer match manifest class weight for {name}: "
                f"manifest={manifest_weights[name]}, calculated={calculated[name]}"
            )
    tensor = torch.tensor(
        [calculated[name] for name in EXPECTED_CLASSES], dtype=torch.float32
    )
    return tensor, calculated, counts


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
    macro_precision = float(np.mean([row["precision"] for row in per_class.values()]))
    macro_recall = float(np.mean([row["recall"] for row in per_class.values()]))
    macro_f1 = float(np.mean([row["f1"] for row in per_class.values()]))
    return {
        "accuracy": float(np.trace(matrix) / max(matrix.sum(), 1)),
        "balanced_accuracy": macro_recall,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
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
        current_batch = labels.shape[0]
        total_loss += float(loss.detach().cpu()) * current_batch
        sample_count += current_batch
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
    device = require_cuda_zero()
    data_root = args.data.expanduser().resolve()
    if not all((data_root / split).is_dir() for split in SPLITS):
        raise SystemExit(
            f"Prepared train/val/test folders were not found under {data_root}.\n"
            "Run scripts/prepare_wbc_formula_dataset.py first."
        )
    manifest_path, manifest = load_manifest(data_root)
    checkpoint_dir = prepare_output(
        args.checkpoint_dir, PROJECT_ROOT / "models" / "checkpoints", args.overwrite
    )
    evaluation_dir = prepare_output(
        args.evaluation_dir, PROJECT_ROOT / "reports" / "evaluation", args.overwrite
    )
    datasets_by_split = make_datasets(data_root, args.image_size)
    loaders = make_loaders(
        datasets_by_split, args.batch_size, args.workers, args.seed
    )
    class_names = datasets_by_split["train"].classes
    class_weight_tensor, class_weights, train_counts = training_class_weights(
        datasets_by_split["train"], manifest
    )
    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor.to(device))
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    best_path = checkpoint_dir / "best.pt"
    best_f1 = -1.0
    no_improvement = 0
    history: list[dict[str, float | int]] = []

    print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)
    print(f"Classes: {class_names}", flush=True)
    print(f"Train counts: {train_counts}", flush=True)
    print(f"Weighted-CE class weights: {class_weights}", flush=True)
    print(
        "Split sizes: "
        + ", ".join(
            f"{split}={len(dataset)}" for split, dataset in datasets_by_split.items()
        ),
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            class_names,
            optimizer,
            scaler,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model, loaders["val"], criterion, device, class_names
            )
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train F1 {row['train_macro_f1']:.4f} | "
            f"val F1 {row['val_macro_f1']:.4f} | "
            f"val balanced acc {row['val_balanced_accuracy']:.4f}",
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
                    "task": "five_class_wbc_differential_classification",
                    "sample_unit": "expert_annotated_isolated_wbc_crop",
                    "source_dataset": manifest.get("source_dataset"),
                    "source_class_mapping": manifest.get("selected_source_class_mapping"),
                    "split_policy": manifest.get("split_policy"),
                    "class_weights": class_weights,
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
                    f"Early stopping at epoch {epoch}; validation macro-F1 "
                    f"did not improve for {args.patience} epochs.",
                    flush=True,
                )
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    with torch.no_grad():
        test_metrics = run_epoch(
            model, loaders["test"], criterion, device, class_names
        )
    split_class_counts = {
        split: {
            name: int(Counter(dataset.targets)[index])
            for index, name in enumerate(class_names)
        }
        for split, dataset in datasets_by_split.items()
    }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": checkpoint["architecture"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0),
        "classes": class_names,
        "class_to_idx": datasets_by_split["train"].class_to_idx,
        "split_sizes": {
            split: len(dataset) for split, dataset in datasets_by_split.items()
        },
        "split_class_counts": split_class_counts,
        "training_class_weights": class_weights,
        "best_epoch": checkpoint["epoch"],
        "best_val_macro_f1": checkpoint["best_val_macro_f1"],
        "test": test_metrics,
        "history": history,
        "sample_unit": checkpoint["sample_unit"],
        "clinical_note": (
            "Research-only closed-set classifier of five WBC differential types. "
            "Patient-level internal test metrics do not validate deployment on "
            "BCCD YOLO crops, absolute counts, or clinical differential percentages."
        ),
    }
    metrics_path = evaluation_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_confusion_csv(
        test_metrics["confusion_matrix"],
        class_names,
        evaluation_dir / "test_confusion_matrix.csv",
    )
    with (evaluation_dir / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (checkpoint_dir / "training_config.json").write_text(
        json.dumps(vars(args), default=str, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Best model: {best_path}", flush=True)
    print(
        f"Test macro F1: {test_metrics['macro_f1']:.4f}; "
        f"balanced accuracy: {test_metrics['balanced_accuracy']:.4f}; "
        f"accuracy: {test_metrics['accuracy']:.4f}",
        flush=True,
    )
    print(f"Evaluation: {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
