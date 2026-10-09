"""Train a one-class convolutional autoencoder on BCCD platelet crops.

No normal/aggregate labels exist in BCCD. The network therefore learns to
reconstruct the reference training distribution. High reconstruction error is
an anomaly *candidate*, not a supervised abnormal/aggregate diagnosis.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "platelets_anomaly"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "platelets_nn"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation" / "platelets_nn"
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class PlateletReferenceDataset(Dataset[torch.Tensor]):
    def __init__(self, root: Path, image_size: int, augment: bool) -> None:
        self.paths = sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        operations: list[Any] = [transforms.Resize((image_size, image_size))]
        if augment:
            operations.extend([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()])
        operations.append(transforms.ToTensor())
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                return self.transform(rgb)
        except OSError as error:
            raise RuntimeError(f"Cannot decode prepared platelet crop {path}: {error}") from error


class PlateletAutoencoder(nn.Module):
    """Small 64x64 convolutional autoencoder suitable for a 4 GB GPU."""

    def __init__(self, base_channels: int = 16) -> None:
        super().__init__()
        c = base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c * 4, c * 6, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 6, c * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a one-class platelet autoencoder on cuda:0.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--image-size", type=int, choices=(64,), default=64)
    parser.add_argument("--base-channels", type=int, choices=(8, 16, 24), default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--threshold-percentile", type=float, default=99.0)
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
    if not 50 <= args.threshold_percentile < 100:
        raise SystemExit("--threshold-percentile must be in [50, 100).")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_cuda_zero(requested: str) -> torch.device:
    """cuda:0 by default; --device cpu trains on the processor (small 64 px autoencoder)."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested != "cuda:0":
        raise SystemExit("This training script supports --device cuda:0 or cpu.")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise SystemExit("CUDA cuda:0 is required but not available.")
    return torch.device("cuda:0")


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


def make_datasets(data_root: Path, image_size: int) -> dict[str, PlateletReferenceDataset]:
    datasets_by_split = {
        "train": PlateletReferenceDataset(data_root / "train" / "reference", image_size, augment=True),
        "val": PlateletReferenceDataset(data_root / "val" / "reference", image_size, augment=False),
        "test": PlateletReferenceDataset(data_root / "test" / "reference", image_size, augment=False),
    }
    for split, dataset in datasets_by_split.items():
        if not dataset.paths:
            raise SystemExit(f"Prepared platelet split {split!r} is empty under {data_root}.")
    return datasets_by_split


def make_loaders(
    datasets_by_split: dict[str, PlateletReferenceDataset],
    batch_size: int,
    workers: int,
    pin: bool = True,
) -> dict[str, DataLoader]:
    return {
        "train": DataLoader(datasets_by_split["train"], batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=pin),
        "val": DataLoader(datasets_by_split["val"], batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin),
        "test": DataLoader(datasets_by_split["test"], batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=pin),
    }


def reconstruction_errors(inputs: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
    return torch.mean((outputs - inputs) ** 2, dim=(1, 2, 3))


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_error = 0.0
    sample_count = 0
    for inputs in loader:
        inputs = inputs.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(inputs)
            errors = reconstruction_errors(inputs, outputs)
            loss = errors.mean()
        if training:
            if scaler is None:
                raise RuntimeError("Training requires a GradScaler (disabled on CPU).")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        total_error += float(errors.detach().sum().cpu())
        sample_count += inputs.shape[0]
    return total_error / max(sample_count, 1)


def collect_errors(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    values: list[float] = []
    model.eval()
    with torch.no_grad():
        for inputs in loader:
            inputs = inputs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(inputs)
            values.extend(reconstruction_errors(inputs, outputs).detach().cpu().tolist())
    return np.asarray(values, dtype=np.float64)


def distribution_summary(errors: np.ndarray, threshold: float) -> dict[str, float | int]:
    return {
        "count": int(errors.size),
        "mean": float(np.mean(errors)),
        "std": float(np.std(errors)),
        "min": float(np.min(errors)),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(np.max(errors)),
        "above_threshold_count": int(np.sum(errors > threshold)),
        "above_threshold_fraction": float(np.mean(errors > threshold)),
    }


def write_history(path: Path, history: list[dict[str, float | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def main() -> int:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = require_cuda_zero(args.device)
    data_root = args.data.resolve()
    if not all((data_root / split / "reference").is_dir() for split in SPLITS):
        raise SystemExit(f"Prepared train/val/test/reference folders were not found under {data_root}.")
    checkpoint_dir = prepare_output(
        args.checkpoint_dir, PROJECT_ROOT / "models" / "checkpoints", args.overwrite
    )
    evaluation_dir = prepare_output(
        args.evaluation_dir, PROJECT_ROOT / "reports" / "evaluation", args.overwrite
    )
    datasets_by_split = make_datasets(data_root, args.image_size)
    loaders = make_loaders(datasets_by_split, args.batch_size, args.workers, device.type == "cuda")
    model = PlateletAutoencoder(args.base_channels).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best_path = checkpoint_dir / "best.pt"
    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    no_improvement = 0

    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print(
        "Reference crops: "
        + ", ".join(f"{split}={len(dataset)}" for split, dataset in datasets_by_split.items())
    )
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, loaders["train"], device, optimizer, scaler)
        with torch.no_grad():
            val_loss = run_epoch(model, loaders["val"], device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_reconstruction_mse": train_loss,
            "val_reconstruction_mse": val_loss,
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train MSE {train_loss:.7f} | val MSE {val_loss:.7f}"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement = 0
            torch.save(
                {
                    "architecture": "platelet_conv_autoencoder_v1",
                    "model_state_dict": model.state_dict(),
                    "image_size": args.image_size,
                    "base_channels": args.base_channels,
                    "input_range": [0.0, 1.0],
                    "reconstruction_metric": "per_image_rgb_mean_squared_error",
                    "task": "one_class_platelet_appearance_anomaly_detection",
                    "epoch": epoch,
                    "best_val_reconstruction_mse": best_val_loss,
                    "training_data": str(data_root),
                    "label_limitation": "Reference platelet boxes carry no normal/aggregate labels.",
                },
                best_path,
            )
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}; no validation improvement for {args.patience} epochs.")
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_errors = collect_errors(model, loaders["val"], device)
    threshold = float(np.percentile(val_errors, args.threshold_percentile))
    test_errors = collect_errors(model, loaders["test"], device)
    checkpoint["anomaly_threshold"] = threshold
    checkpoint["threshold_source"] = "reference_validation_reconstruction_error_percentile"
    checkpoint["threshold_percentile"] = args.threshold_percentile
    torch.save(checkpoint, best_path)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "architecture": checkpoint["architecture"],
        "device": str(device),
        "image_size": args.image_size,
        "split_counts": {split: len(dataset) for split, dataset in datasets_by_split.items()},
        "best_epoch": checkpoint["epoch"],
        "best_val_reconstruction_mse": checkpoint["best_val_reconstruction_mse"],
        "anomaly_threshold": threshold,
        "threshold_percentile": args.threshold_percentile,
        "validation_reference_errors": distribution_summary(val_errors, threshold),
        "test_reference_errors": distribution_summary(test_errors, threshold),
        "history": history,
        "interpretation": "Scores above threshold are outliers relative to the reference crops (training_data), not supervised proof of aggregation or disease.",
        "clinical_note": "This model cannot diagnose thrombocytopenia or bleeding risk. It has no abnormal ground-truth labels and requires external annotated validation.",
    }
    metrics_path = evaluation_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_history(evaluation_dir / "history.csv", history)
    (checkpoint_dir / "training_config.json").write_text(
        json.dumps(vars(args), default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best model: {best_path}")
    print(f"Anomaly threshold (validation p{args.threshold_percentile:g}): {threshold:.8f}")
    print(f"Evaluation: {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
