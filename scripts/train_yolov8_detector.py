"""Launch a reproducible baseline YOLOv8 training run for BCCD detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "processed" / "bccd_yolo" / "data.yaml"
DEFAULT_PROJECT = PROJECT_ROOT / "models" / "checkpoints"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a baseline YOLOv8 detector on the prepared BCCD dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Pretrained Ultralytics model or local .pt checkpoint (default: yolov8n.pt).",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size; lower it if the GPU runs out of memory.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, 0, or a comma-separated GPU list such as 0,1.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Data-loader workers. 0 is the most reliable baseline on Windows.",
    )
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="bccd_yolov8n_baseline")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    return parser.parse_args()


def choose_device(requested: str, torch_module: object) -> int | str | list[int]:
    if requested.lower() == "auto":
        return 0 if torch_module.cuda.is_available() else "cpu"
    if "," in requested:
        try:
            return [int(device.strip()) for device in requested.split(",")]
        except ValueError as error:
            raise SystemExit("--device must be auto, cpu, a GPU number, or e.g. 0,1.") from error
    if requested.isdigit():
        return int(requested)
    return requested


def main() -> int:
    args = parse_args()
    data_path = args.data.resolve()
    if not data_path.is_file():
        raise SystemExit(
            f"Dataset descriptor is missing: {data_path}\n"
            "Run 'python scripts\\prepare_bccd_yolo.py' first."
        )
    if args.epochs < 1 or args.imgsz < 32 or args.batch == 0 or args.workers < 0:
        raise SystemExit("Use epochs >= 1, imgsz >= 32, non-zero batch, and workers >= 0.")

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit(
            "Ultralytics is not installed. Activate .venv and run:\n"
            "  python -m pip install -r requirements.txt"
        ) from error

    device = choose_device(args.device, torch)
    project_dir = args.project.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Data: {data_path}")
    print(f"Outputs: {project_dir / args.name}")

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        pretrained=True,
        optimizer="auto",
        amp=True,
        save=True,
        save_period=-1,
        plots=True,
        project=str(project_dir),
        name=args.name,
        exist_ok=False,
    )
    print("Training completed. Best weights are in the run's weights/best.pt file.")
    return 0


if __name__ == "__main__":
    # Required on Windows when the training framework creates worker processes.
    sys.exit(main())
