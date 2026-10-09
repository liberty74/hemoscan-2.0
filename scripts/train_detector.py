"""Fine-tune detector #0 on BCCD + Zenodo with a wide scale range (audit D09).

    python scripts/train_detector.py [--epochs 30] [--resume]
    python scripts/train_detector.py --data data/processed/detector_sickle/data.yaml         --start models/checkpoints/bccd_yolov8n_baseline/weights/best.pt --name 0_detector_sickle --epochs 15

Starts from the registered #0 weights. Data: data/processed/detector_mix
(scripts/prepare_detector_data.py). The registered #0 learned BCCD with
scale gain 0.5-1.5 and still lost half the cells on Zenodo's ~32 px red
cells; here the gain is 0.1-1.9 and Zenodo fields are in the training set,
so the detector sees cells across that size range.
Output: models/checkpoints/candidates/0_detector_multiscale/weights/{best,last}.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "detector_mix" / "data.yaml"
START = ROOT / "models" / "checkpoints" / "bccd_yolov8n_baseline" / "weights" / "best.pt"
PROJECT = ROOT / "models" / "checkpoints" / "candidates"
NAME = "0_detector_multiscale"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--start", type=Path, default=START, help="weights to start from")
    ap.add_argument("--name", default=NAME)
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    last = PROJECT / args.name / "weights" / "last.pt"
    if args.resume and last.exists():
        YOLO(str(last)).train(resume=True)
        return 0
    YOLO(str(args.start.resolve())).train(
        data=str(args.data.resolve()), epochs=args.epochs, imgsz=640, batch=8, device="cpu", workers=4,
        scale=0.9, mosaic=1.0, close_mosaic=5, fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.1,
        patience=10, seed=42, deterministic=True, plots=False,
        project=str(PROJECT), name=args.name, exist_ok=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
