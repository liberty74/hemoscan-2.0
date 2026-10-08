"""How much a camera's frames must be scaled for detector #0 (audit D09).

    python scripts/estimate_frame_scale.py <folder of frames> [--n 50]

Detector #0 learned BCCD, where a red cell is about TARGET_RBC_PX across. On
another lab's frames with smaller cells (Zenodo 15676241: about 32 px) it
finds half of them; at 2x it recovers (mAP50 0.55 -> 0.81,
reports/evaluation_external/detector_zenodo.md). This tool runs the detector
once per frame, takes the median red-cell box and reports the factor that
brings it to TARGET_RBC_PX — the number a camera profile should carry until
the camera is calibrated in micrometres per pixel.

It only measures; the product does not rescale frames on its own (boxes and
image hashes in the Case Bundle refer to the stored frame).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import pipeline_supervisor as ps  # noqa: E402

TARGET_RBC_PX = 64          # red-cell size at which the 2x Zenodo test recovered
MIN_RBC = 5


def rbc_sizes(detector, image, scale: int) -> list[float]:
    """Red-cell box sizes in the frame's own pixels, detector run at 640 * scale."""
    result = detector.predict(source=image, conf=0.25, imgsz=640 * scale, device="cpu", verbose=False)[0]
    if result.boxes is None:
        return []
    return [float(max(b[2] - b[0], b[3] - b[1])) for b, c in zip(result.boxes.xyxy.cpu().numpy(),
                                                                  result.boxes.cls.cpu().numpy().astype(int))
            if result.names[int(c)] == "RBC"]


def median_rbc_px(detector, image) -> float | None:
    """Probe 1x, 2x and 3x; cells too small for the detector at 1x appear at a larger scale.
    The pass that finds the most red cells gives the size."""
    best: list[float] = []
    for scale in (1, 2, 3):
        sizes = rbc_sizes(detector, image, scale)
        if len(sizes) > len(best):
            best = sizes
    return float(np.median(best)) if len(best) >= MIN_RBC else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args(argv)
    from ultralytics import YOLO

    detector = YOLO(str(ps.resolve_checkpoint(None, ps.DETECTOR_CANDIDATES, "detector")))
    files = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    files = random.Random(0).sample(files, min(args.n, len(files)))
    sizes = [s for s in (median_rbc_px(detector, ps.imread_unicode(p)) for p in files) if s]
    if not sizes:
        raise SystemExit("too few red cells found to estimate a scale")
    median = float(np.median(sizes))
    out = {"frames": len(files), "frames_with_enough_rbc": len(sizes), "median_rbc_px": round(median, 1),
           "suggested_scale": round(max(1.0, TARGET_RBC_PX / median), 2), "target_rbc_px": TARGET_RBC_PX}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
