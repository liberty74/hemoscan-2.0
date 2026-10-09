"""Detector #0 for the CyberDeck: ONNX (float32) and int8, with accuracy and speed (plan §3.9).

    PYTHONPATH=.tools/pylib YOLO_AUTOINSTALL=False python scripts/export_detector_onnx.py

Exports the registered detector #0 to ONNX at imgsz 640, quantises its
backbone and neck convolutions to int8 (static, QDQ, calibrated on 100
validation fields of data/processed/detector_mix; the Detect head stays
float32), and measures both against the registered PyTorch weights with
scripts/evaluate_detector.py (BCCD official test, Zenodo held-out fields).

Acceptance, written before the measurement: the int8 model ships only if its
mAP50 differs from the float32 ONNX by at most 0.02 on both tests; the float32
model ships if it differs from PyTorch by at most 0.01. Speed is the median
CPU time of one 640x640 inference over 30 runs, single thread (the Raspberry
Pi 5 class: a laptop core is faster, so the number is a relative one).

Writes models/edge/detector_<version>_{fp32,int8}.onnx, models/edge/manifest.json
and reports/evaluation_detector/detector_onnx.md.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import evaluate_detector as ed  # noqa: E402
from hemoscan.model_registry import sha256_artifact  # noqa: E402

REGISTRY = ROOT / "configs" / "model_registry.json"
OUT = ROOT / "models" / "edge"
VAL = ROOT / "data" / "processed" / "detector_mix" / "images" / "val"
IMGSZ = 640
CALIBRATION_IMAGES = 100


def letterbox(image: np.ndarray) -> np.ndarray:
    """The Ultralytics input: square 640 letterbox, RGB, 0-1, NCHW."""
    h, w = image.shape[:2]
    scale = IMGSZ / max(h, w)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)
    top, left = (IMGSZ - resized.shape[0]) // 2, (IMGSZ - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return (canvas[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


def quantise(fp32: Path, int8: Path) -> None:
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    input_name = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    files = sorted(VAL.glob("*.jpg"))
    step = max(1, len(files) // CALIBRATION_IMAGES)
    chosen = files[::step][:CALIBRATION_IMAGES]

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.items = iter(chosen)

        def get_next(self):
            path = next(self.items, None)
            return None if path is None else {input_name: letterbox(cv2.imread(str(path)))}

    import onnx

    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        quant_pre_process(str(fp32), str(prepared))
        # Only the backbone and neck convolutions go to int8. The Detect head
        # (model.22) concatenates box distances and class scores, and in 8 bits
        # it returned no usable box at all (mAP50 0.000 on both tests).
        head = [n.name for n in onnx.load(str(prepared)).graph.node if "/model.22/" in n.name]
        quantize_static(str(prepared), str(int8), Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        op_types_to_quantize=["Conv"], nodes_to_exclude=head)


def speed(path: Path) -> float:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    x = letterbox(cv2.imread(str(sorted(VAL.glob("*.jpg"))[0])))
    name = session.get_inputs()[0].name
    for _ in range(3):
        session.run(None, {name: x})
    times = []
    for _ in range(30):
        start = time.perf_counter()
        session.run(None, {name: x})
        times.append(time.perf_counter() - start)
    return round(statistics.median(times) * 1000, 1)


def main() -> int:
    from ultralytics import YOLO

    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entry = next(m for m in registry["models"] if m["model_number"] == 0)
    weights = ROOT / entry["checkpoint_path"]
    version = entry["version"]
    OUT.mkdir(parents=True, exist_ok=True)
    fp32 = OUT / f"detector_{version}_fp32.onnx"
    int8 = OUT / f"detector_{version}_int8.onnx"
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "best.pt"
        shutil.copy2(weights, staged)
        exported = Path(YOLO(str(staged)).export(format="onnx", imgsz=IMGSZ, simplify=True, opset=17, dynamic=False))
        shutil.copy2(exported, fp32)
    quantise(fp32, int8)

    results = {
        "pytorch": {t: ed.evaluate(weights, d) for t, d in ed.TESTS.items()},
        "fp32": {t: ed.evaluate(fp32, d) for t, d in ed.TESTS.items()},
        "int8": {t: ed.evaluate(int8, d) for t, d in ed.TESTS.items()},
    }
    ms = {"fp32": speed(fp32), "int8": speed(int8)}
    fp32_ok = all(abs(results["fp32"][t]["map50"] - results["pytorch"][t]["map50"]) <= 0.01 for t in ed.TESTS)
    int8_ok = all(abs(results["int8"][t]["map50"] - results["fp32"][t]["map50"]) <= 0.02 for t in ed.TESTS)
    ships = [p for p, ok in ((fp32, fp32_ok), (int8, int8_ok)) if ok]
    for path, ok in ((fp32, fp32_ok), (int8, int8_ok)):
        if not ok:
            path.unlink()
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"model_number": 0, "version": version, "checkpoint_path": entry["checkpoint_path"],
                   "sha256": entry["checkpoint_sha256"]},
        "imgsz": IMGSZ, "input": "float32 RGB 0-1, NCHW, square 640 letterbox (pad 114)",
        "output": "raw YOLOv8 head; decode and NMS as Ultralytics does",
        "acceptance": {"fp32_vs_pytorch_map50": 0.01, "int8_vs_fp32_map50": 0.02},
        "files": {p.name: {"sha256": sha256_artifact(p), "bytes": p.stat().st_size} for p in ships},
        "map50": {k: {t: v[t]["map50"] for t in v} for k, v in results.items()},
        "cpu_ms_single_thread_median": ms,
        "shipped": {"fp32": fp32_ok, "int8": int8_ok},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    lines = ["# Детектор для кибердека: ONNX и int8", "",
             f"Источник: детектор №0 версии {version} из реестра. Квадратный letterbox 640.", "",
             "| | PyTorch | ONNX float32 | ONNX int8 |", "|---|---|---|---|"]
    for t in ed.TESTS:
        lines.append(f"| mAP50, {ed.NAMES_RU[t]} | " + " | ".join(f"{results[k][t]['map50']:.3f}" for k in ("pytorch", "fp32", "int8")) + " |")
    lines.append(f"| Время кадра, 1 поток CPU, мс | — | {ms['fp32']} | {ms['int8']} |")
    lines.append(f"| Размер, МБ | {weights.stat().st_size / 2**20:.1f} | "
                 f"{fp32.stat().st_size / 2**20 if fp32.exists() else float('nan'):.1f} | "
                 f"{int8.stat().st_size / 2**20 if int8.exists() else float('nan'):.1f} |")
    lines += ["", f"Принято в комплект: float32 — {'да' if fp32_ok else 'нет'}, int8 — {'да' if int8_ok else 'нет'} "
              "(условие записано до замера: float32 не дальше 0,01 от PyTorch, int8 не дальше 0,02 от float32)."]
    report = ROOT / "reports" / "evaluation_detector" / "detector_onnx.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
