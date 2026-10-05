"""Count YOLO platelet detections and score their one-class visual anomalies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from prepare_platelets_dataset import square_resize
from train_platelets_nn import PlateletAutoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DETECTOR = (
    PROJECT_ROOT / "models" / "checkpoints" / "bccd_yolov8n_baseline" / "weights" / "best.pt"
)
DEFAULT_ANOMALY_MODEL = PROJECT_ROOT / "models" / "checkpoints" / "platelets_nn" / "best.pt"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports" / "platelets_analysis"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Count and anomaly-score platelets on a full smear image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--detector", type=Path, default=DEFAULT_DETECTOR)
    parser.add_argument("--anomaly-model", type=Path, default=DEFAULT_ANOMALY_MODEL)
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--padding-fraction", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--microns-per-pixel",
        type=float,
        help="Optional microscope scale used only to report detections per mm^2.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.detector_confidence < 1:
        raise SystemExit("--detector-confidence must be between 0 and 1.")
    if not 0 <= args.padding_fraction <= 1:
        raise SystemExit("--padding-fraction must be between 0 and 1.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")
    if args.microns_per_pixel is not None and args.microns_per_pixel <= 0:
        raise SystemExit("--microns-per-pixel must be positive.")


def select_device(requested: str) -> torch.device:
    if requested == "cuda:0":
        if not torch.cuda.is_available():
            raise SystemExit("cuda:0 was requested but CUDA is unavailable.")
        return torch.device("cuda:0")
    if requested == "cpu":
        return torch.device("cpu")
    raise SystemExit("--device must be cuda:0 or cpu.")


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def imwrite_jpeg(path: Path, image: np.ndarray) -> bool:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        return False
    try:
        encoded.tofile(str(path))
    except OSError:
        return False
    return True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def class_mapping(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(index): str(name) for index, name in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(name) for index, name in enumerate(names)}
    raise SystemExit(f"Unsupported YOLO class metadata: {names!r}")


def crop_detection(
    image: np.ndarray,
    xyxy: tuple[int, int, int, int],
    image_size: int,
    padding_fraction: float,
) -> np.ndarray | None:
    left, top, right, bottom = xyxy
    padding = max(2, round(max(right - left, bottom - top) * padding_fraction))
    crop = image[
        max(0, top - padding) : min(image.shape[0], bottom + padding),
        max(0, left - padding) : min(image.shape[1], right + padding),
    ]
    return square_resize(crop, image_size)


def load_anomaly_model(path: Path, device: torch.device) -> tuple[PlateletAutoencoder, dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"Platelet anomaly checkpoint was not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("architecture") != "platelet_conv_autoencoder_v1":
        raise SystemExit(f"Unexpected platelet model architecture: {checkpoint.get('architecture')!r}")
    if "anomaly_threshold" not in checkpoint:
        raise SystemExit("Checkpoint has no anomaly_threshold; finish train_platelets_nn.py first.")
    model = PlateletAutoencoder(int(checkpoint.get("base_channels", 16))).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


def score_crops(
    model: PlateletAutoencoder,
    crops: list[np.ndarray],
    batch_size: int,
    device: torch.device,
) -> list[float]:
    if not crops:
        return []
    tensors = [
        torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).copy())
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        for crop in crops
    ]
    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(tensors), batch_size):
            inputs = torch.stack(tensors[start : start + batch_size]).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                outputs = model(inputs)
                errors = torch.mean((outputs - inputs) ** 2, dim=(1, 2, 3))
            scores.extend(errors.detach().cpu().tolist())
    return scores


def safe_run_name(image: Path, requested: str | None) -> str:
    if requested:
        candidate = requested
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = f"{image.stem}_{timestamp}"
    candidate = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._")
    if not candidate:
        raise SystemExit("Run name becomes empty after filename sanitization.")
    return candidate


def prepare_output(output_root: Path, run_name: str, overwrite: bool) -> Path:
    output_root = output_root.resolve()
    reports_root = (PROJECT_ROOT / "reports").resolve()
    if not output_root.is_relative_to(reports_root):
        raise SystemExit(f"--output-root must be inside {reports_root}: {output_root}")
    run_dir = output_root / run_name
    if run_dir.exists():
        if not overwrite:
            raise SystemExit(f"Output run exists: {run_dir}\nUse --overwrite to replace it.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    return run_dir


def build_summary(report: dict[str, Any]) -> str:
    density = report["density"]
    lines = [
        "HemoScan AI — исследовательский анализ тромбоцитов",
        f"Статус: {report['status']['code']} — {report['status']['text_ru']}",
        f"YOLO-детекций Platelets: {report['platelets']['count']}",
        f"Плотность: {density['platelets_per_megapixel']:.3f} детекций/Мпикс",
        f"Кандидатов визуальной аномалии: {report['platelets']['anomaly_candidate_count']}",
        f"Порог reconstruction MSE: {report['platelets']['anomaly_threshold']:.8f}",
    ]
    if density["platelets_per_mm2"] is not None:
        lines.append(f"Плотность при заданном масштабе: {density['platelets_per_mm2']:.3f} детекций/мм²")
    lines.extend(
        [
            "",
            "Важно: это количество объектов на изображении, а не лабораторный PLT/мкл.",
            "Модель не имеет размеченного класса агрегатов; anomaly score означает только отличие от BCCD-reference.",
            "Результат не предназначен для автономной диагностики тромбоцитопении или риска кровотечения.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    validate_args(args)
    image_path = args.image.resolve()
    detector_path = args.detector.resolve()
    anomaly_path = args.anomaly_model.resolve()
    if not image_path.is_file():
        raise SystemExit(f"Input image was not found: {image_path}")
    if not detector_path.is_file():
        raise SystemExit(f"YOLO checkpoint was not found: {detector_path}")
    image = imread_unicode(image_path)
    if image is None:
        raise SystemExit(f"OpenCV could not decode input image: {image_path}")
    device = select_device(args.device)
    anomaly_model, anomaly_checkpoint = load_anomaly_model(anomaly_path, device)
    detector = YOLO(str(detector_path))
    result = detector.predict(
        source=image,
        conf=args.detector_confidence,
        device=0 if device.type == "cuda" else "cpu",
        verbose=False,
    )[0]
    names = class_mapping(result.names)
    platelet_class_ids = [index for index, name in names.items() if name.casefold() == "platelets"]
    if len(platelet_class_ids) != 1:
        raise SystemExit(f"Expected exactly one YOLO class named Platelets; found {names}")
    platelet_class_id = platelet_class_ids[0]
    detections: list[dict[str, Any]] = []
    crops: list[np.ndarray] = []
    image_height, image_width = image.shape[:2]
    if result.boxes is not None:
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        confidences = result.boxes.conf.detach().cpu().numpy()
        for box, class_id, confidence in zip(boxes, classes, confidences, strict=True):
            if class_id != platelet_class_id:
                continue
            left = max(0, int(math.floor(box[0])))
            top = max(0, int(math.floor(box[1])))
            right = min(image_width, int(math.ceil(box[2])))
            bottom = min(image_height, int(math.ceil(box[3])))
            if right <= left or bottom <= top:
                continue
            crop = crop_detection(
                image,
                (left, top, right, bottom),
                int(anomaly_checkpoint["image_size"]),
                args.padding_fraction,
            )
            if crop is None:
                continue
            detections.append(
                {
                    "id": f"platelet_{len(detections) + 1:04d}",
                    "bbox_xyxy": [left, top, right, bottom],
                    "detector_confidence": float(confidence),
                }
            )
            crops.append(crop)
    scores = score_crops(anomaly_model, crops, args.batch_size, device)
    threshold = float(anomaly_checkpoint["anomaly_threshold"])
    for detection, score in zip(detections, scores, strict=True):
        detection["reconstruction_mse"] = score
        detection["anomaly_candidate"] = bool(score > threshold)
    count = len(detections)
    anomaly_count = sum(bool(item["anomaly_candidate"]) for item in detections)
    pixel_area = image_width * image_height
    density_per_megapixel = count / (pixel_area / 1_000_000)
    area_mm2: float | None = None
    density_per_mm2: float | None = None
    if args.microns_per_pixel is not None:
        area_mm2 = pixel_area * (args.microns_per_pixel**2) / 1_000_000
        density_per_mm2 = count / area_mm2
    if count == 0:
        status = {"code": "INDETERMINATE", "text_ru": "тромбоциты не обнаружены; требуется проверка качества снимка"}
    elif anomaly_count > 0:
        status = {"code": "REVIEW", "text_ru": "есть визуально нетипичные кандидаты для ручной проверки"}
    else:
        status = {"code": "REFERENCE_LIKE", "text_ru": "детекции похожи на BCCD-reference; клиническая норма не подтверждена"}
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "input": {
            "path": str(image_path),
            "sha256": sha256_file(image_path),
            "width_px": image_width,
            "height_px": image_height,
        },
        "models": {
            "detector": str(detector_path),
            "detector_classes": names,
            "platelet_anomaly_model": str(anomaly_path),
            "anomaly_architecture": anomaly_checkpoint["architecture"],
        },
        "platelets": {
            "count": count,
            "anomaly_candidate_count": anomaly_count,
            "anomaly_candidate_percent": (100.0 * anomaly_count / count) if count else None,
            "anomaly_threshold": threshold,
            "detections": detections,
        },
        "density": {
            "image_area_px2": pixel_area,
            "platelets_per_megapixel": density_per_megapixel,
            "microns_per_pixel": args.microns_per_pixel,
            "image_area_mm2": area_mm2,
            "platelets_per_mm2": density_per_mm2,
        },
        "limitations": [
            "BCCD has no normal-versus-aggregate platelet labels; anomaly candidates are reconstruction outliers only.",
            "Image-space detection density is not interchangeable with a laboratory platelet count per microlitre.",
            "No thrombocytopenia, thrombosis, or bleeding-risk diagnosis is produced.",
        ],
    }
    run_dir = prepare_output(args.output_root, safe_run_name(image_path, args.run_name), args.overwrite)
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path = run_dir / "summary.txt"
    summary_path.write_text(build_summary(report), encoding="utf-8")
    annotated = image.copy()
    for item in detections:
        left, top, right, bottom = item["bbox_xyxy"]
        color = (0, 0, 255) if item["anomaly_candidate"] else (0, 180, 0)
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
        cv2.putText(
            annotated,
            f"PLT {item['reconstruction_mse']:.4f}",
            (left, max(12, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    annotated_path = run_dir / "annotated.jpg"
    if not imwrite_jpeg(annotated_path, annotated):
        raise SystemExit(f"Could not write annotated image: {annotated_path}")
    print(f"Platelets detected: {count}")
    print(f"Anomaly candidates: {anomaly_count}")
    print(f"Density: {density_per_megapixel:.3f} detections/megapixel")
    print(f"Report: {report_path}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
