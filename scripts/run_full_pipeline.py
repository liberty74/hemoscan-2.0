"""Run the complete HemoScan AI research pipeline on one BCCD test image.

By default the image is selected reproducibly from the converted BCCD YOLO
test split.  Use ``--image`` to exercise the same integration path on a
specific full-smear frame.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from pipeline_supervisor import DEFAULT_OUTPUT_ROOT, PipelineConfig, run_pipeline
from hemoscan.inference_contracts import (
    analysis_fingerprint,
    validate_pytorch_brain_report,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BCCD_TEST_DIR = (
    PROJECT_ROOT / "data" / "processed" / "bccd_yolo" / "images" / "test"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Integration test: choose one BCCD-test image and run YOLO plus "
            "all six expert checkpoints (seven PyTorch models including YOLO)."
        )
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Optional full-smear image. Default: random image from BCCD-test.",
    )
    parser.add_argument(
        "--bccd-test-dir",
        type=Path,
        default=DEFAULT_BCCD_TEST_DIR,
        help="Directory used for random test-image selection.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for reproducible random image selection (default: 42).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda:0", "cpu"),
        default="cuda:0",
        help="Inference device; cuda:0 is the integration-test default.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--detector-confidence", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--leukemia-all-threshold",
        type=float,
        default=0.50,
        help="P(ALL) threshold used for both Red alarm and formula exclusion.",
    )
    parser.add_argument(
        "--wbc-formula-confidence",
        type=float,
        default=0.50,
        help="Minimum top-class probability accepted into the WBC formula.",
    )
    parser.add_argument("--min-formula-wbc", type=int, default=5)
    return parser


def choose_test_image(test_dir: Path, seed: int) -> tuple[Path, int]:
    test_dir = test_dir.expanduser().resolve()
    if not test_dir.is_dir():
        raise SystemExit(
            f"BCCD test directory does not exist: {test_dir}\n"
            "Run scripts/prepare_bccd_yolo.py or pass --bccd-test-dir/--image."
        )
    images = sorted(
        path
        for path in test_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"No supported images found in BCCD test directory: {test_dir}")
    return random.Random(seed).choice(images), len(images)


def make_run_name(image_path: Path, seed: int) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"integration_{image_path.stem}_seed{seed}_{timestamp}"


def validate_integration_report(report: dict, requested_device: str) -> None:
    contract_errors = validate_pytorch_brain_report(report)
    if contract_errors:
        raise RuntimeError(
            "PyTorch brain report contract failed:\n- "
            + "\n- ".join(contract_errors)
        )
    expected_fingerprint = analysis_fingerprint(report)
    if report.get("analysis_fingerprint_sha256") != expected_fingerprint:
        raise RuntimeError("Primary report analysis fingerprint is inconsistent.")
    expected_models = {
        "detector",
        "sickle",
        "oval",
        "anemia",
        "leukemia",
        "wbc_formula",
        "platelets",
    }
    model_names = set(report.get("models", {}))
    if model_names != expected_models:
        raise RuntimeError(
            f"Integration model inventory mismatch: {sorted(model_names)}"
        )
    if report.get("runtime", {}).get("device") != requested_device:
        raise RuntimeError(
            f"Requested {requested_device}, report used {report.get('runtime', {}).get('device')}"
        )
    formula = report.get("modules", {}).get("wbc_formula", {})
    expected_classes = {
        "Basophil",
        "Eosinophil",
        "Lymphocyte",
        "Monocyte",
        "Neutrophil",
    }
    counts = formula.get("class_counts", {})
    percentages = formula.get("class_percentages", {})
    if set(counts) != expected_classes or set(percentages) != expected_classes:
        raise RuntimeError("WBC formula is missing one or more required classes.")
    classified_count = int(formula.get("classified_count", -1))
    if sum(int(value) for value in counts.values()) != classified_count:
        raise RuntimeError("WBC formula class counts do not match its denominator.")
    if classified_count:
        if any(value is None for value in percentages.values()) or not math.isclose(
            sum(float(value) for value in percentages.values()),
            100.0,
            abs_tol=1e-6,
        ):
            raise RuntimeError("Non-empty WBC formula percentages do not sum to 100%.")
    elif any(value is not None for value in percentages.values()):
        raise RuntimeError("Empty WBC formula must expose null percentages, not zeroes.")
    gate = float(formula["leukemia_gate_probability_threshold"])
    for cell in formula.get("cells", []):
        all_probability = float(cell["all_probability"])
        status = str(cell["formula_status"])
        if all_probability >= gate and status != "excluded_all_like":
            raise RuntimeError("ALL-like WBC incorrectly entered the formula path.")
        if status == "excluded_all_like" and cell.get("accepted_class") is not None:
            raise RuntimeError("ALL-like WBC has an accepted normal formula class.")
        if status in {"classified", "unclassified_low_confidence"}:
            probabilities = cell.get("probabilities") or {}
            if set(probabilities) != expected_classes or not math.isclose(
                sum(float(value) for value in probabilities.values()),
                1.0,
                abs_tol=1e-5,
            ):
                raise RuntimeError("WBC formula softmax probabilities are invalid.")
            top_class = max(probabilities, key=probabilities.get)
            if top_class != cell.get("predicted_class"):
                raise RuntimeError("WBC formula top class is inconsistent with probabilities.")


def main() -> int:
    args = build_argument_parser().parse_args()
    if args.image is None:
        image_path, candidate_count = choose_test_image(args.bccd_test_dir, args.seed)
        selection = (
            f"Случайный BCCD-test кадр (seed={args.seed}, "
            f"кандидатов={candidate_count})"
        )
    else:
        image_path = args.image.expanduser().resolve()
        if not image_path.is_file():
            raise SystemExit(f"Input image does not exist: {image_path}")
        selection = "Кадр задан через --image"

    print("=" * 76)
    print("HemoScan AI — полный интеграционный тест (research use only)")
    print("=" * 76)
    print(f"Выбор:  {selection}")
    print(f"Снимок: {image_path}")
    print(f"Device:  {args.device}")
    print("Загрузка семи моделей: YOLO и шести экспертных чекпоинтов...")

    config = PipelineConfig(
        image_path=image_path,
        output_root=args.output_root,
        run_name=make_run_name(image_path, args.seed),
        device=args.device,
        detector_confidence=args.detector_confidence,
        batch_size=args.batch_size,
        leukemia_review_probability=args.leukemia_all_threshold,
        leukemia_red_probability=args.leukemia_all_threshold,
        leukemia_formula_gate_probability=args.leukemia_all_threshold,
        wbc_formula_min_confidence=args.wbc_formula_confidence,
        min_wbc_formula_cells=args.min_formula_wbc,
    )
    report, artifacts = run_pipeline(config)
    validate_integration_report(report, args.device)

    print()
    print(artifacts["summary_txt"].read_text(encoding="utf-8"), end="")
    print("Артефакты:")
    print(f"  JSON:       {artifacts['report_json']}")
    print(f"  Сводка:     {artifacts['summary_txt']}")
    print(f"  Аннотация:  {artifacts['annotated_image']}")
    print(
        "  Инварианты:  OK — registry identity, 7 production-моделей, "
        "ALL-gate, формула и fingerprint проверены"
    )
    print(f"  Final code: {report['verdict']['status']['code']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
