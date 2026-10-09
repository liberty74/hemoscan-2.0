"""Build and verify the HemoScan AI model registry.

The generated registry is deterministic for a fixed set of artifacts.  It
loads neither PyTorch nor TensorFlow, so it is safe to run in CI before GPU
inference starts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.model_registry import (  # noqa: E402
    ModelRegistryError,
    artifact_size_bytes,
    load_json,
    registry_sha256,
    require_valid_registry,
    sha256_artifact,
    sha256_file,
    validate_deployment_policy,
)


DEFAULT_SOURCES = PROJECT_ROOT / "configs" / "model_registry_sources.json"
DEFAULT_POLICY = PROJECT_ROOT / "configs" / "ml_deployment_policy.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "configs" / "model_registry.json"


def project_path(raw_path: str) -> Path:
    """Resolve a registry source path without allowing project-root escape."""

    root = PROJECT_ROOT.resolve()
    candidate = (root / raw_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ModelRegistryError(
            f"Path escapes the project root: {raw_path}"
        ) from error
    return candidate


def require_path(raw_path: str, *, kind: str = "file") -> Path:
    path = project_path(raw_path)
    exists = path.is_dir() if kind == "directory" else path.is_file()
    if not exists:
        raise ModelRegistryError(f"Required {kind} does not exist: {raw_path}")
    return path


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def artifact_mtime_utc(path: Path) -> str:
    if path.is_file():
        timestamp = path.stat().st_mtime
    else:
        files = [item for item in path.rglob("*") if item.is_file()]
        if not files:
            raise ModelRegistryError(f"Artifact directory is empty: {path}")
        timestamp = max(item.stat().st_mtime for item in files)
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def read_json_mapping(path: Path) -> dict[str, Any]:
    return load_json(path)


def _finite_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return value


def _selected_fields(
    source: Mapping[str, Any], names: Sequence[str]
) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    for name in names:
        value = source.get(name)
        if _finite_number(value) is not None or isinstance(value, (dict, list, str)):
            selected[name] = value
    return selected


def _binary_metrics(
    confusion_matrix: Any,
    *,
    classes: Sequence[str],
    positive_class: str | None,
) -> dict[str, Any]:
    if positive_class is None or positive_class not in classes or len(classes) != 2:
        return {}
    if (
        not isinstance(confusion_matrix, list)
        or len(confusion_matrix) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in confusion_matrix)
    ):
        return {}
    try:
        matrix = [[int(value) for value in row] for row in confusion_matrix]
    except (TypeError, ValueError):
        return {}
    positive_index = list(classes).index(positive_class)
    negative_index = 1 - positive_index
    true_positive = matrix[positive_index][positive_index]
    false_negative = matrix[positive_index][negative_index]
    false_positive = matrix[negative_index][positive_index]
    true_negative = matrix[negative_index][negative_index]
    sensitivity_denominator = true_positive + false_negative
    specificity_denominator = true_negative + false_positive
    return {
        "positive_class": positive_class,
        "true_positive": true_positive,
        "false_negative": false_negative,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "sensitivity": (
            true_positive / sensitivity_denominator
            if sensitivity_denominator
            else None
        ),
        "specificity": (
            true_negative / specificity_denominator
            if specificity_denominator
            else None
        ),
    }


def classification_metrics(
    payload: Mapping[str, Any],
    *,
    keras: bool,
    classes: Sequence[str],
    positive_class: str | None,
) -> dict[str, Any]:
    test = payload.get("test")
    if not isinstance(test, dict):
        raise ModelRegistryError("Classification evaluation has no test object")
    if keras:
        test = test.get("classification")
        if not isinstance(test, dict):
            raise ModelRegistryError(
                "Keras classification evaluation has no test.classification object"
            )
    metrics = {
        "evaluation_split": "test",
        **_selected_fields(
            test,
            (
                "accuracy",
                "balanced_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "loss",
                "confusion_matrix",
                "per_class",
            ),
        ),
    }
    best_validation = payload.get("best_val_macro_f1")
    if _finite_number(best_validation) is not None:
        metrics["best_validation_macro_f1"] = best_validation
    metrics.update(
        _binary_metrics(
            test.get("confusion_matrix"),
            classes=classes,
            positive_class=positive_class,
        )
    )
    metrics["clinical_validation"] = "not_established"
    return metrics


def yolo_metrics(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ModelRegistryError(f"YOLO results CSV is empty: {path}")
    score_name = "metrics/mAP50-95(B)"
    try:
        best = max(rows, key=lambda row: float(row[score_name]))
    except (KeyError, TypeError, ValueError) as error:
        raise ModelRegistryError(f"Cannot parse YOLO results CSV {path}: {error}") from error
    return {
        "evaluation_split": "validation",
        "selection": "best observed validation mAP50-95 row",
        "epoch": int(float(best["epoch"])),
        "precision": float(best["metrics/precision(B)"]),
        "recall": float(best["metrics/recall(B)"]),
        "map50": float(best["metrics/mAP50(B)"]),
        "map50_95": float(best[score_name]),
        "independent_test_metrics_available": False,
        "clinical_validation": "not_established",
    }


def pytorch_autoencoder_metrics(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_split": "reference-only validation/test",
        **_selected_fields(
            payload,
            (
                "best_val_reconstruction_mse",
                "anomaly_threshold",
                "threshold_percentile",
                "validation_reference_errors",
                "test_reference_errors",
            ),
        ),
        "abnormal_ground_truth_available": False,
        "sensitivity_specificity_available": False,
        "clinical_validation": "not_established",
    }


def keras_autoencoder_metrics(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_split": "reference-only validation/test",
        **_selected_fields(
            payload,
            (
                "threshold",
                "validation_reference_errors",
                "test_reference_errors",
                "test_reference_above_threshold",
            ),
        ),
        "abnormal_ground_truth_available": False,
        "sensitivity_specificity_available": False,
        "clinical_validation": "not_established",
    }


def keras_yolo_export_metrics(payload: Mapping[str, Any]) -> dict[str, Any]:
    tensorflow_validation = payload.get("tensorflow_validation", {})
    smoke = (
        tensorflow_validation.get("smoke_inference", {})
        if isinstance(tensorflow_validation, dict)
        else {}
    )
    # A release (scripts/evaluate_detector.py) adds the held-out test of the
    # export and its comparison with the PyTorch source; an older manifest has
    # neither and reads as a smoke test only.
    independent = payload.get("independent_test")
    equivalence = payload.get("equivalence_check")
    independent = independent if isinstance(independent, dict) else None
    equivalence = equivalence if isinstance(equivalence, dict) else None
    return {
        "evaluation_split": (
            "held-out test (BCCD official test, Zenodo held-out fields)" if independent else "export smoke test only"
        ),
        "tensorflow_version": (
            tensorflow_validation.get("tensorflow_version")
            if isinstance(tensorflow_validation, dict)
            else None
        ),
        "finite_smoke_outputs": (
            smoke.get("finite_outputs") if isinstance(smoke, dict) else None
        ),
        "independent_detection_metrics_available": independent is not None,
        "numerical_equivalence_to_source_validated": bool(equivalence and equivalence.get("passed")),
        **({"test_map50": independent} if independent else {}),
        **({"equivalence_check": equivalence} if equivalence else {}),
        "clinical_validation": "not_established",
    }


def select_metrics(
    spec: Mapping[str, Any],
    *,
    evaluation_path: Path,
) -> dict[str, Any]:
    selector = spec.get("metrics_selector")
    classes = [str(item) for item in spec.get("classes", [])]
    positive_class = spec.get("positive_class")
    if selector == "yolo_results_csv":
        return yolo_metrics(evaluation_path)
    payload = read_json_mapping(evaluation_path)
    if selector == "pytorch_classification":
        return classification_metrics(
            payload,
            keras=False,
            classes=classes,
            positive_class=str(positive_class) if positive_class else None,
        )
    if selector == "keras_classification":
        return classification_metrics(
            payload,
            keras=True,
            classes=classes,
            positive_class=str(positive_class) if positive_class else None,
        )
    if selector == "pytorch_autoencoder":
        return pytorch_autoencoder_metrics(payload)
    if selector == "keras_autoencoder":
        return keras_autoencoder_metrics(payload)
    if selector == "keras_yolo_export":
        return keras_yolo_export_metrics(payload)
    raise ModelRegistryError(f"Unsupported metrics_selector: {selector!r}")


def build_model_entry(
    spec: Mapping[str, Any],
    *,
    default_author: str,
) -> tuple[dict[str, Any], str]:
    artifact_kind = str(spec.get("artifact_type", "file"))
    artifact_path = require_path(
        str(spec["artifact_path"]),
        kind="directory" if artifact_kind == "directory" else "file",
    )
    metadata_path = require_path(str(spec["metadata_path"]))
    evaluation_path = require_path(str(spec["evaluation_path"]))
    dataset_manifest_path = require_path(str(spec["dataset_manifest_path"]))

    checkpoint_sha256 = sha256_artifact(artifact_path)
    manifest_sha256 = sha256_file(dataset_manifest_path)
    metrics = select_metrics(spec, evaluation_path=evaluation_path)
    positive_class = spec.get("positive_class")

    evaluation_payload: dict[str, Any] | None = None
    if evaluation_path.suffix.lower() == ".json":
        evaluation_payload = read_json_mapping(evaluation_path)
    logged_date = (
        evaluation_payload.get("created_at_utc")
        if isinstance(evaluation_payload, dict)
        else None
    )
    if isinstance(logged_date, str) and logged_date.strip():
        training_date = logged_date
        training_date_source = "evaluation.created_at_utc"
    else:
        training_date = artifact_mtime_utc(artifact_path)
        training_date_source = "artifact_mtime_utc; exact training timestamp unavailable"

    entry: dict[str, Any] = {
        "model_id": str(spec["model_id"]),
        "model_number": int(spec["model_number"]),
        "clinical_role": str(spec["clinical_role"]),
        "framework": str(spec["framework"]),
        "stack": str(spec["stack"]),
        "brain_id": (
            "pytorch_brain"
            if spec["stack"] == "pytorch"
            else "keras_brain"
        ),
        "execution_role": str(spec["execution_role"]),
        "version": str(spec["version"]),
        "checkpoint_path": relative_path(artifact_path),
        "checkpoint_type": artifact_kind,
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_hash": f"sha256:{checkpoint_sha256}",
        "checkpoint_size_bytes": artifact_size_bytes(artifact_path),
        "training_dataset": str(spec["training_dataset"]),
        "training_dataset_path": relative_path(project_path(str(spec["training_dataset_path"]))),
        "dataset_version": f"manifest-sha256:{manifest_sha256}",
        "dataset_manifest_path": relative_path(dataset_manifest_path),
        "dataset_manifest_sha256": manifest_sha256,
        "classes": [str(item) for item in spec["classes"]],
        "input_size": [int(item) for item in spec["input_size"]],
        "thresholds": dict(spec["thresholds"]),
        "metrics": metrics,
        "metrics_source_path": relative_path(evaluation_path),
        "metrics_source_sha256": sha256_file(evaluation_path),
        "metadata_path": relative_path(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "training_date": training_date,
        "training_date_source": training_date_source,
        "author": str(spec.get("author") or default_author),
        "deployment_status": str(spec["deployment_status"]),
        "research_only": True,
        "limitations": [str(item) for item in spec.get("limitations", [])],
    }
    if positive_class:
        entry["positive_class"] = str(positive_class)
    # Set when a slot was retrained and swapped (scripts/swap_registered_model.py).
    for optional in ("architecture", "release_gate", "replaces"):
        if optional in spec:
            entry[optional] = spec[optional]
    return entry, artifact_mtime_utc(artifact_path)


def build_registry(
    *,
    sources_path: Path = DEFAULT_SOURCES,
    policy_path: Path = DEFAULT_POLICY,
) -> dict[str, Any]:
    sources = read_json_mapping(sources_path)
    policy = read_json_mapping(policy_path)
    policy_errors = validate_deployment_policy(policy)
    if policy_errors:
        raise ModelRegistryError(
            "Invalid deployment policy:\n- " + "\n- ".join(policy_errors)
        )
    source_models = sources.get("models")
    if not isinstance(source_models, list) or len(source_models) != 14:
        raise ModelRegistryError("Source catalog must contain exactly 14 models")

    models: list[dict[str, Any]] = []
    artifact_dates: list[str] = []
    default_author = str(sources.get("author") or "HemoScan AI project team")
    for raw_spec in source_models:
        if not isinstance(raw_spec, dict):
            raise ModelRegistryError("Every source model entry must be an object")
        model, artifact_date = build_model_entry(
            raw_spec,
            default_author=default_author,
        )
        models.append(model)
        artifact_dates.append(artifact_date)
    models.sort(key=lambda item: int(item["model_number"]))

    registry: dict[str, Any] = {
        "schema_version": "2.0.0",
        "registry_version": str(sources.get("registry_version", "1.0.0-research")),
        "research_only": True,
        "inventory_as_of_utc": max(artifact_dates),
        "author": default_author,
        "architecture": "twin_brain",
        "decision_authority": "twin_brain_consensus",
        "production_stacks": {
            "pytorch_brain": {
                "framework": "pytorch",
                "model_numbers": list(range(0, 7)),
                "execution_role": "production",
            },
            "keras_brain": {
                "framework": "keras",
                "model_numbers": list(range(8, 15)),
                "execution_role": "production",
            },
        },
        "deployment_policy_path": relative_path(policy_path),
        "deployment_policy_sha256": sha256_file(policy_path),
        "source_catalog_path": relative_path(sources_path),
        "source_catalog_sha256": sha256_file(sources_path),
        "models": models,
    }
    registry["registry_sha256"] = registry_sha256(registry)
    require_valid_registry(
        registry,
        project_root=PROJECT_ROOT,
        verify_artifacts=True,
    )
    return registry


def write_registry(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def check_existing(path: Path, expected: Mapping[str, Any]) -> None:
    actual = read_json_mapping(path)
    require_valid_registry(
        actual,
        project_root=PROJECT_ROOT,
        verify_artifacts=True,
    )
    recorded_digest = actual.get("registry_sha256")
    calculated_digest = registry_sha256(actual)
    if recorded_digest != calculated_digest:
        raise ModelRegistryError(
            f"Registry self-hash mismatch: recorded={recorded_digest}, "
            f"calculated={calculated_digest}"
        )
    if actual != expected:
        raise ModelRegistryError(
            "Registry is stale. Run scripts/build_model_registry.py to rebuild it."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or verify the deterministic HemoScan model registry."
    )
    parser.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the existing output is current; do not write files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        expected = build_registry(
            sources_path=args.sources.resolve(),
            policy_path=args.policy.resolve(),
        )
        if args.check:
            check_existing(args.output.resolve(), expected)
            action = "verified"
        else:
            write_registry(args.output.resolve(), expected)
            action = "written"
    except (KeyError, TypeError, ValueError, OSError, ModelRegistryError) as error:
        print(f"[MODEL REGISTRY ERROR] {error}", file=sys.stderr)
        return 1

    pytorch = sum(model["stack"] == "pytorch" for model in expected["models"])
    keras = sum(model["stack"] == "keras" for model in expected["models"])
    print(f"Model registry {action}: {args.output}")
    print(
        f"Models: {len(expected['models'])} "
        f"(PyTorch brain={pytorch}, Keras brain={keras}, all production)"
    )
    print(f"Registry SHA-256: {expected['registry_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
