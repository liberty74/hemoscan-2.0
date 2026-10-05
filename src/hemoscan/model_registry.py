"""Versioned, framework-neutral model registry for HemoScan AI.

This module intentionally uses only the Python standard library.  Registry
verification must be possible before importing PyTorch, TensorFlow or
Ultralytics and before allocating GPU memory.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


REGISTRY_SCHEMA_VERSION = "2.0.0"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_MODEL_FIELDS = {
    "model_id",
    "model_number",
    "clinical_role",
    "framework",
    "stack",
    "brain_id",
    "execution_role",
    "version",
    "checkpoint_path",
    "checkpoint_sha256",
    "training_dataset",
    "dataset_version",
    "classes",
    "input_size",
    "thresholds",
    "metrics",
    "training_date",
    "author",
    "deployment_status",
    "research_only",
}


class ModelRegistryError(ValueError):
    """Raised when a registry or deployment policy violates its contract."""


def load_json(path: Path) -> dict[str, Any]:
    """Read one UTF-8 JSON object with a stable user-facing error."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ModelRegistryError(f"Cannot read JSON {path}: {error}") from error
    if not isinstance(value, dict):
        raise ModelRegistryError(f"JSON root must be an object: {path}")
    return value


def sha256_file(path: Path) -> str:
    """Return SHA-256 for one file without loading it fully into memory."""

    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        raise ModelRegistryError(f"Cannot hash file {path}: {error}") from error
    return digest.hexdigest()


def sha256_directory(path: Path) -> str:
    """Hash a directory as a deterministic path+content manifest."""

    if not path.is_dir():
        raise ModelRegistryError(f"Artifact directory does not exist: {path}")
    files = sorted(
        (item for item in path.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(path).as_posix(),
    )
    if not files:
        raise ModelRegistryError(f"Artifact directory is empty: {path}")
    digest = hashlib.sha256()
    for item in files:
        relative = item.relative_to(path).as_posix().encode("utf-8")
        file_digest = bytes.fromhex(sha256_file(item))
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(item.stat().st_size.to_bytes(8, "big"))
        digest.update(file_digest)
    return digest.hexdigest()


def sha256_artifact(path: Path) -> str:
    """Hash either a file checkpoint or a SavedModel directory."""

    if path.is_file():
        return sha256_file(path)
    if path.is_dir():
        return sha256_directory(path)
    raise ModelRegistryError(f"Model artifact does not exist: {path}")


def artifact_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    raise ModelRegistryError(f"Model artifact does not exist: {path}")


def _safe_project_path(project_root: Path, raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ModelRegistryError("checkpoint_path must be a non-empty string")
    root = project_root.expanduser().resolve()
    candidate = (root / raw_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ModelRegistryError(
            f"Registry path escapes project root: {raw_path}"
        ) from error
    return candidate


def validate_deployment_policy(payload: Mapping[str, Any]) -> list[str]:
    """Validate the fixed two-production-brain consensus safety policy."""

    errors: list[str] = []
    if payload.get("schema_version") != "2.0.0":
        errors.append("deployment policy schema_version must be 2.0.0")
    if payload.get("architecture") != "twin_brain":
        errors.append("architecture must be twin_brain")
    if payload.get("decision_authority") != "twin_brain_consensus":
        errors.append("decision_authority must be twin_brain_consensus")
    stacks = payload.get("production_stacks")
    if not isinstance(stacks, dict):
        errors.append("production_stacks must be an object")
    else:
        expected = {
            "pytorch": list(range(0, 7)),
            "keras": list(range(8, 15)),
        }
        for stack_name, model_numbers in expected.items():
            stack = stacks.get(stack_name)
            if not isinstance(stack, dict):
                errors.append(f"production_stacks.{stack_name} must be an object")
            elif stack.get("model_numbers") != model_numbers:
                errors.append(
                    f"production_stacks.{stack_name}.model_numbers must be "
                    f"{model_numbers}"
                )
    execution = payload.get("execution")
    if not isinstance(execution, dict):
        errors.append("execution must be an object")
    elif execution.get("run_both_for_every_case") is not True:
        errors.append("execution.run_both_for_every_case must be true")
    consensus = payload.get("consensus_rules")
    if not isinstance(consensus, dict):
        errors.append("consensus_rules must be an object")
    else:
        if consensus.get("status_fusion") != "maximum_severity":
            errors.append("consensus status_fusion must be maximum_severity")
        if consensus.get("probability_averaging_allowed") is not False:
            errors.append("probability_averaging_allowed must be false")
        if consensus.get("any_red_makes_consensus_red") is not True:
            errors.append("any_red_makes_consensus_red must be true")
    return errors


def validate_registry(
    payload: Mapping[str, Any],
    *,
    project_root: Path | None = None,
    verify_artifacts: bool = False,
) -> list[str]:
    """Return all registry errors instead of failing on the first one."""

    errors: list[str] = []
    can_verify_artifacts = verify_artifacts and project_root is not None
    if verify_artifacts and project_root is None:
        errors.append("project_root is required when verify_artifacts=true")
    if payload.get("schema_version") != REGISTRY_SCHEMA_VERSION:
        errors.append(
            f"registry schema_version must be {REGISTRY_SCHEMA_VERSION}"
        )
    models = payload.get("models")
    if not isinstance(models, list):
        return errors + ["models must be an array"]
    if len(models) != 14:
        errors.append(f"registry must contain exactly 14 models, got {len(models)}")

    seen_ids: set[str] = set()
    seen_numbers: set[int] = set()
    for index, raw_model in enumerate(models):
        prefix = f"models[{index}]"
        if not isinstance(raw_model, dict):
            errors.append(f"{prefix} must be an object")
            continue
        missing = sorted(REQUIRED_MODEL_FIELDS - set(raw_model))
        if missing:
            errors.append(f"{prefix} missing fields: {missing}")

        model_id = raw_model.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            errors.append(f"{prefix}.model_id must be a non-empty string")
        elif model_id in seen_ids:
            errors.append(f"duplicate model_id: {model_id}")
        else:
            seen_ids.add(model_id)

        number = raw_model.get("model_number")
        if not isinstance(number, int) or isinstance(number, bool):
            errors.append(f"{prefix}.model_number must be an integer")
        elif number in seen_numbers:
            errors.append(f"duplicate model_number: {number}")
        else:
            seen_numbers.add(number)

        stack = raw_model.get("stack")
        role = raw_model.get("execution_role")
        if role != "production":
            errors.append(f"{prefix}: every Twin Brain model must be production")
        if stack not in {"pytorch", "keras"}:
            errors.append(f"{prefix}.stack must be pytorch or keras")
        expected_brain = {
            "pytorch": "pytorch_brain",
            "keras": "keras_brain",
        }.get(stack)
        if expected_brain and raw_model.get("brain_id") != expected_brain:
            errors.append(f"{prefix}.brain_id must be {expected_brain}")

        digest = raw_model.get("checkpoint_sha256")
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            errors.append(f"{prefix}.checkpoint_sha256 must be lowercase SHA-256")

        classes = raw_model.get("classes")
        if not isinstance(classes, list) or not classes or not all(
            isinstance(item, str) and item for item in classes
        ):
            errors.append(f"{prefix}.classes must be a non-empty string array")

        input_size = raw_model.get("input_size")
        if (
            not isinstance(input_size, list)
            or len(input_size) != 2
            or not all(isinstance(item, int) and item > 0 for item in input_size)
        ):
            errors.append(f"{prefix}.input_size must be [height, width]")

        thresholds = raw_model.get("thresholds")
        if not isinstance(thresholds, dict):
            errors.append(f"{prefix}.thresholds must be an object")
        else:
            for name, value in thresholds.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    errors.append(f"{prefix}.thresholds.{name} must be numeric")
                elif not math.isfinite(float(value)):
                    errors.append(f"{prefix}.thresholds.{name} must be finite")

        metrics = raw_model.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{prefix}.metrics must be an object")

        if raw_model.get("research_only") is not True:
            errors.append(f"{prefix}.research_only must remain true at this stage")

        if can_verify_artifacts:
            try:
                artifact = _safe_project_path(
                    project_root, raw_model.get("checkpoint_path")  # type: ignore[arg-type]
                )
                actual = sha256_artifact(artifact)
                if actual != digest:
                    errors.append(
                        f"{prefix} hash mismatch: registry={digest}, actual={actual}"
                    )
            except ModelRegistryError as error:
                errors.append(f"{prefix}: {error}")

    expected_numbers = set(range(0, 7)) | set(range(8, 15))
    if seen_numbers != expected_numbers:
        errors.append(
            f"model_number set must be {sorted(expected_numbers)}, got {sorted(seen_numbers)}"
        )
    return errors


def require_valid_registry(
    payload: Mapping[str, Any],
    *,
    project_root: Path | None = None,
    verify_artifacts: bool = False,
) -> None:
    errors = validate_registry(
        payload,
        project_root=project_root,
        verify_artifacts=verify_artifacts,
    )
    if errors:
        raise ModelRegistryError("Invalid model registry:\n- " + "\n- ".join(errors))


def registry_sha256(payload: Mapping[str, Any]) -> str:
    """Hash registry content while ignoring its own optional digest field."""

    normalized = dict(payload)
    normalized.pop("registry_sha256", None)
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def registered_model_identity(
    payload: Mapping[str, Any],
    checkpoint_sha256: str,
    *,
    execution_role: str,
) -> dict[str, Any]:
    """Return the immutable identity for exactly one registered artifact."""

    models = payload.get("models")
    if not isinstance(models, list):
        raise ModelRegistryError("Registry models must be an array")
    matches = [
        model
        for model in models
        if isinstance(model, dict)
        and model.get("checkpoint_sha256") == checkpoint_sha256
        and model.get("execution_role") == execution_role
    ]
    if len(matches) != 1:
        raise ModelRegistryError(
            f"Expected exactly one {execution_role} model for SHA-256 "
            f"{checkpoint_sha256}; found {len(matches)}"
        )
    model = matches[0]
    return {
        "model_id": model["model_id"],
        "model_number": model["model_number"],
        "version": model["version"],
        "framework": model["framework"],
        "brain_id": model["brain_id"],
        "execution_role": model["execution_role"],
        "deployment_status": model["deployment_status"],
        "registry_sha256": payload.get("registry_sha256"),
    }
