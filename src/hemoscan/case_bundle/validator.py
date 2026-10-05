"""Semantic, integrity and artifact validation for Canonical Case Bundles."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
from pydantic import ValidationError

from .integrity import sha256_file, verify_case_bundle_integrity
from .models import CanonicalCaseBundle, ModelEvidence


class CaseBundleValidationError(ValueError):
    """Raised when a Case Bundle cannot be trusted as a backend contract."""


def _pixel_tensor_sha256(image: np.ndarray) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(str(tuple(int(value) for value in image.shape)).encode("ascii"))
    digest.update(str(image.dtype).encode("ascii"))
    digest.update(image.tobytes(order="C"))
    return digest.hexdigest()


def _decode_image(path: Path, color_space: str | None = None) -> np.ndarray | None:
    """Decode an artifact the same way its recorded metadata was produced.

    The builder records geometry and the pixel hash of the tensor the models
    saw: a colour source is read with IMREAD_COLOR, which drops an alpha
    channel. Re-reading it here with IMREAD_UNCHANGED turned every RGBA PNG
    upload (screenshots, many export tools) into a 4-channel tensor, so the
    bundle failed its own validation and the case could never publish.
    """

    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if encoded.size == 0:
        return None
    if color_space == "GRAY":
        return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if color_space in {"BGR", "RGB"}:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is not None and color_space == "RGB":
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    return cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)


def _validate_evidence_decision(evidence: ModelEvidence) -> list[str]:
    errors: list[str] = []
    if evidence.candidate is None:
        return errors
    if evidence.score_kind in {
        "probability_distribution",
        "positive_class_probability",
    }:
        threshold = evidence.thresholds.get("candidate_threshold")
        positive_class = evidence.positive_class
        score = (
            evidence.scores.get(positive_class)
            if positive_class is not None
            else None
        )
        if threshold is None or score is None:
            errors.append(
                f"{evidence.evidence_id}: candidate requires positive score "
                "and candidate_threshold"
            )
        elif not 0.0 <= threshold <= 1.0:
            errors.append(
                f"{evidence.evidence_id}: probability threshold must be in [0, 1]"
            )
        else:
            expected = score >= threshold
            if evidence.candidate is not expected:
                errors.append(
                    f"{evidence.evidence_id}: candidate does not match "
                    "positive score >= candidate_threshold"
                )
    elif evidence.score_kind == "reconstruction_mse":
        score = evidence.scores.get("reconstruction_mse")
        threshold = evidence.thresholds.get("outlier_threshold")
        if score is None or threshold is None:
            errors.append(
                f"{evidence.evidence_id}: outlier requires reconstruction_mse "
                "and outlier_threshold"
            )
        elif threshold < 0.0:
            errors.append(
                f"{evidence.evidence_id}: outlier threshold cannot be negative"
            )
        else:
            expected = score > threshold
            if evidence.candidate is not expected:
                errors.append(
                    f"{evidence.evidence_id}: outlier does not match MSE > threshold"
                )
    return errors


def validate_case_bundle(
    payload: CanonicalCaseBundle | Mapping[str, Any],
    *,
    bundle_root: Path | None = None,
    verify_artifacts: bool = False,
) -> CanonicalCaseBundle:
    """Validate shape, cross-references, safety rules, hashes and artifacts."""

    try:
        bundle = (
            payload
            if isinstance(payload, CanonicalCaseBundle)
            else CanonicalCaseBundle.model_validate(payload)
        )
    except ValidationError as error:
        raise CaseBundleValidationError(str(error)) from error

    errors = verify_case_bundle_integrity(bundle)
    active_cycles = [
        cycle for cycle in bundle.analysis_cycles if cycle.analysis_id == bundle.analysis_id
    ]
    if len(active_cycles) != 1:
        errors.append("Active analysis cycle cannot be resolved")
        active_cycle = None
    else:
        active_cycle = active_cycles[0]
    for run in bundle.model_runs:
        if (
            active_cycle is not None
            and run.registry_sha256 != active_cycle.model_registry_sha256
        ):
            errors.append(f"{run.model_run_id}: registry SHA mismatch")
        if (
            active_cycle is not None
            and run.deployment_policy_sha256
            != active_cycle.deployment_policy_sha256
        ):
            errors.append(f"{run.model_run_id}: deployment policy SHA mismatch")
        if run.source_report_sha256 != next(
            (
                artifact.sha256
                for artifact in bundle.artifacts
                if artifact.artifact_id == run.source_report_artifact_id
            ),
            None,
        ):
            errors.append(f"{run.model_run_id}: source report SHA mismatch")

    for cell in bundle.cells_analysis:
        for evidence in cell.expert_assessments:
            errors.extend(_validate_evidence_decision(evidence))
    for patch in bundle.patches_analysis:
        for evidence in patch.expert_assessments:
            errors.extend(_validate_evidence_decision(evidence))

    if verify_artifacts:
        if bundle_root is None:
            raise CaseBundleValidationError(
                "bundle_root is required when verify_artifacts=True"
            )
        root = bundle_root.expanduser().resolve()
        artifact_by_id = {
            artifact.artifact_id: artifact for artifact in bundle.artifacts
        }
        for artifact in bundle.artifacts:
            candidate = (root / artifact.relative_path).resolve()
            if candidate != root and root not in candidate.parents:
                errors.append(f"{artifact.artifact_id}: path escapes bundle root")
                continue
            if not candidate.is_file():
                errors.append(f"{artifact.artifact_id}: artifact file is missing")
                continue
            if candidate.stat().st_size != artifact.size_bytes:
                errors.append(f"{artifact.artifact_id}: artifact size mismatch")
            if sha256_file(candidate) != artifact.sha256:
                errors.append(f"{artifact.artifact_id}: artifact SHA-256 mismatch")
            if artifact.image_metadata is not None:
                image = _decode_image(candidate, artifact.image_metadata.color_space)
                if image is None or image.size == 0:
                    errors.append(f"{artifact.artifact_id}: image cannot be decoded")
                    continue
                height, width = image.shape[:2]
                channels = 1 if image.ndim == 2 else int(image.shape[2])
                metadata = artifact.image_metadata
                if (
                    width != metadata.width_px
                    or height != metadata.height_px
                    or channels != metadata.channels
                ):
                    errors.append(
                        f"{artifact.artifact_id}: decoded image geometry mismatch"
                    )
                if (
                    metadata.pixel_tensor_sha256 is not None
                    and _pixel_tensor_sha256(image)
                    != metadata.pixel_tensor_sha256
                ):
                    errors.append(
                        f"{artifact.artifact_id}: decoded pixel SHA-256 mismatch"
                    )
        source_artifact = artifact_by_id[bundle.input.source_image_artifact_id]
        if source_artifact.sha256 != bundle.input.image_sha256:
            errors.append("Input image SHA-256 differs from source artifact")
        if (
            source_artifact.image_metadata is None
            or source_artifact.image_metadata.pixel_tensor_sha256
            != bundle.input.decoded_pixel_sha256
        ):
            errors.append("Input decoded pixel hash differs from source artifact")

    if errors:
        raise CaseBundleValidationError(
            "Case Bundle validation failed:\n- " + "\n- ".join(errors)
        )
    return bundle


def validate_case_bundle_file(
    path: Path,
    *,
    verify_artifacts: bool = True,
) -> CanonicalCaseBundle:
    resolved = path.expanduser().resolve()
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CaseBundleValidationError(
            f"Cannot read Case Bundle JSON {resolved}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise CaseBundleValidationError("Case Bundle root must be a JSON object")
    return validate_case_bundle(
        payload,
        bundle_root=resolved.parent,
        verify_artifacts=verify_artifacts,
    )
