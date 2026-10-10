"""Build a portable Canonical Case Bundle from one immutable Twin Brain run."""

from __future__ import annotations

import json
import math
import mimetypes
import re
import shutil
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from hemoscan.inference_contracts import (
    validate_keras_brain_report,
    validate_pytorch_brain_report,
    validate_twin_brain_report,
)
from hemoscan.model_registry import (
    registry_sha256,
    require_valid_registry,
)
from hemoscan.twin_brain import TwinBrainConfig

from .integrity import (
    append_audit_event,
    seal_case_bundle,
    sha256_file,
)
from .models import (
    ActorRef,
    ArtifactRef,
    CanonicalCaseBundle,
    ModelEvidence,
)
from .validator import validate_case_bundle


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports" / "case_bundles"
CLASS_INDEX = {"RBC": 0, "WBC": 1, "Platelets": 2}
MODEL_ROLE_BY_NUMBER = {
    0: "detector",
    1: "sickle",
    2: "oval",
    3: "anemia",
    4: "leukemia",
    5: "wbc_formula",
    6: "platelets",
    8: "detector",
    9: "sickle",
    10: "oval",
    11: "anemia",
    12: "leukemia",
    13: "wbc_formula",
    14: "platelets",
}
WBC_CLASSES = (
    "Basophil",
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
)


class CaseBundleBuildError(RuntimeError):
    """Fail-closed error raised before a Case Bundle is published."""


@dataclass(frozen=True)
class CaseBundleBuildConfig:
    twin_report_path: Path
    case_id: str
    sample_id: str
    patient_pseudonym: str
    microscope_id: str
    output_root: Path = DEFAULT_OUTPUT_ROOT
    tenant_id: str = "LAB-RESEARCH"
    bundle_revision: int = 1
    previous_bundle_sha256: str | None = None
    magnification: str | None = None
    stain: str | None = None
    acquisition_time: datetime | None = None
    hb: float | None = None
    mcv: float | None = None
    mch: float | None = None
    wbc: float | None = None
    plt: float | None = None


@dataclass(frozen=True)
class CaseBundleBuildResult:
    bundle: CanonicalCaseBundle
    bundle_dir: Path
    bundle_json_path: Path
    bundle_hash_path: Path


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CaseBundleBuildError(f"Cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise CaseBundleBuildError(f"{label} must contain a JSON object: {path}")
    return value


def _decode_image(path: Path) -> np.ndarray:
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
    except OSError as error:
        raise CaseBundleBuildError(f"Cannot read source image {path}: {error}") from error
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    if image is None or image.size == 0:
        raise CaseBundleBuildError(f"Cannot decode source image: {path}")
    return image


def _pixel_tensor_sha256(image: np.ndarray) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(str(tuple(int(value) for value in image.shape)).encode("ascii"))
    digest.update(str(image.dtype).encode("ascii"))
    digest.update(image.tobytes(order="C"))
    return digest.hexdigest()


def _write_png(path: Path, image: np.ndarray) -> None:
    if image.size == 0:
        raise CaseBundleBuildError(f"Refusing to write an empty image: {path}")
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise CaseBundleBuildError(f"OpenCV could not encode PNG: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        encoded.tofile(str(path))
    except OSError as error:
        raise CaseBundleBuildError(f"Cannot write PNG {path}: {error}") from error


def _copy_file(source: Path, target: Path) -> None:
    if not source.is_file():
        raise CaseBundleBuildError(f"Artifact source is missing: {source}")
    if target.exists():
        raise CaseBundleBuildError(f"Artifact target already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if sha256_file(source) != sha256_file(target):
        raise CaseBundleBuildError(f"Copied artifact hash mismatch: {target}")


def _safe_contract_id(value: str, label: str) -> str:
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+", normalized):
        raise CaseBundleBuildError(
            f"{label} must be an uppercase hyphenated pseudonymous ID"
        )
    return normalized


def _as_datetime(value: Any, label: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as error:
        raise CaseBundleBuildError(f"Invalid {label} timestamp: {value}") from error
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise CaseBundleBuildError(f"{label} timestamp must include a timezone")
    return timestamp


def _clean_json(value: Any) -> Any:
    """Round-trip to plain JSON and reject NaN/Infinity."""

    return json.loads(
        json.dumps(value, ensure_ascii=False, allow_nan=False)
    )


def _dict_rows(rows: Any, key: str) -> dict[str, dict[str, Any]]:
    if not isinstance(rows, list):
        return {}
    return {
        str(row[key]): dict(row)
        for row in rows
        if isinstance(row, Mapping) and row.get(key)
    }


def _bbox_key(row: Mapping[str, Any]) -> tuple[int, int, int, int] | None:
    raw = row.get("bbox_xyxy")
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    return tuple(int(value) for value in raw)


class CaseBundleBuilder:
    """Materialize evidence and seal one immutable Case Bundle revision."""

    def __init__(self, config: CaseBundleBuildConfig) -> None:
        self.config = config
        self.case_id = _safe_contract_id(config.case_id, "case_id")
        self.sample_id = _safe_contract_id(config.sample_id, "sample_id")
        self.patient_pseudonym = _safe_contract_id(
            config.patient_pseudonym, "patient_pseudonym"
        )
        self.tenant_id = _safe_contract_id(config.tenant_id, "tenant_id")
        self.microscope_id = _safe_contract_id(
            config.microscope_id, "microscope_id"
        )
        if config.bundle_revision < 1:
            raise CaseBundleBuildError("bundle_revision must be >= 1")
        if (
            config.acquisition_time is not None
            and (
                config.acquisition_time.tzinfo is None
                or config.acquisition_time.utcoffset() is None
            )
        ):
            raise CaseBundleBuildError(
                "acquisition_time must include a timezone"
            )
        if config.bundle_revision == 1 and config.previous_bundle_sha256:
            raise CaseBundleBuildError(
                "Revision 1 cannot reference a previous bundle"
            )
        if config.bundle_revision > 1 and not config.previous_bundle_sha256:
            raise CaseBundleBuildError(
                "Revision > 1 requires previous_bundle_sha256"
            )
        if (
            config.previous_bundle_sha256 is not None
            and not re.fullmatch(
                r"[0-9a-f]{64}", config.previous_bundle_sha256
            )
        ):
            raise CaseBundleBuildError(
                "previous_bundle_sha256 must be 64 lowercase hex characters"
            )
        self.created_by = ActorRef(
            actor_type="service",
            actor_id="case-bundle-builder-v1",
        )
        self.artifacts: list[dict[str, Any]] = []
        self._artifact_ids: set[str] = set()
        self._staging_dir: Path | None = None
        self._build_time = datetime.now(timezone.utc)

    def _artifact(
        self,
        *,
        artifact_id: str,
        kind: str,
        relative_path: str,
        media_type: str,
        parent_artifact_id: str | None = None,
        image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if self._staging_dir is None:
            raise CaseBundleBuildError("Builder staging directory is not initialized")
        if artifact_id in self._artifact_ids:
            raise CaseBundleBuildError(f"Duplicate artifact ID: {artifact_id}")
        path = self._staging_dir / relative_path
        if not path.is_file():
            raise CaseBundleBuildError(f"Materialized artifact is missing: {path}")
        image_metadata = None
        if image is not None:
            height, width = image.shape[:2]
            channels = 1 if image.ndim == 2 else int(image.shape[2])
            image_metadata = {
                "width_px": width,
                "height_px": height,
                "channels": channels,
                "color_space": "GRAY" if channels == 1 else "BGR",
                "pixel_tensor_sha256": _pixel_tensor_sha256(image),
            }
        artifact = ArtifactRef.model_validate(
            {
                "artifact_id": artifact_id,
                "kind": kind,
                "relative_path": relative_path,
                "storage_uri": (
                    f"hemovault://{self.tenant_id.lower()}/cases/"
                    f"{self.case_id}/{relative_path}"
                ),
                "media_type": media_type,
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "created_at": self._build_time,
                "created_by": self.created_by,
                "parent_artifact_id": parent_artifact_id,
                "image_metadata": image_metadata,
                "immutable": True,
            }
        ).model_dump(mode="json")
        self.artifacts.append(artifact)
        self._artifact_ids.add(artifact_id)
        return artifact

    def _copy_artifact(
        self,
        *,
        source: Path,
        artifact_id: str,
        kind: str,
        relative_path: str,
        media_type: str | None = None,
        image: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if self._staging_dir is None:
            raise CaseBundleBuildError("Builder staging directory is not initialized")
        target = self._staging_dir / relative_path
        _copy_file(source, target)
        return self._artifact(
            artifact_id=artifact_id,
            kind=kind,
            relative_path=relative_path,
            media_type=media_type
            or mimetypes.guess_type(source.name)[0]
            or "application/octet-stream",
            image=image,
        )

    def _load_sources(self) -> dict[str, Any]:
        twin_path = self.config.twin_report_path.expanduser().resolve()
        twin = _read_json(twin_path, "Twin Brain report")
        twin_errors = validate_twin_brain_report(twin)
        if twin_errors:
            raise CaseBundleBuildError(
                "Twin Brain report contract failed:\n- "
                + "\n- ".join(twin_errors)
            )
        brain_runs = twin.get("brain_runs", {})
        if any(
            brain_runs.get(brain, {}).get("state") != "completed"
            for brain in ("pytorch", "keras")
        ):
            raise CaseBundleBuildError(
                "CaseBundleBuilder v1 requires two completed brain reports"
            )
        pt_path = Path(str(brain_runs["pytorch"]["report_path"])).resolve()
        keras_path = Path(str(brain_runs["keras"]["report_path"])).resolve()
        pytorch = _read_json(pt_path, "PyTorch brain report")
        keras = _read_json(keras_path, "Keras brain report")
        pt_errors = validate_pytorch_brain_report(pytorch)
        keras_errors = validate_keras_brain_report(keras)
        if pt_errors or keras_errors:
            raise CaseBundleBuildError(
                "Brain report contract failed:\n- "
                + "\n- ".join(pt_errors + keras_errors)
            )
        input_path = Path(str(twin["metadata"]["input"]["path"])).resolve()
        image_hash = sha256_file(input_path)
        expected_image_hash = str(twin["metadata"]["input"]["sha256"])
        if image_hash != expected_image_hash:
            raise CaseBundleBuildError("Source image SHA-256 does not match Twin Brain")
        for report_hash in (
            pytorch.get("input", {}).get("sha256"),
            keras.get("metadata", {}).get("input", {}).get("sha256"),
        ):
            if report_hash != image_hash:
                raise CaseBundleBuildError(
                    "PyTorch/Keras/Twin reports do not share one input SHA-256"
                )
        if sha256_file(pt_path) != brain_runs["pytorch"]["report_sha256"]:
            raise CaseBundleBuildError("PyTorch brain report SHA-256 mismatch")
        if sha256_file(keras_path) != brain_runs["keras"]["report_sha256"]:
            raise CaseBundleBuildError("Keras brain report SHA-256 mismatch")

        registry_path = Path(str(twin["metadata"]["model_registry_path"])).resolve()
        policy_path = Path(str(twin["metadata"]["deployment_policy_path"])).resolve()
        registry = _read_json(registry_path, "Model Registry")
        require_valid_registry(
            registry,
            project_root=PROJECT_ROOT,
            verify_artifacts=True,
        )
        if registry.get("registry_sha256") != registry_sha256(registry):
            raise CaseBundleBuildError("Model Registry self-hash mismatch")
        if registry["registry_sha256"] != twin["metadata"]["model_registry_sha256"]:
            raise CaseBundleBuildError("Twin Brain uses a different Model Registry")
        if sha256_file(policy_path) != twin["metadata"]["deployment_policy_sha256"]:
            raise CaseBundleBuildError("Twin Brain deployment policy SHA mismatch")

        return {
            "twin_path": twin_path,
            "twin": twin,
            "pytorch_path": pt_path,
            "pytorch": pytorch,
            "keras_path": keras_path,
            "keras": keras,
            "input_path": input_path,
            "registry_path": registry_path,
            "registry": registry,
            "policy_path": policy_path,
        }

    def _materialize_source_artifacts(
        self,
        sources: Mapping[str, Any],
        image: np.ndarray,
    ) -> dict[str, str]:
        input_path = Path(sources["input_path"])
        suffix = input_path.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            suffix = ".img"
        original_relative = f"artifacts/input/source_image{suffix}"
        refs = {
            "source_image": "ART-SOURCE-IMAGE",
            "twin_report": "ART-REPORT-TWIN",
            "pytorch_report": "ART-REPORT-PYTORCH",
            "keras_report": "ART-REPORT-KERAS",
            "registry": "ART-GOVERNANCE-REGISTRY",
            "policy": "ART-GOVERNANCE-POLICY",
        }
        self._copy_artifact(
            source=input_path,
            artifact_id=refs["source_image"],
            kind="source_image",
            relative_path=original_relative,
            image=image,
        )
        self._copy_artifact(
            source=Path(sources["twin_path"]),
            artifact_id=refs["twin_report"],
            kind="twin_brain_report",
            relative_path="artifacts/reports/twin_brain_report.json",
            media_type="application/json",
        )
        self._copy_artifact(
            source=Path(sources["pytorch_path"]),
            artifact_id=refs["pytorch_report"],
            kind="pytorch_brain_report",
            relative_path="artifacts/reports/pytorch_brain_report.json",
            media_type="application/json",
        )
        self._copy_artifact(
            source=Path(sources["keras_path"]),
            artifact_id=refs["keras_report"],
            kind="keras_brain_report",
            relative_path="artifacts/reports/keras_brain_report.json",
            media_type="application/json",
        )
        self._copy_artifact(
            source=Path(sources["registry_path"]),
            artifact_id=refs["registry"],
            kind="model_registry",
            relative_path="artifacts/governance/model_registry.json",
            media_type="application/json",
        )
        self._copy_artifact(
            source=Path(sources["policy_path"]),
            artifact_id=refs["policy"],
            kind="deployment_policy",
            relative_path="artifacts/governance/ml_deployment_policy.json",
            media_type="application/json",
        )

        optional_sources: list[tuple[str, str, str, str]] = [
            (
                str(sources["twin"].get("artifacts", {}).get("summary_txt") or ""),
                "ART-SUMMARY-TWIN",
                "text_summary",
                "artifacts/reports/twin_brain_summary.txt",
            ),
            (
                str(
                    sources["twin"]
                    .get("artifacts", {})
                    .get("pytorch_annotated")
                    or ""
                ),
                "ART-ANNOTATED-PYTORCH",
                "annotated_image",
                "artifacts/images/pytorch_annotated.jpg",
            ),
            (
                str(
                    sources["twin"]
                    .get("artifacts", {})
                    .get("keras_annotated")
                    or ""
                ),
                "ART-ANNOTATED-KERAS",
                "annotated_image",
                "artifacts/images/keras_annotated.jpg",
            ),
        ]
        for raw_path, artifact_id, kind, relative_path in optional_sources:
            if not raw_path:
                continue
            source = Path(raw_path).resolve()
            if not source.is_file():
                continue
            decoded = _decode_image(source) if kind == "annotated_image" else None
            self._copy_artifact(
                source=source,
                artifact_id=artifact_id,
                kind=kind,
                relative_path=relative_path,
                image=decoded,
            )
            refs[artifact_id] = artifact_id
        refs["source_relative_path"] = original_relative
        return refs

    @staticmethod
    def _runtime_thresholds(
        brain_id: str,
        role: str,
        pytorch: Mapping[str, Any],
        keras: Mapping[str, Any],
    ) -> dict[str, float | int | bool | str | None]:
        source = (
            pytorch.get("thresholds", {})
            if brain_id == "pytorch_brain"
            else keras.get("metadata", {}).get("thresholds", {})
        )
        keys_by_role = {
            "detector": ("detector_confidence", "detector_iou"),
            "sickle": ("sickle_probability",),
            "oval": ("oval_probability",),
            "anemia": (
                "anemia_patch_probability",
                "anemia_probability",
                "anemia_warning_percent",
            ),
            "leukemia": (
                "leukemia_review_probability",
                "leukemia_red_probability",
                "leukemia_formula_gate_probability",
            ),
            "wbc_formula": (
                "wbc_formula_min_confidence",
                "min_wbc_formula_cells",
            ),
            "platelets": (
                "platelet_reconstruction_mse",
                "platelet_warning_percent",
            ),
        }
        result = {
            key: source[key]
            for key in keys_by_role[role]
            if key in source
        }
        if brain_id == "pytorch_brain" and role == "platelets":
            threshold = (
                pytorch.get("modules", {})
                .get("platelets", {})
                .get("anomaly_threshold")
            )
            if threshold is not None:
                result["platelet_reconstruction_mse"] = float(threshold)
        return result

    def _build_model_runs(
        self,
        *,
        sources: Mapping[str, Any],
        analysis_id: str,
        analysis_token: str,
        artifact_refs: Mapping[str, str],
    ) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str]]:
        twin = sources["twin"]
        pytorch = sources["pytorch"]
        keras = sources["keras"]
        registry = sources["registry"]
        policy_sha = str(twin["metadata"]["deployment_policy_sha256"])
        registry_sha = str(twin["metadata"]["model_registry_sha256"])
        registry_entries = {
            int(row["model_number"]): row
            for row in registry.get("models", [])
            if isinstance(row, Mapping)
        }
        if set(registry_entries) != set(MODEL_ROLE_BY_NUMBER):
            raise CaseBundleBuildError("Model Registry does not contain exactly 14 models")
        run_ids: dict[tuple[str, str], str] = {}
        rows: list[dict[str, Any]] = []
        brain_info = {
            "pytorch_brain": {
                "numbers": range(0, 7),
                "report": pytorch,
                "artifact": artifact_refs["pytorch_report"],
                "source_sha": twin["brain_runs"]["pytorch"]["report_sha256"],
                "fingerprint": twin["brain_runs"]["pytorch"][
                    "analysis_fingerprint_sha256"
                ],
                "state": twin["brain_runs"]["pytorch"]["state"],
                "device": str(pytorch.get("runtime", {}).get("device", "unknown")),
                "finished_at": pytorch["created_at_utc"],
            },
            "keras_brain": {
                "numbers": range(8, 15),
                "report": keras,
                "artifact": artifact_refs["keras_report"],
                "source_sha": twin["brain_runs"]["keras"]["report_sha256"],
                "fingerprint": twin["brain_runs"]["keras"][
                    "analysis_fingerprint_sha256"
                ],
                "state": twin["brain_runs"]["keras"]["state"],
                "device": str(
                    keras.get("metadata", {})
                    .get("runtime", {})
                    .get("selected_device", "unknown")
                ),
                "finished_at": keras["metadata"]["created_at_utc"],
            },
        }
        for brain_id, info in brain_info.items():
            for number in info["numbers"]:
                role = MODEL_ROLE_BY_NUMBER[number]
                entry = registry_entries[number]
                model_run_id = f"MR-{analysis_token}-{number:02d}"
                run_ids[(brain_id, role)] = model_run_id
                if brain_id == "keras_brain":
                    model_metadata = next(
                        (
                            value
                            for value in keras["metadata"]["models"].values()
                            if int(value.get("model_number", -1)) == number
                        ),
                        {},
                    )
                    preprocessing = _clean_json(
                        model_metadata.get("input", {})
                        or keras["metadata"].get("preprocessing_contract", {})
                    )
                else:
                    preprocessing = {
                        "policy": "checkpoint_native",
                        "source": "PyTorch brain report and registered checkpoint",
                    }
                rows.append(
                    {
                        "model_run_id": model_run_id,
                        "analysis_id": analysis_id,
                        "brain_id": brain_id,
                        "expert_role": role,
                        "model_id": entry["model_id"],
                        "model_number": number,
                        "model_version": entry["version"],
                        "framework": entry["framework"],
                        "checkpoint_sha256": entry["checkpoint_sha256"],
                        "registry_sha256": registry_sha,
                        "deployment_policy_sha256": policy_sha,
                        "clinical_role": entry["clinical_role"],
                        "state": info["state"],
                        "execution_role": "production",
                        "deployment_status": entry["deployment_status"],
                        "device": info["device"],
                        "finished_at": info["finished_at"],
                        "source_report_artifact_id": info["artifact"],
                        "source_report_sha256": info["source_sha"],
                        "analysis_fingerprint_sha256": info["fingerprint"],
                        "training_dataset": entry.get("training_dataset"),
                        "dataset_version": entry.get("dataset_version"),
                        "classes": list(entry.get("classes", [])),
                        "input_size": list(entry.get("input_size", [])),
                        "thresholds": self._runtime_thresholds(
                            brain_id, role, pytorch, keras
                        ),
                        "preprocessing": preprocessing,
                        "registered_metrics": _clean_json(entry.get("metrics", {})),
                        "limitations": list(entry.get("limitations", [])),
                    }
                )
        rows.sort(key=lambda row: int(row["model_number"]))
        return rows, run_ids

    @staticmethod
    def _sorted_native_detections(
        rows: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        return sorted(
            rows,
            key=lambda row: (
                CLASS_INDEX.get(str(row.get("class_name")), 99),
                int(row.get("bbox_xyxy", [0, 0, 0, 0])[1]),
                int(row.get("bbox_xyxy", [0, 0, 0, 0])[0]),
                str(row.get("cell_id", "")),
            ),
        )

    def _build_detections(
        self,
        *,
        sources: Mapping[str, Any],
        analysis_id: str,
        analysis_token: str,
        run_ids: Mapping[tuple[str, str], str],
    ) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str]]:
        pytorch_rows = sources["pytorch"].get("detector", {}).get("cells", [])
        keras_rows = (
            sources["keras"].get("native_detector", {}).get("cells", [])
        )
        detections: list[dict[str, Any]] = []
        native_to_detection: dict[tuple[str, str], str] = {}
        for brain_id, abbreviation, rows in (
            ("pytorch_brain", "PT", pytorch_rows),
            ("keras_brain", "KR", keras_rows),
        ):
            for index, row in enumerate(
                self._sorted_native_detections(rows),
                start=1,
            ):
                native_id = str(row["cell_id"])
                detection_id = f"DET-{analysis_token}-{abbreviation}-{index:04d}"
                class_name = str(row["class_name"])
                bbox = tuple(int(value) for value in row["bbox_xyxy"])
                detections.append(
                    {
                        "detection_id": detection_id,
                        "analysis_id": analysis_id,
                        "model_run_id": run_ids[(brain_id, "detector")],
                        "brain_id": brain_id,
                        "native_cell_id": native_id,
                        "class_name": class_name,
                        "class_index": CLASS_INDEX[class_name],
                        "confidence": float(row["confidence"]),
                        "bbox_xyxy": bbox,
                        "bbox_space": "source_image_pixels",
                        "bbox_convention": "xyxy_half_open",
                        "was_clipped": False,
                    }
                )
                native_to_detection[(brain_id, native_id)] = detection_id
        return detections, native_to_detection

    @staticmethod
    def _source_lookups(
        sources: Mapping[str, Any],
    ) -> dict[str, dict[str, dict[str, Any]]]:
        pytorch_modules = sources["pytorch"].get("modules", {})
        return {
            "pt_rbc": _dict_rows(
                pytorch_modules.get("rbc_shape", {}).get("cells", []),
                "cell_id",
            ),
            "pt_leukemia": _dict_rows(
                pytorch_modules.get("wbc_leukemia", {}).get("cells", []),
                "cell_id",
            ),
            "pt_formula": _dict_rows(
                pytorch_modules.get("wbc_formula", {}).get("cells", []),
                "cell_id",
            ),
            "pt_platelets": _dict_rows(
                pytorch_modules.get("platelets", {}).get("cells", []),
                "cell_id",
            ),
            "keras_cells": _dict_rows(
                sources["keras"].get("cells_analysis", []),
                "cell_id",
            ),
        }

    @staticmethod
    def _model_evidence(
        *,
        evidence_id: str,
        analysis_id: str,
        model_run_id: str,
        brain_id: str,
        expert_role: str,
        state: str,
        score_kind: str,
        scores: Mapping[str, Any] | None,
        score_semantics: str,
        source_json_pointer: str,
        scores_complete_distribution: bool = False,
        predicted_label: str | None = None,
        accepted_label: str | None = None,
        positive_class: str | None = None,
        thresholds: Mapping[str, Any] | None = None,
        candidate: bool | None = None,
        decision: str = "recorded",
        eligible_for_downstream: bool | None = None,
        technical_warnings: Sequence[str] = (),
    ) -> dict[str, Any]:
        # A gated or unavailable expert reports `probabilities: null` rather
        # than omitting the key, so every caller could hand this a None. The
        # guard lives here, at the single choke point, so one missed call site
        # cannot take a whole Case Bundle down again.
        clean_scores = {
            str(key): float(value)
            for key, value in (scores or {}).items()
            if value is not None
        }
        clean_thresholds = {
            str(key): float(value)
            for key, value in (thresholds or {}).items()
            if value is not None
        }
        return ModelEvidence.model_validate(
            {
                "evidence_id": evidence_id,
                "analysis_id": analysis_id,
                "model_run_id": model_run_id,
                "brain_id": brain_id,
                "expert_role": expert_role,
                "state": state,
                "score_kind": score_kind,
                "scores": clean_scores,
                "scores_complete_distribution": scores_complete_distribution,
                "score_semantics": score_semantics,
                "predicted_label": predicted_label,
                "accepted_label": accepted_label,
                "positive_class": positive_class,
                "thresholds": clean_thresholds,
                "candidate": candidate,
                "decision": decision,
                "eligible_for_downstream": eligible_for_downstream,
                "source_json_pointer": source_json_pointer,
                "technical_warnings": list(technical_warnings),
            }
        ).model_dump(mode="json")

    def _unavailable_evidence(
        self,
        *,
        evidence_id: str,
        analysis_id: str,
        model_run_id: str,
        brain_id: str,
        expert_role: str,
        source_json_pointer: str,
        warning: str,
    ) -> dict[str, Any]:
        score_kind = (
            "reconstruction_mse"
            if expert_role == "platelets"
            else "positive_class_probability"
        )
        return self._model_evidence(
            evidence_id=evidence_id,
            analysis_id=analysis_id,
            model_run_id=model_run_id,
            brain_id=brain_id,
            expert_role=expert_role,
            state="unavailable",
            score_kind=score_kind,
            scores={},
            score_semantics="No valid result was recorded for this routed crop.",
            source_json_pointer=source_json_pointer,
            candidate=None,
            decision="unavailable",
            technical_warnings=(warning,),
        )

    def _rbc_evidence(
        self,
        *,
        source_id: str,
        cell_number: int,
        analysis_id: str,
        analysis_token: str,
        run_ids: Mapping[tuple[str, str], str],
        lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
        sources: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pt_row = lookups["pt_rbc"].get(source_id)
        keras_cell = lookups["keras_cells"].get(source_id, {})
        keras_experts = (
            keras_cell.get("expert_predictions", {})
            if isinstance(keras_cell, Mapping)
            else {}
        )
        for role, model_number, positive, probability_key, predicted_key, candidate_key in (
            (
                "sickle",
                1,
                "sickle",
                "sickle_probability",
                "sickle_predicted_class",
                "sickle_candidate",
            ),
            (
                "oval",
                2,
                "oval",
                "oval_probability",
                "oval_predicted_class",
                "oval_candidate",
            ),
        ):
            evidence_id = (
                f"EVD-{analysis_token}-C{cell_number:06d}-{model_number:02d}"
            )
            if isinstance(pt_row, Mapping) and pt_row.get(probability_key) is not None:
                score = float(pt_row[probability_key])
                threshold = float(
                    sources["pytorch"].get("thresholds", {}).get(
                        f"{role}_probability", 0.5
                    )
                )
                candidate = bool(pt_row.get(candidate_key))
                rows.append(
                    self._model_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("pytorch_brain", role)],
                        brain_id="pytorch_brain",
                        expert_role=role,
                        state="completed",
                        score_kind="positive_class_probability",
                        scores={positive: score},
                        score_semantics=(
                            f"Positive-class probability P({positive}); "
                            "the complementary class score was not serialized "
                            "by the source PyTorch report."
                        ),
                        predicted_label=str(pt_row.get(predicted_key) or ""),
                        positive_class=positive,
                        thresholds={"candidate_threshold": threshold},
                        candidate=candidate,
                        decision="candidate" if candidate else "not_candidate",
                        source_json_pointer=(
                            f"/modules/rbc_shape/cells/{source_id}/{role}"
                        ),
                    )
                )
            else:
                rows.append(
                    self._unavailable_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("pytorch_brain", role)],
                        brain_id="pytorch_brain",
                        expert_role=role,
                        source_json_pointer=(
                            f"/modules/rbc_shape/cells/{source_id}/{role}"
                        ),
                        warning="PYTORCH_EXPERT_RESULT_MISSING",
                    )
                )

            keras_number = 9 if role == "sickle" else 10
            keras_key = (
                "sickle_model_9" if role == "sickle" else "oval_model_10"
            )
            keras_prediction = (
                keras_experts.get(keras_key)
                if isinstance(keras_experts, Mapping)
                else None
            )
            evidence_id = (
                f"EVD-{analysis_token}-C{cell_number:06d}-{keras_number:02d}"
            )
            if isinstance(keras_prediction, Mapping):
                probabilities = keras_prediction.get("probabilities") or {}
                threshold = float(keras_prediction.get("threshold", 0.5))
                candidate = bool(keras_prediction.get("candidate"))
                rows.append(
                    self._model_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("keras_brain", role)],
                        brain_id="keras_brain",
                        expert_role=role,
                        state="completed",
                        score_kind="probability_distribution",
                        scores=probabilities,
                        scores_complete_distribution=bool(probabilities),
                        score_semantics=(
                            f"Keras softmax distribution; P({positive}) is "
                            "the configured positive-class signal."
                        ),
                        predicted_label=keras_prediction.get("predicted_class"),
                        positive_class=positive,
                        thresholds={"candidate_threshold": threshold},
                        candidate=candidate,
                        decision="candidate" if candidate else "not_candidate",
                        source_json_pointer=(
                            f"/cells_analysis/{source_id}/"
                            f"expert_predictions/{keras_key}"
                        ),
                    )
                )
            else:
                rows.append(
                    self._unavailable_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("keras_brain", role)],
                        brain_id="keras_brain",
                        expert_role=role,
                        source_json_pointer=(
                            f"/cells_analysis/{source_id}/"
                            f"expert_predictions/{keras_key}"
                        ),
                        warning="KERAS_EXPERT_RESULT_MISSING",
                    )
                )
        return rows

    def _wbc_evidence(
        self,
        *,
        source_id: str,
        cell_number: int,
        analysis_id: str,
        analysis_token: str,
        run_ids: Mapping[tuple[str, str], str],
        lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
        sources: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pt_leukemia = lookups["pt_leukemia"].get(source_id)
        pt_formula = lookups["pt_formula"].get(source_id)
        keras_cell = lookups["keras_cells"].get(source_id, {})
        keras_experts = (
            keras_cell.get("expert_predictions", {})
            if isinstance(keras_cell, Mapping)
            else {}
        )

        evidence_id = f"EVD-{analysis_token}-C{cell_number:06d}-04"
        if isinstance(pt_leukemia, Mapping):
            candidate = bool(pt_leukemia.get("red_candidate"))
            threshold = float(
                sources["pytorch"].get("thresholds", {}).get(
                    "leukemia_red_probability", 0.5
                )
            )
            rows.append(
                self._model_evidence(
                    evidence_id=evidence_id,
                    analysis_id=analysis_id,
                    model_run_id=run_ids[("pytorch_brain", "leukemia")],
                    brain_id="pytorch_brain",
                    expert_role="leukemia",
                    state="completed",
                    score_kind="probability_distribution",
                    scores={
                        "all": pt_leukemia.get("all_probability"),
                        "hem": pt_leukemia.get("hem_probability"),
                    },
                    scores_complete_distribution=True,
                    score_semantics=(
                        "Binary PyTorch ALL-like versus HEM cell probabilities."
                    ),
                    predicted_label=pt_leukemia.get("predicted_class"),
                    positive_class="all",
                    thresholds={
                        "candidate_threshold": threshold,
                        "review_threshold": sources["pytorch"]
                        .get("thresholds", {})
                        .get("leukemia_review_probability", threshold),
                    },
                    candidate=candidate,
                    decision="red_candidate" if candidate else "not_red_candidate",
                    eligible_for_downstream=(
                        float(pt_leukemia.get("all_probability", 1.0))
                        < float(
                            sources["pytorch"].get("thresholds", {}).get(
                                "leukemia_formula_gate_probability", 0.5
                            )
                        )
                    ),
                    source_json_pointer=(
                        f"/modules/wbc_leukemia/cells/{source_id}"
                    ),
                )
            )
        else:
            rows.append(
                self._unavailable_evidence(
                    evidence_id=evidence_id,
                    analysis_id=analysis_id,
                    model_run_id=run_ids[("pytorch_brain", "leukemia")],
                    brain_id="pytorch_brain",
                    expert_role="leukemia",
                    source_json_pointer=(
                        f"/modules/wbc_leukemia/cells/{source_id}"
                    ),
                    warning="PYTORCH_EXPERT_RESULT_MISSING",
                )
            )

        evidence_id = f"EVD-{analysis_token}-C{cell_number:06d}-12"
        keras_leukemia = (
            keras_experts.get("leukemia_model_12")
            if isinstance(keras_experts, Mapping)
            else None
        )
        if isinstance(keras_leukemia, Mapping):
            candidate = bool(keras_leukemia.get("red_candidate"))
            rows.append(
                self._model_evidence(
                    evidence_id=evidence_id,
                    analysis_id=analysis_id,
                    model_run_id=run_ids[("keras_brain", "leukemia")],
                    brain_id="keras_brain",
                    expert_role="leukemia",
                    state="completed",
                    score_kind="probability_distribution",
                    scores=keras_leukemia.get("probabilities") or {},
                    scores_complete_distribution=bool(keras_leukemia.get("probabilities")),
                    score_semantics=(
                        "Binary Keras ALL-like versus HEM cell probabilities."
                    ),
                    predicted_label=keras_leukemia.get("predicted_class"),
                    positive_class="all",
                    thresholds={
                        "candidate_threshold": keras_leukemia.get(
                            "red_threshold", 0.5
                        ),
                        "review_threshold": keras_leukemia.get(
                            "review_threshold", 0.5
                        ),
                    },
                    candidate=candidate,
                    decision="red_candidate" if candidate else "not_red_candidate",
                    eligible_for_downstream=keras_leukemia.get(
                        "eligible_for_wbc_formula"
                    ),
                    source_json_pointer=(
                        f"/cells_analysis/{source_id}/"
                        "expert_predictions/leukemia_model_12"
                    ),
                )
            )
        else:
            rows.append(
                self._unavailable_evidence(
                    evidence_id=evidence_id,
                    analysis_id=analysis_id,
                    model_run_id=run_ids[("keras_brain", "leukemia")],
                    brain_id="keras_brain",
                    expert_role="leukemia",
                    source_json_pointer=(
                        f"/cells_analysis/{source_id}/"
                        "expert_predictions/leukemia_model_12"
                    ),
                    warning="KERAS_EXPERT_RESULT_MISSING",
                )
            )

        formula_sources = (
            (
                "pytorch_brain",
                5,
                pt_formula,
                "/modules/wbc_formula/cells/",
            ),
            (
                "keras_brain",
                13,
                (
                    keras_experts.get("wbc_formula_model_13")
                    if isinstance(keras_experts, Mapping)
                    else None
                ),
                f"/cells_analysis/{source_id}/"
                "expert_predictions/wbc_formula_model_13",
            ),
        )
        for brain_id, model_number, formula, pointer_prefix in formula_sources:
            evidence_id = (
                f"EVD-{analysis_token}-C{cell_number:06d}-{model_number:02d}"
            )
            pointer = (
                f"{pointer_prefix}{source_id}"
                if brain_id == "pytorch_brain"
                else pointer_prefix
            )
            if isinstance(formula, Mapping):
                # `probabilities` is present-but-null whenever the blast gate
                # excluded the cell: an ALL-like signal means the formula model
                # is never asked. A `.get(key, {})` default only covers a
                # missing key, so this used to raise and take the whole bundle
                # down — on precisely the Red cases the product exists to
                # surface.
                scores = formula.get("probabilities") or {}
                accepted = formula.get("accepted_class")
                predicted = formula.get("predicted_class")
                threshold = (
                    sources["pytorch"].get("thresholds", {}).get(
                        "wbc_formula_min_confidence", 0.5
                    )
                    if brain_id == "pytorch_brain"
                    else formula.get("minimum_confidence", 0.5)
                )
                # A cell held back by the blast gate is not a low-confidence
                # classification; recording it as one would tell a reviewer the
                # opposite of what happened.
                formula_status = str(formula.get("formula_status") or formula.get("state") or "")
                if accepted in WBC_CLASSES:
                    state = "completed"
                elif "excluded" in formula_status or formula.get(
                    "eligible_after_leukemia_gate"
                ) is False:
                    # `excluded` is the contract's own vocabulary for "the
                    # model was never asked", which is what a blast gate does.
                    state = "excluded"
                else:
                    state = "low_confidence"
                rows.append(
                    self._model_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[(brain_id, "wbc_formula")],
                        brain_id=brain_id,
                        expert_role="wbc_formula",
                        state=state,
                        score_kind="probability_distribution",
                        scores=scores,
                        scores_complete_distribution=bool(scores),
                        score_semantics=(
                            "Five-class WBC subtype probability distribution."
                        ),
                        predicted_label=predicted,
                        accepted_label=accepted,
                        thresholds={"minimum_confidence": threshold},
                        candidate=None,
                        decision=(
                            f"accepted:{accepted}"
                            if accepted in WBC_CLASSES
                            else "unclassified_low_confidence"
                        ),
                        eligible_for_downstream=(
                            formula.get("eligible_after_leukemia_gate")
                            if brain_id == "pytorch_brain"
                            else keras_leukemia.get(
                                "eligible_for_wbc_formula"
                            )
                            if isinstance(keras_leukemia, Mapping)
                            else None
                        ),
                        source_json_pointer=pointer,
                    )
                )
            else:
                rows.append(
                    self._unavailable_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[(brain_id, "wbc_formula")],
                        brain_id=brain_id,
                        expert_role="wbc_formula",
                        source_json_pointer=pointer,
                        warning=(
                            "PYTORCH_EXPERT_RESULT_MISSING"
                            if brain_id == "pytorch_brain"
                            else "KERAS_EXPERT_RESULT_MISSING"
                        ),
                    )
                )
        return rows

    def _platelet_evidence(
        self,
        *,
        source_id: str,
        cell_number: int,
        analysis_id: str,
        analysis_token: str,
        run_ids: Mapping[tuple[str, str], str],
        lookups: Mapping[str, Mapping[str, Mapping[str, Any]]],
        sources: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        pt_row = lookups["pt_platelets"].get(source_id)
        keras_cell = lookups["keras_cells"].get(source_id, {})
        keras_experts = (
            keras_cell.get("expert_predictions", {})
            if isinstance(keras_cell, Mapping)
            else {}
        )
        keras_row = (
            keras_experts.get("platelet_autoencoder_14")
            if isinstance(keras_experts, Mapping)
            else None
        )
        sources_by_brain = (
            (
                "pytorch_brain",
                6,
                pt_row,
                sources["pytorch"]
                .get("modules", {})
                .get("platelets", {})
                .get("anomaly_threshold"),
                "/modules/platelets/cells/",
            ),
            (
                "keras_brain",
                14,
                keras_row,
                (
                    keras_row.get("threshold")
                    if isinstance(keras_row, Mapping)
                    else None
                ),
                f"/cells_analysis/{source_id}/"
                "expert_predictions/platelet_autoencoder_14",
            ),
        )
        for brain_id, model_number, source_row, threshold, pointer_prefix in sources_by_brain:
            evidence_id = (
                f"EVD-{analysis_token}-C{cell_number:06d}-{model_number:02d}"
            )
            pointer = (
                f"{pointer_prefix}{source_id}"
                if brain_id == "pytorch_brain"
                else pointer_prefix
            )
            if isinstance(source_row, Mapping):
                score = source_row.get("reconstruction_mse")
                candidate = bool(
                    source_row.get(
                        "anomaly_candidate",
                        source_row.get("outlier", False),
                    )
                )
                rows.append(
                    self._model_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[(brain_id, "platelets")],
                        brain_id=brain_id,
                        expert_role="platelets",
                        state="completed",
                        score_kind="reconstruction_mse",
                        scores={"reconstruction_mse": score},
                        score_semantics=(
                            "Autoencoder reconstruction MSE; higher means more "
                            "outlying. MSE values are calibrated per model and "
                            "must not be averaged across brains."
                        ),
                        thresholds={"outlier_threshold": threshold},
                        candidate=candidate,
                        decision="outlier" if candidate else "not_outlier",
                        source_json_pointer=pointer,
                    )
                )
            else:
                rows.append(
                    self._unavailable_evidence(
                        evidence_id=evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[(brain_id, "platelets")],
                        brain_id=brain_id,
                        expert_role="platelets",
                        source_json_pointer=pointer,
                        warning=(
                            "PYTORCH_EXPERT_RESULT_MISSING"
                            if brain_id == "pytorch_brain"
                            else "KERAS_EXPERT_RESULT_MISSING"
                        ),
                    )
                )
        return rows

    def _build_cells(
        self,
        *,
        sources: Mapping[str, Any],
        image: np.ndarray,
        analysis_id: str,
        analysis_token: str,
        run_ids: Mapping[tuple[str, str], str],
        native_to_detection: Mapping[tuple[str, str], str],
        source_image_artifact_id: str,
    ) -> tuple[
        list[dict[str, Any]],
        dict[str, str],
        dict[str, str],
    ]:
        reconciliation = sources["twin"].get("detector_reconciliation") or {}
        matches_by_pt = {
            str(row["pytorch_cell_id"]): row
            for row in reconciliation.get("matches", [])
            if isinstance(row, Mapping)
        }
        conflicts_by_pt = {
            str(row["pytorch_cell_id"]): row
            for row in reconciliation.get("class_conflicts", [])
            if isinstance(row, Mapping)
        }
        pt_only_ids = {
            str(row["cell_id"])
            for row in reconciliation.get("pytorch_only", [])
            if isinstance(row, Mapping) and row.get("cell_id")
        }
        lookups = self._source_lookups(sources)
        twin_cells = [
            dict(row)
            for row in sources["twin"].get("cells_analysis", [])
            if isinstance(row, Mapping)
        ]
        twin_cells.sort(
            key=lambda row: (
                int(row.get("canonical_bbox_xyxy", [0, 0, 0, 0])[1]),
                int(row.get("canonical_bbox_xyxy", [0, 0, 0, 0])[0]),
                CLASS_INDEX.get(str(row.get("canonical_type")), 99),
                str(row.get("cell_id", "")),
            )
        )

        cells: list[dict[str, Any]] = []
        pytorch_to_global: dict[str, str] = {}
        twin_to_global: dict[str, str] = {}
        height, width = image.shape[:2]
        for cell_number, twin_cell in enumerate(twin_cells, start=1):
            source_id = str(twin_cell.get("cell_id", ""))
            class_name = str(twin_cell.get("canonical_type", ""))
            bbox = tuple(
                int(value) for value in twin_cell.get("canonical_bbox_xyxy", [])
            )
            if (
                not source_id
                or class_name not in CLASS_INDEX
                or len(bbox) != 4
            ):
                raise CaseBundleBuildError(
                    f"Malformed canonical Twin Brain cell at index {cell_number}"
                )
            x1, y1, x2, y2 = bbox
            if (
                x1 < 0
                or y1 < 0
                or x2 <= x1
                or y2 <= y1
                or x2 > width
                or y2 > height
            ):
                raise CaseBundleBuildError(
                    f"Canonical bbox is outside the source image: {source_id}"
                )
            crop = image[y1:y2, x1:x2].copy()
            pixel_hash = _pixel_tensor_sha256(crop)
            expected_pixel_hash = twin_cell.get("crop_sha256")
            if expected_pixel_hash != pixel_hash:
                raise CaseBundleBuildError(
                    f"Twin Brain crop hash mismatch for {source_id}"
                )

            is_keras_only = (
                twin_cell.get("detector_support") == "keras_native_only"
                or twin_cell.get("native_keras_cell_id") is not None
            )
            source_ids: dict[str, str] = {}
            if is_keras_only:
                native_keras_id = str(
                    twin_cell.get("native_keras_cell_id") or source_id
                )
                canonical_source = "keras"
                support = "keras_native_only"
                pt_detection_id = None
                keras_detection_id = native_to_detection.get(
                    ("keras_brain", native_keras_id)
                )
                match_iou = None
                source_ids["keras_native"] = native_keras_id
                source_ids["keras_expert_route"] = source_id
                routing = {
                    "canonical_crop_source": "keras_native_bbox",
                    "pytorch_expert_result_available": False,
                    "keras_expert_crop_source": "keras_native_bbox",
                    "same_bbox_for_experts": False,
                    "source_image_artifact_id": source_image_artifact_id,
                }
            else:
                canonical_source = "pytorch"
                source_ids["pytorch_native"] = source_id
                source_ids["keras_expert_route"] = source_id
                pt_detection_id = native_to_detection.get(
                    ("pytorch_brain", source_id)
                )
                match = matches_by_pt.get(source_id)
                conflict = conflicts_by_pt.get(source_id)
                if match is not None:
                    native_keras_id = str(match["keras_cell_id"])
                    source_ids["keras_native"] = native_keras_id
                    keras_detection_id = native_to_detection.get(
                        ("keras_brain", native_keras_id)
                    )
                    match_iou = float(match["iou"])
                    support = "dual_native_match"
                elif conflict is not None:
                    native_keras_id = str(conflict["keras_cell_id"])
                    source_ids["keras_native"] = native_keras_id
                    keras_detection_id = native_to_detection.get(
                        ("keras_brain", native_keras_id)
                    )
                    match_iou = float(conflict["iou"])
                    support = "native_class_conflict"
                elif source_id in pt_only_ids:
                    keras_detection_id = None
                    match_iou = None
                    support = (
                        "pytorch_native_only_keras_expert_on_pytorch_box"
                    )
                else:
                    raise CaseBundleBuildError(
                        f"Canonical PT cell is absent from detector reconciliation: "
                        f"{source_id}"
                    )
                routing = {
                    "canonical_crop_source": "pytorch_detector_bbox",
                    "pytorch_expert_crop_source": "pytorch_detector_bbox",
                    "keras_expert_crop_source": "pytorch_canonical_bbox",
                    "same_bbox_for_experts": True,
                    "keras_native_detector_support": (
                        "matched"
                        if support == "dual_native_match"
                        else "class_conflict"
                        if support == "native_class_conflict"
                        else "absent"
                    ),
                    "source_image_artifact_id": source_image_artifact_id,
                }

            cell_id = f"CELL-{analysis_token}-{cell_number:06d}"
            artifact_id = f"ART-{analysis_token}-CELL-{cell_number:06d}"
            relative_path = (
                f"artifacts/crops/cells/"
                f"{cell_number:06d}_{class_name.lower()}.png"
            )
            if self._staging_dir is None:
                raise CaseBundleBuildError("Builder staging directory is missing")
            _write_png(self._staging_dir / relative_path, crop)
            self._artifact(
                artifact_id=artifact_id,
                kind="cell_crop",
                relative_path=relative_path,
                media_type="image/png",
                parent_artifact_id=source_image_artifact_id,
                image=crop,
            )

            if class_name == "RBC":
                evidence = self._rbc_evidence(
                    source_id=source_id,
                    cell_number=cell_number,
                    analysis_id=analysis_id,
                    analysis_token=analysis_token,
                    run_ids=run_ids,
                    lookups=lookups,
                    sources=sources,
                )
            elif class_name == "WBC":
                evidence = self._wbc_evidence(
                    source_id=source_id,
                    cell_number=cell_number,
                    analysis_id=analysis_id,
                    analysis_token=analysis_token,
                    run_ids=run_ids,
                    lookups=lookups,
                    sources=sources,
                )
            else:
                evidence = self._platelet_evidence(
                    source_id=source_id,
                    cell_number=cell_number,
                    analysis_id=analysis_id,
                    analysis_token=analysis_token,
                    run_ids=run_ids,
                    lookups=lookups,
                    sources=sources,
                )

            reason_codes = sorted(
                {
                    str(code)
                    for code in twin_cell.get("disagreement_codes", [])
                    if code
                }
            )
            if support != "dual_native_match":
                reason_codes.append(
                    {
                        "keras_native_only": "TB_KERAS_NATIVE_ONLY",
                        "native_class_conflict": "TB_DETECTOR_CLASS_CONFLICT",
                        "pytorch_native_only_keras_expert_on_pytorch_box": (
                            "TB_PYTORCH_NATIVE_ONLY"
                        ),
                    }[support]
                )
                reason_codes = sorted(set(reason_codes))
            technical_warnings = sorted(
                {
                    warning
                    for item in evidence
                    for warning in item.get("technical_warnings", [])
                }
            )
            reference = _reference_similarity(twin_cell, sources["twin"])
            fused_status = str(twin_cell.get("fused_cell_status", "Yellow"))
            if fused_status not in {"Green", "Yellow", "Red"}:
                raise CaseBundleBuildError(
                    f"Invalid fused cell status for {source_id}: {fused_status}"
                )
            cells.append(
                {
                    "cell_id": cell_id,
                    "display_id": f"#{cell_number:03d}",
                    "analysis_id": analysis_id,
                    "source_cell_ids": source_ids,
                    "canonical_type": class_name,
                    "canonical_bbox_xyxy": bbox,
                    "canonical_bbox_source": canonical_source,
                    "crop_artifact_id": artifact_id,
                    "canonical_pixel_tensor_sha256": pixel_hash,
                    "detector_evidence": {
                        "pytorch_detection_id": pt_detection_id,
                        "keras_detection_id": keras_detection_id,
                        "match_iou": match_iou,
                        "support": support,
                    },
                    "routing_provenance": routing,
                    "expert_assessments": evidence,
                    "related_patch_ids": [],
                    "fused_cell_status": fused_status,
                    "review_required": (
                        fused_status != "Green"
                        or support != "dual_native_match"
                        or bool(reference and reference.get("unknown_object"))
                        or bool(reference and reference.get("second_opinion_differs"))
                    ),
                    "reason_codes": reason_codes,
                    "technical_warnings": technical_warnings,
                    "reference_similarity": reference,
                }
            )
            twin_to_global[source_id] = cell_id
            if not is_keras_only:
                pytorch_to_global[source_id] = cell_id
        return cells, pytorch_to_global, twin_to_global

    def _build_patches(
        self,
        *,
        sources: Mapping[str, Any],
        image: np.ndarray,
        analysis_id: str,
        analysis_token: str,
        run_ids: Mapping[tuple[str, str], str],
        source_image_artifact_id: str,
        cells: list[dict[str, Any]],
        pytorch_to_global: Mapping[str, str],
    ) -> list[dict[str, Any]]:
        pt_patches = [
            row
            for row in (
                sources["pytorch"]
                .get("modules", {})
                .get("anemia_patches", {})
                .get("patches", [])
            )
            if isinstance(row, Mapping)
        ]
        keras_patches = [
            row
            for row in (
                sources["keras"]
                .get("summary", {})
                .get("anemia_patches", {})
                .get("patches", [])
            )
            if isinstance(row, Mapping)
        ]
        pt_by_bbox = {
            _bbox_key(row): row for row in pt_patches if _bbox_key(row) is not None
        }
        keras_by_bbox = {
            _bbox_key(row): row
            for row in keras_patches
            if _bbox_key(row) is not None
        }
        consensus_by_bbox = {
            _bbox_key(row): row
            for row in sources["twin"].get("patches_analysis", [])
            if isinstance(row, Mapping) and _bbox_key(row) is not None
        }
        if set(consensus_by_bbox) != set(pt_by_bbox) | set(keras_by_bbox):
            raise CaseBundleBuildError(
                "Twin Brain anemia patch union does not match source reports"
            )

        cells_by_id = {row["cell_id"]: row for row in cells}
        height, width = image.shape[:2]
        patches: list[dict[str, Any]] = []
        for patch_number, bbox in enumerate(sorted(consensus_by_bbox), start=1):
            x1, y1, x2, y2 = bbox
            if (
                x1 < 0
                or y1 < 0
                or x2 <= x1
                or y2 <= y1
                or x2 > width
                or y2 > height
            ):
                raise CaseBundleBuildError(
                    f"Anemia patch bbox is outside the source image: {bbox}"
                )
            consensus = consensus_by_bbox[bbox]
            crop = image[y1:y2, x1:x2].copy()
            pixel_hash = _pixel_tensor_sha256(crop)
            if consensus.get("crop_sha256") != pixel_hash:
                raise CaseBundleBuildError(
                    f"Twin Brain anemia patch hash mismatch: {bbox}"
                )
            patch_id = f"PATCH-{analysis_token}-{patch_number:06d}"
            artifact_id = f"ART-{analysis_token}-PATCH-{patch_number:06d}"
            relative_path = (
                f"artifacts/crops/anemia_patches/{patch_number:06d}.png"
            )
            if self._staging_dir is None:
                raise CaseBundleBuildError("Builder staging directory is missing")
            _write_png(self._staging_dir / relative_path, crop)
            self._artifact(
                artifact_id=artifact_id,
                kind="anemia_patch",
                relative_path=relative_path,
                media_type="image/png",
                parent_artifact_id=source_image_artifact_id,
                image=crop,
            )

            pt_patch = pt_by_bbox.get(bbox)
            keras_patch = keras_by_bbox.get(bbox)
            source_rbc_ids: set[str] = set()
            if isinstance(pt_patch, Mapping):
                source_rbc_ids.update(
                    str(value)
                    for value in pt_patch.get("rbc_detection_ids", [])
                )
            if isinstance(keras_patch, Mapping):
                source_rbc_ids.update(
                    str(value) for value in keras_patch.get("rbc_cell_ids", [])
                )
            related_cell_ids = sorted(
                {
                    pytorch_to_global[source_id]
                    for source_id in source_rbc_ids
                    if source_id in pytorch_to_global
                }
            )
            for cell_id in related_cell_ids:
                cells_by_id[cell_id]["related_patch_ids"].append(patch_id)

            evidence: list[dict[str, Any]] = []
            pt_evidence_id = (
                f"EVD-{analysis_token}-P{patch_number:06d}-03"
            )
            if isinstance(pt_patch, Mapping):
                probability = float(pt_patch["anemic_probability"])
                candidate = bool(pt_patch.get("anemic_candidate"))
                threshold = float(
                    sources["pytorch"].get("thresholds", {}).get(
                        "anemia_patch_probability", 0.5
                    )
                )
                evidence.append(
                    self._model_evidence(
                        evidence_id=pt_evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("pytorch_brain", "anemia")],
                        brain_id="pytorch_brain",
                        expert_role="anemia",
                        state="completed",
                        score_kind="positive_class_probability",
                        scores={"Anemic": probability},
                        score_semantics=(
                            "PyTorch P(Anemic) on the exact 128x128 grid patch; "
                            "the complementary score was not serialized."
                        ),
                        predicted_label=pt_patch.get("predicted_class"),
                        positive_class="Anemic",
                        thresholds={"candidate_threshold": threshold},
                        candidate=candidate,
                        decision="candidate" if candidate else "not_candidate",
                        source_json_pointer=(
                            "/modules/anemia_patches/patches/"
                            f"{pt_patch.get('patch_id')}"
                        ),
                    )
                )
            else:
                evidence.append(
                    self._unavailable_evidence(
                        evidence_id=pt_evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("pytorch_brain", "anemia")],
                        brain_id="pytorch_brain",
                        expert_role="anemia",
                        source_json_pointer=(
                            f"/modules/anemia_patches/patches/bbox_{bbox}"
                        ),
                        warning="PYTORCH_ANEMIA_PATCH_RESULT_MISSING",
                    )
                )

            keras_evidence_id = (
                f"EVD-{analysis_token}-P{patch_number:06d}-11"
            )
            keras_prediction = (
                keras_patch.get("prediction")
                if isinstance(keras_patch, Mapping)
                else None
            )
            if isinstance(keras_prediction, Mapping):
                candidate = bool(keras_prediction.get("candidate"))
                threshold = float(keras_prediction.get("threshold", 0.5))
                evidence.append(
                    self._model_evidence(
                        evidence_id=keras_evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("keras_brain", "anemia")],
                        brain_id="keras_brain",
                        expert_role="anemia",
                        state="completed",
                        score_kind="probability_distribution",
                        scores=keras_prediction.get("probabilities") or {},
                        scores_complete_distribution=bool(keras_prediction.get("probabilities")),
                        score_semantics=(
                            "Keras binary anemia probability distribution on "
                            "the exact 128x128 grid patch."
                        ),
                        predicted_label=keras_prediction.get("predicted_class"),
                        positive_class="Anemic",
                        thresholds={"candidate_threshold": threshold},
                        candidate=candidate,
                        decision="candidate" if candidate else "not_candidate",
                        source_json_pointer=(
                            "/summary/anemia_patches/patches/"
                            f"{keras_patch.get('patch_id')}"
                        ),
                    )
                )
            else:
                evidence.append(
                    self._unavailable_evidence(
                        evidence_id=keras_evidence_id,
                        analysis_id=analysis_id,
                        model_run_id=run_ids[("keras_brain", "anemia")],
                        brain_id="keras_brain",
                        expert_role="anemia",
                        source_json_pointer=(
                            f"/summary/anemia_patches/patches/bbox_{bbox}"
                        ),
                        warning="KERAS_ANEMIA_PATCH_RESULT_MISSING",
                    )
                )

            disagreement_codes = sorted(
                {
                    str(code)
                    for code in consensus.get("disagreement_codes", [])
                    if code
                }
            )
            safety_union = bool(consensus.get("safety_union_candidate"))
            patches.append(
                {
                    "patch_id": patch_id,
                    "display_id": f"P#{patch_number:03d}",
                    "analysis_id": analysis_id,
                    "bbox_xyxy": bbox,
                    "crop_artifact_id": artifact_id,
                    "canonical_pixel_tensor_sha256": pixel_hash,
                    "related_cell_ids": related_cell_ids,
                    "expert_assessments": evidence,
                    "safety_union_candidate": safety_union,
                    "fused_status": (
                        "Yellow"
                        if safety_union or disagreement_codes
                        else "Green"
                    ),
                    "review_required": bool(
                        safety_union or disagreement_codes
                    ),
                    "disagreement_codes": disagreement_codes,
                }
            )
        for cell in cells:
            cell["related_patch_ids"] = sorted(
                set(cell["related_patch_ids"])
            )
        return patches

    def _build_annotated_artifact(
        self,
        *,
        image: np.ndarray,
        cells: Sequence[Mapping[str, Any]],
        source_image_artifact_id: str,
    ) -> str:
        annotated = image.copy()
        colors = {
            "Green": (42, 155, 48),
            "Yellow": (0, 190, 255),
            "Red": (30, 30, 225),
        }
        for cell in cells:
            x1, y1, x2, y2 = (
                int(value) for value in cell["canonical_bbox_xyxy"]
            )
            color = colors[str(cell["fused_cell_status"])]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = str(cell["display_id"])
            (label_width, label_height), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                1,
            )
            label_y1 = max(0, y1 - label_height - baseline - 4)
            label_x2 = min(annotated.shape[1], x1 + label_width + 6)
            cv2.rectangle(
                annotated,
                (x1, label_y1),
                (label_x2, y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 3, max(label_height + 1, y1 - baseline - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        if self._staging_dir is None:
            raise CaseBundleBuildError("Builder staging directory is missing")
        relative_path = "artifacts/images/canonical_annotated.png"
        _write_png(self._staging_dir / relative_path, annotated)
        artifact_id = "ART-ANNOTATED-CANONICAL"
        self._artifact(
            artifact_id=artifact_id,
            kind="annotated_image",
            relative_path=relative_path,
            media_type="image/png",
            parent_artifact_id=source_image_artifact_id,
            image=annotated,
        )
        return artifact_id

    @staticmethod
    def _evidence_refs_for_module(
        *,
        module: str | None,
        brain_id: str | None,
        cells: Sequence[Mapping[str, Any]],
        patches: Sequence[Mapping[str, Any]],
        fallback_artifact_id: str,
    ) -> list[str]:
        normalized = str(module or "").lower()
        roles: set[str]
        if "sickle" in normalized:
            roles = {"sickle"}
        elif "oval" in normalized:
            roles = {"oval"}
        elif "rbc" in normalized:
            roles = {"sickle", "oval"}
        elif "anemia" in normalized:
            roles = {"anemia"}
        elif "formula" in normalized:
            roles = {"wbc_formula"}
        elif "leuk" in normalized or "blast" in normalized:
            roles = {"leukemia"}
        elif "platelet" in normalized:
            roles = {"platelets"}
        else:
            roles = set()

        candidates: list[str] = []
        source_rows: list[Mapping[str, Any]] = list(cells) + list(patches)
        for row in source_rows:
            for evidence in row.get("expert_assessments", []):
                if roles and evidence.get("expert_role") not in roles:
                    continue
                if brain_id and evidence.get("brain_id") != brain_id:
                    continue
                if evidence.get("candidate") is True:
                    candidates.append(str(evidence["evidence_id"]))
        if not candidates and roles:
            for row in source_rows:
                for evidence in row.get("expert_assessments", []):
                    if evidence.get("expert_role") not in roles:
                        continue
                    if brain_id and evidence.get("brain_id") != brain_id:
                        continue
                    candidates.append(str(evidence["evidence_id"]))
        return list(dict.fromkeys(candidates[:100] + [fallback_artifact_id]))

    def _brain_reasons(
        self,
        *,
        rows: Sequence[Mapping[str, Any]],
        prefix: str,
        source: str,
        brain_id: str,
        cells: Sequence[Mapping[str, Any]],
        patches: Sequence[Mapping[str, Any]],
        report_artifact_id: str,
        analysis_token: str,
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for index, row in enumerate(rows, start=1):
            raw_severity = str(row.get("severity", "")).lower()
            severity = (
                "critical"
                if raw_severity in {"red", "critical"}
                else "warning"
                if raw_severity in {"yellow", "warning"}
                else "info"
            )
            effect = (
                "Red"
                if severity == "critical"
                else "Yellow"
                if severity == "warning"
                else None
            )
            module = str(row.get("module") or row.get("scope") or "case")
            message = str(
                row.get("message_ru")
                or row.get("message")
                or row.get("code")
                or "Model reason"
            )
            result.append(
                {
                    "reason_id": (
                        f"RSN-{analysis_token}-{prefix}-{index:04d}"
                    ),
                    "code": str(row.get("code") or "UNSPECIFIED_REASON"),
                    "severity": severity,
                    "workflow_effect": effect,
                    "source": source,
                    "module": module,
                    "message": message,
                    "evidence_refs": self._evidence_refs_for_module(
                        module=module,
                        brain_id=brain_id,
                        cells=cells,
                        patches=patches,
                        fallback_artifact_id=report_artifact_id,
                    ),
                }
            )
        return result

    def _build_supervisor_summary(
        self,
        *,
        sources: Mapping[str, Any],
        analysis_id: str,
        analysis_token: str,
        cells: Sequence[Mapping[str, Any]],
        patches: Sequence[Mapping[str, Any]],
        artifact_refs: Mapping[str, str],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        twin = sources["twin"]
        pytorch = sources["pytorch"]
        keras = sources["keras"]
        pt_reasons = self._brain_reasons(
            rows=[
                row
                for row in pytorch.get("verdict", {}).get("all_reasons", [])
                if isinstance(row, Mapping)
            ],
            prefix="PT",
            source="pytorch_supervisor",
            brain_id="pytorch_brain",
            cells=cells,
            patches=patches,
            report_artifact_id=artifact_refs["pytorch_report"],
            analysis_token=analysis_token,
        )
        keras_reasons = self._brain_reasons(
            rows=[
                row
                for row in keras.get("summary", {}).get("reasons", [])
                if isinstance(row, Mapping)
            ],
            prefix="KR",
            source="keras_supervisor",
            brain_id="keras_brain",
            cells=cells,
            patches=patches,
            report_artifact_id=artifact_refs["keras_report"],
            analysis_token=analysis_token,
        )
        pt_status = str(
            pytorch.get("verdict", {}).get("status", {}).get("code")
            or twin["brain_runs"]["pytorch"]["status"]
        )
        keras_status = str(
            keras.get("summary", {}).get("status")
            or twin["brain_runs"]["keras"]["status"]
        )
        pt_detected = Counter(
            str(row["class_name"])
            for row in pytorch.get("detector", {}).get("cells", [])
            if isinstance(row, Mapping) and row.get("class_name")
        )
        keras_detected = keras.get("summary", {}).get("detected_cells", {})
        pt_formula = (
            pytorch.get("modules", {}).get("wbc_formula", {})
        )
        pt_adequacy = {
            "rbc": int(pt_detected.get("RBC", 0)) > 0,
            "wbc": int(pt_detected.get("WBC", 0)) > 0,
            "wbc_formula": bool(pt_formula.get("adequate_cell_count")),
            "platelets": int(pt_detected.get("Platelets", 0)) >= 3,
            "anemia_patches": bool(
                pytorch.get("modules", {})
                .get("anemia_patches", {})
                .get("selected_patch_count", 0)
            ),
        }
        return (
            {
                "analysis_id": analysis_id,
                "decision_authority": "twin_brain_consensus",
                "pytorch": {
                    "brain_id": "pytorch_brain",
                    "state": twin["brain_runs"]["pytorch"]["state"],
                    "provisional_status": pt_status,
                    "standalone_status_is_final": False,
                    "source_report_artifact_id": artifact_refs[
                        "pytorch_report"
                    ],
                    "source_report_sha256": twin["brain_runs"]["pytorch"][
                        "report_sha256"
                    ],
                    "analysis_fingerprint_sha256": twin["brain_runs"][
                        "pytorch"
                    ]["analysis_fingerprint_sha256"],
                    "detected_counts": {
                        name: int(pt_detected.get(name, 0))
                        for name in CLASS_INDEX
                    },
                    "adequacy": pt_adequacy,
                    "reasons": pt_reasons,
                },
                "keras": {
                    "brain_id": "keras_brain",
                    "state": twin["brain_runs"]["keras"]["state"],
                    "provisional_status": keras_status,
                    "standalone_status_is_final": False,
                    "source_report_artifact_id": artifact_refs["keras_report"],
                    "source_report_sha256": twin["brain_runs"]["keras"][
                        "report_sha256"
                    ],
                    "analysis_fingerprint_sha256": twin["brain_runs"]["keras"][
                        "analysis_fingerprint_sha256"
                    ],
                    "detected_counts": {
                        name: int(keras_detected.get(name, 0))
                        for name in CLASS_INDEX
                    },
                    "adequacy": {
                        str(key): bool(value)
                        for key, value in (
                            keras.get("summary", {})
                            .get("adequacy", {})
                            .items()
                        )
                    },
                    "reasons": keras_reasons,
                },
            },
            pt_reasons,
            keras_reasons,
        )

    def _build_consensus_reasons(
        self,
        *,
        sources: Mapping[str, Any],
        analysis_token: str,
        cells: Sequence[Mapping[str, Any]],
        patches: Sequence[Mapping[str, Any]],
        detections: Sequence[Mapping[str, Any]],
        twin_to_global: Mapping[str, str],
        artifact_refs: Mapping[str, str],
        supervisor_reasons: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        reasons: list[dict[str, Any]] = []
        for index, row in enumerate(
            [
                value
                for value in sources["twin"].get("disagreements", [])
                if isinstance(value, Mapping)
            ],
            start=1,
        ):
            code = str(row.get("code") or "TB_UNSPECIFIED_DIFFERENCE")
            severity = (
                "critical"
                if str(row.get("severity")).lower() == "critical"
                else "warning"
            )
            refs: list[str] = []
            source_cell_id = row.get("cell_id")
            if source_cell_id and str(source_cell_id) in twin_to_global:
                refs.append(twin_to_global[str(source_cell_id)])
            if row.get("scope") == "detector":
                refs.extend(
                    str(detection["detection_id"])
                    for detection in detections
                )
            if "ANEMIA_PATCH" in code:
                refs.extend(
                    str(patch["patch_id"])
                    for patch in patches
                    if patch.get("disagreement_codes")
                )
            if row.get("scope") == "wbc_formula":
                refs.extend(
                    str(cell["cell_id"])
                    for cell in cells
                    if cell.get("canonical_type") == "WBC"
                )
            refs.append(artifact_refs["twin_report"])
            message = str(row.get("message") or code)
            if message == code:
                technical_details = {
                    str(key): value
                    for key, value in row.items()
                    if key not in {"code", "severity", "scope", "cell_id"}
                }
                if technical_details:
                    message = (
                        f"{code}: "
                        + json.dumps(
                            _clean_json(technical_details),
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
            reasons.append(
                {
                    "reason_id": (
                        f"RSN-{analysis_token}-TB-{index:04d}"
                    ),
                    "code": code,
                    "severity": severity,
                    "workflow_effect": (
                        "Red" if severity == "critical" else "Yellow"
                    ),
                    "source": "consensus",
                    "module": str(row.get("scope") or "case"),
                    "message": message,
                    "evidence_refs": list(dict.fromkeys(refs)),
                }
            )

        start = len(reasons)
        for offset, source_reason in enumerate(supervisor_reasons, start=1):
            copied = dict(source_reason)
            copied["reason_id"] = (
                f"RSN-{analysis_token}-CF-{start + offset:04d}"
            )
            reasons.append(copied)
        return reasons

    def _build_wbc_formula(
        self,
        sources: Mapping[str, Any],
    ) -> dict[str, Any]:
        formula = (
            sources["twin"].get("module_consensus", {}).get("wbc_formula", {})
        )
        denominator = int(formula.get("strict_consensus_denominator", 0))
        counts = {
            name: int(formula.get("class_counts", {}).get(name, 0))
            for name in WBC_CLASSES
        }
        if denominator:
            percentages = {
                name: float(
                    formula.get("class_percentages", {}).get(
                        name,
                        100.0 * counts[name] / denominator,
                    )
                )
                for name in WBC_CLASSES
            }
            total = sum(percentages.values())
            if total and not math.isclose(total, 100.0, abs_tol=1e-8):
                percentages = {
                    name: value * 100.0 / total
                    for name, value in percentages.items()
                }
        else:
            percentages = {name: None for name in WBC_CLASSES}
        return {
            "classes": list(WBC_CLASSES),
            "denominator": denominator,
            "class_counts": counts,
            "class_percentages": percentages,
            "excluded_all_like_count": int(
                formula.get("all_like_safety_union_excluded_count", 0)
            ),
            "unresolved_disagreement_count": int(
                formula.get("unresolved_disagreement_count", 0)
            ),
            "adequate": bool(formula.get("adequate")),
        }

    def _build_quality_summary(
        self,
        *,
        sources: Mapping[str, Any],
        analysis_id: str,
        cells: Sequence[Mapping[str, Any]],
        detections: Sequence[Mapping[str, Any]],
        artifact_refs: Mapping[str, str],
    ) -> dict[str, Any]:
        twin = sources["twin"]
        reconciliation = twin.get("detector_reconciliation") or {}
        detector_adequacy = (
            "adequate"
            if reconciliation.get("adequacy") == "adequate"
            else "limited"
        )
        formula = self._build_wbc_formula(sources)
        formula_adequacy = "adequate" if formula["adequate"] else "insufficient"
        pytorch_modules = sources["pytorch"].get("modules", {})
        pt_unreadable = sum(
            int(value or 0)
            for value in (
                pytorch_modules.get("rbc_shape", {}).get(
                    "detected_but_unreadable_crop_count", 0
                ),
                pytorch_modules.get("wbc_leukemia", {}).get(
                    "detected_but_unreadable_crop_count", 0
                ),
                pytorch_modules.get("platelets", {}).get(
                    "unreadable_crop_count", 0
                ),
            )
        )
        keras_unreadable = sum(
            1
            for row in sources["keras"].get("cells_analysis", [])
            if isinstance(row, Mapping)
            and row.get("crop", {}).get("readable") is False
        )
        unreadable = max(pt_unreadable, keras_unreadable)
        counts = Counter(str(cell["canonical_type"]) for cell in cells)
        warnings: list[dict[str, Any]] = []
        if detector_adequacy != "adequate":
            warnings.append(
                {
                    "code": "DETECTOR_PARITY_LIMITED",
                    "severity": "warning",
                    "message": (
                        "PyTorch and Keras native detector observations are "
                        "not fully concordant; manual review is required."
                    ),
                    "observed": reconciliation.get(
                        "matched_same_class_count", 0
                    ),
                    "required": max(
                        int(reconciliation.get("pytorch_detection_count", 0)),
                        int(reconciliation.get("keras_detection_count", 0)),
                    ),
                    "evidence_refs": [
                        str(row["detection_id"]) for row in detections
                    ][:100]
                    or [artifact_refs["twin_report"]],
                }
            )
        if formula_adequacy != "adequate":
            minimum = (
                sources["twin"]
                .get("governance", {})
                .get("consensus_config", {})
                .get(
                    "minimum_consensus_formula_cells",
                    asdict(TwinBrainConfig())[
                        "minimum_consensus_formula_cells"
                    ],
                )
            )
            warnings.append(
                {
                    "code": "INSUFFICIENT_WBC_FORMULA_DENOMINATOR",
                    "severity": "warning",
                    "message": (
                        "Too few WBC received the same accepted subtype from "
                        "both brains for an adequate strict formula."
                    ),
                    "observed": formula["denominator"],
                    "required": int(minimum),
                    "evidence_refs": [
                        str(cell["cell_id"])
                        for cell in cells
                        if cell["canonical_type"] == "WBC"
                    ]
                    or [artifact_refs["twin_report"]],
                }
            )
        if unreadable:
            warnings.append(
                {
                    "code": "UNREADABLE_CELL_CROPS",
                    "severity": "warning",
                    "message": "At least one routed cell crop was unreadable.",
                    "observed": unreadable,
                    "required": 0,
                    "evidence_refs": [artifact_refs["twin_report"]],
                }
            )
        warnings.append(
            {
                "code": "DEDICATED_IMAGE_QUALITY_MODEL_NOT_AVAILABLE",
                "severity": "info",
                "message": (
                    "Focus, stain and exposure were not independently scored "
                    "by a dedicated quality model in this analysis cycle."
                ),
                "observed": "not_available",
                "required": "manual_check",
                "evidence_refs": [artifact_refs["source_image"]],
            }
        )
        limited = bool(
            detector_adequacy != "adequate"
            or formula_adequacy != "adequate"
            or unreadable
            or twin.get("fusion", {}).get("decision_quality") != "full"
        )
        return {
            "analysis_id": analysis_id,
            "overall_quality": "limited" if limited else "unknown",
            "input_readable": True,
            "analysis_completeness": "complete",
            "detector_adequacy": detector_adequacy,
            "formula_adequacy": formula_adequacy,
            "cell_counts": {
                "total": len(cells),
                "RBC": int(counts.get("RBC", 0)),
                "WBC": int(counts.get("WBC", 0)),
                "Platelets": int(counts.get("Platelets", 0)),
            },
            "unreadable_crop_count": unreadable,
            "warnings": warnings,
            "focus_assessment_available": False,
            "stain_assessment_available": False,
            "exposure_assessment_available": False,
        }

    def _build_clinical_context(
        self,
        *,
        analysis_token: str,
    ) -> dict[str, Any]:
        definitions = (
            ("hb", "HB", self.config.hb, "g/L"),
            ("mcv", "MCV", self.config.mcv, "fL"),
            ("mch", "MCH", self.config.mch, "pg"),
            ("wbc", "WBC", self.config.wbc, "10^9/L"),
            ("plt", "PLT", self.config.plt, "10^9/L"),
        )
        cbc: dict[str, Any] = {}
        observations: list[dict[str, Any]] = []
        for field_name, code, value, unit in definitions:
            if value is None:
                cbc[field_name] = None
                continue
            observation = {
                "observation_id": f"OBS-{analysis_token}-{code}",
                "code": code,
                "value": float(value),
                "unit": unit,
                "observed_at": (
                    self.config.acquisition_time.isoformat()
                    if self.config.acquisition_time is not None
                    else None
                ),
                "source_type": "manual",
                "source_ref": None,
                "reference_range": None,
                "supersedes_observation_id": None,
            }
            cbc[field_name] = observation
            observations.append(observation)
        supplied = len(observations)
        return {
            "cbc": cbc,
            "cbc_observations": observations,
            "history_case_ids": [],
            "context_status": (
                "not_provided"
                if supplied == 0
                else "provided"
                if supplied == len(definitions)
                else "partial"
            ),
        }

    def _build_consensus_summary(
        self,
        *,
        sources: Mapping[str, Any],
        analysis_id: str,
        artifact_refs: Mapping[str, str],
        reasons: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        twin = sources["twin"]
        fusion = twin["fusion"]
        consensus_config = (
            twin.get("governance", {}).get("consensus_config")
            or twin.get("consensus_config")
            or asdict(TwinBrainConfig())
        )
        # Which version of the rules produced this status. Older reports have
        # none, and the bundle then says nothing rather than guessing.
        rules = twin.get("governance", {}).get("consensus_rules") or twin.get("consensus_rules")
        if rules:
            consensus_config = {
                **consensus_config,
                "rules_version": rules.get("version"),
                "rules_source_sha256": rules.get("source_sha256"),
            }
        return {
            "analysis_id": analysis_id,
            "source_schema": "twin_brain_report/2.0.0",
            "source_report_artifact_id": artifact_refs["twin_report"],
            "source_report_sha256": sha256_file(Path(sources["twin_path"])),
            "analysis_fingerprint_sha256": twin[
                "analysis_fingerprint_sha256"
            ],
            "status": fusion["status"],
            "decision_quality": fusion["decision_quality"],
            "technical_agreement": fusion["technical_agreement"],
            "manual_review_required": bool(
                fusion["manual_review_required"]
            ),
            "fusion_rule": "safety_union_maximum_severity_no_veto",
            "probabilities_averaged": False,
            "platelet_mse_directly_compared": False,
            "immutable_by_llm": True,
            "both_brains_completed": bool(
                fusion["both_brains_completed"]
            ),
            "degraded_consensus": bool(fusion["degraded_consensus"]),
            "consensus_configuration": _clean_json(consensus_config),
            "wbc_formula": self._build_wbc_formula(sources),
            "module_summaries": _clean_json(
                twin.get("module_consensus", {})
            ),
            "detector_reconciliation": _clean_json(
                twin.get("detector_reconciliation")
            ),
            "reasons": list(reasons),
            "technical_differences": _clean_json(
                twin.get("disagreements", [])
            ),
        }

    def _build_audit_log(
        self,
        *,
        analysis_id: str,
        bundle_id: str,
        source_image_sha256: str,
        twin_report_sha256: str,
        model_registry_sha256: str,
        cell_count: int,
        patch_count: int,
        final_status: str,
    ) -> list[dict[str, Any]]:
        events: list[Any] = []
        actions = (
            (
                "CASE_CREATED",
                [self.case_id, self.sample_id],
                {
                    "bundle_id": bundle_id,
                    "revision": self.config.bundle_revision,
                    "research_only": True,
                },
            ),
            (
                "INPUT_REGISTERED",
                ["ART-SOURCE-IMAGE"],
                {
                    "image_sha256": source_image_sha256,
                    "microscope_id": self.microscope_id,
                },
            ),
            (
                "TWIN_BRAIN_REPORT_VERIFIED",
                ["ART-REPORT-TWIN"],
                {
                    "analysis_id": analysis_id,
                    "twin_report_sha256": twin_report_sha256,
                    "model_registry_sha256": model_registry_sha256,
                },
            ),
            (
                "EVIDENCE_MATERIALIZED",
                [analysis_id],
                {
                    "cell_count": cell_count,
                    "anemia_patch_count": patch_count,
                    "crop_encoding": "lossless_png",
                },
            ),
            (
                "CONSENSUS_RECORDED",
                [analysis_id],
                {
                    "status": final_status,
                    "llm_may_change_status": False,
                    "probabilities_averaged": False,
                },
            ),
            (
                "CASE_BUNDLE_SEAL_REQUESTED",
                [bundle_id],
                {
                    "canonicalization": "json_sort_keys_utf8_v1",
                    "hash_algorithm": "SHA-256",
                },
            ),
        )
        for offset, (action, target_refs, details) in enumerate(actions):
            event = append_audit_event(
                events,
                timestamp=self._build_time + timedelta(microseconds=offset),
                actor=self.created_by,
                action=action,
                target_refs=target_refs,
                details=details,
            )
            events.append(event)
        return [event.model_dump(mode="json") for event in events]

    def build(self) -> CaseBundleBuildResult:
        """Build, validate, seal and atomically publish one immutable revision."""

        if self.artifacts or self._staging_dir is not None:
            raise CaseBundleBuildError(
                "CaseBundleBuilder instances are single-use"
            )
        sources = self._load_sources()
        image = _decode_image(Path(sources["input_path"]))
        height, width = image.shape[:2]
        pt_input = sources["pytorch"].get("input", {})
        if (
            int(pt_input.get("width_px", -1)) != width
            or int(pt_input.get("height_px", -1)) != height
        ):
            raise CaseBundleBuildError(
                "Decoded source geometry differs from PyTorch report"
            )

        twin_report_sha = sha256_file(Path(sources["twin_path"]))
        analysis_token = twin_report_sha[:12].upper()
        analysis_id = f"AN-{analysis_token}"
        bundle_id = (
            f"CB-{analysis_token}-R{self.config.bundle_revision:04d}"
        )
        output_root = self.config.output_root.expanduser().resolve()
        final_dir = (
            output_root
            / self.case_id
            / f"revision_{self.config.bundle_revision:04d}"
        )
        if final_dir.exists():
            raise CaseBundleBuildError(
                f"Immutable Case Bundle revision already exists: {final_dir}"
            )
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = final_dir.parent / (
            f".{final_dir.name}.staging-{uuid.uuid4().hex}"
        )
        staging_dir.mkdir(parents=False, exist_ok=False)
        self._staging_dir = staging_dir

        try:
            artifact_refs = self._materialize_source_artifacts(
                sources,
                image,
            )
            model_runs, run_ids = self._build_model_runs(
                sources=sources,
                analysis_id=analysis_id,
                analysis_token=analysis_token,
                artifact_refs=artifact_refs,
            )
            detections, native_to_detection = self._build_detections(
                sources=sources,
                analysis_id=analysis_id,
                analysis_token=analysis_token,
                run_ids=run_ids,
            )
            cells, pytorch_to_global, twin_to_global = self._build_cells(
                sources=sources,
                image=image,
                analysis_id=analysis_id,
                analysis_token=analysis_token,
                run_ids=run_ids,
                native_to_detection=native_to_detection,
                source_image_artifact_id=artifact_refs["source_image"],
            )
            patches = self._build_patches(
                sources=sources,
                image=image,
                analysis_id=analysis_id,
                analysis_token=analysis_token,
                run_ids=run_ids,
                source_image_artifact_id=artifact_refs["source_image"],
                cells=cells,
                pytorch_to_global=pytorch_to_global,
            )
            annotated_artifact_id = self._build_annotated_artifact(
                image=image,
                cells=cells,
                source_image_artifact_id=artifact_refs["source_image"],
            )
            (
                supervisor_summary,
                pt_reasons,
                keras_reasons,
            ) = self._build_supervisor_summary(
                sources=sources,
                analysis_id=analysis_id,
                analysis_token=analysis_token,
                cells=cells,
                patches=patches,
                artifact_refs=artifact_refs,
            )
            consensus_reasons = self._build_consensus_reasons(
                sources=sources,
                analysis_token=analysis_token,
                cells=cells,
                patches=patches,
                detections=detections,
                twin_to_global=twin_to_global,
                artifact_refs=artifact_refs,
                supervisor_reasons=pt_reasons + keras_reasons,
            )
            consensus_summary = self._build_consensus_summary(
                sources=sources,
                analysis_id=analysis_id,
                artifact_refs=artifact_refs,
                reasons=consensus_reasons,
            )
            quality_summary = self._build_quality_summary(
                sources=sources,
                analysis_id=analysis_id,
                cells=cells,
                detections=detections,
                artifact_refs=artifact_refs,
            )
            created_at = _as_datetime(
                sources["twin"]["metadata"]["created_at_utc"],
                "Twin Brain created_at",
            )
            final_status = str(consensus_summary["status"])
            lifecycle_status = (
                "awaiting_human_review"
                if consensus_summary["manual_review_required"]
                else "consensus_complete"
            )
            source_artifact = next(
                artifact
                for artifact in self.artifacts
                if artifact["artifact_id"] == artifact_refs["source_image"]
            )
            payload: dict[str, Any] = {
                "schema_name": "hemoscan.case_bundle",
                "schema_version": "1.0.0",
                "bundle_id": bundle_id,
                "bundle_revision": self.config.bundle_revision,
                "case_id": self.case_id,
                "sample_id": self.sample_id,
                "patient_pseudonym": self.patient_pseudonym,
                "tenant_id": self.tenant_id,
                "analysis_id": analysis_id,
                "created_at": created_at.isoformat(),
                "updated_at": self._build_time.isoformat(),
                "lifecycle_status": lifecycle_status,
                "research_only": True,
                "privacy": {
                    "data_classification": (
                        "pseudonymized_sensitive_health_data"
                    ),
                    "direct_identifiers_present": False,
                    "patient_reference_method": (
                        "externally_supplied_pseudonym"
                    ),
                    "deidentification_profile": "hemoscan-research-v1",
                    "metadata_sanitized": True,
                    "external_llm_access_allowed": False,
                    "retention_class": "research_mvp",
                },
                "input": {
                    "source_image_artifact_id": artifact_refs["source_image"],
                    "image_path": artifact_refs["source_relative_path"],
                    "image_sha256": source_artifact["sha256"],
                    "decoded_pixel_sha256": _pixel_tensor_sha256(image),
                    "original_filename": Path(
                        sources["input_path"]
                    ).name,
                    "width_px": width,
                    "height_px": height,
                    "channels": int(image.shape[2]),
                    "color_space": "BGR",
                    "bbox_convention": "xyxy_half_open_source_pixels",
                    "microscope_id": self.microscope_id,
                    "magnification": self.config.magnification,
                    "stain": self.config.stain,
                    "acquisition_time": (
                        self.config.acquisition_time.isoformat()
                        if self.config.acquisition_time is not None
                        else None
                    ),
                },
                "clinical_context": self._build_clinical_context(
                    analysis_token=analysis_token
                ),
                "artifacts": self.artifacts,
                "analysis_cycles": [
                    {
                        "analysis_id": analysis_id,
                        "consensus_run_id": str(
                            sources["twin"]["metadata"]["case_id"]
                        ),
                        "created_at": created_at.isoformat(),
                        "source_image_sha256": source_artifact["sha256"],
                        "model_registry_sha256": sources["twin"]["metadata"][
                            "model_registry_sha256"
                        ],
                        "deployment_policy_sha256": sources["twin"][
                            "metadata"
                        ]["deployment_policy_sha256"],
                        "twin_report_artifact_id": artifact_refs[
                            "twin_report"
                        ],
                        "state": "completed",
                        "status": final_status,
                        "active": True,
                    }
                ],
                "model_runs": model_runs,
                "detections": detections,
                "cells_analysis": cells,
                "patches_analysis": patches,
                "supervisor_summary": supervisor_summary,
                "consensus_summary": consensus_summary,
                "quality_summary": quality_summary,
                "agent_opinions": [],
                "human_reviews": [],
                "audit_log": self._build_audit_log(
                    analysis_id=analysis_id,
                    bundle_id=bundle_id,
                    source_image_sha256=source_artifact["sha256"],
                    twin_report_sha256=twin_report_sha,
                    model_registry_sha256=sources["twin"]["metadata"][
                        "model_registry_sha256"
                    ],
                    cell_count=len(cells),
                    patch_count=len(patches),
                    final_status=final_status,
                ),
                "migrations": [],
                "extensions": {
                    "hemoscan.presentation": {
                        "canonical_annotated_artifact_id": (
                            annotated_artifact_id
                        )
                    },
                    "hemoscan.source_contracts": {
                        "twin_brain_schema_version": sources["twin"][
                            "schema_version"
                        ],
                        "pytorch_brain_schema_version": sources["pytorch"][
                            "schema_version"
                        ],
                        "keras_brain_schema_version": sources["keras"][
                            "metadata"
                        ]["schema_version"],
                    },
                },
            }
            bundle = seal_case_bundle(
                payload,
                sealed_at=self._build_time
                + timedelta(microseconds=10),
                previous_bundle_sha256=self.config.previous_bundle_sha256,
            )
            bundle_json_path = staging_dir / "case_bundle.json"
            bundle_json_path.write_text(
                json.dumps(
                    bundle.model_dump(mode="json"),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            bundle_hash_path = staging_dir / "case_bundle.sha256"
            bundle_hash_path.write_text(
                (
                    f"{bundle.integrity.bundle_content_sha256}"
                    "  case_bundle.json\n"
                ),
                encoding="ascii",
            )
            validate_case_bundle(
                bundle,
                bundle_root=staging_dir,
                verify_artifacts=True,
            )
            staging_dir.rename(final_dir)
            self._staging_dir = None
            final_json = final_dir / "case_bundle.json"
            validate_case_bundle(
                bundle,
                bundle_root=final_dir,
                verify_artifacts=True,
            )
            return CaseBundleBuildResult(
                bundle=bundle,
                bundle_dir=final_dir,
                bundle_json_path=final_json,
                bundle_hash_path=final_dir / "case_bundle.sha256",
            )
        except Exception:
            if (
                staging_dir.exists()
                and staging_dir.parent == final_dir.parent
                and ".staging-" in staging_dir.name
            ):
                shutil.rmtree(staging_dir)
            self._staging_dir = None
            raise


def _reference_similarity(twin_cell: Mapping[str, Any], twin: Mapping[str, Any]) -> dict[str, Any] | None:
    """HemoAtlas's per-cell comparison from the twin report, with its model identity."""
    experts = twin_cell.get("experts")
    reference = experts.get("reference_similarity") if isinstance(experts, Mapping) else None
    if not isinstance(reference, Mapping):
        return None
    summary = twin.get("module_consensus", {}).get("reference_similarity", {})
    return {
        "model_id": str(summary.get("model_id") or "hemoatlas"),
        "version": str(summary.get("version") or "unknown"),
        "novelty": float(reference["novelty"]),
        "threshold": summary.get("threshold", reference.get("threshold")),
        "unknown_object": reference.get("unknown_object"),
        "atlas_class": reference.get("atlas_class"),
        "second_opinion_differs": reference.get("second_opinion_differs"),
        "similar": [dict(item) for item in reference.get("similar", [])],
    }
