"""Governed Active Learning and Golden Dataset services.

This module is deliberately disconnected from inference and training.  It can
freeze reviewed evidence and register an offline challenger, but it cannot
replace a checkpoint, edit the live Model Registry or influence Consensus.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import uuid
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db.enums import (
    FeedbackTargetTask,
    FeedbackValidationStatus,
    ModelCandidateStatus,
    ReviewReasonCode,
)
from ..db.models import (
    Case,
    CaseBundleRevision,
    FeedbackLabel,
    GoldenDatasetItem,
    GoldenDatasetVersion,
    ModelCandidate,
    ModelCandidateEvent,
    Organization,
)
from ..storage import ObjectStorage, StorageError, case_object_key
from . import bundles

ONTOLOGY_VERSION = "1.0.0"
MANIFEST_SCHEMA_VERSION = "1.0.0"


class ActiveLearningError(ValueError):
    """A correction or release artifact violates the governed workflow."""


@dataclass(frozen=True)
class TaskContract:
    canonical_types: frozenset[str]
    classes: tuple[str, ...]
    training_mode: str


TASK_CONTRACTS: dict[FeedbackTargetTask, TaskContract] = {
    FeedbackTargetTask.DETECTOR: TaskContract(
        canonical_types=frozenset({"RBC", "WBC", "Platelets"}),
        classes=("RBC", "WBC", "Platelets", "not_object"),
        training_mode="manual_detection_dataset_conversion_required",
    ),
    FeedbackTargetTask.RBC_SICKLE: TaskContract(
        canonical_types=frozenset({"RBC"}),
        classes=("normal", "sickle"),
        training_mode="crop_classification",
    ),
    FeedbackTargetTask.RBC_OVAL: TaskContract(
        canonical_types=frozenset({"RBC"}),
        classes=("normal", "oval"),
        training_mode="crop_classification",
    ),
    FeedbackTargetTask.WBC_LEUKEMIA: TaskContract(
        canonical_types=frozenset({"WBC"}),
        classes=("hem", "all"),
        training_mode="crop_classification",
    ),
    FeedbackTargetTask.WBC_FORMULA: TaskContract(
        canonical_types=frozenset({"WBC"}),
        classes=(
            "Basophil",
            "Eosinophil",
            "Lymphocyte",
            "Monocyte",
            "Neutrophil",
        ),
        training_mode="crop_classification",
    ),
    FeedbackTargetTask.PLATELET_ADJUDICATION: TaskContract(
        canonical_types=frozenset({"Platelets"}),
        classes=("normal", "outlier"),
        training_mode="one_class_normal_train_outlier_evaluation_only",
    ),
}

_QUALITY_EXCLUSION_REASONS = frozenset(
    {
        ReviewReasonCode.CELL_OVERLAPPED,
        ReviewReasonCode.POOR_CROP,
        ReviewReasonCode.INSUFFICIENT_MATERIAL,
        ReviewReasonCode.STAINING_ARTEFACT,
    }
)

_TASK_SLUGS = {
    FeedbackTargetTask.DETECTOR: "DETECTOR",
    FeedbackTargetTask.RBC_SICKLE: "RBC-SICKLE",
    FeedbackTargetTask.RBC_OVAL: "RBC-OVAL",
    FeedbackTargetTask.WBC_LEUKEMIA: "WBC-LEUKEMIA",
    FeedbackTargetTask.WBC_FORMULA: "WBC-FORMULA",
    FeedbackTargetTask.PLATELET_ADJUDICATION: "PLATELET",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_TASK_MODEL_NUMBERS: dict[FeedbackTargetTask, frozenset[int]] = {
    FeedbackTargetTask.DETECTOR: frozenset({0, 8}),
    FeedbackTargetTask.RBC_SICKLE: frozenset({1, 9}),
    FeedbackTargetTask.RBC_OVAL: frozenset({2, 10}),
    FeedbackTargetTask.WBC_LEUKEMIA: frozenset({4, 12}),
    FeedbackTargetTask.WBC_FORMULA: frozenset({5, 13}),
    FeedbackTargetTask.PLATELET_ADJUDICATION: frozenset({6, 14}),
}


def lock_organization(session: Session, organization_id: uuid.UUID) -> None:
    """Serialize Active Learning writes for one tenant.

    PostgreSQL holds this row lock until the surrounding transaction commits.
    It prevents double adjudication, conflicting accepted labels and two
    sealers publishing the same dataset version. SQLite ignores FOR UPDATE,
    which is sufficient for its single-process test role.
    """

    found = session.execute(
        select(Organization.id)
        .where(Organization.id == organization_id)
        .with_for_update()
    ).scalar_one_or_none()
    if found is None:
        raise ActiveLearningError("Active Learning organization is unavailable.")


def allowed_classes(task: FeedbackTargetTask) -> tuple[str, ...]:
    return TASK_CONTRACTS[task].classes


def normalize_and_validate_correction(
    *,
    cell: dict[str, Any],
    task: FeedbackTargetTask,
    reason_code: ReviewReasonCode,
    corrected_class: str | None,
) -> str | None:
    """Validate task/cell compatibility and return the canonical label."""

    cell_id = str(cell.get("cell_id") or "")
    canonical_type = str(cell.get("canonical_type") or "")
    contract = TASK_CONTRACTS[task]
    if canonical_type not in contract.canonical_types:
        expected = ", ".join(sorted(contract.canonical_types))
        raise ActiveLearningError(
            f"Cell {cell_id!r} has type {canonical_type!r}; task "
            f"{task.value!r} accepts only: {expected}."
        )

    cleaned = corrected_class.strip() if corrected_class else None
    if cleaned is None:
        if reason_code in _QUALITY_EXCLUSION_REASONS:
            return None
        raise ActiveLearningError(
            f"Task {task.value!r} requires one corrected class: "
            + ", ".join(contract.classes)
            + "."
        )

    canonical_by_lower = {value.lower(): value for value in contract.classes}
    canonical = canonical_by_lower.get(cleaned.lower())
    if canonical is None:
        raise ActiveLearningError(
            f"Class {cleaned!r} is not valid for task {task.value!r}. "
            "Allowed classes: "
            + ", ".join(contract.classes)
            + "."
        )

    if reason_code is ReviewReasonCode.DETECTOR_FALSE_OBJECT:
        if task is not FeedbackTargetTask.DETECTOR or canonical != "not_object":
            raise ActiveLearningError(
                "detector_false_object must target task 'detector' with class "
                "'not_object'."
            )
    return canonical


def eligible_for_golden_dataset(label: FeedbackLabel) -> bool:
    """Whether an accepted adjudication is usable as a versioned ML label."""

    return (
        label.validation_status is FeedbackValidationStatus.ACCEPTED
        and label.target_task is not None
        and bool(label.corrected_class)
        and label.reason_code not in _QUALITY_EXCLUSION_REASONS
    )


def ensure_no_accepted_conflict(session: Session, label: FeedbackLabel) -> None:
    """Block duplicate or contradictory accepted labels for one task/cell."""

    if label.target_task is None:
        raise ActiveLearningError(
            "Legacy correction has no target_task and cannot be accepted for "
            "Active Learning. Record a new task-specific correction."
        )
    existing = session.execute(
        select(FeedbackLabel).where(
            FeedbackLabel.organization_id == label.organization_id,
            FeedbackLabel.bundle_content_sha256 == label.bundle_content_sha256,
            FeedbackLabel.cell_id == label.cell_id,
            FeedbackLabel.target_task == label.target_task,
            FeedbackLabel.validation_status == FeedbackValidationStatus.ACCEPTED,
            FeedbackLabel.id != label.id,
        )
    ).scalar_one_or_none()
    if existing is not None:
        kind = (
            "duplicate"
            if existing.corrected_class == label.corrected_class
            else "conflicting"
        )
        raise ActiveLearningError(
            f"An accepted {kind} correction already exists for cell "
            f"{label.cell_id!r} and task {label.target_task.value!r}."
        )


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _source_group_sha256(
    organization_id: uuid.UUID, patient_id: uuid.UUID
) -> str:
    # Patient UUID never leaves the database; only this one-way grouping token
    # enters the manifest so all samples from one patient stay in one split.
    return _sha256(f"{organization_id}:{patient_id}".encode("ascii"))


def _group_split(group_sha256: str) -> str:
    # Golden corrections supplement train/validation only.  The locked
    # independent test cohort is external and is never populated from
    # physician feedback.
    return "train" if int(group_sha256[:8], 16) % 10 < 8 else "val"


def _load_source_crop(
    *,
    storage: ObjectStorage,
    case: Case,
    revision: CaseBundleRevision,
    artifact: dict[str, Any],
) -> bytes:
    relative_path = str(artifact.get("relative_path") or "")
    if not relative_path:
        raise ActiveLearningError("Crop artifact has no relative_path.")
    try:
        payload = storage.get_bytes(
            case_object_key(
                case.case_id,
                relative_path,
                tenant_id=case.organization.tenant_id,
                revision=revision.revision,
            )
        )
    except StorageError:
        candidate = Path(revision.bundle_local_path).parent / relative_path
        if not candidate.is_file():
            raise ActiveLearningError(
                f"Crop artifact {artifact.get('artifact_id')!r} is unavailable "
                "in HemoVault and in the sealed local bundle."
            )
        payload = candidate.read_bytes()

    expected_sha = str(artifact.get("sha256") or "")
    actual_sha = _sha256(payload)
    if not _SHA256_RE.fullmatch(expected_sha) or actual_sha != expected_sha:
        raise ActiveLearningError(
            f"Crop artifact {artifact.get('artifact_id')!r} failed SHA-256 "
            "verification."
        )
    return payload


def _artifact_extension(artifact: dict[str, Any]) -> str:
    media_type = str(artifact.get("media_type") or "").lower()
    if media_type == "image/png":
        return ".png"
    if media_type in {"image/jpeg", "image/jpg"}:
        return ".jpg"
    suffix = Path(str(artifact.get("relative_path") or "")).suffix.lower()
    return suffix if suffix in {".png", ".jpg", ".jpeg"} else ".bin"


def validate_candidate_registration(
    *,
    target_task: FeedbackTargetTask,
    model_id: str,
    candidate_version: str,
    framework: str,
    stack: str,
    checkpoint_sha256: str,
    training_config_sha256: str,
    locked_test_set_sha256: str,
    golden_manifest_sha256: str,
    training_metrics: dict[str, Any],
    independent_test_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Bind a challenger to one compatible model in the sealed registry."""

    registry_path = get_settings().model_registry_path
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ActiveLearningError(
            "The sealed production Model Registry is unavailable."
        ) from error

    models = registry.get("models")
    if not isinstance(models, list):
        raise ActiveLearningError("The production Model Registry is malformed.")
    matches = [
        item
        for item in models
        if isinstance(item, dict) and item.get("model_id") == model_id
    ]
    if len(matches) != 1:
        raise ActiveLearningError(
            f"Base model {model_id!r} is not a unique entry in Model Registry."
        )
    model = matches[0]
    model_number = model.get("model_number")
    if model_number not in _TASK_MODEL_NUMBERS[target_task]:
        raise ActiveLearningError(
            f"Base model {model_id!r} is incompatible with Golden task "
            f"{target_task.value!r}."
        )
    if model.get("stack") != stack:
        raise ActiveLearningError(
            f"Stack {stack!r} does not match registry stack "
            f"{model.get('stack')!r} for {model_id!r}."
        )
    if model.get("framework") != framework:
        raise ActiveLearningError(
            f"Framework {framework!r} does not match registry framework "
            f"{model.get('framework')!r} for {model_id!r}."
        )
    if candidate_version.strip() == str(model.get("version") or "").strip():
        raise ActiveLearningError(
            "A challenger must use a version distinct from the production model."
        )
    if checkpoint_sha256 == str(model.get("checkpoint_sha256") or ""):
        raise ActiveLearningError(
            "The challenger checkpoint is byte-identical to the production model."
        )
    hashes = {
        checkpoint_sha256,
        training_config_sha256,
        locked_test_set_sha256,
        golden_manifest_sha256,
    }
    if len(hashes) != 4:
        raise ActiveLearningError(
            "Checkpoint, training config, locked test set and Golden manifest "
            "must be four distinct SHA-256 artifacts."
        )

    required_metrics = (
        ("map50", "precision", "recall")
        if target_task is FeedbackTargetTask.DETECTOR
        else (
            ("roc_auc", "sensitivity", "specificity")
            if target_task is FeedbackTargetTask.PLATELET_ADJUDICATION
            else ("macro_f1", "sensitivity", "specificity")
        )
    )
    for source_name, metrics in (
        ("training_metrics", training_metrics),
        ("independent_test_metrics", independent_test_metrics),
    ):
        missing = [name for name in required_metrics if name not in metrics]
        if missing:
            raise ActiveLearningError(
                f"{source_name} is missing required metrics: "
                + ", ".join(missing)
                + "."
            )
        for name in required_metrics:
            value = metrics[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ActiveLearningError(
                    f"{source_name}.{name} must be a number in [0, 1]."
                )
            if not 0.0 <= float(value) <= 1.0:
                raise ActiveLearningError(
                    f"{source_name}.{name} must be in [0, 1]."
                )
    registry_sha256 = str(registry.get("registry_sha256") or "")
    if not _SHA256_RE.fullmatch(registry_sha256):
        raise ActiveLearningError(
            "The production Model Registry has no valid registry_sha256."
        )
    return {"model": model, "registry_sha256": registry_sha256}


def create_golden_dataset_version(
    session: Session,
    *,
    organization_id: uuid.UUID,
    created_by_user_id: uuid.UUID,
    target_task: FeedbackTargetTask,
    data_use_basis: str,
    license_reference: str,
    deidentified_attested: bool,
    data_use_attested: bool,
    note: str | None,
    storage: ObjectStorage,
) -> GoldenDatasetVersion:
    """Freeze all currently eligible accepted labels into a cumulative version."""

    if not deidentified_attested or not data_use_attested:
        raise ActiveLearningError(
            "Both de-identification and permitted-data-use attestations are required."
        )

    lock_organization(session, organization_id)

    labels = (
        session.execute(
            select(FeedbackLabel)
            .where(
                FeedbackLabel.organization_id == organization_id,
                FeedbackLabel.target_task == target_task,
                FeedbackLabel.validation_status == FeedbackValidationStatus.ACCEPTED,
            )
            .order_by(FeedbackLabel.validated_at, FeedbackLabel.id)
        )
        .scalars()
        .all()
    )
    labels = [label for label in labels if eligible_for_golden_dataset(label)]
    if not labels:
        raise ActiveLearningError(
            f"No accepted, training-eligible labels exist for {target_task.value!r}."
        )

    latest = session.execute(
        select(GoldenDatasetVersion)
        .where(
            GoldenDatasetVersion.organization_id == organization_id,
            GoldenDatasetVersion.target_task == target_task,
        )
        .order_by(GoldenDatasetVersion.version_number.desc())
        .limit(1)
    ).scalar_one_or_none()

    label_ids = [str(label.id) for label in labels]
    if latest is not None:
        latest_ids = sorted(
            str(item_id)
            for item_id in session.execute(
                select(GoldenDatasetItem.feedback_label_id).where(
                    GoldenDatasetItem.dataset_version_pk == latest.id
                )
            ).scalars()
        )
        if sorted(label_ids) == latest_ids:
            raise ActiveLearningError(
                f"{latest.dataset_id} already contains exactly these accepted labels."
            )

    version_number = 1 if latest is None else latest.version_number + 1
    dataset_id = f"GDS-{_TASK_SLUGS[target_task]}-{version_number:04d}"
    created_at = datetime.now(timezone.utc)
    root_key = (
        f"golden-datasets/{organization_id}/{target_task.value}/"
        f"v{version_number:04d}"
    )

    manifest_items: list[dict[str, Any]] = []
    item_rows: list[dict[str, Any]] = []
    seen_cells: dict[tuple[str, str, str], str] = {}
    seen_crops: dict[str, tuple[str, str]] = {}

    for ordinal, label in enumerate(labels, start=1):
        prediction = label.model_prediction
        if not isinstance(prediction, dict):
            raise ActiveLearningError(
                f"Feedback {label.id} has no sealed cell prediction snapshot."
            )
        corrected_class = normalize_and_validate_correction(
            cell=prediction,
            task=target_task,
            reason_code=label.reason_code,
            corrected_class=label.corrected_class,
        )
        if corrected_class is None:
            continue

        key = (
            label.bundle_content_sha256,
            label.cell_id,
            target_task.value,
        )
        previous_class = seen_cells.get(key)
        if previous_class is not None:
            raise ActiveLearningError(
                f"Duplicate/conflicting accepted labels exist for {label.cell_id!r}."
            )
        seen_cells[key] = corrected_class

        case = session.get(Case, label.case_pk)
        if case is None or case.organization_id != organization_id:
            raise ActiveLearningError(f"Source case for feedback {label.id} is unavailable.")
        revision = session.execute(
            select(CaseBundleRevision).where(
                CaseBundleRevision.case_pk == case.id,
                CaseBundleRevision.bundle_content_sha256
                == label.bundle_content_sha256,
            )
        ).scalar_one_or_none()
        if revision is None:
            raise ActiveLearningError(
                f"Sealed bundle {label.bundle_content_sha256} for feedback "
                f"{label.id} is unavailable."
            )

        crop_artifact_id = str(prediction.get("crop_artifact_id") or "")
        try:
            artifact = bundles.find_artifact(revision.bundle_json, crop_artifact_id)
        except bundles.BundleNotFound as error:
            raise ActiveLearningError(str(error)) from error
        if artifact.get("kind") != "cell_crop":
            raise ActiveLearningError(
                f"Artifact {crop_artifact_id!r} is not a cell crop."
            )

        crop_sha256 = str(artifact.get("sha256") or "")
        image_metadata = artifact.get("image_metadata") or {}
        pixel_sha256 = str(image_metadata.get("pixel_tensor_sha256") or "")
        canonical_pixel_sha256 = str(
            prediction.get("canonical_pixel_tensor_sha256") or ""
        )
        if (
            not _SHA256_RE.fullmatch(pixel_sha256)
            or pixel_sha256 != canonical_pixel_sha256
        ):
            raise ActiveLearningError(
                f"Cell {label.cell_id!r} has inconsistent canonical pixel provenance."
            )

        group_sha256 = _source_group_sha256(organization_id, case.patient_id)
        split = _group_split(group_sha256)
        previous_crop = seen_crops.get(crop_sha256)
        if previous_crop is not None:
            raise ActiveLearningError(
                f"Duplicate crop SHA-256 {crop_sha256} appears in more than one "
                "accepted correction; curate duplicates before sealing."
            )
        seen_crops[crop_sha256] = (corrected_class, group_sha256)

        payload = _load_source_crop(
            storage=storage,
            case=case,
            revision=revision,
            artifact=artifact,
        )
        extension = _artifact_extension(artifact)
        crop_storage_key = f"{root_key}/crops/{crop_sha256}{extension}"
        storage.put_bytes(
            crop_storage_key,
            payload,
            content_type=str(artifact.get("media_type") or "application/octet-stream"),
        )

        training_role = "train_or_validation"
        if target_task is FeedbackTargetTask.DETECTOR:
            training_role = "manual_conversion_required"
        elif (
            target_task is FeedbackTargetTask.PLATELET_ADJUDICATION
            and corrected_class == "outlier"
        ):
            training_role = "evaluation_only"
            split = "evaluation"

        item_id = (
            f"GDI-{_TASK_SLUGS[target_task]}-"
            f"{version_number:04d}-{ordinal:06d}"
        )
        safe_class = re.sub(r"[^A-Za-z0-9_-]+", "_", corrected_class)
        archive_path = (
            f"{split}/{safe_class}/"
            f"{ordinal:06d}_{crop_sha256[:16]}{extension}"
        )
        provenance_token = _sha256(
            (
                f"{organization_id}:{label.bundle_content_sha256}:"
                f"{label.cell_id}:{target_task.value}:{label.id}"
            ).encode("utf-8")
        )
        snapshot = {
            "item_id": item_id,
            "feedback_label_id": str(label.id),
            "source_case_id": case.case_id,
            "source_bundle_sha256": label.bundle_content_sha256,
            "source_cell_id": label.cell_id,
            "display_id": prediction.get("display_id"),
            "canonical_type": prediction.get("canonical_type"),
            "canonical_bbox_xyxy": prediction.get("canonical_bbox_xyxy"),
            "target_task": target_task.value,
            "corrected_class": corrected_class,
            "reason_code": label.reason_code.value,
            "split": split,
            "source_group_sha256": group_sha256,
            "training_role": training_role,
            "crop": {
                "source_artifact_id": crop_artifact_id,
                "encoded_sha256": crop_sha256,
                "pixel_tensor_sha256": pixel_sha256,
                "media_type": artifact.get("media_type"),
                "width_px": image_metadata.get("width_px"),
                "height_px": image_metadata.get("height_px"),
                "storage_key": crop_storage_key,
                "archive_path": archive_path,
            },
            "model_evidence": {
                "expert_assessments": prediction.get("expert_assessments", []),
                "fused_cell_status": prediction.get("fused_cell_status"),
                "reason_codes": prediction.get("reason_codes", []),
            },
            "adjudication": {
                "reviewer_user_id": str(label.reviewer_user_id),
                "reviewer_role": label.reviewer_role.value,
                "recorded_at": label.created_at.isoformat(),
                "validated_by_user_id": str(label.validated_by_user_id),
                "validated_at": (
                    label.validated_at.isoformat() if label.validated_at else None
                ),
                "validation_note": label.validation_note,
            },
        }
        # The downloadable manifest is de-identified. Exact case, cell,
        # reviewer and object-storage pointers remain only in the restricted
        # database snapshot above, where retention and audit controls apply.
        manifest_items.append(
            {
                "item_id": item_id,
                "provenance_token_sha256": provenance_token,
                "canonical_type": prediction.get("canonical_type"),
                "target_task": target_task.value,
                "corrected_class": corrected_class,
                "reason_code": label.reason_code.value,
                "split": split,
                "source_group_sha256": group_sha256,
                "training_role": training_role,
                "crop": {
                    "archive_path": archive_path,
                    "encoded_sha256": crop_sha256,
                    "pixel_tensor_sha256": pixel_sha256,
                    "media_type": artifact.get("media_type"),
                    "width_px": image_metadata.get("width_px"),
                    "height_px": image_metadata.get("height_px"),
                },
                "model_evidence": {
                    "expert_assessments": prediction.get(
                        "expert_assessments", []
                    ),
                    "fused_cell_status": prediction.get("fused_cell_status"),
                    "reason_codes": prediction.get("reason_codes", []),
                },
            }
        )
        item_rows.append(
            {
                "label": label,
                "ordinal": ordinal,
                "split": split,
                "group": group_sha256,
                "corrected_class": corrected_class,
                "crop_sha256": crop_sha256,
                "pixel_sha256": pixel_sha256,
                "crop_storage_key": crop_storage_key,
                "snapshot": snapshot,
            }
        )

    if not item_rows:
        raise ActiveLearningError(
            "Accepted labels exist, but none are eligible for a Golden Dataset."
        )

    split_counts = dict(Counter(row["split"] for row in item_rows))
    class_counts = dict(Counter(row["corrected_class"] for row in item_rows))
    group_count = len({row["group"] for row in item_rows})
    manifest_content = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "target_task": target_task.value,
        "version_number": version_number,
        "ontology_version": ONTOLOGY_VERSION,
        "created_at": created_at.isoformat(),
        "parent": (
            {
                "dataset_id": latest.dataset_id,
                "manifest_sha256": latest.manifest_sha256,
            }
            if latest is not None
            else None
        ),
        "governance": {
            "research_only": True,
            "deidentified_export": True,
            "data_use_basis": data_use_basis,
            "license_reference": license_reference,
            "deidentified_attested": deidentified_attested,
            "data_use_attested": data_use_attested,
        },
        "split_policy": {
            "method": "patient_group_sha256_80_20",
            "allowed_splits": sorted(split_counts),
            "locked_independent_test_from_feedback": False,
            "patient_group_count": group_count,
            "split_counts": split_counts,
        },
        "task_contract": {
            "classes": list(TASK_CONTRACTS[target_task].classes),
            "training_mode": TASK_CONTRACTS[target_task].training_mode,
        },
        "class_counts": class_counts,
        "item_count": len(manifest_items),
        "items": manifest_items,
    }
    manifest_sha256 = _sha256(_canonical_json(manifest_content))
    manifest = {
        **manifest_content,
        "integrity": {
            "algorithm": "sha256",
            "scope": "canonical JSON without the integrity field",
            "manifest_sha256": manifest_sha256,
        },
    }
    manifest_storage_key = f"{root_key}/manifest.json"
    storage.put_bytes(
        manifest_storage_key,
        _canonical_json(manifest),
        content_type="application/json",
    )

    version = GoldenDatasetVersion(
        organization_id=organization_id,
        dataset_id=dataset_id,
        target_task=target_task,
        version_number=version_number,
        parent_version_pk=latest.id if latest is not None else None,
        ontology_version=ONTOLOGY_VERSION,
        item_count=len(item_rows),
        patient_group_count=group_count,
        split_counts=split_counts,
        class_counts=class_counts,
        data_use_basis=data_use_basis,
        license_reference=license_reference,
        deidentified_attested=deidentified_attested,
        data_use_attested=data_use_attested,
        note=note,
        manifest_sha256=manifest_sha256,
        manifest_storage_key=manifest_storage_key,
        manifest_json=manifest,
        created_by_user_id=created_by_user_id,
        created_at=created_at,
    )
    session.add(version)
    session.flush()

    for row in item_rows:
        session.add(
            GoldenDatasetItem(
                organization_id=organization_id,
                dataset_version_pk=version.id,
                feedback_label_id=row["label"].id,
                ordinal=row["ordinal"],
                split=row["split"],
                source_group_sha256=row["group"],
                corrected_class=row["corrected_class"],
                crop_sha256=row["crop_sha256"],
                pixel_tensor_sha256=row["pixel_sha256"],
                crop_storage_key=row["crop_storage_key"],
                snapshot=row["snapshot"],
            )
        )
    session.flush()
    return version


def build_golden_dataset_package(
    session: Session,
    *,
    version: GoldenDatasetVersion,
    storage: ObjectStorage,
) -> bytes:
    """Build a deterministic ZIP from one sealed version."""

    rows = (
        session.execute(
            select(GoldenDatasetItem)
            .where(GoldenDatasetItem.dataset_version_pk == version.id)
            .order_by(GoldenDatasetItem.ordinal)
        )
        .scalars()
        .all()
    )
    if len(rows) != version.item_count:
        raise ActiveLearningError("Golden Dataset membership is incomplete.")

    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        manifest_info = zipfile.ZipInfo("manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        manifest_info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(manifest_info, _canonical_json(version.manifest_json))

        for row in rows:
            try:
                payload = storage.get_bytes(row.crop_storage_key)
            except StorageError as error:
                raise ActiveLearningError(
                    f"Materialized crop {row.crop_storage_key!r} is unavailable."
                ) from error
            if _sha256(payload) != row.crop_sha256:
                raise ActiveLearningError(
                    f"Materialized crop {row.crop_storage_key!r} failed SHA-256."
                )
            crop_snapshot = row.snapshot.get("crop", {})
            name = str(crop_snapshot.get("archive_path") or "")
            if (
                not name
                or name.startswith(("/", "\\"))
                or ".." in Path(name).parts
            ):
                raise ActiveLearningError(
                    f"Golden item {row.id} has an unsafe archive path."
                )
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload)
    return output.getvalue()


ALLOWED_CANDIDATE_TRANSITIONS: dict[
    ModelCandidateStatus, frozenset[ModelCandidateStatus]
] = {
    ModelCandidateStatus.REGISTERED: frozenset(
        {
            ModelCandidateStatus.INDEPENDENT_TEST_PASSED,
            ModelCandidateStatus.REJECTED,
        }
    ),
    ModelCandidateStatus.INDEPENDENT_TEST_PASSED: frozenset(
        {ModelCandidateStatus.SHADOW_RUNNING, ModelCandidateStatus.REJECTED}
    ),
    ModelCandidateStatus.SHADOW_RUNNING: frozenset(
        {ModelCandidateStatus.SHADOW_PASSED, ModelCandidateStatus.REJECTED}
    ),
    ModelCandidateStatus.SHADOW_PASSED: frozenset(
        {ModelCandidateStatus.RELEASE_APPROVED, ModelCandidateStatus.REJECTED}
    ),
    ModelCandidateStatus.RELEASE_APPROVED: frozenset(),
    ModelCandidateStatus.REJECTED: frozenset(),
}


def _validate_transition_evidence(
    to_status: ModelCandidateStatus, evidence: dict[str, Any]
) -> None:
    if to_status is ModelCandidateStatus.REJECTED:
        reason_code = evidence.get("reason_code")
        if not isinstance(reason_code, str) or not reason_code.strip():
            raise ActiveLearningError(
                "Rejected candidates require evidence.reason_code."
            )
        return

    evidence_sha256 = evidence.get("evidence_sha256")
    if not isinstance(evidence_sha256, str) or not _SHA256_RE.fullmatch(
        evidence_sha256
    ):
        raise ActiveLearningError(
            f"Transition to {to_status.value!r} requires "
            "evidence.evidence_sha256."
        )

    if to_status is ModelCandidateStatus.INDEPENDENT_TEST_PASSED:
        count = evidence.get("test_case_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ActiveLearningError(
                "Independent test approval requires a positive test_case_count."
            )
    elif to_status is ModelCandidateStatus.SHADOW_RUNNING:
        run_id = evidence.get("shadow_run_id")
        protocol_sha = evidence.get("shadow_protocol_sha256")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ActiveLearningError(
                "Starting shadow mode requires a shadow_run_id."
            )
        if not isinstance(protocol_sha, str) or not _SHA256_RE.fullmatch(
            protocol_sha
        ):
            raise ActiveLearningError(
                "Starting shadow mode requires shadow_protocol_sha256."
            )
    elif to_status is ModelCandidateStatus.SHADOW_PASSED:
        count = evidence.get("shadow_case_count")
        critical_false_negatives = evidence.get(
            "critical_false_negative_count"
        )
        disagreement_rate = evidence.get("disagreement_rate")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ActiveLearningError(
                "Shadow approval requires a positive shadow_case_count."
            )
        if (
            isinstance(critical_false_negatives, bool)
            or not isinstance(critical_false_negatives, int)
            or critical_false_negatives != 0
        ):
            raise ActiveLearningError(
                "Shadow approval requires critical_false_negative_count=0."
            )
        if (
            isinstance(disagreement_rate, bool)
            or not isinstance(disagreement_rate, (int, float))
            or not 0.0 <= float(disagreement_rate) <= 1.0
        ):
            raise ActiveLearningError(
                "Shadow approval requires disagreement_rate in [0, 1]."
            )
    elif to_status is ModelCandidateStatus.RELEASE_APPROVED:
        change_ticket = evidence.get("change_ticket")
        if not isinstance(change_ticket, str) or not change_ticket.strip():
            raise ActiveLearningError(
                "Release approval requires a change_ticket."
            )


def transition_model_candidate(
    session: Session,
    *,
    candidate: ModelCandidate,
    to_status: ModelCandidateStatus,
    actor_user_id: uuid.UUID,
    evidence: dict[str, Any],
    note: str,
) -> ModelCandidateEvent:
    allowed = ALLOWED_CANDIDATE_TRANSITIONS[candidate.status]
    if to_status not in allowed:
        raise ActiveLearningError(
            f"Candidate cannot move from {candidate.status.value!r} to "
            f"{to_status.value!r}."
        )
    if (
        to_status is ModelCandidateStatus.RELEASE_APPROVED
        and actor_user_id == candidate.created_by_user_id
    ):
        raise ActiveLearningError(
            "The candidate author cannot approve their own controlled release."
        )
    _validate_transition_evidence(to_status, evidence)

    previous = candidate.status
    candidate.status = to_status
    candidate.status_updated_by_user_id = actor_user_id
    event = ModelCandidateEvent(
        organization_id=candidate.organization_id,
        candidate_pk=candidate.id,
        from_status=previous,
        to_status=to_status,
        evidence=evidence,
        note=note,
        actor_user_id=actor_user_id,
    )
    session.add(event)
    session.flush()
    return event
