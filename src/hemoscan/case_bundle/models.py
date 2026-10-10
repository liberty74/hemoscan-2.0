"""Strict Pydantic models for HemoScan Canonical Case Bundle v1."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)


SCHEMA_NAME = "hemoscan.case_bundle"
SCHEMA_VERSION = "1.0.0"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
ID_PATTERN = r"^[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+$"
STATUS_ORDER = {"Green": 0, "Yellow": 1, "Red": 2}
EXPECTED_MODEL_NUMBERS = frozenset({0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14})
WBC_CLASSES = (
    "Basophil",
    "Eosinophil",
    "Lymphocyte",
    "Monocyte",
    "Neutrophil",
)
MODEL_CONTRACT: dict[int, tuple[str, str]] = {
    0: ("pytorch_brain", "detector"),
    1: ("pytorch_brain", "sickle"),
    2: ("pytorch_brain", "oval"),
    3: ("pytorch_brain", "anemia"),
    4: ("pytorch_brain", "leukemia"),
    5: ("pytorch_brain", "wbc_formula"),
    6: ("pytorch_brain", "platelets"),
    8: ("keras_brain", "detector"),
    9: ("keras_brain", "sickle"),
    10: ("keras_brain", "oval"),
    11: ("keras_brain", "anemia"),
    12: ("keras_brain", "leukemia"),
    13: ("keras_brain", "wbc_formula"),
    14: ("keras_brain", "platelets"),
}


def _require_timezone(value: datetime, *, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value


class StrictModel(BaseModel):
    """Forbid silent schema drift in all core contract objects."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ActorRef(StrictModel):
    actor_type: Literal["service", "model", "agent", "human", "system"]
    actor_id: str = Field(min_length=1, max_length=128)


class ArtifactImageMetadata(StrictModel):
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    channels: int = Field(gt=0, le=4)
    color_space: Literal["BGR", "RGB", "GRAY"]
    pixel_tensor_sha256: str | None = Field(
        default=None,
        pattern=SHA256_PATTERN,
        description=(
            "Hash of shape, dtype and decoded pixel bytes. This is distinct "
            "from the encoded artifact file SHA-256."
        ),
    )


class ArtifactRef(StrictModel):
    artifact_id: str = Field(pattern=ID_PATTERN)
    kind: Literal[
        "source_image",
        "cell_crop",
        "anemia_patch",
        "annotated_image",
        "pytorch_brain_report",
        "keras_brain_report",
        "twin_brain_report",
        "model_registry",
        "deployment_policy",
        "text_summary",
        "other",
    ]
    relative_path: str = Field(min_length=1, max_length=512)
    storage_uri: str = Field(min_length=1, max_length=1024)
    media_type: str = Field(min_length=1, max_length=128)
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)
    created_at: datetime
    created_by: ActorRef
    parent_artifact_id: str | None = Field(default=None, pattern=ID_PATTERN)
    image_metadata: ArtifactImageMetadata | None = None
    immutable: Literal[True] = True

    @field_validator("created_at")
    @classmethod
    def timestamp_must_be_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Artifact timestamps must be timezone-aware")
        return value

    @field_validator("relative_path")
    @classmethod
    def relative_path_must_be_portable(cls, value: str) -> str:
        normalized = value.replace("\\", "/")
        if (
            normalized.startswith("/")
            or re.match(r"^[A-Za-z]:", normalized)
            or ".." in normalized.split("/")
        ):
            raise ValueError("Artifact relative_path must stay inside the bundle")
        return normalized

    @field_validator("storage_uri")
    @classmethod
    def storage_uri_must_not_be_absolute_local_path(cls, value: str) -> str:
        normalized = value.replace("\\", "/")
        if not normalized.startswith(("hemovault://", "bundle://")):
            raise ValueError("Use a portable hemovault:// or bundle:// storage URI")
        if "/../" in f"/{normalized.split('://', 1)[1]}/":
            raise ValueError("Artifact storage_uri must not contain parent traversal")
        return value


class PrivacyPolicy(StrictModel):
    data_classification: Literal[
        "pseudonymized_research",
        "pseudonymized_sensitive_health_data",
    ] = "pseudonymized_research"
    direct_identifiers_present: Literal[False] = False
    patient_reference_method: Literal[
        "externally_supplied_pseudonym",
        "tenant_scoped_hmac_sha256",
        "random_token",
    ] = "externally_supplied_pseudonym"
    deidentification_profile: str = "hemoscan-research-v1"
    metadata_sanitized: bool = True
    external_llm_access_allowed: Literal[False] = False
    retention_class: str = "research_mvp"


class CaseInput(StrictModel):
    source_image_artifact_id: str = Field(pattern=ID_PATTERN)
    image_path: str = Field(
        min_length=1,
        description="Portable path relative to the Case Bundle, never a patient folder.",
    )
    image_sha256: str = Field(pattern=SHA256_PATTERN)
    decoded_pixel_sha256: str = Field(pattern=SHA256_PATTERN)
    original_filename: str = Field(min_length=1, max_length=255)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    channels: int = Field(gt=0, le=4)
    color_space: Literal["BGR", "RGB", "GRAY"] = "BGR"
    bbox_convention: Literal["xyxy_half_open_source_pixels"] = (
        "xyxy_half_open_source_pixels"
    )
    microscope_id: str = Field(min_length=1, max_length=128)
    magnification: str | None = Field(default=None, max_length=64)
    stain: str | None = Field(default=None, max_length=128)
    acquisition_time: datetime | None = None

    @field_validator("image_path")
    @classmethod
    def image_path_must_be_relative(cls, value: str) -> str:
        normalized = value.replace("\\", "/")
        if (
            normalized.startswith("/")
            or re.match(r"^[A-Za-z]:", normalized)
            or ".." in normalized.split("/")
        ):
            raise ValueError("input.image_path must be a portable relative path")
        return normalized

    @field_validator("original_filename")
    @classmethod
    def original_filename_must_be_a_basename(cls, value: str) -> str:
        if "/" in value or "\\" in value or re.match(r"^[A-Za-z]:", value):
            raise ValueError("original_filename must not expose a filesystem path")
        if value in {".", ".."}:
            raise ValueError("original_filename must be a file basename")
        return value

    @field_validator("acquisition_time")
    @classmethod
    def optional_time_must_be_aware(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError("acquisition_time must be timezone-aware")
        return value


class ReferenceRange(StrictModel):
    low: float | None = None
    high: float | None = None
    unit: str

    @model_validator(mode="after")
    def range_must_be_finite_and_ordered(self) -> "ReferenceRange":
        for value in (self.low, self.high):
            if value is not None and not math.isfinite(value):
                raise ValueError("Reference range bounds must be finite")
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("Reference range low cannot exceed high")
        return self


class CBCObservation(StrictModel):
    observation_id: str = Field(pattern=ID_PATTERN)
    code: Literal["HB", "MCV", "MCH", "WBC", "PLT"]
    value: float
    unit: str = Field(min_length=1, max_length=32)
    observed_at: datetime | None = None
    source_type: Literal["manual", "lis", "import", "unknown"] = "unknown"
    source_ref: str | None = Field(default=None, max_length=128)
    reference_range: ReferenceRange | None = None
    supersedes_observation_id: str | None = Field(
        default=None, pattern=ID_PATTERN
    )

    @field_validator("value")
    @classmethod
    def value_must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("CBC value must be finite")
        return value

    @field_validator("observed_at")
    @classmethod
    def observed_time_must_be_aware(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is not None and (
            value.tzinfo is None or value.utcoffset() is None
        ):
            raise ValueError("CBC timestamp must be timezone-aware")
        return value


class CBCSnapshot(StrictModel):
    hb: CBCObservation | None = None
    mcv: CBCObservation | None = None
    mch: CBCObservation | None = None
    wbc: CBCObservation | None = None
    plt: CBCObservation | None = None

    @model_validator(mode="after")
    def codes_match_fields(self) -> "CBCSnapshot":
        expected = {
            "hb": "HB",
            "mcv": "MCV",
            "mch": "MCH",
            "wbc": "WBC",
            "plt": "PLT",
        }
        for field_name, code in expected.items():
            observation = getattr(self, field_name)
            if observation is not None and observation.code != code:
                raise ValueError(f"clinical_context.cbc.{field_name} must use {code}")
        return self


class ClinicalContext(StrictModel):
    cbc: CBCSnapshot = Field(default_factory=CBCSnapshot)
    cbc_observations: list[CBCObservation] = Field(default_factory=list)
    history_case_ids: list[str] = Field(default_factory=list)
    context_status: Literal["not_provided", "partial", "provided"] = "not_provided"


class AnalysisCycle(StrictModel):
    analysis_id: str = Field(pattern=ID_PATTERN)
    consensus_run_id: str = Field(min_length=1, max_length=255)
    created_at: datetime
    source_image_sha256: str = Field(pattern=SHA256_PATTERN)
    model_registry_sha256: str = Field(pattern=SHA256_PATTERN)
    deployment_policy_sha256: str = Field(pattern=SHA256_PATTERN)
    twin_report_artifact_id: str = Field(pattern=ID_PATTERN)
    state: Literal["completed", "failed", "unavailable"]
    status: Literal["Green", "Yellow", "Red", "NoResult"]
    active: bool = True

    @field_validator("created_at")
    @classmethod
    def created_time_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="AnalysisCycle.created_at")


class ModelRun(StrictModel):
    model_run_id: str = Field(pattern=ID_PATTERN)
    analysis_id: str = Field(pattern=ID_PATTERN)
    brain_id: Literal["pytorch_brain", "keras_brain"]
    expert_role: Literal[
        "detector",
        "sickle",
        "oval",
        "anemia",
        "leukemia",
        "wbc_formula",
        "platelets",
    ]
    model_id: str = Field(min_length=1, max_length=255)
    model_number: int = Field(ge=0)
    model_version: str = Field(min_length=1, max_length=64)
    framework: str = Field(min_length=1, max_length=128)
    checkpoint_sha256: str = Field(pattern=SHA256_PATTERN)
    registry_sha256: str = Field(pattern=SHA256_PATTERN)
    deployment_policy_sha256: str = Field(pattern=SHA256_PATTERN)
    clinical_role: str = Field(min_length=1)
    state: Literal["completed", "failed", "unavailable"]
    execution_role: Literal["production"] = "production"
    deployment_status: str
    device: str
    finished_at: datetime
    source_report_artifact_id: str = Field(pattern=ID_PATTERN)
    source_report_sha256: str = Field(pattern=SHA256_PATTERN)
    analysis_fingerprint_sha256: str = Field(pattern=SHA256_PATTERN)
    training_dataset: str | None = None
    dataset_version: str | None = None
    classes: list[str] = Field(default_factory=list)
    input_size: list[int] = Field(default_factory=list)
    thresholds: dict[str, float | int | bool | str | None] = Field(
        default_factory=dict
    )
    preprocessing: dict[str, JsonValue] = Field(default_factory=dict)
    registered_metrics: dict[str, JsonValue] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)

    @field_validator("finished_at")
    @classmethod
    def finished_time_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="ModelRun.finished_at")

    @model_validator(mode="after")
    def model_number_must_match_brain_and_role(self) -> "ModelRun":
        expected = MODEL_CONTRACT.get(self.model_number)
        if expected is None:
            raise ValueError(f"Unsupported HemoScan model number: {self.model_number}")
        if (self.brain_id, self.expert_role) != expected:
            raise ValueError(
                f"Model #{self.model_number} must be {expected[0]}/{expected[1]}"
            )
        if any(value <= 0 for value in self.input_size):
            raise ValueError("Model input_size values must be positive")
        for name, raw_value in self.thresholds.items():
            if isinstance(raw_value, (float, int)) and not isinstance(raw_value, bool):
                if not math.isfinite(float(raw_value)):
                    raise ValueError(f"Model threshold {name} must be finite")
        return self


class DetectionObservation(StrictModel):
    detection_id: str = Field(pattern=ID_PATTERN)
    analysis_id: str = Field(pattern=ID_PATTERN)
    model_run_id: str = Field(pattern=ID_PATTERN)
    brain_id: Literal["pytorch_brain", "keras_brain"]
    native_cell_id: str = Field(min_length=1, max_length=128)
    class_name: Literal["RBC", "WBC", "Platelets"]
    class_index: int = Field(ge=0, le=2)
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: tuple[int, int, int, int]
    bbox_space: Literal["source_image_pixels"] = "source_image_pixels"
    bbox_convention: Literal["xyxy_half_open"] = "xyxy_half_open"
    was_clipped: Literal[False] = False

    @field_validator("bbox_xyxy")
    @classmethod
    def bbox_must_have_positive_area(
        cls, value: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = value
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("Detection bbox must be ordered and non-negative")
        return value

    @model_validator(mode="after")
    def class_index_must_match_class_name(self) -> "DetectionObservation":
        expected = {"RBC": 0, "WBC": 1, "Platelets": 2}[self.class_name]
        if self.class_index != expected:
            raise ValueError(
                f"Detection class_index for {self.class_name} must be {expected}"
            )
        return self


class DetectorEvidence(StrictModel):
    pytorch_detection_id: str | None = Field(default=None, pattern=ID_PATTERN)
    keras_detection_id: str | None = Field(default=None, pattern=ID_PATTERN)
    match_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    support: Literal[
        "dual_native_match",
        "pytorch_native_only_keras_expert_on_pytorch_box",
        "keras_native_only",
        "native_class_conflict",
    ]

    @model_validator(mode="after")
    def support_must_match_detection_references(self) -> "DetectorEvidence":
        has_pt = self.pytorch_detection_id is not None
        has_keras = self.keras_detection_id is not None
        if self.support in {"dual_native_match", "native_class_conflict"}:
            if not has_pt or not has_keras or self.match_iou is None:
                raise ValueError(
                    f"{self.support} requires both detector references and match_iou"
                )
        elif self.support == "pytorch_native_only_keras_expert_on_pytorch_box":
            if not has_pt or has_keras or self.match_iou is not None:
                raise ValueError(
                    "PyTorch-only support requires only a PyTorch detection"
                )
        elif self.support == "keras_native_only":
            if has_pt or not has_keras or self.match_iou is not None:
                raise ValueError("Keras-only support requires only a Keras detection")
        return self


class ModelEvidence(StrictModel):
    evidence_id: str = Field(pattern=ID_PATTERN)
    analysis_id: str = Field(pattern=ID_PATTERN)
    model_run_id: str = Field(pattern=ID_PATTERN)
    brain_id: Literal["pytorch_brain", "keras_brain"]
    expert_role: Literal[
        "sickle",
        "oval",
        "anemia",
        "leukemia",
        "wbc_formula",
        "platelets",
    ]
    state: Literal[
        "completed",
        "excluded",
        "unreadable",
        "unavailable",
        "low_confidence",
    ]
    score_kind: Literal[
        "probability_distribution",
        "positive_class_probability",
        "reconstruction_mse",
    ]
    scores: dict[str, float] = Field(default_factory=dict)
    scores_complete_distribution: bool = False
    score_semantics: str = Field(min_length=1)
    predicted_label: str | None = None
    accepted_label: str | None = None
    positive_class: str | None = None
    thresholds: dict[str, float] = Field(default_factory=dict)
    candidate: bool | None = None
    decision: str = Field(min_length=1)
    eligible_for_downstream: bool | None = None
    source_json_pointer: str = Field(min_length=1)
    technical_warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_scores(self) -> "ModelEvidence":
        for name, score in self.scores.items():
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score {name}")
            if self.score_kind in {
                "probability_distribution",
                "positive_class_probability",
            } and not 0.0 <= score <= 1.0:
                raise ValueError(f"Probability {name} must be in [0, 1]")
            if self.score_kind == "reconstruction_mse" and score < 0.0:
                raise ValueError("Reconstruction MSE cannot be negative")
        for name, threshold in self.thresholds.items():
            if not math.isfinite(threshold):
                raise ValueError(f"Non-finite threshold {name}")
        if self.scores_complete_distribution:
            if self.score_kind != "probability_distribution" or not self.scores:
                raise ValueError(
                    "A complete distribution requires non-empty probability scores"
                )
            if not math.isclose(
                sum(self.scores.values()),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-5,
            ):
                raise ValueError("Complete probability distribution must sum to 1")
        if (
            self.score_kind in {
                "probability_distribution",
                "positive_class_probability",
            }
            and self.positive_class is not None
            and self.scores
            and self.positive_class not in self.scores
        ):
            raise ValueError("positive_class must identify a stored probability")
        if self.score_kind == "reconstruction_mse":
            if set(self.scores) - {"reconstruction_mse"}:
                raise ValueError(
                    "Reconstruction evidence may only store reconstruction_mse"
                )
            if self.positive_class is not None:
                raise ValueError(
                    "Reconstruction evidence must not define a positive class"
                )
        return self


class SimilarReferenceCell(StrictModel):
    reference_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    label: str = Field(min_length=1, max_length=64)
    similarity: float = Field(ge=-1.0, le=1.0)


class ReferenceSimilarity(StrictModel):
    """HemoAtlas: a white cell compared with the atlas of confirmed cells (plan 15.1).

    Hints for the reviewer only: none of these fields changes a cell or case status.
    """

    model_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    novelty: float = Field(ge=0.0, le=2.0)
    threshold: float | None = None
    unknown_object: bool | None = None
    atlas_class: str | None = None
    second_opinion_differs: bool | None = None
    similar: list[SimilarReferenceCell] = Field(default_factory=list)


class CellAnalysis(StrictModel):
    cell_id: str = Field(pattern=ID_PATTERN)
    display_id: str = Field(pattern=r"^#[0-9]{3,6}$")
    analysis_id: str = Field(pattern=ID_PATTERN)
    source_cell_ids: dict[str, str] = Field(default_factory=dict)
    canonical_type: Literal["RBC", "WBC", "Platelets"]
    canonical_bbox_xyxy: tuple[int, int, int, int]
    canonical_bbox_source: Literal["pytorch", "keras"]
    crop_artifact_id: str = Field(pattern=ID_PATTERN)
    canonical_pixel_tensor_sha256: str = Field(pattern=SHA256_PATTERN)
    detector_evidence: DetectorEvidence
    routing_provenance: dict[str, JsonValue]
    expert_assessments: list[ModelEvidence]
    related_patch_ids: list[str] = Field(default_factory=list)
    fused_cell_status: Literal["Green", "Yellow", "Red"]
    review_required: bool
    reason_codes: list[str] = Field(default_factory=list)
    technical_warnings: list[str] = Field(default_factory=list)
    reference_similarity: ReferenceSimilarity | None = None

    @field_validator("canonical_bbox_xyxy")
    @classmethod
    def bbox_must_have_positive_area(
        cls, value: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = value
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("Canonical cell bbox must be ordered and non-negative")
        return value


class PatchAnalysis(StrictModel):
    patch_id: str = Field(pattern=ID_PATTERN)
    display_id: str = Field(pattern=r"^P#[0-9]{3,6}$")
    analysis_id: str = Field(pattern=ID_PATTERN)
    bbox_xyxy: tuple[int, int, int, int]
    crop_artifact_id: str = Field(pattern=ID_PATTERN)
    canonical_pixel_tensor_sha256: str = Field(pattern=SHA256_PATTERN)
    related_cell_ids: list[str] = Field(default_factory=list)
    expert_assessments: list[ModelEvidence]
    safety_union_candidate: bool
    fused_status: Literal["Green", "Yellow", "Red"]
    review_required: bool
    disagreement_codes: list[str] = Field(default_factory=list)

    @field_validator("bbox_xyxy")
    @classmethod
    def bbox_must_have_positive_area(
        cls, value: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = value
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("Patch bbox must be ordered and non-negative")
        return value


class StatusReason(StrictModel):
    reason_id: str = Field(pattern=ID_PATTERN)
    code: str = Field(min_length=1, max_length=128)
    severity: Literal["info", "warning", "critical"]
    workflow_effect: Literal["Green", "Yellow", "Red"] | None = None
    source: Literal["pytorch_supervisor", "keras_supervisor", "consensus", "quality"]
    module: str | None = None
    message: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)


class BrainSupervisorResult(StrictModel):
    brain_id: Literal["pytorch_brain", "keras_brain"]
    state: Literal["completed", "failed", "unavailable"]
    provisional_status: Literal["Green", "Yellow", "Red"] | None
    standalone_status_is_final: Literal[False] = False
    source_report_artifact_id: str = Field(pattern=ID_PATTERN)
    source_report_sha256: str = Field(pattern=SHA256_PATTERN)
    analysis_fingerprint_sha256: str = Field(pattern=SHA256_PATTERN)
    detected_counts: dict[str, int] = Field(default_factory=dict)
    adequacy: dict[str, bool] = Field(default_factory=dict)
    reasons: list[StatusReason] = Field(default_factory=list)


class SupervisorSummary(StrictModel):
    analysis_id: str = Field(pattern=ID_PATTERN)
    decision_authority: Literal["twin_brain_consensus"] = "twin_brain_consensus"
    pytorch: BrainSupervisorResult
    keras: BrainSupervisorResult


class WBCFormulaSummary(StrictModel):
    classes: list[str]
    denominator: int = Field(ge=0)
    class_counts: dict[str, int]
    class_percentages: dict[str, float | None]
    excluded_all_like_count: int = Field(ge=0)
    unresolved_disagreement_count: int = Field(ge=0)
    adequate: bool

    @model_validator(mode="after")
    def validate_formula_math(self) -> "WBCFormulaSummary":
        if tuple(self.classes) != WBC_CLASSES:
            raise ValueError("WBC classes must use the canonical five-class order")
        expected_keys = set(WBC_CLASSES)
        if set(self.class_counts) != expected_keys:
            raise ValueError("WBC class_counts keys must match classes")
        if set(self.class_percentages) != expected_keys:
            raise ValueError("WBC class_percentages keys must match classes")
        if any(value < 0 for value in self.class_counts.values()):
            raise ValueError("WBC formula counts cannot be negative")
        if sum(self.class_counts.values()) != self.denominator:
            raise ValueError("WBC formula counts must sum to denominator")
        if self.denominator == 0:
            if any(value is not None for value in self.class_percentages.values()):
                raise ValueError("Zero-denominator WBC percentages must be null")
        else:
            values = [
                float(value)
                for value in self.class_percentages.values()
                if value is not None
            ]
            if len(values) != len(self.classes) or not math.isclose(
                sum(values), 100.0, rel_tol=0.0, abs_tol=1e-4
            ):
                raise ValueError("WBC formula percentages must sum to 100")
            for class_name in self.classes:
                expected = 100.0 * self.class_counts[class_name] / self.denominator
                observed = self.class_percentages[class_name]
                if observed is None or not math.isclose(
                    float(observed), expected, rel_tol=0.0, abs_tol=1e-4
                ):
                    raise ValueError(
                        "WBC formula percentages must match class counts"
                    )
        return self


class ConsensusSummary(StrictModel):
    analysis_id: str = Field(pattern=ID_PATTERN)
    source_schema: Literal["twin_brain_report/2.0.0"] = (
        "twin_brain_report/2.0.0"
    )
    source_report_artifact_id: str = Field(pattern=ID_PATTERN)
    source_report_sha256: str = Field(pattern=SHA256_PATTERN)
    analysis_fingerprint_sha256: str = Field(pattern=SHA256_PATTERN)
    status: Literal["Green", "Yellow", "Red", "NoResult"]
    decision_quality: Literal["full", "limited", "no_result"]
    technical_agreement: Literal["full", "partial", "discordant"]
    manual_review_required: bool
    fusion_rule: Literal["safety_union_maximum_severity_no_veto"]
    probabilities_averaged: Literal[False] = False
    platelet_mse_directly_compared: Literal[False] = False
    immutable_by_llm: Literal[True] = True
    both_brains_completed: bool
    degraded_consensus: bool
    consensus_configuration: dict[str, JsonValue]
    wbc_formula: WBCFormulaSummary
    module_summaries: dict[str, JsonValue]
    detector_reconciliation: dict[str, JsonValue] | None
    reasons: list[StatusReason]
    technical_differences: list[dict[str, JsonValue]] = Field(default_factory=list)


class QualityWarning(StrictModel):
    code: str = Field(min_length=1, max_length=128)
    severity: Literal["info", "warning", "critical"]
    message: str = Field(min_length=1)
    observed: float | int | str | None = None
    required: float | int | str | None = None
    evidence_refs: list[str] = Field(default_factory=list)


class QualitySummary(StrictModel):
    analysis_id: str = Field(pattern=ID_PATTERN)
    overall_quality: Literal["adequate", "limited", "unusable", "unknown"]
    input_readable: bool
    analysis_completeness: Literal["complete", "degraded", "failed"]
    detector_adequacy: Literal["adequate", "limited", "unavailable"]
    formula_adequacy: Literal["adequate", "insufficient", "unavailable"]
    cell_counts: dict[str, int]
    unreadable_crop_count: int = Field(ge=0)
    warnings: list[QualityWarning] = Field(default_factory=list)
    focus_assessment_available: bool = False
    stain_assessment_available: bool = False
    exposure_assessment_available: bool = False


class AgentClaim(StrictModel):
    claim_id: str = Field(pattern=ID_PATTERN)
    text: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)


class AgentOpinion(StrictModel):
    agent_opinion_id: str = Field(pattern=ID_PATTERN)
    analysis_id: str = Field(pattern=ID_PATTERN)
    agent_role: Literal[
        "intake",
        "image_quality",
        "rbc_specialist",
        "wbc_specialist",
        "platelet_specialist",
        "history",
        "protocol_rag",
        "safety_validator",
        "report_writer",
        "case_orchestrator",
    ]
    agent_version: str
    state: Literal["completed", "failed", "blocked"]
    created_at: datetime
    input_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    claims: list[AgentClaim] = Field(default_factory=list)
    proposed_actions: list[str] = Field(default_factory=list)
    attempted_status_override: Literal[False] = False
    may_change_consensus_status: Literal[False] = False
    output_sha256: str = Field(pattern=SHA256_PATTERN)

    @field_validator("created_at")
    @classmethod
    def created_time_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="AgentOpinion.created_at")


class HumanCorrection(StrictModel):
    field_path: str = Field(min_length=1)
    model_value: JsonValue
    human_value: JsonValue
    reason_code: str = Field(min_length=1, max_length=128)


class HumanReview(StrictModel):
    human_review_id: str = Field(pattern=ID_PATTERN)
    analysis_id: str = Field(pattern=ID_PATTERN)
    reviewer_pseudonym: str = Field(pattern=ID_PATTERN)
    reviewer_role: Literal[
        "laboratory_specialist",
        "hematologist",
        "clinical_reviewer",
        "senior_adjudicator",
    ]
    created_at: datetime
    target_refs: list[str] = Field(min_length=1)
    action: Literal[
        "confirm",
        "reject",
        "relabel",
        "mark_unusable",
        "request_reanalysis",
        "escalate",
        "comment",
        "close_case",
    ]
    corrections: list[HumanCorrection] = Field(default_factory=list)
    comment: str | None = None
    adjudication_state: Literal["single_review", "adjudicated"]
    eligible_for_active_learning: bool = False
    supersedes_review_id: str | None = Field(default=None, pattern=ID_PATTERN)
    model_facts_modified: Literal[False] = False
    consensus_status_modified: Literal[False] = False

    @field_validator("created_at")
    @classmethod
    def created_time_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="HumanReview.created_at")

    @model_validator(mode="after")
    def active_learning_requires_adjudication(self) -> "HumanReview":
        if (
            self.eligible_for_active_learning
            and self.adjudication_state != "adjudicated"
        ):
            raise ValueError(
                "Only an adjudicated review may enter Active Learning"
            )
        return self


class AuditEvent(StrictModel):
    event_id: str = Field(pattern=ID_PATTERN)
    sequence: int = Field(ge=1)
    timestamp: datetime
    actor: ActorRef
    action: str = Field(min_length=1, max_length=128)
    target_refs: list[str] = Field(default_factory=list)
    details: dict[str, JsonValue] = Field(default_factory=dict)
    payload_sha256: str = Field(pattern=SHA256_PATTERN)
    previous_event_hash: str | None = Field(default=None, pattern=SHA256_PATTERN)
    event_hash: str = Field(pattern=SHA256_PATTERN)

    @field_validator("timestamp")
    @classmethod
    def timestamp_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="AuditEvent.timestamp")


class MigrationRecord(StrictModel):
    migration_id: str = Field(pattern=ID_PATTERN)
    from_schema_version: str
    to_schema_version: str
    migrator_id: str
    migrator_version: str
    input_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    output_bundle_sha256: str = Field(pattern=SHA256_PATTERN)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def created_time_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="MigrationRecord.created_at")


class BundleIntegrity(StrictModel):
    canonicalization: Literal["json_sort_keys_utf8_v1"] = (
        "json_sort_keys_utf8_v1"
    )
    hash_algorithm: Literal["SHA-256"] = "SHA-256"
    artifact_manifest_sha256: str = Field(pattern=SHA256_PATTERN)
    immutable_sections_sha256: str = Field(pattern=SHA256_PATTERN)
    audit_chain_head_sha256: str = Field(pattern=SHA256_PATTERN)
    bundle_content_sha256: str = Field(pattern=SHA256_PATTERN)
    previous_bundle_sha256: str | None = Field(
        default=None, pattern=SHA256_PATTERN
    )
    verification_status: Literal["verified"] = "verified"
    sealed_at: datetime
    signature: None = None

    @field_validator("sealed_at")
    @classmethod
    def sealed_time_must_be_aware(cls, value: datetime) -> datetime:
        return _require_timezone(value, field_name="BundleIntegrity.sealed_at")


class CanonicalCaseBundle(StrictModel):
    """Digital passport of one HemoScan laboratory case revision."""

    schema_name: Literal["hemoscan.case_bundle"] = SCHEMA_NAME
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    bundle_id: str = Field(pattern=ID_PATTERN)
    bundle_revision: int = Field(ge=1)
    case_id: str = Field(pattern=ID_PATTERN)
    sample_id: str = Field(pattern=ID_PATTERN)
    patient_pseudonym: str = Field(pattern=ID_PATTERN)
    tenant_id: str = Field(pattern=ID_PATTERN)
    analysis_id: str = Field(pattern=ID_PATTERN)
    created_at: datetime
    updated_at: datetime
    lifecycle_status: Literal[
        "created",
        "input_validated",
        "analysis_running",
        "brain_runs_complete",
        "consensus_complete",
        "awaiting_human_review",
        "review_in_progress",
        "reviewed",
        "closed",
        "failed",
        "archived",
    ]
    research_only: Literal[True] = True
    privacy: PrivacyPolicy
    input: CaseInput
    clinical_context: ClinicalContext
    artifacts: list[ArtifactRef] = Field(min_length=4)
    analysis_cycles: list[AnalysisCycle] = Field(min_length=1)
    model_runs: list[ModelRun] = Field(min_length=14, max_length=14)
    detections: list[DetectionObservation]
    cells_analysis: list[CellAnalysis]
    patches_analysis: list[PatchAnalysis]
    supervisor_summary: SupervisorSummary
    consensus_summary: ConsensusSummary
    quality_summary: QualitySummary
    agent_opinions: list[AgentOpinion] = Field(default_factory=list)
    human_reviews: list[HumanReview] = Field(default_factory=list)
    audit_log: list[AuditEvent] = Field(min_length=1)
    migrations: list[MigrationRecord] = Field(default_factory=list)
    extensions: dict[str, JsonValue] = Field(default_factory=dict)
    integrity: BundleIntegrity

    @field_validator("created_at", "updated_at")
    @classmethod
    def root_timestamps_must_be_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Case Bundle timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_semantic_references(self) -> "CanonicalCaseBundle":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot precede created_at")

        artifact_ids = [artifact.artifact_id for artifact in self.artifacts]
        model_run_ids = [run.model_run_id for run in self.model_runs]
        detection_ids = [row.detection_id for row in self.detections]
        cell_ids = [row.cell_id for row in self.cells_analysis]
        patch_ids = [row.patch_id for row in self.patches_analysis]
        evidence_ids = [
            evidence.evidence_id
            for cell in self.cells_analysis
            for evidence in cell.expert_assessments
        ] + [
            evidence.evidence_id
            for patch in self.patches_analysis
            for evidence in patch.expert_assessments
        ]
        opinion_ids = [row.agent_opinion_id for row in self.agent_opinions]
        review_ids = [row.human_review_id for row in self.human_reviews]
        event_ids = [row.event_id for row in self.audit_log]
        analysis_ids = [row.analysis_id for row in self.analysis_cycles]
        artifact_paths = [row.relative_path for row in self.artifacts]
        cell_display_ids = [row.display_id for row in self.cells_analysis]
        patch_display_ids = [row.display_id for row in self.patches_analysis]
        for label, values in (
            ("artifact", artifact_ids),
            ("artifact relative_path", artifact_paths),
            ("analysis", analysis_ids),
            ("model_run", model_run_ids),
            ("detection", detection_ids),
            ("cell", cell_ids),
            ("cell display", cell_display_ids),
            ("patch", patch_ids),
            ("patch display", patch_display_ids),
            ("evidence", evidence_ids),
            ("agent_opinion", opinion_ids),
            ("human_review", review_ids),
            ("audit_event", event_ids),
        ):
            if len(values) != len(set(values)):
                raise ValueError(f"Duplicate {label} IDs are forbidden")

        artifact_set = set(artifact_ids)
        artifact_by_id = {
            artifact.artifact_id: artifact for artifact in self.artifacts
        }
        run_by_id = {run.model_run_id: run for run in self.model_runs}
        detection_by_id = {
            detection.detection_id: detection for detection in self.detections
        }
        run_set = set(model_run_ids)
        detection_set = set(detection_ids)
        cell_set = set(cell_ids)
        patch_set = set(patch_ids)
        evidence_ref_set = (
            artifact_set
            | run_set
            | detection_set
            | cell_set
            | patch_set
            | set(evidence_ids)
        )
        if self.input.source_image_artifact_id not in artifact_set:
            raise ValueError("Input source image artifact does not exist")
        active_cycles = [cycle for cycle in self.analysis_cycles if cycle.active]
        if len(active_cycles) != 1 or active_cycles[0].analysis_id != self.analysis_id:
            raise ValueError(
                "Exactly one analysis cycle must be active and match analysis_id"
            )
        active_cycle = active_cycles[0]
        if any(cycle.source_image_sha256 != self.input.image_sha256 for cycle in self.analysis_cycles):
            raise ValueError("Every analysis cycle must reference the input image hash")
        if (
            active_cycle.state == "completed"
            and active_cycle.status != self.consensus_summary.status
        ):
            raise ValueError("Active analysis status must match consensus status")
        if (
            self.supervisor_summary.analysis_id != self.analysis_id
            or self.consensus_summary.analysis_id != self.analysis_id
            or self.quality_summary.analysis_id != self.analysis_id
        ):
            raise ValueError("All summaries must belong to active analysis_id")
        if len({run.model_number for run in self.model_runs}) != 14 or {
            run.model_number for run in self.model_runs
        } != EXPECTED_MODEL_NUMBERS:
            raise ValueError("Case Bundle v1 requires all 14 model numbers")
        if {run.brain_id for run in self.model_runs} != {
            "pytorch_brain",
            "keras_brain",
        }:
            raise ValueError("Both production brains are required")
        if any(run.analysis_id != self.analysis_id for run in self.model_runs):
            raise ValueError("All model runs must belong to active analysis_id")
        if any(
            run.source_report_artifact_id not in artifact_set
            for run in self.model_runs
        ):
            raise ValueError("Model run source report reference is unresolved")

        source_artifact = artifact_by_id[self.input.source_image_artifact_id]
        if source_artifact.kind != "source_image":
            raise ValueError("Input must reference a source_image artifact")
        if source_artifact.sha256 != self.input.image_sha256:
            raise ValueError("Input image SHA-256 differs from source artifact")
        source_metadata = source_artifact.image_metadata
        if source_metadata is None:
            raise ValueError("Source image artifact requires image metadata")
        if (
            source_metadata.width_px != self.input.width_px
            or source_metadata.height_px != self.input.height_px
            or source_metadata.channels != self.input.channels
            or source_metadata.color_space != self.input.color_space
            or source_metadata.pixel_tensor_sha256
            != self.input.decoded_pixel_sha256
        ):
            raise ValueError("Input image metadata differs from source artifact")
        for artifact in self.artifacts:
            if artifact.parent_artifact_id is not None:
                if artifact.parent_artifact_id not in artifact_set:
                    raise ValueError("Artifact parent reference is unresolved")
                if artifact.parent_artifact_id == artifact.artifact_id:
                    raise ValueError("Artifact cannot be its own parent")
        twin_artifact = artifact_by_id.get(active_cycle.twin_report_artifact_id)
        if twin_artifact is None or twin_artifact.kind != "twin_brain_report":
            raise ValueError("Active analysis must reference a Twin Brain report")
        if (
            active_cycle.twin_report_artifact_id
            != self.consensus_summary.source_report_artifact_id
        ):
            raise ValueError(
                "Active analysis and consensus must reference the same report"
            )

        for run in self.model_runs:
            if (
                run.registry_sha256 != active_cycle.model_registry_sha256
                or run.deployment_policy_sha256
                != active_cycle.deployment_policy_sha256
            ):
                raise ValueError(
                    f"{run.model_run_id} governance hashes differ from active analysis"
                )
            report_artifact = artifact_by_id[run.source_report_artifact_id]
            expected_kind = (
                "pytorch_brain_report"
                if run.brain_id == "pytorch_brain"
                else "keras_brain_report"
            )
            if report_artifact.kind != expected_kind:
                raise ValueError(
                    f"{run.model_run_id} must reference {expected_kind}"
                )
            if report_artifact.sha256 != run.source_report_sha256:
                raise ValueError(
                    f"{run.model_run_id} source report SHA-256 mismatch"
                )

        width, height = self.input.width_px, self.input.height_px
        for detection in self.detections:
            if detection.model_run_id not in run_set:
                raise ValueError("Detection references an unknown model run")
            detector_run = run_by_id[detection.model_run_id]
            if (
                detection.analysis_id != self.analysis_id
                or detector_run.expert_role != "detector"
                or detector_run.brain_id != detection.brain_id
            ):
                raise ValueError(
                    "Detection provenance must match its detector model run"
                )
            x1, y1, x2, y2 = detection.bbox_xyxy
            if x2 > width or y2 > height:
                raise ValueError("Detection bbox exceeds source image bounds")
        for cell in self.cells_analysis:
            if cell.analysis_id != self.analysis_id:
                raise ValueError("Cell must belong to active analysis_id")
            x1, y1, x2, y2 = cell.canonical_bbox_xyxy
            if x2 > width or y2 > height:
                raise ValueError("Cell bbox exceeds source image bounds")
            if cell.crop_artifact_id not in artifact_set:
                raise ValueError("Cell crop artifact reference is unresolved")
            crop_artifact = artifact_by_id[cell.crop_artifact_id]
            if (
                crop_artifact.kind != "cell_crop"
                or crop_artifact.parent_artifact_id
                != self.input.source_image_artifact_id
                or crop_artifact.image_metadata is None
                or crop_artifact.image_metadata.pixel_tensor_sha256
                != cell.canonical_pixel_tensor_sha256
            ):
                raise ValueError("Cell crop artifact provenance is invalid")
            if cell.detector_evidence.pytorch_detection_id not in {
                None,
                *detection_set,
            } or cell.detector_evidence.keras_detection_id not in {
                None,
                *detection_set,
            }:
                raise ValueError("Cell detector evidence is unresolved")
            referenced_detection_ids = [
                detection_id
                for detection_id in (
                    cell.detector_evidence.pytorch_detection_id,
                    cell.detector_evidence.keras_detection_id,
                )
                if detection_id is not None
            ]
            for detection_id in referenced_detection_ids:
                detection = detection_by_id[detection_id]
                if (
                    cell.detector_evidence.support != "native_class_conflict"
                    and detection.class_name != cell.canonical_type
                ):
                    raise ValueError(
                        "Cell detector class must match canonical cell type"
                    )
            allowed_roles = {
                "RBC": {"sickle", "oval"},
                "WBC": {"leukemia", "wbc_formula"},
                "Platelets": {"platelets"},
            }[cell.canonical_type]
            for evidence in cell.expert_assessments:
                if evidence.model_run_id not in run_set:
                    raise ValueError("Cell evidence references an unknown model run")
                evidence_run = run_by_id[evidence.model_run_id]
                if (
                    evidence.analysis_id != self.analysis_id
                    or evidence.brain_id != evidence_run.brain_id
                    or evidence.expert_role != evidence_run.expert_role
                    or evidence.expert_role not in allowed_roles
                ):
                    raise ValueError("Cell evidence provenance is inconsistent")
            if any(patch_id not in patch_set for patch_id in cell.related_patch_ids):
                raise ValueError("Cell related patch reference is unresolved")
        for patch in self.patches_analysis:
            if patch.analysis_id != self.analysis_id:
                raise ValueError("Patch must belong to active analysis_id")
            x1, y1, x2, y2 = patch.bbox_xyxy
            if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                raise ValueError("Patch bbox must have positive area")
            if x2 > width or y2 > height:
                raise ValueError("Patch bbox exceeds source image bounds")
            if patch.crop_artifact_id not in artifact_set:
                raise ValueError("Patch crop artifact reference is unresolved")
            patch_artifact = artifact_by_id[patch.crop_artifact_id]
            if (
                patch_artifact.kind != "anemia_patch"
                or patch_artifact.parent_artifact_id
                != self.input.source_image_artifact_id
                or patch_artifact.image_metadata is None
                or patch_artifact.image_metadata.pixel_tensor_sha256
                != patch.canonical_pixel_tensor_sha256
            ):
                raise ValueError("Patch crop artifact provenance is invalid")
            if any(cell_id not in cell_set for cell_id in patch.related_cell_ids):
                raise ValueError("Patch related cell reference is unresolved")
            for evidence in patch.expert_assessments:
                if evidence.model_run_id not in run_set:
                    raise ValueError("Patch evidence references an unknown model run")
                evidence_run = run_by_id[evidence.model_run_id]
                if (
                    evidence.analysis_id != self.analysis_id
                    or evidence.brain_id != evidence_run.brain_id
                    or evidence.expert_role != "anemia"
                    or evidence_run.expert_role != "anemia"
                ):
                    raise ValueError("Patch evidence provenance is inconsistent")

        for brain in (
            self.supervisor_summary.pytorch,
            self.supervisor_summary.keras,
        ):
            if brain.source_report_artifact_id not in artifact_set:
                raise ValueError("Supervisor report artifact is unresolved")
            report_artifact = artifact_by_id[brain.source_report_artifact_id]
            expected_kind = (
                "pytorch_brain_report"
                if brain.brain_id == "pytorch_brain"
                else "keras_brain_report"
            )
            if (
                report_artifact.kind != expected_kind
                or report_artifact.sha256 != brain.source_report_sha256
            ):
                raise ValueError("Supervisor report artifact provenance is invalid")
            for reason in brain.reasons:
                if any(ref not in evidence_ref_set for ref in reason.evidence_refs):
                    raise ValueError("Supervisor reason evidence is unresolved")
        if (
            self.consensus_summary.source_report_artifact_id
            not in artifact_set
        ):
            raise ValueError("Consensus report artifact is unresolved")
        consensus_artifact = artifact_by_id[
            self.consensus_summary.source_report_artifact_id
        ]
        if (
            consensus_artifact.kind != "twin_brain_report"
            or consensus_artifact.sha256
            != self.consensus_summary.source_report_sha256
        ):
            raise ValueError("Consensus report artifact provenance is invalid")
        for reason in self.consensus_summary.reasons:
            if any(ref not in evidence_ref_set for ref in reason.evidence_refs):
                raise ValueError("Consensus reason evidence is unresolved")
        for warning in self.quality_summary.warnings:
            if any(ref not in evidence_ref_set for ref in warning.evidence_refs):
                raise ValueError("Quality warning evidence is unresolved")

        for opinion in self.agent_opinions:
            if opinion.analysis_id != self.analysis_id:
                raise ValueError("Agent opinion must belong to active analysis_id")
            for claim in opinion.claims:
                if any(ref not in evidence_ref_set for ref in claim.evidence_refs):
                    raise ValueError("Agent claim evidence is unresolved")
        review_target_set = evidence_ref_set | set(opinion_ids) | set(review_ids)
        for review in self.human_reviews:
            if review.analysis_id != self.analysis_id:
                raise ValueError("Human review must belong to active analysis_id")
            if any(ref not in review_target_set for ref in review.target_refs):
                raise ValueError("Human review target is unresolved")
            if review.supersedes_review_id is not None:
                if (
                    review.supersedes_review_id not in review_ids
                    or review.supersedes_review_id == review.human_review_id
                ):
                    raise ValueError("Human review supersedes reference is invalid")

        pt_status = self.supervisor_summary.pytorch.provisional_status
        keras_status = self.supervisor_summary.keras.provisional_status
        final_status = self.consensus_summary.status
        if "Red" in {pt_status, keras_status} and final_status != "Red":
            raise ValueError("Any valid brain Red must remain final Red")
        non_null_brain_statuses = [
            status for status in (pt_status, keras_status) if status is not None
        ]
        if final_status in STATUS_ORDER and any(
            STATUS_ORDER[final_status] < STATUS_ORDER[status]
            for status in non_null_brain_statuses
        ):
            raise ValueError("Consensus cannot downgrade a brain status")
        both_completed = (
            self.supervisor_summary.pytorch.state == "completed"
            and self.supervisor_summary.keras.state == "completed"
        )
        if self.consensus_summary.both_brains_completed != both_completed:
            raise ValueError("both_brains_completed does not match brain states")
        if self.consensus_summary.degraded_consensus == both_completed:
            raise ValueError("degraded_consensus does not match brain completion")
        if final_status == "NoResult" and any(
            brain.state == "completed"
            for brain in (
                self.supervisor_summary.pytorch,
                self.supervisor_summary.keras,
            )
        ):
            raise ValueError("NoResult requires both brains to be unavailable")
        if final_status != "NoResult" and self.consensus_summary.decision_quality == "no_result":
            raise ValueError("decision_quality=no_result requires NoResult status")
        if final_status == "NoResult" and self.consensus_summary.decision_quality != "no_result":
            raise ValueError("NoResult requires decision_quality=no_result")
        if final_status != "Green" and not self.consensus_summary.manual_review_required:
            raise ValueError("Non-Green status requires manual review")
        if final_status == "Green":
            if (
                pt_status != "Green"
                or keras_status != "Green"
                or not self.consensus_summary.both_brains_completed
                or self.consensus_summary.decision_quality != "full"
                or self.consensus_summary.technical_agreement != "full"
            ):
                raise ValueError(
                    "Green requires two complete, adequate and concordant brains"
                )

        if self.lifecycle_status == "reviewed" and not self.human_reviews:
            raise ValueError("Reviewed lifecycle requires a human review")
        return self
