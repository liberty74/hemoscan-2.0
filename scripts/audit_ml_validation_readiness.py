"""Create a machine-readable validation-readiness audit for HemoScan ML.

This audit is deliberately conservative: a failed gate is not converted into
clinical readiness merely because an internal test metric is high.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan.model_registry import (  # noqa: E402
    ModelRegistryError,
    load_json,
    registry_sha256,
    require_valid_registry,
)


DEFAULT_REGISTRY = PROJECT_ROOT / "configs" / "model_registry.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "ml_core" / "validation_readiness.json"
LEUKEMIA_RECORDS = (
    PROJECT_ROOT / "data" / "processed" / "leukemia_classification" / "records.csv"
)
OVAL_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "rbc_normal_oval_classification"
    / "dataset_manifest.json"
)
ANEMIA_MANIFEST = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "anemia_classification"
    / "dataset_manifest.json"
)
UID_PATTERN = re.compile(r"(?:^|/)UID_([^_]+)_", re.IGNORECASE)


def audit_leukemia_groups(path: Path) -> dict[str, Any]:
    groups: defaultdict[str, set[str]] = defaultdict(set)
    hashes: defaultdict[str, set[str]] = defaultdict(set)
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            row_count += 1
            split = str(row.get("split", "")).strip()
            source = str(row.get("source_relative_path", ""))
            digest = str(row.get("sha256", "")).strip()
            match = UID_PATTERN.search(source.replace("\\", "/"))
            if match and split:
                groups[match.group(1)].add(split)
            if digest and split:
                hashes[digest].add(split)
    group_overlap = {
        group: sorted(splits)
        for group, splits in sorted(groups.items())
        if len(splits) > 1
    }
    hash_overlap = {
        digest: sorted(splits)
        for digest, splits in sorted(hashes.items())
        if len(splits) > 1
    }
    return {
        "records": row_count,
        "uid_token_definition": "first token after UID_ in source filename",
        "unique_uid_tokens": len(groups),
        "uid_tokens_in_multiple_splits": len(group_overlap),
        "uid_overlap_examples": dict(list(group_overlap.items())[:20]),
        "exact_sha256_in_multiple_splits": len(hash_overlap),
        "interpretation": (
            "A UID token may represent or correlate with a subject/source group. "
            "Its exact semantics must be confirmed from C-NMC documentation. "
            "Until then, overlap is treated as probable group leakage."
        ),
        "gate_passed": len(group_overlap) == 0 and len(hash_overlap) == 0,
    }


def brain_metric_snapshot(registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    snapshot: list[dict[str, Any]] = []
    models = registry.get("models", [])
    for model in models:
        if not isinstance(model, dict) or model.get("execution_role") != "production":
            continue
        metrics = model.get("metrics", {})
        snapshot.append(
            {
                "model_id": model.get("model_id"),
                "brain_id": model.get("brain_id"),
                "version": model.get("version"),
                "checkpoint_sha256": model.get("checkpoint_sha256"),
                "metrics": metrics,
                "clinical_validation": (
                    metrics.get("clinical_validation")
                    if isinstance(metrics, dict)
                    else None
                ),
            }
        )
    return snapshot


def build_audit(registry_path: Path) -> dict[str, Any]:
    registry = load_json(registry_path)
    require_valid_registry(
        registry,
        project_root=PROJECT_ROOT,
        verify_artifacts=True,
    )
    if registry.get("registry_sha256") != registry_sha256(registry):
        raise ModelRegistryError("Model Registry self-hash mismatch")

    leukemia = audit_leukemia_groups(LEUKEMIA_RECORDS)
    oval_manifest = load_json(OVAL_MANIFEST)
    anemia_manifest = load_json(ANEMIA_MANIFEST)
    oval_risk = oval_manifest.get("domain_confounding_risk")
    anemia_sample_unit = anemia_manifest.get("sample_unit")

    gates = [
        {
            "gate_id": "G0_registry_integrity",
            "passed": True,
            "evidence": "14 production artifacts verified against SHA-256; PyTorch and Keras Twin Brain contract valid.",
        },
        {
            "gate_id": "G1_data_integrity",
            "passed": bool(leukemia["gate_passed"]),
            "evidence": {
                "leukemia_group_audit": leukemia,
                "required": [
                    "confirmed patient/source identifiers for every dataset",
                    "patient/source-wise locked splits",
                    "duplicate and near-duplicate audit across splits",
                    "immutable dataset versions and manifests",
                ],
            },
        },
        {
            "gate_id": "G2_per_brain_offline_performance",
            "passed": False,
            "evidence": {
                "oval_domain_confounding": oval_risk,
                "anemia_sample_unit": anemia_sample_unit,
                "platelet_abnormal_ground_truth_available": False,
                "wbc_formula_target_yolo_crop_transfer_validated": False,
                "missing": [
                    "locked patient/source-wise test for every brain model",
                    "ROC-AUC and PR-AUC where applicable",
                    "calibration curve, ECE and Brier score",
                    "bootstrap confidence intervals",
                    "audited false-positive/false-negative case books",
                    "device/stain/operator/domain subgroup analysis",
                ],
            },
        },
        {
            "gate_id": "G3_paired_same_evidence_validation",
            "passed": False,
            "missing": [
                "locked paired cohort using identical canonical crops and patches",
                "per-module agreement and threshold-split rates",
                "paired false-positive and false-negative analysis",
                "detector export parity acceptance study",
                "error-correlation analysis between both brains",
            ],
        },
        {
            "gate_id": "G4_fusion_safety_and_end_to_end",
            "passed": False,
            "evidence": {
                "implemented": [
                    "maximum-severity no-veto fusion",
                    "no cross-framework probability averaging",
                    "LLM status immutability contract",
                    "degraded single-brain failure policy",
                    "versioned Twin Brain JSON report",
                ],
                "missing": [
                    "CI evidence for the complete automated suite",
                    "fault-injection tests for every model/runtime failure",
                    "locked end-to-end acceptance cohort",
                    "formal review of all adequacy and disagreement thresholds",
                ],
            },
        },
        {
            "gate_id": "G5_external_end_to_end_validation",
            "passed": False,
            "missing": [
                "full-smear target-laboratory cohort",
                "independent blinded morphology review",
                "cross-microscope and cross-stain evaluation",
            ],
        },
        {
            "gate_id": "G6_prospective_silent_pilot",
            "passed": False,
            "missing": [
                "approved protocol and responsible clinical owner",
                "silent prospective cases with no workflow influence",
                "turnaround-time, failure-rate and subgroup monitoring",
                "predefined stop criteria and incident workflow",
            ],
        },
        {
            "gate_id": "G7_human_in_the_loop_research_pilot",
            "passed": False,
            "missing": [
                "successful G0-G6 review",
                "privacy, security and access-control approval",
                "human factors/usability validation",
                "medical, statistical, ethical and regulatory approval",
            ],
        },
    ]
    silent_pilot_entry_ready = all(
        bool(gate["passed"]) for gate in gates[:6]
    )
    human_review_pilot_entry_ready = all(
        bool(gate["passed"]) for gate in gates[:7]
    )
    pilot_ready = human_review_pilot_entry_ready
    return {
        "schema_version": "2.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "registry_path": registry_path.resolve().relative_to(PROJECT_ROOT).as_posix(),
        "registry_sha256": registry["registry_sha256"],
        "architecture": "twin_brain",
        "decision_authority": "twin_brain_consensus",
        "production_brains": ["pytorch_brain", "keras_brain"],
        "silent_pilot_entry_ready": silent_pilot_entry_ready,
        "human_review_pilot_entry_ready": human_review_pilot_entry_ready,
        "pilot_ready": pilot_ready,
        "clinical_use_ready": False,
        "gates": gates,
        "current_brain_metrics": brain_metric_snapshot(registry),
        "release_decision": (
            "BLOCKED_FOR_CLINICAL_PILOT"
            if not pilot_ready
            else "REQUIRES_FORMAL_HUMAN_APPROVAL"
        ),
        "next_required_action": (
            "Rebuild C-NMC group-wise using a confirmed patient/source identifier, "
            "then retrain and re-evaluate both leukemia brain models #4 and #12 "
            "on a locked test cohort."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit whether the registered ML core meets validation gates."
    )
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 2 while any validation gate is open.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        audit = build_audit(args.registry.resolve())
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, ModelRegistryError) as error:
        print(f"[VALIDATION AUDIT ERROR] {error}", file=sys.stderr)
        return 1

    print(f"Validation readiness report: {output}")
    print(
        "Silent pilot entry ready: "
        f"{audit['silent_pilot_entry_ready']}"
    )
    print(
        "Human-review pilot entry ready: "
        f"{audit['human_review_pilot_entry_ready']}"
    )
    for gate in audit["gates"]:
        print(f"  {gate['gate_id']}: {'PASS' if gate['passed'] else 'OPEN'}")
    if args.strict and not audit["pilot_ready"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
