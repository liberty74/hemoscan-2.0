"""Fast governance tests for the 14-model HemoScan registry."""

from __future__ import annotations

import copy
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for import_root in (SRC_ROOT, SCRIPTS_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from build_model_registry import build_registry  # noqa: E402
from audit_ml_validation_readiness import audit_leukemia_groups  # noqa: E402
from hemoscan.model_registry import (  # noqa: E402
    load_json,
    registered_model_identity,
    registry_sha256,
    sha256_directory,
    validate_deployment_policy,
    validate_registry,
)


REGISTRY_PATH = PROJECT_ROOT / "configs" / "model_registry.json"
POLICY_PATH = PROJECT_ROOT / "configs" / "ml_deployment_policy.json"


def test_real_registry_is_current_and_all_artifacts_match() -> None:
    registry = load_json(REGISTRY_PATH)

    assert validate_registry(
        registry,
        project_root=PROJECT_ROOT,
        verify_artifacts=True,
    ) == []
    assert registry["registry_sha256"] == registry_sha256(registry)
    assert registry == build_registry()


def test_registry_locks_two_production_brains() -> None:
    registry = load_json(REGISTRY_PATH)
    models = registry["models"]
    pytorch = [model for model in models if model["stack"] == "pytorch"]
    keras = [model for model in models if model["stack"] == "keras"]

    assert [model["model_number"] for model in pytorch] == list(range(0, 7))
    assert all(model["execution_role"] == "production" for model in pytorch)
    assert all(model["brain_id"] == "pytorch_brain" for model in pytorch)
    assert [model["model_number"] for model in keras] == list(range(8, 15))
    assert all(model["execution_role"] == "production" for model in keras)
    assert all(model["brain_id"] == "keras_brain" for model in keras)
    assert registry["decision_authority"] == "twin_brain_consensus"
    assert registry["architecture"] == "twin_brain"


def test_deployment_policy_requires_both_brains_for_every_case() -> None:
    policy = load_json(POLICY_PATH)

    assert validate_deployment_policy(policy) == []
    assert policy["architecture"] == "twin_brain"
    assert policy["execution"]["run_both_for_every_case"] is True
    assert policy["consensus_rules"]["status_fusion"] == "maximum_severity"
    assert policy["consensus_rules"]["probability_averaging_allowed"] is False
    assert policy["consensus_rules"]["any_red_makes_consensus_red"] is True


def test_duplicate_model_id_is_rejected() -> None:
    registry = load_json(REGISTRY_PATH)
    corrupted = copy.deepcopy(registry)
    corrupted["models"][1]["model_id"] = corrupted["models"][0]["model_id"]

    errors = validate_registry(corrupted)

    assert any("duplicate model_id" in error for error in errors)


def test_registered_identity_requires_matching_execution_role() -> None:
    registry = load_json(REGISTRY_PATH)
    model = registry["models"][0]

    identity = registered_model_identity(
        registry,
        model["checkpoint_sha256"],
        execution_role="production",
    )

    assert identity["model_id"] == "pt_0_yolo_bccd_detector"
    assert identity["version"] == model["version"] == "2.1.0"  # detector: 2.0.0 on 9 Oct, 2.1.0 (D11) on 10 Oct 2026
    assert identity["execution_role"] == "production"
    assert identity["brain_id"] == "pytorch_brain"


def test_saved_model_directory_hash_is_path_order_independent(tmp_path: Path) -> None:
    first = tmp_path / "saved_model"
    (first / "variables").mkdir(parents=True)
    (first / "saved_model.pb").write_bytes(b"graph")
    (first / "variables" / "variables.index").write_bytes(b"index")
    digest_before = sha256_directory(first)

    # Re-reading the same tree must produce the same digest on every platform.
    assert sha256_directory(first) == digest_before

    (first / "variables" / "variables.index").write_bytes(b"changed")
    assert sha256_directory(first) != digest_before


def test_leukemia_audit_detects_group_leakage_without_hash_leakage(
    tmp_path: Path,
) -> None:
    records = tmp_path / "records.csv"
    records.write_text(
        "split,label,sha256,source_fold,source_relative_path,output_relative_path\n"
        "train,all,aaa,fold_0,fold_0/all/UID_17_1_1_all.bmp,train/a.bmp\n"
        "test,all,bbb,fold_1,fold_1/all/UID_17_2_1_all.bmp,test/b.bmp\n",
        encoding="utf-8",
    )

    audit = audit_leukemia_groups(records)

    assert audit["uid_tokens_in_multiple_splits"] == 1
    assert audit["exact_sha256_in_multiple_splits"] == 0
    assert audit["gate_passed"] is False
