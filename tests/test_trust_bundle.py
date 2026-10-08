"""Trust Layer on a Case Bundle: the server twin of frontend/src/lib/trust.ts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.trust.bundle import (  # noqa: E402
    assessment_sets,
    bundle_summary,
    conformal_set,
    load_calibration,
    probability_vector,
)

CAL = load_calibration()
ALPHA = CAL["default_alpha"]
VECTORS = json.loads((PROJECT_ROOT / "configs" / "trust_vectors.json").read_text(encoding="utf-8"))


def _assessment(brain: str, role: str, scores: dict, state: str = "completed") -> dict:
    return {"brain_id": brain, "expert_role": role, "scores": scores, "state": state}


def test_bundle_rule_matches_the_numpy_rule_on_every_shared_vector():
    """Same vectors the TypeScript check uses: three implementations, one answer."""
    for role, rows in VECTORS["models"].items():
        for row in rows:
            for alpha, expected in row["expected"].items():
                assert conformal_set(CAL, role, row["scores"], alpha)["labels"] == expected


def test_a_two_class_head_stored_with_one_class_is_completed():
    assert probability_vector(["all", "hem"], {"all": 0.7}) == {"all": 0.7, "hem": pytest.approx(0.3)}
    assert probability_vector(["a", "b", "c"], {"a": 0.7}) is None
    assert probability_vector(["all", "hem"], {"all": float("nan")}) is None


def test_only_completed_keras_assessments_get_a_set():
    assert assessment_sets(CAL, _assessment("pytorch_brain", "leukemia", {"all": 0.6}), ALPHA) == []
    assert assessment_sets(CAL, _assessment("keras_brain", "leukemia", {"all": 0.6}, "failed"), ALPHA) == []
    rbc = assessment_sets(CAL, _assessment("keras_brain", "rbc_shape", {"sickle": 0.01, "oval": 0.02}), ALPHA)
    assert [s["role"] for s in rbc] == ["sickle", "oval"]


def _ambiguous_all_probability() -> float:
    """A P(all) the current calibration puts in both classes' sets (the band
    moves when the model is retrained, so the test asks the calibration)."""
    for k in range(1, 1000):
        p = k / 1000
        if len(conformal_set(CAL, "leukemia", {"all": p, "hem": 1 - p}, ALPHA)["labels"]) == 2:
            return p
    pytest.fail("the leukemia calibration has no ambiguous band")


def test_summary_counts_cells_and_anemia_patches():
    bundle = {
        "cells_analysis": [
            # a probability inside both leukemia thresholds -> {all, hem}
            {"expert_assessments": [_assessment("keras_brain", "leukemia", {"all": _ambiguous_all_probability()})]},
            # a confident call
            {"expert_assessments": [_assessment("keras_brain", "leukemia", {"all": 0.999})]},
            {"expert_assessments": [_assessment("pytorch_brain", "leukemia", {"all": 0.5})]},
        ],
        "patches_analysis": [
            {"expert_assessments": [_assessment("keras_brain", "anemia", {"Anemic": 0.5, "Healthy": 0.5})]},
        ],
    }
    summary = bundle_summary(bundle, CAL)
    rows = {m["role"]: m for m in summary["modules"]}
    assert rows["leukemia"] == {"role": "leukemia", "label": "ALL-like сигнал", "total": 2, "ambiguous": 1}
    assert rows["anemia"]["total"] == 1 and rows["anemia"]["ambiguous"] == 1
    assert summary["level_percent"] == 95


def test_a_bundle_without_keras_outputs_has_no_modules():
    assert bundle_summary({"cells_analysis": [], "patches_analysis": []}, CAL)["modules"] == []


REAL = PROJECT_ROOT / "reports" / "case_bundles" / "CASE-2026-000001" / "revision_0001" / "case_bundle.json"


@pytest.mark.skipif(not REAL.exists(), reason="sample Case Bundle not present")
def test_real_bundle_counts_every_keras_output_once():
    bundle = json.loads(REAL.read_text(encoding="utf-8"))
    summary = bundle_summary(bundle, CAL)
    keras = [
        a
        for unit in [*bundle["cells_analysis"], *bundle["patches_analysis"]]
        for a in unit["expert_assessments"]
        if a["brain_id"] == "keras_brain" and a["state"] == "completed" and a["expert_role"] in CAL["models"]
    ]
    per_role = {}
    for a in keras:
        per_role[a["expert_role"]] = per_role.get(a["expert_role"], 0) + 1
    assert {m["role"]: m["total"] for m in summary["modules"]} == per_role
    assert all(0 <= m["ambiguous"] <= m["total"] for m in summary["modules"])
