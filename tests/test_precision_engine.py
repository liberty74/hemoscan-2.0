"""Precision Engine: interval mathematics and the derived bundle report."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.precision import (  # noqa: E402
    clopper_pearson_interval,
    detection_sample_size,
    max_undetected_prevalence,
    poisson_interval,
    precision_report,
    required_sample_size,
    wilson_interval,
    z_value,
)

VECTORS = json.loads(
    (PROJECT_ROOT / "configs" / "precision_test_vectors.json").read_text(encoding="utf-8")
)
TOL = VECTORS["tolerance"]


def test_z_value_matches_reference():
    assert z_value(0.95) == pytest.approx(VECTORS["z_value"], abs=TOL)


@pytest.mark.parametrize("row", VECTORS["wilson"])
def test_wilson_reference_values(row):
    low, high = wilson_interval(row["k"], row["n"])
    assert low == pytest.approx(row["low"], abs=TOL)
    assert high == pytest.approx(row["high"], abs=TOL)


@pytest.mark.parametrize("row", VECTORS["clopper_pearson"])
def test_clopper_pearson_reference_values(row):
    low, high = clopper_pearson_interval(row["k"], row["n"])
    assert low == pytest.approx(row["low"], abs=TOL)
    assert high == pytest.approx(row["high"], abs=TOL)


@pytest.mark.parametrize("row", VECTORS["poisson"])
def test_poisson_reference_values(row):
    low, high = poisson_interval(row["k"])
    assert low == pytest.approx(row["low"], abs=TOL)
    assert high == pytest.approx(row["high"], abs=TOL)


@pytest.mark.parametrize("row", VECTORS["required_sample_size"])
def test_required_sample_size_reference_values(row):
    assert required_sample_size(row["proportion"], row["half_width"]) == row["n"]


@pytest.mark.parametrize("row", VECTORS["detection_sample_size"])
def test_detection_sample_size_reference_values(row):
    assert detection_sample_size(row["prevalence"]) == row["n"]


@pytest.mark.parametrize("row", VECTORS["max_undetected_prevalence"])
def test_max_undetected_prevalence_reference_values(row):
    assert max_undetected_prevalence(row["n"]) == pytest.approx(row["value"], abs=TOL)


def test_intervals_always_contain_the_point_estimate_and_stay_in_range():
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(1, 800)
        k = rng.randint(0, n)
        for low, high in (wilson_interval(k, n), clopper_pearson_interval(k, n)):
            assert 0.0 <= low <= k / n <= high <= 1.0


def test_exact_interval_matches_closed_form_at_zero_events():
    # At k = 0 the Clopper-Pearson upper bound has the closed form
    # 1 - (alpha/2)^(1/n); the bisection solver must reproduce it.
    for n in (5, 17, 60, 300):
        assert clopper_pearson_interval(0, n)[1] == pytest.approx(
            1.0 - 0.025 ** (1.0 / n), abs=1e-9
        )


def test_wider_confidence_gives_wider_interval():
    assert (
        wilson_interval(12, 80, 0.99)[1] - wilson_interval(12, 80, 0.99)[0]
        > wilson_interval(12, 80, 0.95)[1] - wilson_interval(12, 80, 0.95)[0]
    )


def test_wilson_interval_coverage_is_close_to_nominal():
    """Simulated coverage, the property the display interval is chosen for."""

    rng = random.Random(2026)
    for true_p, n in ((0.05, 100), (0.3, 50), (0.5, 20)):
        covered = 0
        trials = 2000
        for _ in range(trials):
            k = sum(rng.random() < true_p for _ in range(n))
            low, high = wilson_interval(k, n)
            covered += low <= true_p <= high
        assert covered / trials > 0.91


def test_poisson_interval_rejects_negative_counts():
    with pytest.raises(ValueError):
        poisson_interval(-1)


def test_invalid_counts_are_rejected():
    with pytest.raises(ValueError):
        wilson_interval(5, 3)
    with pytest.raises(ValueError):
        required_sample_size(0.3, 0.0)


# ---------------------------------------------------------------- the report


def _assessment(brain: str, role: str, key: str, score: float, threshold: float = 0.5):
    return {
        "evidence_id": f"EV-{brain}-{key}",
        "model_run_id": "MR",
        "brain_id": brain,
        "expert_role": role,
        "state": "completed",
        "scores": {key: score},
        "thresholds": {key: threshold},
        "decision": "candidate" if score >= threshold else "below_threshold",
    }


def _rbc(index: int, *, sickle_pt: float, sickle_kr: float):
    return {
        "cell_id": f"RBC_{index:04d}",
        "canonical_type": "RBC",
        "canonical_bbox_xyxy": [0, 0, 10, 10],
        "expert_assessments": [
            _assessment("pytorch_brain", "rbc_shape", "sickle", sickle_pt),
            _assessment("keras_brain", "rbc_shape", "sickle", sickle_kr),
            _assessment("pytorch_brain", "rbc_shape", "oval", 0.01),
            _assessment("keras_brain", "rbc_shape", "oval", 0.02),
        ],
    }


def _bundle(*, rbc_flags, wbc=0, platelets=0, formula=None):
    cells = [
        _rbc(i, sickle_pt=pt, sickle_kr=kr) for i, (pt, kr) in enumerate(rbc_flags)
    ]
    cells += [
        {"cell_id": f"WBC_{i}", "canonical_type": "WBC", "expert_assessments": []}
        for i in range(wbc)
    ]
    cells += [
        {"cell_id": f"PLT_{i}", "canonical_type": "Platelets", "expert_assessments": []}
        for i in range(platelets)
    ]
    return {
        "case_id": "CASE-TEST",
        "cells_analysis": cells,
        "consensus_summary": {
            "status": "Yellow",
            "wbc_formula": formula
            or {
                "classes": ["Lymphocyte", "Neutrophil"],
                "denominator": 0,
                "class_counts": {"Lymphocyte": 0, "Neutrophil": 0},
            },
        },
        "integrity": {"bundle_content_sha256": "f" * 64},
    }


def test_report_counts_signals_per_brain_and_as_safety_union():
    bundle = _bundle(
        rbc_flags=[(0.9, 0.1), (0.2, 0.8), (0.9, 0.9), (0.1, 0.1)],
    )
    report = precision_report(bundle)
    sickle = next(item for item in report["rbc_signals"] if item["signal"] == "sickle")

    assert sickle["per_brain"]["pytorch_brain"]["count"] == 2
    assert sickle["per_brain"]["keras_brain"]["count"] == 2
    # One brain is enough for the union; both are required for agreement.
    assert sickle["union"]["count"] == 3
    assert sickle["both_brains"]["count"] == 1
    assert sickle["union"]["denominator"] == 4


def test_report_never_averages_probabilities():
    # 0.6 and 0.3 average to 0.45 < 0.5, yet the PyTorch positive must count.
    report = precision_report(_bundle(rbc_flags=[(0.6, 0.3)]))
    sickle = report["rbc_signals"][0]
    assert sickle["union"]["count"] == 1


def test_formula_with_no_denominator_is_insufficient_with_field_estimate():
    report = precision_report(_bundle(rbc_flags=[(0.1, 0.1)] * 17, wbc=1, platelets=1))
    formula = report["wbc_formula"]
    assert formula["status"] == "insufficient"
    assert formula["wbc_in_this_field"] == 1
    assert formula["additional_fields_for_manual_standard"] == 100
    assert report["overall"]["status"] == "insufficient"
    assert "формула" in report["overall"]["headline"].lower()


def test_formula_with_many_cells_can_be_adequate():
    formula = {
        "classes": ["Lymphocyte", "Neutrophil"],
        "denominator": 1000,
        "class_counts": {"Lymphocyte": 300, "Neutrophil": 700},
    }
    report = precision_report(
        _bundle(rbc_flags=[(0.1, 0.1)] * 400, wbc=1000, formula=formula),
    )
    assert report["wbc_formula"]["status"] == "adequate"
    lymph = report["wbc_formula"]["classes"][0]
    assert lymph["interval"][0] < 0.3 < lymph["interval"][1]


def test_platelet_count_gets_exact_poisson_interval():
    report = precision_report(_bundle(rbc_flags=[], platelets=10))
    low, high = report["platelets"]["interval"]
    assert low == pytest.approx(4.795389, abs=TOL)
    assert high == pytest.approx(18.390356, abs=TOL)


def test_rare_event_bound_uses_examined_rbc():
    report = precision_report(_bundle(rbc_flags=[(0.0, 0.0)] * 299))
    assert report["rare_event"]["max_undetected_share"] == pytest.approx(0.01, abs=5e-4)
    assert report["rare_event"]["cells_needed_to_see_1_percent"] == 299


def test_report_is_deterministic_and_json_serialisable():
    bundle = _bundle(rbc_flags=[(0.9, 0.1)] * 5, wbc=3, platelets=2)
    first = json.dumps(precision_report(bundle), sort_keys=True)
    second = json.dumps(precision_report(bundle), sort_keys=True)
    assert first == second


def test_report_tolerates_malformed_cells():
    bundle = {
        "cells_analysis": [
            None,
            {"canonical_type": "RBC"},
            {"canonical_type": "RBC", "expert_assessments": [{"scores": {"sickle": "x"}}]},
        ],
        "consensus_summary": {},
    }
    report = precision_report(bundle)
    assert report["cell_counts"]["RBC"] == 2
    assert all(math.isfinite(v) for v in report["rbc_signals"][0]["union"]["interval"])


def test_report_on_real_demo_export():
    """The exported real Twin Brain output that demo mode displays."""

    demo = PROJECT_ROOT / "frontend" / "public" / "demo" / "detections.json"
    if not demo.is_file():
        pytest.skip("Real demo export is not present in this checkout.")
    report = precision_report(json.loads(demo.read_text(encoding="utf-8")))
    assert report["cell_counts"] == {"RBC": 17, "WBC": 1, "Platelets": 1}
    assert report["wbc_formula"]["status"] == "insufficient"
    assert report["limitations"]
