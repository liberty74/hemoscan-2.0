"""Consensus Engine against every scenario with an agreed status (plan §4)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.consensus_scenarios import (  # noqa: E402
    build_reports,
    load_scenarios,
    run_scenario,
    write_blank_image,
)

SCENARIOS = load_scenarios()


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    path = tmp_path_factory.mktemp("scenario") / "smear.png"
    return path, write_blank_image(path)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_scenario_gets_its_agreed_status(scenario, image):
    _, problems = run_scenario(scenario, *image)
    assert problems == [], f"{scenario['id']} {scenario['title']}: {problems}"


def test_suite_is_big_enough_and_covers_every_outcome():
    ids = [s["id"] for s in SCENARIOS]
    assert len(ids) >= 50 and len(ids) == len(set(ids))
    outcomes = Counter("error" if s["expect"].get("error") else s["expect"]["status"] for s in SCENARIOS)
    assert {"Green", "Yellow", "Red", "NoResult", "error"} <= set(outcomes)
    groups = {s["group"] for s in SCENARIOS}
    assert {"leukemia", "rbc_shape", "wbc_formula", "platelets", "anemia", "detector", "brains"} <= groups


def test_no_scenario_lets_a_disagreement_end_green(image):
    # The core promise: if anything in the reports disagrees, the case is
    # never Green. Checked across the whole suite, not per scenario.
    for scenario in SCENARIOS:
        result, _ = run_scenario(scenario, *image)
        if result is not None and result["disagreements"]:
            assert result["fusion"]["status"] != "Green", scenario["id"]


def test_builder_makes_consistent_brains_by_default(image):
    _, sha = image
    pytorch, keras = build_reports({"wbc": [{"all": [0.9, 0.2]}]}, sha)
    assert pytorch["verdict"]["status"]["code"] == "Red"
    assert keras["summary"]["status"] == "Green"
    assert len(pytorch["detector"]["cells"]) == len(keras["native_detector"]["cells"]) == 14
