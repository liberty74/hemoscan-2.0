"""HemoAtlas's comparison is read by the consensus engine but never changes a status.

Every consensus scenario runs twice: as recorded, and with a comparison that
flags every white cell as an unknown object and calls it a blast. The status,
decision quality and reasons must be the same both times; the comparison only
shows up on the cells and in its own summary.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hemoscan.consensus_scenarios import build_reports, load_scenarios, write_blank_image
from hemoscan.inference_contracts import InferenceContractError
from hemoscan.twin_brain import TwinBrainConfig, TwinBrainConsensusEngine

SCENARIOS = [s for s in load_scenarios() if not s["expect"].get("error")]


def reference_for(pytorch: dict) -> dict:
    cells = {
        str(c["cell_id"]): {
            "novelty": 0.9,
            "unknown_object": True,
            "atlas_class": "Blast",
            "similar": [{"reference_id": "ku00001", "label": "Blast", "similarity": 0.8}],
        }
        for c in pytorch.get("detector", {}).get("cells", [])
        if c.get("class_name") == "WBC"
    }
    return {"model_id": "hemoatlas", "version": "test", "weights_sha256": "0" * 64, "bank_sha256": "1" * 64,
            "threshold": 0.3, "parts": {"unknown_object_flag": True, "second_opinion": True, "similar_cells": True},
            "cells": cells}


def run(scenario: dict, image: Path, sha: str, with_reference: bool) -> dict:
    spec = scenario["spec"]
    states = spec.get("states", ["completed", "completed"])
    pytorch, keras = build_reports(spec, sha)
    reports = {
        "pytorch_report": None if states[0] != "completed" and not spec.get("keep_failed_report") else pytorch,
        "keras_report": None if states[1] != "completed" and not spec.get("keep_failed_report") else keras,
    }
    for brain in spec.get("drop_reports", []):
        reports[f"{brain}_report"] = None
    engine = TwinBrainConsensusEngine(TwinBrainConfig(**spec.get("config", {})))
    extra = {"reference_similarity": reference_for(pytorch)} if with_reference else {}
    return engine.reconcile(image_path=image, pytorch_state=states[0], keras_state=states[1], **reports, **extra)


@pytest.fixture(scope="module")
def image(tmp_path_factory) -> tuple[Path, str]:
    path = tmp_path_factory.mktemp("ref") / "blank.png"
    return path, write_blank_image(path)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_reference_comparison_never_changes_the_verdict(scenario: dict, image: tuple[Path, str]) -> None:
    path, sha = image
    try:
        plain = run(scenario, path, sha, with_reference=False)
    except InferenceContractError:
        pytest.skip("scenario is refused by the engine")
    flagged = run(scenario, path, sha, with_reference=True)
    for key in ("status", "decision_quality", "technical_agreement", "manual_review_required"):
        assert flagged["fusion"].get(key) == plain["fusion"].get(key), key
    assert sorted(d["code"] for d in flagged.get("disagreements", [])) == sorted(
        d["code"] for d in plain.get("disagreements", []))
    assert [c["fused_cell_status"] for c in flagged.get("cells_analysis", [])] == [
        c["fused_cell_status"] for c in plain.get("cells_analysis", [])]
    plain_formula = plain.get("module_consensus", {}).get("wbc_formula")
    assert flagged.get("module_consensus", {}).get("wbc_formula") == plain_formula


def test_comparison_is_attached_to_white_cells_with_a_summary(image: tuple[Path, str]) -> None:
    path, sha = image
    scenario = next(s for s in SCENARIOS if s["id"] == "BASE-02")
    result = run(scenario, path, sha, with_reference=True)
    wbc = [c for c in result["cells_analysis"] if c["canonical_type"] == "WBC"]
    assert wbc and all("reference_similarity" in c["experts"] for c in wbc)
    agreed = [c for c in wbc if c["experts"]["wbc_formula"]["consensus_class"]]
    assert agreed and all(c["experts"]["reference_similarity"]["second_opinion_differs"] for c in agreed)
    summary = result["module_consensus"]["reference_similarity"]
    assert summary["white_cells_assessed"] == len(wbc)
    assert summary["unknown_object_count"] == len(wbc)
    assert summary["changes_status"] is False
    assert all("reference_similarity" not in c.get("experts", {}) for c in result["cells_analysis"]
               if c["canonical_type"] != "WBC")
