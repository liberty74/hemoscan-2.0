"""Sickle cells have their own Yellow line (1 % of red cells), in both brains.

Chosen on the Uganda validation pictures for the owner-approved sickle models
(docs/hemoscan_2_0/RETRAINING_GATES.md); the other shapes keep 5 %.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ps = pytest.importorskip("pipeline_supervisor")


def _codes(sickle: float, oval: float) -> set[str]:
    rbc = {"rbc_count": 200, "median_rbc_px": 64.0, "scale_probe": {"rbc_detected_1x": 200, "rbc_detected_2x": 150},
           "sickle": {"candidate_percent": sickle}, "oval": {"candidate_percent": oval}}
    anemia = {"selected_patch_count": 10, "anemic_candidate_percent": 0.0}
    leukemia = {"wbc_count": 10, "red_candidate_count": 0, "review_candidate_count": 0}
    formula = {"classified_count": 10}
    platelets = {"analyzed_crop_count": 5, "anomaly_candidate_count": 0, "anomaly_candidate_percent": 0.0}
    verdict = ps.build_verdict(ps.PipelineConfig(image_path=Path("x.jpg")), rbc, anemia, leukemia, formula, platelets)
    return {r["code"] for r in verdict["all_reasons"]}


def test_two_percent_sickle_is_yellow_but_two_percent_oval_is_not():
    assert "elevated_sickle_rbc_fraction" in _codes(2.0, 0.0)
    assert "elevated_oval_rbc_fraction" not in _codes(0.0, 2.0)


def test_lines_below_and_above():
    assert "elevated_sickle_rbc_fraction" not in _codes(0.5, 0.0)
    assert "elevated_oval_rbc_fraction" in _codes(0.0, 5.0)
    assert "critical_sickle_rbc_fraction" in _codes(30.0, 0.0)


def test_the_keras_brain_uses_the_same_lines():
    ks = pytest.importorskip("keras_supervisor_pipeline")
    config = ks.KerasPipelineConfig.__dataclass_fields__
    assert config["sickle_warning_percent"].default == ps.PipelineConfig.__dataclass_fields__["sickle_warning_percent"].default == 1.0
    assert config["rbc_warning_percent"].default == 5.0
