"""Scale probe in the PyTorch brain (audit D09): a frame at too small a scale
makes the detector miss red cells; a 2x pass that finds many more says so."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ps = pytest.importorskip("pipeline_supervisor")


def _modules(at_1x: int, at_2x: int):
    rbc = {"rbc_count": at_1x, "median_rbc_px": 40.0, "scale_probe": {"rbc_detected_1x": at_1x, "rbc_detected_2x": at_2x},
           "sickle": {"candidate_percent": 0.0}, "oval": {"candidate_percent": 0.0}}
    anemia = {"selected_patch_count": 10, "anemic_candidate_percent": 0.0}
    leukemia = {"wbc_count": 10, "red_candidate_count": 0, "review_candidate_count": 0}
    formula = {"classified_count": 10}
    platelets = {"analyzed_crop_count": 5,
                 "anomaly_candidate_count": 0, "anomaly_candidate_percent": 0.0}
    return rbc, anemia, leukemia, formula, platelets


def _codes(at_1x: int, at_2x: int) -> set[str]:
    verdict = ps.build_verdict(ps.PipelineConfig(image_path=Path("x.jpg")), *_modules(at_1x, at_2x))
    return {r["code"] for r in verdict["all_reasons"]}


def test_many_more_red_cells_at_2x_flag_the_frame_scale():
    assert "frame_scale_too_small" in _codes(57, 199)        # small-cell frame: 3.5x more at 2x


def test_a_frame_at_the_right_scale_is_not_flagged():
    assert "frame_scale_too_small" not in _codes(17, 8)      # demo smear: fewer at 2x
    assert "frame_scale_too_small" not in _codes(5, 12)      # few cells: below the minimum extra
