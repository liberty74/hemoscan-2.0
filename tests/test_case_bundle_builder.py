from __future__ import annotations

import json
from pathlib import Path

import pytest

from hemoscan.case_bundle import (
    CaseBundleBuildConfig,
    CaseBundleBuilder,
    validate_case_bundle_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _latest_twin_report() -> Path | None:
    reports = sorted(
        (PROJECT_ROOT / "reports" / "twin_brain").glob(
            "run_*/twin_brain_report.json"
        ),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    return reports[0] if reports else None


def test_build_real_case_bundle_without_path_or_evidence_loss(
    tmp_path: Path,
) -> None:
    twin_report = _latest_twin_report()
    if twin_report is None:
        pytest.skip("No local Twin Brain report is available")

    result = CaseBundleBuilder(
        CaseBundleBuildConfig(
            twin_report_path=twin_report,
            case_id="CASE-TEST-BUILDER",
            sample_id="LAB-TEST-SAMPLE",
            patient_pseudonym="PT-TEST-PSEUDONYM",
            microscope_id="MIC-TEST",
            tenant_id="LAB-TEST",
            output_root=tmp_path,
        )
    ).build()
    bundle = validate_case_bundle_file(
        result.bundle_json_path,
        verify_artifacts=True,
    )

    assert len(bundle.model_runs) == 14
    assert {run.model_number for run in bundle.model_runs} == {
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
    }
    assert len(bundle.cells_analysis) == bundle.quality_summary.cell_counts[
        "total"
    ]
    assert len(bundle.cells_analysis) == sum(
        bundle.quality_summary.cell_counts[name]
        for name in ("RBC", "WBC", "Platelets")
    )
    assert all(cell.crop_artifact_id for cell in bundle.cells_analysis)
    assert all(
        cell.expert_assessments for cell in bundle.cells_analysis
    )
    assert all(
        len(patch.expert_assessments) == 2
        for patch in bundle.patches_analysis
    )
    assert bundle.agent_opinions == []
    assert bundle.human_reviews == []
    assert bundle.consensus_summary.immutable_by_llm is True
    assert bundle.consensus_summary.probabilities_averaged is False
    assert bundle.consensus_summary.platelet_mse_directly_compared is False

    serialized = result.bundle_json_path.read_text(encoding="utf-8")
    assert "C:\\\\Users\\\\" not in serialized
    payload = json.loads(serialized)
    artifact_paths = {
        artifact["relative_path"] for artifact in payload["artifacts"]
    }
    assert len(artifact_paths) == len(payload["artifacts"])
    assert (result.bundle_dir / bundle.input.image_path).is_file()
