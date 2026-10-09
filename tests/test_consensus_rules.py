"""The Consensus Engine rules carry a version, and every change to them gets a new one."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.twin_brain import (  # noqa: E402
    CONSENSUS_RULES_VERSION,
    TwinBrainConsensusEngine,
    consensus_rules_sha256,
)

LOCK = json.loads((PROJECT_ROOT / "configs" / "consensus_rules.json").read_text(encoding="utf-8"))


def test_the_rules_in_the_code_are_the_recorded_version():
    latest = LOCK["history"][-1]
    assert latest["version"] == CONSENSUS_RULES_VERSION and latest["source_sha256"] == consensus_rules_sha256(), (
        "src/hemoscan/twin_brain.py changed: run the scenario suite, raise CONSENSUS_RULES_VERSION and "
        'record it with `python scripts/consensus_rules.py --record "<what changed>"`'
    )


def test_a_version_number_is_never_reused():
    versions = [h["version"] for h in LOCK["history"]]
    assert len(versions) == len(set(versions))
    assert all(h["scenarios_passed"] >= 50 and h["change"] for h in LOCK["history"])


def test_every_result_names_its_rules(tmp_path):
    # even when both brains failed, the result says which rules decided NoResult
    result = TwinBrainConsensusEngine().reconcile(
        image_path=tmp_path / "missing.png", pytorch_report=None, keras_report=None,
        pytorch_state="failed", keras_state="failed",
    )
    assert result["consensus_rules"] == {"version": CONSENSUS_RULES_VERSION, "source_sha256": consensus_rules_sha256()}
