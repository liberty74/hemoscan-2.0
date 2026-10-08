"""Model cards are generated from the registry and never drop a caveat."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_model_cards as builder  # noqa: E402

SHIPPED = ROOT / "configs" / "model_cards.json"
BROWSER = ROOT / "frontend" / "src" / "lib" / "modelCards.json"


def _cards() -> dict:
    return json.loads(SHIPPED.read_text(encoding="utf-8"))


def test_shipped_cards_are_reproducible_from_the_registry():
    assert _cards() == json.loads(json.dumps(builder.build(), ensure_ascii=False))


def test_browser_copy_is_byte_identical():
    assert SHIPPED.read_bytes() == BROWSER.read_bytes()


def test_every_registered_model_has_exactly_one_card():
    registry = json.loads((ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))
    numbers = sorted(m["number"] for r in _cards()["roles"] for m in r["members"])
    assert numbers == sorted(m["model_number"] for m in registry["models"])


def test_card_identity_matches_the_registered_checkpoint():
    registry = {m["model_number"]: m for m in json.loads(
        (ROOT / "configs" / "model_registry.json").read_text(encoding="utf-8"))["models"]}
    for role in _cards()["roles"]:
        for card in role["members"]:
            assert card["checkpoint_sha256"] == registry[card["number"]]["checkpoint_sha256"]
            assert card["model_id"] == registry[card["number"]]["model_id"]


def test_known_audit_findings_stay_on_the_cards():
    audit = {m["number"]: {a["id"] for a in m["audit"]} for r in _cards()["roles"] for m in r["members"]}
    # D01 (C-NMC leakage) described v1.0.0 of #4/#12, now in models/retired.
    assert "D05" in audit[4] and "D05" in audit[12]      # v1 flagged healthy cells; fixed in v2
    assert "D07" in audit[12]                            # released below its gate by the owner's decision
    assert "D02" in audit[2] and "D02" in audit[10]      # oval source confound (fixed in v2, stays on record)
    assert "D10" in audit[1] and "D10" in audit[9]       # sickle source confound, not fixed
    assert "D06" in audit[5] and "D06" in audit[13]      # formula trained on whole pictures, fed crops
    assert "D03" in audit[3] and "D03" in audit[11]      # anemia patches, no Hb endpoint


def test_each_role_pairs_one_pytorch_and_one_keras_model_and_says_what_it_is_not():
    for role in _cards()["roles"]:
        assert sorted(m["stack"] for m in role["members"]) == ["Keras", "PyTorch"]
        assert role["not_this"].strip()


def test_calibration_is_attached_only_where_it_was_measured():
    for role in _cards()["roles"]:
        for m in role["members"]:
            assert ("calibration" in m) == (m["number"] in {9, 10, 11, 12, 13})
