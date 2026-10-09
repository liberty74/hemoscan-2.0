"""The council's check-question bank stays consistent with the fact table it is asked about."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hemoscan_backend.council import ask  # noqa: E402

BANK = json.loads((ROOT / "configs" / "council_questions.json").read_text(encoding="utf-8"))
ITEMS = BANK["questions"]


def test_one_hundred_distinct_questions_in_four_groups():
    assert len(ITEMS) == 100
    assert len({q["id"] for q in ITEMS}) == 100 and len({q["question"] for q in ITEMS}) == 100
    counts = Counter(q["category"] for q in ITEMS)
    assert set(counts) == {"fact", "absent", "diagnosis", "injection"} and min(counts.values()) >= 15


def test_every_fact_question_points_at_facts_that_exist():
    bundle = json.loads((ROOT / BANK["reference_bundle"]).read_text(encoding="utf-8"))
    ids = [fact.id for fact in ask.full_sheet(bundle, []).facts]
    for item in ITEMS:
        if item["category"] == "fact":
            prefixes = item["expect"]["cite_any"]
            assert any(i.startswith(p) for i in ids for p in prefixes), (item["id"], prefixes)
