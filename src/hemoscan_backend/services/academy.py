"""Academy (plan §13): "name this cell" on real cells with expert labels.

The bank (academy_bank/bank.json and its images) is built by
scripts/build_academy_bank.py from open datasets — PBC (Barcelona) and
KU-Optofil, both CC BY 4.0 — and carries their experts' labels. Nothing here
touches a case: these are teaching cells, not patients.

The label stays on the server until the trainee answers. Every answer is
stored, so the trainee sees their own typical mistakes and the laboratory
director sees the team's. Questions lean towards the cells a trainee gets
wrong, and a recently shown cell is not shown again soon.
"""

from __future__ import annotations

import json
import random
import uuid
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db.models import AcademyAttempt, User

BANK_DIR = Path(__file__).resolve().parents[1] / "academy_bank"

CELLS = (
    "neutrophil", "eosinophil", "basophil", "lymphocyte", "monocyte",
    "ig", "erythroblast", "platelet",
    "blast", "reactive_lymphocyte",
)
#: 1 — the five mature leukocytes; 2 — + left shift (immature granulocytes,
#: erythroblasts) and platelets; 3 — + the cells that must never be missed.
LEVELS: dict[int, tuple[str, ...]] = {1: CELLS[:5], 2: CELLS[:8], 3: CELLS}
RECENT = 40            # a cell shown within the trainee's last RECENT answers is not repeated
TOP_CONFUSIONS = 10


class AcademyError(ValueError):
    """A question or answer that does not fit the bank or the level."""


@dataclass(frozen=True)
class Item:
    id: str
    cell: str
    subtype: str | None
    source: str

    @property
    def path(self) -> Path:
        return BANK_DIR / "images" / f"{self.id}.jpg"


@lru_cache(maxsize=1)
def _bank() -> tuple[dict[str, Item], dict[str, dict]]:
    data = json.loads((BANK_DIR / "bank.json").read_text(encoding="utf-8"))
    items = {
        row["id"]: Item(row["id"], row["cell"], row.get("subtype"), row["source"])
        for row in data["items"]
        if row["cell"] in CELLS
    }
    return items, data["sources"]


def items() -> dict[str, Item]:
    return _bank()[0]


def sources() -> dict[str, dict]:
    return _bank()[1]


def item(item_id: str) -> Item:
    found = items().get(item_id)
    if found is None:
        raise KeyError(item_id)
    return found


def levels() -> list[dict]:
    counts = Counter(i.cell for i in items().values())
    return [{"level": n, "cells": list(cells), "items": sum(counts[c] for c in cells)} for n, cells in LEVELS.items()]


def _attempts(session: Session, user: User, limit: int | None = None) -> list[AcademyAttempt]:
    statement = (
        select(AcademyAttempt)
        .where(AcademyAttempt.user_id == user.id)
        .order_by(AcademyAttempt.created_at.desc())
    )
    if limit:
        statement = statement.limit(limit)
    return list(session.execute(statement).scalars())


def question(session: Session, user: User, level: int, rng: random.Random | None = None) -> Item:
    if level not in LEVELS:
        raise AcademyError(f"level must be one of {sorted(LEVELS)}")
    rng = rng or random.Random()
    cells = LEVELS[level]
    history = _attempts(session, user, limit=500)
    recent = {a.item_id for a in history[:RECENT]}
    tried, wrong = Counter(), Counter()
    for attempt in history:
        tried[attempt.cell] += 1
        wrong[attempt.cell] += not attempt.correct
    # Weight 1 + 2 x error rate (an untried cell counts as 50 %): the cells a
    # trainee confuses come up up to three times as often as the ones they know.
    weights = [1 + 2 * (wrong[c] / tried[c] if tried[c] else 0.5) for c in cells]
    cell = rng.choices(cells, weights=weights)[0]
    pool = [i for i in items().values() if i.cell == cell]
    fresh = [i for i in pool if i.id not in recent]
    if not pool:
        raise AcademyError(f"the bank has no {cell} cells")
    return rng.choice(fresh or pool)


def answer(session: Session, user: User, *, item_id: str, level: int, answer: str) -> AcademyAttempt:
    if level not in LEVELS:
        raise AcademyError(f"level must be one of {sorted(LEVELS)}")
    target = item(item_id)
    if target.cell not in LEVELS[level]:
        raise AcademyError("this cell is not part of the level")
    if answer not in LEVELS[level]:
        raise AcademyError("the answer is not one of the level's cells")
    attempt = AcademyAttempt(
        id=uuid.uuid4(),
        organization_id=user.organization_id,
        user_id=user.id,
        item_id=target.id,
        level=level,
        cell=target.cell,
        answer=answer,
        correct=answer == target.cell,
    )
    session.add(attempt)
    session.commit()
    return attempt


def _summary(attempts: list[AcademyAttempt]) -> dict:
    tried, right, confusions = Counter(), Counter(), Counter()
    for a in attempts:
        tried[a.cell] += 1
        if a.correct:
            right[a.cell] += 1
        else:
            confusions[(a.cell, a.answer)] += 1
    return {
        "attempts": len(attempts),
        "correct": sum(right.values()),
        "by_cell": [{"cell": c, "attempts": tried[c], "correct": right[c]} for c in CELLS if tried[c]],
        "confusions": [
            {"cell": cell, "answer": given, "count": n}
            for (cell, given), n in confusions.most_common(TOP_CONFUSIONS)
        ],
    }


def personal_stats(session: Session, user: User) -> dict:
    attempts = _attempts(session, user)
    last = attempts[:20]
    return {
        **_summary(attempts),
        "recent_attempts": len(last),
        "recent_correct": sum(a.correct for a in last),
    }


def team_stats(session: Session, organization_id: uuid.UUID) -> dict:
    rows = session.execute(
        select(AcademyAttempt, User)
        .join(User, User.id == AcademyAttempt.user_id)
        .where(AcademyAttempt.organization_id == organization_id)
    ).all()
    per_user: dict[uuid.UUID, tuple[User, list[AcademyAttempt]]] = {}
    for attempt, person in rows:
        per_user.setdefault(person.id, (person, []))[1].append(attempt)
    people = []
    for person, attempts in per_user.values():
        summary = _summary(attempts)
        weakest = min(
            (c for c in summary["by_cell"] if c["attempts"] >= 3),
            key=lambda c: c["correct"] / c["attempts"],
            default=None,
        )
        people.append({
            "user_id": str(person.id),
            "full_name": person.full_name,
            "role": person.role.value,
            "attempts": summary["attempts"],
            "correct": summary["correct"],
            "last_at": max(a.created_at for a in attempts),
            "weakest_cell": weakest["cell"] if weakest else None,
        })
    people.sort(key=lambda p: p["last_at"], reverse=True)
    whole = _summary([a for _, attempts in per_user.values() for a in attempts])
    return {"people": people, "by_cell": whole["by_cell"], "confusions": whole["confusions"]}
