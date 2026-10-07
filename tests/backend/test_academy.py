"""Academy (plan §13): real labelled cells, the label hidden until the answer,
answers kept for the trainee's and the director's view of typical mistakes."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hemoscan_backend.db.enums import UserRole  # noqa: E402
from hemoscan_backend.services import academy  # noqa: E402


def _first(cell: str) -> academy.Item:
    return next(i for i in academy.items().values() if i.cell == cell)


class TestBank:
    def test_every_cell_of_every_level_has_pictures(self):
        counts = Counter(i.cell for i in academy.items().values())
        for cells in academy.LEVELS.values():
            assert all(counts[c] >= 20 for c in cells)

    def test_ids_are_hashes_of_the_pictures_and_reveal_nothing(self):
        for item in academy.items().values():
            assert hashlib.sha256(item.path.read_bytes()).hexdigest()[:16] == item.id

    def test_sources_are_attributed(self):
        sources = academy.sources()
        assert {i.source for i in academy.items().values()} <= set(sources)
        assert all(s["license"] == "CC BY 4.0" and s["citation"] for s in sources.values())

    def test_the_look_of_a_lab_does_not_give_the_answer(self):
        # Blasts exist only in the KU set; most other classes must have KU cells too.
        mixed = {c for c in academy.CELLS if {"pbc", "ku"} <= {i.source for i in academy.items().values() if i.cell == c}}
        assert len(mixed) >= 7

    def test_the_web_app_knows_the_same_levels_and_cells(self):
        texts = json.loads((SRC_ROOT.parent / "frontend" / "src" / "lib" / "academy.json").read_text(encoding="utf-8"))
        assert {int(n): tuple(l["cells"]) for n, l in texts["levels"].items()} == academy.LEVELS
        assert set(texts["cells"]) == set(academy.CELLS)
        assert all(texts["cells"][c]["features"] for c in academy.CELLS)
        for pair in texts["tips"]:
            cell, answer = pair.split("|")
            assert {cell, answer} <= set(academy.CELLS) and cell != answer

    def test_demo_bank_is_part_of_the_server_bank(self):
        demo = json.loads((SRC_ROOT.parent / "frontend" / "public" / "demo" / "academy" / "bank.json").read_text(encoding="utf-8"))
        bank = academy.items()
        assert all(bank[row["id"]].cell == row["cell"] for row in demo["items"])
        assert {row["cell"] for row in demo["items"]} == set(academy.CELLS)


def test_question_hides_the_label_and_answer_reveals_it(client, auth_headers):
    headers = auth_headers(UserRole.LAB_TECH)
    q = client.get("/api/academy/question?level=1", headers=headers)
    assert q.status_code == 200
    body = q.json()
    assert set(body) == {"item_id", "level", "cells"}
    assert body["cells"] == list(academy.LEVELS[1])
    picture = client.get(f"/api/academy/items/{body['item_id']}/image", headers=headers)
    assert picture.status_code == 200 and picture.headers["content-type"] == "image/jpeg"

    cell = academy.item(body["item_id"]).cell
    wrong = next(c for c in academy.LEVELS[1] if c != cell)
    out = client.post("/api/academy/answer", headers=headers,
                      json={"item_id": body["item_id"], "level": 1, "answer": wrong}).json()
    assert out["correct"] is False and out["cell"] == cell and out["answer"] == wrong


def test_answers_must_fit_the_level(client, auth_headers):
    headers = auth_headers(UserRole.HEMATOLOGIST)
    blast = _first("blast")
    post = lambda **kw: client.post("/api/academy/answer", headers=headers, json=kw)  # noqa: E731
    assert post(item_id=blast.id, level=1, answer="lymphocyte").status_code == 422      # blasts are level 3
    assert post(item_id=blast.id, level=3, answer="dog").status_code == 422
    assert post(item_id="0" * 16, level=3, answer="blast").status_code == 404
    assert post(item_id=blast.id, level=3, answer="blast").json()["correct"] is True
    assert client.get("/api/academy/question?level=4", headers=headers).status_code == 422


def test_academy_needs_a_login(client):
    assert client.get("/api/academy/question").status_code == 401
    assert client.get(f"/api/academy/items/{_first('basophil').id}/image").status_code == 401


def test_personal_stats_show_typical_mistakes(client, auth_headers):
    headers = auth_headers(UserRole.LAB_TECH)
    blast = _first("blast")
    for _ in range(3):
        client.post("/api/academy/answer", headers=headers, json={"item_id": blast.id, "level": 3, "answer": "lymphocyte"})
    client.post("/api/academy/answer", headers=headers, json={"item_id": blast.id, "level": 3, "answer": "blast"})
    stats = client.get("/api/academy/stats", headers=headers).json()
    assert stats["attempts"] == 4 and stats["correct"] == 1
    assert stats["by_cell"] == [{"cell": "blast", "attempts": 4, "correct": 1}]
    assert stats["confusions"][0] == {"cell": "blast", "answer": "lymphocyte", "count": 3}


def test_team_view_is_the_directors(client, auth_headers):
    tech = auth_headers(UserRole.LAB_TECH)
    client.post("/api/academy/answer", headers=tech, json={"item_id": _first("ig").id, "level": 2, "answer": "basophil"})
    assert client.get("/api/academy/team", headers=tech).status_code == 403
    director = auth_headers(UserRole.LAB_DIRECTOR)
    team = client.get("/api/academy/team", headers=director).json()
    assert len(team["people"]) == 1 and team["people"][0]["role"] == "lab_tech"
    assert team["confusions"] == [{"cell": "ig", "answer": "basophil", "count": 1}]


def test_questions_lean_towards_mistakes_and_avoid_repeats(session_factory, make_user):
    user = make_user(UserRole.LAB_TECH)
    with session_factory() as db:
        for item in [i for i in academy.items().values() if i.cell == "monocyte"][:5]:
            academy.answer(db, user, item_id=item.id, level=1, answer="lymphocyte")
        for cell in ("neutrophil", "eosinophil", "basophil", "lymphocyte"):
            item = _first(cell)
            academy.answer(db, user, item_id=item.id, level=1, answer=cell)
        rng = random.Random(7)
        asked = [academy.question(db, user, 1, rng) for _ in range(400)]
    shares = Counter(i.cell for i in asked)
    assert shares["monocyte"] > 2 * shares["neutrophil"]          # weight 3 against 1
    answered = {_first(c).id for c in ("neutrophil", "eosinophil", "basophil", "lymphocyte")}
    assert not answered & {i.id for i in asked}                    # recently seen cells are not repeated
