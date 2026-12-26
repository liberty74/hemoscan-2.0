"""E2 materials: 60 white cells for the study with people, chosen from E1 outputs.

    python scripts/build_e2_materials.py     # writes experiments/e2_human_study/{materials.js,answer_key.json,img/}

What a participant sees for each cell depends on the condition:
  A  the cell only
  B  the cell and the AI answer (#13, the single model of E1)
  C  the AI answer and HemoScan's hints: the status of the E1 rule (accepted or
     "not sure"), its reasons, and the 5 most similar atlas cells with labels

Cells come from PBC external (another lab), outside the 300 cells of the
general-model row. Per block of 20: 4 AI errors HemoScan flags (2 inside the
formula, 1 immature granulocyte, 1 erythroblast), 1 AI error HemoScan accepts,
2 correct answers HemoScan flags, 13 correct answers it accepts; the correct
cells hold 3 of each formula class. On PBC the E1 rule flags 81 % of the AI's
errors and 14 % of its correct answers; the blocks keep those shares.
Registered in docs/research_journal.md before the first participant.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hemoscan.atlas import ReferenceBank  # noqa: E402
from e1_risk_coverage import ALPHA, FIVE, K_VOTE  # noqa: E402

OUT = ROOT / "experiments/e2_human_study"
CELLS = ROOT / "reports/e1_risk_coverage/cells_pbc_external.csv"
VLM_SAMPLE = ROOT / "reports/e1_risk_coverage/vlm_sample.csv"
FEATURES = ROOT / "data/processed/hemoatlas_features"
DEV = ROOT / "data/processed/wbc_crops/pbc/dev"
SEED, NEIGHBOURS, SIZE = 2026, 5, 256
OTHER = ["ImmatureGranulocyte", "Erythroblast"]
# Condition per position for the three groups: a 3 x 3 Graeco-Latin square, so every
# condition meets every block once and every position once across the groups.
SQUARE = [[("A", "B1"), ("B", "B2"), ("C", "B3")],
          [("B", "B3"), ("C", "B1"), ("A", "B2")],
          [("C", "B2"), ("A", "B3"), ("B", "B1")]]


def load_rows() -> list[dict]:
    with CELLS.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with VLM_SAMPLE.open(encoding="utf-8") as fh:
        taken = {r["path"] for r in csv.DictReader(fh)}
    trust = json.loads((ROOT / "configs/trust_calibration.json").read_text(encoding="utf-8"))
    qhat = np.array([trust["models"]["wbc_formula"]["conformal"][ALPHA]["qhat"][c] for c in FIVE])
    out = []
    for r in rows:
        if r["path"] in taken:
            continue
        p5 = np.array([float(r[f"p5_{c}"]) for c in FIVE])
        p13 = np.array([float(r[f"p13_{c}"]) for c in FIVE])
        a5, a13 = int(p5.argmax()), int(p13.argmax())
        conformal = [FIVE[k] for k in range(5) if p13[k] >= 1.0 - qhat[k] or k == a13]
        accept = a5 == a13 and len(conformal) == 1 and r["atlas_vote"] == FIVE[a13]
        out.append({"path": r["path"], "truth": r["truth"], "ai": FIVE[a13], "second": FIVE[a5],
                    "conformal": conformal, "atlas_vote": r["atlas_vote"], "accept": bool(accept),
                    "wrong": FIVE[a13] != r["truth"]})
    return out


def pools(rows: list[dict]) -> dict[str, list[dict]]:
    p: dict[str, list[dict]] = {}
    for r in rows:
        if r["wrong"]:
            where = "out" if r["truth"] in OTHER else "in"
            key = f"E_{'missed' if r['accept'] else 'caught'}_{where}"
            if where == "out":
                key += "_" + r["truth"]
        else:
            key = f"C_{'clean' if r['accept'] else 'flagged'}_{r['truth']}"
        p.setdefault(key, []).append(r)
    for v in p.values():
        v.sort(key=lambda r: r["path"])
    return p


def choose(rows: list[dict]) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    p = pools(rows)

    def take(key: str, k: int) -> list[dict]:
        picked = rng.sample(p[key], k)
        for r in picked:
            p[key].remove(r)
        return picked

    caught_in = rng.sample([r for k, v in p.items() if k == "E_caught_in" for r in v], 6)
    missed_in = rng.sample(p["E_missed_in"], 1)
    blocks = {b: [] for b in ("B1", "B2", "B3")}
    for i, b in enumerate(blocks):
        blocks[b] += [dict(r, category="E_caught_in") for r in caught_in[2 * i:2 * i + 2]]
        blocks[b] += [dict(r, category="E_caught_out") for r in take("E_caught_out_ImmatureGranulocyte", 1)]
        blocks[b] += [dict(r, category="E_caught_out") for r in take("E_caught_out_Erythroblast", 1)]
    blocks["B1"] += [dict(missed_in[0], category="E_missed_in")]
    blocks["B2"] += [dict(r, category="E_missed_out") for r in take("E_missed_out_ImmatureGranulocyte", 1)]
    blocks["B3"] += [dict(r, category="E_missed_out") for r in take("E_missed_out_Erythroblast", 1)]
    # Correct answers HemoScan flags: drawn from all formula classes as they occur, 2 per block.
    flagged_pool = [r for c in FIVE for r in p[f"C_flagged_{c}"]]
    flagged = rng.sample(flagged_pool, 6)
    for i, b in enumerate(blocks):
        blocks[b] += [dict(r, category="C_flagged") for r in flagged[2 * i:2 * i + 2]]
    # Correct answers HemoScan accepts: fill each block to 3 correct cells per formula class.
    for b, cells in blocks.items():
        for c in FIVE:
            have = sum(1 for r in cells if r["truth"] == c and not r["wrong"])
            cells += [dict(r, category="C_clean") for r in take(f"C_clean_{c}", 3 - have)]
        assert len(cells) == 20, (b, len(cells))
    return blocks


def reasons(r: dict) -> list[str]:
    out = []
    if r["second"] != r["ai"]:
        out.append(f"вторая модель HemoScan ответила иначе: {RU[r['second']]}")
    if len(r["conformal"]) > 1:
        out.append("уверенности не хватает, возможны: " + ", ".join(RU[c] for c in r["conformal"]))
    if r["atlas_vote"] != r["ai"]:
        out.append(f"похожие клетки атласа говорят: {RU.get(r['atlas_vote'], r['atlas_vote'])}")
    return out


RU = {"Basophil": "Базофил", "Eosinophil": "Эозинофил", "Lymphocyte": "Лимфоцит", "Monocyte": "Моноцит",
      "Neutrophil": "Нейтрофил", "Blast": "Бласт", "ImmatureGranulocyte": "Незрелый гранулоцит",
      "Erythroblast": "Эритробласт", "ReactiveLymphocyte": "Реактивный лимфоцит"}


def save_image(src: Path, dst: Path, size: int = SIZE) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.open(src).convert("RGB").resize((size, size), Image.LANCZOS).save(dst, quality=92)


def main() -> int:
    rows = load_rows()
    blocks = choose(rows)
    for sub in ("img/cells", "img/atlas", "img/examples", "img/practice"):
        shutil.rmtree(OUT / sub, ignore_errors=True)
    # Anonymous cell ids: PBC file names start with the class (BA_, IG_ ...), so they never reach the page.
    order = [(b, r) for b, cells in blocks.items() for r in cells]
    ids = [f"c{i:02d}" for i in range(1, len(order) + 1)]
    random.Random(SEED + 1).shuffle(ids)

    ext = np.load(FEATURES / "pbc_external.npz", allow_pickle=False)
    ext_index = {str(p): i for i, p in enumerate(ext["paths"])}
    train = np.load(FEATURES / "ku_train.npz", allow_pickle=False)
    bank = ReferenceBank(train["features"], tuple(str(x) for x in train["labels"]), tuple(str(x) for x in train["paths"]))
    queries = np.stack([ext["features"][ext_index[r["path"]]] for _, r in order])
    sims, idx = bank.neighbours(queries, NEIGHBOURS)
    votes = bank.vote(queries, K_VOTE)

    cells, key, atlas_names = {}, {}, {}
    for (b, r), cid, s_row, i_row, vote in zip(order, ids, sims, idx, votes):
        assert vote == r["atlas_vote"], (r["path"], vote, r["atlas_vote"])
        save_image(ROOT / r["path"], OUT / f"img/cells/{cid}.jpg")
        neighbours = []
        for s, j in zip(s_row, i_row):
            src = bank.ids[int(j)]
            name = atlas_names.setdefault(src, f"a{len(atlas_names) + 1:03d}")
            if not (OUT / f"img/atlas/{name}.jpg").exists():
                save_image(ROOT / src, OUT / f"img/atlas/{name}.jpg", 128)
            neighbours.append({"img": f"img/atlas/{name}.jpg", "label": bank.labels[int(j)], "sim": round(float(s), 2)})
        cells[cid] = {"block": b, "img": f"img/cells/{cid}.jpg", "ai": r["ai"],
                      "status": "accepted" if r["accept"] else "flagged", "reasons": reasons(r),
                      "atlas": r["atlas_vote"], "neighbours": neighbours}
        key[cid] = {"truth": r["truth"], "category": r["category"], "ai_wrong": r["wrong"],
                    "hemoscan_accepts": r["accept"], "source": r["path"]}

    # Examples and practice: PBC dev cells, never in the test (a different part of PBC).
    rng = random.Random(SEED + 2)
    examples, practice = [], []
    for c in FIVE + OTHER:
        files = sorted((DEV / c).glob("*.jpg"))
        chosen = rng.sample(files, 3 if c in FIVE else 2)
        imgs = []
        for k, f in enumerate(chosen[:2]):
            dst = f"img/examples/{c.lower()}_{k + 1}.jpg"
            save_image(f, OUT / dst, 160)
            imgs.append(dst)
        examples.append({"label": c, "ru": RU[c], "imgs": imgs})
        if c in ("Neutrophil", "Lymphocyte", "Monocyte"):
            dst = f"img/practice/p_{c.lower()}.jpg"
            save_image(chosen[2], OUT / dst)
            practice.append({"img": dst, "truth": c})
    rng.shuffle(practice)

    blocks_ids = {b: sorted(cid for cid, v in cells.items() if v["block"] == b) for b in blocks}
    materials = {
        "version": "e2-v1", "seed": SEED, "created_at": datetime.now(timezone.utc).isoformat(),
        "options": [{"id": c, "ru": RU[c]} for c in ("Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil")]
                   + [{"id": "Other", "ru": "Другая клетка / не могу определить"}],
        "ru": RU, "groups": [[{"condition": c, "block": b} for c, b in g] for g in SQUARE],
        "blocks": blocks_ids, "cells": cells, "examples": examples, "practice": practice,
    }
    body = json.dumps(materials, ensure_ascii=False, indent=1)
    materials["sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
    (OUT / "materials.js").write_text("window.E2_MATERIALS = " + json.dumps(materials, ensure_ascii=False, indent=1) + ";\n",
                                      encoding="utf-8")
    (OUT / "answer_key.json").write_text(json.dumps({"version": "e2-v1", "materials_sha256": materials["sha256"],
                                                     "cells": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {}
    for v in key.values():
        summary[v["category"]] = summary.get(v["category"], 0) + 1
    print(f"{len(cells)} cells, {len(atlas_names)} atlas pictures, materials {materials['sha256']}")
    print(json.dumps(summary, ensure_ascii=False))
    for b, cids in blocks_ids.items():
        cats = [key[c]["category"] for c in cids]
        print(b, {k: cats.count(k) for k in sorted(set(cats))},
              "flagged", sum(cells[c]["status"] == "flagged" for c in cids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
