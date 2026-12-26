"""E2 as a Google Form: 3 blocks of 10 cells instead of 20, one link for everyone.

    python scripts/e2_form.py build             # experiments/e2_human_study/google_form/: images, key, zip for Google Drive
    python scripts/e2_form.py analyse FILE.csv  # answers downloaded from the form -> results_form/E2_RESULTS.md
    python scripts/e2_form.py simulate 60       # made-up answers through the same CSV path
    python scripts/e2_form.py power             # participants needed, by simulation

The cells are a subset of the page version (scripts/build_e2_materials.py), picked by
seed 2026. The form itself is made by google_form/create_form.gs in Google Apps Script.
Registered in docs/research_journal.md, 2026-12-26, before the first participant.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_analyse as e2  # noqa: E402

OUT = e2.STUDY / "google_form"
SEED = 2026
PICK = {"E_caught_in": 2, "E_caught_out": 1, "E_missed": 1, "C_flagged": 1}
BIRTHDAY = ["с 1 по 10", "с 11 по 20", "с 21 по 31"]
FIRST = {"yes": "Да, в первый раз", "no": "Нет, уже проходил(а)"}
CONSENT = {"yes": "Я согласен(на) участвовать", "no": "Нет, не участвую"}
Q = {
    "consent": "Согласие",
    "role": "Кто вы по профессии или учёбе?",
    "experience": "Опыт работы с мазками крови под микроскопом",
    "ai_use": "Как часто вы пользуетесь ИИ-помощниками (например, ChatGPT)?",
    "first": "Вы проходите этот опрос в первый раз?",
    "birthday": "Какого числа месяца вы родились?",
    "trust_ai": "Насколько вы доверяли ответам ИИ?",
    "hemoscan_help": "Насколько помогали подсказки HemoScan?",
    "comment": "Что было сложно или непонятно?",
}
ROLE = ["школьник(ца)", "студент(ка) медицинского колледжа или вуза", "лаборант(ка)", "врач", "учитель биологии", "другое"]
EXPERIENCE = ["не работал(а) с мазками крови", "меньше года", "1–3 года", "больше 3 лет"]
AI_USE = ["никогда", "иногда", "часто"]


def pick_blocks(materials: dict, key: dict) -> dict[str, list[str]]:
    """10 of the 20 cells of each block: 4 AI errors (HemoScan flags 3), 6 right answers (it flags 1)."""
    rng = random.Random(SEED)
    blocks = {}
    for name, cells in materials["blocks"].items():
        by: dict[str, list[str]] = {}
        for c in sorted(cells):
            cat = key[c]["category"]
            by.setdefault("E_missed" if cat.startswith("E_missed") else cat, []).append(c)
        chosen = [c for cat, n in PICK.items() for c in rng.sample(by[cat], n)]
        for label in e2.FIVE:
            chosen.append(rng.choice([c for c in by["C_clean"] if key[c]["truth"] == label]))
        blocks[name] = sorted(chosen)
    return blocks


def question_code(group: int, position: int, index: int) -> str:
    return f"{group * 3 + position}{index:02d}"


def layout(materials: dict) -> list[dict]:
    """Every question of the form in its order; the cells of a block are shuffled per group, once."""
    rows = []
    for g, plan in enumerate(materials["groups"]):
        for p, step in enumerate(plan, start=1):
            cells = list(materials["blocks"][step["block"]])
            random.Random(f"{SEED}|{g}|{step['block']}").shuffle(cells)
            for i, cid in enumerate(cells, start=1):
                code = question_code(g, p, i)
                rows.append({"code": code, "title": f"Клетка {i} из {len(cells)} (код {code})", "group": g, "position": p,
                             "block": step["block"], "condition": step["condition"], "index": i, "cell": cid,
                             "image": f"q{code}.jpg"})
    return rows


# ---------- pictures ----------
W, INK, MUTED, RED = 800, "#1b1d2a", "#5f6368", "#d7263d"


def font(size: int, bold: bool = False):
    from PIL import ImageFont

    return ImageFont.truetype(f"C:/Windows/Fonts/{'arialbd' if bold else 'arial'}.ttf", size)


def wrap(draw, text: str, f, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        probe = f"{line} {word}".strip()
        if line and draw.textlength(probe, font=f) > width:
            lines.append(line)
            line = word
        else:
            line = probe
    return lines + [line]


def picture(materials: dict, cid: str, condition: str):
    from PIL import Image, ImageDraw

    cell = materials["cells"][cid]
    im = Image.new("RGB", (W, 1500), "white")
    d = ImageDraw.Draw(im)
    big = Image.open(e2.STUDY / cell["img"]).convert("RGB").resize((560, 560), Image.LANCZOS)
    im.paste(big, ((W - 560) // 2, 12))
    y = 584
    if condition in "BC":
        d.rounded_rectangle((20, y, W - 20, y + 104), 18, fill="#f1f3f4")
        d.text((48, y + 52), "Ответ ИИ:", font=font(34), fill=MUTED, anchor="lm")
        d.text((228, y + 52), materials["ru"][cell["ai"]], font=font(42, True), fill=INK, anchor="lm")
        y += 118
    if condition == "C":
        ok = cell["status"] == "accepted"
        reasons = ["обе модели HemoScan согласны, похожие клетки атласа тоже"] if ok else [
            r.replace("похожие клетки атласа говорят:", "атлас (20 самых похожих клеток) чаще всего:") for r in cell["reasons"]]
        f = font(29)
        lines = [ln for r in reasons for ln in wrap(d, "– " + r, f, W - 100)]
        h = 128 + 38 * len(lines) + 262
        d.rounded_rectangle((20, y, W - 20, y + h), 18, fill="#1f2228")
        d.text((48, y + 34), "Подсказка HemoScan", font=font(28), fill="#b8bcc4", anchor="lm")
        chip, colour = ("Принято автоматически", "#1e7d3c") if ok else ("Не уверен – проверьте сами", "#b3261e")
        d.rounded_rectangle((44, y + 60, 84 + d.textlength(chip, font=font(33, True)), y + 112), 12, fill=colour)
        d.text((64, y + 86), chip, font=font(33, True), fill="white", anchor="lm")
        t = y + 126
        for ln in lines:
            d.text((48, t + 18), ln, font=f, fill="white", anchor="lm")
            t += 38
        d.text((48, t + 26), "5 самых похожих клеток атласа:", font=font(27), fill="#b8bcc4", anchor="lm")
        for i, n in enumerate(cell["neighbours"]):
            x = 44 + i * 144
            im.paste(Image.open(e2.STUDY / n["img"]).convert("RGB").resize((134, 134), Image.LANCZOS), (x, t + 50))
            name = materials["ru"][n["label"]].split()
            size = 25
            while max(d.textlength(w, font=font(size)) for w in name) > 140:
                size -= 1
            for j, w in enumerate(name):
                d.text((x + 67, t + 200 + j * 26), w, font=font(size), fill="white", anchor="mm")
        y += h + 12
    return im.crop((0, 0, W, y))


def example_sheet(materials: dict):
    from PIL import Image, ImageDraw

    ex = {e["label"]: e["imgs"] for e in materials["examples"]}
    boxes = [(materials["ru"][k], ex[k]) for k in ("Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil")]
    boxes.append(("Другая клетка", [ex["ImmatureGranulocyte"][0], ex["Erythroblast"][0]]))
    im = Image.new("RGB", (W, 3 * 252 + 8), "white")
    d = ImageDraw.Draw(im)
    for i, (name, imgs) in enumerate(boxes):
        x, y = 8 + (i % 2) * 398, 6 + (i // 2) * 252
        d.text((x + 193, y + 22), name, font=font(34, True), fill=INK, anchor="mm")
        for j, src in enumerate(imgs):
            im.paste(Image.open(e2.STUDY / src).convert("RGB").resize((190, 190), Image.LANCZOS), (x + j * 196, y + 46))
    return im


def build() -> None:
    full, key = e2.load_materials()
    blocks = pick_blocks(full, key)
    used = {c for cells in blocks.values() for c in cells}
    materials = {k: full[k] for k in ("options", "ru", "groups")}
    materials |= {"version": "e2-form-v2", "seed": SEED, "parent": full["sha256"], "trials_per_person": 30,
                  "blocks": blocks, "cells": {c: full["cells"][c] for c in sorted(used)}}
    materials["sha256"] = hashlib.sha256(json.dumps(materials, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    rows = layout(materials)
    pics = OUT / "pictures"
    pics.mkdir(parents=True, exist_ok=True)
    for r in rows:
        picture(full, r["cell"], r["condition"]).save(pics / r["image"], quality=88)
    example_sheet(full).save(pics / "examples.jpg", quality=90)
    (OUT / "materials.js").write_text("window.E2_FORM = " + json.dumps(materials, ensure_ascii=False) + ";\n", encoding="utf-8")
    (OUT / "answer_key.json").write_text(json.dumps(
        {"version": materials["version"], "materials_sha256": materials["sha256"], "cells": {c: key[c] for c in sorted(used)},
         "questions": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    # What Google gets: neither the right answers nor the cell ids.
    text = {"A": "В этом блоке подсказок нет. Определите каждую клетку сами.",
            "B": "В этом блоке под клеткой показан ответ ИИ. ИИ может ошибаться.",
            "C": "В этом блоке под клеткой показаны ответ ИИ и подсказка HemoScan: принял ли HemoScan этот ответ сам или просит "
                 "проверить, почему, и 5 самых похожих клеток из атласа. ИИ и HemoScan могут ошибаться."}
    spec = {"title": "HemoScan: определите клетку крови", "materials": materials["sha256"], "q": Q, "first": list(FIRST.values()),
            "consent": list(CONSENT.values()), "role": ROLE, "experience": EXPERIENCE, "ai_use": AI_USE, "birthday": BIRTHDAY,
            "options": [o["ru"] for o in materials["options"]],
            "pages": [{"group": g, "title": f"Блок {p} из 3", "text": text[step["condition"]],
                       "questions": [[r["title"], r["image"]] for r in rows if (r["group"], r["position"]) == (g, p)]}
                      for g, plan in enumerate(materials["groups"]) for p, step in enumerate(plan, start=1)]}
    archive = OUT / "hemoscan_e2_form.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("spec.json", json.dumps(spec, ensure_ascii=False))
        for f in sorted(pics.glob("*.jpg")):
            z.write(f, f.name)
    print(f"{len(used)} cells, {len(rows)} questions, materials {materials['sha256']}, zip {archive.stat().st_size // 1024} KB")


# ---------- answers ----------
def convert(csv_path: Path, folder: Path, simulated: bool = False) -> int:
    """The CSV of the form -> one session per person in the format of e2_analyse. No names, only row numbers."""
    materials, _ = e2.load_materials(OUT)
    rows = {r["title"]: r for r in json.loads((OUT / "answer_key.json").read_text(encoding="utf-8"))["questions"]}
    ids = {o["ru"]: o["id"] for o in materials["options"]}
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("E2_P*.json"):
        old.unlink()
    people = 0
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        for line in csv.DictReader(handle):
            if line[Q["consent"]].strip() != CONSENT["yes"]:
                continue
            people += 1
            trials = [{"seq": 0, "position": r["position"], "block": r["block"], "condition": r["condition"], "cell": r["cell"],
                       "index_in_block": r["index"], "answer": ids[line[t].strip()], "rt_ms": None}
                      for t, r in rows.items() if (line.get(t) or "").strip()]
            group = BIRTHDAY.index(line[Q["birthday"]].strip())
            if {rows[t]["group"] for t in rows if (line.get(t) or "").strip()} != {group}:
                raise SystemExit(f"row {people}: answers do not belong to group {group + 1}")
            number = lambda k: int(line[Q[k]]) if (line.get(Q[k]) or "").strip().isdigit() else None  # noqa: E731
            s = {"study": "E2", "simulated": simulated, "materials_sha256": materials["sha256"], "participant": f"P{people:03d}",
                 "group": group, "test_run": False, "repeat": line[Q["first"]].strip() != FIRST["yes"], "finished_at": "form",
                 "background": {k: line[Q[k]].strip() for k in ("role", "experience", "ai_use")},
                 "post": {"trust_ai": number("trust_ai"), "hemoscan_help": number("hemoscan_help"),
                          "comment": (line.get(Q["comment"]) or "").strip()}, "trials": trials}
            (folder / f"E2_{s['participant']}.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return people


def fake_csv(n: int, path: Path) -> None:
    """Made-up answers with the form's own column titles, to test this script. Never mixed with real results."""
    materials, key = e2.load_materials(OUT)
    questions = json.loads((OUT / "answer_key.json").read_text(encoding="utf-8"))["questions"]
    ru = {o["id"]: o["ru"] for o in materials["options"]}
    rng = random.Random(7)
    head = ["Отметка времени", *[Q[k] for k in ("consent", "role", "experience", "ai_use", "first", "birthday")],
            *[r["title"] for r in questions], Q["trust_ai"], Q["hemoscan_help"], Q["comment"]]
    with path.open("w", encoding="utf-8", newline="") as handle:
        w = csv.DictWriter(handle, head)
        w.writeheader()
        for i in range(n):
            g, skill = rng.randrange(3), rng.uniform(0.45, 0.85)
            line = {"Отметка времени": "", Q["consent"]: CONSENT["yes"], Q["role"]: ROLE[-1], Q["experience"]: EXPERIENCE[0],
                    Q["ai_use"]: AI_USE[1], Q["first"]: FIRST["no" if i == 3 else "yes"], Q["birthday"]: BIRTHDAY[g],
                    Q["trust_ai"]: 3, Q["hemoscan_help"]: 4, Q["comment"]: ""}
            for r in (r for r in questions if r["group"] == g):
                cell, k = materials["cells"][r["cell"]], key[r["cell"]]
                follow = 0.0 if r["condition"] == "A" else 0.55 if k["ai_wrong"] else 0.8
                if r["condition"] == "C" and cell["status"] == "flagged":
                    follow = 0.25 if k["ai_wrong"] else 0.6
                x = rng.random()
                line[r["title"]] = ru[cell["ai"] if x < follow else e2.target(k["truth"]) if rng.random() < skill else rng.choice(list(ru))]
            w.writerow(line)
        w.writerow({Q["consent"]: CONSENT["no"]})


def power(runs: int = 1500) -> None:
    """Share of simulated studies where all three registered conditions hold (4 AI errors per block, 3 flagged)."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(SEED)
    for flagged_to, name in ((0.25, "55 -> 32 %"), (0.35, "55 -> 40 %")):
        for n in (30, 45, 60, 90):
            hits = 0
            for _ in range(runs):
                shift = rng.normal(0, 0.15, n)  # people differ in how readily they trust an answer
                p = lambda q: np.clip(q + shift, 0.02, 0.98)  # noqa: E731
                b = rng.binomial(4, p(0.55)) / 4
                c = (rng.binomial(3, p(flagged_to)) + rng.binomial(1, p(0.55))) / 4
                diff = c - b
                boot = diff[rng.integers(0, n, (400, n))].mean(axis=1)
                hits += bool(diff.mean() < 0 and np.percentile(boot, 97.5) < 0 and wilcoxon(diff, zero_method="zsplit").pvalue < 0.05)
            print(f"{name}, {n} participants: {hits / runs:.0%}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("power")
    sub.add_parser("simulate").add_argument("n", type=int)
    sub.add_parser("analyse").add_argument("csv", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        build()
    elif args.cmd == "power":
        power()
    else:
        sim = args.cmd == "simulate"
        folder = e2.STUDY / ("results_form_simulated" if sim else "results_form")
        folder.mkdir(exist_ok=True)
        source = folder / "simulated.csv" if sim else args.csv
        if sim:
            fake_csv(args.n, source)
        convert(source, folder, sim)
        res = e2.analyse(folder, simulated=sim, study=OUT)
        print(json.dumps({k: res[k] for k in ("participants", "excluded", "groups", "means", "primary_C_minus_B_automation_bias")},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
