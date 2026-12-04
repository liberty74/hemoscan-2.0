"""E1, general-model row: does a general multimodal model replace HemoScan's own stack?

    python scripts/e1_vlm_arm.py sample    # fixed 300-cell sample of PBC external (seed 2026)
    python scripts/e1_vlm_arm.py run       # asks gemma4:31b-cloud through the local Ollama; resumable
    python scripts/e1_vlm_arm.py analyse   # risk-coverage against HemoScan on the same cells

Registered in docs/research_journal.md before the run (2026-12-04).

The general model sees the original PBC picture (360 x 363), the most it can be
given; HemoScan sees the 128 x 128 crop it uses in the product. The model names
one of the five formula classes or "Other" and its confidence 0-100. "Other" is
its hand-over. Risk = share of wrong answers among accepted cells, as in
scripts/e1_risk_coverage.py: a cell outside the formula is wrong whenever it is
accepted, and a hand-over forced into the formula at the end of the curve is
wrong too.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from e1_risk_coverage import ALPHA, FIVE, aurc, curve, decide, risk_at, wilson  # noqa: E402

OUT = ROOT / "reports/e1_risk_coverage"
CELLS = OUT / "cells_pbc_external.csv"
SAMPLE = OUT / "vlm_sample.csv"
ANSWERS = OUT / "vlm_answers.jsonl"
MODEL = "gemma4:31b-cloud"
OLLAMA = "http://localhost:11434/api/chat"
SEED, TOTAL, MAX_REQUESTS, ROUNDS = 2026, 300, 330, 1000
OPTIONS = FIVE + ["Other"]
RAW_FOLDER = {"Basophil": "basophil", "Eosinophil": "eosinophil", "Lymphocyte": "lymphocyte", "Monocyte": "monocyte",
              "Neutrophil": "neutrophil", "ImmatureGranulocyte": "ig", "Erythroblast": "erythroblast"}
PROMPT = (
    "This is a light-microscope image of a peripheral blood smear stained with May-Grunwald-Giemsa. "
    "Classify the white blood cell in the centre of the image. Choose exactly one answer: "
    "Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil, or Other. Answer Other if the cell is none of "
    "these five, for example an immature granulocyte, an erythroblast or a blast. Also give your confidence "
    "from 0 to 100 that your answer is correct. Reply with JSON only, exactly in this form: "
    '{"class": "<one of the six answers>", "confidence": <integer 0-100>}'
)
SCHEMA = {"type": "object",
          "properties": {"class": {"type": "string", "enum": OPTIONS},
                         "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
          "required": ["class", "confidence"]}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def make_sample() -> list[dict]:
    rows = read_csv(CELLS)
    by_class: dict[str, list[str]] = {}
    for r in rows:
        by_class.setdefault(r["truth"], []).append(r["path"])
    classes = sorted(by_class)
    sizes = [TOTAL // len(classes) + (1 if i < TOTAL % len(classes) else 0) for i in range(len(classes))]
    rng = random.Random(SEED)
    sample = []
    for cls, k in zip(classes, sizes):
        for path in sorted(rng.sample(sorted(by_class[cls]), k)):
            raw = f"data/raw/pbc/{RAW_FOLDER[cls]}/{Path(path).name}"
            if not (ROOT / raw).exists():
                raise SystemExit(f"missing original picture {raw}")
            sample.append({"path": path, "raw": raw, "truth": cls})
    with SAMPLE.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "raw", "truth"])
        writer.writeheader()
        writer.writerows(sample)
    print(f"{len(sample)} cells: " + ", ".join(f"{c} {k}" for c, k in zip(classes, sizes)))
    return sample


def parse(content: str) -> tuple[str, int]:
    text = content.strip()
    start, end = text.find("{"), text.rfind("}")
    obj = json.loads(text[start:end + 1])
    names = {o.lower(): o for o in OPTIONS}
    answer = names[str(obj["class"]).strip().lower()]
    confidence = int(round(float(obj["confidence"])))
    if not 0 <= confidence <= 100:
        raise ValueError(f"confidence {confidence}")
    return answer, confidence


def ask(raw: Path) -> dict:
    import requests

    body = {"model": MODEL, "stream": False, "format": SCHEMA, "options": {"temperature": 0, "seed": 0},
            "messages": [{"role": "user", "content": PROMPT,
                          "images": [base64.b64encode(raw.read_bytes()).decode("ascii")]}]}
    start = time.perf_counter()
    response = requests.post(OLLAMA, json=body, timeout=180)
    seconds = time.perf_counter() - start
    response.raise_for_status()
    return {"content": response.json()["message"]["content"], "seconds": round(seconds, 2)}


def run() -> None:
    sample = read_csv(SAMPLE)
    done = {json.loads(line)["path"] for line in ANSWERS.open(encoding="utf-8")} if ANSWERS.exists() else set()
    requests_made = 0
    with ANSWERS.open("a", encoding="utf-8") as fh:
        for row in sample:
            if row["path"] in done:
                continue
            record = {"path": row["path"], "model": MODEL, "attempts": 0, "answer": None, "confidence": None}
            while record["attempts"] < 2 and record["answer"] is None:
                if requests_made >= MAX_REQUESTS:
                    print(f"request cap {MAX_REQUESTS} reached")
                    return
                record["attempts"] += 1
                requests_made += 1
                try:
                    reply = ask(ROOT / row["raw"])
                    record["seconds"] = reply["seconds"]
                    record["content"] = reply["content"][:400]
                    record["answer"], record["confidence"] = parse(reply["content"])
                    record.pop("error", None)
                except Exception as exc:  # noqa: BLE001 - every failure is recorded, the run goes on
                    record["error"] = f"{type(exc).__name__}: {exc}"[:300]
            record["at"] = datetime.now(timezone.utc).isoformat()
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            done.add(row["path"])
            print(f"{len(done)}/{len(sample)} {row['truth']} -> {record['answer']} {record['confidence']}", flush=True)
    print(f"requests this run: {requests_made}")


def analyse() -> dict:
    sample = read_csv(SAMPLE)
    answers = {}
    for line in ANSWERS.open(encoding="utf-8"):
        rec = json.loads(line)
        answers[rec["path"]] = rec
    missing = [r["path"] for r in sample if r["path"] not in answers]
    if missing:
        raise SystemExit(f"{len(missing)} cells have no answer yet")
    trust = json.loads((ROOT / "configs/trust_calibration.json").read_text(encoding="utf-8"))
    level = trust["models"]["wbc_formula"]["conformal"][ALPHA]
    qhat = np.array([level["qhat"][c] for c in FIVE])
    cached = {r["path"]: r for r in read_csv(CELLS)}
    rows = []
    for r in sample:
        row = dict(cached[r["path"]])
        for k in row:
            if k.startswith(("p5_", "p13_")) or k == "novelty":
                row[k] = float(row[k])
        rows.append(row)
    dec = decide(rows, qhat, threshold=1.0)   # the same code as E1; the novelty flag is not used by any mode

    truth = [r["truth"] for r in sample]
    n = len(sample)
    # General model: accepted when it names a formula class; "Other" and failures are hand-overs.
    v_answer = [answers[r["path"]]["answer"] for r in sample]
    v_conf = np.array([answers[r["path"]]["confidence"] or 0 for r in sample], dtype=float) / 100
    v_accept = np.array([a in FIVE for a in v_answer])
    v_wrong = np.array([not (a in FIVE and a == t) for a, t in zip(v_answer, truth)])
    v_score = np.where(v_accept, v_conf, v_conf - 2.0)
    # HemoScan: the M4 rule, cells ordered by the #13 top probability (M4b); and #13 alone (M1).
    h_wrong, h_score, h_accept = dec["M4b"]["wrong"], dec["M4b"]["score"], dec["M4b"]["accept"]
    m1_score = dec["M1"]["score"]
    top13 = np.array([max(r[f"p13_{c}"] for c in FIVE) for r in rows])

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(ROUNDS)]

    def ci(vals):
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    def rule(wrong, accept):
        k_acc, k_err = int(accept.sum()), int((wrong & accept).sum())
        return {"coverage": round(k_acc / n, 4), "accepted": k_acc, "accepted_errors": k_err,
                "risk": round(k_err / k_acc, 4) if k_acc else None, "risk_ci95": wilson(k_err, k_acc)}

    h_cov = float(h_accept.mean())

    def at_h_cov(idx):
        cov = h_accept[idx].mean()
        hr = (h_wrong[idx] & h_accept[idx]).sum() / max(1, h_accept[idx].sum())
        return risk_at(v_wrong[idx], v_score[idx], cov) - hr

    labels6 = [t if t in FIVE else "Other" for t in truth]
    pred6 = [a if a in OPTIONS else "Other" for a in v_answer]
    f1s = {}
    for c in OPTIONS:
        tp = sum(1 for t, p in zip(labels6, pred6) if t == c and p == c)
        fp = sum(1 for t, p in zip(labels6, pred6) if t != c and p == c)
        fn = sum(1 for t, p in zip(labels6, pred6) if t == c and p != c)
        f1s[c] = round(2 * tp / (2 * tp + fp + fn), 4) if tp + fp + fn else None
    seconds = [answers[r["path"]].get("seconds") for r in sample if answers[r["path"]].get("seconds") is not None]
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "model": MODEL, "cells": n,
        "outside_formula": int(sum(t not in FIVE for t in truth)),
        "failed_answers": int(sum(a is None for a in v_answer)),
        "requests": int(sum(answers[r["path"]]["attempts"] for r in sample)),
        "median_seconds": round(float(np.median(seconds)), 2) if seconds else None,
        "general": {"accuracy_six_labels": round(float(np.mean([t == p for t, p in zip(labels6, pred6)])), 4),
                    "macro_f1_six_labels": round(float(np.mean([v for v in f1s.values() if v is not None])), 4),
                    "f1_by_label": f1s, "rule": rule(v_wrong, v_accept),
                    "aurc": round(aurc(v_wrong, v_score), 4), "aurc_ci95": ci([aurc(v_wrong[b], v_score[b]) for b in boots]),
                    "risk_at_hemoscan_coverage": round(risk_at(v_wrong, v_score, h_cov), 4),
                    "accepted_errors_conf90": int((v_wrong & v_accept & (v_conf >= 0.9)).sum()),
                    "answers": {o: int(sum(a == o for a in v_answer)) for o in OPTIONS}},
        "hemoscan": {"rule": rule(h_wrong, h_accept), "aurc": round(aurc(h_wrong, h_score), 4),
                     "aurc_ci95": ci([aurc(h_wrong[b], h_score[b]) for b in boots]),
                     "accepted_errors_p90": int((h_wrong & h_accept & (top13 >= 0.9)).sum())},
        "one_model": {"aurc": round(aurc(h_wrong, m1_score), 4), "risk_at_hemoscan_coverage": round(risk_at(h_wrong, m1_score, h_cov), 4)},
        "paired": {
            "general-hemoscan AURC": {"diff": round(aurc(v_wrong, v_score) - aurc(h_wrong, h_score), 4),
                                      "ci95": ci([aurc(v_wrong[b], v_score[b]) - aurc(h_wrong[b], h_score[b]) for b in boots])},
            "general-hemoscan risk at hemoscan coverage": {"diff": round(at_h_cov(np.arange(n)), 4),
                                                           "ci95": ci([at_h_cov(b) for b in boots])},
        },
    }
    (OUT / "vlm_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(v_wrong, v_score, h_wrong, h_score, m1_score, res)
    (OUT / "E1_VLM.md").write_text(markdown(res), encoding="utf-8")
    return res


def plot(v_wrong, v_score, h_wrong, h_score, m1_score, res) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    for wrong, score, color, ls, label in (
            (h_wrong, m1_score, "#9aa0a6", "-", f"одна модель (#13) · AURC {res['one_model']['aurc'] * 100:.1f}"),
            (v_wrong, v_score, "#7b1fa2", "-", f"общая модель {MODEL} · AURC {res['general']['aurc'] * 100:.1f}"),
            (h_wrong, h_score, "#d93025", "-", f"HemoScan · AURC {res['hemoscan']['aurc'] * 100:.1f}")):
        risk = curve(wrong, score)
        cov = np.arange(1, len(risk) + 1) / len(risk)
        ax.plot(cov * 100, risk * 100, color=color, ls=ls, lw=2 if "HemoScan" in label else 1.4, label=label)
    for key, color in (("general", "#7b1fa2"), ("hemoscan", "#d93025")):
        r = res[key]["rule"]
        if r["risk"] is not None:
            ax.plot(r["coverage"] * 100, r["risk"] * 100, "o", color=color, ms=6)
    ax.set_xlabel("Покрытие: доля клеток, принятых автоматически, %")
    ax.set_ylabel("Риск: доля ошибок среди принятых, %")
    ax.set_title(f"PBC, {res['cells']} клеток: HemoScan и общая мультимодальная модель", fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "e1_vlm_pbc.png")
    plt.close(fig)


def markdown(res: dict) -> str:
    g, h = res["general"], res["hemoscan"]
    gr, hr = g["rule"], h["rule"]
    pa = res["paired"]

    def pct(x):
        return "—" if x is None else f"{x * 100:.1f}%"

    def d(key, scale=100):
        v = pa[key]
        return f"{v['diff'] * scale:+.1f} ({v['ci95'][0] * scale:+.1f}…{v['ci95'][1] * scale:+.1f})"

    return "\n".join([
        "# E1. Строка «общая модель»: HemoScan против общей мультимодальной модели", "",
        f"Сгенерировано `scripts/e1_vlm_arm.py`, {res['generated_at'][:10]}. Условия записаны в "
        "`docs/research_journal.md` до прогона.", "",
        f"Клетки: {res['cells']} из PBC external, поровну по семи классам (seed {SEED}); вне формулы — "
        f"{res['outside_formula']}. Общая модель {MODEL} видит исходный снимок 360 × 363 и называет один из пяти "
        "классов формулы или «Другое» с уверенностью 0–100; «Другое» — её передача человеку. HemoScan видит "
        "вырезанную клетку 128 × 128, как в продукте. Запросов: "
        f"{res['requests']}, без ответа: {res['failed_answers']}, медиана ответа: {res['median_seconds']} с.", "",
        "| | Принято сам | Риск среди принятых (95% ДИ) | Принятых ошибок | Из них с уверенностью ≥ 90 | AURC (95% ДИ) |",
        "|---|---|---|---|---|---|",
        f"| HemoScan | {pct(hr['coverage'])} | {pct(hr['risk'])} ({pct(hr['risk_ci95'][0])}–{pct(hr['risk_ci95'][1])}) | "
        f"{hr['accepted_errors']} | {h['accepted_errors_p90']} | {h['aurc'] * 100:.1f} ({h['aurc_ci95'][0] * 100:.1f}–{h['aurc_ci95'][1] * 100:.1f}) |",
        f"| {MODEL} | {pct(gr['coverage'])} | {pct(gr['risk'])} ({pct(gr['risk_ci95'][0])}–{pct(gr['risk_ci95'][1])}) | "
        f"{gr['accepted_errors']} | {g['accepted_errors_conf90']} | {g['aurc'] * 100:.1f} ({g['aurc_ci95'][0] * 100:.1f}–{g['aurc_ci95'][1] * 100:.1f}) |",
        f"| одна модель (#13) | 100% | — | — | — | {res['one_model']['aurc'] * 100:.1f} |", "",
        f"- Общая модель при той же доле принятых, что у HemoScan: риск {pct(g['risk_at_hemoscan_coverage'])}; "
        f"одна модель #13 — {pct(res['one_model']['risk_at_hemoscan_coverage'])}.",
        f"- Парные разности (общая модель минус HemoScan, 95% ДИ): AURC {d('general-hemoscan AURC')}; "
        f"риск при доле HemoScan {d('general-hemoscan risk at hemoscan coverage')} п. п. Плюс — HemoScan лучше.",
        f"- Общая модель по шести ответам (пять классов + «Другое»): точность {pct(g['accuracy_six_labels'])}, "
        f"macro-F1 {g['macro_f1_six_labels']:.2f}. Ответы: "
        + ", ".join(f"{k} {v}" for k, v in g["answers"].items()) + ".",
        "- Для сравнения: GPT-4o на клетках крови — F1 0,22 без примеров (Kukuljan и др., Scientific Reports, 2026).",
        "", "![HemoScan и общая модель](e1_vlm_pbc.png)", ""])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["sample", "run", "analyse"])
    args = ap.parse_args(argv)
    if args.step == "sample":
        make_sample()
    elif args.step == "run":
        run()
    else:
        res = analyse()
        print(json.dumps({k: res[k] for k in ("general", "hemoscan", "one_model", "paired")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
