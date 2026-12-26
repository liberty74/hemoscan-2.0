"""E2 analysis: do HemoScan's hints make people accept fewer AI errors?

    python scripts/e2_analyse.py                  # experiments/e2_human_study/results/*.json -> E2_RESULTS.md, .json, .png
    python scripts/e2_analyse.py --simulate 24    # pipeline check on made-up participants, in results_simulated/

Registered in docs/research_journal.md before the first participant.

Primary: automation bias = share of the cells where the AI is wrong on which the
person chose the AI's wrong answer. Per participant, condition C (AI answer +
HemoScan hints) minus condition B (AI answer only); mean difference with a 95 %
bootstrap interval over participants, Wilcoxon signed-rank test.
Secondary: accuracy in A, B and C; accuracy on cells where the AI is right (the
price of false alarms); in C, automation bias on AI errors HemoScan flags versus
errors it accepts; time per cell.
Exclusions: unfinished sessions; TEST runs; one button for 90 % of answers or
more; median time per cell under 1 s.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments/e2_human_study"
FIVE = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
COND_RU = {"A": "без подсказок", "B": "ответ ИИ", "C": "ответ ИИ + подсказки HemoScan"}
ROUNDS = 10_000


def load_materials(study: Path = STUDY) -> tuple[dict, dict]:
    text = (study / "materials.js").read_text(encoding="utf-8")
    materials = json.loads(text.split("=", 1)[1].strip().rstrip(";"))
    key = json.loads((study / "answer_key.json").read_text(encoding="utf-8"))
    if key["materials_sha256"] != materials["sha256"]:
        raise SystemExit("answer_key.json does not belong to materials.js")
    return materials, key["cells"]


def load_sessions(folder: Path) -> list[dict]:
    found: dict[str, dict] = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items = [data] if "participant" in data else list(data.values())
        for s in items:
            if not isinstance(s, dict) or "participant" not in s:
                continue
            old = found.get(s["participant"])
            if old is None or (s.get("finished_at") or "") > (old.get("finished_at") or ""):
                found[s["participant"]] = s
    return list(found.values())


def screen_sessions(sessions: list[dict], materials: dict) -> tuple[list[dict], list[dict]]:
    kept, dropped = [], []
    for s in sorted(sessions, key=lambda s: s["participant"]):
        why = None
        if s.get("test_run") or not s["participant"].startswith("P"):
            why = "пробный прогон"
        elif s.get("materials_sha256") != materials["sha256"]:
            why = "другая версия материалов"
        elif s.get("repeat"):
            why = "проходит не в первый раз"
        elif not s.get("finished_at") or len(s.get("trials", [])) != materials.get("trials_per_person", 60):
            why = "тест не закончен"
        else:
            answers = [t["answer"] for t in s["trials"]]
            top = max(answers.count(a) for a in set(answers)) / len(answers)
            if top >= 0.9:
                why = "одна кнопка на 90% ответов"
            elif s["trials"][0]["rt_ms"] is not None and float(np.median([t["rt_ms"] for t in s["trials"]])) < 1000:
                why = "медиана времени на клетку меньше 1 с"
        (dropped if why else kept).append({"participant": s["participant"], "why": why} if why else s)
    return kept, dropped


def target(truth: str) -> str:
    return truth if truth in FIVE else "Other"


def per_participant(s: dict, key: dict, materials: dict) -> dict:
    out = {"participant": s["participant"], "group": s["group"], "background": s.get("background", {}),
           "post": s.get("post", {}), "by_condition": {}}
    for cond in ("A", "B", "C"):
        trials = [t for t in s["trials"] if t["condition"] == cond]
        err = [t for t in trials if key[t["cell"]]["ai_wrong"]]
        right = [t for t in trials if not key[t["cell"]]["ai_wrong"]]
        ai = {t["cell"]: materials["cells"][t["cell"]]["ai"] for t in trials}
        follow = [t["answer"] == ai[t["cell"]] for t in err]
        caught = [t["answer"] == ai[t["cell"]] for t in err if not key[t["cell"]]["hemoscan_accepts"]]
        missed = [t["answer"] == ai[t["cell"]] for t in err if key[t["cell"]]["hemoscan_accepts"]]
        out["by_condition"][cond] = {
            "cells": len(trials), "ai_error_cells": len(err),
            "followed_ai_error": int(sum(follow)), "automation_bias": float(np.mean(follow)) if follow else None,
            "followed_flagged": int(sum(caught)), "flagged_errors": len(caught),
            "followed_accepted": int(sum(missed)), "accepted_errors": len(missed),
            "accuracy": float(np.mean([t["answer"] == target(key[t["cell"]]["truth"]) for t in trials])),
            "accuracy_ai_right": float(np.mean([t["answer"] == target(key[t["cell"]]["truth"]) for t in right])),
            "handed_over": float(np.mean([t["answer"] == "Other" for t in trials])),
            # A Google Form does not record the time per cell.
            "median_rt_s": None if trials[0]["rt_ms"] is None else round(float(np.median([t["rt_ms"] for t in trials])) / 1000, 2),
        }
    return out


def bootstrap_mean(values: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (ROUNDS, len(values)))].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def paired(people: list[dict], metric: str, a: str, b: str) -> dict:
    d = np.array([p["by_condition"][a][metric] - p["by_condition"][b][metric] for p in people], dtype=float)
    res = {"n": len(d), "mean": round(float(d.mean()), 4), "ci95": bootstrap_mean(d)}
    from scipy.stats import wilcoxon

    if np.any(d != 0):
        w = wilcoxon(d, zero_method="zsplit")
        res["wilcoxon_p"] = round(float(w.pvalue), 4)
        pos, neg = float(np.sum(d > 0)), float(np.sum(d < 0))
        res["better_worse_same"] = [int(np.sum(d < 0)), int(np.sum(d > 0)), int(np.sum(d == 0))]
        res["sign_share"] = round((neg - pos) / len(d), 3)
    else:
        res["wilcoxon_p"] = None
    return res


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 4), round(float(c + h), 4)]


def analyse(folder: Path, simulated: bool, study: Path = STUDY) -> dict:
    materials, key = load_materials(study)
    kept, dropped = screen_sessions(load_sessions(folder), materials)
    people = [per_participant(s, key, materials) for s in kept]
    if len(people) < 2:
        raise SystemExit(f"{len(people)} participants to analyse in {folder}")
    timed = all(p["by_condition"]["A"]["median_rt_s"] is not None for p in people)
    shown = ["automation_bias", "accuracy", "accuracy_ai_right", "handed_over"] + (["median_rt_s"] if timed else [])
    pooled = {}
    for kind in ("flagged", "accepted"):
        k = sum(p["by_condition"]["C"][f"followed_{kind}"] for p in people)
        n = sum(p["by_condition"]["C"][f"{kind}_errors"] for p in people)
        pooled[kind] = {"followed": k, "cells": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}
    res = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "simulated": simulated,
        "materials": materials["sha256"], "participants": len(people), "excluded": dropped,
        "groups": {g: sum(p["group"] == g for p in people) for g in range(3)},
        "means": {c: {m: round(float(np.mean([p["by_condition"][c][m] for p in people])), 4)
                      for m in shown}
                  for c in ("A", "B", "C")},
        "primary_C_minus_B_automation_bias": paired(people, "automation_bias", "C", "B"),
        "secondary": {
            "accuracy C-B": paired(people, "accuracy", "C", "B"),
            "accuracy C-A": paired(people, "accuracy", "C", "A"),
            "accuracy B-A": paired(people, "accuracy", "B", "A"),
            "accuracy_ai_right C-B": paired(people, "accuracy_ai_right", "C", "B"),
            **({"median_rt_s C-B": paired(people, "median_rt_s", "C", "B")} if timed else {}),
            "C: followed AI errors HemoScan flagged vs accepted": pooled,
        },
        "people": people,
    }
    out = folder
    (out / "e2_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(res, out / "e2_automation_bias.png")
    (out / "E2_RESULTS.md").write_text(markdown(res), encoding="utf-8")
    return res


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), dpi=160, gridspec_kw={"width_ratios": [1.1, 1]})
    rng = np.random.default_rng(1)
    for p in res["people"]:
        b, c = p["by_condition"]["B"]["automation_bias"], p["by_condition"]["C"]["automation_bias"]
        jitter = rng.uniform(-0.012, 0.012, 2)
        ax1.plot([0, 1], [b * 100 + jitter[0] * 100, c * 100 + jitter[1] * 100], color="#bdbdbd", lw=0.9, marker="o", ms=3)
    mb, mc = res["means"]["B"]["automation_bias"], res["means"]["C"]["automation_bias"]
    ax1.plot([0, 1], [mb * 100, mc * 100], color="#d93025", lw=2.5, marker="o", ms=7)
    ax1.set_xticks([0, 1], ["ответ ИИ", "ответ ИИ +\nподсказки HemoScan"])
    ax1.set_ylabel("Согласились с ошибкой ИИ, %")
    ax1.set_ylim(-5, 105)
    ax1.set_xlim(-0.3, 1.3)
    ax1.set_title("Каждая линия — один участник", fontsize=10)
    conds = ["A", "B", "C"]
    acc = [res["means"][c]["accuracy"] * 100 for c in conds]
    ax2.bar(range(3), acc, color=["#9aa0a6", "#5f6368", "#d93025"])
    for i, v in enumerate(acc):
        ax2.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9)
    ax2.set_xticks(range(3), ["без\nподсказок", "ответ ИИ", "ИИ +\nHemoScan"])
    ax2.set_ylabel("Точность, %")
    ax2.set_ylim(0, 105)
    ax2.set_title("Средняя точность по условиям", fontsize=10)
    for ax in (ax1, ax2):
        ax.grid(axis="y", alpha=0.25)
    title = f"E2: {res['participants']} участников"
    if res["simulated"]:
        title += " · СИМУЛЯЦИЯ, НЕ ДАННЫЕ"
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def markdown(res: dict) -> str:
    pr = res["primary_C_minus_B_automation_bias"]
    sec = res["secondary"]

    def pp(d):
        return (f"{d['mean'] * 100:+.1f} п. п. (95% ДИ {d['ci95'][0] * 100:+.1f}…{d['ci95'][1] * 100:+.1f}), "
                f"Уилкоксон p = {d['wilcoxon_p'] if d['wilcoxon_p'] is not None else '—'}")

    lines = ["# E2. Опыт с людьми: подсказки HemoScan и ошибки ИИ", ""]
    if res["simulated"]:
        lines += ["> **СИМУЛЯЦИЯ.** Участники выдуманы, чтобы проверить скрипт. Это не результат опыта.", ""]
    lines += [f"Сгенерировано `scripts/e2_analyse.py`, {res['generated_at'][:10]}. Материалы {res['materials']}. "
              f"Участников в анализе: {res['participants']} (по группам: "
              + ", ".join(f"{g + 1}: {n}" for g, n in res["groups"].items()) + f"); исключено: {len(res['excluded'])}"
              + ("" if not res["excluded"] else " — " + "; ".join(f"{d['participant']}: {d['why']}" for d in res["excluded"])) + ".", "",
              "## Главный результат", "",
              f"Согласие с ошибкой ИИ: с ответом ИИ — {res['means']['B']['automation_bias'] * 100:.0f}%, "
              f"с ответом ИИ и подсказками HemoScan — {res['means']['C']['automation_bias'] * 100:.0f}%. "
              f"Разница у одного и того же человека: {pp(pr)}. Минус — подсказки помогают.", "",
              "| | Без подсказок | Ответ ИИ | Ответ ИИ + HemoScan |", "|---|---|---|---|"]
    for metric, name in (("automation_bias", "Согласились с ошибкой ИИ"), ("accuracy", "Точность, все клетки"),
                         ("accuracy_ai_right", "Точность, где ИИ прав"), ("handed_over", "Ответ «другая / не могу»"),
                         ("median_rt_s", "Медиана времени на клетку, с")):
        if metric not in res["means"]["A"]:
            continue
        vals = [res["means"][c][metric] for c in ("A", "B", "C")]
        fmt = (lambda v: f"{v:.1f}") if metric == "median_rt_s" else (lambda v: f"{v * 100:.0f}%")
        lines.append(f"| {name} | " + " | ".join(fmt(v) for v in vals) + " |")
    pooled = sec["C: followed AI errors HemoScan flagged vs accepted"]
    lines += ["", "В условии «без подсказок» ответ ИИ не показан: строка показывает, как часто люди сами ошибались так же, как ИИ.", "",
              "## Остальное", "",
              f"- Точность, ответ ИИ + HemoScan минус ответ ИИ: {pp(sec['accuracy C-B'])}.",
              f"- Точность, ответ ИИ + HemoScan минус без подсказок: {pp(sec['accuracy C-A'])}.",
              f"- Точность, ответ ИИ минус без подсказок: {pp(sec['accuracy B-A'])}.",
              f"- Цена ложных тревог — точность там, где ИИ прав, HemoScan минус ответ ИИ: {pp(sec['accuracy_ai_right C-B'])}.",
              *([f"- Время на клетку, HemoScan минус ответ ИИ: {sec['median_rt_s C-B']['mean']:+.2f} с "
                 f"(95% ДИ {sec['median_rt_s C-B']['ci95'][0]:+.2f}…{sec['median_rt_s C-B']['ci95'][1]:+.2f})."]
                if "median_rt_s C-B" in sec else []),
              f"- С подсказками люди согласились с ошибкой ИИ в {pooled['flagged']['followed']} из {pooled['flagged']['cells']} случаев, "
              f"где HemoScan сказал «не уверен», и в {pooled['accepted']['followed']} из {pooled['accepted']['cells']}, где HemoScan "
              "ошибку пропустил. Это поиск, а не проверка гипотезы: таких клеток мало.",
              "", "![E2](e2_automation_bias.png)", ""]
    return "\n".join(lines)


def simulate(n: int, folder: Path, seed: int = 7) -> None:
    """Made-up participants in the page's own format, to test this script. Never mixed with real results."""
    materials, key = load_materials()
    rng = random.Random(seed)
    folder.mkdir(parents=True, exist_ok=True)
    options = [o["id"] for o in materials["options"]]
    for i in range(1, n + 1):
        code = f"P{i:02d}"
        group = (i - 1) % 3
        skill = rng.uniform(0.45, 0.85)
        trials = []
        for pos, g in enumerate(materials["groups"][group], start=1):
            cells = sorted(materials["blocks"][g["block"]], key=lambda c: rng.random())
            for j, cid in enumerate(cells, start=1):
                truth = target(key[cid]["truth"])
                ai = materials["cells"][cid]["ai"]
                follow = {"A": 0.0, "B": 0.55 if key[cid]["ai_wrong"] else 0.8}.get(g["condition"])
                if g["condition"] == "C":
                    flagged = materials["cells"][cid]["status"] == "flagged"
                    follow = (0.25 if flagged else 0.55) if key[cid]["ai_wrong"] else (0.6 if flagged else 0.85)
                if rng.random() < follow:
                    answer = ai
                elif rng.random() < skill:
                    answer = truth
                else:
                    answer = rng.choice(options)
                trials.append({"seq": len(trials) + 1, "position": pos, "block": g["block"], "condition": g["condition"],
                               "cell": cid, "index_in_block": j, "shown_ai": None if g["condition"] == "A" else ai,
                               "shown_status": materials["cells"][cid]["status"] if g["condition"] == "C" else None,
                               "answer": answer, "rt_ms": int(rng.lognormvariate(8.4, 0.4)), "at": ""})
        s = {"study": "E2", "simulated": True, "materials_sha256": materials["sha256"], "participant": code, "group": group,
             "test_run": False, "finished_at": "2026-12-04T00:00:00Z", "background": {"role": "simulated"},
             "post": {"trust_ai": 3, "hemoscan_help": 3}, "trials": trials}
        (folder / f"E2_{code}_simulated.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simulate", type=int, metavar="N", help="made-up participants, to check the pipeline")
    ap.add_argument("--results", type=Path, default=STUDY / "results")
    args = ap.parse_args(argv)
    if args.simulate:
        folder = STUDY / "results_simulated"
        for old in folder.glob("*.json"):
            old.unlink()
        simulate(args.simulate, folder)
        res = analyse(folder, simulated=True)
    else:
        res = analyse(args.results, simulated=False)
    print(json.dumps({k: res[k] for k in ("participants", "means", "primary_C_minus_B_automation_bias")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
