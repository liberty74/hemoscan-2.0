"""E1: risk-coverage of four decision modes on another lab's cells (PBC) and on KU test.

    python scripts/e1_risk_coverage.py            # model outputs cached in reports/e1_risk_coverage/cells_*.csv
    python scripts/e1_risk_coverage.py --refresh  # recompute model outputs

Each white cell either goes into the formula automatically or is handed to a person.

  M1 one model      #13 Keras alone, ranked by its top probability
  M2 averaging      mean of #5 and #13, ranked by the mean's top probability
  M3 two stacks     automatic only where #5 and #13 name the same class;
                    ranked by the lower of the two top probabilities
  M4 full HemoScan  M3 + the #13 conformal set (alpha 0.05) holds one class
                    + the HemoAtlas vote (20 nearest atlas cells) names the same class
  M4b exploratory   the M4 rule, ranked by the #13 top probability instead of the
                    lower of the two; found after looking at E1, checked on pbc_dev
                    (docs/research_journal.md, 2026-12-04)

Risk = share of wrong answers among the cells accepted automatically. A cell
outside the five formula classes (blast, immature granulocyte, erythroblast,
reactive lymphocyte) is wrong whenever it is accepted: the formula cannot name
it, so only a hand-over is right. Curves rank every cell by the mode's score;
cells a rule hands over rank below all accepted ones, so each curve runs to
100 % coverage and the rule sits on it as an operating point.
AURC = area under the risk-coverage curve, lower is better.
Planned before the run: AURC and risk at 80 % and 90 % coverage. Intervals:
KU resamples slides (the first part of the file name, ~100 cells each);
PBC has no patient or slide IDs, so it resamples cells and is optimistic.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hemoscan.atlas import ReferenceBank, percentile_threshold  # noqa: E402

FEATURES = ROOT / "data/processed/hemoatlas_features"
OUT = ROOT / "reports/e1_risk_coverage"
FIVE = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
SETS = {"pbc_external": "PBC, Барселона (чужая лаборатория)",
        "ku_test": "KU-Optofil, тест (та же лаборатория, новые пациенты)",
        "pbc_dev": "PBC, отдельная часть (проверка находки)"}
MODES = {"M1": "одна модель (#13)", "M2": "усреднение #5 и #13", "M3": "два стека раздельно", "M4": "HemoScan полностью",
         "M4b": "HemoScan, порядок по #13 (поиск)"}
PLANNED_COVERAGE = (0.80, 0.90)
K_NOVELTY, K_VOTE, ALPHA, ROUNDS = 10, 20, "0.05", 1000


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def model_outputs(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    import evaluate_wbc_crops as ewc

    out = []
    for kind, checkpoint in ewc.REGISTERED["formula"].values():   # #5 PyTorch, then #13 Keras
        names, probs = ewc.predict(kind, checkpoint, [ROOT / p for p in paths])
        out.append(probs[:, [list(names).index(c) for c in FIVE]])
    return out[0], out[1]


def build_cells(name: str, bank: ReferenceBank, threshold: float, qhat: np.ndarray, refresh: bool) -> list[dict]:
    cache = OUT / f"cells_{name}.csv"
    if cache.exists() and not refresh:
        with cache.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            for k in r:
                if k.startswith(("p5_", "p13_")) or k == "novelty":
                    r[k] = float(r[k])
        return rows
    data = np.load(FEATURES / f"{name}.npz", allow_pickle=False)
    labels = [str(x) for x in data["labels"]]
    paths = [str(x) for x in data["paths"]]
    missing = [p for p in paths if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"{name}: {len(missing)} crops missing, e.g. {missing[0]}")
    p5, p13 = model_outputs(paths)
    vote = bank.vote(data["features"], K_VOTE)
    novelty = bank.novelty(data["features"], K_NOVELTY)
    rows = []
    for i, (path, label) in enumerate(zip(paths, labels)):
        row = {"path": path, "truth": label, "atlas_vote": vote[i], "novelty": float(novelty[i])}
        row.update({f"p5_{c}": float(p5[i, j]) for j, c in enumerate(FIVE)})
        row.update({f"p13_{c}": float(p13[i, j]) for j, c in enumerate(FIVE)})
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    with cache.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def decide(rows: list[dict], qhat: np.ndarray, threshold: float) -> dict:
    p5 = np.array([[r[f"p5_{c}"] for c in FIVE] for r in rows])
    p13 = np.array([[r[f"p13_{c}"] for c in FIVE] for r in rows])
    truth = [r["truth"] for r in rows]
    vote = [r["atlas_vote"] for r in rows]
    a5, a13 = p5.argmax(1), p13.argmax(1)
    mean = (p5 + p13) / 2
    agree = a5 == a13
    member = p13 >= 1.0 - qhat[None, :]
    member[np.arange(len(rows)), a13] = True
    single_set = member.sum(1) == 1
    atlas_ok = np.array([v == FIVE[k] for v, k in zip(vote, a13)])
    novel = np.array([r["novelty"] > threshold for r in rows])
    low = np.minimum(p5.max(1), p13.max(1))
    out = {}
    for mode in MODES:
        if mode == "M1":
            answer, score, accept = a13, p13.max(1), np.ones(len(rows), bool)
        elif mode == "M2":
            answer, score, accept = mean.argmax(1), mean.max(1), np.ones(len(rows), bool)
        elif mode == "M3":
            answer, score, accept = a13, low, agree
        elif mode == "M4":
            answer, score, accept = a13, low, agree & single_set & atlas_ok
        else:
            answer, score, accept = a13, p13.max(1), agree & single_set & atlas_ok
        wrong = np.array([FIVE[k] != t for k, t in zip(answer, truth)])
        out[mode] = {"wrong": wrong, "score": np.where(accept, score, score - 2.0), "accept": accept}
    out["_novel"] = novel
    out["_in_formula"] = np.array([t in FIVE for t in truth])
    return out


def curve(wrong: np.ndarray, score: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, kind="stable")
    return np.cumsum(wrong[order]) / np.arange(1, len(wrong) + 1)


def aurc(wrong: np.ndarray, score: np.ndarray) -> float:
    return float(curve(wrong, score).mean())


def risk_at(wrong: np.ndarray, score: np.ndarray, coverage: float) -> float:
    k = max(1, int(round(coverage * len(wrong))))
    return float(curve(wrong, score)[k - 1])


def slide_groups(rows: list[dict], name: str) -> np.ndarray:
    """KU: the first part of the file name (~100 cells each, a slide); PBC: every cell on its own."""
    if name.startswith("ku"):
        keys = [Path(r["path"]).name.split("_")[0] for r in rows]
    else:
        keys = [r["path"] for r in rows]
    _, index = np.unique(keys, return_inverse=True)
    return index


def resamples(groups: np.ndarray, rounds: int, seed: int = 0) -> list[np.ndarray]:
    members = [np.flatnonzero(groups == g) for g in range(groups.max() + 1)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(rounds):
        pick = rng.integers(0, len(members), len(members))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def ci(vals: list[float]) -> list[float]:
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def summarise(dec: dict, groups: np.ndarray) -> dict:
    n = len(dec["M1"]["wrong"])
    boots = resamples(groups, ROUNDS)
    op_cov = float(dec["M4"]["accept"].mean())
    res = {"cells": n, "groups": int(groups.max() + 1), "outside_formula": int((~dec["_in_formula"]).sum()),
           "atlas_unknown_flag": {"k": int(dec["_novel"].sum()), "n": n}, "matched_coverage": round(op_cov, 4),
           "modes": {}, "paired": {}}
    for mode, d in dec.items():
        if mode.startswith("_"):
            continue
        w, s, acc = d["wrong"], d["score"], d["accept"]
        k_err, k_acc = int((w & acc).sum()), int(acc.sum())
        m = {"name": MODES[mode],
             "aurc": round(aurc(w, s), 4),
             "aurc_ci95": ci([aurc(w[b], s[b]) for b in boots]),
             "error_all_cells": round(float(w.mean()), 4),
             "rule": {"coverage": round(k_acc / n, 4), "accepted": k_acc, "accepted_errors": k_err,
                      "risk": round(k_err / k_acc, 4) if k_acc else None, "risk_ci95": wilson(k_err, k_acc)},
             "risk_at_matched_coverage": round(risk_at(w, s, op_cov), 4),
             "confident_errors_p90": int((w & acc & (s >= 0.9)).sum())}
        for c in PLANNED_COVERAGE:
            key = f"risk_at_{int(c * 100)}"
            m[key] = round(risk_at(w, s, c), 4)
            m[key + "_ci95"] = ci([risk_at(w[b], s[b], c) for b in boots])
        res["modes"][mode] = m

    def paired(diff) -> dict:
        vals = [diff(b) for b in boots]
        return {"diff": round(float(diff(np.arange(n))), 4), "ci95": ci(vals)}

    def against_rule(other: str):
        """Risk of `other` at the coverage of the M4 rule minus the rule's own risk, on the same cells."""
        def diff(idx: np.ndarray) -> float:
            acc, w4 = dec["M4"]["accept"][idx], dec["M4"]["wrong"][idx]
            rule_risk = (w4 & acc).sum() / max(1, acc.sum())
            return risk_at(dec[other]["wrong"][idx], dec[other]["score"][idx], acc.mean()) - rule_risk
        return diff

    def between(a: str, b: str, metric):
        def diff(idx: np.ndarray) -> float:
            return metric(dec[a]["wrong"][idx], dec[a]["score"][idx]) - metric(dec[b]["wrong"][idx], dec[b]["score"][idx])
        return diff

    for other in ("M1", "M2", "M3"):
        res["paired"][f"{other}-M4 risk at M4 coverage"] = paired(against_rule(other))
    res["paired"]["M4-M1 AURC"] = paired(between("M4", "M1", aurc))
    res["paired"]["M4b-M1 AURC"] = paired(between("M4b", "M1", aurc))
    for c in PLANNED_COVERAGE:
        res["paired"][f"M4-M1 risk at {int(c * 100)}"] = paired(between("M4", "M1", lambda w, s, c=c: risk_at(w, s, c)))
        res["paired"][f"M4b-M1 risk at {int(c * 100)}"] = paired(between("M4b", "M1", lambda w, s, c=c: risk_at(w, s, c)))
    return res


def plot(name: str, dec: dict, res: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    colors = {"M1": "#9aa0a6", "M2": "#5f6368", "M3": "#1a73e8", "M4": "#d93025", "M4b": "#d93025"}
    for mode, d in dec.items():
        if mode.startswith("_"):
            continue
        risk = curve(d["wrong"], d["score"])
        cov = np.arange(1, len(risk) + 1) / len(risk)
        m = res["modes"][mode]
        ax.plot(cov * 100, risk * 100, color=colors[mode], lw=2 if mode.startswith("M4") else 1.4,
                ls="--" if mode == "M4b" else "-", label=f"{m['name']} · AURC {m['aurc'] * 100:.2f}")
        if mode in ("M3", "M4"):
            r = m["rule"]
            ax.plot(r["coverage"] * 100, (r["risk"] or 0) * 100, "o", color=colors[mode], ms=6)
    ax.set_xlabel("Покрытие: доля клеток, принятых автоматически, %")
    ax.set_ylabel("Риск: доля ошибок среди принятых, %")
    ax.set_title(SETS[name], fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 100)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    path = OUT / f"e1_risk_coverage_{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%"


def pct_ci(x: float, lo_hi: list[float]) -> str:
    return f"{x * 100:.2f}% ({lo_hi[0] * 100:.2f}–{lo_hi[1] * 100:.2f})"


def pp_ci(d: dict, scale: float = 100) -> str:
    return f"{d['diff'] * scale:+.2f} ({d['ci95'][0] * scale:+.2f}…{d['ci95'][1] * scale:+.2f})"


def markdown(results: dict) -> str:
    lines = ["# E1. Риск–покрытие: что даёт контроль надёжности", "",
             f"Сгенерировано `scripts/e1_risk_coverage.py`, {results['generated_at'][:10]}. "
             "Риск — доля ошибок среди клеток, принятых автоматически. Клетка вне пяти классов формулы "
             "(бласт, незрелый гранулоцит, эритробласт, реактивный лимфоцит) считается ошибкой, если её приняли: "
             "формула не может её назвать, верно только отдать человеку. AURC — площадь под кривой риск–покрытие "
             "(×100, меньше — лучше).", "",
             "Интервалы — 95%, бутстрэп "
             f"{results['bootstrap_rounds']} повторов. На KU пересэмплируются стёкла (первая часть имени файла, "
             "~100 клеток в группе). В PBC нет номеров пациентов и стёкол, поэтому там пересэмплируются клетки, "
             "и интервалы оптимистичные.", "",
             "M4b — поисковый вариант: правило M4 то же, меняется только порядок клеток. Найден после просмотра "
             "результатов на PBC и KU, проверяется на отдельной части PBC (запись в `docs/research_journal.md` "
             "сделана до прогона).", ""]
    for name, res in results["sets"].items():
        modes = res["modes"]
        lines += [f"## {SETS[name]}", "",
                  f"Клеток: {res['cells']}, из них вне формулы: {res['outside_formula']}. "
                  f"Групп для бутстрэпа: {res['groups']}. Флаг атласа «незнакомый объект»: "
                  f"{res['atlas_unknown_flag']['k']} из {res['atlas_unknown_flag']['n']} (в режимы не входит).", "",
                  "**Заявлено в плане до запуска**", "",
                  "| Режим | AURC (95% ДИ) | Риск при покрытии 80% | Риск при покрытии 90% |",
                  "|---|---|---|---|"]
        for mode, m in modes.items():
            lines.append(f"| {m['name']} | {m['aurc'] * 100:.2f} ({m['aurc_ci95'][0] * 100:.2f}–{m['aurc_ci95'][1] * 100:.2f}) | "
                         f"{pct_ci(m['risk_at_80'], m['risk_at_80_ci95'])} | {pct_ci(m['risk_at_90'], m['risk_at_90_ci95'])} |")
        r4 = modes["M4"]["rule"]
        lines += ["", f"**Правило HemoScan и сравнение при том же покрытии ({pct(r4['coverage'], 1)})**", "",
                  "| Режим | Ошибка без отбора | Правило: покрытие | Правило: риск (95% ДИ) | Принятых ошибок | Риск при покрытии M4 |",
                  "|---|---|---|---|---|---|"]
        for mode, m in modes.items():
            if mode == "M4b":
                continue
            r = m["rule"]
            rule_risk = f"{r['risk'] * 100:.2f}% ({r['risk_ci95'][0] * 100:.2f}–{r['risk_ci95'][1] * 100:.2f})" if r["risk"] is not None else "—"
            lines.append(f"| {m['name']} | {pct(m['error_all_cells'])} | {pct(r['coverage'], 1)} | {rule_risk} | "
                         f"{r['accepted_errors']} | {pct(m['risk_at_matched_coverage'])} |")
        pr = res["paired"]
        lines += ["", "**Парные разности (п. п. для риска, ×100 для AURC; 95% ДИ)**", "",
                  f"- Риск при покрытии M4: одна модель минус HemoScan {pp_ci(pr['M1-M4 risk at M4 coverage'])}; "
                  f"усреднение минус HemoScan {pp_ci(pr['M2-M4 risk at M4 coverage'])}; "
                  f"два стека минус HemoScan {pp_ci(pr['M3-M4 risk at M4 coverage'])}. Плюс — HemoScan лучше.",
                  f"- Риск при 80%: HemoScan минус одна модель {pp_ci(pr['M4-M1 risk at 80'])}; "
                  f"при 90%: {pp_ci(pr['M4-M1 risk at 90'])}. Минус — HemoScan лучше.",
                  f"- AURC: HemoScan минус одна модель {pp_ci(pr['M4-M1 AURC'])}; "
                  f"M4b минус одна модель {pp_ci(pr['M4b-M1 AURC'])}. Минус — лучше одной модели.",
                  f"- M4b минус одна модель: риск при 80% {pp_ci(pr['M4b-M1 risk at 80'])}, "
                  f"при 90% {pp_ci(pr['M4b-M1 risk at 90'])}.",
                  "", f"![Риск–покрытие]({Path(res['plot']).name})", ""]
    lines += ["## Как читать", "",
              "- M1 и M2 сами никого не отдают человеку: их «правило» — принять всё (покрытие 100%).",
              "- M3, M4 и M4b — правила HemoScan; точка на графике — где правило стоит на своей кривой. "
              "Отданные человеку клетки стоят в очереди после всех принятых.",
              "- Риск при покрытии M4: каждому режиму дают принять столько же клеток, сколько принимает M4, "
              "самых уверенных по его собственной оценке. Так сравнивается сам отбор, а не число принятых.",
              "- Риск при 80% и 90% и AURC были заявлены в плане до запуска и показаны все, "
              "в том числе там, где HemoScan не выигрывает.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="recompute model outputs")
    ap.add_argument("--cells-only", action="store_true",
                    help="only write the per-cell CSVs (for an environment with TensorFlow but no matplotlib)")
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS), help="cell sets to process")
    args = ap.parse_args(argv)
    train = np.load(FEATURES / "ku_train.npz", allow_pickle=False)
    bank = ReferenceBank(train["features"], tuple(str(x) for x in train["labels"]), tuple(str(x) for x in train["paths"]))
    val = np.load(FEATURES / "ku_val.npz", allow_pickle=False)
    threshold = float(percentile_threshold(bank.novelty(val["features"], K_NOVELTY), 95.0))
    trust = json.loads((ROOT / "configs/trust_calibration.json").read_text(encoding="utf-8"))
    level = trust["models"]["wbc_formula"]["conformal"][ALPHA]
    qhat = np.array([level["qhat"][c] for c in FIVE], dtype=np.float64)
    results = {"generated_at": datetime.now(timezone.utc).isoformat(), "atlas_threshold": round(threshold, 4),
               "conformal_alpha": float(ALPHA), "bootstrap_rounds": ROUNDS, "sets": {}}
    for name in args.sets:
        rows = build_cells(name, bank, threshold, qhat, args.refresh)
        if args.cells_only:
            print(f"{name}: {len(rows)} cells cached")
            continue
        dec = decide(rows, qhat, threshold)
        res = summarise(dec, slide_groups(rows, name))
        res["plot"] = str(plot(name, dec, res).relative_to(ROOT).as_posix())
        results["sets"][name] = res
        for mode, m in res["modes"].items():
            r = m["rule"]
            print(f"{name} {mode}: AURC {m['aurc']:.4f} {m['aurc_ci95']}, rule coverage {r['coverage']:.3f}, "
                  f"risk {r['risk']}, accepted errors {r['accepted_errors']}, risk@M4-coverage {m['risk_at_matched_coverage']:.4f}, "
                  f"risk@80 {m['risk_at_80']:.4f}, risk@90 {m['risk_at_90']:.4f}")
        for key, val in res["paired"].items():
            print(f"  {key}: {val}")
    if args.cells_only:
        return 0
    (OUT / "e1_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "E1_RESULTS.md").write_text(markdown(results), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
