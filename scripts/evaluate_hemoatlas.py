"""The HemoAtlas gate, item by item, on the cached portraits (docs/hemoscan_2_0/RETRAINING_GATES.md).

    python scripts/hemoatlas_features.py      # first: portraits of every set
    python scripts/evaluate_hemoatlas.py

Bank: KU-Optofil train, nine classes. Novelty = mean cosine distance to the 10
nearest bank cells; threshold = 95th percentile on KU-Optofil val. Vote = most
common class among the 20 nearest; similar cells = the 5 nearest.

  A  unknown-object flag:  KU test <= 10 %; each not-a-white-cell set >= 80 %
  B  case rule:            PBC external and Zenodo external <= 5 % each (with A)
  C  second opinion:       where #5 and #13 agree (five classes): PBC — disagrees
                           with >= 50 % of their errors and <= 10 % of their
                           right answers; KU test — <= 5 % of right answers
  D  similar cells:        5-nearest majority = truth, PBC >= 80 %, KU test >= 90 %
  E  speed:                measured before quality, not met (recorded in the gate)
  implementation check:    bank PBC dev, 20 nearest on PBC external, balanced accuracy >= 0.75

Writes reports/evaluation_hemoatlas/hemoatlas_gate.json and .md.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hemoscan.atlas import ReferenceBank, percentile_threshold  # noqa: E402

FEATURES = ROOT / "data/processed/hemoatlas_features"
OUT = ROOT / "reports/evaluation_hemoatlas"
FIVE = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
K_NOVELTY, K_VOTE, K_SIMILAR, PERCENTILE = 10, 20, 5, 95.0
PROBES = {"probe_rbc": "О1 эритроциты", "probe_platelet": "О2 тромбоциты", "probe_background": "О3 фон",
          "probe_ku_platelet": "О4 гигантские тромбоциты и скопления KU"}


def load(name: str) -> dict:
    data = np.load(FEATURES / f"{name}.npz", allow_pickle=False)
    return {"features": data["features"], "labels": [str(x) for x in data["labels"]],
            "paths": [str(x) for x in data["paths"]], "sha": str(data["weights_sha256"])}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def rate(mask) -> dict:
    mask = np.asarray(mask, dtype=bool)
    k, n = int(mask.sum()), int(mask.size)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def balanced_accuracy(truth: list[str], pred: list[str]) -> float:
    classes = sorted(set(truth))
    recalls = [np.mean([p == c for t, p in zip(truth, pred) if t == c]) for c in classes]
    return float(np.mean(recalls))


def pair_predictions(paths: list[str]) -> tuple[list[str], list[str]]:
    """Top class of #5 and #13 on the same crops, preprocessing as in the product."""
    import evaluate_wbc_crops as ewc

    out = []
    for kind, checkpoint in ewc.REGISTERED["formula"].values():
        names, probs = ewc.predict(kind, checkpoint, [ROOT / p for p in paths])
        out.append([names[i] for i in probs.argmax(1)])
    return out[0], out[1]


def second_opinion(name: str, data: dict, bank: ReferenceBank) -> dict:
    keep = [i for i, lab in enumerate(data["labels"]) if lab in FIVE]
    truth = [data["labels"][i] for i in keep]
    paths = [data["paths"][i] for i in keep]
    feats = data["features"][keep]
    pt, keras = pair_predictions(paths)
    vote = bank.vote(feats, K_VOTE)
    agree = [a == b for a, b in zip(pt, keras)]
    wrong = [ag and a != t for ag, a, t in zip(agree, pt, truth)]
    right = [ag and a == t for ag, a, t in zip(agree, pt, truth)]
    differs = [v != a for v, a in zip(vote, pt)]
    caught = [d for d, w in zip(differs, wrong) if w]
    false_hint = [d for d, r in zip(differs, right) if r]
    by_vote = Counter(v for v, w, d in zip(vote, wrong, differs) if w and d)
    return {
        "cells_five_classes": len(truth),
        "pair_agrees": rate(agree),
        "pair_wrong_when_agreeing": int(sum(wrong)),
        "atlas_disagrees_on_pair_errors": rate(caught),
        "atlas_disagrees_on_pair_right": rate(false_hint),
        "atlas_vote_when_catching": dict(by_vote.most_common()),
        "pair_error_classes": dict(Counter(f"{t}->{a}" for t, a, w in zip(truth, pt, wrong) if w).most_common(8)),
    }


def similar_majority(data: dict, bank: ReferenceBank) -> dict:
    keep = [i for i, lab in enumerate(data["labels"]) if lab in FIVE]
    truth = [data["labels"][i] for i in keep]
    vote = bank.vote(data["features"][keep], K_SIMILAR)
    per_class = {c: rate([v == t for v, t in zip(vote, truth) if t == c]) for c in FIVE}
    return {"majority_correct": rate([v == t for v, t in zip(vote, truth)]), "per_class": per_class}


def main() -> int:
    sets = {p.stem: load(p.stem) for p in sorted(FEATURES.glob("*.npz"))}
    shas = {d["sha"] for d in sets.values()}
    assert len(shas) == 1, f"features from different weights: {shas}"
    train = sets["ku_train"]
    bank = ReferenceBank(train["features"], tuple(train["labels"]), tuple(train["paths"]))

    novelty = {name: bank.novelty(d["features"], K_NOVELTY) for name, d in sets.items() if name != "ku_train"}
    threshold = percentile_threshold(novelty["ku_val"], PERCENTILE)
    flagged = {name: rate(scores > threshold) for name, scores in novelty.items()}
    per_class = {name: {c: rate([s > threshold for s, l in zip(novelty[name], sets[name]["labels"]) if l == c])
                        for c in sorted(set(sets[name]["labels"]))}
                 for name in ("ku_test", "pbc_external", "zenodo_external")}
    ku_plt = sets["probe_ku_platelet"]
    ku_plt_kind = {kind: rate([s > threshold for s, p in zip(novelty["probe_ku_platelet"], ku_plt["paths"])
                               if Path(p).name.startswith(kind)]) for kind in ("cluster", "giant")}

    dev = sets["pbc_dev"]
    dev_bank = ReferenceBank(dev["features"], tuple(dev["labels"]), tuple(dev["paths"]))
    ext = sets["pbc_external"]
    implementation = balanced_accuracy(ext["labels"], dev_bank.vote(ext["features"], K_VOTE))

    c_pbc = second_opinion("pbc_external", ext, bank)
    c_ku = second_opinion("ku_test", sets["ku_test"], bank)
    d_pbc = similar_majority(ext, bank)
    d_ku = similar_majority(sets["ku_test"], bank)

    check = {
        "implementation": implementation >= 0.75,
        "A1": flagged["ku_test"]["rate"] <= 0.10,
        "A2": all(flagged[p]["rate"] >= 0.80 for p in PROBES),
        "B1": flagged["pbc_external"]["rate"] <= 0.05 and flagged["zenodo_external"]["rate"] <= 0.05,
        "C1": (c_pbc["atlas_disagrees_on_pair_errors"]["rate"] or 0) >= 0.50
              and c_pbc["atlas_disagrees_on_pair_right"]["rate"] <= 0.10,
        "C2": c_ku["atlas_disagrees_on_pair_right"]["rate"] <= 0.05,
        "D": d_pbc["majority_correct"]["rate"] >= 0.80 and d_ku["majority_correct"]["rate"] >= 0.90,
        "E": False,
    }
    passed = {
        "A_unknown_object_flag": check["implementation"] and check["A1"] and check["A2"],
        "B_case_rule": check["implementation"] and check["A1"] and check["A2"] and check["B1"],
        "C_second_opinion": check["implementation"] and check["C1"] and check["C2"],
        "D_similar_cells": check["implementation"] and check["D"],
        "E_speed": False,
    }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights_sha256": shas.pop(),
        "bank": {"set": "ku_train", "cells": len(train["labels"]), "classes": dict(Counter(train["labels"]))},
        "k": {"novelty": K_NOVELTY, "vote": K_VOTE, "similar": K_SIMILAR}, "percentile": PERCENTILE,
        "threshold_cosine_distance": round(threshold, 5),
        "flagged": flagged, "flagged_per_class": per_class, "ku_platelet_by_kind": ku_plt_kind,
        "novelty_median": {n: round(float(np.median(s)), 4) for n, s in novelty.items()},
        "implementation_check_balanced_accuracy": round(implementation, 4),
        "second_opinion": {"pbc_external": c_pbc, "ku_test": c_ku},
        "similar_cells": {"pbc_external": d_pbc, "ku_test": d_ku},
        "checks": check, "passed": passed,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hemoatlas_gate.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "hemoatlas_gate.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    return 0


def pct(r: dict) -> str:
    return f"{100 * r['rate']:.1f} % ({r['k']}/{r['n']})" if r["rate"] is not None else "—"


def mark(ok: bool) -> str:
    return "пройден" if ok else "не пройден"


def markdown(r: dict) -> str:
    f, c, s = r["flagged"], r["checks"], r["second_opinion"]
    lines = [
        "# HemoAtlas: проверка по правилу, записанному заранее",
        "",
        f"Атлас — KU-Optofil train ({r['bank']['cells']} клеток, 9 классов). Порог непохожести — "
        f"{r['percentile']:.0f}-й процентиль на KU-Optofil val: косинусная дистанция {r['threshold_cosine_distance']}.",
        "",
        "| Пункт | Что | Порог | Результат | Итог |",
        "|---|---|---|---|---|",
        f"| — | проверка реализации: 20 ближайших, банк PBC dev → PBC external, сбалансированная точность | ≥ 0,75 | "
        f"{r['implementation_check_balanced_accuracy']:.3f} | {mark(c['implementation'])} |",
        f"| A1 | KU-Optofil test, помечено «неизвестный объект» | ≤ 10 % | {pct(f['ku_test'])} | {mark(c['A1'])} |",
    ]
    for key, label in PROBES.items():
        lines.append(f"| A2 | {label} | ≥ 80 % | {pct(f[key])} | {mark(f[key]['rate'] >= 0.80)} |")
    lines += [
        f"| B1 | PBC external (нормальные лейкоциты) | ≤ 5 % | {pct(f['pbc_external'])} | {mark(f['pbc_external']['rate'] <= 0.05)} |",
        f"| B1 | Zenodo external (нормальные лейкоциты) | ≤ 5 % | {pct(f['zenodo_external'])} | {mark(f['zenodo_external']['rate'] <= 0.05)} |",
        f"| C1 | PBC: атлас не согласен с ошибками пары №5 + №13 | ≥ 50 % | "
        f"{pct(s['pbc_external']['atlas_disagrees_on_pair_errors'])} | |",
        f"| C1 | PBC: атлас не согласен с верными ответами пары | ≤ 10 % | "
        f"{pct(s['pbc_external']['atlas_disagrees_on_pair_right'])} | {mark(c['C1'])} |",
        f"| C2 | KU test: не согласен с верными ответами пары | ≤ 5 % | "
        f"{pct(s['ku_test']['atlas_disagrees_on_pair_right'])} | {mark(c['C2'])} |",
        f"| D | 5 похожих: класс большинства верный, PBC | ≥ 80 % | "
        f"{pct(r['similar_cells']['pbc_external']['majority_correct'])} | |",
        f"| D | 5 похожих: класс большинства верный, KU test | ≥ 90 % | "
        f"{pct(r['similar_cells']['ku_test']['majority_correct'])} | {mark(c['D'])} |",
        "| E | скорость, медиана на клетку | ≤ 50 мс | около 190 мс (измерено до проверки качества) | не пройден |",
        "",
        "## Части",
        "",
        "| Часть | Итог |",
        "|---|---|",
    ]
    names = {"A_unknown_object_flag": "A. Пометка «неизвестный объект»", "B_case_rule": "B. Правило кейса",
             "C_second_opinion": "C. Второе мнение о типе", "D_similar_cells": "D. Пять похожих клеток",
             "E_speed": "E. Скорость"}
    lines += [f"| {names[k]} | {mark(v)} |" for k, v in r["passed"].items()]
    lines += ["", "## Подробности", "",
              f"Гигантские тромбоциты и скопления KU отдельно: скопления {pct(r['ku_platelet_by_kind']['cluster'])}, "
              f"гигантские {pct(r['ku_platelet_by_kind']['giant'])}.", "",
              "Помечено по классам (нормальные лейкоциты):", ""]
    for name, rows in r["flagged_per_class"].items():
        lines.append(f"- {name}: " + ", ".join(f"{cls} {pct(v)}" for cls, v in rows.items()))
    for name in ("pbc_external", "ku_test"):
        so = s[name]
        lines += ["", f"Второе мнение, {name}: пара согласна на {pct(so['pair_agrees'])}; ошибок пары при согласии "
                      f"{so['pair_wrong_when_agreeing']}; частые ошибки: {so['pair_error_classes']}; "
                      f"мнение атласа, когда он поймал ошибку: {so['atlas_vote_when_catching']}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
