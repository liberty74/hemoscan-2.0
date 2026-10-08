"""The blast signal of a PyTorch/Keras pair as the product combines it: Red if either brain flags.

    python scripts/evaluate_blast_pair.py --pt models/.../best.pt --keras models/.../best.keras --label pair_v2

The Twin Brain gives no veto: a cell is flagged when either model reaches
P(blast) >= 0.5. This reports, on the same product-path crops as
scripts/evaluate_wbc_crops.py, each model alone and the pair (either / both):
blasts found among unseen KU patients, false flags per cell type on KU, PBC
and Zenodo, and the expected false cells on a healthy smear of 100.

It is an additional view for the decision, not a replacement for the
per-stack gate in docs/hemoscan_2_0/RETRAINING_GATES.md.
Writes reports/evaluation_crops/<label>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_wbc_crops import HEALTHY_FORMULA, NAMES_RU, OTHERS, ZENODO, cells, predict, wilson  # noqa: E402

OUT = ROOT / "reports" / "evaluation_crops"
POSITIVE = ("all", "blast")


def flag_prob(kind: str, path: Path, paths: list[Path]) -> np.ndarray:
    names, probs = predict(kind, path, paths)
    return probs[:, next(names.index(c) for c in POSITIVE if c in names)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--keras", type=Path, required=True)
    ap.add_argument("--label", default="blast_pair")
    args = ap.parse_args(argv)
    sets = {"ku_test": cells("ku", "test", ["Blast", *OTHERS]), "pbc": cells("pbc", "external", OTHERS),
            "zenodo": cells("zenodo", "external", ZENODO)}
    views = ("pytorch", "keras", "either", "both")
    results: dict = {v: {} for v in views}
    for set_name, (paths, labels) in sets.items():
        a = flag_prob("pt", args.pt.resolve(), paths) >= 0.5
        b = flag_prob("keras", args.keras.resolve(), paths) >= 0.5
        flags = {"pytorch": a, "keras": b, "either": a | b, "both": a & b}
        y = np.array(labels)
        for view in views:
            results[view][set_name] = {c: {"n": int((y == c).sum()), "flagged": round(float(flags[view][y == c].mean()), 4)}
                                       for c in dict.fromkeys(labels)}
            if set_name == "zenodo":
                f = flags[view]
                results[view]["zenodo_all_white_cells"] = {"n": int(f.size), "flagged": round(float(f.mean()), 4),
                                                           "ci95": wilson(int(f.sum()), int(f.size))}
    for view in views:
        pbc = results[view]["pbc"]
        rate = sum(HEALTHY_FORMULA[c] * pbc[c]["flagged"] for c in HEALTHY_FORMULA)
        ku = results[view]["ku_test"]
        ku_rate = sum(HEALTHY_FORMULA[c] * ku[c]["flagged"] for c in HEALTHY_FORMULA)
        results[view]["healthy_smear_100_wbc_pbc"] = round(100 * rate, 2)
        results[view]["smear_100_wbc_ku_proportions"] = round(100 * ku_rate, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.label}.json").write_text(json.dumps({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pytorch": args.pt.resolve().relative_to(ROOT).as_posix(), "keras": args.keras.resolve().relative_to(ROOT).as_posix(),
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    titles = {"pytorch": "PyTorch", "keras": "Keras", "either": "Пара: любой (как в продукте)", "both": "Пара: оба"}
    lines = ["# Сигнал бласта: пара PyTorch + Keras", "",
             "В продукте клетка отмечается, если её отметил любой из двух стеков. Флаг — P ≥ 0,5.", "",
             "| | " + " | ".join(titles[v] for v in views) + " |", "|---|" + "---|" * len(views)]
    rows = [("ku_test", "Blast", "KU: бласты (нужно найти)")] + [("ku_test", c, f"KU: {NAMES_RU[c]}") for c in OTHERS] \
        + [("pbc", c, f"PBC: {NAMES_RU[c]}") for c in OTHERS if c != "ReactiveLymphocyte"] \
        + [("zenodo", c, f"Zenodo: {NAMES_RU[c]}") for c in ZENODO]
    for set_name, cls, title in rows:
        lines.append(f"| {title} | " + " | ".join(f"{results[v][set_name][cls]['flagged']:.1%}" for v in views) + " |")
    lines.append("| Здоровый мазок PBC, ложных клеток на 100 | " + " | ".join(f"{results[v]['healthy_smear_100_wbc_pbc']}" for v in views) + " |")
    lines.append("| Мазок KU (те же пропорции), ложных на 100 | " + " | ".join(f"{results[v]['smear_100_wbc_ku_proportions']}" for v in views) + " |")
    lines.append("| Zenodo, все лейкоциты (95 %) | " + " | ".join(
        f"{results[v]['zenodo_all_white_cells']['flagged']:.1%} ({results[v]['zenodo_all_white_cells']['ci95'][0]:.1%}–"
        f"{results[v]['zenodo_all_white_cells']['ci95'][1]:.1%})" for v in views) + " |")
    (OUT / f"{args.label}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
