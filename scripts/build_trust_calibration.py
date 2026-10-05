"""Build the Trust Layer calibration from held-out Keras predictions.

Inputs are the per-image test predictions each Keras classifier wrote at
evaluation time (``reports/evaluation_keras/<run>/test_predictions.csv``). The
checkpoint that produced them is checked against ``configs/model_registry.json``
by SHA-256, so the calibration is tied to the exact model in production.

Each test set is split in half with a fixed seed: one half fits the conformal
threshold and the temperature, the other half measures them. Nothing is fitted
and scored on the same predictions.

Outputs
    configs/trust_calibration.json          — thresholds + statistics (source of truth)
    frontend/src/lib/trustCalibration.json  — byte-identical copy for the browser
    configs/trust_vectors.json              — Python ↔ TypeScript cross-check vectors
    reports/trust/trust_report.md           — human-readable summary

    python scripts/build_trust_calibration.py
    python scripts/build_trust_calibration.py --stack pytorch

``--stack pytorch`` calibrates the PyTorch brain from the predictions written
by ``scripts/export_pytorch_test_predictions.py`` into
``reports/evaluation_pytorch`` and writes ``configs/trust_calibration_pytorch.json``
and ``reports/trust/trust_report_pytorch.md``. The browser copy and the
cross-check vectors stay Keras-only until the product shows both brains.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hemoscan.trust import (  # noqa: E402
    apply_temperature,
    calibrate,
    fit_temperature,
    prediction_set,
    reliability,
    split_indices,
)

EVAL_ROOT = PROJECT_ROOT / "reports" / "evaluation_keras"
REGISTRY = PROJECT_ROOT / "configs" / "model_registry.json"
OUT_CONFIG = PROJECT_ROOT / "configs" / "trust_calibration.json"
OUT_FRONTEND = PROJECT_ROOT / "frontend" / "src" / "lib" / "trustCalibration.json"
OUT_VECTORS = PROJECT_ROOT / "configs" / "trust_vectors.json"
OUT_REPORT = PROJECT_ROOT / "reports" / "trust" / "trust_report.md"

SEED = 20260928
CAL_FRACTION = 0.5
ALPHAS = (0.05, 0.10)
DEFAULT_ALPHA = 0.05
N_BINS = 10

# expert_role in the Case Bundle -> evaluation run of the Keras brain.
MODELS = [
    ("wbc_formula", "13_wbc_formula_mobilenetv3_large", "Лейкоцитарная формула", "клетка WBC"),
    ("leukemia", "12_leukemia_densenet121", "ALL-like сигнал", "клетка WBC"),
    ("anemia", "11_anemia_keras", "Анемический паттерн", "патч мазка"),
    ("sickle", "9_sickle_mobilenetv3_large", "Серповидные эритроциты", "клетка RBC"),
    ("oval", "10_oval_mobilenetv3_large", "Овальные эритроциты", "клетка RBC"),
]

# Same roles for the PyTorch brain; runs written by export_pytorch_test_predictions.py.
MODELS_PT = [
    ("wbc_formula", "5_wbc_formula_mobilenetv3_small", "Лейкоцитарная формула", "клетка WBC"),
    ("leukemia", "4_leukemia_mobilenetv3_small", "ALL-like сигнал", "клетка WBC"),
    ("anemia", "3_anemia_mobilenetv3_small", "Анемический паттерн", "патч мазка"),
    ("sickle", "1_sickle_mobilenetv3_small", "Серповидные эритроциты", "клетка RBC"),
    ("oval", "2_oval_mobilenetv3_small", "Овальные эритроциты", "клетка RBC"),
]

LIMITATIONS = [
    "Гарантия покрытия действует для каждого истинного класса в среднем по клеткам этого класса, а не для отдельной клетки.",
    "Если калибровочных клеток класса меньше, чем нужно для уровня (19 для 95 %), класс получает общий порог, и гарантия по этому классу не заявляется — такие классы перечислены явно.",
    "Гарантия действует только для клеток, взаимозаменяемых с калибровочными — публичный тестовый набор каждой модели. Новый микроскоп, окраска или популяция требуют своей калибровочной выборки.",
    "Калибровка построена только для Keras-стека: для PyTorch-стека в репозитории нет сохранённых вероятностей по тестовым изображениям.",
    "Слой только информирует: выходы моделей, пороги и статус Consensus Engine не меняются.",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registry_ids() -> dict[int, str]:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    models = registry.get("models", registry) if isinstance(registry, dict) else registry
    return {m["model_number"]: m["model_id"] for m in models if "model_number" in m}


def _registry_sha_ok(model_number: int, checkpoint_sha: str) -> bool:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    models = registry.get("models", registry) if isinstance(registry, dict) else registry
    entry = next((m for m in models if m.get("model_number") == model_number), None)
    return entry is not None and checkpoint_sha in json.dumps(entry)


STACKS = {
    "keras": {
        "eval_root": EVAL_ROOT, "models": MODELS, "brain": "keras_brain", "label": "Keras",
        "out_config": OUT_CONFIG, "out_report": OUT_REPORT, "browser_copy": True,
    },
    "pytorch": {
        "eval_root": PROJECT_ROOT / "reports" / "evaluation_pytorch", "models": MODELS_PT,
        "brain": "pytorch_brain", "label": "PyTorch",
        "out_config": PROJECT_ROOT / "configs" / "trust_calibration_pytorch.json",
        "out_report": PROJECT_ROOT / "reports" / "trust" / "trust_report_pytorch.md", "browser_copy": False,
    },
}


def _limitations(stack: str) -> list[str]:
    if stack == "keras":
        return LIMITATIONS
    return [x for x in LIMITATIONS if "только для Keras" not in x] + [
        "PyTorch-стек калибруется отдельно от Keras на своих сохранённых тестовых вероятностях; "
        "согласие двух откалиброванных стеков не делает их независимыми доказательствами.",
    ]


def load_predictions(run: str, eval_root: Path = EVAL_ROOT) -> tuple[np.ndarray, np.ndarray, list[str], dict, Path]:
    run_dir = eval_root / run
    evaluation = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    csv_path = run_dir / "test_predictions.csv"
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    classes = list(evaluation["class_names"])
    columns = [f"p_{c}" for c in classes]
    missing = [c for c in columns if c not in rows[0]]
    if missing:
        raise SystemExit(f"{run}: probability columns {missing} missing")
    probs = np.array([[float(r[c]) for c in columns] for r in rows], dtype=np.float64)
    labels = np.array([int(r["true_index"]) for r in rows], dtype=np.int64)
    for r, y in zip(rows, labels):
        if r["true_class"] != classes[y]:
            raise SystemExit(f"{run}: true_class/true_index mismatch")
    return probs, labels, classes, evaluation, csv_path


def build(stack: str = "keras") -> tuple[dict, dict]:
    spec = STACKS[stack]
    ids = _registry_ids()
    models: dict[str, dict] = {}
    vectors: dict[str, list] = {}
    for role, run, label, unit in spec["models"]:
        probs, labels, classes, evaluation, csv_path = load_predictions(run, spec["eval_root"])
        number = int(evaluation["model_number"])
        checkpoint = evaluation["checkpoint"]["sha256"]
        if not _registry_sha_ok(number, checkpoint):
            raise SystemExit(f"{run}: checkpoint {checkpoint[:12]} is not the registered model")

        cal, ev = split_indices(labels.size, CAL_FRACTION, SEED)
        raw = reliability(probs[ev], labels[ev], N_BINS)
        temperature = fit_temperature(probs[cal], labels[cal])
        scaled = reliability(apply_temperature(probs[ev], temperature), labels[ev], N_BINS)
        # A model with no calibration errors drives T to the search bound: there
        # is nothing to estimate, and a number there would only mislead.
        at_bound = temperature < 0.06 or temperature > 19.0

        conformal = {
            f"{alpha:.2f}": calibrate(probs, labels, classes, alpha, SEED, CAL_FRACTION).to_dict()
            for alpha in ALPHAS
        }
        models[role] = {
            "label": label,
            "unit": unit,
            "model_number": number,
            "model_id": ids.get(number),
            "checkpoint_sha256": checkpoint,
            "predictions_sha256": _sha256(csv_path),
            "classes": classes,
            "n_total": int(labels.size),
            "accuracy": round(float((probs.argmax(1) == labels).mean()), 4),
            "reliability": raw.to_dict(),
            "temperature": {
                "value": None if at_bound else round(temperature, 4),
                "ece_after": None if at_bound else round(scaled.ece, 4),
                "nll_after": None if at_bound else round(scaled.nll, 4),
                "note": (
                    "Не оценивается: на калибровочной половине нет ни одной ошибки."
                    if at_bound
                    else "Измерено, но не применяется к выходам в продукте."
                ),
            },
            "conformal": conformal,
        }

        # Cross-check vectors: evaluation rows nearest each threshold, where a
        # rounding slip between implementations would change the set.
        picks: set[int] = set()
        for alpha in ALPHAS:
            q = np.array([conformal[f"{alpha:.2f}"]["qhat"][c] for c in classes])
            gap = np.abs(probs[ev] - (1.0 - q)[None, :]).min(axis=1)
            picks.update(int(ev[i]) for i in np.argsort(gap)[:6])
        picks.update(int(i) for i in ev[:4])
        vectors[role] = [
            {
                "scores": {c: float(probs[i, j]) for j, c in enumerate(classes)},
                "expected": {
                    f"{alpha:.2f}": [
                        classes[j]
                        for j in prediction_set(
                            probs[i], np.array([conformal[f"{alpha:.2f}"]["qhat"][c] for c in classes])
                        )
                    ]
                    for alpha in ALPHAS
                },
            }
            for i in sorted(picks)
        ]

    config = {
        "schema": "hemoscan.trust_calibration.v1",
        "brain": spec["brain"],
        "method": "class-conditional split conformal, score 1 - p(class), top label always kept; reliability with equal-width bins",
        "seed": SEED,
        "calibration_fraction": CAL_FRACTION,
        "alphas": [f"{a:.2f}" for a in ALPHAS],
        "default_alpha": f"{DEFAULT_ALPHA:.2f}",
        "bins": N_BINS,
        "limitations": _limitations(stack),
        "models": models,
    }
    return config, {"schema": "hemoscan.trust_vectors.v1", "models": vectors}


def _report(config: dict) -> str:
    lines = [
        "# HemoScan 2.0 · Trust Layer — калибровка и конформные множества",
        "",
        f"Сгенерировано `scripts/build_trust_calibration.py` из сохранённых тестовых предсказаний "
        f"{'PyTorch' if config.get('brain') == 'pytorch_brain' else 'Keras'}-стека.",
        f"Разбиение: {int(CAL_FRACTION * 100)} % калибровка / {100 - int(CAL_FRACTION * 100)} % оценка, seed {config['seed']}.",
        "",
        "| Модуль | n | Точность | ECE | ECE после T | Покрытие 95 % | Однозначных | Худший класс | Общий порог |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for role, m in config["models"].items():
        c = m["conformal"]["0.05"]
        worst = min(c["class_coverage"].items(), key=lambda kv: kv[1])
        pooled = ", ".join(c["pooled_classes"]) or "—"
        t = m["temperature"]
        after = f"{t['ece_after']:.3f} (T={t['value']})" if t["value"] is not None else "—"
        lines.append(
            f"| {m['label']} (#{m['model_number']}) | {m['n_total']} | {m['accuracy']:.1%} | "
            f"{m['reliability']['ece']:.3f} | {after} | "
            f"{c['coverage']:.1%} (среднее по {c['repeated_splits']} разбиениям {c['repeated_split_coverage_mean']:.1%}) | "
            f"{c['singleton_rate']:.0%} | {worst[0]} {worst[1]:.1%} | {pooled} |"
        )
    lines += ["", "## Ограничения", ""] + [f"- {x}" for x in config["limitations"]] + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the Trust Layer calibration.")
    ap.add_argument("--stack", choices=sorted(STACKS), default="keras")
    stack = ap.parse_args(argv).stack
    spec = STACKS[stack]
    config, vectors = build(stack)
    text = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    spec["out_config"].write_text(text, encoding="utf-8")
    if spec["browser_copy"]:
        OUT_FRONTEND.write_text(text, encoding="utf-8")
        OUT_VECTORS.write_text(json.dumps(vectors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    spec["out_report"].parent.mkdir(parents=True, exist_ok=True)
    spec["out_report"].write_text(_report(config), encoding="utf-8")
    print(_report(config))


if __name__ == "__main__":
    main()
