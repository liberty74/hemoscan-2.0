"""Build model cards (паспорта моделей) for all 14 registered models.

Everything on a card comes from files already in the repository:
    configs/model_registry.json       identity, checkpoint SHA-256, data, metrics, limitations
    configs/trust_calibration.json    calibration of the Keras classifiers (Trust Layer)
and a short, curated list of open audit findings (docs/hemoscan_2_0/MEGA_AUDIT.md,
docs/ml/validation_plan.md) so a card never shows a metric without its caveat.

Outputs
    configs/model_cards.json                 source of truth
    frontend/src/lib/modelCards.json         byte-identical copy for the public /models page

    python scripts/build_model_cards.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs" / "model_registry.json"
TRUST = ROOT / "configs" / "trust_calibration.json"
OUT = ROOT / "configs" / "model_cards.json"
OUT_FRONTEND = ROOT / "frontend" / "src" / "lib" / "modelCards.json"

ROLES = [
    # key, number pair, label, what the model answers, what it is NOT
    ("detector", (0, 8), "Детектор клеток",
     "Находит на снимке эритроциты, лейкоциты и тромбоциты и рисует рамки.",
     "Не считает клетки клинически: это разметка поля, а не общий анализ крови."),
    ("sickle", (1, 9), "Серповидные эритроциты",
     "Похожа ли форма эритроцита на серповидную.",
     "Не диагноз серповидноклеточной анемии."),
    ("oval", (2, 10), "Овальные эритроциты",
     "Похожа ли форма эритроцита на овальную.",
     "Не диагноз наследственного овалоцитоза."),
    ("anemia", (3, 11), "Анемический паттерн",
     "Похож ли фрагмент мазка на изображения из класса «анемия».",
     "Не измеряет гемоглобин и не ставит диагноз анемии."),
    ("leukemia", (4, 12), "ALL-like сигнал",
     "Похож ли лейкоцит на бласт при остром лимфобластном лейкозе.",
     "Не подтверждает и не исключает лейкоз у пациента."),
    ("wbc_formula", (5, 13), "Лейкоцитарная формула",
     "К какому из пяти типов относится лейкоцит.",
     "Закрытый набор из 5 классов: бласты и атипичные клетки отдельным классом не распознаются."),
    ("platelets", (6, 14), "Тромбоциты: выбросы",
     "Насколько тромбоцит отличается от эталонных примеров.",
     "Не тест на тромбоцитопению, агрегацию или кровотечение."),
]

# Open audit findings, quoted from the project's own audit. Keyed by model number.
AUDIT = {
    0: [("R01", "Независимого теста нет: метрики на валидационной части BCCD (364 снимка). Сборка реестра из исходников сейчас не воспроизводится.")],
    8: [("—", "Экспорт детектора №0 в TensorFlow, а не независимая модель; проверен только smoke-тестом.")],
    2: [("D02", "Нормальные и овальные клетки взяты из разных источников: F1 = 1,0 может отражать источник снимка, а не форму.")],
    10: [("D02", "Нормальные и овальные клетки взяты из разных источников: F1 = 1,0 может отражать источник снимка, а не форму.")],
    3: [("D03", "Оценивается по фрагментам изображения; связи с гемоглобином и ОАК пока нет.")],
    11: [("D03", "Оценивается по фрагментам изображения; связи с гемоглобином и ОАК пока нет.")],
    4: [("D01", "Утечка подтверждена: в C-NMC клетки одних пациентов были и в обучении, и в тесте, а 72 номера пациентов — это 55 человек. Метрики выше завышены; честная оценка — в «Независимой проверке».")],
    12: [("D01", "Утечка подтверждена: в C-NMC клетки одних пациентов были и в обучении, и в тесте, а 72 номера пациентов — это 55 человек. Метрики выше завышены; честная оценка — в «Независимой проверке».")],
    6: [("—", "Порог выброса откалиброван на 38 эталонных кропах; примеров аномальных тромбоцитов в данных нет.")],
    14: [("—", "Порог выброса откалиброван на 38 эталонных кропах; примеров аномальных тромбоцитов в данных нет.")],
}

ARCH = {
    "yolo": "YOLOv8n", "mobilenetv3_small": "MobileNetV3-Small", "mobilenetv3_large": "MobileNetV3-Large",
    "densenet121": "DenseNet-121", "autoencoder": "Автоэнкодер", "yolo_saved_model": "YOLOv8n (экспорт)",
}
TRUST_ROLE = {9: "sickle", 10: "oval", 11: "anemia", 12: "leukemia", 13: "wbc_formula"}

# Independent tests written by scripts/evaluate_leukemia_unseen.py and
# scripts/evaluate_wbc_external.py; a card shows them only if the report exists.
EXTERNAL = {
    4: ROOT / "reports" / "evaluation_unseen" / "registered_4_pytorch.json",
    12: ROOT / "reports" / "evaluation_unseen" / "registered_12_keras.json",
    5: ROOT / "reports" / "evaluation_external" / "registered_5_pytorch.json",
    13: ROOT / "reports" / "evaluation_external" / "registered_13_keras.json",
}


def _ru(v: float, d: int = 3) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def _external(number: int) -> list[str]:
    path = EXTERNAL.get(number)
    if not path or not path.exists():
        return []
    r = json.loads(path.read_text(encoding="utf-8"))
    if "balanced_accuracy" in r:
        ci = r["patient_bootstrap_95ci"]["balanced_accuracy"]
        return [
            f"Незнакомые пациенты (C-NMC, предварительный тест, {r['subjects']} пациентов, {r['cells']} клеток): "
            f"сбалансированная точность {_ru(r['balanced_accuracy'])} (95 % по пациентам {_ru(ci[0], 2)}–{_ru(ci[1], 2)}), "
            f"AUC {_ru(r['auc'])}, чувствительность к ALL {_ru(r['sensitivity_all'])}, специфичность {_ru(r['specificity_hem'])}."
        ]
    ci = r["macro_f1_95ci_cells"]
    return [
        f"Другая лаборатория (PBC, Барселона, {r['cells']} клеток, которых модель не видела): macro-F1 {_ru(r['macro_f1'])} "
        f"({_ru(ci[0], 2)}–{_ru(ci[1], 2)} по клеткам), точность {_ru(r['accuracy'])}."
    ]


def _arch(model_id: str) -> str:
    for key in ("yolo_saved_model", "mobilenetv3_small", "mobilenetv3_large", "densenet121", "autoencoder", "yolo"):
        if key in model_id:
            return ARCH[key]
    return model_id


def _round(v, d=4):
    return None if v is None else round(float(v), d)


def _metrics(m: dict) -> dict:
    x = m.get("metrics") or {}
    split = x.get("evaluation_split")
    if "map50" in x:
        return {"kind": "detector", "split": split, "precision": _round(x["precision"]), "recall": _round(x["recall"]),
                "map50": _round(x["map50"]), "map50_95": _round(x["map50_95"])}
    if "confusion_matrix" in x:
        cm = x["confusion_matrix"]
        return {"kind": "classifier", "split": split, "accuracy": _round(x.get("accuracy")),
                "balanced_accuracy": _round(x.get("balanced_accuracy")), "macro_f1": _round(x.get("macro_f1")),
                "confusion_matrix": cm, "n_test": int(sum(sum(r) for r in cm))}
    if "anomaly_threshold" in x or "threshold" in x:
        thr = x.get("anomaly_threshold")
        if thr is None and isinstance(x.get("threshold"), dict):
            thr = x["threshold"].get("value")
        return {"kind": "outlier", "split": split, "threshold": _round(thr, 6),
                "calibration_count": 38}
    return {"kind": "smoke", "split": split}


def build() -> dict:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    trust = json.loads(TRUST.read_text(encoding="utf-8"))
    by_number = {m["model_number"]: m for m in registry["models"]}
    roles = []
    for key, pair, label, question, not_this in ROLES:
        members = []
        for number in pair:
            m = by_number[number]
            card = {
                "number": number,
                "model_id": m["model_id"],
                "stack": "PyTorch" if m["stack"] == "pytorch" else "Keras",
                "architecture": _arch(m["model_id"]),
                "framework": m["framework"],
                "version": m["version"],
                "classes": m.get("classes", []),
                "dataset": m.get("training_dataset"),
                "checkpoint_sha256": m["checkpoint_sha256"],
                "checkpoint_mb": round(m.get("checkpoint_size_bytes", 0) / 1e6, 1) if m.get("checkpoint_size_bytes") else None,
                "metrics": _metrics(m),
                "limitations": m.get("limitations", []),
                "audit": [{"id": i, "text": t} for i, t in AUDIT.get(number, [])],
                "external": _external(number),
                "clinical_validation": "не установлена",
            }
            role = TRUST_ROLE.get(number)
            if role:
                c = trust["models"][role]
                lvl = c["conformal"][trust["default_alpha"]]
                card["calibration"] = {
                    "ece": c["reliability"]["ece"],
                    "coverage": lvl["repeated_split_coverage_mean"],
                    "singleton_rate": lvl["singleton_rate"],
                    "n": c["n_total"],
                }
            members.append(card)
        roles.append({"key": key, "label": label, "question": question, "not_this": not_this, "members": members})
    return {
        "schema": "hemoscan.model_cards.v1",
        "registry_version": registry.get("registry_version"),
        "registry_sha256": registry.get("registry_sha256"),
        "models_total": len(registry["models"]),
        "roles": roles,
        "note": "Метрики — внутренние тесты на публичных наборах данных. Клиническая валидация ни для одной модели не установлена.",
    }


def main() -> None:
    cards = build()
    text = json.dumps(cards, ensure_ascii=False, indent=1) + "\n"
    OUT.write_text(text, encoding="utf-8")
    OUT_FRONTEND.write_text(text, encoding="utf-8")
    print(f"{cards['models_total']} models, {len(cards['roles'])} roles -> {OUT.name}")


if __name__ == "__main__":
    main()
