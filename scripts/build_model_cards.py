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
    ("leukemia", (4, 12), "Бласт-подобная клетка (ALL-like сигнал)",
     "Похожа ли клетка на бласт — незрелую клетку, которой в крови в норме нет (лимфобласт или миелобласт).",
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
    0: [("D09", "Исправлено в версии 2.0.0: версия 1.0.0 (только BCCD) теряла половину клеток на кадрах другого увеличения "
                "(mAP50 0,54 на Zenodo); детектор дообучен на BCCD и Zenodo с разбросом масштаба 0,1–1,9×."),
        ("D11", "Версия 2.1.0 выпущена решением владельца продукта 10 октября 2026: дообучена на рамках серповидных клеток "
                "из Уганды и находит их почти вдвое чаще (цифры ниже), но порог 60 % не прошла. Большинство серповидных "
                "клеток детектор всё ещё пропускает, и до классификатора они не доходят. Версии 1.0.0 и 2.0.0 — в models/retired.")],
    8: [("D09", "Экспорт №0 версии 2.1.0 в TensorFlow; на обоих отложенных тестах даёт тот же mAP50, что и PyTorch-исходник. "
                "Согласие №0 и №8 — один и тот же детектор дважды, а не независимое подтверждение."),
        ("D11", "Выпущен вместе с №0 версии 2.1.0 решением владельца продукта; ограничение по серповидным клеткам то же.")],
    1: [("D10", "Исправлено в версии 2.0.0: версия 1.0.0 училась на нормальных клетках BCCD и серповидных из другого набора "
                "(метрики отражали источник снимка). Новая обучена на снимках из Уганды, где норма и серповидные из одних "
                "лабораторий, на вырезках как в продукте; прошла все пункты порога. Версия 1.0.0 — в models/retired."),
        ("D12", "Выпущена в паре с №9 решением владельца продукта: Keras-двойник нашёл 71,9 % серповидных при правиле 80 %. "
                "С моделями 2.0.0 порог жёлтого флага для серповидных — 1 % эритроцитов (у других форм — 5 %).")],
    9: [("D10", "Исправлено в версии 2.0.0: версия 1.0.0 училась на нормальных клетках BCCD и серповидных из другого набора. "
                "Новая обучена на снимках из Уганды на вырезках как в продукте, веса классов смягчены (корень). Выходы "
                "переставлены в порядок normal, sickle без изменения вероятностей. Версия 1.0.0 — в models/retired."),
        ("D12", "Выпущена решением владельца продукта ниже правила: нашла 71,9 % серповидных при пороге 80 % (вторая попытка "
                "на тех же тестовых снимках, оценка оптимистична). В паре с №1 — 87,7 %, ложных флагов 0,1 %.")],
    2: [("D02", "Исправлено в версии 2.0.0: модель обучена на мазках Elsafty, где норма и овальные клетки из одних и тех же "
                "мазков, и проверена на мазках, которых не было в обучении. Версия 1.0.0 (F1 = 1,0 по источнику снимка) "
                "лежит в models/retired.")],
    10: [("D02", "Исправлено в версии 2.0.0: модель обучена на мазках Elsafty, где норма и овальные клетки из одних и тех же "
                 "мазков, и проверена на мазках, которых не было в обучении. Версия 1.0.0 находила 6 % овалоцитов и лежит в "
                 "models/retired.")],
    3: [("D03", "Частично закрыто в версии 2.0.0: модель обучена на квадратах кадра, как их режет продукт, с делением по людям, и проверена против гемоглобина из анализа крови. Связь слабая (см. ниже); сам гемоглобин отделяет метки AneRBC лишь с AUC 0,61. Модель распознаёт «анемический вид» мазка, а не измеряет гемоглобин.")],
    11: [("D03", "Частично закрыто в версии 2.0.0: модель обучена на квадратах кадра, как их режет продукт, с делением по людям, и проверена против гемоглобина из анализа крови. Связь слабая (см. ниже); сам гемоглобин отделяет метки AneRBC лишь с AUC 0,61. Модель распознаёт «анемический вид» мазка, а не измеряет гемоглобин.")],
    4: [("D05", "Исправлено в версии 2.0.0: версия 1.0.0 (C-NMC) давала ALL-подобный сигнал на 58–85 % здоровых клеток "
                "другой лаборатории, и здоровый мазок почти всегда получал Red. Новая обучена на вырезках как в продукте: "
                "бласты против всех остальных лейкоцитов. Версия 1.0.0 лежит в models/retired.")],
    12: [("D05", "Исправлено в версии 2.0.0: версия 1.0.0 давала ALL-подобный сигнал на 59–82 % здоровых клеток другой "
                 "лаборатории. Версия 1.0.0 лежит в models/retired."),
         ("D07", "Выпущена решением владельца продукта: эта модель нашла 84,9 % бластов при пороге 85 % (не хватило одной "
                 "клетки из 86). В паре с №4 бластов найдено 87,2 %.")],
    5: [("D06", "Исправлено в версии 2.0.0: версия 1.0.0 училась на целых снимках клетки, а продукт подаёт вырезку детектора; "
                "на таких вырезках она не узнавала лимфоциты другой лаборатории (0 %). Новая обучена на вырезках как в продукте.")],
    13: [("D06", "Исправлено в версии 2.0.0: версия 1.0.0 училась на целых снимках клетки, а продукт подаёт вырезку детектора; "
                 "на таких вырезках она не узнавала лимфоциты другой лаборатории (0 %). Новая обучена на вырезках как в продукте.")],
    6: [("—", "Порог выброса откалиброван на 38 эталонных кропах BCCD; примеров аномальных тромбоцитов в данных нет."),
        ("D08", "На здоровых тромбоцитах другой лаборатории (PBC) модель называет выбросом все клетки: ошибка реконструкции в 3–4 раза выше порога. Две попытки переобучения на тромбоцитах двух лабораторий (BCCD, Zenodo), вторая — с искажениями масштаба и цвета, снизили ложные тревоги на третьей лаборатории лишь до 83–99 % (порог — 10 %), и модель не заменена. Порог нужно калибровать на снимках своей камеры; до этого сигнал о выбросе тромбоцитов на чужих снимках не информативен.")],
    14: [("—", "Порог выброса откалиброван на 38 эталонных кропах BCCD; примеров аномальных тромбоцитов в данных нет."),
         ("D08", "На здоровых тромбоцитах другой лаборатории (PBC) модель называет выбросом все клетки: ошибка реконструкции в 3–4 раза выше порога. Две попытки переобучения на тромбоцитах двух лабораторий (BCCD, Zenodo), вторая — с искажениями масштаба и цвета, снизили ложные тревоги на третьей лаборатории лишь до 83–99 % (порог — 10 %), и модель не заменена. Порог нужно калибровать на снимках своей камеры; до этого сигнал о выбросе тромбоцитов на чужих снимках не информативен.")],
}

# The same, for a slot whose registered version replaced the one the AUDIT text describes.
AUDIT_BY_VERSION = {
    (6, "2.0.0"): [("D08", "Исправлено в версии 2.0.0 (третья попытка, порог записан до обучения): версия 1.0.0 знала только "
                           "38 тромбоцитов BCCD и называла выбросом почти любой тромбоцит другой лаборатории (97–100 %). Новая "
                           "обучена на нормальных тромбоцитах трёх лабораторий (BCCD, Zenodo, PBC) и на четвёртой, которой не "
                           "видела (Raabin), выбросов не нашла (0 из 31). Гигантские тромбоциты почти не отмечает (13 %) — это не "
                           "детектор макротромбоцитов. Версия 1.0.0 лежит в models/retired.")],
    (14, "2.0.0"): [("D08", "Исправлено в версии 2.0.0 вместе с №6: эталон — нормальные тромбоциты трёх лабораторий; на "
                            "четвёртой (Raabin) 0 выбросов из 31, на обломках эритроцитов 89,9 %. Гигантские тромбоциты "
                            "отмечает редко (16 %). Версия 1.0.0 лежит в models/retired.")],
}

ARCH = {
    "yolo": "YOLOv8n", "mobilenetv3_small": "MobileNetV3-Small", "mobilenetv3_large": "MobileNetV3-Large",
    "densenet121": "DenseNet-121", "autoencoder": "Автоэнкодер", "yolo_saved_model": "YOLOv8n (экспорт)",
}
TRUST_ROLE = {9: "sickle", 10: "oval", 11: "anemia", 12: "leukemia", 13: "wbc_formula"}

# Independent tests: every card shows a sentence only if its report exists.
REPORTS = ROOT / "reports"
EXTERNAL: dict[int, Path] = {}      # C-NMC unseen-patient tests described v1.0.0 of #4/#12 (now retired)


def _ru(v: float, d: int = 3) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _pct(v: float) -> str:
    return f"{100 * v:.1f}".replace(".", ",") + " %"


def _external(number: int, version: str = "") -> list[str]:
    out: list[str] = []
    path = EXTERNAL.get(number)
    if path and path.exists():
        r = json.loads(path.read_text(encoding="utf-8"))
        ci = r["patient_bootstrap_95ci"]["balanced_accuracy"]
        out.append(
            f"Незнакомые пациенты (C-NMC, предварительный тест, {r['subjects']} пациентов, {r['cells']} клеток): "
            f"сбалансированная точность {_ru(r['balanced_accuracy'])} (95 % по пациентам {_ru(ci[0], 2)}–{_ru(ci[1], 2)}), "
            f"AUC {_ru(r['auc'])}, чувствительность к ALL {_ru(r['sensitivity_all'])}, специфичность {_ru(r['specificity_hem'])}.")
    if number in (4, 12) and (r := _load(REPORTS / "evaluation_crops" / "blast_pair_v2.json")):
        me = r["results"]["pytorch" if number == 4 else "keras"]
        pair = r["results"]["either"]
        out.append(f"Вырезки как в продукте. Бласты новых пациентов KU-Optofil найдены в {_pct(me['ku_test']['Blast']['flagged'])} "
                   f"(n = {me['ku_test']['Blast']['n']}); здоровый мазок PBC — {_ru(me['healthy_smear_100_wbc_pbc'], 2)} ложных клеток "
                   f"на 100; третья лаборатория (Zenodo) — {_pct(me['zenodo_all_white_cells']['flagged'])} лейкоцитов отмечено.")
        out.append(f"Пара №4 + №12, как в продукте (Red, если отметил любой стек): бласты {_pct(pair['ku_test']['Blast']['flagged'])}, "
                   f"здоровый мазок PBC {_ru(pair['healthy_smear_100_wbc_pbc'], 2)} ложных на 100, мазок с пропорциями KU "
                   f"{_ru(pair['smear_100_wbc_ku_proportions'], 1)} на 100, Zenodo {_pct(pair['zenodo_all_white_cells']['flagged'])}.")
    if number in (5, 13):
        label, key = ("formula_pt_candidate", "кандидат 5_formula_crops") if number == 5 else ("formula_keras_candidate", "кандидат 13_formula_crops")
        if (r := _load(REPORTS / "evaluation_crops" / f"{label}.json")):
            k, p = r["results"][key]["ku_test"], r["results"][key]["pbc"]
            out.append(f"Вырезки как в продукте. Пациенты KU-Optofil, которых не было в обучении ({k['n']} клеток): macro-F1 "
                       f"{_ru(k['macro_f1'])} ({_ru(k['macro_f1_ci95'][0], 2)}–{_ru(k['macro_f1_ci95'][1], 2)}). Другая лаборатория "
                       f"(PBC, {p['n']} клеток): macro-F1 {_ru(p['macro_f1'])} ({_ru(p['macro_f1_ci95'][0], 2)}–{_ru(p['macro_f1_ci95'][1], 2)}), "
                       f"лимфоциты найдены в {_pct(p['recall']['Lymphocyte'])}.")
    if number in (2, 10):
        label, key = ("oval_pt_candidate", "кандидат 2_oval_elsafty") if number == 2 else ("oval_keras_candidate", "кандидат 10_oval_elsafty")
        if (r := _load(REPORTS / "evaluation_rbc" / f"{label}.json")):
            o = r["results"]["oval"][key]
            ci = o["balanced_accuracy_ci95"]
            out.append(f"Мазки Elsafty, которых не было в обучении ({', '.join(r['test_slides'])}): круглые против овалоцитов — "
                       f"сбалансированная точность {_ru(o['balanced_accuracy'])} ({_ru(ci[0], 2)}–{_ru(ci[1], 2)}); овалоцитов найдено "
                       f"{_pct(o['sensitivity_oval'])}; овальными названы каплевидные {_pct(o['called_oval']['teardrop'])}, "
                       f"пограничные овалоциты {_pct(o['called_oval']['borderline_ovalocyte'])}.")
    if number in (3, 11):
        label, key = ("anemia_pt_candidate", "кандидат 3_anemia_tiles") if number == 3 else ("anemia_keras_candidate", "кандидат 11_anemia_tiles")
        if (r := _load(REPORTS / "evaluation_anemia" / f"{label}.json")):
            m = r["results"][key]
            out.append(f"Люди AneRBC-I, которых не было в обучении ({m['people']}): AUC по людям {_ru(m['person_auc'])} "
                       f"({_ru(m['person_auc_ci95'][0], 2)}–{_ru(m['person_auc_ci95'][1], 2)}), сбалансированная точность по квадратам "
                       f"{_ru(m['tile_balanced_accuracy'])}; связь с гемоглобином (Спирмен) {_ru(m['spearman_with_hgb'], 2)} "
                       f"({_ru(m['spearman_ci95'][0], 2)}…{_ru(m['spearman_ci95'][1], 2)}).")
    if number in (1, 9):
        label, key = (("sickle_candidates_v1", "кандидат 1_sickle_uganda") if number == 1
                      else ("sickle_keras_candidate_v2", "кандидат 9_sickle_uganda_v2"))
        if (r := _load(REPORTS / "evaluation_rbc" / f"{label}.json")):
            u = r["results"][key]
            counts = r["uganda_manifest_counts"]
            pictures = counts["pictures/test/positive"] + counts["pictures/test/negative"]
            shapes = u["elsafty"]["per_shape"]
            out.append(f"Снимки из Уганды, которых не было в обучении (Kaggle, Tushabe и соавт., ODbL; {pictures} снимков): "
                       f"серповидных клеток, найденных детектором, распознано {_pct(u['sickle']['rate'])} (n = {u['sickle']['n']}); "
                       f"ложных флагов на эритроцитах снимков без серповидных {_pct(u['negative']['rate'])} "
                       f"(n = {u['negative']['n']}). Мазки Elsafty другой лаборатории (серповидных нет): ложных флагов "
                       f"{_pct(u['elsafty']['rate'])}, из них каплевидные {_pct(shapes['teardrop'])}, фрагменты "
                       f"{_pct(shapes['fragmented'])}.")
        if (r := _load(REPORTS / "evaluation_rbc" / "sickle_end_to_end.json")):
            new = next(v for k, v in r["results"].items() if k.startswith("новое"))
            old = next(v for k, v in r["results"].items() if k.startswith("сейчас"))
            out.append(f"Путь продукта целиком (детектор 2.1.0 → вырезка → пара №1 + №9, клетка отмечена, если её отметила "
                       f"любая модель): серповидных клеток авторов отмечено {_pct(new['sickle_found_end_to_end']['rate'])} "
                       f"(до выпуска — {_pct(old['sickle_found_end_to_end']['rate'])}); снимки без серповидных с жёлтым флагом "
                       f"{_pct(new['negative_pictures_yellow']['rate'])} (было {_pct(old['negative_pictures_yellow']['rate'])}).")
    if number in (0, 8) and (r := _load(REPORTS / "evaluation_detector" / "detector_d11_candidate.json")):
        c = r["results"]["кандидат D11"]
        prev = r["results"]["#0 2.0.0"]
        out.append(f"Отложенные кадры (квадратный letterbox 640): официальный тест BCCD — mAP50 {_ru(c['bccd_test']['map50'])} "
                   f"(версия 2.0.0 — {_ru(prev['bccd_test']['map50'])}); кадры Zenodo 15676241 другой лаборатории — "
                   f"{_ru(c['zenodo_test']['map50'])} (версия 1.0.0 — 0,539); тромбоциты на Zenodo — "
                   f"{_ru(c['zenodo_test']['per_class_map50']['Platelets'])}. Кадры Zenodo поделены по полям без номеров "
                   "мазков, оценка может быть оптимистичной.")
    if number == 8 and (r := _load(REPORTS / "evaluation_detector" / "detector_d11_candidate_export.json")):
        pt, tf = r["results"]["кандидат D11 PyTorch"], r["results"]["кандидат D11 TensorFlow"]
        diff = max(abs(pt[t]["map50"] - tf[t]["map50"]) for t in pt)
        out.append(f"Экспорт сверён с PyTorch-исходником на тех же кадрах: наибольшая разница mAP50 {_ru(diff)}.")
    if number in (0, 8) and (r := _load(REPORTS / "evaluation_detector" / "detector_sickle_test_candidate.json")):
        new, prev = r["results"]["кандидат D11"], r["results"]["#0 (реестр)"]
        out.append(f"Серповидные клетки на тестовых снимках из Уганды ({new['boxed_sickle_cells']} рамок авторов): детектор "
                   f"находит {_pct(new['found_rate'])} (версия 2.0.0 — {_pct(prev['found_rate'])}, версия 1.0.0 на всех "
                   "снимках — 24,0 %). Остальные до классификатора серповидных не доходят (D11).")
    if number in (6, 14) and version == "2.0.0" and (r := _load(REPORTS / "evaluation_platelets" / "platelets_candidates_v3.json")):
        c = r["results"][f"кандидат {'6_platelets_v3' if number == 6 else '14_platelets_v3'}"]
        out.append(f"Нормальные тромбоциты лаборатории, которой не было в обучении (Raabin-WBC, n = {c['raabin_unseen']['n']}): "
                   f"выбросом названо {_pct(c['raabin_unseen']['outlier_rate'])}; отложенные тромбоциты лабораторий обучения — "
                   f"BCCD {_pct(c['bccd_test']['outlier_rate'])}, Zenodo {_pct(c['zenodo_test']['outlier_rate'])}, "
                   f"PBC {_pct(c['pbc_test']['outlier_rate'])} (версия 1.0.0: 1,5 %, 97–100 %, 100 %).")
        out.append(f"Не нормальный тромбоцит: обломки эритроцитов (шизоциты, n = {c['schistocytes']['n']}) — "
                   f"{_pct(c['schistocytes']['outlier_rate'])}; скопления тромбоцитов KU-Optofil — "
                   f"{_pct(c['ku_cluster']['outlier_rate'])}; гигантские тромбоциты KU-Optofil — "
                   f"{_pct(c['ku_giant']['outlier_rate'])}. KU — пятая лаборатория без нормальных тромбоцитов в разметке, "
                   "поэтому «аномалию» здесь нельзя отделить от «чужой лаборатории».")
    elif number in (6, 14) and (r := _load(REPORTS / "evaluation_external" / "platelets_pbc.json")):
        m = r["pytorch_6" if number == 6 else "keras_14"]
        out.append(f"Здоровые доноры другой лаборатории (PBC): выбросом названо {_pct(m['outlier_rate'])} из "
                   f"{r['platelet_found']} тромбоцитов (детектор нашёл тромбоцит на {r['platelet_found']} из {r['pictures']} снимков).")
    # detector_zenodo.json described version 1.0.0 of #0, now retired
    if False and number == 0 and (r := _load(REPORTS / "evaluation_external" / "detector_zenodo.json")):
        o = r["overall"]
        text = (f"Другая лаборатория (Zenodo 15676241, {r['fields']} полей): mAP50 {_ru(o['map50'])}, recall {_ru(o['recall'])}.")
        if "scale_x2" in r:
            text += (f" Если увеличить кадр в 2 раза: mAP50 {_ru(r['scale_x2']['overall']['map50'])}, recall "
                     f"{_ru(r['scale_x2']['overall']['recall'])} — детектору нужен масштаб кадра из калибровки камеры.")
        out.append(text)
    return out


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
        count = (x.get("validation_reference_errors") or {}).get("count")
        if count is None and isinstance(x.get("threshold"), dict):
            count = x["threshold"].get("calibration_count")
        return {"kind": "outlier", "split": split, "threshold": _round(thr, 6), "calibration_count": count}
    return {"kind": "smoke", "split": split}


ATLAS_CONFIG = ROOT / "configs" / "hemoatlas.json"
PART_RU = {
    "unknown_object_flag": "пометка «не похожа на известные клетки»",
    "case_rule": "жёлтый статус кейса, если непохожих лейкоцитов много",
    "second_opinion": "второе мнение о типе лейкоцита",
    "similar_cells": "пять похожих эталонных клеток в карточке клетки",
}


def _auxiliary() -> list[dict]:
    """HemoAtlas: not one of the 14 voting models, a reference comparison next to them (plan 15.1)."""
    if not ATLAS_CONFIG.is_file():
        return []
    cfg = json.loads(ATLAS_CONFIG.read_text(encoding="utf-8"))
    gate_path = ROOT / cfg["gate"]["report"]
    gate = json.loads(gate_path.read_text(encoding="utf-8")) if gate_path.is_file() else {}
    flagged, so, sim = gate.get("flagged", {}), gate.get("second_opinion", {}), gate.get("similar_cells", {})

    def pct(row: dict | None) -> str:
        return "—" if not row or row.get("rate") is None else f"{100 * row['rate']:.1f} %".replace(".", ",")

    rows = []
    if flagged:
        rows += [
            {"item": "A1", "what": "Нормальные лейкоциты KU-Optofil test, помечено", "rule": "≤ 10 %", "result": pct(flagged.get("ku_test"))},
            {"item": "A2", "what": "Эритроциты, помечено", "rule": "≥ 80 %", "result": pct(flagged.get("probe_rbc"))},
            {"item": "A2", "what": "Тромбоциты, помечено", "rule": "≥ 80 %", "result": pct(flagged.get("probe_platelet"))},
            {"item": "A2", "what": "Пустой фон, помечено", "rule": "≥ 80 %", "result": pct(flagged.get("probe_background"))},
            {"item": "A2", "what": "Гигантские тромбоциты и скопления, помечено", "rule": "≥ 80 %", "result": pct(flagged.get("probe_ku_platelet"))},
            {"item": "B1", "what": "Нормальные лейкоциты PBC, помечено", "rule": "≤ 5 %", "result": pct(flagged.get("pbc_external"))},
            {"item": "B1", "what": "Нормальные лейкоциты Zenodo, помечено", "rule": "≤ 5 %", "result": pct(flagged.get("zenodo_external"))},
        ]
    if so:
        rows += [
            {"item": "C1", "what": "PBC: атлас не согласен с ошибками пары №5 + №13", "rule": "≥ 50 %",
             "result": pct(so["pbc_external"]["atlas_disagrees_on_pair_errors"])},
            {"item": "C1", "what": "PBC: атлас не согласен с верными ответами пары", "rule": "≤ 10 %",
             "result": pct(so["pbc_external"]["atlas_disagrees_on_pair_right"])},
            {"item": "C2", "what": "KU test: атлас не согласен с верными ответами пары", "rule": "≤ 5 %",
             "result": pct(so["ku_test"]["atlas_disagrees_on_pair_right"])},
        ]
    if sim:
        rows += [
            {"item": "D", "what": "5 похожих: класс большинства верный, PBC", "rule": "≥ 80 %",
             "result": pct(sim["pbc_external"]["majority_correct"])},
            {"item": "D", "what": "5 похожих: класс большинства верный, KU test", "rule": "≥ 90 %",
             "result": pct(sim["ku_test"]["majority_correct"])},
        ]
    rows.append({"item": "E", "what": "Скорость на этом ноутбуке, на клетку", "rule": "≤ 50 мс", "result": "около 190 мс"})
    weights = ROOT / cfg["weights_path"]
    return [{
        "key": "reference_comparison",
        "label": "HemoAtlas — атлас эталонных клеток",
        "question": "На какие подтверждённые клетки атласа похож лейкоцит и похож ли вообще на что-то известное.",
        "not_this": "Не голосует в консенсусе и не меняет статус клетки или кейса: только подсказки врачу.",
        "model_id": cfg["model_id"],
        "version": cfg["version"],
        "architecture": "портрет клетки из 384 чисел; основа — DinoBloom-S (ViT-S/14)",
        "source": f"основа: {cfg['backbone']['name']} ({cfg['backbone']['authors']}), веса без изменений",
        "license": f"основа — {cfg['backbone']['license']}",
        "weights_sha256": cfg["weights_sha256"],
        "weights_mb": round(weights.stat().st_size / 1e6, 1) if weights.is_file() else None,
        "bank": "11 237 подтверждённых лейкоцитов 9 классов (KU-Optofil, Zenodo 17333317, CC BY 4.0)",
        "enabled": bool(cfg.get("enabled")),
        "parts": [{"name": PART_RU[k], "on": bool(v) and bool(cfg.get("enabled"))} for k, v in cfg["parts"].items()],
        "owner_decision": cfg.get("owner_decision"),
        "gate": rows,
        "limitations": [
            "Основа не дообучалась: атлас сравнивает портреты клеток с эталонами одной лаборатории (KU-Optofil).",
            "Основа DinoBloom при обучении видела Raabin-WBC и BCCD, поэтому проверка — только на KU-Optofil, PBC и Zenodo.",
            "Около 190 мс на лейкоцит на ноутбуке без видеокарты: на 100 лейкоцитов это примерно 20 секунд к анализу.",
            "Нормальные лейкоциты других лабораторий атлас пока считает незнакомыми (PBC 74 %, Zenodo 100 %): для своей камеры в атлас нужно добавить её клетки.",
        ],
        "clinical_validation": "не установлена",
    }]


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
                "architecture": m.get("architecture") or _arch(m["model_id"]),
                "framework": m["framework"],
                "version": m["version"],
                "classes": m.get("classes", []),
                "dataset": m.get("training_dataset"),
                "checkpoint_sha256": m["checkpoint_sha256"],
                "checkpoint_mb": round(m.get("checkpoint_size_bytes", 0) / 1e6, 1) if m.get("checkpoint_size_bytes") else None,
                "metrics": _metrics(m),
                "limitations": m.get("limitations", []),
                "audit": [{"id": i, "text": t}
                          for i, t in AUDIT_BY_VERSION.get((number, m.get("version")), AUDIT.get(number, []))],
                "external": _external(number, m["version"]),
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
        "auxiliary": _auxiliary(),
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
