# HemoScan AI — план валидации ML-ядра Twin Brain

**Статус документа:** рабочий план для исследовательского MVP  
**Версия:** 2.0  
**Архитектура:** `Twin Brain v2`  
**Область:** PyTorch №0–№6 и Keras №8–№14  
**Режим выполнения:** оба стека являются production-компонентами и запускаются на каждом анализируемом кейсе  
**Decision authority:** детерминированный Twin Brain Fusion Engine  
**Текущая готовность:** `pilot_ready = false`, `clinical_use_ready = false`

> **Research use only.** Ни одна приведённая метрика не доказывает клиническую готовность, диагностическую эффективность или безопасность HemoScan. Система не предназначена для автономной постановки или исключения диагноза. Любой Yellow/Red-сигнал требует ручной проверки, а Green означает только отсутствие превышения зафиксированных модельных порогов на пригодных данных.

## 1. Зафиксированное архитектурное решение

В HemoScan зарегистрированы 14 модельных артефактов:

- PyTorch Brain: модели №0–№6;
- Keras Brain: модели №8–№14;
- номер №7 не используется;
- оба Brain запускаются на одном и том же снимке в каждом кейсе;
- оба Brain являются обязательными production-компонентами исследовательского конвейера;
- итог формирует не один из стеков и не LLM, а отдельный детерминированный Fusion Engine.

Термин `production` здесь означает техническое участие в штатном inference HemoScan. Он не означает клинический или регуляторный допуск.

### 1.1. Twin Brain не является независимым клиническим подтверждением

Два стека нельзя описывать как «два независимых врача»:

- Keras №8 является TensorFlow SavedModel-экспортом PyTorch №0 с теми же весами;
- пары №1/№9, №2/№10, №3/№11, №4/№12, №5/№13 и №6/№14 используют одинаковые версии подготовленных датасетов;
- архитектуры и frameworks различаются, но источники данных, возможные label errors, domain bias и leakage во многом общие;
- согласие двух стеков может подтверждать техническую воспроизводимость сигнала, но не удваивает его клиническую доказательную силу;
- согласие не исправляет leakage, доменное смешение, плохую разметку или ошибочно выбранный endpoint;
- корреляция ошибок должна быть измерена на внешнем patient/smear-level cohort.

Корректная формулировка:

> PyTorch и Keras дали согласованный cross-framework модельный сигнал на одних и тех же доказательствах. Это не является независимым клиническим подтверждением.

### 1.2. Детерминированные правила fusion

Fusion Engine обязан применять следующие правила:

1. Вероятности двух стеков не усредняются, не суммируются и не превращаются в новую «общую вероятность».
2. Ни один Brain не имеет права отменить тревогу другого Brain.
3. Любой валидный `Red` сохраняется в итоговом статусе.
4. `Green` возможен только при одновременном выполнении условий:
   - оба Brain завершили обязательный inference;
   - все обязательные модели прошли проверку Registry/hash/contract;
   - данные и число пригодных клеток достаточны;
   - результаты согласованы по зафиксированным правилам;
   - нет Yellow/Red-сигналов;
   - нет материального detector/classifier disagreement.
5. Ошибка одного Brain при отсутствии валидного Red переводит кейс как минимум в `Yellow`.
6. Материальное расхождение между Brain при отсутствии Red переводит кейс как минимум в `Yellow`.
7. Если оба Brain не дали анализируемого результата, итог — `NoResult`, а не Green.
8. LLM, агентный консилиум, Report Agent и интерфейс не имеют права вычислять, снимать или понижать детерминированный статус.
9. Решение врача хранится отдельно и не переписывает исходные модельные факты.

Truth table:

| PyTorch Brain | Keras Brain | Дополнительное условие | Fusion |
|---|---|---|---|
| `Red` | любое валидное состояние | Red evidence валиден | `Red` |
| `Green` | `Red` | Keras evidence валиден | `Red` + disagreement |
| `Yellow` | `Green` или `Yellow` | — | `Yellow` |
| `Green` | `Green` | оба complete, adequate и concordant | `Green` |
| `Green` | `Green` | есть inadequacy или disagreement | `Yellow` |
| `failed` | `Red` | Keras Red валиден | `Red`, quality=`limited` |
| `failed` | `Green`/`Yellow` | — | `Yellow`, quality=`limited` |
| `failed` | `failed` | — | `NoResult` |

Отдельно от цвета хранится:

`decision_quality = full | limited | no_result`

Поэтому, например, `Red + limited` означает: тревогу нельзя потерять, но доказательств недостаточно для полноценной агрегации.

## 2. Единицы валидации

Валидация проводится на четырёх уровнях.

1. **Объект:** bbox, crop отдельной клетки или anemia patch.
2. **Снимок/мазок:** число клеток, доли модельных кандидатов, WBC formula и итоговый статус.
3. **Пациент/случай:** несколько полей зрения, мазков и временных точек одного пациента.
4. **Полный workflow:** загрузка, качество, два detector runs, matching, единые crops, экспертные модели, fusion, JSON/HTML, evidence chain и ручное подтверждение.

Высокий F1 на изолированных клетках не доказывает корректность процента на мазке. Результат на одном поле зрения не доказывает patient-level performance.

При нескольких клетках одного пациента доверительные интервалы рассчитываются кластерным bootstrap по пациенту или мазку. Bootstrap по отдельным кропам запрещён как основной CI, поскольку искусственно завышает эффективный размер выборки.

## 3. Текущая инвентаризация метрик по каждому Brain

Значения ниже взяты из имеющихся внутренних test/validation reports. Они не являются release approval.

| Роль | PyTorch Brain | Keras Brain | Текущая внутренняя оценка | Главный блокер |
|---|---|---|---|---|
| Детекция RBC/WBC/Platelets | №0 YOLOv8n | №8 SavedModel-экспорт №0 | №0, лучшая validation-строка epoch 33: precision 0.85418, recall 0.86572, mAP50 0.91136, mAP50–95 0.63369; у №8 есть только finite-output smoke test | Нет независимого detector test; численный/post-NMS паритет №0/№8 не доказан; №8 не является независимой моделью |
| Sickle-like RBC | №1 MobileNetV3 Small | №9 MobileNetV3 Large | PT macro-F1 0.99787, CM `[[1158,1],[0,130]]`; Keras macro-F1 0.98518, CM `[[1154,5],[2,128]]` | Normal и sickle происходят из разных источников; возможна доменная подсказка |
| Oval-like RBC | №2 MobileNetV3 Small | №10 MobileNetV3 Large | Оба Brain macro-F1 1.0, CM `[[166,0],[0,166]]` | Normal только из BCCD, oval только из отдельного Roboflow export; perfect score может отражать домен |
| Anemic-like pattern | №3 MobileNetV3 Small | №11 MobileNetV3 Small | PT macro-F1 0.84455, Anemic recall 0.73, CM `[[438,162],[22,578]]`; Keras macro-F1 0.67780, Anemic recall 0.56167, CM `[[337,263],[118,482]]` | Patch-level task не равен клинической анемии; нет связи с полным CBC endpoint |
| ALL-like WBC triage | №4 MobileNetV3 Small | №12 DenseNet121 | PT macro-F1 0.88347, ALL recall 0.94568, CM `[[679,39],[66,273]]`; Keras macro-F1 0.72616, ALL recall 0.72145, CM `[[518,200],[73,266]]` | Image-wise C-NMC split и вероятная UID leakage; оба Brain используют один и тот же split |
| WBC formula, 5 классов | №5 MobileNetV3 Small | №13 MobileNetV3 Large | PT macro-F1 0.97620; Keras macro-F1 0.92030 | Не доказан перенос с isolated expert crops на YOLO WBC crops и smear-level differential |
| Platelet reference outlier | №6 Conv Autoencoder | №14 Conv Autoencoder | PT threshold 0.00390946; Keras threshold 0.00629025; у каждого 3/35 reference test crops выше собственного порога | Нет abnormal labels; пороги оценены по 38 validation reference crops; raw MSE несопоставим |

### 3.1. Метрики обязаны считаться отдельно для каждого Brain

Для каждого frozen cohort публикуются два полных набора метрик:

- `pytorch_brain_metrics`;
- `keras_brain_metrics`.

Нельзя публиковать только общую Twin Brain accuracy и скрывать слабость одного Brain.

Для каждого классификатора отдельно рассчитываются:

- confusion matrix;
- precision, recall и F1 каждого класса;
- macro-precision, macro-recall и macro-F1;
- balanced accuracy;
- sensitivity и specificity;
- ROC-AUC и PR-AUC, где применимо;
- PPV и NPV при prevalence cohort;
- calibration curve;
- ECE;
- Brier score;
- coverage/error при abstention;
- 95% CI, кластеризованный по пациенту/мазку;
- error book false positives и false negatives.

## 4. Валидация на одних и тех же доказательствах

Обычное сравнение двух итоговых JSON недостаточно. Brain должны сравниваться на одних и тех же клетках и патчах.

### 4.1. Detector parity и matching №0/№8

До matching:

- оба detector получают изображение с одним `input_sha256`;
- class mapping, confidence threshold, letterbox, color order, input range и NMS contract фиксируются по версиям;
- bbox проверяются, clip-ятся и сортируются детерминированно.

Matching выполняется one-to-one по классу и IoU:

- основной match threshold: `IoU >= 0.50`;
- пары сортируются по убыванию IoU и выбираются детерминированным greedy
  one-to-one алгоритмом;
- tie-break детерминирован по стабильным detection IDs;
- перекрывающиеся рамки разных классов фиксируются как `class_conflict`;
- сохраняются `matched`, `pytorch_only`, `keras_only` и `class_conflict`.

Обязательные parity metrics:

- bidirectional match coverage;
- match coverage отдельно для RBC, WBC и Platelets;
- mean, median, p5 и minimum IoU;
- absolute bbox coordinate error;
- confidence delta;
- class conflict count;
- unmatched count по каждому Brain и классу;
- разница counts на снимок;
- доля снимков с полным паритетом;
- влияние disagreement на downstream classification.

Поскольку №8 является экспортом №0, detector agreement проверяет serialization/runtime/postprocessing parity, но не является вторым клиническим голосом.

Для внешнего качества detector отдельно необходимы:

- AP50 и AP50–95 по классам;
- precision/recall по классам;
- FROC или sensitivity при заданном числе false positives;
- counting error на снимок;
- ошибки на edges, overlap, low focus и разных cell densities;
- cross-device/cross-stain test.

### 4.2. Общие crops

После detector reconciliation создаётся канонический список объектов.

- Для совпавшей клетки сохраняются bbox обоих Brain.
- Для PyTorch canonical клетки один crop извлекается из исходного изображения.
- Записывается `crop_sha256`.
- Один и тот же canonical crop передаётся PyTorch- и Keras-эксперту.
- Каждый Brain применяет только свой зарегистрированный preprocessing.
- Keras-only клетка дополнительно анализируется Keras-экспертами, сохраняется
  как одностороннее evidence, исключается из строгой dual-brain статистики и
  требует ручной проверки; её валидный Red нельзя отменить.

Это разделяет classifier disagreement и detector disagreement. Если каждый эксперт получает crop собственного detector, источник расхождения определить нельзя.

### 4.3. Paired disagreement metrics

Для бинарных пар №1/№9, №2/№10, №3/№11 и №4/№12 рассчитываются:

- доля `concordant_negative`;
- доля `concordant_positive`;
- threshold disagreement rate;
- абсолютная разница positive-class scores;
- distribution score deltas;
- disagreement отдельно для true positive, false positive, true negative и false negative;
- McNemar test на paired predictions;
- корреляция и совместная структура ошибок;
- частота `both_wrong`, `PT_only_wrong`, `Keras_only_wrong`;
- paired bootstrap CI по пациенту/мазку.

До отдельной calibration study score нельзя интерпретировать как клиническую вероятность и нельзя усреднять.

### 4.4. Sickle и oval

По каждой общей RBC сохраняются оба scores и оба threshold decisions.

Safety-union:

`candidate = pytorch_candidate OR keras_candidate`

Агрегированно публикуются:

- PT candidate percent;
- Keras candidate percent;
- safety-union candidate percent;
- consensus-positive percent;
- threshold disagreement percent;
- denominator и его adequacy.

Отдельно валидируются smear-level warning/critical thresholds, влияние YOLO misses и минимальный знаменатель.

### 4.5. Anemia patches

Оба Brain получают идентичную сетку `128×128`:

- одинаковый origin;
- одинаковое padding rule;
- одинаковый выбор patch по каноническим RBC centers;
- matching patches по точному bbox.

Проверяются paired patch predictions и агрегация до smear-level. Endpoint должен сравниваться не только с patch label, но и с Hb, MCV, MCH/MCHC, RDW и заключением специалиста.

До этого выход называется `anemic-like visual pattern`, а не диагнозом анемии.

### 4.6. Leukemia №4/№12

Это роль наивысшего риска.

Текущие false negatives и false positives на существующем image-wise test:

| Brain | ALL true positive | ALL false negative | HEM false positive | HEM true negative |
|---|---:|---:|---:|---:|
| PyTorch №4 | 679 | 39 | 66 | 273 |
| Keras №12 | 518 | 200 | 73 | 266 |

Каждый Brain обязан иметь отдельный:

- sensitivity/specificity report;
- ROC/PR analysis;
- calibrated threshold report;
- полный blinded FN book;
- полный blinded FP book;
- patient-level confidence intervals;
- subgroup/domain breakdown.

Paired leukemia analysis дополнительно обязан показать:

- FN обоих Brain на одной и той же клетке;
- FN только PyTorch;
- FN только Keras;
- FP обоих Brain;
- FP только PyTorch;
- FP только Keras;
- threshold disagreements;
- случаи, где disagreement меняет blast gate и WBC formula denominator.

Fusion safety rule:

`ALL-like Red = valid PT Red OR valid Keras Red`

Клетка допускается в strict WBC formula только если оба leukemia Brain находятся ниже зафиксированного formula gate.

### 4.7. WBC formula №5/№13

Strict consensus class принимается только если:

- оба Brain завершили inference;
- оба выше собственного confidence threshold;
- оба выбрали один класс;
- клетка прошла оба leukemia gates.

Иначе клетка получает `unresolved_disagreement` и исключается из strict consensus denominator.

Обязательно публикуются:

- PyTorch formula;
- Keras formula;
- strict consensus formula;
- denominator каждого варианта;
- class agreement rate;
- low-confidence rate;
- unknown/ungradable rate;
- blast-gate exclusion;
- coverage;
- абсолютная ошибка долей каждого класса;
- Bland–Altman agreement с ручной differential count.

Редкие классы нельзя скрывать общей accuracy. В текущем PT test только 46 Basophil и 140 Eosinophil против 3271 Neutrophil. У Keras Basophil recall равен 1.0, но precision — 0.62162.

### 4.8. Platelet autoencoders №6/№14

Raw MSE двух Brain нельзя усреднять или напрямую сравнивать:

- PT threshold: `0.0039094636682421`;
- Keras threshold: `0.0062902491306886105`.

Для каждого Brain отдельно сохраняются:

- raw MSE;
- собственный locked threshold;
- `threshold_multiple = mse / own_threshold`;
- binary outlier decision.

Twin Brain сравнивает только binary outlier decisions. Даже `threshold_multiple` не является вероятностью патологии.

Safety-union:

`platelet_outlier = pytorch_outlier OR keras_outlier`

До появления размеченных normal/aggregate/artifact/ungradable данных нельзя заявлять детекцию агрегации, тромбоцитопению или риск кровотечения.

## 5. Разбиение данных и защита от утечек

### 5.1. Иерархия группировки

Split строится в порядке:

`patient → specimen/case → slide/smear → field/source image → crop`

Ни один дочерний объект одной группы не может попадать в разные splits. Если patient ID отсутствует, документация обязана указать реально доступную высшую группу. Такой split нельзя автоматически называть patient-wise.

Для каждой пары Brain используется один и тот же locked test cohort, чтобы paired comparison выполнялся на идентичных примерах.

### 5.2. Дедупликация

До split и после materialization выполняются:

- SHA-256 файлов;
- SHA-256 нормализованных пикселей;
- perceptual/near-duplicate search;
- поиск производных crops одного source image;
- patient/UID overlap;
- одинаковый контент под разными именами;
- label conflicts.

Любая неразрешённая cross-split leakage блокирует performance claim независимо от F1 обоих Brain.

### 5.3. C-NMC P0-блокер

Текущий audit:

- 10 557 records после удаления точных дублей;
- точных SHA-256 overlap между splits: 0;
- предполагаемый UID token: первый token после `UID_`;
- unique UID tokens: 73;
- UID tokens, встречающиеся более чем в одном split: 72.

Смысл UID необходимо подтвердить по документации C-NMC. До этого overlap считается вероятной group/patient leakage.

Также требуется сверить:

- раннее число 94 cross-fold duplicates;
- 104 отфильтрованных duplicate files/groups в текущем manifest.

Обязательное действие:

1. Подтвердить patient/source grouping.
2. Пересобрать C-NMC group-wise.
3. Выделить отдельный calibration cohort.
4. Заморозить locked test.
5. Переобучить обе модели №4 и №12.
6. Повторить отдельную и paired validation.

### 5.4. Test discipline

- Test не используется для выбора архитектуры, порога или fusion rule.
- Threshold calibration выполняется на отдельном cohort.
- Fusion policy фиксируется до locked test.
- Ошибки test не добавляются в train до закрытия версии.
- Новый training cycle создаёт новые dataset/model versions.
- Каждая публикация test metrics содержит manifest SHA-256 и checkpoint SHA-256 обоих Brain.

## 6. Calibration и пороги

Каждый model threshold и smear-level fusion threshold должен быть:

- связан с model/policy version;
- выбран до locked test;
- получен на отдельном calibration cohort;
- обоснован Intended Use и cost matrix;
- снабжён sensitivity, specificity, PPV, NPV и 95% CI;
- проверен по subgroup и внешнему cohort;
- записан в Registry и отчёт.

Порог `0.5` не является автоматически медицински обоснованным. Sigmoid/softmax score нельзя называть вероятностью заболевания без calibration.

Для каждого Brain отдельно нужны:

- calibration curve;
- ECE;
- Brier score;
- calibration slope/intercept;
- reliability по лабораториям и устройствам.

Для Twin Brain дополнительно:

- сравнение calibration двух Brain на одном cohort;
- score-delta distribution;
- disagreement around thresholds;
- проверка fusion sensitivity/specificity;
- нагрузка дополнительных Red/Yellow из-за safety-union;
- запрет постфактум выбирать fusion rule по результатам test.

Для ALL-like gate приоритет — false negatives при заранее согласованной допустимой нагрузке false positives. Clinical target и нижняя граница 95% CI sensitivity утверждаются медицинским руководителем и статистиком до test.

## 7. Error analysis

Для каждого Brain создаётся отдельный versioned error book:

- все false negatives;
- все false positives;
- полный исходный снимок;
- bbox, crop и crop SHA-256;
- ground truth и источник;
- score, threshold и class mapping;
- model ID/version/hash;
- preprocessing version;
- качество изображения;
- предполагаемая причина;
- adjudication;
- golden dataset decision.

Создаётся также paired Twin Brain error book:

- `both_correct`;
- `both_wrong`;
- `pytorch_only_wrong`;
- `keras_only_wrong`;
- detector-only disagreement;
- classifier-only disagreement;
- disagreement, изменивший fusion status;
- disagreement, изменивший WBC denominator;
- failure одного Brain;
- общая ошибка из-за shared dataset/domain bias.

Для leukemia полный review FN обоих Brain — P0.

## 8. Subgroup и domain validation

Метрики каждого Brain и fusion публикуются по:

- лаборатории;
- patient/source cohort;
- микроскопу и камере;
- увеличению и physical pixel scale;
- разрешению и compression;
- stain protocol и batch;
- дате/смене/оператору, если допустимо;
- фокусу, освещению и цветовой сдвигу;
- cell density и overlap;
- edge/partial crops;
- confidence strata;
- редким классам;
- клинически релевантным группам при достаточной мощности;
- prevalence и spectrum severity.

Обязательны leave-one-lab/device-out, внешний test без дообучения, заранее определённый предел degradation и безопасный OOD/quality abstention.

## 9. Readiness gates

Ни один следующий gate не компенсирует провал предыдущего.

### G0 — Registry, provenance и Twin Brain contract

Обязательные условия:

- зарегистрированы все 14 production-артефактов;
- hashes совпадают;
- оба Brain присутствуют в каждом полном run;
- зафиксированы dataset manifest, class mapping, input/preprocessing и thresholds;
- fusion policy version/hash записаны в отчёт;
- Keras №8 обозначен как экспорт №0, а не независимый detector;
- LLM не имеет decision authority.

**Текущий статус:** пройден на уровне Registry audit: 14 артефактов проверены по SHA-256. Это не закрывает performance gates.

### G1 — Data integrity

Обязательные условия:

- нет patient/source/UID/hash/near-duplicate overlap;
- unit of split соответствует intended claim;
- test и calibration разделены;
- C-NMC пересобран по подтверждённой группе;
- oval domain confounding устранён;
- label conflicts adjudicated.

**Текущий статус:** не пройден. C-NMC: 72/73 предполагаемых UID-групп встречаются в нескольких splits. Oval normal/positive разделены по источникам.

### G2 — Per-Brain offline performance

Для каждого Brain отдельно:

- полный набор метрик;
- patient/smear-level 95% CI;
- заранее утверждённые targets;
- locked thresholds;
- calibration;
- FN/FP review;
- subgroup analysis;
- внешний test.

**Текущий статус:** не пройден. Имеются внутренние метрики, но нет полного external patient-level evidence, calibration и CI.

### G3 — Paired same-evidence validation

Обязательные условия:

- detector parity №0/№8;
- deterministic class/IoU matching;
- одинаковые crops/patches для paired experts;
- disagreement matrices;
- paired FN/FP analysis;
- correlation of errors;
- validated adequacy thresholds;
- validated strict WBC denominator;
- platelet decisions сравниваются без смешивания raw MSE.

**Текущий статус:** не пройден. Полная paired validation на canonical same-evidence corpus отсутствует.

### G4 — Fusion safety и end-to-end

Обязательные условия:

- probabilities finite и в `[0,1]`;
- bbox/crops безопасны;
- любой валидный Red сохраняется;
- Green невозможен без dual complete + adequate + concordant;
- failure/disagreement приводит минимум к Yellow;
- оба failed дают NoResult;
- LLM не может менять статус;
- один вход и одни версии дают одинаковый canonical fingerprint;
- report содержит обе ветви evidence chain;
- сценарии failure injection пройдены.

**Текущий статус:** не пройден до завершения и тестирования Twin Brain Fusion Engine.

### G5 — External end-to-end validation

Обязательны:

- full-smear target-laboratory cohort;
- независимый blinded morphology review;
- cross-microscope/cross-stain evaluation;
- patient/smear-level endpoints;
- ручная WBC formula;
- CBC-linked anemia evaluation;
- platelet reference/abnormal ground truth.

**Текущий статус:** не пройден.

### G6 — Prospective silent pilot

Оба production Brain и Fusion Engine работают на каждом реальном кейсе, но результат не влияет на клинический workflow.

Условия:

- специалисты сначала фиксируют обычное решение;
- HemoScan result раскрывается после reference decision;
- измеряются per-Brain performance и fusion performance;
- отдельно считаются FN/FP обоих leukemia Brain;
- измеряются detector disagreements;
- измеряются дополнительные тревоги safety-union;
- фиксируются Green/Yellow/Red/NoResult и adequacy;
- анализируются workload и time-to-review;
- фиксируются technical failure, device/lab drift и disagreement;
- заранее утверждены sample size, endpoints и stopping rules;
- adverse safety pattern немедленно останавливает pilot.

**Текущий статус:** заблокирован до прохождения G1–G5.

### G7 — Human-in-the-loop research pilot

Возможен только после G0–G6 и отдельного медицинского, статистического, privacy/security и этико-регуляторного review.

Обязательны:

- Intended Use;
- ручное подтверждение;
- запрет автономного диагноза;
- audit trail;
- drift/adverse-event monitoring;
- rollback;
- SOP;
- обучение пользователей;
- оценка automation bias.

Прохождение внутреннего G7 не означает market authorization.

## 10. Текущий сводный статус

| Компонент | Что уже есть | Почему ещё не release-ready |
|---|---|---|
| Registry/provenance | 14 артефактов проверены по SHA-256 | Требуется versioned Twin Brain Fusion policy в каждом run |
| Detector | Рабочая BCCD validation №0 и экспорт №8 | Нет численного/post-NMS parity report и внешнего detector test |
| Sickle | Высокие внутренние показатели обоих Brain | Вероятный source/domain shortcut |
| Oval | Нет прямого group overlap | Классы полностью разделены по источнику |
| Anemia | Parent-wise split без SHA overlap | Patch task, PT recall 0.73, Keras recall 0.56167; нет clinical CBC endpoint |
| Leukemia | Есть отдельные confusion matrices | Вероятная UID leakage; PT FN=39, Keras FN=200; нет locked patient-wise test |
| WBC formula | Высокие internal crop-level metrics | Нет end-to-end YOLO/smear-level validation и strict consensus formula evidence |
| Platelets | Два reference autoencoder | Нет abnormal ground truth; raw MSE и пороги несопоставимы |
| Twin Brain | Registry уже отражает два production Brain | Fusion, paired same-evidence validation и prospective silent evidence не закрыты |

Итог:

- `pilot_ready = false`;
- `clinical_use_ready = false`;
- release decision: `BLOCKED_FOR_CLINICAL_PILOT`.

Следующее критическое действие: пересобрать C-NMC по подтверждённому patient/source identifier, затем переобучить и повторно оценить обе leukemia-модели №4 и №12 на locked test cohort.

## 11. Validation backlog

### P0 — до prospective silent pilot

1. Подтвердить semantics C-NMC UID и пересобрать group-wise splits.
2. Сверить 94 ранних cross-fold duplicates и 104 filtered duplicate files/groups.
3. Переобучить №4 и №12 на одном зафиксированном patient/source-wise split.
4. Создать blinded FN/FP books отдельно для №4 и №12 и paired leukemia error book.
5. Утвердить leukemia sensitivity/FP workload targets до locked test.
6. Устранить oval domain confounding.
7. Создать внешний detector test.
8. Проверить numerical/post-NMS parity №0/№8.
9. Реализовать canonical same-evidence matching/crops.
10. Реализовать и протестировать fusion: no averaging, any Red retained, Green dual-only, failure/disagreement Yellow.
11. Добавить failure-injection tests обоих Brain.
12. Создать annotated platelet dataset.
13. Создать отдельные calibration cohorts.
14. Зафиксировать Statistical Analysis Plan и sample size.

### P1 — до human-in-the-loop research pilot

1. Внешняя patient/smear-level validation каждой модели обоих Brain.
2. Paired same-evidence disagreement study.
3. End-to-end WBC formula против ручной differential count.
4. Anemia patterns против CBC и заключения специалиста.
5. Matched-domain sickle/normal и normal/oval cohorts.
6. Calibration/ECE/Brier каждого Brain.
7. Validation fusion sensitivity/specificity и alarm workload.
8. Quality/OOD policy с abstention.
9. Device/lab/stain subgroup report.
10. Golden dataset с двойной разметкой и adjudication.
11. Prospective silent pilot со stopping rules.

### P2 — до масштабирования и клинических заявлений

1. Многоцентровая проспективная validation.
2. Temporal holdout и drift monitoring.
3. Воспроизводимость по hardware/framework/runtime versions.
4. Formal change-control для dataset/model/threshold/fusion updates.
5. Champion/challenger protocol, отдельный от двух штатных Brain.
6. Fairness/subgroup study достаточной мощности.
7. Human factors и automation bias study.
8. Incident response, rollback и retrospective reconstruction.
9. Security/privacy/audit review.
10. Применимая регуляторная стратегия.

## 12. Артефакты каждого validation run

Минимальный versioned пакет:

- `validation_manifest.json`;
- hashes обоих Brain, Registry, fusion policy, datasets и code revision;
- environment/runtime/device lock;
- описание cohort, inclusions и exclusions;
- patient/source split tables;
- duplicate/leakage audit;
- predictions каждого Brain на locked test;
- canonical detection/crop ledger;
- detector matching report;
- confusion matrices каждого Brain;
- per-class, ROC/PR и calibration reports;
- paired disagreement matrices;
- paired error correlation;
- separate и paired leukemia FN/FP books;
- smear/patient-level metrics и 95% CI;
- subgroup/domain report;
- threshold selection report;
- fusion rule trace;
- failure-injection report;
- итоговый `validation_report.md` или PDF;
- решение `pass`, `conditional` или `fail`;
- список открытых ограничений.

## 13. Правило принятия решения

Решение нельзя основывать на одной accuracy, macro-F1 или факте согласия двух Brain. Требуются одновременно:

1. корректная единица анализа;
2. отсутствие leakage;
3. per-Brain external patient-level performance;
4. доверительные интервалы;
5. calibration;
6. false-negative/false-positive review;
7. paired same-evidence disagreement analysis;
8. subgroup/domain stability;
9. detector parity;
10. безопасный детерминированный fusion;
11. prospective silent evidence;
12. human-in-the-loop workflow;
13. заранее утверждённый Intended Use.

Если хотя бы один критический пункт не закрыт, статус формулируется честно:

> HemoScan Twin Brain — исследовательская система поддержки анализа, не готовая к клиническому применению.
