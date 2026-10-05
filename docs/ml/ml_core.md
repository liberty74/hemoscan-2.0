# HemoScan ML Core — Stage 1 / Twin Brain v2

Статус: `research_only`.

Этот документ фиксирует воспроизводимое ML-ядро HemoScan после обучения
четырнадцати модельных артефактов.

## Неподвижное архитектурное решение

### Два production-мозга, один детерминированный Consensus Engine

Каждый кейс проходит через **оба** зарегистрированных production-стека:

| Клинически безопасная модельная роль | PyTorch brain | Keras brain |
|---|---:|---:|
| Детекция RBC/WBC/Platelets | №0 | №8 |
| Sickle-like RBC signal | №1 | №9 |
| Oval-like RBC signal | №2 | №10 |
| Anemic image-pattern | №3 | №11 |
| ALL-like WBC triage | №4 | №12 |
| Пятиклассовая WBC formula | №5 | №13 |
| Platelet reconstruction outlier | №6 | №14 |

Оба brain-отчёта являются production-входами, но ни один из них по
отдельности не является финальным продуктовым заключением. Единственный
источник итогового workflow-статуса `Green / Yellow / Red` —
детерминированный `TwinBrainConsensusEngine`.

Слово `production` в Model Registry означает **техническую роль внутри
архитектуры Research MVP**. Оно не означает клиническую готовность,
регуляторный допуск или право на автономную диагностику.

### Поддерживаемый порядок запуска на native Windows

Product entry point:

```powershell
python scripts/run_twin_brain_pipeline.py "C:\path\to\smear.jpg" --pytorch-device cuda:0 --keras-device cpu
```

Конвейер выполняется последовательно:

1. проверяет Model Registry и Twin Brain policy;
2. запускает PyTorch №0–№6 на `cuda:0`;
3. освобождает доступный PyTorch CUDA cache;
4. запускает Keras №8–№14 на CPU;
5. детерминированно сверяет детекции, клеточные сигналы, патчи и статусы;
6. сохраняет два самостоятельных brain-отчёта и общий consensus report.

Это штатный режим для GTX 1650 с 4 GB VRAM. Одновременный PyTorch и
TensorFlow GPU inference не требуется и не является поддерживаемым
production-default: TensorFlow может конкурировать с PyTorch за ограниченную
VRAM. Последовательность не уменьшает значение Keras — он остаётся вторым
production brain и выполняется для каждого кейса.

`scripts/run_full_pipeline.py` — диагностический запуск только PyTorch brain.
Он полезен для разработки и расследований, но его standalone status имеет
`standalone_status_is_final=false` и не заменяет запуск Twin Brain.

### Канонические кропы и отдельная сверка детектора

PyTorch №0 сначала формирует канонические bbox. Keras №8 всё равно выполняет
собственную SavedModel-детекцию для parity evidence. Эксперты Keras №9–№14
получают все канонические bbox PyTorch, а также Keras-only bbox, для которых
не найдено same-class соответствие с `IoU >= 0.50`. Это:

- делает сравнение экспертных моделей клетка-к-клетке корректным;
- исключает ситуацию, когда различия экспертов вызваны разными кропами;
- сохраняет отдельную сверку native-детекций №0 и №8;
- позволяет явно фиксировать PT-only, Keras-only и class-conflict объекты;
- не даёт потерять потенциальный Red-сигнал клетки, найденной только №8.

Keras-only клетка сохраняется в Evidence Chain как одностороннее доказательство,
не входит в строгую dual-brain статистику и требует ручной проверки. При этом
валидный Keras ALL-like `Red` сохраняется общим правилом no-veto.

### Safety-union: без усреднения и права вето

Consensus Engine применяет только детерминированные правила:

- порядок тяжести: `Green < Yellow < Red`;
- итог берёт максимальную валидную тяжесть;
- любой валидный `Red` одного мозга сохраняется как итоговый `Red`;
- любой `Yellow` делает итог как минимум `Yellow`;
- вероятности разных стеков не усредняются;
- platelet MSE разных автоэнкодеров напрямую не усредняется и не сравнивается
  как одна шкала;
- отрицательный ответ одного мозга не может отменить положительный сигнал
  другого;
- LLM, агент или генератор отчёта не может понизить consensus status;
- материальное клеточное расхождение требует ручной проверки и не допускает
  `Green`.

Consensus `Green` возможен только одновременно при выполнении всех условий:

1. оба мозга завершились успешно;
2. оба выдали `Green`;
3. внутренние adequacy-gates обоих стеков пройдены;
4. нет материального расхождения статусов, клеток или обязательных модулей.

Если один стек упал, но второй выдал валидный `Red`, публикуется degraded
`Red` с обязательной ручной проверкой. При одиночном `Green` или `Yellow`
после сбоя второго мозга итог не может быть ниже degraded `Yellow`. Если оба
стека недоступны, consensus не публикуется.

### Что означает согласие двух стеков

Twin Brain даёт **техническую перекрёстную проверку реализации**, но не два
независимых клинических свидетельства:

- Keras-детектор №8 — производный TensorFlow SavedModel export PyTorch
  детектора №0, а не независимо обученный наблюдатель;
- парные экспертные модели используют общие подготовленные датасеты;
- оба стека могут наследовать одинаковые dataset bias, leakage, domain shift
  и ошибки разметки;
- одинаковый вывод повышает техническую уверенность в воспроизводимости
  сигнала, но не подтверждает диагноз.

Эта граница фиксируется в consensus report и должна сохраняться во всех
интерфейсах, LLM-объяснениях и медицинских документах.

Машинно-читаемые правила:
[`configs/ml_deployment_policy.json`](../../configs/ml_deployment_policy.json).

## Model Registry

Главный реестр:
[`configs/model_registry.json`](../../configs/model_registry.json).

Исходный каталог ролей:
[`configs/model_registry_sources.json`](../../configs/model_registry_sources.json).

Для каждого из 14 артефактов реестр хранит:

- `model_id`, номер и semantic version;
- framework, `brain_id` и `execution_role=production`;
- clinical role в безопасной формулировке;
- относительный путь к checkpoint;
- SHA-256 и размер checkpoint;
- training dataset и SHA-256 его manifest;
- классы и фактический input size;
- versioned operational thresholds;
- найденные test/validation metrics;
- источник метрик и его SHA-256;
- дату обучения либо явно отмеченный fallback на mtime артефакта;
- автора, deployment status, ограничения и `research_only`.

Для TensorFlow SavedModel №8 вычисляется один детерминированный digest всей
директории: в hash входят относительный путь, размер и содержимое каждого
файла. Поэтому изменение любого файла SavedModel меняет registry hash.

### Пересборка и проверка

```powershell
python scripts/build_model_registry.py
python scripts/build_model_registry.py --check
python scripts/audit_ml_validation_readiness.py
```

Первая команда пересчитывает реестр. Вторая ничего не изменяет и завершится
ошибкой, если:

- артефакт исчез;
- checkpoint изменился;
- dataset manifest изменился;
- policy изменилась;
- реестр устарел;
- один из стеков перестал быть полным production brain;
- архитектура либо authority отличаются от
  `twin_brain` / `twin_brain_consensus`.

Изменение checkpoint требует новой версии модели, новых evaluation artifacts
и осознанной пересборки реестра. Нельзя вручную подменять только hash.

Машинно-читаемый результат проверки validation gates сохраняется в
`reports/ml_core/validation_readiness.json`. Для CI предусмотрен режим
`--strict`: пока хотя бы один gate открыт, команда возвращает ненулевой код.

## Контракты brain-отчётов и итогового отчёта

Оба Supervisor формируют schema version `2.0.0`:

- PyTorch report:
  `governance.brain_id=pytorch_brain`;
- Keras report:
  `metadata.governance.brain_id=keras_brain`;
- оба:
  `decision_authority=twin_brain_consensus`,
  `report_role=twin_brain_input`,
  `standalone_status_is_final=false`;
- каждая модель содержит зарегистрированные `model_id`, `version`,
  `execution_role=production`, `brain_id` и SHA-256;
- оба отчёта сохраняют собственный `analysis_fingerprint_sha256`.

Keras brain дополнительно сохраняет:

- `native_detector` — самостоятельный результат экспортированного №8;
- `expert_routing.source=pytorch_canonical_detector` в Twin Brain mode;
- подтверждение, что эксперты двух стеков получили одинаковые bbox.

Product entry point создаёт отдельную сессию:

```text
reports/twin_brain/run_<image>_<timestamp>/
├── pytorch/...
├── keras/...
├── twin_brain_report.json
└── summary.txt
```

Итоговый `twin_brain_report.json` использует schema version `2.0.0` и
содержит:

- `governance` с неизменяемыми правилами consensus;
- `brain_runs` с состоянием, статусом, hash отчёта и списком моделей каждого
  мозга;
- `detector_reconciliation`;
- `cells_analysis` и `patches_analysis`;
- `module_consensus`;
- явный массив `disagreements`;
- `fusion.status`, `decision_quality`, `technical_agreement`,
  `manual_review_required` и `degraded_consensus`;
- ссылки на оба исходных отчёта и изображения;
- общий `analysis_fingerprint_sha256`.

JSON Schema:
[`configs/schemas/twin_brain_report.schema.json`](../../configs/schemas/twin_brain_report.schema.json).

Standalone brain-отчёты сохраняются как неизменяемые evidence artifacts.
Consensus создаёт третий отчёт и не переписывает историю ни одного мозга.

## Автоматические safety contracts

Тесты в `tests/test_model_registry.py`,
`tests/test_inference_contracts.py` и `tests/test_twin_brain.py` проверяют:

- чтение обычного, Unicode и повреждённого изображения;
- clipping bbox и безопасный пустой crop;
- точное отображение классов;
- конечность вероятностей, диапазон `[0, 1]` и сумму;
- строгое правило platelet outlier `MSE > threshold`;
- что все 14 моделей зарегистрированы как два production brain;
- запрет LLM/агентам понижать consensus status;
- maximum-severity fusion без усреднения вероятностей;
- сохранение любого валидного `Red`;
- запрет `Green` при сбое мозга или материальном расхождении;
- degraded-режим при техническом сбое одного стека;
- детерминированную сверку детекций и канонический routing кропов;
- safety-union клеточных, patch и platelet-outlier сигналов;
- обязательные `model_id`, `version`, SHA-256, `brain_id` и production role;
- детерминированный directory hash SavedModel;
- стабильный analysis fingerprint;
- обязательную schema итогового Twin Brain report;
- актуальность реестра и совпадение реальных checkpoint hashes.

Запуск:

```powershell
python -m pytest tests/test_model_registry.py tests/test_inference_contracts.py tests/test_twin_brain.py -q
```

## Что ещё не доказано

Registry и тесты делают систему воспроизводимой, но не превращают внутренние
метрики в клиническую валидацию.

До внешнего пилота остаются критические задачи:

1. Перестроить C-NMC split group-wise по подтверждённому patient/source ID.
   Текущий image-wise split обоих стеков имеет вероятную UID leakage.
2. Провести независимую проверку ALL-like моделей с отдельным разбором каждого
   false negative и false positive.
3. Устранить domain confounding в oval dataset и проверить RBC-модели на
   одинаковой оптике/окраске.
4. Валидировать anemia patch task именно на целевом типе снимков.
5. Собрать размеченные нормальные и аномальные platelet crops; без них нельзя
   оценить sensitivity/specificity autoencoder.
6. Проверить WBC formula на реальных YOLO-кропах целевой лаборатории.
7. Выполнить внешний detector test по микроскопам, окраскам и операторам.
8. Добавить calibration, confidence intervals и subgroup/domain analysis.

Полная программа количественной валидации и backlog:
[`docs/ml/validation_plan.md`](validation_plan.md). Если в исторических
разделах этого backlog встречаются прежние primary/shadow-термины, они не
определяют runtime governance: источниками истины являются Twin Brain policy,
Model Registry и этот документ.
