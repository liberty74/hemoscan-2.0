# Canonical Case Bundle v1

Статус документа: проект backend-контракта для research/MVP.

Версия контракта: `1.0.0`.

`Canonical Case Bundle` — цифровой паспорт одного лабораторного случая
HemoScan. Он объединяет неизменяемые результаты Twin Brain, ссылки на
изображения и кропы, клинический контекст, техническое качество, мнения
агентов, врачебные проверки и историю событий.

Case Bundle не является ещё одним ML-отчётом и не заменяет исходные отчёты
PyTorch, Keras или Twin Brain. Он связывает их в единый проверяемый backend-
контракт для:

- API и frontend;
- PostgreSQL и HemoVault;
- LLM-консилиума;
- Evidence Chain;
- врачебной проверки;
- Active Learning;
- аудита и воспроизводимости.

## 1. Место Case Bundle в конвейере

```text
Исходный мазок
    ├─ PyTorch Brain №0–№6
    └─ Keras Brain №8–№14
              ↓
    Deterministic Twin Brain Consensus
              ↓
    Immutable Twin Brain Report v2
              ↓
       CaseBundleBuilder
              ↓
    Canonical Case Bundle v1
              ↓
    HemoVault / API / Frontend / LLM Agents
              ↓
       Human Review
```

Нейросети не обязаны читать весь Case Bundle. Они получают изображения или
кропы через адаптер inference worker. Case Bundle является контрактом между
сервисами после получения модельных результатов.

## 2. Источник истины

Источник истины для модельного решения — неизменяемый Twin Brain Report,
соответствующий
`configs/schemas/twin_brain_report.schema.json`.

В Case Bundle обязательно сохраняются ссылки и SHA-256:

- PyTorch Brain Report;
- Keras Brain Report;
- Twin Brain Report;
- Model Registry;
- deployment policy;
- исходное изображение.

`consensus_summary` в Case Bundle является удобной проекцией Twin Brain
Report для API и интерфейса. Она не может:

- менять итоговый цвет;
- удалять `Red`;
- усреднять вероятности двух стеков;
- скрывать model discordance;
- объявлять совпадение стеков независимым клиническим подтверждением.

Если проекция расходится с подписанным Twin Brain Report, Case Bundle
считается невалидным.

LLM-агенты, frontend и врачебные отзывы не изменяют исходные model scores,
thresholds, bbox, модельные версии или consensus. Новая информация добавляется
отдельными записями и новой ревизией.

## 3. Идентификаторы

Идентификаторы имеют разные области ответственности:

| Поле | Назначение | Пример |
|---|---|---|
| `case_id` | Стабильный ID лабораторного случая | `CASE-2026-000001` |
| `sample_id` | ID физического образца из лабораторного процесса | `LAB-2026-00122` |
| `patient_pseudonym` | Псевдоним без прямого PII | `PT-2D7A` |
| `analysis_run_id` | Один конкретный запуск Twin Brain | `RUN-01K0...` |
| `revision_id` | Неизменяемая ревизия Case Bundle | `CBR-01K0...` |
| `cell_id` | Стабильный глобальный ID клетки в кейсе | `CELL-000001` |
| `display_id` | Короткий ID для интерфейса | `#001` |
| `model_run_id` | Запуск конкретной модели | `MR-01K0...` |
| `evidence_id` | Адресуемое доказательство | `EV-01K0...` |
| `review_id` | Врачебная проверка | `REV-01K0...` |
| `event_id` | Событие audit trail | `EVT-01K0...` |

Текущие внутренние IDs вида `RBC_0001` и `WBC_0001` сохраняются в
`source_cell_ids`, но не используются как глобальные идентификаторы frontend.

`case_id` не должен быть timestamp-именем папки запуска. Повторный анализ того
же случая создаёт новый `analysis_run_id` и новую ревизию того же `case_id`.

## 4. Корневая структура

Ниже показана концептуальная структура. Формальный набор обязательных полей
фиксируется JSON Schema и Pydantic-моделью той же версии.

```json
{
  "schema_version": "1.0.0",
  "case_id": "CASE-2026-000001",
  "sample_id": "LAB-2026-00122",
  "patient_pseudonym": "PT-2D7A",
  "tenant_id": "ORG-DEMO",
  "created_at_utc": "2026-07-22T10:00:00Z",
  "updated_at_utc": "2026-07-22T10:02:30Z",
  "lifecycle_state": "ready_for_human_review",

  "revision": {
    "revision_id": "CBR-01K0EXAMPLE",
    "revision_number": 1,
    "previous_revision_id": null,
    "previous_revision_sha256": null,
    "bundle_content_sha256": "..."
  },

  "sample": {},
  "inputs": [],
  "clinical_context": {},
  "source_reports": {},
  "model_runs": [],
  "detections": [],
  "cells_analysis": [],
  "supervisor_summary": {},
  "consensus_summary": {},
  "quality_summary": {},
  "evidence": [],
  "agent_opinions": [],
  "human_reviews": [],
  "audit_log": [],
  "limitations": []
}
```

Пустые массивы допустимы только для данных, которые появляются на следующих
этапах жизненного цикла, например `agent_opinions` до запуска консилиума.
Отсутствующие ML-доказательства нельзя маскировать пустым массивом после
статуса `inference_completed`: это ошибка контракта или явная техническая
ошибка в `quality_summary`.

## 5. Входные данные и ArtifactRef

Бинарные файлы не встраиваются в JSON. Case Bundle хранит проверяемые ссылки
на HemoVault.

```json
{
  "artifact_id": "ART-01K0EXAMPLE",
  "kind": "source_smear",
  "uri": "hemovault://ORG-DEMO/cases/CASE-2026-000001/revisions/1/input/smear.jpg",
  "sha256": "64-hex-symbols",
  "media_type": "image/jpeg",
  "byte_size": 1827364,
  "width_px": 1920,
  "height_px": 1080,
  "created_at_utc": "2026-07-22T10:00:00Z"
}
```

Правила `ArtifactRef`:

- `sha256` обязателен для каждого файла;
- URI не содержит пароли, access tokens или временные signed query params;
- абсолютный локальный Windows path не является каноническим URI;
- локальный путь может находиться только в runtime-метаданных, не
  экспортируемых наружу;
- исходник, annotated image, каждый crop и каждый source report являются
  отдельными артефактами;
- HemoVault при чтении проверяет SHA-256;
- замена содержимого по существующему URI запрещена.

Для локального research-режима допустим URI вида
`hemovault+file://...`, если root хранилища контролируется конфигурацией и
проверяется защита от path traversal.

## 6. Sample и clinical context

`sample` содержит лабораторные, но не диагностические метаданные:

- `microscope_id`;
- `operator_id` или псевдоним оператора;
- тип и дата получения образца;
- метод окраски, если известен;
- увеличение/объектив, если известны;
- лабораторный site;
- технические примечания.

`clinical_context.cbc` может содержать:

- `hb`;
- `mcv`;
- `mch`;
- `wbc`;
- `plt`;
- единицы измерения;
- время измерения;
- источник/LIS reference;
- признак отсутствия значения.

Нельзя превращать `null` в ноль. Значение без единицы измерения и provenance
не должно использоваться History Agent как надёжный факт.

## 7. Source reports и model runs

`source_reports` связывает Case Bundle с неизменяемыми ML-артефактами:

```json
{
  "pytorch_brain": {
    "analysis_run_id": "RUN-PT-...",
    "artifact": {"artifact_id": "ART-...", "sha256": "..."}
  },
  "keras_brain": {
    "analysis_run_id": "RUN-KERAS-...",
    "artifact": {"artifact_id": "ART-...", "sha256": "..."}
  },
  "twin_brain_consensus": {
    "analysis_run_id": "RUN-TB-...",
    "artifact": {"artifact_id": "ART-...", "sha256": "..."},
    "analysis_fingerprint_sha256": "..."
  }
}
```

Каждая запись `model_runs[]` содержит минимум:

- `model_run_id`;
- `model_id`;
- номер модели;
- `brain_id`;
- framework и version;
- checkpoint SHA-256;
- Model Registry SHA-256;
- preprocessing contract/version;
- input size;
- class mapping;
- применённые thresholds;
- device/runtime;
- start/end timestamps;
- состояние `completed`, `failed` или `unavailable`;
- ссылку на исходный brain report.

Все 14 зарегистрированных моделей должны быть представлены в полном
Twin Brain запуске. Отсутствующая модель не удаляется из списка: её состояние
фиксируется явно.

## 8. Detections, cells и Evidence Chain

`detections[]` хранит исходные детекции каждого Brain и связь с канонической
клеткой:

- `detection_id`;
- `cell_id`;
- `model_run_id`;
- YOLO class и confidence;
- исходный bbox;
- clipped bbox;
- результат parity matching и IoU;
- routing source;
- технические предупреждения.

`cells_analysis[]` хранит:

- глобальные `cell_id` и `display_id`;
- `source_cell_ids`;
- canonical type;
- canonical bbox;
- crop `ArtifactRef`;
- crop SHA-256;
- все релевантные predictions;
- per-brain decisions;
- fused cell status;
- disagreement codes;
- evidence IDs.

Одна нормализованная prediction содержит:

```json
{
  "prediction_id": "PRED-01K0EXAMPLE",
  "model_run_id": "MR-01K0EXAMPLE",
  "task": "leukemia_all_like",
  "probabilities": {
    "all": 0.72,
    "hem": 0.28
  },
  "positive_class": "all",
  "applied_threshold": 0.5,
  "threshold_operator": ">=",
  "threshold_triggered": true,
  "raw_output_preserved": true
}
```

Для platelet autoencoders сохраняются отдельно:

- reconstruction MSE;
- собственный threshold соответствующей модели;
- оператор сравнения;
- binary outlier decision.

Raw MSE PyTorch и Keras нельзя напрямую усреднять или интерпретировать как
вероятность патологии.

Каждая причина в summary должна ссылаться на `evidence_id`. Evidence связывает:

```text
вывод → fusion rule → prediction → model run → crop → bbox → исходный мазок
```

Если ссылка оборвана, вывод нельзя показывать как надёжно подтверждённый.

## 9. Supervisor, consensus и quality

`supervisor_summary` содержит оба предварительных Brain Supervisor результата.
Они маркируются как provisional и не являются финальным статусом продукта.

`consensus_summary` содержит проекцию только из Twin Brain Report:

- `status`: `Green`, `Yellow`, `Red` или `NoResult`;
- `decision_quality`;
- `technical_agreement`;
- `manual_review_required`;
- причины статуса;
- WBC formula и её знаменатель;
- module consensus;
- detector reconciliation;
- disagreement codes;
- `immutable_by_llm: true`;
- `probabilities_averaged: false`.

`quality_summary` содержит:

- читаемость исходного изображения;
- валидность/границы bbox;
- пустые и обрезанные кропы;
- число клеток каждого типа;
- adequacy gates;
- detector parity coverage и mean IoU;
- ошибки отдельных моделей;
- технические ограничения;
- рекомендацию повторить снимок, если материала недостаточно.

`Green` означает только, что настроенные модельные правила не сработали при
полном согласованном запуске. Он не исключает заболевание.

## 10. Agent opinions

`agent_opinions[]` создаются только после формирования валидного Case Bundle.
Запись содержит:

- `agent_run_id`;
- тип и версию агента;
- LLM provider/model, если применимо;
- версию system prompt/policy;
- входную redacted projection и её SHA-256;
- структурированные claims;
- evidence IDs для каждого claim;
- citations внутренних протоколов;
- ограничения;
- safety validation result;
- timestamps и состояние выполнения.

Агент не может:

- менять consensus status;
- менять model score или threshold;
- создавать отсутствующий факт;
- подписывать human review;
- автоматически отправлять запись в Golden Dataset.

Свободный текст без evidence IDs не считается валидным заключением агента.

## 11. Human reviews и Active Learning

Human review всегда является отдельной записью и не перезаписывает модельный
результат.

Минимальные поля:

- `review_id`;
- reviewer ID, роль и organization;
- объект review: case, cell, prediction или alert;
- решение из утверждённого словаря;
- исходное model decision;
- исправленная метка, если есть;
- reason code;
- комментарий;
- reviewed evidence IDs;
- timestamp;
- электронная подпись/attestation metadata;
- adjudication state.

Допустимый безопасный маршрут Active Learning:

```text
human correction
    → senior adjudication
    → consent/licence check
    → de-identification check
    → versioned Golden Dataset candidate
    → independent validation
    → controlled model release
```

Одиночный клик врача никогда не запускает автоматическое переобучение
production-модели.

## 12. Audit log

`audit_log[]` — append-only журнал событий. Событие содержит:

- `event_id`;
- `occurred_at_utc`;
- actor type и actor ID;
- action;
- target type/ID;
- correlation/request ID;
- основание изменения;
- hash предыдущего события;
- безопасные metadata без secrets;
- результат `success` или `failure`.

Запрещено редактировать или удалять прошлое событие. Исправление оформляется
новым compensating event. Просмотр чувствительного кейса также является
аудируемым событием.

Для production БД audit log хранится отдельно от удобной проекции внутри Case
Bundle. Массив в Bundle является подписанным snapshot или набором ссылок на
канонические audit events.

## 13. Неизменяемые ревизии

Case Bundle никогда не изменяется «на месте».

Любое значимое дополнение создаёт новую ревизию:

- поступил CBC;
- завершён Twin Brain;
- добавлено agent opinion;
- врач выполнил review;
- старший специалист adjudicated correction;
- создана запись Active Learning;
- добавлен новый артефакт.

Правила:

1. `revision_number` увеличивается строго на один.
2. `previous_revision_id` и `previous_revision_sha256` связывают цепочку.
3. Старый JSON и все его артефакты остаются доступными по политике хранения.
4. `bundle_content_sha256` считается по каноническому JSON без самого поля
   `bundle_content_sha256` и без runtime-only путей.
5. Время хранится в UTC в RFC 3339.
6. Изменение ML-результата требует нового `analysis_run_id`, а не исправления
   старого результата.
7. Удаление по retention/privacy policy создаёт tombstone/audit event; история
   факта удаления сохраняется в разрешённой политикой форме.

Schema version и revision number — разные понятия. Новая ревизия данных обычно
остаётся в `schema_version: 1.0.0`. Несовместимое изменение структуры требует
новой major schema version и мигратора.

## 14. Lifecycle

Рекомендуемые состояния:

```text
created
  → input_validated
  → queued
  → inference_running
  → inference_completed
  → consensus_completed
  → agents_completed
  → ready_for_human_review
  → human_review_completed
  → closed
```

Отдельные состояния ошибок:

- `input_rejected`;
- `inference_failed`;
- `consensus_no_result`;
- `insufficient_material`;
- `cancelled`.

Переход состояния создаёт новую ревизию и audit event. `Red` нельзя закрыть
автоматически без предусмотренного workflow и human review.

## 15. Privacy и безопасность

Canonical Case Bundle хранит только `patient_pseudonym`, а не ФИО, адрес,
телефон, номер документа или другие прямые идентификаторы. Таблица соответствия
псевдонима пациенту, если она необходима лаборатории, находится в отдельном
защищённом контуре и не экспортируется вместе с Bundle.

Минимальные требования HemoVault:

- tenant isolation;
- role-based access control и least privilege;
- шифрование in transit и at rest;
- управление ключами вне данных;
- журналирование чтения, экспорта и изменения;
- резервное копирование и проверка восстановления;
- retention/deletion policy;
- запрет secrets и access tokens внутри JSON;
- антивирусная и MIME-проверка uploads;
- защита от path traversal;
- лимиты размера и decompression bombs;
- отдельное разрешение на экспорт данных внешнему LLM provider.

LLM получает не весь Bundle по умолчанию, а минимальную redacted projection.
Исходные изображения и PII не отправляются внешнему провайдеру без
утверждённой политики, договора и разрешения.

Research-артефакты не должны смешиваться с production patient data.

## 16. Обязательные инварианты

Валидатор Case Bundle обязан проверять:

- один `case_id` во всех ревизиях цепочки;
- уникальность всех IDs;
- совпадение input SHA во всех source reports;
- валидность размеров и bbox;
- совпадение crop SHA с артефактом;
- существование каждой ссылки `cell_id`, `model_run_id` и `evidence_id`;
- наличие score, threshold и model identity для каждого решения;
- присутствие всех 14 model runs или явного состояния ошибки;
- точное соответствие consensus projection исходному Twin Brain Report;
- правило «любой валидный brain Red → consensus Red»;
- `probabilities_averaged == false`;
- `immutable_by_llm == true`;
- отсутствие прямого изменения model output врачом или агентом;
- append-only цепочку revisions/audit events;
- корректные timestamps и SHA-256;
- отсутствие `NaN`, `Infinity` и секретов;
- детерминированный JSON round trip.

## 17. Рекомендуемая раскладка HemoVault

Схема ниже остаётся **целевой**. Текущая реализация хранит исходный
загруженный кадр по `tenants/{tenant_id}/cases/{case_id}/artifacts/input/...`,
а опубликованные bundle и его артефакты по
`tenants/{tenant_id}/cases/{case_id}/revisions/{revision:04d}/...`.
`manifest.json` с указателем на последнюю ревизию пока не реализован.
Старые объекты `cases/{case_id}/...` требуют аудируемой миграции перед purge;
см. [аудит 2.0](../hemoscan_2_0/MEGA_AUDIT.md).

```text
hemovault/
└─ tenants/
   └─ ORG-DEMO/
      └─ cases/
         └─ CASE-2026-000001/
            ├─ manifest.json
            ├─ revisions/
            │  ├─ 000001/
            │  │  ├─ case_bundle.json
            │  │  └─ case_bundle.sha256
            │  └─ 000002/
            │     ├─ case_bundle.json
            │     └─ case_bundle.sha256
            └─ artifacts/
               ├─ input/
               ├─ crops/
               ├─ annotated/
               ├─ brain_reports/
               ├─ consensus/
               └─ rendered_reports/
```

`manifest.json` содержит только указатель на последнюю ревизию и hashes. Он не
заменяет сами неизменяемые ревизии.

## 18. CLI

Сборка первой immutable-ревизии и полная проверка уже реализованы. Команды
изменения существующего кейса и добавления human review пока остаются
планируемым backend-интерфейсом.

Создание первой ревизии из Twin Brain Report:

```powershell
python scripts\build_case_bundle.py `
  --twin-report "reports\twin_brain\run_...\twin_brain_report.json" `
  --case-id "CASE-2026-000001" `
  --sample-id "LAB-2026-00122" `
  --patient-pseudonym "PT-2D7A" `
  --tenant-id "ORG-DEMO" `
  --microscope-id "MIC-01" `
  --output-root "reports\case_bundles"
```

Проверка Bundle и всех доступных artifacts:

```powershell
python scripts\validate_case_bundle.py `
  "reports\case_bundles\CASE-2026-000001\revision_0001\case_bundle.json"
```

Проверка актуальности versioned JSON Schema:

```powershell
python scripts\build_case_bundle_schema.py --check
```

Следующие команды являются планируемыми и ещё не реализованы. Создание новой
immutable-ревизии с CBC:

```powershell
python scripts\revise_case_bundle.py `
  --previous "reports\case_bundles\CASE-2026-000001\revisions\000001\case_bundle.json" `
  --cbc-json "imports\LAB-2026-00122_cbc.json" `
  --actor-id "USR-00042" `
  --reason "cbc_attached"
```

Добавление human review должно происходить через backend/API или отдельную
команду, которая создаёт новую ревизию:

```powershell
python scripts\append_human_review.py `
  --case-id "CASE-2026-000001" `
  --review-json "imports\review_REV-01K0.json" `
  --expected-revision 2
```

Для всех mutating-команд обязателен optimistic concurrency check по ожидаемой
revision и previous SHA-256.

## 19. Правила эволюции

- `1.x` добавляет только обратно совместимые optional поля или enum values с
  явным capability negotiation.
- Удаление/переименование поля или изменение его смысла требует `2.0.0`.
- Producer записывает точную schema version.
- Consumer отклоняет неизвестную major version.
- Миграция создаёт новую ревизию и сохраняет исходную.
- Пример полного Case Bundle должен валидироваться тем же кодом, что production
  данные.

## 20. Граница раннего продукта

Case Bundle v1 поддерживает research/decision-support workflow. Он не:

- является диагнозом;
- превращает модельные сигналы в подтверждённую болезнь;
- разрешает LLM менять deterministic consensus;
- делает Twin Brain клинически независимым подтверждением;
- автоматически помещает врачебную коррекцию в training dataset;
- заменяет политику безопасности, клиническую валидацию и регуляторную работу.

Финальная интерпретация и решение остаются за квалифицированным специалистом.
