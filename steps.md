Ниже — реалистичная дорожная карта превращения HemoScan из обученных моделей в настоящий стартап-продукт. Правильная стратегия — не пытаться сразу выпустить «ИИ, который диагностирует лейкоз», а пройти путь:

```text
Research MVP
   → пилотная лабораторная платформа
   → система поддержки решения врача
   → клинически валидированный продукт
```

Поскольку HemoScan анализирует медицинские изображения и формирует пациент-специфические сигналы, его клиническое применение может подпадать под регулирование медицинского ПО; конкретный путь зависит от страны и заявленного intended use. Например, FDA прямо относит анализ медицинских изображений к функциям, которые могут считаться device software. [FDA: Clinical Decision Support](https://www.fda.gov/medical-devices/digital-health-center-excellence/step-6-software-function-intended-provide-clinical-decision-support) Поэтому в начале продукт позиционируется как research / decision-support система с обязательным врачебным контролем, а не как автономный диагност.  

# Конечная цель

**HemoScan LabOS** — защищённая лабораторная платформа, которая:

1. Принимает фото мазка крови и данные ОАК.
2. Запускает 14 обученных AI-моделей.
3. Формирует полный доказательный отчёт по каждой клетке.
4. Сверяет Keras- и PyTorch-стеки.
5. Запускает LLM-консилиум агентов после Supervisor.
6. Создаёт понятный рабочий кейс для лаборанта и врача.
7. Позволяет врачу подтвердить или исправить выводы.
8. Собирает исправления в golden dataset.
9. Контролирует качество работы всей лаборатории.

Итоговая архитектура:

```text
Микроскоп / ручная загрузка / ЛИС
              ↓
      Ingestion + HemoVault
              ↓
    14 моделей HemoScan
  PyTorch №0–6 + Keras №8–14
              ↓
  Supervisor + Consensus Engine
              ↓
       Canonical Case Bundle
              ↓
     Case Orchestrator LLM
              ↓
      Виртуальный консилиум
              ↓
 Safety Validator + Report Agent
              ↓
 HemoScan Command Center для врача
              ↓
 Ручное подтверждение / исправление
              ↓
 Golden Dataset + Active Learning
```

---

# Этап 0. Определить, что именно продаёт HemoScan

Это первый и очень важный шаг. До backend и frontend нужно определить продуктовую границу.

Необходимо выбрать стартовый сценарий.

Я рекомендую начать с такого:

> **HemoScan — система AI-поддержки морфологического анализа мазка крови для лабораторного специалиста. Она автоматически выделяет клетки, показывает модельные сигналы, формирует доказательный отчёт и требует ручного подтверждения врачом.**

На раннем этапе не надо обещать:

- «диагностирует лейкоз»;
- «ставит диагноз анемии»;
- «заменяет врача»;
- «самостоятельно назначает дальнейшие действия».

Нужно обещать:

- ускоряет просмотр мазка;
- выделяет подозрительные клетки;
- строит WBC formula;
- показывает evidence chain;
- помогает сортировать случаи;
- улучшает контроль качества;
- создаёт отчёт для ручной проверки.

## Что нужно определить документально

Создать файл `docs/product/intended_use.md`.

В нём зафиксировать:

- кто пользователь: лаборант, гематолог, заведующий;
- для каких образцов работает система;
- какие входные данные обязательны;
- какие результаты система выдаёт;
- что она не делает;
- когда требуется ручная проверка;
- какие статусы могут быть автоматически сформированы;
- что считается критическим случаем;
- что является исследовательской функцией, а что — клинической.

Это станет главным документом для архитектуры, интерфейса, тестов, маркетинга и будущей регуляторной стратегии.

---

# Этап 1. Зафиксировать и укрепить ML-ядро

У тебя уже есть 14 обученных моделей. Теперь нужно превратить их из набора checkpoint-файлов в воспроизводимую платформу.

## 1.1. Создать Model Registry

Для каждой модели надо хранить:

```text
model_id
framework
version
checkpoint_hash
training_dataset
dataset_version
classes
input_size
thresholds
metrics
training_date
author
deployment_status
```

Пример:

```json
{
  "model_id": "keras_12_leukemia_densenet121",
  "clinical_role": "ALL-like WBC triage",
  "framework": "tensorflow_keras",
  "version": "1.0.0",
  "checkpoint_sha256": "...",
  "input_size": [224, 224],
  "classes": ["all", "hem"],
  "red_threshold": 0.5,
  "validation_macro_f1": 0.97,
  "deployment_status": "pilot"
}
```

Зачем это нужно: через полгода врач спросит, какой именно моделью был создан отчёт. Ты должен суметь ответить точно.

## 1.2. Разделить модели по назначению

### Production stack

Один стек выбирается главным для продукта. Например:

```text
Keras stack = основной production inference
PyTorch stack = shadow validation / fallback
```

или наоборот.

Не обязательно в первый день запускать все 14 моделей на каждом кейсе. Это дорого и замедляет работу.

### Shadow stack

Второй стек запускается:

- на критических случаях;
- на случайной части обычных кейсов;
- на кейсах с низкой уверенностью;
- во время валидации новой версии модели;
- при разметке golden dataset.

Так появляется `Twin Brain Consensus`.

## 1.3. Валидация моделей

До пилота необходимо сделать честную валидацию.

Для каждой модели нужны:

- train / validation / test split без утечек;
- patient-wise или source-wise разбиение, если возможно;
- проверка дублей;
- confusion matrix;
- precision;
- recall;
- macro-F1;
- sensitivity;
- specificity;
- ROC-AUC, где применимо;
- calibration curve;
- анализ ошибок;
- список false positives;
- список false negatives;
- анализ качества на разных типах изображений.

Особенно важно для ИИ №4 / №12 по ALL-like сигналу: нельзя смотреть только на accuracy. Нужны false negatives и false positives, потому что это рискованный сценарий.

## 1.4. Создать Test Suite для inference

Должны быть автоматические тесты:

```text
- изображение читается;
- bbox не выходит за границы;
- пустой crop не ломает pipeline;
- все классы корректно маппятся;
- probability лежит в [0, 1];
- MSE threshold применяется правильно;
- Red не может быть снят LLM;
- отчёт содержит все обязательные поля;
- модельная версия записывается в JSON;
- повторный запуск на том же изображении воспроизводим.
```

---

# Этап 2. Создать Canonical Case Bundle

Это самый важный backend-контракт во всём продукте.

Сегодня у тебя есть отчёты и JSON. Теперь нужно сделать один единый формат данных, который будут понимать:

- модели;
- Supervisor;
- Keras pipeline;
- PyTorch pipeline;
- frontend;
- LLM-агенты;
- база данных;
- HemoVault;
- Active Learning;
- аудит.

Назовём его `Case Bundle`.

```text
Case Bundle = цифровой паспорт одного лабораторного случая
```

## Состав Case Bundle

```json
{
  "case_id": "CASE-2026-000001",
  "sample_id": "LAB-2026-00122",
  "patient_pseudonym": "PT-2D7A",
  "created_at": "2026-07-22T10:00:00Z",

  "input": {
    "image_path": "...",
    "image_sha256": "...",
    "width_px": 1920,
    "height_px": 1080,
    "microscope_id": "MIC-01"
  },

  "clinical_context": {
    "cbc": {
      "hb": null,
      "mcv": null,
      "mch": null,
      "wbc": null,
      "plt": null
    }
  },

  "model_runs": [],
  "detections": [],
  "cells_analysis": [],
  "supervisor_summary": {},
  "consensus_summary": {},
  "quality_summary": {},
  "agent_opinions": [],
  "human_reviews": [],
  "audit_log": []
}
```

## Что обязательно должно попасть в Case Bundle

- полный исходный снимок;
- хэш изображения;
- глобальные ID клеток;
- bbox;
- YOLO confidence;
- кропы;
- score всех релевантных моделей;
- пороги;
- модельные версии;
- итог Supervisor;
- WBC formula;
- MSE тромбоцитов;
- причины Red/Yellow/Green;
- технические предупреждения;
- разница между Keras и PyTorch;
- врачебные исправления;
- история событий.

---

# Этап 3. Backend и API

Поскольку модели уже написаны на Python, логично оставить Python основой backend.

## Рекомендуемая архитектура

```text
Frontend
    ↓ HTTPS API
Backend API
    ↓
PostgreSQL + Object Storage
    ↓
Task Queue
    ↓
GPU Inference Workers
    ↓
Supervisor / Agent Workers
```

## Компоненты backend

### 1. API Server

Отвечает за:

- аутентификацию;
- загрузку изображения;
- создание кейса;
- получение статуса;
- просмотр отчёта;
- запуск анализа;
- выдачу результатов frontend;
- врачебные комментарии;
- список задач;
- поиск по кейсам.

Для Python-проекта естественный вариант — FastAPI.

### 2. GPU Inference Worker

Отдельный сервис, который:

- получает задачу из очереди;
- загружает нужные модели;
- обрабатывает изображение;
- запускает YOLO;
- создаёт кропы;
- запускает классификаторы;
- вызывает Supervisor;
- сохраняет Case Bundle.

Он не должен быть частью web-сервера: иначе одна тяжёлая модельная задача может положить весь интерфейс.

### 3. Task Queue

Нужна очередь задач:

```text
Загрузка мазка
    ↓
Статус: queued
    ↓
Статус: processing
    ↓
Статус: model inference complete
    ↓
Статус: supervisor complete
    ↓
Статус: agent review complete
    ↓
Статус: ready for human review
```

Это нужно для одновременной обработки десятков образцов.

### 4. PostgreSQL

Хранит структурированные данные:

- users;
- organizations;
- patients/pseudonyms;
- cases;
- model runs;
- detections;
- cell predictions;
- human reviews;
- workflows;
- alerts;
- audit logs;
- agent runs;
- feedback labels.

### 5. Object Storage

Изображения и кропы не надо хранить прямо в PostgreSQL.

Отдельно хранятся:

- исходные мазки;
- annotated images;
- crops;
- PDF/HTML/JSON отчёты;
- модели;
- датасеты;
- golden dataset;
- экспортированные кейсы.

Для MVP можно использовать MinIO локально или S3-совместимое хранилище в облаке.

### 6. Redis / Queue Broker

Используется для:

- очереди inference;
- кэша;
- статусов задач;
- WebSocket обновлений;
- rate limiting;
- фоновых задач.

---

# Этап 4. База данных и HemoVault

HemoVault — это не просто папка с файлами. Это защищённое хранилище лабораторных кейсов.

## Основные таблицы

```text
organizations
users
roles
patients
samples
cases
source_images
model_registry
model_runs
detections
cell_predictions
supervisor_reports
consensus_reports
agent_runs
agent_opinions
clinical_context
workflows
alerts
tasks
human_reviews
feedback_labels
datasets
dataset_versions
audit_logs
```

## Роли пользователей

| Роль | Права |
|---|---|
| Лаборант | Загружает мазок, видит свои кейсы, отмечает качество |
| Врач-гематолог | Смотрит все evidence, подтверждает/отклоняет сигналы |
| Заведующий лабораторией | Видит Lab Radar, workflow, качество и статистику |
| ML Engineer | Видит обезличенные технические данные и model metrics |
| Admin | Управляет пользователями, доступами, интеграциями |
| Auditor | Читает audit log, но не меняет медицинские данные |

## Безопасность

Минимально нужны:

- HTTPS;
- пароли только в виде hash;
- MFA для врачей и админов;
- role-based access control;
- organization / tenant isolation;
- encrypted storage;
- encrypted backups;
- audit log;
- pseudonymization;
- запрет отправки PII во внешнюю LLM по умолчанию;
- резервное копирование;
- механизм удаления/архивации данных по политике организации.

---

# Этап 5. Frontend — HemoScan Command Center

Frontend должен быть не просто «загрузить картинку — получить текст».

Он должен стать рабочим местом лаборатории.

## Основные страницы

### 1. Dashboard

Показывает:

- очередь новых кейсов;
- число Green / Yellow / Red;
- критические кейсы;
- кейсы, ожидающие врача;
- качество снимков за смену;
- статус GPU workers;
- последние подтверждения врача.

### 2. New Analysis

Пользователь:

- загружает изображение;
- выбирает образец;
- может добавить ОАК;
- указывает источник изображения;
- запускает анализ;
- видит прогресс.

### 3. Case View

Это главный экран одного пациента/образца.

Обязательные блоки:

- статус Green / Yellow / Red;
- причины;
- общий мазок с глобальными ID;
- статистика RBC/WBC/Platelets;
- WBC formula;
- анемический сигнал;
- platelet MSE;
- consensus Keras/PyTorch;
- качество образца;
- медицинские ограничения;
- подробная таблица всех клеток;
- history/timeline;
- решения врачей;
- audit trail.

### 4. Evidence Chain

Это ваш текущий детальный отчёт, встроенный в продукт.

Нельзя потерять:

- ID клетки;
- crop;
- YOLO type;
- YOLO confidence;
- bbox;
- `P(sickle)`;
- `P(oval)`;
- `P(Anemic)`;
- `P(ALL-like)`;
- `P(HEM-like)`;
- WBC formula class;
- Platelet MSE;
- threshold;
- final cell status;
- alert flags;
- модельную версию;
- position on smear.

### 5. Panic Room

Открывается автоматически для Red-case.

Содержит:

- список самых подозрительных WBC;
- сортировку по ALL-like probability;
- карту клеток на мазке;
- согласие двух стеков;
- качество образца;
- чек-лист врача;
- обязательное решение;
- журнал эскалации.

### 6. Ask Your Smear

Безопасный чат по конкретному Case Bundle.

### 7. Time Machine

Показывает:

- прошлые мазки;
- историю ОАК;
- динамику model signals;
- изменения WBC formula;
- прошлые врачебные решения.

### 8. Lab Radar

Панель заведующего лабораторией:

- качество снимков;
- читаемость кропов;
- confidence YOLO;
- model disagreement;
- показатели по микроскопам;
- показатели по сменам;
- очередь тревог;
- время подтверждения кейсов.

### 9. Active Learning Queue

Список кейсов, где:

- модель не уверена;
- два стека не согласны;
- врач исправил предсказание;
- изображение плохого качества;
- обнаружен новый тип артефакта.

---

# Этап 6. Виртуальный консилиум и LLM-оркестратор

LLM-агенты добавляются **только после того**, как стабильно работают:

- модели;
- Supervisor;
- Case Bundle;
- API;
- detailed report;
- аудит;
- пользовательские роли.

Иначе LLM будет просто красиво говорить о нестабильных данных.

## Правильный порядок агентов

```text
Supervisor
    ↓
Consensus Engine
    ↓
Case Orchestrator
    ↓
Specialist Agents
    ↓
Safety Agent
    ↓
Report Agent
```

## Case Orchestrator

Он читает Case Bundle и строит план.

Например:

```json
{
  "case_id": "CASE-001",
  "plan": {
    "run_quality_agent": true,
    "run_rbc_agent": true,
    "run_wbc_agent": false,
    "run_platelet_agent": true,
    "run_history_agent": true,
    "run_protocol_agent": true,
    "requires_safety_validation": true
  }
}
```

## Агенты

### Image Quality Agent

Проверяет:

- достаточно ли клеток;
- читаемы ли кропы;
- есть ли размытие;
- возможна ли интерпретация;
- нужен ли повторный снимок.

### RBC Agent

Работает с:

- серпами;
- овалами;
- анемическим паттерном;
- достаточностью RBC;
- consensus между стеками.

### WBC / Blast Agent

Работает с:

- ALL-like signal;
- blast-gate;
- WBC formula;
- low confidence cells;
- достаточностью WBC.

### Platelet Agent

Работает с:

- количеством тромбоцитов;
- плотностью;
- MSE;
- outlier-кандидатами;
- ограничениями.

### History Agent

Сравнивает:

- текущий кейс;
- предыдущие мазки;
- ОАК;
- прошлые врачебные решения.

### Protocol / RAG Agent

Ищет только в утверждённой базе HemoVault:

- SOP;
- лабораторных регламентах;
- внутренних чек-листах;
- разрешённых руководствах.

### Safety Agent

Проверяет, что:

- нет диагноза вместо модельного сигнала;
- есть evidence;
- учтены ограничения;
- не скрыт Red;
- не придуманы цифры;
- все утверждения соответствуют JSON.

### Report Agent

Собирает два отчёта:

- короткий для лаборанта;
- подробный для врача.

---

# Этап 7. Правила для LLM

LLM не должна иметь свободный доступ ко всему подряд.

Каждому агенту выдаются ограниченные tools.

Пример:

```text
RBC Agent может:
- get_rbc_statistics()
- get_top_oval_cells()
- get_top_sickle_cells()
- get_anemia_patches()
- get_consensus_results()

RBC Agent не может:
- менять thresholds;
- менять Red/Yellow/Green;
- назначать лечение;
- читать персональные данные;
- удалять кейсы.
```

## Все LLM-ответы должны быть структурированными

Не просто текст:

```text
"Есть подозрение на анемию"
```

А JSON:

```json
{
  "agent": "rbc_specialist",
  "finding": "MODELLED_RBC_MORPHOLOGY_PATTERN",
  "severity": "yellow",
  "confidence": "limited",
  "evidence": [
    {
      "metric": "oval_candidate_percent",
      "value": 14.2,
      "source": "supervisor_summary.rbc_shape"
    }
  ],
  "limitations": [
    "No confirmed clinical diagnosis",
    "Manual microscopy required"
  ],
  "recommended_human_review": [
    "Review top 12 oval candidates"
  ]
}
```

Так LLM будет объяснимать данные, а не выдумывать медицинский текст.

---

# Этап 8. Интеграции

## Сначала: простые интеграции

Для MVP:
 
- ручная загрузка изображения;
- загрузка CSV ОАК;
- watch-folder цифрового микроскопа;
- импорт прошлых кейсов через CSV;
- экспорт HTML/PDF/JSON.

## Затем: лабораторные интеграции

После пилота:

- ЛИС / ЛИМС;
- HL7/FHIR, если это требуется конкретным партнёром;
- API цифрового микроскопа;
- корпоративное SSO;
- уведомления в email/Teams;
- защищённые внутренние хранилища;
- интеграция с электронным документооборотом.

Не надо начинать с интеграции во все ЛИС мира. Начни с одного пилотного партнёра и одного реального процесса.

---

# Этап 9. Active Learning и улучшение моделей

Это будет один из главных долгосрочных активов стартапа.

## Как работает цикл

```text
Модель сделала предсказание
      ↓
Врач подтвердил или исправил клетку
      ↓
Исправление попало в review queue
      ↓
Старший эксперт проверил разметку
      ↓
Разметка вошла в Golden Dataset
      ↓
Создана новая версия датасета
      ↓
Модель переобучена и протестирована
      ↓
Новая версия проходит shadow mode
      ↓
Только потом попадает в production
```

Никогда не делай:

```text
Врач нажал "не бласт"
      ↓
Модель мгновенно переобучилась
```

Это опасно, нерепродуцируемо и разрушает контроль качества.

Для AI-медицинских систем особенно важны формальные процессы управления изменениями, валидация и документирование обновлений модели; эти принципы отражены и в руководстве IMDRF по Good Machine Learning Practice. [IMDRF GMLP, 2025](https://www.imdrf.org/documents/good-machine-learning-practice-medical-device-development-guiding-principles)

---

# Этап 10. Пилот в реальной лаборатории

Когда core-продукт готов, не нужно сразу искать 100 клиентов.

Нужен один сильный пилотный партнёр.

## Как выбрать пилот

Ищи лабораторию, где есть:

- цифровой микроскоп или поток изображений;
- врач-гематолог, готовый участвовать;
- возможность работать на обезличенных данных;
- понятная боль: много ручной работы, очереди, контроль качества;
- готовность давать обратную связь;
- один ответственный клинический champion.

## Что пилотировать сначала

Я бы выбрал один из двух сценариев.

### Сценарий A: AI-assisted smear review

Система:

- выделяет клетки;
- строит detailed report;
- сортирует подозрительные случаи;
- показывает evidence;
- собирает подтверждения врача.

### Сценарий B: Laboratory Quality Radar

Система:

- не делает сильных медицинских заявлений;
- следит за фокусом, окраской, читаемостью;
- показывает ошибки оборудования;
- контролирует качество workflow.

Второй сценарий легче пилотировать и продавать, потому что он меньше связан с прямым диагнозом.

## Метрики пилота

Нужно измерять не только F1 модели.

Измеряй:

- время от загрузки до отчёта;
- время ручной проверки;
- долю кейсов, где HemoScan помог заметить сигнал;
- долю false positives;
- долю пропущенных значимых сигналов;
- согласие врача и системы;
- согласие PyTorch/Keras;
- число некачественных снимков;
- время закрытия Red-case;
- удовлетворённость лаборантов;
- долю кейсов, ушедших в Active Learning Queue.

---

# Этап 11. Команда стартапа

На старте не нужна огромная команда, но нужны разные компетенции.

| Роль | Зачем нужна |
|---|---|
| Founder / Product Lead | Видение, клиенты, приоритеты, пилот |
| ML Engineer | Модели, валидация, мониторинг, retraining |
| Backend Engineer | API, очередь, БД, storage, security |
| Frontend Engineer | Command Center, Evidence Chain, UX врача |
| Clinical Advisor | Проверка сценариев, терминов, требований |
| Lab Partner / Hematologist | Реальная обратная связь и разметка |
| DevOps / Security | Docker, GPU, backup, monitoring, доступы |
| QA / Regulatory Consultant | Когда продукт движется к клиническому использованию |

На первых этапах один сильный Python/ML/backend инженер может закрывать несколько ролей, но клинического партнёра нельзя заменять LLM или общими знаниями.

---

# Этап 12. Какой стек использовать

Практичная стартовая архитектура:

```text
Frontend:
- React / Next.js
- TypeScript
- Tailwind CSS
- компонентный UI
- WebSocket для прогресса анализа

Backend:
- Python
- FastAPI
- Pydantic models для Case Bundle
- SQLAlchemy / migrations
- REST API

AI:
- PyTorch
- TensorFlow / Keras
- Ultralytics YOLO
- отдельные GPU inference workers

Data:
- PostgreSQL
- Redis
- MinIO / S3-compatible storage
- vector database только для Protocol/RAG позже

Infrastructure:
- Docker Compose для MVP
- Docker/Kubernetes или managed services для масштаба
- CI/CD
- monitoring
- error tracking
```

Для агентов сначала лучше не строить сложную «магическую» multi-agent платформу. Достаточно прозрачной state machine:

```text
Case Orchestrator
   → run Quality Agent
   → run RBC Agent
   → run WBC Agent if needed
   → run Platelet Agent if needed
   → run History Agent if available
   → run Safety Agent
   → run Report Agent
```

Это проще тестировать, объяснять и валидировать.

---

# Практический порядок работ

## Первые 4–6 недель

1. Зафиксировать intended use.
2. Выбрать production stack и shadow stack.
3. Создать Model Registry.
4. Сделать Canonical Case Bundle.
5. Унифицировать Keras/PyTorch JSON.
6. Улучшить тесты inference.
7. Сохранить detailed report как обязательный UI-контракт.
8. Подготовить 30–100 реальных или обезличенных тестовых кейсов.

## Следующие 4–8 недель

1. Поднять FastAPI backend.
2. Добавить PostgreSQL.
3. Добавить object storage.
4. Добавить GPU worker и task queue.
5. Создать API загрузки мазка.
6. Создать API статуса анализа.
7. Сохранять Case Bundle в БД.
8. Добавить пользователей и роли.
9. Сделать базовую dashboard-страницу.

## Следующие 4–8 недель

1. Сделать полноценный Case View.
2. Встроить Evidence Chain.
3. Добавить интерактивный annotated smear.
4. Сделать таблицу клеток.
5. Добавить фильтры RBC/WBC/Platelet/Alert.
6. Добавить Panic Room.
7. Добавить human review.
8. Добавить audit log.

## Затем

1. Добавить Twin Brain Consensus.
2. Добавить Quality Agent.
3. Добавить Case Orchestrator.
4. Добавить RBC/WBC/Platelet Agents.
5. Добавить Safety Agent.
6. Добавить Report Agent.
7. Добавить Protocol/RAG Agent.
8. Добавить Ask Your Smear.

## После первого пилота

1. Time Machine.
2. Интеграция ОАК/CBC.
3. Lab Radar.
4. Active Learning Queue.
5. Model monitoring.
6. Dataset versioning.
7. Controlled retraining.
8. Интеграция с ЛИС/ЛИМС.
9. Подготовка к клинической валидации.

---

# Самое важное правило запуска

Не строй сразу все 20 функций.

Первая коммерчески сильная версия должна быть такой:

```text
Загрузка мазка
    ↓
14 AI-моделей
    ↓
Supervisor
    ↓
Evidence Chain
    ↓
Полный интерактивный отчёт
    ↓
Human Review
    ↓
Panic Room для Red-case
    ↓
Сохранение в HemoVault
```

Это уже реальный продукт.

После этого добавляй:

```text
Consensus
    ↓
Агенты
    ↓
Time Machine
    ↓
Lab Radar
    ↓
Active Learning
```

Именно так HemoScan сможет пройти путь от сильного AI-проекта к настоящей лабораторной платформе и стартапу.