# HemoScan AI · 2.0

> **HemoScan 2.0 (ветка разработки).** Что нового — Quality Gate, Precision Engine,
> HemoScan LIVE (кровоток в капилляре по видео), Trust Layer (калибровка и конформные
> множества: «ИИ говорит, когда не уверен»), демо-тур для жюри и исправление публикации
> RGBA-PNG — в [docs/HEMOSCAN_2_0.md](docs/HEMOSCAN_2_0.md). Живое демо без логина: `/live`.
> Стабильная версия для выступления — соседняя папка `../hemoscan-main`.

Research MVP (исследовательский прототип) для анализа мазков периферической крови по фотографии.

Разбор реального состояния проекта, блокеров и конкретный план следующей версии:
[аудит HemoScan](docs/hemoscan_2_0/MEGA_AUDIT.md) и
[архитектура HEMOSCAN 2.0](docs/hemoscan_2_0/BLUEPRINT.md).

## Границы продукта (Шаг 0)

Прежде чем разрабатывать backend, frontend, LLM-агентов или интеграции с лабораториями,
прочитай и поддерживай в актуальном состоянии документ о раннем назначении продукта:

- [`docs/product/intended_use.md`](docs/product/intended_use.md)

Он фиксирует текущую исследовательскую границу продукта, разрешённые и запрещённые
формулировки, требования к ручной проверке врачом, смысл статусов Green/Yellow/Red,
доказательную базу вывода и условия для перехода к будущему пилоту.

## ML-ядро (Этап 1)

Архитектура рантайма зафиксирована как **Twin Brain v2**:

- Модели PyTorch `#0–#6` и модели Keras `#8–#14` — оба зарегистрированных
  production-стека вывода, и оба запускаются для каждого кейса.
- На нативном Windows поддерживаемый по умолчанию режим — последовательное
  выполнение: PyTorch на `cuda:0`, освобождение кэша CUDA, затем Keras на CPU.
  Это исключает небезопасную конкуренцию TensorFlow и PyTorch за 4 ГБ GPU.
- Итоговый статус workflow принадлежит только детерминированному Consensus
  Engine. Ни один из отчётов отдельного «мозга» сам по себе не финальный.
- Слияние результатов — консервативный safety union: вероятности не
  усредняются, и ни один «мозг» не может наложить veto на валидный сигнал
  другого.
- Любой валидный `Red` сохраняется. Итоговый `Green` возможен только тогда,
  когда оба «мозга» завершились, их доказательства достаточны и результаты
  согласованы; сбой или существенное расхождение переводит итог минимум в
  `Yellow`.
- Согласие — это техническое подтверждение, а не независимое клиническое
  подтверждение: Keras-детектор `#8` — производный экспорт PyTorch-детектора
  `#0`, а парные эксперты обучены на общих датасетах.

Версионированный реестр моделей, политика развёртывания, план валидации и
команды безопасностных тестов описаны в:

- [`docs/ml/ml_core.md`](docs/ml/ml_core.md)
- [`docs/ml/validation_plan.md`](docs/ml/validation_plan.md)
- [`configs/model_registry.json`](configs/model_registry.json)
- [`configs/ml_deployment_policy.json`](configs/ml_deployment_policy.json)

Запуск продуктовой точки входа Twin Brain из PowerShell:

```powershell
python scripts/run_twin_brain_pipeline.py "C:\path\to\smear.jpg" --pytorch-device cuda:0 --keras-device cpu
```

Команда записывает два неизменяемых отчёта «мозгов» и итоговый
`twin_brain_report.json` в `reports/twin_brain/run_<image>_<timestamp>/`.
Для диагностики отдельно PyTorch-стека используй `scripts/run_full_pipeline.py`;
его самостоятельный статус — это вход для Twin Brain, а не вывод уровня продукта.

Пересборка и проверка реестра после осознанного релиза модели:

```powershell
python scripts/build_model_registry.py
python scripts/build_model_registry.py --check
python scripts/audit_ml_validation_readiness.py
python -m pytest tests -q
```

> **Клиническая безопасность:** этот репозиторий предназначен только для
> исследований и прототипирования. Его результаты нельзя использовать как
> самостоятельный диагноз, основание для лечения или экстренной сортировки
> пациентов. Любое будущее клиническое использование требует независимой
> валидации, регуляторной проверки и надзора квалифицированного врача.

## Canonical Case Bundle (Этап 2)

`Canonical Case Bundle v1` — версионированный backend-контракт для одного
псевдонимизированного лабораторного кейса. Он оборачивает неизменяемый отчёт
Twin Brain и материализует исходное изображение, кропы клеток без потерь,
патчи анемии, все 14 запусков моделей, сырые наблюдения детектора, пороги,
лейкоцитарную формулу, MSE тромбоцитов, причины консенсуса, предупреждения о
качестве и цепочку хэшей аудита с добавлением только в конец. У LLM-агентов
и врачебных проверок есть отдельные append-only секции, и они не могут
переписать модельные факты или детерминированный статус консенсуса.

Сборка первой неизменяемой ревизии после завершения Twin Brain:

```powershell
python scripts/build_case_bundle.py `
  --twin-report "reports\twin_brain\run_...\twin_brain_report.json" `
  --case-id CASE-2026-000001 `
  --sample-id LAB-2026-00122 `
  --patient-pseudonym PT-2D7A `
  --microscope-id MIC-01
```

Проверка JSON-контракта, смысловых ссылок, целостности SHA-256, цепочки
аудита и каждого сохранённого артефакта:

```powershell
python scripts/validate_case_bundle.py `
  "reports\case_bundles\CASE-2026-000001\revision_0001\case_bundle.json"
python scripts/build_case_bundle_schema.py --check
```

Авторитетный контракт и сгенерированная JSON Schema:

- [`docs/backend/case_bundle_contract.md`](docs/backend/case_bundle_contract.md)
- [`configs/schemas/case_bundle_1_0_0.schema.json`](configs/schemas/case_bundle_1_0_0.schema.json)

## Backend и API (Этап 3)

`src/hemoscan_backend/` превращает пайплайн в многопользовательский
лабораторный сервис: аккаунты с ролями, база данных кейсов, очередь анализов
и выдача доказательств. Он оборачивает ML-ядро и никак не меняет, как именно
получается результат — детерминированный Consensus Engine по-прежнему
владеет итоговым статусом, и **ни один эндпоинт API не может его записать**.

Инфраструктура работает в Docker; API и GPU-воркер запускаются нативно,
потому что у TensorFlow нет поддержки GPU на нативном Windows, а воркеру
нужен прямой доступ к `cuda:0`.

```powershell
Copy-Item .env.example .env
docker compose -f deploy/docker-compose.yml up -d
.\.venv-1\Scripts\python.exe -m pip install -r requirements-backend.txt

$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m alembic upgrade head
.\.venv-1\Scripts\python.exe scripts\bootstrap_backend.py --email admin@lab.local

# затем, в двух терминалах:
.\.venv-1\Scripts\python.exe -m uvicorn hemoscan_backend.api.main:app --reload --port 8000
.\.venv-1\Scripts\python.exe -m hemoscan_backend.worker
```

Настройка, справочник эндпоинтов, матрица ролей и закреплённые инварианты
безопасности:

- [`docs/backend/README.md`](docs/backend/README.md)

## Безопасность HemoVault (Этап 4)

Хранилище кейсов добавляет обязательную двухфакторную TOTP-аутентификацию
для каждой роли, способной судить о модельном сигнале, очередь тревог и
задач, управляемую запечатанным результатом консенсуса, очередь Active
Learning для врачебных исправлений, читаемый журнал аудита и политику
хранения данных, которая удаляет материал пациента, сохраняя при этом цвет
статуса и цепочку аудита.

```powershell
# Отчёт о том, какие кейсы вышли за окно хранения (ничего не удаляет)
.\.venv-1\Scripts\python.exe scripts\apply_retention.py

# Резервное копирование PostgreSQL и объектного хранилища, затем проверка восстановления
.\.venv-1\Scripts\python.exe scripts\backup_hemovault.py --output-dir D:\hemoscan-backups
.\.venv-1\Scripts\python.exe scripts\backup_hemovault.py --verify D:\hemoscan-backups\<stamp>
```

- [`docs/backend/hemovault.md`](docs/backend/hemovault.md)

## Структура проекта

- `data/raw/` — неизменяемые исходные датасеты (не генерируются кодом).
- `data/interim/` — временные конвертации и кропы.
- `data/processed/` — версионированные датасеты, готовые к обучению.
- `configs/` — конфигурация датасетов, обучения и инференса.
- `src/hemoscan/` — переиспользуемый прикладной и ML-код.
- `src/hemoscan_backend/` — сервис FastAPI, схема HemoVault и GPU-воркер.
- `deploy/` — Docker Compose для PostgreSQL, Redis и MinIO.
- `alembic/` — миграции базы данных.
- `scripts/` — исполняемые утилиты, включая проверки датасетов.
- `models/checkpoints/` — локальные чекпоинты обучения (игнорируются Git).
- `models/exports/` — экспортированные артефакты моделей (игнорируются Git).
- `reports/` — аудиты, метрики и результаты оценки.
- `tests/` — автоматические проверки.

## Имена исходных датасетов

Размести (или перемести) поставленные папки в `data/raw/` под этими
стабильными именами:

| Поставленная папка | Целевая папка | Планируемое назначение |
| --- | --- | --- |
| `5 Blood Cell Images BCCD` | `data/raw/bccd` | детекция клеток, анализ тромбоцитов, подсчёт лейкоцитов |
| `норм эритроциты чтобы на основе их находить геометрич аномалии` | `data/raw/rbc_morphology` | базовая морфология эритроцитов |
| `C-NMC Leukemia Dataset` | `data/raw/c_nmc_leukemia` | классификатор бластов / лейкоза |
| `серповидная анемия` | `data/raw/sickle_cell` | классификатор серповидных клеток |

На этой первой итерации чекер также поддерживает исходные имена папок в
корне проекта, поэтому он работает и до переноса данных.

## Шаг 1 — проверка файлов изображений

Создай и активируй виртуальное окружение, установи зависимости, затем запусти:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\check_dataset_images.py
```

Скрипт полностью декодирует каждое поддерживаемое изображение, записывает
JSON-аудит в `reports/dataset_audits/` и возвращает ненулевой код выхода,
если найдены нечитаемые изображения. Используй
`python scripts\check_dataset_images.py --help` для списка опций.

## Шаг 2 — аудит разметки и баланса классов

Запуск структурного аудита и проверки байт-в-байт дублей файлов:

```powershell
python scripts\audit_dataset_labels.py --hash-images
```

Проверяются пары изображение/JSON в BCCD, геометрия bounding box, баланс
классов, баланс фолдов C-NMC, баланс классов серповидной анемии и
идентичные по байтам файлы. JSON-отчёт записывается в
`reports/dataset_audits/`. Нулевой код выхода означает отсутствие структурных
ошибок; это не заменяет медицинскую валидацию данных.

## Шаг 3 — сборка датасета BCCD YOLOv8 и обучение базового детектора

Создаётся новый самодостаточный YOLO-датасет; исходные файлы BCCD остаются
без изменений. Конвертер исключает невалидные боксы и пишет собственный отчёт.

```powershell
python scripts\prepare_bccd_yolo.py
```

Результат — `data/processed/bccd_yolo/` с `images/`, соответствующими
`labels/`, `data.yaml` и `conversion_report.json`. Классы: `0=RBC`, `1=WBC`,
`2=Platelets`.

Установка зависимости для обучения и запуск первого базового прогона:

```powershell
python -m pip install -r requirements.txt
python scripts\train_yolov8_detector.py
```

Лаунчер выбирает GPU 0, если доступна CUDA, иначе использует CPU. Обучение
стартует с предобученного `yolov8n.pt`, идёт 100 эпох при разрешении 640
пикселей, веса и метрики пишутся в
`models/checkpoints/bccd_yolov8n_baseline/`.

## Шаг 4 — геометрические и цветовые сигналы эритроцитов

Строится специфичный для микроскопа пиксельный референс из предоставленной
BCCD-подобной копии нормального референса, затем анализируется новый мазок с
областями RBC, выбранными YOLO:

```powershell
python scripts\analyze_rbc.py build-reference
python scripts\analyze_rbc.py analyze --image path\to\smear.jpeg --device 0
```

Модуль записывает референсный профиль в `models/reference_profiles/`, а
также CSV, JSON и аннотированное изображение по каждой клетке в
`reports/rbc_analysis/`. Он выдаёт только исследовательские морфологические
сигналы; не воспринимай их как диагноз анемии.

## Шаг 4b — deep-learning классификатор формы эритроцитов

Подготовка чистых кропов 128×128 из боксов RBC BCCD и парных аннотаций
серповидноклеточных изображений, затем дообучение MobileNetV3-small на GPU:

```powershell
python scripts\prepare_rbc_classification_dataset.py
python scripts\train_rbc_classifier_nn.py
```

Имеющиеся данные поддерживают только модель `normal`/`sickle`. Предоставленные
папки не содержат размеченных овалоцитов или разметки гипохромии/микроцитоза
на уровне клетки, поэтому код не будет выдумывать эти классы. См.
`docs/rbc_deep_learning.md`.
