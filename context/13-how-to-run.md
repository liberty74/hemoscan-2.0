# 13. Как запустить

## Что нужно держать запущенным

Четыре вещи: Docker (инфраструктура) + три процесса.

```text
Docker Compose  → PostgreSQL 5432, Redis 6379, MinIO 9000 / консоль 9001
Терминал 1      → API (uvicorn)
Терминал 2      → GPU-воркер
Терминал 3      → фронтенд (vite)
```

Docker Desktop поднимается сам при старте Windows, если он в
автозагрузке. Остальные три — нет, их надо перезапускать после
перезагрузки.

## Первый запуск

### 1. Инфраструктура

```powershell
cd C:\Users\admin\Desktop\HemoScan_AI
Copy-Item .env.example .env
docker compose -f deploy/docker-compose.yml up -d
docker compose -f deploy/docker-compose.yml ps
```

Создаётся версионированный bucket `hemovault`.

### 2. Зависимости

Ставить в то же окружение, что и ML-стек — воркер импортирует Twin Brain
в свой процесс:

```powershell
.\.venv-1\Scripts\python.exe -m pip install -r requirements-backend.txt
```

### 3. Схема и первый аккаунт

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m alembic upgrade head
.\.venv-1\Scripts\python.exe scripts\bootstrap_backend.py --email admin@lab.local
```

Bootstrap спрашивает пароль (минимум 12 символов). Создание первого
администратора — локальная команда, а не эндпоинт: API никогда не
поставляет неаутентифицированный маршрут создания пользователя.

## Ежедневный запуск

### Терминал 1 — API

```powershell
cd C:\Users\admin\Desktop\HemoScan_AI
$env:PYTHONPATH = "C:\Users\admin\Desktop\HemoScan_AI\src"
.\.venv-1\Scripts\python.exe -m uvicorn hemoscan_backend.api.main:app --host 127.0.0.1 --port 8000
```

### Терминал 2 — воркер

```powershell
cd C:\Users\admin\Desktop\HemoScan_AI
$env:PYTHONPATH = "C:\Users\admin\Desktop\HemoScan_AI\src"
.\.venv-1\Scripts\python.exe -m hemoscan_backend.worker --log-level INFO
```

### Терминал 3 — фронтенд

```powershell
cd C:\Users\admin\Desktop\HemoScan_AI\frontend
npm run dev
```

Открыть: http://localhost:5173

### Опционально — watch-folder микроскопа

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv-1\Scripts\python.exe -m hemoscan_backend.watcher
```

Требует заполненных `HEMOSCAN_WATCH_FOLDER_PATH` и
`HEMOSCAN_WATCH_FOLDER_USER_EMAIL`.

## Проверка, что всё живо

```powershell
curl http://localhost:8000/api/health
```

Должно вернуть `{"status":"ok",...}`.

Интерактивная документация API: http://localhost:8000/docs

## Полезные мелочи

- **Логин:** любая роль с кнопки «Локально · войти под роль» — пароль
  подставится сам.
- **Забыли MFA:** на экране кода есть ссылка «Сбросить привязку и
  показать QR заново».
- **Пересоздать тестовые аккаунты:**

```powershell
$env:PYTHONPATH = "C:\Users\admin\Desktop\HemoScan_AI\src"
.\.venv-1\Scripts\python.exe scripts\dev_accounts.py --reset-mfa
```

## Тесты

```powershell
$env:PYTHONPATH = "$PWD\src"

# Инварианты безопасности бэкенда (in-memory SQLite, без Docker и GPU)
.\.venv-1\Scripts\python.exe -m pytest tests/backend -q

# Весь набор
.\.venv-1\Scripts\python.exe -m pytest tests -q
```

19 тестовых файлов. Ключевые:

```text
tests/backend/test_safety_invariants.py    — девять инвариантов безопасности
tests/backend/test_hemovault_security.py   — MFA, аудит, retention
tests/backend/test_council.py              — консилиум и Safety Agent
tests/backend/test_export.py               — экспорт кейса
tests/backend/test_watch_folder.py         — watch-folder
tests/backend/test_imports.py              — CSV-импорт
tests/backend/test_active_learning_stage9.py — Golden Dataset и кандидаты
tests/test_twin_brain.py                   — Twin Brain и консенсус
tests/test_case_bundle_contract.py         — контракт Case Bundle
```

**Известная особенность Windows:** длинный `--basetemp` у pytest
упирается в `MAX_PATH` и падает с `PermissionError` / `WinError 206`.
Лечится коротким путём: `--basetemp=C:\pt`.

**Известный флейк:** `test_full_enrollment_then_login_with_code` изредка
падает на смене 30-секундного окна TOTP. Перезапуск проходит.

## ML-команды

```powershell
# Twin Brain по одному снимку
python scripts/run_twin_brain_pipeline.py "C:\path\to\smear.jpg" --pytorch-device cuda:0 --keras-device cpu

# Сборка Case Bundle из отчёта Twin Brain
python scripts/build_case_bundle.py --twin-report "reports\twin_brain\run_...\twin_brain_report.json" --case-id CASE-2026-000001 --sample-id LAB-2026-00122 --patient-pseudonym PT-2D7A --microscope-id MIC-01

# Проверки
python scripts/validate_case_bundle.py "reports\case_bundles\...\case_bundle.json"
python scripts/build_model_registry.py --check
python scripts/audit_ml_validation_readiness.py
```

## Обслуживание

```powershell
# Кейсы вне окна хранения (только отчёт, ничего не удаляет)
.\.venv-1\Scripts\python.exe scripts\apply_retention.py

# Бэкап и проверка восстановления
.\.venv-1\Scripts\python.exe scripts\backup_hemovault.py --output-dir D:\hemoscan-backups
.\.venv-1\Scripts\python.exe scripts\backup_hemovault.py --verify D:\hemoscan-backups\<stamp>
```

## Деплой

- **Фронтенд:** задеплоен на Render — https://hemoscan-labos.onrender.com
- **Бэкенд:** заготовки в `deploy_backend/` — `Dockerfile.api`,
  `Dockerfile.worker`, `docker-compose.prod.yml`, `Caddyfile`,
  `scripts/preflight.sh`, `scripts/deploy.sh`, `scripts/backup.sh`,
  `requirements-worker-cpu.txt` (вариант воркера без GPU).

`HEMOSCAN_CORS_ORIGINS` уже содержит адрес Render рядом с локальными
портами.

## Ключевые переменные окружения

```ini
HEMOSCAN_DATABASE_URL=postgresql+psycopg://...
HEMOSCAN_REDIS_URL=redis://localhost:6379/0
HEMOSCAN_S3_ENDPOINT_URL=http://localhost:9000
HEMOSCAN_S3_BUCKET=hemovault
HEMOSCAN_JWT_SECRET=<обязательно поменять перед пилотом>
HEMOSCAN_ACCESS_TOKEN_MINUTES=30
HEMOSCAN_REFRESH_TOKEN_DAYS=7
HEMOSCAN_PYTORCH_DEVICE=cuda:0
HEMOSCAN_KERAS_DEVICE=cpu
HEMOSCAN_DETECTOR_CONFIDENCE=0.25
HEMOSCAN_MATCH_IOU=0.5
HEMOSCAN_MAX_UPLOAD_MB=64
HEMOSCAN_OLLAMA_BASE_URL=http://localhost:11434/v1
HEMOSCAN_COUNCIL_SPECIALIST_MODEL=minimax-m3:cloud
```

Полный список — в `.env.example`. Файл `.env` в git не попадает.
