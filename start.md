Как запустить всё вручную
1. Инфраструктура (Postgres, Redis, MinIO):


cd C:\Users\admin\Desktop\HemoScan_AI
docker compose -f deploy/docker-compose.yml up -d
2. Бэкенд (API):


cd C:\Users\admin\Desktop\HemoScan_AI
$env:PYTHONPATH = "c:\Users\admin\Desktop\HemoScan_AI\src"
.\.venv-1\Scripts\python.exe -m uvicorn hemoscan_backend.api.main:app --host 127.0.0.1 --port 8000
Оставь окно открытым — это отдельный терминал.

3. Воркер (инференс):
Открой ещё один терминал:


cd C:\Users\admin\Desktop\HemoScan_AI
$env:PYTHONPATH = "c:\Users\admin\Desktop\HemoScan_AI\src"
.\.venv-1\Scripts\python.exe -m hemoscan_backend.worker --log-level INFO
4. Фронтенд:
Ещё один терминал:


cd C:\Users\admin\Desktop\HemoScan_AI\frontend
npm run dev
5. Открыть: http://localhost:5173

Проверка, что всё живо

curl http://localhost:8000/api/health
Должно вернуть {"status":"ok",...}.

Полезные мелочи
Логин: любая роль с кнопки «Локально · войти под роль» — пароль подставится сам.
Забыли MFA: на экране кода есть ссылка «Сбросить привязку и показать QR заново».
Пересоздать/сбросить тестовые аккаунты:

cd C:\Users\admin\Desktop\HemoScan_AI
$env:PYTHONPATH = "c:\Users\admin\Desktop\HemoScan_AI\src"
.\.venv-1\Scripts\python.exe scripts\dev_accounts.py --reset-mfa
Всё это (кроме Docker) нужно перезапускать заново после перезагрузки компьютера — Docker Desktop поднимется сам при старте Windows, если он у тебя в автозагрузке, а остальные три процесса — нет.
Итого: 3 постоянно открытых терминала (API, воркер, фронт) + Docker в фоне.