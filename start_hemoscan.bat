@echo off
rem ============================================================================
rem  HemoScan 2.0: one click starts everything.
rem
rem  Docker (database, queue, storage) -> Ollama (council) -> API -> worker (models)
rem  -> website. Each part opens in its own window; close a window to stop that part,
rem  or run stop_hemoscan.bat to stop all of them. Run it again any time: parts that
rem  are already working are left alone.
rem ============================================================================
chcp 65001 >nul
setlocal EnableDelayedExpansion
title HemoScan launcher
cd /d "%~dp0"

set "PY=%~dp0..\hemoscan-main\.venv-1\Scripts\python.exe"
set "DOCKER_APP=%LOCALAPPDATA%\Programs\DockerDesktop\frontend\Docker Desktop.exe"
set "OLLAMA_APP=%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
rem The council model named in .env needs a paid Ollama plan; this free cloud model works.
set "COUNCIL_MODEL=gemma4:31b-cloud"

if not exist "%PY%" (
  echo [ОШИБКА] Не найден Python проекта: %PY%
  pause & exit /b 1
)

echo.
echo === 1/5 Docker: база данных, очередь, хранилище ===
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker не запущен, запускаю Docker Desktop...
  start "" "%DOCKER_APP%"
  for /l %%i in (1,1,60) do (
    docker info >nul 2>&1 && goto docker_ready
    timeout /t 3 /nobreak >nul
  )
  echo [ОШИБКА] Docker не поднялся за 3 минуты. Запусти Docker Desktop руками и повтори.
  pause & exit /b 1
)
:docker_ready
docker start hemoscan-postgres hemoscan-redis hemoscan-minio >nul 2>&1
for /l %%i in (1,1,30) do (
  docker exec hemoscan-postgres pg_isready >nul 2>&1 && goto db_ready
  timeout /t 2 /nobreak >nul
)
echo [ОШИБКА] База данных не отвечает. Проверь Docker Desktop.
pause & exit /b 1
:db_ready
echo Готово.

echo.
echo === 2/5 Ollama: ИИ-консилиум ===
curl -s -m 3 http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
  echo Ollama не запущена, запускаю...
  start "" "%OLLAMA_APP%"
  timeout /t 6 /nobreak >nul
)
echo Готово.

echo.
echo === 3/5 Сервер (API), порт 8000 ===
curl -s -m 3 http://localhost:8000/api/health >nul 2>&1
if errorlevel 1 (
  start "HemoScan: сервер API" cmd /k ""%PY%" scripts\dev_server.py api --port 8000 --council-model %COUNCIL_MODEL%"
) else (
  echo Уже работает.
)

echo.
echo === 4/5 Воркер: нейросети анализа ===
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { $_.CommandLine -like '*dev_server.py*worker*' }) { exit 0 } else { exit 1 }"
if errorlevel 1 (
  start "HemoScan: воркер (нейросети)" cmd /k ""%PY%" scripts\dev_server.py worker --council-model %COUNCIL_MODEL%"
) else (
  echo Уже работает.
)

echo.
echo === 5/5 Сайт, порт 5173 ===
curl -s -m 3 http://localhost:5173/ >nul 2>&1
if errorlevel 1 (
  start "HemoScan: сайт" cmd /k "cd /d "%~dp0frontend" && npx vite --port 5173 --strictPort --host"
) else (
  echo Уже работает.
)

echo.
echo Жду, пока всё поднимется...
for /l %%i in (1,1,40) do (
  curl -s -m 3 http://localhost:8000/api/health 2>nul | findstr /c:"\"status\":\"ok\"" >nul && curl -s -m 3 http://localhost:5173/ >nul 2>&1 && goto all_ready
  timeout /t 3 /nobreak >nul
)
echo [ВНИМАНИЕ] Не всё поднялось за 2 минуты. Посмотри окна "HemoScan: ..." — там написана причина.
pause & exit /b 1

:all_ready
echo.
echo ============================================================
echo  HemoScan работает:  http://localhost:5173
echo  (порты: сайт 5173, сервер 8000)
echo  Эталонный кейс:     http://localhost:5173/app/cases/CASE-2026-000001
echo  Остановить всё:     stop_hemoscan.bat
echo ============================================================
start "" "http://localhost:5173"
timeout /t 8 >nul
endlocal
