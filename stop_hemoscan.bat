@echo off
rem Stops the HemoScan windows (API, worker, website). Docker is left running:
rem the database keeps its data, and the next start is faster.
chcp 65001 >nul
title HemoScan stop
echo Останавливаю сервер, воркер и сайт...

for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":8000 .*LISTENING" /c:":5173 .*LISTENING"') do taskkill /f /pid %%p >nul 2>&1

powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'python.exe' -and $_.CommandLine -like '*dev_server.py*') -or ($_.Name -eq 'node.exe' -and $_.CommandLine -like '*vite*') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

taskkill /f /fi "WINDOWTITLE eq HemoScan: сервер API*" >nul 2>&1
taskkill /f /fi "WINDOWTITLE eq HemoScan: воркер*" >nul 2>&1
taskkill /f /fi "WINDOWTITLE eq HemoScan: сайт*" >nul 2>&1

echo Готово. Docker (база данных) оставлен включённым.
timeout /t 4 >nul
