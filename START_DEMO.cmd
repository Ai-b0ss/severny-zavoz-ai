@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"

if not defined HOST set "HOST=127.0.0.1"
if not defined PORT set "PORT=8000"
if not defined MAX_RETRIES set "MAX_RETRIES=30"
if not defined OFFLINE_MODE set "OFFLINE_MODE=1"

set "APP_URL=http://%HOST%:%PORT%/"
set "HEALTH_URL=http://%HOST%:%PORT%/api/health"
set "PYTHON_BIN="

echo [Severny Zavoz AI] Запуск локального офлайн-прототипа...

if exist ".venv\Scripts\python.exe" (
  set "PYTHON_BIN=.venv\Scripts\python.exe"
  "!PYTHON_BIN!" -c "import uvicorn, backend.main" >nul 2>&1
  if !errorlevel! neq 0 (
    echo [Severny Zavoz AI] Установка зависимостей из backend\requirements.txt...
    if exist "wheelhouse" (
      "!PYTHON_BIN!" -m pip install --no-index --find-links=wheelhouse --quiet -r backend\requirements.txt
    ) else (
      "!PYTHON_BIN!" -m pip install --quiet -r backend\requirements.txt
    )
    if !errorlevel! neq 0 (
      echo [ERROR] Не удалось установить зависимости из backend\requirements.txt в .venv.
      echo [ERROR] Для офлайн-установки подготовьте .venv или каталог wheelhouse\.
      goto :fail
    )
  )
) else (
  where python >nul 2>&1
  if !errorlevel! neq 0 (
    echo [ERROR] Python 3.11+ не найден в PATH. Установите Python и повторите запуск.
    goto :fail
  )
  echo [Severny Zavoz AI] Создание виртуального окружения .venv...
  set "VENV_OK=0"
  python -m venv .venv
  if !errorlevel! equ 0 (
    if exist "wheelhouse" (
      .venv\Scripts\python.exe -m pip install --no-index --find-links=wheelhouse --quiet -r backend\requirements.txt
    ) else (
      .venv\Scripts\python.exe -m pip install --quiet -r backend\requirements.txt
    )
    if !errorlevel! equ 0 set "VENV_OK=1"
  )
  if "!VENV_OK!"=="1" (
    set "PYTHON_BIN=.venv\Scripts\python.exe"
  ) else (
    if exist ".venv" rmdir /s /q ".venv" >nul 2>&1
    python -c "import uvicorn, backend.main" >nul 2>&1
    if !errorlevel! equ 0 (
      echo [WARN] Офлайн-фолбэк: используется системный python с предустановленными зависимостями.
      set "PYTHON_BIN=python"
    ) else (
      echo [ERROR] Не удалось создать .venv и установить зависимости из backend\requirements.txt.
      echo [ERROR] Проверьте доступ к сети или наличие локального каталога wheelhouse\.
      goto :fail
    )
  )
)

echo [Severny Zavoz AI] Выполнение офлайн-предрасчёта scripts\precompute.py...
"!PYTHON_BIN!" scripts\precompute.py --skip-openapi
if !errorlevel! neq 0 (
  echo [ERROR] Ошибка выполнения scripts\precompute.py. Запуск сервера отменён.
  goto :fail
)

echo [Severny Zavoz AI] Запуск FastAPI сервера на http://%HOST%:%PORT% ...
start "Severny Zavoz AI Server (%HOST%:%PORT%)" "!PYTHON_BIN!" -m uvicorn backend.main:app --host %HOST% --port %PORT%

set "ATTEMPT=0"
:wait_health
set /a ATTEMPT+=1
"!PYTHON_BIN!" -c "import sys, urllib.request; r = urllib.request.urlopen('%HEALTH_URL%', timeout=2); sys.exit(0 if r.status == 200 else 1)" >nul 2>&1
if !errorlevel! equ 0 goto :server_ready
if !ATTEMPT! GEQ %MAX_RETRIES% goto :health_timeout
echo [Severny Zavoz AI] Ожидание готовности API (%HEALTH_URL%) [!ATTEMPT!/%MAX_RETRIES%]...
"!PYTHON_BIN!" -c "import time; time.sleep(1)" >nul 2>&1
goto :wait_health

:server_ready
echo [Severny Zavoz AI] API готов (HTTP 200: %HEALTH_URL%).
if not "%NO_BROWSER%"=="1" (
  echo [Severny Zavoz AI] Открытие браузера: %APP_URL%
  start "" "%APP_URL%"
)
echo [Severny Zavoz AI] Сервер работает в отдельном окне "Severny Zavoz AI Server (%HOST%:%PORT%)".
exit /b 0

:health_timeout
echo.
echo [ERROR] Сервер не ответил HTTP 200 на %HEALTH_URL% за %MAX_RETRIES% сек.
echo [ERROR] Проверьте окно "Severny Zavoz AI Server (%HOST%:%PORT%)" или выполните диагностику:
echo         !PYTHON_BIN! -m uvicorn backend.main:app --host %HOST% --port %PORT%

:fail
echo.
echo [Severny Zavoz AI] Запуск завершился с ошибкой.
exit /b 1
