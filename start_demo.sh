#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
APP_URL="http://${HOST}:${PORT}/"
HEALTH_URL="http://${HOST}:${PORT}/api/health"
MAX_RETRIES="${MAX_RETRIES:-30}"
export OFFLINE_MODE="${OFFLINE_MODE:-1}"

echo "[Severny Zavoz AI] Запуск локального офлайн-прототипа..."

PYTHON_BIN=""
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
  if ! "$PYTHON_BIN" -c "import uvicorn, backend.main" >/dev/null 2>&1; then
    echo "[Severny Zavoz AI] Установка зависимостей из backend/requirements.txt..."
    if [ -d "wheelhouse" ]; then
      "$PYTHON_BIN" -m pip install --no-index --find-links=wheelhouse --quiet -r backend/requirements.txt
    else
      "$PYTHON_BIN" -m pip install --quiet -r backend/requirements.txt
    fi
  fi
else
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 не найден в PATH. Установите Python 3.11+ и повторите запуск." >&2
    exit 1
  fi
  echo "[Severny Zavoz AI] Создание виртуального окружения .venv..."
  if python3 -m venv .venv && (
    if [ -d "wheelhouse" ]; then
      .venv/bin/python -m pip install --no-index --find-links=wheelhouse --quiet -r backend/requirements.txt
    else
      .venv/bin/python -m pip install --quiet -r backend/requirements.txt
    fi
  ); then
    PYTHON_BIN=".venv/bin/python"
  elif python3 -c "import uvicorn, backend.main" >/dev/null 2>&1; then
    rm -rf .venv
    echo "[WARN] Офлайн-фолбэк: используется системный python3 с предустановленными зависимостями."
    PYTHON_BIN="python3"
  else
    rm -rf .venv
    echo "[ERROR] Не удалось создать .venv и установить зависимости из backend/requirements.txt." >&2
    echo "[ERROR] Для офлайн-установки подготовьте .venv или каталог wheelhouse/." >&2
    exit 1
  fi
fi

echo "[Severny Zavoz AI] Выполнение офлайн-предрасчёта scripts/precompute.py..."
"$PYTHON_BIN" scripts/precompute.py --skip-openapi

if [ -z "${OPS_DATABASE_URL:-}" ]; then
  echo "[WARN] OPS_DATABASE_URL не задан: Оперативный штаб (/api/ops/*) и журнал LATCH ответят 503 storage_unavailable."
  echo "[WARN] Поднимите PostgreSQL (docker compose up severny-zavoz-db) и задайте"
  echo "[WARN]   OPS_DATABASE_URL=postgresql://ops:<пароль>@127.0.0.1:5432/severny_ops"
fi

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

echo "[Severny Zavoz AI] Запуск FastAPI сервера на http://${HOST}:${PORT} ..."
"$PYTHON_BIN" -m uvicorn backend.main:app --host "$HOST" --port "$PORT" &
SERVER_PID=$!

READY=0
for attempt in $(seq 1 "$MAX_RETRIES"); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] Процесс uvicorn завершился аварийно до прохождения проверки ${HEALTH_URL}." >&2
    exit 1
  fi
  if "$PYTHON_BIN" -c "import sys, urllib.request; r = urllib.request.urlopen('${HEALTH_URL}', timeout=2); sys.exit(0 if r.status == 200 else 1)" >/dev/null 2>&1; then
    READY=1
    break
  fi
  echo "[Severny Zavoz AI] Ожидание готовности API (${HEALTH_URL}) [${attempt}/${MAX_RETRIES}]..."
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "[ERROR] Сервер не ответил HTTP 200 на ${HEALTH_URL} за ${MAX_RETRIES} сек." >&2
  cleanup
  exit 1
fi

echo "[Severny Zavoz AI] API готов (HTTP 200: ${HEALTH_URL})."
echo "[Severny Zavoz AI] Открывайте ${APP_URL}"

if [ "${NO_BROWSER:-0}" != "1" ]; then
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$APP_URL" >/dev/null 2>&1 &
  elif command -v open >/dev/null 2>&1; then
    open "$APP_URL" >/dev/null 2>&1 &
  fi
fi

wait "$SERVER_PID"
