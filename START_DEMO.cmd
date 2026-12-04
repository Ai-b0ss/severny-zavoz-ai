@echo off
chcp 65001 >nul
echo [Severny Zavoz AI] Запуск офлайн-прототипа...
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\pip.exe install --quiet -r backend\requirements.txt
)
.venv\Scripts\python.exe scripts\precompute.py
start "" http://localhost:8000/
.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
