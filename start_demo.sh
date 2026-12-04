#!/usr/bin/env bash
set -e
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  .venv/bin/pip install --quiet -r backend/requirements.txt
fi
.venv/bin/python scripts/precompute.py
echo "Открывайте http://localhost:8000/"
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
