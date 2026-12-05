.PHONY: install run test precompute fetch check train train-fast

install:
	pip install -r backend/requirements.txt

run:
	uvicorn backend.main:app --reload --port 8000

test:
	pytest -v

precompute:
	python scripts/precompute.py

fetch:
	python ml/fetch_open_data.py

check: precompute test

train:
	.venv/bin/python -m ml.train --jobs -1 --optuna-trials 30

train-fast:
	.venv/bin/python -m ml.train --fast --optuna-trials 0
