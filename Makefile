PYTHON ?= python

.PHONY: install run test precompute fetch fetch-bulletins eda check gate train train-fast

install:
	pip install -r backend/requirements.txt

# Для обучения и необязательного --benchmark-boosters: pip install -r ml/requirements-train.txt

run:
	$(PYTHON) -m uvicorn backend.main:app --reload --port 8000

test:
	$(PYTHON) -m pytest -q -p no:cacheprovider

precompute:
	$(PYTHON) scripts/precompute.py

fetch:
	$(PYTHON) -m ml.fetch_open_data

fetch-bulletins:
	$(PYTHON) -m ml.fetch_lena_bulletins

eda:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace ml/notebooks/01_eda.ipynb

check: precompute test

gate: precompute test
	$(PYTHON) scripts/acceptance_gate.py

train:
	$(PYTHON) -m ml.train --jobs -1 --optuna-trials 30

train-fast:
	$(PYTHON) -m ml.train --fast --optuna-trials 0
