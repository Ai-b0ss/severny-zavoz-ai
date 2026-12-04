.PHONY: install run test precompute fetch check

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
