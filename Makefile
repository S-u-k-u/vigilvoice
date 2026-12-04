PYTHON ?= python

.PHONY: install lint test run ui docker-build docker-run

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

lint:
	$(PYTHON) -m ruff check src tests

test:
	$(PYTHON) -m pytest -v

run:
	$(PYTHON) -m vigilvoice.cli evaluate

ui:
	$(PYTHON) -m uvicorn vigilvoice.ui.app:app --host 127.0.0.1 --port 8000

docker-build:
	docker build -t vigilvoice:latest .

docker-run:
	docker run --rm vigilvoice:latest
