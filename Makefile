VENV_DIR := .venv
PYTHON := $(VENV_DIR)/bin/python
PIP := $(VENV_DIR)/bin/pip
UVICORN := $(VENV_DIR)/bin/uvicorn
PYTEST := $(VENV_DIR)/bin/pytest
IMAGE_NAME ?= fraud-scoring-model-monitor:latest
CONTAINER_NAME ?= fraud-scoring-model-monitor

.PHONY: setup train-model run-server test build run-container clean

setup: $(VENV_DIR)/.deps

$(VENV_DIR)/bin/python:
	python3 -m venv $(VENV_DIR)

$(VENV_DIR)/.deps: requirements.txt | $(VENV_DIR)/bin/python
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	touch $(VENV_DIR)/.deps

train-model: setup
	$(PYTHON) training/train.py

run-server: setup
	$(UVICORN) app.main:app --host 0.0.0.0 --port 8000 --reload

test: setup
	$(PYTEST) tests

build: test
	docker build -t $(IMAGE_NAME) .
	
run-container:
	docker run --name $(CONTAINER_NAME) --rm -p 8000:8000 $(IMAGE_NAME)

clean:
	rm -rf $(VENV_DIR) .pytest_cache build dist *.egg-info
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
