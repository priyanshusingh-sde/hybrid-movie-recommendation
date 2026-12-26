PYTHON ?= python
CONFIG ?= configs/ml100k.yaml

.PHONY: help setup data train evaluate prototype test demo

help:
	@echo "Targets: setup, data, train, evaluate, prototype, test, demo"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

data:
	$(PYTHON) -m recsys.data --config $(CONFIG)

train:
	$(PYTHON) -m recsys.models --config $(CONFIG)

evaluate:
	$(PYTHON) -m recsys.eval --config $(CONFIG)

prototype:
	PYTHONPATH=src $(PYTHON) -m recsys.prototype --config $(CONFIG)

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) -m uvicorn app.backend.main:app --reload --host 0.0.0.0 --port 8000
