.PHONY: install data train quick test lint predict serve docker clean
PY ?= python

install:
	$(PY) -m pip install -r requirements-dev.txt && $(PY) -m pip install -e .

data:
	$(PY) -m creditrisk.data

train:            ## full run (~2-3 min on one CPU)
	$(PY) -m creditrisk.train

quick:            ## CI smoke run (~15 s)
	$(PY) -m creditrisk.train --quick

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests api

predict:
	$(PY) -m creditrisk.predict --input data/sample_applications.csv --output scored_sample.csv

serve:
	uvicorn api.app:app --reload --port 8000

docker:
	docker build -t credit-risk-api . && docker run -p 8000:8000 credit-risk-api

clean:
	rm -rf reports/quick models/quick scored_sample.csv .pytest_cache
