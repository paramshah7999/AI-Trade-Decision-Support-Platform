.PHONY: install test run

install:
	pip install -r requirements.txt

test:
	pytest -q

run:
	uvicorn ai_tds.api.main:app --reload --port 8000
