.PHONY: install dev samples ingest api web test lint eval eval-retrieval up down

install:          ## install backend with dev, rerank extras
	pip install -e ".[dev,rerank]"

samples:          ## regenerate the fictional sample policy PDFs
	python scripts/make_sample_pdfs.py

ingest:           ## ingest everything in data/raw
	hr-assistant ingest-dir data/raw

api:              ## run the API with auto-reload
	hr-assistant serve --reload

web:              ## run the web app
	cd web && npm install && npm run dev

test:
	pytest

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

eval:             ## full evaluation (uses the configured LLM)
	hr-assistant eval run --config configs/base.yaml

eval-retrieval:   ## retrieval-only evaluation (no LLM calls)
	hr-assistant eval run --retrieval-only

up:
	docker compose up -d --build

down:
	docker compose down
