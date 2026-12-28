.PHONY: train detectors data eda setup format lint test check up down ps logs health

export MLFLOW_DISABLE_TELEMETRY := true

setup:
	uv sync
	test -f .env || cp .env.example .env

format:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff format --check .
	uv run ruff check .

test:
	uv run pytest

check: format lint test

up:
	docker compose up -d --wait

down:
	docker compose down

ps:
	docker compose ps

logs:
	docker compose logs -f --tail=100

health:
	@curl -fsS http://localhost:9090/-/healthy && echo
	@curl -fsS http://localhost:3000/api/health && echo
	@curl -fsS http://localhost:5000/health && echo

data:
	PYTHONPATH=src uv run python scripts/download_data.py

eda:
	PYTHONPATH=src uv run python scripts/eda_summary.py

train:
	PYTHONPATH=src uv run python scripts/train.py

detectors:
	PYTHONPATH=src uv run python scripts/evaluate_detectors.py
