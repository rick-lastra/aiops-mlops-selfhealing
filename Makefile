.PHONY: train detectors drift data eda setup format lint hygiene test check up down ps logs health predict-smoke heal heal-once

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

hygiene:
	uv run python scripts/check_hygiene.py

test:
	uv run pytest

check: format lint hygiene test

up:
	docker compose up -d --build --wait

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
	@curl -fsS http://localhost:8000/health && echo
	@curl -fsS http://localhost:8000/ready && echo
	@curl -fsS http://localhost:9100/metrics | head -n 5 && echo

heal:
	PYTHONPATH=src uv run python scripts/run_healer.py --config configs/healing.yaml

heal-once:
	PYTHONPATH=src uv run python scripts/run_healer.py --config configs/healing.yaml --once --dry-run

predict-smoke:
	@curl -fsS -X POST http://localhost:8000/predict \
		-H "Content-Type: application/json" \
		-d '{"season":1,"yr":1,"mnth":1,"hr":8,"holiday":0,"weekday":3,"workingday":1,"weathersit":1,"temp":0.3,"atemp":0.3,"hum":0.5,"windspeed":0.2}' && echo

data:
	PYTHONPATH=src uv run python scripts/download_data.py

eda:
	PYTHONPATH=src uv run python scripts/eda_summary.py

train:
	PYTHONPATH=src uv run python scripts/train.py

detectors:
	PYTHONPATH=src uv run python scripts/evaluate_detectors.py

drift:
	PYTHONPATH=src uv run python scripts/run_drift_report.py
