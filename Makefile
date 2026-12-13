.PHONY: install lint format-check typecheck test check up down serve-batch serve-batch-all reload-models logs clean

install:
	uv sync --extra serve --extra dev

lint:
	uv run ruff check src tests

format-check:
	uv run ruff format --check src tests

typecheck:
	uv run mypy src tests

test:
	uv run pytest

check: lint format-check typecheck test

up:
	docker compose up --build -d

down:
	docker compose down

serve-batch:
	docker compose --profile batch up --build --abort-on-container-exit --exit-code-from serve-batch serve-batch

serve-batch-all:
	FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=credit $(MAKE) serve-batch
	FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=fraud $(MAKE) serve-batch
	FEATURE_STORE_TYPE=batch FEATURE_DOMAIN=churn $(MAKE) serve-batch

reload-models:
	curl -sf -X POST http://127.0.0.1:8000/models/reload | python3 -m json.tool

logs:
	docker compose logs -f api

clean:
	rm -rf .coverage .pytest_cache .mypy_cache .ruff_cache htmlcov mlruns mlartifacts artifacts || true
	find . -type d -name __pycache__ -prune -exec rm -rf {} + || true
