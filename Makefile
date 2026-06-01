# Common operator commands for the trading engine.
#   make            # list targets (same as `make help`)
#   make run        # run the TSMOM daemon locally (dry-run / testnet)
#   make dryrun     # keyless forward dry-run of the live loop
#   make test       # run the test suite
#   make backtest   # run a backtest
#   make deploy     # update + restart via scripts/deploy.sh
#   make logs       # follow service logs (docker compose / journald)

# Use the project venv python if present, else system python3.
PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)
PORT   ?= 8080

.DEFAULT_GOAL := help

.PHONY: help install run dryrun dashboard monitor test backtest backup smoke \
        deploy logs docker-build docker-up docker-down fmt lint

help: ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "} {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Install production dependencies into the active environment
	$(PYTHON) -m pip install --upgrade -r requirements.txt

run: ## Run the TSMOM daemon locally (dry-run on testnet)
	$(PYTHON) run_tsmom_daemon.py

dryrun: ## Keyless forward dry-run of the live loop (override: make dryrun ARGS="--days 90")
	$(PYTHON) run_dryrun.py $(ARGS)

dashboard: ## Serve the FastAPI dashboard on $(PORT)
	$(PYTHON) -m uvicorn app:app --host 0.0.0.0 --port $(PORT)

monitor: ## Run the keyless heartbeat health monitor
	$(PYTHON) -m live.monitor --interval 60 --no-broker

test: ## Run the test suite
	$(PYTHON) -m pytest -q

backtest: ## Run a backtest (override args: make backtest ARGS="--symbol ETH/USDT")
	$(PYTHON) run_backtest.py $(ARGS)

deploy: ## Update + restart (auto-detects docker-compose / systemd)
	./scripts/deploy.sh $(ARGS)

backup: ## Snapshot SQLite + JSON state to ./backups (override: make backup ARGS="--keep 30")
	./scripts/backup.sh $(ARGS)

smoke: ## Post-deploy health check (/health + heartbeat + services)
	./scripts/smoke_test.sh $(ARGS)

logs: ## Follow service logs (docker compose if available, else journald)
	@if command -v docker >/dev/null 2>&1 && docker compose ps >/dev/null 2>&1; then \
		docker compose logs -f --tail=100; \
	else \
		journalctl -u trading-trader -u trading-dashboard -u trading-monitor -f; \
	fi

docker-build: ## Build the production Docker image
	docker compose build

docker-up: ## Start the full stack in the background
	docker compose up -d

docker-down: ## Stop the stack (named volumes persist)
	docker compose down

fmt: ## Auto-format with black + ruff
	$(PYTHON) -m black . && $(PYTHON) -m ruff check --fix .

lint: ## Lint with ruff (no changes)
	$(PYTHON) -m ruff check .
