.DEFAULT_GOAL := help
.PHONY: help setup template train infer format lint types scan test check

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	uv sync --locked

# ---- Without a GPU ----------------------------------------------------------------

template: ## Compare NVIDIA's chat template with chat_template.jinja
	uv run --locked python scripts/check_template.py

# ---- Linux or WSL2 with an NVIDIA GPU -----------------------------------------------

train: ## GPU: train on 1,000 rows, then save the merged model and a GGUF file
	uv run --locked finetune --max-samples 1000 --merge --gguf q4_k_m

infer: ## GPU: ask the trained adapter to book a flight
	uv run --locked infer

# ---- Checks: no GPU -----------------------------------------------------------------

format: ## Sort imports, apply safe fixes, format
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint: ## Ruff
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types: ## Pyrefly
	uv run --locked pyrefly check

scan: ## Skylos: secrets, security findings, vulnerable dependencies
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Unit tests and one training run with a tiny model, about 10 seconds
	uv run --locked pytest -q

check: lint types scan test ## Every check; run it before a commit
