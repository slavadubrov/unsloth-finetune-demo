.PHONY: setup format lint types scan test check

setup:
	uv sync --locked

format:
	uv run --locked ruff check --fix .
	uv run --locked ruff format .

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

types:
	# Check the inference client without installing the GPU-only vLLM runtime.
	uv run --locked --with openai==2.14.0 --with unsloth==2026.12.13 pyrefly check

# Skylos and the optional vLLM server use incompatible MCP versions.
scan:
	SKYLOS_NO_TELEMETRY=1 uvx --from skylos==5.13.0 skylos . --exclude .skylos/cache -a --gate --no-upload --no-clipboard --format concise

test:
	uv run --locked pytest -q

check: lint types scan test
