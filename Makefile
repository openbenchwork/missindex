.PHONY: sync test gate check build

sync:
	uv sync --locked --extra dev

test:
	uv run pytest

gate:
	uv run python experiments/generate_evidence.py
	uv run python experiments/render_findings.py
	uv run python experiments/check_gate.py

check:
	uv run python experiments/generate_evidence.py --check
	uv run python experiments/render_findings.py --check
	uv run python experiments/check_gate.py --check

build:
	uv build
