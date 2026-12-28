# AGENTS.md — missindex

Project instructions for `~/workspaces/projects/missindex`. Host facts and universal
safety live in `~/.config/opencode/AGENTS.md` and `~/workspaces/AGENTS.md`; this file
covers only this project.

## Purpose

`missindex` is a small research/verification tool that exercises LiteLLM's real
partial-cache embedding merge helper exhaustively over five-item layouts and provider
response permutations, then checks downstream document-vector ownership. It is not a
serving component, gateway, or LiteLLM patch.

## Commands

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run pytest                      # all tests (offline + live)
uv run pytest -q -m "not live"     # offline unit tests
uv run pytest -q -m live           # real pinned LiteLLM helper tests
make gate                          # regenerate evidence, findings, manifest, gate.json
make check                         # deterministic regeneration + manifest + gate freshness
uv build                           # wheel + sdist
```

## Layout

- `src/missindex/` — package: scenarios, vectors, LiteLLM bridge, ingestion, reference
  merger, malformed generator, experiment, analysis, gatecheck, reporting, CLI.
- `experiments/` — deterministic regeneration and gate scripts:
  `generate_evidence.py`, `render_findings.py`, `check_gate.py`.
- `tests/` — pytest suite; tests marked `live` invoke the real pinned LiteLLM helper.
- `reports/` — checked-in evidence, manifest, findings and `gate.json`.
- `GATE.md` — pre-registered gate copied verbatim from the proposal; thresholds frozen.
- `.runtime/` — ignored scratch artifacts (CLI default output, ad-hoc runs).

## Pinned dependencies and constraints

- Python `3.12.13`, `litellm==1.86.2`, `numpy==2.2.6`, `pytest==8.4.1` (dev),
  `ruff` dev tool; lockfile `uv.lock` is authoritative.
- CPU-only, offline at runtime, in process only. No HTTP, Redis, credentials, secrets,
  model weights, paid APIs, public listeners, services or timers.
- Never replace the real LiteLLM merge helper with mocks in live/evidence paths.
  Offline tests cover pure helpers without importing LiteLLM.
- Never edit numbers in `reports/` by hand. Regenerate with `make gate` (or the
  individual `experiments/*.py` scripts) and keep `reports/evidence-sha256.json` and
  `reports/gate.json` fresh.
- Do not weaken thresholds, kill criteria or pre-registered gate text in `GATE.md`.
- Gate-first: do not publish/tag/release unless `reports/gate.json` has
  `gate_passed == true` and `kill_triggered == false`; no automatic upstream issue/PR
  filing.
- Keep project-local changes inside this directory; do not touch workspace-level files,
  ledger, website, or sibling projects.

## Conventions

- Python 3.12, `from __future__ import annotations`, line length 100, ruff rules
  `E,F,I,W,UP,B` (see `pyproject.toml`).
- Deterministic output: fixed timestamps in helper calls, stable ordering, JSON rendered
  with `indent=2` and trailing newline. Do not add wall-clock values to reports.
- Tests must pass with zero skips; mark real-helper tests with `@pytest.mark.live`.
- Evidence claims must remain honest: cite prior art, bounded scope and limitations in
  `README.md`, `docs/methodology.md` and `reports/findings.md`.
