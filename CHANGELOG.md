# Changelog

All notable changes to `missindex` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-28

### Added

- Pre-registered gate in `GATE.md` (success criteria S1–S5, kill criteria K1–K5) copied
  verbatim from the selected batch-18 proposal before implementation.
- Exhaustive enumeration of all 30 nonempty proper five-document cache-hit layouts and all
  205 layout/miss-response permutation scenarios.
- Real in-process bridge to pinned `litellm==1.86.2`
  `LLMCachingHandler._combine_cached_embedding_response_with_api_result` using native
  `Embedding` / `EmbeddingResponse` objects and fixed timestamps.
- Synthetic uniquely identifiable scaled one-hot vectors (`numpy==2.2.6`) for five document
  IDs (`doc-0`..`doc-4`).
- Downstream ingestion policies: positional, index-aware (last-write-wins, tolerant of
  gaps) and strict atomic index validation.
- Position-only reindexing repair simulation exposing unique indices with wrong vector
  ownership (175 of 205 scenarios).
- Reference merger validating provider-local indices before translating through
  `miss_positions[local_index]` to original request positions; 205/205 exact ownership and
  0 misassigned vectors.
- Deterministic generator for 60 malformed provider responses (20 duplicate-index, 20
  missing-row, 20 out-of-range), all refused atomically with zero partial outputs.
- Upstream eight-item, two-hit reproducer matching documented indices
  `[0, 1, 1, 2, 4, 3, 4, 5]`.
- Automated fail-closed gate check (`experiments/check_gate.py`) recomputing all criteria
  from checked-in evidence, SHA-256 evidence manifest, deterministic regeneration scripts
  and checked-in reports (`reports/upstream.json`, `reports/scenarios.json`,
  `reports/malformed.json`, `reports/findings.md`, `reports/gate.json`).
- CLI (`missindex run`, `missindex gate`) and importable API for scenarios, ingestion,
  reference merge, malformed generation, evidence collection and gate evaluation.
- 50 tests (offline unit + live real-LiteLLM tests, zero skips), ruff lint, `uv build`,
  and GitHub Actions CI with offline, live and gate-freshness jobs.

### Gate result

`gate_passed: true`, `all_success_passed: true`, `kill_triggered: false`; all S1–S5 passed
and no K1–K5 triggered. See `reports/gate.json`.
