# missindex

Exhaustive partial-cache embedding merge harness: catches vectors reassigned to the wrong
documents when an embedding gateway merges cached rows with provider sub-batches, and
distinguishes index repairs that merely restore index uniqueness from repairs that restore
correct document-vector ownership.

Pinned `litellm==1.86.2`, `numpy==2.2.6`, `pytest==8.4.1`, Python `3.12.13`. CPU-only,
offline at runtime, in process only (no HTTP, Redis, credentials, model weights, paid APIs
or public listeners).

## Gate result

Pre-registered gate in [`GATE.md`](GATE.md), copied verbatim from
`proposals/batch-18-selected.md` section 5 before implementation. Automated check:
[`experiments/check_gate.py`](experiments/check_gate.py) reading checked-in evidence and
emitting [`reports/gate.json`](reports/gate.json).

**Gate status: PASSED (`gate_passed: true`, `all_success_passed: true`, `kill_triggered: false`).**

| Criterion | Threshold | Observed | Result |
|---|---|---|---|
| S1 exhaustive coverage | `partial_hit_layouts == 30`, `valid_scenarios == 205` | 30 layouts, 205 unique layout/permutation scenarios, complete coverage | PASS |
| S2 upstream + failing layouts | `upstream_reproducer == true`, `failing_layouts >= 10` | pinned LiteLLM 1.86.2 reproduces `[0, 1, 1, 2, 4, 3, 4, 5]`; 26 failing five-item layouts | PASS |
| S3 unique indices, wrong vectors | `unique_indices_wrong_vectors >= 20` | 175 of 205 scenarios | PASS |
| S4 reference merger ownership | `repair.correct_scenarios == 205`, `repair.misassigned_vectors == 0` | 205 correct, 0 misassigned | PASS |
| S5 malformed refusal | `malformed.rejected == 60`, `malformed.partial_outputs == 0` | 60 rejected (20 duplicate-index, 20 missing-row, 20 out-of-range), 0 partial outputs | PASS |

Kill criteria K1–K5: **none triggered**.

## What it does

Given five documents with uniquely identifiable synthetic vectors, missindex enumerates:

- all **30** nonempty proper cache-hit subsets (layouts), and
- every permutation of each layout's corresponding miss response, giving
  `sum C(5,k) * (5-k)! = 205` layout/permutation scenarios.

For every scenario it invokes LiteLLM's real pinned embedding-cache merge helper
(`LLMCachingHandler._combine_cached_embedding_response_with_api_result`) with native
`Embedding` / `EmbeddingResponse` objects, then exercises:

1. **Positional ingestion** — ignores `index`, trusts list order.
2. **Index-aware ingestion** — places by `index`, last-write-wins, tolerates gaps.
3. **Strict index validation** — requires a complete unique `0..N-1` index set atomically.
4. **Position-only reindexing repair** — mirrors the upstream suggested one-line fix
   (`row["index"] = position`); restores unique indices but retains wrong vectors when the
   provider response is reordered.
5. **Reference merger** — validates provider-local indices before translating them through
   `miss_positions[local_index]` to original request positions; verifies exact ownership.

It also reproduces the upstream eight-item, two-hit example and feeds 60 generated malformed
provider responses (20 each duplicate-index, missing-row, out-of-range) to the reference
merger.

## Snapshot findings

- Upstream eight-item example through the real pinned helper returns indices
  `[0, 1, 1, 2, 4, 3, 4, 5]` instead of `[0, 1, 2, 3, 4, 5, 6, 7]` (matches LiteLLM
  issue #29284).
- **26 of 30** five-item layouts produce corrupt merged indices for the canonical in-order
  provider response; the only four clean layouts are cache-hit suffix layouts
  (`hits=1,2,3,4`, `hits=2,3,4`, `hits=3,4`, `hits=4`).
- Position-only reindexing gives unique `[0, 1, 2, 3, 4]` indices in all 205 scenarios but
  retains wrong vector ownership in **175** of them (every non-identity miss permutation).
- Positional ingestion is correct in only **30 of 205** scenarios.
- Index-aware ingestion (last-write-wins, tolerant of gaps) is complete and correct in
  **33 of 205** scenarios (the suffix-hit layouts, including reordered responses) and
  collides/misses in 172.
- Strict validation accepts **33** scenarios and rejects **172** (all `duplicate-index`).
- The reference merger achieves **205/205** exact original document-vector ownership with
  **0** misassigned vectors and rejects **60/60** malformed provider responses without
  producing a partial output.

Full per-layout tables and examples are in [`reports/findings.md`](reports/findings.md);
methodology is in [`docs/methodology.md`](docs/methodology.md).

## Quick start

```bash
uv sync --locked --extra dev
uv run python experiments/generate_evidence.py
uv run python experiments/render_findings.py
uv run python experiments/check_gate.py
uv run python experiments/check_gate.py --check
uv run pytest
uv run ruff check .
uv build
```

Deterministic regeneration and full check:

```bash
make gate    # regenerate evidence, findings.md, manifest and gate.json from real runs
make check   # verify regeneration byte-for-byte + manifest + gate freshness
make test
```

Artifacts from ad-hoc runs go under ignored `.runtime/`; checked-in evidence lives in
`reports/`.

## CLI

```bash
# Run the real in-process experiment and write evidence JSON files (default .runtime/run)
uv run missindex run --out-dir .runtime/run

# Evaluate the pre-registered gate from checked-in reports; --check also verifies manifest
uv run missindex gate --root . --check

uv run missindex --version
```

`missindex run` writes `upstream.json`, `scenarios.json` and `malformed.json` and prints the
recomputed summary. It exits 0 after completion; it does not need any credentials or network.

## API

```python
from missindex.analysis import summarize_evidence
from missindex.experiment import collect_evidence
from missindex.gatecheck import evaluate_gate
from missindex.ingest import (
    IngestValidationError,
    ingest_index_aware,
    ingest_positional,
    ingest_strict,
)
from missindex.litellm_merge import (
    build_cached_layout_response,
    build_provider_response,
    merge_partial_cache,
)
from missindex.malformed import generate_malformed_cases
from missindex.reference import (
    MalformedProviderResponseError,
    reference_merge,
)
from missindex.scenarios import enumerate_layouts, enumerate_scenarios

evidence = collect_evidence()  # runs the real pinned helper in process
summary = summarize_evidence(evidence)
gate = evaluate_gate(root=Path("."))  # recomputes from checked-in reports
```

Key importable pieces:

- `missindex.scenarios`: `enumerate_layouts()`, `enumerate_scenarios()`.
- `missindex.vectors`: `DOC_IDS`, `N_DOCS`, `document_vectors()`, `document_vector_lists()`.
- `missindex.litellm_merge`: native response builders, `merge_partial_cache()`,
  `run_upstream_reproducer()`, `extract_response_rows()`.
- `missindex.ingest`: `ingest_positional()`, `ingest_index_aware()`, `ingest_strict()`,
  `apply_position_only_repair()`.
- `missindex.reference`: `reference_merge()`, `classify_provider_indices()`,
  `MalformedProviderResponseError`.
- `missindex.malformed`: `generate_malformed_cases()`, `malformed_case_rows()`.
- `missindex.analysis` / `missindex.gatecheck`: `summarize_evidence()`, `evaluate_gate()`,
  `verify_manifest()`, `render_gate()`, `render_findings()`.

## Evidence files

| File | Description |
|---|---|
| `reports/upstream.json` | Real eight-item reproducer output, pinned versions, helper and row types |
| `reports/scenarios.json` | All 205 raw scenario records: helper indices/vectors, ingestion outcomes, position-only repair, reference merge |
| `reports/malformed.json` | All 60 malformed response cases with rejection category and partial-output flag |
| `reports/findings.md` | Deterministically rendered narrative and per-layout tables |
| `reports/evidence-sha256.json` | SHA-256 manifest over the checked-in evidence files |
| `reports/gate.json` | Recomputed criteria, kill criteria, observed fields and gate result |

`experiments/check_gate.py` recomputes every observation from the raw checked-in vectors
and indices (not stored summary booleans) and re-derives expected document vectors from
code. The manifest and freshness check fail closed on missing, malformed, tampered or stale
evidence.

## Prior art and honest limitations

Prior art:

- [LiteLLM issue #29284](https://github.com/BerriAI/litellm/issues/29284) — documents this
  partial-cache merge defect on v1.86.2 with a focused eight-item reproducer. Issue comments
  report later fix work on `main` (PR #42571) and related findings about `remaining_list`
  and out-of-order provider responses (LiteLLM issue #20456, PR #20949). The pinned v1.86.2
  used here is unpatched and reproduces the defect; this project does not claim discovery of
  the underlying LiteLLM bug.
- [AnythingLLM issue #7892](https://github.com/Mintplex-Labs/anything-llm/issues/7892) —
  incorrect associations from reordered and incomplete embedding responses.
- [Pydantic AI issue #7284](https://github.com/pydantic/pydantic-ai/issues/7284) — per-item
  index loss in an embedding integration.

Contribution: exhaustive layout/permutation composition across the real pinned helper,
downstream ingestion-policy comparison, detection of position-only repairs that restore
index uniqueness while keeping wrong vectors, a validated reference merger, and atomic
refusal of malformed provider responses.

Limitations:

- In-process helper-level harness only; no proxy, Redis, HTTP server, real provider API,
  model weights, paid API or credentials were exercised. Provider sub-batch responses are
  modeled as miss rows reordered with their provider-local indices preserved.
- Synthetic five-dimensional vectors and five documents; results are deterministic and
  exhaustive for that fixture but not a census of provider quirks.
- Position-only repair is a faithful data-level simulation of the upstream suggested
  one-line index rewrite on native merged rows, not a source patch to LiteLLM.
- The malformed generator covers the three registered malformation classes; other
  malformed shapes (non-integer indices, missing vectors) are handled defensively but not
  counted in the 60 registered cases.
- Bounded search: based on the proposal's 2026-12-28 search log and cited issues; no claim
  of exhaustive global novelty. Runtime behavior is offline; setup requires fetching
  locked packages from PyPI.

## Tests and CI

- Offline unit tests: `uv run pytest -q -m "not live"` (zero skips).
- Live real-tool tests: `uv run pytest -q -m live` — real pinned LiteLLM helper,
  native response objects, full experiment reproducibility vs checked-in evidence.
- Full suite: `uv run pytest` (50 tests, 0 skipped).
- CI (`.github/workflows/ci.yml`, `ubuntu-latest`): `offline` (lint, offline tests, build),
  `live` (live real-LiteLLM tests + deterministic evidence check), `gate` (gate freshness,
  full regeneration, byte-for-byte diff and recheck).

## License

Apache-2.0. See [`LICENSE`](LICENSE).
