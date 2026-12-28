# missindex findings

Generated from checked-in evidence by `experiments/render_findings.py`.
Every number below is recomputed from `reports/upstream.json`,
`reports/scenarios.json` and `reports/malformed.json`.

## Snapshot

- Partial-hit layouts exercised: **30**; valid layout/permutation scenarios: **205** (expected coverage 205, complete=true).
- Upstream eight-item, two-hit reproducer through pinned LiteLLM `1.86.2` helper: **true**; actual `data[*].index` = `[0, 1, 1, 2, 4, 3, 4, 5]` (documented upstream output `[0, 1, 1, 2, 4, 3, 4, 5]`, expected identity `[0, 1, 2, 3, 4, 5, 6, 7]`).
- Five-item layouts whose canonical in-order merge failed: **26** of 30 (threshold >= 10).
- Scenarios where position-only reindexing produced unique indices while retaining wrong vector ownership: **175** of 205 (threshold >= 20).
- Reference merger exact ownership: **205** of 205 scenarios correct, **0** misassigned vectors.
- Malformed provider responses rejected: **60** of 60 (duplicate-index 20, missing-row 20, out-of-range 20); partial outputs: **0**.

## Bounded scope and pinned environment

Ran in process on CPU with synthetic five-dimensional scaled one-hot vectors for five document IDs. The harness invokes LiteLLM's real `LLMCachingHandler._combine_cached_embedding_response_with_api_result` with native `Embedding` / `EmbeddingResponse` objects and bypasses `__init__` exactly as the upstream issue reproducer does. No HTTP, Redis, credentials, model weights, paid APIs or public listeners were used. The upstream eight-item example and all five-item layouts and miss-response permutations were run; full proxy/HTTP/Redis integration and real provider models were not run.

| Component | Version |
|---|---|
| Python | `3.12.13` |
| litellm | `1.86.2` |
| numpy | `2.2.6` |
| pytest | `8.4.1` |

Helper: `litellm/caching/caching_handler.py::LLMCachingHandler._combine_cached_embedding_response_with_api_result`; returned row types: Embedding.

## Upstream eight-item, two-hit reproducer

Cache hits at positions `[1, 4]`, six misses returned by the provider with sub-batch indices `[0, 1, 2, 3, 4, 5]`. The pinned helper returned indices `[0, 1, 1, 2, 4, 3, 4, 5]` instead of `[0, 1, 2, 3, 4, 5, 6, 7]`; the documented upstream output is `[0, 1, 1, 2, 4, 3, 4, 5]` (reproduced=true).

## Exhaustive five-item composition

Each scenario uses one nonempty proper cache-hit subset and one permutation of the corresponding miss response. Rows keep their provider-local indices while response list order varies. The table shows the canonical in-order helper output per layout and scenario counts across all permutations.

| Layout | Scenarios | Canonical LiteLLM indices | Canonical failing | Position-only repair wrong-vector scenarios | Reference correct scenarios |
|---|---:|---|---:|---:|---:|
| `hits=0` | 24 | `[0, 0, 1, 2, 3]` | true | 23 | 24 |
| `hits=1` | 24 | `[0, 1, 1, 2, 3]` | true | 23 | 24 |
| `hits=2` | 24 | `[0, 1, 2, 2, 3]` | true | 23 | 24 |
| `hits=3` | 24 | `[0, 1, 2, 3, 3]` | true | 23 | 24 |
| `hits=4` | 24 | `[0, 1, 2, 3, 4]` | false | 23 | 24 |
| `hits=0,1` | 6 | `[0, 1, 0, 1, 2]` | true | 5 | 6 |
| `hits=0,2` | 6 | `[0, 0, 2, 1, 2]` | true | 5 | 6 |
| `hits=0,3` | 6 | `[0, 0, 1, 3, 2]` | true | 5 | 6 |
| `hits=0,4` | 6 | `[0, 0, 1, 2, 4]` | true | 5 | 6 |
| `hits=1,2` | 6 | `[0, 1, 2, 1, 2]` | true | 5 | 6 |
| `hits=1,3` | 6 | `[0, 1, 1, 3, 2]` | true | 5 | 6 |
| `hits=1,4` | 6 | `[0, 1, 1, 2, 4]` | true | 5 | 6 |
| `hits=2,3` | 6 | `[0, 1, 2, 3, 2]` | true | 5 | 6 |
| `hits=2,4` | 6 | `[0, 1, 2, 2, 4]` | true | 5 | 6 |
| `hits=3,4` | 6 | `[0, 1, 2, 3, 4]` | false | 5 | 6 |
| `hits=0,1,2` | 2 | `[0, 1, 2, 0, 1]` | true | 1 | 2 |
| `hits=0,1,3` | 2 | `[0, 1, 0, 3, 1]` | true | 1 | 2 |
| `hits=0,1,4` | 2 | `[0, 1, 0, 1, 4]` | true | 1 | 2 |
| `hits=0,2,3` | 2 | `[0, 0, 2, 3, 1]` | true | 1 | 2 |
| `hits=0,2,4` | 2 | `[0, 0, 2, 1, 4]` | true | 1 | 2 |
| `hits=0,3,4` | 2 | `[0, 0, 1, 3, 4]` | true | 1 | 2 |
| `hits=1,2,3` | 2 | `[0, 1, 2, 3, 1]` | true | 1 | 2 |
| `hits=1,2,4` | 2 | `[0, 1, 2, 1, 4]` | true | 1 | 2 |
| `hits=1,3,4` | 2 | `[0, 1, 1, 3, 4]` | true | 1 | 2 |
| `hits=2,3,4` | 2 | `[0, 1, 2, 3, 4]` | false | 1 | 2 |
| `hits=0,1,2,3` | 1 | `[0, 1, 2, 3, 0]` | true | 0 | 1 |
| `hits=0,1,2,4` | 1 | `[0, 1, 2, 0, 4]` | true | 0 | 1 |
| `hits=0,1,3,4` | 1 | `[0, 1, 0, 3, 4]` | true | 0 | 1 |
| `hits=0,2,3,4` | 1 | `[0, 0, 2, 3, 4]` | true | 0 | 1 |
| `hits=1,2,3,4` | 1 | `[0, 1, 2, 3, 4]` | false | 0 | 1 |

Clean canonical layouts (real helper indices == identity and vectors correct): `hits=1,2,3,4`, `hits=2,3,4`, `hits=3,4`, `hits=4`.

### Position-only reindexing repair

Setting every merged row's `index` to its position (the upstream suggested one-line fix) makes indices unique and complete in all scenarios, but when the provider miss response is reordered it preserves wrong vector ownership in **175** scenarios. Examples (observed owners by final position):

- `hits=0|perm=0,1,3,2`: indices `[0, 1, 2, 3, 4]`; observed owners [doc-0, doc-1, doc-2, doc-4, doc-3] versus expected [doc-0, doc-1, doc-2, doc-3, doc-4].
- `hits=0|perm=0,2,1,3`: indices `[0, 1, 2, 3, 4]`; observed owners [doc-0, doc-1, doc-3, doc-2, doc-4] versus expected [doc-0, doc-1, doc-2, doc-3, doc-4].
- `hits=0|perm=0,2,3,1`: indices `[0, 1, 2, 3, 4]`; observed owners [doc-0, doc-1, doc-3, doc-4, doc-2] versus expected [doc-0, doc-1, doc-2, doc-3, doc-4].

## Downstream ingestion policies

- Positional ingestion (ignores `index`, trusts list order): correct ownership in 30 of 205 scenarios.
- Index-aware ingestion (places by `index`, last-write-wins, tolerates gaps): complete in 33 scenarios and fully correct in 33; duplicate-index observed in 172, missing rows in 172, out-of-range-only cases in 0.
- Strict index validation (accepts only complete unique `0..N-1`): accepted 33 scenarios, rejected 172 (error categories: `duplicate-index`=172).

## Reference merger

The reference merger validates provider-local indices before translating them via `miss_positions[local_index]` to original request positions. It produced exact original document-vector ownership in **205** of 205 scenarios with **0** misassigned vectors.

## Malformed provider response refusal

| Category | Cases | Rejected with matching category | Partial outputs |
|---|---:|---:|---:|
| duplicate-index | 20 | 20 | 0 |
| missing-row | 20 | 20 | 0 |
| out-of-range | 20 | 20 | 0 |
| **total** | **60** | **60** | **0** |

Each malformed case is passed to the reference merger; validation runs before output construction, so refusal raises without returning a partial ingestion result. Row vectors are retained while the provider-local index shape is mutated or a row is dropped.

## Prior art and honest limitations

- Prior art: LiteLLM issue #29284 documents this exact partial-cache merge defect on v1.86.2 with an eight-item reproducer (upstream later reports a fix on main via PR #42571; the pinned v1.86.2 still reproduces). LiteLLM issue #20456 and PR #20949 discuss related cache index and out-of-order provider behavior. AnythingLLM issue #7892 and Pydantic AI issue #7284 report downstream embedding association/index issues. This harness does not claim discovery of the underlying LiteLLM defect; its contribution is the exhaustive composition across cache layouts, provider permutations, ingestion policies, position-only repair failure detection and malformed refusal.
- Scope limits: synthetic vectors and five documents; provider responses are modeled as rows reordered with provider-local indices preserved; the reference merger assumes compliant providers except for the malformed cases; no live proxy, Redis, HTTP, real provider, model weights or paid API was exercised. The position-only repair is a faithful data-level simulation of the upstream suggested one-line index rewrite on native merged rows, not a patch to LiteLLM internals.
- Search evidence is bounded to the proposal's 2026-12-28 search log and the cited issues; no claim of global novelty is made.

## Reproduction

```bash
uv sync --locked --extra dev
uv run python experiments/generate_evidence.py
uv run python experiments/render_findings.py
uv run python experiments/check_gate.py
uv run python experiments/check_gate.py --check
```
