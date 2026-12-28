# missindex methodology

## 1. Scope and fixtures

`missindex` is a bounded, deterministic, in-process experiment on embedding-cache
reassembly. It uses five synthetic documents `doc-0`..`doc-4`. The vector for document
`i` is a five-dimensional scaled one-hot vector `(10 + i) * e_i`, generated with NumPy:

| Document | Vector |
|---|---|
| `doc-0` | `[10, 0, 0, 0, 0]` |
| `doc-1` | `[0, 11, 0, 0, 0]` |
| `doc-2` | `[0, 0, 12, 0, 0]` |
| `doc-3` | `[0, 0, 0, 13, 0]` |
| `doc-4` | `[0, 0, 0, 0, 14]` |

Every vector is nonzero and distinct, so exact equality against the expected vector
identifies the owning document unambiguously. No model weights, real provider calls, paid
APIs, credentials or network access are used at runtime.

## 2. Layout and permutation enumeration

A **layout** is a nonempty proper subset `H` of the five request positions served from the
embedding cache. The remaining positions `M = [0..4] \ H` are the **miss positions** sent
to the provider as a sub-batch in ascending original order. Provider-local index `l`
(`0 <= l < |M|`) refers to `M[l]`. There are `2^5 - 2 = 30` layouts.

A **scenario** pairs a layout with a permutation `π` of the corresponding miss response.
The provider response list contains `|M|` rows; row at response position `r` is the row
whose provider-local index is `π[r]` and whose vector belongs to `M[π[r]]`. In other
words, each row carries its own provider-local index and vector, while the response list
order is permuted (out-of-order provider response).

For a layout with `k` cache hits there are `(5 - k)!` permutations, giving:

`5*4! + 10*3! + 10*2! + 5*1! = 120 + 60 + 20 + 5 = 205` scenarios.

The canonical in-order scenario for each layout is `π = (0, 1, ..., |M|-1)`.

## 3. Invoking the real pinned LiteLLM helper

The experiment imports `litellm==1.86.2` lazily and constructs native
`litellm.types.utils.Embedding` and `EmbeddingResponse` objects:

- The cached response has `Embedding(embedding=V[pos], index=pos, object="embedding")` at
  each cache-hit position and `None` at each miss position, matching the partial-hit shape
  LiteLLM's cache handler builds before calling the provider.
- The provider response has native `Embedding` rows in permuted response order, each with
  its provider-local index and corresponding document vector.
- `LLMCachingHandler` is instantiated with `__new__` to skip `__init__` (the same direct
  call pattern used by LiteLLM issue #29284's reproducer), so no cache backend, Redis,
  HTTP client, credentials or global configuration is involved.
- `_combine_cached_embedding_response_with_api_result` is called with fixed
  `start_time`/`end_time` timestamps (the helper only uses them for response timing) so
  outputs are deterministic.
- Returned rows are checked to be native `Embedding` objects and their `index` and
  `embedding` fields are extracted.

The upstream eight-item example uses cache hits at positions `{1, 4}` and six provider
rows with local indices `0..5`, matching issue #29284. The expected identity output is
`[0..7]`; the documented upstream bug output is `[0, 1, 1, 2, 4, 3, 4, 5]`. On pinned
v1.86.2 the real helper returns exactly `[0, 1, 1, 2, 4, 3, 4, 5]`.

## 4. Downstream ingestion policies

Every real helper output for all 205 scenarios is fed to three policies:

1. **Positional ingestion** (`ingest_positional`): ignores `index`; maps list position
   `i` to request document `i`. Complete only when row count matches.
2. **Index-aware ingestion** (`ingest_index_aware`): places each row at
   `doc_ids[index]`; skips out-of-range/non-integer indices, records duplicates and
   overwrites earlier rows (last-write-wins), records missing document IDs. Complete only
   when there are no duplicates, out-of-range indices or missing documents.
3. **Strict index validation** (`ingest_strict`): validates the entire response first.
   Requires exactly five rows, integer (non-bool) indices within `0..4`, no duplicates and
   all five indices present. Refusal raises `IngestValidationError` before any mapping is
   built, so no partial ingestion result exists.

## 5. Position-only reindexing repair

LiteLLM issue #29284 suggests remapping each provider row's `index` to its final merged
position (`api_item["index"] = pos`). The harness simulates that repair on the native merged
rows by setting every row's `index` to its list position and retaining the row order and
vectors (`apply_position_only_repair`). It then measures two separate properties:

- **Unique/complete indices**: the repaired indices are exactly `[0, 1, 2, 3, 4]`.
- **Vector ownership**: whether the repaired vector at each request position equals that
  document's original vector.

When the provider miss response is a non-identity permutation, the repair makes indices
unique in every scenario while leaving vectors in the wrong document positions. This
separates "passes index validation" from "correctly associates vectors with documents".
The repair is a data-level simulation on native rows, not a modification of LiteLLM's
source file.

## 6. Reference merger

`reference_merge` implements a repair path:

1. Validate that hit and miss positions partition `0..4` and that cached vectors cover
   exactly the hit positions.
2. Validate provider-local indices **before** reading vectors or constructing rows.
   Classification order:
   - any non-integer/bool index or index outside `0..|M|-1` → `out-of-range`;
   - row count `!= |M|` → `missing-row`;
   - duplicate provider-local indices → `duplicate-index`;
   - otherwise indices must equal `set(range(|M|))`.
3. Only after validation succeeds, read vectors and translate provider-local index `l`
   to original request position `M[l]`; cached vectors stay at their hit positions.
4. Build final rows ordered by original position `0..4` with `index` equal to that position
   and verify the final index set is complete/unique.
5. On failure raise `MalformedProviderResponseError(category, message)` before returning a
   result; no partial mapping or row list is produced.

## 7. Malformed provider responses

`generate_malformed_cases` creates 60 deterministic malformed provider responses from the
five-item layouts:

- **20 duplicate-index**: layouts with at least two misses; the identity provider rows are
  kept but the second row's provider-local index is changed to the first row's index.
- **20 missing-row**: the identity provider rows with the last row removed.
- **20 out-of-range**: the identity provider rows with the first row's index set to `|M|`
  (or `-1` on alternating cases).

Each case is converted to native LiteLLM `Embedding` rows with vectors retained and passed
to `reference_merge` in the experiment. Evidence records whether the merger rejected, the
reported error category, and whether any output (`partial_output`) was produced. The
pre-registered gate requires 60 rejections matching the generated categories and zero
partial outputs.

## 8. Evidence, manifest and gate recomputation

`experiments/generate_evidence.py` runs the real experiment and writes deterministic JSON
(`indent=2`, trailing newline) to:

- `reports/upstream.json` — fixture metadata, pinned environment versions, helper name,
  actual/documented/expected indices, vectors and native row types.
- `reports/scenarios.json` — document vectors plus all 205 raw scenario records: scenario
  identifiers, hit/miss positions, permutation, provider-local and expected provider
  indices, real helper indices/vectors, outcomes of all three ingestion policies,
  position-only repair indices/vectors, and reference merge indices/vectors.
- `reports/malformed.json` — all 60 malformed case records with category, indices,
  rejection flag/category/message and partial-output flag.

`experiments/render_findings.py` deterministically renders `reports/findings.md` from those
three files.

`experiments/check_gate.py`:

- verifies the SHA-256 manifest `reports/evidence-sha256.json` over the four checked-in
  evidence files;
- loads evidence fail-closed (missing/malformed evidence fails all criteria);
- recomputes expected document vectors from code and recomputes coverage, failing layouts,
  unique-index-wrong-vector count, reference ownership (vector-by-vector comparison),
  upstream reproduction and malformed refusal from raw records (not stored summary flags);
- emits `reports/gate.json` with the pre-registered criteria `{id, description, threshold,
  observed, passed}`, kill criteria `{id, description, observed, triggered}`,
  `all_success_passed`, `kill_triggered`, `gate_passed`, and top-level observed fields;
- `--check` fails if the manifest is invalid or `reports/gate.json` differs from fresh
  recomputation, and requires `gate_passed == true`.

## 9. Gate mapping

| ID | Pre-registered criterion | Computed observation |
|---|---|---|
| S1 | All 30 layouts and 205 layout/permutation combinations exercised | distinct valid layouts and unique valid scenarios present, full permutation coverage, no duplicates/invalid records |
| S2 | Upstream 8-item two-hit example reproduced on pinned helper; >= 10 failing five-item layouts | pinned `litellm==1.86.2` helper match + actual indices equal documented upstream output and not identity; failing layouts = canonical in-order scenarios whose helper indices are not `0..4` or whose vectors are misassigned |
| S3 | >= 20 scenarios where position-only repair gives unique indices but wrong vectors | count scenarios with repaired indices exactly `0..4` and at least one vector mismatch vs original document vectors |
| S4 | Reference merger exact ownership for all 205 scenarios | count scenarios with reference indices `0..4` and zero vector mismatches; total mismatched positions |
| S5 | Reject all 60 malformed responses (20 each) with no partial output | cases with `rejected == true` and matching error category; count `partial_output == true`; category counts |

Kill criteria K1–K5 map to: upstream not reproduced, `unique_indices_wrong_vectors < 20`,
any repaired identity mismatch, any malformed partial output, or any failed success
threshold (including "merely reproducing LiteLLM #29284 is insufficient").

## 10. Bounded scope and limitations

Run: all 205 five-item scenarios against the real pinned LiteLLM helper in process, the
upstream eight-item reproducer, all 60 malformed cases, offline and live tests, and
deterministic evidence/gate regeneration.

Not run: a live LiteLLM proxy, HTTP requests, Redis or other persistent cache backends,
real embedding providers/models/weights, or a patched LiteLLM source tree. Provider
responses are modeled as permutations of the miss sub-batch with provider-local indices
preserved; provider mislabeling of vectors/index semantics is not modeled outside the
registered malformed index/count cases. Results apply to the five-document synthetic
fixture and pinned v1.86.2; upstream issue comments indicate later `main` fix work, so this
is a reproducible pinned-version audit rather than a claim of present-day upstream failure
or global novelty.
