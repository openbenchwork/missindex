# missindex — Pre-registered Gate

Copied verbatim from `/home/moy/workspaces/proposals/batch-18-selected.md`
(section `## 5. missindex`) before implementation. Thresholds are frozen and
are not weakened.

## 5. `missindex` — Catch embedding vectors reassigned after partial cache hits

**Pitch:** Exhaustively verify how embedding gateways reassemble cached rows and provider sub-batches before downstream clients associate vectors with documents.

### Problem and impact

**AI/ML relevance — Direct, embedding infrastructure and retrieval serving.**

An embedding gateway receives five documents. Two are cached, and the provider receives the other three. Its returned indices refer to the three-item sub-batch.

If the gateway inserts those rows without translating indices back to the original request positions, consumers may reject the response or silently store vectors under incorrect documents. Reordered provider responses make positional assumptions particularly consequential.

The tool would isolate which cache-hit layouts and response permutations cause incorrect document-vector associations.

### Prior art and gap

- [LiteLLM issue #29284](https://github.com/BerriAI/litellm/issues/29284) — documents the partial-cache merge defect on v1.86.2 and provides a focused reproducer.
- [AnythingLLM issue #7892](https://github.com/Mintplex-Labs/anything-llm/issues/7892) — demonstrates incorrect associations from reordered and incomplete embedding responses.
- [Pydantic AI issue #7284](https://github.com/pydantic/pydantic-ai/issues/7284) — reports per-item index loss in an embedding integration.

These reports substantially establish the underlying problem. The proposed contribution is exhaustive, end-to-end composition testing across cache layouts, provider permutations and downstream consumption policies, including detection of repairs that restore index uniqueness while retaining wrong vectors.

`keyhole` examines cache-key discrimination. `vectorpassport` examines identity after FAISS operations. This check sits between embedding response construction and document ingestion.

### Bounded MVP

- Pin `litellm==1.86.2`, `numpy==2.2.6`, `pytest==8.4.1`.
- Invoke LiteLLM's real embedding-cache merge helper with its native response objects.
- Generate uniquely identifiable synthetic vectors for five document IDs.
- Enumerate every nonempty proper cache-hit subset and every permutation of its corresponding miss response.
- Exercise positional ingestion, index-aware ingestion and strict index validation.
- Provide a reference merger that validates provider-local indices before translating them to original request positions.
- Work entirely in process, without HTTP, Redis or credentials.

### Pre-registered gate

| Success criterion | Automated evidence |
|---|---|
| Exercise all 30 partial-hit layouts for five documents and all 205 layout/permutation combinations. | `gate.json → partial_hit_layouts == 30`, `valid_scenarios == 205` |
| Reproduce the upstream eight-item, two-hit example through the actual pinned LiteLLM helper and identify at least ten failing five-item layouts. | `upstream_reproducer == true`, `failing_layouts >= 10` |
| Demonstrate at least 20 scenarios where a position-only reindexing repair produces unique indices while retaining incorrect vector ownership. | `unique_indices_wrong_vectors >= 20` |
| Verify exact original document-vector ownership for all 205 scenarios using the reference merger. | `repair.correct_scenarios == 205`, `repair.misassigned_vectors == 0` |
| Reject all 60 malformed provider responses, comprising 20 duplicate-index, 20 missing-row and 20 out-of-range cases, without producing a partial ingestion result. | `malformed.rejected == 60`, `malformed.partial_outputs == 0` |

**Kill criteria:** Failure to reproduce the pinned upstream defect, `unique_indices_wrong_vectors < 20`, any repaired identity mismatch, any malformed partial output, or any failed success threshold. Merely reproducing LiteLLM #29284 is insufficient.

**Novelty confidence — Medium.** This has the closest existing reproducer of the five. An existing exhaustive partial-cache composition harness with vector-ownership verification would invalidate it.

**Search log — 2026-12-28.** Queries included `embedding cache partial hit index merge`, `OpenAI embeddings out of order batch conformance`, and `embedding cache response permutations validator`. Results exposed several independent application defects and the concrete LiteLLM helper-level reproducer.

---

## Gate check commands

The pre-registered artifacts are produced by the real pinned LiteLLM
embedding-cache merge helper with native response objects:

```bash
uv sync --locked --extra dev
uv run python experiments/generate_evidence.py
uv run python experiments/render_findings.py
uv run python experiments/check_gate.py
```

Success criteria (S1–S5) and kill criteria (K1–K5) above are frozen. A
harness-added evidence-integrity check enforces fail-closed verification of
checked-in evidence and deterministic regeneration; it does not weaken or
replace any pre-registered criterion.

## Post-release distribution (not gate criteria)

After the local gate passes: public repo `openbenchwork/missindex`
(Apache-2.0), CI green, tag/release `v0.1.0`. Distribution and adoption are
post-release activities only and are not part of the gate.
