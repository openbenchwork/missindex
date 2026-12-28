"""Deterministic Markdown findings renderer from checked-in evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .analysis import summarize_evidence
from .vectors import DOC_IDS, document_vector_lists, vectors_equal


def _owner_label(vector: Any, expected_vectors: Sequence[list[float]]) -> str:
    if not isinstance(vector, list):
        return "missing"
    for doc_id, expected in zip(DOC_IDS, expected_vectors, strict=True):
        if vectors_equal(vector, expected):
            return doc_id
    return "unknown"


def _format_indices(indices: Any) -> str:
    if not isinstance(indices, list):
        return "n/a"
    return "[" + ", ".join(str(value) for value in indices) + "]"


def _find_repair_examples(
    scenarios_payload: Mapping[str, Any] | None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    expected_vectors = document_vector_lists()
    payload = scenarios_payload if isinstance(scenarios_payload, Mapping) else {}
    records = payload.get("scenarios")
    if not isinstance(records, list):
        return []
    examples: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, Mapping):
            continue
        repair = record.get("position_only_repair")
        if not isinstance(repair, Mapping):
            continue
        indices = repair.get("indices")
        vectors = repair.get("vectors")
        if not isinstance(indices, list) or not isinstance(vectors, list):
            continue
        if sorted(indices) != list(range(len(DOC_IDS))) or len(indices) != len(DOC_IDS):
            continue
        if len(vectors) != len(DOC_IDS):
            continue
        if all(
            isinstance(vector, list) and vectors_equal(vector, expected)
            for vector, expected in zip(vectors, expected_vectors, strict=True)
        ):
            continue
        examples.append(
            {
                "scenario_id": record.get("scenario_id", "unknown"),
                "hit_positions": record.get("hit_positions", []),
                "permutation": record.get("permutation", []),
                "repair_indices": indices,
                "observed_owners": [_owner_label(vector, expected_vectors) for vector in vectors],
            }
        )
        if len(examples) >= limit:
            break
    return examples


def render_findings(evidence: Mapping[str, Any]) -> str:
    summary = summarize_evidence(evidence)
    upstream_payload = evidence.get("upstream") if isinstance(evidence, Mapping) else None
    upstream = upstream_payload if isinstance(upstream_payload, Mapping) else {}
    environment = upstream.get("environment", {})
    if not isinstance(environment, Mapping):
        environment = {}
    repair = summary["repair"]
    malformed = summary["malformed"]
    ingestion = summary["ingestion"]
    coverage = summary["coverage"]
    upstream_info = summary["upstream"]
    lines: list[str] = []

    lines.append("# missindex findings")
    lines.append("")
    lines.append("Generated from checked-in evidence by `experiments/render_findings.py`.")
    lines.append("Every number below is recomputed from `reports/upstream.json`,")
    lines.append("`reports/scenarios.json` and `reports/malformed.json`.")
    lines.append("")
    lines.append("## Snapshot")
    lines.append("")
    lines.append(
        f"- Partial-hit layouts exercised: **{summary['partial_hit_layouts']}**; "
        f"valid layout/permutation scenarios: **{summary['valid_scenarios']}** "
        f"(expected coverage {coverage['expected_scenarios']}, "
        f"complete={str(coverage['coverage_complete']).lower()})."
    )
    lines.append(
        f"- Upstream eight-item, two-hit reproducer through pinned LiteLLM "
        f"`{upstream_info.get('litellm_version')}` helper: "
        f"**{str(summary['upstream_reproducer']).lower()}**; actual `data[*].index` = "
        f"`{_format_indices(upstream_info.get('actual_indices'))}` "
        f"(documented upstream output "
        f"`{_format_indices(upstream_info.get('documented_upstream_indices'))}`, "
        f"expected identity `{_format_indices(upstream_info.get('expected_indices'))}`)."
    )
    lines.append(
        f"- Five-item layouts whose canonical in-order merge failed: "
        f"**{summary['failing_layouts']}** of {summary['partial_hit_layouts']} "
        f"(threshold >= 10)."
    )
    lines.append(
        f"- Scenarios where position-only reindexing produced unique indices "
        f"while retaining wrong vector ownership: "
        f"**{summary['unique_indices_wrong_vectors']}** of {summary['valid_scenarios']} "
        f"(threshold >= 20)."
    )
    lines.append(
        f"- Reference merger exact ownership: **{repair['correct_scenarios']}** of "
        f"{summary['valid_scenarios']} scenarios correct, "
        f"**{repair['misassigned_vectors']}** misassigned vectors."
    )
    lines.append(
        f"- Malformed provider responses rejected: **{malformed['rejected']}** of "
        f"{malformed['total_cases']} (duplicate-index {malformed['duplicate_index']}, "
        f"missing-row {malformed['missing_row']}, out-of-range "
        f"{malformed['out_of_range']}); partial outputs: "
        f"**{malformed['partial_outputs']}**."
    )
    lines.append("")
    lines.append("## Bounded scope and pinned environment")
    lines.append("")
    lines.append(
        "Ran in process on CPU with synthetic five-dimensional scaled one-hot "
        "vectors for five document IDs. The harness invokes LiteLLM's real "
        "`LLMCachingHandler._combine_cached_embedding_response_with_api_result` "
        "with native `Embedding` / `EmbeddingResponse` objects and bypasses "
        "`__init__` exactly as the upstream issue reproducer does. No HTTP, "
        "Redis, credentials, model weights, paid APIs or public listeners were "
        "used. The upstream eight-item example and all five-item layouts and "
        "miss-response permutations were run; full proxy/HTTP/Redis integration "
        "and real provider models were not run."
    )
    lines.append("")
    lines.append("| Component | Version |")
    lines.append("|---|---|")
    for label, key in (
        ("Python", "python"),
        ("litellm", "litellm"),
        ("numpy", "numpy"),
        ("pytest", "pytest"),
    ):
        lines.append(f"| {label} | `{environment.get(key, 'unavailable')}` |")
    lines.append("")
    lines.append(
        f"Helper: `litellm/caching/caching_handler.py::{upstream.get('helper', 'unknown')}`; "
        f"returned row types: {', '.join(sorted({str(item) for item in upstream.get('row_types', [])})) or 'unknown'}."
    )
    lines.append("")
    lines.append("## Upstream eight-item, two-hit reproducer")
    lines.append("")
    lines.append(
        "Cache hits at positions "
        f"`{_format_indices(upstream.get('cache_positions'))}`, six misses returned by "
        "the provider with sub-batch indices "
        f"`{_format_indices(upstream.get('provider_local_indices'))}`. "
        "The pinned helper returned indices "
        f"`{_format_indices(upstream.get('actual_indices'))}` instead of "
        f"`{_format_indices(upstream.get('expected_indices'))}`; the documented "
        "upstream output is "
        f"`{_format_indices(upstream_info.get('documented_upstream_indices'))}` "
        f"(reproduced={str(summary['upstream_reproducer']).lower()})."
    )
    lines.append("")
    lines.append("## Exhaustive five-item composition")
    lines.append("")
    lines.append(
        "Each scenario uses one nonempty proper cache-hit subset and one "
        "permutation of the corresponding miss response. Rows keep their "
        "provider-local indices while response list order varies. The table "
        "shows the canonical in-order helper output per layout and scenario "
        "counts across all permutations."
    )
    lines.append("")
    lines.append(
        "| Layout | Scenarios | Canonical LiteLLM indices | Canonical failing | "
        "Position-only repair wrong-vector scenarios | Reference correct scenarios |"
    )
    lines.append("|---|---:|---|---:|---:|---:|")
    for layout_id, info in summary["per_layout"].items():
        lines.append(
            f"| `{layout_id}` | {info['scenario_count']} | "
            f"`{_format_indices(info['canonical_indices'])}` | "
            f"{str(info['canonical_failing']).lower()} | "
            f"{info['position_only_repair_wrong_vector_scenarios']} | "
            f"{info['reference_correct_scenarios']} |"
        )
    lines.append("")
    lines.append(
        f"Clean canonical layouts (real helper indices == identity and vectors "
        f"correct): {', '.join(f'`{item}`' for item in summary['clean_layouts']) or 'none'}."
    )
    lines.append("")
    lines.append("### Position-only reindexing repair")
    lines.append("")
    lines.append(
        "Setting every merged row's `index` to its position (the upstream suggested "
        "one-line fix) makes indices unique and complete in all scenarios, but "
        f"when the provider miss response is reordered it preserves wrong vector "
        f"ownership in **{summary['unique_indices_wrong_vectors']}** scenarios. "
        "Examples (observed owners by final position):"
    )
    lines.append("")
    for example in _find_repair_examples(evidence.get("scenarios")):
        owners = ", ".join(example["observed_owners"])
        lines.append(
            f"- `{example['scenario_id']}`: indices "
            f"`{_format_indices(example['repair_indices'])}`; observed owners "
            f"[{owners}] versus expected [{', '.join(DOC_IDS)}]."
        )
    lines.append("")
    lines.append("## Downstream ingestion policies")
    lines.append("")
    lines.append(
        f"- Positional ingestion (ignores `index`, trusts list order): "
        f"correct ownership in {ingestion['positional_correct']} of "
        f"{summary['valid_scenarios']} scenarios."
    )
    lines.append(
        f"- Index-aware ingestion (places by `index`, last-write-wins, tolerates "
        f"gaps): complete in {ingestion['index_aware_complete']} scenarios and "
        f"fully correct in {ingestion['index_aware_correct']}; duplicate-index "
        f"observed in {ingestion['index_aware_duplicate_cases']}, missing rows in "
        f"{ingestion['index_aware_missing_cases']}, out-of-range-only cases in "
        f"{ingestion['index_aware_out_of_range_cases']}."
    )
    error_categories = (
        ", ".join(f"`{key}`={value}" for key, value in ingestion["strict_error_categories"].items())
        or "none"
    )
    lines.append(
        f"- Strict index validation (accepts only complete unique `0..N-1`): accepted "
        f"{ingestion['strict_accepted']} scenarios, rejected "
        f"{ingestion['strict_rejected']} (error categories: {error_categories})."
    )
    lines.append("")
    lines.append("## Reference merger")
    lines.append("")
    lines.append(
        "The reference merger validates provider-local indices before translating "
        "them via `miss_positions[local_index]` to original request positions. It "
        f"produced exact original document-vector ownership in "
        f"**{repair['correct_scenarios']}** of {summary['valid_scenarios']} scenarios "
        f"with **{repair['misassigned_vectors']}** misassigned vectors."
    )
    lines.append("")
    lines.append("## Malformed provider response refusal")
    lines.append("")
    lines.append("| Category | Cases | Rejected with matching category | Partial outputs |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| duplicate-index | {malformed['duplicate_index']} | "
        f"{malformed['rejected_duplicate_index']} | "
        f"{malformed['partial_outputs_duplicate_index']} |"
    )
    lines.append(
        f"| missing-row | {malformed['missing_row']} | "
        f"{malformed['rejected_missing_row']} | "
        f"{malformed['partial_outputs_missing_row']} |"
    )
    lines.append(
        f"| out-of-range | {malformed['out_of_range']} | "
        f"{malformed['rejected_out_of_range']} | "
        f"{malformed['partial_outputs_out_of_range']} |"
    )
    lines.append(
        f"| **total** | **{malformed['total_cases']}** | "
        f"**{malformed['rejected']}** | **{malformed['partial_outputs']}** |"
    )
    lines.append("")
    lines.append(
        "Each malformed case is passed to the reference merger; validation runs "
        "before output construction, so refusal raises without returning a partial "
        "ingestion result. Row vectors are retained while the provider-local index "
        "shape is mutated or a row is dropped."
    )
    lines.append("")
    lines.append("## Prior art and honest limitations")
    lines.append("")
    lines.append(
        "- Prior art: LiteLLM issue #29284 documents this exact partial-cache merge "
        "defect on v1.86.2 with an eight-item reproducer (upstream later reports a "
        "fix on main via PR #42571; the pinned v1.86.2 still reproduces). LiteLLM "
        "issue #20456 and PR #20949 discuss related cache index and out-of-order "
        "provider behavior. AnythingLLM issue #7892 and Pydantic AI issue #7284 "
        "report downstream embedding association/index issues. This harness does "
        "not claim discovery of the underlying LiteLLM defect; its contribution is "
        "the exhaustive composition across cache layouts, provider permutations, "
        "ingestion policies, position-only repair failure detection and malformed "
        "refusal."
    )
    lines.append(
        "- Scope limits: synthetic vectors and five documents; provider responses "
        "are modeled as rows reordered with provider-local indices preserved; the "
        "reference merger assumes compliant providers except for the malformed "
        "cases; no live proxy, Redis, HTTP, real provider, model weights or paid "
        "API was exercised. The position-only repair is a faithful data-level "
        "simulation of the upstream suggested one-line index rewrite on native "
        "merged rows, not a patch to LiteLLM internals."
    )
    lines.append(
        "- Search evidence is bounded to the proposal's 2026-12-28 search log and "
        "the cited issues; no claim of global novelty is made."
    )
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("uv sync --locked --extra dev")
    lines.append("uv run python experiments/generate_evidence.py")
    lines.append("uv run python experiments/render_findings.py")
    lines.append("uv run python experiments/check_gate.py")
    lines.append("uv run python experiments/check_gate.py --check")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)
