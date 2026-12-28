"""Run the complete missindex experiment against the real pinned LiteLLM helper."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .ingest import (
    IngestResult,
    IngestValidationError,
    apply_position_only_repair,
    ingest_index_aware,
    ingest_positional,
    ingest_strict,
)
from .litellm_merge import (
    build_cached_layout_response,
    build_provider_response,
    extract_response_rows,
    litellm_version,
    make_embedding,
    merge_partial_cache,
    run_upstream_reproducer,
)
from .malformed import MalformedCase, generate_malformed_cases
from .reference import MalformedProviderResponseError, reference_merge
from .scenarios import Scenario, enumerate_scenarios
from .vectors import DOC_IDS, N_DOCS, document_vector_lists, vectors_equal


def _ingest_metrics(
    result: IngestResult | None,
    doc_ids: Sequence[str],
    expected_vectors: Sequence[list[float]],
) -> dict[str, Any]:
    if result is None:
        return {
            "complete": False,
            "vectors_by_doc": {doc_id: None for doc_id in doc_ids},
            "correct": False,
            "misassigned_vectors": len(doc_ids),
        }
    vectors_by_doc = {doc_id: result.mapping.get(doc_id) for doc_id in doc_ids}
    misassigned = 0
    for position, doc_id in enumerate(doc_ids):
        vector = vectors_by_doc[doc_id]
        if vector is None or not vectors_equal(vector, expected_vectors[position]):
            misassigned += 1
    return {
        "complete": result.complete,
        "vectors_by_doc": vectors_by_doc,
        "duplicate_indices": result.duplicate_indices,
        "missing_doc_ids": result.missing_doc_ids,
        "out_of_range_indices": result.out_of_range_indices,
        "correct": result.complete and misassigned == 0,
        "misassigned_vectors": misassigned,
    }


def run_scenario(scenario: Scenario, document_vectors: Sequence[list[float]]) -> dict[str, Any]:
    """Exercise one layout/permutation scenario end-to-end."""

    n_docs = len(DOC_IDS)
    layout = scenario.layout
    expected_vectors = [list(vector) for vector in document_vectors]

    cached_response = build_cached_layout_response(layout.hit_positions, document_vectors, n_docs)
    provider_response = build_provider_response(
        layout.miss_positions, document_vectors, scenario.permutation
    )
    merged = merge_partial_cache(cached_response, provider_response)
    litellm_indices, litellm_vectors = extract_response_rows(merged.data)

    # Exercise all three downstream ingestion policies on the real helper output.
    positional = ingest_positional(DOC_IDS, merged.data)
    positional_metrics = _ingest_metrics(positional, DOC_IDS, expected_vectors)

    index_aware = ingest_index_aware(DOC_IDS, merged.data)
    index_aware_metrics = _ingest_metrics(index_aware, DOC_IDS, expected_vectors)

    try:
        strict = ingest_strict(DOC_IDS, merged.data)
        strict_metrics = {
            "accepted": True,
            "error_category": None,
            "complete": strict.complete,
            "correct": _ingest_metrics(strict, DOC_IDS, expected_vectors)["correct"],
        }
    except IngestValidationError as exc:
        strict_metrics = {
            "accepted": False,
            "error_category": exc.category,
            "complete": False,
            "correct": False,
        }

    # Position-only reindexing repair on the native merged rows: unique indices
    # can be restored for every scenario while keeping the rows' vector order.
    apply_position_only_repair(merged.data)
    repair_indices, repair_vectors = extract_response_rows(merged.data)

    # Reference merger uses fresh provider rows and validates local indices first.
    reference_provider = build_provider_response(
        layout.miss_positions, document_vectors, scenario.permutation
    )
    cached_vectors = {position: document_vectors[position] for position in layout.hit_positions}
    reference_result = reference_merge(
        n_docs=n_docs,
        hit_positions=layout.hit_positions,
        miss_positions=layout.miss_positions,
        cached_vectors=cached_vectors,
        provider_rows=reference_provider.data,
    )

    record: dict[str, Any] = {
        **scenario.to_dict(),
        "expected_provider_indices": list(range(layout.miss_count)),
        "provider_local_indices": list(scenario.permutation),
        "litellm_indices": litellm_indices,
        "litellm_vectors": litellm_vectors,
        "positional_ingest": positional_metrics,
        "index_aware_ingest": index_aware_metrics,
        "strict_ingest": strict_metrics,
        "position_only_repair": {
            "indices": repair_indices,
            "vectors": repair_vectors,
        },
        "reference_merge": {
            "indices": list(reference_result.indices),
            "vectors": [list(vector) for vector in reference_result.vectors],
        },
    }
    return record


def run_malformed_case(
    case: MalformedCase,
    document_vectors: Sequence[list[float]],
) -> dict[str, Any]:
    """Feed one malformed native provider response to the reference merger."""

    hit_positions = case.layout.hit_positions
    miss_positions = case.layout.miss_positions
    cached_vectors = {position: document_vectors[position] for position in hit_positions}
    provider_rows = [
        make_embedding(document_vectors[doc_position], index=local_index)
        for local_index, doc_position in zip(case.row_indices, case.row_doc_positions, strict=True)
    ]

    result: Any = None
    error: MalformedProviderResponseError | None = None
    try:
        result = reference_merge(
            n_docs=len(DOC_IDS),
            hit_positions=hit_positions,
            miss_positions=miss_positions,
            cached_vectors=cached_vectors,
            provider_rows=provider_rows,
        )
    except MalformedProviderResponseError as exc:
        error = exc

    record: dict[str, Any] = {
        **case.to_dict(),
        "rejected": error is not None,
        "error_category": error.category if error is not None else None,
        "error_message": str(error) if error is not None else None,
        "partial_output": result is not None,
    }
    return record


def collect_evidence() -> dict[str, Any]:
    """Run the real experiment and return JSON-serialisable evidence documents."""

    document_vectors = document_vector_lists()
    upstream = run_upstream_reproducer()
    scenarios = [
        run_scenario(scenario, document_vectors) for scenario in enumerate_scenarios(N_DOCS)
    ]
    malformed_records = [
        run_malformed_case(case, document_vectors) for case in generate_malformed_cases(N_DOCS)
    ]

    scenarios_payload = {
        "schema": "missindex.scenarios/v1",
        "litellm_version": litellm_version(),
        "doc_ids": list(DOC_IDS),
        "document_vectors": document_vectors,
        "scenarios": scenarios,
    }
    malformed_payload = {
        "schema": "missindex.malformed/v1",
        "total_cases": len(malformed_records),
        "cases": malformed_records,
    }
    return {
        "upstream": upstream,
        "scenarios": scenarios_payload,
        "malformed": malformed_payload,
    }
