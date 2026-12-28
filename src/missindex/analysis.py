"""Recompute gate metrics from raw checked-in evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import permutations
from typing import Any

from .litellm_merge import HELPER_QUALNAME, UPSTREAM_DOCUMENTED_INDICES
from .scenarios import enumerate_layouts
from .vectors import DOC_IDS, N_DOCS, document_vector_lists, vectors_equal

PINNED_LITELLM_VERSION = "1.86.2"
MALFORMED_CATEGORIES = ("duplicate-index", "missing-row", "out-of-range")


def _ownership_misassigned(
    vectors: Any,
    expected_vectors: Sequence[list[float]],
) -> int:
    """Count document positions whose stored vector is missing or does not match."""

    if not isinstance(vectors, list) or len(vectors) != len(expected_vectors):
        return len(expected_vectors)
    misassigned = 0
    for vector, expected in zip(vectors, expected_vectors, strict=True):
        if not isinstance(vector, list) or not vectors_equal(vector, expected):
            misassigned += 1
    return misassigned


def _index_list_matches(indices: Any, expected: Sequence[int]) -> bool:
    return (
        isinstance(indices, list)
        and len(indices) == len(expected)
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value == wanted
            for value, wanted in zip(indices, expected, strict=True)
        )
    )


def analyze_coverage(scenarios_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Check that evidence covers every expected layout/permutation scenario."""

    layouts = enumerate_layouts(N_DOCS)
    expectations = {
        (layout.hit_positions, order): layout
        for layout in layouts
        for order in permutations(range(layout.miss_count))
    }
    expected_count = len(expectations)
    expected_vectors = document_vector_lists()

    payload = scenarios_payload if isinstance(scenarios_payload, Mapping) else {}
    records = payload.get("scenarios")
    if not isinstance(records, list):
        records = []

    document_ok = (
        list(payload.get("doc_ids", [])) == list(DOC_IDS)
        and isinstance(payload.get("document_vectors"), list)
        and len(payload["document_vectors"]) == N_DOCS
        and all(
            isinstance(vector, list) and vectors_equal(vector, expected)
            for vector, expected in zip(payload["document_vectors"], expected_vectors, strict=False)
        )
    )

    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    duplicates = 0
    invalid = 0
    for record in records:
        if not isinstance(record, Mapping):
            invalid += 1
            continue
        try:
            hits = tuple(record["hit_positions"])
            misses = tuple(record["miss_positions"])
            order = tuple(record["permutation"])
        except (KeyError, TypeError):
            invalid += 1
            continue
        if not all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in hits + misses + order
        ):
            invalid += 1
            continue
        key = (hits, order)
        layout = expectations.get(key)
        if (
            layout is None
            or misses != layout.miss_positions
            or len(order) != layout.miss_count
            or sorted(order) != list(range(layout.miss_count))
            or not isinstance(record.get("litellm_indices"), list)
            or not isinstance(record.get("litellm_vectors"), list)
            or not isinstance(record.get("reference_merge"), Mapping)
            or not isinstance(record.get("position_only_repair"), Mapping)
        ):
            invalid += 1
            continue
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)

    present_layouts = {hits for hits, _ in seen}
    expected_layouts = {layout.hit_positions for layout in layouts}
    return {
        "partial_hit_layouts": len(present_layouts & expected_layouts),
        "valid_scenarios": len(seen),
        "expected_scenarios": expected_count,
        "coverage_complete": bool(
            document_ok
            and seen == set(expectations)
            and duplicates == 0
            and invalid == 0
            and len(records) == expected_count
        ),
        "duplicate_scenarios": duplicates,
        "invalid_scenarios": invalid,
        "missing_scenarios": expected_count - len(seen),
        "document_vectors_match": document_ok,
    }


def analyze_scenarios(scenarios_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Recompute helper failures, repair ownership and ingestion outcomes."""

    expected_vectors = document_vector_lists()
    payload = scenarios_payload if isinstance(scenarios_payload, Mapping) else {}
    records = payload.get("scenarios")
    if not isinstance(records, list):
        records = []
    record_dicts = [record for record in records if isinstance(record, Mapping)]

    layouts = enumerate_layouts(N_DOCS)
    failing_layouts = 0
    missing_canonical = 0
    clean_layouts: list[str] = []
    per_layout: dict[str, dict[str, Any]] = {}
    for layout in layouts:
        canonical_order = list(range(layout.miss_count))
        canonical = None
        for record in record_dicts:
            if (
                record.get("hit_positions") == list(layout.hit_positions)
                and record.get("permutation") == canonical_order
            ):
                canonical = record
                break
        layout_records = [
            record
            for record in record_dicts
            if record.get("hit_positions") == list(layout.hit_positions)
            and record.get("miss_positions") == list(layout.miss_positions)
        ]
        repair_wrong = 0
        litellm_wrong_vectors = 0
        strict_rejected = 0
        reference_correct = 0
        for record in layout_records:
            repair = record.get("position_only_repair")
            if isinstance(repair, Mapping):
                repair_vectors = repair.get("vectors")
                if _ownership_misassigned(repair_vectors, expected_vectors) > 0:
                    repair_wrong += 1
            litellm_vectors = record.get("litellm_vectors")
            if _ownership_misassigned(litellm_vectors, expected_vectors) > 0:
                litellm_wrong_vectors += 1
            strict = record.get("strict_ingest")
            if isinstance(strict, Mapping) and strict.get("accepted") is not True:
                strict_rejected += 1
            reference = record.get("reference_merge")
            if isinstance(reference, Mapping):
                ref_ok = _index_list_matches(reference.get("indices"), list(range(N_DOCS)))
                ref_misassigned = _ownership_misassigned(reference.get("vectors"), expected_vectors)
                if ref_ok and ref_misassigned == 0:
                    reference_correct += 1
        if canonical is None:
            missing_canonical += 1
            canonical_indices: list[int] = []
            canonical_failing = True
        else:
            canonical_indices = canonical.get("litellm_indices", [])
            canonical_vectors = canonical.get("litellm_vectors")
            canonical_failing = bool(
                not _index_list_matches(canonical_indices, list(range(N_DOCS)))
                or _ownership_misassigned(canonical_vectors, expected_vectors) > 0
            )
        if canonical_failing:
            failing_layouts += 1
        else:
            clean_layouts.append(layout.layout_id)
        per_layout[layout.layout_id] = {
            "hit_positions": list(layout.hit_positions),
            "miss_positions": list(layout.miss_positions),
            "scenario_count": len(layout_records),
            "canonical_indices": canonical_indices,
            "canonical_failing": canonical_failing,
            "position_only_repair_wrong_vector_scenarios": repair_wrong,
            "litellm_wrong_vector_scenarios": litellm_wrong_vectors,
            "strict_rejected_scenarios": strict_rejected,
            "reference_correct_scenarios": reference_correct,
        }

    unique_indices_wrong_vectors = 0
    litellm_wrong_vector_scenarios = 0
    reference_correct_scenarios = 0
    reference_misassigned_vectors = 0
    reference_index_valid_scenarios = 0
    positional_correct = 0
    index_aware_complete = 0
    index_aware_correct = 0
    index_aware_duplicates = 0
    index_aware_missing = 0
    index_aware_out_of_range = 0
    strict_accepted = 0
    strict_correct = 0
    strict_rejected = 0
    strict_error_categories: dict[str, int] = {}

    for record in record_dicts:
        repair = record.get("position_only_repair")
        if isinstance(repair, Mapping):
            repair_indices = repair.get("indices")
            unique_complete = (
                isinstance(repair_indices, list)
                and len(repair_indices) == N_DOCS
                and sorted(repair_indices) == list(range(N_DOCS))
                and len(set(repair_indices)) == N_DOCS
            )
            repair_misassigned = _ownership_misassigned(repair.get("vectors"), expected_vectors)
            if unique_complete and repair_misassigned > 0:
                unique_indices_wrong_vectors += 1

        if _ownership_misassigned(record.get("litellm_vectors"), expected_vectors) > 0:
            litellm_wrong_vector_scenarios += 1

        reference = record.get("reference_merge")
        if isinstance(reference, Mapping):
            indices_ok = _index_list_matches(reference.get("indices"), list(range(N_DOCS)))
            misassigned = _ownership_misassigned(reference.get("vectors"), expected_vectors)
            reference_misassigned_vectors += misassigned
            if indices_ok:
                reference_index_valid_scenarios += 1
            if indices_ok and misassigned == 0 and reference.get("vectors") is not None:
                reference_correct_scenarios += 1

        positional = record.get("positional_ingest")
        if isinstance(positional, Mapping):
            positional_vectors = positional.get("vectors_by_doc")
            if isinstance(positional_vectors, Mapping):
                misassigned = 0
                for position, doc_id in enumerate(DOC_IDS):
                    vector = positional_vectors.get(doc_id)
                    if not isinstance(vector, list) or not vectors_equal(
                        vector, expected_vectors[position]
                    ):
                        misassigned += 1
                if positional.get("complete") is True and misassigned == 0:
                    positional_correct += 1

        index_aware = record.get("index_aware_ingest")
        if isinstance(index_aware, Mapping):
            idx_vectors = index_aware.get("vectors_by_doc")
            misassigned = 0
            if isinstance(idx_vectors, Mapping):
                for position, doc_id in enumerate(DOC_IDS):
                    vector = idx_vectors.get(doc_id)
                    if not isinstance(vector, list) or not vectors_equal(
                        vector, expected_vectors[position]
                    ):
                        misassigned += 1
            else:
                misassigned = N_DOCS
            complete = index_aware.get("complete") is True
            if complete:
                index_aware_complete += 1
            if complete and misassigned == 0:
                index_aware_correct += 1
            if index_aware.get("duplicate_indices"):
                index_aware_duplicates += 1
            if index_aware.get("missing_doc_ids"):
                index_aware_missing += 1
            if index_aware.get("out_of_range_indices"):
                index_aware_out_of_range += 1

        strict = record.get("strict_ingest")
        if isinstance(strict, Mapping):
            if strict.get("accepted") is True:
                strict_accepted += 1
                if strict.get("correct") is True:
                    strict_correct += 1
            else:
                strict_rejected += 1
                category = str(strict.get("error_category"))
                strict_error_categories[category] = strict_error_categories.get(category, 0) + 1

    return {
        "failing_layouts": failing_layouts,
        "missing_canonical_layouts": missing_canonical,
        "clean_layouts": sorted(clean_layouts),
        "unique_indices_wrong_vectors": unique_indices_wrong_vectors,
        "litellm_wrong_vector_scenarios": litellm_wrong_vector_scenarios,
        "repair": {
            "correct_scenarios": reference_correct_scenarios,
            "misassigned_vectors": reference_misassigned_vectors,
            "index_valid_scenarios": reference_index_valid_scenarios,
        },
        "ingestion": {
            "positional_correct": positional_correct,
            "index_aware_complete": index_aware_complete,
            "index_aware_correct": index_aware_correct,
            "index_aware_duplicate_cases": index_aware_duplicates,
            "index_aware_missing_cases": index_aware_missing,
            "index_aware_out_of_range_cases": index_aware_out_of_range,
            "strict_accepted": strict_accepted,
            "strict_correct": strict_correct,
            "strict_rejected": strict_rejected,
            "strict_error_categories": dict(sorted(strict_error_categories.items())),
        },
        "per_layout": per_layout,
    }


def analyze_upstream(upstream: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = upstream if isinstance(upstream, Mapping) else {}
    actual = payload.get("actual_indices")
    batch_size = payload.get("batch_size")
    cache_positions = payload.get("cache_positions")
    provider_indices = payload.get("provider_local_indices")
    pinned = bool(
        payload.get("litellm_version") == PINNED_LITELLM_VERSION
        and payload.get("helper") == HELPER_QUALNAME
    )
    fixture_valid = bool(
        batch_size == 8 and cache_positions == [1, 4] and provider_indices == list(range(6))
    )
    documented = list(UPSTREAM_DOCUMENTED_INDICES)
    expected_identity = list(range(8))
    reproduces = bool(
        pinned
        and fixture_valid
        and isinstance(actual, list)
        and actual == documented
        and actual != expected_identity
    )
    return {
        "upstream_reproducer": reproduces,
        "pinned_litellm_ok": pinned,
        "actual_indices": actual if isinstance(actual, list) else [],
        "documented_upstream_indices": documented,
        "expected_indices": expected_identity,
        "litellm_version": payload.get("litellm_version"),
    }


def analyze_malformed(malformed_payload: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = malformed_payload if isinstance(malformed_payload, Mapping) else {}
    cases = payload.get("cases")
    if not isinstance(cases, list):
        cases = []
    category_counts = {category: 0 for category in MALFORMED_CATEGORIES}
    rejected = 0
    partial_outputs = 0
    rejected_by_category = {category: 0 for category in MALFORMED_CATEGORIES}
    partial_outputs_by_category = {category: 0 for category in MALFORMED_CATEGORIES}
    for case in cases:
        if not isinstance(case, Mapping):
            partial_outputs += 1
            continue
        category = case.get("category")
        if category in category_counts:
            category_counts[category] += 1
        case_rejected = (
            case.get("rejected") is True
            and case.get("error_category") == category
            and category in category_counts
        )
        if case_rejected:
            rejected += 1
            rejected_by_category[category] += 1
        if case.get("partial_output") is not False:
            partial_outputs += 1
            if category in partial_outputs_by_category:
                partial_outputs_by_category[category] += 1
    return {
        "rejected": rejected,
        "partial_outputs": partial_outputs,
        "total_cases": len(cases),
        "duplicate_index": category_counts["duplicate-index"],
        "missing_row": category_counts["missing-row"],
        "out_of_range": category_counts["out-of-range"],
        "rejected_duplicate_index": rejected_by_category["duplicate-index"],
        "rejected_missing_row": rejected_by_category["missing-row"],
        "rejected_out_of_range": rejected_by_category["out-of-range"],
        "partial_outputs_duplicate_index": partial_outputs_by_category["duplicate-index"],
        "partial_outputs_missing_row": partial_outputs_by_category["missing-row"],
        "partial_outputs_out_of_range": partial_outputs_by_category["out-of-range"],
    }


def summarize_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    scenarios_payload = evidence.get("scenarios")
    upstream_payload = evidence.get("upstream")
    malformed_payload = evidence.get("malformed")
    coverage = analyze_coverage(scenarios_payload)
    scenario_stats = analyze_scenarios(scenarios_payload)
    upstream_stats = analyze_upstream(upstream_payload)
    malformed_stats = analyze_malformed(malformed_payload)
    per_layout = scenario_stats.pop("per_layout")
    return {
        "partial_hit_layouts": coverage["partial_hit_layouts"],
        "valid_scenarios": coverage["valid_scenarios"],
        "coverage": coverage,
        "upstream_reproducer": upstream_stats["upstream_reproducer"],
        "upstream": upstream_stats,
        "failing_layouts": scenario_stats["failing_layouts"],
        "unique_indices_wrong_vectors": scenario_stats["unique_indices_wrong_vectors"],
        "repair": scenario_stats["repair"],
        "malformed": malformed_stats,
        "ingestion": scenario_stats["ingestion"],
        "litellm_wrong_vector_scenarios": scenario_stats["litellm_wrong_vector_scenarios"],
        "missing_canonical_layouts": scenario_stats["missing_canonical_layouts"],
        "clean_layouts": scenario_stats["clean_layouts"],
        "per_layout": per_layout,
    }
