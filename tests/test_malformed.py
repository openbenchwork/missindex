"""Malformed case generation and atomic refusal tests."""

from __future__ import annotations

from collections import Counter

import pytest

from missindex.ingest import apply_position_only_repair
from missindex.malformed import generate_malformed_cases, malformed_case_rows
from missindex.reference import MalformedProviderResponseError, reference_merge
from missindex.vectors import document_vector_lists


def test_60_malformed_cases_with_20_each_category() -> None:
    cases = generate_malformed_cases()
    assert len(cases) == 60
    assert len({case.case_id for case in cases}) == 60
    assert Counter(case.category for case in cases) == {
        "duplicate-index": 20,
        "missing-row": 20,
        "out-of-range": 20,
    }
    for case in cases:
        assert 0 < len(case.layout.hit_positions) < 5
        assert len(case.layout.hit_positions) + len(case.layout.miss_positions) == 5
        expected = case.layout.miss_count
        if case.category == "duplicate-index":
            assert len(case.row_indices) == expected
            assert len(set(case.row_indices)) < len(case.row_indices)
            assert all(0 <= index < expected for index in case.row_indices)
        elif case.category == "missing-row":
            assert len(case.row_indices) == expected - 1
            assert sorted(case.row_indices) == list(range(expected - 1))
        else:
            assert len(case.row_indices) == expected
            assert any(index < 0 or index >= expected for index in case.row_indices)


def test_all_60_malformed_cases_rejected_with_no_partial_output() -> None:
    vectors = document_vector_lists()
    partial_outputs = 0
    rejected = 0
    for case in generate_malformed_cases():
        rows = malformed_case_rows(case, vectors)
        result = None
        with pytest.raises(MalformedProviderResponseError) as excinfo:
            result = reference_merge(
                n_docs=5,
                hit_positions=list(case.layout.hit_positions),
                miss_positions=list(case.layout.miss_positions),
                cached_vectors={
                    position: vectors[position] for position in case.layout.hit_positions
                },
                provider_rows=rows,
            )
        assert excinfo.value.category == case.category
        assert result is None
        rejected += 1
        if result is not None:
            partial_outputs += 1
    assert rejected == 60
    assert partial_outputs == 0


def test_malformed_rows_keep_vectors_but_mutate_index_shape() -> None:
    vectors = document_vector_lists()
    cases = generate_malformed_cases()
    duplicate = cases[0]
    rows = malformed_case_rows(duplicate, vectors)
    assert len(rows) == duplicate.layout.miss_count
    assert len({row["index"] for row in rows}) < len(rows)
    assert rows[0]["embedding"] == vectors[duplicate.layout.miss_positions[0]]
    missing = next(case for case in cases if case.category == "missing-row")
    missing_rows = malformed_case_rows(missing, vectors)
    assert len(missing_rows) == missing.layout.miss_count - 1
    out_of_range = next(case for case in cases if case.category == "out-of-range")
    oor_rows = malformed_case_rows(out_of_range, vectors)
    assert any(
        row["index"] < 0 or row["index"] >= out_of_range.layout.miss_count for row in oor_rows
    )
    # Position-only repair is irrelevant to refusal, but confirms row mutation works.
    assert [row["index"] for row in apply_position_only_repair(rows)] == list(range(len(rows)))
