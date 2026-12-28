"""Downstream ingestion policy tests."""

from __future__ import annotations

import pytest

from missindex.ingest import (
    IngestValidationError,
    apply_position_only_repair,
    ingest_index_aware,
    ingest_positional,
    ingest_strict,
)
from missindex.vectors import DOC_IDS, document_vector_lists


def _rows(order: list[int], vectors: list[list[float]]) -> list[dict[str, object]]:
    """Rows whose list order is ``order`` and whose index is the listed local id."""

    return [
        {"index": index, "embedding": [float(component) for component in vectors[index]]}
        for index in order
    ]


def test_positional_ingest_ignores_indices() -> None:
    vectors = document_vector_lists()
    rows = [
        {"index": 4, "embedding": vectors[4]},
        {"index": 3, "embedding": vectors[3]},
        {"index": 2, "embedding": vectors[2]},
        {"index": 1, "embedding": vectors[1]},
        {"index": 0, "embedding": vectors[0]},
    ]
    result = ingest_positional(DOC_IDS, rows)
    assert result.complete is True
    assert result.mapping["doc-0"] == vectors[4]
    assert result.mapping["doc-4"] == vectors[0]


def test_positional_ingest_rejects_wrong_row_count() -> None:
    vectors = document_vector_lists()
    with pytest.raises(IngestValidationError) as excinfo:
        ingest_positional(DOC_IDS, _rows([0, 1], vectors))
    assert excinfo.value.category == "missing-row"


def test_index_aware_places_by_index_and_reports_collisions() -> None:
    vectors = document_vector_lists()
    rows = [
        {"index": 2, "embedding": vectors[0]},
        {"index": 2, "embedding": vectors[2]},
        {"index": 4, "embedding": vectors[4]},
    ]
    result = ingest_index_aware(DOC_IDS, rows)
    assert result.complete is False
    assert result.duplicate_indices == [2]
    assert result.mapping["doc-2"] == vectors[2]
    assert result.mapping["doc-4"] == vectors[4]
    assert result.missing_doc_ids == ["doc-0", "doc-1", "doc-3"]


def test_index_aware_reports_out_of_range_and_non_integer() -> None:
    vectors = document_vector_lists()
    rows = [
        {"index": 5, "embedding": vectors[0]},
        {"index": -1, "embedding": vectors[1]},
        {"index": True, "embedding": vectors[2]},
        {"index": 0, "embedding": vectors[0]},
    ]
    result = ingest_index_aware(DOC_IDS, rows)
    assert result.out_of_range_indices == [5, -1, -1]
    assert result.complete is False
    assert result.mapping == {"doc-0": vectors[0]}


def test_strict_ingest_accepts_out_of_order_complete_indices() -> None:
    vectors = document_vector_lists()
    rows = _rows([4, 2, 0, 3, 1], vectors)
    result = ingest_strict(DOC_IDS, rows)
    assert result.complete is True
    for position, doc_id in enumerate(DOC_IDS):
        assert result.mapping[doc_id] == vectors[position]


@pytest.mark.parametrize(
    ("indices", "category"),
    [
        ([0, 0, 2, 3, 4], "duplicate-index"),
        ([0, 1, 2, 3], "missing-row"),
        ([0, 1, 2, 3, 5], "out-of-range"),
    ],
)
def test_strict_ingest_rejects_malformed_responses_atomically(
    indices: list[int], category: str
) -> None:
    vectors = document_vector_lists()
    rows = [
        {"index": index, "embedding": vectors[position]} for position, index in enumerate(indices)
    ]
    with pytest.raises(IngestValidationError) as excinfo:
        ingest_strict(DOC_IDS, rows)
    assert excinfo.value.category == category


def test_position_only_repair_makes_indices_unique_but_keeps_order() -> None:
    vectors = document_vector_lists()
    rows = _rows([2, 0, 1], vectors)
    repaired = apply_position_only_repair(rows)
    assert [row["index"] for row in repaired] == [0, 1, 2]
    assert [row["embedding"] for row in repaired] == [vectors[2], vectors[0], vectors[1]]
