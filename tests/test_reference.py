"""Reference merger tests: validation before translated ownership."""

from __future__ import annotations

import pytest

from missindex.reference import (
    MalformedProviderResponseError,
    classify_provider_indices,
    reference_merge,
    validate_layout,
)
from missindex.vectors import DOC_IDS, document_vector_lists


def _provider_rows(
    miss_positions: list[int],
    permutation: list[int],
    vectors: list[list[float]],
) -> list[dict[str, object]]:
    return [
        {
            "index": local_index,
            "embedding": [float(component) for component in vectors[miss_positions[local_index]]],
        }
        for local_index in permutation
    ]


def test_reference_merge_order_independent_for_sample_layout() -> None:
    vectors = document_vector_lists()
    hits = [0, 3]
    misses = [1, 2, 4]
    cached = {position: vectors[position] for position in hits}
    provider_rows = _provider_rows(misses, [2, 0, 1], vectors)
    result = reference_merge(
        n_docs=5,
        hit_positions=hits,
        miss_positions=misses,
        cached_vectors=cached,
        provider_rows=provider_rows,
    )
    assert list(result.indices) == [0, 1, 2, 3, 4]
    assert [list(row["embedding"]) for row in result.rows] == vectors
    assert [list(vector) for vector in result.vectors] == vectors


def test_reference_merge_translates_local_indices_to_original_positions() -> None:
    vectors = document_vector_lists()
    hits = [1, 4]
    misses = [0, 2, 3]
    cached = {position: vectors[position] for position in hits}
    provider_rows = _provider_rows(misses, [1, 2, 0], vectors)
    result = reference_merge(
        n_docs=5,
        hit_positions=hits,
        miss_positions=misses,
        cached_vectors=cached,
        provider_rows=provider_rows,
    )
    assert list(result.indices) == [0, 1, 2, 3, 4]
    assert result.vectors[0] == vectors[0]
    assert result.vectors[1] == vectors[1]
    assert result.vectors[2] == vectors[2]
    assert result.vectors[3] == vectors[3]
    assert result.vectors[4] == vectors[4]
    assert all(row["index"] == position for position, row in enumerate(result.rows))


def test_reference_merge_does_not_mutate_provider_rows() -> None:
    vectors = document_vector_lists()
    provider_rows = _provider_rows([1, 3, 4], [2, 0, 1], vectors)
    snapshot = [dict(row) for row in provider_rows]
    reference_merge(
        n_docs=5,
        hit_positions=[0, 2],
        miss_positions=[1, 3, 4],
        cached_vectors={0: vectors[0], 2: vectors[2]},
        provider_rows=provider_rows,
    )
    assert provider_rows == snapshot


@pytest.mark.parametrize(
    ("indices", "category"),
    [
        ([0, 0, 2], "duplicate-index"),
        ([0, 2], "missing-row"),
        ([0, 1, 3], "out-of-range"),
        ([0, 1, -1], "out-of-range"),
    ],
)
def test_reference_merge_rejects_malformed_provider_rows_without_result(
    indices: list[int], category: str
) -> None:
    vectors = document_vector_lists()
    provider_rows = [
        {"index": index, "embedding": vectors[position]} for position, index in enumerate(indices)
    ]
    with pytest.raises(MalformedProviderResponseError) as excinfo:
        reference_merge(
            n_docs=5,
            hit_positions=[0, 1],
            miss_positions=[2, 3, 4],
            cached_vectors={0: vectors[0], 1: vectors[1]},
            provider_rows=provider_rows,
        )
    assert excinfo.value.category == category


def test_classify_provider_indices_rejects_bool_and_missing_rows() -> None:
    category, _ = classify_provider_indices([{"index": True}], 1)
    assert category == "out-of-range"
    category, _ = classify_provider_indices([], 1)
    assert category == "missing-row"
    category, _ = classify_provider_indices([{"index": 0}, {"index": 1}], 2)
    assert category is None


def test_validate_layout_rejects_overlap_or_bad_partition() -> None:
    vectors = document_vector_lists()
    with pytest.raises(ValueError):
        validate_layout(5, [0, 1], [1, 2, 3, 4], {0: vectors[0], 1: vectors[1]})
    with pytest.raises(ValueError):
        validate_layout(5, [0, 1], [2, 3], {0: vectors[0], 1: vectors[1]})
    with pytest.raises(ValueError):
        validate_layout(5, [0, 1], [2, 3, 4], {0: vectors[0]})
    assert DOC_IDS[0] == "doc-0"
