"""Unit tests for synthetic document vectors."""

from __future__ import annotations

import numpy as np

from missindex.vectors import (
    DOC_IDS,
    N_DOCS,
    document_vector_lists,
    document_vectors,
    vectors_equal,
)


def test_five_document_ids_and_unique_vectors() -> None:
    assert len(DOC_IDS) == 5
    assert N_DOCS == 5
    vectors = document_vectors()
    assert len(vectors) == N_DOCS
    for index, vector in enumerate(vectors):
        assert isinstance(vector, np.ndarray)
        assert vector.shape == (N_DOCS,)
        assert float(vector.sum()) == 10.0 + index
        assert vector[index] == 10.0 + index
        assert int(np.count_nonzero(vector)) == 1
    for left in range(N_DOCS):
        for right in range(left + 1, N_DOCS):
            assert not vectors_equal(document_vector_lists()[left], document_vector_lists()[right])


def test_vector_lists_match_numpy_vectors_and_comparison() -> None:
    lists = document_vector_lists()
    vectors = document_vectors()
    assert len(lists) == N_DOCS
    for listed, vector in zip(lists, vectors, strict=True):
        assert listed == vector.tolist()
        assert vectors_equal(listed, vector.tolist())
    assert not vectors_equal(lists[0], lists[1])
    assert vectors_equal([10.0, 0.0, 0.0, 0.0, 0.0], lists[0])
    assert not vectors_equal([10.0000001, 0.0, 0.0, 0.0, 0.0], lists[0])
