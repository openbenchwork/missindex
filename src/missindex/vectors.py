"""Deterministic synthetic document IDs and uniquely identifiable vectors."""

from __future__ import annotations

import numpy as np

DOC_IDS: tuple[str, ...] = ("doc-0", "doc-1", "doc-2", "doc-3", "doc-4")
N_DOCS = len(DOC_IDS)


def document_vectors() -> list[np.ndarray]:
    """Return one scaled one-hot vector per document (all distinct and nonzero).

    Document ``i`` gets ``(10 + i) * e_i`` in 5 dimensions. Every vector is
    uniquely identifiable by inspection and exact float equality, so a vector
    found under the wrong document position is unambiguous.
    """

    basis = np.eye(N_DOCS, dtype=np.float64)
    scales = np.arange(10.0, 10.0 + N_DOCS, dtype=np.float64)
    return [basis[i] * scales[i] for i in range(N_DOCS)]


def document_vector_lists() -> list[list[float]]:
    """Return the synthetic vectors as plain JSON-serialisable lists."""

    return [vector.tolist() for vector in document_vectors()]


def vectors_equal(left: list[float], right: list[float]) -> bool:
    """Exact numeric comparison for deterministic synthetic vectors."""

    return bool(
        np.array_equal(
            np.asarray(left, dtype=np.float64),
            np.asarray(right, dtype=np.float64),
        )
    )
