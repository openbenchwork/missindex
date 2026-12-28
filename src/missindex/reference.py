"""Reference embedding merger with strict provider-local index validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .rows import row_index, row_vector, valid_index


class MalformedProviderResponseError(ValueError):
    """Raised when provider-local indices are invalid; no output is produced."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class ReferenceMergeResult:
    """Translated merge output in original request positions."""

    rows: tuple[dict[str, Any], ...]
    indices: tuple[int, ...]
    vectors: tuple[list[float], ...]


def classify_provider_indices(
    provider_rows: Sequence[Any],
    expected_count: int,
) -> tuple[str | None, str | None]:
    """Validate provider-local indices before any translation attempts.

    Returns ``(category, message)`` for the first detected malformation, or
    ``(None, None)`` when the rows cover ``0..expected_count-1`` exactly once
    each. Categories are ``out-of-range``, ``missing-row`` and
    ``duplicate-index``.
    """

    indices: list[Any] = []
    for row in provider_rows:
        index = row_index(row)
        if not valid_index(index):
            return "out-of-range", f"non-integer provider index: {index!r}"
        if index < 0 or index >= expected_count:
            return (
                "out-of-range",
                f"provider index {index} outside 0..{expected_count - 1}",
            )
        indices.append(index)
    if len(provider_rows) != expected_count:
        return (
            "missing-row",
            f"expected {expected_count} provider rows, got {len(provider_rows)}",
        )
    if len(set(indices)) != len(indices):
        duplicates = sorted({index for index in indices if indices.count(index) > 1})
        return "duplicate-index", f"duplicate provider-local indices: {duplicates}"
    if set(indices) != set(range(expected_count)):
        return "missing-row", "provider-local indices do not cover the miss sub-batch"
    return None, None


def validate_layout(
    n_docs: int,
    hit_positions: Sequence[int],
    miss_positions: Sequence[int],
    cached_vectors: Mapping[int, Sequence[float]],
) -> None:
    """Validate that hits and misses partition ``0..n_docs-1``."""

    hits = list(hit_positions)
    misses = list(miss_positions)
    if len(hits) != len(set(hits)) or len(misses) != len(set(misses)):
        raise ValueError("hit/miss positions contain duplicates")
    if sorted(hits + misses) != list(range(n_docs)):
        raise ValueError("hit and miss positions must partition 0..n_docs-1")
    if set(cached_vectors) != set(hits):
        raise ValueError("cached_vectors must contain exactly the cache-hit positions")


def reference_merge(
    *,
    n_docs: int,
    hit_positions: Sequence[int],
    miss_positions: Sequence[int],
    cached_vectors: Mapping[int, Sequence[float]],
    provider_rows: Sequence[Any],
) -> ReferenceMergeResult:
    """Validate provider-local indices, translate them and assemble final rows.

    Validation and path construction happen before any result object is
    created. Provider-local index ``local`` maps to original request position
    ``miss_positions[local]``; cached rows stay at their original hit positions.
    Output rows are ordered by original request position with ``index`` equal to
    that position.
    """

    validate_layout(n_docs, hit_positions, miss_positions, cached_vectors)
    expected_count = len(miss_positions)

    category, message = classify_provider_indices(provider_rows, expected_count)
    if category is not None:
        raise MalformedProviderResponseError(category, message or category)

    # Validation passed: now read vectors and translate provider-local indices.
    final_vectors: list[list[float] | None] = [None] * n_docs
    for position in hit_positions:
        final_vectors[position] = [float(component) for component in cached_vectors[position]]

    for row in provider_rows:
        local_index = row_index(row)
        vector = row_vector(row)
        if vector is None:
            raise MalformedProviderResponseError("missing-row", "provider row has no vector")
        original_position = miss_positions[local_index]
        if final_vectors[original_position] is not None:
            raise MalformedProviderResponseError(
                "duplicate-index",
                f"translated position {original_position} filled twice",
            )
        final_vectors[original_position] = vector

    if any(vector is None for vector in final_vectors):
        raise MalformedProviderResponseError("missing-row", "final request positions incomplete")

    vectors = [list(vector) for vector in final_vectors if vector is not None]
    rows = tuple(
        {"index": position, "embedding": vectors[position], "object": "embedding"}
        for position in range(n_docs)
    )
    indices = tuple(range(n_docs))
    if tuple(row["index"] for row in rows) != indices:
        raise MalformedProviderResponseError("out-of-range", "final indices are not 0..n_docs-1")
    return ReferenceMergeResult(rows=rows, indices=indices, vectors=tuple(vectors))
