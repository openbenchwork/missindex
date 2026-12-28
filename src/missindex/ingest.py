"""Downstream ingestion policies for embedding responses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .rows import row_index, row_vector, valid_index


class IngestValidationError(ValueError):
    """Raised when strict ingestion refuses a response before producing a mapping."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass
class IngestResult:
    """Ingestion outcome with enough detail to observe silent corruption."""

    policy: str
    mapping: dict[str, list[float]] = field(default_factory=dict)
    complete: bool = False
    duplicate_indices: list[int] = field(default_factory=list)
    missing_doc_ids: list[str] = field(default_factory=list)
    out_of_range_indices: list[int] = field(default_factory=list)
    error_category: str | None = None


def ingest_positional(doc_ids: Sequence[str], rows: Sequence[Any]) -> IngestResult:
    """Ingest rows by their list position, ignoring every row's ``index`` field."""

    if len(rows) != len(doc_ids):
        raise IngestValidationError(
            "missing-row",
            f"expected {len(doc_ids)} rows, got {len(rows)}",
        )
    mapping: dict[str, list[float]] = {}
    for doc_id, row in zip(doc_ids, rows, strict=True):
        vector = row_vector(row)
        if vector is None:
            raise IngestValidationError("missing-row", f"row for {doc_id} has no vector")
        mapping[doc_id] = vector
    return IngestResult(policy="positional", mapping=mapping, complete=True)


def ingest_index_aware(doc_ids: Sequence[str], rows: Sequence[Any]) -> IngestResult:
    """Place rows using their ``index`` field but tolerate collisions and gaps.

    Out-of-range indices are skipped, duplicate indices overwrite earlier rows
    (last-write-wins), and missing documents are left absent. This is the
    "looks index-aware but is not strict" policy that can silently accept
    malformed or drifted responses.
    """

    n_docs = len(doc_ids)
    mapping: dict[str, list[float]] = {}
    seen: set[int] = set()
    duplicates: list[int] = []
    out_of_range: list[int] = []
    for row in rows:
        index = row_index(row)
        vector = row_vector(row)
        if not valid_index(index) or index < 0 or index >= n_docs:
            if valid_index(index):
                out_of_range.append(index)
            else:
                out_of_range.append(-1)
            continue
        if index in seen:
            duplicates.append(index)
        seen.add(index)
        if vector is not None:
            mapping[doc_ids[index]] = vector
    missing = [doc_id for doc_id in doc_ids if doc_id not in mapping]
    return IngestResult(
        policy="index-aware",
        mapping=mapping,
        complete=not duplicates and not out_of_range and not missing,
        duplicate_indices=duplicates,
        missing_doc_ids=missing,
        out_of_range_indices=out_of_range,
    )


def strict_index_error(doc_ids: Sequence[str], rows: Sequence[Any]) -> str | None:
    """Return the first strict-validation failure category, or None if valid.

    Strict validation requires exactly ``len(doc_ids)`` rows, integer indices,
    every index inside ``0..N-1``, no duplicates and every position present.
    """

    n_docs = len(doc_ids)
    indices: list[Any] = []
    for row in rows:
        index = row_index(row)
        if not valid_index(index) or index < 0 or index >= n_docs:
            return "out-of-range"
        indices.append(index)
    if len(rows) != n_docs:
        return "missing-row"
    if len(set(indices)) != len(indices):
        return "duplicate-index"
    if set(indices) != set(range(n_docs)):
        return "missing-index"
    return None


def ingest_strict(doc_ids: Sequence[str], rows: Sequence[Any]) -> IngestResult:
    """Validate the entire response, then build the mapping atomically.

    Any duplicate, missing or out-of-range index raises before a mapping is
    returned, so no partial ingestion result exists for malformed input.
    """

    category = strict_index_error(doc_ids, rows)
    if category is not None:
        raise IngestValidationError(category, f"strict index validation failed: {category}")
    mapping: dict[str, list[float]] = {}
    for row in rows:
        index = row_index(row)
        vector = row_vector(row)
        if vector is None:
            raise IngestValidationError("missing-row", "row has no embedding vector")
        mapping[doc_ids[index]] = vector
    missing = [doc_id for doc_id in doc_ids if doc_id not in mapping]
    if missing:
        raise IngestValidationError("missing-row", f"missing rows for {missing}")
    return IngestResult(policy="strict", mapping=mapping, complete=True)


def apply_position_only_repair(rows: Sequence[Any]) -> list[Any]:
    """Mirror the upstream suggested one-line fix: rewrite indices to list positions.

    This deliberately ignores each provider row's own index and tags every row
    with where it happened to land in the merged list. It is used to expose
    repairs that restore unique indices while retaining wrong vector ownership.
    """

    repaired = list(rows)
    for position, row in enumerate(repaired):
        if isinstance(row, dict):
            row["index"] = position
        else:
            row["index"] = position
    return repaired
