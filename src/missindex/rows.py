"""Small row accessors shared by ingestion, reference merge and evidence code."""

from __future__ import annotations

from typing import Any


def row_index(row: Any) -> Any:
    """Read the index from a native LiteLLM Embedding, dict or mapping-like row."""

    if isinstance(row, dict):
        return row.get("index")
    try:
        return row["index"]
    except (KeyError, TypeError, AttributeError):
        return getattr(row, "index", None)


def row_vector(row: Any) -> list[float] | None:
    """Read the embedding vector as a JSON-friendly list of floats."""

    if isinstance(row, dict):
        value = row.get("embedding")
    else:
        try:
            value = row["embedding"]
        except (KeyError, TypeError, AttributeError):
            value = getattr(row, "embedding", None)
    if value is None:
        return None
    if isinstance(value, str):
        return None
    return [float(component) for component in value]


def valid_index(index: Any) -> bool:
    """True only for real ints (bool excluded) within a caller-checked range later."""

    return isinstance(index, int) and not isinstance(index, bool)
