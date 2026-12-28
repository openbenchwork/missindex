"""Bridge to the real pinned LiteLLM embedding-cache merge helper.

All LiteLLM imports happen lazily inside functions so offline modules and
tests can import missindex helpers without importing LiteLLM. Runtime uses
native ``Embedding`` / ``EmbeddingResponse`` objects and bypasses
``LLMCachingHandler.__init__`` exactly as the upstream issue reproducer does,
so no HTTP, Redis, credentials or global cache configuration are involved.
"""

from __future__ import annotations

import importlib.metadata
import platform
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from .rows import row_index, row_vector

HELPER_QUALNAME = "LLMCachingHandler._combine_cached_embedding_response_with_api_result"
FIXED_START = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
FIXED_END = FIXED_START + timedelta(milliseconds=1)

UPSTREAM_BATCH_SIZE = 8
UPSTREAM_CACHE_POSITIONS = (1, 4)
UPSTREAM_PROVIDER_INDICES = tuple(range(6))
UPSTREAM_DOCUMENTED_INDICES = (0, 1, 1, 2, 4, 3, 4, 5)


def litellm_version() -> str:
    return importlib.metadata.version("litellm")


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def make_embedding(vector: Sequence[float], index: int) -> Any:
    from litellm.types.utils import Embedding

    return Embedding(
        embedding=[float(component) for component in vector],
        index=int(index),
        object="embedding",
    )


def make_embedding_response(rows: list[Any], model: str = "missindex-synthetic") -> Any:
    from litellm.types.utils import EmbeddingResponse

    return EmbeddingResponse(model=model, data=rows, object="list")


def build_cached_layout_response(
    hit_positions: Sequence[int],
    document_vectors: Sequence[Sequence[float]],
    n_docs: int,
    model: str = "missindex-synthetic",
) -> Any:
    """Build the cached response shape produced before the provider call.

    Cache hits already carry position-based indices; cache misses are ``None``
    markers in the same list, matching LiteLLM's partial-hit code path.
    """

    hit_set = set(hit_positions)
    rows: list[Any] = []
    for position in range(n_docs):
        if position in hit_set:
            rows.append(make_embedding(document_vectors[position], index=position))
        else:
            rows.append(None)
    return make_embedding_response(rows, model=model)


def build_provider_response(
    miss_positions: Sequence[int],
    document_vectors: Sequence[Sequence[float]],
    permutation: Sequence[int],
    model: str = "missindex-synthetic",
) -> Any:
    """Build a native provider response for the miss sub-batch.

    Provider-local index ``local`` identifies miss position
    ``miss_positions[local]``. ``permutation`` is the response list order: each
    returned row keeps its own provider-local index while rows may be reordered.
    """

    rows = []
    for local_index in permutation:
        original_position = miss_positions[local_index]
        rows.append(make_embedding(document_vectors[original_position], index=local_index))
    return make_embedding_response(rows, model=model)


def merge_partial_cache(
    cached_response: Any,
    provider_response: Any,
) -> Any:
    """Invoke the real pinned LiteLLM helper directly with native objects."""

    from litellm.caching.caching_handler import (
        CachingHandlerResponse,
        LLMCachingHandler,
    )

    handler = LLMCachingHandler.__new__(LLMCachingHandler)
    handler_response = CachingHandlerResponse(final_embedding_cached_response=cached_response)
    merged = handler._combine_cached_embedding_response_with_api_result(
        _caching_handler_response=handler_response,
        embedding_response=provider_response,
        start_time=FIXED_START,
        end_time=FIXED_END,
    )
    if merged is None:
        raise RuntimeError("LiteLLM merge helper returned None")
    return merged


def extract_response_rows(rows: Sequence[Any]) -> tuple[list[int], list[list[float]]]:
    indices: list[int] = []
    vectors: list[list[float]] = []
    for row in rows:
        index = row_index(row)
        vector = row_vector(row)
        if not isinstance(index, int) or isinstance(index, bool) or vector is None:
            raise ValueError(f"unexpected merged row shape: {row!r}")
        indices.append(index)
        vectors.append(vector)
    return indices, vectors


def run_upstream_reproducer() -> dict[str, Any]:
    """Reproduce the upstream eight-item, two-hit example on the pinned helper."""

    batch_size = UPSTREAM_BATCH_SIZE
    cache_positions = list(UPSTREAM_CACHE_POSITIONS)
    hit_set = set(cache_positions)

    cached_rows: list[Any] = []
    for position in range(batch_size):
        if position in hit_set:
            cached_rows.append(make_embedding([100.0 + position], index=position))
        else:
            cached_rows.append(None)
    cached_response = make_embedding_response(cached_rows)

    provider_rows = [
        make_embedding([200.0 + index], index=index) for index in UPSTREAM_PROVIDER_INDICES
    ]
    provider_response = make_embedding_response(provider_rows)

    merged = merge_partial_cache(cached_response, provider_response)
    actual_indices, actual_vectors = extract_response_rows(merged.data)

    expected_vectors: list[list[float]] = []
    for position in range(batch_size):
        if position in hit_set:
            expected_vectors.append([100.0 + position])
        else:
            local_index = sum(1 for miss in range(position) if miss not in hit_set)
            expected_vectors.append([200.0 + local_index])

    return {
        "schema": "missindex.upstream/v1",
        "litellm_version": litellm_version(),
        "environment": {
            "python": platform.python_version(),
            "numpy": package_version("numpy"),
            "pytest": package_version("pytest"),
            "litellm": litellm_version(),
        },
        "helper": HELPER_QUALNAME,
        "module_file": "litellm/caching/caching_handler.py",
        "batch_size": batch_size,
        "cache_positions": cache_positions,
        "provider_local_indices": list(UPSTREAM_PROVIDER_INDICES),
        "expected_indices": list(range(batch_size)),
        "documented_upstream_indices": list(UPSTREAM_DOCUMENTED_INDICES),
        "actual_indices": actual_indices,
        "actual_vectors": actual_vectors,
        "expected_vectors": expected_vectors,
        "row_types": [type(row).__name__ for row in merged.data],
    }
