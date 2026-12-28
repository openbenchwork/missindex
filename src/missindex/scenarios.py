"""Enumeration of partial cache-hit layouts and provider response permutations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations

from .vectors import N_DOCS


@dataclass(frozen=True)
class Layout:
    """A nonempty proper subset of documents served from cache."""

    hit_positions: tuple[int, ...]
    miss_positions: tuple[int, ...]

    @property
    def layout_id(self) -> str:
        hits = ",".join(str(position) for position in self.hit_positions)
        return f"hits={hits}"

    @property
    def miss_count(self) -> int:
        return len(self.miss_positions)


@dataclass(frozen=True)
class Scenario:
    """One cache-hit layout plus one ordering of the provider miss response.

    ``permutation`` lists provider-local indices in the order in which the
    provider returned the rows. Each row keeps the local index of the sub-batch
    input it represents; only the response list order changes.
    """

    layout: Layout
    permutation: tuple[int, ...]

    @property
    def scenario_id(self) -> str:
        perm = ",".join(str(value) for value in self.permutation)
        return f"{self.layout.layout_id}|perm={perm}"

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "layout_id": self.layout.layout_id,
            "hit_positions": list(self.layout.hit_positions),
            "miss_positions": list(self.layout.miss_positions),
            "permutation": list(self.permutation),
        }


def enumerate_layouts(n_docs: int = N_DOCS) -> list[Layout]:
    """Enumerate all nonempty proper cache-hit subsets in deterministic order."""

    layouts: list[Layout] = []
    positions = range(n_docs)
    for hit_count in range(1, n_docs):
        for hits in combinations(positions, hit_count):
            hit_set = set(hits)
            misses = tuple(position for position in positions if position not in hit_set)
            layouts.append(Layout(hit_positions=tuple(hits), miss_positions=misses))
    return layouts


def enumerate_scenarios(n_docs: int = N_DOCS) -> list[Scenario]:
    """Enumerate every layout/permutation pair: 30 layouts and 205 scenarios for N=5."""

    scenarios: list[Scenario] = []
    for layout in enumerate_layouts(n_docs):
        for order in permutations(range(layout.miss_count)):
            scenarios.append(Scenario(layout=layout, permutation=tuple(order)))
    return scenarios
