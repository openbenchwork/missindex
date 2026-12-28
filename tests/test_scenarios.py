"""Enumeration tests for five-item partial-hit layouts and permutations."""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from math import factorial

from missindex.scenarios import enumerate_layouts, enumerate_scenarios


def test_all_30_nonempty_proper_layouts() -> None:
    layouts = enumerate_layouts()
    assert len(layouts) == 30
    seen: set[tuple[int, ...]] = set()
    for layout in layouts:
        hits = layout.hit_positions
        misses = layout.miss_positions
        assert 0 < len(hits) < 5
        assert hits == tuple(sorted(hits))
        assert misses == tuple(sorted(misses))
        assert set(hits).isdisjoint(misses)
        assert sorted(hits + misses) == [0, 1, 2, 3, 4]
        assert hits not in seen
        seen.add(hits)
        assert layout.miss_count == 5 - len(hits)
    assert Counter(len(layout.hit_positions) for layout in layouts) == {
        1: 5,
        2: 10,
        3: 10,
        4: 5,
    }


def test_all_205_layout_permutation_scenarios() -> None:
    layouts = enumerate_layouts()
    scenarios = enumerate_scenarios()
    assert len(scenarios) == 205
    assert len({scenario.scenario_id for scenario in scenarios}) == 205
    by_layout = Counter(scenario.layout.hit_positions for scenario in scenarios)
    for layout in layouts:
        assert by_layout[layout.hit_positions] == factorial(layout.miss_count)
        orders = {scenario.permutation for scenario in scenarios if scenario.layout == layout}
        assert orders == set(permutations(range(layout.miss_count)))
    assert sum(factorial(layout.miss_count) for layout in layouts) == 205


def test_scenario_serialization_and_identity_first() -> None:
    scenarios = enumerate_scenarios()
    first = scenarios[0]
    payload = first.to_dict()
    assert payload["scenario_id"] == "hits=0|perm=0,1,2,3"
    assert payload["layout_id"] == "hits=0"
    assert payload["hit_positions"] == [0]
    assert payload["miss_positions"] == [1, 2, 3, 4]
    assert payload["permutation"] == [0, 1, 2, 3]
    for scenario in scenarios:
        assert len(scenario.permutation) == scenario.layout.miss_count
        assert sorted(scenario.permutation) == list(range(scenario.layout.miss_count))
