"""Deterministic generation of 60 malformed provider responses."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .scenarios import Layout, enumerate_layouts
from .vectors import N_DOCS


@dataclass(frozen=True)
class MalformedCase:
    """A provider response that must be refused by the reference validator."""

    case_id: str
    category: str
    layout: Layout
    row_indices: tuple[int, ...]
    row_doc_positions: tuple[int, ...]

    def expected_provider_indices(self) -> list[int]:
        return list(range(self.layout.miss_count))

    def provider_local_indices(self) -> list[int]:
        return list(self.row_indices)

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "layout_id": self.layout.layout_id,
            "hit_positions": list(self.layout.hit_positions),
            "miss_positions": list(self.layout.miss_positions),
            "expected_provider_indices": self.expected_provider_indices(),
            "provider_local_indices": self.provider_local_indices(),
        }


def _identity_rows(layout: Layout) -> list[tuple[int, int]]:
    return [(local, original) for local, original in enumerate(layout.miss_positions)]


def generate_malformed_cases(n_docs: int = N_DOCS) -> list[MalformedCase]:
    """Generate 20 duplicate-index, 20 missing-row and 20 out-of-range cases."""

    layouts = enumerate_layouts(n_docs)
    cases: list[MalformedCase] = []

    duplicate_layouts = [layout for layout in layouts if layout.miss_count >= 2]
    for index, layout in enumerate(duplicate_layouts[:20]):
        rows = _identity_rows(layout)
        # Keep the row vectors, but make the second row claim the first row's index.
        mutated = list(rows)
        _local, original = mutated[1]
        first_local = mutated[0][0]
        mutated[1] = (first_local, original)
        cases.append(
            MalformedCase(
                case_id=f"duplicate-index:{index:03d}",
                category="duplicate-index",
                layout=layout,
                row_indices=tuple(local_index for local_index, _ in mutated),
                row_doc_positions=tuple(original for _, original in mutated),
            )
        )

    for index, layout in enumerate(layouts[:20]):
        rows = _identity_rows(layout)
        dropped = rows[:-1]
        cases.append(
            MalformedCase(
                case_id=f"missing-row:{index:03d}",
                category="missing-row",
                layout=layout,
                row_indices=tuple(local_index for local_index, _ in dropped),
                row_doc_positions=tuple(original for _, original in dropped),
            )
        )

    for index, layout in enumerate(layouts[:20]):
        rows = list(_identity_rows(layout))
        out_of_range_index = layout.miss_count if index % 2 == 0 else -1
        _first_local, original = rows[0]
        rows[0] = (out_of_range_index, original)
        cases.append(
            MalformedCase(
                case_id=f"out-of-range:{index:03d}",
                category="out-of-range",
                layout=layout,
                row_indices=tuple(local_index for local_index, _ in rows),
                row_doc_positions=tuple(original for _, original in rows),
            )
        )

    return cases


def malformed_case_rows(
    case: MalformedCase,
    vectors: Sequence[Sequence[float]],
) -> list[dict[str, object]]:
    """Build plain row dictionaries for offline tests of the reference merger."""

    return [
        {
            "index": local_index,
            "embedding": [float(component) for component in vectors[doc_position]],
            "object": "embedding",
        }
        for local_index, doc_position in zip(case.row_indices, case.row_doc_positions, strict=True)
    ]
