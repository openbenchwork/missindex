"""Live tests exercising the real pinned LiteLLM embedding-cache merge helper."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from missindex.analysis import summarize_evidence
from missindex.experiment import collect_evidence
from missindex.gatecheck import render_json
from missindex.ingest import (
    IngestValidationError,
    apply_position_only_repair,
    ingest_positional,
    ingest_strict,
)
from missindex.litellm_merge import (
    build_cached_layout_response,
    build_provider_response,
    extract_response_rows,
    litellm_version,
    make_embedding,
    merge_partial_cache,
    run_upstream_reproducer,
)
from missindex.reference import MalformedProviderResponseError, reference_merge
from missindex.vectors import DOC_IDS, document_vector_lists, vectors_equal

pytestmark = pytest.mark.live


def test_live_upstream_reproducer_reproduces_documented_issue() -> None:
    assert litellm_version() == "1.86.2"
    evidence = run_upstream_reproducer()
    assert evidence["litellm_version"] == "1.86.2"
    assert evidence["batch_size"] == 8
    assert evidence["cache_positions"] == [1, 4]
    assert evidence["provider_local_indices"] == [0, 1, 2, 3, 4, 5]
    assert evidence["actual_indices"] == [0, 1, 1, 2, 4, 3, 4, 5]
    assert evidence["actual_indices"] == evidence["documented_upstream_indices"]
    assert evidence["actual_indices"] != evidence["expected_indices"]
    assert evidence["actual_vectors"] == evidence["expected_vectors"]
    assert all(row_type == "Embedding" for row_type in evidence["row_types"])


def test_live_five_item_helper_corrupts_indices_for_non_suffix_hits() -> None:
    vectors = document_vector_lists()
    hits = [1, 3]
    misses = [0, 2, 4]
    cached = build_cached_layout_response(hits, vectors, 5)
    provider = build_provider_response(misses, vectors, [0, 1, 2])
    merged = merge_partial_cache(cached, provider)
    indices, extracted_vectors = extract_response_rows(merged.data)
    assert indices == [0, 1, 1, 3, 2]
    assert extracted_vectors == vectors
    with pytest.raises(IngestValidationError) as excinfo:
        ingest_strict(DOC_IDS, merged.data)
    assert excinfo.value.category == "duplicate-index"


def test_live_permuted_provider_response_reorders_vectors_under_naive_merge() -> None:
    vectors = document_vector_lists()
    hits = [0, 2]
    misses = [1, 3, 4]
    permutation = [2, 0, 1]
    cached = build_cached_layout_response(hits, vectors, 5)
    provider = build_provider_response(misses, vectors, permutation)
    merged = merge_partial_cache(cached, provider)
    _indices, litellm_vectors = extract_response_rows(merged.data)
    # Provider response list order [local 2, local 0, local 1] lands at miss slots
    # [1, 3, 4], so vectors are reassigned while rows remain complete.
    assert litellm_vectors[1] == vectors[4]
    assert litellm_vectors[3] == vectors[1]
    assert litellm_vectors[4] == vectors[3]
    assert litellm_vectors != vectors
    positional = ingest_positional(DOC_IDS, merged.data)
    assert positional.mapping["doc-1"] == vectors[4]
    assert positional.mapping["doc-1"] != vectors[1]

    # Position-only repair makes indices unique but keeps the wrong vector order.
    apply_position_only_repair(merged.data)
    repaired_indices, repaired_vectors = extract_response_rows(merged.data)
    assert repaired_indices == [0, 1, 2, 3, 4]
    assert repaired_vectors == litellm_vectors
    assert repaired_vectors != vectors
    strict = ingest_strict(DOC_IDS, merged.data)
    assert strict.complete is True
    assert strict.mapping["doc-1"] == vectors[4]

    # Reference merger with fresh provider rows recovers exact ownership.
    fresh_provider = build_provider_response(misses, vectors, permutation)
    reference = reference_merge(
        n_docs=5,
        hit_positions=hits,
        miss_positions=misses,
        cached_vectors={position: vectors[position] for position in hits},
        provider_rows=fresh_provider.data,
    )
    assert list(reference.indices) == [0, 1, 2, 3, 4]
    assert [list(vector) for vector in reference.vectors] == vectors


def test_live_native_malformed_rows_rejected_without_output() -> None:
    vectors = document_vector_lists()
    hits = [0, 1]
    misses = [2, 3, 4]
    cached_vectors = {0: vectors[0], 1: vectors[1]}
    malformed_groups = {
        "duplicate-index": [
            make_embedding(vectors[2], 0),
            make_embedding(vectors[3], 0),
            make_embedding(vectors[4], 2),
        ],
        "missing-row": [
            make_embedding(vectors[2], 0),
            make_embedding(vectors[3], 1),
        ],
        "out-of-range": [
            make_embedding(vectors[2], 3),
            make_embedding(vectors[3], 1),
            make_embedding(vectors[4], 2),
        ],
    }
    for category, rows in malformed_groups.items():
        result = None
        with pytest.raises(MalformedProviderResponseError) as excinfo:
            result = reference_merge(
                n_docs=5,
                hit_positions=hits,
                miss_positions=misses,
                cached_vectors=cached_vectors,
                provider_rows=rows,
            )
        assert excinfo.value.category == category
        assert result is None


def test_live_full_experiment_matches_checked_in_evidence() -> None:
    evidence = collect_evidence()
    summary = summarize_evidence(evidence)
    assert summary["partial_hit_layouts"] == 30
    assert summary["valid_scenarios"] == 205
    assert summary["coverage"]["coverage_complete"] is True
    assert summary["upstream_reproducer"] is True
    assert summary["failing_layouts"] >= 10
    assert summary["unique_indices_wrong_vectors"] >= 20
    assert summary["repair"]["correct_scenarios"] == 205
    assert summary["repair"]["misassigned_vectors"] == 0
    assert summary["malformed"]["rejected"] == 60
    assert summary["malformed"]["partial_outputs"] == 0
    assert summary["malformed"]["duplicate_index"] == 20
    assert summary["malformed"]["missing_row"] == 20
    assert summary["malformed"]["out_of_range"] == 20

    root = Path(__file__).resolve().parents[1]
    assert (root / "reports/upstream.json").read_text(encoding="utf-8") == render_json(
        evidence["upstream"]
    )
    assert (root / "reports/scenarios.json").read_text(encoding="utf-8") == render_json(
        evidence["scenarios"]
    )
    assert (root / "reports/malformed.json").read_text(encoding="utf-8") == render_json(
        evidence["malformed"]
    )


def test_live_cli_run_writes_evidence_under_requested_directory(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "missindex",
            "run",
            "--out-dir",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    summary = json.loads(completed.stdout)
    assert summary["partial_hit_layouts"] == 30
    assert summary["valid_scenarios"] == 205
    for name in ("upstream.json", "scenarios.json", "malformed.json"):
        assert (out_dir / name).is_file()
    assert (
        json.loads((out_dir / "upstream.json").read_text(encoding="utf-8"))["litellm_version"]
        == "1.86.2"
    )


def test_live_vectors_are_distinct_and_compared_exactly() -> None:
    vectors = document_vector_lists()
    assert len(vectors) == 5
    for left in range(5):
        assert vectors_equal(vectors[left], vectors[left])
        for right in range(left + 1, 5):
            assert not vectors_equal(vectors[left], vectors[right])
