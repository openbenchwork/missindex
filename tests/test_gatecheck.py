"""Gate evaluation, manifest integrity and fail-closed tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from missindex.gatecheck import (
    EVIDENCE_FILES,
    evaluate_gate,
    render_gate,
    verify_manifest,
    write_manifest,
)
from missindex.reporting import render_findings

ROOT = Path(__file__).resolve().parents[1]


def _copy_reports(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "reports", tmp_path / "reports")
    return tmp_path


def test_checked_in_manifest_is_valid() -> None:
    assert verify_manifest(ROOT) == []


def test_checked_in_gate_passes_and_is_fresh() -> None:
    gate = evaluate_gate(ROOT)
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert [criterion["id"] for criterion in gate["criteria"]] == [
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
    ]
    assert [kill["id"] for kill in gate["kill_criteria"]] == [
        "K1",
        "K2",
        "K3",
        "K4",
        "K5",
    ]
    for criterion in gate["criteria"]:
        assert set(criterion) == {
            "id",
            "description",
            "threshold",
            "observed",
            "passed",
        }
    for kill in gate["kill_criteria"]:
        assert set(kill) == {"id", "description", "observed", "triggered"}
    assert gate["partial_hit_layouts"] == 30
    assert gate["valid_scenarios"] == 205
    assert gate["upstream_reproducer"] is True
    assert gate["failing_layouts"] >= 10
    assert gate["unique_indices_wrong_vectors"] >= 20
    assert gate["repair"] == {"correct_scenarios": 205, "misassigned_vectors": 0}
    assert gate["malformed"]["rejected"] == 60
    assert gate["malformed"]["partial_outputs"] == 0
    assert gate["evidence_issues"] == []
    assert (ROOT / "reports/gate.json").read_text(encoding="utf-8") == render_gate(ROOT, gate)


def test_findings_markdown_is_fresh_and_uses_evidence() -> None:
    evidence = {
        "upstream": json.loads((ROOT / "reports/upstream.json").read_text(encoding="utf-8")),
        "scenarios": json.loads((ROOT / "reports/scenarios.json").read_text(encoding="utf-8")),
        "malformed": json.loads((ROOT / "reports/malformed.json").read_text(encoding="utf-8")),
    }
    rendered = render_findings(evidence)
    assert (ROOT / "reports/findings.md").read_text(encoding="utf-8") == rendered
    assert "175" in rendered
    assert "26" in rendered


def test_gate_refuses_tampered_reference_vector(tmp_path: Path) -> None:
    root = _copy_reports(tmp_path)
    path = root / "reports/scenarios.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["scenarios"][0]["reference_merge"]["vectors"][0] = [999.0, 0.0, 0.0, 0.0, 0.0]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    gate = evaluate_gate(root)
    assert gate["repair"]["misassigned_vectors"] >= 1
    assert gate["repair"]["correct_scenarios"] < 205
    assert gate["gate_passed"] is False
    assert gate["kill_triggered"] is True
    assert any(kill["id"] == "K3" and kill["triggered"] for kill in gate["kill_criteria"])


def test_gate_refuses_tampered_upstream_indices(tmp_path: Path) -> None:
    root = _copy_reports(tmp_path)
    path = root / "reports/upstream.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["actual_indices"] = list(range(8))
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    gate = evaluate_gate(root)
    assert gate["upstream_reproducer"] is False
    assert gate["gate_passed"] is False
    assert any(kill["id"] == "K1" and kill["triggered"] for kill in gate["kill_criteria"])


def test_gate_refuses_malformed_partial_output(tmp_path: Path) -> None:
    root = _copy_reports(tmp_path)
    path = root / "reports/malformed.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cases"][0]["partial_output"] = True
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    gate = evaluate_gate(root)
    assert gate["malformed"]["partial_outputs"] == 1
    assert gate["gate_passed"] is False
    assert any(kill["id"] == "K4" and kill["triggered"] for kill in gate["kill_criteria"])


def test_gate_refuses_tampered_repair_indices(tmp_path: Path) -> None:
    root = _copy_reports(tmp_path)
    path = root / "reports/scenarios.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for scenario in payload["scenarios"]:
        scenario["position_only_repair"]["indices"] = [0, 0, 0, 0, 0]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    gate = evaluate_gate(root)
    assert gate["unique_indices_wrong_vectors"] == 0
    assert gate["gate_passed"] is False
    assert any(kill["id"] == "K2" and kill["triggered"] for kill in gate["kill_criteria"])


def test_gate_fails_closed_on_missing_evidence(tmp_path: Path) -> None:
    gate = evaluate_gate(tmp_path)
    assert gate["gate_passed"] is False
    assert gate["all_success_passed"] is False
    assert gate["kill_triggered"] is True
    assert gate["evidence_issues"]
    assert all(not criterion["passed"] for criterion in gate["criteria"])


def test_manifest_detects_missing_tampered_and_extra_files(tmp_path: Path) -> None:
    root = _copy_reports(tmp_path)
    write_manifest(root)
    assert verify_manifest(root) == []
    (root / "reports/findings.md").write_text("tampered\n", encoding="utf-8")
    issues = verify_manifest(root)
    assert "hash-mismatch:reports/findings.md" in issues
    (root / "reports/malformed.json").unlink()
    issues = verify_manifest(root)
    assert "missing:reports/malformed.json" in issues
    manifest_path = root / "reports/evidence-sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["reports/extra.json"] = "deadbeef"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert "manifest-extra:reports/extra.json" in verify_manifest(root)


def test_manifest_requires_all_evidence_files(tmp_path: Path) -> None:
    root = _copy_reports(tmp_path)
    write_manifest(root)
    manifest_path = root / "reports/evidence-sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["files"]) == set(EVIDENCE_FILES)
    for required in EVIDENCE_FILES:
        assert (root / required).is_file()


def test_render_gate_is_deterministic() -> None:
    gate = evaluate_gate(ROOT)
    assert render_gate(ROOT, gate) == render_gate(ROOT, gate)


@pytest.mark.parametrize("filename", ["upstream.json", "scenarios.json", "malformed.json"])
def test_gate_handles_malformed_json_fail_closed(tmp_path: Path, filename: str) -> None:
    root = _copy_reports(tmp_path)
    (root / "reports" / filename).write_text("{not json", encoding="utf-8")
    gate = evaluate_gate(root)
    assert gate["gate_passed"] is False
    assert gate["evidence_issues"]
