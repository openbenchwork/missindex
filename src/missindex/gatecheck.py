"""Fail-closed gate evaluation from checked-in reports."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .analysis import summarize_evidence

MANIFEST_NAME = "reports/evidence-sha256.json"
MANIFEST_SCHEMA = "missindex.evidence-sha256/v1"
GATE_SCHEMA = "missindex.gate/v1"
GATE_SOURCE = (
    "GATE.md (pre-registered, copied verbatim from "
    "proposals/batch-18-selected.md section 5 missindex)"
)
EVIDENCE_FILES = (
    "reports/upstream.json",
    "reports/scenarios.json",
    "reports/malformed.json",
    "reports/findings.md",
)

SUCCESS_DESCRIPTIONS = {
    "S1": (
        "Exercise all 30 partial-hit layouts for five documents and all 205 "
        "layout/permutation combinations."
    ),
    "S2": (
        "Reproduce the upstream eight-item, two-hit example through the actual "
        "pinned LiteLLM helper and identify at least ten failing five-item layouts."
    ),
    "S3": (
        "Demonstrate at least 20 scenarios where a position-only reindexing repair "
        "produces unique indices while retaining incorrect vector ownership."
    ),
    "S4": (
        "Verify exact original document-vector ownership for all 205 scenarios "
        "using the reference merger."
    ),
    "S5": (
        "Reject all 60 malformed provider responses, comprising 20 duplicate-index, "
        "20 missing-row and 20 out-of-range cases, without producing a partial "
        "ingestion result."
    ),
}

SUCCESS_THRESHOLDS = {
    "S1": "partial_hit_layouts == 30 and valid_scenarios == 205 with complete coverage",
    "S2": ("upstream_reproducer == true (pinned litellm==1.86.2 helper) and failing_layouts >= 10"),
    "S3": "unique_indices_wrong_vectors >= 20",
    "S4": "repair.correct_scenarios == 205 and repair.misassigned_vectors == 0",
    "S5": (
        "malformed.rejected == 60, malformed.partial_outputs == 0, and category "
        "counts duplicate-index == 20, missing-row == 20, out-of-range == 20"
    ),
}

KILL_DESCRIPTIONS = {
    "K1": "Kill if the pinned upstream defect is not reproduced.",
    "K2": "Kill if unique_indices_wrong_vectors < 20.",
    "K3": (
        "Kill if any repaired identity mismatch exists "
        "(repair.correct_scenarios != 205 or repair.misassigned_vectors != 0)."
    ),
    "K4": "Kill if any malformed response produces a partial ingestion output.",
    "K5": (
        "Kill if any success threshold fails; merely reproducing LiteLLM #29284 is insufficient."
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_json(payload: Any) -> str:
    return json.dumps(payload, indent=2) + "\n"


def write_manifest(root: Path) -> dict[str, str]:
    files = {
        name: sha256_file(root / name) for name in sorted(EVIDENCE_FILES) if (root / name).is_file()
    }
    manifest = {"schema": MANIFEST_SCHEMA, "files": files}
    path = root / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_json(manifest), encoding="utf-8")
    return files


def verify_manifest(root: Path) -> list[str]:
    issues: list[str] = []
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return [f"missing:{MANIFEST_NAME}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"malformed-json:{MANIFEST_NAME}:{type(exc).__name__}"]
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        return [f"bad-schema:{MANIFEST_NAME}"]
    files = manifest.get("files")
    if not isinstance(files, dict):
        return [f"malformed-manifest-files:{MANIFEST_NAME}"]
    for name in EVIDENCE_FILES:
        path = root / name
        if not path.is_file():
            issues.append(f"missing:{name}")
            continue
        if name not in files:
            issues.append(f"manifest-missing:{name}")
            continue
        if files[name] != sha256_file(path):
            issues.append(f"hash-mismatch:{name}")
    for name in sorted(set(files) - set(EVIDENCE_FILES)):
        issues.append(f"manifest-extra:{name}")
    return issues


def _load_json(root: Path, relative: str, issues: list[str]) -> dict[str, Any] | None:
    path = root / relative
    if not path.is_file():
        issues.append(f"missing:{relative}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        issues.append(f"malformed-json:{relative}:{type(exc).__name__}")
        return None
    if not isinstance(payload, dict):
        issues.append(f"malformed-json:{relative}:not-object")
        return None
    return payload


def load_evidence(root: Path) -> tuple[dict[str, Any], list[str]]:
    issues: list[str] = []
    evidence: dict[str, Any] = {
        "upstream": _load_json(root, "reports/upstream.json", issues),
        "scenarios": _load_json(root, "reports/scenarios.json", issues),
        "malformed": _load_json(root, "reports/malformed.json", issues),
    }
    if not (root / "reports/findings.md").is_file():
        issues.append("missing:reports/findings.md")
    return evidence, issues


def evaluate_gate(root: Path) -> dict[str, Any]:
    """Recompute all criteria from checked-in evidence and return the gate dict."""

    evidence, issues = load_evidence(root)
    summary = summarize_evidence(evidence)
    coverage = summary["coverage"]
    repair = summary["repair"]
    malformed = summary["malformed"]
    upstream = summary["upstream"]

    criteria: list[dict[str, Any]] = [
        {
            "id": "S1",
            "description": SUCCESS_DESCRIPTIONS["S1"],
            "threshold": SUCCESS_THRESHOLDS["S1"],
            "observed": {
                "partial_hit_layouts": summary["partial_hit_layouts"],
                "valid_scenarios": summary["valid_scenarios"],
                "coverage_complete": coverage["coverage_complete"],
                "duplicate_scenarios": coverage["duplicate_scenarios"],
                "invalid_scenarios": coverage["invalid_scenarios"],
                "missing_scenarios": coverage["missing_scenarios"],
            },
            "passed": bool(
                summary["partial_hit_layouts"] == 30
                and summary["valid_scenarios"] == 205
                and coverage["coverage_complete"]
            ),
        },
        {
            "id": "S2",
            "description": SUCCESS_DESCRIPTIONS["S2"],
            "threshold": SUCCESS_THRESHOLDS["S2"],
            "observed": {
                "upstream_reproducer": summary["upstream_reproducer"],
                "pinned_litellm_ok": upstream["pinned_litellm_ok"],
                "litellm_version": upstream["litellm_version"],
                "actual_indices": upstream["actual_indices"],
                "documented_upstream_indices": upstream["documented_upstream_indices"],
                "failing_layouts": summary["failing_layouts"],
                "missing_canonical_layouts": summary["missing_canonical_layouts"],
            },
            "passed": bool(summary["upstream_reproducer"] and summary["failing_layouts"] >= 10),
        },
        {
            "id": "S3",
            "description": SUCCESS_DESCRIPTIONS["S3"],
            "threshold": SUCCESS_THRESHOLDS["S3"],
            "observed": {
                "unique_indices_wrong_vectors": summary["unique_indices_wrong_vectors"],
            },
            "passed": bool(summary["unique_indices_wrong_vectors"] >= 20),
        },
        {
            "id": "S4",
            "description": SUCCESS_DESCRIPTIONS["S4"],
            "threshold": SUCCESS_THRESHOLDS["S4"],
            "observed": {
                "repair": {
                    "correct_scenarios": repair["correct_scenarios"],
                    "misassigned_vectors": repair["misassigned_vectors"],
                }
            },
            "passed": bool(
                repair["correct_scenarios"] == 205 and repair["misassigned_vectors"] == 0
            ),
        },
        {
            "id": "S5",
            "description": SUCCESS_DESCRIPTIONS["S5"],
            "threshold": SUCCESS_THRESHOLDS["S5"],
            "observed": {
                "malformed": {
                    "rejected": malformed["rejected"],
                    "partial_outputs": malformed["partial_outputs"],
                    "total_cases": malformed["total_cases"],
                    "duplicate_index": malformed["duplicate_index"],
                    "missing_row": malformed["missing_row"],
                    "out_of_range": malformed["out_of_range"],
                }
            },
            "passed": bool(
                malformed["rejected"] == 60
                and malformed["partial_outputs"] == 0
                and malformed["total_cases"] == 60
                and malformed["duplicate_index"] == 20
                and malformed["missing_row"] == 20
                and malformed["out_of_range"] == 20
            ),
        },
    ]

    if issues:
        # Fail closed when any checked-in evidence file is missing or unreadable.
        for criterion in criteria:
            criterion["passed"] = False

    all_success_passed = all(criterion["passed"] for criterion in criteria)
    failed_ids = [criterion["id"] for criterion in criteria if not criterion["passed"]]

    kill_criteria: list[dict[str, Any]] = [
        {
            "id": "K1",
            "description": KILL_DESCRIPTIONS["K1"],
            "observed": {
                "upstream_reproducer": summary["upstream_reproducer"],
                "pinned_litellm_ok": upstream["pinned_litellm_ok"],
            },
            "triggered": bool(not summary["upstream_reproducer"]),
        },
        {
            "id": "K2",
            "description": KILL_DESCRIPTIONS["K2"],
            "observed": {"unique_indices_wrong_vectors": summary["unique_indices_wrong_vectors"]},
            "triggered": bool(summary["unique_indices_wrong_vectors"] < 20),
        },
        {
            "id": "K3",
            "description": KILL_DESCRIPTIONS["K3"],
            "observed": {
                "repair": {
                    "correct_scenarios": repair["correct_scenarios"],
                    "misassigned_vectors": repair["misassigned_vectors"],
                }
            },
            "triggered": bool(
                repair["correct_scenarios"] != 205 or repair["misassigned_vectors"] != 0
            ),
        },
        {
            "id": "K4",
            "description": KILL_DESCRIPTIONS["K4"],
            "observed": {"malformed": {"partial_outputs": malformed["partial_outputs"]}},
            "triggered": bool(malformed["partial_outputs"] > 0),
        },
        {
            "id": "K5",
            "description": KILL_DESCRIPTIONS["K5"],
            "observed": {"failed_success_ids": failed_ids},
            "triggered": bool(not all_success_passed),
        },
    ]

    kill_triggered = any(kill["triggered"] for kill in kill_criteria)
    gate_passed = bool(all_success_passed and not kill_triggered)

    return {
        "schema": GATE_SCHEMA,
        "criteria_source": GATE_SOURCE,
        "criteria": criteria,
        "kill_criteria": kill_criteria,
        "all_success_passed": all_success_passed,
        "kill_triggered": kill_triggered,
        "gate_passed": gate_passed,
        "partial_hit_layouts": summary["partial_hit_layouts"],
        "valid_scenarios": summary["valid_scenarios"],
        "upstream_reproducer": summary["upstream_reproducer"],
        "failing_layouts": summary["failing_layouts"],
        "unique_indices_wrong_vectors": summary["unique_indices_wrong_vectors"],
        "repair": {
            "correct_scenarios": repair["correct_scenarios"],
            "misassigned_vectors": repair["misassigned_vectors"],
        },
        "malformed": {
            "rejected": malformed["rejected"],
            "partial_outputs": malformed["partial_outputs"],
            "duplicate_index": malformed["duplicate_index"],
            "missing_row": malformed["missing_row"],
            "out_of_range": malformed["out_of_range"],
            "total_cases": malformed["total_cases"],
        },
        "evidence_issues": issues,
    }


def render_gate(root: Path, gate: Mapping[str, Any]) -> str:
    return render_json(dict(gate))
