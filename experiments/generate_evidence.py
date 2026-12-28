#!/usr/bin/env python3
"""Generate checked-in evidence by running the real pinned LiteLLM helper.

Default mode writes reports/upstream.json, reports/scenarios.json and
reports/malformed.json deterministically. ``--check`` recomputes the evidence
in memory and fails if checked-in bytes differ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from missindex.analysis import summarize_evidence  # noqa: E402
from missindex.experiment import collect_evidence  # noqa: E402
from missindex.gatecheck import render_json  # noqa: E402


def evidence_texts(evidence: dict) -> dict[str, str]:
    return {
        "reports/upstream.json": render_json(evidence["upstream"]),
        "reports/scenarios.json": render_json(evidence["scenarios"]),
        "reports/malformed.json": render_json(evidence["malformed"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify checked-in evidence matches deterministic regeneration",
    )
    args = parser.parse_args(argv)

    evidence = collect_evidence()
    texts = evidence_texts(evidence)
    summary = summarize_evidence(evidence)

    if args.check:
        mismatches: list[str] = []
        for relative, expected_text in texts.items():
            path = ROOT / relative
            if not path.is_file():
                mismatches.append(f"missing:{relative}")
            elif path.read_text(encoding="utf-8") != expected_text:
                mismatches.append(f"stale:{relative}")
        if mismatches:
            print(
                "evidence regeneration mismatch: " + ", ".join(mismatches),
                file=sys.stderr,
            )
            return 1
        print(
            json.dumps(
                {
                    "fresh": True,
                    "partial_hit_layouts": summary["partial_hit_layouts"],
                    "valid_scenarios": summary["valid_scenarios"],
                    "malformed_cases": summary["malformed"]["total_cases"],
                },
                sort_keys=True,
            )
        )
        return 0

    for relative, text in texts.items():
        path = ROOT / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "partial_hit_layouts": summary["partial_hit_layouts"],
                "valid_scenarios": summary["valid_scenarios"],
                "upstream_reproducer": summary["upstream_reproducer"],
                "failing_layouts": summary["failing_layouts"],
                "unique_indices_wrong_vectors": summary["unique_indices_wrong_vectors"],
                "repair": summary["repair"],
                "malformed": summary["malformed"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
