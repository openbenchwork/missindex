#!/usr/bin/env python3
"""Recompute the missindex gate from checked-in evidence and write reports/gate.json.

All criterion observations are recomputed from raw per-scenario evidence and
checked-in upstream/malformed reports. SHA-256 evidence hashes are verified;
missing, malformed, tampered or stale evidence fails closed. ``--check``
verifies that reports/gate.json is fresh relative to checked-in evidence.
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

from missindex.gatecheck import (  # noqa: E402
    evaluate_gate,
    render_gate,
    verify_manifest,
    write_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    out = ROOT / "reports" / "gate.json"
    if args.check:
        if not out.is_file():
            print("reports/gate.json missing", file=sys.stderr)
            return 1
        issues = verify_manifest(ROOT)
        if issues:
            print("evidence manifest invalid: " + ", ".join(issues), file=sys.stderr)
            return 1
        gate = evaluate_gate(ROOT)
        text = render_gate(ROOT, gate)
        if out.read_text(encoding="utf-8") != text:
            print(
                "reports/gate.json is stale relative to checked-in evidence",
                file=sys.stderr,
            )
            return 1
        if not gate["gate_passed"]:
            print("gate is fresh but gate_passed=false", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "gate_passed": True}))
        return 0
    write_manifest(ROOT)
    gate = evaluate_gate(ROOT)
    text = render_gate(ROOT, gate)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(
        json.dumps(
            {
                "gate_passed": gate["gate_passed"],
                "all_success_passed": gate["all_success_passed"],
                "kill_triggered": gate["kill_triggered"],
            }
        )
    )
    for criterion in gate["criteria"]:
        print(
            f"  {criterion['id']}: passed={criterion['passed']} "
            f"observed={json.dumps(criterion['observed'], sort_keys=True)}"
        )
    for kill in gate["kill_criteria"]:
        print(
            f"  {kill['id']}: triggered={kill['triggered']} "
            f"observed={json.dumps(kill['observed'], sort_keys=True)}"
        )
    return 0 if gate["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
