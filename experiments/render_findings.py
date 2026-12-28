#!/usr/bin/env python3
"""Render reports/findings.md deterministically from checked-in evidence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from missindex.reporting import render_findings  # noqa: E402


def load_evidence(root: Path) -> dict:
    evidence: dict = {}
    for key, relative in (
        ("upstream", "reports/upstream.json"),
        ("scenarios", "reports/scenarios.json"),
        ("malformed", "reports/malformed.json"),
    ):
        evidence[key] = json.loads((root / relative).read_text(encoding="utf-8"))
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify reports/findings.md matches deterministic rendering",
    )
    args = parser.parse_args(argv)

    evidence = load_evidence(ROOT)
    text = render_findings(evidence)
    path = ROOT / "reports/findings.md"
    if args.check:
        if not path.is_file():
            print("reports/findings.md missing", file=sys.stderr)
            return 1
        if path.read_text(encoding="utf-8") != text:
            print("reports/findings.md is stale relative to evidence", file=sys.stderr)
            return 1
        print(json.dumps({"fresh": True, "findings": "reports/findings.md"}))
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(json.dumps({"written": "reports/findings.md"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
