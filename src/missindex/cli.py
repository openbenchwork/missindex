"""Command line interface for missindex."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analysis import summarize_evidence
from .experiment import collect_evidence
from .gatecheck import evaluate_gate, render_json, verify_manifest


def _run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    evidence = collect_evidence()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "upstream.json").write_text(render_json(evidence["upstream"]), encoding="utf-8")
    (out_dir / "scenarios.json").write_text(render_json(evidence["scenarios"]), encoding="utf-8")
    (out_dir / "malformed.json").write_text(render_json(evidence["malformed"]), encoding="utf-8")
    summary = summarize_evidence(evidence)
    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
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


def _gate(args: argparse.Namespace) -> int:
    root = Path(args.root)
    if args.check:
        issues = verify_manifest(root)
        if issues:
            print(
                "evidence manifest invalid: " + ", ".join(issues),
                file=sys.stderr,
            )
            return 1
    gate = evaluate_gate(root)
    if args.check and not gate["gate_passed"]:
        print("gate is not passed", file=sys.stderr)
        return 1
    print(render_json(gate), end="")
    return 0 if gate["gate_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="missindex",
        description=(
            "Exhaustively verify embedding partial-cache merge index ownership "
            "against the pinned LiteLLM helper"
        ),
    )
    parser.add_argument("--version", action="version", version="missindex 0.1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="run the real in-process experiment and write evidence JSON files",
    )
    run_parser.add_argument(
        "--out-dir",
        default=".runtime/run",
        help="artifact directory (default: .runtime/run)",
    )
    run_parser.set_defaults(handler=_run)

    gate_parser = subparsers.add_parser(
        "gate",
        help="evaluate the pre-registered gate from checked-in reports",
    )
    gate_parser.add_argument(
        "--root",
        default=".",
        help="project root containing reports/ (default: .)",
    )
    gate_parser.add_argument(
        "--check",
        action="store_true",
        help="also verify the evidence manifest before evaluating",
    )
    gate_parser.set_defaults(handler=_gate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))
