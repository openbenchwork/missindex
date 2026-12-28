"""CLI offline tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from missindex.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_version_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "missindex 0.1.0" in capsys.readouterr().out


def test_cli_gate_evaluates_checked_in_reports(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["gate", "--root", str(ROOT), "--check"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gate_passed"] is True
    assert payload["all_success_passed"] is True
    assert payload["kill_triggered"] is False


def test_cli_gate_fails_closed_on_empty_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(["gate", "--root", str(tmp_path)])
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["gate_passed"] is False
