import subprocess

import pytest

from interactive_text2sql import commands


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record each command the module runs, failing the ones that call pytest."""
    calls: list[list[str]] = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1 if "pytest" in args else 0)

    monkeypatch.setattr(commands.subprocess, "run", fake_run)
    monkeypatch.setattr(commands, "repo_root", lambda: ".")
    return calls


def test_check_runs_every_check_and_names_the_failures(ran, capsys) -> None:
    assert commands.check() == 1
    assert len(ran) == len(commands.CHECKS)
    assert "Failed: Tests." in capsys.readouterr().out


def test_fix_formats_after_applying_lint_fixes(ran) -> None:
    assert commands.fix() == 0
    assert [args[1:4] for args in ran] == [["-m", "ruff", "check"], ["-m", "ruff", "format"]]
