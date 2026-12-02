"""Provide the short project commands registered in pyproject.toml.

`uv run check` runs the same checks as CI, and `uv run fix` repairs what ruff can repair
on its own.
"""

import subprocess
import sys
from pathlib import Path

CHECKS = (
    ("Data leak check", ["tools/check_data_leaks.py"]),
    ("Lint", ["-m", "ruff", "check", "."]),
    ("Formatting", ["-m", "ruff", "format", "--check", "."]),
    ("Tests", ["-m", "pytest"]),
)


def repo_root() -> Path:
    """Return the root of the git checkout that holds the current directory."""
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
    )
    return Path(result.stdout.strip())


def run(args: list[str]) -> int:
    """Run the project's Python with the given arguments from the repo root and return its code."""
    return subprocess.run([sys.executable, *args], cwd=repo_root()).returncode


def check() -> int:
    """Run every CI check, report which ones failed and return the exit code."""
    # Every check runs even after a failure, so one run shows everything to fix before a PR
    failed = []
    for name, args in CHECKS:
        print(f"\n==> {name}", flush=True)
        if run(args) != 0:
            failed.append(name)
    if failed:
        print(f"\nFailed: {', '.join(failed)}.")
        if "Lint" in failed or "Formatting" in failed:
            print("Run uv run fix to repair what ruff can, then run uv run check again.")
        return 1
    print("\nAll checks passed.")
    return 0


def fix() -> int:
    """Apply ruff's automatic lint fixes and formatting and return the exit code."""
    # Fixes can leave code that needs reformatting, so formatting runs second
    lint = run(["-m", "ruff", "check", "--fix", "."])
    formatting = run(["-m", "ruff", "format", "."])
    if lint != 0:
        print("\nThe problems listed above need fixing by hand.")
    return lint or formatting
