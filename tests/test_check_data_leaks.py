import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_data_leaks.py"

# Isolate the tests from this machine's git configuration and global hooks
ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def run_check(repo: Path) -> subprocess.CompletedProcess[str]:
    """Run the leak check in a repository and return the completed process."""
    return subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=repo, env=ENV, capture_output=True, text=True
    )


def stage(repo: Path, name: str, text: str) -> None:
    """Write a file in a repository and stage it."""
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    subprocess.run(["git", "add", name], cwd=repo, env=ENV, check=True)


def new_repo(tmp_path: Path) -> Path:
    """Create an empty git repository and return its path."""
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], env=ENV, check=True)
    return tmp_path


def test_fails_on_a_run_result_holding_ground_truth(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    record = {"instance_id": "alien_1", "original_data": {"sol_sql": ["SELECT 1"]}}
    stage(repo, "results/run/results.jsonl", json.dumps(record) + "\n")

    result = run_check(repo)

    assert result.returncode == 1
    assert "results/run/results.jsonl" in result.stdout


def test_allows_code_that_reads_ground_truth_fields(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    stage(repo, "scripts/merge.py", 'entry["sol_sql"] = truth.get("sol_sql", [])\n')
    stage(repo, "results/metrics.json", json.dumps({"success_rate": 0.3}) + "\n")

    assert run_check(repo).returncode == 0
