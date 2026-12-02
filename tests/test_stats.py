"""Check the paired statistics on small made-up runs."""

import json
from pathlib import Path

from interactive_text2sql.stats import bootstrap_interval, compare, mcnemar_exact, summary


def write_run(folder: Path, passes: dict[str, bool], s2: bool, failed: tuple = ()) -> Path:
    """Write a run folder in the S2 or single-shot layout and return it."""
    folder.mkdir()
    lines = []
    for task, passed in passes.items():
        ledger = {
            "passed": passed,
            "cost": 4,
            "budget": 18,
            "infrastructure_failure": task in failed,
        }
        if s2:
            lines.append({"original_data": {"instance_id": task}, "ledger": ledger})
        else:
            lines.append({"instance_id": task, "passed": passed, "ledger": ledger})
    name = "results.jsonl" if s2 else "grades.jsonl"
    (folder / name).write_text("".join(json.dumps(line) + "\n" for line in lines))
    return folder


def test_mcnemar_matches_the_binomial_tail() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 2 / 64) < 1e-12
    assert mcnemar_exact(3, 3) == 1.0


def test_bootstrap_interval_brackets_the_mean() -> None:
    low, high = bootstrap_interval([1.0] * 10 + [0.0] * 30)

    assert low < 0.25 < high
    assert bootstrap_interval([1.0] * 5) == (1.0, 1.0)


def test_comparison_pairs_tasks_and_drops_infrastructure_failures(tmp_path: Path) -> None:
    a = write_run(tmp_path / "s2", {"t1": True, "t2": True, "t3": False, "t4": True}, s2=True)
    b = write_run(
        tmp_path / "s0",
        {"t1": False, "t2": True, "t3": False, "t4": False},
        s2=False,
        failed=("t4",),
    )

    result = compare(a, b)

    assert result["shared_tasks"] == 3
    assert (result["passed_a"], result["passed_b"]) == (2, 1)
    assert (result["only_a_passed"], result["only_b_passed"]) == (1, 0)
    assert abs(result["difference"] - 1 / 3) < 1e-12


def test_summary_counts_scored_tasks_only(tmp_path: Path) -> None:
    run = write_run(tmp_path / "s2", {"t1": True, "t2": False, "t3": True}, s2=True, failed=("t3",))

    result = summary(run)

    assert (result["scored_tasks"], result["passed"]) == (2, 1)
