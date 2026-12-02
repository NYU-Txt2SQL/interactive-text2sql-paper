"""Give each dev ambiguity a value from the withheld-ambiguity runs and rank them.

The withheld-ambiguity runs give S0-oracle each task once per ambiguity with only that ambiguity's
snippet withheld. An ambiguity's value is the drop in success when it is withheld, minus the cost of
asking for it, both in the reward's units: success counts 1, and one question costs 0.25 * 2 / B of
a task with budget B.

Usage, from the repo root:
    uv run python -m interactive_text2sql.value_of_information \\
        --baseline runs/s0oracle_dev \\
        --withheld runs/s0oracle_withheld_dev
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.action_rules import (  # noqa: E501
    ACTION_COSTS,
    calculate_initial_budget,
)

# The reward is 1[pass] - COST_WEIGHT * C / B, so this converts budget spent into success
COST_WEIGHT = 0.25
DEFAULT_PATIENCE = 6
DEFAULT_TASKS = Path("data/mini-interact/mini_interact_with_gt.jsonl")
DEFAULT_OUT = Path("outputs/h6_value_of_information")
# The run settings that must match for the two runs to be compared
MATCHED = ("model", "prompt_version", "base_url", "max_tokens", "temperature", "source_sha256")


def read_jsonl(path: Path) -> list[dict]:
    """Return the records of a JSON-lines file."""
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def mismatched_settings(baseline: dict, withheld: dict) -> list[str]:
    """Return the run settings in which the baseline and withheld runs differ."""
    return [key for key in MATCHED if baseline.get(key) != withheld.get(key)]


def values(baseline: list[dict], withheld: list[dict], tasks: dict, patience: int) -> list[dict]:
    """Return one record per withheld ambiguity, with its drop, asking cost and value."""
    passed = {grade["instance_id"]: bool(grade["passed"]) for grade in baseline}
    rows = []
    for grade in withheld:
        task_id = grade["instance_id"].split("#")[0]
        budget, _ = calculate_initial_budget(tasks[task_id], patience)
        drop = int(passed[task_id]) - int(bool(grade["passed"]))
        ask_cost = COST_WEIGHT * ACTION_COSTS["ask"] / budget
        rows.append(
            {
                "instance_id": task_id,
                "database": task_id.rsplit("_", 1)[0],
                "index": grade["withheld"]["index"],
                "kind": grade["withheld"]["kind"],
                "term": grade["withheld"]["term"],
                "baseline_passed": passed[task_id],
                "withheld_passed": bool(grade["passed"]),
                "drop": drop,
                "budget": budget,
                "ask_cost": round(ask_cost, 4),
                "value": round(drop - ask_cost, 4),
            }
        )
    # Highest value first; ties keep the task and index order
    return sorted(rows, key=lambda row: -row["value"])


def summary(rows: list[dict]) -> dict:
    """Return counts overall, by kind and by database, over the tasks the baseline passes."""

    def counts(group: list[dict]) -> dict:
        solvable = [row for row in group if row["baseline_passed"]]
        needed = sum(row["drop"] == 1 for row in solvable)
        return {
            "ambiguities": len(group),
            "on_tasks_the_baseline_passes": len(solvable),
            "needed": needed,
            "needed_share": round(needed / len(solvable), 3) if solvable else None,
            "passed_only_when_withheld": sum(row["drop"] == -1 for row in group),
            "mean_value": round(sum(row["value"] for row in group) / len(group), 4),
        }

    by = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by["kind"][row["kind"]].append(row)
        by["database"][row["database"]].append(row)
    return {
        "all": counts(rows),
        **{
            name: {key: counts(group) for key, group in sorted(groups.items())}
            for name, groups in by.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Write the per-ambiguity values and the summary, and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True, help="S0-oracle run folder")
    parser.add_argument("--withheld", type=Path, required=True, help="Withheld run folder")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    configs = [
        json.loads((run / "config.json").read_text()) for run in (args.baseline, args.withheld)
    ]
    if differ := mismatched_settings(*configs):
        print(f"The two runs differ in {', '.join(differ)}, so they cannot be compared.")
        return 1
    tasks = {task["instance_id"]: task for task in read_jsonl(args.tasks)}
    rows = values(
        read_jsonl(args.baseline / "grades.jsonl"),
        read_jsonl(args.withheld / "grades.jsonl"),
        tasks,
        args.patience,
    )
    report = summary(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "values.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["all"], indent=2))
    print(f"Wrote {len(rows)} values to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
