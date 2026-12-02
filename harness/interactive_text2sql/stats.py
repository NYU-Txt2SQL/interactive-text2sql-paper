"""Compare systems on the same tasks with paired tests and bootstrap intervals, from saved ledgers.

A run folder is either an S2 run, whose results.jsonl holds one record per task with its ledger,
or a single-shot run, whose grades.jsonl does. An S2 run whose infrastructure failures were rerun
also holds results_merged.jsonl, which is read in place of results.jsonl because it carries the
rerun attempts. Tasks with an infrastructure failure are left out, as in the ledger summary, and
a comparison uses only the tasks both runs scored. Tasks the model provider refused are scored as
failed, and both commands report how many there were.

    uv run python -m interactive_text2sql.stats summary outputs/a6_rerun/patience6
    uv run python -m interactive_text2sql.stats compare outputs/a6_rerun/patience6 \\
        outputs/single_shot/s0_qwen3.5-9b_dev_llamacpp
"""

import argparse
import json
import random
import sys
from math import comb
from pathlib import Path

from interactive_text2sql.ledger import PROVIDER_REFUSAL

RESAMPLES = 10_000
SEED = 20261113


def load_outcomes(run_dir: Path) -> dict[str, dict]:
    """Return each scored task's pass, cost, budget and early ending, keyed by task id."""
    run_dir = Path(run_dir)
    candidates = ("grades.jsonl", "results_merged.jsonl", "results.jsonl")
    path = next((run_dir / name for name in candidates if (run_dir / name).exists()), None)
    if path is None:
        raise FileNotFoundError(f"{run_dir} has neither grades.jsonl nor results.jsonl.")
    outcomes = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            ledger = record.get("ledger") or {}
            if ledger.get("infrastructure_failure"):
                continue
            task = record.get("instance_id") or record["original_data"]["instance_id"]
            outcomes[task] = {
                "passed": bool(ledger.get("passed", record.get("passed"))),
                "cost": ledger.get("cost", 0) or 0,
                "budget": ledger.get("budget") or 0,
                "ended_by": ledger.get("ended_by"),
            }
    return outcomes


def bootstrap_interval(
    values: list[float], resamples: int = RESAMPLES, seed: int = SEED
) -> tuple[float, float]:
    """Return the 95% percentile bootstrap interval of the mean of values."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Return the two-sided exact McNemar p-value from the two kinds of discordant tasks.

    Under no difference, each discordant task is equally likely to favor either system, so the
    count favoring one system is binomial with probability one half.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def refusals(outcomes) -> int:
    """Return how many of the given task outcomes the model provider refused."""
    return sum(outcome["ended_by"] == PROVIDER_REFUSAL for outcome in outcomes)


def summary(run_dir: Path) -> dict:
    """Return a run's pass rate with its bootstrap interval over the scored tasks."""
    outcomes = load_outcomes(run_dir)
    passes = [float(o["passed"]) for o in outcomes.values()]
    interval = list(bootstrap_interval(passes)) if passes else None
    return {
        "run": str(run_dir),
        "scored_tasks": len(passes),
        "passed": int(sum(passes)),
        "success_rate": sum(passes) / len(passes) if passes else None,
        "interval_95": interval,
        "provider_refusals": refusals(outcomes.values()),
    }


def compare(run_a: Path, run_b: Path) -> dict:
    """Return the paired comparison of two runs on the tasks both scored."""
    a, b = load_outcomes(run_a), load_outcomes(run_b)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("The two runs scored no task in common.")
    pass_a = [float(a[task]["passed"]) for task in shared]
    pass_b = [float(b[task]["passed"]) for task in shared]
    differences = [x - y for x, y in zip(pass_a, pass_b, strict=True)]
    only_a = sum(1 for x, y in zip(pass_a, pass_b, strict=True) if x > y)
    only_b = sum(1 for x, y in zip(pass_a, pass_b, strict=True) if y > x)
    return {
        "run_a": str(run_a),
        "run_b": str(run_b),
        "shared_tasks": len(shared),
        "passed_a": int(sum(pass_a)),
        "passed_b": int(sum(pass_b)),
        "interval_95_a": list(bootstrap_interval(pass_a)),
        "interval_95_b": list(bootstrap_interval(pass_b)),
        "difference": sum(differences) / len(shared),
        "difference_interval_95": list(bootstrap_interval(differences)),
        "only_a_passed": only_a,
        "only_b_passed": only_b,
        "mcnemar_p": mcnemar_exact(only_a, only_b),
        "provider_refusals_a": refusals(a[task] for task in shared),
        "provider_refusals_b": refusals(b[task] for task in shared),
    }


def main(argv: list[str] | None = None) -> int:
    """Print a run summary or a paired comparison as JSON and return the exit code."""
    parser = argparse.ArgumentParser(prog="python -m interactive_text2sql.stats")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("summary", help="pass rate with a bootstrap interval").add_argument("run")
    paired = commands.add_parser("compare", help="paired difference and McNemar's test")
    paired.add_argument("run_a")
    paired.add_argument("run_b")
    args = parser.parse_args(argv)
    try:
        if args.command == "summary":
            result = summary(Path(args.run))
        else:
            result = compare(Path(args.run_a), Path(args.run_b))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
