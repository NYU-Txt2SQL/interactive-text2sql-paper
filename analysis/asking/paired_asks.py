"""Pair two runs on asking before the first submission, split by hidden-fact and control tasks.

For each part of the task set, the script reports how many tasks each run asked on, the tasks only one
run asked on with the exact McNemar p, each run's passes, and the passes of both runs on the tasks where
only the candidate asked. The last count shows whether the candidate's extra questions turned into passes.

Usage, from the repo root:
  uv run python analysis/asking/paired_asks.py \\
      --pair 0 RUN_A_P0 RUN_B_P0 --pair 6 RUN_A_P6 RUN_B_P6 --pair 14 RUN_A_P14 RUN_B_P14
"""

import argparse
import json
from pathlib import Path

from interactive_text2sql.stats import load_outcomes, mcnemar_exact


def asked_before_submit(history: list[dict]) -> bool:
    """Return whether the agent asked a question before its first submission."""
    for step in history:
        action = (step.get("action") or "").strip()
        if action.startswith("submit("):
            return False
        if action.startswith("ask("):
            return True
    return False


def load_run(run: Path) -> dict[str, dict]:
    """Return each task's hidden-fact flag and pre-submit ask, keyed by instance id."""
    tasks = {}
    for line in (run / "results.jsonl").open():
        row = json.loads(line)
        tasks[row["original_data"]["instance_id"]] = {
            "hidden": bool(row["original_data"]["knowledge_ambiguity"]),
            "asked": asked_before_submit(row["interaction_history"]),
        }
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "RUN_A", "RUN_B"),
        help="a label such as the patience, then the baseline and candidate run folders",
    )
    args = parser.parse_args()

    for label, run_a, run_b in args.pair:
        asks_a, asks_b = load_run(Path(run_a)), load_run(Path(run_b))
        out_a, out_b = load_outcomes(Path(run_a)), load_outcomes(Path(run_b))
        shared = [t for t in asks_b if t in asks_a and t in out_a and t in out_b]
        for part, want in (("hidden-fact", True), ("control", False)):
            ids = [t for t in shared if asks_b[t]["hidden"] == want]
            only_a = [t for t in ids if asks_a[t]["asked"] and not asks_b[t]["asked"]]
            only_b = [t for t in ids if asks_b[t]["asked"] and not asks_a[t]["asked"]]
            print(
                f"{label:>4} {part:11} n={len(ids):4d} "
                f"asked A {sum(asks_a[t]['asked'] for t in ids):4d} B {sum(asks_b[t]['asked'] for t in ids):4d} "
                f"(only A {len(only_a)}, only B {len(only_b)}, McNemar p = {mcnemar_exact(len(only_a), len(only_b)):.2g}) "
                f"passed A {sum(out_a[t]['passed'] for t in ids):4d} B {sum(out_b[t]['passed'] for t in ids):4d} "
                f"on only-B asks A {sum(out_a[t]['passed'] for t in only_b)} B {sum(out_b[t]['passed'] for t in only_b)}"
            )


if __name__ == "__main__":
    main()
