"""Print one task's trajectory from a run as Markdown, with each action, its cost and a shortened reply.

The output gives the question, the hidden fact's term and the outcome, and leaves out the reference SQL
and test cases.

Usage, from the repo root:
  uv run python analysis/figures/trajectory.py RUN TASK_ID [--label NAME] [--width 160]
"""

import argparse
import json
import re
from pathlib import Path


def shorten(text: str, width: int) -> str:
    """Return the text on one line without the budget note, cut to the given width."""
    text = re.sub(r"\[SYSTEM NOTE:[^\]]*\]", "", str(text))
    text = re.sub(r"</?s>", "", text)
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 3] + "..."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("task_id")
    parser.add_argument("--label", default=None, help="the system name shown in the heading")
    parser.add_argument("--width", type=int, default=160)
    args = parser.parse_args()

    with (args.run / "results.jsonl").open() as f:
        row = next(
            (r for r in map(json.loads, f) if r["original_data"]["instance_id"] == args.task_id),
            None,
        )
    if row is None:
        raise SystemExit(f"{args.task_id} is not in {args.run}.")
    task, ledger = row["original_data"], row["ledger"]
    hidden = ", ".join(f'"{k["term"]}"' for k in task["knowledge_ambiguity"]) or "none (control)"
    print(f"### {args.task_id}, {args.label or args.run}")
    print()
    print(f"Database {task['selected_database']}. Question: {task['amb_user_query']}")
    print(f"Hidden fact: {hidden}. Budget {ledger['budget']}.")
    print()
    print("| Turn | Action | Cost | Reply |")
    print("| --- | --- | --- | --- |")
    spent = 0.0
    for step in row["interaction_history"]:
        remaining = step["budget_after_action"]["remaining_budget"]
        cost = ledger["budget"] - remaining - spent
        spent += cost
        action = shorten(step.get("action") or "", args.width).replace("|", "\\|")
        reply = shorten(step.get("observation") or "", args.width // 2).replace("|", "\\|")
        print(f"| {step['turn']} | `{action}` | {cost:g} | {reply} |")
    print()
    outcome = "passed" if ledger["passed"] else "failed"
    print(f"Outcome: {outcome}, cost {ledger['cost']:g} of {ledger['budget']}.")


if __name__ == "__main__":
    main()
