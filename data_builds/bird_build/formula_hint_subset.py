"""Compare two systems on BIRD tasks whose question names a hint written as a bare formula.

The task builder hides only hints in the "X refers to Y" form, so a hint written as
"X = formula" stays visible in the knowledge base even when the question names X. This script
flags those tasks with the builder's own term rule, splits the task set into flagged and
other tasks, and reports each system's pass rate and the paired difference in each part. The
flag is an approximation, because it treats any non-matching hint whose left side of "=" appears
in the question as named.

Usage, from the repo root:
  uv run python data_builds/bird_build/formula_hint_subset.py \\
      --tasks data/bird/dev/bird_dev_tasks.jsonl \\
      --pair 0 RUN_A_P0 RUN_B_P0 --pair 6 RUN_A_P6 RUN_B_P6 --pair 14 RUN_A_P14 RUN_B_P14
"""

import argparse
import json
import re
from pathlib import Path

from interactive_text2sql.bird_tasks import TERM_PATTERN, WORD, split_facts
from interactive_text2sql.stats import load_outcomes, mcnemar_exact

FORMULA = re.compile(r"^\s*([^=<>]+?)\s*=\s*\S")


def words(text: str) -> str:
    """Return the text as lowercase words joined by single spaces, padded for whole-word search."""
    return " " + " ".join(WORD.findall((text or "").lower())) + " "


def names_formula_hint(task: dict) -> bool:
    """Return whether the task's question names a hint the term rule leaves visible as a formula."""
    question = words(task.get("amb_user_query"))
    for fact in split_facts(task["source"]["evidence"]):
        if TERM_PATTERN.match(fact.strip()):
            continue
        match = FORMULA.match(fact)
        if match and words(match.group(1)).strip() and words(match.group(1)) in question:
            return True
    return False


def part_row(label: str, ids: list[str], a: dict, b: dict) -> dict:
    """Return pass counts, the gap in points and the exact McNemar p for one part of the task set."""
    passed_a = sum(a[t]["passed"] for t in ids)
    passed_b = sum(b[t]["passed"] for t in ids)
    only_a = sum(a[t]["passed"] and not b[t]["passed"] for t in ids)
    only_b = sum(b[t]["passed"] and not a[t]["passed"] for t in ids)
    return {
        "part": label,
        "tasks": len(ids),
        "passed_a": passed_a,
        "passed_b": passed_b,
        "gap_points": round(100 * (passed_b - passed_a) / len(ids), 1),
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_p": mcnemar_exact(only_a, only_b),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "RUN_A", "RUN_B"),
        help="a label such as the patience, then the baseline and candidate run folders",
    )
    args = parser.parse_args()

    flagged = {}
    for line in args.tasks.open():
        if line.strip():
            task = json.loads(line)
            flagged[task["instance_id"]] = names_formula_hint(task)
    print(f"{sum(flagged.values())} of {len(flagged)} tasks name a visible formula hint")

    for label, run_a, run_b in args.pair:
        a, b = load_outcomes(Path(run_a)), load_outcomes(Path(run_b))
        shared = [t for t in flagged if t in a and t in b]
        for part, want in (("formula-hint tasks", True), ("other tasks", False)):
            ids = [t for t in shared if flagged[t] == want]
            row = part_row(part, ids, a, b)
            print(
                f"{label:>4} {part:18} n={row['tasks']:4d} "
                f"A {100 * row['passed_a'] / row['tasks']:5.1f}% "
                f"B {100 * row['passed_b'] / row['tasks']:5.1f}% "
                f"gap {row['gap_points']:5.1f} points "
                f"(only B {row['only_b']}, only A {row['only_a']}, McNemar p = {row['mcnemar_p']:.2g})"
            )


if __name__ == "__main__":
    main()
