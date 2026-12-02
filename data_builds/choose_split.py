"""Choose the eight dev databases whose tasks best match the remaining test databases.

The search keeps alien in dev, tries every set of seven other databases that brings dev to 78 to
82 tasks, and keeps the set whose tasks are closest to the test set's on ambiguities per task, the
share of ambiguities that are hidden knowledge rather than vague wording, and the share of
high-level tasks. It reads only the public task file, so it never needs the answer key. Run it from
the repo root with `uv run python data_builds/choose_split.py`, optionally passing another public file.
"""

import itertools
import json
import sys
from collections import defaultdict

from interactive_text2sql.splits import DEV_DATABASES, TEST_DATABASES

PUBLIC = "data/mini-interact/mini_interact.jsonl"
DEV_SIZE = 8
DEV_TASKS = range(78, 83)
# A typical spread for each measure, so a gap in one counts as much as a gap in another
SCALES = (0.5, 0.1, 0.1)


def database_totals(path: str) -> dict[str, list[int]]:
    """Return each database's tasks, user and knowledge ambiguities, and high-level tasks."""
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            task = json.loads(line)
            row = totals[task["selected_database"]]
            row[0] += 1
            row[1] += len((task["user_query_ambiguity"] or {}).get("critical_ambiguity", []))
            row[2] += len(task["knowledge_ambiguity"] or [])
            row[3] += bool(task["high_level"])
    return totals


def profile(row: list[int]) -> tuple[float, float, float]:
    """Return ambiguities per task, the knowledge share of ambiguities and the high-level share."""
    tasks, user, knowledge, high_level = row
    return (user + knowledge) / tasks, knowledge / (user + knowledge), high_level / tasks


def summed(totals: dict[str, list[int]], names: tuple[str, ...]) -> list[int]:
    """Return the column totals over the named databases."""
    return [sum(totals[name][i] for name in names) for i in range(4)]


def main() -> int:
    """Print the best-matching dev databases, how dev compares with test, and any mismatch."""
    totals = database_totals(sys.argv[1] if len(sys.argv) > 1 else PUBLIC)
    if "alien" not in totals:
        print("The task file has no alien tasks, so the split's fixed database is missing.")
        return 1
    everything = summed(totals, tuple(totals))
    others = sorted(name for name in totals if name != "alien")
    best = None
    for combo in itertools.combinations(others, DEV_SIZE - 1):
        dev = summed(totals, ("alien", *combo))
        if dev[0] not in DEV_TASKS:
            continue
        test = [all_ - part for all_, part in zip(everything, dev, strict=True)]
        gaps = zip(profile(dev), profile(test), SCALES, strict=True)
        score = sum(abs(d - t) / scale for d, t, scale in gaps)
        if best is None or score < best[0]:
            best = (score, ("alien", *combo), dev, test)
    if best is None:
        print(f"No set of {DEV_SIZE} databases gives dev between 78 and 82 tasks.")
        return 1
    _, chosen, dev, test = best
    print("Dev databases:", ", ".join(sorted(chosen)))
    for label, row, count in (("Dev", dev, DEV_SIZE), ("Test", test, len(totals) - DEV_SIZE)):
        per_task, knowledge, high_level = profile(row)
        print(
            f"{label}: {row[0]} tasks on {count} databases, {per_task:.2f} ambiguities per task, "
            f"{knowledge:.1%} knowledge ambiguities, {high_level:.1%} high-level tasks"
        )
    # A saved split that leaves out a database, or names one the file lacks, needs a team decision
    unplanned = set(totals) - DEV_DATABASES - TEST_DATABASES
    absent = (DEV_DATABASES | TEST_DATABASES) - set(totals)
    for name in sorted(unplanned):
        print(f"{name} is in the task file but in neither saved split.")
    for name in sorted(absent):
        print(f"{name} is in a saved split but has no tasks in the file.")
    matches = set(chosen) == DEV_DATABASES and not unplanned and not absent
    print("This matches the saved split." if matches else "This differs from the saved split.")
    return 0 if matches else 1


if __name__ == "__main__":
    sys.exit(main())
