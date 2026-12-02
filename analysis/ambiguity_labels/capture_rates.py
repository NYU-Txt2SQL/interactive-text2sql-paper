"""Tabulate how the agent resolved each priced ambiguity, split by budget and by ambiguity kind.

The input is the labels file written by label.py, one row per critical ambiguity or withheld knowledge
fact per patience level. The script counts each label (asked, looked up, guessed, missed) by patience
and kind, and among failed tasks only, and writes the table as Markdown.

Usage, from the repo root:
  uv run python analysis/ambiguity_labels/capture_rates.py LABELS_CSV OUT_MD
"""

import csv
import sys
from collections import Counter
from pathlib import Path

LABELS = ("asked", "looked up", "guessed", "missed")


def table(rows: list[dict], title: str) -> list[str]:
    """Return Markdown lines counting each label by patience level and ambiguity kind."""
    lines = [f"### {title}", "", "| Patience | Kind | Ambiguities | " + " | ".join(LABELS) + " |"]
    lines.append("|" + " --- |" * (3 + len(LABELS)))
    levels = sorted(
        {r["level"] for r in rows}, key=lambda level: int(level.removeprefix("patience"))
    )
    for level in levels:
        for kind in ("critical", "knowledge", "all"):
            part = [r for r in rows if r["level"] == level and kind in ("all", r["kind"])]
            counts = Counter(r["label"] for r in part)
            cells = [
                f"{counts[label]} ({100 * counts[label] / len(part):.0f}%)" for label in LABELS
            ]
            lines.append(
                f"| {level.removeprefix('patience')} | {kind} | {len(part)} | "
                + " | ".join(cells)
                + " |"
            )
    return lines + [""]


def main() -> None:
    rows = list(csv.DictReader(open(sys.argv[1])))
    undecided = [r for r in rows if r["label"] not in LABELS]
    if undecided:
        raise SystemExit(
            f"{len(undecided)} rows have no decided label; run label.py with --judge first"
        )
    failed = [r for r in rows if r["task_passed"] != "True"]
    text = "\n".join(table(rows, "All tasks") + table(failed, "Failed tasks"))
    Path(sys.argv[2]).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
