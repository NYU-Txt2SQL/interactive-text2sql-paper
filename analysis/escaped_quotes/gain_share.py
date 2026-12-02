"""Count how much of one system's paired gain over another comes from the baseline's escaped quotes.

The agent wraps the SQL inside submit() in single quotes and escapes the quotes inside it in several
ways, and SQLite rejects most of them. For each pair of runs on the same tasks, the script counts the
tasks each run submitted with escaped quotes, then takes the tasks only the candidate passed and counts
how many the baseline failed with an escaped-quote submission, and how many of those the baseline would
have passed had its escaped submission been read correctly.

Usage, from the repo root:
  uv run python analysis/escaped_quotes/gain_share.py --data data/bird/dev \\
      --pair 0 BASELINE_P0 CANDIDATE_P0 --pair 6 BASELINE_P6 CANDIDATE_P6 ...
"""

import argparse
import json
import logging
import re
from pathlib import Path

from interactive_text2sql.single_shot import vendored

# The four escaped forms: the shell forms '"'"' and '\'', doubled quotes, and '"x"'.
MANGLED = re.compile(r"'\"'\"'|'\\\\''|\w''|''\w|'\"\w")


def readings(action: str) -> list[str]:
    """Return every reading of an escaped submit() argument as plain SQL."""
    inner = action[len("submit(") :].rstrip()
    inner = inner[:-1] if inner.endswith(")") else inner
    body = inner.strip()
    if body[:1] == "'" and body[-1:] == "'":
        body = body[1:-1]
    out = []
    for text in {body, body.replace("'\"'\"'", "'").replace("'\\''", "'")}:
        out += [text, text.replace("''", "'"), re.sub(r"'\"([^\"']*)\"'", r"'\1'", text)]
    return [o for o in dict.fromkeys(out) if o]


def load_run(run: Path) -> dict[str, dict]:
    """Return each task's pass, escaped submissions and task record, keyed by instance id."""
    tasks = {}
    for line in (run / "results.jsonl").open():
        row = json.loads(line)
        if row["ledger"].get("infrastructure_failure"):
            continue
        submits = [
            h["action"] for h in row["interaction_history"] if h["action"].startswith("submit")
        ]
        tasks[row["original_data"]["instance_id"]] = {
            "passed": bool(row["ledger"]["passed"]),
            "escaped": [s for s in submits if MANGLED.search(s[len("submit('") : -2])],
            "task": row["original_data"],
        }
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, required=True, help="folder holding the task set's databases"
    )
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        required=True,
        metavar=("LABEL", "BASELINE", "CANDIDATE"),
    )
    args = parser.parse_args()
    # The grader logs every database connection at INFO level, which would bury the counts.
    logging.disable(logging.INFO)

    for label, run_a, run_b in args.pair:
        a, b = load_run(Path(run_a)), load_run(Path(run_b))
        shared = [t for t in a if t in b]
        only_b = [t for t in shared if b[t]["passed"] and not a[t]["passed"]]
        escaped_fail = [t for t in only_b if a[t]["escaped"]]
        rescued = [
            t
            for t in escaped_fail
            if any(
                vendored.submit(sql, a[t]["task"], args.data)[0]
                for s in a[t]["escaped"]
                for sql in readings(s)
            )
        ]
        print(
            f"{label:>4} tasks {len(shared)}: escaped submissions on {sum(bool(a[t]['escaped']) for t in shared)} "
            f"baseline and {sum(bool(b[t]['escaped']) for t in shared)} candidate tasks; "
            f"{len(only_b)} candidate-only passes, {len(escaped_fail)} of them baseline escaped-quote failures, "
            f"{len(rescued)} of those pass when the baseline's SQL is read correctly"
        )


if __name__ == "__main__":
    main()
