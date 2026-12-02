"""Count the KTO question and submission rows a branching run yields under the team's labels.

A forced question is desirable when the user answered it and the next submission passed, and
undesirable when the user called it out of scope. Answered questions followed by a failed
submission are left unlabeled. S3's own first submission is desirable when it passed.

    python3 training/kto/summarize.py outputs/kto/pilot
"""

import json
import sys
from collections import Counter
from pathlib import Path


def main(folder: str) -> None:
    rows = [
        json.loads(line) for f in sorted(Path(folder).glob("branch_*.jsonl")) for line in open(f)
    ]
    c = Counter()
    for r in rows:
        c["tasks"] += 1
        c["own passed"] += r["own"]["passed"]
        if r.get("skip"):
            c["skip: " + r["skip"]] += 1
            continue
        b = r["branch"]
        c["forks"] += 1
        c["fork passed"] += b["passed"]
        if not b["is_ask"]:
            c["forced turn not an ask"] += 1
        elif not b["answered"]:
            c["ask undesirable (out of scope)"] += 1
        elif b["next_submit_passed"]:
            c["ask desirable (answered, next submit passed)"] += 1
        else:
            c["ask unlabeled (answered, next submit failed)"] += 1
        own_first = r["own"]["first_submission_passed"]
        c["own first submit desirable" if own_first else "own first submit undesirable"] += 1
        if b["passed"] and not r["own"]["passed"]:
            c["fork passed where S3 failed"] += 1
        if r["own"]["passed"] and not b["passed"]:
            c["S3 passed where fork failed"] += 1
    for k, v in c.items():
        print(f"{k}: {v}")
    secs = [r["seconds"] for r in rows]
    if secs:
        print(f"mean seconds per task: {sum(secs) / len(secs):.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
