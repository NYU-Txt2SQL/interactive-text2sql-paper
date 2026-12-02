"""Summarize the branch audit as paired comparisons of the quantity, condition and natural branches.

Reads every branches_*.jsonl in the audit folder, writes paired.csv with one row per task and
summary.json with the counts, and prints the summary.
    uv run python analysis/question_chains/audit_summary.py outputs/qqueue/audit
"""

import csv
import json
import sys
from pathlib import Path
from statistics import mean


def main(folder: Path) -> None:
    rows = [json.loads(line) for f in sorted(folder.glob("branches_*.jsonl")) for line in f.open()]
    tasks: dict[str, dict] = {}
    for row in rows:
        tasks.setdefault(row["instance_id"], {})[row["branch"]] = row
    complete = {t: b for t, b in tasks.items() if {"quantity", "condition", "natural"} <= set(b)}
    paired = []
    for task, b in sorted(complete.items()):
        q, c, n = b["quantity"], b["condition"], b["natural"]
        paired.append(
            {
                "instance_id": task,
                "database": q["database"],
                "quantity_passed": q["passed"],
                "condition_passed": c["passed"],
                "natural_passed": n["passed"],
                "quantity_cost": q["cost"],
                "condition_cost": c["cost"],
                "natural_cost": n["cost"],
                "quantity_questions": q["questions"],
                "condition_questions": c["questions"],
                "natural_questions": n["questions"],
                "quantity_reply_states_condition": q["reply_states_condition"],
                "natural_first_action": n["actions"][0] if n["actions"] else "",
            }
        )
    with (folder / "paired.csv").open("w", newline="") as handle:
        if paired:
            writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
    both = [p for p in paired if p["quantity_passed"] and p["condition_passed"]]
    summary = {
        "tasks_complete": len(paired),
        "pass": {
            b: sum(p[f"{b}_passed"] for p in paired) for b in ("quantity", "condition", "natural")
        },
        "pass_quantity_only": sum(
            p["quantity_passed"] and not p["condition_passed"] for p in paired
        ),
        "pass_condition_only": sum(
            p["condition_passed"] and not p["quantity_passed"] for p in paired
        ),
        "mean_cost": {
            b: round(mean(p[f"{b}_cost"] for p in paired), 2) if paired else None
            for b in ("quantity", "condition", "natural")
        },
        "mean_questions": {
            b: round(mean(p[f"{b}_questions"] for p in paired), 2) if paired else None
            for b in ("quantity", "condition", "natural")
        },
        "both_asks_passed": len(both),
        "both_passed_quantity_cheaper": sum(p["quantity_cost"] < p["condition_cost"] for p in both),
        "both_passed_condition_cheaper": sum(
            p["condition_cost"] < p["quantity_cost"] for p in both
        ),
        "quantity_reply_states_condition": sum(
            bool(p["quantity_reply_states_condition"]) for p in paired
        ),
        "natural_first_action_ask": sum(
            p["natural_first_action"].startswith("ask(") for p in paired
        ),
        "natural_first_action_submit": sum(
            p["natural_first_action"].startswith("submit(") for p in paired
        ),
        "context_overflows": sum(r["context_overflow"] for r in rows),
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
