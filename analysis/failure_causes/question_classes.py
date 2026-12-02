"""Classify every question S2 asked in a sweep from the simulator's own labels, and count the classes.

The simulator's first step labels each question labeled(term) when it concerns an annotated
ambiguity, unlabeled(segment) when it concerns something else the simulator still judges worth
answering, and unanswerable() when it refuses. Those labels and the task annotations are read
here after the runs, for analysis only, and never reach an agent.

Classes:
  necessary    labeled with an annotated ambiguity the agent had not yet asked about in the task
  redundant    labeled with an annotated ambiguity the agent had already asked about in the task
  avoidable    unlabeled: not one of the task's designed ambiguities, though the simulator answered
  refused      unanswerable: the simulator judged it unrelated or unnecessary and declined
  unannotated  no readable label, or a labeled term that matches none of the task's annotations

Usage, from the repo root: uv run python analysis/failure_causes/question_classes.py outputs/a6_rerun
"""

import collections
import csv
import glob
import json
import re
import sys
from pathlib import Path

LABEL = re.compile(r'<s>\s*(labeled|unlabeled|unanswerable)\s*\(\s*"?([^")]*)', re.I)
CLASSES = ("necessary", "redundant", "avoidable", "refused", "unannotated")


def norm(text: str) -> str:
    return re.sub(r"\W+", "", text.lower())


def labels(run_dir: Path) -> dict:
    """Return the simulator's label for each question, keyed by task index and turn."""
    out = {}
    for path in glob.glob(str(run_dir / "*user_encoder_raw_turn_*.jsonl")):
        turn = int(re.search(r"turn_(\d+)", path).group(1))
        for line in open(path):
            if line.strip():
                record = json.loads(line)
                match = LABEL.search(record.get("response") or "")
                out[(int(record["id"]), turn)] = (
                    (match.group(1).lower(), match.group(2).strip()) if match else ("none", "")
                )
    return out


def classify(run_dir: Path, *, encoder_labels: dict | None = None):
    """Return the class counts, per-task question rows and per-level totals for one run."""
    found = labels(run_dir) if encoder_labels is None else encoder_labels
    counts, rows = collections.Counter(), []
    tasks = asked_tasks = 0
    for line in open(run_dir / "results.jsonl"):
        record = json.loads(line)
        data = record["original_data"]
        terms = {
            norm(a["term"]): "critical"
            for a in data.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
        }
        terms.update({norm(a["term"]): "withheld" for a in data.get("knowledge_ambiguity", [])})
        seen, tasks = set(), tasks + 1
        task_asked = False
        for turn in record["interaction_history"]:
            action = turn["action"].strip()
            if not (action.startswith("ask(") and turn["interaction_object"] == "User"):
                continue
            task_asked = True
            kind, term = found.get((record["idx"], turn["turn"]), ("none", ""))
            key = norm(term)
            if kind == "labeled" and key in terms:
                cls = "redundant" if key in seen else "necessary"
                seen.add(key)
            elif kind == "unlabeled":
                cls = "avoidable"
            elif kind == "unanswerable":
                cls = "refused"
            else:
                cls = "unannotated"
            counts[cls] += 1
            rows.append(
                {
                    "task": data["instance_id"],
                    "turn": turn["turn"],
                    "class": cls,
                    "label": kind,
                    "ambiguity_type": terms.get(key, ""),
                    "passed": bool(record.get("phase1_completed")),
                }
            )
        asked_tasks += task_asked
    return counts, rows, tasks, asked_tasks


if __name__ == "__main__":
    sweep = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/a6_rerun")
    out_dir = Path("outputs/a5_analysis_rerun")
    summary, all_rows = {}, []
    for run in sorted(sweep.glob("patience*"), key=lambda p: int(p.name[8:])):
        counts, rows, tasks, asked = classify(run)
        total = sum(counts.values())
        summary[run.name] = {
            "questions": total,
            "tasks": tasks,
            "tasks_with_a_question": asked,
            **{c: counts[c] for c in CLASSES},
        }
        all_rows += [{"run": run.name, **row} for row in rows]
        shares = ", ".join(
            f"{c} {counts[c]} ({100 * counts[c] / max(total, 1):.0f}%)" for c in CLASSES
        )
        print(f"{run.name}: {total} questions in {asked} of {tasks} tasks | {shares}")
    (out_dir / "classes.json").write_text(json.dumps(summary, indent=1))
    with open(out_dir / "questions.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
