"""Summarize completed GRPO pilot episodes from verl v1 generation dumps."""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev


def episodes(path):
    """Return the final turn per episode from one verl v1 dump."""
    final = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            group, rollout, turn = row["uid"].rsplit("_", 2)
            # verl emits empty, zero-score rows to pad the training batch.
            if (
                re.fullmatch(r"pad[0-9a-f]{32}", group)
                and row["input"] == row["output"] == ""
                and row["score"] == 0
            ):
                continue
            key = (group, int(rollout))
            if key not in final or int(turn) > final[key][0]:
                final[key] = int(turn), row
    return [row for _, row in final.values()]


def summarize(run, manifest):
    """Write per-task solve rates and reward variation after verifying rollout counts."""
    by_task = {}
    for phase, path in (
        ("measure", run / "validation/0.jsonl"),
        ("update", run / "rollouts/1.jsonl"),
    ):
        grouped = defaultdict(list)
        for row in episodes(path):
            grouped[row["gts"]].append(row)
        planned = {task["id"]: task for task in manifest["tasks"] if task["phase"] == phase}
        if set(grouped) != set(planned):
            raise ValueError(f"{phase} rollout task IDs differ from the manifest")
        for task_id, task in planned.items():
            rows = grouped[task_id]
            if len(rows) != task["attempts"]:
                raise ValueError(f"{task_id} has {len(rows)} of {task['attempts']} episodes")
            row = dict(task)
            row["reward_mean"] = mean(item["score"] for item in rows)
            row["reward_sd"] = pstdev(item["score"] for item in rows)
            if phase == "measure":
                passes = sum(int(item["passed"]) for item in rows)
                row["passes"] = passes
                row["solve_rate"] = passes / len(rows)
                row["in_10_to_90_band"] = 0.1 <= row["solve_rate"] <= 0.9
                row["mean_cost_share"] = mean(item["cost_share"] for item in rows)
                row["ask_episodes"] = sum(item["questions"] > 0 for item in rows)
                row["simulator_calls"] = sum(int(item["simulator_calls"]) for item in rows)
                row["simulator_refusals"] = sum(int(item["simulator_refusals"]) for item in rows)
            by_task[task_id] = row

    rows = list(by_task.values())
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with (run / "per_task.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    measure = [row for row in rows if row["phase"] == "measure"]
    summary = {
        "measurement_tasks": len(measure),
        "measurement_episodes": sum(row["attempts"] for row in measure),
        "measurement_passes": sum(row["passes"] for row in measure),
        "tasks_in_10_to_90_band": sum(row["in_10_to_90_band"] for row in measure),
        "update_tasks": len(rows) - len(measure),
        "update_groups_with_different_rewards": sum(
            row["reward_sd"] > 1e-7 for row in rows if row["phase"] == "update"
        ),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
