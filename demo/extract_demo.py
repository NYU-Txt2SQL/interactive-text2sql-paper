"""Extract one task's logged runs for every system into a JSON file for the demo replay page.

The file holds each system's actions, the environment's and user's replies and the grade. It never
copies the reference SQL or test cases from the task record.
"""

import json
import re
import sys
from pathlib import Path

TASK = sys.argv[1] if len(sys.argv) > 1 else "bird_dev_1364"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else f"demo/{TASK}.json")
INTERACTIVE = [
    ("S2", "Prompted agent", "outputs/a11_bird_dev_kb2/patience6"),
    ("S3", "SFT on teacher turns", "outputs/s3_dev/interaction/patience6"),
    ("S3.1", "Corrective SFT", "outputs/s31_eval/sample100/s31/patience6"),
    ("S4", "GRPO, 48 steps", "outputs/s4_eval/sample100/s4/patience6"),
    (
        "KTO′",
        "KTO, answered-question labels",
        "outputs/kto_eval/KTO-sijie_bird/patience6",
    ),
    ("KTO-C0", "KTO, counterfactual labels", "outputs/kto_eval/KTO-v0_bird/patience6"),
    (
        "KTO-C1",
        "KTO, resampled counterfactual labels",
        "outputs/kto_eval/KTO-v1_bird/patience6",
    ),
]
NOTE = re.compile(r"\n*\[SYSTEM NOTE:.*?\]", re.S)


def clean(text: str, limit: int = 400) -> str:
    """Return an observation without budget notes or simulator tags, cut to a readable length."""
    text = NOTE.sub("", text).replace("<s>", "").replace("</s>", "").strip()
    if text.startswith("Tables as name("):
        return f"(schema of {text.count(chr(10) + 'row:') or text.count('row:')} tables)"
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def kind(action: str) -> str:
    """Return the action family the page colours by."""
    name = action.split("(", 1)[0]
    return {"ask": "ask", "submit": "submit", "execute": "execute"}.get(name, "lookup")


def interactive(label: str, about: str, folder: str) -> dict | None:
    """Return one system's logged run of the task, or None when the run does not exist yet."""
    path = Path(folder) / "results.jsonl"
    if not path.exists():
        return None
    for line in open(path):
        row = json.loads(line)
        if row["original_data"]["instance_id"] != TASK:
            continue
        steps = [
            {
                "kind": kind(s["action"]),
                "action": s["action"],
                "reply": clean(s["observation"]),
                "thought": (s.get("thought") or "").strip()[:300],
            }
            for s in row["interaction_history"]
        ]
        ledger = row["ledger"]
        return {
            "system": label,
            "about": about,
            "passed": ledger["passed"],
            "cost": ledger["cost"],
            "budget": ledger["budget"],
            "steps": steps,
        }
    return None


def single(label: str, about: str, name: str) -> dict:
    """Return a single-shot system's query and grade for the task."""
    base = Path("outputs/s0_bird_full") / name
    pred = next(
        json.loads(row)
        for row in open(base / "predictions.jsonl")
        if json.loads(row)["instance_id"] == TASK
    )
    grade = next(
        json.loads(row)
        for row in open(base / "grades.jsonl")
        if json.loads(row)["instance_id"] == TASK
    )
    return {
        "system": label,
        "about": about,
        "passed": grade["passed"],
        "cost": None,
        "budget": None,
        "steps": [
            {
                "kind": "submit",
                "action": pred["sql"].strip(),
                "reply": clean(grade["message"]),
                "thought": "",
            }
        ],
    }


task = None
task_source = Path("outputs/kto_eval/KTO-v0_bird/patience6/results.jsonl")
if not task_source.is_file():
    raise SystemExit(f"Missing {task_source}. See the replay setup in README.md.")
with task_source.open() as records:
    for line in records:
        row = json.loads(line)
        if row["original_data"]["instance_id"] == TASK:
            task = row["original_data"]
            break
if task is None:
    raise SystemExit(f"Task {TASK} was not found in {task_source}.")
data = {
    "task": TASK,
    "database": task["selected_database"],
    "question": task["amb_user_query"],
    "hidden": [k["fact"] for k in task["knowledge_ambiguity"]],
    "patience": 6,
    "runs": [
        single("S0", "One prompt, one query", "S0"),
        single("S0-oracle", "Hidden fact written into the prompt", "S0-oracle"),
    ]
    + [r for r in (interactive(*s) for s in INTERACTIVE) if r],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
print(OUT, [(r["system"], r["passed"], len(r["steps"])) for r in data["runs"]])
