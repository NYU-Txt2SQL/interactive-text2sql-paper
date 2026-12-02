"""Count pre-submit asks on hidden-fact and control tasks, and mean cost, for each run folder given."""

import json
import sys
from pathlib import Path


def first_ask_before_submit(history):
    for step in history:
        action = (step.get("action") or "").strip()
        if action.startswith("submit("):
            return False
        if action.startswith("ask("):
            return True
    return False


for run in sys.argv[1:]:
    rows = [json.loads(line) for line in open(Path(run) / "results.jsonl")]
    hidden = [r for r in rows if r["original_data"]["knowledge_ambiguity"]]
    control = [r for r in rows if not r["original_data"]["knowledge_ambiguity"]]
    ah = sum(first_ask_before_submit(r["interaction_history"]) for r in hidden)
    ac = sum(first_ask_before_submit(r["interaction_history"]) for r in control)
    anyq = sum(r["ledger"]["questions"] > 0 for r in rows)
    cost = sum(r["ledger"]["cost"] for r in rows) / len(rows)
    print(
        f"{run}\tn={len(rows)}\thidden_asked={ah}/{len(hidden)}\tcontrol_asked={ac}/{len(control)}\tany_question={anyq}\tmean_cost={cost:.2f}"
    )
