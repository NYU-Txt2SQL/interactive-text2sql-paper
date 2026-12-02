"""Count runs with a failed definition lookup before first submission, and how many asked next or before submitting."""

import json
import sys


def classify(history):
    steps = []
    for s in history:
        a = (s.get("action") or "").strip()
        if a.startswith("submit("):
            break
        steps.append((a, s.get("observation") or ""))
    for i, (a, obs) in enumerate(steps):
        if a.startswith("get_knowledge_definition") and obs.startswith(
            "No definition is available"
        ):
            rest = [x for x, _ in steps[i + 1 :]]
            return (
                True,
                bool(rest) and rest[0].startswith("ask("),
                any(x.startswith("ask(") for x in rest),
            )
    return False, False, False


for run in sys.argv[1:]:
    n = nxt = later = 0
    for line in open(run + "/results.jsonl"):
        failed, ask_next, ask_later = classify(json.loads(line)["interaction_history"])
        n += failed
        nxt += ask_next
        later += ask_later
    print(
        f"{run.replace('outputs/', '')}\tfailed_lookup_runs={n}\task_next={nxt}\task_before_submit={later}"
    )
