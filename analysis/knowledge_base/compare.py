"""Compare two BIRD dev sample runs: pass rates by group, tool use, and paired outcomes."""

import collections
import json
import sys
from pathlib import Path


def load(run):
    rows = [json.loads(line) for line in open(Path(run) / "results.jsonl")]
    return {r["original_data"]["instance_id"]: r for r in rows}


def tool(action):
    return action.split("(")[0].strip()


def describe(name, rows, hidden_of):
    tools = collections.Counter(
        tool(h["action"]) for r in rows.values() for h in r["interaction_history"]
    )
    groups = collections.defaultdict(lambda: [0, 0])
    for tid, r in rows.items():
        g = "hidden" if hidden_of[tid] else "nothing hidden"
        groups[g][0] += bool(r["phase1_completed"])
        groups[g][1] += 1
    asked = sum(
        any(tool(h["action"]) == "ask" for h in r["interaction_history"]) for r in rows.values()
    )
    know = sum(
        any("knowledge" in tool(h["action"]) for h in r["interaction_history"])
        for r in rows.values()
    )
    print(
        f"{name}: passed {sum(bool(r['phase1_completed']) for r in rows.values())} of {len(rows)}; "
        + ", ".join(f"{g} {p}/{n}" for g, (p, n) in sorted(groups.items()))
        + f"; tasks asking {asked}; tasks using knowledge tools {know}"
    )
    print("  actions:", dict(tools.most_common()))


old, new = load(sys.argv[1]), load(sys.argv[2])
hid_old = {t: not r["original_data"].get("control") for t, r in old.items()}
hid_new = {t: bool(r["original_data"].get("knowledge_ambiguity")) for t, r in new.items()}
describe("before", old, hid_old)
describe("after", new, hid_new)
both = old.keys() & new.keys()
only_old = sorted(t for t in both if old[t]["phase1_completed"] and not new[t]["phase1_completed"])
only_new = sorted(t for t in both if new[t]["phase1_completed"] and not old[t]["phase1_completed"])
print(f"paired on {len(both)}: lost {len(only_old)}, gained {len(only_new)}")
print("  lost:", only_old)
print("  gained:", only_new)
