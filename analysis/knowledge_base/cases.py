"""Print, for each discordant BIRD dev task, the task change and both runs' actions and outcomes."""

import json
import sys


def load(p):
    return {
        json.loads(line)["original_data"]["instance_id"]: json.loads(line)
        for line in open(p + "/results.jsonl")
    }


o = load("outputs/a11_bird_dev/patience6")
n = load("outputs/a11_bird_dev_kb/patience6")


def facts(r, new):
    od = r["original_data"]
    return (
        [
            (a.get("term"), a.get("fact", a.get("sql_snippet", ""))[:70])
            for a in od.get("knowledge_ambiguity", [])
        ]
        if new
        else [
            (a.get("term"), a.get("fact", a.get("sql_snippet", ""))[:70])
            for a in od.get("knowledge_ambiguity", [])
            + od.get("user_query_ambiguity", {}).get("critical_ambiguity", [])
        ]
    )


def outcome(r):
    subs = [h for h in r["interaction_history"] if h["action"].startswith("submit")]
    return [str(h["observation"])[:90].replace("\n", " ") for h in subs]


which = sys.argv[1]
ids = (
    [t for t in n if (o[t]["phase1_completed"] and not n[t]["phase1_completed"])]
    if which == "lost"
    else [t for t in n if (n[t]["phase1_completed"] and not o[t]["phase1_completed"])]
)
for t in sorted(ids):
    a, b = o[t], n[t]
    print(
        f"=== {t} q: {b['original_data'].get('amb_user_query', b['original_data'].get('query', ''))[:160]}"
    )
    print(f"  old budget {a['total_budget']} facts {facts(a, False)}")
    print(
        f"  new budget {b['total_budget']} hidden {facts(b, True)} visible {b['original_data'].get('visible_knowledge')}"
    )
    for name, r in (("old", a), ("new", b)):
        steps = []
        for h in r["interaction_history"]:
            act = h["action"]
            tool = act.split("(")[0]
            if tool in ("ask", "get_knowledge_definition"):
                steps.append(f"{act[:70]} -> {str(h['observation'])[:110]!r}")
            else:
                steps.append(tool)
        print(f"  {name}: " + " | ".join(steps))
        print(f"    submits: {outcome(r)}")
