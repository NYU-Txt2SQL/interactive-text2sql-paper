"""Pick the S3 teacher variant from the 50-task check: plain 27B or 27B with teacher guidance.

A run is ideal when it passes, quotes plainly in submit(), and on a task hiding a fact asked about or
looked up that fact before its first submission, or on a control task asked nothing. The guided
teacher is chosen when it yields more ideal runs and passes at most 3 fewer tasks than the plain one.
Prints a summary and, on the last line, "guided" or "plain".
"""

import json
import re

ESC = re.compile(r"""'"'"'|'\\''|\\'|\\"|[^\s(=,]''[^\s),]|'"[^"']+"'""")


def summary(who):
    rows = [json.loads(line) for line in open(f"outputs/teacher_compare/{who}/results.jsonl")]
    s = dict(
        passed=0,
        ideal=0,
        hidden=0,
        asked_hidden=0,
        controls=0,
        asked_control=0,
        questions=0,
        escaped=0,
        cost=0.0,
    )
    for r in rows:
        h, L = r["interaction_history"], r["ledger"]
        terms = [k["term"].lower() for k in r["original_data"]["knowledge_ambiguity"]]
        fs = next((i for i, x in enumerate(h) if x["action"].startswith("submit(")), len(h))
        asked = any(x["action"].startswith("ask(") for x in h[:fs])
        looked = any(
            x["action"].startswith("get_knowledge_definition(")
            and any(t in x["action"].lower() for t in terms)
            for x in h[:fs]
        )
        esc = any(ESC.search(x["action"]) for x in h if x["action"].startswith("submit("))
        good = (asked or looked) if terms else not asked
        s["passed"] += L["passed"]
        s["ideal"] += bool(L["passed"] and not esc and good)
        s["hidden" if terms else "controls"] += 1
        s["asked_hidden" if terms else "asked_control"] += asked
        s["questions"] += L["questions"]
        s["escaped"] += esc
        s["cost"] += L["cost"] / len(rows)
    return s


plain, guided = summary("27b"), summary("27b_guided")
print("plain ", plain)
print("guided", guided)
print(
    "guided"
    if guided["ideal"] > plain["ideal"] and guided["passed"] >= plain["passed"] - 3
    else "plain"
)
