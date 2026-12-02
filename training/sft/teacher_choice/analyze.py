"""Compare the two teacher runs on pass rate, endings, escaped quotes and hidden-fact handling."""

import json
import re
from math import comb

ESC = re.compile(r"""'"'"'|'\\''|\\'|\\"|[^\s(=,]''[^\s),]|'"[^"']+"'""")


def load(who):
    return {
        r["original_data"]["instance_id"]: r for r in map(json.loads, open(f"{who}/results.jsonl"))
    }


def first_submit(h):
    return next((i for i, x in enumerate(h) if x["action"].startswith("submit(")), len(h))


def stats(who, rows):
    out = {}
    for tid, r in rows.items():
        h, L = r["interaction_history"], r["ledger"]
        hidden = r["original_data"]["knowledge_ambiguity"]
        fs = first_submit(h)
        terms = [k["term"].lower() for k in hidden]
        asked = any(x["action"].startswith("ask(") for x in h[:fs])
        looked = any(
            x["action"].startswith("get_knowledge_definition(")
            and any(t in x["action"].lower() for t in terms)
            for x in h[:fs]
        )
        subs = [x["action"] for x in h if x["action"].startswith("submit(")]
        out[tid] = dict(
            passed=L["passed"],
            ended=L["ended_by"],
            hidden=bool(hidden),
            asked=asked,
            looked=looked,
            esc=any(ESC.search(s) for s in subs),
            inp=L["agent"]["input_tokens"],
            outp=L["agent"]["output_tokens"],
            sec=L["wall_seconds"],
            turns=r["current_turn"],
            db=r["original_data"]["selected_database"],
            overflow_turn=len(h) + 1 if L["ended_by"] == "context_overflow" else None,
        )
    return out


runs = {w: stats(w, load(w)) for w in ("luna", "27b")}
for w, s in runs.items():
    v = list(s.values())
    n = len(v)
    hid = [x for x in v if x["hidden"]]
    print(
        f"\n{w}: passed {sum(x['passed'] for x in v)}/{n}; hidden-fact tasks {sum(x['passed'] for x in hid)}/{len(hid)}, controls {sum(x['passed'] for x in v if not x['hidden'])}/{n - len(hid)}"
    )
    print(
        "  ended early:", {e: sum(x["ended"] == e for x in v) for e in {x["ended"] for x in v} if e}
    )
    e = [x for x in v if x["esc"]]
    print(
        f"  tasks with an escaped submit: {len(e)}, of which passed {sum(x['passed'] for x in e)}"
    )
    print(
        f"  hidden-fact tasks: asked before first submit {sum(x['asked'] for x in hid)}, looked up a hidden term {sum(x['looked'] for x in hid)}, either {sum(x['asked'] or x['looked'] for x in hid)} of {len(hid)}"
    )
    print(
        f"  per task: {sum(x['inp'] for x in v) / n / 1000:.1f}k input, {sum(x['outp'] for x in v) / n:.0f} output tokens, {sum(x['sec'] for x in v) / n:.0f} s wall, {sum(x['turns'] for x in v) / n:.1f} turns"
    )
a, b = runs["luna"], runs["27b"]
both = sum(a[t]["passed"] and b[t]["passed"] for t in a)
lo = sum(a[t]["passed"] and not b[t]["passed"] for t in a)
bo = sum(b[t]["passed"] and not a[t]["passed"] for t in a)
m = lo + bo
p = min(1, 2 * sum(comb(m, k) for k in range(min(lo, bo) + 1)) / 2**m) if m else 1
print(
    f"\npaired: both {both}, Luna only {lo}, 27B only {bo}, neither {50 - both - lo - bo}; exact McNemar p = {p:.3f}"
)
ov = [t for t in b if b[t]["ended"] == "context_overflow"]
print(
    "27B overflow tasks:",
    [
        (
            t,
            b[t]["db"],
            b[t]["overflow_turn"],
            "luna pass" if a[t]["passed"] else "luna fail",
            a[t]["ended"],
        )
        for t in ov
    ],
)
print(
    "Luna format-ending tasks, 27B result:",
    sum(b[t]["passed"] for t in a if a[t]["ended"] == "format_errors"),
    "of",
    sum(a[t]["ended"] == "format_errors" for t in a),
)
