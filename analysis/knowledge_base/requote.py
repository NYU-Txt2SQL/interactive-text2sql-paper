"""Regrade failed BIRD dev tasks with every reading of the agent's escaped quotes inside submit."""

import json
import re
import sys
from pathlib import Path

from interactive_text2sql.single_shot import vendored


def readings(action):
    inner = action[len("submit(") :].rstrip()
    inner = inner[:-1] if inner.endswith(")") else inner
    body = inner.strip()
    if body[:1] == "'" and body[-1:] == "'":
        body = body[1:-1]
    out = []
    for text in {body, body.replace("'\"'\"'", "'").replace("'\\''", "'")}:
        out += [text, text.replace("''", "'"), re.sub(r"'\"([^\"']*)\"'", r"'\1'", text)]
    return [o for o in dict.fromkeys(out) if o]


MANGLED = re.compile(r"'\"'\"'|'\\\\''|\w''|''\w|'\"\w")
data = Path("data/bird/dev")
for run in sys.argv[1:]:
    mangled, rescued = [], []
    for line in open(Path(run) / "results.jsonl"):
        r = json.loads(line)
        if r["phase1_completed"]:
            continue
        subs = [h["action"] for h in r["interaction_history"] if h["action"].startswith("submit")]
        bad = [s for s in subs if MANGLED.search(s[len("submit('") : -2])]
        if not bad:
            continue
        t = r["original_data"]["instance_id"]
        mangled.append(t)
        if any(
            vendored.submit(sql, r["original_data"], data)[0] for s in bad for sql in readings(s)
        ):
            rescued.append(t)
    print(run, "failed with escaped quotes", len(mangled), "pass once read correctly", len(rescued))
    print("   mangled", sorted(mangled))
    print("   rescued", sorted(rescued))
