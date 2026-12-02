"""Draw the 30-label hand-check sample of ambiguity labels, 10 per deciding layer, with what a checker needs to see."""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

LOOKUPS = (
    "get_knowledge_definition",
    "get_all_knowledge_definitions",
    "get_column_meaning",
    "get_all_column_meanings",
    "get_all_external_knowledge_names",
)
rows = list(csv.DictReader(open("outputs/a9_analysis/labels.csv")))
rng = random.Random(20261114)
sample = []
for layer in ("execution", "match", "judge"):
    pool = [r for r in rows if r["layer"] == layer]
    # Spread each layer's picks across its labels so rare labels are checked too
    by_label = defaultdict(list)
    for r in pool:
        # The judge's yes and no decisions are split evenly, since its no decisions make every "missed"
        group = r["right_meaning"] if layer == "judge" else r["label"]
        by_label[group].append(r)
    picks = []
    labels = sorted(by_label)
    while len(picks) < 10:
        for label in labels:
            if by_label[label] and len(picks) < 10:
                picks.append(by_label[label].pop(rng.randrange(len(by_label[label]))))
    sample += picks
rng.shuffle(sample)

records = {}
for level in ("patience0", "patience6", "patience14"):
    for line in open(f"outputs/a6_rerun/{level}/results.jsonl"):
        r = json.loads(line)
        records[(level, r["original_data"]["instance_id"])] = r

items, key = [], []
for n, row in enumerate(sample, start=1):
    r = records[(row["level"], row["task"])]
    history = r["interaction_history"]
    asks = [
        {"q": t["action"][4:-1].strip().strip("'\"")[:400], "a": (t["observation"] or "")[:400]}
        for t in history
        if t["action"].strip().startswith("ask(")
    ]
    lookups = []
    for t in history:
        a = t["action"].strip()
        if a.startswith(LOOKUPS):
            obs = t["observation"] or ""
            found = not any(x in obs.lower() for x in ("not found", "not accessible"))
            lookups.append(
                {
                    "call": a[:160],
                    "found": found,
                    "text": obs[:240] if found and len(obs) < 2000 else "",
                }
            )
    items.append(
        {
            "id": f"c{n:02d}",
            "level": row["level"].replace("patience", "patience "),
            "task": row["task"],
            "request": r["original_data"]["amb_user_query"],
            "term": row["term"],
            "kind": row["kind"],
            "meaning": row["snippet"],
            "sql": row["final_sql"],
            "passed": row["task_passed"] == "True",
            "asks": asks,
            "lookups": lookups,
        }
    )
    key.append(
        {
            "id": f"c{n:02d}",
            "level": row["level"],
            "task": row["task"],
            "index": row["index"],
            "label": row["label"],
            "right_meaning": row["right_meaning"],
            "layer": row["layer"],
            "judge_reason": row["judge_reason"],
        }
    )
Path("outputs/a9_analysis/check_items.json").write_text(json.dumps(items))
Path("outputs/a9_analysis/check_key.json").write_text(json.dumps(key, indent=1))

print(Counter(k["layer"] for k in key), Counter(k["label"] for k in key))
print(len(json.dumps(items)), "bytes of item data")
