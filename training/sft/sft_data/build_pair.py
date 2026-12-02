"""Prepare paired SFT arms from the verified teacher corpus and first-pass teacher submissions."""

import ast
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import sqlglot
from sqlglot import exp

from interactive_text2sql.rl.sft import check_split, read_examples

out = Path("outputs/sft_data/j6_pair_v2")
j5 = out.parent / "j5_final"
plain = out.parent / "teacher_final_nojudge/plain.jsonl"


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, data):
    with (out / name).open("w") as stream:
        for row in data:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


sources = json.loads((j5 / "summary.json").read_text())
assert sha(plain) == sources["source_hashes"][str(plain)]
for name in ("selected.train.jsonl", "selected.val.jsonl", "tasks.jsonl"):
    assert sha(j5 / name) == sources["file_hashes"][name]
held = {x["task_id"] for x in rows(j5 / "tasks.jsonl")}
reserved = set(held)
for name in ("teacher50", "j4_main", "j4_smoke"):
    reserved.update(
        r["instance_id"] for r in rows(Path(f"data/bird/train/bird_train_{name}.jsonl"))
    )
eligible = {}
failed = set()
for pat in (0, 6, 14):
    path = Path(f"outputs/teacher_data/p{pat}/results.jsonl")
    assert sha(path) == sources["source_hashes"][str(path)]
    for r in rows(path):
        tid = r["original_data"]["instance_id"]
        submits = [h for h in r["interaction_history"] if h["action"].strip().startswith("submit(")]
        if tid in held:
            failed.update((tid, h["turn"]) for h in submits if h["reward"] == 0)
        elif (
            tid not in reserved
            and r["ledger"]["first_submission_passed"]
            and r["ledger"]["passed"]
            and len(submits) == 1
            and submits[0]["reward"] == 1
        ):
            h = submits[0]
            eligible[(tid, h["turn"])] = (r["original_data"]["selected_database"], h["action"])
a = [r for r in rows(j5 / "selected.train.jsonl") if (r["task_id"], r["turn"]) not in failed]
assert len(a) == 576 and len(failed) == 6
buckets = defaultdict(list)
candidates = 0
for r in rows(plain):
    key = (r["task_id"], r["turn"])
    if key not in eligible:
        continue
    candidates += 1
    db, action = eligible[key]
    try:
        sql = ast.literal_eval(ast.parse(action.strip(), mode="eval").body.args[0])
        tree = sqlglot.parse_one(sql, read="sqlite")
        literal = any(x.is_string for x in tree.find_all(exp.Literal))
        shape = next(
            (
                label
                for cls, label in [
                    (exp.Union, "union"),
                    (exp.Subquery, "subquery"),
                    (exp.Group, "group"),
                    (exp.Join, "join"),
                    (exp.Order, "order"),
                ]
                if tree.find(cls)
            ),
            "simple",
        )
    except (ValueError, IndexError, SyntaxError, sqlglot.errors.ParseError):
        continue
    buckets[(literal, db, shape)].append(r)
assert candidates == 2006
rng = random.Random(20261117)
extra = []
audit = []
for lit in (True, False):
    keys = sorted(k for k in buckets if k[0] == lit)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])
    for _ in range(100):
        k = keys.pop(0)
        row = buckets[k].pop()
        extra.append(row)
        audit.append(
            dict(task_id=row["task_id"], turn=row["turn"], literal=lit, db=k[1], shape=k[2])
        )
        if buckets[k]:
            keys.append(k)
assert len(set(x["task_id"] for x in extra) - reserved) == 200
corrected = []
for row in a:
    message = row["messages"][-1]
    reply = message["content"]
    if "</think>" in reply:
        assert row["turn"] == 1 and reply.startswith("<thought>") and reply.count("</think>") == 1
        assert "</thought>" not in reply and "get_schema()" in reply.split("<action>")[-1]
        message["content"] = reply.replace("</think>", "</thought>", 1)
        corrected.append(row["task_id"])
assert len(corrected) == 8
b = a + extra
val = list(rows(j5 / "selected.val.jsonl"))
write("interaction.jsonl", a)
write("plus_sql.jsonl", b)
(out / "validation.jsonl").write_bytes((j5 / "selected.val.jsonl").read_bytes())
write("sql_selection.jsonl", audit)
for name in ("interaction", "plus_sql"):
    check_split(read_examples(out / f"{name}.jsonl"), read_examples(out / "validation.jsonl"))
assert len(val) == 27 and len(b) == 776
print(
    "Added SQL:",
    len(audit),
    "databases",
    len({x["db"] for x in audit}),
    Counter(x["shape"] for x in audit),
)
(out / "manifest.json").write_text(
    json.dumps(
        dict(
            corrected_first_turn_task_ids=corrected,
            seed=20261117,
            removed=sorted(failed),
            sources=sources["source_hashes"],
            j5=sources["file_hashes"],
            sha256={p.name: sha(p) for p in out.glob("*.jsonl")},
            interaction=len(a),
            plus_sql=len(b),
            validation=len(val),
            candidates=candidates,
        ),
        indent=2,
    )
)
