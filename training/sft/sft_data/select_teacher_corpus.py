"""Build the verified teacher corpus from the three training-only teacher runs."""

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from interactive_text2sql.sft_data import (
    Judge,
    check_run,
    judge_prompt,
    split_tasks,
    targeting_actions,
)

out = Path("outputs/sft_data/j5_final")


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(p, seq):
    with p.open("w") as f:
        for x in seq:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


judge = Judge(out / "cache.jsonl")
pool = []
controls = []
sources = {}
byid = {}
cand = []
for pat in [0, 6, 14]:
    path = Path(f"outputs/teacher_data/p{pat}/results.jsonl")
    sources[str(path)] = sha(path)
    for r in rows(path):
        c = check_run(r)
        assert c.task_id not in byid
        byid[c.task_id] = pat
        if "plain" not in c.tiers:
            continue
        if not c.hidden and not c.asked_any:
            controls.append(c.task_id)
        if c.hidden and targeting_actions(r):
            cand.append(r)
assert len(cand) == 766 and len(byid) == 3000


def classify(r):
    v = judge.cache[judge.key(judge_prompt(r))]
    a = [t["action"] for t in targeting_actions(r)]
    return v["targets_hidden_fact"], re.sub(r"^\d+\.\s*", "", v["evidence"]).strip() in a


pilot = [r for r in cand if judge.key(judge_prompt(r)) in judge.cache]
print("Cached verdict and evidence checks:", Counter(classify(r) for r in pilot), flush=True)
if "pilot" in sys.argv:
    sys.exit()
for i in range(0, len(cand), 32):
    judge.judge_all(cand[i : i + 32])
    print("Checked", min(i + 32, len(cand)), flush=True)
audit = []
uncertain = []
for r in cand:
    tid = r["original_data"]["instance_id"]
    v = judge.cache[judge.key(judge_prompt(r))]
    yes, exact = classify(r)

    evidence = re.sub(r"^\d+\.\s*", "", v["evidence"]).strip()
    if yes and not exact:
        import ast

        for act in targeting_actions(r):
            if not act["action"].startswith("ask("):
                continue
            try:
                question = ast.literal_eval(act["action"][4:-1])
            except (SyntaxError, ValueError):
                continue
            if question == evidence:
                evidence = act["action"]
                exact = True
                break
    if yes is None or (yes and not exact):
        uncertain.append(tid)
    terms = [
        x["term"].casefold().removeprefix("the ").strip()
        for x in r["original_data"]["knowledge_ambiguity"]
    ]

    def normalize(term):
        return " ".join(re.findall(r"\w+", term.casefold())).removeprefix("the ")

    import ast

    try:
        call = ast.parse(evidence, mode="eval").body
        named = (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "get_knowledge_definition"
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
            and normalize(call.args[0].value) in {normalize(t) for t in terms}
        )
    except (SyntaxError, ValueError):
        named = False
    if yes and exact and (evidence.startswith("ask(") or named):
        pool.append(tid)
    audit.append(
        dict(
            task_id=tid,
            patience=byid[tid],
            **{k: v[k] for k in ["targets_hidden_fact", "evidence", "reason"]},
        )
    )
dump(out / "verdicts.jsonl", audit)
print("Review needed:", uncertain, flush=True)
if uncertain:
    print("Unmatched citations excluded from selection.")
rng = random.Random(20261117)
chosen = rng.sample(sorted(controls), round(len(pool) * 0.289 / 0.711))
selected = set(pool + chosen)
validation = split_tasks(selected)
plain = Path("outputs/sft_data/teacher_final_nojudge/plain.jsonl")
sources[str(plain)] = sha(plain)
examples = [r for r in rows(plain) if r["task_id"] in selected]
assert {r["task_id"] for r in examples} == selected
for file, subset in [("train", selected - validation), ("val", validation)]:
    dump(out / f"selected.{file}.jsonl", [r for r in examples if r["task_id"] in subset])
manifest = [
    dict(task_id=t, patience=byid[t], hidden=t in pool, split="val" if t in validation else "train")
    for t in sorted(selected)
]
dump(out / "tasks.jsonl", manifest)
summary = dict(
    source_hashes=sources,
    selection="Passed plain teacher runs. Hidden tasks require a positive judge verdict citing an actual pre-submit ask or knowledge definition lookup of the hidden term (case, punctuation and leading article normalized). Controls have no questions. Sample controls to 28.9% with seed 20261117.",
    judged=len(audit),
    hidden=len(pool),
    controls=len(chosen),
    tasks=len(selected),
    examples=len(examples),
    validation_tasks=len(validation),
    by_patience={
        str(k): dict(
            Counter("hidden" if t in pool else "control" for t in selected if byid[t] == k)
        )
        for k in [0, 6, 14]
    },
    file_hashes={p.name: sha(p) for p in out.glob("*.jsonl")},
)
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
