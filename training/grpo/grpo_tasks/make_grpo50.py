"""Draw the 50-task GRPO trial file from the solve-rate run's 10% to 90% band, plus two validation tasks at its end.

Run from the repository root after analyze.py: uv run python training/grpo/grpo_tasks/make_grpo50.py
Each task comes from a different database. Controls (tasks hiding nothing) get their share of the
band, rounded. training/grpo/verl.sbatch validates on the file's last two tasks (VAL_OFFSET=-2, VAL_LIMIT=2),
so those two are drawn last, one hiding a fact and one control, from databases not used in training.
"""

import csv
import hashlib
import json
import random

SEED, N_TRAIN = 20261117, 50
OUT = "data/bird/train/bird_train_grpo50.jsonl"

band = sorted(
    (r for r in csv.DictReader(open("outputs/j4/per_task.csv")) if 1 <= int(r["passes"]) <= 7),
    key=lambda r: int(r["task"].rsplit("_", 1)[1]),
)
random.Random(SEED).shuffle(band)
n_control = round(N_TRAIN * sum(r["hidden"] == "False" for r in band) / len(band))
quota = {"False": n_control, "True": N_TRAIN - n_control}
used_db, train, val = set(), [], []
for r in band:
    if r["db"] in used_db:
        continue
    if quota[r["hidden"]] > 0:
        quota[r["hidden"]] -= 1
        train.append(r)
        used_db.add(r["db"])
val_quota = {"False": 1, "True": 1}
for r in band:
    if r["db"] not in used_db and val_quota[r["hidden"]] > 0:
        val_quota[r["hidden"]] -= 1
        val.append(r)
        used_db.add(r["db"])
assert len(train) == N_TRAIN and len(val) == 2, (len(train), len(val), quota, val_quota)

rows = {
    t["instance_id"]: t for t in map(json.loads, open("data/bird/train/bird_train_tasks.jsonl"))
}
with open(OUT, "w") as f:
    for r in train + val:
        f.write(json.dumps(rows[r["task"]]) + "\n")
digest = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
print(
    f"{OUT}: {len(train)} training tasks ({n_control} controls) and 2 validation tasks, "
    f"{len(used_db)} databases, SHA-256 {digest}"
)
print("training passes of 8:", sorted(int(r["passes"]) for r in train))
print("validation:", [(r["task"], r["db"], r["hidden"], r["passes"]) for r in val])
