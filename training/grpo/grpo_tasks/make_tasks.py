"""Draw the solve-rate run's 500 training tasks and write each one eight times with its try number in the id."""

import json
import random

TRIES = 8
rows = [json.loads(line) for line in open("data/bird/train/bird_train_tasks.jsonl")]
sample = sorted(random.Random(20261116).sample(rows, 500), key=lambda r: r["source"]["index"])
for name, part in (("smoke", sample[:10]), ("main", sample[10:])):
    with open(f"data/bird/train/bird_train_j4_{name}.jsonl", "w") as f:
        for task in part:
            for k in range(TRIES):
                f.write(json.dumps({**task, "instance_id": f"{task['instance_id']}__t{k}"}) + "\n")
print(
    len(sample),
    "tasks,",
    sum(not t["knowledge_ambiguity"] for t in sample),
    "hiding nothing,",
    len({t["selected_database"] for t in sample}),
    "databases",
)
