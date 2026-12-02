"""Collect the states where S3 has just failed a definition lookup on hidden-fact training tasks.

S3 plays each task greedily against an OpenAI-compatible server until a lookup returns "No
definition is available", which is where it tends to guess. The state is saved as the replies
that led to it, so continue_ask.py can rebuild it exactly. Tasks with no such miss are played to
the end, and their outcome is saved too, so the miss rate is known. Rows are appended and flushed
one at a time, and a rerun skips tasks already in the output, so an interrupted run resumes.

    uv run --env-file .env python training/sft/s31_corpus/harvest.py --out outputs/s31/harvest --count 300 \\
        --base-url http://127.0.0.1:8082/v1 [--shard 0/3] [--fake]
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    MISS,
    Model,
    append_jsonl,
    excluded_ids,
    fake_user,
    load_tasks,
    lookup_argument,
    read_jsonl,
    start,
)

from interactive_text2sql.rl.benchmark import task_patience  # noqa: E402


def chosen_tasks(count: int) -> list[dict]:
    """Return hidden-fact training tasks earlier work did not use, in a fixed hash order."""
    tasks, skip = load_tasks(), excluded_ids()
    pool = [t for i, t in tasks.items() if i not in skip and t.get("knowledge_ambiguity")]
    pool.sort(key=lambda t: hashlib.sha256(t["instance_id"].encode()).hexdigest())
    return pool[:count]


def play(task: dict, patience: int, model: Model, user) -> dict:
    """Play one task until its first failed lookup, or to the end, and return what happened."""
    episode = start(task, patience, user)
    replies = []
    while not episode.done:
        text, cut = model(episode.prompt())
        observation = episode.step(text, cut)
        replies.append({"reply": text, "cut": cut})
        if MISS in observation:
            action = episode.status.interaction_history[-1].get("action", "")
            return {
                "state": True,
                "replies": replies,
                "miss_turn": len(replies),
                "miss_term": lookup_argument(str(action)),
                "observation": observation,
                "asked_before": episode.ledger.questions,
            }
    ledger = episode.ledger
    return {
        "state": False,
        "passed": bool(ledger.passed),
        "questions": ledger.questions,
        "cost": round(ledger.cost, 2),
        "turns": len(replies),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--base-url", default="http://127.0.0.1:8082/v1")
    parser.add_argument("--shard", default="0/1", help="i/n: play every n-th task from the i-th")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    index, count = (int(x) for x in args.shard.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"harvest_{index}of{count}.jsonl"
    done = {row["instance_id"] for row in read_jsonl(out)}
    model = Model(args.base_url, fake=args.fake)
    if args.fake:
        user = fake_user
    else:
        from interactive_text2sql.rl.simulator import LanguageModelUser

        user = LanguageModelUser(data_root="data/bird/train")
    tasks = chosen_tasks(args.count)[index::count]
    print(f"{len(tasks)} tasks in shard {args.shard}, {len(done)} already done", flush=True)
    for task in tasks:
        if task["instance_id"] in done:
            continue
        patience = task_patience(task["instance_id"], [0, 6, 14])
        model.fake_term = task["knowledge_ambiguity"][0]["term"]
        started = time.monotonic()
        row = play(task, patience, model, user)
        row.update(
            instance_id=task["instance_id"],
            database=task["selected_database"],
            patience=patience,
            hidden_terms=[h["term"] for h in task["knowledge_ambiguity"]],
            seconds=round(time.monotonic() - started, 1),
        )
        append_jsonl(out, row)
        print(
            f"{task['instance_id']} p{patience}: state={row['state']} {row['seconds']}s", flush=True
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
