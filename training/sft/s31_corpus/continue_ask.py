"""Replay each harvested miss state, force a question about the term, and let the teacher finish.

For every state harvest.py saved, the episode is rebuilt by replaying S3's replies, and the replay
must reach the same failed lookup. The next reply is then fixed: a question to the user about the
term the lookup missed. Only the action type is fixed, and the question names nothing the agent has
not already seen, so the teacher learns nothing hidden. The teacher model then finishes the episode
greedily under the evaluation rules. Each continuation is saved with every turn's prompt and reply,
for build.py to turn the passing ones into SFT examples. Rows are appended and flushed one at a
time, and a rerun skips states already done.

    uv run --env-file .env python training/sft/s31_corpus/continue_ask.py --harvest outputs/s31/harvest \\
        --out outputs/s31/continue --base-url http://127.0.0.1:8083/v1 [--shard 0/3] [--fake]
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
    fake_user,
    load_tasks,
    read_jsonl,
    start,
)

from interactive_text2sql.rl.toy import reply  # noqa: E402


def forced_ask(term: str) -> str:
    """Return the fixed reply that asks the user what a term means after its lookup failed."""
    thought = (
        f"The knowledge base has no definition for '{term}', so its meaning here is the user's to "
        "decide. Asking is better than guessing a condition that may be wrong."
    )
    escaped = term.replace('"', "'")
    return reply(thought, "User", f'ask("What does \\"{escaped}\\" mean in your question?")')


def continue_state(task: dict, state: dict, teacher: Model, user) -> dict:
    """Rebuild one state, force the question, let the teacher finish, and return every turn."""
    episode = start(task, state["patience"], user)
    observation = ""
    for item in state["replies"]:
        observation = episode.step(item["reply"], item["cut"])
    if MISS not in observation or episode.done:
        return {"replayed": False, "reason": "replay did not reach the failed lookup"}
    turns = []
    prompt = episode.prompt()
    ask = forced_ask(state["miss_term"])
    answer = episode.step(ask)
    turns.append({"source": "forced", "prompt": prompt, "reply": ask, "observation": answer})
    while not episode.done:
        prompt = episode.prompt()
        text, cut = teacher(prompt)
        observation = episode.step(text, cut)
        turns.append(
            {"source": "teacher", "prompt": prompt, "reply": text, "observation": observation}
        )
    ledger = episode.ledger
    submits = [t["reply"] for t in turns if "submit(" in t["reply"]]
    return {
        "replayed": True,
        "passed": bool(ledger.passed),
        "first_submission_passed": ledger.first_submission_passed,
        "cost": round(ledger.cost, 2),
        "budget": ledger.budget,
        "questions": ledger.questions,
        "escaped_quote_submit": any("\\'" in s or '\\"' in s for s in submits),
        "ended_by": ledger.ended_by,
        "user_answer": answer.split("[SYSTEM NOTE")[0].strip()[:1500],
        "turns": turns,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harvest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8083/v1")
    parser.add_argument(
        "--shard", default="0/1", help="i/n: continue every n-th state from the i-th"
    )
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    index, count = (int(x) for x in args.shard.split("/"))
    states = [
        row
        for f in sorted(args.harvest.glob("harvest_*.jsonl"))
        for row in read_jsonl(f)
        if row["state"]
    ]
    # A state's shard comes from its id, so it stays in one shard when later harvest rounds add
    # states, and states done by any shard are skipped
    states.sort(key=lambda r: r["instance_id"])
    states = [
        s
        for s in states
        if int(hashlib.sha256(s["instance_id"].encode()).hexdigest(), 16) % count == index
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"continue_{index}of{count}.jsonl"
    done = {row["instance_id"] for f in args.out.glob("continue_*.jsonl") for row in read_jsonl(f)}
    tasks = load_tasks()
    teacher = Model(args.base_url, fake=args.fake)
    if args.fake:
        user = fake_user
    else:
        from interactive_text2sql.rl.simulator import LanguageModelUser

        user = LanguageModelUser(data_root="data/bird/train")
    print(f"{len(states)} states in shard {args.shard}, {len(done)} already done", flush=True)
    for state in states:
        if state["instance_id"] in done:
            continue
        started = time.monotonic()
        row = continue_state(tasks[state["instance_id"]], state, teacher, user)
        row.update(
            instance_id=state["instance_id"],
            database=state["database"],
            patience=state["patience"],
            miss_term=state["miss_term"],
            hidden_terms=state["hidden_terms"],
            seconds=round(time.monotonic() - started, 1),
        )
        append_jsonl(out, row)
        print(
            f"{state['instance_id']}: replayed={row['replayed']} passed={row.get('passed')} "
            f"{row['seconds']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
