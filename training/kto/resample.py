"""Sample several questions at each harvest state where S3's own first submission failed.

The branching harvest asked one greedy question per state, and only states where S3's submission
failed can show a question rescuing the task. For each such state this script rebuilds the episode
by replaying S3's recorded turns with Luna's recorded answers, checks that every rebuilt prompt
equals the recorded one, and then forks it several times. Each fork samples S3's own question at
a raised temperature after the same one-turn instruction to ask as branch.py, puts it to Luna, and
lets S3 finish greedily. Rows are appended one state at a time, so a rerun resumes.

    uv run --env-file .env python training/kto/resample.py --harvest outputs/kto/harvest \\
        --out outputs/kto/resample --samples 4 [--shard 0/6] [--limit 5]
"""

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

import openai

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft" / "s31_corpus"))

from branch import ASK_COST, action_of, finish, forced_ask, outcome  # noqa: E402
from common import Model, append_jsonl, load_tasks, read_jsonl, start  # noqa: E402

from interactive_text2sql.rl.episode import Episode  # noqa: E402
from interactive_text2sql.template_simulator import OUT_OF_SCOPE  # noqa: E402

BUDGET_NOTE = re.compile(r"\n\n\[SYSTEM NOTE:.*$", re.S)


class ReplayUser:
    """Answer questions with the answers Luna gave in the recorded run, in order."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)

    def __call__(self, question: str, task: dict) -> str:
        return self.answers.pop(0)


def failed_states(harvest: Path, excluded: set[str]) -> list[dict]:
    """Return harvest rows that forked at a first submission S3 failed, in a fixed order."""
    rows = [json.loads(line) for f in sorted(harvest.glob("branch_*.jsonl")) for line in open(f)]
    keep = [
        r
        for r in rows
        if r.get("branch")
        and not r["own"]["first_submission_passed"]
        and r["instance_id"] not in excluded
    ]
    return sorted(keep, key=lambda r: r["instance_id"])


def rebuild(row: dict, task: dict) -> Episode:
    """Replay S3's turns before the decision and return the episode at the decision state."""
    turns = row["own"]["turns"][: row["decision_turn"]]
    answers = [
        BUDGET_NOTE.sub("", t["observation"])
        for t in turns
        if action_of(t["reply"], t["cut"])[1].startswith("ask(")
    ]
    episode = start(task, row["patience"], ReplayUser(answers))
    for i, turn in enumerate(turns):
        if episode.prompt() != turn["prompt"]:
            raise ValueError(f"turn {i} prompt differs from the recorded one")
        episode.step(turn["reply"], turn["cut"])
    if episode.prompt() != row["own"]["turns"][row["decision_turn"]]["prompt"]:
        raise ValueError("decision prompt differs from the recorded one")
    return episode


def sample(state: Episode, user, sampler: Model, greedy: Model) -> dict:
    """Fork the state once with a sampled question, finish it greedily and return the branch."""
    fork = Episode(
        copy.deepcopy(state.status), state.data_root, user, state.max_turns, state.reply_tokens
    )
    prompt = fork.prompt()
    text, cut, attempts = forced_ask(prompt, sampler, False)
    obj, action = action_of(text, cut)
    observation = fork.step(text, cut)
    turns = [
        {"prompt": prompt, "reply": text, "cut": cut, "observation": observation, "forced": True}
    ]
    is_ask = obj == "User" and action.startswith("ask(")
    answer = fork.status.last_user_response if is_ask else ""
    try:
        finish(fork, greedy, turns)
    except openai.BadRequestError as error:
        # The evaluation scores a context overflow as a failed task, so the fork counts as failed
        if "exceed_context_size" not in str(error):
            raise
        return {
            "turns": turns,
            "is_ask": is_ask,
            "attempts": attempts,
            "question": action[:500],
            "answer": str(answer)[:1500],
            "answered": is_ask and OUT_OF_SCOPE not in str(answer),
            "next_submit_passed": False,
            "passed": False,
            "context_overflow": True,
        }
    return {
        "turns": turns,
        "is_ask": is_ask,
        "attempts": attempts,
        "question": action[:500],
        "answer": str(answer)[:1500],
        "answered": is_ask and OUT_OF_SCOPE not in str(answer),
        "next_submit_passed": fork.ledger.first_submission_passed,
        **outcome(fork),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harvest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--base-url", default="http://127.0.0.1:8082/v1")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--exclude", type=Path, help="file of task ids to leave out, one per line")
    args = parser.parse_args(argv)
    index, count = (int(x) for x in args.shard.split("/"))
    excluded = set(args.exclude.read_text().split()) if args.exclude else set()
    states = failed_states(args.harvest, excluded)[: args.limit][index::count]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"resample_{index}of{count}.jsonl"
    done = {row["instance_id"] for row in read_jsonl(out)}
    tasks = load_tasks()
    from interactive_text2sql.rl.simulator import LanguageModelUser

    user = LanguageModelUser(data_root="data/bird/train")
    sampler = Model(args.base_url, temperature=args.temperature)
    greedy = Model(args.base_url)
    print(f"{len(states)} states in shard {args.shard}, {len(done)} already done", flush=True)
    for row in states:
        if row["instance_id"] in done:
            continue
        started = time.monotonic()
        state = rebuild(row, tasks[row["instance_id"]])
        if state.status.force_submit or state.status.remaining_budget < ASK_COST:
            continue
        samples = [sample(state, user, sampler, greedy) for _ in range(args.samples)]
        record = {
            "instance_id": row["instance_id"],
            "database": row["database"],
            "patience": row["patience"],
            "decision_turn": row["decision_turn"],
            "own": {k: v for k, v in row["own"].items() if k != "turns"},
            "decision_prompt": row["own"]["turns"][row["decision_turn"]]["prompt"],
            "own_reply": row["own"]["turns"][row["decision_turn"]],
            "samples": samples,
            "seconds": round(time.monotonic() - started, 1),
        }
        append_jsonl(out, record)
        rescued = sum(s["answered"] and bool(s["next_submit_passed"]) for s in samples)
        print(
            f"{row['instance_id']} p{row['patience']}: asks={sum(s['is_ask'] for s in samples)} "
            f"rescued={rescued}/{len(samples)} {record['seconds']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
