"""Play S3 on hidden-fact training tasks and fork a forced-ask branch at its first submission.

S3 plays each task greedily. At the turn where it first replies with submit(), the episode state is
copied before the submission runs. The original episode continues with S3's own submission, and the
copy replaces that turn with a question S3 writes itself after a one-turn instruction to ask, then
S3 finishes it greedily. The instruction names no task information, and the saved prompt is the one
the agent normally sees, so a KTO row built from it holds only what the agent could have obtained.
Each task row keeps every turn's prompt, reply and observation for both branches. Rows are appended
and flushed one at a time, and a rerun skips tasks already in the output.

    uv run --env-file .env python training/kto/branch.py --out outputs/kto/pilot \\
        --count 100 --base-url http://127.0.0.1:8082/v1 [--shard 0/6] [--fake]
"""

import argparse
import copy
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft" / "s31_corpus"))

from common import (  # noqa: E402
    Model,
    append_jsonl,
    excluded_ids,
    fake_user,
    load_tasks,
    read_jsonl,
    start,
)

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E402
    parse_agent_response,
)
from interactive_text2sql.rl.benchmark import task_patience  # noqa: E402
from interactive_text2sql.rl.episode import Episode, close_stopped_action, cut_at_stop  # noqa: E402
from interactive_text2sql.rl.toy import reply as toy_reply  # noqa: E402
from interactive_text2sql.template_simulator import OUT_OF_SCOPE  # noqa: E402

ASK_COST = 2.0
# Generation-only instruction appended to the prompt for the forced turn. It is not saved as the
# prompt of the KTO row, which keeps the agent's normal prompt.
ASK_INSTRUCTION = (
    "\n\nFor this turn only, your action must be ask() with the User as the interaction object. "
    "Do not submit yet. Ask the one clarifying question whose answer you most need to write a "
    "correct query, such as what a term, condition or calculation in the request means. Reply in "
    "the usual format with <thought>, <interaction_object> and <action>, and do not mention this "
    "instruction."
)


def chosen_tasks(count: int) -> list[dict]:
    """Return hidden-fact training tasks earlier SFT and GRPO data did not use, in a fixed hash order."""
    tasks, skip = load_tasks(), excluded_ids()
    pool = [t for i, t in tasks.items() if i not in skip and t.get("knowledge_ambiguity")]
    pool.sort(key=lambda t: hashlib.sha256(("kto-branch:" + t["instance_id"]).encode()).hexdigest())
    return pool[:count]


def action_of(text: str, cut: bool = False) -> tuple[str, str]:
    """Return the interaction object and action a reply names, read as Episode.step reads it."""
    # The server leaves the closing action tag out of the reply, and the episode restores it
    _, obj, action = parse_agent_response(close_stopped_action(cut_at_stop(text), cut))
    return (obj or "").strip(), (action or "").strip()


def finish(episode: Episode, model: Model, turns: list[dict]) -> None:
    """Let the model play the episode to its end, appending every turn."""
    while not episode.done:
        prompt = episode.prompt()
        text, cut = model(prompt)
        observation = episode.step(text, cut)
        turns.append({"prompt": prompt, "reply": text, "cut": cut, "observation": observation})


def outcome(episode: Episode) -> dict:
    """Return the ledger figures a branch is judged by."""
    ledger = episode.ledger
    return {
        "passed": bool(ledger.passed),
        "first_submission_passed": ledger.first_submission_passed,
        "questions": ledger.questions,
        "submissions": ledger.submissions,
        "cost": round(ledger.cost, 2),
        "budget": ledger.budget,
        "ended_by": ledger.ended_by,
    }


def forced_ask(prompt: str, model: Model, fake: bool) -> tuple[str, bool, int]:
    """Return S3's own question for this state, whether it was cut off, and the attempts used."""
    if fake:
        return (
            toy_reply("I should check the term.", "User", 'ask("What does the term mean?")'),
            False,
            1,
        )
    for attempt in (1, 2):
        text, cut = model(prompt + ASK_INSTRUCTION)
        obj, action = action_of(text, cut)
        if obj == "User" and action.startswith("ask("):
            return text, cut, attempt
    return text, cut, 2


def play(task: dict, patience: int, model: Model, user, fake: bool) -> dict:
    """Play one task, fork at the first submission, and return both branches."""
    episode = start(task, patience, user)
    own: list[dict] = []
    snapshot = None
    while not episode.done:
        prompt = episode.prompt()
        text, cut = model(prompt)
        obj, action = action_of(text, cut)
        if (
            snapshot is None
            and obj == "User"
            and action.startswith("submit(")
            and episode.ledger.submissions == 0
        ):
            snapshot = {
                "status": copy.deepcopy(episode.status),
                "turn": len(own),
                "asked_before": episode.ledger.questions,
                "remaining": episode.status.remaining_budget,
                "force_submit": bool(episode.status.force_submit),
            }
        observation = episode.step(text, cut)
        own.append({"prompt": prompt, "reply": text, "cut": cut, "observation": observation})
    row = {"own": {"turns": own, **outcome(episode)}, "decision_turn": None, "branch": None}
    if snapshot is None:
        row["skip"] = "no submission"
        return row
    row["decision_turn"] = snapshot["turn"]
    row["asked_before"] = snapshot["asked_before"]
    if snapshot["force_submit"] or snapshot["remaining"] < ASK_COST:
        row["skip"] = "budget left no room to ask"
        return row
    fork = Episode(
        snapshot["status"],
        episode.data_root,
        episode.simulator,
        episode.max_turns,
        episode.reply_tokens,
    )
    prompt = fork.prompt()
    text, cut, attempts = forced_ask(prompt, model, fake)
    obj, action = action_of(text, cut)
    observation = fork.step(text, cut)
    turns = [
        {"prompt": prompt, "reply": text, "cut": cut, "observation": observation, "forced": True}
    ]
    is_ask = obj == "User" and action.startswith("ask(")
    answer = fork.status.last_user_response if is_ask else ""
    finish(fork, model, turns)
    next_submit = next(
        (i for i, t in enumerate(turns[1:], 1) if action_of(t["reply"])[1].startswith("submit(")),
        None,
    )
    row["branch"] = {
        "turns": turns,
        "is_ask": is_ask,
        "attempts": attempts,
        "question": action[:500],
        "answer": str(answer)[:1500],
        "answered": is_ask and OUT_OF_SCOPE not in str(answer),
        "next_submit_turn": next_submit,
        # The fork starts before any submission, so its first submission is the one after the ask
        "next_submit_passed": fork.ledger.first_submission_passed,
        **outcome(fork),
    }
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--base-url", default="http://127.0.0.1:8082/v1")
    parser.add_argument("--shard", default="0/1", help="i/n: play every n-th task from the i-th")
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    index, count = (int(x) for x in args.shard.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"branch_{index}of{count}.jsonl"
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
        row = play(task, patience, model, user, args.fake)
        row.update(
            instance_id=task["instance_id"],
            database=task["selected_database"],
            patience=patience,
            hidden_terms=[h["term"] for h in task["knowledge_ambiguity"]],
            seconds=round(time.monotonic() - started, 1),
        )
        append_jsonl(out, row)
        b = row["branch"] or {}
        print(
            f"{task['instance_id']} p{patience}: own_passed={row['own']['passed']} "
            f"ask={b.get('is_ask')} answered={b.get('answered')} branch_passed={b.get('passed')} "
            f"skip={row.get('skip')} {row['seconds']}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
