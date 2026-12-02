"""Build KTO rows that label S3's ask-or-submit decision by what asking changed at the same state.

Every harvest task holds one state played two ways, S3 submitting and S3 asking first, and the
resample adds sampled questions at the states where S3's submission failed. A question is
desirable when S3's own submission failed and the question was answered and the next submission
passed. It is undesirable when the user called it out of scope, when S3 had passed without asking,
or when S3 passed without it and failed after it. At states where a question rescued the task,
S3's own submission is undesirable, and at a matched sample of states where S3 passed without
asking, its submission is desirable. The submission that passed after a rescuing answer is
desirable too, so the rows also show using the answer. Forks whose forced reply mentions the
instruction to ask are dropped, and tasks are split into training and validation by task id.

    uv run python training/kto/targeted.py --harvest outputs/kto/harvest \\
        --resample outputs/kto/resample --out outputs/kto/targeted_rows \\
        --exclude outputs/kto/excluded_tasks.txt
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from convert import INSTRUCTION_ECHOES, kind, reply_text, submit_label  # noqa: E402

from interactive_text2sql.sft_data import split_tasks  # noqa: E402


def row(task: dict, turn: dict, number: int, label: bool, source: str) -> dict:
    """Return one training row in the trainer's format."""
    is_ask = source.endswith("ask")
    return {
        "task_id": task["instance_id"],
        "turn": number,
        "patience": task["patience"],
        "messages": [
            {"role": "user", "content": turn["prompt"]},
            {"role": "assistant", "content": reply_text(turn)},
        ],
        "label": label,
        "kind": "ask" if is_ask else "submit",
        "weight": 1.0,
        "source": source,
    }


def forks_of(task: dict, resampled: dict) -> list[dict]:
    """Return the task's usable forks: the greedy harvest fork and any resampled ones."""
    forks = [task["branch"]] if task.get("branch") else []
    forks += resampled.get(task["instance_id"], [])
    return [
        f
        for f in forks
        if f["is_ask"] and not any(e in f["turns"][0]["reply"].lower() for e in INSTRUCTION_ECHOES)
    ]


def after_answer_pass(fork: dict, first: int) -> tuple[int, dict] | None:
    """Return the turn number and turn of the passing submission that followed the answer."""
    for i, turn in enumerate(fork["turns"][1:], 1):
        if kind(turn) == "submit":
            return (first + i, turn) if submit_label(turn["observation"]) is True else None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harvest", type=Path, required=True)
    parser.add_argument("--resample", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument(
        "--passed-per-rescue",
        type=float,
        default=1.0,
        help="states S3 passed without asking to sample per rescued state",
    )
    parser.add_argument("--val-share", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args(argv)
    rng = random.Random(args.seed)
    excluded = set(args.exclude.read_text().split()) if args.exclude else set()
    tasks = [
        json.loads(line)
        for f in sorted(args.harvest.glob("branch_*.jsonl"))
        for line in open(f)
        if json.loads(line)["instance_id"] not in excluded
    ]
    resampled: dict[str, list[dict]] = {}
    if args.resample:
        for f in sorted(args.resample.glob("resample_*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                resampled[r["instance_id"]] = r["samples"]
    rows, counts = [], Counter()
    passed_states = []
    for task in tasks:
        if task.get("skip") or not task.get("branch"):
            continue
        decision = task["decision_turn"]
        own_turn = task["own"]["turns"][decision]
        number = decision + 1
        forks = forks_of(task, resampled)
        own_passed = bool(task["own"]["first_submission_passed"])
        if own_passed:
            passed_states.append((task, own_turn, number, forks))
            continue
        rescues = [f for f in forks if f["answered"] and f["next_submit_passed"]]
        seen = set()
        for f in forks:
            reply = reply_text(f["turns"][0])
            if reply in seen:
                continue
            seen.add(reply)
            if not f["answered"]:
                rows.append(row(task, f["turns"][0], number, False, "out_of_scope_ask"))
            elif f["next_submit_passed"]:
                rows.append(row(task, f["turns"][0], number, True, "rescuing_ask"))
                later = after_answer_pass(f, number)
                if later:
                    rows.append(row(task, later[1], later[0], True, "submit_after_answer"))
        if rescues:
            counts["states rescued"] += 1
            rows.append(row(task, own_turn, number, False, "submit_where_asking_rescued"))
        else:
            counts["failed states not rescued"] += 1
    rescued = counts["states rescued"]
    rng.shuffle(passed_states)
    for task, own_turn, number, forks in passed_states[: round(rescued * args.passed_per_rescue)]:
        rows.append(row(task, own_turn, number, True, "submit_where_passed"))
        for f in forks[:1]:
            source = "unneeded_ask" if f["answered"] else "out_of_scope_ask"
            if f["answered"] and not f["next_submit_passed"]:
                source = "harmful_ask"
            rows.append(row(task, f["turns"][0], number, False, source))
    for r in rows:
        counts[f"{r['source']} {'desirable' if r['label'] else 'undesirable'}"] += 1
    val_ids = split_tasks({r["task_id"] for r in rows}, args.seed, args.val_share)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, in_val in (("train", False), ("val", True)):
        subset = [r for r in rows if (r["task_id"] in val_ids) == in_val]
        with open(args.out / f"{name}.jsonl", "w") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[f"{name} rows"] = len(subset)
        counts[f"{name} tasks"] = len({r["task_id"] for r in subset})
    report = dict(sorted(counts.items()))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
