"""Turn the branching harvest into KTO rows in the format of the team's KTO training data.

Each row is one agent turn: the prompt S3 answered, its reply with the closing action tag restored
as the episode reads it, and a label. Submissions are labeled by the grader's verdict. A question
is desirable when the user answered it and the next submission passed, and undesirable when the
user called it out of scope, and answered questions followed by a failed submission are left out.
The forced question keeps the agent's normal prompt, without the one-turn instruction to ask.
A fork is dropped when S3's forced reply refers to the instruction, because that reply and every
later prompt in the fork would hold text the agent's normal prompt never shows. Tasks found in the
files given to --exclude-from are dropped, and the rest are split into training and validation by
task id.

    uv run python training/kto/convert.py outputs/kto/harvest --out outputs/kto/kto_rows
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact.prompt_utils import (  # noqa: E501
    parse_agent_response,
)
from interactive_text2sql.rl.episode import close_stopped_action, cut_at_stop
from interactive_text2sql.sft_data import split_tasks
from interactive_text2sql.template_simulator import OUT_OF_SCOPE

PASSED = "Phase 1 SQL Correct!"
FAILED = "Submitted SQL failed test case in Phase 1. Reason: "
SQL_FAILURES = (
    "Default test case failed:",
    "Error executing submitted SQL:",
    "Submitted SQL execution timed out",
    "SQL failed custom test cases: Test case ",
)
INSTRUCTION_ECHOES = ("instruction", "this turn only", "must be ask")


def reply_text(turn: dict) -> str:
    """Return the reply as the episode parsed it, with the stripped closing tag put back."""
    return close_stopped_action(cut_at_stop(turn["reply"]), turn["cut"])


def kind(turn: dict) -> str | None:
    """Return "ask" or "submit" for a User action, or None for any other turn."""
    _, owner, action = parse_agent_response(reply_text(turn))
    if (owner or "").strip() != "User":
        return None
    action = (action or "").strip()
    return (
        "ask" if action.startswith("ask(") else "submit" if action.startswith("submit(") else None
    )


def submit_label(observation: str) -> bool | None:
    """Return the grader's verdict on a submission, or None when the grader gave none."""
    if observation.startswith(PASSED):
        return True
    if observation.startswith(FAILED) and observation[len(FAILED) :].startswith(SQL_FAILURES):
        return False
    return None


def branch_rows(turns: list[dict], first: int, source: str) -> list[tuple[int, dict, bool, str]]:
    """Return the labeled turns of one branch as (turn number, turn, label, source).

    turns[0] is the branch's turn number `first`, counted from 1 as the training data counts.
    """
    out = []
    kinds = [kind(t) for t in turns]
    for i, (turn, k) in enumerate(zip(turns, kinds, strict=True)):
        number = first + i
        if k == "submit":
            label = submit_label(turn["observation"])
            if label is not None:
                out.append((number, turn, label, source + "_submit"))
        elif k == "ask":
            ask_source = "forced_ask" if turn.get("forced") else source + "_ask"
            if OUT_OF_SCOPE in str(turn["observation"]):
                out.append((number, turn, False, ask_source))
                continue
            later = next((j for j in range(i + 1, len(turns)) if kinds[j] == "submit"), None)
            if later is not None and submit_label(turns[later]["observation"]) is True:
                out.append((number, turn, True, ask_source))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("harvest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-share", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--ask-weight", type=float, default=4.0)
    parser.add_argument("--exclude-from", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)
    records = [
        json.loads(line) for f in sorted(args.harvest.glob("branch_*.jsonl")) for line in open(f)
    ]
    excluded = {json.loads(line)["task_id"] for f in args.exclude_from for line in open(f)}
    rows, seen, counts = [], set(), Counter()
    for r in records:
        if r["instance_id"] in excluded:
            counts["task excluded"] += 1
            continue
        labeled = branch_rows(r["own"]["turns"], 1, "s3")
        forced = r["branch"]["turns"][0]["reply"].lower() if r.get("branch") else ""
        if any(echo in forced for echo in INSTRUCTION_ECHOES):
            counts["fork dropped for echoing the instruction"] += 1
        elif r.get("branch"):
            # The fork's first turn replaces S3's turn at the decision point
            labeled += branch_rows(r["branch"]["turns"], r["decision_turn"] + 1, "fork")
        for number, turn, label, source in labeled:
            reply = reply_text(turn)
            key = (turn["prompt"], reply)
            if key in seen:
                counts["duplicate dropped"] += 1
                continue
            seen.add(key)
            counts[f"{source} {'desirable' if label else 'undesirable'}"] += 1
            rows.append(
                {
                    "task_id": r["instance_id"],
                    "turn": number,
                    "patience": r["patience"],
                    "messages": [
                        {"role": "user", "content": turn["prompt"]},
                        {"role": "assistant", "content": reply},
                    ],
                    "label": label,
                    "kind": "ask" if source.endswith("ask") else "submit",
                    "weight": args.ask_weight if source.endswith("ask") else 1.0,
                    "source": source,
                }
            )
    val_ids = split_tasks({row["task_id"] for row in rows}, args.seed, args.val_share)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, keep in (("train", lambda t: t not in val_ids), ("val", lambda t: t in val_ids)):
        subset = [row for row in rows if keep(row["task_id"])]
        with open(args.out / f"{name}.jsonl", "w") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[f"{name} rows"] = len(subset)
        counts[f"{name} tasks"] = len({row["task_id"] for row in subset})
    report = dict(sorted(counts.items()))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
