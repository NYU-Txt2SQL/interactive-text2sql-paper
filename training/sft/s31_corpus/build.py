"""Build the S3.1 training file: S3's interaction set, passing forced-ask runs and matched controls.

A continuation is kept when its replay reached the failed lookup, the user gave a real answer, the
episode passed and no submission used escaped quotes. Each kept run gives one example per agent
turn from the forced question on, in the format interactive_text2sql.sft_data writes. The forced
question is the decision being taught, so its example is repeated --ask-weight times. As many new
control trajectories, tasks with nothing hidden that the teacher passed without asking, come from
the teacher collection's ideal runs, so the model does not learn to ask after every failed lookup.
S3's validation file is reused unchanged, so validation loss stays comparable with S3's.

    uv run python training/sft/s31_corpus/build.py --continue-dir outputs/s31/continue --out outputs/s31/data
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import read_jsonl  # noqa: E402

from interactive_text2sql.rl.chat import reply_end  # noqa: E402

S3_SETS = Path("outputs/sft_data/j6_pair_v2")
CONTROLS = Path("outputs/sft_data/teacher_final_nojudge/ideal.train.jsonl")
OUT_OF_SCOPE = "Sorry, this question is out of scope"


def kept(row: dict) -> bool:
    """Return whether a continuation teaches the intended decision and ends in a correct query."""
    return (
        row.get("replayed")
        and row.get("passed")
        and not row.get("escaped_quote_submit")
        and not row.get("user_answer", "").startswith(OUT_OF_SCOPE)
    )


def closing_tag_fixed(example: dict) -> dict:
    """Return the example with a thought closed by the tokenizer's thinking tag closed correctly.

    Some first-turn teacher replies open <thought> and close it with </think>, which the SFT reader
    rejects. The second S3 training build corrected the same eight-row defect by changing only the closing tag.
    """
    reply = example["messages"][-1]["content"]
    if "</think>" not in reply:
        return example
    assert (
        int(example["turn"]) == 1 and reply.startswith("<thought>") and reply.count("</think>") == 1
    )
    fixed = json.loads(json.dumps(example))
    fixed["messages"][-1]["content"] = reply.replace("</think>", "</thought>")
    return fixed


def examples(row: dict, ask_weight: int) -> list[dict]:
    """Return the SFT examples of one kept continuation, the forced question repeated."""
    rows = []
    for number, turn in enumerate(row["turns"], start=1):
        reply = turn["reply"][: reply_end(turn["reply"])]
        example = {
            "messages": [
                {"role": "user", "content": turn["prompt"]},
                {"role": "assistant", "content": reply},
            ],
            "task_id": row["instance_id"],
            "turn": number,
            "patience": row["patience"],
            "hidden": True,
            "run_dir": "s31/forced_ask",
            "tier": "forced_ask" if turn["source"] == "forced" else "teacher_continuation",
        }
        rows += [example] * (ask_weight if turn["source"] == "forced" else 1)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--continue-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ask-weight", type=int, default=2)
    parser.add_argument(
        "--column-file", type=Path, help="output-column examples from column_examples/select.py"
    )
    args = parser.parse_args(argv)
    rows = [r for f in sorted(args.continue_dir.glob("continue_*.jsonl")) for r in read_jsonl(f)]
    keep = [r for r in rows if kept(r)]
    new = [e for r in keep for e in examples(r, args.ask_weight)]

    base = read_jsonl(S3_SETS / "interaction.jsonl")
    validation = read_jsonl(S3_SETS / "validation.jsonl")
    used = (
        {r["task_id"] for r in base}
        | {r["task_id"] for r in validation}
        | {r["instance_id"] for r in rows}
    )
    by_task = defaultdict(list)
    for r in read_jsonl(CONTROLS):
        if not r["hidden"] and r["task_id"] not in used:
            by_task[r["task_id"]].append(r)
    order = sorted(by_task, key=lambda t: hashlib.sha256(t.encode()).hexdigest())
    controls = [e for t in order[: len(keep)] for e in sorted(by_task[t], key=lambda e: e["turn"])]
    controls = [closing_tag_fixed(e) for e in controls]

    column = read_jsonl(args.column_file) if args.column_file else []
    overlap = {e["task_id"] for e in column} & {
        e["task_id"] for e in base + new + controls + validation
    }
    assert not overlap, f"column tasks already in the corpus: {sorted(overlap)}"

    args.out.mkdir(parents=True, exist_ok=True)
    train = base + new + controls + column
    with (args.out / "s31_interaction.jsonl").open("w") as handle:
        handle.writelines(json.dumps(e) + "\n" for e in train)
    with (args.out / "validation.jsonl").open("w") as handle:
        handle.writelines(json.dumps(e) + "\n" for e in validation)
    summary = {
        "continuations": len(rows),
        "replayed": sum(bool(r.get("replayed")) for r in rows),
        "passed": sum(bool(r.get("passed")) for r in rows),
        "out_of_scope_answers": sum(
            r.get("user_answer", "").startswith(OUT_OF_SCOPE) for r in rows
        ),
        "kept_runs": len(keep),
        "kept_databases": len({r["database"] for r in keep}),
        "new_examples": len(new),
        "new_control_runs": min(len(keep), len(order)),
        "new_control_examples": len(controls),
        "j6_examples": len(base),
        "column_examples": len(column),
        "column_returned": sum(e.get("column_kind") == "returned" for e in column),
        "column_ranking": sum(e.get("column_kind") == "ranking" for e in column),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "ask_weight": args.ask_weight,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
