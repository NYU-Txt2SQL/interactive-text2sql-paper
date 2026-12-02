"""Convert S3's supervised fine-tuning examples to the parquet files verl's SFT trainer reads.

The input is the JSON Lines that ``interactive_text2sql.sft_data`` writes, one agent turn per line:
``{"messages": [{"role": "user", ...}, {"role": "assistant", ...}], "task_id", "turn", "patience",
"hidden", "run_dir"}``. Run it in verl's environment, which has pandas, pyarrow and transformers:

    verl/.venv/bin/python -m interactive_text2sql.rl.sft prepare \
        --train data/sft/train.jsonl --val data/sft/val.jsonl --output-dir data/sft-parquet \
        --tokenizer models/Qwen3.5-9B
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from interactive_text2sql.splits import is_evaluation_task

COLUMNS = ("task_id", "turn", "patience", "hidden", "run_dir")
# The agent is served with thinking off, so each reply follows an empty think block that is part
# of the prompt, and verl leaves those tokens out of the loss
TEMPLATE_KWARGS = {"enable_thinking": False}


def read_examples(path: Path) -> list[dict]:
    """Return the examples in a JSON Lines file after checking that each one is a conversation.

    A conversation starts with a user turn, alternates user and assistant turns and ends with a
    non-empty assistant turn, because verl trains on the assistant turns and nothing else.
    """
    examples = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            example = json.loads(line)
            where = f"{path}:{number}"
            missing = [key for key in ("messages", *COLUMNS) if key not in example]
            if missing:
                raise ValueError(f"{where} lacks {', '.join(missing)}")
            messages = example["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{where} needs at least a user and an assistant message")
            for index, message in enumerate(messages):
                expected = "user" if index % 2 == 0 else "assistant"
                if message.get("role") != expected:
                    raise ValueError(
                        f"{where} message {index} has role {message.get('role')!r}, "
                        f"expected {expected!r}"
                    )
                if not isinstance(message.get("content"), str):
                    raise ValueError(f"{where} message {index} has no text content")
                if expected == "assistant":
                    for tag in ("<think>", "</think>"):
                        if tag in message["content"]:
                            raise ValueError(
                                f"{where} task {example['task_id']} turn {example['turn']} "
                                f"message {index} contains the reserved thinking tag {tag}"
                            )
            if messages[-1]["role"] != "assistant" or not messages[-1]["content"].strip():
                raise ValueError(f"{where} does not end with an assistant reply")
            examples.append(example)
    if not examples:
        raise ValueError(f"{path} holds no examples")
    return examples


def check_split(train: list[dict], val: list[dict]) -> None:
    """Raise if a task appears in both files or if either file holds an evaluation task.

    Validation loss is measured on held-out training tasks, so both files are training data, and
    ALLOW_DEV_TRAINING=1 permits evaluation tasks only for a smoke run whose model is not evaluated.
    """
    shared = {row["task_id"] for row in train} & {row["task_id"] for row in val}
    if shared:
        raise ValueError(
            f"{len(shared)} tasks are in both the training and the validation file, "
            f"starting with {sorted(shared)[0]}"
        )
    if os.getenv("ALLOW_DEV_TRAINING") == "1":
        return
    for row in train + val:
        task_id = str(row["task_id"])
        # mini-interact ids are <database>_<n>, and BIRD dev ids start with bird_dev_
        task = {"instance_id": task_id, "selected_database": task_id.rsplit("_", 1)[0]}
        if is_evaluation_task(task):
            raise PermissionError(
                f"{task_id} is an evaluation task. SFT data comes from the BIRD training tasks, "
                "or set ALLOW_DEV_TRAINING=1 for a smoke run whose model is not evaluated."
            )


def select(
    examples: list[dict], counts: list[int] | None, limit: int, longest: bool
) -> tuple[list[dict], list[int] | None]:
    """Return the first ``limit`` examples with their token counts, or the longest ones.

    A smoke run takes the longest examples so that its memory peak is the full run's worst case.
    Length is measured in tokens when counts are given and in characters otherwise.
    """
    order = list(range(len(examples)))
    if longest:
        size = counts or [sum(len(m["content"]) for m in row["messages"]) for row in examples]
        order.sort(key=lambda index: size[index], reverse=True)
    if limit > 0:
        order = order[:limit]
    return [examples[i] for i in order], [counts[i] for i in order] if counts else None


def token_counts(examples: list[dict], tokenizer) -> list[int]:
    """Return each example's length in tokens under the chat template the agent is served with."""
    counts = []
    for row in examples:
        ids = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=False, **TEMPLATE_KWARGS
        )
        # transformers 5 returns a mapping where earlier releases return the ids themselves
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        counts.append(len(ids))
    return counts


def drop_long(
    examples: list[dict], counts: list[int], max_length: int
) -> tuple[list[dict], list[int]]:
    """Return the examples that fit in ``max_length`` tokens, with their counts.

    verl can only cut a sequence at its end, which here would remove the reply being trained, so
    an example longer than the context is dropped whole. Evaluation ends such a call as a context
    overflow, so the agent never answers a prompt of that length.
    """
    pairs = zip(examples, counts, strict=True)
    kept = [(row, count) for row, count in pairs if count <= max_length]
    return [row for row, _ in kept], [count for _, count in kept]


def dataset_rows(examples: list[dict]) -> list[dict]:
    """Return one parquet row per example, with the messages and the columns that trace it."""
    return [
        {
            "messages": [
                {"role": message["role"], "content": message["content"]}
                for message in row["messages"]
            ],
            **{key: row[key] for key in COLUMNS},
        }
        for row in examples
    ]


def describe(name: str, examples: list[dict], counts: list[int] | None) -> str:
    """Return a one-line summary of a prepared file for the job log."""
    tasks = len({row["task_id"] for row in examples})
    text = f"{name}: {len(examples)} examples from {tasks} tasks"
    if counts:
        text += (
            f", tokens per example mean {statistics.mean(counts):.0f}, max {max(counts)}, "
            f"total {sum(counts):,}"
        )
    return text


def prepare(args: argparse.Namespace) -> None:
    """Write train.parquet and val.parquet to the output folder and print what they hold."""
    files = {"train": read_examples(args.train), "val": read_examples(args.val)}
    check_split(files["train"], files["val"])
    counts = {"train": None, "val": None}
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        for name, examples in files.items():
            measured = token_counts(examples, tokenizer)
            files[name], counts[name] = drop_long(examples, measured, args.max_length)
            dropped = len(examples) - len(files[name])
            print(f"{name}: dropped {dropped} examples over {args.max_length} tokens")
    else:
        print("No --tokenizer given, so example lengths were not checked")
    train, val = files["train"], files["val"]
    files["train"], counts["train"] = select(train, counts["train"], args.limit, args.longest)
    files["val"], counts["val"] = select(val, counts["val"], args.val_limit, False)
    if not files["train"] or not files["val"]:
        raise ValueError("No training or no validation examples remain")

    import pandas as pd

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, examples in files.items():
        path = args.output_dir / f"{name}.parquet"
        pd.DataFrame(dataset_rows(examples)).to_parquet(path)
        print(describe(str(path), examples, counts[name]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("--train", type=Path, required=True, help="training examples, JSON Lines")
    parser.add_argument("--val", type=Path, required=True, help="validation examples, JSON Lines")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=-1, help="training examples to keep")
    parser.add_argument("--val-limit", type=int, default=-1, help="validation examples to keep")
    parser.add_argument(
        "--longest", action="store_true", help="keep the longest training examples, for a smoke run"
    )
    parser.add_argument(
        "--tokenizer", help="model folder whose tokenizer measures examples; omit to skip the check"
    )
    parser.add_argument("--max-length", type=int, default=32768)
    prepare(parser.parse_args(argv))


if __name__ == "__main__":
    main()
