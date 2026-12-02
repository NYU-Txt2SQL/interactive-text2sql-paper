"""Prepare real mini-interact rows for verl, or check the live language-model user.

Use ``prepare --tasks TASKS.jsonl`` to write parquet, or ``simulator --tasks TASKS.jsonl``
to check one real encoder/decoder exchange.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from interactive_text2sql.rl.episode import Episode
from interactive_text2sql.rl.simulator import LanguageModelUser
from interactive_text2sql.splits import is_evaluation_task, is_locked_test, read_tasks


def select_tasks(
    path: Path, limit: int = -1, offset: int = 0, training: bool = False
) -> list[dict]:
    """Return the selected tasks after checking the splits and each task's files.

    A file of training tasks may hold no evaluation task, which is any mini-interact task or any
    BIRD-Dev-Interactive task, unless ALLOW_DEV_TRAINING=1 says the run is a smoke test.
    """
    tasks = read_tasks(path)
    for task in tasks:
        if is_locked_test(task["selected_database"]) and os.getenv("ALLOW_TEST_SPLIT") != "1":
            raise PermissionError("The test split is locked; use dev or pilot tasks.")
    tasks = tasks[offset:]
    tasks = tasks[:limit] if limit > 0 else tasks
    if not tasks:
        raise ValueError("No tasks selected")
    if training and os.getenv("ALLOW_DEV_TRAINING") != "1":
        held_out = [task["instance_id"] for task in tasks if is_evaluation_task(task)]
        if held_out:
            raise PermissionError(
                f"{len(held_out)} of {len(tasks)} training tasks are evaluation tasks, "
                f"starting with {held_out[0]}. Train on the BIRD training tasks, or set "
                "ALLOW_DEV_TRAINING=1 for a smoke run whose model is not evaluated."
            )
    for task in tasks:
        if not task.get("sol_sql") or not isinstance(task.get("test_cases"), list):
            raise ValueError(f"Missing ground truth/test cases for {task['instance_id']}")
        name = task["selected_database"]
        folder = path.parent / name
        database = Path(task.get("db_file_path") or folder / f"{name}.sqlite")
        with database.open("rb") as file:
            if file.read(16) != b"SQLite format 3\x00":
                raise ValueError(f"Not a SQLite database: {database}")
        for suffix in ("_schema.txt", "_column_meaning_base.json", "_kb.jsonl"):
            if not (folder / f"{name}{suffix}").is_file():
                raise FileNotFoundError(folder / f"{name}{suffix}")
    return tasks


def parse_patience(text: str) -> list[int]:
    """Return the patience values in one number or a comma-separated list such as 0,6,14."""
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"patience must be a whole number or a comma list such as 0,6,14, not {text!r}"
        ) from None
    if any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(f"patience cannot be negative: {text!r}")
    return values


def task_patience(instance_id: str, choices: Sequence[int]) -> int:
    """Return the patience a task gets, picked from the choices by a hash of its id.

    SHA-256 gives the same pick on every run and machine, which Python's salted hash() does not,
    so every rollout of a task in a GRPO group shares one budget.
    """
    digest = hashlib.sha256(instance_id.encode()).digest()
    return choices[int.from_bytes(digest[:8], "big") % len(choices)]


def dataset_rows(tasks: list[dict], root: Path, patience: int | Sequence[int]) -> list[dict]:
    """Return verl dataset rows for the tasks, each with the patience its budget is built on."""
    choices = [patience] if isinstance(patience, int) else list(patience)
    user = LanguageModelUser(root)
    rows = []
    for index, task in enumerate(tasks):
        task_value = task_patience(task["instance_id"], choices)
        episode = Episode.start(task, root, user, task_value)
        rows.append(
            {
                "data_source": "mini_interact",
                "prompt": [{"role": "user", "content": episode.prompt()}],
                "reward_model": {"style": "ledger", "ground_truth": task["instance_id"]},
                "extra_info": {
                    "index": index,
                    "task": json.dumps(task),
                    "data_root": str(root.resolve()),
                    "patience": task_value,
                },
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "simulator"))
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/rl-mini-interact/train.parquet"))
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--patience",
        type=parse_patience,
        default=[6],
        help="Patience added to each task's budget, one value or a list such as 0,6,14 from "
        "which each task gets one value by a hash of its instance_id",
    )
    parser.add_argument("--exclude-parquet", type=Path)
    parser.add_argument(
        "--validation",
        action="store_true",
        help="The file is for validation, which may use evaluation tasks; training files may not",
    )
    args = parser.parse_args()
    path = args.tasks.resolve()
    training = args.command == "prepare" and not args.validation
    tasks = select_tasks(path, args.limit, args.offset, training)
    if args.command == "prepare":
        import pandas as pd

        if args.exclude_parquet:
            excluded = set(
                pd.read_parquet(args.exclude_parquet).reward_model.map(
                    lambda row: row["ground_truth"]
                )
            )
            tasks = [task for task in tasks if task["instance_id"] not in excluded]
        if not tasks:
            raise ValueError("No training tasks remain after excluding validation tasks")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = dataset_rows(tasks, path.parent, args.patience)
        pd.DataFrame(rows).to_parquet(args.output)
        print(f"Wrote {len(tasks)} real tasks to {args.output}")
        counts = Counter(row["extra_info"]["patience"] for row in rows)
        print(
            "Tasks per patience: "
            + ", ".join(f"{value}: {counts[value]}" for value in sorted(set(args.patience)))
        )
    else:
        user = LanguageModelUser(path.parent)
        task = tasks[0]
        entries = list(task.get("user_query_ambiguity", {}).get("critical_ambiguity", []))
        entries += task.get("knowledge_ambiguity", [])
        term = entries[0].get("term", "the query") if entries else "the query"
        answer = user(f"What do you mean by {term}?", task)
        print(
            json.dumps(
                {
                    "instance_id": task["instance_id"],
                    "calls": len(user.last_calls),
                    "answer_received": bool(answer),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
