"""Split mini-interact into dev and test tasks by database and write the task files runs read.

The split is by database, so a system never sees a test database's schema, column meanings or
knowledge base during development. Test tasks stay locked until the systems are frozen on Nov 23.
Running `uv run python -m interactive_text2sql.splits dev pilot` once per machine writes the files.
"""

import json
import os
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from interactive_text2sql.commands import repo_root

# Chosen by data_builds/choose_split.py, which keeps alien in dev because the first runs used it and
# picks the seven other databases whose tasks best match the test set
DEV_DATABASES = frozenset(
    {"alien", "archeology", "crypto", "disaster", "gaming", "insider", "museum", "vaccine"}
)
TEST_DATABASES = frozenset(
    {
        "cold_chain_pharma_compliance",
        "credit",
        "cross_db",
        "cybermarket",
        "exchange_traded_funds",
        "fake",
        "households",
        "hulushows",
        "labor_certification_applications",
        "mental",
        "news",
        "organ_transplant",
        "planets_data",
        "polar",
        "reverse_logistics",
        "robot",
        "solar",
        "virtual",
    }
)
FILES = ("dev", "pilot", "test")
SOURCE = Path("data/mini-interact/mini_interact_with_gt.jsonl")
# The baseline runner finds each task's database beside the task file, so files are written there
OUTPUT_DIR = Path("data/mini-interact")
UNLOCK = "ALLOW_TEST_SPLIT"
PILOT_SIZE = 20


def split_of(database: str) -> str:
    """Return the split, dev or test, that a database belongs to."""
    if database in DEV_DATABASES:
        return "dev"
    if database in TEST_DATABASES:
        return "test"
    # A typo or a revised task file could otherwise put an unplanned database in test unnoticed
    raise ValueError(
        f"Database {database!r} is in neither split. Add it to DEV_DATABASES or TEST_DATABASES "
        "in harness/interactive_text2sql/splits.py after the team agrees where it belongs."
    )


def is_locked_test(database: str) -> bool:
    """Return whether a database is in the locked test split.

    A database outside both splits, such as one of BIRD's, is not locked, where `split_of` raises.
    """
    return database in TEST_DATABASES


def is_evaluation_task(task: dict) -> bool:
    """Return whether a task belongs to a set the project evaluates on, so it is not for training.

    That is every mini-interact task, dev or test, and every BIRD-Dev-Interactive task, which
    `bird_tasks build --prefix bird_dev` names `bird_dev_<n>`.
    """
    database = task.get("selected_database")
    if database in DEV_DATABASES or database in TEST_DATABASES:
        return True
    source = task.get("source") or {}
    return source.get("dataset") == "bird_dev" or str(task.get("instance_id", "")).startswith(
        "bird_dev_"
    )


def read_tasks(source: Path) -> list[dict]:
    """Return every task in a JSONL file after checking that each line parses and ids are unique."""
    if not source.exists():
        raise FileNotFoundError(
            f"{source} does not exist. Merge the public tasks with the answer key first, "
            "as the README's data split section describes."
        )
    tasks = []
    seen = set()
    with source.open() as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            # Errors name the line but never print it, because a line holds answer-key fields
            try:
                task = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Line {number} of {source} is not valid JSON ({error.msg})."
                ) from None
            if "instance_id" not in task or "selected_database" not in task:
                raise ValueError(
                    f"Line {number} of {source} lacks instance_id or selected_database."
                )
            if task["instance_id"] in seen:
                raise ValueError(f"Line {number} of {source} repeats task {task['instance_id']}.")
            seen.add(task["instance_id"])
            tasks.append(task)
    return tasks


def load_tasks(split: str, source: Path = SOURCE) -> list[dict]:
    """Return one split's tasks from a mini-interact JSONL file, in file order.

    The test split raises PermissionError unless the ALLOW_TEST_SPLIT environment variable is 1.
    """
    if split not in ("dev", "test"):
        raise ValueError(f"Unknown split {split!r}. Use dev or test.")
    if split == "test" and os.environ.get(UNLOCK) != "1":
        raise PermissionError(
            "The test split stays locked until the systems are frozen on Nov 23. "
            f"Set {UNLOCK}=1 only for the final test runs."
        )
    return [task for task in read_tasks(source) if split_of(task["selected_database"]) == split]


def pilot_tasks(dev_tasks: list[dict], size: int = PILOT_SIZE) -> list[dict]:
    """Return a fixed sample of dev tasks that takes one task from each database in turn."""
    # Taking turns spreads the pilot over every dev database, while the first tasks in the file
    # all come from the first two databases
    by_database: dict[str, list[dict]] = defaultdict(list)
    for task in dev_tasks:
        by_database[task["selected_database"]].append(task)
    turns = zip_longest(*(by_database[name] for name in sorted(by_database)))
    return [task for turn in turns for task in turn if task is not None][:size]


def write_tasks(name: str, source: Path = SOURCE, output_dir: Path = OUTPUT_DIR) -> Path:
    """Write the dev, pilot or test task file as mini_interact_<name>.jsonl and return its path."""
    if name not in FILES:
        raise ValueError(f"Unknown task file {name!r}. Use one of {', '.join(FILES)}.")
    tasks = pilot_tasks(load_tasks("dev", source)) if name == "pilot" else load_tasks(name, source)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"mini_interact_{name}.jsonl"
    with path.open("w") as f:
        for task in tasks:
            f.write(json.dumps(task) + "\n")
    databases = len({task["selected_database"] for task in tasks})
    print(f"Wrote {len(tasks)} {name} tasks from {databases} databases to {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    """Write the task file for each name on the command line and return the exit code."""
    names = sys.argv[1:] if argv is None else argv
    if not names or any(name not in FILES for name in names):
        print(f"Usage: uv run python -m interactive_text2sql.splits {{{','.join(FILES)}}}...")
        return 2
    # The data paths are relative to the repo root, so the command works from any folder in it
    os.chdir(repo_root())
    try:
        for name in names:
            write_tasks(name)
    except (OSError, PermissionError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
